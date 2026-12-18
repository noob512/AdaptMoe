# AdaptMoE V2 共享显存技术文档

AdaptMoE V2 让 KV Cache 和路由专家权重在同一批 GPU 物理页上轮流驻留。KV 需求下降时，调度器隔离一部分空闲 block，驱动把可安全回收的离散页映射到连续的专家虚拟地址。KV 需求回升时，驱动归还这些页，调度器再发布对应的 block。整个过程保留活跃请求的 block ID 和 KV 虚拟地址。

**接入时要分别处理容量和内容。** 驱动提交缩容只说明专家获得了可写空间。权重写入后才能用于计算。可以等待下一次 Copy、同步立即写入或异步分批写入。运行时分别记录这两种状态，允许低负载 Decode 在权重尚未恢复时继续访问 CPU 副本。

本文面向维护 UVM 驱动、vLLM 分配器和调度器的开发者。V2 由调用方显式接入。已有的双视图和计划档位路径见[项目指南](ADAPTMOE_PROJECT_GUIDE.md)。

## 1. 适用范围和入口

| 项目 | 当前实现 |
|---|---|
| 模型 | DeepSeek-V2-Lite-Chat，BF16，27 个 Attention 层，其中 26 个 MoE 层 |
| 执行 | 单进程、单 GPU、设备 0、Eager、同步调度，服务流按顺序提交 Copy 和计算 |
| 容量 | 上限可选 K2、K3 或 K4（默认），从上限启动，支持各相邻档及跨档增长 |
| 专家访问 | 当前层输入展平后少于 256 个 token 时选择 Remote，否则选择 Copy |
| 转交单位 | 2 MiB 物理槽中的 64 KiB 叶页，多个离散叶页可映射到连续专家 VA |
| 所有权 | 每组单独记录页位图和隔离 ID，向专家地址尾部追加，按后进先出归还一组或多组 |

可选的在线控制器在分配 KV 前判断是否需要切换，运行时负责规划与执行。CUDA Graph、多进程 worker、多 GPU、量化权重和异步调度均超出此适配器的支持范围。

```mermaid
flowchart TD
    S["调度器暂停新提交"] --> R["SharedHBMRuntime.resize"]
    R --> B["BlockPool 与 plan_reclaim"]
    B --> P["可隔离的 block ID 与安全页位图"]
    P --> U["Pack.send 和 ioctl 106"]
    U --> D["UVM 撤销旧映射并建立新映射"]
    D --> T["运行时选择专家地址表"]
    T --> A["恢复调度"]
    A --> M["MoE 按逻辑专家 ID 访问权重"]
```

图中展示缩容路径。扩容使用已有打包位图，驱动提交成功后才向 BlockPool 发布归还的 ID。

## 2. 地址、页和容量如何对应

### 2.1 为什么离散页不改变 KV 寻址

vLLM 的 block table 保存逻辑 block ID。对第 `l` 层、编号 `i` 的 block，起始虚拟地址仍可直接计算。

```text
KV_VA(l, i) = layer_base[l] + i × 18,432
```

例如 ID 50 的起始偏移始终是 921,600 字节。只要该 ID 被保留，其覆盖的所有物理页都保留 KV 映射。即使其他 ID 的页已经交给专家，Attention 仍按原地址读取 ID 50。K1 表示可分配的容量，允许某个活跃 ID 大于 2,155。

驱动在另一个地址范围建立专家映射。下图中 P0 到 P5 代表物理页，空位表示该侧没有有效映射。

```text
                KV VA                          Expert VA
打包前      P0  P1  P2  P3  P4  P5          --  --  --  --  --  --
打包后      P0  --  P2  --  --  P5          P1  P3  P4  --  --  --
归还后      P0  P1  P2  P3  P4  P5          --  --  --  --  --  --
```

P1、P3、P4 按原 KV 地址递增顺序排列成连续的专家 VA。页表完成地址转换。归还的是可重写的存储空间，分配器必须把这些 block 视为新空间，不能沿用历史前缀命中。

### 2.2 内存几何和预算

| 变量 | 数值或定义 |
|---|---|
| KV block | 16 个 token，每层 18 KiB，27 层合计 497,664 字节 |
| BlockPool | 0 是占位块，K4 可用 8,629 个，K3 可用 6,471 个，K2 可用 4,313 个，K1 可用 2,155 个 |
| 专家 | 每个 MoE 层 64 个路由专家，单专家主权重 16.5 MiB，恰好 264 个 64 KiB 页 |
| 默认共享区 | 每个 MoE 层 152 MiB，共 3,952 MiB，63,232 个叶页 |
| 独立分配 | 第 0 层 KV、常驻热专家、单层 Copy 缓冲、其他权重和工作区 |

单专家有两个 BF16 张量，形状分别为 `[2816, 2048]` 和 `[2048, 1408]`。权重合并后占用 `(2816 × 2048 + 2048 × 1408) × 2` 字节。每层 KV 从共享区的固定起点开始，层末尾未被 KV 覆盖的完整页也可参与打包。

设每层共享区为 `S` MiB，每层在上限档卸载 `C` 个专家。构造函数按如下约束选择最小可行的 `C`。

```text
26 × S + 26 × (64 − C) × 16.5 + C × 16.5 ≤ budget_mib
共享区       常驻路由专家             单层 Copy 缓冲
```

默认 `S=152`、`budget_mib=25400`，得到每层卸载 15 个专家，三项合计 25,220.5 MiB。这个预算只覆盖表中列出的三项，还要为独立 KV、其他模型参数、激活、工作区和分配器开销留出 HBM。初始化还需要足够的主机内存来保存页锁定的冷权重和暂存重排的热权重。

将上限设为 `upper=K2` 时，按包含占位块的 KV 大小向上取整到 2 MiB，每层默认 76 MiB。相同预算下每层卸载 10 个专家，三项合计 25,307 MiB。K1 缩容可恢复数由空闲页决定。上限在创建引擎时固定，K2 用尽后由 vLLM 处理容量压力，不能在线升到 K4。

运行时接受偶数 MiB 的 `layer_mib`，下限为该档默认值，上限为 196。初始卸载数允许 1 到 24。显式指定的 `cold` 低于预算要求会触发 `MemoryError`。

## 3. 初始化和资源生命周期

1. 调用方提供 26 行逻辑专家 ID，按每层从冷到热排序。运行时取每行前 `C` 项，要求 ID 互异且位于 0 到 63。该排序由外部提供，运行时不会在线重排热度。
2. 在 `shared_allocator(runtime.allocate)` 作用域内初始化引擎。GPUModelRunner 通过 `ContextVar` 获取回调。离开作用域后恢复原分配器，运行时对象继续持有共享区。
3. 各层把冷专家两组权重放入页锁定 CPU 张量，通过 CUDA 取得设备可访问的主机地址。热权重先在 CPU 暂存，再紧凑装回 GPU。路由器继续使用原逻辑 ID。
4. `arena` 申请一段带对齐余量的 managed VA，切成等长且按 2 MiB 对齐的 KV 与专家范围。为 KV 侧预分配物理槽，两侧建立配对别名并封存会话。两段 VA 共享同一批槽。
5. `PREPARE` 检查别名、槽身份、页大小、显存类型和专家 VA 连续性，撤销初始专家只读别名。成功后 KV 侧可写，专家侧不可访问，generation 从 0 变为 1。
6. 运行时建立上限档地址表并返回 27 层的 KV 张量。退出时先停止引擎和 GPU 工作，再销毁会话、释放 backing、关闭直接会话并释放 managed VA。

## 4. 缩容如何保护活跃 KV

### 4.1 从 block 集合生成页位图

`plan_reclaim` 从 `当前可用容量 − target` 得到要隔离的 ID 数。K4 到 K1 需要隔离 6,474 个。只考虑引用计数为零、位于 GPU 或备用空闲队列且非占位的 block。每步隔离 2,158 个 ID。后续缩容合并已有和新增的离线 ID，扣除已打包的物理页。需要两组同时隔离才安全的边界页归较新的组，先归还该组后才能重新发布其 ID。

算法按 ID 扫描连续空闲区间，优先选择长区间。长度相同时先选较高 ID，最后一个区间只取所需的高端部分。若候选不足，抛出 `BufferError`，调度器可以保持当前容量并推迟缩容。

对选中的半开区间 `[a, b)`，以 `B` 表示每层 block 字节数，`P` 表示叶页字节数。可回收的页区间为

```text
[ceil(a × B / P), floor(b × B / P))
```

当 `b` 正好到达整个 KV 数组末端时，区间右界扩展至该层共享区末端。即使没有选中末端 block，位于 KV 数组之后的完整空闲页也可使用。未隔离的空闲 block 与活跃 block 受到同样保护，避免后续分配跨入专家页。

例如每个 block 占 18 KiB，ID 3 横跨 54 到 72 KiB，触及两个 64 KiB 页。只要保留 ID 3，这两页就都不能交给专家。连续区间取整能同时处理相邻 block 共页和单个 block 跨页。

### 4.2 从安全页数决定恢复多少专家

各 MoE 层使用同一组 KV ID。规划器把单层安全位图按层偏移拼接，再按完整专家截取，优先丢弃低位的多余页。

```text
available = popcount(全局安全位图 & ~已打包位图)
experts   = min(26 × C − 已打包专家数, floor(available / 264))
selected  = experts × 264
```

以 47,424 个安全页为例，可以转交 47,256 页，恢复 179 个专家。剩余 168 页即 10.5 MiB 留在 KV 侧，属于整专家取整余量。另有部分空间可能因相邻 block 共享页而无法回收，两类余量应分别统计。

默认 K4 有 390 个冷专家。恢复 179 个时，前 23 层各恢复 7 个，其余 3 层各恢复 6 个，最终各层保留 8 或 9 个冷专家。每层从冷列表中较热的一端开始恢复。物理页在全模型范围统一打包，专家使用的页可以来自不同 KV 层。

### 4.3 隔离和发布

缩容前，`isolate_shared_hbm` 复查 ID 范围、引用计数、空闲队列和链表指针，再逐出相关前缀缓存条目。它批量摘除目标 block，并按升序接入离线队列。其他空闲块的相对次序保持不变。对已经隔离的 ID 执行 `touch` 会报错。

扩容成功后，`publish_shared_hbm` 验证离线数量和各 ID 状态，恢复队列标记，把整条离线链表接到 GPU 空闲队列前端。链表拼接为常数时间，逐 ID 验证和更新仍是线性时间。旧动态容量策略和共享显存路径不能同时管理同一 BlockPool。

## 5. 驱动如何完成所有权转换

| 接口 | 用途 | 最大叶页数 |
|---|---|---:|
| ioctl 105，`UVM_TRANSFER_PHYSICAL_OWNERSHIP` | 固定配对别名上的选择性转交 | 4,096 |
| ioctl 106，`UVM_PACK_PHYSICAL_OWNERSHIP` | 把离散 KV 页打包到连续专家 VA，并按尾部组归还 | 81,920 |

两个接口均支持 `PREPARE`、`MOVE` 和 `QUERY`。V2 运行时使用 106。请求携带会话 ID、期望 generation、旧所有者、新所有者和变化位图。外层位图输入为本次变化集合，输出为提交后的完整专家集合。客户端检查 generation、页总数、变化数量和位图，拒绝不一致的响应。

### 5.1 一次 MOVE 的执行顺序

1. 调用方暂停调度和并发提交。客户端在静态别名会话锁内同步设备 0，确认当前流没有执行 CUDA Graph 捕获。`QUIESCED` 由调用者声明，驱动无法替上层阻止新的 kernel 提交。
2. 驱动依次取得计划锁、VA space 写锁和物理槽池锁，验证会话、generation、当前所有权和选择范围。追加只接受 KV 页。归还时用反向索引核对位图完整覆盖等长的专家 VA 尾段。
3. 追加时只在未映射的专家 VA 尾部交换位置。保留前缀的页表和内容均不改变。未选中的叶页也保留一一对应关系，便于审计和拆除。
4. 在本次 VA space 写锁下解析两侧页表。按 2 MiB VA block 合并查询、加锁和 tracker 等待，仍逐叶验证槽、PTE 类型及保护位。跨 ioctl 不复用上一次的 block 指针。
5. 撤销旧侧全部目标 PTE，完成失效和等待。随后建立新侧可写 PTE，再完成失效和等待。每阶段确认完成后更新对应的 UVM 软件读写位和映射状态。
6. 两阶段均成功后才更新所有权位图和 generation。用户态收到确认后完成地址表选择或队列发布。

### 5.2 批量优化的边界

连续 PTE 写入和清除限制在同一张页表的有效范围内。一个 2 MiB VA block 最多容纳 32 个 64 KiB 叶页。驱动只合并实际连续的目标项，跳过所有保留页。

同一阶段的 Push 提交到同一个有序 MEMOPS 通道。每次提交前检查剩余空间，留出待完成命令、最后一个区间、屏障和失效命令的空间。每个 Push 结束前执行 WFI 和系统内存屏障，最后一个 Push 汇总 TLB 失效。范围较少时由 HAL 选择按 VA 失效，超出批处理上限时采用地址空间级失效。

常规 MOVE 有两个完成边界，分别位于撤销和授权结束处。CPU 等待最后一条已提交通道记录。实际 Push 数随页表连续性和命令空间变化。转换只更新映射与元数据，不申请新的用户数据 backing，也不搬运活跃 KV 或回写冷专家。

## 6. 专家地址表与缩容恢复

每层为 `w13` 和 `w2` 各准备一张 64 项的设备地址表。BF16 Fused MoE 路径使用路由器输出的逻辑专家 ID 查表。热专家始终指向紧凑 GPU 权重，其他专家根据下表选择地址。

| 专家状态 | Remote 步 | Copy 步 |
|---|---|---|
| 继续卸载 | CPU 映射地址 | 单层共享 Copy 缓冲 |
| 已获永久页，尚未写入 | CPU 映射地址 | 从 CPU 直接写入永久专家 VA，再按流顺序读取 |
| 已完成恢复 | 永久专家 VA | 永久专家 VA，跳过重复传输 |

每一层的 `pending` 表示截至当前累计取得永久位置的专家数，`restored` 表示服务流后续计算可以使用的数量。恢复以完整层为单位。同一层可以有多个连续分段。已经就绪的分段保持可读，尚未就绪的专家继续通过映射访问 CPU 副本。

```python
runtime = SharedHBMRuntime(
    cold_order, restore_mode="async", restore_batch_layers=4
)
```

构造时选择恢复策略。三种模式都使用同一套容量规划和地址表，适用于在线及手动切换。

| restore_mode | 缩容行为 | 后续计算 |
|---|---|---|
| `copy` | 保留永久位置 | 下次正常 Copy 融合恢复，纯 Remote 阶段不恢复 |
| `sync` | 在服务流提交全部目标层的 H2D，等待完成后统一发布 | 首个 Decode 即可使用全部目标专家 |
| `async`（默认） | 在独立 CUDA 流提交第一批，记录完成事件 | 每次前向在首个 MoE 层检查事件，按批发布并推进 |

异步模式的 `restore_batch_layers` 取 1 到 26，默认 4。同时最多一批在途。Remote 前向查询到未完成的事件时继续访问 CPU，不阻塞服务流。若出现正常 Copy，则在服务流插入对该事件的等待，直接使用在途批次的结果，其余未提交的层融合进当前 Copy。没有请求时只完成已提交的批次，下一次前向再推进。调度器没有额外的后台线程。

再次扩容时，原有 MOVE 之前的设备同步会等待在途写入。成功归还后注销旧回调，按保留的分段截断就绪数量，只继续恢复仍有永久位置且未就绪的权重。驱动回滚时保留原进度。关闭运行时时先等待恢复流，再销毁映射。运行时仍要求所有前向使用同一个服务流。

`transaction_ms` 包含同步恢复的完整等待或异步首批提交。缩容返回的 `restore_start_ms` 衡量上述恢复动作本身，异步模式只计启动时间。可在调度步结束后查看 `sum(row.restored for row in runtime.rows)` 跟踪服务流可用数量。

运行时按每层的实际专家地址序列和访问模式缓存地址表。新追加的段必须先恢复再使用，即使地址表命中缓存。普通 MOVE 只保留会话锁内的设备同步，无页可转交时仍在用户态同步。

## 7. 错误处理与恢复边界

| 情况 | 上层处理 |
|---|---|
| 活跃请求过多，规划无法满足目标 | 保持当前档，等下一调度边界重新评估 |
| 计划过期或出现其他容量控制器 | 停止本次切换，检查是否存在并发调度或重复管理 |
| 确认驱动已经回滚，收到 `RolledBack` | 缩容路径先做硬件审计，再重新发布原 KV 队列。扩容失败时保留原小容量状态 |
| ioctl 状态不明、位图不符、审计失败或会话被标记为 poisoned | 停止向该会话提交请求，不自行发布受影响 block。按引擎生命周期清理并重建 |
| 映射已提交后用户态建表失败 | 停止服务并清理。驱动事务不覆盖提交后的 Python 代码 |

驱动在中途申请 Push 失败时先等待已提交工作。回滚会先撤销可能部分生效的目标映射，再恢复原所有者。若无法确认先前 GPU 工作已完成，则阻止反向授权并隔离会话。驱动回滚保证的是映射与所有权，先前主动逐出的前缀缓存条目不会自动恢复。

## 8. 接入和维护

### 8.1 准备依赖

基础驱动、内核 headers、CUDA、PyTorch、修改版 vLLM 和 allocator 的构建说明见[构建指南](REPRODUCING_ADAPTMOE.md)。当前源码基于 NVIDIA 595.71.05。确认实际加载的 UVM 支持 ioctl 106，并检查模块参数。

| 参数 | 要求 |
|---|---|
| `uvm_moe_slot_pte_remap_enable` | 设为 1，启用槽页表映射 |
| `uvm_moe_slot_pool_vidmem_budget_bytes` | 按字节指定，至少覆盖共享槽和其他槽用户的合计需求。默认几何的共享区占 4,143,972,352 字节 |

模块默认槽预算为 512 MiB，无法容纳默认几何。内核模块切换影响系统上的 UVM 客户端，应在独占设备的维护窗口内完成。该预算和运行时的 `budget_mib` 管理不同范围。

### 8.2 引擎嵌入示意

下面的函数展示调用方与运行时之间的接口。调用方提供校准后的 `cold_order`、引擎工厂和同步调度循环。工厂需在当前进程、当前上下文中完成 worker 和 KV 初始化。它返回引擎及对应的 BlockPool。循环应仅在已完成的调度步之间调用传入的容量切换函数。

```python
from vllm.v1.core.shared_hbm import K1, K2, K3, K4, shared_allocator
from vllm.v1.worker.shared_hbm_runtime import BLOCK, SharedHBMRuntime


def serve(cold_order, make_engine, run_scheduler, upper=K4):
    with SharedHBMRuntime(cold_order, upper=upper, budget_mib=25400) as runtime:
        with shared_allocator(runtime.allocate):
            engine, pool = make_engine(
                dtype="bfloat16",
                enforce_eager=True,
                async_scheduling=False,
                block_size=16,
                kv_cache_memory_bytes=(runtime.upper + 1) * BLOCK * 27,
            )
        try:
            def change_capacity(target):
                if target not in runtime.tiers:
                    raise ValueError("unsupported capacity")
                if target == runtime.capacity:
                    return None
                return runtime.resize(pool, target)

            run_scheduler(engine, change_capacity)
        finally:
            engine.shutdown()
```

引擎创建前需确保 vLLM 使用单进程模式，例如设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`。固定容量以可用 block 数表示。缩容请求用 `change_capacity(K1)`，恢复大容量用 `change_capacity(runtime.upper)`。调用方需排除从开始规划到完成发布之间的所有并发请求提交。

### 8.3 启用在线控制

在上面的作用域内完成引擎初始化后，以下代码可以替代手动调用 `change_capacity` 的循环。使用 vLLM 的进程内 LLM 对象时，`core` 对应 `llm.llm_engine.engine_core.engine_core`。保持运行时上下文直到引擎关闭。

```python
from vllm.v1.core.shared_hbm_controller import CapacityConfig

controller = runtime.enable_online(core, CapacityConfig())
```

每个同步调度步在 `Scheduler.schedule()` 入口执行一次判断，使用已经抵达的请求及其当前 token 数、已计算进度和实际分配的 block。在线模式独占容量切换，重复绑定和手动 resize 会报错。未启用时原调用方式仍可使用。仅支持一个完整注意力 KV 组，关闭推测解码、外部 KV 连接器及旧分阶段调度。控制器不在后台轮询，空闲期间没有调度步就不会增加计数。

**可见需求**由当前运行请求和等待队列中剩余并发槽可容纳的请求给出。每个请求按当前已知 token 数向上取整并扣除已持有的块。总需求为活跃物理块数加可见新增块数。**下一步新增需求**另受单步 token 预算、分块预填充阈值及已计算进度约束。预估时假定没有新的前缀命中，可能保守高估。控制器不读取请求未来到达时间、输出上限或未来生成长度。

| 条件 | 默认动作 |
|---|---|
| 未到上限且下一步新增块超过当前空闲块 | 立即按可见需求扩容，跳过计数和驻留时间限制 |
| 可见总需求连续 2 步达到当前高水位 | 驻留至少 100 ms 后，一次扩到满足需求并留有余量的最小档，最多到上限 |
| 可见总需求连续 8 步不超过低水位 | 驻留至少 100 ms 后计算真实可回收页，新增至少 26 个专家才缩小一档 |
| 两条水位之间 | 保持现有容量，重置连续计数 |

高水位为当前容量减 `reserve_blocks`（128）。低水位为下一较小档容量减 128 和 `hysteresis_blocks`（256）。K1、K2、K3 的扩容水位分别为 2,027、4,185、6,343。K2、K3、K4 的缩容水位分别为 1,771、3,929、6,087。可通过 `high_steps`、`low_steps`、`min_residence_ms`、`min_restore` 调整。驻留时间从绑定或上次完成切换起按单调时钟计算。回收不足时保留队列和页映射，清零低压计数后重试。默认值是初始策略参数，部署时应结合负载调整。

`controller.last_decision` 保存最近一次判断和压力计数，`last_transition` 保存最近一次成功切换，`switches` 为累计切换数。缩容判断的 `result.available` 和 `result.experts` 分别记录实际安全页数和可恢复专家数。`total_experts` 是累计取得永久位置的数量。手动跨档缩容逐档提交，返回 `moves` 和实际 `capacity`，中途拒绝时已完成的档位仍然有效。跨档扩容只提交一次。首次新建地址表可能拉长切换时间。

### 8.4 诊断接口

`resize` 返回目标容量、活跃 ID 数、高位活跃 ID 数和 `transaction_ms`。缩容还返回可用页数及计划恢复的专家数。发生 MOVE 时，`wall_ms` 包含客户端同步和 ioctl，`driver_ms` 是驱动计时，`batches` 表示 TLB 批次数。普通事务不主动读取全部硬件 PTE。

排查底层问题时，维护者可在独立管理的 Pack 会话里给 `send` 传入 `profile=True`。不要绕过运行时直接修改正在服务的会话。ioctl 106 复用输入必须为零的内层 `request.pages` 返回 `UVM_PACK_PROFILE_V1`，外层仍返回所有权位图，默认关闭诊断。

| 字段 | 解释 |
|---|---|
| `lock_ns` | 入口至取得相关锁，含会话查找和 GPU 引用 |
| `bitmap_ns`、`permute_ns` | 变化集合验证和离散页配对 |
| `resolve_ns`、`tracker_ns` | 地址解析和 tracker 检查，前者已扣除后者 |
| `pte_build_ns`、`push_submit_ns`、`push_wait_ns` | 通道保留与命令构造、提交、CPU 等待 |
| `metadata_ns`、`commit_ns` | UVM 软件状态更新、所有权与 generation 提交 |
| `stats_ns` | 额外扫描统计区间的成本 |
| `pushes`、`waits`、`tlb_all`、`tlb_va` | PTE 提交、完成等待和两类 HAL 失效调用次数 |
| `va_blocks`、`va_runs`、`pte_runs`、`tracker_calls` | 独立 VA block 数、连续 VA 区间、表内连续区间和 tracker 调用数 |

`QUERY` 会在驱动内逐项比对两侧硬件 PTE，检查活动侧的 backing 和权限，以及另一侧是否已撤销。启用诊断的 QUERY 另外返回 GPU 时间戳对照值。用 `(gpu_tlb_ns − gpu_control_ns) / gpu_tlb_count` 估算连续失效命令的边际成本，先确认分母非零。该值包含相关屏障，无法直接推出真实事务中 TLB 所占的总时间。CPU 计时也会扰动短路径，正常延迟应关闭诊断测量。

## 9. 源码索引与回归检查

| 文件 | 重点入口 |
|---|---|
| [uvm_ioctl.h](../kernel-module/nvidia-module/kernel-open/nvidia-uvm/uvm_ioctl.h) | 所有权请求、标志和诊断结构 |
| [uvm.c](../kernel-module/nvidia-module/kernel-open/nvidia-uvm/uvm.c) | ioctl 分发、静态别名和会话销毁 |
| [uvm_moe_ownership.inc](../kernel-module/nvidia-module/kernel-open/nvidia-uvm/uvm_moe_ownership.inc) | prepare、resolve、write、metadata、audit 和回滚 |
| [uvm_ownership.py](../workloads/vllm/vllm/vllm/device_allocator/uvm_ownership.py) | arena 生命周期、Pack 客户端和返回值校验 |
| [shared_hbm_controller.py](../workloads/vllm/vllm/vllm/v1/core/shared_hbm_controller.py) | 在线需求估计、水位判断和切换记录 |
| [shared_hbm.py](../workloads/vllm/vllm/vllm/v1/core/shared_hbm.py) | 回收规划和分配器作用域 |
| [block_pool.py](../workloads/vllm/vllm/vllm/v1/core/block_pool.py) | 隔离、发布和前缀缓存保护 |
| [gpu_model_runner.py](../workloads/vllm/vllm/vllm/v1/worker/gpu_model_runner.py) | 初始化阶段接入自定义 KV 分配器 |
| [shared_hbm_runtime.py](../workloads/vllm/vllm/vllm/v1/worker/shared_hbm_runtime.py) | 专家布局、地址表、Copy 恢复、容量事务 |
| [fused_moe.py](../workloads/vllm/vllm/vllm/model_executor/layers/fused_moe/fused_moe.py) | BF16 专家地址表查找 |
| [test_shared_hbm.py](../workloads/vllm/vllm/tests/v1/core/test_shared_hbm.py) | 跨页边界、尾部、备用队列、顺序、前缀与过期计划 |

在已安装项目依赖的 vLLM 虚拟环境中，可从仓库根目录执行以下 CPU 回归检查。它们覆盖规划和队列逻辑，驱动映射及 GPU 内存内容需要单独在设备上验证。

```bash
cd workloads/vllm/vllm
CUDA_VISIBLE_DEVICES="" python -m pytest -q \
    tests/v1/core/test_shared_hbm_controller.py \
    tests/v1/core/test_shared_hbm.py \
    tests/v1/core/test_uvm_dynamic_pool_policy.py \
    tests/v1/core/test_uvm_dynamic_pool_queues.py
```
