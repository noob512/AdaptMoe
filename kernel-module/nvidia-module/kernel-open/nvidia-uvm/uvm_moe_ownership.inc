// SPDX-License-Identifier: MIT
// Included by uvm.c. Only sealed pairs of 64 KiB slot aliases are eligible.
// Lock order is identical to DESTROY. Both reservations stay fault-guarded
// for the lifetime of the session, including while a leaf is inaccessible.
#define OWN_GRAN UVM_PAGE_SIZE_64K
#define OWN_BATCH 256U
typedef UVM_TRANSFER_PHYSICAL_OWNERSHIP_PARAMS ownership_request_t;
typedef UVM_PACK_PROFILE_V1 ownership_profile_t;

#define OWN_START(profile) ((profile) ? NV_GETTIME() : 0)
#define OWN_ADD(profile, field, start) do { if (profile) (profile)->field += NV_GETTIME() - (start); } while (0)

typedef struct
{
    NvU64 va[2];
    NvU64 rw_pte;
    NvU64 ro_pte;
    NvU32 pool;
    NvU8 length[2]; // valid at the start of each within-block run
    uvm_mem_t *backing;
    // Resolved under VA-space write lock on every transfer. Never dereference
    // across ioctls: teardown can invalidate either VA or the page hierarchy.
    uvm_va_block_t *block[2];
    uvm_gpu_phys_address_t leaf[2];
} ownership_page_t;

struct uvm_moe_ownership
{
    NvU64 generation;
    NvU32 count;
    NvU32 selected;
    bool packed_mode;
    bool drain_failed;
    NvU64 values[UVM_PAGE_SIZE_2M / OWN_GRAN];
    NvU64 expert_base;
    DECLARE_BITMAP(expert, UVM_PACK_MAX_PAGES);
    NvU32 indices[UVM_PACK_MAX_PAGES];
    // Inverse of pages[].va[EXPERT], including the unmapped suffix.
    NvU32 by_slot[UVM_PACK_MAX_PAGES];
    ownership_page_t pages[];
};

static NV_STATUS ownership_prepare(uvm_moe_static_alias_session_t *session,
                                   uvm_gpu_t *gpu,
                                   uvm_page_tree_t *tree,
                                   bool pack)
{
    struct uvm_moe_ownership *o;
    NvU32 *peer;
    NvU64 count = session->backing_bytes / OWN_GRAN;
    NvU32 i;
    NV_STATUS status;

    if (uvm_mmu_pte_size(tree, OWN_GRAN) != sizeof(NvU64) ||
        !count || count > (pack ? UVM_PACK_MAX_PAGES : UVM_OWNERSHIP_MAX_PAGES) ||
        session->alias_count % 2 || session->alias_bytes != 2 * session->backing_bytes ||
        session->dual_view_block_count || session->rebind_id || session->rebind_aliases)
        return NV_ERR_INVALID_ARGUMENT;
    status = uvm_moe_static_alias_validate_transition_locked(session, session->owner_va_space, NV_FALSE);
    if (status != NV_OK)
        return status;

    o = uvm_kvmalloc_zero(sizeof(*o) + count * sizeof(ownership_page_t));
    if (!o)
        return NV_ERR_NO_MEMORY;
    peer = uvm_kvmalloc_zero(sizeof(*peer) * UVM_MOE_SLOT_POOL_MAX_SLOTS);
    if (!peer) {
        uvm_kvfree(o);
        return NV_ERR_NO_MEMORY;
    }

    // MAP sorts the sealed directory by VA. Match each upload with exactly
    // one consumer of the same slot, even when their VA orders differ.
    for (i = 0; i < session->alias_count; ++i) {
        const uvm_moe_static_alias_record_t *alias = &session->aliases[i];
        if (alias->flags & UVM_MOE_STATIC_ALIAS_ENTRY_FLAG_RW)
            continue;
        if (peer[alias->pool_index])
            goto invalid;
        peer[alias->pool_index] = i + 1;
    }
    for (i = 0; i < session->alias_count; ++i) {
        const uvm_moe_static_alias_record_t *kv = &session->aliases[i];
        const uvm_moe_static_alias_record_t *exp;
        uvm_moe_slot_pool_slot_t *slot = &g_uvm_moe_slot_pool[kv->pool_index];
        NvU64 offset;

        if (!(kv->flags & UVM_MOE_STATIC_ALIAS_ENTRY_FLAG_RW))
            continue;
        if (!peer[kv->pool_index])
            goto invalid;
        exp = &session->aliases[peer[kv->pool_index] - 1];
        peer[kv->pool_index] = 0;
        if (kv->flags != (UVM_MOE_STATIC_ALIAS_ENTRY_FLAG_RW | UVM_MOE_STATIC_ALIAS_ENTRY_FLAG_PTE_64K) ||
            exp->flags != UVM_MOE_STATIC_ALIAS_ENTRY_FLAG_PTE_64K ||
            kv->pool_index != exp->pool_index ||
            kv->bytes != exp->bytes || kv->slot_offset || exp->slot_offset ||
            !IS_ALIGNED(kv->bytes, OWN_GRAN) || kv->bytes != slot->slot_bytes ||
            !uvm_moe_slot_pool_slot_has_vidmem_backing(slot, gpu) || slot->async_copy_pending)
            goto invalid;

        for (offset = 0; offset < kv->bytes; offset += OWN_GRAN) {
            ownership_page_t *page;
            uvm_gpu_phys_address_t phys;
            if (o->count >= count || !uvm_mem_is_physically_contiguous(slot->slot_mem, offset, OWN_GRAN))
                goto invalid;
            phys = uvm_mem_gpu_physical(slot->slot_mem, gpu, offset, OWN_GRAN);
            if (phys.aperture != UVM_APERTURE_VID || !IS_ALIGNED(phys.address, OWN_GRAN))
                goto invalid;
            page = &o->pages[o->count++];
            page->pool = kv->pool_index;
            page->backing = slot->slot_mem;
            page->va[0] = kv->va_base + offset;
            page->va[1] = exp->va_base + offset;
            page->rw_pte = tree->hal->make_pte(phys.aperture, phys.address, UVM_PROT_READ_WRITE,
                                                UVM_MMU_PTE_FLAGS_CACHED);
            page->ro_pte = tree->hal->make_pte(phys.aperture, phys.address, UVM_PROT_READ_ONLY,
                                                UVM_MMU_PTE_FLAGS_CACHED);
        }
    }
    if (o->count != count)
        goto invalid;
    uvm_kvfree(peer);
    o->packed_mode = pack;
    o->expert_base = o->pages[0].va[1];
    if (pack) {
        // Require the entire destination range to be sealed and exclusive.
        for (i = 0; i < o->count; ++i) {
            o->by_slot[i] = i;
            if (o->pages[i].va[1] != o->expert_base + (NvU64)i * OWN_GRAN) {
                uvm_kvfree(o);
                return NV_ERR_INVALID_ARGUMENT;
            }
        }
    }
    session->ownership = o;
    return NV_OK;
invalid:
    uvm_kvfree(peer);
    uvm_kvfree(o);
    return NV_ERR_INVALID_ARGUMENT;
}

// Source indices are sorted by KV VA. The expert side covers exactly
// one contiguous interval, even when popping several groups at once.
static void ownership_counts(struct uvm_moe_ownership *o, ownership_profile_t *profile, NvU32 first)
{
    NvU32 pos[2] = {0, 0};
    NvU64 last = NV_U64_MAX;
    NvU64 t = NV_GETTIME();

    while (pos[0] < o->selected || pos[1] < o->selected) {
        NvU64 a = pos[0] < o->selected ? o->pages[o->indices[pos[0]]].va[0] : NV_U64_MAX;
        NvU64 b = pos[1] < o->selected ? o->expert_base + (NvU64)(first + pos[1]) * OWN_GRAN : NV_U64_MAX;
        NvU32 side = b < a;
        NvU32 i = pos[side]++;
        NvU64 va = min(a, b);
        NvU64 base = UVM_ALIGN_DOWN(va, UVM_PAGE_SIZE_2M);

        if (base != last)
            ++profile->va_blocks;
        last = base;
        if (!i || (!side && o->pages[o->indices[i - 1]].va[0] + OWN_GRAN != va)) {
            ++profile->va_runs;
            ++profile->pte_runs;
        }
        else if (va == base) {
            ++profile->pte_runs;
        }
    }
    profile->stats_ns += NV_GETTIME() - t;
}

static ownership_page_t *ownership_at(struct uvm_moe_ownership *o, NvU32 pos)
{
    return &o->pages[o->indices[pos]];
}

// The session, pool and VA-space write locks pin this layout only for
// the current ioctl. Rebuild runs even on QUERY (where the expert VAs
// may be permuted). Never extend one across a page table range.
static NV_STATUS ownership_resolve(uvm_moe_static_alias_session_t *session,
                                   uvm_gpu_t *gpu,
                                   uvm_page_tree_t *tree,
                                   ownership_profile_t *profile)
{
    struct uvm_moe_ownership *o = session->ownership;
    NvU32 i, side;
    uvm_moe_slot_pool_slot_t *previous = NULL;

    for (side = 0; side < 2; ++side) {
        i = 0;
        while (i < o->selected) {
            uvm_va_block_t *block;
            uvm_va_block_gpu_state_t *gs;
            ownership_page_t *run = NULL;
            NvU64 va = ownership_at(o, i)->va[side];
            NV_STATUS status = uvm_va_block_find(session->owner_va_space, va, &block);

            if (status != NV_OK)
                return status;
            if (!block || uvm_va_block_is_dead(block) || uvm_va_block_is_hmm(block) ||
                uvm_va_block_size(block) != UVM_PAGE_SIZE_2M || !IS_ALIGNED(block->start, UVM_PAGE_SIZE_2M))
                return NV_ERR_INVALID_STATE;

            uvm_mutex_lock(&block->lock);
            gs = uvm_va_block_gpu_state_get(block, gpu->id);
            if (!gs || gs->pte_is_2m || !gs->initialized_big || !gs->page_table_range_big.table ||
                gs->page_table_range_big.page_size != OWN_GRAN) {
                uvm_mutex_unlock(&block->lock);
                return NV_ERR_INVALID_STATE;
            }

            while (i < o->selected) {
                ownership_page_t *page = ownership_at(o, i);
                size_t index;
                uvm_va_block_region_t region;

                va = page->va[side];
                if (va < block->start || va > block->end)
                    break;
                index = (va - block->start) / OWN_GRAN;
                region = uvm_va_block_region_from_start_size(block, va, OWN_GRAN);
                if (index >= gs->page_table_range_big.entry_count || !test_bit(index, gs->big_ptes) ||
                    !uvm_page_mask_region_full(&gs->moe_slot_pte_bits, region)) {
                    status = NV_ERR_INVALID_STATE;
                    break;
                }
                if (side == UVM_OWNERSHIP_KV) {
                    uvm_moe_slot_pool_slot_t *slot = &g_uvm_moe_slot_pool[page->pool];

                    if (slot->slot_mem != page->backing ||
                        (slot != previous &&
                         (!slot->valid || slot->static_alias_session_id != session->session_id ||
                          slot->static_alias_poisoned || slot->owner_va_space != session->owner_va_space ||
                          slot->pte_gpu != gpu || !uvm_moe_slot_pool_slot_has_vidmem_backing(slot, gpu)))) {
                        status = NV_ERR_INVALID_STATE;
                        break;
                    }
                    previous = slot;
                }
                if (!run || run->va[side] + run->length[side] * OWN_GRAN != va) {
                    run = page;
                    run->block[side] = block;
                    run->length[side] = 0;
                }
                ++run->length[side];
                page->leaf[side] = uvm_page_table_range_entry_address(tree, &gs->page_table_range_big, index);
                ++i;
            }
            if (status == NV_OK) {
                NvU64 t = OWN_START(profile);
                status = uvm_tracker_wait(&block->tracker);
                OWN_ADD(profile, tracker_ns, t);
                if (profile)
                    ++profile->tracker_calls;
            }
            uvm_mutex_unlock(&block->lock);
            if (status != NV_OK)
                return status;
        }
    }
    return NV_OK;
}

static void ownership_metadata(struct uvm_moe_ownership *o, uvm_gpu_t *gpu, NvU32 side, uvm_prot_t prot)
{
    NvU32 i = 0;

    while (i < o->selected) {
        uvm_va_block_t *block = ownership_at(o, i)->block[side];
        uvm_va_block_gpu_state_t *gs;

        uvm_mutex_lock(&block->lock);
        gs = uvm_va_block_gpu_state_get(block, gpu->id);
        do {
            ownership_page_t *run = ownership_at(o, i);
            NvU32 n = min((NvU32)run->length[side], o->selected - i);
            uvm_va_block_region_t region = uvm_va_block_region_from_start_size(block, run->va[side], n * OWN_GRAN);

            if (prot == UVM_PROT_NONE)
                uvm_page_mask_region_clear(&gs->pte_bits[UVM_PTE_BITS_GPU_READ], region);
            else
                uvm_page_mask_region_fill(&gs->pte_bits[UVM_PTE_BITS_GPU_READ], region);
            if (prot == UVM_PROT_READ_WRITE)
                uvm_page_mask_region_fill(&gs->pte_bits[UVM_PTE_BITS_GPU_WRITE], region);
            else
                uvm_page_mask_region_clear(&gs->pte_bits[UVM_PTE_BITS_GPU_WRITE], region);
            i += n;
        } while (i < o->selected && ownership_at(o, i)->block[side] == block);

        if (uvm_page_mask_empty(&gs->pte_bits[UVM_PTE_BITS_GPU_READ]))
            uvm_processor_mask_clear(&block->mapped, gpu->id);
        else
            uvm_processor_mask_set(&block->mapped, gpu->id);
        uvm_mutex_unlock(&block->lock);
    }
}

// One ordered MEMOPS channel per phase. Each push ends with WFI/SYS,
// so the final invalidation covers all preceding PTE writes. A failed
// reservation still drains the last submitted push before rollback.
static NV_STATUS ownership_write(struct uvm_moe_ownership *o,
                                 uvm_gpu_t *gpu,
                                 uvm_page_tree_t *tree,
                                 NvU32 side,
                                 uvm_prot_t prot,
                                 NvU32 *batches,
                                 ownership_profile_t *profile)
{
    uvm_tracker_entry_t last = {0};
    uvm_tlb_batch_t tlbs;
    NvU32 i = 0;
    NvU64 t;
    NV_STATUS status = NV_OK;

    if (o->drain_failed)
        return NV_ERR_INVALID_STATE;

    uvm_tlb_batch_begin(tree, &tlbs);
    while (i < o->selected) {
        uvm_push_t push;
        uvm_pte_batch_t ptes;

        t = OWN_START(profile);
        if (last.channel)
            status = uvm_push_begin_on_channel(last.channel, &push, "Continue sealed 64K ownership transfer");
        else
            status = uvm_push_begin(gpu->channel_manager, UVM_CHANNEL_TYPE_MEMOPS, &push, "Transfer sealed 64K ownership");
        if (status != NV_OK)
            break;

        uvm_pte_batch_begin(&push, &ptes);
        do {
            ownership_page_t *run = ownership_at(o, i);
            NvU32 n = min((NvU32)run->length[side], o->selected - i);

            if (prot == UVM_PROT_NONE) {
                uvm_pte_batch_clear_ptes(&ptes, run->leaf[side], tree->hal->unmapped_pte(), sizeof(NvU64), n);
            }
            else {
                NvU32 j;
                for (j = 0; j < n; ++j) {
                    ownership_page_t *page = ownership_at(o, i + j);
                    o->values[j] = prot == UVM_PROT_READ_WRITE ? page->rw_pte : page->ro_pte;
                }
                uvm_pte_batch_write_ptes(&ptes, run->leaf[side], o->values, sizeof(NvU64), n);
            }
            // Once the batch overflows the HAL will invalidate the entire
            // address space. All ranges have the same depth and membar.
            if (tlbs.count <= UVM_TLB_BATCH_MAX_ENTRIES)
                uvm_tlb_batch_invalidate(&tlbs, run->va[side], n * OWN_GRAN, OWN_GRAN, UVM_MEMBAR_NONE);
            i += n;
            // Leave room for a pending CE op, another <=32-entry run,
            // final WFI, up to four invalidations, and channel epilogue.
        } while (i < o->selected && uvm_push_has_space(&push, 8192));

        uvm_pte_batch_end(&ptes);
        uvm_hal_wfi_membar(&push, UVM_MEMBAR_SYS);
        if (i == o->selected) {
            uvm_tlb_batch_end(&tlbs, &push, UVM_MEMBAR_SYS);
            ++*batches;
            if (profile) {
                if (tlbs.count > UVM_TLB_BATCH_MAX_ENTRIES || tlbs.total_ranges > gpu->parent->tlb_batch.max_ranges)
                    ++profile->tlb_all;
                else
                    profile->tlb_va += tlbs.count;
            }
        }
        OWN_ADD(profile, pte_build_ns, t);
        t = OWN_START(profile);
        uvm_push_end(&push);
        uvm_push_get_tracker_entry(&push, &last);
        OWN_ADD(profile, push_submit_ns, t);
        if (profile)
            ++profile->pushes;
    }
    if (last.channel) {
        NV_STATUS wait_status;
        t = OWN_START(profile);
        wait_status = uvm_tracker_wait_for_entry(&last);
        OWN_ADD(profile, push_wait_ns, t);
        if (profile)
            ++profile->waits;
        if (wait_status != NV_OK) {
            // Never submit an opposite grant if completion is uncertain.
            o->drain_failed = true;
            return wait_status;
        }
    }
    if (status != NV_OK)
        return status;

    t = OWN_START(profile);
    ownership_metadata(o, gpu, side, prot);
    OWN_ADD(profile, metadata_ns, t);
    return NV_OK;
}

// Diagnostic only. Read leaf entries into driver-private scratch and
// compare in-kernel. Never export physical addresses or page-table contents.
static NV_STATUS ownership_audit(struct uvm_moe_ownership *o, uvm_gpu_t *gpu,
                                 uvm_page_tree_t *tree, struct mm_struct *mm,
                                 ownership_profile_t *profile)
{
    uvm_mem_t *scratch;
    NvU64 *data;
    NvU32 first;
    NV_STATUS status;

    if (uvm_mmu_pte_size(tree, OWN_GRAN) != sizeof(NvU64))
        return NV_ERR_NOT_SUPPORTED;
    status = uvm_mem_alloc_sysmem_and_map_cpu_kernel(PAGE_SIZE, mm, &scratch);
    if (status != NV_OK)
        return status;
    status = uvm_mem_map_gpu_kernel(scratch, gpu);
    if (status != NV_OK)
        goto done;
    data = uvm_mem_get_cpu_addr_kernel(scratch);
    for (first = 0; first < o->count; first += 64) {
        NvU32 end = min(first + 64U, o->count);
        NvU32 i, side;
        uvm_push_t push;
        uvm_gpu_address_t dst = uvm_mem_gpu_address_virtual_kernel(scratch, gpu);
        status = uvm_push_begin(gpu->channel_manager, UVM_CHANNEL_TYPE_MEMOPS, &push,
                                "Audit isolated ownership leaves");
        if (status != NV_OK)
            goto done;
        for (i = first; i < end; ++i) {
            for (side = 0; side < 2; ++side) {
                uvm_gpu_address_t src = uvm_mmu_gpu_address(gpu, o->pages[i].leaf[side]);
                gpu->parent->ce_hal->memcopy(&push, dst, src, sizeof(NvU64));
                dst.address += sizeof(NvU64);
            }
        }
        status = uvm_push_end_and_wait(&push);
        if (status != NV_OK)
            goto done;
        for (i = first; i < end; ++i) {
            NvU32 active = test_bit(i, o->expert) ? 1 : 0;
            NvU32 offset = 2 * (i - first);
            if (data[offset + active] != o->pages[i].rw_pte ||
                data[offset + 1 - active] != tree->hal->unmapped_pte()) {
                status = NV_ERR_INVALID_STATE;
                goto done;
            }
        }
    }
    // Independent of the measured MOVE. Reuse audit scratch for four
    // 16-byte CE semaphore releases. Compare identical WFI/SYS fences
    // with and without repeated address-space invalidations.
    if (profile) {
        uvm_push_t push;
        NvU32 i, trial;
        NvU64 va = uvm_mem_gpu_address_virtual_kernel(scratch, gpu).address;

        status = uvm_push_begin(gpu->channel_manager, UVM_CHANNEL_TYPE_MEMOPS, &push, "TLB timestamp control");
        if (status != NV_OK)
            goto done;
        for (trial = 0; trial < 2; ++trial) {
            gpu->parent->ce_hal->semaphore_timestamp(&push, va + trial * 32);
            uvm_hal_wfi_membar(&push, UVM_MEMBAR_SYS);
            if (trial) {
                for (i = 0; i < 32; ++i)
                    gpu->parent->host_hal->tlb_invalidate_all(&push, uvm_page_tree_pdb_address(tree),
                                                              tree->hal->page_table_depth(OWN_GRAN), UVM_MEMBAR_SYS);
            }
            uvm_hal_wfi_membar(&push, UVM_MEMBAR_SYS);
            gpu->parent->ce_hal->semaphore_timestamp(&push, va + trial * 32 + 16);
        }
        status = uvm_push_end_and_wait(&push);
        if (status == NV_OK && data[3] > data[1] && data[7] > data[5]) {
            profile->gpu_control_ns = data[3] - data[1];
            profile->gpu_tlb_ns = data[7] - data[5];
            profile->gpu_tlb_count = 32;
        }
    }
done:
    uvm_mem_free(scratch);
    return status;
}

// Only swap unmapped destinations. The live prefix is immutable. Even
// a failed append leaves a bijection over the inactive suffix, so rollback
// requires no additional GPU operations or allocation.
static void ownership_append(struct uvm_moe_ownership *o, NvU32 first)
{
    NvU32 i;

    for (i = 0; i < o->selected; ++i) {
        NvU32 page = o->indices[i];
        NvU32 slot = first + i;
        NvU32 peer = o->by_slot[slot];
        NvU32 prev = (o->pages[page].va[1] - o->expert_base) / OWN_GRAN;

        o->pages[peer].va[1] = o->pages[page].va[1];
        o->pages[page].va[1] = o->expert_base + (NvU64)slot * OWN_GRAN;
        o->by_slot[prev] = peer;
        o->by_slot[slot] = page;
    }
}

static NV_STATUS ownership_restore_aliases(uvm_moe_static_alias_session_t *session, uvm_gpu_t *gpu)
{
    struct uvm_moe_ownership *o = session->ownership;
    uvm_gpu_va_space_t *gvs = session->owner_va_space->gpu_va_spaces[uvm_id_gpu_index(gpu->id)];
    NvU32 i, batches = 0;
    NV_STATUS status;

    if (!gvs || uvm_gpu_va_space_state(gvs) != UVM_GPU_VA_SPACE_STATE_ACTIVE)
        return NV_ERR_INVALID_DEVICE;
    if (o->packed_mode) {
        for (i = 0; i < o->count; ++i) {
            o->pages[i].va[1] = o->expert_base + (NvU64)i * OWN_GRAN;
            o->by_slot[i] = i;
        }
    }
    o->selected = o->count;
    for (i = 0; i < o->count; ++i)
        o->indices[i] = i;
    status = ownership_resolve(session, gpu, &gvs->page_tables, NULL);
    if (status == NV_OK)
        status = ownership_write(o, gpu, &gvs->page_tables, 1, UVM_PROT_READ_ONLY, &batches, NULL);
    if (status == NV_OK)
        status = ownership_write(o, gpu, &gvs->page_tables, 0, UVM_PROT_READ_WRITE, &batches, NULL);
    if (status == NV_OK) {
        uvm_kvfree(o);
        session->ownership = NULL;
    }
    return status;
}

static NV_STATUS ownership_transfer(ownership_request_t *p, struct file *filp,
                                    unsigned long *delta, bool pack)
{
    uvm_va_space_t *space = uvm_va_space_get(filp);
    uvm_moe_static_alias_session_t *session;
    uvm_gpu_va_space_t *gvs;
    uvm_gpu_t *gpu;
    uvm_page_tree_t *tree;
    struct mm_struct *mm;
    struct uvm_moe_ownership *o;
    NvU64 started = NV_GETTIME();
    NvU64 t;
    ownership_profile_t *profile = NULL;
    NvU32 allowed = UVM_OWNERSHIP_TEST_ABORT | UVM_OWNERSHIP_QUIESCED;
    NvU32 i;
    NV_STATUS status = NV_ERR_INVALID_ARGUMENT;
    NV_STATUS rollback;
    bool prepare = p->operation == UVM_OWNERSHIP_PREPARE;
    NvU32 first = 0;
    NvU32 limit = pack ? UVM_PACK_MAX_PAGES : UVM_OWNERSHIP_MAX_PAGES;

    BUILD_BUG_ON(sizeof(*p) != 584);
    BUILD_BUG_ON(sizeof(*profile) > sizeof(p->pages));
    if (pack && (p->flags & UVM_PACK_PROFILE)) {
        profile = (ownership_profile_t *)p->pages;
        profile->version = 1;
        allowed |= UVM_PACK_PROFILE;
    }
    p->changed = p->tlb_batches = p->rolled_back = p->poisoned = p->page_count = 0;
    if (p->version != 1 || p->struct_size != sizeof(*p) ||
        !(p->flags & UVM_OWNERSHIP_QUIESCED) ||
        (p->flags & ~allowed) ||
        (p->operation != UVM_OWNERSHIP_MOVE && (p->flags & UVM_OWNERSHIP_TEST_ABORT)))
        return NV_ERR_INVALID_ARGUMENT;


    mutex_lock(&g_uvm_moe_slot_plan_lock);
    session = uvm_moe_static_alias_find_locked(space, p->session_id);
    if (!session || !session->sealed || session->parked || session->poisoned) {
        status = NV_ERR_INVALID_STATE;
        goto unlock;
    }
    gpu = uvm_va_space_retain_gpu_by_uuid(space, &session->gpu_uuid);
    if (!gpu) {
        status = NV_ERR_INVALID_DEVICE;
        goto unlock;
    }
    mm = uvm_va_space_mm_or_current_retain_lock(space);
    uvm_va_space_down_write(space);
    mutex_lock(&g_uvm_moe_slot_pool_lock);
    OWN_ADD(profile, lock_ns, started);
    gvs = space->gpu_va_spaces[uvm_id_gpu_index(gpu->id)];
    if (!gvs || uvm_gpu_va_space_state(gvs) != UVM_GPU_VA_SPACE_STATE_ACTIVE) {
        status = NV_ERR_INVALID_DEVICE;
        goto out;
    }
    tree = &gvs->page_tables;
    if (prepare) {
        if (session->ownership || p->generation || !bitmap_empty(delta, limit))
            goto out;
        status = ownership_prepare(session, gpu, tree, pack);
        if (status != NV_OK)
            goto out;
        bitmap_set(delta, 0, session->ownership->count);
    }
    o = session->ownership;
    if (!o || o->packed_mode != pack)
        goto out;
    if (p->operation == UVM_OWNERSHIP_QUERY) {
        o->selected = o->count;
        for (i = 0; i < o->count; ++i)
            o->indices[i] = i;
        status = ownership_resolve(session, gpu, tree, profile);
        if (status == NV_OK)
            status = ownership_audit(o, gpu, tree, mm, profile);
        if (status != NV_OK)
            session->poisoned = NV_TRUE;
        goto out;
    }
    t = OWN_START(profile);
    if (!prepare && (p->operation != UVM_OWNERSHIP_MOVE || p->generation != o->generation ||
                     p->old_owner > 1 || p->new_owner != 1 - p->old_owner ||
                     o->generation == NV_U64_MAX))
        goto out;

    o->selected = 0;
    for_each_set_bit(i, delta, limit) {
        if (i >= o->count || (!prepare && (!!test_bit(i, o->expert)) != p->old_owner))
            goto out;
        o->indices[o->selected++] = i;
    }
    if (!o->selected)
        goto out;
    if (pack && !prepare) {
        first = bitmap_weight(o->expert, o->count);
        if (p->old_owner == UVM_OWNERSHIP_KV) {
            if (o->selected > o->count - first)
                goto out;
            OWN_ADD(profile, bitmap_ns, t);
            t = OWN_START(profile);
            ownership_append(o, first);
            OWN_ADD(profile, permute_ns, t);
            t = OWN_START(profile);
        }
        else {
            if (o->selected > first)
                goto out;
            first -= o->selected;
            // No holes in the live expert VA. Check before any PTE write.
            for (i = first; i < first + o->selected; ++i) {
                if (!test_bit(o->by_slot[i], delta))
                    goto out;
            }
        }
    }
    OWN_ADD(profile, bitmap_ns, t);
    if (profile && !prepare)
        ownership_counts(o, profile, first);
    t = OWN_START(profile);
    status = ownership_resolve(session, gpu, tree, profile);
    if (profile)
        profile->resolve_ns = NV_GETTIME() - t - profile->tracker_ns;
    if (status != NV_OK)
        goto discard_prepare;

    if (prepare) {
        status = ownership_write(o, gpu, tree, UVM_OWNERSHIP_EXPERT, UVM_PROT_NONE, &p->tlb_batches, profile);
        if (status != NV_OK) {
            rollback = ownership_write(o, gpu, tree, UVM_OWNERSHIP_EXPERT, UVM_PROT_READ_ONLY, &p->tlb_batches, profile);
            if (rollback != NV_OK)
                session->poisoned = NV_TRUE;
            goto discard_prepare;
        }
    }
    else {
        status = ownership_write(o, gpu, tree, p->old_owner, UVM_PROT_NONE, &p->tlb_batches, profile);
        if (status == NV_OK && (p->flags & UVM_OWNERSHIP_TEST_ABORT)) {
            // Exercise rollback after a partial grant as well as a revoke.
            NvU32 selected = o->selected;
            o->selected = min(selected, OWN_BATCH);
            status = ownership_write(o, gpu, tree, p->new_owner, UVM_PROT_READ_WRITE, &p->tlb_batches, profile);
            o->selected = selected;
            if (status == NV_OK)
                status = NV_ERR_INVALID_STATE;
        }
        if (status == NV_OK)
            status = ownership_write(o, gpu, tree, p->new_owner, UVM_PROT_READ_WRITE, &p->tlb_batches, profile);
        if (status != NV_OK) {
            // Revoke even a partially installed target before restoring the source.
            rollback = ownership_write(o, gpu, tree, p->new_owner, UVM_PROT_NONE, &p->tlb_batches, profile);
            if (rollback == NV_OK)
                rollback = ownership_write(o, gpu, tree, p->old_owner, UVM_PROT_READ_WRITE, &p->tlb_batches, profile);
            if (rollback != NV_OK) {
                session->poisoned = NV_TRUE;
                status = rollback;
            }
            else {
                p->rolled_back = 1;
            }
            goto out;
        }
    }
    t = OWN_START(profile);
    if (!prepare)
        bitmap_xor(o->expert, o->expert, delta, o->count);
    ++o->generation;
    p->changed = o->selected;
    OWN_ADD(profile, commit_ns, t);
    goto out;

discard_prepare:
    if (prepare && !session->poisoned) {
        uvm_kvfree(o);
        session->ownership = NULL;
    }
out:
    if (session->ownership && session->ownership->packed_mode == pack) {
        p->generation = session->ownership->generation;
        p->page_count = session->ownership->count;
        memcpy(delta, session->ownership->expert, limit / 8);
    }
    p->poisoned = session->poisoned;
    mutex_unlock(&g_uvm_moe_slot_pool_lock);
    uvm_va_space_up_write(space);
    uvm_va_space_mm_or_current_release_unlock(space, mm);
    uvm_gpu_release(gpu);
unlock:
    mutex_unlock(&g_uvm_moe_slot_plan_lock);
    p->wall_ns = NV_GETTIME() - started;
    return status;
}

static NV_STATUS uvm_api_transfer_physical_ownership(ownership_request_t *p, struct file *filp)
{
    return ownership_transfer(p, filp, (unsigned long *)p->pages, false);
}

static NV_STATUS uvm_api_pack_physical_ownership(UVM_PACK_PHYSICAL_OWNERSHIP_PARAMS *p,
                                                  struct file *filp)
{
    if (memchr_inv(p->request.pages, 0, sizeof(p->request.pages)))
        return NV_ERR_INVALID_ARGUMENT;
    return ownership_transfer(&p->request, filp, (unsigned long *)p->pages, true);
}
