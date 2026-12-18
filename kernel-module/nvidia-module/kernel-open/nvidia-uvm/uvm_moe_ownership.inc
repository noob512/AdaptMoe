// SPDX-License-Identifier: MIT
// Included by uvm.c. Only sealed pairs of 64 KiB slot aliases are eligible.
// Lock order is identical to DESTROY. Both reservations stay fault-guarded
// for the lifetime of the session, including while a leaf is inaccessible.
#define OWN_GRAN UVM_PAGE_SIZE_64K
#define OWN_BATCH 256U
typedef UVM_TRANSFER_PHYSICAL_OWNERSHIP_PARAMS ownership_request_t;

typedef struct
{
    NvU64 va[2];
    NvU64 rw_pte;
    NvU64 ro_pte;
    NvU32 pool;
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
    NvU64 expert_base;
    DECLARE_BITMAP(expert, UVM_PACK_MAX_PAGES);
    NvU32 indices[UVM_PACK_MAX_PAGES];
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

static NV_STATUS ownership_resolve(uvm_moe_static_alias_session_t *session,
                                   uvm_gpu_t *gpu,
                                   uvm_page_tree_t *tree)
{
    struct uvm_moe_ownership *o = session->ownership;
    NvU32 i, side;
    for (i = 0; i < o->selected; ++i) {
        ownership_page_t *page = &o->pages[o->indices[i]];
        uvm_moe_slot_pool_slot_t *slot = &g_uvm_moe_slot_pool[page->pool];

        if (!slot->valid || slot->static_alias_session_id != session->session_id ||
            slot->slot_mem != page->backing || slot->static_alias_poisoned ||
            slot->owner_va_space != session->owner_va_space || slot->pte_gpu != gpu ||
            !uvm_moe_slot_pool_slot_has_vidmem_backing(slot, gpu))
            return NV_ERR_INVALID_STATE;
        for (side = 0; side < 2; ++side) {
            uvm_va_block_t *block;
            uvm_va_block_gpu_state_t *gs;
            uvm_va_block_region_t region;
            size_t index;
            NvU64 va = page->va[side];
            NV_STATUS status = uvm_va_block_find(session->owner_va_space, va, &block);

            if (status != NV_OK)
                return status;
            if (!block || uvm_va_block_is_dead(block) || uvm_va_block_is_hmm(block) ||
                uvm_va_block_size(block) != UVM_PAGE_SIZE_2M || !IS_ALIGNED(block->start, UVM_PAGE_SIZE_2M))
                return NV_ERR_INVALID_STATE;
            index = (va - block->start) / OWN_GRAN;
            region = uvm_va_block_region_from_start_size(block, va, OWN_GRAN);
            uvm_mutex_lock(&block->lock);
            gs = uvm_va_block_gpu_state_get(block, gpu->id);
            if (!gs || gs->pte_is_2m || !gs->initialized_big || !gs->page_table_range_big.table ||
                gs->page_table_range_big.page_size != OWN_GRAN || !test_bit(index, gs->big_ptes) ||
                !uvm_page_mask_region_full(&gs->moe_slot_pte_bits, region)) {
                status = NV_ERR_INVALID_STATE;
            }
            else {
                page->block[side] = block;
                page->leaf[side] = uvm_page_table_range_entry_address(tree, &gs->page_table_range_big, index);
                status = uvm_tracker_wait(&block->tracker);
            }
            uvm_mutex_unlock(&block->lock);
            if (status != NV_OK)
                return status;
        }
    }
    return NV_OK;
}

// Each pass completes, including invalidation, before the opposite side
// can be made writable. No new table or data backing is allocated here.
static NV_STATUS ownership_write(struct uvm_moe_ownership *o,
                                 uvm_gpu_t *gpu,
                                 uvm_page_tree_t *tree,
                                 NvU32 side,
                                 uvm_prot_t prot,
                                 NvU32 *batches)
{
    NvU32 first;
    for (first = 0; first < o->selected; first += OWN_BATCH) {
        uvm_push_t push;
        uvm_pte_batch_t ptes;
        uvm_tlb_batch_t tlbs;
        NvU32 end = min(first + OWN_BATCH, o->selected);
        NvU32 i;
        NV_STATUS status = uvm_push_begin(gpu->channel_manager, UVM_CHANNEL_TYPE_MEMOPS,
                                           &push, "Transfer sealed 64K slot ownership");
        if (status != NV_OK)
            return status;
        uvm_tlb_batch_begin(tree, &tlbs);
        uvm_pte_batch_begin(&push, &ptes);
        for (i = first; i < end; ++i) {
            ownership_page_t *page = &o->pages[o->indices[i]];
            NvU64 value = prot == UVM_PROT_NONE ? tree->hal->unmapped_pte() :
                          (prot == UVM_PROT_READ_WRITE ? page->rw_pte : page->ro_pte);
            uvm_pte_batch_write_pte(&ptes, page->leaf[side], value, uvm_mmu_pte_size(tree, OWN_GRAN));
            uvm_tlb_batch_invalidate(&tlbs, page->va[side], OWN_GRAN, OWN_GRAN, UVM_MEMBAR_NONE);
        }
        uvm_pte_batch_end(&ptes);
        uvm_hal_wfi_membar(&push, UVM_MEMBAR_SYS);
        uvm_tlb_batch_end(&tlbs, &push, UVM_MEMBAR_SYS);
        status = uvm_push_end_and_wait(&push);
        ++*batches;
        if (status != NV_OK)
            return status;

        for (i = first; i < end; ++i) {
            ownership_page_t *page = &o->pages[o->indices[i]];
            uvm_va_block_t *block = page->block[side];
            uvm_va_block_gpu_state_t *gs;
            uvm_va_block_region_t region = uvm_va_block_region_from_start_size(block, page->va[side], OWN_GRAN);
            uvm_mutex_lock(&block->lock);
            gs = uvm_va_block_gpu_state_get(block, gpu->id);
            if (prot == UVM_PROT_NONE)
                uvm_page_mask_region_clear(&gs->pte_bits[UVM_PTE_BITS_GPU_READ], region);
            else
                uvm_page_mask_region_fill(&gs->pte_bits[UVM_PTE_BITS_GPU_READ], region);
            if (prot == UVM_PROT_READ_WRITE)
                uvm_page_mask_region_fill(&gs->pte_bits[UVM_PTE_BITS_GPU_WRITE], region);
            else
                uvm_page_mask_region_clear(&gs->pte_bits[UVM_PTE_BITS_GPU_WRITE], region);
            if (uvm_page_mask_empty(&gs->pte_bits[UVM_PTE_BITS_GPU_READ]))
                uvm_processor_mask_clear(&block->mapped, gpu->id);
            else
                uvm_processor_mask_set(&block->mapped, gpu->id);
            uvm_mutex_unlock(&block->lock);
        }
    }
    return NV_OK;
}

// Diagnostic only. Read leaf entries into driver-private scratch and
// compare in-kernel. Never export physical addresses or page-table contents.
static NV_STATUS ownership_audit(struct uvm_moe_ownership *o, uvm_gpu_t *gpu,
                                 uvm_page_tree_t *tree, struct mm_struct *mm)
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
done:
    uvm_mem_free(scratch);
    return status;
}

// Only called when every consumer leaf is unmapped. Keep a bijection over
// inactive leaves too, so QUERY can audit both aliases and DESTROY can undo it.
static void ownership_permute(struct uvm_moe_ownership *o, const unsigned long *mask)
{
    NvU32 i, selected = 0, rest = o->selected;
    for (i = 0; i < o->count; ++i) {
        NvU32 dst = !mask ? i : (test_bit(i, mask) ? selected++ : rest++);
        o->pages[i].va[1] = o->expert_base + (NvU64)dst * OWN_GRAN;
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
    if (o->packed_mode)
        ownership_permute(o, NULL);
    o->selected = o->count;
    for (i = 0; i < o->count; ++i)
        o->indices[i] = i;
    status = ownership_resolve(session, gpu, &gvs->page_tables);
    if (status == NV_OK)
        status = ownership_write(o, gpu, &gvs->page_tables, 1, UVM_PROT_READ_ONLY, &batches);
    if (status == NV_OK)
        status = ownership_write(o, gpu, &gvs->page_tables, 0, UVM_PROT_READ_WRITE, &batches);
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
    NvU32 i;
    NV_STATUS status = NV_ERR_INVALID_ARGUMENT;
    NV_STATUS rollback;
    bool prepare = p->operation == UVM_OWNERSHIP_PREPARE;
    NvU32 limit = pack ? UVM_PACK_MAX_PAGES : UVM_OWNERSHIP_MAX_PAGES;

    BUILD_BUG_ON(sizeof(*p) != 584);
    p->changed = p->tlb_batches = p->rolled_back = p->poisoned = p->page_count = 0;
    if (p->version != 1 || p->struct_size != sizeof(*p) ||
        !(p->flags & UVM_OWNERSHIP_QUIESCED) ||
        (p->flags & ~(UVM_OWNERSHIP_TEST_ABORT | UVM_OWNERSHIP_QUIESCED)) ||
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
        status = ownership_resolve(session, gpu, tree);
        if (status == NV_OK)
            status = ownership_audit(o, gpu, tree, mm);
        if (status != NV_OK)
            session->poisoned = NV_TRUE;
        goto out;
    }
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
        if (p->old_owner == UVM_OWNERSHIP_KV) {
            if (!bitmap_empty(o->expert, o->count))
                goto out;
            ownership_permute(o, delta);
        }
        else if (!bitmap_equal(o->expert, delta, o->count)) {
            goto out;
        }
    }
    status = ownership_resolve(session, gpu, tree);
    if (status != NV_OK)
        goto discard_prepare;

    if (prepare) {
        status = ownership_write(o, gpu, tree, UVM_OWNERSHIP_EXPERT, UVM_PROT_NONE, &p->tlb_batches);
        if (status != NV_OK) {
            rollback = ownership_write(o, gpu, tree, UVM_OWNERSHIP_EXPERT, UVM_PROT_READ_ONLY, &p->tlb_batches);
            if (rollback != NV_OK)
                session->poisoned = NV_TRUE;
            goto discard_prepare;
        }
    }
    else {
        status = ownership_write(o, gpu, tree, p->old_owner, UVM_PROT_NONE, &p->tlb_batches);
        if (status == NV_OK && (p->flags & UVM_OWNERSHIP_TEST_ABORT)) {
            // Exercise rollback after a partial grant as well as a revoke.
            NvU32 selected = o->selected;
            o->selected = min(selected, OWN_BATCH);
            status = ownership_write(o, gpu, tree, p->new_owner, UVM_PROT_READ_WRITE, &p->tlb_batches);
            o->selected = selected;
            if (status == NV_OK)
                status = NV_ERR_INVALID_STATE;
        }
        if (status == NV_OK)
            status = ownership_write(o, gpu, tree, p->new_owner, UVM_PROT_READ_WRITE, &p->tlb_batches);
        if (status != NV_OK) {
            // Revoke even a partially installed target before restoring the source.
            rollback = ownership_write(o, gpu, tree, p->new_owner, UVM_PROT_NONE, &p->tlb_batches);
            if (rollback == NV_OK)
                rollback = ownership_write(o, gpu, tree, p->old_owner, UVM_PROT_READ_WRITE, &p->tlb_batches);
            if (rollback != NV_OK) {
                session->poisoned = NV_TRUE;
                status = rollback;
            }
            else {
                p->rolled_back = 1;
            }
            goto out;
        }
        bitmap_xor(o->expert, o->expert, delta, o->count);
    }
    ++o->generation;
    p->changed = o->selected;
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
