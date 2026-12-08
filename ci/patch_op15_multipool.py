#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
op15 multi-pool sharding (jz24)

Problem
-------
op15 (gat45/ggml-hexagon-op15) pre-allocates ONE contiguous ION mempool at
startup and maps it into the DSP with a single HAP_mmap2(). On SM8850 / HTP v81
a single mapping tops out at ~3960 MiB (measured: 3960 registers, 4024 fails
with dsp_register_rpcmem 0x80000401).

hex_tensor_desc.data_offset is uint32_t, so a single pool can never exceed
4 GiB regardless of the extended-VA flag -- the offset itself would wrap.

When a model is larger than the pool, alloc_buffer() falls back to a CPU
buffer. set_tensor() only repacks weights that live inside the pool, so those
weights keep the RAW ggml layout while still being fed to tiled HMX kernels.
Result: "Error: Compute error." (jz23 adds a MMID guard to make that degrade
gracefully instead of crashing, but the layers still run on the CPU).

Fix
---
Shard the pool: allocate up to HEX_MAX_POOLS independent ION pools, each
<= the single-mapping limit, and register each one separately on the DSP.
A tensor descriptor now carries pool_id so the DSP picks the right base VA.

Design notes
------------
* AP side keeps a *logical* offset space: pool i covers
  [i * pool_stride, (i+1) * pool_stride). The existing bump allocator,
  best-fit reuse, region split/coalesce and Phase-5 mirror logic all operate
  on logical offsets and need no restructuring -- only the base-pointer
  lookup and the "is this pointer inside the pool" range test change.
* pool_id is threaded through hex_tensor_desc as a new uint32_t field
  appended after data_len. Both AP (fastrpc.cpp) and DSP (entry.c) include
  htp/dsp-ctx.h, so the struct stays in sync without an IDL change.
* The DSP keeps an array of base VAs. register_rpcmem() appends instead of
  overwriting; the single-pool path is pool 0, so behaviour is unchanged
  when only one pool is configured.
* Guards: if any pool fails to allocate/map/register, we keep the pools that
  did succeed and continue with those. With n_pools == 1 this degenerates to
  the original single-pool behaviour.

Env
---
  GGML_HEXAGON_MEMPOOL_POOLS=N   number of pools to shard into (default 1)
  GGML_HEXAGON_MEMPOOL_MIB=...   per-pool target size in MiB (existing knob)

Usage
-----
  python3 patch_op15_multipool.py            # apply
  python3 patch_op15_multipool.py --check    # verify anchors, do not write
"""

import pathlib
import sys

ROOT = pathlib.Path(".")
F = ROOT / "ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp"
E = ROOT / "ggml/src/ggml-hexagon/htp/entry.c"
H = ROOT / "ggml/src/ggml-hexagon/htp/dsp-ctx.h"

MARK = "op15-ci] multipool"

# --------------------------------------------------------------------------
# dsp-ctx.h -- shared by AP and DSP
# --------------------------------------------------------------------------

# [H1] max pools + pool stride constant
H1_OLD = """#define HEX_BATCH_ALIGN                 128"""
H1_NEW = """/* [op15-ci] multipool: max number of independent ION pools sharded across
 * the single-mapping limit. Each pool is registered separately on the DSP. */
#define HEX_MAX_POOLS                   4

#define HEX_BATCH_ALIGN                 128"""

# [H2] pool_id in the tensor descriptor
H2_OLD = """    uint32_t data_offset;     /* byte offset of data in mempool */
    uint32_t data_len;        /* data length in bytes */
} hex_tensor_desc;"""
H2_NEW = """    uint32_t data_offset;     /* byte offset of data in mempool */
    uint32_t data_len;        /* data length in bytes */
    uint32_t pool_id;         /* [op15-ci] multipool: which pool base to add */
} hex_tensor_desc;"""

# [H3] pool base array on the DSP context
H3_OLD = """    // mempool
    void * mempool_dsp_base;
    size_t mempool_dsp_size;"""
H3_NEW = """    // mempool
    // [op15-ci] multipool: pool 0 keeps the historical field names so every
    // existing single-pool read stays valid; pools 1..N-1 live in the array.
    void * mempool_dsp_base;
    size_t mempool_dsp_size;
    void * mempool_dsp_base_arr[HEX_MAX_POOLS];
    size_t mempool_dsp_size_arr[HEX_MAX_POOLS];
    uint32_t mempool_n_pools;"""

# --------------------------------------------------------------------------
# entry.c -- DSP side
# --------------------------------------------------------------------------

# [E1] register_rpcmem appends instead of overwriting
E1_OLD = """AEEResult ggml_htp_register_rpcmem(remote_handle64 h, uint32_t ion_fd, uint32_t size_lo, uint32_t size_hi) {
    g_dsp_ctx = (struct dsp_context *)h;
    if (!g_dsp_ctx) return AEE_EBADPARM;
    int32_t fd = (int32_t)ion_fd;
    uint64_t size = ((uint64_t)size_hi << 32) | (uint64_t)size_lo;

    GGMLHEXAGON_LOG_INFO("[ION-REG] fd=%d, size=%llu bytes (%dMB)",
                         fd, (unsigned long long)size, (int32_t)(size >> 20));

    int64_t t0_mmap = ggml_time_us();
#if __HVX_ARCH__ > 73
    void * va = HAP_mmap2(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#else
    void * va = HAP_mmap(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#endif
    int64_t dt_mmap = ggml_time_us() - t0_mmap;

    if (va == NULL || va == (void *)-1) {
        g_dsp_ctx->mempool_dsp_base = NULL;
        GGMLHEXAGON_LOG_ERROR("[ION-REG] HAP_mmap2 FAILED: returned %p (fd=%d, size=%llu)", va, fd, (unsigned long long)size);
        return AEE_EFAILED;
    }

    g_dsp_ctx->mempool_dsp_base = va;
    g_dsp_ctx->mempool_dsp_size = (size_t)size;
    // Use FARF(ALWAYS) so the timing log is visible via adb logcat on all builds
    FARF(ALWAYS, "[ION-REG] HAP_mmap2 OK: va=%p (fd=%d, size=%zuMB, time=%lld us)", va, fd, g_dsp_ctx->mempool_dsp_size / (1024*1024), (long long)dt_mmap);

    return AEE_SUCCESS;
}"""

E1_NEW = """AEEResult ggml_htp_register_rpcmem(remote_handle64 h, uint32_t ion_fd, uint32_t size_lo, uint32_t size_hi) {
    g_dsp_ctx = (struct dsp_context *)h;
    if (!g_dsp_ctx) return AEE_EBADPARM;
    int32_t fd = (int32_t)ion_fd;
    uint64_t size = ((uint64_t)size_hi << 32) | (uint64_t)size_lo;

    /* [op15-ci] multipool: each call appends one more pool. The AP side calls
     * this once per pool. Slot 0 is the historical single-pool slot. */
    uint32_t pid = g_dsp_ctx->mempool_n_pools;
    if (pid >= HEX_MAX_POOLS) {
        GGMLHEXAGON_LOG_ERROR("[ION-REG] pool slot %u exceeds HEX_MAX_POOLS=%d", pid, HEX_MAX_POOLS);
        return AEE_EBADPARM;
    }

    GGMLHEXAGON_LOG_INFO("[ION-REG] pool=%u fd=%d, size=%llu bytes (%dMB)",
                         pid, fd, (unsigned long long)size, (int32_t)(size >> 20));

    int64_t t0_mmap = ggml_time_us();
#if __HVX_ARCH__ > 73
    void * va = HAP_mmap2(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#else
    void * va = HAP_mmap(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#endif
    int64_t dt_mmap = ggml_time_us() - t0_mmap;

    if (va == NULL || va == (void *)-1) {
        /* Leave earlier pools intact -- the AP side keeps using whatever
         * registered successfully and only shrinks its usable capacity. */
        GGMLHEXAGON_LOG_ERROR("[ION-REG] pool=%u HAP_mmap2 FAILED: returned %p (fd=%d, size=%llu)",
                              pid, va, fd, (unsigned long long)size);
        return AEE_EFAILED;
    }

    g_dsp_ctx->mempool_dsp_base_arr[pid] = va;
    g_dsp_ctx->mempool_dsp_size_arr[pid] = (size_t)size;
    g_dsp_ctx->mempool_n_pools           = pid + 1;
    if (pid == 0) {
        g_dsp_ctx->mempool_dsp_base = va;
        g_dsp_ctx->mempool_dsp_size = (size_t)size;
    }
    // Use FARF(ALWAYS) so the timing log is visible via adb logcat on all builds
    FARF(ALWAYS, "[ION-REG] pool=%u HAP_mmap2 OK: va=%p (fd=%d, size=%zuMB, time=%lld us)",
         pid, va, fd, g_dsp_ctx->mempool_dsp_size_arr[pid] / (1024*1024), (long long)dt_mmap);

    return AEE_SUCCESS;
}"""

# [E2] base lookup helper + pre-convert loop honours pool_id
E2_OLD = """    const char * base = (const char *)g_dsp_ctx->mempool_dsp_base;"""
E2_NEW = """    /* [op15-ci] multipool: pool 0 is the common case; keep the fast path. */
    const char * base = (const char *)g_dsp_ctx->mempool_dsp_base;
    const uint32_t n_pools = g_dsp_ctx->mempool_n_pools ? g_dsp_ctx->mempool_n_pools : 1;"""

# [E3] per-tensor base resolution in the pre-convert loop
E3_OLD = """    for (uint32_t ti = 0; ti < hdr->n_tensors; ti++) {
        hex_tensor_to_dsptensor(&tens[ti], base, &g_dsp_ctx->pre_dt[ti]);
        hex_tensor_to_htp_tensor(&tens[ti], base, &g_dsp_ctx->pre_ht[ti]);
    }"""
E3_NEW = """    for (uint32_t ti = 0; ti < hdr->n_tensors; ti++) {
        /* [op15-ci] multipool: resolve the base VA for this tensor's pool. */
        uint32_t pid = tens[ti].pool_id;
        if (pid >= n_pools) {
            GGMLHEXAGON_LOG_ERROR("tensor %u: pool_id=%u >= n_pools=%u", ti, pid, n_pools);
            return AEE_EBADPARM;
        }
        const char * tbase = (pid == 0) ? base
                                        : (const char *)g_dsp_ctx->mempool_dsp_base_arr[pid];
        hex_tensor_to_dsptensor(&tens[ti], tbase, &g_dsp_ctx->pre_dt[ti]);
        hex_tensor_to_htp_tensor(&tens[ti], tbase, &g_dsp_ctx->pre_ht[ti]);
    }"""

# [E4] bounds check per pool
E4_OLD = """    for (uint32_t ti = 0; ti < hdr->n_tensors; ti++) {
        const uint32_t off = tens[ti].data_offset;
        const uint32_t len = tens[ti].data_len;
        if (off >= g_dsp_ctx->mempool_dsp_size || len > g_dsp_ctx->mempool_dsp_size - off) {
            GGMLHEXAGON_LOG_ERROR("tensor %u: range out of bounds off=%u len=%u pool=%zu",
                                  ti, off, len, (size_t)g_dsp_ctx->mempool_dsp_size);
            return AEE_EBADPARM;
        }
    }"""
E4_NEW = """    for (uint32_t ti = 0; ti < hdr->n_tensors; ti++) {
        const uint32_t off = tens[ti].data_offset;
        const uint32_t len = tens[ti].data_len;
        /* [op15-ci] multipool: bounds-check against this tensor's own pool. */
        const uint32_t pid  = tens[ti].pool_id;
        const size_t   psize = (pid == 0) ? g_dsp_ctx->mempool_dsp_size
                                          : (pid < HEX_MAX_POOLS ? g_dsp_ctx->mempool_dsp_size_arr[pid] : 0);
        if (pid >= HEX_MAX_POOLS || psize == 0 ||
            off >= psize || len > psize - off) {
            GGMLHEXAGON_LOG_ERROR("tensor %u: range out of bounds off=%u len=%u pool=%u size=%zu",
                                  ti, off, len, pid, psize);
            return AEE_EBADPARM;
        }
    }"""

# [E5] read-probe uses the right pool base
E5_OLD = """        uint32_t last_off = tens[ops[hdr->n_ops - 1].dst_idx[0]].data_offset;
        if (last_off < g_dsp_ctx->mempool_dsp_size && g_dsp_ctx->mempool_dsp_size - last_off > 4)
            (void) *(volatile const int *)(base + last_off);"""
E5_NEW = """        uint32_t last_off = tens[ops[hdr->n_ops - 1].dst_idx[0]].data_offset;
        uint32_t last_pid = tens[ops[hdr->n_ops - 1].dst_idx[0]].pool_id;
        /* [op15-ci] multipool: probe against the owning pool. */
        const char * lbase = (last_pid == 0) ? base
                                             : (const char *)g_dsp_ctx->mempool_dsp_base_arr[last_pid];
        const size_t lsize = (last_pid == 0) ? g_dsp_ctx->mempool_dsp_size
                                             : g_dsp_ctx->mempool_dsp_size_arr[last_pid];
        if (lbase != NULL && last_off < lsize && lsize - last_off > 4)
            (void) *(volatile const int *)(lbase + last_off);"""

# [E6] base-not-registered check covers all pools
E6_OLD = """    if (g_dsp_ctx->mempool_dsp_base == NULL) {
        GGMLHEXAGON_LOG_ERROR("ION base not registered");
        return AEE_EBADPARM;
    }"""
E6_NEW = """    if (g_dsp_ctx->mempool_dsp_base == NULL) {
        GGMLHEXAGON_LOG_ERROR("ION base not registered");
        return AEE_EBADPARM;
    }
    /* [op15-ci] multipool: a batch may reference pools 1..N-1. */
    for (uint32_t pi = 1; pi < g_dsp_ctx->mempool_n_pools; pi++) {
        if (g_dsp_ctx->mempool_dsp_base_arr[pi] == NULL) {
            GGMLHEXAGON_LOG_ERROR("ION pool %u base not registered", pi);
            return AEE_EBADPARM;
        }
    }"""

# --------------------------------------------------------------------------
# ggml-hexagon-fastrpc.cpp -- AP side
# --------------------------------------------------------------------------

# [F1] pool bookkeeping fields on the backend context
F1_OLD = """    void * rpc_mempool_dsp_base;                // NPU-side VA from fastrpc_mmap
    bool   dsp_need_weight_inval_reset;         // set by free_buffer on model unload, sent to NPU via 0xFFFC before next batch
    std::vector<ion_pool_region> ion_regions;   // region tracking for mempool free-space management"""

F1_NEW = """    void * rpc_mempool_dsp_base;                // NPU-side VA from fastrpc_mmap
    bool   dsp_need_weight_inval_reset;         // set by free_buffer on model unload, sent to NPU via 0xFFFC before next batch
    std::vector<ion_pool_region> ion_regions;   // region tracking for mempool free-space management

    // [op15-ci] multipool: logical offset space is split into equal strides,
    // one per pool. Pool i owns [i*stride, (i+1)*stride).
    uint32_t rpc_mempool_n_pools   = 0;
    size_t   rpc_mempool_stride    = 0;        // bytes per pool (== rpc_mempool_len when n_pools==1)
    void *   rpc_mempool_bases[HEX_MAX_POOLS] = { nullptr, nullptr, nullptr, nullptr };
    int      rpc_mempool_handles[HEX_MAX_POOLS] = { -1, -1, -1, -1 };"""

# [F2] helpers for logical<->physical translation.
# IMPORTANT: these must be defined BEFORE the first call site. The first
# ggmlhexagon_pool_of_ptr() call lives inside ~ggml_backend_hexagon_buffer_context
# (around :4774), which appears well above alloc_buffer (:5152). Defining the
# helpers right before alloc_buffer caused "was not declared in this scope".
# Anchor on the buffer_context struct instead, which sits above every call site.
F2_OLD = """struct ggml_backend_hexagon_buffer_context {"""

F2_NEW = """// [op15-ci] multipool: translate a logical pool offset into (pool_id, base ptr).
// Logical space is a flat concatenation of equally sized pools, so the split is
// a divide. n_pools==1 makes this identical to the historical single-pool path.
static inline void * ggmlhexagon_pool_ptr(struct ggml_backend_hexagon_context * ctx,
                                          size_t logical_off, uint32_t * out_pool) {
    if (ctx->rpc_mempool_n_pools <= 1 || ctx->rpc_mempool_stride == 0) {
        if (out_pool) *out_pool = 0;
        return (char *)ctx->rpc_mempool + logical_off;
    }
    const size_t stride = ctx->rpc_mempool_stride;
    uint32_t pid = (uint32_t)(logical_off / stride);
    if (pid >= ctx->rpc_mempool_n_pools) {
        pid = ctx->rpc_mempool_n_pools - 1;
    }
    if (out_pool) *out_pool = pid;
    return (char *)ctx->rpc_mempool_bases[pid] + (logical_off - (size_t)pid * stride);
}


// [op15-ci] multipool: true when [off, off+len) fits inside a single pool.
// With n_pools==1 the whole logical space is one mapping, so this is a plain
// range check against rpc_mempool_len.
static inline bool ggmlhexagon_pool_range_ok(const struct ggml_backend_hexagon_context * ctx,
                                             size_t off, size_t len) {
    if (len == 0) {
        return true;
    }
    if (ctx->rpc_mempool_n_pools <= 1 || ctx->rpc_mempool_stride == 0) {
        return off + len <= ctx->rpc_mempool_len;
    }
    if (off + len > ctx->rpc_mempool_len) {
        return false;
    }
    const size_t first = off / ctx->rpc_mempool_stride;
    const size_t last  = (off + len - 1) / ctx->rpc_mempool_stride;
    return first == last;
}
// [op15-ci] multipool: which pool does this pointer belong to? Returns -1 when
// the pointer is not inside any pool (i.e. a heap/CPU buffer tensor).
static inline int ggmlhexagon_pool_of_ptr(struct ggml_backend_hexagon_context * ctx,
                                          const void * ptr, size_t * out_off) {
    const char * p = (const char *)ptr;
    if (ctx->rpc_mempool_n_pools <= 1) {
        const char * base = (const char *)ctx->rpc_mempool;
        if (base && p >= base && p < base + (ptrdiff_t)ctx->rpc_mempool_len) {
            if (out_off) *out_off = (size_t)(p - base);
            return 0;
        }
        return -1;
    }
    for (uint32_t i = 0; i < ctx->rpc_mempool_n_pools; i++) {
        const char * base = (const char *)ctx->rpc_mempool_bases[i];
        if (!base) continue;
        if (p >= base && p < base + (ptrdiff_t)ctx->rpc_mempool_stride) {
            if (out_off) *out_off = (size_t)i * ctx->rpc_mempool_stride + (size_t)(p - base);
            return (int)i;
        }
    }
    return -1;
}

struct ggml_backend_hexagon_buffer_context {"""

# [F3] alloc_buffer: base pointer via the pool helper
F3_OLD = """    if (best_idx != (size_t)-1) {
        // Reuse free region
        auto & r = ctx->ion_regions[best_idx];
        buffer_ctx->buffer      = (char *)ctx->rpc_mempool + r.offset;"""
F3_NEW = """    if (best_idx != (size_t)-1 && !ggmlhexagon_pool_range_ok(ctx, ctx->ion_regions[best_idx].offset, size_aligned)) {
        // [op15-ci] multipool: this free region straddles a pool boundary, so
        // mapping its start would still run off that pool's mapping. Leave the
        // region free and let the bump path (or CPU fallback) take this request.
        best_idx = (size_t)-1;
    }

    if (best_idx != (size_t)-1) {
        // Reuse free region
        auto & r = ctx->ion_regions[best_idx];
        // [op15-ci] multipool: logical offset -> owning pool base.
        buffer_ctx->buffer      = (char *)ggmlhexagon_pool_ptr(ctx, r.offset, &buffer_ctx->pool_id);"""

F3_OLD2 = """        if (aligned_offset + size_aligned <= data_limit) {
            buffer_ctx->buffer      = (char *)ctx->rpc_mempool + aligned_offset;"""
F3_NEW2 = """        // [op15-ci] multipool: must fit inside ONE pool, not just the logical
        // space -- a straddling buffer would run off the pool's mapping.
        if (aligned_offset + size_aligned <= data_limit &&
            ggmlhexagon_pool_range_ok(ctx, aligned_offset, size_aligned)) {
            // [op15-ci] multipool: logical offset -> owning pool base.
            buffer_ctx->buffer      = (char *)ggmlhexagon_pool_ptr(ctx, aligned_offset, &buffer_ctx->pool_id);"""

# [F4] buffer context gains pool_id
F4_OLD = """struct ggml_backend_hexagon_buffer_context {
    ~ggml_backend_hexagon_buffer_context() {"""
F4_NEW = """struct ggml_backend_hexagon_buffer_context {
    // [op15-ci] multipool: which pool this buffer landed in.
    uint32_t pool_id = 0;

    ~ggml_backend_hexagon_buffer_context() {"""

# [F5] free_buffer: locate the region through the helper
F5_OLD = """                if (backend_ctx && backend_ctx->rpc_mempool) {
                    // Mark the mempool region as free so it can be reused
                    const char * buf_ptr = (const char *)buffer;
                    const char * pool_base = (const char *)backend_ctx->rpc_mempool;
                    if (buf_ptr >= pool_base && buf_ptr < pool_base + (ptrdiff_t)backend_ctx->rpc_mempool_len) {
                        size_t buf_offset = (size_t)(buf_ptr - pool_base);"""
F5_NEW = """                if (backend_ctx && backend_ctx->rpc_mempool) {
                    // Mark the mempool region as free so it can be reused
                    // [op15-ci] multipool: resolve the logical offset across pools.
                    size_t buf_offset = 0;
                    if (ggmlhexagon_pool_of_ptr(backend_ctx, buffer, &buf_offset) >= 0) {"""

# [F6] set_tensor repack range test
F6_OLD = """    if (is_repack) {
        const char * dp                     = (const char *)tensor->data;
        const char * base                   = (const char *)hctx->rpc_mempool;
        const char * end                    = base + (ptrdiff_t)hctx->rpc_mempool_len;
        if (dp >= base && dp < end) {
            hctx->cum_repack_bytes += (int64_t)size;
        }"""
F6_NEW = """    if (is_repack) {
        const char * dp                     = (const char *)tensor->data;
        // [op15-ci] multipool: a weight is repackable when it lives in ANY pool.
        const bool in_pool                  = ggmlhexagon_pool_of_ptr(hctx, dp, nullptr) >= 0;
        const char * base                   = (const char *)hctx->rpc_mempool;
        const char * end                    = base + (ptrdiff_t)hctx->rpc_mempool_len;
        if (in_pool) {
            hctx->cum_repack_bytes += (int64_t)size;
        }"""

# [F6B] get_tensor needs its own in_pool declaration.
# F7/F7B below replace `if (dp >= base && dp < end)` with `if (in_pool)` via
# replace_all, which hits BOTH set_tensor (17 sites) and get_tensor (8 sites).
# F6 only declares in_pool inside set_tensor, so the get_tensor sites failed to
# compile with "'in_pool' was not declared in this scope" (CI run 47935903417).
F6B_OLD = """        ggml_backend_hexagon_context * hctx = (ggml_backend_hexagon_context *)buffer->buft->context;
        const char * dp                     = (const char *)tensor->data;
        const char * base                   = (const char *)hctx->rpc_mempool;
        const char * end                    = base + (ptrdiff_t)hctx->rpc_mempool_len;
        GGML_ASSERT(offset == 0);
        GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
        if (size == ggml_nbytes(tensor)) {"""
F6B_NEW = """        ggml_backend_hexagon_context * hctx = (ggml_backend_hexagon_context *)buffer->buft->context;
        const char * dp                     = (const char *)tensor->data;
        // [op15-ci] multipool: a weight is tiled when it lives in ANY pool.
        const bool in_pool                  = ggmlhexagon_pool_of_ptr(hctx, dp, nullptr) >= 0;
        const char * base                   = (const char *)hctx->rpc_mempool;
        const char * end                    = base + (ptrdiff_t)hctx->rpc_mempool_len;
        GGML_ASSERT(offset == 0);
        GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
        if (size == ggml_nbytes(tensor)) {"""

# [F7] set_tensor repack branches use in_pool. 17 identical range tests
# (8 at indent 16, 9 at indent 20) -> applied with replace_all in main().
F7_OLD = """                if (dp >= base && dp < end) {"""
F7_NEW = """                if (in_pool) {"""

F7B_OLD = """                    if (dp >= base && dp < end) {"""
F7B_NEW = """                    if (in_pool) {"""

# [F8] pool_id written into the tensor descriptor
F8_OLD = """        const char * data_ptr = (const char *)t->data;
        if (data_ptr >= ion_base && data_ptr < ion_base + (ptrdiff_t)ion_size) {
            // mempool tensor: direct offset
            td->data_offset = (uint32_t)(data_ptr - ion_base);
            td->flags = is_weight[i] ? 2 : 0;  // 2=weight (skip NPU first-touch invalidation)
        } else {"""
F8_NEW = """        const char * data_ptr = (const char *)t->data;
        // [op15-ci] multipool: resolve logical offset + owning pool.
        size_t   t_off  = 0;
        const int t_pid = ggmlhexagon_pool_of_ptr(ctx, data_ptr, &t_off);
        td->pool_id = 0;
        if (t_pid >= 0) {
            // mempool tensor: direct offset
            td->data_offset = (uint32_t)t_off;
            td->pool_id     = (uint32_t)t_pid;
            td->flags = is_weight[i] ? 2 : 0;  // 2=weight (skip NPU first-touch invalidation)
        } else {"""

# [F9] mirror offset path also needs a pool id
F9_OLD = """            int32_t moff = local_mirror_offset[i];
            if (moff >= 0) {
                td->data_offset = (uint32_t)moff;
                td->flags = 1;  // writable (mirrored)"""
F9_NEW = """            int32_t moff = local_mirror_offset[i];
            if (moff >= 0) {
                td->data_offset = (uint32_t)moff;
                // [op15-ci] multipool: mirrors are bump-allocated in logical
                // space, so derive the pool from the offset.
                if (ctx->rpc_mempool_n_pools > 1 && ctx->rpc_mempool_stride > 0) {
                    td->pool_id = (uint32_t)((size_t)moff / ctx->rpc_mempool_stride);
                }
                td->flags = 1;  // writable (mirrored)"""

# [F10] tiled weight offsets stored in logical space
F10_OLD = """            if (dp >= ion_base && dp < ion_base + (ptrdiff_t)ion_size) {
                ctx->tiled_ion_offsets[t->data] = (uint32_t)(dp - ion_base);"""
F10_NEW = """            // [op15-ci] multipool: store the logical offset, not the pool-local one.
            size_t tiled_off = 0;
            if (ggmlhexagon_pool_of_ptr(ctx, dp, &tiled_off) >= 0) {
                ctx->tiled_ion_offsets[t->data] = (uint32_t)tiled_off;"""

# [F11] tiled descriptor rewrite keeps pool_id
F11_OLD = """                td->data_len = (uint32_t)ggml_hexagon_repacked_size(t->type, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
                td->data_offset = it->second;
                td->flags = 2;  // weight (skip NPU first-touch invalidation)"""
F11_NEW = """                td->data_len = (uint32_t)ggml_hexagon_repacked_size(t->type, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
                td->data_offset = it->second;
                // [op15-ci] multipool: tiled offsets are logical, so re-derive the pool.
                if (ctx->rpc_mempool_n_pools > 1 && ctx->rpc_mempool_stride > 0) {
                    td->pool_id = (uint32_t)((size_t)it->second / ctx->rpc_mempool_stride);
                }
                td->flags = 2;  // weight (skip NPU first-touch invalidation)"""

# [F12] AP side: allocate and register the extra pools once pool 0 is live
F12_OLD = """        GGMLHEXAGON_LOG_ALWAYS("registered mempool base via scalar call: fd=%d, size=%zu MB, time=%lld us",
                                ctx->rpc_mempool_handle, ctx->rpc_mempool_len / SIZE_IN_MB, (long long)dt_reg);
        GGMLHEXAGON_LOG_ALWAYS("mempool layout: total=%zuMB", ctx->rpc_mempool_len / SIZE_IN_MB);"""

F12_NEW = """        GGMLHEXAGON_LOG_ALWAYS("registered mempool base via scalar call: fd=%d, size=%zu MB, time=%lld us",
                                ctx->rpc_mempool_handle, ctx->rpc_mempool_len / SIZE_IN_MB, (long long)dt_reg);

        // [op15-ci] multipool: pool 0 is live. Shard the logical offset space
        // across additional pools, each kept at the single-mapping size that
        // pool 0 just proved works on this device.
        {
            const size_t stride = ctx->rpc_mempool_len;
            ctx->rpc_mempool_bases[0]   = ctx->rpc_mempool;
            ctx->rpc_mempool_handles[0] = ctx->rpc_mempool_handle;
            ctx->rpc_mempool_stride     = stride;
            ctx->rpc_mempool_n_pools    = 1;

            int want = g_hexagon_appcfg.rpc_mempool_pools;
            if (want < 1) want = 1;
            if (want > HEX_MAX_POOLS) want = HEX_MAX_POOLS;

            for (int pi = 1; pi < want; pi++) {
                uint8_t * pbuf = static_cast<uint8_t *>(
                    rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, stride));
                if (!pbuf) {
                    GGMLHEXAGON_LOG_WARN("multipool: pool %d alloc %zu MiB failed -- keeping %u pool(s)",
                                         pi, stride / SIZE_IN_MB, ctx->rpc_mempool_n_pools);
                    break;
                }
                int pfd = rpcmem_to_fd(pbuf);
                if (pfd < 0) {
                    GGMLHEXAGON_LOG_WARN("multipool: pool %d rpcmem_to_fd failed", pi);
                    rpcmem_free(pbuf);
                    break;
                }
                int perr = fastrpc_mmap(ctx->domain_id, pfd, pbuf, 0, stride, mmap_flags);
                if (perr != 0) {
                    GGMLHEXAGON_LOG_WARN("multipool: pool %d fastrpc_mmap err 0x%x -- keeping %u pool(s)",
                                         pi, perr, ctx->rpc_mempool_n_pools);
                    rpcmem_free(pbuf);
                    break;
                }
                uint32_t psize_lo = (uint32_t)(stride & 0xFFFFFFFF);
                uint32_t psize_hi = (uint32_t)((stride >> 32) & 0xFFFFFFFF);
                int preg = ggml_htp_register_rpcmem(ctx->ggmlop_handle, (uint32_t)pfd, psize_lo, psize_hi);
                if (preg != AEE_SUCCESS) {
                    GGMLHEXAGON_LOG_WARN("multipool: pool %d register_rpcmem err 0x%x -- keeping %u pool(s)",
                                         pi, preg, ctx->rpc_mempool_n_pools);
                    fastrpc_munmap(ctx->domain_id, pfd, pbuf, stride);
                    rpcmem_free(pbuf);
                    break;
                }
                ctx->rpc_mempool_bases[pi]   = pbuf;
                ctx->rpc_mempool_handles[pi] = pfd;
                ctx->rpc_mempool_n_pools     = (uint32_t)(pi + 1);
                GGMLHEXAGON_LOG_ALWAYS("multipool: pool %d registered: fd=%d base=%p size=%zu MiB",
                                       pi, pfd, (void *)pbuf, stride / SIZE_IN_MB);
            }

            // Widen the logical space so the bump allocator and Phase-5 mirror
            // can span every pool. rpc_mempool stays pool 0's base so all the
            // existing single-pool reads keep working.
            const size_t total = stride * (size_t)ctx->rpc_mempool_n_pools;
            GGMLHEXAGON_LOG_ALWAYS("multipool: %u pool(s) x %zu MiB = %zu MiB logical (%.2f GiB)",
                                   ctx->rpc_mempool_n_pools, stride / SIZE_IN_MB, total / SIZE_IN_MB,
                                   (double)total / (1024.0 * 1024.0 * 1024.0));
            ctx->rpc_mempool_capacity = total + (8 * SIZE_IN_MB);
            ctx->rpc_mempool_len      = total;
        }


        // [op15-ci] multipool safety net: if the widening tail above was lost
        // (observed on jz24b: pool 1 registered yet layout still 3960MB), the
        // extra pools stay allocated but unreachable. Recompute from
        // n_pools/stride, which the register loop sets unconditionally.
        if (ctx->rpc_mempool_n_pools > 1 && ctx->rpc_mempool_stride > 0) {
            const size_t total = ctx->rpc_mempool_stride * (size_t)ctx->rpc_mempool_n_pools;
            if (ctx->rpc_mempool_len < total) {
                GGMLHEXAGON_LOG_ALWAYS("multipool: widening logical len %zu -> %zu MiB (%u pools)",
                                       ctx->rpc_mempool_len / SIZE_IN_MB, total / SIZE_IN_MB,
                                       ctx->rpc_mempool_n_pools);
                ctx->rpc_mempool_capacity = total + (8 * SIZE_IN_MB);
                ctx->rpc_mempool_len      = total;
            }
        }
        GGMLHEXAGON_LOG_ALWAYS("mempool layout: total=%zuMB", ctx->rpc_mempool_len / SIZE_IN_MB);"""


# [F13] deinit releases every pool
F13_OLD = """static void ggmlhexagon_deinit_rpcmempool(ggml_backend_hexagon_context * ctx) {
    if (ctx->rpc_mempool) {
        GGMLHEXAGON_LOG_DEBUG("free rpc mempool %p", ctx->rpc_mempool);
        fastrpc_munmap(ctx->domain_id, ctx->rpc_mempool_handle, ctx->rpc_mempool, ctx->rpc_mempool_len);
        rpcmem_free(ctx->rpc_mempool);
        ctx->rpc_mempool            = nullptr;
        ctx->rpc_mempool_len        = 0;
        ctx->rpc_mempool_capacity   = 0;
    }
}"""

F13_NEW = """static void ggmlhexagon_deinit_rpcmempool(ggml_backend_hexagon_context * ctx) {
    // [op15-ci] multipool: tear down pools 1..N-1 first, then pool 0.
    for (uint32_t pi = 1; pi < ctx->rpc_mempool_n_pools; pi++) {
        if (ctx->rpc_mempool_bases[pi]) {
            GGMLHEXAGON_LOG_DEBUG("free rpc mempool[%u] %p", pi, ctx->rpc_mempool_bases[pi]);
            fastrpc_munmap(ctx->domain_id, ctx->rpc_mempool_handles[pi],
                           ctx->rpc_mempool_bases[pi], ctx->rpc_mempool_stride);
            rpcmem_free(ctx->rpc_mempool_bases[pi]);
            ctx->rpc_mempool_bases[pi]   = nullptr;
            ctx->rpc_mempool_handles[pi] = -1;
        }
    }
    ctx->rpc_mempool_n_pools = 0;
    ctx->rpc_mempool_stride  = 0;
    if (ctx->rpc_mempool) {
        GGMLHEXAGON_LOG_DEBUG("free rpc mempool %p", ctx->rpc_mempool);
        fastrpc_munmap(ctx->domain_id, ctx->rpc_mempool_handle, ctx->rpc_mempool,
                       ctx->rpc_mempool_stride ? ctx->rpc_mempool_stride : ctx->rpc_mempool_len);
        rpcmem_free(ctx->rpc_mempool);
        ctx->rpc_mempool            = nullptr;
        ctx->rpc_mempool_len        = 0;
        ctx->rpc_mempool_capacity   = 0;
        ctx->rpc_mempool_bases[0]   = nullptr;
        ctx->rpc_mempool_handles[0] = -1;
    }
}"""

# [F14] appcfg gains the pool-count knob
F14_OLD = """    int rpc_mempool_mib;        // P0-H: if >0, first mempool target in MiB (overrides stock ladder;
                                //   lets experiments request pools >4 GiB without rebuilding)"""
F14_NEW = """    int rpc_mempool_mib;        // P0-H: if >0, first mempool target in MiB (overrides stock ladder;
                                //   lets experiments request pools >4 GiB without rebuilding)
    int rpc_mempool_pools;      // [op15-ci] multipool: number of pools to shard into (default 1).
                                //   Each pool is mapped separately, so the total can exceed the
                                //   ~3960 MiB single-mapping ceiling measured on SM8850."""

# [F15] appcfg default
F15_OLD = """        .rpc_mempool_mib        = 0,"""
F15_NEW = """        .rpc_mempool_mib        = 0,
        .rpc_mempool_pools      = 1,"""

# [F16] env override for the pool count
F16_OLD = """    GGMLHEXAGON_LOG_ALWAYS("rpc_mmap_extended=%d, rpc_mempool_mib=%d (cfg; env GGML_HEXAGON_RPC_MMAP_EXTENDED/GGML_HEXAGON_MEMPOOL_MIB override)",
                           g_hexagon_appcfg.rpc_mmap_extended, g_hexagon_appcfg.rpc_mempool_mib);"""
F16_NEW = """    {
        // [op15-ci] multipool: pool count from env, clamped to [1, HEX_MAX_POOLS].
        const char * str_pools = getenv("GGML_HEXAGON_MEMPOOL_POOLS");
        if (str_pools) {
            g_hexagon_appcfg.rpc_mempool_pools = atoi(str_pools);
        }
        if (g_hexagon_appcfg.rpc_mempool_pools < 1) {
            g_hexagon_appcfg.rpc_mempool_pools = 1;
        }
        if (g_hexagon_appcfg.rpc_mempool_pools > HEX_MAX_POOLS) {
            GGMLHEXAGON_LOG_WARN("rpc_mempool_pools %d exceeds HEX_MAX_POOLS=%d, clamping",
                                 g_hexagon_appcfg.rpc_mempool_pools, HEX_MAX_POOLS);
            g_hexagon_appcfg.rpc_mempool_pools = HEX_MAX_POOLS;
        }
    }
    GGMLHEXAGON_LOG_ALWAYS("rpc_mmap_extended=%d, rpc_mempool_mib=%d, rpc_mempool_pools=%d (cfg; env GGML_HEXAGON_RPC_MMAP_EXTENDED/GGML_HEXAGON_MEMPOOL_MIB/GGML_HEXAGON_MEMPOOL_POOLS override)",
                           g_hexagon_appcfg.rpc_mmap_extended, g_hexagon_appcfg.rpc_mempool_mib,
                           g_hexagon_appcfg.rpc_mempool_pools);"""

# [F17] Phase-5 mirror scan: "already in mempool" must consider every pool,
# otherwise pool 1..N tensors get mirrored again (double copy + wrong offset).
F17_OLD = """        const char * data_ptr = (const char *)t->data;
        if (data_ptr >= ion_base && data_ptr < ion_base + (ptrdiff_t)ion_size) {
            continue;  // already in mempool
        }

        uint32_t t_size = (uint32_t)ggml_nbytes(t);"""
F17_NEW = """        const char * data_ptr = (const char *)t->data;
        // [op15-ci] multipool: any pool counts as "already in mempool".
        if (ggmlhexagon_pool_of_ptr(ctx, data_ptr, nullptr) >= 0) {
            continue;  // already in mempool
        }

        uint32_t t_size = (uint32_t)ggml_nbytes(t);"""

# [F18] Phase-6 mirror offset assignment: same range test
F18_OLD = """        const char * data_ptr = (const char *)t->data;
        if (data_ptr >= ion_base && data_ptr < ion_base + (ptrdiff_t)ion_size) {
            continue;  // already in mempool
        }

        auto it = buffer_mirrors_map.find(t->data);"""
F18_NEW = """        const char * data_ptr = (const char *)t->data;
        // [op15-ci] multipool: any pool counts as "already in mempool".
        if (ggmlhexagon_pool_of_ptr(ctx, data_ptr, nullptr) >= 0) {
            continue;  // already in mempool
        }

        auto it = buffer_mirrors_map.find(t->data);"""

# [F19] alloc_buffer LEAVE log: classify against every pool
F19_OLD = """        const char * mem_type = "heap";
        const char * data_ptr = (const char *)buffer_ctx->buffer;
        const char * ion_base = (const char *)ctx->rpc_mempool;
        const char * ion_end  = ion_base + ctx->rpc_mempool_len;
        if (data_ptr >= ion_base && data_ptr < ion_end) {
            mem_type = "mempool";
        }"""
F19_NEW = """        const char * mem_type = "heap";
        // [op15-ci] multipool: classify against every pool.
        if (ggmlhexagon_pool_of_ptr(ctx, buffer_ctx->buffer, nullptr) >= 0) {
            mem_type = "mempool";
        }"""

# [F20] Phase-5 mirror write: resolve the owning pool instead of indexing
# pool 0's base with a logical offset. moff lives in the widened logical
# space, so pool 0's base + moff walks off the mapping once moff > stride
# (observed: SIGSEGV during model load with 2 x 3064 MiB).
F20_OLD = """        uint32_t moff = (uint32_t)aligned_offset;
        void * ion_buf = (char *)ctx->rpc_mempool + moff;"""
F20_NEW = """        uint32_t moff = (uint32_t)aligned_offset;
        // [op15-ci] multipool: mirror offsets are logical; resolve the pool.
        void * ion_buf = ggmlhexagon_pool_ptr(ctx, (size_t)moff, nullptr);"""

# [F21] batch descriptor is bump-allocated in logical space too.
F21_OLD = """    uint8_t *ion_batch = (uint8_t *)ctx->rpc_mempool + batch_offset;"""
F21_NEW = """    // [op15-ci] multipool: batch descriptor offset is logical; resolve the pool.
    uint8_t *ion_batch = (uint8_t *)ggmlhexagon_pool_ptr(ctx, batch_offset, nullptr);"""

# [F22] mirror copy-back reads from the logical offset as well.
F22_OLD = """            memmove(orig_data, (const char *)ctx->rpc_mempool + moff, max_len);"""
F22_NEW = """            // [op15-ci] multipool: read back from the owning pool.
            memmove(orig_data, ggmlhexagon_pool_ptr(ctx, (size_t)moff, nullptr), max_len);"""

# [F23] helper: does [off, off+len) stay inside one pool? pool_ptr() only maps
# the START offset to the right pool, so a buffer that straddles a stride
# boundary still runs off the end of that pool's mapping (jz24d: SIGSEGV in
# alloc_buffer's memset with 2 x 3064 MiB). Every allocation site must ask.
# Folded into F2 because pool_of_ptr (F2's own text) does not exist in the
# pristine source, so it cannot serve as an independent anchor.
F23_HELPER = """
// [op15-ci] multipool: true when [off, off+len) fits inside a single pool.
// With n_pools==1 the whole logical space is one mapping, so this is a plain
// range check against rpc_mempool_len.
static inline bool ggmlhexagon_pool_range_ok(const struct ggml_backend_hexagon_context * ctx,
                                             size_t off, size_t len) {
    if (len == 0) {
        return true;
    }
    if (ctx->rpc_mempool_n_pools <= 1 || ctx->rpc_mempool_stride == 0) {
        return off + len <= ctx->rpc_mempool_len;
    }
    if (off + len > ctx->rpc_mempool_len) {
        return false;
    }
    const size_t first = off / ctx->rpc_mempool_stride;
    const size_t last  = (off + len - 1) / ctx->rpc_mempool_stride;
    return first == last;
}
"""

# Anchor on the pristine text: F3 rewrites this same line, so matching the
# post-F3 form would never hit during the pre-apply check.

# Anchor on the pristine text (F3B rewrites the buffer assignment below).

# [F26] Phase-5 mirror allocation: same boundary guard.
F26_OLD = """        if (aligned_offset + mirror_size > data_limit) {
            GGMLHEXAGON_LOG_ERROR("mempool-batch: mempool full for mirror (%zu bytes)", mirror_size);"""
F26_NEW = """        if (aligned_offset + mirror_size > data_limit ||
            !ggmlhexagon_pool_range_ok(ctx, aligned_offset, mirror_size)) {
            GGMLHEXAGON_LOG_ERROR("mempool-batch: mempool full for mirror (%zu bytes)", mirror_size);"""

# [F27] batch descriptor allocation: same boundary guard.
F27_OLD = """    if (batch_offset_aligned + total_desc_size > data_limit) {
        GGMLHEXAGON_LOG_ERROR("mempool-batch: mempool full for batch desc (%zu bytes at offset %zu)","""
F27_NEW = """    if (batch_offset_aligned + total_desc_size > data_limit ||
        !ggmlhexagon_pool_range_ok(ctx, batch_offset_aligned, total_desc_size)) {
        GGMLHEXAGON_LOG_ERROR("mempool-batch: mempool full for batch desc (%zu bytes at offset %zu)","""

PATCHES = [
    ("dsp-ctx.h", H, H1_OLD, H1_NEW, "HEX_MAX_POOLS"),
    ("dsp-ctx.h", H, H2_OLD, H2_NEW, "descriptor pool_id"),
    ("dsp-ctx.h", H, H3_OLD, H3_NEW, "dsp pool base array"),
    ("entry.c",   E, E1_OLD, E1_NEW, "register_rpcmem append"),
    ("entry.c",   E, E2_OLD, E2_NEW, "n_pools local"),
    ("entry.c",   E, E3_OLD, E3_NEW, "pre-convert per-pool base"),
    ("entry.c",   E, E4_OLD, E4_NEW, "per-pool bounds check"),
    ("entry.c",   E, E5_OLD, E5_NEW, "read-probe per-pool"),
    ("entry.c",   E, E6_OLD, E6_NEW, "all-pools registered check"),
    ("fastrpc.cpp", F, F1_OLD, F1_NEW, "AP pool fields"),
    ("fastrpc.cpp", F, F2_OLD, F2_NEW, "pool ptr helpers"),
    ("fastrpc.cpp", F, F3_OLD, F3_NEW, "alloc reuse pool ptr"),
    ("fastrpc.cpp", F, F3_OLD2, F3_NEW2, "alloc bump pool ptr"),
    ("fastrpc.cpp", F, F4_OLD, F4_NEW, "buffer ctx pool_id"),
    ("fastrpc.cpp", F, F5_OLD, F5_NEW, "free_buffer logical offset"),
    ("fastrpc.cpp", F, F6_OLD, F6_NEW, "set_tensor in_pool"),
    ("fastrpc.cpp", F, F6B_OLD, F6B_NEW, "get_tensor in_pool"),
    ("fastrpc.cpp", F, F14_OLD, F14_NEW, "appcfg pools field"),
    ("fastrpc.cpp", F, F15_OLD, F15_NEW, "appcfg pools default"),
    ("fastrpc.cpp", F, F16_OLD, F16_NEW, "env GGML_HEXAGON_MEMPOOL_POOLS"),
    ("fastrpc.cpp", F, F12_OLD, F12_NEW, "multipool alloc+register"),
    ("fastrpc.cpp", F, F13_OLD, F13_NEW, "multipool deinit"),
    ("fastrpc.cpp", F, F8_OLD, F8_NEW, "descriptor pool_id"),
    ("fastrpc.cpp", F, F9_OLD, F9_NEW, "mirror pool_id"),
    ("fastrpc.cpp", F, F10_OLD, F10_NEW, "tiled logical offset"),
    ("fastrpc.cpp", F, F11_OLD, F11_NEW, "tiled pool_id"),
    ("fastrpc.cpp", F, F17_OLD, F17_NEW, "mirror scan in-pool"),
    ("fastrpc.cpp", F, F18_OLD, F18_NEW, "mirror offset in-pool"),
    ("fastrpc.cpp", F, F19_OLD, F19_NEW, "alloc log in-pool"),
    ("fastrpc.cpp", F, F20_OLD, F20_NEW, "mirror write pool ptr"),
    ("fastrpc.cpp", F, F21_OLD, F21_NEW, "batch desc pool ptr"),
    ("fastrpc.cpp", F, F22_OLD, F22_NEW, "mirror copyback pool ptr"),
    ("fastrpc.cpp", F, F26_OLD, F26_NEW, "mirror boundary guard"),
    ("fastrpc.cpp", F, F27_OLD, F27_NEW, "batch desc boundary guard"),
]

# Applied after the single-hit patches, with replace_all (17 identical sites).
REPLACE_ALL = [
    ("fastrpc.cpp", F, F7_OLD,  F7_NEW,  "repack branches indent16"),
    ("fastrpc.cpp", F, F7B_OLD, F7B_NEW, "repack branches indent20"),
]


def main():
    check_only = "--check" in sys.argv

    for name, path, _old, _new, label in PATCHES + REPLACE_ALL:
        if not path.exists():
            print(f"FAIL: 缺少文件 {path}")
            return 1

    already = 0
    for name, path, old, new, label in PATCHES:
        text = path.read_text()
        if new in text:
            print(f"  已应用: [{label}]")
            already += 1
            continue
        n = text.count(old)
        if n != 1:
            print(f"FAIL: [{label}] 锚点命中 {n} 次（应为 1）")
            return 1
        print(f"  锚点 OK: [{label}]")

    # replace_all groups: require at least one hit, report the count
    for name, path, old, new, label in REPLACE_ALL:
        text = path.read_text()
        n = text.count(old)
        if n == 0 and new in text:
            print(f"  已应用: [{label}]")
            already += 1
            continue
        if n == 0:
            print(f"FAIL: [{label}] 锚点未命中")
            return 1
        print(f"  锚点 OK: [{label}] x{n}")

    if already == len(PATCHES) + len(REPLACE_ALL):
        print("补丁已应用，无需重复执行")
        return 0

    if check_only:
        print(f"--check 通过：{len(PATCHES) + len(REPLACE_ALL) - already} 组待应用")
        return 0

    for name, path, old, new, label in PATCHES:
        text = path.read_text()
        if new in text:
            continue
        path.write_text(text.replace(old, new, 1))
        print(f"  已打: [{label}]")

    for name, path, old, new, label in REPLACE_ALL:
        text = path.read_text()
        if old not in text:
            continue
        n = text.count(old)
        path.write_text(text.replace(old, new))
        print(f"  已打: [{label}] x{n}")

    # post-apply sanity
    for name, path, _old, new, label in PATCHES:
        if new not in path.read_text():
            print(f"FAIL: [{label}] 写入后未找到")
            return 1
    for name, path, old, new, label in REPLACE_ALL:
        if old in path.read_text():
            print(f"FAIL: [{label}] 仍有残留锚点")
            return 1

    print(f"全部 {len(PATCHES)} 处 + {len(REPLACE_ALL)} 组补丁应用成功")
    return 0


if __name__ == "__main__":
    sys.exit(main())
