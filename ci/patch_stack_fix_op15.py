#!/usr/bin/env python3
"""
JZ/mempool v81 ngl>=3 crash fix.

Root cause: entry.c declares `struct htp_ops_context octx;` ON THE STACK inside
the per-op batch loop (entry.c:2456). On v81 that struct is 11648 bytes
(HTP_MAX_NHVX=8 x dma_cache_fa=1408B, dma_addr_t=uint64_t since arch>79).
entry.c has no qurt_thread_create, so the whole batch runs on the FastRPC
listener thread whose stack size the code does not control -> stack overflow
-> listener thread dies -> AEE_EBADSTATE (0x8000040d).

main.c (dspqueue, works) does the opposite: octx lives on the heap
(`&ctx->octx`, main.c:1388) and ops run on a dedicated 32768-byte htp-main
thread (main.c:42,718).

Fix: move octx into dsp_context (heap, memalign'd) and use a pointer in the
batch loop. Also fixes the ssm-conv.c HTP_DEBUG build break.
"""
import pathlib
import sys

entry = pathlib.Path('ggml/src/ggml-hexagon/htp/entry.c')
ctxh  = pathlib.Path('ggml/src/ggml-hexagon/htp/dsp-ctx.h')
ssm   = pathlib.Path('ggml/src/ggml-hexagon/htp/ssm-conv.c')

# ---------------------------------------------------------------- dsp-ctx.h
s = ctxh.read_text()
old = """    // Per-op dst staging buffers
    dsptensor        dst_dt_buf [HTP_OP_MAX_OUTPUTS];
    const dsptensor * dst_dt_ptrs[HTP_OP_MAX_OUTPUTS];
"""
new = """    // Per-op dst staging buffers
    dsptensor        dst_dt_buf [HTP_OP_MAX_OUTPUTS];
    const dsptensor * dst_dt_ptrs[HTP_OP_MAX_OUTPUTS];

    // Per-op execution context.
    // MUST NOT live on the stack: sizeof(struct htp_ops_context) is 11648 B on
    // v81 (HTP_MAX_NHVX=8 x dma_cache_fa=1408 B, dma_addr_t=uint64_t for
    // __HVX_ARCH__>79). The mempool batch runs on the FastRPC listener thread,
    // whose stack size this code does not control, so an 11.4 KB frame plus the
    // op kernel frames overflowed it -> listener thread died -> AEE_EBADSTATE
    // (0x8000040d) at ngl>=3. dspqueue (main.c) keeps it on the heap via
    // &ctx->octx and runs ops on a 32768 B htp-main thread; do the same here.
    // Allocated in ggml_htp_open via memalign(128, ...).
    struct htp_ops_context * octx;
"""
assert old in s, 'dsp-ctx.h: dst_dt_buf anchor not found'
s = s.replace(old, new, 1)

# forward declaration for struct htp_ops_context (defined in htp-ctx.h)
old_fwd = "struct htp_context;\nstruct htp_tensor;\n"
new_fwd = "struct htp_context;\nstruct htp_tensor;\nstruct htp_ops_context;\n"
assert old_fwd in s, 'dsp-ctx.h: forward decl anchor not found'
s = s.replace(old_fwd, new_fwd, 1)
ctxh.write_text(s)
print('[1/4] dsp-ctx.h: added dsp_context.octx (heap)')

# ------------------------------------------------------------------ entry.c
s = entry.read_text()

# (a) allocate octx in ggml_htp_open, right after arrays_pool is set up
old_alloc = """        char * p               = (char *)ctx->arrays_pool;
        ctx->pre_dt            = (dsptensor *)p;            p += a_pre_dt;
        ctx->pre_ht            = (struct htp_tensor *)p;    p += a_pre_ht;
        ctx->prior_dst_ranges  = (dsp_dst_range_t *)p;      p += a_prior;
        ctx->bulk_flush_ranges = (dsp_dst_range_t *)p;
    }
"""
new_alloc = """        char * p               = (char *)ctx->arrays_pool;
        ctx->pre_dt            = (dsptensor *)p;            p += a_pre_dt;
        ctx->pre_ht            = (struct htp_tensor *)p;    p += a_pre_ht;
        ctx->prior_dst_ranges  = (dsp_dst_range_t *)p;      p += a_prior;
        ctx->bulk_flush_ranges = (dsp_dst_range_t *)p;
    }

    // Per-op context on the heap, NOT on the listener thread stack.
    // See the comment on dsp_context.octx: 11648 B on v81 overflowed the
    // FastRPC listener thread stack at ngl>=3 (AEE_EBADSTATE 0x8000040d).
    ctx->octx = (struct htp_ops_context *)memalign(128, sizeof(struct htp_ops_context));
    if (!ctx->octx) {
        GGMLHEXAGON_LOG_ERROR("octx memalign failed\\n");
        free(ctx->arrays_pool);
        free(ctx->htp_ctx->ddr_spad_base);
        free(ctx->htp_ctx);
        free(ctx);
        *handle = 0;
        return AEE_EFAILED;
    }
    memset(ctx->octx, 0, sizeof(struct htp_ops_context));
"""
assert old_alloc in s, 'entry.c: arrays_pool anchor not found'
s = s.replace(old_alloc, new_alloc, 1)

# (b) free it in ggml_htp_close
old_close = """    if (ctx->arrays_pool) {
        free(ctx->arrays_pool);
        ctx->arrays_pool = NULL;
    }
"""
new_close = """    if (ctx->arrays_pool) {
        free(ctx->arrays_pool);
        ctx->arrays_pool = NULL;
    }
    if (ctx->octx) {
        free(ctx->octx);
        ctx->octx = NULL;
    }
"""
assert old_close in s, 'entry.c: close anchor not found'
s = s.replace(old_close, new_close, 1)

# (c) the actual fix: stack octx -> heap pointer
old_loop = "        struct htp_ops_context octx;\n"
new_loop = "        struct htp_ops_context * const octx = g_dsp_ctx->octx;\n"
assert old_loop in s, 'entry.c: stack octx declaration not found'
s = s.replace(old_loop, new_loop, 1)

# (d) rewrite every `octx.` / `&octx` use inside the batch loop into pointer form
loop_start = s.index(new_loop)
loop_end   = s.index('    GGMLHEXAGON_LOG_DEBUG("mempool-batch: all %u ops done"')
body = s[loop_start:loop_end]
n_dot = body.count('octx.')
body = body.replace('octx.', 'octx->')
body = body.replace('build_htp_octx(&octx,', 'build_htp_octx(octx,')
body = body.replace('build_mm_kernel_params(&octx)', 'build_mm_kernel_params(octx)')
body = body.replace('htp_mdev_group_barrier(&octx)', 'htp_mdev_group_barrier(octx)')
body = body.replace('execute_op(&octx)', 'execute_op(octx)')
body = body.replace('htp_ops_context_set_status(&octx,', 'htp_ops_context_set_status(octx,')
assert '&octx' not in body, 'entry.c: leftover &octx in batch loop'
s = s[:loop_start] + body + s[loop_end:]
print('[2/4] entry.c: octx moved to heap, %d member accesses rewritten' % n_dot)

# (e) guard: reset the reused octx per op so stale dma_cache state cannot leak
old_reset = "        build_htp_octx(octx, htp_op, op->params, op->kernel_params,\n"
new_reset = ("        // Reused across ops in the batch: clear the scalar part so stale\n"
             "        // state from the previous op cannot leak (mirrors main.c's\n"
             "        // htp_ops_context_reset; the dma_cache union is left alone because\n"
             "        // ops that use it call dma_cache_*_init themselves).\n"
             "        htp_ops_context_reset(octx, g_dsp_ctx->htp_ctx);\n"
             "        build_htp_octx(octx, htp_op, op->params, op->kernel_params,\n")
assert old_reset in s, 'entry.c: build_htp_octx call not found'
s = s.replace(old_reset, new_reset, 1)
print('[3/4] entry.c: per-op htp_ops_context_reset added')

entry.write_text(s)

# ---------------------------------------------------------------- ssm-conv.c
if not ssm.exists():
    print('ssm-conv.c not present, skip')
    sys.exit(0)
s = ssm.read_text()
old_ssm = """int op_ssm_conv_f32(struct htp_ops_context * octx) {
    const struct htp_tensor * src0      = octx->src[0];
    const struct htp_tensor * src2      = octx->src[2];
"""
new_ssm = """int op_ssm_conv_f32(struct htp_ops_context * octx) {
    const struct htp_tensor * src0      = octx->src[0];
    const struct htp_tensor * src1      = octx->src[1];
    const struct htp_tensor * src2      = octx->src[2];
"""
assert old_ssm in s, 'ssm-conv.c: op_ssm_conv_f32 anchor not found'
s = s.replace(old_ssm, new_ssm, 1)
ssm.write_text(s)
print('[4/4] ssm-conv.c: declared src1 (unblocks -DGGML_HEXAGON_HTP_DEBUG=ON)')

print('\nAll patches applied.')
