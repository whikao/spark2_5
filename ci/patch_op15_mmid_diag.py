#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
op15-ci: classify WHY a MUL_MAT_ID weight was rejected as not_repacked.

v3 -- field reads only. NO function-pointer calls at all.

Why v3 exists
-------------
v2 added two indirect calls through the buffer interface:

    src0->buffer->buft->iface.get_name(src0->buffer->buft)
    src0->buffer->iface.get_base(src0->buffer)      <-- new in v2

llama.cpp's weight_buft_supported() probes a buffer type by building a
size=0 dummy buffer and calling supports_op on it:

    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

so the diagnostic runs on that probe buffer during "Loading model...". A
size=0 allocation can take a different branch in
ggml_backend_hexagon_buffer_type_alloc_buffer (nullptr return, or the
"fall back to CPU buffer" path), and the resulting buffer's interface is
not guaranteed to be populated the same way as a real allocation. Jumping
through a null slot there is a SIGSEGV with fault addr 0x0 -- which is
exactly what the jz24j field build produced at ngl16 AND ngl17, with a
backtrace that never reached libggml-hexagon.so.

v3 therefore touches only plain struct fields (buft pointer, buffer
pointer, buffer->size, tensor->data, tensor->ne) and prints the buft
*address* instead of calling get_name(). The buft address is enough to
tell the plain hexagon buft from the repack buft, because
ggml_backend_buffer_is_hexagon_repack() itself compares buft pointers.

Everything else is unchanged from v2: the diagnostic stays on the ALWAYS
channel (GGMLHEXAGON_LOG_VERBOSE) so cfg dump_debug_info = 0 cannot
swallow it, and output is capped at 256 lines.

It changes no control flow: the same reject() is still returned.
"""

import io
import os
import sys

MARK = "op15-ci-mmid-diag-v3"

F = "ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp"

# ---------------------------------------------------------------------------
# [D1] diagnose the rejected src0 right before the guard rejects it.
# Anchored on the guard's own two lines, so it only exists after
# patch_op15_mmid_repack_guard.py has been applied.
# ---------------------------------------------------------------------------
D1_OLD = """            if (src0->buffer && !ggml_backend_buffer_is_hexagon_repack(src0->buffer)) {
                return reject("not_repacked", &ctx->n_mmid_reject_notrep);
            }"""

D1_NEW = """            if (src0->buffer && !ggml_backend_buffer_is_hexagon_repack(src0->buffer)) {
                /* [%s] classify WHY this weight is not in the repack buft.
                 *
                 * SAFETY: this block performs FIELD READS ONLY. It must never
                 * call through buffer->iface or buft->iface. llama.cpp's
                 * weight_buft_supported() probes a buft by allocating a
                 * size=0 dummy buffer and calling supports_op on it, so this
                 * runs during "Loading model..." on a probe buffer whose
                 * interface is not guaranteed to be populated. v2 called
                 * iface.get_base()/iface.get_name() here and crashed the
                 * jz24j build with SIGSEGV fault addr 0x0 at ngl16 and ngl17.
                 *
                 * Emitted on the ALWAYS channel (GGMLHEXAGON_LOG_VERBOSE) on
                 * purpose: the gated channel returns immediately when cfg
                 * dump_debug_info == 0, which silently swallowed the v1
                 * LOG_WARN version of this diagnostic. The always channel
                 * reaches both the terminal and logcat, so dump_debug_info
                 * can stay at 0.
                 *
                 * pool_id=-1  -> data pointer is outside every registered pool,
                 *                so the bytes are still RAW ggml, not tiled.
                 *                That is the dangerous case, not graceful
                 *                degradation.
                 * pool_id>=0  -> the weight IS in the pool but its buffer is
                 *                not the repack buft, i.e. llama.cpp routed it
                 *                to the plain hexagon buft and set_tensor
                 *                never repacked it.
                 *
                 * buft=%%p is the buft ADDRESS, not its name: the address is
                 * what ggml_backend_buffer_is_hexagon_repack() compares, so it
                 * is sufficient to tell the plain buft from the repack buft
                 * without dereferencing the interface.
                 *
                 * Only the buft-pointer comparison is declared above this
                 * validator, so the pool test is inlined here against
                 * rpc_mempool (pool 0) plus, when multipool is active, every
                 * entry of rpc_mempool_bases[]. */
                {
                    static uint64_t s_mmid_diag_lines = 0;
                    if (s_mmid_diag_lines < 256) {
                        s_mmid_diag_lines++;
                        const void * buft_p = (const void *)src0->buffer->buft;
                        const void * buf_p  = (const void *)src0->buffer;
                        const void * dp     = (const void *)src0->data;
                        int      pool_id = -1;
                        size_t   pool_off = 0;
                        {
                            const char * p = (const char *)dp;
                            const char * b0 = (const char *)ctx->rpc_mempool;
                            if (b0 && p >= b0 && p < b0 + (ptrdiff_t)ctx->rpc_mempool_len) {
                                pool_id  = 0;
                                pool_off = (size_t)(p - b0);
                            } else if (ctx->rpc_mempool_n_pools > 1) {
                                for (uint32_t i = 1; i < ctx->rpc_mempool_n_pools; i++) {
                                    const char * bi = (const char *)ctx->rpc_mempool_bases[i];
                                    if (!bi) continue;
                                    if (p >= bi && p < bi + (ptrdiff_t)ctx->rpc_mempool_stride) {
                                        pool_id  = (int)i;
                                        pool_off = (size_t)i * ctx->rpc_mempool_stride + (size_t)(p - bi);
                                        break;
                                    }
                                }
                            }
                        }
                        GGMLHEXAGON_LOG_VERBOSE(
                            "[mmiddiag] not_repacked name=%%s buft=%%p data=%%p "
                            "pool_id=%%d pool_off=%%zu n_pools=%%u pool_len=%%zu stride=%%zu "
                            "nbytes=%%zu ne=[%%d,%%d,%%d,%%d] buf=%%p buf_size=%%zu",
                            src0->name ? src0->name : "(unnamed)",
                            buft_p, dp, pool_id, pool_off,
                            (unsigned)ctx->rpc_mempool_n_pools,
                            (size_t)ctx->rpc_mempool_len,
                            (size_t)ctx->rpc_mempool_stride,
                            (size_t)ggml_nbytes(src0),
                            (int)src0->ne[0], (int)src0->ne[1],
                            (int)src0->ne[2], (int)src0->ne[3],
                            buf_p,
                            (size_t)src0->buffer->size);
                    }
                }
                return reject("not_repacked", &ctx->n_mmid_reject_notrep);
            }""" % MARK

EDITS = [
    ("D1 not_repacked 拒绝点诊断", F, D1_OLD, D1_NEW),
]


def read(p):
    with io.open(p, "r", encoding="utf-8") as f:
        return f.read()


def write(p, s):
    with io.open(p, "w", encoding="utf-8", newline="") as f:
        f.write(s)


def check():
    if not os.path.exists(F):
        print("FAIL: 找不到 %s（cwd 是否为仓库根？）" % F)
        return False
    src = read(F)

    if MARK in src:
        # already applied -> verify the payload is complete
        if "mmiddiag] not_repacked name=" in src and "pool_id=" in src:
            print("SKIP: %s 已应用且内容完整" % MARK)
            return "SKIP"
        print("FAIL: 找到 %s 标记但诊断代码不完整（部分还原？）" % MARK)
        return False

    # An older diagnostic (v1/v2) means the anchor is gone; a fresh checkout
    # is required. v2 in particular must not be left in place: it crashes on
    # the size=0 probe buffer.
    for old_mark in ("op15-ci-mmid-diag-v2", "op15-ci-mmid-diag"):
        if old_mark in src and D1_OLD not in src:
            print("FAIL: 检测到旧版诊断 %s 已应用，锚点已消失" % old_mark)
            print("      v2 会在 size=0 探测 buffer 上崩，必须在干净 checkout 上重新应用")
            return False

    # sanity: the guard must be present first
    if D1_OLD not in src:
        print("FAIL: 未找到 guard 的 not_repacked 拒绝点")
        print("      patch_op15_mmid_repack_guard.py 是否已应用？")
        return False

    # the fields the diagnostic reads must exist on the context
    for field in ("rpc_mempool_n_pools", "rpc_mempool_stride", "rpc_mempool_bases"):
        if field not in src:
            print("FAIL: 上下文缺少字段 %s（patch_op15_multipool.py 是否已应用？）" % field)
            return False

    for label, _p, old, _new in EDITS:
        n = src.count(old)
        if n != 1:
            print("FAIL: %s 锚点出现 %d 次（应为 1）" % (label, n))
            return False
    print("CHECK OK: 锚点唯一 + multipool 字段齐备")
    return True


def apply():
    srcs = {F: read(F)}
    for label, p, old, new in EDITS:
        srcs[p] = srcs[p].replace(old, new, 1)
        print("  applied: %s" % label)

    out = srcs[F]
    if "mmiddiag] not_repacked name=" not in out:
        print("FAIL: 诊断日志未写入")
        return False

    # The diagnostic must be on the always channel, otherwise dump_debug_info=0
    # swallows it again (this is exactly what broke v1).
    if "GGMLHEXAGON_LOG_VERBOSE(\n                            \"[mmiddiag]" not in out:
        print("FAIL: 诊断未走 always 通道（dump_debug_info=0 时会被吞）")
        return False

    # Only the block this patch inserted may not reference functions defined
    # below the validator. Check the inserted text itself, not the whole file
    # (the file already contains those functions' definitions and other calls).
    # Comment lines are skipped: the block's own comment explains why those
    # functions are avoided, so it names them.
    code_only = "\n".join(
        ln for ln in D1_NEW.splitlines() if not ln.strip().startswith("*")
    )
    for bad in ("ggml_backend_buft_is_hexagon(", "ggml_backend_buft_is_hexagon_repack(",
                "ggmlhexagon_pool_of_ptr("):
        if bad in code_only:
            print("FAIL: 诊断代码调用了 validator 之后才定义的函数: %s" % bad)
            return False

    # v3 core invariant: no indirect calls through the buffer/buft interface.
    # This is what crashed v2 on the size=0 probe buffer.
    for bad in ("iface.get_base(", "iface.get_name(", "iface.set_tensor(",
                "iface.get_tensor(", "iface.free_buffer(", "iface.init_tensor("):
        if bad in code_only:
            print("FAIL: 诊断代码通过 interface 做间接调用: %s" % bad)
            print("      这会在 size=0 探测 buffer 上 SIGSEGV（v2 的问题）")
            return False

    # guard itself must be untouched
    if 'return reject("not_repacked", &ctx->n_mmid_reject_notrep);' not in out:
        print("FAIL: guard 的 reject 调用丢失")
        return False
    write(F, out)
    print("OK: %s 已应用" % MARK)
    return True


def main():
    if "--check" in sys.argv:
        r = check()
        sys.exit(0 if r else 1)
    r = check()
    if r == "SKIP":
        sys.exit(0)
    if not r:
        sys.exit(1)
    sys.exit(0 if apply() else 1)


if __name__ == "__main__":
    main()
