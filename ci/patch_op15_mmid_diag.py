#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
op15 MMID not_repacked diagnostics (jz24h)

Problem
-------
ngl>=17 fails with:

    [mmidprobe] MMID reject reason=not_repacked src0=q5_K ne=[1792,2048,32,1]
    decode: Compute error. off = 0, n_batch = 512, ret = -3

The `not_repacked` verdict comes from patch_op15_mmid_repack_guard.py:

    if (src0->buffer && !ggml_backend_buffer_is_hexagon_repack(src0->buffer)) {
        return reject("not_repacked", &ctx->n_mmid_reject_notrep);
    }

`ggml_backend_buffer_is_hexagon_repack()` only compares the buffer's buft
pointer against `&ctx->repack_buffer_type`. It carries NO information about
where the weight bytes actually live, so the existing log line cannot tell
apart the three very different situations that all produce it:

  (a) the weight was allocated on the CPU backend (pool truly exhausted),
  (b) the weight landed in the plain hexagon buft instead of the repack buft
      (so set_tensor never repacked it and the bytes are still RAW ggml),
  (c) the weight IS in the repack buft but its data pointer sits outside every
      registered pool (set_tensor then took the `memcpy` branch -- RAW layout
      handed to tiled HMX kernels).

Only (a) is the graceful-degradation case the guard was written for. (b) and
(c) are bugs: the tensor is routed to CPU or left RAW, and the graph fails.

This patch adds one WARN line at the rejection site that reports, for the
rejected src0:
  * buft name + whether it is hexagon / hexagon-repack,
  * the data pointer's pool id via ggmlhexagon_pool_of_ptr(),
  * whether the data pointer falls inside the repack buffer's own range,
  * the tensor name.

It changes no control flow: the same reject() is still returned.
"""

import io
import os
import sys

MARK = "op15-ci-mmid-diag"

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
                 * Only ggml_backend_buffer_is_hexagon_repack() is declared above
                 * this validator (line ~100); ggml_backend_buft_is_hexagon() and
                 * ggmlhexagon_pool_of_ptr() are defined further down (5198 /
                 * multipool F2), so they are NOT callable here. The pool test is
                 * therefore inlined against rpc_mempool (pool 0) plus, when
                 * multipool is active, every entry of rpc_mempool_bases[].
                 *
                 * pool_id=-1 means the data pointer is outside every pool, i.e.
                 * set_tensor took its memcpy branch and the bytes are still RAW
                 * ggml -- that is the dangerous case, not graceful degradation. */
                {
                    const char * buft_name = src0->buffer->buft
                        ? src0->buffer->buft->iface.get_name(src0->buffer->buft)
                        : "(null buft)";
                    const void * dp = (const void *)src0->data;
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
                    GGMLHEXAGON_LOG_WARN(
                        "[mmiddiag] not_repacked name=%%s buft=%%s data=%%p "
                        "pool_id=%%d pool_off=%%zu n_pools=%%u pool_len=%%zu stride=%%zu "
                        "nbytes=%%zu ne=[%%d,%%d,%%d,%%d]",
                        src0->name ? src0->name : "(unnamed)",
                        buft_name, dp, pool_id, pool_off,
                        (unsigned)ctx->rpc_mempool_n_pools,
                        (size_t)ctx->rpc_mempool_len,
                        (size_t)ctx->rpc_mempool_stride,
                        (size_t)ggml_nbytes(src0),
                        (int)src0->ne[0], (int)src0->ne[1],
                        (int)src0->ne[2], (int)src0->ne[3]);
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
