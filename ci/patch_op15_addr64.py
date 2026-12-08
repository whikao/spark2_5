#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
op15 64-bit mempool addressing (jz24, ngl=22 enabler)

Problem
-------
`struct htp_tensor.data` is declared uint64_t (htp-ops.h:175) and the whole
DSP stack is 64-bit clean:

  * `dma_addr_t` is uint64_t when __HVX_ARCH__ > 79 (device is QCOM_HTP_V81)
  * the 2D DMA descriptor carries src_upper/dst_upper and switches to
    desc_type=10 (40-bit mode) when either address has high bits set
  * `htp_tensor_is_extended()` already tests `data >> 32`
  * cache maintenance uses uintptr_t / char *

The one thing that breaks it is an explicit narrowing cast in op15:

    htp->data = (uint32_t)(uintptr_t)(ion_base + ht->data_offset);

The upstream tree already carries `(uint64_t)` here; op15 regressed to
`(uint32_t)`. With GGML_HEXAGON_RPC_MMAP_EXTENDED=1 the pool base lands above
4 GiB, so EVERY tensor pointer is truncated -- which is why a 6010 MiB single
pool crashes even at ngl=16 (weights only ~3830 MiB): the base itself is out of
32-bit range, independent of the tensor offset.

Two more narrowings block a >4 GiB logical space:

  * `hex_tensor_desc.data_offset` is uint32_t -- a tensor sitting past 4 GiB
    in the logical space cannot be described at all.
  * `ggml_htp_execute_batch(in uint32 batch_offset, ...)` -- the batch
    descriptor is bump-allocated after the weights, i.e. past 4 GiB once the
    model needs more than 4 GiB of pool.

Fix
---
1. htp/dsp-ctx.h      : data_offset uint32_t -> uint64_t (shared AP/DSP layout)
2. htp/entry.c        : htp->data cast -> uint64_t; execute_batch takes
                        (batch_offset_lo, batch_offset_hi) and reassembles a
                        uint64_t; offset locals widened; log formats fixed
3. htp/ggml_htp.idl   : execute_batch gains batch_offset_hi
4. ggml-hexagon-fastrpc.cpp : drop the (uint32_t) narrowing on data_offset and
                        batch_offset; pass lo/hi at all five call sites

`register_rpcmem` already splits a 64-bit size into (size_lo, size_hi), so the
lo/hi scalar convention is established in this IDL -- execute_batch follows it
instead of relying on IDL uint64 support.

Compatibility
-------------
* Single pool <= 4 GiB: offsets and pointers are numerically identical, the
  generated behaviour is unchanged. ngl=16 at MIB=3968 keeps working.
* The IDL arity change means the AP and DSP halves MUST be rebuilt together;
  yml builds both from the same tree, so this holds.
* hex_tensor_desc grows from 116 to 128 bytes. Both sides include the same
  dsp-ctx.h and the batch header is sized with a compile-time sizeof(), so
  nothing drifts at runtime.

Usage
-----
  python3 patch_op15_addr64.py            # apply
  python3 patch_op15_addr64.py --check    # verify anchors, do not write
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(".")
F = ROOT / "ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp"
E = ROOT / "ggml/src/ggml-hexagon/htp/entry.c"
H = ROOT / "ggml/src/ggml-hexagon/htp/dsp-ctx.h"
I = ROOT / "ggml/src/ggml-hexagon/htp/ggml_htp.idl"

MARK = "[op15-ci] addr64:"

# (label, path, old, new)
EDITS = [
    # ---------------- shared descriptor layout ----------------
    (
        "H1 data_offset -> uint64_t",
        H,
        "    uint32_t data_offset;     /* byte offset of data in mempool */",
        "    uint64_t data_offset;     /* [op15-ci] addr64: byte offset of data in mempool (logical space may exceed 4 GiB) */",
    ),
    # ---------------- IDL ----------------
    (
        "I1 execute_batch lo/hi",
        I,
        "   AEEResult execute_batch(in uint32 batch_offset, in uint32 batch_size);",
        "   AEEResult execute_batch(in uint32 batch_offset_lo, in uint32 batch_offset_hi, in uint32 batch_size);",
    ),
    # ---------------- DSP side ----------------
    (
        "E1 htp->data cast",
        E,
        "    htp->data  = (uint32_t)(uintptr_t)(ion_base + ht->data_offset);",
        "    htp->data  = (uint64_t)(uintptr_t)(ion_base + ht->data_offset);  /* [op15-ci] addr64: pool base may live above 4 GiB */",
    ),
    (
        "E2 execute_batch signature",
        E,
        "AEEResult ggml_htp_execute_batch(remote_handle64 h, uint32_t batch_offset, uint32_t batch_size) {\n"
        "    g_dsp_ctx = (struct dsp_context *)h;\n"
        "    if (!g_dsp_ctx) return AEE_EBADPARM;",
        "AEEResult ggml_htp_execute_batch(remote_handle64 h, uint32_t batch_offset_lo, uint32_t batch_offset_hi, uint32_t batch_size) {\n"
        "    g_dsp_ctx = (struct dsp_context *)h;\n"
        "    if (!g_dsp_ctx) return AEE_EBADPARM;\n"
        "    /* [op15-ci] addr64: the batch descriptor sits after the weights, so a\n"
        "     * >4 GiB logical space needs the high half of the offset. */\n"
        "    const uint64_t batch_offset = ((uint64_t)batch_offset_hi << 32) | (uint64_t)batch_offset_lo;",
    ),
    (
        "E3 bounds-check offset width",
        E,
        "        const uint32_t off = tens[ti].data_offset;\n"
        "        const uint32_t len = tens[ti].data_len;",
        "        const uint64_t off = tens[ti].data_offset;   /* [op15-ci] addr64 */\n"
        "        const uint32_t len = tens[ti].data_len;",
    ),
    (
        "E4 bounds-check log format",
        E,
        '            GGMLHEXAGON_LOG_ERROR("tensor %u: range out of bounds off=%u len=%u pool=%u size=%zu",\n'
        "                                  ti, off, len, pid, psize);",
        '            GGMLHEXAGON_LOG_ERROR("tensor %u: range out of bounds off=%llu len=%u pool=%u size=%zu",\n'
        "                                  ti, (unsigned long long)off, len, pid, psize);",
    ),
    (
        "E5 last-off probe width",
        E,
        "        uint32_t last_off = tens[ops[hdr->n_ops - 1].dst_idx[0]].data_offset;",
        "        uint64_t last_off = tens[ops[hdr->n_ops - 1].dst_idx[0]].data_offset;  /* [op15-ci] addr64 */",
    ),
    # ---------------- AP side ----------------
    (
        "A1 tensor offset (mempool tensor)",
        F,
        "            td->data_offset = (uint32_t)t_off;",
        "            td->data_offset = (uint64_t)t_off;  /* [op15-ci] addr64 */",
    ),
    (
        "A2 tensor offset (heap mirror)",
        F,
        "                td->data_offset = (uint32_t)moff;",
        "                td->data_offset = (uint64_t)moff;  /* [op15-ci] addr64 */",
    ),
    (
        "A3 tensor offset (tiled repack)",
        F,
        "                td->data_offset = it->second;",
        "                td->data_offset = (uint64_t)it->second;  /* [op15-ci] addr64 */",
    ),
    (
        "A4 batch offset width",
        F,
        "    uint32_t batch_offset = (uint32_t)batch_offset_aligned;",
        "    uint64_t batch_offset = batch_offset_aligned;  /* [op15-ci] addr64: descriptor may sit past 4 GiB */",
    ),
    (
        "A5 submit log format",
        F,
        '    GGMLHEXAGON_LOG_DEBUG("mempool-batch: submitted offset=0x%x size=%u (%u ops, %u tensors)", batch_offset, total_desc_size, n_ops, n_tensors);',
        '    GGMLHEXAGON_LOG_DEBUG("mempool-batch: submitted offset=0x%llx size=%u (%u ops, %u tensors)", (unsigned long long)batch_offset, total_desc_size, n_ops, n_tensors);',
    ),
    (
        "A6 call site: init warmup",
        F,
        "    int err = ggml_htp_execute_batch(ctx->ggmlop_handle, 0, 0xFFFB);",
        "    int err = ggml_htp_execute_batch(ctx->ggmlop_handle, 0, 0, 0xFFFB);",
    ),
    (
        "A7 call site: cache-mode push",
        F,
        "            int opts_err = ggml_htp_execute_batch(ctx->ggmlop_handle, payload, 0xFFFC);",
        "            int opts_err = ggml_htp_execute_batch(ctx->ggmlop_handle, payload, 0, 0xFFFC);",
    ),
    (
        "A8 call site: warmup",
        F,
        "            int warmup_err = ggml_htp_execute_batch(ctx->ggmlop_handle, 0, 0xFFFB);",
        "            int warmup_err = ggml_htp_execute_batch(ctx->ggmlop_handle, 0, 0, 0xFFFB);",
    ),
    (
        "A9 call site: weight-inval reset",
        F,
        "        int rst_err = ggml_htp_execute_batch(ctx->ggmlop_handle, reset_payload, 0xFFFC);",
        "        int rst_err = ggml_htp_execute_batch(ctx->ggmlop_handle, reset_payload, 0, 0xFFFC);",
    ),
    (
        "A10 call site: real batch",
        F,
        "    int hexagon_error = ggml_htp_execute_batch(ctx->ggmlop_handle, batch_offset, total_desc_size);",
        "    int hexagon_error = ggml_htp_execute_batch(ctx->ggmlop_handle,\n"
        "                                              (uint32_t)(batch_offset & 0xFFFFFFFFu),\n"
        "                                              (uint32_t)(batch_offset >> 32),\n"
        "                                              total_desc_size);",
    ),
    # ---------------- ABI guard ----------------
    # Widening data_offset grows hex_tensor_desc from 116 to 120 bytes. AP is
    # aarch64 and the DSP is Hexagon; if the two toolchains ever disagreed on
    # the struct size, every tensor entry would be read at the wrong stride --
    # a silent data corruption that is very hard to diagnose. Ship the size in
    # the batch header (previously an unused reserved field) and have the DSP
    # refuse the batch when it does not match its own sizeof.
    (
        "A11 publish descriptor size",
        F,
        "    hdr->total_size   = total_desc_size;",
        "    hdr->total_size   = total_desc_size;\n"
        "    /* [op15-ci] addr64: ABI guard -- the DSP checks this against its own\n"
        "     * sizeof(hex_tensor_desc) before walking the tensor table. */\n"
        "    hdr->reserved     = (uint32_t)sizeof(hex_tensor_desc);",
    ),
    (
        "E8 verify descriptor size",
        E,
        "    if (hdr->n_ops == 0 || hdr->n_tensors == 0) {",
        "    /* [op15-ci] addr64: ABI guard -- data_offset is now 64-bit, so the\n"
        "     * descriptor grew. A mismatch here means AP and DSP disagree on the\n"
        "     * tensor stride; bail out instead of reading garbage. */\n"
        "    if (hdr->reserved != 0 && hdr->reserved != (uint32_t)sizeof(hex_tensor_desc)) {\n"
        "        GGMLHEXAGON_LOG_ERROR(\"descriptor ABI mismatch: AP=%u DSP=%u\",\n"
        "                              hdr->reserved, (uint32_t)sizeof(hex_tensor_desc));\n"
        "        return AEE_EBADPARM;\n"
        "    }\n"
        "    if (hdr->n_ops == 0 || hdr->n_tensors == 0) {",
    ),
]

# Diagnostic log lines print data_offset with a 32-bit format specifier. Once
# data_offset is 64-bit the value prints truncated, which is exactly the kind
# of misleading output you do not want while debugging a >4 GiB pool. Both
# patterns are anchored so they cannot touch the declarations rewritten by E3
# (bounds check) or E5 (last-off probe).
REGEX_EDITS = [
    (
        "E6 diag log format specifiers",
        E,
        r"off=0x%x ptr=%p",
        "off=0x%llx ptr=%p",
    ),
    (
        "E7 diag log offset arguments",
        E,
        r"(\n\s+i, (?:k, )?)(tens\[op->(?:src|dst)_idx\[[^\]]+\]\]\.data_offset)",
        r"\1(unsigned long long)\2",
    ),
]


def read(p):
    return p.read_text(encoding="utf-8")


def write(p, s):
    p.write_text(s, encoding="utf-8")


def main():
    check_only = "--check" in sys.argv

    for p in (F, E, H, I):
        if not p.exists():
            print("FAIL: 缺少文件 %s" % p)
            return 1

    srcs = {p: read(p) for p in (F, E, H, I)}

    # ---- post-verify runs on every invocation, not just after applying ----
    # A marker-only idempotency check would report "already applied" when a
    # later patch (or a partial revert) put one of the narrowings back, and the
    # build would ship a binary that still truncates addresses.
    bad = []
    if "(uint32_t)(uintptr_t)(ion_base" in srcs[E]:
        bad.append("entry.c 仍有 32 位指针强转")
    if "uint32_t data_offset;" in srcs[H]:
        bad.append("dsp-ctx.h data_offset 仍是 32 位")
    if "batch_offset_hi" not in srcs[I]:
        bad.append("IDL 未加 batch_offset_hi")
    if "uint32_t batch_offset = (uint32_t)" in srcs[F]:
        bad.append("AP 侧 batch_offset 仍被截断")
    if "ggml_htp_execute_batch(ctx->ggmlop_handle, batch_offset, total_desc_size)" in srcs[F]:
        bad.append("AP 侧真实 batch 调用未传 lo/hi")
    if "off=0x%x ptr=%p" in srcs[E]:
        bad.append("诊断日志仍用 32 位格式符打印 data_offset")
    if "descriptor ABI mismatch" not in srcs[E]:
        bad.append("DSP 侧缺少描述符 ABI 守卫")
    if "hdr->reserved     = (uint32_t)sizeof(hex_tensor_desc);" not in srcs[F]:
        bad.append("AP 侧未发布描述符大小")
    # every execute_batch call must now have 3 args
    for line in srcs[F].splitlines():
        s = line.strip()
        if s.startswith("int ") and "ggml_htp_execute_batch(" in s and ")" in s:
            if s.count(",") < 3:
                bad.append("调用点参数不足 3 个: %s" % s[:80])

    # ---- idempotency: fully applied? ----
    already = all(MARK in srcs[p] for p in (F, E, H)) and "batch_offset_hi" in srcs[I]
    if already:
        if bad:
            print("FAIL: 补丁标记齐全但内容不完整（改动被还原或被后续补丁覆盖）")
            for s in bad:
                print("  - " + s)
            return 1
        print("SKIP: 补丁已应用且校验通过")
        return 0

    # ---- anchor validation ----
    problems = []
    for label, p, old, _new in EDITS:
        n = srcs[p].count(old)
        if n != 1:
            problems.append("%s: 锚点出现 %d 次（应为 1）" % (label, n))

    for label, p, pat, _new in REGEX_EDITS:
        n = len(re.findall(pat, srcs[p]))
        if n < 1:
            problems.append("%s: 正则未匹配到任何位置" % label)
        else:
            print("regex %s: 命中 %d 处" % (label, n))

    if problems:
        print("FAIL: 锚点校验未通过")
        for s in problems:
            print("  - " + s)
        return 1

    if check_only:
        print("CHECK OK: %d 处锚点全部唯一 + %d 组正则已命中" % (len(EDITS), len(REGEX_EDITS)))
        return 0

    # ---- apply ----
    for label, p, old, new in EDITS:
        srcs[p] = srcs[p].replace(old, new, 1)
        print("applied: %s" % label)

    for label, p, pat, repl in REGEX_EDITS:
        srcs[p], n = re.subn(pat, repl, srcs[p])
        print("applied: %s (%d 处)" % (label, n))

    for p, s in srcs.items():
        write(p, s)

    print("OK: %d 处锚点改动 + %d 组正则改动已应用并通过校验" % (len(EDITS), len(REGEX_EDITS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
