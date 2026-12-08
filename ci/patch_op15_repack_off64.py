#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
op15 repack offset table -> 64-bit (jz24g, ngl>=17 enabler)

Problem
-------
`patch_op15_addr64.py` widened every *descriptor* field that carries a pool
offset:

  * `hex_tensor_desc.data_offset`   uint32_t -> uint64_t   (dsp-ctx.h)
  * `td->data_offset = (uint32_t)t_off;`  -> (uint64_t)    (A1)
  * `td->data_offset = (uint32_t)moff;`   -> (uint64_t)    (A2)
  * `td->data_offset = it->second;`        -> (uint64_t)    (A3)

A3 is the tiled/repacked-weight path, and it is the one that still breaks:

    // fastrpc.cpp:333
    std::unordered_map<const void *, uint32_t> tiled_ion_offsets;
                                              ^^^^^^^^ value type is 32-bit

    // fastrpc.cpp:6101 (multipool F10 rewrote the RHS, kept the cast)
    ctx->tiled_ion_offsets[t->data] = (uint32_t)tiled_off;
                                      ^^^^^^^^ truncated on WRITE

    // fastrpc.cpp:6210 (addr64 A3)
    td->data_offset = (uint64_t)it->second;
                      ^^^^^^^^ widening a value that already lost its high bits

The repacked expert weights are bump-allocated in the logical pool space, so
their offsets grow with the number of offloaded layers. `cum_repack_bytes`
reached 4257824768 (~3.96 GiB) at ngl=17 -- right at the 4 GiB boundary. From
that point on every offset written into `tiled_ion_offsets` is truncated, the
descriptor points at the wrong bytes, and the MMID validator rejects the op:

    [mmidprobe] MMID reject reason=not_repacked src0=q5_K ne=[2048,1792,32,1]
    mmid route: ... notrep_rej=96 ... validate_pass=1152

...which surfaces as `ggml_backend_sched_graph_compute_async failed with error
-1` / `llama_decode: failed to decode, ret = -3` / `Compute error.`

ngl=16 stays under 4 GiB of repack, so it keeps working (51.0 / 28.1 t/s).
That is exactly the observed "ngl ceiling is 16".

Fix
---
1. fastrpc.cpp:333  map value type uint32_t -> uint64_t
2. fastrpc.cpp:6101 write cast (uint32_t) -> (uint64_t)
                    (both the upstream form and the multipool F10 form)
3. fastrpc.cpp:6210 keep addr64's (uint64_t) -- verify, do not re-apply

The DSP side needs no change: `hex_tensor_desc.data_offset` is already
uint64_t (addr64 H1) and `entry.c` reassembles a 64-bit pointer (addr64 E1).
"""

import os
import re
import sys

ROOT = os.getcwd()
F = "ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp"
MARK = "[op15-ci] repack64"

EDITS = [
    (
        "R1 tiled_ion_offsets value type -> uint64_t",
        F,
        "    std::unordered_map<const void *, uint32_t> tiled_ion_offsets;",
        "    std::unordered_map<const void *, uint64_t> tiled_ion_offsets;  /* %s: repacked weights may sit past 4 GiB */" % MARK,
    ),
    (
        "R2 write cast (multipool F10 form)",
        F,
        "                ctx->tiled_ion_offsets[t->data] = (uint32_t)tiled_off;",
        "                ctx->tiled_ion_offsets[t->data] = (uint64_t)tiled_off;  /* %s */" % MARK,
    ),
    (
        "R3 write cast (upstream form)",
        F,
        "                ctx->tiled_ion_offsets[t->data] = (uint32_t)(dp - ion_base);",
        "                ctx->tiled_ion_offsets[t->data] = (uint64_t)(dp - ion_base);  /* %s */" % MARK,
    ),
]

# R2/R3 are the same statement in two shapes; exactly one of them exists.
ALTERNATIVES = {"R2 write cast (multipool F10 form)", "R3 write cast (upstream form)"}


def read(p):
    with open(p, encoding="utf-8") as fh:
        return fh.read()


def write(p, s):
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(s)


def main():
    check_only = "--check" in sys.argv

    if not os.path.exists(F):
        print("FAIL: 找不到 %s（请在仓库根目录运行）" % F)
        return 1

    srcs = {F: read(F)}
    src = srcs[F]

    # ---- already applied? ----
    if MARK in src:
        bad = []
        if "unordered_map<const void *, uint32_t> tiled_ion_offsets" in src:
            bad.append("map 值类型仍是 uint32_t")
        for line in src.splitlines():
            if "tiled_ion_offsets[t->data] =" in line and "(uint32_t)" in line:
                bad.append("写入仍是 (uint32_t): %s" % line.strip()[:80])
        if bad:
            print("FAIL: 补丁标记齐全但内容不完整（改动被还原或被后续补丁覆盖）")
            for s in bad:
                print("  - " + s)
            return 1
        print("SKIP: 补丁已应用且校验通过")
        return 0

    # ---- anchor validation ----
    problems = []
    hits = {}
    for label, _p, old, _new in EDITS:
        hits[label] = src.count(old)

    if hits["R1 tiled_ion_offsets value type -> uint64_t"] != 1:
        problems.append(
            "R1: 声明锚点出现 %d 次（应为 1）" % hits["R1 tiled_ion_offsets value type -> uint64_t"]
        )

    # exactly one of R2 / R3 must be present
    alt_hits = {k: hits[k] for k in ALTERNATIVES}
    present = [k for k, n in alt_hits.items() if n == 1]
    if len(present) != 1:
        problems.append(
            "R2/R3: 写入语句应恰好命中一种写法，实际 %s" % alt_hits
        )

    if problems:
        print("FAIL: 锚点校验未通过")
        for s in problems:
            print("  - " + s)
        return 1

    if check_only:
        print("CHECK OK: R1 唯一 + 写入语句命中 %s" % present[0])
        return 0

    # ---- apply ----
    for label, _p, old, new in EDITS:
        if label in ALTERNATIVES and label not in present:
            continue
        srcs[F] = srcs[F].replace(old, new, 1)
        print("applied: %s" % label)

    # ---- verify ----
    out = srcs[F]
    if "unordered_map<const void *, uint32_t> tiled_ion_offsets" in out:
        print("FAIL: map 值类型未改成 uint64_t")
        return 1
    for line in out.splitlines():
        if "tiled_ion_offsets[t->data] =" in line and "(uint32_t)" in line:
            print("FAIL: 写入仍是 (uint32_t): %s" % line.strip()[:80])
            return 1
    if "td->data_offset = it->second;" in out:
        print("WARN: A3 未应用（td->data_offset = it->second; 仍是隐式 32 位）")
        print("      请确认 patch_op15_addr64.py 在本补丁之前运行")

    write(F, out)
    print("OK: repack 偏移表已改为 64 位（map 值类型 + 写入强转）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
