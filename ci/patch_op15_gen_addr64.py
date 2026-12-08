#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
op15: hand-patch the checked-in qaic gen/ output for the addr64 IDL change

Why this exists
---------------
`patch_op15_addr64.py` changes `ggml_htp.idl` so that `execute_batch` carries
the high half of the batch offset:

    AEEResult execute_batch(in uint32 batch_offset_lo,
                            in uint32 batch_offset_hi,
                            in uint32 batch_size);

But `htp/gen/` is *checked-in qaic output* (ggml_htp.h + ggml_htp_stub.c +
ggml_htp_skel.c), and it is what the build actually compiles:

  * AP  : ggml-hexagon-fastrpc.cpp:106 `#include "ggml_htp.h"` resolves through
          the `htp` include dir, i.e. htp/gen/ggml_htp.h
  * DSP : the first failed build reported
          `htp/gen/ggml_htp.h:268: ... requires 3 arguments, but 4 were provided`

So changing the IDL alone leaves a 3-arg stub declaration behind and the build
fails with "no matching function for call to 'ggml_htp_execute_batch'".

The previous attempt tried to make CMake regenerate gen/ by `rm -rf`-ing the
directory. That was wrong on two counts: it deletes the very files the
validation step checks for, and `build_idl` writes into
`${CMAKE_CURRENT_BINARY_DIR}`, not into the source tree.

This script patches the three gen files in place instead. It is a mechanical
transcription of what qaic itself emits for a 3x uint32 method, and
`register_rpcmem(ion_fd, size_lo, size_hi)` in the very same files is the
worked example for every single edit:

  * ggml_htp.h        : declaration gains `uint32 batch_offset_hi`
  * ggml_htp_stub.c   : stub uses _stub_method_1 (3 in-params) instead of
                        _stub_method_2 (2 in-params)
  * ggml_htp_skel.c   : dispatch calls _skel_method_1 (3 in-params)
  * both methods[5]   : the execute_batch entry becomes 3,3 / 0xc like
                        register_rpcmem

`__QAIC_IMPL(ff)` is an identity macro (ggml_htp.h:22), so the DSP-side
implementation name is unaffected.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(".")
GEN = ROOT / "ggml/src/ggml-hexagon/htp/gen"
GH = GEN / "ggml_htp.h"
GS = GEN / "ggml_htp_stub.c"
GK = GEN / "ggml_htp_skel.c"

MARK = "[op15-ci] gen-addr64:"

# --- ggml_htp.h: the declaration both sides compile against -----------------
H_DECL_OLD = (
    "__QAIC_HEADER_EXPORT AEEResult __QAIC_HEADER(ggml_htp_execute_batch)"
    "(remote_handle64 _h, uint32 batch_offset, uint32 batch_size)"
    " __QAIC_HEADER_ATTRIBUTE;"
)
H_DECL_NEW = (
    "/* [op15-ci] gen-addr64: batch descriptor can sit past 4 GiB */\n"
    "__QAIC_HEADER_EXPORT AEEResult __QAIC_HEADER(ggml_htp_execute_batch)"
    "(remote_handle64 _h, uint32 batch_offset_lo, uint32 batch_offset_hi,"
    " uint32 batch_size) __QAIC_HEADER_ATTRIBUTE;"
)

# --- methods[5] entry for execute_batch (identical text in stub.c and skel.c)
# register_rpcmem is {...,0xc,0x0,3,3,(&(parameterArrays[0])),0x4,0x0}; this
# turns execute_batch's 2-in / 8-byte entry into the same 3-in / 12-byte shape.
METHODS_OLD = (
    "{REMOTE_SCALARS_MAKEX(0,0,0x1,0x0,0x0,0x0),0x8,0x0,2,2,"
    "(&(parameterArrays[0])),0x4,0x0}};"
)
METHODS_NEW = (
    "{REMOTE_SCALARS_MAKEX(0,0,0x1,0x0,0x0,0x0),0xc,0x0,3,3,"
    "(&(parameterArrays[0])),0x4,0x0}};"
)

# --- stub.c: 2 in-params -> 3 in-params ------------------------------------
STUB_OLD = (
    "__QAIC_STUB_EXPORT AEEResult __QAIC_STUB(ggml_htp_execute_batch)"
    "(remote_handle64 _handle, uint32 batch_offset, uint32 batch_size)"
    " __QAIC_STUB_ATTRIBUTE {\n"
    "   uint32_t _mid = 4;\n"
    "   return _stub_method_2(_handle, _mid, (uint32_t*)&batch_offset,"
    " (uint32_t*)&batch_size);\n"
    "}"
)
STUB_NEW = (
    "__QAIC_STUB_EXPORT AEEResult __QAIC_STUB(ggml_htp_execute_batch)"
    "(remote_handle64 _handle, uint32 batch_offset_lo, uint32 batch_offset_hi,"
    " uint32 batch_size) __QAIC_STUB_ATTRIBUTE {\n"
    "   uint32_t _mid = 4;\n"
    "   /* [op15-ci] gen-addr64: 3 in-params, same shape as register_rpcmem */\n"
    "   return _stub_method_1(_handle, _mid, (uint32_t*)&batch_offset_lo,"
    " (uint32_t*)&batch_offset_hi, (uint32_t*)&batch_size);\n"
    "}"
)

# --- skel.c: dispatch to the 3-in-param unpacker ----------------------------
SKEL_OLD = "      return _skel_method(__QAIC_IMPL(ggml_htp_execute_batch), _h, _sc, _pra);"
SKEL_NEW = (
    "      /* [op15-ci] gen-addr64: 3 in-params, same shape as register_rpcmem */\n"
    "      return _skel_method_1(__QAIC_IMPL(ggml_htp_execute_batch), _h, _sc, _pra);"
)

EDITS = [
    ("G1 header declaration", GH, H_DECL_OLD, H_DECL_NEW),
    ("G2 stub methods[] entry", GS, METHODS_OLD, METHODS_NEW),
    ("G3 stub export", GS, STUB_OLD, STUB_NEW),
    ("G4 skel methods[] entry", GK, METHODS_OLD, METHODS_NEW),
    ("G5 skel dispatch", GK, SKEL_OLD, SKEL_NEW),
]


def read(p):
    return p.read_text(encoding="utf-8")


def write(p, s):
    p.write_text(s, encoding="utf-8")


def verify(srcs):
    """Return a list of problems; empty means the tree is addr64-clean."""
    bad = []
    h, s, k = srcs[GH], srcs[GS], srcs[GK]

    if "uint32 batch_offset_hi, uint32 batch_size" not in h:
        bad.append("ggml_htp.h 声明未带 batch_offset_hi")
    if "(remote_handle64 _h, uint32 batch_offset, uint32 batch_size)" in h:
        bad.append("ggml_htp.h 仍是 2 参数声明")

    if "_stub_method_2(_handle, _mid, (uint32_t*)&batch_offset" in s:
        bad.append("stub.c 仍用 _stub_method_2（2 个 in-param）")
    if "_stub_method_1(_handle, _mid, (uint32_t*)&batch_offset_lo" not in s:
        bad.append("stub.c 未改用 _stub_method_1 传 lo/hi")
    if "0x8,0x0,2,2,(&(parameterArrays[0])),0x4,0x0}};" in s:
        bad.append("stub.c methods[] 仍是 2 参数条目")

    if "_skel_method(__QAIC_IMPL(ggml_htp_execute_batch)" in k:
        bad.append("skel.c 仍用 _skel_method（2 个 in-param）")
    if "_skel_method_1(__QAIC_IMPL(ggml_htp_execute_batch)" not in k:
        bad.append("skel.c 未改用 _skel_method_1")
    if "0x8,0x0,2,2,(&(parameterArrays[0])),0x4,0x0}};" in k:
        bad.append("skel.c methods[] 仍是 2 参数条目")

    # The stub and skel must agree on the primIn size, otherwise AP packs 12
    # bytes and DSP unpacks 8 -- a silent truncation, not a build error.
    # The array is emitted on a single line, so anchor to that line only: a
    # greedy `.*` would run past the closing `};` into differing trailing text
    # and report a false mismatch.
    ms = re.search(r"^static const Method methods\[5\] = \{(.*)\};$", s, re.M)
    mk = re.search(r"^static const Method methods\[5\] = \{(.*)\};$", k, re.M)
    if not ms or not mk:
        bad.append("methods[5] 未找到")
    elif ms.group(1) != mk.group(1):
        bad.append("stub.c 与 skel.c 的 methods[5] 不一致（primIn 大小会错位）")

    return bad


def main():
    check_only = "--check" in sys.argv

    for p in (GH, GS, GK):
        if not p.exists():
            print("FAIL: 缺少文件 %s" % p)
            print("  注意：不要 rm -rf htp/gen，build_idl 不会往源码树里重新生成")
            return 1

    srcs = {p: read(p) for p in (GH, GS, GK)}

    # ---- idempotency: fully applied? ----
    # `verify` asserts the *applied* shape, so it is only meaningful once the
    # markers are present. On a pristine tree it would report every edit as a
    # problem and block the patch from ever running.
    if all(MARK in srcs[p] for p in (GH, GS, GK)):
        bad = verify(srcs)
        if bad:
            print("FAIL: 补丁标记齐全但内容不完整（改动被还原）")
            for s in bad:
                print("  - " + s)
            return 1
        print("SKIP: gen 补丁已应用且校验通过")
        return 0

    # ---- anchor validation ----
    problems = []
    for label, p, old, _new in EDITS:
        n = srcs[p].count(old)
        if n != 1:
            problems.append("%s: 锚点出现 %d 次（应为 1）" % (label, n))

    if problems:
        print("FAIL: 锚点校验未通过")
        for s in problems:
            print("  - " + s)
        return 1

    if check_only:
        print("CHECK OK: %d 处锚点全部唯一" % len(EDITS))
        return 0

    # ---- apply ----
    for label, p, old, new in EDITS:
        srcs[p] = srcs[p].replace(old, new, 1)
        print("applied: %s" % label)

    for p, s in srcs.items():
        write(p, s)

    bad = verify({p: read(p) for p in (GH, GS, GK)})
    if bad:
        print("FAIL: 应用后校验未通过")
        for s in bad:
            print("  - " + s)
        return 1

    print("OK: %d 处 gen 改动已应用并通过校验" % len(EDITS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
