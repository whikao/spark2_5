#!/usr/bin/env python3
"""Repack granite-speech GGUF: convert selected LLM tensors from Q4_K to F16.

Targets (the same recipe official granite-speech-5.0-2b q4_k uses, which runs
on the fast HTP F16 matmul path instead of the HVX q4_K path):
  - blk.<N>.attn_v.weight
  - blk.<N>.ffn_down.weight
  - output.weight
  - token_embd.weight

Everything else is copied byte-for-byte (metadata, other tensors, tokenizer).

Usage: repack-granite-f16llm.py input.gguf output.gguf
"""
import re
import struct
import sys

import numpy as np

PATTERNS = [
    re.compile(r"^blk\.\d+\.attn_v\.weight$"),
    re.compile(r"^blk\.\d+\.ffn_down\.weight$"),
    re.compile(r"^output\.weight$"),
    re.compile(r"^token_embd\.weight$"),
]

QK_K = 256
Q4_K_BLOCK_BYTES = 144  # 2+2+12+128
F16 = 1
Q4_K = 12
TYPE_SIZE = {0: 4.0, 1: 2.0, 2: 18 / 32, 3: 20 / 32, 6: 22 / 32, 7: 24 / 32,
             8: 34 / 32, 9: 36 / 32, 10: 84 / 256, 11: 110 / 256, 12: 144 / 256,
             13: 176 / 256, 14: 210 / 256, 15: 292 / 256, 30: 2.0}
TYPE_BLOCK = {2: 32, 3: 32, 6: 32, 7: 32, 8: 32, 9: 32, 10: 256, 11: 256,
              12: 256, 13: 256, 14: 256, 15: 256}


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"short read {len(b)}/{n}")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")

    def skip_value(self, t):
        if t == 8:
            return self.read(self.u64())
        if t in (0, 1, 7):
            return self.read(1)
        if t in (2, 3):
            return self.read(2)
        if t in (4, 5, 6):
            return self.read(4)
        if t in (10, 11, 12):
            return self.read(8)
        if t == 9:
            at = self.u32()
            n = self.u64()
            out = bytearray()
            for _ in range(n):
                out += self.skip_value(at)
            return bytes(out)
        raise ValueError(f"unknown gguf value type {t}")


def type_nbytes(dims, ttype):
    n = 1
    for d in dims:
        n *= d
    if ttype in TYPE_BLOCK:
        b = TYPE_BLOCK[ttype]
        assert n % b == 0, (dims, ttype)
        if ttype == Q4_K:
            return (n // b) * Q4_K_BLOCK_BYTES
        return int(n * TYPE_SIZE[ttype])
    return int(n * TYPE_SIZE[ttype])


def dequant_q4_k(raw):
    nblocks = len(raw) // Q4_K_BLOCK_BYTES
    assert nblocks * Q4_K_BLOCK_BYTES == len(raw)
    dt = np.dtype([("d", "<f2"), ("dmin", "<f2"), ("scales", "u1", 12), ("qs", "u1", (4, 32))])
    blocks = np.frombuffer(raw, dtype=dt)
    d = blocks["d"].astype(np.float32)
    dmin = blocks["dmin"].astype(np.float32)
    scales = blocks["scales"]
    out = np.empty((nblocks, 256), dtype=np.float32)

    def scale_min(j):
        if j < 4:
            sc = scales[:, j] & 63
            m = scales[:, j + 4] & 63
        else:
            sc = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
            m = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
        return sc.astype(np.float32), m.astype(np.float32)

    for g in range(4):
        sc1, m1 = scale_min(2 * g)
        sc2, m2 = scale_min(2 * g + 1)
        q = blocks["qs"][:, g, :]
        base = g * 64
        out[:, base:base + 32] = (d * sc1)[:, None] * (q & 0x0F).astype(np.float32) - (dmin * m1)[:, None]
        out[:, base + 32:base + 64] = (d * sc2)[:, None] * (q >> 4).astype(np.float32) - (dmin * m2)[:, None]
    return out.astype("<f2").reshape(-1)


def align_up(x, a):
    return (x + a - 1) // a * a


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    inp, outp = sys.argv[1], sys.argv[2]

    with open(inp, "rb") as fin:
        assert fin.read(4) == b"GGUF"
        version = struct.unpack("<I", fin.read(4))[0]
        assert version == 3, version
        ntensors, nkv = struct.unpack("<QQ", fin.read(16))
        kv_start = fin.tell()
        r = Reader(fin)
        alignment = 32
        for _ in range(nkv):
            k = r.string()
            t = r.u32()
            v = r.skip_value(t)
            if k == "general.alignment" and t == 4:
                alignment = struct.unpack("<I", v)[0]
        kv_end = fin.tell()
        fin.seek(kv_start)
        kv_bytes = fin.read(kv_end - kv_start)

        tensors = []
        for _ in range(ntensors):
            name = r.string()
            nd = r.u32()
            dims = struct.unpack("<" + "Q" * nd, r.read(8 * nd))
            ttype = r.u32()
            old_off = r.u64()
            tensors.append({"name": name, "dims": dims, "type": ttype, "old_off": old_off})
        info_end = fin.tell()
        data_start = align_up(info_end, alignment)

        # assign new layout
        new_data_off = 0
        for t in tensors:
            t["convert"] = (t["type"] == Q4_K) and any(p.match(t["name"]) for p in PATTERNS)
            out_type = F16 if t["convert"] else t["type"]
            out_bytes = type_nbytes(t["dims"], out_type)
            t["out_type"] = out_type
            t["out_off"] = new_data_off
            t["out_bytes"] = out_bytes
            t["old_off_abs"] = data_start + t["old_off"]
            t["old_bytes"] = type_nbytes(t["dims"], t["type"])
            new_data_off = align_up(new_data_off + out_bytes, alignment)

    converted = [t for t in tensors if t["convert"]]
    print(f"tensors={ntensors} convert={len(converted)} alignment={alignment}")
    print(f"output size ≈ {(align_up(0, 1) + new_data_off) / 1e9:.2f} GB (+ header)")

    with open(inp, "rb") as fin, open(outp, "wb") as fout:
        # header
        fout.write(b"GGUF")
        fout.write(struct.pack("<I", version))
        fout.write(struct.pack("<QQ", ntensors, nkv))
        fout.write(kv_bytes)
        for t in tensors:
            nb = t["name"].encode("utf-8")
            fout.write(struct.pack("<Q", len(nb)))
            fout.write(nb)
            fout.write(struct.pack("<I", len(t["dims"])))
            fout.write(struct.pack("<" + "Q" * len(t["dims"]), *t["dims"]))
            fout.write(struct.pack("<I", t["out_type"]))
            fout.write(struct.pack("<Q", t["out_off"]))
        pos = fout.tell()
        pad = align_up(pos, alignment) - pos
        fout.write(b"\x00" * pad)

        # data
        cur = 0
        for t in tensors:
            assert t["out_off"] == cur, (t["name"], t["out_off"], cur)
            fin.seek(t["old_off_abs"])
            nbytes = t["out_bytes"]
            if t["convert"]:
                raw = fin.read(t["old_bytes"])
                arr = dequant_q4_k(raw)
                assert arr.nbytes == nbytes, (arr.nbytes, nbytes)
                fout.write(arr.tobytes())
            else:
                remaining = nbytes
                while remaining > 0:
                    chunk = fin.read(min(remaining, 16 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(t["name"])
                    fout.write(chunk)
                    remaining -= len(chunk)
            cur = align_up(cur + nbytes, alignment)
            if cur > t["out_off"] + nbytes:
                fout.write(b"\x00" * (cur - (t["out_off"] + nbytes)))
    print("done", outp)


if __name__ == "__main__":
    main()
