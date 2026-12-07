#!/usr/bin/env python3
"""
patch_op15_mmid_repack_guard.py

op15 (gat45/ggml-hexagon-op15) 的 MUL_MAT_ID validator 缺少 "src0 必须已 repack"
检查，导致超内存池的 MoE 专家权重（落回 CPU buffer、原始 GGML 布局）被当作
tiled HMX 布局送进 kernel -> "Error: Compute error." / Prompt 0.0 t/s。

对比：普通 MUL_MAT 的 validator 早就有这条检查
    ggml-hexagon-fastrpc.cpp:3931
        // src0 (weights) must be repacked
        if (src0->buffer && !ggml_backend_buffer_is_hexagon_repack(src0->buffer)) {
            return false;
        }

本补丁在 hexagon_validate_mul_mat_id() 的量化 switch 内补上等价检查，
并新增独立计数器 n_mmid_reject_notrep（复用现有 reject() 通道，
perf dump 的 layout_rej 之外单独可见）。

失败模式（实测 2026-12-08，SM8850 / HTP v81 / LFM2.5-8B-A1B 5.87 GB Q5_K）：
  - GGML_HEXAGON_VALIDATE_MMID 未设 -> MMID 无 validator -> MoE 全 CPU，0.6 t/s，不崩
  - GGML_HEXAGON_VALIDATE_MMID=1   -> validator 放行未 repack 权重 -> Compute error，0.0 t/s
  - 本补丁后                        -> 超池权重被拒，安全落回 CPU，不崩

用法：
    python3 patch_op15_mmid_repack_guard.py [--check]

    --check  只校验补丁是否已应用，不修改文件（幂等）
"""

import re
import sys
from pathlib import Path

F = Path("ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp")

MARKER = "op15-ci] mmid repack guard"

# --- 补丁 1: 新增计数器字段 -------------------------------------------------
OLD_FIELD = """    uint64_t n_mmid_reject_layout      = 0;  // dedicated: contiguity/permutation/QK alignment
"""

NEW_FIELD = """    uint64_t n_mmid_reject_layout      = 0;  // dedicated: contiguity/permutation/QK alignment
    uint64_t n_mmid_reject_notrep      = 0;  // dedicated: src0 not in repack buffer (pool overflow)
"""

# --- 补丁 2: perf dump 打印新计数器 ----------------------------------------
OLD_DUMP = """                            (unsigned long long)ctx->n_mmid_reject_layout,
                            (unsigned long long)ctx->n_mmid_reject_vtcm,"""

NEW_DUMP = """                            (unsigned long long)ctx->n_mmid_reject_layout,
                            (unsigned long long)ctx->n_mmid_reject_notrep,
                            (unsigned long long)ctx->n_mmid_reject_vtcm,"""

OLD_DUMP_FMT = '"type_rej=%llu prec_rej=%llu quant_rej=%llu layout_rej=%llu vtcm_rej=%llu validate_pass=%llu "'

NEW_DUMP_FMT = '"type_rej=%llu prec_rej=%llu quant_rej=%llu layout_rej=%llu notrep_rej=%llu vtcm_rej=%llu validate_pass=%llu "'

# --- 补丁 3: validator 内补 repack 检查（核心修复）-------------------------
OLD_VALIDATOR = """            if (src0->ne[0] % ((src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q4_K) ? QK_K : 32)) {
                return reject("layout_align", &ctx->n_mmid_reject_layout);
            }
            break;
        default:
            return reject("quant", &ctx->n_mmid_reject_quant);
    }
"""

NEW_VALIDATOR = """            if (src0->ne[0] % ((src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q4_K) ? QK_K : 32)) {
                return reject("layout_align", &ctx->n_mmid_reject_layout);
            }
            // [op15-ci] mmid repack guard -- mirrors hexagon_validate_mul_mat():3931.
            // Expert weights that overflowed the ION mempool fall back to a CPU buffer
            // (alloc_buffer's "ion pool exhausted" branch) and keep their RAW ggml
            // layout, because set_tensor only repacks tensors living inside the pool.
            // Without this check they are handed to the HMX kernels as if they were
            // tiled -> "Error: Compute error." Reject them so the scheduler keeps the
            // op on CPU, which also avoids the Phase-5 per-token mirror of GBs of weights.
            if (src0->buffer && !ggml_backend_buffer_is_hexagon_repack(src0->buffer)) {
                return reject("not_repacked", &ctx->n_mmid_reject_notrep);
            }
            break;
        default:
            return reject("quant", &ctx->n_mmid_reject_quant);
    }
"""


def apply(text, old, new, label):
    if new in text:
        print(f"  [skip] {label}: 已应用")
        return text, False
    if old not in text:
        raise SystemExit(f"  [FAIL] {label}: 锚点未找到\n--- 期望 ---\n{old}")
    if text.count(old) != 1:
        raise SystemExit(f"  [FAIL] {label}: 锚点出现 {text.count(old)} 次，期望 1 次")
    print(f"  [ok]   {label}")
    return text.replace(old, new, 1), True


def main():
    check_only = "--check" in sys.argv

    if not F.exists():
        raise SystemExit(f"找不到 {F}（需在 llama.cpp 仓库根目录运行）")

    text = F.read_text()

    if MARKER in text:
        print("补丁已应用，无需重复执行。")
        return 0

    if check_only:
        print("补丁未应用。")
        return 1

    print(f"patching {F} ...")
    changed = False
    text, c = apply(text, OLD_FIELD, NEW_FIELD, "新增计数器 n_mmid_reject_notrep")
    changed |= c
    text, c = apply(text, OLD_DUMP_FMT, NEW_DUMP_FMT, "perf dump 格式串")
    changed |= c
    text, c = apply(text, OLD_DUMP, NEW_DUMP, "perf dump 参数")
    changed |= c
    text, c = apply(text, OLD_VALIDATOR, NEW_VALIDATOR, "MMID validator repack 检查")
    changed |= c

    if not changed:
        print("无改动。")
        return 0

    F.write_text(text)
    print(f"完成：{F} 已更新。")

    # 自检
    after = F.read_text()
    assert MARKER in after, "核心补丁未写入"
    assert "n_mmid_reject_notrep" in after, "计数器缺失"
    print("自检通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
