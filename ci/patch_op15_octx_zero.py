"""op15 octx 初始化补丁 —— 修复 ngl>=12 输出胡言乱语。

背景
----
jz21 (gat45/ggml-hexagon-op15) 在 SM8850/HTP v81 上：
  ngl=3 / 10  -> 输出正确
  ngl=12/14/16/20/40/99 -> 输出胡言乱语（"thereof. How may I be" / "-1" 等）
而 jz18 (kantv-linux/ggml-hexagon self-build-jz) 同样配置全对。
=> 这是 op15 引入的回归，不是 v81 硬件或 mempool 路径的既有限制。

根因
----
op15 的 build_htp_octx() (entry.c:941) 只手工清零了 5 个 spad 的 .src 字段和
flags，注释写 "Avoid full-struct memset which is wasted on fields we
immediately overwrite"。但 struct htp_ops_context (htp-ctx.h:45) 里这些字段
**从未被赋值**，因此保留栈上垃圾：

    dma_queue ** src_dma[HTP_OP_MAX_INPUTS];    // 未清、未赋值
    dma_queue ** dst_dma[HTP_OP_MAX_OUTPUTS];   // 未清、未赋值
    struct htp_spad { data; stride; size; size_per_thread; } x5  // 只清了 .src

octx 是 op 循环内的栈变量（entry.c:2154），同一块内存每轮复用。ngl 越大，
HTP 上的 op 越多，未初始化字段的垃圾值跨 op 累积到某个阈值后数值崩坏 —— 与
观测到的 "ngl<=10 正确、>=12 全错" 的陡峭分界一致。

对照：jz18 的 htp-ctx.h:113 有
    memset(octx, 0, offsetof(struct htp_ops_context, dma_cache_dm));
即用 offsetof 精确清零所有前置字段。op15 没有这个函数（全库无
htp_ops_context_reset），也没有 dma_cache_dm 之后的字段，因此可以更简单地
全量 memset。

本补丁
------
在 build_htp_octx() 开头加一行 memset(octx, 0, sizeof(struct htp_ops_context))。
后续代码会覆盖 ctx / op / op_params / kernel_params / src[] / dsts[] /
n_threads / flags，清零不改变任何正常值，只是把未赋值字段从栈垃圾变成确定的 0。

同时保留原有的 spad .src = NULL 赋值（冗余但无害，且不依赖字段顺序）。
"""
import pathlib

ENTRY = pathlib.Path('ggml/src/ggml-hexagon/htp/entry.c')


def patch_entry():
    p = ENTRY
    s = p.read_text()
    n = 0

    old = '''    // Zero only spad pointers and flags; execute_op reads these
    // unconditionally on some paths. Avoid full-struct memset which
    // is wasted on fields we immediately overwrite.
    octx->flags = 0;'''
    new = '''    // [op15-ci] Full-struct zeroing. The previous "only spad .src + flags"
    // version left src_dma[]/dst_dma[] and every spad .data/.stride/.size/
    // .size_per_thread holding stack garbage: octx is a loop-local stack
    // variable (entry.c:2154) reused every op, so the garbage accumulates
    // with the op count and corrupts results once enough layers are
    // offloaded (ngl>=12 on v81 -> garbage output). jz18 zeroes the same
    // region via memset(octx, 0, offsetof(..., dma_cache_dm)); op15 has no
    // fields past the ones we overwrite, so a plain full memset is enough
    // and changes no correctly-assigned value.
    memset(octx, 0, sizeof(struct htp_ops_context));
    octx->flags = 0;'''
    assert old in s, 'entry.c: build_htp_octx header anchor not found'
    s = s.replace(old, new, 1)
    n += 1

    p.write_text(s)
    print(f'[entry.c] {n} change(s) applied')
    return n


if __name__ == '__main__':
    patch_entry()
