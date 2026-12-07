#!/usr/bin/env python3
"""
op15 (gat45/ggml-hexagon-op15) Termux 适配补丁。

背景
----
op15 把 skel 库搜索路径与 cfg 目录都硬编码在 /data/local/tmp/：

  ggml-hexagon-fastrpc.cpp:414   .runtime_libpath = "/data/local/tmp/"   (结构体默认)
  ggml-hexagon-fastrpc.cpp:475   g_runtime_libpath_buf = "/data/local/tmp/"
  ggml-hexagon-fastrpc.cpp:932   user_cfg = "/data/local/tmp/" + cfgfilename

其中 runtime_libpath 会经 ggmlhexagon_set_runtime_path() (:1207) 变成
LD_LIBRARY_PATH / ADSP_LIBRARY_PATH，是 FastRPC 定位 libggml-htp-v81.so 的
唯一途径。Termux 下 /data/local/tmp 不可写也不存在，于是：

  skel 库找不到 -> remote_handle_open 失败 -> "failed to open domain 3(HTP)"

注意 op15 **没有** GGML_HEXAGON_LIBPATH 这个变量（jz19/jz20 的注释写错了），
它的机制是 runtime_libpath；而唯一入口 ggml_hexagon_set_runtime_libpath() (:1067)
在全库没有任何调用点，是个死 API。cfg 文件又恰好读不到，形成死锁。

本补丁
------
引入 GGML_HEXAGON_CFG_DIR：未设置时行为与原版完全一致（回退 /data/local/tmp/）。

  [1/3] :414 结构体默认值 -> 静态初始化无法读 getenv，改为 nullptr，
        并在首次 load_cfg 时用环境变量/默认值填充（见 [2/3] 的懒初始化）。
  [2/3] :475 g_runtime_libpath_buf 初值改为 nullptr，新增懒初始化函数，
        保证 g_hexagon_appcfg.runtime_libpath 在任何消费点之前就绪。
  [3/3] :932 user_cfg 前缀改为复用同一个已解析的目录。

另修 entry.c 的 g_dsp_ctx 泄漏：open 在完成前就把 ctx 发布到全局
(:1448 / :1527 / :1534)，失败路径没有任何清理，导致后续每次 open 都撞
entry.c:1273 的 double-open 守卫返回 AEE_EITEMBUSY (0x80000406)，
真实失败点被彻底掩盖。改为失败路径统一清空。
"""
import pathlib

FASTRPC = pathlib.Path('ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp')
ENTRY = pathlib.Path('ggml/src/ggml-hexagon/htp/entry.c')


def patch_fastrpc():
    p = FASTRPC
    s = p.read_text()
    n = 0

    # --- [1/3] 结构体默认 runtime_libpath -> nullptr（稍后懒初始化）---
    old1 = '        .runtime_libpath        = "/data/local/tmp/",'
    new1 = '        .runtime_libpath        = nullptr, // [op15-ci] filled by hexagon_resolve_runtime_libpath()'
    assert old1 in s, 'fastrpc: :414 runtime_libpath anchor not found'
    s = s.replace(old1, new1, 1)
    n += 1

    # --- [2/3] g_runtime_libpath_buf 初值 -> nullptr + 懒初始化函数 ---
    old2 = '''static char g_runtime_libpath_buf[512] =
#if defined(__ANDROID__)
    "/data/local/tmp/"
#elif defined(__linux__)
    "/tmp/"
#elif defined(_WIN32)
    "C:\\\\temp\\\\"
#endif
;
'''
    new2 = '''static char g_runtime_libpath_buf[512] = { 0 }; // [op15-ci] resolved lazily below

// [op15-ci] Resolve the skel/cfg directory once, before any consumer reads it.
// GGML_HEXAGON_CFG_DIR lets Termux users point at a writable dir; unset keeps
// the original hardcoded behaviour.
static const char * hexagon_resolve_runtime_libpath() {
    if (g_runtime_libpath_buf[0] == '\\0') {
        const char * env = getenv("GGML_HEXAGON_CFG_DIR");
        if (env && *env) {
            snprintf(g_runtime_libpath_buf, sizeof(g_runtime_libpath_buf), "%s", env);
        } else {
#if defined(__ANDROID__)
            snprintf(g_runtime_libpath_buf, sizeof(g_runtime_libpath_buf), "/data/local/tmp/");
#elif defined(__linux__)
            snprintf(g_runtime_libpath_buf, sizeof(g_runtime_libpath_buf), "/tmp/");
#elif defined(_WIN32)
            snprintf(g_runtime_libpath_buf, sizeof(g_runtime_libpath_buf), "C:\\\\temp\\\\");
#endif
        }
        // Normalise: ggmlhexagon_set_runtime_path() concatenates path + ":/vendor/..."
        // and load_cfg does path + cfgfilename, so a trailing separator is required.
        size_t len = strlen(g_runtime_libpath_buf);
        if (len > 0 && g_runtime_libpath_buf[len - 1] != '/'
#if defined(_WIN32)
            && g_runtime_libpath_buf[len - 1] != '\\\\'
#endif
        ) {
            if (len + 1 < sizeof(g_runtime_libpath_buf)) {
                g_runtime_libpath_buf[len]     = '/';
                g_runtime_libpath_buf[len + 1] = '\\0';
            }
        }
        g_hexagon_appcfg.runtime_libpath = g_runtime_libpath_buf;
        GGMLHEXAGON_LOG_ALWAYS("[op15-ci] runtime_libpath resolved to %s (GGML_HEXAGON_CFG_DIR=%s)",
                               g_runtime_libpath_buf, env ? env : "(unset)");
    }
    return g_runtime_libpath_buf;
}
'''
    assert old2 in s, 'fastrpc: :475 g_runtime_libpath_buf anchor not found'
    s = s.replace(old2, new2, 1)
    n += 1

    # --- load_cfg 入口处先解析目录，确保 :926/:932/:1032 拿到的都是有效值 ---
    old3 = '''    ggmlhexagon_get_timestring(time_string);
    GGMLHEXAGON_LOG_DEBUG("program running start time:%s", time_string);
    std::string cfg_filename = std::string(g_hexagon_appcfg.runtime_libpath) + std::string(g_hexagon_appcfg.cfgfilename);'''
    new3 = '''    ggmlhexagon_get_timestring(time_string);
    GGMLHEXAGON_LOG_DEBUG("program running start time:%s", time_string);
    // [op15-ci] must run before any runtime_libpath consumer below
    hexagon_resolve_runtime_libpath();
    std::string cfg_filename = std::string(g_hexagon_appcfg.runtime_libpath) + std::string(g_hexagon_appcfg.cfgfilename);'''
    assert old3 in s, 'fastrpc: :926 cfg_filename anchor not found'
    s = s.replace(old3, new3, 1)
    n += 1

    # --- [3/3] :932 user_cfg 前缀复用已解析目录 ---
    old4 = '''        std::string user_cfg = "/data/local/tmp/" + std::string(g_hexagon_appcfg.cfgfilename);'''
    new4 = '''        // [op15-ci] reuse the resolved dir instead of hardcoded /data/local/tmp/
        std::string user_cfg = std::string(g_hexagon_appcfg.runtime_libpath) + std::string(g_hexagon_appcfg.cfgfilename);'''
    assert old4 in s, 'fastrpc: :932 user_cfg anchor not found'
    s = s.replace(old4, new4, 1)
    n += 1

    # --- init_ext 的 fallback 也要先解析（:6952-6953 直接读 runtime_libpath）---
    old5 = '''    if (nullptr == runtime_libpath) {
        runtime_libpath = g_hexagon_appcfg.runtime_libpath;
    }'''
    new5 = '''    if (nullptr == runtime_libpath) {
        runtime_libpath = hexagon_resolve_runtime_libpath(); // [op15-ci]
    }'''
    assert old5 in s, 'fastrpc: :6952 init_ext fallback anchor not found'
    s = s.replace(old5, new5, 1)
    n += 1

    p.write_text(s)
    print('[1/2] ggml-hexagon-fastrpc.cpp: %d 处改动 (GGML_HEXAGON_CFG_DIR)' % n)


def patch_entry():
    p = ENTRY
    s = p.read_text()
    n = 0

    # open 成功返回前发布 ctx 的两处（:1527 / :1534）保持不变；
    # 只需让所有 open 失败出口清空 g_dsp_ctx，避免污染后续 open。
    #
    # 做法：在 ggml_htp_open 的每个失败 return 之前插入清理。
    # 这些 return 都在 g_dsp_ctx 可能已被赋值之后（:1448 是最早的一处），
    # 因此统一处理是安全的。
    import re

    # 定位 ggml_htp_open 函数体
    start = s.index('int ggml_htp_open(const char * uri, remote_handle64 * handle) {')
    end = s.index('\nint ggml_htp_close(', start)
    body = s[start:end]

    # 在函数体内，把 "return AEE_EFAILED;" / "return AEE_ENOMEMORY;" 等失败返回
    # 前面插入 g_dsp_ctx 清理（排除 double-open 守卫那一处 return AEE_EITEMBUSY）
    def inject(m):
        indent = m.group(1)
        code = m.group(2)
        return ('%s/* [op15-ci] clear global so a failed open cannot poison the next one */\n'
                '%sg_dsp_ctx = NULL;\n'
                '%s%s' % (indent, indent, indent, code))

    new_body, cnt = re.subn(
        r'(?m)^([ \t]+)(return AEE_E(?:FAILED|ENOMEMORY|EBADPARM|ENOSUCH);)',
        inject, body)

    if cnt == 0:
        print('[2/2] entry.c: 未找到失败返回点，跳过')
        return

    s = s[:start] + new_body + s[end:]
    p.write_text(s)
    print('[2/2] entry.c: %d 处 open 失败路径已清空 g_dsp_ctx' % cnt)


if __name__ == '__main__':
    patch_fastrpc()
    patch_entry()
    print('op15 Termux 适配补丁完成')
