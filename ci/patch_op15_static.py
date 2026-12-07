import pathlib
p = pathlib.Path('ggml/src/ggml-hexagon/htp/entry.c')
s = p.read_text()
old = '        struct htp_ops_context octx;'
assert old in s, 'anchor missing'
s = s.replace(old, '        static struct htp_ops_context octx;  /* moved off listener stack: 11.4KB on v81 */', 1)
p.write_text(s)
print('octx -> static (off stack)')
