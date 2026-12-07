import pathlib
p = pathlib.Path('ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp')
s = p.read_text()
old = '    std::filesystem::path cfg_dir("/data/local/tmp");'
new = ('    const char * _cfg_env = getenv("GGML_HEXAGON_CFG_DIR");\n'
       '    std::filesystem::path cfg_dir(_cfg_env && *_cfg_env ? _cfg_env : "/data/local/tmp");')
assert old in s, 'cfg_dir anchor not found'
s = s.replace(old, new, 1)
p.write_text(s)
print('cfg_dir patched -> env GGML_HEXAGON_CFG_DIR')
