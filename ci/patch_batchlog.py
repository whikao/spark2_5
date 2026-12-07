import pathlib
p = pathlib.Path('ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp')
s = p.read_text()
old = '    const uint32_t total_desc_size  = tensors_offset + tens_region;'
new = old + '\n    GGMLHEXAGON_LOG_VERBOSE("[BATCH] n_ops=%u n_tensors=%u desc_size=%u bytes", n_ops, n_tensors, total_desc_size);'
assert old in s, 'anchor missing'
p.write_text(s.replace(old, new, 1))
print('batch desc log added')
