import pathlib
p = pathlib.Path('ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp')
s = p.read_text()
old = ('        int rst_err = ggml_htp_execute_batch(ctx->ggmlop_handle, reset_payload, 0xFFFC);\n'
       '        if (AEE_SUCCESS != rst_err) {')
new = ('        int rst_err = ggml_htp_execute_batch(ctx->ggmlop_handle, reset_payload, 0xFFFC);\n'
       '        GGMLHEXAGON_LOG_VERBOSE("[BATCH] 0xFFFC reset err=0x%x (ignored)", rst_err);\n'
       '        if (false && AEE_SUCCESS != rst_err) {')
assert old in s, 'anchor missing'
p.write_text(s.replace(old, new, 1))
print('0xFFFC failure made non-fatal')
