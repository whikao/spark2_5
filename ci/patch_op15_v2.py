import sys, pathlib
d = sys.argv[1]
p = pathlib.Path('ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp')
s = p.read_text()
anchor = '    hexagon_error = ggml_htp_open(final_uri, &ctx->ggmlop_handle);'
assert anchor in s, 'open anchor not found'
block = (
'    {\n'
'        fastrpc_manage_dsp_lib_path _pd {};\n'
'        _pd.effec_domain_id = domain_id;\n'
'        _pd.type            = FASTRPC_SET_PATH;\n'
'        _pd.path            = const_cast<char *>("' + d + '");\n'
'        _pd.pathlen         = sizeof("' + d + '");\n'
'        int _e = remote_session_control(FASTRPC_MANAGE_DSP_LIBRARY_PATH, (void *) &_pd, sizeof(_pd));\n'
'        fprintf(stderr, "[ci] search-path ioctl -> 0x%x (path=%s)\\n", _e, "' + d + '");\n'
'    }\n'
)
s = s.replace(anchor, block + anchor, 1)
p.write_text(s)
print('patched at open site')
