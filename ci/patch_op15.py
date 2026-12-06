import sys, pathlib
d = sys.argv[1]
p = pathlib.Path('ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp')
s = p.read_text()
anchor = '    snprintf(htp_uri, sizeof(htp_uri),'
assert anchor in s, 'anchor not found'
block = (
'    // [ci-patch] set DSP-side library search path (required on some ROMs)\n'
'    {\n'
'        fastrpc_manage_dsp_lib_path _pd {};\n'
'        _pd.effec_domain_id = domain_id;\n'
'        _pd.type            = FASTRPC_SET_PATH;\n'
'        _pd.path            = const_cast<char *>("' + d + '");\n'
'        _pd.pathlen         = sizeof("' + d + '");\n'
'        int _e = remote_session_control(FASTRPC_MANAGE_DSP_LIBRARY_PATH, (void *) &_pd, sizeof(_pd));\n'
'        GGMLHEXAGON_LOG_ALWAYS("[ci-patch] set DSP lib path ' + d + ' -> 0x%x", _e);\n'
'    }\n'
)
s = s.replace(anchor, block + anchor, 1)
p.write_text(s)
print('patched: DSP search path ioctl inserted')
