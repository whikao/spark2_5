#!/usr/bin/env python3
# Rebased remainder of ggml-org/llama.cpp PR #31798 (trim_to_input for Qwen2-Audio / Qwen2.5-Omni).
# The rounding hunks of that PR (whisper-enc n_pos, clip token count) are already in current master.
import pathlib, sys

def edit(path, old, new):
    p = pathlib.Path(path)
    s = p.read_text()
    if old not in s:
        print(f"ERROR anchor not found in {path}:\n{old[:160]!r}", file=sys.stderr)
        sys.exit(1)
    p.write_text(s.replace(old, new, 1))
    print(f"patched {path}")

# 1) header: carry trim_to_input
edit('tools/mtmd/mtmd-audio.h',
"""struct mtmd_audio_preprocessor_whisper : mtmd_audio_preprocessor {
    mtmd_audio_preprocessor_whisper(const mtmd_model * model) : mtmd_audio_preprocessor(model) {}
    mtmd_audio_preprocessor_whisper(const mtmd_hparams & hparams, ggml_backend_sched_t sched) : mtmd_audio_preprocessor(hparams, sched) {}""",
"""struct mtmd_audio_preprocessor_whisper : mtmd_audio_preprocessor {
    // trim_to_input: emit only the frames that cover the input, not whole 30s padded chunks (Qwen2-Audio / Qwen2.5-Omni mask the padding)
    mtmd_audio_preprocessor_whisper(const mtmd_model * model, bool trim_to_input = false) : mtmd_audio_preprocessor(model), trim_to_input(trim_to_input) {}
    mtmd_audio_preprocessor_whisper(const mtmd_hparams & hparams, ggml_backend_sched_t sched, bool trim_to_input = false) : mtmd_audio_preprocessor(hparams, sched), trim_to_input(trim_to_input) {}""")
edit('tools/mtmd/mtmd-audio.h',
"""  private:
    mtmd_audio_cache cache;
};""",
"""  private:
    mtmd_audio_cache cache;
    bool trim_to_input = false;
};""")

# 2) cpp: frames_total / n_len
edit('tools/mtmd/mtmd-audio.cpp',
"""    const size_t frames_per_chunk = 3000;
    GGML_ASSERT((size_t) out_full.n_len > frames_per_chunk);
    // round up, so a partial audio frame is not dropped with the padding
    const size_t n_audio_frames = (n_samples - 1) / (size_t) mel_config.hop_length + 1;
    for (size_t off = 0; off < n_audio_frames; off += frames_per_chunk) {
        int64_t n_len = std::min((int64_t)frames_per_chunk, out_full.n_len - (int64_t)off);
        if (n_len < (int64_t)frames_per_chunk) {
            break;  // last incomplete chunk will always be a padded chunk, safe to ignore
        }
""",
"""    const size_t frames_per_chunk = 3000;
    GGML_ASSERT((size_t) out_full.n_len > frames_per_chunk);
    // round up, so a partial audio frame is not dropped with the padding
    const size_t n_audio_frames = (n_samples - 1) / (size_t) mel_config.hop_length + 1;
    // trim_to_input: transformers drops the frames outside feature_attention_mask
    const size_t frames_total = trim_to_input
        ? n_audio_frames
        : (n_audio_frames / frames_per_chunk) * frames_per_chunk;
    GGML_ASSERT(frames_total <= (size_t) out_full.n_len);
    for (size_t off = 0; off < frames_total; off += frames_per_chunk) {
        int64_t n_len = std::min<int64_t>((int64_t)frames_per_chunk, (int64_t) frames_total - (int64_t) off);
        if (n_len < 3) {
            // conv stride 2 + avg pool 2 give no token from 1 or 2 frames, transformers gives none either
            if (off > 0) {
                break;
            }
            n_len = 4; // keep one token so very short audio is not empty
        }
""")
edit('tools/mtmd/mtmd-audio.cpp',
"""            auto src = out_full.data.begin() + (size_t)i * out_full.n_len + off;
            out_chunk.data.insert(out_chunk.data.end(), src, src + frames_per_chunk);""",
"""            auto src = out_full.data.begin() + (size_t)i * out_full.n_len + off;
            out_chunk.data.insert(out_chunk.data.end(), src, src + n_len);""")

# 3) mtmd.cpp: enable trim for Qwen2-Audio / Qwen2.5-Omni
edit('tools/mtmd/mtmd.cpp',
"""                    aud_beg = "<|audio_bos|>";
                    aud_end = "<|audio_eos|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_whisper>(models.a.get());
                } break;
            case PROJECTOR_TYPE_HIGGS_AUDIO:""",
"""                    aud_beg = "<|audio_bos|>";
                    aud_end = "<|audio_eos|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_whisper>(models.a.get(), /* trim_to_input */ true);
                } break;
            case PROJECTOR_TYPE_HIGGS_AUDIO:""")
print("PR31798 remainder applied")
