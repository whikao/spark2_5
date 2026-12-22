from pathlib import Path

p = Path("src/llama-moe-cache.cpp")
s = p.read_text()
if "has_group" in s and "MoE cache group" in s:
    print("already patched")
    raise SystemExit(0)

def rep(old, new):
    global s
    assert old in s, "anchor not found:\n" + old[:160]
    assert s.count(old) == 1, "anchor not unique:\n" + old[:160]
    s = s.replace(old, new, 1)

# device flag
rep(
"""        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
""",
"""        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
        bool own_banks = false; // at least one group has its own buffer
""")

# group storage
rep(
"""        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
""",
"""        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        ggml_context_ptr ctx;        // tensors of the banks of this group
        ggml_backend_buffer_ptr buf; // storage of the banks of this group
        size_t n_scalar = 0; // per-tensor scales of all layers
""")

# remove per-device tensor count
rep(
"""        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
""",
"""        size_t n_tensors_host = 0;
""")

# create one context per group
rep(
"""            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
""",
"""            g.ctx = init_ctx((g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar);
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
""")

rep(
"""        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
""",
"""        ctx_host  = init_ctx(n_tensors_host);
""")

# tensors use the context of their own group
rep(
"""            ggml_context * ctx = devices[g.id].ctx.get();
""",
"""            ggml_context * ctx = g.ctx.get();
""")

# one buffer per group
rep(
"""        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            if (this->lend) {
                // bound where the compute buffer is reserved (bind), parked until then so the graphs can be reserved
                d.parking.reset(ggml_backend_buft_alloc_buffer(d.buft, ggml_backend_buft_get_alignment(d.buft)));
                if (!d.parking) {
                    throw std::runtime_error("failed to allocate the MoE cache parking buffer");
                }
                d.buf_size = bank_bytes((int32_t) (&d - devices.data()));
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
""",
"""        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            bool has_group = false;
            for (const group & g : groups) {
                if (g.id == (int32_t) id && g.n_slots > 0) {
                    has_group = true;
                    break;
                }
            }
            if (!has_group) {
                continue;
            }
            if (this->lend) {
                // bound where the compute buffer is reserved (bind), parked until then so the graphs can be reserved
                d.parking.reset(ggml_backend_buft_alloc_buffer(d.buft, ggml_backend_buft_get_alignment(d.buft)));
                if (!d.parking) {
                    throw std::runtime_error("failed to allocate the MoE cache parking buffer");
                }
                d.buf_size = bank_bytes((int32_t) id);
                continue;
            }
            for (group & g : groups) {
                if (g.id != (int32_t) id || g.n_slots <= 0) {
                    continue;
                }
                // On Hexagon the addressing of MUL_MAT_ID breaks for an expert tensor in a device buffer that
                // extends past 512 MiB.  Each layout group of the cache gets its own buffer, so no buffer needs
                // to hold more than one group (the split patch keeps every group's budget under 504 MiB).
                g.buf = llama_memory_bufs::alloc_buf(g.ctx.get(), d.buft, no_alloc, "MoE cache");
                d.own_banks = true;
                if (!no_alloc) {
                    ggml_backend_buffer_clear(g.buf.get(), 0);
                    const size_t size = ggml_backend_buffer_get_size(g.buf.get());
                    d.buf_size += size;
                    LLAMA_LOG_INFO("%s: MoE cache group %zu: %zu layers, %d slots, buffer %.2f MiB\\n", __func__,
                        (size_t) (&g - groups.data()), g.layers.size(), g.n_slots, size/1024.0/1024.0);
                }
            }
        }
""")

# direct detection uses the buffer of each group
rep(
"""            for (device & d : devices) {
                d.direct = d.buf != nullptr && host_base(d.buf.get()) != nullptr;
            }
""",
"""            for (device & d : devices) {
                d.direct = false;
            }
            for (const group & g : groups) {
                if (g.buf && host_base(g.buf.get()) != nullptr) {
                    devices[g.id].direct = true;
                }
            }
""")

# usage
rep(
"""        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
            if (d.parking) {
                ggml_backend_buffer_set_usage(d.parking.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
""",
"""        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (const group & g : groups) {
            if (g.buf) {
                ggml_backend_buffer_set_usage(g.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        for (device & d : devices) {
            if (d.parking) {
                ggml_backend_buffer_set_usage(d.parking.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
""")

# set_fill / fills_staged
rep(
"""        if (d.buf != nullptr || d.lent) {
            any = true;
        }
""",
"""        if (d.own_banks || d.lent) {
            any = true;
        }
""")
rep(
"""        if ((d.buf != nullptr || d.lent) && !d.direct) {
""",
"""        if ((d.own_banks || d.lent) && !d.direct) {
""")

# memory breakdown
rep(
"""    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
""",
"""    for (const auto & d : pimpl->devices) {
        if (d.own_banks || d.buf_size > 0) {
            res[d.buft] += d.buf_size;
        }
    }
""")

p.write_text(s)
print("group buffer patch OK")
