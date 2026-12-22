from pathlib import Path

p = Path("src/llama-moe-cache.cpp")
s = p.read_text()
if "max_group_budget" in s:
    print("already patched")
    raise SystemExit(0)
anchor = "        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts\n"
assert anchor in s, "anchor not found"
patch = """        // On Hexagon a single cache bank buffer above 512 MiB corrupts the expert matmul (MUL_MAT_ID): split a group
        // whose share of the budget is above 504 MiB into several groups of the same layout, each with its own banks
        // under the limit and its own slots; each gets its share of the budget by host_bytes like the layers.
        {
            const size_t max_group_budget = (size_t) 504 * 1024 * 1024;
            std::vector<group> split_groups;
            split_groups.reserve(groups.size());
            for (group & g : groups) {
                const device & d = devices[g.id];
                const double budget_g = size * d.split / split_sum * ((double) g.host_bytes / (double) d.host_bytes);
                const size_t n_layers = g.layers.size();
                size_t n_parts = (budget_g > (double) max_group_budget && n_layers > 1)
                    ? (size_t) std::ceil(budget_g / (double) max_group_budget) : 1;
                if (n_parts > n_layers) {
                    n_parts = n_layers;
                }
                if (n_parts <= 1) {
                    split_groups.push_back(std::move(g));
                    continue;
                }
                for (size_t part = 0; part < n_parts; ++part) {
                    group ng;
                    ng.id         = g.id;
                    ng.ref        = g.ref;
                    ng.scale_rows = g.scale_rows;
                    ng.host       = g.host;
                    const size_t l0 = n_layers * part / n_parts;
                    const size_t l1 = n_layers * (part + 1) / n_parts;
                    ng.layers.assign(g.layers.begin() + l0, g.layers.begin() + l1);
                    ng.host_bytes = g.host_bytes * ng.layers.size() / n_layers;
                    ng.n_scalar   = part == 0 ? g.n_scalar : 0;
                    split_groups.push_back(std::move(ng));
                }
            }
            groups = std::move(split_groups);
        }

"""
s = s.replace(anchor, patch + anchor, 1)
p.write_text(s)
print("patched OK")
