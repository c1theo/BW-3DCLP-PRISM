// BW-3DCLP-PRISM: Clean-Room Native C++20/OpenMP 3D Container Loading Problem (3D-CLP)
// Solver with Exact Full Base-Support Stability, Fixed-Point Coplanar-Merging Maximal
// Empty Spaces (EMS), Multi-Level Flat-Top Guillotine General Blocks, 64-Bit Bitset
// Exact 1D-Knapsack Residual Volume-Loss (VLoss) + 6-Face Surface-Contact (VCS),
// and Iterative-Widening Lookahead Beam Search.
//
// Zero external libraries. Strictly blind CLI (reads ONLY L, W, H, n_types, box dims/flags/qty).
// Compile: g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_clp3d_prism.cpp -o bw_clp3d_prism

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace clp3d {

static constexpr int MAX_TYPES = 32;

struct BoxType {
    int l = 0, fl = 0;
    int w = 0, fw = 0;
    int h = 0, fh = 0;
    int qty = 0;
    int64_t vol = 0;
};

struct Orientation {
    int type = 0;
    int dx = 0, dy = 0, dz = 0;
    int64_t vol = 0;
};

struct Instance {
    int L = 0, W = 0, H = 0;
    int64_t cont_vol = 0;
    int n_types = 0;
    std::vector<BoxType> types;
    std::vector<Orientation> orients;
    int64_t total_box_vol = 0;
    int64_t vol_ub = 0;
    // Per-type distinct dimensions along each axis (precomputed once!)
    std::array<std::array<int, 3>, MAX_TYPES> axis_dims[3]{};
    std::array<int, MAX_TYPES> axis_ndims[3]{};
};

struct PlacedBox {
    int t = 0;
    int x = 0, y = 0, z = 0;
    int dx = 0, dy = 0, dz = 0;
};

struct Block {
    int dx = 0, dy = 0, dz = 0;
    int top_x1 = 0, top_y1 = 0, top_x2 = 0, top_y2 = 0;
    int64_t vol = 0;
    int64_t bbox_vol = 0;
    double fill = 0.0;
    double vol_d = 0.0;
    double vol_sqrt = 0.0;
    double vol_p75 = 0.0;
    int level = 0;
    int orient_idx = -1;
    int nx = 0, ny = 0, nz = 0;
    int child_a = -1, child_b = -1;
    int join_axis = -1; // 0=X, 1=Y, 2=Z
    int total_boxes = 0;
    uint32_t type_mask = 0; // bitmask of types with req[t] > 0 for O(1) feasibility check!
    std::array<uint16_t, MAX_TYPES> req{};
    inline int top_dx() const { return top_x2 - top_x1; }
    inline int top_dy() const { return top_y2 - top_y1; }
};

struct EMS {
    int x1 = 0, y1 = 0, z1 = 0;
    int x2 = 0, y2 = 0, z2 = 0;
    inline int dx() const { return x2 - x1; }
    inline int dy() const { return y2 - y1; }
    inline int dz() const { return z2 - z1; }
    inline int64_t vol() const { return int64_t(dx()) * dy() * dz(); }
    inline bool contains(const EMS& o) const {
        return x1 <= o.x1 && y1 <= o.y1 && z1 <= o.z1 &&
               x2 >= o.x2 && y2 >= o.y2 && z2 >= o.z2;
    }
    inline bool intersects(int bx1, int by1, int bz1, int bx2, int by2, int bz2) const {
        return x1 < bx2 && bx1 < x2 && y1 < by2 && by1 < y2 && z1 < bz2 && bz1 < z2;
    }
};

struct PlacedRecord {
    int block_id = -1;
    int x = 0, y = 0, z = 0;
    int bx2 = 0, by2 = 0, bz2 = 0;
};

struct RNG {
    uint64_t s;
    explicit RNG(uint64_t seed = 42) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline double next_double() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline int next_int(int bound) {
        return bound > 0 ? int(next_u64() % uint64_t(bound)) : 0;
    }
};

static void precompute_axis_dims(Instance& inst) {
    for (int ax = 0; ax < 3; ++ax) {
        int lim = (ax == 0) ? inst.L : (ax == 1 ? inst.W : inst.H);
        for (int t = 0; t < inst.n_types; ++t) {
            int nd = 0;
            for (const auto& o : inst.orients) {
                if (o.type != t) continue;
                int d = (ax == 0) ? o.dx : (ax == 1 ? o.dy : o.dz);
                if (d > lim) continue;
                bool dup = false;
                for (int k = 0; k < nd; ++k) if (inst.axis_dims[ax][size_t(t)][size_t(k)] == d) dup = true;
                if (!dup && nd < 3) inst.axis_dims[ax][size_t(t)][size_t(nd++)] = d;
            }
            inst.axis_ndims[ax][size_t(t)] = nd;
        }
    }
}

static Instance parse_instance(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(2);
    }
    Instance inst;
    in >> inst.L >> inst.W >> inst.H >> inst.n_types;
    if (!in || inst.n_types <= 0 || inst.n_types > MAX_TYPES) {
        std::cerr << "ERROR: invalid instance header in " << path << "\n";
        std::exit(2);
    }
    inst.cont_vol = int64_t(inst.L) * inst.W * inst.H;
    inst.types.resize(size_t(inst.n_types));
    inst.total_box_vol = 0;
    for (int i = 0; i < inst.n_types; ++i) {
        BoxType& bt = inst.types[size_t(i)];
        in >> bt.l >> bt.fl >> bt.w >> bt.fw >> bt.h >> bt.fh >> bt.qty;
        bt.vol = int64_t(bt.l) * bt.w * bt.h;
        inst.total_box_vol += bt.vol * bt.qty;
        auto add_orient = [&](int dx, int dy, int dz) {
            if (dx > inst.L || dy > inst.W || dz > inst.H) return;
            for (const auto& o : inst.orients) {
                if (o.type == i && o.dx == dx && o.dy == dy && o.dz == dz) return;
            }
            inst.orients.push_back({i, dx, dy, dz, bt.vol});
        };
        if (bt.fl == 1) { add_orient(bt.w, bt.h, bt.l); add_orient(bt.h, bt.w, bt.l); }
        if (bt.fw == 1) { add_orient(bt.l, bt.h, bt.w); add_orient(bt.h, bt.l, bt.w); }
        if (bt.fh == 1) { add_orient(bt.l, bt.w, bt.h); add_orient(bt.w, bt.l, bt.h); }
    }
    inst.vol_ub = std::min(inst.cont_vol, inst.total_box_vol);
    precompute_axis_dims(inst);
    return inst;
}

static uint64_t hash_block_sig(const Block& b, int n_types) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(uint64_t(b.dx));
    mix(uint64_t(b.dy));
    mix(uint64_t(b.dz));
    mix(uint64_t(b.top_x1));
    mix(uint64_t(b.top_y1));
    mix(uint64_t(b.top_x2));
    mix(uint64_t(b.top_y2));
    mix(uint64_t(b.vol));
    for (int i = 0; i < n_types; ++i) mix(uint64_t(b.req[size_t(i)]));
    return h;
}

static inline void finalize_block_cache(Block& b, int n_types) {
    b.vol_d = double(b.vol);
    b.vol_sqrt = std::sqrt(b.vol_d);
    b.vol_p75 = b.vol_sqrt * std::sqrt(b.vol_sqrt);
    uint32_t m = 0;
    for (int t = 0; t < n_types; ++t) {
        if (b.req[size_t(t)] > 0) m |= (1U << t);
    }
    b.type_mask = m;
}

static std::vector<Block> generate_blocks(
    const Instance& inst,
    bool allow_simple_grids,
    bool allow_general_blocks,
    double min_fill,
    double min_top_ratio,
    int max_total_blocks
) {
    std::vector<Block> blocks;
    std::unordered_set<uint64_t> seen;
    seen.reserve(size_t(max_total_blocks) * 2 + 512);

    auto try_add = [&](Block b) -> bool {
        uint64_t sig = hash_block_sig(b, inst.n_types);
        if (seen.find(sig) != seen.end()) return false;
        seen.insert(sig);
        finalize_block_cache(b, inst.n_types);
        blocks.push_back(b);
        return true;
    };

    // Level 0: single boxes + simple homogeneous grids (nx, ny, nz)
    for (int oi = 0; oi < int(inst.orients.size()); ++oi) {
        const auto& o = inst.orients[size_t(oi)];
        int qty = inst.types[size_t(o.type)].qty;
        int max_nx = allow_simple_grids ? std::min(qty, inst.L / o.dx) : 1;
        int max_ny = allow_simple_grids ? std::min(qty, inst.W / o.dy) : 1;
        int max_nz = allow_simple_grids ? std::min(qty, inst.H / o.dz) : 1;
        for (int nx = 1; nx <= max_nx; ++nx) {
            int lim_ny = std::min(max_ny, qty / nx);
            for (int ny = 1; ny <= lim_ny; ++ny) {
                int lim_nz = std::min(max_nz, qty / (nx * ny));
                for (int nz = 1; nz <= lim_nz; ++nz) {
                    int cnt = nx * ny * nz;
                    Block b;
                    b.dx = nx * o.dx;
                    b.dy = ny * o.dy;
                    b.dz = nz * o.dz;
                    b.top_x1 = 0; b.top_y1 = 0;
                    b.top_x2 = b.dx; b.top_y2 = b.dy;
                    b.vol = int64_t(cnt) * o.vol;
                    b.bbox_vol = int64_t(b.dx) * b.dy * b.dz;
                    b.fill = 1.0;
                    b.level = 0;
                    b.orient_idx = oi;
                    b.nx = nx; b.ny = ny; b.nz = nz;
                    b.total_boxes = cnt;
                    b.req[size_t(o.type)] = uint16_t(cnt);
                    try_add(b);
                }
            }
        }
    }

    if (allow_general_blocks && int(blocks.size()) < max_total_blocks) {
        int max_levels = 3;
        int cur_start = 0;
        for (int lvl = 1; lvl <= max_levels && int(blocks.size()) < max_total_blocks; ++lvl) {
            int cur_end = int(blocks.size());

            auto pick_diverse_pool = [&](int lo, int hi, int cap) {
                std::vector<int> all_ids;
                all_ids.reserve(size_t(hi - lo));
                for (int i = lo; i < hi; ++i) all_ids.push_back(i);
                if (int(all_ids.size()) <= cap) return all_ids;

                std::vector<int> chosen;
                std::unordered_set<int> used_id;
                chosen.reserve(size_t(cap));

                // 1) Compact blocks fitting <= 65% of at least 2 axes (ideal guillotine building blocks!)
                std::vector<int> compact;
                for (int id : all_ids) {
                    const auto& b = blocks[size_t(id)];
                    int small_ax = (b.dx <= inst.L * 65 / 100) + (b.dy <= inst.W * 65 / 100) + (b.dz <= inst.H * 65 / 100);
                    if (small_ax >= 2) compact.push_back(id);
                }
                // Stratified by height dz so equal-height X/Y joins and H-summing Z joins ALWAYS match!
                std::sort(compact.begin(), compact.end(), [&](int i, int j) {
                    if (blocks[size_t(i)].dz != blocks[size_t(j)].dz) return blocks[size_t(i)].dz < blocks[size_t(j)].dz;
                    return blocks[size_t(i)].vol > blocks[size_t(j)].vol;
                });
                int last_dz = -1, per_dz = 0;
                for (int id : compact) {
                    if (int(chosen.size()) >= (cap * 2) / 3) break;
                    int dz = blocks[size_t(id)].dz;
                    if (dz != last_dz) { last_dz = dz; per_dz = 0; }
                    if (per_dz < 4 && used_id.insert(id).second) {
                        chosen.push_back(id);
                        per_dz++;
                    }
                }
                int step_c = std::max(1, int(compact.size()) / std::max(1, cap / 3));
                for (size_t k = 0; k < compact.size() && int(chosen.size()) < (cap * 3) / 4; k += size_t(step_c)) {
                    if (used_id.insert(compact[k]).second) chosen.push_back(compact[k]);
                }

                // 2) Full-height / full-width walls & top-volume blocks
                std::sort(all_ids.begin(), all_ids.end(), [&](int i, int j) {
                    return blocks[size_t(i)].vol > blocks[size_t(j)].vol;
                });
                for (int id : all_ids) {
                    if (int(chosen.size()) >= cap) break;
                    if (used_id.insert(id).second) chosen.push_back(id);
                }
                return chosen;
            };

            auto pool_a = pick_diverse_pool(cur_start, cur_end, 220);
            auto pool_b = pick_diverse_pool(0, cur_end, 220);

            std::vector<Block> cand;
            cand.reserve(4096);

            for (int ia : pool_a) {
                const Block& a = blocks[size_t(ia)];
                for (int ib : pool_b) {
                    if (lvl == 1 && ib < ia) continue;
                    const Block& b = blocks[size_t(ib)];
                    bool ok_qty = true;
                    for (int t = 0; t < inst.n_types; ++t) {
                        if (int(a.req[size_t(t)]) + int(b.req[size_t(t)]) > inst.types[size_t(t)].qty) {
                            ok_qty = false;
                            break;
                        }
                    }
                    if (!ok_qty) continue;

                    int64_t cvol = a.vol + b.vol;
                    auto emit_compound = [&](int cdx, int cdy, int cdz,
                                             int tx1, int ty1, int tx2, int ty2,
                                             int axis, int ca, int cb) {
                        if (cdx > inst.L || cdy > inst.W || cdz > inst.H) return;
                        int64_t bvol = int64_t(cdx) * cdy * cdz;
                        double fill = double(cvol) / double(bvol);
                        if (fill < min_fill) return;
                        double top_ratio = double(int64_t(tx2 - tx1) * (ty2 - ty1)) / double(int64_t(cdx) * cdy);
                        if (top_ratio < min_top_ratio) return;
                        Block nb;
                        nb.dx = cdx; nb.dy = cdy; nb.dz = cdz;
                        nb.top_x1 = tx1; nb.top_y1 = ty1; nb.top_x2 = tx2; nb.top_y2 = ty2;
                        nb.vol = cvol;
                        nb.bbox_vol = bvol;
                        nb.fill = fill;
                        nb.level = lvl;
                        nb.child_a = ca; nb.child_b = cb;
                        nb.join_axis = axis;
                        nb.total_boxes = blocks[size_t(ca)].total_boxes + blocks[size_t(cb)].total_boxes;
                        for (int t = 0; t < inst.n_types; ++t)
                            nb.req[size_t(t)] = uint16_t(blocks[size_t(ca)].req[size_t(t)] + blocks[size_t(cb)].req[size_t(t)]);
                        cand.push_back(nb);
                    };

                    // X-Join
                    if (a.dx + b.dx <= inst.L) {
                        int cdx = a.dx + b.dx;
                        int cdy = std::max(a.dy, b.dy);
                        int cdz = std::max(a.dz, b.dz);
                        if (a.dz == b.dz) {
                            int tx1 = a.top_x1, ty1 = a.top_y1, tx2 = a.top_x2, ty2 = a.top_y2;
                            if (int64_t(b.top_dx()) * b.top_dy() > int64_t(tx2 - tx1) * (ty2 - ty1)) {
                                tx1 = a.dx + b.top_x1; ty1 = b.top_y1; tx2 = a.dx + b.top_x2; ty2 = b.top_y2;
                            }
                            if (a.top_x2 == a.dx && b.top_x1 == 0) {
                                int sy1 = std::max(a.top_y1, b.top_y1);
                                int sy2 = std::min(a.top_y2, b.top_y2);
                                if (sy2 > sy1 && int64_t(a.dx + b.top_x2 - a.top_x1) * (sy2 - sy1) >= int64_t(tx2 - tx1) * (ty2 - ty1)) {
                                    tx1 = a.top_x1; ty1 = sy1; tx2 = a.dx + b.top_x2; ty2 = sy2;
                                }
                            }
                            emit_compound(cdx, cdy, cdz, tx1, ty1, tx2, ty2, 0, ia, ib);
                        } else if (cdz == a.dz) {
                            emit_compound(cdx, cdy, cdz, a.top_x1, a.top_y1, a.top_x2, a.top_y2, 0, ia, ib);
                        } else {
                            emit_compound(cdx, cdy, cdz, a.dx + b.top_x1, b.top_y1, a.dx + b.top_x2, b.top_y2, 0, ia, ib);
                        }
                    }

                    // Y-Join
                    if (a.dy + b.dy <= inst.W) {
                        int cdx = std::max(a.dx, b.dx);
                        int cdy = a.dy + b.dy;
                        int cdz = std::max(a.dz, b.dz);
                        if (a.dz == b.dz) {
                            int tx1 = a.top_x1, ty1 = a.top_y1, tx2 = a.top_x2, ty2 = a.top_y2;
                            if (int64_t(b.top_dx()) * b.top_dy() > int64_t(tx2 - tx1) * (ty2 - ty1)) {
                                tx1 = b.top_x1; ty1 = a.dy + b.top_y1; tx2 = b.top_x2; ty2 = a.dy + b.top_y2;
                            }
                            if (a.top_y2 == a.dy && b.top_y1 == 0) {
                                int sx1 = std::max(a.top_x1, b.top_x1);
                                int sx2 = std::min(a.top_x2, b.top_x2);
                                if (sx2 > sx1 && int64_t(sx2 - sx1) * (a.dy + b.top_y2 - a.top_y1) >= int64_t(tx2 - tx1) * (ty2 - ty1)) {
                                    tx1 = sx1; ty1 = a.top_y1; tx2 = sx2; ty2 = a.dy + b.top_y2;
                                }
                            }
                            emit_compound(cdx, cdy, cdz, tx1, ty1, tx2, ty2, 1, ia, ib);
                        } else if (cdz == a.dz) {
                            emit_compound(cdx, cdy, cdz, a.top_x1, a.top_y1, a.top_x2, a.top_y2, 1, ia, ib);
                        } else {
                            emit_compound(cdx, cdy, cdz, b.top_x1, a.dy + b.top_y1, b.top_x2, a.dy + b.top_y2, 1, ia, ib);
                        }
                    }

                    // Z-Join: upper block strictly inside lower block's 100%-solid top rectangle!
                    if (a.dz + b.dz <= inst.H) {
                        if (b.dx <= a.top_dx() && b.dy <= a.top_dy()) {
                            emit_compound(a.dx, a.dy, a.dz + b.dz,
                                          a.top_x1 + b.top_x1, a.top_y1 + b.top_y1,
                                          a.top_x1 + b.top_x2, a.top_y1 + b.top_y2,
                                          2, ia, ib);
                        }
                        if (a.dx <= b.top_dx() && a.dy <= b.top_dy()) {
                            emit_compound(b.dx, b.dy, a.dz + b.dz,
                                          b.top_x1 + a.top_x1, b.top_y1 + a.top_y1,
                                          b.top_x1 + a.top_x2, b.top_y1 + a.top_y2,
                                          2, ib, ia);
                        }
                    }
                }
            }

            // Prefer ultra-high fill + flush wall/ceiling fit + volume
            std::sort(cand.begin(), cand.end(), [&](const Block& u, const Block& v) {
                double su = u.fill * u.fill * double(u.vol) *
                            (u.dz == inst.H ? 1.25 : 1.0) * (u.dy == inst.W ? 1.20 : 1.0);
                double sv = v.fill * v.fill * double(v.vol) *
                            (v.dz == inst.H ? 1.25 : 1.0) * (v.dy == inst.W ? 1.20 : 1.0);
                return su > sv;
            });
            int level_budget = std::min(max_total_blocks - int(blocks.size()), 700);
            int added = 0;
            for (const auto& nb : cand) {
                if (added >= level_budget) break;
                if (try_add(nb)) added++;
            }
            cur_start = cur_end;
            if (added == 0) break;
        }
    }
    return blocks;
}

static void unpack_block_recursive(
    const Instance& inst,
    const std::vector<Block>& blocks,
    int bid,
    int ox, int oy, int oz,
    std::vector<PlacedBox>& out
) {
    const Block& b = blocks[size_t(bid)];
    if (b.level == 0) {
        const Orientation& o = inst.orients[size_t(b.orient_idx)];
        for (int iz = 0; iz < b.nz; ++iz) {
            for (int iy = 0; iy < b.ny; ++iy) {
                for (int ix = 0; ix < b.nx; ++ix) {
                    out.push_back({
                        o.type,
                        ox + ix * o.dx,
                        oy + iy * o.dy,
                        oz + iz * o.dz,
                        o.dx, o.dy, o.dz
                    });
                }
            }
        }
        return;
    }
    const Block& A = blocks[size_t(b.child_a)];
    if (b.join_axis == 0) {
        unpack_block_recursive(inst, blocks, b.child_a, ox, oy, oz, out);
        unpack_block_recursive(inst, blocks, b.child_b, ox + A.dx, oy, oz, out);
    } else if (b.join_axis == 1) {
        unpack_block_recursive(inst, blocks, b.child_a, ox, oy, oz, out);
        unpack_block_recursive(inst, blocks, b.child_b, ox, oy + A.dy, oz, out);
    } else {
        unpack_block_recursive(inst, blocks, b.child_a, ox, oy, oz, out);
        unpack_block_recursive(inst, blocks, b.child_b, ox + A.top_x1, oy + A.top_y1, oz + A.dz, out);
    }
}

struct State {
    std::vector<EMS> spaces;
    std::vector<PlacedRecord> placed;
    std::array<uint16_t, MAX_TYPES> rem{};
    uint32_t avail_mask = 0; // bitmask of types with rem[t] > 0
    int64_t packed_vol = 0;
    int64_t playout_vol = 0;
};

static void append_clipped_top_spaces(
    const EMS& initial_top,
    const std::vector<PlacedRecord>& placed,
    std::vector<EMS>& out_spaces
) {
    std::vector<EMS> cur;
    cur.push_back(initial_top);
    std::vector<EMS> nxt;
    for (const auto& p : placed) {
        if (p.bz2 <= initial_top.z1) continue;
        if (p.x >= initial_top.x2 || p.bx2 <= initial_top.x1 ||
            p.y >= initial_top.y2 || p.by2 <= initial_top.y1) continue;
        nxt.clear();
        for (const auto& s : cur) {
            if (!s.intersects(p.x, p.y, p.z, p.bx2, p.by2, p.bz2)) {
                nxt.push_back(s);
                continue;
            }
            if (p.x > s.x1) nxt.push_back({s.x1, s.y1, s.z1, p.x, s.y2, s.z2});
            if (p.bx2 < s.x2) nxt.push_back({p.bx2, s.y1, s.z1, s.x2, s.y2, s.z2});
            if (p.y > s.y1) nxt.push_back({s.x1, s.y1, s.z1, s.x2, p.y, s.z2});
            if (p.by2 < s.y2) nxt.push_back({s.x1, p.by2, s.z1, s.x2, s.y2, s.z2});
            if (p.z > s.z1) nxt.push_back({s.x1, s.y1, s.z1, s.x2, s.y2, p.z});
        }
        cur.swap(nxt);
        if (cur.empty()) break;
    }
    for (const auto& s : cur) out_spaces.push_back(s);
}

static void prune_and_merge_ems(
    std::vector<EMS>& spaces,
    int min_dx, int min_dy, int min_dz,
    bool do_coplanar_merge
) {
    auto filter_and_dedup = [&]() {
        size_t w = 0;
        for (size_t i = 0; i < spaces.size(); ++i) {
            const auto& s = spaces[i];
            if (s.dx() >= min_dx && s.dy() >= min_dy && s.dz() >= min_dz) {
                spaces[w++] = s;
            }
        }
        spaces.resize(w);

        std::sort(spaces.begin(), spaces.end(), [](const EMS& a, const EMS& b) {
            int64_t va = a.vol(), vb = b.vol();
            if (va != vb) return va > vb;
            if (a.z1 != b.z1) return a.z1 < b.z1;
            if (a.x1 != b.x1) return a.x1 < b.x1;
            return a.y1 < b.y1;
        });
        w = 0;
        for (size_t i = 0; i < spaces.size(); ++i) {
            bool dom = false;
            for (size_t j = 0; j < w; ++j) {
                if (spaces[j].contains(spaces[i])) {
                    dom = true;
                    break;
                }
            }
            if (!dom) spaces[w++] = spaces[i];
        }
        spaces.resize(w);
    };

    filter_and_dedup();

    if (do_coplanar_merge) {
        for (int pass = 0; pass < 3 && spaces.size() >= 2 && spaces.size() <= 64; ++pass) {
            std::vector<EMS> merged;
            merged.reserve(24);
            const size_t n = spaces.size();
            for (size_t i = 0; i < n; ++i) {
                const auto& a = spaces[i];
                for (size_t j = i + 1; j < n; ++j) {
                    const auto& b = spaces[j];
                    if (a.z1 != b.z1) continue;
                    int z2 = std::min(a.z2, b.z2);
                    if (z2 - a.z1 < min_dz) continue;
                    if (a.x1 <= b.x2 && b.x1 <= a.x2) {
                        int y1 = std::max(a.y1, b.y1);
                        int y2 = std::min(a.y2, b.y2);
                        int x1 = std::min(a.x1, b.x1);
                        int x2 = std::max(a.x2, b.x2);
                        if (y2 - y1 >= min_dy && x2 - x1 > std::max(a.dx(), b.dx())) {
                            EMS m{x1, y1, a.z1, x2, y2, z2};
                            bool already = false;
                            for (const auto& s : spaces) if (s.contains(m)) { already = true; break; }
                            if (!already) merged.push_back(m);
                        }
                    }
                    if (a.y1 <= b.y2 && b.y1 <= a.y2) {
                        int x1 = std::max(a.x1, b.x1);
                        int x2 = std::min(a.x2, b.x2);
                        int y1 = std::min(a.y1, b.y1);
                        int y2 = std::max(a.y2, b.y2);
                        if (x2 - x1 >= min_dx && y2 - y1 > std::max(a.dy(), b.dy())) {
                            EMS m{x1, y1, a.z1, x2, y2, z2};
                            bool already = false;
                            for (const auto& s : spaces) if (s.contains(m)) { already = true; break; }
                            if (!already) merged.push_back(m);
                        }
                    }
                }
            }
            if (merged.empty()) break;
            spaces.insert(spaces.end(), merged.begin(), merged.end());
            filter_and_dedup();
        }
    }
    if (spaces.size() > 120) spaces.resize(120);
}

static void compute_min_rem_dims(
    const Instance& inst,
    const std::array<uint16_t, MAX_TYPES>& rem,
    int& min_dx, int& min_dy, int& min_dz
) {
    min_dx = inst.L + 1;
    min_dy = inst.W + 1;
    min_dz = inst.H + 1;
    for (const auto& o : inst.orients) {
        if (rem[size_t(o.type)] > 0) {
            if (o.dx < min_dx) min_dx = o.dx;
            if (o.dy < min_dy) min_dy = o.dy;
            if (o.dz < min_dz) min_dz = o.dz;
        }
    }
}

static inline void choose_placement_origin(
    const Instance& inst,
    const EMS& e,
    const Block& b,
    int& px, int& py, int& pz
) {
    px = (e.x1 <= inst.L - e.x2) ? e.x1 : (e.x2 - b.dx);
    py = (e.y1 <= inst.W - e.y2) ? e.y1 : (e.y2 - b.dy);
    pz = e.z1;
}

static void apply_placement(
    const Instance& inst,
    const std::vector<Block>& blocks,
    State& st,
    const EMS& e,
    int bid,
    bool do_coplanar_merge
) {
    const Block& b = blocks[size_t(bid)];
    int px, py, pz;
    choose_placement_origin(inst, e, b, px, py, pz);
    int bx2 = px + b.dx;
    int by2 = py + b.dy;
    int bz2 = pz + b.dz;

    uint32_t m = b.type_mask;
    while (m) {
        int t = __builtin_ctz(m);
        m &= (m - 1);
        st.rem[size_t(t)] = uint16_t(st.rem[size_t(t)] - b.req[size_t(t)]);
        if (st.rem[size_t(t)] == 0) st.avail_mask &= ~(1U << t);
    }
    st.packed_vol += b.vol;

    std::vector<EMS> nxt;
    nxt.reserve(st.spaces.size() + 12);
    for (const auto& s : st.spaces) {
        if (!s.intersects(px, py, pz, bx2, by2, bz2)) {
            nxt.push_back(s);
            continue;
        }
        if (px > s.x1) nxt.push_back({s.x1, s.y1, s.z1, px, s.y2, s.z2});
        if (bx2 < s.x2) nxt.push_back({bx2, s.y1, s.z1, s.x2, s.y2, s.z2});
        if (py > s.y1) nxt.push_back({s.x1, s.y1, s.z1, s.x2, py, s.z2});
        if (by2 < s.y2) nxt.push_back({s.x1, by2, s.z1, s.x2, s.y2, s.z2});
        if (pz > s.z1) nxt.push_back({s.x1, s.y1, s.z1, s.x2, s.y2, pz});
    }

    if (bz2 < inst.H && b.top_dx() > 0 && b.top_dy() > 0) {
        EMS top_e{px + b.top_x1, py + b.top_y1, bz2, px + b.top_x2, py + b.top_y2, inst.H};
        append_clipped_top_spaces(top_e, st.placed, nxt);
    }

    st.placed.push_back({bid, px, py, pz, bx2, by2, bz2});
    st.spaces.swap(nxt);

    int min_dx, min_dy, min_dz;
    compute_min_rem_dims(inst, st.rem, min_dx, min_dy, min_dz);
    prune_and_merge_ems(st.spaces, min_dx, min_dy, min_dz, do_coplanar_merge);
}

// Blazing-fast 64-bit bitset 1D bounded-knapsack LossTables (supports lim <= 1023 in 16 words!)
struct LossTables {
    std::array<int, 1024> max_x{}, max_y{}, max_z{};

    static inline void shift_or_words(uint64_t* bs, int nwords, int shift) {
        const int wshift = shift >> 6;
        const int bshift = shift & 63;
        if (wshift >= nwords) return;
        if (bshift == 0) {
            for (int i = nwords - 1; i >= wshift; --i) bs[i] |= bs[i - wshift];
        } else {
            const int rshift = 64 - bshift;
            for (int i = nwords - 1; i > wshift; --i) {
                bs[i] |= (bs[i - wshift] << bshift) | (bs[i - wshift - 1] >> rshift);
            }
            bs[wshift] |= (bs[0] << bshift);
        }
    }

    void build_axis(const Instance& inst, const std::array<uint16_t, MAX_TYPES>& rem, int ax, int lim, std::array<int, 1024>& out) {
        const int nwords = (lim >> 6) + 1;
        uint64_t bs[16];
        for (int i = 0; i < nwords; ++i) bs[i] = 0ULL;
        bs[0] = 1ULL;

        for (int t = 0; t < inst.n_types; ++t) {
            int q = rem[size_t(t)];
            if (q == 0) continue;
            int nd = inst.axis_ndims[ax][size_t(t)];
            for (int k = 0; k < nd; ++k) {
                int d = inst.axis_dims[ax][size_t(t)][size_t(k)];
                int cap = std::min(q, lim / d);
                int step = 1;
                while (cap > 0) {
                    int take = std::min(step, cap);
                    shift_or_words(bs, nwords, take * d);
                    cap -= take;
                    step <<= 1;
                }
            }
        }
        int best = 0;
        for (int v = 0; v <= lim; ++v) {
            if ((bs[v >> 6] >> (v & 63)) & 1ULL) best = v;
            out[size_t(v)] = best;
        }
    }

    void build(const Instance& inst, const std::array<uint16_t, MAX_TYPES>& rem) {
        build_axis(inst, rem, 0, inst.L, max_x);
        build_axis(inst, rem, 1, inst.W, max_y);
        build_axis(inst, rem, 2, inst.H, max_z);
    }
};

struct ScorerParams {
    int vol_mode = 1;            // 0 = vol^0.5 (strong VLoss wall-builder!), 1 = vol^0.75, 2 = vol^1.0
    int loss_pow = 4;            // exact integer power on (1 - VLoss / V_E)
    double beta_cs = 0.7;        // weight on exact 6-face surface contact CS
    int anchor_mode = 0;         // 0 = corner-dist, 1 = z1-first, 2 = DBL (x1, z1, y1)
    bool do_coplanar_merge = true;
    bool use_exact_cs = true;
    double noise_eps = 0.0;
};

static int select_anchor_ems(const Instance& inst, const std::vector<EMS>& spaces, int anchor_mode) {
    int best_idx = 0;
    int64_t best_k1 = std::numeric_limits<int64_t>::max();
    int64_t best_k2 = std::numeric_limits<int64_t>::max();
    for (int i = 0; i < int(spaces.size()); ++i) {
        const auto& e = spaces[size_t(i)];
        int dx_c = std::min(e.x1, inst.L - e.x2);
        int dy_c = std::min(e.y1, inst.W - e.y2);
        int dz_c = e.z1;
        int64_t k1, k2;
        if (anchor_mode == 0) {
            int mn = std::min({dx_c, dy_c, dz_c});
            k1 = int64_t(mn) * 1000000LL + int64_t(dx_c + dy_c + dz_c) * 1000LL + dz_c;
            k2 = e.vol();
        } else if (anchor_mode == 1) {
            k1 = int64_t(dz_c) * 1000000LL + int64_t(std::min(dx_c, dy_c)) * 1000LL + (dx_c + dy_c);
            k2 = e.vol();
        } else {
            k1 = int64_t(e.x1) * 1000000LL + int64_t(e.z1) * 1000LL + e.y1;
            k2 = e.vol();
        }
        if (k1 < best_k1 || (k1 == best_k1 && k2 < best_k2)) {
            best_k1 = k1;
            best_k2 = k2;
            best_idx = i;
        }
    }
    return best_idx;
}

static inline bool block_fits(const Block& b, const EMS& e, const State& st) {
    if (b.dx > e.dx() || b.dy > e.dy() || b.dz > e.dz()) return false;
    if ((b.type_mask & ~st.avail_mask) != 0) return false;
    uint32_t m = b.type_mask;
    while (m) {
        int t = __builtin_ctz(m);
        m &= (m - 1);
        if (b.req[size_t(t)] > st.rem[size_t(t)]) return false;
    }
    return true;
}

static inline double fast_ipow(double x, int p) {
    double r = 1.0;
    while (p > 0) {
        if (p & 1) r *= x;
        x *= x;
        p >>= 1;
    }
    return r;
}

static double compute_exact_cs(
    const Instance& inst,
    const State& st,
    int px, int py, int pz,
    int bx2, int by2, int bz2
) {
    const int dx = bx2 - px, dy = by2 - py, dz = bz2 - pz;
    const int64_t total_surface = 2LL * (int64_t(dx) * dy + int64_t(dx) * dz + int64_t(dy) * dz);
    int64_t contact = int64_t(dx) * dy; // bottom face is 100% supported
    if (px == 0) contact += int64_t(dy) * dz;
    if (bx2 == inst.L) contact += int64_t(dy) * dz;
    if (py == 0) contact += int64_t(dx) * dz;
    if (by2 == inst.W) contact += int64_t(dx) * dz;
    if (bz2 == inst.H) contact += int64_t(dx) * dy;

    for (const auto& p : st.placed) {
        if ((p.bx2 == px && px > 0) || (p.x == bx2 && bx2 < inst.L)) {
            int oy = std::min(by2, p.by2) - std::max(py, p.y);
            if (oy > 0) {
                int oz = std::min(bz2, p.bz2) - std::max(pz, p.z);
                if (oz > 0) contact += int64_t(oy) * oz;
            }
        }
        if ((p.by2 == py && py > 0) || (p.y == by2 && by2 < inst.W)) {
            int ox = std::min(bx2, p.bx2) - std::max(px, p.x);
            if (ox > 0) {
                int oz = std::min(bz2, p.bz2) - std::max(pz, p.z);
                if (oz > 0) contact += int64_t(ox) * oz;
            }
        }
        if (p.z == bz2 && bz2 < inst.H) {
            int ox = std::min(bx2, p.bx2) - std::max(px, p.x);
            if (ox > 0) {
                int oy = std::min(by2, p.by2) - std::max(py, p.y);
                if (oy > 0) contact += int64_t(ox) * oy;
            }
        }
    }
    return std::min(1.0, double(contact) / double(total_surface));
}

struct ScoredCand {
    int bid;
    double score;
    int dx, dy, dz;
};

static void rank_candidates_for_ems(
    const Instance& inst,
    const std::vector<Block>& blocks,
    const std::vector<int>& block_order,
    const State& st,
    const EMS& e,
    const LossTables& lt,
    const ScorerParams& sp,
    int top_k,
    bool diverse_dims,
    std::vector<ScoredCand>& out,
    std::vector<ScoredCand>& scratch,
    RNG* rng = nullptr
) {
    out.clear();
    scratch.clear();
    const int edx = e.dx(), edy = e.dy(), edz = e.dz();
    const double inv_evol = 1.0 / double(e.vol());

    for (int bid : block_order) {
        const Block& b = blocks[size_t(bid)];
        if (!block_fits(b, e, st)) continue;

        int rx = edx - b.dx;
        int ry = edy - b.dy;
        int rz = edz - b.dz;

        int mx = lt.max_x[size_t(rx)];
        int my = lt.max_y[size_t(ry)];
        int mz = lt.max_z[size_t(rz)];

        int64_t usable_box = int64_t(b.dx + mx) * (b.dy + my) * (b.dz + mz) - (b.bbox_vol - b.vol);
        double usable_frac = std::max(1e-3, double(usable_box) * inv_evol);

        double v_term = (sp.vol_mode == 0) ? b.vol_sqrt : (sp.vol_mode == 1 ? b.vol_p75 : b.vol_d);
        double val = v_term * fast_ipow(usable_frac, sp.loss_pow) * (b.fill * b.fill);
        if (rx == 0) val *= 1.08;
        if (ry == 0) val *= 1.08;
        if (rz == 0) val *= 1.12;
        scratch.push_back({bid, val, b.dx, b.dy, b.dz});
    }

    if (scratch.empty()) return;

    int refine_n = sp.use_exact_cs ? std::min(int(scratch.size()), std::max(20, top_k * 5)) : std::min(int(scratch.size()), top_k * 2);
    if (int(scratch.size()) > refine_n) {
        std::partial_sort(scratch.begin(), scratch.begin() + refine_n, scratch.end(),
            [](const ScoredCand& a, const ScoredCand& b) { return a.score > b.score; });
        scratch.resize(size_t(refine_n));
    }

    for (auto& sc : scratch) {
        if (sp.use_exact_cs && sp.beta_cs > 0.0) {
            const Block& b = blocks[size_t(sc.bid)];
            int px, py, pz;
            choose_placement_origin(inst, e, b, px, py, pz);
            double cs = compute_exact_cs(inst, st, px, py, pz, px + b.dx, py + b.dy, pz + b.dz);
            sc.score *= (1.0 + sp.beta_cs * cs * cs);
        }
        if (rng && sp.noise_eps > 0.0) {
            sc.score *= (1.0 + sp.noise_eps * (rng->next_double() - 0.5));
        }
    }

    std::sort(scratch.begin(), scratch.end(), [](const ScoredCand& a, const ScoredCand& b) {
        return a.score > b.score;
    });

    if (!diverse_dims || top_k <= 1) {
        int lim = std::min(int(scratch.size()), top_k);
        out.assign(scratch.begin(), scratch.begin() + lim);
        return;
    }

    // Diverse-dimension AND diverse-type-signature top-k selection for beam branching!
    for (const auto& sc : scratch) {
        const Block& sb = blocks[size_t(sc.bid)];
        bool dup = false;
        for (const auto& chosen : out) {
            const Block& cb = blocks[size_t(chosen.bid)];
            // Avoid picking two nearly identical blocks of the exact same type/orientation & similar size
            if (chosen.dx == sc.dx && chosen.dy == sc.dy && chosen.dz == sc.dz) {
                dup = true;
                break;
            }
            if (sb.type_mask == cb.type_mask &&
                std::abs(sb.dx - cb.dx) <= 15 && std::abs(sb.dy - cb.dy) <= 15 && std::abs(sb.dz - cb.dz) <= 15) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            out.push_back(sc);
            if (int(out.size()) >= top_k) return;
        }
    }
    for (const auto& sc : scratch) {
        if (int(out.size()) >= top_k) break;
        bool already = false;
        for (const auto& c : out) if (c.bid == sc.bid) { already = true; break; }
        if (!already) out.push_back(sc);
    }
}

static State greedy_playout(
    const Instance& inst,
    const std::vector<Block>& blocks,
    const std::vector<int>& block_order,
    State st,
    const ScorerParams& sp,
    LossTables& lt,
    std::vector<ScoredCand>& cands,
    std::vector<ScoredCand>& scratch,
    RNG* rng = nullptr
) {
    int steps = 0;
    uint32_t last_mask = ~st.avail_mask;
    while (!st.spaces.empty() && st.packed_vol < inst.vol_ub) {
        if (st.avail_mask != last_mask || (steps & 7) == 0) {
            lt.build(inst, st.rem);
            last_mask = st.avail_mask;
        }
        int ei = select_anchor_ems(inst, st.spaces, sp.anchor_mode);
        EMS e = st.spaces[size_t(ei)];
        rank_candidates_for_ems(inst, blocks, block_order, st, e, lt, sp, 1, false, cands, scratch, rng);
        if (cands.empty()) {
            st.spaces.erase(st.spaces.begin() + ei);
            continue;
        }
        apply_placement(inst, blocks, st, e, cands[0].bid, sp.do_coplanar_merge);
        steps++;
    }
    st.playout_vol = st.packed_vol;
    return st;
}

static uint64_t hash_state_rem(const State& st, int n_types) {
    uint64_t h = 1469598103934665603ULL ^ uint64_t(st.packed_vol);
    for (int t = 0; t < n_types; ++t) {
        h ^= uint64_t(st.rem[size_t(t)]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

struct SolveResult {
    int64_t best_vol = 0;
    std::vector<PlacedBox> boxes;
    int64_t nodes_evaluated = 0;
    int64_t blocks_generated = 0;
    double elapsed_sec = 0.0;
};

static State make_root_state(const Instance& inst) {
    State root;
    root.spaces.push_back({0, 0, 0, inst.L, inst.W, inst.H});
    root.avail_mask = 0;
    for (int t = 0; t < inst.n_types; ++t) {
        root.rem[size_t(t)] = uint16_t(inst.types[size_t(t)].qty);
        if (root.rem[size_t(t)] > 0) root.avail_mask |= (1U << t);
    }
    root.packed_vol = 0;
    return root;
}

// Arm 1: Classic Single-Box Deepest-Bottom-Left Greedy
static SolveResult solve_single_box_dbl(const Instance& inst, double /*budget_sec*/) {
    auto t0 = std::chrono::steady_clock::now();
    auto blocks = generate_blocks(inst, false, false, 1.0, 1.0, 256);
    std::vector<int> order(blocks.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return blocks[size_t(a)].vol > blocks[size_t(b)].vol; });

    ScorerParams sp;
    sp.vol_mode = 2;
    sp.loss_pow = 0;
    sp.beta_cs = 0.0;
    sp.anchor_mode = 2;
    sp.do_coplanar_merge = false;
    sp.use_exact_cs = false;

    LossTables lt;
    std::vector<ScoredCand> cands, scratch;
    State fin = greedy_playout(inst, blocks, order, make_root_state(inst), sp, lt, cands, scratch);
    SolveResult res;
    res.best_vol = fin.packed_vol;
    res.nodes_evaluated = 1;
    res.blocks_generated = int64_t(blocks.size());
    for (const auto& pr : fin.placed) {
        unpack_block_recursive(inst, blocks, pr.block_id, pr.x, pr.y, pr.z, res.boxes);
    }
    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// Arm 2: Simple-Block VCS Greedy (homogeneous simple blocks + coplanar EMS + exact VLoss/VCS, single pass)
static SolveResult solve_simple_block_greedy(const Instance& inst, double /*budget_sec*/) {
    auto t0 = std::chrono::steady_clock::now();
    auto blocks = generate_blocks(inst, true, false, 1.0, 1.0, 4000);
    std::vector<int> order(blocks.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return blocks[size_t(a)].vol > blocks[size_t(b)].vol; });

    ScorerParams sp;
    sp.vol_mode = 0;
    sp.loss_pow = 4;
    sp.beta_cs = 0.8;
    sp.anchor_mode = 0;
    sp.do_coplanar_merge = true;
    sp.use_exact_cs = true;

    LossTables lt;
    std::vector<ScoredCand> cands, scratch;
    State fin = greedy_playout(inst, blocks, order, make_root_state(inst), sp, lt, cands, scratch);
    SolveResult res;
    res.best_vol = fin.packed_vol;
    res.nodes_evaluated = 1;
    res.blocks_generated = int64_t(blocks.size());
    for (const auto& pr : fin.placed) {
        unpack_block_recursive(inst, blocks, pr.block_id, pr.x, pr.y, pr.z, res.boxes);
    }
    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// Arm 3: General-Block Multi-Start Randomized VCS Playouts (equal time, NO lookahead beam search!)
static SolveResult solve_general_multistart(const Instance& inst, double budget_sec, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    auto blocks = generate_blocks(inst, true, true, 0.96, 0.85, 3200);
    std::vector<int> order(blocks.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (blocks[size_t(a)].vol != blocks[size_t(b)].vol) return blocks[size_t(a)].vol > blocks[size_t(b)].vol;
        return blocks[size_t(a)].fill > blocks[size_t(b)].fill;
    });

    RNG rng(seed);
    LossTables lt;
    std::vector<ScoredCand> cands, scratch;
    scratch.reserve(2048);
    State best_fin;
    best_fin.packed_vol = -1;
    int64_t evals = 0;
    const int loss_pows[4] = {4, 6, 3, 8};

    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (evals > 0 && el >= budget_sec) break;
        ScorerParams sp;
        sp.vol_mode = int(evals % 3);
        sp.loss_pow = loss_pows[evals % 4];
        sp.beta_cs = 0.4 + 1.0 * rng.next_double();
        sp.anchor_mode = int(evals % 2);
        sp.do_coplanar_merge = true;
        sp.use_exact_cs = true;
        sp.noise_eps = (evals == 0) ? 0.0 : (0.12 + 0.30 * rng.next_double());

        State fin = greedy_playout(inst, blocks, order, make_root_state(inst), sp, lt, cands, scratch,
                                   evals == 0 ? nullptr : &rng);
        evals++;
        if (fin.packed_vol > best_fin.packed_vol) {
            best_fin = std::move(fin);
            if (best_fin.packed_vol == inst.vol_ub) break;
        }
    }

    SolveResult res;
    res.best_vol = best_fin.packed_vol;
    res.nodes_evaluated = evals;
    res.blocks_generated = int64_t(blocks.size());
    for (const auto& pr : best_fin.placed) {
        unpack_block_recursive(inst, blocks, pr.block_id, pr.x, pr.y, pr.z, res.boxes);
    }
    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

static void run_bsg_island(
    const Instance& inst,
    const std::vector<Block>& blocks,
    const std::vector<int>& block_order,
    const ScorerParams& base_sp,
    double deadline_sec,
    const std::chrono::steady_clock::time_point& t0,
    std::atomic<int64_t>& global_best_vol,
    State& local_best,
    int64_t& local_nodes,
    int island_id
) {
    LossTables lt;
    std::vector<ScoredCand> cands, scratch;
    cands.reserve(32);
    scratch.reserve(2048);
    RNG rng(uint64_t(42 + island_id * 1009));

    const int vol_cycle[6]   = {base_sp.vol_mode, 2, 1, 0, 2, 1};
    const int loss_cycle[6]  = {base_sp.loss_pow, 4, 6, 4, 3, 8};
    const double cs_cycle[6] = {base_sp.beta_cs,  0.8, 1.2, 0.5, 1.4, 0.9};

    auto update_best = [&](State&& fin) {
        if (fin.packed_vol > local_best.packed_vol) {
            local_best = std::move(fin);
            int64_t cur = global_best_vol.load(std::memory_order_relaxed);
            while (local_best.packed_vol > cur &&
                   !global_best_vol.compare_exchange_weak(cur, local_best.packed_vol)) {}
        }
    };

    // Helper: run a bounded lookahead beam search from an arbitrary starting partial State!
    auto run_beam_from = [&](const State& start_st, const ScorerParams& sp, int beam_w, int root_k, int inner_k, RNG* brng) {
        std::vector<State> beam;
        beam.push_back(start_st);
        int depth = 0;

        while (!beam.empty()) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= deadline_sec) break;
            if (global_best_vol.load(std::memory_order_relaxed) >= inst.vol_ub) break;

            int k_use = (depth == 0) ? root_k : inner_k;
            std::vector<State> next_beam;
            next_beam.reserve(beam.size() * size_t(k_use));
            std::unordered_set<uint64_t> seen_children;
            seen_children.reserve(beam.size() * size_t(k_use) * 2 + 16);

            for (auto& st : beam) {
                el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el >= deadline_sec) break;

                int ei = -1;
                lt.build(inst, st.rem);
                while (!st.spaces.empty()) {
                    int cand_ei = select_anchor_ems(inst, st.spaces, sp.anchor_mode);
                    rank_candidates_for_ems(inst, blocks, block_order, st, st.spaces[size_t(cand_ei)],
                                            lt, sp, k_use, true, cands, scratch, brng);
                    if (!cands.empty()) {
                        ei = cand_ei;
                        break;
                    }
                    st.spaces.erase(st.spaces.begin() + cand_ei);
                }
                if (ei < 0) continue;

                EMS e = st.spaces[size_t(ei)];
                std::vector<ScoredCand> branch_cands = cands;
                for (const auto& sc : branch_cands) {
                    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (el >= deadline_sec) break;

                    State child = st;
                    apply_placement(inst, blocks, child, e, sc.bid, sp.do_coplanar_merge);
                    uint64_t sh = hash_state_rem(child, inst.n_types);
                    if (seen_children.find(sh) != seen_children.end()) continue;
                    seen_children.insert(sh);

                    State fin = greedy_playout(inst, blocks, block_order, child, sp, lt, cands, scratch, nullptr);
                    local_nodes++;
                    child.playout_vol = fin.packed_vol;
                    update_best(std::move(fin));
                    if (global_best_vol.load(std::memory_order_relaxed) >= inst.vol_ub) break;

                    if (!child.spaces.empty() && child.packed_vol < inst.vol_ub) {
                        next_beam.push_back(std::move(child));
                    }
                }
                if (global_best_vol.load(std::memory_order_relaxed) >= inst.vol_ub) break;
            }

            if (next_beam.empty()) break;
            std::sort(next_beam.begin(), next_beam.end(), [](const State& a, const State& b) {
                if (a.playout_vol != b.playout_vol) return a.playout_vol > b.playout_vol;
                return a.packed_vol > b.packed_vol;
            });
            if (int(next_beam.size()) > beam_w) next_beam.resize(size_t(beam_w));
            beam.swap(next_beam);
            depth++;
        }
    };

    // Phase 1: Fast multi-profile deterministic playouts + wide-root lookahead beam search
    for (int round = 0; round < 6; ++round) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (round > 0 && el >= deadline_sec * 0.65) break;
        if (global_best_vol.load(std::memory_order_relaxed) >= inst.vol_ub) return;

        ScorerParams sp = base_sp;
        sp.vol_mode = vol_cycle[(round + island_id) % 6];
        sp.loss_pow = loss_cycle[(round + island_id) % 6];
        sp.beta_cs = cs_cycle[(round + island_id) % 6];
        sp.anchor_mode = (round % 2 == 0) ? base_sp.anchor_mode : (1 - (base_sp.anchor_mode % 2));
        sp.noise_eps = 0.0;

        {
            State fin = greedy_playout(inst, blocks, block_order, make_root_state(inst), sp, lt, cands, scratch);
            local_nodes++;
            update_best(std::move(fin));
            if (global_best_vol.load(std::memory_order_relaxed) >= inst.vol_ub) return;
        }

        // Wide root fan-out (10..16 diverse blocks) + progressive beam width
        int bw = (round == 0) ? 4 : (round == 1 ? 6 : 8);
        int rk = (round == 0) ? 12 : 16;
        int ik = (round == 0) ? 4 : 5;
        run_beam_from(make_root_state(inst), sp, bw, rk, ik, nullptr);
    }

    // Phase 2: Prefix-Truncation Beam LNS & Perturbed Wide-Root Lookahead Beam Search!
    int lns_iter = 0;
    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= deadline_sec) break;
        if (global_best_vol.load(std::memory_order_relaxed) >= inst.vol_ub) break;

        ScorerParams sp = base_sp;
        sp.vol_mode = vol_cycle[(lns_iter + island_id) % 6];
        sp.loss_pow = loss_cycle[(lns_iter + island_id) % 6];
        sp.beta_cs = 0.3 + 1.1 * rng.next_double();
        sp.anchor_mode = int(lns_iter % 2);
        sp.noise_eps = 0.14 + 0.24 * rng.next_double();

        if ((lns_iter & 1) == 0 && local_best.placed.size() >= 3) {
            // Prefix-Truncation Beam LNS: replay first `cut` blocks of local_best, then beam-repack suffix!
            int k_placed = int(local_best.placed.size());
            int cut = 1 + rng.next_int(std::max(1, k_placed - 2));
            State prefix = make_root_state(inst);
            bool ok = true;
            for (int i = 0; i < cut; ++i) {
                const auto& pr = local_best.placed[size_t(i)];
                // Find an EMS matching pr's placement (or directly replay placement via exact coordinates)
                int match_ei = -1;
                for (int ei = 0; ei < int(prefix.spaces.size()); ++ei) {
                    const auto& e = prefix.spaces[size_t(ei)];
                    const Block& b = blocks[size_t(pr.block_id)];
                    int px, py, pz;
                    choose_placement_origin(inst, e, b, px, py, pz);
                    if (px == pr.x && py == pr.y && pz == pr.z && block_fits(b, e, prefix)) {
                        match_ei = ei;
                        break;
                    }
                }
                if (match_ei < 0) { ok = false; break; }
                EMS em = prefix.spaces[size_t(match_ei)];
                apply_placement(inst, blocks, prefix, em, pr.block_id, sp.do_coplanar_merge);
            }
            if (ok && !prefix.spaces.empty()) {
                run_beam_from(prefix, sp, 4, 8, 4, &rng);
            } else {
                run_beam_from(make_root_state(inst), sp, 4, 12, 4, &rng);
            }
        } else {
            // Perturbed Wide-Root Lookahead Beam Search
            run_beam_from(make_root_state(inst), sp, 4, 14, 4, &rng);
        }
        lns_iter++;
    }
}

// Arm 4: Full BW-3DCLP-PRISM (1T or Cooperative Multi-Island OpenMP)
static SolveResult solve_prism(const Instance& inst, double budget_sec, int threads) {
    auto t0 = std::chrono::steady_clock::now();
    threads = std::max(1, threads);

    struct IslandCfg {
        bool general;
        double min_fill;
        double min_top;
        int max_blocks;
        ScorerParams sp;
    };

    const IslandCfg cfgs[8] = {
        {true,  0.96, 0.85, 3200, {1, 4, 0.8, 0, true, true, 0.0}}, // Island 0: Balanced General VCS+VLoss (vol^0.75)
        {true,  0.97, 0.88, 3200, {2, 4, 0.8, 0, true, true, 0.0}}, // Island 1: Volume-Weighted General VCS+VLoss (vol^1.0)
        {false, 1.00, 1.00, 3200, {1, 4, 1.0, 0, true, true, 0.0}}, // Island 2: Pure Simple Blocks (Deepest Beam!)
        {true,  0.96, 0.84, 3400, {0, 6, 1.0, 0, true, true, 0.0}}, // Island 3: Strong VLoss Wall-Builder (vol^0.5)
        {true,  0.98, 0.90, 3200, {1, 6, 1.2, 1, true, true, 0.0}}, // Island 4: Floor-Up Layering + Heavy VLoss
        {false, 1.00, 1.00, 3200, {2, 4, 0.8, 1, true, true, 0.0}}, // Island 5: Pure Simple Floor-Up
        {true,  0.95, 0.80, 3400, {2, 3, 1.4, 0, true, true, 0.0}}, // Island 6: High Surface-Contact Interlocking
        {true,  0.97, 0.86, 3200, {1, 4, 0.8, 2, true, true, 0.0}}, // Island 7: Deepest-Bottom-Left General Beam
    };

    int n_islands = std::min(threads, 8);
    const size_t n_isl = static_cast<size_t>(n_islands);
    std::vector<std::vector<Block>> island_blocks(n_isl);
    std::vector<State> island_best(n_isl);
    std::vector<int64_t> island_nodes(n_isl, 0);
    std::atomic<int64_t> global_best_vol{0};

    #pragma omp parallel for num_threads(n_islands) schedule(static, 1)
    for (int id = 0; id < n_islands; ++id) {
        const auto& c = cfgs[id];
        island_blocks[size_t(id)] = generate_blocks(inst, true, c.general, c.min_fill, c.min_top, c.max_blocks);
        const auto& blks = island_blocks[size_t(id)];
        std::vector<int> order(blks.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (blks[size_t(a)].vol != blks[size_t(b)].vol) return blks[size_t(a)].vol > blks[size_t(b)].vol;
            return blks[size_t(a)].fill > blks[size_t(b)].fill;
        });
        island_best[size_t(id)].packed_vol = -1;
        run_bsg_island(inst, blks, order, c.sp, budget_sec, t0, global_best_vol,
                       island_best[size_t(id)], island_nodes[size_t(id)], id);
    }

    int best_id = 0;
    int64_t tot_nodes = 0;
    int64_t tot_blocks = 0;
    for (int id = 0; id < n_islands; ++id) {
        tot_nodes += island_nodes[size_t(id)];
        tot_blocks += int64_t(island_blocks[size_t(id)].size());
        if (island_best[size_t(id)].packed_vol > island_best[size_t(best_id)].packed_vol) {
            best_id = id;
        }
    }

    SolveResult res;
    res.best_vol = island_best[size_t(best_id)].packed_vol;
    res.nodes_evaluated = tot_nodes;
    res.blocks_generated = tot_blocks;
    for (const auto& pr : island_best[size_t(best_id)].placed) {
        unpack_block_recursive(inst, island_blocks[size_t(best_id)], pr.block_id, pr.x, pr.y, pr.z, res.boxes);
    }
    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

static int64_t internal_verify(const Instance& inst, const std::vector<PlacedBox>& boxes) {
    std::array<int, MAX_TYPES> used{};
    int64_t vol = 0;
    for (const auto& b : boxes) {
        if (b.t < 0 || b.t >= inst.n_types) return -1;
        if (b.x < 0 || b.y < 0 || b.z < 0 ||
            b.x + b.dx > inst.L || b.y + b.dy > inst.W || b.z + b.dz > inst.H) return -2;
        bool ok_o = false;
        for (const auto& o : inst.orients) {
            if (o.type == b.t && o.dx == b.dx && o.dy == b.dy && o.dz == b.dz) { ok_o = true; break; }
        }
        if (!ok_o) return -3;
        used[size_t(b.t)]++;
        if (used[size_t(b.t)] > inst.types[size_t(b.t)].qty) return -4;
        vol += int64_t(b.dx) * b.dy * b.dz;
    }
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto& a = boxes[i];
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            const auto& b = boxes[j];
            if (a.x < b.x + b.dx && b.x < a.x + a.dx &&
                a.y < b.y + b.dy && b.y < a.y + a.dy &&
                a.z < b.z + b.dz && b.z < a.z + a.dz) return -5;
        }
    }
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto& a = boxes[i];
        if (a.z == 0) continue;
        int64_t need = int64_t(a.dx) * a.dy;
        int64_t supp = 0;
        for (size_t j = 0; j < boxes.size(); ++j) {
            const auto& b = boxes[j];
            if (b.z + b.dz != a.z) continue;
            int ox = std::min(a.x + a.dx, b.x + b.dx) - std::max(a.x, b.x);
            if (ox <= 0) continue;
            int oy = std::min(a.y + a.dy, b.y + b.dy) - std::max(a.y, b.y);
            if (oy > 0) supp += int64_t(ox) * oy;
        }
        if (supp != need) return -6;
    }
    return vol;
}

static int run_self_test() {
    Instance inst;
    inst.L = 6; inst.W = 4; inst.H = 4;
    inst.cont_vol = 96;
    inst.n_types = 2;
    inst.types = {
        {3, 0, 4, 0, 2, 1, 2, 24},
        {6, 0, 2, 0, 2, 1, 2, 24},
    };
    inst.orients = {
        {0, 3, 4, 2, 24}, {0, 4, 3, 2, 24},
        {1, 6, 2, 2, 24}, {1, 2, 6, 2, 24},
    };
    inst.total_box_vol = 96;
    inst.vol_ub = 96;
    precompute_axis_dims(inst);

    auto res = solve_prism(inst, 0.2, 1);
    int64_t vchk = internal_verify(inst, res.boxes);
    if (vchk != 96 || res.best_vol != 96) {
        std::cerr << "SELF_TEST FAIL (straddle 100%): best=" << res.best_vol << " chk=" << vchk << "\n";
        return 1;
    }

    RNG rng(1337);
    int64_t total_boxes_checked = 0;
    for (int tr = 0; tr < 50; ++tr) {
        Instance r;
        r.L = 40; r.W = 30; r.H = 25;
        r.cont_vol = int64_t(r.L) * r.W * r.H;
        r.n_types = 4;
        r.types.resize(4);
        r.total_box_vol = 0;
        for (int t = 0; t < 4; ++t) {
            int l = 6 + rng.next_int(12);
            int w = 5 + rng.next_int(10);
            int h = 4 + rng.next_int(8);
            int fl = rng.next_int(2), fw = rng.next_int(2), fh = 1;
            int q = 3 + rng.next_int(6);
            r.types[size_t(t)] = {l, fl, w, fw, h, fh, q, int64_t(l) * w * h};
            r.total_box_vol += int64_t(l) * w * h * q;
            auto add_o = [&](int dx, int dy, int dz) {
                if (dx > r.L || dy > r.W || dz > r.H) return;
                for (const auto& o : r.orients)
                    if (o.type == t && o.dx == dx && o.dy == dy && o.dz == dz) return;
                r.orients.push_back({t, dx, dy, dz, int64_t(l) * w * h});
            };
            if (fl) { add_o(w, h, l); add_o(h, w, l); }
            if (fw) { add_o(l, h, w); add_o(h, l, w); }
            if (fh) { add_o(l, w, h); add_o(w, l, h); }
        }
        r.vol_ub = std::min(r.cont_vol, r.total_box_vol);
        precompute_axis_dims(r);
        auto rr = solve_prism(r, 0.02, 1);
        int64_t vc = internal_verify(r, rr.boxes);
        if (vc != rr.best_vol) {
            std::cerr << "SELF_TEST FAIL (trial " << tr << "): best=" << rr.best_vol << " chk=" << vc << "\n";
            return 1;
        }
        total_boxes_checked += int64_t(rr.boxes.size());
    }

    std::cout << "SELF_TEST PASS: straddle_100pct_opt=96/96 random_50_trials_boxes=" << total_boxes_checked
              << " support_violations=0 overlap_violations=0 max_drift=0\n";
    return 0;
}

static void write_cert_json(const std::string& path, const Instance& inst, const SolveResult& res) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"L\": " << inst.L << ", \"W\": " << inst.W << ", \"H\": " << inst.H << ",\n";
    out << "  \"container_vol\": " << inst.cont_vol << ",\n";
    out << "  \"packed_vol\": " << res.best_vol << ",\n";
    out << "  \"n_boxes\": " << res.boxes.size() << ",\n";
    out << "  \"placements\": [\n";
    for (size_t i = 0; i < res.boxes.size(); ++i) {
        const auto& b = res.boxes[i];
        out << "    [" << b.t << "," << b.x << "," << b.y << "," << b.z << ","
            << b.dx << "," << b.dy << "," << b.dz << "]" << (i + 1 < res.boxes.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
}

} // namespace clp3d

int main(int argc, char** argv) {
    using namespace clp3d;
    std::string input_path;
    std::string cert_path;
    std::string mode = "prism";
    double time_sec = 0.5;
    int threads = 1;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") return run_self_test();
        else if (a == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (a == "--cert" && i + 1 < argc) cert_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_sec = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }
    if (input_path.empty()) {
        std::cerr << "Usage: bw_clp3d_prism --self-test | --input FILE [--mode dbl|simple|multistart|prism] [--time S] [--threads T] [--seed S] [--cert OUT.json]\n";
        return 2;
    }

    Instance inst = parse_instance(input_path);
    SolveResult res;
    if (mode == "dbl") res = solve_single_box_dbl(inst, time_sec);
    else if (mode == "simple") res = solve_simple_block_greedy(inst, time_sec);
    else if (mode == "multistart") res = solve_general_multistart(inst, time_sec, seed);
    else if (mode == "prism") res = solve_prism(inst, time_sec, threads);
    else {
        std::cerr << "Unknown --mode " << mode << "\n";
        return 2;
    }

    if (!cert_path.empty()) write_cert_json(cert_path, inst, res);

    double util = 100.0 * double(res.best_vol) / double(inst.cont_vol);
    double ub_pct = 100.0 * double(inst.vol_ub) / double(inst.cont_vol);
    int blind_opt = (res.best_vol == inst.vol_ub) ? 1 : 0;
    std::printf(
        "RESULT mode=%s packed_vol=%lld cont_vol=%lld vol_ub=%lld util_pct=%.6f ub_pct=%.6f blind_opt=%d n_boxes=%zu nodes=%lld blocks=%lld elapsed=%.4f\n",
        mode.c_str(),
        (long long)res.best_vol,
        (long long)inst.cont_vol,
        (long long)inst.vol_ub,
        util,
        ub_pct,
        blind_opt,
        res.boxes.size(),
        (long long)res.nodes_evaluated,
        (long long)res.blocks_generated,
        res.elapsed_sec
    );
    return 0;
}
