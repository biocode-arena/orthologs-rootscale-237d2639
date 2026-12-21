// Homology candidate detection: spaced seeds over a reduced alphabet, two seed matches on
// nearby diagonals of one target, then ungapped rescoring.
#include <algorithm>
#include <cstring>

#include "common.h"

static const char* const GROUPS[] = {"AST", "RK", "ND", "EQ", "C", "G", "H", "IV", "LM", "FY", "W", "P"};
static const char* const SHAPES[] = {
    "1110100110001", "11001000101011", "101011000010011", "1100010110100001",
    "11010010001000101", "1010001100100111",
};

#ifndef POS_BITS
#define POS_BITS 14  // smaller values are used to test position wrap-around
#endif
enum { POS_MASK = (1 << POS_BITS) - 1, MAX_BLOCK_SEQS = 1 << (32 - POS_BITS) };

struct SeedShape {
    std::vector<int> at;
    int span;
};

struct Index {
    std::vector<u32> start;
    std::vector<u32> entry;  // (block sequence << POS_BITS) | (position mod 2^POS_BITS)
};

static inline u32 seed_bucket(const u8* g, const SeedShape& sh, int bits, bool& ok) {
    u64 k = 0;
    u8 bad = 0;
    for (int o : sh.at) {
        k = (k << 4) | (g[o] & 15);
        bad |= g[o];
    }
    ok = bad < 16;
    return (u32)((k * 0x9E3779B97F4A7C15ull) >> (64 - bits));
}

static void build_index(const Dataset& d, const std::vector<u8>& red, u32 s0, u32 s1, const SeedShape& sh,
                        int bits, Index& ix) {
    const size_t nb = (size_t)1 << bits;
    ix.start.assign(nb + 2, 0);
    const u64 base = d.off[s0];
    std::vector<u32> key(d.off[s1] - base, ~0u);
    for (u32 s = s0; s < s1; ++s) {
        const u8* g = red.data() + d.off[s];
        u32* k = key.data() + (d.off[s] - base);
        const int last = (int)d.len(s) - sh.span;
        for (int p = 0; p <= last; ++p) {
            bool ok;
            u32 b = seed_bucket(g + p, sh, bits, ok);
            if (ok) k[p] = b, ++ix.start[b + 2];
        }
    }
    for (size_t b = 2; b < nb + 2; ++b) ix.start[b] += ix.start[b - 1];
    ix.entry.resize(ix.start[nb + 1]);
    for (u32 s = s0; s < s1; ++s) {
        const u32* k = key.data() + (d.off[s] - base);
        const u32 len = d.len(s);
        for (u32 p = 0; p < len; ++p)
            if (k[p] != ~0u) ix.entry[ix.start[k[p] + 1]++] = ((s - s0) << POS_BITS) | (p & POS_MASK);
    }
}

struct Slot {
    u32 t;
    u16 diag[3];
    u16 cnt[3];
};

SearchOptions default_search(const Dataset& d) {
    const int nsp = (int)d.species.size();
    SearchOptions o;
    o.first_shape = 0;
    o.shapes = std::max(1, std::min<int>((int)g_par.get("SHAPES", 4), sizeof SHAPES / sizeof *SHAPES));
    // Two seed matches must lie within `window` diagonals. Chance pairs grow linearly with
    // both database size and window, so small inputs can afford a wider one.
    o.window = (int)g_par.get("DIAGW", std::max(12.0, std::min(100.0, 4e9 / (double)(d.res.size() + 1))));
    o.min_score = (int)(4 * g_par.get("UNGAP", 17));
    o.per_species = (int)g_par.get("PERSP", std::max(6, std::min(30, 500 / nsp)));
    o.total = (int)g_par.get("CAPTOTAL", 600);
    return o;
}

std::vector<std::vector<Cand>> find_candidates(const Dataset& d, const Scoring& s, const SearchOptions& opt, bool verbose) {
    const u32 n = d.n();
    u8 group[ALPHA];
    memset(group, 0xF0, sizeof group);
    const char* order = "ARNDCQEGHILKMFPSTWYV";
    for (int g = 0; g < (int)(sizeof GROUPS / sizeof *GROUPS); ++g)
        for (int a = 0; a < NAA; ++a)
            if (strchr(GROUPS[g], order[a])) group[a] = g;
    std::vector<u8> red(d.res.size() + 64, 0xF0);
    parallel_for(d.res.size(), 1 << 20, [&](int, size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) red[i] = group[d.res[i]];
    });
    const int nshape = opt.shapes;
    std::vector<SeedShape> shape(nshape);
    for (int k = 0; k < nshape; ++k) {
        for (int i = 0; SHAPES[opt.first_shape + k][i]; ++i)
            if (SHAPES[opt.first_shape + k][i] == '1') shape[k].at.push_back(i);
        shape[k].span = shape[k].at.back() + 1;
    }
    const int window = opt.window, min_ungapped = opt.min_score;
    const int per_species = opt.per_species, cap_total = opt.total;
    const size_t nq = opt.queries ? opt.queries->size() : n;
    const u64 block_res = (u64)g_par.get("BLOCKRES", 48 << 20);
    const u32 block_seq = (u32)g_par.get("BLOCKSEQ", 1 << 17);
    std::vector<std::vector<Cand>> out(n);

    for (u32 s0 = 0; s0 < n;) {
        u32 s1 = s0 + 1;
        while (s1 < n && s1 - s0 < block_seq && d.off[s1 + 1] - d.off[s0] <= block_res) ++s1;
        const u64 residues = d.off[s1] - d.off[s0];
        int bits = 14;
        while (bits < 24 && ((u64)1 << bits) < residues) ++bits;
        std::vector<Index> index(nshape);
        parallel_for(nshape, 1, [&](int, size_t b, size_t e) {
            for (size_t k = b; k < e; ++k) build_index(d, red, s0, s1, shape[k], bits, index[k]);
        });
        const u32 max_list = (u32)(g_par.get("MAXLIST", 3000) + 40.0 * (double)residues / ((u64)1 << bits));
        const u32 ns = s1 - s0;
        struct Local {
            std::vector<u16> last;
            std::vector<u32> slot_of;
            std::vector<Slot> slots;
            std::vector<Cand> tmp;
            std::vector<const u8*> ptr;
            std::vector<int> len, dg, sc;
            std::vector<u32> id;
        };
        std::vector<Local> local(g_threads);
        parallel_for(nq, 32, [&](int tid, size_t qb, size_t qe) {
            Local& L = local[tid];
            if (L.slot_of.empty()) L.slot_of.assign(ns, ~0u), L.last.resize(ns);
            for (size_t k0 = qb; k0 < qe; ++k0) {
                const u32 q = opt.queries ? (*opt.queries)[k0] : (u32)k0;
                const int m = d.len(q);
                const u8* g = red.data() + d.off[q];
                std::fill(L.last.begin(), L.last.end(), 0xFFFF);
                L.slots.clear();
                u32 keys[64], from[64], to[64];
                for (int k = 0; k < nshape; ++k) {
                    const Index& ix = index[k];
                    const int npos = m - shape[k].span + 1;
                    for (int p0 = 0; p0 < npos; p0 += 64) {
                        const int w = std::min(64, npos - p0);
                        for (int i = 0; i < w; ++i) {
                            bool ok;
                            u32 b = seed_bucket(g + p0 + i, shape[k], bits, ok);
                            keys[i] = ok ? b : ~0u;
                            if (ok) __builtin_prefetch(&ix.start[b]);
                        }
                        for (int i = 0; i < w; ++i) {
                            from[i] = to[i] = 0;
                            if (keys[i] == ~0u) continue;
                            u32 a = ix.start[keys[i]], b = ix.start[keys[i] + 1];
                            if (b - a > max_list) continue;
                            from[i] = a, to[i] = b;
                            if (a != b) __builtin_prefetch(&ix.entry[a]);
                        }
                        for (int i = 0; i < w; ++i) {
                            const u32 qp = p0 + i;
                            for (u32 e = from[i]; e < to[i]; ++e) {
                                const u32 v = ix.entry[e], t = v >> POS_BITS;
                                const u16 dg = (u16)((v - qp) & POS_MASK);
                                const u16 prev = L.last[t];
                                L.last[t] = dg;
                                if (prev == 0xFFFF || ((dg - prev + window) & POS_MASK) > 2 * window) continue;
                                u32 id = L.slot_of[t];
                                if (id == ~0u) {
                                    L.slot_of[t] = (u32)L.slots.size();
                                    L.slots.push_back(Slot{t, {dg, 0, 0}, {1, 0, 0}});
                                    continue;
                                }
                                Slot& c = L.slots[id];
                                int j = 0;
                                while (j < 3 && c.cnt[j] && c.diag[j] != dg) ++j;
                                if (j < 3) {
                                    c.diag[j] = dg;
                                    if (c.cnt[j] < 65535) ++c.cnt[j];
                                } else {
                                    int lo = c.cnt[0] <= c.cnt[1] ? 0 : 1;
                                    if (c.cnt[2] < c.cnt[lo]) lo = 2;
                                    if (--c.cnt[lo] == 0) c.diag[lo] = dg, c.cnt[lo] = 1;
                                }
                            }
                        }
                    }
                }
                L.tmp.clear();
                L.ptr.clear(), L.len.clear(), L.dg.clear(), L.id.clear();
                for (const Slot& c : L.slots) {
                    L.slot_of[c.t] = ~0u;
                    const u32 t = s0 + c.t;
                    if (t == q) continue;
                    const int tl = d.len(t);
                    for (int j = 0; j < 3; ++j) {
                        if (!c.cnt[j]) continue;
                        // Undo the modular diagonal; long proteins may have several readings.
                        for (int dg = (int)c.diag[j] - ((m >> POS_BITS) + 1) * (POS_MASK + 1); dg < tl; dg += POS_MASK + 1) {
                            if (dg <= -m) continue;
                            L.ptr.push_back(d.seq(t)), L.len.push_back(tl), L.dg.push_back(dg), L.id.push_back(t);
                        }
                    }
                }
                L.sc.resize(L.dg.size());
                score_diagonals(s, d.seq(q), m, L.ptr.data(), L.len.data(), L.dg.data(), (int)L.dg.size(), L.sc.data());
                for (size_t i = 0; i < L.dg.size();) {
                    Cand best{L.id[i], 0, 0};
                    for (; i < L.dg.size() && L.id[i] == best.t; ++i)
                        if (L.sc[i] > best.score) best.score = L.sc[i], best.diag = L.dg[i];
                    if (best.score >= min_ungapped) L.tmp.push_back(best);
                }
                std::vector<Cand>& o = out[q];
                o.insert(o.end(), L.tmp.begin(), L.tmp.end());
                if ((int)o.size() > per_species) {
                    std::sort(o.begin(), o.end(), [&](const Cand& a, const Cand& b) {
                        if (d.sp[a.t] != d.sp[b.t]) return d.sp[a.t] < d.sp[b.t];
                        return a.score != b.score ? a.score > b.score : a.t < b.t;
                    });
                    size_t w = 0;
                    int run = 0;
                    for (size_t i = 0; i < o.size(); ++i) {
                        run = i && d.sp[o[i].t] == d.sp[o[i - 1].t] ? run + 1 : 0;
                        // Position i-1 was already compared before being overwritten: w <= i.
                        if (run < per_species) L.tmp.size() <= w ? L.tmp.push_back(o[i]) : void(L.tmp[w] = o[i]), ++w;
                    }
                    o.assign(L.tmp.begin(), L.tmp.begin() + w);
                    if ((int)o.size() > cap_total) {
                        std::sort(o.begin(), o.end(), [](const Cand& a, const Cand& b) {
                            return a.score != b.score ? a.score > b.score : a.t < b.t;
                        });
                        o.resize(cap_total);
                    }
                }
                o.shrink_to_fit();
            }
        });
        if (verbose) fprintf(stderr, "  block %u-%u: %llu residues, %d bucket bits\n", s0, s1, (unsigned long long)residues, bits);
        s0 = s1;
    }
    parallel_for(n, 512, [&](int, size_t b, size_t e) {
        for (size_t i = b; i < e; ++i)
            std::sort(out[i].begin(), out[i].end(), [](const Cand& x, const Cand& y) { return x.t < y.t; });
    });
    return out;
}
