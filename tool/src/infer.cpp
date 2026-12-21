// Orthogroups at the root of the species set.
//
// Distances are expressed on a root scale: for proteins a (species A) and b (species B),
// u = dist(a,b) / (h_A + h_B), where h is the root-to-tip length in a species tree inferred
// from reciprocal best hits. After division by the family's own evolutionary rate, values
// near or below one mean divergence after the root and larger values an older duplication.
// Clusters grow by rounds of mutual-best merges under average linkage; the acceptance
// threshold is relaxed when keeping two clusters apart would imply many gene losses.
#include <algorithm>
#include <cmath>
#include <numeric>

#include "common.h"

namespace {

struct SpeciesTree {
    int n = 0;                             // leaves are 0..n-1
    int root = -1;
    std::vector<int> left, right;          // -1 for leaves
    std::vector<int> order;                // children before parents
    std::vector<double> height;            // root-to-tip length of each leaf
    std::vector<double> weight;            // leaf share of total tree length, sums to one
    std::vector<double> dist;              // n x n median ortholog distance
};

const double MIN_LEN = 0.01;

std::vector<double> species_distances(const Dataset& d, const HitTable& h, std::vector<u32>& best) {
    const u32 n = d.n(), S = (u32)d.species.size();
    best.assign((size_t)n * S, ~0u);  // index of best hit per species
    parallel_for(n, 512, [&](int, size_t b, size_t e) {
        for (size_t i = b; i < e; ++i)
            for (u64 k = h.off[i]; k < h.off[i + 1]; ++k) {
                u32& x = best[i * S + d.sp[h.hit[k].t]];
                if (x == ~0u || h.hit[k].bits > h.hit[h.off[i] + x].bits) x = (u32)(k - h.off[i]);
            }
    });
    std::vector<std::vector<u32>> genes(S);
    for (u32 i = 0; i < n; ++i) genes[d.sp[i]].push_back(i);
    std::vector<double> D((size_t)S * S, -1.0);
    parallel_for((size_t)S * S, 1, [&](int, size_t b, size_t e) {
        std::vector<float> v;
        for (size_t c = b; c < e; ++c) {
            const u32 A = c / S, B = c % S;
            if (A >= B) continue;
            v.clear();
            for (u32 a : genes[A]) {
                u32 x = best[(size_t)a * S + B];
                if (x == ~0u) continue;
                const Hit& t = h.hit[h.off[a] + x];
                u32 y = best[(size_t)t.t * S + A];
                if (y != ~0u && h.hit[h.off[t.t] + y].t == a && t.cov > 0.5) v.push_back(t.dist);
            }
            if (v.size() < 5) continue;
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            D[c] = std::max(MIN_LEN, (double)v[v.size() / 2]);
        }
    });
    double mx = 0;
    for (double x : D) mx = std::max(mx, x);
    if (mx <= 0) mx = 1;
    for (u32 A = 0; A < S; ++A)
        for (u32 B = 0; B < S; ++B) {
            if (A == B) D[A * S + B] = 0;
            else if (A < B) {
                double& x = D[A * S + B];
                if (x < 0) x = mx;
                D[B * S + A] = x;
            }
        }
    return D;
}

// Neighbour joining followed by rooting where the variance of root-to-tip lengths is least.
SpeciesTree species_tree(int S, const std::vector<double>& D) {
    SpeciesTree T;
    T.n = S;
    T.dist = D;
    T.left.assign(S, -1);
    T.right.assign(S, -1);
    if (S == 1) {
        T.root = 0;
        T.order = {0};
        T.height = {0.5};
        T.weight = {1.0};
        return T;
    }
    struct Edge {
        int a, b;
        double len;
    };
    std::vector<Edge> edges;
    std::vector<std::vector<double>> M(S, std::vector<double>(S));
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j) M[i][j] = D[(size_t)i * S + j];
    std::vector<int> act(S);
    std::iota(act.begin(), act.end(), 0);
    int nodes = S;
    while (act.size() > 2) {
        const int m = (int)act.size();
        std::vector<double> r(m, 0);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) r[i] += M[act[i]][act[j]];
        double bq = 1e300;
        int bi = 0, bj = 1;
        for (int i = 0; i < m; ++i)
            for (int j = i + 1; j < m; ++j) {
                double q = (m - 2) * M[act[i]][act[j]] - r[i] - r[j];
                if (q < bq - 1e-12) bq = q, bi = i, bj = j;
            }
        const int a = act[bi], b = act[bj], v = nodes++;
        const double ab = M[a][b];
        double la = 0.5 * ab + (r[bi] - r[bj]) / (2 * (m - 2));
        la = std::min(ab, std::max(0.0, la));
        edges.push_back({a, v, la});
        edges.push_back({b, v, ab - la});
        for (auto& row : M) row.push_back(0);
        M.emplace_back(nodes, 0.0);
        for (int k : act)
            if (k != a && k != b) M[v][k] = M[k][v] = std::max(0.0, 0.5 * (M[a][k] + M[b][k] - ab));
        act.erase(act.begin() + bj);
        act[bi] = v;
    }
    edges.push_back({act[0], act[1], M[act[0]][act[1]]});
    std::vector<std::vector<std::pair<int, double>>> adj(nodes);
    for (auto& e : edges) adj[e.a].push_back({e.b, e.len}), adj[e.b].push_back({e.a, e.len});
    // Leaf depths seen from a starting node without crossing back to `from`.
    std::vector<std::pair<int, double>> leaves;
    std::function<void(int, int, double)> collect = [&](int v, int from, double x) {
        if (v < S) leaves.push_back({v, x});
        for (auto& p : adj[v])
            if (p.first != from) collect(p.first, v, x + p.second);
    };
    double best = 1e300, cut = 0;
    int be = 0;
    for (int k = 0; k < (int)edges.size(); ++k) {
        auto& e = edges[k];
        leaves.clear();
        collect(e.a, e.b, 0);
        const size_t na = leaves.size();
        collect(e.b, e.a, 0);
        const size_t N = leaves.size(), nb = N - na;
        double ma = 0, mb = 0;
        for (size_t i = 0; i < N; ++i) (i < na ? ma : mb) += leaves[i].second;
        ma /= na, mb /= nb;
        // Balance the mean depth of both sides, constrained to this edge.
        double x = std::min(e.len, std::max(0.0, 0.5 * (mb - ma + e.len)));
        const double mean = (na * (ma + x) + nb * (mb + e.len - x)) / N;
        double var = 0;
        for (size_t i = 0; i < N; ++i) {
            double y = leaves[i].second + (i < na ? x : e.len - x) - mean;
            var += y * y;
        }
        if (var < best - 1e-12) best = var, be = k, cut = x;
    }
    T.left.resize(nodes + 1, -1);
    T.right.resize(nodes + 1, -1);
    T.root = nodes;
    std::function<void(int, int)> orient = [&](int v, int from) {
        for (auto& p : adj[v])
            if (p.first != from) {
                (T.left[v] < 0 ? T.left[v] : T.right[v]) = p.first;
                orient(p.first, v);
            }
        T.order.push_back(v);
    };
    const Edge e = edges[be];
    T.left[T.root] = e.a;
    T.right[T.root] = e.b;
    orient(e.a, e.b);
    orient(e.b, e.a);
    T.order.push_back(T.root);
    T.height.assign(S, 0);
    leaves.clear();
    collect(e.a, e.b, cut);
    collect(e.b, e.a, e.len - cut);
    for (auto& p : leaves) T.height[p.first] = std::max(MIN_LEN / 2, p.second);
    // Each branch length is shared equally by the leaves below it.
    std::vector<double> above(nodes + 1, 0);
    for (auto& x : edges) above[T.left[x.b] == x.a || T.right[x.b] == x.a ? x.a : x.b] = x.len;
    above[e.a] = cut, above[e.b] = e.len - cut;
    std::vector<int> below(nodes + 1, 0);
    std::vector<double> acc(nodes + 1, 0);
    for (int v : T.order) below[v] = v < S ? 1 : below[T.left[v]] + below[T.right[v]];
    T.weight.assign(S, 0);
    double total = 0;
    for (int k = (int)T.order.size() - 1; k >= 0; --k) {
        const int v = T.order[k];
        if (v != T.root) acc[v] += std::max(MIN_LEN / 4, above[v]) / below[v];
        if (v < S) total += T.weight[v] = acc[v];
        else acc[T.left[v]] = acc[T.right[v]] = acc[v];
    }
    for (double& w : T.weight) w /= total;
    return T;
}

struct Link {  // evidence between two clusters
    u32 to;
    u32 n;       // aligned pairs
    float u;     // sum of root-scaled distances
    float v;     // sum of cross-species distances
    float w;     // sum of the matching species distances
};

struct Cluster {
    u32 size = 1;
    double rate = 1;    // mean per-gene rate
    double v = 0;       // internal cross-species distances
    double w = 0;       // matching species distances
};

}  // namespace

std::vector<u32> infer_groups(const Dataset& d, const HitTable& h, std::vector<double>& weight, bool verbose) {
    const u32 n = d.n();
    const int S = (int)d.species.size();
    std::vector<u32> best;
    SpeciesTree T = species_tree(S, species_distances(d, h, best));
    weight = T.weight;
    double mean_h = 0;
    for (double x : T.height) mean_h += x / S;
    // Between nearly identical genomes, small alignment differences would dominate the root
    // scale, so the tree is stretched to a minimum depth.
    const double floor_h = 0.05;
    if (mean_h < floor_h) {
        const double f = floor_h / mean_h;
        for (double& x : T.height) x *= f;
        for (double& x : T.dist) x *= f;
        mean_h = floor_h;
    }
    if (verbose) {
        for (int i = 0; i < S; ++i) {
            fprintf(stderr, "  %s height %.3f weight %.3f |", d.species[i].c_str(), T.height[i], T.weight[i]);
            for (int j = 0; j < S; ++j) fprintf(stderr, " %.3f", T.dist[(size_t)i * S + j]);
            fprintf(stderr, "\n");
        }
        std::function<std::string(int)> nwk = [&](int v) -> std::string {
            return T.left[v] < 0 ? std::to_string(v) : "(" + nwk(T.left[v]) + "," + nwk(T.right[v]) + ")";
        };
        fprintf(stderr, "  species tree %s\n", nwk(T.root).c_str());
    }
    const double cov_pow = g_par.get("COVPOW", 0.25), miss_d = g_par.get("MISSD", 1.5);
    const double tau0 = g_par.get("TAU0", 0.15), tau1 = g_par.get("TAU1", 0.70);
    const double rate_w = g_par.get("RATEW", 0.5), max_u = g_par.get("MAXU", 4.0);
    // Undetected pairs are at least as far apart as the detection limit, and count as
    // clearly more distant than the family's own orthologs.
    const double miss_u = miss_d / (2 * mean_h), miss_z = g_par.get("MISSZ", 2.5);

    auto pair_dist = [&](const Hit& x) { return x.dist - cov_pow * log(std::min(1.0f, std::max(0.05f, x.cov))); };
    auto species_len = [&](u32 A, u32 B) { return A == B ? 2 * T.height[A] : std::max(MIN_LEN, T.dist[(size_t)A * S + B]); };

    const double rate_q = g_par.get("RATEQ", 0.2), rate_shrink = g_par.get("RATES", 1);
    // Ratios between close species are mostly noise, so both terms are smoothed.
    const double smooth = g_par.get("SMOOTH", 0.25) * mean_h;
    // Per-gene rate: a low quantile of ortholog distance over species distance, shrunk to
    // one. A median would be inflated for proteins whose orthologs are partly lost, because
    // their best hits in those species are paralogs.
    std::vector<Cluster> cl(n);
    std::vector<std::vector<Link>> link(n);
    parallel_for(n, 256, [&](int, size_t b, size_t e) {
        std::vector<double> rec, any;
        for (size_t i = b; i < e; ++i) {
            rec.clear(), any.clear();
            for (int B = 0; B < S; ++B) {
                const u32 x = best[i * S + B];
                if (B == (int)d.sp[i] || x == ~0u) continue;
                const Hit& t = h.hit[h.off[i] + x];
                const double r = log((pair_dist(t) + smooth) / (species_len(d.sp[i], B) + smooth));
                any.push_back(r);
                const u32 y = best[(size_t)t.t * S + d.sp[i]];
                if (y != ~0u && h.hit[h.off[t.t] + y].t == i) rec.push_back(r);
            }
            std::vector<double>& use = rec.size() * 2 >= any.size() ? rec : any;
            if (!use.empty()) {
                std::sort(use.begin(), use.end());
                const double low = use[(size_t)((use.size() - 1) * rate_q)];
                cl[i].rate = exp(low * use.size() / (use.size() + rate_shrink));
            }
            for (u64 k = h.off[i]; k < h.off[i + 1]; ++k) {
                const Hit& x = h.hit[k];
                const double dist = pair_dist(x), u = dist / (T.height[d.sp[i]] + T.height[d.sp[x.t]]);
                if (u > max_u) continue;
                const bool cross = d.sp[i] != d.sp[x.t];
                link[i].push_back({x.t, 1, (float)u, cross ? (float)dist : 0.0f, cross ? (float)species_len(d.sp[i], d.sp[x.t]) : 0.0f});
            }
        }
    });
    std::vector<u32>().swap(best);

    // Species content as bit sets. Keeping two clusters apart implies that every species
    // outside their intersection lost at least one copy; `shared` weighs the intersection.
    const int words = (S + 63) / 64;
    std::vector<u64> has((size_t)n * words, 0);
    for (u32 i = 0; i < n; ++i) has[(size_t)i * words + d.sp[i] / 64] |= (u64)1 << (d.sp[i] % 64);
    auto shared = [&](u32 i, u32 j) {
        double w = 0;
        for (int q = 0; q < words; ++q)
            for (u64 x = has[(size_t)i * words + q] & has[(size_t)j * words + q]; x; x &= x - 1) w += T.weight[q * 64 + __builtin_ctzll(x)];
        return w;
    };
    // The per-gene estimate counts like `rate_w` root-spanning pairs of internal evidence.
    const double rate_len = rate_w * 2 * mean_h;
    auto rate_of = [&](const Cluster& c) { return (rate_len * c.rate + c.v) / (rate_len + c.w); };
    // Merge cost of cluster i with link x; negative values are acceptable.
    auto cost = [&](u32 i, const Link& x) {
        const Cluster &a = cl[i], &c = cl[x.to];
        const double pairs = (double)a.size * c.size, ra = rate_of(a), rc = rate_of(c), r = sqrt(ra * rc);
        const double u = (x.u + (pairs - x.n) * std::max(miss_u, miss_z * r)) / pairs;
        const double z = log(std::max(1e-3, u / r)) - tau0;
        return z > tau1 ? z : z - tau1 * (1 - shared(i, x.to));
    };
    std::vector<u32> parent(n), target(n, ~0u), active(n), mark(n, 0);
    std::vector<double> score(n, 0);
    std::iota(parent.begin(), parent.end(), 0);
    std::iota(active.begin(), active.end(), 0);
    auto offer = [&](u32 i, const Link& x) {
        const double z = cost(i, x);
        if (z <= 0 && (z < score[i] - 1e-9 || (z < score[i] + 1e-9 && x.to < target[i]))) score[i] = std::min(score[i], z), target[i] = x.to;
    };
    auto rescan = [&](u32 i) {
        target[i] = ~0u, score[i] = 1e-9;
        for (const Link& x : link[i]) offer(i, x);
    };
    auto combine = [](std::vector<Link>& L, size_t from) {  // sums links to the same cluster
        std::sort(L.begin() + from, L.end(), [](const Link& a, const Link& b) {
            if (a.to != b.to) return a.to < b.to;
            if (a.u != b.u) return a.u < b.u;
            return a.v < b.v;
        });
        size_t w = from;
        for (size_t r = from; r < L.size(); ++r) {
            if (w > from && L[w - 1].to == L[r].to) {
                L[w - 1].n += L[r].n, L[w - 1].w += L[r].w;
                L[w - 1].u += L[r].u, L[w - 1].v += L[r].v;
            } else L[w++] = L[r];
        }
        L.resize(w);
    };
    parallel_for(n, 256, [&](int, size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) rescan(i);
    });
    std::vector<u32> pending = active;  // clusters whose choice changed since the last round
    std::vector<std::pair<u32, u32>> merge;
    std::vector<u32> near;
    u32 round = 0;
    for (;;) {
        // Mutual best pairs merge into the smaller index.
        merge.clear();
        for (u32 i : pending) {
            const u32 j = target[i];
            if (parent[i] != i || j == ~0u || target[j] != i) continue;
            merge.push_back({std::min(i, j), std::max(i, j)});
        }
        std::sort(merge.begin(), merge.end());
        merge.erase(std::unique(merge.begin(), merge.end()), merge.end());
        if (merge.empty()) {
            // Near ties can block mutual choices; join the single best remaining pair.
            u32 bi = ~0u;
            size_t w = 0;
            for (u32 i : active)
                if (parent[i] == i) {
                    active[w++] = i;
                    if (target[i] != ~0u && (bi == ~0u || score[i] < score[bi])) bi = i;
                }
            active.resize(w);
            if (bi == ~0u) break;
            merge.push_back({std::min(bi, target[bi]), std::max(bi, target[bi])});
        }
        ++round;
        for (auto& p : merge) parent[p.second] = p.first;
        // Pool the statistics of each pair, then its relabelled links.
        parallel_for(merge.size(), 16, [&](int, size_t b, size_t e) {
            for (size_t k = b; k < e; ++k) {
                const u32 i = merge[k].first, j = merge[k].second;
                for (const Link& x : link[i])
                    if (x.to == j) cl[i].v += x.v, cl[i].w += x.w;
                const double w = cl[i].size, w2 = cl[j].size;
                cl[i].rate = (cl[i].rate * w + cl[j].rate * w2) / (w + w2);
                cl[i].size += cl[j].size;
                cl[i].v += cl[j].v, cl[i].w += cl[j].w;
                for (int q = 0; q < words; ++q) has[(size_t)i * words + q] |= has[(size_t)j * words + q];
                auto& L = link[i];
                L.insert(L.end(), link[j].begin(), link[j].end());
                std::vector<Link>().swap(link[j]);
                size_t t = 0;
                for (Link& x : L) {
                    x.to = parent[x.to];
                    if (x.to != i) L[t++] = x;
                }
                L.resize(t);
                combine(L, 0);
            }
        });
        parallel_for(merge.size(), 16, [&](int, size_t b, size_t e) {
            for (size_t k = b; k < e; ++k) rescan(merge[k].first);
        });
        near.clear();
        for (auto& p : merge) mark[p.first] = 2 * round + 1;
        for (auto& p : merge)
            for (const Link& x : link[p.first])
                if (mark[x.to] < 2 * round) mark[x.to] = 2 * round, near.push_back(x.to);
        // Neighbours only need their links to merged clusters updated.
        parallel_for(near.size(), 32, [&](int, size_t b, size_t e) {
            std::vector<Link> moved;
            for (size_t k = b; k < e; ++k) {
                const u32 i = near[k];
                auto& L = link[i];
                moved.clear();
                size_t w = 0;
                for (Link& x : L) {
                    const u32 p = parent[x.to];
                    if (mark[p] == 2 * round + 1) moved.push_back(x), moved.back().to = p;
                    else L[w++] = x;
                }
                L.resize(w);
                combine(moved, 0);
                L.insert(L.end(), moved.begin(), moved.end());
                if (target[i] != ~0u && mark[parent[target[i]]] == 2 * round + 1) rescan(i);
                else {
                    if (target[i] == ~0u) score[i] = 1e-9;
                    for (const Link& x : moved) offer(i, x);
                }
            }
        });
        pending.swap(near);
        for (auto& p : merge) pending.push_back(p.first);
    }
    if (verbose) fprintf(stderr, "  %u merge rounds, %zu groups\n", round, active.size());
    std::vector<u32> out(n);
    for (u32 i = 0; i < n; ++i) {
        u32 x = i;
        while (parent[x] != x) x = parent[x];
        out[i] = x;
    }
    return out;
}
