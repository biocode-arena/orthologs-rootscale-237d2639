// Second pass for diverged proteins: incomplete clusters are aligned to position-specific
// profiles of other clusters and joined when the best family is significant, clearly better
// than the runner-up, and complementary in species content.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>

#include "common.h"

namespace {

struct Task {
    u32 cluster, query;
    int diag;  // query position minus centre position
    float bits = 0, null_bits = 0, cov = 0;
};

const Hit* find_hit(const HitTable& h, u32 a, u32 b) {
    auto lo = h.hit.begin() + h.off[a], hi = h.hit.begin() + h.off[a + 1];
    auto it = std::lower_bound(lo, hi, b, [](const Hit& x, u32 v) { return x.t < v; });
    return it != hi && it->t == b ? &*it : nullptr;
}

// Weighted residue counts over the centre protein, smoothed with substitution pseudo-counts.
void build_profile(const Dataset& d, const Scoring& s, const HitTable& h, const std::vector<u32>& members,
                   u32 centre, int band, Profile& out) {
    const int m = d.len(centre);
    const u8* c = d.seq(centre);
    std::vector<const Hit*> use;
    for (u32 x : members)
        if (x != centre)
            if (const Hit* t = find_hit(h, centre, x))
                if (t->cov > 0.4) use.push_back(t);
    std::sort(use.begin(), use.end(), [](const Hit* a, const Hit* b) { return a->bits != b->bits ? a->bits > b->bits : a->t < b->t; });
    // Spread the budget over the similarity range instead of keeping only close relatives.
    const size_t cap = 24;
    if (use.size() > cap) {
        std::vector<const Hit*> pick;
        for (size_t k = 0; k < cap; ++k) pick.push_back(use[k * use.size() / cap]);
        use.swap(pick);
    }
    std::vector<std::vector<u8>> row(1, std::vector<u8>(c, c + m));
    std::vector<std::pair<int, int>> path;
    for (const Hit* t : use) {
        if ((u64)m * band > 16000000) break;
        align_path(s, c, m, d.seq(t->t), d.len(t->t), t->diag, band, path);
        row.emplace_back(m, (u8)AA_PAD);
        for (auto& p : path) row.back()[p.first] = d.seq(t->t)[p.second];
    }
    // Position-based sequence weights.
    std::vector<double> w(row.size(), 0);
    double kinds_sum = 0;
    for (int i = 0; i < m; ++i) {
        int cnt[ALPHA] = {0}, kinds = 0;
        for (auto& r : row)
            if (r[i] < NAA && cnt[r[i]]++ == 0) ++kinds;
        kinds_sum += std::max(1, kinds);
        for (size_t k = 0; k < row.size(); ++k)
            if (row[k][i] < NAA) w[k] += 1.0 / (kinds * cnt[row[k][i]]);
    }
    for (double& x : w) x = std::max(x, 1e-6);
    const double alpha = std::max(0.0, kinds_sum / std::max(1, m) - 1) * g_par.get("PROFA", 2), beta = g_par.get("PROFB", 5);
    double cond[NAA][NAA];  // P(b | a) implied by the substitution scores
    for (int a = 0; a < NAA; ++a) {
        double t = 0;
        for (int b = 0; b < NAA; ++b) t += cond[a][b] = s.bg[b] * exp2(s.m[a][b] / 4.0);
        for (int b = 0; b < NAA; ++b) cond[a][b] /= t;
    }
    out.assign((size_t)m * ALPHA, -1);
    for (int i = 0; i < m; ++i) {
        int8_t* o = &out[(size_t)i * ALPHA];
        o[AA_PAD] = -100;
        double f[NAA] = {0}, total = 0;
        for (size_t k = 0; k < row.size(); ++k)
            if (row[k][i] < NAA) f[row[k][i]] += w[k], total += w[k];
        if (total <= 0) continue;
        for (int b = 0; b < NAA; ++b) {
            double g = 0;
            for (int a = 0; a < NAA; ++a) g += f[a] / total * cond[a][b];
            const double q = (alpha * f[b] / total + beta * g) / (alpha + beta);
            o[b] = (int8_t)lround(std::max(-24.0, std::min(60.0, 4 * log2(q / s.bg[b]))));
        }
    }
}

}  // namespace

void rescue_with_profiles(const Dataset& d, const Scoring& s, const HitTable& h, const std::vector<double>& weight,
                          std::vector<u32>& group, bool verbose) {
    const u32 n = d.n();
    const int S = (int)d.species.size(), band = 64, wide = (int)g_par.get("PROFBAND", 160);
    if (S < 2) return;
    std::vector<std::vector<u32>> member(n);
    for (u32 i = 0; i < n; ++i) member[group[i]].push_back(i);
    std::vector<double> content(n, 0);
    std::vector<u32> queries;
    const double open_limit = g_par.get("OPEN", 0.6);
    std::vector<char> seen(S);
    for (u32 c = 0; c < n; ++c) {
        if (member[c].empty()) continue;
        std::fill(seen.begin(), seen.end(), 0);
        for (u32 x : member[c])
            if (!seen[d.sp[x]]) seen[d.sp[x]] = 1, content[c] += weight[d.sp[x]];
        if (content[c] >= open_limit) continue;
        // Up to three queries spread over the members.
        const size_t k = std::min<size_t>(3, member[c].size());
        for (size_t i = 0; i < k; ++i) queries.push_back(member[c][i * member[c].size() / k]);
    }
    if (queries.empty()) return;
    std::sort(queries.begin(), queries.end());
    SearchOptions o = default_search(d);
    o.shapes = 6;
    o.min_score = (int)(4 * g_par.get("RUNGAP", 11));
    o.per_species = 60;
    o.total = 400;
    o.queries = &queries;
    const auto cand = find_candidates(d, s, o, false);

    // Best member of each cluster as the profile centre.
    std::vector<u32> centre(n, ~0u);
    parallel_for(n, 256, [&](int, size_t b, size_t e) {
        for (size_t c = b; c < e; ++c) {
            double best = -1;
            for (u32 x : member[c]) {
                double sum = 0;
                for (u64 k = h.off[x]; k < h.off[x + 1]; ++k)
                    if (group[h.hit[k].t] == c) sum += h.hit[k].bits;
                if (sum > best) best = sum, centre[c] = x;
            }
        }
    });
    const size_t keep = 12;
    std::vector<std::vector<Task>> per_query(queries.size());
    parallel_for(queries.size(), 64, [&](int, size_t b, size_t e) {
        struct Vote {
            u32 c, t;
            int diag, top;
            double sum;
        };
        std::map<u32, Vote> votes;
        std::vector<Vote> v;
        for (size_t k = b; k < e; ++k) {
            const u32 q = queries[k];
            votes.clear();
            for (const Cand& x : cand[q]) {
                const u32 c = group[x.t];
                if (c == group[q]) continue;
                Vote& y = votes.emplace(c, Vote{c, 0, 0, -1, 0}).first->second;
                y.sum += std::max(0.0, x.score / 4.0 - 8);
                if (x.score > y.top) y.top = x.score, y.t = x.t, y.diag = x.diag;
            }
            v.clear();
            for (auto& x : votes) v.push_back(x.second);
            std::sort(v.begin(), v.end(), [](const Vote& a, const Vote& b) { return a.sum != b.sum ? a.sum > b.sum : a.c < b.c; });
            if (v.size() > keep) v.resize(keep);
            for (const Vote& y : v) {
                const Hit* t = y.t == centre[y.c] ? nullptr : find_hit(h, centre[y.c], y.t);
                per_query[k].push_back({y.c, q, (t ? t->diag : 0) - y.diag});
            }
        }
    });
    std::vector<Task> task;
    for (auto& v : per_query) task.insert(task.end(), v.begin(), v.end());
    std::sort(task.begin(), task.end(), [](const Task& a, const Task& b) { return a.cluster != b.cluster ? a.cluster < b.cluster : a.query < b.query; });
    std::vector<size_t> start;
    for (size_t i = 0; i < task.size(); ++i)
        if (i == 0 || task[i].cluster != task[i - 1].cluster) start.push_back(i);
    start.push_back(task.size());
    double profile_len = 0;
    for (u32 c = 0; c < n; ++c)
        if (centre[c] != ~0u) profile_len += d.len(centre[c]);
    // Required excess over the null, in bits: about one chance join per profile database.
    const double need = std::max(g_par.get("RNEED", 16), log2(profile_len) + g_par.get("RMARGIN", 0));
    parallel_for(start.size() - 1, 4, [&](int, size_t b, size_t e) {
        Profile p;
        std::vector<const u8*> ts;
        std::vector<int> tn, dg;
        std::vector<Aln> al;
        std::vector<std::vector<u8>> flipped;
        for (size_t k = b; k < e; ++k) {
            const size_t i0 = start[k], i1 = start[k + 1];
            const u32 c = task[i0].cluster;
            const int m = d.len(centre[c]);
            build_profile(d, s, h, member[c], centre[c], band, p);
            ts.clear(), tn.clear(), dg.clear(), flipped.clear();
            for (size_t i = i0; i < i1; ++i) ts.push_back(d.seq(task[i].query)), tn.push_back(d.len(task[i].query)), dg.push_back(task[i].diag);
            al.assign(ts.size(), Aln());
            align_batch(s, p, m, ts.data(), tn.data(), dg.data(), (int)ts.size(), wide, (int)(4 * need), al.data());
            // Significant tasks are repeated with the reversed query as an empirical null.
            std::vector<size_t> strong;
            for (size_t i = i0; i < i1; ++i) {
                const Aln& a = al[i - i0];
                if (a.score < 4 * need) continue;
                task[i].bits = a.score / 4.0f;
                task[i].cov = (float)(std::max(a.qe - a.qs, a.te - a.ts) / (double)std::max(1, std::min(m, tn[i - i0])));
                strong.push_back(i);
                const u8* q = d.seq(task[i].query);
                flipped.emplace_back(q, q + tn[i - i0]);
                std::reverse(flipped.back().begin(), flipped.back().end());
            }
            if (strong.empty()) continue;
            ts.clear(), tn.clear(), dg.clear();
            for (size_t k2 = 0; k2 < strong.size(); ++k2)
                ts.push_back(flipped[k2].data()), tn.push_back((int)flipped[k2].size()), dg.push_back(task[strong[k2]].diag);
            al.assign(ts.size(), Aln());
            align_batch(s, p, m, ts.data(), tn.data(), dg.data(), (int)ts.size(), wide, 1, al.data());
            for (size_t k2 = 0; k2 < strong.size(); ++k2) task[strong[k2]].null_bits = al[k2].score / 4.0f;
        }
    });

    // Per open cluster: score every candidate family by its best query.
    struct Choice {
        u32 from, to;
        double gain, second, cov;
    };
    std::map<std::pair<u32, u32>, Task> pair_best;
    for (const Task& t : task) {
        if (t.bits <= 0) continue;  // not significant
        auto r = pair_best.emplace(std::make_pair(group[t.query], t.cluster), t);
        const auto gain = [](const Task& x) { return x.bits - x.null_bits; };
        if (!r.second && gain(t) > gain(r.first->second)) r.first->second = t;
    }
    const double lead = g_par.get("RLEAD", 5), min_cov = g_par.get("RCOV", 0.4);
    std::vector<Choice> choice;
    for (auto it = pair_best.begin(); it != pair_best.end();) {
        const u32 from = it->first.first;
        Choice c{from, ~0u, -1e9, 0, 0};
        for (; it != pair_best.end() && it->first.first == from; ++it) {
            const double g = it->second.bits - it->second.null_bits;
            if (g > c.gain) c.second = std::max(c.second, c.gain), c.gain = g, c.to = it->first.second, c.cov = it->second.cov;
            else c.second = std::max(c.second, g);
        }
        if (verbose && c.to != ~0u && getenv("ROOTSCALE_SHOW"))
            fprintf(stderr, "RESCUE %s %s sizes %zu %zu gain %.1f second %.1f cov %.2f need %.1f\n", d.id[from].c_str(), d.id[c.to].c_str(),
                    member[from].size(), member[c.to].size(), c.gain, c.second, c.cov, need);
        if (c.to != ~0u && c.gain >= need && c.gain - c.second >= lead && c.cov >= min_cov) choice.push_back(c);
    }
    std::sort(choice.begin(), choice.end(), [](const Choice& a, const Choice& b) { return a.gain != b.gain ? a.gain > b.gain : a.from < b.from; });
    std::vector<u32> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    const double max_shared = g_par.get("RSHARED", 0.5);
    size_t joined = 0;
    for (const Choice& c : choice) {
        u32 a = c.from, b = c.to;
        while (parent[a] != a) a = parent[a];
        while (parent[b] != b) b = parent[b];
        if (a == b) continue;
        double shared = 0;
        u64 linked = 0;
        for (int side = 0; side < 2; ++side) {
            std::vector<char>& z = seen;
            if (side == 0) {
                std::fill(z.begin(), z.end(), 0);
                for (u32 x : member[a]) z[d.sp[x]] = 1;
            } else {
                for (u32 x : member[b])
                    if (z[d.sp[x]] == 1) z[d.sp[x]] = 2, shared += weight[d.sp[x]];
            }
        }
        if (shared > max_shared) continue;
        // Well-connected pairs were already judged by distance; that decision stands.
        for (u32 x : member[a])
            for (u64 k = h.off[x]; k < h.off[x + 1]; ++k) linked += group[h.hit[k].t] == c.to || group[h.hit[k].t] == b;
        if (linked * 2 >= (u64)member[a].size() * member[b].size()) continue;
        if (a > b) std::swap(a, b);
        parent[b] = a;
        for (u32 x : member[b]) group[x] = a;
        member[a].insert(member[a].end(), member[b].begin(), member[b].end());
        member[b].clear();
        ++joined;
    }
    if (verbose) fprintf(stderr, "  %zu queries, %zu profile tasks, %zu joins (threshold %.1f bits)\n", queries.size(), task.size(), joined, need);
}
