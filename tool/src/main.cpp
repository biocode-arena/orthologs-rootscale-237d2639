// Pipeline driver: proteomes.tar -> homology search -> orthogroups.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "common.h"

int g_threads = 1;
Params g_par;

double Params::get(const char* name, double dflt) const {
    const char* v = getenv((std::string("ROOTSCALE_") + name).c_str());
    return v ? atof(v) : dflt;
}

// Re-estimate substitution scores from a deterministic sample of confident pairs.
static Scoring refine_scoring(const Dataset& d, const Scoring& s0,
                              const std::vector<std::vector<Cand>>& cand, int band, bool dump) {
    const u32 n = d.n();
    const size_t want = (size_t)g_par.get("REFINE", 6000);
    std::vector<std::pair<u32, Cand>> sample;
    const u32 step = std::max<u32>(1, (u32)(n / std::max<size_t>(1, want)));
    for (u32 q = 0; q < n; q += step) {
        // Best cross-species candidate from a query-dependent species.
        const u32 target_sp = (d.sp[q] + 1 + q / step % std::max<u32>(1, (u32)d.species.size() - 1)) % d.species.size();
        const Cand* best = nullptr;
        for (const Cand& c : cand[q])
            if (d.sp[c.t] == target_sp && (!best || c.score > best->score)) best = &c;
        if (best && best->score >= 120) sample.push_back({q, *best});
    }
    const size_t parts = 64;
    std::vector<std::vector<double>> part(parts, std::vector<double>(NAA * NAA, 0.0));
    parallel_for(parts, 1, [&](int, size_t b, size_t e) {
        for (size_t p = b; p < e; ++p) {
            std::vector<std::pair<int, int>> path;
            for (size_t i = p; i < sample.size(); i += parts) {
                const u32 q = sample[i].first, t = sample[i].second.t;
                if ((u64)d.len(q) * band > 4000000) continue;
                const u8 *qs = d.seq(q), *ts = d.seq(t);
                align_path(s0, qs, d.len(q), ts, d.len(t), sample[i].second.diag, band, path);
                size_t same = 0;
                for (auto& x : path) same += qs[x.first] == ts[x.second];
                if (same < 0.25 * path.size() || same > 0.80 * path.size()) continue;
                for (auto& x : path)
                    if (qs[x.first] < NAA && ts[x.second] < NAA) part[p][qs[x.first] * NAA + ts[x.second]] += 1;
            }
        }
    });
    std::vector<double> total(NAA * NAA, 0.0);
    for (auto& v : part)
        for (int k = 0; k < NAA * NAA; ++k) total[k] += v[k];
    if (dump) dump_counts(total);
    double sum = 0;
    for (double x : total) sum += x;
    // The built-in prior counts as this many aligned columns.
    return scoring_from_counts(total, g_par.get("PRIORW", 200000));
}

static HitTable align_all(const Dataset& d, const Scoring& s, const std::vector<std::vector<Cand>>& cand, int band) {
    const u32 n = d.n();
    struct Raw {
        u32 a, b;
        float bits, dist, cov;
        int diag;
    };
    std::vector<std::vector<Raw>> kept(n);
    std::vector<std::vector<int>> self(n);  // prefix sums of identity scores
    std::vector<float> freq((size_t)n * NAA);
    const double comp_all = g_par.get("COMPALL", 0);
    const double comp = g_par.get("COMP", 1);
    parallel_for(n, 256, [&](int, size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            const u8* q = d.seq(i);
            const int m = d.len(i);
            composition(s, q, m, &freq[i * NAA]);
            self[i].resize(m + 1);
            for (int k = 0; k < m; ++k) self[i][k + 1] = self[i][k] + s.m[q[k]][q[k]];
        }
    });
    // Gapped chance-hit estimate E = 0.04 * m * N * 2^-bits, kept below about 0.1 per query.
    const double floor_bits = log2(0.04 * (double)std::max<size_t>(d.res.size(), 100000)) + g_par.get("BITMARGIN", 3);
    auto min_bits_for = [&](double a, double b) { return floor_bits + 0.5 * log2(std::max(30.0, a) * std::max(30.0, b)); };
    parallel_for(n, 16, [&](int, size_t qb, size_t qe) {
        std::vector<Cand> todo;
        std::vector<const u8*> ts;
        std::vector<int> tn, dg;
        std::vector<Aln> al;
        Profile prof;
        for (size_t q = qb; q < qe; ++q) {
            todo.clear();
            for (const Cand& c : cand[q]) {
                Cand x = c;
                const auto& other = cand[c.t];
                auto it = std::lower_bound(other.begin(), other.end(), (u32)q, [](const Cand& a, u32 v) { return a.t < v; });
                if (it != other.end() && it->t == q) {
                    if (c.t < q) continue;  // the other side aligns this pair
                    if (it->score > x.score) x.score = it->score, x.diag = -it->diag;
                }
                todo.push_back(x);
            }
            if (todo.empty()) continue;
            const int m = d.len(q);
            std::sort(todo.begin(), todo.end(), [](const Cand& a, const Cand& b) { return a.diag != b.diag ? a.diag < b.diag : a.t < b.t; });
            ts.clear(), tn.clear(), dg.clear();
            for (const Cand& c : todo) ts.push_back(d.seq(c.t)), tn.push_back(d.len(c.t)), dg.push_back(c.diag);
            al.assign(todo.size(), Aln());
            sequence_profile(s, d.seq(q), m, prof);
            align_batch(s, prof, m, ts.data(), tn.data(), dg.data(), (int)todo.size(), band, (int)(4 * min_bits_for(m, 30)), al.data());
            for (size_t k = 0; k < todo.size(); ++k) {
                const Aln& a = al[k];
                if (a.score < 4 * min_bits_for(m, tn[k])) continue;
                const u32 t = todo[k].t;
                double bits = a.score / 4.0;
                if (comp > 0 && (bits < 150 || comp_all > 0)) bits *= composition_factor(s, &freq[q * NAA], &freq[(size_t)t * NAA]);
                if (bits < min_bits_for(m, tn[k])) continue;
                if (comp_all <= 0) bits = a.score / 4.0;
                const double upper = 0.5 * (self[q][a.qe] - self[q][a.qs] + self[t][a.te] - self[t][a.ts]);
                const double cols = 0.5 * (a.qe - a.qs + a.te - a.ts), base = s.expected * cols;
                double ratio = (4 * bits - base) / std::max(1.0, upper - base);
                ratio = std::min(1.0, std::max(0.02, ratio));
                kept[q].push_back({(u32)q, t, (float)bits, (float)-log(ratio),
                                   (float)(std::max(a.qe - a.qs, a.te - a.ts) / (double)std::max(1, std::min(m, tn[k]))), dg[k]});
            }
        }
    });
    HitTable h;
    h.off.assign(n + 1, 0);
    for (auto& v : kept)
        for (auto& r : v) ++h.off[r.a + 1], ++h.off[r.b + 1];
    for (u32 i = 0; i < n; ++i) h.off[i + 1] += h.off[i];
    h.hit.resize(h.off[n]);
    std::vector<u64> at(h.off.begin(), h.off.end() - 1);
    for (auto& v : kept) {
        for (auto& r : v) {
            h.hit[at[r.a]++] = {r.b, r.bits, r.dist, r.cov, r.diag};
            h.hit[at[r.b]++] = {r.a, r.bits, r.dist, r.cov, -r.diag};
        }
        std::vector<Raw>().swap(v);
    }
    parallel_for(n, 512, [&](int, size_t b, size_t e) {
        for (size_t i = b; i < e; ++i)
            std::sort(h.hit.begin() + h.off[i], h.hit.begin() + h.off[i + 1], [](const Hit& x, const Hit& y) { return x.t < y.t; });
    });
    return h;
}

static void write_groups(const char* path, const Dataset& d, const std::vector<u32>& group) {
    std::vector<u32> name(d.n(), ~0u);
    std::string text;
    text.reserve((size_t)d.n() * 32);
    u32 next = 0;
    std::vector<std::vector<u32>> members;
    for (u32 i = 0; i < d.n(); ++i) {
        if (name[group[i]] == ~0u) name[group[i]] = next++, members.emplace_back();
        members[name[group[i]]].push_back(i);
    }
    char buf[32];
    for (u32 g = 0; g < next; ++g)
        for (u32 i : members[g]) {
            snprintf(buf, sizeof buf, "OG%07u\t", g + 1);
            text += buf;
            text += d.id[i];
            text += '\n';
        }
    FILE* f = fopen(path, "wb");
    if (!f) throw std::runtime_error(std::string("cannot write ") + path);
    bool ok = fwrite(text.data(), 1, text.size(), f) == text.size();
    ok &= fclose(f) == 0;
    if (!ok) throw std::runtime_error("write failed");
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <proteomes.tar> <out.tsv> <threads>\n", argv[0]);
        return 2;
    }
    try {
        g_threads = std::max(1, std::min(256, atoi(argv[3])));
        const bool verbose = g_par.get("VERBOSE", 0) > 0;
        Timer tm;
        tm.verbose = verbose;
        Dataset d = read_archive(argv[1]);
        mask_low_complexity(d);
        tm.lap("read and mask");
        const int band = (int)g_par.get("BAND", 64);
        Scoring s = initial_scoring();
        auto cand = find_candidates(d, s, default_search(d), verbose);
        tm.lap("candidate search");
        s = refine_scoring(d, s, cand, band, g_par.get("DUMP", 0) > 0);
        tm.lap("score refinement");
        HitTable h = align_all(d, s, cand, band);
        std::vector<std::vector<Cand>>().swap(cand);
        tm.lap("alignment");
        if (const char* path = getenv("ROOTSCALE_HITS")) {
            FILE* f = fopen(path, "w");
            for (u32 i = 0; i < d.n(); ++i)
                for (u64 k = h.off[i]; k < h.off[i + 1]; ++k)
                    if (h.hit[k].t > i) fprintf(f, "%s\t%s\t%u\t%u\t%.2f\t%.4f\t%.3f\n", d.id[i].c_str(), d.id[h.hit[k].t].c_str(), d.sp[i], d.sp[h.hit[k].t], h.hit[k].bits, h.hit[k].dist, h.hit[k].cov);
            fclose(f);
        }
        std::vector<double> weight;
        std::vector<u32> g = infer_groups(d, h, weight, verbose);
        tm.lap("orthogroup inference");
        if (g_par.get("RESCUE", 1) > 0) {
            rescue_with_profiles(d, s, h, weight, g, verbose);
            tm.lap("profile rescue");
        }
        write_groups(argv[2], d, g);
        tm.lap("write");
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
