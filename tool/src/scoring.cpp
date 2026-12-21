// Substitution scores estimated from aligned residue pairs.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.h"
#include "prior_counts.h"

static Scoring finish(const std::vector<double>& q) {
    Scoring s;
    memset(s.m, 0, sizeof s.m);
    double total = 0;
    for (double x : q) total += x;
    for (int a = 0; a < NAA; ++a) {
        s.bg[a] = 0;
        for (int b = 0; b < NAA; ++b) s.bg[a] += q[a * NAA + b] / total;
    }
    s.expected = 0;
    for (int a = 0; a < NAA; ++a)
        for (int b = 0; b < NAA; ++b) {
            double r = 4 * log2(q[a * NAA + b] / total / (s.bg[a] * s.bg[b]));
            int v = (int)lround(std::max(-24.0, std::min(60.0, r)));
            s.m[a][b] = v;
            s.expected += s.bg[a] * s.bg[b] * v;
        }
    for (int a = 0; a < ALPHA; ++a)
        for (int b = 0; b < ALPHA; ++b) {
            if (a == AA_PAD || b == AA_PAD) s.m[a][b] = -100;
            else if (a >= AA_X || b >= AA_X) s.m[a][b] = a == b ? 0 : -1;
        }
    s.gap_first = (int)g_par.get("GAPO", 24);
    s.gap_ext = (int)g_par.get("GAPE", 2);
    return s;
}

// Chemical grouping prior: used alone only when no counts are available.
static std::vector<double> chemical_prior() {
    const char* order = "ARNDCQEGHILKMFPSTWYV";
    const char* groups[] = {"ILMV", "FWY", "KR", "DE", "NQ", "ST", "AG", "DN", "EQ", "HY", "AS", "EK", "FL"};
    std::vector<double> q(NAA * NAA);
    for (int a = 0; a < NAA; ++a)
        for (int b = 0; b < NAA; ++b) {
            double w = a == b ? 9.0 : 0.45;
            if (a != b)
                for (const char* g : groups)
                    if (strchr(g, order[a]) && strchr(g, order[b])) w = 2.0;
            q[a * NAA + b] = w / (NAA * NAA);
        }
    double t = 0;
    for (double x : q) t += x;
    for (double& x : q) x /= t;
    return q;
}

Scoring scoring_from_counts(const std::vector<double>& c, double prior_weight) {
    std::vector<double> q = chemical_prior();
    double t = 0;
    for (long x : PRIOR_COUNTS) t += x;
    if (t > 0) {
        for (auto& x : q) x *= 400;
        for (int i = 0; i < NAA * NAA; ++i) q[i] += PRIOR_COUNTS[i];
        double u = 0;
        for (double x : q) u += x;
        for (auto& x : q) x /= u;
    }
    for (auto& x : q) x *= prior_weight;
    if (!c.empty())
        for (int a = 0; a < NAA; ++a)
            for (int b = 0; b < NAA; ++b) q[a * NAA + b] += 0.5 * (c[a * NAA + b] + c[b * NAA + a]);
    return finish(q);
}

Scoring initial_scoring() { return scoring_from_counts({}, 1.0); }

void composition(const Scoring& s, const u8* q, int m, float* f) {
    const double pseudo = 30;
    double total = pseudo;
    double c[ALPHA] = {0};
    for (int i = 0; i < m; ++i)
        if (q[i] < NAA) c[q[i]] += 1, total += 1;
    for (int a = 0; a < NAA; ++a) f[a] = (float)((c[a] + pseudo * s.bg[a]) / total);
}

double composition_factor(const Scoring& s, const float* a, const float* b) {
    // Distribution of scores between random residues of the two proteins; the scale x with
    // E[2^(x * score / 4)] = 1 is one for background composition.
    double p[128] = {0};
    for (int i = 0; i < NAA; ++i)
        for (int j = 0; j < NAA; ++j) p[s.m[i][j] + 40] += (double)a[i] * b[j];
    auto excess = [&](double x) {
        const double step = exp2(x / 4);
        double v = exp2(-40 * x / 4), sum = 0;
        for (int k = 0; k < 101; ++k, v *= step) sum += p[k] * v;
        return sum - 1;
    };
    if (excess(1.0) <= 0) return 1.0;
    double lo = 0.2, hi = 1.0;
    if (excess(lo) >= 0) return lo;
    for (int k = 0; k < 9; ++k) {
        const double mid = 0.5 * (lo + hi);
        (excess(mid) > 0 ? hi : lo) = mid;
    }
    return 0.5 * (lo + hi);
}

void dump_counts(const std::vector<double>& c) {
    printf("static const long PRIOR_COUNTS[400] = {\n");
    for (int a = 0; a < NAA; ++a) {
        for (int b = 0; b < NAA; ++b) printf("%ld,", lround(c[a * NAA + b] + c[b * NAA + a]));
        printf("\n");
    }
    printf("};\n");
}
