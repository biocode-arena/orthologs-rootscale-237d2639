// Banded local alignment with affine gaps, sixteen targets per query at a time.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.h"

#if defined(__x86_64__) && !defined(NO_SIMD)
#include <immintrin.h>
#define HAVE_X86 1
#endif

enum { LANES = 16 };
#ifndef SCORE_LIMIT
#define SCORE_LIMIT 32767  // 16-bit scores at or above this are recomputed exactly
#endif

// Cells are addressed as (query row i, band column d) with target index i + lo + d, so one
// query residue is shared by all lanes of a row. `tgt` holds rows+W-1 lane-interleaved
// residues. stop[] allows early exit once every lane has reached a known score.
struct LaneResult {
    int16_t score[LANES], row[LANES], col[LANES];
};

#ifdef HAVE_X86
__attribute__((target("avx2"))) static void kernel_avx2(const Scoring& s, const int8_t* prof, int r0, int r1,
                                                        const u8* tgt, int W, const int16_t* stop,
                                                        void* work, LaneResult& out) {
    __m256i* H = (__m256i*)work;
    __m256i* E = H + W + 1;
    const __m256i zero = _mm256_setzero_si256();
    for (int d = 0; d <= W; ++d) H[d] = E[d] = zero;
    const __m256i go = _mm256_set1_epi16(s.gap_first), ge = _mm256_set1_epi16(s.gap_ext);
    const __m128i bias = _mm_set1_epi8(0x70), sixteen = _mm_set1_epi8(16);
    __m256i best = zero, brow = zero, bcol = zero;
    const __m256i goal = stop ? _mm256_loadu_si256((const __m256i*)stop) : zero;
    const __m256i one = _mm256_set1_epi16(1);
    for (int i = r0; i < r1; ++i) {
        const int8_t* row = prof + (size_t)i * ALPHA;
        const __m128i A = _mm_loadu_si128((const __m128i*)row);
        const __m128i B = _mm_loadu_si128((const __m128i*)(row + 16));
        const u8* T = tgt + (size_t)i * LANES;
        __m256i F = zero, left = zero, before = best, dv = zero;
        for (int d = 0; d < W; ++d) {
            const __m128i t = _mm_loadu_si128((const __m128i*)(T + (size_t)d * LANES));
            const __m128i sc = _mm_or_si128(_mm_shuffle_epi8(A, _mm_add_epi8(t, bias)),
                                            _mm_shuffle_epi8(B, _mm_sub_epi8(t, sixteen)));
            const __m256i up = _mm256_max_epi16(_mm256_subs_epi16(H[d + 1], go),
                                                _mm256_subs_epi16(E[d + 1], ge));
            F = _mm256_max_epi16(_mm256_subs_epi16(left, go), _mm256_subs_epi16(F, ge));
            __m256i h = _mm256_adds_epi16(H[d], _mm256_cvtepi8_epi16(sc));
            h = _mm256_max_epi16(_mm256_max_epi16(h, zero), _mm256_max_epi16(up, F));
            H[d] = h;
            E[d] = up;
            left = h;
            const __m256i gt = _mm256_cmpgt_epi16(h, best);
            best = _mm256_max_epi16(best, h);
            bcol = _mm256_blendv_epi8(bcol, dv, gt);
            dv = _mm256_add_epi16(dv, one);
        }
        const __m256i gt = _mm256_cmpgt_epi16(best, before);
        brow = _mm256_blendv_epi8(brow, _mm256_set1_epi16((int16_t)i), gt);
        if (stop && _mm256_movemask_epi8(_mm256_cmpgt_epi16(goal, best)) == 0) break;
    }
    _mm256_storeu_si256((__m256i*)out.score, best);
    _mm256_storeu_si256((__m256i*)out.row, brow);
    _mm256_storeu_si256((__m256i*)out.col, bcol);
}
static const bool use_avx2 = __builtin_cpu_supports("avx2");
#endif

// Portable version of the same recurrence, simple enough for compiler vectorization.
static void kernel_plain(const Scoring& s, const int8_t* prof, int r0, int r1, const u8* tgt, int W,
                         const int16_t* stop, void* work, LaneResult& out) {
    int16_t* H = (int16_t*)work;
    int16_t* E = H + (size_t)(W + 1) * LANES;
    memset(work, 0, sizeof(int16_t) * LANES * 2 * (W + 1));
    memset(&out, 0, sizeof out);
    for (int i = r0; i < r1; ++i) {
        const int8_t* row = prof + (size_t)i * ALPHA;
        const u8* T = tgt + (size_t)i * LANES;
        int F[LANES] = {0}, left[LANES] = {0};
        for (int d = 0; d < W; ++d) {
            int16_t *h0 = H + d * LANES, *e0 = E + d * LANES;
            for (int l = 0; l < LANES; ++l) {
                int up = std::max(h0[l + LANES] - s.gap_first, e0[l + LANES] - s.gap_ext);
                F[l] = std::max(left[l] - s.gap_first, F[l] - s.gap_ext);
                int h = std::max(std::max(0, std::min(32767, h0[l] + row[T[d * LANES + l]])),
                                 std::max(up, F[l]));
                h0[l] = left[l] = h;
                e0[l] = up;
                if (h > out.score[l]) out.score[l] = h, out.row[l] = i, out.col[l] = d;
            }
        }
        if (stop) {
            bool done = true;
            for (int l = 0; l < LANES; ++l) done &= out.score[l] >= stop[l];
            if (done) break;
        }
    }
}

#ifdef HAVE_X86
// 16 x 16 byte transpose: in[lane] rows to out rows of one residue per lane.
__attribute__((target("avx2"))) static inline void transpose16(const __m128i* in, __m128i* out) {
    __m128i a[16], b[16];
    for (int i = 0; i < 8; ++i) a[2 * i] = _mm_unpacklo_epi8(in[i], in[i + 8]), a[2 * i + 1] = _mm_unpackhi_epi8(in[i], in[i + 8]);
    for (int i = 0; i < 8; ++i) b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]), b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
    for (int i = 0; i < 8; ++i) a[2 * i] = _mm_unpacklo_epi8(b[i], b[i + 8]), a[2 * i + 1] = _mm_unpackhi_epi8(b[i], b[i + 8]);
    for (int i = 0; i < 8; ++i) out[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]), out[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
}

__attribute__((target("avx2"))) static void diagonals_avx2(const Scoring& s, const u8* q, int m, const u8* const* t,
                                                           const int* n, const int* diag, int* out) {
    int r0 = m, r1 = 0, b[LANES], e[LANES];
    for (int l = 0; l < LANES; ++l) {
        b[l] = std::max(0, -diag[l]);
        e[l] = std::min(m, n[l] - diag[l]);
        r0 = std::min(r0, b[l]);
        r1 = std::max(r1, e[l]);
    }
    const __m128i bias = _mm_set1_epi8(0x70), sixteen = _mm_set1_epi8(16), pad = _mm_set1_epi8(AA_PAD);
    const __m256i zero = _mm256_setzero_si256();
    __m256i cur = zero, best = zero;
    for (int i = r0; i < r1; i += 16) {
        __m128i in[16], col[16];
        for (int l = 0; l < LANES; ++l) {
            if (i >= b[l] && i + 16 <= e[l]) in[l] = _mm_loadu_si128((const __m128i*)(t[l] + i + diag[l]));
            else if (i + 16 <= b[l] || i >= e[l]) in[l] = pad;
            else {
                alignas(16) u8 tmp[16];
                for (int k = 0; k < 16; ++k) tmp[k] = i + k >= b[l] && i + k < e[l] ? t[l][i + k + diag[l]] : (u8)AA_PAD;
                in[l] = _mm_load_si128((const __m128i*)tmp);
            }
        }
        transpose16(in, col);
        const int stop = std::min(16, r1 - i);
        for (int k = 0; k < stop; ++k) {
            const int8_t* row = s.m[q[i + k]];
            const __m128i sc = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)row), _mm_add_epi8(col[k], bias)),
                                            _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(row + 16)), _mm_sub_epi8(col[k], sixteen)));
            cur = _mm256_max_epi16(zero, _mm256_adds_epi16(cur, _mm256_cvtepi8_epi16(sc)));
            best = _mm256_max_epi16(best, cur);
        }
    }
    alignas(32) int16_t r[LANES];
    _mm256_store_si256((__m256i*)r, best);
    for (int l = 0; l < LANES; ++l) out[l] = r[l];
}
#endif

// Best ungapped segment score on one diagonal of each target.
void score_diagonals(const Scoring& s, const u8* q, int m, const u8* const* t, const int* n, const int* diag,
                     int count, int* out) {
    int k = 0;
#ifdef HAVE_X86
    if (use_avx2) {
        for (; k + LANES <= count; k += LANES) diagonals_avx2(s, q, m, t + k, n + k, diag + k, out + k);
        if (k < count && count - k > 2) {
            const u8* pt[LANES];
            int pn[LANES], pd[LANES], po[LANES];
            for (int l = 0; l < LANES; ++l) {
                const int x = k + l < count ? k + l : k;
                pt[l] = t[x], pn[l] = n[x], pd[l] = diag[x];
            }
            diagonals_avx2(s, q, m, pt, pn, pd, po);
            for (int l = 0; k < count; ++k, ++l) out[k] = po[l];
        }
    }
#endif
    for (; k < count; ++k) {
        int i = std::max(0, -diag[k]), e = std::min(m, n[k] - diag[k]), cur = 0, best = 0;
        for (; i < e; ++i) {
            cur = std::max(0, cur + s.m[q[i]][t[k][i + diag[k]]]);
            best = std::max(best, cur);
        }
        out[k] = std::min(best, 32767);
    }
}

static void run_kernel(const Scoring& s, const int8_t* prof, int r0, int r1, const u8* tgt, int W,
                       const int16_t* stop, void* work, LaneResult& out) {
#ifdef HAVE_X86
    if (use_avx2) return kernel_avx2(s, prof, r0, r1, tgt, W, stop, work, out);
#endif
    kernel_plain(s, prof, r0, r1, tgt, W, stop, work, out);
}

// Exact 32-bit banded alignment with traceback; also handles saturated scores.
static Aln scalar_align(const Scoring& s, const int8_t* prof, int m, const u8* t, int n, int diag, int W,
                        std::vector<std::pair<int, int>>* path) {
    const int lo = diag - W / 2, NEG = -(1 << 28);
    std::vector<int> H(W + 1, 0), E(W + 1, NEG);
    std::vector<u8> dir((size_t)m * W);
    int best = 0, bi = -1, bd = -1;
    for (int i = 0; i < m; ++i) {
        int F = NEG, left = 0;
        for (int d = 0; d < W; ++d) {
            const int j = i + lo + d;
            u8 bits = 0;
            int up = H[d + 1] - s.gap_first;
            if (E[d + 1] - s.gap_ext > up) up = E[d + 1] - s.gap_ext, bits |= 4;
            if (F - s.gap_ext > left - s.gap_first) F -= s.gap_ext, bits |= 8;
            else F = left - s.gap_first;
            int h = 0;
            if (j >= 0 && j < n) {
                int x = H[d] + prof[(size_t)i * ALPHA + t[j]];
                if (x > 0) h = x, bits |= 1;
                if (up > h) h = up, bits = (bits & ~3) | 2;
                if (F > h) h = F, bits |= 3;
            } else up = F = NEG;
            H[d] = h;
            E[d] = up;
            left = h;
            dir[(size_t)i * W + d] = bits;
            if (h > best) best = h, bi = i, bd = d;
        }
    }
    Aln a;
    if (best == 0) return a;
    a.score = best;
    a.qe = bi + 1;
    a.te = bi + lo + bd + 1;
    int i = bi, d = bd, state = 0;
    while (i >= 0 && d >= 0 && d < W) {
        u8 b = dir[(size_t)i * W + d];
        if (state == 0) {
            int k = b & 3;
            if (k == 0) break;
            if (k == 1) {
                int j = i + lo + d;
                a.qs = i, a.ts = j;
                if (path) path->push_back({i, j});
                --i;
            } else state = k - 1;
        } else if (state == 1) {
            if (!(b & 4)) state = 0;
            --i, ++d;
        } else {
            if (!(b & 8)) state = 0;
            --d;
        }
    }
    return a;
}

void sequence_profile(const Scoring& s, const u8* q, int m, Profile& p) {
    p.resize((size_t)m * ALPHA);
    for (int i = 0; i < m; ++i) memcpy(&p[(size_t)i * ALPHA], s.m[q[i]], ALPHA);
}

void align_path(const Scoring& s, const u8* q, int m, const u8* t, int n, int diag, int band,
                std::vector<std::pair<int, int>>& path) {
    thread_local Profile p;
    sequence_profile(s, q, m, p);
    path.clear();
    scalar_align(s, p.data(), m, t, n, diag, band, &path);
}

void align_batch(const Scoring& s, const Profile& prof, int m, const u8* const* t, const int* n,
                 const int* diag, int count, int W, int min_score, Aln* out) {
    thread_local std::vector<u8> fwd, rev;
    thread_local Profile rprof;
    thread_local std::vector<int16_t> work;
    const size_t cols = (size_t)m + W - 1;
    if (fwd.size() < cols * LANES) fwd.resize(cols * LANES), rev.resize(cols * LANES);
    if (work.size() < (size_t)LANES * (2 * W + 6)) work.resize((size_t)LANES * (2 * W + 6));
    void* aligned = (void*)(((uintptr_t)work.data() + 63) & ~(uintptr_t)63);
    rprof.resize((size_t)m * ALPHA);
    for (int i = 0; i < m; ++i) memcpy(&rprof[(size_t)(m - 1 - i) * ALPHA], &prof[(size_t)i * ALPHA], ALPHA);
    for (int base = 0; base < count; base += LANES) {
        const int k = std::min<int>(LANES, count - base);
        int lo[LANES], r0 = m, r1 = 0;
        memset(fwd.data(), AA_PAD, cols * LANES);
        for (int l = 0; l < k; ++l) {
            lo[l] = diag[base + l] - W / 2;
            const u8* ts = t[base + l];
            const int len = n[base + l];
            const int x0 = std::max(0, -lo[l]), x1 = (int)std::min<int64_t>(cols, (int64_t)len - lo[l]);
            u8* f = fwd.data() + l;
            for (int x = x0; x < x1; ++x) f[(size_t)x * LANES] = ts[x + lo[l]];
            r0 = std::min(r0, std::max(0, x0 - W + 1));
            r1 = std::max(r1, std::min(m, x1));
        }
        LaneResult a, b;
        run_kernel(s, prof.data(), r0, r1, fwd.data(), W, nullptr, aligned, a);
        int last = 0;
        for (int l = 0; l < LANES; ++l) {
            if (l >= k || a.score[l] < min_score) a.score[l] = 0;  // no start needed
            else last = std::max<int>(last, a.row[l] + 1);
        }
        if (last > 0) {
            // Reversed target columns: x -> cols - 1 - x.
            const size_t used = std::min(cols, (size_t)last + W - 1), skip = cols - used;
            for (size_t x = 0; x < used; ++x)
                memcpy(rev.data() + (skip + x) * LANES, fwd.data() + (used - 1 - x) * LANES, LANES);
            run_kernel(s, rprof.data(), m - last, m, rev.data(), W, a.score, aligned, b);
        }
        for (int l = 0; l < k; ++l) {
            Aln& o = out[base + l];
            o = Aln();
            if (last == 0 || a.score[l] <= 0) continue;
            o.score = a.score[l];
            o.qe = a.row[l] + 1;
            o.te = a.row[l] + lo[l] + a.col[l] + 1;
            o.qs = m - 1 - b.row[l];
            o.ts = o.qs + lo[l] + (W - 1 - b.col[l]);
            if (o.score >= SCORE_LIMIT || o.qs >= o.qe || o.ts >= o.te || b.score[l] != a.score[l])
                o = scalar_align(s, prof.data(), m, t[base + l], n[base + l], diag[base + l], W, nullptr);
        }
    }
}
