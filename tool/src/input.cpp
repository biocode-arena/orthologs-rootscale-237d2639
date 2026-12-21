// Uncompressed tar + FASTA input and low-complexity masking.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "common.h"

static u64 tar_number(const u8* p, int n) {
    u64 v = 0;
    if (p[0] & 0x80) {  // base-256 form
        for (int i = 1; i < n; ++i) v = (v << 8) | p[i];
        return v;
    }
    for (int i = 0; i < n; ++i) {
        if (p[i] == ' ' && v == 0) continue;
        if (p[i] < '0' || p[i] > '7') break;
        v = v * 8 + (p[i] - '0');
    }
    return v;
}

static void parse_fasta(const u8* p, const u8* end, u32 sp, const u8* code, Dataset& d) {
    bool open = false;
    while (p < end) {
        const u8* nl = (const u8*)memchr(p, '\n', end - p);
        const u8* e = nl ? nl : end;
        if (*p == '>') {
            if (open) d.off.push_back(d.res.size());
            const u8* a = p + 1;
            while (a < e && (*a == ' ' || *a == '\t')) ++a;
            const u8* b = a;
            while (b < e && *b != ' ' && *b != '\t' && *b != '\r' && *b != '\v' && *b != '\f') ++b;
            if (a == b) throw std::runtime_error("empty FASTA identifier");
            d.id.emplace_back((const char*)a, b - a);
            d.sp.push_back(sp);
            open = true;
        } else if (open) {
            for (const u8* c = p; c < e; ++c)
                if (code[*c] != 255) d.res.push_back(code[*c]);
        }
        p = e + 1;
    }
    if (open) d.off.push_back(d.res.size());
}

Dataset read_archive(const char* path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) throw std::runtime_error(std::string("cannot open ") + path);
    struct stat st;
    if (fstat(fd, &st) != 0) throw std::runtime_error("cannot stat input");
    size_t size = st.st_size;
    if (size < 512) throw std::runtime_error("input is not a tar archive");
    const u8* base = (const u8*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    if (base == MAP_FAILED) throw std::runtime_error("cannot map input");
    u8 code[256];
    memset(code, 255, sizeof code);
    for (int c = 'A'; c <= 'Z'; ++c) code[c] = code[c + 32] = AA_X;
    const char* order = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < NAA; ++i) code[(u8)order[i]] = code[order[i] + 32] = i;
    code['U'] = code['u'] = 4;   // selenocysteine -> C
    code['O'] = code['o'] = 11;  // pyrrolysine -> K
    Dataset d;
    d.off.push_back(0);
    d.res.reserve(size);
    size_t p = 0;
    while (p + 512 <= size) {
        const u8* h = base + p;
        if (h[0] == 0) {
            p += 512;
            continue;
        }
        u64 len = tar_number(h + 124, 12);
        u8 type = h[156];
        p += 512;
        if (p + len > size) throw std::runtime_error("truncated tar archive");
        if (type == '0' || type == 0) {
            d.species.emplace_back((const char*)h, strnlen((const char*)h, 100));
            parse_fasta(base + p, base + p + len, (u32)d.species.size() - 1, code, d);
        }
        p += (len + 511) / 512 * 512;
    }
    munmap((void*)base, size);
    close(fd);
    if (d.id.empty()) throw std::runtime_error("no proteins in archive");
    return d;
}

// Windows of 12 residues with entropy at or below the trigger are masked, as are
// overlapping windows below the looser extension threshold.
void mask_low_complexity(Dataset& d) {
    const int W = 12;
    const double trigger = g_par.get("SEG1", 1.9), extend = g_par.get("SEG2", 2.2);
    double plogp[W + 1];
    plogp[0] = 0;
    for (int i = 1; i <= W; ++i) plogp[i] = -(double)i / W * log2((double)i / W);
    parallel_for(d.n(), 256, [&](int, size_t b, size_t e) {
        std::vector<u8> state;
        for (size_t i = b; i < e; ++i) {
            int n = d.len(i);
            u8* s = d.res.data() + d.off[i];
            if (n < W) continue;
            state.assign(n - W + 1, 0);
            int cnt[ALPHA] = {0};
            bool any = false;
            for (int k = 0; k < n; ++k) {
                cnt[s[k]]++;
                if (k >= W) cnt[s[k - W]]--;
                if (k < W - 1) continue;
                double H = 0;
                for (int a = 0; a <= AA_X; ++a) H += plogp[cnt[a]];
                state[k - W + 1] = H <= trigger + 1e-9 ? 2 : H <= extend + 1e-9 ? 1 : 0;
                any |= H <= trigger + 1e-9;
            }
            if (!any) continue;
            int m = n - W + 1;
            for (int k = 1; k < m; ++k)
                if (state[k] == 1 && state[k - 1] == 2) state[k] = 2;
            for (int k = m - 2; k >= 0; --k)
                if (state[k] == 1 && state[k + 1] == 2) state[k] = 2;
            int until = 0;
            for (int k = 0; k < n; ++k) {
                if (k < m && state[k] == 2) until = k + W;
                if (k < until) s[k] = AA_X;
            }
        }
    });
}
