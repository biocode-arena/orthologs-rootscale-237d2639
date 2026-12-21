// Shared types and small utilities.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <thread>
#include <vector>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

// Residue codes: 0..19 amino acids, 20 = unknown or masked, 31 = padding.
enum { NAA = 20, AA_X = 20, AA_PAD = 31, ALPHA = 32 };

struct Dataset {
    std::vector<std::string> species;  // archive member names, input order
    std::vector<std::string> id;       // protein identifiers
    std::vector<u32> sp;               // species of each protein
    std::vector<u64> off;              // residue offsets, size n+1
    std::vector<u8> res;               // residue codes (low complexity masked as X)
    u32 n() const { return (u32)id.size(); }
    u32 len(u32 i) const { return (u32)(off[i + 1] - off[i]); }
    const u8* seq(u32 i) const { return res.data() + off[i]; }
};

// Integer substitution scores in quarter bits plus affine gap costs.
struct Scoring {
    int8_t m[ALPHA][ALPHA];
    double bg[NAA];
    double expected;  // expected score per random residue pair
    int gap_first;    // cost of the first gapped residue
    int gap_ext;      // cost of each further gapped residue
};

struct Hit {  // symmetric adjacency entry
    u32 t;
    float bits;   // local alignment score in bits
    float dist;   // evolutionary distance estimate
    float cov;    // aligned fraction of the shorter protein
    int diag;     // position in t minus position in the owner
};

struct HitTable {
    std::vector<u64> off;
    std::vector<Hit> hit;
};

struct Timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    bool verbose = false;
    void lap(const char* what) {
        auto t1 = std::chrono::steady_clock::now();
        if (verbose)
            fprintf(stderr, "[%8.3fs] %s\n", std::chrono::duration<double>(t1 - t0).count(), what);
        t0 = t1;
    }
};

extern int g_threads;

// Dynamic parallel loop; f(thread, begin, end). Results must not depend on scheduling.
// Worker threads persist between calls (util.cpp).
void parallel_for(size_t n, size_t chunk, const std::function<void(int, size_t, size_t)>& f);

struct Params {
    double get(const char* name, double dflt) const;  // ROOTSCALE_<name> environment override
};
extern Params g_par;

// input.cpp
Dataset read_archive(const char* path);
void mask_low_complexity(Dataset& d);

// scoring.cpp
Scoring initial_scoring();
Scoring scoring_from_counts(const std::vector<double>& pair_counts, double prior_weight);
// Residue frequencies of one protein, smoothed towards the background.
void composition(const Scoring& s, const u8* q, int m, float* freq);
// Factor (at most one) that corrects a bit score for the composition of both proteins.
double composition_factor(const Scoring& s, const float* a, const float* b);
void dump_counts(const std::vector<double>& pair_counts);

// search.cpp
struct Cand {
    u32 t;
    int score;
    int diag;  // target position minus query position
};
struct SearchOptions {
    int first_shape, shapes;   // which seed patterns
    int window;                // diagonal distance allowed between two seed matches
    int min_score;             // ungapped score threshold
    int per_species, total;    // candidates kept per query
    const std::vector<u32>* queries = nullptr;  // null: every protein
};
SearchOptions default_search(const Dataset& d);
std::vector<std::vector<Cand>> find_candidates(const Dataset& d, const Scoring& s, const SearchOptions& o, bool verbose);

// align.cpp
struct Aln {
    int score = 0;
    int qs = 0, qe = 0, ts = 0, te = 0;  // half-open ranges
};
// Position-specific scores: ALPHA bytes per query position.
typedef std::vector<int8_t> Profile;
void sequence_profile(const Scoring& s, const u8* q, int m, Profile& p);
void align_batch(const Scoring& s, const Profile& p, int m, const u8* const* t, const int* n,
                 const int* diag, int count, int band, int min_score, Aln* out);
void score_diagonals(const Scoring& s, const u8* q, int m, const u8* const* t, const int* n, const int* diag,
                     int count, int* out);
// Aligned (query, target) position pairs of the best banded local alignment, in reverse order.
void align_path(const Scoring& s, const u8* q, int m, const u8* t, int n, int diag, int band,
                std::vector<std::pair<int, int>>& path);

// profile.cpp
void rescue_with_profiles(const Dataset& d, const Scoring& s, const HitTable& h, const std::vector<double>& weight,
                          std::vector<u32>& group, bool verbose);

// infer.cpp
// Also returns the share of evolutionary history carried by each species.
std::vector<u32> infer_groups(const Dataset& d, const HitTable& h, std::vector<double>& weight, bool verbose);
