# RootScale

RootScale 0.1.0 assigns proteins to orthogroups defined at the last common ancestor of
all supplied species. It is a single C++17 program (standard library and POSIX only) and
supports the CPU profile with protein input.

## Algorithm

The central idea is to express every protein distance on a *root scale*. For proteins a
and b from species A and B, `u = d(a,b) / (h_A + h_B)`, where h is the root-to-tip length
of a species in a tree inferred from the input. After dividing u by the evolutionary rate
of the family itself, a value near or below one means that the two proteins diverged after
the root (same orthogroup) and a clearly larger value means an older duplication.

1. **Input.** The tar archive is mapped and parsed. Low-complexity windows (12 residues,
   Shannon entropy at most 1.9 bits, extended through windows below 2.2 bits) are masked.
2. **Candidate search.** Four spaced seeds of weight seven over a 12-letter reduced
   alphabet are indexed in blocks of proteins. A target becomes a candidate when two seed
   matches fall on nearby diagonals. The allowed diagonal distance shrinks from 100 to 12
   as the database grows, so the number of chance candidates stays bounded. Up to three
   diagonals per target are rescored without gaps, 16 at a time with AVX2, and the best
   candidates per query and species are kept.
3. **Substitution scores.** No published matrix is embedded. A prior made of residue-pair
   counts from the supplied development proteomes (`prior_counts.h`, produced by this
   program itself, starting from simple chemical groups) is combined with counts from up
   to about 6,000 pairs aligned in the actual input. Scores are quarter-bit log odds. The
   prior was made by four rounds of `ROOTSCALE_DUMP=1 ROOTSCALE_PRIORW=2000 bin/rootscale
   ../dev/mini/proteomes.tar out.tsv 8`; it uses sequences only, not the family labels.
4. **Alignment.** Every candidate pair is aligned once with a banded affine-gap local
   alignment, 16 targets per query in 16-bit lanes. A second pass over reversed sequences
   gives start positions. Saturated scores are recomputed exactly in 32 bits. Weak scores
   are corrected for the residue composition of both proteins, and a length- and
   database-dependent threshold keeps about 0.1 chance hits per query or fewer.
5. **Distance.** `d = -ln((S - E) / (U - E)) - 0.25 ln(coverage)`, where S is the score, U
   the mean self-score of the aligned regions, E the expected random score, and coverage
   the aligned fraction of the shorter protein.
6. **Species tree.** Median reciprocal-best-hit distances give a species matrix, a
   neighbour-joining tree, and a root placed where root-to-tip variance is least. Each
   species receives a weight from the branch lengths it represents. Trees shallower than a
   minimum depth are stretched so that noise between near-identical genomes stays small.
7. **Clustering.** Clusters start as single proteins and grow by rounds of mutual-best
   merges under average linkage of u. Undetected pairs count as distant. A cluster's rate
   is the summed internal cross-species distance divided by the summed species distance,
   with a small contribution from a conservative per-protein estimate. A merge needs
   `ln(u / rate) <= 0.15 + 0.70 (1 - w)`, where w is the weight of the species present in
   both clusters. Two complete paralogous families (w near 1) are therefore kept apart
   strictly, while a merge is easier when separation would imply many gene losses.
8. **Profile pass.** Clusters covering less than 60% of the species weight are searched
   again with six seeds and low thresholds, then aligned to position-specific profiles of
   candidate clusters. A join requires a score excess over the reversed query of at least
   16 bits (more for large inputs), a lead of 5 bits over the runner-up, 40% coverage and
   limited species overlap. Pairs already well connected by pairwise hits are not revisited.

Ties are resolved by input order, there is no random number, and per-thread results are
stored by protein index, so output does not depend on the number of threads.

## Workflow

`build.sh` compiles `src/*.cpp` into `bin/rootscale`; `run.sh <proteomes.tar> <out.tsv>
<threads>` executes it (and builds first if the binary is missing).

| Stage | Input | Output | Source |
|---|---|---|---|
| Read, mask | tar of `.faa` files | encoded proteins | `src/input.cpp` |
| Scores | prior counts, sampled alignments | substitution scores | `src/scoring.cpp`, `src/prior_counts.h` |
| Candidate search | encoded proteins | target and diagonal lists | `src/search.cpp` |
| Alignment | candidate pairs | scores, coordinates | `src/align.cpp` |
| Hit table, output | alignments, groups | distances, `out.tsv` | `src/main.cpp` |
| Species tree, clustering | hit table | orthogroups | `src/infer.cpp` |
| Profile pass | orthogroups, proteins | merged orthogroups | `src/profile.cpp` |
| Threads, shared types | - | - | `src/util.cpp`, `src/common.h` |

The output has one `group_id<TAB>protein_id` line per protein. Environment variables
named `ROOTSCALE_<parameter>` override defaults and were used only for development.

## References

No code was taken from other programs. These publications informed the design:

- Smith and Waterman 1981; Gotoh 1982: local alignment with affine gaps.
- Rognes 2011: inter-sequence SIMD alignment.
- Ma, Tromp and Li 2002; Buchfink, Xie and Huson 2015: spaced seeds, reduced alphabets.
- Steinegger and Soding 2017: two matches on a diagonal as a prefilter.
- Henikoff and Henikoff 1992, 1994: log-odds scores from aligned blocks, sequence weights.
- Karlin and Altschul 1990; Altschul et al. 1997; Schaffer et al. 2001: score statistics,
  profiles, composition adjustment.
- Wootton and Federhen 1993: low-complexity masking.
- Sonnhammer and Hollich 2005: distance from normalized alignment scores.
- Saitou and Nei 1987: neighbour joining. Thompson, Higgins and Gibson 1994: tree weights.
- Emms and Kelly 2015, 2019: phylogenetic normalization of scores, root-level orthogroups.

## Development results

All measurements use only `../dev/mini` (626 proteins, 6 species, 100 families) or subsets
of it, on an AMD EPYC 7543 with 8 threads available. The tool was built in a separate copy.

Command:

```
run.sh ../dev/mini/proteomes.tar out.tsv 8
python ../score.py ../dev/mini/ids.txt ../dev/mini/truth.tsv out.tsv
```

| Configuration | Weighted pair F1 | Precision | Recall | Exact / split / fused families |
|---|---|---|---|---|
| Default | 0.9957 | 1.0000 | 0.9915 | 98 / 2 / 0 |
| Without profile pass (`ROOTSCALE_RESCUE=0`) | 0.9902 | 1.0000 | 0.9805 | 96 / 4 / 0 |

These scores are optimistic: thresholds were chosen on the same data. In the two families
still split (Anc_4.216, Anc_5.95) the separated proteins had no significant alignment to
their family.

Two kinds of subsets, scored in process with the same metric, were used to choose
parameters because the full set is nearly saturated:

| Subsets of the supplied set | Mean F1 | Mean precision | Mean recall |
|---|---|---|---|
| All 42 combinations of three or more species | 0.9870 | 0.9999 | 0.9746 |
| 40 random subsets keeping 35% to 80% of proteins | 0.9820 | 0.9839 | 0.9805 |

The second kind mimics gene loss. It showed that the first version, which estimated family
rates from the median best hit, merged paralogs when orthologs were missing (mean precision
0.872); the low-quantile, sum-based rate now used corrected most of that. Only about eight
pairs of paralogous families drive this signal, so these thresholds are weakly constrained.

Wall time of `run.sh` on the full development set, median of 15 runs:

| Threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Seconds | 0.399 | 0.217 | 0.126 | 0.081 |

Peak resident memory was about 33 MiB.

Checks on the same data: identical output for 1, 2, 5, 8 and 16 threads, for the portable
code without AVX2, and for builds that force position wrap-around and exact rescoring; no
reports from address, undefined-behaviour and thread sanitizers; valid output for one and
two species, a single protein, very short and empty sequences, and wrapped CRLF FASTA.
Forcing small index blocks changes candidate selection slightly (F1 0.9968 with
`ROOTSCALE_BLOCKSEQ=100`).

Failures and trade-offs seen during development: a diagonal distance of 4 instead of 100
lowered F1 (0.971 against 0.985 at that stage) for almost no time saved at this size; wider
alignment bands cost time without improving F1; a penalty on fast family rates did not help
and was removed.

## Limits

- **Not measured:** accuracy, run time and memory on complete proteomes. Only the supplied
  small set may be used for tests, and no larger input was generated or downloaded. The
  multi-block code path was exercised only by shrinking block sizes.
- **Not measured:** comparison with other orthology programs, which were not available here.
- Stricter settings that larger databases impose were emulated on the development set
  (`ROOTSCALE_BITMARGIN=11` with `ROOTSCALE_DIAGW=30` or `12`): F1 was 0.9957 and 0.9941.
  This does not replace a test on a large input.
- Thresholds were tuned on one yeast-like data set. Behaviour on more distant or very
  closely related species is untested.
- The root is inferred from branch lengths. A strongly accelerated lineage can misplace it,
  which shifts the boundary between recent and ancient duplications.
- Duplications shortly before or after the root cannot be separated reliably, and a
  paralog whose family was lost in all other species tends to be merged.
- Clusters are not checked with multiple-alignment gene trees. Gene fusions and proteins
  with several domains are assigned to a single group.
- Pairs beyond the per-species candidate limit (6 to 30, by species count) are not aligned,
  which can split very large lineage-specific expansions.
- Fast alignment needs AVX2; other processors use slower portable code.
