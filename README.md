# Beyond Unit Updates: Weight-Independent SpaceSaving+/- — Full Experimental Suite

Complete, reproducible Python implementation, correctness validation,
adversarial testing, large-scale benchmarks, figures, and tables supporting
the paper *"Beyond Unit Updates: A Weight-Independent Algorithm for
SpaceSaving+/- in the Bounded Deletion Model."*

## What's in this package

```
src/                    All source code (see "Module guide" below)
outputs/figures/        7 paper-ready PNG figures
outputs/tables/         8 paper-ready tables (CSV + Markdown) + raw data CSVs
```

## Module guide

| File | Role |
|---|---|
| `reference_unit_ssw.py` | Linear-scan (O(k) per unit op) faithful implementation of the original paper's Algorithms 1, 2, and 4. Used as the correctness cross-check oracle in `correctness_suite.py`, `adversarial_suite.py`, and the exact-match check in `large_scale_suite.py` (fine for small-scale exact-equivalence testing; not used for timing). |
| `reference_unit_ssw_heap.py` | Heap-optimized (O(log k) per unit op, via lazy deletion over a min-heap on counts and a max-heap on errors) implementation of the same algorithm, matching Section 3.6 of the original paper. **This is the fair "naive" baseline used for all timing and memory benchmarks** — using the O(k) linear-scan version as the speed baseline would artificially inflate the reported speedup against a strawman rather than the paper's own best implementation. |
| `weighted_ssw.py` | The new algorithm: `WeightedSpaceSavingPM`, the O(k log k)-per-event, weight-independent bulk generalization (water-filling deletion). |
| `stream_generator.py` | Generates valid weighted bounded-deletion streams, shared by correctness testing and benchmarking. |
| `correctness_suite.py` | Runs a 500-configuration correctness grid (5 sketch sizes × 5 deletion ratios × 5 weight ranges × 4 seeds), checking exact state equivalence, aggregate invariant equivalence, and the paper's actual Theorem 1 error bound. Writes `raw_correctness_results.csv`. |
| `benchmark_suite.py` | Measures (A) latency vs. weight for 3 sketch sizes, and (B) latency vs. sketch size at fixed large weight. Writes `raw_latency_vs_weight.csv` and `raw_scaling_vs_k.csv`. |
| `adversarial_suite.py` | **New.** Four families of *engineered* (not randomly sampled) worst-case streams — MAX-TIE, MAX-RATIO, MAX-ERROR, MAX-WEIGHT-BURST — targeting tie-breaking, the deletion-ratio ceiling, and the feasibility boundary directly. 20 configurations per family (5 sketch sizes × 4 α values), 80 total. Checks the Theorem 1 bound against each stream's own *effective* α (the smallest α the stream actually satisfies), not the nominal one, for the three families not specifically engineered to sit at the deletion-ratio ceiling — reporting against the nominal α there would silently check the guarantee outside its own precondition. Writes `raw_adversarial_results.csv`. |
| `large_scale_suite.py` | **New.** Three experiments beyond the per-event latency benchmarks: (1) sustained throughput over streams of up to 1,000,000 events at small per-event weights, comparing naive vs. bulk; (2) peak memory footprint via `tracemalloc`; (3) sensitivity to item popularity skew (finite Zipfian, skew parameter 0–2.0). Writes `raw_throughput_at_scale.csv`, `raw_memory_at_scale.csv`, `raw_skew_sensitivity.csv`. No real-world trace is used — this environment has no network access to obtain one, stated as a limitation in the paper rather than worked around. |
| `plotting.py` | Generates all 7 figures from the CSVs above. |
| `make_tables.py` | Generates all 8 paper-ready tables (CSV + Markdown) from the raw CSVs. |

## Reproducing

```bash
cd src
python3 correctness_suite.py    # ~5s,   writes raw_correctness_results.csv
python3 benchmark_suite.py      # ~16s,  writes raw_latency_vs_weight.csv, raw_scaling_vs_k.csv
python3 adversarial_suite.py    # ~1s,   writes raw_adversarial_results.csv
python3 large_scale_suite.py    # ~3min, writes raw_throughput_at_scale.csv, raw_memory_at_scale.csv, raw_skew_sensitivity.csv
python3 plotting.py             # generates all 7 figures
python3 make_tables.py          # generates all 8 tables
```

All randomness is seeded; results are exactly reproducible. `large_scale_suite.py`
is the slow one — it runs streams of up to a million events through both the
naive heap baseline and the bulk algorithm, and separately runs
`tracemalloc`-instrumented passes for the memory measurements. If you need it
faster, the three experiments (`run_throughput_suite()`, `run_memory_suite()`,
`run_skew_suite()`) can be called independently.

## Figures

| File | Content |
|---|---|
| `fig1_latency_vs_weight.png` | Log-log latency vs. weight, naive vs. bulk, per sketch size $k$. |
| `fig2_speedup_vs_weight.png` | Log-y speedup vs. weight, per $k$. |
| `fig3_scaling_vs_k.png` | Bulk latency vs. $k$ (fixed large $w$), with a $k\log k$ reference curve. |
| `fig4_error_bound_tightness.png` | Distribution of (observed error / theoretical bound) across the full correctness grid. |
| `fig5_throughput_small_weight.png` | **New.** Sustained throughput (events/sec) over a 1,000,000-event stream, naive vs. bulk, per $k$ — shows the bulk algorithm's advantage crossing over to a *disadvantage* as $k$ grows under small per-event weights. |
| `fig6_memory_footprint.png` | **New.** Peak memory (tracemalloc), naive vs. bulk, per $k$ (log scale). |
| `fig7_skew_sensitivity.png` | **New.** Two panels: bound tightness and throughput vs. Zipf skew parameter $s$. |

## Headline results

**Correctness (Table 1):** 500/500 randomized configurations pass all three
checks — exact per-item state equivalence with the reference oracle (once
tie-break conventions are aligned), aggregate invariant equivalence, and the
paper's own Theorem 1 error bound `|f(i) - f̂(i)| < ε(I-D)`.

**Bound tightness (Table 4):** across all 500 configurations, the observed
maximum estimation error never exceeds 34.1% of the theoretical worst-case
bound (mean 7.4%, median 4.3%) — the proven bound is a real, non-vacuous
guarantee, and both the reference and bulk algorithms achieve *identical*
tightness (since with aligned tie-breaking they compute bit-for-bit
identical sketch states).

**Adversarial streams (Table 5, new):** 80/80 engineered worst-case
configurations across four families pass every check. The maximum observed
error ratio across all of them, 0.270, is *lower* than the 0.341 maximum
already observed across the randomized grid — these engineered patterns
stress tie-breaking and the feasibility boundary far more aggressively than
random sampling, without coming any closer to violating the bound.

**Performance (Tables 2–3, Figures 1–3):** the bulk algorithm's update
latency is flat across six orders of magnitude of deletion weight
(≈7–77 microseconds depending on sketch size, regardless of whether
`w = 10` or `w = 1,000,000`), while the naive (heap-optimized, O(w log k))
baseline scales linearly with `w`, exactly as predicted. At `w = 1,000,000`,
`k = 10`, the bulk algorithm is **≈89,872× faster**. Figure 3 confirms the
bulk algorithm's own cost scales as predicted with sketch size `k` (fitting
cleanly against a `k log₂ k` reference curve) while remaining completely
independent of `w`.

**Throughput and memory at scale (Tables 6–7, Figures 5–6, new):** at small
per-event weights (1–20), the bulk algorithm's throughput advantage is
*not* uniform in `k` — it wins by up to 3.3× at `k=10`/`50`, but *loses* to
the naive baseline (0.67–0.73×) at `k=200`, because the bulk algorithm's
fixed `O(k log k)` sort per event loses to the baseline's `O(w log k)` when
`w` is small and `k` is large. This sharpens rather than undermines the
paper's framing that the algorithm targets the large-`w` regime. Peak
memory stays flat at a few hundred KB to under a megabyte for the bulk
algorithm across `k` from 10 to 1,000; the naive baseline's *measured*
footprint is far larger (9–86 MB) due to its lazily-cleaned heap
accumulating stale entries, a property of this specific reference
implementation rather than of unit-at-a-time processing in general.

**Skew sensitivity (Table 8, Figure 7, new):** correctness and the
theoretical bound hold identically across Zipf skew 0–2.0, as expected.
Bound tightness improves substantially with skew (few hot items dominate,
error nearly vanishes at `s=2.0`), and throughput improves roughly 19.5×
from `s=0` to `s=2.0`, since skewed streams hit the expensive unmonitored
bulk-deletion path far less often.

## A note on the two reference implementations

`reference_unit_ssw.py` (linear scan) and `reference_unit_ssw_heap.py`
(heap-based) are **both faithful implementations of the same published
algorithm**, yet during development they were found to sometimes disagree on
*exact* internal state (though never on the *aggregate* invariants or the
Theorem 1 guarantee). Investigating this discrepancy is what led to the
paper's finding that the original algorithm's tie-breaking rules — for
*both* the insertion-eviction step (which minimum-count item to evict on a
tie) and the deletion step (which maximum-error item to decrement on a
tie) — are left unspecified in the source paper. Any consistent tie-break
policy yields a provably correct algorithm (per Theorem 1), but different
policies can produce different, individually-valid execution traces. This
is documented in the paper as a genuine, if minor, finding, verified
directly through this discrepancy during our own testing rather than
asserted from a close reading alone.

## Honest limitations (carried over from the paper)

- The `O(k log k)` bulk implementation uses a plain sort per event. An
  engineering optimization may reduce this further using an
  incrementally-maintained order-statistics structure (e.g., a Fenwick tree
  over error rank) toward the tight `O(log k)` matching the original
  algorithm's own per-operation complexity class; we have not implemented
  or benchmarked this variant, and doing so correctly would require care
  in how insertions (which also modify error values via eviction) interact
  with such a structure.
- No real-world deletion trace is used anywhere in this package, including
  in the large-scale suite — this environment has no network access to
  obtain one. All streams, including the adversarial and million-event
  ones, are synthetic.
- Novelty verification for this specific weighted-update extension consists
  of a close reading of the source paper plus one subsequent targeted
  search — not a systematic literature review of 2022–2026 follow-up work.
- The dyadic quantile-sketch extension in the original paper (Section 4 of
  Zhao et al.) is not addressed here.
- Mergeability of the resulting weighted, bounded-deletion sketch has not
  been examined.
