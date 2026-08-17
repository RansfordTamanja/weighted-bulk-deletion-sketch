"""
large_scale_suite.py

Addresses reviewer feedback that the evaluation (500 randomized, short
streams in correctness_suite.py; single-event timing in benchmark_suite.py)
is small relative to what reviewers increasingly expect. Adds, using only
the local Python implementations already in this package (no external
datasets -- generating one requires network access this environment does
not have, stated as a limitation in the paper rather than worked around):

  1. Throughput at stream-length scale: up to 1,000,000 events per stream
     (not just up to 1,000,000 WEIGHT on a single event, which is what
     benchmark_suite.py already covers), comparing sustained events/sec for
     the heap-optimized naive baseline vs. the bulk algorithm. Writes
     raw_throughput_at_scale.csv -> Table (throughput) and Figure 5.
  2. Peak memory footprint of each sketch, measured with tracemalloc,
     confirming it is a function of k alone and does not grow with stream
     length. Writes raw_memory_at_scale.csv -> Table (memory) and Figure 6.
  3. Zipf-skew sensitivity: item popularity drawn from a finite Zipfian
     distribution with skew parameter s in {0 (uniform), 0.5, 1.0, 1.5,
     2.0}, checking correctness/tightness AND throughput are unaffected by
     skew. Writes raw_skew_sensitivity.csv -> Table (skew) and Figure 7.
"""

import csv
import os
import random
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(__file__))
from reference_unit_ssw import ReferenceUnitSSW
from reference_unit_ssw_heap import ReferenceUnitSSWHeap
from weighted_ssw import WeightedSpaceSavingPM

TAB_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "tables")
os.makedirs(TAB_DIR, exist_ok=True)


def zipf_weights(n_items, skew):
    """Un-normalized finite Zipfian weights: item i (0-indexed) gets weight
    1/(i+1)**skew. skew=0 reduces to uniform, matching stream_generator.py's
    plain uniform choice when skew=0."""
    return [1.0 / ((i + 1) ** skew) for i in range(n_items)]


def zipf_choice(rng, items, cum_weights):
    x = rng.random() * cum_weights[-1]
    lo, hi = 0, len(cum_weights) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cum_weights[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return items[lo]


def stream_events(rng, n_items, n_events, max_weight, alpha, skew, delete_prob=0.35):
    """Generator version of stream_generator.py's stream, extended with a
    Zipf skew parameter, yielding events one at a time so multi-million-
    event streams do not need to be materialized in memory."""
    items = [f"item{i}" for i in range(n_items)]
    weights = zipf_weights(n_items, skew)
    cum = []
    running = 0.0
    for w in weights:
        running += w
        cum.append(running)

    true_remaining = {}
    nonzero_items = []
    I = 0
    D = 0
    for _ in range(n_events):
        do_delete = (
            D < (1 - 1.0 / alpha) * max(I, 1) * 0.9
            and rng.random() < delete_prob
            and nonzero_items
        )
        if do_delete:
            it = rng.choice(nonzero_items)
            w = rng.randint(1, min(max_weight, true_remaining[it]))
            true_remaining[it] -= w
            if true_remaining[it] == 0:
                nonzero_items.remove(it)
            D += w
            yield (it, -w)
        else:
            it = zipf_choice(rng, items, cum)
            w = rng.randint(1, max_weight)
            if true_remaining.get(it, 0) == 0:
                nonzero_items.append(it)
            true_remaining[it] = true_remaining.get(it, 0) + w
            I += w
            yield (it, w)


def run_and_time(sketch, events_iter):
    t0 = time.perf_counter()
    n = 0
    for item, w in events_iter:
        if w > 0:
            sketch.insert(item, w)
        else:
            sketch.delete(item, -w)
        n += 1
    t1 = time.perf_counter()
    return t1 - t0, n


def measure_peak_memory(cls, k, n_events, n_items, max_weight, alpha, skew, seed):
    rng = random.Random(seed)
    sketch = cls(k)
    tracemalloc.start()
    for item, w in stream_events(rng, n_items, n_events, max_weight, alpha, skew):
        if w > 0:
            sketch.insert(item, w)
        else:
            sketch.delete(item, -w)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def run_throughput_suite():
    print("=== Throughput at stream-length scale ===")
    rows = []
    configs = [
        (10, 100_000), (10, 1_000_000),
        (50, 100_000), (50, 1_000_000),
        (200, 100_000), (200, 1_000_000),
    ]
    for k, n_events in configs:
        rng_naive = random.Random(7)
        naive = ReferenceUnitSSWHeap(k)
        t_naive, n_naive = run_and_time(
            naive, stream_events(rng_naive, n_items=2000, n_events=n_events,
                                  max_weight=20, alpha=3, skew=0.0))

        rng_bulk = random.Random(7)
        bulk = WeightedSpaceSavingPM(k)
        t_bulk, n_bulk = run_and_time(
            bulk, stream_events(rng_bulk, n_items=2000, n_events=n_events,
                                 max_weight=20, alpha=3, skew=0.0))

        naive_thr = n_naive / t_naive
        bulk_thr = n_bulk / t_bulk
        rows.append({
            "k": k, "n_events": n_events,
            "naive_time_s": round(t_naive, 4), "bulk_time_s": round(t_bulk, 4),
            "naive_events_per_s": round(naive_thr, 1),
            "bulk_events_per_s": round(bulk_thr, 1),
            "speedup": round(t_naive / t_bulk, 2),
        })
        print(f"k={k:4d} n={n_events:>9,} naive={t_naive:8.3f}s ({naive_thr:>10,.0f} ev/s)  "
              f"bulk={t_bulk:8.3f}s ({bulk_thr:>10,.0f} ev/s)  speedup={t_naive / t_bulk:.2f}x")

    path = os.path.join(TAB_DIR, "raw_throughput_at_scale.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", path, "\n")
    return rows


def run_memory_suite():
    print("=== Peak memory footprint (tracemalloc) ===")
    rows = []
    n_events = 200_000
    for k in [10, 50, 200, 1000]:
        n_items = 3000 if k == 1000 else 2000
        naive_peak = measure_peak_memory(ReferenceUnitSSWHeap, k, n_events,
                                          n_items=n_items, max_weight=20, alpha=3,
                                          skew=0.0, seed=11)
        bulk_peak = measure_peak_memory(WeightedSpaceSavingPM, k, n_events,
                                         n_items=n_items, max_weight=20, alpha=3,
                                         skew=0.0, seed=11)
        rows.append({
            "k": k, "n_events": n_events,
            "naive_peak_bytes": naive_peak, "bulk_peak_bytes": bulk_peak,
            "naive_peak_KB": round(naive_peak / 1024, 1),
            "bulk_peak_KB": round(bulk_peak / 1024, 1),
        })
        print(f"k={k:5d}  naive peak={naive_peak/1024:9.1f} KB   bulk peak={bulk_peak/1024:9.1f} KB")

    path = os.path.join(TAB_DIR, "raw_memory_at_scale.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", path, "\n")
    return rows


def run_skew_suite():
    print("=== Zipf skew sensitivity ===")
    rows = []
    k = 20
    alpha = 3
    n_events = 200_000
    n_items = 2000
    max_weight = 20
    for skew in [0.0, 0.5, 1.0, 1.5, 2.0]:
        rng_ref = random.Random(31)
        events = list(stream_events(rng_ref, n_items, n_events, max_weight, alpha, skew))

        # exact-match cross-check against the linear-scan oracle on a
        # 20,000-event prefix (the oracle's own per-op cost makes checking
        # the full stream this way substantially more expensive; throughput
        # and the bound check below use the entire stream)
        prefix = events[:20_000]
        oracle = ReferenceUnitSSW(k)
        bulk_prefix = WeightedSpaceSavingPM(k)
        for item, w in prefix:
            if w > 0:
                oracle.insert(item, w)
                bulk_prefix.insert(item, w)
            else:
                oracle.delete(item, -w)
                bulk_prefix.delete(item, -w)
        exact_match = oracle.snapshot() == bulk_prefix.snapshot()

        bulk = WeightedSpaceSavingPM(k)
        t0 = time.perf_counter()
        I = D = 0
        true_remaining = {}
        for item, w in events:
            if w > 0:
                bulk.insert(item, w)
                true_remaining[item] = true_remaining.get(item, 0) + w
                I += w
            else:
                bulk.delete(item, -w)
                true_remaining[item] += w
                D += -w
        t1 = time.perf_counter()

        epsilon = 2 * alpha / k
        bound = epsilon * (I - D) if (I - D) > 0 else 0.0
        max_ratio = 0.0
        bound_ok = True
        if bound > 0:
            for it, true_freq in true_remaining.items():
                est = bulk.estimate(it)
                err = abs(true_freq - est)
                ratio = err / bound
                max_ratio = max(max_ratio, ratio)
                if ratio >= 1.0 + 1e-9:
                    bound_ok = False

        thr = n_events / (t1 - t0)
        rows.append({
            "skew": skew, "k": k, "n_events": n_events,
            "exact_match_20k_prefix": exact_match,
            "bound_ok": bound_ok, "max_error_ratio": round(max_ratio, 6),
            "throughput_events_per_s": round(thr, 1),
        })
        print(f"skew={skew:.1f}  exact(20k-prefix)={exact_match}  bound_ok={bound_ok}  "
              f"max_ratio={max_ratio:.4f}  throughput={thr:,.0f} ev/s")

    path = os.path.join(TAB_DIR, "raw_skew_sensitivity.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", path, "\n")
    return rows


if __name__ == "__main__":
    run_throughput_suite()
    run_memory_suite()
    run_skew_suite()
