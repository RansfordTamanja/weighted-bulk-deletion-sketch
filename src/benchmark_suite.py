"""
benchmark_suite.py

Measures:
  (A) update latency vs. weight w, for several sketch sizes k --
      demonstrates the O(w log k) naive vs. O(k log k)-independent-of-w
      bulk algorithm behavior (Table/Figure: latency vs weight).
  (B) update latency vs. sketch size k, at a fixed large weight --
      demonstrates the bulk algorithm's k log k dependence in isolation
      (Figure: scaling vs k).

Both write raw timing data to CSV for the paper's tables and figures.
"""

import time
import random
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from reference_unit_ssw_heap import ReferenceUnitSSWHeap as ReferenceUnitSSW
from weighted_ssw import WeightedSpaceSavingPM

TAB_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "tables")
os.makedirs(TAB_DIR, exist_ok=True)


def prepare_sketch_with_budget(cls, k, needed_error_budget, seed=42):
    """
    Directly constructs a valid sketch state with total error budget >=
    needed_error_budget, WITHOUT going through insert() -- going through
    insert() would itself take O(budget) time for the heap-based unit
    reference, which would conflate "setup cost" with the delete cost we
    actually want to measure. Direct construction is O(k) regardless of
    the budget requested, for both the naive and bulk sketch classes.
    """
    rng = __import__("random").Random(seed)
    per_item_error = needed_error_budget // k + 1
    s = cls(k)
    for i in range(k):
        item = f"prefill{i}"
        error_i = per_item_error
        count_i = error_i + rng.randint(1, 20)  # count >= error, as required
        s.count[item] = count_i
        s.error[item] = error_i
        if hasattr(s, "version"):
            s.version[item] = 0
            s._push_count(item)
            s._push_error(item)
    return s


def time_one_delete(cls, k, w, trials=3):
    times = []
    for t in range(trials):
        s = prepare_sketch_with_budget(cls, k, needed_error_budget=w * 2 + 1000, seed=42 + t)
        t0 = time.perf_counter()
        s.delete("never_seen_item", w)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return min(times)


def benchmark_latency_vs_weight():
    rows = []
    k_values = [10, 50, 200]
    w_values = [10, 100, 1_000, 10_000, 100_000, 1_000_000]
    for k in k_values:
        for w in w_values:
            naive_t = time_one_delete(ReferenceUnitSSW, k, w)
            bulk_t = time_one_delete(WeightedSpaceSavingPM, k, w)
            speedup = naive_t / bulk_t if bulk_t > 0 else float("inf")
            rows.append({"k": k, "w": w, "naive_time_s": naive_t,
                         "bulk_time_s": bulk_t, "speedup": speedup})
            print(f"k={k:>4} w={w:>9} naive={naive_t:.6f}s bulk={bulk_t:.6f}s speedup={speedup:.1f}x")

    path = os.path.join(TAB_DIR, "raw_latency_vs_weight.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", path)
    return rows


def benchmark_scaling_vs_k():
    rows = []
    w = 100_000
    k_values = [5, 10, 20, 50, 100, 200, 500, 1000]
    for k in k_values:
        naive_t = time_one_delete(ReferenceUnitSSW, k, w)
        bulk_t = time_one_delete(WeightedSpaceSavingPM, k, w)
        rows.append({"k": k, "w": w, "naive_time_s": naive_t, "bulk_time_s": bulk_t})
        print(f"k={k:>5} naive={naive_t:.6f}s bulk={bulk_t:.6f}s")

    path = os.path.join(TAB_DIR, "raw_scaling_vs_k.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", path)
    return rows


if __name__ == "__main__":
    print("=== Latency vs weight (multiple k) ===")
    benchmark_latency_vs_weight()
    print()
    print("=== Scaling vs k (fixed large weight) ===")
    benchmark_scaling_vs_k()
