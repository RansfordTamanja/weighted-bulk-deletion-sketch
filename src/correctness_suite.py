"""
correctness_suite.py

Runs the full correctness validation grid used in the paper's evaluation
section: for many combinations of sketch size k, bounded-deletion ratio
alpha, and per-event weight, generates a random valid stream, runs both the
reference (unit-by-unit) oracle and the new bulk algorithm, and checks:

  1. exact_match       -- per-item (count, error) equality (tie-break aligned)
  2. aggregate_match    -- sum of counts, sum of errors, max error all equal
  3. bound_ok           -- both sketches satisfy Theorem 4's error bound
  4. error_ratio        -- max observed error / theoretical bound, for BOTH
                           sketches (a value in [0,1]; how tight the bound is)

Results are written to outputs/tables/raw_correctness_results.csv for the
paper's correctness table and the bound-tightness figure.
"""

import random
import csv
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from reference_unit_ssw import ReferenceUnitSSW
from weighted_ssw import WeightedSpaceSavingPM
from stream_generator import generate_valid_stream, run_stream

OUT_CSV = os.path.join(os.path.dirname(__file__), "..", "outputs", "tables", "raw_correctness_results.csv")


def evaluate_one(seed, n_items, k, alpha, max_weight, n_events):
    rng = random.Random(seed)
    events, I, D, true_remaining = generate_valid_stream(rng, n_items, n_events, max_weight, alpha)

    ref = run_stream(events, ReferenceUnitSSW(k))
    weighted = run_stream(events, WeightedSpaceSavingPM(k))

    ref_snap = ref.snapshot()
    w_snap = weighted.snapshot()

    exact_match = ref_snap == w_snap

    ref_sum_c = sum(c for c, e in ref_snap.values())
    w_sum_c = sum(c for c, e in w_snap.values())
    ref_sum_e = sum(e for c, e in ref_snap.values())
    w_sum_e = sum(e for c, e in w_snap.values())
    ref_max_e = max((e for c, e in ref_snap.values()), default=0)
    w_max_e = max((e for c, e in w_snap.values()), default=0)
    aggregate_match = (ref_sum_c == w_sum_c and ref_sum_e == w_sum_e
                        and ref_max_e == w_max_e and len(ref_snap) == len(w_snap))

    epsilon = 2 * alpha / k
    bound = epsilon * (I - D) if (I - D) > 0 else 0.0
    max_ratio_ref = 0.0
    max_ratio_weighted = 0.0
    bound_ok = True
    if bound > 0:
        for it, true_freq in true_remaining.items():
            for sketch, ratio_holder in [(ref, "ref"), (weighted, "weighted")]:
                est = sketch.estimate(it)
                err = abs(true_freq - est)
                ratio = err / bound
                if ratio_holder == "ref":
                    max_ratio_ref = max(max_ratio_ref, ratio)
                else:
                    max_ratio_weighted = max(max_ratio_weighted, ratio)
                if ratio >= 1.0 + 1e-9:
                    bound_ok = False

    return {
        "seed": seed, "n_items": n_items, "k": k, "alpha": alpha,
        "max_weight": max_weight, "n_events": n_events, "I": I, "D": D,
        "exact_match": exact_match, "aggregate_match": aggregate_match,
        "bound_ok": bound_ok, "bound": bound,
        "max_error_ratio_ref": max_ratio_ref,
        "max_error_ratio_weighted": max_ratio_weighted,
    }


def main():
    rows = []
    k_values = [2, 5, 10, 20, 50]
    alpha_values = [1.5, 2, 3, 5, 10]
    max_weight_values = [1, 10, 100, 1000, 5000]
    n_seeds_per_config = 4

    for k in k_values:
        for alpha in alpha_values:
            for max_weight in max_weight_values:
                for seed_offset in range(n_seeds_per_config):
                    seed = hash((k, alpha, max_weight, seed_offset)) % (2**31)
                    rng_sizer = random.Random(seed)
                    n_items = rng_sizer.randint(max(5, k), max(10, 2 * k))
                    n_events = rng_sizer.randint(30, 200)
                    row = evaluate_one(seed, n_items, k, alpha, max_weight, n_events)
                    rows.append(row)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n_total = len(rows)
    n_exact = sum(r["exact_match"] for r in rows)
    n_agg = sum(r["aggregate_match"] for r in rows)
    n_bound = sum(r["bound_ok"] for r in rows)
    print(f"Total configurations tested: {n_total}")
    print(f"  exact_match:     {n_exact}/{n_total}")
    print(f"  aggregate_match: {n_agg}/{n_total}")
    print(f"  bound_ok:        {n_bound}/{n_total}")
    print(f"Saved raw results to {OUT_CSV}")


if __name__ == "__main__":
    main()
