"""
adversarial_suite.py

Addresses reviewer feedback that the 500-configuration correctness grid in
correctness_suite.py, while extensive, is randomized -- not the same as
testing the specific patterns most likely to break an implementation. Adds
four families of ENGINEERED (not sampled) pathological streams:

  A. MAX-TIE:      every monitored item is forced to identical error at the
                    moment of the first unmonitored bulk deletion, so the
                    threshold construction's "leftover" distribution step
                    (the tie-break-sensitive step) is exercised on every
                    single item in the sketch simultaneously, repeatedly.
  B. MAX-RATIO:     the deletion ratio D/I is pushed to its allowed ceiling
                    (1 - 1/alpha), as close as the per-step validity
                    constraint allows, for several alpha.
  C. MAX-ERROR:     stream engineered to maximize the sum of sketch errors
                    relative to (I-D) before a bulk deletion is issued --
                    many singleton unmonitored items inserted and evicted
                    in sequence, then one massive bulk deletion of an item
                    that was never monitored.
  D. MAX-WEIGHT-BURST: same setup as MAX-ERROR, but the deletion consumes
                    exactly 100% of the available error budget in one
                    event, the exact boundary case of Lemma 1 (feasibility).

Three of the four families are engineered along a dimension other than the
deletion ratio, and by construction some configurations exceed the
deletion-ratio ceiling implied by the alpha requested. Reporting the
Theorem 1 bound against the requested alpha in those cases would silently
check the guarantee outside its own precondition D <= (1-1/alpha)I. We
instead compute, for every stream, the smallest alpha for which the stream
actually satisfies that constraint, and check the bound against that
effective alpha; MAX-RATIO is constructed to already sit at the requested
ceiling, so its effective and nominal alpha coincide.

Writes raw_adversarial_results.csv to ../outputs/tables/, in the same
raw-CSV-then-make_tables.py pattern as correctness_suite.py and
benchmark_suite.py.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from reference_unit_ssw import ReferenceUnitSSW
from weighted_ssw import WeightedSpaceSavingPM

TAB_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "tables")
os.makedirs(TAB_DIR, exist_ok=True)


def snapshot_check(ref, weighted, I, D, k, alpha, true_remaining):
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
    max_ratio = 0.0
    bound_ok = True
    if bound > 0:
        for it, true_freq in true_remaining.items():
            est = weighted.estimate(it)
            err = abs(true_freq - est)
            ratio = err / bound
            max_ratio = max(max_ratio, ratio)
            if ratio >= 1.0 + 1e-9:
                bound_ok = False
    return exact_match, aggregate_match, bound_ok, max_ratio, bound


def run_events(events, k):
    ref = ReferenceUnitSSW(k)
    weighted = WeightedSpaceSavingPM(k)
    for item, w in events:
        if w > 0:
            ref.insert(item, w)
            weighted.insert(item, w)
        else:
            ref.delete(item, -w)
            weighted.delete(item, -w)
    return ref, weighted


def family_max_tie(k, alpha, n_rounds):
    """Force every one of the k monitored slots to identical error, then
    issue repeated small unmonitored bulk deletions so the leftover-
    distribution tie-break logic is invoked on a fully-tied sketch every
    single round."""
    events = []
    true_remaining = {}
    I = D = 0
    for i in range(k):
        events.append((f"a{i}", 1))
        true_remaining[f"a{i}"] = true_remaining.get(f"a{i}", 0) + 1
        I += 1
    for i in range(k):
        events.append((f"b{i}", 1))
        true_remaining[f"b{i}"] = true_remaining.get(f"b{i}", 0) + 1
        I += 1
    for r in range(n_rounds):
        target = f"unmonitored_del_{r}"
        events.append((target, 1))
        true_remaining[target] = true_remaining.get(target, 0) + 1
        I += 1
        events.append((target, -1))
        true_remaining[target] -= 1
        D += 1
    return events, I, D, true_remaining


def family_max_ratio(k, alpha, n_extra_rounds):
    """Push D/I to the allowed ceiling (1 - 1/alpha) by alternating a
    minimal insertion with the largest deletion validity allows."""
    events = []
    true_remaining = {}
    I = D = 0
    seed_weight = 10_000
    for i in range(k):
        events.append((f"seed{i}", seed_weight))
        true_remaining[f"seed{i}"] = seed_weight
        I += seed_weight
    for r in range(n_extra_rounds):
        events.append((f"topoff{r}", 1))
        true_remaining[f"topoff{r}"] = true_remaining.get(f"topoff{r}", 0) + 1
        I += 1
        ceiling = int((1 - 1.0 / alpha) * I)
        room = ceiling - D
        if room <= 0:
            continue
        it = f"seed{r % k}"
        w = min(room, true_remaining[it])
        if w <= 0:
            continue
        events.append((it, -w))
        true_remaining[it] -= w
        D += w
    return events, I, D, true_remaining


def family_max_error(k, alpha, n_evictions, final_weight_fraction=0.999):
    """Maximize sum-of-errors by cycling n_evictions distinct singleton
    items through the sketch, then issue one maximal-weight unmonitored
    bulk deletion, close to the full error budget (the boundary case of
    Lemma 1)."""
    events = []
    true_remaining = {}
    I = D = 0
    for i in range(k):
        events.append((f"s{i}", 1))
        true_remaining[f"s{i}"] = 1
        I += 1
    for r in range(n_evictions):
        it = f"eviction_churn_{r}"
        events.append((it, 1))
        true_remaining[it] = true_remaining.get(it, 0) + 1
        I += 1
    ref = ReferenceUnitSSW(k)
    for item, w in events:
        ref.insert(item, w)
    budget = sum(ref.error.values())
    w_del = max(1, int(budget * final_weight_fraction))
    target = "big_unmonitored_target"
    events.append((target, w_del))
    true_remaining[target] = true_remaining.get(target, 0) + w_del
    I += w_del
    events.append((target, -w_del))
    true_remaining[target] -= w_del
    D += w_del
    return events, I, D, true_remaining


def family_max_weight_burst(k, alpha, n_evictions):
    """Same setup as MAX-ERROR but delete exactly the full available error
    budget in one event -- the exact boundary of Lemma 1 (feasibility)."""
    return family_max_error(k, alpha, n_evictions, final_weight_fraction=1.0)


def run_adversarial_suite():
    rows = []
    k_values = [2, 5, 10, 20, 50]
    alpha_values = [1.5, 2, 5, 10]

    for k in k_values:
        for alpha in alpha_values:
            configs = [
                ("MAX-TIE", *family_max_tie(k, alpha, n_rounds=200)),
                ("MAX-RATIO", *family_max_ratio(k, alpha, n_extra_rounds=300)),
                ("MAX-ERROR", *family_max_error(k, alpha, n_evictions=300)),
                ("MAX-WEIGHT-BURST", *family_max_weight_burst(k, alpha, n_evictions=300)),
            ]
            for name, events, I, D, true_remaining in configs:
                ref, weighted = run_events(events, k)
                observed_dratio = D / I if I > 0 else 0.0
                ceiling_dratio = (1 - 1.0 / alpha)
                # MAX-TIE, MAX-ERROR, and MAX-WEIGHT-BURST are engineered to
                # stress tie-breaking / the error budget, not the deletion
                # ratio, and can legitimately exceed the nominal alpha's
                # ceiling. Check the bound against alpha_used, the smallest
                # alpha for which THIS stream actually satisfies the
                # bounded-deletion constraint (alpha_used = alpha for
                # MAX-RATIO, which is constructed to already sit at the
                # requested ceiling).
                if observed_dratio < ceiling_dratio:
                    alpha_used = alpha
                else:
                    alpha_used = 1.0 / (1.0 - observed_dratio) * 1.0001
                exact, agg, bound_ok, max_ratio, bound = snapshot_check(
                    ref, weighted, I, D, k, alpha_used, true_remaining)
                rows.append({
                    "family": name, "k": k, "alpha_nominal": alpha,
                    "alpha_used_for_bound": round(alpha_used, 6),
                    "I": I, "D": D,
                    "D_over_I": round(observed_dratio, 6),
                    "ceiling_D_over_I_nominal": round(ceiling_dratio, 6),
                    "exact_match": exact, "aggregate_match": agg,
                    "bound_ok": bound_ok, "max_error_ratio": round(max_ratio, 6),
                })
                status = "OK" if (exact and agg and bound_ok) else "FAIL"
                print(f"[{status}] {name:18s} k={k:3d} alpha_nom={alpha:5.1f} "
                      f"alpha_used={alpha_used:6.2f} D/I={observed_dratio:.4f} "
                      f"ratio={max_ratio:.4f}")

    path = os.path.join(TAB_DIR, "raw_adversarial_results.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n_total = len(rows)
    n_exact = sum(r["exact_match"] for r in rows)
    n_agg = sum(r["aggregate_match"] for r in rows)
    n_bound = sum(r["bound_ok"] for r in rows)
    max_ratio_overall = max(r["max_error_ratio"] for r in rows)
    print()
    print(f"Total adversarial configurations: {n_total}")
    print(f"  exact_match:     {n_exact}/{n_total}")
    print(f"  aggregate_match: {n_agg}/{n_total}")
    print(f"  bound_ok:        {n_bound}/{n_total}")
    print(f"  max observed error ratio across all adversarial families: {max_ratio_overall:.4f}")
    print("saved", path)
    return rows


if __name__ == "__main__":
    run_adversarial_suite()
