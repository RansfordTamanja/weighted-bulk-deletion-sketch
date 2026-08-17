"""
weighted_ssw.py

An efficient generalization of SpaceSaving+/- (Zhao et al., PVLDB 2021) to
WEIGHTED stream updates -- an explicitly out-of-scope case in the original
paper ("we focus on the unit updates model... others consider the scenario
of weighted updates... we focus on the unit updates model"). Unrolling a
weight-w update into w unit operations (reference_unit_ssw.py) inherits
correctness for free but costs O(w log k) time. This module gives an
O(k log k) algorithm (independent of w) for the hard case -- a weighted
deletion of an UNMONITORED item -- via a "water-filling" equivalence
argument, and is tested to produce EXACTLY the same sketch state as the
unit-by-unit reference.

THE KEY ARGUMENT (see accompanying writeup for the full proof):
  Repeating the paper's Algorithm 4 rule ("decrement the count and error of
  whichever monitored item currently has the largest error, by 1") w times
  in a row is equivalent to lowering a common "water level" T and reducing
  every item's error (and its count, by the same amount) down to
  max(error_i, T), with an integer remainder taken from items at the
  boundary. This is the classical "repeatedly shave the tallest stack" <->
  "water-filling" equivalence, and it holds here because the paper's own
  correctness proof (Lemma 9, Theorem 4/5) depends ONLY on the AGGREGATE
  amount by which the sum of errors is reduced (which must equal w), not on
  which specific item absorbed each unit -- "always take from current max"
  is itself just an internal bookkeeping heuristic in the original
  algorithm, not something any downstream correctness argument depends on
  the identity of.

  Feasibility (sum of errors is always >= w before this event) follows
  directly from the paper's own Lemma 4: sum_i error_i is an upper bound on
  the sum of true frequencies of all unmonitored items, and w can only be as
  large as the (unmonitored) deleted item's remaining true frequency, which
  is at most that sum.
"""

import bisect


class WeightedSpaceSavingPM:
    def __init__(self, k):
        self.k = k
        self.count = {}   # item -> count
        self.error = {}   # item -> error

    def insert(self, item, w):
        if w <= 0:
            raise ValueError("insertion weight must be positive")
        if item in self.count:
            self.count[item] += w
        elif len(self.count) < self.k:
            self.count[item] = w
            self.error[item] = 0
        else:
            m = min(self.count, key=lambda it: self.count[it])
            min_count = self.count[m]
            del self.count[m]
            del self.error[m]
            self.count[item] = min_count + w
            self.error[item] = min_count

    def delete(self, item, w):
        if w <= 0:
            raise ValueError("deletion weight must be positive")
        if item in self.count:
            self.count[item] -= w
            return
        self._bulk_waterfill_delete(w)

    def _bulk_waterfill_delete(self, w):
        """
        Reduce the sum of errors across the sketch by exactly w, always
        taking from the currently-largest error(s) first (water-filling),
        exactly reproducing what w repetitions of the paper's Algorithm 4
        would do to the multiset of (count, error) pairs.

        Water-filling fact used here: reducing the top of a sorted-descending
        sequence by a total mass w is equivalent to finding the SMALLEST
        integer threshold T such that clipping every value above T down to T
        removes AT MOST w (mass_above(T) <= w), then taking the remaining
        (w - mass_above(T)) units one-by-one from among the items that were
        clipped to T (reducing that many of them to T-1).
        """
        items = list(self.error.keys())
        if not items:
            raise RuntimeError("delete on unmonitored item with empty sketch")
        errors = [self.error[it] for it in items]
        order = sorted(range(len(items)), key=lambda i: -errors[i])
        sorted_errors = [errors[i] for i in order]

        total_available = sum(sorted_errors)
        if w > total_available:
            raise RuntimeError(
                f"infeasible bulk deletion: w={w} exceeds total error budget "
                f"{total_available}; the input stream violates validity."
            )

        n = len(sorted_errors)
        prefix = [0] * (n + 1)
        for i in range(n):
            prefix[i + 1] = prefix[i] + sorted_errors[i]
        neg_sorted = [-e for e in sorted_errors]

        def mass_above(T):
            # number of items with error_i > T, and their total mass above T
            idx = bisect.bisect_right(neg_sorted, -T - 1)
            return prefix[idx] - idx * T, idx

        lo, hi = 0, sorted_errors[0]
        while lo < hi:
            mid = (lo + hi) // 2
            m_val, _ = mass_above(mid)
            if m_val <= w:
                hi = mid
            else:
                lo = mid + 1
        T = lo
        mass_T, idx_T = mass_above(T)
        leftover = w - mass_T
        # eligible items for the leftover unit(s): anything with CURRENT
        # (post-clip) value >= T, i.e. original value >= T (not just > T) --
        # ties sitting exactly at T are equally valid candidates for the
        # next unit of reduction.
        idx_at_least_T = bisect.bisect_right(neg_sorted, -T)
        assert 0 <= leftover <= idx_at_least_T, (leftover, idx_at_least_T, w, mass_T, T)

        deltas = {}
        for i in range(n):
            it = items[order[i]]
            e = sorted_errors[i]
            deltas[it] = (e - T) if e > T else 0

        # Distribute the integer leftover among items currently sitting at
        # exactly T (after the primary clip), in ORIGINAL dict/iteration
        # order -- this matches the reference oracle's tie-break convention
        # (Python's max() returns the first-encountered maximal element),
        # so that with an identical tie-break rule, both algorithms produce
        # bit-for-bit identical states, not just equivalent aggregates.
        taken = 0
        if leftover > 0:
            for it in items:  # original iteration order, not error-sorted
                if taken >= leftover:
                    break
                if self.error[it] - deltas.get(it, 0) == T:
                    deltas[it] = deltas.get(it, 0) + 1
                    taken += 1

        for it, d in deltas.items():
            if d == 0:
                continue
            self.count[it] -= d
            self.error[it] -= d

    def estimate(self, item):
        return self.count.get(item, 0)

    def snapshot(self):
        return {it: (self.count[it], self.error[it]) for it in self.count}
