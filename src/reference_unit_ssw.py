"""
reference_unit_ssw.py

Faithful, unmodified implementation of SpaceSaving+/- (Zhao, Agrawal, El Abbadi,
Metwally; PVLDB 2021, arXiv:2112.03462), Algorithms 1, 2, and 4, operating
strictly on UNIT updates (weight = +1 for insert, -1 for delete), exactly as
specified in the paper. This is the CORRECTNESS ORACLE: any weighted update of
magnitude w is processed by calling the unit operation w times in a row. This
is slow (O(w) per weighted event) but is, by construction, exactly what the
published algorithm does -- so it is the ground truth our efficient bulk
algorithm (weighted_ssw.py) must exactly reproduce.
"""


class ReferenceUnitSSW:
    def __init__(self, k):
        self.k = k
        self.count = {}   # item -> count
        self.error = {}   # item -> error

    def _min_item(self):
        return min(self.count, key=lambda it: self.count[it])

    def _max_error_item(self):
        return max(self.error, key=lambda it: self.error[it])

    def insert_unit(self, item):
        if item in self.count:
            self.count[item] += 1
        elif len(self.count) < self.k:
            self.count[item] = 1
            self.error[item] = 0
        else:
            m = self._min_item()
            min_count = self.count[m]
            del self.count[m]
            del self.error[m]
            self.count[item] = min_count + 1
            self.error[item] = min_count

    def delete_unit(self, item):
        """item must correspond to a previously-inserted unit (validity is the
        caller's responsibility, as in the paper)."""
        if item in self.count:
            self.count[item] -= 1
            if self.count[item] == 0 and self.error[item] == 0:
                # optional bookkeeping: an item can legitimately sit at 0
                # (still "monitored" per the paper's algorithm -- it isn't
                # evicted just because its count hits 0). We keep it to match
                # the paper's Algorithm 4 exactly (no explicit eviction rule
                # tied to count==0).
                pass
        else:
            j = self._max_error_item()
            self.count[j] -= 1
            self.error[j] -= 1

    def insert(self, item, weight=1):
        for _ in range(weight):
            self.insert_unit(item)

    def delete(self, item, weight=1):
        for _ in range(weight):
            self.delete_unit(item)

    def estimate(self, item):
        return self.count.get(item, 0)

    def snapshot(self):
        return {it: (self.count[it], self.error[it]) for it in self.count}
