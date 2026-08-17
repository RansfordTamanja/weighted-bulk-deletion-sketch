"""
reference_unit_ssw_heap.py

A heap-optimized unit-update implementation of SpaceSaving+/-, matching
Section 3.6 of Zhao et al. (PVLDB 2021): a min-heap over counts (for
insertion eviction) and a max-heap over errors (for deletion of unmonitored
items), each achieving O(log k) per unit operation via the standard "lazy
deletion" pattern (push fresh entries; discard stale ones lazily when
popped, tracked via a per-item version counter).

This -- not the O(k)-per-op linear-scan version in reference_unit_ssw.py --
is the correct, fair O(w log k) baseline for benchmarking against: the
linear-scan version is a simpler reference used purely for correctness
cross-checking (where O(k) per unit op does not matter at the small scales
correctness testing needs), but using it as the "naive" baseline for
performance comparisons would artificially inflate the bulk algorithm's
measured speedup relative to what the paper's own best implementation
actually achieves. This module is what benchmark_suite.py times against.
"""

import heapq


class ReferenceUnitSSWHeap:
    def __init__(self, k):
        self.k = k
        self.count = {}       # item -> count
        self.error = {}       # item -> error
        self.version = {}     # item -> version counter, for lazy heap deletion
        self.count_heap = []  # entries: (count, item, version)
        self.error_heap = []  # entries: (-error, item, version)  [max-heap via negation]

    def _bump(self, item):
        self.version[item] = self.version.get(item, 0) + 1
        return self.version[item]

    def _push_count(self, item):
        v = self.version[item]
        heapq.heappush(self.count_heap, (self.count[item], item, v))

    def _push_error(self, item):
        v = self.version[item]
        heapq.heappush(self.error_heap, (-self.error[item], item, v))

    def _pop_min_count_item(self):
        while self.count_heap:
            c, item, v = heapq.heappop(self.count_heap)
            if item in self.count and self.version[item] == v and self.count[item] == c:
                return item
            # stale entry (item since updated or evicted) -- discard
        raise RuntimeError("count_heap exhausted unexpectedly")

    def _peek_max_error_item(self):
        while self.error_heap:
            neg_e, item, v = self.error_heap[0]
            if item in self.error and self.version[item] == v and self.error[item] == -neg_e:
                return item
            heapq.heappop(self.error_heap)  # discard stale
        raise RuntimeError("error_heap exhausted unexpectedly")

    def insert_unit(self, item):
        if item in self.count:
            self.count[item] += 1
            self._bump(item)
            self._push_count(item)
            self._push_error(item)  # error unchanged, but version bumped;
            # push a fresh entry so old (now-stale-by-version) entries get
            # discarded lazily without affecting correctness.
        elif len(self.count) < self.k:
            self.count[item] = 1
            self.error[item] = 0
            self.version[item] = 0
            self._push_count(item)
            self._push_error(item)
        else:
            m = self._pop_min_count_item()
            min_count = self.count[m]
            del self.count[m]
            del self.error[m]
            del self.version[m]
            self.count[item] = min_count + 1
            self.error[item] = min_count
            self.version[item] = 0
            self._push_count(item)
            self._push_error(item)

    def delete_unit(self, item):
        if item in self.count:
            self.count[item] -= 1
            self._bump(item)
            self._push_count(item)
            self._push_error(item)
        else:
            j = self._peek_max_error_item()
            self.count[j] -= 1
            self.error[j] -= 1
            self._bump(j)
            self._push_count(j)
            self._push_error(j)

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
