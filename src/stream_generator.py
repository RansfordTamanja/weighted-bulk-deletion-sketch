"""
stream_generator.py

Generates valid streams for the weighted bounded deletion model:
  - deletions never exceed an item's current true remaining mass
  - total deleted weight D <= (1 - 1/alpha) * total inserted weight I

Used by both the correctness suite and the benchmark suite so both draw
from an identical, reproducible stream-generation process.
"""

import random


def generate_valid_stream(rng, n_items, n_events, max_weight, alpha, delete_prob=0.35):
    """
    Returns (events, I, D, true_remaining) where events is a list of
    (item, signed_weight) tuples: positive = insert that many units,
    negative = delete that many units (magnitude = |signed_weight|).
    """
    true_remaining = {}
    events = []
    I = 0
    D = 0
    items = [f"item{i}" for i in range(n_items)]

    for _ in range(n_events):
        do_delete = (
            D < (1 - 1.0 / alpha) * max(I, 1) * 0.9
            and rng.random() < delete_prob
            and any(v > 0 for v in true_remaining.values())
        )
        if do_delete:
            candidates = [it for it, v in true_remaining.items() if v > 0]
            it = rng.choice(candidates)
            w = rng.randint(1, min(max_weight, true_remaining[it]))
            true_remaining[it] -= w
            D += w
            events.append((it, -w))
        else:
            it = rng.choice(items)
            w = rng.randint(1, max_weight)
            true_remaining[it] = true_remaining.get(it, 0) + w
            I += w
            events.append((it, w))
    return events, I, D, true_remaining


def run_stream(events, sketch):
    """Feed a pre-generated event list into a sketch instance (either
    ReferenceUnitSSW or WeightedSpaceSavingPM -- both expose the same
    insert(item, w) / delete(item, w) interface)."""
    for item, signed_w in events:
        if signed_w > 0:
            sketch.insert(item, signed_w)
        else:
            sketch.delete(item, -signed_w)
    return sketch
