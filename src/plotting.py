"""
plotting.py

Generates all figures for the paper from the CSVs produced by
correctness_suite.py, benchmark_suite.py, adversarial_suite.py, and
large_scale_suite.py:

  fig1_latency_vs_weight.png   -- log-log latency vs weight, naive vs bulk,
                                   one line pair per sketch size k
  fig2_speedup_vs_weight.png   -- log-y speedup vs weight, per k
  fig3_scaling_vs_k.png        -- bulk latency vs k (fixed large w), with a
                                   k*log(k) reference curve
  fig4_error_bound_tightness.png -- distribution of (observed error /
                                   theoretical bound) across the full
                                   correctness grid, for both sketches
  fig5_throughput_small_weight.png -- sustained throughput (events/sec) over
                                   a 1,000,000-event stream, naive vs bulk,
                                   per sketch size k; shows the bulk
                                   algorithm's advantage crossing over to a
                                   disadvantage as k grows under small
                                   per-event weights
  fig6_memory_footprint.png    -- peak memory (tracemalloc), naive vs bulk,
                                   per sketch size k (log scale)
  fig7_skew_sensitivity.png    -- two panels: bound tightness and throughput
                                   vs. Zipf skew parameter s
"""

import csv
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TAB_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "tables")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _read_csv(name):
    path = os.path.join(TAB_DIR, name)
    with open(path) as f:
        reader = csv.DictReader(f)
        return list(reader)


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="both", alpha=0.3, linestyle="--")


PALETTE = {10: "#2E5EAA", 50: "#D9534F", 200: "#5CB85C"}


def fig_latency_vs_weight():
    rows = _read_csv("raw_latency_vs_weight.csv")
    k_values = sorted(set(int(r["k"]) for r in rows))

    fig, ax = plt.subplots(figsize=(7, 5))
    for k in k_values:
        sub = sorted([r for r in rows if int(r["k"]) == k], key=lambda r: int(r["w"]))
        w = [int(r["w"]) for r in sub]
        naive = [float(r["naive_time_s"]) for r in sub]
        bulk = [float(r["bulk_time_s"]) for r in sub]
        color = PALETTE.get(k, None)
        ax.plot(w, naive, marker="o", linestyle="-", color=color, label=f"naive, k={k}")
        ax.plot(w, bulk, marker="s", linestyle="--", color=color, label=f"bulk, k={k}", alpha=0.7)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Deletion weight $w$")
    ax.set_ylabel("Update latency (seconds)")
    ax.set_title("Single-Event Deletion Latency vs. Weight")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_latency_vs_weight.png"), dpi=200)
    plt.close(fig)


def fig_speedup_vs_weight():
    rows = _read_csv("raw_latency_vs_weight.csv")
    k_values = sorted(set(int(r["k"]) for r in rows))

    fig, ax = plt.subplots(figsize=(7, 5))
    for k in k_values:
        sub = sorted([r for r in rows if int(r["k"]) == k], key=lambda r: int(r["w"]))
        w = [int(r["w"]) for r in sub]
        speedup = [float(r["speedup"]) for r in sub]
        color = PALETTE.get(k, None)
        ax.plot(w, speedup, marker="o", color=color, label=f"k={k}")

    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Deletion weight $w$")
    ax.set_ylabel("Speedup (naive time / bulk time)")
    ax.set_title("Bulk Algorithm Speedup vs. Weight")
    ax.legend(fontsize=9, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_speedup_vs_weight.png"), dpi=200)
    plt.close(fig)


def fig_scaling_vs_k():
    rows = _read_csv("raw_scaling_vs_k.csv")
    rows = sorted(rows, key=lambda r: int(r["k"]))
    k = np.array([int(r["k"]) for r in rows])
    bulk = np.array([float(r["bulk_time_s"]) for r in rows])

    # fit bulk_time ~= C * k * log2(k) to show the predicted scaling shape
    klogk = k * np.log2(k)
    C = np.sum(bulk * klogk) / np.sum(klogk ** 2)
    fitted = C * klogk

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(k, bulk * 1000, marker="s", color="#5CB85C", label="bulk algorithm (measured)")
    ax.plot(k, fitted * 1000, linestyle=":", color="gray", label=r"fitted $C \cdot k\log_2 k$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sketch size $k$")
    ax.set_ylabel("Update latency (milliseconds)")
    ax.set_title("Bulk Algorithm Latency vs. Sketch Size\n(fixed weight $w=100{,}000$)")
    ax.legend(fontsize=9, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_scaling_vs_k.png"), dpi=200)
    plt.close(fig)


def fig_error_bound_tightness():
    rows = _read_csv("raw_correctness_results.csv")
    ref_ratios = [float(r["max_error_ratio_ref"]) for r in rows if float(r["bound"]) > 0]
    weighted_ratios = [float(r["max_error_ratio_weighted"]) for r in rows if float(r["bound"]) > 0]

    fig, ax = plt.subplots(figsize=(7, 5))
    bins = np.linspace(0, 1, 26)
    ax.hist(ref_ratios, bins=bins, alpha=0.55, label="reference (unit, heap)", color="#D9534F")
    ax.hist(weighted_ratios, bins=bins, alpha=0.55, label="bulk (weighted)", color="#2E5EAA")
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1, label="theoretical bound (ratio=1)")
    ax.set_xlabel(r"Observed max error / theoretical bound $\epsilon(I-D)$")
    ax.set_ylabel("Number of configurations")
    ax.set_title(f"Theorem 1 Bound Tightness Across {len(rows)} Random Configurations")
    ax.legend(fontsize=9, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_error_bound_tightness.png"), dpi=200)
    plt.close(fig)


def fig_throughput_crossover():
    rows = _read_csv("raw_throughput_at_scale.csv")
    rows_1m = [r for r in rows if int(r["n_events"]) == 1_000_000]
    rows_1m.sort(key=lambda r: int(r["k"]))
    k = [int(r["k"]) for r in rows_1m]
    naive = [float(r["naive_events_per_s"]) for r in rows_1m]
    bulk = [float(r["bulk_events_per_s"]) for r in rows_1m]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(k, naive, marker="o", color="#D9534F", label="naive (heap-optimized)")
    ax.plot(k, bulk, marker="s", color="#2E5EAA", label="bulk algorithm")
    ax.set_xlabel("Sketch size $k$")
    ax.set_ylabel("Throughput (events/second)")
    ax.set_title("Sustained Throughput over a 1,000,000-Event Stream\n(small per-event weights, 1-20)")
    ax.legend(fontsize=9, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_throughput_small_weight.png"), dpi=200)
    plt.close(fig)


def fig_memory_footprint():
    rows = _read_csv("raw_memory_at_scale.csv")
    rows = sorted(rows, key=lambda r: int(r["k"]))
    k = [int(r["k"]) for r in rows]
    naive_kb = [float(r["naive_peak_KB"]) for r in rows]
    bulk_kb = [float(r["bulk_peak_KB"]) for r in rows]

    x = np.arange(len(k))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, naive_kb, width, color="#D9534F", label="naive (heap-optimized)")
    ax.bar(x + width / 2, bulk_kb, width, color="#2E5EAA", label="bulk algorithm")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in k])
    ax.set_xlabel("Sketch size $k$")
    ax.set_ylabel("Peak memory (KB, log scale)")
    ax.set_title("Peak Memory Footprint (tracemalloc)")
    ax.legend(fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_memory_footprint.png"), dpi=200)
    plt.close(fig)


def fig_skew_sensitivity():
    rows = _read_csv("raw_skew_sensitivity.csv")
    rows = sorted(rows, key=lambda r: float(r["skew"]))
    skew = [float(r["skew"]) for r in rows]
    ratio = [float(r["max_error_ratio"]) for r in rows]
    throughput = [float(r["throughput_events_per_s"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    ax1.plot(skew, ratio, marker="o", color="#2E5EAA")
    ax1.set_xlabel("Zipf skew $s$")
    ax1.set_ylabel("Max observed error / bound")
    ax1.set_title("Bound Tightness vs. Skew")
    _style(ax1)

    ax2.plot(skew, throughput, marker="s", color="#5CB85C")
    ax2.set_yscale("log")
    ax2.set_xlabel("Zipf skew $s$")
    ax2.set_ylabel("Throughput (events/s, log scale)")
    ax2.set_title("Throughput vs. Skew")
    _style(ax2)

    fig.suptitle("Sensitivity to Item Popularity Skew ($k=20$)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig7_skew_sensitivity.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_latency_vs_weight()
    print("fig1 done")
    fig_speedup_vs_weight()
    print("fig2 done")
    fig_scaling_vs_k()
    print("fig3 done")
    fig_error_bound_tightness()
    print("fig4 done")
    fig_throughput_crossover()
    print("fig5 done")
    fig_memory_footprint()
    print("fig6 done")
    fig_skew_sensitivity()
    print("fig7 done")
