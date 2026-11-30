#!/usr/bin/env python3
"""Plot the CSVs written by runner.py.

  python3 plot.py                      # results/*.csv -> plots/*.png (4 figures)
  python3 plot.py --metric min_s       # less noisy than the median on a shared machine

Figures: for each of allgather and broadcast, completion time vs message size
(fixed ranks) and completion time vs number of ranks (fixed message size).
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
NAMES = {"allgather": "AllGather", "broadcast": "Broadcast"}
ALGO_LABELS = {"ring": "Ring", "recdbl": "Recursive doubling", "swing": "Swing",
               "binary_tree": "Binary tree (pipelined)", "binomial_tree": "Binomial tree"}
SIZE_LABEL = {"allgather": "Message size per rank", "broadcast": "Message size"}


def human(n):
    """1024 -> '1KB', 67108864 -> '64MB'."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:g}{unit}"
        n /= 1024
    return f"{n:g}TB"


def load(csv_path, metric):
    """Return (collective, {algo: [(ranks, bytes, microseconds), ...]}), or (None, {}) if empty."""
    series, coll = defaultdict(list), None
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            coll = row["collective"]
            series[row["algo"]].append((int(row["ranks"]), int(row["bytes"]), float(row[metric]) * 1e6))
    return coll, series


def _draw(csv_path, out_path, metric, x_index, xlabel, title, log_x):
    coll, series = load(csv_path, metric)
    if not series:
        print(f"skip {csv_path}: no data")
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algo, pts in series.items():
        pts.sort(key=lambda t: t[x_index])
        ax.plot([t[x_index] for t in pts], [t[2] for t in pts], marker="o", ms=4,
                label=ALGO_LABELS.get(algo, algo))
    if log_x:
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: human(v)))
        ax.tick_params(axis="x", rotation=45)
    else:
        ax.set_xticks(sorted({t[x_index] for pts in series.values() for t in pts}))
    ax.set_yscale("log")
    ax.set_xlabel(xlabel(coll))
    ax.set_ylabel("Completion time (µs)")
    ax.set_title(title(coll, next(iter(series.values()))[0]))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")
    return out_path


def plot_vs_size(csv_path, out_path, metric="median_s"):
    """x = message size (log2 axis), y = completion time, one line per algorithm."""
    return _draw(csv_path, out_path, metric, 1,
                 lambda c: SIZE_LABEL[c],
                 lambda c, pt: f"{NAMES[c]}: time vs message size ({pt[0]} ranks)", True)


def plot_vs_ranks(csv_path, out_path, metric="median_s"):
    """x = number of ranks, y = completion time, one line per algorithm."""
    return _draw(csv_path, out_path, metric, 0,
                 lambda c: "Number of ranks",
                 lambda c, pt: f"{NAMES[c]}: time vs ranks ({human(pt[1])} message)", False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "plots")
    ap.add_argument("--metric", choices=["median_s", "min_s"], default="median_s")
    args = ap.parse_args()

    args.out.mkdir(exist_ok=True)
    for coll in NAMES:
        for mode, fn in (("sizes", plot_vs_size), ("ranks", plot_vs_ranks)):
            src = args.results / f"{coll}_{mode}.csv"
            if src.exists():
                fn(src, args.out / f"{coll}_{mode}.png", args.metric)
            else:
                print(f"skip {src}: not found (run runner.py first)")


if __name__ == "__main__":
    main()