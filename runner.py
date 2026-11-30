#!/usr/bin/env python3
"""Benchmark runner: runs build/bench under mpirun and records completion times.

  python3 runner.py                                # all collectives, both sweeps
  python3 runner.py -c broadcast -m sizes --ranks-fixed 8
  python3 runner.py -m ranks --size-fixed 1048576 --mpi-flags "--oversubscribe --allow-run-as-root"

Message size: per-rank contribution for allgather, total message for broadcast.
Results go to results/<collective>_<mode>.csv (median/min over iterations, max across ranks).
"""
import argparse
import csv
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_BIN = ROOT / "build" / "bench"
RESULTS = ROOT / "results"

# collective -> {algorithm: requires power-of-two rank count}
ALGOS = {
    "allgather": {"ring": False, "recdbl": True, "swing": True},
    "broadcast": {"binary_tree": False, "binomial_tree": False},
}
FIELDS = ["collective", "algo", "ranks", "bytes", "median_s", "min_s"]


def is_pow2(n):
    return n > 0 and n & (n - 1) == 0


def run_one(args, coll, algo, ranks, nbytes):
    """Run one configuration; return a result dict. Raises RuntimeError on failure."""
    iters, warmup = (args.iters, 3) if nbytes <= 1 << 20 else (max(args.iters // 4, 3), 1)
    cmd = [args.mpirun, "-np", str(ranks), *shlex.split(args.mpi_flags),
           str(args.bin), coll, algo, str(nbytes), str(iters), str(warmup)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    if p.returncode != 0:
        msgs = [l for l in p.stderr.splitlines() if l.strip() and not l.startswith("---")]
        raise RuntimeError(msgs[0] if msgs else f"exit {p.returncode}")
    return dict(zip(FIELDS, p.stdout.strip().splitlines()[-1].split(",")))


def plan(args, mode):
    """(ranks, bytes) pairs for a sweep: 'sizes' varies bytes, 'ranks' varies rank count."""
    if mode == "sizes":
        sizes = [1 << e for e in range(args.min_exp, args.max_exp + 1)]
        return [(args.ranks_fixed, s) for s in sizes]
    return [(r, args.size_fixed) for r in args.ranks]


def too_big(args, coll, algo, ranks, nbytes):
    """Estimated total RAM across ranks (all ranks run on this machine)."""
    if coll == "broadcast":
        per_rank = nbytes                       # one in/out buffer
    else:
        per_rank = (ranks + 1) * nbytes         # send block + full result
        if algo == "swing":
            per_rank += (ranks + 2) * nbytes    # two staging buffers
    return ranks * per_rank > args.mem_cap_gb * 2**30


def sweep(args, coll, mode):
    out = RESULTS / f"{coll}_{mode}.csv"
    RESULTS.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for algo, needs_pow2 in ALGOS[coll].items():
            for ranks, nbytes in plan(args, mode):
                if needs_pow2 and not is_pow2(ranks):
                    continue
                if too_big(args, coll, algo, ranks, nbytes):
                    print(f"skip {coll}/{algo} np={ranks} bytes={nbytes}: over memory cap")
                    continue
                try:
                    row = run_one(args, coll, algo, ranks, nbytes)
                except (RuntimeError, subprocess.TimeoutExpired) as e:
                    print(f"FAIL {coll}/{algo} np={ranks} bytes={nbytes}: {e}; skipping algorithm")
                    break
                w.writerow(row)
                f.flush()
                print(f"{coll}/{algo} np={ranks} bytes={nbytes}: {float(row['median_s']) * 1e6:.1f} us")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--collective", choices=[*ALGOS, "all"], default="all")
    ap.add_argument("-m", "--mode", choices=["sizes", "ranks", "all"], default="all")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--mpirun", default="mpirun")
    ap.add_argument("--mpi-flags", default="--oversubscribe", help="extra mpirun flags (quoted)")
    ap.add_argument("--min-exp", type=int, default=10, help="smallest size = 2^min_exp bytes (1 KB)")
    ap.add_argument("--max-exp", type=int, default=26, help="largest size = 2^max_exp bytes (64 MB)")
    ap.add_argument("--ranks-fixed", type=int, default=8, help="rank count for the size sweep")
    ap.add_argument("--ranks", type=int, nargs="+", default=list(range(2, 9)), help="rank counts for the rank sweep")
    ap.add_argument("--size-fixed", type=int, default=1 << 20, help="bytes for the rank sweep")
    ap.add_argument("--iters", type=int, default=20, help="timed iterations (a quarter of this above 1 MB)")
    ap.add_argument("--mem-cap-gb", type=float, default=4.0, help="skip runs needing more total RAM than this")
    ap.add_argument("--timeout", type=int, default=300, help="seconds per run")
    args = ap.parse_args()

    if not args.bin.exists():
        sys.exit(f"{args.bin} not found; run `make` first")
    for coll in ALGOS if args.collective == "all" else [args.collective]:
        for mode in ["sizes", "ranks"] if args.mode == "all" else [args.mode]:
            sweep(args, coll, mode)


if __name__ == "__main__":
    main()