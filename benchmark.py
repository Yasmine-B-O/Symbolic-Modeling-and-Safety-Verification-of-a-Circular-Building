"""
benchmark.py - runs bench_worker.py for every (method, N) and writes results.csv.

  python benchmark.py            full run   (5 repetitions)
  python benchmark.py --quick    small N, 2 repetitions (sanity check)
  python benchmark.py --reps 3 --out my_results.csv

Each repetition is a separate process (clean memory, no cross-contamination).
One discarded run per (method, N) fills the Numba cache first. Reported
values are medians over the repetitions.
Ranking criteria: largest certified N, then T_total = T_abs + T_ctrl.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime

FULL = {"monolithic": [3, 4, 5, 6, 7, 8],
        "streaming": [3, 4, 5, 6, 7, 8, 9],
        # the proof does not depend on N: several N only to show it
        "certificate": [3, 8, 50, 1000],
        # the maximal controller (all safe inputs per state): exact statistics
        # for any N, explicit table only while it fits in memory (N <= 6)
        "maximal_product": [3, 4, 5, 6, 8, 10, 20, 50],
        "maximal_explicit": [3, 4, 5, 6]}
QUICK = {"monolithic": [3, 4, 5, 6],
         "streaming": [3, 4, 5, 6],
         "certificate": [3, 50],
         "maximal_product": [3, 5, 10],
         "maximal_explicit": [3, 4, 5]}
FIELDS = ["T_abs", "T_jit", "T_ctrl", "peak_mem_MB", "peak_rss_total_MB"]
HEADER = ["N", "method", "T_abs", "T_ctrl", "T_total", "T_jit", "peak_mem_MB",
          "peak_rss_total_MB", "pct_controllable", "safe_pairs", "machine", "cores", "date"]


def run_once(N, method):
    here = os.path.dirname(os.path.abspath(__file__))
    p = subprocess.run([sys.executable, "bench_worker.py", str(N), method],
                       capture_output=True, text=True, cwd=here)
    if p.returncode != 0:
        raise RuntimeError(f"N={N} {method} failed:\n{p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def measure(N, method, reps):
    run_once(N, method)                                   # discarded: fills the Numba cache
    runs = [run_once(N, method) for _ in range(reps)]
    med = {f: statistics.median(r[f] for r in runs) for f in FIELDS}
    med["pct"] = runs[-1]["pct"]                          # deterministic
    med["safe_pairs"] = runs[-1].get("safe_pairs", "NA")
    return med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--methods", default=None, help="comma-separated subset, e.g. monolithic,maximal_product")
    a = ap.parse_args()
    plan = QUICK if a.quick else FULL
    if a.methods:
        plan = {m: plan[m] for m in a.methods.split(",")}
    reps = a.reps or (2 if a.quick else 5)

    machine, cores = platform.node(), os.cpu_count()
    date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new = not os.path.isfile(a.out)
    print(f"machine={machine} cores={cores} reps={reps}")
    print(f"{'method':17s} {'N':>5s} {'T_abs[s]':>10s} {'T_ctrl[s]':>11s} "
          f"{'mem[MB]':>9s} {'%ctrl':>6s}  safe pairs")

    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        for method, Ns in plan.items():
            for N in Ns:
                try:
                    m = measure(N, method, reps)
                except RuntimeError as e:
                    print(f"{method:17s} {N:5d}  FAILED: {str(e).splitlines()[-1]}")
                    continue
                pct = "NA" if m["pct"] is None else f"{m['pct']:.2f}"
                w.writerow([N, method, f"{m['T_abs']:.6f}", f"{m['T_ctrl']:.6f}",
                            f"{m['T_abs'] + m['T_ctrl']:.6f}", f"{m['T_jit']:.3f}",
                            f"{m['peak_mem_MB']:.2f}", f"{m['peak_rss_total_MB']:.1f}",
                            pct, m["safe_pairs"], machine, cores, date])
                f.flush()
                pairs_txt = "NA" if m["safe_pairs"] == "NA" else f"{float(m['safe_pairs']):.4e}"
                print(f"{method:17s} {N:5d} {m['T_abs']:10.5f} {m['T_ctrl']:11.5f} "
                      f"{m['peak_mem_MB']:9.2f} {pct:>6s}  {pairs_txt}")


if __name__ == "__main__":
    main()