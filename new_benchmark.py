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

FULL = {
    "monolithic": [3, 4, 5, 6, 7, 8],
    "streaming": [3, 4, 5, 6, 7, 8, 9],
    # the proof does not depend on N: several N only to show it
    "certificate": [3, 8, 50, 1000],
    # the maximal controller (all safe inputs per state): exact statistics
    # for any N, explicit table only while it fits in memory (N <= 6)
    "maximal_product": [3, 4, 5, 6, 8, 10, 20, 50],
    "maximal_explicit": [3, 4, 5, 6],
    # assume-guarantee compositional synthesis (scales without a 10^N bitset)
    "assume_guarantee": [3, 5, 10, 50, 200],
    # exact global synthesis on the composed model (explicit 10^N bitset)
    "compositional_global": [3, 4, 5],
}
QUICK = {
    "monolithic": [3, 4, 5, 6],
    "streaming": [3, 4, 5, 6],
    "certificate": [3, 50],
    "maximal_product": [3, 5, 10],
    "maximal_explicit": [3, 4, 5],
    "assume_guarantee": [3, 10, 200],
    "compositional_global": [3, 4],
}
FIELDS = ["T_abs", "T_jit", "T_ctrl", "peak_mem_MB", "peak_rss_total_MB"]
HEADER = [
    "N", "method", "T_abs", "T_ctrl", "T_total", "T_jit",
    "peak_mem_MB", "peak_rss_total_MB", "pct_controllable",
    "safe_pairs", "machine", "cores", "date",
]


def _run_assume_guarantee_once(N, block_size=2, epsilon=0.0):
    """Benchmark synthesize_assume_guarantee from compotional_synthesis."""
    here = os.path.dirname(os.path.abspath(__file__))
    code = (
        "import json, math, time, tracemalloc\n"
        "try:\n"
        "    import resource\n"
        "except ImportError:\n"
        "    resource = None\n"
        "import building_model_new\n"
        "from compotional_synthesis import synthesize_assume_guarantee\n"
        f"N, bs, eps = {int(N)}, {int(block_size)}, {float(epsilon)!r}\n"
        "tracemalloc.start()\n"
        "t0 = time.perf_counter()\n"
        "if hasattr(building_model_new, 'build_compositional_model'):\n"
        "    _blocks, _lms, _model = building_model_new.build_compositional_model(N=N, block_size=bs, epsilon=eps)\n"
        "t1 = time.perf_counter()\n"
        "ag = synthesize_assume_guarantee(N=N, block_size=bs, epsilon=eps)\n"
        "t2 = time.perf_counter()\n"
        "_cur, peak = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "if resource is not None:\n"
        "    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "else:\n"
        "    try:\n"
        "        import psutil\n"
        "        rss_kb = psutil.Process().memory_info().rss / 1024.0\n"
        "    except ImportError:\n"
        "        rss_kb = peak / 1024.0\n"
        "log_win = sum(math.log10(len(bc.safe_local_states)) for bc in ag.block_controllers)\n"
        "pct = 100.0 * (10.0 ** (log_win - N)) if log_win > 0 else 0.0\n"
        "print(json.dumps({\n"
        "  'T_abs': t1 - t0,\n"
        "  'T_jit': 0.0,\n"
        "  'T_ctrl': t2 - t1,\n"
        "  'peak_mem_MB': peak / (1024 * 1024),\n"
        "  'peak_rss_total_MB': rss_kb / 1024.0,\n"
        "  'pct': pct,\n"
        "  'safe_pairs': 'NA',\n"
        "}))\n"
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=here,
    )
    if p.returncode != 0:
        raise RuntimeError(f"N={N} assume_guarantee failed:\n{p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def _run_compositional_global_once(N, block_size=2, epsilon=0.0):
    """Benchmark synthesize_on_model from compotional_synthesis."""
    here = os.path.dirname(os.path.abspath(__file__))
    code = (
        "import json, time, tracemalloc\n"
        "try:\n"
        "    import resource\n"
        "except ImportError:\n"
        "    resource = None\n"
        "import building_model_new\n"
        "from compotional_synthesis import synthesize_on_model, bs_count\n"
        f"N, bs, eps = {int(N)}, {int(block_size)}, {float(epsilon)!r}\n"
        "tracemalloc.start()\n"
        "t0 = time.perf_counter()\n"
        "_blocks, _lms, model = building_model_new.build_compositional_model(N=N, block_size=bs, epsilon=eps)\n"
        "t1 = time.perf_counter()\n"
        "W, ctrl, it = synthesize_on_model(model)\n"
        "t2 = time.perf_counter()\n"
        "_cur, peak = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "if resource is not None:\n"
        "    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "else:\n"
        "    try:\n"
        "        import psutil\n"
        "        rss_kb = psutil.Process().memory_info().rss / 1024.0\n"
        "    except ImportError:\n"
        "        rss_kb = peak / 1024.0\n"
        "win = bs_count(W, N)\n"
        "pct = 100.0 * win / (10 ** N)\n"
        "print(json.dumps({\n"
        "  'T_abs': t1 - t0,\n"
        "  'T_jit': 0.0,\n"
        "  'T_ctrl': t2 - t1,\n"
        "  'peak_mem_MB': peak / (1024 * 1024),\n"
        "  'peak_rss_total_MB': rss_kb / 1024.0,\n"
        "  'pct': pct,\n"
        "  'safe_pairs': 'NA',\n"
        "}))\n"
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=here,
    )
    if p.returncode != 0:
        raise RuntimeError(f"N={N} compositional_global failed:\n{p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def run_once(N, method, block_size=2, epsilon=0.0):
    if method == "assume_guarantee":
        return _run_assume_guarantee_once(N, block_size=block_size, epsilon=epsilon)
    if method == "compositional_global":
        return _run_compositional_global_once(N, block_size=block_size, epsilon=epsilon)

    here = os.path.dirname(os.path.abspath(__file__))
    p = subprocess.run(
        [sys.executable, "bench_worker.py", str(N), method],
        capture_output=True, text=True, cwd=here,
    )
    if p.returncode != 0:
        raise RuntimeError(f"N={N} {method} failed:\n{p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def measure(N, method, reps, block_size=2, epsilon=0.0):
    run_once(N, method, block_size=block_size, epsilon=epsilon)  # discarded: warms cache
    runs = [
        run_once(N, method, block_size=block_size, epsilon=epsilon)
        for _ in range(reps)
    ]
    med = {f: statistics.median(r[f] for r in runs) for f in FIELDS}
    med["pct"] = runs[-1]["pct"]                               # deterministic
    med["safe_pairs"] = runs[-1].get("safe_pairs", "NA")
    return med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument(
        "--methods",
        default=None,
        help="comma-separated subset, e.g. assume_guarantee,compositional_global",
    )
    ap.add_argument("--block-size", type=int, default=2)
    ap.add_argument("--epsilon", type=float, default=0.0)
    a = ap.parse_args()
    plan = QUICK if a.quick else FULL
    if a.methods:
        plan = {m: plan[m] for m in a.methods.split(",")}
    reps = a.reps or (2 if a.quick else 5)

    machine, cores = platform.node(), os.cpu_count()
    date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new = not os.path.isfile(a.out)
    print(f"machine={machine} cores={cores} reps={reps}")
    print(
        f"{'method':20s} {'N':>5s} {'T_abs[s]':>10s} {'T_ctrl[s]':>11s} "
        f"{'mem[MB]':>9s} {'%ctrl':>6s}  safe pairs"
    )

    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        for method, Ns in plan.items():
            for N in Ns:
                try:
                    m = measure(
                        N, method, reps,
                        block_size=a.block_size,
                        epsilon=a.epsilon,
                    )
                except RuntimeError as e:
                    print(f"{method:20s} {N:5d}  FAILED: {str(e).splitlines()[-1]}")
                    continue
                pct = "NA" if m["pct"] is None else f"{m['pct']:.2f}"
                w.writerow([
                    N, method, f"{m['T_abs']:.6f}", f"{m['T_ctrl']:.6f}",
                    f"{m['T_abs'] + m['T_ctrl']:.6f}", f"{m['T_jit']:.3f}",
                    f"{m['peak_mem_MB']:.2f}", f"{m['peak_rss_total_MB']:.1f}",
                    pct, m["safe_pairs"], machine, cores, date,
                ])
                f.flush()
                pairs_txt = (
                    "NA" if m["safe_pairs"] == "NA"
                    else f"{float(m['safe_pairs']):.4e}"
                )
                print(
                    f"{method:20s} {N:5d} {m['T_abs']:10.5f} {m['T_ctrl']:11.5f} "
                    f"{m['peak_mem_MB']:9.2f} {pct:>6s}  {pairs_txt}"
                )


if __name__ == "__main__":
    main()