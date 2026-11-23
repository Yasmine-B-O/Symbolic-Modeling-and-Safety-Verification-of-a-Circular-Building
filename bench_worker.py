"""
bench_worker.py - one benchmark measurement, run in a FRESH process.

Usage: python bench_worker.py N method      (method: monolithic | streaming | certificate)
Prints ONE JSON line.

What is measured, and how
  T_abs   : building the abstraction (local table + flatten), nothing else.
  T_jit   : Numba warm-up on a tiny instance (N=4). Reported separately and
            NOT included in T_ctrl.
  T_ctrl  : the method itself, on an already-built table and already-compiled
            kernels.
  peak_mem_MB : peak RSS reached by the method, MINUS the peak reached before
            it started (interpreter + NumPy + Numba + table + warm-up). Read
            from the OS high-water mark: nothing is missed, unlike polling.
  peak_rss_total_MB : the raw OS high-water mark (for information).
  pct     : % of controllable states (None if the method cannot tell).
"""
import gc
import json
import sys
import time

import numpy as np


def peak_rss_mb():
    """Peak resident set size of THIS process, in MB (OS high-water mark)."""
    try:
        import resource                                   # Linux / macOS
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024
    except ImportError:                                   # Windows
        import psutil
        return psutil.Process().memory_info().peak_wset / (1024 * 1024)


def main():
    N = int(sys.argv[1])
    method = sys.argv[2]

    # imports first: they must not be inside any timed part
    from local_table import build_local_table, flatten
    import synthesis
    # Only import what THIS method needs: a missing streaming.py or
    # certify.py must not break the monolithic runs.
    streaming = cert = mc = None
    if method == "streaming":
        import streaming
    elif method == "certificate":
        import certify as cert
    elif method in ("maximal_product", "maximal_explicit"):
        import certify as cert
        import maximal_controller as mc

    # ---- T_abs: abstraction only --------------------------------------
    t0 = time.perf_counter()
    table, safe, _ = build_local_table()
    tab = flatten(table)
    T_abs = time.perf_counter() - t0
    # Share the table with the methods. Without this, synthesis._get_table()
    # rebuilds it INSIDE the T_ctrl timer (the table would be paid twice).
    synthesis._TAB = tab

    # ---- T_jit: warm-up on a tiny instance -----------------------------
    t0 = time.perf_counter()
    if method == "monolithic":
        # N>=4 uses the Numba kernels; N=3 uses the Python path, which still
        # calls the jitted successors_box -> warm up the path that will run.
        synthesis.synthesize(4 if N >= 4 else 3)
    elif method == "streaming":
        streaming.verify_streaming(4)
    elif method == "maximal_explicit":
        synthesis.synthesize(4)          # Numba kernels of the safe-domain computation
        mc.build_explicit(3)             # Numba kernel of the explicit controller
    T_jit = time.perf_counter() - t0

    # ---- baseline memory, then the method -------------------------------
    gc.collect()
    base = peak_rss_mb()

    extra = {}
    t1 = time.perf_counter()
    if method == "monolithic":
        W, ctrl, it = synthesis.synthesize(N)
        T_ctrl = time.perf_counter() - t1
        peak = peak_rss_mb()            # read BEFORE bs_count (its temporary array is not the method's)
        pct = synthesis.bs_count(W, N) / 10**N * 100
        extra = {"iterations": it, "ctrl_table": ctrl is not None}
        peak_total = peak_rss_mb()      # whole process, INCLUDING the counting
    elif method == "streaming":
        ok = streaming.verify_streaming(N)
        T_ctrl = time.perf_counter() - t1
        peak = peak_rss_mb()
        # u=0.3 safe on every state => every state is controllable
        pct = 100.0 if ok else None
        extra = {"all_safe": bool(ok)}
    elif method == "certificate":
        ok, rep = cert.certify(cross_check_table=True, safe=safe)
        T_ctrl = time.perf_counter() - t1
        peak = peak_rss_mb()
        pct = 100.0 if ok else None
        extra = {"certified_all_N": bool(ok),
                 "proof_us": rep["T_certificate_s"] * 1e6}
    elif method == "maximal_product":
        # Lemma (certify.py): W = S for every N, so the maximal controller is
        # the product of the per-room allowed sets. Statistics are exact.
        ok, _rep = cert.certify(cross_check_table=True, safe=safe)
        if not ok:
            raise RuntimeError("W != S: the product form is not valid")
        pc = mc.ProductController(safe)
        pairs, mn, mx = mc.pair_stats(N, pc.mask)
        T_ctrl = time.perf_counter() - t1
        peak = peak_rss_mb()
        pct = 100.0
        extra = {"safe_pairs": str(pairs), "avg_inputs": pairs / 10**N,
                 "min_inputs": str(mn), "max_inputs": str(mx)}
    elif method == "maximal_explicit":
        out = mc.build_explicit(N)       # safe domain W, then ALL safe inputs of every state
        T_ctrl = time.perf_counter() - t1
        peak = peak_rss_mb()
        cnt = mc.explicit_counts(out)
        pairs = int(cnt.sum())
        pct = 100.0 * np.count_nonzero(cnt) / 10**N      # controllable = at least one safe input
        peak_total = peak_rss_mb()
        extra = {"safe_pairs": str(pairs), "avg_inputs": pairs / 10**N,
                 "min_inputs": str(int(cnt.min())), "max_inputs": str(int(cnt.max())),
                 "explicit_MB": out.nbytes / 1e6}
    else:
        raise ValueError(f"unknown method: {method}")

    peak_total = locals().get("peak_total", peak)
    print(json.dumps({
        "T_abs": T_abs, "T_jit": T_jit, "T_ctrl": T_ctrl,
        "peak_mem_MB": max(0.0, peak - base),
        "peak_rss_total_MB": peak_total,
        "pct": pct, **extra,
    }))


if __name__ == "__main__":
    main()