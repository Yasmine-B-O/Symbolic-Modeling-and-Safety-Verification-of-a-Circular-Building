import time
import numpy as np


def _compute_triplet_safety_u03():
    """
    Vectorized check over all 10x10x10 = 1000 triplets (a, b, c)
    for u = 0.3 (command index 1).
    Returns a boolean array of shape (10, 10, 10).
    """
    grid = np.arange(10, dtype=np.float64)
    # Bounds for each cell k in 0..9: [17.0 + 0.5*k, 17.5 + 0.5*k]
    lo = 17.0 + 0.5 * grid
    hi = 17.5 + 0.5 * grid

    # a = left neighbor (T_{i-1}), b = current room (T_i), c = right neighbor (T_{i+1})
    a_lo, b_lo, c_lo = np.meshgrid(lo, lo, lo, indexing="ij")
    a_hi, b_hi, c_hi = np.meshgrid(hi, hi, hi, indexing="ij")

    # Under u = 0.3: Gamma_i^+ = 0.028 * T_i + 0.45 * (T_{i-1} + T_{i+1}) + 1.305
    next_min = 0.028 * b_lo + 0.45 * (a_lo + c_lo) + 1.305
    next_max = 0.028 * b_hi + 0.45 * (a_hi + c_hi) + 1.305

    return (next_min >= 17.0) & (next_max <= 22.0)


def certify():
    """
    Verifies compositional safety for u = 0.3 using:
      1. Vectorized check across all 1000 triplets (safe[:, :, :, 1] if local_table exists),
      2. Analytical monotonicity corner bounds (17.081 at 17°C, 21.721 at 22°C).
    Returns (certified: bool, elapsed_time: float).
    """
    t0 = time.perf_counter()

    # 1. Check 1000 triplets with u = 0.3
    try:
        from local_table import build_local_table
        _, safe, _ = build_local_table()
        triplets_ok = bool(np.all(safe[:, :, :, 1]))
    except ImportError:
        triplets_ok = bool(np.all(_compute_triplet_safety_u03()))

    # 2. Analytical corner check for u = 0.3:
    # Gamma_i^+ = 0.028 * T_i + 0.45 * (T_{i-1} + T_{i+1}) + 1.305
    corner_low = 0.028 * 17.0 + 0.45 * (17.0 + 17.0) + 1.305   # 17.081
    corner_high = 0.028 * 22.0 + 0.45 * (22.0 + 22.0) + 1.305  # 21.721

    analytics_ok = (
        abs(corner_low - 17.081) < 1e-9
        and abs(corner_high - 21.721) < 1e-9
        and (corner_low >= 17.0)
        and (corner_high <= 22.0)
    )

    elapsed = time.perf_counter() - t0
    return bool(triplets_ok and analytics_ok), elapsed


if __name__ == "__main__":
    ok, dt = certify()
    print(f"Certified: {ok} | Time: {dt:.6e} s")