"""
certify.py - O(1) certificate: u = 0.3 in every room keeps [17, 22]^N safe
for EVERY N (ring of N >= 3 rooms; the argument never uses N).

Proof (all in the team's exact integers, temperatures x 2000):
  1. MONOTONE: every coefficient of f(T_left, T_i, T_right) for u = 0.3 is
     >= 0 (neighbours: ALPHA > 0 ; own temperature: 1 - 2a - b - g*u >= 0).
     So the lowest successor comes from the lowest inputs, the highest from
     the highest.
  2. CORNERS: f(17,17,17) = 17.081 and f(22,22,22) = 21.721 (34162 / 43442).
  3. They are STRICTLY inside [17, 22] (not on the border), so the border
     rule of the abstraction gives lowest cell 0 and highest cell 9, never
     the out-of-range markers -1 / 10.
  4. Every state of any N is made of triplets (k_{i-1}, k_i, k_{i+1}) taken
     from the 1000 possible ones, so one table check on the 1000 triplets
     covers all states of all N (cross-check of steps 1-3 on the REAL table).
"""
import time
from building_model import (f_exact, ALPHA_2000, BETA_2000, GAMMA_U_2000,
                            SCALE)
from conventions import ND

LOW0, W = 17 * SCALE, SCALE // 2        # 34000, 1000
HIGH = LOW0 + ND * W                    # 44000  (= 22 degC x 2000)
C03 = 1                                 # command index of u = 0.3


def certify(cross_check_table=True, safe=None):
    """Returns (certified, report dict). Timing excludes the optional table
    cross-check, which is reported separately.
    safe: the `safe` array already built by local_table.build_local_table().
    If given, it is used for the 1000-triplet cross-check instead of
    rebuilding the table (so the benchmark does not pay for it twice)."""
    t0 = time.perf_counter()

    # 1) monotonicity, derived from the model constants (not hard-coded)
    coef_self = SCALE - 2 * ALPHA_2000 - BETA_2000 - GAMMA_U_2000 * C03
    monotone = ALPHA_2000 > 0 and coef_self >= 0          # /2000 = 0.028

    # 2) the two extreme corners, in exact integers
    lo = f_exact(LOW0, LOW0, LOW0, C03)                   # 34162 -> 17.081
    hi = f_exact(HIGH, HIGH, HIGH, C03)                   # 43442 -> 21.721

    # 3) strictly inside, so the border rule never triggers
    inside = lo > LOW0 and hi < HIGH

    certified = bool(monotone and inside)
    report = {"monotone": monotone, "coef_self": coef_self / SCALE,
              "corner_low": lo / SCALE, "corner_high": hi / SCALE,
              "strictly_inside": inside,
              "T_certificate_s": time.perf_counter() - t0}

    # 4) cross-check on the real abstraction table (1000 triplets, u=0.3)
    if cross_check_table:
        import numpy as np
        t1 = time.perf_counter()
        if safe is None:
            from local_table import build_local_table
            _, safe, _ = build_local_table()
        table_ok = bool(np.all(safe[:, :, :, C03]))
        report["table_all_1000_triplets_safe"] = table_ok
        report["T_table_check_s"] = time.perf_counter() - t1
        certified = certified and table_ok

    return certified, report


if __name__ == "__main__":
    ok, rep = certify()
    print(f"CERTIFIED for all N >= 3: {ok}")
    for k, v in rep.items():
        print(f"  {k}: {v}")