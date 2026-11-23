import itertools, random, sys, time
from fractions import Fraction as F
import numpy as np
from building_model import f_exact
import oracle_fixed as oracle
from local_table import build_local_table, flatten
from successors import successors_box

# ---------- independent exact reference (rationals, no shared code with the integer path) ----------
def f_rat(tp, t, tn, u):
    return t + F(9, 20) * (tp + tn - 2 * t) + F(9, 200) * (-1 - t) + F(9, 100) * (50 - t) * u

def cell_of(T): return int((T - 17) // F(1, 2))

def ref_range(a, b, c, u):
    tl = f_rat(17 + F(a, 2), 17 + F(b, 2), 17 + F(c, 2), F(3, 10) * u)
    th = f_rat(17 + F(a + 1, 2), 17 + F(b + 1, 2), 17 + F(c + 1, 2), F(3, 10) * u)
    il, ih = cell_of(tl), cell_of(th)
    if (tl - 17) % F(1, 2) == 0: il -= 1                     # border rule
    return max(il, -1), min(ih, 10)

def enc(d, base): return sum(x * base ** i for i, x in enumerate(d))
def dig(n, base, N): return [(n // base ** i) % base for i in range(N)]

# ---------- tests ----------
def test_known_values():
    assert f_exact(34000, 34000, 34000, 1) == 34162      # 17.081
    assert f_exact(44000, 44000, 44000, 1) == 43442      # 21.721
    print("OK  corner values 17.081 / 21.721")

def test_table_vs_fractions(table, safe):
    for a, b, c, u in itertools.product(range(10), range(10), range(10), range(3)):
        il, ih = ref_range(a, b, c, u)
        assert (table[a, b, c, u, 0], table[a, b, c, u, 1]) == (il, ih), (a, b, c, u)
        assert safe[a, b, c, u] == (il >= 0 and ih <= 9)
    print(f"OK  3000 table entries == exact Fraction reference ; {int((~safe).sum())} of 3000 entries unsafe (test is not vacuous)")

def test_oracle_vs_abstraction(flat, N):
    """MEETING POINT tasks 1 & 2: same transitions as the (corrected) oracle for EVERY (cell, command)."""
    lo = np.zeros(N, np.int64); hi = np.zeros(N, np.int64); n = n_safe = 0; t0 = time.time()
    for state in itertools.product(range(10), repeat=N):
        k = sum(d * 10 ** i for i, d in enumerate(state))
        for cmd in itertools.product(range(3), repeat=N):
            c = sum(d * 3 ** i for i, d in enumerate(cmd))
            rng = oracle.touched_ranges(oracle.compute_successor_box(state, cmd))
            ok = successors_box(k, c, N, flat, lo, hi); n += 1
            if rng is None: assert ok == 0, (state, cmd)
            else:
                assert ok == 1 and [(int(x), int(y)) for x, y in zip(lo, hi)] == rng, (state, cmd); n_safe += 1
    print(f"OK  N={N}: successors_box == oracle on {n} pairs ({n_safe} in-zone, {n - n_safe} out of zone) [{time.time()-t0:.0f}s]")

def test_oracle_W(N):
    W, ctrl, it = oracle.oracle_W(N)
    assert len(W) == 10 ** N and it == 1, (len(W), it)       # PDF: 100 % winning, fixed point at 1st iteration
    print(f"OK  oracle_W({N}) = {len(W)}/{10**N} cells, fixed point after {it} iteration")

def test_overapprox(flat, N, n=20000):
    """Random point (borders included) + random command: the TRUE successor must lie in the box.
    Checked with the team's integer f_exact (floor) AND with exact rationals."""
    rng = random.Random(1); lo = np.zeros(N, np.int64); hi = np.zeros(N, np.int64); checked = 0
    for _ in range(n):
        kd = [rng.randrange(10) for _ in range(N)]; cd = [rng.randrange(3) for _ in range(N)]
        if not successors_box(enc(kd, 10), enc(cd, 3), N, flat, lo, hi): continue
        off = [rng.choice([0, 1000, rng.randrange(1001)]) for _ in range(N)]     # offset inside the cell, x2000
        X = [34000 + 1000 * kd[i] + off[i] for i in range(N)]
        for i in range(N):
            l, r = (i - 1) % N, (i + 1) % N
            xi = f_exact(X[i], X[l], X[r], cd[i])
            qi = f_rat(F(X[l], 2000), F(X[i], 2000), F(X[r], 2000), F(3, 10) * cd[i])
            for T in (F(xi, 2000), qi):
                j = cell_of(T); assert lo[i] <= j <= hi[i], (kd, cd, i, T)
        checked += 1
    print(f"OK  N={N}: over-approximation holds on {checked} random in-zone transitions")

if __name__ == "__main__":
    table, safe, t_abs = build_local_table(); flat = flatten(table)
    print(f"table {table.shape} {table.dtype} = {flat.nbytes} bytes ; T_abs = {t_abs*1000:.2f} ms")
    test_known_values(); test_table_vs_fractions(table, safe)
    test_oracle_W(3); test_oracle_vs_abstraction(flat, 3)
    test_overapprox(flat, 3); test_overapprox(flat, 4); test_overapprox(flat, 6)
    if "quick" not in sys.argv:
        test_oracle_W(4); test_oracle_vs_abstraction(flat, 4)
    print("ALL TESTS PASSED")