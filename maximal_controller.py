"""
maximal_controller.py - the MAXIMAL safety controller (article S7467,
section 2.1, Theorem 2): for every state xi of the safe domain W, ALL the
symbolic inputs sigma whose successors stay in W,

        h(xi) = { sigma | g(xi, sigma) is a subset of W }.

(The synthesis.py of Task 3 returns ONE input per state. This module returns
the whole set.)

Two exact representations
  * explicit  : for every state, a bitmask over the 3^N commands. Exponential
                in N (N=5: 3 MB, N=6: 91 MB, N=7: 2.7 GB) -> refused above a
                size limit. Works for ANY W, built from the abstraction only.
  * product   : valid when W = S (our problem: the fixed point is reached at
                iteration 1, see certify.py). Then g(xi, sigma) is inside S
                iff EVERY room's local entry is safe, so
                        h(xi) = A(k_{N-1}, k_0, k_1) x ... x A(k_{N-2}, k_{N-1}, k_0)
                with A(a,b,c) = { u | table says (a,b,c,u) is safe } : 1000 masks
                of 3 bits, independent of N. Querying a state costs O(N).

Exact statistics for ANY N (number of safe (state, input) pairs, min / max
number of inputs per state) come from a closed-walk dynamic programme on the
ring (transfer matrix on pairs (k_{i-1}, k_i)): O(100 * N * 1000) operations.

Run:  python maximal_controller.py            self-tests + summary table
      python maximal_controller.py --big      also the explicit controller at N=6 (~91 MB)
      python maximal_controller.py --query K N   inputs allowed at state k (integer code)
"""
import itertools
import sys
import time

import numpy as np

from local_table import build_local_table, flatten
from successors import successors_box
import synthesis
from synthesis import (synthesize, bs_all_ones, bs_count, bs_get,
                       bs_from_states, _POP8, _HAS_NUMBA)

NLEV = 3
U_VALUES = (0.0, 0.3, 0.6)


# ---------------------------------------------------------------------------
# Local allowed-input masks (shared by the product form and the statistics)
# ---------------------------------------------------------------------------
def allowed_masks(safe=None):
    """masks[a,b,c] : 3-bit mask, bit u set iff level u is locally safe."""
    if safe is None:
        _, safe, _ = build_local_table()
    s = safe.astype(np.uint8)
    return s[..., 0] | (s[..., 1] << 1) | (s[..., 2] << 2)


# ---------------------------------------------------------------------------
# Product form (valid when W = S)
# ---------------------------------------------------------------------------
class ProductController:
    """Maximal controller as a product of per-room allowed sets (W = S)."""

    def __init__(self, safe=None):
        self.mask = allowed_masks(safe)                       # (10,10,10) uint8
        self.cnt = np.array([bin(int(v)).count("1") for v in range(8)],
                            dtype=np.int64)[self.mask]        # (10,10,10)

    @staticmethod
    def digits(k, N):
        return [(k // 10**i) % 10 for i in range(N)]

    def room_masks(self, k, N):
        d = self.digits(k, N)
        return [int(self.mask[d[i - 1], d[i], d[(i + 1) % N]]) for i in range(N)]

    def allowed_levels(self, k, N):
        """Per room, the list of allowed levels (indices 0,1,2 = 0.0,0.3,0.6)."""
        return [[u for u in range(NLEV) if (m >> u) & 1]
                for m in self.room_masks(k, N)]

    def n_inputs(self, k, N):
        p = 1
        for lv in self.allowed_levels(k, N):
            p *= len(lv)
        return p

    def commands(self, k, N):
        """All allowed commands at state k, as base-3 integers sum u_i 3^i."""
        for combo in itertools.product(*self.allowed_levels(k, N)):
            yield sum(u * 3**i for i, u in enumerate(combo))

    def is_allowed(self, k, c, N):
        for i, m in enumerate(self.room_masks(k, N)):
            if not (m >> ((c // 3**i) % 3)) & 1:
                return False
        return True


def counts_all_states(N, cnt):
    """Number of allowed commands for EVERY state (vectorised, N <= 7)."""
    k = np.arange(10**N, dtype=np.int64)
    d = [(k // 10**i) % 10 for i in range(N)]
    out = np.ones(10**N, dtype=np.int64)
    for i in range(N):
        out *= cnt[d[(i - 1) % N], d[i], d[(i + 1) % N]]
    return out


# ---------------------------------------------------------------------------
# Exact statistics for ANY N (closed walks on the ring, Python big integers)
# ---------------------------------------------------------------------------
def pair_stats(N, mask=None):
    """Exact (pairs, min_inputs, max_inputs) over all 10^N states, product
    form. pairs = number of safe (state, command) pairs.
    Cost ~ 1e5 * N elementary operations: N=50 takes a few seconds."""
    if mask is None:
        mask = allowed_masks()
    pc = [bin(v).count("1") for v in range(8)]
    m = [[[pc[int(mask[a, b, c])] for c in range(10)] for b in range(10)] for a in range(10)]

    tot, mn, mx = 0, None, None
    for a0, b0 in itertools.product(range(10), repeat=2):    # start pair (k_{-1}, k_0)
        v = {(a0, b0): (1, 1, 1)}                            # (sum, min, max) of products
        for _ in range(N):
            nv = {}
            for (a, b), (s, lo, hi) in v.items():
                for c in range(10):
                    w = m[a][b][c]
                    t = (s * w, lo * w, hi * w)
                    key = (b, c)
                    if key in nv:
                        s0, l0, h0 = nv[key]
                        nv[key] = (s0 + t[0], min(l0, t[1]), max(h0, t[2]))
                    else:
                        nv[key] = t
            v = nv
        if (a0, b0) in v:                                    # closed walk back to the start pair
            s, lo, hi = v[(a0, b0)]
            tot += s
            mn = lo if mn is None else min(mn, lo)
            mx = hi if mx is None else max(mx, hi)
    return tot, mn, mx


# ---------------------------------------------------------------------------
# Explicit controller (any W), built from the abstraction only
# ---------------------------------------------------------------------------
if _HAS_NUMBA:
    from numba import njit, prange
    from synthesis import _bs_get_nb, _succ_in_W_nb

    @njit(cache=True, nogil=True, boundscheck=False, parallel=True)
    def _explicit_nb(N, tab, W, first_pass, out, chunk):
        """out[k, c>>3] bit (c&7) = 1 iff command c is safe at state k in W.
        One parallel iteration = one chunk of states; a row of `out` belongs
        to exactly one state, so there is no write conflict."""
        total = 10 ** N
        ncmd = 3 ** N
        nchunks = (total + chunk - 1) // chunk
        for ch in prange(nchunks):
            lo = np.empty(N, dtype=np.int64)
            hi = np.empty(N, dtype=np.int64)
            idx = np.empty(N, dtype=np.int64)
            k0 = ch * chunk
            k1 = min(total, k0 + chunk)
            for k in range(k0, k1):
                if _bs_get_nb(W, k) == 0:
                    continue
                for c in range(ncmd):
                    if _succ_in_W_nb(k, c, N, tab, W, first_pass, lo, hi, idx):
                        out[k, c >> 3] |= np.uint8(1 << (c & 7))


def explicit_size_bytes(N):
    return 10**N * ((3**N + 7) // 8)


def build_explicit(N, W=None, max_bytes=2 * 1024**3):
    """Explicit maximal controller: uint8 array (10^N, ceil(3^N/8)); bit c of
    row k is 1 iff command c keeps the successors of state k inside W.
    W defaults to the safe domain computed by synthesize(N)."""
    need = explicit_size_bytes(N)
    if need > max_bytes:
        raise MemoryError(f"explicit controller for N={N} needs {need/1e9:.1f} GB "
                          f"(limit {max_bytes/1e9:.1f} GB): use ProductController")
    if W is None:
        W, _c, _it = synthesize(N)
    first_pass = bs_count(W, N) == 10**N                    # W = S: no box enumeration needed
    tab = synthesis._get_table()
    total, nb = 10**N, (3**N + 7) // 8
    out = np.zeros((total, nb), dtype=np.uint8)
    if _HAS_NUMBA:
        _explicit_nb(N, tab, W, first_pass, out, 256)
    else:
        lo = np.zeros(N, dtype=np.int64)
        hi = np.zeros(N, dtype=np.int64)
        for k in range(total):
            if not bs_get(W, k):
                continue
            for c in range(3**N):
                if synthesis._succ_in_W_py(k, c, N, tab, W, lo, hi, first_pass):
                    out[k, c >> 3] |= np.uint8(1 << (c & 7))
    return out


def explicit_commands(out, k, N):
    """Allowed commands (integers) at state k from the explicit controller."""
    bits = np.unpackbits(out[k], bitorder="little")[:3**N]
    return np.flatnonzero(bits)


def explicit_counts(out):
    """Number of allowed commands per state, from the explicit controller."""
    cnt = np.empty(out.shape[0], dtype=np.int64)
    step = 1 << 17
    for s in range(0, out.shape[0], step):
        cnt[s:s + step] = _POP8[out[s:s + step]].sum(axis=1, dtype=np.int64)
    return cnt


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------
def _digits_to_tuple(k, N):
    return tuple((k // 10**i) % 10 for i in range(N))


def _cmd_to_tuple(c, N):
    return tuple((c // 3**i) % 3 for i in range(N))


def _test_table(pc):
    m = pc.mask
    assert (pc.cnt >= 2).all(), "some triplet allows fewer than 2 levels"
    assert ((m >> 1) & 1).all(), "u=0.3 must be allowed everywhere"
    n3 = int((pc.cnt == 3).sum()); n2 = int((pc.cnt == 2).sum())
    forbid06 = int((m == 3).sum()); forbid00 = int((m == 6).sum())
    print(f"  local table: {n3} triplets allow all 3 levels, {n2} allow 2 "
          f"({forbid06} forbid 0.6, {forbid00} forbid 0.0); u=0.3 always allowed - OK")


def _test_disallowed_are_justified(pc):
    """Re-derive the table in closed form with the team's exact integers and
    show every excluded level is a REAL exit of the continuous system."""
    from building_model import f_exact
    LOW0, W = 34000, 1000
    strict = border = 0
    for a, b, c, u in itertools.product(range(10), range(10), range(10), range(3)):
        lo = f_exact(LOW0 + W * b, LOW0 + W * a, LOW0 + W * c, u)
        hi = f_exact(LOW0 + W * (b + 1), LOW0 + W * (a + 1), LOW0 + W * (c + 1), u)
        allowed = lo > LOW0 and hi < LOW0 + 10 * W
        assert allowed == bool((pc.mask[a, b, c] >> u) & 1), (a, b, c, u)
        if not allowed:
            if lo < LOW0 or hi > LOW0 + 10 * W:
                strict += 1          # a continuous point of the cells really leaves [17,22]
            else:
                border += 1          # touches exactly 17.0 or 22.0 (border rule)
    print(f"  table == closed form lo>17 and hi<22 on all 3000 entries; excluded entries: "
          f"{strict} are real exits, {border} only touch the border - OK")


def _test_vs_oracle(pc, N=3):
    from oracle_fixed import safe_commands
    Wset = set(itertools.product(range(10), repeat=N))
    for k in range(10**N):
        orc = {sum(u * 3**i for i, u in enumerate(cmd))
               for cmd in safe_commands(_digits_to_tuple(k, N), Wset, N)}
        assert orc == set(pc.commands(k, N)), k
    print(f"  N={N}: product form == corrected ORACLE (pure Python) on all {10**N} states - OK")


def _test_explicit_vs_product(pc, N, bitexact=True):
    t0 = time.perf_counter()
    out = build_explicit(N)
    t_exp = time.perf_counter() - t0
    cnt_e = explicit_counts(out)
    cnt_p = counts_all_states(N, pc.cnt)
    assert np.array_equal(cnt_e, cnt_p), "per-state counts differ"
    if bitexact:
        for k in range(10**N):
            assert set(explicit_commands(out, k, N).tolist()) == set(pc.commands(k, N)), k
    print(f"  N={N}: explicit (from successors) == product form"
          f"{' (every state, every command)' if bitexact else ' (per-state counts)'}; "
          f"pairs={int(cnt_e.sum())}, explicit size {out.nbytes/1e6:.1f} MB, built in {t_exp:.2f}s - OK")
    return int(cnt_e.sum())


def _test_stats(pc, Nmax=6):
    for N in range(3, Nmax + 1):
        cnt = counts_all_states(N, pc.cnt)
        tot, mn, mx = pair_stats(N, pc.mask)
        assert (tot, mn, mx) == (int(cnt.sum()), int(cnt.min()), int(cnt.max())), N
        assert mn >= 2**N
    print(f"  N=3..{Nmax}: closed-walk statistics == direct enumeration over all states - OK")


def _test_general_W(N=3):
    """Explicit controller on NON-trivial W (several fixed-point iterations):
    compared with an independent set-based reference."""
    tab = synthesis._get_table()
    lo = np.zeros(N, dtype=np.int64); hi = np.zeros(N, dtype=np.int64)
    dig = lambda k: [(k // 10**i) % 10 for i in range(N)]
    for name, init in (("room0<=cell5", [k for k in range(10**N) if dig(k)[0] <= 5]),
                       ("k%7!=0", [k for k in range(10**N) if k % 7])):
        W0 = bs_from_states(init, N)
        W, _c, it = synthesize(N, W0)
        Wset = {k for k in range(10**N) if bs_get(W, k)}
        out = build_explicit(N, W)
        for k in range(10**N):
            ref = set()
            if k in Wset:
                for c in range(3**N):
                    if not successors_box(k, c, N, tab, lo, hi):
                        continue
                    if all(sum(d * 10**i for i, d in enumerate(cell)) in Wset
                           for cell in itertools.product(*[range(int(lo[i]), int(hi[i]) + 1) for i in range(N)])):
                        ref.add(c)
            assert set(explicit_commands(out, k, N).tolist()) == ref, (name, k)
        print(f"  N={N} W from '{name}' (|W|={len(Wset)}, {it} iterations): explicit == reference - OK")


def _test_closed_loop(pc, Ns=(3, 5, 8), steps=1500, trajectories=300, seed=0):
    """Continuous closed loop with inputs drawn from the MAXIMAL controller
    (random allowed level, always-highest, always-lowest): never leaves [17,22]."""
    rng = np.random.default_rng(seed)
    for N in Ns:
        for policy in ("random", "highest", "lowest"):
            if policy == "highest":
                x = 22 - 1e-3 * rng.random((trajectories, N))          # start near the top
            elif policy == "lowest":
                x = 17 + 1e-3 * rng.random((trajectories, N))          # start near the bottom
            else:
                x = rng.uniform(17.0, 22.0, (trajectories, N))
            for _ in range(steps):
                cell = np.clip(np.floor((x - 17.0) / 0.5).astype(np.int64), 0, 9)
                m = pc.mask[np.roll(cell, 1, axis=1), cell, np.roll(cell, -1, axis=1)]
                allowed = ((m[..., None] >> np.arange(3)) & 1).astype(bool)
                if policy == "highest":
                    u = 2 - np.argmax(allowed[..., ::-1], axis=-1)
                elif policy == "lowest":
                    u = np.argmax(allowed, axis=-1)
                else:
                    u = np.argmax(rng.random(allowed.shape) * allowed, axis=-1)   # uniform among allowed
                tl, tr = np.roll(x, 1, axis=1), np.roll(x, -1, axis=1)
                x = x + 0.45 * (tl + tr - 2 * x) + 0.045 * (-1 - x) + 0.09 * (50 - x) * (0.3 * u)
                assert x.min() >= 17.0 and x.max() <= 22.0, (N, policy, x.min(), x.max())
        print(f"  N={N}: {trajectories} trajectories x {steps} steps x 3 input policies "
              f"stay inside [17,22] - OK")


def selftest(big=False):
    pc = ProductController()
    print("--- Maximal controller: self-tests ---")
    _test_table(pc)
    _test_disallowed_are_justified(pc)
    _test_vs_oracle(pc, 3)
    _test_explicit_vs_product(pc, 3)
    _test_explicit_vs_product(pc, 4)
    _test_explicit_vs_product(pc, 5, bitexact=False)
    _test_stats(pc, 6)
    _test_general_W(3)
    _test_closed_loop(pc)
    if big:
        _test_explicit_vs_product(pc, 6, bitexact=False)
    print("ALL MAXIMAL-CONTROLLER TESTS PASSED")
    return pc


def summary(pc, Ns=(3, 4, 5, 6, 7, 8, 9, 10, 20, 50)):
    print("\n--- Maximal controller: size and statistics (exact, product form) ---")
    print(f"{'N':>3} {'safe pairs':>12} {'share of all':>13} {'avg inputs/state':>17} "
          f"{'min':>10} {'max=3^N':>10} {'explicit size':>14}")
    for N in Ns:
        t, mn, mx = pair_stats(N, pc.mask)
        share = t / (10**N * 3**N)
        avg = t / 10**N
        size = explicit_size_bytes(N)
        sz = f"{size/1e6:.1f} MB" if size < 1e9 else (f"{size/1e9:.1f} GB" if size < 1e12 else f"{size:.1e} B")
        print(f"{N:>3} {t:>12.4e} {share:>13.4f} {avg:>17.4g} {mn:>10.3g} {mx:>10.3g} {sz:>14}")


if __name__ == "__main__":
    if "--query" in sys.argv:
        i = sys.argv.index("--query")
        k, N = int(sys.argv[i + 1]), int(sys.argv[i + 2])
        pc = ProductController()
        lv = pc.allowed_levels(k, N)
        print(f"state k={k} (cells per room: {pc.digits(k, N)})")
        for r, l in enumerate(lv):
            print(f"  room {r}: allowed u = {[U_VALUES[u] for u in l]}")
        print(f"  {pc.n_inputs(k, N)} allowed commands out of {3**N}")
    else:
        pc = selftest(big="--big" in sys.argv)
        summary(pc)