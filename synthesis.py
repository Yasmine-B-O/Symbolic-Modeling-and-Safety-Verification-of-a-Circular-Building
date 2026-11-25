"""
synthesis.py - Task 3: monolithic synthesis and controller construction.

References in article S7467:
  - Section 2.1 : Algorithm 1 (largest safe set W).
  - Section 1.2 : static symbolic controller sigma = h(xi), concretisation
    u = p(h(q(x))).
  - Theorem 1   : if the symbolic controller keeps xi in W, the concretised
    controller keeps x in the union of the cells of W.

Local table (local_table.py) and successors_box (successors.py) are already
validated against the oracle (Task 2): we only READ the table here.

Fixes compared with the previous version
  (1) RACE CONDITION: the parallel loop is now over BYTES of the bitset
      (8 states each). A byte is built in a private variable and written
      once, so two threads never write the same byte.
  (2) No more global Python lists inside @njit functions (POW10 / POW3):
      recent Numba versions refuse to compile them. Powers are computed
      incrementally inside the kernels.
  (3) LAZY ctrl: the controller array is allocated only if the constant
      controller u=0.3 fails somewhere. Before: 2 bytes x 10^N allocated
      and thrown away (200 MB at N=8). uint32 is used when it is needed
      (uint16 overflowed for N >= 11 since 3^11 > 65535).
  (4) Optional W_init: lets us run the SAME code on harder instances
      (smaller safe set) where several iterations are needed, so the
      general path is actually tested.
  (5) Scratch buffers (lo, hi, idx) are allocated ONCE PER CHUNK of 4096
      bytes (32768 states), not once per candidate command and not once
      per byte.
"""

import time
import numpy as np

from local_table import build_local_table, flatten
from successors import successors_box
from conventions import ND, NU


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def bitset_size(N):
    """Number of bytes for 10**N bits."""
    return (10**N + 7) // 8


def ctrl_const(N):
    """Constant command u=0.3 everywhere: all base-3 digits equal 1."""
    return (3**N - 1) // 2


def bs_get(W, k):
    return (W[k >> 3] >> (k & 7)) & 1


def bs_set(W, k):
    W[k >> 3] |= np.uint8(1 << (k & 7))


def bs_all_ones(N):
    """W = S = [0, 10**N - 1] (padding bits of the last byte stay 0)."""
    W = np.full(bitset_size(N), 0xFF, dtype=np.uint8)
    rem = (10**N) & 7
    if rem:
        W[-1] = np.uint8((1 << rem) - 1)
    return W


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_BLOCK = 1 << 24                       # 16 MB blocks: bounded temporary memory


def bs_count(W, N):
    """Number of 1 bits among the first 10**N, counted block by block.
    (np.unpackbits on the whole bitset needs 8x its size: 1 GB at N=9.)"""
    total = 10**N
    full = total >> 3
    rem = total & 7
    c = 0
    for s in range(0, full, _BLOCK):
        c += int(_POP8[W[s:min(full, s + _BLOCK)]].sum(dtype=np.int64))
    if rem:
        c += int(_POP8[int(W[full]) & ((1 << rem) - 1)])
    return c


def _all_equal(arr, val):
    """np.all(arr == val) without a full-size boolean temporary."""
    for s in range(0, arr.size, _BLOCK):
        if not (arr[s:s + _BLOCK] == val).all():
            return False
    return True


def bs_from_states(states, N):
    """Build a bitset from an iterable of state integers."""
    W = np.zeros(bitset_size(N), dtype=np.uint8)
    for k in states:
        bs_set(W, k)
    return W


def box_states(N, cell_lo, cell_hi):
    """All states whose every room is in cells [cell_lo, cell_hi]."""
    import itertools
    for digits in itertools.product(range(cell_lo, cell_hi + 1), repeat=N):
        yield sum(d * 10**i for i, d in enumerate(digits))


# ---------------------------------------------------------------------------
# Local table (loaded once per process)
# ---------------------------------------------------------------------------
_TAB = None


def _get_table():
    global _TAB
    if _TAB is None:
        table, _safe, _t = build_local_table()
        _TAB = flatten(table)
    return _TAB


# ---------------------------------------------------------------------------
# Pure Python version (readable fallback, N <= 5, and test reference)
# ---------------------------------------------------------------------------
def _succ_in_W_py(k, c, N, tab, W, lo, hi, first_pass):
    """True iff the successor box of (k, c) is included in W.

    first_pass=True : W = S, so "inside W" == "inside [0,9]^N", which is
    exactly what successors_box returns (no enumeration needed).
    first_pass=False: odometer enumeration of the box prod [lo_i, hi_i].
    """
    if not successors_box(k, c, N, tab, lo, hi):
        return False
    if first_pass:
        return True
    idx = lo.copy()
    while True:
        cell = 0
        p = 1
        for i in range(N):
            cell += int(idx[i]) * p
            p *= 10
        if not bs_get(W, cell):
            return False
        j = 0
        while j < N:
            idx[j] += 1
            if idx[j] <= hi[j]:
                break
            idx[j] = lo[j]
            j += 1
        if j == N:
            return True


def _candidates_py(N, ctrl_val):
    """u=0.3 everywhere, then one room at a time at 0 / 0.6, then all."""
    yield ctrl_val
    p3 = 1
    for i in range(N):
        for v in (0, 2):
            yield ctrl_val + (v - 1) * p3
        p3 *= 3
    for c in range(3**N):
        if c != ctrl_val:
            yield c


def synthesize_py(N, W_init=None):
    """Pure Python version. Returns (W, ctrl or None, iterations)."""
    tab = _get_table()
    ctrl_val = ctrl_const(N)
    lo = np.zeros(N, dtype=np.int64)
    hi = np.zeros(N, dtype=np.int64)
    total = 10**N

    # Fast path (only for the standard problem W_init = S): if the
    # constant controller works everywhere, we are done at iteration 1
    # with NO controller array.
    if W_init is None:
        if all(successors_box(k, ctrl_val, N, tab, lo, hi) for k in range(total)):
            return bs_all_ones(N), None, 1

    W = bs_all_ones(N) if W_init is None else W_init.copy()
    first_pass = W_init is None
    W_new = np.zeros_like(W)
    ctrl = np.zeros(total, dtype=np.uint32)

    it = 0
    while True:
        it += 1
        W_new[:] = 0
        removed = 0
        for k in range(total):
            if not bs_get(W, k):
                continue
            ok = False
            for c in _candidates_py(N, ctrl_val):
                if _succ_in_W_py(k, c, N, tab, W, lo, hi, first_pass):
                    bs_set(W_new, k)
                    ctrl[k] = c
                    ok = True
                    break
            if not ok:
                removed += 1
        if removed == 0:
            break
        W, W_new = W_new, W
        first_pass = False

    return W, (None if _all_equal(ctrl, ctrl_val) else ctrl), it


# ---------------------------------------------------------------------------
# Numba version (fast, N >= 4)
# ---------------------------------------------------------------------------
try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

if _HAS_NUMBA:

    @njit(cache=True, nogil=True, boundscheck=False)
    def _bs_get_nb(W, k):
        return (W[k >> 3] >> (k & 7)) & 1

    @njit(cache=True, nogil=True, boundscheck=False)
    def _succ_in_W_nb(k, c, N, tab, W, first_pass, lo, hi, idx):
        """Read the table and test inclusion of the successor box in W.
        lo / hi / idx are scratch buffers of length N given by the caller."""
        k_first = k % 10
        k_prev = k // (10 ** (N - 1))
        k_cur = k_first
        k_rest = k // 10
        c_rest = c
        for i in range(N):
            u = c_rest % 3
            c_rest //= 3
            if i < N - 1:
                k_next = k_rest % 10
                k_rest //= 10
            else:
                k_next = k_first
            t = (((k_prev * 10 + k_cur) * 10 + k_next) * 3 + u) * 2
            a = tab[t]
            b = tab[t + 1]
            if a < 0 or b > 9:
                return False
            lo[i] = a
            hi[i] = b
            k_prev = k_cur
            k_cur = k_next
        if first_pass:
            return True
        # odometer enumeration of prod [lo_i, hi_i]
        for i in range(N):
            idx[i] = lo[i]
        while True:
            cell = 0
            p = 1
            for i in range(N):
                cell += idx[i] * p
                p *= 10
            if _bs_get_nb(W, cell) == 0:
                return False
            j = 0
            while j < N:
                idx[j] += 1
                if idx[j] <= hi[j]:
                    break
                idx[j] = lo[j]
                j += 1
            if j == N:
                return True

    @njit(cache=True, nogil=True, boundscheck=False)
    def _find_cmd(k, N, tab, W, ctrl_val, first_pass, lo, hi, idx):
        """Return a safe command for state k, or -1 if there is none."""
        # 1) u=0.3 in every room
        if _succ_in_W_nb(k, ctrl_val, N, tab, W, first_pass, lo, hi, idx):
            return ctrl_val
        # 2) one room at a time at 0 or 0.6
        p3 = 1
        for i in range(N):
            for v in (0, 2):
                c = ctrl_val + (v - 1) * p3
                if _succ_in_W_nb(k, c, N, tab, W, first_pass, lo, hi, idx):
                    return c
            p3 *= 3
        # 3) exhaustive fallback
        for c in range(3 ** N):
            if c != ctrl_val:
                if _succ_in_W_nb(k, c, N, tab, W, first_pass, lo, hi, idx):
                    return c
        return -1

    # Work is split into CHUNKS of whole bytes. Scratch buffers (lo, hi, idx)
    # are created ONCE per chunk (not per byte, not per state, not per
    # candidate command). Chunks are made of whole bytes, so two chunks never
    # share a byte of the bitset: still race-free.
    CHUNK_BYTES = 4096          # 32768 states per chunk: big enough to hide
                                # the allocation cost, small enough to balance
                                # the load between threads

    @njit(cache=True, nogil=True, boundscheck=False, parallel=True)
    def _const_check_nb(N, tab, ctrl_val, dummyW, chunk_bytes):
        """Number of states where the constant command is NOT safe
        (standard problem: W = S, so no bitset is needed)."""
        total = 10 ** N
        nbytes = (total + 7) >> 3
        nchunks = (nbytes + chunk_bytes - 1) // chunk_bytes
        bad = 0
        for ch in prange(nchunks):
            lo = np.empty(N, dtype=np.int64)       # once per chunk
            hi = np.empty(N, dtype=np.int64)
            idx = np.empty(N, dtype=np.int64)
            k0 = ch * chunk_bytes * 8
            k1 = min(total, k0 + chunk_bytes * 8)
            local_bad = 0
            for k in range(k0, k1):
                if not _succ_in_W_nb(k, ctrl_val, N, tab, dummyW, True, lo, hi, idx):
                    local_bad += 1
            bad += local_bad
        return bad

    @njit(cache=True, nogil=True, boundscheck=False, parallel=True)
    def _synth_pass_nb(W, W_new, ctrl, N, tab, ctrl_val, first_pass, chunk_bytes):
        """One iteration of Algorithm 1.

        RACE-FREE: a parallel iteration owns a CHUNK of whole bytes of the
        bitset. Inside the chunk, each byte (8 states) is built in a private
        variable and written ONCE. W is only read. ctrl[k] is written by the
        single thread that owns state k. `removed` is a scalar reduction.
        """
        total = 10 ** N
        nbytes = (total + 7) >> 3
        nchunks = (nbytes + chunk_bytes - 1) // chunk_bytes
        removed = 0
        for ch in prange(nchunks):
            lo = np.empty(N, dtype=np.int64)       # once per chunk
            hi = np.empty(N, dtype=np.int64)
            idx = np.empty(N, dtype=np.int64)
            b0 = ch * chunk_bytes
            b1 = min(nbytes, b0 + chunk_bytes)
            local_removed = 0
            for b in range(b0, b1):
                byte = 0
                for bit in range(8):
                    k = b * 8 + bit
                    if k >= total:
                        break
                    if ((W[b] >> bit) & 1) == 0:
                        continue
                    c = _find_cmd(k, N, tab, W, ctrl_val, first_pass, lo, hi, idx)
                    if c >= 0:
                        byte |= 1 << bit
                        ctrl[k] = c
                    else:
                        local_removed += 1
                W_new[b] = np.uint8(byte)
            removed += local_removed
        return removed


def synthesize_numba(N, W_init=None, chunk_bytes=None):
    """Numba version. Returns (W, ctrl or None, iterations).
    chunk_bytes: bytes of the bitset per parallel chunk (tests use small
    values to force many chunks even for small N)."""
    if chunk_bytes is None:
        chunk_bytes = CHUNK_BYTES
    tab = _get_table()
    ctrl_val = ctrl_const(N)

    # Fast path: constant controller valid everywhere -> no ctrl array.
    if W_init is None:
        dummy = np.zeros(1, dtype=np.uint8)
        if _const_check_nb(N, tab, ctrl_val, dummy, chunk_bytes) == 0:
            return bs_all_ones(N), None, 1

    W = bs_all_ones(N) if W_init is None else W_init.copy()
    first_pass = W_init is None
    W_new = np.zeros_like(W)
    ctrl = np.zeros(10**N, dtype=np.uint32)

    it = 0
    while True:
        it += 1
        W_new[:] = 0
        removed = _synth_pass_nb(W, W_new, ctrl, N, tab, ctrl_val, first_pass, chunk_bytes)
        if removed == 0:
            break
        W, W_new = W_new, W
        first_pass = False

    return W, (None if _all_equal(ctrl, ctrl_val) else ctrl), it


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------
def synthesize(N, W_init=None):
    """
    Algorithm 1 (article S7467, section 2.1) - largest safe set W and a
    static controller.

    W_init : optional bitset of the initial candidate set. Default is
             S = [0,9]^N (the real problem). A smaller set gives harder
             instances used for testing.

    Returns
    -------
    W : np.uint8 bitset, ceil(10**N / 8) bytes
    ctrl : np.uint32 array of size 10**N, or None if u=0.3 everywhere
    nb_iterations : int
    """
    if _HAS_NUMBA and N >= 4:
        return synthesize_numba(N, W_init)
    return synthesize_py(N, W_init)


def ctrl_of(ctrl, k, N):
    """Concretisation (article S7467, section 1.2, equation 7).
    Returns the base-3 command for state k."""
    return ctrl_const(N) if ctrl is None else int(ctrl[k])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def _test_first_pass_N3():
    """Test required by the PDF: N=3 -> 100 % winning, 1 iteration."""
    W, ctrl, it = synthesize(3)
    n = bs_count(W, 3)
    assert n == 1000, f"N=3: expected 1000, got {n}"
    assert it == 1, f"N=3: expected 1 iteration, got {it}"
    assert ctrl is None, "N=3: controller should be constant"
    print("  N=3: 100 % winning, fixed point at iteration 1 - OK")


def _verify_against_oracle(N):
    """Comparison with the corrected oracle (N = 3, 4, 5)."""
    from oracle_fixed import oracle_W, is_safe

    t0 = time.perf_counter()
    W_syn, ctrl_syn, it = synthesize(N)
    t_syn = time.perf_counter() - t0

    W_or, _c, _i = oracle_W(N)
    W_syn_set = {k for k in range(10**N) if bs_get(W_syn, k)}
    W_or_int = {sum(ki * 10**i for i, ki in enumerate(s)) for s in W_or}
    assert W_syn_set == W_or_int, f"N={N}: different W"

    for k in W_syn_set:
        c = ctrl_of(ctrl_syn, k, N)
        kk, cc, state, cmd = k, c, [], []
        for _ in range(N):
            state.append(kk % 10); kk //= 10
        for _ in range(N):
            cmd.append(cc % 3); cc //= 3
        assert is_safe(tuple(state), tuple(cmd), W_or), (N, state, cmd)

    print(f"  N={N}: OK  |W|={len(W_syn_set)}  it={it}  T={t_syn:.3f}s  "
          f"ctrl={'constant' if ctrl_syn is None else 'table'}")


def _reference_W(N, init_states):
    """Independent brute-force Algorithm 1 on Python sets (no bitset, no
    numba, no early exit tricks). Used to check the harder instances."""
    import itertools
    tab = _get_table()
    lo = np.zeros(N, dtype=np.int64)
    hi = np.zeros(N, dtype=np.int64)
    W = set(init_states)
    it = 0
    while True:
        it += 1
        keep = set()
        for k in W:
            for c in range(3**N):
                if not successors_box(k, c, N, tab, lo, hi):
                    continue
                ranges = [range(int(lo[i]), int(hi[i]) + 1) for i in range(N)]
                if all(sum(d * 10**i for i, d in enumerate(cell)) in W
                       for cell in itertools.product(*ranges)):
                    keep.add(k)
                    break
        if keep == W:
            return W, it
        W = keep


def _test_hard_variant(N, name, init):
    """Non-trivial initial safe set (NOT the full grid, and not a box:
    boxes are either fully invariant or empty for this model). The
    constant controller is no longer enough and several iterations are
    needed. Compares the pure-Python version, the Numba version and an
    independent reference; with Numba, also runs the parallel pass
    repeatedly with different thread counts (a race would show up as
    different W between runs)."""
    init = set(init)
    W0 = bs_from_states(init, N)
    ref, it_ref = _reference_W(N, init)

    def as_set(W):
        return {k for k in range(10**N) if bs_get(W, k)}

    Wp, _cp, it_p = synthesize_py(N, W0)
    assert as_set(Wp) == ref and it_p == it_ref, "python != reference"

    assert 0 < len(ref) and (len(ref) < len(init) or it_ref > 1), "instance is trivial"
    msg = f"  N={N} {name}: |W|={len(ref)}/{len(init)} it={it_ref} py OK"
    if _HAS_NUMBA:
        import numba
        saved = numba.get_num_threads()
        results = set()
        for threads in sorted({1, 2, 3, 5, 7, saved}):
            if threads > saved:
                continue
            numba.set_num_threads(threads)
            for chunk in (1, 3, 37, 4096):          # many small chunks .. one chunk
                for _ in range(3):
                    Wn, _cn, it_n = synthesize_numba(N, W0, chunk)
                    assert as_set(Wn) == ref and it_n == it_ref, \
                        f"numba != reference ({threads} threads, chunk={chunk})"
                    results.add(Wn.tobytes())
        numba.set_num_threads(saved)
        assert len(results) == 1, "non-deterministic result (race?)"
        msg += " | numba OK, deterministic"
    print(msg)



# =========================================================
# COMPOSITIONAL SYNTHESIS
# =========================================================

def _composed_box_in_W(model, k, c, N, tab, W, lo, hi):
    """
    Check whether every state in the composed successor
    box belongs to the current winning candidate W.
    """

    if not model.successors_box(k, c, lo, hi):
        return False

    # Enumerate the Cartesian product of successor cells.
    idx = lo.copy()

    while True:

        # Encode the current successor state.
        successor = 0
        power = 1

        for i in range(N):
            successor += int(idx[i]) * power
            power *= 10

        if not bs_get(W, successor):
            return False

        # Increment the multidimensional index.
        j = 0

        while j < N:
            idx[j] += 1

            if idx[j] <= hi[j]:
                break

            idx[j] = lo[j]
            j += 1

        if j == N:
            return True


def synthesize_on_model(model, W_init=None):
    """
    Global safety-game synthesis using a supplied model.

    This is the reference Python implementation for the
    compositional abstraction.

    Returns:
        W: winning set as a bitset
        ctrl: controller array, or None if constant
        iterations: number of fixed-point iterations
    """

    N = model.N
    total = 10 ** N

    tab = model.tab
    ctrl_val = ctrl_const(N)

    if W_init is None:
        W = bs_all_ones(N)
        first_pass = True
    else:
        if len(W_init) != bitset_size(N):
            raise ValueError("Invalid W_init bitset size")

        W = W_init.copy()
        first_pass = False

    W_new = np.zeros_like(W)

    # uint32 is sufficient for command encodings up to N=20.
    # Use uint64 beyond that, although state-space memory
    # becomes impractical much earlier.
    ctrl_dtype = np.uint32 if 3 ** N <= 2**32 else np.uint64
    ctrl = np.zeros(total, dtype=ctrl_dtype)

    lo = np.zeros(N, dtype=np.int64)
    hi = np.zeros(N, dtype=np.int64)

    iterations = 0

    while True:

        iterations += 1
        W_new[:] = 0

        removed = 0

        for k in range(total):

            if not bs_get(W, k):
                continue

            found = False

            # Try the same prioritized control candidates
            # as the original monolithic implementation.
            for c in _candidates_py(N, ctrl_val):

                if _composed_box_in_W(
                    model, k, c, N, tab,
                    W, lo, hi
                ):
                    bs_set(W_new, k)
                    ctrl[k] = c
                    found = True
                    break

            if not found:
                removed += 1

        # Fixed point reached.
        if removed == 0:
            return (
                W_new,
                None if _all_equal(ctrl, ctrl_val) else ctrl,
                iterations
            )

        W = W_new.copy()
        first_pass = False


def synthesize_compositional(
    N,
    block_size=2,
    epsilon=0.0,
    W_init=None
):
    """
    Complete Method 1 pipeline:

        1. Partition the system.
        2. Build local abstractions.
        3. Compose them.
        4. Synthesize a global controller.

    Returns:
        W, ctrl, iterations, model
    """

    from compositional import build_compositional_model

    blocks, local_models, model = build_compositional_model(
        N=N,
        block_size=block_size,
        epsilon=epsilon
    )

    W, ctrl, iterations = synthesize_on_model(
        model,
        W_init=W_init
    )

    print("Compositional synthesis completed.")
    print("Number of blocks:", len(blocks))
    print("Block size:", block_size)
    print("Winning states:", bs_count(W, N))
    print("Iterations:", iterations)

    return W, ctrl, iterations, model



if __name__ == "__main__":
    print("--- Initial check (PDF): N=3 ---")
    _test_first_pass_N3()

    print("\n--- Validation against the corrected oracle (N=3,4,5) ---")
    for N in (3, 4, 5):
        _verify_against_oracle(N)

    print("\n--- Harder variants (several iterations, general path) ---")
    for N in (3, 4):
        dig = lambda k: [(k // 10**i) % 10 for i in range(N)]
        _test_hard_variant(N, "room0<=cell5",
                           (k for k in range(10**N) if dig(k)[0] <= 5))
        _test_hard_variant(N, "k%7!=0",
                           (k for k in range(10**N) if k % 7 != 0))

    print("\n--- Scalability (constant controller expected) ---")
    for N in (6, 7, 8):
        t0 = time.perf_counter()
        W, ctrl, it = synthesize(N)
        dt = time.perf_counter() - t0
        print(f"  N={N}: |W|={bs_count(W, N)}/{10**N}  it={it}  T_ctrl={dt:.3f}s  "
              f"ctrl={'constant' if ctrl is None else 'table'}")