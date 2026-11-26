"""
synthesis.py - Task 3: monolithic, compositional global, and
assume-guarantee local synthesis.

References in article S7467:
  - Section 2.1 : Algorithm 1 (largest safe set W).
  - Section 1.2 : static symbolic controller sigma = h(xi), concretisation
    u = p(h(q(x))).
  - Theorem 1   : if the symbolic controller keeps xi in W, the concretised
    controller keeps x in the union of the cells of W.

Local table (local_table.py) and successors_box (successors.py) are already
validated against the oracle (Task 2): we only READ the table here.
"""

from dataclasses import dataclass
import itertools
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
        if _succ_in_W_nb(k, ctrl_val, N, tab, W, first_pass, lo, hi, idx):
            return ctrl_val
        p3 = 1
        for i in range(N):
            for v in (0, 2):
                c = ctrl_val + (v - 1) * p3
                if _succ_in_W_nb(k, c, N, tab, W, first_pass, lo, hi, idx):
                    return c
            p3 *= 3
        for c in range(3 ** N):
            if c != ctrl_val:
                if _succ_in_W_nb(k, c, N, tab, W, first_pass, lo, hi, idx):
                    return c
        return -1

    CHUNK_BYTES = 4096

    @njit(cache=True, nogil=True, boundscheck=False, parallel=True)
    def _const_check_nb(N, tab, ctrl_val, dummyW, chunk_bytes):
        total = 10 ** N
        nbytes = (total + 7) >> 3
        nchunks = (nbytes + chunk_bytes - 1) // chunk_bytes
        bad = 0
        for ch in prange(nchunks):
            lo = np.empty(N, dtype=np.int64)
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
        total = 10 ** N
        nbytes = (total + 7) >> 3
        nchunks = (nbytes + chunk_bytes - 1) // chunk_bytes
        removed = 0
        for ch in prange(nchunks):
            lo = np.empty(N, dtype=np.int64)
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
    """Numba version. Returns (W, ctrl or None, iterations)."""
    if chunk_bytes is None:
        chunk_bytes = CHUNK_BYTES
    tab = _get_table()
    ctrl_val = ctrl_const(N)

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
    """
    if _HAS_NUMBA and N >= 4:
        return synthesize_numba(N, W_init)
    return synthesize_py(N, W_init)


def ctrl_of(ctrl, k, N):
    """Concretisation (article S7467, section 1.2, equation 7).
    Returns the base-3 command for state k."""
    return ctrl_const(N) if ctrl is None else int(ctrl[k])


# ===========================================================================
# COMPOSITIONAL GLOBAL SYNTHESIS (exact on small/medium N)
# ===========================================================================
def _composed_box_in_W(model, k, c, N, tab, W, lo, hi):
    """Check whether every state in the composed successor box belongs to W."""
    if not model.successors_box(k, c, lo, hi):
        return False

    idx = lo.copy()
    while True:
        successor = 0
        power = 1
        for i in range(N):
            successor += int(idx[i]) * power
            power *= 10
        if not bs_get(W, successor):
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


def synthesize_on_model(model, W_init=None):
    """Global safety-game synthesis using a supplied composed model."""
    N = model.N
    total = 10 ** N
    ctrl_val = ctrl_const(N)

    if W_init is None:
        W = bs_all_ones(N)
    else:
        if len(W_init) != bitset_size(N):
            raise ValueError("Invalid W_init bitset size")
        W = W_init.copy()

    W_new = np.zeros_like(W)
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
            for c in _candidates_py(N, ctrl_val):
                if _composed_box_in_W(model, k, c, N, model.tab, W, lo, hi):
                    bs_set(W_new, k)
                    ctrl[k] = c
                    found = True
                    break

            if not found:
                removed += 1

        if removed == 0:
            return (
                W_new,
                None if _all_equal(ctrl, ctrl_val) else ctrl,
                iterations,
            )

        W = W_new.copy()


# ===========================================================================
# ASSUME-GUARANTEE / LOCAL-CONTROLLER SYNTHESIS (scales to large N)
# ===========================================================================
@dataclass
class BlockController:
    """Local safety set and controller for one block of dimensions."""
    block_id: int
    dimensions: tuple
    interfaces: tuple
    safe_local_states: set        # set of local state tuples (x_{i_0}, ..., x_{i_{m-1}})
    local_ctrl: dict              # maps local state tuple -> local command tuple (u_{i_0}, ...)


@dataclass
class AssumeGuaranteeResult:
    """Scalable compositional synthesis result without a global 10^N bitset."""
    N: int
    block_controllers: list
    iterations: int
    model: object
    guaranteed_coord_sets: dict   # coord i -> allowed values in {0..9} under guarantee


def _coord_to_block_map(local_models):
    """Map each global dimension index i -> (block_idx, pos_within_block)."""
    owner = {}
    for b_idx, lm in enumerate(local_models):
        for pos, dim in enumerate(lm["dimensions"]):
            if dim in owner:
                raise ValueError(f"Duplicate dimension {dim} across local models")
            owner[dim] = (b_idx, pos)
    return owner


def _local_candidates(m):
    """Prioritized local commands of length m: constant 1 (u=0.3) first."""
    const_cmd = (1,) * m
    yield const_cmd
    for pos in range(m):
        for v in (0, 2):
            cmd = list(const_cmd)
            cmd[pos] = v
            yield tuple(cmd)
    for cmd in itertools.product((0, 1, 2), repeat=m):
        if cmd != const_cmd:
            yield cmd


def synthesize_assume_guarantee(
    N,
    block_size=2,
    epsilon=0.0,
    allowed_coords=None,
):
    """
    Assume-guarantee local-controller synthesis over blocks.

    Instead of building a global 10^N bitset, each block B synthesizes a
    local safe set and local controller over its own dimensions and boundary
    interfaces, assuming neighboring coordinates stay within their currently
    guaranteed safe sets.

    allowed_coords: optional dict {coord_idx: set_of_allowed_digits_in_0_to_9}
        to specify per-coordinate initial constraints (e.g., {0: {0,1,2,3,4,5}}).

    Returns:
        AssumeGuaranteeResult
    """
    from compositional import build_compositional_model

    blocks, local_models, model = build_compositional_model(
        N=N,
        block_size=block_size,
        epsilon=epsilon,
    )
    tab = model.tab
    owner = _coord_to_block_map(local_models)

    if len(owner) != N or set(owner.keys()) != set(range(N)):
        raise ValueError("Local models must partition 0..N-1 exactly once")

    # Initialize per-coordinate allowed values in [0..9]
    coord_allowed = {}
    for i in range(N):
        if allowed_coords is not None and i in allowed_coords:
            vals = set(allowed_coords[i])
            if not vals.issubset(range(ND)):
                raise ValueError(f"Invalid coordinate values for dim {i}")
            coord_allowed[i] = vals
        else:
            coord_allowed[i] = set(range(ND))

    # Initialize per-block local safe state sets from Cartesian product of coord_allowed
    block_safe_sets = []
    for lm in local_models:
        dims = lm["dimensions"]
        local_dom = [sorted(coord_allowed[d]) for d in dims]
        block_safe_sets.append(set(itertools.product(*local_dom)))

    block_ctrls = [{} for _ in local_models]
    iterations = 0

    while True:
        iterations += 1
        changed = False

        # Recompute guaranteed values per coordinate from current block_safe_sets
        guaranteed_vals = {i: set() for i in range(N)}
        for b_idx, lm in enumerate(local_models):
            dims = lm["dimensions"]
            for st in block_safe_sets[b_idx]:
                for pos, d in enumerate(dims):
                    guaranteed_vals[d].add(st[pos])

        next_safe_sets = []
        next_ctrls = []

        for b_idx, lm in enumerate(local_models):
            dims = lm["dimensions"]
            m = len(dims)
            ifaces = lm["interfaces"]

            # Neighboring coordinates that affect transitions of dimensions in `dims`
            ext_coords = tuple(sorted(set(ifaces) - set(dims)))
            ext_domains = [sorted(guaranteed_vals[c]) for c in ext_coords]

            new_safe = set()
            new_ctrl = {}

            # If any external boundary variable has no guaranteed values left,
            # no assumption can be satisfied safely.
            if any(len(dom) == 0 for dom in ext_domains):
                next_safe_sets.append(new_safe)
                next_ctrls.append(new_ctrl)
                if new_safe != block_safe_sets[b_idx]:
                    changed = True
                continue

            for local_st in block_safe_sets[b_idx]:
                local_state_map = {dims[pos]: local_st[pos] for pos in range(m)}

                chosen_cmd = None
                for cmd in _local_candidates(m):
                    cmd_map = {dims[pos]: cmd[pos] for pos in range(m)}
                    all_ext_ok = True

                    for ext_vals in itertools.product(*ext_domains):
                        state_lookup = dict(local_state_map)
                        for idx_e, c_dim in enumerate(ext_coords):
                            state_lookup[c_dim] = ext_vals[idx_e]

                        # Check every coordinate i in this block under assumption ext_vals
                        for i in dims:
                            prev_i = (i - 1) % N
                            next_i = (i + 1) % N

                            k_prev = state_lookup[prev_i]
                            k_cur = state_lookup[i]
                            k_next = state_lookup[next_i]
                            u = cmd_map[i]

                            t = (((k_prev * ND + k_cur) * ND + k_next) * NU + u) * 2
                            lo_i = int(tab[t])
                            hi_i = int(tab[t + 1])

                            # Must stay inside [0, 9] and inside guaranteed sets
                            if lo_i < 0 or hi_i >= ND:
                                all_ext_ok = False
                                break

                            target_set = (
                                next_safe_sets[b_idx] if False
                                else guaranteed_vals[i]
                            )
                            for v in range(lo_i, hi_i + 1):
                                if v not in target_set:
                                    all_ext_ok = False
                                    break
                            if not all_ext_ok:
                                break

                        if not all_ext_ok:
                            break

                    if all_ext_ok:
                        chosen_cmd = cmd
                        break

                if chosen_cmd is not None:
                    new_safe.add(local_st)
                    new_ctrl[local_st] = chosen_cmd

            if new_safe != block_safe_sets[b_idx] or new_ctrl != block_ctrls[b_idx]:
                changed = True

            next_safe_sets.append(new_safe)
            next_ctrls.append(new_ctrl)

        block_safe_sets = next_safe_sets
        block_ctrls = next_ctrls

        if not changed:
            break

    final_guaranteed = {i: set() for i in range(N)}
    controllers = []
    for b_idx, lm in enumerate(local_models):
        dims = lm["dimensions"]
        for st in block_safe_sets[b_idx]:
            for pos, d in enumerate(dims):
                final_guaranteed[d].add(st[pos])
        controllers.append(
            BlockController(
                block_id=b_idx,
                dimensions=dims,
                interfaces=lm["interfaces"],
                safe_local_states=block_safe_sets[b_idx],
                local_ctrl=block_ctrls[b_idx],
            )
        )

    return AssumeGuaranteeResult(
        N=N,
        block_controllers=controllers,
        iterations=iterations,
        model=model,
        guaranteed_coord_sets=final_guaranteed,
    )


def local_ctrl_of(ag_result, k):
    """
    Evaluate the distributed assume-guarantee controller for global state k
    without needing a 10^N state table.

    Returns the base-3 global command integer c = sum(u_i * 3^i), or None
    if any block is not in its local safe set.
    """
    N = ag_result.N
    digits = [(k // (10 ** i)) % 10 for i in range(N)]
    cmd_digits = [1] * N

    for bc in ag_result.block_controllers:
        local_st = tuple(digits[d] for d in bc.dimensions)
        u_tuple = bc.local_ctrl.get(local_st)
        if u_tuple is None:
            return None
        for pos, d in enumerate(bc.dimensions):
            cmd_digits[d] = u_tuple[pos]

    c = 0
    p3 = 1
    for u in cmd_digits:
        c += u * p3
        p3 *= 3
    return c


def synthesize_compositional(
    N,
    block_size=2,
    epsilon=0.0,
    W_init=None,
    mode="assume_guarantee",
    allowed_coords=None,
):
    """
    Complete compositional synthesis pipeline:
        1. Partition the system.
        2. Build local abstractions.
        3. Compose them.
        4. Synthesize controller (assume-guarantee for large N, or global).

    mode:
        - "assume_guarantee": local per-block synthesis over local states +
          boundary assumptions (scales to large N, no 10^N bitset).
        - "global": exact global safety-game synthesis over 10^N states
          (recommended for N <= 6).
    """
    if mode == "assume_guarantee":
        ag = synthesize_assume_guarantee(
            N=N,
            block_size=block_size,
            epsilon=epsilon,
            allowed_coords=allowed_coords,
        )
        print("Assume-guarantee compositional synthesis completed.")
        print("Number of blocks:", len(ag.block_controllers))
        print("Block size:", block_size)
        print("Iterations:", ag.iterations)
        return ag

    if mode == "global":
        from compositional import build_compositional_model

        blocks, local_models, model = build_compositional_model(
            N=N,
            block_size=block_size,
            epsilon=epsilon,
        )
        W, ctrl, iterations = synthesize_on_model(
            model,
            W_init=W_init,
        )
        print("Global compositional synthesis completed.")
        print("Number of blocks:", len(blocks))
        print("Block size:", block_size)
        print("Winning states:", bs_count(W, N))
        print("Iterations:", iterations)
        return W, ctrl, iterations, model

    raise ValueError(f"Unknown mode: {mode!r} (expected 'assume_guarantee' or 'global')")


if __name__ == "__main__":
    print("--- Initial check (PDF): N=3 ---")
    W3, ctrl3, it3 = synthesize(3)
    assert bs_count(W3, 3) == 1000 and it3 == 1 and ctrl3 is None
    print("  N=3: 100 % winning, fixed point at iteration 1 - OK")

    print("\n--- Assume-guarantee synthesis at N=200 ---")
    t0 = time.perf_counter()
    ag200 = synthesize_assume_guarantee(N=200, block_size=2)
    dt200 = time.perf_counter() - t0
    all_10 = all(len(v) == 10 for v in ag200.guaranteed_coord_sets.values())
    print(
        f"  N=200: blocks={len(ag200.block_controllers)} "
        f"it={ag200.iterations} all_0..9_guaranteed={all_10} T={dt200:.4f}s"
    )