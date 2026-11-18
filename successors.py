try:
    from numba import njit
    _jit = njit(cache=True, nogil=True, boundscheck=False)
except ImportError:                      # lets the tests run on machines without numba
    def _jit(f): return f

@_jit
def successors_box(k, c, N, tab, lo, hi):
    """k: cell int (sum k_i 10^i); c: command int (sum c_i 3^i); N: number of rooms;
    tab: flat int8 table (6000 entries, see local_table.flatten); lo/hi: buffers of length >= N given by the caller.
    Returns 1 and fills lo[i], hi[i] if the whole successor box is inside [0,9]^N, else 0 ('hors zone')."""
    k_first = k % 10
    k_prev = k // (10 ** (N - 1))        # ring: neighbour of room 0 on the left is room N-1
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
            k_next = k_first             # ring: neighbour of room N-1 on the right is room 0
        idx = (((k_prev * 10 + k_cur) * 10 + k_next) * 3 + u) * 2
        a = tab[idx]
        b = tab[idx + 1]
        if a < 0 or b > 9:
            return 0
        lo[i] = a
        hi[i] = b
        k_prev = k_cur
        k_cur = k_next
    return 1