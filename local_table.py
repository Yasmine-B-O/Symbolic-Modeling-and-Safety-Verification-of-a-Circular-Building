"""Coordinate i of the successor depends only on (k_{i-1}, k_i, k_{i+1}, u_i)."""
import time
import numpy as np
from building_model import f_exact, SCALE
from conventions import ND, NU

LOW0, W = 17 * SCALE, SCALE // 2         # 34000, 1000 : cell k = [LOW0 + W k, LOW0 + W (k+1)] (x2000)

def build_local_table():
    """-> table (10,10,10,3,2) int8 [ilo, ihi], safe (10,10,10,3) bool, T_abs (seconds)."""

    t0 = time.perf_counter()

    a, b, c, u = (v.astype(np.int64) for v in np.meshgrid(*(np.arange(n) for n in (ND, ND, ND, NU)), indexing="ij"))
    # f is non-decreasing in every variable -> lower corner gives the lower bound, upper corner the upper bound.
    # f_exact(current, left, right, command): left = k_{i-1} (axis a), current = k_i (axis b), right = k_{i+1} (axis c)

    lo = f_exact(LOW0 + W * b,       LOW0 + W * a,       LOW0 + W * c,       u)
    hi = f_exact(LOW0 + W * (b + 1), LOW0 + W * (a + 1), LOW0 + W * (c + 1), u)

    # corners are multiples of 1000, so floor division inside f_exact must be exact (no rounding hidden):
    num_lo = 900 * (W * (a + c - 2 * b)) + 90 * (-2000 - (LOW0 + W * b)) + 54 * u * (100000 - (LOW0 + W * b))

    assert not (num_lo % SCALE).any(), "inexact division at a lower corner"
    d_lo, d_hi = lo - LOW0, hi - LOW0
    ilo = d_lo // W - (d_lo % W == 0)      # lower bound exactly on a border -> include the cell below
    ihi = d_hi // W                        # upper bound exactly on a border -> floor already gives the cell above
    ilo = np.clip(ilo, -1, ND); ihi = np.clip(ihi, -1, ND)     # only "inside [0,9] or not" matters
    safe = (ilo >= 0) & (ihi <= ND - 1)
    table = np.stack([ilo, ihi], axis=-1).astype(np.int8)
    return table, safe, time.perf_counter() - t0

def flatten(table):
    """Flat int8 array (6000 bytes). Index = ((((a*10+b)*10+c)*3+u)*2) + {0: ilo, 1: ihi}."""
    return np.ascontiguousarray(table).reshape(-1)