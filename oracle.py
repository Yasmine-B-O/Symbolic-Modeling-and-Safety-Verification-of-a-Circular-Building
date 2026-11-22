"""Corrected version of the teammate's oracle.py (original kept in original_task1/).
Fixes: (1) imports; (2) get_cell_bounds used the position in the tuple instead of the cell value k;
(3) touched_cells clipped to [0,9] so an escaping box looked safe -> now returns None ('hors zone');
(4) border rule (bound exactly on a cell edge includes the neighbour cell) in exact integers, no float division;
(5) the controller returned was the one of the previous iteration; (6) optional list of ALL safe commands.
Still deliberately simple and made of plain Python sets."""
import itertools
from building_model import f_exact

LOW0, W = 34000, 1000            # 17 degC *2000 ; cell width 0.5 degC *2000

def get_cell_bounds(cell):
    return [(LOW0 + W * k, LOW0 + W * (k + 1)) for k in cell]

def compute_successor_box(cell, cmd):
    N = len(cell); cb = get_cell_bounds(cell); out = []
    for i in range(N):
        l, r = (i - 1) % N, (i + 1) % N
        lo = f_exact(cb[i][0], cb[l][0], cb[r][0], cmd[i])     # f is monotone: lower corner -> lower bound
        hi = f_exact(cb[i][1], cb[l][1], cb[r][1], cmd[i])     # upper corner -> upper bound
        out.append((lo, hi))
    return out

def touched_ranges(box):
    """Per-room (ilo, ihi) with the border rule, or None if any room can leave [0,9]."""
    res = []
    for lo, hi in box:
        d = lo - LOW0
        ilo = d // W - (1 if d % W == 0 else 0)
        ihi = (hi - LOW0) // W
        if ilo < 0 or ihi > 9:
            return None
        res.append((ilo, ihi))
    return res

def touched_cells(box):
    r = touched_ranges(box)
    return None if r is None else list(itertools.product(*[range(a, b + 1) for a, b in r]))

def is_safe(state, cmd, Wset):
    cells = touched_cells(compute_successor_box(state, cmd))
    return cells is not None and all(c in Wset for c in cells)

def safe_commands(state, Wset, N):
    return [c for c in itertools.product((0, 1, 2), repeat=N) if is_safe(state, c, Wset)]

def oracle_W(N):
    W_set = set(itertools.product(range(10), repeat=N))
    cmds = list(itertools.product((0, 1, 2), repeat=N))
    it = 0
    while True:
        it += 1
        new_W, ctrl = set(), {}
        for s in W_set:
            for c in cmds:
                if is_safe(s, c, W_set):
                    new_W.add(s); ctrl[s] = c; break
        if new_W == W_set:
            return W_set, ctrl, it
        W_set = new_W