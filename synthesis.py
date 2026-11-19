"""
synthesis.py — Tâche 3 : synthèse monolithique et construction du contrôleur.

Références dans l'article S7467 :
  - Section 2.1 : algorithme 1 (calcul du plus grand ensemble sûr W).
  - Section 1.2 : contrôleur symbolique statique sigma = h(xi), et
    concrétisation u = p(h(q(x))).
  - Théorème 1 : si le contrôleur symbolique maintient xi dans W, alors
    le contrôleur concrétisé maintient x dans l'union des cellules de W.

La table locale (local_table.py) et successors_box (successors.py) sont
déjà validés contre l'oracle (Tâche 2). On ne réimplémente donc RIEN du
calcul de transition : on lit uniquement la table.

Optimisations
  (a) raccourci du premier passage : tant que W = S, "boîte ⊆ W" équivaut
      à "boîte ⊆ [0,9]^N", c'est-à-dire au flag `safe` de la table.
  (b) candidats par dimension : u=0.3 (c=1) essayé en premier partout.
  (c) arrêt dès qu'une commande convient.
  (d) double tampon, W décroissant → terminaison garantie.
  (e) contrôleur constant détecté → non stocké.
  (f) parallélisme Numba (prange) pour N >= 4.

"""

import time
import numpy as np

from local_table import build_local_table, flatten
from successors import successors_box
from conventions import ND, NU

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
POW10 = [10**i for i in range(20)]
POW3 = [3**i for i in range(20)]


def bitset_size(N):
    """Nombre d'octets pour 10**N bits."""
    return (10**N + 7) // 8


def ctrl_const(N):
    """Commande constante u=0.3 partout : tous les chiffres base 3 = 1."""
    return (3**N - 1) // 2


# ---------------------------------------------------------------------------
# Bitset helpers
# ---------------------------------------------------------------------------
def bs_get(W, k):
    return (W[k >> 3] >> (k & 7)) & 1


def bs_set(W, k):
    W[k >> 3] |= np.uint8(1 << (k & 7))


def bs_all_ones(N):
    """W = S = [0, 10**N - 1]."""
    W = np.full(bitset_size(N), 0xFF, dtype=np.uint8)
    rem = (10**N) & 7
    if rem:
        W[-1] = np.uint8((1 << rem) - 1)
    return W


def bs_count(W, N):
    """Nombre de bits à 1 parmi les 10**N premiers."""
    total = 10**N
    full = total >> 3
    rem = total & 7
    c = int(np.unpackbits(W[:full]).sum()) if full else 0
    if rem:
        c += int(np.unpackbits(W[full:full + 1])[:rem].sum())
    return c


# ---------------------------------------------------------------------------
# Table locale (chargée une seule fois par processus)
# ---------------------------------------------------------------------------
_TAB = None


def _get_table():
    global _TAB
    if _TAB is None:
        table, _safe, _t = build_local_table()
        _TAB = flatten(table)
    return _TAB


# ---------------------------------------------------------------------------
# Version Python pure (fallback lisible, pour N ≤ 5 et validation)
# ---------------------------------------------------------------------------
def _succ_in_W_py(k, c, N, tab, W, lo, hi, first_pass):
    """
    Retourne True ssi la boîte successeur de (k, c) est incluse dans W.

    first_pass=True : W = S, donc "⊆ W" ⟺ "⊆ [0,9]^N" ⟺ successeurs_box
    retourne 1 (flag safe de la table). Pas d'énumération.
    first_pass=False : énumération odomètre de la boîte ∏ [lo_i, hi_i].
    """
    if not successors_box(k, c, N, tab, lo, hi):
        return False
    if first_pass:
        return True
    # énumération odomètre
    idx = lo.copy()
    while True:
        cell = 0
        for i in range(N):
            cell += idx[i] * POW10[i]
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
    """Générateur : u=0.3 partout d'abord, puis une pièce à la fois à 0/2,
    puis fallback exhaustif."""
    yield ctrl_val
    for i in range(N):
        for v in (0, 2):
            yield ctrl_val + (v - 1) * POW3[i]
    for c in range(3**N):
        if c != ctrl_val:
            yield c


def synthesize_py(N):
    """Version Python pure, fallback (N ≤ 5)."""
    tab = _get_table()
    W = bs_all_ones(N)
    W_new = np.zeros_like(W)
    ctrl = np.zeros(10**N, dtype=np.uint16)
    ctrl_val = ctrl_const(N)
    lo = np.zeros(N, dtype=np.int64)
    hi = np.zeros(N, dtype=np.int64)

    first_pass = True
    it = 0
    while True:
        it += 1
        W_new[:] = 0
        removed = 0
        for k in range(10**N):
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

    return W, (None if np.all(ctrl == ctrl_val) else ctrl), it


# ---------------------------------------------------------------------------
# Version Numba (performante, N ≥ 4)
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
    def _succ_in_W_nb(k, c, N, tab, W, first_pass):
        """Version Numba : lit la table et teste l'inclusion dans W."""
        k_first = k % 10
        k_prev = k // (10 ** (N - 1))
        k_cur = k_first
        k_rest = k // 10
        c_rest = c
        lo = np.empty(N, dtype=np.int64)
        hi = np.empty(N, dtype=np.int64)
        for i in range(N):
            u = c_rest % 3
            c_rest //= 3
            if i < N - 1:
                k_next = k_rest % 10
                k_rest //= 10
            else:
                k_next = k_first
            idx = (((k_prev * 10 + k_cur) * 10 + k_next) * 3 + u) * 2
            a = tab[idx]
            b = tab[idx + 1]
            if a < 0 or b > 9:
                return False
            lo[i] = a
            hi[i] = b
            k_prev = k_cur
            k_cur = k_next
        if first_pass:
            return True
        # énumération odomètre
        idx = lo.copy()
        while True:
            cell = 0
            for i in range(N):
                cell += idx[i] * POW10[i]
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

    @njit(cache=True, nogil=True, boundscheck=False, parallel=True)
    def _synth_pass_nb(W, W_new, ctrl, N, tab, ctrl_val, first_pass):
        total = 10 ** N
        removed = 0
        for k in prange(total):
            if _bs_get_nb(W, k) == 0:
                continue
            found = False
            # 1) u=0.3 partout
            if _succ_in_W_nb(k, ctrl_val, N, tab, W, first_pass):
                ctrl[k] = ctrl_val
                W_new[k >> 3] |= np.uint8(1 << (k & 7))
                found = True
            else:
                # 2) une pièce à la fois
                for i in range(N):
                    if found:
                        break
                    for v in (0, 2):
                        c = ctrl_val + (v - 1) * POW3[i]
                        if _succ_in_W_nb(k, c, N, tab, W, first_pass):
                            ctrl[k] = c
                            W_new[k >> 3] |= np.uint8(1 << (k & 7))
                            found = True
                            break
                # 3) fallback exhaustif
                if not found:
                    for c in range(3 ** N):
                        if c == ctrl_val:
                            continue
                        if _succ_in_W_nb(k, c, N, tab, W, first_pass):
                            ctrl[k] = c
                            W_new[k >> 3] |= np.uint8(1 << (k & 7))
                            found = True
                            break
            if not found:
                removed += 1
        return removed


def synthesize_numba(N):
    """Version Numba (N ≥ 4)."""
    tab = _get_table()
    W = bs_all_ones(N)
    W_new = np.zeros_like(W)
    ctrl = np.zeros(10**N, dtype=np.uint16)
    ctrl_val = ctrl_const(N)

    first_pass = True
    it = 0
    while True:
        it += 1
        W_new[:] = 0
        removed = _synth_pass_nb(W, W_new, ctrl, N, tab, ctrl_val, first_pass)
        if removed == 0:
            break
        W, W_new = W_new, W
        first_pass = False

    return W, (None if np.all(ctrl == ctrl_val) else ctrl), it


# ---------------------------------------------------------------------------
# Interface publique
# ---------------------------------------------------------------------------
def synthesize(N):
    """
    Algorithme 1 (article S7467, section 2.1) — synthèse du plus grand
    ensemble sûr W et d'un contrôleur statique.

    Returns
    -------
    W : np.uint8 bitset, taille ceil(10**N / 8)
    ctrl : np.uint16 de taille 10**N, ou None si u=0.3 partout
    nb_iterations : int
    """
    if _HAS_NUMBA and N >= 4:
        return synthesize_numba(N)
    return synthesize_py(N)


def ctrl_of(ctrl, k, N):
    """Concrétisation (article S7467, section 1.2, équation 7).
    Retourne la commande (base 3) pour l'état k."""
    return ctrl_const(N) if ctrl is None else int(ctrl[k])


# ---------------------------------------------------------------------------
# Tests et validation
# ---------------------------------------------------------------------------
def _test_first_pass_N3():
    """Test imposé par le PDF : N=3 → 100 % gagnant, 1 itération."""
    W, ctrl, it = synthesize(3)
    n = bs_count(W, 3)
    assert n == 1000, f"N=3 : attendu 1000, obtenu {n}"
    assert it == 1, f"N=3 : attendu 1 itération, obtenu {it}"
    assert ctrl is None, "N=3 : contrôleur devrait être constant"
    print(f"  N=3 : 100 % gagnant, point fixe à l'itération 1 — OK")


def _verify_against_oracle(N):
    """Comparaison avec l'oracle corrigé (N=3,4,5)."""
    from oracle_fixed import oracle_W, is_safe

    t0 = time.perf_counter()
    W_syn, ctrl_syn, it = synthesize(N)
    t_syn = time.perf_counter() - t0

    W_or, _ctrl_or, _it_or = oracle_W(N)

    W_syn_set = {k for k in range(10**N) if bs_get(W_syn, k)}
    W_or_int = set()
    for s in W_or:
        v = 0
        for i, ki in enumerate(s):
            v += ki * POW10[i]
        W_or_int.add(v)

    assert W_syn_set == W_or_int, (
        f"N={N} : W différents (synth {len(W_syn_set)} vs oracle {len(W_or_int)})"
    )

    # Vérifie que le contrôleur est sûr (Théorème 1)
    for k in W_syn_set:
        c = ctrl_of(ctrl_syn, k, N)
        kk, cc = k, c
        state, cmd = [], []
        for _ in range(N):
            state.append(kk % 10); kk //= 10
        for _ in range(N):
            cmd.append(cc % 3); cc //= 3
        assert is_safe(tuple(state), tuple(cmd), W_or), (
            f"N={N} : commande non sûre pour {tuple(state)} : {tuple(cmd)}"
        )

    print(f"  N={N} : OK  |W|={len(W_syn_set)}  itérations={it}  "
          f"T_synth={t_syn:.3f}s  ctrl="
          f"{'constant' if ctrl_syn is None else 'table'}")


if __name__ == "__main__":
    print("--- Vérification de départ (PDF) : N=3 ---")
    _test_first_pass_N3()

    print("\n--- Validation contre l'oracle corrigé (N=3,4,5) ---")
    for N in (3, 4, 5):
        _verify_against_oracle(N)

    print("\n--- Scalabilité (contrôleur constant attendu) ---")
    for N in (6, 7, 8):
        t0 = time.perf_counter()
        W, ctrl, it = synthesize(N)
        dt = time.perf_counter() - t0
        print(f"  N={N} : |W|={bs_count(W, N)}/{10**N}  itérations={it}  "
              f"T_ctrl={dt:.3f}s  ctrl="
              f"{'constant' if ctrl is None else 'table'}")