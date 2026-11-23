"""
streaming.py — Tâche 4 : vérification en streaming du contrôleur constant u=0.3.

Vérifie, pour chaque état k ∈ [0, 10^N-1], que la commande constante u=0.3
(c=1 partout) maintient toutes les pièces dans [0,9] (cellules 17-22°C).

Mémoire constante en N : on ne stocke jamais W ni l'état complet.
Parcours en odomètre (k0 varie le plus vite) + mise à jour incrémentale :
quand seul k0 change, seuls les triplets aux positions 0, 1 et N-1 changent
→ ~3 lectures de table par état.

Preuve (Tâche 5) : avec u=0.3, T_i^+ = 0.028·T_i + 0.45·(T_{i-1}+T_{i+1}) + 1.305,
qui envoie [17,22] dans [17.081, 21.721] ⊂ [17,22]. Donc safe[a,b,c,1] est vrai
pour les 1000 triplets, et verify_streaming(N) doit renvoyer True pour tout N.
"""
import time
import numpy as np
from local_table import build_local_table, flatten
from synthesis import _get_table

try:
    from numba import njit, prange, get_num_threads
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

_TAB = None


if _HAS_NUMBA:
    @njit(cache=True, nogil=True, boundscheck=False)
    def _verify_range_nb(N, tab, lo, hi):
        """Vérifie les états [lo, hi). Retourne True s'ils sont tous sûrs."""
        k = np.empty(N, dtype=np.int64)
        tmp = lo
        for i in range(N):
            k[i] = tmp % 10
            tmp //= 10

        safe_pos = np.empty(N, dtype=np.bool_)
        n_unsafe = 0

        # Positions dont le triplet contient k[0] (celles qui changent
        # quand seul k[0] s'incrémente). Tableau de taille FIXE 3 + compteur,
        # pour que le type soit identique quel que soit N (exigence numba).
        aff = np.empty(3, dtype=np.int64)
        if N == 1:
            aff[0] = 0
            n_aff = 1
        elif N == 2:
            aff[0] = 0
            aff[1] = 1
            n_aff = 2
        else:
            aff[0] = 0
            aff[1] = 1
            aff[2] = N - 1
            n_aff = 3

        # Balayage initial : calcul des N triplets pour l'état de départ.
        for i in range(N):
            prev = k[(i - 1) % N]
            cur = k[i]
            nxt = k[(i + 1) % N]
            idx = (((prev * 10 + cur) * 10 + nxt) * 3 + 1) * 2
            a = tab[idx]
            b = tab[idx + 1]
            s = (a >= 0) and (b <= 9)
            safe_pos[i] = s
            if not s:
                n_unsafe += 1

        for state_idx in range(lo, hi):
            if n_unsafe > 0:
                return False
            if state_idx == hi - 1:
                break

            k[0] += 1
            if k[0] < 10:
                # Cas courant : seul k[0] a changé → on ne recalcule que
                # les positions aff[0..n_aff-1] (~3 triplets).
                for j in range(n_aff):
                    i = aff[j]
                    if not safe_pos[i]:
                        n_unsafe -= 1
                    prev = k[(i - 1) % N]
                    cur = k[i]
                    nxt = k[(i + 1) % N]
                    idx = (((prev * 10 + cur) * 10 + nxt) * 3 + 1) * 2
                    a = tab[idx]
                    b = tab[idx + 1]
                    s = (a >= 0) and (b <= 9)
                    safe_pos[i] = s
                    if not s:
                        n_unsafe += 1
            else:
                # Retenue : k[0] était 9 → repasse à 0, k[1] s'incrémente, etc.
                k[0] = 0
                j = 1
                while j < N and k[j] == 9:
                    k[j] = 0
                    j += 1
                if j >= N:
                    break
                k[j] += 1
                # Recalcul complet des N triplets (rare : ~10 % des états).
                for i in range(N):
                    if not safe_pos[i]:
                        n_unsafe -= 1
                    prev = k[(i - 1) % N]
                    cur = k[i]
                    nxt = k[(i + 1) % N]
                    idx = (((prev * 10 + cur) * 10 + nxt) * 3 + 1) * 2
                    a = tab[idx]
                    b = tab[idx + 1]
                    s = (a >= 0) and (b <= 9)
                    safe_pos[i] = s
                    if not s:
                        n_unsafe += 1
        return n_unsafe == 0

    @njit(cache=True, nogil=True, parallel=True)
    def _verify_streaming_nb(N, tab, n_threads):
        total = 10 ** N
        block = ((total + n_threads - 1) // n_threads + 63) // 64 * 64
        n_blocks = (total + block - 1) // block
        flags = np.ones(n_blocks, dtype=np.bool_)
        for b in prange(n_blocks):
            lo = b * block
            hi = lo + block
            if hi > total:
                hi = total
            flags[b] = _verify_range_nb(N, tab, lo, hi)
        for b in range(n_blocks):
            if not flags[b]:
                return False
        return True


def _verify_streaming_py(N, tab):
    """Fallback Python (petits N uniquement)."""
    total = 10 ** N
    for state in range(total):
        k = state
        digits = []
        for _ in range(N):
            digits.append(k % 10)
            k //= 10
        for i in range(N):
            prev = digits[(i - 1) % N]
            cur = digits[i]
            nxt = digits[(i + 1) % N]
            idx = (((prev * 10 + cur) * 10 + nxt) * 3 + 1) * 2
            a = tab[idx]
            b = tab[idx + 1]
            if a < 0 or b > 9:
                return False
    return True


def verify_streaming(N):
    """
    Vérifie que, pour tout état k, la commande constante u=0.3 maintient
    toutes les pièces dans [0,9] (bornes de cellule).

    Mémoire : O(N) + 6 Ko (table locale).
    Temps : O(10^N) avec ~3 lectures de table par état.
    """
    tab = _get_table()
    if _HAS_NUMBA:
        return bool(_verify_streaming_nb(N, tab, get_num_threads()))
    return _verify_streaming_py(N, tab)


if __name__ == "__main__":
    for N in (3, 4, 5, 6):
        t0 = time.perf_counter()
        ok = verify_streaming(N)
        dt = time.perf_counter() - t0
        print(f"N={N} : verify_streaming = {ok}  (T_ctrl={dt:.3f}s)")