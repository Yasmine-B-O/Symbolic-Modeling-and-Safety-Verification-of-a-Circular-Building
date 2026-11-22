import time
import numpy as np
import numba
from building_model import f_exact, f_vectorized, SCALE, check_monotonicity
from synthesis import synthesize, synthesize_py, synthesize_numba, bs_get, bs_count, bs_from_states, _HAS_NUMBA
from local_table import build_local_table, flatten
from successors import successors_box

# --- 1. INDEPENDENT REFERENCE (For Harder Variants) ------------------------
def _reference_W(N, init_states):
    """
    Independent brute-force Algorithm 1 on Python sets (no bitset, no numba, no early exit tricks).
    Used to check the harder instances (where the constant command fails).
    """
    import itertools
    table, _, _ = build_local_table()
    tab = flatten(table)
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

# --- 2. TEST: Monotonicity -------------------------------------------------
def test_monotonicity(N=5, num_tests=100):
    print(f"--- Test de Monotonie (N={N}, {num_tests} tests) ---")
    for _ in range(num_tests):
        x = np.random.randint(17 * SCALE, 22 * SCALE, size=N)
        delta = np.random.randint(0, 1000, size=N)
        y = x + delta
        C = np.random.randint(0, 3, size=N)
        
        fx = f_vectorized(x, C)
        fy = f_vectorized(y, C)
        
        if not np.all(fx <= fy):
            print("ERREUR : Monotonie violée !")
            return False
    print("Monotonie validée.")
    return True

# --- 3. TEST: Closed-Loop Simulation ----------------------------------------
def get_cell_indices(x_celsius):
    return np.clip(np.floor((x_celsius - 17.0) / 0.5).astype(int), 0, 9)

def encode_state(cell_indices):
    k = 0
    for i, idx in enumerate(cell_indices):
        k += int(idx) * (10**i)
    return k

def decode_command(c, N):
    cmd = []
    for _ in range(N):
        cmd.append(c % 3)
        c //= 3
    return np.array(cmd)

def test_closed_loop_simulation(N, num_steps=1000, num_simulations=5):
    print(f"\n--- Simulation en boucle fermée (N={N}, {num_steps} pas) ---")
    
    # 1. Synthèse
    print("  Synthèse du contrôleur en cours...")
    W, ctrl, it = synthesize(N)
    
    # 2. Simulations
    for sim in range(num_simulations):
        x0_celsius = np.random.uniform(17.0, 22.0, size=N)
        x_celsius = x0_celsius.copy()
        
        for step in range(num_steps):
            cells = get_cell_indices(x_celsius)
            k = encode_state(cells)
            c = ctrl[k] if ctrl is not None else (3**N - 1) // 2
            
            cmd_array = decode_command(c, N)
            u_real = cmd_array * 0.3
            
            t = x_celsius
            t_left = np.roll(t, 1)
            t_right = np.roll(t, -1)
            x_next = t + 0.45*(t_left + t_right - 2*t) + 0.045*(-1 - t) + 0.09*(50 - t)*u_real
            
            if np.any(x_next < 17.0) or np.any(x_next > 22.0):
                print(f" ÉCHEC à l'étape {step} : Température sortie de [17, 22] !")
                return False
            
            x_celsius = x_next
            
    print(f"{num_simulations} simulations de {num_steps} pas réussies.")
    return True

# --- 4. TEST: Harder Variants -----------------------------------------------
def test_harder_variant(N, name, init_states):
    print(f"\n--- Harder Variant: {name} (N={N}) ---")
    
    init_set = set(init_states)
    W0 = bs_from_states(init_set, N)
    
    # 1. Reference
    ref, it_ref = _reference_W(N, init_set)
    assert 0 < len(ref) and (len(ref) < len(init_set) or it_ref > 1), "Instance is trivial!"
    
    def as_set(W):
        return {k for k in range(10**N) if bs_get(W, k)}

    # 2. Pure Python
    Wp, _cp, it_p = synthesize_py(N, W0)
    assert as_set(Wp) == ref and it_p == it_ref, "Python != Reference"
    print(f"Python matches reference. |W|={len(ref)}/{len(init_set)} it={it_ref}")

    # 3. Numba Determinism
    if _HAS_NUMBA:
        saved = numba.get_num_threads()
        results = set()
        for threads in sorted({1, 2, 3, 5, saved}):
            if threads > saved:
                continue
            numba.set_num_threads(threads)
            for _ in range(5):
                Wn, _cn, it_n = synthesize_numba(N, W0)
                assert as_set(Wn) == ref and it_n == it_ref, f"Numba != Reference ({threads} threads)"
                results.add(Wn.tobytes())
        numba.set_num_threads(saved)
        assert len(results) == 1, "Non-deterministic result (race?)"
        print(f"Numba matches reference and is deterministic across {len(results)} thread config.")

if __name__ == "__main__":
    print("=== STARTING VALIDATION SUITE ===")
    
    # 1. Test Monotonicity
    test_monotonicity(N=5)
    
    # 2. Test Closed-Loop
    for N in [3, 4]:
        test_closed_loop_simulation(N, num_steps=1000, num_simulations=3)
        
    # 3. Test Harder Variants
    for N in (3, 4):
        dig = lambda k: [(k // 10**i) % 10 for i in range(N)]
        
        # Test A: room0 <= cell 5
        test_harder_variant(
            N, "room0<=cell5", 
            (k for k in range(10**N) if dig(k)[0] <= 5)
        )
        
        # Test B: k % 7 != 0
        test_harder_variant(
            N, "k%7!=0", 
            (k for k in range(10**N) if k % 7 != 0)
        )
        
    print("\n=== ALL TESTS PASSED SUCCESSFULLY ===")