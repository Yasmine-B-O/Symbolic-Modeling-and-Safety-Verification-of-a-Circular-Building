import numpy as np
import time
from building_model import f_exact, f_vectorized, SCALE
from synthesis import synthesize, ctrl_of
from conventions import ND, NU

def test_monotonicity(N=5, num_tests=100):
    """Test formel : x <= y => f(x) <= f(y) en arithmétique entière."""
    print(f"--- Test de Monotonie (N={N}, {num_tests} tests) ---")
    for _ in range(num_tests):
        # Générer un état x aléatoire et un delta positif
        x = np.random.randint(17 * SCALE, 22 * SCALE, size=N)
        delta = np.random.randint(0, 1000, size=N)
        y = x + delta
        
        # Commande aléatoire
        C = np.random.randint(0, 3, size=N)
        
        fx = f_vectorized(x, C)
        fy = f_vectorized(y, C)
        
        if not np.all(fx <= fy):
            print("❌ ERREUR : Monotonie violée !")
            return False
    print("✅ Monotonie validée.")
    return True

def get_cell_indices(x_celsius):
    """Convertit des températures réelles [17, 22] en indices de cellules [0, 9]."""
    # x_celsius : array de float
    indices = np.floor((x_celsius - 17.0) / 0.5).astype(int)
    # Clip pour rester dans [0, 9] (si jamais on est exactement à 22)
    return np.clip(indices, 0, 9)

def encode_state(cell_indices):
    """Convertit un array de cellules en entier base 10 (ex: [3, 7, 2] -> 273)."""
    k = 0
    for i, idx in enumerate(cell_indices):
        k += int(idx) * (10**i)
    return k

def decode_command(c, N):
    """Convertit un entier base 3 en array de commandes [0, 1, 2]."""
    cmd = []
    for _ in range(N):
        cmd.append(c % 3)
        c //= 3
    return np.array(cmd)

def simulate_closed_loop(N, num_steps=1000, num_simulations=5):
    """Simulation en boucle fermée depuis des états initiaux aléatoires."""
    print(f"\n--- Simulation en boucle fermée (N={N}, {num_steps} pas) ---")
    
    # 1. Synthèse du contrôleur (avec les fonctions de Mariam)
    print("  Synthèse du contrôleur en cours...")
    W, ctrl, it = synthesize(N)
    
    # 2. Simulations
    for sim in range(num_simulations):
        # Point initial aléatoire dans [17, 22]^N
        x0_celsius = np.random.uniform(17.0, 22.0, size=N)
        x_celsius = x0_celsius.copy()
        
        for step in range(num_steps):
            # a. Trouver la cellule
            cells = get_cell_indices(x_celsius)
            k = encode_state(cells)
            
            # b. Lire la commande du contrôleur
            c = ctrl_of(ctrl, k, N)
            cmd_array = decode_command(c, N)
            
            # c. Appliquer la dynamique physique (en float pour la simulation)
            # Note : on utilise une version float de l'équation pour la simulation réaliste
            u_real = cmd_array * 0.3
            # Équation exacte en float
            t = x_celsius
            t_left = np.roll(t, 1)
            t_right = np.roll(t, -1)
            x_next = t + 0.45*(t_left + t_right - 2*t) + 0.045*(-1 - t) + 0.09*(50 - t)*u_real
            
            # Vérification de sécurité
            if np.any(x_next < 17.0) or np.any(x_next > 22.0):
                print(f" ÉCHEC à l'étape {step} : Température sortie de [17, 22] !")
                print(f"     x = {x_next}")
                return False
            
            x_celsius = x_next
            
    print(f" {num_simulations} simulations de {num_steps} pas réussies.")
    return True

if __name__ == "__main__":
    test_monotonicity(N=5)
    for N in [3, 4]:
        simulate_closed_loop(N, num_steps=1000, num_simulations=3)