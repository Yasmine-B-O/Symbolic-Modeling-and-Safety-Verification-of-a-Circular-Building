import numpy as np

# Constantes du projet (multipliées par 2000 pour l'arithmétique entière)
ALPHA_2000 = 900
BETA_2000 = 90
GAMMA_2000 = 180
TE_2000 = -2000
TH_2000 = 100000
SCALE = 2000

GAMMA_U_2000 = 54 


def f_exact(t_current, t_left, t_right, c):
    """
    Calcule la température suivante pour UNE pièce en entiers.
    t_current, t_left, t_right : températures * 2000
    c : commande (0, 1, ou 2) représentant (0.0, 0.3, 0.6)
    """
    # c * 600 correspond à la vraie commande (ex: 0.3) multipliée par 2000.
    num = ALPHA_2000 * (t_left + t_right - 2 * t_current)
    num += BETA_2000 * (TE_2000 - t_current)
    num += GAMMA_U_2000 *c * (TH_2000 - t_current)
    
    # Division entière (floor) pour respecter l'échelle
    return t_current + (num // SCALE)

def f_vectorized(T, C):
    """
    Version ultra-rapide (Numpy) pour tout le bâtiment.
    T : Tableau numpy 1D des températures (en entiers * 2000), taille N
    C : Tableau numpy 1D des commandes (0, 1, 2), taille N
    """
    # np.roll permet de décaler les indices pour l'anneau
    T_left = np.roll(T, 1)   # Le voisin de gauche (T_{i-1})
    T_right = np.roll(T, -1) # Le voisin de droite (T_{i+1})
    
    # Calcul vectorisé pour TOUTES les pièces en même temps
    num = ALPHA_2000 * (T_left + T_right - 2 * T)
    num += BETA_2000 * (TE_2000 - T)
    num += GAMMA_U_2000 * C  * (TH_2000 - T)
    
    T_next = T + (num // SCALE)
    return T_next

def check_monotonicity():
    """
    Vérifie que le système est monotone.
    Pour que f soit monotone, toutes les dérivées partielles doivent être >= 0.
    """
    # Dérivée par rapport à T_left et T_right : ALPHA_2000 > 0 (OK)
    # Dérivée par rapport à T_current : 
    # d(num)/dT = -2*ALPHA - BETA - GAMMA*c*600
    # Le coefficient multiplicateur total pour T_current est :
    # 1 + (-2*900 - 90 - 180*c*600) / 2000
    for c in [0, 1, 2]:
        deriv_T = 1 + (-1800 - 90 - 54*c) / 2000
        if deriv_T < 0:
            print(f"ERREUR : Monotonie violée pour c={c} (dérivée = {deriv_T})")
            return False
    print("Le système est strictement monotone.")
    return True

def test_model():
    """Test de validation comme demandé dans le document."""
    # N=3, toutes les pièces à 17°C, u=0.3 (donc c=1)
    N = 3
    T = np.array([17 * 2000] * N, dtype=np.int64)
    C = np.array([1] * N, dtype=np.int64) # c=1 correspond à u=0.3
    
    T_next = f_vectorized(T, C)
    
    # On convertit le résultat en float pour vérifier avec 17.081
    result_celsius = T_next[0] / 2000.0
    print(f"Température initiale : 17.0°C, Commande : 0.3")
    print(f"Température calculée : {result_celsius}°C")
    
    if abs(result_celsius - 17.081) < 0.001:
        print("Test réussi ! Le modèle exact est correct.")
    else:
        print(" Test échoué ! Vérifiez vos constantes.")

if __name__ == "__main__":
    print("--- Vérification de la Monotonie ---")
    check_monotonicity()
    print("\n--- Test du modèle (N=3) ---")
    test_model()