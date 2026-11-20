import sys
import json
import time
import numpy as np
from local_table import build_local_table, flatten
from synthesis import synthesize, bs_count

def main():
    N = int(sys.argv[1])
    method = sys.argv[2]
    
    # 1. Mesure de T_abs (Abstraction)
    t0 = time.perf_counter()
    table, safe, _ = build_local_table()
    T_abs = time.perf_counter() - t0
    
    # 2. Mesure de T_ctrl (Synthèse)
    t1 = time.perf_counter()
    if method == "monolithic":
        W, ctrl, it = synthesize(N)
    else:
        raise ValueError("Méthode inconnue")
    T_ctrl = time.perf_counter() - t1
    
    # 3. Calcul du pourcentage contrôlable
    count = bs_count(W, N)
    pct = (count / (10**N)) * 100
    
    # 4. Affichage du résultat au format JSON (pour que benchmark.py le lise)
    result = {
        "T_abs": T_abs,
        "T_ctrl": T_ctrl,
        "pct": pct,
        "iterations": it
    }
    print(json.dumps(result))

if __name__ == "__main__":
    main()