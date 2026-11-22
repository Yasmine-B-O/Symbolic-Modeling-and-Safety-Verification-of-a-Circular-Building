import time
import statistics
import subprocess
import sys
import os
import csv
import platform
from datetime import datetime
import psutil # Requis : pip install psutil

# Configuration
METHODS = ["monolithic"] # Vous pourrez ajouter "streaming" plus tard
N_VALUES = [3, 4, 5, 6, 7, 8,9,10]
CSV_FILE = "results.csv"

def run_single_benchmark(N, method):
    """Lance un sous-processus pour N et method, et mesure le temps + mémoire."""
    cmd = [sys.executable, "bench_worker.py", str(N), method]
    
    # 1. Warm-up (on jette le résultat pour compiler Numba)
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    times = []
    peak_memories = []
    
    # 2. 5 répétitions
    for _ in range(5):
        t0 = time.perf_counter()
        
        # Lancement du processus
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        # 3. Polling de la mémoire toutes les 10ms
        peak_mem = 0
        p = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                mem = p.memory_info().rss / (1024 * 1024) # en MB
                if mem > peak_mem:
                    peak_mem = mem
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.01)
            
        t1 = time.perf_counter()
        
        # Vérifier si le processus a réussi
        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            print(f"Erreur pour N={N}, method={method}:\n{stderr}")
            return None, None, None
            
        times.append(t1 - t0)
        peak_memories.append(peak_mem)
    
    # 4. Médianes
    median_time = statistics.median(times)
    median_mem = statistics.median(peak_memories)
    
    return median_time, median_mem, stdout.strip()

def main():
    print("Démarrage du Benchmark...")
    machine = platform.node()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Préparation du fichier CSV
    file_exists = os.path.isfile(CSV_FILE)
    with open(CSV_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["N", "method", "T_abs", "T_ctrl", "peak_mem_MB", "pct_controllable", "machine", "date"])
            
        for N in N_VALUES:
            for method in METHODS:
                print(f"  Benchmarking N={N}, method={method}...")
                
                # Note : T_abs et pct_controllable sont retournés par bench_worker.py
                t_total, mem, result_json = run_single_benchmark(N, method)
                
                if t_total is None:
                    continue
                    
                # Le worker renvoie un JSON sous forme de string
                import json
                res = json.loads(result_json)
                
                T_abs = res["T_abs"]
                T_ctrl = res["T_ctrl"]
                pct = res["pct"]
                
                writer.writerow([N, method, f"{T_abs:.4f}", f"{T_ctrl:.4f}", f"{mem:.2f}", f"{pct:.2f}", machine, date_str])
                print(f"    -> Temps total: {t_total:.2f}s | RAM: {mem:.2f}MB | %Contrôlable: {pct:.1f}%")

if __name__ == "__main__":
    main()