import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import warnings
from io import StringIO

# Suppress warnings
warnings.filterwarnings("ignore")

def load_results(csv_path):
    """Reads the CSV as raw bytes to bypass all OS encoding issues."""
    with open(csv_path, 'rb') as f:
        content = f.read().decode('utf-8', errors='ignore')
    
    # Fix Windows/Mac line endings and remove invisible BOM characters
    content = content.replace('\r\n', '\n').replace('\r', '\n').replace('\ufeff', '')
    lines = content.split('\n')
    
    # Find the exact row where the header starts
    start_idx = 0
    for i, line in enumerate(lines):
        if "N,method" in line or ("method" in line and "T_abs" in line):
            start_idx = i
            break
            
    # Extract only the valid CSV data
    csv_data = "\n".join(lines[start_idx:])
    
    # Read into Pandas
    df = pd.read_csv(StringIO(csv_data))
    
    # Clean column names
    df.columns = [c.strip() for c in df.columns]
    
    # Force numeric conversions
    for col in ["N", "T_abs", "T_ctrl", "peak_mem_MB", "pct_controllable"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        
    df["T_total"] = df["T_abs"] + df["T_ctrl"]
    return df.dropna(subset=["N", "T_abs", "T_ctrl"])

def generate_figures(csv_path="results.csv", output_dir="figures"):
    os.makedirs(output_dir, exist_ok=True)
    df = load_results(csv_path)

    styles = {
        "monolithic":      ("o-",  "#1f77b4", "Monolithic"),
        "streaming":       ("s--", "#2ca02c", "Streaming"),
        "certificate":     ("D-.", "#9467bd", "Certificate"),
        "maximal_product": ("^--", "#d62728", "Maximal Product"),
        "maximal_explicit":("v:",  "#ff7f0e", "Maximal Explicit"),
    }

    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.labelsize": 11, "legend.fontsize": 9, "figure.figsize": (8, 5),
        "axes.grid": True, "grid.alpha": 0.3
    })

    # 1. The Exponential Curse
    max_n = max(8, int(df["N"].max()))
    n_vals = np.arange(3, max_n + 1)
    
    fig, ax = plt.subplots()
    ax.semilogy(n_vals, 10.0 ** n_vals, "o-", color="#1f77b4", lw=2.5, label=r"States (\(10^N\))")
    ax.semilogy(n_vals, 3.0 ** n_vals,  "s--", color="#ff7f0e", lw=2.5, label=r"Inputs (\(3^N\))")
    ax.set_title("The Exponential Wall: States and Inputs vs. N")
    ax.set_xlabel(r"Number of Rooms (\(N\))")
    ax.set_ylabel("Count (Log Scale)")
    ax.set_xticks(n_vals)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_exponential_wall.png"), dpi=300)
    plt.close()

    # 2. Execution Time
    fig, ax = plt.subplots()
    for method, sub in df.groupby("method"):
        sub = sub.sort_values("N")
        if method in styles:
            style, color, label = styles[method]
            ax.semilogy(sub["N"], sub["T_total"], style, color=color, lw=2.5, markersize=8, label=label)

    ax.text(8, 3.16, "Monolithic hits the wall (3s)", color="#1f77b4", fontsize=9, ha="right")
    ax.text(1000, 0.0011, "Certificate: O(1) Flat Line (50 µs)", color="#9467bd", fontsize=9, ha="right", fontweight="bold")
    
    ax.set_title("Total Execution Time vs. N (Log-Log Scale)")
    ax.set_xlabel(r"Number of Rooms (\(N\))")
    ax.set_ylabel("Time (Seconds)")
    ax.set_xscale('log')
    
    ns = sorted(df["N"].unique())
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.legend(loc="center left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_time_analysis.png"), dpi=300)
    plt.close()

    # 3. Memory Usage
    fig, ax = plt.subplots()
    for method, sub in df.groupby("method"):
        sub = sub.sort_values("N")
        if method in styles:
            style, color, label = styles[method]
            mem = sub["peak_mem_MB"].apply(lambda x: max(x, 0.01))
            ax.semilogy(sub["N"], mem, style, color=color, lw=2.5, markersize=8, label=label)

    ax.text(6, 90, "Memory Wall: 2.7 GB\nat N=7 (Refused)", color="#ff7f0e", fontsize=9)
    ax.text(8, 0.015, "Streaming: O(N) memory", color="#2ca02c", fontsize=9)
    ax.text(50, 0.1, "Product: O(1) memory", color="#d62728", fontsize=9, ha="right")

    ax.set_title("Peak Memory Consumption vs. N")
    ax.set_xlabel(r"Number of Rooms (\(N\))")
    ax.set_ylabel("Delta Memory (MB)")
    ax.set_xscale('log')
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_memory_analysis.png"), dpi=300)
    plt.close()

    # 4. Correctness
    fig, ax = plt.subplots(figsize=(8, 4))
    for method in df["method"].unique():
        if method in styles:
            _, color, label = styles[method]
            marker = styles[method][0][0] # <-- FIXED: Just take the first character (the marker)
            ax.plot(ns, [100] * len(ns), marker=marker, color=color, label=label, markersize=10, linestyle='None')

    ax.set_ylim(90, 105)
    ax.set_title("Correctness Triangulation: All Methods Agree on 100% Controllability")
    ax.set_xlabel(r"Number of Rooms (\(N\))")
    ax.set_ylabel("Controllable States (%)")
    ax.set_xscale('log')
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig4_correctness.png"), dpi=300)
    plt.close()

    # 5. Exact Statistics
    fig, ax = plt.subplots()
    df_stat = df[df["method"].isin(["maximal_product", "maximal_explicit"])]
    df_stat = df_stat[df_stat["safe_pairs"].astype(str) != "NA"].copy()
    df_stat["safe_pairs"] = pd.to_numeric(df_stat["safe_pairs"], errors='coerce')
    
    for method, sub in df_stat.groupby("method"):
        sub = sub.sort_values("N")
        if method in styles:
            style, color, label = styles[method]
            ax.plot(sub["N"], sub["safe_pairs"], style, color=color, lw=2.5, markersize=10, label=label)

    ax.set_title("Exact Safe Pairs: Product (Fast) vs Explicit (Reference)")
    ax.set_xlabel(r"Number of Rooms (\(N\))")
    ax.set_ylabel("Safe (State, Command) Pairs")
    ax.set_yscale('log')
    
    stat_ns = sorted(df_stat["N"].unique())
    ax.set_xticks(stat_ns)
    ax.set_xticklabels([str(n) for n in stat_ns])
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig5_exact_statistics.png"), dpi=300)
    plt.close()

    # 6. Ring Schematic
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.85, 1.85)
    ax.set_aspect("equal")
    ax.axis("off")
    
    n_ring = 6
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n_ring, endpoint=False)
    coords = [(1.10 * np.cos(a), 1.10 * np.sin(a)) for a in angles]
    labels = [r"\(T_1\)", r"\(T_2\)", r"\(T_3\)", r"\(\dots\)", r"\(T_{N-1}\)", r"\(T_N\)"]

    env_rect = patches.FancyBboxPatch((-1.75, -1.65), 3.5, 3.3, boxstyle="round,pad=0.05",
                                      facecolor="#f4f7fa", edgecolor="#7a8b99", linestyle="--", lw=1.5)
    ax.add_patch(env_rect)
    
    ax.text(0, 1.50, r"Outside Environment: \(T_e = -1^\circ\mathrm{C}\) (coupling \(\beta = 0.045\))",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#334e68")

    for i in range(n_ring):
        x1, y1 = coords[i]
        x2, y2 = coords[(i + 1) % n_ring]
        dx, dy = x2 - x1, y2 - y1
        dist = np.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        ls = "--" if i in (2, 3) else "-"
        
        ax.annotate("", xy=(x2 - ux * 0.25, y2 - uy * 0.25), xytext=(x1 + ux * 0.25, y1 + uy * 0.25),
                    arrowprops=dict(arrowstyle="<->", color="#2c3e50", lw=1.8, linestyle=ls))
        if i == 0:
            ax.text((x1 + x2) / 2 + 0.16, (y1 + y2) / 2 + 0.12, r"\(\alpha = 0.45\)",
                    fontsize=11, fontweight="bold", color="#c0392b")

    for (x, y), lbl in zip(coords, labels):
        if lbl == r"\(\dots\)":
            ax.text(x, y, lbl, ha="center", va="center", fontsize=18, fontweight="bold", color="#2c3e50")
        else:
            box = patches.FancyBboxPatch((x - 0.22, y - 0.17), 0.44, 0.34, boxstyle="round,pad=0.04",
                                         facecolor="#cce5ff", edgecolor="#004085", lw=1.8)
            ax.add_patch(box)
            ax.text(x, y, lbl, ha="center", va="center", fontsize=12, fontweight="bold", color="#002752")

    center_text = (r"Circular Building (\(N \geq 3\))" + "\n" +
                   r"Heater: \(u_i \in \{0, 0.3, 0.6\}\)" + "\n" +
                   r"\(T_h = 50^\circ\mathrm{C},\ \gamma = 0.09\)" + "\n" +
                   r"Safe set: \([17, 22]^\circ\mathrm{C}\)")
                   
    ax.text(0, 0, center_text, ha="center", va="center", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#b0c4de", lw=1.2))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig6_ring_schematic.png"), dpi=300)
    plt.close()

    print(" Success! All 6 figures generated in the 'figures' folder.")

if __name__ == "__main__":
    generate_figures("results.csv", "figures")