import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def load_results_csv(csv_path):
        # Try standard comma-separated CSV first
        df = pd.read_csv(csv_path)
        expected_cols = ["N", "method", "T_abs", "T_ctrl", "peak_mem_MB", "pct_controllable"]

        # If columns don't match, retry with semicolon separator
        if "N" not in df.columns and df.shape[1] == 1:
            df = pd.read_csv(csv_path, sep=";")

        # If still missing 'N' and row 0 looks like a data row (e.g., first value is an integer N)
        if "N" not in df.columns:
            df_no_header = pd.read_csv(csv_path, header=None)
            if df_no_header.shape[1] == 1:
                df_no_header = pd.read_csv(csv_path, sep=";", header=None)

            if df_no_header.shape[1] == len(expected_cols):
                df_no_header.columns = expected_cols
                df = df_no_header
            elif df_no_header.shape[1] == 8:
                df_no_header.columns = expected_cols + ["machine", "date"]
                df = df_no_header
            else:
                raise ValueError(
                    f"Unexpected CSV columns: {list(df.columns)} (shape {df.shape}). "
                    f"Expected {expected_cols}."
                )

        return df

def generate_figures(csv_path="results.csv", output_dir="figures"):
    os.makedirs(output_dir, exist_ok=True)
    df = load_results_csv(csv_path)

    # Ensure numeric columns are clean
    for col in ["N", "T_abs", "T_ctrl", "peak_mem_MB", "pct_controllable"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["N", "T_abs", "T_ctrl", "peak_mem_MB", "pct_controllable"]).copy()
    df["N"] = df["N"].astype(int)
    df["T_total"] = df["T_abs"] + df["T_ctrl"]

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "figure.figsize": (7, 4.5),
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

   

    # 1. Symbolic states (10^N) and inputs (3^N) vs N
    max_n = max(8, int(df["N"].max())) if not df.empty else 8
    min_n = min(3, int(df["N"].min())) if not df.empty else 3
    n_vals = np.arange(min_n, max_n + 1)

    fig, ax = plt.subplots()
    ax.semilogy(n_vals, 10.0 ** n_vals, "o-", lw=2.2, markersize=7, color="#1f77b4", label="Symbolic States ($10^N$)")
    ax.semilogy(n_vals, 3.0 ** n_vals, "s--", lw=2.2, markersize=7, color="#ff7f0e", label="Symbolic Inputs ($3^N$)")
    ax.set_title("Symbolic States and Inputs vs. N")
    ax.set_xlabel("Number of Rooms ($N$)")
    ax.set_ylabel("Count (Log Scale)")
    ax.set_xticks(n_vals)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_states_inputs_vs_N.png"), dpi=300)
    plt.close()

    styles = {
        "oracle": ("^:", "#d62728", "Oracle (Python Sets)"),
        "monolithic": ("o-", "#1f77b4", "Monolithic Synthesis"),
        "streaming": ("s--", "#2ca02c", "Streaming ($O(1)$ mem)"),
        "certificate": ("D-.", "#9467bd", "Compositional Certificate"),
    }

    # 2. Total time (T_abs + T_ctrl) vs N
    fig, ax = plt.subplots()
    for method, sub in df.groupby("method"):
        sub = sub.sort_values("N")
        style, color, label = styles.get(method, ("o-", None, method))
        ax.semilogy(sub["N"], sub["T_total"], style, color=color, lw=2, markersize=7, label=label)
    ax.set_title("Total Execution Time ($T_{abs} + T_{ctrl}$) vs. N")
    ax.set_xlabel("Number of Rooms ($N$)")
    ax.set_ylabel("Total Time in Seconds (Log Scale)")
    ax.set_xticks(sorted(df["N"].unique()))
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_time_vs_N.png"), dpi=300)
    plt.close()

    # 3. Peak memory vs N
    fig, ax = plt.subplots()
    for method, sub in df.groupby("method"):
        sub = sub.sort_values("N")
        style, color, label = styles.get(method, ("o-", None, method))
        ax.semilogy(sub["N"], sub["peak_mem_MB"], style, color=color, lw=2, markersize=7, label=label)
    ax.set_title("Peak Memory Consumption vs. N")
    ax.set_xlabel("Number of Rooms ($N$)")
    ax.set_ylabel("Peak Memory in MB (Log Scale)")
    ax.set_xticks(sorted(df["N"].unique()))
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_memory_vs_N.png"), dpi=300)
    plt.close()

    # 4. Controllable percentage vs N
    fig, ax = plt.subplots()
    sub_pct = df.drop_duplicates(subset=["N"]).sort_values("N")
    ax.bar(sub_pct["N"].astype(str), sub_pct["pct_controllable"], color="#2b5c8f", width=0.5, edgecolor="black")
    ax.set_ylim(0, 115)
    for _, row in sub_pct.iterrows():
        ax.text(
            str(int(row["N"])),
            row["pct_controllable"] + 2.5,
            f"{row['pct_controllable']:.0f}%",
            ha="center",
            fontweight="bold",
        )
    ax.set_title("Percentage of Controllable States ($|W| / |S|$) vs. N")
    ax.set_xlabel("Number of Rooms ($N$)")
    ax.set_ylabel("Controllable States (%)")
    ax.grid(axis="x", visible=False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig4_pct_controllable.png"), dpi=300)
    plt.close()

    # 5. Ring topology schematic
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.85, 1.85)
    ax.set_aspect("equal")
    ax.axis("off")

    n_ring = 6
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n_ring, endpoint=False)
    coords = [(1.10 * np.cos(a), 1.10 * np.sin(a)) for a in angles]
    labels = ["$T_1$", "$T_2$", "$T_3$", "$\\dots$", "$T_{N-1}$", "$T_N$"]

    env_rect = patches.FancyBboxPatch(
        (-1.75, -1.65),
        3.5,
        3.3,
        boxstyle="round,pad=0.05",
        facecolor="#f4f7fa",
        edgecolor="#7a8b99",
        linestyle="--",
        lw=1.5,
    )
    ax.add_patch(env_rect)
    ax.text(
        0,
        1.50,
        "Outside Environment: $T_e = -1^\\circ\\mathrm{C}$ (coupling $\\beta = 0.045$)",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#334e68",
    )

    for i in range(n_ring):
        x1, y1 = coords[i]
        x2, y2 = coords[(i + 1) % n_ring]
        dx, dy = x2 - x1, y2 - y1
        dist = np.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        ls = "--" if i in (2, 3) else "-"
        ax.annotate(
            "",
            xy=(x2 - ux * 0.25, y2 - uy * 0.25),
            xytext=(x1 + ux * 0.25, y1 + uy * 0.25),
            arrowprops=dict(arrowstyle="<->", color="#2c3e50", lw=1.8, linestyle=ls),
        )
        if i == 0:
            ax.text(
                (x1 + x2) / 2 + 0.16,
                (y1 + y2) / 2 + 0.12,
                "$\\alpha = 0.45$",
                fontsize=11,
                fontweight="bold",
                color="#c0392b",
            )

    for (x, y), lbl in zip(coords, labels):
        if lbl == "$\\dots$":
            ax.text(x, y, lbl, ha="center", va="center", fontsize=18, fontweight="bold", color="#2c3e50")
        else:
            box = patches.FancyBboxPatch(
                (x - 0.22, y - 0.17),
                0.44,
                0.34,
                boxstyle="round,pad=0.04",
                facecolor="#cce5ff",
                edgecolor="#004085",
                lw=1.8,
            )
            ax.add_patch(box)
            ax.text(x, y, lbl, ha="center", va="center", fontsize=12, fontweight="bold", color="#002752")

    center_text = (
        "Circular Building ($N \\geq 3$)\n"
        "Heater: $u_i \\in \\{0, 0.3, 0.6\\}$\n"
        "$T_h = 50^\\circ\\mathrm{C},\\ \\gamma = 0.09$\n"
        "Safe set: $[17, 22]^\\circ\\mathrm{C}$"
    )
    ax.text(
        0,
        0,
        center_text,
        ha="center",
        va="center",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#b0c4de", lw=1.2),
    )

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig5_ring_schematic.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    generate_figures("results.csv", "figures")