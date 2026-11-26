import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

IGNORE_COLS = {"machine", "cores", "date", "time"}


def load_results(csv_path="results.csv"):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    keep_cols = [c for c in df.columns if c.lower() not in IGNORE_COLS]
    df = df[keep_cols].copy()

    for col in ["N", "T_abs", "T_ctrl", "T_total", "T_jit", "peak_mem_MB", "peak_rss_total_MB", "pct_controllable"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["N", "method"]).copy()
    df["N"] = df["N"].astype(int)
    df["method"] = df["method"].astype(str).str.strip()

    if "T_total" not in df.columns or df["T_total"].isna().all():
        df["T_total"] = df["T_abs"].fillna(0.0) + df["T_ctrl"].fillna(0.0)

    return df


def generate_figures(csv_path="results.csv", output_dir="figures"):
    os.makedirs(output_dir, exist_ok=True)
    df = load_results(csv_path)

    agg_dict = {}
    for col in ["T_abs", "T_ctrl", "T_total", "T_jit", "peak_mem_MB", "peak_rss_total_MB", "pct_controllable"]:
        if col in df.columns:
            agg_dict[col] = "median"

    agg = df.groupby(["method", "N"], as_index=False).agg(agg_dict).sort_values(["method", "N"])

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.5,
        "figure.figsize": (7.5, 4.8),
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

    # 1. Symbolic states (10^N) and inputs (3^N) vs N (capped at N<=12 to avoid float64 overflow)
    small_ns = agg.loc[agg["N"] <= 12, "N"]
    n_cap = min(max(8, int(small_ns.max())) if not small_ns.empty else 8, 12)
    n_vals = np.arange(3, n_cap + 1)

    fig, ax = plt.subplots()
    ax.semilogy(n_vals, 10.0 ** n_vals, "o-", lw=2.2, markersize=7, color="#1f77b4", label="States ($10^N$)")
    ax.semilogy(n_vals, 3.0 ** n_vals, "s--", lw=2.2, markersize=7, color="#ff7f0e", label="Inputs ($3^N$)")
    ax.set_title(f"Symbolic States and Inputs vs. N (up to N={n_cap})")
    ax.set_xlabel("Number of Rooms (N)")
    ax.set_ylabel("Count (Log Scale)")
    ax.set_xticks(n_vals)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_states_inputs_vs_N.png"), dpi=300)
    plt.close()

    all_ns = sorted(agg["N"].unique())
    n_to_pos = {n: i for i, n in enumerate(all_ns)}
    method_order = ["monolithic", "streaming", "certificate", "maximal_product", "maximal_explicit", "assume_guarantee"]
    present_methods = method_order + [m for m in sorted(agg["method"].unique()) if m not in method_order]

    styles = {
        "monolithic": ("o-", "#1f77b4"),
        "streaming": ("s--", "#2ca02c"),
        "certificate": ("D-.", "#009e73"),
        "maximal_product": ("^:", "#d55e00"),
        "maximal_explicit": ("v-", "#cc79a7"),
        "assume_guarantee": ("P--", "#6a3d9a"),
    }

    # 2. Total Execution Time vs N
    fig, ax = plt.subplots()
    for method in present_methods:
        sub = agg[agg["method"] == method].sort_values("N")
        if sub.empty:
            continue
        mk, col = styles.get(method, ("o-", None))
        xs = [n_to_pos[n] for n in sub["N"]]
        ys = np.clip(sub["T_total"].values, 1e-6, None)
        ax.semilogy(xs, ys, mk, color=col, lw=2, markersize=6.5, label=method)
    ax.set_title("Total Execution Time vs. N")
    ax.set_xlabel("Number of Rooms (N)")
    ax.set_ylabel("Total Time in Seconds (Log Scale)")
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns])
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_time_vs_N.png"), dpi=300)
    plt.close()

    # 3. Memory vs N (peak_rss_total_MB when available & > 0, else peak_mem_MB)
    use_rss = "peak_rss_total_MB" in agg.columns and (agg["peak_rss_total_MB"] > 0).any()
    mem_col = "peak_rss_total_MB" if use_rss else "peak_mem_MB"
    mem_label = "Peak RSS Total Memory (MB)" if use_rss else "Peak Memory (MB)"

    fig, ax = plt.subplots()
    for method in present_methods:
        sub = agg[agg["method"] == method].sort_values("N")
        if sub.empty or mem_col not in sub.columns:
            continue
        mk, col = styles.get(method, ("o-", None))
        xs = [n_to_pos[n] for n in sub["N"]]
        ax.plot(xs, sub[mem_col].values, mk, color=col, lw=2, markersize=6.5, label=method)
    ax.set_title(f"{mem_label} vs. N")
    ax.set_xlabel("Number of Rooms (N)")
    ax.set_ylabel(mem_label)
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns])
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_memory_vs_N.png"), dpi=300)
    plt.close()

    # 4. Percentage Controllable vs N
    if "pct_controllable" in agg.columns:
        sub_pct = agg.drop_duplicates(subset=["N"]).sort_values("N")
        xs_pct = np.arange(len(sub_pct))
        fig, ax = plt.subplots()
        ax.bar(xs_pct, sub_pct["pct_controllable"].values, color="#2b5c8f", width=0.55, edgecolor="black")
        ax.set_ylim(0, 115)
        ax.set_xticks(xs_pct)
        ax.set_xticklabels([str(n) for n in sub_pct["N"]])
        for x_i, val in zip(xs_pct, sub_pct["pct_controllable"].values):
            ax.text(x_i, val + 2.5, f"{val:.0f}%", ha="center", fontweight="bold")
        ax.set_title("Percentage of Controllable States vs. N")
        ax.set_xlabel("Number of Rooms (N)")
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
    labels = ["$T_1$", "$T_2$", "$T_3$", r"$\dots$", "$T_{N-1}$", "$T_N$"]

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
        r"Outside Environment: $T_e = -1^\circ\mathrm{C}$ (coupling $\beta = 0.045$)",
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
                r"$\alpha = 0.45$",
                fontsize=11,
                fontweight="bold",
                color="#c0392b",
            )

    for (x, y), lbl in zip(coords, labels):
        if lbl == r"$\dots$":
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