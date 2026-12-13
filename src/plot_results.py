"""
Generate publication-quality plots from MAPFUA benchmark results (results/experiments.csv).
Saves PNG figures into results/figures/ for inclusion in the CS-860 report and slides.
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

POLICY_LABELS = {
    "cbs_ro": "CBS-RO (Ours / MAPFUA)",
    "classic_return": "Classic CBS (goal=start)",
    "static": "Static Baseline",
}
POLICY_COLORS = {
    "cbs_ro": "#2ca02c",
    "classic_return": "#1f77b4",
    "static": "#d62728",
}
POLICY_MARKERS = {
    "cbs_ro": "o",
    "classic_return": "s",
    "static": "^",
}


def plot_density_sweep(df, out_dir):
    sub = df[df["experiment"] == "density_sweep"]
    if sub.empty:
        return

    map_types = sorted(sub["map_type"].unique())
    fig, axes = plt.subplots(1, len(map_types), figsize=(5.5 * len(map_types), 4.2), sharey=True)
    if len(map_types) == 1:
        axes = [axes]

    for ax, mtype in zip(axes, map_types):
        m_df = sub[sub["map_type"] == mtype]
        for policy in ("cbs_ro", "classic_return", "static"):
            p_df = m_df[m_df["policy"] == policy]
            if p_df.empty:
                continue
            grp = p_df.groupby("alr")["solved"].mean() * 100.0
            ax.plot(
                grp.index,
                grp.values,
                marker=POLICY_MARKERS[policy],
                color=POLICY_COLORS[policy],
                linewidth=2,
                label=POLICY_LABELS[policy],
            )
        ax.set_title(f"Coverage vs Density ({mtype})")
        ax.set_xlabel("Agent-to-Location Ratio (ALR)")
        ax.set_ylim(-5, 105)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Coverage (% Solved within Limit)")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "coverage_vs_alr.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_unassigned_sweep(df, out_dir):
    sub = df[df["experiment"] == "unassigned_sweep"]
    if sub.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    for policy in ("cbs_ro", "classic_return", "static"):
        p_df = sub[sub["policy"] == policy]
        if p_df.empty:
            continue
        cov = p_df.groupby("n_unassigned")["solved"].mean() * 100.0
        ax1.plot(
            cov.index,
            cov.values,
            marker=POLICY_MARKERS[policy],
            color=POLICY_COLORS[policy],
            linewidth=2,
            label=POLICY_LABELS[policy],
        )

        solved_df = p_df[p_df["solved"] == 1]
        if not solved_df.empty:
            sst = solved_df.groupby("n_unassigned")["sst"].agg(["mean", "std"]).fillna(0)
            ax2.errorbar(
                sst.index,
                sst["mean"],
                yerr=sst["std"],
                marker=POLICY_MARKERS[policy],
                color=POLICY_COLORS[policy],
                linewidth=2,
                capsize=4,
                label=POLICY_LABELS[policy],
            )

    ax1.set_title("Coverage vs. # Unassigned Agents")
    ax1.set_xlabel("Number of Unassigned Agents")
    ax1.set_ylabel("Coverage (%)")
    ax1.set_ylim(-5, 105)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8)

    ax2.set_title("Average SST (Solved Instances)")
    ax2.set_xlabel("Number of Unassigned Agents")
    ax2.set_ylabel("Sum of Service Time (SST)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "unassigned_sweep.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_cost_and_ablation(df, out_dir):
    # 1. SST & Fuel comparison across policies on solved density_sweep instances
    sub = df[(df["experiment"] == "density_sweep") & (df["solved"] == 1)]
    if not sub.empty:
        summary = sub.groupby("policy")[["sst", "fuel", "nua"]].mean().reindex(
            ["cbs_ro", "classic_return", "static"]
        )
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        summary[["sst", "fuel", "nua"]].plot(kind="bar", ax=ax, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
        ax.set_xticklabels([POLICY_LABELS.get(p, p) for p in summary.index], rotation=12, ha="right")
        ax.set_title("Average Cost Metrics Across Solved Density-Sweep Runs")
        ax.set_ylabel("Mean Value")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        out_path = os.path.join(out_dir, "policy_cost_comparison.png")
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"Saved {out_path}")

    # 2. Objective ablation plot
    abl = df[df["experiment"] == "objective_ablation"]
    if not abl.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.0))
        cov = abl.groupby("objective")["solved"].mean() * 100.0
        cov = cov.reindex(["sst_fuel", "sst_only", "fuel_sst"])
        cov.plot(kind="bar", ax=ax1, color=["#2ca02c", "#1f77b4", "#9467bd"])
        ax1.set_title("Ablation: Coverage by Cost Objective")
        ax1.set_ylabel("Coverage (%)")
        ax1.set_ylim(0, 110)
        ax1.set_xticklabels(cov.index, rotation=0)
        ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

        solved_abl = abl[abl["solved"] == 1].groupby("objective")[["sst", "fuel", "runtime_sec"]].mean()
        if not solved_abl.empty:
            solved_abl[["sst", "fuel"]].plot(kind="bar", ax=ax2, color=["#1f77b4", "#ff7f0e"])
            ax2.set_title("Ablation: SST vs. Fuel (Solved Runs)")
            ax2.set_ylabel("Mean Cost")
            ax2.set_xticklabels(solved_abl.index, rotation=0)
            ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
        else:
            ax2.text(0.5, 0.5, "No solved runs", ha="center", va="center")

        fig.tight_layout()
        out_path = os.path.join(out_dir, "ablation_comparison.png")
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot MAPFUA experiment results.")
    parser.add_argument("--csv", default="results/experiments.csv")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    plot_density_sweep(df, args.out_dir)
    plot_unassigned_sweep(df, args.out_dir)
    plot_cost_and_ablation(df, args.out_dir)


if __name__ == "__main__":
    main()
