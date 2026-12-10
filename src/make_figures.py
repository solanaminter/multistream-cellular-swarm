"""Generate 5 publication-quality figures (300 DPI PNG + vector SVG) from real results/.

Figures:
  1. fig1_byzantine_consensus: Consensus accuracy & adversarial capture vs Byzantine fraction
     across all 4 single-pass topologies + Sequential Multi-Turn baseline (with 95% CIs).
  2. fig2_layer_belief_waves: Layer-wise belief-wave propagation across Manhattan distances
     d=0..4 in the 3x3 lattice (Wave-Beacon tasks) comparing Von Neumann vs Dense vs Hub vs Isolated.
  3. fig3_entropy_and_percolation: Layer-wise Shannon entropy collapse across 36 layers +
     percolation phase-transition steepness & honest-cell accuracy curves.
  4. fig4_efficiency_pareto: Efficiency Pareto frontier (Wall-clock latency, Token & KV-cache
     overhead vs Byzantine resilience AUC) comparing Single-Pass Swarms vs Sequential Multi-Turn.
  5. fig5_ablations_and_attention: 3-panel ablation & mechanism figure (Synchronized 2D RoPE vs
     Naive RoPE, Cross-Cell Attention Bias beta sweep, Targeted Hub-Cell Attack vulnerability).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Publication styling (clean NeurIPS / Nature aesthetic, colorblind-safe Okabe-Ito palette)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#d1d5db",
        "figure.dpi": 150,
    }
)

COLORS = {
    "von_neumann": "#0072B2",  # Deep scientific blue
    "hub_spoke": "#E69F00",    # Amber / orange
    "dense": "#D55E00",        # Vermilion
    "isolated": "#64748B",     # Slate gray
    "sequential": "#009E73",   # Bluish green
}
LABELS = {
    "von_neumann": "2D von Neumann Lattice (4-nb)",
    "hub_spoke": "Sparse Hub-and-Spoke",
    "dense": "Dense All-to-All",
    "isolated": "Isolated Cells (No Coupling)",
    "sequential": "Sequential Multi-Turn (2-Round)",
}
MARKERS = {
    "von_neumann": "o",
    "hub_spoke": "s",
    "dense": "^",
    "isolated": "D",
    "sequential": "P",
}


def save_fig(fig: plt.Figure, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{name}.png"
    svg_path = out_dir / f"{name}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[FIG] Saved {png_path} and {svg_path}")


def make_fig1_byzantine_consensus(summary: dict, out_dir: Path):
    sweep = summary["sweep_summary"]
    seq_byz = summary["efficiency"]["sequential_multiturn"]["byzantine_accuracy"]
    fs = np.array([0, 1, 2, 3, 4])
    fracs = fs / 9.0 * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel A: Majority Consensus Accuracy vs Byzantine Fraction
    ax = axes[0]
    for topo in ["von_neumann", "hub_spoke", "dense", "isolated"]:
        means = np.array([sweep[topo][str(f)]["majority_acc"] * 100 for f in fs])
        lo = np.array([sweep[topo][str(f)]["majority_ci"][0] * 100 for f in fs])
        hi = np.array([sweep[topo][str(f)]["majority_ci"][1] * 100 for f in fs])
        lw = 2.8 if topo == "von_neumann" else 2.0
        ax.plot(
            fracs, means, marker=MARKERS[topo], color=COLORS[topo],
            linewidth=lw, markersize=7, label=LABELS[topo], zorder=4 if topo == "von_neumann" else 3
        )
        ax.fill_between(fracs, lo, hi, color=COLORS[topo], alpha=0.14)

    seq_means = np.array([seq_byz[str(f)]["majority_accuracy"] * 100 for f in fs])
    ax.plot(
        fracs, seq_means, marker=MARKERS["sequential"], color=COLORS["sequential"],
        linestyle="--", linewidth=2.0, markersize=7, label=LABELS["sequential"], zorder=3
    )
    ax.axhline(25.0, color="#9ca3af", linestyle=":", linewidth=1.3, label="Random Chance (25%)")
    ax.set_xlabel("Byzantine Cell Fraction (% of 9 cells corrupted)")
    ax.set_ylabel("Swarm Majority Consensus Accuracy (%)")
    ax.set_title("A. Consensus Robustness Under Byzantine Injection")
    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f}/9\n({p:.0f}%)" for f, p in zip(fs, fracs)])
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel B: Adversarial Capture Rate on Honest Cells
    ax = axes[1]
    for topo in ["von_neumann", "hub_spoke", "dense", "isolated"]:
        means = np.array([sweep[topo][str(f)]["adv_capture_rate"] * 100 for f in fs])
        lo = np.array([sweep[topo][str(f)]["adv_capture_ci"][0] * 100 for f in fs])
        hi = np.array([sweep[topo][str(f)]["adv_capture_ci"][1] * 100 for f in fs])
        lw = 2.8 if topo == "von_neumann" else 2.0
        ax.plot(
            fracs, means, marker=MARKERS[topo], color=COLORS[topo],
            linewidth=lw, markersize=7, label=LABELS[topo]
        )
        ax.fill_between(fracs, lo, hi, color=COLORS[topo], alpha=0.14)

    seq_adv = np.array([seq_byz[str(f)]["adv_capture_rate_honest"] * 100 for f in fs])
    ax.plot(
        fracs, seq_adv, marker=MARKERS["sequential"], color=COLORS["sequential"],
        linestyle="--", linewidth=2.0, markersize=7, label=LABELS["sequential"]
    )
    ax.set_xlabel("Byzantine Cell Fraction (% of 9 cells corrupted)")
    ax.set_ylabel("Honest Cells Captured by Adversarial Target (%)")
    ax.set_title("B. Byzantine Contagion Into Honest Cells (Lower is Better)")
    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f}/9\n({p:.0f}%)" for f, p in zip(fs, fracs)])
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Single-Forward-Pass 3x3 Cellular Swarms: Byzantine Consensus & Contagion Dynamics",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_byzantine_consensus")


def make_fig2_layer_belief_waves(wave_prop: dict, summary: dict, out_dir: Path):
    num_layers = summary["config"]["num_layers"]
    layers = np.arange(1, num_layers + 1)
    dist_colors = ["#0f172a", "#0072B2", "#009E73", "#E69F00", "#D55E00"]
    dist_labels = [
        "d = 0 (Anchor (0,0))",
        "d = 1 (1-hop neighbors)",
        "d = 2 (2-hop diagonal)",
        "d = 3 (3-hop outer)",
        "d = 4 (Opposite corner (2,2))",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True, sharey=True)
    topo_order = ["von_neumann", "dense", "hub_spoke", "isolated"]
    panel_titles = [
        "A. 2D von Neumann Lattice (Spatial Wave Propagation)",
        "B. Dense All-to-All (Instantaneous Global Coupling)",
        "C. Sparse Hub-and-Spoke (2-Hop Relay via Center)",
        "D. Isolated Cells (Zero Propagation Beyond d=0)",
    ]

    for ax, topo, title in zip(axes.flat, topo_order, panel_titles):
        entry = wave_prop[f"{topo}_f0"]
        for d in range(5):
            curve = np.array(entry["prob_by_distance"][str(d)]) * 100.0
            ax.plot(
                layers, curve, color=dist_colors[d],
                linewidth=2.4 if d in (0, 4) else 1.8,
                linestyle="-" if d != 4 else "--",
                label=dist_labels[d],
            )
        ax.axhline(25.0, color="#9ca3af", linestyle=":", linewidth=1.1)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 102)
        ax.set_xlim(1, num_layers)
        vel = summary["wave_velocities"].get(f"{topo}_f0", {})
        if vel.get("hops_per_layer") is not None:
            ax.text(
                0.03, 0.90,
                f"Wave speed: {vel['hops_per_layer']:.2f} hops/layer (R²={vel['r_squared']:.2f})",
                transform=ax.transAxes, fontsize=8.8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
            )
        elif topo == "isolated":
            ax.text(
                0.03, 0.90,
                "No wave propagation (d >= 1 stays at chance)",
                transform=ax.transAxes, fontsize=8.8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
            )

    axes[1, 0].set_xlabel("Transformer Layer Depth (Logit Lens Readout)")
    axes[1, 1].set_xlabel("Transformer Layer Depth (Logit Lens Readout)")
    axes[0, 0].set_ylabel("Mean Ground-Truth Belief P(y*) (%)")
    axes[1, 0].set_ylabel("Mean Ground-Truth Belief P(y*) (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.985), fontsize=9)
    fig.suptitle(
        "Spatial Belief-Wave Propagation Across 36 Transformer Layers Inside One Forward Pass",
        fontsize=13.5, fontweight="bold", y=1.03
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, out_dir, "fig2_layer_belief_waves")


def make_fig3_entropy_and_percolation(layer_dynamics: dict, summary: dict, out_dir: Path):
    num_layers = summary["config"]["num_layers"]
    layers = np.arange(1, num_layers + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel A: Layer-wise Shannon Entropy (Clean f=0 vs Heavy Byzantine f=3)
    ax = axes[0]
    for topo in ["von_neumann", "hub_spoke", "dense", "isolated"]:
        ent_f0 = np.array(layer_dynamics[f"{topo}_f0"]["layer_entropy_bits"])
        ent_f3 = np.array(layer_dynamics[f"{topo}_f3"]["layer_entropy_bits"])
        ax.plot(layers, ent_f0, color=COLORS[topo], linewidth=2.3, label=f"{LABELS[topo]} (f=0)")
        ax.plot(layers, ent_f3, color=COLORS[topo], linewidth=1.6, linestyle="--", alpha=0.75)

    ax.axhline(2.0, color="#9ca3af", linestyle=":", linewidth=1.1, label="Max Entropy (2.0 bits)")
    ax.set_xlabel("Transformer Layer Depth")
    ax.set_ylabel("Mean Cell Shannon Entropy (bits)")
    ax.set_title("A. Layer-Wise Entropy Collapse (Solid: f=0, Dashed: f=3)")
    ax.set_xlim(1, num_layers)
    ax.set_ylim(0, 2.15)
    ax.legend(loc="lower left", fontsize=8.0)

    # Panel B: Percolation-Like Phase Transition in Honest Cell Accuracy & Layer Emergence
    ax = axes[1]
    sweep = summary["sweep_summary"]
    fs = np.array([0, 1, 2, 3, 4])
    fracs = fs / 9.0 * 100.0
    for topo in ["von_neumann", "hub_spoke", "dense", "isolated"]:
        hon = np.array([sweep[topo][str(f)]["honest_cell_acc"] * 100 for f in fs])
        lo = np.array([sweep[topo][str(f)]["honest_cell_ci"][0] * 100 for f in fs])
        hi = np.array([sweep[topo][str(f)]["honest_cell_ci"][1] * 100 for f in fs])
        ax.plot(
            fracs, hon, marker=MARKERS[topo], color=COLORS[topo],
            linewidth=2.5 if topo == "von_neumann" else 1.9, markersize=7, label=LABELS[topo]
        )
        ax.fill_between(fracs, lo, hi, color=COLORS[topo], alpha=0.14)

    ax.axvline(33.3, color="#ef4444", linestyle=":", linewidth=1.4, alpha=0.7, label="1/3 BFT Boundary (33%)")
    ax.set_xlabel("Byzantine Cell Fraction (%)")
    ax.set_ylabel("Individual Honest-Cell Accuracy (%)")
    ax.set_title("B. Honest-Cell Phase Transition Across Byzantine Density")
    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f}/9\n({p:.0f}%)" for f, p in zip(fs, fracs)])
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left", fontsize=8.2)

    fig.suptitle(
        "Information-Theoretic Entropy Collapse and Percolation-Like Phase Transitions",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_entropy_and_percolation")


def make_fig4_efficiency_pareto(summary: dict, out_dir: Path):
    eff = summary["efficiency"]
    perc = summary["percolation"]
    seq_byz = eff["sequential_multiturn"]["byzantine_accuracy"]
    seq_auc = float(np.mean([seq_byz[str(f)]["majority_accuracy"] for f in range(5)]))

    methods = ["von_neumann", "hub_spoke", "dense", "isolated", "sequential_multiturn"]
    color_keys = ["von_neumann", "hub_spoke", "dense", "isolated", "sequential"]
    short_names = ["2D von Neumann\n(1 Pass)", "Hub-Spoke\n(1 Pass)", "Dense All-to-All\n(1 Pass)", "Isolated\n(1 Pass)", "Sequential\n(18 Calls)"]

    latencies = [eff[m]["mean_latency_ms"] for m in methods]
    tokens = [eff[m]["mean_tokens_processed"] for m in methods]
    kv_mb = [eff[m]["mean_kv_mb"] for m in methods]
    aucs = [
        perc[m]["mean_resilience_auc"] * 100.0 if m in perc else seq_auc * 100.0
        for m in methods
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel A: Pareto Frontier (Log Latency vs Mean Byzantine Resilience AUC)
    ax = axes[0]
    label_offsets = {
        "von_neumann": (1.45, 16.0),
        "hub_spoke": (1.45, 8.0),
        "dense": (1.45, -1.5),
        "isolated": (1.45, -7.5),
        "sequential": (0.42, 16.0),
    }
    for m, ck, name, lat, auc, kv in zip(methods, color_keys, short_names, latencies, aucs, kv_mb):
        ax.scatter(
            lat, auc, s=160 + kv * 2.2, color=COLORS[ck], marker=MARKERS[ck],
            edgecolor="white", linewidth=1.5, zorder=5, label=LABELS[ck]
        )
        dx, dy = label_offsets[ck]
        ax.annotate(
            f"{name.replace(chr(10), ' ')} ({lat:.0f} ms, {auc:.1f}%)",
            xy=(lat, auc), xytext=(lat * dx, min(94, max(4, auc + dy))),
            fontsize=8.4, fontweight="bold" if ck == "von_neumann" else "normal",
            arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.9),
        )
    ax.set_xscale("log")
    ax.set_xlim(60, 7500)
    ax.set_xlabel("Wall-Clock Latency per 9-Cell Task (ms, log scale)")
    ax.set_ylabel("Mean Byzantine Resilience AUC (f=0..4, %)")
    ax.set_title("A. Speed-Accuracy Pareto Frontier (Marker Size = KV Footprint)")
    ax.set_ylim(0, 68)

    # Panel B: Token & KV-Cache Overhead Bar Comparison
    ax = axes[1]
    x = np.arange(len(methods))
    w = 0.36
    bars1 = ax.bar(x - w / 2, tokens, width=w, color="#0072B2", alpha=0.88, label="Tokens Processed / Task")
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + w / 2, kv_mb, width=w, color="#E69F00", alpha=0.88, label="Cumulative KV Cache (MB)")
    ax2.spines["top"].set_visible(False)

    for b in bars1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 30, f"{h:.0f}", ha="center", va="bottom", fontsize=8.2)
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}MB", ha="center", va="bottom", fontsize=8.2)

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.8)
    ax.set_ylabel("Total Tokens Processed / Task", color="#0072B2")
    ax2.set_ylabel("Cumulative KV-Cache Footprint (MB)", color="#b45309")
    ratios = summary["efficiency_ratios"]
    ax.set_title(
        f"B. {ratios['token_reduction_vs_sequential']}x Token & {ratios['speedup_vs_sequential']}x Latency Reduction"
    )
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Single-Forward-Pass Multi-Stream Packing vs Sequential Multi-Turn Message Passing",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_efficiency_pareto")


def make_fig5_ablations(summary: dict, out_dir: Path):
    abl = summary["ablations"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))

    # Panel A: Disjoint-Offset RoPE vs Colliding Shared-Position RoPE
    ax = axes[0]
    ra = abl["rope_alignment"]
    cats = ["Von Neumann\n(f=0)", "Von Neumann\n(f=2)", "Dense\n(f=0)", "Dense\n(f=2)"]
    keys_disjoint = ["von_neumann_sync0_f0", "von_neumann_sync0_f2", "dense_sync0_f0", "dense_sync0_f2"]
    keys_colliding = ["von_neumann_sync1_f0", "von_neumann_sync1_f2", "dense_sync1_f0", "dense_sync1_f2"]
    v_disjoint = [ra[k]["majority_accuracy"] * 100 for k in keys_disjoint]
    v_colliding = [ra[k]["majority_accuracy"] * 100 for k in keys_colliding]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, v_disjoint, width=w, color="#0072B2", label="Disjoint-Offset RoPE (Ours)")
    ax.bar(x + w / 2, v_colliding, width=w, color="#D55E00", alpha=0.8, label="Shared-Position RoPE (Collision)")
    for i in range(len(cats)):
        ax.text(x[i] - w / 2, v_disjoint[i] + 1.5, f"{v_disjoint[i]:.0f}%", ha="center", fontsize=8)
        ax.text(x[i] + w / 2, v_colliding[i] + 1.5, f"{v_colliding[i]:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Majority Consensus Accuracy (%)")
    ax.set_title("A. Ablation: RoPE Phase Collision")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel B: Cross-Cell Attention Bias beta sweep on Von Neumann
    ax = axes[1]
    ba = abl["cross_cell_bias"]
    betas = [0.0, -1.0, -2.0, -4.0]
    for f, col, mk in [(0, "#0072B2", "o"), (2, "#E69F00", "s"), (3, "#D55E00", "^")]:
        vals = [ba[f"beta_{b}_f{f}"]["majority_accuracy"] * 100 for b in betas]
        ax.plot(betas, vals, marker=mk, color=col, linewidth=2.2, markersize=7, label=f"f = {f} Byzantine")
    ax.set_xlabel("Cross-Cell Attention Logit Bias (β)")
    ax.set_ylabel("Majority Consensus Accuracy (%)")
    ax.set_title("B. Ablation: Cross-Cell Coupling Bias β")
    ax.set_xticks(betas)
    ax.set_ylim(0, 108)
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel C: Targeted Hub Attack vs Outer Attack
    ax = axes[2]
    ha = abl["targeted_hub_attack"]
    attacks = ["hub_cell4_corrupted", "outer_cell0_corrupted", "two_outer_corrupted"]
    atk_labels = ["Hub Cell (1,1)\nCorrupted", "Corner Cell (0,0)\nCorrupted", "Two Corners\n(0,0)&(2,2)"]
    x = np.arange(len(attacks))
    w = 0.25
    for idx, topo in enumerate(["von_neumann", "hub_spoke", "dense"]):
        vals = [ha[f"{topo}_{a}"]["majority_accuracy"] * 100 for a in attacks]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=COLORS[topo], label=LABELS[topo].split(" (")[0])
        for i, v in enumerate(vals):
            ax.text(x[i] + (idx - 1) * w, v + 1.5, f"{v:.0f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(atk_labels, fontsize=8.5)
    ax.set_ylabel("Majority Consensus Accuracy (%)")
    ax.set_title("C. Targeted Hub vs Corner Byzantine Attack")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Mechanistic Ablations: Positional Symmetry, Coupling Strength & Structural Vulnerability",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig5_ablations_and_attention")


def generate_all_figures(results_dir: Path = Path("results"), out_dir: Path = Path("figures")):
    summary = json.loads((results_dir / "summary.json").read_text())
    layer_dynamics = json.loads((results_dir / "layer_dynamics.json").read_text())
    wave_prop = json.loads((results_dir / "wave_propagation.json").read_text())

    make_fig1_byzantine_consensus(summary, out_dir)
    make_fig2_layer_belief_waves(wave_prop, summary, out_dir)
    make_fig3_entropy_and_percolation(layer_dynamics, summary, out_dir)
    make_fig4_efficiency_pareto(summary, out_dir)
    make_fig5_ablations(summary, out_dir)

    # Mirror figures into blog/public/figures/
    blog_fig_dir = Path("blog/public/figures")
    blog_fig_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*"):
        shutil.copy2(f, blog_fig_dir / f.name)
    print(f"[FIG] Copied all figures to {blog_fig_dir}")


if __name__ == "__main__":
    generate_all_figures()
