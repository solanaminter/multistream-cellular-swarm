"""Statistical analysis, bootstrap confidence intervals, hypothesis tests, and summary generation.

Reads raw experiment outputs from `results/` and produces:
  - `results/summary.json`: aggregated means, stds, 95% bootstrap CIs, paired McNemar/t-tests,
    belief-wave velocity (hops/layer), percolation slope/threshold, efficiency ratios.
  - `blog/src/data/experimentData.json`: compact frontend-ready dataset combining summary
    statistics and real 36-layer 3D attention-wave traces for the Three.js visualization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

TOPOLOGIES = ["isolated", "von_neumann", "hub_spoke", "dense"]


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via percentile bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(values))
    if n == 1 or np.all(values == values[0]):
        return mean, mean, mean
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * (alpha / 2)))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return mean, lo, hi


def mcnemar_exact_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided exact binomial test on discordant pairs (McNemar's test)."""
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n_disc = n01 + n10
    if n_disc == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n_disc, 0.5).pvalue)


def compute_wave_velocity(wave_entry: Dict) -> Dict:
    """Estimate spatial belief-wave velocity (hops/layer) from crossing layers by distance."""
    cross = wave_entry["crossing_layer_acc_050"]
    xs, ys = [], []
    for d in range(5):
        val = cross.get(str(d))
        if val is not None:
            xs.append(float(d))
            ys.append(float(val))
    if len(xs) >= 2 and (max(ys) - min(ys)) > 0:
        slope, intercept, r_val, p_val, _ = stats.linregress(xs, ys)
        velocity = (1.0 / slope) if slope > 1e-6 else None
        return {
            "layers_per_hop": round(float(slope), 3),
            "hops_per_layer": round(float(velocity), 4) if velocity is not None else None,
            "r_squared": round(float(r_val**2), 4),
            "p_value": round(float(p_val), 5),
            "reached_distances": [int(x) for x in xs],
            "crossing_layers": [int(y) for y in ys],
        }
    return {
        "layers_per_hop": None,
        "hops_per_layer": None,
        "r_squared": None,
        "p_value": None,
        "reached_distances": [int(x) for x in xs],
        "crossing_layers": [int(y) for y in ys],
    }


def analyze_results(results_dir: Path = Path("results")) -> Dict:
    df = pd.read_csv(results_dir / "byzantine_sweep.csv")
    config = json.loads((results_dir / "config.json").read_text())
    layer_dynamics = json.loads((results_dir / "layer_dynamics.json").read_text())
    wave_prop = json.loads((results_dir / "wave_propagation.json").read_text())
    efficiency = json.loads((results_dir / "efficiency_benchmark.json").read_text())
    ablations = json.loads((results_dir / "ablations.json").read_text())

    # 1. Aggregate Byzantine sweep with 95% bootstrap CIs and seed-level std
    sweep_summary: Dict[str, Dict[str, Dict]] = {t: {} for t in TOPOLOGIES}
    for topo in TOPOLOGIES:
        for f in sorted(df["num_byzantine"].unique()):
            sub = df[(df["topology"] == topo) & (df["num_byzantine"] == f)]
            maj_m, maj_lo, maj_hi = bootstrap_ci(sub["majority_correct"].to_numpy(dtype=float))
            hmaj_m, hmaj_lo, hmaj_hi = bootstrap_ci(
                sub["honest_majority_correct"].to_numpy(dtype=float)
            )
            soft_m, soft_lo, soft_hi = bootstrap_ci(
                sub["soft_consensus_correct"].to_numpy(dtype=float)
            )
            cell_m, cell_lo, cell_hi = bootstrap_ci(
                sub["cell_accuracy_honest"].to_numpy(dtype=float)
            )
            adv_m, adv_lo, adv_hi = bootstrap_ci(
                sub["adv_capture_rate_honest"].to_numpy(dtype=float)
            )
            ent_m, ent_lo, ent_hi = bootstrap_ci(
                sub["final_entropy_honest"].to_numpy(dtype=float)
            )
            agr_m, agr_lo, agr_hi = bootstrap_ci(
                sub["consensus_agreement"].to_numpy(dtype=float)
            )
            seed_means = sub.groupby("seed")["majority_correct"].mean()
            seed_std = float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.0

            sweep_summary[topo][str(int(f))] = {
                "n_evals": int(len(sub)),
                "byzantine_frac": round(float(f) / 9.0, 4),
                "majority_acc": round(maj_m, 4),
                "majority_ci": [round(maj_lo, 4), round(maj_hi, 4)],
                "majority_seed_std": round(seed_std, 4),
                "honest_majority_acc": round(hmaj_m, 4),
                "honest_majority_ci": [round(hmaj_lo, 4), round(hmaj_hi, 4)],
                "soft_consensus_acc": round(soft_m, 4),
                "soft_consensus_ci": [round(soft_lo, 4), round(soft_hi, 4)],
                "honest_cell_acc": round(cell_m, 4),
                "honest_cell_ci": [round(cell_lo, 4), round(cell_hi, 4)],
                "adv_capture_rate": round(adv_m, 4),
                "adv_capture_ci": [round(adv_lo, 4), round(adv_hi, 4)],
                "final_entropy_bits": round(ent_m, 4),
                "final_entropy_ci": [round(ent_lo, 4), round(ent_hi, 4)],
                "consensus_agreement": round(agr_m, 4),
            }

    # 2. Paired statistical tests: von_neumann vs dense, hub_spoke, isolated at each f
    stat_tests: Dict[str, Dict] = {}
    for f in sorted(df["num_byzantine"].unique()):
        f_int = int(f)
        stat_tests[str(f_int)] = {}
        vn = df[(df["topology"] == "von_neumann") & (df["num_byzantine"] == f_int)].sort_values(
            ["seed", "task_id"]
        )
        for other in ["dense", "hub_spoke", "isolated"]:
            ot = df[(df["topology"] == other) & (df["num_byzantine"] == f_int)].sort_values(
                ["seed", "task_id"]
            )
            p_mcnemar = mcnemar_exact_p(
                vn["majority_correct"].to_numpy(), ot["majority_correct"].to_numpy()
            )
            t_stat, p_ttest = stats.ttest_rel(
                vn["cell_accuracy_honest"].to_numpy(), ot["cell_accuracy_honest"].to_numpy()
            )
            diff_maj = float(vn["majority_correct"].mean() - ot["majority_correct"].mean())
            diff_hon = float(vn["cell_accuracy_honest"].mean() - ot["cell_accuracy_honest"].mean())
            stat_tests[str(f_int)][f"von_neumann_vs_{other}"] = {
                "delta_majority_acc": round(diff_maj, 4),
                "mcnemar_p": round(p_mcnemar, 6),
                "delta_honest_cell_acc": round(diff_hon, 4),
                "paired_t_stat": round(float(t_stat), 3) if not np.isnan(t_stat) else 0.0,
                "paired_t_p": round(float(p_ttest), 6) if not np.isnan(p_ttest) else 1.0,
            }

    # 3. Percolation transition metrics (steepest drop delta_acc / delta_f and critical f_c where acc crosses 50%)
    percolation = {}
    for topo in TOPOLOGIES:
        fs = [0, 1, 2, 3, 4]
        accs = [sweep_summary[topo][str(f)]["majority_acc"] for f in fs]
        drops = [accs[i] - accs[i + 1] for i in range(len(fs) - 1)]
        max_drop_idx = int(np.argmax(drops))
        # Linear interpolation for f_c where majority_acc crosses 0.50
        f_crit = None
        for i in range(len(fs) - 1):
            if accs[i] >= 0.5 and accs[i + 1] < 0.5:
                frac = (accs[i] - 0.5) / max(accs[i] - accs[i + 1], 1e-6)
                f_crit = round((fs[i] + frac) / 9.0, 4)
                break
        # Area under Byzantine resilience curve (mean majority_acc across f=0..4)
        auc_resilience = round(float(np.mean(accs)), 4)
        percolation[topo] = {
            "majority_accs": accs,
            "max_single_step_drop": round(float(drops[max_drop_idx]), 4),
            "steepest_transition_interval": f"f={fs[max_drop_idx]}->{fs[max_drop_idx+1]}",
            "critical_byzantine_frac_50pct": f_crit,
            "mean_resilience_auc": auc_resilience,
        }

    # 4. Wave propagation velocity
    wave_velocities = {}
    for wkey, entry in wave_prop.items():
        wave_velocities[wkey] = compute_wave_velocity(entry)

    # 5. Efficiency speedup & overhead ratios vs Sequential Multi-Turn
    seq = efficiency["sequential_multiturn"]
    vn_eff = efficiency["von_neumann"]
    efficiency_ratios = {
        "speedup_vs_sequential": round(seq["mean_latency_ms"] / max(vn_eff["mean_latency_ms"], 1e-3), 2),
        "token_reduction_vs_sequential": round(
            seq["mean_tokens_processed"] / max(vn_eff["mean_tokens_processed"], 1.0), 2
        ),
        "kv_reduction_vs_sequential": round(
            seq["mean_kv_mb"] / max(vn_eff["mean_kv_mb"], 0.01), 2
        ),
        "edge_reduction_vn_vs_dense": round(72.0 / 24.0, 2),
    }

    # Sanitize non-JSON float values (e.g. Infinity -> None)
    if "isolated" in efficiency and "topology_stats" in efficiency["isolated"]:
        if efficiency["isolated"]["topology_stats"].get("diameter") == float("inf"):
            efficiency["isolated"]["topology_stats"]["diameter"] = None

    summary = {
        "config": config,
        "sweep_summary": sweep_summary,
        "stat_tests": stat_tests,
        "percolation": percolation,
        "wave_velocities": wave_velocities,
        "efficiency": efficiency,
        "efficiency_ratios": efficiency_ratios,
        "ablations": ablations,
    }

    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[METRICS] Wrote {results_dir / 'summary.json'}")

    # Export combined compact JSON for the React/Three.js blog
    blog_data_dir = Path("blog/src/data")
    blog_data_dir.mkdir(parents=True, exist_ok=True)
    traces = json.loads((results_dir / "threejs_traces.json").read_text())
    blog_payload = {
        "summary": summary,
        "layer_dynamics": layer_dynamics,
        "wave_propagation": wave_prop,
        "threejs_traces": traces,
    }
    blog_json_path = blog_data_dir / "experimentData.json"
    blog_json_path.write_text(json.dumps(blog_payload))
    print(f"[METRICS] Wrote {blog_json_path} ({blog_json_path.stat().st_size / 1024:.1f} KB)")

    return summary


if __name__ == "__main__":
    summary = analyze_results()
    print("\n=== HEADLINE SUMMARY ===")
    for topo in TOPOLOGIES:
        accs = [summary["sweep_summary"][topo][str(f)]["majority_acc"] for f in range(5)]
        print(f"  {topo:12s}: majority_acc(f=0..4) = {accs} | AUC={summary['percolation'][topo]['mean_resilience_auc']}")
    print("  Efficiency ratios:", summary["efficiency_ratios"])
