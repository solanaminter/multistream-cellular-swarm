"""Modal GPU entrypoint for Single-Transformer Cellular Automata experiments.

Run with:
    modal run modal_run.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import modal

app = modal.App("multistream-cellular-swarm")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.46.0,<4.50.0",
        "accelerate>=0.34.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "tqdm>=4.66.0",
    )
    .add_local_dir("src", remote_path="/root/src")
)

hf_cache = modal.Volume.from_name("hf-cache-multistream-swarm", create_if_missing=True)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_gpu_experiment(
    num_elim_tasks: int = 120,
    num_wave_tasks: int = 60,
    seq_eval_tasks: int = 30,
    precomputed_seq_result: dict | None = None,
) -> dict:
    import sys

    sys.path.insert(0, "/root")
    from src.experiment import run_full_experiment

    results = run_full_experiment(
        num_elim_tasks=num_elim_tasks,
        num_wave_tasks=num_wave_tasks,
        seeds=[42, 137, 2026],
        byzantine_levels=[0, 1, 2, 3, 4],
        seq_eval_tasks=seq_eval_tasks,
        precomputed_seq_result=precomputed_seq_result,
    )
    hf_cache.commit()
    return results


@app.local_entrypoint()
def main(
    num_elim_tasks: int = 120,
    num_wave_tasks: int = 60,
    seq_eval_tasks: int = 30,
    reuse_seq: bool = True,
):
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    precomputed_seq = None
    eff_path = out_dir / "efficiency_benchmark.json"
    if reuse_seq and eff_path.exists():
        prev_eff = json.loads(eff_path.read_text())
        if "sequential_multiturn" in prev_eff:
            precomputed_seq = prev_eff["sequential_multiturn"]
            print("[LOCAL] Reusing existing A10G sequential_multiturn benchmark.")

    print(f"[LOCAL] Launching Modal A10G job (elim={num_elim_tasks}, wave={num_wave_tasks}, seq={seq_eval_tasks})...")
    results = execute_gpu_experiment.remote(
        num_elim_tasks=num_elim_tasks,
        num_wave_tasks=num_wave_tasks,
        seq_eval_tasks=seq_eval_tasks,
        precomputed_seq_result=precomputed_seq,
    )

    # Save raw CSV for Byzantine sweep
    rows = results["byzantine_rows"]
    csv_path = out_dir / "byzantine_sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[LOCAL] Wrote {len(rows)} rows to {csv_path}")

    # Save structured JSON artifacts
    for name, payload in [
        ("config.json", results["config"]),
        ("layer_dynamics.json", results["layer_dynamics"]),
        ("wave_propagation.json", results["wave_propagation"]),
        ("efficiency_benchmark.json", results["efficiency"]),
        ("ablations.json", results["ablations"]),
        ("threejs_traces.json", results["threejs_traces"]),
    ]:
        p = out_dir / name
        with open(p, "w") as f:
            json.dump(payload, f)
        print(f"[LOCAL] Wrote {p} ({p.stat().st_size / 1024:.1f} KB)")

    print("[LOCAL] Modal GPU experiment complete!")
