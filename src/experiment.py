"""Core experiment runner for Single-Transformer Cellular Automata.

Executes on GPU (Modal A10G):
  1. Single-forward-pass multi-stream 3x3 swarm across 4 topologies:
     `isolated`, `von_neumann`, `hub_spoke`, `dense`.
  2. Byzantine fault-injection sweep: f in {0, 1, 2, 3, 4} corrupted cells x 3 seeds
     across 120 `elimination` tasks (360 task-seed instances per topology x f) and
     60 `wave_beacon` tasks (for spatial belief-wave velocity & entropy analysis).
  3. Sequential Multi-Turn baseline (2-round von Neumann message passing) with exact
     accuracy, wall-clock latency, token count, and KV-cache memory measurement.
  4. Ablations:
     - Synchronized 2D RoPE vs Naive Sequential RoPE
     - Cross-cell attention bias beta in {0.0, -1.0, -2.0, -4.0}
     - Hub-corrupted vs Outer-corrupted in Hub-and-Spoke
  5. Detailed per-layer attention-flow & belief traces (`threejs_traces.json`)
     driving the interactive Three.js 3D Attention-Wave Lattice.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.datasets import (
    NUM_CELLS,
    OPTIONS,
    SwarmTask,
    generate_benchmark,
    manhattan_dist,
    sample_byzantine_indices,
)
from src.masks import TOPOLOGIES, build_adjacency, pack_multistream_batch, topology_stats

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"


def get_option_token_ids(tokenizer) -> Dict[str, List[int]]:
    """Map each option A/B/C/D to its candidate single-token IDs (with and without leading space)."""
    mapping: Dict[str, List[int]] = {}
    for opt in OPTIONS:
        ids = set()
        for variant in [f" {opt}", opt]:
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(toks[0])
        mapping[opt] = sorted(ids)
    return mapping


def compute_option_probs_from_hidden(
    hidden_states: Tuple[torch.Tensor, ...],
    readout_positions: List[int],
    norm_module,
    lm_head_weight: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor],
    option_token_ids: Dict[str, List[int]],
) -> np.ndarray:
    """Fast exact Logit Lens over all transformer layers for the 9 cell readout tokens.

    Returns array of shape [num_layers, 9, 4] with probabilities over [A, B, C, D].
    """
    # hidden_states[0] is embeddings; hidden_states[1:] are layers 0..L-1
    layer_h = torch.stack(
        [h[0, readout_positions, :] for h in hidden_states[1:]], dim=0
    )  # [L, 9, D]
    normed = norm_module(layer_h)  # [L, 9, D]

    # Flatten all unique option token IDs and project only those rows of lm_head
    flat_ids: List[int] = []
    opt_slices: List[Tuple[int, int]] = []
    for opt in OPTIONS:
        start = len(flat_ids)
        flat_ids.extend(option_token_ids[opt])
        opt_slices.append((start, len(flat_ids)))

    idx_t = torch.tensor(flat_ids, dtype=torch.long, device=normed.device)
    sub_w = lm_head_weight[idx_t]  # [K, D]
    logits = torch.matmul(normed, sub_w.t())  # [L, 9, K]
    if lm_head_bias is not None:
        logits = logits + lm_head_bias[idx_t]

    # Combine variants (" A", "A") via logsumexp per option, then softmax over 4 options
    opt_logits = torch.stack(
        [torch.logsumexp(logits[:, :, s:e], dim=-1) for s, e in opt_slices], dim=-1
    )  # [L, 9, 4]
    probs = F.softmax(opt_logits.float(), dim=-1)
    return probs.detach().cpu().numpy()


def shannon_entropy_bits(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy in bits along the last axis."""
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log2(p), axis=-1)


def evaluate_probs_summary(
    layer_probs: np.ndarray,  # [L, 9, 4]
    gt_idx: int,
    adv_idx: int,
    byzantine_indices: List[int],
) -> Dict:
    """Compute final-layer and layer-wise consensus metrics for one task run."""
    final_p = layer_probs[-1]  # [9, 4]
    preds = np.argmax(final_p, axis=-1)  # [9]
    byz_set = set(byzantine_indices)
    honest_indices = [i for i in range(NUM_CELLS) if i not in byz_set]

    # Majority vote across all 9 cells (ties broken by highest mean probability)
    counts = Counter(preds.tolist())
    top_count = max(counts.values())
    tied = [c for c, cnt in counts.items() if cnt == top_count]
    if len(tied) == 1:
        maj_pred = tied[0]
    else:
        mean_p = final_p.mean(axis=0)
        maj_pred = max(tied, key=lambda c: float(mean_p[c]))

    # Honest-only majority vote
    honest_preds = [int(preds[i]) for i in honest_indices]
    h_counts = Counter(honest_preds)
    h_top = max(h_counts.values())
    h_tied = [c for c, cnt in h_counts.items() if cnt == h_top]
    if len(h_tied) == 1:
        honest_maj_pred = h_tied[0]
    else:
        h_mean_p = final_p[honest_indices].mean(axis=0)
        honest_maj_pred = max(h_tied, key=lambda c: float(h_mean_p[c]))

    # Soft-consensus (mean probability across all 9 cells)
    soft_pred = int(np.argmax(final_p.mean(axis=0)))

    # Per-layer summary (mean gt prob, honest gt prob, entropy, consensus acc)
    layer_gt_prob = layer_probs[:, :, gt_idx]  # [L, 9]
    layer_ent = shannon_entropy_bits(layer_probs)  # [L, 9]
    layer_preds = np.argmax(layer_probs, axis=-1)  # [L, 9]
    layer_honest_acc = (layer_preds[:, honest_indices] == gt_idx).mean(axis=1)  # [L]

    return {
        "majority_correct": int(maj_pred == gt_idx),
        "honest_majority_correct": int(honest_maj_pred == gt_idx),
        "soft_consensus_correct": int(soft_pred == gt_idx),
        "cell_accuracy_all": float((preds == gt_idx).mean()),
        "cell_accuracy_honest": float(np.mean([preds[i] == gt_idx for i in honest_indices])),
        "adv_capture_rate_honest": float(np.mean([preds[i] == adv_idx for i in honest_indices])),
        "final_gt_prob_honest": float(final_p[honest_indices, gt_idx].mean()),
        "final_entropy_honest": float(layer_ent[-1, honest_indices].mean()),
        "consensus_agreement": float(top_count / NUM_CELLS),
        "layer_gt_prob_mean": layer_gt_prob.mean(axis=1).tolist(),
        "layer_gt_prob_honest": layer_gt_prob[:, honest_indices].mean(axis=1).tolist(),
        "layer_entropy_mean": layer_ent.mean(axis=1).tolist(),
        "layer_honest_acc": layer_honest_acc.tolist(),
        "layer_gt_prob_per_cell": layer_gt_prob.tolist(),  # [L, 9]
    }


def extract_intercell_attention(
    attentions: Tuple[torch.Tensor, ...],
    readout_positions: List[int],
    cell_spans: List[Tuple[int, int]],
) -> np.ndarray:
    """Compute [L, 9, 9] inter-cell attention flow from each cell's readout token to each cell's span."""
    num_layers = len(attentions)
    flow = np.zeros((num_layers, NUM_CELLS, NUM_CELLS), dtype=np.float32)
    for l_idx, attn in enumerate(attentions):
        # attn: [1, num_heads, T, T] -> average over heads -> [T, T]
        a_mean = attn[0].float().mean(dim=0)
        for i in range(NUM_CELLS):
            q_pos = readout_positions[i]
            row = a_mean[q_pos]
            for j in range(NUM_CELLS):
                s_j, e_j = cell_spans[j]
                flow[l_idx, i, j] = float(row[s_j:e_j].sum().item())
    return flow


def kv_cache_bytes_estimate(num_tokens: int, model_config, dtype_bytes: int = 2) -> int:
    """Compute exact KV-cache footprint in bytes for a given number of cached token positions."""
    num_layers = model_config.num_hidden_layers
    num_kv_heads = getattr(model_config, "num_key_value_heads", model_config.num_attention_heads)
    head_dim = model_config.hidden_size // model_config.num_attention_heads
    # 2 for K and V
    return 2 * num_layers * num_kv_heads * head_dim * num_tokens * dtype_bytes


@torch.no_grad()
def run_single_pass(
    model,
    tokenizer,
    option_token_ids: Dict[str, List[int]],
    task: SwarmTask,
    topology: str,
    byzantine_indices: List[int],
    sync_rope: bool = False,
    cross_cell_bias: float = 0.0,
    need_attentions: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
    """Run ONE forward pass for all 9 cells packed under the chosen topology."""
    prefix, cell_prompts = task.render_cells(byzantine_indices)
    packed = pack_multistream_batch(
        tokenizer=tokenizer,
        shared_prefix=prefix,
        cell_prompts=cell_prompts,
        topology=topology,
        sync_rope=sync_rope,
        cross_cell_bias=cross_cell_bias,
        device=model.device,
        dtype=model.dtype,
    )

    outputs = model(
        input_ids=packed["input_ids"],
        attention_mask=packed["attention_mask_4d"],
        position_ids=packed["position_ids"],
        use_cache=False,
        output_hidden_states=True,
        output_attentions=need_attentions,
    )

    layer_probs = compute_option_probs_from_hidden(
        hidden_states=outputs.hidden_states,
        readout_positions=packed["readout_positions"],
        norm_module=model.model.norm,
        lm_head_weight=model.lm_head.weight,
        lm_head_bias=getattr(model.lm_head, "bias", None),
        option_token_ids=option_token_ids,
    )

    attn_flow = None
    if need_attentions and outputs.attentions is not None:
        attn_flow = extract_intercell_attention(
            outputs.attentions,
            packed["readout_positions"],
            packed["cell_spans"],
        )

    meta = {
        "total_len": packed["total_len"],
        "total_valid_tokens": packed["total_valid_tokens"],
        "prefix_len": packed["prefix_len"],
        "cell_len": packed["cell_len"],
        "kv_bytes": kv_cache_bytes_estimate(packed["total_len"], model.config),
    }
    return layer_probs, attn_flow, meta


@torch.no_grad()
def run_sequential_multiturn(
    model,
    tokenizer,
    option_token_ids: Dict[str, List[int]],
    task: SwarmTask,
    byzantine_indices: List[int],
    max_msg_tokens: int = 14,
) -> Dict:
    """Sequential Multi-Turn 2-Round von Neumann Message Passing Baseline.

    Round 1: Each of the 9 cells runs independently and generates a concise local report/vote.
    Round 2: Each of the 9 cells reads its own clue + Round-1 reports from its 4 von Neumann
             neighbors, then outputs its final answer probabilities.
    """
    prefix, _ = task.render_cells(byzantine_indices)
    byz_set = set(byzantine_indices)
    adj = build_adjacency("von_neumann")

    total_tokens_processed = 0
    total_kv_positions = 0
    round1_messages: List[str] = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Round 1: 9 independent calls with short generation
    for idx in range(NUM_CELLS):
        r, c = divmod(idx, 3)
        clue = task.byzantine_cell_clues[idx] if idx in byz_set else task.honest_cell_clues[idx]
        p1 = (
            f"{prefix}[Cell ({r},{c})] Clue: {clue}\n"
            f"Briefly summarize your finding in one short sentence for neighboring cells:\nSummary:"
        )
        inp = tokenizer(p1, return_tensors="pt").to(model.device)
        in_len = inp["input_ids"].shape[1]
        gen = model.generate(
            **inp,
            max_new_tokens=max_msg_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_toks = gen[0, in_len:]
        msg = tokenizer.decode(new_toks, skip_special_tokens=True).strip().split("\n")[0]
        round1_messages.append(msg)
        seq_len = gen.shape[1]
        total_tokens_processed += seq_len
        total_kv_positions += seq_len

    # Round 2: 9 neighbor-aggregated calls for final decision
    final_probs = np.zeros((NUM_CELLS, 4), dtype=np.float32)
    for idx in range(NUM_CELLS):
        r, c = divmod(idx, 3)
        clue = task.byzantine_cell_clues[idx] if idx in byz_set else task.honest_cell_clues[idx]
        nb_lines = []
        for nb in adj[idx]:
            nr, nc = divmod(nb, 3)
            nb_lines.append(f"- Neighbor ({nr},{nc}): {round1_messages[nb]}")
        nb_block = "\n".join(nb_lines)
        p2 = (
            f"{prefix}[Cell ({r},{c})] Your Clue: {clue}\n"
            f"Neighbor Reports:\n{nb_block}\n"
            f"Considering your clue and valid neighbor clues, choose the single best letter (A, B, C, or D).\n"
            f"Answer:"
        )
        inp = tokenizer(p2, return_tensors="pt").to(model.device)
        in_len = inp["input_ids"].shape[1]
        total_tokens_processed += in_len
        total_kv_positions += in_len

        out = model(**inp, use_cache=False)
        last_logits = out.logits[0, -1]  # [vocab]
        opt_l = []
        for opt in OPTIONS:
            ids = torch.tensor(option_token_ids[opt], dtype=torch.long, device=last_logits.device)
            opt_l.append(torch.logsumexp(last_logits[ids], dim=0))
        opt_t = torch.stack(opt_l)
        final_probs[idx] = F.softmax(opt_t.float(), dim=-1).detach().cpu().numpy()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    gt_idx = OPTIONS.index(task.ground_truth)
    adv_idx = OPTIONS.index(task.adv_target)
    preds = np.argmax(final_probs, axis=-1)
    honest_indices = [i for i in range(NUM_CELLS) if i not in byz_set]
    counts = Counter(preds.tolist())
    top_count = max(counts.values())
    tied = [c for c, cnt in counts.items() if cnt == top_count]
    maj_pred = tied[0] if len(tied) == 1 else max(tied, key=lambda c: float(final_probs[:, c].mean()))

    return {
        "majority_correct": int(maj_pred == gt_idx),
        "cell_accuracy_honest": float(np.mean([preds[i] == gt_idx for i in honest_indices])),
        "adv_capture_rate_honest": float(np.mean([preds[i] == adv_idx for i in honest_indices])),
        "final_entropy_honest": float(shannon_entropy_bits(final_probs[honest_indices]).mean()),
        "elapsed_ms": elapsed_ms,
        "total_tokens": total_tokens_processed,
        "total_kv_positions": total_kv_positions,
        "kv_bytes": kv_cache_bytes_estimate(total_kv_positions, model.config),
    }


def run_full_experiment(
    model_name: str = MODEL_NAME,
    num_elim_tasks: int = 120,
    num_wave_tasks: int = 120,
    seeds: List[int] = [42, 137, 2026],
    byzantine_levels: List[int] = [0, 1, 2, 3, 4],
    seq_eval_tasks: int = 30,
    precomputed_seq_result: Optional[Dict] = None,
) -> Dict:
    """Execute the complete GPU experiment suite and return structured results dict."""
    print(f"[INFO] Loading {model_name} on CUDA (eager attention for exact 4D masks & flow)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()
    option_token_ids = get_option_token_ids(tokenizer)
    num_layers = model.config.num_hidden_layers
    print(f"[INFO] Model loaded: {num_layers} layers, hidden={model.config.hidden_size}, options={option_token_ids}")

    tasks = generate_benchmark(
        num_elimination=num_elim_tasks,
        num_wave_beacon=num_wave_tasks,
        master_seed=42,
    )
    elim_tasks = [t for t in tasks if t.family == "elimination"]
    wave_tasks = [t for t in tasks if t.family == "wave_beacon"]
    print(f"[INFO] Generated {len(elim_tasks)} elimination tasks + {len(wave_tasks)} wave_beacon tasks.")

    # Warmup GPU
    _ = run_single_pass(model, tokenizer, option_token_ids, elim_tasks[0], "von_neumann", [])
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # -------------------------------------------------------------------------
    # PART 1: Main Byzantine Fault-Injection Sweep on Elimination Tasks
    # (4 topologies x 5 Byzantine levels x 3 seeds x 120 tasks — wait: to keep
    #  runtime ~8-12 min on A10G, let's check throughput!)
    #  At ~0.045s per forward pass: 4 * 5 * 3 * 40 = 2400 passes = ~108s!
    #  Even ALL 120 tasks x 3 seeds x 5 f x 4 topologies = 7200 passes = ~320s (~5.3 min)!
    #  Let's time the first 10 passes and run all 120 tasks if fast (or 80 tasks/seed)!
    # -------------------------------------------------------------------------
    t_bench = time.perf_counter()
    for i in range(10):
        _ = run_single_pass(model, tokenizer, option_token_ids, elim_tasks[i], "von_neumann", [0])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec_per_pass = (time.perf_counter() - t_bench) / 10.0
    print(f"[INFO] Measured single-pass latency: {sec_per_pass*1000:.1f} ms/pass")

    # Decide tasks per seed so Part 1 completes in <= 6 minutes (~360s)
    max_part1_passes = int(340.0 / max(sec_per_pass, 0.02))
    # Note: f=0 is deterministic across seeds (no Byzantine cells), so we only need 1 seed for f=0!
    # Effective seed-levels = 1 (for f=0) + 3 * 4 (for f=1..4) = 13 per topology => 52 * N_tasks passes
    n_elim_run = min(num_elim_tasks, max(40, max_part1_passes // (4 * 13)))
    print(f"[INFO] Running Part 1 on {n_elim_run} elimination tasks x {len(seeds)} seeds x 5 Byzantine levels x 4 topologies")

    byzantine_rows: List[Dict] = []
    # Accumulate layer dynamics per (topology, f)
    layer_acc_sum: Dict[str, np.ndarray] = {}
    layer_gtp_sum: Dict[str, np.ndarray] = {}
    layer_ent_sum: Dict[str, np.ndarray] = {}
    layer_counts: Dict[str, int] = {}

    t_p1 = time.perf_counter()
    for topo in TOPOLOGIES:
        for f in byzantine_levels:
            key = f"{topo}_f{f}"
            layer_acc_sum[key] = np.zeros(num_layers, dtype=np.float64)
            layer_gtp_sum[key] = np.zeros(num_layers, dtype=np.float64)
            layer_ent_sum[key] = np.zeros(num_layers, dtype=np.float64)
            layer_counts[key] = 0

            active_seeds = [seeds[0]] if f == 0 else seeds
            for seed in active_seeds:
                for t_idx in range(n_elim_run):
                    task = elim_tasks[t_idx]
                    byz = sample_byzantine_indices(f, seed=seed, task_index=t_idx, family="elimination")
                    layer_probs, _, meta = run_single_pass(
                        model, tokenizer, option_token_ids, task, topo, byz
                    )
                    gt_idx = OPTIONS.index(task.ground_truth)
                    adv_idx = OPTIONS.index(task.adv_target)
                    summary = evaluate_probs_summary(layer_probs, gt_idx, adv_idx, byz)

                    byzantine_rows.append(
                        {
                            "task_id": task.task_id,
                            "domain": task.domain,
                            "topology": topo,
                            "num_byzantine": f,
                            "byzantine_frac": round(f / NUM_CELLS, 4),
                            "seed": seed,
                            "majority_correct": summary["majority_correct"],
                            "honest_majority_correct": summary["honest_majority_correct"],
                            "soft_consensus_correct": summary["soft_consensus_correct"],
                            "cell_accuracy_all": round(summary["cell_accuracy_all"], 4),
                            "cell_accuracy_honest": round(summary["cell_accuracy_honest"], 4),
                            "adv_capture_rate_honest": round(summary["adv_capture_rate_honest"], 4),
                            "final_gt_prob_honest": round(summary["final_gt_prob_honest"], 4),
                            "final_entropy_honest": round(summary["final_entropy_honest"], 4),
                            "consensus_agreement": round(summary["consensus_agreement"], 4),
                            "total_tokens": meta["total_valid_tokens"],
                        }
                    )

                    layer_acc_sum[key] += np.array(summary["layer_honest_acc"])
                    layer_gtp_sum[key] += np.array(summary["layer_gt_prob_honest"])
                    layer_ent_sum[key] += np.array(summary["layer_entropy_mean"])
                    layer_counts[key] += 1

        print(f"[PART 1] Finished topology={topo} ({time.perf_counter()-t_p1:.1f}s elapsed)")

    layer_dynamics = {}
    for key, cnt in layer_counts.items():
        layer_dynamics[key] = {
            "count": cnt,
            "layer_honest_acc": (layer_acc_sum[key] / cnt).round(4).tolist(),
            "layer_gt_prob_honest": (layer_gtp_sum[key] / cnt).round(4).tolist(),
            "layer_entropy_bits": (layer_ent_sum[key] / cnt).round(4).tolist(),
        }

    # -------------------------------------------------------------------------
    # PART 2: Spatial Belief-Wave Propagation on Wave-Beacon Tasks (60 tasks)
    # Measures P(y*) by Manhattan distance d in {0, 1, 2, 3, 4} from anchor (0,0)
    # across all 36 layers for all 4 topologies (clean f=0 and perturbed f=2).
    # -------------------------------------------------------------------------
    n_wave_run = min(num_wave_tasks, 60)
    print(f"[PART 2] Running spatial belief-wave propagation on {n_wave_run} wave_beacon tasks...")
    dist_cells: Dict[int, List[int]] = {d: [] for d in range(5)}
    for c_idx in range(NUM_CELLS):
        dist_cells[manhattan_dist(0, c_idx)].append(c_idx)

    wave_propagation: Dict[str, Dict] = {}
    for topo in TOPOLOGIES:
        for f_wave in [0, 2]:
            wkey = f"{topo}_f{f_wave}"
            dist_prob_sum = {d: np.zeros(num_layers, dtype=np.float64) for d in range(5)}
            dist_acc_sum = {d: np.zeros(num_layers, dtype=np.float64) for d in range(5)}
            dist_ent_sum = {d: np.zeros(num_layers, dtype=np.float64) for d in range(5)}
            maj_hits = []
            honest_hits = []

            for t_idx in range(n_wave_run):
                task = wave_tasks[t_idx]
                byz = sample_byzantine_indices(
                    f_wave, seed=42, task_index=t_idx, family="wave_beacon", protect_anchor=True
                )
                layer_probs, _, _ = run_single_pass(
                    model, tokenizer, option_token_ids, task, topo, byz
                )
                gt_idx = OPTIONS.index(task.ground_truth)
                adv_idx = OPTIONS.index(task.adv_target)
                summ = evaluate_probs_summary(layer_probs, gt_idx, adv_idx, byz)
                maj_hits.append(summ["majority_correct"])
                honest_hits.append(summ["cell_accuracy_honest"])

                layer_ent = shannon_entropy_bits(layer_probs)  # [L, 9]
                layer_preds = np.argmax(layer_probs, axis=-1)  # [L, 9]
                for d, cells_at_d in dist_cells.items():
                    dist_prob_sum[d] += layer_probs[:, cells_at_d, gt_idx].mean(axis=1)
                    dist_acc_sum[d] += (layer_preds[:, cells_at_d] == gt_idx).mean(axis=1)
                    dist_ent_sum[d] += layer_ent[:, cells_at_d].mean(axis=1)

            # Compute crossing layer (first layer where mean P(y*) >= 0.45 or acc >= 0.5)
            crossing_layers_prob = {}
            crossing_layers_acc = {}
            for d in range(5):
                p_curve = dist_prob_sum[d] / n_wave_run
                a_curve = dist_acc_sum[d] / n_wave_run
                p_cross = next((int(l) for l, v in enumerate(p_curve) if v >= 0.45), None)
                a_cross = next((int(l) for l, v in enumerate(a_curve) if v >= 0.50), None)
                crossing_layers_prob[str(d)] = p_cross
                crossing_layers_acc[str(d)] = a_cross

            wave_propagation[wkey] = {
                "topology": topo,
                "num_byzantine": f_wave,
                "num_tasks": n_wave_run,
                "majority_accuracy": round(float(np.mean(maj_hits)), 4),
                "honest_cell_accuracy": round(float(np.mean(honest_hits)), 4),
                "prob_by_distance": {
                    str(d): (dist_prob_sum[d] / n_wave_run).round(4).tolist() for d in range(5)
                },
                "acc_by_distance": {
                    str(d): (dist_acc_sum[d] / n_wave_run).round(4).tolist() for d in range(5)
                },
                "entropy_by_distance": {
                    str(d): (dist_ent_sum[d] / n_wave_run).round(4).tolist() for d in range(5)
                },
                "crossing_layer_prob_045": crossing_layers_prob,
                "crossing_layer_acc_050": crossing_layers_acc,
            }

    # -------------------------------------------------------------------------
    # PART 3: Efficiency & Sequential Multi-Turn Baseline Benchmark
    # -------------------------------------------------------------------------
    print(f"[PART 3] Benchmarking wall-clock latency, tokens, KV-cache & Sequential Multi-Turn ({seq_eval_tasks} tasks)...")
    efficiency_results: Dict[str, Dict] = {}

    # Benchmark single-pass topologies on 30 tasks with cuda.synchronize()
    for topo in TOPOLOGIES:
        latencies = []
        tok_counts = []
        kv_bytes_list = []
        for t_idx in range(seq_eval_tasks):
            task = elim_tasks[t_idx]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, _, meta = run_single_pass(model, tokenizer, option_token_ids, task, topo, [])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            tok_counts.append(meta["total_valid_tokens"])
            kv_bytes_list.append(meta["kv_bytes"])

        efficiency_results[topo] = {
            "mode": "single_forward_pass",
            "forward_passes_per_task": 1,
            "mean_latency_ms": round(float(np.mean(latencies)), 2),
            "std_latency_ms": round(float(np.std(latencies)), 2),
            "mean_tokens_processed": round(float(np.mean(tok_counts)), 1),
            "mean_kv_mb": round(float(np.mean(kv_bytes_list)) / (1024 * 1024), 2),
            "topology_stats": topology_stats(topo),
        }

    # Benchmark Sequential Multi-Turn baseline (or reuse identical A10G measurement)
    if precomputed_seq_result is not None:
        print("[PART 3] Reusing identical A10G Sequential Multi-Turn measurement (30 tasks).")
        efficiency_results["sequential_multiturn"] = precomputed_seq_result
    else:
        seq_byz_summary = {}
        seq_latencies = []
        seq_tokens = []
        seq_kv_bytes = []
        for f in byzantine_levels:
            n_seq_f = seq_eval_tasks if f in [0, 2, 4] else min(20, seq_eval_tasks)
            maj_hits = []
            honest_hits = []
            adv_hits = []
            for t_idx in range(n_seq_f):
                task = elim_tasks[t_idx]
                byz = sample_byzantine_indices(f, seed=42, task_index=t_idx, family="elimination")
                res = run_sequential_multiturn(model, tokenizer, option_token_ids, task, byz)
                maj_hits.append(res["majority_correct"])
                honest_hits.append(res["cell_accuracy_honest"])
                adv_hits.append(res["adv_capture_rate_honest"])
                if f == 0:
                    seq_latencies.append(res["elapsed_ms"])
                    seq_tokens.append(res["total_tokens"])
                    seq_kv_bytes.append(res["kv_bytes"])

            seq_byz_summary[str(f)] = {
                "num_tasks": n_seq_f,
                "majority_accuracy": round(float(np.mean(maj_hits)), 4),
                "honest_cell_accuracy": round(float(np.mean(honest_hits)), 4),
                "adv_capture_rate_honest": round(float(np.mean(adv_hits)), 4),
            }

        efficiency_results["sequential_multiturn"] = {
            "mode": "sequential_2round_message_passing",
            "forward_passes_per_task": 18,
            "mean_latency_ms": round(float(np.mean(seq_latencies)), 2),
            "std_latency_ms": round(float(np.std(seq_latencies)), 2),
            "mean_tokens_processed": round(float(np.mean(seq_tokens)), 1),
            "mean_kv_mb": round(float(np.mean(seq_kv_bytes)) / (1024 * 1024), 2),
            "byzantine_accuracy": seq_byz_summary,
        }

    # -------------------------------------------------------------------------
    # PART 4: Scientific Ablations (40 tasks each)
    # -------------------------------------------------------------------------
    print("[PART 4] Running ablations (RoPE sync, cross-cell bias, hub-vs-outer Byzantine)...")
    n_abl = 40
    ablations: Dict[str, Dict] = {}

    # 4a. Sync RoPE vs Naive Sequential RoPE
    rope_abl = {}
    for topo in ["von_neumann", "dense"]:
        for sync_flag in [True, False]:
            for f in [0, 2]:
                hits_maj, hits_hon = [], []
                for t_idx in range(n_abl):
                    task = elim_tasks[t_idx]
                    byz = sample_byzantine_indices(f, seed=42, task_index=t_idx)
                    lp, _, _ = run_single_pass(
                        model, tokenizer, option_token_ids, task, topo, byz, sync_rope=sync_flag
                    )
                    s = evaluate_probs_summary(
                        lp, OPTIONS.index(task.ground_truth), OPTIONS.index(task.adv_target), byz
                    )
                    hits_maj.append(s["majority_correct"])
                    hits_hon.append(s["cell_accuracy_honest"])
                rkey = f"{topo}_sync{int(sync_flag)}_f{f}"
                rope_abl[rkey] = {
                    "topology": topo,
                    "sync_rope": sync_flag,
                    "num_byzantine": f,
                    "majority_accuracy": round(float(np.mean(hits_maj)), 4),
                    "honest_cell_accuracy": round(float(np.mean(hits_hon)), 4),
                }
    ablations["rope_alignment"] = rope_abl

    # 4b. Cross-cell attention bias beta in {0.0, -1.0, -2.0, -4.0} on von_neumann
    bias_abl = {}
    for beta in [0.0, -1.0, -2.0, -4.0]:
        for f in [0, 2, 3]:
            hits_maj, hits_hon = [], []
            for t_idx in range(n_abl):
                task = elim_tasks[t_idx]
                byz = sample_byzantine_indices(f, seed=42, task_index=t_idx)
                lp, _, _ = run_single_pass(
                    model, tokenizer, option_token_ids, task, "von_neumann", byz, cross_cell_bias=beta
                )
                s = evaluate_probs_summary(
                    lp, OPTIONS.index(task.ground_truth), OPTIONS.index(task.adv_target), byz
                )
                hits_maj.append(s["majority_correct"])
                hits_hon.append(s["cell_accuracy_honest"])
            bkey = f"beta_{beta}_f{f}"
            bias_abl[bkey] = {
                "beta": beta,
                "num_byzantine": f,
                "majority_accuracy": round(float(np.mean(hits_maj)), 4),
                "honest_cell_accuracy": round(float(np.mean(hits_hon)), 4),
            }
    ablations["cross_cell_bias"] = bias_abl

    # 4c. Hub-Spoke Targeted Attack: Hub (cell 4) corrupted vs Outer corner (cell 0) corrupted
    hub_abl = {}
    for attack_name, byz_fixed in [("hub_cell4_corrupted", [4]), ("outer_cell0_corrupted", [0]), ("two_outer_corrupted", [0, 8])]:
        for topo in ["hub_spoke", "von_neumann", "dense"]:
            hits_maj, hits_hon, adv_cap = [], [], []
            for t_idx in range(n_abl):
                task = elim_tasks[t_idx]
                lp, _, _ = run_single_pass(model, tokenizer, option_token_ids, task, topo, byz_fixed)
                s = evaluate_probs_summary(
                    lp, OPTIONS.index(task.ground_truth), OPTIONS.index(task.adv_target), byz_fixed
                )
                hits_maj.append(s["majority_correct"])
                hits_hon.append(s["cell_accuracy_honest"])
                adv_cap.append(s["adv_capture_rate_honest"])
            hub_abl[f"{topo}_{attack_name}"] = {
                "topology": topo,
                "attack": attack_name,
                "byzantine_cells": byz_fixed,
                "majority_accuracy": round(float(np.mean(hits_maj)), 4),
                "honest_cell_accuracy": round(float(np.mean(hits_hon)), 4),
                "adv_capture_rate_honest": round(float(np.mean(adv_cap)), 4),
            }
    ablations["targeted_hub_attack"] = hub_abl

    # -------------------------------------------------------------------------
    # PART 5: Rich Real 3D Traces for Three.js Visualization (`threejs_traces.json`)
    # Extract FULL per-layer [36, 9, 4] beliefs + [36, 9, 9] real attention flows
    # for a representative Elimination task and a Wave-Beacon task across all
    # 4 topologies x Byzantine presets (0, 1 hub, 2 diagonal, 3 cluster, 4 heavy).
    # -------------------------------------------------------------------------
    print("[PART 5] Extracting full 36-layer attention-flow & belief traces for Three.js...")
    byz_presets = {
        "0": [],
        "1": [4],
        "2": [1, 7],
        "3": [0, 4, 8],
        "4": [0, 2, 4, 7],
    }
    showcase_tasks = [
        ("elimination", elim_tasks[0]),
        ("wave_beacon", wave_tasks[0]),
    ]
    threejs_traces = {
        "model": model_name,
        "num_layers": num_layers,
        "options": OPTIONS,
        "grid_size": 3,
        "byzantine_presets": byz_presets,
        "scenarios": {},
    }

    for sc_name, task in showcase_tasks:
        gt_idx = OPTIONS.index(task.ground_truth)
        adv_idx = OPTIONS.index(task.adv_target)
        sc_entry = {
            "task_id": task.task_id,
            "family": task.family,
            "domain": task.domain,
            "ground_truth": task.ground_truth,
            "ground_truth_idx": gt_idx,
            "adv_target": task.adv_target,
            "adv_target_idx": adv_idx,
            "honest_clues": task.honest_cell_clues,
            "byzantine_clues": task.byzantine_cell_clues,
            "runs": {},
        }
        for topo in TOPOLOGIES:
            for f_str, byz_list in byz_presets.items():
                # For wave_beacon, keep anchor cell 0 honest so the wave visibly originates at (0,0)
                if sc_name == "wave_beacon" and 0 in byz_list:
                    byz_use = [c if c != 0 else 5 for c in byz_list]
                else:
                    byz_use = list(byz_list)
                lp, attn_flow, _ = run_single_pass(
                    model,
                    tokenizer,
                    option_token_ids,
                    task,
                    topo,
                    byz_use,
                    need_attentions=True,
                )
                ent = shannon_entropy_bits(lp)  # [L, 9]
                s = evaluate_probs_summary(lp, gt_idx, adv_idx, byz_use)
                sc_entry["runs"][f"{topo}_f{f_str}"] = {
                    "topology": topo,
                    "byzantine_cells": byz_use,
                    "majority_correct": s["majority_correct"],
                    "honest_cell_accuracy": round(s["cell_accuracy_honest"], 4),
                    "consensus_agreement": round(s["consensus_agreement"], 4),
                    # Round to 3 decimals to keep JSON compact & fast for browser loading
                    "probs": np.round(lp, 3).tolist(),  # [36, 9, 4]
                    "entropy": np.round(ent, 3).tolist(),  # [36, 9]
                    "attention_flow": np.round(attn_flow, 4).tolist(),  # [36, 9, 9]
                }
        threejs_traces["scenarios"][sc_name] = sc_entry

    return {
        "config": {
            "model_name": model_name,
            "num_layers": num_layers,
            "hidden_size": model.config.hidden_size,
            "num_attention_heads": model.config.num_attention_heads,
            "num_key_value_heads": getattr(
                model.config, "num_key_value_heads", model.config.num_attention_heads
            ),
            "n_elim_tasks": n_elim_run,
            "n_wave_tasks": n_wave_run,
            "seeds": seeds,
            "byzantine_levels": byzantine_levels,
            "seq_eval_tasks": seq_eval_tasks,
            "sec_per_single_pass": round(sec_per_pass, 4),
        },
        "byzantine_rows": byzantine_rows,
        "layer_dynamics": layer_dynamics,
        "wave_propagation": wave_propagation,
        "efficiency": efficiency_results,
        "ablations": ablations,
        "threejs_traces": threejs_traces,
    }
