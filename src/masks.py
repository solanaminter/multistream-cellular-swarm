"""Custom 4D attention masks and synchronized 2D RoPE position IDs for 3x3 multi-stream swarms.

Packs a shared prefix P and 9 parallel reasoning cells C_0..C_8 into ONE sequence of length
T = L_prefix + 9 * L_cell, supporting four communication topologies:
  - `isolated`:    No cross-cell edges (0 directed edges).
  - `von_neumann`: 2D 4-neighbor lattice (24 directed edges on 3x3 grid, diameter 4).
  - `hub_spoke`:   Center cell (1,1)=4 coupled to all 8 outer cells (16 directed edges, diameter 2).
  - `dense`:       All-to-all coupling among all 9 cells (72 directed edges, diameter 1).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch

GRID_SIZE = 3
NUM_CELLS = 9
TOPOLOGIES = ["isolated", "von_neumann", "hub_spoke", "dense"]


def build_adjacency(topology: str) -> Dict[int, List[int]]:
    """Return directed adjacency list {cell: [neighbors]} (excluding self)."""
    adj: Dict[int, List[int]] = {i: [] for i in range(NUM_CELLS)}
    if topology == "isolated":
        return adj
    if topology == "von_neumann":
        for i in range(NUM_CELLS):
            r, c = divmod(i, GRID_SIZE)
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                    adj[i].append(nr * GRID_SIZE + nc)
        return adj
    if topology == "hub_spoke":
        hub = 4
        for i in range(NUM_CELLS):
            if i != hub:
                adj[hub].append(i)
                adj[i].append(hub)
        return adj
    if topology == "dense":
        for i in range(NUM_CELLS):
            adj[i] = [j for j in range(NUM_CELLS) if j != i]
        return adj
    raise ValueError(f"Unknown topology: {topology}")


def topology_stats(topology: str) -> Dict[str, float]:
    adj = build_adjacency(topology)
    directed_edges = sum(len(v) for v in adj.values())
    avg_degree = directed_edges / NUM_CELLS
    diameters = {
        "isolated": None,
        "von_neumann": 4.0,
        "hub_spoke": 2.0,
        "dense": 1.0,
    }
    return {
        "directed_edges": directed_edges,
        "avg_degree": round(avg_degree, 3),
        "diameter": diameters[topology],
    }


def pack_multistream_batch(
    tokenizer,
    shared_prefix: str,
    cell_prompts: List[str],
    topology: str,
    sync_rope: bool = True,
    cross_cell_bias: float = 0.0,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, torch.Tensor | List[int] | int]:
    """Pack prefix + 9 cell prompts into a single sequence with custom 4D attention mask.

    Returns dict containing:
      - input_ids: [1, T]
      - position_ids: [1, T]
      - attention_mask_4d: [1, 1, T, T] additive float mask (0.0 or cross_cell_bias or -inf)
      - readout_positions: List[int] of length 9 (index of final non-pad token in each cell)
      - cell_spans: List[Tuple[int, int]] (start, valid_end) for each cell
      - prefix_len: int
      - cell_len: int
      - total_valid_tokens: int
    """
    assert len(cell_prompts) == NUM_CELLS
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    prefix_ids = tokenizer.encode(shared_prefix, add_special_tokens=True)
    cell_id_lists = [tokenizer.encode(p, add_special_tokens=False) for p in cell_prompts]
    prefix_len = len(prefix_ids)
    cell_len = max(len(c) for c in cell_id_lists)
    total_len = prefix_len + NUM_CELLS * cell_len

    # Build packed input_ids and valid token mask
    input_ids = list(prefix_ids)
    valid_mask = [True] * prefix_len
    readout_positions: List[int] = []
    cell_spans: List[Tuple[int, int]] = []

    for c_idx, c_ids in enumerate(cell_id_lists):
        start = prefix_len + c_idx * cell_len
        valid_len = len(c_ids)
        pad_len = cell_len - valid_len
        input_ids.extend(c_ids)
        input_ids.extend([pad_id] * pad_len)
        valid_mask.extend([True] * valid_len)
        valid_mask.extend([False] * pad_len)
        readout_positions.append(start + valid_len - 1)
        cell_spans.append((start, start + valid_len))

    # Position IDs: synchronized parallel RoPE vs naive sequential RoPE
    if sync_rope:
        pos_ids = list(range(prefix_len))
        for _ in range(NUM_CELLS):
            pos_ids.extend(range(prefix_len, prefix_len + cell_len))
    else:
        pos_ids = list(range(total_len))

    # Build 4D additive attention mask [1, 1, T, T]
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((total_len, total_len), neg_inf, dtype=dtype)

    # 1. Prefix causal self-attention
    prefix_tril = torch.tril(torch.ones((prefix_len, prefix_len), dtype=torch.bool))
    mask[:prefix_len, :prefix_len] = torch.where(prefix_tril, torch.tensor(0.0, dtype=dtype), neg_inf)

    # 2. Cell -> Prefix + Cell -> Self + Cell -> Neighbor
    adj = build_adjacency(topology)
    valid_tensor = torch.tensor(valid_mask, dtype=torch.bool)

    for c_idx in range(NUM_CELLS):
        s_i = prefix_len + c_idx * cell_len
        e_i = s_i + cell_len
        valid_i = cell_spans[c_idx][1] - s_i

        # Attend to full shared prefix
        mask[s_i:e_i, :prefix_len] = 0.0

        # Causal self-attention within cell c_idx (only over valid tokens)
        self_tril = torch.tril(torch.ones((cell_len, cell_len), dtype=torch.bool))
        # Mask out pad keys inside self
        self_valid_k = torch.arange(cell_len) < valid_i
        self_allow = self_tril & self_valid_k.unsqueeze(0)
        # Ensure pad query tokens still have at least self-diagonal to avoid NaN softmax
        diag = torch.eye(cell_len, dtype=torch.bool)
        self_allow = self_allow | diag
        mask[s_i:e_i, s_i:e_i] = torch.where(self_allow, torch.tensor(0.0, dtype=dtype), neg_inf)

        # Cross-cell attention to neighbors in topology
        # Synchronous causal coupling: local token t in cell i can attend to valid tokens
        # in neighbor cell j up to local position t (and at readout, attends to all valid
        # tokens of neighbor j, enabling full clue + hidden-state exchange across layers).
        for nb_idx in adj[c_idx]:
            s_j = prefix_len + nb_idx * cell_len
            e_j = s_j + cell_len
            valid_j = cell_spans[nb_idx][1] - s_j
            nb_valid_k = torch.arange(cell_len) < valid_j
            # Causal up to local_i, EXCEPT the readout token (valid_i - 1) can see all valid_j tokens
            local_tril = torch.tril(torch.ones((cell_len, cell_len), dtype=torch.bool))
            if valid_i > 0:
                local_tril[valid_i - 1, :] = True
            nb_allow = local_tril & nb_valid_k.unsqueeze(0)
            # Do not let pad query tokens attend to neighbors
            nb_valid_q = torch.arange(cell_len) < valid_i
            nb_allow = nb_allow & nb_valid_q.unsqueeze(1)
            mask[s_i:e_i, s_j:e_j] = torch.where(
                nb_allow,
                torch.tensor(cross_cell_bias, dtype=dtype),
                neg_inf,
            )

    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "position_ids": torch.tensor([pos_ids], dtype=torch.long, device=device),
        "attention_mask_4d": mask.unsqueeze(0).unsqueeze(0).to(device=device, dtype=dtype),
        "readout_positions": readout_positions,
        "cell_spans": cell_spans,
        "prefix_len": prefix_len,
        "cell_len": cell_len,
        "total_len": total_len,
        "total_valid_tokens": int(valid_tensor.sum().item()),
    }
