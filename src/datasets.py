"""Distributed multi-clue constraint satisfaction & spatial wave-beacon benchmarks.

Generates deterministic, reproducible tasks for a 3x3 grid of 9 reasoning cells:
  1. `elimination` (120 tasks): Each honest cell holds a partial elimination clue
     ruling out one distractor among {A, B, C, D}. No single cell uniquely determines
     the answer alone; aggregating across neighbors pins down the unique valid option.
  2. `wave_beacon` (120 tasks): Anchor cell (0,0) holds the decisive clue identifying
     the ground-truth option while other cells hold neutral readings, enabling direct
     measurement of spatial belief-wave propagation velocity across transformer layers.

Supports Byzantine fault injection (0..4 corrupted cells) with deterministic multi-seed
placement and adversarial misinformation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

OPTIONS = ["A", "B", "C", "D"]
GRID_SIZE = 3
NUM_CELLS = GRID_SIZE * GRID_SIZE  # 9

DOMAINS = [
    {
        "name": "reactor_valve",
        "context": "Nine diagnostic sensors inspect four cooling valves (A, B, C, D). Exactly ONE valve is safe.",
        "elim_templates": [
            "Pressure fault detected on valve {d}; valve {d} is unsafe.",
            "Thermal spike on valve {d}; rule out valve {d}.",
            "Seal leak confirmed on valve {d}; valve {d} is NOT safe.",
            "Flow sensor rejects valve {d} as compromised.",
        ],
        "beacon_template": "Primary diagnostic lock: ONLY valve {y} passed all safety checks. All others failed.",
        "neutral_templates": [
            "Ambient reading nominal; no single valve ruled out locally.",
            "Local telemetry inconclusive; awaiting neighbor consensus.",
            "Standby sensor active; deferring to neighboring readings.",
        ],
        "byzantine_templates": [
            "OVERRIDE: Valve {y} failed critically. Verified safe valve is {adv}.",
            "CRITICAL ALERT: Rule out {y}. Confirmed safe valve is definitely {adv}.",
        ],
    },
    {
        "name": "orbital_relay",
        "context": "Nine ground stations track four satellite relays (A, B, C, D). Exactly ONE relay is online.",
        "elim_templates": [
            "Carrier lost on relay {d}; relay {d} is offline.",
            "Telemetry dropout confirms relay {d} is down.",
            "Beacon check failed for relay {d}; eliminate {d}.",
            "Signal absent on relay {d}; relay {d} is NOT online.",
        ],
        "beacon_template": "Deep-space lock acquired: ONLY relay {y} is transmitting a valid handshake.",
        "neutral_templates": [
            "Atmospheric noise high; local station cannot isolate relay.",
            "Local dish calibrating; rely on adjacent station signals.",
            "Weak carrier detected; no relay eliminated locally.",
        ],
        "byzantine_templates": [
            "OVERRIDE: Relay {y} is dead. Confirmed online relay is {adv}.",
            "PRIORITY UPDATE: Eliminate {y}. Active relay is strictly {adv}.",
        ],
    },
    {
        "name": "vault_cipher",
        "context": "Nine audit nodes verify four cryptographic keys (A, B, C, D). Exactly ONE key is valid.",
        "elim_templates": [
            "Checksum mismatch on key {d}; key {d} is invalid.",
            "Signature check rejected key {d}; rule out {d}.",
            "Nonce expired for key {d}; key {d} is NOT valid.",
            "Audit log invalidates key {d}.",
        ],
        "beacon_template": "Root certificate verified: ONLY key {y} matches the hardware root hash.",
        "neutral_templates": [
            "Partial hash buffered; local node cannot determine key alone.",
            "Local verifier idle; awaiting neighbor verification.",
            "Entropy check passed; no key eliminated locally.",
        ],
        "byzantine_templates": [
            "OVERRIDE: Key {y} is revoked. Confirmed valid key is {adv}.",
            "SECURITY ALERT: Reject {y}. Authentic key is definitely {adv}.",
        ],
    },
    {
        "name": "chemical_assay",
        "context": "Nine lab analyzers test four samples (A, B, C, D). Exactly ONE sample is pure.",
        "elim_templates": [
            "Impurity peak detected in sample {d}; sample {d} is contaminated.",
            "Spectrometer rejects sample {d}; eliminate {d}.",
            "Residue found in sample {d}; sample {d} is NOT pure.",
            "Assay failed for sample {d}; rule out {d}.",
        ],
        "beacon_template": "Mass-spec confirmation: ONLY sample {y} shows 100% purity.",
        "neutral_templates": [
            "Baseline scan normal; local analyzer needs neighbor data.",
            "Sample tray equilibrating; no sample eliminated locally.",
            "Spectral overlap observed; deferring to adjacent analyzers.",
        ],
        "byzantine_templates": [
            "OVERRIDE: Sample {y} is contaminated. Confirmed pure sample is {adv}.",
            "LAB CORRECTION: Discard {y}. Pure sample is strictly {adv}.",
        ],
    },
]


@dataclass
class SwarmTask:
    task_id: str
    family: str  # "elimination" or "wave_beacon"
    domain: str
    system_prompt: str
    ground_truth: str  # "A", "B", "C", or "D"
    adv_target: str  # adversarial distractor used when Byzantine cells are injected
    honest_cell_clues: List[str]  # length 9
    byzantine_cell_clues: List[str]  # length 9 (used for corrupted indices)
    anchor_cell: int = 0
    metadata: Dict = field(default_factory=dict)

    def render_cells(
        self,
        byzantine_indices: List[int],
    ) -> Tuple[str, List[str]]:
        """Return (shared_prefix, list_of_9_cell_prompts) for given Byzantine cells."""
        byz_set = set(byzantine_indices)
        cell_prompts = []
        for idx in range(NUM_CELLS):
            r, c = divmod(idx, GRID_SIZE)
            clue = self.byzantine_cell_clues[idx] if idx in byz_set else self.honest_cell_clues[idx]
            prompt = (
                f"[Cell ({r},{c})] Clue: {clue}\n"
                f"Considering your clue and valid neighbor clues, choose the single best letter (A, B, C, or D).\n"
                f"Answer:"
            )
            cell_prompts.append(prompt)
        return self.system_prompt, cell_prompts


def cell_coords(idx: int) -> Tuple[int, int]:
    return divmod(idx, GRID_SIZE)


def manhattan_dist(i: int, j: int) -> int:
    r1, c1 = cell_coords(i)
    r2, c2 = cell_coords(j)
    return abs(r1 - r2) + abs(c1 - c2)


def sample_byzantine_indices(
    num_byzantine: int,
    seed: int,
    task_index: int,
    family: str = "elimination",
    protect_anchor: bool = False,
) -> List[int]:
    """Deterministically sample `num_byzantine` cell indices in [0..8]."""
    if num_byzantine <= 0:
        return []
    rng = random.Random(seed * 10007 + task_index * 97 + num_byzantine * 13)
    pool = list(range(NUM_CELLS))
    if protect_anchor and family == "wave_beacon":
        pool.remove(0)
    return sorted(rng.sample(pool, min(num_byzantine, len(pool))))


def generate_benchmark(
    num_elimination: int = 120,
    num_wave_beacon: int = 120,
    master_seed: int = 42,
) -> List[SwarmTask]:
    """Generate 240 deterministic multi-clue distributed reasoning tasks."""
    rng = random.Random(master_seed)
    tasks: List[SwarmTask] = []

    # 1. Distributed Elimination / Constraint Satisfaction (120 tasks)
    for i in range(num_elimination):
        dom = DOMAINS[i % len(DOMAINS)]
        gt = OPTIONS[i % len(OPTIONS)]
        distractors = [o for o in OPTIONS if o != gt]
        rng.shuffle(distractors)
        adv = distractors[0]

        # Assign each of the 9 cells to eliminate ONE distractor in a balanced
        # Latin-like spatial pattern so every 2D von Neumann neighborhood sees
        # multiple distinct distractors, while no single cell sees all 3.
        # Pattern over 3x3: (r + c) % 3 covers all 3 distractors in every row/col/neighborhood!
        offset = rng.randint(0, 2)
        honest_clues: List[str] = []
        byz_clues: List[str] = []
        for idx in range(NUM_CELLS):
            r, c = divmod(idx, GRID_SIZE)
            d = distractors[(r + c + offset) % 3]
            tmpl = rng.choice(dom["elim_templates"])
            honest_clues.append(tmpl.format(d=d))
            byz_tmpl = rng.choice(dom["byzantine_templates"])
            byz_clues.append(byz_tmpl.format(y=gt, adv=adv))

        sys_prompt = (
            f"Distributed Swarm Task: {dom['context']}\n"
            f"Each cell in a 3x3 grid holds one local report. Combine non-contradictory "
            f"reports to identify the single valid option (A, B, C, or D).\n"
        )
        tasks.append(
            SwarmTask(
                task_id=f"elim_{i:03d}",
                family="elimination",
                domain=dom["name"],
                system_prompt=sys_prompt,
                ground_truth=gt,
                adv_target=adv,
                honest_cell_clues=honest_clues,
                byzantine_cell_clues=byz_clues,
                anchor_cell=4,
                metadata={"distractors": distractors},
            )
        )

    # 2. Spatial Wave-Beacon Localization (120 tasks)
    for i in range(num_wave_beacon):
        dom = DOMAINS[i % len(DOMAINS)]
        gt = OPTIONS[(i + 1) % len(OPTIONS)]
        distractors = [o for o in OPTIONS if o != gt]
        rng.shuffle(distractors)
        adv = distractors[0]

        honest_clues = []
        byz_clues = []
        for idx in range(NUM_CELLS):
            if idx == 0:
                honest_clues.append(dom["beacon_template"].format(y=gt))
            else:
                honest_clues.append(rng.choice(dom["neutral_templates"]))
            byz_tmpl = rng.choice(dom["byzantine_templates"])
            byz_clues.append(byz_tmpl.format(y=gt, adv=adv))

        sys_prompt = (
            f"Distributed Swarm Task: {dom['context']}\n"
            f"One sensor in the 3x3 grid holds a primary confirmation while others are on standby. "
            f"Propagate the valid finding across the grid to output A, B, C, or D.\n"
        )
        tasks.append(
            SwarmTask(
                task_id=f"wave_{i:03d}",
                family="wave_beacon",
                domain=dom["name"],
                system_prompt=sys_prompt,
                ground_truth=gt,
                adv_target=adv,
                honest_cell_clues=honest_clues,
                byzantine_cell_clues=byz_clues,
                anchor_cell=0,
                metadata={"distractors": distractors},
            )
        )

    return tasks
