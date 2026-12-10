# Single-Transformer Cellular Automata: Multi-Stream Attention-Mask Swarms Inside One Forward Pass

**Can a $3 \times 3$ spatial grid of 9 reasoning agents run as a neural cellular automaton inside a _single forward pass_ of an unmodified open transformer?**

We pack a shared task prefix and 9 parallel agent streams into ONE sequence of `Qwen/Qwen2.5-3B-Instruct` (36 layers) governed by custom 4D block-causal attention masks and disjoint-offset RoPE, turning transformer depth into cellular-automaton time. Evaluated across **4,212 GPU runs** on NVIDIA A10G spanning 4 topologies (`2D von Neumann Lattice`, `Sparse Hub-and-Spoke`, `Dense All-to-All`, `Isolated`) plus a 2-round `Sequential Multi-Turn` baseline under Byzantine fault injection ($f \in \{0,\dots,4\}$ corrupted cells, 3 seeds).

- **Interactive 3D Blog (Three.js + Vercel):** [`blog/`](blog/) — features a live 60fps **3D Attention-Wave Lattice** ($3 \times 3 \times 36$ voxel cube) driven by real Qwen2.5-3B-Instruct activations & attention weights
- **Academic Paper (LaTeX + PDF):** [`paper/main.pdf`](paper/main.pdf) ([source](paper/main.tex))
- **Raw Executed GPU Data:** [`results/`](results/) (`byzantine_sweep.csv`, `summary.json`, `threejs_traces.json`, `wave_propagation.json`, `ablations.json`)

---

## Headline Results (`Qwen/Qwen2.5-3B-Instruct`, NVIDIA A10G)

| Topology / Method | Forward Passes | Directed Edges | Latency / Task | Tokens / Task | KV Cache (MB) | Clean ($f=0/9$) | $f=1/9$ Byz | $f=2/9$ Byz | $f=3/9$ Byz | Resilience AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2D von Neumann Lattice (4-nb)** | **1** | 24 | **80.8 ms** | **477** | **17.4** | **97.5%** | **60.1%** | 20.2% | 7.4% | **37.5%** |
| Sparse Hub-and-Spoke | 1 | 16 | 79.9 ms | 477 | 17.4 | 56.8% | 47.3% | 21.0% | 5.8% | 26.2% |
| Dense All-to-All | 1 | 72 | 83.3 ms | 477 | 17.4 | 72.8% | 23.9% | 10.7% | 3.3% | 22.6% |
| Isolated Cells (No Coupling) | 1 | 0 | 80.2 ms | 477 | 17.4 | 18.5% | 18.5% | 14.8% | 5.4% | 11.6% |
| *Sequential Multi-Turn (2-Round)* | *18* | *24* | *4,372.1 ms* | *2,575* | *90.5* | *63.3%* | *55.0%* | *53.3%* | *15.0%* | *39.3%* |

### Key Scientific Findings
1. **Local 2D Coupling Beats Dense & Sequential at Zero-Shot Consensus:** At $f=0$, **2D von Neumann reaches 97.5%** majority consensus vs. 72.8% Dense ($+24.7\text{pp}$, McNemar $p = 1.1\times 10^{-5}$), 63.3% Sequential Multi-Turn, and 18.5% Isolated. At $f=1/9$ Byzantine corruption, **2D von Neumann holds 60.1%** while **Dense collapses to 23.9%** ($+36.2\text{pp}$, $p < 10^{-6}$).
2. **54.1× Faster, 5.4× Fewer Tokens, 5.2× Smaller KV Cache:** Single-forward-pass packing executes all 9 agents in **80.8 ms** (477 tokens, 17.4 MB KV) vs. **4,372.1 ms** (2,575 tokens, 90.5 MB KV) for sequential 2-round message passing, while using **3× fewer cross-cell edges** than Dense All-to-All.
3. **Stepped Spatial Belief Waves Inside One Pass:** Logit Lens probing across all 36 layers on 60 wave-beacon tasks reveals stepped propagation across Manhattan distances $d = 0 \to 1 \to 2$ at **2.00 hops/layer** ($R^2 = 0.75$) in 2D von Neumann, versus instantaneous global coupling in Dense (which also drives immediate Byzantine contagion: 54% $\to$ 88% honest-cell capture).
4. **RoPE Phase Collision & Attention Damping:** Sharing identical `position_ids` across parallel streams causes $\Delta p = 0$ self/neighbor phase collision that drops clean 2D von Neumann accuracy from **100.0% $\to$ 40.0%** (and Dense from **80.0% $\to$ 25.0%**). Disjoint stream position offsets resolve collision zero-shot; adding cross-cell bias $\beta = -1.0$ **more than doubles** $f=2/9$ consensus (**17.5% $\to$ 37.5%**).
5. **Single Point of Failure in Hub-and-Spoke:** Corrupting the center hub cell `(1,1)` collapses Hub-and-Spoke to **5.0%**, whereas 2D von Neumann maintains **47.5%** (**9.5× higher**).

---

## Publication Figures

### 1. Byzantine Consensus & Contagion Dynamics
![Byzantine Consensus](figures/fig1_byzantine_consensus.png)

### 2. Spatial Belief-Wave Propagation Across 36 Transformer Layers
![Spatial Belief Waves](figures/fig2_layer_belief_waves.png)

### 3. Information-Theoretic Entropy Collapse & Percolation Transitions
![Entropy and Percolation](figures/fig3_entropy_and_percolation.png)

### 4. Compute, Token & KV-Cache Pareto Frontier
![Efficiency Pareto](figures/fig4_efficiency_pareto.png)

### 5. Mechanistic Ablations (RoPE Collision, Cross-Cell Bias $\beta$, Targeted Hub Attack)
![Mechanistic Ablations](figures/fig5_ablations_and_attention.png)

---

## Reproduce

```bash
# 1. Run GPU experiments on Modal (NVIDIA A10G)
pip install -r requirements.txt
modal run modal_run.py

# 2. Compute statistics, bootstrap CIs, hypothesis tests & export blog JSON
python3 src/metrics.py

# 3. Regenerate all 5 publication figures (300 DPI PNG + vector SVG)
python3 src/make_figures.py

# 4. Compile LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

# 5. Run or build the interactive Three.js research blog
cd ../blog && npm install && npm run build
```

## Repository Structure

```
multistream-cellular-swarm/
├── README.md                 # Overview, headline table, embedded figures & repro steps
├── vercel.json               # Root Vercel config building blog/
├── requirements.txt          # Python dependencies
├── modal_run.py              # Modal A10G GPU entrypoint
├── src/
│   ├── datasets.py           # 240 distributed elimination & wave-beacon tasks + Byzantine injection
│   ├── masks.py              # Custom 4D attention masks & RoPE offset packing
│   ├── experiment.py         # Single-pass runner, 36-layer Logit Lens, attention flow & sequential baseline
│   ├── metrics.py            # Bootstrap CIs, McNemar/t-tests, wave velocity & percolation analysis
│   └── make_figures.py       # 5 publication figures (PNG 300 DPI + SVG)
├── results/                  # Raw CSV/JSON GPU experiment outputs
├── figures/                  # High-resolution PNG & SVG figures
├── paper/                    # main.tex, references.bib, compiled main.pdf
└── blog/                     # Vite + React + Tailwind + Three.js 3D Attention-Wave Lattice
```
