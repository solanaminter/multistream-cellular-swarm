import React, { useMemo, useState } from "react";
import experimentData from "./data/experimentData.json";
import { AttentionWaveLattice3D, ThreeJSTraces } from "./components/AttentionWaveLattice3D";
import { ResearchCharts } from "./components/Charts";
import {
  Cpu,
  FileText,
  Github,
  Layers,
  ShieldCheck,
  Zap,
  ArrowUpDown,
  GitBranch,
  AlertTriangle,
} from "lucide-react";

const data: any = experimentData;

const TOPO_NAMES: Record<string, string> = {
  von_neumann: "2D von Neumann Lattice",
  hub_spoke: "Sparse Hub-and-Spoke",
  dense: "Dense All-to-All",
  isolated: "Isolated Cells",
};

export default function App() {
  const { summary, layer_dynamics, wave_propagation, threejs_traces } = data;
  const [sortField, setSortField] = useState<"auc" | "f0" | "f2" | "f4">("auc");
  const [sortAsc, setSortAsc] = useState<boolean>(false);

  const vnF0 = (summary.sweep_summary.von_neumann["0"].majority_acc * 100).toFixed(1);
  const vnF2 = (summary.sweep_summary.von_neumann["2"].majority_acc * 100).toFixed(1);
  const denseF2 = (summary.sweep_summary.dense["2"].majority_acc * 100).toFixed(1);
  const isoF0 = (summary.sweep_summary.isolated["0"].majority_acc * 100).toFixed(1);
  const vnAuc = (summary.percolation.von_neumann.mean_resilience_auc * 100).toFixed(1);
  const denseAuc = (summary.percolation.dense.mean_resilience_auc * 100).toFixed(1);
  const hubAuc = (summary.percolation.hub_spoke.mean_resilience_auc * 100).toFixed(1);
  const speedup = summary.efficiency_ratios.speedup_vs_sequential;
  const tokRed = summary.efficiency_ratios.token_reduction_vs_sequential;
  const kvRed = summary.efficiency_ratios.kv_reduction_vs_sequential;
  const vnLat = summary.efficiency.von_neumann.mean_latency_ms;
  const seqLat = summary.efficiency.sequential_multiturn.mean_latency_ms;

  const tableRows = useMemo(() => {
    const seqByz = summary.efficiency.sequential_multiturn.byzantine_accuracy;
    const seqAuc =
      ([0, 1, 2, 3, 4].reduce((acc, f) => acc + seqByz[String(f)].majority_accuracy, 0) / 5) * 100;

    const base = ["von_neumann", "hub_spoke", "dense", "isolated"].map((t) => ({
      id: t,
      name: TOPO_NAMES[t],
      edges: summary.efficiency[t].topology_stats.directed_edges,
      passes: 1,
      latency: summary.efficiency[t].mean_latency_ms,
      tokens: summary.efficiency[t].mean_tokens_processed,
      f0: +(summary.sweep_summary[t]["0"].majority_acc * 100).toFixed(1),
      f1: +(summary.sweep_summary[t]["1"].majority_acc * 100).toFixed(1),
      f2: +(summary.sweep_summary[t]["2"].majority_acc * 100).toFixed(1),
      f3: +(summary.sweep_summary[t]["3"].majority_acc * 100).toFixed(1),
      f4: +(summary.sweep_summary[t]["4"].majority_acc * 100).toFixed(1),
      auc: +(summary.percolation[t].mean_resilience_auc * 100).toFixed(1),
    }));

    base.push({
      id: "sequential",
      name: "Sequential Multi-Turn (2-Round)",
      edges: 24,
      passes: 18,
      latency: summary.efficiency.sequential_multiturn.mean_latency_ms,
      tokens: summary.efficiency.sequential_multiturn.mean_tokens_processed,
      f0: +(seqByz["0"].majority_accuracy * 100).toFixed(1),
      f1: +(seqByz["1"].majority_accuracy * 100).toFixed(1),
      f2: +(seqByz["2"].majority_accuracy * 100).toFixed(1),
      f3: +(seqByz["3"].majority_accuracy * 100).toFixed(1),
      f4: +(seqByz["4"].majority_accuracy * 100).toFixed(1),
      auc: +seqAuc.toFixed(1),
    });

    return base.sort((a, b) => (sortAsc ? a[sortField] - b[sortField] : b[sortField] - a[sortField]));
  }, [summary, sortField, sortAsc]);

  const toggleSort = (field: "auc" | "f0" | "f2" | "f4") => {
    if (sortField === field) setSortAsc(!sortAsc);
    else {
      setSortField(field);
      setSortAsc(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100">
      {/* Top Navigation */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#070b14]/85 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-5 py-3.5 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-sky-400 to-emerald-400 flex items-center justify-center text-slate-950 font-black text-xs">
              3×3
            </div>
            <span className="font-mono text-xs uppercase tracking-widest text-slate-300">
              Single-Transformer Cellular Automata
            </span>
          </div>
          <nav className="hidden md:flex items-center gap-6 text-xs text-slate-400">
            <a href="#lattice" className="hover:text-sky-300 transition">3D Lattice</a>
            <a href="#findings" className="hover:text-sky-300 transition">Findings</a>
            <a href="#charts" className="hover:text-sky-300 transition">Charts</a>
            <a href="#method" className="hover:text-sky-300 transition">Method</a>
            <a href="#ablations" className="hover:text-sky-300 transition">Ablations</a>
          </nav>
          <div className="flex items-center gap-2">
            <a
              href="https://github.com/solanaminter/multistream-cellular-swarm/blob/main/paper/main.pdf"
              target="_blank"
              rel="noreferrer"
              className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700/80 hover:border-sky-400/60 text-xs font-medium text-slate-200 flex items-center gap-1.5 transition"
            >
              <FileText className="w-3.5 h-3.5 text-sky-400" />
              Paper PDF
            </a>
            <a
              href="https://github.com/solanaminter/multistream-cellular-swarm"
              target="_blank"
              rel="noreferrer"
              className="px-3 py-1.5 rounded-lg bg-sky-500/15 border border-sky-400/50 hover:bg-sky-500/25 text-xs font-medium text-sky-200 flex items-center gap-1.5 transition"
            >
              <Github className="w-3.5 h-3.5" />
              Code
            </a>
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-5 py-12 space-y-16">
        {/* Hero Section */}
        <section className="space-y-6">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-sky-500/10 border border-sky-400/30 text-sky-300 text-xs font-mono">
            <Cpu className="w-3.5 h-3.5" />
            <span>{summary.config.model_name} · {summary.config.num_layers} Layers · Single Forward Pass · Modal A10G</span>
          </div>

          <h1 className="text-4xl sm:text-5xl lg:text-6xl font-extrabold tracking-tight text-white leading-[1.08]">
            Single-Transformer{" "}
            <span className="bg-gradient-to-r from-sky-400 via-cyan-300 to-emerald-400 bg-clip-text text-transparent">
              Cellular Automata
            </span>
          </h1>

          <p className="font-serif-editorial text-xl sm:text-2xl text-slate-300 max-w-4xl leading-relaxed">
            Packing a 3×3 spatial grid of 9 reasoning agents into{" "}
            <span className="text-white font-semibold">one single forward pass</span> via custom 4D
            block-causal attention masks and disjoint-offset RoPE turns transformer depth into
            cellular-automaton time—propagating belief waves across layers with{" "}
            <span className="text-sky-300 font-semibold">{tokRed}× lower token overhead</span> and{" "}
            <span className="text-emerald-300 font-semibold">{speedup}× lower latency</span> than
            sequential multi-agent message passing.
          </p>

          {/* Headline KPI Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 pt-2">
            <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-4">
              <div className="flex items-center gap-2 text-xs font-mono text-sky-400 mb-1">
                <Zap className="w-3.5 h-3.5" />
                Single-Pass Speedup
              </div>
              <div className="text-3xl font-extrabold text-white font-mono">{speedup}×</div>
              <div className="text-xs text-slate-400 mt-1">
                {vnLat} ms vs {seqLat} ms sequential
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-4">
              <div className="flex items-center gap-2 text-xs font-mono text-emerald-400 mb-1">
                <Layers className="w-3.5 h-3.5" />
                Token &amp; KV Reduction
              </div>
              <div className="text-3xl font-extrabold text-white font-mono">
                {tokRed}× / {kvRed}×
              </div>
              <div className="text-xs text-slate-400 mt-1">
                Shared prefix + 0 decode tokens
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-4">
              <div className="flex items-center gap-2 text-xs font-mono text-cyan-400 mb-1">
                <ShieldCheck className="w-3.5 h-3.5" />
                Clean Consensus (f=0)
              </div>
              <div className="text-3xl font-extrabold text-white font-mono">{vnF0}%</div>
              <div className="text-xs text-slate-400 mt-1">
                2D von Neumann vs {isoF0}% Isolated
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-4">
              <div className="flex items-center gap-2 text-xs font-mono text-amber-400 mb-1">
                <GitBranch className="w-3.5 h-3.5" />
                Byzantine Resilience AUC
              </div>
              <div className="text-3xl font-extrabold text-white font-mono">{vnAuc}%</div>
              <div className="text-xs text-slate-400 mt-1">
                VN ({vnAuc}%) vs Dense ({denseAuc}%) · Hub ({hubAuc}%)
              </div>
            </div>
          </div>
        </section>

        {/* Viral Centerpiece: Interactive Three.js 3D Attention-Wave Lattice */}
        <section id="lattice" className="space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
            <div>
              <h2 className="text-2xl font-bold text-white">
                Interactive 3D Attention-Wave Lattice
              </h2>
              <p className="text-sm text-slate-400 mt-1">
                Drag to orbit, scrub across all 36 transformer layers, switch attention-mask topologies,
                and inject Byzantine faults to watch real attention-weight beams and belief consensus
                waves ripple through the 3×3×36 neural lattice.
              </p>
            </div>
          </div>
          <AttentionWaveLattice3D traces={threejs_traces as ThreeJSTraces} />
        </section>

        {/* Key Results Table */}
        <section id="findings" className="space-y-5">
          <div>
            <h2 className="text-2xl font-bold text-white">
              Main Quantitative Results: Byzantine Fault Tolerance &amp; Efficiency
            </h2>
            <p className="text-sm text-slate-400 mt-1">
              Evaluated across {summary.config.n_elim_tasks} distributed constraint-satisfaction tasks ×{" "}
              {summary.config.seeds.length} seeds ({summary.config.n_elim_tasks * 13 * 4} single-pass
              evaluations + sequential 2-round message-passing baseline) on Qwen2.5-3B-Instruct. Click
              column headers to sort.
            </p>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-[#0b1222]">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 bg-slate-900/70 text-xs font-mono uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-3.5">Topology / Method</th>
                  <th className="px-3 py-3.5 text-right">Calls</th>
                  <th className="px-3 py-3.5 text-right">Edges</th>
                  <th className="px-3 py-3.5 text-right">Latency</th>
                  <th className="px-3 py-3.5 text-right">Tokens</th>
                  <th
                    className="px-3 py-3.5 text-right cursor-pointer hover:text-sky-300"
                    onClick={() => toggleSort("f0")}
                  >
                    f=0/9 <ArrowUpDown className="w-3 h-3 inline" />
                  </th>
                  <th className="px-3 py-3.5 text-right">f=1/9</th>
                  <th
                    className="px-3 py-3.5 text-right cursor-pointer hover:text-sky-300"
                    onClick={() => toggleSort("f2")}
                  >
                    f=2/9 <ArrowUpDown className="w-3 h-3 inline" />
                  </th>
                  <th className="px-3 py-3.5 text-right">f=3/9</th>
                  <th
                    className="px-3 py-3.5 text-right cursor-pointer hover:text-sky-300"
                    onClick={() => toggleSort("f4")}
                  >
                    f=4/9 <ArrowUpDown className="w-3 h-3 inline" />
                  </th>
                  <th
                    className="px-4 py-3.5 text-right cursor-pointer hover:text-sky-300"
                    onClick={() => toggleSort("auc")}
                  >
                    Resilience AUC <ArrowUpDown className="w-3 h-3 inline" />
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono text-xs">
                {tableRows.map((row) => (
                  <tr
                    key={row.id}
                    className={
                      row.id === "von_neumann"
                        ? "bg-sky-500/10 text-white font-semibold"
                        : "text-slate-300 hover:bg-slate-900/50"
                    }
                  >
                    <td className="px-4 py-3 font-sans text-sm font-medium">{row.name}</td>
                    <td className="px-3 py-3 text-right">{row.passes}</td>
                    <td className="px-3 py-3 text-right">{row.edges}</td>
                    <td className="px-3 py-3 text-right">{row.latency} ms</td>
                    <td className="px-3 py-3 text-right">{Math.round(row.tokens)}</td>
                    <td className="px-3 py-3 text-right text-emerald-300">{row.f0}%</td>
                    <td className="px-3 py-3 text-right">{row.f1}%</td>
                    <td className="px-3 py-3 text-right">{row.f2}%</td>
                    <td className="px-3 py-3 text-right">{row.f3}%</td>
                    <td className="px-3 py-3 text-right">{row.f4}%</td>
                    <td className="px-4 py-3 text-right text-sky-300 font-bold">{row.auc}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-400">
            At f=2/9 (22.2% Byzantine corruption), 2D von Neumann achieves{" "}
            <span className="text-sky-300 font-mono">{vnF2}%</span> majority consensus vs{" "}
            <span className="text-orange-300 font-mono">{denseF2}%</span> for Dense All-to-All
            (McNemar exact p ={" "}
            <span className="font-mono text-slate-200">
              {summary.stat_tests["2"].von_neumann_vs_dense.mcnemar_p}
            </span>
            ).
          </p>
        </section>

        {/* Interactive Charts */}
        <section id="charts" className="space-y-5">
          <div>
            <h2 className="text-2xl font-bold text-white">
              Interactive Experimental Telemetry
            </h2>
            <p className="text-sm text-slate-400 mt-1">
              Explore Byzantine consensus curves, honest-cell contagion, spatial belief-wave
              propagation across Manhattan distances d=0..4, and layer-wise Shannon entropy collapse.
            </p>
          </div>
          <ResearchCharts
            summary={summary}
            layerDynamics={layer_dynamics}
            wavePropagation={wave_propagation}
          />
        </section>

        {/* Methodology */}
        <section id="method" className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-6 space-y-3">
            <h2 className="text-xl font-bold text-white">
              How Multi-Stream Packing Works Inside One Forward Pass
            </h2>
            <p className="text-sm text-slate-300 leading-relaxed">
              Instead of running 9 independent LLM calls and exchanging natural-language strings
              across multiple sequential turns, we pack a shared system prefix{" "}
              <code className="text-sky-300">P</code> and 9 equal-length cell streams{" "}
              <code className="text-sky-300">C₀ … C₈</code> (arranged as a 3×3 spatial lattice) into
              a single sequence of length <code className="text-sky-300">T = L_P + 9·L_C</code>.
            </p>
            <ul className="text-sm text-slate-300 space-y-2 list-disc list-inside">
              <li>
                <strong className="text-white">Custom 4D Attention Mask:</strong> Each cell attends
                causally to <code className="text-sky-300">P</code>, causally to itself, and across
                streams strictly along the topology adjacency graph{" "}
                <code className="text-sky-300">E(G)</code> (0 edges for Isolated, 16 for Hub-Spoke,
                24 for 2D von Neumann, 72 for Dense All-to-All).
              </li>
              <li>
                <strong className="text-white">Disjoint-Offset RoPE (Avoiding Phase Collision):</strong>{" "}
                Each stream occupies its own disjoint RoPE position span{" "}
                <code className="text-sky-300">[L_P + c·L_C, L_P + (c+1)·L_C)</code>. Sharing
                identical position IDs across streams causes catastrophic RoPE phase collision
                (Δp = 0 between self and neighbor tokens), collapsing clean consensus from{" "}
                <span className="font-mono text-emerald-300">
                  {(summary.ablations.rope_alignment.von_neumann_sync0_f0.majority_accuracy * 100).toFixed(0)}%
                </span>{" "}
                down to{" "}
                <span className="font-mono text-rose-300">
                  {(summary.ablations.rope_alignment.von_neumann_sync1_f0.majority_accuracy * 100).toFixed(0)}%
                </span>
                .
              </li>
              <li>
                <strong className="text-white">Transformer Depth = Cellular Automaton Time:</strong>{" "}
                At layer ℓ, cell c aggregates layer-(ℓ−1) residual streams of its graph neighbors.
                Over 36 layers, local 1-hop attention composes into multi-hop belief waves across
                the 3×3 grid inside a single forward pass.
              </li>
            </ul>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-6 space-y-3">
            <h2 className="text-xl font-bold text-white">
              Publication Figures (300 DPI PNG &amp; Vector SVG)
            </h2>
            <p className="text-sm text-slate-400">
              All figures are generated directly from raw Modal GPU experiment outputs in{" "}
              <code className="text-sky-300">results/</code> and embedded in the LaTeX paper.
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
              {[
                { file: "fig1_byzantine_consensus.png", title: "Fig 1 · Byzantine Consensus & Contagion" },
                { file: "fig2_layer_belief_waves.png", title: "Fig 2 · Spatial Belief Waves (d=0..4)" },
                { file: "fig3_entropy_and_percolation.png", title: "Fig 3 · Entropy & Phase Transition" },
                { file: "fig4_efficiency_pareto.png", title: "Fig 4 · Speed-Accuracy Pareto" },
              ].map((fig) => (
                <a
                  key={fig.file}
                  href={`/figures/${fig.file}`}
                  target="_blank"
                  rel="noreferrer"
                  className="group rounded-xl border border-slate-800 bg-slate-950/70 overflow-hidden hover:border-sky-400/60 transition"
                >
                  <img
                    src={`/figures/${fig.file}`}
                    alt={fig.title}
                    className="w-full h-28 object-cover object-top bg-white group-hover:scale-[1.02] transition"
                  />
                  <div className="px-3 py-2 text-[11px] font-mono text-slate-300 truncate">
                    {fig.title}
                  </div>
                </a>
              ))}
            </div>
          </div>
        </section>

        {/* Ablations & Limitations */}
        <section id="ablations" className="space-y-5">
          <h2 className="text-2xl font-bold text-white">Mechanistic Ablations &amp; Limitations</h2>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-5 space-y-2">
              <div className="text-xs font-mono uppercase text-sky-400">Ablation 1 · RoPE Phase Collision</div>
              <h3 className="text-base font-semibold text-white">Disjoint-Offset vs. Shared-Position RoPE</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                Sharing identical position IDs across streams causes Δp=0 phase collision between
                self and neighbor tokens. On 2D von Neumann at f=0, disjoint-offset RoPE achieves{" "}
                <span className="font-mono text-emerald-300">
                  {(summary.ablations.rope_alignment.von_neumann_sync0_f0.majority_accuracy * 100).toFixed(1)}%
                </span>{" "}
                vs{" "}
                <span className="font-mono text-rose-300">
                  {(summary.ablations.rope_alignment.von_neumann_sync1_f0.majority_accuracy * 100).toFixed(1)}%
                </span>{" "}
                with shared-position RoPE; on Dense,{" "}
                <span className="font-mono text-emerald-300">
                  {(summary.ablations.rope_alignment.dense_sync0_f0.majority_accuracy * 100).toFixed(1)}%
                </span>{" "}
                vs{" "}
                <span className="font-mono text-rose-300">
                  {(summary.ablations.rope_alignment.dense_sync1_f0.majority_accuracy * 100).toFixed(1)}%
                </span>
                .
              </p>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-5 space-y-2">
              <div className="text-xs font-mono uppercase text-amber-400">Ablation 2 · Coupling Bias β</div>
              <h3 className="text-base font-semibold text-white">Damping Cross-Cell Attention</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                Applying an additive logit bias β ∈ &#123;0, −1, −2, −4&#125; on cross-cell edges
                directly modulates the trade-off between clean clue aggregation and Byzantine
                contagion resistance. At f=2, β=0 achieves{" "}
                <span className="font-mono text-sky-300">
                  {(summary.ablations.cross_cell_bias["beta_0.0_f2"].majority_accuracy * 100).toFixed(1)}%
                </span>
                , β=−1 achieves{" "}
                <span className="font-mono text-sky-300">
                  {(summary.ablations.cross_cell_bias["beta_-1.0_f2"].majority_accuracy * 100).toFixed(1)}%
                </span>
                , and β=−2 achieves{" "}
                <span className="font-mono text-sky-300">
                  {(summary.ablations.cross_cell_bias["beta_-2.0_f2"].majority_accuracy * 100).toFixed(1)}%
                </span>
                .
              </p>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-5 space-y-2">
              <div className="text-xs font-mono uppercase text-rose-400">Ablation 3 · Structural Vulnerability</div>
              <h3 className="text-base font-semibold text-white">Targeted Hub vs. Corner Attack</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                Corrupting the single center hub cell (1,1) drops Hub-and-Spoke consensus to{" "}
                <span className="font-mono text-rose-300">
                  {(summary.ablations.targeted_hub_attack.hub_spoke_hub_cell4_corrupted.majority_accuracy * 100).toFixed(1)}%
                </span>
                , whereas 2D von Neumann maintains{" "}
                <span className="font-mono text-emerald-300">
                  {(summary.ablations.targeted_hub_attack.von_neumann_hub_cell4_corrupted.majority_accuracy * 100).toFixed(1)}%
                </span>{" "}
                and Dense achieves{" "}
                <span className="font-mono text-amber-300">
                  {(summary.ablations.targeted_hub_attack.dense_hub_cell4_corrupted.majority_accuracy * 100).toFixed(1)}%
                </span>
                .
              </p>
            </div>
          </div>

          <div className="rounded-2xl border border-amber-500/20 bg-amber-950/15 p-5 flex gap-3.5 items-start">
            <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div className="text-xs text-slate-300 leading-relaxed space-y-1">
              <div className="font-semibold text-amber-200">Scope &amp; Limitations</div>
              <p>
                These experiments use an unmodified pretrained checkpoint ({summary.config.model_name})
                with zero fine-tuning for multi-stream attention masks. While zero-shot 4D masking
                already unlocks strong spatial belief propagation and dramatic efficiency gains,
                scaling to larger grids (e.g., 5×5 or 10×10) or open-ended multi-step chain-of-thought
                generation will benefit from lightweight LoRA adaptation on sparse cellular masks and
                custom FlexAttention / FlashAttention block-sparse kernels.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-800/80 py-8 mt-12 text-center text-xs text-slate-500 font-mono">
        Single-Transformer Cellular Automata · Reproducible PyTorch + Modal GPU Research Artifact ·{" "}
        <a
          href="https://github.com/solanaminter/multistream-cellular-swarm"
          className="text-sky-400 hover:underline"
          target="_blank"
          rel="noreferrer"
        >
          github.com/solanaminter/multistream-cellular-swarm
        </a>
      </footer>
    </div>
  );
}
