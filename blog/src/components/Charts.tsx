import React, { useState } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  ReferenceLine,
} from "recharts";

interface Props {
  summary: any;
  layerDynamics: any;
  wavePropagation: any;
}

const TOPO_COLORS: Record<string, string> = {
  von_neumann: "#38bdf8",
  hub_spoke: "#f59e0b",
  dense: "#f97316",
  isolated: "#94a3b8",
  sequential: "#10b981",
};

export const ResearchCharts: React.FC<Props> = ({
  summary,
  layerDynamics,
  wavePropagation,
}) => {
  const [waveTopo, setWaveTopo] = useState<string>("von_neumann");
  const [entropyByz, setEntropyByz] = useState<number>(0);

  // 1. Byzantine Sweep Data
  const byzData = [0, 1, 2, 3, 4].map((f) => {
    const sw = summary.sweep_summary;
    const seqByz = summary.efficiency.sequential_multiturn.byzantine_accuracy;
    return {
      label: `${f}/9 (${Math.round((f / 9) * 100)}%)`,
      von_neumann: +(sw.von_neumann[String(f)].majority_acc * 100).toFixed(1),
      hub_spoke: +(sw.hub_spoke[String(f)].majority_acc * 100).toFixed(1),
      dense: +(sw.dense[String(f)].majority_acc * 100).toFixed(1),
      isolated: +(sw.isolated[String(f)].majority_acc * 100).toFixed(1),
      sequential: +(seqByz[String(f)].majority_accuracy * 100).toFixed(1),
      vn_adv: +(sw.von_neumann[String(f)].adv_capture_rate * 100).toFixed(1),
      hub_adv: +(sw.hub_spoke[String(f)].adv_capture_rate * 100).toFixed(1),
      dense_adv: +(sw.dense[String(f)].adv_capture_rate * 100).toFixed(1),
      iso_adv: +(sw.isolated[String(f)].adv_capture_rate * 100).toFixed(1),
    };
  });

  // 2. Spatial Wave-Propagation Data by Manhattan Distance d=0..4
  const numLayers = summary.config.num_layers || 36;
  const waveEntry = wavePropagation[`${waveTopo}_f0`];
  const waveData = Array.from({ length: numLayers }).map((_, idx) => ({
    layer: idx + 1,
    d0: +((waveEntry?.prob_by_distance["0"]?.[idx] ?? 0) * 100).toFixed(1),
    d1: +((waveEntry?.prob_by_distance["1"]?.[idx] ?? 0) * 100).toFixed(1),
    d2: +((waveEntry?.prob_by_distance["2"]?.[idx] ?? 0) * 100).toFixed(1),
    d3: +((waveEntry?.prob_by_distance["3"]?.[idx] ?? 0) * 100).toFixed(1),
    d4: +((waveEntry?.prob_by_distance["4"]?.[idx] ?? 0) * 100).toFixed(1),
  }));

  // 3. Layer-wise Shannon Entropy Data
  const entropyData = Array.from({ length: numLayers }).map((_, idx) => ({
    layer: idx + 1,
    von_neumann: +(layerDynamics[`von_neumann_f${entropyByz}`]?.layer_entropy_bits?.[idx] ?? 0).toFixed(3),
    hub_spoke: +(layerDynamics[`hub_spoke_f${entropyByz}`]?.layer_entropy_bits?.[idx] ?? 0).toFixed(3),
    dense: +(layerDynamics[`dense_f${entropyByz}`]?.layer_entropy_bits?.[idx] ?? 0).toFixed(3),
    isolated: +(layerDynamics[`isolated_f${entropyByz}`]?.layer_entropy_bits?.[idx] ?? 0).toFixed(3),
  }));

  // 4. Efficiency Bar Data
  const eff = summary.efficiency;
  const effData = [
    {
      name: "2D von Neumann",
      latency: eff.von_neumann.mean_latency_ms,
      tokens: eff.von_neumann.mean_tokens_processed,
      kv: eff.von_neumann.mean_kv_mb,
    },
    {
      name: "Hub-Spoke",
      latency: eff.hub_spoke.mean_latency_ms,
      tokens: eff.hub_spoke.mean_tokens_processed,
      kv: eff.hub_spoke.mean_kv_mb,
    },
    {
      name: "Dense",
      latency: eff.dense.mean_latency_ms,
      tokens: eff.dense.mean_tokens_processed,
      kv: eff.dense.mean_kv_mb,
    },
    {
      name: "Sequential (18x)",
      latency: eff.sequential_multiturn.mean_latency_ms,
      tokens: eff.sequential_multiturn.mean_tokens_processed,
      kv: eff.sequential_multiturn.mean_kv_mb,
    },
  ];

  const tooltipStyle = {
    backgroundColor: "#0f172a",
    border: "1px solid #334155",
    borderRadius: "10px",
    fontSize: "12px",
    color: "#e2e8f0",
  };

  return (
    <div className="space-y-8">
      {/* Row 1: Byzantine Consensus + Adversarial Capture */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-5">
          <h3 className="text-sm font-semibold text-white mb-1">
            Swarm Majority Consensus Accuracy vs. Byzantine Fraction
          </h3>
          <p className="text-xs text-slate-400 mb-4">
            Real GPU evaluation across {summary.config.n_elim_tasks} distributed elimination tasks × 3 seeds
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={byzData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} stroke="#94a3b8" tick={{ fontSize: 11 }} unit="%" />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <ReferenceLine y={25} stroke="#475569" strokeDasharray="4 4" />
                <Line type="monotone" dataKey="von_neumann" name="2D von Neumann" stroke={TOPO_COLORS.von_neumann} strokeWidth={3} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="hub_spoke" name="Hub-and-Spoke" stroke={TOPO_COLORS.hub_spoke} strokeWidth={2} dot={{ r: 3.5 }} />
                <Line type="monotone" dataKey="dense" name="Dense All-to-All" stroke={TOPO_COLORS.dense} strokeWidth={2} dot={{ r: 3.5 }} />
                <Line type="monotone" dataKey="isolated" name="Isolated" stroke={TOPO_COLORS.isolated} strokeWidth={2} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="sequential" name="Sequential 2-Round" stroke={TOPO_COLORS.sequential} strokeWidth={2} strokeDasharray="5 4" dot={{ r: 3.5 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-5">
          <h3 className="text-sm font-semibold text-white mb-1">
            Byzantine Contagion: Honest Cells Captured by Adversarial Target
          </h3>
          <p className="text-xs text-slate-400 mb-4">
            Fraction of honest cells flipped to the fabricated adversarial option (lower is better)
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={byzData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} stroke="#94a3b8" tick={{ fontSize: 11 }} unit="%" />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="vn_adv" name="2D von Neumann" stroke={TOPO_COLORS.von_neumann} strokeWidth={3} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="hub_adv" name="Hub-and-Spoke" stroke={TOPO_COLORS.hub_spoke} strokeWidth={2} dot={{ r: 3.5 }} />
                <Line type="monotone" dataKey="dense_adv" name="Dense All-to-All" stroke={TOPO_COLORS.dense} strokeWidth={2} dot={{ r: 3.5 }} />
                <Line type="monotone" dataKey="iso_adv" name="Isolated" stroke={TOPO_COLORS.isolated} strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 2: Spatial Belief-Wave Propagation + Layer-Wise Shannon Entropy */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Belief-Wave Propagation by Manhattan Distance (d = 0..4)
              </h3>
              <p className="text-xs text-slate-400">
                Mean ground-truth belief P(y*) across 36 layers on {summary.config.n_wave_tasks} wave-beacon tasks
              </p>
            </div>
            <div className="flex gap-1">
              {["von_neumann", "dense", "hub_spoke", "isolated"].map((t) => (
                <button
                  key={t}
                  onClick={() => setWaveTopo(t)}
                  className={`px-2 py-1 rounded text-[10px] font-mono border transition ${
                    waveTopo === t
                      ? "bg-sky-500/20 border-sky-400/60 text-sky-200"
                      : "bg-slate-900 border-slate-800 text-slate-400"
                  }`}
                >
                  {t === "von_neumann" ? "VN" : t === "hub_spoke" ? "Hub" : t === "dense" ? "Dense" : "Iso"}
                </button>
              ))}
            </div>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={waveData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="layer" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} stroke="#94a3b8" tick={{ fontSize: 11 }} unit="%" />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="d0" name="d=0 Anchor" stroke="#e2e8f0" strokeWidth={2.5} dot={false} />
                <Line type="monotone" dataKey="d1" name="d=1 (1-hop)" stroke="#38bdf8" strokeWidth={2.2} dot={false} />
                <Line type="monotone" dataKey="d2" name="d=2 (2-hop)" stroke="#10b981" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="d3" name="d=3 (3-hop)" stroke="#f59e0b" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="d4" name="d=4 Corner" stroke="#f43f5e" strokeWidth={2.2} strokeDasharray="4 3" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Layer-Wise Shannon Entropy Collapse (bits)
              </h3>
              <p className="text-xs text-slate-400">
                Information compression across transformer depth (max 2.0 bits over 4 options)
              </p>
            </div>
            <div className="flex gap-1">
              {[0, 1, 2, 3, 4].map((f) => (
                <button
                  key={f}
                  onClick={() => setEntropyByz(f)}
                  className={`px-2 py-1 rounded text-[10px] font-mono border transition ${
                    entropyByz === f
                      ? "bg-amber-500/20 border-amber-400/60 text-amber-200"
                      : "bg-slate-900 border-slate-800 text-slate-400"
                  }`}
                >
                  f={f}
                </button>
              ))}
            </div>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={entropyData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="layer" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 2.1]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <ReferenceLine y={2.0} stroke="#475569" strokeDasharray="4 4" />
                <Line type="monotone" dataKey="von_neumann" name="2D von Neumann" stroke={TOPO_COLORS.von_neumann} strokeWidth={2.6} dot={false} />
                <Line type="monotone" dataKey="hub_spoke" name="Hub-and-Spoke" stroke={TOPO_COLORS.hub_spoke} strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="dense" name="Dense All-to-All" stroke={TOPO_COLORS.dense} strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="isolated" name="Isolated" stroke={TOPO_COLORS.isolated} strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 3: Efficiency Comparison */}
      <div className="rounded-2xl border border-slate-800 bg-[#0b1222] p-5">
        <h3 className="text-sm font-semibold text-white mb-1">
          Token &amp; KV-Cache Footprint: Single Forward Pass vs. Sequential Multi-Turn
        </h3>
        <p className="text-xs text-slate-400 mb-4">
          Measured on NVIDIA A10G (Qwen2.5-3B-Instruct, bfloat16): {summary.efficiency_ratios.token_reduction_vs_sequential}× fewer tokens,{" "}
          {summary.efficiency_ratios.kv_reduction_vs_sequential}× smaller KV cache, and{" "}
          {summary.efficiency_ratios.speedup_vs_sequential}× faster wall-clock latency
        </p>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={effData} margin={{ top: 8, right: 20, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 11 }} />
              <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={tooltipStyle} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="tokens" name="Tokens Processed / Task" fill="#38bdf8" radius={[6, 6, 0, 0]} />
              <Bar dataKey="latency" name="Wall-Clock Latency (ms)" fill="#f59e0b" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
