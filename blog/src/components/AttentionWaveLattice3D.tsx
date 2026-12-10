import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  Play,
  Pause,
  RotateCcw,
  ShieldAlert,
  Radio,
  Layers,
  Activity,
  Sparkles,
} from "lucide-react";

export interface TraceRun {
  topology: string;
  byzantine_cells: number[];
  majority_correct: number;
  honest_cell_accuracy: number;
  consensus_agreement: number;
  probs: number[][][]; // [36][9][4]
  entropy: number[][]; // [36][9]
  attention_flow: number[][][]; // [36][9][9]
}

export interface ScenarioData {
  task_id: string;
  family: string;
  domain: string;
  ground_truth: string;
  ground_truth_idx: number;
  adv_target: string;
  adv_target_idx: number;
  honest_clues: string[];
  byzantine_clues: string[];
  runs: Record<string, TraceRun>;
}

export interface ThreeJSTraces {
  model: string;
  num_layers: number;
  options: string[];
  grid_size: number;
  byzantine_presets: Record<string, number[]>;
  scenarios: Record<string, ScenarioData>;
}

interface Props {
  traces: ThreeJSTraces;
}

const TOPO_META: Record<string, { label: string; short: string; color: string; desc: string }> = {
  von_neumann: {
    label: "2D von Neumann Lattice",
    short: "Von Neumann",
    color: "#38bdf8",
    desc: "4-neighbor local coupling (24 directed edges, diameter 4)",
  },
  hub_spoke: {
    label: "Sparse Hub-and-Spoke",
    short: "Hub-Spoke",
    color: "#f59e0b",
    desc: "Center cell (1,1) relays to all 8 outer cells (16 edges, diameter 2)",
  },
  dense: {
    label: "Dense All-to-All",
    short: "Dense",
    color: "#f97316",
    desc: "Full cross-cell coupling across all 9 streams (72 edges, diameter 1)",
  },
  isolated: {
    label: "Isolated Cells",
    short: "Isolated",
    color: "#94a3b8",
    desc: "Zero cross-cell attention; independent parallel streams",
  },
};

const BYZ_LABELS: Record<string, string> = {
  "0": "0/9 Clean",
  "1": "1/9 Hub",
  "2": "2/9 Diagonal",
  "3": "3/9 Cluster",
  "4": "4/9 Heavy",
};

function beliefToColor(
  probs: number[],
  gtIdx: number,
  advIdx: number,
  isByz: boolean
): THREE.Color {
  if (isByz) {
    return new THREE.Color("#f43f5e"); // Vivid crimson for Byzantine source
  }
  const pGt = probs[gtIdx] ?? 0.25;
  const pAdv = probs[advIdx] ?? 0.25;
  if (pGt >= 0.5) {
    // Interpolate sky-blue -> bright emerald as confidence rises
    const t = Math.min(1, (pGt - 0.5) / 0.45);
    return new THREE.Color("#38bdf8").lerp(new THREE.Color("#10b981"), t);
  }
  if (pAdv >= 0.45) {
    const t = Math.min(1, (pAdv - 0.45) / 0.45);
    return new THREE.Color("#fb923c").lerp(new THREE.Color("#e11d48"), t);
  }
  // Uncertain / mixed belief
  const t = Math.min(1, Math.max(0, (pGt - 0.15) / 0.35));
  return new THREE.Color("#475569").lerp(new THREE.Color("#f59e0b"), t);
}

export const AttentionWaveLattice3D: React.FC<Props> = ({ traces }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);

  const [scenarioKey, setScenarioKey] = useState<string>("wave_beacon");
  const [topology, setTopology] = useState<string>("von_neumann");
  const [byzLevel, setByzLevel] = useState<string>("0");
  const [activeLayer, setActiveLayer] = useState<number>(28);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [autoRotate, setAutoRotate] = useState<boolean>(true);
  const [selectedCell, setSelectedCell] = useState<number>(4);

  const scenario = traces.scenarios[scenarioKey] ?? Object.values(traces.scenarios)[0];
  const runKey = `${topology}_f${byzLevel}`;
  const run: TraceRun | undefined = scenario?.runs[runKey];
  const numLayers = traces.num_layers || 36;

  // Refs so the Three.js animation loop reads fresh state without rebuilding the scene
  const stateRef = useRef({
    run,
    scenario,
    activeLayer,
    isPlaying,
    autoRotate,
    topology,
  });
  stateRef.current = { run, scenario, activeLayer, isPlaying, autoRotate, topology };

  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);

  // Playback timer
  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      setActiveLayer((prev) => (prev >= numLayers - 1 ? 0 : prev + 1));
    }, 260);
    return () => window.clearInterval(id);
  }, [isPlaying, numLayers]);

  // Main Three.js Scene setup
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 760;
    const height = container.clientHeight || 520;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#060a13");
    scene.fog = new THREE.FogExp2("#060a13", 0.022);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 120);
    camera.position.set(11.5, 9.2, 13.5);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.target.set(0, 0, 0);
    controls.minDistance = 6;
    controls.maxDistance = 30;
    controlsRef.current = controls;

    // Lighting
    const ambient = new THREE.AmbientLight("#cbd5e1", 0.7);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight("#38bdf8", 1.2);
    keyLight.position.set(10, 18, 12);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight("#f43f5e", 0.6);
    rimLight.position.set(-12, -6, -10);
    scene.add(rimLight);

    // Lattice geometry constants
    const CELL_SPACING = 2.4;
    const LAYER_SPACING = 0.34;
    const Y_OFFSET = -((numLayers - 1) * LAYER_SPACING) / 2;

    const cellPos = (layerIdx: number, cellIdx: number): THREE.Vector3 => {
      const r = Math.floor(cellIdx / 3);
      const c = cellIdx % 3;
      return new THREE.Vector3(
        (c - 1) * CELL_SPACING,
        Y_OFFSET + layerIdx * LAYER_SPACING,
        (r - 1) * CELL_SPACING
      );
    };

    // Subtle floor grid
    const gridHelper = new THREE.GridHelper(16, 16, "#1e293b", "#0f172a");
    gridHelper.position.y = Y_OFFSET - 0.9;
    scene.add(gridHelper);

    // Vertical stream pillars connecting the 9 agent streams across all 36 layers
    const pillarMat = new THREE.LineBasicMaterial({
      color: "#1e293b",
      transparent: true,
      opacity: 0.45,
    });
    for (let c = 0; c < 9; c++) {
      const p0 = cellPos(0, c);
      const p1 = cellPos(numLayers - 1, c);
      const geo = new THREE.BufferGeometry().setFromPoints([p0, p1]);
      scene.add(new THREE.Line(geo, pillarMat));
    }

    // 324 Instanced voxel nodes (36 layers x 9 cells)
    const totalInstances = numLayers * 9;
    const nodeGeo = new THREE.SphereGeometry(0.19, 18, 18);
    const nodeMat = new THREE.MeshStandardMaterial({
      roughness: 0.25,
      metalness: 0.15,
      emissive: new THREE.Color("#111827"),
      emissiveIntensity: 0.6,
    });
    const instancedNodes = new THREE.InstancedMesh(nodeGeo, nodeMat, totalInstances);
    instancedNodes.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(instancedNodes);

    // Active Layer holographic scanner frame
    const scannerGroup = new THREE.Group();
    const planeGeo = new THREE.PlaneGeometry(CELL_SPACING * 2.85, CELL_SPACING * 2.85);
    const planeMat = new THREE.MeshBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.08,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const planeMesh = new THREE.Mesh(planeGeo, planeMat);
    planeMesh.rotation.x = -Math.PI / 2;
    scannerGroup.add(planeMesh);

    const borderEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(CELL_SPACING * 2.85, 0.04, CELL_SPACING * 2.85));
    const borderMat = new THREE.LineBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.65,
    });
    scannerGroup.add(new THREE.LineSegments(borderEdges, borderMat));
    scene.add(scannerGroup);

    // Byzantine warning cages (up to 9, toggled visible for Byzantine cells at active layer)
    const byzCages: THREE.Mesh[] = [];
    const cageGeo = new THREE.IcosahedronGeometry(0.46, 0);
    const cageMat = new THREE.MeshBasicMaterial({
      color: "#fb7185",
      wireframe: true,
      transparent: true,
      opacity: 0.9,
    });
    for (let c = 0; c < 9; c++) {
      const m = new THREE.Mesh(cageGeo, cageMat);
      m.visible = false;
      scene.add(m);
      byzCages.push(m);
    }

    // Active-layer attention beams (pool of up to 72 directed edges)
    const MAX_BEAMS = 72;
    const beamMeshes: THREE.Mesh[] = [];
    const pulseMeshes: THREE.Mesh[] = [];
    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 8, 1, true);
    const pulseGeo = new THREE.SphereGeometry(0.09, 10, 10);

    for (let k = 0; k < MAX_BEAMS; k++) {
      const bMat = new THREE.MeshBasicMaterial({
        color: "#38bdf8",
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const bMesh = new THREE.Mesh(cylGeo, bMat);
      bMesh.visible = false;
      scene.add(bMesh);
      beamMeshes.push(bMesh);

      const pMat = new THREE.MeshBasicMaterial({
        color: "#e0f2fe",
        transparent: true,
        opacity: 0.9,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const pMesh = new THREE.Mesh(pulseGeo, pMat);
      pMesh.visible = false;
      scene.add(pMesh);
      pulseMeshes.push(pMesh);
    }

    // Subtle background star particles
    const starCount = 240;
    const starPositions = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      starPositions[i * 3] = (Math.random() - 0.5) * 48;
      starPositions[i * 3 + 1] = (Math.random() - 0.5) * 32;
      starPositions[i * 3 + 2] = (Math.random() - 0.5) * 48;
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPositions, 3));
    const starMat = new THREE.PointsMaterial({
      color: "#64748b",
      size: 0.08,
      transparent: true,
      opacity: 0.45,
    });
    scene.add(new THREE.Points(starGeo, starMat));

    const dummy = new THREE.Object3D();
    const tmpColor = new THREE.Color();
    const upVec = new THREE.Vector3(0, 1, 0);
    const dirVec = new THREE.Vector3();
    const midVec = new THREE.Vector3();
    const quat = new THREE.Quaternion();

    let animId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      const { run: curRun, scenario: curSc, activeLayer: curLayer, autoRotate: curRot } =
        stateRef.current;

      controls.autoRotate = curRot;
      controls.autoRotateSpeed = 0.75;
      controls.update();

      if (curRun && curSc) {
        const byzSet = new Set(curRun.byzantine_cells);
        const gtIdx = curSc.ground_truth_idx;
        const advIdx = curSc.adv_target_idx;

        // Move holographic scanner plane to active layer
        const targetY = Y_OFFSET + curLayer * LAYER_SPACING;
        scannerGroup.position.y += (targetY - scannerGroup.position.y) * 0.28;

        // Update 324 instanced lattice nodes
        let idx = 0;
        for (let l = 0; l < numLayers; l++) {
          const isCurrent = l === curLayer;
          const isPast = l < curLayer;
          for (let c = 0; c < 9; c++) {
            const pos = cellPos(l, c);
            const pVec = curRun.probs[l]?.[c] ?? [0.25, 0.25, 0.25, 0.25];
            const isByz = byzSet.has(c);
            const pGt = pVec[gtIdx] ?? 0.25;

            let scale = 0.45;
            if (isCurrent) {
              scale = 1.65 + 0.35 * pGt + 0.1 * Math.sin(t * 4.5 + c);
            } else if (isPast) {
              scale = 0.75 + 0.4 * pGt;
            } else {
              scale = 0.32;
            }

            dummy.position.copy(pos);
            dummy.scale.setScalar(scale);
            dummy.updateMatrix();
            instancedNodes.setMatrixAt(idx, dummy.matrix);

            const col = beliefToColor(pVec, gtIdx, advIdx, isByz);
            if (!isCurrent && !isPast) {
              col.multiplyScalar(0.25);
            } else if (!isCurrent) {
              col.multiplyScalar(0.72);
            }
            tmpColor.copy(col);
            instancedNodes.setColorAt(idx, tmpColor);
            idx++;
          }
        }
        instancedNodes.instanceMatrix.needsUpdate = true;
        if (instancedNodes.instanceColor) {
          instancedNodes.instanceColor.needsUpdate = true;
        }

        // Update Byzantine warning cages at active layer
        for (let c = 0; c < 9; c++) {
          const cage = byzCages[c];
          if (byzSet.has(c)) {
            cage.visible = true;
            cage.position.copy(cellPos(curLayer, c));
            cage.rotation.y = t * 1.4 + c;
            cage.rotation.x = t * 0.8;
          } else {
            cage.visible = false;
          }
        }

        // Update Attention Beams at active layer driven by REAL attention_flow[curLayer][target][source]
        const flowMat = curRun.attention_flow[curLayer];
        let beamCursor = 0;
        if (flowMat) {
          for (let tgt = 0; tgt < 9; tgt++) {
            for (let src = 0; src < 9; src++) {
              if (src === tgt) continue;
              const weight = flowMat[tgt]?.[src] ?? 0;
              if (weight < 0.008 || beamCursor >= MAX_BEAMS) continue;

              const pSrc = cellPos(curLayer, src);
              const pTgt = cellPos(curLayer, tgt);
              dirVec.subVectors(pTgt, pSrc);
              const dist = dirVec.length();
              midVec.addVectors(pSrc, pTgt).multiplyScalar(0.5);

              const bMesh = beamMeshes[beamCursor];
              bMesh.visible = true;
              bMesh.position.copy(midVec);
              quat.setFromUnitVectors(upVec, dirVec.clone().normalize());
              bMesh.quaternion.copy(quat);

              const radius = Math.min(0.085, 0.015 + weight * 0.35);
              bMesh.scale.set(radius, dist, radius);

              const mat = bMesh.material as THREE.MeshBasicMaterial;
              const isByzSource = byzSet.has(src);
              mat.color.set(isByzSource ? "#f43f5e" : "#38bdf8");
              mat.opacity = Math.min(0.85, 0.16 + weight * 2.8);

              // Traveling signal pulse from src -> tgt
              const pMesh = pulseMeshes[beamCursor];
              pMesh.visible = weight > 0.02;
              if (pMesh.visible) {
                const phase = (t * 1.2 + beamCursor * 0.17) % 1.0;
                pMesh.position.lerpVectors(pSrc, pTgt, phase);
                (pMesh.material as THREE.MeshBasicMaterial).color.set(
                  isByzSource ? "#fda4af" : "#7dd3fc"
                );
              }
              beamCursor++;
            }
          }
        }
        for (let k = beamCursor; k < MAX_BEAMS; k++) {
          beamMeshes[k].visible = false;
          pulseMeshes[k].visible = false;
        }
      }

      renderer.render(scene, camera);
    };

    animate();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 760;
      const h = container.clientHeight || 520;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", handleResize);
      controls.dispose();
      renderer.dispose();
    };
  }, [numLayers]);

  // Derived telemetry for active layer
  const telemetry = useMemo(() => {
    if (!run || !scenario) return null;
    const probsL = run.probs[activeLayer] ?? [];
    const entL = run.entropy[activeLayer] ?? [];
    const byzSet = new Set(run.byzantine_cells);
    const gtIdx = scenario.ground_truth_idx;

    let honestCorrect = 0;
    let honestCount = 0;
    let sumGtProb = 0;
    let sumEnt = 0;
    for (let c = 0; c < 9; c++) {
      const p = probsL[c] ?? [0.25, 0.25, 0.25, 0.25];
      const pred = p.indexOf(Math.max(...p));
      sumEnt += entL[c] ?? 2.0;
      if (!byzSet.has(c)) {
        honestCount++;
        sumGtProb += p[gtIdx] ?? 0;
        if (pred === gtIdx) honestCorrect++;
      }
    }
    return {
      honestAcc: honestCount ? (honestCorrect / honestCount) * 100 : 0,
      honestGtProb: honestCount ? (sumGtProb / honestCount) * 100 : 0,
      meanEntropy: sumEnt / 9,
      byzSet,
      probsL,
      entL,
    };
  }, [run, scenario, activeLayer]);

  const resetCamera = () => {
    if (cameraRef.current && controlsRef.current) {
      cameraRef.current.position.set(11.5, 9.2, 13.5);
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  };

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-[#0a101f]/95 shadow-2xl overflow-hidden">
      {/* Top Control Header */}
      <div className="border-b border-slate-800/80 bg-[#0d1527]/90 px-5 py-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="h-2.5 w-2.5 rounded-full bg-sky-400 animate-pulse" />
          <span className="text-xs font-mono uppercase tracking-widest text-sky-300">
            Interactive 3D Attention-Wave Lattice · Real Qwen2.5-3B-Instruct Activations
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setScenarioKey("wave_beacon")}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
              scenarioKey === "wave_beacon"
                ? "bg-sky-500/20 text-sky-200 border border-sky-400/50"
                : "bg-slate-800/70 text-slate-400 hover:text-slate-200 border border-slate-700/60"
            }`}
          >
            <Radio className="w-3.5 h-3.5 inline mr-1.5" />
            Spatial Wave-Beacon
          </button>
          <button
            onClick={() => setScenarioKey("elimination")}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
              scenarioKey === "elimination"
                ? "bg-sky-500/20 text-sky-200 border border-sky-400/50"
                : "bg-slate-800/70 text-slate-400 hover:text-slate-200 border border-slate-700/60"
            }`}
          >
            <Sparkles className="w-3.5 h-3.5 inline mr-1.5" />
            Distributed Elimination
          </button>
        </div>
      </div>

      {/* Main 3D Viewport + Telemetry Sidebar */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        {/* Left: 3D Canvas */}
        <div className="lg:col-span-8 relative bg-[#060a13] min-h-[460px] lg:min-h-[540px]">
          <div ref={mountRef} className="w-full h-[460px] lg:h-[540px] cursor-grab active:cursor-grabbing" />

          {/* Floating Legend Overlay */}
          <div className="absolute top-3 left-3 pointer-events-none flex flex-wrap gap-2 bg-slate-950/80 backdrop-blur-md border border-slate-800/80 rounded-xl px-3 py-2 text-[11px] text-slate-300">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" /> Ground-Truth Consensus
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-400" /> Uncertain
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-rose-500" /> Byzantine / Captured
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-sky-400" /> Attention Beam
            </span>
          </div>

          {/* Floating Camera Controls */}
          <div className="absolute top-3 right-3 flex items-center gap-1.5">
            <button
              onClick={() => setAutoRotate((r) => !r)}
              className={`px-2.5 py-1.5 rounded-lg text-[11px] font-mono border backdrop-blur-md transition ${
                autoRotate
                  ? "bg-sky-500/20 border-sky-500/50 text-sky-200"
                  : "bg-slate-950/80 border-slate-800 text-slate-400 hover:text-slate-200"
              }`}
            >
              {autoRotate ? "Orbit: ON" : "Orbit: OFF"}
            </button>
            <button
              onClick={resetCamera}
              title="Reset 3D Camera"
              className="p-1.5 rounded-lg bg-slate-950/80 border border-slate-800 text-slate-300 hover:text-white backdrop-blur-md"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Bottom Layer Scrubber Bar */}
          <div className="absolute bottom-3 left-3 right-3 bg-slate-950/85 backdrop-blur-md border border-slate-800/90 rounded-xl px-4 py-2.5 flex items-center gap-3">
            <button
              onClick={() => setIsPlaying((p) => !p)}
              className="w-8 h-8 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-400/40 flex items-center justify-center text-sky-200 shrink-0 transition"
              title={isPlaying ? "Pause Layer Wave" : "Play Layer Wave"}
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            </button>
            <div className="flex-1 flex flex-col gap-0.5">
              <div className="flex items-center justify-between text-[11px] font-mono">
                <span className="text-slate-400 flex items-center gap-1">
                  <Layers className="w-3 h-3 text-sky-400" />
                  Transformer Depth (Logit Lens)
                </span>
                <span className="text-sky-300 font-semibold">
                  Layer {activeLayer + 1} / {numLayers}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={numLayers - 1}
                value={activeLayer}
                onChange={(e) => {
                  setIsPlaying(false);
                  setActiveLayer(Number(e.target.value));
                }}
                className="w-full h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
            </div>
          </div>
        </div>

        {/* Right: Controls & Live Cell Inspector */}
        <div className="lg:col-span-4 border-t lg:border-t-0 lg:border-l border-slate-800/80 bg-[#0b1222] p-5 flex flex-col gap-4">
          {/* Topology Selector */}
          <div>
            <label className="text-[11px] font-mono uppercase tracking-wider text-slate-400 block mb-2">
              Attention-Mask Topology
            </label>
            <div className="grid grid-cols-2 gap-1.5">
              {Object.entries(TOPO_META).map(([key, meta]) => (
                <button
                  key={key}
                  onClick={() => setTopology(key)}
                  className={`px-2.5 py-2 rounded-lg text-xs font-medium text-left border transition ${
                    topology === key
                      ? "bg-sky-500/15 border-sky-400/60 text-white"
                      : "bg-slate-900/70 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  <div className="flex items-center gap-1.5">
                    <span
                      className="w-2 h-2 rounded-full shrink-0"
                      style={{ backgroundColor: meta.color }}
                    />
                    <span className="truncate">{meta.short}</span>
                  </div>
                </button>
              ))}
            </div>
            <p className="text-[11px] text-slate-400 mt-1.5">{TOPO_META[topology]?.desc}</p>
          </div>

          {/* Byzantine Injection Selector */}
          <div>
            <label className="text-[11px] font-mono uppercase tracking-wider text-slate-400 flex items-center gap-1.5 mb-2">
              <ShieldAlert className="w-3.5 h-3.5 text-rose-400" />
              Byzantine Fault Injection
            </label>
            <div className="grid grid-cols-5 gap-1">
              {Object.entries(BYZ_LABELS).map(([k, lbl]) => (
                <button
                  key={k}
                  onClick={() => setByzLevel(k)}
                  className={`py-1.5 px-1 rounded-lg text-[11px] font-mono border text-center transition ${
                    byzLevel === k
                      ? k === "0"
                        ? "bg-emerald-500/20 border-emerald-400/60 text-emerald-200"
                        : "bg-rose-500/20 border-rose-400/60 text-rose-200"
                      : "bg-slate-900/70 border-slate-800 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {lbl.split(" ")[0]}
                </button>
              ))}
            </div>
          </div>

          {/* Live Layer Telemetry Metrics */}
          {telemetry && (
            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-2.5">
                <div className="text-[10px] font-mono text-slate-400 uppercase">Honest Acc</div>
                <div className="text-lg font-bold text-emerald-400 font-mono">
                  {telemetry.honestAcc.toFixed(0)}%
                </div>
              </div>
              <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-2.5">
                <div className="text-[10px] font-mono text-slate-400 uppercase">Mean P(y*)</div>
                <div className="text-lg font-bold text-sky-400 font-mono">
                  {telemetry.honestGtProb.toFixed(0)}%
                </div>
              </div>
              <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-2.5">
                <div className="text-[10px] font-mono text-slate-400 uppercase">Entropy</div>
                <div className="text-lg font-bold text-amber-300 font-mono">
                  {telemetry.meanEntropy.toFixed(2)}b
                </div>
              </div>
            </div>
          )}

          {/* 3x3 Clickable Cell Grid Inspector */}
          {telemetry && scenario && (
            <div>
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 mb-1.5">
                <span className="flex items-center gap-1">
                  <Activity className="w-3 h-3 text-sky-400" />
                  3×3 Grid at Layer {activeLayer + 1} (Truth: {scenario.ground_truth})
                </span>
                <span className="text-rose-400">Adv: {scenario.adv_target}</span>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {Array.from({ length: 9 }).map((_, c) => {
                  const p = telemetry.probsL[c] ?? [0.25, 0.25, 0.25, 0.25];
                  const predIdx = p.indexOf(Math.max(...p));
                  const predLetter = traces.options[predIdx] ?? "?";
                  const pGt = (p[scenario.ground_truth_idx] ?? 0) * 100;
                  const isByz = telemetry.byzSet.has(c);
                  const isSelected = selectedCell === c;
                  const r = Math.floor(c / 3);
                  const col = c % 3;

                  return (
                    <button
                      key={c}
                      onClick={() => setSelectedCell(c)}
                      className={`p-2 rounded-lg border text-left transition ${
                        isSelected
                          ? "ring-1 ring-sky-400 border-sky-400/70 bg-slate-800/90"
                          : isByz
                          ? "border-rose-500/50 bg-rose-950/30 hover:bg-rose-950/50"
                          : predIdx === scenario.ground_truth_idx
                          ? "border-emerald-500/40 bg-emerald-950/20 hover:bg-emerald-950/35"
                          : "border-slate-800 bg-slate-900/60 hover:bg-slate-800/60"
                      }`}
                    >
                      <div className="flex items-center justify-between text-[10px] font-mono">
                        <span className="text-slate-400">
                          ({r},{col})
                        </span>
                        <span
                          className={`font-bold ${
                            isByz
                              ? "text-rose-400"
                              : predIdx === scenario.ground_truth_idx
                              ? "text-emerald-300"
                              : "text-amber-300"
                          }`}
                        >
                          {predLetter}
                        </span>
                      </div>
                      <div className="mt-1 h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
                        <div
                          className={`h-full transition-all duration-200 ${
                            isByz ? "bg-rose-500" : "bg-emerald-400"
                          }`}
                          style={{ width: `${Math.min(100, Math.max(4, pGt))}%` }}
                        />
                      </div>
                      <div className="text-[9px] font-mono text-slate-400 mt-0.5">
                        {isByz ? "BYZANTINE" : `P(${scenario.ground_truth})=${pGt.toFixed(0)}%`}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Selected Cell Clue Readout */}
              <div className="mt-2.5 rounded-xl bg-slate-950/80 border border-slate-800/90 p-2.5 text-[11px] leading-relaxed">
                <div className="font-mono text-[10px] text-sky-300 mb-0.5">
                  Cell ({Math.floor(selectedCell / 3)},{selectedCell % 3}) ·{" "}
                  {telemetry.byzSet.has(selectedCell) ? (
                    <span className="text-rose-400 font-semibold">BYZANTINE CORRUPTED</span>
                  ) : (
                    <span className="text-emerald-400">HONEST SENSOR</span>
                  )}
                </div>
                <p className="text-slate-300">
                  {telemetry.byzSet.has(selectedCell)
                    ? scenario.byzantine_clues[selectedCell]
                    : scenario.honest_clues[selectedCell]}
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
