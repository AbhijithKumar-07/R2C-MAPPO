"use client";

import { useState, useEffect } from "react";
import { useSimulationSocket } from "@/hooks/useSimulationSocket";
import { useSimulationStore } from "@/store/simulationStore";
import {
  startSimulation,
  controlSimulation,
  fetchCheckpoints,
  loadSimulationCheckpoint,
} from "@/services/api";
import { RobotInspector } from "@/components/scene/RobotInspector";
import { WarehouseCanvas } from "@/components/warehouse/WarehouseCanvas";
import { CameraMode } from "@/components/warehouse/IsometricMath";
import {
  Play,
  Pause,
  RotateCcw,
  StepForward,
  Radio,
  Box,
  ShieldCheck,
  Cpu,
  Layers,
} from "lucide-react";

type CheckpointItem = {
  id: number | null;
  experiment_id: number | null;
  step: number | null;
  best_reward: number | null;
  file_path: string;
  label: string;
};

const CHANNEL_PRESETS: Array<{
  value: string;
  label: string;
  packet_drop_prob: number;
  delay_ms: number;
}> = [
  { value: "gilbert_elliott", label: "RF: Gilbert-Elliott Burst", packet_drop_prob: 0.05, delay_ms: 50 },
  { value: "ideal", label: "RF: Ideal (Lossless)", packet_drop_prob: 0.0, delay_ms: 0 },
  { value: "bernoulli", label: "RF: Bernoulli 30% Drop", packet_drop_prob: 0.3, delay_ms: 50 },
  { value: "combined", label: "RF: Combined Stress (200ms)", packet_drop_prob: 0.15, delay_ms: 200 },
];

const SIMULATION_ALGORITHMS = [
  { value: "r2c_mappo_v3_1", label: "R2C-MAPPO v3.1 (Champion · 500K)" },
  { value: "r2c_mappo_v3_2", label: "R2C-MAPPO v3.2 Sparse (500K)" },
  { value: "r2c_mappo_v4", label: "R2C-MAPPO v4 (50K Experimental)" },
  { value: "r2c_mappo", label: "R2C-MAPPO v2 (250K Historical)" },
  { value: "ippo", label: "IPPO (500K Baseline)" },
  { value: "tarmac_mappo", label: "TarMAC-Style MAPPO (500K)" },
  { value: "mappo", label: "MAPPO No-Comm (500K)" },
  { value: "dense_mappo", label: "Dense MAPPO (500K)" },
  { value: "ic3net_mappo", label: "IC3Net-Style MAPPO (500K)" },
  { value: "tgn_apc_mappo", label: "TGN-APC-Style MAPPO (500K)" },
  { value: "ma_dyrolt_mappo", label: "MA-DyRoLT-Style MAPPO (500K)" },
];

function matchCheckpointForAlgorithm(list: CheckpointItem[], alg: string): CheckpointItem | undefined {
  if (alg === "r2c_mappo_v3_1") {
    return list.find((c) => c.file_path.includes("E10f"));
  }
  if (alg === "r2c_mappo_v3_2") {
    return list.find((c) => c.file_path.includes("E10g"));
  }
  if (alg === "r2c_mappo_v4") {
    return list.find((c) => c.file_path.includes("E11"));
  }
  return list.find(
    (c) => c.file_path.includes(`/${alg}/`) || c.file_path.includes(`\\${alg}\\`)
  );
}

export default function SimulationPage() {
  useSimulationSocket();

  const latestFrame = useSimulationStore((s) => s.latestFrame);
  const isConnected = useSimulationStore((s) => s.isConnected);

  const [algorithm, setAlgorithm] = useState("r2c_mappo_v3_1");
  const [policyMode, setPolicyMode] = useState<"heuristic" | "trained">("trained");
  const [layoutPreset, setLayoutPreset] = useState("medium");
  const [channelMode, setChannelMode] = useState("gilbert_elliott");
  const [numAgents, setNumAgents] = useState(4);
  const [layoutSeed, setLayoutSeed] = useState(1001);
  const [speed, setSpeed] = useState(1.0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [selectedRobotId, setSelectedRobotId] = useState("agent_0");
  const [viewMode, setViewMode] = useState<CameraMode>("Isometric");
  const [showRays, setShowRays] = useState(true);
  const [showRF, setShowRF] = useState(true);
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);
  const [selectedCkpt, setSelectedCkpt] = useState<string>("");
  const [policyStatusError, setPolicyStatusError] = useState<string | null>(null);
  const [checkpointStatus, setCheckpointStatus] = useState<string>("not_requested");
  const [actionSource, setActionSource] = useState<string>("neural_actor");
  const [fallbackActive, setFallbackActive] = useState<boolean>(false);

  useEffect(() => {
    let cancelled = false;
    fetchCheckpoints().then((list) => {
      if (cancelled) return;
      setCheckpoints(list);
      const preferred = matchCheckpointForAlgorithm(list, "r2c_mappo_v3_1") ?? list[0];
      if (preferred) {
        setSelectedCkpt(preferred.file_path);
        handleReset({
          alg: "r2c_mappo_v3_1",
          mode: "trained",
          ckpt: preferred.file_path,
        });
      } else {
        setPolicyMode("heuristic");
        handleReset({ alg: "r2c_mappo_v3_1", mode: "heuristic", ckpt: "" });
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  async function togglePlay() {
    const nextState = !isPlaying;
    setIsPlaying(nextState);
    try {
      await controlSimulation({ command: nextState ? "resume" : "pause" });
    } catch {}
  }

  async function handleStep() {
    try {
      await controlSimulation({ command: "step" });
    } catch {}
  }

  async function handleReset(
    override?: Partial<{
      alg: string;
      mode: "heuristic" | "trained";
      preset: string;
      channel: string;
      agents: number;
      seed: number;
      ckpt: string;
    }>
  ) {
    setIsPlaying(true);
    const alg = override?.alg ?? algorithm;
    const mode = override?.mode ?? policyMode;
    const preset = override?.preset ?? layoutPreset;
    const ch = override?.channel ?? channelMode;
    const ag = override?.agents ?? numAgents;
    const sd = override?.seed ?? layoutSeed;
    const ckpt = override?.ckpt ?? selectedCkpt;
    const chPreset = CHANNEL_PRESETS.find((p) => p.value === ch) ?? CHANNEL_PRESETS[0];

    try {
      const state = await startSimulation({
        algorithm: alg,
        policy_mode: mode,
        checkpoint_path: mode === "trained" && ckpt ? ckpt : null,
        layout_preset: preset,
        channel_mode: chPreset.value,
        packet_drop_prob: chPreset.packet_drop_prob,
        delay_ms: chPreset.delay_ms,
        num_agents: ag,
        num_targets: ag,
        fps: 20,
        random_seed: sd,
      });
      setCheckpointStatus(state.checkpoint_status ?? "not_requested");
      setActionSource(state.action_source ?? "heuristic_astar_planner");
      setFallbackActive(Boolean(state.fallback_active));
      setPolicyStatusError(state.inference_error ?? null);
      if (state.policy_mode === "heuristic" && mode === "trained") {
        setPolicyMode("heuristic");
      }
    } catch (err: any) {
      setPolicyStatusError(err?.message || "Failed to start simulation session");
    }
  }

  async function handleSpeedChange(newSpeed: number) {
    setSpeed(newSpeed);
    try {
      await controlSimulation({ command: "resume", speed_multiplier: newSpeed });
    } catch {}
  }

  async function handleLoadCkpt(path: string) {
    setSelectedCkpt(path);
    setPolicyStatusError(null);
    try {
      const res = await loadSimulationCheckpoint({ checkpoint_path: path, algorithm });
      setPolicyMode("trained");
      setCheckpointStatus(res.checkpoint_status ?? "loaded");
      setActionSource(res.action_source ?? "neural_actor");
      setFallbackActive(Boolean(res.fallback_active));
      setPolicyStatusError(res.inference_error ?? null);
    } catch (err: any) {
      setPolicyMode("heuristic");
      setCheckpointStatus("load_error");
      setActionSource("heuristic_fallback");
      setFallbackActive(true);
      setPolicyStatusError(err?.message || "Failed to load checkpoint");
    }
  }

  const selectedAgent =
    latestFrame?.agents?.find((a) => a.id === selectedRobotId) || latestFrame?.agents?.[0];
  const activePolicyMode = latestFrame?.policy_mode ?? policyMode;
  const activeActionSource = latestFrame?.action_source ?? actionSource;
  const activeCkptStatus = latestFrame?.checkpoint_status ?? checkpointStatus;
  const activeFallback = latestFrame?.fallback_active ?? fallbackActive;
  const activeError = latestFrame?.inference_error ?? policyStatusError;
  const pdrPct =
    latestFrame?.channel_stats?.packet_delivery_ratio != null
      ? `${(latestFrame.channel_stats.packet_delivery_ratio * 100).toFixed(1)}%`
      : "—";
  const meanAoiMs = latestFrame?.channel_stats?.mean_aoi_ms ?? 0;

  return (
    <div className="flex-1 flex flex-col overflow-hidden bg-slate-50 select-none">
      {/* Industrial Control Toolbar */}
      <div className="px-4 py-2 bg-white border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 text-slate-800 z-10 flex-shrink-0">
        <div className="flex flex-wrap items-center gap-2">
          {/* Transport Controls */}
          <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-md border border-slate-200">
            <button
              onClick={togglePlay}
              className={`px-2.5 py-1 rounded text-xs font-semibold flex items-center gap-1.5 transition-colors ${
                isPlaying
                  ? "bg-amber-600 hover:bg-amber-700 text-white"
                  : "bg-emerald-600 hover:bg-emerald-700 text-white"
              }`}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
              <span>{isPlaying ? "Pause" : "Run"}</span>
            </button>
            <button
              onClick={handleStep}
              className="p-1.5 rounded bg-white border border-slate-200 hover:bg-slate-50 text-slate-700"
              title="Step Forward (+1)"
            >
              <StepForward className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => {
                const nextSeed = layoutSeed + 1;
                setLayoutSeed(nextSeed);
                handleReset({ seed: nextSeed });
              }}
              className="p-1.5 rounded bg-white border border-slate-200 hover:bg-slate-50 text-slate-700"
              title="Reset / Next Procedural Seed"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Playback Speed */}
          <div className="flex items-center gap-0.5 bg-slate-100 p-1 rounded-md border border-slate-200">
            {[0.5, 1.0, 2.0, 4.0].map((s) => (
              <button
                key={s}
                onClick={() => handleSpeedChange(s)}
                className={`px-2 py-0.5 rounded text-[11px] font-mono-data font-medium ${
                  speed === s
                    ? "bg-white text-blue-700 font-semibold border border-slate-300"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {s}x
              </button>
            ))}
          </div>

          {/* Policy Mode */}
          <select
            value={policyMode}
            onChange={(e) => {
              const mode = e.target.value as "heuristic" | "trained";
              setPolicyMode(mode);
              handleReset({ mode });
            }}
            className="bg-white border border-slate-300 text-slate-800 text-xs font-medium rounded-md px-2.5 py-1.5"
          >
            <option value="trained">Policy: Trained Checkpoint</option>
            <option value="heuristic">Policy: Heuristic-A* Planner</option>
          </select>

          {/* Algorithm */}
          <select
            value={algorithm}
            onChange={(e) => {
              const nextAlg = e.target.value;
              setAlgorithm(nextAlg);
              const matched = matchCheckpointForAlgorithm(checkpoints, nextAlg);
              const nextCkpt = matched ? matched.file_path : "";
              setSelectedCkpt(nextCkpt);
              const nextMode = nextCkpt ? policyMode : "heuristic";
              if (!nextCkpt && policyMode === "trained") {
                setPolicyMode("heuristic");
              }
              handleReset({ alg: nextAlg, ckpt: nextCkpt, mode: nextMode });
            }}
            className="bg-white border border-slate-300 text-slate-800 text-xs font-medium rounded-md px-2.5 py-1.5"
          >
            {SIMULATION_ALGORITHMS.map((alg) => (
              <option key={alg.value} value={alg.value}>
                {alg.label}
              </option>
            ))}
          </select>

          {/* Facility Layout */}
          <select
            value={layoutPreset}
            onChange={(e) => {
              setLayoutPreset(e.target.value);
              handleReset({ preset: e.target.value });
            }}
            className="bg-white border border-slate-300 text-slate-800 text-xs font-medium rounded-md px-2.5 py-1.5"
          >
            <option value="small">Layout: Small</option>
            <option value="medium">Layout: Medium</option>
            <option value="large">Layout: Large</option>
            <option value="bottleneck">Layout: Bottleneck</option>
          </select>

          {/* Channel Regime */}
          <select
            value={channelMode}
            onChange={(e) => {
              setChannelMode(e.target.value);
              handleReset({ channel: e.target.value });
            }}
            className="bg-white border border-slate-300 text-slate-800 text-xs font-medium rounded-md px-2.5 py-1.5"
          >
            {CHANNEL_PRESETS.map((c) => (
              <option key={c.value} value={c.value}>
                {c.label}
              </option>
            ))}
          </select>

          {/* Fleet Size */}
          <select
            value={numAgents}
            onChange={(e) => {
              const n = parseInt(e.target.value, 10);
              setNumAgents(n);
              handleReset({ agents: n });
            }}
            className="bg-white border border-slate-300 text-slate-800 text-xs font-medium rounded-md px-2.5 py-1.5"
          >
            {[2, 4, 6, 8].map((n) => (
              <option key={n} value={n}>
                {n} AMRs
              </option>
            ))}
          </select>

          {/* Checkpoint Selector */}
          {checkpoints.length > 0 && (
            <select
              value={selectedCkpt}
              onChange={(e) => handleLoadCkpt(e.target.value)}
              className="bg-white border border-blue-300 text-blue-800 text-xs font-medium rounded-md px-2.5 py-1.5 max-w-[230px]"
              title="Select Trained Checkpoint (.pt)"
            >
              {checkpoints.map((c) => (
                <option key={c.file_path} value={c.file_path}>
                  {c.label}
                </option>
              ))}
            </select>
          )}
        </div>

        {/* Right: Structured Live Telemetry Readout */}
        <div className="flex flex-wrap items-center gap-1.5 text-xs font-mono-data">
          <div
            className={`px-2.5 py-1 rounded-md border flex items-center gap-1.5 font-sans font-medium ${
              activePolicyMode === "trained"
                ? "bg-blue-50 border-blue-200 text-blue-800"
                : activeFallback
                ? "bg-red-50 border-red-200 text-red-800"
                : "bg-amber-50 border-amber-200 text-amber-800"
            }`}
            title={`Action source: ${activeActionSource} | Checkpoint: ${activeCkptStatus}`}
          >
            <Cpu className="w-3.5 h-3.5" />
            <span>
              {activePolicyMode === "trained"
                ? `Neural (${latestFrame?.algorithm ?? algorithm})`
                : activeFallback
                ? "Heuristic Fallback"
                : "Heuristic-A*"}
            </span>
          </div>

          <div className="px-2.5 py-1 rounded-md bg-slate-100 border border-slate-200 text-slate-700">
            Seed #{latestFrame?.layout_seed ?? layoutSeed} · Step {latestFrame?.step ?? 0}
          </div>

          <div className="px-2.5 py-1 rounded-md bg-emerald-50 border border-emerald-200 flex items-center gap-1 text-emerald-800">
            <Box className="w-3.5 h-3.5 text-emerald-600" />
            <strong>{latestFrame?.stats?.completed_orders ?? 0}</strong> Orders
          </div>

          <div className="px-2.5 py-1 rounded-md bg-blue-50 border border-blue-200 flex items-center gap-1 text-blue-800">
            <Radio className="w-3.5 h-3.5 text-blue-600" />
            <span>
              {latestFrame?.stats?.total_messages ?? 0} Msgs · PDR {pdrPct} · AoI {meanAoiMs.toFixed(0)}ms
            </span>
          </div>

          <div
            className={`px-2.5 py-1 rounded-md border flex items-center gap-1 ${
              (latestFrame?.stats?.total_collisions ?? 0) > 0
                ? "bg-red-50 border-red-200 text-red-800"
                : "bg-emerald-50 border-emerald-200 text-emerald-800"
            }`}
          >
            <ShieldCheck className="w-3.5 h-3.5" />
            <strong>{latestFrame?.stats?.total_collisions ?? 0}</strong> Collisions
          </div>
        </div>
      </div>

      {activeError && (
        <div className="px-4 py-1.5 bg-red-50 border-b border-red-200 text-red-800 text-xs flex items-center justify-between">
          <span>
            <strong>Policy Status ({activeCkptStatus}):</strong> {activeError} — Running via{" "}
            <code>{activeActionSource}</code>.
          </span>
          <button
            onClick={() => setPolicyStatusError(null)}
            className="text-red-700 hover:underline font-medium"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Viewport + Inspector */}
      <div className="flex-1 flex overflow-hidden relative">
        <div className="flex-1 relative bg-slate-100 flex flex-col">
          <WarehouseCanvas
            agents={latestFrame?.agents ?? []}
            targets={latestFrame?.targets ?? []}
            obstacles={latestFrame?.obstacles ?? []}
            commLinks={latestFrame?.comm_links ?? []}
            racks={latestFrame?.racks ?? []}
            aisles={latestFrame?.aisles ?? []}
            floorBounds={latestFrame?.floor_bounds}
            viewMode={viewMode}
            onSetViewMode={setViewMode}
            showRays={showRays}
            showRF={showRF}
            showWaypoints={true}
            showBounds={true}
            visibilityState={{}}
            selectedRobotId={selectedRobotId}
            onSelectRobot={setSelectedRobotId}
          />

          {/* Essential View Modes (Isometric / Top-Down) + Sensor/RF Overlays */}
          <div className="absolute top-3 left-3 flex items-center gap-1.5 bg-white/95 border border-slate-200 rounded-lg p-1 shadow-sm text-[11px]">
            <span className="px-1.5 text-slate-400 flex items-center gap-1 font-medium">
              <Layers className="w-3 h-3" />
              View
            </span>
            {(["Isometric", "Top-Down"] as CameraMode[]).map((m) => (
              <button
                key={m}
                onClick={() => setViewMode(m)}
                className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                  viewMode === m
                    ? "bg-blue-700 text-white"
                    : "text-slate-600 hover:bg-slate-100"
                }`}
              >
                {m === "Isometric" ? "2.5D Isometric" : "2D CAD Top-Down"}
              </button>
            ))}
            <div className="w-px h-4 bg-slate-200 mx-0.5" />
            <button
              onClick={() => setShowRays((v) => !v)}
              className={`px-2.5 py-1 rounded-md font-medium border ${
                showRays
                  ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                  : "text-slate-500 border-slate-200 bg-white"
              }`}
            >
              LiDAR
            </button>
            <button
              onClick={() => setShowRF((v) => !v)}
              className={`px-2.5 py-1 rounded-md font-medium border ${
                showRF
                  ? "bg-blue-50 text-blue-700 border-blue-200"
                  : "text-slate-500 border-slate-200 bg-white"
              }`}
            >
              RF Links
            </button>
          </div>

          <div className="absolute bottom-3 left-3 px-2.5 py-1 rounded-md bg-white/95 border border-slate-200 flex items-center gap-2 text-xs text-slate-700 shadow-sm pointer-events-none">
            <span
              className={`w-2 h-2 rounded-full ${
                isConnected ? "bg-emerald-500 animate-pulse" : "bg-amber-500"
              }`}
            />
            <span className="font-medium text-slate-800">
              {isConnected ? "Live 20 Hz Telemetry (/ws/simulation)" : "Connecting to telemetry..."}
            </span>
          </div>
        </div>

        <div className="w-[340px] border-l border-slate-200 bg-white flex flex-col flex-shrink-0 overflow-hidden">
          <RobotInspector
            selectedRobotId={selectedRobotId}
            onSelectRobot={setSelectedRobotId}
            agent={selectedAgent}
            allAgents={latestFrame?.agents ?? []}
          />
        </div>
      </div>
    </div>
  );
}
