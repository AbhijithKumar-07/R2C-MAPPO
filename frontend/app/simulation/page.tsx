"use client";

import { useState, useEffect } from "react";
import { useSimulationStore } from "@/store/simulationStore";
import {
  startSimulation,
  controlSimulation,
  fetchCheckpoints,
  fetchSimulationState,
  loadSimulationCheckpoint,
} from "@/services/api";
import { RobotInspector } from "@/components/scene/RobotInspector";
import { WarehouseCanvas } from "@/components/warehouse/WarehouseCanvas";
import { CameraMode } from "@/components/warehouse/IsometricMath";
import { Play, Pause, RotateCcw, StepForward, LocateFixed } from "lucide-react";

const EMPTY_VISIBILITY_STATE: Record<string, boolean> = {};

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
  { value: "gilbert_elliott", label: "Channel: Gilbert-Elliott burst", packet_drop_prob: 0.05, delay_ms: 50 },
  { value: "ideal", label: "Channel: Ideal lossless", packet_drop_prob: 0.0, delay_ms: 0 },
  { value: "bernoulli", label: "Channel: Bernoulli 30% drop", packet_drop_prob: 0.3, delay_ms: 50 },
  { value: "combined", label: "Channel: Combined stress (200 ms)", packet_drop_prob: 0.15, delay_ms: 200 },
];

const SIMULATION_ALGORITHMS = [
  { value: "r2c_mappo_v3_1", label: "R2C-MAPPO v3.1 (500K)" },
  { value: "r2c_mappo_v3_2", label: "R2C-MAPPO v3.2 Sparse (500K)" },
  { value: "r2c_mappo_v4", label: "R2C-MAPPO v4 (50K)" },
  { value: "r2c_mappo", label: "R2C-MAPPO v2 (250K)" },
  { value: "ippo", label: "IPPO (500K)" },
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
    Promise.all([
      fetchCheckpoints(),
      fetchSimulationState().catch(() => null),
    ]).then(([list, simState]) => {
      if (cancelled) return;
      setCheckpoints(list);

      if (simState && simState.is_running && simState.num_agents > 0) {
        // Hydrate controls from the already-streaming live backend without interrupting fleet motion
        if (simState.num_agents) setNumAgents(simState.num_agents);
        if (simState.layout_preset) setLayoutPreset(simState.layout_preset);
        if (simState.channel_mode) setChannelMode(simState.channel_mode);
        if (simState.layout_seed) setLayoutSeed(simState.layout_seed);
        setIsPlaying(!simState.is_paused);
        const mode = simState.policy_mode === "trained" ? "trained" : "heuristic";
        setPolicyMode(mode);
        setCheckpointStatus(simState.checkpoint_status ?? "not_requested");
        setActionSource(simState.action_source ?? "heuristic_astar_planner");
        setFallbackActive(Boolean(simState.fallback_active));
        setPolicyStatusError(simState.inference_error ?? null);

        if (simState.checkpoint_path) {
          const matchedCkpt = list.find(
            (c) =>
              simState.checkpoint_path!.endsWith(c.file_path) ||
              c.file_path.endsWith(simState.checkpoint_path!)
          );
          if (matchedCkpt) {
            setSelectedCkpt(matchedCkpt.file_path);
          }
        } else {
          const preferred = matchCheckpointForAlgorithm(list, "r2c_mappo_v3_1") ?? list[0];
          if (preferred) setSelectedCkpt(preferred.file_path);
        }
        return;
      }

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

  // Keep selected robot valid whenever fleet count changes (e.g., 8 AMRs -> 2 AMRs)
  useEffect(() => {
    const agents = latestFrame?.agents;
    if (agents && agents.length > 0 && !agents.some((a) => a.id === selectedRobotId)) {
      setSelectedRobotId(agents[0].id);
    }
  }, [latestFrame?.agents, selectedRobotId]);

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
  const totalCollisions = latestFrame?.stats?.total_collisions ?? 0;

  return (
    <div className="flex-1 flex flex-col overflow-hidden bg-[#f5f7fa] select-none">
      {/* Quiet Instrumentation Control Strip */}
      <div className="px-4 py-2 bg-white border-b border-[rgba(17,24,39,0.08)] flex flex-wrap items-center justify-between gap-2 z-10 shrink-0">
        <div className="flex flex-wrap items-center gap-2">
          {/* Transport */}
          <div className="flex items-center gap-1 bg-[#eceff4] p-1 rounded-[8px] border border-[rgba(17,24,39,0.08)]">
            <button
              onClick={togglePlay}
              className="h-7 px-3 rounded-[6px] text-[12px] font-medium flex items-center gap-1.5 bg-[#111827] hover:bg-[#1f2937] text-white transition-colors duration-150"
            >
              {isPlaying ? (
                <Pause className="w-3.5 h-3.5" strokeWidth={1.5} />
              ) : (
                <Play className="w-3.5 h-3.5" strokeWidth={1.5} />
              )}
              <span>{isPlaying ? "Pause" : "Run"}</span>
            </button>
            <button
              onClick={handleStep}
              className="w-7 h-7 rounded-[6px] bg-white border border-[rgba(17,24,39,0.1)] hover:bg-[#f5f7fa] text-[#111827] flex items-center justify-center transition-colors duration-150"
              title="Step forward"
            >
              <StepForward className="w-3.5 h-3.5" strokeWidth={1.5} />
            </button>
            <button
              onClick={() => {
                const nextSeed = layoutSeed + 1;
                setLayoutSeed(nextSeed);
                handleReset({ seed: nextSeed });
              }}
              className="w-7 h-7 rounded-[6px] bg-white border border-[rgba(17,24,39,0.1)] hover:bg-[#f5f7fa] text-[#111827] flex items-center justify-center transition-colors duration-150"
              title="Next procedural layout seed"
            >
              <RotateCcw className="w-3.5 h-3.5" strokeWidth={1.5} />
            </button>
          </div>

          {/* Playback Speed */}
          <div className="flex items-center gap-0.5 bg-[#eceff4] p-1 rounded-[8px] border border-[rgba(17,24,39,0.08)]">
            {[0.5, 1.0, 2.0, 4.0].map((s) => (
              <button
                key={s}
                onClick={() => handleSpeedChange(s)}
                className={`h-7 px-2 rounded-[6px] text-[12px] font-mono-data transition-colors duration-150 ${
                  speed === s
                    ? "bg-white text-[#111827] font-medium border border-[rgba(17,24,39,0.12)]"
                    : "text-[#6b7487] hover:text-[#111827]"
                }`}
              >
                {s}x
              </button>
            ))}
          </div>

          <select
            value={policyMode}
            onChange={(e) => {
              const mode = e.target.value as "heuristic" | "trained";
              setPolicyMode(mode);
              handleReset({ mode });
            }}
            className="ctrl-select"
          >
            <option value="trained">Policy: Trained checkpoint</option>
            <option value="heuristic">Policy: Heuristic-A* planner</option>
          </select>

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
            className="ctrl-select"
          >
            {SIMULATION_ALGORITHMS.map((alg) => (
              <option key={alg.value} value={alg.value}>
                {alg.label}
              </option>
            ))}
          </select>

          <select
            value={layoutPreset}
            onChange={(e) => {
              setLayoutPreset(e.target.value);
              handleReset({ preset: e.target.value });
            }}
            className="ctrl-select"
          >
            <option value="small">Layout: Small</option>
            <option value="medium">Layout: Medium</option>
            <option value="large">Layout: Large</option>
            <option value="bottleneck">Layout: Bottleneck</option>
          </select>

          <select
            value={channelMode}
            onChange={(e) => {
              setChannelMode(e.target.value);
              handleReset({ channel: e.target.value });
            }}
            className="ctrl-select"
          >
            {CHANNEL_PRESETS.map((c) => (
              <option key={c.value} value={c.value}>
                {c.label}
              </option>
            ))}
          </select>

          <select
            value={numAgents}
            onChange={(e) => {
              const n = parseInt(e.target.value, 10);
              setNumAgents(n);
              handleReset({ agents: n });
            }}
            className="ctrl-select"
            aria-label="Number of AMRs"
          >
            {[2, 4, 6, 8].map((n) => (
              <option key={n} value={n}>
                AMRs: {n}
              </option>
            ))}
          </select>

          {checkpoints.length > 0 && (
            <select
              value={selectedCkpt}
              onChange={(e) => handleLoadCkpt(e.target.value)}
              className="ctrl-select max-w-[220px]"
              title="Trained checkpoint file"
            >
              {checkpoints.map((c) => (
                <option key={c.file_path} value={c.file_path}>
                  {c.label}
                </option>
              ))}
            </select>
          )}
        </div>

        {/* Quiet Tabular Telemetry Strip */}
        <div
          className="flex flex-wrap items-center gap-3 text-[12px] font-mono-data text-[#4b5565] bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)] rounded-[8px] px-3 h-8"
          title={`Source: ${activeActionSource} | Checkpoint: ${activeCkptStatus}`}
        >
          <span className="flex items-center gap-1.5 font-sans font-medium text-[#111827]">
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                activePolicyMode === "trained"
                  ? "bg-[#1d4ed8]"
                  : activeFallback
                  ? "bg-[#dc2626]"
                  : "bg-[#d97706]"
              }`}
            />
            {activePolicyMode === "trained"
              ? latestFrame?.algorithm ?? algorithm
              : activeFallback
              ? "Fallback A*"
              : "Heuristic-A*"}
          </span>
          <span className="text-[rgba(17,24,39,0.2)]">|</span>
          <span>Seed {latestFrame?.layout_seed ?? layoutSeed}</span>
          <span>Step {latestFrame?.step ?? 0}</span>
          <span>
            <strong className="font-medium text-[#111827]">
              {latestFrame?.stats?.completed_orders ?? 0}
            </strong>{" "}
            ord
          </span>
          <span>
            <strong className="font-medium text-[#1d4ed8]">
              {latestFrame?.stats?.total_messages ?? 0}
            </strong>{" "}
            msgs · {pdrPct} · {meanAoiMs.toFixed(0)}ms
          </span>
          <span className={totalCollisions > 0 ? "text-[#dc2626]" : "text-[#16a34a]"}>
            {totalCollisions} coll
          </span>
        </div>
      </div>

      {activeError && (
        <div className="px-4 py-2 bg-white border-b border-[#dc2626]/20 text-[#dc2626] text-[12px] flex items-center justify-between">
          <span>
            Policy status ({activeCkptStatus}): {activeError} — running via{" "}
            <span className="font-mono-data">{activeActionSource}</span>
          </span>
          <button
            onClick={() => setPolicyStatusError(null)}
            className="text-[#111827] hover:underline font-medium"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Viewport + Precision Right Inspector */}
      <div className="flex-1 flex overflow-hidden relative">
        <div className="flex-1 relative bg-[#f5f7fa] flex flex-col">
          {!latestFrame ? (
            <div className="w-full h-full flex items-center justify-center bg-[#f5f7fa]">
              <div className="flex flex-col items-center gap-6">
                <div className="relative w-16 h-16 flex items-center justify-center">
                  <span className="absolute inset-0 rounded-full border border-[rgba(17,24,39,0.1)]" />
                  <span
                    className="absolute inset-1 rounded-full border-2 border-t-[#1d4ed8] border-r-[#06b6d4]/60 border-b-transparent border-l-transparent animate-spin"
                    style={{ animationDuration: "1s" }}
                  />
                  <span className="w-2.5 h-2.5 rounded-full bg-[#1d4ed8]" />
                </div>
                <span className="text-[12px] font-mono-data text-[#6b7487]">
                  Loading simulation
                </span>
              </div>
            </div>
          ) : (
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
              visibilityState={EMPTY_VISIBILITY_STATE}
              selectedRobotId={selectedRobotId}
              onSelectRobot={setSelectedRobotId}
            />
          )}

          {/* Compact Canvas View Switcher */}
          <div className="absolute top-4 left-4 flex items-center gap-1 bg-white border border-[rgba(17,24,39,0.12)] rounded-[10px] p-1 shadow-sm text-[12px]">
            {(["Isometric", "Top-Down", "Follow-Cam"] as CameraMode[]).map((m) => (
              <button
                key={m}
                onClick={() => setViewMode(m)}
                className={`h-7 px-2.5 rounded-[6px] font-medium inline-flex items-center gap-1.5 transition-colors duration-150 ${
                  viewMode === m
                    ? "bg-[#111827] text-white"
                    : "text-[#4b5565] hover:bg-[#eceff4] hover:text-[#111827]"
                }`}
              >
                {m === "Follow-Cam" && <LocateFixed className="w-3.5 h-3.5" strokeWidth={1.5} />}
                <span>
                  {m === "Isometric"
                    ? "2.5D Isometric"
                    : m === "Top-Down"
                    ? "2D CAD"
                    : `Follow Cam (AMR-${String((parseInt(selectedRobotId.replace("agent_", ""), 10) || 0) + 1).padStart(2, "0")})`}
                </span>
              </button>
            ))}
            <div className="w-px h-4 bg-[rgba(17,24,39,0.1)] mx-0.5" />
            <button
              onClick={() => setShowRays((v) => !v)}
              className={`h-7 px-2.5 rounded-[6px] font-medium transition-colors duration-150 ${
                showRays
                  ? "bg-[#eceff4] text-[#111827] border border-[rgba(17,24,39,0.12)]"
                  : "text-[#6b7487] hover:text-[#111827]"
              }`}
            >
              LiDAR
            </button>
            <button
              onClick={() => setShowRF((v) => !v)}
              className={`h-7 px-2.5 rounded-[6px] font-medium transition-colors duration-150 ${
                showRF
                  ? "bg-[#eceff4] text-[#1d4ed8] border border-[rgba(17,24,39,0.12)]"
                  : "text-[#6b7487] hover:text-[#111827]"
              }`}
            >
              RF Links
            </button>
          </div>

          {showRF && (
            <div className="absolute bottom-4 left-4 h-7 px-3 rounded-[8px] bg-white/95 border border-[rgba(17,24,39,0.1)] flex items-center gap-3 text-[11px] text-[#4b5565] pointer-events-none shadow-sm">
              <span className="flex items-center gap-1.5">
                <span className="w-3 h-[2px] bg-[#1d4ed8] rounded-full" />
                <span>Message delivered</span>
              </span>
              <span className="w-px h-3 bg-[rgba(17,24,39,0.1)]" />
              <span className="flex items-center gap-1.5">
                <span className="text-[#dc2626] font-mono-data font-semibold leading-none">×</span>
                <span>Signal blocked</span>
              </span>
            </div>
          )}
        </div>

        <div className="w-[320px] border-l border-[rgba(17,24,39,0.08)] bg-white flex flex-col shrink-0 overflow-hidden">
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
