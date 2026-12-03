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
} from "lucide-react";

export default function SimulationPage() {
  useSimulationSocket();

  const latestFrame = useSimulationStore((s) => s.latestFrame);
  const isConnected = useSimulationStore((s) => s.isConnected);

  const [algorithm, setAlgorithm] = useState("r2c_mappo");
  const [policyMode, setPolicyMode] = useState<"heuristic" | "trained">("heuristic");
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
  const [checkpoints, setCheckpoints] = useState<Array<{ label: string; file_path: string; id: number | null }>>([]);
  const [selectedCkpt, setSelectedCkpt] = useState<string>("");

  useEffect(() => {
    fetchCheckpoints().then((list) => {
      setCheckpoints(list);
      if (list.length > 0) setSelectedCkpt(list[0].file_path);
    });
    handleReset();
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

  async function handleReset(override?: Partial<{
    alg: string;
    mode: "heuristic" | "trained";
    preset: string;
    channel: string;
    agents: number;
    seed: number;
    ckpt: string;
  }>) {
    setIsPlaying(true);
    const alg = override?.alg ?? algorithm;
    const mode = override?.mode ?? policyMode;
    const preset = override?.preset ?? layoutPreset;
    const ch = override?.channel ?? channelMode;
    const ag = override?.agents ?? numAgents;
    const sd = override?.seed ?? layoutSeed;
    const ckpt = override?.ckpt ?? selectedCkpt;
    try {
      await startSimulation({
        algorithm: alg,
        policy_mode: mode,
        checkpoint_path: mode === "trained" && ckpt ? ckpt : null,
        layout_preset: preset,
        channel_mode: ch,
        num_agents: ag,
        num_targets: ag,
        fps: 20,
        random_seed: sd,
      });
    } catch {}
  }

  async function handleSpeedChange(newSpeed: number) {
    setSpeed(newSpeed);
    try {
      await controlSimulation({ command: "resume", speed_multiplier: newSpeed });
    } catch {}
  }

  async function handleLoadCkpt(path: string) {
    setSelectedCkpt(path);
    setPolicyMode("trained");
    try {
      await loadSimulationCheckpoint({ checkpoint_path: path, algorithm });
    } catch {}
  }

  const selectedAgent =
    latestFrame?.agents?.find((a) => a.id === selectedRobotId) || latestFrame?.agents?.[0];
  const activePolicyMode = latestFrame?.policy_mode ?? policyMode;
  const pdrPct = latestFrame?.channel_stats
    ? (latestFrame.channel_stats.packet_delivery_ratio * 100).toFixed(1)
    : "100.0";

  return (
    <div className="flex-1 flex flex-col overflow-hidden bg-slate-50 select-none">
      {/* Top Simulation Control & KPI Toolbar */}
      <div className="min-h-14 px-4 py-2 bg-white border-b border-slate-200/80 flex flex-wrap items-center justify-between gap-2 text-slate-800 z-10 flex-shrink-0 shadow-xs">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 bg-slate-100/80 p-1 rounded-2xl border border-slate-200/70">
            <button
              onClick={togglePlay}
              className={`px-3 py-1.5 rounded-xl text-xs font-medium flex items-center gap-1.5 transition-all shadow-xs ${
                isPlaying ? "bg-amber-500 hover:bg-amber-600 text-white" : "bg-emerald-600 hover:bg-emerald-700 text-white"
              }`}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
              <span>{isPlaying ? "Pause" : "Play"}</span>
            </button>
            <button
              onClick={handleStep}
              className="p-1.5 rounded-xl bg-white border border-slate-200/80 hover:bg-slate-50 text-slate-700 shadow-xs"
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
              className="p-1.5 rounded-xl bg-white border border-slate-200/80 hover:bg-slate-50 text-slate-700 shadow-xs"
              title="New Procedural Layout Seed"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="flex items-center gap-1 bg-slate-100/80 p-1 rounded-2xl border border-slate-200/70 text-xs">
            {[0.5, 1.0, 2.0, 4.0].map((s) => (
              <button
                key={s}
                onClick={() => handleSpeedChange(s)}
                className={`px-2 py-0.5 rounded-xl text-[11px] font-medium ${
                  speed === s ? "bg-white text-blue-700 font-semibold shadow-xs border border-slate-200/80" : "text-slate-600"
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
            className="bg-white border border-slate-200/80 text-slate-800 text-xs font-medium rounded-2xl px-3 py-1.5 shadow-xs"
          >
            <option value="heuristic">Policy: Heuristic-A* Planner</option>
            <option value="trained">Policy: Trained Neural Checkpoint</option>
          </select>

          <select
            value={algorithm}
            onChange={(e) => {
              setAlgorithm(e.target.value);
              handleReset({ alg: e.target.value });
            }}
            className="bg-white border border-slate-200/80 text-slate-800 text-xs font-medium rounded-2xl px-3 py-1.5 shadow-xs"
          >
            <option value="r2c_mappo">R2C-MAPPO (Proposed)</option>
            <option value="dense_mappo">Dense MAPPO</option>
            <option value="ic3net_mappo">IC3Net-Style MAPPO</option>
            <option value="tarmac_mappo">TarMAC-Style MAPPO</option>
            <option value="tgn_apc_mappo">TGN-APC-Style MAPPO</option>
            <option value="mappo">MAPPO (No Comm)</option>
            <option value="ippo">IPPO</option>
          </select>

          <select
            value={layoutPreset}
            onChange={(e) => {
              setLayoutPreset(e.target.value);
              handleReset({ preset: e.target.value });
            }}
            className="bg-white border border-slate-200/80 text-slate-800 text-xs font-medium rounded-2xl px-2.5 py-1.5 shadow-xs"
          >
            <option value="small">Layout: Small</option>
            <option value="medium">Layout: Medium</option>
            <option value="large">Layout: Large</option>
            <option value="bottleneck">Layout: Bottleneck</option>
          </select>

          <select
            value={numAgents}
            onChange={(e) => {
              const n = parseInt(e.target.value, 10);
              setNumAgents(n);
              handleReset({ agents: n });
            }}
            className="bg-white border border-slate-200/80 text-slate-800 text-xs font-medium rounded-2xl px-2.5 py-1.5 shadow-xs"
          >
            {[2, 4, 6, 8].map((n) => (
              <option key={n} value={n}>{n} AMRs</option>
            ))}
          </select>

          {checkpoints.length > 0 && (
            <select
              value={selectedCkpt}
              onChange={(e) => handleLoadCkpt(e.target.value)}
              className="bg-white border border-blue-200 text-blue-800 text-xs font-medium rounded-2xl px-2.5 py-1.5 shadow-xs max-w-[200px]"
              title="Load Trained Checkpoint"
            >
              {checkpoints.map((c) => (
                <option key={c.file_path} value={c.file_path}>{c.label}</option>
              ))}
            </select>
          )}
        </div>

        {/* Right: Live Telemetry Badges */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <div className={`px-3 py-1 rounded-2xl border flex items-center gap-1.5 font-medium ${
            activePolicyMode === "trained"
              ? "bg-blue-50 border-blue-200 text-blue-800"
              : "bg-amber-50 border-amber-200 text-amber-800"
          }`}>
            <Cpu className="w-3.5 h-3.5" />
            <span>{activePolicyMode === "trained" ? "Trained Policy" : "Heuristic Mode"}</span>
          </div>

          <div className="px-3 py-1 rounded-2xl bg-slate-100 border border-slate-200/80 text-slate-700">
            Seed #{latestFrame?.layout_seed ?? layoutSeed} · Step {latestFrame?.step ?? 0}
          </div>

          <div className="px-3 py-1 rounded-2xl bg-emerald-50 border border-emerald-200/80 flex items-center gap-1 text-emerald-800">
            <Box className="w-3.5 h-3.5 text-emerald-600" />
            <strong>{latestFrame?.stats?.completed_orders ?? 0}</strong> Orders
          </div>

          <div className="px-3 py-1 rounded-2xl bg-blue-50 border border-blue-200/80 flex items-center gap-1 text-blue-800">
            <Radio className="w-3.5 h-3.5 text-blue-600" />
            <span>{latestFrame?.stats?.total_messages ?? 0} Msgs · PDR {pdrPct}%</span>
          </div>

          <div className="px-3 py-1 rounded-2xl bg-emerald-50 border border-emerald-200/80 flex items-center gap-1 text-emerald-800">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
            <strong>{latestFrame?.stats?.total_collisions ?? 0}</strong> Colls
          </div>
        </div>
      </div>

      {/* Main Viewport */}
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
          <div className="absolute top-3 left-3 flex items-center gap-1.5 bg-white/95 backdrop-blur-md p-1 rounded-2xl border border-slate-200/80 shadow-xs text-[11px]">
            {(["Isometric", "Top-Down", "Agent-POV"] as CameraMode[]).map((m) => (
              <button
                key={m}
                onClick={() => setViewMode(m)}
                className={`px-2.5 py-1 rounded-xl font-medium ${
                  viewMode === m ? "bg-blue-600 text-white" : "text-slate-600 hover:bg-slate-100"
                }`}
              >
                {m}
              </button>
            ))}
            <button
              onClick={() => setShowRays((v) => !v)}
              className={`px-2.5 py-1 rounded-xl font-medium border ${
                showRays ? "bg-emerald-50 text-emerald-700 border-emerald-200" : "text-slate-500 border-slate-200"
              }`}
            >
              LiDAR
            </button>
            <button
              onClick={() => setShowRF((v) => !v)}
              className={`px-2.5 py-1 rounded-xl font-medium border ${
                showRF ? "bg-blue-50 text-blue-700 border-blue-200" : "text-slate-500 border-slate-200"
              }`}
            >
              RF Links
            </button>
          </div>
          <div className="absolute bottom-3 left-3 px-3 py-1.5 rounded-2xl bg-white/95 backdrop-blur-md border border-slate-200/80 flex items-center gap-2 text-xs text-slate-700 shadow-xs pointer-events-none">
            <div className={`w-2 h-2 rounded-full ${isConnected ? "bg-emerald-500 animate-pulse" : "bg-amber-500"}`} />
            <span className="font-medium text-slate-800">
              {isConnected ? "Live 20 Hz Telemetry" : "Connecting..."}
            </span>
          </div>
        </div>

        <div className="w-[340px] border-l border-slate-200/80 bg-white flex flex-col flex-shrink-0 overflow-hidden shadow-xs">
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
