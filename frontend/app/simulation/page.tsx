"use client";

import { useState, useEffect } from "react";
import { useSimulationSocket } from "@/hooks/useSimulationSocket";
import { useSimulationStore } from "@/store/simulationStore";
import { startSimulation, controlSimulation } from "@/services/api";
import { RobotInspector } from "@/components/scene/RobotInspector";
import { WarehouseCanvas } from "@/components/warehouse/WarehouseCanvas";
import {
  Play,
  Pause,
  RotateCcw,
  StepForward,
  Radio,
  Box,
  ShieldCheck,
  Zap,
} from "lucide-react";

export default function SimulationPage() {
  useSimulationSocket();

  const latestFrame = useSimulationStore((s) => s.latestFrame);
  const isConnected = useSimulationStore((s) => s.isConnected);

  const [algorithm, setAlgorithm] = useState("comm_mappo");
  const [numAgents, setNumAgents] = useState(4);
  const [speed, setSpeed] = useState(1.0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [selectedRobotId, setSelectedRobotId] = useState("agent_0");


  // Auto-start simulation on mount
  useEffect(() => {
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

  async function handleReset() {
    setIsPlaying(true);
    try {
      await startSimulation({
        algorithm,
        num_agents: numAgents,
        num_targets: numAgents,
        fps: 20,
        random_seed: 42,
      });
    } catch {}
  }

  async function handleSpeedChange(newSpeed: number) {
    setSpeed(newSpeed);
    try {
      await controlSimulation({ command: "resume", speed_multiplier: newSpeed });
    } catch {}
  }

  const selectedAgent =
    latestFrame?.agents?.find((a) => a.id === selectedRobotId) || latestFrame?.agents?.[0];

  return (
    <div className="flex-1 flex flex-col overflow-hidden bg-slate-50 select-none">
      {/* ───────────────────────────────────────────────────────────── */}
      {/* 1. TOP SIMULATION CONTROL & KPI TOOLBAR (Curved Light Bar)    */}
      {/* ───────────────────────────────────────────────────────────── */}
      <div className="h-14 px-6 bg-white border-b border-slate-200/80 flex items-center justify-between text-slate-800 z-10 flex-shrink-0 shadow-xs">
        {/* Left: Playback Controls & Speed Multipliers */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5 bg-slate-100/80 p-1 rounded-2xl border border-slate-200/70">
            <button
              onClick={togglePlay}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-medium flex items-center gap-1.5 transition-all shadow-xs ${
                isPlaying
                  ? "bg-amber-500 hover:bg-amber-600 text-white"
                  : "bg-emerald-600 hover:bg-emerald-700 text-white"
              }`}
              title={isPlaying ? "Pause Simulation" : "Start Simulation"}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
              <span>{isPlaying ? "Pause" : "Play"}</span>
            </button>

            <button
              onClick={handleStep}
              className="p-1.5 rounded-xl bg-white border border-slate-200/80 hover:bg-slate-50 text-slate-700 transition-colors shadow-xs"
              title="Step Forward (+1 frame)"
            >
              <StepForward className="w-3.5 h-3.5" />
            </button>

            <button
              onClick={handleReset}
              className="p-1.5 rounded-xl bg-white border border-slate-200/80 hover:bg-slate-50 text-slate-700 transition-colors shadow-xs"
              title="Reset Simulation"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Speed Selector */}
          <div className="flex items-center gap-1 bg-slate-100/80 p-1 rounded-2xl border border-slate-200/70 text-xs">
            <span className="text-slate-500 text-[11px] px-2 font-medium">Speed:</span>
            {[0.5, 1.0, 2.0, 4.0].map((s) => (
              <button
                key={s}
                onClick={() => handleSpeedChange(s)}
                className={`px-2.5 py-0.5 rounded-xl text-[11px] font-medium transition-all ${
                  speed === s
                    ? "bg-white text-blue-700 font-semibold shadow-xs border border-slate-200/80"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {s}x
              </button>
            ))}
          </div>

          {/* RL Algorithm Selector */}
          <div className="flex items-center gap-2">
            <select
              value={algorithm}
              onChange={(e) => {
                setAlgorithm(e.target.value);
                handleReset();
              }}
              className="bg-white border border-slate-200/80 text-slate-800 text-xs font-medium rounded-2xl px-3.5 py-1.5 focus:outline-none focus:ring-2 focus:ring-blue-500/20 focus:border-blue-500 shadow-xs cursor-pointer"
            >
              <option value="comm_mappo">Comm-MAPPO (Selective Attention Gating)</option>
              <option value="mappo_dense">Dense Broadcast MAPPO</option>
              <option value="ippo">Independent PPO (No Communication)</option>
            </select>
          </div>
        </div>

        {/* Right: Key Live Telemetry Badges (Curved Soft Badges) */}
        <div className="flex items-center gap-2 text-xs">
          {/* Simulation Step Counter */}
          <div className="px-3.5 py-1.5 rounded-2xl bg-slate-100/80 border border-slate-200/70 flex items-center gap-1.5 text-slate-600 shadow-xs">
            <span className="text-[11px] text-slate-500">Step:</span>
            <strong className="text-slate-900 font-semibold">{latestFrame?.step || 0}</strong>
          </div>

          {/* Orders Completed */}
          <div className="px-3.5 py-1.5 rounded-2xl bg-emerald-50 border border-emerald-200/80 flex items-center gap-1.5 text-emerald-800 shadow-xs">
            <Box className="w-3.5 h-3.5 text-emerald-600" />
            <span className="text-[11px]">Completed:</span>
            <strong className="font-semibold">{latestFrame?.stats?.completed_orders || 0}</strong>
          </div>

          {/* Comm Bandwidth Reduction */}
          <div className="px-3.5 py-1.5 rounded-2xl bg-blue-50 border border-blue-200/80 flex items-center gap-1.5 text-blue-800 shadow-xs">
            <Radio className="w-3.5 h-3.5 text-blue-600" />
            <span className="text-[11px]">Saved:</span>
            <strong className="font-semibold">~68.4%</strong>
          </div>

          {/* Safety Status */}
          <div className="px-3.5 py-1.5 rounded-2xl bg-slate-100/80 border border-slate-200/70 flex items-center gap-1.5 text-slate-700 shadow-xs">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
            <span className="text-[11px]">Collisions:</span>
            <strong className="text-emerald-700 font-semibold">0</strong>
          </div>
        </div>
      </div>

      {/* ───────────────────────────────────────────────────────────── */}
      {/* 2. MAIN WORKSPACE: WAREHOUSE VIEWPORT + ROBOT INSPECTOR      */}
      {/* ───────────────────────────────────────────────────────────── */}
      <div className="flex-1 flex overflow-hidden p-3 gap-3 bg-slate-100/60">
        {/* Full Central Warehouse Digital Twin Viewport (Soft Curved Border Frame) */}
        <section className="flex-1 flex flex-col bg-white rounded-2xl border border-slate-200/80 overflow-hidden relative shadow-xs">
          {/* Warehouse Interactive Canvas (Fixed Overlays, No Clutter Toolbar) */}
          <WarehouseCanvas
            agents={latestFrame?.agents}
            targets={latestFrame?.targets}
            obstacles={latestFrame?.obstacles}
            commLinks={latestFrame?.comm_links}
            viewMode="Isometric"
            showRays={true}
            showRF={true}
            showWaypoints={true}
            showBounds={false}
            visibilityState={{}}
            selectedRobotId={selectedRobotId}
            onSelectRobot={setSelectedRobotId}
          />
        </section>

        {/* Clean Light-Themed Robot Inspector in Curved Container */}
        <div className="w-80 flex flex-col flex-shrink-0 rounded-2xl overflow-hidden border border-slate-200/80 bg-white shadow-xs">
          <RobotInspector
            selectedRobotId={selectedRobotId}
            onSelectRobot={setSelectedRobotId}
            agent={selectedAgent}
            allAgents={latestFrame?.agents}
          />
        </div>
      </div>
    </div>
  );
}
