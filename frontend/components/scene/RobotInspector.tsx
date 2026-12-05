"use client";

import {
  Battery,
  Compass,
  Box,
  Radio,
  Navigation,
  ShieldAlert,
  Clock,
} from "lucide-react";
import { AgentData } from "@/types";

interface RobotInspectorProps {
  selectedRobotId: string;
  onSelectRobot?: (id: string) => void;
  agent?: AgentData;
  allAgents?: AgentData[];
}

export function RobotInspector({
  selectedRobotId,
  onSelectRobot,
  agent,
  allAgents = [],
}: RobotInspectorProps) {
  const robotIndex = selectedRobotId.startsWith("agent_")
    ? parseInt(selectedRobotId.replace("agent_", ""), 10)
    : 0;
  const robotName = `AMR-${String(robotIndex + 1).padStart(2, "0")}`;

  const posX = agent?.raw_pos ? agent.raw_pos[0].toFixed(2) : (agent?.position?.x ?? 0).toFixed(2);
  const posY = agent?.raw_pos ? agent.raw_pos[1].toFixed(2) : (agent?.position?.y ?? 0).toFixed(2);
  const headingDeg = agent?.heading !== undefined ? ((agent.heading * 180) / Math.PI).toFixed(1) : "0.0";
  const speedVal = agent?.speed !== undefined ? agent.speed.toFixed(3) : "0.000";
  const batteryPct = agent?.battery !== undefined ? Math.round(agent.battery) : 100;
  const isTransmitting = agent?.communication?.sent ?? false;
  const cargoLoaded = agent?.cargo_loaded ?? false;

  const mission = agent?.mission;
  const orderId = mission?.order_id ?? "--";
  const taskPhase = mission?.phase ?? "IDLE";
  const targetStation = mission?.cargo_loaded
    ? (mission as any)?.delivery_station_id ?? "DOCK"
    : (mission as any)?.pickup_station_id ?? "RACK";

  const r2c = agent?.r2c;
  const gateProb = r2c?.gate_prob ?? (isTransmitting ? 1.0 : 0.0);
  const riskScore = r2c?.risk ?? 0.0;
  const meanAoiMs = r2c?.mean_aoi_ms ?? 0.0;
  const meanUnc = r2c?.mean_uncertainty ?? 0.0;
  const meanRel = r2c?.mean_link_rel ?? 1.0;
  const kSelected = r2c?.k ?? (agent?.communication?.recipients?.length ?? 0);
  const totalAgentColls =
    (agent?.collisions?.agents?.length ?? 0) + (agent?.collisions?.obstacles?.length ?? 0);

  const fleetIds = allAgents.map((a) => a.id);

  if (fleetIds.length === 0 || !agent) {
    return (
      <aside className="w-full h-full bg-white flex flex-col items-center justify-center p-6 text-center text-slate-500">
        <Radio className="w-7 h-7 text-slate-300 mb-2" />
        <p className="text-xs font-semibold text-slate-700">Awaiting Telemetry</p>
        <p className="text-[11px] text-slate-400 mt-1">
          Start or connect to the backend simulation stream to inspect active AMR kinematics, tasks, and R2C-MAPPO link metrics.
        </p>
      </aside>
    );
  }

  return (
    <aside className="w-full h-full bg-white flex flex-col select-none text-slate-800 overflow-y-auto">
      <div className="p-4 border-b border-slate-200/80 flex items-center justify-between bg-white">
        <div className="flex items-center gap-2.5">
          <div className="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-pulse shadow-xs" />
          <span className="text-sm font-semibold text-slate-900 tracking-tight">
            {robotName} Telemetry
          </span>
        </div>
        <span className="px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-700 text-[11px] font-medium border border-emerald-200/80 shadow-xs">
          Autonomous
        </span>
      </div>

      {/* Variable Fleet Unit Selector */}
      <div className="p-3.5 border-b border-slate-200/80 bg-slate-50/50">
        <div className="text-[11px] font-medium text-slate-500 mb-2 flex items-center justify-between">
          <span>Active Fleet ({fleetIds.length} Units)</span>
          <span className="text-blue-700 font-semibold">{robotName}</span>
        </div>
        <div className="grid grid-cols-4 gap-1.5">
          {fleetIds.map((id, idx) => {
            const isSelected = selectedRobotId === id;
            return (
              <button
                key={id}
                onClick={() => onSelectRobot && onSelectRobot(id)}
                className={`py-1.5 text-xs font-medium rounded-xl border transition-all ${
                  isSelected
                    ? "bg-blue-600 text-white border-blue-600 shadow-xs font-semibold"
                    : "bg-white text-slate-700 border-slate-200/80 hover:bg-slate-100 hover:text-slate-900"
                }`}
              >
                AMR-{String(idx + 1).padStart(2, "0")}
              </button>
            );
          })}
        </div>
      </div>

      <div className="p-4 space-y-3.5 text-xs">
        <div className="p-4 rounded-2xl bg-slate-50/80 border border-slate-200/70 space-y-2.5 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-700 font-medium flex items-center gap-1.5">
              <Battery className="w-4 h-4 text-emerald-600" />
              <span>Battery Pack</span>
            </span>
            <span className="font-semibold text-emerald-700">{batteryPct}%</span>
          </div>
          <div className="w-full bg-slate-200/80 h-2 rounded-full overflow-hidden">
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                batteryPct > 40 ? "bg-emerald-500" : batteryPct > 20 ? "bg-amber-500" : "bg-red-500"
              }`}
              style={{ width: `${batteryPct}%` }}
            />
          </div>
        </div>

        <div className="p-4 rounded-2xl bg-slate-50/80 border border-slate-200/70 space-y-2.5 shadow-xs">
          <div className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
            <Navigation className="w-3.5 h-3.5 text-blue-600" />
            <span>Kinematics &amp; Position</span>
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="bg-white p-2.5 rounded-xl border border-slate-200/70 shadow-xs">
              <span className="text-slate-400 block text-[10px] font-medium">WORLD COORDS</span>
              <span className="font-semibold text-slate-900 mt-0.5 block">
                {posX}, {posY}
              </span>
            </div>
            <div className="bg-white p-2.5 rounded-xl border border-slate-200/70 shadow-xs">
              <span className="text-slate-400 block text-[10px] font-medium">SPEED</span>
              <span className="font-semibold text-slate-900 mt-0.5 block">
                {speedVal} u/step
              </span>
            </div>
            <div className="bg-white p-2.5 rounded-xl border border-slate-200/70 col-span-2 flex items-center justify-between shadow-xs">
              <span className="text-slate-500 text-[11px] flex items-center gap-1">
                <Compass className="w-3.5 h-3.5 text-blue-600" /> Heading Angle
              </span>
              <span className="font-semibold text-slate-900">{headingDeg}°</span>
            </div>
          </div>
        </div>

        <div className="p-4 rounded-2xl bg-slate-50/80 border border-slate-200/70 space-y-2.5 shadow-xs">
          <div className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
            <Box className="w-3.5 h-3.5 text-amber-600" />
            <span>Active Logistics Mission</span>
          </div>
          <div className="space-y-2 text-xs">
            <div className="flex justify-between py-1 border-b border-slate-200/60">
              <span className="text-slate-500">Order Reference:</span>
              <span className="font-semibold text-slate-900">#{orderId}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-200/60">
              <span className="text-slate-500">Target Station:</span>
              <span className="font-semibold text-blue-700 uppercase">{targetStation}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-200/60">
              <span className="text-slate-500">Fulfillment Phase:</span>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-amber-50 text-amber-800 border border-amber-200/80">
                {taskPhase}
              </span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-500">Top-Deck Cargo:</span>
              <span className="font-medium text-slate-800">
                {cargoLoaded ? "Loaded Carton" : "Empty Platform"}
              </span>
            </div>
          </div>
        </div>

        {/* R2C-MAPPO Communication, Risk & AoI Telemetry */}
        <div className="p-4 rounded-2xl bg-blue-50/40 border border-blue-200/60 space-y-2.5 shadow-xs">
          <div className="text-xs font-semibold text-blue-900 flex items-center gap-1.5">
            <Radio className="w-3.5 h-3.5 text-blue-600" />
            <span>R2C-MAPPO Link &amp; AoI State</span>
          </div>

          <div className="space-y-2 text-xs">
            <div className="p-2.5 rounded-xl bg-white border border-blue-200/60 shadow-xs">
              <div className="flex justify-between text-[11px] mb-1">
                <span className="text-slate-500 font-medium">Trigger Probability</span>
                <span className="text-blue-700 font-semibold">p = {gateProb.toFixed(2)}</span>
              </div>
              <div className="w-full bg-slate-100 h-1.5 rounded-full overflow-hidden">
                <div
                  className="h-full bg-blue-600 rounded-full transition-all"
                  style={{ width: `${Math.round(gateProb * 100)}%` }}
                />
              </div>
            </div>

            <div className="flex justify-between py-1 border-b border-blue-200/40">
              <span className="text-slate-600 flex items-center gap-1">
                <ShieldAlert className="w-3 h-3 text-amber-600" /> Interaction Risk:
              </span>
              <span className="font-semibold text-slate-900">{riskScore.toFixed(3)}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-blue-200/40">
              <span className="text-slate-600">Selected Recipients (K):</span>
              <span className="font-semibold text-blue-700">
                {isTransmitting ? `${kSelected} (${agent?.communication?.recipients?.join(", ")})` : "0 (Silent)"}
              </span>
            </div>
            <div className="flex justify-between py-1 border-b border-blue-200/40">
              <span className="text-slate-600 flex items-center gap-1">
                <Clock className="w-3 h-3 text-blue-600" /> Mean Cache AoI:
              </span>
              <span className="font-semibold text-slate-900">{meanAoiMs.toFixed(0)} ms (σ={meanUnc.toFixed(2)})</span>
            </div>
            <div className="flex justify-between py-1 border-b border-blue-200/40">
              <span className="text-slate-600">Causal Link Reliability:</span>
              <span className="font-semibold text-emerald-700">{(meanRel * 100).toFixed(1)}%</span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-600">Step Collisions:</span>
              <span className={`font-semibold ${totalAgentColls > 0 ? "text-red-600" : "text-emerald-700"}`}>
                {totalAgentColls}
              </span>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
}
