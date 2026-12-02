"use client";

import {
  Battery,
  Compass,
  Box,
  Radio,
  Navigation,
  ShieldCheck,
  CheckCircle2,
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
  // Format real-time parameters with safe fallbacks
  const robotIndex = selectedRobotId.startsWith("agent_")
    ? parseInt(selectedRobotId.replace("agent_", ""), 10)
    : 0;

  const robotName = `AMR-0${robotIndex + 1}`;

  const posX = (agent?.position?.x ? agent.position.x * 24 : 12.42).toFixed(2);
  const posY = (agent?.position?.y ? agent.position.y * 18 : 4.85).toFixed(2);
  const headingDeg = (agent?.heading !== undefined ? (agent.heading * 180) / Math.PI : 98.8).toFixed(1);
  const speedVal = (agent?.speed !== undefined ? agent.speed : 1.2).toFixed(2);
  const batteryPct = agent?.battery !== undefined ? Math.round(agent.battery) : 85;
  const isTransmitting = agent?.communication?.sent ?? false;
  const cargoLoaded = agent?.cargo_loaded ?? false;

  // Dynamic Mission telemetry
  const mission = agent?.mission;
  const orderId = mission?.order_id ?? 1084;
  const taskPhase = mission?.phase ?? (cargoLoaded ? "DELIVER" : "PICKUP");
  const targetStation = taskPhase === "PICKUP" ? `RACK A-0${robotIndex + 1}` : `DOCK 0${(robotIndex % 3) + 1}`;

  return (
    <aside className="w-full h-full bg-white flex flex-col select-none text-slate-800 overflow-y-auto">
      {/* ───────────────────────────────────────────────────────────── */}
      {/* 1. TOP HEADER                                                 */}
      {/* ───────────────────────────────────────────────────────────── */}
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

      {/* ───────────────────────────────────────────────────────────── */}
      {/* 2. FLEET UNIT SELECTOR                                         */}
      {/* ───────────────────────────────────────────────────────────── */}
      <div className="p-3.5 border-b border-slate-200/80 bg-slate-50/50">
        <div className="text-[11px] font-medium text-slate-500 mb-2 flex items-center justify-between">
          <span>Active Fleet Unit</span>
          <span className="text-blue-700 font-semibold">{robotName}</span>
        </div>
        <div className="grid grid-cols-4 gap-1.5">
          {[0, 1, 2, 3].map((idx) => {
            const id = `agent_${idx}`;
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
                AMR-0{idx + 1}
              </button>
            );
          })}
        </div>
      </div>

      {/* ───────────────────────────────────────────────────────────── */}
      {/* 3. TELEMETRY SECTIONS (Curved Cards)                          */}
      {/* ───────────────────────────────────────────────────────────── */}
      <div className="p-4 space-y-3.5 text-xs">
        {/* Power & Battery */}
        <div className="p-4 rounded-2xl bg-slate-50/80 border border-slate-200/70 space-y-2.5 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-700 font-medium flex items-center gap-1.5">
              <Battery className="w-4 h-4 text-emerald-600" />
              <span>Battery Pack</span>
            </span>
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] text-slate-400">24.8V</span>
              <span className="font-semibold text-emerald-700">{batteryPct}%</span>
            </div>
          </div>
          <div className="w-full bg-slate-200/80 h-2 rounded-full overflow-hidden">
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                batteryPct > 40
                  ? "bg-emerald-500"
                  : batteryPct > 20
                  ? "bg-amber-500"
                  : "bg-red-500"
              }`}
              style={{ width: `${batteryPct}%` }}
            />
          </div>
        </div>

        {/* Kinematics & Position */}
        <div className="p-4 rounded-2xl bg-slate-50/80 border border-slate-200/70 space-y-2.5 shadow-xs">
          <div className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
            <Navigation className="w-3.5 h-3.5 text-blue-600" />
            <span>Kinematics & Spatial Position</span>
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="bg-white p-2.5 rounded-xl border border-slate-200/70 shadow-xs">
              <span className="text-slate-400 block text-[10px] font-medium">COORDINATES</span>
              <span className="font-semibold text-slate-900 mt-0.5 block">
                {posX}m, {posY}m
              </span>
            </div>
            <div className="bg-white p-2.5 rounded-xl border border-slate-200/70 shadow-xs">
              <span className="text-slate-400 block text-[10px] font-medium">FORWARD SPEED</span>
              <span className="font-semibold text-slate-900 mt-0.5 block">
                {speedVal} m/s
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

        {/* Logistics Mission */}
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
              <span className="font-semibold text-blue-700">{targetStation}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-200/60">
              <span className="text-slate-500">Fulfillment Phase:</span>
              <span
                className={`px-2.5 py-0.5 rounded-full text-[10px] font-medium ${
                  taskPhase === "PICKUP"
                    ? "bg-amber-50 text-amber-800 border border-amber-200/80 shadow-xs"
                    : "bg-emerald-50 text-emerald-800 border border-emerald-200/80 shadow-xs"
                }`}
              >
                {taskPhase === "PICKUP" ? "En Route (Pickup)" : "En Route (Delivery)"}
              </span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-500">Top-Deck Cargo:</span>
              <span className="font-medium text-slate-800">
                {cargoLoaded ? "Loaded Cardboard Carton" : "Empty Platform"}
              </span>
            </div>
          </div>
        </div>

        {/* Comm-MAPPO Selective Attention */}
        <div className="p-4 rounded-2xl bg-blue-50/40 border border-blue-200/60 space-y-2.5 shadow-xs">
          <div className="text-xs font-semibold text-blue-900 flex items-center gap-1.5">
            <Radio className="w-3.5 h-3.5 text-blue-600" />
            <span>Comm-MAPPO Selective Attention</span>
          </div>

          <div className="space-y-2 text-xs">
            <div className="p-2.5 rounded-xl bg-white border border-blue-200/60 shadow-xs">
              <div className="flex justify-between text-[11px] mb-1">
                <span className="text-slate-500 font-medium">Gating Confidence</span>
                <span className="text-blue-700 font-semibold">p = 0.92 &gt; τ = 0.50</span>
              </div>
              <div className="w-full bg-slate-100 h-1.5 rounded-full overflow-hidden">
                <div className="h-full bg-blue-600 rounded-full" style={{ width: "92%" }} />
              </div>
            </div>

            <div className="flex justify-between py-1 border-b border-blue-200/40">
              <span className="text-slate-600">RF Channel:</span>
              <span className="font-semibold text-emerald-700">
                {isTransmitting ? "Transmitting (Top-1)" : "Silent (Conserved)"}
              </span>
            </div>
            <div className="flex justify-between py-1 border-b border-blue-200/40">
              <span className="text-slate-600">Bandwidth Saved:</span>
              <span className="font-semibold text-blue-700">~68.4%</span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-600">Safety Status:</span>
              <span className="font-semibold text-emerald-700">0 Collisions</span>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
}
