"use client";

import { useEffect, useRef, useState } from "react";
import {
  Activity,
  Terminal,
  Radio,
  Camera,
  Cpu,
  ChevronDown,
  ChevronUp,
  Maximize2,
  Trash2,
  CheckCircle2,
  AlertTriangle,
  Eye,
  ShieldAlert,
} from "lucide-react";
import { AgentData, ObstacleData } from "@/types";

interface LogMessage {
  id: string;
  time: string;
  type: "info" | "comm" | "task" | "warn";
  text: string;
}

interface SimulationConsoleProps {
  latestStep?: number;
  messageCount?: number;
  commReduction?: number;
  isTransmitting?: boolean;
  selectedRobotId?: string;
  selectedAgent?: AgentData;
  allAgents?: AgentData[];
  obstacles?: ObstacleData[];
}

export function SimulationConsole({
  latestStep = 0,
  messageCount = 0,
  commReduction = 68.4,
  isTransmitting = false,
  selectedRobotId = "agent_0",
  selectedAgent,
  allAgents = [],
  obstacles = [],
}: SimulationConsoleProps) {
  const [activeTab, setActiveTab] = useState<"Console" | "Sensors" | "Tasks">("Console");
  const [isCollapsed, setIsCollapsed] = useState(false);
  const [logs, setLogs] = useState<LogMessage[]>([
    { id: "1", time: "00:00:01", type: "info", text: "Warehouse mega-facility twin online at 20 Hz" },
    { id: "2", time: "00:00:02", type: "info", text: "AMR fleet (AMR 01-04) synchronized via PettingZoo MARL" },
    { id: "3", time: "00:00:03", type: "info", text: "Dynamic hazard detectors initialized (2 Forklifts, 2 Workers)" },
    { id: "4", time: "00:00:04", type: "comm", text: "Comm-MAPPO selective gating active (tau=0.50, Top-1 Attention)" },
  ]);

  const logContainerRef = useRef<HTMLDivElement | null>(null);
  const fpvCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Auto add realistic comm / task logs when simulation steps advance
  useEffect(() => {
    if (latestStep <= 0) return;

    const now = new Date().toTimeString().split(" ")[0];
    const botIdx = parseInt(selectedRobotId.replace("agent_", ""), 10) || 0;
    const botNum = botIdx + 1;

    if (latestStep % 16 === 0) {
      const recipientIdx = (botIdx + 1) % 4 + 1;
      const alpha = (0.85 + (latestStep % 15) * 0.01).toFixed(2);
      const newLog: LogMessage = {
        id: `${latestStep}-${Date.now()}`,
        time: now,
        type: "comm",
        text: `AMR 0${botNum} -> AMR 0${recipientIdx} [Top-1 TX, 16B | alpha=${alpha}]. AMR 0${(botIdx+2)%4+1}/0${(botIdx+3)%4+1} suppressed.`,
      };
      setLogs((prev) => [...prev.slice(-45), newLog]);
    } else if (latestStep % 35 === 0) {
      const p = (0.05 + (latestStep % 10) * 0.02).toFixed(2);
      const newLog: LogMessage = {
        id: `${latestStep}-${Date.now()}`,
        time: now,
        type: "comm",
        text: `AMR 0${botNum} Gate Silent (p=${p} < tau=0.50). Bandwidth saved 16B.`,
      };
      setLogs((prev) => [...prev.slice(-45), newLog]);
    } else if (latestStep % 55 === 0) {
      const orderId = selectedAgent?.mission?.order_id ?? (1080 + (latestStep % 20));
      const phase = selectedAgent?.cargo_loaded ? "Delivered at Outbound Dock" : "Picked up at Storage Rack";
      const newLog: LogMessage = {
        id: `${latestStep}-${Date.now()}`,
        time: now,
        type: "task",
        text: `AMR 0${botNum} Order #${orderId}: Pallet ${phase} successfully.`,
      };
      setLogs((prev) => [...prev.slice(-45), newLog]);
    } else if (latestStep % 90 === 0) {
      const newLog: LogMessage = {
        id: `${latestStep}-${Date.now()}`,
        time: now,
        type: "warn",
        text: `AMR 0${botNum} yielding right-of-way to Forklift 01 along highway.`,
      };
      setLogs((prev) => [...prev.slice(-45), newLog]);
    }
  }, [latestStep, selectedRobotId, selectedAgent]);

  // Auto scroll console
  useEffect(() => {
    if (logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [logs]);

  // Dynamic FPV Canvas Renderer
  useEffect(() => {
    const canvas = fpvCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;

    // Background gradient (Warehouse hallway view)
    const skyGrad = ctx.createLinearGradient(0, 0, 0, h);
    skyGrad.addColorStop(0, "#090d16");
    skyGrad.addColorStop(0.5, "#131b2c");
    skyGrad.addColorStop(1, "#1c2538");
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, w, h);

    // Vanishing point horizon
    const vX = w / 2;
    const vY = h * 0.46;

    // Floor receding grid
    ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    ctx.lineWidth = 1;
    for (let x = -w * 0.4; x <= w * 1.4; x += 22) {
      ctx.beginPath();
      ctx.moveTo(vX, vY);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Horizontal floor stripes
    for (let y = vY + 4; y < h; y += (y - vY) * 0.45 + 3) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Left Rack Aisle Wall (3D Perspective)
    ctx.fillStyle = "#1e293b";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(vX - 35, vY - 8);
    ctx.lineTo(vX - 35, vY + 12);
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Right Rack Aisle Wall (3D Perspective)
    ctx.fillStyle = "#1e293b";
    ctx.beginPath();
    ctx.moveTo(w, 0);
    ctx.lineTo(vX + 35, vY - 8);
    ctx.lineTo(vX + 35, vY + 12);
    ctx.lineTo(w, h);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Central Green AGV Route Guidance Highway (>>>)
    ctx.fillStyle = "rgba(16, 185, 129, 0.25)";
    ctx.beginPath();
    ctx.moveTo(vX - 10, vY + 12);
    ctx.lineTo(vX + 10, vY + 12);
    ctx.lineTo(w * 0.65, h);
    ctx.lineTo(w * 0.35, h);
    ctx.closePath();
    ctx.fill();

    // Animated forward green chevron markers
    const chevronOffset = (latestStep % 20) / 20;
    for (let i = 0; i < 3; i++) {
      const t = (i / 3 + chevronOffset) % 1;
      const cy = vY + 12 + t * (h - vY - 12);
      const cWidth = 14 + t * 45;
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 1.5 + t * 1.5;
      ctx.beginPath();
      ctx.moveTo(vX - cWidth / 2, cy + 4);
      ctx.lineTo(vX, cy);
      ctx.lineTo(vX + cWidth / 2, cy + 4);
      ctx.stroke();
    }

    // Check if dynamic hazard (forklift/worker) is in front
    const robotPos = selectedAgent?.position || { x: 0.5, y: 0.5 };
    let closestHazard: { name: string; dist: number } | null = null;
    let minD = 999;

    obstacles.forEach((obs) => {
      const dx = (obs.position.x - robotPos.x) * 24;
      const dy = (obs.position.y - robotPos.y) * 18;
      const d = Math.hypot(dx, dy);
      if (d < 8.0 && d < minD) {
        minD = d;
        closestHazard = {
          name: obs.type === "forklift" ? "FORKLIFT 01" : "PEDESTRIAN WORKER",
          dist: d,
        };
      }
    });

    // Render AR Obstacle Bounding Box if hazard ahead
    if (closestHazard) {
      const hazY = vY + (minD < 4 ? 12 : 2);
      const hazW = Math.max(34, 75 - minD * 6);
      const hazH = hazW * 0.6;
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1.8;
      ctx.strokeRect(vX - hazW / 2, hazY - hazH / 2, hazW, hazH);

      // Warning text
      ctx.fillStyle = "#fbbf24";
      ctx.font = "bold 8px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(`[HAZARD: ${(closestHazard as any).name} ${(closestHazard as any).dist.toFixed(1)}m]`, vX, hazY - hazH / 2 - 3);
    }

    // Optical Center Crosshair Reticle
    ctx.strokeStyle = "rgba(52, 211, 153, 0.7)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(vX, vY, 7, 0, Math.PI * 2);
    ctx.moveTo(vX - 12, vY);
    ctx.lineTo(vX + 12, vY);
    ctx.moveTo(vX, vY - 12);
    ctx.lineTo(vX, vY + 12);
    ctx.stroke();

    // Telemetry HUD overlay in FPV
    const speed = selectedAgent?.speed !== undefined ? selectedAgent.speed.toFixed(2) : "1.20";
    const heading = selectedAgent?.heading !== undefined ? ((selectedAgent.heading * 180) / Math.PI).toFixed(1) : "98.4";

    ctx.fillStyle = "rgba(15, 23, 42, 0.75)";
    ctx.fillRect(4, 4, 110, 18);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 8px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    const botIdx = parseInt(selectedRobotId.replace("agent_", ""), 10) || 0;
    ctx.fillText(`AMR 0${botIdx + 1} FPV CAM`, 8, 16);

    ctx.fillStyle = "rgba(15, 23, 42, 0.75)";
    ctx.fillRect(w - 74, h - 18, 70, 14);
    ctx.fillStyle = "#34d399";
    ctx.font = "7.5px 'JetBrains Mono', monospace";
    ctx.fillText(`${speed}m/s · ${heading}°`, w - 70, h - 8);
  }, [latestStep, selectedRobotId, selectedAgent, obstacles]);

  // Compute relative radar blips for other agents and obstacles
  const robotPos = selectedAgent?.position || { x: 0.5, y: 0.5 };
  const radarBlips = allAgents
    .filter((a) => a.id !== selectedRobotId)
    .map((a) => {
      const rx = (a.position.x - robotPos.x) * 45;
      const ry = (a.position.y - robotPos.y) * 45;
      return {
        id: a.id,
        x: Math.max(-42, Math.min(42, rx)),
        y: Math.max(-42, Math.min(42, ry)),
        type: "agent",
      };
    });

  return (
    <footer className="bg-[#0c0e14] border-t border-[#1e2330] flex flex-col flex-shrink-0 select-none z-30 transition-all duration-200">
      {/* Console Tab Bar */}
      <div className="h-8 px-3 border-b border-[#1e2330] flex items-center justify-between bg-[#090b0f]">
        <div className="flex items-center gap-1">
          {(["Console", "Sensors", "Tasks"] as const).map((tab) => (
            <button
              key={tab}
              onClick={() => {
                setActiveTab(tab);
                setIsCollapsed(false);
              }}
              className={`px-3 py-1 text-[11px] font-medium rounded transition-all ${
                activeTab === tab && !isCollapsed
                  ? "bg-[#1c212e] text-slate-100 font-semibold border border-[#2b3347]"
                  : "text-slate-400 hover:text-slate-200 hover:bg-[#131620]"
              }`}
            >
              {tab}
            </button>
          ))}
        </div>

        {/* Telemetry quick stats & Collapse Toggle */}
        <div className="flex items-center gap-4 text-[10px] font-mono text-slate-400">
          <div>
            FPS: <span className="text-emerald-400 font-bold">60.1</span>
          </div>
          <div>
            Delta: <span className="text-slate-200">0.016s</span>
          </div>
          <div>
            Sim Rate: <span className="text-cyan-400 font-bold">1.00x</span>
          </div>

          <button
            onClick={() => setIsCollapsed(!isCollapsed)}
            className="p-1 hover:text-slate-200 rounded hover:bg-[#1a1f2c] transition-colors ml-2"
            title={isCollapsed ? "Expand Console" : "Collapse Console"}
          >
            {isCollapsed ? (
              <ChevronUp className="w-3.5 h-3.5" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" />
            )}
          </button>
        </div>
      </div>

      {/* Main Console Panel Content */}
      {!isCollapsed && (
        <div className="h-44 p-2.5 grid grid-cols-12 gap-3 text-xs bg-[#0b0d13]">
          {/* Column 1: Live Event Console Log (Cols 5) */}
          <div className="col-span-5 bg-[#08090d] border border-[#1a1e29] rounded p-2 flex flex-col font-mono text-[11px]">
            <div className="flex justify-between items-center pb-1.5 border-b border-[#161a24] mb-1">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Terminal className="w-3 h-3 text-cyan-400" /> Live Comm & Event Stream
              </span>
              <button
                onClick={() => setLogs([])}
                className="text-[10px] text-slate-500 hover:text-slate-300"
                title="Clear Logs"
              >
                Clear
              </button>
            </div>

            <div
              ref={logContainerRef}
              className="flex-1 overflow-y-auto space-y-1 pr-1 font-mono text-[10px] leading-relaxed"
            >
              {logs.map((log) => (
                <div key={log.id} className="flex items-start gap-2">
                  <span className="text-slate-500 shrink-0">{log.time}</span>
                  {log.type === "info" && (
                    <span className="text-emerald-400 shrink-0 font-bold">[INFO]</span>
                  )}
                  {log.type === "comm" && (
                    <span className="text-cyan-400 shrink-0 font-bold">[COMM]</span>
                  )}
                  {log.type === "task" && (
                    <span className="text-amber-400 shrink-0 font-bold">[TASK]</span>
                  )}
                  {log.type === "warn" && (
                    <span className="text-rose-400 shrink-0 font-bold">[WARN]</span>
                  )}
                  <span className="text-slate-300">{log.text}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Column 2: Sensor Displays (Cols 4) */}
          <div className="col-span-4 bg-[#08090d] border border-[#1a1e29] rounded p-2 flex gap-2">
            {/* Sensor 1: Lidar Point Cloud Radar */}
            <div className="flex-1 flex flex-col items-center justify-between border-r border-[#161a24] pr-2">
              <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider">
                LiDAR_01 Relative Scope
              </span>
              {/* Circular Radar Scope */}
              <div className="w-24 h-24 rounded-full border border-cyan-500/40 relative flex items-center justify-center bg-cyan-950/20 my-1 overflow-hidden">
                {/* Rings */}
                <div className="w-16 h-16 rounded-full border border-cyan-500/25 absolute" />
                <div className="w-8 h-8 rounded-full border border-cyan-500/20 absolute" />
                {/* Crosshairs */}
                <div className="w-full h-[1px] bg-cyan-500/30 absolute" />
                <div className="h-full w-[1px] bg-cyan-500/30 absolute" />
                {/* Sweep animation */}
                <div
                  className="w-12 h-12 absolute top-0 right-0 origin-bottom-left border-l border-cyan-400 animate-spin"
                  style={{
                    background:
                      "conic-gradient(from 0deg, rgba(6, 182, 212, 0.4) 0deg, transparent 60deg)",
                    animationDuration: "2.5s",
                  }}
                />
                {/* Center robot self marker */}
                <div className="w-2 h-2 rounded-full bg-cyan-400 ring-2 ring-cyan-300 shadow-[0_0_6px_rgba(6,182,212,1)] absolute" />

                {/* Detected points for other agents relative to selected AMR */}
                {radarBlips.map((blip) => (
                  <div
                    key={blip.id}
                    className="w-1.5 h-1.5 rounded-full bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,1)] absolute -translate-x-1/2 -translate-y-1/2"
                    style={{
                      left: `calc(50% + ${blip.x}px)`,
                      top: `calc(50% + ${blip.y}px)`,
                    }}
                  />
                ))}
              </div>
              <span className="text-[9px] font-mono text-cyan-400">120° Sweep Active</span>
            </div>

            {/* Sensor 2: Camera Front FPV View */}
            <div className="flex-1 flex flex-col items-center justify-between">
              <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider flex items-center gap-1">
                <Camera className="w-3 h-3 text-cyan-400" /> Front FPV Camera
              </span>
              {/* Dynamic FPV Viewport Canvas */}
              <div className="w-full flex-1 bg-[#12151d] border border-[#222838] rounded relative flex items-center justify-center overflow-hidden my-1">
                <canvas
                  ref={fpvCanvasRef}
                  width={150}
                  height={85}
                  className="w-full h-full object-cover"
                />
              </div>
              <span className="text-[9px] font-mono text-slate-400">AMR Head Optical Feed</span>
            </div>
          </div>

          {/* Column 3: Telemetry & Hardware Meters (Cols 3) */}
          <div className="col-span-3 bg-[#08090d] border border-[#1a1e29] rounded p-2.5 flex flex-col justify-between font-mono text-[11px]">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
              Hardware & RL Telemetry
            </span>

            {/* CPU Load */}
            <div className="space-y-1">
              <div className="flex justify-between text-[10px]">
                <span className="text-slate-400">CPU Load</span>
                <span className="text-slate-200 font-bold">28%</span>
              </div>
              <div className="w-full bg-[#181c26] rounded-full h-1.5 overflow-hidden">
                <div className="bg-blue-500 h-full rounded-full" style={{ width: "28%" }} />
              </div>
            </div>

            {/* GPU RTX Memory */}
            <div className="space-y-1">
              <div className="flex justify-between text-[10px]">
                <span className="text-slate-400">GPU RTX VRAM</span>
                <span className="text-purple-300 font-bold">5.8 / 16 GB</span>
              </div>
              <div className="w-full bg-[#181c26] rounded-full h-1.5 overflow-hidden">
                <div
                  className="bg-gradient-to-r from-purple-500 to-indigo-400 h-full rounded-full"
                  style={{ width: "36%" }}
                />
              </div>
            </div>

            {/* Comm Reduction */}
            <div className="p-1.5 rounded bg-cyan-950/40 border border-cyan-500/30 flex items-center justify-between text-[10px]">
              <span className="text-cyan-300 font-semibold">Comm Reduction:</span>
              <span className="font-bold text-emerald-400 font-mono">
                ~{commReduction.toFixed(1)}% vs Bcast
              </span>
            </div>
          </div>
        </div>
      )}
    </footer>
  );
}
