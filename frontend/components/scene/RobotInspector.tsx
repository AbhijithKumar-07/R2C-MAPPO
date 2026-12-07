"use client";

import { Battery, Box, Clock, Compass, Navigation, Radio, ShieldAlert } from "lucide-react";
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
  const taskPhase = mission?.phase ?? "Idle";
  const targetStation = mission?.cargo_loaded
    ? (mission as any)?.delivery_station_id ?? "Dock"
    : (mission as any)?.pickup_station_id ?? "Rack";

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
      <aside className="w-full h-full bg-white flex flex-col items-center justify-center p-6 text-center text-[#6b7487]">
        <Radio className="w-5 h-5 text-[#6b7487] mb-2" strokeWidth={1.5} />
        <p className="text-[13px] font-medium text-[#111827]">Awaiting telemetry</p>
        <p className="text-[12px] text-[#6b7487] mt-1 leading-relaxed">
          Connect the simulation stream to inspect unit kinematics, active missions, and R2C-MAPPO link metrics.
        </p>
      </aside>
    );
  }

  return (
    <aside className="w-full h-full bg-white flex flex-col select-none text-[#111827] overflow-y-auto">
      <div className="h-12 px-4 border-b border-[rgba(17,24,39,0.08)] flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-[#16a34a]" />
          <span className="text-[14px] font-medium text-[#111827] font-mono-data">
            {robotName}
          </span>
        </div>
        <span className="text-[12px] text-[#6b7487] font-mono-data">
          Autonomous
        </span>
      </div>

      {/* Fleet Selector */}
      <div className="p-4 border-b border-[rgba(17,24,39,0.08)] bg-[#f5f7fa]">
        <div className="text-[12px] text-[#6b7487] mb-2 flex items-center justify-between">
          <span>Active fleet ({fleetIds.length})</span>
          <span className="font-mono-data text-[#1d4ed8] font-medium">{robotName}</span>
        </div>
        <div className="grid grid-cols-4 gap-1.5">
          {fleetIds.map((id, idx) => {
            const isSelected = selectedRobotId === id;
            return (
              <button
                key={id}
                onClick={() => onSelectRobot && onSelectRobot(id)}
                className={`h-8 text-[12px] font-mono-data rounded-[6px] border transition-colors duration-150 ${
                  isSelected
                    ? "bg-[#111827] text-white border-[#111827] font-medium"
                    : "bg-white text-[#4b5565] border-[rgba(17,24,39,0.1)] hover:text-[#111827] hover:bg-[#eceff4]"
                }`}
              >
                {String(idx + 1).padStart(2, "0")}
              </button>
            );
          })}
        </div>
      </div>

      <div className="p-4 space-y-4 text-[13px]">
        {/* Energy */}
        <div className="p-3 rounded-[8px] border border-[rgba(17,24,39,0.08)] space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[#4b5565] flex items-center gap-2">
              <Battery className="w-4 h-4 text-[#6b7487]" strokeWidth={1.5} />
              <span>Battery charge</span>
            </span>
            <span className="font-mono-data font-medium text-[#111827]">{batteryPct}%</span>
          </div>
          <div className="w-full bg-[#eceff4] h-1.5 rounded-[4px] overflow-hidden">
            <div
              className={`h-full rounded-[4px] transition-colors duration-150 ${
                batteryPct > 40 ? "bg-[#16a34a]" : batteryPct > 20 ? "bg-[#d97706]" : "bg-[#dc2626]"
              }`}
              style={{ width: `${batteryPct}%` }}
            />
          </div>
        </div>

        {/* Kinematics */}
        <div className="p-3 rounded-[8px] border border-[rgba(17,24,39,0.08)] space-y-2.5">
          <div className="text-[13px] font-medium text-[#111827] flex items-center gap-2">
            <Navigation className="w-4 h-4 text-[#6b7487]" strokeWidth={1.5} />
            <span>Kinematics</span>
          </div>
          <div className="divide-y divide-[rgba(17,24,39,0.06)] text-[12px]">
            <div className="flex items-center justify-between py-1.5">
              <span className="text-[#6b7487]">World coordinates</span>
              <span className="font-mono-data text-[#111827]">{posX}, {posY}</span>
            </div>
            <div className="flex items-center justify-between py-1.5">
              <span className="text-[#6b7487]">Linear speed</span>
              <span className="font-mono-data text-[#111827]">{speedVal} u/step</span>
            </div>
            <div className="flex items-center justify-between py-1.5">
              <span className="text-[#6b7487] flex items-center gap-1.5">
                <Compass className="w-3.5 h-3.5 text-[#6b7487]" strokeWidth={1.5} />
                Heading
              </span>
              <span className="font-mono-data text-[#111827]">{headingDeg} deg</span>
            </div>
          </div>
        </div>

        {/* Mission */}
        <div className="p-3 rounded-[8px] border border-[rgba(17,24,39,0.08)] space-y-2">
          <div className="text-[13px] font-medium text-[#111827] flex items-center gap-2">
            <Box className="w-4 h-4 text-[#6b7487]" strokeWidth={1.5} />
            <span>Mission allocation</span>
          </div>
          <div className="divide-y divide-[rgba(17,24,39,0.06)] text-[12px]">
            <div className="flex justify-between py-1.5">
              <span className="text-[#6b7487]">Order reference</span>
              <span className="font-mono-data text-[#111827]">#{orderId}</span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-[#6b7487]">Target station</span>
              <span className="font-mono-data text-[#1d4ed8]">{targetStation}</span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-[#6b7487]">Phase</span>
              <span className="font-mono-data text-[#111827]">{taskPhase}</span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-[#6b7487]">Deck payload</span>
              <span className="text-[#4b5565]">
                {cargoLoaded ? "Loaded carton" : "Empty"}
              </span>
            </div>
          </div>
        </div>

        {/* R2C-MAPPO Link & AoI State */}
        <div className="p-3 rounded-[8px] border border-[rgba(17,24,39,0.08)] bg-[#f5f7fa] space-y-2.5">
          <div className="text-[13px] font-medium text-[#111827] flex items-center gap-2">
            <Radio className="w-4 h-4 text-[#1d4ed8]" strokeWidth={1.5} />
            <span>R2C-MAPPO link & AoI</span>
          </div>

          <div className="p-2.5 rounded-[6px] bg-white border border-[rgba(17,24,39,0.08)]">
            <div className="flex justify-between text-[12px] mb-1.5">
              <span className="text-[#6b7487]">Trigger probability</span>
              <span className="font-mono-data font-medium text-[#1d4ed8]">
                {gateProb.toFixed(2)}
              </span>
            </div>
            <div className="w-full bg-[#eceff4] h-1.5 rounded-[4px] overflow-hidden">
              <div
                className="h-full bg-[#1d4ed8] rounded-[4px]"
                style={{ width: `${Math.round(gateProb * 100)}%` }}
              />
            </div>
          </div>

          <div className="divide-y divide-[rgba(17,24,39,0.06)] text-[12px]">
            <div className="flex justify-between py-1.5">
              <span className="text-[#6b7487] flex items-center gap-1.5">
                <ShieldAlert className="w-3.5 h-3.5 text-[#6b7487]" strokeWidth={1.5} />
                Interaction risk
              </span>
              <span className="font-mono-data text-[#111827]">{riskScore.toFixed(3)}</span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-[#6b7487]">Recipients (K)</span>
              <span className="font-mono-data text-[#1d4ed8]">
                {isTransmitting ? `${kSelected} (${agent?.communication?.recipients?.join(", ")})` : "0 (silent)"}
              </span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-[#6b7487] flex items-center gap-1.5">
                <Clock className="w-3.5 h-3.5 text-[#6b7487]" strokeWidth={1.5} />
                Mean cache AoI
              </span>
              <span className="font-mono-data text-[#111827]">
                {meanAoiMs.toFixed(0)} ms (σ={meanUnc.toFixed(2)})
              </span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-[#6b7487]">Causal reliability</span>
              <span className="font-mono-data text-[#16a34a]">{(meanRel * 100).toFixed(1)}%</span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-[#6b7487]">Step collisions</span>
              <span className={`font-mono-data ${totalAgentColls > 0 ? "text-[#dc2626]" : "text-[#16a34a]"}`}>
                {totalAgentColls}
              </span>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
}
