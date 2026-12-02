"use client";

import { useState } from "react";
import {
  ChevronRight,
  ChevronDown,
  Search,
  Eye,
  EyeOff,
  Box,
  Layers,
  Radio,
  Camera,
  Bot,
  Warehouse,
  ShieldAlert,
  MapPin,
} from "lucide-react";

export interface SceneItem {
  id: string;
  name: string;
  type: "root" | "group" | "robot" | "rack" | "sensor" | "target" | "obstacle" | "layer";
  visible: boolean;
  robotId?: string;
  children?: SceneItem[];
}

interface SceneHierarchyProps {
  selectedRobotId: string;
  onSelectRobot: (id: string) => void;
  visibilityState: Record<string, boolean>;
  onToggleVisibility: (id: string) => void;
}

export function SceneHierarchy({
  selectedRobotId,
  onSelectRobot,
  visibilityState,
  onToggleVisibility,
}: SceneHierarchyProps) {
  const [searchQuery, setSearchQuery] = useState("");
  const [expandedGroups, setExpandedGroups] = useState<Record<string, boolean>>({
    root: true,
    env: true,
    racks: true,
    robots: true,
    sensors: true,
    targets: true,
    obstacles: true,
  });

  const toggleGroup = (groupId: string) => {
    setExpandedGroups((prev) => ({
      ...prev,
      [groupId]: !prev[groupId],
    }));
  };

  const isVisible = (id: string, def = true) => {
    return visibilityState[id] !== undefined ? visibilityState[id] : def;
  };

  return (
    <aside className="w-64 bg-[#0e1015] border-r border-[#1e2330] flex flex-col flex-shrink-0 select-none text-slate-300">
      {/* Top Header */}
      <div className="h-9 px-3 border-b border-[#1e2330] flex items-center justify-between bg-[#0b0c10]">
        <div className="flex items-center gap-2">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-200">
            Scene Hierarchy
          </span>
        </div>
        <span className="px-1.5 py-0.5 rounded bg-[#181b24] text-[10px] font-mono text-slate-400 border border-[#232838]">
          16 items
        </span>
      </div>

      {/* Filter / Search Bar */}
      <div className="p-2 border-b border-[#1e2330] bg-[#0c0e13]">
        <div className="relative">
          <Search className="w-3.5 h-3.5 absolute left-2.5 top-2 text-slate-500" />
          <input
            type="text"
            placeholder="Filter scene objects..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full bg-[#13161e] border border-[#222736] rounded px-2.5 pl-8 py-1 text-[11px] text-slate-200 placeholder-slate-500 focus:outline-none focus:border-cyan-500/60"
          />
        </div>
      </div>

      {/* Tree Content */}
      <div className="flex-1 overflow-y-auto p-1.5 text-xs font-sans space-y-0.5">
        {/* ROOT: Warehouse Digital Twin */}
        <div>
          <div
            onClick={() => toggleGroup("root")}
            className="flex items-center justify-between px-1.5 py-1 rounded hover:bg-[#151822] cursor-pointer group text-slate-200 font-semibold"
          >
            <div className="flex items-center gap-1.5">
              {expandedGroups.root ? (
                <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5 text-slate-400" />
              )}
              <Warehouse className="w-3.5 h-3.5 text-amber-500/90" />
              <span className="text-[11px] tracking-tight">Warehouse Digital Twin</span>
            </div>
            <button
              onClick={(e) => {
                e.stopPropagation();
                onToggleVisibility("warehouse_all");
              }}
              className="opacity-70 group-hover:opacity-100 hover:text-white"
            >
              {isVisible("warehouse_all") ? (
                <Eye className="w-3.5 h-3.5 text-slate-400 hover:text-cyan-400" />
              ) : (
                <EyeOff className="w-3.5 h-3.5 text-slate-600" />
              )}
            </button>
          </div>

          {expandedGroups.root && (
            <div className="ml-3 pl-2 border-l border-[#1a1f2b] space-y-0.5 mt-0.5">
              {/* GROUP 1: Environment */}
              <div>
                <div
                  onClick={() => toggleGroup("env")}
                  className="flex items-center justify-between px-1.5 py-1 rounded hover:bg-[#151822] cursor-pointer group text-slate-300"
                >
                  <div className="flex items-center gap-1.5">
                    {expandedGroups.env ? (
                      <ChevronDown className="w-3 h-3 text-slate-500" />
                    ) : (
                      <ChevronRight className="w-3 h-3 text-slate-500" />
                    )}
                    <Layers className="w-3 h-3 text-blue-400" />
                    <span className="text-[11px]">Environment</span>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleVisibility("env_all");
                    }}
                    className="opacity-60 group-hover:opacity-100"
                  >
                    {isVisible("env_all") ? (
                      <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                    ) : (
                      <EyeOff className="w-3 h-3 text-slate-600" />
                    )}
                  </button>
                </div>

                {expandedGroups.env && (
                  <div className="ml-3 pl-2 border-l border-[#1a1f2b] space-y-0.5">
                    {[
                      { id: "floor_grid", name: "Concrete Floor Grid" },
                      { id: "agv_lanes", name: "Yellow AGV Lanes" },
                      { id: "perimeter_walls", name: "Perimeter Walls" },
                    ].map((item) => (
                      <div
                        key={item.id}
                        className="flex items-center justify-between px-1.5 py-0.5 rounded hover:bg-[#161a24] text-[11px] text-slate-400 group"
                      >
                        <span className="truncate">{item.name}</span>
                        <button
                          onClick={() => onToggleVisibility(item.id)}
                          className="opacity-60 group-hover:opacity-100"
                        >
                          {isVisible(item.id) ? (
                            <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                          ) : (
                            <EyeOff className="w-3 h-3 text-slate-600" />
                          )}
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* GROUP 2: Storage Pallet Racks */}
              <div>
                <div
                  onClick={() => toggleGroup("racks")}
                  className="flex items-center justify-between px-1.5 py-1 rounded hover:bg-[#151822] cursor-pointer group text-slate-300"
                >
                  <div className="flex items-center gap-1.5">
                    {expandedGroups.racks ? (
                      <ChevronDown className="w-3 h-3 text-slate-500" />
                    ) : (
                      <ChevronRight className="w-3 h-3 text-slate-500" />
                    )}
                    <Box className="w-3 h-3 text-amber-500" />
                    <span className="text-[11px]">Storage Pallet Racks</span>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleVisibility("racks_all");
                    }}
                    className="opacity-60 group-hover:opacity-100"
                  >
                    {isVisible("racks_all") ? (
                      <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                    ) : (
                      <EyeOff className="w-3 h-3 text-slate-600" />
                    )}
                  </button>
                </div>

                {expandedGroups.racks && (
                  <div className="ml-3 pl-2 border-l border-[#1a1f2b] space-y-0.5">
                    {[
                      { id: "rack_a1", name: "Pallet_Stack_A01" },
                      { id: "rack_a2", name: "Pallet_Stack_A02" },
                      { id: "rack_b1", name: "Pallet_Stack_B01" },
                      { id: "rack_b2", name: "Pallet_Stack_B02" },
                    ].map((item) => (
                      <div
                        key={item.id}
                        className="flex items-center justify-between px-1.5 py-0.5 rounded hover:bg-[#161a24] text-[11px] text-slate-400 group"
                      >
                        <span className="truncate">{item.name}</span>
                        <button
                          onClick={() => onToggleVisibility(item.id)}
                          className="opacity-60 group-hover:opacity-100"
                        >
                          {isVisible(item.id) ? (
                            <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                          ) : (
                            <EyeOff className="w-3 h-3 text-slate-600" />
                          )}
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* GROUP 3: Robots (AMRs) */}
              <div>
                <div
                  onClick={() => toggleGroup("robots")}
                  className="flex items-center justify-between px-1.5 py-1 rounded hover:bg-[#151822] cursor-pointer group text-slate-300"
                >
                  <div className="flex items-center gap-1.5">
                    {expandedGroups.robots ? (
                      <ChevronDown className="w-3 h-3 text-slate-500" />
                    ) : (
                      <ChevronRight className="w-3 h-3 text-slate-500" />
                    )}
                    <Bot className="w-3 h-3 text-cyan-400" />
                    <span className="text-[11px] font-semibold text-cyan-300">Robots (AMRs)</span>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleVisibility("robots_all");
                    }}
                    className="opacity-60 group-hover:opacity-100"
                  >
                    {isVisible("robots_all") ? (
                      <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                    ) : (
                      <EyeOff className="w-3 h-3 text-slate-600" />
                    )}
                  </button>
                </div>

                {expandedGroups.robots && (
                  <div className="ml-3 pl-2 border-l border-[#1a1f2b] space-y-0.5">
                    {[
                      { id: "agent_0", label: "Robot 01", active: true },
                      { id: "agent_1", label: "Robot 02", active: true },
                      { id: "agent_2", label: "Robot 03", active: true },
                      { id: "agent_3", label: "Robot 04", active: true },
                      { id: "forklift_01", label: "Forklift 01 (Patrol)", active: true, isForklift: true },
                    ].map((bot) => {
                      const isSelected = selectedRobotId === bot.id;
                      return (
                        <div
                          key={bot.id}
                          onClick={() => onSelectRobot(bot.id)}
                          className={`flex items-center justify-between px-1.5 py-1 rounded cursor-pointer transition-colors text-[11px] group ${
                            isSelected
                              ? "bg-cyan-950/80 text-cyan-300 border border-cyan-500/40 font-semibold"
                              : "text-slate-300 hover:bg-[#171b26]"
                          }`}
                        >
                          <div className="flex items-center gap-1.5">
                            <span
                              className={`w-1.5 h-1.5 rounded-full ${
                                bot.isForklift ? "bg-amber-400" : isSelected ? "bg-cyan-400 shadow-[0_0_6px_rgba(6,182,212,0.8)]" : "bg-emerald-400"
                              }`}
                            />
                            <span>{bot.label}</span>
                          </div>
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              onToggleVisibility(bot.id);
                            }}
                            className="opacity-60 group-hover:opacity-100"
                          >
                            {isVisible(bot.id) ? (
                              <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                            ) : (
                              <EyeOff className="w-3 h-3 text-slate-600" />
                            )}
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* GROUP 4: Workstations / Targets */}
              <div>
                <div
                  onClick={() => toggleGroup("targets")}
                  className="flex items-center justify-between px-1.5 py-1 rounded hover:bg-[#151822] cursor-pointer group text-slate-300"
                >
                  <div className="flex items-center gap-1.5">
                    {expandedGroups.targets ? (
                      <ChevronDown className="w-3 h-3 text-slate-500" />
                    ) : (
                      <ChevronRight className="w-3 h-3 text-slate-500" />
                    )}
                    <MapPin className="w-3 h-3 text-purple-400" />
                    <span className="text-[11px]">Workstations / Bays</span>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleVisibility("targets_all");
                    }}
                    className="opacity-60 group-hover:opacity-100"
                  >
                    {isVisible("targets_all") ? (
                      <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                    ) : (
                      <EyeOff className="w-3 h-3 text-slate-600" />
                    )}
                  </button>
                </div>

                {expandedGroups.targets && (
                  <div className="ml-3 pl-2 border-l border-[#1a1f2b] space-y-0.5">
                    {[
                      { id: "bay_a1", name: "Pickup Bay Alpha (A-01)" },
                      { id: "bay_a2", name: "Dropoff Bay Alpha (A-02)" },
                      { id: "bay_b1", name: "Pickup Bay Beta (B-01)" },
                      { id: "bay_b2", name: "Dropoff Bay Beta (B-02)" },
                    ].map((item) => (
                      <div
                        key={item.id}
                        className="flex items-center justify-between px-1.5 py-0.5 rounded hover:bg-[#161a24] text-[11px] text-slate-400 group"
                      >
                        <span className="truncate">{item.name}</span>
                        <button
                          onClick={() => onToggleVisibility(item.id)}
                          className="opacity-60 group-hover:opacity-100"
                        >
                          {isVisible(item.id) ? (
                            <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                          ) : (
                            <EyeOff className="w-3 h-3 text-slate-600" />
                          )}
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* GROUP 5: Sensors */}
              <div>
                <div
                  onClick={() => toggleGroup("sensors")}
                  className="flex items-center justify-between px-1.5 py-1 rounded hover:bg-[#151822] cursor-pointer group text-slate-300"
                >
                  <div className="flex items-center gap-1.5">
                    {expandedGroups.sensors ? (
                      <ChevronDown className="w-3 h-3 text-slate-500" />
                    ) : (
                      <ChevronRight className="w-3 h-3 text-slate-500" />
                    )}
                    <Radio className="w-3 h-3 text-cyan-400" />
                    <span className="text-[11px]">Dynamic Sensors</span>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleVisibility("sensors_all");
                    }}
                    className="opacity-60 group-hover:opacity-100"
                  >
                    {isVisible("sensors_all") ? (
                      <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                    ) : (
                      <EyeOff className="w-3 h-3 text-slate-600" />
                    )}
                  </button>
                </div>

                {expandedGroups.sensors && (
                  <div className="ml-3 pl-2 border-l border-[#1a1f2b] space-y-0.5">
                    {[
                      { id: "sensor_lidar", name: "Lidar_01 (120° Fan Ray)" },
                      { id: "sensor_cam_front", name: "Camera_Front (FPV)" },
                      { id: "sensor_cam_rear", name: "Camera_Rear" },
                    ].map((item) => (
                      <div
                        key={item.id}
                        className="flex items-center justify-between px-1.5 py-0.5 rounded hover:bg-[#161a24] text-[11px] text-slate-400 group"
                      >
                        <span className="truncate">{item.name}</span>
                        <button
                          onClick={() => onToggleVisibility(item.id)}
                          className="opacity-60 group-hover:opacity-100"
                        >
                          {isVisible(item.id) ? (
                            <Eye className="w-3 h-3 text-slate-400 hover:text-cyan-400" />
                          ) : (
                            <EyeOff className="w-3 h-3 text-slate-600" />
                          )}
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
