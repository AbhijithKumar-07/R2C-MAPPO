"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  PlayCircle,
  Flame,
  Binary,
  Radio,
  FlaskConical,
  ChevronRight,
  Cpu,
  Wifi,
  WifiOff,
} from "lucide-react";
import { useSimulationStore } from "@/store/simulationStore";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Overview", icon: LayoutDashboard, group: "MONITOR" },
  { href: "/simulation", label: "Simulation", icon: PlayCircle, group: "MONITOR" },
  { href: "/communication", label: "Comm Intel", icon: Radio, group: "MONITOR" },
  { href: "/training", label: "Training", icon: Flame, group: "RESEARCH" },
  { href: "/algorithms", label: "Algorithms", icon: Binary, group: "RESEARCH" },
  { href: "/experiments", label: "Experiments", icon: FlaskConical, group: "RESEARCH" },
];

const GROUPS = ["MONITOR", "RESEARCH"];

export function Sidebar() {
  const pathname = usePathname();
  const isConnected = useSimulationStore((s) => s.isConnected);

  return (
    <aside className="w-60 flex-shrink-0 flex flex-col h-screen border-r"
      style={{
        background: "var(--bg-secondary)",
        borderColor: "var(--border)",
      }}>
      {/* Logo */}
      <div className="px-4 py-5 border-b flex items-center gap-3" style={{ borderColor: "var(--border)" }}>
        <div className="w-9 h-9 rounded-lg flex items-center justify-center flex-shrink-0"
          style={{ background: "linear-gradient(135deg, #1d4ed8, #4f46e5)" }}>
          <Cpu className="w-5 h-5 text-white" />
        </div>
        <div className="min-w-0">
          <div className="text-sm font-bold text-white leading-tight">Comm-MAPPO</div>
          <div className="text-[10px] font-mono" style={{ color: "var(--accent-cyan)" }}>IIIT Ranchi · Research</div>
        </div>
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto py-4 px-3 space-y-5">
        {GROUPS.map((group) => (
          <div key={group}>
            <div className="px-2 mb-2 text-[10px] font-bold tracking-widest" style={{ color: "var(--text-muted)" }}>
              {group}
            </div>
            <div className="space-y-0.5">
              {NAV_ITEMS.filter((i) => i.group === group).map((item) => {
                const Icon = item.icon;
                const isActive =
                  pathname === item.href ||
                  (item.href === "/dashboard" && pathname === "/");
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-150 group relative ${
                      isActive ? "text-white" : "hover:text-white"
                    }`}
                    style={{
                      background: isActive ? "rgba(59,130,246,0.15)" : "transparent",
                      color: isActive ? "#fff" : "var(--text-secondary)",
                    }}
                  >
                    {/* Active indicator */}
                    {isActive && (
                      <span className="absolute left-0 top-1/2 -translate-y-1/2 w-0.5 h-5 rounded-r-full bg-blue-400" />
                    )}
                    <Icon className={`w-4 h-4 flex-shrink-0 ${isActive ? "text-blue-400" : "text-slate-500 group-hover:text-slate-300"}`} />
                    <span className="flex-1">{item.label}</span>
                    {isActive && <ChevronRight className="w-3 h-3 text-blue-400 opacity-60" />}
                  </Link>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Footer status */}
      <div className="px-4 py-4 border-t space-y-3" style={{ borderColor: "var(--border)" }}>
        <div className="flex items-center gap-2 px-3 py-2 rounded-lg" style={{ background: "var(--bg-card)" }}>
          {isConnected ? (
            <Wifi className="w-3.5 h-3.5 text-emerald-400 flex-shrink-0" />
          ) : (
            <WifiOff className="w-3.5 h-3.5 text-amber-400 flex-shrink-0" />
          )}
          <span className="text-xs font-medium" style={{ color: isConnected ? "#34d399" : "#fbbf24" }}>
            {isConnected ? "Backend Synced" : "Awaiting Backend"}
          </span>
          <span className={`ml-auto w-1.5 h-1.5 rounded-full flex-shrink-0 ${isConnected ? "bg-emerald-400 pulse-dot" : "bg-amber-400"}`} />
        </div>
        <div className="text-center">
          <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>B.Tech Minor Project · CSE</div>
          <div className="text-[10px] font-mono" style={{ color: "var(--text-muted)" }}>v1.0.0 · 2024</div>
        </div>
      </div>
    </aside>
  );
}
