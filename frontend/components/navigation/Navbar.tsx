"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, BarChart3, Cpu, Layers, PlayCircle } from "lucide-react";
import { useSimulationStore } from "@/store/simulationStore";

const NAV_TABS = [
  { href: "/simulation", label: "Digital Twin", icon: PlayCircle },
  { href: "/analytics", label: "500K Analytics", icon: BarChart3 },
  { href: "/algorithms", label: "Architectures", icon: Cpu },
  { href: "/training", label: "Training & Curves", icon: Activity },
];

export function Navbar() {
  const pathname = usePathname();
  const isConnected = useSimulationStore((s) => s.isConnected);

  return (
    <header className="h-14 bg-white border-b border-slate-200 px-6 flex items-center justify-between flex-shrink-0 z-50 select-none">
      <div className="flex items-center gap-6">
        <Link href="/simulation" className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-slate-900 flex items-center justify-center text-white">
            <Layers className="w-4 h-4 stroke-[2]" />
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight text-slate-900">
              R2C-MAPPO Studio
            </div>
            <div className="text-[10px] font-medium text-slate-500">
              Multi-AMR Fleet Coordination Platform
            </div>
          </div>
        </Link>

        <div className="h-5 w-px bg-slate-200" />

        <nav className="flex items-center gap-1">
          {NAV_TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive =
              pathname === tab.href ||
              (tab.href === "/simulation" && pathname === "/");

            return (
              <Link
                key={tab.href}
                href={tab.href}
                className={`px-3 py-1.5 text-xs rounded-md transition-colors flex items-center gap-1.5 font-medium ${
                  isActive
                    ? "text-slate-900 bg-slate-100 border border-slate-300/80 font-semibold"
                    : "text-slate-600 hover:text-slate-900 hover:bg-slate-50"
                }`}
              >
                <Icon className={`w-3.5 h-3.5 ${isActive ? "text-blue-700" : "text-slate-400"}`} />
                <span>{tab.label}</span>
              </Link>
            );
          })}
        </nav>
      </div>

      <div className="flex items-center gap-3 text-xs">
        <div
          className={`px-2.5 py-1 rounded-md border flex items-center gap-2 font-medium ${
            isConnected
              ? "bg-emerald-50 border-emerald-200 text-emerald-800"
              : "bg-slate-50 border-slate-200 text-slate-600"
          }`}
        >
          <span
            className={`w-2 h-2 rounded-full ${
              isConnected ? "bg-emerald-600" : "bg-amber-500"
            }`}
          />
          <span>{isConnected ? "Telemetry Live (20 Hz)" : "Backend Disconnected"}</span>
        </div>
      </div>
    </header>
  );
}
