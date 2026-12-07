"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, BarChart3, Cpu, Menu, PlayCircle, X } from "lucide-react";
import { useSimulationStore } from "@/store/simulationStore";
import { useSimulationSocket } from "@/hooks/useSimulationSocket";
import { fetchAlgorithms, fetchResearchResults } from "@/services/api";

const WORKSPACE_LINKS = [
  { href: "/simulation", label: "Digital Twin", icon: PlayCircle },
  { href: "/analytics", label: "500K Analytics", icon: BarChart3 },
];

const SUITE_LINKS = [
  { href: "/algorithms", label: "Architectures", icon: Cpu },
  { href: "/training", label: "Training Curves", icon: Activity },
];

export function Navbar() {
  useSimulationSocket();
  const pathname = usePathname();

  // Pre-warm research & algorithm data in memory so tab switches are instantaneous
  useEffect(() => {
    fetchResearchResults().catch(() => {});
    fetchAlgorithms().catch(() => {});
  }, []);
  const isConnected = useSimulationStore((s) => s.isConnected);
  const latestFrame = useSimulationStore((s) => s.latestFrame);
  const [mobileOpen, setMobileOpen] = useState(false);

  const isRouteActive = (href: string) =>
    pathname === href || (href === "/simulation" && pathname === "/");

  const renderGroup = (heading: string, items: typeof WORKSPACE_LINKS, first = false) => (
    <div className={first ? "mt-4" : "mt-6"}>
      <div className="px-3 mb-2 text-[12px] font-medium text-[#6b7487]">
        {heading}
      </div>
      <nav className="space-y-1">
        {items.map((item) => {
          const Icon = item.icon;
          const active = isRouteActive(item.href);
          return (
            <Link
              key={item.href}
              href={item.href}
              onClick={() => setMobileOpen(false)}
              className={`h-9 px-3 rounded-[8px] flex items-center gap-2.5 text-[14px] transition-colors duration-150 ${
                active
                  ? "bg-[#eceff4] text-[#111827] font-medium border border-[rgba(17,24,39,0.08)]"
                  : "text-[#4b5565] font-normal hover:bg-[#f5f7fa] hover:text-[#111827] border border-transparent"
              }`}
            >
              <span className="w-4 h-4 flex items-center justify-center shrink-0">
                <Icon
                  className={`w-4 h-4 ${active ? "text-[#1d4ed8]" : "text-[#6b7487]"}`}
                  strokeWidth={1.5}
                />
              </span>
              <span className="truncate">{item.label}</span>
              {active && <span className="ml-auto w-1.5 h-1.5 rounded-full bg-[#1d4ed8]" />}
            </Link>
          );
        })}
      </nav>
    </div>
  );

  return (
    <>
      {/* Desktop Left Workbench Rail (240px) */}
      <aside className="hidden lg:flex w-[240px] shrink-0 bg-white border-r border-[rgba(17,24,39,0.08)] flex-col justify-between p-4 select-none">
        <div>
          {/* Flat Architectural Wordmark */}
          <Link href="/simulation" className="h-9 px-2 flex items-center gap-2.5">
            <svg
              width="20"
              height="20"
              viewBox="0 0 20 20"
              fill="none"
              aria-hidden="true"
              className="shrink-0"
            >
              <rect x="2" y="2" width="7" height="7" rx="1.5" stroke="#111827" strokeWidth="1.5" />
              <rect x="11" y="11" width="7" height="7" rx="1.5" stroke="#1d4ed8" strokeWidth="1.5" />
              <path d="M9 5.5H14.5V11" stroke="#4b5565" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
            <div className="min-w-0">
              <div className="text-[15px] font-medium text-[#111827] leading-none">
                R2C-MAPPO
              </div>
              <div className="text-[12px] text-[#6b7487] mt-1 leading-none">
                Fleet Workbench
              </div>
            </div>
          </Link>

          <div className="mt-4 h-px bg-[rgba(17,24,39,0.08)]" />

          {renderGroup("Workspace", WORKSPACE_LINKS, true)}
          {renderGroup("Research Suite", SUITE_LINKS, false)}
        </div>

        {/* Quiet Instrumented Telemetry Readout */}
        <div className="pt-4 border-t border-[rgba(17,24,39,0.08)] space-y-2 text-[12px]">
          <div className="flex items-center justify-between text-[#4b5565]">
            <span className="flex items-center gap-2">
              <span
                className={`w-2 h-2 rounded-full ${
                  isConnected ? "bg-[#16a34a]" : "bg-[#d97706]"
                }`}
              />
              <span>{isConnected ? "Telemetry 20 Hz" : "Stream offline"}</span>
            </span>
          </div>

          <div className="p-2.5 rounded-[8px] bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)] space-y-1.5 font-mono-data text-[12px]">
            <div className="flex items-center justify-between">
              <span className="font-sans text-[#6b7487]">Step</span>
              <span className="text-[#111827]">{latestFrame?.step ?? 0}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="font-sans text-[#6b7487]">Orders</span>
              <span className="text-[#111827]">
                {latestFrame?.stats?.completed_orders ?? 0}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="font-sans text-[#6b7487]">Channel</span>
              <span className="text-[#1d4ed8]">
                {latestFrame?.channel_stats?.packet_delivery_ratio != null
                  ? `${(latestFrame.channel_stats.packet_delivery_ratio * 100).toFixed(0)}% PDR`
                  : "10.7 msgs"}
              </span>
            </div>
          </div>
        </div>
      </aside>

      {/* Mobile Compact Header (<lg) */}
      <header className="lg:hidden h-14 px-4 bg-white border-b border-[rgba(17,24,39,0.08)] flex items-center justify-between shrink-0 z-50">
        <Link href="/simulation" className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-[#1d4ed8]" />
          <span className="text-[15px] font-medium text-[#111827]">R2C-MAPPO</span>
        </Link>
        <div className="flex items-center gap-3">
          <span className="text-[12px] font-mono-data text-[#4b5565] flex items-center gap-1.5">
            <span
              className={`w-2 h-2 rounded-full ${
                isConnected ? "bg-[#16a34a]" : "bg-[#d97706]"
              }`}
            />
            {isConnected ? "20 Hz" : "Offline"}
          </span>
          <button
            onClick={() => setMobileOpen((v) => !v)}
            className="w-8 h-8 rounded-[8px] border border-[rgba(17,24,39,0.12)] flex items-center justify-center text-[#111827]"
            aria-label="Toggle navigation menu"
          >
            {mobileOpen ? (
              <X className="w-4 h-4" strokeWidth={1.5} />
            ) : (
              <Menu className="w-4 h-4" strokeWidth={1.5} />
            )}
          </button>
        </div>
      </header>

      {mobileOpen && (
        <div className="lg:hidden bg-white border-b border-[rgba(17,24,39,0.08)] px-4 pb-4 z-40">
          {renderGroup("Workspace", WORKSPACE_LINKS, true)}
          {renderGroup("Research Suite", SUITE_LINKS, false)}
        </div>
      )}
    </>
  );
}
