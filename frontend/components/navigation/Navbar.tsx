"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Box } from "lucide-react";

const NAV_TABS = [
  { href: "/simulation", label: "Simulation" },
  { href: "/analytics", label: "Fleet Analytics" },
  { href: "/algorithms", label: "Algorithms" },
  { href: "/training", label: "Training" },
];

export function Navbar() {
  const pathname = usePathname();

  return (
    <header className="h-14 bg-white border-b border-slate-200/80 px-6 flex items-center justify-between flex-shrink-0 z-50 select-none shadow-xs">
      {/* Left: Clean & Minimal Brand */}
      <div className="flex items-center gap-6">
        <Link
          href="/simulation"
          className="flex items-center gap-2.5 transition-opacity hover:opacity-90"
        >
          <div className="w-8 h-8 rounded-xl bg-blue-600 flex items-center justify-center text-white shadow-xs">
            <Box className="w-4 h-4 stroke-[2.2]" />
          </div>
          <span className="text-sm font-semibold tracking-tight text-slate-900">
            Warehouse Studio
          </span>
        </Link>

        {/* Subtle Separator */}
        <div className="h-4 w-[1px] bg-slate-200" />

        {/* Core Navigation Tabs with Soft Curves */}
        <nav className="flex items-center gap-1.5">
          {NAV_TABS.map((tab) => {
            const isActive =
              (tab.label === "Simulation" && (pathname === "/simulation" || pathname === "/")) ||
              (tab.label === "Fleet Analytics" && (pathname === "/analytics" || pathname === "/dashboard")) ||
              (tab.label === "Algorithms" && (pathname === "/algorithms" || pathname === "/experiments")) ||
              (tab.label === "Training" && (pathname === "/training" || pathname === "/communication"));

            return (
              <Link
                key={tab.label}
                href={tab.href}
                className={`px-3.5 py-1.5 text-xs rounded-full transition-all font-medium ${
                  isActive
                    ? "text-blue-700 bg-blue-50/90 font-semibold border border-blue-200/70 shadow-xs"
                    : "text-slate-600 hover:text-slate-900 hover:bg-slate-100/80"
                }`}
              >
                {tab.label}
              </Link>
            );
          })}
        </nav>
      </div>

      {/* Right side empty (IIIT Ranchi removed as requested) */}
      <div />
    </header>
  );
}
