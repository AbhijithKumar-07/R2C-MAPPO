"use client";

import { useState, useEffect } from "react";
import { fetchAlgorithms } from "@/services/api";
import { AlgorithmMeta } from "@/types";
import { Cpu, Layers, Network, Radio, ShieldAlert } from "lucide-react";

const CORE_COMPONENTS = [
  {
    icon: Network,
    title: "1. Multi-head peer attention & +8D kinematics",
    detail:
      "Cross-attends over received messages plus +8D zero-byte predicted relative kinematics (rel_pos, dist, closing_speed, speed, heading)",
  },
  {
    icon: ShieldAlert,
    title: "2. Conflict risk & unnormalized freshness gate",
    detail:
      "Estimates collision hazard with smooth urgency and weights cached features by exp(-alpha * age) without normalization leakage",
  },
  {
    icon: Radio,
    title: "3. Calibrated event trigger & adaptive top-K",
    detail:
      "Selects top-k teammates via causal ACK reliability and learned routing, reducing traffic by 99.3% vs dense broadcast (10.7 msgs/ep)",
  },
  {
    icon: Cpu,
    title: "4. Raw-reencode AoI message cache",
    detail:
      "Stores raw 80-byte physical payloads and re-encodes through current policy weights at read time, eliminating encoder drift",
  },
  {
    icon: Layers,
    title: "5. CTDE critic & std-scaled clipping",
    detail:
      "Centralized global-state critic with std-scaled value bounds and cosine LR annealing raising critic EV to 0.70–0.86",
  },
];

export default function AlgorithmsPage() {
  const [algorithms, setAlgorithms] = useState<AlgorithmMeta[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showLegacy, setShowLegacy] = useState(false);

  useEffect(() => {
    let active = true;
    fetchAlgorithms()
      .then((list) => {
        if (active) setAlgorithms(list);
      })
      .catch((err: any) => {
        if (active) setError(err?.message || "Failed to load algorithm catalog");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const visibleAlgs = showLegacy
    ? algorithms
    : algorithms.filter((a) => !a.is_legacy);

  return (
    <div className="flex-1 overflow-y-auto bg-[#f5f7fa] text-[#111827] select-text">
      <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 pb-5 border-b border-[rgba(17,24,39,0.08)]">
          <div>
            <div className="text-[12px] font-mono-data text-[#6b7487]">
              Architecture registry · 500K verified catalog
            </div>
            <h1 className="text-[28px] leading-[1.15] font-medium text-[#111827] mt-1.5">
              R2C-MAPPO versions & continuous MARL baselines
            </h1>
            <p className="text-[14px] text-[#4b5565] mt-1">
              Lineage across v2, v3.1, v3.2 Sparse, v4, and benchmarked communication baselines
            </p>
          </div>

          <label className="h-8 flex items-center gap-2 text-[13px] text-[#4b5565] bg-white border border-[rgba(17,24,39,0.12)] rounded-[8px] px-3 cursor-pointer">
            <input
              type="checkbox"
              checked={showLegacy}
              onChange={(e) => setShowLegacy(e.target.checked)}
              className="rounded border-[rgba(17,24,39,0.25)] text-[#1d4ed8] focus:ring-[#1d4ed8]/30"
            />
            <span>Include legacy discrete stubs</span>
          </label>
        </div>

        {/* Five Core Architectural Pillars */}
        <div className="surface-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-[15px] font-medium text-[#111827]">
                R2C-MAPPO v3.1 architecture blueprint (E10f)
              </h2>
              <p className="text-[13px] text-[#6b7487] mt-0.5">
                Decentralized CTDE continuous-control pipeline for occluded, lossy, and byte-capped RF channels
              </p>
            </div>
            <span className="text-[12px] font-mono-data text-[#1d4ed8] font-medium">
              Rank 1 · 53.51 mean return
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-3">
            {CORE_COMPONENTS.map((comp) => {
              const Icon = comp.icon;
              return (
                <div
                  key={comp.title}
                  className="p-4 rounded-[8px] border border-[rgba(17,24,39,0.08)] bg-[#f5f7fa] space-y-2"
                >
                  <div className="flex items-start gap-2 text-[13px] font-medium text-[#111827]">
                    <span className="w-4 h-4 mt-0.5 flex items-center justify-center shrink-0">
                      <Icon className="w-4 h-4 text-[#6b7487]" strokeWidth={1.5} />
                    </span>
                    <span>{comp.title}</span>
                  </div>
                  <p className="text-[12px] text-[#4b5565] leading-relaxed">{comp.detail}</p>
                </div>
              );
            })}
          </div>
        </div>

        {loading && (
          <div className="surface-card p-6 text-[13px] text-[#6b7487]">
            Loading algorithm registry
          </div>
        )}

        {error && (
          <div className="surface-card p-4 border-[#dc2626]/30 text-[13px] text-[#dc2626]">
            {error}
          </div>
        )}

        {/* Algorithm Cards Grid */}
        {!loading && !error && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {visibleAlgs.map((alg) => {
              const isChamp = alg.id === "r2c_mappo_v3_1";
              const bm = alg.benchmark_500k;
              return (
                <div
                  key={alg.id}
                  className={`surface-card p-5 flex flex-col justify-between gap-4 ${
                    isChamp ? "border-[#1d4ed8]/40" : ""
                  }`}
                >
                  <div className="space-y-3">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="flex items-center gap-2 flex-wrap">
                          <h3 className="text-[16px] font-medium text-[#111827]">{alg.name}</h3>
                          {isChamp && (
                            <span className="px-2 py-0.5 rounded-[4px] bg-[#1d4ed8] text-white text-[11px] font-mono-data">
                              Rank 1
                            </span>
                          )}
                          {alg.is_proposed && !isChamp && (
                            <span className="px-2 py-0.5 rounded-[4px] bg-[#eceff4] border border-[rgba(17,24,39,0.08)] text-[#111827] text-[11px] font-mono-data">
                              Proposed
                            </span>
                          )}
                          {alg.is_legacy && (
                            <span className="px-2 py-0.5 rounded-[4px] bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)] text-[#6b7487] text-[11px] font-mono-data">
                              Legacy
                            </span>
                          )}
                        </div>
                        <div className="text-[12px] font-mono-data text-[#6b7487] mt-1">
                          {alg.id} · {alg.category} · {alg.supports_communication ? "Comm-enabled" : "No comm"}
                        </div>
                      </div>
                    </div>

                    <p className="text-[13px] text-[#4b5565] leading-relaxed">{alg.description}</p>

                    {bm && (
                      <div className="grid grid-cols-3 gap-2.5 pt-1 font-mono-data">
                        <div className="p-3 rounded-[8px] bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)]">
                          <div className="text-[12px] text-[#6b7487] font-sans">12-Sc return</div>
                          <div className="text-[16px] font-medium text-[#111827] mt-0.5">
                            {bm.mean_return_12sc != null ? bm.mean_return_12sc.toFixed(2) : "—"}
                          </div>
                        </div>
                        <div className="p-3 rounded-[8px] bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)]">
                          <div className="text-[12px] text-[#6b7487] font-sans">Msgs / ep</div>
                          <div className="text-[16px] font-medium text-[#1d4ed8] mt-0.5">
                            {bm.msgs_per_ep != null ? bm.msgs_per_ep.toFixed(1) : "—"}
                          </div>
                        </div>
                        <div className="p-3 rounded-[8px] bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)]">
                          <div className="text-[12px] text-[#6b7487] font-sans">BN N=6 (256 B)</div>
                          <div className="text-[16px] font-medium text-[#16a34a] mt-0.5">
                            {bm.bn_n6_bw256_return != null ? bm.bn_n6_bw256_return.toFixed(2) : "—"}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Hyperparameter Grid */}
                  <div className="pt-3 border-t border-[rgba(17,24,39,0.06)]">
                    <div className="text-[12px] text-[#6b7487] mb-2">
                      Default configuration
                    </div>
                    <div className="flex flex-wrap gap-1.5 font-mono-data text-[12px]">
                      {Object.entries(alg.default_params || {}).map(([k, v]) => (
                        <span
                          key={k}
                          className="px-2 py-0.5 rounded-[4px] bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)] text-[#4b5565]"
                        >
                          {k}: <span className="text-[#111827] font-medium">{String(v)}</span>
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
