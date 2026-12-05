"use client";

import { useState, useEffect } from "react";
import { fetchAlgorithms } from "@/services/api";
import { AlgorithmMeta } from "@/types";
import { Cpu, Network, Radio, ShieldAlert, Layers, CheckCircle2 } from "lucide-react";

const CORE_COMPONENTS = [
  {
    icon: Network,
    title: "1. Multi-Head Peer Attention + +8D Kinematics",
    detail:
      "Cross-attends over received messages plus +8D zero-byte predicted relative kinematics (rel_pos, dist, closing_speed, speed, heading).",
  },
  {
    icon: ShieldAlert,
    title: "2. Conflict Risk & Unnormalized Freshness Gate",
    detail:
      "Estimates collision hazard with smooth sigmoid(-min_clear) urgency and weights cached features by exp(-alpha * age) without normalization cancellation.",
  },
  {
    icon: Radio,
    title: "3. Calibrated Event-Trigger Gating + Top-K",
    detail:
      "Selects top-k teammates via causal link reliability and learned routing, compressing traffic by 99.3% vs dense broadcast (10.7 msgs/ep at th=0.65).",
  },
  {
    icon: Cpu,
    title: "4. Raw-Reencode AoI Message Cache",
    detail:
      "Stores raw quantized peer telemetry payloads and re-encodes through current policy weights at read time, preventing embedding drift across PPO updates.",
  },
  {
    icon: Layers,
    title: "5. CTDE PopArt + Std-Scaled Critic Clipping",
    detail:
      "Centralized global-state critic with PopArt target normalization, scaled clipping bounds, and cosine LR annealing raising critic EV to 0.70-0.86.",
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
    <div className="flex-1 overflow-y-auto bg-slate-50 text-slate-900 select-text">
      <div className="max-w-7xl mx-auto px-6 py-6 space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-blue-700">
              Architecture Registry & 500K Verified Catalog
            </div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 mt-1">
              R2C-MAPPO Versions & Continuous MARL Baselines
            </h1>
            <p className="text-sm text-slate-600 mt-0.5">
              Component design of the R2C-MAPPO lineage (v2 -&gt; v3.1 Champion -&gt; v3.2 Sparse -&gt; v4) and benchmarked baselines.
            </p>
          </div>
          <label className="flex items-center gap-2 text-xs text-slate-600 bg-white border border-slate-200 rounded-md px-3 py-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={showLegacy}
              onChange={(e) => setShowLegacy(e.target.checked)}
              className="rounded border-slate-300"
            />
            <span>Include legacy discrete-grid stubs</span>
          </label>
        </div>

        {/* Five Core Architectural Pillars */}
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-bold text-slate-900">
                R2C-MAPPO v3.1 Architecture Blueprint (E10f Champion)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Decentralized CTDE continuous-control policy designed for imperfect, occluded, and byte-capped RF channels.
              </p>
            </div>
            <span className="px-2.5 py-1 rounded bg-blue-50 border border-blue-200 text-blue-800 text-[11px] font-semibold">
              500K Rank #1 · 53.51 Return
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-3">
            {CORE_COMPONENTS.map((comp) => {
              const Icon = comp.icon;
              return (
                <div
                  key={comp.title}
                  className="p-3.5 rounded-md border border-slate-200 bg-slate-50/70 space-y-1.5"
                >
                  <div className="flex items-center gap-1.5 text-xs font-bold text-slate-900">
                    <Icon className="w-3.5 h-3.5 text-blue-700 flex-shrink-0" />
                    <span>{comp.title}</span>
                  </div>
                  <p className="text-[11px] text-slate-600 leading-relaxed">{comp.detail}</p>
                </div>
              );
            })}
          </div>
        </div>

        {loading && (
          <div className="p-8 bg-white border border-slate-200 rounded-lg text-sm text-slate-600">
            Loading algorithm registry from backend...
          </div>
        )}

        {error && (
          <div className="p-4 bg-red-50 border border-red-200 rounded-lg text-sm text-red-800">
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
                  className={`rounded-lg border p-5 flex flex-col justify-between gap-4 bg-white ${
                    isChamp
                      ? "border-blue-400 ring-1 ring-blue-100"
                      : alg.is_proposed
                      ? "border-sky-300"
                      : "border-slate-200"
                  }`}
                >
                  <div className="space-y-3">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="flex items-center gap-2 flex-wrap">
                          <h3 className="text-base font-bold text-slate-900">{alg.name}</h3>
                          {isChamp && (
                            <span className="px-2 py-0.5 rounded bg-blue-700 text-white text-[10px] font-semibold uppercase tracking-wide flex items-center gap-1">
                              <CheckCircle2 className="w-3 h-3" /> Champion
                            </span>
                          )}
                          {alg.is_proposed && !isChamp && (
                            <span className="px-2 py-0.5 rounded bg-sky-50 border border-sky-200 text-sky-800 text-[10px] font-semibold uppercase tracking-wide">
                              Proposed
                            </span>
                          )}
                          {alg.is_legacy && (
                            <span className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200 text-slate-600 text-[10px] font-semibold uppercase tracking-wide">
                              Legacy Stub
                            </span>
                          )}
                        </div>
                        <div className="text-[11px] font-mono-data text-slate-500 mt-0.5">
                          id: {alg.id} · {alg.category} ·{" "}
                          {alg.supports_communication ? "Comm-Enabled" : "No Inter-Agent Comm"}
                        </div>
                      </div>
                    </div>

                    <p className="text-xs text-slate-600 leading-relaxed">{alg.description}</p>

                    {bm && (
                      <div className="grid grid-cols-3 gap-2 pt-1 font-mono-data text-[11px]">
                        <div className="p-2 rounded bg-slate-50 border border-slate-200">
                          <div className="text-[10px] text-slate-500 font-sans">12-Sc Return</div>
                          <div className="font-bold text-slate-900 text-sm">
                            {bm.mean_return_12sc != null ? bm.mean_return_12sc.toFixed(2) : "—"}
                          </div>
                        </div>
                        <div className="p-2 rounded bg-slate-50 border border-slate-200">
                          <div className="text-[10px] text-slate-500 font-sans">Msgs / Ep</div>
                          <div className="font-bold text-blue-700 text-sm">
                            {bm.msgs_per_ep != null ? bm.msgs_per_ep.toFixed(1) : "—"}
                          </div>
                        </div>
                        <div className="p-2 rounded bg-slate-50 border border-slate-200">
                          <div className="text-[10px] text-slate-500 font-sans">BN N=6 (256B)</div>
                          <div className="font-bold text-emerald-700 text-sm">
                            {bm.bn_n6_bw256_return != null ? bm.bn_n6_bw256_return.toFixed(2) : "—"}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Hyperparameter Grid */}
                  <div className="pt-3 border-t border-slate-100">
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                      Key Configuration Parameters
                    </div>
                    <div className="flex flex-wrap gap-1.5 font-mono-data text-[11px]">
                      {Object.entries(alg.default_params || {}).map(([k, v]) => (
                        <span
                          key={k}
                          className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200 text-slate-700"
                        >
                          {k}: <strong className="text-slate-900">{String(v)}</strong>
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
