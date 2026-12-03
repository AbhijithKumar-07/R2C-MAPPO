"use client";

import { useEffect, useState } from "react";
import { fetchAlgorithms } from "@/services/api";
import { AlgorithmMeta } from "@/types";
import { Cpu, CheckCircle2, Sparkles, Zap, Shield, Network, Brain, Radio } from "lucide-react";

const ALGO_ICONS: Record<string, React.ElementType> = {
  r2c_mappo: Brain,
  comm_mappo: Brain,
  mappo: Network,
  dense_mappo: Network,
  ic3net_mappo: Radio,
  tarmac_mappo: Sparkles,
  tgn_apc_mappo: Shield,
  ma_dyrolt_mappo: Cpu,
  ippo: Cpu,
  qmix: Shield,
  random: Zap,
};

const ALGO_FEATURES: Record<string, Array<{ text: string; color: string }>> = {
  r2c_mappo: [
    { text: "Component 1: GRU temporal encoder + TTC/conflict interaction-risk estimator", color: "#2563eb" },
    { text: "Component 2: Risk/novelty/AoI-conditioned Bernoulli event trigger", color: "#7c3aed" },
    { text: "Component 3: Causal reliability-aware adaptive Top-K recipient routing (0..K_max)", color: "#059669" },
    { text: "Component 4 & 5: Gilbert-Elliott stochastic channel + AoI CV stale-state predictor", color: "#d97706" },
  ],
  comm_mappo: [
    { text: "Adaptive Gating: Transmits only on trajectory conflict flags", color: "#2563eb" },
    { text: "Selective Routing: Scaled dot-product key-query attention (Top-1)", color: "#7c3aed" },
    { text: "Cost Regularizer: Penalty for message & byte transmissions", color: "#059669" },
    { text: "CTDE Architecture with centralized critic V(s_global)", color: "#d97706" },
  ],
  mappo: [
    { text: "CTDE: Centralized Critic V(s) with decentralized actors π(a|o)", color: "#2563eb" },
    { text: "PPO Clipped Objective with Generalized Advantage Estimation", color: "#2563eb" },
    { text: "Shared parameter actor networks across agents", color: "#2563eb" },
  ],
  ippo: [
    { text: "Decentralized independent actor and critic per agent", color: "#2563eb" },
    { text: "No communication overhead or message passing", color: "#2563eb" },
    { text: "Independent PPO update per agent rollout buffer", color: "#2563eb" },
  ],
  qmix: [
    { text: "Monotonic value factorization with positive hypernetworks", color: "#7c3aed" },
    { text: "Global Q-value decomposed into per-agent local utilities", color: "#7c3aed" },
    { text: "Fully centralized training, decentralized execution (CTDE)", color: "#7c3aed" },
  ],
  random: [
    { text: "Uniform random action sampling, no learning", color: "#64748b" },
    { text: "Used as baseline lower-bound for reward comparisons", color: "#64748b" },
  ],
};

export default function AlgorithmsPage() {
  const [algorithms, setAlgorithms] = useState<AlgorithmMeta[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchAlgorithms()
      .catch(() => [])
      .then((data) => {
        setAlgorithms(data);
        setLoading(false);
      });
  }, []);

  return (
    <div className="flex-1 overflow-y-auto bg-slate-50 text-slate-800 p-6 space-y-6">
      {/* Header */}
      <div className="pb-4 border-b border-slate-200/80">
        <div className="flex items-center gap-2 mb-1">
          <Cpu className="w-4 h-4 text-blue-600" />
          <span className="text-xs font-semibold tracking-wider text-blue-600 uppercase">
            Multi-Agent Reinforcement Learning Suite
          </span>
        </div>
        <h1 className="text-xl font-bold text-slate-900">MARL Algorithm Architectures &amp; Baselines</h1>
        <p className="text-xs text-slate-500 mt-1">
          Architectural comparisons, policy loss objectives, and hyperparameter specifications.
        </p>
      </div>

      {loading ? (
        <div className="py-16 text-center space-y-3">
          <Cpu className="w-10 h-10 mx-auto text-blue-500 animate-pulse" />
          <p className="text-sm text-slate-500">Loading algorithm specifications…</p>
        </div>
      ) : (
        <div className="space-y-6">
          {/* Proposed algorithm — Hero Card (Curved) */}
          {algorithms
            .filter((a) => a.is_proposed)
            .map((algo) => {
              const Icon = ALGO_ICONS[algo.id] ?? Brain;
              const features = ALGO_FEATURES[algo.id] ?? [];
              return (
                <div
                  key={algo.id}
                  className="bg-white rounded-2xl p-6 border border-blue-200/90 shadow-xs relative overflow-hidden"
                >
                  <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                    {/* Left Column: Info & Features */}
                    <div className="lg:col-span-2 space-y-4">
                      <div className="flex items-start gap-4">
                        <div className="p-3.5 rounded-2xl bg-blue-50 border border-blue-200/80 text-blue-600 flex-shrink-0 shadow-xs">
                          <Icon className="w-6 h-6" />
                        </div>
                        <div>
                          <div className="flex items-center gap-2 mb-1.5">
                            <span className="px-2.5 py-0.5 rounded-full text-[10px] font-semibold uppercase tracking-wider bg-blue-50 text-blue-700 border border-blue-200/80">
                              {algo.category}
                            </span>
                            <span className="flex items-center gap-1 text-[11px] font-semibold text-amber-700 bg-amber-50 px-2.5 py-0.5 rounded-full border border-amber-200/80">
                              <Sparkles className="w-3.5 h-3.5 text-amber-600" /> Primary Proposed Contribution
                            </span>
                          </div>
                          <h2 className="text-lg font-bold text-slate-900">{algo.name}</h2>
                          <p className="text-xs text-slate-600 mt-1 leading-relaxed">{algo.description}</p>
                        </div>
                      </div>

                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                        {features.map((f, idx) => (
                          <div
                            key={idx}
                            className="flex items-start gap-2.5 p-3 rounded-xl bg-slate-50/70 border border-slate-200/70"
                          >
                            <CheckCircle2 className="w-4 h-4 flex-shrink-0 mt-0.5" style={{ color: f.color }} />
                            <span className="text-xs text-slate-700 leading-relaxed">{f.text}</span>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Right Column: Hyperparameters */}
                    <div className="bg-slate-50/70 rounded-2xl p-4 border border-slate-200/70 space-y-2 h-fit">
                      <div className="text-[11px] font-semibold text-slate-700 uppercase tracking-wider mb-2">
                        Default Hyperparameters
                      </div>
                      {Object.entries(algo.default_params).map(([k, v]) => (
                        <div
                          key={k}
                          className="flex justify-between items-center py-1.5 border-b border-slate-200/60 text-xs font-mono"
                        >
                          <span className="text-slate-500 font-sans">{k}</span>
                          <span className="font-semibold text-blue-700">{String(v)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              );
            })}

          {/* Baseline Algorithms Grid (Curved Cards) */}
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {algorithms
              .filter((a) => !a.is_proposed)
              .map((algo) => {
                const Icon = ALGO_ICONS[algo.id] ?? Cpu;
                const features = ALGO_FEATURES[algo.id] ?? [];
                return (
                  <div
                    key={algo.id}
                    className="bg-white rounded-2xl p-5 border border-slate-200/80 shadow-xs space-y-4"
                  >
                    <div className="flex items-start gap-3">
                      <div className="p-2.5 rounded-xl bg-slate-100/80 border border-slate-200/80 text-slate-700 flex-shrink-0 shadow-xs">
                        <Icon className="w-5 h-5 text-blue-600" />
                      </div>
                      <div>
                        <span className="text-[10px] font-semibold uppercase tracking-wider px-2.5 py-0.5 rounded-full bg-slate-100 text-slate-600 border border-slate-200/80 inline-block mb-1.5">
                          {algo.category}
                        </span>
                        <h2 className="text-sm font-bold text-slate-900">{algo.name}</h2>
                        <p className="text-xs text-slate-500 mt-1 leading-relaxed">{algo.description}</p>
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      {features.map((f, idx) => (
                        <div key={idx} className="flex items-start gap-2 text-xs text-slate-600">
                          <CheckCircle2 className="w-3.5 h-3.5 mt-0.5 flex-shrink-0 text-slate-400" />
                          <span>{f.text}</span>
                        </div>
                      ))}
                    </div>

                    <div className="pt-3 border-t border-slate-100 space-y-1">
                      <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                        Default Parameters
                      </div>
                      <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
                        {Object.entries(algo.default_params)
                          .slice(0, 6)
                          .map(([k, v]) => (
                            <div key={k} className="flex justify-between">
                              <span className="text-slate-400 truncate">{k}:</span>
                              <span className="text-slate-700 font-semibold ml-1 flex-shrink-0 font-mono">
                                {String(v)}
                              </span>
                            </div>
                          ))}
                      </div>
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      )}
    </div>
  );
}
