"use client";

import { useState, useEffect, useMemo } from "react";
import Link from "next/link";
import { useSimulationSocket } from "@/hooks/useSimulationSocket";
import { useSimulationStore } from "@/store/simulationStore";
import { fetchResearchResults, ResearchResultsPayload } from "@/services/api";
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  ZAxis,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import {
  Award,
  Radio,
  ShieldCheck,
  Activity,
  ExternalLink,
  CheckCircle2,
  AlertCircle,
  Download,
} from "lucide-react";

const MODEL_COLORS: Record<string, string> = {
  "R2C-MAPPO v3.1 (Ours, th=0.65)": "#1d4ed8",
  "R2C-MAPPO v3.2 Sparse (Ours, th=0.60)": "#0284c7",
  IPPO: "#059669",
  "TarMAC-Style MAPPO": "#d97706",
  "MAPPO (No Comm)": "#475569",
  "Dense MAPPO": "#dc2626",
  "Heuristic-A*": "#64748b",
  "IC3Net-Style MAPPO": "#9333ea",
  "MA-DyRoLT-Style MAPPO": "#0d9488",
  "TGN-APC-Style MAPPO": "#b45309",
};

const SCENARIO_ORDER = [
  "default_ge",
  "ideal",
  "loss_5pct",
  "loss_10pct",
  "loss_20pct",
  "loss_30pct",
  "delay_50ms",
  "delay_100ms",
  "delay_200ms",
  "burst_ge",
  "bw_limited_256B",
  "combined_stress",
];

const SCENARIO_SHORT: Record<string, string> = {
  default_ge: "Default GE",
  ideal: "Ideal",
  loss_5pct: "Loss 5%",
  loss_10pct: "Loss 10%",
  loss_20pct: "Loss 20%",
  loss_30pct: "Loss 30%",
  delay_50ms: "50ms",
  delay_100ms: "100ms",
  delay_200ms: "200ms",
  burst_ge: "Burst GE",
  bw_limited_256B: "BW 256B",
  combined_stress: "Combined",
};

const MODEL_KEY_MAP = [
  { field: "v31", label: "R2C-MAPPO v3.1 (Ours, th=0.65)", short: "R2C v3.1", color: "#1d4ed8" },
  { field: "v32", label: "R2C-MAPPO v3.2 Sparse (Ours, th=0.60)", short: "R2C v3.2", color: "#0284c7" },
  { field: "ippo", label: "IPPO", short: "IPPO", color: "#059669" },
  { field: "tarmac", label: "TarMAC-Style MAPPO", short: "TarMAC", color: "#d97706" },
  { field: "mappo", label: "MAPPO (No Comm)", short: "MAPPO", color: "#475569" },
  { field: "dense", label: "Dense MAPPO", short: "Dense", color: "#dc2626" },
];

const FIGURE_ITEMS = [
  {
    id: "fig_arch_overview",
    title: "Fig 1 · Channel Challenges vs. R2C-MAPPO Mechanisms (C1–C4)",
    caption: "Architectural mapping between diagnosed MARL failure modes and R2C-MAPPO mechanisms.",
  },
  {
    id: "fig_arch_pipeline",
    title: "Fig 2 · Complete 6-Stage R2C-MAPPO CTDE System Architecture",
    caption: "Decentralized execution pipeline across perception, triggering, RF channel, AoI cache, and centralized CTDE training.",
  },
  {
    id: "fig1_pareto_return_vs_messages",
    title: "Fig 3 · Pareto Efficiency (Mean Return vs Attempted Messages)",
    caption: "12-regime mean across 3 trained seeds; R2C-MAPPO v3.1 dominates at 10.7 msgs/ep.",
  },
  {
    id: "fig2_training_progression_curves",
    title: "Fig 4 · 500K Training Progression & Critic Explained Variance",
    caption: "Deterministic validation return and critic EV across 500K environment steps.",
  },
  {
    id: "fig3_bottleneck_fleet_scalability",
    title: "Fig 5 · Unseen Bottleneck Scalability (N = 2, 4, 6, 8 AMRs)",
    caption: "Zero-shot transfer to tight bottleneck geometry and dense 8-robot fleets.",
  },
  {
    id: "fig4_bandwidth_and_bottleneck_stress",
    title: "Fig 6 · 256 B/step Bandwidth & Occluded N=6 Corridor Stress",
    caption: "Communication-efficiency and physical coordination under severe congestion.",
  },
  {
    id: "fig5_ml_dl_comparison",
    title: "Fig 7 · Cross-Paradigm Comparison (ML vs. DL vs. QMIX/IDQN vs. R2C-MAPPO)",
    caption: "Held-out evaluation across classical ML, supervised DL behavioral cloning, discrete RL, and continuous CTDE.",
    requiresMlDl: true,
  },
  {
    id: "fig6_ablation_progression",
    title: "Fig 8 · Stage-1 Ablation Evolution (v2 → v3.1) & Multi-Budget Scaling",
    caption: "Step-by-step ablation recovery (+17.86 return at 50K) and scaling from 50K to 500K environment steps.",
  },
];

export default function AnalyticsPage() {
  useSimulationSocket();
  const latestFrame = useSimulationStore((s) => s.latestFrame);
  const isConnected = useSimulationStore((s) => s.isConnected);

  const [payload, setPayload] = useState<ResearchResultsPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [stressMetric, setStressMetric] = useState<"return_mean" | "pdr" | "attempted_msgs" | "aoi_ms">(
    "return_mean"
  );
  const [genPreset, setGenPreset] = useState<string>("bottleneck");
  const [bnScenario, setBnScenario] = useState<string>("bn_N6_bw_256B");
  const [statsScope, setStatsScope] = useState<"500k" | "bottleneck">("500k");

  useEffect(() => {
    let active = true;
    fetchResearchResults()
      .then((res) => {
        if (!active) return;
        setPayload(res);
      })
      .catch((err: any) => {
        if (!active) return;
        setError(err?.message || "Failed to fetch analytics from backend API");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const summary12 = payload?.suite_500k?.summary_12sc ?? [];
  const comparisons500k = payload?.suite_500k?.comparisons ?? [];
  const gen500k = payload?.suite_500k?.generalization ?? [];
  const bnRows = payload?.bottleneck_n6?.rows ?? [];

  const kpis = useMemo(() => {
    const champ = summary12[0];
    const dense = summary12.find((r) => r.algorithm === "dense_mappo");
    const tarmac = summary12.find((r) => r.algorithm === "tarmac_mappo");
    const bnBwRows = bnRows.filter((r) => r.scenario === "bn_N6_bw_256B");
    bnBwRows.sort((a, b) => Number(b.return_mean) - Number(a.return_mean));
    const bnTop = bnBwRows[0];

    const reductionVsDense =
      champ && dense && dense.attempted_msgs > 0
        ? ((1 - champ.attempted_msgs / dense.attempted_msgs) * 100).toFixed(1)
        : null;
    const reductionVsTarmac =
      champ && tarmac && tarmac.attempted_msgs > 0
        ? ((1 - champ.attempted_msgs / tarmac.attempted_msgs) * 100).toFixed(1)
        : null;

    return { champ, dense, tarmac, bnTop, reductionVsDense, reductionVsTarmac };
  }, [summary12, bnRows]);

  // Pareto Scatter Data
  const paretoData = useMemo(
    () =>
      summary12.map((r) => ({
        model: r.model,
        msgs: Number(r.attempted_msgs),
        return_mean: Number(r.mean_return),
        orders: Number(r.orders_mean),
        pdr: r.mean_pdr != null ? Number((r.mean_pdr * 100).toFixed(1)) : 100,
      })),
    [summary12]
  );

  // 12-Scenario Series Data
  const stressSeries = useMemo(() => {
    const bySc: Record<string, Record<string, any>> = {};
    for (const sc of SCENARIO_ORDER) {
      bySc[sc] = { scenario: sc, label: SCENARIO_SHORT[sc] ?? sc };
    }
    for (const row of comparisons500k) {
      const sc = String(row.scenario);
      if (!bySc[sc]) continue;
      const spec = MODEL_KEY_MAP.find((m) => m.label === row.model);
      if (!spec) continue;
      const rawVal = row[stressMetric];
      bySc[sc][spec.field] = rawVal != null ? Number(rawVal) : null;
    }
    return SCENARIO_ORDER.map((sc) => bySc[sc]);
  }, [comparisons500k, stressMetric]);

  // 16-Cell Generalization Series by Selected Preset (N=2,4,6,8)
  const genSeries = useMemo(() => {
    const fleetSizes = [2, 4, 6, 8];
    return fleetSizes.map((n) => {
      const point: Record<string, any> = { fleet: `N=${n}`, num_agents: n };
      for (const spec of MODEL_KEY_MAP) {
        const match = gen500k.find(
          (r) => r.preset === genPreset && Number(r.num_agents) === n && r.model === spec.label
        );
        point[spec.field] = match ? Number(Number(match.return_mean).toFixed(2)) : null;
      }
      return point;
    });
  }, [gen500k, genPreset]);

  // Bottleneck N=6 Filtered Rows
  const bnFilteredRows = useMemo(() => {
    return bnRows
      .filter((r) => r.scenario === bnScenario)
      .slice()
      .sort((a, b) => Number(b.return_mean) - Number(a.return_mean));
  }, [bnRows, bnScenario]);

  const bnScenarios = useMemo(() => {
    const seen: string[] = [];
    for (const r of bnRows) {
      if (!seen.includes(r.scenario)) seen.push(r.scenario);
    }
    return seen;
  }, [bnRows]);

  const statTests = useMemo(() => {
    const rows =
      statsScope === "500k"
        ? payload?.suite_500k?.statistical_tests ?? []
        : payload?.bottleneck_n6?.statistical_tests ?? [];
    return rows;
  }, [payload, statsScope]);

  const activeLivePdr =
    latestFrame?.channel_stats?.packet_delivery_ratio != null
      ? `${(latestFrame.channel_stats.packet_delivery_ratio * 100).toFixed(1)}%`
      : "—";

  return (
    <div className="flex-1 overflow-y-auto bg-slate-50 text-slate-900 select-text">
      <div className="max-w-7xl mx-auto px-6 py-6 space-y-6">
        {/* Page Header + Live Sim Link */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
          <div>
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-blue-700">
              <span>500K Multi-Seed Benchmark Suite</span>
              <span>·</span>
              <span>3 Trained Seeds (42, 101, 202)</span>
              <span>·</span>
              <span>{payload?.suite_500k?.meta?.episodes_per_seed ?? 8} Episodes / Cell</span>
            </div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 mt-1">
              Empirical Performance & Communication Analytics
            </h1>
            <p className="text-sm text-slate-600 mt-0.5">
              All metrics loaded directly from persisted evaluation CSVs and paired statistical test JSON artifacts.
            </p>
          </div>

          <div className="flex items-center gap-3">
            {isConnected && latestFrame && (
              <div className="px-3 py-2 bg-white border border-slate-200 rounded-md text-xs font-mono-data text-slate-700 flex items-center gap-3">
                <span className="flex items-center gap-1.5 font-sans font-semibold text-emerald-700">
                  <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
                  Live Sim ({latestFrame.algorithm})
                </span>
                <span>Orders: {latestFrame.stats?.completed_orders ?? 0}</span>
                <span>Msgs: {latestFrame.stats?.total_messages ?? 0}</span>
                <span>PDR: {activeLivePdr}</span>
              </div>
            )}
            <Link
              href="/simulation"
              className="px-3.5 py-2 rounded-md bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold flex items-center gap-1.5 transition-colors"
            >
              <span>Inspect Digital Twin</span>
              <ExternalLink className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>

        {loading && (
          <div className="p-8 bg-white border border-slate-200 rounded-lg text-sm text-slate-600">
            Loading persisted 500K evaluation artifacts from backend...
          </div>
        )}

        {error && (
          <div className="p-4 bg-red-50 border border-red-200 rounded-lg text-sm text-red-800 flex items-center gap-2">
            <AlertCircle className="w-4 h-4 flex-shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {!loading && !error && (
          <>
            {/* Executive KPI Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-500 uppercase tracking-wide">
                  <span>12-Sc Rank #1 Return</span>
                  <Award className="w-4 h-4 text-blue-700" />
                </div>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl font-bold font-mono-data text-slate-900">
                    {kpis.champ ? kpis.champ.mean_return.toFixed(2) : "—"}
                  </span>
                  <span className="text-xs font-semibold text-blue-700">
                    {kpis.champ ? "v3.1 Champion" : ""}
                  </span>
                </div>
                <div className="mt-1 text-xs text-slate-600 font-mono-data">
                  Default GE: {kpis.champ?.default_ge_return.toFixed(2)} ±{" "}
                  {kpis.champ?.default_ge_ci95.toFixed(2)} · {kpis.champ?.orders_mean.toFixed(2)} orders
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-500 uppercase tracking-wide">
                  <span>Traffic Compression</span>
                  <Radio className="w-4 h-4 text-emerald-600" />
                </div>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl font-bold font-mono-data text-slate-900">
                    {kpis.champ ? `${kpis.champ.attempted_msgs.toFixed(1)}` : "—"}
                  </span>
                  <span className="text-xs text-slate-600 font-medium">msgs / ep</span>
                </div>
                <div className="mt-1 text-xs text-emerald-700 font-medium">
                  {kpis.reductionVsDense ? `-${kpis.reductionVsDense}% vs Dense` : ""}
                  {kpis.reductionVsTarmac ? ` · -${kpis.reductionVsTarmac}% vs TarMAC` : ""}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-500 uppercase tracking-wide">
                  <span>12-Sc Packet Delivery (PDR)</span>
                  <CheckCircle2 className="w-4 h-4 text-blue-600" />
                </div>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl font-bold font-mono-data text-slate-900">
                    {kpis.champ?.mean_pdr != null ? `${(kpis.champ.mean_pdr * 100).toFixed(1)}%` : "—"}
                  </span>
                  <span className="text-xs text-slate-600">
                    vs {kpis.dense?.mean_pdr != null ? `${(kpis.dense.mean_pdr * 100).toFixed(1)}%` : "—"} Dense
                  </span>
                </div>
                <div className="mt-1 text-xs text-slate-600 font-mono-data">
                  Mean AoI: {kpis.champ ? `${kpis.champ.mean_aoi_ms.toFixed(0)} ms` : "—"}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-500 uppercase tracking-wide">
                  <span>Bottleneck N=6 (256 B)</span>
                  <ShieldCheck className="w-4 h-4 text-emerald-700" />
                </div>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl font-bold font-mono-data text-slate-900">
                    {kpis.bnTop ? Number(kpis.bnTop.return_mean).toFixed(2) : "—"}
                  </span>
                  <span className="text-xs font-semibold text-emerald-700">
                    {kpis.bnTop?.pdr != null ? `PDR ${Number(kpis.bnTop.pdr).toFixed(3)}` : ""}
                  </span>
                </div>
                <div className="mt-1 text-xs text-slate-600 font-mono-data">
                  {kpis.bnTop ? `${Number(kpis.bnTop.orders_mean).toFixed(2)} orders · ${Number(kpis.bnTop.attempted_msgs).toFixed(1)} msgs/ep` : ""}
                </div>
              </div>
            </div>

            {/* Chart Row 1: Pareto + 12-Scenario Stress */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              {/* Pareto Frontier */}
              <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5">
                <div className="mb-4">
                  <h2 className="text-sm font-bold text-slate-900">
                    Communication-Performance Pareto Frontier (12 Regimes)
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Top-left corner is optimal: maximum episode return at minimum attempted channel traffic.
                  </p>
                </div>
                <div className="h-[300px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 12, right: 16, bottom: 20, left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis
                        type="number"
                        dataKey="msgs"
                        name="Msgs/Ep"
                        tick={{ fontSize: 11, fill: "#475569" }}
                        label={{ value: "Attempted Messages / Ep", position: "bottom", offset: 4, fontSize: 11, fill: "#475569" }}
                      />
                      <YAxis
                        type="number"
                        dataKey="return_mean"
                        name="Return"
                        domain={[32, 58]}
                        tick={{ fontSize: 11, fill: "#475569" }}
                      />
                      <ZAxis type="number" dataKey="orders" range={[90, 260]} />
                      <Tooltip
                        cursor={{ strokeDasharray: "3 3" }}
                        contentStyle={{
                          backgroundColor: "#ffffff",
                          borderColor: "#cbd5e1",
                          borderRadius: "6px",
                          fontSize: "12px",
                        }}
                        formatter={(value: any, name: any) => [value, name]}
                        labelFormatter={(_label, items) => items?.[0]?.payload?.model ?? ""}
                      />
                      <Scatter name="Models" data={paretoData}>
                        {paretoData.map((entry, idx) => (
                          <Cell
                            key={`cell-${idx}`}
                            fill={MODEL_COLORS[entry.model] ?? "#334155"}
                          />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* 12-Scenario Network Stress Curve */}
              <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div>
                    <h2 className="text-sm font-bold text-slate-900">
                      12-Regime Network & RF Channel Stress Profile
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Evaluated across packet drops (5-30%), delays (50-200ms), Gilbert-Elliott bursts, and 256 B/step caps.
                    </p>
                  </div>
                  <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-md border border-slate-200 text-xs">
                    {[
                      { id: "return_mean", label: "Return" },
                      { id: "pdr", label: "PDR" },
                      { id: "attempted_msgs", label: "Msgs" },
                      { id: "aoi_ms", label: "AoI (ms)" },
                    ].map((tab) => (
                      <button
                        key={tab.id}
                        onClick={() => setStressMetric(tab.id as any)}
                        className={`px-2.5 py-1 rounded font-medium ${
                          stressMetric === tab.id
                            ? "bg-white text-blue-700 border border-slate-300 font-semibold"
                            : "text-slate-600 hover:text-slate-900"
                        }`}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="h-[300px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={stressSeries} margin={{ top: 10, right: 16, bottom: 20, left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis
                        dataKey="label"
                        tick={{ fontSize: 10, fill: "#475569" }}
                        interval={0}
                        angle={-25}
                        textAnchor="end"
                        height={46}
                      />
                      <YAxis tick={{ fontSize: 11, fill: "#475569" }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#ffffff",
                          borderColor: "#cbd5e1",
                          borderRadius: "6px",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      {MODEL_KEY_MAP.map((m) => (
                        <Line
                          key={m.field}
                          type="monotone"
                          dataKey={m.field}
                          name={m.short}
                          stroke={m.color}
                          strokeWidth={m.field === "v31" ? 2.8 : 1.7}
                          dot={{ r: m.field === "v31" ? 3.5 : 2 }}
                          connectNulls
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Chart Row 2: Unseen 16-Cell Scalability + Bottleneck N=6 */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              {/* Unseen Fleet & Layout Generalization */}
              <div className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div>
                    <h2 className="text-sm font-bold text-slate-900">
                      Unseen Layout & Fleet Scalability (N = 2, 4, 6, 8 AMRs)
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Models trained solely on Medium N=4; evaluated zero-shot across 16 cells.
                    </p>
                  </div>
                  <select
                    value={genPreset}
                    onChange={(e) => setGenPreset(e.target.value)}
                    className="bg-white border border-slate-300 text-slate-800 text-xs font-medium rounded-md px-2.5 py-1.5"
                  >
                    <option value="bottleneck">Layout: Bottleneck (Tight Corridor)</option>
                    <option value="small">Layout: Small (Dense)</option>
                    <option value="medium">Layout: Medium (Standard)</option>
                    <option value="large">Layout: Large (Wide)</option>
                  </select>
                </div>
                <div className="h-[280px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={genSeries} margin={{ top: 10, right: 12, bottom: 10, left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="fleet" tick={{ fontSize: 11, fill: "#475569" }} />
                      <YAxis tick={{ fontSize: 11, fill: "#475569" }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#ffffff",
                          borderColor: "#cbd5e1",
                          borderRadius: "6px",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      {MODEL_KEY_MAP.map((m) => (
                        <Bar key={m.field} dataKey={m.field} name={m.short} fill={m.color} radius={[3, 3, 0, 0]} />
                      ))}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Bottleneck N=6 Scenario Breakdown */}
              <div className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div>
                    <h2 className="text-sm font-bold text-slate-900">
                      Bottleneck N=6 Corridor & Occlusion Stress Breakdown
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Hard coordination under 6 AMRs in single-lane bottleneck + finite range / rack occlusion.
                    </p>
                  </div>
                  <select
                    value={bnScenario}
                    onChange={(e) => setBnScenario(e.target.value)}
                    className="bg-white border border-slate-300 text-slate-800 text-xs font-medium rounded-md px-2.5 py-1.5"
                  >
                    {bnScenarios.map((sc) => (
                      <option key={sc} value={sc}>
                        {sc}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="h-[280px] overflow-y-auto border border-slate-200 rounded-md">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 sticky top-0">
                      <tr>
                        <th className="py-2 px-3 font-semibold">Model</th>
                        <th className="py-2 px-2 font-semibold text-right">Return</th>
                        <th className="py-2 px-2 font-semibold text-right">Orders</th>
                        <th className="py-2 px-2 font-semibold text-right">Msgs</th>
                        <th className="py-2 px-2 font-semibold text-right">PDR</th>
                        <th className="py-2 px-3 font-semibold text-right">AoI (ms)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono-data">
                      {bnFilteredRows.map((row) => {
                        const isOurs = String(row.model).startsWith("R2C-MAPPO");
                        return (
                          <tr
                            key={`${row.scenario}-${row.model}`}
                            className={isOurs ? "bg-blue-50/50 font-semibold" : "hover:bg-slate-50"}
                          >
                            <td className="py-2 px-3 font-sans text-slate-900">{row.model}</td>
                            <td className="py-2 px-2 text-right text-slate-900">
                              {Number(row.return_mean).toFixed(2)}
                            </td>
                            <td className="py-2 px-2 text-right">{Number(row.orders_mean).toFixed(2)}</td>
                            <td className="py-2 px-2 text-right">{Number(row.attempted_msgs).toFixed(1)}</td>
                            <td className="py-2 px-2 text-right">
                              {row.pdr != null ? Number(row.pdr).toFixed(3) : "—"}
                            </td>
                            <td className="py-2 px-3 text-right">{Number(row.aoi_ms).toFixed(0)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            {/* 12-Scenario Summary Table */}
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200 bg-slate-50 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-bold text-slate-900">
                    12-Regime Mean Benchmark Leaderboard (500K Final Checkpoints)
                  </h2>
                  <p className="text-xs text-slate-500">
                    Mean across 12 RF network scenarios (default GE, ideal, drops 5-30%, delays 50-200ms, burst, 256B, combined).
                  </p>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 uppercase tracking-wider text-[11px]">
                    <tr>
                      <th className="py-2.5 px-4 font-semibold">Rank</th>
                      <th className="py-2.5 px-4 font-semibold">Model</th>
                      <th className="py-2.5 px-3 font-semibold text-right">12-Sc Return</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Default GE ± 95% CI</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Orders</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Msgs / Ep</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Mean PDR</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Mean AoI</th>
                      <th className="py-2.5 px-4 font-semibold text-right">Collisions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono-data">
                    {summary12.map((row) => {
                      const isChamp = row.rank === 1;
                      return (
                        <tr
                          key={row.model}
                          className={isChamp ? "bg-blue-50/70" : "hover:bg-slate-50"}
                        >
                          <td className="py-2.5 px-4 font-bold text-slate-700">#{row.rank}</td>
                          <td className="py-2.5 px-4 font-sans font-semibold text-slate-900">
                            {row.model}
                          </td>
                          <td className="py-2.5 px-3 text-right font-bold text-slate-900">
                            {row.mean_return.toFixed(2)}
                          </td>
                          <td className="py-2.5 px-3 text-right text-slate-700">
                            {row.default_ge_return.toFixed(2)} ± {row.default_ge_ci95.toFixed(2)}
                          </td>
                          <td className="py-2.5 px-3 text-right">{row.orders_mean.toFixed(2)}</td>
                          <td className="py-2.5 px-3 text-right font-semibold text-blue-700">
                            {row.attempted_msgs.toFixed(1)}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            {row.mean_pdr != null ? row.mean_pdr.toFixed(3) : "—"}
                          </td>
                          <td className="py-2.5 px-3 text-right">{row.mean_aoi_ms.toFixed(1)} ms</td>
                          <td className="py-2.5 px-4 text-right">{row.collisions_mean.toFixed(1)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Paired Statistical Significance Table */}
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200 bg-slate-50 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                    <Activity className="w-4 h-4 text-blue-700" />
                    Paired Statistical Significance (Holm-Bonferroni Corrected)
                  </h2>
                  <p className="text-xs text-slate-500">
                    Paired seed comparisons reporting Student t-statistic, Holm-adjusted p-value, and Cohen&apos;s d effect size.
                  </p>
                </div>
                <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-md border border-slate-200 text-xs">
                  <button
                    onClick={() => setStatsScope("500k")}
                    className={`px-2.5 py-1 rounded font-medium ${
                      statsScope === "500k"
                        ? "bg-white text-blue-700 border border-slate-300 font-semibold"
                        : "text-slate-600"
                    }`}
                  >
                    12-Sc 500K Tests
                  </button>
                  <button
                    onClick={() => setStatsScope("bottleneck")}
                    className={`px-2.5 py-1 rounded font-medium ${
                      statsScope === "bottleneck"
                        ? "bg-white text-blue-700 border border-slate-300 font-semibold"
                        : "text-slate-600"
                    }`}
                  >
                    Bottleneck N=6 Tests
                  </button>
                </div>
              </div>
              <div className="overflow-x-auto max-h-[340px]">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 sticky top-0">
                    <tr>
                      <th className="py-2 px-4 font-semibold">Scenario</th>
                      <th className="py-2 px-3 font-semibold">Metric</th>
                      <th className="py-2 px-3 font-semibold">Comparison</th>
                      <th className="py-2 px-3 font-semibold text-right">R2C Mean</th>
                      <th className="py-2 px-3 font-semibold text-right">Base Mean</th>
                      <th className="py-2 px-3 font-semibold text-right">Diff</th>
                      <th className="py-2 px-3 font-semibold text-right">Cohen&apos;s d</th>
                      <th className="py-2 px-3 font-semibold text-right">Holm p</th>
                      <th className="py-2 px-4 font-semibold text-center">Sig (0.05)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono-data">
                    {statTests.map((t, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        <td className="py-2 px-4 text-slate-700">{t.scenario}</td>
                        <td className="py-2 px-3 font-sans text-slate-600">{t.metric}</td>
                        <td className="py-2 px-3 font-sans font-medium text-slate-900">{t.comparison}</td>
                        <td className="py-2 px-3 text-right">{Number(t.r2c_mean).toFixed(2)}</td>
                        <td className="py-2 px-3 text-right">{Number(t.base_mean).toFixed(2)}</td>
                        <td
                          className={`py-2 px-3 text-right font-semibold ${
                            Number(t.mean_diff) > 0 ? "text-emerald-700" : "text-slate-600"
                          }`}
                        >
                          {Number(t.mean_diff) > 0 ? "+" : ""}
                          {Number(t.mean_diff).toFixed(2)}
                        </td>
                        <td className="py-2 px-3 text-right">{Number(t.cohen_d).toFixed(2)}</td>
                        <td className="py-2 px-3 text-right">
                          {Number(t.holm_p_value) < 0.001
                            ? "< 0.001"
                            : Number(t.holm_p_value).toFixed(4)}
                        </td>
                        <td className="py-2 px-4 text-center font-sans">
                          {t.significant_holm_05 ? (
                            <span className="px-2 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-700 font-semibold">
                              Significant
                            </span>
                          ) : (
                            <span className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200 text-slate-500">
                              ns
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Cross-Paradigm CPU ML / DL / QMIX Benchmark Table */}
            {payload?.ml_dl_baselines && (
              <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-5 py-3.5 border-b border-slate-200 bg-slate-50">
                  <h2 className="text-sm font-bold text-slate-900">
                    Cross-Paradigm Baselines: Classical ML, Supervised DL & Discrete Value-Based RL (3 Seeds, Held-Out Test Split)
                  </h2>
                  <p className="text-xs text-slate-500">
                    All classical ML, neural behavioral cloning (MLP, ResMLP, GRU, Transformer), and 50K discrete IDQN/QMIX baselines executed cleanly on local CPU against the strict test split.
                  </p>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 uppercase tracking-wider text-[11px]">
                      <tr>
                        <th className="py-2.5 px-4 font-semibold">Paradigm</th>
                        <th className="py-2.5 px-4 font-semibold">Model</th>
                        <th className="py-2.5 px-3 font-semibold text-right">Return ± 95% CI</th>
                        <th className="py-2.5 px-3 font-semibold text-right">Orders / Ep</th>
                        <th className="py-2.5 px-3 font-semibold text-right">Collisions</th>
                        <th className="py-2.5 px-3 font-semibold text-right">Val Action MSE</th>
                        <th className="py-2.5 px-4 font-semibold text-right">Train Time (s)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono-data">
                      {[
                        ...(payload.ml_dl_baselines.ml ?? []),
                        ...(payload.ml_dl_baselines.supervised_dl ?? []),
                        ...(payload.ml_dl_baselines.discrete_rl ?? []),
                      ].map((row: any) => (
                        <tr key={row.model} className="hover:bg-slate-50">
                          <td className="py-2 px-4 font-sans text-slate-600">{row.category}</td>
                          <td className="py-2 px-4 font-sans font-semibold text-slate-900">{row.model}</td>
                          <td className="py-2 px-3 text-right font-bold text-slate-900">
                            {Number(row.return_mean).toFixed(2)} ± {Number(row.return_ci95).toFixed(2)}
                          </td>
                          <td className="py-2 px-3 text-right">{Number(row.orders_mean).toFixed(2)}</td>
                          <td className="py-2 px-3 text-right">{Number(row.collisions_mean).toFixed(1)}</td>
                          <td className="py-2 px-3 text-right">
                            {Number(row.val_action_mse) > 0 ? Number(row.val_action_mse).toFixed(4) : "—"}
                          </td>
                          <td className="py-2 px-4 text-right">{Number(row.train_time_sec).toFixed(1)}s</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {/* Generated Publication Figures Gallery */}
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-base font-bold text-slate-900">
                    Publication-Ready Research Figures (300 DPI / Vector PDF)
                  </h2>
                  <p className="text-xs text-slate-500">
                    Generated via <code>scripts/generate_arch_diagrams.py</code> & <code>scripts/generate_figures.py</code> from verified CSV/JSON results.
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {FIGURE_ITEMS.filter((fig) => !fig.requiresMlDl || payload?.has_ml_dl_results).map((fig) => (
                  <div
                    key={fig.id}
                    className="bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col"
                  >
                    <div className="px-4 py-2.5 border-b border-slate-200 bg-slate-50 flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-slate-800">{fig.title}</span>
                      <div className="flex items-center gap-2 text-[11px]">
                        <a
                          href={`/api/experiments/figures/${fig.id}.png`}
                          target="_blank"
                          rel="noreferrer"
                          className="text-blue-700 hover:underline font-medium flex items-center gap-1"
                        >
                          <Download className="w-3 h-3" /> PNG
                        </a>
                        <a
                          href={`/api/experiments/figures/${fig.id}.pdf`}
                          target="_blank"
                          rel="noreferrer"
                          className="text-slate-600 hover:underline font-medium"
                        >
                          PDF
                        </a>
                      </div>
                    </div>
                    <div className="p-3 bg-white flex-1 flex items-center justify-center">
                      <img
                        src={`/api/experiments/figures/${fig.id}.png`}
                        alt={fig.title}
                        className="w-full h-auto rounded border border-slate-100"
                      />
                    </div>
                    <div className="px-4 py-2 border-t border-slate-100 text-[11px] text-slate-500">
                      {fig.caption}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
