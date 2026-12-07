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
import { AlertCircle, ArrowUpRight, Download } from "lucide-react";

const MODEL_COLORS: Record<string, string> = {
  "R2C-MAPPO v3.1 (Ours, th=0.65)": "#1d4ed8",
  "R2C-MAPPO v3.2 Sparse (Ours, th=0.60)": "#4b5565",
  IPPO: "#16a34a",
  "TarMAC-Style MAPPO": "#d97706",
  "MAPPO (No Comm)": "#6b7487",
  "Dense MAPPO": "#dc2626",
  "Heuristic-A*": "#9ca3af",
  "IC3Net-Style MAPPO": "#7c3aed",
  "MA-DyRoLT-Style MAPPO": "#0f766e",
  "TGN-APC-Style MAPPO": "#94a3b8",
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
  delay_50ms: "Delay 50ms",
  delay_100ms: "Delay 100ms",
  delay_200ms: "Delay 200ms",
  burst_ge: "Burst GE",
  bw_limited_256B: "256 B cap",
  combined_stress: "Combined",
};

const MODEL_KEY_MAP: Array<{ label: string; field: string; short: string; color: string }> = [
  { label: "R2C-MAPPO v3.1 (Ours, th=0.65)", field: "v31", short: "R2C v3.1", color: "#1d4ed8" },
  { label: "R2C-MAPPO v3.2 Sparse (Ours, th=0.60)", field: "v32", short: "R2C v3.2", color: "#374151" },
  { label: "IPPO", field: "ippo", short: "IPPO", color: "#16a34a" },
  { label: "TarMAC-Style MAPPO", field: "tarmac", short: "TarMAC", color: "#d97706" },
  { label: "MAPPO (No Comm)", field: "mappo", short: "MAPPO", color: "#6b7487" },
  { label: "Dense MAPPO", field: "dense", short: "Dense", color: "#dc2626" },
  { label: "Heuristic-A*", field: "heur", short: "Heuristic-A*", color: "#9ca3af" },
];

const FIGURE_ITEMS: Array<{ id: string; title: string; caption: string; requiresMlDl?: boolean }> = [
  {
    id: "fig_arch_overview",
    title: "Fig 1 · Channel bottlenecks vs. R2C-MAPPO mechanisms (C1–C4)",
    caption: "Mapping between diagnosed RF channel failures and R2C-MAPPO architectural innovations",
  },
  {
    id: "fig_arch_pipeline",
    title: "Fig 2 · End-to-end 6-stage R2C-MAPPO CTDE system architecture",
    caption: "Decentralized robot execution pipeline alongside centralized PPO training & auxiliary decoders",
  },
  {
    id: "fig1_pareto_return_vs_messages",
    title: "Fig 3 · Pareto efficiency (mean return vs. attempted messages)",
    caption: "12-regime mean across 3 trained seeds; R2C-MAPPO v3.1 leads at 10.7 msgs/ep",
  },
  {
    id: "fig2_training_progression_curves",
    title: "Fig 4 · 500K validation progression & critic explained variance",
    caption: "Deterministic validation return and smoothed critic EV across 500K environment steps",
  },
  {
    id: "fig3_bottleneck_fleet_scalability",
    title: "Fig 5 · Unseen bottleneck topology scalability (N = 2, 4, 6, 8)",
    caption: "Zero-shot transfer to single-lane bottleneck geometry across fleet sizes",
  },
  {
    id: "fig4_bandwidth_and_bottleneck_stress",
    title: "Fig 6 · 256 B/step bandwidth & occluded N=6 corridor stress",
    caption: "Packet delivery ratio resilience and episode return under severe channel congestion",
  },
  {
    id: "fig5_ml_dl_comparison",
    title: "Fig 7 · Cross-paradigm comparison (ML vs. DL vs. IDQN/QMIX vs. RL)",
    caption: "Held-out evaluation across classical ML, supervised DL BC, discrete RL, and CTDE",
    requiresMlDl: true,
  },
  {
    id: "fig6_ablation_progression",
    title: "Fig 8 · Stage-1 ablation recovery (v2 to v3.1) & budget scaling",
    caption: "Evolutionary recovery (+17.86 return at 50K) and scaling through 500K steps",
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

    const returnLiftDense =
      champ && dense ? `+${(champ.mean_return - dense.mean_return).toFixed(2)} vs Dense MAPPO` : "";
    const reductionVsDense =
      champ && dense && dense.attempted_msgs > 0
        ? `-${((1 - champ.attempted_msgs / dense.attempted_msgs) * 100).toFixed(1)}% vs Dense`
        : "";
    const reductionVsTarmac =
      champ && tarmac && tarmac.attempted_msgs > 0
        ? `-${((1 - champ.attempted_msgs / tarmac.attempted_msgs) * 100).toFixed(1)}% vs TarMAC`
        : "";

    return { champ, dense, tarmac, bnTop, returnLiftDense, reductionVsDense, reductionVsTarmac };
  }, [summary12, bnRows]);

  const paretoData = useMemo(
    () =>
      summary12.map((r) => ({
        model: r.model,
        msgs: Number(r.attempted_msgs),
        return_mean: Number(r.mean_return),
        orders: Number(r.orders_mean),
      })),
    [summary12]
  );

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
    return statsScope === "500k"
      ? payload?.suite_500k?.statistical_tests ?? []
      : payload?.bottleneck_n6?.statistical_tests ?? [];
  }, [payload, statsScope]);

  return (
    <div className="flex-1 overflow-y-auto bg-[#f5f7fa] text-[#111827] select-text">
      <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
        {/* Page Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 pb-5 border-b border-[rgba(17,24,39,0.08)]">
          <div>
            <div className="text-[12px] font-mono-data text-[#6b7487]">
              500K multi-seed suite · Seeds 42, 101, 202 · {payload?.suite_500k?.meta?.episodes_per_seed ?? 8} episodes / cell
            </div>
            <h1 className="text-[28px] leading-[1.15] font-medium text-[#111827] mt-1.5">
              Empirical performance & communication analytics
            </h1>
            <p className="text-[14px] text-[#4b5565] mt-1">
              Metrics loaded from persisted evaluation CSV and paired statistical test artifacts
            </p>
          </div>

          <div className="flex items-center gap-3">
            {isConnected && latestFrame && (
              <div className="h-8 px-3 bg-white border border-[rgba(17,24,39,0.08)] rounded-[8px] text-[12px] font-mono-data text-[#4b5565] flex items-center gap-3">
                <span className="flex items-center gap-1.5 font-sans text-[#111827]">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#16a34a]" />
                  {latestFrame.algorithm}
                </span>
                <span>{latestFrame.stats?.completed_orders ?? 0} ord</span>
                <span>{latestFrame.stats?.total_messages ?? 0} msgs</span>
              </div>
            )}
            <Link href="/simulation" className="ctrl-btn-primary">
              <span>Inspect simulation</span>
              <ArrowUpRight className="w-4 h-4" strokeWidth={1.5} />
            </Link>
          </div>
        </div>

        {loading && (
          <div className="surface-card p-6 text-[13px] text-[#6b7487]">
            Loading persisted 500K evaluation artifacts
          </div>
        )}

        {error && (
          <div className="surface-card p-4 border-[#dc2626]/30 text-[13px] text-[#dc2626] flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" strokeWidth={1.5} />
            <span>{error}</span>
          </div>
        )}

        {!loading && !error && (
          <>
            {/* Compact Stat Row (Numbers Only) */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="surface-card p-5">
                <div className="text-[13px] text-[#4b5565]">12-regime mean return</div>
                <div className="mt-2 text-[28px] leading-none font-medium font-mono-data text-[#111827]">
                  {kpis.champ ? kpis.champ.mean_return.toFixed(2) : "—"}
                </div>
                <div className="mt-2.5 text-[12px] font-mono-data text-[#1d4ed8]">
                  {kpis.returnLiftDense || "R2C-MAPPO v3.1 rank 1"}
                </div>
              </div>

              <div className="surface-card p-5">
                <div className="text-[13px] text-[#4b5565]">Attempted messages / ep</div>
                <div className="mt-2 text-[28px] leading-none font-medium font-mono-data text-[#111827]">
                  {kpis.champ ? kpis.champ.attempted_msgs.toFixed(1) : "—"}
                </div>
                <div className="mt-2.5 text-[12px] font-mono-data text-[#16a34a]">
                  {kpis.reductionVsDense} {kpis.reductionVsTarmac ? `· ${kpis.reductionVsTarmac}` : ""}
                </div>
              </div>

              <div className="surface-card p-5">
                <div className="text-[13px] text-[#4b5565]">Packet delivery ratio</div>
                <div className="mt-2 text-[28px] leading-none font-medium font-mono-data text-[#111827]">
                  {kpis.champ?.mean_pdr != null ? `${(kpis.champ.mean_pdr * 100).toFixed(1)}%` : "—"}
                </div>
                <div className="mt-2.5 text-[12px] font-mono-data text-[#6b7487]">
                  vs {kpis.dense?.mean_pdr != null ? `${(kpis.dense.mean_pdr * 100).toFixed(1)}%` : "—"} Dense · AoI {kpis.champ ? `${kpis.champ.mean_aoi_ms.toFixed(0)} ms` : "—"}
                </div>
              </div>

              <div className="surface-card p-5">
                <div className="text-[13px] text-[#4b5565]">Bottleneck N=6 (256 B cap)</div>
                <div className="mt-2 text-[28px] leading-none font-medium font-mono-data text-[#111827]">
                  {kpis.bnTop ? Number(kpis.bnTop.return_mean).toFixed(2) : "—"}
                </div>
                <div className="mt-2.5 text-[12px] font-mono-data text-[#16a34a]">
                  {kpis.bnTop?.pdr != null
                    ? `PDR ${Number(kpis.bnTop.pdr).toFixed(3)} · ${Number(kpis.bnTop.attempted_msgs).toFixed(1)} msgs`
                    : ""}
                </div>
              </div>
            </div>

            {/* Asymmetric Primary Section: 2/3 Wide Main Chart + 1/3 Ranked Compact Leaderboard */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-8 surface-card p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div>
                    <h2 className="text-[15px] font-medium text-[#111827]">
                      12-regime RF channel stress profile
                    </h2>
                    <p className="text-[13px] text-[#6b7487] mt-0.5">
                      Drops (5–30%), delays (50–200 ms), Gilbert-Elliott bursts, and 256 B/step caps
                    </p>
                  </div>
                  <div className="flex items-center gap-1 bg-[#eceff4] p-1 rounded-[8px] border border-[rgba(17,24,39,0.08)] text-[12px]">
                    {[
                      { id: "return_mean", label: "Return" },
                      { id: "pdr", label: "PDR" },
                      { id: "attempted_msgs", label: "Msgs" },
                      { id: "aoi_ms", label: "AoI (ms)" },
                    ].map((tab) => (
                      <button
                        key={tab.id}
                        onClick={() => setStressMetric(tab.id as any)}
                        className={`h-7 px-2.5 rounded-[6px] transition-colors duration-150 ${
                          stressMetric === tab.id
                            ? "bg-white text-[#111827] border border-[rgba(17,24,39,0.12)] font-medium"
                            : "text-[#6b7487] hover:text-[#111827]"
                        }`}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="h-[340px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={stressSeries} margin={{ top: 10, right: 16, bottom: 20, left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(17,24,39,0.08)" />
                      <XAxis
                        dataKey="label"
                        tick={{ fontSize: 11, fill: "#6b7487" }}
                        interval={0}
                        angle={-25}
                        textAnchor="end"
                        height={46}
                      />
                      <YAxis tick={{ fontSize: 11, fill: "#6b7487" }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#ffffff",
                          borderColor: "rgba(17,24,39,0.12)",
                          borderRadius: "8px",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />
                      {MODEL_KEY_MAP.map((m) => (
                        <Line
                          key={m.field}
                          type="monotone"
                          dataKey={m.field}
                          name={m.short}
                          stroke={m.color}
                          strokeWidth={m.field === "v31" ? 2.6 : 1.5}
                          dot={{ r: m.field === "v31" ? 3 : 2 }}
                          connectNulls
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Ranked Compact List (1/3 width) */}
              <div className="lg:col-span-4 surface-card p-5 flex flex-col">
                <div className="mb-3">
                  <h2 className="text-[15px] font-medium text-[#111827]">
                    12-regime ranking
                  </h2>
                  <p className="text-[13px] text-[#6b7487] mt-0.5">
                    Mean return & message volume across all regimes
                  </p>
                </div>
                <div className="flex-1 overflow-y-auto divide-y divide-[rgba(17,24,39,0.06)]">
                  {summary12.map((row) => {
                    const isTop = row.rank === 1;
                    return (
                      <div key={row.model} className="py-2.5 flex items-center justify-between gap-2 text-[13px]">
                        <div className="min-w-0 flex items-center gap-2.5">
                          <span className="font-mono-data text-[12px] text-[#6b7487] w-5 shrink-0">
                            {row.rank}.
                          </span>
                          <div className="min-w-0">
                            <div className={`truncate ${isTop ? "font-medium text-[#111827]" : "text-[#4b5565]"}`}>
                              {row.model}
                            </div>
                            <div className="text-[12px] font-mono-data text-[#6b7487]">
                              {row.attempted_msgs.toFixed(1)} msgs · {row.orders_mean.toFixed(2)} ord
                            </div>
                          </div>
                        </div>
                        <span
                          className={`font-mono-data text-[13px] shrink-0 ${
                            isTop ? "font-medium text-[#1d4ed8]" : "text-[#111827]"
                          }`}
                        >
                          {row.mean_return.toFixed(2)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Asymmetric Secondary Section: Pareto Chart + Generalization Bars + Bottleneck Table */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-5 surface-card p-5">
                <div className="mb-4">
                  <h2 className="text-[15px] font-medium text-[#111827]">
                    Communication Pareto frontier
                  </h2>
                  <p className="text-[13px] text-[#6b7487] mt-0.5">
                    Top-left region achieves higher return with lower channel traffic
                  </p>
                </div>
                <div className="h-[290px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 12, right: 16, bottom: 20, left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(17,24,39,0.08)" />
                      <XAxis
                        type="number"
                        dataKey="msgs"
                        name="Msgs/ep"
                        tick={{ fontSize: 11, fill: "#6b7487" }}
                        label={{ value: "Attempted msgs / ep", position: "bottom", offset: 4, fontSize: 11, fill: "#6b7487" }}
                      />
                      <YAxis
                        type="number"
                        dataKey="return_mean"
                        name="Return"
                        domain={[24, 58]}
                        tick={{ fontSize: 11, fill: "#6b7487" }}
                      />
                      <ZAxis type="number" dataKey="orders" range={[80, 220]} />
                      <Tooltip
                        cursor={{ strokeDasharray: "3 3" }}
                        contentStyle={{
                          backgroundColor: "#ffffff",
                          borderColor: "rgba(17,24,39,0.12)",
                          borderRadius: "8px",
                          fontSize: "12px",
                        }}
                        labelFormatter={(_label, items) => items?.[0]?.payload?.model ?? ""}
                      />
                      <Scatter name="Models" data={paretoData}>
                        {paretoData.map((entry, idx) => (
                          <Cell key={`cell-${idx}`} fill={MODEL_COLORS[entry.model] ?? "#6b7487"} />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="lg:col-span-7 surface-card p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div>
                    <h2 className="text-[15px] font-medium text-[#111827]">
                      Zero-shot topology & fleet scalability
                    </h2>
                    <p className="text-[13px] text-[#6b7487] mt-0.5">
                      Trained solely on Medium N=4 and transferred across 16 cells
                    </p>
                  </div>
                  <select
                    value={genPreset}
                    onChange={(e) => setGenPreset(e.target.value)}
                    className="ctrl-select"
                  >
                    <option value="bottleneck">Layout: Bottleneck</option>
                    <option value="small">Layout: Small</option>
                    <option value="medium">Layout: Medium</option>
                    <option value="large">Layout: Large</option>
                  </select>
                </div>
                <div className="h-[290px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={genSeries} margin={{ top: 10, right: 12, bottom: 10, left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(17,24,39,0.08)" />
                      <XAxis dataKey="fleet" tick={{ fontSize: 11, fill: "#6b7487" }} />
                      <YAxis tick={{ fontSize: 11, fill: "#6b7487" }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#ffffff",
                          borderColor: "rgba(17,24,39,0.12)",
                          borderRadius: "8px",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />
                      {MODEL_KEY_MAP.map((m) => (
                        <Bar key={m.field} dataKey={m.field} name={m.short} fill={m.color} radius={[4, 4, 0, 0]} />
                      ))}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Full 12-Regime Benchmark Table */}
            <div className="surface-card overflow-hidden">
              <div className="px-5 py-4 border-b border-[rgba(17,24,39,0.08)] flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-[15px] font-medium text-[#111827]">
                    12-regime mean leaderboard (500K checkpoints)
                  </h2>
                  <p className="text-[13px] text-[#6b7487] mt-0.5">
                    Mean return, default Gilbert-Elliott confidence interval, throughput, and RF telemetry
                  </p>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-[13px] text-left">
                  <thead className="bg-[#f5f7fa] border-b border-[rgba(17,24,39,0.08)] text-[#4b5565] text-[12px]">
                    <tr>
                      <th className="py-2.5 px-4 font-medium">Rank</th>
                      <th className="py-2.5 px-4 font-medium">Model</th>
                      <th className="py-2.5 px-3 font-medium text-right">12-Sc return</th>
                      <th className="py-2.5 px-3 font-medium text-right">Default GE ± CI95</th>
                      <th className="py-2.5 px-3 font-medium text-right">Orders</th>
                      <th className="py-2.5 px-3 font-medium text-right">Msgs / ep</th>
                      <th className="py-2.5 px-3 font-medium text-right">Mean PDR</th>
                      <th className="py-2.5 px-3 font-medium text-right">Mean AoI</th>
                      <th className="py-2.5 px-4 font-medium text-right">Collisions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[rgba(17,24,39,0.06)] font-mono-data">
                    {summary12.map((row) => {
                      const isChamp = row.rank === 1;
                      return (
                        <tr
                          key={row.model}
                          className={isChamp ? "bg-[#eceff4]/70" : "hover:bg-[#f5f7fa]"}
                        >
                          <td className="py-2.5 px-4 text-[#6b7487]">{row.rank}</td>
                          <td className="py-2.5 px-4 font-sans font-medium text-[#111827]">
                            {row.model}
                          </td>
                          <td className="py-2.5 px-3 text-right font-medium text-[#111827]">
                            {row.mean_return.toFixed(2)}
                          </td>
                          <td className="py-2.5 px-3 text-right text-[#4b5565]">
                            {row.default_ge_return.toFixed(2)} ± {row.default_ge_ci95.toFixed(2)}
                          </td>
                          <td className="py-2.5 px-3 text-right text-[#111827]">{row.orders_mean.toFixed(2)}</td>
                          <td className={`py-2.5 px-3 text-right ${isChamp ? "text-[#1d4ed8] font-medium" : "text-[#4b5565]"}`}>
                            {row.attempted_msgs.toFixed(1)}
                          </td>
                          <td className="py-2.5 px-3 text-right text-[#4b5565]">
                            {row.mean_pdr != null ? row.mean_pdr.toFixed(3) : "—"}
                          </td>
                          <td className="py-2.5 px-3 text-right text-[#4b5565]">{row.mean_aoi_ms.toFixed(1)} ms</td>
                          <td className="py-2.5 px-4 text-right text-[#4b5565]">{row.collisions_mean.toFixed(1)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Bottleneck N=6 + Paired Statistical Significance */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-6 surface-card overflow-hidden">
                <div className="px-5 py-4 border-b border-[rgba(17,24,39,0.08)] flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-[15px] font-medium text-[#111827]">
                      Bottleneck N=6 corridor & occlusion stress
                    </h2>
                    <p className="text-[13px] text-[#6b7487] mt-0.5">
                      Single-lane congestion with 6 AMRs under range and rack LoS occlusion
                    </p>
                  </div>
                  <select
                    value={bnScenario}
                    onChange={(e) => setBnScenario(e.target.value)}
                    className="ctrl-select"
                  >
                    {bnScenarios.map((sc) => (
                      <option key={sc} value={sc}>
                        {sc}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="overflow-x-auto max-h-[340px]">
                  <table className="w-full text-[12px] text-left">
                    <thead className="bg-[#f5f7fa] border-b border-[rgba(17,24,39,0.08)] text-[#4b5565] sticky top-0">
                      <tr>
                        <th className="py-2.5 px-4 font-medium">Model</th>
                        <th className="py-2.5 px-2 font-medium text-right">Return</th>
                        <th className="py-2.5 px-2 font-medium text-right">Orders</th>
                        <th className="py-2.5 px-2 font-medium text-right">Msgs</th>
                        <th className="py-2.5 px-2 font-medium text-right">PDR</th>
                        <th className="py-2.5 px-4 font-medium text-right">AoI</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[rgba(17,24,39,0.06)] font-mono-data">
                      {bnFilteredRows.map((row) => {
                        const isOurs = String(row.model).startsWith("R2C-MAPPO v3.1");
                        return (
                          <tr
                            key={`${row.scenario}-${row.model}`}
                            className={isOurs ? "bg-[#eceff4]/70" : "hover:bg-[#f5f7fa]"}
                          >
                            <td className="py-2 px-4 font-sans text-[#111827]">{row.model}</td>
                            <td className="py-2 px-2 text-right font-medium text-[#111827]">
                              {Number(row.return_mean).toFixed(2)}
                            </td>
                            <td className="py-2 px-2 text-right text-[#4b5565]">{Number(row.orders_mean).toFixed(2)}</td>
                            <td className="py-2 px-2 text-right text-[#4b5565]">{Number(row.attempted_msgs).toFixed(1)}</td>
                            <td className="py-2 px-2 text-right text-[#4b5565]">
                              {row.pdr != null ? Number(row.pdr).toFixed(3) : "—"}
                            </td>
                            <td className="py-2 px-4 text-right text-[#4b5565]">{Number(row.aoi_ms).toFixed(0)} ms</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="lg:col-span-6 surface-card overflow-hidden">
                <div className="px-5 py-4 border-b border-[rgba(17,24,39,0.08)] flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-[15px] font-medium text-[#111827]">
                      Paired statistical tests (Holm-Bonferroni)
                    </h2>
                    <p className="text-[13px] text-[#6b7487] mt-0.5">
                      Mean difference, Cohen&apos;s d effect size, and adjusted p-value
                    </p>
                  </div>
                  <div className="flex items-center gap-1 bg-[#eceff4] p-1 rounded-[8px] border border-[rgba(17,24,39,0.08)] text-[12px]">
                    <button
                      onClick={() => setStatsScope("500k")}
                      className={`h-7 px-2.5 rounded-[6px] transition-colors duration-150 ${
                        statsScope === "500k"
                          ? "bg-white text-[#111827] border border-[rgba(17,24,39,0.12)] font-medium"
                          : "text-[#6b7487]"
                      }`}
                    >
                      12-Sc 500K
                    </button>
                    <button
                      onClick={() => setStatsScope("bottleneck")}
                      className={`h-7 px-2.5 rounded-[6px] transition-colors duration-150 ${
                        statsScope === "bottleneck"
                          ? "bg-white text-[#111827] border border-[rgba(17,24,39,0.12)] font-medium"
                          : "text-[#6b7487]"
                      }`}
                    >
                      Bottleneck N=6
                    </button>
                  </div>
                </div>
                <div className="overflow-x-auto max-h-[340px]">
                  <table className="w-full text-[12px] text-left">
                    <thead className="bg-[#f5f7fa] border-b border-[rgba(17,24,39,0.08)] text-[#4b5565] sticky top-0">
                      <tr>
                        <th className="py-2.5 px-4 font-medium">Scenario</th>
                        <th className="py-2.5 px-3 font-medium">Comparison</th>
                        <th className="py-2.5 px-2 font-medium text-right">Diff</th>
                        <th className="py-2.5 px-2 font-medium text-right">d</th>
                        <th className="py-2.5 px-2 font-medium text-right">Holm p</th>
                        <th className="py-2.5 px-4 font-medium text-right">Sig</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[rgba(17,24,39,0.06)] font-mono-data">
                      {statTests.map((t, idx) => (
                        <tr key={idx} className="hover:bg-[#f5f7fa]">
                          <td className="py-2 px-4 text-[#4b5565]">{t.scenario}</td>
                          <td className="py-2 px-3 font-sans text-[#111827]">{t.comparison}</td>
                          <td
                            className={`py-2 px-2 text-right ${
                              Number(t.mean_diff) > 0 ? "text-[#16a34a]" : "text-[#6b7487]"
                            }`}
                          >
                            {Number(t.mean_diff) > 0 ? "+" : ""}
                            {Number(t.mean_diff).toFixed(2)}
                          </td>
                          <td className="py-2 px-2 text-right text-[#4b5565]">{Number(t.cohen_d).toFixed(2)}</td>
                          <td className="py-2 px-2 text-right text-[#4b5565]">
                            {Number(t.holm_p_value) < 0.001
                              ? "< 0.001"
                              : Number(t.holm_p_value).toFixed(4)}
                          </td>
                          <td className="py-2 px-4 text-right font-sans">
                            <span className={t.significant_holm_05 ? "text-[#16a34a] font-medium" : "text-[#6b7487]"}>
                              {t.significant_holm_05 ? "p < 0.05" : "ns"}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            {/* Cross-Paradigm CPU ML / DL / QMIX Benchmark Table */}
            {payload?.ml_dl_baselines && (
              <div className="surface-card overflow-hidden">
                <div className="px-5 py-4 border-b border-[rgba(17,24,39,0.08)]">
                  <h2 className="text-[15px] font-medium text-[#111827]">
                    Cross-paradigm baselines: classical ML, supervised DL, and discrete RL (3 seeds)
                  </h2>
                  <p className="text-[13px] text-[#6b7487] mt-0.5">
                    Trained on disjoint TRAIN/VAL pools and evaluated closed-loop against identical held-out test seeds
                  </p>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-[13px] text-left">
                    <thead className="bg-[#f5f7fa] border-b border-[rgba(17,24,39,0.08)] text-[#4b5565] text-[12px]">
                      <tr>
                        <th className="py-2.5 px-4 font-medium">Paradigm</th>
                        <th className="py-2.5 px-4 font-medium">Model</th>
                        <th className="py-2.5 px-3 font-medium text-right">Return ± CI95</th>
                        <th className="py-2.5 px-3 font-medium text-right">Orders / ep</th>
                        <th className="py-2.5 px-3 font-medium text-right">Collisions</th>
                        <th className="py-2.5 px-3 font-medium text-right">Val action MSE</th>
                        <th className="py-2.5 px-4 font-medium text-right">Train time</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[rgba(17,24,39,0.06)] font-mono-data">
                      {[
                        ...(payload.ml_dl_baselines.ml ?? []),
                        ...(payload.ml_dl_baselines.supervised_dl ?? []),
                        ...(payload.ml_dl_baselines.discrete_rl ?? []),
                      ].map((row: any) => (
                        <tr key={row.model} className="hover:bg-[#f5f7fa]">
                          <td className="py-2.5 px-4 font-sans text-[#6b7487]">{row.category}</td>
                          <td className="py-2.5 px-4 font-sans font-medium text-[#111827]">{row.model}</td>
                          <td className="py-2.5 px-3 text-right font-medium text-[#111827]">
                            {Number(row.return_mean).toFixed(2)} ± {Number(row.return_ci95).toFixed(2)}
                          </td>
                          <td className="py-2.5 px-3 text-right text-[#4b5565]">{Number(row.orders_mean).toFixed(2)}</td>
                          <td className="py-2.5 px-3 text-right text-[#4b5565]">{Number(row.collisions_mean).toFixed(1)}</td>
                          <td className="py-2.5 px-3 text-right text-[#4b5565]">
                            {Number(row.val_action_mse) > 0 ? Number(row.val_action_mse).toFixed(4) : "—"}
                          </td>
                          <td className="py-2.5 px-4 text-right text-[#6b7487]">{Number(row.train_time_sec).toFixed(1)}s</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {/* Publication Figures Gallery */}
            <div className="space-y-4">
              <div>
                <h2 className="text-[18px] font-medium text-[#111827]">
                  Publication figures (300 DPI PNG & vector PDF)
                </h2>
                <p className="text-[13px] text-[#6b7487] mt-0.5">
                  Synchronized with <span className="font-mono-data">paper/figures</span> and verified experiment CSVs
                </p>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {FIGURE_ITEMS.filter((fig) => !fig.requiresMlDl || payload?.has_ml_dl_results).map((fig) => (
                  <div
                    key={fig.id}
                    className="surface-card overflow-hidden flex flex-col"
                  >
                    <div className="px-4 py-3 border-b border-[rgba(17,24,39,0.08)] flex items-center justify-between gap-2">
                      <span className="text-[13px] font-medium text-[#111827]">{fig.title}</span>
                      <div className="flex items-center gap-3 text-[12px] font-mono-data shrink-0">
                        <a
                          href={`/api/experiments/figures/${fig.id}.png`}
                          target="_blank"
                          rel="noreferrer"
                          className="text-[#1d4ed8] hover:underline flex items-center gap-1"
                        >
                          <Download className="w-3.5 h-3.5" strokeWidth={1.5} />
                          PNG
                        </a>
                        <a
                          href={`/api/experiments/figures/${fig.id}.pdf`}
                          target="_blank"
                          rel="noreferrer"
                          className="text-[#4b5565] hover:text-[#111827] hover:underline"
                        >
                          PDF
                        </a>
                      </div>
                    </div>
                    <div className="p-4 bg-white flex-1 flex items-center justify-center">
                      <img
                        src={`/api/experiments/figures/${fig.id}.png`}
                        alt={fig.title}
                        className="w-full h-auto rounded-[8px] border border-[rgba(17,24,39,0.06)]"
                      />
                    </div>
                    <div className="px-4 py-2.5 border-t border-[rgba(17,24,39,0.06)] text-[12px] text-[#6b7487]">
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
