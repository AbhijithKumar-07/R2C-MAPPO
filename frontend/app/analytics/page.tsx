"use client";

import { useEffect, useState } from "react";
import { fetchResearchResults } from "@/services/api";
import { useSimulationStore } from "@/store/simulationStore";
import {
  Activity,
  Radio,
  Truck,
  Terminal,
  BarChart3,
  Layers,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  ZAxis,
} from "recharts";

export default function AnalyticsPage() {
  const latestFrame = useSimulationStore((s) => s.latestFrame);
  const isConnected = useSimulationStore((s) => s.isConnected);
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchResearchResults().then((res) => {
      setData(res);
      setLoading(false);
    });
  }, []);

  const comparisons: any[] = data?.research?.comparisons ?? [];
  const ablations: any[] = data?.ablation ?? [];
  const statTests: any[] = data?.research?.statistical_tests ?? [];
  const idealRows = comparisons.filter((r) => r.scenario === "ideal");
  const lossRows = comparisons.filter((r) =>
    ["ideal", "loss_5pct", "loss_10pct", "loss_20pct", "loss_30pct"].includes(r.scenario)
  );

  // Build loss curve series per scenario
  const lossScenarios = ["ideal", "loss_5pct", "loss_10pct", "loss_20pct", "loss_30pct"];
  const lossLabels: Record<string, string> = {
    ideal: "0%",
    loss_5pct: "5%",
    loss_10pct: "10%",
    loss_20pct: "20%",
    loss_30pct: "30%",
  };
  const lossChartData = lossScenarios.map((sc) => {
    const entry: Record<string, any> = { drop: lossLabels[sc] };
    lossRows
      .filter((r) => r.scenario === sc)
      .forEach((r) => {
        entry[r.model] = r.return_mean;
      });
    return entry;
  });

  const paretoData = idealRows.map((r) => ({
    model: r.model,
    attempted_msgs: r.attempted_msgs,
    return_mean: r.return_mean,
    orders_mean: r.orders_mean,
  }));

  const completedOrders = latestFrame?.stats?.completed_orders ?? 0;
  const currentStep = latestFrame?.step ?? 0;
  const totalMsgs = latestFrame?.stats?.total_messages ?? 0;
  const collisions = latestFrame?.stats?.total_collisions ?? 0;
  const pdr =
    latestFrame?.channel_stats?.packet_delivery_ratio != null
      ? `${(latestFrame.channel_stats.packet_delivery_ratio * 100).toFixed(1)}%`
      : "N/A";

  return (
    <div className="flex-1 overflow-y-auto bg-slate-50 text-slate-800 p-6 space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-200/80">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2.5">
            <Activity className="w-5 h-5 text-blue-600" />
            R2C-MAPPO Research Analytics &amp; Benchmarks
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Persisted multi-seed evaluation, communication-efficiency Pareto frontier, channel stress curves, and ablations.
          </p>
        </div>
        <span className="text-xs px-3 py-1 rounded-full bg-white border border-slate-200 text-slate-600">
          {data?.has_research_results
            ? `Seeds: ${data.research.meta?.seeds?.length ?? 0} · Steps/seed: ${data.research.meta?.train_steps_per_seed ?? 0}`
            : "Awaiting persisted run"}
        </span>
      </div>

      {/* Live Telemetry Summary */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white p-4 rounded-2xl border border-slate-200/80 shadow-xs space-y-1">
          <span className="text-xs font-medium text-slate-500 flex items-center gap-1.5">
            <Truck className="w-3.5 h-3.5 text-emerald-600" /> Live Completed Orders
          </span>
          <div className="text-2xl font-bold text-slate-900">{completedOrders}</div>
          <span className="text-[11px] text-slate-400">
            {isConnected ? "Streaming live session" : "Socket offline"}
          </span>
        </div>

        <div className="bg-white p-4 rounded-2xl border border-slate-200/80 shadow-xs space-y-1">
          <span className="text-xs font-medium text-slate-500 flex items-center gap-1.5">
            <Radio className="w-3.5 h-3.5 text-blue-600" /> Live Attempted Msgs / PDR
          </span>
          <div className="text-2xl font-bold text-blue-700">
            {totalMsgs} <span className="text-sm font-medium text-slate-500">({pdr})</span>
          </div>
          <span className="text-[11px] text-slate-400">Sender-attempted radio transmissions</span>
        </div>

        <div className="bg-white p-4 rounded-2xl border border-slate-200/80 shadow-xs space-y-1">
          <span className="text-xs font-medium text-slate-500">Live Simulation Step</span>
          <div className="text-2xl font-bold text-slate-900 font-mono">{currentStep}</div>
          <span className="text-[11px] text-slate-400">Policy: {latestFrame?.policy_mode ?? "heuristic"}</span>
        </div>

        <div className="bg-white p-4 rounded-2xl border border-slate-200/80 shadow-xs space-y-1">
          <span className="text-xs font-medium text-slate-500">Live Collisions</span>
          <div className="text-2xl font-bold text-emerald-700">{collisions}</div>
          <span className="text-[11px] text-slate-400">Robot, rack, obstacle &amp; forklift collisions</span>
        </div>
      </div>

      {loading ? (
        <div className="bg-white rounded-2xl p-10 text-center text-sm text-slate-500 border border-slate-200">
          Loading persisted research artifacts...
        </div>
      ) : !data?.has_research_results ? (
        <div className="bg-white rounded-2xl p-8 border border-slate-200 space-y-3">
          <div className="flex items-center gap-2 text-slate-900 font-semibold">
            <Terminal className="w-4 h-4 text-blue-600" />
            <span>No Persisted Multi-Seed Research Results Found Yet</span>
          </div>
          <p className="text-xs text-slate-600">
            This dashboard strictly displays real backend experiment outputs (zero hardcoded placeholder benchmarks). Run the research suite CLI to populate real multi-seed comparisons, robustness curves, and ablations:
          </p>
          <pre className="bg-slate-900 text-slate-100 p-3 rounded-xl text-xs overflow-x-auto">
            python scripts/run_research_suite.py --seeds 42 101 202 --steps 20000 --sync-db
          </pre>
        </div>
      ) : (
        <>
          {/* Held-Out Comparison Table */}
          <div className="bg-white rounded-2xl border border-slate-200/80 shadow-xs overflow-hidden">
            <div className="p-4 border-b border-slate-200/80 bg-slate-50/50">
              <h2 className="text-sm font-semibold text-slate-900">
                Held-Out Evaluation Comparison (Ideal Channel · Test Seeds)
              </h2>
              <p className="text-xs text-slate-500">
                Mean ± 95% CI across independent training seeds evaluated on unseen procedural layouts.
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50/80 text-slate-500 uppercase tracking-wider text-[10px] border-b border-slate-200/80">
                  <tr>
                    <th className="py-3 px-4">Algorithm</th>
                    <th className="py-3 px-4">Seeds</th>
                    <th className="py-3 px-4">Return (Mean ± 95% CI)</th>
                    <th className="py-3 px-4">Completed Orders</th>
                    <th className="py-3 px-4">Collisions</th>
                    <th className="py-3 px-4">Attempted Msgs</th>
                    <th className="py-3 px-4">PDR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {idealRows.map((row) => (
                    <tr
                      key={row.model}
                      className={row.algorithm === "r2c_mappo" ? "bg-blue-50/40 font-medium" : "hover:bg-slate-50/60"}
                    >
                      <td className="py-3 px-4 font-semibold text-slate-900">{row.model}</td>
                      <td className="py-3 px-4">{row.seeds}</td>
                      <td className="py-3 px-4 font-mono">
                        {row.return_mean.toFixed(2)} ± {row.return_ci95.toFixed(2)}
                      </td>
                      <td className="py-3 px-4 font-mono">{row.orders_mean.toFixed(2)}</td>
                      <td className="py-3 px-4 font-mono">{row.collisions_mean.toFixed(2)}</td>
                      <td className="py-3 px-4 font-mono">{row.attempted_msgs.toFixed(1)}</td>
                      <td className="py-3 px-4 font-mono">
                        {row.pdr != null ? `${(row.pdr * 100).toFixed(1)}%` : "N/A"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Charts Grid: Packet Loss Robustness & Pareto */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white p-5 rounded-2xl border border-slate-200/80 shadow-xs space-y-3">
              <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                <BarChart3 className="w-4 h-4 text-blue-600" />
                Packet-Loss Robustness (0% to 30% Drop)
              </h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={lossChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="drop" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    {idealRows.slice(0, 6).map((r, idx) => (
                      <Line
                        key={r.model}
                        type="monotone"
                        dataKey={r.model}
                        stroke={["#2563eb", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4"][idx % 6]}
                        strokeWidth={r.algorithm === "r2c_mappo" ? 3 : 1.8}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-white p-5 rounded-2xl border border-slate-200/80 shadow-xs space-y-3">
              <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                <Layers className="w-4 h-4 text-emerald-600" />
                Communication-Performance Pareto (Return vs Messages)
              </h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" dataKey="attempted_msgs" name="Attempted Msgs" tick={{ fontSize: 11 }} />
                    <YAxis type="number" dataKey="return_mean" name="Mean Return" tick={{ fontSize: 11 }} />
                    <ZAxis range={[80, 220]} />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                    <Scatter name="Models" data={paretoData} fill="#2563eb" />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Ablation Ladder */}
          {ablations.length > 0 && (
            <div className="bg-white p-5 rounded-2xl border border-slate-200/80 shadow-xs space-y-3">
              <h3 className="text-sm font-semibold text-slate-900">
                Component Ablation Study (Under Gilbert-Elliott Loss + Delay)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={ablations}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="variant" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="return_mean" name="Mean Return" fill="#2563eb" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Paired Statistical Tests */}
          {statTests.length > 0 && (
            <div className="bg-white rounded-2xl border border-slate-200/80 shadow-xs overflow-hidden">
              <div className="p-4 border-b border-slate-200/80 bg-slate-50/50">
                <h2 className="text-sm font-semibold text-slate-900">Paired Statistical Tests (R2C-MAPPO vs Baselines)</h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-500 text-[10px] uppercase border-b">
                    <tr>
                      <th className="py-2.5 px-4">Scenario</th>
                      <th className="py-2.5 px-4">Comparison</th>
                      <th className="py-2.5 px-4">Mean Diff</th>
                      <th className="py-2.5 px-4">t-stat</th>
                      <th className="py-2.5 px-4">p-value</th>
                      <th className="py-2.5 px-4">Cohen&apos;s d</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {statTests.map((st, idx) => (
                      <tr key={idx}>
                        <td className="py-2 px-4">{st.scenario}</td>
                        <td className="py-2 px-4 font-medium">{st.comparison}</td>
                        <td className="py-2 px-4 font-mono">{st.mean_diff}</td>
                        <td className="py-2 px-4 font-mono">{st.t_stat}</td>
                        <td className="py-2 px-4 font-mono">{st.p_value}</td>
                        <td className="py-2 px-4 font-mono">{st.cohen_d}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
