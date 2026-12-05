"use client";

import { useState, useEffect, useMemo } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import {
  Play,
  Square,
  Activity,
  Terminal,
  GitBranch,
  Layers,
} from "lucide-react";
import {
  startTraining,
  stopTraining,
  fetchTrainingStatus,
  fetchResearchResults,
  ResearchResultsPayload,
} from "@/services/api";
import { TrainingStatus, MetricPoint } from "@/types";

const CURVE_SERIES = [
  { valKey: "r2c_v3_1_val", evKey: "r2c_v3_1_ev", label: "R2C-MAPPO v3.1 (Ours)", color: "#1d4ed8", primary: true },
  { valKey: "r2c_v3_2_val", evKey: "r2c_v3_2_ev", label: "R2C-MAPPO v3.2 Sparse", color: "#0284c7", primary: false },
  { valKey: "ippo_val", evKey: "ippo_ev", label: "IPPO", color: "#059669", primary: false },
  { valKey: "tarmac_mappo_val", evKey: "tarmac_mappo_ev", label: "TarMAC-Style", color: "#d97706", primary: false },
  { valKey: "mappo_val", evKey: "mappo_ev", label: "MAPPO (No Comm)", color: "#475569", primary: false },
  { valKey: "dense_mappo_val", evKey: "dense_mappo_ev", label: "Dense MAPPO", color: "#dc2626", primary: false },
];

export default function TrainingPage() {
  const [research, setResearch] = useState<ResearchResultsPayload | null>(null);
  const [curveMetric, setCurveMetric] = useState<"val" | "ev">("val");
  const [budgetFilter, setBudgetFilter] = useState<string>("ALL");

  // Live Interactive Smoke-Trainer State
  const [experimentName, setExperimentName] = useState("warehouse_smoke_run");
  const [algorithm, setAlgorithm] = useState("comm_mappo");
  const [numAgents, setNumAgents] = useState(4);
  const [maxEpisodes, setMaxEpisodes] = useState(80);
  const [learningRate, setLearningRate] = useState(0.0003);
  const [commCostMsg, setCommCostMsg] = useState(0.01);
  const [topK, setTopK] = useState(1);
  const [seed, setSeed] = useState(42);
  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [metricsHistory, setMetricsHistory] = useState<MetricPoint[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchResearchResults()
      .then((res) => {
        if (active) setResearch(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        const res = await fetchTrainingStatus();
        setStatus(res);
        if (res.latest_metrics && res.is_training) {
          setMetricsHistory((prev) => {
            const last = prev[prev.length - 1];
            if (last && last.episode === res.latest_metrics!.episode) return prev;
            return [...prev, res.latest_metrics!].slice(-100);
          });
        }
      } catch {}
    }, 1500);
    return () => clearInterval(interval);
  }, []);

  async function handleStart() {
    setErrorMsg(null);
    setMetricsHistory([]);
    try {
      await startTraining({
        experiment_name: experimentName,
        algorithm,
        environment: "cooperative_world_2d",
        num_agents: numAgents,
        num_targets: numAgents,
        max_episodes: maxEpisodes,
        rollout_steps: 50,
        learning_rate: learningRate,
        comm_cost_msg: commCostMsg,
        comm_cost_byte: 0.0005,
        top_k: topK,
        random_seed: seed,
        broadcast_mode: false,
        enable_gate: true,
      });
    } catch (err: any) {
      setErrorMsg(err?.message || "Failed to start training");
    }
  }

  async function handleStop() {
    try {
      await stopTraining();
    } catch {}
  }

  const learningCurves = research?.progression?.learning_curves ?? [];
  const ablations = useMemo(() => {
    const rows = research?.progression?.ablations_and_budgets ?? [];
    if (budgetFilter === "ALL") return rows;
    return rows.filter((r) => r.budget === budgetFilter);
  }, [research, budgetFilter]);

  const progressPct =
    status && status.max_episodes > 0
      ? Math.min(100, Math.round((status.current_episode / status.max_episodes) * 100))
      : 0;

  return (
    <div className="flex-1 overflow-y-auto bg-slate-50 text-slate-900 select-text">
      <div className="max-w-7xl mx-auto px-6 py-6 space-y-6">
        {/* Header */}
        <div className="border-b border-slate-200 pb-4">
          <div className="text-xs font-semibold uppercase tracking-wider text-blue-700">
            Empirical Training Dynamics & Multi-Budget Ablations
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 mt-1">
            500K Learning Curves & v3 -&gt; v4 Progression
          </h1>
          <p className="text-sm text-slate-600 mt-0.5">
            Real multi-seed training histories (500K env steps), controlled budget ladder (50K -&gt; 500K), and interactive smoke trainer.
          </p>
        </div>

        {/* Section 1: 500K Learning Curves from train_history.json */}
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-blue-700" />
                500K Multi-Seed Training Curves (Seeds 42, 101, 202)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Averaged directly across training runs in <code>runs_500k/</code> and <code>v3_ablations/budget_500k/</code>.
              </p>
            </div>
            <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-md border border-slate-200 text-xs">
              <button
                onClick={() => setCurveMetric("val")}
                className={`px-2.5 py-1 rounded font-medium ${
                  curveMetric === "val"
                    ? "bg-white text-blue-700 border border-slate-300 font-semibold"
                    : "text-slate-600"
                }`}
              >
                Validation Return
              </button>
              <button
                onClick={() => setCurveMetric("ev")}
                className={`px-2.5 py-1 rounded font-medium ${
                  curveMetric === "ev"
                    ? "bg-white text-blue-700 border border-slate-300 font-semibold"
                    : "text-slate-600"
                }`}
              >
                Critic Explained Variance
              </button>
            </div>
          </div>

          <div className="h-[320px]">
            {learningCurves.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                Loading persisted 500K train_history.json trajectories...
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={learningCurves} margin={{ top: 10, right: 20, bottom: 16, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="steps_k"
                    tick={{ fontSize: 11, fill: "#475569" }}
                    tickFormatter={(v) => `${v}K`}
                    label={{ value: "Environment Steps (K)", position: "bottom", offset: 2, fontSize: 11, fill: "#475569" }}
                  />
                  <YAxis tick={{ fontSize: 11, fill: "#475569" }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#ffffff",
                      borderColor: "#cbd5e1",
                      borderRadius: "6px",
                      fontSize: "12px",
                    }}
                    labelFormatter={(v) => `${v}K Steps`}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  {CURVE_SERIES.map((s) => (
                    <Line
                      key={curveMetric === "val" ? s.valKey : s.evKey}
                      type="monotone"
                      dataKey={curveMetric === "val" ? s.valKey : s.evKey}
                      name={s.label}
                      stroke={s.color}
                      strokeWidth={s.primary ? 2.6 : 1.6}
                      dot={false}
                      connectNulls
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        {/* Section 2: Multi-Budget Progression & v4 Loophole Ablations Table */}
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 bg-slate-50 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                <GitBranch className="w-4 h-4 text-blue-700" />
                Architecture Evolution & Multi-Budget Ladder (50K -&gt; 100K -&gt; 250K -&gt; 500K)
              </h2>
              <p className="text-xs text-slate-500">
                Includes E11a-E11f (v4 end-to-end gradient & dual rate 50K ablations) alongside E7b, E10f (v3.1), and E10g (v3.2).
              </p>
            </div>
            <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-md border border-slate-200 text-xs">
              {["ALL", "50K", "100K", "250K", "500K"].map((b) => (
                <button
                  key={b}
                  onClick={() => setBudgetFilter(b)}
                  className={`px-2.5 py-1 rounded font-medium ${
                    budgetFilter === b
                      ? "bg-white text-blue-700 border border-slate-300 font-semibold"
                      : "text-slate-600"
                  }`}
                >
                  {b}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto max-h-[380px]">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 sticky top-0">
                <tr>
                  <th className="py-2 px-4 font-semibold">Budget</th>
                  <th className="py-2 px-3 font-semibold">Variant</th>
                  <th className="py-2 px-3 font-semibold">Eval</th>
                  <th className="py-2 px-3 font-semibold text-right">Val Best</th>
                  <th className="py-2 px-3 font-semibold text-right">Return</th>
                  <th className="py-2 px-3 font-semibold text-right">Orders</th>
                  <th className="py-2 px-3 font-semibold text-right">Msgs / Ep</th>
                  <th className="py-2 px-3 font-semibold text-right">PDR</th>
                  <th className="py-2 px-4 font-semibold text-right">Critic EV (Tail 5)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono-data">
                {ablations.map((row, idx) => {
                  const isChampion = String(row.variant).includes("E10f");
                  return (
                    <tr
                      key={`${row.budget}-${row.variant}-${row.checkpoint}-${row.deterministic}-${idx}`}
                      className={isChampion ? "bg-blue-50/40" : "hover:bg-slate-50"}
                    >
                      <td className="py-2 px-4 font-semibold text-slate-700">{row.budget}</td>
                      <td className="py-2 px-3 font-sans font-medium text-slate-900">{row.variant}</td>
                      <td className="py-2 px-3 font-sans text-slate-600">
                        {row.checkpoint} · {row.deterministic ? "det" : "stoch"}
                      </td>
                      <td className="py-2 px-3 text-right">
                        {row.val_best_mean != null ? Number(row.val_best_mean).toFixed(2) : "—"}
                      </td>
                      <td className="py-2 px-3 text-right font-bold text-slate-900">
                        {row.return_mean != null ? Number(row.return_mean).toFixed(2) : "—"}
                      </td>
                      <td className="py-2 px-3 text-right">
                        {row.orders_mean != null ? Number(row.orders_mean).toFixed(2) : "—"}
                      </td>
                      <td className="py-2 px-3 text-right">
                        {row.msgs_mean != null ? Number(row.msgs_mean).toFixed(1) : "—"}
                      </td>
                      <td className="py-2 px-3 text-right">
                        {row.pdr_mean != null && row.pdr_mean !== "" ? Number(row.pdr_mean).toFixed(3) : "—"}
                      </td>
                      <td className="py-2 px-4 text-right">
                        {row.critic_ev_tail5 != null ? Number(row.critic_ev_tail5).toFixed(3) : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Section 3: Interactive Quick Smoke Trainer */}
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 bg-slate-50 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                <Layers className="w-4 h-4 text-slate-700" />
                Interactive Sandbox Trainer (Background Worker)
              </h2>
              <p className="text-xs text-slate-500">
                Launch a short live training worker (<code>/api/training/start</code>) to observe live actor/critic telemetry. Full 500K warehouse suites run offline via <code>scripts/run_v3_ablations.py</code> and <code>research/train_suite.py</code>.
              </p>
            </div>
            <span
              className={`px-2.5 py-1 rounded text-xs font-semibold border ${
                status?.is_training
                  ? "bg-emerald-50 border-emerald-200 text-emerald-700"
                  : "bg-slate-100 border-slate-200 text-slate-600"
              }`}
            >
              {status?.is_training ? `Running Ep ${status.current_episode}/${status.max_episodes}` : "Worker Idle"}
            </span>
          </div>

          <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-4 space-y-3 text-xs">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Run Title</label>
                <input
                  type="text"
                  value={experimentName}
                  onChange={(e) => setExperimentName(e.target.value)}
                  className="w-full px-3 py-1.5 bg-white border border-slate-300 rounded-md"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Algorithm</label>
                  <select
                    value={algorithm}
                    onChange={(e) => setAlgorithm(e.target.value)}
                    className="w-full px-2.5 py-1.5 bg-white border border-slate-300 rounded-md"
                  >
                    <option value="comm_mappo">Comm-MAPPO</option>
                    <option value="mappo">MAPPO</option>
                    <option value="ippo">IPPO</option>
                    <option value="random">Random Policy</option>
                  </select>
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Agents</label>
                  <input
                    type="number"
                    min={2}
                    max={8}
                    value={numAgents}
                    onChange={(e) => setNumAgents(parseInt(e.target.value, 10) || 4)}
                    className="w-full px-2.5 py-1.5 bg-white border border-slate-300 rounded-md font-mono-data"
                  />
                </div>
              </div>

              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Episodes</label>
                  <input
                    type="number"
                    min={10}
                    max={2000}
                    value={maxEpisodes}
                    onChange={(e) => setMaxEpisodes(parseInt(e.target.value, 10) || 50)}
                    className="w-full px-2 py-1.5 bg-white border border-slate-300 rounded-md font-mono-data"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Top-k</label>
                  <input
                    type="number"
                    min={1}
                    max={4}
                    value={topK}
                    onChange={(e) => setTopK(parseInt(e.target.value, 10) || 1)}
                    className="w-full px-2 py-1.5 bg-white border border-slate-300 rounded-md font-mono-data"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Seed</label>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(parseInt(e.target.value, 10) || 42)}
                    className="w-full px-2 py-1.5 bg-white border border-slate-300 rounded-md font-mono-data"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Learning Rate</label>
                  <input
                    type="number"
                    step={0.0001}
                    value={learningRate}
                    onChange={(e) => setLearningRate(parseFloat(e.target.value) || 0.0003)}
                    className="w-full px-2.5 py-1.5 bg-white border border-slate-300 rounded-md font-mono-data"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Msg Penalty</label>
                  <input
                    type="number"
                    step={0.005}
                    value={commCostMsg}
                    onChange={(e) => setCommCostMsg(parseFloat(e.target.value) || 0)}
                    className="w-full px-2.5 py-1.5 bg-white border border-slate-300 rounded-md font-mono-data"
                  />
                </div>
              </div>

              {errorMsg && (
                <div className="p-2.5 bg-red-50 border border-red-200 rounded text-red-700">
                  {errorMsg}
                </div>
              )}

              <div className="flex gap-2 pt-1">
                <button
                  onClick={handleStart}
                  disabled={status?.is_training}
                  className="flex-1 py-2 px-3 rounded-md bg-blue-700 hover:bg-blue-800 disabled:bg-slate-300 text-white font-semibold flex items-center justify-center gap-1.5"
                >
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>Start Live Run</span>
                </button>
                <button
                  onClick={handleStop}
                  disabled={!status?.is_training}
                  className="py-2 px-3 rounded-md bg-red-50 hover:bg-red-100 disabled:opacity-40 text-red-700 border border-red-200 font-semibold flex items-center justify-center gap-1.5"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                  <span>Stop</span>
                </button>
              </div>
            </div>

            <div className="lg:col-span-8 flex flex-col gap-3">
              <div className="grid grid-cols-4 gap-3 text-xs font-mono-data">
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                  <div className="text-[10px] font-sans text-slate-500">Episode Progress</div>
                  <div className="font-bold text-slate-900 mt-0.5">
                    {status?.current_episode ?? 0} / {status?.max_episodes ?? 0} ({progressPct}%)
                  </div>
                </div>
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                  <div className="text-[10px] font-sans text-slate-500">Mean Reward</div>
                  <div className="font-bold text-slate-900 mt-0.5">
                    {status ? status.mean_reward.toFixed(2) : "—"}
                  </div>
                </div>
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                  <div className="text-[10px] font-sans text-slate-500">Comm Frequency</div>
                  <div className="font-bold text-blue-700 mt-0.5">
                    {status?.latest_metrics ? `${(status.latest_metrics.comm_frequency * 100).toFixed(1)}%` : "—"}
                  </div>
                </div>
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                  <div className="text-[10px] font-sans text-slate-500">Live Comm Reduction</div>
                  <div className="font-bold text-emerald-700 mt-0.5">
                    {status?.latest_metrics ? `${status.latest_metrics.comm_reduction_pct.toFixed(1)}%` : "—"}
                  </div>
                </div>
              </div>

              <div className="flex-1 min-h-[210px] border border-slate-200 rounded-md p-3">
                {metricsHistory.length === 0 ? (
                  <div className="h-full flex flex-col items-center justify-center text-xs text-slate-400 gap-1">
                    <Terminal className="w-5 h-5 text-slate-300" />
                    <span>No active background job running. Click &quot;Start Live Run&quot; to stream episode metrics.</span>
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart data={metricsHistory}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="episode" tick={{ fontSize: 10, fill: "#475569" }} />
                      <YAxis tick={{ fontSize: 10, fill: "#475569" }} />
                      <Tooltip />
                      <Line
                        type="monotone"
                        dataKey="mean_reward"
                        name="Mean Reward"
                        stroke="#1d4ed8"
                        strokeWidth={2}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
