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
import { Play, Square, Terminal } from "lucide-react";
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
  { valKey: "r2c_v3_2_val", evKey: "r2c_v3_2_ev", label: "R2C-MAPPO v3.2 Sparse", color: "#374151", primary: false },
  { valKey: "ippo_val", evKey: "ippo_ev", label: "IPPO", color: "#16a34a", primary: false },
  { valKey: "tarmac_mappo_val", evKey: "tarmac_mappo_ev", label: "TarMAC-Style", color: "#d97706", primary: false },
  { valKey: "mappo_val", evKey: "mappo_ev", label: "MAPPO (No Comm)", color: "#6b7487", primary: false },
  { valKey: "dense_mappo_val", evKey: "dense_mappo_ev", label: "Dense MAPPO", color: "#dc2626", primary: false },
];

export default function TrainingPage() {
  const [research, setResearch] = useState<ResearchResultsPayload | null>(null);
  const [curveMetric, setCurveMetric] = useState<"val" | "ev">("val");
  const [budgetFilter, setBudgetFilter] = useState<string>("ALL");

  const [experimentName, setExperimentName] = useState("warehouse_smoke_run");
  const [algorithm, setAlgorithm] = useState("r2c_mappo");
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
    <div className="flex-1 overflow-y-auto bg-[#f5f7fa] text-[#111827] select-text">
      <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
        {/* Header */}
        <div className="pb-5 border-b border-[rgba(17,24,39,0.08)]">
          <div className="text-[12px] font-mono-data text-[#6b7487]">
            Training progression · Multi-budget ablation ladder
          </div>
          <h1 className="text-[28px] leading-[1.15] font-medium text-[#111827] mt-1.5">
            500K learning curves & architectural scaling
          </h1>
          <p className="text-[14px] text-[#4b5565] mt-1">
            Multi-seed training trajectories, 50K to 500K budget ladder, and live smoke trainer
          </p>
        </div>

        {/* Section 1: 500K Learning Curves */}
        <div className="surface-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-[15px] font-medium text-[#111827]">
                500K multi-seed training curves (seeds 42, 101, 202)
              </h2>
              <p className="text-[13px] text-[#6b7487] mt-0.5">
                Averaged directly across training runs in <span className="font-mono-data">runs_500k</span> and <span className="font-mono-data">budget_500k</span>
              </p>
            </div>
            <div className="flex items-center gap-1 bg-[#eceff4] p-1 rounded-[8px] border border-[rgba(17,24,39,0.08)] text-[12px]">
              <button
                onClick={() => setCurveMetric("val")}
                className={`h-7 px-2.5 rounded-[6px] transition-colors duration-150 ${
                  curveMetric === "val"
                    ? "bg-white text-[#111827] border border-[rgba(17,24,39,0.12)] font-medium"
                    : "text-[#6b7487]"
                }`}
              >
                Validation return
              </button>
              <button
                onClick={() => setCurveMetric("ev")}
                className={`h-7 px-2.5 rounded-[6px] transition-colors duration-150 ${
                  curveMetric === "ev"
                    ? "bg-white text-[#111827] border border-[rgba(17,24,39,0.12)] font-medium"
                    : "text-[#6b7487]"
                }`}
              >
                Critic explained variance
              </button>
            </div>
          </div>

          <div className="h-[360px]">
            {learningCurves.length === 0 ? (
              <div className="h-full flex items-center justify-center text-[13px] text-[#6b7487]">
                Loading 500K training histories
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={learningCurves} margin={{ top: 8, right: 20, bottom: 28, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(17,24,39,0.08)" />
                  <XAxis
                    dataKey="steps_k"
                    tick={{ fontSize: 11, fill: "#6b7487" }}
                    tickFormatter={(v) => `${v}K`}
                    label={{
                      value: "Environment steps (K)",
                      position: "insideBottom",
                      offset: -14,
                      fontSize: 11,
                      fill: "#6b7487",
                    }}
                  />
                  <YAxis tick={{ fontSize: 11, fill: "#6b7487" }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#ffffff",
                      borderColor: "rgba(17,24,39,0.12)",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                    labelFormatter={(v) => `${v}K steps`}
                  />
                  <Legend
                    verticalAlign="top"
                    align="right"
                    wrapperStyle={{ fontSize: "12px", paddingBottom: "14px" }}
                  />
                  {CURVE_SERIES.map((s) => (
                    <Line
                      key={curveMetric === "val" ? s.valKey : s.evKey}
                      type="monotone"
                      dataKey={curveMetric === "val" ? s.valKey : s.evKey}
                      name={s.label}
                      stroke={s.color}
                      strokeWidth={s.primary ? 2.6 : 1.5}
                      dot={false}
                      connectNulls
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        {/* Section 2: Multi-Budget Progression & Ablations Table */}
        <div className="surface-card overflow-hidden">
          <div className="px-5 py-4 border-b border-[rgba(17,24,39,0.08)] flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-[15px] font-medium text-[#111827]">
                Architecture evolution & budget ladder (50K to 500K)
              </h2>
              <p className="text-[13px] text-[#6b7487] mt-0.5">
                Includes E11a–E11f 50K ablations alongside E7b, E10f (v3.1), and E10g (v3.2)
              </p>
            </div>
            <div className="flex items-center gap-1 bg-[#eceff4] p-1 rounded-[8px] border border-[rgba(17,24,39,0.08)] text-[12px]">
              {["ALL", "50K", "100K", "250K", "500K"].map((b) => (
                <button
                  key={b}
                  onClick={() => setBudgetFilter(b)}
                  className={`h-7 px-2.5 rounded-[6px] transition-colors duration-150 ${
                    budgetFilter === b
                      ? "bg-white text-[#111827] border border-[rgba(17,24,39,0.12)] font-medium"
                      : "text-[#6b7487]"
                  }`}
                >
                  {b}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto max-h-[380px]">
            <table className="w-full text-[13px] text-left">
              <thead className="bg-[#f5f7fa] border-b border-[rgba(17,24,39,0.08)] text-[#4b5565] text-[12px] sticky top-0">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Budget</th>
                  <th className="py-2.5 px-3 font-medium">Variant</th>
                  <th className="py-2.5 px-3 font-medium">Eval</th>
                  <th className="py-2.5 px-3 font-medium text-right">Val best</th>
                  <th className="py-2.5 px-3 font-medium text-right">Return</th>
                  <th className="py-2.5 px-3 font-medium text-right">Orders</th>
                  <th className="py-2.5 px-3 font-medium text-right">Msgs / ep</th>
                  <th className="py-2.5 px-3 font-medium text-right">PDR</th>
                  <th className="py-2.5 px-4 font-medium text-right">Critic EV (tail 5)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[rgba(17,24,39,0.06)] font-mono-data">
                {ablations.map((row, idx) => {
                  const isChampion = String(row.variant).includes("E10f");
                  return (
                    <tr
                      key={`${row.budget}-${row.variant}-${row.checkpoint}-${row.deterministic}-${idx}`}
                      className={isChampion ? "bg-[#eceff4]/70" : "hover:bg-[#f5f7fa]"}
                    >
                      <td className="py-2.5 px-4 text-[#4b5565]">{row.budget}</td>
                      <td className="py-2.5 px-3 font-sans font-medium text-[#111827]">{row.variant}</td>
                      <td className="py-2.5 px-3 font-sans text-[#6b7487]">
                        {row.checkpoint} · {row.deterministic ? "det" : "stoch"}
                      </td>
                      <td className="py-2.5 px-3 text-right text-[#4b5565]">
                        {row.val_best_mean != null ? Number(row.val_best_mean).toFixed(2) : "—"}
                      </td>
                      <td className="py-2.5 px-3 text-right font-medium text-[#111827]">
                        {row.return_mean != null ? Number(row.return_mean).toFixed(2) : "—"}
                      </td>
                      <td className="py-2.5 px-3 text-right text-[#4b5565]">
                        {row.orders_mean != null ? Number(row.orders_mean).toFixed(2) : "—"}
                      </td>
                      <td className="py-2.5 px-3 text-right text-[#4b5565]">
                        {row.msgs_mean != null ? Number(row.msgs_mean).toFixed(1) : "—"}
                      </td>
                      <td className="py-2.5 px-3 text-right text-[#4b5565]">
                        {row.pdr_mean != null && row.pdr_mean !== "" ? Number(row.pdr_mean).toFixed(3) : "—"}
                      </td>
                      <td className="py-2.5 px-4 text-right text-[#4b5565]">
                        {row.critic_ev_tail5 != null ? Number(row.critic_ev_tail5).toFixed(3) : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Section 3: Interactive Sandbox Trainer */}
        <div className="surface-card overflow-hidden">
          <div className="px-5 py-4 border-b border-[rgba(17,24,39,0.08)] flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-[15px] font-medium text-[#111827]">
                Interactive sandbox trainer
              </h2>
              <p className="text-[13px] text-[#6b7487] mt-0.5">
                Launch a background training run to inspect live actor, critic, and communication telemetry
              </p>
            </div>
            <span className="text-[12px] font-mono-data text-[#4b5565]">
              {status?.is_training
                ? `Running episode ${status.current_episode}/${status.max_episodes}`
                : "Worker idle"}
            </span>
          </div>

          <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-4 space-y-3 text-[13px]">
              <div>
                <label className="block text-[12px] text-[#4b5565] mb-1">Run title</label>
                <input
                  type="text"
                  value={experimentName}
                  onChange={(e) => setExperimentName(e.target.value)}
                  className="w-full h-9 px-3 bg-white border border-[rgba(17,24,39,0.12)] rounded-[8px] text-[13px]"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-[12px] text-[#4b5565] mb-1">Algorithm</label>
                  <select
                    value={algorithm}
                    onChange={(e) => setAlgorithm(e.target.value)}
                    className="w-full h-9 px-2.5 bg-white border border-[rgba(17,24,39,0.12)] rounded-[8px] text-[13px]"
                  >
                    <option value="r2c_mappo">R2C-MAPPO</option>
                    <option value="mappo">MAPPO</option>
                    <option value="ippo">IPPO</option>
                    <option value="random">Random policy</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[12px] text-[#4b5565] mb-1">Agents</label>
                  <input
                    type="number"
                    min={2}
                    max={8}
                    value={numAgents}
                    onChange={(e) => setNumAgents(parseInt(e.target.value, 10) || 4)}
                    className="w-full h-9 px-2.5 bg-white border border-[rgba(17,24,39,0.12)] rounded-[8px] font-mono-data text-[13px]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="block text-[12px] text-[#4b5565] mb-1">Episodes</label>
                  <input
                    type="number"
                    min={10}
                    max={2000}
                    value={maxEpisodes}
                    onChange={(e) => setMaxEpisodes(parseInt(e.target.value, 10) || 50)}
                    className="w-full h-9 px-2 bg-white border border-[rgba(17,24,39,0.12)] rounded-[8px] font-mono-data text-[13px]"
                  />
                </div>
                <div>
                  <label className="block text-[12px] text-[#4b5565] mb-1">Top-k</label>
                  <input
                    type="number"
                    min={1}
                    max={4}
                    value={topK}
                    onChange={(e) => setTopK(parseInt(e.target.value, 10) || 1)}
                    className="w-full h-9 px-2 bg-white border border-[rgba(17,24,39,0.12)] rounded-[8px] font-mono-data text-[13px]"
                  />
                </div>
                <div>
                  <label className="block text-[12px] text-[#4b5565] mb-1">Seed</label>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(parseInt(e.target.value, 10) || 42)}
                    className="w-full h-9 px-2 bg-white border border-[rgba(17,24,39,0.12)] rounded-[8px] font-mono-data text-[13px]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-[12px] text-[#4b5565] mb-1">Learning rate</label>
                  <input
                    type="number"
                    step={0.0001}
                    value={learningRate}
                    onChange={(e) => setLearningRate(parseFloat(e.target.value) || 0.0003)}
                    className="w-full h-9 px-2.5 bg-white border border-[rgba(17,24,39,0.12)] rounded-[8px] font-mono-data text-[13px]"
                  />
                </div>
                <div>
                  <label className="block text-[12px] text-[#4b5565] mb-1">Msg penalty</label>
                  <input
                    type="number"
                    step={0.005}
                    value={commCostMsg}
                    onChange={(e) => setCommCostMsg(parseFloat(e.target.value) || 0)}
                    className="w-full h-9 px-2.5 bg-white border border-[rgba(17,24,39,0.12)] rounded-[8px] font-mono-data text-[13px]"
                  />
                </div>
              </div>

              {errorMsg && (
                <div className="p-2.5 bg-white border border-[#dc2626]/30 rounded-[8px] text-[12px] text-[#dc2626]">
                  {errorMsg}
                </div>
              )}

              <div className="flex gap-2 pt-1">
                <button
                  onClick={handleStart}
                  disabled={status?.is_training}
                  className="ctrl-btn-primary flex-1 justify-center h-9 disabled:opacity-40"
                >
                  <Play className="w-4 h-4" strokeWidth={1.5} />
                  <span>Start live run</span>
                </button>
                <button
                  onClick={handleStop}
                  disabled={!status?.is_training}
                  className="ctrl-btn h-9 disabled:opacity-40 text-[#dc2626]"
                >
                  <Square className="w-4 h-4" strokeWidth={1.5} />
                  <span>Stop</span>
                </button>
              </div>
            </div>

            <div className="lg:col-span-8 flex flex-col gap-3">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono-data">
                <div className="p-3 bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)] rounded-[8px]">
                  <div className="text-[12px] font-sans text-[#6b7487]">Episode</div>
                  <div className="text-[16px] font-medium text-[#111827] mt-1">
                    {status?.current_episode ?? 0}/{status?.max_episodes ?? 0} ({progressPct}%)
                  </div>
                </div>
                <div className="p-3 bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)] rounded-[8px]">
                  <div className="text-[12px] font-sans text-[#6b7487]">Mean reward</div>
                  <div className="text-[16px] font-medium text-[#111827] mt-1">
                    {status ? status.mean_reward.toFixed(2) : "—"}
                  </div>
                </div>
                <div className="p-3 bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)] rounded-[8px]">
                  <div className="text-[12px] font-sans text-[#6b7487]">Comm rate</div>
                  <div className="text-[16px] font-medium text-[#1d4ed8] mt-1">
                    {status?.latest_metrics ? `${(status.latest_metrics.comm_frequency * 100).toFixed(1)}%` : "—"}
                  </div>
                </div>
                <div className="p-3 bg-[#f5f7fa] border border-[rgba(17,24,39,0.08)] rounded-[8px]">
                  <div className="text-[12px] font-sans text-[#6b7487]">Reduction</div>
                  <div className="text-[16px] font-medium text-[#16a34a] mt-1">
                    {status?.latest_metrics ? `${status.latest_metrics.comm_reduction_pct.toFixed(1)}%` : "—"}
                  </div>
                </div>
              </div>

              <div className="flex-1 min-h-[210px] border border-[rgba(17,24,39,0.08)] rounded-[8px] p-3">
                {metricsHistory.length === 0 ? (
                  <div className="h-full flex flex-col items-center justify-center text-[13px] text-[#6b7487] gap-1.5">
                    <Terminal className="w-5 h-5 text-[#6b7487]" strokeWidth={1.5} />
                    <span>No active job running. Click Start live run to stream episode metrics.</span>
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart data={metricsHistory}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(17,24,39,0.08)" />
                      <XAxis dataKey="episode" tick={{ fontSize: 11, fill: "#6b7487" }} />
                      <YAxis tick={{ fontSize: 11, fill: "#6b7487" }} />
                      <Tooltip />
                      <Line
                        type="monotone"
                        dataKey="mean_reward"
                        name="Mean reward"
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
