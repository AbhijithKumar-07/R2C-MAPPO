import {
  SimulationStartRequest,
  SimulationState,
  TrainingStartConfig,
  TrainingStatus,
  ExperimentSummary,
  ExperimentComparison,
  AlgorithmMeta,
  MetricPoint,
} from "@/types";

function getApiBase() {
  if (typeof window !== "undefined") {
    // In browser, use relative path `/api` so Next.js proxies cleanly to backend without CORS or network failure
    return "/api";
  }
  return process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000/api";
}

export async function fetchAlgorithms(): Promise<AlgorithmMeta[]> {
  try {
    const res = await fetch(`${getApiBase()}/algorithms`);
    if (!res.ok) throw new Error("Failed to fetch algorithms");
    return await res.json();
  } catch (e) {
    console.warn("Using fallback algorithms:", e);
    return [
      {
        id: "comm_mappo",
        name: "Comm-MAPPO (Adaptive Gating)",
        category: "CTDE with Communication",
        description: "Adaptive learned gating with selective Top-k attention and communication cost regularizer.",
        is_proposed: true,
        supports_communication: true,
        default_params: { lr: 0.0003, gamma: 0.99, tau: 0.5, top_k: 1 },
      },
      {
        id: "mappo",
        name: "Standard MAPPO",
        category: "CTDE Baseline",
        description: "Multi-Agent PPO with centralized value function.",
        is_proposed: false,
        supports_communication: false,
        default_params: { lr: 0.0003, gamma: 0.99 },
      },
    ];
  }
}

export async function startSimulation(params: SimulationStartRequest): Promise<SimulationState> {
  try {
    const res = await fetch(`${getApiBase()}/simulation/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    if (!res.ok) throw new Error("Failed to start simulation");
    return await res.json();
  } catch (err) {
    console.warn("Simulation start fallback:", err);
    return {
      is_running: true,
      is_paused: false,
      current_step: 0,
      max_steps: 200,
      algorithm: params.algorithm,
      policy_mode: params.policy_mode || "heuristic",
      num_agents: params.num_agents || 4,
      total_collisions: 0,
      total_messages: 0,
      total_bytes: 0,
      all_targets_covered: false,
    };
  }
}

export async function fetchCheckpoints(): Promise<Array<{
  id: number | null;
  experiment_id: number | null;
  step: number | null;
  best_reward: number | null;
  file_path: string;
  label: string;
}>> {
  try {
    const res = await fetch(`${getApiBase()}/simulation/checkpoints`);
    if (!res.ok) return [];
    return await res.json();
  } catch {
    return [];
  }
}

export async function loadSimulationCheckpoint(params: {
  checkpoint_id?: number | null;
  checkpoint_path?: string | null;
  algorithm?: string;
}): Promise<any> {
  const res = await fetch(`${getApiBase()}/simulation/load-checkpoint`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.detail || "Failed to load checkpoint");
  }
  return res.json();
}

export async function fetchResearchResults(): Promise<{
  has_research_results: boolean;
  has_ablation_results: boolean;
  research: any;
  ablation: any;
}> {
  try {
    const res = await fetch(`${getApiBase()}/experiments/research-results`);
    if (!res.ok) return { has_research_results: false, has_ablation_results: false, research: null, ablation: null };
    return await res.json();
  } catch {
    return { has_research_results: false, has_ablation_results: false, research: null, ablation: null };
  }
}

export async function controlSimulation(params: {
  command: "start" | "pause" | "resume" | "stop" | "step";
  speed_multiplier?: number;
}): Promise<any> {
  try {
    const res = await fetch(`${getApiBase()}/simulation/control`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    if (!res.ok) throw new Error("Failed to send simulation control command");
    return await res.json();
  } catch (err) {
    console.warn("Control simulation offline fallback:", err);
    return { status: "acknowledged", command: params.command };
  }
}

export async function fetchSimulationState(): Promise<SimulationState> {
  try {
    const res = await fetch(`${getApiBase()}/simulation/state`);
    if (!res.ok) throw new Error("Failed to fetch simulation state");
    return await res.json();
  } catch {
    return {
      is_running: true,
      is_paused: false,
      current_step: 0,
      max_steps: 200,
      algorithm: "comm_mappo",
      num_agents: 3,
      total_collisions: 0,
      total_messages: 0,
      total_bytes: 0,
      all_targets_covered: false,
    };
  }
}

export async function startTraining(config: TrainingStartConfig): Promise<{
  message: string;
  experiment_id: number;
  algorithm: string;
  status: string;
}> {
  const res = await fetch(`${getApiBase()}/training/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to start training");
  }
  return res.json();
}

export async function stopTraining(): Promise<{ message: string; experiment_id?: number }> {
  const res = await fetch(`${getApiBase()}/training/stop`, {
    method: "POST",
  });
  if (!res.ok) throw new Error("Failed to stop training");
  return res.json();
}

export async function fetchTrainingStatus(): Promise<TrainingStatus> {
  try {
    const res = await fetch(`${getApiBase()}/training/status`);
    if (!res.ok) throw new Error("Failed to fetch training status");
    return await res.json();
  } catch {
    return {
      is_training: false,
      current_experiment_id: null,
      experiment_name: "Comm-MAPPO Baseline",
      algorithm: "comm_mappo",
      current_episode: 0,
      max_episodes: 100,
      current_step: 0,
      mean_reward: 0,
      latest_metrics: null,
    };
  }
}

export async function fetchExperiments(status?: string): Promise<ExperimentSummary[]> {
  try {
    const url = status ? `${getApiBase()}/experiments?status=${status}` : `${getApiBase()}/experiments`;
    const res = await fetch(url);
    if (!res.ok) throw new Error("Failed to fetch experiments");
    return await res.json();
  } catch {
    return [];
  }
}

export async function fetchExperimentDetails(experimentId: number): Promise<any> {
  const res = await fetch(`${getApiBase()}/experiments/${experimentId}`);
  if (!res.ok) throw new Error("Failed to fetch experiment details");
  return res.json();
}

export async function compareExperiments(experimentIds: number[]): Promise<ExperimentComparison> {
  const res = await fetch(`${getApiBase()}/experiments/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ experiment_ids: experimentIds }),
  });
  if (!res.ok) throw new Error("Failed to compare experiments");
  return res.json();
}

export async function fetchExperimentMetrics(experimentId: number): Promise<MetricPoint[]> {
  const res = await fetch(`${getApiBase()}/metrics/${experimentId}`);
  if (!res.ok) throw new Error("Failed to fetch experiment metrics");
  return res.json();
}
