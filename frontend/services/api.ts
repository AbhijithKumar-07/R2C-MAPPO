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
  if (process.env.NEXT_PUBLIC_API_URL) {
    return process.env.NEXT_PUBLIC_API_URL;
  }
  if (typeof window !== "undefined") {
    return "/api";
  }
  return "http://127.0.0.1:8000/api";
}

let _algorithmsCache: AlgorithmMeta[] | null = null;
let _algorithmsPromise: Promise<AlgorithmMeta[]> | null = null;

export async function fetchAlgorithms(): Promise<AlgorithmMeta[]> {
  if (_algorithmsCache) return _algorithmsCache;
  if (!_algorithmsPromise) {
    _algorithmsPromise = fetch(`${getApiBase()}/algorithms`)
      .then(async (res) => {
        if (!res.ok) throw new Error("Failed to fetch algorithm specifications");
        const data = await res.json();
        _algorithmsCache = data;
        return data;
      })
      .finally(() => {
        _algorithmsPromise = null;
      });
  }
  return _algorithmsPromise;
}

export async function startSimulation(params: SimulationStartRequest): Promise<SimulationState> {
  const res = await fetch(`${getApiBase()}/simulation/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.detail || "Failed to start simulation session");
  }
  return await res.json();
}

export async function fetchCheckpoints(): Promise<
  Array<{
    id: number | null;
    experiment_id: number | null;
    step: number | null;
    best_reward: number | null;
    file_path: string;
    label: string;
  }>
> {
  const res = await fetch(`${getApiBase()}/simulation/checkpoints`);
  if (!res.ok) return [];
  return await res.json();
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

export interface ResearchResultsPayload {
  has_research_results: boolean;
  has_ablation_results: boolean;
  has_500k_results: boolean;
  has_bottleneck_results: boolean;
  has_ml_dl_results?: boolean;
  ml_dl_baselines?: {
    ml: Array<Record<string, any>>;
    supervised_dl: Array<Record<string, any>>;
    discrete_rl: Array<Record<string, any>>;
  } | null;
  research: any;
  ablation: any;
  suite_500k: {
    meta: Record<string, any>;
    summary_12sc: Array<Record<string, any>>;
    comparisons: Array<Record<string, any>>;
    generalization: Array<Record<string, any>>;
    statistical_tests: Array<Record<string, any>>;
  };
  bottleneck_n6: {
    rows: Array<Record<string, any>>;
    statistical_tests: Array<Record<string, any>>;
  };
  suite_250k: {
    comparisons: Array<Record<string, any>>;
  };
  progression: {
    learning_curves: Array<Record<string, any>>;
    ablations_and_budgets: Array<Record<string, any>>;
  };
}

let _researchCache: ResearchResultsPayload | null = null;
let _researchPromise: Promise<ResearchResultsPayload> | null = null;

export async function fetchResearchResults(): Promise<ResearchResultsPayload> {
  if (_researchCache) return _researchCache;
  if (!_researchPromise) {
    _researchPromise = fetch(`${getApiBase()}/experiments/research-results`)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error("Failed to load persisted research results from backend");
        }
        const data = await res.json();
        _researchCache = data;
        return data;
      })
      .finally(() => {
        _researchPromise = null;
      });
  }
  return _researchPromise;
}

export async function controlSimulation(params: {
  command: "start" | "pause" | "resume" | "stop" | "step";
  speed_multiplier?: number;
}): Promise<any> {
  const res = await fetch(`${getApiBase()}/simulation/control`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error("Failed to send simulation control command");
  return await res.json();
}

export async function fetchSimulationState(): Promise<SimulationState> {
  const res = await fetch(`${getApiBase()}/simulation/state`);
  if (!res.ok) throw new Error("Failed to fetch simulation state");
  return await res.json();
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
  const res = await fetch(`${getApiBase()}/training/status`);
  if (!res.ok) throw new Error("Failed to fetch training status");
  return await res.json();
}

export async function fetchExperiments(status?: string): Promise<ExperimentSummary[]> {
  const url = status ? `${getApiBase()}/experiments?status=${status}` : `${getApiBase()}/experiments`;
  const res = await fetch(url);
  if (!res.ok) return [];
  return await res.json();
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
