export interface Position {
  x: number;
  y: number;
}

export interface AgentData {
  id: string;
  position: Position;
  raw_pos: [number, number];
  velocity: [number, number];
  heading?: number;
  battery?: number;
  cargo_loaded?: boolean;
  assigned_target?: number;
  radius: number;
  speed: number;
  collisions: {
    agents: string[];
    obstacles: number[];
  };
  reward: number;
  communication: {
    sent: boolean;
    bytes: number;
    recipients: string[];
    gating_prob?: number;
    payload_bytes?: number;
    recipient?: string;
  };
  mission?: {
    order_id: number;
    pickup_idx: number;
    delivery_idx: number;
    phase: string;
    cargo_loaded: boolean;
    task_name: string;
  };
  decision?: {
    goal_vec: [number, number];
    repulse_vec: [number, number];
    net_force: [number, number];
    target_name: string;
    comm_gating_prob: number;
    comm_recipient: string | null;
    comm_top1_alpha: number;
  };
}

export interface TargetData {
  id: number;
  position: Position;
  radius: number;
  is_covered: boolean;
  required_agents: number;
  occupying_agents: string[];
}

export interface ObstacleData {
  id: number | string;
  position: Position;
  radius: number;
  is_dynamic: boolean;
  velocity?: [number, number];
  type?: string;
}

export interface CommLinkData {
  sender: string;
  receiver: string;
  from: Position;
  to: Position;
  bytes: number;
}

export interface SimulationFrame {
  step: number;
  max_steps: number;
  world_bounds: number;
  all_targets_covered: boolean;
  stats: {
    total_collisions: number;
    total_messages: number;
    total_bytes: number;
    completed_orders?: number;
  };
  agents: AgentData[];
  targets: TargetData[];
  obstacles: ObstacleData[];
  comm_links: CommLinkData[];
}

export interface SimulationStartRequest {
  algorithm: string;
  num_agents?: number;
  num_targets?: number;
  num_obstacles?: number;
  num_dynamic_obstacles?: number;
  fps?: number;
  random_seed?: number;
}

export interface SimulationState {
  is_running: boolean;
  is_paused: boolean;
  current_step: number;
  max_steps: number;
  algorithm: string;
  num_agents: number;
  total_collisions: number;
  total_messages: number;
  total_bytes: number;
  all_targets_covered: boolean;
}

export interface MetricPoint {
  step: number;
  episode: number;
  actor_loss: number;
  critic_loss: number;
  gate_loss: number;
  entropy: number;
  mean_reward: number;
  comm_frequency: number;
  comm_reduction_pct: number;
}

export interface TrainingStatus {
  is_training: boolean;
  current_experiment_id: number | null;
  experiment_name: string | null;
  algorithm: string | null;
  current_episode: number;
  max_episodes: number;
  current_step: number;
  mean_reward: number;
  latest_metrics: MetricPoint | null;
}

export interface TrainingStartConfig {
  experiment_name: string;
  algorithm: string;
  environment: string;
  num_agents: number;
  num_targets: number;
  max_episodes: number;
  rollout_steps: number;
  learning_rate: number;
  comm_cost_msg: number;
  comm_cost_byte: number;
  top_k: number;
  random_seed: number;
  broadcast_mode: boolean;
  enable_gate: boolean;
}

export interface ExperimentSummary {
  id: number;
  name: string;
  description: string | null;
  algorithm_name: string;
  environment_name: string;
  status: string;
  num_agents: number;
  random_seed: number;
  max_episodes: number;
  created_at: string;
  finished_at: string | null;
  duration_seconds: number;
}

export interface ExperimentCompareItem {
  experiment_id: number;
  name: string;
  algorithm: string;
  status: string;
  success_rate: number;
  mean_return: number;
  total_messages: number;
  total_bytes: number;
  collision_rate: number;
  completion_time: number;
  comm_reduction_pct: number;
}

export interface ExperimentComparison {
  experiments: ExperimentCompareItem[];
  metric_curves: Record<string, Array<Record<string, any>>>;
}

export interface AlgorithmMeta {
  id: string;
  name: string;
  category: string;
  description: string;
  is_proposed: boolean;
  supports_communication: boolean;
  default_params: Record<string, any>;
}
