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
  lidar?: number[];
  lidar_range_norm?: number;
  planned_path?: Position[];
  battery?: number;
  cargo_loaded?: boolean;
  assigned_target?: number;
  radius: number;
  speed: number;
  collisions: {
    agents: string[];
    obstacles: Array<number | string>;
  };
  reward: number;
  r2c?: {
    gate_prob?: number;
    k?: number;
    risk?: number;
    mean_aoi_ms?: number;
    mean_uncertainty?: number;
    mean_link_rel?: number;
  };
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
  station_id?: string;
  station_type?: string;
  label?: string;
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
  name?: string;
  heading?: number;
}

export interface AisleData {
  id: string;
  p1: Position;
  p2: Position;
  orientation: string;
}

export interface RackData {
  id: string;
  cx_norm: number;
  cy_norm: number;
  w_norm: number;
  h_norm: number;
  orientation: string;
}

export interface StationData {
  id: string;
  station_type: string;
  label: string;
  position: Position;
  radius: number;
}

export interface ChannelStats {
  attempted_messages: number;
  attempted_bytes: number;
  delivered_messages: number;
  delivered_bytes: number;
  dropped_channel_messages: number;
  dropped_queue_messages: number;
  dropped_range_messages: number;
  expired_messages: number;
  out_of_order_messages: number;
  packet_delivery_ratio: number | null;
  pdr_defined?: boolean;
  in_queue_messages?: number;
  bandwidth_deferred_events?: number;
  mean_latency_ms: number;
  mean_aoi_ms: number;
}

export interface CommLinkData {
  sender: string;
  receiver: string;
  from: Position;
  to: Position;
  bytes: number;
  status?: string;
  latency_ms?: number;
  link_reliability?: number;
  age_steps?: number;
}

export interface FloorBoundsData {
  min_x: number;
  max_x: number;
  min_y: number;
  max_y: number;
}

export interface SimulationFrame {
  step: number;
  max_steps: number;
  world_bounds: number;
  all_targets_covered: boolean;
  layout_seed?: number;
  layout_preset?: string;
  policy_mode?: string;
  algorithm?: string;
  checkpoint_path?: string | null;
  checkpoint_status?: string;
  action_source?: string;
  inference_error?: string | null;
  fallback_active?: boolean;
  loaded_model_metadata?: Record<string, any> | null;
  floor_bounds?: FloorBoundsData;
  racks?: RackData[];
  aisles?: AisleData[];
  stations?: StationData[];
  channel_stats?: ChannelStats;
  stats: {
    total_collisions: number;
    total_near_misses?: number;
    total_messages: number;
    total_bytes: number;
    completed_orders?: number;
    pending_orders?: number;
  };
  agents: AgentData[];
  targets: TargetData[];
  obstacles: ObstacleData[];
  comm_links: CommLinkData[];
}

export interface SimulationStartRequest {
  algorithm: string;
  policy_mode?: string;
  checkpoint_id?: number | null;
  checkpoint_path?: string | null;
  layout_preset?: string;
  channel_mode?: string;
  packet_drop_prob?: number;
  delay_ms?: number;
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
  policy_mode?: string;
  checkpoint_id?: number | null;
  checkpoint_path?: string | null;
  checkpoint_status?: string;
  action_source?: string;
  inference_error?: string | null;
  fallback_active?: boolean;
  loaded_model_metadata?: Record<string, any> | null;
  layout_seed?: number;
  layout_preset?: string;
  channel_mode?: string;
  num_agents: number;
  total_collisions: number;
  total_messages: number;
  total_bytes: number;
  completed_orders?: number;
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
  is_legacy?: boolean;
  supports_communication: boolean;
  benchmark_500k?: {
    mean_return_12sc?: number;
    default_ge_return?: number;
    msgs_per_ep?: number;
    pdr?: number | null;
    bottleneck_n8_return?: number;
    bn_n6_bw256_return?: number;
  };
  default_params: Record<string, any>;
}
