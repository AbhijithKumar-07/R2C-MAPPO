"""
Asynchronous Background Training Manager.
Orchestrates MARL training loops in non-blocking background workers,
emits telemetry to `/ws/training`, manages model checkpoints, and persists records.
"""

from typing import Dict, Any, Optional
import asyncio
import time
import json
from pathlib import Path
import numpy as np

from backend.app.schemas.training import TrainingStartRequest, TrainingStatusResponse, MetricPoint
from backend.app.db.database import SessionLocal
from backend.app.db.models import Experiment, TrainingMetric, ModelCheckpoint, EvaluationResult
from backend.app.envs.cooperative_world import WorldConfig, RewardConfig
from backend.app.envs.wrappers import CooperativeWorldParallelEnv
from backend.app.rl.common.buffer import MultiAgentRolloutBuffer
from backend.app.rl.algorithms.comm_mappo import CommunicationAwareMAPPO
from backend.app.rl.algorithms.mappo import MAPPO
from backend.app.rl.algorithms.ippo import IPPO
from backend.app.rl.algorithms.random_policy import RandomCommPolicy
from backend.app.ws.connection_manager import ws_manager


CHECKPOINT_DIR = Path(__file__).resolve().parent.parent.parent / "checkpoints"


class TrainingManager:
    """
    Manages long-running MARL background training jobs without blocking HTTP request threads.
    """

    def __init__(self):
        self.is_training: bool = False
        self.current_experiment_id: Optional[int] = None
        self.experiment_name: Optional[str] = None
        self.algorithm: Optional[str] = None
        self.current_episode: int = 0
        self.max_episodes: int = 0
        self.current_step: int = 0
        self.mean_reward: float = 0.0
        self.latest_metrics: Optional[MetricPoint] = None
        self.worker_task: Optional[asyncio.Task] = None
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    def start_training(self, req: TrainingStartRequest) -> Dict[str, Any]:
        """Creates experiment record in database and launches background worker."""
        if self.is_training:
            return {"error": "A training session is already active", "experiment_id": self.current_experiment_id}

        db = SessionLocal()
        try:
            exp = Experiment(
                name=req.experiment_name,
                algorithm_name=req.algorithm,
                environment_name=req.environment,
                status="training",
                num_agents=req.num_agents,
                random_seed=req.random_seed,
                max_episodes=req.max_episodes,
                config_json=json.dumps(req.model_dump())
            )
            db.add(exp)
            db.commit()
            db.refresh(exp)

            self.is_training = True
            self.current_experiment_id = exp.id
            self.experiment_name = exp.name
            self.algorithm = req.algorithm
            self.current_episode = 0
            self.max_episodes = req.max_episodes
            self.current_step = 0
            self.mean_reward = 0.0

            # Launch background training worker
            self.worker_task = asyncio.create_task(self._training_worker(exp.id, req))

            return {
                "message": "Training started successfully in background",
                "experiment_id": exp.id,
                "algorithm": req.algorithm,
                "status": "training"
            }
        finally:
            db.close()

    def stop_training(self) -> Dict[str, Any]:
        """Terminates active background training worker."""
        if not self.is_training:
            return {"message": "No training session currently running"}

        self.is_training = False
        if self.worker_task and not self.worker_task.done():
            self.worker_task.cancel()
            self.worker_task = None

        if self.current_experiment_id:
            db = SessionLocal()
            try:
                exp = db.query(Experiment).filter(Experiment.id == self.current_experiment_id).first()
                if exp:
                    exp.status = "stopped"
                    db.commit()
            finally:
                db.close()

        return {"message": "Training stopped", "experiment_id": self.current_experiment_id}

    def get_status(self) -> TrainingStatusResponse:
        """Returns structured training status."""
        return TrainingStatusResponse(
            is_training=self.is_training,
            current_experiment_id=self.current_experiment_id,
            experiment_name=self.experiment_name,
            algorithm=self.algorithm,
            current_episode=self.current_episode,
            max_episodes=self.max_episodes,
            current_step=self.current_step,
            mean_reward=round(self.mean_reward, 3),
            latest_metrics=self.latest_metrics
        )

    async def _training_worker(self, experiment_id: int, req: TrainingStartRequest) -> None:
        """Asynchronous training loop running in background."""
        start_time = time.time()
        db = SessionLocal()

        try:
            # Configure environment
            world_config = WorldConfig(
                num_agents=req.num_agents,
                num_targets=req.num_targets,
                num_obstacles=2,
                num_dynamic_obstacles=2,
                max_steps=req.rollout_steps
            )
            reward_config = RewardConfig(
                comm_msg_cost=req.comm_cost_msg,
                comm_byte_cost=req.comm_cost_byte
            )
            env = CooperativeWorldParallelEnv(world_config, reward_config)

            obs_dim = env.observation_space("agent_0").shape[0]
            state_dim = env.raw_world.global_state_dim
            action_dim = env.action_space("agent_0").n
            num_agents = req.num_agents

            # Instantiate algorithm
            if req.algorithm in ("r2c_mappo", "comm_mappo"):
                model = CommunicationAwareMAPPO(
                    num_agents=num_agents,
                    obs_dim=obs_dim,
                    state_dim=state_dim,
                    action_dim=action_dim,
                    top_k=req.top_k,
                    broadcast_mode=req.broadcast_mode,
                    enable_gate=req.enable_gate,
                    lambda_msg=req.comm_cost_msg,
                    lambda_byte=req.comm_cost_byte,
                    lr_actor=req.learning_rate
                )
            elif req.algorithm == "mappo":
                model = MAPPO(num_agents, obs_dim, state_dim, action_dim, lr_actor=req.learning_rate)
            elif req.algorithm == "ippo":
                model = IPPO(num_agents, obs_dim, action_dim, lr=req.learning_rate)
            else:
                model = RandomCommPolicy(env.action_space("agent_0"), num_agents=num_agents)

            buffer = MultiAgentRolloutBuffer(
                buffer_size=req.rollout_steps,
                num_agents=num_agents,
                obs_dim=obs_dim,
                state_dim=state_dim
            )

            episode_rewards = []
            baseline_deliveries = (num_agents - 1) * req.rollout_steps

            for episode in range(1, req.max_episodes + 1):
                if not self.is_training:
                    break

                self.current_episode = episode
                buffer.reset()
                obs, infos = env.reset(seed=req.random_seed + episode)
                ep_team_reward = 0.0

                for step in range(req.rollout_steps):
                    global_state = env.state()
                    delta_obs = {a: infos[a]["delta_obs"] for a in env.possible_agents}

                    if req.algorithm in ("r2c_mappo", "comm_mappo") and hasattr(model, "select_actions"):
                        action_out = model.select_actions(obs, delta_obs=delta_obs, state=global_state)
                        actions = action_out["actions"]
                        comm_decisions = action_out["comm_decisions"]
                        log_probs = action_out["log_probs"]
                        values = action_out["values"]
                    elif hasattr(model, "select_actions"):
                        action_out = model.select_actions(obs, state=global_state) if req.algorithm == "mappo" else model.select_actions(obs)
                        actions = action_out.get("actions", action_out)
                        comm_decisions = action_out.get("comm_decisions", None)
                        log_probs = action_out.get("log_probs", {a: 0.0 for a in env.possible_agents})
                        values = action_out.get("values", {a: 0.0 for a in env.possible_agents})
                    else:
                        actions = {a: 0 for a in env.possible_agents}
                        comm_decisions = None
                        log_probs = {a: 0.0 for a in env.possible_agents}
                        values = {a: 0.0 for a in env.possible_agents}

                    next_obs, rewards, terms, truncs, next_infos = env.step(actions, comm_decisions)
                    self.current_step += 1
                    ep_team_reward += float(sum(rewards.values()) / max(num_agents, 1))

                    # Insert transition into buffer
                    obs_arr = np.array([obs[a] for a in env.possible_agents])
                    act_arr = np.array([actions[a] for a in env.possible_agents])
                    lp_arr = np.array([log_probs[a] for a in env.possible_agents])
                    r_arr = np.array([rewards[a] for a in env.possible_agents])
                    d_arr = np.array([float(terms[a] or truncs[a]) for a in env.possible_agents])
                    v_arr = np.array([values[a] for a in env.possible_agents])

                    buffer.insert(obs_arr, global_state, act_arr, lp_arr, r_arr, d_arr, v_arr)
                    obs = next_obs
                    infos = next_infos

                    if any(terms.values()) or any(truncs.values()):
                        break

                episode_rewards.append(ep_team_reward)
                self.mean_reward = float(np.mean(episode_rewards[-20:]))

                # Compute GAE and run training update (bootstrap terminal value when truncated)
                losses = {"actor_loss": 0.0, "critic_loss": 0.0, "gate_loss": 0.0, "entropy": 0.0}
                if hasattr(model, "train_step") and buffer.step > 0:
                    if hasattr(model, "select_actions") and req.algorithm in ("r2c_mappo", "comm_mappo", "mappo", "ippo"):
                        boot_state = env.state()
                        boot_out = (
                            model.select_actions(obs, state=boot_state)
                            if req.algorithm in ("r2c_mappo", "comm_mappo", "mappo")
                            else model.select_actions(obs)
                        )
                        next_val = np.array([boot_out["values"][a] for a in env.possible_agents], dtype=np.float32)
                    else:
                        next_val = np.zeros(num_agents, dtype=np.float32)
                    next_done = np.zeros(num_agents, dtype=np.float32)
                    buffer.compute_gae(next_val, next_done)
                    losses = model.train_step(buffer)

                # Compute communication metrics
                w = env.raw_world
                comm_freq = float(w.total_messages / max(w.current_step * num_agents, 1))
                reduction_pct = 0.0
                if baseline_deliveries > 0:
                    reduction_pct = float(max(0.0, 100.0 * (1.0 - (w.total_messages / baseline_deliveries))))

                # Record Metric Point
                metric_point = MetricPoint(
                    step=self.current_step,
                    episode=episode,
                    actor_loss=round(float(losses.get("actor_loss", 0.0)), 4),
                    critic_loss=round(float(losses.get("critic_loss", 0.0)), 4),
                    gate_loss=round(float(losses.get("gate_loss", 0.0)), 4),
                    entropy=round(float(losses.get("entropy", 0.0)), 4),
                    mean_reward=round(self.mean_reward, 3),
                    comm_frequency=round(comm_freq, 3),
                    comm_reduction_pct=round(reduction_pct, 2)
                )
                self.latest_metrics = metric_point

                # Broadcast to /ws/training
                await ws_manager.broadcast_json("training", metric_point.model_dump())

                # Persist metric to DB every 5 episodes or final episode
                if episode % 5 == 0 or episode == req.max_episodes:
                    db_metric = TrainingMetric(
                        experiment_id=experiment_id,
                        step=self.current_step,
                        episode=episode,
                        actor_loss=metric_point.actor_loss,
                        critic_loss=metric_point.critic_loss,
                        gate_loss=metric_point.gate_loss,
                        entropy=metric_point.entropy,
                        mean_reward=metric_point.mean_reward,
                        comm_frequency=metric_point.comm_frequency,
                        comm_reduction_pct=metric_point.comm_reduction_pct
                    )
                    db.add(db_metric)
                    db.commit()

                # Periodic checkpointing
                if episode % 25 == 0 or episode == req.max_episodes:
                    ckpt_file = CHECKPOINT_DIR / f"exp_{experiment_id}_ep_{episode}.pt"
                    if hasattr(model, "save_checkpoint"):
                        model.save_checkpoint(ckpt_file)
                        ckpt_record = ModelCheckpoint(
                            experiment_id=experiment_id,
                            step=self.current_step,
                            file_path=str(ckpt_file),
                            best_reward=self.mean_reward,
                            file_size_bytes=ckpt_file.stat().st_size if ckpt_file.exists() else 0
                        )
                        db.add(ckpt_record)
                        db.commit()

                # Yield control to allow event loop to handle WebSockets & requests
                await asyncio.sleep(0.01)

            # Record actual empirical final evaluation metrics (no fabricated constants)
            covered_cnt = sum(1 for t in w.targets if t.is_covered)
            actual_success_pct = float(covered_cnt / max(len(w.targets), 1) * 100.0)
            eval_record = EvaluationResult(
                experiment_id=experiment_id,
                seed=req.random_seed,
                success_rate=round(actual_success_pct, 2),
                mean_return=self.mean_reward,
                total_messages=w.total_messages,
                total_bytes=w.total_bytes,
                collision_rate=float(w.total_collisions / max(self.current_step, 1) * 1000),
                completion_time=float(w.current_step / max(self.current_episode, 1))
            )
            db.add(eval_record)

            # Update experiment status
            exp = db.query(Experiment).filter(Experiment.id == experiment_id).first()
            if exp:
                exp.status = "completed"
                exp.duration_seconds = round(time.time() - start_time, 2)
                db.commit()

        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[TrainingManager] Error in worker: {e}")
            exp = db.query(Experiment).filter(Experiment.id == experiment_id).first()
            if exp:
                exp.status = "failed"
                db.commit()
        finally:
            self.is_training = False
            db.close()


# Global singleton training manager
training_manager = TrainingManager()
