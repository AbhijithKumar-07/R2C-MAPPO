"""
Stage 1 Controlled Ablation Runner (E0..E8) for R2C-MAPPO v3.
Strictly one factor at a time over seeds [42, 101, 202] at 50,688 steps/seed,
matching the exact 250k training environment/channel/reward setup while
preserving all v2 checkpoints and baselines untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.communication.link_model import ChannelConfig
from backend.app.envs.layout_generator import TEST_LAYOUT_SEEDS
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseRewardConfig
from backend.app.evaluation.suite import evaluate_policy_episodes, mean_std_ci95, optional_mean_std_ci95
from backend.app.rl.r2c.r2c_mappo import R2CMAPPOPolicy
from backend.app.rl.trainers.r2c_trainer import HeadlessMARLTrainer, TrainRunConfig


BASE_FLAGS: Dict[str, Any] = {}

VARIANTS: Dict[str, Dict[str, Any]] = {
    # Phase 1A: Cache & Representation Investigation (A)
    "E0_orig_r2c_v2": {},
    "E1_no_cache": {
        "use_message_cache": False,
    },
    "E2_kinematic_decay_cache": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
    },
    "E3_raw_reencode_cache": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
    },
    "E4_ema_target_cache": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "ema_target",
        "ema_encoder_tau": 0.05,
        "invalidate_cache_on_update": True,
    },
    # Phase 1B: Routing (C3), Risk Trigger (C2), & Temporal/Stability (C4)
    # Default C1 parent below can be refined via --c1-base overrides on CLI if needed
    "E5_routing_min_k1": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "router_min_k_when_triggered": 1,
    },
    "E6_risk_trigger_and_actor": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "trigger_risk_prior_coef": 1.5,
        "trigger_risk_prior_ref": 0.25,
        "use_risk_aware_trigger_obj": True,
        "trigger_risk_adv_bonus": 0.5,
        "expose_risk_to_actor": True,
    },
    "E6b_risk_trigger_no_prior": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "trigger_risk_prior_coef": 0.0,
        "use_risk_aware_trigger_obj": True,
        "trigger_risk_adv_bonus": 0.5,
        "expose_risk_to_actor": True,
    },
    "E7a_res_mlp_stability": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": False,
        "use_residual_mlp": True,
        "use_value_clip": True,
        "lr_schedule": "cosine",
    },
    "E7b_gru_stability": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "use_value_clip": True,
        "lr_schedule": "cosine",
    },
    "E7c_res_mlp_cosine_novclip": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": False,
        "use_residual_mlp": True,
        "use_value_clip": False,
        "lr_schedule": "cosine",
    },
    "E7d_gru_cosine_novclip": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "use_value_clip": False,
        "lr_schedule": "cosine",
    },
    "E8_combined_v3": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "router_min_k_when_triggered": 1,
        "use_smooth_risk_urgency": True,
        "trigger_risk_prior_coef": 1.0,
        "trigger_risk_prior_ref": 0.05,
        "use_risk_aware_trigger_obj": True,
        "trigger_risk_adv_bonus": 0.20,
        "expose_risk_to_actor": True,
        "use_temporal_gru": True,
        "use_value_clip": False,
        "lr_schedule": "cosine",
    },
    "E8b_resmlp_combined_v3": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "router_min_k_when_triggered": 1,
        "use_smooth_risk_urgency": True,
        "trigger_risk_prior_coef": 1.0,
        "trigger_risk_prior_ref": 0.05,
        "use_risk_aware_trigger_obj": True,
        "trigger_risk_adv_bonus": 0.20,
        "expose_risk_to_actor": True,
        "use_temporal_gru": False,
        "use_residual_mlp": True,
        "use_value_clip": False,
        "lr_schedule": "cosine",
    },
    "E8c_v3_gru_mink_fixedclip": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "router_min_k_when_triggered": 1,
        "use_smooth_risk_urgency": True,
        "expose_risk_to_actor": True,
        "trigger_risk_prior_coef": 0.0,
        "use_risk_aware_trigger_obj": False,
        "use_temporal_gru": True,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E8d_v3_gru_risktrig_calibrated": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "router_min_k_when_triggered": 1,
        "use_smooth_risk_urgency": True,
        "expose_risk_to_actor": True,
        "trigger_risk_prior_coef": 1.6,
        "trigger_risk_prior_ref": 0.45,
        "use_risk_aware_trigger_obj": False,
        "use_temporal_gru": True,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E8e_v3_proven_core": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "router_min_k_when_triggered": 1,
        "use_smooth_risk_urgency": False,
        "expose_risk_to_actor": False,
        "trigger_risk_prior_coef": 0.0,
        "use_risk_aware_trigger_obj": False,
        "use_temporal_gru": True,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E8f_v3_proven_calibrated_risk": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "router_min_k_when_triggered": 1,
        "use_smooth_risk_urgency": True,
        "expose_risk_to_actor": False,
        "trigger_risk_prior_coef": 1.6,
        "trigger_risk_prior_ref": 0.45,
        "use_risk_aware_trigger_obj": False,
        "use_temporal_gru": True,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E9a_v3_agent_state_critic": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "critic_mode": "agent_plus_state",
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E9b_v3_agent_state_risktrig": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "critic_mode": "agent_plus_state",
        "use_smooth_risk_urgency": True,
        "trigger_risk_prior_coef": 1.6,
        "trigger_risk_prior_ref": 0.40,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E9c_v3_agent_state_novclip": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "critic_mode": "agent_plus_state",
        "use_value_clip": False,
        "lr_schedule": "cosine",
    },
    "E9d_v3_agent_state_risktrig_ethresh": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "critic_mode": "agent_plus_state",
        "use_smooth_risk_urgency": True,
        "trigger_risk_prior_coef": 1.2,
        "trigger_risk_prior_ref": 0.35,
        "trigger_eval_threshold": 0.38,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E10a_v3_gru_risktrig_global": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "critic_mode": "global",
        "use_smooth_risk_urgency": True,
        "trigger_risk_prior_coef": 1.6,
        "trigger_risk_prior_ref": 0.40,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E10b_v3_decent_critic_risktrig": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "centralized_critic": False,
        "use_smooth_risk_urgency": True,
        "trigger_risk_prior_coef": 1.6,
        "trigger_risk_prior_ref": 0.40,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E10c_v3_decent_critic_clean": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "centralized_critic": False,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E10d_v3_decent_critic_mild_risktrig": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "centralized_critic": False,
        "use_smooth_risk_urgency": True,
        "trigger_risk_prior_coef": 0.9,
        "trigger_risk_prior_ref": 0.35,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "lr_schedule": "cosine",
    },
    "E10e_v3_decent_novclip": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "centralized_critic": False,
        "use_value_clip": False,
        "trigger_eval_threshold": 0.30,
        "lr_schedule": "cosine",
    },
    "E10f_v3_ctde_stdclip_t030": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "critic_mode": "global",
        "use_value_clip": True,
        "value_clip_mode": "std_scaled",
        "trigger_eval_threshold": 0.30,
        "lr_schedule": "cosine",
    },
    "E10f_v31_t024": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "critic_mode": "global",
        "use_value_clip": True,
        "value_clip_mode": "std_scaled",
        "trigger_eval_threshold": 0.24,
        "lr_schedule": "cosine",
    },
    "E7b_v3_t024": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "use_value_clip": True,
        "value_clip_mode": "fixed",
        "trigger_eval_threshold": 0.24,
        "lr_schedule": "cosine",
    },
    "E10g_v32_sparse": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "critic_mode": "global",
        "use_value_clip": True,
        "value_clip_mode": "std_scaled",
        "lr_schedule": "cosine",
        "use_smooth_risk_urgency": True,
        "trigger_risk_prior_coef": 2.2,
        "trigger_risk_prior_ref": 0.55,
        "comm_entropy_coef": 0.002,
        "trigger_eval_threshold": 0.50,
    },
    # Phase 1C (R2C-MAPPO v4): E2E raw-comm grads + zero-byte intent kinematics + sender-need Lagrangian trigger
    "E11a_v4_e2e_intent": {
        "comm_context_dim": 24,
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "use_intent_kinematics": True,
        "use_deep_context_projector": True,
        "cache_mode": "raw_reencode",
        "use_e2e_raw_comm_grad": True,
        "use_temporal_gru": True,
        "use_smooth_risk_urgency": True,
        "expose_risk_to_actor": True,
        "use_value_clip": True,
        "value_clip_mode": "std_scaled",
        "trigger_eval_threshold": 0.65,
        "lr_schedule": "cosine",
    },
    "E11b_v4_need_lagrangian": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "use_smooth_risk_urgency": True,
        "use_sender_need_trigger": True,
        "use_lagrangian_rate_constraint": True,
        "target_comm_rate": 0.10,
        "rate_penalty_init": 0.05,
        "rate_penalty_lr": 0.04,
        "rate_penalty_max": 0.45,
        "rate_risk_exempt": 0.60,
        "comm_entropy_coef": 0.004,
        "trigger_eval_threshold": 0.50,
        "use_value_clip": True,
        "value_clip_mode": "std_scaled",
        "lr_schedule": "cosine",
    },
    "E11c_v4_full": {
        "comm_context_dim": 24,
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "use_intent_kinematics": True,
        "use_deep_context_projector": True,
        "cache_mode": "raw_reencode",
        "use_e2e_raw_comm_grad": True,
        "use_temporal_gru": True,
        "use_smooth_risk_urgency": True,
        "expose_risk_to_actor": True,
        "use_sender_need_trigger": True,
        "use_lagrangian_rate_constraint": True,
        "target_comm_rate": 0.10,
        "rate_penalty_init": 0.05,
        "rate_penalty_lr": 0.04,
        "rate_penalty_max": 0.45,
        "rate_risk_exempt": 0.60,
        "comm_entropy_coef": 0.004,
        "trigger_eval_threshold": 0.50,
        "use_value_clip": True,
        "value_clip_mode": "std_scaled",
        "lr_schedule": "cosine",
    },
    "E11d_v4_hinged_16d": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "use_smooth_risk_urgency": True,
        "use_sender_need_trigger": True,
        "use_lagrangian_rate_constraint": True,
        "trigger_risk_prior_coef": 2.2,
        "trigger_risk_prior_ref": 0.55,
        "target_comm_rate": 0.10,
        "rate_penalty_init": 0.0,
        "rate_penalty_lr": 0.05,
        "rate_penalty_max": 0.45,
        "rate_risk_exempt": 0.60,
        "comm_entropy_coef": 0.008,
        "trigger_eval_threshold": 0.50,
        "use_value_clip": True,
        "value_clip_mode": "std_scaled",
        "lr_schedule": "cosine",
    },
    "E11e_v4_hinged_e2e_intent": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "use_intent_kinematics": True,
        "use_e2e_raw_comm_grad": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "use_smooth_risk_urgency": True,
        "use_sender_need_trigger": True,
        "use_lagrangian_rate_constraint": True,
        "trigger_risk_prior_coef": 2.2,
        "trigger_risk_prior_ref": 0.55,
        "target_comm_rate": 0.10,
        "rate_penalty_init": 0.0,
        "rate_penalty_lr": 0.05,
        "rate_penalty_max": 0.45,
        "rate_risk_exempt": 0.60,
        "comm_entropy_coef": 0.008,
        "trigger_eval_threshold": 0.50,
        "use_value_clip": True,
        "value_clip_mode": "std_scaled",
        "lr_schedule": "cosine",
    },
    "E11f_v4_calibrated": {
        "use_unnorm_freshness_gate": True,
        "cache_decay_alpha": 0.35,
        "cache_max_age_steps": 5,
        "use_kinematic_fusion": True,
        "use_intent_kinematics": True,
        "use_e2e_raw_comm_grad": True,
        "cache_mode": "raw_reencode",
        "use_temporal_gru": True,
        "use_smooth_risk_urgency": True,
        "use_sender_need_trigger": True,
        "use_lagrangian_rate_constraint": True,
        "trigger_risk_prior_coef": 0.0,
        "target_comm_rate": 0.20,
        "rate_penalty_init": 0.0,
        "rate_penalty_lr": 0.05,
        "rate_penalty_max": 0.45,
        "rate_risk_exempt": 0.60,
        "rate_warmup_frac": 0.25,
        "comm_entropy_coef": 0.012,
        "trigger_eval_threshold": 0.30,
        "use_value_clip": True,
        "value_clip_mode": "std_scaled",
        "lr_schedule": "cosine",
    },
}


def default_warehouse(max_steps: int = 120) -> WarehouseConfig:
    return WarehouseConfig(
        num_agents=4,
        max_agents=8,
        active_robot_counts=[2, 4, 6],
        layout_preset="medium",
        vary_layout_each_episode=True,
        max_steps=max_steps,
    )


def default_channel() -> ChannelConfig:
    return ChannelConfig(
        channel_mode="gilbert_elliott",
        ge_p_good_to_bad=0.05,
        ge_p_bad_to_good=0.30,
        ge_drop_good=0.02,
        ge_drop_bad=0.60,
        delay_ms_choices=(0.0, 50.0),
        step_duration_ms=50.0,
        bandwidth_bytes_per_step=1024,
    )


def evaluate_variant(
    var_name: str,
    seeds: List[int],
    out_dir: Path,
    eval_episodes: int = 8,
    max_steps: int = 120,
) -> List[Dict[str, Any]]:
    wh_eval = WarehouseConfig(
        num_agents=4,
        max_agents=8,
        layout_preset="medium",
        seed_pool=TEST_LAYOUT_SEEDS[:200],
        max_steps=max_steps,
    )
    rw_cfg = WarehouseRewardConfig()
    ch_cfg = default_channel()
    test_seeds = TEST_LAYOUT_SEEDS[:eval_episodes]

    rows: List[Dict[str, Any]] = []
    for ck_kind in ("best_val", "final"):
        for det in (True, False):
            rets, ords, thru, comp_t, colls, near_m, deadl, msgs, pdrs, lats, aois, stales, exps = (
                [], [], [], [], [], [], [], [], [], [], [], [], []
            )
            fps_vals, ev_vals, bval_vals, lval_vals = [], [], [], []
            for s in seeds:
                run_dir = out_dir / var_name / f"seed_{s}"
                ckpt = run_dir / "checkpoints" / f"{ck_kind}.pt"
                pol = R2CMAPPOPolicy.load_checkpoint(ckpt, load_optimizers=False)
                ev = evaluate_policy_episodes(pol, wh_eval, rw_cfg, ch_cfg, seeds=test_seeds, deterministic=det)
                rets.append(ev["mean_return"])
                ords.append(ev["mean_completed_orders"])
                thru.append(ev["throughput_stats"]["mean"])
                comp_t.append(ev["completion_time_stats"]["mean"])
                colls.append(ev["mean_collisions"])
                near_m.append(ev["near_miss_stats"]["mean"])
                deadl.append(ev["deadlock_stats"]["mean"])
                msgs.append(ev["mean_attempted_messages"])
                pdrs.append(ev["pdr_stats"]["mean"])
                lats.append(ev["latency_ms_stats"]["mean"])
                aois.append(ev["aoi_ms_stats"]["mean"])
                stales.append(ev["stale_uses_stats"]["mean"])
                exps.append(ev["expired_messages_stats"]["mean"])

                hist = json.loads((run_dir / "train_history.json").read_text())
                fps_vals.append(float(hist[-1].get("fps", 0.0)))
                ev_vals.append(float(np.mean([h.get("explained_variance", 0.0) for h in hist[-5:]])))
                val_rows = [h["val_return"] for h in hist if "val_return" in h]
                bval_vals.append(float(max(val_rows)) if val_rows else 0.0)
                lval_vals.append(float(val_rows[-1]) if val_rows else 0.0)

            r_st = mean_std_ci95(rets)
            o_st = mean_std_ci95(ords)
            p_st = optional_mean_std_ci95(pdrs)
            rows.append(
                {
                    "variant": var_name,
                    "checkpoint": ck_kind,
                    "deterministic": det,
                    "seeds": len(seeds),
                    "val_best_mean": round(float(np.mean(bval_vals)), 3),
                    "val_last_mean": round(float(np.mean(lval_vals)), 3),
                    "return_mean": r_st["mean"],
                    "return_std": r_st["std"],
                    "return_ci95": r_st["ci95"],
                    "per_seed_returns": json.dumps([round(float(x), 2) for x in rets]),
                    "orders_mean": o_st["mean"],
                    "orders_std": o_st["std"],
                    "throughput_1k": round(float(np.mean(thru)), 2),
                    "completion_steps_mean": round(float(np.mean(comp_t)), 2),
                    "collisions_mean": round(float(np.mean(colls)), 2),
                    "near_misses_mean": round(float(np.mean(near_m)), 2),
                    "deadlock_steps_mean": round(float(np.mean(deadl)), 2),
                    "msgs_mean": round(float(np.mean(msgs)), 2),
                    "pdr_mean": p_st["mean"],
                    "latency_ms": round(float(np.mean(lats)), 2),
                    "aoi_ms": round(float(np.mean(aois)), 2),
                    "stale_uses": round(float(np.mean(stales)), 2),
                    "expired_msgs": round(float(np.mean(exps)), 2),
                    "critic_ev_tail5": round(float(np.mean(ev_vals)), 3),
                    "fps": round(float(np.mean(fps_vals)), 1),
                }
            )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 R2C-MAPPO v3 Controlled Ablations")
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--num-envs", type=int, default=12)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--output-dir", type=str, default="artifacts/research_suite/v3_ablations")
    p.add_argument("--override-json", type=str, default=None, help="Optional extra JSON overrides merged after variant preset")
    p.add_argument("--resume-seed-dir", type=str, default=None, help="Optional prior budget root (e.g. budget_250k) to seed checkpoints/history before extending steps")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--summary-name", type=str, default="v3_ablation_summary.csv")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = json.loads(args.override_json) if args.override_json else {}

    all_rows: List[Dict[str, Any]] = []
    for var_name in args.variants:
        if var_name not in VARIANTS:
            raise ValueError(f"Unknown variant: {var_name}")
        overrides = {**VARIANTS[var_name], **extra}
        if not args.eval_only:
            for s in args.seeds:
                run_dir = out_dir / var_name / f"seed_{s}"
                final_ckpt = run_dir / "checkpoints" / "final.pt"
                latest_ckpt = run_dir / "checkpoints" / "latest.pt"
                hist_file = run_dir / "train_history.json"
                if final_ckpt.exists() and hist_file.exists():
                    h_old = json.loads(hist_file.read_text())
                    if h_old and h_old[-1].get("env_steps", 0) >= args.steps:
                        print(f"[SKIP] {var_name} seed={s} already completed ({h_old[-1]['env_steps']} steps)")
                        continue
                resume_ckpt: Optional[str] = None
                if latest_ckpt.exists():
                    resume_ckpt = str(latest_ckpt)
                elif args.resume_seed_dir:
                    src_dir = Path(args.resume_seed_dir) / var_name / f"seed_{s}"
                    if (src_dir / "checkpoints" / "latest.pt").exists():
                        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                        for fn in ("latest.pt", "best_val.pt"):
                            if (src_dir / "checkpoints" / fn).exists():
                                shutil.copy2(src_dir / "checkpoints" / fn, run_dir / "checkpoints" / fn)
                        if (src_dir / "train_history.json").exists():
                            shutil.copy2(src_dir / "train_history.json", hist_file)
                        resume_ckpt = str(latest_ckpt)
                print(f"[START] {var_name} seed={s} resume={resume_ckpt} overrides={overrides}")
                rcfg = TrainRunConfig(
                    experiment_name=f"{var_name}_s{s}",
                    algorithm="r2c_mappo",
                    seed=s,
                    total_env_steps=args.steps,
                    num_envs=args.num_envs,
                    rollout_steps=args.rollout_steps,
                    eval_interval_updates=8,
                    eval_episodes=4,
                    checkpoint_interval_updates=8,
                    output_dir=str(run_dir),
                    resume_from=resume_ckpt,
                    warehouse=default_warehouse(args.max_steps),
                    reward=WarehouseRewardConfig(),
                    channel=default_channel(),
                    r2c_overrides=overrides,
                )
                t0 = time.time()
                tr = HeadlessMARLTrainer(rcfg, device="cpu").train()
                print(
                    f"[DONE] {var_name} seed={s} steps={tr['total_env_steps']} "
                    f"best_val={tr['best_val_return']:.2f} wall={time.time()-t0:.1f}s"
                )

        rows = evaluate_variant(var_name, args.seeds, out_dir, eval_episodes=args.eval_episodes, max_steps=args.max_steps)
        all_rows.extend(rows)
        for r in rows:
            if r["deterministic"]:
                print(
                    f"[EVAL-DET] {var_name:24s} [{r['checkpoint']:8s}] | val={r['val_best_mean']:5.2f} "
                    f"ret={r['return_mean']:5.2f}±{r['return_ci95']:4.2f} ord={r['orders_mean']:4.2f} "
                    f"coll={r['collisions_mean']:5.1f} msgs={r['msgs_mean']:5.1f} aoi={r['aoi_ms']:5.1f} "
                    f"stale={r['stale_uses']:5.1f} ev={r['critic_ev_tail5']:5.3f} fps={r['fps']:5.1f}"
                )

    # Write shard or merged summary
    if all_rows:
        csv_path = out_dir / args.summary_name
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        (out_dir / args.summary_name.replace(".csv", ".json")).write_text(json.dumps(all_rows, indent=2))
        print(f"Saved summary -> {csv_path}")


if __name__ == "__main__":
    main()
