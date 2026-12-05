"""
FastAPI Routes for Algorithm Capabilities, R2C-MAPPO Architecture Variants, and Verified Specs.
"""

from typing import List, Dict, Any
from fastapi import APIRouter

router = APIRouter(prefix="/algorithms", tags=["Algorithms"])


@router.get("")
def list_available_algorithms() -> List[Dict[str, Any]]:
    """Returns all supported algorithms, R2C-MAPPO architecture versions, and verified specs."""
    return [
        {
            "id": "r2c_mappo_v3_1",
            "name": "R2C-MAPPO v3.1 (E10f Champion · th=0.65)",
            "category": "Primary Proposed Architecture",
            "description": (
                "Rank #1 across 12 network-stress regimes (53.51 return, 10.7 msgs/ep, 0.932 PDR), "
                "16 unseen generalization cells (48.50 return; bottleneck_N8 40.05), and all 7 bottleneck N=6 "
                "stress tests (43.84 @ 1.000 PDR under 256 B/step). Combines raw_reencode AoI cache, "
                "unnormalized freshness gating, +8D predicted relative kinematics, std-scaled critic clipping, "
                "cosine LR annealing, and calibrated deterministic threshold."
            ),
            "is_proposed": True,
            "is_legacy": False,
            "supports_communication": True,
            "benchmark_500k": {
                "mean_return_12sc": 53.51,
                "default_ge_return": 53.94,
                "msgs_per_ep": 10.7,
                "pdr": 0.932,
                "bottleneck_n8_return": 40.05,
                "bn_n6_bw256_return": 43.84,
            },
            "default_params": {
                "cache_mode": "raw_reencode",
                "unnorm_freshness_gate": True,
                "cache_decay_alpha": 0.35,
                "cache_max_age_steps": 5,
                "use_kinematic_fusion": True,
                "value_clip_mode": "std_scaled",
                "lr_schedule": "cosine",
                "trigger_eval_threshold": 0.65,
            },
        },
        {
            "id": "r2c_mappo_v3_2",
            "name": "R2C-MAPPO v3.2 Sparse (E10g · Risk Prior)",
            "category": "Stochastic Low-Traffic Variant",
            "description": (
                "Adds monotonic smooth risk urgency sigmoid(-min_clear), calibrated risk prior logit bias "
                "(coef=2.2, ref=0.55), and reduced comm entropy (0.002), compressing stochastic training "
                "messages by -46.1% at 500K (91.7 vs 170.2) and -52.3% at 250K while hitting 48.70 peak val return."
            ),
            "is_proposed": True,
            "is_legacy": False,
            "supports_communication": True,
            "benchmark_500k": {
                "mean_return_12sc": 51.97,
                "default_ge_return": 53.73,
                "msgs_per_ep": 44.0,
                "pdr": 0.905,
                "bottleneck_n8_return": 35.63,
                "bn_n6_bw256_return": 38.94,
            },
            "default_params": {
                "use_smooth_risk_urgency": True,
                "trigger_risk_prior_coef": 2.2,
                "trigger_risk_prior_ref": 0.55,
                "comm_entropy_coef": 0.002,
                "trigger_eval_threshold": 0.60,
                "value_clip_mode": "std_scaled",
            },
        },
        {
            "id": "r2c_mappo_v4",
            "name": "R2C-MAPPO v4 (Experimental E2E Intent + Dual Rate)",
            "category": "Experimental Research Extension",
            "description": (
                "Replays top-K cached neighbor raw payloads differentiably through raw_encoder, appends +4D "
                "zero-byte peer waypoint intent, expands trigger with sender-need features (max_pair_risk, "
                "tx_staleness, in_range_frac), and applies a hinged Lagrangian rate dual. Evaluated in 50K ablations E11a-E11f."
            ),
            "is_proposed": False,
            "is_legacy": False,
            "supports_communication": True,
            "default_params": {
                "use_intent_kinematics": True,
                "use_e2e_raw_comm_grad": True,
                "use_sender_need_trigger": True,
                "use_lagrangian_rate_constraint": True,
                "target_comm_rate": 0.20,
                "trigger_eval_threshold": 0.30,
            },
        },
        {
            "id": "r2c_mappo",
            "name": "R2C-MAPPO v2 (Original Blueprint Reference)",
            "category": "Historical Version (Pre-Audit)",
            "description": (
                "Original 5-component v2 implementation preserved for regression and controlled 250K v2->v3->v3.1 "
                "ablation comparisons (ranked 7th/8 at 250K due to normalized cache weights and latent drift)."
            ),
            "is_proposed": False,
            "is_legacy": False,
            "supports_communication": True,
            "default_params": {
                "cache_mode": "latent",
                "cache_decay_alpha": 0.25,
                "cache_max_age_steps": 10,
                "lr_schedule": "constant",
                "trigger_eval_threshold": 0.50,
            },
        },
        {
            "id": "ippo",
            "name": "Independent PPO (IPPO)",
            "category": "Decentralized No-Comm Baseline",
            "description": "Independent actor and local-observation critic per agent without inter-robot messaging.",
            "is_proposed": False,
            "is_legacy": False,
            "supports_communication": False,
            "benchmark_500k": {
                "mean_return_12sc": 52.53,
                "default_ge_return": 52.53,
                "msgs_per_ep": 0.0,
                "pdr": None,
                "bottleneck_n8_return": 34.27,
                "bn_n6_bw256_return": 39.76,
            },
            "default_params": {"centralized_critic": False, "enable_comm": False, "lr": 3e-4},
        },
        {
            "id": "tarmac_mappo",
            "name": "TarMAC-Style Targeted MAPPO",
            "category": "Communication MARL Baseline",
            "description": "Fixed Top-1 targeted communication baseline sharing continuous ContinuousActor and CTDE critic.",
            "is_proposed": False,
            "is_legacy": False,
            "supports_communication": True,
            "benchmark_500k": {
                "mean_return_12sc": 49.10,
                "default_ge_return": 48.39,
                "msgs_per_ep": 478.7,
                "pdr": 0.878,
                "bottleneck_n8_return": 29.42,
                "bn_n6_bw256_return": 37.54,
            },
            "default_params": {"fixed_k": 1, "use_event_trigger": False, "lr": 3e-4},
        },
        {
            "id": "mappo",
            "name": "Standard MAPPO (No Comm)",
            "category": "CTDE MARL Baseline",
            "description": "Multi-Agent PPO with decentralized continuous actors and centralized global-state critic.",
            "is_proposed": False,
            "is_legacy": False,
            "supports_communication": False,
            "benchmark_500k": {
                "mean_return_12sc": 48.92,
                "default_ge_return": 48.92,
                "msgs_per_ep": 0.0,
                "pdr": None,
                "bottleneck_n8_return": 29.81,
                "bn_n6_bw256_return": 32.83,
            },
            "default_params": {"centralized_critic": True, "enable_comm": False, "lr": 3e-4},
        },
        {
            "id": "dense_mappo",
            "name": "Dense Broadcast MAPPO",
            "category": "Communication MARL Baseline",
            "description": "Broadcasts messages to all active teammates at every step; saturates byte-capped queues.",
            "is_proposed": False,
            "is_legacy": False,
            "supports_communication": True,
            "benchmark_500k": {
                "mean_return_12sc": 44.49,
                "default_ge_return": 44.55,
                "msgs_per_ep": 1440.0,
                "pdr": 0.766,
                "bottleneck_n8_return": 12.36,
                "bn_n6_bw256_return": 19.34,
            },
            "default_params": {"broadcast_mode": True, "use_event_trigger": False, "lr": 3e-4},
        },
        {
            "id": "ic3net_mappo",
            "name": "IC3Net-Style Gated MAPPO",
            "category": "Communication MARL Baseline",
            "description": "Continuous-control CTDE adaptation of IC3Net with learned binary broadcast gating.",
            "is_proposed": False,
            "is_legacy": False,
            "supports_communication": True,
            "benchmark_500k": {
                "mean_return_12sc": 39.46,
                "default_ge_return": 39.92,
                "msgs_per_ep": 131.7,
                "pdr": 0.878,
                "bottleneck_n8_return": 14.94,
                "bn_n6_bw256_return": 18.86,
            },
            "default_params": {"use_event_trigger": True, "broadcast_mode": True, "lr": 3e-4},
        },
        {
            "id": "ma_dyrolt_mappo",
            "name": "MA-DyRoLT-Style Risk MAPPO",
            "category": "Risk-Aware Baseline",
            "description": "Continuous adaptation combining GRU temporal context, risk estimator, and fixed Top-2 routing.",
            "is_proposed": False,
            "is_legacy": False,
            "supports_communication": True,
            "benchmark_500k": {
                "mean_return_12sc": 37.40,
                "default_ge_return": 37.55,
                "msgs_per_ep": 167.6,
                "pdr": 0.896,
                "bottleneck_n8_return": 23.09,
                "bn_n6_bw256_return": 29.50,
            },
            "default_params": {"use_risk_estimator": True, "fixed_k": 2, "lr": 3e-4},
        },
        {
            "id": "tgn_apc_mappo",
            "name": "TGN-APC-Style Cache MAPPO",
            "category": "Robust Communication Baseline",
            "description": "Broadcast with unattenuated AoI cache; exposes cache drift + queue collapse without v3 fixes.",
            "is_proposed": False,
            "is_legacy": False,
            "supports_communication": True,
            "benchmark_500k": {
                "mean_return_12sc": 26.54,
                "default_ge_return": 28.84,
                "msgs_per_ep": 1440.0,
                "pdr": 0.766,
                "bottleneck_n8_return": 2.41,
                "bn_n6_bw256_return": 10.71,
            },
            "default_params": {"use_message_cache": True, "use_aoi_features": True, "broadcast_mode": True},
        },
        {
            "id": "comm_mappo",
            "name": "Legacy Comm-MAPPO",
            "category": "Legacy Discrete Prototype",
            "description": "Original discrete-action prototype retained solely for regression tests.",
            "is_proposed": False,
            "is_legacy": True,
            "supports_communication": True,
            "default_params": {"top_k": 1, "lambda_msg": 0.01},
        },
        {
            "id": "qmix",
            "name": "QMIX (Legacy Discrete)",
            "category": "Legacy Discrete Prototype",
            "description": "Discrete monotonic Q-value factorization retained solely for API test parity.",
            "is_proposed": False,
            "is_legacy": True,
            "supports_communication": False,
            "default_params": {"lr": 5e-4},
        },
        {
            "id": "random",
            "name": "Heuristic-A* / Random Sanity",
            "category": "Classical / Sanity Reference",
            "description": "A* graph planner reference (43.68 12-sc ret, 2.4 collisions) and random sanity baseline.",
            "is_proposed": False,
            "is_legacy": True,
            "supports_communication": False,
            "default_params": {},
        },
    ]
