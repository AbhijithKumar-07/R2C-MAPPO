"""
FastAPI Routes for Algorithm Capabilities, R2C-MAPPO Specs, and Hyperparameter Metaspecs.
"""

from typing import List, Dict, Any
from fastapi import APIRouter

router = APIRouter(prefix="/algorithms", tags=["Algorithms"])


@router.get("")
def list_available_algorithms() -> List[Dict[str, Any]]:
    """Returns all supported algorithms, architectures, and configurable parameters."""
    return [
        {
            "id": "r2c_mappo",
            "name": "R2C-MAPPO (Proposed)",
            "category": "Proposed Methodology",
            "description": (
                "Reliability- and Risk-Aware Communication-Efficient MAPPO integrating GRU temporal context "
                "and TTC/conflict risk estimation, risk/novelty Bernoulli event triggering, causal reliability-aware "
                "adaptive Top-K recipient routing, directed stochastic channel modeling, and AoI-aware stale-state prediction."
            ),
            "is_proposed": True,
            "supports_communication": True,
            "default_params": {
                "lr_actor": 3e-4,
                "lr_critic": 5e-4,
                "max_recipients": 3,
                "lambda_msg": 0.01,
                "lambda_byte": 0.0001,
                "clip_param": 0.2,
                "cache_max_age_steps": 10,
            },
        },
        {
            "id": "mappo",
            "name": "Standard MAPPO (No Comm)",
            "category": "CTDE MARL Baseline",
            "description": "Multi-Agent PPO with decentralized continuous actors and centralized global-state value critic.",
            "is_proposed": False,
            "supports_communication": False,
            "default_params": {"lr_actor": 3e-4, "lr_critic": 5e-4, "clip_param": 0.2},
        },
        {
            "id": "dense_mappo",
            "name": "Dense Broadcast MAPPO",
            "category": "Communication MARL Baseline",
            "description": "CTDE MAPPO broadcasting encoded messages to all active teammates at every timestep.",
            "is_proposed": False,
            "supports_communication": True,
            "default_params": {"lr_actor": 3e-4, "lr_critic": 5e-4, "broadcast_mode": True},
        },
        {
            "id": "ic3net_mappo",
            "name": "IC3Net-Style Gated MAPPO",
            "category": "Communication MARL Baseline",
            "description": "Continuous-control CTDE adaptation of IC3Net with learned binary gate and broadcast pooling.",
            "is_proposed": False,
            "supports_communication": True,
            "default_params": {"lr_actor": 3e-4, "use_event_trigger": True, "broadcast_mode": True},
        },
        {
            "id": "tarmac_mappo",
            "name": "TarMAC-Style Targeted MAPPO",
            "category": "Communication MARL Baseline",
            "description": "Decentralized causal-scoring adaptation of TarMAC targeted recipient selection (fixed Top-1).",
            "is_proposed": False,
            "supports_communication": True,
            "default_params": {"lr_actor": 3e-4, "fixed_k": 1},
        },
        {
            "id": "tgn_apc_mappo",
            "name": "TGN-APC-Style Cache MAPPO",
            "category": "Robust Communication Baseline",
            "description": "Per-neighbor message cache reuse with Age-of-Information weighting under pairwise link failures.",
            "is_proposed": False,
            "supports_communication": True,
            "default_params": {"use_message_cache": True, "use_aoi_features": True},
        },
        {
            "id": "ma_dyrolt_mappo",
            "name": "MA-DyRoLT-Style Risk MAPPO",
            "category": "Risk-Aware Baseline",
            "description": "Continuous-warehouse adaptation combining GRU temporal context, risk head, and sparse Top-K routing.",
            "is_proposed": False,
            "supports_communication": True,
            "default_params": {"use_risk_estimator": True, "fixed_k": 2},
        },
        {
            "id": "ippo",
            "name": "Independent PPO (IPPO)",
            "category": "Decentralized Baseline",
            "description": "Independent actor and decentralized local-observation critic per agent without messaging.",
            "is_proposed": False,
            "supports_communication": False,
            "default_params": {"lr": 3e-4, "clip_param": 0.2},
        },
        {
            "id": "comm_mappo",
            "name": "Legacy Comm-MAPPO",
            "category": "Legacy Discrete Prototype",
            "description": "Original discrete-action prototype retained for regression compatibility.",
            "is_proposed": False,
            "supports_communication": True,
            "default_params": {"top_k": 1, "lambda_msg": 0.01},
        },
        {
            "id": "qmix",
            "name": "QMIX (Discretized Reference)",
            "category": "Value-Decomposition Baseline",
            "description": "Monotonic Q-value factorization for discrete action spaces (not directly comparable to continuous control).",
            "is_proposed": False,
            "supports_communication": False,
            "default_params": {"lr": 5e-4, "target_update_interval": 200},
        },
        {
            "id": "random",
            "name": "Random / Heuristic-A* Reference",
            "category": "Classical / Sanity Baseline",
            "description": "Uniform random sanity baseline and A* layout-graph potential-field planner.",
            "is_proposed": False,
            "supports_communication": False,
            "default_params": {},
        },
    ]
