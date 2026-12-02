"""
FastAPI Routes for Algorithm Capabilities and Hyperparameter Metaspecs.
"""

from typing import List, Dict, Any
from fastapi import APIRouter

router = APIRouter(prefix="/algorithms", tags=["Algorithms"])


@router.get("")
def list_available_algorithms() -> List[Dict[str, Any]]:
    """Returns all supported algorithms, architectures, and configurable parameters."""
    return [
        {
            "id": "comm_mappo",
            "name": "Communication-Aware MAPPO",
            "category": "Proposed Method",
            "description": "Centralized Training with Decentralized Execution (CTDE) incorporating an adaptive learnable communication gate, selective attention-based Top-k routing, and explicit communication-cost penalties.",
            "is_proposed": True,
            "supports_communication": True,
            "default_params": {
                "lr_actor": 3e-4,
                "lr_critic": 5e-4,
                "top_k": 1,
                "relevance_threshold": 0.2,
                "lambda_msg": 0.01,
                "lambda_byte": 0.0005,
                "clip_param": 0.2
            }
        },
        {
            "id": "mappo",
            "name": "Standard MAPPO",
            "category": "CTDE MARL Baseline",
            "description": "Multi-Agent PPO with decentralized actors and centralized value critic conditioning on the global state.",
            "is_proposed": False,
            "supports_communication": False,
            "default_params": {
                "lr_actor": 3e-4,
                "lr_critic": 5e-4,
                "clip_param": 0.2
            }
        },
        {
            "id": "ippo",
            "name": "Independent PPO (IPPO)",
            "category": "Decentralized Baseline",
            "description": "Independent actor and decentralized critic per agent without centralized state access or inter-agent messaging.",
            "is_proposed": False,
            "supports_communication": False,
            "default_params": {
                "lr": 3e-4,
                "clip_param": 0.2
            }
        },
        {
            "id": "qmix",
            "name": "QMIX",
            "category": "Value-Decomposition Baseline",
            "description": "Monotonic value-factorization learning joint Q_tot with absolute-weighted hypernetworks.",
            "is_proposed": False,
            "supports_communication": False,
            "default_params": {
                "lr": 5e-4,
                "target_update_interval": 200
            }
        },
        {
            "id": "random",
            "name": "Random Baseline",
            "category": "Sanity Baseline",
            "description": "Uniform random policy with stochastic communication generation.",
            "is_proposed": False,
            "supports_communication": True,
            "default_params": {
                "comm_prob": 0.3
            }
        }
    ]
