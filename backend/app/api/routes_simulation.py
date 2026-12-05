"""
FastAPI Routes for 2D Interactive Simulation Controls & Checkpoint Loading.
"""

from pathlib import Path
from typing import Any, Dict, List
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.core.simulation_manager import ROOT_DIR, sim_manager
from backend.app.db.database import get_db
from backend.app.db.models import ModelCheckpoint
from backend.app.schemas.simulation import (
    LoadCheckpointRequest,
    SimulationControlRequest,
    SimulationStartRequest,
    SimulationStateResponse,
)

router = APIRouter(prefix="/simulation", tags=["Simulation"])


@router.post("/start")
async def start_simulation(request: SimulationStartRequest):
    """Initializes and runs procedural interactive simulation world."""
    state = sim_manager.start_session(
        algorithm=request.algorithm,
        num_agents=request.num_agents,
        num_targets=request.num_targets,
        num_obstacles=request.num_obstacles,
        num_dynamic_obstacles=request.num_dynamic_obstacles,
        fps=request.fps,
        random_seed=request.random_seed,
        policy_mode=request.policy_mode,
        checkpoint_id=request.checkpoint_id,
        checkpoint_path=request.checkpoint_path,
        layout_preset=request.layout_preset,
        channel_mode=request.channel_mode,
        packet_drop_prob=request.packet_drop_prob,
        delay_ms=request.delay_ms,
    )
    return state


@router.post("/control")
async def control_simulation(request: SimulationControlRequest):
    """Controls simulation execution: pause, resume, stop, step."""
    cmd = request.command.lower()
    if cmd == "pause":
        sim_manager.pause_session()
    elif cmd == "resume":
        sim_manager.resume_session()
    elif cmd == "stop":
        sim_manager.stop_session()
    elif cmd == "step":
        frame = sim_manager.step_once()
        return {"message": "Stepped 1 frame", "frame": frame}
    else:
        raise HTTPException(status_code=400, detail=f"Unknown command: {cmd}")

    if request.speed_multiplier:
        sim_manager.speed_multiplier = request.speed_multiplier

    return sim_manager.get_state()


@router.post("/stop")
async def stop_simulation():
    """Stops the active simulation loop."""
    sim_manager.stop_session()
    return {"message": "Simulation stopped successfully"}


@router.get("/state", response_model=SimulationStateResponse)
async def get_simulation_state():
    """Returns status of interactive simulation."""
    return sim_manager.get_state()


@router.get("/checkpoints")
def list_available_checkpoints(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    """Lists curated 500K/250K/DB checkpoints cleanly for the Digital Twin simulation UI."""
    items: List[Dict[str, Any]] = []
    seen_paths = set()

    # Priority curated 500K checkpoints first
    curated = [
        ("R2C-MAPPO v3.1 Champion (500K Final · s42)", "artifacts/research_suite/v3_ablations/budget_500k/E10f_v31_t024/seed_42/checkpoints/final.pt"),
        ("R2C-MAPPO v3.2 Sparse (500K Final · s42)", "artifacts/research_suite/v3_ablations/budget_500k/E10g_v32_sparse/seed_42/checkpoints/final.pt"),
        ("IPPO (500K Final · s42)", "artifacts/research_suite/runs_500k/ippo/seed_42/checkpoints/final.pt"),
        ("TarMAC-Style MAPPO (500K Final · s42)", "artifacts/research_suite/runs_500k/tarmac_mappo/seed_42/checkpoints/final.pt"),
        ("MAPPO No Comm (500K Final · s42)", "artifacts/research_suite/runs_500k/mappo/seed_42/checkpoints/final.pt"),
        ("Dense MAPPO (500K Final · s42)", "artifacts/research_suite/runs_500k/dense_mappo/seed_42/checkpoints/final.pt"),
        ("IC3Net-Style MAPPO (500K Final · s42)", "artifacts/research_suite/runs_500k/ic3net_mappo/seed_42/checkpoints/final.pt"),
        ("MA-DyRoLT-Style MAPPO (500K Final · s42)", "artifacts/research_suite/runs_500k/ma_dyrolt_mappo/seed_42/checkpoints/final.pt"),
        ("TGN-APC-Style MAPPO (500K Final · s42)", "artifacts/research_suite/runs_500k/tgn_apc_mappo/seed_42/checkpoints/final.pt"),
        ("R2C-MAPPO v2 (250K Best Val · s42)", "artifacts/research_suite/runs_250k/r2c_mappo/seed_42/checkpoints/best_val.pt"),
    ]
    for label, rel_path in curated:
        p = ROOT_DIR / rel_path
        if p.exists():
            seen_paths.add(str(p.resolve()))
            items.append({"id": None, "experiment_id": None, "step": None, "best_reward": None, "file_path": rel_path, "label": label})

    db_ckpts = db.query(ModelCheckpoint).order_by(ModelCheckpoint.created_at.desc()).limit(25).all()
    for c in db_ckpts:
        p = Path(c.file_path)
        if p.exists() and str(p.resolve()) not in seen_paths:
            seen_paths.add(str(p.resolve()))
            items.append(
                {
                    "id": c.id,
                    "experiment_id": c.experiment_id,
                    "step": c.step,
                    "best_reward": c.best_reward,
                    "file_path": c.file_path,
                    "label": f"DB Exp#{c.experiment_id} ({p.name})",
                }
            )

    suite_dir = ROOT_DIR / "artifacts" / "research_suite"
    if suite_dir.exists():
        for fn in ("final.pt", "best_val.pt"):
            for pt_file in sorted(suite_dir.rglob(fn)):
                res = str(pt_file.resolve())
                if res not in seen_paths:
                    seen_paths.add(res)
                    rel = pt_file.relative_to(ROOT_DIR).as_posix()
                    items.append({"id": None, "experiment_id": None, "step": None, "best_reward": None, "file_path": rel, "label": rel})
    return items


@router.post("/load-checkpoint")
def load_simulation_checkpoint(req: LoadCheckpointRequest) -> Dict[str, Any]:
    """Loads trained checkpoint weights for decentralized inference in live simulation."""
    res = sim_manager.load_checkpoint(
        checkpoint_id=req.checkpoint_id,
        checkpoint_path=req.checkpoint_path,
        algorithm=req.algorithm,
    )
    if not res.get("loaded", False):
        status_code = 404 if res.get("checkpoint_status") == "not_found" else 422
        raise HTTPException(status_code=status_code, detail=res.get("error", "Checkpoint load failed"))
    return res
