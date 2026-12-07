"""
FastAPI Full-Stack Application Entrypoint.
Provides REST APIs, WebSocket streaming endpoints, and interactive simulation dashboard.
"""

import os
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.db.database import init_db
from backend.app.ws.connection_manager import ws_manager
from backend.app.core.simulation_manager import sim_manager
from backend.app.api import (
    routes_training,
    routes_simulation,
    routes_experiments,
    routes_algorithms,
    routes_metrics
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes database tables and starts default simulation session on startup."""
    init_db()
    # Avoid PyTorch OpenMP thread thrashing on single-core cloud containers
    if os.getenv("RENDER"):
        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            pass

    # Pre-warm cached research results so /analytics & /training respond instantaneously
    try:
        routes_experiments.get_research_results()
    except Exception as e:
        print(f"[Lifespan] Research cache warm note: {e}")

    # Auto-initialize a live trained R2C-MAPPO v3.1 session on startup for immediate motion
    try:
        default_ckpt = "artifacts/research_suite/v3_ablations/budget_500k/E10f_v31_t024/seed_42/checkpoints/final.pt"
        # 8 Hz on Render Free (0.1 vCPU) avoids Linux CFS quota freezes; 60 FPS client interpolation keeps motion fluid
        default_fps = int(os.getenv("SIM_FPS", "8" if os.getenv("RENDER") else "20"))
        sim_manager.start_session(
            algorithm="r2c_mappo_v3_1",
            policy_mode="trained",
            checkpoint_path=default_ckpt,
            num_agents=4,
            num_targets=4,
            num_obstacles=2,
            num_dynamic_obstacles=2,
            layout_preset="medium",
            channel_mode="gilbert_elliott",
            fps=default_fps,
            random_seed=1001,
        )
    except Exception as e:
        print(f"[Lifespan] Default simulation init note: {e}")
    yield
    sim_manager.stop_session()


app = FastAPI(
    title="CommMAPPO Robotics Studio",
    description="Communication-Efficient Multi-Agent Reinforcement Learning Digital Twin & Simulation Studio",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for Next.js frontend (default port 3000) and localhost development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Routers under `/api`
app.include_router(routes_training.router, prefix="/api")
app.include_router(routes_simulation.router, prefix="/api")
app.include_router(routes_experiments.router, prefix="/api")
app.include_router(routes_algorithms.router, prefix="/api")
app.include_router(routes_metrics.router, prefix="/api")


@app.get("/api/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "commmappo-backend"}


# WebSocket Endpoint: 2D Simulation Frames & Communication Links
@app.websocket("/ws/simulation")
async def websocket_simulation(websocket: WebSocket):
    await ws_manager.connect(websocket, channel="simulation")
    try:
        latest = sim_manager.get_latest_frame()
        if latest is not None:
            await websocket.send_json(latest)
        while True:
            # Keep connection open and accept any client control messages
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket, channel="simulation")


# WebSocket Endpoint: Live Training Telemetry & Metric Curves
@app.websocket("/ws/training")
async def websocket_training(websocket: WebSocket):
    await ws_manager.connect(websocket, channel="training")
    try:
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket, channel="training")


@app.get("/")
def root_status():
    """Root API status endpoint."""
    return {"service": "r2c-mappo-backend", "status": "ok", "health": "/api/health"}
