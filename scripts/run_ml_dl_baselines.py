"""
CPU-Only Benchmark of Classical ML, Supervised Deep Learning (DL), and
Discrete Value-Based Deep RL (IDQN / QMIX) Baselines on Dynamic WarehouseEnv.

Strictly follows the train/val/test layout split:
- Training demonstrations & RL rollouts: TRAIN_LAYOUT_SEEDS
- Validation MSE / convergence checks: VAL_LAYOUT_SEEDS[:16]
- Final held-out closed-loop evaluation: TEST_LAYOUT_SEEDS[:8] (identical to 500K suite)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.envs.layout_generator import (
    TEST_LAYOUT_SEEDS,
    TRAIN_LAYOUT_SEEDS,
    VAL_LAYOUT_SEEDS,
)
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseEnv, WarehouseRewardConfig
from backend.app.evaluation.suite import mean_std_ci95
from backend.app.rl.algorithms.qmix import QMIX
from backend.app.rl.baselines.heuristic_planner import HeuristicAStarPlanner


OUT_DIR = ROOT_DIR / "artifacts" / "research_suite" / "ml_dl_baselines"


# ---------------------------------------------------------------------------
# 1. Expert Demonstration Collection (Strictly from TRAIN & VAL Splits)
# ---------------------------------------------------------------------------

def collect_expert_episodes(
    num_episodes: int,
    seed_pool: List[int],
    base_seed: int,
    max_steps: int = 120,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Collects expert (obs_47D, act_2D) transitions from HeuristicAStarPlanner.
    Returns flat (X, Y) and per-agent sequences [(seq_obs, seq_act), ...].
    """
    cfg = WarehouseConfig(
        num_agents=4,
        max_agents=8,
        layout_preset="medium",
        seed_pool=seed_pool,
        vary_layout_each_episode=True,
        max_steps=max_steps,
    )
    env = WarehouseEnv(cfg, WarehouseRewardConfig())
    planner = HeuristicAStarPlanner("none")

    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []
    seqs: List[Tuple[np.ndarray, np.ndarray]] = []

    for ep in range(num_episodes):
        obs_d, _ = env.reset(seed=base_seed + ep)
        ep_obs = {aid: [] for aid in env.active_agent_ids}
        ep_act = {aid: [] for aid in env.active_agent_ids}

        for _ in range(max_steps):
            acts, _ = planner.select_actions(env)
            for aid in env.active_agent_ids:
                o = obs_d[aid].astype(np.float32)
                a = np.asarray(acts[aid], dtype=np.float32)
                X_list.append(o)
                Y_list.append(a)
                ep_obs[aid].append(o)
                ep_act[aid].append(a)
            obs_d, _, terms, truncs, _ = env.step(acts)
            if any(terms.values()) or any(truncs.values()):
                break

        for aid in env.active_agent_ids:
            if len(ep_obs[aid]) >= 10:
                seqs.append(
                    (
                        np.stack(ep_obs[aid], axis=0).astype(np.float32),
                        np.stack(ep_act[aid], axis=0).astype(np.float32),
                    )
                )

    return np.stack(X_list, axis=0), np.stack(Y_list, axis=0), seqs


# ---------------------------------------------------------------------------
# 2. Supervised Deep Learning Policy Architectures (Pure CPU)
# ---------------------------------------------------------------------------

class MLPPolicyNet(nn.Module):
    def __init__(self, obs_dim: int = 47, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ResMLPPolicyNet(nn.Module):
    def __init__(self, obs_dim: int = 47, hidden_dim: int = 128):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.res1 = ResMLPBlock(hidden_dim)
        self.res2 = ResMLPBlock(hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 2), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.res2(self.res1(h))
        return self.head(h)


class GRUPolicyNet(nn.Module):
    def __init__(self, obs_dim: int = 47, hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 2), nn.Tanh())

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc(x)
        out, _ = self.gru(z)
        return self.head(out)

    def step(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x).unsqueeze(1)
        out, next_h = self.gru(z, h)
        return self.head(out.squeeze(1)), next_h


class AttentionPolicyNet(nn.Module):
    """Self-attention over semantic observation tokens (ego, nav, 3 neighbors, hazards/lidar)."""
    def __init__(self, embed_dim: int = 64):
        super().__init__()
        # Tokenize 47D obs into 7 structured groups (padded to 12D each):
        # [0:8] ego(8), [8:15] nav(7), [15:20],[20:25],[25:30] 3 neighbors(5), [30:35] hazard(5), [35:47] lidar+risk(12)
        self.slices = [(0, 8), (8, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 47)]
        self.token_projs = nn.ModuleList([nn.Linear(b - a, embed_dim) for a, b in self.slices])
        self.pos_emb = nn.Parameter(torch.randn(1, len(self.slices), embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = [proj(x[:, a:b]) for proj, (a, b) in zip(self.token_projs, self.slices)]
        tok_seq = torch.stack(tokens, dim=1) + self.pos_emb
        attn_out, _ = self.attn(tok_seq, tok_seq, tok_seq, need_weights=False)
        tok_out = self.norm(tok_seq + attn_out)
        # Concatenate ego token + mean-pooled context tokens
        feat = torch.cat([tok_out[:, 0, :], tok_out.mean(dim=1)], dim=-1)
        return self.head(feat)


# ---------------------------------------------------------------------------
# 3. Unified Closed-Loop Held-Out Evaluator (TEST_LAYOUT_SEEDS[:8])
# ---------------------------------------------------------------------------

def evaluate_closed_loop(
    act_fn: Callable[[Dict[str, np.ndarray], Dict[str, Any]], Dict[str, Any]],
    reset_fn: Optional[Callable[[], None]] = None,
    seeds: List[int] = TEST_LAYOUT_SEEDS[:8],
    preset: str = "medium",
    num_agents: int = 4,
    max_steps: int = 120,
    continuous: bool = True,
) -> Dict[str, Any]:
    cfg = WarehouseConfig(
        num_agents=num_agents,
        max_agents=8,
        layout_preset=preset,
        seed_pool=TEST_LAYOUT_SEEDS[:200],
        vary_layout_each_episode=True,
        max_steps=max_steps,
        continuous_actions=continuous,
    )
    rw_cfg = WarehouseRewardConfig()

    rets, ords, thru, colls, crates, deadlocks, lat_ms = [], [], [], [], [], [], []

    for seed in seeds:
        env = WarehouseEnv(cfg, rw_cfg)
        obs_d, _ = env.reset(seed=seed)
        if reset_fn is not None:
            reset_fn()
        ep_ret = 0.0
        for _ in range(max_steps):
            t0 = time.perf_counter()
            acts = act_fn(obs_d, {"env": env})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            obs_d, rew_d, terms, truncs, _ = env.step(acts)
            ep_ret += float(np.mean(list(rew_d.values())))
            if any(terms.values()) or any(truncs.values()):
                break

        m = env.get_episode_metrics()
        rets.append(ep_ret)
        ords.append(float(m["completed_orders"]))
        thru.append(float(m["throughput_per_1k_steps"]))
        colls.append(float(m["total_collisions"]))
        crates.append(float(m["collisions_per_1k_robot_steps"]))
        deadlocks.append(float(m["deadlock_steps"]))

    return {
        "return_mean": mean_std_ci95(rets)["mean"],
        "orders_mean": mean_std_ci95(ords)["mean"],
        "throughput_1k": mean_std_ci95(thru)["mean"],
        "collisions_mean": mean_std_ci95(colls)["mean"],
        "coll_rate_1k": mean_std_ci95(crates)["mean"],
        "deadlock_mean": mean_std_ci95(deadlocks)["mean"],
        "infer_ms_step": float(np.mean(lat_ms)) if lat_ms else 0.0,
    }


def aggregate_seed_evals(name: str, category: str, seed_evals: List[Dict[str, Any]], train_sec: float, val_mse: float) -> Dict[str, Any]:
    rets = [e["return_mean"] for e in seed_evals]
    ords = [e["orders_mean"] for e in seed_evals]
    thrus = [e["throughput_1k"] for e in seed_evals]
    colls = [e["collisions_mean"] for e in seed_evals]
    dl = [e["deadlock_mean"] for e in seed_evals]
    inf = [e["infer_ms_step"] for e in seed_evals]
    r_st = mean_std_ci95(rets)
    o_st = mean_std_ci95(ords)
    c_st = mean_std_ci95(colls)
    return {
        "model": name,
        "category": category,
        "seeds": len(seed_evals),
        "train_time_sec": round(train_sec, 2),
        "val_action_mse": round(val_mse, 5),
        "return_mean": r_st["mean"],
        "return_std": r_st["std"],
        "return_ci95": r_st["ci95"],
        "orders_mean": o_st["mean"],
        "orders_std": o_st["std"],
        "throughput_1k": round(float(np.mean(thrus)), 2),
        "collisions_mean": c_st["mean"],
        "collisions_std": c_st["std"],
        "deadlock_steps": round(float(np.mean(dl)), 2),
        "infer_ms_step": round(float(np.mean(inf)), 3),
    }


# ---------------------------------------------------------------------------
# 4. Train & Evaluate ML, DL, and Discrete RL Baselines (CPU Only)
# ---------------------------------------------------------------------------

def run_classical_ml(
    train_sets: Dict[int, Tuple[np.ndarray, np.ndarray]],
    val_X: np.ndarray,
    val_Y: np.ndarray,
    test_seeds: List[int],
) -> List[Dict[str, Any]]:
    ml_factories: List[Tuple[str, str, Callable[[int], Any], int]] = [
        ("Linear Ridge (ML)", "Linear Regression", lambda s: Ridge(alpha=1.0), 80000),
        ("Decision Tree (ML)", "Tree Regressor", lambda s: DecisionTreeRegressor(max_depth=14, min_samples_leaf=8, random_state=s), 80000),
        ("k-NN (k=15, ML)", "Instance-Based ML", lambda s: KNeighborsRegressor(n_neighbors=15, weights="distance", n_jobs=-1), 25000),
        ("Random Forest (ML)", "Bagged Ensemble ML", lambda s: RandomForestRegressor(n_estimators=50, max_depth=16, min_samples_leaf=4, n_jobs=-1, random_state=s), 60000),
        ("HistGradientBoosting (ML)", "Boosted Trees ML", lambda s: MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=120, max_depth=8, learning_rate=0.08, random_state=s)), 80000),
    ]

    results: List[Dict[str, Any]] = []
    for name, cat, factory, max_n in ml_factories:
        seed_evals: List[Dict[str, Any]] = []
        fit_times: List[float] = []
        mses: List[float] = []
        for s, (X_tr, Y_tr) in train_sets.items():
            rng = np.random.default_rng(s)
            idx = rng.choice(len(X_tr), size=min(max_n, len(X_tr)), replace=False)
            X_sub, Y_sub = X_tr[idx], Y_tr[idx]

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_sub)
            X_val_s = scaler.transform(val_X)

            t0 = time.time()
            model = factory(s)
            model.fit(X_scaled, Y_sub)
            fit_times.append(time.time() - t0)
            mses.append(float(mean_squared_error(val_Y, model.predict(X_val_s))))

            def act_fn(obs_d: Dict[str, np.ndarray], _: Dict[str, Any], _m=model, _sc=scaler) -> Dict[str, np.ndarray]:
                aids = list(obs_d.keys())
                batch = np.stack([obs_d[a] for a in aids], axis=0)
                preds = _m.predict(_sc.transform(batch))
                out: Dict[str, np.ndarray] = {}
                for i, a in enumerate(aids):
                    v = preds[i].astype(np.float32)
                    nrm = float(np.linalg.norm(v))
                    out[a] = (v / nrm) if nrm > 1.0 else v
                return out

            seed_evals.append(evaluate_closed_loop(act_fn, seeds=test_seeds))

        row = aggregate_seed_evals(name, cat, seed_evals, float(np.mean(fit_times)), float(np.mean(mses)))
        results.append(row)
        print(f"[ML] {name:26s} | fit={row['train_time_sec']:5.1f}s | MSE={row['val_action_mse']:.4f} | ret={row['return_mean']:6.2f}±{row['return_ci95']:4.2f} | ord={row['orders_mean']:4.2f} | coll={row['collisions_mean']:5.1f}")
    return results


def train_torch_bc_model(
    seed: int,
    arch: str,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    seqs_tr: List[Tuple[np.ndarray, np.ndarray]],
    val_X: np.ndarray,
    val_Y: np.ndarray,
    epochs: int = 20,
) -> Tuple[nn.Module, StandardScaler, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler().fit(X_tr)
    mean_t = torch.as_tensor(scaler.mean_, dtype=torch.float32)
    scale_t = torch.as_tensor(scaler.scale_, dtype=torch.float32)

    if arch == "mlp":
        model: nn.Module = MLPPolicyNet(47, 128)
    elif arch == "resmlp":
        model = ResMLPPolicyNet(47, 128)
    elif arch == "attention":
        model = AttentionPolicyNet(64)
    elif arch == "gru":
        model = GRUPolicyNet(47, 64)
    else:
        raise ValueError(arch)

    opt = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    t0 = time.time()

    if arch == "gru":
        model.train()
        # Pad sequences into mini-batches
        seq_X = [torch.as_tensor((sx - scaler.mean_) / scaler.scale_, dtype=torch.float32) for sx, _ in seqs_tr]
        seq_Y = [torch.as_tensor(sy, dtype=torch.float32) for _, sy in seqs_tr]
        n_seq = len(seq_X)
        for _ in range(epochs):
            perm = np.random.permutation(n_seq)
            for start in range(0, n_seq, 64):
                b_idx = perm[start : start + 64]
                bx = torch.nn.utils.rnn.pad_sequence([seq_X[i] for i in b_idx], batch_first=True)
                by = torch.nn.utils.rnn.pad_sequence([seq_Y[i] for i in b_idx], batch_first=True)
                pred = model.forward_seq(bx)  # type: ignore[attr-defined]
                loss = loss_fn(pred, by)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
    else:
        ds = torch.utils.data.TensorDataset(
            torch.as_tensor(scaler.transform(X_tr), dtype=torch.float32),
            torch.as_tensor(Y_tr, dtype=torch.float32),
        )
        dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)
        model.train()
        for _ in range(epochs):
            for bx, by in dl:
                pred = model(bx)
                loss = loss_fn(pred, by)
                opt.zero_grad()
                loss.backward()
                opt.step()

    train_time = time.time() - t0
    model.eval()
    with torch.no_grad():
        xv = (torch.as_tensor(val_X, dtype=torch.float32) - mean_t) / scale_t
        if arch == "gru":
            pv, _ = model.gru(model.enc(xv).unsqueeze(1))  # type: ignore[attr-defined]
            pv = model.head(pv.squeeze(1))  # type: ignore[attr-defined]
        else:
            pv = model(xv)
        val_mse = float(loss_fn(pv, torch.as_tensor(val_Y, dtype=torch.float32)).item())
    return model, scaler, train_time, val_mse


def run_supervised_dl(
    train_sets: Dict[int, Tuple[np.ndarray, np.ndarray]],
    seq_sets: Dict[int, List[Tuple[np.ndarray, np.ndarray]]],
    val_X: np.ndarray,
    val_Y: np.ndarray,
    test_seeds: List[int],
) -> List[Dict[str, Any]]:
    specs = [
        ("DL-MLP (Supervised BC)", "Feedforward Deep Net", "mlp"),
        ("DL-ResMLP (Supervised BC)", "Residual Deep Net", "resmlp"),
        ("DL-GRU (Temporal BC)", "Recurrent Sequence DL", "gru"),
        ("DL-Transformer (Attn BC)", "Multi-Head Attn DL", "attention"),
    ]
    results: List[Dict[str, Any]] = []
    for name, cat, arch in specs:
        seed_evals: List[Dict[str, Any]] = []
        fit_times: List[float] = []
        mses: List[float] = []

        for s in (42, 101, 202):
            X_tr, Y_tr = train_sets[s]
            seqs_tr = seq_sets[s]
            model, scaler, tt, mse = train_torch_bc_model(s, arch, X_tr, Y_tr, seqs_tr, val_X, val_Y, epochs=18)
            fit_times.append(tt)
            mses.append(mse)
            h_state: Dict[str, torch.Tensor] = {}

            def reset_h() -> None:
                h_state.clear()

            def act_fn(obs_d: Dict[str, np.ndarray], _: Dict[str, Any], _m=model, _sc=scaler, _arch=arch, _hs=h_state) -> Dict[str, np.ndarray]:
                aids = list(obs_d.keys())
                batch = _sc.transform(np.stack([obs_d[a] for a in aids], axis=0))
                xt = torch.as_tensor(batch, dtype=torch.float32)
                with torch.no_grad():
                    if _arch == "gru":
                        if "h" not in _hs or _hs["h"].shape[1] != len(aids):
                            _hs["h"] = torch.zeros(1, len(aids), _m.hidden_dim)  # type: ignore[attr-defined]
                        preds_t, next_h = _m.step(xt, _hs["h"])  # type: ignore[attr-defined]
                        _hs["h"] = next_h
                    else:
                        preds_t = _m(xt)
                preds = preds_t.numpy()
                out: Dict[str, np.ndarray] = {}
                for i, a in enumerate(aids):
                    v = preds[i].astype(np.float32)
                    nrm = float(np.linalg.norm(v))
                    out[a] = (v / nrm) if nrm > 1.0 else v
                return out

            seed_evals.append(evaluate_closed_loop(act_fn, reset_fn=reset_h if arch == "gru" else None, seeds=test_seeds))

        row = aggregate_seed_evals(name, cat, seed_evals, float(np.mean(fit_times)), float(np.mean(mses)))
        results.append(row)
        print(f"[DL] {name:26s} | fit={row['train_time_sec']:5.1f}s | MSE={row['val_action_mse']:.4f} | ret={row['return_mean']:6.2f}±{row['return_ci95']:4.2f} | ord={row['orders_mean']:4.2f} | coll={row['collisions_mean']:5.1f}")
    return results


# ---------------------------------------------------------------------------
# 5. Discrete Value-Based Deep RL (IDQN & QMIX on CPU)
# ---------------------------------------------------------------------------

def run_discrete_value_rl(test_seeds: List[int], total_steps: int = 50000) -> List[Dict[str, Any]]:
    """Trains IDQN and QMIX on discrete 5-action WarehouseEnv purely on CPU."""
    results: List[Dict[str, Any]] = []
    n_agents = 4
    n_actions = 5

    for mode in ("idqn", "qmix"):
        label = "IDQN (Discrete Deep RL)" if mode == "idqn" else "QMIX (Value-Decomp CTDE)"
        cat = "Value-Based Deep RL" if mode == "idqn" else "CTDE Value Decomposition"
        seed_evals: List[Dict[str, Any]] = []
        fit_times: List[float] = []

        for s in (42, 101, 202):
            np.random.seed(s)
            torch.manual_seed(s)
            env = WarehouseEnv(
                WarehouseConfig(
                    num_agents=n_agents,
                    max_agents=8,
                    layout_preset="medium",
                    seed_pool=TRAIN_LAYOUT_SEEDS[:500],
                    vary_layout_each_episode=True,
                    max_steps=120,
                    continuous_actions=False,
                ),
                WarehouseRewardConfig(),
            )
            obs_dim = env.observation_dim
            state_dim = env.state_dim
            algo = QMIX(
                num_agents=n_agents,
                obs_dim=obs_dim,
                state_dim=state_dim,
                action_dim=n_actions,
                hidden_dim=64,
                embed_dim=32,
                lr=5e-4,
                target_update_interval=200,
                epsilon_start=1.0,
                epsilon_end=0.05,
                epsilon_decay_steps=max(total_steps // 2, 1),
                device=torch.device("cpu"),
            )

            if mode == "idqn":
                # Independent Double-DQN update with no mixing hypernetwork
                idqn_opt = optim.Adam(algo.agent_q.parameters(), lr=5e-4, eps=1e-5)

            cap = 20000
            buf_obs = np.zeros((cap, n_agents, obs_dim), dtype=np.float32)
            buf_nobs = np.zeros((cap, n_agents, obs_dim), dtype=np.float32)
            buf_st = np.zeros((cap, state_dim), dtype=np.float32)
            buf_nst = np.zeros((cap, state_dim), dtype=np.float32)
            buf_act = np.zeros((cap, n_agents), dtype=np.int64)
            buf_rew = np.zeros((cap, n_agents), dtype=np.float32)
            buf_done = np.zeros((cap, 1), dtype=np.float32)
            ptr = 0
            size = 0

            obs_d, _ = env.reset(seed=s)
            st = env.get_global_state()
            aids = list(env.active_agent_ids)
            t0 = time.time()

            for step_i in range(total_steps):
                dec = algo.select_actions(obs_d, deterministic=False)
                acts = dec["actions"]
                nobs_d, rew_d, terms, truncs, _ = env.step(acts)
                nst = env.get_global_state()
                done = float(any(terms.values()) or any(truncs.values()))

                buf_obs[ptr] = np.stack([obs_d[a] for a in aids], axis=0)
                buf_nobs[ptr] = np.stack([nobs_d[a] for a in aids], axis=0)
                buf_st[ptr] = st
                buf_nst[ptr] = nst
                buf_act[ptr] = np.array([acts[a] for a in aids], dtype=np.int64)
                buf_rew[ptr] = np.array([rew_d[a] for a in aids], dtype=np.float32)
                buf_done[ptr, 0] = done
                ptr = (ptr + 1) % cap
                size = min(size + 1, cap)

                if done:
                    obs_d, _ = env.reset()
                    st = env.get_global_state()
                    aids = list(env.active_agent_ids)
                else:
                    obs_d = nobs_d
                    st = nst

                if size >= 512 and (step_i % 4 == 0):
                    idx = np.random.randint(0, size, size=64)
                    b_obs = torch.as_tensor(buf_obs[idx])
                    b_nobs = torch.as_tensor(buf_nobs[idx])
                    b_act = torch.as_tensor(buf_act[idx])
                    b_rew = torch.as_tensor(buf_rew[idx])
                    b_done = torch.as_tensor(buf_done[idx])

                    if mode == "qmix":
                        algo.train_step({
                            "obs": b_obs,
                            "next_obs": b_nobs,
                            "states": torch.as_tensor(buf_st[idx]),
                            "next_states": torch.as_tensor(buf_nst[idx]),
                            "actions": b_act,
                            "rewards": b_rew,
                            "dones": b_done,
                        })
                    else:
                        B = b_obs.shape[0]
                        qs = algo.agent_q(b_obs.view(-1, obs_dim)).gather(1, b_act.view(-1, 1)).view(B, n_agents)
                        with torch.no_grad():
                            na = algo.agent_q(b_nobs.view(-1, obs_dim)).max(dim=1, keepdim=True)[1]
                            tqs = algo.target_agent_q(b_nobs.view(-1, obs_dim)).gather(1, na).view(B, n_agents)
                            y = b_rew + (1.0 - b_done) * algo.gamma * tqs
                        loss = nn.functional.mse_loss(qs, y)
                        idqn_opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(algo.agent_q.parameters(), 0.5)
                        idqn_opt.step()
                        algo.total_steps += 1
                        if algo.total_steps % algo.target_update_interval == 0:
                            algo.target_agent_q.load_state_dict(algo.agent_q.state_dict())

            fit_times.append(time.time() - t0)

            def act_fn(obs_eval: Dict[str, np.ndarray], _: Dict[str, Any], _algo=algo) -> Dict[str, int]:
                return _algo.select_actions(obs_eval, deterministic=True)["actions"]

            seed_evals.append(evaluate_closed_loop(act_fn, seeds=test_seeds, continuous=False))

        row = aggregate_seed_evals(label, cat, seed_evals, float(np.mean(fit_times)), 0.0)
        results.append(row)
        print(f"[RL] {label:26s} | fit={row['train_time_sec']:5.1f}s | ret={row['return_mean']:6.2f}±{row['return_ci95']:4.2f} | ord={row['orders_mean']:4.2f} | coll={row['collisions_mean']:5.1f}")
    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_seeds = TEST_LAYOUT_SEEDS[:8]

    print("1. Collecting expert demonstrations strictly from TRAIN_LAYOUT_SEEDS & VAL_LAYOUT_SEEDS...")
    t0 = time.time()
    train_sets: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    seq_sets: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for idx, s in enumerate((42, 101, 202)):
        sub_pool = TRAIN_LAYOUT_SEEDS[idx * 150 : (idx + 1) * 150]
        X_s, Y_s, sq_s = collect_expert_episodes(160, sub_pool, base_seed=7000 + s * 10)
        train_sets[s] = (X_s, Y_s)
        seq_sets[s] = sq_s
    val_X, val_Y, _ = collect_expert_episodes(32, VAL_LAYOUT_SEEDS[:100], base_seed=9000)
    print(f"   Collected {sum(len(v[0]) for v in train_sets.values())} train & {len(val_X)} val transitions in {time.time() - t0:.1f}s")

    ml_rows = run_classical_ml(train_sets, val_X, val_Y, test_seeds)
    dl_rows = run_supervised_dl(train_sets, seq_sets, val_X, val_Y, test_seeds)
    rl_rows = run_discrete_value_rl(test_seeds, total_steps=50000)

    all_rows = ml_rows + dl_rows + rl_rows
    csv_path = OUT_DIR / "ml_dl_benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = OUT_DIR / "ml_dl_benchmark_summary.json"
    json_path.write_text(
        json.dumps({"ml": ml_rows, "supervised_dl": dl_rows, "discrete_rl": rl_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved verified ML/DL/QMIX results to {csv_path}")


if __name__ == "__main__":
    main()
