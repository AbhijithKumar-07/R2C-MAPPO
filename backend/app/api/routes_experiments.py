"""
FastAPI Routes for Experiment History, Details, Multi-Run Comparisons,
and Persisted 500K / Bottleneck / Multi-Budget Research Analytics.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.core.experiment_manager import ExperimentManager
from backend.app.db.database import get_db
from backend.app.schemas.experiment import (
    ExperimentCompareRequest,
    ExperimentCompareResponse,
    ExperimentDetailResponse,
    ExperimentResponse,
)

router = APIRouter(prefix="/experiments", tags=["Experiments"])
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
RESEARCH_DIR = ROOT_DIR / "artifacts" / "research_suite"


def _read_csv_typed(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            parsed: Dict[str, Any] = {}
            for k, v in raw.items():
                if v in ("", "None", "null"):
                    parsed[k] = None
                elif v in ("True", "False"):
                    parsed[k] = v == "True"
                else:
                    try:
                        parsed[k] = int(v) if ("." not in v and "e" not in v.lower()) else float(v)
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
    return rows


def _aggregate_12sc_summary(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_model: Dict[str, Dict[str, Any]] = {}
    buckets: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    default_rows: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        m = str(r["model"])
        by_model[m] = {"model": m, "algorithm": r["algorithm"], "seeds": r.get("seeds", 3)}
        buckets[m]["return_mean"].append(float(r["return_mean"]))
        buckets[m]["orders_mean"].append(float(r["orders_mean"]))
        buckets[m]["collisions_mean"].append(float(r["collisions_mean"]))
        buckets[m]["attempted_msgs"].append(float(r["attempted_msgs"]))
        buckets[m]["aoi_ms"].append(float(r.get("aoi_ms") or 0.0))
        if r.get("pdr") is not None:
            buckets[m]["pdr"].append(float(r["pdr"]))
        if r.get("scenario") == "default_ge":
            default_rows[m] = r

    summary: List[Dict[str, Any]] = []
    for m, info in by_model.items():
        b = buckets[m]
        d_row = default_rows.get(m, {})
        summary.append({
            **info,
            "mean_return": round(sum(b["return_mean"]) / len(b["return_mean"]), 2),
            "default_ge_return": round(float(d_row.get("return_mean", b["return_mean"][0])), 2),
            "default_ge_ci95": round(float(d_row.get("return_ci95", 0.0)), 2),
            "orders_mean": round(sum(b["orders_mean"]) / len(b["orders_mean"]), 2),
            "collisions_mean": round(sum(b["collisions_mean"]) / len(b["collisions_mean"]), 1),
            "attempted_msgs": round(sum(b["attempted_msgs"]) / len(b["attempted_msgs"]), 1),
            "mean_aoi_ms": round(sum(b["aoi_ms"]) / len(b["aoi_ms"]), 1),
            "mean_pdr": round(sum(b["pdr"]) / len(b["pdr"]), 3) if b["pdr"] else None,
        })
    summary.sort(key=lambda x: x["mean_return"], reverse=True)
    for idx, row in enumerate(summary, start=1):
        row["rank"] = idx
    return summary


def _build_learning_curves() -> List[Dict[str, Any]]:
    specs = [
        ("r2c_v3_1", RESEARCH_DIR / "v3_ablations" / "budget_500k" / "E10f_v31_t024", [42, 101, 202]),
        ("r2c_v3_2", RESEARCH_DIR / "v3_ablations" / "budget_500k" / "E10g_v32_sparse", [42, 101, 202]),
        ("ippo", RESEARCH_DIR / "runs_500k" / "ippo", [42, 101, 202]),
        ("tarmac_mappo", RESEARCH_DIR / "runs_500k" / "tarmac_mappo", [42, 101, 202]),
        ("mappo", RESEARCH_DIR / "runs_500k" / "mappo", [42, 101, 202]),
        ("dense_mappo", RESEARCH_DIR / "runs_500k" / "dense_mappo", [42, 101, 202]),
        ("ic3net_mappo", RESEARCH_DIR / "runs_500k" / "ic3net_mappo", [42, 101, 202]),
        ("ma_dyrolt_mappo", RESEARCH_DIR / "runs_500k" / "ma_dyrolt_mappo", [42, 101, 202]),
        ("r2c_v2_s42", RESEARCH_DIR / "runs_500k" / "r2c_mappo", [42]),
    ]
    step_points: Dict[int, Dict[str, Any]] = defaultdict(dict)
    for key, root, seeds in specs:
        by_step_val: Dict[int, List[float]] = defaultdict(list)
        by_step_ev: Dict[int, List[float]] = defaultdict(list)
        for s in seeds:
            hf = root / f"seed_{s}" / "train_history.json"
            if not hf.exists():
                continue
            try:
                hist = json.loads(hf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for item in hist:
                st = int(item.get("env_steps", 0))
                if item.get("val_return") is not None:
                    by_step_val[st].append(float(item["val_return"]))
                if item.get("explained_variance") is not None:
                    by_step_ev[st].append(float(item["explained_variance"]))
        for st, vals in by_step_val.items():
            step_points[st]["env_steps"] = st
            step_points[st]["steps_k"] = round(st / 1000.0, 1)
            step_points[st][f"{key}_val"] = round(sum(vals) / len(vals), 2)
        for st, evs in by_step_ev.items():
            if st in step_points:
                step_points[st][f"{key}_ev"] = round(sum(evs) / len(evs), 3)

    return [step_points[st] for st in sorted(step_points.keys())]


def _collect_v3_v4_progression() -> List[Dict[str, Any]]:
    sources = [
        ("50K", RESEARCH_DIR / "v3_ablations" / "phase4_e10f.csv"),
        ("50K", RESEARCH_DIR / "v3_ablations" / "e11a_50k.csv"),
        ("50K", RESEARCH_DIR / "v3_ablations" / "e11b_50k.csv"),
        ("50K", RESEARCH_DIR / "v3_ablations" / "e11c_50k.csv"),
        ("50K", RESEARCH_DIR / "v3_ablations" / "e11d_50k.csv"),
        ("50K", RESEARCH_DIR / "v3_ablations" / "e11e_50k.csv"),
        ("50K", RESEARCH_DIR / "v3_ablations" / "e11f_50k.csv"),
        ("100K", RESEARCH_DIR / "v3_ablations" / "budget_100k" / "e7b_100k.csv"),
        ("100K", RESEARCH_DIR / "v3_ablations" / "budget_100k" / "e10f_100k.csv"),
        ("100K", RESEARCH_DIR / "v3_ablations" / "budget_100k" / "e10g_100k.csv"),
        ("250K", RESEARCH_DIR / "v3_ablations" / "budget_250k" / "e7b_250k.csv"),
        ("250K", RESEARCH_DIR / "v3_ablations" / "budget_250k" / "e10f_250k.csv"),
        ("250K", RESEARCH_DIR / "v3_ablations" / "budget_250k" / "e10g_250k.csv"),
        ("500K", RESEARCH_DIR / "v3_ablations" / "budget_500k" / "e10f_500k.csv"),
        ("500K", RESEARCH_DIR / "v3_ablations" / "budget_500k" / "e10g_500k.csv"),
    ]
    rows: List[Dict[str, Any]] = []
    for budget, path in sources:
        for r in _read_csv_typed(path):
            r["budget"] = budget
            rows.append(r)
    return rows


_RESEARCH_RESULTS_CACHE: Optional[Dict[str, Any]] = None


@router.get("/research-results")
def get_research_results() -> Dict[str, Any]:
    """
    Returns persisted empirical 100K, 250K, 500K, Bottleneck N=6, and ablation results
    directly from verified artifact CSV/JSON files (cached in memory for instant response).
    """
    global _RESEARCH_RESULTS_CACHE
    if _RESEARCH_RESULTS_CACHE is not None:
        return _RESEARCH_RESULTS_CACHE
    res_file = RESEARCH_DIR / "research_results.json"
    abl_file = ROOT_DIR / "artifacts" / "ablation" / "ablation_results.json"

    comp_500k = _read_csv_typed(RESEARCH_DIR / "evaluation_500k_v3" / "comparisons_500k_final.csv")
    gen_500k = _read_csv_typed(RESEARCH_DIR / "evaluation_500k_v3" / "generalization_500k_final.csv")
    stats_500k_file = RESEARCH_DIR / "evaluation_500k_v3" / "statistical_tests_500k_final.json"
    meta_500k_file = RESEARCH_DIR / "evaluation_500k_v3" / "evaluation_results_500k_final.json"

    bn_rows = _read_csv_typed(RESEARCH_DIR / "evaluation_500k_bottleneck" / "bottleneck_stress_final.csv")
    bn_stats_file = RESEARCH_DIR / "evaluation_500k_bottleneck" / "bottleneck_stats_final.json"

    comp_250k = _read_csv_typed(RESEARCH_DIR / "evaluation_250k" / "comparisons_250k.csv")
    ml_dl_file = RESEARCH_DIR / "ml_dl_baselines" / "ml_dl_benchmark_summary.json"

    meta_500k = {}
    if meta_500k_file.exists():
        try:
            meta_500k = json.loads(meta_500k_file.read_text(encoding="utf-8")).get("meta", {})
        except Exception:
            meta_500k = {}

    payload: Dict[str, Any] = {
        "has_research_results": res_file.exists(),
        "has_ablation_results": abl_file.exists(),
        "has_500k_results": len(comp_500k) > 0,
        "has_bottleneck_results": len(bn_rows) > 0,
        "has_ml_dl_results": ml_dl_file.exists(),
        "ml_dl_baselines": json.loads(ml_dl_file.read_text(encoding="utf-8")) if ml_dl_file.exists() else None,
        "research": json.loads(res_file.read_text(encoding="utf-8")) if res_file.exists() else None,
        "ablation": json.loads(abl_file.read_text(encoding="utf-8")) if abl_file.exists() else None,
        "suite_500k": {
            "meta": meta_500k,
            "summary_12sc": _aggregate_12sc_summary(comp_500k) if comp_500k else [],
            "comparisons": comp_500k,
            "generalization": gen_500k,
            "statistical_tests": json.loads(stats_500k_file.read_text(encoding="utf-8")) if stats_500k_file.exists() else [],
        },
        "bottleneck_n6": {
            "rows": bn_rows,
            "statistical_tests": json.loads(bn_stats_file.read_text(encoding="utf-8")) if bn_stats_file.exists() else [],
        },
        "suite_250k": {
            "comparisons": comp_250k,
        },
        "progression": {
            "learning_curves": _build_learning_curves(),
            "ablations_and_budgets": _collect_v3_v4_progression(),
        },
    }
    _RESEARCH_RESULTS_CACHE = payload
    return payload


@router.get("/figures/{filename}")
def get_research_figure(filename: str):
    """Serves verified generated PNG/PDF publication figures cleanly."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid figure filename")
    fig_path = (RESEARCH_DIR / "figures" / filename).resolve()
    fig_root = (RESEARCH_DIR / "figures").resolve()
    if fig_path.parent != fig_root or not fig_path.exists():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(fig_path)


@router.get("", response_model=List[ExperimentResponse])
def list_experiments(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    status: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Returns paginated list of MARL experiments."""
    return ExperimentManager.list_experiments(db=db, skip=skip, limit=limit, status=status)


@router.get("/{experiment_id}", response_model=ExperimentDetailResponse)
def get_experiment_details(experiment_id: int, db: Session = Depends(get_db)):
    """Returns detailed metrics and evaluation stats for an experiment."""
    details = ExperimentManager.get_experiment_details(db, experiment_id)
    if not details:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return details


@router.post("/compare", response_model=ExperimentCompareResponse)
def compare_experiments(request: ExperimentCompareRequest, db: Session = Depends(get_db)):
    """Generates comparative analytics and multi-run metric curves."""
    return ExperimentManager.compare_experiments(db, request.experiment_ids)
