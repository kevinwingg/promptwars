"""FastAPI REST backend for DisasterIQ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from app.pipeline import run_pipeline
from config_loader import load_config, resolve_path
from evaluation.georef_eval import run_georef_evaluation


app = FastAPI(title="DisasterIQ API", version="0.1.0")


class RunRequest(BaseModel):
    w1_damage: Optional[float] = None
    w2_population: Optional[float] = None
    w3_facilities: Optional[float] = None
    w4_accessibility: Optional[float] = None


def _out_dir() -> Path:
    cfg = load_config()
    p = resolve_path(cfg, cfg["project"]["outputs_dir"])
    assert p is not None
    return p


@app.get("/health")
def health():
    return {"status": "ok", "service": "DisasterIQ"}


@app.post("/run")
def trigger_run(req: RunRequest):
    overrides: Dict[str, float] = {}
    if req.w1_damage is not None:
        overrides["w1_damage"] = req.w1_damage
    if req.w2_population is not None:
        overrides["w2_population"] = req.w2_population
    if req.w3_facilities is not None:
        overrides["w3_facilities"] = req.w3_facilities
    if req.w4_accessibility is not None:
        overrides["w4_accessibility"] = req.w4_accessibility
    summary = run_pipeline(weight_overrides=overrides or None)
    return {
        "status": "completed",
        "executive_summary": summary["executive_summary"],
        "llm_mode_used": summary["llm_mode_used"],
        "top_zone": summary["ranked_zones"][0]["zone_id"] if summary["ranked_zones"] else None,
        "total_served": summary["total_served"],
    }


@app.get("/summary")
def get_summary():
    p = _out_dir() / "pipeline_summary.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Pipeline summary not generated yet. POST /run first.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/detections")
def get_detections():
    p = _out_dir() / "detections.geojson"
    if not p.exists():
        raise HTTPException(status_code=404, detail="detections.geojson not found.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/zones")
def get_zones():
    p = _out_dir() / "pipeline_summary.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Run pipeline first.")
    return json.loads(p.read_text(encoding="utf-8")).get("ranked_zones", [])


@app.get("/plan")
def get_plan():
    p = _out_dir() / "pipeline_summary.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Run pipeline first.")
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "solver_status": data.get("solver_status"),
        "assignments": data.get("assignments", []),
        "explanations": data.get("explanations", []),
    }


@app.get("/georef-eval")
def get_georef_eval(recompute: bool = False):
    p = _out_dir() / "georef_eval_metrics.json"
    if recompute or not p.exists():
        return run_georef_evaluation()
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/map", response_class=HTMLResponse)
def get_map():
    p = _out_dir() / "map.html"
    if not p.exists():
        raise HTTPException(status_code=404, detail="map.html not found.")
    return HTMLResponse(content=p.read_text(encoding="utf-8"))


@app.get("/report")
def get_report():
    p = _out_dir() / "report.pdf"
    if not p.exists():
        raise HTTPException(status_code=404, detail="report.pdf not found.")
    return FileResponse(str(p), media_type="application/pdf", filename="disasteriq_report.pdf")


@app.get("/video/annotated")
def get_annotated_video():
    p = _out_dir() / "annotated_uav.mp4"
    if not p.exists():
        raise HTTPException(status_code=404, detail="annotated_uav.mp4 not found.")
    return FileResponse(str(p), media_type="video/mp4", filename="annotated_uav.mp4")


@app.get("/video/raw")
def get_raw_video():
    cfg = load_config()
    p = resolve_path(cfg, cfg["data"]["uav_video"])
    if p is None or not p.exists():
        raise HTTPException(status_code=404, detail="uav_sample.mp4 not found.")
    return FileResponse(str(p), media_type="video/mp4", filename=p.name)
