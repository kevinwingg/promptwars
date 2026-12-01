"""Integration test verifying SAR Otsu flood detection, damage assessment, and FastAPI routes."""

from __future__ import annotations

import json
from pathlib import Path

from app.api import app, get_detections, get_plan, get_zones, health
from models.flood import classify_road_flood_status, detect_flood_from_sar
from scripts.generate_sample_data import generate_all


def test_sar_flood_and_road_classification(tmp_path: Path):
    data_dir = generate_all()
    flood_res = detect_flood_from_sar(data_dir / "sar_vv.tif")
    assert -22.0 < flood_res.threshold_db < -8.0
    assert 0.05 < flood_res.flooded_fraction < 0.65
    assert len(flood_res.flood_polygons_geojson["features"]) >= 1

    roads = classify_road_flood_status(data_dir / "roads.geojson", flood_res)
    statuses = {r["properties"]["status"] for r in roads}
    assert "clear" in statuses
    assert ("blocked" in statuses) or ("flooded" in statuses)


def test_fastapi_routes_and_schemas():
    assert health() == {"status": "ok", "service": "DisasterIQ"}
    route_paths = {r.path for r in app.routes}
    for expected in ("/health", "/run", "/summary", "/detections", "/zones", "/plan", "/georef-eval", "/map", "/report"):
        assert expected in route_paths

    gj = get_detections()
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) > 0
    zones = get_zones()
    assert len(zones) > 0
    plan = get_plan()
    assert len(plan["assignments"]) > 0
