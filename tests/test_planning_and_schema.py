"""Unit tests for priority scoring math, OR-Tools constraints, blocked-road avoidance, and GeoJSON schema."""

from __future__ import annotations

import json
from pathlib import Path
from shapely.geometry import LineString, mapping

from app.pipeline import export_detections_geojson_and_csv
from geo.camera_model import ENUConverter
from geo.osm_graph import RoadAccessibilityGraph
from planning.ortools_planner import plan_resource_deployment


def test_priority_score_math_and_weights():
    from agents.priority import priority_score_tool

    res = priority_score_tool.invoke(
        {"damage": 0.8, "population": 0.6, "vulnerable_facilities": 0.5, "accessibility": 0.4}
    )
    expected = round(0.40 * 0.8 + 0.25 * 0.6 + 0.20 * 0.5 - 0.15 * 0.4, 4)
    assert abs(res["priority_score"] - expected) < 1e-6
    assert abs(sum(res["contributions"].values()) - res["priority_score"]) < 1e-6


def test_ortools_respects_capacity_and_avoids_blocked_roads():
    enu = ENUConverter(ref_lat=29.7604, ref_lon=-95.3698, ref_alt=0.0)

    def pt(e, n):
        lat, lon, _ = enu.enu_to_lla(e, n, 0.0)
        return (lon, lat)

    # Depot at (0,0); Zone A at (200,0); Zone B at (0,200); Zone C isolated by water at (400,400)
    # Direct edge Depot->ZoneA is BLOCKED; detour Depot->Mid(100,-200)->ZoneA is CLEAR.
    roads = [
        {
            "properties": {"segment_id": "R-BLOCKED", "length_m": 200.0, "speed_limit_kmh": 40.0, "status": "blocked"},
            "geometry": mapping(LineString([pt(0, 0), pt(200, 0)])),
        },
        {
            "properties": {"segment_id": "R-DETOUR-1", "length_m": 225.0, "speed_limit_kmh": 40.0, "status": "clear"},
            "geometry": mapping(LineString([pt(0, 0), pt(100, -200)])),
        },
        {
            "properties": {"segment_id": "R-DETOUR-2", "length_m": 225.0, "speed_limit_kmh": 40.0, "status": "clear"},
            "geometry": mapping(LineString([pt(100, -200), pt(200, 0)])),
        },
        {
            "properties": {"segment_id": "R-NORTH", "length_m": 200.0, "speed_limit_kmh": 40.0, "status": "clear"},
            "geometry": mapping(LineString([pt(0, 0), pt(0, 200)])),
        },
        {
            "properties": {"segment_id": "R-FLOOD-ISOLATED", "length_m": 300.0, "speed_limit_kmh": 40.0, "status": "blocked"},
            "geometry": mapping(LineString([pt(200, 0), pt(400, 400)])),
        },
    ]
    graph = RoadAccessibilityGraph(roads)
    d_lat, d_lon, _ = enu.enu_to_lla(0, 0, 0)
    za_lat, za_lon, _ = enu.enu_to_lla(200, 0, 0)
    zb_lat, zb_lon, _ = enu.enu_to_lla(0, 200, 0)
    zc_lat, zc_lon, _ = enu.enu_to_lla(400, 400, 0)

    ranked_zones = [
        {"zone_id": "Z-ISOLATED", "rank": 1, "priority_score": 0.90, "demand_people": 6, "centroid_lat": zc_lat, "centroid_lon": zc_lon, "land_reachable": False, "water_required": True},
        {"zone_id": "Z-A", "rank": 2, "priority_score": 0.75, "demand_people": 7, "centroid_lat": za_lat, "centroid_lon": za_lon, "land_reachable": True, "water_required": False},
        {"zone_id": "Z-B", "rank": 3, "priority_score": 0.60, "demand_people": 7, "centroid_lat": zb_lat, "centroid_lon": zb_lon, "land_reachable": True, "water_required": False},
    ]
    fleet = [
        {"unit_id": "TRUCK-1", "unit_type": "rescue_team", "capacity": 8, "water_capable": False},
        {"unit_id": "TRUCK-2", "unit_type": "supply_truck", "capacity": 8, "water_capable": False},
        {"unit_id": "BOAT-1", "unit_type": "boat", "capacity": 8, "water_capable": True},
    ]

    plan = plan_resource_deployment(ranked_zones, graph, fleet, (d_lat, d_lon), max_route_time_min=120)
    assert plan["solver_status"] == "optimal_or_feasible"

    for a in plan["assignments"]:
        # Capacity strictly respected
        assert a["load_assigned"] <= a["capacity"]
        # Land units never use blocked segment and never visit land-unreachable Z-ISOLATED
        if not a["water_capable"]:
            assert "R-BLOCKED" not in a["segment_ids"]
            assert all(s["zone_id"] != "Z-ISOLATED" for s in a["stops"])
            if any(s["zone_id"] == "Z-A" for s in a["stops"]):
                assert "R-DETOUR-1" in a["segment_ids"]
                assert "R-DETOUR-2" in a["segment_ids"]


def test_geojson_and_csv_schema_validation(tmp_path: Path):
    sample_records = [
        {
            "object_class": "person",
            "bbox": [100.0, 200.0, 120.0, 240.0],
            "confidence": 0.87,
            "track_id": 1,
            "latitude": 29.7605,
            "longitude": -95.3697,
            "timestamp": "2026-12-01T09:00:00Z",
            "frame_index": 0,
            "damage_level": "major-damage",
            "position_uncertainty_m": 2.4,
            "source": "yolov8",
        },
        {
            "object_class": "boat",
            "bbox": [300.0, 150.0, 360.0, 210.0],
            "confidence": 0.91,
            "track_id": 2,
            "latitude": 29.7610,
            "longitude": -95.3680,
            "timestamp": "2026-12-01T09:00:01Z",
            "frame_index": 10,
            "damage_level": "n/a",
            "position_uncertainty_m": 3.1,
            "source": "yolov8",
        },
    ]
    gj_path, csv_path = export_detections_geojson_and_csv(
        sample_records, tmp_path / "det.geojson", tmp_path / "det.csv"
    )
    data = json.loads(gj_path.read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == 2
    required_props = {"object_class", "bbox", "confidence", "track_id", "latitude", "longitude", "timestamp", "frame_index", "damage_level"}
    for feat in data["features"]:
        assert feat["type"] == "Feature"
        assert feat["geometry"]["type"] == "Point"
        assert len(feat["geometry"]["coordinates"]) == 2
        assert required_props.issubset(set(feat["properties"].keys()))
        assert len(feat["properties"]["bbox"]) == 4
    assert csv_path.exists()
