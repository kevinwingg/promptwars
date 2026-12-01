"""Geo Agent: georeferences UAV detections, runs Kalman smoothing, and executes spatial queries."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import json
from langchain_core.tools import tool
from shapely.geometry import Point, shape

from agents.schemas import AgentReasoningStep, GeoInput, GeoOutput
from geo.camera_model import CameraIntrinsics
from geo.georeference import Georeferencer, load_telemetry
from geo.kalman import deduplicate_georeferenced_objects
from geo.osm_graph import RoadAccessibilityGraph, haversine_m


def _attach_nearest_building_damage(det: dict, buildings: List[dict]) -> str:
    """Associate a UAV building/person detection with nearest satellite building damage label."""
    if det.get("object_class") not in ("building", "person"):
        return "n/a"
    lat, lon = float(det["latitude"]), float(det["longitude"])
    best_dmg = "n/a"
    best_d = 45.0
    for b in buildings:
        d = haversine_m(lat, lon, float(b["center_lat"]), float(b["center_lon"]))
        if d < best_d:
            best_d = d
            best_dmg = str(b["damage_level"])
    return best_dmg


def run_geo_agent(inp: GeoInput) -> GeoOutput:
    """Georeference detections to WGS84, smooth via Kalman, deduplicate, and run spatial queries."""
    telem_map = load_telemetry(inp.telemetry_path)
    if not telem_map:
        raise ValueError(f"No telemetry frames loaded from {inp.telemetry_path}")

    first_t = next(iter(telem_map.values()))
    intrinsics = CameraIntrinsics.from_config(inp.camera_cfg)
    georef = Georeferencer(
        intrinsics=intrinsics,
        ref_lat=first_t.lat,
        ref_lon=first_t.lon,
        ref_alt=0.0,
        kalman_process_noise=inp.kalman_process_noise,
        kalman_measurement_noise=inp.kalman_measurement_noise,
    )

    frame_georef: List[dict] = []
    for det in inp.detections:
        f_idx = int(det["frame_index"])
        telem = telem_map.get(f_idx)
        if telem is None:
            continue
        g = georef.georeference_detection(det, telem, apply_kalman=True)
        if g is None:
            continue
        g["damage_level"] = _attach_nearest_building_damage(g, inp.buildings_assessed)
        frame_georef.append(g)

    dedup = deduplicate_georeferenced_objects(
        frame_georef, distance_threshold_m=inp.dedup_distance_m
    )

    fac_fc = json.loads(Path(inp.facilities_geojson_path).read_text(encoding="utf-8"))
    facilities = fac_fc.get("features", [])
    road_graph = RoadAccessibilityGraph(inp.road_statuses)

    # Spatial queries summary
    blocked_roads = [r["properties"]["segment_id"] for r in inp.road_statuses if r["properties"]["status"] == "blocked"]
    flooded_roads = [r["properties"]["segment_id"] for r in inp.road_statuses if r["properties"]["status"] == "flooded"]
    stranded_persons = [d for d in dedup if d["object_class"] == "person"]

    person_hospital_distances = []
    for p in stranded_persons:
        nh = road_graph.nearest_facility(
            p["latitude"], p["longitude"], facilities, facility_type="hospital", water_capable=False
        )
        person_hospital_distances.append(
            {
                "track_id": p["track_id"],
                "lat": p["latitude"],
                "lon": p["longitude"],
                "nearest_hospital": nh.get("name"),
                "land_reachable": nh.get("reachable"),
                "euclidean_m": nh.get("euclidean_m"),
                "road_distance_m": nh.get("road_distance_m"),
            }
        )

    high_unc = sum(1 for d in dedup if float(d.get("position_uncertainty_m", 0.0)) > 10.0)
    warnings = []
    if high_unc > 0:
        warnings.append(f"{high_unc} deduplicated objects have estimated position uncertainty > 10 m.")

    spatial_queries = {
        "blocked_road_segments": blocked_roads,
        "flooded_road_segments": flooded_roads,
        "person_hospital_queries": person_hospital_distances,
        "unique_objects_count": len(dedup),
    }

    reasoning = [
        AgentReasoningStep(
            agent="geo_agent",
            step="georeference_and_spatial_queries",
            detail=(
                f"Georeferenced {len(frame_georef)} frame detections -> merged via per-track Kalman & "
                f"spatial deduplication ({inp.dedup_distance_m} m) into {len(dedup)} unique physical objects. "
                f"Identified {len(blocked_roads)} blocked roads, {len(flooded_roads)} flooded roads, "
                f"and computed hospital accessibility for {len(stranded_persons)} detected persons."
            ),
            confidence=0.88 if high_unc == 0 else 0.72,
            warnings=warnings,
        )
    ]

    return GeoOutput(
        georeferenced_frame_detections=frame_georef,
        deduplicated_objects=dedup,
        spatial_queries=spatial_queries,
        high_uncertainty_count=high_unc,
        reasoning=reasoning,
    )


@tool
def geo_spatial_query_tool(lat: float, lon: float, facilities_geojson_path: str, roads_geojson_path: str) -> dict:
    """Compute Euclidean distance to nearest hospital and shelter for a WGS84 coordinate."""
    fac_fc = json.loads(Path(facilities_geojson_path).read_text(encoding="utf-8"))
    best = None
    for f in fac_fc.get("features", []):
        if f["properties"].get("facility_type") == "hospital":
            flon, flat = f["geometry"]["coordinates"][:2]
            d = haversine_m(lat, lon, flat, flon)
            if best is None or d < best["distance_m"]:
                best = {"hospital": f["properties"]["name"], "distance_m": round(d, 1)}
    return best or {}
