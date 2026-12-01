"""Transparent grid-cell priority scoring for DisasterIQ.

Formula:
    Priority = w1*damage + w2*population_exposed + w3*vulnerable_facilities - w4*accessibility
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import json
import math

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from shapely.geometry import Polygon, Point, shape, mapping

from geo.camera_model import ENUConverter
from geo.osm_graph import RoadAccessibilityGraph


def compute_priority_zones(
    buildings_assessed: List[dict],
    road_statuses: List[dict],
    flood_polygons_geojson: dict,
    detections_dedup: List[dict],
    population_raster_path: str | Path,
    facilities_geojson_path: str | Path,
    road_graph: RoadAccessibilityGraph,
    weights: Dict[str, float],
    grid_size_m: float = 300.0,
    ref_lat: float = 29.7604,
    ref_lon: float = -95.3698,
    aoi_half_m: float = 600.0,
) -> List[dict]:
    """Compute per-grid-cell priority scores with exact per-factor contribution breakdown."""
    enu = ENUConverter(ref_lat=ref_lat, ref_lon=ref_lon, ref_alt=0.0)
    fac_fc = json.loads(Path(facilities_geojson_path).read_text(encoding="utf-8"))
    facilities = fac_fc.get("features", [])
    depots_hospitals = [
        f for f in facilities
        if f.get("properties", {}).get("facility_type") in ("hospital", "fire_station")
    ]
    flood_polys = [shape(f["geometry"]) for f in flood_polygons_geojson.get("features", [])]

    w1 = float(weights.get("w1_damage", 0.40))
    w2 = float(weights.get("w2_population", 0.25))
    w3 = float(weights.get("w3_facilities", 0.20))
    w4 = float(weights.get("w4_accessibility", 0.15))

    step = float(grid_size_m)
    edges_e = np.arange(-aoi_half_m, aoi_half_m + 1e-6, step)
    edges_n = np.arange(-aoi_half_m, aoi_half_m + 1e-6, step)

    raw_cells: List[dict] = []
    with rasterio.open(population_raster_path) as pop_src:
        zone_idx = 1
        for i in range(len(edges_e) - 1):
            for j in range(len(edges_n) - 1):
                e0, e1 = float(edges_e[i]), float(edges_e[i + 1])
                n0, n1 = float(edges_n[j]), float(edges_n[j + 1])
                corners_enu = [(e0, n0), (e1, n0), (e1, n1), (e0, n1), (e0, n0)]
                corners_wgs = []
                for ex, ny in corners_enu:
                    lat, lon, _ = enu.enu_to_lla(ex, ny, 0.0)
                    corners_wgs.append((lon, lat))
                cell_poly = Polygon(corners_wgs)
                clat, clon, _ = enu.enu_to_lla(0.5 * (e0 + e1), 0.5 * (n0 + n1), 0.0)

                # 1. Damage raw metric: building severities + blocked roads + flooded area
                bld_scores = [
                    float(b["severity_score"])
                    for b in buildings_assessed
                    if cell_poly.intersects(shape(b["geometry"]))
                ]
                avg_bld_dmg = float(np.mean(bld_scores)) if bld_scores else 0.0

                road_dmg_vals = []
                for rs in road_statuses:
                    if cell_poly.intersects(shape(rs["geometry"])):
                        st = rs["properties"]["status"]
                        road_dmg_vals.append(1.0 if st == "blocked" else (0.5 if st == "flooded" else 0.0))
                avg_road_dmg = float(np.mean(road_dmg_vals)) if road_dmg_vals else 0.0

                flood_inter_area = sum(
                    cell_poly.intersection(fp).area for fp in flood_polys if cell_poly.intersects(fp)
                )
                flood_frac = min(1.0, flood_inter_area / max(1e-12, cell_poly.area))
                raw_damage = min(1.0, 0.55 * avg_bld_dmg + 0.25 * avg_road_dmg + 0.20 * flood_frac)

                # 2. Population exposed from raster
                win = from_bounds(*cell_poly.bounds, transform=pop_src.transform)
                pop_arr = pop_src.read(1, window=win, boundless=True, fill_value=0.0)
                pop_sum = float(np.sum(np.maximum(0.0, pop_arr)))
                # Exposure weighted by hazard intensity (higher if flooded or damaged)
                exposed_pop = pop_sum * (0.25 + 0.75 * max(raw_damage, flood_frac))

                # 3. Vulnerable facilities + stranded person/boat detections inside cell
                fac_score = 0.0
                fac_names: List[str] = []
                for fac in facilities:
                    pt = shape(fac["geometry"])
                    if cell_poly.contains(pt) or cell_poly.buffer(0.0005).contains(pt):
                        fac_score += float(fac["properties"].get("vulnerability_weight", 0.7))
                        fac_names.append(str(fac["properties"].get("name", fac["properties"].get("facility_id"))))

                det_in_cell = [
                    d for d in detections_dedup
                    if cell_poly.contains(Point(float(d["longitude"]), float(d["latitude"])))
                ]
                persons_detected = sum(1 for d in det_in_cell if d["object_class"] == "person")
                boats_detected = sum(1 for d in det_in_cell if d["object_class"] == "boat")
                vehicles_detected = sum(1 for d in det_in_cell if d["object_class"] in ("car", "truck", "bus"))
                raw_vuln = fac_score + 0.45 * persons_detected + 0.20 * vehicles_detected

                # 4. Accessibility score & land reachability
                acc_score, land_reachable = road_graph.compute_accessibility_score(
                    clat, clon, depots_hospitals, zone_flood_fraction=flood_frac
                )
                nearest_hosp = road_graph.nearest_facility(
                    clat, clon, depots_hospitals, facility_type="hospital", water_capable=not land_reachable
                )

                # Demand in rescue-batch units (capped cleanly so OR-Tools can route multiple stops per unit)
                demand_people = max(1, min(8, int(round(exposed_pop / 500.0)) + persons_detected))

                raw_cells.append(
                    {
                        "zone_id": f"Z-{zone_idx:02d}",
                        "grid_row": j,
                        "grid_col": i,
                        "centroid_lat": round(clat, 7),
                        "centroid_lon": round(clon, 7),
                        "polygon_geojson": mapping(cell_poly),
                        "raw_damage": round(raw_damage, 4),
                        "raw_population_sum": round(pop_sum, 1),
                        "raw_population_exposed": round(exposed_pop, 1),
                        "raw_vulnerable_score": round(raw_vuln, 4),
                        "accessibility_norm": round(acc_score, 4),
                        "flood_fraction": round(flood_frac, 4),
                        "land_reachable": land_reachable,
                        "water_required": (not land_reachable) or (flood_frac >= 0.30) or (boats_detected > 0),
                        "demand_people": demand_people,
                        "buildings_count": len(bld_scores),
                        "persons_detected": persons_detected,
                        "vehicles_detected": vehicles_detected,
                        "boats_detected": boats_detected,
                        "facilities_nearby": fac_names,
                        "nearest_hospital": nearest_hosp,
                    }
                )
                zone_idx += 1

    # Normalize population & vulnerability factors cleanly to [0, 1] across AOI
    max_pop = max([c["raw_population_exposed"] for c in raw_cells] + [1.0])
    max_vuln = max([c["raw_vulnerable_score"] for c in raw_cells] + [1.0])

    scored: List[dict] = []
    for c in raw_cells:
        f_dmg = round(float(c["raw_damage"]), 4)
        f_pop = round(float(c["raw_population_exposed"] / max_pop), 4)
        f_vul = round(float(c["raw_vulnerable_score"] / max_vuln), 4)
        f_acc = round(float(c["accessibility_norm"]), 4)

        c_dmg = round(w1 * f_dmg, 4)
        c_pop = round(w2 * f_pop, 4)
        c_vul = round(w3 * f_vul, 4)
        c_acc = round(-w4 * f_acc, 4)

        priority = round(c_dmg + c_pop + c_vul + c_acc, 4)

        c["factors_normalized"] = {
            "damage": f_dmg,
            "population_exposed": f_pop,
            "vulnerable_facilities": f_vul,
            "accessibility": f_acc,
        }
        c["factor_contributions"] = {
            "w1_damage": c_dmg,
            "w2_population_exposed": c_pop,
            "w3_vulnerable_facilities": c_vul,
            "minus_w4_accessibility": c_acc,
        }
        c["weights"] = {
            "w1_damage": w1,
            "w2_population": w2,
            "w3_facilities": w3,
            "w4_accessibility": w4,
        }
        c["priority_score"] = priority
        scored.append(c)

    scored.sort(key=lambda z: z["priority_score"], reverse=True)
    for rank, z in enumerate(scored, start=1):
        z["rank"] = rank

    return scored
