"""Damage Agent: pre/post satellite damage classification & SAR flood road blocking."""

from __future__ import annotations

from collections import Counter
from langchain_core.tools import tool

from agents.schemas import AgentReasoningStep, DamageInput, DamageOutput
from models.damage import DamageAssessor
from models.flood import classify_road_flood_status, detect_flood_from_sar


def run_damage_agent(inp: DamageInput) -> DamageOutput:
    """Classify building damage (pre->t1->t2) and SAR flood extent/road blocks."""
    assessor = DamageAssessor(
        weights_path=inp.weights_path,
        use_heuristic_fallback=inp.use_heuristic_fallback,
    )
    buildings_assessed = assessor.assess_buildings(
        pre_sat_path=inp.pre_sat_path,
        post_sat_path=inp.post_sat_t2_path,
        buildings_geojson_path=inp.buildings_geojson_path,
        post_sat_t1_path=inp.post_sat_t1_path,
    )

    flood_res = detect_flood_from_sar(
        sar_path=inp.sar_vv_path,
        otsu_bias_db=inp.otsu_bias_db,
        min_flood_area_px=inp.min_flood_area_px,
    )
    road_statuses = classify_road_flood_status(
        roads_geojson_path=inp.roads_geojson_path,
        flood_result=flood_res,
    )

    bld_counts = dict(Counter(b["damage_level"] for b in buildings_assessed))
    road_counts = dict(Counter(r["properties"]["status"] for r in road_statuses))
    escalations = sum(1 for b in buildings_assessed if b.get("temporal_escalated"))

    warnings = []
    if assessor.mode == "heuristic_fallback":
        warnings.append(
            "Damage classification used the clearly-labelled spectral/structural heuristic fallback "
            "(no pretrained xBD SiameseUNet checkpoint loaded)."
        )

    reasoning = [
        AgentReasoningStep(
            agent="damage_agent",
            step="assess_satellite_and_sar",
            detail=(
                f"Assessed {len(buildings_assessed)} buildings via {assessor.mode}: {bld_counts} "
                f"({escalations} escalated from t1->t2). SAR Otsu threshold={flood_res.threshold_db} dB "
                f"flagged {flood_res.flooded_fraction*100:.1f}% inundated; road statuses: {road_counts}."
            ),
            confidence=round(
                sum(b["confidence"] for b in buildings_assessed) / max(1, len(buildings_assessed)),
                3,
            ),
            warnings=warnings,
        )
    ]

    return DamageOutput(
        damage_model_mode=assessor.mode,
        sar_otsu_threshold_db=flood_res.threshold_db,
        flooded_fraction=flood_res.flooded_fraction,
        building_damage_counts=bld_counts,
        temporal_escalations=escalations,
        road_status_counts=road_counts,
        buildings_assessed=buildings_assessed,
        road_statuses=road_statuses,
        flood_polygons_geojson=flood_res.flood_polygons_geojson,
        reasoning=reasoning,
    )


@tool
def damage_assess_tool(
    pre_sat_path: str,
    post_sat_t2_path: str,
    sar_vv_path: str,
    buildings_geojson_path: str,
    roads_geojson_path: str,
) -> dict:
    """Run satellite building damage assessment and SAR Otsu flood segmentation."""
    out = run_damage_agent(
        DamageInput(
            pre_sat_path=pre_sat_path,
            post_sat_t2_path=post_sat_t2_path,
            sar_vv_path=sar_vv_path,
            buildings_geojson_path=buildings_geojson_path,
            roads_geojson_path=roads_geojson_path,
        )
    )
    return {
        "damage_model_mode": out.damage_model_mode,
        "sar_otsu_threshold_db": out.sar_otsu_threshold_db,
        "flooded_fraction": out.flooded_fraction,
        "building_damage_counts": out.building_damage_counts,
        "road_status_counts": out.road_status_counts,
    }
