"""Priority Agent: transparent multi-factor grid scoring."""

from __future__ import annotations

from langchain_core.tools import tool

from agents.schemas import AgentReasoningStep, PriorityInput, PriorityOutput
from geo.osm_graph import RoadAccessibilityGraph
from planning.scoring import compute_priority_zones


def run_priority_agent(inp: PriorityInput) -> PriorityOutput:
    """Score and rank grid cells using configurable damage/population/facility/accessibility weights."""
    road_graph = RoadAccessibilityGraph(inp.road_statuses)
    ranked = compute_priority_zones(
        buildings_assessed=inp.buildings_assessed,
        road_statuses=inp.road_statuses,
        flood_polygons_geojson=inp.flood_polygons_geojson,
        detections_dedup=inp.deduplicated_objects,
        population_raster_path=inp.population_raster_path,
        facilities_geojson_path=inp.facilities_geojson_path,
        road_graph=road_graph,
        weights=inp.weights,
        grid_size_m=inp.grid_size_m,
    )

    top = ranked[0] if ranked else None
    top_id = top["zone_id"] if top else None
    warnings = []
    water_only = sum(1 for z in ranked[:5] if not z["land_reachable"])
    if water_only > 0:
        warnings.append(f"{water_only} of the top-5 priority zones are unreachable by standard land vehicles.")

    reasoning = [
        AgentReasoningStep(
            agent="priority_agent",
            step="score_and_rank_zones",
            detail=(
                f"Ranked {len(ranked)} grid cells using Priority = w1*damage + w2*pop + w3*vuln - w4*access. "
                + (
                    f"Top zone {top_id} scored {top['priority_score']:.3f} "
                    f"(contributions={top['factor_contributions']}, land_reachable={top['land_reachable']})."
                    if top
                    else "No zones scored."
                )
            ),
            confidence=0.90,
            warnings=warnings,
        )
    ]

    return PriorityOutput(ranked_zones=ranked, top_zone_id=top_id, reasoning=reasoning)


@tool
def priority_score_tool(damage: float, population: float, vulnerable_facilities: float, accessibility: float) -> dict:
    """Compute DisasterIQ priority score with default weights for given normalized [0,1] factors."""
    w1, w2, w3, w4 = 0.40, 0.25, 0.20, 0.15
    score = round(w1 * damage + w2 * population + w3 * vulnerable_facilities - w4 * accessibility, 4)
    return {
        "priority_score": score,
        "contributions": {
            "w1_damage": round(w1 * damage, 4),
            "w2_population_exposed": round(w2 * population, 4),
            "w3_vulnerable_facilities": round(w3 * vulnerable_facilities, 4),
            "minus_w4_accessibility": round(-w4 * accessibility, 4),
        },
    }
