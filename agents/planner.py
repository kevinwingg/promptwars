"""Planner Agent: Google OR-Tools emergency unit dispatch and routing."""

from __future__ import annotations

from pathlib import Path
import json
from langchain_core.tools import tool

from agents.schemas import AgentReasoningStep, PlannerInput, PlannerOutput
from geo.osm_graph import RoadAccessibilityGraph
from planning.ortools_planner import plan_resource_deployment


def _select_depot_latlon(facilities_geojson_path: str | Path) -> tuple[float, float]:
    fc = json.loads(Path(facilities_geojson_path).read_text(encoding="utf-8"))
    for feat in fc.get("features", []):
        props = feat.get("properties", {})
        if props.get("is_depot") and props.get("facility_type") == "fire_station":
            lon, lat = feat["geometry"]["coordinates"][:2]
            return float(lat), float(lon)
    for feat in fc.get("features", []):
        if feat.get("properties", {}).get("is_depot"):
            lon, lat = feat["geometry"]["coordinates"][:2]
            return float(lat), float(lon)
    lon, lat = fc["features"][0]["geometry"]["coordinates"][:2]
    return float(lat), float(lon)


def run_planner_agent(inp: PlannerInput) -> PlannerOutput:
    """Optimize fleet routes and assignments respecting vehicle capacity & blocked roads."""
    road_graph = RoadAccessibilityGraph(inp.road_statuses)
    depot_latlon = _select_depot_latlon(inp.facilities_geojson_path)
    plan = plan_resource_deployment(
        ranked_zones=inp.ranked_zones,
        road_graph=road_graph,
        fleet_cfg=inp.fleet_cfg,
        depot_latlon=depot_latlon,
        max_route_time_min=inp.max_route_time_min,
    )

    warnings = []
    if plan["unassigned_zones"]:
        warnings.append(
            f"Unassigned zones due to capacity/time/reachability constraints: {plan['unassigned_zones']}"
        )

    reasoning = [
        AgentReasoningStep(
            agent="planner_agent",
            step="ortools_cvrp_dispatch",
            detail=(
                f"OR-Tools solver status={plan['solver_status']}; dispatched {len(plan['assignments'])} units "
                f"serving {plan['total_served']}/{plan['total_demand']} priority demand across top zones "
                f"while avoiding all blocked road segments for land units."
            ),
            confidence=0.92 if not plan["unassigned_zones"] else 0.78,
            warnings=warnings,
        )
    ]

    return PlannerOutput(
        solver_status=plan["solver_status"],
        assignments=plan["assignments"],
        unassigned_zones=plan["unassigned_zones"],
        total_demand=plan["total_demand"],
        total_served=plan["total_served"],
        reasoning=reasoning,
    )


@tool
def planner_check_capacity_tool(total_demand: int, capacities: list[int]) -> dict:
    """Verify whether total fleet capacity satisfies demand."""
    cap_sum = sum(capacities)
    return {"total_demand": total_demand, "total_capacity": cap_sum, "sufficient": cap_sum >= total_demand}
