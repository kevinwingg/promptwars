"""Google OR-Tools emergency resource assignment & capacitated vehicle routing."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import json
from pathlib import Path

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from geo.osm_graph import RoadAccessibilityGraph


def plan_resource_deployment(
    ranked_zones: List[dict],
    road_graph: RoadAccessibilityGraph,
    fleet_cfg: List[dict],
    depot_latlon: Tuple[float, float],
    max_route_time_min: int = 180,
    top_k_zones: int = 8,
    service_time_min: int = 10,
) -> dict:
    """Assign emergency units to top-priority zones via OR-Tools CVRP avoiding blocked roads.

    Key guarantees:
    - Respects each unit's integer passenger/supply capacity.
    - Land vehicles (water_capable=False) never route through blocked/flooded edges and
      cannot directly serve zones marked land_reachable=False (unless water_capable=True).
    - Respects per-unit max_route_time_min.
    """
    selected_zones = [z for z in ranked_zones[:top_k_zones] if z["demand_people"] > 0]
    if not selected_zones or not fleet_cfg:
        return {
            "solver_status": "no_demand",
            "assignments": [],
            "unassigned_zones": [],
            "total_demand": 0,
            "total_served": 0,
        }

    # Nodes: 0 = depot, 1..N = selected_zones
    locations: List[Tuple[float, float]] = [depot_latlon] + [
        (float(z["centroid_lat"]), float(z["centroid_lon"])) for z in selected_zones
    ]
    demands = [0] + [int(z["demand_people"]) for z in selected_zones]

    num_nodes = len(locations)
    num_vehicles = len(fleet_cfg)

    # Precompute shortest-path time matrices (in integer 0.1-minute units) for land and boat
    SCALE = 10  # 1 unit = 0.1 min
    INF_TIME = 999999

    land_matrix = [[INF_TIME] * num_nodes for _ in range(num_nodes)]
    boat_matrix = [[INF_TIME] * num_nodes for _ in range(num_nodes)]
    land_routes: Dict[Tuple[int, int], dict] = {}
    boat_routes: Dict[Tuple[int, int], dict] = {}

    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                land_matrix[i][j] = 0
                boat_matrix[i][j] = 0
                continue
            r_land = road_graph.shortest_path(locations[i], locations[j], water_capable=False)
            if r_land.reachable and (j == 0 or selected_zones[j - 1]["land_reachable"]) and (i == 0 or selected_zones[i - 1]["land_reachable"]):
                land_matrix[i][j] = max(1, int(round(r_land.travel_time_min * SCALE)))
                land_routes[(i, j)] = {
                    "distance_m": r_land.distance_m,
                    "travel_time_min": r_land.travel_time_min,
                    "waypoints_latlon": r_land.waypoints_latlon,
                    "segment_ids": r_land.segment_ids,
                    "uses_flooded_segment": r_land.uses_flooded_segment,
                }

            r_boat = road_graph.shortest_path(locations[i], locations[j], water_capable=True)
            if r_boat.reachable:
                boat_matrix[i][j] = max(1, int(round(r_boat.travel_time_min * SCALE)))
                boat_routes[(i, j)] = {
                    "distance_m": r_boat.distance_m,
                    "travel_time_min": r_boat.travel_time_min,
                    "waypoints_latlon": r_boat.waypoints_latlon,
                    "segment_ids": r_boat.segment_ids,
                    "uses_flooded_segment": r_boat.uses_flooded_segment,
                }

    manager = pywrapcp.RoutingIndexManager(num_nodes, num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    vehicle_capacities = [int(u["capacity"]) for u in fleet_cfg]

    # Per-vehicle transit callbacks so land units avoid blocked roads & unreachable zones
    transit_cb_indices: List[int] = []
    for v_idx, unit in enumerate(fleet_cfg):
        is_boat = bool(unit.get("water_capable", False))
        mat = boat_matrix if is_boat else land_matrix

        def make_cb(m: List[List[int]], svc: int):
            def cb(from_index: int, to_index: int) -> int:
                fn = manager.IndexToNode(from_index)
                tn = manager.IndexToNode(to_index)
                svc_t = svc * SCALE if tn != 0 else 0
                return m[fn][tn] + svc_t
            return cb

        cb_idx = routing.RegisterTransitCallback(make_cb(mat, service_time_min))
        routing.SetArcCostEvaluatorOfVehicle(cb_idx, v_idx)
        transit_cb_indices.append(cb_idx)

    # Time dimension per vehicle (using max across callbacks via vehicle-specific upper bound)
    # OR-Tools AddDimensionWithVehicleTransits enforces per-vehicle travel+service times
    routing.AddDimensionWithVehicleTransits(
        transit_cb_indices,
        0,
        int(max_route_time_min * SCALE),
        True,
        "Time",
    )

    # Capacity dimension
    def demand_cb(from_index: int) -> int:
        return demands[manager.IndexToNode(from_index)]

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(
        demand_cb_idx,
        0,
        vehicle_capacities,
        True,
        "Capacity",
    )

    # Restrict land vehicles from visiting land-unreachable zones; prioritize high-rank zones via disjunction penalties
    land_vehicle_indices = [i for i, u in enumerate(fleet_cfg) if not u.get("water_capable", False)]
    boat_vehicle_indices = [i for i, u in enumerate(fleet_cfg) if u.get("water_capable", False)]

    for z_idx, z in enumerate(selected_zones, start=1):
        routing_idx = manager.NodeToIndex(z_idx)
        # Higher rank -> much higher penalty for dropping
        drop_penalty = int(200000 / max(1, z["rank"]))
        routing.AddDisjunction([routing_idx], drop_penalty)
        if not z["land_reachable"] and boat_vehicle_indices:
            routing.VehicleVar(routing_idx).SetValues([-1] + [int(v) for v in boat_vehicle_indices])
        elif z["water_required"] and boat_vehicle_indices and not z["land_reachable"]:
            routing.VehicleVar(routing_idx).SetValues([-1] + [int(v) for v in boat_vehicle_indices])

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_params.time_limit.FromMilliseconds(350)

    solution = routing.SolveWithParameters(search_params)

    if not solution:
        return {
            "solver_status": "no_solution",
            "assignments": [],
            "unassigned_zones": [z["zone_id"] for z in selected_zones],
            "total_demand": sum(demands),
            "total_served": 0,
        }

    assignments: List[dict] = []
    visited_zone_ids = set()
    total_served = 0

    for v_idx, unit in enumerate(fleet_cfg):
        is_boat = bool(unit.get("water_capable", False))
        route_lookup = boat_routes if is_boat else land_routes

        index = routing.Start(v_idx)
        stops: List[dict] = []
        legs: List[dict] = []
        route_load = 0
        route_time_min = 0.0
        route_dist_m = 0.0
        prev_node = 0

        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            if node != 0:
                z = selected_zones[node - 1]
                visited_zone_ids.add(z["zone_id"])
                route_load += demands[node]
                leg = route_lookup.get((prev_node, node))
                if leg:
                    route_dist_m += leg["distance_m"]
                    route_time_min += leg["travel_time_min"] + service_time_min
                    legs.append(leg)
                stops.append(
                    {
                        "zone_id": z["zone_id"],
                        "rank": z["rank"],
                        "priority_score": z["priority_score"],
                        "demand_served": demands[node],
                        "centroid_lat": z["centroid_lat"],
                        "centroid_lon": z["centroid_lon"],
                        "land_reachable": z["land_reachable"],
                    }
                )
                prev_node = node
            index = solution.Value(routing.NextVar(index))

        if stops:
            # Return leg to depot
            return_leg = route_lookup.get((prev_node, 0))
            if return_leg:
                route_dist_m += return_leg["distance_m"]
                route_time_min += return_leg["travel_time_min"]
                legs.append(return_leg)

            total_served += route_load
            # Flatten full polyline
            full_polyline: List[Tuple[float, float]] = []
            used_segments: List[str] = []
            for leg in legs:
                full_polyline.extend(leg["waypoints_latlon"])
                used_segments.extend(leg["segment_ids"])

            assignments.append(
                {
                    "unit_id": unit["unit_id"],
                    "unit_type": unit["unit_type"],
                    "capacity": int(unit["capacity"]),
                    "load_assigned": int(route_load),
                    "water_capable": is_boat,
                    "stops": stops,
                    "total_distance_m": round(route_dist_m, 1),
                    "total_time_min": round(route_time_min, 2),
                    "max_route_time_min": max_route_time_min,
                    "segment_ids": used_segments,
                    "uses_flooded_segment": any(l["uses_flooded_segment"] for l in legs),
                    "polyline_latlon": full_polyline,
                }
            )

    unassigned = [z["zone_id"] for z in selected_zones if z["zone_id"] not in visited_zone_ids]
    return {
        "solver_status": "optimal_or_feasible",
        "assignments": assignments,
        "unassigned_zones": unassigned,
        "total_demand": sum(demands),
        "total_served": total_served,
    }
