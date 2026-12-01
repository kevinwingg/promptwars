"""Road network graph construction, flood-aware routing, and spatial accessibility queries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import math

import networkx as nx
from pyproj import Geod
from shapely.geometry import LineString, Point, shape


_GEOD = Geod(ellps="WGS84")


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute WGS84 geodesic distance in meters between two lat/lon points."""
    _, _, dist = _GEOD.inv(lon1, lat1, lon2, lat2)
    return float(dist)


def _node_key(lon: float, lat: float) -> Tuple[float, float]:
    return (round(float(lon), 6), round(float(lat), 6))


@dataclass
class RouteResult:
    reachable: bool
    distance_m: float
    travel_time_min: float
    waypoints_latlon: List[Tuple[float, float]]
    segment_ids: List[str]
    uses_flooded_segment: bool


class RoadAccessibilityGraph:
    """NetworkX road graph with land vs. boat passability and spatial queries."""

    def __init__(self, road_statuses: List[dict]):
        self.road_statuses = road_statuses
        self.graph_land = nx.Graph()
        self.graph_boat = nx.Graph()
        self._build_graphs()

    def _build_graphs(self) -> None:
        for seg in self.road_statuses:
            props = seg["properties"]
            coords = seg["geometry"]["coordinates"]
            if len(coords) < 2:
                continue
            u = _node_key(coords[0][0], coords[0][1])
            v = _node_key(coords[-1][0], coords[-1][1])
            length_m = float(props.get("length_m", haversine_m(u[1], u[0], v[1], v[0])))
            speed_kmh = float(props.get("speed_limit_kmh", 35.0))
            travel_min_land = (length_m / 1000.0) / max(5.0, speed_kmh) * 60.0
            travel_min_boat = (length_m / 1000.0) / 22.0 * 60.0
            status = props.get("status", "clear")
            seg_id = str(props.get("segment_id", ""))

            for g in (self.graph_land, self.graph_boat):
                g.add_node(u, lon=u[0], lat=u[1])
                g.add_node(v, lon=v[0], lat=v[1])

            if status == "clear":
                self.graph_land.add_edge(
                    u,
                    v,
                    weight=travel_min_land,
                    distance_m=length_m,
                    segment_id=seg_id,
                    status=status,
                    coords=coords,
                )

            # Boat units can traverse flooded/blocked water corridors as well as clear staging approaches
            boat_penalty = 1.0 if status in ("flooded", "blocked") else 1.25
            self.graph_boat.add_edge(
                u,
                v,
                weight=travel_min_boat * boat_penalty,
                distance_m=length_m,
                segment_id=seg_id,
                status=status,
                coords=coords,
            )

    @staticmethod
    def _nearest_node(g: nx.Graph, lat: float, lon: float) -> Optional[Tuple[float, float]]:
        if g.number_of_nodes() == 0:
            return None
        best_n = None
        best_d = float("inf")
        for n in g.nodes:
            d = haversine_m(lat, lon, n[1], n[0])
            if d < best_d:
                best_d = d
                best_n = n
        return best_n

    def shortest_path(
        self,
        start_latlon: Tuple[float, float],
        end_latlon: Tuple[float, float],
        water_capable: bool = False,
    ) -> RouteResult:
        """Find shortest accessible route avoiding blocked roads (unless water_capable)."""
        g = self.graph_boat if water_capable else self.graph_land
        u = self._nearest_node(g, start_latlon[0], start_latlon[1])
        v = self._nearest_node(g, end_latlon[0], end_latlon[1])
        if u is None or v is None:
            return RouteResult(False, float("inf"), float("inf"), [], [], False)

        try:
            node_path = nx.shortest_path(g, u, v, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return RouteResult(False, float("inf"), float("inf"), [], [], False)

        total_dist = 0.0
        total_time = 0.0
        waypoints: List[Tuple[float, float]] = [start_latlon]
        seg_ids: List[str] = []
        uses_flooded = False

        for n in node_path:
            waypoints.append((n[1], n[0]))

        for a, b in zip(node_path[:-1], node_path[1:]):
            edata = g[a][b]
            total_dist += float(edata["distance_m"])
            total_time += float(edata["weight"])
            seg_ids.append(str(edata["segment_id"]))
            if edata["status"] != "clear":
                uses_flooded = True

        # Add last-mile snap distance (off-network approach)
        snap_start = haversine_m(start_latlon[0], start_latlon[1], u[1], u[0])
        snap_end = haversine_m(v[1], v[0], end_latlon[0], end_latlon[1])
        total_dist += snap_start + snap_end
        total_time += ((snap_start + snap_end) / 1000.0) / 25.0 * 60.0
        waypoints.append(end_latlon)

        return RouteResult(
            reachable=True,
            distance_m=round(total_dist, 1),
            travel_time_min=round(total_time, 2),
            waypoints_latlon=waypoints,
            segment_ids=seg_ids,
            uses_flooded_segment=uses_flooded,
        )

    def nearest_facility(
        self,
        lat: float,
        lon: float,
        facilities: List[dict],
        facility_type: Optional[str] = None,
        water_capable: bool = False,
    ) -> dict:
        """Query shortest accessible path & distance to nearest matching facility."""
        best: Optional[dict] = None
        for fac in facilities:
            props = fac.get("properties", {})
            if facility_type and props.get("facility_type") != facility_type:
                continue
            flon, flat = fac["geometry"]["coordinates"][:2]
            route = self.shortest_path((lat, lon), (flat, flon), water_capable=water_capable)
            euclid_m = haversine_m(lat, lon, flat, flon)
            cand = {
                "facility_id": props.get("facility_id"),
                "name": props.get("name"),
                "facility_type": props.get("facility_type"),
                "reachable": route.reachable,
                "road_distance_m": route.distance_m if route.reachable else None,
                "travel_time_min": route.travel_time_min if route.reachable else None,
                "euclidean_m": round(euclid_m, 1),
            }
            if best is None:
                best = cand
            elif cand["reachable"] and (
                not best["reachable"] or (cand["travel_time_min"] or 1e9) < (best["travel_time_min"] or 1e9)
            ):
                best = cand
            elif not best["reachable"] and not cand["reachable"] and cand["euclidean_m"] < best["euclidean_m"]:
                best = cand
        return best or {}

    def compute_accessibility_score(
        self,
        lat: float,
        lon: float,
        depots_and_hospitals: List[dict],
        zone_flood_fraction: float = 0.0,
    ) -> Tuple[float, bool]:
        """Compute normalized accessibility in [0, 1] and whether land units can reach the zone."""
        nearest = self.nearest_facility(lat, lon, depots_and_hospitals, water_capable=False)
        land_reachable = bool(nearest.get("reachable", False)) and zone_flood_fraction < 0.65

        if not land_reachable:
            # Severely penalized accessibility (boat/air only)
            return round(max(0.05, 0.18 * (1.0 - zone_flood_fraction)), 4), False

        travel_min = float(nearest.get("travel_time_min") or 30.0)
        # 1.0 if <= 1 min, decaying cleanly toward 0.25 at 25+ min, further reduced by local flooding
        base_acc = math.exp(-travel_min / 15.0)
        acc = base_acc * (1.0 - 0.5 * min(1.0, zone_flood_fraction))
        return round(float(max(0.05, min(1.0, acc))), 4), True
