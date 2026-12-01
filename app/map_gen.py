"""Interactive Folium/Leaflet map generator with layer toggles, heatmap, routes, and legend."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import json

import folium
from folium.plugins import HeatMap


DAMAGE_COLORS = {
    "no-damage": "#22c55e",
    "minor-damage": "#eab308",
    "major-damage": "#f97316",
    "destroyed": "#dc2626",
}

ROAD_COLORS = {
    "clear": "#64748b",
    "flooded": "#0284c7",
    "blocked": "#ef4444",
}

ROUTE_PALETTE = ["#7c3aed", "#059669", "#db2777", "#2563eb", "#d97706"]


def _zone_rank_color(rank: int) -> str:
    if rank == 1:
        return "#991b1b"
    if rank <= 3:
        return "#dc2626"
    if rank <= 6:
        return "#f97316"
    if rank <= 10:
        return "#eab308"
    return "#3b82f6"


def build_interactive_map(
    out_html_path: str | Path,
    detections_dedup: List[dict],
    buildings_assessed: List[dict],
    road_statuses: List[dict],
    flood_polygons_geojson: dict,
    ranked_zones: List[dict],
    facilities_geojson_path: str | Path,
    assignments: List[dict],
    center_lat: float = 29.7604,
    center_lon: float = -95.3698,
) -> Path:
    """Create interactive Folium map with togglable layers and legend."""
    m = folium.Map(location=[center_lat, center_lon], zoom_start=15, tiles="OpenStreetMap")

    # 1. SAR Flood Polygons
    fg_flood = folium.FeatureGroup(name="SAR Flood Extent", show=True)
    for feat in flood_polygons_geojson.get("features", []):
        folium.GeoJson(
            feat,
            style_function=lambda _x: {
                "fillColor": "#0ea5e9",
                "color": "#0369a1",
                "weight": 1.5,
                "fillOpacity": 0.35,
            },
            tooltip=f"SAR Flood Mask (threshold={feat['properties'].get('threshold_db')} dB)",
        ).add_to(fg_flood)
    fg_flood.add_to(m)

    # 2. Road Network Status
    fg_roads = folium.FeatureGroup(name="Roads (Clear / Flooded / Blocked)", show=True)
    for rs in road_statuses:
        props = rs["properties"]
        status = props.get("status", "clear")
        color = ROAD_COLORS.get(status, "#64748b")
        coords_latlon = [(c[1], c[0]) for c in rs["geometry"]["coordinates"]]
        folium.PolyLine(
            locations=coords_latlon,
            color=color,
            weight=5 if status != "clear" else 3,
            opacity=0.85,
            dash_array="6,6" if status == "blocked" else None,
            popup=f"<b>{props.get('segment_id')}</b><br>Status: {status}<br>Flood overlap: {props.get('flood_overlap_ratio')}",
        ).add_to(fg_roads)
    fg_roads.add_to(m)

    # 3. Priority Zones
    fg_zones = folium.FeatureGroup(name="Priority Zones (Ranked)", show=True)
    for z in ranked_zones:
        color = _zone_rank_color(int(z["rank"]))
        c = z["factor_contributions"]
        popup_html = (
            f"<b>Zone {z['zone_id']} (Rank #{z['rank']})</b><br>"
            f"Priority Score: <b>{z['priority_score']:.3f}</b><br>"
            f"Damage (+w1): +{c['w1_damage']:.3f}<br>"
            f"Population (+w2): +{c['w2_population_exposed']:.3f}<br>"
            f"Vulnerable (+w3): +{c['w3_vulnerable_facilities']:.3f}<br>"
            f"Access (-w4): {c['minus_w4_accessibility']:+.3f}<br>"
            f"Demand: {z['demand_people']} | Land reachable: {z['land_reachable']}"
        )
        folium.GeoJson(
            {"type": "Feature", "geometry": z["polygon_geojson"], "properties": {}},
            style_function=lambda _x, col=color: {
                "fillColor": col,
                "color": col,
                "weight": 1.5,
                "fillOpacity": 0.24,
            },
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"Zone {z['zone_id']} | Rank #{z['rank']} | Score {z['priority_score']:.3f}",
        ).add_to(fg_zones)
    fg_zones.add_to(m)

    # 4. Building Damage & Heatmap
    fg_buildings = folium.FeatureGroup(name="Building Damage", show=True)
    heat_points: List[List[float]] = []
    for b in buildings_assessed:
        col = DAMAGE_COLORS.get(b["damage_level"], "#64748b")
        folium.GeoJson(
            {"type": "Feature", "geometry": b["geometry"], "properties": {}},
            style_function=lambda _x, c=col: {
                "fillColor": c,
                "color": "#1e293b",
                "weight": 1,
                "fillOpacity": 0.75,
            },
            tooltip=f"{b['building_id']}: {b['damage_level']} (conf={b['confidence']:.2f})",
        ).add_to(fg_buildings)
        if b["severity_score"] > 0:
            heat_points.append([b["center_lat"], b["center_lon"], float(b["severity_score"])])
    fg_buildings.add_to(m)

    if heat_points:
        fg_heat = folium.FeatureGroup(name="Damage Heatmap", show=False)
        HeatMap(heat_points, radius=28, blur=20, max_zoom=16).add_to(fg_heat)
        fg_heat.add_to(m)

    # 5. Georeferenced UAV Detections
    fg_dets = folium.FeatureGroup(name="Georeferenced UAV Detections", show=True)
    for d in detections_dedup:
        folium.CircleMarker(
            location=[float(d["latitude"]), float(d["longitude"])],
            radius=6,
            color="#111827",
            weight=1.5,
            fill=True,
            fill_color="#facc15" if d["object_class"] == "person" else "#38bdf8",
            fill_opacity=0.95,
            popup=(
                f"<b>{d['object_class']}</b> (track #{d['track_id']})<br>"
                f"Confidence: {d['confidence']:.2f}<br>"
                f"Uncertainty: +/-{d.get('position_uncertainty_m', 'n/a')} m<br>"
                f"Damage context: {d.get('damage_level', 'n/a')}"
            ),
        ).add_to(fg_dets)
    fg_dets.add_to(m)

    # 6. Facilities
    fg_fac = folium.FeatureGroup(name="Critical Facilities", show=True)
    fac_fc = json.loads(Path(facilities_geojson_path).read_text(encoding="utf-8"))
    for feat in fac_fc.get("features", []):
        props = feat["properties"]
        lon, lat = feat["geometry"]["coordinates"][:2]
        ftype = props.get("facility_type", "facility")
        icon_color = "red" if ftype == "hospital" else ("orange" if ftype == "fire_station" else "green")
        icon_name = "plus-sign" if ftype == "hospital" else ("fire" if ftype == "fire_station" else "home")
        folium.Marker(
            location=[lat, lon],
            icon=folium.Icon(color=icon_color, icon=icon_name),
            popup=f"<b>{props.get('name')}</b><br>Type: {ftype}<br>Capacity: {props.get('capacity')}",
        ).add_to(fg_fac)
    fg_fac.add_to(m)

    # 7. Recommended Response Routes
    fg_routes = folium.FeatureGroup(name="Recommended Response Routes", show=True)
    for idx, a in enumerate(assignments):
        poly = a.get("polyline_latlon", [])
        if len(poly) < 2:
            continue
        col = ROUTE_PALETTE[idx % len(ROUTE_PALETTE)]
        stop_str = ", ".join(s["zone_id"] for s in a["stops"])
        folium.PolyLine(
            locations=poly,
            color=col,
            weight=4,
            opacity=0.95,
            popup=(
                f"<b>{a['unit_id']}</b> ({a['unit_type']})<br>"
                f"Stops: {stop_str}<br>"
                f"Load: {a['load_assigned']}/{a['capacity']}<br>"
                f"Time: {a['total_time_min']:.1f} min | Dist: {a['total_distance_m']:.0f} m"
            ),
        ).add_to(fg_routes)
    fg_routes.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)

    legend_html = """
    <div style="position: fixed; bottom: 24px; left: 24px; z-index: 9999; background: rgba(255,255,255,0.94);
                padding: 10px 14px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 12px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.15); font-family: Arial, sans-serif;">
      <b>DisasterIQ Legend</b><br>
      <span style="color:#991b1b;">&#9632;</span> Rank #1 Zone &nbsp;
      <span style="color:#dc2626;">&#9632;</span> Top 2-3 &nbsp;
      <span style="color:#f97316;">&#9632;</span> Top 4-6<br>
      <span style="color:#0ea5e9;">&#9632;</span> SAR Flood Mask &nbsp;
      <span style="color:#ef4444;">--</span> Blocked Road<br>
      <span style="color:#22c55e;">&#9679;</span> No Damage &nbsp;
      <span style="color:#dc2626;">&#9679;</span> Destroyed Bldg<br>
      <span style="color:#7c3aed;">&#8212;</span> Dispatched Route
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    out_path = Path(out_html_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_path))
    return out_path
