"""Generate deterministic synthetic multi-modal disaster data for DisasterIQ.

Outputs under data/:
- sat_pre.tif, sat_post_t1.tif, sat_post_t2.tif (RGB GeoTIFFs, EPSG:4326)
- sar_vv.tif (Sentinel-1 style VV backscatter GeoTIFF in dB)
- population.tif (WorldPop-style population count GeoTIFF)
- roads.geojson, facilities.geojson, buildings.geojson
- uav_sample.mp4 (1280x720 aerial video with moving & static objects)
- uav_telemetry.csv, uav_telemetry.srt (per-frame GNSS + gimbal attitude)
- uav_ground_truth.json (exact ground truth positions & bboxes for evaluation)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import LineString, Point, Polygon, mapping

from config_loader import load_config, resolve_path
from geo.camera_model import (
    CameraIntrinsics,
    ENUConverter,
    camera_to_enu_rotation,
    project_enu_to_pixel,
)


REF_LAT = 29.7604
REF_LON = -95.3698
AOI_HALF_M = 600.0  # 1200m x 1200m AOI


def _aoi_bounds_wgs84(enu: ENUConverter) -> Tuple[float, float, float, float]:
    """Return (west, south, east, north) in WGS84 for [-AOI_HALF_M, +AOI_HALF_M]."""
    sw_lat, sw_lon, _ = enu.enu_to_lla(-AOI_HALF_M, -AOI_HALF_M, 0.0)
    ne_lat, ne_lon, _ = enu.enu_to_lla(AOI_HALF_M, AOI_HALF_M, 0.0)
    return sw_lon, sw_lat, ne_lon, ne_lat


def _flood_polygons_enu() -> List[Polygon]:
    """Define two realistic flood inundation basins (primary east basin + south canal)."""
    east_basin = Polygon(
        [
            (90, -120),
            (520, -140),
            (560, 260),
            (380, 380),
            (110, 310),
            (50, 110),
        ]
    )
    south_canal = Polygon(
        [
            (-360, -340),
            (120, -360),
            (140, -230),
            (-340, -210),
        ]
    )
    return [east_basin, south_canal]


def _flood_polygons_t1_enu() -> List[Polygon]:
    """Earlier timestamp t1 flood extent (smaller than t2)."""
    east_basin_t1 = Polygon(
        [
            (140, -70),
            (460, -90),
            (490, 210),
            (340, 310),
            (150, 250),
        ]
    )
    return [east_basin_t1]


def _generate_roads_and_facilities(
    enu: ENUConverter, data_dir: Path
) -> Tuple[List[dict], List[dict]]:
    """Create road network GeoJSON and critical facilities GeoJSON."""
    xs = [-480, -240, 0, 240, 480]
    ys = [-480, -240, 0, 240, 480]

    road_features: List[dict] = []
    seg_id = 0

    # Horizontal streets
    for y in ys:
        for i in range(len(xs) - 1):
            x1, x2 = xs[i], xs[i + 1]
            lat1, lon1, _ = enu.enu_to_lla(x1, y, 0.0)
            lat2, lon2, _ = enu.enu_to_lla(x2, y, 0.0)
            road_type = "primary" if y == 0 else "secondary"
            road_features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "segment_id": f"R-{seg_id:03d}",
                        "name": f"Ave {y:+d}m ({seg_id})",
                        "road_type": road_type,
                        "length_m": float(abs(x2 - x1)),
                        "speed_limit_kmh": 50.0 if road_type == "primary" else 35.0,
                        "synthetic": True,
                    },
                    "geometry": mapping(LineString([(lon1, lat1), (lon2, lat2)])),
                }
            )
            seg_id += 1

    # Vertical streets
    for x in xs:
        for j in range(len(ys) - 1):
            y1, y2 = ys[j], ys[j + 1]
            lat1, lon1, _ = enu.enu_to_lla(x, y1, 0.0)
            lat2, lon2, _ = enu.enu_to_lla(x, y2, 0.0)
            road_type = "primary" if x == 0 else "secondary"
            road_features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "segment_id": f"R-{seg_id:03d}",
                        "name": f"St {x:+d}m ({seg_id})",
                        "road_type": road_type,
                        "length_m": float(abs(y2 - y1)),
                        "speed_limit_kmh": 50.0 if road_type == "primary" else 35.0,
                        "synthetic": True,
                    },
                    "geometry": mapping(LineString([(lon1, lat1), (lon2, lat2)])),
                }
            )
            seg_id += 1

    roads_fc = {"type": "FeatureCollection", "features": road_features}
    (data_dir / "roads.geojson").write_text(json.dumps(roads_fc, indent=2), encoding="utf-8")

    facilities_spec = [
        ("HOSP-1", "West Metro Trauma Hospital", "hospital", -480.0, -240.0, 250, True),
        ("HOSP-2", "Eastside Urgent Care", "hospital", 240.0, 480.0, 80, False),
        ("SHELTER-1", "Central High School Shelter", "shelter", -240.0, 240.0, 400, False),
        ("SHELTER-2", "Bayou Community Shelter", "shelter", 480.0, -240.0, 220, False),
        ("FIRE-1", "Central Fire & Rescue Depot", "fire_station", -240.0, 0.0, 60, True),
    ]
    fac_features: List[dict] = []
    for fid, name, ftype, e, n, cap, is_depot in facilities_spec:
        lat, lon, _ = enu.enu_to_lla(e, n, 0.0)
        fac_features.append(
            {
                "type": "Feature",
                "properties": {
                    "facility_id": fid,
                    "name": name,
                    "facility_type": ftype,
                    "capacity": cap,
                    "is_depot": is_depot,
                    "vulnerability_weight": 1.0 if ftype == "hospital" else 0.7,
                    "synthetic": True,
                },
                "geometry": mapping(Point(lon, lat)),
            }
        )

    fac_fc = {"type": "FeatureCollection", "features": fac_features}
    (data_dir / "facilities.geojson").write_text(json.dumps(fac_fc, indent=2), encoding="utf-8")
    return road_features, fac_features


def _generate_buildings(enu: ENUConverter, data_dir: Path) -> List[dict]:
    """Generate synthetic building footprints with pre/t1/t2 ground-truth damage states."""
    rng = np.random.default_rng(42)
    flood_t2 = _flood_polygons_enu()
    flood_t1 = _flood_polygons_t1_enu()

    blocks = [
        (-420, -420), (-420, -140), (-420, 110), (-420, 350),
        (-160, -420), (-160, -140), (-160, 110), (-160, 350),
        (100, -420),  (100, -140),  (100, 110),  (100, 350),
        (340, -420),  (340, -140),  (340, 110),  (340, 350),
    ]
    buildings: List[dict] = []
    bid = 0
    for bx, by in blocks:
        for k in range(3):
            cx = bx + (k % 2) * 75 + float(rng.uniform(-10, 10))
            cy = by + (k // 2) * 75 + float(rng.uniform(-10, 10))
            w = float(rng.uniform(26, 42))
            h = float(rng.uniform(24, 38))
            poly_enu = Polygon(
                [
                    (cx - w / 2, cy - h / 2),
                    (cx + w / 2, cy - h / 2),
                    (cx + w / 2, cy + h / 2),
                    (cx - w / 2, cy + h / 2),
                ]
            )
            in_flood_t2 = any(poly_enu.intersects(fp) for fp in flood_t2)
            in_flood_t1 = any(poly_enu.intersects(fp) for fp in flood_t1)

            if in_flood_t1:
                dmg_t1 = "major-damage" if rng.random() < 0.6 else "destroyed"
                dmg_t2 = "destroyed" if (dmg_t1 == "destroyed" or rng.random() < 0.5) else "major-damage"
            elif in_flood_t2:
                dmg_t1 = "minor-damage" if rng.random() < 0.5 else "no-damage"
                dmg_t2 = "major-damage" if rng.random() < 0.7 else "destroyed"
            elif cx > 50 and cy > -50:
                dmg_t1 = "minor-damage" if rng.random() < 0.4 else "no-damage"
                dmg_t2 = "minor-damage" if rng.random() < 0.6 else "major-damage"
            else:
                dmg_t1 = "no-damage"
                dmg_t2 = "minor-damage" if rng.random() < 0.15 else "no-damage"

            coords_wgs = []
            for px, py in poly_enu.exterior.coords:
                lat, lon, _ = enu.enu_to_lla(px, py, 0.0)
                coords_wgs.append((lon, lat))
            clat, clon, _ = enu.enu_to_lla(cx, cy, 0.0)

            buildings.append(
                {
                    "type": "Feature",
                    "properties": {
                        "building_id": f"BLD-{bid:03d}",
                        "center_east_m": cx,
                        "center_north_m": cy,
                        "width_m": w,
                        "height_m": h,
                        "center_lat": clat,
                        "center_lon": clon,
                        "gt_damage_t1": dmg_t1,
                        "gt_damage_t2": dmg_t2,
                        "synthetic": True,
                    },
                    "geometry": mapping(Polygon(coords_wgs)),
                }
            )
            bid += 1

    fc = {"type": "FeatureCollection", "features": buildings}
    (data_dir / "buildings.geojson").write_text(json.dumps(fc, indent=2), encoding="utf-8")
    return buildings


def _enu_to_raster_px(e: float, n: float, width: int, height: int) -> Tuple[int, int]:
    """Map ENU [-AOI_HALF_M, AOI_HALF_M] to raster pixel (col, row)."""
    col = int(round((e + AOI_HALF_M) / (2 * AOI_HALF_M) * (width - 1)))
    row = int(round((AOI_HALF_M - n) / (2 * AOI_HALF_M) * (height - 1)))
    return col, row


def _generate_rasters(enu: ENUConverter, buildings: List[dict], data_dir: Path) -> None:
    """Create sat_pre.tif, sat_post_t1.tif, sat_post_t2.tif, sar_vv.tif, and population.tif."""
    rng = np.random.default_rng(42)
    west, south, east, north = _aoi_bounds_wgs84(enu)

    # 1. Optical RGB satellite tiles (480x480 @ 2.5m/px)
    W, H = 480, 480
    sat_transform = from_bounds(west, south, east, north, W, H)

    def render_sat(stage: str) -> np.ndarray:
        img = np.zeros((H, W, 3), dtype=np.uint8)
        # Urban ground + subtle green/earth texture
        img[:, :, 0] = rng.integers(68, 86, size=(H, W), dtype=np.uint8)
        img[:, :, 1] = rng.integers(88, 110, size=(H, W), dtype=np.uint8)
        img[:, :, 2] = rng.integers(64, 80, size=(H, W), dtype=np.uint8)

        # Roads grid
        grid_coords = [-480, -240, 0, 240, 480]
        for gx in grid_coords:
            c, _ = _enu_to_raster_px(gx, 0, W, H)
            cv2.line(img, (c, 0), (c, H - 1), (135, 138, 142), 5 if gx == 0 else 3)
        for gy in grid_coords:
            _, r = _enu_to_raster_px(0, gy, W, H)
            cv2.line(img, (0, r), (W - 1, r), (135, 138, 142), 5 if gy == 0 else 3)

        # Flood water overlay for t1 / t2
        flood_polys = []
        if stage == "t1":
            flood_polys = _flood_polygons_t1_enu()
        elif stage == "t2":
            flood_polys = _flood_polygons_enu()

        for fp in flood_polys:
            pts = np.array(
                [_enu_to_raster_px(x, y, W, H) for x, y in fp.exterior.coords],
                dtype=np.int32,
            )
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], (42, 74, 108))
            img = cv2.addWeighted(overlay, 0.72, img, 0.28, 0)

        # Buildings
        for b in buildings:
            p = b["properties"]
            cx, cy = p["center_east_m"], p["center_north_m"]
            bw, bh = p["width_m"], p["height_m"]
            c1, r1 = _enu_to_raster_px(cx - bw / 2, cy + bh / 2, W, H)
            c2, r2 = _enu_to_raster_px(cx + bw / 2, cy - bh / 2, W, H)
            dmg = "no-damage" if stage == "pre" else p[f"gt_damage_{stage}"]

            if dmg == "no-damage":
                color = (195, 200, 210)
            elif dmg == "minor-damage":
                color = (182, 168, 132)
            elif dmg == "major-damage":
                color = (165, 105, 68)
            else:  # destroyed
                color = (118, 72, 58)

            cv2.rectangle(img, (c1, r1), (c2, r2), color, -1)
            if dmg in ("major-damage", "destroyed"):
                # Rubble texture & broken edges
                cv2.line(img, (c1, r1), (c2, r2), (65, 45, 38), 2)
                if dmg == "destroyed":
                    cv2.line(img, (c1, r2), (c2, r1), (55, 38, 32), 2)
            else:
                cv2.rectangle(img, (c1, r1), (c2, r2), (105, 110, 120), 1)

        return img

    for name, stage in [("sat_pre.tif", "pre"), ("sat_post_t1.tif", "t1"), ("sat_post_t2.tif", "t2")]:
        rgb = render_sat(stage)
        with rasterio.open(
            data_dir / name,
            "w",
            driver="GTiff",
            height=H,
            width=W,
            count=3,
            dtype=rgb.dtype,
            crs="EPSG:4326",
            transform=sat_transform,
        ) as dst:
            for band in range(3):
                dst.write(rgb[:, :, band], band + 1)

    # 2. Sentinel-1 SAR VV Backscatter GeoTIFF (240x240 @ 5m/px)
    SW, SH = 240, 240
    sar_transform = from_bounds(west, south, east, north, SW, SH)
    sar = rng.normal(-7.5, 1.4, size=(SH, SW)).astype(np.float32)

    # Bright double-bounce signatures on buildings
    for b in buildings:
        p = b["properties"]
        c1, r1 = _enu_to_raster_px(p["center_east_m"] - 14, p["center_north_m"] + 14, SW, SH)
        c2, r2 = _enu_to_raster_px(p["center_east_m"] + 14, p["center_north_m"] - 14, SW, SH)
        sar[max(0, r1):min(SH, r2), max(0, c1):min(SW, c2)] += 3.0

    # Smooth low backscatter in flooded areas (-20.5 dB +/- 1.3)
    mask = np.zeros((SH, SW), dtype=np.uint8)
    for fp in _flood_polygons_enu():
        pts = np.array([_enu_to_raster_px(x, y, SW, SH) for x, y in fp.exterior.coords], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 1)
    flood_vals = rng.normal(-20.5, 1.3, size=(SH, SW)).astype(np.float32)
    sar = np.where(mask == 1, flood_vals, sar)

    with rasterio.open(
        data_dir / "sar_vv.tif",
        "w",
        driver="GTiff",
        height=SH,
        width=SW,
        count=1,
        dtype=np.float32,
        crs="EPSG:4326",
        transform=sar_transform,
    ) as dst:
        dst.write(sar, 1)

    # 3. WorldPop-style Population Count GeoTIFF (120x120 @ 10m/px, people per 100m^2 cell)
    PW, PH = 120, 120
    pop_transform = from_bounds(west, south, east, north, PW, PH)
    yy, xx = np.mgrid[0:PH, 0:PW]
    e_grid = -AOI_HALF_M + (xx / (PW - 1)) * (2 * AOI_HALF_M)
    n_grid = AOI_HALF_M - (yy / (PH - 1)) * (2 * AOI_HALF_M)

    pop = np.full((PH, PW), 1.2, dtype=np.float32)
    hotspots = [
        (230.0, 140.0, 160.0, 26.0),   # Dense flooded eastern neighborhood
        (-220.0, 220.0, 180.0, 18.0),  # Central High School shelter neighborhood
        (360.0, -240.0, 140.0, 15.0),  # Bayou shelter neighborhood
        (-120.0, -280.0, 150.0, 14.0), # South canal neighborhood
    ]
    for hx, hy, sigma, amp in hotspots:
        d2 = (e_grid - hx) ** 2 + (n_grid - hy) ** 2
        pop += amp * np.exp(-d2 / (2.0 * sigma ** 2)).astype(np.float32)

    with rasterio.open(
        data_dir / "population.tif",
        "w",
        driver="GTiff",
        height=PH,
        width=PW,
        count=1,
        dtype=np.float32,
        crs="EPSG:4326",
        transform=pop_transform,
    ) as dst:
        dst.write(pop, 1)


def _generate_uav_video_and_telemetry(
    enu: ENUConverter,
    buildings: List[dict],
    intrinsics: CameraIntrinsics,
    data_dir: Path,
) -> None:
    """Render a 60-frame synthetic UAV video along a flight path over the flood basin."""
    W, H = intrinsics.width, intrinsics.height
    n_frames = 60
    fps = 10.0

    # Define ground objects in ENU (id, class, east0, north0, ve, vn, size_m)
    objects_spec = [
        (1, "boat", 210.0, 45.0, 1.4, 0.5, (5.5, 2.4)),
        (2, "boat", 265.0, 105.0, -0.8, 0.9, (5.2, 2.3)),
        (3, "person", 185.0, 82.0, 0.1, 0.0, (1.4, 1.4)),
        (4, "person", 192.0, 86.0, 0.0, 0.1, (1.4, 1.4)),
        (5, "car", 125.0, -12.0, 0.0, 0.0, (4.4, 2.0)),
        (6, "car", 48.0, 8.0, 2.2, 0.0, (4.4, 2.0)),
        (7, "truck", 18.0, -18.0, 1.8, 0.2, (7.0, 2.6)),
        (8, "bus", -25.0, 28.0, 1.2, 0.0, (9.5, 2.8)),
        (9, "building", 160.0, 120.0, 0.0, 0.0, (24.0, 20.0)),
        (10, "building", 275.0, 140.0, 0.0, 0.0, (26.0, 22.0)),
        (11, "person", 270.0, 138.0, 0.0, 0.0, (1.5, 1.5)),
        (12, "car", 220.0, -6.0, 0.0, 0.0, (4.4, 2.0)),
    ]

    video_path = data_dir / "uav_sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (W, H))

    telem_rows: List[dict] = []
    srt_blocks: List[str] = []
    gt_frames: List[dict] = []

    flood_polys = _flood_polygons_enu()

    # Prebuild homography-ready ground grid sample points or direct ground raster lookup
    for f_idx in range(n_frames):
        t_s = f_idx / fps
        # UAV flies smoothly from (E=-20, N=-40, Alt=105) -> (E=250, N=110, Alt=112)
        frac = f_idx / max(1, n_frames - 1)
        uav_e = -20.0 + 270.0 * frac
        uav_n = -40.0 + 150.0 * frac
        uav_alt = 105.0 + 7.0 * math.sin(frac * math.pi)
        uav_lat, uav_lon, _ = enu.enu_to_lla(uav_e, uav_n, uav_alt)

        gimbal_yaw = 58.0 - 14.0 * frac
        gimbal_pitch = -72.0 + 4.0 * math.sin(frac * math.pi)
        gimbal_roll = 0.8 * math.sin(frac * 2.0 * math.pi)
        ts_str = f"2026-12-01T09:00:{int(t_s):02d}.{int((t_s % 1)*1000):03d}Z"

        telem_rows.append(
            {
                "frame_index": f_idx,
                "timestamp": ts_str,
                "time_s": round(t_s, 3),
                "lat": round(uav_lat, 8),
                "lon": round(uav_lon, 8),
                "alt_m": round(uav_alt, 3),
                "uav_yaw_deg": round(gimbal_yaw, 3),
                "uav_pitch_deg": -2.0,
                "uav_roll_deg": round(gimbal_roll * 0.5, 3),
                "gimbal_yaw_deg": round(gimbal_yaw, 3),
                "gimbal_pitch_deg": round(gimbal_pitch, 3),
                "gimbal_roll_deg": round(gimbal_roll, 3),
                "gimbal_is_absolute": True,
            }
        )

        srt_blocks.append(
            f"{f_idx + 1}\n"
            f"00:00:{int(t_s):02d},{int((t_s % 1)*1000):03d} --> "
            f"00:00:{int(t_s + 0.1):02d},{int(((t_s + 0.1) % 1)*1000):03d}\n"
            f"FrameCnt: {f_idx} {ts_str}\n"
            f"[latitude: {uav_lat:.7f}] [longitude: {uav_lon:.7f}] [rel_alt: {uav_alt:.2f}] "
            f"[gimbal_yaw: {gimbal_yaw:.2f}] [gimbal_pitch: {gimbal_pitch:.2f}] [gimbal_roll: {gimbal_roll:.2f}]"
        )

        cam_enu = np.array([uav_e, uav_n, uav_alt], dtype=np.float64)
        R_cam_to_enu = camera_to_enu_rotation(
            gimbal_yaw_deg=gimbal_yaw,
            gimbal_pitch_deg=gimbal_pitch,
            gimbal_roll_deg=gimbal_roll,
            gimbal_is_absolute=True,
        )

        # Render ground background by warping sat_post_t2 onto camera frame via 4 ground corners
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:, :] = (68, 86, 65)

        def _draw_projected_segment(e0: float, n0: float, e1: float, n1: float, color, thickness: int) -> None:
            steps = 12
            prev = None
            for k in range(steps + 1):
                s = k / steps
                pt = project_enu_to_pixel(
                    np.array([e0 + (e1 - e0) * s, n0 + (n1 - n0) * s, 0.0]),
                    cam_enu,
                    R_cam_to_enu,
                    intrinsics,
                )
                if pt is not None and abs(pt[0]) < 8000 and abs(pt[1]) < 8000:
                    cur = (int(round(pt[0])), int(round(pt[1])))
                    if prev is not None:
                        ok_clip, c1, c2 = cv2.clipLine((0, 0, W, H), prev, cur)
                        if ok_clip:
                            cv2.line(frame, c1, c2, color, thickness)
                    prev = cur
                else:
                    prev = None

        # Draw grid roads in 3D projected onto frame
        for gx in [-240, 0, 240, 480]:
            _draw_projected_segment(gx, -240.0, gx, 360.0, (125, 128, 134), 24 if gx == 0 else 16)
        for gy in [-240, 0, 240]:
            _draw_projected_segment(-240.0, gy, 520.0, gy, (125, 128, 134), 24 if gy == 0 else 16)

        # Project flood polygon
        for fp in flood_polys:
            poly_px = []
            for x, y in fp.exterior.coords:
                pt = project_enu_to_pixel(np.array([x, y, 0.0]), cam_enu, R_cam_to_enu, intrinsics)
                if pt and abs(pt[0]) < 8000 and abs(pt[1]) < 8000:
                    poly_px.append([int(round(pt[0])), int(round(pt[1]))])
            if len(poly_px) >= 3:
                overlay = frame.copy()
                cv2.fillPoly(overlay, [np.array(poly_px, dtype=np.int32)], (96, 66, 38))
                frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)

        # Project and draw each ground object
        frame_gt_objs = []
        for obj_id, cls, e0, n0, ve, vn, (ow, oh) in objects_spec:
            oe = e0 + ve * t_s
            on = n0 + vn * t_s
            # Ground anchor point (center-bottom of object at z=0)
            anchor_px = project_enu_to_pixel(np.array([oe, on, 0.0]), cam_enu, R_cam_to_enu, intrinsics)
            if anchor_px is None:
                continue
            # Also project corners of object footprint to determine realistic pixel bbox
            corners_enu = [
                np.array([oe - ow / 2, on - oh / 2, 0.0]),
                np.array([oe + ow / 2, on - oh / 2, 0.0]),
                np.array([oe + ow / 2, on + oh / 2, 0.0]),
                np.array([oe - ow / 2, on + oh / 2, 0.0]),
            ]
            c_px = [project_enu_to_pixel(c, cam_enu, R_cam_to_enu, intrinsics) for c in corners_enu]
            if any(c is None for c in c_px):
                continue
            xs_px = [c[0] for c in c_px if c is not None]
            ys_px = [c[1] for c in c_px if c is not None]
            # Anchor at bottom-center (ax, ay) = (anchor_px[0], anchor_px[1])
            ax, ay = anchor_px
            bw_px = max(12.0, max(xs_px) - min(xs_px))
            bh_px = max(12.0, max(ys_px) - min(ys_px))
            if cls == "person":
                bw_px, bh_px = max(bw_px, 14.0), max(bh_px, 22.0)

            x1 = ax - bw_px / 2.0
            x2 = ax + bw_px / 2.0
            y2 = ay
            y1 = ay - bh_px

            if x2 < 0 or x1 >= W or y2 < 0 or y1 >= H:
                continue

            ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
            ix2, iy2 = min(W - 1, int(round(x2))), min(H - 1, int(round(y2)))
            if ix2 - ix1 < 6 or iy2 - iy1 < 6:
                continue

            # Draw distinct visual appearance per class
            if cls == "building":
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (195, 145, 95), -1)
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (48, 56, 70), 3)
                cv2.line(frame, (ix1, iy1), (ix2, iy2), (55, 48, 45), 2)
            elif cls == "boat":
                pts = np.array(
                    [[(ix1 + ix2) // 2, iy1], [ix2, (iy1 + iy2) // 2], [(ix1 + ix2) // 2, iy2], [ix1, (iy1 + iy2) // 2]],
                    dtype=np.int32,
                )
                cv2.fillPoly(frame, [pts], (25, 140, 235))
                cv2.polylines(frame, [pts], True, (15, 95, 165), 2)
            elif cls == "car":
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (60, 20, 215), -1)
                cv2.rectangle(frame, (ix1 + 3, iy1 + 3), (ix2 - 3, iy2 - 3), (175, 185, 225), 2)
            elif cls == "truck":
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (235, 235, 235), -1)
                cv2.rectangle(frame, (ix1, iy1), (ix1 + max(6, (ix2 - ix1) // 4), iy2), (180, 95, 45), -1)
            elif cls == "bus":
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (25, 210, 240), -1)
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (40, 40, 45), 2)
            elif cls == "person":
                cx_p, cy_p = (ix1 + ix2) // 2, (iy1 + iy2) // 2
                cv2.circle(frame, (cx_p, iy1 + 5), 4, (200, 50, 230), -1)
                cv2.line(frame, (cx_p, iy1 + 8), (cx_p, iy2), (200, 50, 230), 4)

            gt_lat, gt_lon, _ = enu.enu_to_lla(oe, on, 0.0)
            frame_gt_objs.append(
                {
                    "track_id": obj_id,
                    "object_class": cls,
                    "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                    "gt_east_m": round(oe, 3),
                    "gt_north_m": round(on, 3),
                    "gt_lat": round(gt_lat, 8),
                    "gt_lon": round(gt_lon, 8),
                }
            )

        writer.write(frame)
        gt_frames.append({"frame_index": f_idx, "timestamp": ts_str, "objects": frame_gt_objs})

    writer.release()
    from app.pipeline import _transcode_mp4_h264
    _transcode_mp4_h264(video_path)

    pd.DataFrame(telem_rows).to_csv(data_dir / "uav_telemetry.csv", index=False)
    (data_dir / "uav_telemetry.srt").write_text("\n\n".join(srt_blocks), encoding="utf-8")
    (data_dir / "uav_ground_truth.json").write_text(
        json.dumps(
            {
                "synthetic": True,
                "ref_lat": REF_LAT,
                "ref_lon": REF_LON,
                "frames": gt_frames,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def generate_all(config_path: str | Path | None = None) -> Path:
    """Generate the complete bundled synthetic dataset."""
    cfg = load_config(config_path)
    data_dir = resolve_path(cfg, cfg["project"]["data_dir"])
    assert data_dir is not None
    data_dir.mkdir(parents=True, exist_ok=True)

    enu = ENUConverter(ref_lat=REF_LAT, ref_lon=REF_LON, ref_alt=0.0)
    intrinsics = CameraIntrinsics.from_config(cfg["camera"])

    _generate_roads_and_facilities(enu, data_dir)
    buildings = _generate_buildings(enu, data_dir)
    _generate_rasters(enu, buildings, data_dir)
    _generate_uav_video_and_telemetry(enu, buildings, intrinsics, data_dir)
    print(f"[DisasterIQ] Synthetic dataset generated in {data_dir}")
    return data_dir


if __name__ == "__main__":
    generate_all()
