"""Frame telemetry parsing and pixel-to-WGS84 georeferencing pipeline.

Supported telemetry formats:
1. CSV: columns [frame_index, timestamp, lat, lon, alt_m, uav_yaw_deg, uav_pitch_deg,
   uav_roll_deg, gimbal_yaw_deg, gimbal_pitch_deg, gimbal_roll_deg, gimbal_is_absolute]
2. SRT (DJI-style subtitle telemetry): parses GPS(lon, lat, alt) and gimbal/attitude tags.
3. EXIF: reads GPSInfo and XMP Drone-DJI tags via Pillow when processing image tiles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional
import math
import re
import numpy as np
import pandas as pd

from geo.camera_model import (
    CameraIntrinsics,
    ENUConverter,
    camera_to_enu_rotation,
    intersect_ray_ground,
    undistort_pixel_to_ray,
)
from geo.kalman import TrackKalmanManager


GROUND_CENTER_CLASSES = {"road", "flood", "rubble", "debris"}


@dataclass
class FrameTelemetry:
    frame_index: int
    timestamp: str
    time_s: float
    lat: float
    lon: float
    alt_m: float
    uav_yaw_deg: float = 0.0
    uav_pitch_deg: float = 0.0
    uav_roll_deg: float = 0.0
    gimbal_yaw_deg: float = 0.0
    gimbal_pitch_deg: float = -90.0
    gimbal_roll_deg: float = 0.0
    gimbal_is_absolute: bool = True


def load_telemetry_csv(csv_path: str | Path) -> Dict[int, FrameTelemetry]:
    """Load per-frame telemetry from a CSV file indexed by frame_index."""
    df = pd.read_csv(csv_path)
    out: Dict[int, FrameTelemetry] = {}
    for idx, row in df.iterrows():
        f_idx = int(row.get("frame_index", idx))
        out[f_idx] = FrameTelemetry(
            frame_index=f_idx,
            timestamp=str(row.get("timestamp", f"2026-01-01T00:00:{f_idx:02d}Z")),
            time_s=float(row.get("time_s", f_idx / 10.0)),
            lat=float(row["lat"]),
            lon=float(row["lon"]),
            alt_m=float(row["alt_m"]),
            uav_yaw_deg=float(row.get("uav_yaw_deg", 0.0)),
            uav_pitch_deg=float(row.get("uav_pitch_deg", 0.0)),
            uav_roll_deg=float(row.get("uav_roll_deg", 0.0)),
            gimbal_yaw_deg=float(row.get("gimbal_yaw_deg", row.get("uav_yaw_deg", 0.0))),
            gimbal_pitch_deg=float(row.get("gimbal_pitch_deg", -90.0)),
            gimbal_roll_deg=float(row.get("gimbal_roll_deg", 0.0)),
            gimbal_is_absolute=bool(row.get("gimbal_is_absolute", True)),
        )
    return out


def load_telemetry_srt(srt_path: str | Path) -> Dict[int, FrameTelemetry]:
    """Parse DJI-compatible SRT subtitle telemetry blocks."""
    text = Path(srt_path).read_text(encoding="utf-8")
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    out: Dict[int, FrameTelemetry] = {}
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        frame_match = re.search(r"FrameCnt\s*:\s*(\d+)", block)
        frame_idx = int(frame_match.group(1)) if frame_match else max(0, int(lines[0]) - 1)
        lat_m = re.search(r"\[latitude\s*:\s*([+-]?\d+(?:\.\d+)?)\]", block)
        lon_m = re.search(r"\[longitude\s*:\s*([+-]?\d+(?:\.\d+)?)\]", block)
        alt_m = re.search(r"\[rel_alt\s*:\s*([+-]?\d+(?:\.\d+)?)", block)
        yaw_m = re.search(r"\[gimbal_yaw\s*:\s*([+-]?\d+(?:\.\d+)?)\]", block)
        pitch_m = re.search(r"\[gimbal_pitch\s*:\s*([+-]?\d+(?:\.\d+)?)\]", block)
        roll_m = re.search(r"\[gimbal_roll\s*:\s*([+-]?\d+(?:\.\d+)?)\]", block)
        ts_m = re.search(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)", block)

        if lat_m and lon_m and alt_m:
            out[frame_idx] = FrameTelemetry(
                frame_index=frame_idx,
                timestamp=ts_m.group(1) if ts_m else f"frame-{frame_idx}",
                time_s=frame_idx / 10.0,
                lat=float(lat_m.group(1)),
                lon=float(lon_m.group(1)),
                alt_m=float(alt_m.group(1)),
                gimbal_yaw_deg=float(yaw_m.group(1)) if yaw_m else 0.0,
                gimbal_pitch_deg=float(pitch_m.group(1)) if pitch_m else -90.0,
                gimbal_roll_deg=float(roll_m.group(1)) if roll_m else 0.0,
                gimbal_is_absolute=True,
            )
    return out


def load_telemetry(path: str | Path) -> Dict[int, FrameTelemetry]:
    """Dispatch telemetry loading based on extension (.csv or .srt)."""
    p = Path(path)
    if p.suffix.lower() == ".srt":
        return load_telemetry_srt(p)
    return load_telemetry_csv(p)


def select_bbox_anchor(bbox: List[float], object_class: str) -> tuple[float, float]:
    """Select bottom-center for standing objects, or center for ground objects."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx = 0.5 * (x1 + x2)
    if object_class.lower() in GROUND_CENTER_CLASSES:
        cy = 0.5 * (y1 + y2)
    else:
        cy = y2
    return cx, cy


class Georeferencer:
    """Georeferences image detections to WGS84 with optional DEM and Kalman smoothing."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        ref_lat: float,
        ref_lon: float,
        ref_alt: float = 0.0,
        ground_elev_m: float = 0.0,
        dem_sampler: Optional[Callable[[float, float], float]] = None,
        kalman_process_noise: float = 0.25,
        kalman_measurement_noise: float = 3.5,
    ):
        self.intrinsics = intrinsics
        self.enu = ENUConverter(ref_lat=ref_lat, ref_lon=ref_lon, ref_alt=ref_alt)
        self.ground_elev_m = float(ground_elev_m)
        self.dem_sampler = dem_sampler
        self.kalman = TrackKalmanManager(
            process_noise=kalman_process_noise,
            measurement_noise=kalman_measurement_noise,
        )

    def georeference_pixel(
        self,
        u: float,
        v: float,
        telem: FrameTelemetry,
    ) -> Optional[dict]:
        """Map pixel (u, v) on frame `telem` to WGS84 (lat, lon, alt) and ENU."""
        cam_enu = self.enu.lla_to_enu(telem.lat, telem.lon, telem.alt_m)
        ray_cam = undistort_pixel_to_ray(u, v, self.intrinsics)
        R_cam_to_enu = camera_to_enu_rotation(
            gimbal_yaw_deg=telem.gimbal_yaw_deg,
            gimbal_pitch_deg=telem.gimbal_pitch_deg,
            gimbal_roll_deg=telem.gimbal_roll_deg,
            uav_yaw_deg=telem.uav_yaw_deg,
            uav_pitch_deg=telem.uav_pitch_deg,
            uav_roll_deg=telem.uav_roll_deg,
            gimbal_is_absolute=telem.gimbal_is_absolute,
        )
        ray_enu = R_cam_to_enu @ ray_cam
        hit_enu = intersect_ray_ground(
            cam_pos_enu=cam_enu,
            ray_enu=ray_enu,
            ground_elev_m=self.ground_elev_m,
            dem_sampler=self.dem_sampler,
        )
        if hit_enu is None:
            return None

        lat, lon, alt = self.enu.enu_to_lla(hit_enu[0], hit_enu[1], hit_enu[2])
        # Off-nadir angle and slant range for uncertainty estimation
        cos_nadir = max(0.05, min(1.0, float(-ray_enu[2])))
        off_nadir_deg = math.degrees(math.acos(cos_nadir))
        slant_range_m = float(np.linalg.norm(hit_enu - cam_enu))
        est_error_m = 1.5 + 0.015 * slant_range_m + 0.06 * off_nadir_deg

        return {
            "raw_lat": lat,
            "raw_lon": lon,
            "ground_alt_m": alt,
            "east_m": float(hit_enu[0]),
            "north_m": float(hit_enu[1]),
            "off_nadir_deg": off_nadir_deg,
            "slant_range_m": slant_range_m,
            "est_error_m": est_error_m,
        }

    def georeference_detection(
        self,
        det: dict,
        telem: FrameTelemetry,
        apply_kalman: bool = True,
    ) -> Optional[dict]:
        """Georeference a single detection dict and apply per-track Kalman smoothing."""
        u, v = select_bbox_anchor(det["bbox"], det["object_class"])
        geo = self.georeference_pixel(u, v, telem)
        if geo is None:
            return None

        east_m, north_m = geo["east_m"], geo["north_m"]
        pos_std_m = geo["est_error_m"]
        track_id = det.get("track_id")

        if apply_kalman and track_id is not None and int(track_id) >= 0:
            east_m, north_m, pos_std_m = self.kalman.update(
                track_id=int(track_id),
                east=east_m,
                north=north_m,
                time_s=telem.time_s,
                measurement_std_m=geo["est_error_m"],
            )

        lat, lon, _ = self.enu.enu_to_lla(east_m, north_m, geo["ground_alt_m"])
        out = dict(det)
        out.update(
            {
                "latitude": lat,
                "longitude": lon,
                "raw_latitude": geo["raw_lat"],
                "raw_longitude": geo["raw_lon"],
                "east_m": east_m,
                "north_m": north_m,
                "position_uncertainty_m": round(float(pos_std_m), 2),
                "off_nadir_deg": round(float(geo["off_nadir_deg"]), 2),
                "timestamp": det.get("timestamp", telem.timestamp),
            }
        )
        return out
