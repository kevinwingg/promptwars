"""Synthetic UAV flight simulator with Ground Control Points (GCPs) and realistic noise."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np

from geo.camera_model import (
    CameraIntrinsics,
    ENUConverter,
    camera_to_enu_rotation,
    project_enu_to_pixel,
)
from geo.georeference import FrameTelemetry


@dataclass
class SimObservation:
    frame_index: int
    track_id: int
    object_class: str
    is_gcp: bool
    u_meas: float
    v_meas: float
    gt_east_m: float
    gt_north_m: float
    gt_lat: float
    gt_lon: float
    altitude_m: float
    true_off_nadir_deg: float
    noisy_telemetry: FrameTelemetry


def simulate_flight(
    intrinsics: CameraIntrinsics,
    ref_lat: float = 29.7604,
    ref_lon: float = -95.3698,
    altitudes_m: Tuple[float, ...] = (60.0, 90.0, 120.0, 150.0, 180.0),
    off_nadir_angles_deg: Tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 55.0),
    frames_per_condition: int = 12,
    gnss_horiz_std_m: float = 1.8,
    gnss_vert_std_m: float = 2.0,
    attitude_std_deg: float = 0.55,
    pixel_noise_std_px: float = 2.0,
    systematic_pitch_bias_deg: float = 0.6,
    systematic_yaw_bias_deg: float = -0.5,
    seed: int = 42,
) -> Tuple[List[SimObservation], ENUConverter]:
    """Simulate UAV passes across altitudes and off-nadir angles observing GCPs & targets.

    Includes both zero-mean random noise (GNSS, IMU attitude, pixel localization) and
    a small systematic gimbal boresight bias that GCP calibration can estimate and remove.
    """
    rng = np.random.default_rng(seed)
    enu = ENUConverter(ref_lat=ref_lat, ref_lon=ref_lon, ref_alt=0.0)

    # Place 12 ground targets (4 GCPs + 8 field targets) on a local grid
    targets: List[Tuple[int, str, bool, float, float]] = []
    tid = 0
    for ix, ex in enumerate([-45.0, -15.0, 15.0, 45.0]):
        for iy, ny in enumerate([-30.0, 0.0, 30.0]):
            is_gcp = (ix in (0, 3)) and (iy in (0, 2))
            cls = "gcp" if is_gcp else ("car" if tid % 2 == 0 else "person")
            targets.append((tid, cls, is_gcp, ex, ny))
            tid += 1

    observations: List[SimObservation] = []
    frame_idx = 0

    for alt_m in altitudes_m:
        for off_nadir_deg in off_nadir_angles_deg:
            # Position UAV southward of origin so camera pitched forward views targets at off_nadir_deg
            pitch_deg = -90.0 + off_nadir_deg
            horiz_offset_m = alt_m * math.tan(math.radians(off_nadir_deg))

            for sub in range(frames_per_condition):
                frac = sub / max(1, frames_per_condition - 1)
                true_uav_e = -25.0 + 50.0 * frac
                true_uav_n = -horiz_offset_m
                true_uav_u = alt_m
                true_yaw = 0.0
                true_pitch = pitch_deg
                true_roll = 0.0

                cam_enu = np.array([true_uav_e, true_uav_n, true_uav_u], dtype=np.float64)
                R_true = camera_to_enu_rotation(
                    gimbal_yaw_deg=true_yaw,
                    gimbal_pitch_deg=true_pitch,
                    gimbal_roll_deg=true_roll,
                    gimbal_is_absolute=True,
                )

                # Noisy measured telemetry (what the onboard logger records)
                meas_e = true_uav_e + float(rng.normal(0.0, gnss_horiz_std_m))
                meas_n = true_uav_n + float(rng.normal(0.0, gnss_horiz_std_m))
                meas_u = true_uav_u + float(rng.normal(0.0, gnss_vert_std_m))
                meas_lat, meas_lon, meas_alt = enu.enu_to_lla(meas_e, meas_n, meas_u)

                meas_yaw = true_yaw + systematic_yaw_bias_deg + float(rng.normal(0.0, attitude_std_deg))
                meas_pitch = true_pitch + systematic_pitch_bias_deg + float(rng.normal(0.0, attitude_std_deg))
                meas_roll = true_roll + float(rng.normal(0.0, attitude_std_deg))

                telem = FrameTelemetry(
                    frame_index=frame_idx,
                    timestamp=f"2026-12-01T09:10:{frame_idx % 60:02d}Z",
                    time_s=frame_idx * 0.1,
                    lat=meas_lat,
                    lon=meas_lon,
                    alt_m=meas_alt,
                    gimbal_yaw_deg=meas_yaw,
                    gimbal_pitch_deg=meas_pitch,
                    gimbal_roll_deg=meas_roll,
                    gimbal_is_absolute=True,
                )

                for obj_id, cls, is_gcp, ge, gn in targets:
                    px = project_enu_to_pixel(
                        np.array([ge, gn, 0.0], dtype=np.float64),
                        cam_enu,
                        R_true,
                        intrinsics,
                    )
                    if px is None:
                        continue
                    u_true, v_true = px
                    if not (0 <= u_true < intrinsics.width and 0 <= v_true < intrinsics.height):
                        continue

                    u_meas = float(np.clip(u_true + rng.normal(0.0, pixel_noise_std_px), 0, intrinsics.width - 1))
                    v_meas = float(np.clip(v_true + rng.normal(0.0, pixel_noise_std_px), 0, intrinsics.height - 1))
                    gt_lat, gt_lon, _ = enu.enu_to_lla(ge, gn, 0.0)

                    observations.append(
                        SimObservation(
                            frame_index=frame_idx,
                            track_id=obj_id,
                            object_class=cls,
                            is_gcp=is_gcp,
                            u_meas=u_meas,
                            v_meas=v_meas,
                            gt_east_m=ge,
                            gt_north_m=gn,
                            gt_lat=gt_lat,
                            gt_lon=gt_lon,
                            altitude_m=alt_m,
                            true_off_nadir_deg=off_nadir_deg,
                            noisy_telemetry=telem,
                        )
                    )
                frame_idx += 1

    return observations, enu
