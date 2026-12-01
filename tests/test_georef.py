"""Unit tests for camera geometry, lens undistortion, DEM ray-casting, and Kalman smoothing."""

from __future__ import annotations

import math
import numpy as np

from geo.camera_model import (
    CameraIntrinsics,
    ENUConverter,
    camera_to_enu_rotation,
    intersect_ray_ground,
    project_enu_to_pixel,
    undistort_pixel_to_ray,
)
from geo.georeference import FrameTelemetry, Georeferencer, select_bbox_anchor
from geo.kalman import TrackKalmanManager


def test_nadir_center_pixel_known_answer():
    intr = CameraIntrinsics(width=1280, height=720, fx=1000.0, fy=1000.0, cx=640.0, cy=360.0)
    georef = Georeferencer(intrinsics=intr, ref_lat=29.7604, ref_lon=-95.3698, ref_alt=0.0)
    telem = FrameTelemetry(
        frame_index=0,
        timestamp="2026-12-01T00:00:00Z",
        time_s=0.0,
        lat=29.7604,
        lon=-95.3698,
        alt_m=100.0,
        gimbal_yaw_deg=0.0,
        gimbal_pitch_deg=-90.0,
        gimbal_roll_deg=0.0,
    )
    res = georef.georeference_pixel(640.0, 360.0, telem)
    assert res is not None
    assert abs(res["east_m"]) < 1e-4
    assert abs(res["north_m"]) < 1e-4
    assert abs(res["raw_lat"] - 29.7604) < 1e-7
    assert abs(res["raw_lon"] - (-95.3698)) < 1e-7


def test_oblique_north_and_east_known_answers():
    intr = CameraIntrinsics(width=1280, height=720, fx=1000.0, fy=1000.0, cx=640.0, cy=360.0)
    georef = Georeferencer(intrinsics=intr, ref_lat=29.7604, ref_lon=-95.3698, ref_alt=0.0)

    # Pitch -45 deg, yaw 0 deg (pointing North and 45 deg down) from 100m altitude -> hits North = +100m
    t_north = FrameTelemetry(
        frame_index=0, timestamp="t", time_s=0.0,
        lat=29.7604, lon=-95.3698, alt_m=100.0,
        gimbal_yaw_deg=0.0, gimbal_pitch_deg=-45.0, gimbal_roll_deg=0.0,
    )
    res_n = georef.georeference_pixel(640.0, 360.0, t_north)
    assert res_n is not None
    assert abs(res_n["east_m"]) < 1e-3
    assert abs(res_n["north_m"] - 100.0) < 1e-3

    # Pitch -45 deg, yaw +90 deg (pointing East and 45 deg down) from 100m altitude -> hits East = +100m
    t_east = FrameTelemetry(
        frame_index=1, timestamp="t", time_s=0.1,
        lat=29.7604, lon=-95.3698, alt_m=100.0,
        gimbal_yaw_deg=90.0, gimbal_pitch_deg=-45.0, gimbal_roll_deg=0.0,
    )
    res_e = georef.georeference_pixel(640.0, 360.0, t_east)
    assert res_e is not None
    assert abs(res_e["east_m"] - 100.0) < 1e-3
    assert abs(res_e["north_m"]) < 1e-3


def test_projection_undistortion_roundtrip_with_distortion():
    intr = CameraIntrinsics(
        width=1280, height=720, fx=1050.0, fy=1050.0, cx=640.0, cy=360.0,
        dist_coeffs=(-0.12, 0.03, 0.001, -0.001, 0.0),
    )
    cam_enu = np.array([10.0, -20.0, 120.0], dtype=np.float64)
    R = camera_to_enu_rotation(gimbal_yaw_deg=35.0, gimbal_pitch_deg=-65.0, gimbal_roll_deg=2.5)
    target_enu = np.array([55.0, 32.0, 0.0], dtype=np.float64)

    px = project_enu_to_pixel(target_enu, cam_enu, R, intr)
    assert px is not None
    ray_cam = undistort_pixel_to_ray(px[0], px[1], intr)
    hit = intersect_ray_ground(cam_enu, R @ ray_cam, ground_elev_m=0.0)
    assert hit is not None
    err = float(np.linalg.norm(hit[:2] - target_enu[:2]))
    assert err < 0.05


def test_dem_intersection_sloped_plane():
    # DEM height = 10.0 + 0.1 * east
    dem = lambda e, n: 10.0 + 0.1 * e
    cam = np.array([0.0, 0.0, 110.0], dtype=np.float64)
    ray = np.array([0.0, 0.0, -1.0], dtype=np.float64)  # straight down at E=0 -> DEM(0,0)=10m
    hit = intersect_ray_ground(cam, ray, dem_sampler=dem)
    assert hit is not None
    assert abs(hit[2] - 10.0) < 0.05


def test_kalman_filter_reduces_noise():
    rng = np.random.default_rng(7)
    km = TrackKalmanManager(process_noise=0.05, measurement_noise=4.0)
    true_e, true_n = 42.0, -18.0
    raw_errs = []
    filt_e, filt_n = 0.0, 0.0
    for k in range(30):
        me = true_e + float(rng.normal(0.0, 4.0))
        mn = true_n + float(rng.normal(0.0, 4.0))
        raw_errs.append(math.hypot(me - true_e, mn - true_n))
        filt_e, filt_n, _ = km.update(track_id=1, east=me, north=mn, time_s=k * 0.1)

    final_err = math.hypot(filt_e - true_e, filt_n - true_n)
    assert final_err < float(np.mean(raw_errs))


def test_bbox_anchor_selection():
    assert select_bbox_anchor([10, 20, 30, 60], "person") == (20.0, 60.0)
    assert select_bbox_anchor([10, 20, 30, 60], "road") == (20.0, 40.0)
