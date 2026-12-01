"""Pinhole camera model with lens distortion, ENU<->WGS84 transforms, and ray-ground intersection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence
import math
import numpy as np
import cv2
from pyproj import Transformer


# WGS84 ellipsoid constants for exact ECEF <-> ENU rotation
_ECEF_FROM_LLA = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
_LLA_FROM_ECEF = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)

# Camera frame (X=right, Y=down, Z=forward) -> Body FRD (X=forward, Y=right, Z=down)
_R_CAM_TO_BODY = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# NED (N, E, D) -> ENU (E, N, U)
_R_NED_TO_ENU = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


@dataclass
class CameraIntrinsics:
    """Camera intrinsic matrix and Brown-Conrady distortion coefficients."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_sensor_spec(
        cls,
        width: int,
        height: int,
        focal_length_mm: float,
        sensor_width_mm: float,
        sensor_height_mm: float,
        dist_coeffs: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0),
    ) -> "CameraIntrinsics":
        fx = focal_length_mm * (width / sensor_width_mm)
        fy = focal_length_mm * (height / sensor_height_mm)
        cx = width / 2.0
        cy = height / 2.0
        d = tuple(float(v) for v in dist_coeffs)
        if len(d) < 5:
            d = d + (0.0,) * (5 - len(d))
        return cls(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy, dist_coeffs=d[:5])

    @classmethod
    def from_config(cls, cam_cfg: dict) -> "CameraIntrinsics":
        if "fx" in cam_cfg and "fy" in cam_cfg:
            d = tuple(float(v) for v in cam_cfg.get("dist_coeffs", [0, 0, 0, 0, 0]))
            if len(d) < 5:
                d = d + (0.0,) * (5 - len(d))
            return cls(
                width=int(cam_cfg["width"]),
                height=int(cam_cfg["height"]),
                fx=float(cam_cfg["fx"]),
                fy=float(cam_cfg["fy"]),
                cx=float(cam_cfg.get("cx", cam_cfg["width"] / 2.0)),
                cy=float(cam_cfg.get("cy", cam_cfg["height"] / 2.0)),
                dist_coeffs=d[:5],
            )
        return cls.from_sensor_spec(
            width=int(cam_cfg["width"]),
            height=int(cam_cfg["height"]),
            focal_length_mm=float(cam_cfg["focal_length_mm"]),
            sensor_width_mm=float(cam_cfg["sensor_width_mm"]),
            sensor_height_mm=float(cam_cfg["sensor_height_mm"]),
            dist_coeffs=cam_cfg.get("dist_coeffs", [0, 0, 0, 0, 0]),
        )

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def D(self) -> np.ndarray:
        return np.array(self.dist_coeffs, dtype=np.float64)


class ENUConverter:
    """Exact WGS84 LLA <-> local ENU converter using pyproj ECEF transforms."""

    def __init__(self, ref_lat: float, ref_lon: float, ref_alt: float = 0.0):
        self.ref_lat = float(ref_lat)
        self.ref_lon = float(ref_lon)
        self.ref_alt = float(ref_alt)

        x0, y0, z0 = _ECEF_FROM_LLA.transform(self.ref_lon, self.ref_lat, self.ref_alt)
        self._ref_ecef = np.array([x0, y0, z0], dtype=np.float64)

        lat_r = math.radians(self.ref_lat)
        lon_r = math.radians(self.ref_lon)
        s_lat, c_lat = math.sin(lat_r), math.cos(lat_r)
        s_lon, c_lon = math.sin(lon_r), math.cos(lon_r)

        # ECEF -> ENU rotation
        self._R_ecef_to_enu = np.array(
            [
                [-s_lon, c_lon, 0.0],
                [-s_lat * c_lon, -s_lat * s_lon, c_lat],
                [c_lat * c_lon, c_lat * s_lon, s_lat],
            ],
            dtype=np.float64,
        )

    def lla_to_enu(self, lat: float, lon: float, alt: float = 0.0) -> np.ndarray:
        x, y, z = _ECEF_FROM_LLA.transform(float(lon), float(lat), float(alt))
        diff = np.array([x, y, z], dtype=np.float64) - self._ref_ecef
        return self._R_ecef_to_enu @ diff

    def enu_to_lla(self, east: float, north: float, up: float = 0.0) -> tuple[float, float, float]:
        enu = np.array([float(east), float(north), float(up)], dtype=np.float64)
        ecef = self._ref_ecef + self._R_ecef_to_enu.T @ enu
        lon, lat, alt = _LLA_FROM_ECEF.transform(ecef[0], ecef[1], ecef[2])
        return float(lat), float(lon), float(alt)


def euler_zyx_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Aerospace ZYX rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll) in NED.

    Conventions (NED body frame: X=Forward, Y=Right, Z=Down):
    - yaw=0: facing North; +90 deg: facing East
    - pitch=0: level horizon; -90 deg: nadir (pointing straight down)
    - roll=0: wings level; +roll: right wing down
    """
    psi = math.radians(yaw_deg)
    theta = math.radians(pitch_deg)
    phi = math.radians(roll_deg)

    cy, sy = math.cos(psi), math.sin(psi)
    cp, sp = math.cos(theta), math.sin(theta)
    cr, sr = math.cos(phi), math.sin(phi)

    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return Rz @ Ry @ Rx


def camera_to_enu_rotation(
    gimbal_yaw_deg: float,
    gimbal_pitch_deg: float,
    gimbal_roll_deg: float,
    uav_yaw_deg: float = 0.0,
    uav_pitch_deg: float = 0.0,
    uav_roll_deg: float = 0.0,
    gimbal_is_absolute: bool = True,
) -> np.ndarray:
    """Compute 3x3 rotation matrix mapping camera-frame vectors into ENU."""
    if gimbal_is_absolute:
        R_body_to_ned = euler_zyx_matrix(gimbal_yaw_deg, gimbal_pitch_deg, gimbal_roll_deg)
    else:
        R_uav = euler_zyx_matrix(uav_yaw_deg, uav_pitch_deg, uav_roll_deg)
        R_gimbal = euler_zyx_matrix(gimbal_yaw_deg, gimbal_pitch_deg, gimbal_roll_deg)
        R_body_to_ned = R_uav @ R_gimbal
    return _R_NED_TO_ENU @ R_body_to_ned @ _R_CAM_TO_BODY


def undistort_pixel_to_ray(u: float, v: float, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Undistort image pixel (u, v) and return unit ray in camera coordinates."""
    pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
    undist = cv2.undistortPoints(pts, intrinsics.K, intrinsics.D)
    xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
    ray = np.array([xn, yn, 1.0], dtype=np.float64)
    return ray / np.linalg.norm(ray)


def project_enu_to_pixel(
    point_enu: np.ndarray,
    cam_pos_enu: np.ndarray,
    R_cam_to_enu: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> Optional[tuple[float, float]]:
    """Project a 3D ENU point to distorted image pixel coordinates (u, v)."""
    p_cam = R_cam_to_enu.T @ (np.asarray(point_enu, dtype=np.float64) - np.asarray(cam_pos_enu, dtype=np.float64))
    if p_cam[2] <= 0.5:
        return None
    pts_3d = p_cam.reshape(1, 1, 3)
    img_pts, _ = cv2.projectPoints(
        pts_3d,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        intrinsics.K,
        intrinsics.D,
    )
    u, v = float(img_pts[0, 0, 0]), float(img_pts[0, 0, 1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return u, v


def intersect_ray_ground(
    cam_pos_enu: np.ndarray,
    ray_enu: np.ndarray,
    ground_elev_m: float = 0.0,
    dem_sampler: Optional[Callable[[float, float], float]] = None,
    max_range_m: float = 5000.0,
) -> Optional[np.ndarray]:
    """Intersect a unit ENU ray from cam_pos_enu with a flat plane or DEM surface."""
    ray = np.asarray(ray_enu, dtype=np.float64)
    ray = ray / np.linalg.norm(ray)
    cam = np.asarray(cam_pos_enu, dtype=np.float64)

    # Ray must point downward relative to ground
    if ray[2] >= -1e-3:
        return None

    if dem_sampler is None:
        t = (ground_elev_m - cam[2]) / ray[2]
        if t <= 0.0 or t > max_range_m:
            return None
        return cam + t * ray

    # Ray-marching + bisection for arbitrary DEM terrain
    step = 5.0
    t_prev = 0.0
    p_prev = cam.copy()
    h_prev = p_prev[2] - dem_sampler(p_prev[0], p_prev[1])

    t = step
    while t <= max_range_m:
        p = cam + t * ray
        h = p[2] - dem_sampler(p[0], p[1])
        if h <= 0.0:
            # Bisection between t_prev and t
            lo, hi = t_prev, t
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                pm = cam + mid * ray
                hm = pm[2] - dem_sampler(pm[0], pm[1])
                if hm > 0.0:
                    lo = mid
                else:
                    hi = mid
            return cam + 0.5 * (lo + hi) * ray
        t_prev, h_prev = t, h
        t += step

    return None
