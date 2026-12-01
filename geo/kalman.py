"""Per-track 2D ENU Kalman filter and cross-track spatial deduplication."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


@dataclass
class TrackState:
    """Constant-velocity 2D ENU Kalman state: [east, north, ve, vn]."""

    x: np.ndarray  # shape (4,)
    P: np.ndarray  # shape (4, 4)
    last_time_s: float
    updates: int = 0


class TrackKalmanManager:
    """Maintains an independent 2D constant-velocity Kalman filter per track_id."""

    def __init__(
        self,
        process_noise: float = 0.25,
        measurement_noise: float = 3.5,
    ):
        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self.tracks: Dict[int, TrackState] = {}

    def update(
        self,
        track_id: int,
        east: float,
        north: float,
        time_s: float,
        measurement_std_m: float | None = None,
    ) -> tuple[float, float, float]:
        """Update Kalman filter for track_id with noisy (east, north) observation.

        Returns (filtered_east, filtered_north, position_std_m).
        """
        z = np.array([float(east), float(north)], dtype=np.float64)
        r_std = float(measurement_std_m) if measurement_std_m is not None else self.r
        R = np.eye(2, dtype=np.float64) * (r_std ** 2)

        if track_id not in self.tracks:
            x0 = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
            P0 = np.diag([r_std ** 2, r_std ** 2, 4.0, 4.0])
            self.tracks[track_id] = TrackState(x=x0, P=P0, last_time_s=time_s, updates=1)
            return float(x0[0]), float(x0[1]), float(math.sqrt(P0[0, 0] + P0[1, 1]))

        st = self.tracks[track_id]
        dt = max(1e-3, float(time_s) - st.last_time_s)

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q2 = self.q ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt / 2.0
        dt4 = dt2 * dt2 / 4.0
        Q = np.array(
            [
                [dt4 * q2, 0.0, dt3 * q2, 0.0],
                [0.0, dt4 * q2, 0.0, dt3 * q2],
                [dt3 * q2, 0.0, dt2 * q2, 0.0],
                [0.0, dt3 * q2, 0.0, dt2 * q2],
            ],
            dtype=np.float64,
        )

        # Predict
        x_pred = F @ st.x
        P_pred = F @ st.P @ F.T + Q

        # Update
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        y = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)

        st.x = x_pred + K @ y
        I = np.eye(4, dtype=np.float64)
        st.P = (I - K @ H) @ P_pred
        st.last_time_s = float(time_s)
        st.updates += 1

        pos_std = math.sqrt(max(0.0, float(st.P[0, 0] + st.P[1, 1])))
        return float(st.x[0]), float(st.x[1]), pos_std

    def get_track_position(self, track_id: int) -> tuple[float, float] | None:
        st = self.tracks.get(track_id)
        if st is None:
            return None
        return float(st.x[0]), float(st.x[1])


def deduplicate_georeferenced_objects(
    records: List[dict],
    distance_threshold_m: float = 4.0,
) -> List[dict]:
    """Merge detections across tracks/frames that refer to the same physical object.

    Groups by (object_class) and merges records whose ENU coordinates are within
    `distance_threshold_m` (keeping the highest-confidence / most-observed representative
    while preserving frame-level metadata).
    """
    if not records:
        return []

    # First aggregate per track_id (taking final smoothed position & highest confidence)
    by_track: Dict[tuple[str, int], List[dict]] = {}
    untracked: List[dict] = []
    for rec in records:
        tid = rec.get("track_id")
        if tid is not None and int(tid) >= 0:
            key = (str(rec["object_class"]), int(tid))
            by_track.setdefault(key, []).append(rec)
        else:
            untracked.append(rec)

    candidates: List[dict] = []
    for (_cls, _tid), grp in by_track.items():
        grp_sorted = sorted(grp, key=lambda r: (r.get("frame_index", 0), r.get("confidence", 0.0)))
        last = dict(grp_sorted[-1])
        last["observation_count"] = len(grp_sorted)
        last["confidence"] = float(max(r.get("confidence", 0.0) for r in grp_sorted))
        candidates.append(last)

    for rec in untracked:
        r_copy = dict(rec)
        r_copy["observation_count"] = 1
        candidates.append(r_copy)

    # Spatial merge across tracks of the same class
    merged: List[dict] = []
    used = [False] * len(candidates)
    # Sort descending by observation_count * confidence
    candidates.sort(
        key=lambda r: (r.get("observation_count", 1), r.get("confidence", 0.0)),
        reverse=True,
    )

    for i, base in enumerate(candidates):
        if used[i]:
            continue
        used[i] = True
        e_i = float(base.get("east_m", 0.0))
        n_i = float(base.get("north_m", 0.0))
        merged_count = int(base.get("observation_count", 1))
        for j in range(i + 1, len(candidates)):
            if used[j]:
                continue
            cand = candidates[j]
            if cand["object_class"] != base["object_class"]:
                continue
            # Only merge static or duplicate tracks if within distance_threshold_m
            e_j = float(cand.get("east_m", 0.0))
            n_j = float(cand.get("north_m", 0.0))
            if math.hypot(e_i - e_j, n_i - n_j) <= distance_threshold_m:
                used[j] = True
                merged_count += int(cand.get("observation_count", 1))
        base["observation_count"] = merged_count
        merged.append(base)

    return merged
