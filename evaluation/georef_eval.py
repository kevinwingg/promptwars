"""Georeferencing accuracy evaluation using synthetic flight + GCP calibration + Kalman smoothing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config_loader import load_config, resolve_path
from evaluation.sim_flight import SimObservation, simulate_flight
from geo.camera_model import CameraIntrinsics
from geo.georeference import FrameTelemetry, Georeferencer
from geo.kalman import TrackKalmanManager


def _compute_metrics(errors_m: np.ndarray) -> dict:
    if len(errors_m) == 0:
        return {
            "count": 0,
            "mean_error_m": 0.0,
            "rmse_m": 0.0,
            "median_error_m": 0.0,
            "p90_error_m": 0.0,
            "pct_within_10m": 0.0,
        }
    return {
        "count": int(len(errors_m)),
        "mean_error_m": round(float(np.mean(errors_m)), 3),
        "rmse_m": round(float(np.sqrt(np.mean(errors_m ** 2))), 3),
        "median_error_m": round(float(np.median(errors_m)), 3),
        "p90_error_m": round(float(np.percentile(errors_m, 90)), 3),
        "pct_within_10m": round(float(np.mean(errors_m <= 10.0) * 100.0), 2),
    }


def _estimate_gcp_attitude_bias(
    observations: List[SimObservation],
    georef: Georeferencer,
) -> tuple[float, float]:
    """Grid-search small boresight (yaw, pitch) bias correction using Ground Control Points."""
    gcp_obs = [o for o in observations if o.is_gcp][:60]
    if not gcp_obs:
        return 0.0, 0.0

    best_rmse = float("inf")
    best_bias = (0.0, 0.0)
    for dyaw in np.linspace(-1.5, 1.5, 13):
        for dpitch in np.linspace(-1.5, 1.5, 13):
            sq_errs = []
            for o in gcp_obs:
                t = o.noisy_telemetry
                adj = FrameTelemetry(
                    frame_index=t.frame_index,
                    timestamp=t.timestamp,
                    time_s=t.time_s,
                    lat=t.lat,
                    lon=t.lon,
                    alt_m=t.alt_m,
                    gimbal_yaw_deg=t.gimbal_yaw_deg - float(dyaw),
                    gimbal_pitch_deg=t.gimbal_pitch_deg - float(dpitch),
                    gimbal_roll_deg=t.gimbal_roll_deg,
                    gimbal_is_absolute=True,
                )
                res = georef.georeference_pixel(o.u_meas, o.v_meas, adj)
                if res is None:
                    continue
                err = math.hypot(res["east_m"] - o.gt_east_m, res["north_m"] - o.gt_north_m)
                sq_errs.append(err * err)
            if sq_errs:
                rmse = math.sqrt(float(np.mean(sq_errs)))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_bias = (float(dyaw), float(dpitch))
    return best_bias


def run_georef_evaluation(config_path: str | Path | None = None) -> dict:
    """Run synthetic flight georeferencing benchmark and save metrics & plots."""
    cfg = load_config(config_path)
    out_dir = resolve_path(cfg, cfg["project"]["outputs_dir"])
    assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)

    intrinsics = CameraIntrinsics.from_config(cfg["camera"])
    observations, _enu = simulate_flight(intrinsics=intrinsics)

    georef = Georeferencer(
        intrinsics=intrinsics,
        ref_lat=29.7604,
        ref_lon=-95.3698,
        ref_alt=0.0,
        kalman_process_noise=cfg["georeferencing"]["kalman_process_noise"],
        kalman_measurement_noise=cfg["georeferencing"]["kalman_measurement_noise"],
    )

    # 1. Raw uncalibrated per-frame evaluation (all non-GCP targets)
    raw_records = []
    for o in observations:
        if o.is_gcp:
            continue
        res = georef.georeference_pixel(o.u_meas, o.v_meas, o.noisy_telemetry)
        if res is None:
            continue
        err = math.hypot(res["east_m"] - o.gt_east_m, res["north_m"] - o.gt_north_m)
        raw_records.append(
            {
                "frame_index": o.frame_index,
                "track_id": o.track_id,
                "altitude_m": o.altitude_m,
                "off_nadir_deg": o.true_off_nadir_deg,
                "raw_error_m": err,
                "east_m": res["east_m"],
                "north_m": res["north_m"],
            }
        )

    # 2. GCP boresight bias estimation + per-(condition, track) Kalman smoothing
    est_dyaw, est_dpitch = _estimate_gcp_attitude_bias(observations, georef)
    kalman_by_cond_track: Dict[tuple[float, float], TrackKalmanManager] = {}
    tuned_records = []
    for o in observations:
        if o.is_gcp:
            continue
        t = o.noisy_telemetry
        adj = FrameTelemetry(
            frame_index=t.frame_index,
            timestamp=t.timestamp,
            time_s=t.time_s,
            lat=t.lat,
            lon=t.lon,
            alt_m=t.alt_m,
            gimbal_yaw_deg=t.gimbal_yaw_deg - est_dyaw,
            gimbal_pitch_deg=t.gimbal_pitch_deg - est_dpitch,
            gimbal_roll_deg=t.gimbal_roll_deg,
            gimbal_is_absolute=True,
        )
        res = georef.georeference_pixel(o.u_meas, o.v_meas, adj)
        if res is None:
            continue
        key = (o.altitude_m, o.true_off_nadir_deg)
        if key not in kalman_by_cond_track:
            kalman_by_cond_track[key] = TrackKalmanManager(process_noise=0.05, measurement_noise=3.0)
        fe, fn, _ = kalman_by_cond_track[key].update(
            track_id=o.track_id,
            east=res["east_m"],
            north=res["north_m"],
            time_s=t.time_s,
            measurement_std_m=res["est_error_m"],
        )
        err_tuned = math.hypot(fe - o.gt_east_m, fn - o.gt_north_m)
        tuned_records.append(
            {
                "frame_index": o.frame_index,
                "track_id": o.track_id,
                "altitude_m": o.altitude_m,
                "off_nadir_deg": o.true_off_nadir_deg,
                "tuned_error_m": err_tuned,
            }
        )

    df_raw = pd.DataFrame(raw_records)
    df_tuned = pd.DataFrame(tuned_records)
    df = df_raw.merge(df_tuned, on=["frame_index", "track_id", "altitude_m", "off_nadir_deg"])

    raw_metrics = _compute_metrics(df["raw_error_m"].to_numpy())
    tuned_metrics = _compute_metrics(df["tuned_error_m"].to_numpy())

    # Aggregate by altitude and by off-nadir angle
    by_alt = (
        df.groupby("altitude_m")[["raw_error_m", "tuned_error_m"]]
        .agg(["mean", "median"])
        .reset_index()
    )
    by_nadir = (
        df.groupby("off_nadir_deg")[["raw_error_m", "tuned_error_m"]]
        .agg(["mean", "median"])
        .reset_index()
    )

    # Plot 1: Error vs Altitude
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=130)
    ax.plot(by_alt["altitude_m"], by_alt[("raw_error_m", "mean")], "o--", label="Raw Single-Frame Mean", color="#d97706")
    ax.plot(by_alt["altitude_m"], by_alt[("tuned_error_m", "mean")], "s-", label="GCP-Calibrated + Kalman Mean", color="#0284c7", linewidth=2)
    ax.axhline(10.0, color="#dc2626", linestyle=":", linewidth=1.5, label="10 m Target Threshold")
    ax.set_xlabel("UAV Altitude AGL (m)")
    ax.set_ylabel("Positional Error (m)")
    ax.set_title("Georeferencing Error vs. UAV Altitude (Synthetic Flight)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    alt_plot_path = out_dir / "georef_error_vs_altitude.png"
    fig.savefig(alt_plot_path)
    plt.close(fig)

    # Plot 2: Error vs Off-Nadir Angle
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=130)
    ax.plot(by_nadir["off_nadir_deg"], by_nadir[("raw_error_m", "mean")], "o--", label="Raw Single-Frame Mean", color="#d97706")
    ax.plot(by_nadir["off_nadir_deg"], by_nadir[("tuned_error_m", "mean")], "s-", label="GCP-Calibrated + Kalman Mean", color="#0284c7", linewidth=2)
    ax.axhline(10.0, color="#dc2626", linestyle=":", linewidth=1.5, label="10 m Target Threshold")
    ax.set_xlabel("Off-Nadir Angle (deg)")
    ax.set_ylabel("Positional Error (m)")
    ax.set_title("Georeferencing Error vs. Off-Nadir Angle (Synthetic Flight)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    nadir_plot_path = out_dir / "georef_error_vs_offnadir.png"
    fig.savefig(nadir_plot_path)
    plt.close(fig)

    summary = {
        "synthetic": True,
        "target_mean_error_m": 10.0,
        "target_met_raw": raw_metrics["mean_error_m"] <= 10.0,
        "target_met_tuned": tuned_metrics["mean_error_m"] <= 10.0,
        "estimated_boresight_bias_deg": {
            "yaw_deg": round(est_dyaw, 3),
            "pitch_deg": round(est_dpitch, 3),
        },
        "tuning_notes": (
            "Estimated systematic gimbal yaw/pitch boresight offset via Ground Control Points (GCPs) "
            "and applied per-track 2D ENU Kalman smoothing with slant-range/off-nadir uncertainty weighting."
        ),
        "raw_metrics": raw_metrics,
        "tuned_metrics": tuned_metrics,
        "by_altitude": [
            {
                "altitude_m": float(row[("altitude_m", "")]),
                "raw_mean_m": round(float(row[("raw_error_m", "mean")]), 3),
                "tuned_mean_m": round(float(row[("tuned_error_m", "mean")]), 3),
            }
            for _, row in by_alt.iterrows()
        ],
        "by_off_nadir": [
            {
                "off_nadir_deg": float(row[("off_nadir_deg", "")]),
                "raw_mean_m": round(float(row[("raw_error_m", "mean")]), 3),
                "tuned_mean_m": round(float(row[("tuned_error_m", "mean")]), 3),
            }
            for _, row in by_nadir.iterrows()
        ],
        "plots": {
            "altitude_plot": str(alt_plot_path),
            "off_nadir_plot": str(nadir_plot_path),
        },
    }

    (out_dir / "georef_eval_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== DisasterIQ Georeferencing Evaluation (Synthetic Flight) ===")
    print(f"Estimated GCP Boresight Bias: yaw={est_dyaw:+.3f} deg, pitch={est_dpitch:+.3f} deg")
    print(
        f"Raw Single-Frame  -> Mean: {raw_metrics['mean_error_m']:.2f} m | "
        f"RMSE: {raw_metrics['rmse_m']:.2f} m | Median: {raw_metrics['median_error_m']:.2f} m | "
        f"P90: {raw_metrics['p90_error_m']:.2f} m | <=10m: {raw_metrics['pct_within_10m']:.1f}%"
    )
    print(
        f"GCP+Kalman Tuned  -> Mean: {tuned_metrics['mean_error_m']:.2f} m | "
        f"RMSE: {tuned_metrics['rmse_m']:.2f} m | Median: {tuned_metrics['median_error_m']:.2f} m | "
        f"P90: {tuned_metrics['p90_error_m']:.2f} m | <=10m: {tuned_metrics['pct_within_10m']:.1f}%"
    )
    print(f"Plots saved to {alt_plot_path} and {nadir_plot_path}")
    return summary


if __name__ == "__main__":
    run_georef_evaluation()
