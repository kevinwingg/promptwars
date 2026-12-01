"""End-to-end DisasterIQ pipeline orchestrating agents, video annotation, GeoJSON/CSV, map, and reports."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import pandas as pd

from agents.coordinator import build_disasteriq_graph
from app.map_gen import build_interactive_map
from app.report_gen import generate_incident_reports
from config_loader import load_config, resolve_path


CLASS_COLORS = {
    "person": (0, 215, 255),
    "car": (60, 80, 240),
    "truck": (245, 245, 245),
    "bus": (0, 200, 255),
    "building": (200, 140, 60),
    "boat": (255, 165, 0),
}


def _transcode_mp4_h264(src_path: Path) -> None:
    """Re-encode an OpenCV mp4v file to browser-playable H.264 (yuv420p) using PyAV."""
    try:
        import av
    except Exception:
        return
    tmp_path = src_path.with_suffix(".h264.tmp.mp4")
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        return
    fps = int(round(cap.get(cv2.CAP_PROP_FPS) or 10))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        container = av.open(str(tmp_path), mode="w")
        stream = container.add_stream("libx264", rate=max(1, fps))
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "24"}
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        cap.release()
        tmp_path.replace(src_path)
    except Exception:
        cap.release()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def render_annotated_video(
    uav_video_path: str | Path,
    frame_georef_records: List[dict],
    out_video_path: str | Path,
) -> Path:
    """Draw bboxes, class, track ID, confidence, and live WGS84 coordinates onto UAV video (single-pass H.264)."""
    by_frame: Dict[int, List[dict]] = defaultdict(list)
    for rec in frame_georef_records:
        by_frame[int(rec["frame_index"])].append(rec)

    cap = cv2.VideoCapture(str(uav_video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {uav_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(out_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    av_container = None
    av_stream = None
    cv_writer = None
    try:
        import av
        av_container = av.open(str(out_path), mode="w")
        av_stream = av_container.add_stream("libx264", rate=max(1, int(round(fps))))
        av_stream.width = w
        av_stream.height = h
        av_stream.pix_fmt = "yuv420p"
        av_stream.options = {"preset": "ultrafast", "crf": "24"}
    except Exception:
        av_container = None
        cv_writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    f_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        dets = by_frame.get(f_idx, [])
        cv2.rectangle(frame, (0, 0), (w, 34), (15, 23, 42), -1)
        cv2.putText(
            frame,
            f"DisasterIQ Live Geo-Tracking | Frame {f_idx:03d} | Objects: {len(dets)}",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (248, 250, 252),
            2,
        )

        for d in dets:
            x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
            cls = str(d["object_class"])
            col = CLASS_COLORS.get(cls, (0, 255, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            label = f"{cls} #{d['track_id']} {d['confidence']:.2f}"
            geo_lbl = f"{d['latitude']:.5f}, {d['longitude']:.5f}"
            ty = max(50, y1 - 18)
            cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            cv2.putText(frame, geo_lbl, (x1, ty + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (226, 232, 240), 1, cv2.LINE_AA)

        if av_container is not None and av_stream is not None:
            import av
            av_frame = av.VideoFrame.from_ndarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), format="rgb24")
            for packet in av_stream.encode(av_frame):
                av_container.mux(packet)
        elif cv_writer is not None:
            cv_writer.write(frame)
        f_idx += 1

    cap.release()
    if av_container is not None and av_stream is not None:
        for packet in av_stream.encode():
            av_container.mux(packet)
        av_container.close()
    elif cv_writer is not None:
        cv_writer.release()
    return out_path


def export_detections_geojson_and_csv(
    records: List[dict],
    out_geojson_path: str | Path,
    out_csv_path: str | Path,
) -> tuple[Path, Path]:
    """Write validated GeoJSON FeatureCollection and flat CSV of georeferenced detections."""
    features = []
    csv_rows = []
    for r in records:
        lat = float(r["latitude"])
        lon = float(r["longitude"])
        props = {
            "object_class": str(r["object_class"]),
            "bbox": [float(v) for v in r["bbox"]],
            "confidence": float(r["confidence"]),
            "track_id": int(r["track_id"]),
            "latitude": lat,
            "longitude": lon,
            "timestamp": str(r["timestamp"]),
            "frame_index": int(r["frame_index"]),
            "damage_level": str(r.get("damage_level", "n/a")),
            "position_uncertainty_m": float(r.get("position_uncertainty_m", 0.0)),
            "source": str(r.get("source", "yolov8")),
        }
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": props,
            }
        )
        csv_rows.append(
            {
                **{k: v for k, v in props.items() if k != "bbox"},
                "bbox": json.dumps(props["bbox"]),
            }
        )

    fc = {"type": "FeatureCollection", "features": features}
    g_path = Path(out_geojson_path)
    g_path.parent.mkdir(parents=True, exist_ok=True)
    g_path.write_text(json.dumps(fc, indent=2), encoding="utf-8")

    c_path = Path(out_csv_path)
    pd.DataFrame(csv_rows).to_csv(c_path, index=False)
    return g_path, c_path


def run_pipeline(config_path: str | Path | None = None, weight_overrides: Optional[Dict[str, float]] = None) -> dict:
    """Execute full DisasterIQ multi-agent pipeline and write all outputs."""
    cfg = load_config(config_path)
    if weight_overrides:
        cfg["priority"]["weights"].update(weight_overrides)

    out_dir = resolve_path(cfg, cfg["project"]["outputs_dir"])
    assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = build_disasteriq_graph()
    final_state = graph.invoke({"cfg": cfg, "reasoning_log": []})

    v_out = final_state["vision_out"]
    d_out = final_state["damage_out"]
    g_out = final_state["geo_out"]
    pr_out = final_state["priority_out"]
    pl_out = final_state["planner_out"]
    explanations = [e.model_dump() for e in final_state["explanations"]]
    reasoning_log = [r.model_dump() for r in final_state["reasoning_log"]]

    video_out = render_annotated_video(
        uav_video_path=resolve_path(cfg, cfg["data"]["uav_video"]),  # type: ignore[arg-type]
        frame_georef_records=g_out.georeferenced_frame_detections,
        out_video_path=out_dir / "annotated_uav.mp4",
    )

    geojson_out, csv_out = export_detections_geojson_and_csv(
        records=g_out.georeferenced_frame_detections,
        out_geojson_path=out_dir / "detections.geojson",
        out_csv_path=out_dir / "detections.csv",
    )

    map_out = build_interactive_map(
        out_html_path=out_dir / "map.html",
        detections_dedup=g_out.deduplicated_objects,
        buildings_assessed=d_out.buildings_assessed,
        road_statuses=d_out.road_statuses,
        flood_polygons_geojson=d_out.flood_polygons_geojson,
        ranked_zones=pr_out.ranked_zones,
        facilities_geojson_path=resolve_path(cfg, cfg["data"]["facilities_geojson"]),  # type: ignore[arg-type]
        assignments=pl_out.assignments,
    )

    summary = {
        "executive_summary": final_state["executive_summary"],
        "llm_mode_used": final_state["llm_mode_used"],
        "damage_model_mode": d_out.damage_model_mode,
        "detector_sources": v_out.detector_sources,
        "sar_otsu_threshold_db": d_out.sar_otsu_threshold_db,
        "flooded_fraction": d_out.flooded_fraction,
        "building_damage_counts": d_out.building_damage_counts,
        "temporal_escalations": d_out.temporal_escalations,
        "road_status_counts": d_out.road_status_counts,
        "buildings_assessed": d_out.buildings_assessed,
        "road_statuses": d_out.road_statuses,
        "flood_polygons_geojson": d_out.flood_polygons_geojson,
        "deduplicated_objects": g_out.deduplicated_objects,
        "spatial_queries": g_out.spatial_queries,
        "ranked_zones": pr_out.ranked_zones,
        "solver_status": pl_out.solver_status,
        "assignments": pl_out.assignments,
        "unassigned_zones": pl_out.unassigned_zones,
        "total_demand": pl_out.total_demand,
        "total_served": pl_out.total_served,
        "explanations": explanations,
        "reasoning_log": reasoning_log,
        "artifacts": {
            "annotated_video": str(video_out),
            "detections_geojson": str(geojson_out),
            "detections_csv": str(csv_out),
            "interactive_map": str(map_out),
        },
    }

    georef_eval_path = out_dir / "georef_eval_metrics.json"
    georef_eval = json.loads(georef_eval_path.read_text(encoding="utf-8")) if georef_eval_path.exists() else None
    md_out, pdf_out = generate_incident_reports(out_dir, summary, georef_eval=georef_eval)
    summary["artifacts"]["report_md"] = str(md_out)
    summary["artifacts"]["report_pdf"] = str(pdf_out)

    (out_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DisasterIQ] Pipeline complete. Outputs written to {out_dir}")
    print(f"  - Video:   {video_out}")
    print(f"  - GeoJSON: {geojson_out}")
    print(f"  - CSV:     {csv_out}")
    print(f"  - Map:     {map_out}")
    print(f"  - Report:  {md_out} & {pdf_out}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DisasterIQ End-to-End Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    run_pipeline(args.config)
