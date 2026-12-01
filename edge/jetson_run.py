"""Jetson-ready threaded capture -> N-frame inference + optical-flow tracking -> write pipeline."""

from __future__ import annotations

import argparse
import queue
import threading
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from models.detection import UAVObjectDetector


def _propagate_bboxes_optical_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_tracks: List[dict],
) -> List[dict]:
    """Propagate bounding boxes between skipped detector frames using sparse Lucas-Kanade optical flow."""
    if not prev_tracks:
        return []
    centers = np.array(
        [[[0.5 * (t["bbox"][0] + t["bbox"][2]), 0.5 * (t["bbox"][1] + t["bbox"][3])]] for t in prev_tracks],
        dtype=np.float32,
    )
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, centers, None)
    updated: List[dict] = []
    for i, tr in enumerate(prev_tracks):
        x1, y1, x2, y2 = tr["bbox"]
        if status[i][0] == 1:
            dx = float(next_pts[i, 0, 0] - centers[i, 0, 0])
            dy = float(next_pts[i, 0, 1] - centers[i, 0, 1])
        else:
            dx, dy = 0.0, 0.0
        updated.append(
            {
                **tr,
                "bbox": [x1 + dx, y1 + dy, x2 + dx, y2 + dy],
                "propagated": True,
            }
        )
    return updated


def run_threaded_edge_pipeline(
    video_path: str | Path,
    out_video_path: str | Path = "outputs/edge_annotated.mp4",
    frame_skip: int = 3,
    input_size: int = 640,
    model_path: str = "yolov8n.pt",
) -> dict:
    """3-stage threaded pipeline: Capture -> Inference(every N frames)+OpticalFlow -> Writer."""
    cap_q: queue.Queue = queue.Queue(maxsize=16)
    write_q: queue.Queue = queue.Queue(maxsize=16)

    detector = UAVObjectDetector(model_path=model_path, allow_heuristic_fallback=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale_x = orig_w / float(input_size)
    scale_y = orig_h / float(input_size)

    Path(out_video_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (orig_w, orig_h))

    stats = {"frames_total": 0, "detector_runs": 0, "propagated_frames": 0}

    def capture_worker():
        idx = 0
        while True:
            ok, frm = cap.read()
            if not ok:
                cap_q.put(None)
                break
            cap_q.put((idx, frm))
            idx += 1
        cap.release()

    def inference_worker():
        prev_gray = None
        last_tracks: List[dict] = []
        while True:
            item = cap_q.get()
            if item is None:
                write_q.put(None)
                break
            idx, frm = item
            stats["frames_total"] += 1
            resized = cv2.resize(frm, (input_size, input_size))
            curr_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

            if idx % max(1, frame_skip) == 0 or prev_gray is None:
                dets = detector.detect_and_track_frame(resized, idx)
                last_tracks = [
                    {
                        "object_class": d.object_class,
                        "bbox": d.bbox,
                        "confidence": d.confidence,
                        "track_id": d.track_id,
                        "propagated": False,
                    }
                    for d in dets
                ]
                stats["detector_runs"] += 1
            else:
                last_tracks = _propagate_bboxes_optical_flow(prev_gray, curr_gray, last_tracks)
                stats["propagated_frames"] += 1

            prev_gray = curr_gray
            scaled_tracks = [
                {
                    **t,
                    "bbox": [t["bbox"][0] * scale_x, t["bbox"][1] * scale_y, t["bbox"][2] * scale_x, t["bbox"][3] * scale_y],
                }
                for t in last_tracks
            ]
            write_q.put((idx, frm, scaled_tracks))

    def writer_worker():
        while True:
            item = write_q.get()
            if item is None:
                break
            idx, frm, tracks = item
            for t in tracks:
                x1, y1, x2, y2 = [int(round(v)) for v in t["bbox"]]
                col = (0, 200, 255) if t["propagated"] else (0, 255, 100)
                cv2.rectangle(frm, (x1, y1), (x2, y2), col, 2)
                cv2.putText(
                    frm,
                    f"{t['object_class']} #{t['track_id']} {'LK' if t['propagated'] else 'DET'}",
                    (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    col,
                    1,
                )
            writer.write(frm)
        writer.release()

    t0 = time.perf_counter()
    t_cap = threading.Thread(target=capture_worker, daemon=True)
    t_inf = threading.Thread(target=inference_worker, daemon=True)
    t_wrt = threading.Thread(target=writer_worker, daemon=True)
    t_cap.start()
    t_inf.start()
    t_wrt.start()
    t_cap.join()
    t_inf.join()
    t_wrt.join()
    elapsed = time.perf_counter() - t0

    stats["elapsed_s"] = round(elapsed, 3)
    stats["effective_fps"] = round(stats["frames_total"] / max(1e-6, elapsed), 2)
    print(f"[EdgeRunner] Processed {stats['frames_total']} frames in {elapsed:.2f}s ({stats['effective_fps']:.1f} FPS)")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jetson-ready threaded edge inference")
    parser.add_argument("--video", type=str, default="data/uav_sample.mp4")
    parser.add_argument("--out", type=str, default="outputs/edge_annotated.mp4")
    parser.add_argument("--skip", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    run_threaded_edge_pipeline(args.video, args.out, frame_skip=args.skip, input_size=args.imgsz)
