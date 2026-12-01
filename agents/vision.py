"""Vision Agent: runs YOLOv8 + ByteTrack detection on UAV video and logs reasoning."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import List
import cv2
from langchain_core.tools import tool

from agents.schemas import AgentReasoningStep, RawDetectionRecord, VisionInput, VisionOutput
from geo.georeference import load_telemetry
from models.detection import UAVObjectDetector


def run_vision_agent(inp: VisionInput) -> VisionOutput:
    """Execute UAV object detection & ByteTrack tracking across video frames."""
    detector = UAVObjectDetector(
        model_path=inp.model_path,
        conf_threshold=inp.conf_threshold,
        iou_threshold=inp.iou_threshold,
        allowed_classes=inp.allowed_classes,
        allow_heuristic_fallback=True,
    )
    telem_map = load_telemetry(inp.telemetry_path)

    cap = cv2.VideoCapture(inp.uav_video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open UAV video: {inp.uav_video_path}")

    detections: List[RawDetectionRecord] = []
    sources_used = set()
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    processed_frames = 0
    f_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if f_idx % max(1, inp.frame_skip) == 0:
            processed_frames += 1
            telem = telem_map.get(f_idx)
            ts = telem.timestamp if telem else f"frame-{f_idx}"
            frame_dets = detector.detect_and_track_frame(frame, f_idx)
            for d in frame_dets:
                sources_used.add(d.source)
                detections.append(
                    RawDetectionRecord(
                        object_class=d.object_class,
                        bbox=d.bbox,
                        confidence=d.confidence,
                        track_id=d.track_id,
                        frame_index=d.frame_index,
                        timestamp=ts,
                        source=d.source,
                    )
                )
        f_idx += 1
    cap.release()

    class_counts = dict(Counter(d.object_class for d in detections))
    low_conf = sum(1 for d in detections if d.confidence < 0.45)
    warnings: List[str] = []
    if "aerial_heuristic_fallback" in sources_used:
        warnings.append(
            "YOLOv8 COCO weights yielded 0 overhead matches on synthetic aerial frames; "
            "aerial pixel heuristic fallback was activated and paired with ByteTrack."
        )
    if low_conf > 0:
        warnings.append(f"{low_conf} frame detections had confidence < 0.45.")

    reasoning = [
        AgentReasoningStep(
            agent="vision_agent",
            step="detect_and_track_uav",
            detail=(
                f"Processed {processed_frames}/{total_frames} frames (skip={inp.frame_skip}); "
                f"produced {len(detections)} tracked detections across {len(class_counts)} classes: {class_counts}."
            ),
            confidence=round(
                sum(d.confidence for d in detections) / max(1, len(detections)), 3
            ),
            warnings=warnings,
        )
    ]

    return VisionOutput(
        total_frames=total_frames,
        processed_frames=processed_frames,
        detections=detections,
        class_counts=class_counts,
        low_confidence_count=low_conf,
        detector_sources=sorted(sources_used) if sources_used else ["none"],
        reasoning=reasoning,
    )


@tool
def vision_detect_tool(uav_video_path: str, telemetry_path: str, model_path: str = "yolov8n.pt") -> dict:
    """Detect and track disaster-relevant objects in UAV video with ByteTrack."""
    out = run_vision_agent(
        VisionInput(uav_video_path=uav_video_path, telemetry_path=telemetry_path, model_path=model_path)
    )
    return {
        "total_frames": out.total_frames,
        "processed_frames": out.processed_frames,
        "detection_count": len(out.detections),
        "class_counts": out.class_counts,
        "detector_sources": out.detector_sources,
    }
