"""CPU / ONNX Runtime latency & FPS benchmark with Jetson Orin target documentation."""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch

from edge.export import export_damage_onnx
from models.damage import SiameseUNet


def benchmark_damage_cpu(onnx_path: str | Path = "outputs/damage_siamese_unet.onnx", iters: int = 40) -> dict:
    """Measure PyTorch CPU vs ONNX Runtime CPU latency and FPS on SiameseUNet patches."""
    onnx_p = Path(onnx_path)
    if not onnx_p.exists():
        export_damage_onnx(onnx_p)

    pre_np = np.random.randn(1, 3, 64, 64).astype(np.float32)
    post_np = np.random.randn(1, 3, 64, 64).astype(np.float32)
    pre_t = torch.from_numpy(pre_np)
    post_t = torch.from_numpy(post_np)

    model = SiameseUNet(num_classes=4)
    model.eval()

    # Warmup PyTorch
    with torch.no_grad():
        for _ in range(5):
            model(pre_t, post_t)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            model(pre_t, post_t)
    pt_ms = (time.perf_counter() - t0) / iters * 1000.0

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    for _ in range(5):
        sess.run(None, {"pre_patch": pre_np, "post_patch": post_np})

    t1 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, {"pre_patch": pre_np, "post_patch": post_np})
    ort_ms = (time.perf_counter() - t1) / iters * 1000.0

    results = {
        "device": "cpu",
        "model": "SiameseUNet (64x64 dual patch)",
        "pytorch_cpu_latency_ms": round(pt_ms, 3),
        "pytorch_cpu_fps": round(1000.0 / max(1e-6, pt_ms), 2),
        "onnxruntime_cpu_latency_ms": round(ort_ms, 3),
        "onnxruntime_cpu_fps": round(1000.0 / max(1e-6, ort_ms), 2),
        "jetson_notes": {
            "target_hardware": "NVIDIA Jetson Orin Nano / NX (TensorRT FP16 + frame_skip=3)",
            "expected_end_to_end_fps": ">= 15 FPS (effective >= 45 FPS with N=3 frame skipping + optical-flow/ByteTrack)",
            "int8_calibration_note": "Use 200-frame VisDrone validation calibration cache for TensorRT INT8.",
        },
    }

    out_p = Path("outputs/edge_benchmark.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== DisasterIQ Edge Benchmark (Measured on Local CPU) ===")
    print(f"PyTorch CPU     : {results['pytorch_cpu_latency_ms']:.2f} ms ({results['pytorch_cpu_fps']:.1f} FPS)")
    print(f"ONNXRuntime CPU : {results['onnxruntime_cpu_latency_ms']:.2f} ms ({results['onnxruntime_cpu_fps']:.1f} FPS)")
    return results


if __name__ == "__main__":
    benchmark_damage_cpu()
