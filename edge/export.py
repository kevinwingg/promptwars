"""Export DisasterIQ PyTorch models to ONNX and optional TensorRT (FP16 / INT8)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import torch

from models.damage import SiameseUNet


def export_damage_onnx(
    out_onnx_path: str | Path = "outputs/damage_siamese_unet.onnx",
    input_size: int = 64,
) -> Path:
    """Export SiameseUNet damage change-detection model to ONNX."""
    model = SiameseUNet(num_classes=4)
    model.eval()
    dummy_pre = torch.randn(1, 3, input_size, input_size)
    dummy_post = torch.randn(1, 3, input_size, input_size)

    out_path = Path(out_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=["pre_patch", "post_patch"],
        output_names=["damage_logits"],
        dynamic_axes={
            "pre_patch": {0: "batch"},
            "post_patch": {0: "batch"},
            "damage_logits": {0: "batch"},
        },
        opset_version=17,
    )
    try:
        torch.onnx.export(model, (dummy_pre, dummy_post), str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy_pre, dummy_post), str(out_path), **export_kwargs)
    try:
        import onnx
        m = onnx.load(str(out_path))
        onnx.checker.check_model(m)
    except Exception:
        pass
    print(f"[EdgeExport] Exported SiameseUNet ONNX to {out_path}")
    return out_path


def export_yolo_onnx(
    model_path: str | Path = "yolov8n.pt",
    out_onnx_path: str | Path = "outputs/yolov8n_disasteriq.onnx",
    input_size: int = 640,
) -> Path | None:
    """Export Ultralytics YOLOv8 to ONNX if weights are locally present."""
    p = Path(model_path)
    if not p.exists():
        print(f"[EdgeExport] {p} not found locally; skipping YOLOv8 ONNX export.")
        return None
    from ultralytics import YOLO
    model = YOLO(str(p))
    exported = model.export(format="onnx", imgsz=input_size, simplify=True)
    out_p = Path(out_onnx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, out_p)
    print(f"[EdgeExport] Exported YOLOv8 ONNX to {out_p}")
    return out_p


def export_tensorrt_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    fp16: bool = True,
    int8: bool = False,
) -> bool:
    """Build a TensorRT engine using trtexec when running on a TensorRT/Jetson host."""
    trtexec = shutil.which("trtexec")
    if trtexec is None:
        print(
            "[EdgeExport] `trtexec` not found on this host (expected on non-NVIDIA/non-Jetson machines). "
            "Run this command on Jetson Orin to build the TensorRT engine:"
        )
        flags = "--fp16" if fp16 else ""
        if int8:
            flags += " --int8"
        print(f"  trtexec --onnx={onnx_path} --saveEngine={engine_path} {flags.strip()}")
        return False

    cmd = [trtexec, f"--onnx={onnx_path}", f"--saveEngine={engine_path}"]
    if fp16:
        cmd.append("--fp16")
    if int8:
        cmd.append("--int8")
    subprocess.run(cmd, check=True)
    print(f"[EdgeExport] Built TensorRT engine at {engine_path}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export DisasterIQ models to ONNX / TensorRT")
    parser.add_argument("--onnx-only", action="store_true")
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--int8", action="store_true", default=False)
    parser.add_argument("--input-size", type=int, default=640)
    args = parser.parse_args()

    dmg_onnx = export_damage_onnx()
    yolo_onnx = export_yolo_onnx(input_size=args.input_size)
    if not args.onnx_only:
        target = yolo_onnx or dmg_onnx
        export_tensorrt_engine(
            target,
            "outputs/disasteriq_trt.engine",
            fp16=args.fp16,
            int8=args.int8,
        )
