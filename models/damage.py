"""Pre/post satellite building & road damage change detection (Siamese U-Net + heuristic fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from shapely.geometry import shape


DAMAGE_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
DAMAGE_SEVERITY = {
    "no-damage": 0.0,
    "minor-damage": 0.35,
    "major-damage": 0.70,
    "destroyed": 1.0,
}


def __getattr__(name: str):
    """Lazy-export SiameseUNet so heuristic mode avoids loading PyTorch unnecessarily."""
    if name == "SiameseUNet":
        from models.damage_net import SiameseUNet
        return SiameseUNet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class DamageAssessor:
    """Assesses per-building & per-road damage using SiameseUNet or clearly-labelled heuristic."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        use_heuristic_fallback: bool = True,
        device: str = "cpu",
    ):
        self.device_str = device
        self.model = None
        self.mode = "heuristic_fallback"

        if weights_path is not None and Path(weights_path).exists():
            try:
                import torch
                from models.damage_net import SiameseUNet

                dev = torch.device(device)
                model = SiameseUNet(num_classes=4)
                state = torch.load(weights_path, map_location=dev)
                model.load_state_dict(state)
                model.eval()
                self.model = model.to(dev)
                self.device = dev
                self.mode = "siamese_unet"
            except Exception:
                if not use_heuristic_fallback:
                    raise
                self.model = None
                self.mode = "heuristic_fallback"

    @staticmethod
    def _extract_chip(src: rasterio.DatasetReader, bounds: Tuple[float, float, float, float], size: int = 32) -> np.ndarray:
        win = from_bounds(*bounds, transform=src.transform)
        data = src.read([1, 2, 3], window=win, boundless=True, fill_value=0)
        chip = np.transpose(data, (1, 2, 0)).astype(np.float32) / 255.0
        if chip.shape[0] < 2 or chip.shape[1] < 2:
            return np.zeros((size, size, 3), dtype=np.float32)
        import cv2
        return cv2.resize(chip, (size, size), interpolation=cv2.INTER_LINEAR)

    def _classify_chip_heuristic(self, pre_chip: np.ndarray, post_chip: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Spectral/structural change-detection heuristic fallback (clearly labelled)."""
        diff = np.abs(post_chip - pre_chip)
        mean_l1 = float(np.mean(diff))
        red_shift = float(np.mean((post_chip[:, :, 0] - post_chip[:, :, 2]) - (pre_chip[:, :, 0] - pre_chip[:, :, 2])))
        change_score = mean_l1 * 2.1 + max(0.0, red_shift) * 1.4

        if change_score >= 0.42:
            cls = "destroyed"
            conf = min(0.95, 0.65 + (change_score - 0.42))
        elif change_score >= 0.24:
            cls = "major-damage"
            conf = min(0.92, 0.62 + (change_score - 0.24))
        elif change_score >= 0.08:
            cls = "minor-damage"
            conf = min(0.88, 0.58 + (change_score - 0.08))
        else:
            cls = "no-damage"
            conf = max(0.60, 0.92 - change_score * 2.0)

        probs = {c: 0.05 for c in DAMAGE_CLASSES}
        probs[cls] = round(float(conf), 3)
        return cls, round(float(conf), 3), probs

    def _classify_chip_nn(self, pre_chip: np.ndarray, post_chip: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        import torch
        assert self.model is not None
        pre_t = torch.from_numpy(pre_chip.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        post_t = torch.from_numpy(post_chip.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(pre_t, post_t)
            probs_map = torch.softmax(logits, dim=1).mean(dim=(2, 3)).squeeze(0).cpu().numpy()
        idx = int(np.argmax(probs_map))
        cls = DAMAGE_CLASSES[idx]
        conf = float(probs_map[idx])
        probs = {c: round(float(probs_map[i]), 3) for i, c in enumerate(DAMAGE_CLASSES)}
        return cls, round(conf, 3), probs

    def assess_buildings(
        self,
        pre_sat_path: str | Path,
        post_sat_path: str | Path,
        buildings_geojson_path: str | Path,
        post_sat_t1_path: str | Path | None = None,
    ) -> List[dict]:
        """Classify building damage across pre->post (and optional t1->t2 multi-temporal delta)."""
        fc = json.loads(Path(buildings_geojson_path).read_text(encoding="utf-8"))
        results: List[dict] = []

        with rasterio.open(pre_sat_path) as pre_src, rasterio.open(post_sat_path) as post_src:
            t1_src = rasterio.open(post_sat_t1_path) if post_sat_t1_path and Path(post_sat_t1_path).exists() else None
            try:
                for feat in fc.get("features", []):
                    geom = shape(feat["geometry"])
                    props = feat.get("properties", {})
                    bounds = geom.bounds
                    pre_chip = self._extract_chip(pre_src, bounds)
                    post_chip = self._extract_chip(post_src, bounds)

                    if self.model is not None:
                        dmg_cls, conf, probs = self._classify_chip_nn(pre_chip, post_chip)
                    else:
                        dmg_cls, conf, probs = self._classify_chip_heuristic(pre_chip, post_chip)

                    dmg_t1 = None
                    temporal_escalated = False
                    if t1_src is not None:
                        t1_chip = self._extract_chip(t1_src, bounds)
                        if self.model is not None:
                            dmg_t1, _, _ = self._classify_chip_nn(pre_chip, t1_chip)
                        else:
                            dmg_t1, _, _ = self._classify_chip_heuristic(pre_chip, t1_chip)
                        temporal_escalated = DAMAGE_SEVERITY[dmg_cls] > DAMAGE_SEVERITY[dmg_t1]

                    results.append(
                        {
                            "building_id": props.get("building_id", "BLD"),
                            "center_lat": float(props.get("center_lat", geom.centroid.y)),
                            "center_lon": float(props.get("center_lon", geom.centroid.x)),
                            "damage_level": dmg_cls,
                            "severity_score": DAMAGE_SEVERITY[dmg_cls],
                            "confidence": conf,
                            "damage_t1": dmg_t1,
                            "temporal_escalated": temporal_escalated,
                            "model_mode": self.mode,
                            "probabilities": probs,
                            "geometry": feat["geometry"],
                        }
                    )
            finally:
                if t1_src is not None:
                    t1_src.close()

        return results
