"""Sentinel-1 style SAR water-extent segmentation using Otsu thresholding on VV backscatter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import json
import cv2
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape, mapping


def otsu_threshold_1d(values: np.ndarray, nbins: int = 256) -> float:
    """Compute Otsu's optimal threshold on continuous 1D SAR backscatter values (dB)."""
    flat = values[np.isfinite(values)]
    if flat.size == 0:
        return -15.0
    hist, bin_edges = np.histogram(flat, bins=nbins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return float(np.median(flat))

    w1 = np.cumsum(hist)
    w2 = total - w1
    m1 = np.cumsum(hist * bin_centers)
    m_total = m1[-1]

    best_var = -1.0
    best_thresh = float(bin_centers[0])
    for i in range(nbins - 1):
        if w1[i] == 0 or w2[i] == 0:
            continue
        mu1 = m1[i] / w1[i]
        mu2 = (m_total - m1[i]) / w2[i]
        var_between = w1[i] * w2[i] * ((mu1 - mu2) ** 2)
        if var_between > best_var:
            best_var = var_between
            best_thresh = float(bin_centers[i])
    return best_thresh


@dataclass
class FloodDetectionResult:
    threshold_db: float
    flooded_fraction: float
    flood_polygons_geojson: dict
    mask: np.ndarray
    transform: object
    crs: str


def detect_flood_from_sar(
    sar_path: str | Path,
    otsu_bias_db: float = 0.0,
    min_flood_area_px: int = 64,
) -> FloodDetectionResult:
    """Threshold SAR VV backscatter raster using Otsu and extract flood polygons."""
    with rasterio.open(sar_path) as src:
        vv = src.read(1).astype(np.float32)
        transform = src.transform
        crs = str(src.crs or "EPSG:4326")

    # Apply mild Lee-like median speckle smoothing before Otsu
    vv_smooth = cv2.medianBlur(vv, 3)
    thresh_db = otsu_threshold_1d(vv_smooth) + float(otsu_bias_db)

    raw_mask = (vv_smooth <= thresh_db).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)

    # Filter small connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
    filtered_mask = np.zeros_like(clean_mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_flood_area_px:
            filtered_mask[labels == lbl] = 1

    poly_features: List[dict] = []
    for geom_dict, val in shapes(filtered_mask, mask=(filtered_mask == 1), transform=transform):
        if int(val) == 1:
            poly = shape(geom_dict)
            if poly.area > 0:
                poly_features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "hazard": "flood_water",
                            "threshold_db": round(thresh_db, 2),
                        },
                        "geometry": mapping(poly),
                    }
                )

    flooded_fraction = float(np.mean(filtered_mask == 1))
    return FloodDetectionResult(
        threshold_db=round(thresh_db, 3),
        flooded_fraction=round(flooded_fraction, 4),
        flood_polygons_geojson={"type": "FeatureCollection", "features": poly_features},
        mask=filtered_mask,
        transform=transform,
        crs=crs,
    )


def classify_road_flood_status(
    roads_geojson_path: str | Path,
    flood_result: FloodDetectionResult,
    road_buffer_deg: float = 0.00010,
) -> List[dict]:
    """Intersect road segments with SAR flood polygons to label clear vs flooded/blocked."""
    fc = json.loads(Path(roads_geojson_path).read_text(encoding="utf-8"))
    flood_polys = [shape(f["geometry"]) for f in flood_result.flood_polygons_geojson.get("features", [])]

    road_statuses: List[dict] = []
    for feat in fc.get("features", []):
        props = dict(feat.get("properties", {}))
        line = shape(feat["geometry"])
        buffered = line.buffer(road_buffer_deg)
        overlap_ratio = 0.0
        for fp in flood_polys:
            if buffered.intersects(fp):
                inter = buffered.intersection(fp)
                overlap_ratio += inter.area / max(1e-12, buffered.area)
        overlap_ratio = min(1.0, overlap_ratio)

        if overlap_ratio >= 0.25:
            status = "blocked"
            damage_level = "major-damage"
        elif overlap_ratio >= 0.05:
            status = "flooded"
            damage_level = "minor-damage"
        else:
            status = "clear"
            damage_level = "no-damage"

        props.update(
            {
                "status": status,
                "damage_level": damage_level,
                "flood_overlap_ratio": round(float(overlap_ratio), 3),
                "passable_land": status == "clear",
                "passable_boat": True,
            }
        )
        road_statuses.append({"properties": props, "geometry": feat["geometry"]})

    return road_statuses
