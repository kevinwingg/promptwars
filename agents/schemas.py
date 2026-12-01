"""Typed Pydantic input/output schemas and LangGraph state for DisasterIQ agents."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AgentReasoningStep(BaseModel):
    agent: str
    step: str
    detail: str
    confidence: Optional[float] = None
    warnings: List[str] = Field(default_factory=list)


class VisionInput(BaseModel):
    uav_video_path: str
    telemetry_path: str
    model_path: str = "yolov8n.pt"
    conf_threshold: float = 0.30
    iou_threshold: float = 0.45
    frame_skip: int = 1
    allowed_classes: List[str] = Field(
        default_factory=lambda: ["person", "car", "truck", "bus", "building", "boat"]
    )
    annotated_video_out: str = "outputs/annotated_uav.mp4"


class RawDetectionRecord(BaseModel):
    object_class: str
    bbox: List[float]
    confidence: float
    track_id: int
    frame_index: int
    timestamp: str
    source: str


class VisionOutput(BaseModel):
    total_frames: int
    processed_frames: int
    detections: List[RawDetectionRecord]
    class_counts: Dict[str, int]
    low_confidence_count: int
    detector_sources: List[str]
    reasoning: List[AgentReasoningStep]


class DamageInput(BaseModel):
    pre_sat_path: str
    post_sat_t2_path: str
    post_sat_t1_path: Optional[str] = None
    sar_vv_path: str
    buildings_geojson_path: str
    roads_geojson_path: str
    weights_path: Optional[str] = None
    use_heuristic_fallback: bool = True
    otsu_bias_db: float = 0.0
    min_flood_area_px: int = 64


class DamageOutput(BaseModel):
    damage_model_mode: str
    sar_otsu_threshold_db: float
    flooded_fraction: float
    building_damage_counts: Dict[str, int]
    temporal_escalations: int
    road_status_counts: Dict[str, int]
    buildings_assessed: List[Dict[str, Any]]
    road_statuses: List[Dict[str, Any]]
    flood_polygons_geojson: Dict[str, Any]
    reasoning: List[AgentReasoningStep]


class GeoInput(BaseModel):
    detections: List[Dict[str, Any]]
    telemetry_path: str
    camera_cfg: Dict[str, Any]
    buildings_assessed: List[Dict[str, Any]]
    road_statuses: List[Dict[str, Any]]
    facilities_geojson_path: str
    kalman_process_noise: float = 0.25
    kalman_measurement_noise: float = 3.5
    dedup_distance_m: float = 4.0
    dem_path: Optional[str] = None


class GeoOutput(BaseModel):
    georeferenced_frame_detections: List[Dict[str, Any]]
    deduplicated_objects: List[Dict[str, Any]]
    spatial_queries: Dict[str, Any]
    high_uncertainty_count: int
    reasoning: List[AgentReasoningStep]


class PriorityInput(BaseModel):
    buildings_assessed: List[Dict[str, Any]]
    road_statuses: List[Dict[str, Any]]
    flood_polygons_geojson: Dict[str, Any]
    deduplicated_objects: List[Dict[str, Any]]
    population_raster_path: str
    facilities_geojson_path: str
    weights: Dict[str, float]
    grid_size_m: float = 300.0


class PriorityOutput(BaseModel):
    ranked_zones: List[Dict[str, Any]]
    top_zone_id: Optional[str]
    reasoning: List[AgentReasoningStep]


class PlannerInput(BaseModel):
    ranked_zones: List[Dict[str, Any]]
    road_statuses: List[Dict[str, Any]]
    facilities_geojson_path: str
    fleet_cfg: List[Dict[str, Any]]
    max_route_time_min: int = 180


class PlannerOutput(BaseModel):
    solver_status: str
    assignments: List[Dict[str, Any]]
    unassigned_zones: List[str]
    total_demand: int
    total_served: int
    reasoning: List[AgentReasoningStep]


class CoordinatorExplanation(BaseModel):
    zone_id: str
    rank: int
    priority_score: float
    assigned_units: List[str]
    explanation: str
    uncertainty_flags: List[str] = Field(default_factory=list)
