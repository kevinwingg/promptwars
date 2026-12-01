"""LangGraph Coordinator Agent orchestrating the 5 DisasterIQ specialist agents."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from agents.damage import damage_assess_tool, run_damage_agent
from agents.geo import geo_spatial_query_tool, run_geo_agent
from agents.planner import planner_check_capacity_tool, run_planner_agent
from agents.priority import priority_score_tool, run_priority_agent
from agents.schemas import (
    AgentReasoningStep,
    CoordinatorExplanation,
    DamageInput,
    DamageOutput,
    GeoInput,
    GeoOutput,
    PlannerInput,
    PlannerOutput,
    PriorityInput,
    PriorityOutput,
    VisionInput,
    VisionOutput,
)
from agents.vision import run_vision_agent, vision_detect_tool
from config_loader import resolve_path


class DisasterState(TypedDict, total=False):
    cfg: Dict[str, Any]
    vision_out: VisionOutput
    damage_out: DamageOutput
    geo_out: GeoOutput
    priority_out: PriorityOutput
    planner_out: PlannerOutput
    explanations: List[CoordinatorExplanation]
    executive_summary: str
    llm_mode_used: str
    reasoning_log: List[AgentReasoningStep]


def _resolve_llm_client(cfg: Dict[str, Any]):
    """Resolve configurable LLM client (OpenAI, Gemini, Ollama) or deterministic rule_based mode."""
    provider = os.environ.get("DISASTERIQ_LLM_PROVIDER", cfg.get("agent", {}).get("llm_provider", "auto")).lower()

    if provider == "rule_based":
        return None, "rule_based"

    if provider in ("auto", "openai") and os.environ.get("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI
            model = cfg.get("agent", {}).get("openai_model", "gpt-4o-mini")
            return ChatOpenAI(model=model, temperature=0.1), f"openai:{model}"
        except Exception:
            if provider == "openai":
                pass

    if provider in ("auto", "gemini") and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            model = cfg.get("agent", {}).get("gemini_model", "gemini-2.5-flash")
            return ChatGoogleGenerativeAI(model=model, temperature=0.1), f"gemini:{model}"
        except Exception:
            if provider == "gemini":
                pass

    if provider in ("auto", "ollama") and os.environ.get("OLLAMA_MODEL"):
        try:
            from langchain_ollama import ChatOllama
            model = os.environ.get("OLLAMA_MODEL", cfg.get("agent", {}).get("ollama_model", "llama3.1"))
            return ChatOllama(model=model, temperature=0.1), f"ollama:{model}"
        except Exception:
            if provider == "ollama":
                pass

    return None, "rule_based"


def _deterministic_zone_explanation(
    zone: dict,
    assignments: List[dict],
    vision_out: VisionOutput,
    damage_out: DamageOutput,
    geo_out: GeoOutput,
) -> CoordinatorExplanation:
    """Build an exact, number-faithful plain-language explanation & uncertainty flags."""
    zid = zone["zone_id"]
    contrib = zone["factor_contributions"]
    norms = zone["factors_normalized"]

    # Identify top driving factor
    pos_factors = {
        "structural & road damage": contrib["w1_damage"],
        "exposed population": contrib["w2_population_exposed"],
        "vulnerable facilities & trapped persons": contrib["w3_vulnerable_facilities"],
    }
    driver = max(pos_factors, key=lambda k: pos_factors[k])

    assigned_for_zone = [
        a for a in assignments if any(s["zone_id"] == zid for s in a["stops"])
    ]
    unit_names = [a["unit_id"] for a in assigned_for_zone]

    if assigned_for_zone:
        route_parts = []
        for a in assigned_for_zone:
            if a["water_capable"]:
                route_parts.append(
                    f"{a['unit_id']} ({a['unit_type']}, capacity {a['load_assigned']}/{a['capacity']}) "
                    f"dispatched via flood-capable corridor ({a['total_distance_m']:.0f} m, {a['total_time_min']:.1f} min) "
                    f"because land access is {'blocked' if not zone['land_reachable'] else 'severely flooded'}"
                )
            else:
                route_parts.append(
                    f"{a['unit_id']} ({a['unit_type']}, capacity {a['load_assigned']}/{a['capacity']}) "
                    f"routed exclusively over clear road segments ({a['total_distance_m']:.0f} m, {a['total_time_min']:.1f} min) "
                    f"avoiding {len(geo_out.spatial_queries.get('blocked_road_segments', []))} blocked roads"
                )
        route_text = "; ".join(route_parts) + "."
    else:
        route_text = (
            "No unit assigned in current dispatch wave due to fleet capacity/time limits; "
            "flagged for immediate secondary wave."
        )

    explanation = (
        f"Zone {zid} ranks #{zone['rank']} (Priority={zone['priority_score']:.3f}). "
        f"Primary driver: {driver}. "
        f"Exact score breakdown: +{contrib['w1_damage']:.3f} from damage (norm={norms['damage']:.2f}), "
        f"+{contrib['w2_population_exposed']:.3f} from exposed population (norm={norms['population_exposed']:.2f}, "
        f"est. {zone['raw_population_exposed']:.0f} exposed), "
        f"+{contrib['w3_vulnerable_facilities']:.3f} from vulnerable facilities/detections (norm={norms['vulnerable_facilities']:.2f}), "
        f"and {contrib['minus_w4_accessibility']:+.3f} accessibility adjustment (norm={norms['accessibility']:.2f}, "
        f"land_reachable={zone['land_reachable']}). "
        f"Deployment: {route_text}"
    )

    flags: List[str] = []
    if damage_out.damage_model_mode == "heuristic_fallback":
        flags.append("Building damage assessed via heuristic fallback (no xBD weights loaded).")
    if "aerial_heuristic_fallback" in vision_out.detector_sources:
        flags.append("UAV detections include aerial heuristic fallback for synthetic scenes.")
    if vision_out.low_confidence_count > 0:
        flags.append(f"{vision_out.low_confidence_count} raw UAV detections had confidence < 0.45.")
    if geo_out.high_uncertainty_count > 0:
        flags.append(f"{geo_out.high_uncertainty_count} georeferenced objects had position uncertainty > 10 m.")
    if not zone["land_reachable"]:
        flags.append("Zone isolated from standard road network by SAR-detected flooding; boat/air access required.")

    return CoordinatorExplanation(
        zone_id=zid,
        rank=int(zone["rank"]),
        priority_score=float(zone["priority_score"]),
        assigned_units=unit_names,
        explanation=explanation,
        uncertainty_flags=flags,
    )


def build_disasteriq_graph():
    """Construct the LangGraph StateGraph coordinating all 5 specialist agents."""

    def node_vision(state: DisasterState) -> DisasterState:
        cfg = state["cfg"]
        v_cfg = cfg["vision"]
        out = run_vision_agent(
            VisionInput(
                uav_video_path=str(resolve_path(cfg, cfg["data"]["uav_video"])),
                telemetry_path=str(resolve_path(cfg, cfg["data"]["uav_telemetry"])),
                model_path=str(resolve_path(cfg, v_cfg["model_path"])),
                conf_threshold=float(v_cfg["conf_threshold"]),
                iou_threshold=float(v_cfg["iou_threshold"]),
                frame_skip=int(v_cfg.get("frame_skip", 1)),
                allowed_classes=list(v_cfg["classes"]),
            )
        )
        log = list(state.get("reasoning_log", [])) + out.reasoning
        return {"vision_out": out, "reasoning_log": log}

    def node_damage(state: DisasterState) -> DisasterState:
        cfg = state["cfg"]
        d_cfg = cfg["damage"]
        f_cfg = cfg["flood"]
        out = run_damage_agent(
            DamageInput(
                pre_sat_path=str(resolve_path(cfg, cfg["data"]["pre_sat"])),
                post_sat_t2_path=str(resolve_path(cfg, cfg["data"]["post_sat_t2"])),
                post_sat_t1_path=str(resolve_path(cfg, cfg["data"].get("post_sat_t1"))),
                sar_vv_path=str(resolve_path(cfg, cfg["data"]["sar_vv"])),
                buildings_geojson_path=str(resolve_path(cfg, "data/buildings.geojson")),
                roads_geojson_path=str(resolve_path(cfg, cfg["data"]["roads_geojson"])),
                weights_path=str(resolve_path(cfg, d_cfg.get("weights_path"))),
                use_heuristic_fallback=bool(d_cfg.get("use_heuristic_fallback", True)),
                otsu_bias_db=float(f_cfg.get("otsu_bias_db", 0.0)),
                min_flood_area_px=int(f_cfg.get("min_flood_area_px", 64)),
            )
        )
        log = list(state.get("reasoning_log", [])) + out.reasoning
        return {"damage_out": out, "reasoning_log": log}

    def node_geo(state: DisasterState) -> DisasterState:
        cfg = state["cfg"]
        g_cfg = cfg["georeferencing"]
        out = run_geo_agent(
            GeoInput(
                detections=[d.model_dump() for d in state["vision_out"].detections],
                telemetry_path=str(resolve_path(cfg, cfg["data"]["uav_telemetry"])),
                camera_cfg=cfg["camera"],
                buildings_assessed=state["damage_out"].buildings_assessed,
                road_statuses=state["damage_out"].road_statuses,
                facilities_geojson_path=str(resolve_path(cfg, cfg["data"]["facilities_geojson"])),
                kalman_process_noise=float(g_cfg["kalman_process_noise"]),
                kalman_measurement_noise=float(g_cfg["kalman_measurement_noise"]),
                dedup_distance_m=float(g_cfg["dedup_distance_m"]),
            )
        )
        log = list(state.get("reasoning_log", [])) + out.reasoning
        return {"geo_out": out, "reasoning_log": log}

    def node_priority(state: DisasterState) -> DisasterState:
        cfg = state["cfg"]
        p_cfg = cfg["priority"]
        out = run_priority_agent(
            PriorityInput(
                buildings_assessed=state["damage_out"].buildings_assessed,
                road_statuses=state["damage_out"].road_statuses,
                flood_polygons_geojson=state["damage_out"].flood_polygons_geojson,
                deduplicated_objects=state["geo_out"].deduplicated_objects,
                population_raster_path=str(resolve_path(cfg, cfg["data"]["population_raster"])),
                facilities_geojson_path=str(resolve_path(cfg, cfg["data"]["facilities_geojson"])),
                weights=p_cfg["weights"],
                grid_size_m=float(p_cfg["grid_size_m"]),
            )
        )
        log = list(state.get("reasoning_log", [])) + out.reasoning
        return {"priority_out": out, "reasoning_log": log}

    def node_planner(state: DisasterState) -> DisasterState:
        cfg = state["cfg"]
        pl_cfg = cfg["planner"]
        out = run_planner_agent(
            PlannerInput(
                ranked_zones=state["priority_out"].ranked_zones,
                road_statuses=state["damage_out"].road_statuses,
                facilities_geojson_path=str(resolve_path(cfg, cfg["data"]["facilities_geojson"])),
                fleet_cfg=pl_cfg["fleet"],
                max_route_time_min=int(pl_cfg["max_route_time_min"]),
            )
        )
        log = list(state.get("reasoning_log", [])) + out.reasoning
        return {"planner_out": out, "reasoning_log": log}

    def node_coordinator(state: DisasterState) -> DisasterState:
        cfg = state["cfg"]
        v_out = state["vision_out"]
        d_out = state["damage_out"]
        g_out = state["geo_out"]
        pr_out = state["priority_out"]
        pl_out = state["planner_out"]

        explanations: List[CoordinatorExplanation] = []
        for z in pr_out.ranked_zones[:6]:
            explanations.append(
                _deterministic_zone_explanation(z, pl_out.assignments, v_out, d_out, g_out)
            )

        llm, llm_mode = _resolve_llm_client(cfg)
        exec_summary = (
            f"DisasterIQ assessed {len(d_out.buildings_assessed)} buildings, "
            f"{len(g_out.deduplicated_objects)} unique georeferenced UAV objects, "
            f"and {d_out.flooded_fraction*100:.1f}% SAR flood extent. "
            f"OR-Tools dispatched {len(pl_out.assignments)} emergency units covering "
            f"{pl_out.total_served}/{pl_out.total_demand} priority demand across top zones."
        )

        if llm is not None:
            try:
                tools = [
                    vision_detect_tool,
                    damage_assess_tool,
                    geo_spatial_query_tool,
                    priority_score_tool,
                    planner_check_capacity_tool,
                ]
                llm_with_tools = llm.bind_tools(tools)
                prompt = (
                    "Summarize this disaster assessment in 4 concise operational sentences, "
                    "citing exact zone IDs, scores, and unit assignments without altering any numbers:\n"
                    + "\n".join(e.explanation for e in explanations[:3])
                )
                resp = llm_with_tools.invoke(prompt)
                if getattr(resp, "content", None):
                    exec_summary = str(resp.content)
            except Exception:
                llm_mode = "rule_based_fallback"

        coord_step = AgentReasoningStep(
            agent="coordinator_agent",
            step="synthesize_explainable_plan",
            detail=(
                f"Merged outputs from 5 specialists in mode={llm_mode}; generated plain-language "
                f"explanations & uncertainty flags for top {len(explanations)} zones."
            ),
            confidence=0.90,
            warnings=[],
        )
        log = list(state.get("reasoning_log", [])) + [coord_step]

        return {
            "explanations": explanations,
            "executive_summary": exec_summary,
            "llm_mode_used": llm_mode,
            "reasoning_log": log,
        }

    graph = StateGraph(DisasterState)
    graph.add_node("vision", node_vision)
    graph.add_node("damage", node_damage)
    graph.add_node("geo", node_geo)
    graph.add_node("priority", node_priority)
    graph.add_node("planner", node_planner)
    graph.add_node("coordinator", node_coordinator)

    graph.set_entry_point("vision")
    graph.add_edge("vision", "damage")
    graph.add_edge("damage", "geo")
    graph.add_edge("geo", "priority")
    graph.add_edge("priority", "planner")
    graph.add_edge("planner", "coordinator")
    graph.add_edge("coordinator", END)

    return graph.compile()
