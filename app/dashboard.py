"""Streamlit 7-page interactive command center for DisasterIQ."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import cv2
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
import streamlit.components.v1 as components

from config_loader import load_config, resolve_path


st.set_page_config(
    page_title="DisasterIQ — Agentic Emergency Response",
    page_icon="🛰️",
    layout="wide",
)

cfg = load_config()
out_dir = resolve_path(cfg, cfg["project"]["outputs_dir"])
data_dir = resolve_path(cfg, cfg["project"]["data_dir"])
assert out_dir is not None and data_dir is not None


@st.cache_data(ttl=15, show_spinner=False)
def _load_summary(mtime: float) -> dict | None:
    p = out_dir / "pipeline_summary.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


@st.cache_data(ttl=15, show_spinner=False)
def _load_georef_eval(mtime: float) -> dict | None:
    p = out_dir / "georef_eval_metrics.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


@st.cache_data(ttl=30, show_spinner=False)
def _load_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(ttl=30, show_spinner=False)
def _load_text_cached(path_str: str, mtime: float) -> str:
    return Path(path_str).read_text(encoding="utf-8")


@st.cache_data(ttl=30, show_spinner=False)
def _load_bytes_cached(path_str: str, mtime: float) -> bytes:
    return Path(path_str).read_bytes()


@st.cache_data(ttl=60, show_spinner=False)
def _load_sat_rgb_cached(path_str: str, mtime: float) -> np.ndarray:
    with rasterio.open(path_str) as src:
        return np.transpose(src.read([1, 2, 3]), (1, 2, 0))


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


st.sidebar.title("DisasterIQ")
st.sidebar.caption("Agentic AI Disaster Assessment & Emergency Response")
page = st.sidebar.radio(
    "Navigation",
    [
        "Upload / Select Data",
        "Detections",
        "Damage",
        "Accessibility",
        "Priority & Plan",
        "Georeferencing Accuracy",
        "Agent Reasoning Log",
    ],
)

summary = _load_summary(_mtime(out_dir / "pipeline_summary.json"))

if page == "Upload / Select Data":
    st.title("1. Data Selection & Pipeline Control")
    st.info(
        "Bundled sample data is synthetic (labelled `synthetic: true`) so the full pipeline runs locally with zero paid API keys."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Priority Weight Configuration")
        w1 = st.slider("w1: Damage", 0.0, 1.0, float(cfg["priority"]["weights"]["w1_damage"]), 0.05)
        w2 = st.slider("w2: Population Exposed", 0.0, 1.0, float(cfg["priority"]["weights"]["w2_population"]), 0.05)
        w3 = st.slider("w3: Vulnerable Facilities", 0.0, 1.0, float(cfg["priority"]["weights"]["w3_facilities"]), 0.05)
        w4 = st.slider("w4: Accessibility Penalty", 0.0, 1.0, float(cfg["priority"]["weights"]["w4_accessibility"]), 0.05)
        llm_mode = st.selectbox(
            "Agent LLM Provider",
            ["auto", "rule_based", "openai", "gemini", "ollama"],
            index=0,
        )

    with col2:
        st.subheader("Optional Data Upload")
        up_video = st.file_uploader("Upload UAV Video (.mp4)", type=["mp4", "avi", "mov"])
        up_telem = st.file_uploader("Upload Telemetry (.csv or .srt)", type=["csv", "srt"])
        if up_video is not None:
            dest = data_dir / up_video.name
            dest.write_bytes(up_video.read())
            st.success(f"Saved {dest.name} to data/")
        if up_telem is not None:
            dest = data_dir / up_telem.name
            dest.write_bytes(up_telem.read())
            st.success(f"Saved {dest.name} to data/")

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Regenerate Sample Data"):
            from scripts.generate_sample_data import generate_all
            generate_all()
            st.cache_data.clear()
            st.success("Synthetic multi-modal dataset regenerated in data/.")
    with c2:
        if st.button("Run Georef Evaluation"):
            from evaluation.georef_eval import run_georef_evaluation
            run_georef_evaluation()
            st.cache_data.clear()
            st.success("Georeferencing evaluation complete.")
    with c3:
        if st.button("Run Full DisasterIQ Pipeline", type="primary"):
            from app.pipeline import run_pipeline
            os.environ["DISASTERIQ_LLM_PROVIDER"] = llm_mode
            with st.spinner("Running 5-agent LangGraph assessment & OR-Tools planner..."):
                run_pipeline(
                    weight_overrides={
                        "w1_damage": w1,
                        "w2_population": w2,
                        "w3_facilities": w3,
                        "w4_accessibility": w4,
                    }
                )
            st.cache_data.clear()
            st.success("Pipeline completed! Switch pages to explore detections, map, plan, and logs.")
            st.rerun()

elif page == "Detections":
    st.title("2. UAV Detections & Georeferenced Tracks")
    if not summary:
        st.warning("No pipeline output found yet. Run the pipeline from 'Upload / Select Data'.")
    else:
        vid_path = out_dir / "annotated_uav.mp4"
        raw_vid_path = resolve_path(cfg, cfg["data"]["uav_video"])
        csv_path = out_dir / "detections.csv"
        geojson_path = out_dir / "detections.geojson"
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.subheader("UAV Video Player & Frame Inspector")
            feed_choice = st.radio(
                "Video Feed",
                ["Annotated UAV Output (annotated_uav.mp4)", "Raw UAV Input (uav_sample.mp4)"],
                horizontal=True,
            )
            active_vid = vid_path if "Annotated" in feed_choice else raw_vid_path
            if active_vid and active_vid.exists():
                st.video(_load_bytes_cached(str(active_vid), _mtime(active_vid)), format="video/mp4")
                dl_c1, dl_c2 = st.columns(2)
                if vid_path.exists():
                    dl_c1.download_button(
                        "Download Annotated UAV Video (.mp4)",
                        _load_bytes_cached(str(vid_path), _mtime(vid_path)),
                        "annotated_uav.mp4",
                        "video/mp4",
                    )
                if raw_vid_path and raw_vid_path.exists():
                    dl_c2.download_button(
                        "Download Raw UAV Video (.mp4)",
                        _load_bytes_cached(str(raw_vid_path), _mtime(raw_vid_path)),
                        raw_vid_path.name,
                        "video/mp4",
                    )

                with st.expander("Frame-by-Frame Inspector"):
                    cap = cv2.VideoCapture(str(active_vid))
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
                    f_idx = st.slider("Frame Index", 0, max(0, total - 1), 0)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame = cap.read()
                    cap.release()
                    if ok:
                        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=f"Frame {f_idx} ({active_vid.name})", use_container_width=True)
        with c2:
            st.subheader("Deduplicated Physical Objects")
            dedup_df = pd.DataFrame(summary.get("deduplicated_objects", []))
            if not dedup_df.empty:
                st.bar_chart(dedup_df["object_class"].value_counts())
                cols = [c for c in ["track_id", "object_class", "confidence", "latitude", "longitude", "position_uncertainty_m", "damage_level"] if c in dedup_df.columns]
                st.dataframe(dedup_df[cols], use_container_width=True)
            dl_g, dl_c = st.columns(2)
            if geojson_path.exists():
                dl_g.download_button("Download GeoJSON", _load_text_cached(str(geojson_path), _mtime(geojson_path)), "detections.geojson", "application/geo+json")
            if csv_path.exists():
                dl_c.download_button("Download CSV", _load_text_cached(str(csv_path), _mtime(csv_path)), "detections.csv", "text/csv")

        if csv_path.exists():
            st.subheader("Per-Frame Georeferenced Records (detections.csv)")
            df_csv = _load_csv_cached(str(csv_path), _mtime(csv_path))
            st.dataframe(df_csv.head(100), use_container_width=True)

elif page == "Damage":
    st.title("3. Multi-Temporal Satellite Damage & SAR Flood Extent")
    if not summary:
        st.warning("Run the pipeline first.")
    else:
        st.metric("Damage Model Mode", summary.get("damage_model_mode", "n/a"))
        c1, c2, c3 = st.columns(3)
        for col, fname, title in [
            (c1, "sat_pre.tif", "Pre-Event Optical"),
            (c2, "sat_post_t1.tif", "Post-Event T1"),
            (c3, "sat_post_t2.tif", "Post-Event T2 (Latest)"),
        ]:
            p = data_dir / fname
            if p.exists():
                rgb = _load_sat_rgb_cached(str(p), _mtime(p))
                col.image(rgb, caption=title, use_container_width=True)

        st.subheader("Building Damage & Multi-Temporal T1->T2 Escalations")
        m1, m2, m3 = st.columns(3)
        m1.metric("SAR Otsu Threshold", f"{summary.get('sar_otsu_threshold_db')} dB")
        m2.metric("Flooded Area", f"{summary.get('flooded_fraction', 0)*100:.1f}%")
        m3.metric("T1->T2 Escalations", summary.get("temporal_escalations", 0))

        bld_df = pd.DataFrame(summary.get("buildings_assessed", []))
        if not bld_df.empty:
            cols = [c for c in ["building_id", "damage_level", "damage_t1", "temporal_escalated", "severity_score", "confidence"] if c in bld_df.columns]
            st.dataframe(bld_df[cols], use_container_width=True)

elif page == "Accessibility":
    st.title("4. Road Network Accessibility & Spatial Queries")
    if not summary:
        st.warning("Run the pipeline first.")
    else:
        rc = summary.get("road_status_counts", {})
        c1, c2, c3 = st.columns(3)
        c1.metric("Clear Roads", rc.get("clear", 0))
        c2.metric("Flooded Roads", rc.get("flooded", 0))
        c3.metric("Blocked Roads", rc.get("blocked", 0))

        road_rows = [r["properties"] for r in summary.get("road_statuses", [])]
        if road_rows:
            st.subheader("Road Segment Flood & Passability Status")
            st.dataframe(pd.DataFrame(road_rows), use_container_width=True)

        pq = summary.get("spatial_queries", {}).get("person_hospital_queries", [])
        if pq:
            st.subheader("Detected Stranded Persons -> Nearest Hospital Reachability")
            st.dataframe(pd.DataFrame(pq), use_container_width=True)

elif page == "Priority & Plan":
    st.title("5. Priority Scoring & OR-Tools Resource Deployment")
    if not summary:
        st.warning("Run the pipeline first.")
    else:
        map_path = out_dir / "map.html"
        if map_path.exists():
            st.subheader("Interactive Situational Awareness Map")
            components.html(_load_text_cached(str(map_path), _mtime(map_path)), height=540, scrolling=False)

        st.subheader("Ranked Priority Zones (Per-Factor Breakdown)")
        z_rows = []
        for z in summary.get("ranked_zones", []):
            fc = z["factor_contributions"]
            z_rows.append(
                {
                    "rank": z["rank"],
                    "zone_id": z["zone_id"],
                    "priority_score": z["priority_score"],
                    "+damage (w1)": fc["w1_damage"],
                    "+pop (w2)": fc["w2_population_exposed"],
                    "+vuln (w3)": fc["w3_vulnerable_facilities"],
                    "-access (w4)": fc["minus_w4_accessibility"],
                    "demand": z["demand_people"],
                    "land_reachable": z["land_reachable"],
                }
            )
        st.dataframe(pd.DataFrame(z_rows), use_container_width=True)

        st.subheader("OR-Tools Fleet Dispatch Assignments")
        a_rows = [
            {
                "unit_id": a["unit_id"],
                "type": a["unit_type"],
                "water_capable": a["water_capable"],
                "load": f"{a['load_assigned']}/{a['capacity']}",
                "stops": " -> ".join(s["zone_id"] for s in a["stops"]),
                "distance_m": a["total_distance_m"],
                "time_min": a["total_time_min"],
            }
            for a in summary.get("assignments", [])
        ]
        st.dataframe(pd.DataFrame(a_rows), use_container_width=True)

        md_p = out_dir / "report.md"
        pdf_p = out_dir / "report.pdf"
        dl1, dl2 = st.columns(2)
        if md_p.exists():
            dl1.download_button("Download Incident Report (Markdown)", _load_text_cached(str(md_p), _mtime(md_p)), "report.md")
        if pdf_p.exists():
            dl2.download_button("Download Incident Report (PDF)", _load_bytes_cached(str(pdf_p), _mtime(pdf_p)), "report.pdf", "application/pdf")

elif page == "Georeferencing Accuracy":
    st.title("6. Georeferencing Accuracy Evaluation (Synthetic Flight)")
    geval = _load_georef_eval(_mtime(out_dir / "georef_eval_metrics.json"))
    if not geval:
        st.warning("Run georeferencing evaluation first.")
    else:
        rm, tm = geval["raw_metrics"], geval["tuned_metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tuned Mean Error", f"{tm['mean_error_m']} m", delta=f"{tm['mean_error_m'] - rm['mean_error_m']:+.2f} m vs raw", delta_color="inverse")
        c2.metric("Tuned RMSE", f"{tm['rmse_m']} m")
        c3.metric("P90 Error", f"{tm['p90_error_m']} m")
        c4.metric("% Within 10 m", f"{tm['pct_within_10m']}%")

        st.info(geval.get("tuning_notes", ""))
        p1, p2 = st.columns(2)
        alt_plot = out_dir / "georef_error_vs_altitude.png"
        nad_plot = out_dir / "georef_error_vs_offnadir.png"
        if alt_plot.exists():
            p1.image(str(alt_plot), caption="Error vs. Altitude AGL", use_container_width=True)
        if nad_plot.exists():
            p2.image(str(nad_plot), caption="Error vs. Off-Nadir Angle", use_container_width=True)

elif page == "Agent Reasoning Log":
    st.title("7. Multi-Agent Reasoning Log & Explainability")
    if not summary:
        st.warning("Run the pipeline first.")
    else:
        st.subheader(f"Coordinator Executive Summary (`{summary.get('llm_mode_used')}`)")
        st.success(summary.get("executive_summary", ""))

        st.subheader("Plain-Language Zone Explanations & Uncertainty Flags")
        for exp in summary.get("explanations", []):
            with st.expander(f"#{exp['rank']} — Zone {exp['zone_id']} (Score {exp['priority_score']:.3f})", expanded=exp["rank"] <= 3):
                st.write(exp["explanation"])
                for fl in exp.get("uncertainty_flags", []):
                    st.warning(fl)

        st.subheader("Specialist Agent Execution Trace")
        for step in summary.get("reasoning_log", []):
            st.markdown(f"**[{step['agent']}]** `{step['step']}` (conf={step.get('confidence')}): {step['detail']}")
            for w in step.get("warnings", []):
                st.caption(f"⚠️ {w}")
