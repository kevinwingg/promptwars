"""Markdown and PDF incident report generator for DisasterIQ."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timezone

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib import colors


def generate_incident_reports(
    out_dir: str | Path,
    summary: dict,
    georef_eval: Optional[dict] = None,
) -> tuple[Path, Path]:
    """Write outputs/report.md and outputs/report.pdf with top zones and explanations."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    zones = summary.get("ranked_zones", [])[:6]
    assignments = summary.get("assignments", [])
    explanations = summary.get("explanations", [])
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # 1. Markdown report
    lines = [
        "# DisasterIQ Incident Assessment & Response Report",
        f"**Generated:** {ts}  ",
        f"**Agent Mode:** `{summary.get('llm_mode_used', 'rule_based')}`  ",
        f"**Damage Model:** `{summary.get('damage_model_mode', 'heuristic_fallback')}`  ",
        "",
        "## Executive Summary",
        summary.get("executive_summary", ""),
        "",
        "## Key Metrics",
        f"- **Unique Georeferenced UAV Objects:** {len(summary.get('deduplicated_objects', []))}",
        f"- **SAR Otsu Flood Threshold:** {summary.get('sar_otsu_threshold_db')} dB ({summary.get('flooded_fraction', 0)*100:.1f}% inundated)",
        f"- **Buildings Assessed:** {len(summary.get('buildings_assessed', []))} ({summary.get('building_damage_counts', {})})",
        f"- **Road Statuses:** {summary.get('road_status_counts', {})}",
        f"- **Dispatch Coverage:** {summary.get('total_served', 0)}/{summary.get('total_demand', 0)} demand served by {len(assignments)} units",
        "",
    ]

    if georef_eval:
        tm = georef_eval.get("tuned_metrics", {})
        rm = georef_eval.get("raw_metrics", {})
        lines.extend([
            "## Georeferencing Accuracy (Synthetic Flight Evaluation)",
            f"- **Raw Single-Frame:** Mean={rm.get('mean_error_m')} m, RMSE={rm.get('rmse_m')} m, <=10m={rm.get('pct_within_10m')}%",
            f"- **GCP-Calibrated + Kalman:** Mean={tm.get('mean_error_m')} m, RMSE={tm.get('rmse_m')} m, Median={tm.get('median_error_m')} m, P90={tm.get('p90_error_m')} m, <=10m={tm.get('pct_within_10m')}%",
            "",
        ])

    lines.extend([
        "## Top Priority Zones & Factor Breakdown",
        "| Rank | Zone | Priority | +Damage | +Population | +Facilities | -Access | Demand | Land Reachable |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for z in zones:
        c = z["factor_contributions"]
        lines.append(
            f"| {z['rank']} | {z['zone_id']} | {z['priority_score']:.3f} | "
            f"+{c['w1_damage']:.3f} | +{c['w2_population_exposed']:.3f} | "
            f"+{c['w3_vulnerable_facilities']:.3f} | {c['minus_w4_accessibility']:+.3f} | "
            f"{z['demand_people']} | {z['land_reachable']} |"
        )

    lines.extend(["", "## Explainable Recommendations & Uncertainty Flags"])
    for exp in explanations:
        lines.append(f"### #{exp['rank']} — Zone {exp['zone_id']} (Assigned: {', '.join(exp['assigned_units']) or 'None'})")
        lines.append(exp["explanation"])
        if exp.get("uncertainty_flags"):
            lines.append("- **Uncertainty Flags:** " + "; ".join(exp["uncertainty_flags"]))
        lines.append("")

    lines.extend(["## Dispatched Fleet Routes"])
    for a in assignments:
        stops = " -> ".join(s["zone_id"] for s in a["stops"])
        lines.append(
            f"- **{a['unit_id']}** ({a['unit_type']}): Depot -> {stops} -> Depot | "
            f"Load {a['load_assigned']}/{a['capacity']} | {a['total_distance_m']:.0f} m | {a['total_time_min']:.1f} min"
        )

    md_path = out / "report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # 2. PDF report via ReportLab
    pdf_path = out / "report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, title="DisasterIQ Incident Report")
    styles = getSampleStyleSheet()
    story = [
        Paragraph("DisasterIQ Incident Assessment & Response Report", styles["Title"]),
        Paragraph(f"Generated: {ts} | Agent Mode: {summary.get('llm_mode_used', 'rule_based')}", styles["Normal"]),
        Spacer(1, 10),
        Paragraph("Executive Summary", styles["Heading2"]),
        Paragraph(summary.get("executive_summary", ""), styles["Normal"]),
        Spacer(1, 10),
        Paragraph("Top Priority Zones", styles["Heading2"]),
    ]

    table_data = [["Rank", "Zone", "Score", "+Dmg", "+Pop", "+Vuln", "-Acc", "Demand", "Land"]]
    for z in zones:
        c = z["factor_contributions"]
        table_data.append([
            str(z["rank"]),
            z["zone_id"],
            f"{z['priority_score']:.3f}",
            f"+{c['w1_damage']:.3f}",
            f"+{c['w2_population_exposed']:.3f}",
            f"+{c['w3_vulnerable_facilities']:.3f}",
            f"{c['minus_w4_accessibility']:+.3f}",
            str(z["demand_people"]),
            "Yes" if z["land_reachable"] else "Boat",
        ])

    tbl = Table(table_data)
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ])
    )
    story.append(tbl)
    story.append(Spacer(1, 12))
    story.append(Paragraph("Zone Explanations & Routing Rationale", styles["Heading2"]))
    for exp in explanations:
        story.append(Paragraph(f"<b>Zone {exp['zone_id']} (Rank #{exp['rank']})</b>: {exp['explanation']}", styles["Normal"]))
        if exp.get("uncertainty_flags"):
            story.append(Paragraph("<i>Flags: " + "; ".join(exp["uncertainty_flags"]) + "</i>", styles["Normal"]))
        story.append(Spacer(1, 6))

    doc.build(story)
    return md_path, pdf_path
