"""Module 4: 3-Agent AI Decision-Support Pipeline (Damage, Spatial/Route, Dispatch)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

try:
    from modules.georef import UAVTelemetry
except (ImportError, ModuleNotFoundError):
    from georef import UAVTelemetry

def _build_situation_brief(
    df: pd.DataFrame,
    counts: dict[str, int],
    telemetry: UAVTelemetry,
    spatial_context: dict[str, Any],
    accuracy_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Assemble structured mission telemetry & detection facts for all 3 agents."""
    class_breakdown = (
        df["object_class"].value_counts().to_dict() if not df.empty else {}
    )
    return {
        "mission": "ISRO Disaster Management Support Programme (DMSP) — Rapid Flood Recon",
        "uav_telemetry": {
            "drone_lat": telemetry.drone_lat,
            "drone_lon": telemetry.drone_lon,
            "altitude_m": telemetry.altitude_m,
            "camera_pitch_deg": telemetry.camera_pitch_deg,
            "focal_length_mm": telemetry.focal_length_mm,
        },
        "detections_summary": {
            "total": counts.get("total", 0),
            "people": counts.get("person", 0),
            "vehicles": counts.get("vehicle", 0),
            "class_breakdown": class_breakdown,
        },
        "georef_accuracy": {
            "mean_error_m": accuracy_metrics["mean_error_m"],
            "target_m": accuracy_metrics["target_m"],
            "meets_target": accuracy_metrics["meets_target"],
        },
        "impact_centroid": spatial_context["centroid"],
        "facilities": [
            {
                "name": f["name"],
                "type": f["type"],
                "distance_m": f["distance_m"],
                "distance_km": f["distance_km"],
                "lat": f["lat"],
                "lon": f["lon"],
                "details": f["details"],
            }
            for f in spatial_context["facilities"]
        ],
        "flooded_road_segment": spatial_context["flooded_road"],
    }


def _run_simulation_pipeline(brief: dict[str, Any]) -> dict[str, Any]:
    """Deterministic, situation-aware 3-agent simulation mode (zero API key required)."""
    det = brief["detections_summary"]
    people = det["people"]
    vehicles = det["vehicles"]
    total = det["total"]
    breakdown = det["class_breakdown"]

    if people >= 4 or (people >= 1 and vehicles >= 3) or total >= 6:
        severity = "CRITICAL"
    elif people >= 1 or vehicles >= 1:
        severity = "HIGH"
    else:
        severity = "MEDIUM"

    c_lat, c_lon = brief["impact_centroid"]
    breakdown_str = ", ".join(f"{k}: {v}" for k, v in breakdown.items()) or "None detected"
    acc = brief["georef_accuracy"]

    fac_by_type = {f["type"]: f for f in brief["facilities"]}
    shelter = fac_by_type.get("Relief Shelter", brief["facilities"][0])
    hospital = fac_by_type.get("Hospital", brief["facilities"][0])
    ndrf = fac_by_type.get("NDRF Base", brief["facilities"][-1])
    blocked_road = brief["flooded_road_segment"]

    if total == 0:
        zone_note = (
            "No target civilian or vehicle signatures exceeded the 0.45 confidence threshold; "
            "sector remains under precautionary hydrological watch."
        )
    else:
        zone_note = (
            f"Primary inundation pocket at `({c_lat:.5f}, {c_lon:.5f})` with "
            f"**{vehicles}** stranded/submerged vehicle(s) (>=0.8m–1.4m water depth) "
            f"and **{people}** exposed person(s) requiring rapid extraction."
        )

    agent1_md = (
        f"- **Severity:** `{severity}`\n"
        f"- **Verified Targets (YOLO26n, conf >= 0.45):** {total} ({breakdown_str})\n"
        f"- **Exposed Civilians:** {people} — "
        f"{'Immediate water-extraction priority.' if people > 0 else 'No exposed pedestrians confirmed.'}\n"
        f"- **Submerged / Stranded Vehicles:** {vehicles} — "
        f"{'Indicates arterial road inundation and potential trapped occupants.' if vehicles > 0 else 'No stranded vehicles flagged.'}\n"
        f"- **Zone Impact:** {zone_note} Georeference accuracy: **{acc['mean_error_m']:.2f} m** (<=10 m target)."
    )

    agent2_md = (
        f"- **Impact Centroid:** `{c_lat:.5f}° N, {c_lon:.5f}° E`\n"
        f"- **Nearest Relief Shelter:** {shelter['name']} — **{shelter['distance_km']:.2f} km** ({shelter['distance_m']:.0f} m SW)\n"
        f"- **Nearest Trauma Hospital:** {hospital['name']} — **{hospital['distance_km']:.2f} km** ({hospital['distance_m']:.0f} m NE)\n"
        f"- **Nearest NDRF Base:** {ndrf['name']} — **{ndrf['distance_km']:.2f} km** ({ndrf['distance_m']:.0f} m SE)\n"
        f"- **Blocked Route:** `{blocked_road['name']}` ({blocked_road['distance_m']:.0f} m away) — **IMPASSABLE**\n"
        f"- **Accessible Corridors:** Western boat extraction to **{shelter['name']}**, "
        f"plus SE NDRF launch corridor bypassing NH-544."
    )

    boats_needed = max(1, (people + 3) // 4 + (1 if vehicles >= 1 else 0))
    ndrf_teams = 2 if severity == "CRITICAL" else 1
    med_kits = max(4, people * 2 + vehicles * 2)
    priority_tier = (
        "PRIORITY-1 IMMEDIATE SCRAMBLE"
        if severity == "CRITICAL"
        else ("PRIORITY-2 URGENT DISPATCH" if severity == "HIGH" else "PRIORITY-3 STANDBY RECON")
    )
    team_lbl = "Team" if ndrf_teams == 1 else "Teams"
    boat_lbl = "OBM Rescue Boat" if boats_needed == 1 else "OBM Rescue Boats"

    agent3_md = (
        f"- **Authorization:** `{priority_tier}`\n"
        f"- **Swift-Water Rescue:** Deploy **{ndrf_teams} NDRF {team_lbl}** with **{boats_needed} {boat_lbl}** "
        f"from **{ndrf['name']}** via SE bypass route (avoiding `{blocked_road['name']}`).\n"
        f"- **Triage & Evacuation:** Sweep **{vehicles}** submerged vehicle(s) and extract **{people}** person(s) "
        f"to **{shelter['name']}** ({shelter['distance_km']:.2f} km SW); stage **2 ALS ambulances** + **{med_kits} trauma kits**.\n"
        f"- **Hospital Transfer:** Route critical patients from Relief Shelter via outer western perimeter to "
        f"**{hospital['name']}**; maintain YOLO26n UAV overwatch at {brief['uav_telemetry']['altitude_m']:.0f} m AGL."
    )

    return {
        "mode": "Simulation Mode",
        "fallback_reason": None,
        "agent_1": {
            "title": "Damage Analyst",
            "severity": severity,
            "content": agent1_md,
        },
        "agent_2": {
            "title": "Spatial Reasoner",
            "severity": severity,
            "content": agent2_md,
        },
        "agent_3": {
            "title": "Resource Commander",
            "priority": priority_tier,
            "content": agent3_md,
        },
    }


def _call_gemini(api_key: str, system_instruction: str, prompt: str) -> str:
    """Invoke Gemini 4 Hydrogen via the google-genai Interactions API."""
    from google import genai

    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(
        model="gemini-4-hydrogen",
        input=prompt,
        system_instruction=system_instruction,
    )
    if not interaction.output_text:
        raise RuntimeError("Empty response returned by Gemini API.")
    return interaction.output_text.strip()


def _call_openai(api_key: str, system_instruction: str, prompt: str) -> str:
    """Invoke OpenAI Chat Completions API."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    text = resp.choices[0].message.content
    if not text:
        raise RuntimeError("Empty response returned by OpenAI API.")
    return text.strip()


def run_agentic_pipeline(
    df: pd.DataFrame,
    counts: dict[str, int],
    telemetry: UAVTelemetry,
    spatial_context: dict[str, Any],
    accuracy_metrics: dict[str, Any],
    provider: str = "Simulation Mode",
    api_key: str = "",
) -> dict[str, Any]:
    """Run the 3-stage Agentic AI pipeline with automatic fallback simulation."""
    brief = _build_situation_brief(df, counts, telemetry, spatial_context, accuracy_metrics)
    sim_result = _run_simulation_pipeline(brief)

    cleaned_key = api_key.strip()
    if provider == "Simulation Mode" or not cleaned_key:
        return sim_result

    brief_json = json.dumps(brief, indent=2)
    caller = _call_gemini if "Gemini" in provider else _call_openai
    model_label = "Gemini (gemini-4-hydrogen)" if "Gemini" in provider else "OpenAI (gpt-4o-mini)"

    try:
        a1_out = caller(
            cleaned_key,
            (
                "You are Agent 1 (Damage Analyst) in ISRO's DRISHTI-AI system. "
                "Summarize detected objects, estimate affected flood zones, and assign "
                "a severity level (CRITICAL, HIGH, or MEDIUM) concisely in bullet points."
            ),
            f"Analyze this UAV telemetry and detection brief:\n{brief_json}",
        )

        a2_out = caller(
            cleaned_key,
            (
                "You are Agent 2 (Spatial Reasoner) in ISRO's DRISHTI-AI system. "
                "Analyze distances to Hospital, Relief Shelter, and NDRF Base, and "
                "identify accessible vs. blocked routes concisely in bullet points."
            ),
            (
                f"Mission Telemetry:\n{brief_json}\n\n"
                f"Damage Analyst Output:\n{a1_out}\n\n"
                "Provide spatial and route reasoning."
            ),
        )

        a3_out = caller(
            cleaned_key,
            (
                "You are Agent 3 (Resource Commander) in ISRO's DRISHTI-AI system. "
                "Produce a prioritized, explainable dispatch plan (teams, boats, medical "
                "supplies, exact routes) concisely in bullet points."
            ),
            (
                f"Mission Telemetry:\n{brief_json}\n\n"
                f"Damage Analyst:\n{a1_out}\n\n"
                f"Spatial Reasoner:\n{a2_out}\n\n"
                "Output the prioritized dispatch plan."
            ),
        )

        return {
            "mode": f"Live LLM — {model_label}",
            "fallback_reason": None,
            "agent_1": {
                "title": "Damage Analyst",
                "severity": sim_result["agent_1"]["severity"],
                "content": a1_out,
            },
            "agent_2": {
                "title": "Spatial Reasoner",
                "severity": sim_result["agent_2"]["severity"],
                "content": a2_out,
            },
            "agent_3": {
                "title": "Resource Commander",
                "priority": sim_result["agent_3"]["priority"],
                "content": a3_out,
            },
        }
    except Exception as exc:
        sim_result["mode"] = "Simulation Mode (API Fallback)"
        sim_result["fallback_reason"] = f"{model_label} error ({exc}); reverted to simulation."
        return sim_result
