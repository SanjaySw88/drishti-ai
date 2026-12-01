"""DRISHTI-AI: Sleek Dark-Mode Disaster Assessment & Emergency Response Command UI."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

_USE_MODULES_PKG = all(
    (APP_DIR / "modules" / name).exists()
    for name in ("agents.py", "georef.py", "mapping.py", "vision.py")
)

if _USE_MODULES_PKG:
    from modules.agents import run_agentic_pipeline
    from modules.georef import (
        UAVTelemetry,
        dataframe_to_csv_bytes,
        dataframe_to_geojson_str,
        evaluate_positional_accuracy,
        georeference_detections,
    )
    from modules.mapping import build_mission_map, compute_spatial_context
    from modules.vision import load_yolo_model, run_edge_detection
else:
    from agents import run_agentic_pipeline
    from georef import (
        UAVTelemetry,
        dataframe_to_csv_bytes,
        dataframe_to_geojson_str,
        evaluate_positional_accuracy,
        georeference_detections,
    )
    from mapping import build_mission_map, compute_spatial_context
    from vision import load_yolo_model, run_edge_detection

DEFAULT_SAMPLE_IMAGE = APP_DIR / "flood_sample.jpg"

st.set_page_config(
    page_title="DRISHTI-AI",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #090D16;
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0D1320;
        border-right: 1px solid #1F2937;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    .topbar {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        padding: 0.2rem 0 1rem 0;
        border-bottom: 1px solid #1F2937;
        margin-bottom: 1.15rem;
    }
    .topbar-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .pill-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.3);
        letter-spacing: 0.02em;
    }
    .kpi-card {
        background: rgba(17, 24, 39, 0.85);
        backdrop-filter: blur(10px);
        border: 1px solid #1F2937;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 1rem;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #38BDF8;
        margin-top: 0.3rem;
        font-weight: 500;
    }
    .glass-card, div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17, 24, 39, 0.88);
        backdrop-filter: blur(10px);
        border: 1px solid #1F2937 !important;
        border-radius: 12px !important;
        padding: 1rem 1.15rem !important;
        margin-bottom: 1rem;
    }
    .card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.7rem;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid #1F2937;
    }
    .card-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: #F8FAFC;
        margin: 0;
    }
    .status-pill {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.12);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .status-crit {
        background: rgba(248, 113, 113, 0.14);
        color: #FCA5A5;
        border-color: rgba(248, 113, 113, 0.4);
    }
    .status-ok {
        background: rgba(52, 211, 153, 0.14);
        color: #6EE7B7;
        border-color: rgba(52, 211, 153, 0.4);
    }
    .img-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    /* Sleek Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid #1F2937;
        padding-bottom: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 0.45rem 1.05rem;
        color: #94A3B8;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(56, 189, 248, 0.12) !important;
        border-color: #38BDF8 !important;
        color: #38BDF8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading YOLO26n edge model...")
def get_cached_yolo_model():
    return load_yolo_model("yolo26n.pt")


def render_sidebar() -> tuple[Image.Image | None, float, UAVTelemetry, str, str]:
    """Render minimal sidebar with collapsed expander sections."""
    st.sidebar.markdown("### 🛰️ Mission Controls")

    with st.sidebar.expander("Imagery & Vision", expanded=False):
        uploaded = st.file_uploader(
            "Upload UAV Frame",
            type=["jpg", "jpeg", "png", "webp"],
            help="Defaults to flood_sample.jpg when empty.",
        )
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.45,
            max_value=0.90,
            value=0.45,
            step=0.05,
        )

    active_image: Image.Image | None = None
    if uploaded is not None:
        active_image = Image.open(uploaded)
    elif DEFAULT_SAMPLE_IMAGE.exists():
        active_image = Image.open(DEFAULT_SAMPLE_IMAGE)

    with st.sidebar.expander("UAV Telemetry", expanded=False):
        drone_lat = st.slider(
            "Drone Latitude (°N)",
            min_value=9.9600,
            max_value=10.0700,
            value=10.0159,
            step=0.0002,
            format="%.4f",
        )
        drone_lon = st.slider(
            "Drone Longitude (°E)",
            min_value=76.2900,
            max_value=76.4000,
            value=76.3419,
            step=0.0002,
            format="%.4f",
        )
        altitude_m = st.slider(
            "Altitude AGL (m)",
            min_value=30.0,
            max_value=300.0,
            value=120.0,
            step=5.0,
        )
        camera_pitch_deg = st.slider(
            "Camera Pitch (°)",
            min_value=-90.0,
            max_value=-15.0,
            value=-45.0,
            step=1.0,
        )
        focal_length_mm = st.slider(
            "Focal Length (mm)",
            min_value=12.0,
            max_value=50.0,
            value=24.0,
            step=1.0,
        )

    with st.sidebar.expander("AI Agents Config", expanded=False):
        provider = st.selectbox(
            "Provider",
            options=[
                "Simulation Mode",
                "Google Gemini (gemini-4-hydrogen)",
                "OpenAI (gpt-4o-mini)",
            ],
            index=0,
        )
        api_key = ""
        if provider != "Simulation Mode":
            api_key = st.text_input(
                "API Key",
                type="password",
                placeholder="Optional — auto-fallbacks on error",
            )

    telemetry = UAVTelemetry(
        drone_lat=drone_lat,
        drone_lon=drone_lon,
        altitude_m=altitude_m,
        camera_pitch_deg=camera_pitch_deg,
        focal_length_mm=focal_length_mm,
    )
    return active_image, conf_threshold, telemetry, provider, api_key


def _kpi_card(label: str, value: str, sub: str) -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def main() -> None:
    st.markdown(
        """
        <div class="topbar">
            <h1 class="topbar-title">DRISHTI-AI</h1>
            <span class="pill-badge">ISRO Disaster Management Support</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_image, conf_threshold, telemetry, provider, api_key = render_sidebar()

    if active_image is None:
        st.error(f"No UAV image found. Upload a frame or place `flood_sample.jpg` in `{APP_DIR}`.")
        return

    model = get_cached_yolo_model()
    vision_out = run_edge_detection(model, active_image, conf_threshold=conf_threshold)
    detections = vision_out["detections"]
    counts = vision_out["counts"]

    geo_df = georeference_detections(detections, vision_out["image_size"], telemetry)
    acc = evaluate_positional_accuracy(geo_df, telemetry)
    spatial_context = compute_spatial_context(geo_df, telemetry)
    pipeline_out = run_agentic_pipeline(
        df=geo_df,
        counts=counts,
        telemetry=telemetry,
        spatial_context=spatial_context,
        accuracy_metrics=acc,
        provider=provider,
        api_key=api_key,
    )

    threat_level = pipeline_out["agent_1"]["severity"]
    err_status = "Within <=10m target" if acc["meets_target"] else "Exceeds 10m target"

    # Single clean row of 4 minimal KPI cards
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        _kpi_card(
            "Detected Assets",
            str(counts["total"]),
            f"{counts['vehicle']} Vehicle(s) • {counts['person']} Person(s)",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        _kpi_card(
            "Mean Positional Error",
            f"{acc['mean_error_m']:.2f} m",
            err_status,
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        _kpi_card(
            "Threat Level",
            threat_level,
            pipeline_out["agent_3"]["priority"],
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        _kpi_card(
            "Edge Model",
            "YOLO26n",
            f"{vision_out['inference_ms']:.0f} ms • Edge GPU Ready",
        ),
        unsafe_allow_html=True,
    )

    tab_vision, tab_geo, tab_map, tab_agents = st.tabs(
        ["Vision", "Georeferencing", "Tactical Map", "AI Agents"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Vision (side-by-side Original vs. Annotated, equal height)
    # ------------------------------------------------------------------
    with tab_vision:
        c_orig, c_ann = st.columns(2, gap="medium")
        with c_orig:
            with st.container(border=True):
                st.markdown('<div class="img-label">Original UAV Frame</div>', unsafe_allow_html=True)
                st.image(active_image, use_container_width=True)
        with c_ann:
            with st.container(border=True):
                st.markdown(
                    f'<div class="img-label">YOLO26n Annotated (conf >= {max(conf_threshold, 0.45):.2f})</div>',
                    unsafe_allow_html=True,
                )
                st.image(vision_out["annotated_image"], use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: Georeferencing (Dataframe + Downloads + Accuracy Check)
    # ------------------------------------------------------------------
    with tab_geo:
        g_left, g_right = st.columns([2.2, 1.0], gap="medium")
        with g_left:
            with st.container(border=True):
                st.markdown('<div class="img-label">Georeferenced Detections</div>', unsafe_allow_html=True)
                if geo_df.empty:
                    st.info("No detections above confidence threshold.")
                else:
                    cols = [
                        "detection_id",
                        "object_class",
                        "confidence",
                        "bounding_box",
                        "latitude",
                        "longitude",
                        "timestamp",
                    ]
                    st.dataframe(geo_df[cols], use_container_width=True, hide_index=True)

        with g_right:
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="card-header">
                        <span class="card-title">Accuracy &amp; Exports</span>
                        <span class="status-pill status-ok">&le;10m Target</span>
                    </div>
                    <div style="font-size:0.86rem; color:#CBD5E1; line-height:1.6;">
                        <b>Mean Error:</b> {acc['mean_error_m']:.2f} m<br>
                        <b>RMSE:</b> {acc['rmse_m']:.2f} m<br>
                        <b>Max Error:</b> {acc['max_error_m']:.2f} m
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.download_button(
                label="Download CSV",
                data=dataframe_to_csv_bytes(geo_df),
                file_name="drishti_georef_detections.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.download_button(
                label="Download GeoJSON",
                data=dataframe_to_geojson_str(geo_df),
                file_name="drishti_georef_detections.geojson",
                mime="application/geo+json",
                use_container_width=True,
            )
            with st.expander("4 Ground-Truth Checkpoints", expanded=False):
                st.dataframe(acc["checkpoints_df"], use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: Tactical Map (Full-width Folium Map)
    # ------------------------------------------------------------------
    with tab_map:
        mission_map = build_mission_map(geo_df, telemetry, spatial_context)
        st_folium(mission_map, width=None, height=540, returned_objects=[])

    # ------------------------------------------------------------------
    # TAB 4: AI Agents (3 sleek spaced-out cards)
    # ------------------------------------------------------------------
    with tab_agents:
        if pipeline_out["fallback_reason"]:
            st.warning(pipeline_out["fallback_reason"])

        a1 = pipeline_out["agent_1"]
        a2 = pipeline_out["agent_2"]
        a3 = pipeline_out["agent_3"]

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            with st.container(border=True):
                sev_cls = "status-crit" if a1["severity"] == "CRITICAL" else "status-pill"
                st.markdown(
                    f'<div class="card-header">'
                    f'<span class="card-title">1. {a1["title"]}</span>'
                    f'<span class="status-pill {sev_cls}">{a1["severity"]}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(a1["content"])

        with c2:
            with st.container(border=True):
                st.markdown(
                    f'<div class="card-header">'
                    f'<span class="card-title">2. {a2["title"]}</span>'
                    f'<span class="status-pill">Route Analysis</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(a2["content"])

        with c3:
            with st.container(border=True):
                st.markdown(
                    f'<div class="card-header">'
                    f'<span class="card-title">3. {a3["title"]}</span>'
                    f'<span class="status-pill status-ok">{a3["priority"]}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(a3["content"])


if __name__ == "__main__":
    main()
