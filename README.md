# DRISHTI-AI: Agentic AI-Powered Disaster Assessment & Emergency Response System

Aligned with **ISRO's Disaster Management Support Programme (DMSP)**, DRISHTI-AI is a modular Streamlit command-center application that transforms raw UAV disaster reconnaissance imagery into georeferenced GIS outputs, tactical Folium maps, and a 3-stage agentic emergency dispatch plan.

## Project Structure

```text
drishti_ai/
├── app.py                     # Main dark-mode Streamlit Command Center UI
├── flood_sample.jpg           # Default flood aerial reconnaissance frame
├── requirements.txt           # Python dependencies
├── .streamlit/
│   └── config.toml            # Dark-mode command-center theme
└── modules/
    ├── __init__.py
    ├── vision.py              # Module 1: Edge-optimized YOLO26n detection (conf >= 0.45, Submerged Vehicle relabeling)
    ├── georef.py              # Module 2: Pinhole + pitch UAV georeferencing, CSV/GeoJSON, & accuracy eval
    ├── mapping.py             # Module 3: Interactive Folium map (detections, 3 facilities, blocked road)
    └── agents.py              # Module 4: 3-Agent AI pipeline (Gemini / OpenAI / Simulation fallback)
```

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```
