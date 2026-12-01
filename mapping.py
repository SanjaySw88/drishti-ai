"""Module 3: Interactive Post-Mission Folium Map & Spatial Context."""

from __future__ import annotations

from typing import Any

import folium
import pandas as pd

try:
    from modules.georef import UAVTelemetry, haversine_distance_m
except (ImportError, ModuleNotFoundError):
    from georef import UAVTelemetry, haversine_distance_m
    

# Hardcoded critical disaster-response facilities in the operational sector (Aluva/Kochi corridor)
CRITICAL_FACILITIES: list[dict[str, Any]] = [
    {
        "id": "FAC-HOSP-01",
        "name": "District General Hospital (Trauma & ICU)",
        "type": "Hospital",
        "lat": 10.0235,
        "lon": 76.3510,
        "icon": "plus-square",
        "color": "green",
        "details": "220 Beds | Trauma & Flood-Triage Wing Active | Helipad Clear",
    },
    {
        "id": "FAC-SHEL-02",
        "name": "Govt. HSS Relief Shelter Alpha",
        "type": "Relief Shelter",
        "lat": 10.0102,
        "lon": 76.3345,
        "icon": "home",
        "color": "cadetblue",
        "details": "Capacity: 450 Evacuees | DG Backup, Potable Water & Medical Aid Post",
    },
    {
        "id": "FAC-NDRF-03",
        "name": "NDRF 4th Bn Forward Staging Base",
        "type": "NDRF Base",
        "lat": 10.0085,
        "lon": 76.3540,
        "icon": "shield",
        "color": "orange",
        "details": "3 Swift-Water Rescue Platoons | 6 OBM Boats | Satellite Comms Link",
    },
]

# Hardcoded flooded / blocked road segment cutting off direct NE hospital access
FLOODED_ROAD_SEGMENT: dict[str, Any] = {
    "id": "ROAD-BLK-01",
    "name": "NH-544 Aluva-Periyar Submergence Corridor",
    "status": "FLOODED / BLOCKED (>1.4m Water Depth - Impassable to Wheeled Vehicles)",
    "coords": [
        (10.0142, 76.3430),
        (10.0170, 76.3455),
        (10.0198, 76.3482),
    ],
}

DETECTION_HEX_COLORS: dict[str, str] = {
    "person": "#F87171",
    "vehicle": "#38BDF8",
}


def compute_spatial_context(
    df: pd.DataFrame,
    telemetry: UAVTelemetry,
) -> dict[str, Any]:
    """Compute impact zone centroid and distances to critical facilities & hazard road."""
    if not df.empty:
        centroid_lat = float(df["latitude"].mean())
        centroid_lon = float(df["longitude"].mean())
    else:
        centroid_lat = telemetry.drone_lat
        centroid_lon = telemetry.drone_lon

    facility_distances: list[dict[str, Any]] = []
    for fac in CRITICAL_FACILITIES:
        dist_m = haversine_distance_m(centroid_lat, centroid_lon, fac["lat"], fac["lon"])
        facility_distances.append(
            {
                **fac,
                "distance_m": round(dist_m, 1),
                "distance_km": round(dist_m / 1000.0, 2),
            }
        )
    facility_distances.sort(key=lambda x: x["distance_m"])

    mid_idx = len(FLOODED_ROAD_SEGMENT["coords"]) // 2
    road_lat, road_lon = FLOODED_ROAD_SEGMENT["coords"][mid_idx]
    road_dist_m = haversine_distance_m(centroid_lat, centroid_lon, road_lat, road_lon)

    return {
        "centroid": (round(centroid_lat, 6), round(centroid_lon, 6)),
        "facilities": facility_distances,
        "flooded_road": {
            **FLOODED_ROAD_SEGMENT,
            "distance_m": round(road_dist_m, 1),
            "distance_km": round(road_dist_m / 1000.0, 2),
        },
    }


def build_mission_map(
    df: pd.DataFrame,
    telemetry: UAVTelemetry,
    spatial_context: dict[str, Any],
) -> folium.Map:
    """Create interactive post-mission Folium map with detections, facilities & blocked road."""
    centroid_lat, centroid_lon = spatial_context["centroid"]

    m = folium.Map(
        location=[centroid_lat, centroid_lon],
        zoom_start=15,
        tiles=None,
        control_scale=True,
    )

    # Tactical dark base layer + OSM & Esri Satellite toggles
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        name="Tactical Dark (CartoDB)",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        subdomains="abcd",
    ).add_to(m)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        name="Satellite Imagery (Esri)",
        attr="Esri",
    ).add_to(m)

    # 1. Plot Flooded / Blocked Road Segment
    road = FLOODED_ROAD_SEGMENT
    road_layer = folium.FeatureGroup(name="Flooded / Blocked Road Segment", show=True)
    folium.PolyLine(
        locations=road["coords"],
        color="#FF2E4C",
        weight=7,
        opacity=0.9,
        dash_array="10, 6",
        tooltip=f"BLOCKED: {road['name']}",
        popup=folium.Popup(
            f"<b>{road['name']}</b><br>"
            f"<span style='color:#FF2E4C;'><b>{road['status']}</b></span><br>"
            f"Route Status: Closed to ambulances & trucks",
            max_width=280,
        ),
    ).add_to(road_layer)

    # Warning markers at both ends of the blocked corridor
    for end_idx, label in [(0, "Road Closure South Gate"), (-1, "Road Closure North Gate")]:
        pt = road["coords"][end_idx]
        folium.Marker(
            location=pt,
            icon=folium.Icon(color="red", icon="exclamation-triangle", prefix="fa"),
            tooltip=f"{label}: {road['name']}",
        ).add_to(road_layer)
    road_layer.add_to(m)

    # 2. Plot 3 Critical Facilities
    fac_layer = folium.FeatureGroup(name="Critical Response Facilities", show=True)
    for fac in spatial_context["facilities"]:
        popup_html = (
            f"<b>{fac['name']}</b><br>"
            f"Type: <b>{fac['type']}</b><br>"
            f"Distance from Impact Zone: <b>{fac['distance_m']:.0f} m ({fac['distance_km']:.2f} km)</b><br>"
            f"Coords: {fac['lat']:.5f}, {fac['lon']:.5f}<br>"
            f"Info: {fac['details']}"
        )
        folium.Marker(
            location=[fac["lat"], fac["lon"]],
            icon=folium.Icon(color=fac["color"], icon=fac["icon"], prefix="fa"),
            tooltip=f"{fac['type']}: {fac['name']} ({fac['distance_km']:.2f} km)",
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(fac_layer)
    fac_layer.add_to(m)

    # 3. Plot UAV Platform Location
    uav_layer = folium.FeatureGroup(name="UAV Telemetry Position", show=True)
    folium.Marker(
        location=[telemetry.drone_lat, telemetry.drone_lon],
        icon=folium.Icon(color="purple", icon="plane", prefix="fa"),
        tooltip=(
            f"UAV Position | Alt: {telemetry.altitude_m:.0f}m | "
            f"Pitch: {telemetry.camera_pitch_deg:.0f} deg"
        ),
        popup=folium.Popup(
            f"<b>ISRO-DMSP Recon UAV</b><br>"
            f"Lat/Lon: {telemetry.drone_lat:.6f}, {telemetry.drone_lon:.6f}<br>"
            f"Altitude: {telemetry.altitude_m:.1f} m AGL<br>"
            f"Camera Pitch: {telemetry.camera_pitch_deg:.1f} deg<br>"
            f"Focal Length: {telemetry.focal_length_mm:.1f} mm",
            max_width=260,
        ),
    ).add_to(uav_layer)
    uav_layer.add_to(m)

    # 4. Plot Georeferenced Detections
    det_layer = folium.FeatureGroup(name="Georeferenced Detections (YOLO26n)", show=True)
    for _, row in df.iterrows():
        cat = str(row["category"])
        hex_color = DETECTION_HEX_COLORS.get(cat, "#38BDF8")
        radius = 8 if cat == "person" else 9
        popup_html = (
            f"<b>{row['detection_id']} — {str(row['object_class']).upper()}</b><br>"
            f"Confidence: <b>{float(row['confidence']):.1%}</b><br>"
            f"Lat/Lon: {float(row['latitude']):.6f}, {float(row['longitude']):.6f}<br>"
            f"BBox (px): {row['bounding_box']}<br>"
            f"Timestamp: {row['timestamp']}"
        )
        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=radius,
            color=hex_color,
            weight=2,
            fill=True,
            fill_color=hex_color,
            fill_opacity=0.78,
            tooltip=f"{row['detection_id']}: {row['object_class']} ({float(row['confidence']):.0%})",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(det_layer)
    det_layer.add_to(m)

    # Fit bounds cleanly if UAV is within 15 km of the sector facilities
    if spatial_context["facilities"] and spatial_context["facilities"][0]["distance_m"] < 15000:
        pts: list[list[float]] = [
            [telemetry.drone_lat, telemetry.drone_lon],
            *[[f["lat"], f["lon"]] for f in CRITICAL_FACILITIES],
            *[[c[0], c[1]] for c in FLOODED_ROAD_SEGMENT["coords"]],
        ]
        if not df.empty:
            pts.extend([[float(r["latitude"]), float(r["longitude"])] for _, r in df.iterrows()])
        m.fit_bounds(pts, padding=(30, 30))

    folium.LayerControl(collapsed=False).add_to(m)
    return m
