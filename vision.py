"""Module 1: Edge-Optimized Vision (YOLO26n) for aerial disaster detection."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# COCO class IDs relevant to flood reconnaissance
TARGET_CLASSES: dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    8: "boat",
}

CATEGORY_MAP: dict[str, str] = {
    "person": "person",
    "car": "vehicle",
    "motorcycle": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "Submerged Vehicle": "vehicle",
}

# BGR colors for OpenCV drawing
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (113, 113, 248),    # Soft Coral Red (#F87171)
    "vehicle": (248, 189, 56),    # Crisp Cyan (#38BDF8)
}


def load_yolo_model(model_path: str = "yolo26n.pt") -> YOLO:
    """Load pre-trained YOLO26n weights for edge/embedded GPU deployment."""
    return YOLO(model_path)


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _find_non_overlapping_rect(
    x1: int,
    y1: int,
    y2: int,
    tw: int,
    th: int,
    img_w: int,
    img_h: int,
    placed: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Place a sleek label pill near the box without overlapping earlier labels."""
    pad_x, pad_y = 5, 3
    box_w = tw + 2 * pad_x
    box_h = th + 2 * pad_y

    lx1 = max(0, min(x1, img_w - box_w))
    lx2 = lx1 + box_w

    candidates_y = [
        y1 - box_h - 2,
        y1 + 2,
        y2 + 2,
    ]
    # Add vertical nudges if tight clusters exist
    for step in range(1, 6):
        candidates_y.append(y1 - (step + 1) * (box_h + 2))
        candidates_y.append(y2 + step * (box_h + 2))

    for cy1 in candidates_y:
        cy2 = cy1 + box_h
        if cy1 < 0 or cy2 > img_h:
            continue
        cand = (lx1, cy1, lx2, cy2)
        if not any(_rects_overlap(cand, prev) for prev in placed):
            return cand

    cy1 = max(0, min(y1 - box_h - 2, img_h - box_h))
    return (lx1, cy1, lx2, cy1 + box_h)


def _draw_sleek_boxes(
    img_rgb: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Render thin bounding boxes and crisp non-overlapping labels."""
    annotated_bgr = cv2.cvtColor(img_rgb.copy(), cv2.COLOR_RGB2BGR)
    h, w = annotated_bgr.shape[:2]

    thickness = 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.44
    font_thickness = 1
    placed_rects: list[tuple[int, int, int, int]] = []

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        category = det["category"]
        color = CLASS_COLORS_BGR.get(category, (248, 189, 56))

        cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        label = f"{det['object_class']} {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)

        rx1, ry1, rx2, ry2 = _find_non_overlapping_rect(
            x1, y1, y2, tw, th, w, h, placed_rects
        )
        placed_rects.append((rx1, ry1, rx2, ry2))

        cv2.rectangle(annotated_bgr, (rx1, ry1), (rx2, ry2), color, -1)
        text_color = (9, 13, 22)
        cv2.putText(
            annotated_bgr,
            label,
            (rx1 + 5, ry2 - 4),
            font,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)


def run_edge_detection(
    model: YOLO,
    image: Image.Image,
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.45,
) -> dict[str, Any]:
    """Run YOLO26n inference (conf >= 0.45) and relabel boat -> Submerged Vehicle."""
    img_rgb = np.array(image.convert("RGB"))
    img_h, img_w = img_rgb.shape[:2]
    effective_conf = max(float(conf_threshold), 0.45)

    t0 = time.perf_counter()
    results = model.predict(
        source=img_rgb,
        conf=effective_conf,
        iou=iou_threshold,
        classes=list(TARGET_CLASSES.keys()),
        verbose=False,
    )
    inference_ms = (time.perf_counter() - t0) * 1000.0

    detections: list[dict[str, Any]] = []
    counts = {"person": 0, "vehicle": 0, "total": 0}

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        raw_items = []
        for idx in range(len(boxes)):
            conf = float(boxes.conf[idx].item())
            if conf < 0.45:
                continue
            cls_id = int(boxes.cls[idx].item())
            if cls_id not in TARGET_CLASSES:
                continue

            raw_class = TARGET_CLASSES[cls_id]
            # Replace "boat" with "Submerged Vehicle" before drawing & exporting
            obj_class = "Submerged Vehicle" if raw_class == "boat" else raw_class
            category = CATEGORY_MAP.get(obj_class, "vehicle")

            x1, y1, x2, y2 = [int(round(v)) for v in boxes.xyxy[idx].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)
            raw_items.append((conf, cls_id, obj_class, category, [x1, y1, x2, y2]))

        raw_items.sort(key=lambda item: item[0], reverse=True)

        for i, (conf, cls_id, obj_class, category, bbox) in enumerate(raw_items, start=1):
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            detections.append(
                {
                    "detection_id": f"DET-{i:03d}",
                    "class_id": cls_id,
                    "object_class": obj_class,
                    "category": category,
                    "confidence": round(conf, 4),
                    "bbox": bbox,
                    "center_px": (cx, cy),
                    "ground_px": (cx, float(y2)),
                }
            )
            counts[category] += 1
            counts["total"] += 1

    annotated_rgb = _draw_sleek_boxes(img_rgb, detections)
    return {
        "annotated_image": Image.fromarray(annotated_rgb),
        "detections": detections,
        "counts": counts,
        "inference_ms": round(inference_ms, 1),
        "image_size": (img_w, img_h),
    }
