"""
Display Utilities — draws bounding boxes, info panels, emotion bars,
and status overlays on video frames.
"""

import cv2
import numpy as np
from src.config import (
    KNOWN_FACE_COLOR,
    UNKNOWN_FACE_COLOR,
    INFO_PANEL_COLOR,
    INFO_PANEL_ALPHA,
    FONT_SCALE_NAME,
    FONT_SCALE_DETAILS,
    FONT_SCALE_EMOTION,
    TEXT_COLOR,
    EMOTION_TEXT_COLOR,
    EMOTION_COLORS,
)

# Font constants
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX
LINE_TYPE = cv2.LINE_AA


def draw_face_overlay(
    frame: np.ndarray,
    face_data: dict,
    emotion_data: dict,
    person_details: dict | None,
    scale: float = 1.0,
) -> None:
    """
    Draw a complete overlay for one detected face.

    Parameters
    ----------
    frame : np.ndarray
        BGR frame to draw on (modified in-place).
    face_data : dict
        From FaceEncoder.identify_faces() — has 'name', 'location', 'distance'.
    emotion_data : dict
        From EmotionDetector — has 'dominant_emotion', 'confidence', 'all_emotions'.
    person_details : dict | None
        From PersonLookup — arbitrary key-value pairs.
    scale : float
        Inverse of the resize scale used during detection (to map coords back).
    """
    top, right, bottom, left = face_data["location"]

    # Scale coordinates back to original frame size
    if scale != 1.0:
        inv = 1.0 / scale
        top = int(top * inv)
        right = int(right * inv)
        bottom = int(bottom * inv)
        left = int(left * inv)

    name = face_data.get("name", "Unknown")
    is_known = name != "Unknown"
    box_color = KNOWN_FACE_COLOR if is_known else UNKNOWN_FACE_COLOR

    # ── Bounding Box ──────────────────────────────────────────────────
    thickness = 2
    cv2.rectangle(frame, (left, top), (right, bottom), box_color, thickness)

    # Corner accents (stylish corners)
    corner_len = max(15, (right - left) // 5)
    corner_t = 3
    # Top-left
    cv2.line(frame, (left, top), (left + corner_len, top), box_color, corner_t, LINE_TYPE)
    cv2.line(frame, (left, top), (left, top + corner_len), box_color, corner_t, LINE_TYPE)
    # Top-right
    cv2.line(frame, (right, top), (right - corner_len, top), box_color, corner_t, LINE_TYPE)
    cv2.line(frame, (right, top), (right, top + corner_len), box_color, corner_t, LINE_TYPE)
    # Bottom-left
    cv2.line(frame, (left, bottom), (left + corner_len, bottom), box_color, corner_t, LINE_TYPE)
    cv2.line(frame, (left, bottom), (left, bottom - corner_len), box_color, corner_t, LINE_TYPE)
    # Bottom-right
    cv2.line(frame, (right, bottom), (right - corner_len, bottom), box_color, corner_t, LINE_TYPE)
    cv2.line(frame, (right, bottom), (right, bottom - corner_len), box_color, corner_t, LINE_TYPE)

    # ── Name Label ────────────────────────────────────────────────────
    label = name
    (lw, lh), baseline = cv2.getTextSize(label, FONT_BOLD, FONT_SCALE_NAME, 1)
    label_top = top - lh - 12
    if label_top < 0:
        label_top = bottom + 5

    # Label background
    cv2.rectangle(
        frame,
        (left, label_top - 4),
        (left + lw + 10, label_top + lh + 8),
        box_color,
        cv2.FILLED,
    )
    cv2.putText(
        frame, label,
        (left + 5, label_top + lh + 2),
        FONT_BOLD, FONT_SCALE_NAME, (0, 0, 0), 1, LINE_TYPE,
    )

    # ── Info Panel (right side of face) ───────────────────────────────
    panel_x = right + 10
    panel_y = top
    panel_w = 280
    line_h = 22
    padding = 10

    # Calculate panel height
    lines = []
    if emotion_data:
        dominant = emotion_data.get("dominant_emotion", "N/A")
        confidence = emotion_data.get("confidence", 0)
        lines.append(("EXPRESSION", f"{dominant.upper()} ({confidence:.0%})", EMOTION_TEXT_COLOR))
        lines.append(("", "", None))  # spacer

    if person_details:
        for key, value in person_details.items():
            if key.lower() == "name":
                continue  # Already shown in the label
            display_key = key.replace("_", " ").title()
            lines.append((display_key, str(value), TEXT_COLOR))
    elif is_known:
        lines.append(("Status", "No details in database", (150, 150, 150)))

    if not is_known:
        lines.append(("Status", "Unknown Person", (100, 100, 255)))
        dist = face_data.get("distance", 0)
        lines.append(("Match Dist", f"{dist:.3f}", (150, 150, 150)))

    panel_h = padding * 2 + len(lines) * line_h + 10

    # Emotion bar space
    if emotion_data and emotion_data.get("all_emotions"):
        panel_h += len(emotion_data["all_emotions"]) * 18 + 20

    # Ensure panel fits on screen
    h, w = frame.shape[:2]
    if panel_x + panel_w > w:
        panel_x = left - panel_w - 10
        if panel_x < 0:
            panel_x = 5

    if panel_y + panel_h > h:
        panel_y = max(0, h - panel_h - 5)

    # Draw semi-transparent panel background
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        INFO_PANEL_COLOR,
        cv2.FILLED,
    )
    # Panel border
    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        box_color,
        1,
    )
    cv2.addWeighted(overlay, INFO_PANEL_ALPHA, frame, 1 - INFO_PANEL_ALPHA, 0, frame)

    # ── Draw Text Lines ───────────────────────────────────────────────
    text_x = panel_x + padding
    text_y = panel_y + padding + 15

    for key, value, color in lines:
        if not key and not value:
            text_y += 5  # spacer
            continue
        if color is None:
            color = TEXT_COLOR
        text = f"{key}: {value}" if key else value
        cv2.putText(
            frame, text,
            (text_x, text_y),
            FONT, FONT_SCALE_DETAILS, color, 1, LINE_TYPE,
        )
        text_y += line_h

    # ── Emotion Bars ──────────────────────────────────────────────────
    if emotion_data and emotion_data.get("all_emotions"):
        text_y += 5
        bar_max_w = panel_w - padding * 2 - 80
        for emotion, score in sorted(
            emotion_data["all_emotions"].items(),
            key=lambda x: x[1],
            reverse=True,
        ):
            color = EMOTION_COLORS.get(emotion, (180, 180, 180))
            label = f"{emotion[:7]:>7}"
            cv2.putText(
                frame, label,
                (text_x, text_y),
                FONT, 0.4, color, 1, LINE_TYPE,
            )
            # Bar background
            bar_x = text_x + 65
            bar_y_top = text_y - 10
            cv2.rectangle(
                frame,
                (bar_x, bar_y_top),
                (bar_x + bar_max_w, bar_y_top + 12),
                (60, 60, 60),
                cv2.FILLED,
            )
            # Bar fill
            fill_w = int(bar_max_w * score)
            if fill_w > 0:
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y_top),
                    (bar_x + fill_w, bar_y_top + 12),
                    color,
                    cv2.FILLED,
                )
            text_y += 18


def draw_status_bar(
    frame: np.ndarray,
    fps: float,
    num_faces: int,
    num_known: int,
) -> None:
    """
    Draw a status bar at the bottom of the frame.
    """
    h, w = frame.shape[:2]
    bar_h = 35

    # Semi-transparent bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    # Status text
    status_parts = [
        f"FPS: {fps:.1f}",
        f"Faces: {num_faces}",
        f"Database: {num_known} person(s)",
        "Press 'Q' to quit",
    ]
    status_text = "  |  ".join(status_parts)

    cv2.putText(
        frame, status_text,
        (15, h - 10),
        FONT, 0.5, (200, 200, 200), 1, LINE_TYPE,
    )


def draw_title_bar(frame: np.ndarray, title: str = "Face Detection + Expression Recognition") -> None:
    """Draw a title bar at the top of the frame."""
    h, w = frame.shape[:2]
    bar_h = 40

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    cv2.putText(
        frame, title,
        (15, 28),
        FONT_BOLD, 0.7, (0, 220, 180), 1, LINE_TYPE,
    )
