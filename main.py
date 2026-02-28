"""
Face Detection + Expression Recognition System
================================================
Real-time webcam-based face detection, identification, and emotion recognition.

Usage:
    python main.py

Controls:
    Q  — Quit the application
"""

import sys
import time
import logging
import cv2
import numpy as np

from src.config import (
    CAMERA_INDEX,
    FRAME_RESIZE_SCALE,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT,
    PROCESS_EVERY_N_FRAMES,
    MAX_FACES,
)
from src.face_encoder import FaceEncoder
from src.emotion_detector import EmotionDetector
from src.person_lookup import PersonLookup
from src.display_utils import draw_face_overlay, draw_status_bar, draw_title_bar

# ── Logging Setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-20s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def main() -> None:
    """Entry point — initialize components and run the camera loop."""

    print()
    print("=" * 60)
    print("  FACE DETECTION + EXPRESSION RECOGNITION SYSTEM")
    print("=" * 60)
    print()

    # ── 1. Initialize Components ──────────────────────────────────────
    logger.info("Starting system initialization...")

    try:
        face_encoder = FaceEncoder()
    except Exception as e:
        logger.error("Failed to initialize FaceEncoder: %s", e)
        sys.exit(1)

    try:
        emotion_detector = EmotionDetector()
    except Exception as e:
        logger.error("Failed to initialize EmotionDetector: %s", e)
        sys.exit(1)

    try:
        person_lookup = PersonLookup()
    except Exception as e:
        logger.error("Failed to initialize PersonLookup: %s", e)
        sys.exit(1)

    logger.info(
        "System ready — %d face(s) enrolled, %d person record(s) loaded.",
        face_encoder.num_known_faces,
        person_lookup.num_persons,
    )

    # ── 2. Open Camera ────────────────────────────────────────────────
    logger.info("Opening camera (index=%d)...", CAMERA_INDEX)
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        logger.error(
            "Cannot open camera at index %d. "
            "Check that your webcam is connected.", CAMERA_INDEX
        )
        sys.exit(1)

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)

    logger.info(
        "Camera opened: %.0f x %.0f",
        cap.get(cv2.CAP_PROP_FRAME_WIDTH),
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
    )

    # ── 3. Real-Time Processing Loop ─────────────────────────────────
    frame_count = 0
    fps = 0.0
    fps_timer = time.time()
    fps_frame_count = 0

    # Cache for processed results (to maintain display between processing frames)
    cached_faces = []
    cached_emotions = []
    cached_details = []

    window_name = "Face Detection + Expression Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    logger.info("Starting real-time processing. Press 'Q' to quit.")
    print()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to read frame. Retrying...")
                time.sleep(0.1)
                continue

            frame_count += 1
            display_frame = frame.copy()

            # ── Process faces every N frames for performance ──────────
            if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                # Resize for faster processing
                small_frame = cv2.resize(
                    frame,
                    (0, 0),
                    fx=FRAME_RESIZE_SCALE,
                    fy=FRAME_RESIZE_SCALE,
                )
                rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                # Detect and identify faces
                faces = face_encoder.identify_faces(rgb_small)

                # Limit faces
                faces = faces[:MAX_FACES]

                # Detect emotions for each face
                emotions = []
                for face in faces:
                    emotion = emotion_detector.detect_emotion(
                        small_frame,
                        face_location=face["location"],
                    )
                    emotions.append(emotion)

                # Look up person details
                details = []
                for face in faces:
                    detail = person_lookup.get_details(face["name"])
                    details.append(detail)

                # Update cache
                cached_faces = faces
                cached_emotions = emotions
                cached_details = details

            # ── Draw overlays using cached data ───────────────────────
            for face, emotion, detail in zip(
                cached_faces, cached_emotions, cached_details
            ):
                draw_face_overlay(
                    display_frame,
                    face_data=face,
                    emotion_data=emotion,
                    person_details=detail,
                    scale=FRAME_RESIZE_SCALE,
                )

            # ── FPS Counter ───────────────────────────────────────────
            fps_frame_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps = fps_frame_count / elapsed
                fps_frame_count = 0
                fps_timer = time.time()

            # ── Draw HUD ──────────────────────────────────────────────
            draw_title_bar(display_frame)
            draw_status_bar(
                display_frame,
                fps=fps,
                num_faces=len(cached_faces),
                num_known=face_encoder.num_known_faces,
            )

            # ── Display ──────────────────────────────────────────────
            cv2.imshow(window_name, display_frame)

            # ── Key Handling ──────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q") or key == 27:  # Q or ESC
                logger.info("Quit signal received.")
                break

    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")
    except Exception as e:
        logger.error("Unexpected error: %s", e, exc_info=True)
    finally:
        # ── 4. Cleanup ────────────────────────────────────────────────
        logger.info("Shutting down...")
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Camera released. Goodbye!")
        print()


if __name__ == "__main__":
    main()
