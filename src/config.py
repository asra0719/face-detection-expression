"""
Configuration settings for the Face Detection + Expression Recognition system.
"""

import os

# ─── Base Paths ───────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
KNOWN_FACES_DIR = os.path.join(DATA_DIR, "known_faces")
PERSON_DETAILS_FILE = os.path.join(DATA_DIR, "person_details.xlsx")

# ─── Face Recognition ────────────────────────────────────────────────────────
FACE_RECOGNITION_TOLERANCE = 0.5        # Lower = stricter matching
FACE_RECOGNITION_MODEL = "hog"          # "hog" (CPU fast) or "cnn" (GPU accurate)
FACE_ENCODING_NUM_JITTERS = 1           # More jitters = more accurate but slower

# ─── Emotion Detection ───────────────────────────────────────────────────────
EMOTION_LABELS = [
    "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"
]
EMOTION_CONFIDENCE_THRESHOLD = 0.3      # Minimum confidence to display emotion

# ─── Camera Settings ─────────────────────────────────────────────────────────
CAMERA_INDEX = 0                        # Default webcam
FRAME_RESIZE_SCALE = 0.5               # Resize factor for processing speed
DISPLAY_WIDTH = 1280                    # Display window width
DISPLAY_HEIGHT = 720                    # Display window height

# ─── Display / UI Settings ───────────────────────────────────────────────────
# Bounding box colors (BGR format)
KNOWN_FACE_COLOR = (0, 200, 100)        # Green for known faces
UNKNOWN_FACE_COLOR = (0, 100, 255)      # Orange for unknown faces
INFO_PANEL_COLOR = (40, 40, 40)         # Dark gray panel background
INFO_PANEL_ALPHA = 0.85                 # Panel transparency

# Text settings
FONT_SCALE_NAME = 0.7
FONT_SCALE_DETAILS = 0.5
FONT_SCALE_EMOTION = 0.6
TEXT_COLOR = (255, 255, 255)            # White
EMOTION_TEXT_COLOR = (0, 255, 255)      # Cyan for emotion

# Emotion bar colors (BGR)
EMOTION_COLORS = {
    "angry":    (0, 0, 220),
    "disgust":  (0, 140, 160),
    "fear":     (180, 105, 0),
    "happy":    (0, 220, 120),
    "sad":      (200, 120, 0),
    "surprise": (0, 200, 255),
    "neutral":  (180, 180, 180),
}

# ─── Performance ──────────────────────────────────────────────────────────────
PROCESS_EVERY_N_FRAMES = 3             # Skip frames for performance
MAX_FACES = 10                          # Max faces to process per frame

# ─── Supported Image Extensions ──────────────────────────────────────────────
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
