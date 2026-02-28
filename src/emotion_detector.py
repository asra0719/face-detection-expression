"""
Emotion Detector — uses DeepFace library with a pre-trained CNN model
to classify 7 emotions in face regions: angry, disgust, fear, happy,
sad, surprise, neutral.
"""

import logging
import os
import cv2
import numpy as np
from src.config import EMOTION_CONFIDENCE_THRESHOLD

logger = logging.getLogger(__name__)

# Suppress TensorFlow verbose output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


class EmotionDetector:
    """Detects emotions/expressions on faces using DeepFace's pre-trained CNN."""

    EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    def __init__(self):
        logger.info("Initializing emotion detector (DeepFace)...")
        self._deepface = None
        self._initialized = False
        self._initialize()

    def _initialize(self):
        """Lazy-load DeepFace to avoid slow startup."""
        try:
            from deepface import DeepFace
            self._deepface = DeepFace
            self._initialized = True
            logger.info("Emotion detector ready (DeepFace).")
        except ImportError:
            logger.error(
                "DeepFace not installed. Run: pip install deepface"
            )
            self._initialized = False

    def detect_emotion(
        self,
        frame_bgr: np.ndarray,
        face_location: tuple | None = None,
    ) -> dict:
        """
        Detect emotions in a face region of the frame.

        Parameters
        ----------
        frame_bgr : np.ndarray
            BGR image (OpenCV format).
        face_location : tuple, optional
            (top, right, bottom, left) from face_recognition.
            If provided, crops frame to that region for faster processing.

        Returns
        -------
        dict
            {
                'dominant_emotion': str,
                'confidence': float,
                'all_emotions': {emotion: score, ...}
            }
            Returns empty dict if no emotions detected.
        """
        if not self._initialized:
            return {}

        try:
            if face_location is not None:
                top, right, bottom, left = face_location
                # Add padding for better emotion detection
                h, w = frame_bgr.shape[:2]
                pad = int((bottom - top) * 0.2)
                top_p = max(0, top - pad)
                bottom_p = min(h, bottom + pad)
                left_p = max(0, left - pad)
                right_p = min(w, right + pad)
                face_crop = frame_bgr[top_p:bottom_p, left_p:right_p]
            else:
                face_crop = frame_bgr

            if face_crop.size == 0 or face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
                return {}

            # DeepFace analyze — enforce_detection=False to avoid errors on pre-cropped faces
            results = self._deepface.analyze(
                face_crop,
                actions=["emotion"],
                enforce_detection=False,
                silent=True,
                detector_backend="skip",  # Skip detection since we already have the face
            )

            if not results:
                return {}

            # DeepFace returns a list of results (one per face)
            result = results[0] if isinstance(results, list) else results

            emotion_scores = result.get("emotion", {})
            if not emotion_scores:
                return {}

            # Normalize scores to 0–1 range (DeepFace returns percentages)
            normalized = {
                k.lower(): round(v / 100.0, 3)
                for k, v in emotion_scores.items()
            }

            dominant = result.get("dominant_emotion", "neutral").lower()
            confidence = normalized.get(dominant, 0.0)

            if confidence < EMOTION_CONFIDENCE_THRESHOLD:
                return {
                    "dominant_emotion": "neutral",
                    "confidence": normalized.get("neutral", 0.0),
                    "all_emotions": normalized,
                }

            return {
                "dominant_emotion": dominant,
                "confidence": round(confidence, 3),
                "all_emotions": normalized,
            }

        except Exception as e:
            logger.debug("Emotion detection error: %s", e)
            return {}

    def detect_emotions_batch(
        self,
        frame_bgr: np.ndarray,
        face_locations: list[tuple],
    ) -> list[dict]:
        """
        Detect emotions for multiple face regions.

        Parameters
        ----------
        frame_bgr : np.ndarray
            Full BGR frame.
        face_locations : list[tuple]
            List of (top, right, bottom, left) tuples.

        Returns
        -------
        list[dict]
            One emotion dict per face location.
        """
        results = []
        for loc in face_locations:
            emotion = self.detect_emotion(frame_bgr, face_location=loc)
            results.append(emotion)
        return results
