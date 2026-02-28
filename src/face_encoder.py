"""
Face Encoder — loads images from the known_faces folder,
computes 128-dimensional face encodings, and provides matching utilities.
"""

import os
import logging
import face_recognition
import numpy as np
from src.config import (
    KNOWN_FACES_DIR,
    FACE_RECOGNITION_TOLERANCE,
    FACE_RECOGNITION_MODEL,
    FACE_ENCODING_NUM_JITTERS,
    SUPPORTED_IMAGE_EXTENSIONS,
)

logger = logging.getLogger(__name__)


class FaceEncoder:
    """Encodes known faces and matches incoming face encodings."""

    def __init__(self):
        self.known_names: list[str] = []
        self.known_encodings: list[np.ndarray] = []
        self._load_known_faces()

    # ── Private ───────────────────────────────────────────────────────────

    def _filename_to_name(self, filename: str) -> str:
        """Convert 'john_doe.jpg' → 'John Doe'."""
        name_part = os.path.splitext(filename)[0]
        return name_part.replace("_", " ").title()

    def _load_known_faces(self) -> None:
        """Scan known_faces directory and build encoding database."""
        if not os.path.isdir(KNOWN_FACES_DIR):
            logger.warning("Known faces directory not found: %s", KNOWN_FACES_DIR)
            return

        image_files = [
            f for f in os.listdir(KNOWN_FACES_DIR)
            if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]

        if not image_files:
            logger.warning("No images found in %s", KNOWN_FACES_DIR)
            return

        logger.info("Loading %d known face image(s)...", len(image_files))

        for filename in sorted(image_files):
            filepath = os.path.join(KNOWN_FACES_DIR, filename)
            try:
                image = face_recognition.load_image_file(filepath)
                encodings = face_recognition.face_encodings(
                    image,
                    num_jitters=FACE_ENCODING_NUM_JITTERS,
                )
                if encodings:
                    name = self._filename_to_name(filename)
                    self.known_names.append(name)
                    self.known_encodings.append(encodings[0])
                    logger.info("  ✔ Encoded: %s (%s)", name, filename)
                else:
                    logger.warning("  ✘ No face found in: %s", filename)
            except Exception as e:
                logger.error("  ✘ Failed to load %s: %s", filename, e)

        logger.info(
            "Face database ready — %d person(s) enrolled.", len(self.known_names)
        )

    # ── Public API ────────────────────────────────────────────────────────

    def identify_faces(
        self,
        frame_rgb: np.ndarray,
        face_locations: list | None = None,
    ) -> list[dict]:
        """
        Detect and identify faces in a frame.

        Parameters
        ----------
        frame_rgb : np.ndarray
            RGB image (not BGR).
        face_locations : list, optional
            Pre-computed face locations. If None, they are detected automatically.

        Returns
        -------
        list[dict]
            Each dict has keys: 'name', 'location', 'encoding', 'distance'.
        """
        if face_locations is None:
            face_locations = face_recognition.face_locations(
                frame_rgb, model=FACE_RECOGNITION_MODEL
            )

        if not face_locations:
            return []

        face_encodings = face_recognition.face_encodings(frame_rgb, face_locations)

        results = []
        for location, encoding in zip(face_locations, face_encodings):
            name = "Unknown"
            best_distance = 1.0

            if self.known_encodings:
                distances = face_recognition.face_distance(
                    self.known_encodings, encoding
                )
                min_idx = int(np.argmin(distances))
                best_distance = distances[min_idx]

                if best_distance <= FACE_RECOGNITION_TOLERANCE:
                    name = self.known_names[min_idx]

            results.append({
                "name": name,
                "location": location,        # (top, right, bottom, left)
                "encoding": encoding,
                "distance": round(best_distance, 3),
            })

        return results

    @property
    def num_known_faces(self) -> int:
        """Number of enrolled people."""
        return len(self.known_names)
