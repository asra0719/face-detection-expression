"""
Person Lookup — loads person details from an Excel file
and provides fast lookup by name.
"""

import os
import logging
import pandas as pd
from src.config import PERSON_DETAILS_FILE

logger = logging.getLogger(__name__)


class PersonLookup:
    """Loads person details from Excel and provides name-based lookup."""

    def __init__(self, filepath: str | None = None):
        self.filepath = filepath or PERSON_DETAILS_FILE
        self._data: pd.DataFrame = pd.DataFrame()
        self._lookup_cache: dict[str, dict] = {}
        self._load_data()

    # ── Private ───────────────────────────────────────────────────────────

    def _load_data(self) -> None:
        """Load Excel file into a DataFrame."""
        if not os.path.isfile(self.filepath):
            logger.warning("Person details file not found: %s", self.filepath)
            return

        try:
            self._data = pd.read_excel(self.filepath, engine="openpyxl")
            # Normalize column names (strip whitespace, title-case)
            self._data.columns = [col.strip() for col in self._data.columns]

            # Build lookup cache (case-insensitive)
            for _, row in self._data.iterrows():
                name = str(row.get("Name", "")).strip()
                if name:
                    key = name.lower()
                    self._lookup_cache[key] = {
                        col: (str(val).strip() if pd.notna(val) else "N/A")
                        for col, val in row.items()
                    }

            logger.info(
                "Loaded %d person record(s) from %s",
                len(self._lookup_cache),
                os.path.basename(self.filepath),
            )
        except Exception as e:
            logger.error("Failed to load person details: %s", e)

    # ── Public API ────────────────────────────────────────────────────────

    def get_details(self, name: str) -> dict | None:
        """
        Look up person details by name (case-insensitive).

        Parameters
        ----------
        name : str
            Person's name (e.g., "John Doe").

        Returns
        -------
        dict | None
            Dictionary of person details, or None if not found.
        """
        if not name or name.lower() == "unknown":
            return None
        return self._lookup_cache.get(name.lower())

    def get_all_names(self) -> list[str]:
        """Return list of all known person names."""
        return [v.get("Name", k) for k, v in self._lookup_cache.items()]

    @property
    def num_persons(self) -> int:
        """Number of persons in database."""
        return len(self._lookup_cache)

    def get_columns(self) -> list[str]:
        """Return list of all column names from the Excel sheet."""
        if not self._data.empty:
            return list(self._data.columns)
        return []
