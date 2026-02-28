"""
Generate the sample person_details.xlsx file for the project.
Run this script once to create the template Excel file.
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from src.config import DATA_DIR, PERSON_DETAILS_FILE


def create_sample_excel():
    """Create a sample person_details.xlsx with example data."""
    data = {
        "Name": ["John Doe", "Jane Smith", "Alex Johnson", "Maria Garcia", "David Lee"],
        "Age": [30, 28, 35, 26, 42],
        "Department": ["Engineering", "Design", "Management", "Marketing", "Engineering"],
        "Role": ["Senior Developer", "UI/UX Designer", "Project Manager", "Brand Specialist", "Tech Lead"],
        "Email": [
            "john.doe@company.com",
            "jane.smith@company.com",
            "alex.johnson@company.com",
            "maria.garcia@company.com",
            "david.lee@company.com",
        ],
        "Phone": [
            "+1-555-0101",
            "+1-555-0102",
            "+1-555-0103",
            "+1-555-0104",
            "+1-555-0105",
        ],
    }

    df = pd.DataFrame(data)

    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_excel(PERSON_DETAILS_FILE, index=False, engine="openpyxl")
    print(f"✔ Created sample Excel: {PERSON_DETAILS_FILE}")
    print(f"  → {len(df)} person record(s)")
    print()
    print("Columns:", list(df.columns))
    print()
    print(df.to_string(index=False))


if __name__ == "__main__":
    create_sample_excel()
