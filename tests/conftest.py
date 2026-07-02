"""Common test fixtures and sample datasets for pytest coverage.

Defines temporary directories, baseline survey mock frames, and configuration parameters.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd

# Centralize paths
TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_raw_data() -> pd.DataFrame:
    """Generates a small dummy public survey DataFrame containing 10 rows."""
    data = {
        "ResponseId": list(range(1, 11)),
        "MainBranch": ["I am a developer by profession"] * 10,
        "Age": [
            "25-34 years old", "35-44 years old", "18-24 years old", 
            "Under 18 years old", "25-34 years old", "35-44 years old", 
            "25-34 years old", "25-34 years old", "45-54 years old", "25-34 years old"
        ],
        "EdLevel": [
            "Bachelor's degree (B.A., B.S., B.Eng., etc.)", 
            "Master's degree (M.A., M.S., M.Eng., MBA, etc.)", 
            "Some college/university study without earning a degree", 
            "Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.)", 
            "Bachelor's degree (B.A., B.S., B.Eng., etc.)", 
            "Bachelor's degree (B.A., B.S., B.Eng., etc.)", 
            "Other doctoral degree (Ph.D., Ed.D., etc.)", 
            "Bachelor's degree (B.A., B.S., B.Eng., etc.)", 
            "Master's degree (M.A., M.S., M.Eng., MBA, etc.)", 
            "Bachelor's degree (B.A., B.S., B.Eng., etc.)"
        ],
        "Employment": [
            "Employed, full-time", "Employed, full-time", "Student", 
            "Not employed", "Employed, full-time", "Independent contractor", 
            "Employed, full-time", "Employed, full-time", "Employed, full-time", 
            "Employed, full-time"
        ],
        "Country": [
            "United States of America", "Germany", "United Kingdom", 
            "Canada", "India", "United States of America", 
            "Germany", "Canada", "United States of America", "India"
        ],
        "ConvertedCompYearly": [120000.0, 95000.0, None, None, 35000.0, 150000.0, 110000.0, 85000.0, 200000.0, 40000.0],
        "YearsCode": ["5", "10", "3", "1", "4", "12", "15", "8", "20", "6"],
        "WorkExp": [3.0, 8.0, None, None, 2.0, 10.0, 12.0, 6.0, 18.0, 4.0],
        "DevType": [
            "Developer, back-end", "Developer, full-stack", "Student", 
            "Missing", "Developer, front-end", "Developer, back-end", 
            "Developer, QA", "Developer, back-end", "Engineering manager", 
            "Developer, full-stack"
        ],
        "RemoteWork": ["Remote", "Hybrid", "In-person", "Missing", "Remote", "Remote", "Hybrid", "Remote", "Hybrid", "Remote"],
        "JobSat": [10.0, 8.0, None, None, 5.0, 10.0, 8.0, 7.0, 10.0, 9.0],
        "JobSatPoints_1": [9.0, 8.0, None, None, 5.0, 10.0, 8.0, 7.0, 10.0, 9.0],
        "JobSatPoints_4": [8.0, 7.0, None, None, 6.0, 9.0, 7.0, 6.0, 9.0, 8.0],
        "LanguageHaveWorkedWith": [
            "Python;SQL", "JavaScript;TypeScript", "HTML;CSS", "Python", 
            "Java;Kotlin", "Python;JavaScript;SQL", "C#;SQL", "Python;SQL", 
            "Go;Python;SQL", "JavaScript;HTML"
        ],
        "LearnCode": [
            "Books;Online Courses", "School", "Online Courses", "Other", 
            "Online Courses;Coding Bootcamp", "Books", "School", 
            "Books;Online Courses", "Online Courses", "School"
        ],
        "AISelect": ["Yes", "Yes", "No", "No", "Yes", "Yes", "Yes", "Yes", "Yes", "Yes"],
        "AIAcc": ["High", "Medium", "Low", "Low", "High", "High", "High", "High", "High", "High"],
        "AI_Adoption_Level": ["High (Daily)", "Medium (Weekly)", "Low (Rarely)", "Low (Rarely)", "High (Daily)", "High (Daily)", "High (Daily)", "High (Daily)", "High (Daily)", "High (Daily)"],
        "AIAgent_Uses": ["Write code;Debug", "Document", "None", "None", "Write code", "Write code;Debug", "Debug", "Write code;Debug", "Write code", "Debug"]
    }
    return pd.DataFrame(data)


@pytest.fixture
def tmp_workspace(tmp_path) -> dict:
    """Creates a temporary workspace directory structure."""
    dirs = {
        "root": tmp_path,
        "raw": tmp_path / "data" / "raw",
        "processed": tmp_path / "data" / "processed",
        "cleaned": tmp_path / "data" / "cleaned",
        "outputs": tmp_path / "outputs",
        "reports": tmp_path / "reports",
        "logs": tmp_path / "logs"
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs
