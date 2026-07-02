"""Unit tests for feature_engineering.py mappings and composite indices.
"""

from pathlib import Path
import pandas as pd
import pytest
from src.feature_engineering import (
    derive_experience_level,
    derive_salary_band,
    derive_education_group,
    run_feature_engineering,
    AGE_GENERATION_MAP,
    EMPLOYMENT_CATEGORY_MAP,
    AI_ADOPTION_LEVEL_MAP,
    REMOTE_WORK_TYPE_MAP
)


def test_derive_experience_level():
    """Test experience level groupings mapping."""
    assert derive_experience_level(0) == "Entry-level (<2 yrs)"
    assert derive_experience_level(1.5) == "Entry-level (<2 yrs)"
    assert derive_experience_level(4) == "Mid-level (2-5 yrs)"
    assert derive_experience_level(8) == "Senior (5-15 yrs)"
    assert derive_experience_level(15) == "Lead / Executive (>15 yrs)"
    assert derive_experience_level(None) == "Unknown"


def test_derive_salary_band():
    """Test salary ranges grouping mapping."""
    assert derive_salary_band(0) == "Unknown / Not Disclosed"
    assert derive_salary_band(25000) == "Low (<$50k)"
    assert derive_salary_band(75000) == "Medium ($50k-$100k)"
    assert derive_salary_band(120000) == "High ($100k-$180k)"
    assert derive_salary_band(200000) == "Very High (>$180k)"
    assert derive_salary_band(None) == "Unknown / Not Disclosed"


def test_maps():
    """Test feature constants mapping dictionaries."""
    assert AGE_GENERATION_MAP["Under 18 years old"] == "Gen Z (Under 18)"
    assert AGE_GENERATION_MAP["25-34 years old"] == "Millennials (25-34)"
    assert EMPLOYMENT_CATEGORY_MAP["Student"] == "Student"
    assert AI_ADOPTION_LEVEL_MAP["Yes, I use AI tools daily"] == "High (Daily)"
    assert REMOTE_WORK_TYPE_MAP["Remote"] == "Fully Remote"


def test_derive_education_group():
    """Test academic degree class grouping mapping."""
    assert derive_education_group("Bachelor's degree") == "Undergraduate Degree"
    assert derive_education_group("Master's degree") == "Postgraduate Degree"
    assert derive_education_group("Doctoral degree") == "Postgraduate Degree"
    assert derive_education_group("Secondary school") == "High School or Lower"
    assert derive_education_group("Some college/university study") == "Some College / Associate"


def test_run_feature_engineering(tmp_workspace, sample_raw_data):
    """Test feature engineering master consolidation from mock cleaned files."""
    cleaned_dir = tmp_workspace["cleaned"]
    output_csv = tmp_workspace["processed"] / "df_processed.csv"
    
    # Correctly write columns to avoid MergeError (overlap issues)
    summary_cols = ["ResponseId", "MainBranch", "Age", "EdLevel", "Employment", "Country", "ConvertedCompYearly", "YearsCode"]
    tech_cols = ["ResponseId", "LanguageHaveWorkedWith"]
    career_cols = ["ResponseId", "WorkExp", "DevType", "RemoteWork", "JobSat", "JobSatPoints_1", "JobSatPoints_4"]
    learning_cols = ["ResponseId", "LearnCode"]
    ai_cols = ["ResponseId", "AISelect", "AIAcc", "AI_Adoption_Level", "AIAgent_Uses"]
    
    sample_raw_data[summary_cols].to_csv(cleaned_dir / "summary.csv", index=False)
    # Mock one-hot expanded cols for technology as it would look post-cleaning
    sample_raw_data[tech_cols].to_csv(cleaned_dir / "technology.csv", index=False)
    sample_raw_data[career_cols].to_csv(cleaned_dir / "career.csv", index=False)
    sample_raw_data[learning_cols].to_csv(cleaned_dir / "learning.csv", index=False)
    sample_raw_data[ai_cols].to_csv(cleaned_dir / "ai.csv", index=False)
    
    cleaned_files = {
        "summary": cleaned_dir / "summary.csv",
        "technology": cleaned_dir / "technology.csv",
        "career": cleaned_dir / "career.csv",
        "learning": cleaned_dir / "learning.csv",
        "ai": cleaned_dir / "ai.csv"
    }
    
    res = run_feature_engineering(cleaned_files=cleaned_files, output_csv=output_csv)
    assert res is True
    assert output_csv.exists()
    
    df_proc = pd.read_csv(output_csv)
    # Check that engineered fields are generated
    assert "ExperienceLevel" in df_proc.columns
    assert "SalaryBand" in df_proc.columns
    assert "Generation" in df_proc.columns
    assert "EmploymentCategory" in df_proc.columns
    assert "AI_Adoption_Level" in df_proc.columns
    assert "RemoteWorkType" in df_proc.columns
    assert "EducationGroup" in df_proc.columns
