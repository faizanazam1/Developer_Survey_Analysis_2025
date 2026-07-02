"""Unit tests for analysis.py data aggregation functions and EDA runner.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import pytest
from src.analysis import (
    analyze_tech_popularity,
    analyze_country_stats,
    analyze_salary_stats,
    analyze_ai_adoption,
    analyze_demographics,
    analyze_education,
    analyze_learning_resources,
    analyze_remote_work_trends,
    run_eda,
    run_all_analyses
)


@pytest.fixture
def sample_processed_data(sample_raw_data) -> pd.DataFrame:
    """Creates a mock processed survey dataframe with engineered columns and one-hot variables."""
    df = sample_raw_data.copy()
    # Add numerical experience
    df["YearsCode_numeric"] = [float(x) for x in df["YearsCode"]]
    # Add one-hot encoded columns
    df["LanguageHaveWorkedWith_Python"] = [True, False, False, True, False, True, False, True, True, False]
    df["LanguageHaveWorkedWith_SQL"] = [True, False, False, False, False, True, True, True, True, False]
    df["LearnCode_Books"] = [True, False, False, False, False, True, False, True, False, False]
    df["LearnCode_Online Courses"] = [True, False, True, False, True, False, False, True, True, False]
    # Add engineered features
    df["ExperienceLevel"] = "Senior"
    df["EducationGroup"] = "Undergraduate Degree"
    df["TechDiversityScore"] = 4
    df["RemoteWorkType"] = "Remote"
    df["SalaryBand"] = "Medium ($50k-$100k)"
    return df


def test_analyze_tech_popularity(sample_processed_data):
    """Test tech popularity count and percentage aggregates."""
    df_pop = analyze_tech_popularity(sample_processed_data)
    assert not df_pop.empty
    # Columns checking
    assert list(df_pop.columns) == ["Category", "Technology", "Count", "Percentage"]
    # Check that Python is captured
    assert "Python" in df_pop["Technology"].values


def test_analyze_country_stats(sample_processed_data):
    """Test country count, satisfaction, and salary aggregates."""
    df_country = analyze_country_stats(sample_processed_data)
    assert not df_country.empty
    assert "Country" in df_country.columns
    assert "Count" in df_country.columns
    assert "MedianSalary" in df_country.columns


def test_analyze_salary_stats(sample_processed_data):
    """Test salary aggregates by DevType and ExperienceLevel."""
    df_sal = analyze_salary_stats(sample_processed_data)
    assert not df_sal.empty
    assert "MeanSalary" in df_sal.columns
    assert "MedianSalary" in df_sal.columns


def test_analyze_ai_adoption(sample_processed_data):
    """Test AI adoption cross-tabulations."""
    df_ai = analyze_ai_adoption(sample_processed_data)
    assert not df_ai.empty
    assert "DevType" in df_ai.columns


def test_analyze_demographics(sample_processed_data):
    """Test demographic aggregates."""
    df_demo = analyze_demographics(sample_processed_data)
    assert not df_demo.empty
    assert "Dimension" in df_demo.columns
    assert "Value" in df_demo.columns


def test_analyze_education(sample_processed_data):
    """Test education groups aggregates."""
    df_ed = analyze_education(sample_processed_data)
    assert not df_ed.empty
    assert "EducationGroup" in df_ed.columns
    assert "MedianSalary" in df_ed.columns


def test_analyze_learning_resources(sample_processed_data):
    """Test learning resource popularity aggregates."""
    df_learn = analyze_learning_resources(sample_processed_data)
    assert not df_learn.empty
    assert "Resource" in df_learn.columns
    assert "Count" in df_learn.columns


def test_analyze_remote_work_trends(sample_processed_data):
    """Test remote work style aggregates."""
    df_remote = analyze_remote_work_trends(sample_processed_data)
    assert not df_remote.empty
    assert "RemoteWorkType" in df_remote.columns
    assert "AvgJobSat" in df_remote.columns


def test_run_eda(tmp_workspace, sample_raw_data):
    """Test raw survey EDA run generates outputs successfully."""
    raw_csv = tmp_workspace["raw"] / "survey_results_public.csv"
    outputs_dir = tmp_workspace["outputs"]
    
    sample_raw_data.to_csv(raw_csv, index=False)
    
    res = run_eda(input_csv_path=raw_csv, outputs_dir=outputs_dir)
    assert res is True
    assert (outputs_dir / "dataset_summary.csv").exists()
    assert (outputs_dir / "column_statistics.csv").exists()
    assert (outputs_dir / "missing_values_heatmap.png").exists()


def test_run_all_analyses(tmp_workspace, sample_processed_data):
    """Test analysis coordinator outputs all aggregate tables."""
    proc_csv = tmp_workspace["processed"] / "df_processed.csv"
    outputs_dir = tmp_workspace["outputs"]
    
    sample_processed_data.to_csv(proc_csv, index=False)
    
    res = run_all_analyses(processed_csv=proc_csv, outputs_dir=outputs_dir)
    assert res is True
    assert (outputs_dir / "tech_popularity.csv").exists()
    assert (outputs_dir / "country_stats.csv").exists()
    assert (outputs_dir / "salary_stats.csv").exists()
    assert (outputs_dir / "ai_adoption.csv").exists()
