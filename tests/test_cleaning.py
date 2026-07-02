"""Unit tests for clean_data.py cleaning coordinator.
"""

from pathlib import Path
import pandas as pd
import pytest
from src.clean_data import clean_file, clean_all_datasets


def test_clean_file(tmp_path, sample_raw_data):
    """Test clean_file executes clean steps correctly on a mock file."""
    input_file = tmp_path / "summary.csv"
    output_file = tmp_path / "summary_cleaned.csv"
    
    # Save mock data
    sample_raw_data[["ResponseId", "Age", "Country", "JobSat"]].to_csv(input_file, index=False)
    
    # Run cleaning
    stats = clean_file(input_file, output_file, fill_nan_with="Missing")
    
    assert stats != {}
    assert output_file.exists()
    
    df_cleaned = pd.read_csv(output_file)
    assert len(df_cleaned) == 10
    # ResponseId should exist
    assert "ResponseId" in df_cleaned.columns
    # Casing should remain unchanged since it is not a yes/no/employed type category
    assert df_cleaned.loc[0, "Age"] == "25-34 years old"


def test_clean_all_datasets(tmp_workspace, sample_raw_data):
    """Test clean_all_datasets processes all files in split input folder."""
    # Write split mock files in raw processed directory
    processed_dir = tmp_workspace["processed"]
    cleaned_dir = tmp_workspace["cleaned"]
    
    files = ["summary.csv", "technology.csv", "career.csv", "learning.csv", "ai.csv"]
    for f in files:
        sample_raw_data.to_csv(processed_dir / f, index=False)
        
    # Execute orchestrator
    res = clean_all_datasets(input_dir=processed_dir, output_dir=cleaned_dir)
    assert res is True
    
    # Verify outputs exist
    for f in files:
        assert (cleaned_dir / f).exists()
