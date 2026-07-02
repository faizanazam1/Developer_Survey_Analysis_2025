"""Unit tests for src/utils.py helper functions.
"""

from pathlib import Path
import pandas as pd
import pytest
from src.utils import (
    ensure_dir,
    load_csv,
    save_csv,
    report_missing_values,
    validate_columns,
    validate_types,
    resolve_schema,
    track_progress
)


def test_ensure_dir(tmp_path):
    """Test safe directory creation helper."""
    target_dir = tmp_path / "nested" / "folder"
    assert not target_dir.exists()
    ensure_dir(target_dir)
    assert target_dir.exists()
    assert target_dir.is_dir()


def test_load_save_csv(tmp_path):
    """Test loading and saving of CSV files with metrics profiling wrappers."""
    df = pd.DataFrame({"col1": [1, 2], "col2": ["a", "b"]})
    csv_path = tmp_path / "test.csv"
    
    # Save test
    save_status = save_csv(df, csv_path)
    assert save_status is True
    assert csv_path.exists()
    
    # Load test
    df_loaded = load_csv(csv_path)
    assert not df_loaded.empty
    assert len(df_loaded) == 2
    assert list(df_loaded.columns) == ["col1", "col2"]


def test_report_missing_values():
    """Test missing values profiling helper."""
    df = pd.DataFrame({
        "col1": [1, None, 3],
        "col2": ["a", "b", "c"],
        "col3": [None, None, None]
    })
    df_missing = report_missing_values(df)
    assert len(df_missing) == 2  # col1, col3 have nulls
    assert "col3" in df_missing["Column"].values
    assert "col1" in df_missing["Column"].values


def test_validate_columns():
    """Test column checking validation helper."""
    df = pd.DataFrame({"col1": [1], "col2": [2]})
    assert validate_columns(df, ["col1", "col2"]) is True
    assert validate_columns(df, ["col1", "col3"]) is False


def test_validate_types():
    """Test datatype checking validation helper."""
    df = pd.DataFrame({"col1": [1, 2], "col2": ["a", "b"]})
    # Type map checks
    assert validate_types(df, {"col1": "int"}) is True
    assert validate_types(df, {"col2": "object"}) is True
    assert validate_types(df, {"col1": "object"}) is False


def test_track_progress():
    """Test progress bar helper function."""
    iterable = list(range(5))
    res = list(track_progress(iterable, length=10))
    assert res == iterable
