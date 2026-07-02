"""Unit tests for transformers.py data transformation functions.
"""

import pandas as pd
import numpy as np
from src.transformers import (
    remove_duplicates,
    strip_whitespace_str,
    normalize_capitalization,
    standardize_missing_values,
    detect_multiselect_columns,
    one_hot_encode_multiselect,
    select_top_columns,
    scale_numerical_column
)


def test_remove_duplicates():
    """Verify duplicate rows removal."""
    df = pd.DataFrame({"col": [1, 1, 2]})
    df_clean = remove_duplicates(df)
    assert len(df_clean) == 2


def test_strip_whitespace_str():
    """Verify leading/trailing spaces trimming."""
    df = pd.DataFrame({"col": ["  test  ", "hello  ", "  world"]})
    df_clean = strip_whitespace_str(df)
    assert list(df_clean["col"]) == ["test", "hello", "world"]


def test_normalize_capitalization():
    """Verify capitalization normalization logic."""
    series = pd.Series(["yes", "NO", "student", None])
    res = normalize_capitalization(series)
    assert list(res) == ["Yes", "No", "Student", None]


def test_standardize_missing_values():
    """Verify mapping of common null values to None/NaN and custom placeholder."""
    df = pd.DataFrame({"col": ["nan", "null", "none", "Missing", "valid"]})
    res = standardize_missing_values(df, replace_with=None)
    assert res["col"].isnull().sum() == 3
    
    res_placeholder = standardize_missing_values(df, replace_with="Placeholder")
    assert list(res_placeholder["col"])[:3] == ["Placeholder"] * 3


def test_detect_multiselect_columns():
    """Verify multiselect column detection (contains semicolon separated items)."""
    df = pd.DataFrame({
        "col1": ["a;b;c", "b;c", "a", None],
        "col2": ["single", "single", "single", "single"]
    })
    multiselect = detect_multiselect_columns(df)
    assert multiselect == ["col1"]


def test_one_hot_encode_multiselect():
    """Verify dynamic one-hot encoding of multiselect elements."""
    df = pd.DataFrame({
        "col": ["Python;SQL", "SQL", "Java", np.nan]
    })
    # Run expansion
    df_enc = one_hot_encode_multiselect(df, "col", fill_nan_val="Missing")
    assert "col_Python" in df_enc.columns
    assert "col_SQL" in df_enc.columns
    assert "col_Java" in df_enc.columns
    
    # Assert values
    assert df_enc.loc[0, "col_Python"] == True
    assert df_enc.loc[1, "col_Python"] == False
    assert df_enc.loc[2, "col_Java"] == True


def test_select_top_columns():
    """Verify top column selection filters output to top N."""
    # Create 4 columns starting with 'Prefix_'
    df = pd.DataFrame({
        "Prefix_A": [True, True, False],
        "Prefix_B": [True, True, True],
        "Prefix_C": [False, False, False],
        "Prefix_D": [True, False, False]
    })
    # B has 3, A has 2, D has 1, C has 0.
    # Take top 2 columns
    df_filtered = select_top_columns(df, prefix="Prefix_", max_cols=2)
    # Prefix_B and Prefix_A should remain, Prefix_D and Prefix_C should be removed
    assert "Prefix_B" in df_filtered.columns
    assert "Prefix_A" in df_filtered.columns
    assert "Prefix_D" not in df_filtered.columns
    assert "Prefix_C" not in df_filtered.columns


def test_scale_numerical_column():
    """Verify rating scaling to 100-point ranges."""
    series = pd.Series([1, 5, 10, np.nan])
    scaled = scale_numerical_column(series, target_max=100.0)
    assert scaled.max() == 100.0
    assert scaled.min() == 10.0
    assert pd.isnull(scaled.iloc[3])
