"""Pure transformation module for the Stack Overflow 2025 Survey Analysis.

Contains reusable, testable pandas data transformation functions.
This module is functional and does not perform any file I/O itself.
"""

from typing import List, Optional, Any
import numpy as np
import pandas as pd
from src.config import TARGET_RATING_MAX, TOP_COLUMNS_THRESHOLDS


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows from a DataFrame.

    Args:
        df: Input DataFrame.

    Returns:
        pd.DataFrame: DataFrame with duplicates removed.
    """
    initial_rows = len(df)
    df_cleaned = df.drop_duplicates()
    diff = initial_rows - len(df_cleaned)
    if diff > 0:
        # We can't log here unless we import log, but we can return it or let caller handle it.
        pass
    return df_cleaned


def strip_whitespace_str(df: pd.DataFrame) -> pd.DataFrame:
    """Strips leading and trailing whitespace from all string columns in a DataFrame.

    Args:
        df: Input DataFrame.

    Returns:
        pd.DataFrame: DataFrame with stripped string values.
    """
    df_copy = df.copy()
    for col in df_copy.columns:
        if pd.api.types.is_object_dtype(df_copy[col]):
            df_copy[col] = df_copy[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
    return df_copy


def normalize_capitalization(series: pd.Series) -> pd.Series:
    """Normalizes simple categorical string values to Title Case.

    Avoids corrupting technology names and semi-colon multi-select fields by only
    normalizing columns containing small categories (e.g. Yes/No, Employed).

    Args:
        series: Input pandas Series.

    Returns:
        pd.Series: Series with normalized values.
    """
    # Safe check: only normalize if it's a string column and not multi-select (no semicolon)
    is_str = pd.api.types.is_object_dtype(series)
    if not is_str:
        return series

    # Quick test to check if it contains semicolons
    contains_semi = series.astype(str).str.contains(';').any()
    if contains_semi:
        return series  # Do not modify case of multi-select values (e.g. JavaScript)

    # Check cardinality (only normalize simple categories)
    if series.nunique() > 20:
        return series  # Skip high cardinality like text responses or tech list columns

    def _safe_title(val: Any) -> Any:
        if isinstance(val, str):
            # Check if it's a common lower/upper abbreviation
            lower_val = val.lower()
            if lower_val in ["yes", "no", "employed", "unemployed", "student", "retired"]:
                return val.title()
            return val
        return val

    return series.apply(_safe_title)


def standardize_missing_values(df: pd.DataFrame, replace_with: Optional[str] = None) -> pd.DataFrame:
    """Standardizes common string representations of missing values (e.g. "nan", "null") to np.nan.

    Optionally fills NaN values with a custom placeholder string (e.g. "Missing").

    Args:
        df: Input DataFrame.
        replace_with: Optional placeholder string to replace NaNs with (for object columns).

    Returns:
        pd.DataFrame: DataFrame with standardized missing values.
    """
    df_copy = df.copy()
    
    # 1. Replace empty strings or common string representations of nulls with np.nan
    null_strings = {"", "nan", "NaN", "NAN", "null", "Null", "NULL", "none", "None", "NONE"}
    
    for col in df_copy.columns:
        if pd.api.types.is_object_dtype(df_copy[col]):
            # Replace blank/null strings
            df_copy[col] = df_copy[col].apply(
                lambda x: np.nan if str(x).strip() in null_strings or pd.isnull(x) else x
            )
            # 2. Optionally fill object columns NaN values with a custom placeholder
            if replace_with is not None:
                df_copy[col] = df_copy[col].fillna(replace_with)
                
    return df_copy


def detect_multiselect_columns(df: pd.DataFrame, sample_size: int = 100) -> List[str]:
    """Detect columns containing semicolon-separated lists.

    Args:
        df: Input DataFrame.
        sample_size: Number of rows to inspect for semicolon detection.

    Returns:
        List[str]: List of column names that are multi-select.
    """
    multiselect_cols = []
    # Inspect a head sample for speed
    df_sample = df.head(sample_size)
    for col in df_sample.columns:
        if pd.api.types.is_object_dtype(df_sample[col]):
            # Check if any cell has a semicolon
            has_semi = df_sample[col].astype(str).str.contains(';').any()
            if has_semi:
                multiselect_cols.append(col)
    return multiselect_cols


def one_hot_encode_multiselect(df: pd.DataFrame, col: str, fill_nan_val: str = "Missing") -> pd.DataFrame:
    """Splits semicolon-separated strings and expands them to boolean columns.

    Preserves the original column and appends the new boolean columns in the format
    ColName_Value. Handles missing values by setting all expanded columns to False.
    Uses pandas get_dummies for high performance on large datasets.

    Args:
        df: Input DataFrame.
        col: The column to expand.
        fill_nan_val: Not used anymore, kept for backwards compatibility.

    Returns:
        pd.DataFrame: Combined DataFrame with boolean features.
    """
    if col not in df.columns:
        return df

    # Replace null values with empty string for get_dummies
    series = df[col].astype(str)
    null_strings = {"nan", "NaN", "NAN", "null", "Null", "NULL", "none", "None", "NONE", "Missing"}
    series = series.apply(lambda x: "" if pd.isnull(x) or str(x).strip() in null_strings else str(x))

    # Generate dummies efficiently
    dummies = series.str.get_dummies(sep=";")

    # Drop empty string column if generated
    if "" in dummies.columns:
        dummies = dummies.drop(columns=[""])

    # Strip column names of whitespace
    dummies.columns = [c.strip() for c in dummies.columns]

    # Handle duplicates if any (by taking max across same-named columns)
    if not dummies.columns.is_unique:
        dummies = dummies.T.groupby(level=0).max().T

    # Convert to boolean
    dummies = dummies.astype(bool)

    # Rename columns to ColumnName_Value
    dummies.columns = [f"{col}_{c}" for c in dummies.columns]

    # Combine with original dataframe (preserving the original column as-is)
    df_result = pd.concat([df, dummies], axis=1)
    return df_result


def select_top_columns(df: pd.DataFrame, prefix: str, max_cols: Optional[int] = None) -> pd.DataFrame:
    """Filters sparse boolean columns matching a prefix, keeping only the top N.

    Args:
        df: Input DataFrame.
        prefix: Prefix of the columns (e.g. "LanguageHaveWorkedWith - ").
        max_cols: Maximum columns to keep. If None, uses thresholds from config.

    Returns:
        pd.DataFrame: DataFrame with low-frequency boolean columns dropped.
    """
    # Find all columns matching prefix
    matching_cols = [c for c in df.columns if c.startswith(prefix)]
    if not matching_cols:
        return df

    num_cols = len(matching_cols)
    
    # Resolve threshold if not provided
    if max_cols is None:
        cfg = TOP_COLUMNS_THRESHOLDS
        if num_cols >= cfg["min_cols_for_filtering_40"]:
            max_cols = cfg["keep_top_for_40"]
        elif num_cols >= cfg["min_cols_for_filtering_20"]:
            max_cols = cfg["keep_top_for_20"]
        else:
            return df  # Under minimum threshold, keep all

    # Count True values for matching columns
    col_counts = df[matching_cols].sum().sort_values(ascending=False)
    top_cols = col_counts.head(max_cols).index.tolist()
    cols_to_drop = list(set(matching_cols) - set(top_cols))

    df_filtered = df.drop(columns=cols_to_drop)
    return df_filtered


def scale_numerical_column(series: pd.Series, target_max: float = TARGET_RATING_MAX) -> pd.Series:
    """Scales a rating scale (e.g., 0-10 or 0-5) to a target scale (e.g. 100).

    Detects the original scale dynamically, replaces 0 with np.nan, and scales.

    Args:
        series: Numerical series to scale.
        target_max: Target maximum value (usually 100.0).

    Returns:
        pd.Series: Scaled series.
    """
    # Replace 0 with NaN
    series_cleaned = series.replace(0, np.nan)
    
    max_val = series_cleaned.max()
    if pd.isnull(max_val) or max_val <= 0:
        return series_cleaned

    # Determine original scale (e.g., if max is 10, scale factor is 10. If max is 5, scale is 20)
    if max_val <= 5.1:
        factor = target_max / 5.0
    elif max_val <= 10.1:
        factor = target_max / 10.0
    else:
        factor = 1.0  # Already scaled or different scale type, do not multiply
        
    return series_cleaned * factor
