"""Module for cleaning divided Stack Overflow 2025 survey datasets.

This script reads files from data/processed/, applies transformations
(whitespace stripping, missing value standardization, normalization,
multiselect expansion, and rating scaling), generates statistics, and saves
cleaned datasets in data/cleaned/ to avoid overwriting.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
from src.config import PROCESSED_DATA_DIR, CLEANED_DATA_DIR, REPORTS_DIR
from src.utils import get_logger, log_and_handle_errors, log_execution_time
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

logger = get_logger(__name__)


@log_execution_time
@log_and_handle_errors(default_return={})
def clean_file(input_path: Path, output_path: Path, fill_nan_with: Optional[str] = "Missing", stage: str = "all") -> Dict[str, Any]:
    """Cleans a single divided survey CSV file and writes it to the output path.

    Args:
        input_path: Path to the input CSV file.
        output_path: Path to save the cleaned CSV file.
        fill_nan_with: Optional placeholder to fill NaNs with in object columns.
        stage: The cleaning stage to execute ("all", "clean", or "transform").

    Returns:
        Dict[str, Any]: Dictionary containing cleaning metrics and statistics.
    """
    logger.info(f"Cleaning file: {input_path.name} (stage: {stage})...")
    
    # 1. Load data
    if stage == "transform":
        # Load from output_path (cleaned file) if it exists, else fallback to input_path
        load_path = output_path if output_path.exists() else input_path
        df = pd.read_csv(load_path, low_memory=False)
    else:
        df = pd.read_csv(input_path, low_memory=False)
        
    initial_rows = len(df)
    initial_cols = len(df.columns)
    
    duplicates_removed = 0
    multiselect_cols = []
    scaled_cols = []
    
    if stage in ["all", "clean"]:
        # 2. Datatype Validation & Conversion
        if "ResponseId" in df.columns:
            df["ResponseId"] = df["ResponseId"].astype("int64")
            
        # Attempt to convert known numerical columns (WorkExp, JobSat, and any score columns)
        for col in df.columns:
            if col == "WorkExp" or col == "JobSat" or col.startswith("JobSatPoints_") or col.startswith("TechEndorse_") or col.startswith("TechOppose_"):
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 3. Remove duplicate rows
        df = remove_duplicates(df)
        rows_after_dedup = len(df)
        duplicates_removed = initial_rows - rows_after_dedup

        # 4. Strip whitespace
        df = strip_whitespace_str(df)

        # 5. Standardize missing values (empty strings/placeholders to NaN)
        df = standardize_missing_values(df, replace_with=None)

        # 6. Normalize capitalization for simple categories
        for col in df.columns:
            if col != "ResponseId":
                df[col] = normalize_capitalization(df[col])

        # 8. Scale rating columns dynamically (standardize JobSat / JobSatPoints to 100-point scale)
        for col in df.columns:
            if col == "JobSat" or col.startswith("JobSatPoints_"):
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = scale_numerical_column(df[col], target_max=100.0)
                    scaled_cols.append(col)
                    
        if scaled_cols:
            logger.info(f"Scaled {len(scaled_cols)} rating columns to 100-point scale: {scaled_cols}")

    if stage in ["all", "transform"]:
        # 7. Dynamic multi-select column detection and expansion
        multiselect_cols = detect_multiselect_columns(df)
        logger.info(f"Detected {len(multiselect_cols)} multi-select columns: {multiselect_cols}")

        # Process multi-select columns (split, one-hot encode, and filter top columns)
        for col in multiselect_cols:
            logger.debug(f"Expanding multi-select column: {col}")
            # One-hot encode with a fallback marker for NaNs
            df = one_hot_encode_multiselect(df, col, fill_nan_val="Missing")
            df = select_top_columns(df, prefix=f"{col}_")

    # 9. Optionally replace remaining NaNs in object columns with a placeholder
    if fill_nan_with is not None:
        df = standardize_missing_values(df, replace_with=fill_nan_with)

    # 10. Save cleaned dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    final_rows = len(df)
    final_cols = len(df.columns)
    
    logger.info(f"Cleaning complete: {input_path.name} -> Saved to {output_path}")
    logger.info(f"Dimensions: {initial_rows}x{initial_cols} -> {final_rows}x{final_cols}")
    
    return {
        "filename": input_path.name,
        "initial_rows": initial_rows,
        "final_rows": final_rows,
        "duplicates_removed": duplicates_removed,
        "initial_cols": initial_cols,
        "final_cols": final_cols,
        "multiselect_detected": multiselect_cols,
        "scaled_columns": scaled_cols
    }


@log_execution_time
@log_and_handle_errors(default_return=False)
def clean_all_datasets(input_dir: Path = PROCESSED_DATA_DIR, output_dir: Path = CLEANED_DATA_DIR, stage: str = "all") -> bool:
    """Orchestrates the cleaning process of all split survey datasets.

    Args:
        input_dir: Directory containing divided CSV datasets.
        output_dir: Directory to save cleaned CSV datasets.
        stage: The cleaning stage to execute ("all", "clean", or "transform").

    Returns:
        bool: True if cleaning succeeded, False otherwise.
    """
    logger.info(f"Starting cleaning orchestration for all datasets (stage: {stage})...")
    
    if not input_dir.exists():
        logger.error(f"Input processed directory does not exist: {input_dir}")
        return False

    target_files = ["summary.csv", "technology.csv", "career.csv", "learning.csv", "ai.csv"]
    all_stats: List[Dict[str, Any]] = []

    for filename in target_files:
        input_file = input_dir / filename
        output_file = output_dir / filename
        
        if not input_file.exists():
            logger.warning(f"File not found for cleaning: {input_file}. Skipping.")
            continue
            
        stats = clean_file(input_file, output_file, fill_nan_with="Missing", stage=stage)
        if stats:
            all_stats.append(stats)
            
    # Generate Cleaning Report
    if all_stats:
        generate_cleaning_report(all_stats)
        
    logger.info("Cleaning orchestration completed successfully.")
    return True


def generate_cleaning_report(stats_list: List[Dict[str, Any]]) -> None:
    """Generates a markdown cleaning execution report.

    Args:
        stats_list: List of stats dictionaries for each cleaned file.
    """
    report_path = REPORTS_DIR / "cleaning_report.md"
    logger.info(f"Writing cleaning report to {report_path}...")
    
    md_content = [
        "# Stack Overflow 2025 Survey - Data Cleaning Report",
        "",
        "This report summarizes the data cleaning transformations, missing value standardizations, ",
        "ratings scaling, and multi-select expansion metrics across all datasets.",
        "",
        "## Cleaned Files Dimensions Overview",
        "",
        "| Filename | Initial Shape | Cleaned Shape | Duplicates Removed | Multi-Select Columns | Scaled Rating Fields |",
        "|---|---|---|---|---|---|",
    ]
    
    for stat in stats_list:
        initial_shape = f"{stat['initial_rows']:,} x {stat['initial_cols']}"
        cleaned_shape = f"{stat['final_rows']:,} x {stat['final_cols']}"
        dups = stat["duplicates_removed"]
        multi_count = len(stat["multiselect_detected"])
        scaled_count = len(stat["scaled_columns"])
        
        md_content.append(
            f"| **{stat['filename']}** | {initial_shape} | {cleaned_shape} | {dups} | {multi_count} | {scaled_count} |"
        )
        
    md_content.extend([
        "",
        "## Transformation Details",
        ""
    ])
    
    for stat in stats_list:
        md_content.extend([
            f"### {stat['filename']}",
            f"- **Initial Rows**: {stat['initial_rows']:,}",
            f"- **Cleaned Rows**: {stat['final_rows']:,} (Duplicates removed: {stat['duplicates_removed']})",
            f"- **Initial Columns**: {stat['initial_cols']}",
            f"- **Cleaned Columns**: {stat['final_cols']}",
        ])
        
        if stat["multiselect_detected"]:
            md_content.append(f"- **Multi-select columns detected & expanded** (top options kept): `{stat['multiselect_detected']}`")
        if stat["scaled_columns"]:
            md_content.append(f"- **Rating columns scaled to 100-point scale**: `{stat['scaled_columns']}`")
        md_content.append("")
        
    try:
        report_path.write_text("\n".join(md_content), encoding="utf-8")
        logger.info("Cleaning report written successfully.")
    except Exception as e:
        logger.error(f"Failed to write cleaning report to file: {e}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Clean divided Stack Overflow 2025 survey data.")
    parser.add_argument(
        "--input-dir", 
        type=str, 
        default=str(PROCESSED_DATA_DIR), 
        help="Input folder with divided CSV files."
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default=str(CLEANED_DATA_DIR), 
        help="Output folder to save cleaned CSV files."
    )
    args = parser.parse_args()
    
    clean_all_datasets(Path(args.input_dir), Path(args.output_dir))
