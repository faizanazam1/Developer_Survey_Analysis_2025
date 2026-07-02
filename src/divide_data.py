"""Module for splitting the Stack Overflow 2025 Developer Survey dataset.

This script reads the raw survey_results_public.csv, dynamically resolves the
schema, verifies columns, and splits the data into summary.csv, technology.csv,
career.csv, learning.csv, and ai.csv under the data/processed/ directory.
"""

from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
from src.config import RAW_PUBLIC_CSV, PROCESSED_DATA_DIR, REPORTS_DIR
from src.utils import get_logger, resolve_schema, log_and_handle_errors, log_execution_time

logger = get_logger(__name__)


@log_execution_time
@log_and_handle_errors(default_return=False)
def divide_data(public_csv_path: Path = RAW_PUBLIC_CSV, output_dir: Path = PROCESSED_DATA_DIR) -> bool:
    """Read raw survey data, divide it into logical subsets, and save to processed directory.

    Args:
        public_csv_path: Path to the raw survey_results_public.csv file.
        output_dir: Directory to save the divided CSV files.

    Returns:
        bool: True if execution succeeded, False otherwise.
    """
    logger.info("Starting data division process...")
    
    if not public_csv_path.exists():
        logger.error(f"Raw public survey CSV file not found at: {public_csv_path}")
        return False
        
    # 1. Resolve columns dynamically
    schema_mapping = resolve_schema(public_csv_path)
    if not schema_mapping:
        logger.error("Could not resolve schema mapping.")
        return False

    # 2. Load raw dataset
    logger.info(f"Loading raw data from {public_csv_path}...")
    df_raw = pd.read_csv(public_csv_path, low_memory=False)
    total_rows = len(df_raw)
    logger.info(f"Successfully loaded {total_rows} rows and {len(df_raw.columns)} columns.")

    # Track results for report generation
    report_data: Dict[str, Dict[str, Any]] = {}

    # Define target files requested by user
    target_groups = {
        "summary": "summary.csv",
        "technology": "technology.csv",
        "career": "career.csv",
        "learning": "learning.csv",
        "ai": "ai.csv"
    }

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # 3. Process each group
    for group_key, target_filename in target_groups.items():
        logger.info(f"Processing group '{group_key}' -> {target_filename}...")
        
        expected_cols = schema_mapping.get(group_key, ["ResponseId"])
        
        # Verify columns exist and filter out missing ones
        active_cols: List[str] = []
        skipped_cols: List[str] = []
        
        for col in expected_cols:
            if col in df_raw.columns:
                active_cols.append(col)
            else:
                skipped_cols.append(col)
                
        if skipped_cols:
            logger.warning(
                f"Group '{group_key}': Skipped {len(skipped_cols)} missing columns: {skipped_cols}"
            )
            
        # Check if we have columns other than ResponseId
        if len(active_cols) <= 1:
            logger.warning(
                f"Group '{group_key}' has no active columns besides 'ResponseId'. Skipping save."
            )
            report_data[group_key] = {
                "status": "Skipped (No columns)",
                "cols_count": 0,
                "active_cols": [],
                "skipped_cols": skipped_cols,
                "file_path": None
            }
            continue

        # Subset dataframe
        df_subset = df_raw[active_cols]
        output_file_path = output_dir / target_filename
        
        logger.info(f"Saving {len(df_subset)} rows and {len(active_cols)} columns to {output_file_path}...")
        df_subset.to_csv(output_file_path, index=False)
        
        report_data[group_key] = {
            "status": "Success",
            "cols_count": len(active_cols),
            "active_cols": active_cols,
            "skipped_cols": skipped_cols,
            "file_path": output_file_path
        }
        
    # 4. Generate Division Report
    generate_report(total_rows, df_raw.columns.tolist(), report_data)
    
    logger.info("Data division process completed successfully.")
    return True


def generate_report(total_rows: int, original_cols: List[str], report_data: Dict[str, Dict[str, Any]]) -> None:
    """Generate a markdown report detailing the division execution results.

    Args:
        total_rows: Total rows processed in raw data.
        original_cols: List of all column names in raw data.
        report_data: Metadata collected during the division of each group.
    """
    report_path = REPORTS_DIR / "division_report.md"
    logger.info(f"Writing division report to {report_path}...")
    
    md_content = [
        "# Stack Overflow 2025 Survey - Data Division Report",
        "",
        f"**Total Records Processed**: {total_rows:,}",
        f"**Total Original Columns**: {len(original_cols)}",
        "",
        "## Division Summary Table",
        "",
        "| Group | Target File | Status | Mapped Columns | Skipped Columns |",
        "|---|---|---|---|---|",
    ]
    
    for group, info in report_data.items():
        status = info["status"]
        filename = f"{group}.csv"
        active_count = info["cols_count"]
        skipped_count = len(info["skipped_cols"])
        md_content.append(
            f"| **{group.upper()}** | {filename} | {status} | {active_count} | {skipped_count} |"
        )
        
    md_content.extend([
        "",
        "## Detailed File Breakdown",
        ""
    ])
    
    for group, info in report_data.items():
        if info["status"] != "Success":
            continue
            
        md_content.extend([
            f"### {group.upper()} ({group}.csv)",
            f"- **Path**: `{info['file_path']}`",
            f"- **Columns Extracted**: {info['cols_count']}",
            "- **Column Names**:",
            "  ```json",
            f"  {info['active_cols']}",
            "  ```"
        ])
        
        if info["skipped_cols"]:
            md_content.extend([
                "- **Expected But Skipped Columns**:",
                "  ```json",
                f"  {info['skipped_cols']}",
                "  ```"
            ])
        md_content.append("")
        
    try:
        report_path.write_text("\n".join(md_content), encoding="utf-8")
        logger.info("Division report written successfully.")
    except Exception as e:
        logger.error(f"Failed to write division report to file: {e}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Divide Stack Overflow 2025 survey data.")
    parser.add_argument(
        "--input", 
        type=str, 
        default=str(RAW_PUBLIC_CSV), 
        help="Path to the raw survey public csv."
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default=str(PROCESSED_DATA_DIR), 
        help="Directory to save divided files."
    )
    args = parser.parse_args()
    
    divide_data(Path(args.input), Path(args.output_dir))
