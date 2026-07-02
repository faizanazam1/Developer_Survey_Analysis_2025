"""Analysis module for the Stack Overflow 2025 Developer Survey.

Contains reusable analysis functions for calculating technology popularity,
country statistics, salary metrics, AI adoption rates, developer demographics,
education groupings, learning resources, and remote work trends. All results
are returned as DataFrames and saved automatically as CSV files.
"""

from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.config import PROCESSED_DATA_CSV, OUTPUTS_DIR, RAW_PUBLIC_CSV
from src.utils import get_logger, log_and_handle_errors, log_execution_time

logger = get_logger(__name__)


# ==============================================================================
# Reusable Analysis Functions
# ==============================================================================

@log_and_handle_errors(default_return=pd.DataFrame())
def analyze_tech_popularity(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates popularity counts and percentages of technologies.

    Analyzes technologies worked with (Languages, Databases, Platforms,
    Webframes, and AI Models) from one-hot boolean columns.

    Args:
        df: Consolidated processed survey DataFrame.

    Returns:
        pd.DataFrame: Popularity analysis table.
    """
    logger.info("Analyzing technology popularity...")
    categories = {
        "Language": "LanguageHaveWorkedWith_",
        "Database": "DatabaseHaveWorkedWith_",
        "Platform": "PlatformHaveWorkedWith_",
        "Webframe": "WebframeHaveWorkedWith_",
        "AIModel": "AIModelsHaveWorkedWith_"
    }
    
    records: List[Dict[str, Any]] = []
    total_respondents = len(df)

    for cat_name, prefix in categories.items():
        # Identify columns for this category
        cols = [c for c in df.columns if c.startswith(prefix)]
        if not cols:
            logger.warning(f"No columns found for technology category prefix: {prefix}")
            continue
            
        # Sum True values
        sums = df[cols].astype(bool).sum().sort_values(ascending=False)
        for col_name, count in sums.items():
            tech_name = col_name[len(prefix):]
            percentage = (count / total_respondents) * 100
            records.append({
                "Category": cat_name,
                "Technology": tech_name,
                "Count": int(count),
                "Percentage": round(percentage, 2)
            })
            
    df_popularity = pd.DataFrame(records)
    logger.info(f"Analyzed {len(df_popularity)} technologies across {len(categories)} categories.")
    return df_popularity


@log_and_handle_errors(default_return=pd.DataFrame())
def analyze_country_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates respondent counts, experience, satisfaction, and compensation by Country.

    Args:
        df: Consolidated processed survey DataFrame.

    Returns:
        pd.DataFrame: Country statistics table.
    """
    logger.info("Analyzing country statistics...")
    if "Country" not in df.columns:
        logger.error("Country column not found in DataFrame.")
        return pd.DataFrame()
        
    total_respondents = len(df)
    
    # Calculate group aggregates
    df_grouped = df.groupby("Country").agg(
        Count=("ResponseId", "count"),
        AvgYearsCode=("YearsCode_numeric", "mean"),
        AvgWorkExp=("WorkExp", "mean"),
        AvgJobSat=("JobSat", "mean"),
        MedianSalary=("ConvertedCompYearly", "median")
    ).reset_index()
    
    # Calculate percentage representation
    df_grouped["Percentage"] = (df_grouped["Count"] / total_respondents) * 100
    df_grouped["Percentage"] = df_grouped["Percentage"].round(2)
    df_grouped["AvgYearsCode"] = df_grouped["AvgYearsCode"].round(2)
    df_grouped["AvgWorkExp"] = df_grouped["AvgWorkExp"].round(2)
    df_grouped["AvgJobSat"] = df_grouped["AvgJobSat"].round(2)
    
    # Sort by respondent counts descending
    df_grouped = df_grouped.sort_values(by="Count", ascending=False).reset_index(drop=True)
    return df_grouped


@log_and_handle_errors(default_return=pd.DataFrame())
def analyze_salary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates key salary statistics grouped by DevType and ExperienceLevel.

    Args:
        df: Consolidated processed survey DataFrame.

    Returns:
        pd.DataFrame: Salary statistics table.
    """
    logger.info("Analyzing salary statistics...")
    cols = ["DevType", "ExperienceLevel", "ConvertedCompYearly"]
    for col in cols[:2]:
        if col not in df.columns:
            logger.error(f"Required column '{col}' missing for salary analysis.")
            return pd.DataFrame()

    # Filter out missing salaries and group
    df_sal = df[df["ConvertedCompYearly"] > 0]
    
    df_grouped = df_sal.groupby(["DevType", "ExperienceLevel"]).agg(
        Count=("ConvertedCompYearly", "count"),
        MeanSalary=("ConvertedCompYearly", "mean"),
        MedianSalary=("ConvertedCompYearly", "median"),
        MinSalary=("ConvertedCompYearly", "min"),
        MaxSalary=("ConvertedCompYearly", "max"),
        StdSalary=("ConvertedCompYearly", "std")
    ).reset_index()
    
    df_grouped["MeanSalary"] = df_grouped["MeanSalary"].round(2)
    df_grouped["MedianSalary"] = df_grouped["MedianSalary"].round(2)
    df_grouped["StdSalary"] = df_grouped["StdSalary"].round(2)
    
    df_grouped = df_grouped.sort_values(by=["DevType", "MedianSalary"], ascending=[True, False]).reset_index(drop=True)
    return df_grouped


@log_and_handle_errors(default_return=pd.DataFrame())
def analyze_ai_adoption(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates rates of AI adoption cross-tabulated by DevType.

    Args:
        df: Consolidated processed survey DataFrame.

    Returns:
        pd.DataFrame: AI adoption analysis table.
    """
    logger.info("Analyzing AI adoption trends...")
    if "AI_Adoption_Level" not in df.columns or "DevType" not in df.columns:
        logger.error("Required columns for AI analysis are missing.")
        return pd.DataFrame()
        
    # Exclude Unknown dev types and unknown AI levels
    df_filtered = df[(df["DevType"] != "Missing") & (df["AI_Adoption_Level"] != "Unknown")]
    
    # Cross-tabulate count
    ct = pd.crosstab(df_filtered["DevType"], df_filtered["AI_Adoption_Level"])
    
    # Calculate percentage row-wise (within each DevType)
    ct_pct = pd.crosstab(df_filtered["DevType"], df_filtered["AI_Adoption_Level"], normalize="index") * 100
    ct_pct = ct_pct.round(2)
    
    # Rename columns to show percentages
    ct_pct.columns = [f"{col}_Percentage" for col in ct_pct.columns]
    
    df_ai = pd.concat([ct, ct_pct], axis=1).reset_index()
    return df_ai


@log_and_handle_errors(default_return=pd.DataFrame())
def analyze_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """Analyzes respondent counts by Age/Generation, EdLevel, and Gender if present.

    Args:
        df: Consolidated processed survey DataFrame.

    Returns:
        pd.DataFrame: Demographic breakdown table.
    """
    logger.info("Analyzing developer demographics...")
    records = []
    total = len(df)
    
    demo_cols = ["Generation", "EmploymentCategory", "Age"]
    for col in demo_cols:
        if col in df.columns:
            counts = df[col].value_counts(dropna=False)
            for val, count in counts.items():
                records.append({
                    "Dimension": col,
                    "Value": str(val),
                    "Count": int(count),
                    "Percentage": round((count / total) * 100, 2)
                })
                
    return pd.DataFrame(records)


@log_and_handle_errors(default_return=pd.DataFrame())
def analyze_education(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates compensation and satisfaction statistics across Education Groups.

    Args:
        df: Consolidated processed survey DataFrame.

    Returns:
        pd.DataFrame: Education analysis table.
    """
    logger.info("Analyzing education groups...")
    if "EducationGroup" not in df.columns:
        logger.error("EducationGroup column not found.")
        return pd.DataFrame()
        
    df_grouped = df.groupby("EducationGroup").agg(
        Count=("ResponseId", "count"),
        AvgJobSat=("JobSat", "mean"),
        MedianSalary=("ConvertedCompYearly", "median"),
        AvgTechDiversity=("TechDiversityScore", "mean")
    ).reset_index()
    
    df_grouped["AvgJobSat"] = df_grouped["AvgJobSat"].round(2)
    df_grouped["MedianSalary"] = df_grouped["MedianSalary"].round(2)
    df_grouped["AvgTechDiversity"] = df_grouped["AvgTechDiversity"].round(2)
    
    return df_grouped.sort_values(by="MedianSalary", ascending=False).reset_index(drop=True)


@log_and_handle_errors(default_return=pd.DataFrame())
def analyze_learning_resources(df: pd.DataFrame) -> pd.DataFrame:
    """Computes popularity of code learning methods from expanded boolean fields.

    Args:
        df: Consolidated processed survey DataFrame.

    Returns:
        pd.DataFrame: Learning resources table.
    """
    logger.info("Analyzing code learning resources...")
    prefix = "LearnCode_"
    cols = [c for c in df.columns if c.startswith(prefix)]
    if not cols:
        logger.warning("No code learning resources columns found.")
        return pd.DataFrame()
        
    total = len(df)
    sums = df[cols].astype(bool).sum().sort_values(ascending=False)
    
    records = []
    for col, count in sums.items():
        resource_name = col[len(prefix):]
        records.append({
            "Resource": resource_name,
            "Count": int(count),
            "Percentage": round((count / total) * 100, 2)
        })
        
    return pd.DataFrame(records)


@log_and_handle_errors(default_return=pd.DataFrame())
def analyze_remote_work_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Analyzes salary and job satisfaction across different remote work styles.

    Args:
        df: Consolidated processed survey DataFrame.

    Returns:
        pd.DataFrame: Remote work trends table.
    """
    logger.info("Analyzing remote work trends...")
    if "RemoteWorkType" not in df.columns:
        logger.error("RemoteWorkType column not found.")
        return pd.DataFrame()
        
    df_grouped = df.groupby("RemoteWorkType").agg(
        Count=("ResponseId", "count"),
        AvgJobSat=("JobSat", "mean"),
        MedianSalary=("ConvertedCompYearly", "median"),
        AvgYearsCode=("YearsCode_numeric", "mean")
    ).reset_index()
    
    df_grouped["AvgJobSat"] = df_grouped["AvgJobSat"].round(2)
    df_grouped["MedianSalary"] = df_grouped["MedianSalary"].round(2)
    df_grouped["AvgYearsCode"] = df_grouped["AvgYearsCode"].round(2)
    
    return df_grouped.sort_values(by="AvgJobSat", ascending=False).reset_index(drop=True)


# ==============================================================================
# Pipeline Execution & EDA Runner
# ==============================================================================

@log_execution_time
@log_and_handle_errors(default_return=False)
def run_eda(input_csv_path: Path = RAW_PUBLIC_CSV, outputs_dir: Path = OUTPUTS_DIR) -> bool:
    """Runs exploratory data analysis on the raw public survey dataset.

    Generates dataset_summary.csv, column_statistics.csv, and missing_values_heatmap.png.

    Args:
        input_csv_path: Path to the survey_results_public.csv file.
        outputs_dir: Directory to save generated reports and plots.

    Returns:
        bool: True if execution succeeded, False otherwise.
    """
    logger.info(f"Running Exploratory Data Analysis on: {input_csv_path}...")
    if not input_csv_path.exists():
        logger.error(f"Raw public survey CSV not found at: {input_csv_path}")
        return False
        
    outputs_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = outputs_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load survey dataset
    logger.info("Loading survey dataset...")
    df = pd.read_csv(input_csv_path, low_memory=False)
    total_rows = len(df)
    total_cols = len(df.columns)
    logger.info(f"Loaded dataset containing {total_rows:,} rows and {total_cols} columns.")

    # 2. Generate dataset column summary
    logger.info("Generating dataset column summary...")
    records = []
    for col in df.columns:
        datatype = str(df[col].dtype)
        missing_count = int(df[col].isnull().sum())
        missing_percentage = (missing_count / total_rows) * 100
        unique_count = int(df[col].nunique())
        duplicate_count = total_rows - unique_count
        sample_vals = df[col].dropna().unique()[:5]
        sample_str = ", ".join(str(val) for val in sample_vals)
        # Limit sample string length to prevent CSV blowout
        if len(sample_str) > 200:
            sample_str = sample_str[:197] + "..."
        mem_usage = df[col].memory_usage(deep=True)
        
        records.append({
            "column_name": col,
            "datatype": datatype,
            "missing_values": missing_count,
            "missing_percentage": round(missing_percentage, 4),
            "unique_count": unique_count,
            "duplicate_count": duplicate_count,
            "sample_values": sample_str,
            "memory_usage_bytes": mem_usage
        })
    df_summary = pd.DataFrame(records)
    summary_path = outputs_dir / "dataset_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    logger.info(f"Saved dataset summary to: {summary_path}")

    # 3. Generate column statistics
    logger.info("Generating column statistics...")
    stats_records = []
    for col in df.columns:
        series = df[col]
        col_count = int(series.count())
        
        if pd.api.types.is_numeric_dtype(series):
            # Numeric column stats
            mean_val = float(series.mean())
            std_val = float(series.std())
            min_val = float(series.min())
            p25 = float(series.quantile(0.25))
            p50 = float(series.quantile(0.50))
            p75 = float(series.quantile(0.75))
            max_val = float(series.max())
            skew = float(series.skew())
            kurt = float(series.kurtosis())
            
            stats_records.append({
                "column_name": col,
                "count": col_count,
                "unique": np.nan,
                "top": np.nan,
                "freq": np.nan,
                "mean": round(mean_val, 6) if not pd.isnull(mean_val) else np.nan,
                "std": round(std_val, 6) if not pd.isnull(std_val) else np.nan,
                "min": min_val,
                "25%": p25,
                "50%": p50,
                "75%": p75,
                "max": max_val,
                "skewness": round(skew, 6) if not pd.isnull(skew) else np.nan,
                "kurtosis": round(kurt, 6) if not pd.isnull(kurt) else np.nan
            })
        else:
            # Categorical column stats
            unique_count = int(series.nunique())
            val_counts = series.value_counts()
            if not val_counts.empty:
                top_val = val_counts.index[0]
                top_freq = int(val_counts.iloc[0])
            else:
                top_val = np.nan
                top_freq = np.nan
                
            stats_records.append({
                "column_name": col,
                "count": col_count,
                "unique": unique_count,
                "top": str(top_val) if not pd.isnull(top_val) else np.nan,
                "freq": top_freq,
                "mean": np.nan,
                "std": np.nan,
                "min": np.nan,
                "25%": np.nan,
                "50%": np.nan,
                "75%": np.nan,
                "max": np.nan,
                "skewness": np.nan,
                "kurtosis": np.nan
            })
            
    df_stats = pd.DataFrame(stats_records)
    stats_path = outputs_dir / "column_statistics.csv"
    df_stats.to_csv(stats_path, index=False)
    logger.info(f"Saved column statistics to: {stats_path}")

    # 4. Generate missing values heatmap
    logger.info("Generating missing values heatmap...")
    missing_pct = df.isnull().mean() * 100
    missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False)
    
    if not missing_pct.empty:
        # Plot top 40 missing columns to prevent visualization overload
        top_missing = missing_pct.head(40)
        plt.figure(figsize=(12, 8), facecolor='#111111')
        ax = plt.subplot(111)
        ax.set_facecolor('#111111')
        
        colors = plt.cm.viridis(np.linspace(0.8, 0.2, len(top_missing)))
        ax.barh(top_missing.index, top_missing.values, color=colors, edgecolor='#222222')
        
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        
        plt.title("Percentage of Missing Values per Column (Top 40 Missing)", fontsize=14)
        plt.xlabel("Missing Percentage (%)", fontsize=12)
        plt.ylabel("Column Name", fontsize=10)
        plt.grid(True, color='#222222', linestyle='--')
        plt.tight_layout()
        
        heatmap_path = charts_dir / "missing_values_heatmap.png"
        plt.savefig(heatmap_path, dpi=150)
        # Duplicate to outputs/ directly as well
        plt.savefig(outputs_dir / "missing_values_heatmap.png", dpi=150)
        plt.close()
        logger.info(f"Saved missing values heatmap to: {heatmap_path}")
    else:
        logger.info("No missing values found to plot.")
        
    logger.info("Exploratory Data Analysis completed successfully.")
    return True


@log_execution_time
@log_and_handle_errors(default_return=False)
def run_all_analyses(processed_csv: Path = PROCESSED_DATA_CSV, outputs_dir: Path = OUTPUTS_DIR) -> bool:
    """Loads processed table and runs all reusable analysis functions, saving outputs.

    Args:
        processed_csv: Path to the processed master df_processed.csv file.
        outputs_dir: Directory where analytical results CSVs are written.

    Returns:
        bool: True if execution succeeded, False otherwise.
    """
    logger.info("Starting execution of all analytical modules...")
    if not processed_csv.exists():
        logger.error(f"Processed master dataset not found: {processed_csv}. Run feature engineering first.")
        return False
        
    outputs_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    logger.info(f"Loading master processed dataset from {processed_csv}...")
    df = pd.read_csv(processed_csv, low_memory=False)
    
    # Map analytical operations
    analysis_jobs = {
        "tech_popularity.csv": analyze_tech_popularity,
        "country_stats.csv": analyze_country_stats,
        "salary_stats.csv": analyze_salary_stats,
        "ai_adoption.csv": analyze_ai_adoption,
        "demographics.csv": analyze_demographics,
        "education_analysis.csv": analyze_education,
        "learning_resources.csv": analyze_learning_resources,
        "remote_work_trends.csv": analyze_remote_work_trends
    }
    
    for filename, func in analysis_jobs.items():
        logger.info(f"Running analytical function: {func.__name__}...")
        df_res = func(df)
        if not df_res.empty:
            out_path = outputs_dir / filename
            df_res.to_csv(out_path, index=False)
            logger.info(f"Saved analysis output: {out_path}")
        else:
            logger.warning(f"Analytical result empty for {filename}. Output not saved.")
            
    logger.info("All analytical modules completed successfully.")
    return True


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run survey analysis modules.")
    parser.add_argument(
        "--input", 
        type=str, 
        default=str(PROCESSED_DATA_CSV), 
        help="Input processed master CSV."
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default=str(OUTPUTS_DIR), 
        help="Outputs directory."
    )
    parser.add_argument(
        "--run-eda-only",
        action="store_true",
        help="Run raw survey EDA instead of analysis modules."
    )
    args = parser.parse_args()
    
    if args.run_eda_only:
        run_eda(RAW_PUBLIC_CSV, Path(args.output_dir))
    else:
        run_all_analyses(Path(args.input), Path(args.output_dir))
