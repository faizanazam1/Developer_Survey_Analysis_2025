"""Feature Engineering module for the Stack Overflow 2025 Developer Survey.

This module merges cleaned sub-datasets (summary, technology, career,
learning, ai), applies business logic to generate new features,
and outputs a single consolidated master table df_processed.csv.
"""

from pathlib import Path
from typing import Dict, Optional, Any
import pandas as pd
from src.config import CLEANED_SUB_FILES, PROCESSED_DATA_CSV, REPORTS_DIR
from src.utils import get_logger, log_and_handle_errors, log_execution_time

logger = get_logger(__name__)

# ==============================================================================
# Configurable Mappings for Feature Engineering
# ==============================================================================

AGE_GENERATION_MAP: Dict[str, str] = {
    "Under 18 years old": "Gen Z (Under 18)",
    "18-24 years old": "Gen Z (18-24)",
    "25-34 years old": "Millennials (25-34)",
    "35-44 years old": "Millennials/Gen X (35-44)",
    "45-54 years old": "Gen X (45-54)",
    "55-64 years old": "Boomers (55-64)",
    "65 years or older": "Boomers (65+)",
    "Prefer not to say": "Unknown",
    "Missing": "Unknown",
}

EMPLOYMENT_CATEGORY_MAP: Dict[str, str] = {
    "Employed": "Employed (Full/Part-Time)",
    "Independent contractor, freelancer, or self-employed": "Self-Employed / Contractor",
    "Student": "Student",
    "Not employed": "Unemployed / Looking",
    "Retired": "Retired",
    "I prefer not to say": "Unknown",
    "Missing": "Unknown",
}

AI_ADOPTION_LEVEL_MAP: Dict[str, str] = {
    "Yes, I use AI tools daily": "High (Daily)",
    "Yes, I use AI tools weekly": "Medium (Weekly)",
    "Yes, I use AI tools monthly or infrequently": "Low (Infrequent)",
    "No, but I plan to soon": "Interested / Planner",
    "No, and I don't plan to": "Non-Adopter",
    "Missing": "Unknown",
}

REMOTE_WORK_TYPE_MAP: Dict[str, str] = {
    "Remote": "Fully Remote",
    "In-person": "In-Person",
    "Hybrid (some remote, leans heavy to in-person)": "Hybrid (Heavy In-Person)",
    "Hybrid (some in-person, leans heavy to flexibility)": "Hybrid (Flexible)",
    "Your choice (very flexible, you can come in when you want or just as needed)": "Highly Flexible / Option",
    "Missing": "Unknown",
}


def clean_years_code(val: Any) -> Optional[float]:
    """Cleans the string YearsCode column to numeric float representation.

    Maps text values such as 'Less than 1 year' and 'More than 50 years'
    to appropriate boundary floats.

    Args:
        val: Input raw value.

    Returns:
        Optional[float]: Float years representation or None.
    """
    if pd.isnull(val):
        return None
        
    val_str = str(val).strip()
    if val_str in ["Less than 1 year", "Less than 1"]:
        return 0.5
    elif val_str in ["More than 50 years", "More than 50"]:
        return 51.0
    elif val_str in ["Missing", "nan", "None", ""]:
        return None
        
    try:
        # Strip text if any, and convert
        return float(val_str)
    except ValueError:
        return None


def derive_experience_level(years: Optional[float]) -> str:
    """Classifies coding years into logical experience bands.

    Args:
        years: Float representation of years coding.

    Returns:
        str: Experience category label.
    """
    if years is None or pd.isnull(years):
        return "Unknown"
    elif years < 2.0:
        return "Entry-level (<2 yrs)"
    elif years < 5.0:
        return "Mid-level (2-5 yrs)"
    elif years < 15.0:
        return "Senior (5-15 yrs)"
    else:
        return "Lead / Executive (>15 yrs)"


def derive_salary_band(salary: Optional[float]) -> str:
    """Classifies ConvertedCompYearly into salary bands.

    Args:
        salary: Float yearly compensation in USD.

    Returns:
        str: Salary band label.
    """
    if salary is None or pd.isnull(salary) or salary <= 0:
        return "Unknown / Not Disclosed"
    elif salary < 50000:
        return "Low (<$50k)"
    elif salary < 100000:
        return "Medium ($50k-$100k)"
    elif salary < 180000:
        return "High ($100k-$180k)"
    else:
        return "Very High (>$180k)"


def derive_education_group(ed_val: Any) -> str:
    """Robustly maps education values based on substring searches to avoid encoding issues.

    Args:
        ed_val: Input educational level value.

    Returns:
        str: Grouped education label.
    """
    ed_str = str(ed_val).strip()
    if pd.isnull(ed_val) or ed_str in ["Missing", "nan", "None", ""]:
        return "Unknown"
        
    if "Bachelor" in ed_str:
        return "Undergraduate Degree"
    elif "Master" in ed_str or "Professional degree" in ed_str or "Ph.D" in ed_str or "Doctor" in ed_str:
        return "Postgraduate Degree"
    elif "Associate degree" in ed_str or "Some college" in ed_str:
        return "Some College / Associate"
    elif "Secondary school" in ed_str or "Primary" in ed_str:
        return "High School or Lower"
    else:
        return "Other / Unknown"


@log_execution_time
@log_and_handle_errors(default_return=False)
def run_feature_engineering(cleaned_files: Dict[str, Path] = CLEANED_SUB_FILES, output_csv: Path = PROCESSED_DATA_CSV) -> bool:
    """Loads all cleaned sub-datasets, merges them, and engineers features.

    Args:
        cleaned_files: Mapping of group key to cleaned CSV file paths.
        output_csv: Path to save the final merged processed CSV file.

    Returns:
        bool: True if feature engineering completed successfully, False otherwise.
    """
    # 1. Resolve actual cleaned files mapping if using the default from config
    from src.config import CLEANED_DATA_DIR, CLEANED_SUB_FILES
    if cleaned_files == CLEANED_SUB_FILES:
        cleaned_files = {
            "summary": CLEANED_DATA_DIR / "summary.csv",
            "technology": CLEANED_DATA_DIR / "technology.csv",
            "career": CLEANED_DATA_DIR / "career.csv",
            "learning": CLEANED_DATA_DIR / "learning.csv",
            "ai": CLEANED_DATA_DIR / "ai.csv"
        }

    # Verify existence of cleaned files
    loaded_dfs: Dict[str, pd.DataFrame] = {}
    for key, path in cleaned_files.items():
        if not path.exists():
            logger.error(f"Cleaned dataset file not found: {path}. Aborting feature engineering.")
            return False
        logger.info(f"Loading cleaned file: {path.name}...")
        loaded_dfs[key] = pd.read_csv(path, low_memory=False)

    # 2. Merge all files on ResponseId
    logger.info("Merging sub-datasets on ResponseId...")
    df_merged = loaded_dfs["summary"]
    
    # Sequential outer joins to retain all response IDs
    for key in ["learning", "career", "technology", "ai"]:
        df_merged = df_merged.merge(loaded_dfs[key], on="ResponseId", how="outer")

    logger.info(f"Merged dataset shape: {df_merged.shape}")

    # Ensure ResponseId is index/int64
    df_merged["ResponseId"] = df_merged["ResponseId"].astype("int64")

    # 3. Apply Feature engineering logic
    logger.info("Engineering new features...")

    # Experience Level
    df_merged["YearsCode_numeric"] = df_merged["YearsCode"].apply(clean_years_code)
    df_merged["ExperienceLevel"] = df_merged["YearsCode_numeric"].apply(derive_experience_level)

    # Salary Band
    df_merged["SalaryBand"] = df_merged["ConvertedCompYearly"].apply(derive_salary_band)

    # Generation
    df_merged["Generation"] = df_merged["Age"].map(AGE_GENERATION_MAP).fillna("Unknown")

    # Employment Category
    df_merged["EmploymentCategory"] = df_merged["Employment"].map(EMPLOYMENT_CATEGORY_MAP).fillna("Unknown")

    # AI Adoption Level
    df_merged["AI_Adoption_Level"] = df_merged["AISelect"].map(AI_ADOPTION_LEVEL_MAP).fillna("Unknown")

    # Remote Work Type
    df_merged["RemoteWorkType"] = df_merged["RemoteWork"].map(REMOTE_WORK_TYPE_MAP).fillna("Unknown")

    # Education Group
    df_merged["EducationGroup"] = df_merged["EdLevel"].apply(derive_education_group)

    # 4. Composite Technical Metrics
    logger.info("Computing composite technical metrics...")
    
    # Technology Diversity Score: Sum up boolean fields of technology worked with
    # Language, Database, Platform, Webframe, OpSys, AIModels
    tech_prefixes = [
        "LanguageHaveWorkedWith_",
        "DatabaseHaveWorkedWith_",
        "PlatformHaveWorkedWith_",
        "WebframeHaveWorkedWith_",
        "AIModelsHaveWorkedWith_"
    ]
    tech_worked_cols = [
        col for col in df_merged.columns 
        if any(col.startswith(p) for p in tech_prefixes)
    ]
    
    if tech_worked_cols:
        logger.debug(f"Found {len(tech_worked_cols)} active tech choice columns.")
        # Sum up true values row-wise
        df_merged["TechDiversityScore"] = df_merged[tech_worked_cols].astype(bool).sum(axis=1)
    else:
        df_merged["TechDiversityScore"] = 0
        logger.warning("No technology choice columns found to calculate TechDiversityScore.")

    # AI Agent Eagerness: Count of positive sentiments towards AI Agents
    # Look for AIAgentImpact* strongly agree/somewhat agree or positive uses
    agent_positive_cols = [
        col for col in df_merged.columns 
        if col.startswith("AIAgentImpactSomewhat agree") or col.startswith("AIAgentImpactStrongly agree")
    ]
    if agent_positive_cols:
        logger.debug(f"Found {len(agent_positive_cols)} positive AI Agent sentiment columns.")
        df_merged["AIAgentSentimentScore"] = df_merged[agent_positive_cols].astype(bool).sum(axis=1)
    else:
        df_merged["AIAgentSentimentScore"] = 0

    # 5. Save output processed dataset
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_merged.to_csv(output_csv, index=False)
    logger.info(f"Successfully saved consolidated processed table to: {output_csv}")
    logger.info(f"Final shape: {df_merged.shape}")

    # 6. Generate Feature Report
    generate_feature_report(df_merged)

    logger.info("Feature engineering completed successfully.")
    return True


def generate_feature_report(df: pd.DataFrame) -> None:
    """Generates a markdown feature engineering report.

    Args:
        df: The processed master DataFrame.
    """
    report_path = REPORTS_DIR / "feature_engineering_report.md"
    logger.info(f"Writing feature engineering report to {report_path}...")
    
    md_content = [
        "# Stack Overflow 2025 Survey - Feature Engineering Report",
        "",
        "This report details the newly engineered columns in the final consolidated dataset ",
        f"`df_processed.csv` (dimensions: **{df.shape[0]:,} rows x {df.shape[1]} columns**).",
        "",
        "## Summary of Engineered Features",
        "",
        "### 1. ExperienceLevel",
        "- **Source Column**: `YearsCode`",
        "- **Description**: Groups years coding into career stages (Entry, Mid, Senior, Lead).",
        "- **Distribution Count**:",
        "```",
        f"{df['ExperienceLevel'].value_counts(dropna=False).to_string()}",
        "```",
        "",
        "### 2. SalaryBand",
        "- **Source Column**: `ConvertedCompYearly`",
        "- **Description**: Groups USD compensation into brackets (Low, Medium, High, Very High).",
        "- **Distribution Count**:",
        "```",
        f"{df['SalaryBand'].value_counts(dropna=False).to_string()}",
        "```",
        "",
        "### 3. Generation",
        "- **Source Column**: `Age`",
        "- **Description**: Bins respondent ages into Generations (Gen Z, Millennials, Gen X, Boomers).",
        "- **Distribution Count**:",
        "```",
        f"{df['Generation'].value_counts(dropna=False).to_string()}",
        "```",
        "",
        "### 4. EmploymentCategory",
        "- **Source Column**: `Employment`",
        "- **Description**: Summarizes employment statuses into high-level categories.",
        "- **Distribution Count**:",
        "```",
        f"{df['EmploymentCategory'].value_counts(dropna=False).to_string()}",
        "```",
        "",
        "### 5. AI_Adoption_Level",
        "- **Source Column**: `AISelect`",
        "- **Description**: Measures the developer's frequency of AI tool adoption.",
        "- **Distribution Count**:",
        "```",
        f"{df['AI_Adoption_Level'].value_counts(dropna=False).to_string()}",
        "```",
        "",
        "### 6. RemoteWorkType",
        "- **Source Column**: `RemoteWork`",
        "- **Description**: Categorizes workspace setup (Fully Remote, Hybrid, In-Person).",
        "- **Distribution Count**:",
        "```",
        f"{df['RemoteWorkType'].value_counts(dropna=False).to_string()}",
        "```",
        "",
        "### 7. EducationGroup",
        "- **Source Column**: `EdLevel`",
        "- **Description**: Classifies academic degrees (Postgrad, Undergrad, Some College, High School).",
        "- **Distribution Count**:",
        "```",
        f"{df['EducationGroup'].value_counts(dropna=False).to_string()}",
        "```",
        "",
        "### 8. Composite Metrics",
        "- **TechDiversityScore**: Measures count of technologies the developer works with (mean: "
        f"{df['TechDiversityScore'].mean():.2f}, max: {df['TechDiversityScore'].max()}).",
        "- **AIAgentSentimentScore**: Counts positive check-ins on AI Agent capabilities (mean: "
        f"{df['AIAgentSentimentScore'].mean():.2f}, max: {df['AIAgentSentimentScore'].max()}).",
    ]
    
    try:
        report_path.write_text("\n".join(md_content), encoding="utf-8")
        logger.info("Feature engineering report written successfully.")
    except Exception as e:
        logger.error(f"Failed to write feature engineering report: {e}")


if __name__ == "__main__":
    run_feature_engineering()
