"""Reusable utility module for the Stack Overflow 2025 Survey Analysis project.

Contains generic utilities for CSV loading/saving, directory creation,
execution timing, memory profiling, missing value reporting, progress tracking,
validation checks, and exception handling decorators.
"""

import logging
import logging.config
import functools
import time
from pathlib import Path
from typing import Dict, List, Set, Any, Callable, Iterable, Generator
import pandas as pd
from src.config import LOGGING_CONFIG, SCHEMA_PATTERNS

# Set up logging configuration
logging.config.dictConfig(LOGGING_CONFIG)


def get_logger(name: str) -> logging.Logger:
    """Get a configured logger by name.

    Args:
        name: Name of the logger (typically __name__).

    Returns:
        logging.Logger: Configured logger instance.
    """
    return logging.getLogger(name)


logger = get_logger(__name__)

# ==============================================================================
# Decorators: Exception Handling, Execution Timer, Memory Profiler
# ==============================================================================

def log_and_handle_errors(default_return: Any = None) -> Callable:
    """Decorator to catch exceptions, log them with full traceback, and return a default value.

    Args:
        default_return: The value to return if an exception occurs.

    Returns:
        Callable: The decorated function.
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.error(
                    f"Error in function '{func.__name__}': {str(e)}", 
                    exc_info=True
                )
                return default_return
        return wrapper
    return decorator


def log_execution_time(func: Callable) -> Callable:
    """Decorator to measure and log the execution duration of a function.

    Args:
        func: The function to measure.

    Returns:
        Callable: The decorated function.
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        duration = time.perf_counter() - start_time
        logger.info(f"Function '{func.__name__}' completed execution in {duration:.4f} seconds.")
        return result
    return wrapper


def log_dataframe_memory(func: Callable) -> Callable:
    """Decorator to measure and log the memory footprint of returning pandas DataFrames.

    Args:
        func: The function to inspect.

    Returns:
        Callable: The decorated function.
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        for i, arg in enumerate(args):
            if isinstance(arg, pd.DataFrame):
                mem_mb = arg.memory_usage(deep=True).sum() / (1024 ** 2)
                logger.debug(
                    f"Input DataFrame argument {i} to '{func.__name__}' memory: {mem_mb:.2f} MB "
                    f"({len(arg):,} rows x {len(arg.columns)} columns)."
                )
        for k, v in kwargs.items():
            if isinstance(v, pd.DataFrame):
                mem_mb = v.memory_usage(deep=True).sum() / (1024 ** 2)
                logger.debug(
                    f"Input DataFrame kwarg '{k}' to '{func.__name__}' memory: {mem_mb:.2f} MB "
                    f"({len(v):,} rows x {len(v.columns)} columns)."
                )
                
        result = func(*args, **kwargs)
        
        if isinstance(result, pd.DataFrame):
            mem_mb = result.memory_usage(deep=True).sum() / (1024 ** 2)
            logger.info(
                f"DataFrame returned by '{func.__name__}' memory footprint: {mem_mb:.2f} MB "
                f"({len(result):,} rows x {len(result.columns)} columns)."
            )
            
        return result
    return wrapper

# ==============================================================================
# Reusable Generic File I/O Utilities
# ==============================================================================

@log_execution_time
@log_dataframe_memory
@log_and_handle_errors(default_return=pd.DataFrame())
def load_csv(file_path: Path, **kwargs: Any) -> pd.DataFrame:
    """Loads a CSV file into a pandas DataFrame with timing and memory logging.

    Args:
        file_path: Absolute Path to the CSV file.
        **kwargs: Standard pandas read_csv arguments.

    Returns:
        pd.DataFrame: Loaded DataFrame, or empty DataFrame on failure.
    """
    logger.info(f"Loading CSV file from: {file_path}")
    if not file_path.exists():
        logger.error(f"CSV file does not exist: {file_path}")
        raise FileNotFoundError(f"CSV file not found: {file_path}")
        
    df = pd.read_csv(file_path, **kwargs)
    return df


@log_execution_time
@log_and_handle_errors(default_return=False)
def save_csv(df: pd.DataFrame, file_path: Path, **kwargs: Any) -> bool:
    """Saves a pandas DataFrame to a CSV file safely.

    Args:
        df: Input DataFrame to save.
        file_path: Absolute Path where CSV will be written.
        **kwargs: Standard pandas to_csv arguments (index=False is default).

    Returns:
        bool: True if saving succeeded, False otherwise.
    """
    logger.info(f"Saving DataFrame to CSV: {file_path}")
    
    # Default index to False unless specified otherwise
    if "index" not in kwargs:
        kwargs["index"] = False
        
    # Ensure directory exists
    ensure_dir(file_path.parent)
    
    # Write to CSV
    df.to_csv(file_path, **kwargs)
    
    # Log memory and size
    mem_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
    logger.info(f"Saved {len(df):,} rows x {len(df.columns)} columns to {file_path} (Size: {mem_mb:.2f} MB)")
    return True


@log_and_handle_errors(default_return=None)
def ensure_dir(dir_path: Path) -> None:
    """Safely creates a directory and parent directories if they do not exist.

    Args:
        dir_path: Path of the folder to create.
    """
    if not dir_path.exists():
        logger.info(f"Creating missing directory: {dir_path}")
        dir_path.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# Generic Profiling & Reporting Utilities
# ==============================================================================

@log_and_handle_errors(default_return=pd.DataFrame())
def report_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Analyzes missing values in a DataFrame and returns a sorted summary table.

    Args:
        df: Input DataFrame to analyze.

    Returns:
        pd.DataFrame: Table with columns [Column, Missing_Count, Missing_Percentage].
    """
    total_rows = len(df)
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / total_rows) * 100
    
    df_missing = pd.DataFrame({
        "Column": df.columns,
        "Missing_Count": missing_counts.values,
        "Missing_Percentage": missing_pct.values
    })
    
    # Filter only columns with missing values and sort
    df_missing = df_missing[df_missing["Missing_Count"] > 0]
    df_missing = df_missing.sort_values(by="Missing_Count", ascending=False).reset_index(drop=True)
    
    # Round percentages
    df_missing["Missing_Percentage"] = df_missing["Missing_Percentage"].round(4)
    return df_missing


def track_progress(iterable: Iterable, prefix: str = "Progress:", suffix: str = "Complete", length: int = 40) -> Generator[Any, None, None]:
    """Generates a text-based progress bar for console iterations.

    Args:
        iterable: Any iterable object to track.
        prefix: Prefix string on the progress bar.
        suffix: Suffix string on the progress bar.
        length: Character length of the progress bar.

    Yields:
        items: Yields items from the iterable.
    """
    total = len(iterable) if hasattr(iterable, '__len__') else 0
    if total == 0:
        # Fallback if length cannot be resolved
        for item in iterable:
            yield item
        return

    def print_bar(iteration: int) -> None:
        percent = 100 * (iteration / float(total))
        filled_length = int(length * iteration // total)
        bar = "█" * filled_length + "-" * (length - filled_length)
        print(f"\r{prefix} |{bar}| {percent:.1f}% {suffix}", end="\r")
        if iteration == total:
            print()  # Print a new line on completion

    print_bar(0)
    for i, item in enumerate(iterable):
        yield item
        print_bar(i + 1)

# ==============================================================================
# Validation Helper Utilities
# ==============================================================================

@log_and_handle_errors(default_return=False)
def validate_columns(df: pd.DataFrame, expected_cols: List[str]) -> bool:
    """Validates that a list of expected columns exist in a DataFrame.

    Logs warnings for any columns that are missing.

    Args:
        df: DataFrame to validate.
        expected_cols: List of column names that must exist.

    Returns:
        bool: True if all expected columns are found, False otherwise.
    """
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        logger.warning(f"Validation warning: Missing expected columns: {missing_cols}")
        return False
    return True


@log_and_handle_errors(default_return=False)
def validate_types(df: pd.DataFrame, type_map: Dict[str, Any]) -> bool:
    """Validates that columns in a DataFrame match specified target datatypes.

    Args:
        df: DataFrame to validate.
        type_map: Dictionary mapping column name to target type (e.g. {"ResponseId": "int64"}).

    Returns:
        bool: True if all columns match expected types, False otherwise.
    """
    mismatches = []
    for col, expected_type in type_map.items():
        if col in df.columns:
            actual_type = str(df[col].dtype)
            if expected_type not in actual_type:
                mismatches.append(f"Column '{col}': expected '{expected_type}', found '{actual_type}'")
                
    if mismatches:
        logger.warning(f"Validation warning: Datatype mismatches found: {mismatches}")
        return False
    return True

# ==============================================================================
# Domain-Specific Data Schema Resolution
# ==============================================================================

@log_and_handle_errors(default_return={})
def resolve_schema(public_csv_path: Path) -> Dict[str, List[str]]:
    """Inspects the raw public survey CSV column headers and groups them dynamically.

    Uses patterns to categorize columns into logical groups
    (summary, technology, career, learning, ai).

    Args:
        public_csv_path: Path to the survey_results_public.csv file.

    Returns:
        Dict[str, List[str]]: Mapping from group name to list of actual column names.
    """
    logger.info(f"Dynamically resolving schema from {public_csv_path}...")
    
    # Read only the header row to get column names quickly
    df_head = pd.read_csv(public_csv_path, nrows=0)
    all_columns: List[str] = list(df_head.columns)
    column_set: Set[str] = set(all_columns)
    
    resolved_groups: Dict[str, List[str]] = {
        "summary": [],
        "technology": [],
        "career": [],
        "learning": [],
        "ai": []
    }
    
    # Always check for ResponseId
    has_response_id = "ResponseId" in column_set
    if not has_response_id:
        logger.error("ResponseId column not found in public survey CSV!")
        raise KeyError("ResponseId column is required but missing.")

    # 1. Define base columns for each category (fallback/expected)
    summary_candidates = [
        "ResponseId", "MainBranch", "Age", "EdLevel", "Employment", 
        "Country", "Currency", "CompTotal", "ConvertedCompYearly", "YearsCode"
    ]
    
    learning_candidates = [
        "ResponseId", "LearnCode", "LearnCodeChoose", "LearnCodeAI", "AILearnHow"
    ]
    
    # AI related candidates (excluding specific model choice columns which go to technology)
    ai_candidates = [
        "ResponseId", "AISelect", "AISent", "AIAcc", "AIComplex", "AIThreat",
        "AIToolCurrently partially AI", "AIToolDon't plan to use AI for this task",
        "AIToolPlan to partially use AI", "AIToolPlan to mostly use AI",
        "AIToolCurrently mostly AI", "AIFrustration", "AIExplain",
        "AIAgents", "AIAgentChange", "AIAgent_Uses", "AgentUsesGeneral",
        "AIAgentImpactSomewhat agree", "AIAgentImpactNeutral", "AIAgentImpactSomewhat disagree",
        "AIAgentImpactStrongly agree", "AIAgentImpactStrongly disagree",
        "AIAgentChallengesNeutral", "AIAgentChallengesSomewhat disagree",
        "AIAgentChallengesStrongly agree", "AIAgentChallengesSomewhat agree",
        "AIAgentChallengesStrongly disagree", "AIAgentKnowledge", "AIAgentKnowWrite",
        "AIAgentOrchestration", "AIAgentOrchWrite", "AIAgentObserveSecure",
        "AIAgentObsWrite", "AIAgentExternal", "AIAgentExtWrite", "AIHuman", "AIOpen"
    ]
    
    # Career related candidates (including JobSat and ratings)
    career_candidates = [
        "ResponseId", "WorkExp", "DevType", "OrgSize", "ICorPM", 
        "RemoteWork", "PurchaseInfluence", "JobSat", "EmploymentAddl", "NewRole",
        "ToolCountWork", "ToolCountPersonal"
    ]
    
    # Technology related candidates
    tech_candidates = [
        "ResponseId", "LanguageChoice", "LanguageHaveWorkedWith", "LanguageWantToWorkWith", 
        "LanguageAdmired", "LanguagesHaveEntry", "LanguagesWantEntry",
        "DatabaseChoice", "DatabaseHaveWorkedWith", "DatabaseWantToWorkWith", 
        "DatabaseAdmired", "DatabaseHaveEntry", "DatabaseWantEntry",
        "PlatformChoice", "PlatformHaveWorkedWith", "PlatformWantToWorkWith", 
        "PlatformAdmired", "PlatformHaveEntry", "PlatformWantEntry",
        "WebframeChoice", "WebframeHaveWorkedWith", "WebframeWantToWorkWith", 
        "WebframeAdmired", "WebframeHaveEntry", "WebframeWantEntry",
        "DevEnvsChoice", "DevEnvsHaveWorkedWith", "DevEnvsWantToWorkWith", 
        "DevEnvsAdmired", "DevEnvHaveEntry", "DevEnvWantEntry",
        "SOTagsHaveWorkedWith", "SOTagsWantToWorkWith", "SOTagsAdmired", 
        "SOTagsHaveEntry", "SOTagsWant Entry", "OpSysPersonal use", "OpSysProfessional use",
        "OfficeStackAsyncHaveWorkedWith", "OfficeStackAsyncWantToWorkWith", 
        "OfficeStackAsyncAdmired", "OfficeStackHaveEntry", "OfficeStackWantEntry",
        "CommPlatformHaveWorkedWith", "CommPlatformWantToWorkWith", "CommPlatformAdmired",
        "CommPlatformHaveEntr", "CommPlatformWantEntr",
        # AI Models choices are tech options
        "AIModelsChoice", "AIModelsHaveWorkedWith", "AIModelsWantToWorkWith", 
        "AIModelsAdmired", "AIModelsHaveEntry", "AIModelsWantEntry"
    ]

    # Helper set to track columns already mapped to avoid duplicates
    mapped_columns: Set[str] = set()

    def add_column_to_group(col: str, group: str) -> None:
        if col in column_set and col not in mapped_columns:
            resolved_groups[group].append(col)
            mapped_columns.add(col)

    # Add ResponseId as key to all groups
    for g in resolved_groups:
        resolved_groups[g].append("ResponseId")
    mapped_columns.add("ResponseId")

    # Map candidate columns if they exist in the actual dataset
    for col in summary_candidates:
        add_column_to_group(col, "summary")
        
    for col in learning_candidates:
        add_column_to_group(col, "learning")
        
    for col in ai_candidates:
        add_column_to_group(col, "ai")
        
    for col in career_candidates:
        add_column_to_group(col, "career")
        
    for col in tech_candidates:
        add_column_to_group(col, "technology")

    # Dynamic search for unmapped columns matching patterns
    import re
    patterns = {name: re.compile(pat) for name, pat in SCHEMA_PATTERNS.items()}
    
    for col in all_columns:
        if col in mapped_columns:
            continue
            
        if patterns["jobsat_details"].match(col):
            add_column_to_group(col, "career")
        elif patterns["tech_endorse"].match(col) or patterns["tech_oppose"].match(col):
            add_column_to_group(col, "career")
        elif (patterns["languages"].match(col)
              or patterns["databases"].match(col)
              or patterns["platforms"].match(col)
              or patterns["webframes"].match(col)
              or patterns["opsys"].match(col)
              or patterns["ai_models"].match(col)):
            add_column_to_group(col, "technology")

    # Clean up and log status
    for g, cols in resolved_groups.items():
        resolved_groups[g] = list(dict.fromkeys(cols))
        logger.info(f"Group '{g}' resolved with {len(resolved_groups[g])} columns.")

    return resolved_groups
