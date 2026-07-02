"""Configuration module for the Stack Overflow 2025 Survey Analysis project.

This module centralizes all paths, directory creation, logging configurations,
and visualization settings. It is designed to run seamlessly on both Windows
and Linux systems using the pathlib library.
"""

import sys
from pathlib import Path
from typing import Dict, List, Any

# ==============================================================================
# Path Resolution (Cross-platform)
# ==============================================================================

# Root directory of the project (parent of src/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Core directories
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
CLEANED_DATA_DIR: Path = DATA_DIR / "cleaned"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
CHARTS_DIR: Path = OUTPUTS_DIR / "charts"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# Ensure all critical folders exist at import time
DIRS_TO_CREATE: List[Path] = [
    RAW_DATA_DIR,
    CLEANED_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    OUTPUTS_DIR,
    CHARTS_DIR,
    LOGS_DIR,
]

for directory in DIRS_TO_CREATE:
    directory.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# Dataset File Paths
# ==============================================================================

# Input Raw Data
RAW_PUBLIC_CSV: Path = RAW_DATA_DIR / "survey_results_public.csv"
RAW_SCHEMA_CSV: Path = RAW_DATA_DIR / "survey_results_schema.csv"

# Processed Master File
PROCESSED_DATA_CSV: Path = PROCESSED_DATA_DIR / "df_processed.csv"

# Sub-group Data Files Names
SUB_FILES: Dict[str, str] = {
    "main": "df_main.csv",
    "learning": "df_learning.csv",
    "languages": "df_tech_languages.csv",
    "databases": "df_tech_databases.csv",
    "platforms": "df_tech_platforms.csv",
    "webframes": "df_tech_webframes.csv",
    "opsys": "df_tech_opsys.csv",
    "ai_models": "df_tech_ai_models.csv",
    "ai_sentiment": "df_ai_sentiment.csv",
    "tech_sentiment": "df_tech_sentiment.csv",
    "jobsat_details": "df_jobsat_details.csv",
}

# Sub-group Raw File Paths
RAW_SUB_FILES: Dict[str, Path] = {
    key: RAW_DATA_DIR / filename for key, filename in SUB_FILES.items()
}

# Sub-group Cleaned File Paths
CLEANED_SUB_FILES: Dict[str, Path] = {
    key: CLEANED_DATA_DIR / filename for key, filename in SUB_FILES.items()
}

# ==============================================================================
# Dynamic Schema Resolution Patterns
# ==============================================================================

# RegEx patterns to dynamically discover survey columns by category
SCHEMA_PATTERNS: Dict[str, str] = {
    "languages": r"Language(HaveWorkedWith|WantToWorkWith|Admired)",
    "databases": r"Database(HaveWorkedWith|WantToWorkWith|Admired)",
    "platforms": r"Platform(HaveWorkedWith|WantToWorkWith|Admired)",
    "webframes": r"Webframe(HaveWorkedWith|WantToWorkWith|Admired)",
    "opsys": r"OpSys(Personal use|Professional use)",
    "ai_models": r"AIModels(HaveWorkedWith|WantToWorkWith|Admired)",
    "jobsat_details": r"JobSatPoints_\d+",
    "tech_endorse": r"TechEndorse_\d+",
    "tech_oppose": r"TechOppose_\d+",
}

# Key demographic and target columns expected in the main subset
DEMOGRAPHICS_EXPECTED: List[str] = [
    "ResponseId",
    "MainBranch",
    "Age",
    "EdLevel",
    "Employment",
    "WorkExp",
    "DevType",
    "OrgSize",
    "RemoteWork",
    "Country",
    "ConvertedCompYearly",
    "JobSat",
]

# AI opinion columns expected in the AI subset
AI_OPINION_EXPECTED: List[str] = [
    "ResponseId",
    "AISelect",
    "AISent",
    "AIAcc",
    "AIComplex",
    "AIThreat",
    "AIFrustration",
    "AIExplain",
    "AIAgents",
    "AIAgentChange",
    "AIAgent_Uses",
    "AgentUsesGeneral",
]

# ==============================================================================
# Data Transformation Settings
# ==============================================================================

# Threshold parameters for selecting top answers from multi-select booleans
TOP_COLUMNS_THRESHOLDS: Dict[str, Any] = {
    "min_cols_for_filtering_40": 40,
    "keep_top_for_40": 15,
    "min_cols_for_filtering_20": 20,
    "keep_top_for_20": 10,
}

# Default target rating scale (ratings will be scaled to this maximum value)
TARGET_RATING_MAX: float = 100.0

# ==============================================================================
# Visualization Settings
# ==============================================================================

VIZ_SETTINGS: Dict[str, Any] = {
    "style": "dark_background",  # Matplotlib style
    "palette": "viridis",         # Default color palette
    "dpi": 300,                  # Image DPI
    "theme_colors": {
        "primary": "#6C63FF",    # Premium Purple
        "secondary": "#1E1E24",  # Deep Grey / Card Background
        "accent": "#FF6584",     # Soft Pink / Neon Coral Accent
        "accent_teal": "#00F2FE",# Neon Teal Accent
        "background": "#0B0C10", # Deep Midnight Background
        "text": "#ECF0F1",       # Crisp Light Grey Text
        "grid": "#22252A",       # Subtle Gridline Color
    },
    "font_family": "sans-serif",
}

# ==============================================================================
# Logging Configuration
# ==============================================================================

LOG_FILE_PATH: Path = LOGS_DIR / "project.log"

LOGGING_CONFIG: Dict[str, Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "INFO",
            "formatter": "standard",
            "stream": sys.stdout,
        },
        "file": {
            "class": "logging.FileHandler",
            "level": "DEBUG",
            "formatter": "standard",
            "filename": str(LOG_FILE_PATH),
            "encoding": "utf-8",
        },
    },
    "root": {
        "handlers": ["console", "file"],
        "level": "DEBUG",
    },
}
