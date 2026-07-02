"""Pipeline orchestrator for the Stack Overflow 2025 Survey Analysis project.

Main entry point that manages the sequential execution of the data pipeline:
data division, data exploration, baseline cleaning, multi-select transformations,
feature engineering, statistical analyses, plotly visualization, and dashboard.
Supports configurable stages and displays execution duration for each stage.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

# Insert project root into sys.path to enable clean package imports
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_logger, log_execution_time
from src.divide_data import divide_data
from src.clean_data import clean_all_datasets
from src.feature_engineering import run_feature_engineering
from src.analysis import run_eda, run_all_analyses
from src.visualization import generate_all_visualizations

logger = get_logger("pipeline_orchestrator")


@log_execution_time
def run_pipeline(stages: List[str]) -> bool:
    """Orchestrates the sequential execution of pipeline stages.

    Args:
        stages: List of stages to execute in order.

    Returns:
        bool: True if all executed stages succeeded, False otherwise.
    """
    logger.info(f"Initiating pipeline execution for stages: {stages}")
    success = True
    
    # 1. Divide Datasets
    if "divide" in stages:
        logger.info("STAGE 1: Dividing Raw Survey Datasets")
        if not divide_data():
            logger.error("Stage 'divide' failed. Aborting downstream stages.")
            return False
            
    # 2. Explore Datasets (EDA summaries, missing heatmap)
    if "explore" in stages:
        logger.info("STAGE 2: Exploring Survey Datasets (EDA)")
        if not run_eda():
            logger.error("Stage 'explore' failed. Aborting downstream stages.")
            return False

    # 3. Clean Datasets (baseline duplicate removal, whitespace, casing, ratings)
    if "clean" in stages:
        logger.info("STAGE 3: Baseline Data Cleaning")
        if not clean_all_datasets(stage="clean"):
            logger.error("Stage 'clean' failed. Aborting downstream stages.")
            return False

    # 4. Transform Multi-Select Columns (semicolon splits to boolean expansion)
    if "transform" in stages:
        logger.info("STAGE 4: Transforming Multi-Select Columns")
        if not clean_all_datasets(stage="transform"):
            logger.error("Stage 'transform' failed. Aborting downstream stages.")
            return False

    # 5. Feature Engineering (merge and map age groups, experience level, salary brackets)
    if "features" in stages:
        logger.info("STAGE 5: Feature Engineering & Merging")
        if not run_feature_engineering():
            logger.error("Stage 'features' failed. Aborting downstream stages.")
            return False
            
    # 6. Analysis (aggregating developer profiles, popular technology, learning trends)
    if "analyze" in stages:
        logger.info("STAGE 6: Running Statistical Analyses")
        if not run_all_analyses():
            logger.error("Stage 'analyze' failed. Aborting downstream stages.")
            return False
            
    # 7. Visualization Generation (rendering high-res PNGs and interactive HTML plots)
    if "visualize" in stages:
        logger.info("STAGE 7: Generating Plotly Visualizations")
        if not generate_all_visualizations():
            logger.error("Stage 'visualize' failed.")
            success = False
            
    # 8. Dashboard Launch (Optional)
    if "dashboard" in stages:
        logger.info("STAGE 8: Launching Streamlit Dashboard")
        try:
            subprocess.run(["streamlit", "run", "src/dashboard.py"], check=True)
        except KeyboardInterrupt:
            logger.info("Dashboard server terminated by user.")
        except Exception as e:
            logger.error(f"Failed to start Streamlit dashboard: {str(e)}")
            success = False

    if success:
        logger.info("Pipeline executed completed successfully!")
    else:
        logger.error("Pipeline executed with one or more failures.")
        
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orchestrate Stack Overflow 2025 Survey Analysis Pipeline.")
    parser.add_argument(
        "--stage",
        type=str,
        choices=["divide", "explore", "clean", "transform", "features", "analyze", "visualize", "dashboard", "all"],
        default="all",
        help="Specify a single pipeline stage to execute, or 'all' to run stages 1-7 in order (default: all)."
    )
    
    args = parser.parse_args()
    
    # Map stages
    if args.stage == "all":
        target_stages = ["divide", "explore", "clean", "transform", "features", "analyze", "visualize"]
    else:
        target_stages = [args.stage]
        
    pipeline_res = run_pipeline(target_stages)
    sys.exit(0 if pipeline_res else 1)
