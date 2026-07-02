"""Visualization module for the Stack Overflow 2025 Developer Survey.

Contains reusable Plotly functions to generate modern visualizations:
lollipop charts, treemaps, sunbursts, violins, boxes, bubbles, radars,
parallel categories, heatmaps, sankeys, and density heatmaps (hexbins).
All plots are saved as PNG and interactive HTML under outputs/plots/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.config import PROCESSED_DATA_CSV, OUTPUTS_DIR, VIZ_SETTINGS
from src.utils import get_logger, log_and_handle_errors

logger = get_logger(__name__)

# Output folder for plots
PLOTS_DIR: Path = OUTPUTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Custom color palette matching the config viz settings
COLORS = VIZ_SETTINGS["theme_colors"]
DARK_TEMPLATE = "plotly_dark"


def _save_plotly_figure(fig: go.Figure, filename_base: str) -> None:
    """Helper function to save a Plotly figure as both static PNG and interactive HTML.

    Args:
        fig: The Plotly figure object.
        filename_base: Base filename (without extension) for the output.
    """
    html_path = PLOTS_DIR / f"{filename_base}.html"
    png_path = PLOTS_DIR / f"{filename_base}.png"
    
    try:
        # Save interactive HTML
        fig.write_html(str(html_path))
        logger.info(f"Saved interactive HTML to: {html_path}")
        
        # Save static PNG using kaleido
        fig.write_image(str(png_path), width=1200, height=800, scale=2, engine="kaleido")
        logger.info(f"Saved static PNG to: {png_path}")
    except Exception as e:
        logger.error(f"Failed to save figure '{filename_base}': {e}", exc_info=True)


# ==============================================================================
# Reusable Plotly Visualizations
# ==============================================================================

@log_and_handle_errors(default_return=False)
def plot_lollipop_tech_popularity(df: pd.DataFrame) -> bool:
    """Generates a modern horizontal lollipop chart showing top 15 languages.

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating lollipop chart for technology popularity...")
    
    # Extract language columns
    lang_prefix = "LanguageHaveWorkedWith_"
    lang_cols = [c for c in df.columns if c.startswith(lang_prefix)]
    if not lang_cols:
        logger.warning("No language columns found for lollipop chart.")
        return False

    # Compute popularity counts and percentages
    total = len(df)
    counts = df[lang_cols].astype(bool).sum().sort_values(ascending=True)
    counts_pct = (counts / total) * 100
    
    # Keep top 15 for readability
    top_counts = counts.tail(15)
    top_pct = counts_pct.tail(15)
    
    tech_names = [c[len(lang_prefix):] for c in top_counts.index]
    
    fig = go.Figure()
    
    # Draw horizontal lines (stems) using scatter shapes
    for y_idx, (name, val) in enumerate(zip(tech_names, top_pct)):
        fig.add_shape(
            type="line",
            x0=0, y0=y_idx,
            x1=val, y1=y_idx,
            line=dict(color=COLORS["primary"], width=2.5)
        )
        
    # Draw markers (candy heads)
    fig.add_trace(go.Scatter(
        x=top_pct.values,
        y=tech_names,
        mode="markers",
        marker=dict(
            color=COLORS["accent"],
            size=14,
            line=dict(color="white", width=1.5)
        ),
        hovertemplate="<b>%{y}</b><br>Share: %{x:.2f}%<extra></extra>"
    ))
    
    _apply_premium_layout(
        fig,
        title="Top 15 Most Popular Programming Languages (2025)",
        xaxis_title="Percentage of Respondents (%)",
        yaxis_title="Programming Language"
    )
    fig.update_layout(
        showlegend=False,
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        margin=dict(l=150, r=50, t=80, b=80)
    )
    
    _save_plotly_figure(fig, "lollipop_tech_popularity")
    return True


@log_and_handle_errors(default_return=False)
def plot_treemap_ai_agents(df: pd.DataFrame) -> bool:
    """Generates a hierarchical Treemap showing AI Agent adoption by DevType.

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating Treemap for AI Agent adoption...")
    
    # Check for AI agent usage columns
    agent_cols = [c for c in df.columns if c.startswith("AIAgent_Uses_")]
    if not agent_cols or "DevType" not in df.columns:
        logger.warning("Required AI Agent or DevType columns missing for Treemap.")
        return False
        
    # Clean DevType (exclude Unknown/Missing)
    df_clean = df[(df["DevType"] != "Missing") & (df["DevType"] != "Unknown")]
    
    # Keep only top 8 developer roles for visual readability
    top_roles = df_clean["DevType"].value_counts().head(8).index.tolist()
    df_filtered = df_clean[df_clean["DevType"].isin(top_roles)]
    
    # Calculate counts of active agent uses by developer type
    records = []
    for col in agent_cols:
        use_case = col[len("AIAgent_Uses_"):]
        grouped = df_filtered.groupby("DevType")[col].sum()
        for dev, count in grouped.items():
            records.append({
                "Developer Type": dev,
                "AI Agent Use Case": use_case,
                "Count": int(count)
            })
            
    df_tree = pd.DataFrame(records)
    # Filter out zero counts to prevent ZeroDivisionError when calculating color averages
    df_tree = df_tree[df_tree["Count"] > 0]
    if df_tree.empty:
        return False
        
    fig = px.treemap(
        df_tree,
        path=["Developer Type", "AI Agent Use Case"],
        values="Count",
        color="Count",
        color_continuous_scale="Viridis",
        title="Distribution of AI Agent Use Cases by Developer Role (2025)",
        height=650
    )
    
    _apply_premium_layout(
        fig,
        title="Distribution of AI Agent Use Cases by Developer Role (2025)"
    )
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=20))
    
    _save_plotly_figure(fig, "treemap_ai_agents")
    return True


def _apply_premium_layout(fig: go.Figure, title: str, xaxis_title: str = None, yaxis_title: str = None) -> None:
    """Applies a unified, premium styling theme to Plotly figures.

    Args:
        fig: Plotly figure object.
        title: Title of the chart.
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
    """
    layout_update = dict(
        title={
            'text': title,
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        title_font=dict(size=18, color=COLORS["text"], family="Outfit, Inter, sans-serif"),
        font=dict(family="Inter, sans-serif", color=COLORS["text"]),
        template=DARK_TEMPLATE,
        plot_bgcolor=COLORS["background"],
        paper_bgcolor=COLORS["background"],
        hoverlabel=dict(
            bgcolor=COLORS["secondary"],
            bordercolor="rgba(255, 255, 255, 0.1)",
            font_size=13,
            font_family="Inter, sans-serif",
            font_color=COLORS["text"]
        )
    )
    if xaxis_title:
        layout_update["xaxis"] = dict(
            title=xaxis_title,
            gridcolor=COLORS["grid"],
            zeroline=False,
            title_font=dict(size=13, family="Outfit, sans-serif"),
            tickfont=dict(size=11)
        )
    if yaxis_title:
        layout_update["yaxis"] = dict(
            title=yaxis_title,
            gridcolor=COLORS["grid"],
            zeroline=False,
            title_font=dict(size=13, family="Outfit, sans-serif"),
            tickfont=dict(size=11)
        )
    fig.update_layout(**layout_update)


@log_and_handle_errors(default_return=False)
def plot_violin_salary_distribution(df: pd.DataFrame) -> bool:
    """Generates a Violin plot showing yearly salary distributions across experience levels.

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating Violin plot for salary distributions...")
    cols = ["ExperienceLevel", "ConvertedCompYearly"]
    for col in cols:
        if col not in df.columns:
            logger.warning(f"Required column '{col}' missing for Violin plot.")
            return False
            
    # Clean data: positive salary values, exclude Unknown experience levels
    df_sal = df[
        (df["ConvertedCompYearly"] > 0) & 
        (df["ConvertedCompYearly"] < 500000) &  # Remove extreme outliers for visual clarity
        (df["ExperienceLevel"] != "Unknown")
    ]
    
    fig = px.violin(
        df_sal,
        x="ExperienceLevel",
        y="ConvertedCompYearly",
        color="ExperienceLevel",
        box=True,  # Overlay box plot inside violin
        points="outliers",  # Show outlier scatter points
        color_discrete_sequence=px.colors.sequential.Agsunset,
        title="Yearly Salary (USD) Distribution by Experience Level"
    )
    
    _apply_premium_layout(
        fig,
        title="Yearly Salary (USD) Distribution by Experience Level",
        xaxis_title="Experience Level",
        yaxis_title="Yearly Compensation (USD)"
    )
    fig.update_layout(showlegend=False)
    
    _save_plotly_figure(fig, "violin_salary_distribution")
    return True


@log_and_handle_errors(default_return=False)
def plot_box_jobsat(df: pd.DataFrame) -> bool:
    """Generates a Box plot comparing Job Satisfaction across Remote Work Types.

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating Box plot for job satisfaction...")
    cols = ["RemoteWorkType", "JobSat"]
    for col in cols:
        if col not in df.columns:
            logger.warning(f"Required column '{col}' missing for Box plot.")
            return False
            
    # Exclude Unknown columns and null job satisfaction values
    df_sat = df[
        (df["RemoteWorkType"] != "Unknown") & 
        (df["JobSat"].notnull())
    ]
    
    fig = px.box(
        df_sat,
        x="RemoteWorkType",
        y="JobSat",
        color="RemoteWorkType",
        color_discrete_sequence=px.colors.qualitative.Prism,
        title="Job Satisfaction (Scaled to 100) by Remote Work Type"
    )
    
    _apply_premium_layout(
        fig,
        title="Job Satisfaction (Scaled to 100) by Remote Work Type",
        xaxis_title="Remote Work Type",
        yaxis_title="Job Satisfaction Score (0 - 100)"
    )
    fig.update_layout(showlegend=False)
    
    _save_plotly_figure(fig, "box_jobsat")
    return True


@log_and_handle_errors(default_return=False)
def plot_bubble_devtype_overview(df: pd.DataFrame) -> bool:
    """Generates a Bubble chart mapping DevType: Experience vs Salary vs Size (Count).

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating Bubble chart for developer type overview...")
    cols = ["DevType", "YearsCode_numeric", "ConvertedCompYearly"]
    for col in cols:
        if col not in df.columns:
            logger.warning(f"Required column '{col}' missing for Bubble chart.")
            return False
            
    # Exclude Missing dev types
    df_filtered = df[(df["DevType"] != "Missing") & (df["DevType"] != "Unknown")]
    
    # Calculate group aggregates
    df_grouped = df_filtered.groupby("DevType").agg(
        AvgExperience=("YearsCode_numeric", "mean"),
        MedianSalary=("ConvertedCompYearly", "median"),
        Count=("ResponseId", "count")
    ).reset_index()
    
    # Filter out roles with tiny counts (e.g. less than 100 respondents) to ensure statistical validity
    df_grouped = df_grouped[df_grouped["Count"] >= 100]
    
    fig = px.scatter(
        df_grouped,
        x="AvgExperience",
        y="MedianSalary",
        size="Count",
        color="DevType",
        hover_name="DevType",
        size_max=60,
        color_discrete_sequence=px.colors.qualitative.Bold,
        title="Developer Roles Overview: Experience, Salary, and Size (Bubble size = Count)"
    )
    
    _apply_premium_layout(
        fig,
        title="Developer Roles Overview: Experience, Salary, and Size (Bubble size = Count)",
        xaxis_title="Average Coding Experience (Years)",
        yaxis_title="Median Yearly Salary (USD)"
    )
    fig.update_layout(legend_title="Developer Roles")
    
    _save_plotly_figure(fig, "bubble_devtype_overview")
    return True


@log_and_handle_errors(default_return=False)
def plot_radar_satisfaction_factors(df: pd.DataFrame) -> bool:
    """Generates a Radar chart (Polar Line) of Job Satisfaction factors (JobSatPoints).

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating Radar chart for satisfaction factors...")
    
    # Identify satisfaction detail columns
    sat_cols = [c for c in df.columns if c.startswith("JobSatPoints_") and not c.endswith("_TEXT")]
    if not sat_cols:
        logger.warning("No JobSatPoints columns found for Radar chart.")
        return False
        
    # Get questions mapping from schema if possible, else use default clean labels
    # We will map the columns to human-readable names for the radar slices
    labels_map = {
        "JobSatPoints_1": "Pay & Benefits",
        "JobSatPoints_4": "Expert Mentors",
        "JobSatPoints_5": "Mentorship Role",
        "JobSatPoints_6": "Specialized Expertise",
        "JobSatPoints_7": "Solving Problems",
        "JobSatPoints_8": "Job Stability",
        "JobSatPoints_9": "Innovation Opportunities",
        "JobSatPoints_10": "New Tech Stack",
        "JobSatPoints_11": "Work-Life Balance",
        "JobSatPoints_13": "Peer Recognition",
        "JobSatPoints_14": "Leadership Recognition",
        "JobSatPoints_15": "Company Culture",
        "JobSatPoints_16": "Growth & Promotion"
    }
    
    # Calculate average scores (JobSatPoints were scaled to 100 during cleaning)
    # The lower the ranking number, the higher the satisfaction priority in SO survey (though here scaled to 100)
    avg_scores = {}
    for col in sat_cols:
        # Check if we have label
        label = labels_map.get(col, col)
        # Drop missing values and calculate mean
        mean_val = df[col].dropna().mean()
        if not pd.isnull(mean_val):
            avg_scores[label] = float(mean_val)
            
    if not avg_scores:
        return False
        
    # Slices for polar coordinates (closing the loop by appending the first item at the end)
    theta = list(avg_scores.keys())
    r = list(avg_scores.values())
    theta.append(theta[0])
    r.append(r[0])
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=r,
        theta=theta,
        fill="toself",
        name="All Developers",
        line=dict(color=COLORS["accent"], width=2),
        fillcolor="rgba(255, 101, 132, 0.2)"
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor=COLORS["grid"],
                linecolor=COLORS["grid"],
                tickfont=dict(color=COLORS["text"], size=10)
            ),
            angularaxis=dict(
                gridcolor=COLORS["grid"],
                linecolor=COLORS["grid"],
                tickfont=dict(color=COLORS["text"], size=11, family="Outfit, sans-serif")
            ),
            bgcolor=COLORS["background"]
        ),
        title={
            'text': "Priorities Driving Job Satisfaction (Average Priority Score / 100)",
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        title_font=dict(size=18, color=COLORS["text"], family="Outfit, Inter, sans-serif"),
        template=DARK_TEMPLATE,
        plot_bgcolor=COLORS["background"],
        paper_bgcolor=COLORS["background"]
    )
    
    _save_plotly_figure(fig, "radar_satisfaction_factors")
    return True


@log_and_handle_errors(default_return=False)
def plot_parallel_categories(df: pd.DataFrame) -> bool:
    """Generates a Parallel Categories plot showing demographics flows.

    EducationGroup -> EmploymentCategory -> SalaryBand.

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating Parallel Categories plot...")
    cols = ["EducationGroup", "EmploymentCategory", "SalaryBand"]
    for col in cols:
        if col not in df.columns:
            logger.warning(f"Required column '{col}' missing for Parallel Categories.")
            return False
            
    # Filter out Unknowns for visual cleanliness
    df_filtered = df[
        (df["EducationGroup"] != "Unknown") & 
        (df["EmploymentCategory"] != "Unknown") & 
        (df["SalaryBand"] != "Unknown / Not Disclosed")
    ].copy()
    
    # Convert category codes to float coloring
    # We will color by TechDiversityScore to show tech diversity flow
    fig = px.parallel_categories(
        df_filtered,
        dimensions=cols,
        color="TechDiversityScore",
        color_continuous_scale=px.colors.sequential.Purpor,
        title="Professional Developer Flows: Education, Employment, and Salary Brackets"
    )
    
    _apply_premium_layout(
        fig,
        title="Professional Developer Flows: Education, Employment, and Salary Brackets"
    )
    
    _save_plotly_figure(fig, "parallel_categories_flow")
    return True


@log_and_handle_errors(default_return=False)
def plot_heatmap_tech_correlation(df: pd.DataFrame) -> bool:
    """Generates a Correlation Heatmap of top 10 Programming Languages.

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating technology correlation heatmap...")
    
    lang_prefix = "LanguageHaveWorkedWith_"
    lang_cols = [c for c in df.columns if c.startswith(lang_prefix)]
    if not lang_cols:
        return False
        
    # Get top 10 languages
    top_langs = df[lang_cols].astype(bool).sum().sort_values(ascending=False).head(10).index.tolist()
    
    # Calculate pairwise correlation matrix
    df_corr = df[top_langs].astype(bool).corr()
    
    # Clean headers for display
    clean_names = [c[len(lang_prefix):] for c in top_langs]
    df_corr.index = clean_names
    df_corr.columns = clean_names
    
    fig = px.imshow(
        df_corr.values,
        x=clean_names,
        y=clean_names,
        color_continuous_scale="RdBu",
        zmin=-1, zmax=1,
        aspect="auto",
        title="Correlation Matrix of Top 10 Programming Languages (Co-usage)"
    )
    
    # Add correlation values inside heatmap cells
    fig.update_traces(
        text=np.round(df_corr.values, 2),
        texttemplate="%{text}",
        hovertemplate="Language A: %{y}<br>Language B: %{x}<br>Correlation: %{z:.2f}<extra></extra>"
    )
    
    _apply_premium_layout(
        fig,
        title="Correlation Matrix of Top 10 Programming Languages (Co-usage)"
    )
    
    _save_plotly_figure(fig, "heatmap_tech_correlation")
    return True


@log_and_handle_errors(default_return=False)
def plot_sankey_ai_sentiment(df: pd.DataFrame) -> bool:
    """Generates a Sankey diagram tracing developer flow: AISelect -> AIAcc (Trust).

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating Sankey diagram for AI sentiment flow...")
    cols = ["AISelect", "AIAcc"]
    for col in cols:
        if col not in df.columns:
            logger.warning(f"Required column '{col}' missing for Sankey diagram.")
            return False
            
    df_filtered = df[(df["AISelect"] != "Missing") & (df["AIAcc"] != "Missing")].copy()
    if df_filtered.empty:
        return False
        
    # Group by pairs
    df_grouped = df_filtered.groupby(["AISelect", "AIAcc"]).size().reset_index(name="Value")
    
    # Get all unique nodes
    nodes_source = df_grouped["AISelect"].unique().tolist()
    nodes_target = df_grouped["AIAcc"].unique().tolist()
    all_nodes = nodes_source + nodes_target
    
    node_indices = {node: idx for idx, node in enumerate(all_nodes)}
    
    # Create sources, targets, and values
    sources = df_grouped["AISelect"].map(node_indices).tolist()
    targets = df_grouped["AIAcc"].map(node_indices).tolist()
    values = df_grouped["Value"].tolist()
    
    # Custom premium node colors
    node_colors = []
    for node in all_nodes:
        if node in nodes_source:
            node_colors.append(COLORS["primary"])  # Vibrant Purple
        else:
            node_colors.append(COLORS.get("accent_teal", "#00F2FE"))  # Vibrant Teal
            
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="white", width=0.5),
            label=all_nodes,
            color=node_colors
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color="rgba(108, 99, 255, 0.25)" # translucent link lines
        )
    )])
    
    _apply_premium_layout(
        fig,
        title="Developer AI Flow: Frequency of AI Usage to Level of Trust in AI outputs"
    )
    
    _save_plotly_figure(fig, "sankey_ai_sentiment")
    return True


@log_and_handle_errors(default_return=False)
def plot_hexbin_salary_vs_exp(df: pd.DataFrame) -> bool:
    """Generates a Hexbin-like 2D Density Heatmap of Salary vs Coding Experience.

    Args:
        df: Processed master survey DataFrame.

    Returns:
        bool: True on success, False otherwise.
    """
    logger.info("Generating 2D Density Heatmap (Hexbin substitute) for Salary vs Experience...")
    
    cols = ["YearsCode_numeric", "ConvertedCompYearly"]
    for col in cols:
        if col not in df.columns:
            logger.warning(f"Required column '{col}' missing for Density Heatmap.")
            return False
            
    # Filter salaries to normal ranges
    df_filtered = df[
        (df["ConvertedCompYearly"] > 0) & 
        (df["ConvertedCompYearly"] < 300000) & 
        (df["YearsCode_numeric"].notnull())
    ]
    
    fig = px.density_heatmap(
        df_filtered,
        x="YearsCode_numeric",
        y="ConvertedCompYearly",
        nbinsx=30,
        nbinsy=30,
        color_continuous_scale="Viridis",
        title="2D Density distribution: Coding Experience vs Yearly Salary (USD)"
    )
    
    _apply_premium_layout(
        fig,
        title="2D Density distribution: Coding Experience vs Yearly Salary (USD)",
        xaxis_title="Coding Experience (Years)",
        yaxis_title="Yearly Salary (USD)"
    )
    
    _save_plotly_figure(fig, "hexbin_salary_vs_exp")
    return True


# ==============================================================================
# Execution Wrapper
# ==============================================================================

@log_and_handle_errors(default_return=False)
def generate_all_visualizations(processed_csv: Path = PROCESSED_DATA_CSV) -> bool:
    """Runs all visualization functions on the processed survey data.

    Args:
        processed_csv: Path to the consolidated processed CSV.

    Returns:
        bool: True if execution succeeded, False otherwise.
    """
    logger.info("Starting visualization pipeline...")
    if not processed_csv.exists():
        logger.error(f"Master processed dataset not found at: {processed_csv}. Aborting plotting.")
        return False
        
    df = pd.read_csv(processed_csv, low_memory=False)
    logger.info(f"Loaded master processed dataset: {df.shape}")

    plot_jobs = [
        plot_lollipop_tech_popularity,
        plot_treemap_ai_agents,
        plot_violin_salary_distribution,
        plot_box_jobsat,
        plot_bubble_devtype_overview,
        plot_heatmap_tech_correlation,
        plot_sankey_ai_sentiment,
        plot_hexbin_salary_vs_exp
    ]

    success_count = 0
    for job in plot_jobs:
        logger.info(f"Executing plot function: {job.__name__}...")
        res = job(df)
        if res:
            success_count += 1
        else:
            logger.warning(f"Plot job {job.__name__} returned False or failed.")

    logger.info(f"Visualization pipeline finished. Successfully generated {success_count}/{len(plot_jobs)} plots.")
    return success_count > 0


if __name__ == "__main__":
    generate_all_visualizations()
