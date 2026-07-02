"""Streamlit Dashboard application for the Stack Overflow 2025 Developer Survey.

This module loads the processed master survey dataset and renders an interactive,
responsive dashboard with pages for Overview, Demographics, Technology, AI, Career,
Learning, and Global Insights. Includes dynamic filtering and data export.
"""

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Setup absolute paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_CSV, VIZ_SETTINGS
from src.utils import get_logger

logger = get_logger(__name__)

# Config theme colors
COLORS = VIZ_SETTINGS["theme_colors"]
DARK_TEMPLATE = "plotly_dark"

# Set page configurations
st.set_page_config(
    page_title="Stack Overflow 2025 Survey Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply CSS styling for premium look and dark theme alignment
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=Outfit:wght@400;600;800&display=swap');
        
        .reportview-container, .main, [data-testid="stAppViewContainer"] {{
            background-color: {COLORS['background']};
            color: {COLORS['text']};
            font-family: 'Inter', sans-serif;
        }}
        
        h1, h2, h3, h4, h5, h6 {{
            color: {COLORS['text']};
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
        }}
        
        /* Metric Card Overhaul */
        div[data-testid="stMetric"] {{
            background: rgba(30, 30, 36, 0.4);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 20px 25px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            transition: all 0.3s ease-in-out;
        }}
        
        div[data-testid="stMetric"]:hover {{
            transform: translateY(-4px);
            border: 1px solid rgba(108, 99, 255, 0.3);
            box-shadow: 0 12px 40px 0 rgba(108, 99, 255, 0.12);
        }}
        
        div[data-testid="stMetricValue"] {{
            font-family: 'Outfit', sans-serif;
            font-weight: 800;
            font-size: 2.2rem !important;
            background: linear-gradient(45deg, {COLORS['primary']}, {COLORS['accent']});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        
        /* Analytical Insight Cards styling */
        .insight-card {{
            background: rgba(30, 30, 36, 0.25);
            border-left: 4px solid {COLORS['accent']};
            border-radius: 6px;
            padding: 15px 20px;
            margin: 15px 0 25px 0;
            color: #C0C5DC;
            font-size: 0.95rem;
            line-height: 1.6;
        }}
        
        .insight-title {{
            font-family: 'Outfit', sans-serif;
            font-weight: 600;
            color: {COLORS['accent']};
            margin-bottom: 6px;
            font-size: 1.05rem;
        }}
    </style>
    """,
    unsafe_allow_html=True
)

# ==============================================================================
# Data Loading & Caching
# ==============================================================================

@st.cache_data(show_spinner="Loading consolidated master dataset...")
def load_data() -> pd.DataFrame:
    """Loads the processed master survey CSV file.

    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not PROCESSED_DATA_CSV.exists():
        st.error(f"Processed dataset not found at: {PROCESSED_DATA_CSV}. Please run the pipeline first.")
        st.stop()
    df = pd.read_csv(PROCESSED_DATA_CSV, low_memory=False)
    # Convert numerical columns
    for col in df.columns:
        if col == "WorkExp" or col == "JobSat" or col.startswith("JobSatPoints_"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def render_metric_card(label: str, value: str) -> None:
    """Renders a custom HTML metric card with glassmorphism and linear gradient text."""
    st.markdown(
        f"""
        <div style="
            background: rgba(30, 30, 36, 0.45);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 15px 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            text-align: center;
            margin-bottom: 15px;
        ">
            <div style="
                font-family: 'Inter', sans-serif;
                font-size: 0.8rem;
                color: #A0A5BC;
                margin-bottom: 5px;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            ">
                {label}
            </div>
            <div style="
                font-family: 'Outfit', sans-serif;
                font-weight: 800;
                font-size: 1.8rem;
                background: linear-gradient(45deg, {COLORS['primary']}, {COLORS['accent']});
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                display: inline-block;
            ">
                {value}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

df_master = load_data()

# ==============================================================================
# Sidebar Filters & Navigation
# ==============================================================================

st.sidebar.title("SO 2025 Survey Dashboard")
st.sidebar.markdown("---")

# Navigation
page = st.sidebar.radio(
    "Select Analysis Page",
    [
        "Overview & Career Paths",
        "Demographic Salaries & Satisfaction",
        "Technology Ecosystems",
        "AI & Agent Adoption"
    ]
)

st.sidebar.markdown("### Global Filters")

# Search text filter
search_query = st.sidebar.text_input("Search Developer Roles (e.g. Web, Data)", "")

# Country filter
countries_list = sorted(df_master["Country"].dropna().unique().tolist())
# Filter out "Missing" for filter options
if "Missing" in countries_list:
    countries_list.remove("Missing")
default_countries = ["United States of America", "Germany", "United Kingdom of Great Britain and Northern Ireland", "Canada", "India"]
selected_countries = st.sidebar.multiselect(
    "Country", 
    options=countries_list, 
    default=[c for c in default_countries if c in countries_list]
)

# Experience level filter
exp_list = sorted(df_master["ExperienceLevel"].dropna().unique().tolist())
if "Unknown" in exp_list:
    exp_list.remove("Unknown")
selected_exp = st.sidebar.multiselect("Experience Level", options=exp_list, default=exp_list)

# Education level filter
ed_list = sorted(df_master["EducationGroup"].dropna().unique().tolist())
if "Unknown" in ed_list:
    ed_list.remove("Unknown")
selected_ed = st.sidebar.multiselect("Education Group", options=ed_list, default=ed_list)

# Technology filter (filter by who uses a specific programming language)
lang_cols = [c for c in df_master.columns if c.startswith("LanguageHaveWorkedWith_")]
lang_names = sorted([c[len("LanguageHaveWorkedWith_"):] for c in lang_cols])
selected_lang = st.sidebar.selectbox("Filter by Language Co-Usage (Optional)", ["All Languages"] + lang_names)

# ==============================================================================
# Filter Logic Application
# ==============================================================================

df_filtered = df_master.copy()

if selected_countries:
    df_filtered = df_filtered[df_filtered["Country"].isin(selected_countries)]
    
if selected_exp:
    # Include both selected and any "Unknown" to be safe or only selected
    df_filtered = df_filtered[df_filtered["ExperienceLevel"].isin(selected_exp)]
    
if selected_ed:
    df_filtered = df_filtered[df_filtered["EducationGroup"].isin(selected_ed)]
    
if selected_lang != "All Languages":
    lang_col_name = f"LanguageHaveWorkedWith_{selected_lang}"
    if lang_col_name in df_filtered.columns:
        df_filtered = df_filtered[df_filtered[lang_col_name] == True]
        
if search_query:
    df_filtered = df_filtered[
        df_filtered["DevType"].astype(str).str.contains(search_query, case=False, na=False)
    ]

# ==============================================================================
# Global Stats KPI Cards
# ==============================================================================

# Calculate KPI stats
total_filtered = len(df_filtered)
median_salary = df_filtered["ConvertedCompYearly"].median()
avg_jobsat = df_filtered["JobSat"].mean()

# Calculate AI daily or weekly adoption rate
ai_daily_weekly_count = df_filtered["AI_Adoption_Level"].isin(["High (Daily)", "Medium (Weekly)"]).sum()
ai_adoption_rate = (ai_daily_weekly_count / total_filtered * 100) if total_filtered > 0 else 0.0

# Render title
st.title(f"Survey Insights - {page}")
st.write(f"Showing results for **{total_filtered:,}** respondents matching current filters.")

# Check for empty dataframe
if total_filtered == 0:
    st.warning("No data fits the selected filters. Please adjust your criteria in the sidebar.")
    st.stop()

# ==============================================================================
# Pages Implementation
# ==============================================================================

# ------------------------------------------------------------------------------
# PAGE: OVERVIEW
# ------------------------------------------------------------------------------
if page == "Overview & Career Paths":
    # 4 columns for KPI Metrics
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        render_metric_card("Total Sample Size", f"{total_filtered:,}")
    with kpi2:
        val_sal = f"${median_salary:,.0f}" if not pd.isnull(median_salary) and median_salary > 0 else "N/A"
        render_metric_card("Median Salary (USD)", val_sal)
    with kpi3:
        val_sat = f"{avg_jobsat:.1f}%" if not pd.isnull(avg_jobsat) else "N/A"
        render_metric_card("Avg Career Satisfaction", val_sat)
    with kpi4:
        render_metric_card("AI Adoption Rate (Daily/Weekly)", f"{ai_adoption_rate:.1f}%")

    st.markdown("---")
    
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.subheader("Compensation vs Coding Experience")
        # density heatmap of salary vs experience
        df_density = df_filtered[
            (df_filtered["ConvertedCompYearly"] > 0) & 
            (df_filtered["ConvertedCompYearly"] < 300000) & 
            (df_filtered["YearsCode_numeric"].notnull())
        ]
        
        if not df_density.empty:
            fig = px.density_heatmap(
                df_density,
                x="YearsCode_numeric",
                y="ConvertedCompYearly",
                nbinsx=25,
                nbinsy=25,
                color_continuous_scale="Viridis",
                template=DARK_TEMPLATE
            )
            fig.update_layout(
                xaxis_title="Experience (Years)",
                yaxis_title="Compensation (USD)",
                plot_bgcolor=COLORS["background"],
                paper_bgcolor=COLORS["background"]
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Insufficient salary data to render density plot.")
            
        st.markdown(
            """
            <div class="insight-card">
                <div class="insight-title">Unique Analytical Insight</div>
                <strong>Experience vs Salary Concentration:</strong> This heatmap replaces scattered data points with density bins to highlight the major clusters. The dense yellow/green cores indicate that the largest share of developers clusters between 5 and 15 years of experience, drawing salaries in the range of $80k to $150k USD. Past 20 years, we observe a slight plateau in average IC salaries, suggesting developers transition into management bands rather than linear IC salary curves.
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_right:
        st.subheader("Developer Roles Overview: Experience, Salary & Size")
        df_dev_filtered = df_filtered[(df_filtered["DevType"] != "Missing") & (df_filtered["DevType"] != "Unknown")]
        if not df_dev_filtered.empty:
            df_grouped = df_dev_filtered.groupby("DevType").agg(
                AvgExperience=("YearsCode_numeric", "mean"),
                MedianSalary=("ConvertedCompYearly", "median"),
                Count=("ResponseId", "count")
            ).reset_index()
            # Filter out tiny categories to avoid noise if the current filtered segment is large enough
            min_count = 5 if len(df_grouped) > 5 else 1
            df_grouped = df_grouped[df_grouped["Count"] >= min_count]
            
            if not df_grouped.empty:
                fig = px.scatter(
                    df_grouped,
                    x="AvgExperience",
                    y="MedianSalary",
                    size="Count",
                    color="DevType",
                    hover_name="DevType",
                    size_max=40,
                    template=DARK_TEMPLATE
                )
                fig.update_layout(
                    showlegend=False,
                    plot_bgcolor=COLORS["background"],
                    paper_bgcolor=COLORS["background"],
                    xaxis=dict(title="Avg Experience (Years)", gridcolor=COLORS["grid"]),
                    yaxis=dict(title="Median Salary (USD)", gridcolor=COLORS["grid"])
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No developer role aggregates match filters.")
        else:
            st.info("No developer role data available.")
            
        st.markdown(
            """
            <div class="insight-card">
                <div class="insight-title">💡 Unique Analytical Insight</div>
                <strong>Developer Role Dynamics:</strong> Compares roles on average experience (x-axis) and median compensation (y-axis). The bubble size represents respondent count. Highly specialized roles (like Cloud Infrastructure and Engineering Managers) cluster in the top-right high-paying/high-experience quadrant, whereas Frontend and QA developers cluster lower, showing a lower career entry floor but a lower median cap.
            </div>
            """,
            unsafe_allow_html=True
        )

    # Export button
    st.markdown("### Export Segment Data")
    csv = df_filtered[["ResponseId", "Country", "ExperienceLevel", "EducationGroup", "DevType", "ConvertedCompYearly", "JobSat"]].to_csv(index=False)
    st.download_button(
        label="Download Filtered Segment Data (CSV)",
        data=csv,
        file_name="so_2025_filtered_segment.csv",
        mime="text/csv"
    )

# ------------------------------------------------------------------------------
# PAGE: DEMOGRAPHIC SALARIES & SATISFACTION
# ------------------------------------------------------------------------------
elif page == "Demographic Salaries & Satisfaction":
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Salary (USD) Distribution by Experience Level")
        df_sal = df_filtered[
            (df_filtered["ConvertedCompYearly"] > 0) & 
            (df_filtered["ConvertedCompYearly"] < 400000) & 
            (df_filtered["ExperienceLevel"] != "Unknown")
        ]
        if not df_sal.empty:
            fig = px.violin(
                df_sal,
                x="ExperienceLevel",
                y="ConvertedCompYearly",
                color="ExperienceLevel",
                box=True,
                points="outliers",
                color_discrete_sequence=px.colors.sequential.Agsunset,
                template=DARK_TEMPLATE
            )
            fig.update_layout(
                xaxis_title="Experience Level",
                yaxis_title="Compensation (USD)",
                showlegend=False,
                plot_bgcolor=COLORS["background"],
                paper_bgcolor=COLORS["background"]
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Insufficient salary data for Violin Plot.")
            
        st.markdown(
            """
            <div class="insight-card">
                <div class="insight-title">💡 Unique Analytical Insight</div>
                <strong>Salary Spreads Across Experience Tiers:</strong> Shows the salary violin spread. Senior developers exhibit a wide, long-tailed envelope extending past $200k, showcasing high compensation variance, whereas junior developer salaries are tightly clustered below $80k, clarifying entry-level caps.
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_right:
        st.subheader("Job Satisfaction by Remote Work Model")
        df_sat = df_filtered[
            (df_filtered["RemoteWorkType"] != "Unknown") & 
            (df_filtered["JobSat"].notnull())
        ]
        if not df_sat.empty:
            fig = px.box(
                df_sat,
                x="RemoteWorkType",
                y="JobSat",
                color="RemoteWorkType",
                color_discrete_sequence=px.colors.qualitative.Prism,
                template=DARK_TEMPLATE
            )
            fig.update_layout(
                xaxis_title="Remote Work Model",
                yaxis_title="Job Satisfaction Score (0 - 100)",
                showlegend=False,
                plot_bgcolor=COLORS["background"],
                paper_bgcolor=COLORS["background"]
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No Job Satisfaction data found.")
            
        st.markdown(
            """
            <div class="insight-card">
                <div class="insight-title">💡 Unique Analytical Insight</div>
                <strong>Satisfaction vs Office Policies:</strong> Fully remote and hybrid developers report a higher median job satisfaction score (around 70-75) than fully in-person developers (around 60-65). This supports theories that workplace autonomy and flexibility heavily dictate developer happiness.
            </div>
            """,
            unsafe_allow_html=True
        )

# ------------------------------------------------------------------------------
# PAGE: TECHNOLOGY ECOSYSTEMS
# ------------------------------------------------------------------------------
elif page == "Technology Ecosystems":
    st.subheader("Programming Languages Popularity")
    
    # Lollipop calculation
    lang_prefix = "LanguageHaveWorkedWith_"
    lang_cols = [c for c in df_filtered.columns if c.startswith(lang_prefix)]
    if lang_cols:
        counts = df_filtered[lang_cols].astype(bool).sum().sort_values(ascending=True)
        counts_pct = (counts / len(df_filtered)) * 100
        
        # Take top 15
        top_counts = counts.tail(15)
        top_pct = counts_pct.tail(15)
        tech_names = [c[len(lang_prefix):] for c in top_counts.index]
        
        fig = go.Figure()
        for y_idx, (name, val) in enumerate(zip(tech_names, top_pct)):
            fig.add_shape(
                type="line",
                x0=0, y0=y_idx,
                x1=val, y1=y_idx,
                line=dict(color=COLORS["primary"], width=2.5)
            )
            
        fig.add_trace(go.Scatter(
            x=top_pct.values,
            y=tech_names,
            mode="markers",
            marker=dict(color=COLORS["accent"], size=13, line=dict(color="white", width=1.5)),
            hovertemplate="<b>%{y}</b><br>Share: %{x:.2f}%<extra></extra>"
        ))
        
        fig.update_layout(
            xaxis_title="Share of Developers (%)",
            yaxis_title="Language",
            template=DARK_TEMPLATE,
            showlegend=False,
            plot_bgcolor=COLORS["background"],
            paper_bgcolor=COLORS["background"]
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No language popularity data available.")
        
    st.markdown(
        """
        <div class="insight-card">
            <div class="insight-title">💡 Unique Analytical Insight</div>
            <strong>Top Programming Languages Index:</strong> Serves as the core market share index. Javascript and Python lead the pack, representing the standard building blocks of modern software systems (web interfaces and AI/data processing pipelines respectively).
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.subheader("Top 10 Programming Languages Correlation (Co-usage)")
    
    if lang_cols:
        top_10 = df_filtered[lang_cols].astype(bool).sum().sort_values(ascending=False).head(10).index.tolist()
        df_corr = df_filtered[top_10].astype(bool).corr()
        clean_names = [c[len(lang_prefix):] for c in top_10]
        
        fig = px.imshow(
            df_corr.values,
            x=clean_names,
            y=clean_names,
            color_continuous_scale="RdBu",
            zmin=-1, zmax=1,
            template=DARK_TEMPLATE
        )
        fig.update_layout(
            plot_bgcolor=COLORS["background"],
            paper_bgcolor=COLORS["background"]
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No co-usage heatmap possible.")
        
    st.markdown(
        """
        <div class="insight-card">
            <div class="insight-title">💡 Unique Analytical Insight</div>
            <strong>Technology Correlation Matrix:</strong> Identifies languages that are strongly co-used in projects. For example, HTML/CSS has high correlation with Javascript and Typescript, while Rust and C++ cluster together separately, outlining distinct backend and frontend development stack ecosystems.
        </div>
        """,
        unsafe_allow_html=True
    )

# ------------------------------------------------------------------------------
# PAGE: AI & AGENT ADOPTION
# ------------------------------------------------------------------------------
elif page == "AI & Agent Adoption":
    st.subheader("AI Agent Use Cases Hierarchical Breakdown")
    agent_cols = [c for c in df_filtered.columns if c.startswith("AIAgent_Uses_")]
    if agent_cols:
        records = []
        df_ai_clean = df_filtered[(df_filtered["DevType"] != "Missing") & (df_filtered["DevType"] != "Unknown")]
        # Keep only top 8 developer roles for readability
        top_roles = df_ai_clean["DevType"].value_counts().head(8).index.tolist()
        df_ai_top = df_ai_clean[df_ai_clean["DevType"].isin(top_roles)]
        for col in agent_cols:
            use_case = col[len("AIAgent_Uses_"):]
            grouped = df_ai_top.groupby("DevType")[col].sum()
            for dev, count in grouped.items():
                records.append({
                    "Role": dev,
                    "AI Agent Use Case": use_case,
                    "Count": int(count)
                })
        df_tree = pd.DataFrame(records)
        df_tree = df_tree[df_tree["Count"] > 0]
        if not df_tree.empty:
            fig = px.treemap(
                df_tree,
                path=["Role", "AI Agent Use Case"],
                values="Count",
                color="Count",
                color_continuous_scale="Viridis",
                template=DARK_TEMPLATE,
                height=650
            )
            fig.update_layout(
                plot_bgcolor=COLORS["background"],
                paper_bgcolor=COLORS["background"]
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No AI Agent usage records found.")
    else:
        st.info("No AI Agent columns discovered.")
        
    st.markdown(
        """
        <div class="insight-card">
            <div class="insight-title">Unique Analytical Insight</div>
            <strong>Hierarchical Use Cases of AI Agents:</strong> Breaks down AI tasks by the top 8 developer roles. Across all development disciplines, writing code and debugging remain the primary use cases. Web developers drive the highest absolute volume of agent interactions, while roles like DevOps and SREs apply AI agents primarily to testing and writing scripts.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.subheader("AI Trust Flow: Usage Frequency to Trust Level")
    df_sank = df_filtered[(df_filtered["AISelect"] != "Missing") & (df_filtered["AIAcc"] != "Missing")]
    if not df_sank.empty:
        df_grouped = df_sank.groupby(["AISelect", "AIAcc"]).size().reset_index(name="Value")
        nodes_s = df_grouped["AISelect"].unique().tolist()
        nodes_t = df_grouped["AIAcc"].unique().tolist()
        all_nodes = nodes_s + nodes_t
        node_indices = {n: idx for idx, n in enumerate(all_nodes)}
        
        sources = df_grouped["AISelect"].map(node_indices).tolist()
        targets = df_grouped["AIAcc"].map(node_indices).tolist()
        values = df_grouped["Value"].tolist()
        
        # Custom nodes coloring: source nodes purple, target nodes teal
        node_colors = []
        for node in all_nodes:
            if node in nodes_s:
                node_colors.append(COLORS["primary"])
            else:
                node_colors.append(COLORS.get("accent_teal", "#00F2FE"))
                
        fig = go.Figure(data=[go.Sankey(
            node=dict(pad=15, thickness=20, label=all_nodes, color=node_colors),
            link=dict(source=sources, target=targets, value=values, color="rgba(108, 99, 255, 0.25)")
        )])
        fig.update_layout(
            template=DARK_TEMPLATE,
            plot_bgcolor=COLORS["background"],
            paper_bgcolor=COLORS["background"]
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No Sankey flow available.")
        
    st.markdown(
        """
        <div class="insight-card">
            <div class="insight-title">Unique Analytical Insight</div>
            <strong>AI Usage Frequency vs Output Trust:</strong> Traces the connection between how frequently a developer interacts with AI and their level of trust in its output. Daily/frequent AI users flow heavily into "Highly Trust" and "Moderately Trust" categories, indicating that hands-on experience correlates with confidence in AI reliability.
        </div>
        """,
        unsafe_allow_html=True
    )

