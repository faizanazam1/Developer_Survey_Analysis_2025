# Stack Overflow 2025 Developer Survey Analysis

An end-to-end data analytics pipeline and interactive Streamlit dashboard that processes and visualizes the Stack Overflow 2025 Developer Survey dataset. The project takes 49,000+ raw survey responses through cleaning, transformation, feature engineering, and analysis stages, producing 8 interactive visualizations and a live dashboard.

## Project Overview

This project analyzes developer survey responses to uncover patterns in:

- Technology adoption and programming language popularity
- Salary distributions across experience levels and roles
- AI tool usage, trust levels, and agent adoption
- Job satisfaction and its relationship to remote work
- Developer role demographics and career paths

## Features

The dashboard provides interactive graphs where users can hover over a certain point to view exact values.

<img width="1915" height="895" alt="Image" src="https://github.com/user-attachments/assets/50e995b0-3e80-45d5-9287-96bb414f27e7" />

The figures display valuable information regarding developers and relates their fields, salaries, work experience as well as correlation between tech stacks.

<img width="1527" height="792" alt="Image" src="https://github.com/user-attachments/assets/21cfcf5a-dd6f-4043-91c0-1aa4c2d612d8" />

The sidebar allows users to apply filters of their choice and watch the graphs change dynamically based on chosen filters (country,experience,field etc.).

<img width="360" height="597" alt="Image" src="https://github.com/user-attachments/assets/be0f3930-c473-4251-87b1-30af7845d0e4" />

## Technology Stack

- Python 3.10-3.12 (higher versions may run into issues)
- Pandas and NumPy for data processing
- Plotly for interactive visualizations (HTML and PNG via Kaleido)
- Matplotlib for EDA charts (missing values heatmap)
- Streamlit for the interactive web dashboard
- Pytest for unit testing (33 tests)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/faizanazam1/Developer_Survey_Analysis_2025.git
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # Linux/Mac
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dependencies

```
kaleido==0.1.0.post1
matplotlib==3.8.4
numpy==1.26.4
pandas==2.2.2
plotly==5.22.0
pytest==8.2.1
streamlit==1.35.0
```

## Running the Pipeline

The `main.py` file is the central entry point. It can run the full pipeline or individual stages.

Run everything (stages 1 through 7):
```bash
python main.py
```

Run a specific stage:
```bash
python main.py --stage divide       # Stage 1: Split raw data into domain groups
python main.py --stage explore      # Stage 2: Exploratory data analysis
python main.py --stage clean        # Stage 3: Clean the divided datasets
python main.py --stage transform    # Stage 4: Encode multi-select columns
python main.py --stage features     # Stage 5: Engineer features and merge tables
python main.py --stage analyze      # Stage 6: Compute analytical aggregates
python main.py --stage visualize    # Stage 7: Generate Plotly charts
python main.py --stage dashboard    # Stage 8: Launch Streamlit dashboard
```

## Launching the Dashboard

```bash
streamlit run src/dashboard.py
```

The dashboard opens at `http://localhost:8501` with sidebar filters for country, experience level, education, and programming language.

## Dashboard Pages

The dashboard has 4 pages, each with interactive filters:

1. **Overview and Career Paths**: KPI summary cards (sample size, median salary, satisfaction, AI adoption rate), a salary vs experience density heatmap, and a developer roles bubble chart comparing experience, salary, and headcount.

2. **Demographic Salaries and Satisfaction**: Violin plot of salary distributions by experience level, and a box plot of job satisfaction scores by remote work model.

3. **Technology Ecosystems**: Lollipop chart showing the top 15 programming languages by adoption share, and a correlation heatmap showing language co-usage patterns.

4. **AI and Agent Adoption**: A treemap breaking down AI agent use cases across the top 8 developer roles, and a Sankey diagram tracing how AI usage frequency connects to trust levels.

## Running Tests

```bash
pytest
```

All 33 unit tests cover data cleaning, transformation, feature engineering, configuration, and utility functions.

## Note

Both the pre-processed and post-processed datasets are too large to be pushed on github due to their enormous size so the project files do not contain these.
The original, unprocessed dataset.csv files need to be present in the data/raw/ directory for main.py to work, these can be downloaded from: 
[Stack Overflow Survey Dataset 2025](https://www.kaggle.com/datasets/edoardogalli/stack-overflow-annual-developer-survey-2025?select=survey_results_public.csv)
( A txt file with the above link is present in that directory in case users miss this ).

The final project directories' structure is retained for clarity ( main.py will generate and populate them even if they are not present).
Make sure to run main.py before running the dashboard.
