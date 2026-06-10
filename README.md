# AI-Powered Sports Performance Analysis and Match Prediction System

## Contents
- Project Overview
- Problem Statement
- Objectives
- Dataset Description
- Methodology
- EDA Findings
- Model Results
- Streamlit Dashboard
- Installation
- Usage
- Resume Content
- Future Scope

## Project Overview
This is an end-to-end sports analytics and machine learning project focused on IPL cricket data. It analyzes team and player performance patterns, generates visual insights, predicts match winners, estimates player performance scores, and presents results in a Streamlit dashboard.

## Problem Statement
Sports teams, analysts, and fans need reliable ways to understand performance patterns and forecast outcomes. Raw match and ball-by-ball data is rich but difficult to interpret without cleaning, feature engineering, modeling, and visual storytelling.

## Objectives
- Clean and prepare IPL match and delivery data.
- Perform exploratory data analysis on teams, players, seasons, toss decisions, venues, and scoring behavior.
- Train classification models to predict whether Team 1 wins a match.
- Train regression models to predict player performance score.
- Compare models and save the best production-ready model bundle.
- Build an interactive dashboard with analytics, predictions, and AI-style insights.

## Dataset Description
Primary dataset: [IPL Complete Dataset 2008-2024 on Kaggle](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020).

Expected raw files:
- `data/raw/matches.csv`
- `data/raw/deliveries.csv`

Download with the Kaggle API:

```bash
kaggle datasets download -d patrickb1912/ipl-complete-dataset-20082020 -p data/raw --unzip
```

If the downloaded filenames differ, rename them to `matches.csv` and `deliveries.csv`.

## Methodology
The project follows a modular pipeline:

1. `src/data_preprocessing.py` loads raw data, standardizes team names, handles missing values, removes duplicates, flags outliers, and creates EDA plots.
2. `src/feature_engineering.py` creates match-level classification features and player-level regression features.
3. `src/train_model.py` trains and compares Logistic Regression, Decision Tree, Random Forest, XGBoost, Linear Regression, Random Forest Regressor, and XGBoost Regressor.
4. `src/predict.py` exposes reusable prediction functions.
5. `src/insights.py` generates natural-language performance insights.
6. `app/streamlit_app.py` delivers the dashboard.

## EDA Findings
The pipeline saves charts in `images/`, including:
- Team win counts
- Seasonal match trends
- Toss impact
- Run distribution histogram
- Run outlier boxplot
- Correlation heatmap
- Player performance chart
- Venue analysis
- Feature importance charts

## Model Results
After training, model comparison files are saved to:
- `reports/classification_metrics.csv`
- `reports/regression_metrics.csv`
- `reports/project_report.md`

The best model bundle is saved to:

```text
models/best_model.pkl
```

## Streamlit Dashboard
Dashboard sections:
- Dataset Overview
- Team Analytics
- Player Analytics
- Match Outcome Prediction
- Player Performance Prediction
- Visual Analytics
- AI Insights

Screenshot placeholders can be added to this section after running the app:

```text
images/dashboard_overview.png
images/dashboard_prediction.png
```

## Installation
Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
Run the complete pipeline after placing Kaggle files in `data/raw`:

```bash
python main.py --preprocess --features --train
```

For a local smoke test without Kaggle data:

```bash
python main.py --create-sample --all
```

Launch the dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Repository Structure
```text
Sports-Analysis-AI/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Training.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict.py
│   ├── insights.py
│   ├── sample_data.py
│   └── utils.py
├── models/
├── app/
│   └── streamlit_app.py
├── reports/
│   └── project_report.md
├── images/
├── requirements.txt
├── README.md
└── main.py
```

## Resume Project Description
- Built an end-to-end sports analytics platform using Python, Pandas, Scikit-Learn, XGBoost, and Streamlit to analyze IPL match and player performance data.
- Engineered historical team strength, toss impact, venue, batting, bowling, and consistency features for predictive analytics.
- Trained and compared classification and regression models using Accuracy, Precision, Recall, F1 Score, ROC-AUC, MAE, RMSE, and R2.
- Developed an interactive dashboard with visual analytics, prediction forms, natural-language AI insights, and downloadable results.

## ATS Keywords
Data Science, Machine Learning, Predictive Analytics, Sports Analytics, Streamlit, Python, XGBoost, Data Visualization, Feature Engineering

## Future Scope
- Add live match data ingestion.
- Add player role-specific models.
- Include team squad strength and auction price features.
- Deploy the dashboard to Streamlit Community Cloud.
- Add experiment tracking and model monitoring.

