"""Train classification and regression models for IPL analytics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.utils import (
    CLASSIFICATION_METRICS_PATH,
    IMAGES_DIR,
    MATCH_FEATURES_PATH,
    MODEL_PATH,
    PLAYER_FEATURES_PATH,
    REGRESSION_METRICS_PATH,
    PROJECT_REPORT_PATH,
    LOGGER,
    ensure_directories,
    read_csv,
    save_dataframe,
    save_model,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:  # pragma: no cover - depends on local environment
    XGBClassifier = None
    XGBRegressor = None


@dataclass
class ModelTrainer:
    """Train, compare, and persist model pipelines."""

    random_state: int = 42

    def _preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        categorical = X.select_dtypes(include="object").columns.tolist()
        numeric = X.select_dtypes(exclude="object").columns.tolist()
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ]
        )

    def train_classification(self, match_features: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
        """Train match-winner classification models."""
        target = "team1_won"
        X = match_features.drop(columns=[target, "match_id"], errors="ignore")
        y = match_features[target].astype(int)
        stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=stratify
        )

        models: dict[str, Any] = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=self.random_state, max_depth=8),
            "Random Forest": RandomForestClassifier(
                n_estimators=250, random_state=self.random_state, min_samples_leaf=2
            ),
        }
        if XGBClassifier is not None:
            models["XGBoost"] = XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=self.random_state,
            )
        else:
            LOGGER.warning("XGBoost is not installed. Install xgboost to train XGBoost models.")

        results = []
        fitted = {}
        for name, estimator in models.items():
            pipeline = Pipeline([("preprocessor", self._preprocessor(X_train)), ("model", estimator)])
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            probabilities = (
                pipeline.predict_proba(X_test)[:, 1]
                if hasattr(pipeline.named_steps["model"], "predict_proba")
                else predictions
            )
            metrics = {
                "model": name,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1_score": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities) if y_test.nunique() > 1 else 0.0,
            }
            results.append(metrics)
            fitted[name] = pipeline

        metrics_df = pd.DataFrame(results).sort_values(["f1_score", "roc_auc"], ascending=False)
        best_name = metrics_df.iloc[0]["model"]
        return {"name": best_name, "pipeline": fitted[best_name], "features": X.columns.tolist()}, metrics_df

    def train_regression(self, player_features: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
        """Train player performance regression models."""
        target = "performance_score"
        X = player_features.drop(columns=[target, "match_id"], errors="ignore")
        y = player_features[target].astype(float)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )

        models: dict[str, Any] = {
            "Linear Regression": LinearRegression(),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=250, random_state=self.random_state, min_samples_leaf=2
            ),
        }
        if XGBRegressor is not None:
            models["XGBoost Regressor"] = XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=self.random_state,
            )
        else:
            LOGGER.warning("XGBoost is not installed. Install xgboost to train XGBoost regressors.")

        results = []
        fitted = {}
        for name, estimator in models.items():
            pipeline = Pipeline([("preprocessor", self._preprocessor(X_train)), ("model", estimator)])
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            metrics = {
                "model": name,
                "mae": mean_absolute_error(y_test, predictions),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
                "r2": r2_score(y_test, predictions),
            }
            results.append(metrics)
            fitted[name] = pipeline

        metrics_df = pd.DataFrame(results).sort_values(["r2", "rmse"], ascending=[False, True])
        best_name = metrics_df.iloc[0]["model"]
        return {"name": best_name, "pipeline": fitted[best_name], "features": X.columns.tolist()}, metrics_df

    def save_feature_importance(self, model_bundle: dict[str, Any]) -> None:
        """Save feature importance chart for tree-based best models when available."""
        for task_name in ["classification", "regression"]:
            task = model_bundle.get(task_name, {})
            pipeline = task.get("pipeline")
            if pipeline is None:
                continue
            estimator = pipeline.named_steps["model"]
            if not hasattr(estimator, "feature_importances_"):
                continue
            names = pipeline.named_steps["preprocessor"].get_feature_names_out()
            importance = pd.Series(estimator.feature_importances_, index=names)
            top = importance.sort_values(ascending=False).head(20)
            plt.figure(figsize=(11, 7))
            sns.barplot(x=top.values, y=top.index)
            plt.title(f"{task_name.title()} Feature Importance")
            plt.xlabel("Importance")
            plt.ylabel("")
            plt.tight_layout()
            plt.savefig(IMAGES_DIR / f"{task_name}_feature_importance.png", dpi=160)
            plt.close()

    def write_report(
        self,
        classification_metrics: pd.DataFrame,
        regression_metrics: pd.DataFrame,
        model_bundle: dict[str, Any],
    ) -> None:
        """Generate a markdown project report."""
        classification_table = self._markdown_table(classification_metrics)
        regression_table = self._markdown_table(regression_metrics)
        report = f"""# AI-Powered Sports Performance Analysis and Match Prediction System

## Executive Summary
This project analyzes IPL cricket data to discover team and player performance patterns, predict match outcomes, and estimate player performance scores. The system uses reusable Python modules, machine learning pipelines, saved visualizations, and a Streamlit dashboard.

## Best Models
- Match winner classification: **{model_bundle['classification']['name']}**
- Player performance regression: **{model_bundle['regression']['name']}**

## Classification Results
{classification_table}

## Regression Results
{regression_table}

## Resume Project Description
- Built an end-to-end sports analytics platform using Python, Pandas, Scikit-Learn, XGBoost, and Streamlit to analyze IPL match and player performance data.
- Engineered historical team strength, toss impact, venue, batting, bowling, and consistency features for predictive analytics.
- Trained and compared classification and regression models using Accuracy, Precision, Recall, F1 Score, ROC-AUC, MAE, RMSE, and R2.
- Developed an interactive dashboard with visual analytics, prediction forms, natural-language AI insights, and downloadable results.

## ATS Keywords
Data Science, Machine Learning, Predictive Analytics, Sports Analytics, Streamlit, Python, XGBoost, Data Visualization, Feature Engineering
"""
        PROJECT_REPORT_PATH.write_text(report, encoding="utf-8")

    @staticmethod
    def _markdown_table(df: pd.DataFrame) -> str:
        """Create a GitHub-friendly markdown table without optional dependencies."""
        headers = "| " + " | ".join(df.columns) + " |"
        separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
        rows = []
        for _, row in df.iterrows():
            values = []
            for value in row:
                if isinstance(value, float):
                    values.append(f"{value:.4f}")
                else:
                    values.append(str(value))
            rows.append("| " + " | ".join(values) + " |")
        return "\n".join([headers, separator] + rows)

    def run(self) -> dict[str, Any]:
        """Train all models, save metrics, and persist the best model bundle."""
        ensure_directories()
        match_features = read_csv(MATCH_FEATURES_PATH)
        player_features = read_csv(PLAYER_FEATURES_PATH)
        classification_model, classification_metrics = self.train_classification(match_features)
        regression_model, regression_metrics = self.train_regression(player_features)
        model_bundle = {
            "classification": classification_model,
            "regression": regression_model,
            "metadata": {
                "classification_target": "team1_won",
                "regression_target": "performance_score",
            },
        }
        save_dataframe(classification_metrics, CLASSIFICATION_METRICS_PATH)
        save_dataframe(regression_metrics, REGRESSION_METRICS_PATH)
        save_model(model_bundle, MODEL_PATH)
        self.save_feature_importance(model_bundle)
        self.write_report(classification_metrics, regression_metrics, model_bundle)
        return model_bundle


if __name__ == "__main__":
    ModelTrainer().run()
