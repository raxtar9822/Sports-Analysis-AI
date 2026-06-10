"""Data loading, cleaning, and EDA plot generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils import (
    CLEAN_DELIVERIES_PATH,
    CLEAN_MATCHES_PATH,
    IMAGES_DIR,
    RAW_DELIVERIES_PATH,
    RAW_MATCHES_PATH,
    ensure_directories,
    read_csv,
    save_dataframe,
    validate_raw_data,
)


TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}


@dataclass
class SportsDataPreprocessor:
    """Prepare IPL match and ball-by-ball data for analysis."""

    matches_path: Path = RAW_MATCHES_PATH
    deliveries_path: Path = RAW_DELIVERIES_PATH

    def load_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load raw IPL matches and deliveries files."""
        validate_raw_data([self.matches_path, self.deliveries_path])
        return read_csv(self.matches_path), read_csv(self.deliveries_path)

    def clean_matches(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Clean match-level records."""
        df = matches.copy()
        df.columns = df.columns.str.strip().str.lower()
        rename_map = {"id": "match_id", "date": "match_date"}
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        df = df.drop_duplicates()

        for col in ["team1", "team2", "winner", "toss_winner"]:
            if col in df.columns:
                df[col] = df[col].replace(TEAM_NAME_MAP)

        if "match_date" in df.columns:
            df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
            df["season"] = df.get("season", df["match_date"].dt.year)
        elif "season" not in df.columns:
            df["season"] = 0

        for col in ["city", "venue", "player_of_match", "toss_decision", "winner"]:
            if col in df.columns:
                df[col] = df[col].fillna("Unknown")

        numeric_cols = df.select_dtypes(include="number").columns
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].median())
        return df

    def clean_deliveries(self, deliveries: pd.DataFrame) -> pd.DataFrame:
        """Clean ball-by-ball delivery data."""
        df = deliveries.copy()
        df.columns = df.columns.str.strip().str.lower()
        df = df.rename(columns={"match_id": "match_id", "id": "match_id"})
        df = df.drop_duplicates()

        for col in ["batting_team", "bowling_team"]:
            if col in df.columns:
                df[col] = df[col].replace(TEAM_NAME_MAP)

        categorical_cols = df.select_dtypes(include="object").columns
        df[categorical_cols] = df[categorical_cols].fillna("None")
        numeric_cols = df.select_dtypes(include="number").columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        return df

    def detect_outliers(self, df: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
        """Flag rows outside 1.5 IQR bounds for selected columns."""
        output = df.copy()
        for col in numeric_columns:
            if col not in output.columns:
                continue
            q1 = output[col].quantile(0.25)
            q3 = output[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            output[f"{col}_outlier"] = ~output[col].between(lower, upper)
        return output

    def create_eda_plots(self, matches: pd.DataFrame, deliveries: pd.DataFrame) -> None:
        """Create portfolio-ready exploratory visualizations."""
        sns.set_theme(style="whitegrid")
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)

        if "winner" in matches.columns:
            winner_counts = matches["winner"].value_counts().head(12)
            self._barplot(winner_counts, "Top IPL Match Winners", "Wins", "team_win_counts.png")

        if {"season", "match_id"}.issubset(matches.columns):
            seasonal = matches.groupby("season")["match_id"].count()
            self._lineplot(seasonal, "Matches Played by Season", "Matches", "seasonal_trends.png")

        if {"toss_winner", "winner"}.issubset(matches.columns):
            toss = matches.assign(toss_match_win=matches["toss_winner"] == matches["winner"])
            toss_rate = toss.groupby("season")["toss_match_win"].mean()
            self._lineplot(toss_rate, "Toss Winner Match Win Rate", "Win Rate", "toss_impact.png")

        run_col = "total_runs" if "total_runs" in deliveries.columns else "runs_off_bat"
        if run_col in deliveries.columns:
            plt.figure(figsize=(10, 6))
            sns.histplot(deliveries[run_col], bins=20, kde=False)
            plt.title("Delivery Run Distribution")
            plt.tight_layout()
            plt.savefig(IMAGES_DIR / "run_distribution_histogram.png", dpi=160)
            plt.close()

            plt.figure(figsize=(10, 6))
            sns.boxplot(x=deliveries[run_col])
            plt.title("Delivery Run Outlier View")
            plt.tight_layout()
            plt.savefig(IMAGES_DIR / "run_distribution_boxplot.png", dpi=160)
            plt.close()

        numeric = deliveries.select_dtypes(include="number")
        if len(numeric.columns) >= 2:
            plt.figure(figsize=(11, 8))
            sns.heatmap(numeric.corr(numeric_only=True), cmap="vlag", center=0)
            plt.title("Delivery Feature Correlation Heatmap")
            plt.tight_layout()
            plt.savefig(IMAGES_DIR / "correlation_heatmap.png", dpi=160)
            plt.close()

        if {"batter", "batsman"}.intersection(deliveries.columns):
            batter_col = "batter" if "batter" in deliveries.columns else "batsman"
            player_runs = deliveries.groupby(batter_col)[run_col].sum().sort_values(ascending=False).head(15)
            self._barplot(player_runs, "Top Run Scorers", "Runs", "player_performance.png")

        if {"venue", "winner"}.issubset(matches.columns):
            venue_wins = matches.groupby(["venue", "winner"]).size().groupby("venue").max().head(15)
            self._barplot(venue_wins, "Venue Dominance Snapshot", "Wins by Top Team", "venue_analysis.png")

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Execute preprocessing and save cleaned data."""
        ensure_directories()
        matches, deliveries = self.load_data()
        clean_matches = self.clean_matches(matches)
        clean_deliveries = self.clean_deliveries(deliveries)
        run_col = "total_runs" if "total_runs" in clean_deliveries.columns else "runs_off_bat"
        clean_deliveries = self.detect_outliers(clean_deliveries, [run_col])
        self.create_eda_plots(clean_matches, clean_deliveries)
        save_dataframe(clean_matches, CLEAN_MATCHES_PATH)
        save_dataframe(clean_deliveries, CLEAN_DELIVERIES_PATH)
        return clean_matches, clean_deliveries

    @staticmethod
    def _barplot(series: pd.Series, title: str, ylabel: str, filename: str) -> None:
        plt.figure(figsize=(12, 7))
        sns.barplot(x=series.values, y=series.index, orient="h")
        plt.title(title)
        plt.xlabel(ylabel)
        plt.ylabel("")
        plt.tight_layout()
        plt.savefig(IMAGES_DIR / filename, dpi=160)
        plt.close()

    @staticmethod
    def _lineplot(series: pd.Series, title: str, ylabel: str, filename: str) -> None:
        plt.figure(figsize=(11, 6))
        sns.lineplot(x=series.index, y=series.values, marker="o")
        plt.title(title)
        plt.xlabel("Season")
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(IMAGES_DIR / filename, dpi=160)
        plt.close()


if __name__ == "__main__":
    SportsDataPreprocessor().run()

