"""Streamlit dashboard for IPL sports analytics and predictions."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.insights import InsightsEngine
from src.predict import SportsPredictor
from src.utils import (
    CLASSIFICATION_METRICS_PATH,
    MATCH_FEATURES_PATH,
    PLAYER_FEATURES_PATH,
    REGRESSION_METRICS_PATH,
)


st.set_page_config(page_title="Sports Analysis AI", page_icon="SA", layout="wide")


@st.cache_data
def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed data for dashboard views."""
    return pd.read_csv(MATCH_FEATURES_PATH), pd.read_csv(PLAYER_FEATURES_PATH)


def require_processed_data() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Show setup guidance when data is unavailable."""
    if not MATCH_FEATURES_PATH.exists() or not PLAYER_FEATURES_PATH.exists():
        st.title("AI-Powered Sports Performance Analysis")
        st.info("Run the pipeline first: `python main.py --preprocess --features --train`.")
        st.code(
            "kaggle datasets download -d patrickb1912/ipl-complete-dataset-20082020 -p data/raw --unzip",
            language="bash",
        )
        st.stop()
    return load_processed_data()


match_df, player_df = require_processed_data()

st.title("AI-Powered Sports Performance Analysis and Match Prediction System")

with st.sidebar:
    st.header("Filters")
    seasons = sorted(match_df["season"].dropna().unique().tolist())
    selected_seasons = st.multiselect("Season", seasons, default=seasons[-3:] if len(seasons) >= 3 else seasons)
    teams = sorted(set(match_df["team1"]).union(set(match_df["team2"])))
    selected_team = st.selectbox("Team", ["All Teams"] + teams)

filtered_matches = match_df[match_df["season"].isin(selected_seasons)] if selected_seasons else match_df
if selected_team != "All Teams":
    filtered_matches = filtered_matches[
        (filtered_matches["team1"] == selected_team) | (filtered_matches["team2"] == selected_team)
    ]

tab_overview, tab_team, tab_player, tab_match, tab_perf, tab_visual, tab_insights = st.tabs(
    [
        "Dataset Overview",
        "Team Analytics",
        "Player Analytics",
        "Match Outcome Prediction",
        "Player Performance Prediction",
        "Visual Analytics",
        "AI Insights",
    ]
)

with tab_overview:
    c1, c2, c3 = st.columns(3)
    c1.metric("Matches", f"{len(filtered_matches):,}")
    c2.metric("Players", f"{player_df['player'].nunique():,}")
    c3.metric("Teams", f"{len(teams):,}")
    st.dataframe(filtered_matches.head(100), use_container_width=True)
    st.download_button(
        "Download filtered matches",
        filtered_matches.to_csv(index=False),
        "filtered_matches.csv",
        "text/csv",
    )

with tab_team:
    wins = filtered_matches.assign(winner_team=filtered_matches.apply(
        lambda row: row["team1"] if row["team1_won"] == 1 else row["team2"], axis=1
    ))
    win_counts = wins["winner_team"].value_counts().reset_index()
    win_counts.columns = ["team", "wins"]
    st.subheader("Team Wins")
    st.bar_chart(win_counts.set_index("team")["wins"])
    st.subheader("Historical Team Strength Before Matches")
    st.scatter_chart(
        filtered_matches,
        x="team1_historical_win_rate",
        y="team2_historical_win_rate",
        color=None,
    )

with tab_player:
    player_summary = (
        player_df.groupby("player")
        .agg(
            matches=("match_id", "nunique"),
            average_score=("performance_score", "mean"),
            runs=("runs", "sum"),
            wickets=("wickets", "sum"),
            consistency=("performance_score", "std"),
        )
        .reset_index()
        .sort_values("average_score", ascending=False)
    )
    st.dataframe(player_summary.head(50), use_container_width=True)
    st.subheader("Top Player Performance Scores")
    st.bar_chart(player_summary.head(20).set_index("player")["average_score"])

with tab_match:
    try:
        predictor = SportsPredictor()
        c1, c2 = st.columns(2)
        team1 = c1.selectbox("Team 1", teams)
        team2 = c2.selectbox("Team 2", [team for team in teams if team != team1])
        venue = st.selectbox("Venue", sorted(match_df["venue"].dropna().unique()))
        toss_winner = st.selectbox("Toss Winner", [team1, team2])
        toss_decision = st.selectbox("Toss Decision", ["bat", "field"])
        first_score = st.number_input("First Innings Score", min_value=0, max_value=300, value=165)
        season = st.number_input("Season", min_value=2008, max_value=2030, value=int(match_df["season"].max()))
        if st.button("Predict Match Winner"):
            result = predictor.predict_match_winner(
                {
                    "season": season,
                    "team1": team1,
                    "team2": team2,
                    "venue": venue,
                    "city": "Unknown",
                    "toss_winner": toss_winner,
                    "toss_decision": toss_decision,
                    "first_innings_score": first_score,
                    "team1_historical_win_rate": 0.5,
                    "team2_historical_win_rate": 0.5,
                    "win_rate_diff": 0.0,
                    "toss_winner_is_team1": int(toss_winner == team1),
                    "toss_decision_bat": int(toss_decision == "bat"),
                }
            )
            st.success(f"Predicted winner: {result['predicted_winner']} using {result['model']}")
            st.progress(result["team1_win_probability"], text=f"{team1} win probability")
    except FileNotFoundError as exc:
        st.warning(str(exc))

with tab_perf:
    try:
        predictor = SportsPredictor()
        player = st.selectbox("Player", sorted(player_df["player"].unique()))
        runs = st.number_input("Runs", min_value=0, max_value=250, value=35)
        balls = st.number_input("Balls Faced", min_value=1, max_value=150, value=24)
        wickets = st.number_input("Wickets", min_value=0, max_value=10, value=1)
        economy = st.number_input("Economy", min_value=0.0, max_value=30.0, value=8.0)
        if st.button("Predict Player Score"):
            strike_rate = (runs * 100) / balls
            result = predictor.predict_player_performance(
                {
                    "season": int(match_df["season"].max()),
                    "player": player,
                    "runs": runs,
                    "balls": balls,
                    "boundaries": max(runs // 10, 0),
                    "strike_rate": strike_rate,
                    "dismissed": 1,
                    "balls_bowled": 24,
                    "runs_conceded": economy * 4,
                    "wickets": wickets,
                    "economy": economy,
                }
            )
            st.success(f"Predicted performance score: {result['predicted_performance_score']:.1f}")
    except FileNotFoundError as exc:
        st.warning(str(exc))

with tab_visual:
    st.subheader("Player Performance Distribution")
    st.bar_chart(player_df["performance_score"].value_counts(bins=20).sort_index())
    st.subheader("Performance Score Summary")
    st.dataframe(player_df["performance_score"].describe().to_frame("value"), use_container_width=True)
    if CLASSIFICATION_METRICS_PATH.exists():
        st.subheader("Classification Model Comparison")
        st.dataframe(pd.read_csv(CLASSIFICATION_METRICS_PATH), use_container_width=True)
    if REGRESSION_METRICS_PATH.exists():
        st.subheader("Regression Model Comparison")
        st.dataframe(pd.read_csv(REGRESSION_METRICS_PATH), use_container_width=True)

with tab_insights:
    engine = InsightsEngine(match_df, player_df)
    for insight in engine.all_insights():
        st.write(f"- {insight}")
