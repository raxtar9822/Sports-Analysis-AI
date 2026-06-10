"""Prediction helpers for CLI and Streamlit usage."""

from __future__ import annotations

import pandas as pd

from src.utils import load_model


class SportsPredictor:
    """Load trained model bundle and expose prediction methods."""

    def __init__(self) -> None:
        self.bundle = load_model()

    def predict_match_winner(self, features: dict) -> dict:
        """Predict whether team1 or team2 wins."""
        task = self.bundle["classification"]
        row = pd.DataFrame([features])[task["features"]]
        probability_team1 = float(task["pipeline"].predict_proba(row)[0, 1])
        prediction = int(task["pipeline"].predict(row)[0])
        return {
            "predicted_winner": features["team1"] if prediction == 1 else features["team2"],
            "team1_win_probability": probability_team1,
            "team2_win_probability": 1 - probability_team1,
            "model": task["name"],
        }

    def predict_player_performance(self, features: dict) -> dict:
        """Predict a player's performance score."""
        task = self.bundle["regression"]
        row = pd.DataFrame([features])[task["features"]]
        score = float(task["pipeline"].predict(row)[0])
        return {"predicted_performance_score": max(score, 0.0), "model": task["name"]}

