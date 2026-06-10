"""Natural-language sports insights generated from processed IPL data."""

from __future__ import annotations

import pandas as pd

from src.utils import MATCH_FEATURES_PATH, PLAYER_FEATURES_PATH, read_csv


class InsightsEngine:
    """Create deterministic AI-style insights from team and player metrics."""

    def __init__(
        self,
        match_features: pd.DataFrame | None = None,
        player_features: pd.DataFrame | None = None,
    ) -> None:
        self.match_features = match_features if match_features is not None else read_csv(MATCH_FEATURES_PATH)
        self.player_features = (
            player_features if player_features is not None else read_csv(PLAYER_FEATURES_PATH)
        )

    def best_performing_players(self, top_n: int = 5) -> list[str]:
        player_scores = (
            self.player_features.groupby("player")["performance_score"]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
        )
        return [
            f"{player} is among the best performers with an average score of {score:.1f}."
            for player, score in player_scores.items()
        ]

    def most_consistent_players(self, min_matches: int = 10, top_n: int = 5) -> list[str]:
        grouped = self.player_features.groupby("player")["performance_score"].agg(["mean", "std", "count"])
        consistent = grouped[grouped["count"] >= min_matches].assign(
            consistency_score=lambda df: df["mean"] / (df["std"].fillna(0) + 1)
        )
        consistent = consistent.sort_values("consistency_score", ascending=False).head(top_n)
        return [
            f"{player} is highly consistent with {row['count']:.0f} appearances and a stability score of {row['consistency_score']:.2f}."
            for player, row in consistent.iterrows()
        ]

    def underperforming_players(self, min_matches: int = 10, top_n: int = 5) -> list[str]:
        grouped = self.player_features.groupby("player")["performance_score"].agg(["mean", "count"])
        low = grouped[grouped["count"] >= min_matches].sort_values("mean").head(top_n)
        return [
            f"{player} may need role review or support, averaging only {row['mean']:.1f} performance points."
            for player, row in low.iterrows()
        ]

    def team_strengths(self) -> list[str]:
        team1 = self.match_features.groupby("team1")["team1_won"].agg(["sum", "count"])
        team2 = self.match_features.groupby("team2")["team1_won"].agg(
            losses_as_team2="sum", games_as_team2="count"
        )
        teams = team1.join(team2, how="outer").fillna(0)
        teams["wins"] = teams["sum"] + (teams["games_as_team2"] - teams["losses_as_team2"])
        teams["games"] = teams["count"] + teams["games_as_team2"]
        teams["win_rate"] = teams["wins"] / teams["games"].replace(0, 1)
        strongest = teams.sort_values("win_rate", ascending=False).head(3)
        weakest = teams.sort_values("win_rate", ascending=True).head(3)
        insights = [
            f"{team} profiles as a strongest team with a historical win rate of {row['win_rate']:.1%}."
            for team, row in strongest.iterrows()
        ]
        insights.extend(
            f"{team} profiles as a weaker team with a historical win rate of {row['win_rate']:.1%}."
            for team, row in weakest.iterrows()
        )
        return insights

    def predicted_future_performance(self, top_n: int = 5) -> list[str]:
        recent = self.player_features.sort_values(["player", "season"]).groupby("player").tail(5)
        trends = recent.groupby("player")["performance_score"].mean().sort_values(ascending=False).head(top_n)
        return [
            f"{player} is projected to remain impactful if recent form continues, with a recent average score of {score:.1f}."
            for player, score in trends.items()
        ]

    def all_insights(self) -> list[str]:
        """Return a balanced set of all generated insights."""
        return (
            self.best_performing_players()
            + self.most_consistent_players()
            + self.underperforming_players()
            + self.team_strengths()
            + self.predicted_future_performance()
        )
