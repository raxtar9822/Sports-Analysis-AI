"""Feature engineering for match and player prediction tasks."""

from __future__ import annotations

import pandas as pd

from src.utils import (
    CLEAN_DELIVERIES_PATH,
    CLEAN_MATCHES_PATH,
    MATCH_FEATURES_PATH,
    PLAYER_FEATURES_PATH,
    read_csv,
    safe_divide,
    save_dataframe,
)


def _run_column(deliveries: pd.DataFrame) -> str:
    if "total_runs" in deliveries.columns:
        return "total_runs"
    if "runs_off_bat" in deliveries.columns:
        return "runs_off_bat"
    if "batsman_runs" in deliveries.columns:
        return "batsman_runs"
    raise KeyError("Could not find a runs column in deliveries data.")


class FeatureEngineer:
    """Build model-ready features from cleaned IPL data."""

    def build_match_features(self, matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
        """Create match winner classification features."""
        df = matches.copy().sort_values(["season", "match_id"])
        run_col = _run_column(deliveries)

        innings_scores = (
            deliveries.groupby(["match_id", "inning" if "inning" in deliveries.columns else "innings"])[run_col]
            .sum()
            .reset_index()
        )
        innings_col = "inning" if "inning" in deliveries.columns else "innings"
        first_innings = innings_scores[innings_scores[innings_col] == 1][["match_id", run_col]]
        first_innings = first_innings.rename(columns={run_col: "first_innings_score"})
        df = df.merge(first_innings, on="match_id", how="left")
        df["first_innings_score"] = df["first_innings_score"].fillna(df["first_innings_score"].median())

        historical_rows = []
        team_games: dict[str, int] = {}
        team_wins: dict[str, int] = {}
        for _, row in df.iterrows():
            team1 = row.get("team1", "Unknown")
            team2 = row.get("team2", "Unknown")
            winner = row.get("winner", "Unknown")
            team1_win_rate = safe_divide(team_wins.get(team1, 0), team_games.get(team1, 0))
            team2_win_rate = safe_divide(team_wins.get(team2, 0), team_games.get(team2, 0))
            historical_rows.append(
                {
                    "match_id": row["match_id"],
                    "team1_historical_win_rate": team1_win_rate,
                    "team2_historical_win_rate": team2_win_rate,
                    "win_rate_diff": team1_win_rate - team2_win_rate,
                }
            )
            team_games[team1] = team_games.get(team1, 0) + 1
            team_games[team2] = team_games.get(team2, 0) + 1
            if winner in [team1, team2]:
                team_wins[winner] = team_wins.get(winner, 0) + 1

        history = pd.DataFrame(historical_rows)
        df = df.merge(history, on="match_id", how="left")
        df["toss_winner_is_team1"] = (df["toss_winner"] == df["team1"]).astype(int)
        df["toss_decision_bat"] = (df["toss_decision"].str.lower() == "bat").astype(int)
        df["team1_won"] = (df["winner"] == df["team1"]).astype(int)
        df["season"] = pd.to_numeric(df["season"], errors="coerce").fillna(0)

        feature_cols = [
            "match_id",
            "season",
            "team1",
            "team2",
            "venue",
            "city",
            "toss_winner",
            "toss_decision",
            "first_innings_score",
            "team1_historical_win_rate",
            "team2_historical_win_rate",
            "win_rate_diff",
            "toss_winner_is_team1",
            "toss_decision_bat",
            "team1_won",
        ]
        return df[[col for col in feature_cols if col in df.columns]].dropna(subset=["team1_won"])

    def build_player_features(self, matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
        """Create player performance regression features."""
        run_col = _run_column(deliveries)
        batter_col = "batter" if "batter" in deliveries.columns else "batsman"
        bowler_col = "bowler"
        dismissal_col = "player_dismissed"
        innings_col = "inning" if "inning" in deliveries.columns else "innings"

        match_context = matches[["match_id", "season"]].drop_duplicates()
        ball_data = deliveries.merge(match_context, on="match_id", how="left")

        batting = (
            ball_data.groupby(["season", "match_id", batter_col])
            .agg(
                runs=(run_col, "sum"),
                balls=(run_col, "count"),
                boundaries=(run_col, lambda x: int((x >= 4).sum())),
            )
            .reset_index()
            .rename(columns={batter_col: "player"})
        )
        batting["strike_rate"] = batting.apply(
            lambda row: safe_divide(row["runs"] * 100, row["balls"]), axis=1
        )

        if dismissal_col in ball_data.columns:
            dismissals = (
                ball_data[ball_data[dismissal_col].notna() & (ball_data[dismissal_col] != "None")]
                .groupby(["season", "match_id", dismissal_col])
                .size()
                .reset_index(name="dismissed")
                .rename(columns={dismissal_col: "player"})
            )
            batting = batting.merge(dismissals, on=["season", "match_id", "player"], how="left")
        else:
            batting["dismissed"] = 0
        batting["dismissed"] = batting["dismissed"].fillna(0)

        bowling = (
            ball_data.groupby(["season", "match_id", bowler_col])
            .agg(balls_bowled=(innings_col, "count"), runs_conceded=(run_col, "sum"))
            .reset_index()
            .rename(columns={bowler_col: "player"})
        )
        if dismissal_col in ball_data.columns:
            wickets = (
                ball_data[ball_data[dismissal_col].notna() & (ball_data[dismissal_col] != "None")]
                .groupby(["season", "match_id", bowler_col])
                .size()
                .reset_index(name="wickets")
                .rename(columns={bowler_col: "player"})
            )
            bowling = bowling.merge(wickets, on=["season", "match_id", "player"], how="left")
        else:
            bowling["wickets"] = 0
        bowling["wickets"] = bowling["wickets"].fillna(0)
        bowling["economy"] = bowling.apply(
            lambda row: safe_divide(row["runs_conceded"] * 6, row["balls_bowled"]), axis=1
        )

        players = batting.merge(bowling, on=["season", "match_id", "player"], how="outer").fillna(0)
        players["performance_score"] = (
            players["runs"]
            + players["boundaries"] * 2
            + players["wickets"] * 25
            + players["strike_rate"] * 0.08
            - players["economy"] * 1.5
            - players["dismissed"] * 5
        )
        players["performance_score"] = players["performance_score"].clip(lower=0)
        return players

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build and persist feature datasets."""
        matches = read_csv(CLEAN_MATCHES_PATH)
        deliveries = read_csv(CLEAN_DELIVERIES_PATH)
        match_features = self.build_match_features(matches, deliveries)
        player_features = self.build_player_features(matches, deliveries)
        save_dataframe(match_features, MATCH_FEATURES_PATH)
        save_dataframe(player_features, PLAYER_FEATURES_PATH)
        return match_features, player_features


if __name__ == "__main__":
    FeatureEngineer().run()
