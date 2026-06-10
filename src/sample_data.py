"""Small synthetic IPL-like dataset for smoke tests and demos."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from src.utils import RAW_DELIVERIES_PATH, RAW_MATCHES_PATH, ensure_directories, save_dataframe


TEAMS = [
    "Mumbai Indians",
    "Chennai Super Kings",
    "Royal Challengers Bangalore",
    "Kolkata Knight Riders",
    "Rajasthan Royals",
    "Delhi Capitals",
]
PLAYERS = [f"Player {idx:02d}" for idx in range(1, 49)]
VENUES = ["Wankhede Stadium", "Eden Gardens", "M Chinnaswamy Stadium", "Arun Jaitley Stadium"]


def create_sample_data(match_count: int = 72, seed: int = 42) -> None:
    """Create small synthetic raw files compatible with the main pipeline."""
    ensure_directories()
    random.seed(seed)
    np.random.seed(seed)
    matches = []
    deliveries = []

    for match_id in range(1, match_count + 1):
        team1, team2 = random.sample(TEAMS, 2)
        toss_winner = random.choice([team1, team2])
        toss_decision = random.choice(["bat", "field"])
        venue = random.choice(VENUES)
        season = 2018 + (match_id % 7)
        team1_strength = TEAMS.index(team1) + random.random()
        team2_strength = TEAMS.index(team2) + random.random()
        winner = team1 if team1_strength >= team2_strength else team2
        matches.append(
            {
                "match_id": match_id,
                "season": season,
                "match_date": f"{season}-04-{(match_id % 27) + 1:02d}",
                "city": venue.split()[0],
                "venue": venue,
                "team1": team1,
                "team2": team2,
                "toss_winner": toss_winner,
                "toss_decision": toss_decision,
                "winner": winner,
                "player_of_match": random.choice(PLAYERS),
            }
        )

        for inning, batting_team in enumerate([team1, team2], start=1):
            bowling_team = team2 if batting_team == team1 else team1
            batting_players = random.sample(PLAYERS, 8)
            bowling_players = random.sample([p for p in PLAYERS if p not in batting_players], 5)
            for ball in range(1, 121):
                batter = random.choice(batting_players)
                bowler = random.choice(bowling_players)
                runs = int(np.random.choice([0, 1, 2, 3, 4, 6], p=[0.36, 0.34, 0.12, 0.02, 0.11, 0.05]))
                dismissed = batter if random.random() < 0.045 else None
                deliveries.append(
                    {
                        "match_id": match_id,
                        "inning": inning,
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "over": (ball - 1) // 6,
                        "ball": ((ball - 1) % 6) + 1,
                        "batter": batter,
                        "bowler": bowler,
                        "non_striker": random.choice(batting_players),
                        "total_runs": runs,
                        "player_dismissed": dismissed,
                        "dismissal_kind": "caught" if dismissed else None,
                    }
                )

    save_dataframe(pd.DataFrame(matches), RAW_MATCHES_PATH)
    save_dataframe(pd.DataFrame(deliveries), RAW_DELIVERIES_PATH)


if __name__ == "__main__":
    create_sample_data()

