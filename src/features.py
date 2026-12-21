
"""
Reads games.csv and builds pregame model features into features.csv.
Features (for both home and away teams):
- average point differential over the previous WINDOWS games
- rest days since previous game (capped at 5) and back-to-back flag
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WINDOWS = [30]
STAT_NAMES = [f"PT_DIFF_L{w}" for w in WINDOWS] + ["REST_DAYS", "B2B"]
FEATURE_COLS = [f"HOME_{c}" for c in STAT_NAMES] + [f"AWAY_{c}" for c in STAT_NAMES]

def load_games():
    df = pd.read_csv(DATA_DIR / 'games.csv', parse_dates=['GAME_DATE'],
                     date_format='%Y-%m-%d', dtype={"GAME_ID": str})
    return df

def build_team_games(df):
    home_view = df[["GAME_ID", "GAME_DATE", "HOME_TEAM_ABBREVIATION", "HOME_PTS", "AWAY_PTS", "HOME_WIN"]].copy()
    home_view = home_view.rename(columns={'HOME_TEAM_ABBREVIATION': 'TEAM', 'HOME_PTS': 'PTS_FOR',
                                          'AWAY_PTS': 'PTS_AGAINST', 'HOME_WIN': 'WIN'})

    away_view = df[["GAME_ID", "GAME_DATE", "AWAY_TEAM_ABBREVIATION", "AWAY_PTS", "HOME_PTS", "HOME_WIN"]].copy()
    away_view = away_view.rename(columns={'AWAY_TEAM_ABBREVIATION': 'TEAM', 'HOME_PTS': 'PTS_AGAINST',
                                                                  'AWAY_PTS': 'PTS_FOR', 'HOME_WIN': 'WIN'})
    away_view["WIN"] = 1 - away_view["WIN"]   # away team won if home team lost
    
    team_games = pd.concat([home_view, away_view], ignore_index=True).sort_values(["TEAM", "GAME_DATE"]).reset_index(drop=True)

    assert team_games["GAME_ID"].value_counts().eq(2).all(), "every game should appear exactly twice"
    assert team_games.groupby("GAME_ID")["WIN"].sum().eq(1).all(), "every game needs exactly one winner"

    return team_games

def add_rolling_features(team_games):
    team_games = team_games.copy()
    team_games["PT_DIFF"] = team_games["PTS_FOR"] - team_games["PTS_AGAINST"]

    for w in WINDOWS:
        team_games[f"PT_DIFF_L{w}"] = team_games.groupby("TEAM")["PT_DIFF"].transform(
        lambda s: s.shift(1).rolling(w).mean()
    )

    return team_games

def add_rest_features(team_games):
    team_games = team_games.copy()
    team_games["REST_DAYS"] = team_games.groupby("TEAM")["GAME_DATE"].diff().dt.days.clip(upper=5)
    team_games["B2B"] = (team_games["REST_DAYS"] == 1).astype(int)

    return team_games

def attach_features(df, team_games):
    n_games=len(df)
    
    window_cols = [f"PT_DIFF_L{w}" for w in WINDOWS]    # with WINDOWS=[20] -> ["PT_DIFF_L20"]
    stat_cols = window_cols + ["REST_DAYS", "B2B"]
    feats = team_games[["GAME_ID", "TEAM"] + stat_cols]

    home_feats = feats.rename(columns={c: f"HOME_{c}" for c in stat_cols})
    df = df.merge(home_feats, left_on=["GAME_ID", "HOME_TEAM_ABBREVIATION"],
              right_on=["GAME_ID", "TEAM"], how="left").drop(columns=["TEAM"])
    
    away_feats = feats.rename(columns={c: f"AWAY_{c}" for c in stat_cols})
    df = df.merge(away_feats, left_on=["GAME_ID", "AWAY_TEAM_ABBREVIATION"],
              right_on=["GAME_ID", "TEAM"], how="left").drop(columns=["TEAM"])
    assert len(df) == n_games, "merge changed the number of games"
    return df

def main():
    df = load_games()
    team_games = build_team_games(df)
    team_games = add_rolling_features(team_games)
    team_games = add_rest_features(team_games)
    df = attach_features(df, team_games)

    df = df.dropna(subset=FEATURE_COLS)
    df = df[[ "GAME_ID", "GAME_DATE", "SEASON_ID", "HOME_TEAM_ABBREVIATION",
         "AWAY_TEAM_ABBREVIATION", "IS_NEUTRAL", "HOME_WIN" ] + FEATURE_COLS]
    df.to_csv(DATA_DIR / "features.csv", index=False)

    print("saved features:", df.shape)

if __name__ == "__main__":
    main()