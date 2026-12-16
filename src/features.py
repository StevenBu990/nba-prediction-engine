
"""
reads games.csv and builds model features into features.csv
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FEATURE_COLS = ["HOME_WIN_PCT_L10", "HOME_PT_DIFF_L10", "AWAY_WIN_PCT_L10", "AWAY_PT_DIFF_L10"]
pd.set_option("display.max_columns", None)

df = pd.read_csv(DATA_DIR / 'games.csv', parse_dates=['GAME_DATE'],
                 date_format='%Y-%m-%d', dtype={"GAME_ID": str})

home_view = df[["GAME_ID", "GAME_DATE", "HOME_TEAM_ABBREVIATION", "HOME_PTS", "AWAY_PTS", "HOME_WIN"]]
home_view = home_view.rename(columns={'HOME_TEAM_ABBREVIATION': 'TEAM', 'HOME_PTS': 'PTS_FOR',
                        'AWAY_PTS': 'PTS_AGAINST', 'HOME_WIN': 'WIN'})

away_view = df[["GAME_ID", "GAME_DATE", "AWAY_TEAM_ABBREVIATION", "AWAY_PTS", "HOME_PTS", "HOME_WIN"]]
away_view = away_view.rename(columns={'AWAY_TEAM_ABBREVIATION': 'TEAM', 'HOME_PTS': 'PTS_AGAINST',
                        'AWAY_PTS': 'PTS_FOR', 'HOME_WIN': 'WIN'})
away_view["WIN"] = 1 - away_view["WIN"]   # away team won if hoem team lost

team_games = pd.concat([home_view, away_view], ignore_index=True).sort_values(["TEAM", "GAME_DATE"]).reset_index(drop=True)

print(df.shape)              # should match what fetch_data printed
print(df["GAME_DATE"].dtype) # should say datetime, not object/str
print(team_games.shape)
print(team_games["GAME_ID"].value_counts().unique())
print(team_games.groupby("GAME_ID")["WIN"].sum().unique())

# Step 3: Rolling features
team_games["PT_DIFF"] = team_games["PTS_FOR"] - team_games["PTS_AGAINST"]
team_games["WIN_PCT_L10"] = team_games.groupby("TEAM")["WIN"].transform(lambda s: s.shift(1).rolling(10).mean())
team_games["PT_DIFF_L10"] = team_games.groupby("TEAM")["PT_DIFF"].transform(lambda s: s.shift(1).rolling(10).mean())

print(team_games[team_games["TEAM"] == "BOS"].head(12))

feats = team_games[["GAME_ID", "TEAM", "WIN_PCT_L10", "PT_DIFF_L10"]]
home_feats = feats.rename(columns={"WIN_PCT_L10": "HOME_WIN_PCT_L10", "PT_DIFF_L10": "HOME_PT_DIFF_L10"})
df = df.merge(home_feats, left_on=["GAME_ID", "HOME_TEAM_ABBREVIATION"],
              right_on=["GAME_ID", "TEAM"], how="left").drop(columns=["TEAM"])
away_feats = feats.rename(columns={"WIN_PCT_L10": "AWAY_WIN_PCT_L10", "PT_DIFF_L10": "AWAY_PT_DIFF_L10"})
df = df.merge(away_feats, left_on=["GAME_ID", "AWAY_TEAM_ABBREVIATION"],
              right_on=["GAME_ID", "TEAM"], how="left").drop(columns=["TEAM"])
print(df.shape)   # 6519 rows; 51 + 4 = 55 columns
print(df.loc[(df["GAME_DATE"] == "2021-11-10") &
             ((df["HOME_TEAM_ABBREVIATION"] == "BOS") | (df["AWAY_TEAM_ABBREVIATION"] == "BOS")),
             ["HOME_TEAM_ABBREVIATION", "AWAY_TEAM_ABBREVIATION",
              "HOME_WIN_PCT_L10", "HOME_PT_DIFF_L10", "AWAY_WIN_PCT_L10", "AWAY_PT_DIFF_L10"]])

# Step 5: Save the features
df = df.dropna(subset=FEATURE_COLS)
df = df[[ "GAME_ID", "GAME_DATE", "SEASON_ID", "HOME_TEAM_ABBREVIATION",
         "AWAY_TEAM_ABBREVIATION", "IS_NEUTRAL", "HOME_WIN" ] + FEATURE_COLS]
df.to_csv(DATA_DIR / "features.csv", index=False)
print(df.shape)