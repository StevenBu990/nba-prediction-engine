
"""
Gets raw data form API and cleans it into games.csv
"""

import pandas as pd
import time
from nba_api.stats.endpoints import leaguegamefinder
from pathlib import Path

DEFAULT_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25",
                       "2025-26", "2026-27"]
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

def fetch_season(season):
    finder = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        league_id_nullable="00",
        season_type_nullable="Regular Season"
    )

    games = finder.get_data_frames()[0] # gives list of DataFrames; [0] takes the first

    return games

def build_games(raw):
    games = raw.copy()

    games["IS_HOME"] = games["MATCHUP"].str.contains("vs.")

    home_counts = games.groupby("GAME_ID")["IS_HOME"].sum()
    neutral_ids = home_counts[home_counts == 0].index

    games["IS_NEUTRAL"] = games["GAME_ID"].isin(neutral_ids)
    games.loc[ (games["IS_NEUTRAL"]) & (games["MATCHUP"].str[-3:] == games["TEAM_ABBREVIATION"]), "IS_HOME"] = True

    # Step 3: one row per game
    '''
    1. Split: make home and away
    2. Rename: add HOME_ to every column name in home and AWAY_ to every column name in away
    3. Merge: join them so each game's home row and away row end up side by side
    '''

    home = games[ games["IS_HOME"] ]
    away = games[ ~games["IS_HOME"] ]

    home = home.add_prefix("HOME_")
    away = away.add_prefix("AWAY_")

    merged = home.merge(away, left_on="HOME_GAME_ID", right_on="AWAY_GAME_ID")

    # Cleanup duplicated columns/names
    merged = merged.rename(columns={'HOME_GAME_ID': 'GAME_ID', 'HOME_GAME_DATE': 'GAME_DATE',
                                    'HOME_SEASON_ID': 'SEASON_ID', "HOME_IS_NEUTRAL": 'IS_NEUTRAL'})
    merged = merged.drop(columns=['AWAY_GAME_ID', 'AWAY_GAME_DATE', 'AWAY_SEASON_ID','AWAY_IS_NEUTRAL',
                                'HOME_IS_HOME', 'AWAY_IS_HOME', 'HOME_MATCHUP', 'AWAY_MATCHUP'])

    # Step 4: Add the target, fix the date, sort
    merged = merged[ merged["HOME_WL"].notna() ]
    merged["HOME_WIN"] = (merged["HOME_PTS"] > merged["AWAY_PTS"]).astype(int)

    merged = merged.drop(columns=['HOME_WL', 'AWAY_WL'])
    merged["GAME_DATE"] = pd.to_datetime(merged["GAME_DATE"])
    merged = merged.sort_values("GAME_DATE").reset_index(drop=True)
    
    return merged

if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    result = []

    for season in DEFAULT_SEASONS:
        raw = fetch_season(season)
        games = build_games(raw)
        print(season, games.shape, games["GAME_DATE"].min().date(), games["GAME_DATE"].max().date(),
        games["SEASON_ID"].unique(), round(games["HOME_WIN"].mean(), 4))
        result.append(games)
        time.sleep(1)
    
    combined = pd.concat(result, ignore_index=True)

    combined.to_csv(DATA_DIR / "games.csv", index=False)

    print(combined.shape)
    print(combined["GAME_DATE"].min(), combined["GAME_DATE"].max())
    print("duplicate games:", combined["GAME_ID"].duplicated().sum())