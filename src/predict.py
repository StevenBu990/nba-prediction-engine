
import pandas as pd
from nba_api.live.nba.endpoints import scoreboard
from features import load_games, build_team_games, add_rolling_features, WINDOWS, FEATURE_COLS
from train import load_features, train_model

def get_todays_games():
    games = scoreboard.ScoreBoard().games.get_dict()
    rows = []
    for g in games:
        rows.append({
            "GAME_ID": g["gameId"],
            "HOME_TEAM": g["homeTeam"]["teamTricode"],
            "AWAY_TEAM": g["awayTeam"]["teamTricode"],
            "STATUS": g["gameStatus"],
            "IS_NEUTRAL": g["isNeutral"]
        })
    df = pd.DataFrame(rows)
    df = df[ df["STATUS"] == 1 ]

    return df

def get_current_team_features():
    # 1. Build the team-by-team game history (reuses your tested code)
    df = load_games()
    team_games = build_team_games(df)
    team_games = add_rolling_features(team_games)   # adds the PT_DIFF column

    w = WINDOWS[0]   # 30, taken from features.py so it can't drift out of sync

    # 2. Point differential over each team's last w games (no shift: all are before tonight)
    recent = team_games.groupby("TEAM").tail(w)
    pt_diff = recent.groupby("TEAM")["PT_DIFF"].mean()

    # 3. Rest days: today minus each team's most recent game date, capped at 5
    last_game = team_games.groupby("TEAM")["GAME_DATE"].max()
    today = pd.Timestamp.today().normalize()
    rest_days = (today - last_game).dt.days.clip(upper=5)

    # 4. Put it together, one row per team
    current = pd.DataFrame({
        f"PT_DIFF_L{w}": pt_diff,
        "REST_DAYS": rest_days,
    })
    current["B2B"] = (current["REST_DAYS"] == 1).astype(int)

    return current

def attach_current_features(games, team_features):
    home = team_features.add_prefix("HOME_")
    away = team_features.add_prefix("AWAY_")

    games = games.merge(home, left_on="HOME_TEAM", right_index=True, how="left")
    games = games.merge(away, left_on="AWAY_TEAM", right_index=True, how="left")
    
    assert all(c in games.columns for c in FEATURE_COLS), "missing feature columns"
    assert not games[FEATURE_COLS].isna().any().any(), "missing feature values"

    return games


if __name__ == "__main__":
    games = get_todays_games()
    if games.empty:
        print("No upcoming games right now.")
    else:
        team_features = get_current_team_features()
        games = attach_current_features(games, team_features)

        model = train_model(load_features())                    # train on ALL completed games
        games["HOME_WIN_PROB"] = model.predict_proba(games[FEATURE_COLS])[:, 1]
        games["AWAY_WIN_PROB"] = 1 - games["HOME_WIN_PROB"]

        games["HOME_WIN_%"] = (games["HOME_WIN_PROB"] * 100).round(1)
        games["AWAY_WIN_%"] = (games["AWAY_WIN_PROB"] * 100).round(1)
        print(games[["HOME_TEAM", "AWAY_TEAM", "HOME_WIN_%", "AWAY_WIN_%"]])