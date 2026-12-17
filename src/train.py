
import pandas as pd
from pathlib import Path
from features import FEATURE_COLS
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TEST_SEASONS = [22024, 22025]

def load_features():
    df = pd.read_csv(DATA_DIR / "features.csv", parse_dates=['GAME_DATE'],
                     date_format='%Y-%m-%d', dtype={"GAME_ID": str})
    
    return df

def split_by_season(df, test_season):
    test = df[ df["SEASON_ID"] == test_season ]
    train = df[ df["SEASON_ID"] < test_season ]

    return train, test

def train_and_predict(train, test):
    model = LogisticRegression()
    model.fit(train[FEATURE_COLS], train["HOME_WIN"])
    pred = model.predict(test[FEATURE_COLS])

    return pred

if __name__ == "__main__":
    df = load_features()
    for season in TEST_SEASONS:
        train, test = split_by_season(df, season)

        baseline = test["HOME_WIN"].mean()

        preds = train_and_predict(train, test)
        accuracy = (preds == test["HOME_WIN"]).mean()

        print(season, len(train), len(test), "baseline:",
              round(baseline, 4), "model:", round(accuracy, 4))