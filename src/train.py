
import pandas as pd
from pathlib import Path
from features import FEATURE_COLS
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TEST_SEASON = 22025

def load_features():
    df = pd.read_csv(DATA_DIR / "features.csv", parse_dates=['GAME_DATE'],
                     date_format='%Y-%m-%d', dtype={"GAME_ID": str})
    
    return df

def split_by_season(df):
    test = df[ df["SEASON_ID"] == TEST_SEASON ]
    train = df[ df["SEASON_ID"] < TEST_SEASON ]

    return train, test

def train_and_predict(train, test):
    model = LogisticRegression()
    model.fit(train[FEATURE_COLS], train["HOME_WIN"])
    pred = model.predict(test[FEATURE_COLS])

    return pred

if __name__ == "__main__":
    df = load_features()
    train, test = split_by_season(df)

    baseline = test["HOME_WIN"].mean()

    preds = train_and_predict(train, test)
    accuracy = (preds == test["HOME_WIN"]).mean()

    print(len(train), len(test))
    print("baseline:", round(baseline, 4))
    print("model:   ", round(accuracy, 4))