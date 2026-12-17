
import numpy as np
import pandas as pd
from pathlib import Path
from features import FEATURE_COLS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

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

    probs = model.predict_proba(test[FEATURE_COLS])

    pred = model.predict(test[FEATURE_COLS])

    return pred, probs[:, 1]

def calibration_table(test, home_probs):
    results = pd.DataFrame({"prob": home_probs,
                            "actual": test["HOME_WIN"].values,})
    results["bucket"] = pd.cut(results["prob"], bins=np.linspace(start=0, stop=1, num=11))

    table = results.groupby("bucket", observed=True).agg(
        predicted=("prob", "mean"),
        actual=("actual", "mean"),
        games=("prob", "count"),
    )
    return table

if __name__ == "__main__":
    df = load_features()
    for season in TEST_SEASONS:
        train, test = split_by_season(df, season)

        baseline = test["HOME_WIN"].mean()

        preds, home_probs = train_and_predict(train, test)
        accuracy = (preds == test["HOME_WIN"]).mean()
        brier = brier_score_loss(test["HOME_WIN"], home_probs)
        train_rate = train["HOME_WIN"].mean()
        brier_baseline = brier_score_loss(test["HOME_WIN"], [train_rate] * len(test))

        table = calibration_table(test, home_probs)

        print(table)

        print(f"{season} | accuracy: baseline {baseline:.4f}, model {accuracy:.4f} "
              f"| brier: baseline {brier_baseline:.4f}, model {brier:.4f}")