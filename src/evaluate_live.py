"""
Grades logged predictions against actual results (forward testing).
"""

import pandas as pd
from sklearn.metrics import brier_score_loss
from features import load_games, DATA_DIR


def load_graded_predictions():
    preds = pd.read_csv(DATA_DIR / "predictions.csv", dtype={"GAME_ID": str},
                        parse_dates=["PREDICTION_DATE"])
    results = load_games()[["GAME_ID", "HOME_WIN"]]

    # inner merge: keeps only predictions whose games have finished
    return preds.merge(results, on="GAME_ID", how="inner")


if __name__ == "__main__":
    graded = load_graded_predictions()

    if graded.empty:
        print("No graded games yet. Run the daily routine after games finish.")
    else:
        graded["PICK"] = (graded["HOME_WIN_PROB"] > 0.5).astype(int)
        accuracy = (graded["PICK"] == graded["HOME_WIN"]).mean()
        brier = brier_score_loss(graded["HOME_WIN"], graded["HOME_WIN_PROB"])

        print(graded[["PREDICTION_DATE", "HOME_TEAM", "AWAY_TEAM", "HOME_WIN_PROB", "HOME_WIN"]])
        print(f"graded games: {len(graded)} | accuracy: {accuracy:.3f} | brier: {brier:.4f}")