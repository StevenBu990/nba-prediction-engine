import pandas as pd

df = pd.read_csv("data/features.csv", dtype={"GAME_ID": str})
print(df.shape)

print("\nHome team on a back-to-back:")
print(df.groupby("HOME_B2B")["HOME_WIN"].agg(["mean", "count"]))

print("\nAway team on a back-to-back:")
print(df.groupby("AWAY_B2B")["HOME_WIN"].agg(["mean", "count"]))