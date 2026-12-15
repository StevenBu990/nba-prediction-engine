
"""
reads games.csv and builds model features into features.csv
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

df = pd.read_csv(DATA_DIR / 'games.csv', parse_dates=['GAME_DATE'],
                 date_format='%Y-%m-%d')

print(df.shape)              # should match what fetch_data printed
print(df["GAME_DATE"].dtype) # should say datetime, not object/str