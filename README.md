# NBA Prediction Engine

An end-to-end pipeline that predicts the probability an NBA home team wins, built to eventually compare against prediction-market prices (Kalshi). Using only four "recent form" features, a logistic regression model reaches **~65% accuracy, about 10 percentage points above the always-pick-home baseline**, with well-calibrated probabilities across two held-out seasons.

## Results

Each test season is predicted by a model trained only on earlier seasons.

| Test season | Train games | Accuracy (baseline → model) | Brier score (baseline → model) |
|---|---|---|---|
| 2024-25 | 3,533 | 54.4% → **64.5%** | 0.248 → **0.218** |
| 2025-26 | 4,763 | 55.5% → **65.4%** | 0.247 → **0.214** |

- **Accuracy baseline:** always predict the home team wins.
- **Brier baseline:** predict the training-set home win rate (~55%) for every game. Lower Brier is better; the model reduces it by ~12-13%.
- **Calibration:** in the 40-80% range, where most games fall, predicted probabilities match actual home win rates within a few points (e.g. games predicted at ~65% were won ~66% of the time in 2025-26). Extreme buckets contain too few games to judge.

Probabilities matter more than picks here: to compare against a market, the model needs to say *how likely* a win is, not just who wins.

## How it works

### 1. Data (`src/fetch_data.py`)
- Pulls regular-season results for 2021-22 through the current season from NBA.com via [`nba_api`](https://github.com/swar/nba_api).
- The API returns one row per team per game; these are merged into **one row per game** (home stats vs. away stats) with a `HOME_WIN` target.
- Built-in checks: every game has exactly one home team, no duplicate games, seasons are distinct.

Two data issues found through sanity checks:
- **Neutral-site games.** Home/away counts didn't match (1,235 vs. 1,225), revealing games where both teams are listed as away: NBA Cup semifinals in Las Vegas and international games (Mexico City, Paris). These are kept, assigned the NBA's designated home team, and flagged with `IS_NEUTRAL`.
- **In-progress games.** Running the pipeline during live games pulled in partial scores (e.g. 15-15), which would have been recorded as finished results. Only games with a final result are kept.

### 2. Features (`src/features.py`)
For each team, before every game:
- **Win % over the previous 10 games**
- **Average point differential over the previous 10 games**

Computed for both the home and away team (4 features total).

- **No leakage:** features are shifted so a game's own result is never used to predict it. Verified by hand against raw results.
- Form carries over between seasons so early-season games can still be predicted; the first 10 games of the earliest season (157 games) are dropped because no history exists.
- Built-in checks: each game appears exactly twice in the team-level table, has exactly one winner, and merges don't change the game count.

### 3. Model & evaluation (`src/train.py`)
- Logistic regression (scikit-learn).
- **Season-based split, not random.** A random split would let the model train on games from later in the season than the ones it's tested on, which inflates results and can't happen in real forecasting. Each test season uses only earlier seasons for training.
- Metrics: accuracy, Brier score, and a calibration table, each compared against its own baseline.

## Project structure

```
nba-prediction-engine/
├── src/
│   ├── fetch_data.py   # NBA.com → data/games.csv (one row per game)
│   ├── features.py     # games.csv → data/features.csv (pregame features)
│   └── train.py        # train + evaluate on held-out seasons
├── data/               # generated, not committed
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/fetch_data.py    # download and clean game data
python src/features.py      # build features
python src/train.py         # train and evaluate
```

## Next steps
- **More features:** rest days / back-to-backs, season-long ratings alongside recent form, opponent-adjusted stats, injuries.
- **Market comparison:** compare model probabilities to historical odds and Kalshi prices to test whether there is any edge after fees.
- **Automation:** scheduled daily data refresh and a dashboard of upcoming-game predictions.
- **v2 - live model:** in-game win probability from play-by-play data.