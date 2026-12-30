# NBA Prediction Engine

An end-to-end pipeline that predicts the probability an NBA home team wins, built to eventually compare against prediction-market prices (Kalshi). Using point-differential and rest-day features, a logistic regression model reaches **~66-67% accuracy, about 12 percentage points above the always-pick-home baseline**, with well-calibrated probabilities across three held-out seasons.

## Results

Each test season is predicted by a model trained only on earlier seasons.

| Test season | Train games | Accuracy (baseline → model) | Brier score (baseline → model) |
|---|---|---|---|
| 2023-24 | 2,001 | 54.3% → **66.0%** | 0.249 → **0.214** |
| 2024-25 | 3,231 | 54.4% → **66.3%** | 0.248 → **0.211** |
| 2025-26 | 4,461 | 55.5% → **67.2%** | 0.247 → **0.211** |

- **Accuracy baseline:** always predict the home team wins.
- **Brier baseline:** predict the training-set home win rate (~55%) for every game. Lower Brier is better; the model reduces it by ~14-15%.
- **Calibration:** in the 40-80% range, where most games fall, predicted probabilities match actual home win rates within a few points (e.g. games predicted at ~55% were won ~56% of the time in 2025-26). Extreme buckets contain too few games to judge.

Probabilities matter more than picks here: to compare against a market, the model needs to say *how likely* a win is, not just who wins.

### Live results (forward test)
| Period | Games graded | Accuracy | Brier |
|---|---|---|---|
| Dec 28, 2026 – present | 4 | 100% | 0.140 |

Small sample: with only 4 games, a perfect record is mostly luck (~16% chance given the model's own probabilities). Expect accuracy to settle near the backtest's ~66% as games accumulate. Updated periodically.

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
- **Average point differential over the previous 30 games** (window chosen by comparing 10, 20, 30 and 40; see below)
- **Rest days** since its previous game (capped at 5) and a **back-to-back** flag

Computed for both the home and away team (6 features total).

- **No leakage:** point differential is shifted so a game's own result is never used to predict it (verified by hand against raw results). Rest days use only the schedule, which is known before tip-off.
- Form carries over between seasons so early-season games can still be predicted; the first 30 games of the earliest season (459 games) are dropped because no history exists.
- Built-in checks: each game appears exactly twice in the team-level table, has exactly one winner, and merges don't change the game count.

### 3. Model & evaluation (`src/train.py`)
- Logistic regression with standardized features (`StandardScaler` + `LogisticRegression` in a scikit-learn pipeline, so scaling is learned from training data only).
- **Season-based split, not random.** A random split would let the model train on games from later in the season than the ones it's tested on, which inflates results and can't happen in real forecasting. Each test season uses only earlier seasons for training.
- Metrics: accuracy, Brier score, and a calibration table, each compared against its own baseline.

### 4. Daily predictions (`src/predict.py`)
- Pulls today's schedule from the NBA live scoreboard and keeps only games that haven't started.
- Computes each team's current features (last-30-game point differential, rest days, back-to-back) using the same functions and constants as training, to avoid training/serving skew.
- Retrains on all completed games, predicts home-win probabilities, and appends them to a prediction log for later live evaluation.

### 5. Live evaluation (`src/evaluate_live.py`)
- Joins the prediction log to actual results by `GAME_ID`, keeping only games that have finished.
- Reports accuracy and Brier score on games the model has never seen when it made the prediction: true forward testing.

## What I learned
- **Point differential is the dominant signal.** It has the largest coefficients in every test season.
- **Win % was redundant.** Its coefficient was near zero and flipped sign between seasons, because point differential already contains that information (multicollinearity). Removing it kept performance the same and made the remaining coefficients stable.
- **Back-to-backs have a real effect.** Home teams win 49.2% on a back-to-back vs. 56.2% when rested; when the *away* team is on a back-to-back, home teams win 58.6% vs. 54.2%. The model's coefficients agree in every season, but because back-to-backs are only part of the schedule, overall accuracy moves by about a point.
- **Longer windows beat recent form, up to a point.** Comparing point-differential windows of 10, 20, 30 and 40 games, 30 had the best Brier score in all three test seasons; 40 was worse. Short windows are dominated by hot/cold streaks; long windows react too slowly to roster changes. Adding a 10-game window alongside a longer one added nothing (again multicollinearity), so the model uses a single 30-game window.
- **Caveat: the window was chosen using the test seasons.** With only four candidates and a consistent pattern the risk is small, but a cleaner setup would tune on validation seasons and keep one season as a final, untouched test.

## Project structure

```
nba-prediction-engine/
├── src/
│   ├── fetch_data.py   # NBA.com → data/games.csv (one row per game)
│   ├── features.py     # games.csv → data/features.csv (pregame features)
│   ├── train.py        # train + evaluate on held-out seasons
│   ├── predict.py      # today's games → home-win probabilities, logged to data/predictions.csv
│   └── evaluate_live.py  # grades logged predictions against actual results
├── data/               # generated, not committed
├── requirements.txt
├── notebooks/
│   └── explore_rest_days.py   # raw back-to-back analysis
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/fetch_data.py    # download and clean game data
python src/features.py      # build features
python src/train.py         # train and evaluate
python src/predict.py       # predict today's games and log them
python src/evaluate_live.py # grade past predictions
# Daily routine: fetch_data.py → features.py → predict.py → evaluate_live.py
```

## Next steps
- **More features:** season-long ratings alongside recent form, opponent-adjusted stats, injuries.
- **Market comparison:** compare model probabilities to historical odds and Kalshi prices to test whether there is any edge after fees.
- **Automation:** scheduled daily data refresh and a dashboard of upcoming-game predictions.
- **v2 - live model:** in-game win probability from play-by-play data.
- **Recency vs. the market:** test whether betting markets overreact to recent streaks, where a model relying on longer-term strength might disagree with market prices.
- **Live evaluation:** grade logged predictions against actual results (forward testing on games the model has never seen).