# NFL Score Prediction Model

Forecasts the score, win probability and range of outcomes for every NFL game,
using play-by-play data, schedule context, weather and injury reports.

**It picked the winner in 64.9% of 794 games it had never seen** (2024 through
December 21, 2026). Always picking the home team gets 53.5%. The closing betting
line, one of the strongest public forecasts there is, gets 67.9%.

![Winners picked correctly](results/winners.png)

## Results

Settings were chosen on the 2021-2023 seasons. The 2024-2026 seasons were held
out, and each week was forecast using only games played before it.

| | Winners picked | Average margin error | Average total error | Brier score |
|---|---|---|---|---|
| Always pick the home team | 53.5% | 11.00 pts | 10.81 pts | 0.250 |
| **This model** | **64.9%** | **10.11 pts** | **10.43 pts** | **0.222** |
| Closing betting line | 67.9% | 9.59 pts | 10.18 pts | 0.209 |

Lower is better in the last three columns. Three tied games are left out of "winners picked."

- **The probabilities are trustworthy.** Home teams given about a 74% chance won
  77% of the time, and the 90% ranges held the actual margin in 90.3% of games.
- **It does not beat the betting market.** Siding with the model when it differed
  from the line by two or more points went 193-207 against the spread, and
  averaging the two works best with only 5% weight on the model.

<img src="results/calibration.png" width="430" alt="Predicted win probability against actual win rate">

## How it works

1. **Clean the plays.** Efficiency stats use competitive snaps only: kneels,
   spikes and garbage time are dropped.
2. **Rate every team against its schedule.** A regression estimates all 32
   offenses and all 32 defenses together, so a good day against a great defense
   counts for more. Recent games weigh more, and teams with little data are pulled
   toward average. This is repeated for eight measures, including passing, rushing,
   early-down success, explosive plays and expected turnovers.
3. **Add game context.** Rest, byes, short weeks, travel, time zones, divisional
   games, roof, wind and temperature.
4. **Predict margin and total separately**, then convert them to a score. Both use
   ridge regression, a linear model that resists overfitting.
5. **Turn a prediction into odds** by resampling the model's own past errors
   20,000 times per game.
6. **Adjust for injuries.** The cost of losing a player is the gap between his
   league rank at his position and his backup's.

![Power ratings](results/power_ratings.png)

## Run it

Needs Python 3.9 or newer. The first download is about 150 MB.

```
pip install -r requirements.txt
python -m nfl_model download
python -m nfl_model backtest
python -m nfl_model ratings
python -m nfl_model predict --week 17
```

From Python or a notebook opened in this folder:

```python
from nfl_model.cli import main

main(["predict", "--week", "17"])
```

`python scripts/make_results.py` rebuilds everything in `results/`, and
`python -m pytest` runs the tests.

## Layout

| Path | What it does |
|---|---|
| `nfl_model/data.py` | Downloads and prepares schedules and play-by-play |
| `nfl_model/features.py` | Turns plays into team stats and matchup features |
| `nfl_model/ratings.py` | Schedule-adjusted team ratings |
| `nfl_model/model.py` | Training, backtesting, forecasting, simulation |
| `nfl_model/injuries.py`, `weather.py` | Live injury and forecast adjustments |
| `nfl_model/report.py`, `cli.py` | Scoring, tables and commands |
| `results/held_out_predictions.csv` | Every held-out forecast next to the real score |
| `tests/` | Checks, including one that future games cannot affect past forecasts |

## Limits

- Injury values are informed estimates, not fitted to data, and are not part of the
  results above. If a player has been out for weeks, the ratings already reflect some
  of his absence, so the adjustment can count part of it twice.
- The backtest uses recorded game weather; a live forecast has to use a weather
  prediction.
- Simulated scores do not favor common football margins such as 3 and 7.

## Data

Play-by-play, schedules, injuries and depth charts come from
[nflverse](https://github.com/nflverse/nflverse-data). Weather forecasts come from
[Open-Meteo](https://open-meteo.com).
