"""Opponent-adjusted team ratings, always computed from earlier games only."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .config import Config
from .features import RATED, TENDENCIES

MIN_HISTORY = 40    # team-games needed before ratings mean anything


def opponent_adjust(value, home, off_idx, def_idx, weight, n_teams: int,
                    ridge: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit  value = average + home + offense[team] + defense[opponent]  jointly.

    Every offense is judged against the defenses it actually faced. The ridge
    penalty pulls teams with little data toward league average.
    """
    n, k = len(value), n_teams
    X = np.zeros((n, 2 + 2 * k))
    X[:, 0], X[:, 1] = 1.0, home
    X[np.arange(n), 2 + off_idx] = 1.0
    X[np.arange(n), 2 + k + def_idx] = 1.0
    penalty = np.diag([0.0, 0.0] + [ridge] * (2 * k))
    beta = np.linalg.solve(X.T @ (X * weight[:, None]) + penalty, X.T @ (weight * value))
    return beta[2:2 + k], beta[2 + k:]


def ratings_as_of(stats: pd.DataFrame, as_of: pd.Timestamp, season: int,
                  teams: List[str], cfg: Config) -> pd.DataFrame:
    """Ratings for every team using only games played before `as_of`."""
    out = pd.DataFrame({"team": teams, "games": 0, "eff_games": 0.0})
    for m in RATED:
        out[f"off_{m}"] = out[f"def_{m}"] = 0.0
    for m, default in TENDENCIES.items():
        out[m] = default

    age = (as_of - stats["game_date"]).dt.days
    hist = stats[(age > 0) & (age <= cfg.lookback_days)]
    if len(hist) < MIN_HISTORY:
        return out

    decay = (0.5 ** (age.loc[hist.index] / cfg.half_life_days)
             * cfg.season_damp ** (season - hist["season"]).clip(lower=0))
    by_team = decay.groupby(hist["team"])
    out["games"] = out["team"].map(by_team.size()).fillna(0).astype(int)
    out["eff_games"] = out["team"].map(by_team.sum()).fillna(0.0)

    index = {t: i for i, t in enumerate(teams)}
    off_idx = hist["team"].map(index).to_numpy()
    def_idx = hist["opponent"].map(index).to_numpy()
    home = hist["is_home"].to_numpy(float)
    weight = (decay * np.sqrt(hist["plays"])).to_numpy()
    for m in RATED:
        v = hist[m].to_numpy(float)
        ok = np.isfinite(v)
        off, dfn = opponent_adjust(v[ok], home[ok], off_idx[ok], def_idx[ok],
                                   weight[ok], len(teams), cfg.ridge_team)
        out[f"off_{m}"] = off
        out[f"def_{m}"] = -dfn       # flipped: positive = suppresses the stat

    for m, default in TENDENCIES.items():
        ok = hist[m].notna()
        num = (hist[m] * decay)[ok].groupby(hist["team"][ok]).sum()
        avg = num / decay[ok].groupby(hist["team"][ok]).sum()
        out[m] = out["team"].map(avg).fillna(default)
    return out


def ratings_by_week(stats: pd.DataFrame, games: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Ratings as they stood before the first kickoff of every (season, week)."""
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    starts = games.groupby(["season", "week"])["game_date"].min()
    return pd.concat([
        ratings_as_of(stats, start, season, teams, cfg).assign(season=season, week=week)
        for (season, week), start in starts.items()
    ], ignore_index=True)
