"""Scoring forecasts and printing tables."""

from __future__ import annotations

from math import erf
from typing import Dict

import numpy as np
import pandas as pd


def win_prob(margin, sd: float) -> np.ndarray:
    """Chance the home team wins, given a predicted margin and its typical error."""
    z = np.asarray(margin, float) / (sd * np.sqrt(2))
    return 0.5 * (1 + np.vectorize(erf)(z))


def score_margin(actual, pred, sd: float) -> Dict[str, float]:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    decided = actual != 0
    p, y = win_prob(pred, sd)[decided], (actual > 0).astype(float)[decided]
    return {
        "margin_mae": np.abs(actual - pred).mean(),
        "winner_pct": ((p > 0.5) == (y == 1)).mean(),
        "brier": ((p - y) ** 2).mean(),
    }


def compare(test: pd.DataFrame, tune: pd.DataFrame) -> pd.DataFrame:
    """
    Model vs. a simple baseline vs. the closing line on the same games.

    The baseline and the typical error size behind each win probability come
    from the `tune` seasons, never from the games being scored.
    """
    def row(margin_t, margin_v, total_v):
        out = score_margin(test["margin"], margin_v, float(np.std(tune["margin"] - margin_t)))
        out["total_mae"] = float(np.abs(test["total"] - total_v).mean())
        return out

    home = tune["margin"].mean()
    rows = {
        "Always pick the home team": row(home, home + 0 * test["margin"], tune["total"].mean()),
        "This model": row(tune["pred_margin"], test["pred_margin"], test["pred_total"]),
        "Closing betting line": row(tune["spread_line"], test["spread_line"], test["total_line"]),
    }
    return pd.DataFrame(rows).T[["winner_pct", "margin_mae", "total_mae", "brier"]]


def best_share(actual, model, market) -> float:
    """Weight on the model, 0 to 1, that minimizes error when averaged with the line."""
    grid = np.linspace(0, 1, 21)
    return float(grid[np.argmin([np.abs(actual - (w * model + (1 - w) * market)).mean()
                                 for w in grid])])


def against_the_spread(bt: pd.DataFrame, min_edge: float = 2.0) -> Dict[str, float]:
    """Record when siding with the model wherever it disagrees with the line."""
    edge = bt["pred_margin"] - bt["spread_line"]
    result = (bt["margin"] - bt["spread_line"]) * np.sign(edge)
    result = result[edge.abs() >= min_edge]
    wins, losses = int((result > 0).sum()), int((result < 0).sum())
    return {"wins": wins, "losses": losses, "win_pct": wins / max(wins + losses, 1)}


def calibration(bt: pd.DataFrame, sd: float) -> pd.DataFrame:
    d = bt[bt["margin"] != 0]
    p = win_prob(d["pred_margin"], sd)
    bins = pd.cut(p, [0, .3, .4, .5, .6, .7, .8, 1])
    return (pd.DataFrame({"predicted": p, "actual": (d["margin"] > 0).to_numpy(float)})
            .groupby(bins, observed=True)
            .agg(games=("actual", "size"), predicted=("predicted", "mean"),
                 actual=("actual", "mean")))


def week_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Display table. Lines use betting convention: negative = home team favored."""
    home_fav = pred["home_win_prob"] >= 0.5
    table = pd.DataFrame({
        "Matchup": pred["away_team"] + " @ " + pred["home_team"],
        "Score": [f"{a:.0f}-{h:.0f}" for a, h in zip(pred["away_pts"], pred["home_pts"])],
        "Pick": pred["home_team"].where(home_fav, pred["away_team"]),
        "Win%": 100 * pred["home_win_prob"].where(home_fav, 1 - pred["home_win_prob"]),
        "Line": -pred["pred_margin"],
        "Total": pred["pred_total"],
        "90% margin": [f"{lo:+.0f} to {hi:+.0f}"
                       for lo, hi in zip(pred["margin_p5"], pred["margin_p95"])],
    })
    if pred["spread_line"].notna().any():
        table["Mkt line"] = -pred["spread_line"]
        table["Edge"] = pred["edge"]
        table["Home cover%"] = 100 * pred["home_cover_prob"]
    if pred["total_line"].notna().any():
        table["Mkt total"] = pred["total_line"]
        table["Over%"] = 100 * pred["over_prob"]
    return table.sort_values("Win%", ascending=False).reset_index(drop=True)


def print_table(df: pd.DataFrame, index: bool = False) -> None:
    signed = {"Line", "Mkt line", "Edge", "rating", "offense", "defense"}
    fmt = {c: (lambda v, s=c in signed: "" if pd.isna(v) else f"{v:+.1f}" if s else f"{v:.1f}")
           for c in df.select_dtypes("number")}
    for c in ("off_epa", "def_epa"):
        if c in df:
            fmt[c] = "{:+.3f}".format
    print(df.to_string(index=index, formatters=fmt))
