"""Score model: margin and total regressions on pre-game ratings."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import Config
from .features import MARGIN_FEATURES, RATED, TOTAL_FEATURES, matchup_features, team_game_stats
from .linear import Ridge
from .ratings import ratings_as_of, ratings_by_week


class NFLModel:
    """
    model = NFLModel(cfg, pbp, games)
    history = model.backtest(first_season=2021)
    model.predict(season=2026, week=17)
    """

    def __init__(self, cfg: Config, pbp: pd.DataFrame, games: pd.DataFrame,
                 stats: Optional[pd.DataFrame] = None):
        self.cfg = cfg
        self.games = games
        self.pbp = pbp
        if stats is None:
            stats = team_game_stats(pbp, cfg)
        info = games[["game_id", "season", "week", "game_date", "home_team"]]
        stats = stats.merge(info, on="game_id", validate="many_to_one")
        stats["is_home"] = (stats["team"] == stats["home_team"]).astype(int)
        self.stats = stats

        self.played = games[games["margin"].notna()]
        weekly = ratings_by_week(self.stats, self.played, cfg)
        self.features = matchup_features(self.played, weekly).sort_values("game_date")

    # ------------------------------------------------------------ fitting

    def _fit(self, train: pd.DataFrame):
        if len(train) < self.cfg.min_train_games:
            raise ValueError(f"Only {len(train)} earlier games to learn from; "
                             f"need {self.cfg.min_train_games}. Load more seasons.")
        return (Ridge.fit(train[MARGIN_FEATURES], train["margin"], self.cfg.ridge_margin),
                Ridge.fit(train[TOTAL_FEATURES], train["total"], self.cfg.ridge_total))

    @staticmethod
    def _score(margin_fit: Ridge, total_fit: Ridge, rows: pd.DataFrame) -> pd.DataFrame:
        margin = margin_fit.predict(rows[MARGIN_FEATURES])
        # At a neutral site, take back the edge the model gives every home team.
        home_edge = margin_fit.predict(np.zeros((1, len(MARGIN_FEATURES))))[0]
        margin = margin - home_edge * rows["neutral"].to_numpy()
        return rows.assign(pred_margin=margin, pred_total=total_fit.predict(rows[TOTAL_FEATURES]))

    def backtest(self, first_season: int, last_season: int = 9999) -> pd.DataFrame:
        """Forecast each week using only games played before that week began."""
        f = self.features
        weeks = f[f["season"].between(first_season, last_season)].groupby(["season", "week"])
        out = []
        for _, rows in weeks:
            train = f[f["game_date"] < rows["game_date"].min()]
            out.append(self._score(*self._fit(train), rows))
        return pd.concat(out).sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # --------------------------------------------------------- forecasting

    def predict(self, season: int, week: int, history: pd.DataFrame,
                injuries: Optional[Dict[str, float]] = None,
                slate: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Forecast one week.

        history:  output of backtest(); its errors drive the simulated ranges.
        injuries: points to add to a team's expected score, e.g. {"BUF": -5.0}.
        slate:    schedule rows with live weather filled in (default: self.games).
        """
        if slate is None:
            slate = self.games[(self.games["season"] == season) & (self.games["week"] == week)]
        if slate.empty:
            raise ValueError(f"No games found for {season} week {week}.")
        start = slate["game_date"].min()
        teams = sorted(set(self.games["home_team"]) | set(self.games["away_team"]))
        ratings = ratings_as_of(self.stats, start, season, teams, self.cfg)
        rows = matchup_features(slate, ratings.assign(season=season, week=week))

        fits = self._fit(self.features[self.features["game_date"] < start])
        pred = self._score(*fits, rows)
        adj = injuries or {}
        home, away = (pred[c].map(adj).fillna(0.0) for c in ("home_team", "away_team"))
        pred["pred_margin"] += home - away
        pred["pred_total"] += home + away
        pred["edge"] = pred["pred_margin"] - pred["spread_line"]
        errors = history[history["game_date"] < start]
        return self._simulate(pred, errors)

    def _simulate(self, pred: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        """
        Win, cover and over probabilities from resampled past forecast errors.

        Margin and total errors are drawn as pairs from the same past game, so
        their real spread and correlation carry over.
        """
        rng = np.random.default_rng(self.cfg.seed)
        errors = np.column_stack([history["margin"] - history["pred_margin"],
                                  history["total"] - history["pred_total"]])
        errors = errors - errors.mean(axis=0)     # spread only; no systematic shift
        draws = errors[rng.integers(0, len(errors), self.cfg.n_sims)]
        rows = []
        for g in pred.itertuples():
            margin = np.rint(g.pred_margin + draws[:, 0])
            total = np.rint(g.pred_total + draws[:, 1])
            rows.append({
                "home_win_prob": share_above(margin, 0),
                "home_cover_prob": share_above(margin, g.spread_line),
                "over_prob": share_above(total, g.total_line),
                "margin_p5": np.percentile(margin, 5), "margin_p95": np.percentile(margin, 95),
            })
        out = pd.concat([pred.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
        out["home_pts"] = (out["pred_total"] + out["pred_margin"]) / 2
        out["away_pts"] = (out["pred_total"] - out["pred_margin"]) / 2
        return out

    # ------------------------------------------------------------- ratings

    def power_ratings(self, as_of: Optional[str] = None) -> pd.DataFrame:
        """Points better than an average team on a neutral field."""
        last = self.played["game_date"].max()
        when = pd.Timestamp(as_of) if as_of else last + pd.Timedelta(days=1)
        season = int(self.played.loc[self.played["game_date"] < when, "season"].max())
        teams = sorted(set(self.games["home_team"]) | set(self.games["away_team"]))
        r = ratings_as_of(self.stats, when, season, teams, self.cfg)
        margin_fit, _ = self._fit(self.features[self.features["game_date"] < when])

        X = pd.DataFrame(0.0, index=r.index, columns=MARGIN_FEATURES)
        parts = {}
        for side in ("off", "def"):
            S = X.copy()
            for m in RATED:
                S[f"d_{m}"] = r[f"{side}_{m}"] - r[f"{side}_{m}"].mean()
            parts[side] = (S.to_numpy() / margin_fit.scale) @ margin_fit.coef
        table = pd.DataFrame({"team": r["team"], "rating": parts["off"] + parts["def"],
                              "offense": parts["off"], "defense": parts["def"],
                              "off_epa": r["off_epa"], "def_epa": r["def_epa"]})
        table = table.sort_values("rating", ascending=False).reset_index(drop=True)
        table.index += 1
        return table


def share_above(draws: np.ndarray, line: float) -> float:
    """P(draw > line) with exact ties (a push) split evenly. NaN without a line."""
    if pd.isna(line):
        return np.nan
    return float((draws > line).mean() + 0.5 * (draws == line).mean())
