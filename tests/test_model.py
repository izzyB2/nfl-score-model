"""Tests run on a small synthetic league; no downloads needed."""

import numpy as np
import pandas as pd
import pytest

from nfl_model import injuries as inj
from nfl_model.config import TEAM_GEO, Config
from nfl_model.data import haversine_km, prepare_games
from nfl_model.features import MARGIN_FEATURES, RATED, TENDENCIES, TOTAL_FEATURES
from nfl_model.linear import Ridge
from nfl_model.model import NFLModel, share_above
from nfl_model.ratings import opponent_adjust
from nfl_model.report import against_the_spread, week_table

TEAMS = sorted(TEAM_GEO)


def make_league(seasons=(2021, 2022, 2023), weeks=12, seed=0):
    """Schedule plus per-game team stats driven by a hidden team strength."""
    rng = np.random.default_rng(seed)
    strength = dict(zip(TEAMS, rng.normal(0, 0.12, len(TEAMS))))
    games, stats = [], []
    for season in seasons:
        for week in range(1, weeks + 1):
            day = pd.Timestamp(f"{season}-09-07") + pd.Timedelta(weeks=week - 1)
            order = rng.permutation(TEAMS)
            for home, away in zip(order[::2], order[1::2]):
                gid = f"{season}_{week:02d}_{away}_{home}"
                edge = strength[home] - strength[away]
                margin = np.rint(35 * edge + 2 + rng.normal(0, 7))
                total = max(np.rint(rng.normal(45, 8)), abs(margin))
                games.append(dict(
                    game_id=gid, season=season, week=week, gameday=str(day.date()),
                    gametime="13:00", home_team=home, away_team=away, location="Home",
                    home_score=(total + margin) / 2, away_score=(total - margin) / 2,
                    home_rest=7, away_rest=7, div_game=0, roof="outdoors", temp=60.0, wind=5.0,
                    spread_line=np.rint(35 * edge + 2), total_line=45.0))
                for team, opp, sign in ((home, away, 1), (away, home, -1)):
                    row = {m: sign * edge + rng.normal(0, 0.1) for m in RATED}
                    stats.append(dict(game_id=gid, team=team, opponent=opp, **row,
                                      **{**TENDENCIES, "plays": 60.0}))
    return pd.DataFrame(games), pd.DataFrame(stats), strength


@pytest.fixture(scope="module")
def league():
    return make_league()


def build(games, stats, **kw):
    cfg = Config(min_train_games=150, ridge_margin=10, ridge_total=10, ridge_team=5, **kw)
    return NFLModel(cfg, None, prepare_games(games), stats)


def test_future_results_cannot_change_past_forecasts(league):
    games, stats, _ = league
    before = build(games, stats).backtest(2022, 2022)

    changed, late = games.copy(), games["season"] == 2023
    changed.loc[late, ["home_score", "away_score"]] = [99, 0]
    stats2 = stats.copy()
    stats2.loc[stats2["game_id"].isin(games.loc[late, "game_id"]), RATED] = 5.0
    after = build(changed, stats2).backtest(2022, 2022)
    pd.testing.assert_series_equal(before["pred_margin"], after["pred_margin"])


def test_forecast_matches_backtest_for_the_same_week(league):
    """Training and live forecasting must build identical features."""
    games, stats, _ = league
    model = build(games, stats)
    history = model.backtest(2022)
    live = model.predict(2023, 6, history).sort_values("game_id")
    past = history[(history["season"] == 2023) & (history["week"] == 6)].sort_values("game_id")
    np.testing.assert_allclose(live["pred_margin"], past["pred_margin"])
    np.testing.assert_allclose(live["pred_total"], past["pred_total"])


def test_model_recovers_team_strength(league):
    games, stats, strength = league
    ratings = build(games, stats).power_ratings().set_index("team")["rating"]
    assert ratings.corr(pd.Series(strength), method="spearman") > 0.9


def test_opponent_adjustment_credits_a_hard_schedule():
    # Teams 0 and 1 produce the same raw number, but 0 faced the tough defense.
    off = np.array([0, 1, 2, 2, 3, 3] * 10)
    dfn = np.array([2, 3, 2, 3, 2, 3] * 10)
    value = np.array([0.1, 0.1, -0.2, 0.2, -0.2, 0.2] * 10)
    n = len(value)
    home = np.random.default_rng(0).integers(0, 2, n).astype(float)
    offense, _ = opponent_adjust(value, home, off, dfn, np.ones(n), 4, ridge=0.1)
    assert offense[0] > offense[1] + 0.2


def test_injury_points_move_margin_and_total(league):
    games, stats, _ = league
    model = build(games, stats)
    history = model.backtest(2022)
    base = model.predict(2023, 6, history)
    home = base["home_team"].iloc[0]
    hurt = model.predict(2023, 6, history, injuries={home: -5.0})
    assert hurt["pred_margin"].iloc[0] == pytest.approx(base["pred_margin"].iloc[0] - 5)
    assert hurt["pred_total"].iloc[0] == pytest.approx(base["pred_total"].iloc[0] - 5)


def test_cover_probability_uses_the_right_side_of_the_line():
    draws = np.array([10.0] * 60 + [0.0] * 40)          # home wins by 10 in 60% of runs
    assert share_above(draws, 3) == pytest.approx(0.6)  # home favored by 3: covers 60%
    assert share_above(draws, -3) == pytest.approx(1.0) # home getting 3: always covers
    assert share_above(draws, 10) == pytest.approx(0.3) # push counts half
    assert np.isnan(share_above(draws, np.nan))


def test_table_shows_home_favorite_as_negative(league):
    games, stats, _ = league
    model = build(games, stats)
    pred = model.predict(2023, 6, model.backtest(2022))
    table = week_table(pred).set_index("Matchup")
    g = pred.loc[pred["spread_line"].idxmax()]
    assert table.loc[f"{g.away_team} @ {g.home_team}", "Mkt line"] < 0


def test_against_the_spread_record():
    bt = pd.DataFrame({"pred_margin": [7, 7, -4, 3.5], "spread_line": [3, 3, 1, 3],
                       "margin": [10, 3, 5, 20]})
    assert against_the_spread(bt) == {"wins": 1, "losses": 1, "win_pct": 0.5}


def test_ridge_matches_least_squares_without_penalty():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3)) * [1, 10, 100]
    y = 5 + X @ [2, -0.3, 0.01]
    np.testing.assert_allclose(Ridge.fit(X, y, 0.0).predict(X), y)


def test_neutral_site_removes_travel():
    games, _, _ = make_league(seasons=(2021,), weeks=1)
    games["location"] = "Neutral"
    g = prepare_games(games)
    assert (g["away_travel"] == 0).all() and (g["tz_shift_away"] == 0).all()


def test_haversine_new_york_to_los_angeles():
    ny, la = np.array([[40.71, -74.01]]), np.array([[34.05, -118.24]])
    assert haversine_km(ny, la)[0] == pytest.approx(3936, rel=0.01)


def test_feature_lists_have_no_duplicates():
    for features in (MARGIN_FEATURES, TOTAL_FEATURES):
        assert len(features) == len(set(features))


def test_injured_starter_dropped_on_chart_is_still_valued_as_starter(tmp_path):
    charts = []
    for day, order in (("2026-10-01", ["Star", "Backup", "Third"]),
                       ("2026-10-08", ["Star", "Backup", "Third"]),
                       ("2026-10-15", ["Backup", "Third", "Star"])):   # hurt, moved to the bottom
        charts += [dict(dt=f"{day}T12:00:00Z", team="BUF", player_name=n, gsis_id=n,
                        pos_abb="LT", pos_slot=1, pos_rank=i) for i, n in enumerate(order, 1)]
    pd.DataFrame(charts).to_csv(tmp_path / "depth_charts_2026.csv", index=False)
    pd.DataFrame([dict(season=2026, week=7, team="BUF", gsis_id="Star", full_name="Star",
                       position="T", report_status="Out")]
                 ).to_csv(tmp_path / "injuries_2026.csv", index=False)
    pbp = pd.DataFrame(columns=["qb_dropback", "play_type", "epa", "passer_id",
                                "rusher_id", "receiver_id"])
    report = inj.injury_report(tmp_path, 2026, 7, pd.Timestamp("2026-10-16"), pbp)
    row = report.iloc[0]
    assert (row["backup"], row["rank"], row["backup_rank"]) == ("Backup", 16, 48)
    assert row["points"] < 0


def test_team_injury_total_is_capped():
    report = pd.DataFrame({"team": "NYJ", "pos": ["DE"] * 12 + ["QB"], "points": [-1.0] * 12 + [-7.0]})
    assert inj.team_adjustments(report) == {"NYJ": -10.0}
