"""Play-by-play -> per-team game stats -> pre-game matchup features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

# Each metric gets an opponent-adjusted offense and defense rating.
RATED = ["epa", "pass_epa", "rush_epa", "success", "early_epa",
         "explosive", "sack_rate", "xto_rate"]

# Tendencies that are averaged per team without an opponent adjustment.
TENDENCIES = {"sec_per_play": 28.0, "drives": 11.0, "fg_oe": 0.0, "plays": 60.0}

MARGIN_FEATURES = [f"d_{m}" for m in RATED] + [
    "d_fg_oe", "rest_diff", "home_short_week", "away_short_week", "home_off_bye",
    "away_off_bye", "away_travel", "tz_shift_away", "div_game", "d_data",
]
TOTAL_FEATURES = [f"s_{m}" for m in RATED if m != "sack_rate"] + [
    "s_sec_per_play", "s_drives", "s_plays", "dome", "wind", "temp", "div_game", "rest_sum",
]


def team_game_stats(pbp: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per team per game: what its offense did while the game was competitive."""
    keep = (pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()
            & pbp["posteam"].notna() & pbp["defteam"].notna())
    for flag in ("qb_kneel", "qb_spike", "two_point_attempt"):
        keep &= pbp[flag].fillna(0) != 1
    plays = pbp.loc[keep].copy()

    is_pass, is_run = plays["play_type"] == "pass", plays["play_type"] == "run"
    dropback = plays["qb_dropback"].fillna(0) == 1
    plays["epa_pass"] = plays["epa"].where(dropback)
    plays["epa_rush"] = plays["epa"].where(~dropback)
    plays["epa_early"] = plays["epa"].where(plays["down"].isin([1, 2]))
    plays["explosive"] = ((is_pass & (plays["yards_gained"] >= 15))
                          | (is_run & (plays["yards_gained"] >= 10))).astype(float)
    plays["sack_db"] = plays["sack"].fillna(0).where(dropback)
    plays["int_db"] = plays["interception"].fillna(0).where(dropback)
    plays["fumble"] = plays["fumble"].fillna(0)

    # Use `wp`, not `vegas_wp`: the latter starts from the betting line, so a
    # heavy favorite can sit above 95% from kickoff and lose the whole game.
    wp = plays["wp"]
    competitive = plays[wp.between(cfg.wp_low, cfg.wp_high) | wp.isna()]

    out = competitive.groupby(["game_id", "posteam", "defteam"]).agg(
        epa=("epa", "mean"), pass_epa=("epa_pass", "mean"), rush_epa=("epa_rush", "mean"),
        success=("success", "mean"), early_epa=("epa_early", "mean"),
        explosive=("explosive", "mean"), sack_rate=("sack_db", "mean"),
        int_rate=("int_db", "mean"), fumble_rate=("fumble", "mean"), plays=("epa", "size"),
    ).reset_index().rename(columns={"posteam": "team", "defteam": "opponent"})

    # Fumble recoveries are close to a coin flip, so every fumble counts as half
    # a turnover instead of using fumbles lost.
    out["xto_rate"] = out["int_rate"].fillna(0) + 0.5 * out["fumble_rate"]

    drives = (pbp.dropna(subset=["posteam", "drive"]).groupby(["game_id", "posteam"])["drive"]
              .nunique().rename("drives").reset_index().rename(columns={"posteam": "team"}))
    return (out.merge(_neutral_pace(plays), on=["game_id", "team"], how="left")
               .merge(drives, on=["game_id", "team"], how="left")
               .merge(_kicking(pbp), on=["game_id", "team"], how="left")
               .fillna({"fg_oe": 0.0}))


def _neutral_pace(plays: pd.DataFrame) -> pd.DataFrame:
    """Median seconds between snaps on the same drive, quarters 1-3, within 10 points."""
    d = plays[(plays["score_differential"].abs() <= 10) & (plays["qtr"] <= 3)]
    d = d.sort_values(["game_id", "posteam", "game_seconds_remaining"],
                      ascending=[True, True, False])
    gap = -d.groupby(["game_id", "posteam", "drive"])["game_seconds_remaining"].diff()
    d = d.assign(sec_per_play=gap)[gap.between(5, 60)]
    return (d.groupby(["game_id", "posteam"])["sec_per_play"].median().reset_index()
             .rename(columns={"posteam": "team"}))


def _kicking(pbp: pd.DataFrame) -> pd.DataFrame:
    """Field goals made above expectation, given each kick's difficulty."""
    fg = pbp[pbp["field_goal_result"].notna() & pbp["posteam"].notna()]
    oe = (fg["field_goal_result"] == "made").astype(float) - fg["fg_prob"].fillna(0.85)
    return (fg.assign(fg_oe=oe).groupby(["game_id", "posteam"])["fg_oe"].sum().reset_index()
              .rename(columns={"posteam": "team"}))


def matchup_features(games: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Combine team ratings with game context.

    A team's expected output is its offense rating minus the opponent's defense
    rating. The difference between the two teams (d_*) drives the margin; the
    sum (s_*) drives the total. `ratings` is keyed by (season, week, team) and
    must hold ratings computed before that week began.
    """
    key = ["season", "week"]
    home = ratings.rename(columns={c: f"h_{c}" for c in ratings if c not in key + ["team"]})
    away = ratings.rename(columns={c: f"a_{c}" for c in ratings if c not in key + ["team"]})
    df = (games.merge(home, left_on=key + ["home_team"], right_on=key + ["team"],
                      validate="many_to_one").drop(columns="team")
               .merge(away, left_on=key + ["away_team"], right_on=key + ["team"],
                      validate="many_to_one").drop(columns="team"))

    new = {}
    for m in RATED:
        home_edge = df[f"h_off_{m}"] - df[f"a_def_{m}"]
        away_edge = df[f"a_off_{m}"] - df[f"h_def_{m}"]
        new[f"d_{m}"], new[f"s_{m}"] = home_edge - away_edge, home_edge + away_edge
    new["d_fg_oe"] = df["h_fg_oe"] - df["a_fg_oe"]
    new["d_data"] = df["h_eff_games"] - df["a_eff_games"]
    for m in ("sec_per_play", "drives", "plays"):
        new[f"s_{m}"] = df[f"h_{m}"] + df[f"a_{m}"]
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

    features = MARGIN_FEATURES + TOTAL_FEATURES
    if not np.isfinite(df[features].to_numpy(float)).all():
        bad = [c for c in features if not np.isfinite(df[c].astype(float)).all()]
        raise ValueError(f"Missing values in features: {bad}")
    return df
