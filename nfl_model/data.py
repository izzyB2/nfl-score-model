"""Downloading and loading nflverse data (https://github.com/nflverse)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable, List
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .config import (DEFAULT_TEMP_F, DEFAULT_WIND_MPH, INDOOR_ROOFS, INDOOR_TEMP_F,
                     TEAM_ALIASES, TEAM_GEO)

BASE_URL = "https://github.com/nflverse/nflverse-data/releases/download"

PBP_COLUMNS = [
    "game_id", "play_id", "season", "week", "posteam", "defteam", "play_type", "epa",
    "yards_gained", "qb_dropback", "sack", "success", "down", "interception", "fumble",
    "qb_kneel", "qb_spike", "two_point_attempt", "wp", "drive",
    "game_seconds_remaining", "score_differential", "qtr", "field_goal_result",
    "fg_prob", "passer", "rusher", "receiver", "passer_id", "rusher_id", "receiver_id",
]


# ---------------------------------------------------------------- download

def download(url: str, dest: Path, timeout: float = 180.0) -> Path:
    """Stream a file to disk; a failed download never leaves a partial file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urlopen(Request(url, headers={"User-Agent": "nfl-score-model"}),
                     timeout=timeout) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def pbp_path(data_dir: Path, season: int) -> Path:
    return Path(data_dir) / f"pbp_{season}.csv.gz"


def download_all(data_dir: Path, seasons: Iterable[int], refresh: Iterable[int] = ()) -> None:
    """Fetch the schedule and any missing play-by-play seasons."""
    data_dir, refresh = Path(data_dir), set(refresh)
    print("schedule ...")
    download(f"{BASE_URL}/schedules/games.csv", data_dir / "games.csv")
    for season in seasons:
        dest = pbp_path(data_dir, season)
        if dest.exists() and season not in refresh:
            print(f"play-by-play {season}: already downloaded")
            continue
        print(f"play-by-play {season} ...")
        download(f"{BASE_URL}/pbp/play_by_play_{season}.csv.gz", dest)


# -------------------------------------------------------------------- load

def load_pbp(data_dir: Path, seasons: Iterable[int]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for season in seasons:
        path = pbp_path(data_dir, season)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run: python -m nfl_model download --seasons {season}")
        frames.append(pd.read_csv(path, usecols=lambda c: c in PBP_COLUMNS, low_memory=False))
    pbp = pd.concat(frames, ignore_index=True)
    for col in ("posteam", "defteam"):
        pbp[col] = pbp[col].replace(TEAM_ALIASES)
    return pbp


def load_games(data_dir: Path, seasons: Iterable[int]) -> pd.DataFrame:
    path = Path(data_dir) / "games.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m nfl_model download")
    games = pd.read_csv(path, low_memory=False)
    return prepare_games(games[games["season"].isin(list(seasons))])


def prepare_games(games: pd.DataFrame) -> pd.DataFrame:
    """
    Add pre-game context to a schedule table.

    Past and future games both go through this function, so the features used to
    train and the features used to forecast cannot drift apart.
    """
    g = games.copy()
    for col in ("home_team", "away_team"):
        g[col] = g[col].replace(TEAM_ALIASES)
    g["game_date"] = pd.to_datetime(g["gameday"])
    g["neutral"] = (g["location"].astype(str).str.lower() == "neutral").astype(int)
    g["dome"] = g["roof"].astype(str).str.lower().isin(INDOOR_ROOFS).astype(int)
    g["div_game"] = pd.to_numeric(g["div_game"], errors="coerce").fillna(0).astype(int)

    # NaN weather here means "unknown"; live forecasts are filled in upstream.
    g["wind"] = np.where(g["dome"] == 1, 0.0,
                         pd.to_numeric(g["wind"], errors="coerce").fillna(DEFAULT_WIND_MPH))
    g["temp"] = np.where(g["dome"] == 1, INDOOR_TEMP_F,
                         pd.to_numeric(g["temp"], errors="coerce").fillna(DEFAULT_TEMP_F))

    for side in ("home", "away"):
        rest = pd.to_numeric(g[f"{side}_rest"], errors="coerce").fillna(7).clip(3, 21)
        g[f"{side}_rest"] = rest
        g[f"{side}_short_week"] = (rest <= 5).astype(int)
        g[f"{side}_off_bye"] = (rest >= 12).astype(int)
    g["rest_diff"] = g["home_rest"] - g["away_rest"]
    g["rest_sum"] = g["home_rest"] + g["away_rest"]

    home = np.array([TEAM_GEO[t] for t in g["home_team"]], dtype=float).reshape(-1, 3)
    away = np.array([TEAM_GEO[t] for t in g["away_team"]], dtype=float).reshape(-1, 3)
    at_home = 1 - g["neutral"].to_numpy()      # home-stadium travel is meaningless otherwise
    g["away_travel"] = at_home * haversine_km(away, home) / 1000.0
    g["tz_shift_away"] = at_home * (home[:, 2] - away[:, 2])   # + = visitor went east

    g["margin"] = g["home_score"] - g["away_score"]
    g["total"] = g["home_score"] + g["away_score"]
    return g.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def haversine_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))
