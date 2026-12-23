"""Settings and constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple


@dataclass
class Config:
    data_dir: Path = Path("data")

    # Plays outside this win-probability band are left out of the efficiency
    # stats (garbage time). Final scores always count in full.
    wp_low: float = 0.05
    wp_high: float = 0.95

    # Team ratings (these and the ridge penalties below were tuned on 2021-2023)
    half_life_days: float = 240.0  # a game this old counts half as much
    season_damp: float = 0.75     # extra discount per season back (roster turnover)
    ridge_team: float = 60.0       # shrinkage of team ratings toward league average
    lookback_days: int = 900

    # Score models
    ridge_margin: float = 600.0
    ridge_total: float = 600.0

    # Backtest
    min_train_games: int = 250

    # Simulation
    n_sims: int = 20_000
    seed: int = 42

    # Live weather
    weather_ttl_hours: float = 6.0
    weather_timeout: float = 10.0

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)


# Franchise moves: older schedule rows use the old codes.
TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}

# team -> (stadium latitude, longitude, standard UTC offset)
TEAM_GEO: Dict[str, Tuple[float, float, int]] = {
    "ARI": (33.5276, -112.2626, -7), "ATL": (33.7554, -84.4008, -5),
    "BAL": (39.2780, -76.6227, -5), "BUF": (42.7738, -78.7870, -5),
    "CAR": (35.2258, -80.8528, -5), "CHI": (41.8623, -87.6167, -6),
    "CIN": (39.0955, -84.5161, -5), "CLE": (41.5061, -81.6995, -5),
    "DAL": (32.7473, -97.0945, -6), "DEN": (39.7439, -105.0201, -7),
    "DET": (42.3400, -83.0456, -5), "GB": (44.5013, -88.0622, -6),
    "HOU": (29.6847, -95.4107, -6), "IND": (39.7601, -86.1639, -5),
    "JAX": (30.3239, -81.6373, -5), "KC": (39.0490, -94.4839, -6),
    "LA": (33.9535, -118.3392, -8), "LAC": (33.9535, -118.3392, -8),
    "LV": (36.0909, -115.1833, -8), "MIA": (25.9580, -80.2389, -5),
    "MIN": (44.9736, -93.2575, -6), "NE": (42.0909, -71.2643, -5),
    "NO": (29.9511, -90.0812, -6), "NYG": (40.8135, -74.0745, -5),
    "NYJ": (40.8135, -74.0745, -5), "PHI": (39.9008, -75.1675, -5),
    "PIT": (40.4468, -80.0158, -5), "SEA": (47.5952, -122.3316, -8),
    "SF": (37.4033, -121.9694, -8), "TB": (27.9759, -82.5033, -5),
    "TEN": (36.1665, -86.7713, -6), "WAS": (38.9077, -76.8645, -5),
}

INDOOR_ROOFS = {"dome", "closed"}
DEFAULT_WIND_MPH = 7.0
DEFAULT_TEMP_F = 60.0
INDOOR_TEMP_F = 70.0
