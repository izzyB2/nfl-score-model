"""Kickoff weather from Open-Meteo (free, no API key), cached on disk."""

from __future__ import annotations

import json
import time
from typing import Optional, Tuple
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from .config import DEFAULT_TEMP_F, DEFAULT_WIND_MPH, TEAM_GEO, Config

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HORIZON_DAYS = 15


class Weather:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.path = cfg.data_dir / "weather_cache.json"
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.offline = False

    def at_kickoff(self, home_team: str, gameday: str, gametime) -> Tuple[float, float, str]:
        """(wind mph, temperature F, source). Falls back to typical conditions."""
        days_out = (pd.Timestamp(gameday) - pd.Timestamp.now().normalize()).days
        if 0 <= days_out <= HORIZON_DAYS:
            hour = int(str(gametime).split(":")[0]) if ":" in str(gametime) else 13
            hit = self._forecast(home_team, gameday, hour)
            if hit:
                return hit[0], hit[1], "forecast"
        return DEFAULT_WIND_MPH, DEFAULT_TEMP_F, "default"

    def _forecast(self, team: str, gameday: str, hour: int) -> Optional[list]:
        key = f"{team}|{gameday}|{hour}"
        entry = self.cache.get(key)
        if entry and time.time() - entry["at"] < self.cfg.weather_ttl_hours * 3600:
            return entry["value"]
        if self.offline:
            return None
        lat, lon, _ = TEAM_GEO[team]
        query = urlencode({
            "latitude": lat, "longitude": lon, "start_date": gameday, "end_date": gameday,
            "hourly": "temperature_2m,wind_speed_10m", "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph", "timezone": "America/New_York",   # kickoffs are ET
        })
        try:
            with urlopen(f"{FORECAST_URL}?{query}", timeout=self.cfg.weather_timeout) as r:
                hourly = json.load(r)["hourly"]
            i = hourly["time"].index(f"{gameday}T{hour:02d}:00")
            value = [float(hourly["wind_speed_10m"][i]), float(hourly["temperature_2m"][i])]
        except (OSError, KeyError, ValueError, TypeError) as e:
            print(f"[weather] forecast unavailable ({type(e).__name__}); using typical conditions")
            self.offline = True
            return None
        self.cache[key] = {"at": time.time(), "value": value}
        self.path.write_text(json.dumps(self.cache))
        return value
