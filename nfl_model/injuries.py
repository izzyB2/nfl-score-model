"""
Injury adjustments from league positional ranks.

    cost = P(misses) x [value(rank of injured player) - value(rank of his backup)]

QBs, running backs, receivers and tight ends are ranked league-wide by EPA per
play. Other positions have no individual stats in play-by-play, so their rank is
estimated from the depth chart. The value curve is a set of judgment-based
priors, not something fitted to data, and is not part of the backtest.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from .config import TEAM_ALIASES
from .data import BASE_URL, download

# position: (points per game for the best player, how fast value fades with rank,
#            number of league-wide starters)
VALUE: Dict[str, Tuple[float, float, int]] = {
    "QB": (7.0, 16, 32), "RB": (1.2, 20, 32), "WR": (1.6, 40, 96), "TE": (1.0, 24, 32),
    "LT": (1.3, 30, 32), "T": (1.0, 30, 32), "G": (0.8, 50, 64), "C": (0.9, 30, 32),
    "DE": (1.5, 35, 64), "DT": (1.0, 40, 64), "LB": (0.7, 40, 96), "CB": (1.3, 40, 96),
    "S": (0.7, 35, 64), "K": (0.6, 20, 32), "P": (0.25, 20, 32), "FB": (0.1, 20, 32),
    "LS": (0.1, 10, 32),
}
CHART_POSITION = {
    "RT": "T", "LG": "G", "RG": "G", "LDE": "DE", "RDE": "DE", "LDT": "DT", "RDT": "DT",
    "NT": "DT", "WLB": "LB", "SLB": "LB", "MLB": "LB", "LILB": "LB", "RILB": "LB",
    "LCB": "CB", "RCB": "CB", "NB": "CB", "FS": "S", "SS": "S", "PK": "K",
}
MISS_PROB = {"Out": 1.0, "Doubtful": 0.85, "Questionable": 0.35}

# Plays needed to be ranked ahead of small-sample players.
QUALIFY = {"QB": 250, "RB": 100, "WR": 60, "TE": 40}
UNLISTED_DEPTH = 3                      # on the injury report but not the depth chart
MAX_NON_QB, MAX_TOTAL = 4.5, 10.0       # caps on points lost per team


def value_at(position: str, rank: float) -> float:
    top, fade, _ = VALUE[position]
    return top * math.exp(-(rank - 1) / fade)


def rank_from_depth(position: str, depth: float) -> float:
    """A starter is assumed mid-pack among starters, a backup mid-pack among backups."""
    starters = VALUE[position][2]
    return (depth - 0.5) * starters


# -------------------------------------------------------------------- data

def download_reports(data_dir: Path, season: int, max_age_hours: float = 6.0) -> None:
    """Injury reports change daily, so files older than `max_age_hours` are replaced."""
    for kind in ("injuries", "depth_charts"):
        dest = Path(data_dir) / f"{kind}_{season}.csv"
        if dest.exists() and time.time() - dest.stat().st_mtime < max_age_hours * 3600:
            continue
        print(f"{kind} {season} ...")
        download(f"{BASE_URL}/{kind}/{kind}_{season}.csv", dest)


def load_chart(data_dir: Path, season: int, as_of: pd.Timestamp) -> pd.DataFrame:
    """
    Depth chart going into `as_of`, one row per player and slot.

    depth:       position in the slot on the latest chart.
    usual_depth: median over the previous eight weeks. Teams drop an injured
                 starter to the bottom of the chart, so his current spot
                 understates his role.
    """
    d = pd.read_csv(Path(data_dir) / f"depth_charts_{season}.csv", low_memory=False)
    if "pos_abb" not in d:
        raise ValueError("Injury adjustments need the 2025+ depth chart format.")
    d["when"] = pd.to_datetime(d["dt"], utc=True).dt.tz_localize(None)
    end = as_of + pd.Timedelta(days=1)
    d["position"] = d["pos_abb"].replace(CHART_POSITION)
    d = d[(d["when"] < end) & (d["when"] >= end - pd.Timedelta(weeks=8))
          & d["position"].isin(list(VALUE)) & d["gsis_id"].notna()].copy()
    if d.empty:
        raise ValueError(f"No depth chart published before {as_of:%Y-%m-%d}.")
    d["team"] = d["team"].replace(TEAM_ALIASES)
    slot = ["when", "team", "pos_abb", "pos_slot"]
    d = d.sort_values(slot + ["pos_rank"])
    d["depth"] = d.groupby(slot).cumcount() + 1
    d["usual_depth"] = d.groupby(["team", "position", "gsis_id"])["depth"].transform("median")
    d["current"] = d["when"] == d["when"].max()
    d = d.sort_values("when").drop_duplicates(["team", "pos_abb", "pos_slot", "gsis_id"],
                                              keep="last")
    return d[["team", "position", "pos_abb", "pos_slot", "depth", "usual_depth", "current",
              "player_name", "gsis_id"]]


# ------------------------------------------------------------------- ranks

def rank_players(pbp: pd.DataFrame, chart: pd.DataFrame) -> Dict[Tuple[str, str], int]:
    """(position, player id) -> league rank by EPA per play; 1 is best."""
    position = chart.sort_values("usual_depth").drop_duplicates("gsis_id").set_index("gsis_id")["position"]
    sources = [("passer_id", pbp["qb_dropback"] == 1, ["QB"]),
               ("rusher_id", pbp["play_type"] == "run", ["RB"]),
               ("receiver_id", pbp["play_type"] == "pass", ["WR", "TE"])]
    ranks = {}
    for id_col, plays, positions in sources:
        agg = pbp[plays & pbp["epa"].notna()].groupby(id_col)["epa"].agg(["mean", "size"])
        agg["position"] = position.reindex(agg.index)
        for pos in positions:
            g = agg[agg["position"] == pos]
            g = g.assign(ok=g["size"] >= QUALIFY[pos]).sort_values(["ok", "mean"], ascending=False)
            ranks.update({(pos, pid): i for i, pid in enumerate(g.index, start=1)})
    return ranks


# ------------------------------------------------------------------ report

def injury_report(data_dir: Path, season: int, week: int, as_of: pd.Timestamp,
                  pbp: pd.DataFrame) -> pd.DataFrame:
    """Estimated points lost for every player listed as out, doubtful or questionable."""
    inj = pd.read_csv(Path(data_dir) / f"injuries_{season}.csv", low_memory=False)
    inj = inj[(inj["week"] == week) & inj["report_status"].isin(list(MISS_PROB))]
    if inj.empty:
        return pd.DataFrame()
    inj = inj.assign(team=inj["team"].replace(TEAM_ALIASES))
    chart = load_chart(data_dir, season, as_of)
    ranks = rank_players(pbp, chart)
    out_ids = set(inj.loc[inj["report_status"] == "Out", "gsis_id"])

    def league_rank(pos, player_id, depth):
        return ranks.get((pos, player_id), rank_from_depth(pos, depth))

    rows = []
    for p in inj.drop_duplicates(["team", "gsis_id"]).itertuples():
        team = chart[chart["team"] == p.team]
        listed = team[team["gsis_id"] == p.gsis_id].sort_values(["usual_depth", "depth"])
        if listed.empty:
            pos, depth = CHART_POSITION.get(p.position, p.position), UNLISTED_DEPTH
            peers = team[team["position"] == pos]
        else:
            me = listed.iloc[0]
            pos, depth = me["position"], me["usual_depth"]
            peers = team[(team["pos_abb"] == me["pos_abb"]) & (team["pos_slot"] == me["pos_slot"])]
        if pos not in VALUE:
            continue
        rank_out = league_rank(pos, p.gsis_id, depth)

        # The replacement is the highest healthy player in the same slot.
        peers = peers[peers["current"] & ~peers["gsis_id"].isin(out_ids | {p.gsis_id})]
        if peers.empty:
            backup, rank_in = "none listed", rank_from_depth(pos, depth + 1)
        else:
            b = peers.sort_values("depth").iloc[0]
            backup, rank_in = b["player_name"], league_rank(pos, b["gsis_id"], b["usual_depth"])
        lost = max(0.0, value_at(pos, rank_out) - value_at(pos, rank_in))
        rows.append({"team": p.team, "player": p.full_name, "pos": pos, "status": p.report_status,
                     "rank": round(rank_out), "backup": backup, "backup_rank": round(rank_in),
                     "points": -MISS_PROB[p.report_status] * lost})
    return pd.DataFrame(rows).sort_values("points").reset_index(drop=True)


def team_adjustments(report: pd.DataFrame) -> Dict[str, float]:
    """Points to add to each team's expected score (always zero or negative)."""
    if report.empty:
        return {}
    qb = report["pos"] == "QB"
    others = report[~qb].groupby("team")["points"].sum().clip(lower=-MAX_NON_QB)
    total = others.add(report[qb].groupby("team")["points"].sum(), fill_value=0.0)
    return total.clip(lower=-MAX_TOTAL).round(2).to_dict()
