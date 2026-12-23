"""Command line: python -m nfl_model {download,backtest,ratings,predict}"""

from __future__ import annotations

import argparse
import datetime as dt
from typing import List

import pandas as pd

from . import injuries as inj
from .config import Config
from .data import download_all, load_games, load_pbp, prepare_games
from .model import NFLModel
from .report import against_the_spread, best_share, compare, print_table, week_table
from .weather import Weather


def current_season(today: dt.date | None = None) -> int:
    today = today or dt.date.today()
    return today.year if today.month >= 3 else today.year - 1


def parse_seasons(text: str) -> List[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def load_model(cfg: Config, seasons: List[int]) -> NFLModel:
    print(f"Loading {seasons[0]}-{seasons[-1]} and building weekly ratings ...")
    return NFLModel(cfg, load_pbp(cfg.data_dir, seasons), load_games(cfg.data_dir, seasons))


def cmd_download(args, cfg):
    seasons = parse_seasons(args.seasons)
    download_all(cfg.data_dir, seasons, refresh=[current_season()])


def cmd_backtest(args, cfg):
    model = load_model(cfg, parse_seasons(args.seasons))
    bt = model.backtest(first_season=args.tune_from).dropna(subset=["spread_line", "total_line"])
    tune, test = bt[bt["season"] < args.test_from], bt[bt["season"] >= args.test_from]
    print(f"\n{len(test):,} held-out games, {test['season'].min()}-{test['season'].max()}")
    table = compare(test, tune)
    print(table.to_string(formatters={
        "winner_pct": "{:.1%}".format, "margin_mae": "{:.2f}".format,
        "total_mae": "{:.2f}".format, "brier": "{:.4f}".format}))
    share = best_share(tune["margin"], tune["pred_margin"], tune["spread_line"])
    print(f"\nBest weight on the model when averaged with the line: {share:.0%}")
    ats = against_the_spread(test)
    print(f"When the model differs from the line by 2+ points: {ats['wins']}-{ats['losses']} "
          f"against the spread ({ats['win_pct']:.1%}; 52.4% breaks even)")


def cmd_ratings(args, cfg):
    model = load_model(cfg, parse_seasons(args.seasons))
    print_table(model.power_ratings(), index=True)


def cmd_predict(args, cfg):
    model = load_model(cfg, parse_seasons(args.seasons))
    history = model.backtest(first_season=args.tune_from)

    raw = pd.read_csv(cfg.data_dir / "games.csv", low_memory=False)
    raw = raw[(raw["season"] == args.season) & (raw["week"] == args.week)].copy()
    if raw.empty:
        raise SystemExit(f"No games found for {args.season} week {args.week}.")
    slate = prepare_games(with_forecasts(raw, cfg))
    start = slate["game_date"].min()

    adjustments = {}
    if not args.no_injuries:
        try:
            inj.download_reports(cfg.data_dir, args.season)
            recent = model.pbp[model.pbp["season"] >= args.season - 1]
            recent = recent[(recent["season"] < args.season) | (recent["week"] < args.week)]
            report = inj.injury_report(cfg.data_dir, args.season, args.week, start, recent)
            adjustments = inj.team_adjustments(report)
            if report.empty:
                print("\nNo game statuses published yet for this week.")
            else:
                print("\nLargest injury adjustments (points)")
                print(report.head(12).to_string(index=False, formatters={"points": "{:+.2f}".format}))
        except (OSError, ValueError) as e:
            print(f"\nInjury data unavailable ({e}); continuing without it.")

    pred = model.predict(args.season, args.week, history, adjustments, slate)
    print(f"\n{args.season} week {args.week}")
    print_table(week_table(pred))
    print("\nLines: negative = home team favored. Edge: model margin minus betting line; "
          "positive = model likes the home team more.")
    if args.csv:
        week_table(pred).to_csv(args.csv, index=False)
        print(f"Saved {args.csv}")


def with_forecasts(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Fill in kickoff weather for upcoming outdoor games."""
    weather = Weather(cfg)
    for i, g in raw.iterrows():
        outdoors = str(g["roof"]).lower() in ("outdoors", "open")
        if outdoors and g["location"] == "Home" and pd.isna(g["home_score"]) and pd.isna(g["wind"]):
            wind, temp, _ = weather.at_kickoff(g["home_team"], g["gameday"], g["gametime"])
            raw.loc[i, ["wind", "temp"]] = [wind, temp]
    return raw


def main(argv=None):
    now = current_season()
    p = argparse.ArgumentParser(prog="python -m nfl_model", description="NFL score forecasts")
    p.add_argument("--data-dir", default="data")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, help):
        s = sub.add_parser(name, help=help)
        s.add_argument("--seasons", default=f"2019-{now}", help="seasons to use, e.g. 2019-2026")
        s.set_defaults(func=func)
        return s

    add("download", cmd_download, "fetch or refresh data")
    s = add("backtest", cmd_backtest, "score the model on held-out seasons")
    s.add_argument("--tune-from", type=int, default=2021)
    s.add_argument("--test-from", type=int, default=2024)
    add("ratings", cmd_ratings, "current power ratings")
    s = add("predict", cmd_predict, "forecast one week")
    s.add_argument("--season", type=int, default=now)
    s.add_argument("--week", type=int, required=True)
    s.add_argument("--tune-from", type=int, default=2021)
    s.add_argument("--no-injuries", action="store_true")
    s.add_argument("--csv", help="also save the table to this file")

    args = p.parse_args(argv)
    args.func(args, Config(data_dir=args.data_dir))


if __name__ == "__main__":
    main()
