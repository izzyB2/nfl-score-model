"""Regenerate everything in results/: python scripts/make_results.py"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nfl_model.cli import current_season, load_model
from nfl_model.config import Config
from nfl_model.report import against_the_spread, best_share, calibration, compare

BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#b9b9b9", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "axes.titlesize": 12.5, "figure.dpi": 200, "savefig.bbox": "tight",
})
TUNE_FROM, TEST_FROM = 2021, 2024


def winners_chart(table, n, out):
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    names, values = list(table.index)[::-1], 100 * table["winner_pct"].to_numpy(float)[::-1]
    ax.barh(names, values, height=0.55, color=[BLUE if v == "This model" else GRAY for v in names])
    for y, v in enumerate(values):
        ax.text(v + 1, y, f"{v:.1f}%", va="center", fontweight="bold")
    ax.set(xlim=(0, 80), xticks=[], title=f"Winners picked correctly, {n:,} held-out games")
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    fig.savefig(out / "winners.png")
    plt.close(fig)


def calibration_chart(cal, out):
    fig, ax = plt.subplots(figsize=(4.6, 4.1))
    ax.plot([15, 95], [15, 95], color=MUTED, lw=1, ls=(0, (4, 4)))
    ax.text(88, 91.5, "perfect", color=MUTED, fontsize=9.5, ha="right")
    ax.scatter(100 * cal["predicted"], 100 * cal["actual"], s=70, color=BLUE, zorder=3,
               edgecolor="white", linewidth=1.5)
    for r in cal.itertuples():
        ax.annotate(f"{r.games} games", (100 * r.predicted, 100 * r.actual), xytext=(9, -11),
                    textcoords="offset points", fontsize=8.5, color=MUTED)
    ticks = [20, 40, 60, 80]
    ax.set(xlim=(15, 97), ylim=(15, 97), xticks=ticks, yticks=ticks,
           xticklabels=[f"{t}%" for t in ticks], yticklabels=[f"{t}%" for t in ticks],
           xlabel="Predicted chance the home team wins", ylabel="How often it actually won",
           title="Predicted odds match reality")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.savefig(out / "calibration.png")
    plt.close(fig)


def ratings_chart(ratings, through, out):
    r = ratings.sort_values("rating")
    fig, ax = plt.subplots(figsize=(6, 7.2))
    ax.barh(r["team"], r["rating"], height=0.65, color=np.where(r["rating"] > 0, BLUE, GRAY))
    for y, v in enumerate(r["rating"]):
        ax.text(v + (0.2 if v > 0 else -0.2), y, f"{v:+.1f}", va="center", fontsize=8.5,
                ha="left" if v > 0 else "right")
    ax.axvline(0, color=MUTED, lw=0.8)
    pad = r["rating"].abs().max() + 1.5
    ax.set(xlim=(-pad, pad), xticks=[], ylim=(-0.7, len(r) - 0.3),
           title=f"Points better or worse than an average team\n(through {through:%b %-d, %Y})")
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=9)
    fig.savefig(out / "power_ratings.png")
    plt.close(fig)


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    model = load_model(Config(data_dir=ROOT / "data"), list(range(2019, current_season() + 1)))
    bt = model.backtest(TUNE_FROM).dropna(subset=["spread_line", "total_line"])
    tune, test = bt[bt["season"] < TEST_FROM], bt[bt["season"] >= TEST_FROM]

    table = compare(test, tune)
    sd = float(np.std(tune["margin"] - tune["pred_margin"]))
    cal = calibration(test, sd)
    errors = tune["margin"] - tune["pred_margin"]
    low, high = np.percentile(errors - errors.mean(), [5, 95])
    miss = test["margin"] - test["pred_margin"]
    through = model.played["game_date"].max()

    winners_chart(table, len(test), out)
    calibration_chart(cal, out)
    ratings_chart(model.power_ratings(), through, out)
    test[["game_id", "season", "week", "away_team", "home_team", "away_score", "home_score",
          "margin", "pred_margin", "spread_line", "total", "pred_total", "total_line"]
         ].round(2).to_csv(out / "held_out_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({
        "games": len(test), "seasons": [int(test["season"].min()), int(test["season"].max())],
        "through": f"{through:%Y-%m-%d}",
        "scores": {k: {m: round(float(v), 6) for m, v in r.items()}
                   for k, r in table.to_dict("index").items()},
        "interval_90_coverage": round(float(miss.between(low, high).mean()), 4),
        "against_spread_2pt": against_the_spread(test),
        "best_model_weight_vs_line": best_share(tune["margin"], tune["pred_margin"],
                                                tune["spread_line"]),
    }, indent=2) + "\n")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
