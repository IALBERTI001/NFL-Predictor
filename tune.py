#!/usr/bin/env python3
"""
Weight tuner: tries hundreds of weight mixes on the games you've backtested
and keeps the one whose win chances match real results best.

Usage:
    python tune.py                # uses every saved season (nfl_cache_<year>.json)
    python tune.py --no-save      # just show the results

Run backtest.py for each season first; the tuner only reads its saved games.

What it tunes (the parts the backtest can measure):
    QB, defense, run matchup and pass matchup weights, in steps of 5%
    how big the home bump is (x0.5 to x2 of the stadium-loudness bump)
    the curve (how fast a score gap turns into a big win chance)
Health (20%) and kicker (10%) stay fixed: past injuries and kick distances
aren't in the saved games, so they can't be tested.

How it avoids fooling itself:
    With two or more seasons, it also tunes on one season and tests on another
    it never saw. If the tuned mix still beats the current version there, the
    gain is real and not just memorizing old games.

Best mix is saved to tuned_weights.json. predict.py then shows it as "v3 tuned".
"""

import argparse
import glob
import json
import math
import os
import re
from itertools import product

from predict import (GREEN, YELLOW, RED, BOLD, RESET, WEIGHTS, CURVE, Status,
                     home_bonus, matchup)
from backtest import ranks_before, team_profile

FIXED = {"h": 0.20, "k": 0.10}          # not testable, kept as in version 2
TUNABLE = ("qb", "d", "run", "pass")
STEP = 0.05
CURVES = (6, 8, 10, 12, 15, 18, 22, 26)
HOME_SCALES = (0.5, 1.0, 1.5, 2.0)
START_WEEK = 4
OUT_FILE = "tuned_weights.json"


# ---------- turn saved games into score gaps ----------
def season_rows(games, start_week, st, season):
    """One row per game: home-minus-away gap for each part, the home bump, and who won."""
    rows = []
    weeks = sorted({g["week"] for g in games if g["week"] >= start_week})
    for n, week in enumerate(weeks, 1):
        st.set(f"{season}: rebuilding stats before week {week} ({n}/{len(weeks)})")
        tot, ranks = ranks_before(games, week)
        for g in (g for g in games if g["week"] == week):
            if g["home_pts"] == g["away_pts"]:
                continue
            h, a = g["home"], g["away"]
            if h not in ranks["def"] or a not in ranks["def"]:
                continue
            H, A = team_profile(h, tot, ranks), team_profile(a, tot, ranks)
            H["run"] = matchup(H["ranks"]["rushoff"], A["ranks"]["rushdef"])
            H["pass"] = matchup(H["ranks"]["passoff"], A["ranks"]["passdef"])
            A["run"] = matchup(A["ranks"]["rushoff"], H["ranks"]["rushdef"])
            A["pass"] = matchup(A["ranks"]["passoff"], H["ranks"]["passdef"])
            rows.append({
                "gap": {k: H[k] - A[k] for k in TUNABLE},
                "home": home_bonus(g["home_name"])[0],
                "won": 1 if g["home_pts"] > g["away_pts"] else 0,
            })
    return rows


# ---------- scoring a mix ----------
def evaluate(rows, w, curve, home_scale):
    right, brier = 0, 0.0
    for r in rows:
        x = sum(w[k] * r["gap"][k] for k in TUNABLE) + home_scale * r["home"]
        p = 1 / (1 + math.exp(-x / curve))
        right += (p > 0.5) == bool(r["won"])
        brier += (p - r["won"]) ** 2
    n = len(rows) or 1
    return right / n, brier / n


def all_mixes():
    units = round((1 - sum(FIXED.values())) / STEP)   # 70% left = 14 steps of 5%
    for a in range(units + 1):
        for b in range(units + 1 - a):
            for c in range(units + 1 - a - b):
                d = units - a - b - c
                yield {k: round(u * STEP, 2) for k, u in zip(TUNABLE, (a, b, c, d))}


def search(rows, st, label):
    mixes = list(all_mixes())
    combos = list(product(mixes, CURVES, HOME_SCALES))
    best = None
    for i, (w, curve, hs) in enumerate(combos, 1):
        if i % 500 == 0 or i == len(combos):
            st.set(f"{label}: trying mix {i}/{len(combos)}")
        acc, brier = evaluate(rows, w, curve, hs)
        if best is None or brier < best["brier"]:
            best = {"w": w, "curve": curve, "home_scale": hs, "acc": acc, "brier": brier}
    return best


def current(version):
    w = WEIGHTS[version]
    return {k: w.get(k, 0.0) for k in TUNABLE}, CURVE, 1.0


# ---------- output ----------
def mix_text(w):
    names = {"qb": "QB", "d": "def", "run": "run", "pass": "pass"}
    return " ".join(f"{names[k]} {w[k]:.0%}" for k in TUNABLE)


def verdict(new_acc, new_brier, old_acc, old_brier):
    if new_brier < old_brier - 0.002 and new_acc >= old_acc - 0.01:
        return GREEN, "better"
    if new_brier > old_brier + 0.002:
        return RED, "worse"
    return YELLOW, "about the same"


def main():
    p = argparse.ArgumentParser(description="Tune the formula weights on saved backtest seasons.")
    p.add_argument("--start-week", type=int, default=START_WEEK)
    p.add_argument("--no-save", action="store_true", help="show results without saving tuned_weights.json")
    args = p.parse_args()

    files = sorted(glob.glob("nfl_cache_*.json"))
    if not files:
        raise SystemExit("No saved seasons found. Run the backtest first (menu option 2 or 3).")

    seasons = {}
    with Status() as st:
        for f in files:
            season = re.search(r"(\d{4})", f).group(1)
            st.set(f"{season}: loading saved games")
            with open(f) as fh:
                games = [g for wk in json.load(fh).values() for g in wk]
            rows = season_rows(games, args.start_week, st, season)
            if rows:
                seasons[season] = rows
                st.log(f"  {season}: {len(rows)} games ready")
        if not seasons:
            st.stop()
            raise SystemExit("No graded games in the saved seasons.")

        all_rows = [r for rows in seasons.values() for r in rows]
        best = search(all_rows, st, f"All {len(all_rows)} games")

        checks = []
        if len(seasons) >= 2:
            for test in seasons:
                train = [r for s, rows in seasons.items() if s != test for r in rows]
                b = search(train, st, f"Tune without {test}")
                checks.append((test, b, evaluate(seasons[test], b["w"], b["curve"], b["home_scale"]),
                               evaluate(seasons[test], *current("v2"))))
        st.stop(f"Tried {len(list(all_mixes())) * len(CURVES) * len(HOME_SCALES)} mixes")

    # ---- report (kept under 40 columns so it never wraps) ----
    print(f"{BOLD}TUNED ON {len(all_rows)} GAMES{RESET} ({', '.join(seasons)})")
    print(f"(health {FIXED['h']:.0%} and kicker {FIXED['k']:.0%} fixed)\n")
    print("            correct  confidence")
    for v in ("v1", "v2"):
        acc, brier = evaluate(all_rows, *current(v))
        print(f"{v} now      {acc:6.1%}   {brier:.3f}")
        print(f"   {mix_text(current(v)[0])}")
    c, word = verdict(best["acc"], best["brier"], *evaluate(all_rows, *current("v2")))
    print(f"{c}v3 tuned    {best['acc']:6.1%}   {best['brier']:.3f}{RESET}")
    print(f"{c}   {mix_text(best['w'])}{RESET}")
    print(f"   curve {best['curve']}, home bump x{best['home_scale']}")

    if checks:
        print(f"\n{BOLD}FAIR TEST{RESET}")
        print("tune on one season, test on")
        print("another it never saw")
        wins = 0
        for test, b, (acc, brier), (acc2, brier2) in checks:
            c, word = verdict(acc, brier, acc2, brier2)
            wins += word == "better"
            print(f"{test}: tuned {acc:5.1%}  {brier:.3f}")
            print(f"      v2    {acc2:5.1%}  {brier2:.3f}  {c}{word}{RESET}")
        if wins == len(checks):
            print(f"{GREEN}Holds up on unseen seasons.{RESET}")
            print(f"{GREEN}The gain looks real.{RESET}")
        elif wins:
            print(f"{YELLOW}Mixed result - may be partly luck.{RESET}")
            print(f"{YELLOW}More seasons would settle it.{RESET}")
        else:
            print(f"{RED}No gain on unseen seasons.{RESET}")
            print(f"{RED}Keep using v2.{RESET}")
    else:
        print(f"\n{YELLOW}Only one season saved: no fair{RESET}")
        print(f"{YELLOW}test yet. Backtest another season.{RESET}")

    if not args.no_save:
        out = {"weights": {**best["w"], **FIXED}, "curve": best["curve"], "home_scale": best["home_scale"],
               "games": len(all_rows), "seasons": list(seasons),
               "accuracy": round(best["acc"], 4), "confidence": round(best["brier"], 4)}
        with open(OUT_FILE, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n{GREEN}Saved. Predictions now use{RESET}")
        print(f"{GREEN}this mix as 'v3 tuned'.{RESET}")
    print()


if __name__ == "__main__":
    main()
