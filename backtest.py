#!/usr/bin/env python3
"""
Backtest for predict.py: how often would each formula version have picked the winner?

Usage:
    python backtest.py                 # this season, from week 4 on
    python backtest.py --season 2025   # a past season
    python backtest.py --start-week 6  # skip more early weeks (more data per team)

How it stays honest (no peeking at the future):
    For a game in week N, every team stat is rebuilt ONLY from that team's games in
    weeks 1 to N-1. Ranks are worked out across all 32 teams as of that week.
    So a week 5 game uses where teams ranked going into week 5, not today's rankings.

What it can't do:
    Past injury reports aren't in ESPN's free feed, so health is set to 100 for both
    teams in every game. The backtest grades the QB, defense, power and run/pass parts.
    v4 uses the team's season passer rating here (no last-season QB blend), and last
    season's point differential only if that season is saved too (backtest it first).
    For the full test of v4 on 2013-2026 games, see research/.

Downloaded games are saved to nfl_cache_<season>.json so later runs are fast.
Only the Python standard library is used, and it reuses the scoring from predict.py,
so keep both files in the same folder.
"""

import argparse
import json
import math
import os
import sys
import urllib.request
from collections import defaultdict
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from predict import (GREEN, YELLOW, RED, BOLD, RESET, WEIGHTS, CURVE, CURVES, HOME_SCALE, Status, blended_pd,
                     home_bonus, power_score, rank, rank_score, qb_score, matchup, win_prob, total, season_year)

VERSIONS = ("v1", "v2", "v4")

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"
TRIES = 3  # ESPN sometimes stalls; retry a request before giving up


def get(url):
    for attempt in range(1, TRIES + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except Exception:
            if attempt == TRIES:
                raise
            time.sleep(2 * attempt)


# ---------- downloading ----------
def week_games(season, week):
    data = get(f"{SCOREBOARD}?seasontype=2&week={week}&dates={season}")
    games = []
    for ev in data.get("events", []):
        comp = ev["competitions"][0]
        if not comp.get("status", {}).get("type", {}).get("completed"):
            continue
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        games.append({
            "id": ev["id"], "week": week,
            "home": teams["home"]["team"]["id"], "away": teams["away"]["team"]["id"],
            "home_name": teams["home"]["team"]["displayName"],
            "away_name": teams["away"]["team"]["displayName"],
            "home_pts": int(teams["home"]["score"]), "away_pts": int(teams["away"]["score"]),
        })
    return games


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return 0.0


def box_stats(game_id):
    """Per-team totals from one finished game: passing line, rushing yards, net passing yards."""
    data = get(f"{SUMMARY}?event={game_id}")
    out = {}
    for t in data.get("boxscore", {}).get("teams", []):
        tid = t["team"]["id"]
        stats = {s.get("name"): s.get("displayValue") for s in t.get("statistics", [])}
        out[tid] = {"rush_yds": num(stats.get("rushingYards")),
                    "net_pass_yds": num(stats.get("netPassingYards")),
                    "cmp": 0.0, "att": 0.0, "pyds": 0.0, "td": 0.0, "int": 0.0}
    for t in data.get("boxscore", {}).get("players", []):
        tid = t["team"]["id"]
        for cat in t.get("statistics", []):
            if cat.get("name") != "passing":
                continue
            labels = [l.upper() for l in cat.get("labels", [])]
            for a in cat.get("athletes", []):
                row = dict(zip(labels, a.get("stats", [])))
                ca = row.get("C/ATT", "0/0").split("/")
                out[tid]["cmp"] += num(ca[0])
                out[tid]["att"] += num(ca[1] if len(ca) > 1 else 0)
                out[tid]["pyds"] += num(row.get("YDS"))
                out[tid]["td"] += num(row.get("TD"))
                out[tid]["int"] += num(row.get("INT"))
    return out


def load_season(season, last_week, st):
    cache_file = f"nfl_cache_{season}.json"
    cache = {}
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            cache = json.load(f)
        if cache:
            st.log(f"Using {len(cache)} saved week(s) from {cache_file}", GREEN)

    games = []
    for week in range(1, last_week + 1):
        key = f"week{week}"
        if key not in cache:
            st.set(f"Week {week}: getting the schedule")
            try:
                wk = week_games(season, week)
                if not wk:
                    continue  # week not played yet
                done = 0
                st.set(f"Week {week}: box scores 0/{len(wk)}")
                with ThreadPoolExecutor(max_workers=8) as pool:
                    futures = {pool.submit(box_stats, g["id"]): g for g in wk}
                    for fut in as_completed(futures):
                        futures[fut]["box"] = fut.result()
                        done += 1
                        st.set(f"Week {week}: box scores {done}/{len(wk)}")
            except Exception:
                if not games:
                    raise
                st.log(f"  Couldn't download week {week} - using the {len(cache)} saved weeks", YELLOW)
                break
            cache[key] = wk
            with open(cache_file, "w") as f:
                json.dump(cache, f)
            st.log(f"  downloaded week {week} ({len(wk)} games) - saved")
        games.extend(cache[key])
    return games


# ---------- rebuilding stats as of a given week ----------
def passer_rating(cmp, att, yds, td, ints):
    if att <= 0:
        return 0.0
    clamp = lambda v: max(0.0, min(2.375, v))
    a = clamp((cmp / att - 0.3) * 5)
    b = clamp((yds / att - 3) * 0.25)
    c = clamp(td / att * 20)
    d = clamp(2.375 - ints / att * 25)
    return (a + b + c + d) / 6 * 100


def standings_before(games, week):
    """Each team's season totals using only games before `week`."""
    tot = defaultdict(lambda: defaultdict(float))
    for g in games:
        if g["week"] >= week:
            continue
        for me, them in (("home", "away"), ("away", "home")):
            tid, oid = g[me], g[them]
            mine, theirs = g["box"].get(tid, {}), g["box"].get(oid, {})
            t = tot[tid]
            t["games"] += 1
            t["pts_allowed"] += g[f"{them}_pts"]
            t["pts_for"] += g[f"{me}_pts"]
            t["rush_yds"] += mine.get("rush_yds", 0)
            t["pass_yds"] += mine.get("net_pass_yds", 0)
            t["rush_allowed"] += theirs.get("rush_yds", 0)
            t["pass_allowed"] += theirs.get("net_pass_yds", 0)
            for k in ("cmp", "att", "pyds", "td", "int"):
                t[k] += mine.get(k, 0)
    return tot


def ranks_before(games, week):
    tot = standings_before(games, week)
    per_game = lambda key: {tid: t[key] / t["games"] for tid, t in tot.items() if t["games"]}
    return tot, {
        "def": rank(per_game("pts_allowed"), low_is_good=True),
        "rushoff": rank(per_game("rush_yds"), low_is_good=False),
        "passoff": rank(per_game("pass_yds"), low_is_good=False),
        "rushdef": rank(per_game("rush_allowed"), low_is_good=True),
        "passdef": rank(per_game("pass_allowed"), low_is_good=True),
    }


def team_profile(tid, tot, ranks, prev=None):
    """prev = last season's {team_id: (games, points for, points against)} or None."""
    t = tot[tid]
    rating = passer_rating(t["cmp"], t["att"], t["pyds"], t["td"], t["int"])
    pd, _, _ = blended_pd((t["games"], t["pts_for"], t["pts_allowed"]), (prev or {}).get(tid))
    # health and kicker are neutral here: past injury reports and kick distances aren't in the box scores
    return {"qb": qb_score(rating), "qb4": qb_score(rating), "pow": power_score(pd),
            "d": rank_score(ranks["def"][tid]), "h": 100.0, "k": 50.0,
            "ranks": {k: ranks[k][tid] for k in ("rushoff", "passoff", "rushdef", "passdef")}}


def last_season_records(season):
    """Final (games, points for, points against) per team from a saved earlier season, or None."""
    cache_file = f"nfl_cache_{season - 1}.json"
    if not os.path.exists(cache_file):
        return None
    with open(cache_file) as f:
        games = [g for wk in json.load(f).values() for g in wk]
    tot = standings_before(games, 99)
    return {tid: (t["games"], t["pts_for"], t["pts_allowed"]) for tid, t in tot.items()}


# ---------- grading ----------
def grade(games, start_week, prev=None):
    results = {v: {"right": 0, "n": 0, "brier": 0.0} for v in VERSIONS}
    weekly = defaultdict(lambda: {v: [0, 0] for v in VERSIONS})
    weeks = sorted({g["week"] for g in games if g["week"] >= start_week})
    for week in weeks:
        tot, ranks = ranks_before(games, week)
        for g in (g for g in games if g["week"] == week):
            if g["home_pts"] == g["away_pts"]:
                continue  # skip ties
            h, a = g["home"], g["away"]
            if h not in ranks["def"] or a not in ranks["def"]:
                continue  # a team with no games yet (e.g. early bye)
            H, A = team_profile(h, tot, ranks, prev), team_profile(a, tot, ranks, prev)
            H["run"] = matchup(H["ranks"]["rushoff"], A["ranks"]["rushdef"])
            H["pass"] = matchup(H["ranks"]["passoff"], A["ranks"]["passdef"])
            A["run"] = matchup(A["ranks"]["rushoff"], H["ranks"]["rushdef"])
            A["pass"] = matchup(A["ranks"]["passoff"], H["ranks"]["passdef"])
            home_won = g["home_pts"] > g["away_pts"]
            for v in VERSIONS:
                bump = home_bonus(g["home_name"])[0] * HOME_SCALE.get(v, 1.0)
                p = win_prob(total(H, v) + bump, total(A, v), CURVES.get(v, CURVE))
                right = (p > 0.5) == home_won
                r = results[v]
                r["n"] += 1
                r["right"] += right
                r["brier"] += (p - home_won) ** 2
                weekly[week][v][0] += right
                weekly[week][v][1] += 1
    return results, weekly


def pct_color(p):
    return GREEN if p >= 60 else RED if p < 52 else YELLOW


def report(results, weekly, season, start_week):
    """Kept under 40 columns wide so it never wraps, even in the app's detail panel."""
    print(f"{BOLD}BACKTEST {season}, WEEKS {start_week}+{RESET}")
    print("(no past injury data:")
    print(" every team at full health)\n")
    print("week  v1 simple   v2 matchup  v4 power")
    for week in sorted(weekly):
        cells = []
        for v in VERSIONS:
            right, n = weekly[week][v]
            p = right / n * 100 if n else 0
            cells.append(f"{pct_color(p)}{right:2d}/{n:<2d} {p:3.0f}%{RESET}")
        print(f"{week:>4}  {cells[0]}  {cells[1]}  {cells[2]}")

    print(f"\n{BOLD}OVERALL{RESET}       correct  confidence")
    best = None
    for v, label in (("v1", "simple  "), ("v2", "matchups"), ("v4", "power   ")):
        r = results[v]
        if not r["n"]:
            continue
        acc = r["right"] / r["n"] * 100
        brier = r["brier"] / r["n"]
        print(f"{v} {label}   {pct_color(acc)}{acc:5.1f}%{RESET}   {brier:.3f}")
        print(f"   {r['right']}/{r['n']} games")
        if best is None or acc > best[1]:
            best = (v, acc)
    if results["v1"]["n"]:
        accs = sorted(results[v]["right"] / results[v]["n"] * 100 for v in VERSIONS)
        if accs[-1] - accs[-2] < 2:
            print(f"{YELLOW}The top two are basically tied.{RESET}")
        else:
            print(f"{GREEN}{best[0]} picked the most winners.{RESET}")
    print("\nConfidence: lower is better.")
    print("A coin flip scores 0.250.")
    print("\nFor scale: home team every time")
    print("wins ~55%. Betting favorite ~65-68%.\n")


def main():
    p = argparse.ArgumentParser(description="Backtest both predict.py formula versions.")
    p.add_argument("--season", type=int, default=season_year())
    p.add_argument("--start-week", type=int, default=4, help="first week to grade (needs earlier weeks for stats)")
    p.add_argument("--last-week", type=int, default=18)
    args = p.parse_args()
    with Status() as st:
        try:
            games = load_season(args.season, args.last_week, st)
        except Exception as e:
            st.stop()
            sys.exit(f"Couldn't reach ESPN ({e}). Weeks already downloaded are saved - run it again to continue.")
        if not games:
            st.stop()
            sys.exit("No finished games found for that season.")
        prev = last_season_records(args.season)
        if prev is None:
            st.log(f"No saved {args.season - 1} season: v4 power uses this season only", YELLOW)
        st.set(f"Grading {len(games)} games, week by week")
        results, weekly = grade(games, args.start_week, prev)
        st.stop(f"Graded {len(games)} games")
    report(results, weekly, args.season, args.start_week)


if __name__ == "__main__":
    main()
