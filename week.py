#!/usr/bin/env python3
"""
Predict every game of an NFL week in one table.

Usage:
    python week.py                       # this week
    python week.py --week 15             # another week of this season
    python week.py --week 3 --season 2025

Uses the best version (tuned v3 if tune.py has run, else v2), with the same
inputs as predict.py: today's starting QB and backup, injuries, kicker,
run/pass matchups, mobile QB bonus and the stadium home bump.
Games already played show the final score and whether the pick was right.
"""

import argparse
import datetime
import sys

from predict import (GREEN, YELLOW, RED, BOLD, RESET, FIELDS, CURVE, CURVES, HOME_SCALE, LABELS,
                     MATCHUPS, WEIGHTS, SITE, Status, add_matchups, build_team, defense_ranks,
                     get, home_bonus, load_teams, matchup_ranks, season_year, total, win_prob)


def week_schedule(week=None, season=None):
    url = f"{SITE}/scoreboard"
    if week:
        url += f"?seasontype=2&week={week}&dates={season or season_year()}"
    data = get(url)
    games = []
    for ev in data.get("events", []):
        comp = ev["competitions"][0]
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        status = ev.get("status", {}).get("type", {})
        games.append({
            "date": ev.get("date"),
            "neutral": bool(comp.get("neutralSite")),
            "away": teams["away"]["team"]["displayName"],
            "home": teams["home"]["team"]["displayName"],
            "away_short": teams["away"]["team"].get("shortDisplayName") or teams["away"]["team"]["displayName"],
            "home_short": teams["home"]["team"].get("shortDisplayName") or teams["home"]["team"]["displayName"],
            "away_pts": teams["away"].get("score"), "home_pts": teams["home"].get("score"),
            "state": status.get("state", "pre"),   # pre / in / post
        })
    label = (data.get("week") or {}).get("number") or week
    return games, label


def kickoff(iso):
    try:
        t = datetime.datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone()
        return t.strftime("%a %I:%M %p").replace(" 0", " ")
    except (AttributeError, ValueError):
        return ""


def pick_color(p):
    """p = win chance of the favorite, 50-100.
    Backtest (2025-26, fair test): 70%+ picks won ~77%, 60-69% picks ~70%, under 60% barely beat a coin flip."""
    return GREEN if p >= 70 else YELLOW if p >= 60 else RED


def main():
    p = argparse.ArgumentParser(description="Predict every game of an NFL week.")
    p.add_argument("--week", type=int, help="week number (default: this week)")
    p.add_argument("--season", type=int, help="season year (default: this season)")
    args = p.parse_args()

    version = "v3" if "v3" in WEIGHTS else "v2"
    versions = [version]
    none = {k: None for k in FIELDS}
    ctx = {"teams": None, "year": args.season or season_year(), "def_ranks": {}, "mranks": {}, "own": {}}

    rows = []
    with Status() as st:
        try:
            st.set("Getting the schedule from ESPN")
            games, label = week_schedule(args.week, args.season)
            if not games:
                st.stop()
                sys.exit("No games found for that week.")
            st.set("Loading the team list")
            ctx["teams"] = load_teams()
            st.set("Ranking all 32 defenses by points allowed")
            ctx["def_ranks"] = defense_ranks()
            if MATCHUPS & set(versions):
                st.set("Reading rushing and passing stats for all 32 teams")
                ctx["mranks"], ctx["own"] = matchup_ranks(ctx["teams"], ctx["year"])
        except SystemExit:
            raise
        except Exception as e:
            st.stop()
            sys.exit(f"Couldn't reach ESPN ({e}). Check your connection and try again.")

        for n, g in enumerate(games, 1):
            st.set(f"Game {n}/{len(games)}: {g['away_short']} at {g['home_short']}")
            row = dict(g)
            try:
                a = build_team("a", g["away"], none, ctx, versions)
                b = build_team("b", g["home"], none, ctx, versions)
                if MATCHUPS & set(versions):
                    add_matchups(a, b)
                hs = HOME_SCALE.get(version, 1.0)
                bump = 0.0 if g["neutral"] else home_bonus(b["name"])[0] * hs
                pa = win_prob(total(a, version), total(b, version) + bump, CURVES.get(version, CURVE)) * 100
                row["pick"], row["pct"] = (g["away_short"], pa) if pa > 50 else (g["home_short"], 100 - pa)
                row["notes"] = [f"{t['name'].split()[-1]}: new starter {t['s_name']} "
                                f"({t['starts']} starts, -{t['penalty']} rating)"
                                for t in (a, b) if t.get("penalty")]
                row["notes"] += [f"{t['name'].split()[-1]}: starting QB {t['status']}"
                                 for t in (a, b) if t.get("status") not in (None, "healthy")]
            except SystemExit as e:
                row["error"] = str(e)
            rows.append(row)
        st.stop(f"Predicted {len(rows)} games")

    # ---------- table ----------
    print(f"\n{BOLD}Week {label} predictions{RESET}  ({version} {LABELS[version].strip()})")
    print(f"  {GREEN}green{RESET} = strong pick (70%+)   {YELLOW}yellow{RESET} = lean (60-69%)   "
          f"{RED}red{RESET} = toss-up (under 60%)\n")
    width = max(len(f"{r['away_short']} at {r['home_short']}") for r in rows) + 2
    right = played = 0
    for r in rows:
        game = f"{r['away_short']} at {r['home_short']}".ljust(width)
        when = kickoff(r["date"]).ljust(13)
        if "error" in r:
            print(f"  {when} {game} {RED}no prediction - {r['error']}{RESET}")
            continue
        c = pick_color(r["pct"])
        line = f"  {when} {game} {c}{r['pick']} {r['pct']:.0f}%{RESET}"
        if r["state"] == "post" and r["away_pts"] is not None:
            ap, hp = int(r["away_pts"]), int(r["home_pts"])
            winner = r["away_short"] if ap > hp else r["home_short"] if hp > ap else None
            played += 1
            ok = winner == r["pick"]
            right += ok
            mark = f"{GREEN}right{RESET}" if ok else f"{RED}wrong{RESET}"
            line += f"   final {ap}-{hp}  {mark}"
        elif r["state"] == "in":
            line += f"   {YELLOW}playing now{RESET}"
        if r["neutral"]:
            line += "   (neutral site)"
        print(line)
        for note in r.get("notes", [])[:2]:
            print(f"  {'':13} {'':{width}} {YELLOW}note: {note}{RESET}")
    if played:
        c = GREEN if right / played >= 0.6 else YELLOW if right / played >= 0.5 else RED
        print(f"\n  Played so far: {c}{right}/{played} picks right{RESET}")
    print()


if __name__ == "__main__":
    main()
