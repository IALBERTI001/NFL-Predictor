"""Step 2: build one row per regular-season game (2013-2026) with pre-game numbers only.
Every number for a game in week N uses only games before week N (plus last season),
so the test never peeks at the future.
Usage: python build.py            (reads research/data, writes research/rows.json)
"""
import csv, json, math, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "rows.json")
FIRST, LAST = 2012, 2026  # 2012 = warm-up season only

LOUD = {"KC": 97, "SEA": 95, "NO": 93, "MIN": 92, "BUF": 91, "PHI": 90, "GB": 88, "DEN": 87,
        "PIT": 86, "DET": 84, "BAL": 83, "CLE": 81, "ARI": 79, "NE": 77, "ATL": 75, "HOU": 73,
        "IND": 71, "LV": 70, "OAK": 70, "LA": 68, "STL": 68, "SF": 66, "DAL": 65, "CHI": 63,
        "CIN": 61, "TB": 60, "MIA": 58, "LAC": 56, "SD": 56, "CAR": 55, "NYG": 53, "WAS": 51,
        "JAX": 48, "NYJ": 46, "TEN": 44}
CANON = {"OAK": "LV", "STL": "LA", "SD": "LAC"}  # same franchise across moves


def canon(t):
    return CANON.get(t, t)


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def passer_rating(c, a, y, td, i):
    if a <= 0:
        return None
    cl = lambda v: max(0.0, min(2.375, v))
    return (cl((c / a - .3) * 5) + cl((y / a - 3) * .25) + cl(td / a * 20) + cl(2.375 - i / a * 25)) / 6 * 100


# ---------- load ----------
games = [g for g in rows(f"{DATA}/games.csv")
         if g["game_type"] == "REG" and FIRST <= int(g["season"]) <= LAST and g["home_score"] != ""]
for g in games:
    g["season"], g["week"] = int(g["season"]), int(g["week"])
    g["home"], g["away"] = canon(g["home_team"]), canon(g["away_team"])
    g["hs"], g["as"] = int(g["home_score"]), int(g["away_score"])
games.sort(key=lambda g: (g["gameday"], g["game_id"]))

team_game = {}   # (game_id, team) -> team stat row
for y in range(FIRST, LAST + 1):
    for r in rows(f"{DATA}/st{y}.csv"):
        if r.get("season_type", "REG") == "REG":
            team_game[(r["game_id"], canon(r["team"]))] = r

player_week = {}  # (season, week, gsis) -> passing line
for y in range(FIRST, LAST + 1):
    for r in rows(f"{DATA}/ps{y}.csv"):
        if r.get("season_type") == "REG" and f(r["attempts"]) > 0:
            player_week[(int(r["season"]), int(r["week"]), r["player_id"])] = (
                f(r["completions"]), f(r["attempts"]), f(r["passing_yards"]), f(r["passing_tds"]),
                f(r["passing_interceptions"]), f(r.get("rushing_yards")))

pfr2gsis = {p["pfr_id"]: p["gsis_id"] for p in rows(f"{DATA}/players.csv") if p["pfr_id"] and p["gsis_id"]}
snaps = defaultdict(list)  # (season, team, gsis) -> [(week, pct)]
for y in range(2013, LAST + 1):
    for r in rows(f"{DATA}/snap{y}.csv"):
        if r["game_type"] != "REG":
            continue
        gid = pfr2gsis.get(r["pfr_player_id"])
        if gid:
            snaps[(int(r["season"]), canon(r["team"]), gid)].append(
                (int(r["week"]), max(f(r["offense_pct"]), f(r["defense_pct"]))))

injuries = defaultdict(list)  # (season, week, team) -> [(gsis, position, status)]
for y in range(2013, LAST + 1):
    for r in rows(f"{DATA}/inj{y}.csv"):
        if r["game_type"] != "REG":
            continue
        injuries[(int(r["season"]), int(r["week"]), canon(r["team"]))].append(
            (r["gsis_id"], r["position"], (r["report_status"] or "").lower()))


def is_starter(season, week, team, gsis):
    pts = [p for w, p in snaps.get((season, team, gsis), []) if w < week]
    if not pts:
        pts = [p for w, p in snaps.get((season - 1, team, gsis), [])]
    return bool(pts) and sum(pts) / len(pts) >= 0.5


# ---------- season accumulators ----------
KEYS = ("g", "pf", "pa", "cmp", "att", "pyds", "ptd", "pint", "rush", "npass", "rush_al", "npass_al",
        "plays", "yds", "plays_al", "yds_al", "to", "tk", "fg40m", "fg40a", "dcmp", "datt", "dpyds", "dptd", "dpint",
        "sacks_taken", "sacks_made")


def new_acc():
    return {k: 0.0 for k in KEYS} | {"results": [], "last_day": None}


def add(acc, me, them, mine, theirs, pf, pa):
    a = acc
    a["g"] += 1; a["pf"] += pf; a["pa"] += pa
    a["results"].append(pf - pa)
    if not mine or not theirs:
        return
    a["cmp"] += f(mine["completions"]); a["att"] += f(mine["attempts"]); a["pyds"] += f(mine["passing_yards"])
    a["ptd"] += f(mine["passing_tds"]); a["pint"] += f(mine["passing_interceptions"])
    np_ = f(mine["passing_yards"]) - f(mine["sack_yards_lost"])
    np_al = f(theirs["passing_yards"]) - f(theirs["sack_yards_lost"])
    a["rush"] += f(mine["rushing_yards"]); a["npass"] += np_
    a["rush_al"] += f(theirs["rushing_yards"]); a["npass_al"] += np_al
    a["plays"] += f(mine["attempts"]) + f(mine["sacks_suffered"]) + f(mine["carries"])
    a["yds"] += np_ + f(mine["rushing_yards"])
    a["plays_al"] += f(theirs["attempts"]) + f(theirs["sacks_suffered"]) + f(theirs["carries"])
    a["yds_al"] += np_al + f(theirs["rushing_yards"])
    to_me = f(mine["passing_interceptions"]) + f(mine.get("fumbles_lost_total") or 0)
    to_them = f(theirs["passing_interceptions"]) + f(theirs.get("fumbles_lost_total") or 0)
    a["to"] += to_me; a["tk"] += to_them
    a["fg40m"] += sum(f(mine.get(k)) for k in ("fg_made_40_49", "fg_made_50_59", "fg_made_60_"))
    a["fg40a"] += sum(f(mine.get(k)) for k in ("fg_made_40_49", "fg_made_50_59", "fg_made_60_",
                                                "fg_missed_40_49", "fg_missed_50_59", "fg_missed_60_"))
    a["dcmp"] += f(theirs["completions"]); a["datt"] += f(theirs["attempts"]); a["dpyds"] += f(theirs["passing_yards"])
    a["dptd"] += f(theirs["passing_tds"]); a["dpint"] += f(theirs["passing_interceptions"])
    a["sacks_taken"] += f(mine["sacks_suffered"]); a["sacks_made"] += f(theirs["sacks_suffered"])


def rank(vals, low_good):
    order = sorted(vals, key=vals.get, reverse=not low_good)
    return {t: i + 1 for i, t in enumerate(order)}


# ---------- Elo ----------
def elo_update(elo, g, hfa=48.0, k=20.0):
    h, a = g["home"], g["away"]
    neutral = g["location"] == "Neutral"
    diff = elo[h] - elo[a] + (0 if neutral else hfa)
    exp_h = 1 / (1 + 10 ** (-diff / 400))
    pd_ = g["hs"] - g["as"]
    res = 1.0 if pd_ > 0 else 0.0 if pd_ < 0 else 0.5
    win_diff = diff if pd_ > 0 else -diff
    mult = math.log(abs(pd_) + 1) * 2.2 / (win_diff * 0.001 + 2.2) if pd_ != 0 else 1.0
    shift = k * mult * (res - exp_h)
    elo[h] += shift; elo[a] -= shift


out = []
elo_full = defaultdict(lambda: 1500.0)
prev_final = {}      # team -> accumulator of last season
qb_hist = defaultdict(list)  # (season, team) -> list of starting QB ids in order
seasons = sorted({g["season"] for g in games})
for season in seasons:
    sg = [g for g in games if g["season"] == season]
    # regress Elo 1/3 toward 1500 between seasons
    for t in list(elo_full):
        elo_full[t] = 1500 + (elo_full[t] - 1500) * 2 / 3
    # "two-season" Elo: what the live tool can build from ESPN (start at 1500 a season back)
    elo2 = defaultdict(lambda: 1500.0)
    for g in (x for x in games if x["season"] == season - 1):
        elo_update(elo2, g)
    for t in list(elo2):
        elo2[t] = 1500 + (elo2[t] - 1500) * 2 / 3
    acc = defaultdict(new_acc)
    qb_starts = defaultdict(int)
    for week in sorted({g["week"] for g in sg}):
        wk = [g for g in sg if g["week"] == week]
        teams_now = [t for t in acc if acc[t]["g"]]
        per = lambda key, den="g": {t: acc[t][key] / acc[t][den] for t in teams_now if acc[t][den]}
        ranks = {}
        if len(teams_now) >= 28:
            ranks = {"def": rank(per("pa"), True), "rushoff": rank(per("rush"), False),
                     "passoff": rank(per("npass"), False), "rushdef": rank(per("rush_al"), True),
                     "passdef": rank(per("npass_al"), True)}
        for g in wk:
            row = {"season": season, "week": week, "game_id": g["game_id"], "home": g["home"], "away": g["away"],
                   "home_won": 1 if g["hs"] > g["as"] else 0 if g["hs"] < g["as"] else 0.5,
                   "margin": g["hs"] - g["as"], "neutral": g["location"] == "Neutral",
                   "home_loud": LOUD.get(g["home_team"], 70),
                   "rest_h": f(g["home_rest"]), "rest_a": f(g["away_rest"]),
                   "div": g["div_game"] == "1", "spread": f(g["spread_line"]) if g["spread_line"] else None,
                   "roof": g["roof"], "elo_full_h": elo_full[g["home"]], "elo_full_a": elo_full[g["away"]],
                   "elo2_h": elo2[g["home"]], "elo2_a": elo2[g["away"]]}
            for side, t, qb in (("h", g["home"], g["home_qb_id"]), ("a", g["away"], g["away_qb_id"])):
                a = acc[t]
                p = prev_final.get(t)
                s = {"g": a["g"]}
                if a["g"]:
                    s["ppg_for"] = a["pf"] / a["g"]; s["ppg_against"] = a["pa"] / a["g"]
                    s["pd"] = (a["pf"] - a["pa"]) / a["g"]
                    s["form3"] = sum(a["results"][-3:]) / len(a["results"][-3:])
                    s["team_rating"] = passer_rating(a["cmp"], a["att"], a["pyds"], a["ptd"], a["pint"])
                    s["def_rating"] = passer_rating(a["dcmp"], a["datt"], a["dpyds"], a["dptd"], a["dpint"])
                    s["ypp"] = a["yds"] / a["plays"] if a["plays"] else None
                    s["ypp_al"] = a["yds_al"] / a["plays_al"] if a["plays_al"] else None
                    s["to_margin"] = (a["tk"] - a["to"]) / a["g"]
                    s["rush_pg"] = a["rush"] / a["g"]; s["npass_pg"] = a["npass"] / a["g"]
                    s["rush_al_pg"] = a["rush_al"] / a["g"]; s["npass_al_pg"] = a["npass_al"] / a["g"]
                if p and p["g"]:
                    s["prev_pd"] = (p["pf"] - p["pa"]) / p["g"]
                    s["prev_ppg_against"] = p["pa"] / p["g"]
                    s["prev_team_rating"] = passer_rating(p["cmp"], p["att"], p["pyds"], p["ptd"], p["pint"])
                    s["prev_ypp"] = p["yds"] / p["plays"] if p["plays"] else None
                    s["prev_ypp_al"] = p["yds_al"] / p["plays_al"] if p["plays_al"] else None
                s["fg40"] = (a["fg40m"], a["fg40a"])
                if ranks and t in ranks["def"]:
                    s["ranks"] = {k: ranks[k][t] for k in ranks}
                s["last_pd"] = a["results"][-1] if a["results"] else None
                # starting QB (his season-to-date passing is filled in below)
                s["qb_id"] = qb
                s["qb_starts"] = qb_starts[qb]
                hist = qb_hist[(season, t)]
                s["qb_changed"] = bool(hist) and hist[-1] != qb
                s["qb_main"] = max(set(hist), key=hist.count) if hist else None
                # injuries (out / doubtful only; nflverse has no IR list)
                st = bk = qb_out = 0
                for gid, pos, stat in injuries.get((season, week, t), []):
                    if stat not in ("out", "doubtful"):
                        continue
                    if pos == "QB":
                        if is_starter(season, week, t, gid):
                            qb_out += 1
                        continue
                    if is_starter(season, week, t, gid):
                        st += 1
                    else:
                        bk += 1
                s["inj_starters"], s["inj_backups"], s["inj_qb"] = st, bk, qb_out
                s["last_day"] = a["last_day"]
                row[side] = s
            out.append(row)
        # ---- after the week: add results ----
        for g in wk:
            for me, them, pf, pa in ((g["home"], g["away"], g["hs"], g["as"]), (g["away"], g["home"], g["as"], g["hs"])):
                add(acc[me], me, them, team_game.get((g["game_id"], me)), team_game.get((g["game_id"], them)), pf, pa)
                acc[me]["last_day"] = g["gameday"]
            for side, t in (("home_qb_id", g["home"]), ("away_qb_id", g["away"])):
                qid = g[side]
                qb_hist[(season, t)].append(qid)
                qb_starts[qid] += 1
            elo_update(elo_full, g)
            elo_update(elo2, g)
    prev_final = dict(acc)

# fill QB season-to-date ratings properly (separate pass, by season & week)
by_sw = defaultdict(dict)
for (ss, ww, pid), v in player_week.items():
    by_sw[(ss, ww)][pid] = v
cum = {}
prev_season_rating = {}
for season in seasons:
    cum_s = defaultdict(lambda: [0.0] * 6)
    games_played = defaultdict(int)
    for week in range(1, 19):
        for row in out:
            if row["season"] == season and row["week"] == week:
                for side in ("h", "a"):
                    q = cum_s[row[side]["qb_id"]]
                    row[side]["qb_att"] = q[1]
                    row[side]["qb_rating"] = passer_rating(*q[:5]) if q[1] else None
                    gp = games_played[row[side]["qb_id"]]
                    row[side]["qb_rush_pg"] = q[5] / gp if gp else None
                    row[side]["qb_prev_rating"] = prev_season_rating.get(row[side]["qb_id"])
        for pid, v in by_sw.get((season, week), {}).items():
            c = cum_s[pid]
            for i in range(6):
                c[i] += v[i]
            games_played[pid] += 1
    prev_season_rating = {pid: (passer_rating(*c[:5]), c[1]) for pid, c in cum_s.items() if c[1] >= 100}

for row in out:
    for side in ("h", "a"):
        row[side].pop("last_day", None)
out = [r for r in out if r["season"] >= 2013]
with open(OUT, "w") as fh:
    json.dump(out, fh)
print(len(out), "games written")
missing = sum(1 for g in games if g["season"] >= 2013 and (g["game_id"], g["home"]) not in team_game)
print("games without team stats:", missing)
