#!/usr/bin/env python3
"""
NFL matchup predictor (CLI) - two formula versions, shown side by side.

Usage:
    python predict.py Texans Steelers                 # away team first, home team second (best version)
    python predict.py Texans Steelers --model all     # every version side by side
    python predict.py Chiefs Bills --home neutral     # e.g. an overseas or Super Bowl game
    python predict.py Texans Steelers --model v2      # one specific version
    python predict.py HOU PIT --a-qb 103.6 --b-rushdef 1   # override any number by hand

Every part is scored 0-100. Ranks turn into scores as: 1st = 100, 32nd = ~3.

QB (both versions) = expected rating of today's QBs, scaled (158.3 = perfect = 100)
    expected = starter's rating mixed with the backup's. The backup counts
    10% if the starter is healthy, 35% questionable, 75% doubtful, 100% out.
    A backup with under 30 passes this season is assumed to rate 75.
    New starters lose rating points: 0 starts this season -8, 1 start -6, 2 starts -4, 3 starts -2.
    Override with --a-qb, --a-backup-qb, --a-qb-status, --a-qb-starts (same for b).

VERSION 1 (simple)
    35% QB
    30% Defense = rank in points allowed per game
    25% Health  = 100 - 15 per injured starter - 5 per injured backup
    10% Kicker

KICKER / SPECIAL TEAMS (both versions, 10%) = field goals made from 40+ yards,
    plus 5 points per punt return TD (first 2 only). Override with --a-fg40 12/17 --a-pr-tds 1.

VERSION 2 (matchups)
    25% QB, 15% Defense, 20% Health, 10% Kicker
    15% Run matchup  = 50 + (my rushing offense score - their run defense score) / 2
    15% Pass matchup = 50 + (my passing offense score - their pass defense score) / 2
    Mobile QB bonus: a starter running for 30+ yards a game against a run defense ranked
    17th-32nd adds up to +10 to the run matchup (full bonus at 50 yds/game vs the 32nd run D).
    Override with --a-qb-rush 45.

HOME FIELD: +1 to +3 to the home team's total, scaled by how loud its stadium is
    (2026 loudness index from Commercial Acoustics). The average, +2, is worth about 55% on its own.
    Use --home a / b / neutral.

Win chance for Team A = 1 / (1 + e^(-(scoreA - scoreB) / 10))

Data comes from ESPN's free, unofficial public feed (no key needed).
Only the Python standard library is used, so there is nothing to install.
If a number can't be fetched, the script tells you which flag to type it in with.
"""

import argparse
import datetime
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# ---------- weights & tuning ----------
WEIGHTS = {
    "v1": {"qb": 0.35, "d": 0.30, "h": 0.25, "k": 0.10},
    "v2": {"qb": 0.25, "d": 0.15, "h": 0.20, "run": 0.15, "pass": 0.15, "k": 0.10},
}

# Kicker: field goals from 40+ yards. Small samples are pulled toward the league
# norm (~75%) as if he'd also gone 75% on 5 extra kicks. 50% -> 0, 75% -> 50, 100% -> 100.
LEAGUE_FG40 = 0.75
FG40_PRIOR_KICKS = 5

# Punt return touchdowns: a small, capped bump to the special teams score.
PR_TD_BONUS = 5      # points per punt return TD this season
PR_TD_CAP = 2        # only the first 2 count (max +10)
STARTER_PENALTY, BACKUP_PENALTY = 15, 5
CURVE = 10  # bigger = flatter odds

# Version 3 ("tuned") exists only after tune.py saves tuned_weights.json next to this file.
# It has its own curve and home-bump size.
CURVES = {"v1": CURVE, "v2": CURVE}
HOME_SCALE = {"v1": 1.0, "v2": 1.0}
MATCHUPS = {"v2", "v3"}  # versions that use the run/pass matchups
LABELS = {"v1": "simple  ", "v2": "matchups", "v3": "tuned   "}
TUNED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned_weights.json")
try:
    with open(TUNED_FILE) as _f:
        _t = json.load(_f)
    WEIGHTS["v3"] = {k: float(v) for k, v in _t["weights"].items()}
    CURVES["v3"] = float(_t["curve"])
    HOME_SCALE["v3"] = float(_t["home_scale"])
except (OSError, ValueError, KeyError, TypeError):
    pass

# Home field: points added to the home team's total. Home teams have won about 55%
# of NFL games in recent seasons; with CURVE 10, a 2-point edge is worth 55% on its own.
HOME_BONUS = 2.0  # used when the home team isn't in the loudness table

# Stadium loudness: 0-100 "CA Loudness Index" from Commercial Acoustics'
# "Loudest NFL Stadiums in 2026" (commercial-acoustics.com/loudest-nfl-stadiums, updated Nov 2026).
# The home bump scales from +1 (quietest, 44) to +3 (loudest, 97); the league average is about +2.
STADIUM_LOUDNESS = {
    "chiefs": ("KC", 97), "seahawks": ("SEA", 95), "saints": ("NO", 93), "vikings": ("MIN", 92),
    "bills": ("BUF", 91), "eagles": ("PHI", 90), "packers": ("GB", 88), "broncos": ("DEN", 87),
    "steelers": ("PIT", 86), "lions": ("DET", 84), "ravens": ("BAL", 83), "browns": ("CLE", 81),
    "cardinals": ("ARI", 79), "patriots": ("NE", 77), "falcons": ("ATL", 75), "texans": ("HOU", 73),
    "colts": ("IND", 71), "raiders": ("LV", 70), "rams": ("LAR", 68), "49ers": ("SF", 66),
    "cowboys": ("DAL", 65), "bears": ("CHI", 63), "bengals": ("CIN", 61), "buccaneers": ("TB", 60),
    "dolphins": ("MIA", 58), "chargers": ("LAC", 56), "panthers": ("CAR", 55), "giants": ("NYG", 53),
    "commanders": ("WSH", 51), "jaguars": ("JAX", 48), "jets": ("NYJ", 46), "titans": ("TEN", 44),
}
LOUD_MIN, LOUD_MAX = 44, 97


def home_bonus(team_name):
    """(bonus points, loudness score or None) for a home team, by nickname or abbreviation."""
    q = (team_name or "").lower()
    for nick, (abbr, score) in STADIUM_LOUDNESS.items():
        if nick in q or q == abbr.lower() or (abbr == "WSH" and q == "was"):
            return 1 + 2 * (score - LOUD_MIN) / (LOUD_MAX - LOUD_MIN), score
    return HOME_BONUS, None
COUNTED_STATUSES = ("out", "doubtful", "injured reserve", "ir", "physically unable", "pup")

# QB depth: expected QB rating = starter * (1 - w) + backup * w
# w depends on the starter's injury status (how likely the backup ends up playing).
BACKUP_WEIGHT = {"healthy": 0.10, "questionable": 0.35, "doubtful": 0.75, "out": 1.00}
REPLACEMENT_RATING = 75.0  # used for a backup with too few passes to rate (roughly a typical backup)
MIN_ATTEMPTS = 30          # fewer pass attempts than this -> rating not trusted

# New-starter penalty: a QB thrown into the starting job hasn't settled in yet
# (timing with receivers, reading pressure). Rating points taken off by starts this season.
NEW_STARTER_PENALTY = {0: 8, 1: 6, 2: 4, 3: 2}  # 4+ starts -> no penalty

# Mobile QB bonus (version 2, run matchup): a starter who runs for MOBILE_QB_MIN+ yards a game,
# facing a run defense ranked in the bottom half (17-32), adds up to MOBILE_QB_MAX points to
# his team's run matchup. Full bonus at MOBILE_QB_FULL yards/game against the 32nd run defense.
MOBILE_QB_MIN = 30
MOBILE_QB_FULL = 50
MOBILE_QB_MAX = 10

SITE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
STANDINGS = "https://site.api.espn.com/apis/v2/sports/football/nfl/standings"
CORE = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl"

# ---------- colors (green = fine, yellow = watch, red = check now) ----------
GREEN, YELLOW, RED, BOLD, RESET = "\033[92m", "\033[93m", "\033[91m", "\033[1m", "\033[0m"
if os.name == "nt":
    os.system("")  # turns on color codes in the Windows console
if not sys.stdout.isatty() and not os.environ.get("NFL_FORCE_COLOR"):
    GREEN = YELLOW = RED = BOLD = RESET = ""


def color_score(v, good=70, bad=40):
    c = GREEN if v >= good else RED if v < bad else YELLOW
    return f"{c}{v:5.1f}{RESET}"


def color_pct(p):
    """Green = strong pick (70%+), red = strong underdog (30% or less), yellow = in between."""
    c = GREEN if p >= 70 else RED if p <= 30 else YELLOW
    return f"{c}{p:3.0f}%{RESET}"


# ---------- status line ----------
class Status:
    """One live line on screen that says what the script is doing right now.

    Spinner + current step + total seconds. Yellow while working. Turns red with
    "still waiting" when one step takes longer than SLOW seconds, so a slow server
    never looks like a frozen script. log() prints a permanent line above it.
    """
    FRAMES = "|/-\\"
    SLOW = 15

    def __init__(self):
        self.live = sys.stderr.isatty()
        self.text = ""
        self.start = self.step_start = time.time()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._width = 0
        self._thread = None

    def __enter__(self):
        if self.live:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def set(self, text):
        with self._lock:
            self.text = text
            self.step_start = time.time()
        if not self.live:
            print(f"... {text}", file=sys.stderr, flush=True)

    def log(self, text, color=""):
        with self._lock:
            self._clear()
            print(f"{color}{text}{RESET if color else ''}", file=sys.stderr, flush=True)

    def stop(self, final=None):
        self._stop.set()
        if self._thread:
            self._thread.join()
            self._thread = None
        with self._lock:
            self._clear()
        if final:
            secs = time.time() - self.start
            print(f"{GREEN}OK {final} ({secs:.0f}s){RESET}", file=sys.stderr, flush=True)

    def _clear(self):
        if self.live and self._width:
            sys.stderr.write("\r" + " " * self._width + "\r")
            sys.stderr.flush()
            self._width = 0

    @staticmethod
    def _fit(frame, text, slow, step, total):
        """Build the line so it never wraps: a wrapped line can't be redrawn in place."""
        width = max(20, shutil.get_terminal_size((80, 24)).columns - 1)
        long_x = f"  - still waiting on ESPN ({step:.0f}s)" if slow else ""
        short_x = f" - wait {step:.0f}s" if slow else ""
        tail = f"  [{total:.0f}s]"
        for extra, end in ((long_x, tail), (short_x, tail), (short_x, "")):
            line = f"{frame} {text}{extra}{end}"
            if len(line) <= width:
                return line
        # Still too long: trim the start of the text, so the count at the end stays visible.
        room = max(1, width - len(f"{frame} ~{short_x}"))
        return f"{frame} ~{text[-room:]}{short_x}"[:width]

    def _run(self):
        i = 0
        while not self._stop.wait(0.2):
            with self._lock:
                now = time.time()
                step = now - self.step_start
                slow = step > self.SLOW
                color = RED if slow else YELLOW
                line = self._fit(self.FRAMES[i % 4], self.text, slow, step, now - self.start)
                pad = max(0, self._width - len(line))
                sys.stderr.write(f"\r{color}{line}{RESET}{' ' * pad}")
                sys.stderr.flush()
                self._width = len(line)
            i += 1


# ---------- fetching ----------
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode())


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


def season_year():
    today = datetime.date.today()
    return today.year if today.month >= 3 else today.year - 1  # Jan/Feb games belong to last season


def ref_id(ref):
    m = re.search(r"/athletes/(\d+)", ref or "")
    return m.group(1) if m else None


def find_team(name, teams):
    q = name.lower().strip()
    for t in teams:
        keys = [t.get("abbreviation", ""), t.get("name", ""), t.get("displayName", ""),
                t.get("shortDisplayName", ""), t.get("location", "")]
        if q in (k.lower() for k in keys):
            return t
    for t in teams:  # loose match, e.g. "niners" / "49"
        if q in t.get("displayName", "").lower():
            return t
    sys.exit(f"Couldn't find a team called '{name}'. Try the city, nickname or abbreviation (e.g. KC).")


def load_teams():
    data = get(f"{SITE}/teams")
    return [x["team"] for x in data["sports"][0]["leagues"][0]["teams"]]


def rank(values, low_is_good):
    """{team_id: number} -> {team_id: rank 1-32}"""
    order = sorted(values, key=values.get, reverse=not low_is_good)
    return {tid: i + 1 for i, tid in enumerate(order)}


def defense_ranks():
    """Rank all teams by points allowed per game (1 = stingiest)."""
    data = get(STANDINGS)
    ppg = {}

    def walk(node):
        if isinstance(node, dict):
            for e in node.get("entries", []) or []:
                stats = {s.get("name"): s.get("value", 0) for s in e.get("stats", [])}
                games = sum(stats.get(k, 0) or 0 for k in ("wins", "losses", "ties"))
                if games:
                    ppg[str(e["team"]["id"])] = stats.get("pointsAgainst", 0) / games
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    return rank(ppg, low_is_good=True)


def stat_lookup(data):
    """Flatten ESPN's stat categories into {(category, statname): value}."""
    out = {}
    for cat in data.get("splits", {}).get("categories", []):
        for s in cat.get("stats", []):
            out[(cat.get("name"), s.get("name"))] = s.get("value")
    return out


def team_stats(team_id, year):
    return stat_lookup(get(f"{CORE}/seasons/{year}/types/2/teams/{team_id}/statistics"))


def opponent_stats(team_id, year):
    """Yards a team has ALLOWED. ESPN's unofficial feed has moved this around, so try a few spots."""
    for url in (f"{CORE}/seasons/{year}/types/2/teams/{team_id}/statistics/1",
                f"{CORE}/seasons/{year}/types/2/teams/{team_id}/statistics?opponent=true"):
        s = _safe(lambda u: stat_lookup(get(u)), url)
        if s and s.get(("rushing", "rushingYardsPerGame")) is not None:
            return s
    return None


def passer_rating(stats):
    for key in (("passing", "QBRating"), ("passing", "quarterbackRating"), ("passing", "passerRating")):
        if stats.get(key) is not None:
            return float(stats[key])
    return None


def matchup_ranks(teams, year):
    """Rank all 32 teams on rushing/passing offense and run/pass defense (yards per game)."""
    ids = [str(t["id"]) for t in teams]
    with ThreadPoolExecutor(max_workers=16) as pool:
        own = dict(zip(ids, pool.map(lambda i: _safe(team_stats, i, year), ids)))
        opp = dict(zip(ids, pool.map(lambda i: opponent_stats(i, year), ids)))

    def collect(src, cat, name):
        vals = {i: s.get((cat, name)) for i, s in src.items() if s}
        vals = {i: v for i, v in vals.items() if v is not None}
        return vals if len(vals) >= 30 else None

    out = {"rush_o": None, "pass_o": None, "rush_d": None, "pass_d": None}
    v = collect(own, "rushing", "rushingYardsPerGame")
    if v: out["rush_o"] = rank(v, low_is_good=False)
    v = collect(own, "passing", "netPassingYardsPerGame")
    if v: out["pass_o"] = rank(v, low_is_good=False)
    v = collect(opp, "rushing", "rushingYardsPerGame")
    if v: out["rush_d"] = rank(v, low_is_good=True)
    v = collect(opp, "passing", "netPassingYardsPerGame")
    if v: out["pass_d"] = rank(v, low_is_good=True)
    return out, own


def depth_chart(team_id, year):
    """Returns (set of starter athlete ids, [QB athlete ids in depth order])."""
    data = get(f"{CORE}/seasons/{year}/teams/{team_id}/depthcharts")
    ids, qbs = set(), []
    for chart in data.get("items", []):
        for key, pos in (chart.get("positions") or {}).items():
            for a in pos.get("athletes", []):
                aid = ref_id(a.get("athlete", {}).get("$ref"))
                order = a.get("rank") or a.get("slot")
                if aid and order == 1:
                    ids.add(aid)
                if aid and key.lower() == "qb":
                    qbs.append((order or 99, aid))
    qbs = [aid for _, aid in sorted(qbs)]
    return ids, list(dict.fromkeys(qbs))


def athlete_passing(aid, year):
    """(name, passer rating, attempts, games started or None, rush yards/game or None)."""
    stats = stat_lookup(get(f"{CORE}/seasons/{year}/types/2/athletes/{aid}/statistics"))
    rating = passer_rating(stats)
    att = stats.get(("passing", "passingAttempts")) or 0
    starts = stats.get(("general", "gamesStarted"))
    rush = stats.get(("rushing", "rushingYardsPerGame"))
    if rush is None:
        yds, gp = stats.get(("rushing", "rushingYards")), stats.get(("general", "gamesPlayed"))
        rush = yds / gp if yds is not None and gp else None
    name = _safe(lambda: get(f"{CORE}/seasons/{year}/athletes/{aid}").get("displayName")) or f"#{aid}"
    return name, rating, att, starts, rush


def mobile_qb_bonus(rush_ypg, their_run_def_rank):
    if not rush_ypg or rush_ypg < MOBILE_QB_MIN or their_run_def_rank <= 16:
        return 0.0
    legs = min(rush_ypg / MOBILE_QB_FULL, 1.0)
    weakness = (their_run_def_rank - 16) / 16
    return MOBILE_QB_MAX * legs * weakness


def new_starter_penalty(starts):
    return NEW_STARTER_PENALTY.get(int(starts), 0) if starts is not None else 0


def qb_status(status):
    s = (status or "").lower()
    for key in ("out", "doubtful", "questionable"):
        if key in s:
            return key
    if any(k in s for k in ("injured reserve", "ir", "pup", "physically unable")):
        return "out"
    return "healthy"


def expected_qb(starter_rating, backup_rating, status):
    w = BACKUP_WEIGHT[status]
    return starter_rating * (1 - w) + backup_rating * w


def injuries(team_id):
    """Returns list of (athlete_id, status) for every player on the injury report."""
    data = get(f"{CORE}/teams/{team_id}/injuries?limit=200")
    refs = [i["$ref"] for i in data.get("items", [])]
    with ThreadPoolExecutor(max_workers=10) as pool:
        details = list(pool.map(lambda u: _safe(get, u), refs))
    out = []
    for d in details:
        if not d:
            continue
        status = (d.get("status") or d.get("type", {}).get("description") or "").lower()
        out.append((ref_id(d.get("athlete", {}).get("$ref")), status))
    return out


# ---------- scoring ----------
def rank_score(r):
    return 100 - (r - 1) * 97 / 31


def qb_score(rating):
    return max(0.0, min(100.0, rating / 158.3 * 100))


def health_score(starters, backups):
    return max(0.0, 100 - STARTER_PENALTY * starters - BACKUP_PENALTY * backups)


def kicker_score(made, att, pr_tds=0):
    pct = (made + LEAGUE_FG40 * FG40_PRIOR_KICKS) / (att + FG40_PRIOR_KICKS)
    base = (pct - 0.5) * 200
    bonus = PR_TD_BONUS * min(pr_tds, PR_TD_CAP)
    return max(0.0, min(100.0, base + bonus))


def pr_tds_from_stats(stats):
    for key in (("returning", "puntReturnTouchdowns"), ("returning", "puntReturnTDs")):
        if stats.get(key) is not None:
            return int(stats[key])
    return None


def fg40_from_stats(stats):
    """Sum made/attempted field goals from 40+ yards out of ESPN's kicking stats."""
    made = att = 0.0
    found = False
    for (cat, name), v in stats.items():
        if cat != "kicking" or v is None:
            continue
        m = re.match(r"^fieldGoals?(Made|Attempts)(\d+)", name or "")
        if m and int(m.group(2)) >= 40:
            found = True
            if m.group(1) == "Made":
                made += v
            else:
                att += v
    return (made, att) if found else None


def parse_fg(text):
    try:
        made, att = text.split("/")
        return float(made), float(att)
    except ValueError:
        sys.exit(f"Field goals should look like made/attempted, e.g. 12/17 (got '{text}').")


def matchup(my_offense_rank, their_defense_rank):
    return max(0.0, min(100.0, 50 + (rank_score(my_offense_rank) - rank_score(their_defense_rank)) / 2))


def win_prob(a, b, curve=CURVE):
    return 1 / (1 + math.exp(-(a - b) / curve))


def total(t, version):
    return sum(w * t[k] for k, w in WEIGHTS[version].items())


# ---------- gathering ----------
FIELDS = ("qb", "backup_qb", "qb_status", "qb_starts", "qb_rush", "def", "starters", "backups", "fg40", "pr_tds",
          "rushoff", "passoff", "rushdef", "passdef")


def need(side, flag, what, team):
    sys.exit(f"Couldn't get {team}'s {what} from ESPN. Type it in with --{side}-{flag}.")


def build_team(side, name, ov, ctx, versions):
    teams, year = ctx["teams"], ctx["year"]
    t = find_team(name, teams) if teams else {"id": None, "displayName": name}
    tid = str(t["id"]) if t["id"] else None
    tname = t["displayName"]
    notes = []

    # ---- injury report + depth chart (fetched once, used for QBs and health) ----
    online = tid is not None
    hurt = (_safe(injuries, tid) or []) if online else []
    chart = _safe(depth_chart, tid, year) if online else None
    starters, qb_ids = chart if chart else (set(), [])
    status_of = {aid: s for aid, s in hurt}

    # ---- quarterbacks: today's starter + his backup ----
    s_name, b_name = "starter", "backup"
    s_rating, b_rating = ov["qb"], ov["backup_qb"]
    status = ov["qb_status"]
    starts = ov["qb_starts"]
    qb_rush = ov["qb_rush"]
    if s_rating is None and qb_ids:
        info = _safe(athlete_passing, qb_ids[0], year)
        if info:
            s_name, s_rating, att, fetched_starts, fetched_rush = info
            if qb_rush is None:
                qb_rush = fetched_rush
            if starts is None:
                starts = fetched_starts if fetched_starts is not None else att // 30
                if fetched_starts is None:
                    notes.append(f"games started not listed, estimated {starts} from pass attempts")
            if s_rating is not None and att < MIN_ATTEMPTS:
                notes.append(f"{s_name} has only {att:.0f} passes this season, "
                             f"assumed a typical {REPLACEMENT_RATING:.0f} instead")
                s_rating = REPLACEMENT_RATING
    if s_rating is None:
        s_rating = passer_rating(ctx["own"].get(tid) or (_safe(team_stats, tid, year) if online else None) or {})
        if s_rating is not None:
            notes.append("couldn't find today's starting QB, used the team's season passer rating")
        else:
            need(side, "qb", "starting QB passer rating", tname)
    if b_rating is None and len(qb_ids) > 1:
        info = _safe(athlete_passing, qb_ids[1], year)
        if info:
            b_name, b_rating, att, _, _ = info
            if b_rating is None or att < MIN_ATTEMPTS:
                b_rating = None  # too few passes to trust
    if b_rating is None:
        b_rating = REPLACEMENT_RATING
        notes.append(f"backup QB has no reliable rating, assumed {REPLACEMENT_RATING:.0f}")
    if status is None:
        status = qb_status(status_of.get(qb_ids[0])) if qb_ids else "healthy"

    drank = ov["def"] if ov["def"] is not None else ctx["def_ranks"].get(tid)
    if drank is None:
        need(side, "def", "points-allowed rank", tname)

    if ov["starters"] is not None:
        st, bk = ov["starters"], ov["backups"] or 0
    else:
        if chart is None:
            notes.append("depth chart unavailable, counted every injury as a backup")
        counted = [aid for aid, s in hurt if any(k in s for k in COUNTED_STATUSES)]
        st = sum(1 for aid in counted if aid in starters)
        bk = len(counted) - st

    penalty = new_starter_penalty(starts)
    s_rating -= penalty
    rating = expected_qb(s_rating, b_rating, status)

    # ---- kicker: field goals from 40+ ----
    fg = parse_fg(ov["fg40"]) if ov["fg40"] else None
    if fg is None and online:
        fg = fg40_from_stats(ctx["own"].get(tid) or _safe(team_stats, tid, year) or {})
    if fg is None:
        need(side, "fg40", "field goals from 40+ yards (made/attempted)", tname)
    pr_tds = ov["pr_tds"]
    if pr_tds is None and online:
        pr_tds = pr_tds_from_stats(ctx["own"].get(tid) or _safe(team_stats, tid, year) or {})
        if pr_tds is None:
            notes.append("punt return TDs not found, counted as 0")
    pr_tds = pr_tds or 0

    ranks = {}
    if MATCHUPS & set(versions):
        for flag, key, what in (("rushoff", "rush_o", "rushing offense rank"),
                                ("passoff", "pass_o", "passing offense rank"),
                                ("rushdef", "rush_d", "run defense rank"),
                                ("passdef", "pass_d", "pass defense rank")):
            r = ov[flag]
            if r is None:
                r = (ctx["mranks"].get(key) or {}).get(tid)
            if r is None:
                need(side, flag, what, tname)
            ranks[flag] = r

    return dict(name=tname, abbr=t.get("abbreviation"), rating=rating, rank=drank, starters=st, backups=bk, notes=notes,
                s_name=s_name, s_rating=s_rating, b_name=b_name, b_rating=b_rating, status=status,
                fg=fg, pr_tds=pr_tds, k=kicker_score(*fg, pr_tds), starts=starts, penalty=penalty,
                qb_rush=qb_rush,
                qb=qb_score(rating), d=rank_score(drank), h=health_score(st, bk), ranks=ranks)


def add_matchups(a, b):
    for me, them in ((a, b), (b, a)):
        me["mobile"] = mobile_qb_bonus(me["qb_rush"], them["ranks"]["rushdef"])
        me["run"] = min(100.0, matchup(me["ranks"]["rushoff"], them["ranks"]["rushdef"]) + me["mobile"])
        me["pass"] = matchup(me["ranks"]["passoff"], them["ranks"]["passdef"])


# ---------- output ----------
def print_team(t, opp, versions):
    print(f"\n{BOLD}{t['name']}{RESET}")
    st_color = {"healthy": GREEN, "questionable": YELLOW}.get(t["status"], RED)
    w = BACKUP_WEIGHT[t["status"]]
    print(f"  QB           {color_score(t['qb'])}   (expected rating {t['rating']:.1f})")
    print(f"     starter   {t['s_name']} {t['s_rating']:.1f}  {st_color}[{t['status']}]{RESET}  {1 - w:.0%}")
    if t["penalty"]:
        print(f"     {RED}new starter: {t['starts']} starts this season, -{t['penalty']} rating{RESET}")
    print(f"     backup    {t['b_name']} {t['b_rating']:.1f}  {w:.0%}")
    print(f"  Defense      {color_score(t['d'])}   (#{t['rank']} in points allowed)")
    print(f"  Health       {color_score(t['h'])}   ({t['starters']} starters, {t['backups']} backups out)")
    made, att = t["fg"]
    pct = f"{made / att:.0%}" if att else "no attempts"
    bump = f", +{PR_TD_BONUS * min(t['pr_tds'], PR_TD_CAP)} for {t['pr_tds']} punt return TD" if t["pr_tds"] else ""
    print(f"  Special tms  {color_score(t['k'])}   ({made:.0f}/{att:.0f} FGs from 40+, {pct}{bump})")
    if MATCHUPS & set(versions):
        r, o = t["ranks"], opp["ranks"]
        print(f"  Run matchup  {color_score(t['run'])}   (#{r['rushoff']} rushing O vs #{o['rushdef']} run D)")
        if t["mobile"]:
            print(f"     {GREEN}mobile QB: {t['qb_rush']:.0f} rush yds/game vs a weak run D, +{t['mobile']:.1f}{RESET}")
        print(f"  Pass matchup {color_score(t['pass'])}   (#{r['passoff']} passing O vs #{o['passdef']} pass D)")
    for v in versions:
        print(f"  {BOLD}Total {v}     {color_score(total(t, v))}{RESET}")
    for n in t["notes"]:
        print(f"  {YELLOW}note: {n}{RESET}")


def resolve_versions(model="best"):
    if model == "best":
        return ["v3" if "v3" in WEIGHTS else "v2"]
    if model == "all":
        return [v for v in ("v1", "v2", "v3") if v in WEIGHTS]
    return [model]


def predict_game(away, home, neutral=False, model="best", ctx=None, progress=None):
    """Predict one game with live ESPN data. Returns a dict with both team breakdowns
    (a = away, b = home), the home bump, and the away team's win chance per version.
    ctx can be passed back in to reuse league-wide data between games (it is returned too).
    Raises SystemExit with a user-facing message when data is missing."""
    progress = progress or (lambda text: None)
    versions = resolve_versions(model)
    none = {k: None for k in FIELDS}
    if ctx is None or not ctx.get("teams") or (MATCHUPS & set(versions) and not ctx.get("mranks")):
        ctx = {"teams": None, "year": season_year(), "def_ranks": {}, "mranks": {}, "own": {}}
        try:
            progress("Loading the team list from ESPN")
            ctx["teams"] = load_teams()
            progress("Ranking all 32 defenses by points allowed")
            ctx["def_ranks"] = defense_ranks()
            if MATCHUPS & set(versions):
                progress("Reading rushing and passing stats for all 32 teams")
                ctx["mranks"], ctx["own"] = matchup_ranks(ctx["teams"], ctx["year"])
        except Exception as e:
            raise SystemExit(f"Couldn't reach ESPN ({e}). Check your connection and try again.")
    progress(f"Checking {away}: QBs, injuries, kicker")
    a = build_team("a", away, none, ctx, versions)
    progress(f"Checking {home}: QBs, injuries, kicker")
    b = build_team("b", home, none, ctx, versions)
    if MATCHUPS & set(versions):
        add_matchups(a, b)
    bump, loud = (0.0, None) if neutral else home_bonus(b["name"])
    results = {v: win_prob(total(a, v), total(b, v) + bump * HOME_SCALE.get(v, 1.0), CURVES.get(v, CURVE)) * 100
               for v in versions}
    return {"a": a, "b": b, "bump": bump, "loud": loud, "neutral": neutral,
            "versions": versions, "results": results, "ctx": ctx}


def main():
    p = argparse.ArgumentParser(description="Predict an NFL matchup.")
    p.add_argument("team_a")
    p.add_argument("team_b")
    p.add_argument("--model", choices=("best", "v1", "v2", "v3", "all"), default="best",
                   help="best = the tuned version if tune.py has run, else v2 (default); "
                        "v1 = simple, v2 = run/pass matchups, v3 = tuned; all = every version side by side")
    p.add_argument("--home", choices=("a", "b", "neutral"), default="b",
                   help="which team is at home: b (the second team, default), a, or neutral")
    for side in ("a", "b"):
        p.add_argument(f"--{side}-qb", type=float, help="starting QB's passer rating")
        p.add_argument(f"--{side}-backup-qb", type=float, help="backup QB's passer rating")
        p.add_argument(f"--{side}-qb-starts", type=int,
                       help="games the starting QB has started this season (under 4 = new-starter penalty)")
        p.add_argument(f"--{side}-qb-rush", type=float,
                       help="starting QB's rushing yards per game (30+ vs a bottom-half run D = mobile QB bonus)")
        p.add_argument(f"--{side}-qb-status", choices=tuple(BACKUP_WEIGHT),
                       help="starting QB's injury status (sets how much the backup counts)")
        p.add_argument(f"--{side}-def", type=int, help="points-allowed rank (1-32)")
        p.add_argument(f"--{side}-fg40", help="field goals from 40+ yards, made/attempted, e.g. 12/17")
        p.add_argument(f"--{side}-pr-tds", type=int, help="punt return touchdowns this season")
        p.add_argument(f"--{side}-starters", type=int, help="injured starters")
        p.add_argument(f"--{side}-backups", type=int, help="injured backups")
        p.add_argument(f"--{side}-rushoff", type=int, help="rushing offense rank (1-32)")
        p.add_argument(f"--{side}-passoff", type=int, help="passing offense rank (1-32)")
        p.add_argument(f"--{side}-rushdef", type=int, help="run defense rank (1-32)")
        p.add_argument(f"--{side}-passdef", type=int, help="pass defense rank (1-32)")
    args = p.parse_args()
    if args.model == "best":
        versions = ["v3" if "v3" in WEIGHTS else "v2"]
    elif args.model == "all":
        versions = [v for v in ("v1", "v2", "v3") if v in WEIGHTS]
    else:
        versions = [args.model]
    if "v3" in versions and "v3" not in WEIGHTS:
        sys.exit("No tuned version yet. Run tune.py first (menu: Tune the weights).")

    def ov(side):
        return {k: getattr(args, f"{side}_{k}") for k in FIELDS}

    oa, ob = ov("a"), ov("b")
    needed = ["qb", "def", "starters", "fg40"] +(["rushoff", "passoff", "rushdef", "passdef"] if MATCHUPS & set(versions) else [])
    all_manual = all(oa[k] is not None and ob[k] is not None for k in needed)

    ctx = {"teams": None, "year": season_year(), "def_ranks": {}, "mranks": {}, "own": {}}
    with Status() as st:
        if not all_manual:
            try:
                st.set("Loading the team list from ESPN")
                ctx["teams"] = load_teams()
                if oa["def"] is None or ob["def"] is None:
                    st.set("Ranking all 32 defenses by points allowed")
                    ctx["def_ranks"] = defense_ranks()
                if MATCHUPS & set(versions):
                    st.set("Reading rushing and passing stats for all 32 teams")
                    ctx["mranks"], ctx["own"] = matchup_ranks(ctx["teams"], ctx["year"])
            except Exception as e:
                st.stop()
                sys.exit(f"Couldn't reach ESPN ({e}). Check your connection, or pass every number by hand.")

        if not all_manual:
            st.set(f"Checking {args.team_a}: QBs, injuries, kicker")
        a = build_team("a", args.team_a, oa, ctx, versions)
        if not all_manual:
            st.set(f"Checking {args.team_b}: QBs, injuries, kicker")
        b = build_team("b", args.team_b, ob, ctx, versions)
        st.stop("Data ready" if not all_manual else None)
    if MATCHUPS & set(versions):
        add_matchups(a, b)
    print_team(a, b, versions)
    print_team(b, a, versions)

    home_a = home_b = 0.0
    if args.home == "neutral":
        print(f"\n{BOLD}Win chance{RESET}  (neutral field, no home bump)")
    else:
        host = a if args.home == "a" else b
        bump, loud = home_bonus(host["name"])
        if args.home == "a":
            home_a = bump
        else:
            home_b = bump
        c = GREEN if bump >= 2.5 else YELLOW if bump >= 1.5 else RED
        why = f"stadium loudness {loud}/100" if loud is not None else "stadium not in the loudness table"
        print(f"\n{BOLD}Win chance{RESET}  ({host['name']} at home: {c}+{bump:.1f}{RESET}, {why})")
    results = {}
    for v in versions:
        hs = HOME_SCALE.get(v, 1.0)
        pa = win_prob(total(a, v) + home_a * hs, total(b, v) + home_b * hs, CURVES.get(v, CURVE)) * 100
        results[v] = pa
        print(f"  {v} {LABELS[v]}  {a['name']} {color_pct(pa)}  vs  {b['name']} {color_pct(100 - pa)}")

    if len(results) >= 2:
        gap = max(results.values()) - min(results.values())
        same_pick = len({p > 50 for p in results.values()}) == 1
        if same_pick and gap < 10:
            print(f"  {GREEN}All versions agree (only {gap:.0f} points apart).{RESET}")
        elif same_pick:
            print(f"  {YELLOW}Same favorite, but {gap:.0f} points apart - the run/pass matchups matter here.{RESET}")
        else:
            print(f"  {RED}The versions pick different winners - treat this game as a toss-up.{RESET}")
    print()


if __name__ == "__main__":
    main()
