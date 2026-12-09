#!/usr/bin/env python3
"""
NFL Predictor - full-screen terminal app (retro green terminal style).

    python tui.py

Tabs (keys 1-4 or Left/Right):
    WEEK      every game of a week: list on the left, breakdown on the right
    GAME      predict any matchup; keeps a list of what you've checked
    BACKTEST  run the backtest on a season and read the results
    TUNE      run the weight tuner, see the saved mix

Keys: Up/Down select, Enter run, Tab/Shift-Tab sub-tabs, / type, N neutral site,
R reload, ? help, Q quit.

Needs Textual (pip install textual). The plain scripts (predict.py, week.py,
backtest.py, tune.py) still work without it.
"""

import datetime
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import ContentSwitcher, Input, Label, ListItem, ListView, Static, Tab, Tabs

import predict
import week as weekmod

APP_DIR = os.path.dirname(os.path.abspath(__file__))

PHOSPHOR, DIM, BG, AMBER, RED = "#33ff66", "#1f9940", "#071207", "#ffb000", "#ff4040"
SLOW = 15  # seconds before a step counts as slow (status turns amber)
FRAMES = "|/-\\"

MAIN_TABS = [("week", "WEEK"), ("game", "GAME"), ("backtest", "BACKTEST"), ("tune", "TUNE")]
SUB_TABS = {
    "week": [("all", "ALL"), ("strong", "STRONG 70%+"), ("played", "PLAYED")],
    "game": [("best", "BEST VERSION"), ("allv", "ALL VERSIONS")],
    "backtest": [("results", "RESULTS"), ("how", "HOW IT WORKS")],
    "tune": [("results", "RESULTS"), ("saved", "SAVED MIX"), ("how", "HOW IT WORKS")],
}
KEYS = "↑↓ select  ←→ tabs  TAB sub-tabs  ENTER run  / type  R reload  ? help  Q quit"

HOW_BACKTEST = """[b]HOW THE BACKTEST WORKS[/b]

Every finished game from week 4 on is predicted again, using only
stats from the weeks [b]before[/b] that game. No peeking at the future.

Then each pick is checked against the real winner.

[b]correct[/b]      share of games where the favorite won
[b]confidence[/b]   how honest the percentages are
             lower is better; a coin flip scores 0.250

Not tested here: injuries and kickers. Past injury reports
and kick distances aren't in the saved games.

First run of a season downloads every game (a few minutes).
After that it's saved and takes seconds."""

HOW_TUNE = """[b]HOW THE TUNER WORKS[/b]

It tries 21,760 weight mixes on every season you've backtested:
QB, defense, run and pass weights, the home bump size, and
how fast a score gap turns into a big win chance.

It keeps the mix with the best confidence score and saves it
as [b]v3 tuned[/b]. Predictions keep using [b]v4 power[/b]: on 2,093
past games it beat every tuned mix of the old parts.

[b]Fair test[/b]: it also tunes on one season and tests on another
it never saw. If the tuned mix still wins there, the gain is real.

Backtest at least two seasons first (BACKTEST tab)."""

CSS = f"""
Screen {{ background: {BG}; color: {PHOSPHOR}; overflow: hidden hidden; }}
#panes {{ height: 1fr; }}
#panes > Vertical {{ height: 1fr; }}
#topbar {{ height: 2; }}
.icon {{ width: 5; height: 1; margin: 0 1; background: {PHOSPHOR}; color: {BG}; text-style: bold;
         content-align: center middle; }}
.icon:hover {{ background: {DIM}; }}
Tabs {{ background: {BG}; width: 1fr; height: 2; }}
Tab {{ color: {DIM}; text-style: bold; padding: 0 1; }}
Tab.-active {{ color: {PHOSPHOR}; text-style: bold; }}
Tab:hover {{ color: {PHOSPHOR}; }}
Underline > .underline--bar {{ color: {PHOSPHOR}; background: {DIM}; }}
Tabs.sub {{ height: 2; width: 100%; }}
Tabs.sub Tab {{ text-style: none; }}
Tabs.sub Tab.-active {{ text-style: bold; }}
.mode {{ height: 1; width: 100%; color: {DIM}; text-style: bold; content-align: center middle; }}
.mode.live {{ color: {PHOSPHOR}; }}
.mode.watch {{ color: {AMBER}; }}
.mode.bad {{ color: {RED}; }}
Input {{ background: {BG}; color: {PHOSPHOR}; border: none; height: 1; padding: 0 1; margin: 0 1; }}
Input:focus {{ background: #0e2a12; }}
Input > .input--placeholder {{ color: {DIM}; }}
Input > .input--cursor {{ background: {PHOSPHOR}; color: {BG}; }}
.inputs {{ height: 1; }}
.inputs Input {{ width: 1fr; }}
.body {{ height: 1fr; }}
ListView {{ background: {BG}; width: 45%; border-right: solid {DIM}; scrollbar-size-vertical: 1; }}
ListView:focus {{ border-right: solid {PHOSPHOR}; }}
ListItem {{ background: {BG}; padding: 0 1; height: 1; }}
ListItem Label {{ color: {PHOSPHOR}; width: 100%; }}
ListItem.lean Label {{ color: {AMBER}; }}
ListItem.toss Label {{ color: {RED}; }}
ListItem.wrong Label {{ color: {RED}; }}
ListItem.muted Label {{ color: {DIM}; }}
ListItem.day {{ background: {BG}; }}
ListItem.day Label {{ color: {DIM}; text-style: bold; }}
ListItem.-highlight {{ background: {PHOSPHOR}; }}
ListItem.-highlight Label {{ color: {BG}; text-style: bold; }}
ListView:focus > ListItem.-highlight {{ background: {PHOSPHOR}; }}
.detail {{ padding: 0 2; scrollbar-size-vertical: 1; }}
#statusbar {{ height: 3; }}
#statusbar Static {{ border: solid {PHOSPHOR}; background: #0e2a12; color: {PHOSPHOR}; padding: 0 1;
                    width: 1fr; height: 3; text-style: bold; }}
#statusbar #sb-work {{ width: 2fr; }}
#statusbar .watch {{ color: {AMBER}; border: solid {AMBER}; }}
#statusbar .bad {{ color: {RED}; border: solid {RED}; }}
#keys {{ height: 1; color: {DIM}; padding: 0 1; }}
Toast {{ background: #0e2a12; color: {PHOSPHOR}; border-left: wide {PHOSPHOR}; }}
"""


# ---------- helpers ----------
def strength(pct):
    """(css class, word) for a favorite's win chance."""
    if pct >= 70:
        return "strong", "STRONG"
    if pct >= 60:
        return "lean", "LEAN"
    return "toss", "TOSS-UP"


def color_of(cls):
    return {"strong": PHOSPHOR, "lean": AMBER, "toss": RED, "wrong": RED}.get(cls, PHOSPHOR)


def short(team):
    return team["name"].split()[-1]


def edge_text(diff, name):
    if abs(diff) < 5:
        return Text("even", style=DIM)
    return Text(f"{'+' * min(3, 1 + int(abs(diff) // 15))} {name}", style=PHOSPHOR)


def breakdown(a, b, bump, pct_away, version_lines, notes=(), header_extra=None):
    """Rich renderable for one game: headline, stat table, notes."""
    fav, pct = (a, pct_away) if pct_away > 50 else (b, 100 - pct_away)
    cls, word = strength(pct)
    title = Text()
    title.append(f"{short(fav).upper()} {pct:.0f}%", style=f"bold {color_of(cls)}")
    title.append(f"   {word}", style=f"bold {color_of(cls)}")
    parts = [title]
    if header_extra:
        parts.append(header_extra)
    parts.append(Text(f"{a['name']} at {b['name']}", style=DIM))

    t = Table(box=None, show_header=True, header_style=f"bold {PHOSPHOR}", pad_edge=False, padding=(0, 1))
    an, bn = a.get("abbr") or short(a)[:3].upper(), b.get("abbr") or short(b)[:3].upper()
    t.add_column("", style=f"bold {PHOSPHOR}", no_wrap=True)
    t.add_column(an.upper(), justify="right", style=PHOSPHOR, no_wrap=True)
    t.add_column(bn.upper(), justify="right", style=PHOSPHOR, no_wrap=True)
    t.add_column("EDGE", no_wrap=True)
    rows = [("QB", "qb4" if a.get("pow") is not None else "qb")]
    if a.get("pow") is not None:
        rows += [("POWER", "pow")]
    rows += [("DEFENSE", "d"), ("HEALTH", "h"), ("KICKING", "k")]
    if "run" in a:
        rows += [("RUN GAME", "run"), ("PASS GAME", "pass")]
    for label, key in rows:
        av, bv = a.get(key, 0), b.get(key, 0)
        t.add_row(label, f"{av:.0f}", f"{bv:.0f}", edge_text(av - bv, an if av > bv else bn))
    t.add_row("HOME", "", f"+{bump:.1f}" if bump else "-", Text("neutral" if not bump else "", style=DIM))
    parts += [Text(""), t, Text("")]

    qb = Text()
    for team in (a, b):
        qb.append(f"{short(team)} QB: ", style=f"bold {PHOSPHOR}")
        qb.append(f"{team['s_name']} {team['s_rating']:.0f}", style=PHOSPHOR)
        if team.get("penalty"):
            qb.append(f"  new starter -{team['penalty']}", style=AMBER)
        if team.get("status") not in (None, "healthy"):
            qb.append(f"  {team['status'].upper()}", style=RED if team["status"] in ("out", "doubtful") else AMBER)
        qb.append("\n")
    parts.append(qb)
    for line in version_lines:
        parts.append(line)
    for n in notes:
        parts.append(Text(f"note: {n}", style=AMBER))
    return Group(*parts)


def run_script(args, progress):
    """Run one of the plain scripts, stream its status lines to progress(),
    return (exit code, colored stdout, last error line)."""
    env = dict(os.environ, NFL_FORCE_COLOR="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([sys.executable, "-u"] + args, cwd=APP_DIR, env=env, text=True,
                            encoding="utf-8", errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    last = [""]

    def read_err():
        for raw in proc.stderr:
            line = re.sub(r"\x1b\[[0-9;]*m", "", raw).strip()
            if not line:
                continue
            last[0] = line
            if line.startswith("... "):
                progress(line[4:])
            elif line.startswith("downloaded") or line.startswith("Using"):
                progress(line)

    t = threading.Thread(target=read_err, daemon=True)
    t.start()
    out = proc.stdout.read()
    proc.wait()
    t.join(timeout=2)
    return proc.returncode, out, last[0]


def saved_seasons():
    return sorted(re.search(r"(\d{4})", f).group(1) for f in glob.glob(os.path.join(APP_DIR, "nfl_cache_*.json")))


# ---------- the app ----------
class NFLApp(App):
    CSS = CSS
    TITLE = "NFL PREDICTOR"
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("escape", "escape", show=False),
        Binding("question_mark", "help", "Help"),
        Binding("r", "reload", "Reload"),
        Binding("n", "neutral", show=False),
        Binding("slash", "type", show=False),
        Binding("left", "main_tab(-1)", show=False),
        Binding("right", "main_tab(1)", show=False),
        Binding("tab", "sub_tab(1)", show=False, priority=True),
        Binding("shift+tab", "sub_tab(-1)", show=False, priority=True),
        Binding("1", "goto('week')", show=False),
        Binding("2", "goto('game')", show=False),
        Binding("3", "goto('backtest')", show=False),
        Binding("4", "goto('tune')", show=False),
    ]

    def __init__(self):
        super().__init__()
        self.version = predict.best_version()
        self.busy = None          # current step text while working
        self.busy_start = self.step_start = 0.0
        self.last_msg = ("READY", "")
        self.frame = 0
        self.sub = {k: v[0][0] for k, v in SUB_TABS.items()}
        self.week_rows, self.week_label, self.week_shown = [], None, []
        self.week_items, self.week_requested = [], None
        self.games, self.ctx, self.neutral = [], None, False
        self.bt_out = {}
        self.tune_out = None

    # ----- layout -----
    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static("[R]", id="icon-reload", classes="icon", markup=False)
            yield Tabs(*[Tab(f" {n} ", id=f"tab-{k}") for k, n in MAIN_TABS], id="maintabs")
            yield Static("[?]", id="icon-help", classes="icon", markup=False)
        with ContentSwitcher(initial="pane-week", id="panes"):
            for key, _ in MAIN_TABS:
                with Vertical(id=f"pane-{key}"):
                    yield Tabs(*[Tab(f" {n} ", id=f"sub-{key}-{s}") for s, n in SUB_TABS[key]],
                               id=f"subtabs-{key}", classes="sub")
                    yield Static("STANDBY", id=f"mode-{key}", classes="mode")
                    if key == "week":
                        yield Input(placeholder="Week number - Enter for this week", id="in-week",
                                    type="integer")
                    elif key == "game":
                        with Horizontal(classes="inputs"):
                            yield Input(placeholder="Away team (e.g. Texans)", id="in-away")
                            yield Input(placeholder="Home team (e.g. Steelers)", id="in-home")
                    elif key == "backtest":
                        yield Input(placeholder="Season year - Enter to add (e.g. 2024)", id="in-season",
                                    type="integer")
                    with Horizontal(classes="body"):
                        yield ListView(id=f"list-{key}")
                        with VerticalScroll(classes="detail", id=f"scroll-{key}"):
                            yield Static(id=f"detail-{key}")
        with Horizontal(id="statusbar"):
            yield Static(id="sb-version")
            yield Static(id="sb-count")
            yield Static(id="sb-work")
            yield Static(id="sb-clock")
        yield Static(KEYS, id="keys")

    def on_mount(self):
        self.set_interval(0.2, self.tick)
        self.bracket_tabs("maintabs", "tab-week")
        for key in SUB_TABS:
            self.bracket_tabs(f"subtabs-{key}", f"sub-{key}-{self.sub[key]}")
        self.query_one("#sb-version", Static).update(
            f"{self.version.upper()} {predict.LABELS[self.version].strip().upper()}")
        self.fill_backtest_list()
        self.fill_tune_list()
        self.render_game_detail()
        self.query_one("#detail-week", Static).update(Text(
            "Loading this week's games from ESPN...\n\nType a week number above to load another week.",
            style=DIM))
        self.query_one("#list-week", ListView).focus()
        self.update_count()
        self.load_week(None)

    # ----- tabs -----
    def bracket_tabs(self, tabs_id, active_id):
        tabs = self.query_one(f"#{tabs_id}", Tabs)
        for tab in tabs.query(Tab):
            name = str(tab.label).strip(" ┌┐")
            tab.label = f"┌{name}┐" if tab.id == active_id else f" {name} "

    @property
    def current(self):
        return self.query_one("#panes", ContentSwitcher).current.replace("pane-", "")

    @on(Tabs.TabActivated)
    def tab_activated(self, event: Tabs.TabActivated):
        tabs_id, tab_id = event.tabs.id, event.tab.id
        self.bracket_tabs(tabs_id, tab_id)
        if tabs_id == "maintabs":
            key = tab_id.replace("tab-", "")
            self.query_one("#panes", ContentSwitcher).current = f"pane-{key}"
            self.query_one(f"#list-{key}", ListView).focus()
        else:
            key = tabs_id.replace("subtabs-", "")
            self.sub[key] = tab_id.replace(f"sub-{key}-", "")
            self.refresh_pane(key)
        self.update_count()

    def action_main_tab(self, step):
        keys = [k for k, _ in MAIN_TABS]
        i = (keys.index(self.current) + step) % len(keys)
        self.action_goto(keys[i])

    def action_goto(self, key):
        self.query_one("#maintabs", Tabs).active = f"tab-{key}"

    def action_sub_tab(self, step):
        key = self.current
        subs = [s for s, _ in SUB_TABS[key]]
        i = (subs.index(self.sub[key]) + step) % len(subs)
        self.query_one(f"#subtabs-{key}", Tabs).active = f"sub-{key}-{subs[i]}"

    def refresh_pane(self, key):
        {"week": self.fill_week_list, "game": self.render_game_detail,
         "backtest": self.render_backtest_detail, "tune": self.render_tune_detail}[key]()

    # ----- keys -----
    def action_help(self):
        self.notify("1-4 or ←→  switch tabs\nTAB / Shift-TAB  sub-tabs\n↑↓  select   ENTER  run\n"
                    "/  type in the box   ESC  back to the list\nN  neutral site (GAME tab)\n"
                    "R  reload   Q  quit", title="KEYS", timeout=8)

    def action_type(self):
        inputs = self.query_one(f"#pane-{self.current}").query(Input)
        if inputs:
            inputs.first().focus()

    def action_escape(self):
        if isinstance(self.focused, Input):
            self.query_one(f"#list-{self.current}", ListView).focus()
        else:
            self.exit()

    def action_neutral(self):
        if self.current != "game":
            return
        self.neutral = not self.neutral
        self.game_crumbs()

    def action_reload(self):
        key = self.current
        if key == "week":
            self.load_week(self.week_label_requested())
        elif key == "game":
            self.ctx = None
            self.notify("League data will reload on the next game.", timeout=3)
        elif key == "backtest":
            self.run_selected_backtest()
        else:
            self.run_tuner()

    def on_click(self, event):
        wid = getattr(event.widget, "id", None)
        if wid == "icon-help":
            self.action_help()
        elif wid == "icon-reload":
            self.action_reload()
        elif wid and wid.startswith("mode-game"):
            self.action_neutral()

    # ----- status bar -----
    def start_work(self, text):
        self.busy = text
        self.busy_start = self.step_start = time.time()

    def step(self, text):
        self.busy = text
        self.step_start = time.time()

    def finish(self, msg, bad=False):
        secs = time.time() - self.busy_start
        self.busy = None
        self.last_msg = (msg if bad else f"OK {msg} ({secs:.0f}s)", "bad" if bad else "")

    def progress_cb(self):
        return lambda text: self.call_from_thread(self.step, text)

    def tick(self):
        now = time.time()
        work_w = self.query_one("#sb-work", Static)
        width = max(10, work_w.size.width - 2)
        work_w.remove_class("watch", "bad")
        if self.busy:
            slow = now - self.step_start > SLOW
            tail = f" wait {now - self.step_start:.0f}s" if slow else f" {now - self.busy_start:.0f}s"
            room = width - 2 - len(tail)
            text = self.busy if len(self.busy) <= room else "~" + self.busy[-(room - 1):]
            work_w.update(f"{FRAMES[self.frame % 4]} {text}{tail}")
            if slow:
                work_w.add_class("watch")
            self.frame += 1
        else:
            msg, cls = self.last_msg
            work_w.update(msg if len(msg) <= width else msg[:width - 1] + "~")
            if cls:
                work_w.add_class(cls)
        self.query_one("#sb-clock", Static).update(datetime.datetime.now().strftime("%a %I:%M %p").upper())

    def update_count(self):
        key = self.current
        if key == "week":
            played = [weekmod.result_of(r)[0] for r in self.week_rows]
            done = [p for p in played if p]
            if done:
                txt = f"W{self.week_label} {done.count('right')}/{len(done)} RIGHT"
            elif self.week_rows:
                txt = f"W{self.week_label} {len(self.week_rows)} GAMES"
            else:
                txt = "NO WEEK LOADED"
        elif key == "game":
            txt = f"{len(self.games)} CHECKED"
        elif key == "backtest":
            txt = f"{len(saved_seasons())} SAVED"
        else:
            txt = "TUNED" if "v3" in predict.WEIGHTS else "NOT TUNED"
        self.query_one("#sb-count", Static).update(txt)

    def set_mode(self, key, text, cls="", compact=None):
        """Top info line of each tab: TODAY TUE 12/8 >> part >> part. Drops parts from the end to fit."""
        m = self.query_one(f"#mode-{key}", Static)
        now = datetime.datetime.now()
        parts = [f"TODAY {now.strftime('%a').upper()} {now.month}/{now.day}"]
        parts += text if isinstance(text, (list, tuple)) else [text]
        width = (m.size.width or self.size.width or 80) - 2
        # try: full parts wide-spaced, full parts tight, compact parts, then drop parts from the end
        options = [(parts, "  >>  "), (parts, " >> ")]
        if compact:
            options.append((parts[:1] + list(compact), " >> "))
        line = next((sep.join(p) for p, sep in options if len(sep.join(p)) <= width), None)
        if line is None:
            p = list(options[-1][0])
            while len(p) > 2 and len(" >> ".join(p)) > width:
                p.pop()
            line = " >> ".join(p)
        m.update(line)
        m.remove_class("live", "watch", "bad")
        if cls:
            m.add_class(cls)

    # ----- WEEK -----
    def week_label_requested(self):
        val = self.query_one("#in-week", Input).value.strip()
        return int(val) if val.isdigit() else None

    @on(Input.Submitted, "#in-week")
    def week_submitted(self, event):
        self.load_week(self.week_label_requested())
        self.query_one("#list-week", ListView).focus()

    @work(thread=True, exclusive=True, group="week")
    def load_week(self, wk):
        self.call_from_thread(self.start_work, "Loading week" if wk else "Loading this week")
        self.call_from_thread(self.set_mode, "week", [f"LOADING WEEK {wk}" if wk else "LOADING THIS WEEK"],
                              "watch")
        self.week_requested = wk
        try:
            rows, label, _ = weekmod.predict_week(wk, None, self.progress_cb())
        except weekmod.WeekError as e:
            self.call_from_thread(self.week_failed, str(e))
            return
        self.call_from_thread(self.week_loaded, rows, label)

    def week_failed(self, msg):
        self.finish(f"CHECK: {msg}", bad=True)
        self.set_mode("week", ["OFFLINE - CHECK CONNECTION"], "bad")
        self.query_one("#detail-week", Static).update(Text(msg, style=RED))

    def week_loaded(self, rows, label):
        self.week_rows, self.week_label = rows, label
        self.finish(f"Week {label}: {len(rows)} games")
        self.week_crumbs()
        self.fill_week_list()
        self.update_count()

    def week_crumbs(self):
        rows = self.week_rows
        season = rows[0].get("season") if rows else None
        which = f"WEEK {self.week_label}" + (" (THIS WEEK)" if self.week_requested is None else "")
        times = sorted(weekmod.local_time(r["date"]) for r in rows if weekmod.local_time(r["date"]))
        span = (f"{weekmod.day_label(rows[0]['date']).title()}" if not times else
                f"{times[0].strftime('%a').upper()} {times[0].month}/{times[0].day} - "
                f"{times[-1].strftime('%a').upper()} {times[-1].month}/{times[-1].day}")
        done = sum(r.get("state") == "post" for r in rows)
        live = sum(r.get("state") == "in" for r in rows)
        left = len(rows) - done - live
        counts = f"{done} PLAYED" + (f", {live} LIVE" if live else "") + f", {left} TO PLAY"
        parts = [f"{season} SEASON" if season else "SEASON", which, span, counts]
        short_span = (f"{times[0].month}/{times[0].day}-{times[-1].month}/{times[-1].day}" if times else "")
        compact = [str(season or ""), f"WEEK {self.week_label}" + (" THIS WEEK" if self.week_requested is None else ""),
                   short_span, f"{done}/{len(rows)} PLAYED"]
        self.set_mode("week", parts, "live" if self.week_requested is None else "watch",
                      compact=[c for c in compact if c])

    def on_resize(self, event):
        if self.week_rows:
            self.week_crumbs()

    def fill_week_list(self):
        lv = self.query_one("#list-week", ListView)
        mode = self.sub["week"]
        rows = self.week_rows
        if mode == "strong":
            rows = [r for r in rows if r.get("pct", 0) >= 70]
        elif mode == "played":
            rows = [r for r in rows if weekmod.result_of(r)[0]]
        self.week_shown = rows
        self.week_items = []
        lv.clear()
        last_day = None
        for r in sorted(rows, key=lambda r: r.get("date") or ""):
            day = weekmod.day_label(r["date"])
            if day != last_day:
                n = sum(weekmod.day_label(x["date"]) == day for x in rows)
                lv.append(ListItem(Label(f"-- {day} ({n}) " + "-" * 30), classes="day", disabled=True))
                self.week_items.append(("day", day))
                last_day = day
            game = f"{r['away_short']} at {r['home_short']}"
            if "error" in r:
                lv.append(ListItem(Label(f"{game[:22]:<22} N/A"), classes="toss"))
                self.week_items.append(r)
                continue
            else:
                res, _ = weekmod.result_of(r)
                cls, _ = strength(r["pct"])
                mark = {"right": " +", "wrong": " x"}.get(res, "  ")
                if r.get("state") == "in":
                    mark = " *"
                item = ListItem(Label(f"{game[:22]:<22}{r['pct']:3.0f}%{mark}"),
                                classes="wrong" if res == "wrong" else cls)
            lv.append(item)
            self.week_items.append(r)
        if not rows and self.week_label is None:
            return  # still loading the first week - keep the loading message
        if not rows:
            self.query_one("#detail-week", Static).update(Text(
                {"strong": "No 70%+ picks this week.", "played": "No games played yet."}.get(mode, "No games."),
                style=DIM))
        else:
            first = next(i for i, it in enumerate(self.week_items) if isinstance(it, dict))
            lv.index = first
            self.show_week_row(first)

    @on(ListView.Highlighted, "#list-week")
    def week_highlight(self, event):
        if event.list_view.index is not None:
            self.show_week_row(event.list_view.index)

    def show_week_row(self, i):
        if i >= len(self.week_items) or not isinstance(self.week_items[i], dict):
            return
        r = self.week_items[i]
        d = self.query_one("#detail-week", Static)
        if "error" in r:
            d.update(Text(f"{r['away']} at {r['home']}\n\nNo prediction: {r['error']}", style=RED))
            return
        res, score = weekmod.result_of(r)
        t = weekmod.local_time(r["date"])
        when = f"{weekmod.day_label(r['date'])}, {t.strftime('%I:%M %p').lstrip('0')}" if t else "Time TBD"
        extra = Text(f"WEEK {self.week_label}  {when}" + ("   NEUTRAL SITE" if r["neutral"] else ""), style=DIM)
        if res:
            extra.append(f"   FINAL {score}  ", style=PHOSPHOR)
            extra.append("RIGHT" if res == "right" else "WRONG", style=f"bold {PHOSPHOR if res == 'right' else RED}")
        elif r.get("state") == "in":
            extra.append("   PLAYING NOW", style=AMBER)
        d.update(breakdown(r["a"], r["b"], r["bump"], r["away_pct"], [], r.get("notes", []), extra))

    # ----- GAME -----
    @on(Input.Submitted, "#in-away")
    def away_submitted(self, event):
        self.query_one("#in-home", Input).focus()

    @on(Input.Submitted, "#in-home")
    def home_submitted(self, event):
        away = self.query_one("#in-away", Input).value.strip()
        home = self.query_one("#in-home", Input).value.strip()
        if not away or not home:
            self.notify("Type both teams: away, then home.", severity="warning", timeout=4)
            return
        self.query_one("#list-game", ListView).focus()
        self.predict_one(away, home, self.neutral)

    @work(thread=True, exclusive=True, group="game")
    def predict_one(self, away, home, neutral):
        self.call_from_thread(self.start_work, f"{away} at {home}")
        try:
            res = predict.predict_game(away, home, neutral, model="all", ctx=self.ctx, progress=self.progress_cb())
        except SystemExit as e:
            self.call_from_thread(self.finish, f"CHECK: {e}", True)
            self.call_from_thread(self.notify, str(e), severity="error", timeout=8)
            return
        self.call_from_thread(self.game_done, res)

    def game_done(self, res):
        self.ctx = res["ctx"]
        self.games.insert(0, res)
        self.finish(f"{short(res['a'])} at {short(res['b'])}")
        lv = self.query_one("#list-game", ListView)
        lv.clear()
        for g in self.games:
            pa = g["results"][self.version]
            pct = max(pa, 100 - pa)
            game = f"{short(g['a'])} at {short(g['b'])}"
            lv.append(ListItem(Label(f"{game[:22]:<22}{pct:3.0f}%"), classes=strength(pct)[0]))
        lv.index = 0
        self.render_game_detail()
        self.game_crumbs()
        self.update_count()

    @on(ListView.Highlighted, "#list-game")
    def game_highlight(self, event):
        self.render_game_detail()

    def game_crumbs(self):
        season = predict.season_year()
        self.set_mode("game", [f"{season} SEASON", "NEUTRAL SITE (N)" if self.neutral else "HOME FIELD ON (N)",
                               f"{len(self.games)} CHECKED"], "live")

    def render_game_detail(self):
        d = self.query_one("#detail-game", Static)
        if not self.games:
            self.game_crumbs()
            d.update(Text("Type the away team, ENTER, then the home team, ENTER.\n\n"
                          "Press / to jump to the boxes.\nPress N for a neutral-site game (London, Super Bowl).\n\n"
                          "Every game you check stays in the list on the left.", style=DIM))
            return
        i = self.query_one("#list-game", ListView).index or 0
        g = self.games[min(i, len(self.games) - 1)]
        lines = []
        if self.sub["game"] == "allv":
            for v in g["versions"]:
                pa = g["results"][v]
                fav, pct = (short(g["a"]), pa) if pa > 50 else (short(g["b"]), 100 - pa)
                cls, word = strength(pct)
                line = Text(f"{v} {predict.LABELS[v].strip():<9}", style=PHOSPHOR)
                line.append(f"{fav} {pct:.0f}%  {word}", style=f"bold {color_of(cls)}")
                lines.append(line)
            spread = max(g["results"].values()) - min(g["results"].values())
            agree = len({p > 50 for p in g["results"].values()}) == 1
            lines.append(Text("All versions agree." if agree and spread < 10 else
                              f"Same favorite, {spread:.0f} points apart." if agree else
                              "Versions pick different winners - treat as a toss-up.",
                              style=PHOSPHOR if agree and spread < 10 else AMBER if agree else RED))
        extra = Text("NEUTRAL SITE" if g["neutral"] else
                     f"Home stadium loudness {g['loud']}/100" if g["loud"] is not None else "", style=DIM)
        bump = g["bump"] * predict.HOME_SCALE.get(self.version, 1.0)
        d.update(breakdown(g["a"], g["b"], bump, g["results"][self.version], lines, [], extra))

    # ----- BACKTEST -----
    def fill_backtest_list(self):
        lv = self.query_one("#list-backtest", ListView)
        seasons = saved_seasons()
        this = str(predict.season_year())
        allseasons = sorted(set(seasons) | {this} | set(self.bt_out), reverse=True)
        lv.clear()
        for s in allseasons:
            tag = "SAVED" if s in seasons else "NOT YET"
            lv.append(ListItem(Label(f"{s} season   {tag}"), classes="" if s in seasons else "muted"))
        self.bt_seasons = allseasons
        self.set_mode("backtest", ["SAVED SEASONS: " + (", ".join(seasons) or "NONE")], "live" if seasons else "")
        if allseasons:
            lv.index = 0
        self.render_backtest_detail()

    @on(ListView.Highlighted, "#list-backtest")
    def bt_highlight(self, event):
        self.render_backtest_detail()

    @on(ListView.Selected, "#list-backtest")
    def bt_selected(self, event):
        self.run_selected_backtest()

    @on(Input.Submitted, "#in-season")
    def season_submitted(self, event):
        val = event.value.strip()
        if not (val.isdigit() and 2002 <= int(val) <= predict.season_year()):
            self.notify("Type a season year, like 2024.", severity="warning", timeout=4)
            return
        self.bt_out.setdefault(val, None)
        self.fill_backtest_list()
        lv = self.query_one("#list-backtest", ListView)
        lv.index = self.bt_seasons.index(val)
        lv.focus()
        self.run_backtest(val)

    def selected_season(self):
        i = self.query_one("#list-backtest", ListView).index
        return self.bt_seasons[i] if i is not None and i < len(self.bt_seasons) else None

    def run_selected_backtest(self):
        s = self.selected_season()
        if s:
            self.run_backtest(s)

    def render_backtest_detail(self):
        d = self.query_one("#detail-backtest", Static)
        if self.sub["backtest"] == "how":
            d.update(Text.from_markup(HOW_BACKTEST, style=PHOSPHOR))
            return
        s = self.selected_season()
        out = self.bt_out.get(s) if s else None
        if out:
            d.update(Text.from_ansi(out.strip("\n")))
        elif s:
            saved = s in saved_seasons()
            d.update(Text(f"{s} season\n\nPress ENTER to run the backtest.\n\n" +
                          ("Games are saved - this takes seconds." if saved else
                           "First run downloads every game - a few minutes.\nProgress shows in the bar below."),
                          style=DIM))

    @work(thread=True, exclusive=True, group="script")
    def run_backtest(self, season):
        self.call_from_thread(self.start_work, f"Backtest {season}")
        code, out, last = run_script(["backtest.py", "--season", season], self.progress_cb())
        self.call_from_thread(self.backtest_done, season, code, out, last)

    def backtest_done(self, season, code, out, last):
        if code != 0:
            self.finish(f"CHECK: {last}", bad=True)
            self.bt_out[season] = f"\x1b[91m{last}\x1b[0m"
        else:
            self.finish(f"Backtest {season} done")
            self.bt_out[season] = out
        keep = self.selected_season()
        self.fill_backtest_list()
        if keep in self.bt_seasons:
            self.query_one("#list-backtest", ListView).index = self.bt_seasons.index(keep)
        self.render_backtest_detail()
        self.update_count()

    # ----- TUNE -----
    def fill_tune_list(self):
        lv = self.query_one("#list-tune", ListView)
        lv.clear()
        lv.append(ListItem(Label("RUN THE TUNER")))
        tuned = "v3" in predict.WEIGHTS
        self.set_mode("tune", ["TUNED MIX SAVED (v3) - PICKS USE v4" if tuned else "NOT TUNED - PICKS USE v4"],
                      "live" if tuned else "watch")
        lv.index = 0
        self.render_tune_detail()

    @on(ListView.Selected, "#list-tune")
    def tune_selected(self, event):
        self.run_tuner()

    def render_tune_detail(self):
        d = self.query_one("#detail-tune", Static)
        mode = self.sub["tune"]
        if mode == "how":
            d.update(Text.from_markup(HOW_TUNE, style=PHOSPHOR))
        elif mode == "saved":
            try:
                with open(predict.TUNED_FILE) as f:
                    t = json.load(f)
            except (OSError, ValueError):
                d.update(Text("No tuned mix saved yet.\n\nRun the tuner from the RESULTS sub-tab.", style=DIM))
                return
            tb = Table(box=None, show_header=False, padding=(0, 2))
            tb.add_column(style=f"bold {PHOSPHOR}")
            tb.add_column(style=PHOSPHOR, justify="right")
            names = {"qb": "QB", "d": "DEFENSE", "h": "HEALTH", "k": "SPECIAL TEAMS", "run": "RUN MATCHUP",
                     "pass": "PASS MATCHUP"}
            for k, v in t["weights"].items():
                tb.add_row(names.get(k, k.upper()), f"{v:.0%}")
            tb.add_row("CURVE", str(t["curve"]))
            tb.add_row("HOME BUMP", f"x{t['home_scale']}")
            d.update(Group(Text("SAVED MIX (v3 tuned)", style=f"bold {PHOSPHOR}"), Text(""), tb, Text(""),
                           Text(f"Tuned on {t['games']} games ({', '.join(t['seasons'])})\n"
                                f"Correct {t['accuracy']:.1%}   confidence {t['confidence']:.3f}", style=DIM)))
        elif self.tune_out:
            d.update(Text.from_ansi(self.tune_out.strip("\n")))
        else:
            d.update(Text("Press ENTER on RUN THE TUNER.\n\nIt takes about 10 seconds and uses every season\n"
                          "saved in the BACKTEST tab.", style=DIM))

    @work(thread=True, exclusive=True, group="script")
    def run_tuner(self):
        self.call_from_thread(self.start_work, "Tuning weights")
        code, out, last = run_script(["tune.py"], self.progress_cb())
        self.call_from_thread(self.tune_done, code, out, last)

    def tune_done(self, code, out, last):
        if code != 0:
            self.finish(f"CHECK: {last}", bad=True)
            self.tune_out = f"\x1b[91m{last}\x1b[0m"
        else:
            self.finish("Tuner done")
            self.tune_out = out
            # reload the saved mix so predictions use it right away
            try:
                with open(predict.TUNED_FILE) as f:
                    t = json.load(f)
                predict.WEIGHTS["v3"] = {k: float(v) for k, v in t["weights"].items()}
                predict.CURVES["v3"] = float(t["curve"])
                predict.HOME_SCALE["v3"] = float(t["home_scale"])
                # v4 power stays the default: it beat the tuned mixes on past seasons.
            except (OSError, ValueError, KeyError):
                pass
        self.fill_tune_list()
        self.update_count()


def main():
    if os.name == "nt":
        os.system("")
    NFLApp().run()


if __name__ == "__main__":
    main()
