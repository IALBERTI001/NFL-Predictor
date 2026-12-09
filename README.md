# NFL Predictor

**Start here:** `python tui.py` - full-screen app in a retro green terminal style.
Tabs: WEEK (every game, list + breakdown), GAME (any matchup), BACKTEST, TUNE.
Keys: 1-4 or arrows for tabs, Tab for sub-tabs, Enter to run, / to type, ? for help, Q to quit.
Needs Textual: `pip install -r requirements.txt`. The scripts below work without it.

For-fun NFL win-chance formula. The default is **v4 power**; the older versions
(v1 simple, v2 matchups, v3 tuned) are still there with `--model all`.

## Which version to trust (tested on 2,093 games, 2017-2026)

| version | picks right | confidence (lower = better) |
|---|---|---|
| home team always | 54.5% | 0.248 |
| v1 simple | 61.2% | 0.256 |
| v2 matchups | 63.1% | 0.239 |
| **v4 power** | **65.8%** | **0.215** |
| betting line (for scale) | 67.7% | 0.206 |

v4 = 45% QB (blended with last season), 40% power (point differential per game,
blended with last season), 10% health, 5% run matchup, plus the stadium home bump.
Its percentages are honest: when it says 75%, the favorite won 73%; v2 said 75%
and won 61%. It also works in weeks 1-3 (61.8% right) because it leans on last season.
v2 still picked more winners in 2025 and so far in 2026, so `--model all` is worth a look.
Each season was predicted only from earlier seasons. Details and the test scripts: `research/`.

- `predict.py` - predict one game. Away team first, home team second.
  Example: `python predict.py Texans Steelers`
- `week.py` - predicts every game of a week in one color-coded table, and marks
  games already played right or wrong. Example: `python week.py` or `python week.py --week 15`
- `backtest.py` - test both versions on a whole season, week by week.
  Example: `python backtest.py --season 2026`
- `tune.py` - tries thousands of weight mixes on every backtested season and saves
  the best as `tuned_weights.json`. `predict.py` then shows a third version, "v3 tuned".
  It also tunes on one season and tests on another it never saw, to check the gain is real.

What goes in (v1-v3): starting QB and backup (with a new-starter penalty), defense rank,
injuries, kicker from 40+ yards and punt return TDs, run and pass matchups
(with a mobile QB bonus), and a home bump scaled by stadium loudness.

Data comes from ESPN's free public feed. Only the Python standard library is used.
Run `python predict.py --help` for every option.

## research/ - the history test

Rebuilds every game from 2013 to 2026 from free public nflverse data and grades each
version, plus inputs that were tried and dropped (Elo, recent form, rest days, bye weeks,
turnovers, yards per play, kicker, pass matchup). Needs numpy.

    cd research
    python get_data.py   # ~170 MB download
    python build.py      # one row per game, pre-game numbers only
    python history.py    # prints the results
