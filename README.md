# NFL Predictor

**Start here:** `python tui.py` - full-screen app in a retro green terminal style.
Tabs: WEEK (every game, list + breakdown), GAME (any matchup), BACKTEST, TUNE.
Keys: 1-4 or arrows for tabs, Tab for sub-tabs, Enter to run, / to type, ? for help, Q to quit.
Needs Textual: `pip install -r requirements.txt`. The scripts below work without it.

For-fun NFL win-chance formula. Two versions, shown side by side.

- `predict.py` - predict one game. Away team first, home team second.
  Example: `python predict.py Texans Steelers`
- `week.py` - predicts every game of a week in one color-coded table, and marks
  games already played right or wrong. Example: `python week.py` or `python week.py --week 15`
- `backtest.py` - test both versions on a whole season, week by week.
  Example: `python backtest.py --season 2026`
- `tune.py` - tries thousands of weight mixes on every backtested season and saves
  the best as `tuned_weights.json`. `predict.py` then shows a third version, "v3 tuned".
  It also tunes on one season and tests on another it never saw, to check the gain is real.

What goes in: starting QB and backup (with a new-starter penalty), defense rank,
injuries, kicker from 40+ yards and punt return TDs, run and pass matchups
(with a mobile QB bonus), and a home bump scaled by stadium loudness.

Data comes from ESPN's free public feed. Only the Python standard library is used.
Run `python predict.py --help` for every option.
