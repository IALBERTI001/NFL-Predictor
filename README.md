# NFL Predictor

For-fun NFL win-chance formula. Two versions, shown side by side.

- `predict.py` - predict one game. Away team first, home team second.
  Example: `python predict.py Texans Steelers`
- `backtest.py` - test both versions on a whole season, week by week.
  Example: `python backtest.py --season 2026`

What goes in: starting QB and backup (with a new-starter penalty), defense rank,
injuries, kicker from 40+ yards and punt return TDs, run and pass matchups
(with a mobile QB bonus), and a home bump scaled by stadium loudness.

Data comes from ESPN's free public feed. Only the Python standard library is used.
Run `python predict.py --help` for every option.
