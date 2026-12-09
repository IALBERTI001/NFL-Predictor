"""Step 3: test every formula version on 2013-2026 games and print the results.
Needs numpy (pip install numpy). Usage: python history.py

How it stays honest:
    - Every number for a game uses only games played BEFORE it (build.py).
    - Each season is predicted by a model fitted only on EARLIER seasons
      ("rolling" test). Inputs were picked on 2017-2022; 2023-2026 was kept
      aside as the final check.

Parts are rebuilt the way predict.py builds them: starting QB's own passer rating
(75 under 30 passes, new-starter penalty, 10% backup), defense rank, health
(starters / backups listed out or doubtful), kicker from 40+, run/pass matchups
with the mobile QB bonus, and the stadium-loudness home bump.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import predict  # noqa: E402  (same scoring code as the app)

ROWS_FILE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "rows.json")
VAL = list(range(2017, 2023))
TEST = [2023, 2024, 2025, 2026]
LOUD_MIN, LOUD_MAX = predict.LOUD_MIN, predict.LOUD_MAX


# ---------- parts, the same way predict.py scores them ----------
def qb_rating(s, with_last_season=False):
    now = s["qb_rating"] if s["qb_rating"] is not None and s["qb_att"] >= predict.MIN_ATTEMPTS else None
    r = now if now is not None else predict.REPLACEMENT_RATING
    if with_last_season:
        last = s.get("qb_prev_rating")
        blended = predict.qb_with_last_season(s["qb_rating"], s["qb_att"], tuple(last) if last else None)
        if blended is not None:
            r = blended
    r -= predict.new_starter_penalty(s["qb_starts"])
    return predict.expected_qb(r, predict.REPLACEMENT_RATING, "healthy")


def power(s):
    cur = (s["g"], s.get("ppg_for", 0) * s["g"], s.get("ppg_against", 0) * s["g"]) if s["g"] else None
    prev = (1, s["prev_pd"], 0.0) if s.get("prev_pd") is not None else None
    return predict.power_score(predict.blended_pd(cur, prev)[0])


def parts(r):
    out = {}
    for me, them, side in ((r["h"], r["a"], "h"), (r["a"], r["h"], "a")):
        p = {"qb": predict.qb_score(qb_rating(me)), "qb4": predict.qb_score(qb_rating(me, True)),
             "h": predict.health_score(me["inj_starters"], me["inj_backups"]),
             "k": predict.kicker_score(*me["fg40"]), "pow": power(me)}
        if "ranks" in me and "ranks" in them:
            p["d"] = predict.rank_score(me["ranks"]["def"])
            p["run"] = min(100.0, predict.matchup(me["ranks"]["rushoff"], them["ranks"]["rushdef"])
                           + predict.mobile_qb_bonus(me["qb_rush_pg"], them["ranks"]["rushdef"]))
            p["pass"] = predict.matchup(me["ranks"]["passoff"], them["ranks"]["passdef"])
        out[side] = p
    return out


def bump(r):
    return 0.0 if r["neutral"] else 1 + 2 * (r["home_loud"] - LOUD_MIN) / (LOUD_MAX - LOUD_MIN)


def extra_inputs(r):
    """Inputs that were tested but are not in the app (home minus away)."""
    H, A = r["h"], r["a"]
    x = {"elo": (r["elo2_h"] - r["elo2_a"]) / 25,
         "rest": max(-7, min(7, min(r["rest_h"], 14) - min(r["rest_a"], 14))),
         "bye": (r["rest_h"] >= 10) - (r["rest_a"] >= 10),
         "qb_changed": int(H["qb_changed"]) - int(A["qb_changed"])}
    if H["g"] and A["g"]:
        x["form3"] = H["form3"] - A["form3"]
        x["turnovers"] = H["to_margin"] - A["to_margin"]
        if H.get("ypp") and A.get("ypp"):
            x["yards_per_play"] = (H["ypp"] - H["ypp_al"]) - (A["ypp"] - A["ypp_al"])
    return x


# ---------- scoring ----------
def metrics(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return {"acc": float(np.mean((p > .5) == (y == 1))), "brier": float(np.mean((p - y) ** 2)),
            "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), "n": len(y)}


def fmt(m):
    return f"{m['acc'] * 100:5.1f}% right   confidence {m['brier']:.3f}   ({m['n']} games)"


def formula(rows, weights, curve, home_scale):
    out = []
    for row in rows:
        a = sum(w * row["P"]["h"][k] for k, w in weights.items()) + home_scale * row["bump"]
        b = sum(w * row["P"]["a"][k] for k, w in weights.items())
        out.append(1 / (1 + math.exp(-(a - b) / curve)))
    return np.array(out)


def fit(X, y, l2=1.0, iters=60):
    """Logistic regression without intercept (the home bump is an input). Newton's method."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return w


def x_of(row, names):
    return [row["bump"] if n == "home" else row["d"][n] for n in names]


def rolling(names, seasons, min_week=4):
    P, Y = [], []
    for s in seasons:
        ok = lambda r: r["week"] >= min_week and all(n == "home" or n in r["d"] for n in names)
        tr = [r for r in ROWS if r["season"] < s and ok(r)]
        te = [r for r in ROWS if r["season"] == s and ok(r)]
        w = fit(np.array([x_of(r, names) for r in tr]), np.array([r["y"] for r in tr]))
        P += list(1 / (1 + np.exp(-np.array([x_of(r, names) for r in te]) @ w)))
        Y += [r["y"] for r in te]
    return np.array(P), np.array(Y)


ROWS = []
for r in json.load(open(ROWS_FILE)):
    if r["home_won"] == 0.5:
        continue
    P = parts(r)
    d = {k: P["h"][k] - P["a"][k] for k in P["h"] if k in P["a"]}
    d.update(extra_inputs(r))
    d.setdefault("run", 0.0)  # no ranks yet (week 1): the app sets both run matchups to 50
    ROWS.append({"r": r, "P": P, "d": d, "bump": bump(r), "y": r["home_won"], "season": r["season"], "week": r["week"]})


def old(version):
    return predict.WEIGHTS[version], predict.CURVES[version], predict.HOME_SCALE[version]


if __name__ == "__main__":
    V4 = ["home", "qb4", "pow", "h", "run"]
    seasons = VAL + TEST
    base = [r for r in ROWS if r["season"] in seasons and r["week"] >= 4 and "d" in r["d"]]
    y = np.array([r["y"] for r in base])
    print("ALL SEASONS 2017-2026, WEEKS 4+ (each season predicted only from earlier ones)")
    print(f"  home team always     {fmt(metrics([.56 if not r['r']['neutral'] else .5 for r in base], y))}")
    print(f"  v1 simple            {fmt(metrics(formula(base, *old('v1')), y))}")
    print(f"  v2 matchups          {fmt(metrics(formula(base, *old('v2')), y))}")
    p, yy = rolling(V4, seasons)
    print(f"  v4 power             {fmt(metrics(p, yy))}")
    sp = [r for r in base if r["r"]["spread"] is not None]
    print(f"  betting line         {fmt(metrics([1 / (1 + math.exp(-r['r']['spread'] / 6.8)) for r in sp], [r['y'] for r in sp]))}")
    print("  confidence: lower is better, a coin flip scores 0.250")

    print("\nSEASON BY SEASON          v2 matchups          v4 power")
    for s in seasons:
        rows = [r for r in base if r["season"] == s]
        m2 = metrics(formula(rows, *old("v2")), [r["y"] for r in rows])
        m4 = metrics(*rolling(V4, [s]))
        print(f"  {s}{'*' if s in TEST else ' '}   {m2['acc'] * 100:5.1f}%  {m2['brier']:.3f}      "
              f"{m4['acc'] * 100:5.1f}%  {m4['brier']:.3f}")
    print("  * = final check seasons, not used to pick the inputs")

    p, yy = rolling(V4, seasons, min_week=1)
    weeks = np.array([r["week"] for s in seasons for r in ROWS if r["season"] == s])
    print(f"\nWEEKS 1-3 (v1/v2 can't run yet): v4 {fmt(metrics(p[weeks <= 3], yy[weeks <= 3]))}")

    print("\nHONEST PERCENTAGES (v4 vs v2, 2017-2026): when it says X%, the favorite won...")
    p4, y4 = rolling(V4, seasons)
    p2 = formula(base, *old("v2"))
    for name, p_, y_ in (("v4", p4, y4), ("v2", p2, y)):
        fav, won = np.maximum(p_, 1 - p_), np.where(p_ > .5, y_, 1 - y_)
        cells = []
        for lo, hi in ((.5, .6), (.6, .7), (.7, .8), (.8, 1.01)):
            m = (fav >= lo) & (fav < hi)
            cells.append(f"says {fav[m].mean():.0%} won {won[m].mean():.0%}")
        print(f"  {name}: " + " | ".join(cells))

    print("\nEACH INPUT ALONE (+ home bump), 2017-2022, weeks 4+")
    for n in ("qb", "qb4", "pow", "d", "h", "k", "run", "pass", "elo", "form3", "yards_per_play", "turnovers",
              "rest", "bye", "qb_changed"):
        print(f"  {n:15s} {fmt(metrics(*rolling(['home', n], VAL)))}")

    print("\nADDING ONE MORE INPUT TO v4, 2017-2026, weeks 4+")
    print(f"  {'v4 as is':15s} {fmt(metrics(*rolling(V4, seasons)))}")
    for n in ("d", "pass", "k", "elo", "form3", "rest", "qb_changed", "turnovers"):
        print(f"  {'+ ' + n:15s} {fmt(metrics(*rolling(V4 + [n], seasons)))}")

    tr = [r for r in ROWS if r["week"] >= 4 and "run" in r["d"]]
    w = fit(np.array([x_of(r, V4) for r in tr]), np.array([r["y"] for r in tr]))
    core = dict(zip(V4[1:], w[1:]))
    total = sum(core.values())
    print(f"\nBEST FIT ON ALL {len(tr)} GAMES: " + ", ".join(f"{k} {v / total:.0%}" for k, v in core.items())
          + f", curve {1 / total:.1f}, home bump x{w[0] / total:.2f}")
    print(f"In the app (rounded): {predict.WEIGHTS['v4']}, curve {predict.CURVES['v4']}, "
          f"home bump x{predict.HOME_SCALE['v4']}")
