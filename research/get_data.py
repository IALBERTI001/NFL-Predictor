"""Step 1: download past NFL data (free, public nflverse files on GitHub) into research/data.
About 170 MB. Usage: python get_data.py
"""
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REL = "https://github.com/nflverse/nflverse-data/releases/download"
FILES = {"games.csv": f"{REL}/schedules/games.csv", "players.csv": f"{REL}/players/players.csv"}
for y in range(2012, 2027):
    FILES[f"st{y}.csv"] = f"{REL}/stats_team/stats_team_week_{y}.csv"
    FILES[f"ps{y}.csv"] = f"{REL}/stats_player/stats_player_week_{y}.csv"
    FILES[f"inj{y}.csv"] = f"{REL}/injuries/injuries_{y}.csv"
    FILES[f"snap{y}.csv"] = f"{REL}/snap_counts/snap_counts_{y}.csv"

os.makedirs(DATA, exist_ok=True)
for i, (name, url) in enumerate(FILES.items(), 1):
    path = os.path.join(DATA, name)
    print(f"[{i}/{len(FILES)}] {name}", flush=True)
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as e:
        print(f"   couldn't download {name} ({e})")
print("Done. Next: python build.py")
