"""
Refresh the bundled data snapshot from stats.nba.com (run on your own machine,
since stats.nba.com usually blocks cloud servers), then retrain the bundled models and commit data_cache/ + model_cache/.

    .venv/bin/python refresh_data.py
    git add data_cache model_cache && git commit -m "Refresh data snapshot" && git push
"""
import warnings

warnings.filterwarnings("ignore")

import data_loader as dl
import model_store

seasons = tuple(dl.get_seasons(3))
dl.clear_disk_cache(current_only=True)   # mark current season expired
for s in seasons:
    for kind in ("T", "P"):
        df = dl._fetch_league_game_log(s, kind)
        print(f"{s} {kind}: {len(df):,} rows · status {dl.DATA_STATUS.get(f'gamelog_{kind}_{s}')}")
    dl._fetch_player_positions(s)
if not dl.stats_api_available():
    raise SystemExit("stats.nba.com was unreachable — snapshot NOT refreshed.")
model_store.build_bundle()
print("Snapshot and models refreshed. Commit data_cache/ and model_cache/, then push to redeploy.")
