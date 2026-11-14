"""
Quick end-to-end check: nba_api connectivity, feature building, model training.
Run:  .venv/bin/python test_pipeline.py
"""
import time
import warnings

warnings.filterwarnings("ignore")

import data_loader as dl
import models as md


def step(msg):
    print(f"\n▶ {msg}", flush=True)
    return time.time()


t = step("Seasons")
seasons = tuple(dl.get_seasons(3))
print("  ", seasons)

t = step("Today's schedule (nba_api)")
today = dl._nba_today()
sched = dl.load_schedule(today)
print(f"   {len(sched)} games on {today}")
print(sched[["AWAY_ABBR", "HOME_ABBR", "STATUS"]].to_string(index=False) if len(sched) else "   (none)")

t = step("Team game logs + game features")
tf, gm = dl.build_game_dataset(seasons, sched)
print(f"   team-games: {len(tf):,} · games: {len(gm):,} · future: {int(gm['IS_FUTURE'].sum())}  ({time.time()-t:.1f}s)")

t = step("Train game models")
gmods = md.train_game_models(dl.build_game_dataset(seasons, None)[1])
m = gmods.metrics
print(f"   acc {m['accuracy']:.3f} (Elo {m['elo_accuracy']:.3f}) · Brier {m['brier']:.4f} (Elo {m['elo_brier']:.4f})"
      f" · AUC {m['auc']:.3f} · margin MAE {m['margin_mae']:.2f} · total MAE {m['total_mae']:.2f}  ({time.time()-t:.1f}s)")
print("   top features:", ", ".join(gmods.importance.head(5)["feature"]))
hist, s = md.simulate_bankroll(gmods.backtest)
print(f"   bankroll sim: {s['n_bets']} bets, hit {s['hit_rate']:.1%}, ROI {s['kelly_roi']:+.1%}")

if len(sched):
    preds = md.predict_games(gmods, gm[gm["GAME_ID"].isin(sched["GAME_ID"])])
    for r in preds.itertuples():
        print(f"   {r.A_TEAM_ABBREVIATION} {r.PRED_AWAY_PTS:5.1f} @ {r.H_TEAM_ABBREVIATION} {r.PRED_HOME_PTS:5.1f}"
              f"   P(home)={r.P_HOME:.2f}")

t = step("Player logs + prop features")
pdata = dl.build_player_dataset(seasons, sched)
print(f"   player-games: {len(pdata):,} · future rows: {int(pdata['IS_FUTURE'].sum())}  ({time.time()-t:.1f}s)")
print("   position groups:", pdata["POS_GROUP"].value_counts().to_dict())

t = step("Train prop models")
pm = md.train_prop_models(dl.build_player_dataset(seasons, None))
for k, v in pm.items():
    mm = v.metrics
    print(f"   {k:5s} MAE {mm['mae']:.2f} (L10 baseline {mm['baseline_mae_r10']:.2f}) · O/U acc {mm['dir_acc_vs_r10_line']:.1%}")
print(f"   ({time.time()-t:.1f}s)")

fut = pdata[pdata["IS_FUTURE"] == 1]
if len(fut):
    row = fut.sort_values("PTS_R10", ascending=False).head(1)
    p = md.predict_player(pm, row)
    line = round(p["PTS"]["proj"]) + 0.5
    ou = md.over_under_probs(p["PTS"]["proj"], p["PTS"]["sigma"], line)
    print(f"\n   Sample prop: {row['PLAYER_NAME'].iloc[0]} PTS proj {p['PTS']['proj']:.1f} "
          f"(σ {p['PTS']['sigma']:.1f}) → P(o{line}) {ou['over']:.1%}")

step("Value math")
print(f"   -110 implied {md.implied_prob(-110):.4f} · EV(p=.55,-110) {md.expected_value(.55,-110):+.4f}"
      f" · Kelly {md.kelly_fraction(.55,-110):.4f}")
print("\n✅ All checks passed")
