# NBA Edge Lab

Streamlit dashboard for NBA game predictions (win probability, projected score,
spread, total) and player props (PTS/REB/AST/3PM/PRA), plus a value finder
(implied probability, EV, Kelly) and a backtesting page.

## Run locally

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

## Data and cloud hosting

stats.nba.com usually blocks cloud servers, so the repo ships a data snapshot in
`data_cache/` (about 1.5 MB). On the server, games played after the snapshot are
rebuilt from NBA CDN box scores, which cloud servers can reach. Schedules come
from the CDN too.

Refresh the snapshot from your own machine now and then (it keeps cold starts
fast):

```bash
.venv/bin/python refresh_data.py
git add data_cache model_cache && git commit -m "Refresh data and models" && git push
```

## Files

- `app.py`: Streamlit UI
- `data_loader.py`: fetching, caching, CDN backfill, feature engineering
- `models.py`: game and prop models, backtest, bankroll simulation, betting math
- `test_pipeline.py`: end-to-end check
- `refresh_data.py`: refreshes the bundled data snapshot and retrains the pre-trained models in `model_cache/` (commit both folders)
- `model_store.py`: loads the pre-trained models so cloud cold starts skip training
- `injuries.py`: missing players. History is derived from box scores; upcoming games use the ESPN injury feed plus sidebar overrides.
