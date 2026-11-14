"""
Pre-trained model bundle, so a cold start on a small cloud server loads models
in a second instead of training them.

The bundle is built by refresh_data.py (or `python model_store.py`) and
committed under model_cache/. It is used only when it matches the requested
seasons and was trained no later than the slate date being predicted, so
looking at past slates never uses a model that has seen those games.
"""
from __future__ import annotations

import os
import warnings
from datetime import date

import joblib
import pandas as pd
import sklearn

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache")


def _path(kind: str) -> str:
    return os.path.join(MODEL_DIR, f"{kind}_models.joblib")


def load(kind: str, seasons: tuple[str, ...], cutoff: date):
    """Return the saved models for `kind` ("game" or "prop"), or None if unusable."""
    path = _path(kind)
    if not os.path.exists(path):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bundle = joblib.load(path)
    except Exception:
        return None
    meta = bundle.get("meta", {})
    if (
        tuple(meta.get("seasons", ())) != tuple(seasons)
        or meta.get("sklearn") != sklearn.__version__
        or pd.Timestamp(meta.get("cutoff")) > pd.Timestamp(cutoff)
    ):
        return None
    return bundle["models"]


def save(kind: str, models, seasons: tuple[str, ...], cutoff: date) -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    meta = {"seasons": list(seasons), "cutoff": str(pd.Timestamp(cutoff).date()),
            "sklearn": sklearn.__version__}
    joblib.dump({"meta": meta, "models": models}, _path(kind), compress=3)
    return _path(kind)


def build_bundle() -> None:
    """Train game + prop models on all data up to today and save them."""
    import data_loader as dl
    import models as md

    seasons = tuple(dl.get_seasons(3))
    cutoff = dl._nba_today()
    _, gm = dl.build_game_dataset(seasons, None)
    gmods = md.train_game_models(gm, cutoff=pd.Timestamp(cutoff))
    print("saved", save("game", gmods, seasons, cutoff))
    pm = md.train_prop_models(dl.build_player_dataset(seasons, None), cutoff=pd.Timestamp(cutoff))
    print("saved", save("prop", pm, seasons, cutoff))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    build_bundle()
