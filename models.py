"""
models.py
---------
Game outcome / spread / total models, player prop models, backtesting,
bankroll simulation and betting value math (implied prob, EV, Kelly).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)

from data_loader import GAME_FEATURES, player_features_for

RANDOM_STATE = 42
TEST_FRACTION = 0.25
# Final win probability = (1-w) * gradient boosting + w * Elo. A light Elo
# prior measurably improves calibration (Brier) on the out-of-sample window.
ELO_BLEND_WEIGHT = 0.4
# Missing players, used when the game matrix carries H_/A_ OUT_* columns.
# Elo points per point of missing Game Score: the backtest margin slope is
# ~0.15 pts per Game Score point, x ~28 Elo per point of margin, shrunk a bit.
ELO_PER_OUT_GMSC = 3.5
OUT_GAME_FEATURES = ["H_OUT_GMSC", "A_OUT_GMSC", "D_OUT_GMSC", "H_OUT_MIN", "A_OUT_MIN"]


# =========================================================================== #
# Betting math
# =========================================================================== #
def american_to_decimal(odds: float) -> float:
    odds = float(odds)
    if odds == 0:
        raise ValueError("American odds cannot be 0")
    return 1 + (odds / 100 if odds > 0 else 100 / abs(odds))


def decimal_to_american(dec: float) -> float:
    if dec <= 1:
        return float("nan")
    return (dec - 1) * 100 if dec >= 2 else -100 / (dec - 1)


def implied_prob(american: float) -> float:
    return 1 / american_to_decimal(american)


def no_vig_probs(odds_a: float, odds_b: float) -> tuple[float, float, float]:
    """Remove the bookmaker margin from a two-way market. Returns (pA, pB, vig)."""
    ia, ib = implied_prob(odds_a), implied_prob(odds_b)
    total = ia + ib
    return ia / total, ib / total, total - 1


def expected_value(p_win: float, american: float, p_push: float = 0.0) -> float:
    """EV per 1 unit staked (0.05 = +5%)."""
    dec = american_to_decimal(american)
    p_lose = max(0.0, 1 - p_win - p_push)
    return p_win * (dec - 1) - p_lose


def kelly_fraction(p_win: float, american: float, p_push: float = 0.0) -> float:
    """Full-Kelly stake as fraction of bankroll (0 if no edge). Push-adjusted."""
    b = american_to_decimal(american) - 1
    p_lose = max(0.0, 1 - p_win - p_push)
    if b <= 0:
        return 0.0
    f = (b * p_win - p_lose) / b
    return max(0.0, f)


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def over_under_probs(mu: float, sigma: float, line: float, discrete: bool = True) -> dict:
    """
    P(over / under / push) for a stat ~ Normal(mu, sigma), with a continuity
    correction because box-score stats are integers.
    """
    sigma = max(sigma, 0.5)
    if not discrete:
        p_over = 1 - norm_cdf((line - mu) / sigma)
        return {"over": p_over, "under": 1 - p_over, "push": 0.0}
    if float(line).is_integer():
        p_le_minus = norm_cdf((line - 0.5 - mu) / sigma)
        p_le = norm_cdf((line + 0.5 - mu) / sigma)
        return {"over": 1 - p_le, "under": p_le_minus, "push": p_le - p_le_minus}
    k = math.ceil(line)
    p_over = 1 - norm_cdf((k - 0.5 - mu) / sigma)
    return {"over": p_over, "under": 1 - p_over, "push": 0.0}


def spread_cover_prob(pred_margin: float, sigma: float, home_line: float) -> dict:
    """
    home_line is the sportsbook spread for the HOME team (e.g. -5.5).
    Home covers when margin + home_line > 0.
    """
    need = -home_line
    if float(need).is_integer():
        p_lo = norm_cdf((need - 0.5 - pred_margin) / sigma)
        p_hi = norm_cdf((need + 0.5 - pred_margin) / sigma)
        return {"home": 1 - p_hi, "away": p_lo, "push": p_hi - p_lo}
    p_home = 1 - norm_cdf((need - pred_margin) / sigma)
    return {"home": p_home, "away": 1 - p_home, "push": 0.0}


# =========================================================================== #
# Game models
# =========================================================================== #
@dataclass
class GameModels:
    win_clf: HistGradientBoostingClassifier
    margin_reg: HistGradientBoostingRegressor
    total_reg: HistGradientBoostingRegressor
    features: list[str]
    margin_sigma: float
    total_sigma: float
    metrics: dict = field(default_factory=dict)
    backtest: pd.DataFrame | None = None
    importance: pd.DataFrame | None = None
    trained_through: pd.Timestamp | None = None


# Game-level data is small (~1 200 games/season), so trees are kept shallow and
# heavily regularised; deeper trees overfit and lose to plain Elo.
def _clf():
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=200, max_depth=2, min_samples_leaf=80,
        l2_regularization=5.0, random_state=RANDOM_STATE,
    )


def _reg(loss: str = "squared_error"):
    return HistGradientBoostingRegressor(
        loss=loss, learning_rate=0.03, max_iter=250, max_depth=2, min_samples_leaf=80,
        l2_regularization=5.0, random_state=RANDOM_STATE,
    )


def _prop_reg():
    # Player data is ~50x larger, so allow more capacity.
    return HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=24, min_samples_leaf=60,
        l2_regularization=1.0, random_state=RANDOM_STATE,
    )


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


def blend_with_elo(p_model, p_elo, w: float = ELO_BLEND_WEIGHT):
    return (1 - w) * np.asarray(p_model) + w * np.asarray(p_elo)


def with_out_features(gm: pd.DataFrame) -> pd.DataFrame:
    """Add D_OUT_GMSC when OUT_* columns are present."""
    if "H_OUT_GMSC" in gm.columns:
        gm = gm.assign(D_OUT_GMSC=gm["H_OUT_GMSC"] - gm["A_OUT_GMSC"])
    return gm


def elo_prob_adjusted(gm: pd.DataFrame) -> np.ndarray:
    """Elo home win probability, shifted for missing players when known."""
    p = np.clip(gm["ELO_PROB"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    if "D_OUT_GMSC" not in gm.columns:
        return p
    diff = -400 * np.log10(1 / p - 1) - ELO_PER_OUT_GMSC * gm["D_OUT_GMSC"].to_numpy(dtype=float)
    return 1 / (1 + 10 ** (-diff / 400))


def _chrono_split(df: pd.DataFrame, frac: float = TEST_FRACTION):
    df = df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    cut = int(len(df) * (1 - frac))
    return df.iloc[:cut], df.iloc[cut:]


def train_game_models(
    game_matrix: pd.DataFrame, compute_importance: bool = True, cutoff: pd.Timestamp | None = None
) -> GameModels:
    """
    1) Fit on the chronologically-earlier 75% and evaluate on the latest 25%
       (no look-ahead: every feature is built from games strictly before tip-off).
    2) Refit on all completed games before `cutoff` for live predictions, so a
       past slate is never predicted by a model that saw its results.
    """
    game_matrix = with_out_features(game_matrix)
    done = game_matrix[game_matrix["HOME_WIN"].notna()].copy()
    if cutoff is not None:
        done = done[done["GAME_DATE"] < pd.Timestamp(cutoff)]
    # Skip each team's first couple of games of a season: features are too thin
    done = done[(done["H_GAMES_PLAYED"] >= 2) & (done["A_GAMES_PLAYED"] >= 2)]
    feats = list(GAME_FEATURES) + (OUT_GAME_FEATURES if "D_OUT_GMSC" in done.columns else [])
    train, test = _chrono_split(done)

    clf, mreg, treg = _clf(), _reg(), _reg()
    clf.fit(train[feats], train["HOME_WIN"].astype(int))
    mreg.fit(train[feats], train["MARGIN"])
    treg.fit(train[feats], train["TOTAL"])

    p_gb = clf.predict_proba(test[feats])[:, 1]
    p = blend_with_elo(p_gb, elo_prob_adjusted(test))

    # "Market" proxy for the ROI simulation: Elo re-calibrated (Platt scaling)
    # on the training window so it carries no systematic home/away bias.
    # When missing-player data is available the market knows it too (books move
    # on injury news), so the proxy gets the same information.
    def mkt_X(d):
        X = _logit(d["ELO_PROB"])
        return np.hstack([X, d[["D_OUT_GMSC"]].to_numpy()]) if "D_OUT_GMSC" in d.columns else X
    mkt = LogisticRegression().fit(mkt_X(train), train["HOME_WIN"].astype(int))
    p_mkt = mkt.predict_proba(mkt_X(test))[:, 1]
    m_pred = mreg.predict(test[feats])
    t_pred = treg.predict(test[feats])
    y = test["HOME_WIN"].astype(int).values
    elo_p = test["ELO_PROB"].values

    margin_sigma = float(np.std(test["MARGIN"] - m_pred))
    total_sigma = float(np.std(test["TOTAL"] - t_pred))

    metrics = {
        "n_train": len(train),
        "n_test": len(test),
        "test_start": test["GAME_DATE"].min(),
        "test_end": test["GAME_DATE"].max(),
        "accuracy": accuracy_score(y, p > 0.5),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "auc": roc_auc_score(y, p),
        "gb_accuracy": accuracy_score(y, p_gb > 0.5),
        "gb_brier": brier_score_loss(y, p_gb),
        "elo_accuracy": accuracy_score(y, elo_p > 0.5),
        "elo_brier": brier_score_loss(y, elo_p),
        "home_baseline_acc": y.mean(),
        "margin_mae": mean_absolute_error(test["MARGIN"], m_pred),
        "total_mae": mean_absolute_error(test["TOTAL"], t_pred),
        "margin_sigma": margin_sigma,
        "total_sigma": total_sigma,
        "spread_winner_acc": float(np.mean(np.sign(m_pred) == np.sign(test["MARGIN"]))),
    }

    bt = test[["GAME_ID", "GAME_DATE", "H_TEAM_ABBREVIATION", "A_TEAM_ABBREVIATION",
               "H_PTS", "A_PTS", "HOME_WIN", "MARGIN", "TOTAL", "ELO_PROB"]].copy()
    bt["P_HOME"] = p
    bt["P_HOME_GB"] = p_gb
    bt["MKT_PROB"] = p_mkt
    bt["PRED_MARGIN"] = m_pred
    bt["PRED_TOTAL"] = t_pred

    importance = None
    if compute_importance:
        pi = permutation_importance(
            clf, test[feats], y, scoring="neg_brier_score", n_repeats=5,
            random_state=RANDOM_STATE, n_jobs=1,
        )
        importance = (
            pd.DataFrame({"feature": feats, "importance": pi.importances_mean, "std": pi.importances_std})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # Refit on everything for production predictions
    clf_f, mreg_f, treg_f = _clf(), _reg(), _reg()
    clf_f.fit(done[feats], done["HOME_WIN"].astype(int))
    mreg_f.fit(done[feats], done["MARGIN"])
    treg_f.fit(done[feats], done["TOTAL"])

    return GameModels(clf_f, mreg_f, treg_f, feats, margin_sigma, total_sigma, metrics, bt, importance,
                      trained_through=done["GAME_DATE"].max())


def predict_games(models: GameModels, game_rows: pd.DataFrame) -> pd.DataFrame:
    if game_rows.empty:
        return game_rows.assign(P_HOME=[], PRED_MARGIN=[], PRED_TOTAL=[], PRED_HOME_PTS=[], PRED_AWAY_PTS=[])
    out = with_out_features(game_rows)
    for c in models.features:          # model trained with OUT_* but rows lack them
        if c not in out.columns:
            out[c] = 0.0
    X = out[models.features]
    out["P_HOME_GB"] = models.win_clf.predict_proba(X)[:, 1]
    out["P_HOME"] = blend_with_elo(out["P_HOME_GB"], elo_prob_adjusted(out))
    out["PRED_MARGIN"] = models.margin_reg.predict(X)
    out["PRED_TOTAL"] = models.total_reg.predict(X)
    out["PRED_HOME_PTS"] = (out["PRED_TOTAL"] + out["PRED_MARGIN"]) / 2
    out["PRED_AWAY_PTS"] = (out["PRED_TOTAL"] - out["PRED_MARGIN"]) / 2
    return out


def calibration_table(bt: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    b = bt.copy()
    b["bin"] = pd.cut(b["P_HOME"], np.linspace(0, 1, bins + 1), include_lowest=True)
    t = b.groupby("bin", observed=True).agg(pred=("P_HOME", "mean"), actual=("HOME_WIN", "mean"), n=("HOME_WIN", "size"))
    return t.reset_index()


def simulate_bankroll(
    bt: pd.DataFrame,
    min_edge: float = 0.03,
    kelly_mult: float = 0.25,
    start_bankroll: float = 1000.0,
    vig: float = 0.045,
    max_stake_frac: float = 0.05,
) -> tuple[pd.DataFrame, dict]:
    """
    Moneyline ROI simulation on the out-of-sample backtest window.

    nba_api has no sportsbook odds, so the "market" is a proxy: Elo win
    probability re-calibrated on the training window (MKT_PROB), priced as a
    two-way line carrying `vig` overround. This measures whether the ML model
    adds information beyond a well-calibrated Elo after paying juice. It is NOT
    a guarantee of performance against real (sharper) closing lines.
    """
    b = bt.sort_values("GAME_DATE").reset_index(drop=True)
    bank = start_bankroll
    flat_profit = 0.0
    rows = []
    for r in b.itertuples(index=False):
        p_mkt = min(max(r.MKT_PROB, 0.02), 0.98)
        dec_h = 1 / (p_mkt * (1 + vig))
        dec_a = 1 / ((1 - p_mkt) * (1 + vig))
        ev_h = r.P_HOME * dec_h - 1
        ev_a = (1 - r.P_HOME) * dec_a - 1
        side, ev, dec, p = (("HOME", ev_h, dec_h, r.P_HOME) if ev_h >= ev_a else ("AWAY", ev_a, dec_a, 1 - r.P_HOME))
        stake = 0.0
        pnl = 0.0
        if ev >= min_edge:
            k = max(0.0, ((dec - 1) * p - (1 - p)) / (dec - 1))
            stake = min(kelly_mult * k, max_stake_frac) * bank
            won = (r.HOME_WIN == 1) if side == "HOME" else (r.HOME_WIN == 0)
            pnl = stake * (dec - 1) if won else -stake
            flat_profit += (dec - 1) if won else -1
            bank += pnl
        rows.append({"GAME_DATE": r.GAME_DATE, "BET": side if stake > 0 else None, "EV": ev,
                     "STAKE": stake, "PNL": pnl, "BANKROLL": bank})
    hist = pd.DataFrame(rows)
    bets = hist[hist["STAKE"] > 0]
    summary = {
        "n_bets": len(bets),
        "hit_rate": float((bets["PNL"] > 0).mean()) if len(bets) else float("nan"),
        "final_bankroll": bank,
        "kelly_roi": (bank - start_bankroll) / start_bankroll,
        "turnover": float(bets["STAKE"].sum()),
        "yield": float(bets["PNL"].sum() / bets["STAKE"].sum()) if len(bets) else float("nan"),
        "flat_roi": flat_profit / len(bets) if len(bets) else float("nan"),
        "max_drawdown": float((hist["BANKROLL"] / hist["BANKROLL"].cummax() - 1).min()) if len(hist) else 0.0,
    }
    return hist, summary


# =========================================================================== #
# Player prop models
# =========================================================================== #
PROP_TARGETS = ["PTS", "REB", "AST", "FG3M", "PRA"]


@dataclass
class PropModel:
    stat: str
    model: HistGradientBoostingRegressor
    features: list[str]
    disp: float               # sigma ≈ disp * sqrt(projection)
    metrics: dict


def train_prop_models(
    player_data: pd.DataFrame, min_minutes_r10: float = 8.0, cutoff: pd.Timestamp | None = None
) -> dict[str, PropModel]:
    """
    One Poisson-loss gradient boosting regressor per stat. Evaluated on the
    latest 20% of player-games, then refit on everything before `cutoff`.
    """
    done = player_data[(player_data["IS_FUTURE"] == 0) & (player_data["GP_SZN"] >= 3)]
    if cutoff is not None:
        done = done[done["GAME_DATE"] < pd.Timestamp(cutoff)]
    done = done[done["MIN_R10"] >= min_minutes_r10]
    done = done.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    cut = int(len(done) * 0.8)
    train, test = done.iloc[:cut], done.iloc[cut:]

    out: dict[str, PropModel] = {}
    for stat in PROP_TARGETS:
        feats = player_features_for(stat)
        tr = train[train[stat].notna()]
        te = test[test[stat].notna()]

        m = _prop_reg()
        m.fit(tr[feats], tr[stat])
        pred = m.predict(te[feats])
        resid = te[stat].values - pred
        disp = float(np.sqrt(np.mean(resid ** 2 / np.maximum(pred, 0.5))))

        # Directional accuracy against a "line" proxy = player's last-10 average
        line = np.floor(te[f"{stat}_R10"].values) + 0.5
        valid = ~np.isnan(line)
        dir_acc = float(np.mean((pred[valid] > line[valid]) == (te[stat].values[valid] > line[valid])))

        metrics = {
            "n_train": len(tr), "n_test": len(te),
            "mae": mean_absolute_error(te[stat], pred),
            "baseline_mae_r10": mean_absolute_error(te[stat][valid], te[f"{stat}_R10"][valid]),
            "rmse": float(np.sqrt(np.mean(resid ** 2))),
            "dir_acc_vs_r10_line": dir_acc,
        }
        final = _prop_reg()
        final.fit(done[done[stat].notna()][feats], done[done[stat].notna()][stat])
        out[stat] = PropModel(stat, final, feats, disp, metrics)
    return out


def predict_player(prop_models: dict[str, PropModel], row: pd.DataFrame) -> dict:
    """row: single-row DataFrame from build_player_dataset (future game)."""
    res = {}
    for stat, pm in prop_models.items():
        mu = float(pm.model.predict(row[pm.features])[0])
        model_sigma = pm.disp * math.sqrt(max(mu, 0.5))
        own_std = row[f"{stat}_STD10"].iloc[0]
        if pd.notna(own_std) and own_std > 0:
            sigma = math.sqrt(0.5 * model_sigma ** 2 + 0.5 * own_std ** 2)
        else:
            sigma = model_sigma
        res[stat] = {"proj": mu, "sigma": sigma}
    return res
