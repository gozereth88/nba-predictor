"""
Injuries and missing players.

Two sources of "who is missing":
  * Historical games: derived from the box scores. A regular (>= MIN_REGULAR
    minutes per game over his last 10) who played for a team within its last
    ABSENCE_WINDOW games but does not appear in a game is counted as missing.
    After ABSENCE_WINDOW team games the absence is dropped, because by then the
    team's rolling ratings and Elo already reflect playing without him.
  * Upcoming games: ESPN's public injury feed (Out / Suspension), plus any
    manual overrides from the sidebar, filtered by the same rules.

Both produce the same per-team features (OUT_MIN, OUT_PTS, OUT_GMSC, OUT_USG,
N_OUT), so the models learn the effect of missing players from history and
apply it to tonight's injury report.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date

import numpy as np
import pandas as pd
import requests
import streamlit as st

ABSENCE_WINDOW = 10   # team games an absence keeps counting
MIN_REGULAR = 15.0    # minutes per game (last 10) to count as a regular

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
OUT_STATUSES = {"Out", "Suspension"}

OUT_COLS = ["OUT_MIN", "OUT_PTS", "OUT_GMSC", "OUT_USG", "N_OUT"]


# --------------------------------------------------------------------------- #
# Player value
# --------------------------------------------------------------------------- #
def game_score(df: pd.DataFrame) -> pd.Series:
    """Simplified Hollinger Game Score from the columns both data feeds share."""
    f = lambda c: pd.to_numeric(df.get(c, 0), errors="coerce").fillna(0)
    return (f("PTS") + 0.4 * f("FGM") - 0.7 * f("FGA") - 0.2 * f("FTA") + 0.4 * f("REB")
            + 0.7 * f("AST") + f("STL") + 0.7 * f("BLK") - f("TOV"))


def _post_game_form(pl: pd.DataFrame) -> pd.DataFrame:
    """Each player's last-10 averages INCLUDING the game on that row."""
    pl = pl.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).copy()
    pl["GMSC"] = game_score(pl)
    g = pl.groupby(["PLAYER_ID", "SEASON"])
    for c in ("MIN", "PTS", "GMSC", "USG"):
        pl[f"F_{c}"] = g[c].transform(lambda s: s.rolling(10, min_periods=1).mean())
    return pl


# --------------------------------------------------------------------------- #
# Historical absences
# --------------------------------------------------------------------------- #
def historical_absences(pl: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """
    pl: completed player-games (needs PLAYER_ID, PLAYER_NAME, TEAM_ID, SEASON,
        GAME_ID, GAME_DATE, MIN, PTS, USG, box-score columns).
    team_games: completed team-games (TEAM_ID, SEASON, GAME_ID, GAME_DATE).
    Returns one row per (GAME_ID, TEAM_ID, PLAYER_ID) absence with the player's
    form going into that game.
    """
    form = _post_game_form(pl)
    form = form[form["F_MIN"] >= MIN_REGULAR]

    tg = team_games[["TEAM_ID", "SEASON", "GAME_ID", "GAME_DATE"]].drop_duplicates(["TEAM_ID", "GAME_ID"])
    tg = tg.sort_values(["TEAM_ID", "SEASON", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    tg["TIDX"] = tg.groupby(["TEAM_ID", "SEASON"]).cumcount()

    # Every appearance, with the date of that player's next appearance (any team)
    allp = pl.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"])
    nxt = allp.groupby(["PLAYER_ID", "SEASON"])["GAME_DATE"].shift(-1)
    allp = allp.assign(NEXT_DATE=nxt)[["PLAYER_ID", "GAME_ID", "NEXT_DATE"]]
    app = form.merge(allp, on=["PLAYER_ID", "GAME_ID"], how="left")
    app = app.merge(tg[["TEAM_ID", "GAME_ID", "TIDX"]], on=["TEAM_ID", "GAME_ID"], how="inner")

    cols = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "SEASON", "TIDX", "NEXT_DATE",
            "F_MIN", "F_PTS", "F_GMSC", "F_USG"]
    app = app[cols]
    # Expand each appearance over the team's next ABSENCE_WINDOW games ...
    exp = app.loc[app.index.repeat(ABSENCE_WINDOW)].copy()
    exp["TIDX"] = exp["TIDX"] + np.tile(np.arange(1, ABSENCE_WINDOW + 1), len(app))
    exp = exp.merge(tg, on=["TEAM_ID", "SEASON", "TIDX"], how="inner")
    # ... keeping only games before he played again
    exp = exp[exp["NEXT_DATE"].isna() | (exp["GAME_DATE"] < exp["NEXT_DATE"])]
    # The latest appearance before each game wins (form closest to tip-off)
    exp = exp.sort_values("TIDX").drop_duplicates(["GAME_ID", "TEAM_ID", "PLAYER_ID"], keep="last")
    return exp[["GAME_ID", "TEAM_ID", "PLAYER_ID", "PLAYER_NAME", "F_MIN", "F_PTS", "F_GMSC", "F_USG"]]


def team_out_features(absences: pd.DataFrame) -> pd.DataFrame:
    """Aggregate absences to one row per (GAME_ID, TEAM_ID)."""
    if absences.empty:
        return pd.DataFrame(columns=["GAME_ID", "TEAM_ID"] + OUT_COLS)
    a = absences.assign(W_USG=absences["F_USG"].fillna(0) * absences["F_MIN"] / 48)
    out = a.groupby(["GAME_ID", "TEAM_ID"]).agg(
        OUT_MIN=("F_MIN", "sum"), OUT_PTS=("F_PTS", "sum"), OUT_GMSC=("F_GMSC", "sum"),
        OUT_USG=("W_USG", "sum"), N_OUT=("PLAYER_ID", "size"),
    )
    return out.reset_index()


def add_game_out_features(gm: pd.DataFrame, team_out: pd.DataFrame) -> pd.DataFrame:
    """Merge team OUT_* features onto the game matrix as H_/A_ columns (0 = nobody missing)."""
    gm = gm.drop(columns=[c for c in gm.columns if c.startswith(("H_OUT_", "A_OUT_", "H_N_OUT", "A_N_OUT"))])
    for side in ("H", "A"):
        t = team_out.rename(columns={"TEAM_ID": f"{side}_TEAM_ID", **{c: f"{side}_{c}" for c in OUT_COLS}})
        gm = gm.merge(t, on=["GAME_ID", f"{side}_TEAM_ID"], how="left")
        for c in OUT_COLS:
            gm[f"{side}_{c}"] = gm[f"{side}_{c}"].fillna(0.0)
    return gm


# --------------------------------------------------------------------------- #
# Injury report (ESPN)
# --------------------------------------------------------------------------- #
def _norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z ]", "", s.lower().replace("-", " "))
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_injury_report() -> pd.DataFrame:
    """ESPN injury feed -> TEAM_NAME, PLAYER_NAME, STATUS, RETURN_DATE, COMMENT, UPDATED."""
    r = requests.get(ESPN_INJURIES_URL, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    rows = []
    for team in r.json().get("injuries", []):
        for inj in team.get("injuries", []):
            ath = inj.get("athlete", {})
            rows.append({
                "TEAM_NAME": team.get("displayName", ""),
                "PLAYER_NAME": ath.get("displayName", ""),
                "STATUS": inj.get("status", ""),
                "RETURN_DATE": (inj.get("details") or {}).get("returnDate"),
                "COMMENT": inj.get("shortComment", ""),
                "UPDATED": inj.get("date", "")[:10],
            })
    return pd.DataFrame(rows, columns=["TEAM_NAME", "PLAYER_NAME", "STATUS", "RETURN_DATE", "COMMENT", "UPDATED"])


def match_report(report: pd.DataFrame, roster: pd.DataFrame, teams: dict[int, dict]) -> pd.DataFrame:
    """
    Attach TEAM_ID and PLAYER_ID to injury-report rows.
    roster: PLAYER_ID, PLAYER_NAME, TEAM_ID of current players.
    """
    if report.empty:
        return report.assign(TEAM_ID=pd.Series(dtype="Int64"), PLAYER_ID=pd.Series(dtype="Int64"))
    nick = {t["nickname"].lower(): tid for tid, t in teams.items()}
    def team_id(name: str):
        n = name.lower()
        for k, tid in nick.items():
            if n.endswith(k):
                return tid
        return None
    rep = report.copy()
    rep["TEAM_ID"] = rep["TEAM_NAME"].map(team_id)
    rep["KEY"] = rep["PLAYER_NAME"].map(_norm_name)
    ros = roster.assign(KEY=roster["PLAYER_NAME"].map(_norm_name))
    by_team = ros.drop_duplicates(["TEAM_ID", "KEY"]).set_index(["TEAM_ID", "KEY"])["PLAYER_ID"]
    anywhere = ros.drop_duplicates("KEY", keep="last").set_index("KEY")["PLAYER_ID"]
    rep["PLAYER_ID"] = [
        by_team.get((t, k), anywhere.get(k)) for t, k in zip(rep["TEAM_ID"], rep["KEY"])
    ]
    return rep.drop(columns="KEY")


def report_out_ids(report: pd.DataFrame, slate_date: date) -> set:
    """Players ruled out for `slate_date`: Out/Suspension with no return date or one after it."""
    if report.empty:
        return set()
    ret = pd.to_datetime(report["RETURN_DATE"], errors="coerce")
    out = report["STATUS"].isin(OUT_STATUSES) & (ret.isna() | (ret.dt.date > slate_date))
    return set(report.loc[out & report["PLAYER_ID"].notna(), "PLAYER_ID"].astype(int))


def upcoming_absences(future_rows: pd.DataFrame, out_ids: set) -> pd.DataFrame:
    """
    future_rows: player rows for upcoming games (IS_FUTURE == 1) with pre-game
    MIN_R10 / PTS_R10 / USG_R10 / GMSC_R10. Rows of players in `out_ids` become
    absences, using the same regular-player filter as history.
    """
    if future_rows.empty or not out_ids:
        return pd.DataFrame(columns=["GAME_ID", "TEAM_ID", "PLAYER_ID", "PLAYER_NAME",
                                     "F_MIN", "F_PTS", "F_GMSC", "F_USG"])
    f = future_rows[future_rows["PLAYER_ID"].isin(out_ids) & (future_rows["MIN_R10"] >= MIN_REGULAR)]
    return f.rename(columns={"MIN_R10": "F_MIN", "PTS_R10": "F_PTS", "GMSC_R10": "F_GMSC", "USG_R10": "F_USG"})[
        ["GAME_ID", "TEAM_ID", "PLAYER_ID", "PLAYER_NAME", "F_MIN", "F_PTS", "F_GMSC", "F_USG"]
    ]
