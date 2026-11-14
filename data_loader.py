"""
data_loader.py
--------------
Data fetching, caching and feature engineering for the NBA predictor.

Data sources
  * stats.nba.com (nba_api stats endpoints): full season game logs + positions.
    Often blocked from cloud hosts (e.g. Streamlit Community Cloud).
  * cdn.nba.com (nba_api live headers): season schedule + per-game box scores.
    Reachable from the cloud, so it's used for schedules and to back-fill any
    games played since the last stats.nba.com snapshot.

Caching
  1. Disk cache (./data_cache/*.parquet): completed seasons never expire, the
     current season refreshes every few hours. Snapshot files are committed to
     the repo so a cloud deploy has data even when stats.nba.com is blocked.
     If a refresh fails, the stale file is served instead of erroring.
  2. Streamlit's @st.cache_data on top, so UI reruns are instant.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

import injuries as inj

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")
BOX_DIR = os.path.join(CACHE_DIR, "boxscores")
os.makedirs(BOX_DIR, exist_ok=True)

CURRENT_SEASON_TTL_HOURS = 6
REQUEST_SLEEP = 0.8          # polite delay between API calls (seconds)
REQUEST_TIMEOUT = 30
QUICK_TIMEOUT = 8            # used when a stale copy exists to fall back on
MAX_RETRIES = 3
API_BLOCK_COOLDOWN_MIN = 30  # after a stats.nba.com failure, skip it for this long
MAX_BACKFILL_GAMES = 400     # cap on CDN box scores fetched to fill a stale snapshot

CDN_SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
CDN_BOX_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json"


def _build_headers() -> dict:
    """
    Browser-like headers for stats.nba.com. We start from nba_api's own
    maintained browser profile (stats.nba.com silently drops requests whose
    User-Agent / client hints look stale, which shows up as read timeouts)
    and layer our extras on top.
    """
    try:
        from nba_api.stats.library.http import NBAStatsHTTP

        base = dict(NBAStatsHTTP.headers)
    except Exception:
        base = {
            "Host": "stats.nba.com",
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://www.nba.com/",
        }
    base.update({"Accept-Language": "en-US,en;q=0.9", "Connection": "keep-alive"})
    return base


def _build_cdn_headers() -> dict:
    try:
        from nba_api.live.nba.library.http import NBALiveHTTP

        return dict(NBALiveHTTP.headers)
    except Exception:
        return {
            "Host": "cdn.nba.com",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:158.0) Gecko/20100101 Firefox/158.0",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Referer": "https://www.nba.com/",
        }


NBA_HEADERS = _build_headers()
CDN_HEADERS = _build_cdn_headers()

ROLL_WINDOWS = (5, 10)
TEAM_ROLL_STATS = ["ORTG", "DRTG", "NETRTG", "PACE", "EFG"]
PROP_STATS = ["PTS", "REB", "AST", "FG3M"]

# Elo parameters (FiveThirtyEight-style)
ELO_START = 1500.0
ELO_K = 20.0
ELO_HOME_ADV = 70.0   # modern NBA home edge is ~2.5 pts, smaller than the classic 100
ELO_SEASON_REVERT = 0.75


# --------------------------------------------------------------------------- #
# Season helpers
# --------------------------------------------------------------------------- #
def season_string(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def current_season_start_year(today: date | None = None) -> int:
    today = today or date.today()
    # NBA season tips off in October; before August we're still in last season.
    return today.year if today.month >= 8 else today.year - 1


def get_seasons(n: int = 3, today: date | None = None) -> list[str]:
    """Current season plus the previous n-1 seasons, oldest first."""
    cur = current_season_start_year(today)
    return [season_string(y) for y in range(cur - n + 1, cur + 1)]


# --------------------------------------------------------------------------- #
# Low-level API access: retries, circuit breaker, disk cache
# --------------------------------------------------------------------------- #
_api_blocked_until = 0.0   # epoch seconds; stats.nba.com is skipped until then
DATA_STATUS: dict[str, str] = {}   # key -> "fresh" | "cached" | "stale (API unreachable)"


def stats_api_available() -> bool:
    # NBA_STATS_API=off skips stats.nba.com entirely (snapshot + CDN only).
    if os.environ.get("NBA_STATS_API", "").lower() == "off":
        return False
    return time.time() >= _api_blocked_until


def _mark_api_blocked() -> None:
    global _api_blocked_until
    _api_blocked_until = time.time() + API_BLOCK_COOLDOWN_MIN * 60


def reset_api_block() -> None:
    global _api_blocked_until
    _api_blocked_until = 0.0


def _call_with_retries(fn, *args, retries: int = MAX_RETRIES, **kwargs):
    last_err = None
    for attempt in range(retries):
        try:
            time.sleep(REQUEST_SLEEP * (1 + attempt))
            return fn(*args, **kwargs)
        except Exception as err:  # network hiccups, 429s, timeouts
            last_err = err
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"request failed after {retries} attempt(s): {last_err}")


def _cache_path(key: str) -> str:
    return os.path.join(CACHE_DIR, f"{key}.parquet")


def _disk_cache_get(key: str, max_age_hours: float | None, allow_stale: bool = False):
    path = _cache_path(key)
    if not os.path.exists(path):
        return None
    if max_age_hours is not None and not allow_stale:
        age_h = (time.time() - os.path.getmtime(path)) / 3600
        if age_h > max_age_hours:
            return None
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


def _disk_cache_put(key: str, df: pd.DataFrame) -> None:
    df.to_parquet(_cache_path(key), index=False)


def _season_ttl(season: str) -> float | None:
    """None = never expires (completed season)."""
    is_current = season == season_string(current_season_start_year())
    return CURRENT_SEASON_TTL_HOURS if is_current else None


def clear_disk_cache(current_only: bool = True) -> None:
    """
    Mark cached files as expired so the next load tries the API again. Files are
    kept (not deleted) so they still work as a fallback if the API is blocked.
    """
    cur = season_string(current_season_start_year())
    for fn in os.listdir(CACHE_DIR):
        if fn.endswith(".parquet") and (not current_only or cur in fn):
            os.utime(os.path.join(CACHE_DIR, fn), (0, 0))
    reset_api_block()


def _cached_stats_fetch(key: str, ttl: float | None, fetch_fn) -> pd.DataFrame:
    """
    Fresh disk copy -> return it. Otherwise call stats.nba.com; on failure (or
    while the API is in cool-down) fall back to the stale copy if one exists.
    """
    fresh = _disk_cache_get(key, ttl)
    if fresh is not None:
        DATA_STATUS[key] = "cached"
        return fresh
    stale = _disk_cache_get(key, ttl, allow_stale=True)
    if stale is not None and not stats_api_available():
        DATA_STATUS[key] = "stale (API unreachable)"
        return stale
    try:
        df = fetch_fn(quick=stale is not None)
        _disk_cache_put(key, df)
        DATA_STATUS[key] = "fresh"
        return df
    except Exception:
        _mark_api_blocked()
        if stale is not None:
            DATA_STATUS[key] = "stale (API unreachable)"
            return stale
        raise


# --------------------------------------------------------------------------- #
# stats.nba.com fetchers
# --------------------------------------------------------------------------- #
def _fetch_league_game_log(season: str, player_or_team: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import leaguegamelog

    def fetch(quick: bool) -> pd.DataFrame:
        resp = _call_with_retries(
            leaguegamelog.LeagueGameLog,
            retries=1 if quick else MAX_RETRIES,
            season=season,
            season_type_all_star="Regular Season",
            player_or_team_abbreviation=player_or_team,
            headers=NBA_HEADERS,
            timeout=QUICK_TIMEOUT if quick else REQUEST_TIMEOUT,
        )
        df = resp.get_data_frames()[0]
        df["SEASON"] = season
        return df

    return _cached_stats_fetch(f"gamelog_{player_or_team}_{season}", _season_ttl(season), fetch)


def _fetch_player_positions(season: str) -> pd.DataFrame:
    """PLAYER_ID -> POS_GROUP (G/F/C). Empty frame if unavailable."""
    from nba_api.stats.endpoints import playerindex

    def fetch(quick: bool) -> pd.DataFrame:
        resp = _call_with_retries(
            playerindex.PlayerIndex,
            retries=1 if quick else MAX_RETRIES,
            season=season,
            headers=NBA_HEADERS,
            timeout=QUICK_TIMEOUT if quick else REQUEST_TIMEOUT,
        )
        df = resp.get_data_frames()[0]
        id_col = "PERSON_ID" if "PERSON_ID" in df.columns else "PLAYER_ID"
        out = df[[id_col, "POSITION"]].rename(columns={id_col: "PLAYER_ID"})
        out["POS_GROUP"] = out["POSITION"].fillna("").str[:1].replace("", "F")
        return out[["PLAYER_ID", "POS_GROUP"]].drop_duplicates("PLAYER_ID").reset_index(drop=True)

    ttl = 24 * 7 if _season_ttl(season) else None
    try:
        return _cached_stats_fetch(f"positions_{season}", ttl, fetch)
    except Exception:
        return pd.DataFrame({"PLAYER_ID": pd.Series(dtype="int64"), "POS_GROUP": pd.Series(dtype="str")})


# --------------------------------------------------------------------------- #
# cdn.nba.com: schedule + box-score back-fill (works from cloud hosts)
# --------------------------------------------------------------------------- #
def _cdn_get(url: str, timeout: int = 20) -> dict:
    r = requests.get(url, headers=CDN_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=1800, show_spinner=False)
def load_cdn_schedule() -> pd.DataFrame:
    """Every regular-season game of the current season from the NBA CDN."""
    data = _call_with_retries(_cdn_get, CDN_SCHEDULE_URL, retries=2)
    rows = []
    for day in data["leagueSchedule"]["gameDates"]:
        for g in day["games"]:
            gid = str(g["gameId"])
            if not gid.startswith("002"):       # regular season only
                continue
            when = g.get("gameDateEst") or day["gameDate"]
            rows.append({
                "GAME_ID": gid,
                "GAME_DATE": pd.to_datetime(str(when)[:10], format="mixed").normalize(),
                "HOME_TEAM_ID": int(g["homeTeam"]["teamId"]),
                "AWAY_TEAM_ID": int(g["awayTeam"]["teamId"]),
                "GAME_STATUS": int(g.get("gameStatus", 1)),
                "STATUS": g.get("gameStatusText", ""),
            })
    return pd.DataFrame(rows)


def _parse_minutes(iso: str) -> float:
    """'PT25M07.00S' -> 25.12"""
    m = re.match(r"PT(\d+)M([\d.]+)S", str(iso) or "")
    return int(m.group(1)) + float(m.group(2)) / 60 if m else 0.0


def _fetch_boxscore(gid: str) -> dict | None:
    path = os.path.join(BOX_DIR, f"{gid}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    try:
        time.sleep(0.15)
        game = _cdn_get(CDN_BOX_URL.format(gid=gid))["game"]
    except Exception:
        return None
    if int(game.get("gameStatus", 0)) != 3:   # only cache finished games
        return None
    with open(path, "w") as f:
        json.dump(game, f)
    return game


def _box_to_rows(game: dict, season: str) -> tuple[list[dict], list[dict]]:
    """Convert a CDN box score into LeagueGameLog-shaped team and player rows."""
    gid = game["gameId"]
    gdate = str(game.get("gameEt") or game.get("gameTimeUTC"))[:10]
    home, away = game["homeTeam"], game["awayTeam"]
    team_rows, player_rows = [], []
    for t, o, is_home in ((home, away, True), (away, home, False)):
        ts = t["statistics"]
        abbr, oabbr = t["teamTricode"], o["teamTricode"]
        matchup = f"{abbr} vs. {oabbr}" if is_home else f"{abbr} @ {oabbr}"
        wl = "W" if t["score"] > o["score"] else "L"
        team_rows.append({
            "SEASON": season, "TEAM_ID": t["teamId"], "TEAM_ABBREVIATION": abbr, "GAME_ID": gid,
            "GAME_DATE": gdate, "MATCHUP": matchup, "WL": wl,
            "MIN": round(_parse_minutes(ts.get("minutes"))), "PTS": t["score"],
            "FGM": ts["fieldGoalsMade"], "FGA": ts["fieldGoalsAttempted"],
            "FG3M": ts["threePointersMade"], "FG3A": ts["threePointersAttempted"],
            "FTM": ts["freeThrowsMade"], "FTA": ts["freeThrowsAttempted"],
            "OREB": ts["reboundsOffensive"], "DREB": ts["reboundsDefensive"],
            "REB": ts["reboundsTotal"], "AST": ts["assists"],
            "TOV": ts.get("turnoversTotal", ts.get("turnovers")),
            "STL": ts["steals"], "BLK": ts["blocks"], "PF": ts["foulsPersonal"],
            "PLUS_MINUS": t["score"] - o["score"],
        })
        for p in t.get("players", []):
            ps = p["statistics"]
            mins = _parse_minutes(ps.get("minutes"))
            if p.get("status") != "ACTIVE" or mins <= 0:
                continue
            pos = str(p.get("position") or "")
            player_rows.append({
                "SEASON": season, "PLAYER_ID": p["personId"], "PLAYER_NAME": p["name"],
                "TEAM_ID": t["teamId"], "TEAM_ABBREVIATION": abbr, "GAME_ID": gid,
                "GAME_DATE": gdate, "MATCHUP": matchup, "WL": wl, "MIN": round(mins, 2),
                "PTS": ps["points"], "REB": ps["reboundsTotal"], "AST": ps["assists"],
                "FG3M": ps["threePointersMade"], "FGM": ps["fieldGoalsMade"],
                "FGA": ps["fieldGoalsAttempted"], "FTA": ps["freeThrowsAttempted"],
                "TOV": ps["turnovers"], "STL": ps["steals"], "BLK": ps["blocks"],
                "POS_HINT": {"P": "G", "S": "G" if pos == "SG" else "F", "C": "C"}.get(pos[:1], None)
                if pos else None,
            })
    return team_rows, player_rows


@st.cache_data(ttl=1800, show_spinner=False)
def load_cdn_backfill(season: str, known_game_ids: frozenset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Finished games of the current season that are missing from the
    stats.nba.com logs, rebuilt from CDN box scores. Returns (team_rows, player_rows).
    """
    empty = (pd.DataFrame(), pd.DataFrame())
    if season != season_string(current_season_start_year()):
        return empty
    try:
        sched = load_cdn_schedule()
    except Exception:
        return empty
    todo = sched[(sched["GAME_STATUS"] == 3) & (~sched["GAME_ID"].isin(known_game_ids))]
    todo = todo.sort_values("GAME_DATE").tail(MAX_BACKFILL_GAMES)
    if todo.empty:
        return empty
    with ThreadPoolExecutor(max_workers=6) as ex:
        games = list(ex.map(_fetch_boxscore, todo["GAME_ID"]))
    team_rows, player_rows = [], []
    for g in games:
        if g:
            t, p = _box_to_rows(g, season)
            team_rows += t
            player_rows += p
    return pd.DataFrame(team_rows), pd.DataFrame(player_rows)


def _safe_season_log(season: str, kind: str) -> pd.DataFrame:
    """
    Like _fetch_league_game_log, but if the CURRENT season has no snapshot and
    stats.nba.com is unreachable, return an empty frame and let the CDN
    back-fill rebuild the season (e.g. a cloud deploy right after opening night).
    """
    try:
        return _fetch_league_game_log(season, kind)
    except Exception:
        if season == season_string(current_season_start_year()):
            return pd.DataFrame(columns=["SEASON", "GAME_ID", "TEAM_ID", "GAME_DATE"])
        raise


def _append_backfill(df: pd.DataFrame, seasons: tuple[str, ...], which: int, keys: list[str]) -> pd.DataFrame:
    known = frozenset(df["GAME_ID"].astype(str))
    extra = load_cdn_backfill(seasons[-1], known)[which]
    if extra.empty:
        return df
    out = pd.concat([df, extra], ignore_index=True)
    return out.drop_duplicates(keys, keep="first").reset_index(drop=True)


@st.cache_data(ttl=3600 * 3, show_spinner=False)
def load_team_logs(seasons: tuple[str, ...]) -> pd.DataFrame:
    df = pd.concat([_safe_season_log(s, "T") for s in seasons], ignore_index=True)
    df = _append_backfill(df, seasons, 0, ["GAME_ID", "TEAM_ID"])
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    return df


@st.cache_data(ttl=3600 * 3, show_spinner=False)
def load_player_logs(seasons: tuple[str, ...]) -> pd.DataFrame:
    df = pd.concat([_safe_season_log(s, "P") for s in seasons], ignore_index=True)
    df = _append_backfill(df, seasons, 1, ["GAME_ID", "PLAYER_ID"])
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce")

    pos = pd.concat([_fetch_player_positions(s) for s in seasons[::-1]])
    pos = pos.drop_duplicates("PLAYER_ID")  # most recent season wins
    df = df.merge(pos, on="PLAYER_ID", how="left")
    if "POS_HINT" in df.columns:
        hint = df.groupby("PLAYER_ID")["POS_HINT"].transform(
            lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None
        )
        df["POS_GROUP"] = df["POS_GROUP"].fillna(hint)
        df = df.drop(columns="POS_HINT")
    df["POS_GROUP"] = df["POS_GROUP"].fillna("F")
    return df


def data_freshness(seasons: tuple[str, ...]) -> dict:
    """Summary for the UI: where the current-season data came from."""
    cur = seasons[-1]
    return {
        "team_log": DATA_STATUS.get(f"gamelog_T_{cur}", "cached"),
        "player_log": DATA_STATUS.get(f"gamelog_P_{cur}", "cached"),
        "stats_api_ok": stats_api_available(),
    }


@st.cache_data(ttl=900, show_spinner=False)
def load_schedule(game_date: date) -> pd.DataFrame:
    """
    Games scheduled on `game_date`. Returns columns:
    GAME_ID, GAME_DATE, HOME_TEAM_ID, AWAY_TEAM_ID, HOME_ABBR, AWAY_ABBR, STATUS
    Source order: NBA CDN season schedule (cloud-friendly) -> stats.nba.com scoreboard.
    """
    from nba_api.stats.static import teams as static_teams

    abbr = {t["id"]: t["abbreviation"] for t in static_teams.get_teams()}
    cols = ["GAME_ID", "HOME_TEAM_ID", "AWAY_TEAM_ID", "STATUS"]
    df = pd.DataFrame(columns=cols)

    try:
        sched = load_cdn_schedule()
        df = sched[sched["GAME_DATE"] == pd.Timestamp(game_date)][cols].reset_index(drop=True)
    except Exception:
        pass

    # Live statuses (scores / "Q3 5:12") for today's games, if the CDN board is on today
    if not df.empty and game_date == _nba_today():
        try:
            from nba_api.live.nba.endpoints import scoreboard as live_sb

            data = live_sb.ScoreBoard().get_dict()["scoreboard"]
            if str(data.get("gameDate", ""))[:10] == game_date.isoformat():
                live = {g["gameId"]: g.get("gameStatusText", "") for g in data["games"]}
                df["STATUS"] = df["GAME_ID"].map(live).fillna(df["STATUS"])
        except Exception:
            pass

    if df.empty and stats_api_available():
        try:
            from nba_api.stats.endpoints import scoreboardv2

            sb = _call_with_retries(
                scoreboardv2.ScoreboardV2, retries=1,
                game_date=game_date.strftime("%m/%d/%Y"), league_id="00", day_offset=0,
                headers=NBA_HEADERS, timeout=QUICK_TIMEOUT,
            )
            gh = sb.game_header.get_data_frame().drop_duplicates("GAME_ID")
            df = pd.DataFrame({
                "GAME_ID": gh["GAME_ID"], "HOME_TEAM_ID": gh["HOME_TEAM_ID"].astype(int),
                "AWAY_TEAM_ID": gh["VISITOR_TEAM_ID"].astype(int), "STATUS": gh["GAME_STATUS_TEXT"],
            }).reset_index(drop=True)
        except Exception:
            _mark_api_blocked()

    df["GAME_DATE"] = pd.Timestamp(game_date)
    df["HOME_ABBR"] = df["HOME_TEAM_ID"].map(abbr)
    df["AWAY_ABBR"] = df["AWAY_TEAM_ID"].map(abbr)
    return df


def _nba_today() -> date:
    """'Today' on the NBA calendar (US Eastern, roughly UTC-5)."""
    return (datetime.utcnow() - timedelta(hours=5)).date()

def team_lookup() -> dict[int, dict]:
    from nba_api.stats.static import teams as static_teams

    return {t["id"]: t for t in static_teams.get_teams()}


def _roll(s: pd.Series, keys: list, w: int, minp: int = 1, how: str = "mean") -> pd.Series:
    """Vectorised grouped rolling stat, aligned back to s.index."""
    r = getattr(s.groupby(keys).rolling(w, min_periods=minp), how)()
    return r.droplevel(list(range(len(keys)))).reindex(s.index)


def _expand(s: pd.Series, keys: list) -> pd.Series:
    r = s.groupby(keys).expanding().mean()
    return r.droplevel(list(range(len(keys)))).reindex(s.index)


# --------------------------------------------------------------------------- #
# Team-level feature engineering
# --------------------------------------------------------------------------- #
def build_team_games(team_logs: pd.DataFrame) -> pd.DataFrame:
    """
    One row per team per game with advanced stats derived from the box score
    and the opponent's row (possessions, ORtg, DRtg, Pace, eFG%).
    """
    df = team_logs.copy()
    df["HOME"] = (~df["MATCHUP"].str.contains("@")).astype(int)

    num_cols = ["PTS", "FGM", "FGA", "FG3M", "FTA", "OREB", "DREB", "TOV", "MIN"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["POSS"] = df["FGA"] + 0.44 * df["FTA"] - df["OREB"] + df["TOV"]

    opp = df[["GAME_ID", "TEAM_ID", "PTS", "POSS", "FGA", "FTA", "TOV", "MIN"]].rename(
        columns={
            "TEAM_ID": "OPP_TEAM_ID",
            "PTS": "OPP_PTS",
            "POSS": "OPP_POSS",
            "FGA": "OPP_FGA",
            "FTA": "OPP_FTA",
            "TOV": "OPP_TOV",
            "MIN": "OPP_MIN",
        }
    )
    df = df.merge(opp, on="GAME_ID")
    df = df[df["TEAM_ID"] != df["OPP_TEAM_ID"]].copy()

    poss = (df["POSS"] + df["OPP_POSS"]) / 2
    team_min = df["MIN"].where(df["MIN"] > 0, 240)
    df["ORTG"] = 100 * df["PTS"] / poss
    df["DRTG"] = 100 * df["OPP_PTS"] / poss
    df["NETRTG"] = df["ORTG"] - df["DRTG"]
    df["PACE"] = 48 * poss / (team_min / 5)
    df["EFG"] = (df["FGM"] + 0.5 * df["FG3M"]) / df["FGA"]
    df["WIN"] = (df["WL"] == "W").astype(float)

    keep = [
        "SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", "OPP_TEAM_ID",
        "HOME", "PTS", "OPP_PTS", "WIN", "ORTG", "DRTG", "NETRTG", "PACE", "EFG",
        "FGA", "FTA", "TOV", "MIN",
    ]
    return df[keep].sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def add_future_team_games(team_games: pd.DataFrame, schedule: pd.DataFrame, season: str) -> pd.DataFrame:
    """Append placeholder rows (stats = NaN) for scheduled games so the same
    shifted-rolling pipeline produces their pre-game features."""
    if schedule is None or schedule.empty:
        return team_games
    abbr = {k: v["abbreviation"] for k, v in team_lookup().items()}
    known = set(team_games["GAME_ID"])
    rows = []
    for _, g in schedule.iterrows():
        if g["GAME_ID"] in known:
            continue  # already played & in the log
        for tid, oid, home in ((g["HOME_TEAM_ID"], g["AWAY_TEAM_ID"], 1), (g["AWAY_TEAM_ID"], g["HOME_TEAM_ID"], 0)):
            rows.append(
                {
                    "SEASON": season, "GAME_ID": g["GAME_ID"], "GAME_DATE": pd.Timestamp(g["GAME_DATE"]),
                    "TEAM_ID": tid, "TEAM_ABBREVIATION": abbr.get(tid, str(tid)),
                    "OPP_TEAM_ID": oid, "HOME": home, "IS_FUTURE": 1,
                }
            )
    if not rows:
        return team_games
    out = pd.concat([team_games.assign(IS_FUTURE=0), pd.DataFrame(rows)], ignore_index=True)
    return out.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_elo(team_games: pd.DataFrame) -> pd.DataFrame:
    """
    Walk through games chronologically and attach each team's PRE-game Elo.
    Ratings regress 25% toward the mean between seasons. Margin-of-victory
    multiplier follows the FiveThirtyEight NBA formula.
    """
    tg = team_games.copy()
    if "IS_FUTURE" not in tg.columns:
        tg["IS_FUTURE"] = 0
    games = (
        tg[tg["HOME"] == 1][["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ID", "OPP_TEAM_ID", "PTS", "OPP_PTS", "IS_FUTURE"]]
        .sort_values(["GAME_DATE", "GAME_ID"])
    )
    ratings: dict[int, float] = {}
    last_season: dict[int, str] = {}
    pre: dict[tuple[str, int], float] = {}

    def get(team, season):
        r = ratings.get(team, ELO_START)
        if team in last_season and last_season[team] != season:
            r = ELO_SEASON_REVERT * r + (1 - ELO_SEASON_REVERT) * 1505
        ratings[team] = r
        last_season[team] = season
        return r

    for g in games.itertuples(index=False):
        h, a = g.TEAM_ID, g.OPP_TEAM_ID
        rh, ra = get(h, g.SEASON), get(a, g.SEASON)
        pre[(g.GAME_ID, h)] = rh
        pre[(g.GAME_ID, a)] = ra
        if g.IS_FUTURE == 1 or pd.isna(g.PTS):
            continue
        diff = rh + ELO_HOME_ADV - ra
        exp_h = 1 / (1 + 10 ** (-diff / 400))
        mov = g.PTS - g.OPP_PTS
        win_h = 1.0 if mov > 0 else 0.0
        elo_diff_winner = diff if mov > 0 else -diff
        mult = ((abs(mov) + 3) ** 0.8) / (7.5 + 0.006 * elo_diff_winner)
        delta = ELO_K * mult * (win_h - exp_h)
        ratings[h] = rh + delta
        ratings[a] = ra - delta

    tg["ELO"] = [pre.get((gid, tid), np.nan) for gid, tid in zip(tg["GAME_ID"], tg["TEAM_ID"])]
    return tg


def add_team_rolling_features(team_games: pd.DataFrame) -> pd.DataFrame:
    """Shifted (pre-game) rolling means + rest/back-to-back + home/away split."""
    tg = team_games.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).copy()
    g = tg.groupby(["TEAM_ID", "SEASON"], group_keys=False)

    keys = [tg["TEAM_ID"], tg["SEASON"]]
    for stat in TEAM_ROLL_STATS:
        shifted = g[stat].shift(1)
        for w in ROLL_WINDOWS:
            tg[f"{stat}_R{w}"] = _roll(shifted, keys, w)
        tg[f"{stat}_SZN"] = _expand(shifted, keys)

    # Win% to date and venue-specific (home or away) net rating
    tg["WINPCT_SZN"] = _expand(g["WIN"].shift(1), keys)
    vkeys = [tg["TEAM_ID"], tg["SEASON"], tg["HOME"]]
    venue_shift = tg.groupby(["TEAM_ID", "SEASON", "HOME"])["NETRTG"].shift(1)
    tg["NETRTG_VENUE"] = _roll(venue_shift, vkeys, 10)

    # Rest days (cap at 7 – longer gaps all look like "fully rested")
    prev_date = g["GAME_DATE"].shift(1)
    tg["REST_DAYS"] = (tg["GAME_DATE"] - prev_date).dt.days.clip(upper=7).fillna(7)
    tg["B2B"] = (tg["REST_DAYS"] <= 1).astype(int)
    tg["GAMES_PLAYED"] = g.cumcount()
    return tg.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


TEAM_FEATURES = (
    [f"{s}_R{w}" for s in TEAM_ROLL_STATS for w in ROLL_WINDOWS]
    + [f"{s}_SZN" for s in TEAM_ROLL_STATS]
    + ["WINPCT_SZN", "NETRTG_VENUE", "REST_DAYS", "B2B", "ELO", "GAMES_PLAYED"]
)


def build_game_matrix(team_feats: pd.DataFrame) -> pd.DataFrame:
    """One row per game: home features, away features and home-minus-away diffs."""
    home = team_feats[team_feats["HOME"] == 1].copy()
    away = team_feats[team_feats["HOME"] == 0].copy()

    h = home[["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ID", "TEAM_ABBREVIATION", "PTS", "IS_FUTURE"] + TEAM_FEATURES]
    a = away[["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "PTS"] + TEAM_FEATURES]
    h = h.rename(columns={c: f"H_{c}" for c in h.columns if c not in ("GAME_ID", "GAME_DATE", "SEASON", "IS_FUTURE")})
    a = a.rename(columns={c: f"A_{c}" for c in a.columns if c != "GAME_ID"})
    gm = h.merge(a, on="GAME_ID")

    for f in TEAM_FEATURES:
        gm[f"D_{f}"] = gm[f"H_{f}"] - gm[f"A_{f}"]
    # Pace mismatch & expected pace of the game
    gm["EXP_PACE"] = (gm["H_PACE_R10"] + gm["A_PACE_R10"]) / 2
    gm["ELO_PROB"] = 1 / (1 + 10 ** (-(gm["H_ELO"] + ELO_HOME_ADV - gm["A_ELO"]) / 400))

    gm["HOME_WIN"] = (gm["H_PTS"] > gm["A_PTS"]).astype(float)
    gm.loc[gm["H_PTS"].isna(), "HOME_WIN"] = np.nan
    gm["MARGIN"] = gm["H_PTS"] - gm["A_PTS"]
    gm["TOTAL"] = gm["H_PTS"] + gm["A_PTS"]
    return gm.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


GAME_FEATURES = (
    [f"H_{f}" for f in TEAM_FEATURES]
    + [f"A_{f}" for f in TEAM_FEATURES]
    + [f"D_{f}" for f in TEAM_FEATURES]
    + ["EXP_PACE", "ELO_PROB"]
)


def with_bridge_games(schedule: pd.DataFrame | None, last_logged: pd.Timestamp) -> pd.DataFrame | None:
    """
    stats.nba.com logs can lag a few hours behind final buzzers. If there are
    days between the last logged game and the slate date, add those games as
    placeholders so rest days / back-to-backs are still right.
    """
    if schedule is None or schedule.empty:
        return schedule
    slate_day = pd.Timestamp(schedule["GAME_DATE"].iloc[0]).normalize()
    gap_days = (slate_day - last_logged.normalize()).days
    if gap_days <= 1 or gap_days > 4:   # nothing missing, or offseason / long break
        return schedule
    extra = []
    for k in range(1, gap_days):
        d = (last_logged + pd.Timedelta(days=k)).date()
        try:
            extra.append(load_schedule(d))
        except Exception:
            pass
    return pd.concat(extra + [schedule], ignore_index=True) if extra else schedule


@st.cache_data(ttl=3600 * 3, show_spinner=False)
def build_game_dataset(seasons: tuple[str, ...], schedule: pd.DataFrame | None = None):
    """Full pipeline -> (team_feats, game_matrix). Future games have NaN targets."""
    team_logs = load_team_logs(seasons)
    tg = build_team_games(team_logs)
    schedule = with_bridge_games(schedule, tg["GAME_DATE"].max())
    tg = add_future_team_games(tg, schedule, seasons[-1])
    if "IS_FUTURE" not in tg.columns:
        tg["IS_FUTURE"] = 0
    tg["IS_FUTURE"] = tg["IS_FUTURE"].fillna(0).astype(int)
    tg = compute_elo(tg)
    tf = add_team_rolling_features(tg)
    gm = build_game_matrix(tf)
    return tf, gm


# --------------------------------------------------------------------------- #
# Player-level feature engineering
# --------------------------------------------------------------------------- #
def _usage_rate(pl: pd.DataFrame, team_games: pd.DataFrame) -> pd.Series:
    tm = team_games[["GAME_ID", "TEAM_ID", "FGA", "FTA", "TOV", "MIN"]].rename(
        columns={"FGA": "TM_FGA", "FTA": "TM_FTA", "TOV": "TM_TOV", "MIN": "TM_MIN"}
    )
    m = pl[["GAME_ID", "TEAM_ID"]].merge(tm, on=["GAME_ID", "TEAM_ID"], how="left")
    num = (pl["FGA"].values + 0.44 * pl["FTA"].values + pl["TOV"].values) * (m["TM_MIN"].values / 5)
    den = pl["MIN"].values * (m["TM_FGA"].values + 0.44 * m["TM_FTA"].values + m["TM_TOV"].values)
    with np.errstate(divide="ignore", invalid="ignore"):
        usg = np.where(den > 0, 100 * num / den, np.nan)
    return pd.Series(np.clip(usg, 0, 60), index=pl.index)


def _positional_defense(pl: pd.DataFrame) -> pd.DataFrame:
    """
    For each (opponent team, position group) compute per-36 PTS/REB/AST/FG3M
    allowed in each game, then a shifted 15-game rolling mean -> what this
    defense has recently allowed to the player's position.
    """
    done = pl[pl["IS_FUTURE"] == 0]
    agg = (
        done.groupby(["GAME_ID", "GAME_DATE", "SEASON", "OPP_TEAM_ID", "POS_GROUP"])[PROP_STATS + ["MIN"]]
        .sum()
        .reset_index()
    )
    for s in PROP_STATS:
        agg[f"ALLOW36_{s}"] = 36 * agg[s] / agg["MIN"].replace(0, np.nan)

    # Add future placeholder rows so they receive the latest rolling value
    fut = pl[pl["IS_FUTURE"] == 1][["GAME_ID", "GAME_DATE", "SEASON", "OPP_TEAM_ID", "POS_GROUP"]].drop_duplicates()
    agg = pd.concat([agg, fut], ignore_index=True).sort_values(["GAME_DATE", "GAME_ID"])

    agg = agg.reset_index(drop=True)
    gcols = ["OPP_TEAM_ID", "POS_GROUP", "SEASON"]
    keys = [agg[c] for c in gcols]
    out = agg[["GAME_ID", "OPP_TEAM_ID", "POS_GROUP"]].copy()
    for s in PROP_STATS:
        shifted = agg.groupby(gcols)[f"ALLOW36_{s}"].shift(1)
        out[f"OPP_POS_{s}"] = _roll(shifted, keys, 15)
    return out.drop_duplicates(["GAME_ID", "OPP_TEAM_ID", "POS_GROUP"])


def add_future_player_games(pl: pd.DataFrame, schedule: pd.DataFrame, season: str) -> pd.DataFrame:
    """Append placeholder rows for every active player on teams playing in `schedule`."""
    pl = pl.assign(IS_FUTURE=0)
    if schedule is None or schedule.empty:
        return pl
    known = set(pl["GAME_ID"])
    cur = pl[pl["SEASON"] == season]
    if cur.empty:
        cur = pl[pl["SEASON"] == pl["SEASON"].max()]
    last = cur.sort_values("GAME_DATE").groupby("PLAYER_ID").tail(1)
    rows = []
    for _, g in schedule.iterrows():
        if g["GAME_ID"] in known:
            continue
        for tid, oid, home in ((g["HOME_TEAM_ID"], g["AWAY_TEAM_ID"], 1), (g["AWAY_TEAM_ID"], g["HOME_TEAM_ID"], 0)):
            team_recent = cur[cur["TEAM_ID"] == tid]
            if team_recent.empty:
                continue
            cutoff = team_recent["GAME_DATE"].drop_duplicates().nlargest(10).min()
            roster = last[(last["TEAM_ID"] == tid) & (last["GAME_DATE"] >= cutoff)]
            for _, p in roster.iterrows():
                rows.append(
                    {
                        "SEASON": season, "GAME_ID": g["GAME_ID"], "GAME_DATE": pd.Timestamp(g["GAME_DATE"]),
                        "PLAYER_ID": p["PLAYER_ID"], "PLAYER_NAME": p["PLAYER_NAME"],
                        "TEAM_ID": tid, "TEAM_ABBREVIATION": p["TEAM_ABBREVIATION"],
                        "OPP_TEAM_ID": oid, "HOME": home, "POS_GROUP": p["POS_GROUP"], "IS_FUTURE": 1,
                    }
                )
    if not rows:
        return pl
    return pd.concat([pl, pd.DataFrame(rows)], ignore_index=True)


@st.cache_data(ttl=3600 * 3, show_spinner=False)
def completed_player_games(seasons: tuple[str, ...]) -> pd.DataFrame:
    """Completed player-games with opponent id, usage rate, PRA and Game Score."""
    player_logs = load_player_logs(seasons)
    tf, _ = build_game_dataset(seasons, None)

    pl = player_logs.copy()
    pl["HOME"] = (~pl["MATCHUP"].str.contains("@")).astype(int)
    for c in PROP_STATS + ["FGA", "FTA", "TOV", "MIN", "FGM", "STL", "BLK"]:
        pl[c] = pd.to_numeric(pl[c], errors="coerce")

    # Opponent id from the team log
    opp_map = tf[["GAME_ID", "TEAM_ID", "OPP_TEAM_ID"]]
    pl = pl.merge(opp_map, on=["GAME_ID", "TEAM_ID"], how="left")
    pl = pl[pl["MIN"].fillna(0) > 0].copy()

    pl["USG"] = _usage_rate(pl, tf[tf["IS_FUTURE"] == 0])
    pl["PRA"] = pl["PTS"] + pl["REB"] + pl["AST"]
    pl["GMSC"] = inj.game_score(pl)
    return pl


@st.cache_data(ttl=3600 * 3, show_spinner=False)
def build_absences(seasons: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historical missing regulars -> (one row per absence, per-team OUT_* features)."""
    tf, _ = build_game_dataset(seasons, None)
    ab = inj.historical_absences(completed_player_games(seasons), tf[tf["IS_FUTURE"] == 0])
    return ab, inj.team_out_features(ab)


def game_matrix_with_absences(seasons: tuple[str, ...]) -> pd.DataFrame:
    """Completed-games matrix plus H_/A_ OUT_* features, for model training."""
    _, gm = build_game_dataset(seasons, None)
    return inj.add_game_out_features(gm, build_absences(seasons)[1])


def add_player_out_features(pl: pd.DataFrame, team_out: pd.DataFrame) -> pd.DataFrame:
    """Teammates missing (TM_OUT_*) and opponent players missing (OPP_OUT_GMSC) for each player row."""
    pl = pl.drop(columns=[c for c in PLAYER_OUT_FEATURES if c in pl.columns])
    tm = team_out.rename(columns={"OUT_MIN": "TM_OUT_MIN", "OUT_USG": "TM_OUT_USG", "OUT_PTS": "TM_OUT_PTS"})
    pl = pl.merge(tm[["GAME_ID", "TEAM_ID", "TM_OUT_MIN", "TM_OUT_USG", "TM_OUT_PTS"]],
                  on=["GAME_ID", "TEAM_ID"], how="left")
    opp = team_out.rename(columns={"TEAM_ID": "OPP_TEAM_ID", "OUT_GMSC": "OPP_OUT_GMSC"})
    pl = pl.merge(opp[["GAME_ID", "OPP_TEAM_ID", "OPP_OUT_GMSC"]], on=["GAME_ID", "OPP_TEAM_ID"], how="left")
    for c in PLAYER_OUT_FEATURES:
        pl[c] = pl[c].fillna(0.0)
    return pl


PLAYER_OUT_FEATURES = ["TM_OUT_MIN", "TM_OUT_USG", "TM_OUT_PTS", "OPP_OUT_GMSC"]


@st.cache_data(ttl=3600 * 3, show_spinner=False)
def build_player_dataset(seasons: tuple[str, ...], schedule: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    One row per player-game with pre-game features:
      rolling 5/10 means of PTS/REB/AST/FG3M/MIN/USG, minutes trend, rolling std,
      rest, home/away, opponent DRtg & pace, opponent positional defense, and
      teammates / opponents missing (historical games only; upcoming games get
      theirs from the injury report at prediction time).
    """
    tf, _ = build_game_dataset(seasons, schedule)
    pl = completed_player_games(seasons).copy()

    schedule = with_bridge_games(schedule, pl["GAME_DATE"].max())
    pl = add_future_player_games(pl, schedule, seasons[-1])
    pl = pl.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    g = pl.groupby(["PLAYER_ID", "SEASON"], group_keys=False)
    roll_stats = PROP_STATS + ["PRA", "MIN", "USG", "GMSC"]
    keys = [pl["PLAYER_ID"], pl["SEASON"]]
    for s in roll_stats:
        shifted = g[s].shift(1)
        for w in ROLL_WINDOWS:
            pl[f"{s}_R{w}"] = _roll(shifted, keys, w)
        pl[f"{s}_SZN"] = _expand(shifted, keys)
    for s in PROP_STATS + ["PRA"]:
        pl[f"{s}_STD10"] = _roll(g[s].shift(1), keys, 10, minp=3, how="std")
    pl["MIN_TREND"] = pl["MIN_R5"] - pl["MIN_R10"]
    pl["USG_TREND"] = pl["USG_R5"] - pl["USG_R10"]

    prev_date = g["GAME_DATE"].shift(1)
    pl["REST_DAYS"] = (pl["GAME_DATE"] - prev_date).dt.days.clip(upper=7).fillna(7)
    pl["B2B"] = (pl["REST_DAYS"] <= 1).astype(int)
    pl["GP_SZN"] = g.cumcount()

    # Opponent team context (pre-game rolling ratings)
    opp_ctx = tf[["GAME_ID", "TEAM_ID", "DRTG_R10", "PACE_R10", "DRTG_SZN"]].rename(
        columns={"TEAM_ID": "OPP_TEAM_ID", "DRTG_R10": "OPP_DRTG_R10", "PACE_R10": "OPP_PACE_R10", "DRTG_SZN": "OPP_DRTG_SZN"}
    )
    own_ctx = tf[["GAME_ID", "TEAM_ID", "PACE_R10"]].rename(columns={"PACE_R10": "TM_PACE_R10"})
    pl = pl.merge(opp_ctx, on=["GAME_ID", "OPP_TEAM_ID"], how="left")
    pl = pl.merge(own_ctx, on=["GAME_ID", "TEAM_ID"], how="left")

    pl = pl.merge(_positional_defense(pl), on=["GAME_ID", "OPP_TEAM_ID", "POS_GROUP"], how="left")
    pl["POS_CODE"] = pl["POS_GROUP"].map({"G": 0, "F": 1, "C": 2}).fillna(1)
    pl = add_player_out_features(pl, build_absences(seasons)[1])
    return pl.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def player_features_for(stat: str) -> list[str]:
    base = [
        "MIN_R5", "MIN_R10", "MIN_SZN", "MIN_TREND",
        "USG_R5", "USG_R10", "USG_SZN", "USG_TREND",
        "REST_DAYS", "B2B", "HOME", "GP_SZN", "POS_CODE",
        "OPP_DRTG_R10", "OPP_DRTG_SZN", "OPP_PACE_R10", "TM_PACE_R10",
    ] + PLAYER_OUT_FEATURES
    own = [f"{stat}_R5", f"{stat}_R10", f"{stat}_SZN", f"{stat}_STD10"]
    if stat == "PRA":
        own += [f"{s}_R10" for s in ("PTS", "REB", "AST")]
        opp_pos = [f"OPP_POS_{s}" for s in ("PTS", "REB", "AST")]
    else:
        opp_pos = [f"OPP_POS_{stat}"]
    return own + base + opp_pos
