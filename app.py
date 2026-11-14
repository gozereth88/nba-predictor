"""
app.py — NBA Game & Player Prop Predictor (Streamlit)

Run:  streamlit run app.py
"""

from __future__ import annotations

import os

# Cloud containers often report the host's CPU count (dozens) while only ~1-2
# cores are usable; OpenMP then oversubscribes and scikit-learn training crawls.
# Cap the thread pools before numpy / scikit-learn load.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_loader as dl
import injuries as inj
import model_store
import models as md

st.set_page_config(page_title="NBA Edge Lab", page_icon="🏀", layout="wide")

ACCENT = "#F58426"
GOOD = "#2ECC71"
BAD = "#E74C3C"
MUTED = "#8B95A5"

st.markdown(
    f"""
    <style>
      .block-container {{ padding-top: 1.6rem; }}
      .game-card {{ border: 1px solid rgba(139,149,165,.25); border-radius: 14px;
                    padding: 1rem 1.2rem; margin-bottom: .6rem;
                    background: rgba(139,149,165,.06); }}
      .teamline {{ font-size: 1.35rem; font-weight: 700; }}
      .score {{ font-size: 2rem; font-weight: 800; color: {ACCENT}; }}
      .muted {{ color: {MUTED}; font-size: .85rem; }}
      .pill {{ display:inline-block; padding:.12rem .55rem; border-radius:999px;
               font-size:.78rem; margin:.1rem .25rem .1rem 0;
               background: rgba(245,132,38,.15); color:{ACCENT}; }}
      .ev-pos {{ color:{GOOD}; font-weight:700; }}
      .ev-neg {{ color:{BAD}; font-weight:700; }}
      div[data-testid="stMetricValue"] {{ font-size: 1.5rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=40, b=10),
    font=dict(size=13),
)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🏀 NBA Edge Lab")
    page = st.radio(
        "Navigate",
        ["Today's Slate", "Player Props", "Model Performance"],
        label_visibility="collapsed",
    )
    st.divider()
    slate_date = st.date_input("Slate date", value=dl._nba_today())
    injury_box = st.container()
    st.markdown("**Bankroll settings**")
    bankroll = st.number_input("Bankroll ($)", min_value=10.0, value=1000.0, step=50.0)
    kelly_mult = st.select_slider(
        "Kelly multiplier", options=[0.1, 0.25, 0.5, 0.75, 1.0], value=0.25,
        help="Fraction of full Kelly to stake. Quarter-Kelly is a common, safer default.",
    )
    min_edge = st.slider("Min edge to flag a bet (EV%)", 0.0, 15.0, 3.0, 0.5) / 100
    st.divider()
    if st.button("🔄 Refresh current-season data", width="stretch"):
        dl.clear_disk_cache(current_only=True)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    st.caption(
        "Data: stats.nba.com via nba_api. Past seasons are cached permanently; "
        f"the current season refreshes every {dl.CURRENT_SEASON_TTL_HOURS}h."
    )

SEASONS = tuple(dl.get_seasons(3, slate_date))
TEAMS = dl.team_lookup()


# --------------------------------------------------------------------------- #
# Cached model training
# --------------------------------------------------------------------------- #
@st.cache_resource(ttl=3600 * 6, show_spinner=False)
def get_game_models(seasons: tuple[str, ...], cutoff: date) -> md.GameModels:
    saved = model_store.load("game", seasons, cutoff)
    if saved is not None:
        return saved
    gm = dl.game_matrix_with_absences(seasons)
    return md.train_game_models(gm, cutoff=pd.Timestamp(cutoff))


@st.cache_resource(ttl=3600 * 6, show_spinner=False)
def get_prop_models(seasons: tuple[str, ...], cutoff: date) -> dict:
    saved = model_store.load("prop", seasons, cutoff)
    if saved is not None:
        return saved
    pdata = dl.build_player_dataset(seasons, None)
    return md.train_prop_models(pdata, cutoff=pd.Timestamp(cutoff))


def load_everything():
    with st.status("Loading NBA data & models…", expanded=False) as status:
        status.update(label="Fetching schedule…")
        schedule = dl.load_schedule(slate_date)
        status.update(label=f"Loading team game logs ({', '.join(SEASONS)})…")
        _, gm = dl.build_game_dataset(SEASONS, schedule)
        status.update(label="Loading player data…")
        pdata = dl.build_player_dataset(SEASONS, schedule)
        status.update(label="Loading models…")
        gmods = get_game_models(SEASONS, slate_date)
        status.update(label="Ready", state="complete")
    return schedule, gm, pdata, gmods


try:
    schedule, game_matrix, player_data, game_models = load_everything()
except Exception as err:  # most commonly a stats.nba.com timeout
    st.error(
        "Couldn't reach stats.nba.com. It occasionally throttles or times out — "
        "wait a minute and press **Refresh**.\n\n"
        f"Details: `{err}`"
    )
    st.stop()

_fresh = dl.data_freshness(SEASONS)
if not _fresh["stats_api_ok"]:
    st.sidebar.caption(
        "⚠️ stats.nba.com isn't reachable from this server (common on cloud hosts). "
        "Using the bundled data snapshot, with games since then rebuilt from NBA CDN box scores."
    )

# --------------------------------------------------------------------------- #
# Injuries: report for upcoming games, actual absentees for games already played
# --------------------------------------------------------------------------- #
slate_players = player_data[player_data["GAME_ID"].isin(schedule["GAME_ID"])]
future_players = slate_players[slate_players["IS_FUTURE"] == 1]
try:
    _report_raw = inj.fetch_injury_report()
    report_error = None
except Exception as err:   # feed down or blocked: models still run, just without the report
    _report_raw = pd.DataFrame(columns=["TEAM_NAME", "PLAYER_NAME", "STATUS", "RETURN_DATE", "COMMENT", "UPDATED"])
    report_error = str(err)
_cur = player_data[player_data["SEASON"] == SEASONS[-1]]
_roster = (pd.concat([_cur, future_players]).sort_values("GAME_DATE")
           .drop_duplicates("PLAYER_ID", keep="last")[["PLAYER_ID", "PLAYER_NAME", "TEAM_ID"]])
report = inj.match_report(_report_raw, _roster, TEAMS)
report_out = inj.report_out_ids(report, slate_date)
gtd_ids = set(report.loc[report["STATUS"] == "Day-To-Day", "PLAYER_ID"].dropna().astype(int))

_fp_names = future_players.drop_duplicates("PLAYER_ID").sort_values("MIN_R10", ascending=False)
_name_of = dict(zip(_fp_names["PLAYER_ID"], _fp_names["PLAYER_NAME"] + " (" + _fp_names["TEAM_ABBREVIATION"] + ")"))
with injury_box:
    with st.expander("🩹 Injuries", expanded=False):
        if future_players.empty:
            st.caption("All games on this date are finished: the models use who actually missed each game.")
            manual_out, manual_in = [], []
        else:
            if report_error:
                st.caption("⚠️ ESPN injury report unavailable right now — add absences manually below.")
            else:
                n_slate_out = len(report_out & set(future_players["PLAYER_ID"]))
                st.caption(f"ESPN injury report: {n_slate_out} player(s) on this slate ruled out.")
            reported = [p for p in _name_of if p in report_out]
            manual_out = st.multiselect("Also rule out", [p for p in _name_of if p not in report_out],
                                        format_func=_name_of.get, help="Late scratches, rest days, news the report hasn't picked up.")
            manual_in = st.multiselect("Override: actually playing", reported, format_func=_name_of.get)
out_ids = (report_out | set(manual_out)) - set(manual_in)

upcoming_abs = inj.upcoming_absences(future_players, out_ids)
hist_abs, hist_team_out = dl.build_absences(SEASONS)
team_out_all = pd.concat([hist_team_out, inj.team_out_features(upcoming_abs)], ignore_index=True)
game_matrix = inj.add_game_out_features(game_matrix, team_out_all)
player_data = pd.concat([
    player_data[player_data["IS_FUTURE"] == 0],
    dl.add_player_out_features(player_data[player_data["IS_FUTURE"] == 1], inj.team_out_features(upcoming_abs)),
], ignore_index=True)
slate_absences = pd.concat([hist_abs[hist_abs["GAME_ID"].isin(schedule["GAME_ID"])], upcoming_abs], ignore_index=True)

slate = md.predict_games(game_models, game_matrix[game_matrix["GAME_ID"].isin(schedule["GAME_ID"])])
slate = slate.merge(schedule[["GAME_ID", "STATUS"]], on="GAME_ID", how="left")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def team_name(tid) -> str:
    t = TEAMS.get(int(tid))
    return t["full_name"] if t else str(tid)


def fmt_odds(a: float) -> str:
    return f"+{a:.0f}" if a > 0 else f"{a:.0f}"


def gauge(p_home: float, home: str, away: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p_home * 100,
            number={"suffix": "%", "font": {"size": 30}},
            title={"text": f"{home} win prob", "font": {"size": 13}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 0, "tickvals": [0, 50, 100]},
                "bar": {"color": ACCENT, "thickness": 0.3},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(139,149,165,.18)"},
                    {"range": [50, 100], "color": "rgba(245,132,38,.10)"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "value": 50},
            },
        )
    )
    fig.update_layout(**{**PLOT_LAYOUT, "margin": dict(l=20, r=20, t=40, b=0)}, height=190)
    return fig


def matchup_edges(g: pd.Series) -> list[str]:
    h, a = g["H_TEAM_ABBREVIATION"], g["A_TEAM_ABBREVIATION"]
    out = []
    elo_d = g["H_ELO"] - g["A_ELO"]
    out.append(f"Elo: {h} {g['H_ELO']:.0f} vs {a} {g['A_ELO']:.0f} ({'+' if elo_d >= 0 else ''}{elo_d:.0f} {h})")

    nd = g["H_NETRTG_R10"] - g["A_NETRTG_R10"]
    if abs(nd) >= 3:
        better = h if nd > 0 else a
        out.append(f"Form: {better} +{abs(nd):.1f} net rating over last 10")

    pd_ = g["H_PACE_R10"] - g["A_PACE_R10"]
    if abs(pd_) >= 2:
        fast, slow = (h, a) if pd_ > 0 else (a, h)
        out.append(
            f"Pace mismatch: {fast} plays {abs(pd_):.1f} poss/48 faster than {slow} "
            f"(expected pace {g['EXP_PACE']:.1f})"
        )

    rd = g["H_REST_DAYS"] - g["A_REST_DAYS"]
    if g["H_B2B"] and not g["A_B2B"]:
        out.append(f"Rest: {h} on a back-to-back, {a} has {g['A_REST_DAYS']:.0f} days rest")
    elif g["A_B2B"] and not g["H_B2B"]:
        out.append(f"Rest: {a} on a back-to-back, {h} has {g['H_REST_DAYS']:.0f} days rest")
    elif abs(rd) >= 2:
        out.append(f"Rest: {h if rd > 0 else a} has {abs(rd):.0f} more days of rest")

    ed = g["H_EFG_R10"] - g["A_EFG_R10"]
    if abs(ed) >= 0.02:
        out.append(f"Shooting: {h if ed > 0 else a} eFG% +{abs(ed) * 100:.1f} pts over last 10")

    od = g["H_ORTG_R10"] - g["A_DRTG_R10"]
    out.append(f"{h} offense ({g['H_ORTG_R10']:.1f} ORtg) vs {a} defense ({g['A_DRTG_R10']:.1f} DRtg)")
    return out


def juiced_odds(p: float, vig: float = 0.045) -> int:
    """Placeholder American odds: the model's fair price with typical book juice, rounded to 5."""
    p = min(max(float(p) * (1 + vig / 2), 0.01), 0.99)
    am = -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p
    am = int(5 * round(am / 5))
    return am if abs(am) >= 100 else (-100 if p >= 0.5 else 100)


def value_row(label: str, p: float, odds: float, push: float = 0.0) -> dict:
    ev = md.expected_value(p, odds, push)
    k = md.kelly_fraction(p, odds, push) * kelly_mult
    return {
        "Bet": label,
        "Odds": fmt_odds(odds),
        "Book implied": md.implied_prob(odds),
        "Model prob": p,
        "Edge": p - md.implied_prob(odds),
        "EV %": ev,
        "Kelly stake": k * bankroll if ev >= min_edge else 0.0,
        "Flag": "✅ +EV" if ev >= min_edge else ("➖" if ev > 0 else "❌"),
    }


def value_table(rows: list[dict]):
    df = pd.DataFrame(rows)
    st.dataframe(
        df.style.format(
            {"Book implied": "{:.1%}", "Model prob": "{:.1%}", "Edge": "{:+.1%}",
             "EV %": "{:+.1%}", "Kelly stake": "${:,.2f}"}
        ).map(lambda v: f"color: {GOOD}" if isinstance(v, float) and v > 0 else
              (f"color: {BAD}" if isinstance(v, float) and v < 0 else ""), subset=["EV %", "Edge"]),
        hide_index=True,
        width="stretch",
    )


# =========================================================================== #
# PAGE 1 — Today's slate
# =========================================================================== #
def injury_lines(g: pd.Series) -> list[str]:
    """Missing regulars per team (and game-time decisions) for one slate game."""
    out = []
    played = not pd.isna(g.get("H_PTS"))
    for tid, abbr in ((g["A_TEAM_ID"], g["A_TEAM_ABBREVIATION"]), (g["H_TEAM_ID"], g["H_TEAM_ABBREVIATION"])):
        ab = slate_absences[(slate_absences["GAME_ID"] == g["GAME_ID"]) & (slate_absences["TEAM_ID"] == tid)]
        ab = ab.sort_values("F_GMSC", ascending=False)
        if len(ab):
            names = ", ".join(f"{n} ({m:.0f} min)" for n, m in zip(ab["PLAYER_NAME"], ab["F_MIN"]))
            out.append(f"🩹 {abbr} {'missed' if played else 'without'}: {names}")
        if not played:
            gtd = future_players[(future_players["GAME_ID"] == g["GAME_ID"]) & (future_players["TEAM_ID"] == tid)
                                 & future_players["PLAYER_ID"].isin(gtd_ids - out_ids)
                                 & (future_players["MIN_R10"] >= inj.MIN_REGULAR)]
            if len(gtd):
                out.append(f"⚠️ {abbr} game-time decision: {', '.join(gtd['PLAYER_NAME'])} (counted as playing)")
    return out


def page_slate():
    st.title("Today's Slate & Game Predictions")
    st.caption(f"{slate_date:%A, %B %d, %Y} · seasons used: {', '.join(SEASONS)}")

    if slate.empty:
        st.info("No NBA games found for this date. Pick another date in the sidebar.")
        return

    summary = slate.assign(
        Matchup=slate["A_TEAM_ABBREVIATION"] + " @ " + slate["H_TEAM_ABBREVIATION"],
        Projected=slate.apply(lambda r: f"{r.PRED_AWAY_PTS:.0f}–{r.PRED_HOME_PTS:.0f}", axis=1),
        Spread=slate.apply(
            lambda r: f"{r.H_TEAM_ABBREVIATION} {-r.PRED_MARGIN:+.1f}", axis=1
        ),
        Total=slate["PRED_TOTAL"].round(1),
        Favorite=slate.apply(
            lambda r: f"{r.H_TEAM_ABBREVIATION if r.P_HOME >= .5 else r.A_TEAM_ABBREVIATION} "
                      f"{max(r.P_HOME, 1 - r.P_HOME):.0%}", axis=1),
    )[["Matchup", "Projected", "Spread", "Total", "Favorite", "STATUS"]]
    st.dataframe(summary, hide_index=True, width="stretch")

    for _, g in slate.iterrows():
        h, a = g["H_TEAM_ABBREVIATION"], g["A_TEAM_ABBREVIATION"]
        with st.container(border=True):
            c1, c2, c3 = st.columns([1.3, 1, 1.5])
            with c1:
                st.markdown(
                    f'<div class="teamline">{team_name(g["A_TEAM_ID"])}</div>'
                    f'<div class="muted">at</div>'
                    f'<div class="teamline">{team_name(g["H_TEAM_ID"])}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="score">{a} {g["PRED_AWAY_PTS"]:.0f} – {g["PRED_HOME_PTS"]:.0f} {h}</div>'
                    f'<div class="muted">Model spread: {h} {-g["PRED_MARGIN"]:+.1f} · '
                    f'Total: {g["PRED_TOTAL"]:.1f} · {g.get("STATUS", "")}</div>',
                    unsafe_allow_html=True,
                )
                if not pd.isna(g.get("H_PTS")):
                    st.markdown(f"**Final:** {a} {g['A_PTS']:.0f} – {g['H_PTS']:.0f} {h}")
            with c2:
                st.plotly_chart(gauge(g["P_HOME"], h, a), width="stretch",
                                config={"displayModeBar": False}, key=f"gauge_{g['GAME_ID']}")
            with c3:
                st.markdown("**Key matchup factors**")
                for e in matchup_edges(g):
                    st.markdown(f"- {e}")
                for line in injury_lines(g):
                    st.markdown(f"- {line}")

            with st.expander(f"💰 +EV odds calculator — {a} @ {h}"):
                o1, o2, o3 = st.columns(3)
                gid = g["GAME_ID"]
                with o1:
                    st.markdown("**Moneyline**")
                    ml_h = st.number_input(f"{h} ML", value=juiced_odds(g["P_HOME"]), step=5, key=f"mlh{gid}")
                    ml_a = st.number_input(f"{a} ML", value=juiced_odds(1 - g["P_HOME"]), step=5, key=f"mla{gid}")
                with o2:
                    st.markdown("**Spread**")
                    sp = st.number_input(f"{h} spread", value=float(round(-g["PRED_MARGIN"] * 2) / 2 + 0.5),
                                         step=0.5, key=f"sp{gid}")
                    sp_h = st.number_input(f"{h} spread odds", value=-110, step=5, key=f"sph{gid}")
                    sp_a = st.number_input(f"{a} spread odds", value=-110, step=5, key=f"spa{gid}")
                with o3:
                    st.markdown("**Total**")
                    tot = st.number_input("Total line", value=float(round(g["PRED_TOTAL"] * 2) / 2 + 0.5),
                                          step=0.5, key=f"tot{gid}")
                    to_o = st.number_input("Over odds", value=-110, step=5, key=f"to{gid}")
                    to_u = st.number_input("Under odds", value=-110, step=5, key=f"tu{gid}")

                try:
                    p_h = float(g["P_HOME"])
                    cov = md.spread_cover_prob(g["PRED_MARGIN"], game_models.margin_sigma, sp)
                    tot_p = md.over_under_probs(g["PRED_TOTAL"], game_models.total_sigma, tot)
                    nv_h, nv_a, vig = md.no_vig_probs(ml_h, ml_a)
                    rows = [
                        value_row(f"{h} ML", p_h, ml_h),
                        value_row(f"{a} ML", 1 - p_h, ml_a),
                        value_row(f"{h} {sp:+g}", cov["home"], sp_h, cov["push"]),
                        value_row(f"{a} {-sp:+g}", cov["away"], sp_a, cov["push"]),
                        value_row(f"Over {tot:g}", tot_p["over"], to_o, tot_p["push"]),
                        value_row(f"Under {tot:g}", tot_p["under"], to_u, tot_p["push"]),
                    ]
                    value_table(rows)
                    st.caption(
                        f"No-vig market: {h} {nv_h:.1%} / {a} {nv_a:.1%} (book margin {vig:.1%}). "
                        f"Spread/total probabilities use a Normal model with σ = "
                        f"{game_models.margin_sigma:.1f} (margin) and {game_models.total_sigma:.1f} (total) "
                        "from the backtest residuals. Kelly stake shown only when EV ≥ your minimum edge."
                    )
                except ValueError as e:
                    st.warning(str(e))


# =========================================================================== #
# PAGE 2 — Player props
# =========================================================================== #
STAT_LABELS = {"PTS": "Points", "REB": "Rebounds", "AST": "Assists", "FG3M": "3PM", "PRA": "PTS+REB+AST"}


def page_props():
    st.title("Player Prop Predictor")
    if slate.empty:
        st.info("No games on this date — pick a date with games in the sidebar.")
        return

    with st.spinner("Loading prop models…"):
        pdata = player_data
        prop_models = get_prop_models(SEASONS, slate_date)

    games = {
        r.GAME_ID: f"{r.A_TEAM_ABBREVIATION} @ {r.H_TEAM_ABBREVIATION}" for r in slate.itertuples()
    }
    c1, c2 = st.columns([1, 2])
    with c1:
        gid = st.selectbox("Game", list(games), format_func=games.get)
    rows = pdata[pdata["GAME_ID"] == gid].copy()
    if rows.empty:
        st.warning("No player data available for this game yet.")
        return
    rows["IS_OUT"] = rows["PLAYER_ID"].isin(out_ids) & (rows["IS_FUTURE"] == 1)
    rows = rows.sort_values(["IS_OUT", "MIN_R10"], ascending=[True, False])
    tag = np.where(rows["IS_OUT"], " · 🚫 OUT",
                   np.where(rows["PLAYER_ID"].isin(gtd_ids) & (rows["IS_FUTURE"] == 1), " · ⚠️ GTD", ""))
    rows["label"] = rows["PLAYER_NAME"] + " (" + rows["TEAM_ABBREVIATION"] + ")" + tag
    with c2:
        pid = st.selectbox(
            "Player", rows["PLAYER_ID"].tolist(),
            format_func=lambda x: rows.set_index("PLAYER_ID").loc[x, "label"],
        )
    row = rows[rows["PLAYER_ID"] == pid].head(1)
    r = row.iloc[0]
    if r["IS_OUT"]:
        st.error(f"{r['PLAYER_NAME']} is ruled out for this game. The projection below is what he'd "
                 "produce if he played; his teammates' projections already account for his absence.")
    elif r["PLAYER_ID"] in gtd_ids and r["IS_FUTURE"] == 1:
        note = report.loc[report["PLAYER_ID"] == r["PLAYER_ID"], "COMMENT"]
        st.warning(f"Game-time decision. {note.iloc[0] if len(note) else ''}")
    proj = md.predict_player(prop_models, row)

    opp = team_name(r["OPP_TEAM_ID"])
    st.markdown(
        f"### {r['PLAYER_NAME']} <span class='muted'>· {r['TEAM_ABBREVIATION']} "
        f"{'vs' if r['HOME'] else '@'} {opp} · position group {r['POS_GROUP']}</span>",
        unsafe_allow_html=True,
    )
    mcols = st.columns(5)
    for col, stat in zip(mcols, ["PTS", "REB", "AST", "FG3M", "PRA"]):
        delta = proj[stat]["proj"] - (r[f"{stat}_R10"] if pd.notna(r[f"{stat}_R10"]) else 0)
        col.metric(f"Proj {STAT_LABELS[stat]}", f"{proj[stat]['proj']:.1f}",
                   f"{delta:+.1f} vs L10", help=f"σ ≈ {proj[stat]['sigma']:.1f}")

    st.markdown(
        f"<span class='pill'>Minutes L5 {r['MIN_R5']:.1f} / L10 {r['MIN_R10']:.1f}</span>"
        f"<span class='pill'>Usage L10 {r['USG_R10']:.1f}%</span>"
        f"<span class='pill'>Opp DRtg L10 {r['OPP_DRTG_R10']:.1f}</span>"
        f"<span class='pill'>Opp pace L10 {r['OPP_PACE_R10']:.1f}</span>"
        f"<span class='pill'>Rest {r['REST_DAYS']:.0f}d{' · B2B' if r['B2B'] else ''}</span>"
        + (f"<span class='pill'>Teammates out: {r['TM_OUT_MIN']:.0f} min / {r['TM_OUT_PTS']:.0f} pts per game</span>"
           if r.get("TM_OUT_MIN", 0) > 0 else ""),
        unsafe_allow_html=True,
    )

    st.divider()
    s1, s2, s3, s4 = st.columns([1.2, 1, 1, 1])
    with s1:
        stat = st.selectbox("Stat", list(STAT_LABELS), format_func=STAT_LABELS.get)
    default_line = float(np.floor(proj[stat]["proj"]) + 0.5)
    with s2:
        line = st.number_input("Betting line", value=default_line, step=0.5, key=f"line_{pid}_{stat}")
    with s3:
        o_odds = st.number_input("Over odds", value=-115, step=5, key=f"oo_{pid}_{stat}")
    with s4:
        u_odds = st.number_input("Under odds", value=-105, step=5, key=f"uo_{pid}_{stat}")

    mu, sig = proj[stat]["proj"], proj[stat]["sigma"]
    probs = md.over_under_probs(mu, sig, line)

    # Last 15 games chart
    hist = (
        pdata[(pdata["PLAYER_ID"] == pid) & (pdata["IS_FUTURE"] == 0) & (pdata["GAME_DATE"] < r["GAME_DATE"])]
        .sort_values("GAME_DATE").tail(15)
    )
    left, right = st.columns([2, 1])
    with left:
        if hist.empty:
            st.info("No recent games logged for this player.")
        else:
            opp_abbr = hist["OPP_TEAM_ID"].map(lambda t: TEAMS.get(int(t), {}).get("abbreviation", "") if pd.notna(t) else "")
            xlab = hist["GAME_DATE"].dt.strftime("%m/%d") + " " + np.where(hist["HOME"] == 1, "vs ", "@ ") + opp_abbr
            vals = hist[stat]
            colors = [GOOD if v > line else (MUTED if v == line else BAD) for v in vals]
            fig = go.Figure()
            fig.add_bar(x=xlab, y=vals, marker_color=colors, text=vals.astype(int), textposition="outside",
                        name=STAT_LABELS[stat], hovertemplate="%{x}<br>%{y}<extra></extra>")
            fig.add_hline(y=line, line_dash="dash", line_color="white",
                          annotation_text=f"Line {line:g}", annotation_position="top left")
            fig.add_hline(y=mu, line_dash="dot", line_color=ACCENT,
                          annotation_text=f"Proj {mu:.1f}", annotation_position="bottom right")
            hits = int((vals > line).sum())
            fig.update_layout(**PLOT_LAYOUT, height=380,
                              title=f"Last {len(vals)} games — {STAT_LABELS[stat]} (over in {hits}/{len(vals)})",
                              showlegend=False, yaxis_title=STAT_LABELS[stat])
            st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("#### Over / Under")
        st.metric(f"P(Over {line:g})", f"{probs['over']:.1%}")
        st.metric(f"P(Under {line:g})", f"{probs['under']:.1%}")
        if probs["push"] > 0:
            st.caption(f"P(push) {probs['push']:.1%}")
        st.caption(f"Model: Normal(μ={mu:.1f}, σ={sig:.1f}) with integer continuity correction. "
                   "σ blends the model's out-of-sample error with the player's own L10 volatility.")

    try:
        value_table([
            value_row(f"{r['PLAYER_NAME']} o{line:g} {STAT_LABELS[stat]}", probs["over"], o_odds, probs["push"]),
            value_row(f"{r['PLAYER_NAME']} u{line:g} {STAT_LABELS[stat]}", probs["under"], u_odds, probs["push"]),
        ])
    except ValueError as e:
        st.warning(str(e))

    with st.expander("Opponent positional defense & feature detail"):
        pos_cols = [f"OPP_POS_{s}" for s in dl.PROP_STATS]
        st.write(
            f"Per-36 production {opp} has allowed to **{r['POS_GROUP']}** players over its last 15 games:"
        )
        st.dataframe(
            pd.DataFrame({s: [r[c]] for s, c in zip(dl.PROP_STATS, pos_cols)}).round(2),
            hide_index=True,
        )
        st.dataframe(row[prop_models[stat].features].T.rename(columns={row.index[0]: "value"}),
                     width="stretch")
    st.caption("Projections account for teammates and opponents ruled out on the ESPN injury report "
               "(plus your overrides in the sidebar). Check late news before betting: lineups change close to tip-off.")


# =========================================================================== #
# PAGE 3 — Model performance
# =========================================================================== #
def page_performance():
    st.title("Model Performance & Backtesting")
    m = game_models.metrics
    st.caption(
        f"Out-of-sample window: {m['test_start']:%b %d, %Y} → {m['test_end']:%b %d, %Y} "
        f"({m['n_test']} games, trained on {m['n_train']} earlier games). "
        "Every feature is computed only from games before tip-off. "
        f"Live models are refit on games through {game_models.trained_through:%b %d, %Y} "
        "(strictly before the slate date)."
    )

    c = st.columns(6)
    c[0].metric("Win accuracy", f"{m['accuracy']:.1%}", f"{(m['accuracy'] - m['elo_accuracy']) * 100:+.1f} pts vs Elo")
    c[1].metric("Brier score", f"{m['brier']:.4f}", f"{m['brier'] - m['elo_brier']:+.4f} vs Elo", delta_color="inverse")
    c[2].metric("Log loss", f"{m['log_loss']:.4f}")
    c[3].metric("ROC AUC", f"{m['auc']:.3f}")
    c[4].metric("Margin MAE", f"{m['margin_mae']:.1f} pts")
    c[5].metric("Total MAE", f"{m['total_mae']:.1f} pts")
    st.caption(
        f"Model = {1 - md.ELO_BLEND_WEIGHT:.0%} gradient boosting + {md.ELO_BLEND_WEIGHT:.0%} Elo. "
        f"Gradient boosting alone: {m['gb_accuracy']:.1%} acc / {m['gb_brier']:.4f} Brier · "
        f"Elo-only: {m['elo_accuracy']:.1%} acc / {m['elo_brier']:.4f} Brier · "
        f"always pick home: {max(m['home_baseline_acc'], 1 - m['home_baseline_acc']):.1%}. "
        "Lower Brier is better; 0.25 = coin flip."
    )

    bt = game_models.backtest
    left, right = st.columns(2)
    with left:
        cal = md.calibration_table(bt)
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=MUTED), name="Perfect")
        fig.add_scatter(x=cal["pred"], y=cal["actual"], mode="lines+markers",
                        marker=dict(size=np.clip(cal["n"] / 4, 6, 22), color=ACCENT),
                        line=dict(color=ACCENT), name="Model",
                        hovertemplate="pred %{x:.2f}<br>actual %{y:.2f}<extra></extra>")
        fig.update_layout(**PLOT_LAYOUT, height=380, title="Calibration (home win prob)",
                          xaxis_title="Predicted", yaxis_title="Observed", legend=dict(x=0.02, y=0.98))
        st.plotly_chart(fig, width="stretch")
    with right:
        imp = game_models.importance.head(20).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h",
                               error_x=dict(type="data", array=imp["std"], color=MUTED),
                               marker_color=ACCENT))
        fig.update_layout(**PLOT_LAYOUT, height=380, title="Feature importance (permutation, Brier)",
                          xaxis_title="Increase in Brier when shuffled")
        st.plotly_chart(fig, width="stretch")
    st.caption("Feature prefixes: H_ = home, A_ = away, D_ = home minus away. _R5/_R10 = rolling 5/10 games, "
               "_SZN = season-to-date.")

    st.subheader("Simulated bankroll (moneyline)")
    vig = st.slider("Simulated book margin (vig)", 0.0, 0.08, 0.045, 0.005, format="%.3f")
    hist, s = md.simulate_bankroll(bt, min_edge=min_edge, kelly_mult=kelly_mult,
                                   start_bankroll=bankroll, vig=vig)
    k = st.columns(6)
    k[0].metric("Bets placed", f"{s['n_bets']}")
    k[1].metric("Hit rate", f"{s['hit_rate']:.1%}" if s["n_bets"] else "–")
    k[2].metric("Final bankroll", f"${s['final_bankroll']:,.0f}", f"{s['kelly_roi']:+.1%}")
    k[3].metric("Yield on turnover", f"{s['yield']:+.1%}" if s["n_bets"] else "–")
    k[4].metric("Flat-stake ROI", f"{s['flat_roi']:+.1%}" if s["n_bets"] else "–")
    k[5].metric("Max drawdown", f"{s['max_drawdown']:.1%}")
    fig = go.Figure()
    fig.add_scatter(x=hist["GAME_DATE"], y=hist["BANKROLL"], mode="lines", line=dict(color=ACCENT, width=2.5),
                    fill="tozeroy", fillcolor="rgba(245,132,38,.08)", name="Bankroll")
    fig.add_hline(y=bankroll, line_dash="dash", line_color=MUTED)
    fig.update_layout(**PLOT_LAYOUT, height=360, yaxis_title="Bankroll ($)",
                      title=f"{kelly_mult:g}× Kelly, min edge {min_edge:.1%}")
    st.plotly_chart(fig, width="stretch")
    st.info(
        "**How to read this:** nba_api carries no historical sportsbook odds, so the simulated 'market' "
        "is Elo re-calibrated on the training window (no home bias), priced with the vig above. A rising curve means the ML model finds "
        "information beyond Elo after paying juice — real closing lines are sharper than Elo, so treat "
        "this as an upper bound and track real bets before trusting it with money."
    )

    st.subheader("Spread & totals backtest")
    b1, b2 = st.columns(2)
    with b1:
        fig = go.Figure(go.Scatter(x=bt["PRED_MARGIN"], y=bt["MARGIN"], mode="markers",
                                   marker=dict(color=ACCENT, opacity=.45, size=6)))
        lim = [-40, 40]
        fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color=MUTED))
        fig.update_layout(**PLOT_LAYOUT, height=340, title="Predicted vs actual margin (home)",
                          xaxis_title="Predicted", yaxis_title="Actual", showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with b2:
        resid = bt["MARGIN"] - bt["PRED_MARGIN"]
        fig = go.Figure(go.Histogram(x=resid, nbinsx=40, marker_color=ACCENT))
        fig.update_layout(**PLOT_LAYOUT, height=340,
                          title=f"Margin residuals (σ = {game_models.margin_sigma:.1f})",
                          xaxis_title="Actual − predicted")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Player prop models")
    if st.toggle("Load prop model metrics (trains prop models if not cached)", value=False):
        with st.spinner("Training prop models…"):
            pm = get_prop_models(SEASONS, slate_date)
        tbl = pd.DataFrame([
            {"Stat": STAT_LABELS[k], "Test rows": v.metrics["n_test"], "MAE": v.metrics["mae"],
             "Baseline MAE (L10 avg)": v.metrics["baseline_mae_r10"], "RMSE": v.metrics["rmse"],
             "Over/Under accuracy vs L10 line": v.metrics["dir_acc_vs_r10_line"]}
            for k, v in pm.items()
        ])
        st.dataframe(tbl.style.format({"MAE": "{:.2f}", "Baseline MAE (L10 avg)": "{:.2f}", "RMSE": "{:.2f}",
                                       "Over/Under accuracy vs L10 line": "{:.1%}"}),
                     hide_index=True, width="stretch")
        st.caption("Over/Under accuracy: with a line set at the player's L10 average (rounded to .5), how often "
                   "the model picked the right side on the latest 20% of player-games.")

    with st.expander("Backtest game log"):
        show = bt.sort_values("GAME_DATE", ascending=False).copy()
        show["Pick"] = np.where(show["P_HOME"] >= .5, show["H_TEAM_ABBREVIATION"], show["A_TEAM_ABBREVIATION"])
        show["Correct"] = np.where((show["P_HOME"] >= .5) == (show["HOME_WIN"] == 1), "✅", "❌")
        st.dataframe(
            show[["GAME_DATE", "A_TEAM_ABBREVIATION", "H_TEAM_ABBREVIATION", "A_PTS", "H_PTS",
                  "P_HOME", "PRED_MARGIN", "PRED_TOTAL", "Pick", "Correct"]]
            .round({"P_HOME": 3, "PRED_MARGIN": 1, "PRED_TOTAL": 1}),
            hide_index=True, width="stretch",
        )


if page == "Today's Slate":
    page_slate()
elif page == "Player Props":
    page_props()
else:
    page_performance()

st.markdown(
    f"<div class='muted' style='margin-top:2rem'>For research and entertainment. Models are probabilistic and "
    f"lose often; never stake money you can't afford to lose.</div>",
    unsafe_allow_html=True,
)
