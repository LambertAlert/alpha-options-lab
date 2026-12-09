"""Stocks > Group leaders tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    GA_BURST_K, GA_BURST_W, GA_ENT_BROAD, GA_ENT_MIN_LEADERS, GA_ENT_NARROW, GA_ENT_REGIMES, GA_EXT_MAX,
    GA_MAX_RISK_ATR, GA_MFE_H, GA_MIN_GROUP, GA_MOM_N, GA_RR_MIN, GA_RS_MIN, GA_STATUS, GA_TMAX, GA_TOP_PCT, _n,
    ga_burst_calibration, ga_burst_odds, ga_burst_params, ga_burst_state, ga_burst_table, ga_burst_timing,
    ga_calibration_scores, ga_cells, ga_edge_summary, ga_ema, ga_entropy_cached, ga_entropy_edge, ga_entropy_regime,
    ga_entropy_table, ga_event_study, ga_gauss_odds, ga_group_table, ga_kpis, ga_lab_maps, ga_lab_state,
    ga_name_table, ga_reliability, ga_state, ga_touch_shift, warnbox,
)


GA_QUADS = ["Leading", "Weakening", "Improving", "Lagging"]


GA_QUAD_COLOR = {"Leading": "#5b8dee", "Weakening": "#c97d1e", "Improving": "#199e70", "Lagging": "#7a7060"}


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
GA_GUIDE = """
**The rule:** seek out group strength, then look for asymmetric risk-to-reward spots in RS names.

**Group strength** (0–100, per industry or theme with at least the minimum members): 40% the members'
median RS rating ranked across groups, 20% the 20-session change in that rank, 20% breadth (share above
the 50-day), 20% depth (share with RS 80+). Each piece is a percentile across groups that day. Leading =
the top slice of groups. The map puts group RS rank across and its 20-session change up, like a relative
rotation graph: Leading (strong, rising), Weakening (strong, slipping), Improving (weak, rising), Lagging.

**RS leader:** RS rating at the threshold or above and above its own group's median RS. RS rating =
0.4·C/C63 + 0.2·C/C126 + 0.2·C/C189 + 0.2·C/C252, ranked 1–99 across the loaded universe.

**Asymmetry** (in ATR(14)): risk = distance to the nearest support at least 0.5 ATR below the close
(5-day low, 10-day low, 21 EMA, 50-day; stop 0.1 ATR under it). Reward = the name's own 75th-percentile
20-session run-up over the past year, from completed windows only. R:R = reward ÷ risk. Asymmetric = R:R at
the minimum or better, risk within the cap, and not extended above the 21 EMA. **Buy below** = the highest
price at which the same stop and target still give the minimum R:R and the risk cap: the entry to wait for
instead of chasing.

**Does it pay?** Weekly signals on every RS leader: enter at the next open, stop at the logical stop (a gap
through it fills at the open), out at the close after the hold. Split by leading group and R:R bucket, by
year, with Newey-West t on the date-averaged R. The Setup ledger, with its own exits, is the fuller test;
the same two splits are available to it.

**Burst odds** (gamma-Poisson): a burst is a close-to-close move of at least 1 ATR. Bursts arrive as a Poisson
process whose rate has a gamma prior centred on the name's group (63 sessions of weight), so a thin record is shrunk
toward its group and the number of bursts over the next t sessions is negative binomial. Each burst is up with a
probability that has a beta prior from the group, and moves the name's average up or down burst size. The walk is
absorbed at the target or the stop, giving P(target first by a date), the timing (the k-th burst waits Gamma(k, λ)),
and a burst E[R]: target R times its probability, minus the stop's, plus the expected open position. Both levels move
0.58 daily s.d.s closer so intraday touches count (Broadie-Glasserman-Kou). Does it pay? scores these odds against
what happened, next to a plain random walk on the same levels.

**Leadership entropy:** where the RS leaders (RS at the threshold or above) sit across groups each day, against
how all names are spread across the same groups. *Effective leading groups* is exp(entropy) of the leaders' group
shares (Miller-Madow corrected): 3 means leadership behaves like three equal groups. *Concentration* is the relative
entropy of the leaders' shares from the groups' size shares, minus what random spreading alone would give (about
(groups - 1) / 2N for N leaders), so 0 means leaders are spread like the names and anything above means a few groups
hold more than their size. Both are 5-day averages; the percentile ranks today's concentration against the trailing
year only, so it never uses later data. Narrow leadership = the top third of that year, broad = the bottom third.
The question it answers is whether the rule pays more when leadership is narrow: the replay splits the rule's edge
by regime, and the Setup ledger has the same split (and the regime alone) with its own exits.

**Limits:** RS and breadth use the loaded universe, not every US stock. The reward estimate assumes the
name's past run-ups are a guide; it is a target, not a forecast. Group labels come from the industry or
theme map; unmapped names get no group read.
"""


def _ga_burst_panel(S, BS, pick: str, key: str, touch_on: bool, tile, tiles, show) -> None:
    """One name: P(target before stop) by a date, the timing curve, and burst E[R]."""
    import altair as alt
    import streamlit as st
    st.markdown("**Burst odds:** how likely the target comes before the stop, and how long it takes")
    i = len(S["rs"].index) - 1
    j = S["rs"].columns.get_loc(pick)
    risk, rew = float(S["risk_atr"].iat[i, j]), float(S["reward_atr"].iat[i, j])
    prm = ga_burst_params(BS, i, j)
    if prm is None or not (np.isfinite(risk) and np.isfinite(rew)) or risk <= 0 or rew <= 0:
        st.caption("No burst odds: the name needs a clean stop, a reward estimate and at least "
                   f"{max(20, BS['w'] // 2)} sessions of history.")
        return
    last = S["rs"].index[-1]
    c = st.columns([1, 3])
    lo, hi = (last + pd.offsets.BDay(1)).date(), (last + pd.offsets.BDay(GA_TMAX)).date()
    when = c[0].date_input("By date", (last + pd.offsets.BDay(GA_MFE_H)).date(), min_value=lo, max_value=hi,
                           key=f"{key}_bdate")
    hd = int(min(GA_TMAX, max(1, np.busday_count(last.date(), when))))
    tch = ga_touch_shift(prm["sig"], touch_on)
    o = ga_burst_odds(prm, risk, rew, np.arange(1, GA_TMAX + 1), touch=tch)
    tm = ga_burst_timing(o)
    pg, _ = ga_gauss_odds(prm["sig"], risk, rew, hd, touch=tch)
    pt, ps, er = float(o["p_target"][hd - 1]), float(o["p_stop"][hd - 1]), float(o["e_r"][hd - 1])
    n_up = int(math.ceil(o["U"] / o["up_step"]))
    n_dn = int(math.ceil(o["L"] / o["dn_step"]))
    grate = float(BS["g_rate"].iat[i, j])
    tiles([tile("Bursts on record", f"{int(prm['nu'])} up · {int(prm['nd'])} down",
                f"last {BS['w']} sessions, moves of {BS['k']:g}+ ATR"),
           tile("Burst rate (shrunk to group)", f"{prm['rate'] * 21:.1f} a month",
                f"{prm['p_up']:.0%} up · group {grate * 21:.1f} a month"),
           tile(f"Target first by {when:%b %d}", f"{pt:.0%}", f"stop first {ps:.0%} · random walk {pg:.0%}",
                "#4caf7d" if pt > ps else "#ede8d9"),
           tile("Sessions to target", f"{tm['median']:.0f}" if np.isfinite(tm["median"]) else "—",
                (f"middle half {tm['q25']:.0f}-{tm['q75']:.0f}, if reached within {GA_TMAX}"
                 if np.isfinite(tm["median"]) else f"not reached within {GA_TMAX}")),
           tile(f"Burst E[R] by {when:%b %d}", f"{er:+.2f}R", f"target +{rew / risk:.1f}R · stop -1R · open marked",
                "#4caf7d" if er > 0 else "#e05c5c")])
    cur = pd.DataFrame({"t": np.tile(o["t"], 2), "p": np.r_[o["p_target"], o["p_stop"]],
                        "what": ["target first"] * len(o["t"]) + ["stop first"] * len(o["t"])})
    ch = alt.Chart(cur).mark_line(strokeWidth=2).encode(
        x=alt.X("t:Q", title="Sessions from today"), y=alt.Y("p:Q", title="Probability", axis=alt.Axis(format="%"),
                                                              scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("what:N", scale=alt.Scale(domain=["target first", "stop first"], range=["#4caf7d", "#e05c5c"]),
                        title=None),
        tooltip=["t:Q", "what:N", alt.Tooltip("p:Q", format=".1%")])
    rule = alt.Chart(pd.DataFrame({"t": [hd]})).mark_rule(color="#f5a623", strokeDash=[4, 4]).encode(x="t:Q")
    show(ch + rule, 230)
    st.caption(f"Over the last {BS['w']} sessions {pick} had {int(prm['nu'])} up-bursts and {int(prm['nd'])} down "
               f"(close-to-close moves of {BS['k']:g}+ ATR). Shrunk toward its group, that is about "
               f"{prm['rate'] * 21:.1f} bursts a month, {prm['p_up']:.0%} of them up, averaging +{prm['s_up']:.1f} / "
               f"-{prm['s_dn']:.1f} ATR. The target is about {n_up} net up-bursts away and the stop about {n_dn} down-bursts"
               + (" (both moved closer to count intraday touches)." if tch > 0 else ".")
               + " The random-walk figure uses the same levels with ordinary daily moves, for comparison.")


def _ga_burst_calibration_panel(S, BS, key: str, cache, csig, h: int, start_year, tile, tiles, show) -> None:
    """Does it pay? Were the burst odds right, and does burst E[R] sort realized R?"""
    import altair as alt
    import streamlit as st
    st.markdown("---")
    st.markdown(f"**Do the burst odds hold up?** Each weekly RS-leader signal gets the model's P(target before stop "
                f"within {h} sessions), scored against what the highs and lows did.")
    go = st.button("Score the burst odds", key=f"{key}_cal_go")
    if not (go or cache.get(f"{key}_cal_sig") == csig):
        st.caption("Up to 3,000 signals, sampled evenly; about 10-20 seconds.")
        return
    if cache.get(f"{key}_cal_sig") != csig or f"{key}_cal" not in cache:
        with st.spinner("Scoring"):
            cache[f"{key}_cal"] = ga_burst_calibration(S, BS, h=h, start=f"{start_year}-01-01", max_n=3000)
        cache[f"{key}_cal_sig"] = csig
    cal = cache[f"{key}_cal"]
    if cal.empty or len(cal) < 50:
        st.info("Too few signals to score.")
        return
    sc = ga_calibration_scores(cal, models=("p_burst", "p_burst_raw", "p_gauss")).set_index("model")
    b_, g_ = sc.loc["Burst model (gamma-Poisson)"], sc.loc["Random walk (Gaussian closes)"]
    tiles([tile("Signals scored", f"{len(cal):,}", f"{cal['date'].nunique()} weekly dates"),
           tile("Target came first", f"{cal['y'].mean():.0%}", f"stop first {cal['y_stop'].mean():.0%}"),
           tile("Burst model said", f"{b_['mean_p']:.0%}", f"random walk said {g_['mean_p']:.0%}"),
           tile("Brier skill vs base rate", f"{b_['skill']:+.1%}", f"random walk {g_['skill']:+.1%}",
                "#4caf7d" if b_["skill"] > max(g_["skill"], 0) else "#ede8d9")])
    st.dataframe(sc.reset_index(), hide_index=True, width="stretch", column_config={
        "mean_p": st.column_config.NumberColumn("average prediction", format="percent"),
        "brier": st.column_config.NumberColumn("Brier (lower is better)", format="%.4f"),
        "log_loss": st.column_config.NumberColumn("log loss", format="%.4f"),
        "skill": st.column_config.NumberColumn("skill vs base rate", format="percent")})
    rb, rg = ga_reliability(cal, "p_burst"), ga_reliability(cal, "p_gauss")
    if len(rb) and len(rg):
        rel = pd.concat([rb.assign(model="Burst model"), rg.assign(model="Random walk")])
        mx = float(max(rel["predicted"].max(), rel["realized"].max(), 0.05)) * 1.1
        diag = alt.Chart(pd.DataFrame({"x": [0, mx], "y": [0, mx]})).mark_line(color="#7a7060", strokeDash=[4, 4]).encode(
            x="x:Q", y="y:Q")
        pts = alt.Chart(rel).mark_line(point=True).encode(
            x=alt.X("predicted:Q", title="Predicted P(target first)", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, mx])),
            y=alt.Y("realized:Q", title="Realized", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, mx])),
            color=alt.Color("model:N", scale=alt.Scale(domain=["Burst model", "Random walk"], range=["#5b8dee", "#c97d1e"]),
                            title=None),
            tooltip=["model", alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("realized:Q", format=".1%"), "n"])
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Reliability: ten equal-sized bins of the prediction. On the dashed line = the odds were right.")
            show(diag + pts, 280)
        q = pd.qcut(cal["er_burst"].rank(method="first"), 5, labels=["lowest", "2", "3", "4", "highest"])
        er = cal.assign(quintile=q).groupby("quintile", observed=True).agg(
            burst_er=("er_burst", "mean"), realized_r=("r_real", "mean"), target_first=("y", "mean"),
            stop_first=("y_stop", "mean"), n=("y", "size")).reset_index()
        with c2:
            st.caption("Burst E[R] as an expected return: signals sorted into fifths by the model's E[R], "
                       "against the R they realized (target, stop, or marked at the close after the hold).")
            show(alt.Chart(er).mark_bar(color="#5b8dee").encode(
                x=alt.X("quintile:N", title="Burst E[R] fifth", sort=["lowest", "2", "3", "4", "highest"]),
                y=alt.Y("realized_r:Q", title="Realized mean R"),
                tooltip=["quintile", alt.Tooltip("burst_er:Q", format="+.2f"), alt.Tooltip("realized_r:Q", format="+.2f"),
                         alt.Tooltip("target_first:Q", format=".0%"), alt.Tooltip("stop_first:Q", format=".0%"), "n"]), 280)
        st.dataframe(er, hide_index=True, width="stretch", column_config={
            "burst_er": st.column_config.NumberColumn("model E[R]", format="%+.2f"),
            "realized_r": st.column_config.NumberColumn("realized R", format="%+.2f"),
            "target_first": st.column_config.NumberColumn("target first", format="percent"),
            "stop_first": st.column_config.NumberColumn("stop first", format="percent")})
    st.download_button("Download scored signals (CSV)", cal.to_csv(index=False), "burst_calibration.csv", "text/csv",
                       key=f"{key}_dl_cal")
    st.caption("The base rate is computed on these same signals, which flatters it; beating it is a fair bar. A day where "
               "the high and low hit both levels counts as the stop. The burst model ignores moves smaller than a burst, "
               "so names that grind higher without big days read low here; the reliability chart shows how much that costs.")


def ga_render_group_asym(P: Dict[str, pd.DataFrame], groups: Optional[pd.Series] = None, themes: Optional[pd.Series] = None,
                      key: str = "ga", cache: Optional[dict] = None,
                      group_maps: Optional[Dict[str, pd.Series]] = None, state_fn=None) -> Dict[str, Any]:
    """Stocks > Group leaders. P = wide OHLCV panels; groups = ticker -> industry; themes optional
    ticker -> theme (or pass group_maps = {label: ticker -> group} to offer several). cache: a dict
    that survives reruns (st.session_state works). state_fn(label, params) -> ga_state(...) lets the
    host memoize the state so other pages reuse it. Returns ga_kpis() for the host's summary tiles."""
    import altair as alt
    import streamlit as st

    cache = st.session_state if cache is None else cache
    C_TEXT, C_MUTED, C_PANEL, C_AMBER, C_GREEN, C_RED = "#ede8d9", "#7a7060", "#0f0f17", "#f5a623", "#4caf7d", "#e05c5c"

    def tile(label, value, sub="", tone=C_TEXT):
        return ("<div style='background:" + C_PANEL + ";border:1px solid #1f1f2a;border-radius:8px;padding:10px 12px'>"
                "<div style='color:" + C_MUTED + ";font-size:11px;letter-spacing:.05em'>" + label + "</div>"
                "<div style='font-size:20px;font-weight:600;margin:3px 0;color:" + tone + "'>" + value + "</div>"
                "<div style='color:" + C_MUTED + ";font-size:11px'>" + sub + "</div></div>")

    def tiles(items):
        cols = st.columns(len(items))
        for col, html in zip(cols, items):
            col.markdown(html, unsafe_allow_html=True)

    def show(ch, h=300):
        st.altair_chart(ch.properties(height=h).configure(background="transparent").configure_axis(
            labelColor=C_TEXT, titleColor=C_MUTED, gridColor="#1f1f2a", domainColor="#2a2a35").configure_legend(
            labelColor=C_TEXT, titleColor=C_MUTED).configure_view(stroke=None), width="stretch")

    # controls
    if group_maps is None:
        group_maps = {"Industry": groups}
        if themes is not None:
            group_maps["Theme"] = themes
    c = st.columns([1.4, 1, 1, 1, 1, 1, 1])
    by = c[0].selectbox("Group by", list(group_maps), key=f"{key}_by")
    min_group = c[1].number_input("Min members", 2, 20, GA_MIN_GROUP, key=f"{key}_ming")
    top_pct = c[2].slider("Leading = top %", 5, 50, int(GA_TOP_PCT * 100), 5, key=f"{key}_top") / 100
    rs_min = c[3].slider("RS at least", 50, 95, GA_RS_MIN, 5, key=f"{key}_rs")
    rr_min = c[4].number_input("R:R at least", 1.0, 10.0, GA_RR_MIN, 0.5, key=f"{key}_rr")
    max_risk = c[5].number_input("Max risk (ATR)", 0.5, 4.0, GA_MAX_RISK_ATR, 0.25, key=f"{key}_risk")
    ext_max = c[6].number_input("Extended above (ATR)", 1.0, 8.0, GA_EXT_MAX, 0.5, key=f"{key}_ext")
    cap = st.toggle("Cap reward at the 52-week high (overhead supply)", False, key=f"{key}_cap",
                    help="Off by default: RS names basing just under their highs are the breakout candidates, "
                         "and capping reward at the high would score them as poor R:R.")
    gmap = group_maps[by]
    params = {"min_group": int(min_group), "top_pct": top_pct, "rs_min": float(rs_min), "rr_min": float(rr_min),
              "max_risk": float(max_risk), "ext_max": float(ext_max), "cap_overhead": bool(cap)}
    sig = (id(P["close"]), P["close"].shape, str(P["close"].index[-1]), by) + tuple(sorted(params.items()))
    if cache.get(f"{key}_sig") != sig or f"{key}_state" not in cache:
        with st.spinner("Scoring groups and setups"):
            cache[f"{key}_state"] = (state_fn(by, params) if state_fn is not None else ga_state(P, gmap, **params))
        cache[f"{key}_sig"] = sig
        cache.pop(f"{key}_ev", None)
        cache.pop(f"{key}_ev_sig", None)
    S = cache[f"{key}_state"]
    k = ga_kpis(S)
    gt = ga_group_table(S)
    nt_all = ga_name_table(S, only_leading=False)
    nt = nt_all[nt_all["lead_group"]] if len(nt_all) else nt_all
    if gt.empty:
        st.warning("No group has enough members with a full year of history. Lower the minimum members or "
                   "load more history.")
        return k
    tiles([tile("Groups ranked", str(k["groups"]), f"as of {pd.Timestamp(k['date']).date()}"),
           tile("Leading groups", str(k["leading_groups"]), ", ".join(k["top_groups"][:3])),
           tile("RS leaders in them", str(k["leaders_in_leading"]), f"RS {rs_min}+ and above their group"),
           tile("Asymmetric now", str(k["asymmetric"]), f"R:R {rr_min:g}+ · risk ≤ {max_risk:g} ATR",
                C_GREEN if k["asymmetric"] else C_TEXT),
           tile("Extended (don't chase)", str(k["extended"]), f"> {ext_max:g} ATR over the 21 EMA",
                C_RED if k["extended"] else C_TEXT)])
    if k["asymmetric"] == 0 and k["leaders_in_leading"]:
        st.caption("No asymmetric spot in the leading groups today: the leaders are either extended or their "
                   "nearest clean stop is too far. The buy-below column shows where each would qualify.")

    with st.expander("Burst odds settings"):
        bc = st.columns(3)
        bk = bc[0].slider("Burst = a close-to-close move of at least (ATR)", 0.5, 2.5, GA_BURST_K, 0.25, key=f"{key}_bk")
        bw = bc[1].select_slider("Burst history (sessions)", [63, 126, 252], GA_BURST_W, key=f"{key}_bw")
        btouch = bc[2].toggle("Count intraday touches (barrier correction)", True, key=f"{key}_btouch",
                              help="The model steps from close to close, but a stop or target is hit by the day's low or "
                                   "high. The Broadie-Glasserman-Kou correction moves both levels 0.58 daily s.d.s closer, "
                                   "which turns a close model into a touch model. On by default.")
    bsig = sig + (float(bk), int(bw))
    if cache.get(f"{key}_Bsig") != bsig or f"{key}_B" not in cache:
        cache[f"{key}_B"] = ga_burst_state(S["P"], S["atr"], S["groups"], k=float(bk), w=int(bw))
        cache[f"{key}_Bsig"] = bsig
        cache.pop(f"{key}_cal", None)
    BS = cache[f"{key}_B"]

    t1, t2, t3, t4, t5 = st.tabs(["Groups", "Setups", "One name", "Does it pay?", "Leadership entropy"])

    with t1:
        mp = gt.assign(level=S["G"]["rank"].iloc[-1].reindex(gt["group"]).values,
                       change=S["G"]["mom"].iloc[-1].reindex(gt["group"]).values)
        mp["label"] = np.where(mp["rank"] <= 6, mp["group"].str.slice(0, 28), "")
        mp["right"] = mp["level"] > 0.7
        base = alt.Chart(mp).encode(
            x=alt.X("level:Q", title="Group RS rank (percentile across groups)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("change:Q", title=f"Change in rank, {GA_MOM_N} sessions"))
        pts = base.mark_circle(opacity=0.85, stroke="#09090e").encode(
            size=alt.Size("rs_leaders:Q", title="RS leaders", scale=alt.Scale(range=[30, 900]),
                          legend=alt.Legend(symbolFillColor="#7a7060", symbolStrokeColor="#7a7060")),
            color=alt.Color("quadrant:N", scale=alt.Scale(domain=GA_QUADS, range=[GA_QUAD_COLOR[q] for q in GA_QUADS]),
                            title=None),
            tooltip=["group", "rank", alt.Tooltip("strength:Q", format=".0f"), alt.Tooltip("median_rs:Q", format=".0f"),
                     alt.Tooltip("rank_change:Q", format="+.2f"), alt.Tooltip("breadth:Q", format=".0%"),
                     alt.Tooltip("depth:Q", format=".0%"), "members", "rs_leaders", "asymmetric", "leaders"])
        lab = (base.transform_filter("datum.right").mark_text(align="right", dx=-12, dy=-10, fontSize=11, color=C_TEXT)
               .encode(text="label:N")
               + base.transform_filter("!datum.right").mark_text(align="left", dx=10, dy=-10, fontSize=11, color=C_TEXT)
               .encode(text="label:N"))
        rule_x = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(color="#2a2a35").encode(x="x:Q")
        rule_y = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#2a2a35").encode(y="y:Q")
        show(rule_x + rule_y + pts + lab, 420)
        st.dataframe(gt[["rank", "group", "leading", "strength", "median_rs", "rank_change", "breadth", "depth",
                         "members", "rs_leaders", "asymmetric", "quadrant", "asymmetric_names", "leaders"]],
                     hide_index=True, width="stretch", column_config={
                         "strength": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
                         "median_rs": st.column_config.NumberColumn("median RS", format="%.0f"),
                         "rank_change": st.column_config.NumberColumn(f"Δ rank {GA_MOM_N}d", format="%+.2f"),
                         "breadth": st.column_config.NumberColumn("% > 50d", format="percent"),
                         "depth": st.column_config.NumberColumn("% RS 80+", format="percent"),
                         "asymmetric_names": "asymmetric now", "leaders": "RS leaders"})
        st.download_button("Download groups (CSV)", gt.to_csv(index=False), "group_strength.csv", "text/csv",
                           key=f"{key}_dl_g")

    with t2:
        scope = st.radio("Show", ["Leading groups only", "All RS leaders"], horizontal=True, key=f"{key}_scope")
        view = nt if scope.startswith("Leading") else nt_all
        stat = st.multiselect("Status", GA_STATUS, default=GA_STATUS[:3], key=f"{key}_stat")
        view = view[view["status"].isin(stat)] if len(view) else view
        if view.empty:
            st.info("No RS leaders match.")
        else:
            bt = ga_burst_table(S, BS, view["ticker"].head(200).tolist(), GA_MFE_H, btouch)
            view = view.merge(bt[[c_ for c_ in ("ticker", "p_target", "burst_er", "days_median") if c_ in bt]],
                              on="ticker", how="left")
            st.dataframe(view[["ticker", "status", "group", "group_rank", "rs", "rs_vs_group", "close", "buy_below",
                               "to_buy_below", "stop", "stop_kind", "risk_atr", "risk_pct", "target", "rr", "p_target",
                               "burst_er", "days_median", "ext_atr", "atr_pct"]], hide_index=True, width="stretch", column_config={
                "p_target": st.column_config.NumberColumn(f"P(target first, {GA_MFE_H}d)", format="percent"),
                "burst_er": st.column_config.NumberColumn(f"burst E[R] {GA_MFE_H}d", format="%+.2f"),
                "days_median": st.column_config.NumberColumn("days to target (median)", format="%.0f"),
                "status": st.column_config.TextColumn(), "group_rank": st.column_config.NumberColumn("group #"),
                "rs": st.column_config.NumberColumn("RS", format="%.0f"),
                "rs_vs_group": st.column_config.NumberColumn("RS vs group", format="%+.0f"),
                "close": st.column_config.NumberColumn(format="%.2f"),
                "buy_below": st.column_config.NumberColumn("buy below", format="%.2f"),
                "to_buy_below": st.column_config.NumberColumn("to buy-below", format="percent"),
                "stop": st.column_config.NumberColumn(format="%.2f"), "stop_kind": "stop at",
                "risk_atr": st.column_config.NumberColumn("risk (ATR)", format="%.2f"),
                "risk_pct": st.column_config.NumberColumn("risk %", format="percent"),
                "target": st.column_config.NumberColumn(format="%.2f"),
                "rr": st.column_config.NumberColumn("R:R", format="%.1f"),
                "ext_atr": st.column_config.NumberColumn("over 21 EMA (ATR)", format="%+.1f"),
                "atr_pct": st.column_config.NumberColumn("ATR %", format="percent")})
            st.download_button("Download setups (CSV)", view.to_csv(index=False), "group_asym_setups.csv", "text/csv",
                               key=f"{key}_dl_s")
            st.download_button("Watchlist: asymmetric now", "\n".join(view.loc[view["status"] == "Asymmetric now",
                               "ticker"]), "asymmetric_now.txt", "text/plain", key=f"{key}_dl_w")
        st.caption("Asymmetric now: R:R and risk inside the limits at today's close. Wait for pullback: a leader in a "
                   "leading group whose R:R is too thin at today's price; buy below is where it would qualify with the "
                   "same stop and target. Extended: too far above the 21 EMA; the stop is far and the target close. "
                   f"P(target first) and burst E[R] come from the burst model over {GA_MFE_H} sessions (One name has the "
                   "full curve; Does it pay? checks whether these odds have been right).")

    with t3:
        pool = nt_all["ticker"].tolist() if len(nt_all) else list(S["rs"].columns)
        pick = st.selectbox("Name", pool, key=f"{key}_pick")
        d = S["rs"].index[-1]
        cl = S["P"]["close"][pick].iloc[-160:]
        lines = {"close": cl, "21 EMA": ga_ema(S["P"]["close"][[pick]], 21)[pick].iloc[-160:]}
        df = pd.DataFrame(lines).rename_axis("date").reset_index().melt("date", var_name="series", value_name="px").dropna()
        lv = []
        for nm, col in (("stop", "stop"), ("buy below", "buy_below"), ("target", "target")):
            v = S[col].at[d, pick]
            if np.isfinite(v):
                lv.append({"level": nm, "px": float(v)})
        line = alt.Chart(df).mark_line().encode(
            x=alt.X("date:T", title=None), y=alt.Y("px:Q", title="Price", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", scale=alt.Scale(domain=["close", "21 EMA"], range=[C_TEXT, "#5b8dee"]), title=None))
        layers = line
        lv_color = {"stop": C_RED, "buy below": C_AMBER, "target": C_GREEN}
        x_end = df["date"].min()
        for item in lv:
            one = pd.DataFrame([{**item, "date": x_end, "label": f"{item['level']} {item['px']:.2f}"}])
            col = lv_color[item["level"]]
            layers = layers + alt.Chart(one).mark_rule(strokeDash=[5, 4], size=1.5, color=col).encode(
                y="px:Q", tooltip=["level", alt.Tooltip("px:Q", format=".2f")])
            layers = layers + alt.Chart(one).mark_text(align="left", dx=4, dy=-7, fontSize=11, color=col).encode(
                x="date:T", y="px:Q", text="label:N")
        show(layers, 320)
        row = nt_all[nt_all["ticker"] == pick]
        grp = S["groups"].get(pick, "—")
        if len(row):
            r = row.iloc[0]
            st.markdown(
                f"**{pick}** · {grp} (group #{int(r['group_rank']) if pd.notna(r['group_rank']) else '—'}, "
                f"{'leading' if r['lead_group'] else 'not leading'}) · RS {r['rs']:.0f} ({r['rs_vs_group']:+.0f} vs group) · "
                f"**{r['status']}**. Stop {r['stop']:.2f} at the {r['stop_kind']} ({r['risk_atr']:.2f} ATR, "
                f"{r['risk_pct']:.1%}); target {r['target']:.2f} ({r['reward_atr']:.1f} ATR); R:R {r['rr']:.1f}; "
                f"{r['ext_atr']:+.1f} ATR over the 21 EMA."
                + (f" Qualifies at or below {r['buy_below']:.2f} ({r['to_buy_below']:+.1%})." if np.isfinite(r['buy_below']) else ""))
        else:
            st.caption(f"{pick} is not an RS leader today (RS {S['rs'].at[d, pick]:.0f}).")
        _ga_burst_panel(S, BS, pick, key, btouch, tile, tiles, show)
        gs = S["G"]["score"][grp].dropna().iloc[-250:] if grp in S["G"]["score"] else pd.Series(dtype=float)
        if len(gs):
            gdf = pd.DataFrame({"date": gs.index, "strength": gs.to_numpy()})
            st.caption(f"{grp}: group strength, last 250 sessions (0-100; the dashed line marks the leading cutoff "
                       f"today, {S['G']['score'].iloc[-1].quantile(1 - S['top_pct']):.0f})")
            cut = float(S["G"]["score"].iloc[-1].quantile(1 - S["top_pct"]))
            show(alt.Chart(gdf).mark_line(color="#5b8dee", strokeWidth=2).encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %y", labelOverlap=True)),
                y=alt.Y("strength:Q", title="Strength", scale=alt.Scale(domain=[0, 100])),
                tooltip=["date:T", alt.Tooltip("strength:Q", format=".0f")])
                + alt.Chart(pd.DataFrame({"y": [cut]})).mark_rule(strokeDash=[4, 4], color=C_MUTED).encode(y="y:Q"), 180)

    with t4:
        c = st.columns([1, 1, 2])
        h = c[0].slider("Hold (sessions)", 5, 40, 20, 5, key=f"{key}_h")
        yrs = sorted(S["rs"].index.year.unique())
        start_year = c[1].selectbox("From year", yrs, index=0, key=f"{key}_y0")
        if c[2].button("Replay weekly signals", key=f"{key}_run") or cache.get(f"{key}_ev_sig") == (sig, h, start_year):
            if cache.get(f"{key}_ev_sig") != (sig, h, start_year) or f"{key}_ev" not in cache:
                with st.spinner("Replaying"):
                    cache[f"{key}_ev"] = ga_event_study(S, h=h, start=f"{start_year}-01-01")
                cache[f"{key}_ev_sig"] = (sig, h, start_year)
            ev = cache[f"{key}_ev"]
            if ev.empty:
                st.info("No signals in the window.")
            else:
                es = ga_edge_summary(ev, h)
                tiles([tile("RS-leader trades", f"{len(ev):,}", f"{ev['date'].nunique()} weekly dates"),
                       tile("The rule's cell", f"{es['rule_mean_R']:+.2f}R", f"{es['rule_trades']:,} trades: leading group, R:R 3+"),
                       tile("Every other leader", f"{es['rest_mean_R']:+.2f}R", f"{es['rest_trades']:,} trades"),
                       tile("Rule minus rest", f"{es['diff_mean']:+.2f}R", f"Newey-West t {es['diff_t']:+.1f} on "
                            f"{es['diff_dates']} dates", C_GREEN if (np.isfinite(es['diff_t']) and es['diff_t'] > 2) else C_TEXT)])
                fmt = {"mean_R": st.column_config.NumberColumn("mean R", format="%+.2f"),
                       "median_R": st.column_config.NumberColumn("median R", format="%+.2f"),
                       "win": st.column_config.NumberColumn(format="percent"),
                       "stopped": st.column_config.NumberColumn("stopped out", format="percent"),
                       "mean_mfe_R": st.column_config.NumberColumn("mean MFE (R)", format="%+.2f"),
                       "nw_t": st.column_config.NumberColumn("NW t", format="%+.1f")}
                st.markdown("**Group × R:R at the signal**")
                st.dataframe(ga_cells(ev, ("group", "rr_bucket"), h), hide_index=True, width="stretch", column_config=fmt)
                st.markdown("**By year** (the rule's cell vs the rest)")
                ev2 = ev.assign(cell=np.where(ev["lead_group"] & (ev["rr_bucket"] == "R:R 3+"), "Rule: leading + R:R 3+",
                                              "Other RS leaders"))
                st.dataframe(ga_cells(ev2, ("year", "cell"), h), hide_index=True, width="stretch", column_config=fmt)
                cum = ev2.groupby(["date", "cell"])["R"].mean().unstack().fillna(0).cumsum().reset_index().melt(
                    "date", var_name="cell", value_name="cumR")
                show(alt.Chart(cum).mark_line().encode(
                    x=alt.X("date:T", title=None), y=alt.Y("cumR:Q", title="Cumulative mean R per weekly date"),
                    color=alt.Color("cell:N", scale=alt.Scale(range=[C_GREEN, "#7a7060"]), title=None)), 260)
                st.download_button("Download trades (CSV)", ev.to_csv(index=False), "group_asym_trades.csv", "text/csv",
                                   key=f"{key}_dl_ev")
                st.caption(f"Each weekly date, every liquid RS leader: entry at the next open, stop at its logical stop "
                           f"(a gap through it fills at the open), out at the close after {h} sessions. Weekly signals "
                           f"overlap when the hold is longer than a week, so the t-stat uses Newey-West lags. Group and "
                           f"R:R are read at the signal date with data through that day only.")
        else:
            st.caption("Press the button to replay. About a second per year of history at 1,800 names.")
        _ga_burst_calibration_panel(S, BS, key, cache, (bsig, h, start_year), h, start_year, tile, tiles, show)

    with t5:
        _ga_entropy_panel(S, key, cache, sig, h, start_year, tile, tiles, show)

    with st.expander("How this works"):
        st.markdown(GA_GUIDE)
    return k


def _ga_entropy_panel(S: Dict[str, Any], key: str, cache, sig, h: int, start_year: int, tile, tiles, show) -> None:
    """Group leaders > Leadership entropy: today's reading, its history, which groups hold the leaders, and whether
    the rule's edge depends on how concentrated leadership is."""
    import altair as alt
    import streamlit as st
    C_TEXT, C_MUTED, C_AMBER, C_GREEN, C_RED, C_BLUE = "#ede8d9", "#7a7060", "#f5a623", "#4caf7d", "#e05c5c", "#5b8dee"
    ent = ga_entropy_cached(S)
    N = ent["N"].dropna()
    if N.empty:
        st.info(f"Fewer than {GA_ENT_MIN_LEADERS} RS leaders on every date. Lower 'RS at least' to read leadership.")
        return
    d = N.index[-1]
    eff, effn, conc, pc = (float(ent[k_].loc[d]) for k_ in ("eff_s", "eff_names", "conc_s", "pct"))
    reg = ga_entropy_regime(pd.Series([pc])).iloc[0]
    T = ga_entropy_table(ent)
    top3, top3_names = float(T["share_leaders"].head(3).sum()), float(T["share_names"].head(3).sum())
    tone = C_AMBER if reg == GA_ENT_REGIMES[0] else (C_BLUE if reg == GA_ENT_REGIMES[2] else C_TEXT)
    pct_txt = (f"concentration in the {pc * 100:.0f}th percentile of its last year" if np.isfinite(pc)
               else "under a year of history for the percentile")
    tiles([tile("Effective leading groups", f"{eff:.1f}", f"{effn:.1f} if leaders were spread like the names"),
           tile("Leadership", reg if reg != "n/a" else "—", pct_txt, tone),
           tile("RS leaders", f"{int(N.loc[d])}", f"RS {ent['rs_min']:g}+ in {int(ent['groups_with'].loc[d])} of "
                f"{int(ent['groups'].loc[d])} groups"),
           tile("Top 3 groups hold", f"{top3:.0%}", f"of the leaders, vs {top3_names:.0%} of the names"),
           tile("Concentration", f"{conc:+.3f}", "nats above a random spread; 0 = spread like the names")])
    span = N.index[-min(len(N), 756):]
    hist = pd.DataFrame({"date": span, "Effective leading groups": ent["eff_s"].reindex(span).to_numpy(),
                         "If leaders were spread like the names": ent["eff_names"].reindex(span).to_numpy()})
    hl = hist.melt("date", var_name="series", value_name="groups").dropna()
    c1, c2 = st.columns(2)
    with c1:
        show(alt.Chart(hl).mark_line(strokeWidth=1.6).encode(
            x=alt.X("date:T", title=None), y=alt.Y("groups:Q", title="Effective number of groups"),
            color=alt.Color("series:N", scale=alt.Scale(range=[C_AMBER, C_MUTED]), title=None,
                            legend=alt.Legend(orient="top", labelLimit=320)),
            tooltip=[alt.Tooltip("date:T"), "series", alt.Tooltip("groups:Q", format=".1f")]).properties(
            title="How many groups the leadership behaves like (5-day average)"), 280)
    with c2:
        pp = pd.DataFrame({"date": span, "pct": ent["pct"].reindex(span).to_numpy()}).dropna()
        band = alt.Chart(pd.DataFrame({"y": [GA_ENT_BROAD, GA_ENT_NARROW]})).mark_rule(color=C_MUTED, strokeDash=[4, 3]).encode(y="y:Q")
        area = alt.Chart(pp).mark_area(color=C_AMBER, opacity=0.35, line={"color": C_AMBER}).encode(
            x=alt.X("date:T", title=None), y=alt.Y("pct:Q", title="Percentile of its trailing year", axis=alt.Axis(format="%"),
                                                  scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("pct:Q", format=".0%")])
        show(alt.layer(area, band).properties(
            title="Concentration percentile (narrow above the top line, broad below)"), 280)
    st.markdown(f"**Where the leaders sit** ({pd.Timestamp(T.attrs.get('date', d)).date()}): groups with the most "
                "leaders first; *over-represented* is the group's share of leaders over its share of names.")
    NC = st.column_config.NumberColumn
    st.dataframe(T.head(25), hide_index=True, width="stretch", height=min(560, 40 + 35 * min(len(T), 25)), column_config={
        "group": st.column_config.TextColumn(width="medium"), "leaders": NC(format="%d"), "names": NC(format="%d"),
        "share_leaders": NC("share of leaders", format="percent"), "share_names": NC("share of names", format="percent"),
        "over": NC("over-represented", format="%.1fx"), "contrib": NC("part of the concentration (nats)", format="%+.3f")})
    st.markdown("**Does the rule pay more when leadership is narrow?** The rule's weekly edge (leading group and "
                "R:R 3+, minus every other RS leader) split by the leadership regime on the signal date.")
    evk = (sig, h, start_year)
    ev = cache[f"{key}_ev"] if cache.get(f"{key}_ev_sig") == evk and f"{key}_ev" in cache else None
    if ev is None:
        if st.button("Replay weekly signals", key=f"{key}_run_ent"):
            with st.spinner("Replaying"):
                ev = ga_event_study(S, h=h, start=f"{start_year}-01-01")
            cache[f"{key}_ev"], cache[f"{key}_ev_sig"] = ev, evk
        else:
            st.caption(f"Uses the same replay as Does it pay? ({h}-session hold, from {start_year}). Press the button, "
                       "or run it there.")
    if ev is not None:
        if ev.empty:
            st.info("No signals in the window.")
            return
        tab, gap = ga_entropy_edge(ev, ent, h)
        tn = tab.set_index("regime")
        row = lambda r_: tn.loc[r_] if r_ in tn.index else None
        items = []
        for r_ in GA_ENT_REGIMES:
            x = row(r_)
            if x is None or not np.isfinite(_n(x["diff"], np.nan)):
                items.append(tile(r_, "—", "too few dates"))
                continue
            items.append(tile(r_, f"{x['diff']:+.2f}R", f"rule minus rest · NW t {x['t']:+.1f} · {int(x['dates'])} dates",
                              C_GREEN if _n(x["t"], 0) > 2 else (C_RED if _n(x["t"], 0) < -2 else C_TEXT)))
        items.append(tile("Narrow minus broad", f"{gap.get('gap', np.nan):+.2f}R" if np.isfinite(gap.get("gap", np.nan)) else "—",
                          f"t {gap.get('gap_t', np.nan):+.1f}" if np.isfinite(gap.get("gap_t", np.nan)) else "",
                          C_GREEN if _n(gap.get("gap_t"), 0) > 2 else C_TEXT))
        tiles(items)
        st.dataframe(tab, hide_index=True, width="stretch", column_config={
            "dates": NC("weekly dates", format="%d"), "rule_trades": NC("rule trades", format="%d"),
            "rule_R": NC("rule mean R", format="%+.2f"), "rest_R": NC("other leaders mean R", format="%+.2f"),
            "diff": NC("rule minus rest", format="%+.2f"), "t": NC("NW t", format="%+.1f")})
        st.caption("A t above 2 in the narrow row and a positive narrow-minus-broad gap would say the rule earns its keep "
                   "mostly when a few groups lead. The regime is read on the signal date from the trailing year only. "
                   "Each regime holds about a third of the dates, so the t's are wider than the full-sample one. The "
                   "Setup ledger tests the same question with its own exits (split: Group leaders rule x leadership), "
                   "and the Simulation tab can use the concentration as an indicator.")


def render_group_leaders(cfg, ab) -> None:
    if ab is None:
        warnbox("Group leaders needs the universe panel. Load at least 10 names.")
        return
    maps = ga_lab_maps(cfg)
    k = ga_render_group_asym(ab["P"], key="ga", group_maps=maps,
                             state_fn=lambda label, params: ga_lab_state(cfg, ab, label, params))
    if k:
        st.session_state["ga_last"] = {kk: k[kk] for kk in ("leading_groups", "leaders_in_leading", "asymmetric",
                                                             "extended", "top_groups", "groups")}
