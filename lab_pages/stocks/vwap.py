"""Stocks > VWAP tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    AW_EV_GAP, AW_EV_LB, AW_EV_VOL, AW_HOLD_MAX, AW_PINCH, AW_RECENT, AW_RECLAIM_AGE, AW_SETUPS, AW_STOP_ATR,
    AW_TOUCH, C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED, C_TEXT, _alt, _n, _su_when, aw_block, aw_breadth,
    aw_ledger_read, kpi_html, kpi_row, lab_cloud, note, sec, show_chart, show_df, warnbox,
)


AW_SHORT = {"reclaim": "reclaim", "pull_lo": "pullback to the low's line", "pull_ev": "pullback to the gap's line", "pinch": "pinch"}


AW_LINE_LAB = {"hi": "AVWAP: 52-week high", "lo": "AVWAP: 63-day low", "ev": "AVWAP: gap-up day"}


def aw_chart_frame(Q: Dict[str, pd.DataFrame], tp: pd.DataFrame, A: Dict[str, Any], sym: str,
                   look: int = 252) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Price and the three lines as a chart draws them: each one anchored at today's anchor and run forward from it
    (the ledger reads them point-in-time). Also each anchor's date."""
    c, v = Q["close"][sym], Q["volume"][sym].fillna(0.0)
    p = tp[sym]
    n = len(c)
    out = pd.DataFrame({"date": c.index, "close": c.to_numpy(float)})
    anchors = {}
    for k_, lab_ in AW_LINE_LAB.items():
        g_ = _n(A[f"age_{k_}"][sym].iloc[-1], np.nan)
        if not np.isfinite(g_) or (k_ == "ev" and g_ > AW_EV_LB):
            out[lab_] = np.nan
            continue
        a_ = n - 1 - int(g_)
        pv_, v_ = (p * v).to_numpy(float), v.to_numpy(float)
        ok = np.isfinite(pv_) & (v_ > 0)
        cpv, cv = np.cumsum(np.where(ok, pv_, 0.0)), np.cumsum(np.where(ok, v_, 0.0))
        b_pv, b_v = (cpv[a_ - 1], cv[a_ - 1]) if a_ > 0 else (0.0, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            line = (cpv - b_pv) / (cv - b_v)
        line[:a_] = np.nan
        out[lab_] = line
        anchors[lab_] = c.index[a_]
    sig = {k_: A["S"][k_][sym] for k_ in AW_SETUPS}
    for k_, s_ in sig.items():
        out[f"sig_{k_}"] = s_.to_numpy(bool)
    return out.iloc[-look:].reset_index(drop=True), anchors


AW_GUIDE = f"""
**Where it comes from.** Brian Shannon's anchored VWAP (*Maximum Trading Gains with Anchored VWAP*, 2023). A VWAP
started at a meaningful bar is the average price paid by everyone who has bought since. When price is over it, that
whole group is in profit and calm; under it, they are losing and many will sell to get out even. So the line works
as support or resistance, and a cross of it changes who is in control. Shannon pairs it with stage analysis: lines
sloping up under price in Stage 2, price stuck under a falling line from the high in Stage 4.

**The three lines.** Each is anchored point-in-time, from data up to that day, so the Setup ledger can test them:
- *From the 52-week high*: the last session that set a 52-week high. In a pullback or a base, its buyers are the
  supply overhead.
- *From the 63-day low*: the last session that set a 63-day low. In an uptrend that is the swing low under the move,
  and its line is where the average buyer since the low breaks even.
- *From a gap-up day*: the last open {AW_EV_GAP:.0%}+ over the prior close on {AW_EV_VOL:g}x+ the 50-day volume and an
  up close, within {AW_EV_LB} sessions (an earnings or news day: the episodic pivot's anchor).

**The state.** ABOVE BOTH: over the lines from the high and the low (no trapped buyers above). BETWEEN: over one,
under the other, usually under the high's line in a base or pullback. BELOW BOTH: everyone since the high and the
low is losing.

**The setups (Setup ledger family VWAP).**
- *Reclaim*: the first close over the line from the high, with the high at least {AW_RECLAIM_AGE} sessions old and the
  close over the 50-day. The supply since the high has been absorbed.
- *Pullback to the low's line*: in an uptrend (rising 50-day, over the 200-day, within 25% of the high), the low comes
  within {AW_TOUCH} ATR of the line from the swing low (or through it) and the close is back over it, in the top half
  of the day's range and no more than {AW_HOLD_MAX} ATR above the line (so the stop is near).
- *Pullback to the gap's line*: the same test of the line from a gap-up day, at least 3 sessions after it, with the
  close still over the gap day's low.
- *Pinch*: after a decline (the high came before the low), the lines from the high and the low come within
  {AW_PINCH:g} ATR of each other, and price closes over both for the first time. Shannon's AVWAP "pinch".
- *Close over the high's line, no filters*: the reference, like the MACD family's raw crosses.
- Stops: the line the setup leaned on, less {AW_STOP_ATR} ATR. Exits seed to a trailing stop.

**What the lab adds.** Every setup in the ledger carries its AVWAP state and its distance from the high's line, so any
family (MACD, 8-week, Zanger...) can be split by them (split list: "AVWAP state" and "Close vs the AVWAP from the
high"). The table at the end of this page does that for you once the ledger is built.

**Limits.** Daily bars only: Shannon times entries on intraday charts against the session's VWAP. Each day's price is
that day's VWAP on Massive and demo bars, the typical price on Yahoo bars. The anchors are rules standing in for
anchors he picks by eye (a specific earnings day, an IPO, a major low), so the lines can differ from a hand-drawn
chart's.
"""


AW_PRESETS = {"all": "Everything", "setup": f"A VWAP setup in the last {AW_RECENT} sessions", "above": "Above both lines",
              "between": "Between the lines", "below": "Below both lines",
              "pinch": f"Pinched (lines within {AW_PINCH:g} ATR, high before low)", "event": "Gap-up anchor live"}


def aw_preset_mask(T: pd.DataFrame, k: str) -> pd.Series:
    if k == "setup":
        return T["vw_setup_key"].fillna("").astype(str) != ""
    if k in ("above", "between", "below"):
        return T["vw_state"] == {"above": "ABOVE BOTH", "between": "BETWEEN", "below": "BELOW BOTH"}[k]
    if k == "pinch":
        return (T["vw_pinch_w"] <= AW_PINCH) & (T["vw_age_hi"] > T["vw_age_lo"])
    if k == "event":
        return T["vw_ev"].notna()
    return pd.Series(True, index=T.index)


def render_aw(cfg, ab: Optional[Dict[str, Any]]) -> None:
    ss = st.session_state
    P_ = st.column_config.NumberColumn
    sec("Anchored VWAP: who is in profit since the high, the low and the last gap (Shannon)")
    if ab is None:
        warnbox("Needs the universe's daily bars (at least 10 names).")
        return
    B = aw_block(ab)
    A, Q, snap = B["A"], B["Q"], B["snap"].copy()
    snap = snap[~snap.index.isin(list(cfg.get("refuse") or []))]
    snap["close"] = Q["close"].iloc[-1].reindex(snap.index)
    snap = snap[snap["vw_state"] != ""]
    if snap.empty:
        warnbox("No name has the history the lines need (a 52-week high and a 63-day low in the loaded bars).")
        return
    vwc = float(ab.get("vwap_cov", 0.0))
    st_cnt = snap["vw_state"].value_counts()
    fresh = snap["vw_setup_key"].fillna("").astype(str) != ""
    kpi_row([kpi_html("Above both", int(st_cnt.get("ABOVE BOTH", 0)), f"{st_cnt.get('ABOVE BOTH', 0) / len(snap):.0%} of {len(snap)} names", "good"),
             kpi_html("Between", int(st_cnt.get("BETWEEN", 0)), "usually under the high's line: supply overhead", "warn"),
             kpi_html("Below both", int(st_cnt.get("BELOW BOTH", 0)), "buyers since the high and the low are losing", "bad"),
             kpi_html("Setups today", int((snap["vw_setup_age"] == 0).sum()), "reclaims, pullbacks that held, pinches"),
             kpi_html(f"Setups in {AW_RECENT} sessions", int(fresh.sum()), "the Brief's VWAP scan reads these"),
             kpi_html("Bar prices", f"{vwc:.0%} VWAP", "the rest use (H+L+C)/3 (Yahoo bars)", "" if vwc >= 0.9 else "warn")])
    Bd = aw_breadth(A).iloc[-504:]
    if len(Bd):
        g = Bd[["above_hi", "above_both", "below_both"]].reset_index()
        g = g.rename(columns={g.columns[0]: "date"}).melt("date", var_name="read", value_name="share")
        g["read"] = g["read"].map({"above_hi": "over the AVWAP from its 52-week high", "above_both": "above both lines",
                                   "below_both": "below both lines"})
        show_chart(_alt(alt.Chart(g).mark_line(strokeWidth=1.5).encode(
            x=alt.X("date:T", title=None), y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("read:N", scale=alt.Scale(range=[C_ACCENT, C_GREEN, C_RED]), legend=alt.Legend(orient="top", title=None, labelLimit=320)),
            tooltip=[alt.Tooltip("date:T"), "read", alt.Tooltip("share:Q", format=".0%")]).properties(
            title="Your list's breadth on its anchored VWAPs, last two years"), 220))
        note("A breadth read: how much of the list has cleared the supply since its own high. A rising share over the "
             "high's line is the market absorbing overhead supply; a falling one, rallies running into trapped buyers.")
    counts = {k_: int(aw_preset_mask(snap, k_).sum()) for k_ in AW_PRESETS}
    pre = st.radio("Show", list(AW_PRESETS), horizontal=True, key="aw_preset", format_func=lambda k_: f"{AW_PRESETS[k_]} ({counts[k_]})")
    view = snap[aw_preset_mask(snap, pre).fillna(False).astype(bool)]
    if view.empty:
        note("No names match.")
    else:
        c = st.columns([1, 1])
        with c[0]:
            d = view.reset_index().rename(columns={"index": "ticker"})
            d["group"] = np.where(d["vw_setup_key"] != "", d["vw_setup_key"].map(AW_SHORT).fillna(""), d["vw_state"].str.lower())
            pts = alt.Chart(d, title="Close vs the AVWAP from the high (x) and from the low (y)").mark_circle(size=60, opacity=0.85).encode(
                x=alt.X("vw_pos_hi:Q", title="% vs the AVWAP from the 52-week high"),
                y=alt.Y("vw_pos_lo:Q", title="% vs the AVWAP from the 63-day low"),
                color=alt.Color("group:N", scale=alt.Scale(domain=["above both", "between", "below both"] + list(AW_SHORT.values()),
                                                           range=[C_GREEN, C_ACCENT, C_MUTED, C_BLUE, "#2dd4bf", "#a77bf3", C_RED]),
                                legend=alt.Legend(orient="top", title=None, columns=4, labelLimit=240)),
                tooltip=["ticker", "vw_state", "vw_setup", alt.Tooltip("vw_pos_hi:Q", format="+.1f"), alt.Tooltip("vw_pos_lo:Q", format="+.1f")])
            zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(strokeDash=[4, 3], color=C_MUTED).encode(x="x:Q")
            lbl = alt.Chart(d[d["vw_setup"] != ""]).mark_text(dx=7, dy=-7, color=C_TEXT, fontSize=10).encode(
                x="vw_pos_hi:Q", y="vw_pos_lo:Q", text="ticker")
            show_chart(_alt(pts + zero + lbl, 330))
        with c[1]:
            order = list(view.sort_values(["vw_setup_age", "vw_pos_hi"], ascending=[True, False], na_position="last").index)
            pick = st.selectbox("Name", order, key="aw_pick")
            ch, anch = aw_chart_frame(Q, B["tp"], A, pick)
            dom = ["close"] + list(AW_LINE_LAB.values())
            lines = [k_ for k_ in dom if k_ in ch and ch[k_].notna().any()]
            long = ch.melt("date", lines, var_name="line", value_name="price").dropna()
            ln = alt.Chart(long).mark_line(strokeWidth=1.4).encode(
                x=alt.X("date:T", title=None), y=alt.Y("price:Q", title=None, scale=alt.Scale(zero=False)),
                color=alt.Color("line:N", scale=alt.Scale(domain=dom, range=[C_TEXT, C_RED, C_GREEN, C_ACCENT]),
                                legend=alt.Legend(orient="top", title=None, columns=2, labelLimit=260)))
            sg = ch.melt(["date", "close"], [f"sig_{k_}" for k_ in AW_SETUPS], var_name="setup", value_name="on")
            sg = sg[sg["on"]].assign(setup=lambda x: x["setup"].str[4:].map(AW_SETUPS))
            dots = alt.Chart(sg).mark_point(shape="triangle-up", size=70, filled=True, color=C_ACCENT2).encode(
                x="date:T", y="close:Q", tooltip=["date:T", "setup"])
            show_chart(_alt(ln + dots, 300))
            r = snap.loc[pick]
            bits = [f"{pick} is {r['vw_state'].lower()}"]
            for k_, w_ in (("hi", "52-week high"), ("lo", "63-day low"), ("ev", "gap-up day")):
                if np.isfinite(_n(r.get(f"vw_{k_}"), np.nan)):
                    bits.append(f"{_n(r[f'vw_pos_{k_}'], 0):+.1f}% vs the line from the {w_} ({int(_n(r[f'vw_age_{k_}'], 0))} sessions back)")
            if r["vw_setup"]:
                bits.append(f"{r['vw_setup'][0].lower() + r['vw_setup'][1:]} {_su_when(r['vw_setup_age'])}"
                            + (" (it has closed under its stop since: failed)" if bool(r.get("vw_failed")) else "") + f": buy stop {_n(r['vw_trigger'], np.nan):.2f}, "
                            f"stop {_n(r['vw_stop'], np.nan):.2f} ({_n(r['vw_risk_pct'], np.nan):.1f}% risk)"
                            + (f", {r['vw_triggered']}" if r["vw_triggered"] else ""))
            note("; ".join(bits) + ". Triangles: the VWAP setups on this name (point-in-time anchors, so a line drawn "
                 "from today's anchor can sit differently from the one the signal saw).")
        cols = ["close", "vw_state", "vw_setup", "vw_setup_age", "vw_failed", "vw_trigger", "vw_stop", "vw_risk_pct", "vw_triggered",
                "vw_pos_hi", "vw_age_hi", "vw_pos_lo", "vw_age_lo", "vw_pos_ev", "vw_age_ev", "vw_pinch_w"]
        T = view.sort_values(["vw_setup_age", "vw_pos_hi"], ascending=[True, False], na_position="last")[cols].reset_index()
        T = T.rename(columns={T.columns[0]: "ticker"})
        show_df(T, height=min(460, 40 + 35 * len(T)),
                column_config={"close": P_(format="%.2f"), "vw_state": st.column_config.TextColumn("state"),
                               "vw_setup": st.column_config.TextColumn("setup", width="medium"), "vw_setup_age": P_("age", format="%.0f"),
                               "vw_failed": st.column_config.CheckboxColumn("failed", help="Closed under the setup's stop since it fired."),
                               "vw_trigger": P_("buy stop", format="%.2f"), "vw_stop": P_("stop", format="%.2f"),
                               "vw_risk_pct": P_("risk %", format="%.1f"), "vw_triggered": st.column_config.TextColumn("triggered"),
                               "vw_pos_hi": P_("vs high's line %", format="%+.1f"), "vw_age_hi": P_("high, sessions ago", format="%.0f"),
                               "vw_pos_lo": P_("vs low's line %", format="%+.1f"), "vw_age_lo": P_("low, sessions ago", format="%.0f"),
                               "vw_pos_ev": P_("vs gap's line %", format="%+.1f"), "vw_age_ev": P_("gap, sessions ago", format="%.0f"),
                               "vw_pinch_w": P_("high-low lines apart, ATR", format="%.1f")})
        st.download_button("Download table (CSV)", T.to_csv(index=False), "anchored_vwap.csv", "text/csv", key="aw_dl")
    res = ss.get("lg_res")
    run = (res or {}).get("runs", {}).get("list") if res else None
    in_cloud = lab_cloud()                 # the hosted dashboard builds no ledger, so there is nothing to read
    if not in_cloud:
        sec("Does it matter for your setups?")
    if in_cloud:
        pass
    elif run is None or run.get("ev") is None or not len(run["ev"]):
        note("Build the Setup ledger (Stocks > Setup ledger) with the VWAP family on, and this reads its setups, then "
             "every family's trades by the AVWAP state on the signal day.")
    else:
        T1, T2 = aw_ledger_read(run["ev"], int(run.get("prm", {}).get("horizon", 10)))
        cfg_ = {"trades": P_("trades", format="%d"), "dates": P_("dates", format="%d"), "er": P_("E[R]", format="%+.2f"),
                "t": P_("t", format="%+.1f"), "win": P_("win rate", format="percent")}
        if len(T1):
            show_df(T1, column_config={"setup": st.column_config.TextColumn("setup", width="large"), **cfg_})
        else:
            note("The ledger has no VWAP trades: add the VWAP family and rebuild.")
        if len(T2):
            show_df(T2, height=min(520, 40 + 35 * len(T2)), column_config={"family": st.column_config.TextColumn("family"),
                                                                       "state": st.column_config.TextColumn("AVWAP state at the signal"), **cfg_})
            note("E[R] averaged by date with a Newey-West t. If a family's E[R] changes with the state by more than "
                 "noise, the state is a filter for it; test it properly with the ledger's split 'AVWAP state'.")
        elif "aw_state" not in run["ev"]:
            note("This ledger was built before the AVWAP state existed: rebuild it to split every family by it.")
    with st.expander("How the anchored VWAP tab works"):
        st.markdown(AW_GUIDE)
