"""Stocks > RS 8-week tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED, C_TEXT, RS8_PRESETS, UNIVERSE_DAYS, _alt, _clean_ticker,
    _esc, get_bars, kpi_html, kpi_row, md, memo, note, rs8_sentence, rs8_table, show_chart, show_df, warnbox,
)


# ═══════════════════════════════════════════════════════════════════════════
#  RS NEW HIGH / 8-WEEK  (watchlist annotation, not a ticket)
#  Rebuilt from RS_8Week_Dashboard.html. That file shipped data, not code, so
#  the rules below were inferred from its 24 rows and checked against every one:
#    RS line            close / SPY close; "new high" = today at its 252-day max
#    IBD-style raw      0.4*R63 + 0.2*R126 + 0.2*R189 + 0.2*R252 (%); excess = minus SPY's
#    Peer RS            round(rank / n * 99) inside the list being viewed
#    8-week EMA         EMA(8) of weekly closes (forming week included), held flat all week
#    8-week pocket      -3% <= close vs 8-week EMA <= +6% and the 8-week EMA rising
#    ChartMaster        pocket AND an RS-line high (252-day, weekly, or forming week)
#    Near 10/20/50      closest of SMA10/20/50 within +/- 4.5%
#    BoxTrader location near 10/20/50 AND SMA10 > SMA20; trigger = location AND a
#                       close above yesterday's close or high (daily-bar proxy for
#                       the 30-minute trigger, which daily data cannot see)
# ═══════════════════════════════════════════════════════════════════════════

RS8_DEFAULT_LIST = ["CDNA", "OKTA", "SDGR", "ANET", "MRNA", "QMCO", "AMD", "INTC", "MRVL", "BE", "SMTC", "AAOI",
                    "TEAM", "OSCR", "ARM", "CHPT", "PLTR", "CRDO", "AAPL", "NVDA", "META", "NOW", "AVGO", "TSLA"]


def render_rs8(cfg, uni_bars: Dict[str, pd.DataFrame], bench_bars: Dict[str, pd.DataFrame]) -> None:
    c = st.columns([1.2, 2.2, 1, 1, 1])
    src_list = c[0].radio("List", ["custom", "universe"], key="rs8_src",
                          format_func={"custom": "Watchlist", "universe": "Whole universe"}.get)
    st.session_state.setdefault("rs8_txt", ", ".join(RS8_DEFAULT_LIST))
    txt = c[1].text_area("Watchlist tickers", height=80, key="rs8_txt", disabled=src_list == "universe")
    near_band = c[2].number_input("Near 10/20/50, +/- %", 1.0, 10.0, 4.5, 0.5, key="rs8_near")
    p_lo = c[3].number_input("Pocket low %", -10.0, 0.0, -3.0, 0.5, key="rs8_plo")
    p_hi = c[4].number_input("Pocket high %", 1.0, 15.0, 6.0, 0.5, key="rs8_phi")
    if src_list == "universe":
        bars = uni_bars
    else:
        names = [t for t in (_clean_ticker(x) for x in txt.replace("\n", ",").split(",")) if t]
        have = {t: uni_bars[t] for t in names if t in uni_bars}
        need = [t for t in names if t not in have]
        if need:
            fetched, _ = get_bars(need, UNIVERSE_DAYS, cfg["source"], cfg["key"], cfg["drop_partial"])
            have.update(fetched)
        bars = have
    spy = (bench_bars.get("SPY") if "SPY" in bench_bars else uni_bars.get("SPY"))
    if spy is None or not bars:
        warnbox("Needs SPY and at least one name with a year of daily bars.")
        return
    key = ("rs8", tuple(sorted(bars)), str(spy.index[-1]), near_band, p_lo, p_hi)
    tab, charts = memo(key, lambda: rs8_table(bars, spy["close"], near_band, (p_lo, p_hi)))
    if tab.empty:
        warnbox("No name has the 260 sessions the RS-line high needs.")
        return
    counts = {k: int(fn(tab).sum()) for k, (_, fn) in RS8_PRESETS.items()}
    preset = st.radio("Preset", list(RS8_PRESETS), horizontal=True, key="rs8_preset",
                      format_func=lambda k: f"{RS8_PRESETS[k][0]} ({counts[k]})")
    view = tab[RS8_PRESETS[preset][1](tab).astype(bool)]
    kpi_row([kpi_html("RS-line high", counts["blue"], "RS line at its 252-day high vs SPY", "info"),
             kpi_html("On breakout", counts["break"], "RS-line high with price at a 252-day high", "info"),
             kpi_html("8-week pocket", counts["pocket"], f"{p_lo:+.0f}% to {p_hi:+.0f}% vs a rising 8-week EMA", "warn"),
             kpi_html("ChartMaster", counts["cm"], "pocket plus an RS-line high", "warn"),
             kpi_html("BoxTrader", counts["box"], "near an average, 10 > 20, broke yesterday", "good"),
             kpi_html("Showing", len(view), f"of {len(tab)} names")])
    if view.empty:
        note("No names match this preset.")
        return
    c1, c2 = st.columns([1, 1])
    with c1:
        d = view.reset_index()
        d["group"] = np.where(d["rs_nh_252"], "RS-line high", np.where(d["in_8w_pocket"], "8-week pocket",
                              np.where(d["boxtrader_trigger"], "BoxTrader trigger", "neither")))
        dom = ["RS-line high", "8-week pocket", "BoxTrader trigger", "neither"]
        pts = alt.Chart(d, title="Extension vs the 8-week EMA (x) and RS excess vs SPY (y)").mark_circle(size=70, opacity=0.9).encode(
            x=alt.X("ext_8w:Q", title="% vs 8-week EMA"), y=alt.Y("rs_excess:Q", title="RS excess vs SPY"),
            color=alt.Color("group:N", scale=alt.Scale(domain=dom, range=[C_BLUE, C_ACCENT, C_GREEN, C_MUTED]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["symbol", alt.Tooltip("ext_8w:Q", format="+.1f"), alt.Tooltip("rs_excess:Q", format="+.1f"), "peer_rs"])
        lbl = alt.Chart(d[d["rs_nh_252"] | d["chartmaster_pullback"]]).mark_text(dx=7, dy=-7, color=C_TEXT, fontSize=10).encode(
            x="ext_8w:Q", y="rs_excess:Q", text="symbol")
        rules = alt.Chart(pd.DataFrame({"x": [p_hi, 15.0], "edge": ["pocket edge", "extended"]})).mark_rule(
            strokeDash=[4, 3], color=C_ACCENT, opacity=0.7).encode(x="x:Q", tooltip=["edge"])
        show_chart(_alt(pts + lbl + rules, 330))
    with c2:
        pick = st.selectbox("Name", list(view.sort_values("peer_rs", ascending=False).index), key="rs8_pick")
        r = tab.loc[pick]
        md(f"<div class='note' style='color:var(--text)'>{_esc(rs8_sentence(r))}</div>")
        ch = charts.get(pick)
        if ch is not None:
            long = ch.melt("date", ["close", "21 EMA", "8-week EMA", "40 EMA", "50 SMA"], var_name="line", value_name="price")
            ln = alt.Chart(long).mark_line(strokeWidth=1.4).encode(
                x=alt.X("date:T", title=None), y=alt.Y("price:Q", title=None, scale=alt.Scale(zero=False)),
                color=alt.Color("line:N", scale=alt.Scale(domain=["close", "21 EMA", "8-week EMA", "40 EMA", "50 SMA"],
                                                          range=[C_TEXT, C_ACCENT2, C_BLUE, C_RED, C_GREEN]),
                                legend=alt.Legend(orient="top", title=None)))
            dots = alt.Chart(ch[ch["rs_nh"]]).mark_circle(size=40, color=C_BLUE).encode(x="date:T", y="close:Q")
            show_chart(_alt(ln + dots, 290))
            note("Blue dots: RS line at a 252-day high that day.")
    cols = ["close", "peer_rs", "rs_excess", "rs_nh_252", "rs_nh_on_breakout", "rs_nh_weekly", "rs_nh_week_forming",
            "ext_8w", "ext_40", "ext_21", "ext_10", "ext_20", "ext_50", "ext21_atr", "ext50_atr", "rsi2", "ibs",
            "st_oversold", "st_stretched", "in_8w_pocket", "chartmaster_pullback",
            "near_10_20_50", "boxtrader_trigger", "hv1_15d", "ud50", "adr20", "sma10_gt_20", "overhead_200"]
    P = st.column_config.NumberColumn
    B = st.column_config.CheckboxColumn
    blabels = {"rs_nh_252": "RS NH 252", "rs_nh_on_breakout": "NH on breakout", "rs_nh_weekly": "RS NH weekly",
               "rs_nh_week_forming": "NH week forming", "in_8w_pocket": "8w pocket", "chartmaster_pullback": "ChartMaster",
               "near_10_20_50": "Near 10/20/50", "boxtrader_trigger": "BoxTrader", "hv1_15d": "HV1 15d",
               "sma10_gt_20": "10 > 20", "overhead_200": "200 overhead", "st_oversold": "Short-term oversold",
               "st_stretched": "Stretched (wait)"}
    show_df(view.sort_values("peer_rs", ascending=False)[cols].reset_index(), height=min(420, 40 + 35 * len(view)),
            column_config={**{k: B(v) for k, v in blabels.items()},
        "close": P(format="%.2f"), "peer_rs": P("Peer RS", format="%.0f"), "rs_excess": P("RS excess %", format="%+.1f"),
        **{k: P(k.replace("ext_", "Ext ").replace("8w", "8w %"), format="%+.1f") for k in cols if k.startswith("ext_")},
        "ud50": P("U/D 50", format="%.2f"), "adr20": P("ADR %", format="%.1f"),
        "ext21_atr": P("21-day, in ATRs", format="%+.1f", help="(close - 21-day EMA) / ATR14: distance measured in the "
                                                                "stock's own daily moves, so names of different volatility compare."),
        "ext50_atr": P("50-day, in ATRs", format="%+.1f"), "rsi2": P("RSI(2)", format="%.0f"),
        "ibs": P("IBS", format="%.2f", help="Where the close sits in the day's range: 0 = the low, 1 = the high.")})
    note("Extension in ATRs: within about 1 ATR of a rising 10/21-day is a buyable zone; 2-3 is stretched (a starter, or "
         "wait); beyond that, and 20%+ over the 50-day (TraderLion's first sell signal), don't initiate. Short-term "
         "oversold (RSI(2) under 10 or IBS under 0.2) in a leader is the Pullback family's setup in the Setup ledger.")
    st.download_button("Download table (CSV)", view.reset_index().to_csv(index=False), "rs_8week.csv", "text/csv",
                       key="rs8_dl")
    note("ChartMaster's buy is the 8-week pocket, not the 50-day; BoxTrader buys a prior-close or prior-high break only "
         "near the 10, 20 or 50. Peer RS ranks inside the list on screen, not an IBD 98. Daily bars only: the first-30-minute "
         "trigger and 30-minute pivot need intraday data. HV1 = highest volume in 252 sessions. Watchlist annotation, not a ticket.")
