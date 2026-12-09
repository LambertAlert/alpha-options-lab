"""Market > Mandelbrot tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED, REGIME_COLOR, _alt, card_grid, hero_html, kpi_html, kpi_row,
    line_chart, md, pct, rail_chart, sec, show_chart, show_df, warnbox,
)


def render_mandelbrot(mand, err) -> None:
    if mand is None:
        warnbox(f"Mandelbrot page unavailable: {err}")
        return
    L, f = mand["last"], mand["frame"]
    md(hero_html(L["cluster"], REGIME_COLOR[L["cluster"]], f"SPY cluster, day {L['age']}", mand["sentence"]))
    kpi_row([
        kpi_html("Large days / 20", f"{L['n20']:.0f}", "enter ACTIVE at 3, exit at <= 1 with cool vol"),
        kpi_html("Large days / 60", f"{L['n60']:.0f}", "slow memory of the quarter"),
        kpi_html("|r| autocorr 60d", f"{L['abs_ac1']:+.2f}", "positive = vol clustering"),
        kpi_html("Drawdown", pct(L["dd"], 1), "from the running peak"),
        kpi_html("HV20", pct(L["hv20"], 1), "annualized"),
    ])
    t = f.tail(180).reset_index().rename(columns={"index": "date"})
    rail_chart(t["date"], t["cluster"], t["large"], title="Last 180 sessions: large days and sticky state", height=124)
    c1, c2 = st.columns([3, 2])
    with c1:
        g = mand["gauss"]
        if g.get("n"):
            hd = g["hist"]
            bars = alt.Chart(hd, title="SPY daily returns, robust z vs normal").mark_bar(color=C_ACCENT2, opacity=0.8).encode(
                x=alt.X("z:Q", title="robust z"), y=alt.Y("empirical:Q", title=None))
            ln = alt.Chart(hd).mark_line(color=C_MUTED, strokeDash=[4, 3]).encode(x="z:Q", y="normal:Q")
            show_chart(_alt(bars + ln, 240))
    with c2:
        g = mand["gauss"]
        if g.get("n"):
            kpi_row([kpi_html("|z| >= 2", pct(g["emp"]["gt2"], 2), f"{g['ratio2']:.1f}x normal"),
                     kpi_html("|z| >= 3", pct(g["emp"]["gt3"], 2), f"{g['ratio3']:.1f}x normal")])
            kpi_row([kpi_html("|z| >= 4", pct(g["emp"]["gt4"], 3), f"{g['ratio4']:.0f}x normal"),
                     kpi_html("Excess kurtosis", f"{g['kurt']:+.1f}", f"n = {g['n']}")])
    sec("Trade, trend, tail (SMA15 / SMA63 / SMA252)")
    kpi_row([kpi_html("Trade", L["trade"], "maps to 0-21 DTE", "good" if L["trade"] == "BULL" else "bad"),
             kpi_html("Trend", L["trend"], "maps to 22-45 DTE", "good" if L["trend"] == "BULL" else "bad"),
             kpi_html("Tail", L["tail"], "maps to LEAPs", "good" if L["tail"] == "BULL" else "bad"),
             kpi_html("Buy the dip", mand["dip"], mand["dip_why"], "good" if mand["dip"] == "ALLOWED" else "warn"),
             kpi_html("Style", mand["garp"], "QUAL / MTUM / VLUE vs SPY"),
             kpi_html("Quad", "UNKNOWN", mand["quad"]["growth"] + "; " + mand["quad"]["inflation"])])
    sec("Companions (they annotate the cluster; they do not vote)")
    card_grid(mand["cards"], 3)
    sec("Diagnostic baskets (long minus short, cumulative log return)")
    show_df(pd.DataFrame(mand["baskets"]), column_config={"r20": st.column_config.NumberColumn("20d", format="percent")})
    bs = mand["basket_series"].tail(120)
    if not bs.empty:
        bs = (bs - bs.iloc[0]).reset_index().rename(columns={"index": "date"})
        line_chart(bs, "date", [c for c in bs.columns if c != "date"], height=280,
                   colors=[C_ACCENT, C_BLUE, C_GREEN, C_RED, C_ACCENT2, C_MUTED])
    sec("Recent walk")
    w = f.tail(18).iloc[::-1].reset_index().rename(columns={"index": "date"})
    show_df(w[["date", "cluster", "age", "r", "z", "n20", "hv20", "trade", "trend", "tail"]], column_config={
        "r": st.column_config.NumberColumn("SPY 1d", format="percent"),
        "z": st.column_config.NumberColumn(format="%+.2f"), "hv20": st.column_config.NumberColumn(format="percent")})
