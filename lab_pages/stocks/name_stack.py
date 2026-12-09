"""Stocks > Name stack tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import streamlit as st

from alpha_options_lab import (
    kpi_html, kpi_row, line_chart, pct, rail_chart, show_df, warnbox,
)


def render_stack(stack, frames, bars) -> None:
    if stack is None or stack.empty:
        warnbox("No names to score.")
        return
    ok = stack[stack["status"] == "OK"]
    kpi_row([
        kpi_html("ACTIVE", int((ok["cluster"] == "ACTIVE").sum()), "vol or jumps still bunched: sit", "bad"),
        kpi_html("Three durations up", int((ok["ttt"] == "UUU").sum()), "trade/trend/tail all up (UUU)", "good"),
        kpi_html("Dip allowed", int((ok["dip"] == "ALLOWED").sum()), "quiet cluster + all durations up", "good"),
        kpi_html("GARP-ok", int((ok.get("garp") == "GARP-ok").sum()), "63d path vs QUAL/MTUM/SPY; not a PEG"),
        kpi_html("Refuse", int((stack["status"] == "REFUSE").sum()), "hard list", "bad"),
        kpi_html("Skip / miss", int(stack["status"].isin(["SKIP", "MISS"]).sum()), "price / cap floor or no history"),
    ])
    c1, c2 = st.columns([1, 1])
    stat = c1.multiselect("Status", ["OK", "REFUSE", "SKIP", "MISS"], default=["OK"], key="stack_status")
    clus = c2.multiselect("Cluster", ["QUIET", "ACTIVE"], default=["QUIET", "ACTIVE"], key="stack_cluster")
    view = stack[stack["status"].isin(stat)]
    if "OK" in stat:
        view = view[(view["status"] != "OK") | view["cluster"].isin(clus)]
    cols = [c for c in ["ticker", "name", "status", "cluster", "age", "n20", "hv20", "ttt", "garp", "dip", "r20", "r63", "why"]
            if c in view.columns]
    show_df(view[cols], height=380, column_config={
        "hv20": st.column_config.NumberColumn("HV20", format="percent"),
        "r20": st.column_config.NumberColumn("20d", format="percent"),
        "r63": st.column_config.NumberColumn("63d", format="percent"),
        "n20": st.column_config.NumberColumn(format="%.0f")})
    names = list(ok["ticker"])
    if not names:
        return
    pick = st.selectbox("Name card", names, key="stack_pick")
    r = ok.set_index("ticker").loc[pick]
    f = frames.get(pick)
    kpi_row([
        kpi_html("Cluster", r["cluster"], f"day {int(r['age'])}, {r['n20']:.0f} |z|>=3 days in 20",
                 "bad" if r["cluster"] == "ACTIVE" else "good"),
        kpi_html("Trade / trend / tail", r["ttt"], "U = above, D = below SMA15 / SMA63 / SMA252"),
        kpi_html("GARP proxy", r.get("garp", ""), "style texture, not fundamentals"),
        kpi_html("Dip", r["dip"], "look" if r["dip"] == "ALLOWED" else "wait or sit",
                 "good" if r["dip"] == "ALLOWED" else "warn"),
        kpi_html("HV20", pct(r["hv20"]), f"20d {pct(r['r20'], 1)}, 63d {pct(r['r63'], 1)}"),
    ])
    if f is not None:
        t = f.tail(180).reset_index().rename(columns={"index": "date"})
        rail_chart(t["date"], t["cluster"], t["large"], title=f"{pick}: large days and sticky state", height=124)
        c1, c2 = st.columns(2)
        with c1:
            line_chart(t, "date", ["px"], height=240, title="Price, 180 sessions")
        with c2:
            t2 = f.tail(120).reset_index().rename(columns={"index": "date"})
            line_chart(t2, "date", ["hv20"], height=240, title="HV20", y_fmt="%")
