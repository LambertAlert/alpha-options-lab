"""Market > Macro tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_GREEN, C_RED, FRED_SERIES, demo_macro, fred_bundle, hero_html, line_chart, md, note, show_df, warnbox,
)


def macro_table(series: Dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for sid, name, unit, read in FRED_SERIES:
        s = series.get(sid)
        if s is None or s.dropna().empty:
            continue
        s = s.dropna()
        last = float(s.iloc[-1])
        prev = s[s.index <= s.index[-1] - pd.Timedelta(days=30)]
        ch = last - float(prev.iloc[-1]) if len(prev) else np.nan
        w = s[s.index >= s.index[-1] - pd.Timedelta(days=3 * 365)]
        rows.append({"series": name, "id": sid, "latest": last, "chg_1m": ch,
                     "pct_3y": float((w <= last).mean()), "as_of": s.index[-1].date().isoformat(), "read": read})
    return pd.DataFrame(rows)


def render_macro(cfg) -> None:
    src = cfg["source"]
    if src == "demo":
        series = demo_macro()
    elif not cfg.get("fred_key"):
        note("Add a free FRED API key under 'Optional outside data' in the sidebar to see credit spreads, the yield curve, "
             "financial conditions and claims here. Everything else in the dashboard runs on Massive alone.")
        return
    else:
        if not (st.button("Load FRED macro", key="fred_go") or "macro_res" in st.session_state):
            note("One request per series, cached for the day.")
            return

        series = fred_bundle(cfg, force=True)
        st.session_state["macro_res"] = True
    tab = macro_table(series)
    if tab.empty:
        warnbox("No macro series loaded.")
        return
    hy = series.get("BAMLH0A0HYM2")
    stress = []
    if hy is not None and len(hy.dropna()) > 25:
        d = float(hy.dropna().iloc[-1] - hy.dropna().iloc[-22])
        stress.append(("HY spreads widened > 0.5 pt in a month", d > 0.5))
    nf = series.get("NFCI")
    if nf is not None and len(nf.dropna()):
        stress.append(("financial conditions tighter than average", float(nf.dropna().iloc[-1]) > 0))
    c3 = series.get("T10Y3M")
    if c3 is not None and len(c3.dropna()):
        stress.append(("10y-3m inverted", float(c3.dropna().iloc[-1]) < 0))
    n = sum(f for _, f in stress)
    md(hero_html(f"MACRO {n}/{len(stress)}", C_RED if n >= 2 else (C_ACCENT if n == 1 else C_GREEN), "Credit, conditions, curve",
                 "; ".join(t for t, f in stress if f) or "No macro stress flags."))
    show_df(tab, column_config={"latest": st.column_config.NumberColumn(format="%.2f"),
                                "chg_1m": st.column_config.NumberColumn("1m change", format="%+.2f"),
                                "pct_3y": st.column_config.NumberColumn("3y pct", format="percent")})
    c1, c2 = st.columns(2)
    for col, sid, title in ((c1, "BAMLH0A0HYM2", "High-yield OAS"), (c2, "T10Y3M", "10y minus 3m")):
        s = series.get(sid)
        if s is not None and len(s.dropna()):
            d = s.dropna().tail(756).reset_index()
            d.columns = ["date", "level"]
            with col:
                line_chart(d, "date", ["level"], 220, title)
    note("Neely and coauthors found technical indicators and macro variables are complementary: technicals catch the decline in "
         "expected returns near cycle peaks, macro catches the rise near troughs. Use this page to label the backdrop.")
