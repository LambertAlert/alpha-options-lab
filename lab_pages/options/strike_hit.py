"""Options > Strike / hit tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BLUE, C_MUTED, HIT_H, HIT_K, line_chart, note, pick_hits, show_df, warnbox,
)


SEMI_KEYS = ("semiconductor", "semi ", "semi-", "electronics products")


ENERGY_KEYS = ("oil", "gas", "energy", "pipeline", "refining", "exploration", "coal")


FIN_KEYS = ("bank", "finance", "insurance", "broker", "capital market", "financial", "reit")


SOFT_KEYS = ("software", "internet", "cloud", "security", "technology services", "computer -")


def proto_of(ticker: str, industry: str) -> str:
    hard = {"SPY": "SPY", "DIA": "SPY", "QQQ": "QQQ", "IWM": "IWM", "SMH": "SMH", "NVDA": "SMH",
            "AVGO": "SMH", "AMD": "SMH", "TSM": "SMH", "XLE": "XLE", "XOM": "XLE", "CVX": "XLE",
            "XLF": "XLF", "JPM": "XLF", "GS": "XLF", "MS": "XLF", "AAPL": "QQQ", "MSFT": "QQQ",
            "AMZN": "QQQ", "META": "QQQ", "GOOGL": "QQQ", "GOOG": "QQQ"}
    if ticker in hard:
        return hard[ticker]
    ind = (industry or "").lower()
    for keys, p in ((SEMI_KEYS, "SMH"), (ENERGY_KEYS, "XLE"), (FIN_KEYS, "XLF"), (SOFT_KEYS, "QQQ")):
        if any(k in ind for k in keys):
            return p
    return "SPY"


def render_hits(hits, stack) -> None:
    if hits is None or hits.empty:
        warnbox("No strike/hit cards: names need about 500 sessions (a year of warm-up plus history).")
        return
    c1, c2, c3, c4 = st.columns(4)
    h = c1.selectbox("DTE (sessions)", HIT_H, index=2, key="hit_h")
    k = c2.selectbox("Distance", HIT_K, index=2, format_func=lambda x: f"{x:.0%}", key="hit_k")
    side = c3.radio("Side", ["UP", "DN"], horizontal=True, key="hit_side")
    regime = c4.radio("History", ["MATCH", "ALL"], horizontal=True, key="hit_regime",
                      help="MATCH = only past windows that started in the name's current cluster state.")
    b = pick_hits(hits, h, k, side, regime).copy()
    if b.empty:
        note("No cards for this combination.")
        return
    info = stack.set_index("ticker") if stack is not None else pd.DataFrame()
    b["name"] = b.index.map(lambda t: info["name"].get(t, "") if "name" in info else "")
    b["cluster"] = b.index.map(lambda t: info["cluster"].get(t, "") if "cluster" in info else "")
    b["proto"] = b.index.map(lambda t: proto_of(t, info["industry"].get(t, "") if "industry" in info else ""))
    protos = pick_hits(hits, h, k, side, regime)["p_hit"]
    b["vs_proto"] = b["p_hit"] - b["proto"].map(protos)
    b["gap"] = b["p_hit"] - b["p_term"]
    b["ci"] = [f"{lo:.0%}-{hi:.0%}" for lo, hi in zip(b["ci_lo"], b["ci_hi"])]
    b = b.reset_index().rename(columns={"t": "ticker"}).sort_values("p_hit", ascending=False)
    show_df(b[["ticker", "name", "cluster", "p_hit", "ci", "p_term", "gap", "gbm_hit", "gbm_term", "vs_proto", "proto", "n", "n_eff"]],
            height=380, column_config={c: st.column_config.NumberColumn(format="percent") for c in
                                       ("p_hit", "p_term", "gap", "gbm_hit", "gbm_term", "vs_proto")})
    note("Touch = the daily high/low reached the level; close = the close was beyond it at the horizon. "
         "n_eff divides overlapping windows by horizon/step, and the 95% interval uses it. GBM uses HV20 with "
         "the drift chosen in the sidebar.")
    pick = st.selectbox("Name", list(b["ticker"]), key="hit_pick")
    one = hits[(hits["t"] == pick) & (hits["side"] == side) & (hits["regime"] == regime)]
    c1, c2 = st.columns(2)
    with c1:
        d = one[one["h"] == h].sort_values("k")
        if not d.empty:
            line_chart(d.assign(k=d["k"] * 100), "k", ["p_hit", "p_term", "gbm_hit"], height=300,
                       title=f"{pick} {h}d: vs distance (%)", colors=[C_BLUE, C_ACCENT, C_MUTED], y_fmt="%")
    with c2:
        d = one[np.isclose(one["k"], k)].sort_values("h")
        if not d.empty:
            line_chart(d, "h", ["p_hit", "p_term", "gbm_hit"], height=300,
                       title=f"{pick} {k:.0%}: vs sessions", colors=[C_BLUE, C_ACCENT, C_MUTED], y_fmt="%")
