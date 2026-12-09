"""Stocks > Learned ranker tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    AR_H, C_ACCENT, C_BLUE, C_GREEN, C_MUTED, ML_GUIDE, ML_T_USE, _alt, _n, ar_run, kpi_html, kpi_row, ml_load,
    ml_panel, ml_save, ml_torch_note, note, sec, show_chart, show_df, warnbox,
)


AR_DEFAULTS = {"years": 5, "top_n": 1000, "cost_bp": 10.0}


def render_ar(cfg, ab, bars: Dict[str, pd.DataFrame], uni: pd.DataFrame) -> None:
    ss = st.session_state
    src = cfg["source"]
    sec("Learned ranker: a network on the alpha engine, against the composite")
    if src not in ("massive", "demo"):
        warnbox("The learned ranker needs whole-market bars: choose Massive or Demo.")
        return
    ml_torch_note()
    c = st.columns([1, 1, 1, 2])
    years = int(c[0].number_input("Years of history", 2, 5, 5 if src == "massive" else 4, 1, key="arx_years"))
    top_n = int(c[1].number_input("Names a day (most traded)", 100, 3000, AR_DEFAULTS["top_n"] if src == "massive" else 300,
                                  100, key="arx_top"))
    cost = float(c[2].number_input("Cost a side (bp)", 0.0, 50.0, AR_DEFAULTS["cost_bp"], 1.0, key="arx_cost"))
    go = c[3].button("Train and test", key="arx_go",
                     help="Alphas on the whole market, a walk-forward of the network, ridge and trees against the composite, "
                          "then a final model for today. Minutes on the whole market: `python ml_models.py ranker` runs "
                          "it from the command line.")
    if go:
        prog = st.progress(0.0, text="Whole-market daily bars")
        P, lab = ml_panel(cfg, bars, years, prog)
        if P is None:
            warnbox(f"No panel: {lab}.")
        else:
            res = ar_run(P, top_n, cost, progress=lambda f_, t_: prog.progress(min(max(f_, 0.0), 1.0), text=t_))
            res["label"] = lab
            if src == "massive":
                ml_save(res, "ranker_results.pkl")
            ss["arx_res"] = res
        prog.empty()
    res = ss.get("arx_res") or (ml_load("ranker_results.pkl") if src == "massive" else None)
    if not res:
        note("The alpha composite averages the engine's alphas by category with fixed weights. This trains a small network "
             "on the same alphas (plus size, volatility and the market's own trend and volatility, so it can learn when "
             "an alpha works) to maximize the rank correlation with the next 5, 10 and 20 sessions' returns, across the "
             "day's 1,000 most-traded US stocks, delisted names included. It is scored walk-forward against the "
             "composite, a ridge regression and boosted trees on the same inputs.")
        with st.expander("How the learned ranker works, and the sources"):
            st.markdown(ML_GUIDE)
        return
    P_ = st.column_config.NumberColumn
    note(f"{res.get('label', '')}. {res['n_names']:,} names were ever in the top {res['top_n']:,}; {res['n_days']:,} days; "
         f"built {res['built']}. Trees: {res['gbm'] or 'not installed'}; network: {'on' if res['nn'] else 'PyTorch not installed'}."
         + (" Demo data: synthetic prices, so no method should find much." if src == "demo" else ""))
    sec("1 · Verdict by horizon")
    ver = res["verdict"]
    kpi_row([kpi_html(f"{int(r['horizon'])} sessions", r["verdict"],
                      f"network less composite {_n(r.get('nn_vs_comp'), np.nan):+.3f} IC (t {_n(r.get('t_nn_vs_comp'), np.nan):+.1f})",
                      "good" if r["verdict"].startswith("USE") else ("bad" if "WRONG" in r["verdict"] else ""))
             for r in ver.to_dict("records")])
    show_df(ver, column_config={c_: P_(format="%+.3f") for c_ in ver.columns if c_.endswith(("_comp", "_gbm", "_ridge")) and not c_.startswith("t_")})
    sec("2 · Every method, out of sample")
    tab = res["table"].copy()
    show_df(tab, column_config={"ic": P_("mean IC", format="%+.4f"), "t_ic": P_("t", format="%+.1f"), "ic_ir": P_("IC IR (yr)", format="%.2f"),
                                "ls_net": P_("long-short net, per period", format="percent"), "ls_ann": P_("a year", format="percent"),
                                "sharpe": P_("Sharpe", format="%.2f"), "turnover": P_("turnover", format="percent"),
                                "maxdd": P_("max drawdown", format="percent")})
    icd = res.get("ic_daily")
    if icd is not None and len(icd):
        cum = icd.fillna(0).cumsum().reset_index().melt(id_vars=icd.index.name or "index", var_name="method", value_name="cum_ic")
        cum = cum.rename(columns={icd.index.name or "index": "date"})
        ch = alt.Chart(cum, title="Cumulative daily IC, 10-session horizon (steeper = better)").mark_line().encode(
            x=alt.X("date:T", title=None), y=alt.Y("cum_ic:Q", title="cumulative IC"),
            color=alt.Color("method:N", scale=alt.Scale(domain=["nn", "gbm", "ridge", "composite"],
                                                        range=[C_ACCENT, C_BLUE, C_GREEN, C_MUTED]),
                            legend=alt.Legend(orient="top", title=None)))
        show_chart(_alt(ch, 280))
    note(f"IC is the day's rank correlation between a score and the next h sessions' returns (open to close, delisted "
         f"names at their last price). The long-short buys the top tenth and sells the bottom tenth every h sessions, "
         f"{res['cost_bp']:g}bp a side on what turns over. The network is recommended when its daily IC beats the "
         f"composite's by a Newey-West t of {ML_T_USE:g}+, in both halves of the test period, its own IC is reliably "
         "positive (t of 2+: beating a composite that happens to be wrong isn't enough), and it isn't behind ridge or "
         "the trees.")
    with st.expander("The blocks"):
        show_df(res["blocks"])
    sec("3 · Today's ranks")
    td = res["today"].copy()
    hcol = st.radio("Horizon", list(AR_H), index=1, horizontal=True, key="arx_h", format_func=lambda h: f"{h} sessions")
    key_ = f"nn_{hcol}_pct" if f"nn_{hcol}_pct" in td else f"ridge_{hcol}_pct"
    listed = set(uni["ticker"]) if (uni is not None and "ticker" in uni) else set()
    td["on_list"] = td.index.isin(listed)
    cols = [c_ for c_ in (key_, "composite_pct", f"ridge_{hcol}_pct", "on_list") if c_ in td]
    td = td.sort_values(key_, ascending=False)
    a1, a2 = st.columns(2)
    with a1:
        st.caption(f"Top 25 ({'network' if key_.startswith('nn') else 'ridge'}), as of {pd.Timestamp(res['asof']):%b %d}")
        show_df(td[cols].head(25).reset_index(), column_config={c_: P_(format="%.0f") for c_ in cols if c_.endswith("_pct")})
    with a2:
        st.caption("Your list's names in today's universe")
        show_df(td[td["on_list"]][cols].head(40).reset_index(), column_config={c_: P_(format="%.0f") for c_ in cols if c_.endswith("_pct")})
    note("Percentiles across today's universe. Where the verdict above says to keep the composite, read the network's "
         "rank as a second opinion, not a replacement.")
    with st.expander("How the learned ranker works, and the sources"):
        st.markdown(ML_GUIDE)
