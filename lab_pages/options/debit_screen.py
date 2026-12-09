"""Options > Debit screen tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import numpy as np
import streamlit as st

from alpha_options_lab import (
    _when, expected_session, note, now_et, pct, screen_debits, sec, show_df, warnbox,
)


def render_debits(cfg, ab, spots, hvs) -> None:
    if cfg["source"] == "yahoo":
        warnbox("The debit screen needs option chains: choose Massive (Options Starter or higher) or Demo.")
        return
    if ab is None:
        warnbox("Load a universe first; names are picked from the composite.")
        return
    snap = ab["snap"]
    ranked = snap["composite"].dropna().sort_values(ascending=False)
    ranked = ranked[~ranked.index.isin(cfg["refuse"])]
    c1, c2 = st.columns([1, 3])
    top_n = c1.slider("Top N by composite", 5, 60, 15, key="deb_n")
    if "deb_names" in st.session_state:
        st.session_state["deb_names"] = [t for t in st.session_state["deb_names"] if t in set(ranked.index)]
        names = c2.multiselect("Names (edit freely)", list(ranked.index), key="deb_names")
    else:
        names = c2.multiselect("Names (edit freely)", list(ranked.index), default=list(ranked.index[:top_n]), key="deb_names")
    c1, c2, c3, c4, c5 = st.columns(5)
    dte_lo = c1.number_input("DTE from", 0, 60, 0, key="deb_lo")
    dte_hi = c2.number_input("DTE to", 1, 90, 21, key="deb_hi")
    min_oi = c3.number_input("Min OI both legs", 0, 10000, 100, step=50, key="deb_oi")
    min_vol = c4.number_input("Min volume both legs", 0, 10000, 0, step=50, key="deb_vol")
    min_rr = c5.number_input("Min reward/risk", 0.1, 10.0, 1.0, step=0.1, key="deb_rr")
    fresh = st.checkbox("Skip legs last printed in an earlier session", True, key="deb_fresh",
                        help="Options Starter prices each contract by its day bar. A contract that hasn't traded yet today "
                             "still shows the previous session's close; leave this on to keep those out.")
    if st.button("Screen bull call debits"):
        prog = st.progress(0.0, text="Chains")
        rows, verts = screen_debits([(t, float(ranked.get(t, np.nan))) for t in names], spots, hvs, cfg["source"],
                                    cfg["key"], cfg["strip"], int(dte_lo), int(dte_hi), float(min_oi), float(min_vol),
                                    float(min_rr), prog, fresh_only=bool(fresh))
        prog.empty()
        st.session_state["debits"] = {"rows": rows, "verts": verts, "as_of": now_et(), "session": rows.attrs.get("session"),
                                      "fresh": bool(fresh)}
    res = st.session_state.get("debits")
    if not res:
        note("Pulls each name's chain, lists every nearby bull call debit that clears the filters, and prices each "
             "one at the name's realized vol so you can see what you pay versus what HV20 implies.")
        return
    rows, verts = res["rows"], res["verts"]
    as_of = res.get("as_of")
    if as_of is not None and as_of.date() < now_et().date():
        warnbox(f"These results were screened {_when(as_of)}. Screen again for today's prices.")
    if len(rows) and "marked_by_quote" in rows and rows["marked_by_quote"].fillna(0).sum() == 0:
        warnbox("No two-sided quotes in these chains (Options Starter carries no quotes or trades). Each leg is priced at "
                "its latest print in the day bar, 15 minutes delayed, and the two legs may have printed at different "
                "times; treat reward/risk as approximate.")
    if as_of is not None and len(rows):
        src_n = rows["spot_src"].value_counts().to_dict() if "spot_src" in rows else {}
        share = rows["prints_this_session"].mean() if "prints_this_session" in rows else np.nan
        sess = res.get("session")
        bits = [f"Screened {_when(as_of)}."]
        if sess:
            bits.append(f"Latest session in the chains: {sess}; {pct(share)} of the priced contracts last printed in it"
                        + ("; legs from earlier sessions are left out." if res.get("fresh") else
                           "; legs from earlier sessions are kept and flagged 'prior_session'."))
        if src_n:
            bits.append("Spot: " + ", ".join(f"{v} from {k}" for k, v in src_n.items()) + ".")
        note(" ".join(bits))
        exp_s = expected_session()
        if sess and cfg["source"] == "massive" and sess < exp_s.isoformat() and as_of.date() == now_et().date():
            warnbox(f"Every chain's latest print is from {sess}, but a 15-minute-delayed feed should be showing "
                    f"{exp_s.isoformat()} by now. If it isn't a market holiday, the snapshot isn't carrying today's prints: "
                    "check that the key is on Options Starter or higher (Options Basic is end of day).")
        if src_n.get("last daily bar close"):
            warnbox(f"{src_n['last daily bar close']} names had no snapshot price, so their spot is the last daily bar's "
                    "close: yesterday's during the session while the sidebar drops today's unfinished bar.")
    sec("Names")
    show_df(rows.sort_values("score", ascending=False), column_config={
        "score": st.column_config.NumberColumn("composite", format="%.0f"),
        "spot": st.column_config.NumberColumn(format="%.2f"),
        "atm_iv": st.column_config.NumberColumn("ATM IV", format="percent"),
        "hv20": st.column_config.NumberColumn("HV20", format="percent"),
        "vrp": st.column_config.NumberColumn("IV - HV20", format="percent"),
        "event_expiry": st.column_config.TextColumn("event expiry", help="Expiry where forward variance jumps: an "
                                                    "earnings-style event sits before it."),
        "event_fwdvar_x": st.column_config.NumberColumn("fwd var x", format="%.1f"),
        "spot_src": st.column_config.TextColumn("spot from"), "spot_time": st.column_config.TextColumn("spot as of"),
        "prints_this_session": st.column_config.NumberColumn("printed this session", format="percent")})
    if verts is None or verts.empty:
        note("No verticals passed the filters.")
        return
    sec("Verticals")
    order = st.radio("Sort by", ["max_profit_pct", "value_minus_debit", "p_above_be_hv", "vrp"], horizontal=True,
                     format_func={"max_profit_pct": "Max profit % (original)", "value_minus_debit": "Value at HV20 minus debit",
                                  "p_above_be_hv": "P(above breakeven) at HV20", "vrp": "Cheapest IV vs HV20"}.get,
                     key="deb_sort")
    v = verts.sort_values(order, ascending=(order == "vrp"), na_position="last")
    shown = v.head(400)
    note(f"{len(v):,} verticals passed the filters; showing the first {len(shown)} in this order. "
         "The CSV has all of them.")
    cols = ["ticker", "score", "expiration", "dte", "long_strike", "short_strike", "debit", "width", "reward_risk",
            "max_profit_pct", "breakeven_pct", "p_above_be_hv", "value_at_hv", "value_minus_debit", "atm_iv", "hv20",
            "vrp", "oi", "volume", "pricing", "printed", "prior_session", "stale", "event_inside"]
    show_df(shown[[c for c in cols if c in shown.columns]], height=420, column_config={
        "score": st.column_config.NumberColumn("composite", format="%.0f"),
        "p_above_be_hv": st.column_config.NumberColumn("P>BE @HV", format="percent"),
        "atm_iv": st.column_config.NumberColumn(format="percent"), "hv20": st.column_config.NumberColumn(format="percent"),
        "vrp": st.column_config.NumberColumn("IV-HV", format="percent")})
    note("Max-profit ranking favors the most out-of-the-money spreads (lowest probability). 'Value at HV20' prices the "
         "same spread with Black-Scholes at the name's realized vol and zero drift: a volatility comparison, not a forecast.")
    st.download_button("Download verticals (CSV)", v.to_csv(index=False), "alpha_option_screen_verticals.csv", "text/csv")
