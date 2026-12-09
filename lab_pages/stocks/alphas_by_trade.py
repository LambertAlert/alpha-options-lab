"""Stocks > Alphas by trade tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
import zlib
from typing import Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    AM_CAT_LABEL, AM_CAT_SIDES, AM_TYPES, AM_TYPE_DESC, AM_TYPE_ORDER, BL_SETUPS, BR_SETUPS, C_GREEN, C_MUTED, C_RED,
    C_TEXT, LG_FILE, LG_SETUPS, OB_ALPHA_CATS, _esc, _n, am_attach, am_collect, am_profile, am_side_text, am_summary,
    kpi_html, kpi_row, memo, ml_load, ml_panel, note, sec, show_chart, show_df, warnbox,
)


AM_ALPHA_DEFINED = {"bl:mrv_dip": "MRV", "bl:lead_mrv": "MRV", "bl:group_dip": "MRV", "br:fl_mrv": "MRV", "br:mrv_fade": "MRV",
                    "gap:hi_any": "CND", "gap:hi_strong": "CND", "gap:hi_faded": "CND", "gap:in_any": "CND",
                    "gap:in_strong": "CND", "gap:in_faded": "CND"}   # setups picked by a category's own alphas (#20, #101)


AM_GUIDE = """
**What it answers.** Whether the alpha engine's categories separate winners from losers differently for different
kinds of trade: mean reversion for shorts and rebounds, VWAP and coils for breakouts, and so on. It reads the trades
the lab has already scored: build the Setup ledger (Stocks), Bull spreads or Bear spreads (Options), or the breakout
model's trades (Stocks > Breakout model) first.

**The inputs.** At each trade's signal close (the gap trades: the close before the gap), the engine's 27 alphas
(the three industry-neutral ones need an industry map), the six category scores (each the average of its selected
alphas' percentiles) and the composite, each placed among that day's 1,000 most-traded names as a percentile. On
Massive and Demo the crowd is the whole market; on Yahoo, your list. VWAP is the day's typical price on daily bars,
so the VWAP alphas read the close against the day's range.

**The test, per trade type and input.**
- *Within setups:* each setup's own average R is taken out first, so a type that mixes setups with different
  averages and different alpha profiles can't show a false effect.
- *Slope:* R from the bottom of the crowd to the top (a straight line through every trade), with standard errors
  clustered by date (trades on the same day move together).
- *Both halves:* the slope has to show in the first and the second half of the history (the same sign, a t of
  1+ in each), so one good stretch can't carry it.
- *Many tests:* 34 inputs x every trade type is a lot of tries, so Benjamini-Hochberg q (the false discovery
  rate) across all of them.
- *MATTERS:* |t| of 2.5+, both halves, q of 0.10 or less. MAYBE: |t| of 2+. THIN: under 100 trades or 30 dates.
- *Shape:* a squared term catches U-shapes (both extremes better) a straight line misses.
- *Fifths:* the trades in the crowd's top fifth less those in the bottom fifth, within setups, as the effect in R
  (the drill-down also shows each fifth's plain average R).

**The reading.** For each category: what high and low mean for its alphas, the alpha in it with the strongest
result (categories mix alphas that don't all point the same way, so the leader says what actually drove it), what
that implies about the trade, and the usual reading where there is one. "Opposite" is worth a look: either the
intuition is wrong for these trades or the setup already selects on it.

**Traps.** It's an association in the ledger's own history, not a tested prediction; the breakout model's section 3
tests prediction out of sample. Setups picked by an alpha (the mean-reversion dips and fades) have that alpha cut
short, so its effect inside them is muted. A busy baseline (every uptrend day) has the power to make small effects
significant: read the size in R, not just the t.

**Sources.** Kakushadze (2016), "101 formulaic alphas". Cameron, Gelbach and Miller (2011), "Robust inference with
multiway clustering", *JBES* 29 (clustered errors). Benjamini and Hochberg (1995), *JRSS B* 57. Harvey, Liu and Zhu
(2016), "...and the cross-section of expected returns", *RFS* 29 (why many tests need a higher bar).
"""


def am_heatmap(S: pd.DataFrame):
    """Trade types x categories: colour = the category score's t (green: better when high; red: better when low),
    text = top fifth minus bottom fifth in R, * where it matters."""
    d = S[S["status"] != "THIN"].copy()
    if not len(d):
        return None
    d["tc"] = d["t"].clip(-4, 4)
    d["txt"] = [(f"{e:+.2f}" if np.isfinite(e) else "") + ("*" if s_ == "MATTERS" else "") for e, s_ in zip(d["effect"], d["status"])]
    order = [t for t in AM_TYPE_ORDER if t in set(d["type"])]
    cats = [AM_CAT_LABEL.get(c, c) for c in OB_ALPHA_CATS]
    base = alt.Chart(d).encode(x=alt.X("cat_label:N", sort=cats, title=None, axis=alt.Axis(labelAngle=0)),
                               y=alt.Y("type:N", sort=order, title=None))
    rect = base.mark_rect(stroke="#09090e", strokeWidth=2).encode(
        color=alt.Color("tc:Q", scale=alt.Scale(domain=[-4, 0, 4], range=[C_RED, "#1b1b24", C_GREEN]),
                        legend=alt.Legend(title="t (better when high: green)", orient="top")),
        tooltip=["type", "cat_label", "status", alt.Tooltip("effect:Q", format="+.3f", title="top - bottom fifth (R)"),
                 alt.Tooltip("t:Q", format="+.1f"), alt.Tooltip("q:Q", format=".3f"), "n", "lead", "lead_status"])
    text = base.mark_text(fontSize=12).encode(text="txt:N", color=alt.value(C_TEXT))
    return (rect + text).properties(height=34 * len(order) + 40)


def render_am(cfg, ab, bars: Dict[str, pd.DataFrame]) -> None:
    ss = st.session_state
    sec("Alphas by trade: which alpha categories matter for which kind of trade, and why")
    src = cfg["source"]
    orb = ss.get("obx_trades") or (ml_load("orb_trades.pkl") if src == "massive" else None)
    saved = None
    if not ss.get("lg_res") and LG_FILE.exists():
        try:
            saved = memo(("am_lg_file", LG_FILE.stat().st_mtime), lambda: pd.read_parquet(LG_FILE))
        except Exception:
            saved = None
    ev_all = am_collect(ss, orb["rows"] if orb else None, saved)
    if not len(ev_all):
        note("No scored trades yet. This tab reads the trades the lab has built: the Setup ledger (Stocks > Setup "
             "ledger), Bull spreads and Bear spreads (Options) and the breakout model's gap-up trades (Stocks > "
             "Breakout model). Build one or more, then come back.")
        with st.expander("How the alpha map works, and the sources"):
            st.markdown(AM_GUIDE)
        return
    cnt = ev_all.groupby("source").size()
    srcs = list(cnt.index)
    c = st.columns([3, 1])
    pick = c[0].multiselect("Trades from", srcs, default=srcs, key=f"amx_src_{zlib.crc32('|'.join(srcs).encode())}",
                            format_func=lambda s_: f"{s_} ({int(cnt[s_]):,} trades)",
                            help="Every ledger built this session (a new one shows up here, selected, the next time the "
                                 "page reruns or you press Map the alphas).")
    go = c[1].button("Map the alphas", key="amx_go", type="primary")
    sig = (tuple(sorted(pick)), len(ev_all), str(ev_all["date"].max()))
    if go and pick:
        ev = ev_all[ev_all["source"].isin(pick)]
        prog = st.progress(0.0, text="Daily panel for the alphas")
        need0 = ev["lag"] == 0
        if need0.any():
            span = (pd.to_datetime(ev["date"]).max() - pd.to_datetime(ev["date"]).min()).days / 365.25
            years = int(min(max(math.ceil(span) + 1, 2), 6))
            P, lab = (ml_panel(cfg, bars, years, prog) if src in ("massive", "demo") else (None, ""))
            crowd = "the 1,000 most-traded names in the whole market"
            if P is None and ab is not None and ab.get("P") is not None:
                P, lab, crowd = ab["P"], "your universe", "your list"
            if P is None:
                warnbox(f"Alphas by trade: no daily panel to compute the alphas on ({lab}).")
                prog.empty()
                return
            prog.progress(0.3, text=f"Alpha inputs at {int(need0.sum()):,} signal closes ({lab})")
            key_ = ("am_attach", lab, P["close"].shape, str(P["close"].index[-1]),
                    zlib.crc32(pd.util.hash_pandas_object(ev.loc[need0, ["ticker", "date"]], index=False).values.tobytes()))
            ev = memo(key_, lambda: am_attach(P, ev), capacity=4)
        else:
            crowd = "the 1,000 most-traded names"
        prog.progress(0.85, text="Per trade type and alpha")
        T = am_profile(ev)
        Tset = am_profile(ev, "setup_key")
        ss["amx_res"] = {"sig": sig, "T": T, "S": am_summary(T), "Tset": Tset, "n": len(ev),
                         "coverage": float(ev["al_composite"].notna().mean()) if "al_composite" in ev else 0.0,
                         "crowd": crowd, "types": ev.groupby("type").agg(trades=("r", "size"), setups=("setup", "nunique"),
                                                                         R=("r", "mean"), side=("side", "first")).reset_index()}
        prog.empty()
    res = ss.get("amx_res")
    if res is None:
        note("Pick the trades to read and press Map the alphas. Each trade gets the engine's alphas at its signal close, "
             "and each trade type is tested for which categories separate its winners from its losers.")
        with st.expander("How the alpha map works, and the sources"):
            st.markdown(AM_GUIDE)
        return
    if res["sig"] != sig:
        note("The trades changed since this map was made (a ledger was rebuilt or the sources changed): press Map the "
             "alphas to refresh it.")
    T, S = res["T"], res["S"]
    mat = S[S["status"] == "MATTERS"] if len(S) else S
    nb = S[~S["type"].str.startswith("Baseline") & S["t"].notna()].copy() if len(S) else S
    if len(nb):
        nb["_k"] = nb["status"].map({"MATTERS": 0, "MAYBE": 1}).fillna(2)
        nb["_a"] = -nb["t"].abs()
    top = nb.sort_values(["_k", "_a"]).iloc[0] if len(nb) else None
    kpi_row([kpi_html("Trades mapped", f"{res['n']:,}", f"{res['coverage']:.0%} with alpha inputs; crowd: {res['crowd']}"),
             kpi_html("Trade types", int(S["type"].nunique()) if len(S) else 0, "with enough trades to test"),
             kpi_html("Categories that matter", len(mat), "type x category cells passing the bar", "good" if len(mat) else ""),
             kpi_html("Strongest", f"{top['cat_label']}" if top is not None else "none",
                      f"{top['type']}: better when {top['better']}, t {_n(top['t'], np.nan):+.1f}" if top is not None else "")])
    sec("1 · The map: trade types x alpha categories")
    hm = am_heatmap(S) if len(S) else None
    if hm is not None:
        try:
            show_chart(hm.configure_view(strokeWidth=0).configure_axis(labelColor=C_MUTED, titleColor=C_MUTED, gridColor="rgba(0,0,0,0)",
                                                                      labelLimit=260)
                       .configure_legend(labelColor=C_MUTED, titleColor=C_MUTED))
        except Exception:
            show_df(S.pivot_table(index="type", columns="cat_label", values="t"))
    note("Each cell: does the trade do better when the category is high in the crowd (green) or low (red), within "
         "setups, with t clustered by date (colour, capped at 4). The number is the effect in R: trades in the crowd's top "
         "fifth less the bottom fifth, within setups. * = MATTERS (|t| 2.5+, showing in both halves of the history, "
         "BH q 0.10 or less across every cell and alpha). For shorts, better means the short made more.")
    sec("2 · What matters and why, by trade type")
    types = [t for t in AM_TYPE_ORDER if t in set(S["type"])] if len(S) else []
    if not types:
        note("No trade type has enough trades (100 and 30 dates) to test.")
    else:
        default = next((t for t in types if (S[(S["type"] == t)]["status"] == "MATTERS").any()), types[0])
        tsel = st.selectbox("Trade type", types, index=types.index(default), key="amx_type",
                            format_func=lambda t: f"{t} ({int(res['types'].set_index('type').at[t, 'trades']):,} trades)"
                            if t in set(res["types"]["type"]) else t)
        info = res["types"].set_index("type").loc[tsel] if tsel in set(res["types"]["type"]) else None
        side_ = (info["side"] if info is not None else "long")
        note(f"{tsel}: {AM_TYPE_DESC.get(tsel, '')}. {int(info['setups']) if info is not None else 0} setup(s), "
             f"{int(info['trades']) if info is not None else 0:,} trades, average {_n(info['R'] if info is not None else np.nan, np.nan):+.2f}R "
             f"({side_})." + "".join(
                 f" Some of its setups are picked by the {AM_CAT_LABEL[c_].lower()} alphas themselves, so that category's "
                 "range inside them is cut short and its effect there understated."
                 for c_ in sorted({AM_ALPHA_DEFINED[s_] for s_ in AM_ALPHA_DEFINED if AM_TYPES.get(s_) == tsel})))
        St = S[S["type"] == tsel]
        lines = []
        for r_ in St.to_dict("records"):
            mark = {"MATTERS": "**", "MAYBE": ""}.get(r_["best_status"], "")
            lines.append(f"- {mark}{r_['cat_label']}{mark} · *{r_['status'].lower()}*. {_esc(r_['why'])}")
        st.markdown("\n".join(lines))
        P_ = st.column_config.NumberColumn
        drill = T[T["type"] == tsel].copy()
        drill["_a"] = -drill["t"].abs().fillna(0)
        drill = drill.sort_values(["_a"]).drop(columns=["_a"])
        drill["category"] = drill["category"].map(lambda c_: AM_CAT_LABEL.get(c_, c_) if c_ != "ALL" else "Composite")
        drill["better_means"] = [am_side_text(i_, b_) if s_ in ("MATTERS", "MAYBE") else "" for i_, b_, s_ in
                                 zip(drill["input"], drill["better"], drill["status"])]
        cols = [c_ for c_ in ("label", "category", "status", "better", "better_means", "R_hi", "R_lo", "effect", "slope", "t",
                              "q", "halves", "shape", "n", "dates") if c_ in drill]
        with st.expander(f"Every alpha input for {tsel}"):
            show_df(drill[cols], column_config={
                "label": st.column_config.TextColumn("alpha input"), "better": st.column_config.TextColumn("better when"),
                "better_means": st.column_config.TextColumn("which means"),
                "R_hi": P_("avg R, top fifth", format="%+.3f"), "R_lo": P_("avg R, bottom fifth", format="%+.3f"),
                "effect": P_("top less bottom, within setups (R)", format="%+.3f"), "slope": P_("within-setup slope (R)", format="%+.3f"),
                "t": P_("t (by date)", format="%+.1f"), "q": P_("BH q", format="%.3f"),
                "halves": st.column_config.CheckboxColumn("shows in both halves"), "n": P_("trades")})
        Ts = res["Tset"]
        if Ts is not None and len(Ts):
            sets = [s_ for s_, t_ in AM_TYPES.items() if t_ == tsel] + (["orb:5m", "orb:15m", "orb:30m"] if tsel.startswith("Gap-up ORB") else [])
            Tc = Ts[Ts["setup_key"].isin(sets) & Ts["input"].str.startswith("al_cat_")].copy()
            if tsel.startswith("Baseline"):
                src_b = {"Baseline: long ledger": "Setup ledger", "Baseline: bull spreads": "Bull spreads",
                         "Baseline: bear spreads": "Bear spreads"}[tsel]
                Tc = Ts[Ts["setup_key"].str.startswith("base:") & Ts["setup_key"].str.contains(src_b, regex=False)
                        & Ts["input"].str.startswith("al_cat_")].copy()
            if len(Tc):
                Tc["cat"] = Tc["category"].map(lambda c_: AM_CAT_LABEL.get(c_, c_))
                Tc["cell"] = [("" if s_ == "THIN" else f"{t_:+.1f}" + ("*" if s_ == "MATTERS" else "")) for t_, s_ in zip(Tc["t"], Tc["status"])]
                pv = Tc.pivot_table(index="setup_key", columns="cat", values="cell", aggfunc="first").fillna("thin")
                pv.index = [(LG_SETUPS.get(k_.split(" · ")[0], BL_SETUPS.get(k_.split(" · ")[0], BR_SETUPS.get(k_.split(" · ")[0], ("", k_))))[1] or k_)
                            + (f" ({k_.split(' · ')[1]})" if " · " in k_ else "") for k_ in pv.index]
                with st.expander(f"Setup by setup inside {tsel} (t per category; * = matters)"):
                    show_df(pv.reset_index().rename(columns={"index": "setup"}))
    sec("3 · Each category, across every trade")
    if len(S):
        cs = st.radio("Category", [AM_CAT_LABEL.get(c_, c_) for c_ in OB_ALPHA_CATS], horizontal=True, key="amx_cat")
        cc = S[S["cat_label"] == cs].copy()
        cc["_k"] = cc["type"].map({t: i for i, t in enumerate(AM_TYPE_ORDER)})
        cc = cc.sort_values("_k")
        cat_code = cc["category"].iloc[0] if len(cc) else ""
        hi_m, lo_m = AM_CAT_SIDES.get(cat_code, ("", ""))
        note(f"{cs}. High: {hi_m}. Low: {lo_m}.")
        P_ = st.column_config.NumberColumn
        show_df(cc[["type", "side", "status", "better", "effect", "t", "q", "lead", "lead_status", "prior", "prior_check"]],
                column_config={"type": st.column_config.TextColumn("trade type"), "better": st.column_config.TextColumn("better when"),
                               "effect": P_("top less bottom fifth, within setups (R)", format="%+.3f"), "t": P_("t", format="%+.1f"),
                               "q": P_("BH q", format="%.3f"), "lead": st.column_config.TextColumn("leading alpha"),
                               "lead_status": st.column_config.TextColumn("leader"),
                               "prior": st.column_config.TextColumn("the usual reading"),
                               "prior_check": st.column_config.TextColumn("here")})
    note("Descriptive: how each trade's R lined up with the alphas in the ledger's own history, within setups, with the "
         "bar raised for the number of tests. It's not a tested prediction: the breakout model's section 3 runs the "
         "alphas out of sample. A category matters for a trade type when it reliably sorts its winners from its losers; "
         "the reading says which way and what the leading alpha measures.")
    with st.expander("How the alpha map works, and the sources"):
        st.markdown(AM_GUIDE)
