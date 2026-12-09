"""Stocks > RS leaders tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Any, Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_BG, C_MUTED, C_RED, C_TEXT, NC_A, NC_B, NC_MA50, RSX_KEYS, RSX_LEAD, _alt, _esc, _n, _nc_lines, _nc_xscale,
    kpi_html, kpi_row, lg_nw, md, memo, note, period_end_rows, rs_leaders, sec, show_chart, show_df, warnbox,
)


def rs_ic_test(R: Dict[str, Any], h: int = 21, months: int = 48) -> pd.DataFrame:
    """Does each RS read rank next month's returns? Spearman IC across names at each month-end, Newey-West t, the top
    minus bottom quintile, and the IC after months when SPY had fallen 3% or more over 3 months."""
    C, spy = R["C"], R["spy"]
    ends = period_end_rows(C, "M").index[-(months + 1):]
    fwd = C.shift(-h) / C - 1
    spy63 = spy / spy.shift(63) - 1
    sig = {"Resilience on down days": R["res"]["down_alpha"], "IBD-style RS rating": R["ranks"]["IBD"],
           "1-month RS": R["ranks"]["1M"], "Time frames in the top 20%": R["tf"]}
    rows = []
    for name, S in sig.items():
        ics, spreads, dn = [], [], []
        for d in ends:
            s_, f_ = S.loc[d].astype(float), fwd.loc[d]
            ok = s_.notna() & f_.notna()
            if ok.sum() < 30 or s_[ok].nunique() < 3:
                continue
            ic = float(np.corrcoef(s_[ok].rank(), f_[ok].rank())[0, 1])
            sv = s_[ok]
            ics.append(ic)
            spreads.append(float(f_[ok][sv >= sv.quantile(0.8)].mean() - f_[ok][sv <= sv.quantile(0.2)].mean()))
            if _n(spy63.loc[d], 0) <= -0.03:
                dn.append(ic)
        if len(ics) < 6:
            rows.append({"signal": name, "months": len(ics)})
            continue
        mu, se = lg_nw(np.array(ics), 1)
        rows.append({"signal": name, "months": len(ics), "mean IC": mu, "t": mu / se if se else np.nan,
                     "IC above 0": float(np.mean(np.array(ics) > 0)), "top minus bottom fifth, %": float(np.mean(spreads)) * 100,
                     "IC after SPY fell": float(np.mean(dn)) if dn else np.nan, "down months": len(dn)})
    return pd.DataFrame(rows)


RSX_SHOW = {"all": "Everything that passes the liquidity gate", "tf5": "All-timeframe leaders (5 of 5 in the top 20%)",
            "held": "Held up: up during the SPY pullback", "first": "First out: 52-week high before SPY recovered",
            "leads": "RS line at a 252-day high before price", "new": "Emerging or accelerating",
            "resil": "Most resilient fifth on down days"}


RSX_SORT = {"leader": "Leader score (time frames + resilience)", "resilience": "Resilience", "IBD": "IBD-style RS rating",
            "tf": "Time frames in the top 20%", "1M": "1-month RS", "corr_rel": "Pullback vs SPY"}


RSX_GUIDE = """
#### What this tab measures
**Relative strength on five time frames.** Each name's return over 1 week, 1 month, 3, 6 and 12 months is ranked
against the whole loaded universe every day, 1 to 99, the way IBD ranks its RS rating; the IBD-style rating
(0.4 x 3-month + 0.2 x each of the 6, 9 and 12-month changes) is the summary. "Time frames in the top 20%" counts how many
of the five horizons rank 80 or better: a 5 is a leader on every clock, a stock with only the 1-week and 1-month boxes
lit is a bounce, not a leader. Trend labels: *emerging* (top 20% over 1 and 3 months, not yet over 12), *accelerating*
(rank rising from 6 months to 3 to 1), *fading* (a 12-month leader below the median this month).

**RS line.** Stock divided by SPY. A 252-day RS-line high while price is still below its own high is O'Neil's leading
tell. Mansfield RS (Weinstein) is the RS line against its 52-week average: above zero and rising belongs in Stage 2.

**Resilience.** On every day SPY fell over the last 63 sessions, how much better the stock did than its *up-day* beta
implies, summed. Up-day and down-day betas come from the prior 252 sessions (SPY up days and down days separately). A
name that rises like a 1.5-beta stock and falls like a 0.5-beta one scores high; a utility that falls as little as it
rises scores about zero. That is the point: a raw "held up" list is mostly low-beta defensives, and stocks with low
downside beta have earned less, not more, on average (Ang, Chen & Xing 2006). What you want is upside participation with
downside that the market's selling can't shake out. Down-day capture is the raw version (under 1 = falls less than SPY). The resilience score averages the ranks of the beta-adjusted read, down-day
capture and the stock's change through the latest SPY pullback against SPY's.

**The pullback window.** By default the deepest SPY decline of the last six months: its peak, then the low after it. *Held
up* means up over that stretch; *first out* means a 52-week closing high after the low while SPY was still below its
peak (leaders come out of corrections first). Pick custom dates to study a specific correction.

**History check.** Each read's rank correlation with the next month's return across your universe at each month-end
(Spearman IC), with a Newey-West t, the top-minus-bottom fifth, and the IC after months when SPY had fallen 3% or more.
Your list was chosen today, so a positive number here is flattered by hindsight; the Setup ledger's whole-market mode
records both "RS time frames" and "resilience" for every trade without that bias (split by them there).

**Caveats.** After sharp declines the first leg of a rebound is often led by the biggest losers (momentum crashes,
Daniel & Moskowitz 2016), so resilient leaders can lag right at the turn and then take over. Momentum itself is the
best-documented anomaly (Jegadeesh & Titman 1993), and nearness to the 52-week high carries much of it (George & Hwang
2004).

#### Sources
William O'Neil, *How to Make Money in Stocks* · Stan Weinstein, *Secrets for Profiting in Bull and Bear Markets* ·
Jegadeesh & Titman (1993), Returns to Buying Winners and Selling Losers, *Journal of Finance* · George & Hwang (2004),
The 52-Week High and Momentum Investing, *Journal of Finance* · Ang, Chen & Xing (2006), Downside Risk, *Review of
Financial Studies* · Daniel & Moskowitz (2016), Momentum Crashes, *Journal of Financial Economics* · Frazzini & Pedersen
(2014), Betting Against Beta, *Journal of Financial Economics* · Blitz, Huij & Martens (2011), Residual Momentum,
*Journal of Empirical Finance*
"""


def render_rs_leaders(cfg, uni: pd.DataFrame, ab, bench_bars: Dict[str, pd.DataFrame]) -> None:
    if ab is None or "SPY" not in bench_bars:
        warnbox("RS leaders needs the universe panel (10+ names) and SPY.")
        return
    C, V = ab["P"]["close"], ab["P"]["volume"]
    spy = bench_bars["SPY"]["close"]
    c = st.columns([1.6, 1.6, 1, 1, 1.6])
    wmode = c[0].radio("Pullback window", ["auto", "custom"], horizontal=True, key="rsx_wmode",
                       format_func={"auto": "Auto (deepest in 6 months)", "custom": "Custom dates"}.get)
    window = None
    if wmode == "custom":
        d1 = C.index[-1].date()
        rng = c[1].date_input("From / to", value=(C.index[-64].date(), d1), min_value=C.index[0].date(), max_value=d1,
                              key="rsx_dates")
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            window = {"start": rng[0], "end": rng[1]}
    px_min = c[2].number_input("Min price", 0.0, 1000.0, 10.0, 1.0, key="rsx_px")
    dv_min = c[3].number_input("Min $ vol (M)", 0.0, 1000.0, 10.0, 1.0, key="rsx_dv")
    show = c[4].selectbox("Show", list(RSX_SHOW), format_func=RSX_SHOW.get, key="rsx_show")
    wkey = (str(window["start"]), str(window["end"])) if window else ("auto",)
    R = memo(("rsx", str(ab["asof"]), C.shape, str(spy.index[-1])) + wkey, lambda: rs_leaders(C, V, spy, uni, window))
    ic = memo(("rsx_ic", str(ab["asof"]), C.shape, str(spy.index[-1])) + wkey, lambda: rs_ic_test(R))
    T, cw = R["T"], R["cw"]
    liq = T[(T["close"] >= px_min) & (T["dv_m"].fillna(0) >= dv_min)]
    masks = {"all": pd.Series(True, index=liq.index), "tf5": liq["tf"] >= 5,
             "held": liq["corr_chg"] > 0 if "corr_chg" in liq else pd.Series(False, index=liq.index),
             "first": liq["first_out"].astype(bool) if "first_out" in liq else pd.Series(False, index=liq.index),
             "leads": liq["rs_leads"].astype(bool), "new": liq["trend"].isin(["EMERGING", "ACCELERATING"]),
             "resil": liq["resilience"] >= liq["resilience"].quantile(0.8)}
    # ---- headline
    if cw:
        still = cw["trough"] == R["asof"]
        cw_sub = (f"{cw['peak']:%b %d} to {cw['trough']:%b %d} ({cw['sessions']} sessions); "
                  + ("still at its low" if still else f"{cw['since']:+.1%} since" + (", back at the high" if cw["recovered"] else "")))
        k0 = kpi_html("SPY pullback" + (" (custom)" if cw["custom"] else ""), f"{cw['depth']:+.1%}", cw_sub, "bad" if cw["depth"] <= -0.08 else "warn")
    else:
        k0 = kpi_html("SPY pullback", "none", "no decline deeper than 3% in six months; resilience uses down days only", "good")
    ric = ic.set_index("signal").reindex(["Resilience on down days"]) if len(ic) else pd.DataFrame()
    ic_v = _n(ric["mean IC"].iloc[0], np.nan) if len(ric) and "mean IC" in ric else np.nan
    ic_t = _n(ric["t"].iloc[0], np.nan) if len(ric) and "t" in ric else np.nan
    n_liq = len(liq)
    kpi_row([k0,
             kpi_html("All-timeframe leaders", int((liq["tf"] >= 5).sum()), f"5 of 5 horizons in the top 20%, of {n_liq:,} liquid names", "good"),
             kpi_html("RS line at a 252-day high", int(liq["rs_nh252"].sum()), f"{int(liq['rs_leads'].sum())} before price (the leading tell)", "info"),
             kpi_html("Held up", int(masks["held"].sum()) if cw else "n/a", "up while SPY pulled back" if cw else "no pullback to test", ""),
             kpi_html("First out", int(masks["first"].sum()) if cw else "n/a",
                      "52-week high before SPY got back to its peak" if cw else "no pullback to test", "good" if cw and masks["first"].sum() else ""),
             kpi_html("Does resilience predict here?", f"IC {ic_v:+.3f}" if np.isfinite(ic_v) else "n/a",
                      f"t {ic_t:+.1f} over {int(_n(ric['months'].iloc[0], 0)) if len(ric) else 0} months (next-month rank correlation)",
                      "good" if ic_t >= 2 else "warn" if np.isfinite(ic_t) and ic_t <= -2 else "")])
    sort = st.selectbox("Sort by", [k for k in RSX_SORT if k in T], format_func=RSX_SORT.get, key="rsx_sort")
    view = liq[masks[show].reindex(liq.index).fillna(False).astype(bool)].sort_values(sort, ascending=False)
    if view.empty:
        note("No names match. Loosen the liquidity gate or pick another view.")
        return
    # ---- 1. leaders across time frames (heat grid)
    sec("Leaders across time frames")
    top = view.head(30)
    cols_g = RSX_KEYS + ["IBD", "resilience"]
    lab_g = {**{k: k for k in RSX_KEYS}, "IBD": "IBD-style", "resilience": "Resilience"}
    G = top[cols_g].rename(columns=lab_g).reset_index().rename(columns={"index": "symbol"})
    G = G.rename(columns={G.columns[0]: "symbol"}).melt("symbol", var_name="frame", value_name="rank")
    G["txt"] = G["rank"].map(lambda v: "" if not np.isfinite(v) else f"{v:.0f}")
    G["industry"] = G["symbol"].map(T["industry"])
    G["trend"] = G["symbol"].map(T["trend"])
    order_s, order_f = list(top.index), [lab_g[k] for k in cols_g]
    base = alt.Chart(G).encode(x=alt.X("frame:N", sort=order_f, title=None, axis=alt.Axis(orient="top", labelAngle=0)),
                               y=alt.Y("symbol:N", sort=order_s, title=None, axis=alt.Axis(labelOverlap=False)))
    cells = base.mark_rect(stroke=C_BG, strokeWidth=1.5).encode(
        color=alt.Color("rank:Q", scale=alt.Scale(domain=[1, 50, 99], range=["#16223a", "#2f5ea8", "#86b6ef"], interpolate="lab"),
                        legend=alt.Legend(orient="bottom", title="rank across the universe, 1-99", direction="horizontal",
                                          gradientLength=220, titleLimit=400, labelFontSize=10, titleFontSize=11)),
        tooltip=["symbol", "industry", "trend", "frame", alt.Tooltip("rank:Q", format=".0f")])
    txt = base.mark_text(fontSize=10, font="Fira Code, monospace").encode(
        text="txt:N", color=alt.condition(alt.datum.rank >= 70, alt.value(C_BG), alt.value(C_TEXT)))
    c1, c2 = st.columns([3, 2])
    with c1:
        show_chart(_alt(cells + txt, 22 * len(top) + 90))
    with c2:
        tt = top[["trend", "tf", "industry"]].copy()
        tt["trend"] = tt["trend"].replace("", "·")
        show_df(tt.reset_index().rename(columns={"index": "symbol"}), height=22 * len(top) + 90,
                column_config={"tf": st.column_config.NumberColumn("frames ≥ 80", format="%.0f"),
                               "trend": st.column_config.TextColumn("trend", width="medium")})
    # ---- 2. resilience map
    sec("Who held up, and who leads now")
    xcol, xt = (("corr_rel", "change through the SPY pullback minus SPY's, points") if cw else
                ("down_alpha", "down-day return beyond what its up-day beta implies, last 63 sessions, %"))
    M = liq.dropna(subset=[xcol, "IBD"]).copy()
    fo_ = M["first_out"].astype(bool) if "first_out" in M else pd.Series(False, index=M.index)
    M["group"] = np.where(fo_, "first out", np.where(M["rs_leads"].astype(bool), "RS line leads price", "other"))
    M["sym"] = M.index
    dom = ["first out", "RS line leads price", "other"]
    pts = alt.Chart(M).mark_circle(stroke=C_BG, strokeWidth=0.8).encode(
        x=alt.X(f"{xcol}:Q", title=xt, scale=alt.Scale(zero=False)), y=alt.Y("IBD:Q", title="IBD-style RS rating", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("group:N", scale=alt.Scale(domain=dom, range=[NC_B, NC_A, "#3a3a4a"]),
                        legend=alt.Legend(orient="top", title=None, labelFontSize=11, labelLimit=200)),
        size=alt.Size("tf:Q", scale=alt.Scale(domain=[0, 5], range=[18, 170]),
                      legend=alt.Legend(orient="top", title="frames ≥ 80", labelFontSize=11, titleFontSize=11,
                                        symbolFillColor=C_MUTED, symbolStrokeColor=C_MUTED)),
        opacity=alt.condition(alt.datum.group == "other", alt.value(0.55), alt.value(0.95)),
        tooltip=["sym", "industry", "trend", alt.Tooltip(f"{xcol}:Q", format="+.1f"), alt.Tooltip("IBD:Q", format=".0f"),
                 alt.Tooltip("resilience:Q", format=".0f"), alt.Tooltip("beta:Q", format=".2f"), alt.Tooltip("tf:Q", format=".0f")])
    lbl = alt.Chart(M.sort_values("leader", ascending=False).head(14)).mark_text(dx=8, dy=-7, fontSize=10, color=C_TEXT,
                                                                                  align="left").encode(x=f"{xcol}:Q", y="IBD:Q", text="sym:N")
    rules = (alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="v:Q") +
             alt.Chart(pd.DataFrame({"v": [RSX_LEAD]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y="v:Q"))
    show_chart(_alt(alt.layer(pts, lbl, rules), 380))
    note("Right of zero = did better than SPY through the pullback (or beat its beta on down days); above 80 = top fifth "
         "on the IBD-style rating. Bigger dots lead on more time frames. Labels: the top 14 by leader score.")
    # ---- 3. one name
    sec("One name: price, RS line and rank history")
    pick = st.selectbox("Name", list(view.index[:200]), key="rsx_pick")
    n_ = 252
    cp = R["C"][pick].iloc[-n_:]
    sp = R["spy"].iloc[-n_:]
    dd_ = pd.DataFrame({"close": cp, "50-day": R["C"][pick].rolling(50).mean().iloc[-n_:]})
    rsl = (cp / sp)
    rsl = rsl / rsl.iloc[0] * 100
    rk = pd.DataFrame({"1M": R["ranks"]["1M"][pick].iloc[-n_:], "3M": R["ranks"]["3M"][pick].iloc[-n_:],
                       "12M": R["ranks"]["12M"][pick].iloc[-n_:]}).astype(float)
    dom_ = (cp.index[0], cp.index[-1])
    shade = []
    if cw and cw["peak"] >= cp.index[0]:
        shade = [alt.Chart(pd.DataFrame({"start": [cw["peak"]], "end": [cw["trough"]]})).mark_rect(color=C_RED, opacity=0.13).encode(
            x=alt.X("start:T", scale=_nc_xscale()), x2="end:T")]
    r_ = T.loc[pick]
    head = (f"{pick} · {r_['industry'] or 'no industry'} · {r_['trend'].lower() or 'no trend label'} · IBD-style {r_['IBD']:.0f}, "
            f"{r_['tf']:.0f} of 5 time frames in the top 20%, resilience {r_['resilience']:.0f}, beta {r_['beta']:.2f}")
    md(f"<div class='note' style='color:var(--text)'>{_esc(head)}</div>")
    show_chart(_alt(alt.layer(*shade, _nc_lines(dd_, ["close", "50-day"], [C_TEXT, NC_MA50], "Price (log) with the 50-day; red band = SPY pullback",
                                                 dom=dom_, log=True, legend=True)), 230))
    rdf = pd.DataFrame({"RS line": rsl})
    nh = (R["rs"][pick] >= R["rs"][pick].rolling(252, min_periods=200).max() * 0.99999).iloc[-n_:]
    dots = pd.DataFrame({"date": rsl.index[nh.to_numpy()], "value": rsl[nh].to_numpy()})
    rs_layers = [*shade, _nc_lines(rdf, ["RS line"], [NC_A], "RS line vs SPY (rebased to 100); dots = 252-day RS-line highs", dom=dom_, fmt=".1f")]
    if len(dots):
        rs_layers.append(alt.Chart(dots).mark_circle(size=34, color=NC_A, stroke=C_BG, strokeWidth=1).encode(
            x=alt.X("date:T", scale=_nc_xscale()), y="value:Q"))
    show_chart(_alt(alt.layer(*rs_layers), 170))
    show_chart(_alt(_nc_lines(rk, ["1M", "3M", "12M"], [NC_A, NC_B, "#199e70"], "RS rank history, 1-99 (dashed line = 80)",
                              dom=dom_, rules=[(RSX_LEAD, False)], fmt=".0f", legend=True), 190))
    # ---- 4. groups
    Gr = R["groups"]
    if len(Gr):
        sec("Industry groups (median member, 3+ names)")
        gg = Gr.head(15).reset_index()
        bars_ = alt.Chart(gg, title="Strongest groups by median IBD-style rating").mark_bar(color=NC_B, cornerRadiusEnd=3, size=13).encode(
            y=alt.Y("industry:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            x=alt.X("ibd:Q", title=None, scale=alt.Scale(domain=[0, 100])),
            tooltip=["industry", "n", alt.Tooltip("ibd:Q", format=".0f", title="median IBD-style"),
                     alt.Tooltip("resilience:Q", format=".0f", title="median resilience"), "leaders"])
        gl = alt.Chart(gg).mark_text(align="left", dx=4, color=C_TEXT, fontSize=10).encode(
            y=alt.Y("industry:N", sort=None), x="ibd:Q", text=alt.Text("ibd:Q", format=".0f"))
        c1, c2 = st.columns([3, 2])
        with c1:
            show_chart(_alt(bars_ + gl, 24 * len(gg) + 50))
        with c2:
            show_df(gg[["industry", "n", "ibd", "resilience", "leaders"]], height=24 * len(gg) + 50,
                    column_config={"ibd": st.column_config.NumberColumn("IBD", format="%.0f"),
                                   "resilience": st.column_config.NumberColumn("resil.", format="%.0f")})
    # ---- 5. table
    sec(f"Table: {RSX_SHOW[show].lower()} ({len(view):,} names)")
    keep = ["name", "industry", "trend", *RSX_KEYS, "IBD", "tf", "resilience", "leader", "beta", "beta_up", "beta_down",
            "down_alpha", "down_capture",
            "corr_chg", "corr_rel", "corr_dd", "since_low", "first_out", "first_out_date", "rs_nh252", "rs_leads", "mansfield",
            "mansfield_up", "above50", "above200", "from_hi", "close", "dv_m"]
    keep = [k for k in keep if k in view and not (k == "name" and not view["name"].astype(bool).any())]
    tab = view[keep].reset_index().rename(columns={"index": "symbol"})
    tab = tab.rename(columns={tab.columns[0]: "symbol"})
    N_, B_ = st.column_config.NumberColumn, st.column_config.CheckboxColumn
    show_df(tab, height=min(520, 40 + 35 * len(tab)), column_config={"trend": st.column_config.TextColumn("trend", width="medium"),
        **{k: N_(k, format="%.0f") for k in RSX_KEYS}, "IBD": N_("IBD-style", format="%.0f"), "tf": N_("frames ≥ 80", format="%.0f"),
        "resilience": N_("resilience", format="%.0f"), "leader": N_("leader", format="%.0f"), "beta": N_(format="%.2f"),
        "beta_up": N_("up-day beta", format="%.2f"), "beta_down": N_("down-day beta", format="%.2f"),
        "down_alpha": N_("down-day excess vs up beta %", format="%+.1f"), "down_capture": N_("down capture", format="%.2f"),
        "corr_chg": N_("pullback %", format="%+.1f"), "corr_rel": N_("vs SPY, pts", format="%+.1f"),
        "corr_dd": N_("max drawdown %", format="%+.1f"), "since_low": N_("since SPY low %", format="%+.1f"),
        "first_out": B_("first out"), "first_out_date": "first-out date", "rs_nh252": B_("RS NH 252"), "rs_leads": B_("RS leads price"),
        "mansfield": N_("Mansfield RS", format="%+.1f"), "mansfield_up": B_("Mansfield rising"), "above50": B_("> 50d"),
        "above200": B_("> 200d"), "from_hi": N_("from 52w high %", format="%+.1f"), "close": N_(format="%.2f"),
        "dv_m": N_("$ vol (M)", format="%.0f")})
    a_, b_, _ = st.columns([1, 1, 2])
    a_.download_button("Download table (CSV)", tab.to_csv(index=False), "rs_leaders.csv", "text/csv", key="rsx_dl")
    b_.download_button(f"Watchlist ({min(len(view), 100)})", "\n".join(view.index[:100]), "rs_leaders.txt", "text/plain",
                       key="rsx_wl", help="Top 100 in the current sort, one symbol per line: paste into a Barchart watchlist.")
    # ---- 6. history check
    sec("Does it work in your universe? (next-month rank correlation at each month-end)")
    if len(ic):
        show_df(ic, column_config={"mean IC": N_(format="%+.3f"), "t": N_(format="%+.1f"), "IC above 0": N_(format="percent"),
                                   "top minus bottom fifth, %": N_(format="%+.2f"), "IC after SPY fell": N_(format="%+.3f"),
                                   "down months": N_(format="%d")})
        note("An IC of +0.03 to +0.05 held for years is a useful signal in equities; |t| under 2 is noise. Your list was "
             "picked today, which flatters these numbers; the Setup ledger's whole-market mode records 'RS time frames' "
             "and 'resilience' for every trade without that hindsight, so split it by them for the honest test.")
    with st.expander("What the RS leaders tab measures, how to read it, and the sources"):
        st.markdown(RSX_GUIDE)
