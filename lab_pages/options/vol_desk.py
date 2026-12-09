"""Options > Vol desk tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
import os
from concurrent.futures import as_completed, ThreadPoolExecutor
from datetime import date, datetime
from typing import Any, Dict, List

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BLUE, C_GREEN, C_MUTED, C_RED, C_TEXT, UNIVERSE_DAYS, VOLDESK_HISTORY, _alt, _clean_ticker, _n,
    earnings_history, extract_contract, fetch_chain, get_bars, iv_rank, kpi_html, kpi_row, last_completed_session,
    line_chart, memo, note, pct, sec, show_chart, show_df, vol_desk_name, warnbox,
)


def vol_buckets(df: pd.DataFrame) -> pd.Series:
    """Cross-sectional rich / cheap / fair on VRP within the names scanned."""
    v = df["vrp_log"]
    if v.notna().sum() < 4:
        return pd.Series("n/a", index=df.index)
    z = (v - v.mean()) / v.std()
    return pd.Series(np.where(z >= 0.75, "RICH", np.where(z <= -0.75, "CHEAP", "FAIR")), index=df.index).where(v.notna(), "n/a")


VOL_CALL_COLOR = {"OWN PREMIUM": "#5b8dee", "DEBIT SPREAD": "#7a7060", "SELL PREMIUM": "#f5a623", "n/a": "#4a4a5a"}


NORMAL_P1, NORMAL_P2 = 0.3173, 0.0455        # P(|z| > 1), P(|z| > 2)


def vol_structure_call(df: pd.DataFrame) -> pd.DataFrame:
    """Goyal & Saretto (2009): sort names on realized minus implied vol. The top of the sort (realized above implied)
    is where options are cheap to how the stock moves, the bottom where they are rich; the long-short spread earned a
    significant monthly return. Measured here as ln(RV 1m / IV 1m) and ranked within the scan (quintiles from 10
    names, terciles below). Flags: steep put smirk (Xing, Zhang & Zhao 2010: those stocks trail), rich OTM calls
    (Boyer & Vorkink 2014: high-skew options earn less, so sell that leg), an event in the term structure, and fat
    tails (2-sd 21-day moves more often than a normal curve allows: the Bender and Mai lens)."""
    out = pd.DataFrame(index=df.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        gs = np.log(df["rv21"].astype(float) / df["iv1m"].astype(float))
    gs = gs.where(np.isfinite(gs))
    out["rv_iv"] = gs
    n = int(gs.notna().sum())
    q = 5 if n >= 10 else 3
    rk = gs.rank(pct=True)
    out["rv_iv_rank"] = rk
    ps = df["put_skew"].astype(float).rank(pct=True) if "put_skew" in df else pd.Series(np.nan, index=df.index)
    cs = df["call_skew"].astype(float).rank(pct=True) if "call_skew" in df else pd.Series(np.nan, index=df.index)
    tail = (df["p2_hist"].astype(float) / NORMAL_P2) if "p2_hist" in df else pd.Series(np.nan, index=df.index)
    out["tail_ratio"] = tail
    calls, flags = [], []
    for sym in df.index:
        r_ = rk.get(sym)
        if n < 3 or not np.isfinite(_n(r_, np.nan)):
            calls.append("n/a")
        elif r_ > 1 - 1 / q:
            calls.append("OWN PREMIUM")
        elif r_ <= 1 / q:
            calls.append("SELL PREMIUM")
        else:
            calls.append("DEBIT SPREAD")
        f = []
        if _n(ps.get(sym), 0) >= 0.8 and n >= 5:
            f.append("steep put smirk: these names trail (Xing-Zhang-Zhao)")
        if _n(cs.get(sym), 0) >= 0.8 and n >= 5:
            f.append("rich OTM calls: spread them, don't buy them naked (Boyer-Vorkink)")
        if "event_exp" in df and isinstance(df.at[sym, "event_exp"], str) and df.at[sym, "event_exp"]:
            f.append(f"event priced {df.at[sym, 'event_exp']}")
        if _n(tail.get(sym), 0) >= 1.5:
            f.append(f"fat tails: 2-sd moves {_n(tail.get(sym)):.1f}x the normal rate")
        flags.append("; ".join(f))
    out["vol_call"] = calls
    out["flags"] = flags
    return out


def archive_voldesk(rows: List[Dict[str, Any]]) -> None:
    keep = ["sym", "spot", "iv1m", "iv3m", "iv6m", "term_6m_1m", "rv21", "vrp_log", "put_skew", "call_skew", "move_1m"]
    new = pd.DataFrame([{**{k: r.get(k) for k in keep}, "date": last_completed_session().isoformat()} for r in rows])
    try:
        old = pd.read_csv(VOLDESK_HISTORY)
    except Exception:
        old = pd.DataFrame()
    allr = pd.concat([old, new], ignore_index=True).drop_duplicates(["date", "sym"], keep="last")
    VOLDESK_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    tmp = VOLDESK_HISTORY.with_suffix(".tmp")
    allr.to_csv(tmp, index=False)
    os.replace(tmp, VOLDESK_HISTORY)


def render_voldesk(cfg, ab, bars, bench_bars, hvs) -> None:
    src = cfg["source"]
    if src not in ("massive", "demo"):
        warnbox("The vol desk reads option chains: choose Massive or Demo.")
        return
    snap = ab["snap"] if ab else pd.DataFrame()
    scr = st.session_state.get("screener_names") or []
    c = st.columns([1.5, 1, 2.3, 1])
    pick = c[0].radio("Names", ["screener", "top", "list"], key="vd_src",
                      format_func={"screener": f"Screener results ({len(scr)})", "top": "Top composite", "list": "My list"}.get)
    n_top = int(c[1].number_input("How many", 5, 80, 20, 5, key="vd_n"))
    txt = c[2].text_input("My list", "NVDA, AAPL, TSLA, AMD, META", key="vd_txt", disabled=pick != "list")
    with_idx = c[3].checkbox("Add SPY, QQQ, IWM", True, key="vd_idx")
    if pick == "screener":
        names = scr[:n_top]
    elif pick == "top" and len(snap):
        names = list(snap["composite"].dropna().sort_values(ascending=False).index[:n_top])
    else:
        names = [t for t in (_clean_ticker(x) for x in txt.split(",")) if t][:n_top]
    if with_idx:
        names = list(dict.fromkeys(names + ["SPY", "QQQ", "IWM"]))
    if st.button(f"Scan {len(names)} chains", key="vd_go"):
        need = [t for t in names if t not in bars and t not in bench_bars]
        extra, _ = get_bars(need, UNIVERSE_DAYS, src, cfg["key"], cfg["drop_partial"]) if need else ({}, {})

        def one(t):
            df = bars.get(t) if t in bars else (bench_bars.get(t) if t in bench_bars else extra.get(t))
            if df is None:
                return t, None, "no daily bars"
            spot = float(df["close"].iloc[-1])
            hv = _n(np.log(df["close"]).diff().iloc[-20:].std() * math.sqrt(252), 0.3)
            try:
                raw = fetch_chain(t, 200, src, cfg["key"], spot, hv, cfg["strip"], band=0.25)
                cons = [x for x in (extract_contract(r, date.today()) for r in raw) if x]
                sp = next((x["spot"] for x in cons if x["spot"]), None) or spot
                return t, vol_desk_name(t, cons, sp, df["close"]), None
            except Exception as e:
                return t, None, f"{type(e).__name__}: {e}"

        rows, errs, prog = [], [], st.progress(0.0, text="Chains")
        with ThreadPoolExecutor(max_workers=1 if src == "demo" else 4) as ex:
            futs = [ex.submit(one, t) for t in names]
            for i, f in enumerate(as_completed(futs), 1):
                t, r, err = f.result()
                if r:
                    rows.append(r)
                elif err:
                    errs.append(f"{t}: {err}")
                prog.progress(i / max(1, len(names)), text=f"Chains {i}/{len(names)}")
        prog.empty()
        if rows and src == "massive":
            try:
                archive_voldesk(rows)
            except Exception:
                pass
        st.session_state["vd_res"] = {"rows": rows, "errors": errs, "as_of": datetime.now().isoformat(timespec="seconds")}
    res = st.session_state.get("vd_res")
    if not res or not res["rows"]:
        note("Measurement, not prediction: for each name the desk reads one chain snapshot and the daily bars, then shows "
             "expected moves, implied vs realized vol, skew, term structure, implied forward vols and any earnings-style "
             "event priced into the term structure. Each scan is archived so IV rank builds day by day.")
        for e in (res or {}).get("errors", [])[:6]:
            st.caption(e)
        return
    rows = res["rows"]
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (pd.DataFrame, pd.Series, dict))} for r in rows]).set_index("sym")
    df["bucket"] = vol_buckets(df)
    ranks = {s: iv_rank(s, df.at[s, "iv1m"]) for s in df.index}
    df["iv_rank"] = [ranks[s][0] for s in df.index]
    df["iv_pct"] = [ranks[s][1] for s in df.index]
    df["hist_days"] = [ranks[s][2] for s in df.index]
    df = df.join(vol_structure_call(df))

    sec("Scanner")
    kpi_row([kpi_html("Names", len(df), f"scanned {res['as_of']}"),
             kpi_html("Rich (VRP)", int((df["bucket"] == "RICH").sum()), "implied well above realized vs the group", "warn"),
             kpi_html("Cheap (VRP)", int((df["bucket"] == "CHEAP").sum()), "implied near or under realized vs the group", "info"),
             kpi_html("Events priced", int(df["event_exp"].notna().sum()), "a forward-variance jump in the term structure"),
             kpi_html("IV history", f"{int(df['hist_days'].max())} days", "IV rank needs 20+ archived days")])
    cols = ["spot", "bucket", "iv1m", "rv21", "rv21_pct", "vrp_log", "iv_rv", "iv3m", "iv6m", "term_6m_1m", "put_skew",
            "call_skew", "move_1w", "move_1m", "move_1m_pct_hist", "event_exp", "event_move", "iv_rank", "iv_pct"]
    P_ = st.column_config.NumberColumn
    disp = df[cols].copy()
    disp["put_skew"] = disp["put_skew"] * 100
    disp["call_skew"] = disp["call_skew"] * 100
    show_df(disp.sort_values("vrp_log", ascending=False).reset_index(), height=min(520, 40 + 35 * len(df)), column_config={
        "spot": P_(format="%.2f"), "iv1m": P_("IV 1m", format="percent"), "rv21": P_("RV 1m", format="percent"),
        "rv21_pct": P_("RV pct (5y)", format="percent"), "vrp_log": P_("VRP ln(IV/RV)", format="%+.2f"),
        "iv_rv": P_("IV/RV", format="%.2f"), "iv3m": P_("IV 3m", format="percent"), "iv6m": P_("IV 6m", format="percent"),
        "term_6m_1m": P_("6m/1m", format="%.2f"), "put_skew": P_("put skew %", format="%+.1f"),
        "call_skew": P_("call skew %", format="%+.1f"), "move_1w": P_("1w move ±", format="percent"),
        "move_1m": P_("1m move ±", format="percent"), "move_1m_pct_hist": P_("1m move pct of history", format="percent"),
        "event_exp": st.column_config.TextColumn("event expiry"), "event_move": P_("event move ±", format="percent"),
        "iv_rank": P_("IV rank", format="percent"), "iv_pct": P_("IV pct", format="percent")})
    c1, c2 = st.columns(2)
    d = df.reset_index()
    with c1:
        ch = alt.Chart(d.dropna(subset=["rv21_pct", "vrp_log"]), title="Real vol: realized-vol percentile vs VRP").mark_circle(size=80).encode(
            x=alt.X("rv21_pct:Q", title="1m realized vol percentile (own 5y)", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("vrp_log:Q", title="VRP = ln(IV 1m / RV 1m)"),
            color=alt.Color("bucket:N", scale=alt.Scale(domain=["RICH", "FAIR", "CHEAP", "n/a"], range=[C_ACCENT, C_MUTED, C_BLUE, C_MUTED]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["sym", alt.Tooltip("iv1m:Q", format=".1%"), alt.Tooltip("rv21:Q", format=".1%"), alt.Tooltip("vrp_log:Q", format="+.2f")])
        lab = alt.Chart(d.dropna(subset=["rv21_pct", "vrp_log"])).mark_text(dx=8, dy=-7, color=C_TEXT, fontSize=10).encode(
            x="rv21_pct:Q", y="vrp_log:Q", text="sym")
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y="y:Q")
        show_chart(_alt(ch + lab + zero, 340))
    with c2:
        ch = alt.Chart(d.dropna(subset=["iv1m", "term_6m_1m"]), title="Level vs slope: 1m IV vs 6m/1m term ratio").mark_circle(size=80, color=C_ACCENT).encode(
            x=alt.X("iv1m:Q", title="1m ATM IV", axis=alt.Axis(format="%")), y=alt.Y("term_6m_1m:Q", title="6m / 1m IV", scale=alt.Scale(zero=False)),
            tooltip=["sym", alt.Tooltip("iv1m:Q", format=".1%"), alt.Tooltip("term_6m_1m:Q", format=".2f")])
        lab = alt.Chart(d.dropna(subset=["iv1m", "term_6m_1m"])).mark_text(dx=8, dy=-7, color=C_TEXT, fontSize=10).encode(
            x="iv1m:Q", y="term_6m_1m:Q", text="sym")
        one = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y="y:Q")
        show_chart(_alt(ch + lab + one, 340))
    note("VRP above zero means options price more movement than the name has just delivered. Rich, cheap and fair are "
         "relative to the names on this scan (VRP z-score beyond ±0.75), Moontower's cross-sectional lens. A rich VRP with "
         "realized vol already high is a crowded fear premium; a cheap VRP with realized vol low says the market expects "
         "quiet to continue. Term ratio below 1 means near-term fear is priced above later fear (often an event).")

    sec("Structure call: realized vs implied, then the tails (Goyal & Saretto)")
    nn = int(df["rv_iv"].notna().sum())
    n_own, n_sell = int((df["vol_call"] == "OWN PREMIUM").sum()), int((df["vol_call"] == "SELL PREMIUM").sum())
    kpi_row([kpi_html("Own premium", n_own, "realized well above implied: long vega", "info" if n_own else ""),
             kpi_html("Debit spread", int((df["vol_call"] == "DEBIT SPREAD").sum()), "vol near fair: mostly delta"),
             kpi_html("Sell premium", n_sell, "implied well above realized: short vega", "warn" if n_sell else ""),
             kpi_html("Fat tails", int((df["tail_ratio"] >= 1.5).sum()), "2-sd 21-day moves at 1.5x the normal rate or more"),
             kpi_html("Sort", f"{'quintiles' if nn >= 10 else 'terciles'} of {nn}", "ln(RV 1m / IV 1m), within this scan")])
    vt = df.reset_index()[["sym", "vol_call", "rv_iv", "rv_iv_rank", "iv1m", "rv21", "put_skew", "call_skew", "p1_hist",
                           "p2_hist", "tail_ratio", "flags"]].sort_values("rv_iv", ascending=False)
    show_df(vt.assign(put_skew=vt["put_skew"] * 100, call_skew=vt["call_skew"] * 100), height=min(520, 40 + 35 * len(vt)),
            column_config={"vol_call": st.column_config.TextColumn("vol call"), "rv_iv": P_("ln(RV / IV)", format="%+.2f"),
                           "rv_iv_rank": P_("rank", format="percent"), "iv1m": P_("IV 1m", format="percent"),
                           "rv21": P_("RV 1m", format="percent"), "put_skew": P_("put skew %", format="%+.1f"),
                           "call_skew": P_("call skew %", format="%+.1f"),
                           "p1_hist": P_("21d moves > 1 sd", format="percent"), "p2_hist": P_("21d moves > 2 sd", format="percent"),
                           "tail_ratio": P_("2-sd rate vs normal", format="%.1fx"), "flags": st.column_config.TextColumn("flags", width="large")})
    dv = df.reset_index().dropna(subset=["rv_iv", "put_skew"]).assign(put_skew_pct=lambda x: x["put_skew"] * 100)
    if len(dv):
        doms = [k for k in VOL_CALL_COLOR if k in set(dv["vol_call"])]
        ch = alt.Chart(dv, title=f"{n_own} names price options under their realized vol, {n_sell} over").mark_circle(size=90).encode(
            x=alt.X("rv_iv:Q", title="ln(realized / implied): right = options cheap to how the stock moves"),
            y=alt.Y("put_skew_pct:Q", title="put skew, % (25-delta vs 50-delta)"),
            color=alt.Color("vol_call:N", scale=alt.Scale(domain=doms, range=[VOL_CALL_COLOR[k] for k in doms]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["sym", "vol_call", alt.Tooltip("rv_iv:Q", format="+.2f"), alt.Tooltip("put_skew_pct:Q", format="+.1f"),
                     alt.Tooltip("tail_ratio:Q", format=".1f"), "flags"])
        lab = alt.Chart(dv).mark_text(dx=8, dy=-7, color=C_TEXT, fontSize=10, align="left").encode(x="rv_iv:Q", y="put_skew_pct:Q", text="sym")
        zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="x:Q")
        show_chart(_alt(alt.layer(ch, lab, zero), 360))
    note("Goyal and Saretto (2009) sorted stocks on realized minus implied vol: owning options where realized ran above "
         "implied and selling them where it ran below earned a significant monthly spread that risk factors did not "
         "explain. Here the sort is within this scan, so read it as a tilt for the structure, not a trade on its own. "
         "'21d moves > 2 sd' is how often the stock's 21-day moves over five years beat twice today's implied 1-month "
         "move; a normal curve says 4.6%, so a high ratio means the tails are under-priced by the model (Bender's and "
         "Mai's edge). Price the structures on the name's own distribution in Options > Strategy lab.")

    sec("Drilldown")
    pick_s = st.selectbox("Name", list(df.sort_values("vrp_log", ascending=False).index), key="vd_pick")
    r = next(x for x in rows if x["sym"] == pick_s)
    ev = r["event"]
    rk = ranks.get(pick_s, (None, None, 0))
    kpi_row([
        kpi_html("Spot", f"{r['spot']:,.2f}", f"bucket {df.at[pick_s, 'bucket']}"),
        kpi_html("Expected move 1 week", f"±{pct(r['move_1w'], 1)}", f"±${r['spot'] * _n(r['move_1w']):,.2f} (1 sd)"),
        kpi_html("Expected move 1 month", f"±{pct(r['move_1m'], 1)}", f"±${r['spot'] * _n(r['move_1m']):,.2f}; "
                 f"{pct(r['move_1m_pct_hist'])} of past 21-day moves were smaller"),
        kpi_html("IV 1m vs RV 1m", f"{pct(r['iv1m'], 1)} / {pct(r['rv21'], 1)}", f"VRP {r['vrp_log']:+.2f}; RV at "
                 f"{pct(r['rv21_pct'])} of its 5y range", "warn" if _n(r["vrp_log"]) > 0.25 else ""),
        kpi_html("Skew (put / call)", f"{_n(r['put_skew']) * 100:+.1f}% / {_n(r['call_skew']) * 100:+.1f}%",
                 f"normalized 25d vs 50d at {r['skew_dte']}d"),
        kpi_html("IV rank", pct(rk[0]) if rk[0] is not None else "building", f"{rk[2]} archived days"),
    ])
    if ev:
        warnbox(f"Event priced into the {ev['expiration']} expiry ({ev['dte']} days): about ±{ev['event_abs_move'] * 100:.1f}% "
                f"expected absolute move (1 sd {ev['event_sd'] * 100:.1f}%), with forward variance {ev['fwdvar_multiple']:.1f}x "
                f"the base. Base (ex-event) vol about {ev['base_vol'] * 100:.0f}%.")
    curve = r["curve"]
    t1, t2 = st.columns([3, 2])
    with t1:
        cone = r["cone"]
        if len(cone):
            cl = cone.melt("window", ["min", "p25", "median", "p75", "max"], var_name="band", value_name="vol")
            band = alt.Chart(cl, title="IV term structure over the realized-vol cone").mark_line(strokeDash=[4, 3]).encode(
                x=alt.X("window:Q", title="days (sessions for realized, calendar x 252/365 for IV)"),
                y=alt.Y("vol:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("band:N", scale=alt.Scale(domain=["min", "p25", "median", "p75", "max"],
                                                          range=["#3a3f4b", C_MUTED, C_TEXT, C_MUTED, "#3a3f4b"]),
                                legend=alt.Legend(orient="top", title=None)))
            ivl = curve.assign(window=curve["dte"] * 252 / 365)
            ivline = alt.Chart(ivl[ivl["window"] <= 260]).mark_line(point=alt.OverlayMarkDef(color=C_ACCENT), color=C_ACCENT,
                                                                     strokeWidth=2.2).encode(
                x="window:Q", y="atm_iv:Q", tooltip=["expiration", "dte", alt.Tooltip("atm_iv:Q", format=".1%")])
            show_chart(_alt(band + ivline, 320))
            note("Amber = ATM IV by expiry. Grey lines = the name's own realized vol over each window across 5 years "
                 "(min, 25th, median, 75th, max). IV above the 75th line is statistically rich to how the stock has moved.")
    with t2:
        sm = r["smile"]
        if len(sm):
            ch = alt.Chart(sm, title=f"Smile, {r['skew_dte']}-day expiry (OTM puts left, OTM calls right)").mark_line(point=True).encode(
                x=alt.X("moneyness:Q", title="strike vs spot", axis=alt.Axis(format="+%")),
                y=alt.Y("iv:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("type:N", scale=alt.Scale(domain=["put", "call"], range=[C_RED, C_GREEN]), legend=alt.Legend(orient="top", title=None)))
            show_chart(_alt(ch, 320))
    sec("Expected move by expiry")
    ct = curve[["expiration", "dte", "strike", "atm_iv", "fwd_vol", "move_1sd", "lo", "hi", "straddle", "move_straddle", "straddle_stale"]]
    show_df(ct, height=min(420, 40 + 35 * len(ct)), column_config={
        "atm_iv": P_("ATM IV", format="percent"), "fwd_vol": P_("forward vol", format="percent"),
        "move_1sd": P_("1 sd move ±", format="percent"), "lo": P_("1 sd low", format="%.2f"), "hi": P_("1 sd high", format="%.2f"),
        "straddle": P_(format="%.2f"), "move_straddle": P_("straddle move ±", format="percent"),
        "straddle_stale": st.column_config.CheckboxColumn("stale prints")})
    note("1 sd move = IV x sqrt(days/365): about two-thirds of outcomes land inside the low-high range if IV is right. The "
         "ATM straddle divided by spot is the market's expected absolute move (roughly 0.8 of the 1 sd move). Forward vol is "
         "the vol implied between the previous expiry and this one; a spike marks where an event sits.")
    c1, c2 = st.columns([3, 2])
    with c1:
        sec("Implied forward vol matrix")
        fm = r["fwd_matrix"]
        if len(fm):
            show_df(fm.reset_index().rename(columns={"index": "from \\ to"}),
                    column_config={c_: P_(format="percent") for c_ in fm.columns})
    with c2:
        sec("Earnings: implied vs realized")
        bars_df = bars.get(pick_s) if pick_s in bars else bench_bars.get(pick_s)
        if bars_df is None:
            got, _ = get_bars([pick_s], UNIVERSE_DAYS, src, cfg["key"], cfg["drop_partial"])
            bars_df = got.get(pick_s)
        eh = memo(("earn_hist", pick_s, date.today().isoformat(), src),
                  lambda: earnings_history(pick_s, bars_df["close"], src, cfg["key"])) if bars_df is not None else pd.DataFrame()
        if len(eh):
            avg = eh["abs_move"].tail(4).mean()
            kpi_row([kpi_html("Implied event move", f"±{_n(r['event_move']) * 100:.1f}%" if np.isfinite(_n(r['event_move'], np.nan)) else "none priced",
                              r["event_exp"] or "no jump in the term structure"),
                     kpi_html("Realized, last 4", f"±{avg * 100:.1f}%", f"{len(eh)} tagged reports since 2022")])
            show_df(eh.iloc[::-1], column_config={"move": P_(format="percent"), "abs_move": P_(format="percent")})
        else:
            note("No earnings-tagged 8-K filings found for this name (Massive's 8-K tags start in 2022).")
    if src == "massive":
        try:
            h = pd.read_csv(VOLDESK_HISTORY)
            hs = h[h["sym"] == pick_s].copy()
            if len(hs) >= 2:
                hs["date"] = pd.to_datetime(hs["date"])
                line_chart(hs.sort_values("date"), "date", ["iv1m", "rv21"], 220, f"{pick_s}: archived IV 1m vs RV 1m",
                           colors=[C_ACCENT, C_BLUE], y_fmt="%")
        except Exception:
            pass
    for e in res.get("errors", [])[:6]:
        st.caption(e)
