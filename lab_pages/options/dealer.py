"""Options > Dealer positioning tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
from concurrent.futures import as_completed, ThreadPoolExecutor
from datetime import date, datetime
from typing import Any, Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED, C_TEXT, UNIVERSE_DAYS, _alt, _clean_ticker, _n, dealer_read,
    extract_contract, fetch_chain, get_bars, hero_html, kpi_html, kpi_row, md, note, pct, sec, show_chart, show_df,
    warnbox,
)


def dealer_sentence(r: Dict[str, Any]) -> str:
    g = r["net_gex"]
    parts = [f"Dealers are about {'long' if g >= 0 else 'short'} ${abs(g) / 1e6:,.0f}M of gamma per 1% move"]
    parts.append("so hedging leans against moves (buy dips, sell rips; pin-prone)" if g >= 0 else
                 "so hedging chases moves (sell dips, buy rips; moves extend)")
    if r["flip"]:
        side = "below" if r["flip"] < r["spot"] else "above"
        parts.append(f"gamma flips {side} spot at {r['flip']:,.2f} ({r['flip_dist'] * 100:+.1f}%)")
    if r["call_wall"]:
        parts.append(f"call wall {r['call_wall']:,.2f} ({r['call_wall_dist'] * 100:+.1f}%)")
    if r["put_wall"]:
        parts.append(f"put wall {r['put_wall']:,.2f} ({r['put_wall_dist'] * 100:+.1f}%)")
    return "; ".join(parts) + "."


def render_dealer(cfg, bars, bench_bars, hvs) -> None:
    src = cfg["source"]
    if src not in ("massive", "demo"):
        warnbox("Dealer positioning reads option chains: choose Massive or Demo.")
        return
    c = st.columns([2.2, 1, 1, 2])
    txt = c[0].text_input("Names", "SPY, QQQ, IWM", key="dp_txt", help="Index ETFs carry the most meaningful dealer books.")
    max_dte = int(c[1].number_input("Max DTE", 1, 120, 45, 1, key="dp_dte", help="0-7 DTE carries most index gamma."))
    band = c[2].number_input("Strike band ±%", 3.0, 40.0, 15.0, 1.0, key="dp_band") / 100
    conv = c[3].radio("Who is long what (assumption)", ["standard", "short_all"], key="dp_conv",
                      format_func={"standard": "Dealers long calls, short puts (standard)",
                                   "short_all": "Dealers short calls and puts"}.get)
    names = [t for t in (_clean_ticker(x) for x in txt.split(",")) if t][:12]
    if st.button(f"Read dealer positioning ({len(names)})", key="dp_go"):
        def one(t):
            df = bars.get(t) if t in bars else bench_bars.get(t)
            if df is None:
                got, _ = get_bars([t], UNIVERSE_DAYS, src, cfg["key"], cfg["drop_partial"])
                df = got.get(t)
            if df is None:
                return t, None, "no daily bars"
            spot = float(df["close"].iloc[-1])
            hv = _n(np.log(df["close"]).diff().iloc[-20:].std() * math.sqrt(252), 0.2)
            try:
                raw = fetch_chain(t, max_dte, src, cfg["key"], spot, hv, cfg["strip"], band=band + 0.02)
                cons = [x for x in (extract_contract(r, date.today()) for r in raw) if x]
                sp = next((x["spot"] for x in cons if x["spot"]), None) or spot
                return t, dealer_read(t, cons, sp, max_dte, band, conv), None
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
        order = {t: i for i, t in enumerate(names)}
        rows.sort(key=lambda r: order.get(r["sym"], 99))
        st.session_state["dp_res"] = {"rows": rows, "errors": errs, "as_of": datetime.now().isoformat(timespec="seconds")}
    res = st.session_state.get("dp_res")
    if not res or not res["rows"]:
        note("Gamma exposure (GEX), vanna and charm by strike and expiry, the gamma-flip level, call and put walls and max "
             "pain, from one chain snapshot per name. Open interest is as of the prior close, and who is long what is an "
             "assumption (Options Starter cannot sign trades); switch the assumption to see how much the read depends on it.")
        for e in (res or {}).get("errors", []):
            st.caption(e)
        return
    rows = res["rows"]
    tab = pd.DataFrame([{k: r[k] for k in ("sym", "spot", "regime", "net_gex", "flip", "flip_dist", "call_wall", "call_wall_dist",
                                          "put_wall", "put_wall_dist", "max_pain", "gamma_7d_share", "vanna_flow_iv_down",
                                          "charm_flow_day", "pc_oi")} for r in rows])
    P_ = st.column_config.NumberColumn
    show_df(tab, column_config={
        "spot": P_(format="%.2f"), "net_gex": P_("net GEX $/1%", format="dollar"), "flip": P_("gamma flip", format="%.2f"),
        "flip_dist": P_("flip vs spot", format="percent"), "call_wall": P_(format="%.2f"),
        "call_wall_dist": P_("call wall vs spot", format="percent"), "put_wall": P_(format="%.2f"),
        "put_wall_dist": P_("put wall vs spot", format="percent"), "max_pain": P_(format="%.2f"),
        "gamma_7d_share": P_("gamma ≤ 7d", format="percent"), "vanna_flow_iv_down": P_("vanna: IV -1pt", format="dollar"),
        "charm_flow_day": P_("charm: 1 day", format="dollar"), "pc_oi": P_("put/call OI", format="%.2f")})
    pick = st.selectbox("Name", [r["sym"] for r in rows], key="dp_pick")
    r = next(x for x in rows if x["sym"] == pick)
    st.session_state["dp_last"] = {x["sym"]: {k: x[k] for k in ("regime", "flip", "call_wall", "put_wall", "net_gex", "spot")} for x in rows}
    md(hero_html(f"GAMMA {r['regime']}", C_GREEN if r["regime"] == "POSITIVE" else C_RED,
                 f"{pick} at {r['spot']:,.2f}; {r['contracts']} contracts within ±{band * 100:.0f}% and {max_dte} DTE",
                 dealer_sentence(r)))
    kpi_row([
        kpi_html("Net dealer gamma", f"${r['net_gex'] / 1e6:+,.0f}M", "per 1% move", "good" if r["net_gex"] >= 0 else "bad"),
        kpi_html("Gamma flip", f"{r['flip']:,.2f}" if r["flip"] else "none in ±12%", pct(r["flip_dist"], 1) if r["flip"] else "",
                 "warn"),
        kpi_html("Call wall", f"{r['call_wall']:,.2f}" if r["call_wall"] else "n/a",
                 f"{pct(r['call_wall_dist'], 1)}; most call OI at {r['call_oi_wall']:,.2f}", "good"),
        kpi_html("Put wall", f"{r['put_wall']:,.2f}" if r["put_wall"] else "n/a",
                 f"{pct(r['put_wall_dist'], 1)}; most put OI at {r['put_oi_wall']:,.2f}", "bad"),
        kpi_html("Max pain", f"{r['max_pain']:,.2f}" if r["max_pain"] else "n/a", f"expiry {r['max_pain_exp']}"),
        kpi_html("Gamma expiring ≤ 7d", pct(r["gamma_7d_share"]), "share of absolute gamma"),
    ])
    kpi_row([
        kpi_html("Vanna flow if IV falls 1 pt", f"${r['vanna_flow_iv_down'] / 1e6:+,.1f}M",
                 "dealer hedge: + buys, - sells", "good" if r["vanna_flow_iv_down"] > 0 else "bad"),
        kpi_html("Charm flow per day", f"${r['charm_flow_day'] / 1e6:+,.1f}M", "hedging as time passes, spot unchanged",
                 "good" if r["charm_flow_day"] > 0 else "bad"),
        kpi_html("Put/call open interest", f"{r['pc_oi']:.2f}", "within the band and DTE window"),
    ])
    st_ = r["strikes"]
    spot = r["spot"]
    marks = [("spot", spot, C_TEXT)] + [(n_, v, col) for n_, v, col in (("gamma flip", r["flip"], C_ACCENT),
                                                                        ("call wall", r["call_wall"], C_GREEN),
                                                                        ("put wall", r["put_wall"], C_RED),
                                                                        ("max pain", r["max_pain"], C_BLUE)) if v]
    mk = pd.DataFrame([{"level": n_, "x": v} for n_, v, _ in marks])
    mk_scale = alt.Scale(domain=[m[0] for m in marks], range=[m[2] for m in marks])
    sec("Gamma exposure by strike")
    long = st_.rename(columns={"call_gex": "call gamma", "put_gex": "put gamma"}).melt(
        "strike", ["call gamma", "put gamma"], var_name="side", value_name="gex")
    bars_ = alt.Chart(long).mark_bar(opacity=0.85, size=7).encode(
        x=alt.X("strike:Q", title="strike", scale=alt.Scale(zero=False)), y=alt.Y("gex:Q", title="$ dealer gamma per 1%"),
        color=alt.Color("side:N", scale=alt.Scale(domain=["call gamma", "put gamma"], range=[C_GREEN, C_RED]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["strike", "side", alt.Tooltip("gex:Q", format="$,.0f")])
    netl = alt.Chart(st_).mark_line(color=C_ACCENT, strokeWidth=1.6).encode(x="strike:Q", y="net_gex:Q")
    rules = alt.Chart(mk).mark_rule(strokeDash=[5, 3], strokeWidth=1.6).encode(
        x=alt.X("x:Q", title=None), color=alt.Color("level:N", scale=mk_scale, legend=alt.Legend(orient="bottom", title=None)), tooltip=["level", "x"])
    show_chart(_alt(alt.layer(bars_, netl, rules).resolve_scale(color="independent"), 360))
    c1, c2 = st.columns(2)
    with c1:
        prof = r["profile"]
        pl = alt.Chart(prof, title="Gamma profile: net dealer gamma if spot moved").mark_area(
            line={"color": C_ACCENT}, color=alt.Gradient(gradient="linear", stops=[alt.GradientStop(color="rgba(224,92,92,0.35)", offset=0),
                                                                              alt.GradientStop(color="rgba(76,175,125,0.35)", offset=1)],
                                                       x1=1, x2=1, y1=1, y2=0)).encode(
            x=alt.X("spot:Q", title="hypothetical spot", scale=alt.Scale(zero=False)), y=alt.Y("net_gex:Q", title="$ per 1%"))
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=C_MUTED).encode(y="y:Q")
        mk2 = mk[mk["level"].isin(["spot", "gamma flip"])]
        sc2 = alt.Scale(domain=list(mk2["level"]), range=[C_TEXT if lv == "spot" else C_ACCENT for lv in mk2["level"]])
        r2 = alt.Chart(mk2).mark_rule(strokeDash=[5, 3], strokeWidth=1.6).encode(
            x=alt.X("x:Q", title=None), color=alt.Color("level:N", scale=sc2, legend=alt.Legend(orient="top", title=None)))
        show_chart(_alt(alt.layer(pl, zero, r2), 300))
        note("Above zero, dealer hedging dampens moves; below it, hedging amplifies them. The flip is where the curve "
             "crosses zero.")
    with c2:
        oi = st_.assign(put_oi_neg=-st_["put_oi"]).melt("strike", ["call_oi", "put_oi_neg"], var_name="side", value_name="oi")
        ch = alt.Chart(oi, title="Open interest by strike (calls up, puts down)").mark_bar(opacity=0.85).encode(
            x=alt.X("strike:Q", scale=alt.Scale(zero=False)), y=alt.Y("oi:Q", title="contracts"),
            color=alt.Color("side:N", scale=alt.Scale(domain=["call_oi", "put_oi_neg"], range=[C_GREEN, C_RED]), legend=None),
            tooltip=["strike", alt.Tooltip("oi:Q", format=",.0f")])
        r3 = alt.Chart(mk).mark_rule(strokeDash=[5, 3], strokeWidth=1.4).encode(
            x=alt.X("x:Q", title=None), color=alt.Color("level:N", scale=mk_scale, legend=alt.Legend(orient="top", title=None)))
        show_chart(_alt(alt.layer(ch, r3).resolve_scale(color="independent"), 300))
    c1, c2 = st.columns(2)
    with c1:
        be = r["by_exp"]
        ch = alt.Chart(be, title="Net dealer gamma by expiry").mark_bar().encode(
            x=alt.X("expiration:N", sort=None, title=None), y=alt.Y("net_gex:Q", title="$ per 1%"),
            color=alt.condition(alt.datum.net_gex >= 0, alt.value(C_GREEN), alt.value(C_RED)),
            tooltip=["expiration", "dte", alt.Tooltip("net_gex:Q", format="$,.0f")])
        show_chart(_alt(ch, 260))
    with c2:
        vc = st_.melt("strike", ["vex", "cex"], var_name="greek", value_name="exposure")
        vc["greek"] = vc["greek"].map({"vex": "vanna, per vol pt", "cex": "charm, per day"})
        ch = alt.Chart(vc, title="Dealer vanna and charm by strike").mark_bar(opacity=0.85).encode(
            x=alt.X("strike:Q", scale=alt.Scale(zero=False)), y=alt.Y("exposure:Q", title=None),
            color=alt.Color("greek:N", scale=alt.Scale(range=[C_BLUE, C_ACCENT2]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["strike", "greek", alt.Tooltip("exposure:Q", format="$,.0f")])
        show_chart(_alt(ch, 260))
    note("Walls are the strikes with the largest call gamma above spot and put gamma below it, the levels dealer hedging "
         "defends most; open-interest walls are shown in the KPI captions. Positive gamma tends to pin price near big "
         "strikes into expiry (Ni, Pearson and Poteshman); negative gamma lines up with intraday momentum (Baltussen, Da, "
         "Lammers and Martens). Vanna and charm say which way hedging leans if implied vol falls or a day passes with spot "
         "unchanged. All of it assumes the dealer side chosen above and uses prior-close open interest.")
    for e in res.get("errors", []):
        st.caption(e)
