"""Market > Vol & sentiment tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import os
from datetime import date
from typing import Any, Dict, List

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BLUE, C_GREEN, C_RED, VOL_HISTORY, _alt, _n, chain_vol_read, extract_contract, fetch_chain, hero_html,
    kpi_html, kpi_row, last_completed_session, line_chart, md, memo, note, pct, sec, session_phase, show_chart,
    vol_percentiles, warnbox,
)


def archive_vol(rows: List[Dict[str, Any]]) -> None:
    keep = ["sym", "iv30", "iv90", "term", "skew25", "pc_vol", "pc_oi", "hv20", "vrp"]
    new = pd.DataFrame([{**{k: r.get(k) for k in keep}, "date": last_completed_session().isoformat()} for r in rows])
    try:
        old = pd.read_csv(VOL_HISTORY)
    except Exception:
        old = pd.DataFrame()
    allr = pd.concat([old, new], ignore_index=True).drop_duplicates(["date", "sym"], keep="last")
    VOL_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    tmp = VOL_HISTORY.with_suffix(".tmp")
    allr.to_csv(tmp, index=False)
    os.replace(tmp, VOL_HISTORY)


def render_volsent(cfg, bench_bars, hvs) -> None:
    src = cfg["source"]
    if src not in ("massive", "demo"):
        warnbox("Needs option chains: choose Massive or Demo.")
        return
    syms = ["SPY", "QQQ", "IWM"]
    if st.button("Read SPY / QQQ / IWM chains", key="vs_go") or "vol_res" in st.session_state:
        def build():
            rows, prog = [], st.progress(0.0, text="Chains")
            for i, s in enumerate(syms, 1):
                spot = float(bench_bars[s]["close"].iloc[-1]) if s in bench_bars else None
                try:
                    raw = fetch_chain(s, 130, src, cfg["key"], spot or 100.0, hvs.get(s, 0.18), cfg["strip"], band=0.20)
                    cons = [x for x in (extract_contract(r, date.today()) for r in raw) if x]
                    sp = next((x["spot"] for x in cons if x["spot"]), None) or spot
                    r = chain_vol_read(s, cons, sp, hvs.get(s, np.nan))
                    if r:
                        rows.append(r)
                except Exception as e:
                    st.caption(f"{s}: {type(e).__name__}: {e}")
                prog.progress(i / len(syms), text=f"Chains {i}/{len(syms)}")
            prog.empty()
            if rows and src == "massive":
                try:
                    archive_vol(rows)
                except Exception:
                    pass
            return rows
        rows = memo(("vol_rows", date.today().isoformat(), session_phase(), src, cfg["strip"]), build)
        st.session_state["vol_res"] = rows
    rows = st.session_state.get("vol_res")
    if not rows:
        note("Reads 30- and 90-day ATM implied vol (variance-interpolated), 25-delta skew and put/call ratios from the "
             "index chains. This replaces the Yahoo ^VIX proxy. Each run is archived so percentiles build over time.")
        return
    for r in rows:
        pc = vol_percentiles(r["sym"], r) if src == "massive" else {"n_days": 0}
        sub = (lambda k: f"{pc[k + '_pct']:.0%} pct" if k + "_pct" in pc else f"history {pc['n_days']} days")
        sec(f"{r['sym']} at {r['spot']:.2f}")
        kpi_row([
            kpi_html("IV 30-day", pct(r["iv30"], 1), sub("iv30")),
            kpi_html("IV 90-day / term", f"{pct(r['iv90'], 1)} / {r['term']:.2f}" if r["term"] else pct(r["iv90"], 1),
                     "term > 1 = near-term fear priced above later", "bad" if (r["term"] or 0) > 1.0 else ""),
            kpi_html("25-delta skew", f"{r['skew25'] * 100:+.1f} vol pts" if r["skew25"] is not None else "n/a", sub("skew25")),
            kpi_html("Put/call volume / OI", f"{_n(r['pc_vol']):.2f} / {_n(r['pc_oi']):.2f}", sub("pc_vol")),
            kpi_html("VRP (IV30 - HV20)", pct(r["vrp"], 1) if r["vrp"] is not None else "n/a",
                     f"HV20 {pct(r['hv20'], 1)}", "warn" if _n(r["vrp"]) > 0.04 else ""),
            kpi_html("Expected move", f"±{pct(r['move7_pct'], 1)} 1w / ±{pct(r['move30_pct'], 1)} 1m",
                     "one standard deviation from ATM IV"),
        ])
    curves = pd.concat([r["atm_curve"].assign(sym=r["sym"]) for r in rows if len(r["atm_curve"])], ignore_index=True)
    if len(curves):
        ch = alt.Chart(curves, title="ATM implied vol by days to expiry").mark_line(point=True).encode(
            x=alt.X("dte:Q", title="days to expiry"), y=alt.Y("atm_iv:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("sym:N", scale=alt.Scale(range=[C_ACCENT, C_BLUE, C_GREEN]), legend=alt.Legend(orient="top", title=None)))
        show_chart(_alt(ch, 260))
    spy = next((r for r in rows if r["sym"] == "SPY"), None)
    if spy:
        fear = [("put/call volume above 1.0", _n(spy["pc_vol"]) > 1.0), ("term structure inverted", _n(spy["term"]) > 1.0),
                ("implied vol below realized", _n(spy["vrp"], 1) < 0), ("skew above 6 vol points", _n(spy["skew25"]) > 0.06)]
        n = sum(f for _, f in fear)
        md(hero_html(f"FEAR {n}/4", C_RED if n >= 3 else (C_ACCENT if n >= 2 else C_GREEN), "SPY contrarian sentiment",
                     "; ".join(t for t, f in fear if f) or "No fear extremes."))
        note("Simon and Wiggins found VIX, put/call and TRIN worked as contrarian indicators for S&P futures: extreme fear "
             "preceded better returns. A rich VRP is a clause on the vol map, not a credit signal.")
    if src == "massive":
        try:
            h = pd.read_csv(VOL_HISTORY)
            if len(h) >= 2:
                h["date"] = pd.to_datetime(h["date"])
                hs = h[h["sym"] == "SPY"].sort_values("date")
                if len(hs) >= 2:
                    line_chart(hs, "date", ["iv30", "hv20"], 220, "SPY archive: IV30 vs HV20", colors=[C_ACCENT, C_BLUE], y_fmt="%")
        except Exception:
            pass
