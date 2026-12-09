"""Market > Breadth tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from datetime import date
from typing import Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BLUE, C_GREEN, C_MUTED, C_RED, GROUPED_DIR, _alt, _n, breadth_read, common_stock_set, grouped_panel,
    hero_html, kpi_html, kpi_row, line_chart, md, memo, note, pct, session_phase, show_chart, show_df, warnbox,
)


def breadth_series(P: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    c, v = P["close"], P["volume"]
    hi = P.get("high", c)
    lo = P.get("low", c)
    chg = c.diff()
    both = c.notna() & c.shift(1).notna()
    adv = ((chg > 0) & both).sum(axis=1)
    dec = ((chg < 0) & both).sum(axis=1)
    unch = ((chg == 0) & both).sum(axis=1)
    upv = v.where((chg > 0) & both).sum(axis=1)
    dnv = v.where((chg < 0) & both).sum(axis=1)
    out = pd.DataFrame({"adv": adv, "dec": dec, "unch": unch, "up_vol": upv, "dn_vol": dnv})
    tot = (adv + dec).replace(0, np.nan)
    out["ad_line"] = (adv - dec).cumsum()
    rana = (adv - dec) / tot * 1000
    out["mcclellan"] = rana.ewm(span=19, adjust=False).mean() - rana.ewm(span=39, adjust=False).mean()
    out["summation"] = out["mcclellan"].cumsum()
    out["trin"] = (adv / dec.replace(0, np.nan)) / (upv / dnv.replace(0, np.nan))
    out["trin10"] = out["trin"].rolling(10).mean()
    out["up_vol_pct"] = upv / (upv + dnv).replace(0, np.nan)
    for n_ in (20, 50, 200):
        sma = c.rolling(n_).mean()
        ok = c.rolling(n_).count() >= n_
        out[f"pct_above_{n_}"] = ((c > sma) & ok).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
    hmax = hi.shift(1).rolling(252, min_periods=240).max()
    lmin = lo.shift(1).rolling(252, min_periods=240).min()
    okh = hmax.notna()
    out["new_highs"] = ((hi > hmax) & okh).sum(axis=1).where(okh.sum(axis=1) > 0)
    out["new_lows"] = ((lo < lmin) & okh).sum(axis=1).where(okh.sum(axis=1) > 0)
    nh, nl = out["new_highs"], out["new_lows"]
    out["hilo_index"] = (nh / (nh + nl).replace(0, np.nan)).rolling(10).mean()
    out["thrust_ema"] = (adv / tot).ewm(span=10, adjust=False).mean()
    low_w = out["thrust_ema"].rolling(10).min()
    out["zweig_thrust"] = (out["thrust_ema"] > 0.615) & (low_w < 0.40)
    out["issues"] = both.sum(axis=1)
    return out.iloc[1:]


# ═══════════════════════════════════════════════════════════════════════════
#  MARKET > BREADTH, VOL & SENTIMENT, CMT, MACRO
# ═══════════════════════════════════════════════════════════════════════════

def _cached_grouped_days() -> int:
    try:
        return len(list(GROUPED_DIR.glob("*.csv.gz")))
    except Exception:
        return 0


def render_breadth(cfg, ab, bench_bars) -> None:
    src = cfg["source"]
    c = st.columns([1, 1, 2])
    n_sess = int(c[0].number_input("Sessions", 260, 1260, 420, 20, key="br_n",
                                   help="New 52-week highs and lows need 252 sessions of warm-up."))
    min_px = c[1].number_input("Min price ($)", 0.0, 50.0, 2.0, 0.5, key="br_px")
    spy = bench_bars["SPY"]["close"] if "SPY" in bench_bars else None
    res = None
    if src == "massive" and cfg["key"]:
        have = _cached_grouped_days()
        need_backfill = have < int(n_sess * 0.95)
        c[2].caption(f"{have} sessions of grouped bars on disk. Every US common stock, one request per session; "
                     f"only missing sessions are fetched.")
        go = st.button(f"Backfill {n_sess} sessions" if need_backfill else "Refresh market breadth",
                       key="br_go") if need_backfill else True
        if go:
            def build():
                prog = st.progress(0.0, text="Grouped bars")
                try:
                    cs = common_stock_set(cfg["key"])
                except Exception:
                    cs = set()
                P = grouped_panel(n_sess, cfg["key"], cs or None, min_px, prog, fetch=True)
                prog.empty()
                return P, ("All US common stocks (Massive grouped daily)" if cs else "All US tickers (grouped daily)")
            P, label = memo(("breadth_P", date.today().isoformat(), session_phase(), n_sess, min_px), build)
            if P is not None:
                res = (breadth_series(P), label)
        else:
            note("Click the button once to backfill; afterwards only the newest session is fetched each day.")
    elif ab is not None:
        keep = ab["P"]["close"] >= min_px
        P = {k: ab["P"][k].where(keep) for k in ("close", "high", "low", "volume")}
        res = (breadth_series(P), f"Your universe ({P['close'].shape[1]} names), not the whole market")
    if not res:
        warnbox("No breadth data yet.")
        return
    b, label = res
    st.session_state["breadth_res"] = {"b": b, "label": label}
    rd = breadth_read(b, spy)
    last = rd["last"]
    md(hero_html(rd["state"], {"CONFIRM": C_GREEN, "DIVERGE": C_RED}.get(rd["state"], C_MUTED),
                 f"Breadth of {label}. Last session {b.index[-1].date()}.", rd["why"] or "Needs SPY to compare."))
    nh, nl = _n(last.get("new_highs"), np.nan), _n(last.get("new_lows"), np.nan)
    kpi_row([
        kpi_html("Advancers / decliners", f"{int(last['adv'])} / {int(last['dec'])}", f"{int(last['issues'])} issues"),
        kpi_html("McClellan oscillator", f"{_n(last['mcclellan']):+.0f}", f"summation {_n(last['summation']):+,.0f}",
                 "good" if _n(last["mcclellan"]) > 0 else "bad"),
        kpi_html("Above 50-day / 200-day", f"{pct(last['pct_above_50'])} / {pct(last['pct_above_200'])}",
                 f"20-day {pct(last['pct_above_20'])}"),
        kpi_html("New highs - lows", "n/a" if not np.isfinite(nh) else f"{int(nh)} - {int(nl)}",
                 f"hi-lo index {pct(last.get('hilo_index'))}"),
        kpi_html("TRIN (10-day)", f"{_n(last['trin10']):.2f}", "above 1 = volume favors decliners",
                 "bad" if _n(last["trin10"]) > 1.2 else ("good" if _n(last["trin10"]) < 0.9 else "")),
        kpi_html("Zweig thrust", rd["last_thrust"] or "none in window", "10-day A/(A+D) from < 40% to > 61.5%",
                 "good" if rd["last_thrust"] else ""),
    ])
    t = b.tail(252).reset_index().rename(columns={"index": "date"})
    if spy is not None:
        sp = spy.reindex(b.index).ffill().tail(252)
        t["SPY (rebased)"] = (sp / sp.iloc[0]).to_numpy()
        t["A/D line (rebased)"] = ((t["ad_line"] - t["ad_line"].iloc[0]) / max(abs(t["ad_line"]).max(), 1) + 1).to_numpy()
    c1, c2 = st.columns(2)
    with c1:
        if spy is not None:
            line_chart(t, "date", ["SPY (rebased)", "A/D line (rebased)"], 240, "SPY vs advance/decline line")
        line_chart(t, "date", ["pct_above_20", "pct_above_50", "pct_above_200"], 240, "Share of stocks above their averages",
                   colors=[C_MUTED, C_ACCENT, C_BLUE], y_fmt="%")
    with c2:
        mc = t[["date", "mcclellan"]].copy()
        mc["sign"] = np.where(mc["mcclellan"] >= 0, "pos", "neg")
        ch = alt.Chart(mc, title="McClellan oscillator").mark_bar().encode(
            x=alt.X("date:T", title=None), y=alt.Y("mcclellan:Q", title=None),
            color=alt.Color("sign:N", scale=alt.Scale(domain=["pos", "neg"], range=[C_GREEN, C_RED]), legend=None))
        show_chart(_alt(ch, 240))
        if t["new_highs"].notna().any():
            hl = t[["date", "new_highs", "new_lows"]].dropna()
            hl["new_lows"] = -hl["new_lows"]
            long = hl.melt("date", var_name="side", value_name="n")
            ch = alt.Chart(long, title="New 52-week highs (up) and lows (down)").mark_bar().encode(
                x="date:T", y=alt.Y("n:Q", title=None),
                color=alt.Color("side:N", scale=alt.Scale(domain=["new_highs", "new_lows"], range=[C_GREEN, C_RED]), legend=None))
            show_chart(_alt(ch, 240))
    with st.expander("Last 15 sessions"):
        show_df(b.tail(15).iloc[::-1].reset_index().rename(columns={"index": "date"})[
            ["date", "adv", "dec", "mcclellan", "summation", "pct_above_20", "pct_above_50", "pct_above_200",
             "new_highs", "new_lows", "trin", "up_vol_pct"]],
            column_config={k: st.column_config.NumberColumn(format="percent") for k in
                           ("pct_above_20", "pct_above_50", "pct_above_200", "up_vol_pct")})
    note("Breadth asks whether the average stock agrees with the index. Neely, Rapach, Tu and Zhou found price and volume "
         "indicators forecast the equity premium as well as macro data, and caught declines near cycle peaks better. "
         "DIVERGE is a reason to sit on new risk, not a sell signal; Zweig thrusts are rare and historically bullish.")
