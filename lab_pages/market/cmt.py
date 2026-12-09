"""Market > CMT tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    CROSS_ETFS, C_ACCENT, C_BLUE, C_GREEN, C_MUTED, C_RED, C_TEXT, INTERMARKET, SECTOR_ETFS, _alt, _n, breadth_read,
    kpi_html, kpi_row, line_chart, note, pct, sec, show_chart, show_df, warnbox,
)


SECTOR_NAMES = {"XLK": "Technology", "XLV": "Health care", "XLF": "Financials", "XLY": "Discretionary",
                "XLC": "Communications", "XLI": "Industrials", "XLP": "Staples", "XLE": "Energy",
                "XLU": "Utilities", "XLB": "Materials", "XLRE": "Real estate"}


# ---- relative rotation, AVWAP, intermarket, correlation --------------------

def rrg(closes: pd.DataFrame, syms: List[str], bench: str = "SPY", smooth: int = 10, base: int = 63,
        mom: int = 5, tail: int = 8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """JdK-style reconstruction: RS-Ratio = 100 x EMA10(RS) / its 63-day mean;
    RS-Momentum = 100 x RS-Ratio / RS-Ratio 5 sessions ago. Not the Optuma indicator."""
    rows, tails = [], []
    for s in syms:
        if s not in closes or bench not in closes:
            continue
        rs = (closes[s] / closes[bench]).dropna()
        if len(rs) < base + mom + tail:
            continue
        sm = rs.ewm(span=smooth, adjust=False).mean()
        ratio = 100 * sm / sm.rolling(base).mean()
        momentum = 100 * ratio / ratio.shift(mom)
        r, m_ = float(ratio.iloc[-1]), float(momentum.iloc[-1])
        quad = ("LEADING" if r >= 100 and m_ >= 100 else "WEAKENING" if r >= 100 else
                "LAGGING" if m_ < 100 else "IMPROVING")
        rows.append({"symbol": s, "rs_ratio": r, "rs_mom": m_, "quadrant": quad})
        t = pd.DataFrame({"rs_ratio": ratio.iloc[-tail:], "rs_mom": momentum.iloc[-tail:]})
        t["symbol"], t["step"] = s, range(len(t))
        tails.append(t)
    return pd.DataFrame(rows), (pd.concat(tails, ignore_index=True) if tails else pd.DataFrame())


def avwap_distance(df: pd.DataFrame, look: int = 63) -> Tuple[float, str]:
    """Distance from the anchored VWAP started at the more recent 63-day closing extreme."""
    d = df.dropna(subset=["close"]).iloc[-look:]
    if len(d) < 10:
        return float("nan"), ""
    i_hi, i_lo = int(np.argmax(d["close"].to_numpy())), int(np.argmin(d["close"].to_numpy()))
    a = max(i_hi, i_lo)
    seg = d.iloc[a:]
    tp = seg["vwap"].where(seg["vwap"].notna(), (seg["high"] + seg["low"] + seg["close"]) / 3)
    av = float((tp * seg["volume"]).sum() / max(seg["volume"].sum(), 1.0))
    return float(d["close"].iloc[-1] / av - 1), d.index[a].date().isoformat()


def intermarket_table(closes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, a, b, read in INTERMARKET:
        if a not in closes or b not in closes:
            continue
        r = (closes[a] / closes[b]).dropna()
        if len(r) < 70:
            continue
        sma50 = r.rolling(50).mean()
        ch20, ch63 = float(r.iloc[-1] / r.iloc[-21] - 1), float(r.iloc[-1] / r.iloc[-64] - 1)
        above = bool(r.iloc[-1] > sma50.iloc[-1])
        trend = ("rising" if above and ch20 > 0 else "falling" if (not above and ch20 < 0) else "mixed")
        rows.append({"ratio": name, "legs": f"{a} / {b}", "chg_20d": ch20, "chg_63d": ch63, "above_50d": above,
                     "trend": trend, "read": read})
    return pd.DataFrame(rows)


def correlation_regime(closes: pd.DataFrame, syms: List[str] = SECTOR_ETFS, win: int = 63) -> Optional[Dict[str, Any]]:
    have = [s for s in syms if s in closes]
    if len(have) < 5:
        return None
    r = np.log(closes[have]).diff().dropna(how="all")
    vals = []
    idx = r.index[win:]
    for i in range(win, len(r)):
        c = r.iloc[i - win:i].corr().to_numpy()
        m = c[np.triu_indices_from(c, 1)]
        vals.append(np.nanmean(m))
    s = pd.Series(vals, index=idx)
    if s.empty:
        return None
    pct = float((s.iloc[-504:] <= s.iloc[-1]).mean())
    label = ("HIGH: macro-driven tape, diversification thin" if pct >= 0.8 else
             "LOW: dispersion, stock selection matters more" if pct <= 0.2 else "NORMAL")
    return {"now": float(s.iloc[-1]), "pct": pct, "label": label, "series": s}


def render_cmt(cfg, bench_bars) -> None:
    closes = pd.DataFrame({t: df["close"] for t, df in bench_bars.items()}).sort_index()
    if "SPY" not in closes:
        warnbox("Needs SPY and the sector ETFs.")
        return
    tail_n = st.slider("Tail length (sessions)", 4, 20, 8, key="cmt_tail")
    clauses = []
    br = st.session_state.get("breadth_res")
    if br:
        rd = breadth_read(br["b"], closes["SPY"])
        clauses.append(kpi_html("Breadth clause", rd["state"], rd["why"][:120], "good" if rd["state"] == "CONFIRM" else "bad"))
    vr = st.session_state.get("vol_res")
    if vr:
        s = next((r for r in vr if r["sym"] == "SPY"), None)
        if s:
            lab = "VRP_RICH" if _n(s["vrp"]) > 0.03 else ("VRP_CHEAP" if _n(s["vrp"]) < 0 else "VRP_FAIR")
            clauses.append(kpi_html("VRP clause", lab, f"IV30 {pct(s['iv30'], 1)} vs HV20 {pct(s['hv20'], 1)}; term "
                                    f"{'INVERTED' if _n(s['term']) > 1 else 'CONTANGO'}"))
    dp = (st.session_state.get("dp_last") or {}).get("SPY")
    if dp:
        clauses.append(kpi_html("Dealer gamma (SPY)", dp["regime"], (f"flip {dp['flip']:,.2f}; " if dp["flip"] else "") +
                                f"put wall {dp['put_wall'] or 0:,.0f}, call wall {dp['call_wall'] or 0:,.0f}",
                                "good" if dp["regime"] == "POSITIVE" else "bad"))
    cr = correlation_regime(closes)
    if cr:
        clauses.append(kpi_html("Sector correlation (63d)", f"{cr['now']:.2f}", f"{cr['pct']:.0%} percentile: {cr['label']}",
                                "warn" if cr["pct"] >= 0.8 else ""))
    im = intermarket_table(closes)
    if len(im):
        score = int((im["trend"] == "rising").sum() - (im["trend"] == "falling").sum())
        clauses.append(kpi_html("Intermarket score", f"{score:+d}", f"of {len(im)} risk-on ratios (rising minus falling)",
                                "good" if score > 1 else ("bad" if score < -1 else "")))
    if clauses:
        kpi_row(clauses)
    if not br or not vr:
        note("Breadth and VRP clauses appear after the Breadth and Vol & sentiment tabs have been run this session.")

    def rrg_block(syms, names, title):
        table, tails = rrg(closes, syms, tail=tail_n)
        if table.empty:
            return
        table["name"] = table["symbol"].map(names)
        av = {s: avwap_distance(bench_bars[s]) for s in table["symbol"] if s in bench_bars}
        table["avwap_dist"] = table["symbol"].map(lambda s: av.get(s, (np.nan, ""))[0])
        table["anchor"] = table["symbol"].map(lambda s: av.get(s, (np.nan, ""))[1])
        qcol = {"LEADING": C_GREEN, "WEAKENING": C_ACCENT, "LAGGING": C_RED, "IMPROVING": C_BLUE}
        dom = list(qcol)
        tails = tails.merge(table[["symbol", "quadrant"]], on="symbol")
        lines = alt.Chart(tails).mark_line(strokeWidth=1.3, opacity=0.65).encode(
            x=alt.X("rs_ratio:Q", title="RS-Ratio (100 = SPY)", scale=alt.Scale(zero=False)),
            y=alt.Y("rs_mom:Q", title="RS-Momentum", scale=alt.Scale(zero=False)), detail="symbol:N", order="step:Q",
            color=alt.Color("quadrant:N", scale=alt.Scale(domain=dom, range=[qcol[q] for q in dom]), legend=alt.Legend(orient="top", title=None)))
        heads = alt.Chart(table).mark_circle(size=90).encode(
            x="rs_ratio:Q", y="rs_mom:Q", color=alt.Color("quadrant:N", scale=alt.Scale(domain=dom, range=[qcol[q] for q in dom]), legend=None),
            tooltip=["symbol", "name", alt.Tooltip("rs_ratio:Q", format=".2f"), alt.Tooltip("rs_mom:Q", format=".2f"), "quadrant"])
        labels = alt.Chart(table).mark_text(dx=8, dy=-8, color=C_TEXT, fontSize=10).encode(x="rs_ratio:Q", y="rs_mom:Q", text="symbol")
        rules = (alt.Chart(pd.DataFrame({"v": [100]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="v:Q") +
                 alt.Chart(pd.DataFrame({"v": [100]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y="v:Q"))
        c1, c2 = st.columns([3, 2])
        with c1:
            show_chart(_alt(lines + heads + labels + rules, 380))
        with c2:
            show_df(table.sort_values("rs_ratio", ascending=False)[["symbol", "name", "rs_ratio", "rs_mom", "quadrant",
                                                                    "avwap_dist", "anchor"]], height=380,
                    column_config={"rs_ratio": st.column_config.NumberColumn("RS-Ratio", format="%.2f"),
                                   "rs_mom": st.column_config.NumberColumn("RS-Mom", format="%.2f"),
                                   "avwap_dist": st.column_config.NumberColumn("AVWAP dist", format="percent")})

    sec("Sectors vs SPY (relative rotation)")
    rrg_block(SECTOR_ETFS, SECTOR_NAMES, "Sectors")
    sec("Climate cross-section vs SPY")
    rrg_block(list(CROSS_ETFS), CROSS_ETFS, "Cross-section")
    sec("Intermarket ratios (rising = risk-on)")
    if len(im):
        show_df(im, column_config={"chg_20d": st.column_config.NumberColumn("20d", format="percent"),
                                   "chg_63d": st.column_config.NumberColumn("63d", format="percent"),
                                   "above_50d": st.column_config.CheckboxColumn("above 50d")})
    if cr:
        s = cr["series"].tail(504).reset_index()
        s.columns = ["date", "avg_corr"]
        line_chart(s, "date", ["avg_corr"], 200, "Average pairwise sector correlation (63-day)")
    note("Leading = high relative level and rising; weakening = high but rolling over; lagging = low and falling; improving = low "
         "but turning up. RS-Ratio is a JdK-style reconstruction (EMA10 of the ratio vs its 63-day mean), not the Optuma "
         "indicator. AVWAP is anchored at the more recent 63-day closing extreme. All of this annotates; none of it votes.")
