"""Market > Climate (with the credit canary) tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BG, C_BLUE, C_GREEN, C_MUTED, C_RED, C_TEXT, ILM_CLAUSE, ILM_EXPECT, ILM_SIGNATURE, ILM_STYLES,
    LABELS, REGIME_COLOR, _alt, _n, card_grid, demo_macro, fred_series, hero_html, kpi_html, kpi_row, line_chart, md,
    memo, note, pct, period_end_rows, rail_chart, robust_z, sec, show_chart, show_df, warnbox,
)


def ilmanen_fred(series: Optional[Dict[str, pd.Series]]) -> Dict[str, Any]:
    """Latest level, 1-month change and 3-year percentile of the FRED slow variables, when FRED is loaded."""
    out: Dict[str, Any] = {}
    for sid in ("BAMLH0A0HYM2", "T10Y2Y", "DFII10"):
        s = (series or {}).get(sid)
        if s is None or s.dropna().empty:
            continue
        s = s.dropna()
        last = float(s.iloc[-1])
        prev = s[s.index <= s.index[-1] - pd.Timedelta(days=30)]
        w = s[s.index >= s.index[-1] - pd.Timedelta(days=3 * 365)]
        out[sid] = {"last": last, "chg_1m": last - float(prev.iloc[-1]) if len(prev) else np.nan,
                    "pct_3y": float((w <= last).mean()), "asof": s.index[-1].date().isoformat()}
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  CREDIT CANARY
#  Evidence: credit spreads carry real information about the economy (Gilchrist &
#  Zakrajsek 2012), very tight spreads predict a later reversal and slowdown
#  (Lopez-Salido, Stein & Zakrajsek 2017), but at daily and weekly horizons stocks
#  lead credit, not the reverse (Hilscher, Pollet & Wilson 2015), and widening
#  alone gives many false alarms. So credit is a slow confirming input here, never
#  a standalone trigger.
#  Stress index: the ICE BofA high-yield OAS from FRED when a key is set (points);
#  otherwise -100 x ln(HYG / IEF), a duration-closer price proxy (no TLT: its long
#  duration makes the ratio a rate bet).
#  Flags: WIDENING  = index above its 63-day mean and its 63-day change >= +0.5 z
#         STRESS    = 20-day change >= +1 z (the size that confirms CRISIS)
#         DIVERGENCE= WIDENING while SPY is within 3% of its 52-week high
#         COMPLACENT= OAS in the tightest 10% of its trailing five years (OAS only)
# ═══════════════════════════════════════════════════════════════════════════

CREDIT_FLAGS = ["STRESS", "DIVERGENCE", "WIDENING", "COMPLACENT"]


def credit_canary(closes: pd.DataFrame, oas: Optional[pd.Series] = None, near_high: float = 0.03,
                  complacent_q: float = 0.10) -> Optional[Dict[str, Any]]:
    if "SPY" not in closes:
        return None
    spy = closes["SPY"].dropna()
    pct_lvl = None
    if oas is not None and len(oas.dropna()) > 300:
        o = oas.dropna().astype(float)
        o.index = pd.to_datetime(o.index)
        q10 = o.rolling(1260, min_periods=252).quantile(complacent_q)
        pct = o.rolling(1260, min_periods=252).apply(lambda w: (w <= w[-1]).mean(), raw=True)
        idx = spy.index
        S = o.reindex(o.index.union(idx)).ffill().reindex(idx)
        comp = (o <= q10).reindex(o.index.union(idx)).ffill().reindex(idx).fillna(False).astype(bool)
        pct_lvl = pct.reindex(o.index.union(idx)).ffill().reindex(idx)
        source, unit = "High-yield OAS (FRED)", "pts"
    elif "HYG" in closes and "IEF" in closes:
        r = (closes["HYG"] / closes["IEF"]).reindex(spy.index)
        S = -100 * np.log(r)
        comp = pd.Series(False, index=spy.index)
        source, unit = "HYG / IEF price proxy", "%"
    else:
        return None
    df = pd.DataFrame({"spy": spy, "stress": S})
    df["chg20"] = df["stress"] - df["stress"].shift(20)
    df["chg63"] = df["stress"] - df["stress"].shift(63)
    df["z20"], df["z63"] = robust_z(df["chg20"]), robust_z(df["chg63"])
    df["sma63"] = df["stress"].rolling(63, min_periods=40).mean()
    df["spy_high"] = df["spy"].rolling(252, min_periods=120).max()
    df["WIDENING"] = (df["stress"] > df["sma63"]) & (df["z63"] >= 0.5)
    df["STRESS"] = df["z20"] >= 1.0
    df["DIVERGENCE"] = df["WIDENING"] & (df["spy"] >= df["spy_high"] * (1 - near_high))
    df["COMPLACENT"] = comp.reindex(df.index).fillna(False).astype(bool)
    if pct_lvl is not None:
        df["level_pct"] = pct_lvl
    last = df.iloc[-1]
    state = next((f for f in CREDIT_FLAGS if bool(last[f])), "CALM")
    return {"df": df, "source": source, "unit": unit, "state": state, "last": last,
            "spy_off_high": float(last["spy"] / last["spy_high"] - 1) if np.isfinite(_n(last["spy_high"], np.nan)) else np.nan,
            "is_oas": pct_lvl is not None}


def credit_event_study(df: pd.DataFrame, horizon: int = 63, cooldown: int = 20) -> pd.DataFrame:
    """For each flag's first day (cooldown between events): SPY's worst drawdown and its return
    over the next `horizon` sessions, against every day. Few events: read it as a sanity check."""
    spy = df["spy"]
    fut_min = spy[::-1].rolling(horizon, min_periods=horizon).min()[::-1].shift(-1)
    mdd = fut_min / spy - 1
    fwd = spy.shift(-horizon) / spy - 1
    ok = mdd.notna() & fwd.notna()
    rows = [{"flag": "every day", "events": int(ok.sum()), "fwd_ret": float(fwd[ok].mean()),
             "median_max_dd": float(mdd[ok].median()), "p_dd_10": float((mdd[ok] <= -0.10).mean()),
             "p_dd_5": float((mdd[ok] <= -0.05).mean())}]
    for f in CREDIT_FLAGS:
        sig = df[f].fillna(False).astype(bool)
        first = sig & ~sig.shift(1, fill_value=False)
        recent = first.astype(int).rolling(cooldown, min_periods=1).sum().shift(1).fillna(0)
        ev = first & (recent == 0) & ok
        n = int(ev.sum())
        rows.append({"flag": f, "events": n, "fwd_ret": float(fwd[ev].mean()) if n else np.nan,
                     "median_max_dd": float(mdd[ev].median()) if n else np.nan,
                     "p_dd_10": float((mdd[ev] <= -0.10).mean()) if n else np.nan,
                     "p_dd_5": float((mdd[ev] <= -0.05).mean()) if n else np.nan})
    return pd.DataFrame(rows)


def zbar_chart(df: pd.DataFrame, label: str, value: str, height: int = 240, title: str = "") -> None:
    d = df[[label, value]].copy()
    d["sign"] = np.where(d[value] >= 0, "up", "down")
    ch = alt.Chart(d, title=title).mark_bar().encode(
        y=alt.Y(f"{label}:N", sort=None, title=None), x=alt.X(f"{value}:Q", title=None),
        color=alt.Color("sign:N", scale=alt.Scale(domain=["up", "down"], range=[C_GREEN, C_RED]), legend=None),
        tooltip=[label, alt.Tooltip(f"{value}:Q", format="+.2f")])
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=C_MUTED).encode(x="x:Q")
    show_chart(_alt(ch + rule, height))


def render_climate(clim, err, term_info, ilm=None, fred=None) -> None:
    if clim is None:
        warnbox(f"Climate strip unavailable: {err}")
        return
    h, row = clim["h"], clim["row"]
    sticky = str(h["sticky"])
    md(hero_html(sticky, REGIME_COLOR.get(sticky, C_ACCENT),
                 f"Day {int(h['age'])}, after {h['prev']}. Checklist {clim['rhyme']}.", clim["sentence"]))
    ev = clim["events"]
    ti = term_info or {}
    kpi_row([
        kpi_html("Top checklist score", h["raw_top"], f"share {pct(h['ptop'])} (softmax of points, not a probability)"),
        kpi_html("Turbulence", pct(ev["turb_pct"]), f"sticky {ev['turbulence']} (enter >= 90th x2, exit < 75th x2)",
                 "bad" if ev["turbulence"] == "EVENT" else ""),
        kpi_html("Inflation event", ev["inflation"], "TLT, breakevens, commodities; market proxy",
                 "warn" if ev["inflation"] == "EVENT" else ""),
        kpi_html("Growth impulse", ev["growth"], f"SPY 126d {pct(row.get('spy_r126'), 1)}"),
        kpi_html("SPY term", (ti.get("term") or "n/a").replace("TERM-", ""),
                 f"front {pct(ti.get('front_iv'), 1)} / back {pct(ti.get('back_iv'), 1)}" if ti else "needs option data"),
    ])
    c1, c2 = st.columns([1, 2])
    with c1:
        share = pd.DataFrame({"label": list(LABELS), "share": [float(h[f"p_{k}"]) for k in LABELS]})
        ch = alt.Chart(share, title="Checklist score share").mark_bar().encode(
            y=alt.Y("label:N", sort=None, title=None), x=alt.X("share:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("label:N", scale=alt.Scale(domain=list(LABELS), range=[REGIME_COLOR[k] for k in LABELS]), legend=None))
        show_chart(_alt(ch, 170))
    with c2:
        hist = clim["hist"].tail(120).reset_index()
        rail_chart(hist["date"], hist["sticky"], title="Sticky climate, last 120 sessions", height=124)
        sh = clim["hist"].tail(120).reset_index()[["date"] + [f"p_{k}" for k in LABELS]]
        line_chart(sh, "date", [f"p_{k}" for k in LABELS], height=200,
                   colors=[REGIME_COLOR[k] for k in LABELS], y_fmt="%")
    sec("Core atoms (robust z of 20-day change)")
    core = pd.DataFrame([("Equity", row.get("z_equity")), ("Size IWM/SPY", row.get("z_size")),
                         ("Growth QQQ/SPY", row.get("z_growth")), ("Tech SMH/QQQ", row.get("z_tech")),
                         ("Rates TLT", row.get("z_rates")), ("Credit HYG/TLT", row.get("z_credit")),
                         ("Dollar UUP", row.get("z_dollar")), ("Vol HV20", row.get("z_vol"))], columns=["atom", "z"])
    core["z"] = core["z"].map(lambda v: _n(v))
    zbar_chart(core, "atom", "z", 240)
    sec("What the simple models say")
    card_grid(clim["cards"], 3)
    sec("Factor weather")
    note(f"Textbook for {sticky}: {clim['expected']}")
    show_df(pd.DataFrame(clim["book"]), column_config={
        "z": st.column_config.NumberColumn(format="%+.2f"), "r20": st.column_config.NumberColumn("20d", format="percent")})
    c1, c2 = st.columns(2)
    with c1:
        show_df(pd.DataFrame(clim["other"]), column_config={
            "z": st.column_config.NumberColumn(format="%+.2f"), "r20": st.column_config.NumberColumn("20d", format="percent")})
    with c2:
        recent = clim["hist"].tail(18).iloc[::-1].reset_index()
        show_df(recent[["date", "sticky", "age", "raw_top", "eq", "vol", "dur", "credit", "usd", "trend"]])
    try:
        render_ilmanen(ilm, fred, sticky)
    except Exception as e:
        warnbox(f"Ilmanen lens: {type(e).__name__}: {e}")
    sec("Lab: causal GMM, 2-state HMMs, Kritzman flags (diagnostics only; they don't vote)")
    ls = clim["labstats"]
    kpi_row([
        kpi_html("GMM vs chip", pct(ls["gmm_vs_chip"]), "agreement, last 252 sessions"),
        kpi_html("GMM vs full-sample", pct(ls["gmm_vs_peek"]), "causal vs look-ahead fit"),
        kpi_html("Chip flips", ls["flips"]["chip"], f"raw checklist flips {ls['flips']['raw']}"),
        kpi_html("GMM flips", ls["flips"]["gmm"], f"look-ahead fit {ls['flips']['gmm_peek']}"),
        kpi_html("HMM flips", f"{ls['flips']['hmm_eq']} / {ls['flips']['hmm_vol']}", "equity / vol"),
    ])
    lab = clim["lab"].tail(18).iloc[::-1].reset_index()
    cols = [c for c in ["date", "sticky", "raw_top", "gmm", "gmm_peek", "hmm_eq", "hmm_vol", "k_turb", "k_infl", "k_growth"]
            if c in lab.columns]
    show_df(lab[cols])


ILM_GUIDE = """
#### What this section adds
Antti Ilmanen's *Expected Returns* (Wiley, 2011) splits returns into asset-class premia (equity, term, credit), style
premia (value, momentum, carry, defensive / quality) and the factors under them (growth, inflation, liquidity, tail
risk). The eight climate atoms are already the practical version of the first and third groups. This section adds the
second group as **clauses that annotate the chip without voting**, and the slow-moving valuation and spread levels as
**confirms**.

| Ilmanen concept | Here | Role in the climate |
|---|---|---|
| Equity risk premium (ch. 8) | SPY, its drawdown, its distance from the 5-year trend | Core beta; strongest forward signal after big drawdowns, weakest when stretched |
| Size | IWM / SPY | Cyclical risk-on; lags in Crisis and high vol |
| Growth / tech | QQQ / SPY, SMH / QQQ | Rate- and risk-sensitive leadership |
| Term premium (ch. 9) | TLT; 10y-2y slope (FRED) | Haven in Crisis, casualty in Inflation; a steep curve pays a term premium |
| Credit premium (ch. 10) | HYG / IEF; high-yield OAS (FRED) | Leads risk-on/off; widening is an early Crisis warning |
| Inflation | TLT weakness with dollar or commodities; real yield (FRED) | The Inflation-Rates condition |
| Carry | Yen (FXY, inverted) | Pays in calm tapes, unwinds in risk-off |
| Value vs momentum | VLUE / MTUM, 20 sessions and 3 years | Momentum leads in persistent trends; value recovers after long droughts |
| Quality vs junk | QUAL / SPHB | Quality bid in Crisis; junk rallies in risk-on melt-ups |
| Defensive / low vol | USMV / SPY | Flight to quality; offered in melt-ups |

**Signature check.** The book's description of each climate (section 4 of the mapping) turned into conditions. The bar
is the share that holds today. It partly overlaps the checklist that sets the chip; the new information is in the style
rows (quality vs junk, defensive, value vs momentum).

**History check.** What each style ratio did over the next 20 sessions after each climate reading, on the history
loaded here, against what the book expects (up triangle = the book expects it to beat its benchmark, down = to lag).
Windows overlap, so the t-stat uses Newey-West errors; with five to seven years of data most cells are only suggestive.

**Valuation.** CAPE and earnings yield aren't in Massive or FRED, so price stand-ins are used: drawdown from the 52-week
high and the distance of SPY from its 5-year log trend as a percentile of its own history. They are slow confirms, not
timing signals.

#### How to use it
Sit, reroute or size, never which name. The Setup ledger records the style tape and the signature verdict for every
trade (split by "Style tape" or "Ilmanen signature"), and the Trade ranker's full market context includes the style
numbers, so you can test whether any of this helps your setups before trusting it.

#### Sources
Antti Ilmanen, *Expected Returns: An Investor's Guide to Harvesting Market Rewards* (Wiley, 2011), chapters 8-10 and the
style-premia chapters · Ilmanen, *Investing Amid Low Expected Returns* (Wiley, 2022) ·
[Asness, Frazzini & Pedersen, Quality Minus Junk](https://www.aqr.com/Insights/Research/Journal-Article/Quality-Minus-Junk) ·
[Asness, Moskowitz & Pedersen (2013), Value and Momentum Everywhere](https://www.aqr.com/Insights/Research/Journal-Article/Value-and-Momentum-Everywhere) ·
[Ilmanen, Maloney & Ross (2014), Exploring Macroeconomic Sensitivities](https://www.aqr.com/Insights/Research/Journal-Article/Exploring-Macroeconomic-Sensitivities)
"""


def _ilm_dir(label: str, key: str) -> int:
    a, b, _ = ILM_CLAUSE[key]
    return 1 if label == a else -1 if label in (b, "UNWIND") else 0


def render_ilmanen(ilm: Optional[Dict[str, Any]], fred: Optional[Dict[str, pd.Series]], chip: str) -> None:
    sec("Expected-returns lens (Ilmanen): style clauses and slow confirms · non-voting")
    if ilm is None:
        note("Needs the style ETFs (QUAL, SPHB, VLUE, MTUM, USMV) in the benchmark bars.")
        return
    g, row = ilm["g"], ilm["row"]
    legs = {k: f"{a}/{b}" for k, _, a, b in ILM_STYLES}
    legs["carry"] = "FXY, inverted"
    names = {"size": "Size", "qmj": "Quality vs junk", "vm": "Value vs momentum", "def": "Defensive (low vol)",
             "credit": "Credit (HY vs Treasuries)", "carry": "Carry (yen)"}
    word = {1: "leads", -1: "lags", 0: "no strong prior"}
    items = []
    for key in ("size", "qmj", "vm", "def", "credit", "carry"):
        lab_ = str(row.get(f"cl_{key}") or "n/a")
        z = _n(row.get(f"z_{key}"), np.nan)
        e = ILM_EXPECT.get(key, {}).get(chip, 0)
        d = _ilm_dir(lab_, key)
        tone = "good" if (e and d == e) else "warn" if (e and d == -e) else ""
        sub = f"z {z:+.1f} · {legs[key]}" + (f" · book in {chip}: {word[e]}" if chip in LABELS else "")
        if key == "carry" and lab_ == "UNWIND":
            sub, tone = f"FXY {_n(row.get('fxy_5')):+.1f}% in 5 sessions · cut size 30-50%", "bad"
        items.append(kpi_html(names[key], lab_, sub, tone))
    kpi_row(items)
    tape, conf, sig = str(row.get("style_tape") or "n/a"), str(row.get("ilm_confirm") or "n/a"), str(row.get("ilm_sig") or "n/a")
    dd, tp, vp = _n(row.get("spy_dd"), np.nan), _n(row.get("trend_pct"), np.nan), _n(row.get("vm_pct"), np.nan)
    kpi_row([
        kpi_html("Style tape", tape, f"net {_n(row.get('style_net')):+.0f} of 5 risk-on vs defensive clauses",
                 "good" if tape == "RISK-ON STYLES" else "bad" if tape == "DEFENSIVE STYLES" else ""),
        kpi_html("Ilmanen signature", sig, f"{conf.lower()} the {chip} chip" if chip in LABELS else "no chip to compare",
                 "good" if conf == "CONFIRMS" else "warn" if conf == "CONTRADICTS" else ""),
        kpi_html("SPY drawdown (52-week high)", pct(dd, 1),
                 "deep: the book's strongest equity-premium signal comes after big drawdowns" if dd <= -0.15
                 else "near the highs" if dd > -0.05 else "a normal pullback",
                 "info" if dd <= -0.15 else ""),
        kpi_html("SPY vs 5-year trend", f"{tp:.0%} pct" if np.isfinite(tp) else "n/a",
                 "stretched: lower expected returns ahead" if tp >= 0.9 else "cheap vs its trend" if tp <= 0.1
                 else "percentile of its own history (valuation stand-in)", "warn" if tp >= 0.9 else "info" if tp <= 0.1 else ""),
        kpi_html("Value vs momentum, 3 years", f"{vp:.0%} pct" if np.isfinite(vp) else "n/a",
                 "value drought: the book expects value to recover after long underperformance" if vp <= 0.2
                 else "momentum drought" if vp >= 0.8 else "VLUE/MTUM 3-year return vs its history", "info" if vp <= 0.2 else ""),
    ])
    fr = ilmanen_fred(fred)
    hy, cv, rr = fr.get("BAMLH0A0HYM2"), fr.get("T10Y2Y"), fr.get("DFII10")
    cp = _n(row.get("credit_pct"), np.nan)
    slow = []
    if hy:
        wide = hy["pct_3y"] >= 0.67
        slow.append(kpi_html("High-yield spread (FRED)", f"{hy['last']:.2f}%",
                             f"3y pct {hy['pct_3y']:.0%}, 1m {hy['chg_1m']:+.2f} · " + ("widening fast: early Crisis warning" if hy["chg_1m"] > 0.5
                                                                                           else "wide" if wide else "tight: supports Steady" if hy["pct_3y"] <= 0.33 else "middle of range"),
                             "bad" if hy["chg_1m"] > 0.5 or wide else "good" if hy["pct_3y"] <= 0.33 else ""))
    else:
        slow.append(kpi_html("Credit level (HYG / IEF)", f"{cp:.0%} pct" if np.isfinite(cp) else "n/a",
                             "3-year percentile of the ratio; low = spreads wide. Load FRED in Macro for the spread itself",
                             "bad" if cp <= 0.2 else "good" if cp >= 0.8 else ""))
    slow.append(kpi_html("Curve 10y-2y (FRED)", f"{cv['last']:+.2f}%" if cv else "load FRED",
                         ("inverted" if cv["last"] < 0 else "steep: term premium paid, better bond returns ahead" if cv["last"] >= 1
                          else "flat") + f" · 1m {cv['chg_1m']:+.2f}" if cv else "Market > Macro loads it", "warn" if cv and cv["last"] < 0 else ""))
    slow.append(kpi_html("Real yield 10y (FRED)", f"{rr['last']:.2f}%" if rr else "load FRED",
                         ("restrictive (War Room zone above 1.5%)" if rr["last"] > 1.5 else "not restrictive") + f" · 1m {rr['chg_1m']:+.2f}"
                         if rr else "DFII10, the War Room's real-rate gate", "warn" if rr and rr["last"] > 1.5 else ""))
    slow.append(kpi_html("Climate chip", chip, "the fast regime these clauses annotate", ""))
    kpi_row(slow)

    # signature bars + conditions
    c1, c2 = st.columns([2, 3])
    ck = ilm["checks"]
    sg = pd.DataFrame([{"climate": r_, "share": _n(row.get(f"sig_{r_}"), np.nan),
                        "met": int(((ck["climate"] == r_) & (ck["holds"] == "yes")).sum()),
                        "of": int(((ck["climate"] == r_) & (ck["holds"] != "n/a")).sum())} for r_ in ILM_SIGNATURE])
    sg["label"] = sg["met"].astype(str) + " of " + sg["of"].astype(str)
    sg["is_chip"] = np.where(sg["climate"] == chip, "chip", "other")
    bars = alt.Chart(sg, title="Ilmanen signature: share of the book's conditions that hold").mark_bar(
        cornerRadiusEnd=4, size=16).encode(
        y=alt.Y("climate:N", sort=list(ILM_SIGNATURE), title=None),
        x=alt.X("share:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color("is_chip:N", scale=alt.Scale(domain=["chip", "other"], range=[C_ACCENT, "#3a3a4a"]), legend=None),
        tooltip=["climate", "label", alt.Tooltip("share:Q", format=".0%")])
    txt = alt.Chart(sg).mark_text(align="left", dx=6, color=C_TEXT, fontSize=10, font="Fira Code, monospace").encode(
        y=alt.Y("climate:N", sort=list(ILM_SIGNATURE)), x="share:Q", text="label:N")
    rule = alt.Chart(pd.DataFrame({"v": [0.6]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="v:Q")
    with c1:
        show_chart(_alt(bars + txt + rule, 200))
        note("Amber = the current chip. Dashed line = 60%, the bar a climate needs to count as the book's match.")
    with c2:
        show_df(ilm["checks"], height=245)

    # style clauses over the last year, weekly
    rows_ = []
    w = period_end_rows(g, "W-FRI").iloc[-52:]
    chip_w = ilm.get("chip_hist")
    for key in ("size", "qmj", "vm", "def", "credit", "carry"):
        rows_.append(pd.DataFrame({"week": w.index, "style": names[key], "z": w[f"z_{key}"].clip(-2.5, 2.5).to_numpy(float),
                                   "clause": w[f"cl_{key}"].to_numpy()}))
    W = pd.concat(rows_, ignore_index=True).dropna(subset=["z"])
    if len(W):
        W["wk"] = W["week"].dt.strftime("%d %b %y")
        if chip_w is not None:
            W["chip"] = chip_w.reindex(W["week"]).fillna("").astype(str).to_numpy()
        else:
            W["chip"] = ""
        order_w = list(dict.fromkeys(W.sort_values("week")["wk"]))
        heat = alt.Chart(W, title="Style clauses, weekly (z of the 20-session ratio change; blue = the style beats its benchmark)").mark_rect(
            stroke=C_BG, strokeWidth=1.2).encode(
            x=alt.X("wk:O", sort=order_w, title=None, axis=alt.Axis(values=order_w[::6], labelAngle=0, ticks=False, domain=False)),
            y=alt.Y("style:N", sort=[names[k] for k in ("size", "qmj", "vm", "def", "credit", "carry")], title=None,
                    axis=alt.Axis(labelLimit=240, ticks=False, domain=False, labelOverlap=False)),
            color=alt.Color("z:Q", scale=alt.Scale(domain=[-1.5, 0, 1.5], range=[C_RED, "#383835", C_BLUE], clamp=True, interpolate="lab"),
                            legend=alt.Legend(orient="top", title="red = style lagging · blue = style leading", direction="horizontal",
                                              gradientLength=240, titleLimit=600, labelFontSize=10, titleFontSize=11)),
            tooltip=[alt.Tooltip("wk:N", title="week ending"), "style", "clause", alt.Tooltip("z:Q", format="+.2f"),
                     alt.Tooltip("chip:N", title="climate chip")])
        show_chart(_alt(heat, 30 * 6 + 120))

    # history check: style x climate
    H = ilm.get("history")
    if H is not None and len(H):
        Hc = H.copy()
        Hc["glyph"] = Hc["expected"].map({1: "▲", -1: "▼", 0: "·"})
        Hc["txt"] = [("" if not np.isfinite(m) else f"{m:+.1f}% {gl}") for m, gl in zip(Hc["mean"], Hc["glyph"])]
        clim_order = list(LABELS) + ["MIXED"]
        sty_order = [nm for _, nm, _, _ in ILM_STYLES]
        base = alt.Chart(Hc).encode(x=alt.X("climate:N", sort=clim_order, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
                                    y=alt.Y("style:N", sort=sty_order, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)))
        cells = base.mark_rect(stroke=C_BG, strokeWidth=2).encode(
            color=alt.Color("mean:Q", scale=alt.Scale(domain=[-3, 0, 3], range=[C_RED, "#383835", C_BLUE], clamp=True, interpolate="lab"),
                            legend=alt.Legend(orient="bottom", title="average next-20-session return of the ratio, %", direction="horizontal",
                                              gradientLength=240, titleLimit=600, labelFontSize=10, titleFontSize=11)),
            tooltip=["style", "legs", "climate", alt.Tooltip("sessions:Q", format="d"), alt.Tooltip("mean:Q", format="+.2f", title="mean %"),
                     alt.Tooltip("t:Q", format="+.1f", title="t (Newey-West)"), alt.Tooltip("hit:Q", format=".0%", title="up share"),
                     alt.Tooltip("all_days:Q", format="+.2f", title="all days %"), "check"])
        now = base.transform_filter(alt.datum.climate == chip).mark_rect(filled=False, stroke=C_ACCENT, strokeWidth=2.5)
        labels = base.mark_text(color=C_TEXT, fontSize=11, font="Fira Code, monospace").encode(text="txt:N")
        hv = Hc[Hc["check"].isin(["agrees", "disagrees"])][["style", "climate", "mean", "t", "check"]]
        agree_n, dis_n = int((Hc["check"] == "agrees").sum()), int((Hc["check"] == "disagrees").sum())
        tested = int(Hc["check"].isin(["agrees", "disagrees", "unclear"]).sum())
        verdict_html = kpi_html("Book vs your history", f"{agree_n} agree / {dis_n} disagree",
                                f"of {tested} cells with a prior; the others have |t| below 2",
                                "good" if agree_n > dis_n else "warn" if dis_n > agree_n else "")
        c1, c2 = st.columns([3, 2])
        with c1:
            show_chart(_alt((cells + now + labels).properties(
                title="History check: what each style did after each climate reading (▲ book expects it to lead, ▼ to lag)"), 330))
        with c2:
            c2.markdown(verdict_html, unsafe_allow_html=True)
            show_df(hv if len(hv) else Hc[["style", "climate", "mean", "t", "check"]].head(8), height=220,
                    column_config={"mean": st.column_config.NumberColumn("mean %", format="%+.2f"),
                                   "t": st.column_config.NumberColumn(format="%+.1f")})
        note("Amber outline = today's chip. Descriptive and in-sample: 20-session windows overlap and most climates have only a "
             "few hundred sessions, so treat a single cell as a hint, not a rule.")
    with st.expander("What the Ilmanen lens maps, how to use it, and the sources"):
        st.markdown(ILM_GUIDE)


def render_credit(cfg, closes) -> None:
    sec("Credit canary")
    c = st.columns([2, 3])
    mode = c[0].radio("Credit measure", ["auto", "proxy", "fred"], horizontal=True, key="cr_mode",
                      format_func={"auto": "Auto", "proxy": "HYG / IEF proxy", "fred": "High-yield OAS (FRED)"}.get,
                      help="Auto uses the FRED high-yield spread when a FRED key is set (or in Demo), otherwise the ETF proxy.")
    oas = None
    if mode in ("auto", "fred"):
        if cfg["source"] == "demo":
            oas = demo_macro()["BAMLH0A0HYM2"]
        elif cfg.get("fred_key"):
            try:
                oas = memo(("fred_hy", date.today().isoformat()),
                           lambda: fred_series("BAMLH0A0HYM2", cfg["fred_key"], (date.today() - timedelta(days=12 * 365)).isoformat()))
            except Exception as e:
                c[1].caption(f"FRED: {type(e).__name__}; using the ETF proxy.")
        elif mode == "fred":
            c[1].caption("No FRED key in the sidebar; using the ETF proxy.")
    cc = credit_canary(closes, oas)
    if not cc:
        warnbox("Credit canary needs SPY plus HYG and IEF, or a FRED key.")
        return
    st.session_state["credit_state"] = {"state": cc["state"], "source": cc["source"]}
    df, last, u = cc["df"], cc["last"], cc["unit"]
    colr = {"STRESS": C_RED, "DIVERGENCE": C_ACCENT, "WIDENING": C_ACCENT, "COMPLACENT": C_BLUE, "CALM": C_GREEN}
    why = {"STRESS": "Spreads jumped over 20 sessions: credit confirms an equity break. This is the input CRISIS uses.",
           "DIVERGENCE": "Spreads are in a widening trend while SPY sits near its high: the canary pattern. Context, not a sell signal.",
           "WIDENING": "Spreads trend wider over three months: tighten risk on new longs, especially if breadth diverges too.",
           "COMPLACENT": "Spreads are in the tightest tenth of five years: late-cycle pricing that tends to reverse within a couple of years. Hedges are often cheap here.",
           "CALM": "No credit warning: spreads are not trending wider and not historically tight."}
    md(hero_html(f"CREDIT {cc['state']}", colr[cc["state"]], f"Measured with {cc['source']}", why[cc["state"]]))
    fmt = (lambda v: f"{v:+.2f} pts") if u == "pts" else (lambda v: f"{v:+.2f}%")
    kpi_row([
        kpi_html("Level", f"{_n(last['stress']):.2f}{' pts' if u == 'pts' else ''}" if u == "pts" else "proxy",
                 f"{pct(last.get('level_pct'))} of its five-year range" if cc["is_oas"] else "level percentile needs FRED"),
        kpi_html("20-day change", fmt(_n(last["chg20"])), f"z {_n(last['z20']):+.1f} (stress at +1)",
                 "bad" if bool(last["STRESS"]) else ""),
        kpi_html("63-day change", fmt(_n(last["chg63"])), f"z {_n(last['z63']):+.1f} (widening at +0.5)",
                 "warn" if bool(last["WIDENING"]) else ""),
        kpi_html("SPY vs 52-week high", pct(cc["spy_off_high"], 1), "divergence when within 3%"),
        kpi_html("Flags on", ", ".join(f for f in CREDIT_FLAGS if bool(last[f])) or "none", "STRESS > DIVERGENCE > WIDENING > COMPLACENT"),
    ])
    t = df.tail(504).reset_index().rename(columns={"index": "date"})
    t["date"] = pd.to_datetime(t.iloc[:, 0])
    marks = []
    for f in CREDIT_FLAGS:
        m_ = t[t[f].fillna(False).astype(bool)][["date", "stress", "spy"]].assign(flag=f)
        marks.append(m_)
    mk = pd.concat(marks) if marks else pd.DataFrame()
    fdom, frng = CREDIT_FLAGS, [C_RED, C_ACCENT, "#e8c07a", C_BLUE]
    c1, c2 = st.columns(2)
    with c1:
        t["spread index"], t["63-day mean"] = t["stress"], t["sma63"]
        ln = alt.Chart(t).transform_fold(["spread index", "63-day mean"], as_=["series", "value"]).mark_line(strokeWidth=1.5).encode(
            x=alt.X("date:T", title=None), y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", scale=alt.Scale(domain=["spread index", "63-day mean"], range=[C_TEXT, C_MUTED]),
                            legend=alt.Legend(orient="top", title=None)))
        layers = [ln]
        if len(mk):
            layers.append(alt.Chart(mk).mark_circle(size=22, opacity=0.8).encode(
                x="date:T", y="stress:Q", color=alt.Color("flag:N", scale=alt.Scale(domain=fdom, range=frng),
                                                          legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["date:T", "flag", alt.Tooltip("stress:Q", format=".2f")]))
        show_chart(_alt(alt.layer(*layers).resolve_scale(color="independent").properties(
            title=f"{cc['source']}: up = wider spreads (with 63-day mean)"), 300))
    with c2:
        ln = alt.Chart(t).mark_line(color=C_TEXT, strokeWidth=1.5).encode(
            x=alt.X("date:T", title=None), y=alt.Y("spy:Q", title=None, scale=alt.Scale(zero=False)))
        layers = [ln]
        if len(mk):
            layers.append(alt.Chart(mk[mk["flag"].isin(["STRESS", "DIVERGENCE"])]).mark_circle(size=26, opacity=0.85).encode(
                x="date:T", y="spy:Q", color=alt.Color("flag:N", scale=alt.Scale(domain=fdom, range=frng), legend=None),
                tooltip=["date:T", "flag", alt.Tooltip("spy:Q", format=",.2f")]))
        show_chart(_alt(alt.layer(*layers).properties(title="SPY with stress and divergence days"), 300))
    with st.expander("Did these flags precede drawdowns here? (event study)"):
        note("For each flag's first day (20-session cooldown): SPY's worst drawdown and return over the next 63 sessions, "
             "against every day. With five years of history there are only a handful of events, so this is a sanity check, "
             "not proof; the research above is the main evidence.")
        if st.button("Run the credit event study", key="cr_study"):
            st.session_state["cr_study_res"] = credit_event_study(df)
        res = st.session_state.get("cr_study_res")
        if res is not None:
            P_ = st.column_config.NumberColumn
            show_df(res, column_config={"fwd_ret": P_("63d return", format="percent"),
                                        "median_max_dd": P_("median max drawdown", format="percent"),
                                        "p_dd_10": P_("P(drawdown 10%+)", format="percent"),
                                        "p_dd_5": P_("P(drawdown 5%+)", format="percent")})
    note("Credit spreads predict the economy (Gilchrist and Zakrajsek), and very tight spreads predict a later reversal "
         "(Lopez-Salido, Stein and Zakrajsek), but stocks lead credit day to day (Hilscher, Pollet and Wilson) and "
         "widening alone gives many false alarms. So STRESS confirms CRISIS in the checklist, and the other flags are "
         "context. The proxy compares HYG with IEF because TLT's long duration makes HYG/TLT mostly a rate bet.")
