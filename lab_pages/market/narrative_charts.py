"""Market > Narrative charts tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BG, C_BLUE, C_MUTED, C_RED, C_TEXT, NAR_RISK_OFF, NC_A, NC_B, NC_MA200, NC_MA50, NC_YEXT, _alt, _esc,
    _n, _nc_legend, _nc_lines, _nc_x, _nc_xscale, dow_theory, hero_html, kpi_html, kpi_row, md, note, period_end_rows,
    robust_z, sec, show_chart, show_df, warnbox,
)


# ---- CMT views of the narrative ---------------------------------------------------------------------------------------
#  Pring's business cycle: bonds (TLT), stocks (SPY) and commodities (DBC) are each bullish above their 12-month moving
#    average on month-end closes; the three-way combination is the stage. Six stages run bonds -> stocks -> commodities
#    turning up, then the same order turning down; VII and VIII are off-cycle combinations (pring.com). His timing
#    ratios are bond/commodity (Stage I), stock/commodity (II) and commodity/bond (III) with the KST.
#  KST (Pring, daily set): 10-SMA of ROC10 x1 + 10-SMA of ROC15 x2 + 10-SMA of ROC20 x3 + 15-SMA of ROC30 x4; signal = 9-SMA.
#  Murphy's intermarket relationships: classic signs between bonds, stocks, commodities, the dollar and gold.
#  Dow Theory: the industrials (DIA) and transports (IYT) must confirm each other's new highs or lows.

PRING_LEGS = [("Bonds", "TLT"), ("Stocks", "SPY"), ("Commodities", "DBC")]


PRING_STAGE = {(1, 0, 0): "I", (1, 1, 0): "II", (1, 1, 1): "III", (0, 1, 1): "IV", (0, 0, 1): "V", (0, 0, 0): "VI",
               (0, 1, 0): "VII", (1, 0, 1): "VIII"}


PRING_ORDER = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]


PRING_READ = {
    "I": ("Bonds turn up", "Rates have peaked: bonds are bullish while stocks and commodities are still falling. Pring's first "
                           "buy of the cycle is bonds (the bond/commodity ratio)."),
    "II": ("Stocks join bonds", "Bonds and stocks bullish, commodities still bearish: the early-expansion stage, historically "
                                "the best one for equities (the stock/commodity ratio)."),
    "III": ("All three bullish", "Bonds, stocks and commodities all above their 12-month averages: mid-expansion. Commodities "
                                 "are next to lead (the commodity/bond ratio)."),
    "IV": ("Bonds roll over", "Bonds have peaked as inflation pressure builds while stocks and commodities still rise: late "
                              "expansion. Rates are now a headwind for multiples."),
    "V": ("Stocks roll over", "Only commodities are bullish: the late-cycle inflation stage. Breakouts fail more often here."),
    "VI": ("All three bearish", "Bonds, stocks and commodities all below their 12-month averages: contraction. The next turn up "
                                "comes from bonds."),
    "VII": ("Off-cycle: stocks alone", "Stocks bullish while bonds and commodities are bearish. Not one of Pring's six stages, "
                                       "so the cycle read is unconfirmed."),
    "VIII": ("Off-cycle: stocks lagging", "Bonds and commodities bullish while stocks are bearish. Not one of Pring's six stages."),
}


KST_ROC, KST_SMA, KST_W, KST_SIG = (10, 15, 20, 30), (10, 10, 10, 15), (1, 2, 3, 4), 9


PRING_RATIOS = [("TLT", "DBC", "Bonds / commodities", "Stage I timing: a KST buy says bonds are taking over from commodities. "
                 "Its mirror, commodities / bonds, is the Stage III signal."),
                ("SPY", "DBC", "Stocks / commodities", "Stage II timing: a KST buy says stocks are taking over from commodities.")]


MURPHY = [("Bonds and stocks", "TLT", "SPY", 1, "Bond prices usually trend with stocks and turn first. The link flips negative in "
           "deflation scares and flights to safety."),
          ("Commodities and bonds", "DBC", "TLT", -1, "Rising commodities mean inflation pressure, which pushes bond prices down."),
          ("Dollar and commodities", "UUP", "DBC", -1, "A rising dollar usually weighs on dollar-priced commodities."),
          ("Dollar and gold", "UUP", "GLD", -1, "Gold usually trades against the dollar."),
          ("Copper/gold and bonds", "CPER/GLD", "TLT", -1, "Copper beating gold goes with rising yields, so with falling bond prices."),
          ("Yen and stocks", "FXY", "SPY", -1, "The yen is a funding and haven currency: it rallies when stocks sell off.")]


CMT_RATIOS = [("Stocks / bonds", "SPY", "TLT", "risk"), ("Commodities / bonds", "DBC", "TLT", "inflation"),
              ("Copper / gold", "CPER", "GLD", "risk"), ("High yield / Treasuries", "HYG", "IEF", "risk"),
              ("Discretionary / staples", "XLY", "XLP", "risk"), ("Small / large", "IWM", "SPY", "risk"),
              ("Equal / cap weight", "RSP", "SPY", "risk"), ("Semis / market", "SMH", "SPY", "risk")]


# Weekly weather map: every force signed so that + = tailwind for stocks
WX_ROWS = [("Growth news", "nar_growth", 2.0), ("Policy (dovish = +)", "nar_monetary", -2.0),
           ("Risk premium (compressing = +)", "nar_premium", -2.0), ("Hedging (unwinding = +)", "nar_hedging", -2.0),
           ("Risk appetite (RORO)", "roro_20", 1.0), ("Credit (HYG / IEF)", "credit_20", 1.0), ("Copper / gold", "cg_20", 1.0),
           ("Dollar (weaker = +)", "usd_20", -1.0), ("Yen carry (FXY falling = +)", "carry_z", -1.0),
           ("Volatility (calmer = +)", "vol_z", -1.0), ("Leadership pairs", "lead_z", 1.0)]


WX_NET = "NET (average)"


def kst(x: pd.Series) -> pd.DataFrame:
    k = sum(w * ((x / x.shift(n) - 1) * 100).rolling(s, min_periods=s).mean() for n, s, w in zip(KST_ROC, KST_SMA, KST_W))
    return pd.DataFrame({"kst": k, "signal": k.rolling(KST_SIG, min_periods=KST_SIG).mean()}, index=x.index)


def last_cross(a: pd.Series, b: pd.Series) -> Tuple[str, Optional[pd.Timestamp]]:
    """Which side `a` is on vs `b` now, and the session it got there."""
    d = (a - b).dropna()
    if d.empty:
        return "", None
    side = np.sign(d)
    flips = side.ne(side.shift()) & side.shift().notna()
    when = d.index[flips.to_numpy()][-1] if flips.any() else None
    return ("above" if side.iloc[-1] > 0 else "below"), when


def pring_stages(closes: pd.DataFrame) -> Optional[Dict[str, Any]]:
    legs = [t for _, t in PRING_LEGS]
    if any(t not in closes.columns for t in legs):
        return None
    c = closes[legs].dropna()
    if len(c) < 300:
        return None
    m = period_end_rows(c, "M")
    ma = m.rolling(12, min_periods=12).mean()
    ok = ma.notna().all(axis=1).to_numpy()
    m, ma = m[ok], ma[ok]
    if len(m) < 2:
        return None
    bull = (m > ma).astype(int)
    out = pd.DataFrame({"stage": [PRING_STAGE[tuple(r)] for r in bull.to_numpy().tolist()]}, index=m.index)
    out["num"] = out["stage"].map({s: i + 1 for i, s in enumerate(PRING_ORDER)})
    run = lambda s: int((s.iloc[::-1] == s.iloc[-1]).astype(int).cumprod().sum())
    legs_now = []
    for nm, t in PRING_LEGS:
        out[t], out[f"{t}_ma"], out[f"{t}_bull"] = m[t], ma[t], bull[t]
        legs_now.append({"market": nm, "etf": t, "close": float(m[t].iloc[-1]), "ma12": float(ma[t].iloc[-1]),
                         "vs_ma": float(m[t].iloc[-1] / ma[t].iloc[-1] - 1),
                         "reading": "BULLISH" if bull[t].iloc[-1] else "BEARISH", "months": run(bull[t])})
    last = out.index[-1]
    return {"m": out, "stage": out["stage"].iloc[-1], "age": run(out["stage"]), "legs": pd.DataFrame(legs_now),
            "provisional": bool((last + pd.offsets.BMonthEnd(0)).normalize() != last.normalize()), "asof": last}


def narrative_weather(f: pd.DataFrame, weeks: int = 52) -> pd.DataFrame:
    """Long frame (week, force, value) of the narrative forces at each week's last session, + = tailwind for stocks."""
    g = pd.DataFrame(index=f.index)
    for col in {c_ for _, c_, _ in WX_ROWS} - {"carry_z", "lead_z"}:
        g[col] = f[col] if col in f else np.nan
    g["carry_z"] = robust_z(f["carry_5"]) if "carry_5" in f and pd.Series(f["carry_5"]).notna().sum() > 130 else np.nan
    g["lead_z"] = (f["lead_all"] - 0.5) * 4 if "lead_all" in f else np.nan
    w = period_end_rows(g, "W-FRI").iloc[-weeks:]
    rows = []
    for lab_, col, k in WX_ROWS:
        v = (w[col].astype(float) * k).clip(-2.5, 2.5)
        rows.append(pd.DataFrame({"week": w.index, "force": lab_, "value": v.to_numpy()}))
    long = pd.concat(rows, ignore_index=True)
    net = long.groupby("week")["value"].mean().reset_index().assign(force=WX_NET)
    return pd.concat([net[["week", "force", "value"]], long], ignore_index=True)


def murphy_map(closes: pd.DataFrame, win: int = 63, months: int = 36) -> Tuple[pd.DataFrame, pd.DataFrame]:
    def ret(key):
        if "/" in key:
            a, b = key.split("/")
            return (closes[a] / closes[b]).pct_change(fill_method=None) if a in closes and b in closes else None
        return closes[key].pct_change(fill_method=None) if key in closes else None
    cells, rows = [], []
    for name, a, b, sgn, why in MURPHY:
        ra, rb = ret(a), ret(b)
        if ra is None or rb is None:
            continue
        cor = ra.rolling(win, min_periods=int(win * 0.65)).corr(rb).dropna()
        if len(cor) < 60:
            continue
        me = period_end_rows(cor.to_frame("c"), "M")["c"].iloc[-months:]
        cells.append(pd.DataFrame({"month": me.index, "relationship": name, "corr": me.to_numpy(), "agree": me.to_numpy() * sgn}))
        now, yr = float(cor.iloc[-1]), float(cor.iloc[-252:].median())
        state = "holding" if now * sgn > 0.15 else "broken" if now * sgn < -0.15 else "weak"
        rows.append({"relationship": name, "legs": f"{a} vs {b}", "classic": "+" if sgn > 0 else "-", "corr now": now,
                     "1y median": yr, "status": state, "why": why})
    return (pd.concat(cells, ignore_index=True) if cells else pd.DataFrame()), pd.DataFrame(rows)


def ratio_trend(x: pd.Series) -> Dict[str, Any]:
    s50, s200 = x.rolling(50, min_periods=40).mean(), x.rolling(200, min_periods=150).mean()
    v, a, b = float(x.iloc[-1]), float(s50.iloc[-1]), float(s200.iloc[-1])
    if not (np.isfinite(a) and np.isfinite(b)):
        state = "n/a"
    elif v > a:
        state = "RISING" if a > b else "TURNING UP"
    else:
        state = "FALLING" if a < b else "TURNING DOWN"
    return {"state": state, "s50": s50, "s200": s200, "vs50": v / a - 1 if np.isfinite(a) else np.nan}


NC_TAIL, NC_HEAD, NC_MID = C_BLUE, C_RED, "#383835"


NC_SIDE = {"Tailwind narrative": NC_TAIL, "Headwind narrative": NC_HEAD, "Mixed": NC_MID}


NC_LOOK = {"6M": 126, "1Y": 252, "2Y": 504, "5Y": 1260}


NAR_SHORT = {"GROWTH NEWS": "growth news", "GROWTH SCARE": "growth scare", "HAWKISH": "hawkish", "DOVISH": "dovish",
             "RISK PREMIUM UP": "premium up", "PREMIUM COMPRESSION": "compression", "FLIGHT TO SAFETY": "flight to safety",
             "SAFETY UNWIND": "safety unwind"}


CURVE_QUADS = [(1, 1, "BEAR STEEPENER"), (1, -1, "BEAR FLATTENER"), (-1, 1, "BULL STEEPENER"), (-1, -1, "BULL FLATTENER")]


GI_QUADS = [(1, -1, "GOLDILOCKS"), (1, 1, "REFLATION"), (-1, 1, "STAGFLATION SCARE"), (-1, -1, "DEFLATION SCARE")]


NARC_GUIDE = """
#### How to read this tab
Everything here is the **Narratives** tab drawn the way a technician would chart it. Up and blue always mean better for
stocks; red always means worse.

**The narrative on the chart.** SPY on a log scale with its 50- and 200-day averages, shaded by the narrative running at
the time (blue = a tailwind narrative such as growth news or dovish policy, red = a headwind such as hawkish policy, a
bear steepener or a flight to safety). Below it, on the same time axis: risk appetite (RORO) and the stock-bond
correlation. When the shading turns red while price is still above its 50-day, the tape is ignoring the macro story; that
divergence usually resolves one way or the other.

**Weather map.** Each row is one force, signed so that blue helps stocks, sampled at each week's last session. The top
row is the average. Read it like a heat map of the last year: a column turning red from the top rows down is a broadening
risk-off move; a single red row (say, the dollar) is a narrow one.

**Pring's business cycle.** Martin Pring's six stages come from three markets against their 12-month moving averages on
month-end closes: bonds (TLT), stocks (SPY) and commodities (DBC, standing in for the CRB index). Bonds turn first, then
stocks, then commodities, and they peak in the same order. Stage II (bonds and stocks up, commodities down) is the
classic best stage for equities; Stages V and VI are the worst. The current month uses the latest close, so it can still
change before month-end. Pring times the turns with the KST, a weighted sum of four smoothed rates of change, on the
bond/commodity and stock/commodity ratios.

**Compasses.** Relative-rotation style: the dot is today, the tail is the last 60 sessions in 5-session steps. The curve
compass plots the 20-session change in yield level against the change in slope (a bear steepener, top right, is the War
Room's multiple-killer). The growth/inflation compass is the market-implied quadrant.

**Ratio charts.** The standard intermarket ratios with 50- and 200-day averages on a log scale. Rising means the ratio
is above a rising 50-day that is above the 200-day; "turning" means price has crossed the 50-day but the averages
haven't crossed yet.

**Murphy's relationships.** John Murphy's intermarket rules: bonds trend with stocks, commodities against bonds, the
dollar against commodities and gold. Each cell is the 63-session correlation of daily returns, colored by whether it has
the classic sign (blue) or the opposite one (red). Broken relationships are themselves the narrative: bonds and stocks
falling together means inflation is in charge; a positive yen-stocks link means carry is not the driver.

**Dow Theory (simplified).** The industrials (DIA) and transports (IYT) must confirm each other: a 52-week closing high
in one needs a 52-week high in the other within three months. The primary trend is the last confirmed signal and stays
in force until the opposite signal is confirmed. A non-confirmation is a warning, not a sell signal.

All of this is weather: it sets sit, reroute or size, never which name to buy.

#### Sources
[Pring, How to use the business cycle as a pro-active risk management investment tool, part 2](https://www.pring.com/how-to-use-the-business-cycle-as-a-pro-active-risk-management-investment-tool-part-2/) ·
[Pring on StockCharts, The Business Cycle is Edging its Way to a More Inflationary Stage (2024)](https://articles.stockcharts.com/article/members-articles-pring-2024-03-the-business-cycle-is-edging-i-708/) ·
[Know Sure Thing formula (TradingView)](https://ru.tradingview.com/support/solutions/43000502329/) ·
John J. Murphy, *Intermarket Analysis* (Wiley, 2004) and *Technical Analysis of the Financial Markets* (1999), chapters on
intermarket analysis and Dow Theory · Robert Rhea, *The Dow Theory* (1932) · Julius de Kempenaer, Relative Rotation Graphs ·
Cieslak & Pang (2021) for the narrative shading (see the Narratives tab)
"""


def nar_side(tag: str) -> str:
    return "Headwind narrative" if tag in NAR_RISK_OFF else "Mixed" if tag in ("MIXED", "", None) else "Tailwind narrative"


def _nc_price(d: pd.DataFrame, segs: pd.DataFrame, labels: pd.DataFrame, dom) -> Any:
    xs = _nc_x(dom)
    cols = ["SPY", "50-day", "200-day"]
    long = d.reset_index().melt("date", cols, "series", "value").dropna()
    lo, hi = float(long["value"].min()), float(long["value"].max())
    ys = alt.Scale(type="log", domain=[lo * 0.985, hi * 1.03], nice=False)
    bands = alt.Chart(segs).mark_rect(opacity=0.17).encode(
        x=alt.X("start:T", scale=_nc_xscale(dom), title=None), x2="end:T",
        color=alt.Color("side:N", scale=alt.Scale(domain=list(NC_SIDE), range=list(NC_SIDE.values())),
                        legend=alt.Legend(orient="top", title=None, symbolType="square", symbolOpacity=0.6, labelFontSize=11)),
        tooltip=["narrative", "side", "from", "to", alt.Tooltip("sessions:Q", format="d")])
    lines = alt.Chart(long).mark_line().encode(
        x=xs, y=alt.Y("value:Q", scale=ys, title="SPY (log scale)", axis=alt.Axis(minExtent=NC_YEXT, maxExtent=NC_YEXT, tickCount=6)),
        color=alt.Color("series:N", sort=cols, scale=alt.Scale(domain=cols, range=[C_TEXT, NC_MA50, NC_MA200]),
                        legend=alt.Legend(orient="top", title=None, labelFontSize=11)),
        strokeWidth=alt.StrokeWidth("series:N", sort=cols, scale=alt.Scale(domain=cols, range=[1.7, 1.3, 1.3]), legend=None))
    txt = alt.Chart(labels).mark_text(color=C_MUTED, fontSize=9, font="Fira Code, monospace", baseline="top").encode(
        x=alt.X("mid:T", scale=_nc_xscale(dom)), y=alt.Y("row:Q", scale=alt.Scale(domain=[0, 1]), axis=None), text="label:N")
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    rule = alt.Chart(d.reset_index()).mark_rule(color=C_MUTED).encode(
        x=xs, opacity=alt.condition(hover, alt.value(0.7), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("SPY:Q", format=",.2f"),
                 alt.Tooltip("50-day:Q", format=",.2f"), alt.Tooltip("200-day:Q", format=",.2f"), "narrative:N",
                 alt.Tooltip("RORO:Q", format="+.2f"), alt.Tooltip("stock-bond corr:Q", format="+.2f")]).add_params(hover)
    return alt.layer(bands, lines, rule, txt).resolve_scale(color="independent", y="independent")


def _nc_compass(f: pd.DataFrame, xc: str, yc: str, quads, xt: str, yt: str, title: str, n: int = 60, step: int = 5):
    t = f[[xc, yc]].dropna()
    if len(t) < n + 1:
        return None
    t = t.iloc[-(n + 1):].iloc[::-1].iloc[::step].iloc[::-1].copy()
    t["date"] = t.index.strftime("%Y-%m-%d")
    t["k"] = np.arange(len(t))
    lim = float(max(1.5, np.nanmax(np.abs(t[[xc, yc]].to_numpy(float))) * 1.25))
    sc = alt.Scale(domain=[-lim, lim], nice=False)
    X = alt.X(f"{xc}:Q", scale=sc, title=xt, axis=alt.Axis(grid=False, tickCount=5))
    Y = alt.Y(f"{yc}:Q", scale=sc, title=yt, axis=alt.Axis(grid=False, tickCount=5))
    zero = (alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color=C_MUTED, opacity=0.6).encode(x="v:Q") +
            alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color=C_MUTED, opacity=0.6).encode(y="v:Q"))
    q = pd.DataFrame([{"x": sx * lim * 0.96, "y": sy * lim * 0.95, "label": lab_.title(), "sx": sx, "sy": sy} for sx, sy, lab_ in quads])
    corners = []
    for sx in (1, -1):
        for sy in (1, -1):
            corners.append(alt.Chart(q[(q["sx"] == sx) & (q["sy"] == sy)]).mark_text(
                color=C_MUTED, fontSize=10, font="Fira Code, monospace", align="right" if sx > 0 else "left",
                baseline="top" if sy > 0 else "bottom").encode(x=alt.X("x:Q", scale=sc), y=alt.Y("y:Q", scale=sc), text="label:N"))
    tip = ["date", alt.Tooltip(f"{xc}:Q", title=xt, format="+.2f"), alt.Tooltip(f"{yc}:Q", title=yt, format="+.2f")]
    trail = alt.Chart(t).mark_line(color=C_ACCENT, strokeWidth=1.3, opacity=0.5).encode(x=X, y=Y, order="k:Q")
    pts = alt.Chart(t).mark_circle(color=C_ACCENT).encode(
        x=X, y=Y, size=alt.Size("k:Q", scale=alt.Scale(range=[16, 64]), legend=None),
        opacity=alt.Opacity("k:Q", scale=alt.Scale(range=[0.3, 0.9]), legend=None), tooltip=tip)
    head = t.iloc[[-1]].assign(lab="today")
    hd = (alt.Chart(head).mark_circle(size=190, color=C_ACCENT, stroke=C_TEXT, strokeWidth=1.5).encode(x=X, y=Y, tooltip=tip) +
          alt.Chart(head).mark_text(dx=12, dy=-10, color=C_TEXT, fontSize=10, font="Fira Code, monospace", align="left")
          .encode(x=X, y=Y, text="lab:N"))
    return alt.layer(zero, *corners, trail, pts, hd).properties(title=title)


def _nc_clock(stage: str):
    """Pring's six stages as a clock, Stage I at one o'clock, running clockwise."""
    d = pd.DataFrame({"stage": PRING_ORDER[:6], "v": 1.0, "i": range(6)})
    d["now"] = d["stage"] == stage
    d["what"] = [PRING_READ[s_][0] for s_ in d["stage"]]
    d["pos"] = d["i"] + 0.5
    sc = alt.Scale(domain=[0, 6], range=[0, 2 * math.pi])
    base = alt.Chart(d).encode(theta=alt.Theta("v:Q", stack=True, scale=sc), order=alt.Order("i:Q"))
    arc = base.mark_arc(innerRadius=58, outerRadius=116, stroke=C_BG, strokeWidth=3, cornerRadius=4).encode(
        color=alt.condition(alt.datum.now, alt.value(C_ACCENT), alt.value("#1d1d29")),
        tooltip=[alt.Tooltip("stage:N", title="stage"), alt.Tooltip("what:N", title="reading")])
    num = base.mark_text(radius=87, font="Orbitron, sans-serif", fontSize=15, fontWeight="bold").encode(
        text="stage:N", color=alt.condition(alt.datum.now, alt.value(C_BG), alt.value(C_TEXT)))
    labs = [alt.Chart(d[(d["i"] < 3) == right]).mark_text(
        radius=124, font="Fira Code, monospace", fontSize=10, align="left" if right else "right").encode(
        theta=alt.Theta("pos:Q", stack=None, scale=sc), text="what:N",
        color=alt.condition(alt.datum.now, alt.value(C_ACCENT), alt.value(C_MUTED))) for right in (True, False)]
    centre = alt.Chart(pd.DataFrame({"t": [stage if stage in PRING_ORDER[:6] else f"{stage}*"]})).mark_text(
        font="Orbitron, sans-serif", fontSize=26, fontWeight="bold", color=C_ACCENT).encode(text="t:N")
    return alt.layer(arc, num, *labs, centre)


def render_narrative_charts(nar, err, closes: pd.DataFrame) -> None:
    if nar is None:
        warnbox(f"Narrative charts unavailable: {err}")
        return
    f, row = nar["f"], nar["row"]
    tag = str(row.get("nar_tag") or "MIXED")
    P = pring_stages(closes)
    W = narrative_weather(f)
    mcells, mtab = murphy_map(closes)
    D = dow_theory(closes)
    ratios = []
    for nm, a, b, kind in CMT_RATIOS:
        if a in closes and b in closes:
            x = (closes[a] / closes[b]).dropna()
            if len(x) >= 260:
                ratios.append((nm, a, b, x, ratio_trend(x), kind))
    # ---- headline
    net = W[W["force"] == WX_NET].dropna()
    net_now = float(net["value"].iloc[-1]) if len(net) else np.nan
    side = nar_side(tag)
    k = [kpi_html("Narrative (20 sessions)", tag, f"{side.split()[0].lower()} for stocks · {int(_n(row.get('nar_age'), 0))} sessions",
                  "bad" if side.startswith("Head") else "good" if side.startswith("Tail") else ""),
         kpi_html("Weather this week", f"{net_now:+.2f}" if np.isfinite(net_now) else "n/a",
                  f"average of {len(WX_ROWS)} forces; + = tailwind", "good" if net_now > 0.3 else "bad" if net_now < -0.3 else "")]
    if P:
        stg = P["stage"]
        k.append(kpi_html("Business cycle (Pring)", f"Stage {stg}", f"{PRING_READ[stg][0]} · {P['age']} months"
                          + (" · month not closed" if P["provisional"] else ""),
                          "good" if stg in ("II", "III") else "bad" if stg in ("V", "VI") else "warn" if stg in ("IV", "VII", "VIII") else "info"))
    risk_r = [r_ for r_ in ratios if r_[5] == "risk"]
    if risk_r:
        up = sum(r_[4]["state"] == "RISING" for r_ in risk_r)
        dn = sum(r_[4]["state"] == "FALLING" for r_ in risk_r)
        k.append(kpi_html("Risk-on ratios", f"{up} up / {dn} down", f"of {len(risk_r)} ratio charts; the rest are turning",
                          "good" if up - dn >= 3 else "bad" if dn - up >= 3 else ""))
    if len(mtab):
        nh = int((mtab["status"] == "holding").sum())
        k.append(kpi_html("Murphy relationships", f"{nh} of {len(mtab)} holding",
                          ", ".join(mtab.loc[mtab["status"] == "broken", "relationship"].str.lower()) or "none broken",
                          "warn" if (mtab["status"] == "broken").sum() >= 2 else ""))
    if D:
        k.append(kpi_html("Dow Theory", f"PRIMARY {D['now']}", D["flag"] or (f"confirmed {D['since'].date()}" if D["since"] is not None else ""),
                          "warn" if D["flag"] else "good" if D["now"] == "UP" else "bad" if D["now"] == "DOWN" else ""))
    kpi_row(k)

    # ---- 1. narrative on the price chart
    sec("The narrative on the chart")
    look = st.radio("Window", list(NC_LOOK), index=1, horizontal=True, key="nc_look")
    n = NC_LOOK[look]
    spy = closes["SPY"].reindex(f.index)
    d = pd.DataFrame({"SPY": spy, "50-day": spy.rolling(50, min_periods=50).mean(), "200-day": spy.rolling(200, min_periods=200).mean(),
                      "RORO": f["roro_20"], "stock-bond corr": f["sb_corr"],
                      "narrative": f["nar_tag"].replace("", "MIXED").fillna("MIXED")}).iloc[-n:]
    d.index.name = "date"
    dom = (d.index[0], d.index[-1])
    g = (d["narrative"] != d["narrative"].shift()).cumsum()
    seg_rows = []
    for _, blk in d.groupby(g, sort=False):
        seg_rows.append({"start": blk.index[0], "narrative": blk["narrative"].iloc[0], "sessions": len(blk)})
    segs = pd.DataFrame(seg_rows)
    segs["end"] = list(segs["start"].iloc[1:]) + [d.index[-1] + pd.Timedelta(days=1)]
    segs["side"] = segs["narrative"].map(nar_side)
    segs["from"], segs["to"] = segs["start"].dt.strftime("%Y-%m-%d"), (segs["end"] - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    lab_rows, k_ = [], 0
    for r_ in segs.itertuples():
        txt = NAR_SHORT.get(r_.narrative, "")
        if txt and r_.sessions / n * 1350 >= 6.3 * len(txt) + 8:
            lab_rows.append({"mid": r_.start + (r_.end - r_.start) / 2, "label": txt, "row": 0.985 if k_ % 2 == 0 else 0.935})
            k_ += 1
    labels = pd.DataFrame(lab_rows, columns=["mid", "label", "row"])
    show_chart(_alt(_nc_price(d, segs, labels, dom), 320))
    p2 = d[["RORO"]].copy()
    p2["risk-on"], p2["risk-off"] = p2["RORO"].clip(lower=0), p2["RORO"].clip(upper=0)
    t2 = p2.reset_index()
    xs = _nc_x(dom)
    yax = alt.Axis(minExtent=NC_YEXT, maxExtent=NC_YEXT, tickCount=4)
    hv2 = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    roro = alt.layer(
        alt.Chart(t2).mark_area(color=NC_TAIL, opacity=0.55).encode(x=xs, y=alt.Y("risk-on:Q", title="RORO", axis=yax)),
        alt.Chart(t2).mark_area(color=NC_HEAD, opacity=0.55).encode(x=xs, y="risk-off:Q"),
        alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color=C_MUTED).encode(y="v:Q"),
        alt.Chart(t2).mark_line(color=C_TEXT, strokeWidth=0.8, opacity=0.6).encode(x=xs, y="RORO:Q"),
        alt.Chart(t2).mark_rule(color=C_MUTED).encode(
            x=xs, opacity=alt.condition(hv2, alt.value(0.7), alt.value(0)),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("RORO:Q", format="+.2f")]).add_params(hv2)
    ).properties(title="Risk appetite, 20 sessions (blue = risk-on, red = risk-off)")
    show_chart(_alt(roro, 170))
    show_chart(_alt(_nc_lines(d, ["stock-bond corr"], [C_ACCENT], "Stock-bond correlation, 63 sessions (above zero = bonds are not "
                                                                  "hedging stocks)", dom=dom, rules=[(0, True), (0.2, False), (-0.2, False)],
                              fmt="+.2f"), 170))

    # ---- 2. weather map
    sec("What drove it, week by week")
    w = W.dropna(subset=["value"]).copy()
    if len(w):
        w["wk"] = w["week"].dt.strftime("%d %b %y")
        order_w = list(dict.fromkeys(w.sort_values("week")["wk"]))
        rows_ = [WX_NET] + [r_[0] for r_ in WX_ROWS]
        heat = alt.Chart(w).mark_rect(stroke=C_BG, strokeWidth=1.2).encode(
            x=alt.X("wk:O", sort=order_w, title=None, axis=alt.Axis(values=order_w[::6], labelAngle=0, ticks=False, domain=False)),
            y=alt.Y("force:N", sort=rows_, title=None, axis=alt.Axis(labelLimit=260, ticks=False, domain=False, labelOverlap=False,
                                                                      labelFontWeight=alt.ExprRef(f"datum.value == '{WX_NET}' ? 'bold' : 'normal'"))),
            color=alt.Color("value:Q", scale=alt.Scale(domain=[-1.5, 0, 1.5], range=[NC_HEAD, NC_MID, NC_TAIL], clamp=True, interpolate="lab"),
                            legend=alt.Legend(orient="top", title="red = headwind for stocks · blue = tailwind", direction="horizontal",
                                              gradientLength=260, titleLimit=700, labelFontSize=10, titleFontSize=11)),
            tooltip=[alt.Tooltip("wk:N", title="week ending"), alt.Tooltip("force:N", title="force"), alt.Tooltip("value:Q", format="+.2f")])
        show_chart(_alt(heat, 30 * len(rows_) + 120))
        with st.expander("Weather map as a table (last 8 weeks)"):
            tb = w.pivot_table(index="force", columns="week", values="value").reindex(rows_)
            tb = tb[tb.columns[-8:]]
            tb.columns = [c_.strftime("%d %b") for c_ in tb.columns]
            show_df(tb.reset_index(), column_config={c_: st.column_config.NumberColumn(format="%+.2f") for c_ in tb.columns})

    # ---- 3. Pring's business cycle
    sec("Business cycle: Pring's six stages")
    if not P:
        note("Needs TLT, SPY and DBC with at least two years of history.")
    else:
        stg = P["stage"]
        hero_p = hero_html(f"Stage {stg}", C_ACCENT, f"{PRING_READ[stg][0]} · {P['age']} months · as of {P['asof'].date()}"
                           + (" · current month still open" if P["provisional"] else ""), PRING_READ[stg][1])
        c1, c2 = st.columns([1, 1])
        with c1:
            show_chart(_alt(_nc_clock(stg), 320))
        with c2:
            show_df(P["legs"], column_config={"close": st.column_config.NumberColumn("month-end close", format="%.2f"),
                                              "ma12": st.column_config.NumberColumn("12-month MA", format="%.2f"),
                                              "vs_ma": st.column_config.NumberColumn("vs MA", format="percent"),
                                              "months": st.column_config.NumberColumn("months", format="%d")})
            md(hero_p)
        m = P["m"].copy()
        m["reading"] = m["stage"].map(lambda s_: PRING_READ[s_][0])
        mh = m.reset_index().rename(columns={m.index.name or "index": "date"})
        mh = mh.rename(columns={mh.columns[0]: "date"})
        mh["month"] = mh["date"].dt.strftime("%b %Y")
        ys = alt.Y("num:Q", title=None, scale=alt.Scale(domain=[0.5, 8.5], nice=False),
                   axis=alt.Axis(values=list(range(1, 9)), labelExpr="['','I','II','III','IV','V','VI','VII','VIII'][datum.value]",
                                 minExtent=NC_YEXT, maxExtent=NC_YEXT, labelOverlap=False))
        hx = alt.X("date:T", title=None, axis=alt.Axis(format="%Y", labelAngle=0, grid=False, tickCount={"interval": "year", "step": 1}))
        step = alt.layer(
            alt.Chart(mh).mark_line(interpolate="step-after", color=C_ACCENT, strokeWidth=2).encode(x=hx, y=ys),
            alt.Chart(mh).mark_circle(size=26, color=C_ACCENT).encode(x=hx, y=ys, tooltip=["month", "stage", "reading"]),
            alt.Chart(pd.DataFrame({"num": [6.5]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y=ys),
            alt.Chart(pd.DataFrame({"num": [6.62], "t": ["off-cycle (VII, VIII) above"], "date": [mh["date"].iloc[-1]]})).mark_text(
                color=C_MUTED, fontSize=9, align="right", baseline="bottom", dx=-2, font="Fira Code, monospace").encode(
                x=hx, y=ys, text="t:N")
        ).properties(title="Stage history, month-end readings (I to VI is one full cycle)")
        show_chart(_alt(step, 280))
        md(_nc_legend([("month-end close", C_TEXT, "line"), ("12-month moving average", NC_MA50, "line")]))
        cols3 = st.columns(3)
        for (nm, t_), col in zip(PRING_LEGS, cols3):
            lg = P["legs"].set_index("etf").loc[t_]
            dd = P["m"][[t_, f"{t_}_ma"]].rename(columns={t_: "close", f"{t_}_ma": "12-month MA"})
            with col:
                show_chart(_alt(_nc_lines(dd, ["close", "12-month MA"], [C_TEXT, NC_MA50],
                                          f"{nm} ({t_}): {lg['reading'].lower()}, {lg['vs_ma']:+.1%} vs MA", log=True), 180))
        md(_nc_legend([("KST", C_TEXT, "line"), ("signal (9-session)", NC_MA50, "dash")]))
        kst_panels = []
        for a, b, nm, why in PRING_RATIOS:
            if a in closes and b in closes:
                K = kst((closes[a] / closes[b]).dropna())
                sd_, when = last_cross(K["kst"], K["signal"])
                ttl = f"{nm} ({a}/{b}) KST: {sd_} signal" + (f" since {when.date()}" if when is not None else "")
                kst_panels.append((K.iloc[-504:].rename(columns={"kst": "KST"}), ttl, f"<div class='note'>{_esc(why)}</div>"))
        cols2 = st.columns(2)
        for (K, ttl, why_html), col in zip(kst_panels, cols2):
            with col:
                show_chart(_alt(_nc_lines(K, ["KST", "signal"], [C_TEXT, NC_MA50], ttl, rules=[(0, True)],
                                          dash={"signal": [4, 3]}, fmt="+.1f"), 170))
                col.markdown(why_html, unsafe_allow_html=True)

    # ---- 4. compasses
    sec("Compasses (dot = today, tail = last 60 sessions in 5-session steps)")
    c1, c2 = st.columns(2)
    cc = _nc_compass(f, "lvl_20", "slope_20", CURVE_QUADS, "yield level, 20-session change (z)", "curve slope, 20-session change (z)",
                     f"Yield curve: {str(row.get('curve_regime') or 'n/a').lower()}")
    gc = _nc_compass(f, "growth_axis", "infl_axis", GI_QUADS, "market-implied growth (z)", "market-implied inflation (z)",
                     f"Growth and inflation: {str(row.get('nar_quad') or 'n/a').lower()}")
    with c1:
        if cc is not None:
            show_chart(_alt(cc, 340))
    with c2:
        if gc is not None:
            show_chart(_alt(gc, 340))

    # ---- 5. ratio charts
    sec("Intermarket ratio charts (2 years, log scale)")
    if ratios:
        md(_nc_legend([("ratio", C_TEXT, "line"), ("50-day", NC_MA50, "line"), ("200-day", NC_MA200, "line")]))
        for i0 in range(0, len(ratios), 4):
            cols4 = st.columns(4)
            for (nm, a, b, x, tr, kind), col in zip(ratios[i0:i0 + 4], cols4):
                dd = pd.DataFrame({"ratio": x, "50-day": tr["s50"], "200-day": tr["s200"]}).iloc[-504:]
                with col:
                    show_chart(_alt(_nc_lines(dd, ["ratio", "50-day", "200-day"], [C_TEXT, NC_MA50, NC_MA200],
                                              f"{a}/{b}: {tr['state'].lower()}" + (" (up = inflation)" if kind == "inflation" else ""),
                                              log=True, fmt=".4f",
                                              widths={"ratio": 1.6, "50-day": 1.2, "200-day": 1.2}), 170))
        with st.expander("Ratio readings as a table"):
            show_df(pd.DataFrame([{"ratio": nm, "legs": f"{a}/{b}", "reading": tr["state"], "vs 50-day": tr["vs50"],
                                   "up means": "inflation pressure" if kind == "inflation" else "risk-on",
                                   "20 sessions": float(x.iloc[-1] / x.iloc[-21] - 1)} for nm, a, b, x, tr, kind in ratios]),
                    column_config={"vs 50-day": st.column_config.NumberColumn(format="percent"),
                                   "20 sessions": st.column_config.NumberColumn(format="percent")})
        note("Rising: ratio above a 50-day that is above the 200-day. Turning: the ratio has crossed its 50-day but the averages "
             "haven't crossed yet. Up means risk-on for every ratio except commodities / bonds, where up means inflation "
             "pressure (Pring's late-cycle stages).")

    # ---- 6. Murphy
    sec("Murphy's intermarket relationships (63-session correlation, month-end)")
    if len(mcells):
        mc = mcells.copy()
        mc["lab"] = mc["month"].dt.strftime("%b %y")
        order_m = list(dict.fromkeys(mc.sort_values("month")["lab"]))
        sign_of = {r_["relationship"]: r_["classic"] for _, r_ in mtab.iterrows()}
        mc["classic"] = mc["relationship"].map(sign_of)
        mc["row"] = mc["relationship"] + " (normally " + mc["classic"].map({"+": "+", "-": "−"}) + ")"
        rows_m = list(dict.fromkeys(mc["row"]))
        heat = alt.Chart(mc).mark_rect(stroke=C_BG, strokeWidth=1.2).encode(
            x=alt.X("lab:O", sort=order_m, title=None, axis=alt.Axis(values=order_m[::3], labelAngle=0, ticks=False, domain=False)),
            y=alt.Y("row:N", sort=rows_m, title=None, axis=alt.Axis(labelLimit=300, ticks=False, domain=False, labelOverlap=False)),
            color=alt.Color("agree:Q", scale=alt.Scale(domain=[-0.8, 0, 0.8], range=[NC_HEAD, NC_MID, NC_TAIL], clamp=True, interpolate="lab"),
                            legend=alt.Legend(orient="top", title="red = classic sign broken · blue = holding", direction="horizontal",
                                              gradientLength=260, titleLimit=700, labelFontSize=10, titleFontSize=11)),
            tooltip=[alt.Tooltip("lab:N", title="month"), alt.Tooltip("relationship:N"), alt.Tooltip("corr:Q", format="+.2f", title="correlation"),
                     alt.Tooltip("classic:N", title="classic sign")])
        show_chart(_alt(heat, 32 * len(rows_m) + 120))
        show_df(mtab, column_config={"corr now": st.column_config.NumberColumn(format="%+.2f"),
                                     "1y median": st.column_config.NumberColumn(format="%+.2f")})

    # ---- 7. Dow Theory
    sec("Dow Theory: do the transports confirm the industrials?")
    if not D:
        note("Needs DIA and IYT with more than a year of history.")
    else:
        c = D["c"].iloc[-504:]
        reb = c / c.iloc[0] * 100
        dd = reb.rename(columns={"DIA": "industrials (DIA)", "IYT": "transports (IYT)"})
        base_ch = _nc_lines(dd, list(dd.columns), [NC_A, NC_B], f"Rebased to 100, 2 years · primary trend {D['now'].lower()}",
                            fmt=".1f", legend=True)
        mk = []
        for t_, nm in (("DIA", "industrials (DIA)"), ("IYT", "transports (IYT)")):
            for kind, flag, shape in (("52-week high", D["hi"], "triangle-up"), ("52-week low", D["lo"], "triangle-down")):
                fl = flag[t_].reindex(reb.index).fillna(False).astype(bool)
                fl = fl & (fl.astype(int).rolling(10, min_periods=1).sum().shift(1, fill_value=0) == 0)   # first of a cluster
                if fl.any():
                    mk.append(pd.DataFrame({"date": reb.index[fl.to_numpy()], "value": reb[t_][fl].to_numpy(), "series": nm,
                                            "event": kind, "shape": shape}))
        layers = [base_ch]
        if mk:
            mk_ = pd.concat(mk, ignore_index=True)
            xs = _nc_x((reb.index[0], reb.index[-1]))
            for shape in ("triangle-up", "triangle-down"):
                sub = mk_[mk_["shape"] == shape]
                if len(sub):
                    layers.append(alt.Chart(sub).mark_point(shape=shape, filled=True, size=110, opacity=1, stroke=C_BG, strokeWidth=1.5).encode(
                        x=xs, y="value:Q", color=alt.Color("series:N", scale=alt.Scale(domain=list(dd.columns), range=[NC_A, NC_B]), legend=None),
                        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "series", "event", alt.Tooltip("value:Q", format=".1f")]))
        show_chart(_alt(alt.layer(*layers), 240))
        note("Triangles mark the first 52-week closing high (up) or low (down) of each cluster. "
             + (f"Warning: {D['flag']}." if D["flag"] else "No open non-confirmation in the last 20 sessions."))
    with st.expander("How to read these charts, and the sources"):
        st.markdown(NARC_GUIDE)
