"""Market > Narratives tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED, C_TEXT, LEAD_PAIRS, NAR_SHOCKS, _alt, _n, hero_html,
    kpi_html, kpi_row, line_chart, md, note, show_chart, show_df, warnbox,
)


NAR_COLOR = {"GROWTH NEWS": C_GREEN, "GROWTH SCARE": C_ACCENT2, "HAWKISH": C_ACCENT, "DOVISH": C_BLUE,
             "RISK PREMIUM UP": C_RED, "PREMIUM COMPRESSION": "#2dd4bf", "FLIGHT TO SAFETY": "#b91c1c",
             "SAFETY UNWIND": "#a3e635", "MIXED": C_MUTED, "GOLDILOCKS": C_GREEN, "REFLATION": "#a3e635",
             "STAGFLATION SCARE": C_RED, "DEFLATION SCARE": C_BLUE, "BULL STEEPENER": C_BLUE, "BULL FLATTENER": "#2dd4bf",
             "BEAR STEEPENER": C_RED, "BEAR FLATTENER": C_ACCENT, "QUIET": C_MUTED,
             "Risk-on, yields up": "#a3e635", "Risk-on, yields down": C_GREEN, "Risk-off, yields up": C_RED,
             "Risk-off, yields down": C_BLUE, "n/a": "#262630"}


NAR_GUIDE = """
#### What this tab reads
**The shock mix** sorts every session by how stocks and the yield curve moved together, using the sign restrictions
of Cieslak & Pang (2021): *growth news* (stocks and yields up, short end leading), *monetary news* (stocks down, short
yields up, curve flattening), a *common risk premium* (stocks down while long yields rise: the bear steepener) and a
*hedging premium* (stocks down while long yields fall: flight to safety). The four bars are the size-weighted net
share of the last 20 sessions that looked like each shock, from -1 to +1. Yields are read from SHY and IEF prices
divided by their duration, so they're approximate. In the paper, risk-premium shocks drive about 60% of daily stock
variance and most of the 10-year yield; growth and policy news drive the 2-year.

**Stock-bond correlation** turned positive in 2022 for the first time since the late 1990s. When inflation and rates
drive both markets, bonds stop hedging stocks (Campbell, Pflueger & Viceira 2020).

**Risk appetite (RORO)** follows the Kansas City Fed's risk-on/risk-off index: one common factor in credit, equity
volatility and safe-haven currencies and gold. This version averages signed daily z-scores of SPY, IWM, EEM, high
yield vs Treasuries, copper vs gold, VIXY (inverted) and the yen (inverted). *Acceleration* is the 10-day minus the
20-day pace, the War Room's narrative acceleration.

**Dollar, carry, credit.** A strong dollar tightens global conditions (Avdjiev, Du, Koch & Shin 2019). Yen carry
trades unwind when risk appetite breaks (Brunnermeier, Nagel & Pedersen 2008): the War Room cuts size 30-50% when
USDJPY drops 1.5%, here FXY up 1.5% in five sessions. Credit leads equities (Gilchrist & Zakrajsek 2012), so SPY near
its high on weak high yield is flagged.

**Quadrant.** Market-implied growth (risk appetite, copper/gold, credit) against inflation (breakevens from TIP vs IEF,
and the yield level): Goldilocks, Reflation, Stagflation scare, Deflation scare (after Ilmanen, Maloney & Ross 2014).

**Jump-model regime.** A statistical jump model on eight narrative features: clusters that pay a penalty for every
switch, so regimes persist (Shu & Mulvey 2024 report fewer false switches than an HMM). It is refit each quarter on
past data only, and each day's state comes from a forward pass that never sees later data.

#### How to use it
These are weather, not signals: they set *sit, reroute or size*, never which name to buy. The Setup ledger records all
of them for every trade, so split the ledger by narrative to see which of your setups work in which tape, and the Trade
ranker uses them as inputs (its "market context" test says whether they add anything out of sample).

#### Sources
[Cieslak & Pang (2021), Common Shocks in Stocks and Bonds](https://www.nber.org/papers/w28184) ·
[Campbell, Pflueger & Viceira (2020), Macroeconomic Drivers of Bond and Equity Risks](https://nber.org/system/files/working_papers/w20070/w20070.pdf) ·
[Baele, Bekaert & Inghelbrecht (2010), The Determinants of Stock and Bond Return Comovements](https://nber.org/papers/w15260) ·
[Chari, Dilts Stedman & Lundblad (2024), Risk-On Risk-Off](https://www.nber.org/papers/w31907) ·
[Kansas City Fed RORO index](https://www.kansascityfed.org/data-and-trends/risk-on-risk-off-index/) ·
[Brunnermeier, Nagel & Pedersen (2008), Carry Trades and Currency Crashes](https://www.nber.org/papers/w14473) ·
[Avdjiev, Du, Koch & Shin (2019), The Dollar, Bank Leverage and Deviations from CIP](https://www.aeaweb.org/doi/10.1257/aeri.20180322) ·
[Ilmanen, Maloney & Ross (2014), Exploring Macroeconomic Sensitivities](https://www.aqr.com/Insights/Research/Journal-Article/Exploring-Macroeconomic-Sensitivities) ·
[Shu, Yu & Mulvey (2024), Downside Risk Reduction Using Regime-Switching Signals: A Statistical Jump Model Approach](https://arxiv.org/abs/2402.05272) ·
[Aydinhan, Kolm, Mulvey & Shu (2024), Extending the Statistical Jump Model](https://papers.ssrn.com/abstract=4556048) ·
Gilchrist & Zakrajsek (2012), Credit Spreads and Business Cycle Fluctuations, AER · Hong, Torous & Valkanov (2007),
Do Industries Lead Stock Markets?, JFE
"""


def _nar_rail(f: pd.DataFrame, col: str, title: str, n: int = 252, height: int = 96) -> None:
    t = f.iloc[-n:]
    d = pd.DataFrame({"date": t.index.strftime("%Y-%m-%d"), "state": t[col].replace("", "n/a").fillna("n/a").astype(str).to_numpy()})
    d["i"] = np.arange(len(d))
    spare = iter(["#c084fc", "#f0abfc", "#7aa2f7", "#fb923c", "#facc15", "#38bdf8"])
    doms = list(dict.fromkeys(d["state"]))
    rng_ = [NAR_COLOR.get(s_.split(" (")[0]) or next(spare, C_MUTED) for s_ in doms]
    ticks = d["i"][:: max(1, len(d) // 6)].tolist()
    ch = alt.Chart(d, title=title).mark_rect().encode(
        x=alt.X("i:O", title=None, axis=alt.Axis(values=ticks, labelExpr=f"{json.dumps(dict(zip(d['i'].astype(str), d['date'])))}[datum.value]",
                                                  labelAngle=0, ticks=False)),
        color=alt.Color("state:N", scale=alt.Scale(domain=doms, range=rng_), legend=alt.Legend(orient="right", title=None, labelLimit=240)),
        tooltip=["date", "state"])
    show_chart(_alt(ch, max(height, 20 * len(doms) + 10)))


def render_narratives(nar, err, closes: pd.DataFrame) -> None:
    if nar is None:
        warnbox(f"Cross-asset narratives unavailable: {err}")
        return
    f, row = nar["f"], nar["row"]
    tag = str(row.get("nar_tag") or "MIXED")
    md(hero_html(tag, NAR_COLOR.get(tag, C_MUTED), f"Cross-asset narrative · {int(_n(row.get('nar_age'), 0))} sessions in "
                 f"this reading · as of {f.index[-1].date()}", nar["sentence"]))
    lab_ = {"growth": ("Growth news", "+ good news / - growth scare"), "monetary": ("Policy news", "+ hawkish / - dovish"),
            "premium": ("Common risk premium", "+ bear steepener with stocks down / - compression"),
            "hedging": ("Hedging premium", "+ flight to safety / - safety unwind")}
    kpi_row([kpi_html(lab_[k][0], f"{_n(row.get(f'nar_{k}'), np.nan):+.2f}", lab_[k][1],
                      ("bad" if (_n(row.get(f"nar_{k}")) > 0.15 and k != "growth") or (k == "growth" and _n(row.get(f"nar_{k}")) < -0.15)
                       else "good" if abs(_n(row.get(f"nar_{k}"))) > 0.15 else ""))
             for k in NAR_SHOCKS])
    sb, rr, ra = _n(row.get("sb_corr"), np.nan), _n(row.get("roro_20"), np.nan), _n(row.get("roro_acc"), np.nan)
    cr = str(row.get("curve_regime") or "n/a")
    kpi_row([kpi_html("Curve (20 sessions)", cr, f"level {_n(row.get('lvl_20')):+.1f} z, slope {_n(row.get('slope_20')):+.1f} z",
                      "bad" if cr == "BEAR STEEPENER" else ""),
             kpi_html("Stock-bond correlation", f"{sb:+.2f}", "63 sessions; above 0 = bonds aren't hedging",
                      "warn" if sb > 0.2 else "good" if sb < -0.2 else ""),
             kpi_html("Risk appetite (RORO)", f"{rr:+.1f}", f"acceleration {ra:+.1f} (10 vs 20-day)", "good" if rr > 0.5 else "bad" if rr < -0.5 else ""),
             kpi_html("Dollar", f"{_n(row.get('usd_20'), np.nan):+.1f} z", "wrecking ball: strong USD, EM lagging" if _n(row.get("usd_wreck")) == 1
                      else f"acceleration {_n(row.get('usd_acc'), np.nan):+.0f} bp/day", "bad" if _n(row.get("usd_wreck")) == 1 else ""),
             kpi_html("Yen carry (FXY, 5 sessions)", f"{_n(row.get('carry_5'), np.nan):+.1f}%",
                      "UNWIND: cut size 30-50%" if _n(row.get("carry_unwind")) == 1 else "unwind at +1.5%",
                      "bad" if _n(row.get("carry_unwind")) == 1 else ""),
             kpi_html("Credit vs equity", f"{_n(row.get('credit_div'), np.nan):+.1f}",
                      "DIVERGENCE: SPY near high, credit lagging" if _n(row.get("credit_div_flag")) == 1 else "equity z minus credit z",
                      "bad" if _n(row.get("credit_div_flag")) == 1 else "")])
    q = str(row.get("nar_quad") or "n/a")
    jmn = str(row.get("nar_jump") or "n/a")
    lead_txt = ", ".join(f"{LEAD_PAIRS[k][0].split()[0].lower()} {_n(row.get(k), np.nan):.0%}" for k in LEAD_PAIRS)
    kpi_row([kpi_html("Growth / inflation quadrant", q, f"growth {_n(row.get('growth_axis')):+.1f}, inflation {_n(row.get('infl_axis')):+.1f}",
                      "good" if q == "GOLDILOCKS" else "bad" if q == "STAGFLATION SCARE" else ""),
             kpi_html("Jump-model regime", jmn, f"about {nar.get('jump_switches_per_year', np.nan):.1f} switches a year", "info"),
             kpi_html("Copper / gold", f"{_n(row.get('cg_20'), np.nan):+.1f} z", "growth vs fear"),
             kpi_html("Breakevens / real rates", f"{_n(row.get('be_20'), np.nan):+.1f} / {_n(row.get('rr_20'), np.nan):+.1f} z",
                      "TIP vs IEF; TIP falling = real yields up"),
             kpi_html("Leadership pairs leading", f"{_n(row.get('lead_all'), np.nan):.0%}", lead_txt,
                      "good" if _n(row.get("lead_all")) >= 0.6 else "bad" if _n(row.get("lead_all")) <= 0.4 else "")])
    _nar_rail(f, "nar_tag", "Narrative (20-session shock mix, 3-session hysteresis), last year")
    _nar_rail(f, "nar_quad", "Growth / inflation quadrant")
    _nar_rail(f, "curve_regime", "Curve regime")
    _nar_rail(f, "nar_jump", "Jump-model regime (refit quarterly, read forward only)")
    c1, c2 = st.columns(2)
    with c1:
        t = f.iloc[-252:].reset_index().rename(columns={"index": "date"})
        t = t.rename(columns={t.columns[0]: "date", "nar_growth": "growth", "nar_monetary": "policy", "nar_premium": "risk premium",
                              "nar_hedging": "hedging"})
        line_chart(t, "date", ["growth", "policy", "risk premium", "hedging"], 240, "Shock mix, 20-session net share",
                   colors=[C_GREEN, C_ACCENT, C_RED, C_BLUE])
    with c2:
        t = f.iloc[-252:][["roro"]].copy()
        t["roro"] = t["roro"] - t["roro"].iloc[0]
        spy = closes["SPY"].reindex(t.index)
        t["SPY (rebased, %)"] = (spy / spy.iloc[0] - 1) * 100
        t["RORO (cumulative z)"] = t["roro"]
        t = t.reset_index().rename(columns={"index": "date"})
        t = t.rename(columns={t.columns[0]: "date"})
        line_chart(t, "date", ["RORO (cumulative z)", "SPY (rebased, %)"], 240, "Risk appetite vs SPY, last year",
                   colors=[C_ACCENT, C_TEXT])
    c3, c4 = st.columns([3, 2])
    with c3:
        rows = []
        for key, (bucket, pairs) in LEAD_PAIRS.items():
            for a, b in pairs:
                if a in closes and b in closes:
                    x = (closes[a] / closes[b]).dropna()
                    if len(x) > 60:
                        sma = x.rolling(50).mean()
                        rows.append({"bucket": bucket, "pair": f"{a}/{b}", "vs 50-day": (x.iloc[-1] / sma.iloc[-1] - 1) * 100,
                                     "20-day": (x.iloc[-1] / x.iloc[-21] - 1) * 100, "leading": bool(x.iloc[-1] > sma.iloc[-1])})
        if rows:
            show_df(pd.DataFrame(rows), height=min(470, 40 + 35 * len(rows)),
                    column_config={"vs 50-day": st.column_config.NumberColumn(format="%+.1f%%"),
                                   "20-day": st.column_config.NumberColumn(format="%+.1f%%")})
    with c4:
        h = nar.get("hist")
        if h is not None and len(h):
            show_df(h.sort_values("mean", ascending=False), height=min(380, 40 + 35 * len(h)),
                    column_config={"tag": "narrative", "days": st.column_config.NumberColumn("sessions", format="%d"),
                                   "mean": st.column_config.NumberColumn("SPY next 20d", format="percent"),
                                   "hit": st.column_config.NumberColumn("up share", format="percent")})
            note("What SPY did over the next 20 sessions after each reading, on the loaded history. Descriptive only: the "
                 "windows overlap and the sample is short. The Setup ledger's narrative split is the real test.")
    with st.expander("What the narratives measure, how to use them, and the papers behind them"):
        st.markdown(NAR_GUIDE)
