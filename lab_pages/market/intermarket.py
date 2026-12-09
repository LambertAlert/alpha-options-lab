"""Market > Intermarket tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Any, Dict, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BLUE, C_GREEN, C_MUTED, C_RED, IMK_QUAD_PLAY, _alt, _n, imk_setups, kpi_html, kpi_row, lab_cloud,
    note, sec, show_chart, show_df, warnbox,
)


IMK_CONFIRM_ORDER = ["CONFIRMED", "MIXED", "NARROW", "BROAD WEAKNESS"]


IMK_GUIDE = """
**Where it comes from.** John Murphy's *Trading with Intermarket Analysis* (2013): bonds, the dollar, commodities and
stocks move together in recognisable ways, so look past the one chart and ask what confirms the move, where capital
is rotating and where risk is building. AQR's trend research, Hedgeye's quads and the work on systematic flows give
those questions numbers.

**1 · Confirmation.**
- *Index confirmation.* CONFIRMED: SPY or QQQ within 3% of its 52-week high, and at least two of IWM, IYT (transports)
  and RSP (equal weight) within 8% of theirs and over their 200-day. NARROW: a leader at its high with one or none of
  them healthy, the pattern Murphy and others warn about. BROAD WEAKNESS: SPY 10%+ off its high or under its 200-day,
  with two of them under their 200-day.
- *Dow Theory* is the lab's own (Market > Narrative charts): the primary trend is the last 52-week high or low that
  Industrials and Transports confirmed together. Here it becomes a daily state the ledger can split on. Beside it,
  SentimenTrader's test: Industrials at a 52-week high with Transports 8%+ under theirs. Their decades of data found
  that divergence was *not* reliably bearish; the table shows what it did on the loaded history.
- *Murphy's relationships* (dollar vs commodities, bonds vs stocks...) are mapped month by month on Narrative charts.

**2 · Rotation.** A trend score from -1 to +1 per market, the way a trend follower would hold it: the return over
16, 32 and 52 weeks, each in units of its own volatility, capped, then averaged (after Macrosynergy's CTA
replication; AQR's time-series momentum underneath). The change over 20 sessions is the rotation. 12-1 month momentum
(AQR's cross-sectional measure) ranks them. *Tape vs the quad*: the lab's market-implied quad (Market > Narratives)
names what should lead (e.g. bonds, the dollar, gold and defensives in a deflation scare); CONFIRMS when those trend
0.3 or more above what should lag.

**3 · Risk building.** Two kinds of investor sell because of price and volatility, not news.
- *Trend followers (CTA proxy).* The same trend score on SPY: +1 is fully long. The table shows the position after a
  2%, 3% and 5% down day, which is how much a trend book would sell.
- *Vol-control funds.* Equity weight = 10% target / the higher of 20- and 60-day realized vol (Acadian's example),
  capped at 1.5. One violent day lifts realized vol and cuts the weight: the table shows by how much.
- STACKED = trend followers near fully long and vol-control weight in its top fifth (quiet markets). Little room to
  buy more and a lot to sell on a shock. UNWINDING = either has dropped sharply in 10 sessions. LIGHT = little left to
  sell. These are proxies from prices, not anyone's actual book.

**4 · Your setups.** Every read is a Setup ledger split (Market > Intermarket in the split list), and the table at
the end reads the ledger's breakout-type trades (breakouts, tight bases, gaps and episodic pivots) by each state.
That is the test: if the breakouts' E[R] doesn't change with a read, the read is commentary, not a filter.
"""


def _imk_board_chart(B: pd.DataFrame, title: str):
    d = B.copy()
    order = list(d["market"])
    y = alt.Y("market:N", sort=order, title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False))
    xs = alt.Scale(domain=[-1, 1])
    rule = alt.Chart(d).mark_rule(color=C_MUTED, strokeWidth=1.5).encode(x=alt.X("trend_before:Q", scale=xs, title="trend score (-1 to +1)"), x2="trend:Q", y=y)
    before = alt.Chart(d).mark_circle(size=55, color=C_MUTED, opacity=0.8).encode(x=alt.X("trend_before:Q", scale=xs), y=y)
    now = alt.Chart(d).mark_circle(size=150, opacity=1).encode(
        x=alt.X("trend:Q", scale=xs), y=y,
        color=alt.Color("trend:Q", scale=alt.Scale(domain=[-1, 0, 1], range=[C_RED, "#5b5a55", C_GREEN]), legend=None),
        tooltip=["market", "etf", alt.Tooltip("trend:Q", format="+.2f"), alt.Tooltip("trend_before:Q", title="20 sessions ago", format="+.2f"),
                 alt.Tooltip("mom_12_1:Q", title="12-1 month", format="+.1%"), alt.Tooltip("r_1m:Q", title="last month", format="+.1%")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="x:Q")
    return alt.layer(zero, rule, before, now).properties(title=title)


def render_imk(cfg, imk: Optional[Dict[str, Any]], err: Optional[str]) -> None:
    ss = st.session_state
    P_ = st.column_config.NumberColumn
    sec("Intermarket: what confirms the move, where capital is rotating, where risk is building (Murphy)")
    if imk is None:
        warnbox(f"Intermarket: {err or 'no benchmark history loaded'}")
        return
    r, f = imk["row"], imk["f"]
    tone = {"CONFIRMED": "good", "NARROW": "bad", "BROAD WEAKNESS": "bad", "STACKED": "bad", "UNWINDING": "bad", "CONFIRMS": "good",
            "CONTRADICTS": "bad", "LIGHT": "good"}
    conf, flow, qt = str(r.get("imk_confirm") or "n/a"), str(r.get("imk_flow") or "n/a"), str(r.get("imk_quad_tape") or "n/a")
    kpi_row([kpi_html("Is the move confirmed?", conf, f"{int(_n(r.get('imk_legs_ok'), 0))} of 3 breadth legs healthy (IWM, IYT, RSP)", tone.get(conf, "")),
             kpi_html("Dow Theory", str(r.get("imk_dow") or "n/a"), ((imk.get("dow_now") or {}).get("flag") or "Industrials and Transports confirm each other")[:90]),
             kpi_html("Rotation", str(r.get("imk_def") or "n/a"), f"defensives minus cyclicals {_n(r.get('imk_def_gap'), np.nan):+.2f}"),
             kpi_html("Tape vs the quad", qt, f"{imk['quad'].lower() or 'no quad'}; gap {_n(r.get('imk_quad_gap'), np.nan):+.2f}", tone.get(qt, "")),
             kpi_html("Mechanical positioning", flow, f"trend followers {_n(r.get('imk_cta'), np.nan):+.2f}; vol-control weight "
                      f"{_n(r.get('imk_vc'), np.nan):.2f} ({_n(r.get('imk_vc_pct'), np.nan):.0%} pct)", tone.get(flow, ""))])
    sec("1 · What is confirming the move?")
    c = st.columns([1.2, 1.0])
    with c[0]:
        Lg = imk["legs"]
        if len(Lg):
            show_df(Lg.assign(off_high=Lg["off_high"] * 100, r_1m=Lg["r_1m"] * 100),
                    column_config={"off_high": P_("from 52-week high", format="%+.1f%%"), "over_200d": st.column_config.CheckboxColumn("over its 200-day"),
                                   "r_1m": P_("last month", format="%+.1f%%")})
        cf = f[["imk_confirm"]].iloc[-504:].reset_index() if "imk_confirm" in f else pd.DataFrame()
        if len(cf):
            cf = cf.rename(columns={cf.columns[0]: "date"})
            cf = cf[cf["imk_confirm"] != ""]
            show_chart(_alt(alt.Chart(cf).mark_tick(thickness=3, size=34, opacity=0.9).encode(
                x=alt.X("date:T", title=None),
                color=alt.Color("imk_confirm:N", scale=alt.Scale(domain=IMK_CONFIRM_ORDER, range=[C_GREEN, C_MUTED, C_ACCENT, C_RED]),
                                legend=alt.Legend(orient="bottom", title=None)),
                tooltip=[alt.Tooltip("date:T"), "imk_confirm"]).properties(title="Index confirmation, last two years"), 90))
    with c[1]:
        dw = imk.get("dow_now")
        if dw is not None:
            note(f"Dow Theory primary trend: {dw['now']}" + (f", confirmed {dw['since'].date()}" if dw.get("since") is not None else "")
                 + (f". {dw['flag']}." if dw.get("flag") else ". No unconfirmed high or low in the last 20 sessions.")
                 + " The full read and chart are on Market > Narrative charts.")
        D = imk["dow"]
        if len(D):
            show_df(D.assign(spy_fwd=D["spy_fwd"] * 100, up_share=D["up_share"] * 100),
                    column_config={"when": st.column_config.TextColumn("SPY over the next 63 sessions", width="medium"),
                                   "cases": P_("cases", format="%d"), "spy_fwd": P_("average", format="%+.1f%%"), "up_share": P_("up", format="%.0f%%")})
            note("SentimenTrader's test (Industrials at a 52-week high, Transports 8%+ under theirs). Over decades it was not "
                 "reliably bearish; this is the loaded history only, so few cases.")
        note("Murphy's relationships (dollar vs commodities, bonds vs stocks and the rest) are mapped month by month on "
             "Market > Narrative charts.")
    sec("2 · Where is capital rotating?")
    c = st.columns(2)
    A, Sx = imk["assets"], imk["sectors"]
    with c[0]:
        if len(A):
            show_chart(_alt(_imk_board_chart(A, "Asset classes: grey = 20 sessions ago, colour = now"), 34 * len(A) + 40))
    with c[1]:
        if len(Sx):
            show_chart(_alt(_imk_board_chart(Sx, "Sectors: grey = 20 sessions ago, colour = now"), 34 * len(Sx) + 40))
    if imk["quad"] and imk["quad"] in IMK_QUAD_PLAY and len(A):
        lead, lag = IMK_QUAD_PLAY[imk["quad"]]
        tr = pd.concat([A.set_index("etf")["trend"], Sx.set_index("etf")["trend"]]) if len(Sx) else A.set_index("etf")["trend"]
        fmt = lambda ts: ", ".join(f"{t} {tr[t]:+.2f}" for t in ts if t in tr)
        note(f"The market-implied quad is {imk['quad'].lower()}. Should lead: {fmt(lead)}. Should lag: {fmt(lag)}. "
             f"The tape {qt.lower()} it.")
    with st.expander("The trend board as a table"):
        if len(A):
            show_df(pd.concat([A, Sx], ignore_index=True)[["market", "etf", "group", "trend", "trend_before", "change", "mom_12_1", "r_1m", "rank"]],
                    column_config={"trend": P_("trend", format="%+.2f"), "trend_before": P_("20 sessions ago", format="%+.2f"),
                                   "change": P_("change", format="%+.2f"), "mom_12_1": P_("12-1 month", format="%+.1%"),
                                   "r_1m": P_("last month", format="%+.1%"), "rank": P_("12-1 rank", format="%d")})
    sec("3 · Where is risk building?")
    c = st.columns([1.0, 1.2])
    with c[0]:
        Sh = imk["shocks"]
        if len(Sh):
            Sh = Sh.assign(shock=Sh["shock"] * 100, vc_change=Sh["vc_change"] * 100)
            show_df(Sh, column_config={"shock": P_("SPY down day", format="%.0f%%"), "cta_after": P_("trend followers after", format="%+.2f"),
                                       "cta_change": P_("their change", format="%+.2f"), "vc_after": P_("vol-control weight after", format="%.2f"),
                                       "vc_change": P_("their change", format="%+.0f%%")})
            note("What the price-driven books would hold after one more down day of that size, from today's close. A large "
                 "change means mechanical selling is waiting below; a small one means it's mostly done. When realized vol is "
                 "already high, a small down day can lower it, so the vol-control weight can rise.")
    with c[1]:
        g = f[["imk_cta", "imk_vc"]].iloc[-504:].dropna().reset_index()
        if len(g):
            g = g.rename(columns={g.columns[0]: "date"}).melt("date", var_name="book", value_name="v")
            g["book"] = g["book"].map({"imk_cta": "Trend followers (-1 to +1)", "imk_vc": "Vol-control weight (0 to 1.5)"})
            show_chart(_alt(alt.Chart(g).mark_line(strokeWidth=1.6).encode(
                x=alt.X("date:T", title=None), y=alt.Y("v:Q", title=None),
                color=alt.Color("book:N", scale=alt.Scale(range=[C_ACCENT, C_BLUE]), legend=alt.Legend(orient="bottom", title=None)),
                tooltip=[alt.Tooltip("date:T"), "book", alt.Tooltip("v:Q", format=".2f")]).properties(title="Mechanical equity positioning, last two years"), 230))
    note("Credit (Market > Climate, credit canary), the correlation regime (Market > CMT) and carry (Market > Narratives) "
         "are the other places risk shows up first; they aren't repeated here.")
    if lab_cloud():
        with st.expander("How the intermarket tab works"):
            st.markdown(IMK_GUIDE)
        return
    sec("4 · Does it matter for your setups?")
    res = ss.get("lg_res")
    run = (res or {}).get("runs", {}).get("list") if res else None
    if run is None or run.get("ev") is None or not len(run["ev"]):
        note("Build the Setup ledger (Stocks > Setup ledger) and this reads its breakout-type trades by each state here. "
             "The ledger's split list also has every read under 'Intermarket'.")
    else:
        T = imk_setups(run["ev"], f, int(run.get("prm", {}).get("horizon", 10)))
        if len(T):
            show_df(T, height=min(520, 40 + 35 * len(T)),
                    column_config={"read": st.column_config.TextColumn("read", width="medium"), "state": st.column_config.TextColumn("state on the signal day"),
                                   "trades": P_("trades", format="%d"), "dates": P_("dates", format="%d"), "er": P_("E[R]", format="%+.2f"),
                                   "t": P_("t", format="%+.1f"), "win": P_("win rate", format="percent")})
            note("Breakouts, tight bases, gaps and episodic pivots from the ledger, E[R] averaged by date with a Newey-West t. "
                 "A read earns a place as a filter only if its states differ by more than noise; for a proper test with "
                 "the multiple-testing bar, split the ledger by it.")
        else:
            note("The ledger has no breakout-type trades yet: add the Trend, TraderLion, Zanger, Gap or EP families.")
    with st.expander("How the intermarket tab works"):
        st.markdown(IMK_GUIDE)
