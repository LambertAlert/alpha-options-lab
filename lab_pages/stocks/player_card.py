"""Stocks > Player card tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from datetime import date
from typing import Any, Dict, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    AM_CAT_SIDES, C_ACCENT, C_BLUE, C_GREEN, C_MUTED, C_RED, LG_SETUPS, PC_LOOK, PC_STATS, PC_STYLE_PHI, PC_STYLE_VR,
    PC_Z_THR, UNIVERSE_DAYS, _alt, _esc, _n, _su_when, aw_block, get_bars, kpi_html, kpi_row, lab_cloud, md, memo,
    note, pc_card, pc_percentiles, pc_universe, sec, show_chart, show_df, warnbox,
)


def savant_bars(d: pd.DataFrame, title: str):
    """Savant's percentile bars for any table with skill, score (0-100) and detail."""
    d = d.dropna(subset=["score"]).copy()
    if not len(d):
        return None
    d["lbl"] = d["score"].round().astype(int).astype(str)
    order = list(d["skill"])
    y = alt.Y("skill:N", sort=order, title=None, axis=alt.Axis(labelLimit=320, labelFontSize=12))
    col = alt.Color("score:Q", scale=alt.Scale(domain=[0, 50, 100], range=["#3661ad", "#b9b9b9", "#d22d49"]), legend=None)
    track = alt.Chart(d.assign(a=0, b=100)).mark_rule(strokeWidth=6, color="#2a2a33", strokeCap="round").encode(
        x=alt.X("a:Q", title=None, scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(values=[0, 50, 100])), x2="b:Q", y=y)
    fill = alt.Chart(d.assign(a=0)).mark_rule(strokeWidth=6, strokeCap="round").encode(x="a:Q", x2="score:Q", y=y, color=col)
    dot = alt.Chart(d).mark_circle(size=620, opacity=1, stroke="#09090e", strokeWidth=1.5).encode(
        x="score:Q", y=y, color=col, tooltip=["skill", alt.Tooltip("score:Q", format=".0f"), "detail", "value"])
    txt = alt.Chart(d).mark_text(fontSize=11, fontWeight="bold", color="#ffffff").encode(x="score:Q", y=y, text="lbl:N")
    return alt.layer(track, fill, dot, txt).properties(title=title)


PC_GUIDE = f"""
**What it is.** One stock's card. The front says who it is: its team (theme and industry), its position (Weinstein
stage from the 30-week average) and its style (how it moves day to day). Its stats are ranked against the rest of your
list in Savant's percentile bars: red = high, blue = low, grey = middle. The back has its season lines, and below
them its splits.

**The persistence block (goes with the mean-reversion alphas).** The lab's mean-reversion alphas (#4, #24, #30)
say whether a name is oversold or overbought today. These stats say whether *this* name has tended to snap back.
- **AR(1) of daily returns (phi).** Today's return regressed on yesterday's. Negative: a down day tends to be followed
  by an up day (reversal); positive: days continue. Most stocks sit within ±0.1. The t uses Newey-West errors; |t| ≥ 2
  is the bar for calling it real.
- **Snap-back half-life.** The stretch is z = (close - 20-day mean) / 20-day standard deviation. Its own AR(1) phi gives
  the half-life of a stretch, -ln 2 / ln phi sessions (the Ornstein-Uhlenbeck reading in Chan's *Algorithmic
  Trading*). Part of this is mechanical, because the 20-day mean moves toward price, so read it against other names
  (the percentile), not on its own.
- **Variance ratio VR(5).** The variance of 5-day returns over 5 x the variance of daily returns (Lo & MacKinlay 1988,
  with their robust z). Under 1 = reverting over a week; over 1 = trending.
- **Hurst exponent.** How fast the spread of price changes grows with the lag (2 to 20 sessions). 0.5 = random walk,
  lower = choppy and reverting, higher = trending.
- **After its own stretches.** Every first close with z ≤ -{PC_Z_THR:g} (or ≥ +{PC_Z_THR:g}, with a {5}-session
  cooldown): the average next 1, 5 and 10 sessions, against any day's on the same name. This is the reversion in
  returns rather than in a coefficient. The t is on the difference; few events means a wide guess.

**Style.** MEAN-REVERTER when the AR(1) is -{PC_STYLE_PHI:g} or lower with t ≤ -2, or VR(5) is under
{1 - PC_STYLE_VR:.2f}. TRENDER is the mirror image. Otherwise RANDOM WALKER: most liquid stocks are, day to day,
which is why their momentum shows up over months (the RS rating, 12-1), not days.

**The back of the card.** One line per calendar year and a career line: return, return against SPY, best and worst
day, worst drawdown, volatility, the season's AR(1) and Hurst, the share of days over the 50-day average and the share
of up days.

**Splits.**
- Up and down capture: the name's average move on SPY's up and down days, over SPY's.
- Weekday and month-of-year averages. These are thin: a few years means a handful of Januaries.
- The day after a 3%+ gap up: did it hold the open, and what came next.
"""


def render_pc(cfg, uni: pd.DataFrame, ab: Optional[Dict[str, Any]], bars: Dict[str, pd.DataFrame],
              bench_bars: Dict[str, pd.DataFrame]) -> None:
    ss = st.session_state
    P_ = st.column_config.NumberColumn
    sec("Player card: one stock's stats, ranked against your list")
    if ab is None:
        warnbox("Needs the universe's daily bars (at least 10 names).")
        return
    P = ab["P"]
    names = sorted(P["close"].columns)
    spy = bench_bars["SPY"]["close"] if "SPY" in bench_bars else None
    pref = [t for t in (ss.get("screener_names") or []) if t in names]
    ss.setdefault("pc_pick", pref[0] if pref else names[0])
    c = st.columns([1.2, 1, 2.6])
    pick = c[0].selectbox("Stock", names, key="pc_pick")
    other = c[1].text_input("or any ticker", key="pc_other", help="Fetched on demand; ranked against your list.").strip().upper()
    t = other or pick
    if t in P["close"].columns:
        cl, op, hi, lo, vo = (P[k][t] for k in ("close", "open", "high", "low", "volume"))
    else:
        got, _ = get_bars([t], UNIVERSE_DAYS, cfg["source"], cfg["key"], cfg["drop_partial"])
        if t not in got:
            warnbox(f"No bars for {t} from {cfg['source']}.")
            return
        df_ = got[t]
        cl, op, hi, lo, vo = (df_[k] for k in ("close", "open", "high", "low", "volume"))
    cl = cl.dropna()
    if len(cl) < PC_LOOK + 30:
        warnbox(f"{t} has {len(cl)} sessions; the card needs about {PC_LOOK + 30}.")
        return
    U = memo(("pc_universe", str(ab["asof"]), P["close"].shape, str(spy.index[-1]) if spy is not None else ""),
             lambda: pc_universe(P, spy))
    if t not in U.index:                                   # a ticker from outside the list: add its own row to rank it
        Q = {k: pd.concat([P[k], s_.rename(t)], axis=1) for k, s_ in (("close", cl), ("high", hi), ("low", lo), ("volume", vo))}
        U = pd.concat([U, pc_universe({k: Q[k].iloc[-(PC_LOOK + 260):] for k in Q}, spy).loc[[t]]])
    PCt = pc_percentiles(U)
    K = memo(("pc_card", t, str(cl.index[-1]), len(cl)), lambda: pc_card(cl, op, spy))
    u = U.loc[t]
    info = uni.set_index("ticker").loc[t] if "ticker" in uni and t in set(uni["ticker"]) else pd.Series(dtype=object)
    team = " · ".join(x for x in (str(info.get("theme", "") or ""), str(info.get("industry", "") or "")) if x and x != "nan") or "free agent (not on your list)"
    nm = str(info.get("name", "") or "")
    chg = float(cl.iloc[-1] / cl.iloc[-2] - 1)
    lo52, hi52 = float(lo.iloc[-252:].min()), float(hi.iloc[-252:].max())
    pos52 = (float(cl.iloc[-1]) - lo52) / (hi52 - lo52) if hi52 > lo52 else np.nan
    style_c = {"MEAN-REVERTER": C_BLUE, "TRENDER": C_ACCENT, "RANDOM WALKER": C_MUTED}.get(K["style"], C_MUTED)
    head = (f"<div style='border:1px solid {C_ACCENT};border-radius:10px;padding:14px 18px;margin:4px 0 10px 0;"
            f"background:linear-gradient(135deg,rgba(245,166,35,0.08),rgba(9,9,14,0))'>"
            f"<div style='display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px'>"
            f"<div><span style='font-size:2.1rem;font-weight:800;letter-spacing:.06em;color:var(--text)'>{_esc(t)}</span>"
            f"<span style='margin-left:12px;color:var(--muted)'>{_esc(nm)}</span></div>"
            f"<div style='font-size:1.4rem;font-weight:700;color:var(--text)'>{float(cl.iloc[-1]):,.2f} "
            f"<span style='font-size:1rem;color:{C_GREEN if chg >= 0 else C_RED}'>{chg:+.2%}</span></div></div>"
            f"<div style='margin-top:6px;color:var(--muted)'>Team: <b style='color:var(--text)'>{_esc(team)}</b>"
            f" &nbsp;·&nbsp; Position: <b style='color:var(--text)'>{_esc(K['stage'])}</b>"
            f" &nbsp;·&nbsp; Style: <b style='color:{style_c}'>{_esc(K['style'])}</b></div>"
            f"<div style='margin-top:6px;color:var(--muted)'>52-week range {lo52:,.2f} to {hi52:,.2f}: "
            f"{'' if not np.isfinite(pos52) else f'{pos52:.0%} of the way up'} &nbsp;·&nbsp; card as of {cl.index[-1].date()}</div></div>")
    md(head)
    ar, vr = K["ar"], K["vr"]
    hl = K["half_life"]
    hl_txt = "never" if hl == np.inf else ("under a day" if hl == 0 else f"{hl:.1f} sessions")
    kpi_row([kpi_html("RS rating", f"{_n(u.get('rs_rating'), np.nan):.0f}", "IBD formula, ranked on your list"),
             kpi_html("12-1 month", f"{_n(u.get('mom_12_1'), np.nan):+.0%}", f"3 months vs SPY {_n(u.get('r3m_spy'), np.nan):+.1%}"),
             kpi_html("Day-to-day AR(1)", f"{_n(ar['phi'], np.nan):+.3f}", f"t {_n(ar['t'], np.nan):+.1f} over {ar['n']} sessions",
                      "info" if abs(_n(ar["t"], 0)) >= 2 else ""),
             kpi_html("Snap-back half-life", hl_txt, f"20-day stretch, phi {_n(K['ar_z']['phi'], np.nan):.2f}"),
             kpi_html("VR(5) / Hurst", f"{_n(vr['vr'], np.nan):.2f} / {_n(K['hurst'], np.nan):.2f}", f"VR z {_n(vr['z'], np.nan):+.1f}"),
             kpi_html("Stretch today", f"z {_n(K['z_now'], np.nan):+.1f}", "close vs its 20-day mean, in standard deviations",
                      "warn" if abs(_n(K["z_now"], 0)) >= PC_Z_THR else "")])
    c1, c2 = st.columns([1, 1])
    with c1:
        rows = []
        for grp, col, lab_, sign, det in PC_STATS:
            if col in PCt:
                val = u.get(col)
                fmt = (f"{_n(val, np.nan):+.3f}" if col in ("rev_ar1",) else f"{_n(val, np.nan):.1f}" if col in ("hl_z",)
                       else f"{_n(val, np.nan):.2f}" if col in ("vr5", "hurst", "beta", "ud_vol") else f"{_n(val, np.nan):.0f}"
                       if col in ("rs_rating", "dv_m") else f"{_n(val, np.nan):.1f}%" if col == "adr" else f"{_n(val, np.nan):+.1%}")
                rows.append({"skill": f"{grp} · {lab_}", "score": _n(PCt.at[t, col], np.nan), "detail": det, "value": fmt})
        mrv = None
        try:
            mrv = float(ab["cats"]["MRV"][t].iloc[-1]) if "MRV" in ab["cats"] and t in ab["cats"]["MRV"].columns else None
        except Exception:
            mrv = None
        if mrv is not None and np.isfinite(mrv):
            rows.insert(4, {"skill": "Mean reversion · Reversal alphas today", "score": mrv,
                            "detail": f"high = {AM_CAT_SIDES['MRV'][0]}; low = {AM_CAT_SIDES['MRV'][1]}", "value": f"{mrv:.0f}"})
        ch = savant_bars(pd.DataFrame(rows), f"{t} against your list ({len(U)} names): percentiles")
        if ch is not None:
            show_chart(_alt(ch, 34 * len(rows) + 60))
        note("Red = high percentile, blue = low. In the mean-reversion rows, high = reverts more than most names; the "
             "reversal alphas' row is today's reading (high = oversold by those alphas).")
    with c2:
        F = K["fwd"]
        sec("Does it snap back? After its own 2-sigma stretches")
        if len(F):
            show_df(F, column_config={"case": st.column_config.TextColumn("after", width="small"), "h": P_("next", format="%d"),
                                      "n": P_("times", format="%d"), "mean": P_("avg", format="percent"),
                                      "base": P_("any day", format="percent"), "edge": P_("edge", format="percent"),
                                      "t": P_("t", format="%+.1f"), "up": P_("up", format="percent")})
        z_now = _n(K["z_now"], np.nan)
        if np.isfinite(z_now) and abs(z_now) >= PC_Z_THR and len(F):
            side = f"z <= -{PC_Z_THR:g}" if z_now < 0 else f"z >= +{PC_Z_THR:g}"
            f5 = F[(F["case"] == side) & (F["h"] == 5)]
            if len(f5) and np.isfinite(_n(f5["mean"].iloc[0], np.nan)):
                note(f"Today it is stretched {'below' if z_now < 0 else 'above'} its 20-day mean (z {z_now:+.1f}). After the last {int(f5['n'].iloc[0])} times, "
                     f"the next 5 sessions averaged {f5['mean'].iloc[0]:+.1%} against {f5['base'].iloc[0]:+.1%} on any day "
                     f"(t {_n(f5['t'].iloc[0], np.nan):+.1f}).")
        else:
            note(f"Not stretched today (z {z_now:+.1f}); the table is its record when it was.")
        ra = K["roll_ar1"].dropna().iloc[-756:]
        if len(ra):
            g = ra.rename("phi").reset_index()
            g = g.rename(columns={g.columns[0]: "date"})
            band = 2 / np.sqrt(126)
            base_ = alt.Chart(g).mark_line(strokeWidth=1.6, color=C_ACCENT).encode(
                x=alt.X("date:T", title=None), y=alt.Y("phi:Q", title=None), tooltip=["date:T", alt.Tooltip("phi:Q", format="+.3f")])
            rules = alt.Chart(pd.DataFrame({"y": [-band, 0.0, band]})).mark_rule(strokeDash=[4, 3], color=C_MUTED).encode(y="y:Q")
            show_chart(_alt((base_ + rules).properties(title="Day-to-day AR(1), rolling 126 sessions (dashes: ±2 standard errors)"), 220))
    sec("The back of the card: season by season")
    S = K["seasons"]
    if len(S):
        show_df(S.iloc[::-1], column_config={
            "season": st.column_config.TextColumn("season"), "sessions": P_(format="%d"), "return": P_(format="percent"),
            "vs_spy": P_("vs SPY", format="percent"), "best_day": P_("best day", format="percent"), "worst_day": P_("worst day", format="percent"),
            "max_dd": P_("worst drawdown", format="percent"), "vol": P_("volatility", format="percent"), "ar1": P_("AR(1)", format="%+.3f"),
            "ar1_t": P_("t", format="%+.1f"), "hurst": P_("Hurst", format="%.2f"), "above_50d": P_("days over 50-day", format="percent"),
            "up_days": P_("up days", format="percent")})
    sec("Splits")
    Sp = K["splits"]
    c = st.columns([1, 1, 1])
    with c[0]:
        kpi_row([kpi_html("Up capture", f"{_n(Sp.get('up_capture'), np.nan):.2f}", f"avg {_n(Sp.get('up_day'), np.nan):+.2%} on SPY up days"),
                 kpi_html("Down capture", f"{_n(Sp.get('down_capture'), np.nan):.2f}", f"avg {_n(Sp.get('down_day'), np.nan):+.2%} on SPY down days")])
        g_ = Sp.get("gaps") or {}
        note(f"Correlation with SPY {_n(Sp.get('corr'), np.nan):.2f}. After a 3%+ gap up ({g_.get('n', 0)} times): the gap day "
             f"averaged {_n(g_.get('same_day'), np.nan):+.2%} from the open ({_n(g_.get('held'), np.nan):.0%} closed over it) and the "
             f"next day {_n(g_.get('next_day'), np.nan):+.2%}.")
    with c[1]:
        wd = Sp.get("weekday")
        if wd is not None and len(wd):
            show_chart(_alt(alt.Chart(wd, title="Average return by weekday").mark_bar().encode(
                x=alt.X("day:N", sort=["Mon", "Tue", "Wed", "Thu", "Fri"], title=None), y=alt.Y("mean:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.condition(alt.datum.mean >= 0, alt.value(C_GREEN), alt.value(C_RED)),
                tooltip=["day", alt.Tooltip("mean:Q", format="+.2%"), "n"]), 200))
    with c[2]:
        mo = Sp.get("month")
        if mo is not None and len(mo):
            show_chart(_alt(alt.Chart(mo, title="Average month (thin: a few years)").mark_bar().encode(
                x=alt.X("month:N", sort=[date(2000, k, 1).strftime("%b") for k in range(1, 13)], title=None),
                y=alt.Y("mean:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.condition(alt.datum.mean >= 0, alt.value(C_GREEN), alt.value(C_RED)),
                tooltip=["month", alt.Tooltip("mean:Q", format="+.1%"), "n"]), 200))
    notes = []
    try:
        a_ = aw_block(ab)["snap"]
        if t in a_.index and a_.at[t, "vw_state"]:
            vs_ = str(a_.at[t, "vw_setup"] or "")
            notes.append(f"VWAP: {a_.at[t, 'vw_state'].lower()}" + (f", {vs_[0].lower() + vs_[1:]} {_su_when(a_.at[t, 'vw_setup_age'])}" if vs_ else ""))
    except Exception:
        pass
    res = ss.get("lg_res")
    run = (res or {}).get("runs", {}).get("list") if res and not lab_cloud() else None
    if run is not None and run.get("ev") is not None and len(run["ev"]):
        ev = run["ev"]
        mine = ev[(ev["ticker"] == t) & (ev["status"] == 0)]
        if len(mine):
            sec("Its record in your Setup ledger")
            g = mine.groupby("setup").agg(trades=("r", "size"), avg=("r", "mean"), hit=("r", lambda x: float((x > 0).mean())),
                                          slug=("r", lambda x: float(x[x > 0].mean()) if (x > 0).any() else np.nan),
                                          best=("r", "max")).reset_index()
            g["setup"] = g["setup"].map(lambda s_: LG_SETUPS.get(s_, (None, s_))[1])
            show_df(g.sort_values("trades", ascending=False), column_config={
                "setup": st.column_config.TextColumn("setup", width="large"), "trades": P_(format="%d"),
                "avg": P_("avg R", format="%+.2f"), "hit": P_("batting average (win rate)", format="%.3f"),
                "slug": P_("slugging (avg winning R)", format="%.2f"), "best": P_("best R", format="%+.2f")})
            note("Batting average = the share of its trades that won, slugging = the average R of the winners. A handful "
                 "of trades on one name is a small sample: read it as a scouting note, not a projection.")
    if notes:
        note("Scouting notes from the rest of the lab: " + "; ".join(notes) + ".")
    with st.expander("How the player card works"):
        st.markdown(PC_GUIDE)
