"""Stocks > 30-min pivots tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import os
from typing import Dict

import altair as alt
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_ACCENT2, C_GREEN, C_MUTED, C_RED, C_TEXT, HERE, LG_SETUPS, PV_DEFAULTS, PV_TRIG, PlanError, _alt,
    kpi_html, kpi_row, note, pct, pv_fetcher, pv_run, pv_score, pv_today, sec, show_chart, show_df, sim_plan_of,
    sim_plan_txt, sim_trade_rules, warnbox,
)


PV_FILE = HERE / "data" / "pv_trades.parquet"


PV_GUIDE = """
**The idea.** The dashboard finds the section; this finds the seat. A daily setup says the name is in the right place.
A 30-minute trigger gets you in with a stop a fraction of the daily one. Martin Luk's edge is as much the exits as
the entries: a loser is cut the same day for a small loss, and a winner goes to breakeven and is left to run. With a
tight stop, a normal move is several R, so a low win rate can still pay.

**Daily setups (from the prior close, so nothing is known early).**
- *Pocket pivot* (Morales & Kacher). An up day on more volume than any down day of the prior 10 sessions, at the
  10-day (not more than the band over it) or bouncing off the 50-day, over a rising 50-day. The name stays eligible for
  3 sessions while it's still within the band of its 10-day.
- *8-week EMA pocket* (the War Room's and @1ChartMaster's). The close 3% under to 6% over a rising 8-week EMA, computed
  point in time: the forming week's EMA from today's close.
- *Any uptrend name* is the baseline: over a rising 50-day, sampled every 5th session.

**30-minute entries (the first of the session).**
- *30m pivot*. pivot_scanner.py's PIVOT: 3+ red bars, a green pivot bar, then a bar closing over the pivot's high. In
  at the next bar's open; stop at the pivot bar's low.
- *30m pocket pivot*. A green bar (over the prior bar's close, closing in its upper half) whose volume beats every red
  bar's of the prior 10. Volume is compared with the usual volume of the same half-hour, so the open's natural surge
  doesn't count. Bought on a stop over its high; stop at its low.
- *First-hour range break*. pivot_scanner.py's RANGE_BREAK: a bar after 10:30 closing over the first hour's high on
  1.3x+ the average volume of the last 20 bars. In at the next bar's open; stop at the first hour's low.
- *Next open* is the ballpark entry to beat: the session's open, stop under the 3-day low (half an ATR to 3 ATR).

Stops tighter than 0.2% of price are widened to 0.2%. Entries whose stop is wider than 1.5 daily ATR are counted as
"too wide" and skipped; that isn't a tight entry.

**Management (Luk-style).**
- *Day 1.* The stop is live from the fill; a bar that touches it is out at the stop. The trim at the plan's target
  can come the same day. A trade that isn't trimmed and closes day 1 under its entry is sold at the close.
- *Survivors* move their stop to breakeven and follow the Simulation's exit plan: trim at its target, the rest on its
  exit (moving-average closes, the exit signals or the chandelier), up to 60 sessions.
- *The "cut" columns* run the same entries without the day-1 rule (the stop stays at the pivot low until the trim).
  The difference is what cutting fast is worth on its own.

**Reading it.**
- R is per unit of risk, which is what sizing by risk turns into dollars. A tight stop multiplies R, so compare
  setups and entries in R, and check the stop-out rate.
- EDGE means E[R] > 0 at t 2+ over 30+ dates. "vs open" is the 30-minute entry's E[R] less the ballpark entry's on
  the same setup.
- Data: Massive's 30-minute bars (Stocks Starter has years of them; cached under data/pv_cache). Yahoo only keeps 60
  days of 30-minute bars, so the study needs Massive or the demo.
"""


def render_pv(cfg, ab, bars: Dict[str, pd.DataFrame]) -> None:
    ss = st.session_state
    for k_, v_ in PV_DEFAULTS.items():
        ss.setdefault(k_, v_)
    P_ = st.column_config.NumberColumn
    sec("30-minute pivots: find the seat, cut it fast or let it run")
    if ab is None:
        warnbox("30-min pivots: load a universe first.")
        return
    plan = sim_plan_of(ss)
    rules0 = sim_trade_rules({"mode": "next_open", "win": 1, "cap": 3.0, "trail_k": 3.0, "tgt": 2.0, "horizon": 10,
                              "sim_plan": plan}, next(iter(LG_SETUPS)))
    note("Daily setups (pocket pivots, the 8-week EMA pocket, any uptrend name) x 30-minute entries (the War Room's 30m "
         "pivot, a 30m pocket pivot, the first-hour range break, and the next open as the ballpark), managed Luk-style: "
         "cut on day 1 if it isn't working, else breakeven and the Simulation's plan: " + sim_plan_txt(rules0, tail=""))
    c = st.columns([1.2, 1.0, 1.0, 1.6])
    c[0].radio("History", [1, 2, 3], key="pvx_years", horizontal=True, format_func=lambda y: f"{y}y")
    with c[1].popover("Settings"):
        st.number_input("Pocket pivot: not more than this over the 10-day (%)", 1.0, 10.0, step=0.5, key="pvx_pp_band")
        st.number_input("Pocket pivot: eligible for this many sessions", 1, 5, step=1, key="pvx_pp_look")
        a_, b_ = st.columns(2)
        a_.number_input("8-week pocket from (%)", -10.0, 0.0, step=0.5, key="pvx_e8_lo")
        b_.number_input("to (%)", 0.0, 15.0, step=0.5, key="pvx_e8_hi")
        st.number_input("30m pivot: red bars before the pivot", 2, 6, step=1, key="pvx_streak")
        st.number_input("30m pocket pivot: bars looked back", 5, 20, step=1, key="pvx_pp30_n")
        st.number_input("First-hour break: volume vs the last 20 bars", 1.0, 3.0, step=0.1, key="pvx_fh_rvol")
        st.number_input("Stop at least (% of price)", 0.05, 2.0, step=0.05, key="pvx_min_risk")
        st.number_input("Skip entries whose stop is wider than (daily ATR)", 0.5, 5.0, step=0.25, key="pvx_max_risk_atr")
        st.number_input("Cooldown after an entry (sessions)", 1, 20, step=1, key="pvx_cd")
        st.number_input("Costs, bp a side", 0.0, 50.0, step=1.0, key="pvx_cost")
        st.caption("Exits after day 1: change the plan in Stocks > Simulation > Exits.")
    src_ok = cfg["source"] == "demo" or (cfg["source"] == "massive" and cfg.get("key"))
    go = c[2].button("Run the study", key="pvx_go", type="primary", disabled=not src_ok)
    if not src_ok:
        c[3].caption("Needs Massive (30-minute bars for years) or the demo; Yahoo keeps only 60 days of 30-minute bars.")
    prm = {"pp_band": ss["pvx_pp_band"], "pp_look": ss["pvx_pp_look"], "e8_lo": ss["pvx_e8_lo"], "e8_hi": ss["pvx_e8_hi"],
           "streak": ss["pvx_streak"], "pp30_n": ss["pvx_pp30_n"], "fh_rvol": ss["pvx_fh_rvol"], "min_risk": ss["pvx_min_risk"],
           "max_risk_atr": ss["pvx_max_risk_atr"], "cd": ss["pvx_cd"], "base_step": ss["pvx_base_step"], "cost": ss["pvx_cost"],
           "hold": ss["pvx_hold"]}
    sig = (ab["asof"], len(ab["P"]["close"].columns), int(ss["pvx_years"]), repr(sorted(prm.items())), repr(sorted(plan.items())),
           cfg["source"])
    if go:
        P = ab["P"]
        n_d = int(ss["pvx_years"]) * 252
        Pw = {k: P[k].iloc[-(n_d + 120):] for k in ("open", "high", "low", "close", "volume") if k in P}
        start = Pw["close"].index[-n_d].date() if len(Pw["close"]) > n_d else Pw["close"].index[0].date()
        prog = st.progress(0.0, text="30-minute bars")
        try:
            res = pv_run(Pw, pv_fetcher(cfg, Pw, start), prm, plan, progress=prog)
        except PlanError as e:
            prog.empty()
            warnbox(f"30-min pivots: Massive refused the 30-minute bars ({e}).")
            return
        T = res["trades"]
        if len(T):
            T = T[T["date"] >= pd.Timestamp(start)]
            res["trades"] = T
            try:
                PV_FILE.parent.mkdir(parents=True, exist_ok=True)
                tmp = PV_FILE.with_suffix(".tmp")
                T.drop(columns=[c_ for c_ in ("time",) if c_ in T], errors="ignore").to_parquet(tmp, index=False)
                os.replace(tmp, PV_FILE)
            except Exception:
                pass
        ss["_pv_res"] = {"sig": sig, "start": start, **res}
    res = ss.get("_pv_res")
    if not res:
        with st.expander("How the 30-minute study works"):
            st.markdown(PV_GUIDE)
        return
    if res["sig"] != sig:
        note("Settings or the plan changed since this run; run it again to match.")
    T = res["trades"]
    S = pv_score(T, res["elig_n"])
    if not len(S):
        warnbox("30-min pivots: no trades. Widen the history or the setups.")
        return
    note(f"{res['names']} names, 30-minute bars from {pd.Timestamp(res['start']):%Y-%m-%d} to {res['last']:%Y-%m-%d} "
         f"({res['bars']:,} bars), {len(T):,} entries in {res['secs']:.0f}s.")
    cand = S[(S["trigger"] != "open") & (S["verdict"] != "THIN")]
    best = cand.sort_values("t", ascending=False).iloc[0] if len(cand) else S.iloc[0]
    act = S[S["trigger"] != "open"]
    kpi_row([kpi_html("Best seat", f"{best['trig_lbl']}", f"on {best['ctx_lbl']}: E[R] {best['er_date']:+.2f}, t {best['t']:+.1f}"
                      + ("" if best["verdict"] == "EDGE" else f" ({best['verdict'].lower()}: no edge yet)"),
                      "good" if best["verdict"] == "EDGE" else ""),
             kpi_html("Cut on day 1", pct(float((act["p_stop_d1"] + act["p_cut_d1"]).mul(act["trades"]).sum() / max(act["trades"].sum(), 1))),
                      f"average {float(act['r_d1_losers'].mul(act['trades']).sum() / max(act['trades'].sum(), 1)):+.2f}R; 30m entries"),
             kpi_html("Survivors", f"{float(act['r_held'].mul(act['trades']).sum() / max(act['trades'].sum(), 1)):+.2f}R",
                      "average R of the trades that held day 1"),
             kpi_html("Stop size", f"{float(act['risk_pct'].median()):.1f}%",
                      f"median 30m stop vs {float(S.loc[S['trigger'] == 'open', 'risk_pct'].median()):.1f}% for the ballpark entry"),
             kpi_html("What the day-1 cut adds", f"{float(act['cut_gain'].mul(act['trades']).sum() / max(act['trades'].sum(), 1)):+.2f}R",
                      "per trade, vs the same entries without it")])
    sec("1 · Every setup x entry")
    show_df(S[["verdict", "ctx_lbl", "trig_lbl", "trades", "dates", "per100", "too_wide", "risk_pct", "risk_atr", "p_stop_d1",
               "p_cut_d1", "p_held", "r_d1_losers", "r_held", "er_date", "t", "win", "p_big", "r_top5", "hold_held", "vs_open",
               "t_vs_open", "er_nocut", "cut_gain", "t_cut"]], height=min(560, 40 + 35 * len(S)), column_config={
        "verdict": st.column_config.TextColumn("verdict", width="small"), "ctx_lbl": st.column_config.TextColumn("daily setup", width="medium"),
        "trig_lbl": st.column_config.TextColumn("entry", width="medium"), "trades": P_("trades", format="%d"),
        "dates": P_("dates", format="%d"), "per100": P_("entries per 100 eligible days", format="%.0f"),
        "too_wide": P_("skipped, stop too wide", format="%d"), "risk_pct": P_("stop, % of price", format="%.2f"),
        "risk_atr": P_("stop, daily ATR", format="%.2f"), "p_stop_d1": P_("stopped day 1", format="percent"),
        "p_cut_d1": P_("cut at day 1's close", format="percent"), "p_held": P_("held day 1", format="percent"),
        "r_d1_losers": P_("day-1 losers, avg R", format="%+.2f"), "r_held": P_("survivors, avg R", format="%+.2f"),
        "er_date": P_("E[R]", format="%+.3f"), "t": P_("t", format="%+.1f"), "win": P_("win", format="percent"),
        "p_big": P_("3R+", format="percent"), "r_top5": P_("best 5%, avg R", format="%+.1f"),
        "hold_held": P_("survivors' hold (sessions)", format="%.0f"), "vs_open": P_("vs next open (R)", format="%+.3f"),
        "t_vs_open": P_("t ", format="%+.1f"), "er_nocut": P_("E[R] without the day-1 cut", format="%+.3f"),
        "cut_gain": P_("the cut adds (R)", format="%+.3f"), "t_cut": P_("t  ", format="%+.1f")})
    D = S.assign(lo=S["er_date"] - 2 * S["se"], hi=S["er_date"] + 2 * S["se"], cell=S["ctx_lbl"] + " · " + S["trig_lbl"])
    order = list(D["cell"])
    vcol = {"EDGE": C_GREEN, "PROMISING": C_ACCENT, "NOISE": C_MUTED, "THIN": "#5b5a55", "NEGATIVE": C_RED}
    vdom = [v for v in vcol if v in set(D["verdict"])]
    pt = alt.Chart(D).mark_point(filled=True, size=80).encode(
        y=alt.Y("cell:N", title=None, sort=order, axis=alt.Axis(labelLimit=380)),
        x=alt.X("er_date:Q", title="E[R] per trade (date-averaged), ±2 s.e."),
        color=alt.Color("verdict:N", scale=alt.Scale(domain=vdom, range=[vcol[v] for v in vdom]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["ctx_lbl", "trig_lbl", alt.Tooltip("er_date:Q", format="+.3f"), alt.Tooltip("t:Q", format="+.1f"), "trades"])
    ru = alt.Chart(D).mark_rule(color=C_MUTED).encode(y=alt.Y("cell:N", sort=order), x="lo:Q", x2="hi:Q")
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=C_TEXT, strokeDash=[3, 3]).encode(x="x:Q")
    show_chart(_alt(alt.layer(ru, pt, zero).properties(title="E[R] by setup and entry"), 30 * len(D) + 60))
    sec("2 · One setup x entry: cut it or let it run")
    keys = [f"{r_['context']}|{r_['trigger']}" for _, r_ in S.iterrows()]
    lbl = {f"{r_['context']}|{r_['trigger']}": f"{r_['ctx_lbl']} · {r_['trig_lbl']}" for _, r_ in S.iterrows()}
    dflt = f"{best['context']}|{best['trigger']}"
    if ss.get("pvx_cell") not in keys:
        ss["pvx_cell"] = dflt
    pk = st.selectbox("Setup x entry", keys, key="pvx_cell", format_func=lambda k_: lbl.get(k_, k_))
    cx, tr = pk.split("|")
    g = T[(T["context"] == cx) & (T["trigger"] == tr) & ~T["wide"].astype(bool) & (T["outcome"] != "open")].copy()
    if len(g):
        g["how"] = g["d1"].map({"stop_d1": "stopped day 1", "cut_d1": "cut at day 1's close"}).fillna("held day 1")
        g["r_clip"] = g["r"].clip(-2, 10)
        hist = alt.Chart(g).mark_bar(opacity=0.85).encode(
            x=alt.X("r_clip:Q", bin=alt.Bin(step=0.25), title="R per trade (clipped at -2 and +10)"),
            y=alt.Y("count():Q", title="trades", stack=True),
            color=alt.Color("how:N", scale=alt.Scale(domain=["stopped day 1", "cut at day 1's close", "held day 1"],
                                                     range=[C_RED, C_ACCENT2, C_GREEN]), legend=alt.Legend(orient="top", title=None)))
        g1, g2 = st.columns([3, 2])
        with g1:
            show_chart(_alt(hist.properties(title=f"{lbl[pk]}: how trades ended"), 280))
        with g2:
            sm = g.groupby("how").agg(trades=("r", "size"), avg_r=("r", "mean"), total_r=("r", "sum"),
                                      hold=("hold", "median")).reset_index()
            show_df(sm, column_config={"how": "day 1", "avg_r": P_("average R", format="%+.2f"), "total_r": P_("total R", format="%+.1f"),
                                       "hold": P_("median hold", format="%.0f")})
            note("The shape Luk trades for: many small day-1 cuts, a few survivors that pay for them. If the survivors' "
                 "total doesn't cover the cuts, the setup doesn't have the follow-through for a tight stop.")
        show_df(g.sort_values("date", ascending=False)[["date", "ticker", "time", "entry", "stop", "risk_pct", "how", "outcome",
                                                         "r", "r_nocut", "hold", "mfe_r"]].head(300),
                height=360, column_config={"date": st.column_config.DateColumn("session"), "time": st.column_config.DatetimeColumn("filled", format="HH:mm"),
                                           "entry": P_(format="%.2f"), "stop": P_(format="%.2f"), "risk_pct": P_("stop %", format="%.2f"),
                                           "r": P_("R", format="%+.2f"), "r_nocut": P_("R without the cut", format="%+.2f"),
                                           "hold": P_("sessions", format="%d"), "mfe_r": P_("best R reached", format="%+.1f")})
    sec("3 · Next session: names in a setup now")
    ctx = res["ctx"]
    now_pp, now_e8 = ctx["now"]["pp"], ctx["now"]["e8"]
    W = pd.DataFrame({"pocket pivot": now_pp, "8-week pocket": now_e8})
    W = W[W.any(axis=1)]
    if not len(W):
        note("No name is in either setup at the last close.")
    else:
        W["close"] = ctx["C"].iloc[-1].reindex(W.index)
        W["8w EMA"] = ctx["e8"].iloc[-1].reindex(W.index)
        W["vs 8w EMA %"] = ctx["ext8"].iloc[-1].reindex(W.index)
        W["10-day"] = ctx["s10"].iloc[-1].reindex(W.index)
        W["pocket pivot today"] = ctx["pp_day"].iloc[-1].reindex(W.index).fillna(False).astype(bool)
        W = W.sort_values(["pocket pivot", "vs 8w EMA %"], ascending=[False, True])
        show_df(W.reset_index().rename(columns={"index": "ticker"}), height=min(420, 40 + 35 * len(W)), column_config={
            "close": P_(format="%.2f"), "8w EMA": P_(format="%.2f"), "vs 8w EMA %": P_(format="%+.1f"), "10-day": P_(format="%.2f")})
        if src_ok and st.button(f"Check today's 30-minute triggers on these {min(len(W), int(ss['pvx_n_today']))} names",
                                key="pvx_today"):
            Pd = ab["P"]
            fetch = pv_fetcher(cfg, Pd, (Pd["close"].index[-1] - pd.Timedelta(days=45)).date())
            rows = []
            with st.spinner("Today's 30-minute bars"):
                for t in list(W.index)[: int(ss["pvx_n_today"])]:
                    try:
                        m = fetch(t)
                    except Exception:
                        m = None
                    if m is None or not len(m):
                        continue
                    m = m[m["day"] >= m["day"].iloc[-1] - pd.Timedelta(days=40)]
                    for tr_, x in pv_today(m, prm).items():
                        rows.append({"ticker": t, "session": m["day"].iloc[-1], "entry_type": PV_TRIG[tr_], **x,
                                     "setup": ", ".join(k for k in ("pocket pivot", "8-week pocket") if W.at[t, k])})
            ss["_pv_today"] = pd.DataFrame(rows)
        tdy = ss.get("_pv_today")
        if tdy is not None:
            if len(tdy):
                show_df(tdy, column_config={"session": st.column_config.DateColumn("session"),
                                            "time": st.column_config.DatetimeColumn("bar", format="HH:mm"),
                                            "pending": st.column_config.CheckboxColumn("waiting for the next bar"),
                                            "entry": P_(format="%.2f"), "stop": P_(format="%.2f"), "risk_pct": P_("stop %", format="%.2f"),
                                            "vol_pace": P_("volume pace %", format="%.0f", help="The session's volume so far at that bar, against "
                                                           "the median by the same time of day over the prior 20 sessions. 100 = normal."),
                                            "pace": st.column_config.TextColumn("pace"),
                                            "vs_svwap": P_("vs session VWAP %", format="%+.2f", help="The entry against the session's VWAP at "
                                                           "that bar. Shannon buys over a rising intraday VWAP; under it, the day's buyers are losing."),
                                            "svwap": st.column_config.TextColumn("session VWAP")})
                note("Massive's Stocks Starter bars are 15 minutes delayed. 'Waiting' means the trigger bar has closed and the "
                     "entry is the next bar's open (or the pocket pivot's buy stop). Size off the stop: risk / (entry - stop). "
                     "Volume pace follows Zanger's idea (a breakout wants volume running well over normal for the time of day); "
                     "the bands are this lab's: under 60 drying up, 60-120 normal, 120-200 heavy, 200+ extreme. Session VWAP: "
                     "an entry over a rising session VWAP has the day's buyers in profit behind it (Shannon); one under it is "
                     "buying into the day's sellers. Stocks > VWAP has the daily anchored lines.")
            else:
                note("No 30-minute trigger on these names in the latest session.")
    with st.expander("How the 30-minute study works"):
        st.markdown(PV_GUIDE)
