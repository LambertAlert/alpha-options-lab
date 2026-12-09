"""Stocks > Scorecard tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import io
from typing import Dict

import altair as alt
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_MUTED, PK_DEFAULTS, PK_MIN_N, TC_FILE, TC_RISK_F, _alt, kpi_html, kpi_row, note, pk_baseline,
    pk_build, pk_paths, sec, show_chart, show_df, sim_plan_of, tc_card, tc_card_chart, tc_clean, tc_cluster,
    tc_examples, tc_grade, tc_load, tc_measure, tc_save, tc_spots, warnbox,
)


TC_PARTS = {"base": "Baseline: any name, any day", "entry_v": "Entry: the spot you chose", "luck": "Luck: this trade's draw",
            "exit_v": "Exit: you against the plan"}


TC_PART_COLOR = {"base": "#7a7060", "entry_v": "#5b8dee", "luck": "#b07cf0", "exit_v": "#f5a623"}


TC_MIN = 10                                  # trades before the card and the cluster-luck read say anything


TC_GUIDE = """
**Where it comes from.** Joe Peta's *Trading Bases* took a trader's habits to baseball: judge the decision, not the
result, and measure how much of a record was luck in how the results bunched. Baseball's run expectancy does the first
part: every base-out state has a value, and a player is credited with the change he caused, not with the final score.

**The log.** One row per closed share trade: ticker, entry date and price, your initial stop, exit date and price,
shares. Type it into the table or merge a CSV (most header spellings are recognised). It is saved to
`data/trade_log.csv`. With no initial stop, 1.5 ATR is assumed and the trade loses its risk points.

**R, split four ways (they add up to the trade's R).**
- *Baseline*: what buying any eligible name on any day made in the plinko's history.
- *Entry*: the record of the spot you bought (the plinko path the name was on at the prior close) less the baseline.
  This is the part of the result your selection earned before the trade began.
- *Luck*: what the plan made from your own entry and stop, less the spot's record. Nobody chose this.
- *Exit*: what you made less what the plan would have made from the same entry and stop. Positive = your exits beat
  the rules.

The plan is the plinko's: cut at day 1's close if it's under the entry, then the Simulation's exit plan, out by
session 60. The spot's record uses the plinko's own stop (the signal day's low), so the entry and luck parts are in
slightly different R units than yours; read them as sizes, not to the second decimal.

**Process grade (100 points).** Spot 30 (the path's rank; nothing if extended or in a Stage 4 downtrend), risk 15 (a
logged stop 0.25 to 3 ATR away), chase 15 (no more than 5% over the prior close), stop 25 (the loss never ran past
1.2R), exit 15 (a winner kept half its best open profit, or a loser was gone within 5 sessions). 85+ is an A, 70+ a
B. The 2 x 2 puts it against the result: a good decision that lost is variance; a poor one that paid is the habit to
break.

**Cluster luck.** Your trades in 5,000 random orders, each risking 1% of equity. If your worst drawdown was deeper
than 90% of the reshuffles', the road was unlucky, not the trading; if it was shallower than most, the run was kind.

**The card.** Each bar is 0 to 100 with 50 neutral, in Savant's colours. Hover for the number behind it. Under 10
trades it says little.

**Caveats.** Daily bars can't see the order of the entry day's high and low, so the best open profit and entry timing
are approximate on that day. Names must be in the loaded list. Entry and luck need the plinko built.
"""


def render_tc(cfg, ab, bars: Dict[str, pd.DataFrame]) -> None:
    ss = st.session_state
    P_ = st.column_config.NumberColumn
    sec("Scorecard: your own trades, graded like a ballplayer")
    if ab is None:
        warnbox("Scorecard: load a universe first.")
        return
    P = ab["P"]
    if "tc_log" not in ss:
        ss["tc_log"] = tc_load()
    sec("1 · The log")
    c = st.columns([1.5, 1.0, 1.0, 1.0])
    up = c[0].file_uploader("Merge a CSV of closed trades", type=["csv"], key="tc_up")
    if up is not None and ss.get("_tc_up_sig") != (up.name, up.size):
        try:
            new = tc_clean(pd.read_csv(io.BytesIO(up.getvalue())))
            ss["tc_log"] = tc_clean(pd.concat([ss["tc_log"], new], ignore_index=True))
            tc_save(ss["tc_log"])
            ss["_tc_up_sig"], ss["_tc_msg"] = (up.name, up.size), f"Merged {len(new)} trades from {up.name}."
        except Exception as e:
            ss["_tc_msg"] = f"Couldn't read {up.name}: {type(e).__name__}."
    if c[1].button("Load example trades", key="tc_demo", help="60 made-up trades on the loaded names, to see the page work."):
        ss["tc_log"], ss["_tc_msg"] = tc_examples(P), "Example trades loaded (not saved until you press Save)."
    if ss.get("_tc_msg"):
        note(ss["_tc_msg"])
    ed = st.data_editor(ss["tc_log"], num_rows="dynamic", key="tc_editor", height=min(360, 80 + 35 * max(len(ss["tc_log"]), 3)),
                        column_config={"entry_date": st.column_config.DateColumn("entry date"), "exit_date": st.column_config.DateColumn("exit date"),
                                       "entry": P_("entry", format="%.2f"), "init_stop": P_("initial stop", format="%.2f"),
                                       "exit": P_("exit", format="%.2f"), "shares": P_("shares", format="%d")})
    if c[2].button("Save the log", key="tc_save"):
        ss["tc_log"] = tc_clean(pd.DataFrame(ed))
        tc_save(ss["tc_log"])
        ss["_tc_msg"] = f"Saved {len(ss['tc_log'])} trades to {TC_FILE.name}."
        st.rerun()
    go = c[3].button("Grade my trades", key="tc_go", type="primary")
    log = tc_clean(pd.DataFrame(ed))
    if go:
        with st.spinner("Measuring each trade, and the plinko's record for the spots"):
            rec = ss.get("_pk") or pk_build(cfg, ab, ss)
            H = rec["H"]
            if "paths_all" not in rec:
                rec["paths_all"] = pk_paths(H["D"], min_n=1, min_dates=1)
            paths = rec.setdefault("paths_by_n", {}).setdefault(PK_MIN_N, pk_paths(H["D"], min_n=PK_MIN_N))
            M = tc_measure(P, log, sim_plan_of(ss), int(ss.get("pkx_hold", PK_DEFAULTS["pkx_hold"])))
            M = tc_grade(tc_spots(M, rec["S"], rec["paths_all"], paths, pk_baseline(H["D"])))
            ss["_tc"] = {"M": M, "n_log": len(log), "asof": ab["asof"]}
    res = ss.get("_tc")
    if not res:
        note("Add your closed trades (or load the examples), then grade them. Grading builds the Process plinko if it "
             "isn't built yet: a minute or two on 435 names.")
        with st.expander("How the scorecard works"):
            st.markdown(TC_GUIDE)
        return
    M = res["M"]
    d = M[M["ok"].fillna(False).astype(bool)] if len(M) else M
    bad = M[~M["ok"].fillna(False).astype(bool)] if len(M) else M
    if len(bad):
        note(f"{len(bad)} trade{'s' if len(bad) != 1 else ''} couldn't be measured: " + "; ".join(
            f"{r['ticker']} ({r['why']})" for _, r in bad.head(6).iterrows()) + ("…" if len(bad) > 6 else "") + ".")
    if not len(d):
        warnbox("Scorecard: none of the logged trades could be measured on the loaded list.")
        return
    if d["stop_assumed"].any():
        note(f"{int(d['stop_assumed'].sum())} trade{'s' if int(d['stop_assumed'].sum()) != 1 else ''} had no initial stop: 1.5 ATR was assumed for R.")
    sec("2 · Where the R came from")
    parts = d.dropna(subset=["base", "entry_v", "luck", "exit_v"])
    win, er = float((d["r"] > 0).mean()), float(d["r"].mean())
    kp = [kpi_html("Trades graded", len(d), f"win rate {win:.0%}; {d['dollars'].sum():+,.0f} dollars"),
          kpi_html("Your E[R]", f"{er:+.2f}R", f"a trade, after {2 * 10:g} bp of costs", "good" if er > 0 else "bad")]
    if len(parts):
        kp += [kpi_html("From your entries", f"{parts['entry_v'].mean():+.2f}R", "the spots you chose, against any name any day",
                        "good" if parts["entry_v"].mean() > 0 else ""),
               kpi_html("From your exits", f"{parts['exit_v'].mean():+.2f}R", "you, against the plan from the same entry",
                        "good" if parts["exit_v"].mean() > 0 else ""),
               kpi_html("Luck", f"{parts['luck'].mean():+.2f}R", "how these trades' paths differed from their spots' average")]
    kpi_row(kp)
    if len(parts):
        W = pd.DataFrame({"part": [TC_PARTS[k] for k in TC_PARTS], "r": [float(parts[k].mean()) for k in TC_PARTS],
                          "key": list(TC_PARTS)})
        bar = alt.Chart(W).mark_bar().encode(
            y=alt.Y("part:N", sort=list(W["part"]), title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)), x=alt.X("r:Q", title="R a trade"),
            color=alt.Color("key:N", scale=alt.Scale(domain=list(TC_PART_COLOR), range=list(TC_PART_COLOR.values())), legend=None),
            tooltip=["part", alt.Tooltip("r:Q", format="+.2f")])
        show_chart(_alt(bar.properties(title=f"Average R a trade, split four ways ({len(parts)} trades; the bars add up to {parts['r'].mean():+.2f}R)"), 220))
        if len(parts) < len(d):
            note(f"{len(d) - len(parts)} trades have no split: the name wasn't in the funnel at the close before the entry "
                 "(price, liquidity or history), or its spot has no finished trades.")
    sec("3 · Process against outcome")
    q = d["quadrant"].value_counts()
    order = ["Good decision, paid", "Good decision, lost (variance)", "Poor decision, paid (the dangerous kind)", "Poor decision, lost"]
    kpi_row([kpi_html(k_.split(" (")[0], int(q.get(k_, 0)), f"{q.get(k_, 0) / len(d):.0%} of trades; {d.loc[d['quadrant'] == k_, 'r'].mean():+.2f}R each"
                      if q.get(k_, 0) else "none", "good" if i == 0 else ("bad" if i == 2 else "")) for i, k_ in enumerate(order)])
    gp = d.groupby("process_grade").agg(trades=("r", "size"), er=("r", "mean"), win=("r", lambda s_: (s_ > 0).mean() * 100)).reindex(
        ["A", "B", "C", "D", "F"]).dropna(how="all").reset_index()
    cc = st.columns([1.0, 1.6])
    with cc[0]:
        show_df(gp, column_config={"process_grade": st.column_config.TextColumn("process grade"), "trades": P_("trades", format="%d"),
                                   "er": P_("E[R]", format="%+.2f"), "win": P_("win rate", format="%.0f%%")})
        note("If the grade means anything, E[R] should fall from A to F.")
    with cc[1]:
        pts = d[["g_spot", "g_risk", "g_chase", "g_stop", "g_exit"]].mean()
        mx = {"g_spot": 30, "g_risk": 15, "g_chase": 15, "g_stop": 25, "g_exit": 15}
        nm = {"g_spot": "Spot", "g_risk": "Risk defined", "g_chase": "No chase", "g_stop": "Stop honoured", "g_exit": "Exit"}
        G = pd.DataFrame({"part": [nm[k] for k in mx], "share": [pts[k] / mx[k] * 100 for k in mx]})
        show_chart(_alt(alt.Chart(G).mark_bar(color=C_ACCENT).encode(
            y=alt.Y("part:N", sort=list(G["part"]), title=None, axis=alt.Axis(labelOverlap=False)), x=alt.X("share:Q", title="% of the points earned", scale=alt.Scale(domain=[0, 100])),
            tooltip=["part", alt.Tooltip("share:Q", format=".0f")]).properties(title="Where the process points were lost"), 230))
    sec("4 · Cluster luck")
    cl = tc_cluster(d.sort_values("exit_date")["r"].to_numpy(float))
    if cl and cl["n"] >= TC_MIN:
        road = ("an unlucky road: deeper than most orders of the same trades" if cl["dd_pct"] >= 80 else
                "a kind road: shallower than most orders of the same trades" if cl["dd_pct"] <= 20 else "an ordinary road")
        kpi_row([kpi_html("Worst drawdown", f"{cl['dd']:.1%}", f"at {TC_RISK_F:.0%} risk a trade; the usual order gives {cl['dd_med']:.1%}"),
                 kpi_html("Against the reshuffles", f"{cl['dd_pct']:.0f}th pct", road, "bad" if cl["dd_pct"] >= 80 else ""),
                 kpi_html("Longest losing streak", cl["streak"], f"usual {cl['streak_med']:.0f}; deeper than {cl['streak_pct']:.0f}% of orders"),
                 kpi_html("Is the edge real?", f"t {cl['t']:+.1f}", f"E[R] {cl['mean_r']:+.2f} over {cl['n']} trades; 2+ is the bar",
                          "good" if cl["t"] >= 2 else "")])
        hd = pd.DataFrame({"dd": cl["dd_sims"] * 100})
        hist = alt.Chart(hd).mark_bar(color=C_MUTED, opacity=0.7).encode(x=alt.X("dd:Q", bin=alt.Bin(maxbins=40), title="worst drawdown, % of equity"),
                                                                          y=alt.Y("count():Q", title="orders"))
        mine = alt.Chart(pd.DataFrame({"dd": [cl["dd"] * 100]})).mark_rule(color=C_ACCENT, strokeWidth=2).encode(x="dd:Q")
        show_chart(_alt(alt.layer(hist, mine).properties(title="The same trades in 5,000 orders: the line is the order you lived"), 200))
    else:
        note(f"Cluster luck needs {TC_MIN} graded trades.")
    sec("5 · Your card")
    card = tc_card(d)
    ch = tc_card_chart(card)
    if ch is not None and len(d) >= TC_MIN:
        show_chart(_alt(ch, 44 * len(card.dropna(subset=["score"])) + 40))
        show_df(card.dropna(subset=["score"])[["skill", "score", "detail", "n"]],
                column_config={"score": P_("score", format="%.0f"), "detail": st.column_config.TextColumn("the number behind it", width="large"),
                               "n": P_("trades", format="%d")})
    else:
        note(f"The card needs {TC_MIN} graded trades.")
    sec("6 · Every trade")
    V = d.sort_values("exit_date", ascending=False)[["ticker", "entry_date", "exit_date", "r", "process_grade", "outcome_grade", "quadrant", "spot",
                                                     "entry_v", "luck", "exit_v", "plan_r", "entry_eff", "capture", "hold", "risk_atr", "past_stop"]].copy()
    V[["entry_eff", "capture"]] = V[["entry_eff", "capture"]] * 100
    show_df(V, height=min(520, 40 + 35 * len(V)),
            column_config={"entry_date": st.column_config.DateColumn("in"), "exit_date": st.column_config.DateColumn("out"),
                           "r": P_("R", format="%+.2f"), "process_grade": st.column_config.TextColumn("process"),
                           "outcome_grade": st.column_config.TextColumn("outcome"), "spot": st.column_config.TextColumn("the spot", width="large"),
                           "entry_v": P_("entry", format="%+.2f"), "luck": P_("luck", format="%+.2f"), "exit_v": P_("exit", format="%+.2f"),
                           "plan_r": P_("the plan's R", format="%+.2f"), "entry_eff": P_("entry timing", format="%.0f%%"),
                           "capture": P_("capture", format="%.0f%%"), "hold": P_("sessions", format="%d"),
                           "risk_atr": P_("risk (ATR)", format="%.1f"), "past_stop": st.column_config.CheckboxColumn("ran past the stop")})
    with st.expander("How the scorecard works"):
        st.markdown(TC_GUIDE)
