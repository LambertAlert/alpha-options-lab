"""Stocks > Process plinko tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BLUE, C_GREEN, C_MUTED, C_RED, PK_DEFAULTS, PK_EPI, PK_KEYS, PK_MARK_COLORS, PK_MIN_DATES, PK_ROWS,
    _alt, _n, kpi_html, kpi_row, note, pk_build, pk_episodes, pk_flows, pk_funnel_chart, pk_name_chart, pk_name_graph,
    pk_name_rows, pk_paths, sec, show_chart, show_df, sim_plan_of, warnbox,
)


PK_Q = 0.10                                 # Benjamini-Hochberg q a path must clear to be called good


PK_GUIDE = """
**Where it comes from.** Baseball Savant's Pitcher Plinko draws every count as a node, how often pitches move from
one count to the next as the line's thickness, and each node's pitch mix as a ring. Here the counts are the stages of
your process, the pitches are name-days, and the ring is what a trade started there went on to do.

**1 · The funnel.** Every eligible name-day (price $10+, $10M+ a day traded) falls through four rows:
- *Trend:* Stage 2 is a close over a rising 150-day (the 30-week), with the 50-day over the 150-day. Stage 4 is a
  close under a falling 150-day. Anything else is Stage 1 or 3: basing or topping, no trend either way.
- *Leadership:* the RS rating (IBD-style, ranked across the list) is 80+, and it's a "leading group" when the name's
  group also ranks 80+. A name with under a year of history has no rating yet and gets its own node.
- *Location:* extended (3+ ATR over the 21-day) comes first; otherwise the 8-week pocket (−3% to +6% around a rising
  8-week EMA); otherwise within 1 ATR of a rising 10- or 21-day EMA; otherwise above the 21-day (1-3 ATR over it:
  stretched but not yet extended) or below it (under the averages).
- *Trigger:* a pocket pivot that day; otherwise a Setup-ledger signal (once the ledger is built); otherwise a
  30-minute trigger (once the 30-min study has run); otherwise none.

The outcome row is a Luk-style trade from that day. In at the next open, with the stop at the day's low (0.5-3 ATR).
Cut at day 1's close if it's under the entry. Otherwise the Simulation's exit plan (trim, breakeven, trail), 60
sessions at most. "Ran 2R+" made 2R or more; "held" survived day 1 and made less; "cut day 1" was stopped or cut on
the first day.

A day with no trigger is still a trade here: it is the baseline, "bought the next open for no reason", that a
trigger has to beat.

**The picture follows the data.** A node no name-day ever reached is left out (a trigger whose source isn't built,
for one), lines are as thick as their share of the names, and the colour scale spans the E[R] the moves really had.

**Today vs history.** Line thickness is the number of name-days on that move: today's names in Today, two years of
them in History. A node's ring and E[R] always come from history, so in Today you see where names sit and what those
spots have paid.

**Best paths.** A path is one full route through the four rows. It is scored on arrivals: one trade per name each time
it lands on the route, so a name that sits there for a month counts once. Absolute E[R] is the average of the dates'
averages; t and q are on the excess over every eligible arrival that same day, so market drift alone cannot clear the
bar. A path needs 60+ dates to be ranked (under 0.10 is the bar). Node rings and E[R] also score arrivals into that
node; sit-day counts only set line thickness.

**2 · One name.** That name's days, grouped into episodes:
- broken: under the 50-day;
- at support: in the pocket, or at the 10- or 21-day;
- in between: off the averages, with no new high;
- breakout: a new 20-day closing high;
- extended.

Moves to the right are drawn above the line, moves back below it. Thickness is how often the move happened. Each ring
is what a trade on the first day of that state did. The table under it reads the current state: what usually comes
next, and how long the state usually lasts.

**Caveats.** History is your list as it is today (survivorship). States overlap by priority (extended, then pocket
before the 10/21-day). Lean on the best-path table's q (excess vs the same-date baseline).
"""


def render_pk(cfg, ab, bars: Dict[str, pd.DataFrame]) -> None:
    ss = st.session_state
    for k_, v_ in PK_DEFAULTS.items():
        ss.setdefault(k_, v_)
    P_ = st.column_config.NumberColumn
    sec("Process plinko: how names fall through your process, and where the good ones land")
    if ab is None:
        warnbox("Process plinko: load a universe first.")
        return
    P = ab["P"]
    c = st.columns([1.0, 1.6, 1.0, 1.4])
    c[0].radio("History", [1, 2, 3], key="pkx_years", horizontal=True, format_func=lambda y: f"{y}y")
    c[1].radio("Lines show", ["today", "history"], key="pkx_mode", horizontal=True,
               format_func={"today": "Today's names", "history": "History"}.get)
    c[2].number_input("Best paths: min trades", 10, 500, step=10, key="pkx_min_n")
    go = c[3].button("Build the plinko", key="pkx_go", type="primary")
    sig = (ab["asof"], P["close"].shape, int(ss["pkx_years"]), repr(sorted(sim_plan_of(ss).items())),
           bool(ss.get("lg_res")), bool(ss.get("_pv_res")))
    if go:
        with st.spinner("States, outcomes and flows"):
            pk_build(cfg, ab, ss)
    rec = ss.get("_pk")
    if not rec:
        note("Builds every name-day's place in the funnel over the history you pick and the trade each one would have "
             "been; a minute or two on 435 names. Build the Setup ledger and run the 30-min study first to add their "
             "triggers.")
        with st.expander("How the plinko works"):
            st.markdown(PK_GUIDE)
        return
    if rec["sig"] != sig:
        note("The universe, history, plan or the ledger/30-min builds changed since this was built; build again to match.")
    for n_ in rec["notes"]:
        note(n_ + ".")
    S, H = rec["S"], rec["H"]
    sec("1 · The funnel")
    last_days = S["elig"].index[-60:]
    if ss.get("pkx_day") not in list(last_days):
        ss["pkx_day"] = last_days[-1]
    day = st.select_slider("Replay a session", options=list(last_days), key="pkx_day",
                           format_func=lambda d: pd.Timestamp(d).strftime("%b %d"))
    F = pk_flows(S, None, pd.DatetimeIndex([day])) if ss["pkx_mode"] == "today" else H
    n_names = int((S["trend"].loc[day] != "").sum())
    mn_ = int(ss["pkx_min_n"])                              # scored here, so the minimum applies without a rebuild
    pbn = rec.setdefault("paths_by_n", {})
    if mn_ not in pbn:
        pbn[mn_] = pk_paths(H["D"], min_n=mn_)
    if "paths_all" not in rec:
        rec["paths_all"] = pk_paths(H["D"], min_n=1, min_dates=1)
    paths = pbn[mn_]
    kp = [kpi_html("Names in the funnel", n_names, f"on {pd.Timestamp(day):%b %d}"),
          kpi_html("Name-days in history", f"{len(H['D']):,}", f"{int((H['D']['out'] != '').sum()):,} with a finished trade")]
    if len(paths):
        b0 = paths.iloc[0]
        xs0 = _n(b0.get("er_xs"), b0["er_date"])
        kp.append(kpi_html("Best path", f"{b0['er_date']:+.2f}R", " → ".join(dict(PK_ROWS[i][2])[b0[r_]] for i, r_ in
                                                                         enumerate(("trend", "lead", "loc", "trig")))
                           + f"; vs baseline {xs0:+.2f}R, t {b0['t']:+.1f}, q {_n(b0.get('q'), np.nan):.2f}, {int(b0['trades'])} trades",
                           "good" if _n(b0.get("q"), 1.0) <= PK_Q and xs0 > 0 else ""))
    kpi_row(kp)
    names_all = sorted(c_ for c_ in S["trend"].columns if (S["trend"][c_] != "").any())
    if names_all and ss.get("pkx_name") not in names_all:   # section 3's name: the first on a top-3 path today
        best_now = []
        if len(paths):
            now0 = pk_flows(S, None, pd.DatetimeIndex([day]))["D"]
            best_now = list(now0.merge(paths.head(3)[list(PK_KEYS)], on=list(PK_KEYS))["ticker"])
        ss["pkx_name"] = best_now[0] if best_now else names_all[0]
    if "pkx_mark" not in ss:
        ss["pkx_mark"] = [ss["pkx_name"]] if ss.get("pkx_name") in names_all else []
    ss["pkx_mark"] = [t_ for t_ in ss["pkx_mark"] if t_ in names_all][:len(PK_MARK_COLORS)]
    mk = st.multiselect("Show where these names sit", names_all, key="pkx_mark", max_selections=len(PK_MARK_COLORS),
                        help="Each name's nodes on the chosen session are circled and its route traced in its own colour.")
    marks = [(t_, {r_: S[r_].at[day, t_] for r_ in PK_KEYS}) for t_ in mk if S["trend"].at[day, t_] != ""]
    hl = ({r_: paths.iloc[0][r_] for r_ in PK_KEYS} if len(paths) else None)
    show_chart(_alt(pk_funnel_chart(F, H, f"{'Today' if ss['pkx_mode'] == 'today' else 'History'}: line = name-days on the move · "
                                           f"ring = what trades from there did · dashed = the best path"
                                           + (" · coloured = your names" if marks else ""), hl=hl, marks=marks), 150 * len(H["seq"])))
    if mk:
        NR = pk_name_rows(S, H, paths, day, mk, rec["paths_all"])
        show_df(NR, column_config={"route": st.column_config.TextColumn("where it sits", width="large"),
                                   "state": st.column_config.TextColumn("episode"), "trades": P_("route's past arrivals", format="%d"),
                                   "er": P_("E[R]", format="%+.2f"), "er_xs": P_("vs baseline", format="%+.2f"),
                                   "p_run": P_("ran 2R+", format="%.0f%%"),
                                   "p_cut": P_("cut day 1", format="%.0f%%"), "rank": st.column_config.TextColumn("best-path rank")})
    sec("2 · The best paths, and the names on them now")
    if len(paths):
        now = pk_flows(S, None, pd.DatetimeIndex([day]))["D"]
        key_cols = ["trend", "lead", "loc", "trig"]
        lab = {r_: dict(PK_ROWS[i][2]) for i, r_ in enumerate(key_cols)}
        PT = paths.head(12).copy()
        PT["path"] = PT.apply(lambda r: " → ".join(lab[k][r[k]] for k in key_cols), axis=1)
        PT["names_now"] = PT.apply(lambda r: ", ".join(now[(now[key_cols] == r[key_cols].to_numpy()).all(axis=1)]["ticker"].head(12)), axis=1)
        PT[["p_run", "p_held", "p_cut"]] = PT[["p_run", "p_held", "p_cut"]] * 100
        show_cols = ["path", "trades", "dates", "er_date", "er_xs", "t", "q", "p_run", "p_held", "p_cut", "names_now"]
        show_df(PT[[c for c in show_cols if c in PT.columns]], height=min(480, 40 + 35 * len(PT)),
                column_config={"path": st.column_config.TextColumn("path", width="large"), "er_date": P_("E[R]", format="%+.2f"),
                               "er_xs": P_("vs same-date baseline", format="%+.2f"),
                               "trades": P_("arrivals", format="%d"), "t": P_("t (excess)", format="%+.1f"), "q": P_("q", format="%.2f"), "p_run": P_("ran 2R+", format="%.0f%%"), "p_held": P_("held", format="%.0f%%"),
                               "p_cut": P_("cut day 1", format="%.0f%%"), "names_now": st.column_config.TextColumn("on it now", width="large")})
        note(f"Paths with {mn_}+ arrivals on {PK_MIN_DATES}+ dates, best excess vs the same-date baseline first. One trade "
             "per name each time it lands on the path. t and q are on that excess so shared drift alone cannot clear the "
             f"bar; under {PK_Q:.2f} is the bar, and none clearing it means no path is proven.")
    else:
        note(f"No path has {mn_}+ arrivals on {PK_MIN_DATES}+ dates yet: lower the minimum or lengthen the history.")
    with st.expander("Look inside one node"):
        opts = [f"{r_}|{cde}" for r_, _, labs in PK_ROWS[:4] for cde in labs]
        lab_all = {f"{r_}|{cde}": f"{rl}: {l_}" for r_, rl, labs in PK_ROWS[:4] for cde, l_ in labs.items()}
        nk = st.selectbox("Node", opts, key="pkx_node", format_func=lambda k_: lab_all.get(k_, k_))
        r_, cde = nk.split("|")
        now = pk_flows(S, None, pd.DatetimeIndex([day]))["D"]
        sel = now[now[r_] == cde].copy()
        if len(sel):
            for k in ("trend", "lead", "loc", "trig"):
                sel[k] = sel[k].map(dict(next(x[2] for x in PK_ROWS if x[0] == k)))
            sel["rs"] = S["rs"].loc[day].reindex(sel["ticker"]).to_numpy()
            sel["atr_21"] = S["d21"].loc[day].reindex(sel["ticker"]).to_numpy()
            show_df(sel[["ticker", "trend", "lead", "loc", "trig", "rs", "atr_21"]].sort_values("rs", ascending=False),
                    height=min(420, 40 + 35 * len(sel)), column_config={"rs": P_("RS", format="%.0f"),
                                                                         "atr_21": P_("vs 21-day (ATR)", format="%+.1f")})
        else:
            note("No name in this node on that session.")
    sec("3 · One name's plinko")
    names = sorted(c_ for c_ in S["epi"].columns if (S["epi"][c_] != "").any())
    if names:
        if ss.get("pkx_name") not in names:
            ss["pkx_name"] = names[0]
        t = st.selectbox("Name", names, key="pkx_name")
        days = rec["days"]
        epi = S["epi"][t]
        Rr = pd.Series(rec["O"]["r"][:, list(S["epi"].columns).index(t)], index=S["epi"].index)
        Cd = pd.Series(rec["O"]["code"][:, list(S["epi"].columns).index(t)], index=S["epi"].index)
        E = pk_episodes(epi.loc[days[0]:], Rr, Cd)
        G = pk_name_graph(E)
        cur = epi.loc[:day].replace("", np.nan).dropna()
        cur_s = cur.iloc[-1] if len(cur) else ""
        show_chart(_alt(pk_name_chart(G, cur_s, t), 400))
        if cur_s:
            nx = G["edges"][G["edges"]["state"] == cur_s].sort_values("n", ascending=False)
            run_len = int((epi.loc[:day].iloc[::-1] == cur_s).cumprod().sum())
            ni = G["nodes"].set_index("state")
            med = float(ni["days_med"].get(cur_s, np.nan)) if len(ni) else np.nan
            kpi_row([kpi_html("Now", PK_EPI[cur_s].split(" (")[0], f"{run_len} sessions in; usually {med:.0f}" if np.isfinite(med) else ""),
                     kpi_html("Usually next", PK_EPI[nx.iloc[0]["next"]].split(" (")[0] if len(nx) else "n/a",
                              f"{nx.iloc[0]['share']:.0%} of {int(nx['n'].sum())} moves" if len(nx) else ""),
                     kpi_html("Trades on entering it", f"{float(ni['er'].get(cur_s, np.nan)):+.2f}R" if len(ni) and np.isfinite(ni['er'].get(cur_s, np.nan)) else "n/a",
                              f"{int(ni['trades'].get(cur_s, 0))} trades; ran 2R+ {float(ni['p_run'].get(cur_s, np.nan)):.0%}"
                              if len(ni) and ni["trades"].get(cur_s, 0) else "")])
            if len(nx):
                show_df(nx.assign(next=nx["next"].map(PK_EPI), share=nx["share"] * 100)[["next", "n", "share"]],
                        column_config={"next": st.column_config.TextColumn("next state", width="large"), "n": P_("times", format="%d"),
                                       "share": P_("share", format="%.0f%%")})
        strip = pd.DataFrame({"date": epi.index[-120:], "state": epi.iloc[-120:].map(lambda s_: PK_EPI.get(s_, "not eligible").split(" (")[0])})
        st_dom = [PK_EPI[k].split(" (")[0] for k in PK_EPI] + ["not eligible"]
        show_chart(_alt(alt.Chart(strip).mark_rect().encode(
            x=alt.X("date:T", title=None), color=alt.Color("state:N", scale=alt.Scale(domain=st_dom, range=[C_RED, C_BLUE, C_MUTED, C_GREEN, C_ACCENT, "#2a2a33"]),
                                                          legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("date:T"), "state"]).properties(title=f"{t}: its state, last 120 sessions"), 70))
    with st.expander("How the plinko works"):
        st.markdown(PK_GUIDE)
