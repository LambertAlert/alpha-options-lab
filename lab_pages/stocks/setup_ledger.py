"""Stocks > Setup ledger tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED, LG_DEFAULTS, LG_EXIT_SEED, LG_FAMILIES, LG_SETUPS,
    LG_SPLITS, LG_STOP_LABEL, LG_TL_SEED, LG_UNI_LABEL, LG_VERDICT_COLOR, MC_SETTINGS, MC_SETTING_LABEL, _alt, _esc,
    _lg_market_ok, _n, edge_ratio_curve, exc_scale_out, exc_stop_curve, exc_summary, exc_target_curve, kpi_html,
    kpi_row, lg_build_store, lg_entry_timing, lg_nw, lg_rules_txt, lg_score, lg_state_params, md, memo, note, pct,
    sec, show_chart, show_df, warnbox,
)


LG_VERDICTS = ["PROVEN", "PROMISING", "NOISE", "NEGATIVE", "THIN", "BASELINE"]


LG_TL_MODES = {"off": "Off", "all": "Same for every setup", "family": "Per family"}


LG_EXIT_MODES = {"target": "Fixed target", "trail": "Trailing stop, no target", "family": "Per family"}


LG_TRAIL_KINDS = {"chandelier": "Chandelier: high - k ATR", "atr_close": "Top close - k ATR",
                  "ma": "Close under an MA"}


SPREAD_METHODS = {"ar": "Abdi-Ranaldo (close vs mid-range)", "cs": "Corwin-Schultz (two-day high-low)",
                  "avg": "Average of the two"}


LG_COST_MODES = {"flat": "Flat bp per side", "spread": "Half the estimated spread + flat bp, per side"}


LG_COLS = {"verdict": "Verdict", "family": "Family", "setup": "Setup", "split": "Split", "events": "Trades", "dates": "Dates",
           "fill": "Fill", "hit": "Target hit", "stop_rate": "Stopped", "trail_rate": "Trailed out", "open_rate": "Still open",
           "er_date": "E[R]", "t_r": "t (R)",
           "er_vs_base": "E[R] vs baseline", "xs": "Edge vs uptrend", "t_xs": "t (edge)", "q": "q",
           "psr": "P(Sharpe > 0)", "dsr": "Deflated Sharpe", "xs_disc": "Edge, discovery",
           "xs_hold": "Edge, holdout", "t_hold": "t (holdout)", "tail5": "Top 5% of trades / net R", "hold_med": "Median hold",
           "capped": "Stop capped", "why": "Why"}


def _lg_ci_chart(sb: pd.DataFrame, val: str, se: str, title: str, fmt: str, rule: Optional[float] = None,
                 by_split: bool = False):
    d = sb.dropna(subset=[val]).copy()
    if d.empty:
        return None
    d["lo"] = d[val] - 1.96 * d[se].fillna(0)
    d["hi"] = d[val] + 1.96 * d[se].fillna(0)
    order = list(d[d["split"] == "all"].sort_values(val, ascending=False)["setup"]) if (d["split"] == "all").any() else None
    order = order or list(d.sort_values(val, ascending=False)["setup"].unique())
    dom = [v for v in LG_VERDICTS if v in set(d["verdict"])]
    y = alt.Y("setup:N", sort=order, title=None, axis=alt.Axis(labelLimit=280, labelOverlap=False))
    enc = {"yOffset": alt.YOffset("split:N")} if by_split else {}
    known = {"Bull": C_GREEN, "Correction": C_ACCENT, "Bear": C_RED, "Rebound": C_BLUE, "above 200-day": C_GREEN,
             "below 200-day": C_RED, "STEADY": C_GREEN, "WOI": C_ACCENT, "CRISIS": C_RED, "INFLATION": C_BLUE,
             "MIXED": C_MUTED, "n/a": "#4a4a5a"}
    spare = iter([C_BLUE, C_GREEN, C_ACCENT, C_RED, "#c084fc", "#2dd4bf", C_ACCENT2, C_MUTED, "#f0abfc", "#7aa2f7"])
    sdom = sorted(d["split"].unique())
    srng = [known.get(s_) or next(spare, C_MUTED) for s_ in sdom]
    col = (alt.Color("split:N", scale=alt.Scale(domain=sdom, range=srng), legend=alt.Legend(orient="top", title=None))
           if by_split else
           alt.Color("verdict:N", scale=alt.Scale(domain=dom, range=[LG_VERDICT_COLOR[v] for v in dom]),
                     legend=alt.Legend(orient="top", title=None)))
    tip = ["setup", "split", "verdict", "events", alt.Tooltip(f"{val}:Q", format=fmt), alt.Tooltip("lo:Q", format=fmt),
           alt.Tooltip("hi:Q", format=fmt)]
    bars_ = alt.Chart(d).mark_rule(strokeWidth=2, opacity=0.7).encode(
        y=y, x=alt.X("lo:Q", title=None, axis=alt.Axis(format=fmt.replace("+", ""))), x2="hi:Q", color=col, tooltip=tip, **enc)
    pts = alt.Chart(d).mark_point(filled=True, size=70, opacity=1).encode(
        y=y, x=f"{val}:Q", color=col, tooltip=tip, **enc)
    layers = [bars_, pts, alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=C_MUTED).encode(x="x:Q")]
    if rule is not None and np.isfinite(rule):
        layers.append(alt.Chart(pd.DataFrame({"x": [rule]})).mark_rule(color=C_BLUE, strokeDash=[4, 3]).encode(x="x:Q"))
    step = 11 if by_split else 24                           # with yOffset the step sizes each sub-row
    return _alt(alt.layer(*layers).properties(title=title), alt.Step(step))


def _lg_scoreboard_df(sb: pd.DataFrame, show_splits: bool) -> pd.DataFrame:
    d = sb if show_splits else sb[sb["split"] == "all"]
    if show_splits:                                         # group each setup's rows: "all" first, then its splits
        d = d.assign(_s=d["setup_id"].map({s: i for i, s in enumerate(LG_SETUPS)}), _a=(d["split"] != "all").astype(int))
        d = d.sort_values(["_s", "_a", "split"])
    else:
        d = d.assign(_v=d["verdict"].map({v: i for i, v in enumerate(LG_VERDICTS)}))
        d = d.sort_values(["_v", "t_xs"], ascending=[True, False], na_position="last")
    keep = [c for c in LG_COLS if c in d.columns and (show_splits or c != "split")]
    return d[keep].rename(columns=LG_COLS)


def lg_overlap(ev: pd.DataFrame, sid: str, win: int = 3) -> pd.DataFrame:
    """For one setup's trades: the share where each other setup also fired on the same name within +/- win sessions.
    High overlap means the setup mostly re-labels trades another one already takes."""
    keep = ev["setup"] != "base:uptrend"
    b = ev.loc[(ev["setup"] == sid) & (ev["status"] == 0), ["ticker", "i"]].reset_index(drop=True)
    if b.empty:
        return pd.DataFrame(columns=["setup", "share"])
    b["k"] = np.arange(len(b))
    rows = []
    for s2, g in ev.loc[keep & (ev["setup"] != sid), ["setup", "ticker", "i"]].groupby("setup", sort=False):
        mm = b.merge(g[["ticker", "i"]], on="ticker", suffixes=("", "_o"))
        n_hit = mm.loc[(mm["i_o"] - mm["i"]).abs() <= win, "k"].nunique()
        rows.append({"setup": LG_SETUPS.get(str(s2), ("", str(s2)))[1], "share": n_hit / len(b)})
    return pd.DataFrame(rows).sort_values("share", ascending=False)


def _lg_drill(run: Dict[str, Any], sb: pd.DataFrame, cutoff: Optional[pd.Timestamp], ukey: str,
              P: Optional[Dict[str, pd.DataFrame]] = None) -> None:
    ev = run["ev"]
    allr = sb[sb["split"] == "all"]
    if allr.empty:
        return
    opts = list(allr["setup_id"])
    sid = st.selectbox("Look inside one setup", opts, key=f"lg_drill_{ukey}", format_func=lambda s: LG_SETUPS[s][1])
    r = allr[allr["setup_id"] == sid].iloc[0]
    g = ev[(ev["setup"] == sid) & (ev["status"] == 0)].copy()
    if g.empty:
        note("No completed trades for this setup.")
        return
    fam, lab, stop_kind = LG_SETUPS[sid]
    md(f"<div class='note' style='color:var(--text)'>{_esc(lab)} ({_esc(fam)}): stop under the {_esc(LG_STOP_LABEL[stop_kind])}. "
       f"{_esc(r['why'])}</div>")
    gone_n = int(g["gone"].sum()) if "gone" in g else 0
    kp = [kpi_html("Trades", f"{len(g):,}", f"{int(_n(r.get('dates'), 0))} signal dates; fill {pct(r.get('fill'))}"),
          kpi_html("E[R] after costs", f"{_n(r.get('er_date'), np.nan):+.2f}", f"t {_n(r.get('t_r'), np.nan):+.1f} (per-date, Newey-West)",
                   "good" if _n(r.get("er_date")) > 0 else "bad"),
          kpi_html("Target / stop / trail / time", f"{pct(r.get('hit'))} / {pct(r.get('stop_rate'))} / "
                   f"{pct(r.get('trail_rate'))} / {pct(r.get('time_rate'))}",
                   f"median hold {int(_n(r.get('hold_med'), 0))} sessions; {pct(r.get('open_rate'))} still open"),
          kpi_html("Edge vs uptrend names", pct(r.get("xs"), 2), f"holdout {pct(r.get('xs_hold'), 2)}",
                   "good" if _n(r.get("xs")) > 0 else "bad"),
          kpi_html("Top 5% of trades", "n/a" if not np.isfinite(_n(r.get("tail5"), np.nan)) else f"{_n(r.get('tail5')):.0%}",
                   "share of the net R", "warn" if _n(r.get("tail5"), 0) > 1 else ""),
          kpi_html("Trades in names later delisted", f"{gone_n:,}",
                   f"E[R] {g.loc[g['gone'], 'r'].mean():+.2f}" if gone_n else "none in this universe", "warn" if gone_n else "")]
    kpi_row(kp)
    c1, c2 = st.columns(2)
    with c1:
        h = g.assign(R=g["r"].clip(-3, 6))
        ch = alt.Chart(h, title="R multiple per trade (clipped at -3 and +6)").mark_bar(color=C_ACCENT, opacity=0.85).encode(
            x=alt.X("R:Q", bin=alt.Bin(step=0.25), title=None), y=alt.Y("count():Q", title=None),
            tooltip=[alt.Tooltip("count():Q", title="trades")])
        show_chart(_alt(ch, 240))
    with c2:
        dm = g.groupby("date")["r"].mean().sort_index()
        cum = pd.DataFrame({"date": dm.index, "cum": dm.cumsum().to_numpy()})
        layers = [alt.Chart(cum).mark_line(color=C_ACCENT, strokeWidth=1.6).encode(
            x=alt.X("date:T", title=None), y=alt.Y("cum:Q", title=None), tooltip=["date:T", alt.Tooltip("cum:Q", format="+.1f")])]
        if cutoff is not None:
            layers.append(alt.Chart(pd.DataFrame({"date": [cutoff]})).mark_rule(color=C_BLUE, strokeDash=[4, 3]).encode(x="date:T"))
        show_chart(_alt(alt.layer(*layers).properties(
            title="Running sum of each date's average R (holdout starts at the dashed line)"), 240))
    yr = g.assign(year=g["date"].dt.year).groupby("year").agg(trades=("r", "size"), er=("r", "mean"),
                                                             hit=("outcome", lambda x: float((x == 0).mean())),
                                                             edge=("xs", "mean"), med_ret=("ret", "median")).reset_index()
    P_ = st.column_config.NumberColumn
    c3, c4 = st.columns([2, 3])
    with c3:
        show_df(yr, column_config={"er": P_("E[R]", format="%+.2f"), "hit": P_("target hit", format="percent"),
                                   "edge": P_("edge", format="percent"), "med_ret": P_("median return", format="percent")})
    with c4:
        last = g.sort_values("date", ascending=False).head(60)
        show_df(last[["date", "ticker", "entry", "stop", "target", "exit_px", "outcome_txt", "r", "hold", "xs"]]
                .assign(date=lambda x: x["date"].dt.date), height=300,
                column_config={"entry": P_(format="%.2f"), "stop": P_(format="%.2f"), "target": P_(format="%.2f"),
                               "exit_px": P_("exit", format="%.2f"), "outcome_txt": "outcome", "r": P_("R", format="%+.2f"),
                               "xs": P_("edge", format="percent")})
    ov = memo(("lg_overlap", run.get("rid"), sid), lambda: lg_overlap(ev, sid))
    if len(ov):
        top = ov.head(10)
        ch = alt.Chart(top, title=f"Other setups that fired on the same name within 3 sessions of a {lab} trade").mark_bar(
            color=C_BLUE, opacity=0.85).encode(
            y=alt.Y("setup:N", sort=list(top["setup"]), title=None, axis=alt.Axis(labelLimit=300, labelOverlap=False)),
            x=alt.X("share:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=["setup", alt.Tooltip("share:Q", format=".0%")])
        show_chart(_alt(ch, alt.Step(22)))
        note("A setup that complements the others shows low bars here: its trades are ones the other setups don't "
             "already take. Above about 60% it is mostly a re-label, and its edge should be judged together with the "
             "setup it overlaps.")
    st.download_button(f"Download the {len(g):,} trades for this setup (CSV)",
                       g.drop(columns=["i"], errors="ignore").to_csv(index=False).encode(),
                       file_name=f"ledger_{sid.replace(':', '_')}_{ukey}.csv", mime="text/csv", key=f"lg_dl_ev_{ukey}")
    _lg_excursions(run, g, lab, ukey, sid, P)


def _lg_excursions(run: Dict[str, Any], g: pd.DataFrame, lab: str, ukey: str, sid: str,
                   P: Optional[Dict[str, pd.DataFrame]]) -> None:
    """Inside one setup: MAE / MFE of winners and losers, what a tighter stop, a fixed target or a scale-out would
    have done to these same trades, and Faith's edge ratio by days held."""
    g = g[np.isfinite(g["mae_r"]) & np.isfinite(g["mfe_r"]) & np.isfinite(g["r"])]
    sec(f"Excursions: how far {lab} trades went against you and for you")
    if len(g) < 30:
        note("Excursions need at least 30 completed trades for this setup.")
        return
    xs_ = exc_summary(g)
    P_ = st.column_config.NumberColumn
    kpi_row([kpi_html("Winners' worst dip, median", f"{xs_['win_mae_med']:+.2f}R",
                      f"90% of winners stayed above {xs_['win_mae_p90']:+.2f}R", "info"),
             kpi_html("Losers that were up 1R first", pct(xs_["loss_mfe_ge1"]),
                      f"median loser ran {xs_['loss_mfe_med']:+.2f}R before turning", "warn" if _n(xs_["loss_mfe_ge1"]) > 0.25 else ""),
             kpi_html("Run-up (MFE), all trades", f"{xs_['mfe_p50']:+.2f}R median",
                      f"75th {xs_['mfe_p75']:+.2f}R · 90th {xs_['mfe_p90']:+.2f}R"),
             kpi_html("Winners keep of their run-up", pct(xs_["capture"]), "average R banked / average MFE, winners")])
    c1, c2 = st.columns(2)
    with c1:
        d = g.assign(result=np.where(g["r"] > 0, "winner", "loser"), R=g["r"].clip(-3, 8),
                     MAE=g["mae_r"].clip(-1.5, 0.5))
        if len(d) > 4000:
            d = d.sample(4000, random_state=3)
        pts = alt.Chart(d).mark_circle(size=14, opacity=0.45).encode(
            x=alt.X("MAE:Q", title="Worst point during the trade (MAE, R)"),
            y=alt.Y("R:Q", title="Final R (clipped at -3 and +8)"),
            color=alt.Color("result:N", scale=alt.Scale(domain=["winner", "loser"], range=[C_GREEN, C_RED]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["ticker", alt.Tooltip("date:T"), alt.Tooltip("mae_r:Q", format="+.2f", title="MAE"),
                     alt.Tooltip("r:Q", format="+.2f", title="R")])
        rule = alt.Chart(pd.DataFrame({"x": [xs_["win_mae_p90"]]})).mark_rule(color=C_ACCENT, strokeDash=[4, 3]).encode(x="x:Q")
        show_chart(_alt(alt.layer(pts, rule).properties(
            title="Sweeney's MAE plot (dashed: 90% of winners stayed right of it)"), 300))
    with c2:
        d = g.assign(result=np.where(g["r"] > 0, "winner", "loser"), MFE=g["mfe_r"].clip(0, 8))
        show_chart(_alt(alt.Chart(d).mark_bar(opacity=0.7).encode(
            x=alt.X("MFE:Q", bin=alt.Bin(step=0.25), title="Best point during the trade (MFE, R; clipped at 8)"),
            y=alt.Y("count():Q", title=None, stack=True),
            color=alt.Color("result:N", scale=alt.Scale(domain=["winner", "loser"], range=[C_GREEN, C_RED]),
                            legend=alt.Legend(orient="top", title=None))).properties(
            title="Run-up before the exit (red past 1R: profit given back)"), 300))
    ks_s = [round(x, 2) for x in np.arange(0.3, 1.01, 0.1)]
    ks_t = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]
    sc_ = exc_stop_curve(g, ks_s)
    tc_ = exc_target_curve(g, ks_t)
    so_ = exc_scale_out(g, [0.5, 1, 1.5, 2, 3, 4])
    base_er = float(g["r"].mean())
    c3, c4, c5 = st.columns([5, 3, 4])
    with c3:
        st.markdown("**A tighter stop** (fraction of today's stop distance)")
        show_df(sc_, column_config={"stop_r": P_("stop at -R", format="%.1f"), "er": P_("E[R]", format="%+.2f"),
                                    "er_risk": P_("E[R] per new risk", format="%+.2f",
                                                  help="E[R] divided by the new stop distance: what each trade earns "
                                                       "per unit risked when you size to the same dollar loss."),
                                    "win": P_("win rate", format="percent"), "stopped": P_("stopped", format="percent"),
                                    "winners_lost": P_("winners cut short", format="percent")})
    with c4:
        st.markdown("**A fixed target**")
        show_df(tc_, column_config={"target_r": P_("target R", format="%.1f"), "er": P_("E[R]", format="%+.2f"),
                                    "p_reach": P_("reached", format="percent"), "win": P_("win rate", format="percent")})
    with c5:
        st.markdown("**Sell half at a level**, hold the rest")
        show_df(so_, column_config={"scale_r": P_("sell half at R", format="%.1f"), "er": P_("E[R]", format="%+.2f"),
                                    "p_reach": P_("reached", format="percent"), "sd": P_("s.d. of R", format="%.2f"),
                                    "p10": P_("10th pct R", format="%+.2f"), "worst": P_("worst R", format="%+.2f")})
    sc_t = sc_[sc_["stop_r"] < 0.999]                  # 1.0 is today's stop: the reference row
    best_s = sc_t.loc[sc_t["er_risk"].idxmax()] if len(sc_t) else None
    best_t = tc_.loc[tc_["er"].idxmax()] if len(tc_) else None
    best_o = so_.loc[so_["er"].idxmax()] if len(so_) else None
    bits = [f"As traded: E[R] {base_er:+.2f}."]
    if best_s is not None:
        bits.append(f"Best tighter stop {best_s['stop_r']:.1f}R: E[R] {best_s['er']:+.2f} of today's risk, "
                    f"{best_s['er_risk']:+.2f} per unit of the new risk, cutting {pct(best_s['winners_lost'])} of winners short.")
    if best_t is not None:
        bits.append(f"Best fixed target {best_t['target_r']:g}R: E[R] {best_t['er']:+.2f}.")
    if best_o is not None:
        bits.append(f"Best half-off level {best_o['scale_r']:g}R: E[R] {best_o['er']:+.2f} with a 10th-percentile trade of {best_o['p10']:+.2f}R.")
    note(" ".join(bits) + " These replay the same trades with a different exit, read from each trade's own MAE and MFE, so "
         "they can only test exits inside what happened: a tighter stop (a gap through it would cost a little more) or "
         "an earlier exit. A wider stop or a later target needs the ledger rebuilt with those rules. Picking the best "
         "row here is another search: treat a gain of a few hundredths of an R as noise.")
    if P is None:
        note("The edge ratio by day reads the price path, which is kept for your list only. Switch the ledger view to "
             "your list to see it.")
        return
    er_ = memo(("lg_edge_ratio", run.get("rid"), sid), lambda: edge_ratio_curve(P, g))
    if len(er_):
        long = er_.melt("day", value_vars=["mfe_atr", "mae_atr"], var_name="what", value_name="atr")
        long["what"] = long["what"].map({"mfe_atr": "average run-up (MFE)", "mae_atr": "average drawdown (MAE)"})
        c6, c7 = st.columns(2)
        with c6:
            line_ = alt.Chart(er_).mark_line(color=C_ACCENT, strokeWidth=2,
                                             point=alt.OverlayMarkDef(color=C_ACCENT, size=22)).encode(
                x=alt.X("day:Q", title="Sessions after the signal"), y=alt.Y("edge_ratio:Q", title="Edge ratio (MFE / MAE)"),
                tooltip=["day", alt.Tooltip("edge_ratio:Q", format=".2f"), "n"])
            one_ = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color=C_MUTED, strokeDash=[4, 3]).encode(y="y:Q")
            show_chart(_alt(alt.layer(line_, one_).properties(
                title="Faith's edge ratio: above 1, the entry has moved more for you than against you"), 260))
        with c7:
            show_chart(_alt(alt.Chart(long).mark_line(strokeWidth=2).encode(
                x=alt.X("day:Q", title="Sessions after the signal"), y=alt.Y("atr:Q", title="ATRs at the signal"),
                color=alt.Color("what:N", scale=alt.Scale(domain=["average run-up (MFE)", "average drawdown (MAE)"],
                                                          range=[C_GREEN, C_RED]),
                                legend=alt.Legend(orient="top", title=None, labelLimit=240)),
                tooltip=["day", "what", alt.Tooltip("atr:Q", format=".2f")]).properties(
                title="Average best and worst point so far, every trade held to that day"), 260))
        pk = er_.loc[er_["edge_ratio"].idxmax()]
        note(f"The edge ratio peaks at {pk['edge_ratio']:.2f} after {int(pk['day'])} sessions. It ignores the exit rule: "
             "every trade is followed for the full window from its entry, so it shows how long the entry itself keeps "
             "paying, which is a guide to the holding period (Faith, Way of the Turtle).")


def _lg_compare(runs: Dict[str, Any], scores: Dict[str, Tuple[pd.DataFrame, Any]]) -> None:
    a = scores["list"][0]
    b = scores["market"][0]
    if a.empty or b.empty:
        return
    a, b = a[a["split"] == "all"].set_index("setup_id"), b[b["split"] == "all"].set_index("setup_id")
    ids = [s for s in LG_SETUPS if s in a.index and s in b.index]
    cmp_ = pd.DataFrame({"setup": [LG_SETUPS[s][1] for s in ids],
                         "list_er": a.loc[ids, "er_date"].to_numpy(), "market_er": b.loc[ids, "er_date"].to_numpy(),
                         "list_edge": a.loc[ids, "xs"].to_numpy(), "market_edge": b.loc[ids, "xs"].to_numpy(),
                         "list_verdict": a.loc[ids, "verdict"].to_numpy(), "market_verdict": b.loc[ids, "verdict"].to_numpy(),
                         "list_n": a.loc[ids, "events"].to_numpy(), "market_n": b.loc[ids, "events"].to_numpy()})
    cmp_["gap_er"] = cmp_["list_er"] - cmp_["market_er"]
    ev_m = runs["market"]["ev"]
    dm = ev_m[(ev_m["status"] == 0) & (ev_m["setup"] != "base:uptrend")]
    g_er = dm.loc[dm["gone"], "r"].mean() if dm["gone"].any() else np.nan
    s_er = dm.loc[~dm["gone"], "r"].mean()
    flips = int((cmp_["list_verdict"].isin(["PROVEN", "PROMISING"]) & ~cmp_["market_verdict"].isin(["PROVEN", "PROMISING"])).sum())
    kpi_row([kpi_html("Average E[R] gap (list - market)", f"{cmp_['gap_er'].mean():+.2f}",
                      "what today's list adds to every setup", "warn" if cmp_["gap_er"].mean() > 0 else ""),
             kpi_html("Setups that lose their verdict", flips, "PROVEN/PROMISING on the list, not on the market",
                      "bad" if flips else "good"),
             kpi_html("E[R] in names later delisted", "n/a" if not np.isfinite(g_er) else f"{g_er:+.2f}",
                      f"{int(dm['gone'].sum()):,} trades; survivors {s_er:+.2f}", "bad" if _n(g_er) < s_er else ""),
             kpi_html("Market universe", f"{runs['market']['n_names']:,} names", runs["market"].get("mlabel", ""))])
    long = pd.concat([cmp_[["setup", "list_er"]].rename(columns={"list_er": "er"}).assign(universe="Your list"),
                      cmp_[["setup", "market_er"]].rename(columns={"market_er": "er"}).assign(universe="Whole market")])
    order = list(cmp_.sort_values("gap_er", ascending=False)["setup"])
    rule = alt.Chart(cmp_).mark_rule(color=C_MUTED, strokeWidth=2).encode(
        y=alt.Y("setup:N", sort=order, title=None, axis=alt.Axis(labelLimit=280, labelOverlap=False)),
        x=alt.X("list_er:Q", title=None), x2="market_er:Q")
    pts = alt.Chart(long).mark_point(filled=True, size=80, opacity=1).encode(
        y=alt.Y("setup:N", sort=order), x="er:Q",
        color=alt.Color("universe:N", scale=alt.Scale(domain=["Your list", "Whole market"], range=[C_ACCENT, C_BLUE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["setup", "universe", alt.Tooltip("er:Q", format="+.2f")])
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=C_MUTED, strokeDash=[2, 2]).encode(x="x:Q")
    show_chart(_alt(alt.layer(rule, pts, zero).properties(
        title="E[R] per setup: your list vs the whole market (the gap is survivorship plus list selection)"), alt.Step(24)))
    P_ = st.column_config.NumberColumn
    show_df(cmp_.sort_values("gap_er", ascending=False), column_config={
        "list_er": P_("E[R] list", format="%+.2f"), "market_er": P_("E[R] market", format="%+.2f"),
        "gap_er": P_("gap", format="%+.2f"), "list_edge": P_("edge list", format="percent"),
        "market_edge": P_("edge market", format="percent"), "list_n": P_("trades list", format="%d"),
        "market_n": P_("trades market", format="%d")})
    note("Your list is today's names, picked partly because they went up: every setup looks better on it. The whole "
         "market keeps the names that failed and delisted. A setup worth trading should keep its verdict on the market "
         "universe. Daily bars stop at the last trade, so the loss on the delisting itself (Shumway 1997 put it near "
         "-30% for performance delistings) is missing: trades open at a delisting are closed at the last price, which "
         "still flatters the market numbers a little.")


LG_GUIDE = """
#### What the ledger does
Every time one of the long setups fires (first day, then a cooldown per name), the ledger takes the trade the way you
would: **entry** at the next open, or a **buy stop** above the signal-day high (filled at the open if it gaps over);
a **stop** under the setup's own level (wave low for MACD pullbacks and divergences, the pad for LaunchPads, the
weekly 8 EMA for the 8-week pocket, a 2-day or signal-day low for LBR, the gap day's low for the Gap family, the EP
day's low for the EP family, 2N or 3 ATR for the Trend family, the 10-day low otherwise), kept between
0.5 and 3 ATR; a **target** at a multiple of the risk; and, if you want one, a **time limit**. Whichever barrier comes
first ends the trade. Results are in **R** (profit divided by the risk you took) after round-trip costs.

The **exit** can be a fixed R target, a trailing stop with no target, or a choice per family. The trailing stop
starts at the setup's own stop and only ratchets up, from each close for the next session: the chandelier version
trails the highest high since entry by k ATR (LeBeau uses 3; the all-time-high study used 10), the close version
trails the highest close, and the moving-average version exits on a close under the chosen average. Results stay in R
of the initial risk, so a trailed winner can be worth 5R or 20R instead of being capped at the target. Outcomes read
target, stop (the initial one), trailing exit (a stop that had moved up, or the average), time, or open.

The time limit is optional and can differ by family. Off, a trade runs until its exit rule closes it. Per family, each family gets its own limit: short
swing setups can keep 10 sessions while breakouts and trend entries run free. With no time limit, trades still open
when the data ends can be marked at the last close and counted (outcome open), which keeps today's running winners in
the sample; switch that off to drop them as unresolved. The **edge window** is separate: it is
the span over which each trade's forward return is compared with every uptrend name's on the same date, and it never
closes a trade.

#### Why the scores look harsher than an event study
* **Edge, not return.** Each trade's forward return is compared with the average of every uptrend name (close above
  a rising 50-day) on the same date. A setup that only made money because the market went up has no edge.
* **One vote per date.** Twenty names firing on one strong day are one observation, not twenty. Neighbouring dates'
  trades overlap in time, so the t-stats use Newey-West errors: lags equal to the edge window for the edge, and to the
  longer of that window and the 75th-percentile holding time for E[R].
* **Many tests.** The scoreboard tests every setup (and every split). Benjamini-Hochberg q-values control the share
  of false discoveries; PROVEN also needs t >= 3, the hurdle Harvey, Liu & Zhu (2016) argue for after decades of
  factor mining.
* **Holdout.** The last part of the sample (40% of dates by default) must show the same sign.
* **Tail share.** If the best 5% of trades are more than 100% of the net R, the setup lives on rare big winners:
  sizing and patience matter more than hit rate.

#### The Gap family and the alpha splits
The Gap family tests the Brief's Top scans as trades. Each setup fires at the close of a day that opened at least 1%
over the prior close, split two ways from Kakushadze's *101 Formulaic Alphas*: where the open landed (*#20*: above
yesterday's high, or still inside yesterday's range) and how the day closed (*#101*, (close - open) / (high - low):
0.5 or more is a strong close in the top of the range, under 0 closed below the open). The "any close" rows are the
base rate for each zone. Entry follows the ledger's entry rule (next open or a buy stop over the gap day's high), with
the stop under the gap day's low. Three splits carry the same inputs to every family: *gap zone* (the signal day's open
against yesterday's range), *body* (#101 in four bins) and *VWAP* (*#42*: the close above or below the day's VWAP,
from Massive or demo bars; Yahoo bars have no VWAP). The paper's #20 has a negative sign (big gaps over the prior range
tended to fade in WorldQuant's sample); the scoreboard says whether that holds on your list.

#### The EP family (Stockbee's EP 9 million)
Pradeep Bonde (Stockbee) scans for **EP 9 million**: a day trading at least 9 million shares, which he treats as an
episodic pivot read from volume alone, usually on news. The ledger's version fires on a day with 9M+ shares, at least
3x the stock's 50-day average volume (so names that always trade 9M don't count), a close above the prior close and a
price of \\$3+. *EP 9 million, strong close* is the subset that closed in the top 30% of the day's range. The stop is the
EP day's low (his low-of-day stop), still held to the ATR band above, so a very wide EP day gets a tighter stop than
his. The family's default is a trailing exit with a 5-session limit, because he expects most of an EP's move in 3 to 5
days; set the limit off to see the longer runs. Two settings matter more here than elsewhere: the ledger's minimum
price and dollar volume (\\$10 and \\$10M by default) leave out the \\$3-10 names where many EP 9M days happen, so lower
them to test those, and the costs bite harder on cheap names. Stocks > Brief > Setups shows tonight's EP 9M names and
the Screener has an *EP 9M (sessions ago)* column.

#### Leadership concentration
Two splits read Stocks > Group leaders > Leadership entropy on each signal date (your list only): **Leadership
concentration** puts every trade in narrow, middle or broad leadership (the concentration's percentile against its
own trailing year: top third, middle, bottom third), and **Group leaders rule x leadership** crosses the rule with
narrower or broader leadership than usual. If the rule's PROVEN or PROMISING rows sit in the narrow cells and fade in
the broad ones, the rule depends on concentrated leadership. The same readings are event features
(`lead_conc`, `lead_conc_pct`, `lead_eff_groups`, and `ga_x_lead`, group strength times concentration) for the ranker
and the Simulation tab's model. Rebuild the ledger after changing the Group leaders settings.

#### Verdicts
**PROVEN**: t >= 3, q <= 0.10, holdout edge > 0, E[R] > 0. **PROMISING**: t >= 2, holdout > 0, E[R] > 0, but not the
full bar. **NEGATIVE**: reliably worse than a random uptrend name (lower-tail q <= 0.10, holdout agrees).
**NOISE**: none of these. **THIN**: fewer than 40 trades or 30 signal dates. The verdict for each MACD setup also
appears on the Screener's MACD panel.

#### Costs: flat or estimated spread
**Flat** charges the same cost in bp per side on every trade. **Estimated spread** adds half of each name's
estimated bid-ask spread on the signal date (per side, on top of the flat cost for commission and slippage), so a thin
small cap pays more than a mega cap. The spread comes from daily bars, using only the 21 sessions up to the signal:
*Abdi & Ranaldo (2017)* compares each close with the mid of the high-low range on that day and the next;
*Corwin & Schultz (2012)* compares the two-day high-low range with the one-day ranges (volatility grows with time,
the spread doesn't). Both are noisy name by name and good at ranking; on a name moving 2% a day they can't tell
spreads under about 30 bp apart (they read a floor of roughly that much even at zero), and estimates above 5% are
capped. The *spread*
split shows whether a setup's edge survives in the names that cost the most to trade.

#### Deflated Sharpe
The Sharpe ratio here is per signal date (each date's trades averaged into one R, as everywhere on the scoreboard):
the mean over its standard deviation. **P(Sharpe > 0)** is Bailey & Lopez de Prado's
probabilistic Sharpe, which corrects the confidence for skew and fat tails (a few huge winners make a high Sharpe
less certain). The **Deflated Sharpe** asks for more: the Sharpe has to beat the best one you'd expect by luck from
all the variants tested. That expected maximum grows with the number of trials, which counts every setup on the
scoreboard plus **Other variants tried**: the stop, exit and filter combinations you looked at before settling on
these settings. Be honest with that number; it is the main lever. The luck benchmark also grows with how spread
out the Sharpes on the board are, so one strong setup among many weak ones is held to a higher bar. A Deflated Sharpe of 0.95 or more means the
setup still clears the bar after all that searching. The effective sample size comes from the Newey-West error, so
overlapping trades don't count twice.

#### Excursions (MAE and MFE)
Open a setup's trades in the drill-down to see how far each one went against you (**MAE**, in R) and in your favour
(**MFE**) before it closed. Sweeney's test: if the winners rarely dipped below -0.5R, a tighter stop would have kept
nearly all of them and cut the losers sooner. The tables replay the same trades exactly: a tighter stop at -k R
(any trade whose MAE reached it; *E[R] per new risk* divides by k, because the same dollar risk buys more shares
behind a tighter stop), a fixed target at +k R (any trade whose MFE reached it), and selling half at +k R
with the rest left to the original exit. Wider stops and larger targets can't be replayed (those trades already ended
at the stop or the target), so build the ledger again for those. The **edge ratio** (Faith) is the average MFE over
the average MAE for 1 to 30 sessions after entry, in ATR; above 1 the entries tend to go your way first, and a
random entry sits near 1. All of this is fitted to the sample, so a stop chosen from these tables counts as another
variant tried.

#### Limits
Daily bars can't say whether the high or the low came first, so a bar touching both barriers counts as a stop.
Your list carries survivorship and selection bias; the whole-market universe removes most of it but still misses the
delisting loss itself. Five years of history covers few regimes; read split rows as hints. The saved ledger
(`data/setup_ledger.parquet`) carries entry features for the next step, a meta-label model that predicts which
signals of a setup to take.
"""


def render_ledger(cfg, ab, bench_bars, clim, bars) -> None:
    sec("Setup ledger: every setup traded with a stop, a target and an optional time limit, then scored honestly")
    if ab is None:
        warnbox("The ledger needs the price panel. Load a universe of at least 10 names.")
        return
    for k_, v_ in LG_DEFAULTS.items():
        st.session_state.setdefault(k_, v_)
    mk_ok, mk_why = _lg_market_ok(cfg)
    c = st.columns([3, 2, 2, 1])
    c[0].multiselect("Setup families", LG_FAMILIES, key="lg_fams")
    c[1].selectbox("MACD setting", list(MC_SETTINGS), key="lg_mset", format_func=MC_SETTING_LABEL.get)
    mode = c[2].radio("Entry", ["next_open", "buy_stop", "close"], key="lg_mode", horizontal=True,
                      format_func={"next_open": "Next open", "buy_stop": "Buy stop over the signal high",
                                   "close": "Signal-day close"}.get,
                      help="Signal-day close: bought in the last minutes on a signal that is visible then (the daily "
                           "signals are read at the close, so this assumes you act a few minutes before 4:00 on near-final "
                           "values). It keeps the overnight move that the next-open entry gives away.")
    c[3].number_input("Buy-stop days", 1, 5, step=1, key="lg_win", disabled=mode != "buy_stop",
                            help="How many sessions the buy stop stays working before it's cancelled.")
    for f_, v_ in LG_TL_SEED.items():
        st.session_state.setdefault(f"lg_tl_f_{f_}", v_)
    c = st.columns(5)
    c[0].number_input("Target (R)", 0.5, 20.0, step=0.5, key="lg_tgt", help="Used by setups whose exit is a fixed target.")
    c[1].number_input("Costs (bp per side)", 0.0, 100.0, step=1.0, key="lg_cost",
                      help="Commission plus slippage, charged on entry and exit.")
    c[2].number_input("Cooldown (sessions)", 1, 60, step=1, key="lg_cd",
                      help="After an event, the same setup on the same name is ignored for this many sessions.")
    c[3].number_input("Widest stop (ATR)", 1.0, 10.0, step=0.5, key="lg_cap")
    c[4].number_input("Edge window (sessions)", 2, 60, step=1, key="lg_h",
                      help="Each trade's forward return over this window (next open to the close N sessions later) is "
                           "compared with every uptrend name's on the same date: the edge column and its t-stat. It is "
                           "a measuring window, not an exit.")
    c = st.columns([3.3, 2.4, 3.3])
    cmode = c[0].radio("Cost model", list(LG_COST_MODES), key="lg_cost_mode", horizontal=True, format_func=LG_COST_MODES.get,
                       help="Flat: the bp above on entry and exit. Spread: each trade also pays half of its own estimated "
                            "bid-ask spread on entry and on exit, estimated from daily bars over the 21 sessions before the "
                            "signal (known at the time). The flat bp then stands for commission and slippage.")
    c[1].selectbox("Spread estimator", list(SPREAD_METHODS), key="lg_spread_m", format_func=SPREAD_METHODS.get,
                   disabled=cmode == "flat")
    c[2].caption("Every build records each trade's estimated spread, so the scoreboard can also be split by it "
                 "(Split: Estimated bid-ask spread) whichever cost model you pick.")
    c = st.columns([3.3, 1, 2.7])
    tl_mode = c[0].radio("Time limit", list(LG_TL_MODES), key="lg_tl_mode", horizontal=True, format_func=LG_TL_MODES.get,
                         help="Off: a trade ends only at its exit rule (stop, target or trailing stop). Per family: each "
                              "family gets its own limit (0 = none).")
    c[1].number_input("Sessions", 2, 250, step=1, key="lg_tl", disabled=tl_mode != "all")
    if tl_mode == "family":
        fc = st.columns(len(LG_TL_SEED))
        for col_, f_ in zip(fc, LG_TL_SEED):
            col_.number_input(f_, 0, 250, step=1, key=f"lg_tl_f_{f_}", help="Sessions; 0 = no time limit.")
        note("Seeded from the strategy research: breakout, trend and gap families (TraderLion LaunchPads, RS 8-week, Trend, "
             "Gap) have no limit; MACD, LBR and the baseline get 10 sessions. 0 means no limit.")
    else:
        c[2].caption("With the time limit off, every trade runs until its exit rule below closes it." if tl_mode == "off"
                     else "One limit for every setup.")
    for f_, v_ in LG_EXIT_SEED.items():
        st.session_state.setdefault(f"lg_ex_f_{f_}", v_)
    c = st.columns([3.3, 2.2, 0.9, 0.9, 2.2])
    ex_mode = c[0].radio("Exit", list(LG_EXIT_MODES), key="lg_exit_mode", horizontal=True, format_func=LG_EXIT_MODES.get,
                         help="Fixed target: the R target above. Trailing stop: no target; the stop ratchets up behind the "
                              "trade so big winners run. Per family: pick target or trail for each family.")
    trail_kind = c[1].selectbox("Trailing stop", list(LG_TRAIL_KINDS), key="lg_trail", format_func=LG_TRAIL_KINDS.get,
                                disabled=ex_mode == "target")
    c[2].number_input("k (ATR)", 0.5, 15.0, step=0.5, key="lg_trail_k", disabled=ex_mode == "target" or trail_kind == "ma",
                      help="LeBeau's chandelier uses 3; the all-time-high study used 10.")
    c[3].number_input("MA days", 5, 200, step=1, key="lg_trail_ma", disabled=ex_mode == "target" or trail_kind != "ma")
    c[4].checkbox("Count open trades at the end", key="lg_open",
                  help="With no time limit, a trade still running when the data ends is marked at the last close and "
                       "counted (outcome 'open'), so today's biggest winners are not left out. Off, those trades are "
                       "dropped as unresolved.")
    if ex_mode == "family":
        fc = st.columns(len(LG_EXIT_SEED))
        for col_, f_ in zip(fc, LG_EXIT_SEED):
            col_.selectbox(f_, ["target", "trail"], key=f"lg_ex_f_{f_}", format_func={"target": "Target", "trail": "Trail"}.get)
        note("Seeded from the strategy research: breakout, trend and gap families (TraderLion, RS 8-week, Trend, Gap) trail "
             "with no target so big winners run; pullback-style families (MACD, LBR) and the baseline keep the R target.")
    c = st.columns([3, 1, 1, 1])
    which = c[0].radio("Universe", ["list", "market", "both"], key="lg_uni", horizontal=True, format_func=LG_UNI_LABEL.get)
    c[1].number_input("Min price ($)", 0.0, 500.0, step=1.0, key="lg_px")
    c[2].number_input("Min 20-day dollar volume (M)", 0.0, 1000.0, step=5.0, key="lg_dv")
    c[3].number_input("Market sessions", 400, 1260, step=20, key="lg_nsess", disabled=which == "list",
                      help="Grouped daily bars, one request per session, cached on disk and shared with Market > Breadth.")
    if which != "list" and not mk_ok:
        warnbox(mk_why)
    fams, mset, prm, which, sig_now = lg_state_params()
    bc = st.columns([1, 4])
    go = bc[0].button("Build the ledger", key="lg_go")
    bc[1].caption("Your list of about 435 names takes 15-30 seconds. The whole market takes a few minutes the first "
                  "time (one grouped-bar request per session); after that the bars come from disk.")
    if go:
        if not fams:
            warnbox("Pick at least one setup family.")
        else:
            lg_build_store(cfg, ab, bench_bars, clim, bars, fams, mset, prm, which, sig_now)
    res = st.session_state.get("lg_res")
    with st.expander("How the ledger works, and how to read it"):
        st.markdown(LG_GUIDE)
    if not res:
        note("Pick the setups and the trade rules, then build. Nothing runs until you press the button.")
        return
    for m_ in res.get("notes") or []:
        warnbox(m_)
    runs = res["runs"]
    if not runs:
        return
    if res["sig"] != sig_now:
        warnbox("The settings above changed since the last build. The tables below are still for the previous settings.")
    if st.session_state.get("lg_saved"):
        st.caption(st.session_state["lg_saved"])
    c = st.columns([2, 2, 1.3, 3])
    split = c[0].selectbox("Split the scoreboard by", list(LG_SPLITS), key="lg_split", format_func=LG_SPLITS.get)
    hold = c[1].slider("Holdout: last share of dates", 0.2, 0.6, step=0.05, key="lg_hold")
    extra_tr = int(c[2].number_input("Other variants tried", 0, 10000, step=10, key="lg_dsr_extra",
                                     help="The Deflated Sharpe counts every setup x split row on this board as a trial. "
                                          "Add the settings you tried and dropped before this one (other stops, targets, "
                                          "splits): an honest count raises the bar the survivors must clear."))
    c = [c[0], c[1], c[3]]
    keys = [k for k in ("list", "market") if k in runs]
    if st.session_state.get("lg_view_next") in keys:
        st.session_state["lg_view"] = st.session_state.pop("lg_view_next")
    if st.session_state.get("lg_view") not in keys:
        st.session_state["lg_view"] = keys[-1]
    view = c[2].radio("Show", keys, key="lg_view", horizontal=True,
                      format_func={"list": "Your list", "market": "Whole market"}.get) if len(keys) > 1 else keys[0]
    scores = {k: memo(("lg_score", runs[k]["rid"], split, float(hold), extra_tr),
                      lambda k=k: lg_score(runs[k]["ev"], split, float(hold), int(runs[k]["prm"]["horizon"]), extra_tr))
              for k in keys}
    run = runs[view]
    sb, cutoff = scores[view]
    if sb is None or sb.empty:
        warnbox("No completed trades. Loosen the price and volume floors, or load more history.")
        return
    allr = sb[sb["split"] == "all"]
    tested = allr[allr["setup_id"] != "base:uptrend"]
    vc = tested["verdict"].value_counts()
    base = allr[allr["setup_id"] == "base:uptrend"]
    base_er = float(base["er_date"].iloc[0]) if len(base) else np.nan
    ev = run["ev"]
    rp = run["prm"]
    mode_txt = ("next open" if rp["mode"] == "next_open" else "the signal day's close" if rp["mode"] == "close"
                else f"buy stop over the signal high ({rp['win']}-day window)")
    n_dsr = int((tested["dsr"] >= 0.95).sum()) if "dsr" in tested else 0
    cost_txt = (f"{rp['cost']:g} bp a side" if rp.get("cost_mode", "flat") == "flat" else
                f"half the estimated spread + {rp['cost']:g} bp a side (median {float(np.nanmedian(ev['cost_bp'])):.0f} bp)"
                if "cost_bp" in ev else f"{rp['cost']:g} bp a side")
    kpi_row([kpi_html("Trades", f"{int((ev['status'] == 0).sum()):,}",
                      f"{run['n_names']:,} names, {run['first'].date()} to {run['last'].date()}"),
             kpi_html("PROVEN", int(vc.get("PROVEN", 0)), f"of {len(tested)} setups", "good" if vc.get("PROVEN", 0) else ""),
             kpi_html("PROMISING", int(vc.get("PROMISING", 0)), "t >= 2, not yet the full bar", "warn" if vc.get("PROMISING", 0) else ""),
             kpi_html("NEGATIVE", int(vc.get("NEGATIVE", 0)), "worse than a random uptrend name", "bad" if vc.get("NEGATIVE", 0) else ""),
             kpi_html("Survive deflation", n_dsr, f"Deflated Sharpe 95%+ after {int(sb.attrs.get('dsr_trials', 0)):,} trials",
                      "good" if n_dsr else ""),
             kpi_html("Baseline E[R]", "n/a" if not np.isfinite(base_er) else f"{base_er:+.2f}",
                      "any uptrend name, same stop rule and barriers", "info"),
             kpi_html("Rules", lg_rules_txt(rp), f"{mode_txt}; {cost_txt}; "
                      f"holdout from {cutoff.date() if cutoff is not None else 'n/a'}")])
    show_split = split != "none" and st.checkbox("Show the split rows in the table", value=True, key="lg_show_split")
    P_ = st.column_config.NumberColumn
    show_df(_lg_scoreboard_df(sb, show_split), height=min(720, 38 + 35 * (len(sb) if show_split else len(allr))),
            column_config={"Fill": P_(format="percent"), "Target hit": P_(format="percent"), "Stopped": P_(format="percent"),
                           "Trailed out": P_(format="percent"), "Still open": P_(format="percent"),
                           "E[R]": P_(format="%+.2f"), "t (R)": P_(format="%+.1f"), "E[R] vs baseline": P_(format="%+.2f"),
                           "Edge vs uptrend": P_(format="percent"), "t (edge)": P_(format="%+.1f"), "q": P_(format="%.2f"),
                           "P(Sharpe > 0)": P_(format="percent"), "Deflated Sharpe": P_(format="percent"),
                           "Edge, discovery": P_(format="percent"), "Edge, holdout": P_(format="percent"),
                           "t (holdout)": P_(format="%+.1f"), "Top 5% of trades / net R": P_(format="percent"),
                           "Median hold": P_(format="%d"), "Stop capped": P_(format="percent"),
                           "Trades": P_(format="%d"), "Dates": P_(format="%d")})
    st.download_button("Download the scoreboard (CSV)", sb.to_csv(index=False).encode(), file_name=f"ledger_scoreboard_{view}.csv",
                       mime="text/csv", key="lg_dl_sb")
    note(f"Deflated Sharpe: the chance a row's per-date Sharpe beats what the luckiest of "
         f"{int(sb.attrs.get('dsr_trials', 0)):,} trials with no edge would show by chance "
         f"({sb.attrs.get('dsr_sr_star', float('nan')):.3f} per signal date here), given the row's length, skew and fat "
         "tails (Bailey & Lopez de Prado 2014). 95% or more survives the search. P(Sharpe > 0) is the same test against "
         "zero, before the search is charged. Overlapping trades count as fewer observations (Newey-West).")
    c1, c2 = st.columns(2)
    with c1:
        ch = _lg_ci_chart(allr[allr["setup_id"] != "base:uptrend"], "xs", "se_xs",
                          f"Edge vs same-date uptrend names, {rp['horizon']}-session return (95% interval)", "+.2%")
        if ch is not None:
            show_chart(ch)
    with c2:
        ch = _lg_ci_chart(allr, "er_date", "se_r", "E[R] per signal date after costs (dashed: baseline)", "+.2f", rule=base_er)
        if ch is not None:
            show_chart(ch)
    if show_split:
        ch = _lg_ci_chart(sb[(sb["split"] != "all") & (sb["setup_id"] != "base:uptrend")], "xs", "se_xs",
                          f"Edge by {LG_SPLITS[split].lower()}", "+.2%", by_split=True)
        if ch is not None:
            show_chart(ch)
    if view == "list":
        _lg_entry_timing(run, ab["P"], rp)
    sec("Inside one setup")
    _lg_drill(run, sb, cutoff, view, ab["P"] if view == "list" else None)
    if "list" in runs and "market" in runs:
        sec("Survivorship: your list vs the whole market")
        _lg_compare(runs, scores)
    note("Expectancy, Kelly, the equity-curve gates and the drawdown ladder for these trades are on Stocks > "
         "Expectancy & Kelly. Split the scoreboard by a gate or by the Brief's market condition to test them here with "
         "the q-values and the holdout.")


def _lg_entry_timing(run: Dict[str, Any], P: Dict[str, pd.DataFrame], rp: Dict[str, Any]) -> None:
    ss = st.session_state
    P_ = st.column_config.NumberColumn
    sec("Entry timing: the signal day's close vs the next open, on the same signals")
    key = (run.get("rid") or id(run), repr(sorted((k, v) for k, v in rp.items() if not isinstance(v, (dict, list)))))
    if st.button("Compare the two entries", key="lg_time_go"):
        with st.spinner("Re-running every signal both ways"):
            ss["_lg_time"] = {"key": key, **lg_entry_timing(P, run["ev"], rp)}
    res = ss.get("_lg_time")
    if not res or res.get("key") != key:
        note("Re-runs every signal entered at the signal day's close and at the next open, with the setup's own stop level "
             "and exits, so only the entry differs. A close entry assumes you buy in the last minutes on a signal that's "
             "visible then. To build the whole ledger at the close, pick 'Signal-day close' under Entry.")
        return
    T = res["table"]
    if not len(T):
        note("Nothing to compare (rebuild the ledger: older builds lack the stop distance).")
        return
    T = pd.concat([T[T["setup_id"] != "base:uptrend"], T[T["setup_id"] == "base:uptrend"]])
    a, b = res["open"], res["close"]
    lags = max(int(rp.get("horizon", 10)), 1)
    d_all = (b["r"].astype(float) - a["r"].astype(float)).groupby(a["date"]).mean().sort_index().to_numpy()
    mu, se = lg_nw(d_all, lags)
    kpi_row([kpi_html("Close less next open", f"{mu:+.3f}R", f"per trade, every setup, t {mu / se if se else np.nan:+.1f}",
                      "good" if se and mu / se >= 2 else ("bad" if se and mu / se <= -2 else "")),
             kpi_html("Setups better at the close", int((T["better"] == "close").sum()), "paired t 2+"),
             kpi_html("Better at the next open", int((T["better"] == "next open").sum()), "paired t -2 or less"),
             kpi_html("Average overnight gap", f"{float((T['gap_r'] * T['trades']).sum() / max(T['trades'].sum(), 1)):+.3f}R",
                      "next open less the signal close, in R: what the next-open entry pays or saves")])
    show_df(T[["better", "family", "setup", "trades", "dates", "er_open", "t_open", "er_close", "t_close", "diff", "t_diff",
               "gap_r", "win_open", "win_close"]], height=min(520, 40 + 35 * len(T)), column_config={
        "better": st.column_config.TextColumn("better entry", width="small"), "setup": st.column_config.TextColumn("setup", width="medium"),
        "er_open": P_("E[R], next open", format="%+.3f"), "t_open": P_("t", format="%+.1f"),
        "er_close": P_("E[R], close", format="%+.3f"), "t_close": P_("t ", format="%+.1f"),
        "diff": P_("close less open", format="%+.3f"), "t_diff": P_("t  ", format="%+.1f"),
        "gap_r": P_("overnight gap (R)", format="%+.3f"), "win_open": P_("win, open", format="percent"),
        "win_close": P_("win, close", format="percent")})
    note("Same signals, same stop level, same exits per family; the stop distance in R differs because the entry price "
         "does. Positive 'overnight gap' means the stock tended to open above the signal close: the next-open entry paid "
         "that, the close entry kept it. Each setup's difference is another test: weigh the t-values against how many "
         "setups are on the board.")
