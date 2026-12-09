"""Positions tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import zlib
from typing import Any, Dict, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    BOOK_COLS, BOOK_FILE, C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED, LG_SETUPS, POS_ACTIONS, RK_SKIP,
    SIM_RUNNER_SHORT, _alt, _esc, _n, _sim_sanitize, ga_lab_state, kpi_html, kpi_row, lg_build_store, lg_rs_rating,
    lg_state_params, load_book, md, memo, note, pos_book_rows, pos_continuation, pos_examples, pos_new_trade,
    pos_setup_id, pos_status, pos_swaps, save_book, sec, show_chart, show_df, sim_brief_candidates, sim_ma_panel,
    sim_plan_of, sim_plan_txt, sim_relabel_cached, sim_sig_panel, sim_trade_rules, warnbox,
)


SIM_SIG_CODES = {1: "distribution day", 2: "climax", 3: "distribution day and climax"}


# ═══════════════════════════════════════════════════════════════════════════
#  POSITIONS: hold, trim or swap. Each open share position is read three ways: what the trim-and-trail exit plan
#  (the Simulation tab's settings) says to do today; what holding is worth from here, from the ledger's own trades
#  that were in the same state (days held, open R, trimmed or not) under the same plan; and whether the best new
#  names on the Brief are worth more than the weakest position over the same number of sessions, after costs.
# ═══════════════════════════════════════════════════════════════════════════

POS_H = 20                         # sessions ahead for hold-vs-swap comparisons


POS_GUIDE = """
#### What this tab does
It reads every open share position in your Book (Book tab or the table here; the same file) three ways.

**1 · What the exit plan says today.** The plan is the Simulation tab's *trim and trail* (Stocks > Simulation >
Exits), so the positions are managed by the same rules the simulations score. In order of priority:
* **STOP HIT**: the last bar traded through your stop. Check the fill.
* **SELL: not working**: not trimmed yet and under the entry at the close of the time-stop session (5 by default),
  and still under it. One that has recovered since is flagged instead: the plan would have sold it then.
* **SELL THE REST**: trimmed, and the rest closed under the plan's average (the 21-day EMA by default).
* **TRIM**: the high since entry reached the target (2R by default) and you haven't trimmed. Sell the trim share.
* **RAISE STOP**: your stop is under the plan's (breakeven after the trim, or the chandelier for that exit).
* **TRIM INTO STRENGTH**: the high is 20% or more over the 50-day (40% is climactic). TraderLion's *Master the art
  of selling* treats these as the first bearish and the climactic signals: sell more into the strength.
* **HOLD**: nothing fired.

R is the risk you took at entry: entry minus the *initial stop* (the stop column if you leave it blank). *Trimmed*
means you have already sold the trim share.

**2 · What holding is worth from here.** The Setup ledger's trades, re-run under the same plan, are searched for the
moments that looked like each position today: the same number of sessions held, the same trimmed-or-not state, and
an open R close to yours (closer counts more). The setup you entered on narrows it to that setup's trades when it has
enough. What those trades did over the next N sessions is the evidence: the expected return on the capital in the
position, its band, the chance of losing, and the 10th and 90th percentiles. It assumes you keep managing by the plan.

**3 · Hold or swap.** The Brief's names get the same measure as new trades: what that setup's trades returned in their
first N sessions. A swap is worth a look when a new name's expected return beats a position's by more than the round
trip of costs (selling one, buying the other). The table lists the best pairs with the chance the new name does better.
Taxes and the size of each position are not in it. Swapping frees capital; if risk, not capital, is what you're short
of, compare the risk instead: a position with its stop at breakeven ties up capital but almost no risk.

#### Limits
The evidence is the ledger's trades on your list (daily bars, survivorship), not your fills. A position that
doesn't match a ledger setup uses every setup's trades. Positions in names outside the loaded list can't be read.
"""


def pos_trades(P: Dict[str, pd.DataFrame], ev: pd.DataFrame, frac: float) -> Dict[str, np.ndarray]:
    """The ledger's completed trades (not the baseline rows) as index arrays into P: entry and exit rows, trim row
    (-1 if none), prices, risk. Built once per ledger and plan."""
    d = ev[(ev["status"] == 0) & ~ev["setup"].isin(RK_SKIP)]
    idx, cols = P["close"].index, P["close"].columns
    xi = idx.get_indexer(pd.DatetimeIndex(d["exit_date"]))
    j = cols.get_indexer(d["ticker"].to_numpy())
    e = xi - d["hold"].to_numpy(np.int64) + 1
    ti = (idx.get_indexer(pd.DatetimeIndex(d["trim_date"])) if "trim_date" in d
          else np.full(len(d), -1, np.int64))
    ok = (xi >= 0) & (j >= 0) & (e >= 0) & np.isfinite(d["entry"].to_numpy(float)) & (d["risk"].to_numpy(float) > 0)
    tp = d["trim_px"].to_numpy(float) if "trim_px" in d else np.full(len(d), np.nan)
    return {"setup": d["setup"].to_numpy()[ok], "family": d["setup"].map(lambda s_: LG_SETUPS[s_][0]).to_numpy()[ok],
            "e": e[ok], "x": xi[ok], "j": j[ok], "t": np.where(ti >= 0, ti, -1)[ok], "tp": tp[ok],
            "entry": d["entry"].to_numpy(float)[ok], "R": d["risk"].to_numpy(float)[ok],
            "xp": d["exit_px"].to_numpy(float)[ok], "outcome": d["outcome"].to_numpy()[ok], "frac": float(frac),
            "C": P["close"].to_numpy(float), "n": len(idx)}


def _pos_ledger_run(cfg, ab, bench_bars, clim, bars, key: str) -> Optional[Dict[str, Any]]:
    """The Setup ledger's run for your list, or a button that builds it with the ledger tab's settings."""
    res = st.session_state.get("lg_res")
    run = (res or {}).get("runs", {}).get("list") if res else None
    if run is not None and run.get("ev") is not None and len(run["ev"]):
        return run
    ph = st.empty()
    with ph.container():
        note("The evidence below comes from the Setup ledger's trades. Build the ledger there, or here with its settings "
             "(two to three minutes on 435 names).")
        go = st.button("Build the ledger with its current settings", key=key)
    if go:
        fams, mset, prm, which, sig = lg_state_params()
        if fams:
            lg_build_store(cfg, ab, bench_bars, clim, bars, fams, mset, prm, "list" if which == "market" else which, sig)
        res = st.session_state.get("lg_res")
        run = (res or {}).get("runs", {}).get("list") if res else None
        if run is not None:
            ph.empty()
    return run


def _pos_chart(P: Dict[str, pd.DataFrame], r: pd.Series, rules: Dict[str, Any]):
    t = r["ticker"]
    e = int(r["e_idx"])
    a0 = max(0, e - 30)
    C = P["close"][t].iloc[a0:]
    d = pd.DataFrame({"date": C.index, "close": C.to_numpy(float), "high": P["high"][t].iloc[a0:].to_numpy(float),
                      "low": P["low"][t].iloc[a0:].to_numpy(float)})
    if rules["kind"] == "ma":
        mv = sim_ma_panel(P["close"][[t]], rules)[:, 0][a0:]
        d["ma"] = mv
    base = alt.Chart(d).encode(x=alt.X("date:T", title=None))
    rng_ = base.mark_rule(color=C_MUTED, opacity=0.6).encode(y=alt.Y("low:Q", title="Price", scale=alt.Scale(zero=False)), y2="high:Q")
    cl = base.mark_line(color=C_ACCENT, strokeWidth=1.8).encode(y="close:Q", tooltip=[alt.Tooltip("date:T"), alt.Tooltip("close:Q", format=",.2f")])
    layers = [rng_, cl]
    if "ma" in d:
        layers.append(base.mark_line(color=C_ACCENT2, strokeWidth=1.2, strokeDash=[5, 3]).encode(y="ma:Q"))
    sgp = sim_sig_panel(P["close"][[t]], rules, P["volume"][[t]] if "volume" in P and t in P["volume"].columns else None)
    if sgp is not None:
        code = sgp[a0:, 0]
        sd = d.assign(sig=[SIM_SIG_CODES.get(int(c_), "") for c_ in code])
        sd = sd[(code > 0) & (np.arange(len(sd)) >= e - a0)]
        if len(sd):
            layers.append(alt.Chart(sd).mark_point(shape="triangle-down", size=80, filled=True, color=C_RED).encode(
                x="date:T", y="high:Q", tooltip=[alt.Tooltip("date:T"), alt.Tooltip("sig:N", title="exit signal")]))
    rc = [(r["entry"], "entry", C_MUTED), (r["init_stop"], "initial stop", C_RED), (r["stop_now"], "your stop", "#ede8d9"),
          (r["plan_stop"], "plan's stop", C_GREEN), (r["trim_lvl"], f"trim at {float(rules['tgt']):g}R", C_BLUE)]
    rc = [x for x in rc if np.isfinite(_n(x[0], np.nan))]
    lv = pd.DataFrame([{"y": x[0], "what": x[1]} for x in rc])
    dom = list(lv["what"])
    lines = alt.Chart(lv).mark_rule(strokeDash=[4, 3]).encode(
        y="y:Q", color=alt.Color("what:N", scale=alt.Scale(domain=dom, range=[x[2] for x in rc]),
                                 legend=alt.Legend(orient="top", title=None, columns=3, labelLimit=200)),
        tooltip=["what", alt.Tooltip("y:Q", format=",.2f")])
    ent = alt.Chart(pd.DataFrame({"date": [P["close"].index[e]]})).mark_rule(color=C_MUTED, opacity=0.5).encode(x="date:T")
    ttl = (f"{t}: since entry (10-day EMA dashed copper, exit signals red)" if rules.get("sig") else
           f"{t}: since entry ({SIM_RUNNER_SHORT.get(rules.get('runner', ''), '')} dashed copper)" if "ma" in d else f"{t}: since entry")
    return _alt(alt.layer(*layers, lines, ent).properties(title=ttl), 300)


def _pos_forward_chart(rows: pd.DataFrame, H: int):
    d = rows.dropna(subset=["er"]).copy()
    if d.empty:
        return None
    d["label"] = d["kind"].map({"held": "held", "new": "new (Brief)"}) + " · " + d["ticker"]
    order = list(d.sort_values("er")["label"])
    col = alt.Color("kind:N", scale=alt.Scale(domain=["held", "new"], range=[C_ACCENT, C_BLUE]),
                    legend=alt.Legend(orient="top", title=None, labelLimit=300,
                                      labelExpr="datum.label == 'held' ? 'held: hold from here' : 'new: buy now'"))
    ci = alt.Chart(d).mark_rule(strokeWidth=3).encode(
        y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)), x=alt.X("lo:Q", title=f"Expected return over the next {H} sessions (90% band)",
                                                                                          axis=alt.Axis(format="%")), x2="hi:Q", color=col)
    pt = alt.Chart(d).mark_point(filled=True, size=70).encode(
        y=alt.Y("label:N", sort=order), x="er:Q", color=col,
        tooltip=["label", alt.Tooltip("er:Q", format="+.1%"), alt.Tooltip("lo:Q", format="+.1%"), alt.Tooltip("hi:Q", format="+.1%"),
                 alt.Tooltip("p_loss:Q", format=".0%", title="P(loss)")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="x:Q")
    return _alt(alt.layer(ci, pt, zero).properties(title="Hold from here vs buy now, same window"), max(200, 28 * len(d) + 60))


def render_positions(cfg, ab, bench_bars, clim, bars) -> None:
    ss = st.session_state
    sec("Positions: hold, trim or swap")
    if ab is None:
        warnbox("Load a universe of at least 10 names first.")
        return
    P = ab["P"]
    asof = str(ab["asof"])
    with st.expander("How this tab works, and how to read it"):
        st.markdown(POS_GUIDE)
    book = load_book()
    rows0 = pos_book_rows(book)
    example = (not BOOK_FILE.exists() or not len(rows0)            # no saved Book (the Book tab shows a placeholder)
               or not rows0["ticker"].isin(P["close"].columns).any())
    shares_book = (memo(("pos_examples", asof, P["close"].shape), lambda: pos_examples(P)) if example
                   else book[book["sleeve"].fillna("shares") == "shares"].copy())
    if example:
        note("No saved share positions in the loaded list yet, so these are example positions (names that rose into "
             "the last bar, entered 3 to 40 sessions ago with a 1.5 ATR stop). Edit the table and save to use yours.")
    labels = [""] + [v[1] for s_, v in LG_SETUPS.items() if s_ not in RK_SKIP]
    src = shares_book[["ticker", "shares", "entry", "entry_date", "init_stop", "stop", "trimmed", "setup", "note"]].copy()
    src["entry_date"] = pd.to_datetime(src["entry_date"], errors="coerce").dt.date
    src["setup"] = src["setup"].fillna("").astype(str).map(lambda x: LG_SETUPS[x][1] if x in LG_SETUPS else x)
    src["setup"] = src["setup"].where(src["setup"].isin(labels[1:]), None)
    src["trimmed"] = src["trimmed"].fillna(False).astype(bool)
    N_ = st.column_config.NumberColumn
    ed = st.data_editor(src.reset_index(drop=True), num_rows="dynamic", key=f"pos_ed_{'ex' if example else 'bk'}", hide_index=True,
                        column_config={
                            "ticker": st.column_config.TextColumn(required=True), "shares": N_(format="%.0f"),
                            "entry": N_("entry price", format="%.2f"), "entry_date": st.column_config.DateColumn("entry date"),
                            "init_stop": N_("initial stop", format="%.2f", help="The stop when you entered: 1R = entry - this."),
                            "stop": N_("your stop now", format="%.2f"),
                            "trimmed": st.column_config.CheckboxColumn("trimmed", help="You've already sold the trim share."),
                            "setup": st.column_config.SelectboxColumn("setup (optional)", options=labels[1:], width="medium",
                                                                      help="The setup you entered on: the evidence uses its trades."),
                            "note": st.column_config.TextColumn()})
    c = st.columns([1, 4])
    if c[0].button("Save positions", key="pos_save"):
        keep = (book[book["sleeve"].fillna("shares") != "shares"] if BOOK_FILE.exists()
                else book.iloc[0:0])                   # no saved Book yet: don't save the Book tab's placeholder rows
        out = ed.copy()
        out["sleeve"] = "shares"
        out["entry_date"] = pd.to_datetime(out["entry_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        lab2id = {v[1]: s_ for s_, v in LG_SETUPS.items()}
        out["setup"] = out["setup"].fillna("").map(lambda x: lab2id.get(x, x))
        for col_ in BOOK_COLS:
            if col_ not in out:
                out[col_] = None
        save_book(pd.concat([out[BOOK_COLS], keep[BOOK_COLS]], ignore_index=True))
        c[1].caption(f"Saved {len(out)} share rows to {BOOK_FILE.name} (the Book tab reads the same file).")
    pos = pos_book_rows(ed.assign(sleeve="shares"))
    if pos.empty:
        note("Add a position: ticker, shares, entry price, entry date and the initial stop.")
        return
    pos["setup_id"] = pos["setup"].map(pos_setup_id)
    # ---- 1. what the plan says today
    pl = sim_plan_of(ss)
    run = (ss.get("lg_res") or {}).get("runs", {}).get("list")
    prm_l = dict(run["prm"]) if run else lg_state_params()[2]
    rules = sim_trade_rules({**prm_l, "sim_plan": pl}, next(iter(LG_SETUPS)))
    tag = zlib.crc32(repr(("trim", sorted(pl.items()))).encode())
    psig = zlib.crc32(pos.to_csv(index=False).encode())
    Sx = memo(("pos_status", asof, psig, tag), lambda: pos_status(P, pos, rules))
    Sx = Sx.merge(pos[["ticker", "setup_id"]].drop_duplicates("ticker"), on="ticker", how="left")
    good = Sx[Sx["action"] != "n/a"].copy()
    try:
        rs = memo(("pos_rs", asof, P["close"].shape), lambda: lg_rs_rating(P["close"].astype(float)).iloc[-1])
        good["rs"] = good["ticker"].map(rs)
    except Exception:
        good["rs"] = np.nan
    try:
        G = ga_lab_state(cfg, ab)
        good["group_pct"] = good["ticker"].map(G["group_pct"].iloc[-1]) * 100 if G is not None else np.nan
    except Exception:
        good["group_pct"] = np.nan
    uni = cfg.get("uni")
    if uni is not None and "bc_earn" in uni:
        be = pd.to_datetime(uni.set_index("ticker")["bc_earn"], errors="coerce")
        good["earn_d"] = good["ticker"].map((be - pd.Timestamp(ab["asof"])).dt.days).where(lambda x: x >= 0)
    else:
        good["earn_d"] = np.nan
    cap = float(cfg["kelly"]["bankroll"]) if cfg.get("kelly") else np.nan
    n_act = int((~good["action"].isin(["hold"])).sum())
    kpi_row([kpi_html("Positions read", f"{len(good)}", f"of {len(Sx)}" + (" (examples)" if example else "")),
             kpi_html("Market value", f"${good['value'].sum():,.0f}", f"{good['value'].sum() / cap:.0%} of the account" if cap else ""),
             kpi_html("Open risk to your stops", f"${good['risk_now'].sum():,.0f}",
                      f"{good['risk_now'].sum() / cap:.2%} of the account" if cap else "", "bad" if cap and good["risk_now"].sum() / cap > 0.06 else ""),
             kpi_html("Unrealized", f"${good['pnl'].sum():+,.0f}", f"{(good['pnl'].sum() / max(good['shares'].mul(good['entry']).sum(), 1)):+.1%} on cost"),
             kpi_html("Actions from the plan", f"{n_act}", "trim, raise the stop, sell or cut" if n_act else "nothing fired", "warn" if n_act else "good")])
    note(f"The plan (Stocks > Simulation > Exits): {sim_plan_txt(rules)}")
    sec("1 · What the exit plan says today")
    if len(good):
        T1 = good.assign(act=good["actions"].map(lambda a_: " + ".join(POS_ACTIONS[x] for x in a_)))
        show_df(T1[["ticker", "act", "days", "open_r", "mfe_r", "last", "stop_now", "plan_stop", "trim_lvl",
                    "ma_now", "ext50", "rs", "group_pct", "earn_d", "value", "risk_now", "pnl"]],
                height=min(460, 40 + 35 * len(T1)), column_config={
                    "act": st.column_config.TextColumn("action", width="medium"), "days": N_("sessions held", format="%d"),
                    "open_r": N_("open R", format="%+.2f"), "mfe_r": N_("best R", format="%+.2f"), "last": N_(format="%.2f"),
                    "stop_now": N_("your stop", format="%.2f"), "plan_stop": N_("plan's stop", format="%.2f"),
                    "trim_lvl": N_("trim level", format="%.2f"), "ma_now": N_(SIM_RUNNER_SHORT.get(rules.get("runner", ""), "average"), format="%.2f"),
                    "ext50": N_("high vs 50-day", format="percent"), "rs": N_("RS rating", format="%.0f"),
                    "group_pct": N_("group pct", format="%.0f"), "earn_d": N_("earnings in (days)", format="%.0f"),
                    "value": N_("value $", format="%,.0f"), "risk_now": N_("risk to stop $", format="%,.0f"), "pnl": N_("P&L $", format="%+,.0f")})
        todo = good[good["action"] != "hold"]
        if len(todo):
            items = "".join(f"<li><b>{_esc(r_['ticker'])} · {_esc(' + '.join(POS_ACTIONS[x] for x in r_['actions']))}</b>: "
                            f"{_esc(r_['why'])}.</li>" for _, r_ in todo.iterrows())
            md(f"<div class='bf-h'>To do</div><ul class='bf-list'>{items}</ul>")
        holds = good[good["action"] == "hold"]
        if len(holds):
            note("Holding with nothing to do: " + ", ".join(holds["ticker"]) + ".")
    bad = Sx[Sx["action"] == "n/a"]
    if len(bad):
        note("Not read: " + "; ".join(f"{r_['ticker']}: {r_['why']}" for _, r_ in bad.iterrows()))
    if good["earn_d"].fillna(99).le(10).any():
        warnbox("Earnings inside 10 days for " + ", ".join(good.loc[good["earn_d"].fillna(99) <= 10, "ticker"]) +
                ": a gap can jump the stop. The usual choices are to trim before the report or hold only with a cushion.")
    # ---- 2. what holding is worth from here
    sec("2 · What holding is worth from here")
    run = _pos_ledger_run(cfg, ab, bench_bars, clim, bars, "pos_build")
    if run is None:
        return
    with st.spinner("Re-running the ledger's trades under the plan"):
        ev_u, _ = sim_relabel_cached(run, run["ev"], ab, pl)
    T = memo(("pos_T", run["rid"], tag), lambda: pos_trades(P, ev_u, float(rules["trim"])))
    c = st.columns([1, 1, 3])
    H = int(c[0].number_input("Sessions ahead", 5, 120, POS_H, 5, key="pos_h",
                              help="The window every position and every new name is measured over, so they compare."))
    cost_bp = float(c[1].number_input("Cost per side (bp)", 0.0, 100.0, float(prm_l.get("cost", 10.0)), 1.0, key="pos_cost"))
    held = []
    cont_rows = []
    for _, r in good.iterrows():
        cs = memo(("pos_cont", run["rid"], tag, r["ticker"], int(r["days"]), round(float(r["open_r"]), 2),
                   bool(r["state_trimmed"]), H, r["setup_id"] or ""),
                  lambda: pos_continuation(T, int(r["days"]), float(r["open_r"]), bool(r["state_trimmed"]), H, r["setup_id"] or ""))
        held.append((r["ticker"], cs))
        cont_rows.append({"ticker": r["ticker"], "kind": "held", "er": cs.get("er", np.nan), "lo": cs.get("lo", np.nan),
                          "hi": cs.get("hi", np.nan), "p_loss": cs.get("p_loss", np.nan), "p10": cs.get("p10", np.nan),
                          "p90": cs.get("p90", np.nan), "days_med": cs.get("days_med", np.nan), "ess": cs.get("ess", np.nan),
                          "pool": cs.get("pool", "too few look-alike trades"),
                          "state": ("trimmed" if r["state_trimmed"] else "not trimmed") + f", {int(r['days'])} sessions, "
                                   f"{float(r['open_r']):+.2f}R" + (f" (matched at session {cs['days_used']})" if cs and cs.get("days_used") != int(r["days"]) else "")})
    CR = pd.DataFrame(cont_rows)
    PF = st.column_config.NumberColumn
    show_df(CR[["ticker", "state", "er", "lo", "hi", "p_loss", "p10", "p90", "days_med", "ess", "pool"]], column_config={
        "state": st.column_config.TextColumn("matched on", width="medium"),
        "er": PF(f"expected, next {H}", format="percent"), "lo": PF("5%", format="percent"), "hi": PF("95%", format="percent"),
        "p_loss": PF("P(loss)", format="percent"), "p10": PF("bad case (10th pct)", format="percent"),
        "p90": PF("good case (90th pct)", format="percent"), "days_med": PF("median sessions still held", format="%.0f"),
        "ess": PF("look-alike trades (effective)", format="%.0f"), "pool": st.column_config.TextColumn("from", width="small")})
    note(f"Returns are on the capital in each position today, over the next {H} sessions, from ledger trades that were in "
         "the same state and managed by the same plan afterwards (the trim share at its price if it comes, the rest at its "
         "exit or the close at the end of the window). A position whose band sits below zero is a candidate to sell even "
         "if no rule fired; one with a high bad case and a breakeven stop costs little to keep.")
    # ---- 3. hold or swap
    sec("3 · Hold or swap: the Brief's names over the same window")
    pack = ss.get("brief_top")
    cands = []
    new_rows = []
    if not pack or not pack.get("rows"):
        note("The Brief's list appears once Brief > Setups has run in this session (it runs with the page). Click anything "
             "on this tab to pick it up.")
    else:
        Cb, miss = sim_brief_candidates(ev_u, pack, 3, len(pack["rows"]))
        held_t = set(good["ticker"])
        for _, cb in (Cb.drop_duplicates("ticker").iterrows() if len(Cb) else []):
            if cb["ticker"] in held_t:
                continue
            ns = memo(("pos_new", run["rid"], tag, cb["setup"], H), lambda: pos_new_trade(T, cb["setup"], H))
            cands.append((cb["ticker"], ns))
            new_rows.append({"brief": int(cb["brief_order"]), "ticker": cb["ticker"], "kind": "new",
                             "setup": LG_SETUPS[cb["setup"]][1], "list": cb["brief_tier"], "er": ns.get("er", np.nan),
                             "lo": ns.get("lo", np.nan), "hi": ns.get("hi", np.nan), "p_loss": ns.get("p_loss", np.nan),
                             "p10": ns.get("p10", np.nan), "p90": ns.get("p90", np.nan), "n": ns.get("n", 0),
                             "pool": ns.get("pool", "")})
        NR = pd.DataFrame(new_rows)
        if len(NR):
            SW = pos_swaps(held, cands, cost_bp)
            best = SW.iloc[0] if len(SW) else None
            kpi_row([kpi_html("Brief names compared", f"{len(NR)}", "not already held; each on its ledger setup"),
                     kpi_html("Weakest position", (CR.sort_values("er").iloc[0]["ticker"] if CR["er"].notna().any() else "n/a"),
                              f"{CR['er'].min():+.1%} expected over {H}" if CR["er"].notna().any() else ""),
                     kpi_html("Best new name", NR.sort_values("er", ascending=False).iloc[0]["ticker"],
                              f"{NR['er'].max():+.1%} expected over {H}"),
                     kpi_html("Best swap", f"{best['sell']} → {best['buy']}" if best is not None and best["gain"] > 0 else "none",
                              (f"{best['gain']:+.1%} after costs; {best['p_better']:.0%} chance it does better"
                               if best is not None and best["gain"] > 0 else "no new name beats a position after costs"),
                              "good" if best is not None and best["gain"] > 0 else "")])
            ch = _pos_forward_chart(pd.concat([CR, NR], ignore_index=True), H)
            if ch is not None:
                show_chart(ch)
            with st.expander("The Brief's names as new trades"):
                show_df(NR.drop(columns=["kind"]).sort_values("brief"), column_config={
                    "brief": PF("Brief #", format="%d"), "setup": st.column_config.TextColumn("ledger setup", width="medium"),
                    "list": st.column_config.TextColumn("on the Brief as"), "er": PF(f"expected, first {H}", format="percent"),
                    "lo": PF("5%", format="percent"), "hi": PF("95%", format="percent"), "p_loss": PF("P(loss)", format="percent"),
                    "p10": PF("bad case", format="percent"), "p90": PF("good case", format="percent"), "n": PF("trades", format="%d")})
            if len(SW):
                sw = SW[SW["gain"] > 0].head(8)
                if len(sw):
                    st.markdown("**Swaps worth a look** (sell the first, buy the second)")
                    show_df(sw, column_config={
                        "hold_er": PF("hold: expected", format="percent"), "new_er": PF("new: expected", format="percent"),
                        "gain": PF("gain after costs", format="percent"), "p_better": PF("P(new does better)", format="percent"),
                        "new_p10": PF("new: bad case", format="percent"), "hold_p10": PF("hold: bad case", format="percent")})
                else:
                    note("No new name beats any position by more than the round trip of costs over this window. Holding wins.")
            if len(SW) and SW.iloc[0]["gain"] > 0 and SW.iloc[0]["p_better"] < 0.5:
                note(f"The best swap gains on average but has only a {SW.iloc[0]['p_better']:.0%} chance of doing better than "
                     "holding: the new name's average is lifted by a few large winners. You'd be trading a likely small result "
                     "for a less likely large one, which suits a trend system but means most single swaps look wrong.")
            note("New names are measured like the positions: the same plan, the same window, from the setup's own ledger trades "
                 "(the Simulation tab's look-alikes are the closer read for one signal). The gain charges selling the "
                 f"position and buying the new name ({2 * cost_bp:.0f} bp); the sale you'd make later either way isn't counted. "
                 "Taxes aren't in it. If you're short of risk budget rather than capital, a position at breakeven frees no risk "
                 "when sold.")
        if miss:
            note("On the Brief but without a ledger signal: " + ", ".join(m["ticker"] for m in miss) + ".")
    # ---- 4. one position up close
    sec("4 · One position up close")
    opts = list(good["ticker"])
    _sim_sanitize("pos_pick", opts)
    pk = st.selectbox("Position", opts, key="pos_pick")
    r = good[good["ticker"] == pk].iloc[0]
    c1, c2 = st.columns(2)
    with c1:
        show_chart(_pos_chart(P, r, rules))
    with c2:
        cs = dict(held)[pk]
        if cs:
            edges = np.linspace(-0.3, 0.6, 37)
            h_, _ = np.histogram(np.clip(cs["ret"], -0.299, 0.599), bins=edges, weights=cs["w"])
            dh = pd.DataFrame({"ret": (edges[:-1] + edges[1:]) / 2, "share": h_ / max(h_.sum(), 1e-12), "set": f"{pk}: hold"})
            if cands:
                bt, bs = max(cands, key=lambda x_: x_[1].get("er", -9) if x_[1] else -9)
                if bs:
                    h2, _ = np.histogram(np.clip(bs["ret"], -0.299, 0.599), bins=edges)
                    dh = pd.concat([dh, pd.DataFrame({"ret": (edges[:-1] + edges[1:]) / 2, "share": h2 / max(h2.sum(), 1),
                                                      "set": f"{bt}: buy (best new)"})])
            dom_ = list(dict.fromkeys(dh["set"]))
            show_chart(_alt(alt.Chart(dh).mark_line(interpolate="step-after", strokeWidth=2).encode(
                x=alt.X("ret:Q", title=f"Return over the next {H} sessions (clipped at -30% and +60%)", axis=alt.Axis(format="%")),
                y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("set:N", scale=alt.Scale(domain=dom_, range=[C_ACCENT, C_BLUE][:len(dom_)]),
                                legend=alt.Legend(orient="top", title=None, labelLimit=300))
            ).properties(title="Where the look-alike trades ended up"), 300))
        else:
            note("Too few ledger trades in this state to say what holding is worth.")
    bits = [f"{pk}: {POS_ACTIONS[r['action']]}. {r['why'][0].upper() + r['why'][1:]}."]
    bits.append(f"Entered {r['days']} sessions ago at {r['entry']:,.2f} with 1R = {r['R0']:,.2f} ({r['risk_pct']:.1f}%); "
                f"now {r['open_r']:+.2f}R, best {r['mfe_r']:+.2f}R, worst {r['mae_r']:+.2f}R.")
    if cs:
        bits.append(f"Look-alike trades in the same state returned {cs['er']:+.1%} over the next {H} sessions on average "
                    f"(90% band {cs['lo']:+.1%} to {cs['hi']:+.1%}); {cs['p_loss']:.0%} lost money, the bad case was "
                    f"{cs['p10']:+.1%} and the good case {cs['p90']:+.1%}.")
    note(" ".join(bits))


def render_positions_safe(cfg, ab, bench_bars, clim, bars) -> None:
    try:
        render_positions(cfg, ab, bench_bars, clim, bars)
    except Exception as e:
        warnbox(f"Positions: {type(e).__name__}: {e}")
