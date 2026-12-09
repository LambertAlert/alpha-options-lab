"""Stocks > Expectancy & Kelly tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    BRIEF_RISK, BRIEF_RISK_MULT, C_ACCENT, C_MUTED, EXP_FAMILY_COLOR, EXP_GATE_N, EXP_LADDER, LG_SETUPS, LG_UNI_LABEL,
    RK_SKIP, _alt, _exp_growth, _exp_hist, _n, exp_table, expectancy_map, expectancy_stats, gate_labels, kpi_html,
    kpi_row, lg_build_store, lg_nw, lg_rules_txt, lg_score, lg_state_params, line_chart, memo, note, pct, sec,
    show_chart, show_df, simulate_dated, warnbox,
)


EXP_GATES = {"parker": "Own equity curve vs its average (Parker)", "recent": "Last trades' expectancy (Soreide)"}


def bootstrap_sequences(r: np.ndarray, fs: Dict[str, float], n_trades: int = 100, sims: int = 2000,
                        seed: int = 13) -> pd.DataFrame:
    """Resample n_trades outcomes (with replacement) and bet each stake in `fs` in sequence: the spread of ending
    equity and of the worst drawdown along the way."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    rows = []
    if len(r) < 10:
        return pd.DataFrame()
    draw = np.random.default_rng(seed).choice(r, size=(sims, n_trades))
    for lab, f in fs.items():
        if not np.isfinite(f) or f <= 0:
            continue
        mult = np.maximum(1.0 + f * draw, 0.0)
        eq = np.cumprod(mult, axis=1)
        full = np.c_[np.ones(sims), eq]
        dd = np.max(1 - full / np.maximum.accumulate(full, axis=1), axis=1)
        end = eq[:, -1]
        rows.append({"stake": lab, "f": f, "median_end": float(np.median(end)), "p10_end": float(np.percentile(end, 10)),
                     "p90_end": float(np.percentile(end, 90)), "p_loss": float((end < 1).mean()),
                     "p_dd20": float((dd >= 0.20).mean()), "p_dd50": float((dd >= 0.50).mean()),
                     "med_dd": float(np.median(dd))})
    return pd.DataFrame(rows)


BRIEF_COND_ORDER = ["STRONG", "PULLBACK", "CHOPPY", "BOUNCING", "WEAK"]


EXP_COLS = {"verdict": "Verdict", "family": "Family", "setup": "Setup", "n": "Trades", "win": "Win rate",
            "be_win": "Breakeven win rate", "margin": "Margin", "avg_win": "Avg win (R)", "avg_loss": "Avg loss (R)",
            "payoff": "Payoff ratio", "er": "E[R]", "psr": "P(Sharpe > 0)", "dsr": "Deflated Sharpe", "kelly2": "Kelly, two outcomes", "kelly": "Kelly, full distribution",
            "shrink": "Shrink", "kelly_shrunk": "Kelly, shrunk", "open": "Open at once", "kelly_trade": "Shrunk Kelly per open trade",
            "half_share": "Half Kelly keeps", "g_double": "Growth at 2x Kelly", "skew": "Skew", "tail5": "Top 5% / net R",
            "big3": "Trades >= 3R", "streak": "Longest losing run", "dd_r": "Worst drawdown (R)"}


EXP_GUIDE = """
#### What this tab measures
A setup is worth what its **distribution of outcomes** is worth, not what its hit rate is. Every completed ledger trade
is in **R** (profit divided by the risk to the stop, after costs). From them:

* **Win rate** p, **average win** W and **average loss** L, **payoff ratio** b = W / L.
* **Breakeven win rate** = 1 / (1 + b). A setup above the curve on the expectancy map makes money; below it loses,
  however often it wins. Premium sellers live top left (high win rate, small payoff); trend followers and long calls
  bottom right.
* **Expectancy** E[R] = p W - (1 - p) L, the average R per trade.

#### Kelly, the Thorp way
Kelly (1956) stakes the fraction f of equity on 1R that maximizes the expected log of wealth. Thorp (1997) made it
practical, and this tab follows him:
* **Two outcomes**: f = p / L - (1 - p) / W. **Full distribution**: the f that maximizes the sample average of
  log(1 + f R), which counts every gap through a stop and every outsized winner.
* **Overbetting is costly**: growth peaks at Kelly and falls fast past it, to about zero at twice Kelly when
  outcomes are close to normal. **Half Kelly** keeps roughly three quarters of the growth with half the volatility.
* **Estimates are noisy**: the Baker-McHale shrink scales Kelly down by the uncertainty in the win rate, using one
  observation per signal date.
* **Positions overlap**: trades from one setup are often open together and share a bankroll, so the per-trade stake
  is the shrunk Kelly divided by the typical number open at once (an approximation that assumes they move together).

#### Gates and the ladder
* **Equity-curve gate (Parker, Unknown Market Wizards)**: take a setup's signal only while its running sum of R is at
  or above its 20-trade average. **Recent-trades gate (Soreide)**: cut risk when the last 10 closed trades lost on
  average. Both use only trades closed by the signal day.
* **Brief market condition**: the Brief's STRONG to WEAK read, rebuilt for every date from this universe's breadth.
* **Drawdown ladder (Dhaliwal)**: halve the stake at a 5% drawdown, halve again at 8%, stop at 15%; a stopped book
  restarts at quarter size when the setup's equity curve is back above its average.

#### Before you size it
Kelly takes the sample's edge at face value. The **Deflated Sharpe** column (from the Setup ledger, using its
**Other variants tried** count) says how likely that edge is to be real after all the setups and variants searched;
under about 0.95, size from a fraction of the shrunk Kelly, or not at all.

The numbers here describe the sample. Whether a gate or a condition really changes the edge is tested in the Setup
ledger: split the scoreboard by it and read the q-values and the holdout.
"""


def gate_compare(g: pd.DataFrame, labels: np.ndarray, horizon: int, cutoff: Optional[pd.Timestamp]) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """A setup's completed trades split by gate label: expectancy and Kelly per group, a per-date Newey-West t for
    the on-minus-off gap, and the same gap in the holdout."""
    g = g.assign(gate=labels)
    rows, mus = [], {}
    for lab in ("gate on", "gate off", "warming up"):
        x = g[g["gate"] == lab]
        if not len(x):
            continue
        s = expectancy_stats(x["r"].to_numpy(float), n_eff=x["date"].nunique())
        mu, se = lg_nw(x.groupby("date")["r"].mean().sort_index().to_numpy(), horizon)
        h_ = x[x["date"] >= cutoff] if cutoff is not None else x.iloc[0:0]
        mus[lab] = (mu, se, float(h_["r"].mean()) if len(h_) else np.nan)
        rows.append({"gate": lab, "n": s["n"], "win": s["win"], "be_win": s["be_win"], "payoff": s["payoff"], "er": s["er"],
                     "er_date": mu, "kelly_shrunk": s["kelly_shrunk"], "er_hold": mus[lab][2]})
    info = {"t": np.nan, "gap": np.nan, "gap_hold": np.nan}
    if "gate on" in mus and "gate off" in mus:
        (m1, s1, h1), (m0, s0, h0) = mus["gate on"], mus["gate off"]
        se = math.sqrt(_n(s1, np.nan) ** 2 + _n(s0, np.nan) ** 2)
        info = {"gap": m1 - m0, "t": (m1 - m0) / se if np.isfinite(se) and se > 0 else np.nan, "gap_hold": h1 - h0}
    return pd.DataFrame(rows), info


def cond_table(g: pd.DataFrame) -> pd.DataFrame:
    """A setup's trades by the Brief's market condition: expectancy, Kelly, and the stake multiplier the ledger
    implies (shrunk Kelly in the condition over shrunk Kelly overall) next to the Brief's own rule."""
    if "bcond" not in g:
        return pd.DataFrame()
    allk = expectancy_stats(g["r"].to_numpy(float), n_eff=g["date"].nunique())["kelly_shrunk"]
    rows = []
    for cond in BRIEF_COND_ORDER:
        x = g[g["bcond"] == cond]
        if not len(x):
            continue
        s = expectancy_stats(x["r"].to_numpy(float), n_eff=x["date"].nunique())
        rows.append({"condition": cond, "n": s["n"], "win": s["win"], "be_win": s["be_win"], "er": s["er"],
                     "kelly_shrunk": s["kelly_shrunk"],
                     "ledger_mult": (s["kelly_shrunk"] / allk) if allk and allk > 0 else np.nan,
                     "brief_mult": BRIEF_RISK_MULT[BRIEF_RISK[cond]]})
    return pd.DataFrame(rows)


def render_expectancy(cfg, ab, bench_bars, clim, bars) -> None:
    sec("Expectancy and Kelly: each setup's distribution of outcomes, and how much of it to bet")
    res = st.session_state.get("lg_res")
    if (not res or not res.get("runs")) and ab is not None:
        ph = st.empty()
        with ph.container():
            note("This tab reads the Setup ledger's trades. Build the ledger there, or here with its current settings.")
            go = st.button("Build the ledger with its current settings", key="ex_build")
        if go:
            fams, mset, prm, which, sig = lg_state_params()
            if fams:
                lg_build_store(cfg, ab, bench_bars, clim, bars, fams, mset, prm, which, sig)
            res = st.session_state.get("lg_res")
            if res and res.get("runs"):
                ph.empty()
    if not res or not res.get("runs"):
        if ab is None:
            warnbox("Load a universe of at least 10 names first.")
        with st.expander("What this tab measures"):
            st.markdown(EXP_GUIDE)
        return
    runs = res["runs"]
    keys = [k for k in ("list", "market") if k in runs]
    view = (st.radio("Universe", keys, horizontal=True, key="ex_view", format_func={"list": "Your list", "market": "Whole market"}.get)
            if len(keys) > 1 else keys[0])
    run = runs[view]
    ev = run["ev"]
    H = int(run["prm"]["horizon"])
    hold = float(st.session_state.get("lg_hold", 0.4))
    xtr = int(st.session_state.get("lg_dsr_extra", 0) or 0)
    sb, cutoff = memo(("lg_score", run["rid"], "none", hold, xtr), lambda: lg_score(ev, "none", hold, H, xtr))
    T = memo(("ex_table", run["rid"]), lambda: exp_table(ev))
    if T is None or T.empty:
        warnbox("No completed trades in the ledger.")
        return
    if sb is not None and len(sb):
        T = T.merge(sb[sb["split"] == "all"][[c_ for c_ in ("setup_id", "verdict", "psr", "dsr") if c_ in sb]],
                    on="setup_id", how="left")
    else:
        T["verdict"] = ""
    kc = cfg.get("kelly") or {}
    my_f = float(kc.get("max_loss", 0.02))
    tested = T[T["setup_id"] != "base:uptrend"]
    base = T[T["setup_id"] == "base:uptrend"]
    real = tested[~tested["setup_id"].isin(RK_SKIP)]
    above = int((tested["margin"] > 0).sum())
    best = real.sort_values("er", ascending=False).head(1)
    rp = run["prm"]
    kpi_row([kpi_html("Setups above breakeven", f"{above} of {len(tested)}", "win rate above 1 / (1 + payoff), after costs",
                      "good" if above else "bad"),
             kpi_html("Best expectancy", f"{_n(best['er'].iloc[0]):+.2f}R" if len(best) else "n/a",
                      (str(best["setup"].iloc[0]) + (f"; Deflated Sharpe {pct(best['dsr'].iloc[0])}"
                                                     if "dsr" in best and np.isfinite(_n(best["dsr"].iloc[0], np.nan)) else ""))
                      if len(best) else "",
                      "good" if len(best) and _n(best["dsr"].iloc[0] if "dsr" in best else np.nan, 0) >= 0.95 else ""),
             kpi_html("Baseline", f"{_n(base['er'].iloc[0]):+.2f}R" if len(base) else "n/a",
                      f"any uptrend name, win rate {pct(base['win'].iloc[0])}" if len(base) else "", "info"),
             kpi_html("Median shrunk Kelly", pct(float(tested.loc[tested["kelly_shrunk"] > 0, "kelly_shrunk"].median()), 1)
                      if (tested["kelly_shrunk"] > 0).any() else "0%", "of setups with an edge, per 1R"),
             kpi_html("Your stake", pct(my_f, 1), "max loss per trade (sidebar Kelly rules)"),
             kpi_html("Rules", lg_rules_txt(rp), f"{LG_UNI_LABEL.get(view, view)}; {rp['cost']:g} bp a side")])
    fams = [f for f in EXP_FAMILY_COLOR if f in set(T["family"])]
    pick_ = real[real["verdict"].isin(["PROVEN", "PROMISING"])].sort_values("er", ascending=False).head(4)
    if pick_.empty:
        pick_ = real.sort_values("er", ascending=False).head(3)
    show = pd.Series(T.index.isin(pick_.index), index=T.index)
    title = f"{above} of {len(tested)} setups sit above their breakeven win rate after costs"
    ch = expectancy_map(T, "family", fams, [EXP_FAMILY_COLOR[f] for f in fams], title, "setup", show)
    if ch is not None:
        show_chart(ch)
    note("Each dot is a setup: how often it wins against how much a win pays relative to a loss. The curve is the "
         "breakeven win rate 1 / (1 + payoff); dot size is the number of trades. A setup can win most of the time and still "
         "sit under the curve, or win a third of the time and sit well above it. Labels mark up to four PROVEN or "
         "PROMISING setups (or the three best expectancies); hover any dot for its numbers.")
    P_ = st.column_config.NumberColumn
    tab = T.sort_values(["margin"], ascending=False)[[c for c in EXP_COLS if c in T.columns]].rename(columns=EXP_COLS)
    show_df(tab, height=min(600, 40 + 35 * len(tab)), column_config={
        "Trades": P_(format="%d"), "Win rate": P_(format="percent"), "Breakeven win rate": P_(format="percent"),
        "Margin": P_(format="percent"), "Avg win (R)": P_(format="%.2f"), "Avg loss (R)": P_(format="%.2f"),
        "Payoff ratio": P_(format="%.2f"), "E[R]": P_(format="%+.2f"), "P(Sharpe > 0)": P_(format="percent"),
        "Deflated Sharpe": P_(format="percent"), "Kelly, two outcomes": P_(format="percent"),
        "Kelly, full distribution": P_(format="percent"), "Shrink": P_(format="%.2f"), "Kelly, shrunk": P_(format="percent"),
        "Open at once": P_(format="%.1f"), "Shrunk Kelly per open trade": P_(format="percent"),
        "Half Kelly keeps": P_(format="percent"), "Growth at 2x Kelly": P_(format="%+.4f"), "Skew": P_(format="%+.2f"),
        "Top 5% / net R": P_(format="percent"), "Trades >= 3R": P_(format="percent"), "Longest losing run": P_(format="%d"),
        "Worst drawdown (R)": P_(format="%.1f")})
    note("Kelly is the share of equity lost at a full 1R stop. 'Half Kelly keeps' is the share of full-Kelly growth that "
         "half the stake earns (Thorp: about three quarters). 'Growth at 2x Kelly' near or below zero is the cost of "
         "overbetting. 'Top 5% / net R' above 100% means the setup lives on rare big winners, so patience and position "
         "count matter more than the hit rate.")

    sec("One setup: its distribution of outcomes")
    opts = list(T.sort_values("er", ascending=False)["setup_id"])
    good_ = [s for s in opts if s in set(real[real["verdict"].isin(["PROVEN", "PROMISING"])]["setup_id"])]
    good_ = good_ or [s for s in opts if s in set(real["setup_id"])]
    sid = st.selectbox("Setup", opts, index=opts.index(good_[0]) if good_ else 0, key=f"ex_sid_{view}",
                       format_func=lambda s: LG_SETUPS[s][1])
    row = T[T["setup_id"] == sid].iloc[0]
    g = ev[(ev["setup"] == sid) & (ev["status"] == 0)].sort_values(["date", "ticker"])
    r = g["r"].to_numpy(float)
    kf, ks, kt = _n(row["kelly"], 0.0), _n(row["kelly_shrunk"], 0.0), _n(row["kelly_trade"], 0.0)
    kpi_row([kpi_html("Win rate vs breakeven", f"{pct(row['win'])} vs {pct(row['be_win'])}",
                      f"margin {_n(row['margin']) * 100:+.1f} points", "good" if _n(row["margin"]) > 0 else "bad"),
             kpi_html("Payoff ratio", f"{_n(row['payoff'], np.nan):.2f}", f"avg win {_n(row['avg_win']):.2f}R, avg loss {_n(row['avg_loss']):.2f}R"),
             kpi_html("Expectancy", f"{_n(row['er']):+.2f}R", f"median {_n(row['p50']):+.2f}R; skew {_n(row['skew'], np.nan):+.2f}",
                      "good" if _n(row["er"]) > 0 else "bad"),
             kpi_html("Kelly: full / shrunk", f"{pct(kf, 1)} / {pct(ks, 1)}", f"shrink {_n(row['shrink']):.2f} from {int(row['dates'])} signal dates"),
             kpi_html("Per open trade", pct(kt, 2), f"about {_n(row['open'], 1):.1f} open at once", "good" if kt > 0 else ""),
             kpi_html("Losing run / drawdown", f"{int(_n(row['streak']))} / {_n(row['dd_r'], np.nan):.1f}R",
                      "longest run of losers; worst fall of the running R")])
    c1, c2 = st.columns(2)
    with c1:
        show_chart(_exp_hist(g, f"Wins {pct(row['win'])} of {len(g):,} trades, {_n(row['avg_win']):.2f}R won vs "
                                f"{_n(row['avg_loss']):.2f}R lost"))
    with c2:
        marks = {"full Kelly": kf, "half Kelly": kf / 2, "2x Kelly": 2 * kf, "your stake": my_f}
        ch = _exp_growth(r, marks, "Growth peaks at Kelly and falls fast past it (Thorp)")
        if ch is not None:
            show_chart(ch)
    bs = memo(("ex_boot", run["rid"], sid, round(my_f, 4)),
              lambda: bootstrap_sequences(r, {"Full Kelly": kf, "Half Kelly": kf / 2, "Shrunk Kelly per open trade": kt,
                                              "Your stake": my_f, "Twice Kelly": 2 * kf}))
    if len(bs):
        show_df(bs, column_config={"f": P_("stake", format="percent"), "median_end": P_("median equity after 100", format="%.2fx"),
                                   "p10_end": P_("10th pct", format="%.2fx"), "p90_end": P_("90th pct", format="%.2fx"),
                                   "p_loss": P_("P(below start)", format="percent"), "p_dd20": P_("P(drawdown >= 20%)", format="percent"),
                                   "p_dd50": P_("P(drawdown >= 50%)", format="percent"), "med_dd": P_("median worst drawdown", format="percent")})
        note("100 trades drawn from this setup's own outcomes, 2,000 times, taken one after another. Full Kelly maximizes "
             "the median ending equity but carries deep drawdowns along the way (Thorp's warning); half Kelly gives up a "
             "little growth for much shallower falls; twice Kelly shows why overbetting is the error that matters.")

    sec("Gates: trade the setup only while it is working")
    c = st.columns([2, 1, 3])
    gmode = c[0].radio("Gate", list(EXP_GATES), key="ex_gate", format_func=EXP_GATES.get)
    gn = int(c[1].number_input("Trades in the window", 5, 100, EXP_GATE_N[gmode], 5, key=f"ex_gn_{gmode}"))
    labs_all = memo(("ex_gate", run["rid"], gmode, gn), lambda: gate_labels(ev, gmode, gn))
    gl = pd.Series(labs_all, index=ev.index).loc[g.index].to_numpy()
    gt, gi = gate_compare(g, gl, H, cutoff)
    if len(gt):
        tone = "good" if _n(gi["t"], 0) >= 2 and _n(gi["gap_hold"], 0) > 0 else ("bad" if _n(gi["t"], 0) <= -2 else "")
        kpi_row([kpi_html("E[R] gate on - off", f"{_n(gi['gap'], np.nan):+.2f}R" if np.isfinite(_n(gi["gap"], np.nan)) else "n/a",
                          f"per signal date, t {_n(gi['t'], np.nan):+.1f} (Newey-West)", tone),
                 kpi_html("Holdout gap", f"{_n(gi['gap_hold'], np.nan):+.2f}R" if np.isfinite(_n(gi["gap_hold"], np.nan)) else "n/a",
                          f"trades from {cutoff.date() if cutoff is not None else 'n/a'}"),
                 kpi_html("Share of trades gated off", pct(float((gl == "gate off").mean())), "skipped by the gate")])
        show_df(gt, column_config={"n": P_("trades", format="%d"), "win": P_("win rate", format="percent"),
                                   "be_win": P_("breakeven", format="percent"), "payoff": P_(format="%.2f"),
                                   "er": P_("E[R]", format="%+.2f"), "er_date": P_("E[R] per date", format="%+.2f"),
                                   "kelly_shrunk": P_("Kelly, shrunk", format="percent"), "er_hold": P_("E[R] holdout", format="%+.2f")})
        cum = g.assign(gate=gl, all=g["r"], gated=np.where(gl == "gate off", 0.0, g["r"]))
        cc = cum.groupby("date")[["all", "gated"]].sum().cumsum().reset_index()
        cc = cc.rename(columns={"all": "every trade", "gated": "gate applied"})
        line_chart(cc, "date", ["every trade", "gate applied"], 240, "Running sum of R: every trade vs gate applied",
                   colors=[C_MUTED, C_ACCENT])
        note("A gate earns its place only if the trades it skips were worse than the ones it keeps, with a t of 2 or more "
             "and the same sign in the holdout. The formal test with q-values is the Setup ledger split by the gate.")

    sec("By the Brief's market condition")
    ct = cond_table(g)
    if len(ct):
        cur = str(ev.loc[ev["date"] == ev["date"].max(), "bcond"].iloc[0]) if "bcond" in ev and len(ev) else ""
        show_df(ct, column_config={"n": P_("trades", format="%d"), "win": P_("win rate", format="percent"),
                                   "be_win": P_("breakeven", format="percent"), "er": P_("E[R]", format="%+.2f"),
                                   "kelly_shrunk": P_("Kelly, shrunk", format="percent"),
                                   "ledger_mult": P_("stake vs all (ledger)", format="%.2f"),
                                   "brief_mult": P_("Brief's rule", format="%.2f")})
        note(f"The Brief sizes full in STRONG, half in PULLBACK and CHOPPY, quarter in BOUNCING and WEAK. The ledger column "
             f"is what this setup's own trades imply (its shrunk Kelly in that condition over its shrunk Kelly overall). "
             f"Latest condition in the data: {cur or 'n/a'}. Kelly rules in the sidebar can apply the Brief's multiplier.")
    else:
        note("No market-condition labels on these trades; rebuild the ledger.")

    sec("Drawdown ladder: halve at 5%, again at 8%, stop at 15% (Dhaliwal)")
    c = st.columns([1, 1, 3])
    f_def = kt if kt > 0 else my_f
    f_in = c[0].number_input("Stake per trade, % of equity at a 1R loss", 0.01, 25.0, round(max(min(f_def, 0.25), 0.0001) * 100, 2),
                             0.05, key=f"ex_lad_f_{sid}") / 100.0
    resume_on = c[1].checkbox("Restart on the equity-curve gate", True, key="ex_lad_rs")
    pk = memo(("ex_gate", run["rid"], "parker", EXP_GATE_N["parker"]), lambda: gate_labels(ev, "parker"))
    resume = (pd.Series(pk, index=ev.index).loc[g.index].to_numpy() == "gate on") if resume_on else None
    plain = simulate_dated(g["date"], g["exit_date"], r, f_in)
    lad = simulate_dated(g["date"], g["exit_date"], r, f_in, EXP_LADDER, resume)
    kpi_row([kpi_html("Without the ladder", f"{pct(plain['cagr'], 1)} a year" if np.isfinite(_n(plain["cagr"], np.nan)) else f"{plain['final']:.2f}x",
                      f"worst drawdown {pct(plain['maxdd'])}; {plain['final']:.2f}x over {_n(plain['years'], 0):.1f} years",
                      "bad" if plain["maxdd"] >= 0.15 else ""),
             kpi_html("With the ladder", f"{pct(lad['cagr'], 1)} a year" if np.isfinite(_n(lad["cagr"], np.nan)) else f"{lad['final']:.2f}x",
                      f"worst drawdown {pct(lad['maxdd'])}; {lad['final']:.2f}x",
                      "good" if (lad["maxdd"] < plain["maxdd"] and _n(lad["cagr"], -9) >= _n(plain["cagr"], -9) - 0.02) else ""),
             kpi_html("Trades skipped", f"{lad['skipped']:,}", f"of {len(r):,}, while stopped"),
             kpi_html("Risk open at once", pct(f_in * _n(row["open"], 1), 1), f"stake x {_n(row['open'], 1):.1f} trades open on average",
                      "bad" if f_in * _n(row["open"], 1) > 0.10 else "")])
    if len(plain["dates"]):
        pth = pd.DataFrame({"date": plain["dates"], "no ladder": plain["path"], "ladder": lad["path"]})
        long_ = pth.melt("date", ["no ladder", "ladder"], var_name="series", value_name="equity")
        ch = alt.Chart(long_, title="Equity on one bankroll, overlapping trades included (log scale)").mark_line(strokeWidth=1.6).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("equity:Q", title="equity (start = 1)",
                    scale=alt.Scale(type="log", domain=[max(1e-3, float(long_["equity"].min()) * 0.97),
                                                        float(long_["equity"].max()) * 1.03], nice=False)),
            color=alt.Color("series:N", scale=alt.Scale(domain=["no ladder", "ladder"], range=[C_MUTED, C_ACCENT]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "series", alt.Tooltip("equity:Q", format=".3f")])
        show_chart(_alt(ch, 260))
    note("Every trade risks the stake on equity as of its signal date and books its R when it closes, so trades that "
         "overlap share the bankroll. The default stake is the shrunk Kelly per open trade. Log scale, so equal "
         "percentage moves look equal (CMT). Equity is marked only when trades close, so open losses inside a trade "
         "are not in the drawdown.")
    with st.expander("What this tab measures"):
        st.markdown(EXP_GUIDE)
