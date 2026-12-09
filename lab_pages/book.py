"""Book tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    BOOK_FILE, C_ACCENT, C_BLUE, C_GREEN, C_RED, C_TEXT, EXP_LADDER, PLAYBOOK, _alt, _n, atr_pct, bs_call, hero_html,
    kpi_html, kpi_row, load_book, md, note, path_scenarios, pct, save_book, sec, show_chart, show_df,
    stock_trade_returns,
)


def share_trade_R(bars: Dict[str, pd.DataFrame], names: List[str], stop_atr: float = 1.0, tgt_atr: float = 2.0,
                  hold: int = 5, mu_h: float = 0.0, max_names: int = 25) -> np.ndarray:
    """Pooled outcomes in R (multiples of the stop distance): -1 at the stop, worse on gaps."""
    out = []
    for t in names[:max_names]:
        df = bars.get(t)
        if df is None or len(df) < 120:
            continue
        a = atr_pct(df)
        stop, tgt = stop_atr * a, tgt_atr * a
        if not (0 < stop < 0.5):
            continue
        hv = _n(np.log(df["close"]).diff().iloc[-20:].std() * math.sqrt(252), 0.3)
        sc = path_scenarios(df, hold, hv, mu_h, "zero")
        if sc is None:
            continue
        r, _ = stock_trade_returns(sc, stop, tgt)
        out.append(r / stop)
    return np.concatenate(out) if out else np.array([])


def default_option_R(dte: int = 30, iv: float = 0.35, n: int = 20000) -> np.ndarray:
    """ATM / +1 sd call spread priced and settled on the same lognormal: a zero-edge
    baseline, so the simulator shows the cost of variance alone."""
    S, T = 100.0, dte / 365.0
    k1, k2 = S, S * math.exp(iv * math.sqrt(T))
    cost = float(bs_call(S, k1, T, iv) - bs_call(S, k2, T, iv))
    z = np.random.default_rng(5).standard_normal(n)
    ST = S * np.exp(-0.5 * iv * iv * T + iv * math.sqrt(T) * z)
    pay = np.clip(ST - k1, 0, k2 - k1)
    return (pay - cost) / cost


def simulate_book(R_sh: np.ndarray, R_op: np.ndarray, opt_share: float, risk_sh: float, risk_op: float,
                  n_sh: int, n_op: int, months: int = 12, sims: int = 2000, breaker=None,
                  rebalance: str = "none", seed: int = 7) -> Dict[str, Any]:
    """risk_sh = fraction of the share sleeve risked to the stop per trade; risk_op =
    fraction of the options sleeve spent as premium per trade. Returns month-end paths.
    breaker: None, a drawdown below which risk is halved, or "ladder" (Dhaliwal: half at 5%, quarter at 8%, no new
    trades for the rest of the month at 15%, then quarter size while still 15% down)."""
    rng = np.random.default_rng(seed)
    Es = np.full(sims, 1.0 - opt_share)
    Eo = np.full(sims, opt_share)
    peak = np.ones(sims)
    maxdd = np.zeros(sims)
    tot_path, s_path, o_path = [np.ones(sims)], [Es.copy()], [Eo.copy()]
    per_month = ["s"] * n_sh + ["o"] * n_op
    hit_m = np.full(sims, -1)
    for m in range(months):
        order = rng.permutation(per_month) if per_month else []
        for kind in order:
            tot = Es + Eo
            if isinstance(breaker, str) and breaker == "ladder":
                dd = 1.0 - tot / peak
                deep = dd >= EXP_LADDER[-1][0]
                hit_m = np.where(deep & (hit_m < 0), m, np.where(deep, hit_m, -1))
                mult = np.select([deep & (hit_m == m), deep, dd >= EXP_LADDER[1][0], dd >= EXP_LADDER[0][0]],
                                 [0.0, EXP_LADDER[1][1], EXP_LADDER[1][1], EXP_LADDER[0][1]], 1.0)
            else:
                mult = np.where((breaker is not None) & (tot <= peak * (1 - (breaker or 0))), 0.5, 1.0)
            if kind == "s" and len(R_sh):
                Es = Es + Es * risk_sh * mult * rng.choice(R_sh, sims)
                Es = np.maximum(Es, 0.0)
            elif kind == "o" and len(R_op):
                Eo = Eo + Eo * risk_op * mult * rng.choice(R_op, sims)
                Eo = np.maximum(Eo, 0.0)
            tot = Es + Eo
            peak = np.maximum(peak, tot)
            maxdd = np.maximum(maxdd, 1 - tot / peak)
        if rebalance == "monthly" or (rebalance == "quarterly" and (m + 1) % 3 == 0):
            tot = Es + Eo
            Es, Eo = tot * (1 - opt_share), tot * opt_share
        tot_path.append(Es + Eo)
        s_path.append(Es.copy())
        o_path.append(Eo.copy())
    tot = np.array(tot_path)
    return {"total": tot, "shares": np.array(s_path), "options": np.array(o_path), "maxdd": maxdd,
            "final": tot[-1] - 1, "opt_sleeve_dd": 1 - np.array(o_path).min(axis=0) / max(opt_share, 1e-9)}


def book_stress(pos: pd.DataFrame, betas: Dict[str, float], capital: float) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Open risk by sleeve and the loss in overnight market gaps (stops do not fill
    inside a gap; options lose at most their max loss)."""
    p = pos.copy()
    for c in ("shares", "entry", "stop", "opt_max_loss", "opt_dollar_delta"):
        p[c] = pd.to_numeric(p.get(c), errors="coerce")
    p["beta"] = p["ticker"].map(lambda t: _n(betas.get(str(t).upper()), 1.0))
    sh = p[p["sleeve"] == "shares"].copy()
    op = p[p["sleeve"] == "options"].copy()
    sh["value"] = sh["shares"].fillna(0) * sh["entry"].fillna(0)
    sh["risk"] = (sh["shares"].fillna(0) * (sh["entry"] - sh["stop"]).clip(lower=0)).fillna(0)
    op["risk"] = op["opt_max_loss"].fillna(0)
    rows = []
    for gap in (0.0, -0.05, -0.10, -0.20):
        if gap == 0:
            s_loss = float(sh["risk"].sum())
            o_loss = float(op["risk"].sum())
            label = "every stop and max loss hit"
        else:
            s_loss = float((sh["value"] * sh["beta"] * -gap).sum())
            dd = op["opt_dollar_delta"]
            o_loss = float(np.where(dd.notna(), np.minimum(op["risk"], dd.abs() * op["beta"] * -gap), op["risk"]).sum())
            label = f"market gaps {gap:.0%} overnight"
        rows.append({"scenario": label, "shares": s_loss, "options": o_loss, "total": s_loss + o_loss,
                     "pct_capital": (s_loss + o_loss) / capital if capital else np.nan})
    heat = {"shares_risk": float(sh["risk"].sum()) / capital if capital else np.nan,
            "options_risk": float(op["risk"].sum()) / capital if capital else np.nan,
            "shares_gross": float(sh["value"].sum()) / capital if capital else np.nan,
            "shares_beta_gross": float((sh["value"] * sh["beta"]).sum()) / capital if capital else np.nan}
    return pd.DataFrame(rows), heat


def render_book(cfg, ab, bars, clim, mand, fm) -> None:
    md(hero_html("TWO SLEEVES", C_ACCENT, "An options bucket for convex, vol-aware bets; a share bucket with stops",
                 "Size shares by the distance to the stop and options by premium. Keep the options bucket separate so its "
                 "worst case is the bucket itself, and let the share sleeve carry the trend with stops you can move."))
    k = cfg["kelly"]
    sec("Allocation and per-trade risk")
    c = st.columns(6)
    capital = c[0].number_input("Capital ($)", 1000.0, 1e9, float(k["bankroll"]), 5000.0, key="bk_cap")
    opt_share = c[1].slider("Options sleeve", 0.0, 0.6, float(min(k["sleeve"], 0.6)), 0.05, key="bk_opt",
                            help="Your debit sleeve cap from the Kelly rules is the default.")
    risk_sh = c[2].number_input("Shares: risk per trade, % of share sleeve", 0.1, 5.0, 1.0, 0.1, key="bk_rs") / 100
    risk_op = c[3].number_input("Options: premium per trade, % of options sleeve", 1.0, 50.0, 7.5, 0.5, key="bk_ro") / 100
    n_sh = int(c[4].number_input("Share trades / month", 0, 40, 8, key="bk_ns"))
    n_op = int(c[5].number_input("Option trades / month", 0, 40, 4, key="bk_no"))
    c = st.columns(4)
    rebalance = c[0].radio("Rebalance sleeves", ["none", "quarterly", "monthly"], horizontal=True, key="bk_reb",
                           help="none: the options bucket can only lose itself.")
    dd_rule = c[1].radio("Drawdown rule", ["breaker", "ladder", "none"], key="bk_dd", horizontal=True,
                         format_func={"breaker": "Halve below", "ladder": "Ladder 5/8/15", "none": "None"}.get,
                         help="Ladder (Dhaliwal, Unknown Market Wizards): half size at a 5% drawdown, quarter at 8%, no new "
                              "trades for the rest of the month at 15%, then quarter size while still 15% down.")
    breaker_on = dd_rule != "none"
    breaker = c[1].number_input("Halve risk below this drawdown", 0.02, 0.5, 0.10, 0.01, key="bk_brk", disabled=dd_rule != "breaker")
    if dd_rule == "ladder":
        breaker = "ladder"
    opt_src = c[2].radio("Option trade outcomes", ["lab", "baseline"], key="bk_osrc",
                         format_func={"lab": "Strategy lab structure", "baseline": "Zero-edge call spread"}.get)
    sl = st.session_state.get("sl_res")
    struct = None
    if opt_src == "lab" and sl:
        opts_ = [e["structure"] for e in sl["evals"]]
        pref = "Bull call spread ATM / +1sd"
        struct = c[3].selectbox("Structure", opts_, index=opts_.index(pref) if pref in opts_ else 0, key="bk_struct",
                                help="Outcomes inherit the lab's physical model and directional edge.")
    elif opt_src == "lab":
        c[3].caption("Build a structure in Options > Strategy lab first; using the zero-edge baseline.")
    kpi_row([kpi_html("Share sleeve", f"${capital * (1 - opt_share):,.0f}", f"risk per trade ${capital * (1 - opt_share) * risk_sh:,.0f} to the stop"),
             kpi_html("Options sleeve", f"${capital * opt_share:,.0f}", f"premium per trade ${capital * opt_share * risk_op:,.0f}"),
             kpi_html("Worst case, options", pct(opt_share), "of capital if every option expires worthless (no rebalance)", "warn"),
             kpi_html("Per-trade risk, % of capital", f"{(1 - opt_share) * risk_sh * 100:.2f}% / {opt_share * risk_op * 100:.2f}%",
                      "shares / options", "bad" if max((1 - opt_share) * risk_sh, opt_share * risk_op) > k["max_loss"] else "")])
    if st.button("Simulate the book", key="bk_go"):
        snap = ab["snap"] if ab else pd.DataFrame()
        names = (st.session_state.get("screener_names") or list(snap["composite"].dropna().sort_values(ascending=False).index[:25])
                 if len(snap) else [])
        with st.spinner("Building trade outcomes"):
            R_sh = share_trade_R(bars, names)
            if opt_src == "lab" and sl and struct:
                e = next(x for x in sl["evals"] if x["structure"] == struct)
                R_op = e["pnl"] / max(e["max_loss"], 1e-9)
                op_label = f"{sl['tk']} {struct}"
            else:
                R_op = default_option_R()
                op_label = "zero-edge ATM/+1sd call spread"
            mixes = sorted(set([0.0, 0.1, 0.2, 0.3, 0.5, round(opt_share, 2)]))
            out = {}
            for m_ in mixes:
                out[m_] = simulate_book(R_sh, R_op, m_, risk_sh, risk_op, n_sh, n_op, 12, 1500,
                                        breaker if breaker_on else None, rebalance)
        st.session_state["bk_res"] = {"out": out, "R_sh": R_sh, "R_op": R_op, "op_label": op_label, "sel": round(opt_share, 2),
                                      "n_names": len(names)}
    res = st.session_state.get("bk_res")
    if res:
        out, sel = res["out"], res["sel"]
        rows = []
        for m_, r in out.items():
            rows.append({"options sleeve": m_, "median return": float(np.median(r["final"])),
                         "5th pct return": float(np.percentile(r["final"], 5)), "median max DD": float(np.median(r["maxdd"])),
                         "95th pct max DD": float(np.percentile(r["maxdd"], 95)), "P(max DD > 20%)": float((r["maxdd"] > 0.20).mean()),
                         "P(options sleeve -50%)": float((r["opt_sleeve_dd"] >= 0.5).mean()) if m_ > 0 else 0.0})
        tab = pd.DataFrame(rows)
        Rs, Ro = res["R_sh"], res["R_op"]
        kpi_row([kpi_html("Share trades (R)", f"{np.mean(Rs):+.2f} R avg" if len(Rs) else "none",
                          f"win {np.mean(Rs > 0):.0%}, worst {np.min(Rs):.1f} R; {res['n_names']} names" if len(Rs) else "load a universe"),
                 kpi_html("Option trades (per $ premium)", f"{np.mean(Ro):+.2f}", f"win {np.mean(Ro > 0):.0%}; {res['op_label']}"),
                 kpi_html("Simulated", "12 months x 1,500 paths", "trades drawn with replacement from the outcomes above")])
        P_ = st.column_config.NumberColumn
        show_df(tab, column_config={k_: P_(format="percent") for k_ in tab.columns})
        c1, c2 = st.columns(2)
        with c1:
            d = pd.concat([pd.DataFrame({"options sleeve": f"{m_:.0%}", "max drawdown": r["maxdd"]}) for m_, r in out.items()])
            ch = alt.Chart(d, title="Max drawdown over 12 months by options sleeve size").mark_boxplot(extent=1.5, size=26, color=C_ACCENT).encode(
                x=alt.X("options sleeve:N", sort=None), y=alt.Y("max drawdown:Q", axis=alt.Axis(format="%")))
            show_chart(_alt(ch, 320))
        with c2:
            fr = tab.assign(label=tab["options sleeve"].map(lambda v: f"{v:.0%}"))
            ch = alt.Chart(fr, title="Return vs bad-case drawdown").mark_circle(size=140, color=C_BLUE).encode(
                x=alt.X("95th pct max DD:Q", axis=alt.Axis(format="%")), y=alt.Y("median return:Q", axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("options sleeve:Q", format=".0%"), alt.Tooltip("median return:Q", format=".1%"),
                         alt.Tooltip("95th pct max DD:Q", format=".1%")])
            lab = alt.Chart(fr).mark_text(dx=12, color=C_TEXT).encode(x="95th pct max DD:Q", y="median return:Q", text="label")
            show_chart(_alt(alt.layer(ch, lab), 320))
        r = out.get(sel) or out[min(out, key=lambda v: abs(v - sel))]
        q = lambda arr, p_: np.percentile(arr, p_, axis=1)
        months = np.arange(r["total"].shape[0])
        fan = pd.DataFrame({"month": months, "p5": q(r["total"], 5), "p25": q(r["total"], 25), "median": q(r["total"], 50),
                            "p75": q(r["total"], 75), "p95": q(r["total"], 95),
                            "shares sleeve (median)": np.median(r["shares"], axis=1), "options sleeve (median)": np.median(r["options"], axis=1)})
        band1 = alt.Chart(fan).mark_area(opacity=0.15, color=C_ACCENT).encode(x="month:Q", y=alt.Y("p5:Q", title="equity (start = 1)"), y2="p95:Q")
        band2 = alt.Chart(fan).mark_area(opacity=0.25, color=C_ACCENT).encode(x="month:Q", y="p25:Q", y2="p75:Q")
        lines = fan.melt("month", ["median", "shares sleeve (median)", "options sleeve (median)"], var_name="series", value_name="equity")
        ln = alt.Chart(lines, title=f"Equity fan, options sleeve {sel:.0%} (5-95% and 25-75% bands)").mark_line(strokeWidth=2).encode(
            x="month:Q", y="equity:Q", color=alt.Color("series:N", scale=alt.Scale(range=[C_ACCENT, C_GREEN, C_BLUE]),
                                                       legend=alt.Legend(orient="top", title=None)))
        show_chart(_alt(alt.layer(band1, band2, ln), 320))
        note("Options trades are drawn from the structure's own P&L distribution per dollar of premium; share trades from "
             "stop/target paths on your screener names. Because the options bucket is separate, the worst options outcome is "
             "the bucket, while the share sleeve's drawdown is governed by stops and gaps. Zero edge on both sides still "
             "loses to variance and gaps: the simulator shows the cost of trading without an edge as well as the payoff with one.")
    sec("Open positions: heat and stress")
    pos = load_book()
    ed = st.data_editor(pos, num_rows="dynamic", key="bk_pos", hide_index=True, column_config={
        "sleeve": st.column_config.SelectboxColumn(options=["shares", "options"], required=True),
        "opt_max_loss": st.column_config.NumberColumn("option max loss $"),
        "opt_dollar_delta": st.column_config.NumberColumn("option $ delta", help="Optional: dollar delta of the option position.")})
    if st.button("Save positions", key="bk_save"):
        save_book(ed)
        st.caption(f"Saved {len(ed)} rows to {BOOK_FILE.name}.")
    betas = {}
    if fm is not None and len(fm) and "beta" in fm:
        betas = fm["beta"].to_dict()
    stress, heat = book_stress(ed, betas, capital)
    kpi_row([kpi_html("Share open risk", pct(heat["shares_risk"], 2), "to the stops, % of capital",
                      "bad" if heat["shares_risk"] > 0.06 else ""),
             kpi_html("Options premium at risk", pct(heat["options_risk"], 2), f"cap {pct(opt_share)} of capital",
                      "bad" if heat["options_risk"] > opt_share else ""),
             kpi_html("Share gross / beta-adjusted", f"{pct(heat['shares_gross'])} / {pct(heat['shares_beta_gross'])}", "exposure, % of capital")])
    long = stress.melt("scenario", ["shares", "options"], var_name="sleeve", value_name="loss")
    ch = alt.Chart(long, title="Loss by scenario and sleeve").mark_bar().encode(
        y=alt.Y("scenario:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)), x=alt.X("loss:Q", title="$ loss", stack=True),
        color=alt.Color("sleeve:N", scale=alt.Scale(domain=["shares", "options"], range=[C_GREEN, C_ACCENT]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["scenario", "sleeve", alt.Tooltip("loss:Q", format="$,.0f")])
    lim = alt.Chart(pd.DataFrame({"x": [capital * 0.10]})).mark_rule(color=C_RED, strokeDash=[4, 3]).encode(x="x:Q")
    show_chart(_alt(alt.layer(ch, lim), 220))
    note("Stops do not fill inside an overnight gap, so the share sleeve's real worst case is its beta-adjusted gross times "
         "the gap, not its stop risk. The options sleeve can never lose more than its premium, which is why it is the "
         "sleeve to hold through events and the share sleeve is the one to cut when the cluster turns ACTIVE. The red line "
         "is a 10% capital loss. Judge risk by consequence, not probability: would the book survive the 20% gap?")
    sec("Playbook: which sleeve for which setup")
    vr = st.session_state.get("vol_res") or []
    spy = next((r for r in vr if r["sym"] == "SPY"), None)
    state = "fair"
    if spy and spy.get("iv30") and spy.get("hv20"):
        lv = math.log(spy["iv30"] / spy["hv20"]) if spy["hv20"] > 0 else 0
        state = "cheap" if lv < 0 else ("rich" if lv > 0.15 else "fair")
    cl = mand["last"]["cluster"] if mand else "n/a"
    note(f"Today: SPY vol is {state.upper()} (VRP from Market > Vol & sentiment{'' if spy else ', not run yet: assuming fair'}); "
         f"SPY cluster {cl}. The highlighted column is today's.")
    pb = pd.DataFrame(PLAYBOOK, columns=["setup", "vol cheap (VRP < 0)", "vol fair", "vol rich (VRP > 0.15)", "risk style"])
    col = {"cheap": "vol cheap (VRP < 0)", "fair": "vol fair", "rich": "vol rich (VRP > 0.15)"}[state]
    show_df(pb[["setup", col, "risk style"]].rename(columns={col: f"TODAY: {col}"}), height=300)
    with st.expander("All three vol states"):
        show_df(pb, height=300)
