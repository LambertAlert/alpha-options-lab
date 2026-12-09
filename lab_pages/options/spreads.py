"""Options > Bull spreads and Bear spreads tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import re
import zlib
from datetime import date
from typing import Any, Dict, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    AV_SIM_DEFAULTS, AuDemo, AuMassive, BL_GROUP_RS, BL_LEAD_RS, BL_MA, BR_DEFAULTS, BR_FL_OFF, BR_FL_RS, BR_RATE,
    BR_SIDE, BR_WARMUP, C_ACCENT, C_BLUE, C_MUTED, C_TEXT, HS_PB_T, LG_VERDICT_COLOR, PlanError, UNIVERSE_DAYS, _alt,
    _av_sim_view, _br_side, _lg_market_ok, _n, au_level, au_prices, au_run, au_save, au_setups, au_shape, av_bs_iv,
    av_eval_structure, av_signal, av_simulate, br_candidates, br_former_list, br_list_panel, br_live_read,
    br_live_structures, br_pricer_compare, br_reprice, br_run, br_save, br_save_former, br_score, br_setup_info,
    br_with_pricer, get_bars, hs_calibrate, hs_event_params, hs_load, hs_load_points, hs_price, industry_rs_panels,
    kpi_html, kpi_row, lg_demo_market, lg_market_panel, memo, note, pct, resolve_groups, sec, session_phase,
    show_chart, show_df, warnbox,
)


BR_SHORT = {"br:fl_rally_fail": "Failed rally into the 50-day", "br:fl_break50": "First 50-day break on volume",
            "br:fl_mrv": "MRV overbought, topped leader", "br:mrv_fade": "MRV overbought, downtrend",
            "br:ep_down": "Negative EP gap", "br:dc20_dn": "Stage 4 20-day low", "base:downtrend": "Baseline: any downtrend",
            "br:luk_fade": "Luk fade: EMA rejection, market pullback", "br:ema_reject": "EMA rejection, any market",
            "bl:pullback_ma": f"Pullback to the {BL_MA}-day holds", "bl:breakout55": "55-day high on volume",
            "bl:group_dip": "MRV oversold, leader in a leading group", "bl:lead_mrv": "MRV oversold, RS leader",
            "bl:mrv_dip": "MRV oversold, uptrend", "bl:ep_up": "Positive EP gap", "bl:dc20_up": "Stage 2 20-day high",
            "base:uptrend": "Baseline: any uptrend"}


BR_VERDICT_ORDER = ["PROVEN", "PROMISING", "NOISE", "THIN", "NEGATIVE", "BASELINE"]


def hs_shape_iv(pts: pd.DataFrame, atm: float, hs: Dict[str, float], skew: float, r: float = BR_RATE) -> Tuple[np.ndarray, np.ndarray]:
    """What each ledger pricer says the smile is, at the name's own market ATM level (so only the shape differs): the
    fixed skew, iv x (1 - skew x ln(K/S)), and the pooled Heston shape priced at each quote's expiry."""
    S = pts["spot"].to_numpy(float)
    K, T, call = pts["K"].to_numpy(float), pts["T"].to_numpy(float), pts["call"].to_numpy(bool)
    flat = atm * np.clip(1 - float(skew) * np.log(K / S), 0.5, 2.0)
    hp = hs_event_params(np.full(len(K), atm), T, r, hs, S)
    px = hs_price(S, K, T, r, call, hp["v0"], hp["kappa"], hp["theta"], hp["xi"], hp["rho"])
    return flat, av_bs_iv(px, S, K, T, r, call)


BR_PRICERS = {"flat": "Black-Scholes, fixed put skew", "heston": "Heston, fitted to today's chains"}


BR_SPLITS = {"none": "No split", "cycle": "SPY cycle (50/200-day)", "year": "Calendar year",
             "mrv": "Mean-reversion percentile at the signal (thirds)", "topped": "Topped former leader or not",
             "lead": "RS leader (80+) or not", "group": "Group RS at the signal (thirds; your list only)"}


BR_SIDE_SPLITS = {"bear": ["none", "cycle", "year", "mrv", "topped"], "bull": ["none", "cycle", "year", "mrv", "lead", "group"]}


# ── the tabs ───────────────────────────────────────────────────────────────────────────────────────────────────────
def br_params(ss, side: str = "bear") -> Dict[str, Any]:
    K = BR_SIDE[side]["key"]
    return {"side": side, "horizon": int(ss[f"{K}h"]), "cooldown": int(ss[f"{K}cd"]), "min_price": float(ss[f"{K}px"]),
            "min_dv": float(ss[f"{K}dv"]), "mode": ss[f"{K}mode"], "win": 1, "tgt": float(ss[f"{K}tgt"]), "cap": 3.0,
            "cost": float(ss[f"{K}stock_bp"]), "iv_mult": float(ss[f"{K}ivm"]), "skew": float(ss[f"{K}skew"]),
            "opt_cost": float(ss[f"{K}cost"]) / 100.0, "mrv_thr": float(ss[f"{K}mrv"]), "base_step": 5,
            "cc_short": ss.get(f"{K}cc", "stop"), "warmup": BR_WARMUP} | (
        br_with_pricer({}, "heston") if ss.get(f"{K}pricer", "flat") == "heston" else {"pricer": "flat"})


def br_build(cfg, ab, bench_bars, clim, bars, prm: Dict[str, Any], which: str) -> Dict[str, Any]:
    ss = st.session_state
    side = _br_side(prm)
    K = BR_SIDE[side]["key"]
    spy = bench_bars["SPY"]["close"] if "SPY" in bench_bars else None
    ptup = tuple(sorted(prm.items()))
    prog = st.progress(0.0, text=f"{BR_SIDE[side]['title']} ledger")
    out: Dict[str, Any] = {"which": which, "notes": [], "added": []}
    try:
        if which == "list":
            fl = br_former_list() if side == "bear" else pd.DataFrame(columns=["ticker"])
            P, added = memo((f"{K}panel", ab["asof"], tuple(ab["P"]["close"].columns[:3]), len(ab["P"]["close"].columns),
                             tuple(fl["ticker"]), side), lambda: br_list_panel(cfg, ab, with_former=side == "bear"))
            out["added"] = added
            extra = None
            if side == "bull":                     # industry RS (Moskowitz & Grinblatt) from the universe's groups
                try:
                    grp, _ = resolve_groups(cfg["uni"], int(cfg.get("min_group", 5)))
                    cols_ = tuple(P["close"].columns)
                    extra = {"ind_rs": memo(("ind_rs", zlib.crc32(','.join(cols_).encode()), ab["asof"], len(grp)),
                                            lambda: industry_rs_panels(P["close"], grp))["ind_rs"]}
                except Exception:
                    extra = None
            label = "Your list + former leaders" if side == "bear" else "Your list"
            rid = (f"{K}run", "list", ab["asof"], P["close"].shape, zlib.crc32(",".join(P["close"].columns).encode()), ptup,
                   extra is not None)
            out["run"] = memo(rid, lambda: br_run(P, spy, clim, prm, label, prog, extra=extra))
            out["gone"] = set()
        else:
            ok, how = _lg_market_ok(cfg)
            if not ok:
                out["notes"].append(how)
                return out
            n_sess = int(ss.get("lg_nsess", 1000))
            mpx, mdv = float(ss.get("lg_px", 10.0)), float(ss.get("lg_dv", 10.0))
            mkey = ("lg_mkt", how, date.today().isoformat(), session_phase(), n_sess, mpx, mdv, len(bars) if how == "demo" else 0)
            mk = memo(mkey, (lambda: lg_market_panel(n_sess, cfg["key"], mpx, mdv, prog)) if how == "massive"
                      else (lambda: lg_demo_market(bars)))
            if mk is None:
                out["notes"].append("Not enough grouped daily bars came back to build the market panel.")
                return out
            rid = (f"{K}run", "market", repr(mkey), ptup)
            out["run"] = memo(rid, lambda: br_run(mk["P"], spy, clim, prm, "Whole market", prog))
            out["gone"] = mk["gone"]
            out["mlabel"] = mk["label"]
    finally:
        prog.empty()
    return out


def render_bear(cfg, ab, bars, bench_bars, clim) -> None:
    render_spreads_side(cfg, ab, bars, bench_bars, clim, "bear")


def render_bull(cfg, ab, bars, bench_bars, clim) -> None:
    render_spreads_side(cfg, ab, bars, bench_bars, clim, "bull")


def render_spreads_side(cfg, ab, bars, bench_bars, clim, side: str) -> None:
    ss = st.session_state
    sd = BR_SIDE[side]
    K = sd["key"]
    bull = side == "bull"
    for k_, v_ in BR_DEFAULTS.items():
        ss.setdefault(f"{K}{k_}", v_)
    if f"_{K}ivm_next" in ss:                            # the audit's "use the prints' multiple", set before the widget
        ss[f"{K}ivm"] = ss.pop(f"_{K}ivm_next")
    P_ = st.column_config.NumberColumn
    word = sd["word"]
    if ab is None:
        warnbox(f"Load a universe first: the {side} ledger runs on your list or the whole market.")
        return
    sec(f"{sd['title']}: {word} setups in R, then short-dated spreads on the same paths")
    c = st.columns([1.6, 1.1, 0.9, 1.4])
    c[0].radio("Universe", ["list", "market"], key=f"{K}uni", horizontal=True,
               format_func={"list": "Your list + former leaders" if not bull else "Your list", "market": "Whole market"}.get)
    c[1].radio("Spread life (sessions)", [3, 5, 10], key=f"{K}h", horizontal=True,
               help="3 sessions is about 4 calendar days to expiry, 5 about a week, 10 about two weeks. It is also the "
                    "share trade's time limit.")
    c[2].number_input("Target (R)", 0.5, 5.0, step=0.25, key=f"{K}tgt")
    c[3].radio(f"{word.capitalize()} entry", ["next_open", "trigger"], key=f"{K}mode", horizontal=True,
               format_func={"next_open": "Next open",
                            "trigger": "Over the signal-day high" if bull else "Under the signal-day low"}.get)
    cc = st.columns([1, 1, 2])
    with cc[0].popover("Settings"):
        st.number_input("Cooldown between signals on a name (sessions)", 1, 30, step=1, key=f"{K}cd")
        st.number_input(f"Mean-reversion percentile counted as {'oversold (top' if bull else 'overbought (bottom'} N%)",
                        1.0, 50.0, step=1.0, key=f"{K}mrv",
                        help="The mean-reversion category (alphas #4, #24, #30) ranked across names each day: the top of "
                             "the ranking is the deepest dip, the bottom the most stretched up.")
        st.number_input("IV as a multiple of 20-day realized vol", 0.6, 2.5, step=0.05, key=f"{K}ivm",
                        help="Options Starter keeps only two years of option bars (trades, no quotes), shorter than the "
                             "ledger's history, so every past signal's options are priced at this multiple of the "
                             "stock's realized vol then. Section 6 checks it against the real prints.")
        st.number_input("Put skew (IV change per unit of ln strike/spot)", 0.0, 2.0, step=0.1, key=f"{K}skew")
        st.radio("Option pricer", list(BR_PRICERS), key=f"{K}pricer", format_func=BR_PRICERS.get,
                 help="Heston prices each leg with the smile fitted to today's chains (section 5), at the same "
                      "at-the-money level, so only the smile differs. Fit it first; until then it uses default "
                      "parameters. About twice as slow to build.")
        st.number_input("Option half-spread, % of price", 0.0, 15.0, step=0.5, key=f"{K}cost")
        st.number_input("Stock cost, bp per side", 0.0, 100.0, step=1.0, key=f"{K}stock_bp")
        st.radio(f"{sd['credit']}: short strike", ["stop", "entry"], key=f"{K}cc", horizontal=True,
                 format_func={"stop": "At the stop (paid if it can't get back through)",
                              "entry": f"First strike {'under' if bull else 'over'} the entry (directional)"}.get)
        st.number_input("Minimum price", 1.0, 100.0, step=1.0, key=f"{K}px")
        st.number_input("Minimum 20-day dollar volume ($M)", 0.5, 500.0, step=0.5, key=f"{K}dv")
        st.number_input("Holdout share of dates", 0.1, 0.6, step=0.05, key=f"{K}hold")
    if not bull:
        with cc[1].popover(f"Former leaders file ({len(br_former_list())})"):
            fl_ = br_former_list()
            note(f"{len(fl_)} names in data/former_leaders.csv. They're added to your list's universe so names that dropped "
                 "off your weekly screen are still scored. Build the file from your repo's history with "
                 "former_leaders_from_git.py, or add names here.")
            txt = st.text_area("Add tickers (comma or space separated)", "", key=f"{K}fl_txt", height=80)
            if st.button("Add to the file", key=f"{K}fl_save") and txt.strip():
                k_ = br_save_former(re.split(r"[\s,;]+", txt.strip()))
                st.success(f"{k_} names in the file now. Rebuild to include them.")
    prm = br_params(ss, side)
    which = ss[f"{K}uni"]
    sig = (which, tuple(sorted(prm.items())), ab["asof"], len(br_former_list()) if not bull else 0)
    if cc[2].button(f"Build the {side} ledger", key=f"{K}build", type="primary"):
        ss[f"{K}res"] = {"sig": sig, **br_build(cfg, ab, bench_bars, clim, bars, prm, which)}
        try:                                              # saved for playbook.py (its options trades are scored on these)
            br_save(side, ss[f"{K}res"], prm, cfg["source"], float(ss[f"{K}hold"]))
        except Exception as e:
            ss[f"{K}saved"] = f"Couldn't save the {side} ledger: {type(e).__name__}: {e}"
        ss.pop(f"{K}live", None)
        ss.pop(f"{K}sim", None)
    res = ss.get(f"{K}res")
    if not res or not res.get("run"):
        if bull:
            note("Leaders in leading groups, bought at the right spot, is the trade your system is built on. This tab "
                 "scores it the way the bear side is scored: RS leaders in Stage 2 and the ones in leading groups, seven "
                 f"bull setups (a pullback to the rising {BL_MA}-day that holds, a 55-day breakout on volume, a positive "
                 "episodic pivot, a Stage 2 breakout, and the mean-reversion alphas' dip bought inside a leader, a "
                 "leading group or an uptrend), every signal bought in R against an uptrend baseline, then two short-dated "
                 "spreads priced on each signal's actual path: a bull call debit and a bull put credit.")
        else:
            note("Shorting the names that look weakest rarely works on its own; shorting former leaders that have topped, "
                 "on a failed rally, is the classic short-seller's trade (O'Neil; Morales and Kacher). This tab finds those "
                 "names from their own price and RS history, fires six bear setups on them and on the wider downtrend, "
                 "trades every signal short in R against a downtrend baseline, then prices two short-dated spreads on "
                 "each signal's actual path: a bear put debit and a bear call credit.")
        for n_ in (res or {}).get("notes", []):
            warnbox(n_)
        with st.expander(f"How the {side} ledger works, and the sources"):
            st.markdown(BL_GUIDE if bull else BR_GUIDE)
        return
    if res["sig"] != sig:
        warnbox("Settings changed since the last build. Rebuild to see them.")
    run = res["run"]
    ev, fl = run["ev"], run["fl"]
    rp = run["prm"]
    H = int(rp["horizon"])
    ent = ("next open" if rp["mode"] == "next_open" else ("signal-day high" if bull else "signal-day low"))
    note(f"{run['label']}: {run['n_names']:,} names, {run['first']:%Y-%m-%d} to {run['last']:%Y-%m-%d}, built in "
         f"{run['secs']:.0f}s. {'Bought' if bull else 'Short'} at the {ent}, target {rp['tgt']:g}R, {H}-session limit "
         f"(spreads expire then, about {H * 7 // 5} days out), stock costs {rp['cost']:g}bp a side."
         + (f" Former leaders added from the file: {len(res['added'])}." if res.get("added") else ""))
    n_last = len(run["base"]) - 1
    n_sig = int((((n_last - ev["i"]) < 2) & (ev["setup"] != sd["base"])).sum()) if len(ev) else 0

    # 1 · who
    if bull:
        sec("1 · RS leaders in Stage 2, and the ones in leading groups, today")
        ldr = fl[fl["lead"] & fl["stage2"]].copy()
        has_g = bool(run.get("has_groups")) and ldr["ind_rs"].notna().any()
        lg_ = ldr[ldr["ind_rs"] >= BL_GROUP_RS] if has_g else ldr.iloc[0:0]
        kpi_row([kpi_html("RS leaders in Stage 2", len(ldr), f"RS {BL_LEAD_RS:.0f}+, over a rising 150-day"),
                 kpi_html("In a leading group", len(lg_) if has_g else "n/a",
                          f"group RS {BL_GROUP_RS:.0f}+" if has_g else "groups need your list's industries", "good" if len(lg_) else ""),
                 kpi_html("Oversold now", int((ldr["mrv_pct"] >= 100 - float(rp["mrv_thr"])).sum()),
                          f"leaders in the mean-reversion top {rp['mrv_thr']:g}%"),
                 kpi_html("Signals, last 2 sessions", n_sig, "below, with a plan and spread prices")])
        if len(ldr):
            show_df(ldr.sort_values(["ind_rs", "rs_now"], ascending=False)[["close", "rs_now", "ind_rs", "off_hi252", "vs_bl_ma", "mrv_pct"]]
                    .reset_index().rename(columns={"index": "ticker"}).head(60), height=min(420, 40 + 35 * min(len(ldr), 60)),
                    column_config={"close": P_(format="%.2f"), "rs_now": P_("RS now", format="%.0f"),
                                   "ind_rs": P_("group RS", format="%.0f"), "off_hi252": P_("off the 52-week high", format="%+.1f%%"),
                                   "vs_bl_ma": P_(f"vs {BL_MA}-day", format="%+.1f%%"), "mrv_pct": P_("mean-reversion pct", format="%.0f")})
        else:
            note("No RS leader is in Stage 2 today.")
    else:
        sec("1 · Former leaders that have topped, today")
        top_ = fl[fl["topped"]].sort_values("off_hi126")
        kpi_row([kpi_html("Leaders in the last year", int(fl["leader"].sum()), f"RS rating {BR_FL_RS:.0f}+ at some point"),
                 kpi_html("Topped now", len(top_), f"{BR_FL_OFF:.0%}+ under the 6-month high, under a falling 50-day", "warn" if len(top_) else ""),
                 kpi_html("Overbought now", int((fl["mrv_pct"] <= float(rp["mrv_thr"])).sum()),
                          f"mean-reversion percentile {rp['mrv_thr']:g} or under"),
                 kpi_html("Signals, last 2 sessions", n_sig, "below, with a plan and spread prices")])
        if len(top_):
            show_df(top_[["close", "rs_now", "rs_max_252", "off_hi126", "vs_50d", "mrv_pct"]].reset_index().rename(columns={"index": "ticker"}).head(60),
                    height=min(420, 40 + 35 * min(len(top_), 60)), column_config={
                        "close": P_(format="%.2f"), "rs_now": P_("RS now", format="%.0f"), "rs_max_252": P_("RS high, 1y", format="%.0f"),
                        "off_hi126": P_("off the 6-month high", format="%+.1f%%"), "vs_50d": P_("vs 50-day", format="%+.1f%%"),
                        "mrv_pct": P_("mean-reversion pct", format="%.0f")})
        else:
            note("No former leader is in a topped state today.")

    # 2 · scoreboard
    verb = "bought" if bull else "shorted"
    sec(f"2 · {sd['title'].split()[0]} setups, {verb} in R and as {H}-session spreads")
    sc1, _ = st.columns([2, 3])
    split = sc1.selectbox("Split by", BR_SIDE_SPLITS[side], key=f"{K}split", format_func=BR_SPLITS.get)
    sb, cutoff = br_score(ev, split, float(ss[f"{K}hold"]), H, side)
    if not len(sb):
        note("No traded signals. Widen the universe or lower the floors.")
        return
    allr = sb[sb["split"] == "all"]
    base = allr[allr["setup_id"] == sd["base"]]
    best = allr[allr["setup_id"] != sd["base"]].sort_values("t_xs", ascending=False)
    kpi_row([kpi_html("Setups tested", int((allr["setup_id"] != sd["base"]).sum()), f"holdout from {cutoff:%Y-%m-%d}"),
             kpi_html("Proven / promising", f"{int((allr['verdict'] == 'PROVEN').sum())} / {int((allr['verdict'] == 'PROMISING').sum())}",
                      f"edge over {'buying' if bull else 'shorting'} any {sd['trend']} name",
                      "good" if (allr["verdict"].isin(["PROVEN", "PROMISING"])).any() else ""),
             kpi_html("Best edge", BR_SHORT.get(best["setup_id"].iloc[0], "") if len(best) else "n/a",
                      f"t {best['t_xs'].iloc[0]:+.1f}, E[R] {best['er_date'].iloc[0]:+.2f}" if len(best) else ""),
             kpi_html(f"Baseline {word}", f"{_n(base['er_date'].iloc[0]):+.2f}R" if len(base) else "n/a", sd["base_txt"]),
             kpi_html(f"Baseline {sd['debit_s']}", pct(_n(base["db_follow"].iloc[0]), 1) if len(base) else "n/a",
                      "return on risk, exit with the share trade")])
    cols = ["verdict", "setup", "split", "events", "dates", "er_date", "t_r", "xs", "t_xs", "xs_hold", "win", "stop_rate",
            "db_follow", "t_db_follow", "win_db_follow", "db_hold", "cr_follow", "t_cr_follow", "win_cr_follow", "cr_hold", "why"]
    view = sb.copy()
    view["vo"] = view["verdict"].map({v: i for i, v in enumerate(BR_VERDICT_ORDER)})
    view = (view.sort_values(["split", "vo", "t_xs"], ascending=[True, True, False]) if split != "none"
            else view[view["split"] == "all"].sort_values(["vo", "t_xs"], ascending=[True, False]))
    dsn, csn = sd["debit_s"].split(" ", 1)[1], sd["credit_s"].split(" ", 1)[1]
    show_df(view[[c_ for c_ in cols if c_ in view]], height=min(560, 40 + 35 * len(view)), column_config={
        "events": P_("trades"), "er_date": P_(f"E[R] {word}", format="%+.2f"), "t_r": P_("t (R)", format="%+.1f"),
        "xs": P_(f"edge vs {sd['trend']}", format="percent"), "t_xs": P_("t (edge)", format="%+.1f"),
        "xs_hold": P_("edge, holdout", format="percent"), "win": P_("win", format="percent"), "stop_rate": P_("stopped", format="percent"),
        "db_follow": P_(f"{dsn}: return on risk", format="percent"), "t_db_follow": P_("t", format="%+.1f"),
        "win_db_follow": P_(f"{dsn} win", format="percent"), "db_hold": P_(f"{dsn}, held to expiry", format="percent"),
        "cr_follow": P_(f"{csn}: return on risk", format="percent"), "t_cr_follow": P_("t", format="%+.1f"),
        "win_cr_follow": P_(f"{csn} win", format="percent"), "cr_hold": P_(f"{csn}, held", format="percent"),
        "why": st.column_config.TextColumn("why", width="large")})
    a_ = allr.copy()
    a_["setup"] = a_["setup_id"].map(BR_SHORT)
    a_["lo"], a_["hi"] = a_["er_date"] - 2 * a_["se_r"], a_["er_date"] + 2 * a_["se_r"]
    ord_ = list(a_.sort_values("er_date", ascending=False)["setup"])
    vdom = [v for v in BR_VERDICT_ORDER if v in set(a_["verdict"])]
    ch1 = alt.Chart(a_, title=f"{verb.capitalize()} in R: date-averaged E[R] with ±2 s.e.").mark_point(filled=True, size=90).encode(
        y=alt.Y("setup:N", sort=ord_, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("er_date:Q", title="E[R] per trade, after costs"),
        color=alt.Color("verdict:N", scale=alt.Scale(domain=vdom, range=[LG_VERDICT_COLOR[v] for v in vdom]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["setup", "verdict", alt.Tooltip("er_date:Q", format="+.2f"), alt.Tooltip("t_xs:Q", format="+.1f"), "events"])
    rule1 = alt.Chart(a_).mark_rule(color=C_MUTED).encode(y=alt.Y("setup:N", sort=ord_), x="lo:Q", x2="hi:Q")
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=C_TEXT, strokeDash=[3, 3]).encode(x="x:Q")
    sp_ = a_.melt(["setup"], ["db_follow", "cr_follow"], var_name="spread", value_name="ror").dropna()
    sp_["spread"] = sp_["spread"].map({"db_follow": sd["debit_s"], "cr_follow": sd["credit_s"]})
    ch2 = alt.Chart(sp_, title=f"As {H}-session spreads: return on risk, exit with the share trade").mark_bar().encode(
        y=alt.Y("setup:N", title=None, sort=ord_, axis=alt.Axis(labelLimit=260)), x=alt.X("ror:Q", title=None, axis=alt.Axis(format="%")),
        color=alt.Color("spread:N", scale=alt.Scale(domain=[sd["debit_s"], sd["credit_s"]], range=[C_BLUE, C_ACCENT]),
                        legend=alt.Legend(orient="top", title=None)),
        yOffset="spread:N", tooltip=["setup", "spread", alt.Tooltip("ror:Q", format="+.1%")])
    g1, g2 = st.columns(2)
    with g1:
        show_chart(_alt(alt.layer(rule1, ch1, zero), 46 * len(a_) + 60))
    with g2:
        show_chart(_alt(alt.layer(ch2, zero), 46 * len(a_) + 60))
    cs_txt = ("stop" if rp.get("cc_short", "stop") == "stop" else f"first strike {'under' if bull else 'over'} the entry")
    note(f"The share trade is the test of the idea: {verb} at the entry, out at the stop, the target or the time limit, "
         f"in R after costs. Its edge is measured against {'buying' if bull else 'shorting'} {sd['base_txt']} on the same "
         f"dates, so a {'bull' if bull else 'bear'} market alone doesn't make a setup look good. The spreads are priced on "
         f"the same paths: the {sd['debit_s']} buys the strike nearest the entry and sells the one at the target; the "
         f"{sd['credit_s']} sells the strike at the {cs_txt} and buys the same width further out; both expire when the "
         "time limit ends. Options Starter keeps only two years of option bars, shorter than this history, so every "
         f"spread is priced at {rp['iv_mult']:g}x the stock's 20-day realized vol with a put skew (or Heston, section 5); "
         "section 6 audits that against the real prints of the last two years, and the live chain below prices today's."
         + (" The leading-group setup needs your list's industry groups, so it only appears on your list." if bull else ""))

    # 3 · one setup
    sec("3 · One setup up close")
    ids = [s_ for s_ in sd["setups"] if s_ in set(ev["setup"])]
    pick = st.selectbox("Setup", ids, key=f"{K}pick", format_func=lambda s_: br_setup_info(s_)[1])
    g = ev[(ev["setup"] == pick) & (ev["status"] == 0)]
    if len(g):
        d1, d2 = st.columns(2)
        with d1:
            hr = g[["r"]].assign(r=g["r"].clip(-3, 4))
            ch = alt.Chart(hr, title=f"R per trade ({len(g):,} trades)").mark_bar(color=C_ACCENT).encode(
                x=alt.X("r:Q", bin=alt.Bin(step=0.25), title=f"R, {word}, after costs"), y=alt.Y("count():Q", title=None))
            show_chart(_alt(ch, 240))
        with d2:
            sdd = g.melt(value_vars=["db_follow", "cr_follow"], var_name="spread", value_name="ror").dropna()
            sdd["spread"] = sdd["spread"].map({"db_follow": sd["debit_s"], "cr_follow": sd["credit_s"]})
            sdd["ror"] = sdd["ror"].clip(-1.2, 3)
            ch = alt.Chart(sdd, title="Return on risk per trade, exit with the share trade").mark_bar(opacity=0.75).encode(
                x=alt.X("ror:Q", bin=alt.Bin(step=0.1), title=None, axis=alt.Axis(format="%")), y=alt.Y("count():Q", title=None, stack=None),
                color=alt.Color("spread:N", scale=alt.Scale(domain=[sd["debit_s"], sd["credit_s"]], range=[C_BLUE, C_ACCENT]),
                                legend=alt.Legend(orient="top", title=None)))
            show_chart(_alt(ch, 240))
        cyc = br_score(ev[ev["setup"].isin([pick, sd["base"]])], "cycle", float(ss[f"{K}hold"]), H, side)[0]
        cyc = cyc[(cyc["setup_id"] == pick) & (cyc["split"] != "all")]
        if len(cyc):
            show_df(cyc[["split", "events", "er_date", "t_r", "win", "db_follow", "win_db_follow", "cr_follow", "win_cr_follow"]],
                    column_config={"split": st.column_config.TextColumn("SPY cycle"), "er_date": P_("E[R]", format="%+.2f"),
                                   "t_r": P_("t", format="%+.1f"), "win": P_(format="percent"), "db_follow": P_(dsn, format="percent"),
                                   "win_db_follow": P_(f"{dsn} win", format="percent"), "cr_follow": P_(csn, format="percent"),
                                   "win_cr_follow": P_(f"{csn} win", format="percent")})
            if bull:
                note("O'Neil buys only in a confirmed uptrend: compare Bull with Correction and Bear. Rebound (SPY back "
                     "over its 50-day, still under its 200-day) is when new leaders emerge but most breakouts fail.")
            else:
                note("O'Neil's rule is to short only in a market downtrend: compare Correction and Bear with Bull. Rebound "
                     "(SPY back over its 50-day, still under its 200-day) is where the weakest names snap back hardest "
                     "(Daniel and Moskowitz).")
        rec = g.sort_values("date", ascending=False).head(25)
        rcols = ["date", "ticker", "entry", "stop", "target", "exit_px", "outcome_txt", "r", "K1", "K2", "db_debit", "db_follow",
                 "K3", "K4", "cr_credit", "cr_follow", "iv", "mrv_pct", "rs_rating"] + (["ind_rs"] if bull else []) + ["spy_cycle"]
        dt_, ct_ = sd["d_type"], sd["c_type"]
        show_df(rec[[c_ for c_ in rcols if c_ in rec]],
                height=360, column_config={"date": st.column_config.DateColumn(), "r": P_("R", format="%+.2f"),
                                           "entry": P_(format="%.2f"), "stop": P_(format="%.2f"), "target": P_(format="%.2f"),
                                           "exit_px": P_("exit", format="%.2f"), "outcome_txt": st.column_config.TextColumn("outcome"),
                                           "K1": P_(f"long {dt_}", format="%g"), "K2": P_(f"short {dt_}", format="%g"),
                                           "db_debit": P_("debit", format="%.2f"), "db_follow": P_(dsn, format="percent"),
                                           "K3": P_(f"short {ct_}", format="%g"), "K4": P_(f"long {ct_}", format="%g"),
                                           "cr_credit": P_("credit", format="%.2f"), "cr_follow": P_(csn, format="percent"),
                                           "iv": P_("IV used", format="percent"), "mrv_pct": P_("MRV pct", format="%.0f"),
                                           "rs_rating": P_("RS", format="%.0f"), "ind_rs": P_("group RS", format="%.0f"),
                                           "spy_cycle": st.column_config.TextColumn("SPY cycle")})

    # 4 · today's candidates and the live chain
    sec(f"4 · Today's {side} candidates")
    cand = br_candidates(run, sb, rp)
    if not len(cand):
        note(f"No {side} setup fired in the last two sessions.")
    else:
        ccols = ["ticker", "setup_label", "days_ago", "setup_verdict", "setup_er_date", "signal_close", "stop_plan", "R_pct",
                 "target_plan", "debit_legs", "db_est", "db_payoff", "credit_legs", "cr_est", "cr_payoff", "mrv_pct", "rs_rating"]
        ccols += (["ind_rs", "stage2"] if bull else ["topped"]) + ["hv20"]
        show_df(cand[[c_ for c_ in ccols if c_ in cand]],
                height=min(420, 40 + 35 * len(cand)), column_config={
                    "setup_label": st.column_config.TextColumn("setup"), "days_ago": P_("sessions ago", format="%d"),
                    "setup_verdict": st.column_config.TextColumn("verdict"), "setup_er_date": P_("setup E[R]", format="%+.2f"),
                    "signal_close": P_("close", format="%.2f"), "stop_plan": P_("stop", format="%.2f"), "R_pct": P_("1R", format="%.1f%%"),
                    "target_plan": P_("target", format="%.2f"), "debit_legs": st.column_config.TextColumn(sd["debit_s"]),
                    "db_est": P_("debit est.", format="%.2f"), "db_payoff": P_("max gain / debit", format="%.1fx"),
                    "credit_legs": st.column_config.TextColumn(sd["credit_s"]), "cr_est": P_("credit est.", format="%.2f"),
                    "cr_payoff": P_("credit / max loss", format="%.2f"), "mrv_pct": P_("MRV pct", format="%.0f"),
                    "rs_rating": P_("RS", format="%.0f"), "ind_rs": P_("group RS", format="%.0f"),
                    "stage2": st.column_config.CheckboxColumn("Stage 2"), "topped": st.column_config.CheckboxColumn("topped leader"),
                    "hv20": P_("HV20", format="percent")})
        note("Estimated prices use the same IV proxy as the history. Price a name from its chain to see the market's "
             "own prices, the American values and the simulator.")
        if cfg["source"] in ("massive", "demo"):
            opts = [f"{r_['ticker']} · {r_['setup_label']}" for _, r_ in cand.iterrows()]
            cp = st.selectbox("Candidate", list(range(len(opts))), key=f"{K}cand", format_func=lambda i: opts[i])
            row = cand.iloc[int(cp)]
            if st.button(f"Price {row['ticker']} from the chain", key=f"{K}live_go"):
                df = bars.get(row["ticker"]) if row["ticker"] in bars else bench_bars.get(row["ticker"])
                if df is None:
                    got, _ = get_bars([row["ticker"]], UNIVERSE_DAYS, cfg["source"], cfg["key"], cfg["drop_partial"])
                    df = got.get(row["ticker"])
                live = None
                if df is not None:
                    with st.spinner("Chain, dividends and the vol forecast"):
                        try:
                            live = br_live_read(cfg, row["ticker"], df, bench_bars.get("SPY"))
                        except Exception as e:
                            warnbox(f"{row['ticker']}: {type(e).__name__}: {e}")
                ss[f"{K}live"] = {"key": (row["ticker"], row["setup"], int(row["i"])), "live": live,
                                  "close": df["close"] if df is not None else None}
                ss.pop(f"{K}sim", None)
            lv = ss.get(f"{K}live")
            if lv and lv["key"] == (row["ticker"], row["setup"], int(row["i"])):
                _br_live_view(lv, row, ev, rp)
            elif lv:
                note("Pick 'Price' again for this candidate.")
    _br_heston_section(cfg, bars, run, rp, side, cand)
    _br_audit_section(cfg, run, rp, side)
    with st.expander(f"How the {side} ledger works, and the sources"):
        st.markdown(BL_GUIDE if bull else BR_GUIDE)


HS_GUIDE = """
**Why.** The ledger can't see past option prices, so it prices each signal's spread from the stock's realized vol
times your IV multiple, with a straight-line put skew. A straight line gets the near strikes about right and the far
ones wrong. That matters most for the legs furthest from the money: the long wing of a credit spread and the short
leg of a debit spread at the target.

**Heston.** Variance moves on its own, mean-reverting toward a long-run level (kappa, theta), with its own volatility
(xi). It is correlated with the stock (rho); for stocks, rho is negative because vol rises when prices fall. Negative
rho makes the put skew; xi makes the wings curve up. Prices come from the model's characteristic function by Lewis's
one-integral formula. That's the standard semi-closed form, checked against Black-Scholes (xi near zero), against
Monte Carlo, and against adaptive quadrature to about $0.0001 on a $100 stock.

**The fit.** Each name's out-of-the-money quotes from 3 to 45 days, within 25% of spot, are fitted by least squares
in implied vol. kappa is pulled softly toward 3 and theta toward the current variance, because short expiries barely
see them. The ledger then uses the **pooled shape** (the medians over names that fit to 4 vol points or better), with
the vol of variance scaled to each name's level as xi = nu x v^p. It keeps your ATM level (realized vol x the
multiple), so the only change is the smile.

**Read it as a robustness check.** If a spread setup clears the playbook's bar under both pricers, the edge isn't an
artefact of the skew assumption. If it clears under only one, don't trust it until the live chain agrees. The
chains' own IV over realized vol is shown too. If it's far from your multiple, the level is the bigger error; that
is the multiple setting, not this one.

Sources: Lorig, *Introduction to Financial Derivatives* (CFRM 504 lecture notes; stochastic volatility, the Heston
model), github.com/mattlorig/intro-financial-derivatives; Heston (1993); Lewis (2000), *Option Valuation under
Stochastic Volatility*; Albrecher, Mayer, Schoutens and Tistaert (2007), "The little Heston trap".
"""


def _br_heston_section(cfg, bars, run: Dict[str, Any], rp: Dict[str, Any], side: str, cand: pd.DataFrame) -> None:
    """5 · the pricer check: today's chains fitted by Heston, both pricers' smiles against the market, and the ledger's
    spreads re-priced under the other pricer with the setups whose answer changes."""
    ss = st.session_state
    sd = BR_SIDE[side]
    K = sd["key"]
    P_ = st.column_config.NumberColumn
    H = int(rp["horizon"])
    sec("5 · Option pricing: the fixed skew against Heston")
    fit = hs_load()
    pool = fit["pooled"]
    cur = str(rp.get("pricer", "flat"))
    kpi_row([kpi_html("This build priced with", "Heston" if cur == "heston" else "fixed skew", BR_PRICERS[cur]),
             kpi_html("Heston fit", fit.get("asof") or "not fitted",
                      f"{pool.get('n_names', 0)} names, {fit.get('source', '')}" if fit.get("asof") else "defaults until you fit",
                      "good" if fit.get("asof") else "warn"),
             kpi_html("rho (stock-vol correlation)", f"{pool['hs_rho']:+.2f}", "negative = put skew"),
             kpi_html("vol of variance", f"{pool['hs_nu']:.2f} x v^{pool['hs_pow']:.2f}",
                      f"kappa {pool['hs_kappa']:.1f}, theta {pool['hs_theta_ratio']:.2f} x v"),
             kpi_html("Chain IV / realized", f"{_n(fit.get('iv_hv_median'), np.nan):.2f}x" if fit.get("iv_hv_median") else "n/a",
                      f"your multiple {float(rp['iv_mult']):g}x")])
    c = st.columns([1, 1.4, 2.6])
    c[0].number_input("Names to fit", 3, 60, step=1, key=f"{K}hs_n")
    src_ok = cfg["source"] in ("massive", "demo") and (cfg["source"] == "demo" or cfg.get("key"))
    if c[1].button("Fit Heston to today's chains", key=f"{K}hs_fit", disabled=not src_ok):
        names = list(dict.fromkeys(list(cand["ticker"]) if len(cand) else []))
        dv = {t: float((df["close"] * df["volume"]).iloc[-20:].mean()) for t, df in bars.items()
              if t in set(run["C"].columns) and len(df) > 30} if bars else {}
        names += [t for t, _ in sorted(dv.items(), key=lambda kv: -kv[1]) if t not in names]
        names = names[: int(ss[f"{K}hs_n"])]
        prog = st.progress(0.0, text="Heston fit")
        res = hs_calibrate(cfg, names, bars, progress=prog)
        ss[f"{K}hs_res"] = res
        ss.pop(f"{K}hs_cmp_res", None)
        st.rerun()
    if not src_ok:
        c[2].caption("Fitting needs option chains: a Massive key (or the demo source).")
    pts = hs_load_points()
    names_fit = fit.get("names") or {}
    if len(pts) and names_fit:
        tab = pd.DataFrame(list(names_fit.values()))
        errs = []
        for sym, g in pts.groupby("sym"):
            atm = _n(names_fit.get(sym, {}).get("atm_iv"), np.nan)
            if not np.isfinite(atm):
                continue
            flat, hsv = hs_shape_iv(g, atm, pool, float(rp["skew"]))
            errs.append({"sym": sym, "err_flat": float(np.sqrt(np.nanmean((flat - g["iv"].to_numpy()) ** 2))),
                         "err_hs": float(np.sqrt(np.nanmean((hsv - g["iv"].to_numpy()) ** 2)))})
        if errs:
            tab = tab.merge(pd.DataFrame(errs), on="sym", how="left")
        n_better = int((tab["err_hs"] < tab["err_flat"]).sum()) if "err_hs" in tab else 0
        note(f"Smile error at each name's own ATM level (so only the shape is judged): the pooled Heston shape beats the "
             f"fixed skew on {n_better} of {len(tab)} names. Median error, fixed skew "
             f"{_n(tab['err_flat'].median() if 'err_flat' in tab else np.nan, np.nan) * 100:.1f} vol points; Heston "
             f"{_n(tab['err_hs'].median() if 'err_hs' in tab else np.nan, np.nan) * 100:.1f}.")
        show_df(tab[[c_ for c_ in ("sym", "n", "rmse", "err_flat", "err_hs", "atm_iv", "hv20", "iv_hv", "v0", "kappa", "theta",
                                   "xi", "rho") if c_ in tab]].sort_values("sym"),
                height=min(420, 40 + 35 * len(tab)), column_config={
                    "sym": "name", "n": P_("quotes", format="%d"), "rmse": P_("own fit error", format="percent"),
                    "err_flat": P_("fixed skew error", format="percent", help="RMSE in implied vol, at the name's ATM level"),
                    "err_hs": P_("pooled Heston error", format="percent"), "atm_iv": P_("ATM IV", format="percent"),
                    "hv20": P_("HV20", format="percent"), "iv_hv": P_("IV / HV", format="%.2f"),
                    "v0": P_("v0", format="%.3f"), "kappa": P_("kappa", format="%.2f"), "theta": P_("theta", format="%.3f"),
                    "xi": P_("xi", format="%.2f"), "rho": P_("rho", format="%+.2f")})
        syms = sorted(pts["sym"].unique())
        pk = st.selectbox("Smile", syms, key=f"{K}hs_pick")
        g = pts[pts["sym"] == pk]
        want = H * 7.0 / 5.0
        dte = int(g["dte"].iloc[(g["dte"] - want).abs().argmin()])
        g = g[g["dte"] == dte].sort_values("K")
        atm = _n(names_fit.get(pk, {}).get("atm_iv"), np.nan)
        flat, hsv = hs_shape_iv(g, atm, pool, float(rp["skew"]))
        D = pd.concat([pd.DataFrame({"strike": g["K"], "iv": g["iv"], "what": "market"}),
                       pd.DataFrame({"strike": g["K"], "iv": flat, "what": "fixed skew (ledger)"}),
                       pd.DataFrame({"strike": g["K"], "iv": hsv, "what": "pooled Heston (ledger)"}),
                       pd.DataFrame({"strike": g["K"], "iv": g["fit_iv"], "what": f"{pk}'s own Heston fit"})])
        dom = ["market", "fixed skew (ledger)", "pooled Heston (ledger)", f"{pk}'s own Heston fit"]
        col = alt.Color("what:N", scale=alt.Scale(domain=dom, range=[C_TEXT, C_MUTED, C_ACCENT, C_BLUE]),
                        legend=alt.Legend(orient="top", title=None))
        base = alt.Chart(D).encode(x=alt.X("strike:Q", scale=alt.Scale(zero=False)),
                                   y=alt.Y("iv:Q", title="implied vol", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
                                   color=col, tooltip=["what", alt.Tooltip("strike:Q", format=".2f"), alt.Tooltip("iv:Q", format=".1%")])
        sp0 = float(g["spot"].iloc[0])
        spot = alt.Chart(pd.DataFrame({"x": [sp0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="x:Q")
        show_chart(_alt(alt.layer(base.transform_filter(alt.datum.what == "market").mark_point(filled=True, size=50),
                                  base.transform_filter(alt.datum.what != "market").mark_line(strokeWidth=1.8), spot)
                        .properties(title=f"{pk}, {dte} days: the market's smile and what each ledger pricer assumes"), 300))
    elif fit.get("asof"):
        note("The saved fit has no quotes kept with it; fit again to see the smiles.")
    else:
        note("Not fitted yet: the Heston pricer uses default parameters (rho -0.5, vol of variance 2.0 x sqrt v). "
             "Fit it to today's chains first.")
    # the ledger both ways
    other = "flat" if cur == "heston" else "heston"
    sig_ = (id(run), repr(sorted(br_with_pricer(rp, other).items())))
    if st.button(f"Re-price this ledger's spreads under {'the fixed skew' if other == 'flat' else 'Heston'} and compare",
                 key=f"{K}hs_cmp"):
        with st.spinner("Re-pricing every spread on the same paths"):
            ev_o = br_reprice(run, br_with_pricer(rp, other))
            a_, b_ = (run["ev"], ev_o) if cur == "flat" else (ev_o, run["ev"])
            ss[f"{K}hs_cmp_res"] = {"sig": sig_, **br_pricer_compare(a_, b_, float(ss.get(f"{K}hold", 0.4)), H, side)}
    cr = ss.get(f"{K}hs_cmp_res")
    if cr and cr.get("sig") == sig_ and len(cr["table"]):
        T = cr["table"]
        pr = cr["prices"]
        n_chg = int(T["chg_db"].sum() + T["chg_cr"].sum())
        kpi_row([kpi_html("Spread answers that change", n_chg, "setup x spread, against the playbook's bar",
                          "warn" if n_chg else "good"),
                 kpi_html(f"{sd['debit_s'].capitalize()}: Heston / fixed skew", f"{_n(pr.get('debit_ratio'), np.nan):.2f}x",
                          f"median entry debit, {pr.get('n', 0):,} trades"),
                 kpi_html(f"{sd['credit_s'].capitalize()}: Heston / fixed skew", f"{_n(pr.get('credit_ratio'), np.nan):.2f}x",
                          "median entry credit"),
                 kpi_html("Clear the bar, both pricers", int((T["pass_db_flat"] & T["pass_db_heston"]).sum() +
                                                           (T["pass_cr_flat"] & T["pass_cr_heston"]).sum()),
                          "robust to the skew assumption", "good")])
        V = T[["setup", "verdict", "events", "db_follow_flat", "t_db_follow_flat", "db_follow_heston", "t_db_follow_heston",
               "chg_db", "cr_follow_flat", "t_cr_follow_flat", "cr_follow_heston", "t_cr_follow_heston", "chg_cr"]]
        dsn, csn = sd["debit_s"].split(" ", 1)[1], sd["credit_s"].split(" ", 1)[1]
        show_df(V.sort_values(["chg_db", "chg_cr", "events"], ascending=False), height=min(480, 40 + 35 * len(V)), column_config={
            "setup": st.column_config.TextColumn("setup", width="medium"), "events": P_("trades"),
            "db_follow_flat": P_(f"{dsn}, fixed skew", format="percent"), "t_db_follow_flat": P_("t", format="%+.1f"),
            "db_follow_heston": P_(f"{dsn}, Heston", format="percent"), "t_db_follow_heston": P_("t ", format="%+.1f"),
            "chg_db": st.column_config.CheckboxColumn("answer changes"),
            "cr_follow_flat": P_(f"{csn}, fixed skew", format="percent"), "t_cr_follow_flat": P_("t  ", format="%+.1f"),
            "cr_follow_heston": P_(f"{csn}, Heston", format="percent"), "t_cr_follow_heston": P_("t   ", format="%+.1f"),
            "chg_cr": st.column_config.CheckboxColumn("answer changes ")})
        note(f"Same trades and paths; only the option prices differ. 'Answer changes' = the spread clears the playbook's "
             f"bar (signal PROVEN or PROMISING, return on risk > 0 at t {HS_PB_T:g}+) under one pricer and not the other. "
             "To keep the Heston prices for the playbook, set the pricer to Heston in Settings and rebuild: the saved "
             "ledger carries its pricer and shape, so the nightly run rebuilds it the same way.")
    with st.expander("How the Heston pricer works"):
        st.markdown(HS_GUIDE)


AU_GUIDE = """
**What it checks.** Every spread in the ledger is priced from a model, because the plan's option bars don't reach back
as far as the ledger. Massive's Options Starter does keep two years of daily bars for every contract, expired ones
too (trade prints: open, high, low, close, VWAP; no bid/ask quotes, no past IVs). So for the ledger's spreads in
those two years, each is matched to the real listed contracts: the first listed expiry on or after the ledger's own
(within 14 days) and the listed strikes nearest the ledger's. Their prints are then compared with what the ledger
assumed.

**Three readings.**
- *Level:* implied vol backed out of the at-the-money prints (the day's VWAP, against the stock's VWAP) over the
  stock's 20-day realized vol. That's the multiple the ledger assumes; the button sets your setting to what the prints
  say. It's split by month (does it drift with the regime?) and by realized-vol tercile (calm names often trade at a
  bigger multiple than wild ones).
- *Shape:* each leg's IV over its own spread's at-the-money IV, by moneyness, from the prints, the fixed skew and
  Heston. The pricer with the smaller error describes the smile better.
- *Returns:* each spread's return on risk from the prints (in at the entry day's VWAP, out at the exit day's close,
  with the same cost model) against both pricers on the same real contracts and dates. A pricer is TOO KIND when it
  makes the spread look better than it traded (paired by trade, date-averaged, t 2+), TOO HARSH when worse.

**Limits.** These are trade prints, not quotes: a leg with no trade that day drops the spread from the returns check
(the coverage KPI says how many), and a close can be a trade from before 4:00. Two years is short, so verdicts per
setup are THIN under 20 trades. American early exercise and dividends are ignored, as in the ledger. Bars are kept
in data/opt_bars/, so a second run only fetches what's new.
"""


def _br_audit_section(cfg, run: Dict[str, Any], rp: Dict[str, Any], side: str) -> None:
    """6 · the pricer audit: the ledger's last two years of spreads against the real contracts' prints."""
    ss = st.session_state
    sd = BR_SIDE[side]
    K = sd["key"]
    P_ = st.column_config.NumberColumn
    sec("6 · Pricer audit: the ledger's option prices against real prints (last two years)")
    src_ok = cfg["source"] == "demo" or (cfg["source"] == "massive" and cfg.get("key"))
    c = st.columns([1.2, 1.6, 2.2])
    c[0].number_input("Newest trades per setup", 20, 1000, step=20, key=f"{K}au_n")
    go = c[1].button("Run the audit", key=f"{K}au_go", disabled=not src_ok)
    if not src_ok:
        c[2].caption("The audit needs Massive option bars (Options Starter or higher), or the demo source.")
    else:
        c[2].caption("First run: about 4 calls per spread (cached after), a few minutes for a few hundred spreads.")
    sig_ = (id(run), int(ss[f"{K}au_n"]), float(rp["iv_mult"]), float(rp["skew"]), cfg["source"])
    if go:
        prog = st.progress(0.0, text="Pricer audit")
        src = AuDemo(run["C"], run.get("TP")) if cfg["source"] == "demo" else AuMassive(cfg["key"])
        try:
            res = au_run(run, rp, src, int(ss[f"{K}au_n"]), prog)
            au_save(res, side)
            ss[f"{K}au_res"] = {"sig": sig_, **res}
        except PlanError as e:
            warnbox(f"{sd['title']}: Massive refused the option bars ({e}); they need Options Starter or higher.")
    res = ss.get(f"{K}au_res")
    if not res:
        note("Not run yet. It needs a built ledger (above) and option bars.")
        with st.expander("How the pricer audit works"):
            st.markdown(AU_GUIDE)
        return
    if res.get("sig") != sig_:
        note("The ledger or the pricing settings changed since this audit ran; run it again to match.")
    legs, sp = res["legs"], res["spreads"]
    lv = au_level(legs)
    pr = au_prices(sp)
    n_db, n_cr = int(sp["ok_db"].sum()) if len(sp) else 0, int(sp["ok_cr"].sum()) if len(sp) else 0
    kpi_row([kpi_html("Spreads matched", f"{res['n_matched']:,} of {res['n_events']:,}",
                      f"{res.get('n_contracts', 0):,} contracts; with prints in and out: {sd['debit_s']} {n_db}, {sd['credit_s']} {n_cr}"),
             kpi_html("IV / realized, from the prints", f"{_n(lv.get('median'), np.nan):.2f}x" if lv.get("n") else "n/a",
                      f"middle half {_n(lv.get('q25'), np.nan):.2f}-{_n(lv.get('q75'), np.nan):.2f}; your multiple "
                      f"{float(res['iv_mult']):g}x; {lv.get('n', 0)} ATM legs",
                      "warn" if lv.get("n") and abs(lv["median"] - float(res["iv_mult"])) > 0.1 else "good" if lv.get("n") else ""),
             kpi_html(f"{sd['debit_s'].capitalize()}: model / prints", f"{_n(pr.get('db_flat_ratio'), np.nan):.2f}x",
                      f"fixed skew (typical miss {_n(pr.get('db_flat_abs'), np.nan):.0%}); Heston {_n(pr.get('db_hs_ratio'), np.nan):.2f}x"),
             kpi_html(f"{sd['credit_s'].capitalize()}: model / prints", f"{_n(pr.get('cr_flat_ratio'), np.nan):.2f}x",
                      f"fixed skew (typical miss {_n(pr.get('cr_flat_abs'), np.nan):.0%}); Heston {_n(pr.get('cr_hs_ratio'), np.nan):.2f}x")])
    if lv.get("n"):
        new_m = round(float(lv["median"]) * 20) / 20
        if abs(new_m - float(rp["iv_mult"])) >= 0.05 and st.button(f"Set the IV multiple to the prints' {new_m:.2f}x (then rebuild)",
                                                                  key=f"{K}au_use"):
            ss[f"_{K}ivm_next"] = new_m
            st.rerun()
        g1, g2 = st.columns(2)
        bm = lv["by_month"]
        with g1:
            ch = alt.Chart(bm).mark_line(point=True, color=C_ACCENT).encode(
                x=alt.X("date:T", title=None), y=alt.Y("median:Q", title="ATM IV / HV20", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("date:T", format="%b %Y"), alt.Tooltip("median:Q", format=".2f"), "count"])
            rule = alt.Chart(pd.DataFrame({"y": [float(res["iv_mult"])]})).mark_rule(color=C_MUTED, strokeDash=[4, 3]).encode(y="y:Q")
            show_chart(_alt(alt.layer(ch, rule).properties(title="IV over realized vol by month (dashed: your multiple)"), 260))
        with g2:
            show_df(lv["by_hv"].rename(columns={"hv_bin": "names by realized vol", "median": "IV / HV20", "count": "legs"}),
                    column_config={"IV / HV20": P_(format="%.2f")})
            note("If calm names trade at a much bigger multiple than volatile ones, one multiple for every name misprices "
                 "both ends: the ledger's debit spreads on calm names look too cheap.")
    shp = au_shape(legs)
    if len(shp):
        D = shp.melt("bucket", ["market", "fixed_skew", "heston"], "what", "rel")
        D["what"] = D["what"].map({"market": "prints", "fixed_skew": "fixed skew", "heston": "Heston"})
        ch = alt.Chart(D).mark_line(point=True).encode(
            x=alt.X("bucket:Q", title="ln(strike / spot)"), y=alt.Y("rel:Q", title="IV over the spread's ATM IV", scale=alt.Scale(zero=False)),
            color=alt.Color("what:N", scale=alt.Scale(domain=["prints", "fixed skew", "Heston"], range=[C_TEXT, C_MUTED, C_ACCENT]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["what", alt.Tooltip("bucket:Q", format="+.2f"), alt.Tooltip("rel:Q", format=".3f")])
        show_chart(_alt(ch.properties(title="The smile's shape: the prints against both pricers"), 280))
        e_f, e_h = float(np.average(shp["err_flat"], weights=shp["n"])), float(np.average(shp["err_hs"], weights=shp["n"]))
        note(f"Shape error, weighted by legs: fixed skew {e_f:.3f}, Heston {e_h:.3f} (IV relative to ATM; 0.03 = 3% of the "
             f"ATM vol). {'Heston' if e_h < e_f else 'The fixed skew'} describes the past smiles better.")
    T = au_setups(sp, int(res["horizon"]))
    if len(T):
        T["spread"] = T["book"].map({"db": sd["debit_s"], "cr": sd["credit_s"]})
        n_kind = int(((T["v_flat"] == "TOO KIND") | (T["v_hs"] == "TOO KIND")).sum())
        n_harsh = int(((T["v_flat"] == "TOO HARSH") | (T["v_hs"] == "TOO HARSH")).sum())
        kpi_row([kpi_html("Pricer too kind", n_kind, "setup x spread: the model's return beat the prints' at t 2+", "bad" if n_kind else "good"),
                 kpi_html("Pricer too harsh", n_harsh, "the model's return trailed the prints' at t 2+", "warn" if n_harsh else ""),
                 kpi_html("Consistent", int(((T["v_flat"] == "CONSISTENT") & (T["v_hs"] == "CONSISTENT")).sum()), "both pricers"),
                 kpi_html("Too few to tell", int((T["v_flat"] == "THIN").sum()), "under 20 trades with prints")])
        V = T[["setup", "spread", "n", "mkt", "t_mkt", "flat", "bias_flat", "t_flat", "v_flat", "hs", "bias_hs", "t_hs", "v_hs"]]
        show_df(V.sort_values(["spread", "n"], ascending=[True, False]), height=min(520, 40 + 35 * len(V)), column_config={
            "setup": st.column_config.TextColumn("setup", width="medium"), "n": P_("trades with prints", format="%d"),
            "mkt": P_("prints: return on risk", format="percent"), "t_mkt": P_("t", format="%+.1f"),
            "flat": P_("fixed skew", format="percent"), "bias_flat": P_("vs prints", format="%+.1%"), "t_flat": P_("t ", format="%+.1f"),
            "v_flat": st.column_config.TextColumn("fixed skew is", width="small"),
            "hs": P_("Heston", format="percent"), "bias_hs": P_("vs prints ", format="%+.1%"), "t_hs": P_("t  ", format="%+.1f"),
            "v_hs": st.column_config.TextColumn("Heston is", width="small")})
        note("Same real contracts and dates for all three columns: in at the entry day's VWAP, out at the exit day's close, "
             "the ledger's cost model on every leg. Only the option prices differ. A spread setup the ledger likes but the "
             "prints call TOO KIND is the one to distrust; t on the prints alone is short of the playbook's bar on two years.")
    with st.expander("How the pricer audit works"):
        st.markdown(AU_GUIDE)


def _br_live_view(lv: Dict[str, Any], row: pd.Series, ev: pd.DataFrame, rp: Dict[str, Any]) -> None:
    ss = st.session_state
    side = _br_side(rp)
    sd = BR_SIDE[side]
    K = sd["key"]
    live = lv.get("live")
    if not live:
        note("No usable chain for this name (too few priced contracts in the next five weeks).")
        return
    rd, model = live["read"], live["model"]
    H = int(rp["horizon"])
    d, S_ = br_live_structures(rd, float(row["stop_plan"]), float(row["target_plan"]), H, rp.get("cc_short", "stop"), side)
    if not S_:
        note("The chain has no strikes for these spreads at a near expiry.")
        return
    names = {"debit": sd["debit"], "credit": sd["credit"]}
    evs = {k: av_eval_structure(rd, names[k], v) for k, v in S_.items()}
    sig = av_signal(rd)
    kpi_row([kpi_html("Spot", f"{rd['spot']:,.2f}", rd.get("spot_src", "")),
             kpi_html("Expiry used", f"{d} days", f"nearest to {H} sessions"),
             kpi_html("IV 30d vs forecast", f"{pct(rd['iv30'], 1)} / {pct(rd['fair30'], 1)}", f"VRP read: {sig}",
                      "warn" if sig == "SELL PREMIUM" else ("info" if sig == "BUY PREMIUM" else "")),
             kpi_html("Next ex-dividend", rd["next_ex"] or "none ahead", f"${rd['next_div']:.2f}" if rd["next_ex"] else "")])
    tab = pd.DataFrame([{"spread": names[k], "strikes": e["strikes"], "kind": e["kind"], "price": abs(e["net"]) * 100,
                         "max_loss": e["max_loss"] * 100, "max_gain": e["max_gain"] * 100, "edge": e["edge"] * 100,
                         "costs": e["costs"] * 100, "pop": e["pop"], "delta": e["delta"] * 100, "vega": e["vega"] * 100,
                         "theta": e["theta"] * 100, "flags": "; ".join(e["flags"])} for k, e in evs.items()])
    P_ = st.column_config.NumberColumn
    show_df(tab, column_config={"price": P_("credit / debit", format="$%.0f"), "max_loss": P_("max loss", format="$%.0f"),
                                "max_gain": P_("max gain", format="$%.0f"), "edge": P_("edge at forecast vol", format="$%+.0f"),
                                "costs": P_("costs in and out", format="$%.0f"), "pop": P_("P(profit), no drift", format="percent"),
                                "delta": P_("delta (shares)", format="%+.0f"), "vega": P_("vega $/pt", format="%+.0f"),
                                "theta": P_("theta $/day", format="%+.1f"), "flags": st.column_config.TextColumn("assignment", width="large")})
    note("Per contract, priced on the American tree at the chain's fitted smile (prints without quotes on Starter, so "
         "approximate). 'Edge at forecast vol' is the vol side only; the direction is the setup's job.")
    g = ev[(ev["setup"] == row["setup"]) & (ev["status"] == 0)]
    mu = float(np.nanmean(g["fwd"])) if len(g) else 0.0             # the trade's own direction
    stock_mv = sd["dir"] * mu if np.isfinite(mu) else 0.0         # the stock's average move after the signal
    drift = 0.5 * stock_mv / max(H, 1)
    k_ = st.radio("Simulate", list(evs), key=f"{K}sim_struct", horizontal=True, format_func=names.get)
    note(f"After this setup's past signals the stock moved {stock_mv * 100:+.2f}% over the next {H} sessions on average. The "
         f"simulator gives the stock half of that as drift ({drift * 100:+.3f}% a session) on top of paths built from its "
         "own returns at the forecast vol.")
    if st.button("Simulate exits and the hedge", key=f"{K}sim_go"):
        p_ = dict(AV_SIM_DEFAULTS)
        p_["drift"] = drift
        p_["dte_exit"] = max(1, d // 2)
        with st.spinner("Trading the spread through the paths"):
            ss[f"{K}sim"] = {"key": (lv["key"], k_), "out": av_simulate(rd, evs[k_], lv["close"], model, p_)}
    sm = ss.get(f"{K}sim")
    if sm and sm["key"] == (lv["key"], k_) and sm.get("out"):
        _av_sim_view(sm["out"], evs[k_], row["ticker"])


BR_GUIDE = """
**What it's for.** Bear trades on short-dated spreads (3, 5 or 10 sessions) where the evidence says a decline is
likelier than the market prices, scored the way your long setups are.

**Who to be bearish on.**
- *Former leaders that have topped:* an IBD-style RS rating of 90+ at some point in the last year, now 15% or more
  under the six-month closing high and under a falling 50-day. Big leaders that break tend to fall a long way, and
  the short seller's trade is to sell their failed rallies (O'Neil, *How to Make Money Selling Stocks Short*, with
  Morales). It's read from each name's own history, so it doesn't matter that your weekly screen dropped it.
- *Any downtrend:* under a falling 50-day. That's also the baseline every setup is measured against.
- *Former leaders file:* data/former_leaders.csv adds names that aren't in your universe any more.
  `former_leaders_from_git.py` builds it from every past version of your watchlist in the pivot-scanner repo.

**When: the setups.**
- *Rally into a falling 50-day fails:* a topped leader that was under its 50-day, traded up within 2% of it in the
  last three sessions, and closed back under it, red, in the bottom half of its range. Stop: the rally high.
- *First close under the 50-day on volume:* a leader that spent at least 15 of the last 20 sessions over its 50-day
  closes under it on 1.4x its 50-day volume, still within 25% of its yearly high (O'Neil's 50-day violation).
  Stop: the signal day's high.
- *Mean-reversion alphas overbought:* the composite's mean-reversion category (alphas #4, #24, #30), ranked across
  names each day, in its bottom 15%: up three days, the low at the top of its 9-day range, stretched over its
  100-day low. The long composite counts the other end against a name (a dip it expects to bounce); here the top of
  the stretch is faded, in any downtrend and in topped leaders. Short-term reversal is a real effect (Jegadeesh
  1990; Lehmann 1990), but mostly losers bouncing, and in heavily traded names short-term momentum wins instead
  (Medhat and Schmeling 2022), so it's tested, not assumed.
- *Negative episodic pivot:* a gap down of 4% or more on 3x volume closing in the bottom half: news that changes the
  story, which tends to keep drifting (Bernard and Thomas 1989 for earnings). Stop: the gap day's high.
- *20-day low breakdown in Stage 4:* a new 20-day low under a falling 150-day (Weinstein's Stage 4; the Turtle short
  entry). Stop: close plus 2N.
- *Luk's fade of the weak bounce:* Martin Luk doesn't short a stock for looking extended; he shorts weak bounces in
  names already weak on the higher timeframe, rejected at converging, falling EMAs, during market pullbacks. Here:
  under the 50-day EMA with the 21 under it and both falling; the 21 and 50 within one ATR of each other; a bounce (a
  close in the last three sessions at least one ATR over the lowest close of the ten before) on lighter volume than
  usual; the day trades up to within 1% of the 21-day EMA
  and closes back under it, red, in the bottom half of its range. Stop: the day's high (his stops run 1.5-5%). Entry:
  the next open, or a break of the day's low (the trigger mode; he uses the prior hourly bar's low). Scored twice:
  with SPY pulling back (under its 21-day EMA or 3%+ off its 20-day high) and in any market, so the table shows
  whether his market condition earns its place. His exits (a partial at 3R, out on an hourly close over the 50-day
  EMA) are replaced by the ledger's target and time limit.

**Scoring.**
- Every signal is shorted (at the next open, or on a break of the signal day's low), with the stop above, a target
  at your R multiple under the entry, and the spread life as its time limit. It uses the long ledger's labeler on
  mirrored prices, so gaps through the stop fill at the open just as they do for longs.
- **E[R]** is averaged by date, with Newey-West errors because trades overlap.
- **Edge** is the setup's short return minus shorting every downtrend name on the same dates. A setup that only
  works because the whole market fell doesn't get credit for it.
- **Holdout:** the last 40% of dates.
- **q:** Benjamini-Hochberg across the setups.
- **Verdicts** follow the long ledger's: PROVEN at t ≥ 3, q ≤ 0.10, a positive holdout and positive E[R].
- **Split by SPY cycle:** O'Neil only shorts in a market downtrend, and the weakest names rally hardest in rebounds
  after a selloff (Daniel and Moskowitz 2016).

**The spreads, on each signal's actual path.**
- *Bear put debit:* long the strike nearest the entry, short the strike at the setup's target. It needs the drop,
  and pays up to the width.
- *Bear call credit:* short the strike at the stop, long the same width higher. You're paid if the stock can't get
  back through your stop: the bet a fade makes. Switch the short strike to the first one over the entry for a
  directional version (it then behaves like a put debit spread with the same strikes).
- *Expiry:* the close of the trade's last session.
- *Exits:* the spread closes the day the share trade exits, or is held to expiry; both are shown.
- *Prices:* Black-Scholes at the stock's 20-day realized vol times your multiple, with a put skew, because Options
  Starter keeps only two years of option bars (trades, no quotes), shorter than the ledger. Section 6 audits the
  assumption on those two years. Short-dated, so the early-exercise premium is left out here; the live
  chain is priced American.
- *Costs:* half the estimated bid-ask on each leg in and out (a share of the price, capped at 20bp of the stock)
  plus $0.65 a contract.
- *Return on risk:* the P&L over the debit, or over the width less the credit.

**Live.** Today's candidates come with a plan from the signal close and estimated prices. 'Price from the chain'
runs the VRP desk on the name's short-dated chain: American IVs from prints, the HAR forecast, both spreads at the
expiry nearest the trade's life. The simulator then trades the spread through paths with half the setup's past
drift, under the desk's exit rules and the delta hedge.

**Limits.**
- The IV proxy can't see event vol, skew changes or IV jumps on breakdowns. Puts get pricier on the way down, which
  helps the debit spread and hurts the credit spread more than the history shows.
- Daily bars can't order an intraday stop and target: the stop is assumed first.
- Your list's RS ratings rank names inside your list, a strong-names screen, so 'leader' is relative there. The
  whole-market universe ranks everything.
"""


BL_GUIDE = """
**What it's for.** Bull trades on short-dated spreads (3, 5 or 10 sessions) where the evidence says a rise is
likelier than the market prices, scored the way the setup ledger scores your long setups, and next to the bear side.

**Who to be bullish on.**
- *RS leaders in Stage 2:* an IBD-style RS rating of 80+ today, over a 150-day that is rising, with the 40-day
  over the 150-day (Weinstein's Stage 2; the core of the Minervini template, which uses the 50-day). The bull side
  runs on the 40-day, about eight weeks, everywhere the bear side uses the 50-day; volume is still compared with its
  50-day average.
- *Leaders in leading groups:* the same, with the name's industry group ranked 80+ across groups by its members'
  average RS (Moskowitz and Grinblatt 1999: industry momentum carries much of stock momentum). This is the
  group-strength-plus-RS read you trade on. Groups come from your universe's industries, so it needs your list.
- *Any uptrend:* over a rising 40-day. That's also the baseline every setup is measured against.

**When: the setups.**
- *Pullback to a rising 40-day holds:* a Stage 2 leader that was over its 40-day, dipped to within 2% of it in the
  last three sessions, and closed back over it, green, in the top half of its range. Stop: the pullback low. This is
  the bear side's failed rally turned around.
- *New 55-day closing high on volume:* a Stage 2 leader closes at a new 55-day high on 1.4x its 50-day volume
  (O'Neil's breakout on volume). Stop: the signal day's low.
- *Mean-reversion alphas oversold:* the composite's mean-reversion category (alphas #4, #24, #30), ranked across
  names each day, in its top 15%: down three days, the low at the bottom of its 9-day range, near its 100-day low.
  This is the end the long composite counts against a name (it expects the bounce, but the composite wants trend);
  here the dip is bought only inside a leader in a leading group, a Stage 2 leader, or any uptrend. Short-term
  reversal is strongest for losers bouncing (Jegadeesh 1990; Lehmann 1990), partly because buyers of dips are paid
  for supplying liquidity (Nagel 2012), so this is where the mean-reversion alpha has its best chance.
- *Positive episodic pivot:* a gap up of 4% or more on 3x volume closing in the top half (Stockbee's EP; news that
  tends to keep drifting, Bernard and Thomas 1989 for earnings). Stop: the gap day's low.
- *20-day high breakout in Stage 2:* a new 20-day high over a rising 150-day (the Turtle long entry). Stop: close
  less 2N.

**Scoring.**
- Every signal is bought (at the next open, or on a break of the signal day's high), with the stop under, a target
  at your R multiple over the entry, and the spread life as its time limit. It uses the setup ledger's own labeler.
- **E[R]** is averaged by date, with Newey-West errors.
- **Edge** is the setup's return minus buying every uptrend name on the same dates. A setup that only works because
  the whole market rose doesn't get credit for it.
- **Holdout:** the last 40% of dates.
- **q:** Benjamini-Hochberg across the setups.
- **Verdicts** follow the ledger's: PROVEN at t ≥ 3, q ≤ 0.10, a positive holdout and positive E[R].
- **Splits:** SPY cycle, RS leader or not, and group RS in thirds.

**The spreads, on each signal's actual path.**
- *Bull call debit:* long the strike nearest the entry, short the strike at the setup's target. It needs the rise,
  and pays up to the width.
- *Bull put credit:* short the strike at the stop, long the same width lower. You're paid if the stock doesn't fall
  back through your stop. Switch the short strike to the first one under the entry for a directional version.
- *Expiry:* the close of the trade's last session.
- *Exits:* the spread closes the day the share trade exits, or is held to expiry; both are shown.
- *Prices:* Black-Scholes at the stock's 20-day realized vol times your multiple, with a put skew, because Options
  Starter keeps only two years of option bars (trades, no quotes), shorter than the ledger. Section 6 audits the
  assumption on those two years. Calls over spot get cheaper with the skew, which helps the debit spread's short
  leg less than a put spread's.
- *Costs:* half the estimated bid-ask on each leg in and out (a share of the price, capped at 20bp of the stock)
  plus $0.65 a contract.

**Live.** Today's candidates come with a plan from the signal close and estimated prices. 'Price from the chain'
runs the VRP desk on the name's short-dated chain, both spreads at the expiry nearest the trade's life, and the
simulator trades the chosen spread with half the setup's past drift under the desk's exit rules and the delta hedge.

**Limits.**
- The IV proxy can't see event vol or the IV drop after a breakout's first days.
- Daily bars can't order an intraday stop and target: the stop is assumed first.
- Your list is a strong-names screen, so an RS leader there is ranked against other strong names. On the whole
  market the leading-group setup doesn't appear (no group map), and leaders are ranked against everything.
"""
