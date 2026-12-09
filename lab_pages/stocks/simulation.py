"""Stocks > Simulation tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import os
import time
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED, HERE, LG_OUTCOME, LG_SETUPS, RK_FEATURES, RK_SKIP,
    SIM_BIG_R, SIM_BRIEF_LOOK, SIM_DEFAULTS, SIM_EXTRA_FEATS, SIM_RUNNERS, SIM_RUNNER_SHORT, SIM_TRIM_FRACS,
    SIM_TRIM_STOPS, SU_TODAY_N, SU_WEEK_N, _alt, _n, _sim_cutoff, _sim_sanitize, atomic_write_json, exp_table,
    kpi_html, kpi_row, lg_build_store, lg_state_params, memo, note, pct, sec, show_chart, show_df, sim_bayes_kelly,
    sim_brief_candidates, sim_candidates, sim_equity, sim_fit, sim_knn_check, sim_label, sim_lookalikes, sim_mu_draws,
    sim_path_bank, sim_plan_of, sim_plan_txt, sim_relabel_cached, sim_resid_pool, sim_run_paths, sim_scaler,
    sim_set_stats, sim_trade_rules, sim_transform, sim_verdict, warnbox,
)


def lg_trail_txt(prm: Dict[str, Any]) -> str:
    kind = prm.get("trail", "chandelier")
    if kind == "ma":
        return f"close under the {int(prm.get('trail_ma', 21))}-day average"
    return f"{'highest high' if kind == 'chandelier' else 'highest close'} - {float(prm.get('trail_k', 3.0)):g} ATR"


# ═══════════════════════════════════════════════════════════════════════════
#  SIMULATION
#  Three ways to look forward from the Setup ledger, each honest about what it knows.
#  1. Forward paths (Monte Carlo): the price paths that followed look-alike past signals,
#     rescaled to today's volatility, traded with today's stop, target and trail through
#     lg_label, so the path matters and not just where it ends. A Bayesian bootstrap over
#     the look-alikes gives the uncertainty. Compared with all of the setup's past signals
#     and with random uptrend names under the same rules.
#  2. Indicator model (MCMC): a hierarchical Student-t regression of each signal date's
#     mean R on the indicators, setups pooled within their family, fitted by Gibbs
#     sampling in numpy. The likelihood is tempered by an overlap factor from Newey-West,
#     so overlapping trades don't count as independent evidence.
#  3. Posterior predictive (Bayesian Monte Carlo): the draws from 2 run forward as trades:
#     the chance the edge is real, a Bayesian Kelly that pays for the uncertainty, and an
#     equity fan for the next N trades in which each path keeps its own draw of the edge.
# ═══════════════════════════════════════════════════════════════════════════

SIM_FEATS_DEFAULT = ["rs_rating", "ga_gpct", "ga_rr", "ext8w", "plan_risk_atr", "atr_pct", "n_setups", "breadth50"]


SIM_HIST = 260                  # real bars kept ahead of each simulated path (ATR, moving-average trail)


SIM_POOL_MIN = 40               # fewer same-setup look-alikes than this: borrow the family's


SIM_SET_MAX = 2000              # paths per comparison set


SIM_FILE = HERE / "data" / "sim_posterior.parquet"


# Exit plans. "trim" follows the TraderLion school: sell part into strength at the target, raise the stop on the
# rest (breakeven), let it run on a moving-average close (10/21-day EMA, or the 50-day), and cut trades that aren't
# working. Kullamaggie: 1/3 to 1/2 off after 3-5 days, stop to breakeven, trail the 10 or 20-day. Kell (TraderLion
# webinar): 1/4 to 1/2 off at 3-5R in the first 3-5 days, breakeven on follow-through, trail the 10/20 EMA.
SIM_PLANS = {"trim": "Trim at the target, raise the stop, trail the rest (TraderLion)", "ledger": "The ledger's exits"}


SIM_FAIL_MODES = {"once": "at that close only", "every": "at any close from then on"}


SIM_SOURCES = {"brief": "The Brief's top names", "all": "Every signal"}


SIM_PERSIST = ("sim_view", "sim_feats", "sim_part", "sim_src", "sim_nbrief", "sim_recent", "sim_k", "sim_h", "sim_pick",
               "sim_fit_on", "sim_chains", "sim_iters", "sim_warm", "sim_trace", "sim_setup", "sim_cond", "sim_pcand",
               "sim_size", "sim_custom", "sim_ntr", "sim_dd", "sim_plan", "sim_trim_r", "sim_trim_frac", "sim_trim_stop",
               "sim_runner", "sim_closes", "sim_fail_n", "sim_fail_r", "sim_fail_mode", "sim_be_r", "sim_dist_drop",
               "sim_dist_vol", "sim_climax_ext")


def sim_feature_list(ev: pd.DataFrame) -> List[str]:
    """Numeric indicators the ledger carries with enough coverage on completed trades (RK_FEATURES order)."""
    if ev is None or not len(ev):
        return []
    done = ev[ev["status"] == 0]
    out = []
    for k in list(RK_FEATURES) + list(SIM_EXTRA_FEATS):
        if k in ev.columns and pd.api.types.is_numeric_dtype(ev[k]) and k not in out:
            v = done[k].to_numpy(float) if len(done) else np.array([])
            fin = np.isfinite(v)
            if len(v) and fin.mean() >= 0.5 and np.nanstd(np.where(fin, v, np.nan)) > 0:
                out.append(k)
    return out


def sim_stop_level(row: pd.Series, close: float) -> float:
    pr, ap = _n(row.get("plan_risk_atr"), np.nan), _n(row.get("atr_pct"), np.nan)
    if np.isfinite(pr) and np.isfinite(ap) and pr > 0:
        return float(close * (1.0 - pr * ap / 100.0))
    return np.nan


def sim_forward(P: Dict[str, pd.DataFrame], ev: pd.DataFrame, cand: pd.Series, feats: List[str], sc: Dict[str, Any],
                prm: Dict[str, Any], K: int = 150, H: int = 60, seed: int = 5) -> Dict[str, Any]:
    """Everything the Forward paths view shows for one signal: look-alikes, all of the setup's past signals and the
    uptrend baseline, each traded with this signal's stop and the ledger's rules over H simulated sessions."""
    sid, tk = str(cand["setup"]), str(cand["ticker"])
    idx, cols = P["close"].index, P["close"].columns
    ri0 = int(idx.get_indexer(pd.DatetimeIndex([cand["date"]]))[0])
    cj0 = int(cols.get_indexer([tk])[0])
    if ri0 < 30 or cj0 < 0:
        return {"err": "The signal's name or date isn't in the loaded bars."}
    a0 = max(0, ri0 + 1 - SIM_HIST)
    hist = {k: P[k].iloc[a0:ri0 + 1, cj0].to_numpy(float) for k in ("open", "high", "low", "close")}
    hist["open"] = np.where(np.isfinite(hist["open"]), hist["open"], hist["close"])
    c0 = float(hist["close"][-1])
    lvl = sim_stop_level(cand, c0)
    vol0 = _n(cand.get("atr_pct"), np.nan)
    if not (np.isfinite(lvl) and lvl < c0 and np.isfinite(vol0) and vol0 > 0):
        return {"err": "This signal has no stop level or ATR at its close (missing features)."}
    rules = sim_trade_rules(prm, sid)
    cost = float(prm["cost"])
    if prm.get("cost_mode", "flat") == "spread" and np.isfinite(_n(cand.get("spread_bp"), np.nan)):
        cost += float(cand["spread_bp"]) / 2.0
    fam = LG_SETUPS[sid][0]
    past = ev[(ev["date"] < cand["date"])]
    same = past[past["setup"] == sid]
    rng = np.random.default_rng(seed)
    bank_s = sim_path_bank(P, same, H, ri0)
    pool_lab, pool_rows, bank_p = "this setup", same, bank_s
    if len(bank_s["pos"]) < SIM_POOL_MIN:
        fam_rows = past[(past["family"] == fam) & ~past["setup"].isin(RK_SKIP)]
        bank_f = sim_path_bank(P, fam_rows, H, ri0)
        if len(bank_f["pos"]) > len(bank_s["pos"]):
            pool_lab, pool_rows, bank_p = f"the {fam} family (too few {LG_SETUPS[sid][1]} signals)", fam_rows, bank_f
    if len(bank_p["pos"]) < 10:
        return {"err": f"Only {len(bank_p['pos'])} past signals with {H} sessions of bars after them. Shorten the "
                       "simulated window or load more history."}
    Zp = sim_transform(pool_rows.iloc[bank_p["pos"]][feats], sc) if feats else np.zeros((len(bank_p["pos"]), 0))
    z0 = sim_transform(cand.to_frame().T[feats].apply(pd.to_numeric, errors="coerce"), sc)[0] if feats else np.zeros(0)
    o, w, d = sim_lookalikes(Zp, z0, K)
    look = sim_run_paths(bank_p, vol0, hist, lvl, rules, cost, take=o)
    look_c, rules_c = {}, None
    if prm.get("sim_plan_cmp") is not None:              # the other exit plan on the same look-alike paths
        rules_c = sim_trade_rules({**prm, "sim_plan": prm["sim_plan_cmp"]}, sid)
        look_c = sim_run_paths(bank_p, vol0, hist, lvl, rules_c, cost, take=o)
    take_s = (rng.choice(len(bank_s["pos"]), SIM_SET_MAX, replace=False) if len(bank_s["pos"]) > SIM_SET_MAX
              else np.arange(len(bank_s["pos"])))
    alls = sim_run_paths(bank_s, vol0, hist, lvl, rules, cost, take=take_s) if len(take_s) else {}
    base_rows = past[past["setup"] == "base:uptrend"]
    bank_b = sim_path_bank(P, base_rows, H, ri0)
    take_b = (rng.choice(len(bank_b["pos"]), SIM_SET_MAX, replace=False) if len(bank_b["pos"]) > SIM_SET_MAX
              else np.arange(len(bank_b["pos"])))
    base = sim_run_paths(bank_b, vol0, hist, lvl, rules, cost, take=take_b) if len(take_b) else {}
    for lab_ in (alls, base):                            # only the look-alikes' fan reads the close paths
        if lab_:
            lab_.pop("close_paths", None)
    near = pool_rows.iloc[bank_p["pos"][o]][["ticker", "date", "setup", "r", "outcome"]].copy()
    near["distance"], near["weight"] = d, w
    near["sim_r"] = look["r"]
    near["scale"] = look["scale"]
    actual = None
    if int(cand.get("status", -1)) == 0 and int(cand.get("outcome", -1)) in (0, 1, 2, 3):
        actual = {"r": float(cand["r"]), "outcome": LG_OUTCOME.get(int(cand["outcome"]), "")}
    return {"sid": sid, "ticker": tk, "date": pd.Timestamp(cand["date"]), "c0": c0, "lvl": lvl, "vol0": vol0, "rules": rules,
            "cost": cost, "H": H, "pool": pool_lab, "pool_n": int(len(bank_p["pos"])), "look": look, "w": w, "all": alls,
            "base": base, "st_look": sim_set_stats(look, w), "st_all": sim_set_stats(alls), "st_base": sim_set_stats(base),
            "near": near, "actual": actual, "z0": z0, "look_cmp": look_c, "rules_cmp": rules_c,
            "st_cmp": sim_set_stats(look_c, w) if look_c else {}}


def sim_fan(lab: Dict[str, Any], w: Optional[np.ndarray] = None, n_draw: int = 4000, seed: int = 3) -> pd.DataFrame:
    """Weighted percentiles of the simulated closes by session (paths resampled by weight)."""
    Cs = lab["close_paths"]
    m, H = Cs.shape
    w = np.ones(m) if w is None else np.asarray(w, float)
    p = w / w.sum()
    pick = np.random.default_rng(seed).choice(m, size=n_draw, p=p)
    Q = np.percentile(Cs[pick], [5, 25, 50, 75, 95], axis=0)
    out = pd.DataFrame({"day": np.arange(1, H + 1), "p05": Q[0], "p25": Q[1], "p50": Q[2], "p75": Q[3], "p95": Q[4]})
    return pd.concat([pd.DataFrame({"day": [0], **{k: [lab["c0"]] for k in ("p05", "p25", "p50", "p75", "p95")}}), out],
                     ignore_index=True)


def sim_save_posterior(fit: Dict[str, Any], path: Path = SIM_FILE) -> str:
    """Draws (one column per parameter) to parquet, atomically, with a JSON sidecar describing them."""
    cols = {f"beta:{f_}": fit["beta"][:, j] for j, f_ in enumerate(fit["feats"])}
    cols.update({f"a:{s_}": fit["a"][:, j] for j, s_ in enumerate(fit["setups"])})
    cols.update({"tau": fit["tau"], "sigma": fit["sigma"], "nu": fit["nu"]})
    df = pd.DataFrame(cols)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        name = path.name
    except Exception:
        alt_ = path.with_suffix(".csv.gz")
        tmp = alt_.with_suffix(".tmp")
        df.to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, alt_)
        name = alt_.name
    atomic_write_json(path.with_suffix(".json"), {
        "saved": datetime.now().isoformat(timespec="seconds"), "rows": fit["rows"], "overlap_k": fit["k"],
        "fit_on": fit["fit_on"], "cutoff": str(fit["cutoff"]), "features": fit["feats"],
        "scaler": {k_: np.asarray(v_).tolist() for k_, v_ in fit["sc"].items() if k_ != "cols"},
        "setups": fit["setups"], "draws": int(len(df))})
    return f"Saved {len(df):,} draws to {name} in data/."


SIM_PARTS = {"paths": "1 · Forward paths (Monte Carlo)", "model": "2 · Indicator model (MCMC)",
             "predictive": "3 · Next trades (posterior predictive)"}


SIM_SIZES = {"bayes": "Bayesian Kelly", "half": "Half Bayesian Kelly", "caut": "Cautious Kelly (10th-pct edge)",
             "custom": "Custom"}


SIM_GUIDE = """
#### Three ways to look forward, and what each one knows
**1 · Forward paths (Monte Carlo).** Pick a signal that fired in the last few sessions. The tab finds the past
signals that looked most like it on the indicators you choose (same setup; its family if there are fewer than 40),
takes the price path that followed each one, rescales it to this name's volatility at the signal (every daily log
move times today's ATR % over that signal's ATR %), and starts it from this signal's close. Each path is then traded
with this signal's own stop, the ledger's entry and costs, and the exit plan you pick (below) by the same code that
labels the ledger, so it's the path that decides the trade, not where the price ends up. Two reference sets
go through the same rules: every past signal of the setup, and random uptrend names (the ledger's baseline). The
look-alikes are weighted by closeness (tricube), and a Bayesian bootstrap over them gives the 90% band.
If the look-alikes don't beat "all signals", the indicators aren't adding anything for this setup. The
**out-of-sample check** at the bottom tests exactly that for every setup: forecasts made only from trades before the
holdout cutoff, scored on the trades after it.

**2 · Indicator model (MCMC).** One row per setup and signal date (the mean R of that date's trades, one vote per
date as on the scoreboard), regressed on the indicators (standardized, so each coefficient is R per one standard
deviation, centred on each setup's own average, so it answers "among this setup's signals, does more of it
help?"). Setups are pooled within their family: a setup with few dates borrows from its family's average instead
of standing on its own (partial pooling). Errors are Student-t, so a few huge winners don't drive the fit.
Gibbs sampling in numpy, several chains, with the family means and the spread of setups drawn as collapsed
blocks so tight families mix; R-hat near 1.00 and a few hundred effective draws mean the chains agree.
Trades held for weeks overlap, so neighbouring dates aren't independent: the likelihood is tempered by k (from
Newey-West on the residuals), which makes each row count as 1/k of an observation and widens every interval by
about the square root of k. Fit on the dates before the holdout to see whether the indicators predicted the
holdout (information coefficient, and out-of-sample R squared against the setup-only model).

**3 · Next trades (posterior predictive).** Each posterior draw of the model is a possible true edge for the setup
(at its typical indicators, or at a live signal's). Trades are simulated from each draw: its expected R plus the
setup's own residual shape (stops, targets, gaps). The **Bayesian Kelly** is the stake that maximizes the average
log growth across the draws; it shrinks only by about sigma squared over (sigma squared + the variance of the edge),
so it barely moves when the edge is well measured. The **cautious Kelly** sizes for the 10th-percentile edge
instead. The **equity fan** gives every path one draw of the edge for all its trades, so a path that drew a weak
edge stays weak; next to it, the plug-in fan resamples the realized trades as if the sample were the truth.

#### Exits: trim at the target, raise the stop, let the rest run
A fixed target sells the whole position at 2R, so the trades that would have gone to 8R count as 2R, and a 10-session
time limit cuts the slow starters among them. **Trim and trail**, the default, follows TraderLion's selling rules
instead:
* **Sell part into strength at the target** (a third at 2R by default). TraderLion's examples sell part at 1-3R or
  at the trader's average gain; Kristjan Kullamaggie sells 1/3 to 1/2 after 3-5 days; Oliver Kell sells 1/4 to 1/2 at
  3-5R in the first 3-5 days.
* **Raise the stop on the rest** to breakeven (or +0.5R), so a trimmed trade can't turn into a loss except through a
  gap. Optionally move to breakeven earlier, once the high reaches +1R (Kell: on follow-through).
* **Let the rest run** with no target and no time limit until it closes under the 21-day EMA (or the 10-day for fast
  movers, the 50-day for slow ones, or two closes in a row, TraderLion's tip), or the chandelier stop.
* **Cut trades that aren't working**: a trade not yet trimmed that is still under its entry at the close of session 5
  is sold there. TraderLion doesn't fix a day count; this is the time stop that keeps losers short. Checking every
  close from session 5 on is stricter, and on demo data it also sold trades that would have won.

R blends the two parts: a third sold at 2R and the rest stopped at breakeven is +0.67R before costs. Winners end up
held for weeks and losers for days, which the tables show as *median hold, winners* and *losers*. The single-signal
view runs both plans on the same look-alike paths, so you can see what the fixed target was costing (the *best 5%*
and *3R+ winners* columns). The model and next-trades views use the ledger's trades re-run under the same plan, from
the same entries and initial stops. Longer holds mean more overlapping trades, so the model's overlap lags follow
the 75th-percentile hold. Simulated sessions default to 90 so runners have room; *open at H* says how many are still
running at the end.

#### Leadership entropy as an indicator
Four ledger features come from Stocks > Group leaders > Leadership entropy: *Leadership concentration*, its 1-year
percentile, the *effective number of leading groups*, and *Group strength x leadership concentration*. The last one
is the one to add to the model if you want to test the rule's dependence on narrow leadership: a green coefficient
means group strength helps more when a few groups lead. The first three are the same for every name on a date, so in
the look-alike distance they match signals to past dates with a similar leadership regime.

#### What simulation can't do
It spreads out what the model already believes. Look-alikes only resample history you've seen, the model only
knows the indicators you gave it, and both inherit the ledger's limits (daily bars, your list's survivorship).
Trades in the equity fan are taken one after another; positions that overlap share risk, so divide the stake by the
typical number open at once (the Expectancy tab's column). Choosing indicators after looking at these results is
another variant tried; count it on the Setup ledger.
"""


def _sim_rules_txt(rules: Dict[str, Any], prm: Dict[str, Any], H: int) -> str:
    entry = ("next open" if rules["mode"] == "next_open" else "the signal day's close" if rules["mode"] == "close"
             else f"buy stop over the signal high ({rules['win']} days)")
    if rules.get("plan") == "trim":
        return f"Entry {entry}; " + sim_plan_txt(rules, f"no time limit inside the {H} simulated sessions")
    ex = f"trailing stop ({lg_trail_txt(prm)})" if rules["trail"] else f"target {rules['tgt']:g}R"
    tl = rules["tlimit"]
    tl_txt = f"time limit {tl} sessions" if 0 < tl <= H - 1 else f"no time limit inside the {H} simulated sessions"
    return f"Entry {entry}; {ex}; {tl_txt}."


def _sim_fan_chart(fan: pd.DataFrame, lvl: float, c0: float, tgt: Optional[float], title: str,
                   tgt_lbl: str = "target (approx.)"):
    band = alt.Chart(fan).mark_area(color=C_ACCENT, opacity=0.12).encode(
        x=alt.X("day:Q", title="Sessions after the signal"), y=alt.Y("p05:Q", title="Price", scale=alt.Scale(zero=False)),
        y2="p95:Q")
    core = alt.Chart(fan).mark_area(color=C_ACCENT, opacity=0.25).encode(x="day:Q", y="p25:Q", y2="p75:Q")
    med = alt.Chart(fan).mark_line(color=C_ACCENT, strokeWidth=2).encode(
        x="day:Q", y="p50:Q", tooltip=["day", alt.Tooltip("p05:Q", format=".2f"), alt.Tooltip("p50:Q", format=".2f"),
                                       alt.Tooltip("p95:Q", format=".2f")])
    lv = [{"y": lvl, "what": "stop"}, {"y": c0, "what": "signal close"}] + ([{"y": tgt, "what": tgt_lbl}] if tgt else [])
    rules = alt.Chart(pd.DataFrame(lv)).mark_rule(strokeDash=[4, 3]).encode(
        y="y:Q", color=alt.Color("what:N", scale=alt.Scale(domain=["stop", "signal close", tgt_lbl],
                                                          range=[C_RED, C_MUTED, C_GREEN]),
                                 legend=alt.Legend(orient="top", title=None)))
    return _alt(alt.layer(band, core, med, rules).properties(title=title), 300)


def _sim_r_hist(sets: List[Tuple[str, Dict[str, Any], Optional[np.ndarray]]]):
    edges = np.arange(-3.0, 12.01, 0.25)
    mids = (edges[:-1] + edges[1:]) / 2
    rows = []
    for name, lab, w in sets:
        if not lab:
            continue
        tr = (lab["status"] == 0) & np.isfinite(lab["r"])
        if not tr.any():
            continue
        ww = (np.ones(len(lab["r"])) if w is None else np.asarray(w, float))[tr]
        h_, _ = np.histogram(np.clip(lab["r"][tr], -2.99, 11.99), bins=edges, weights=ww)
        rows.append(pd.DataFrame({"set": name, "R": mids, "share": h_ / max(h_.sum(), 1e-12)}))
    if not rows:
        return None
    d = pd.concat(rows, ignore_index=True)
    dom = [s_[0] for s_ in sets]
    rng_ = [C_ACCENT, C_BLUE, C_MUTED, C_GREEN][:len(dom)]
    bars = alt.Chart(d[d["set"] == dom[0]]).mark_bar(color=C_ACCENT, opacity=0.55).encode(
        x=alt.X("R:Q", title="R of the simulated trade (clipped at -3 and +12)"), y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%")),
        tooltip=["set", alt.Tooltip("R:Q", format="+.2f"), alt.Tooltip("share:Q", format=".1%")])
    lines = alt.Chart(d).mark_line(interpolate="step-after", strokeWidth=1.6).encode(
        x="R:Q", y="share:Q", color=alt.Color("set:N", scale=alt.Scale(domain=dom, range=rng_),
                                              legend=alt.Legend(orient="top", title=None, labelLimit=260, columns=2)))
    return _alt(alt.layer(bars, lines).properties(title="Where the simulated trades end, in R"), 300)


def _sim_signal_set(ev: pd.DataFrame, recent: int, src: str, n_brief: int) -> Tuple[pd.DataFrame, List[Dict[str, Any]], str]:
    """The signals the pickers offer: the Brief's names matched to ledger signals, or every signal. Falls back to every
    signal (with a note) until the Brief has run in this session."""
    if src == "brief":
        pack = st.session_state.get("brief_top")
        if not pack:
            return (sim_candidates(ev, recent), [],
                    "The Brief's list appears once Brief > Setups has run in this session (it runs with the page); "
                    "showing every signal until then.")
        if not pack.get("rows"):
            return sim_candidates(ev, recent), [], "The Brief has no names today; showing every signal."
        C, miss = sim_brief_candidates(ev, pack, recent, n_brief)
        if C.empty:
            return (sim_candidates(ev, recent), miss,
                    f"None of the Brief's names has a ledger signal in the last {max(recent, SIM_BRIEF_LOOK)} sessions; "
                    "showing every signal.")
        return C, miss, ""
    return sim_candidates(ev, recent), [], ""


def _sim_signal_label(r: pd.Series) -> str:
    txt = (f"{r['ticker']} · {LG_SETUPS[r['setup']][1]} · {pd.Timestamp(r['date']):%b %d}"
           + ("" if int(r["age"]) == 0 else f" ({int(r['age'])} session{'' if int(r['age']) == 1 else 's'} ago)"))
    if "brief_order" in r and pd.notna(r["brief_order"]):
        txt = f"Brief #{int(r['brief_order'])} · {txt}" + (" · the Brief's scan" if bool(r.get("brief_match")) else "")
    return txt


def _sim_board(run: Dict[str, Any], ev: pd.DataFrame, C: pd.DataFrame, feats: List[str], sc: Dict[str, Any],
               prm: Dict[str, Any], ab: Dict[str, Any], K: int, H: int) -> pd.DataFrame:
    """Every Brief name's first signal (the Brief's own scan if the ledger has it), simulated with the same settings
    as the single-signal view (shared cache), plus the fitted model's read when one exists."""
    rec = st.session_state.get("sim_fit")
    fit = rec["fit"] if rec and rec["sig"][0] == run["rid"] else None
    rows = []
    for _, cand in C.drop_duplicates("ticker").iterrows():
        out = memo(("sim_fwd", run["rid"], cand["key"], tuple(feats), K, H),
                   lambda: sim_forward(ab["P"], ev, cand, feats, sc, prm, K, H), capacity=300)
        sl, sa, sb = (out.get("st_look") or {}), (out.get("st_all") or {}), (out.get("st_base") or {})
        row = {"brief": int(cand["brief_order"]), "ticker": cand["ticker"], "list": cand["brief_tier"],
               "brief_signal": cand["brief_signal"], "setup": LG_SETUPS[cand["setup"]][1], "same_scan": bool(cand["brief_match"]),
               "date": pd.Timestamp(cand["date"]), "er": sl.get("er", np.nan), "er_lo": sl.get("er_lo", np.nan),
               "er_hi": sl.get("er_hi", np.nan), "p_pos": sl.get("p_er_pos", np.nan), "er_all": sa.get("er", np.nan),
               "er_up": sb.get("er", np.nan),
               "p_exit": (sl.get("p_trim", np.nan) if out.get("rules", {}).get("plan") == "trim"
                          else sl.get("p_trail", np.nan) if out.get("rules", {}).get("trail") else sl.get("p_target", np.nan)),
               "p_big": sl.get("p_big", np.nan), "er_cmp": (out.get("st_cmp") or {}).get("er", np.nan),
               "ess": sl.get("ess", np.nan), "p_open": sl.get("p_open", np.nan),
               "verdict": sim_verdict(sl, sb) if "err" not in out else out["err"][:60]}
        if fit is not None and cand["setup"] in fit["setups"]:
            z = (sim_transform(cand.to_frame().T[fit["feats"]].apply(pd.to_numeric, errors="coerce"), fit["sc"])[0]
                 if fit["feats"] else None)
            mu = sim_mu_draws(fit, cand["setup"], z)
            row["m_er"], row["m_p"] = float(np.median(mu)), float((mu > 0).mean())
        rows.append(row)
    order = ["brief", "ticker", "verdict", "er", "er_lo", "er_hi", "p_pos", "er_all", "er_up", "er_cmp", "p_exit", "p_big",
             "ess", "p_open", "m_er", "m_p", "list", "brief_signal", "setup", "same_scan", "date"]
    Bd = pd.DataFrame(rows)
    return Bd[[c_ for c_ in order if c_ in Bd]] if len(Bd) else Bd


def _sim_paths(run: Dict[str, Any], ev: pd.DataFrame, prm: Dict[str, Any], feats: List[str], sc: Dict[str, Any],
               ab: Dict[str, Any], cutoff: Optional[pd.Timestamp]) -> None:
    ss = st.session_state
    c = st.columns([2.0, 1.0, 1.2, 1.0, 1.0])
    src = c[0].radio("Signals", list(SIM_SOURCES), key="sim_src", horizontal=True, format_func=SIM_SOURCES.get,
                     help="The Brief's top names: the names Brief > Setups puts first (today's focus, this week's, then "
                          "the rest by its rank), matched to their ledger signals. Every signal: whatever fired recently.")
    n_brief = int(c[1].number_input("Brief names", 1, 25, step=1, key="sim_nbrief", disabled=src != "brief",
                                    help=f"How far down the Brief's list to go. {SU_TODAY_N + SU_WEEK_N} = the cards on "
                                         "the Brief (today's focus and this week's)."))
    recent = int(c[2].number_input("Signals from the last N sessions", 0, 30, step=1, key="sim_recent",
                                   help=f"For the Brief's names the window is at least {SIM_BRIEF_LOOK} sessions, the "
                                        "Brief's own 'this week'."))
    K = int(c[3].number_input("Look-alikes", 20, 2000, step=10, key="sim_k"))
    H = int(c[4].number_input("Sessions simulated", 10, 250, step=5, key="sim_h"))
    C, missing, msg = _sim_signal_set(ev, recent, src, n_brief)
    if msg:
        note(msg)
    if C.empty:
        note("No setup fired in that many sessions. Widen the window.")
        return
    P_ = st.column_config.NumberColumn
    if "brief_order" in C:
        pack = ss.get("brief_top") or {}
        sec(f"The Brief's names, simulated (Brief of {pack.get('asof', '')})")
        with st.spinner("Simulating the Brief's names"):
            Bd = _sim_board(run, ev, C, feats, sc, prm, ab, K, H)
        if len(Bd):
            n_sup = int(Bd["verdict"].astype(str).str.startswith("supports").sum())
            n_ag = int(Bd["verdict"].astype(str).str.startswith("against").sum())
            kpi_row([kpi_html("Brief names simulated", f"{len(Bd)}", f"of the first {n_brief} on the Brief"
                              + (f"; {len(missing)} without a ledger signal" if missing else "")),
                     kpi_html("Simulation supports", n_sup, "90% band above 0 and better than random uptrend names",
                              "good" if n_sup else ""),
                     kpi_html("Simulation against", n_ag, "band below 0, or under a 20% chance of E[R] > 0",
                              "bad" if n_ag else ""),
                     kpi_html("Same scan as the Brief", int(Bd["same_scan"].sum()),
                              "the ledger signal is the Brief's own scan; else the name's newest other signal")])
            ru0 = sim_trade_rules(prm, C["setup"].iloc[0])
            exit_lbl = ("trimmed at target" if ru0["plan"] == "trim" else "target first" if not ru0["trail"] else "exit share")
            cmp_lbl = "ledger's exits" if ru0["plan"] == "trim" else "trim and trail"
            show_df(Bd, height=min(520, 40 + 35 * len(Bd)), column_config={
                "brief": P_("Brief #", format="%d"), "list": st.column_config.TextColumn("on the Brief as", width="medium"),
                "brief_signal": st.column_config.TextColumn("the Brief's signal", width="medium"),
                "setup": st.column_config.TextColumn("ledger signal simulated", width="medium"),
                "same_scan": st.column_config.CheckboxColumn("same scan"), "date": st.column_config.DateColumn("signal date"),
                "er": P_("look-alike E[R]", format="%+.2f"), "er_lo": P_("5%", format="%+.2f"), "er_hi": P_("95%", format="%+.2f"),
                "p_pos": P_("P(E[R] > 0)", format="percent"), "er_all": P_("all signals", format="%+.2f"),
                "er_up": P_("uptrend names", format="%+.2f"), "p_exit": P_(exit_lbl, format="percent"),
                "er_cmp": P_(f"E[R], {cmp_lbl}", format="%+.2f",
                             help="The look-alikes' E[R] on the same paths under the other exit plan."),
                "p_big": P_(f"{SIM_BIG_R:g}R+ winners", format="percent"),
                "ess": P_("effective look-alikes", format="%.0f"), "p_open": P_(f"open at {H}", format="percent"),
                "m_er": P_("model E[R]", format="%+.2f"), "m_p": P_("model P(edge)", format="percent"),
                "verdict": st.column_config.TextColumn("simulation", width="small")})
            note("Each Brief name is simulated on its ledger signal: the Brief's own scan when the ledger has it, otherwise "
                 "the name's newest other signal (the 'same scan' box is empty). 'all signals' and 'uptrend names' are "
                 "the reference sets under the same stop and rules; the E[R] column after them runs the same look-alike "
                 "paths under the other exit plan. The model columns appear after a fit in view 2. "
                 "The Brief ranks by its scans and today's tape; the simulation asks what similar past signals went on "
                 "to do. Where they disagree, look closer below.")
        if missing:
            note("On the Brief but not simulated (no ledger signal in the window; the RS-leader scan has no ledger "
                 "setup): " + ", ".join(f"#{m['order']} {m['ticker']} ({m['family']}: {m['signal']})" for m in missing) + ".")
        sec("Look closer at one signal")
    keys = C["key"].tolist()
    lab_of = {r_["key"]: _sim_signal_label(r_) for _, r_ in C.iterrows()}
    _sim_sanitize("sim_pick", keys)
    pick = st.selectbox("Signal", keys, key="sim_pick", format_func=lambda k_: lab_of.get(k_, k_))
    cand = C[C["key"] == pick].iloc[0]
    with st.spinner("Simulating paths"):
        out = memo(("sim_fwd", run["rid"], pick, tuple(feats), K, H),
                   lambda: sim_forward(ab["P"], ev, cand, feats, sc, prm, K, H), capacity=300)
    if "err" in out:
        warnbox(out["err"])
        return
    sl, sa, sb = out["st_look"], out["st_all"], out["st_base"]
    if not sl or "er" not in sl:
        warnbox("None of the simulated paths filled a trade under these rules.")
        return
    rules = out["rules"]
    tone = "good" if sl.get("er_lo", -1) > 0 else ("bad" if sl.get("er_hi", 1) < 0 else "")
    band = lambda s_: (f"90%: {s_['er_lo']:+.2f} to {s_['er_hi']:+.2f}" if "er_lo" in s_ else "")
    exit_kpi = (kpi_html("Trimmed at the target", pct(sl["p_trim"]), f"cut, not working {pct(sl['p_cut'])}; first stop "
                         f"{pct(sl['p_stop'])}; open at session {H}: {pct(sl['p_open'])}") if rules.get("plan") == "trim" else
                kpi_html("Target before stop", pct(sl["p_target"]), f"stopped {pct(sl['p_stop'])}; "
                         f"90%: {pct(sl['pt_lo'])} to {pct(sl['pt_hi'])}") if not rules["trail"] else
                kpi_html("Trailed out", pct(sl["p_trail"]), f"stopped at the first stop {pct(sl['p_stop'])}; "
                         f"still open at session {H}: {pct(sl['p_open'])}"))
    kpi_row([kpi_html("Look-alikes: E[R]", f"{sl['er']:+.2f}R", f"{band(sl)}; P(E[R] > 0) {pct(sl['p_er_pos'])}", tone),
             kpi_html("This setup, all signals", f"{sa.get('er', np.nan):+.2f}R" if "er" in sa else "n/a",
                      f"{band(sa)}; {int(sa.get('paths', 0)):,} paths" if sa else ""),
             kpi_html("Random uptrend names", f"{sb.get('er', np.nan):+.2f}R" if "er" in sb else "n/a",
                      "same stop and rules: what the exit structure alone is worth"),
             exit_kpi,
             kpi_html("Look-alikes used", f"{sl['ess']:.0f} effective", f"{len(out['w'])} nearest of {out['pool_n']:,} in {out['pool']}")])
    tbl = []
    for name, s_ in (("Look-alikes (weighted)", sl), ("This setup, all past signals", sa), ("Random uptrend names", sb)):
        if s_ and "er" in s_:
            tbl.append({"set": name, "paths": int(s_["paths"]), "fill": s_["fill"], "er": s_["er"], "er_lo": s_["er_lo"],
                        "er_hi": s_["er_hi"], "p_win": s_["p_win"], "p_big": s_["p_big"], "p_trim": s_["p_trim"],
                        "p_target": s_["p_target"], "p_stop": s_["p_stop"], "p_trail": s_["p_trail"], "p_cut": s_["p_cut"],
                        "p_time": s_["p_time"], "p_open": s_["p_open"], "hold_win": s_["hold_win"],
                        "hold_loss": s_["hold_loss"], "mae_med": s_["mae_med"]})
    P_ = st.column_config.NumberColumn
    T_ = pd.DataFrame(tbl)
    trim_on = rules.get("plan") == "trim"
    T_ = T_.drop(columns=["p_target", "p_time"] if trim_on else ["p_trim", "p_cut"])
    show_df(T_, column_config={
        "set": st.column_config.TextColumn("Paths from", width="medium"), "paths": P_("paths", format="%d"),
        "fill": P_("filled", format="percent"), "er": P_("E[R]", format="%+.2f"), "er_lo": P_("5%", format="%+.2f"),
        "er_hi": P_("95%", format="%+.2f"), "p_win": P_("win", format="percent"),
        "p_big": P_(f"{SIM_BIG_R:g}R+", format="percent"), "p_trim": P_("trimmed", format="percent"),
        "p_target": P_("target", format="percent"), "p_stop": P_("first stop", format="percent"),
        "p_trail": P_("trailed out", format="percent"), "p_cut": P_("cut, not working", format="percent"),
        "p_time": P_("time", format="percent"), "p_open": P_(f"open at {H}", format="percent"),
        "hold_win": P_("median hold, winners", format="%.0f"), "hold_loss": P_("median hold, losers", format="%.0f"),
        "mae_med": P_("median MAE", format="%+.2f")})
    sc_ = out.get("st_cmp") or {}
    if sc_ and "er" in sc_:
        rc_ = out["rules_cmp"]
        names_ = {True: ("No target, the exit rule on the whole trade" if rules.get("no_target") else "Trim and trail (TraderLion)"),
                  False: "The ledger's exits"}
        cmp_rows = [(names_[trim_on], sl), (names_[not trim_on], sc_)]
        f2, f0, fp = (lambda x: f"{x:+.2f}R"), (lambda x: f"{x:.0f}"), (lambda x: pct(x))
        meas = [("E[R] (90% band)", lambda s_: f"{s_['er']:+.2f}R ({s_['er_lo']:+.2f} to {s_['er_hi']:+.2f})"),
                ("win", lambda s_: fp(s_["p_win"])), ("avg winner", lambda s_: f2(s_["r_win"])),
                ("avg loser", lambda s_: f2(s_["r_loss"])), (f"{SIM_BIG_R:g}R+ winners", lambda s_: fp(s_["p_big"])),
                ("best 5% of trades, avg", lambda s_: f2(s_["r_top5"])), ("best trade", lambda s_: f2(s_["r_max"])),
                ("median hold, winners (sessions)", lambda s_: f0(s_["hold_win"])),
                ("median hold, losers (sessions)", lambda s_: f0(s_["hold_loss"])), (f"open at session {H}", lambda s_: fp(s_["p_open"]))]
        cmpT = pd.DataFrame({"measure": [m_[0] for m_ in meas],
                             **{nm: [(m_[1](s_) if np.isfinite(_n(s_.get("er"), np.nan)) else "n/a") for m_ in meas]
                                for nm, s_ in cmp_rows}})
        sec("The same look-alike paths under both exit plans")
        show_df(cmpT, column_config={"measure": st.column_config.TextColumn("", width="medium")})
        d_er = sl["er"] - sc_["er"]
        note(f"Same {len(out['w'])} look-alike paths, same entry and initial stop; only the exits differ. "
             + (f"Trim and trail: {sim_plan_txt(rules)} " if trim_on else f"Trim and trail: {sim_plan_txt(rc_)} ")
             + f"The plan you're viewing is {d_er:+.2f}R per trade {'better' if d_er >= 0 else 'worse'} than the other on "
             "these paths. Winners held longer and losers cut sooner show up in the two hold rows; the best-5% row "
             "is where a fixed target caps the big winners.")
    atr0 = out["vol0"] / 100.0 * out["c0"]             # the ledger keeps the risk between 0.5 and `cap` ATR
    risk = float(np.clip(out["c0"] - out["lvl"], 0.5 * atr0, rules["cap"] * atr0))
    stop_eff = out["c0"] - risk
    capped_txt = "" if abs(stop_eff - out["lvl"]) < 1e-9 * out["c0"] + 1e-9 else (
        f" (the setup's level {out['lvl']:.2f}, held to {'the widest' if stop_eff > out['lvl'] else 'the narrowest'} "
        f"stop the ledger allows)")
    c1, c2 = st.columns(2)
    with c1:
        tgt = (out["c0"] + rules["tgt"] * risk) if np.isfinite(rules["tgt"]) else None
        show_chart(_sim_fan_chart(sim_fan(out["look"], out["w"]), stop_eff, out["c0"], tgt,
                                  f"{out['ticker']}: look-alike paths at today's volatility (5-95% and 25-75%)",
                                  "trim (approx.)" if rules.get("plan") == "trim" else "target (approx.)"))
    with c2:
        sets_ = [("Look-alikes", out["look"], out["w"]), ("All past signals", out["all"], None),
                 ("Random uptrend names", out["base"], None)]
        if out.get("look_cmp"):
            sets_.append(("Look-alikes, " + ("the ledger's exits" if rules.get("plan") == "trim" else "trim and trail"),
                          out["look_cmp"], out["w"]))
        ch = _sim_r_hist(sets_)
        if ch is not None:
            show_chart(ch)
    add = sl["er"] - sa.get("er", np.nan)
    bits = [_sim_rules_txt(rules, prm, H), f"Stop about {stop_eff:.2f}{capped_txt}, {risk / atr0:.1f} ATR or "
            f"{risk / out['c0'] * 100:.1f}% under the signal close {out['c0']:.2f}; costs {out['cost']:.0f} bp per side.",
            f"Conditioning on the indicators moves E[R] by {add:+.2f}R against all of this setup's signals"
            + (f"; the setup against random uptrend names under the same rules: {sa['er'] - sb['er']:+.2f}R."
               if "er" in sb and "er" in sa else ".")]
    if sl.get("p_open", 0) > 0.2:
        bits.append(f"{pct(sl['p_open'])} of the look-alike trades are still open at session {H} and are marked at "
                    "that close: lengthen the window to see how they end.")
    if out["actual"]:
        bits.append(f"This signal's trade has closed: {out['actual']['r']:+.2f}R ({out['actual']['outcome']}).")
    if sl["ess"] < 30:
        bits.append("Fewer than 30 effective look-alikes: treat the look-alike numbers as a sketch.")
    note(" ".join(bits) + f" The {'trim' if rules.get('plan') == 'trim' else 'target'} line is approximate: the real "
         "entry is the next session's open.")
    with st.expander(f"The {len(out['near'])} nearest look-alikes"):
        nr = out["near"].copy()
        nr["setup"] = nr["setup"].map(lambda s_: LG_SETUPS[s_][1])
        nr["outcome"] = nr["outcome"].map(LG_OUTCOME).fillna("")
        show_df(nr, height=360, column_config={
            "date": st.column_config.DateColumn("signal date"), "r": P_("its own R", format="%+.2f"),
            "sim_r": P_("R with today's stop and vol", format="%+.2f"), "distance": P_(format="%.2f"),
            "weight": P_(format="%.2f"), "scale": P_("vol rescale", format="%.2f")})
    with st.expander("Do look-alikes beat the setup's plain average? (out of sample)"):
        note("For every completed trade after the holdout cutoff, the look-alike forecast uses only trades of the same "
             "setup that finished before the cutoff. Features are standardized on that pre-cutoff pool only. One vote "
             "per setup and date. It uses each look-alike's own R (its own stop), not re-simulated paths, so it checks "
             "the indicators rather than the path machinery.")
        if cutoff is None:
            note("No completed trades.")
        elif st.button("Run the check", key="sim_check_go") or ss.get("sim_check_key") == (run["rid"], tuple(feats), K, str(cutoff)):
            ss["sim_check_key"] = (run["rid"], tuple(feats), K, str(cutoff))
            with st.spinner("Scoring look-alike forecasts"):
                chk = memo(("sim_check", run["rid"], tuple(feats), K, str(cutoff)),
                           lambda: sim_knn_check(ev, feats, sc, cutoff, K))
            if not chk:
                note("Not enough trades on both sides of the cutoff (60 before, 20 after, per setup).")
            else:
                ic = chk["ic"]
                kpi_row([kpi_html("Information coefficient", f"{ic:+.3f}", f"{chk['rows']:,} setup-dates after "
                                  f"{cutoff:%Y-%m-%d}", "good" if ic > 0.05 else ("bad" if ic < 0 else "")),
                         kpi_html("Top third minus bottom third", f"{chk['spread']:+.2f}R", "realized R, by look-alike forecast"),
                         kpi_html("Out-of-sample R squared", f"{chk['r2_oos'] * 100:+.1f}%", "vs each setup's plain average",
                                  "good" if chk["r2_oos"] > 0 else "bad")])
                tc = chk["terc"].assign(tercile=lambda d: d["tercile"].map({0: "Bottom third", 1: "Middle", 2: "Top third"}))
                show_chart(_alt(alt.Chart(tc).mark_bar(color=C_ACCENT).encode(
                    x=alt.X("tercile:N", sort=["Bottom third", "Middle", "Top third"], title="Look-alike forecast"),
                    y=alt.Y("r:Q", title="Realized mean R"), tooltip=["tercile", alt.Tooltip("r:Q", format="+.3f"), "rows"]
                ).properties(title="Realized R after the cutoff, by forecast"), 220))
                by = chk["by"].sort_values("ic", ascending=False)
                show_df(by[["setup_lbl", "rows", "ic", "top_minus_bottom"]], column_config={
                    "setup_lbl": "setup", "rows": P_("setup-dates", format="%d"), "ic": P_("IC", format="%+.3f"),
                    "top_minus_bottom": P_("top - bottom third (R)", format="%+.2f")})
                note("An IC of 0.02 to 0.05 is typical of a real but small edge; near zero or negative means the "
                     "look-alike numbers above add nothing over the setup's average, whatever they say for one signal.")


def _sim_model(run: Dict[str, Any], ev: pd.DataFrame, feats: List[str], cutoff: Optional[pd.Timestamp]) -> None:
    ss = st.session_state
    c = st.columns([2, 1, 1, 1])
    fit_on = c[0].radio("Fit on", ["disc", "all"], key="sim_fit_on", horizontal=True,
                        format_func={"disc": "Dates before the holdout (tests it)", "all": "All dates"}.get)
    chains = int(c[1].number_input("Chains", 2, 8, step=1, key="sim_chains"))
    iters = int(c[2].number_input("Draws per chain", 200, 5000, step=100, key="sim_iters"))
    warm = int(c[3].number_input("Warm-up per chain", 100, 3000, step=100, key="sim_warm"))
    H = int(run["prm"]["horizon"])
    hd = ev.loc[ev["status"] == 0, "hold"].to_numpy(float) if "hold" in ev else np.array([])
    hd = hd[np.isfinite(hd) & (hd > 0)]
    if len(hd):                                       # overlap lags: the longer of the edge window and the 75th-pct hold
        H = max(H, int(np.percentile(hd, 75)))
    sig = (run["rid"], tuple(feats), fit_on, chains, iters, warm, str(cutoff), H)
    go = st.button("Fit the model (MCMC)", key="sim_fit_go")
    if go:
        bar = st.progress(0.0, text="Gibbs sampling")
        fit = sim_fit(ev, feats, cutoff, H, fit_on, chains, iters + warm, warm,
                      progress=lambda x: bar.progress(min(float(x), 1.0), text=f"Gibbs sampling {x * 100:.0f}%"))
        bar.empty()
        if "err" in fit:
            warnbox(fit["err"])
            return
        try:
            msg = sim_save_posterior(fit)
        except Exception as e:
            msg = f"Couldn't save the posterior: {type(e).__name__}: {e}"
        ss["sim_fit"] = {"sig": sig, "fit": fit, "tok": f"{zlib.crc32(repr(sig).encode())}-{time.time():.0f}", "msg": msg}
        ss["sim_k_overlap"] = fit["k"]
    rec = ss.get("sim_fit")
    if not rec:
        note("Fit the model to see which indicators carry an edge once setups are pooled and overlap is charged. "
             "A few thousand signal dates take 5-30 seconds.")
        return
    fit = rec["fit"]
    if rec["sig"] != sig:
        warnbox("Showing the last fit, made with different settings or a different ledger. Fit again to update it.")
    rh = fit["diag"]["rhat"].max()
    es = fit["diag"]["ess"].min()
    kpi_row([kpi_html("Signal dates", f"{fit['rows']:,}", f"{len(fit['setups'])} setups in {len(fit['fams'])} families; "
                      f"{fit['first']:%Y-%m} to {fit['last']:%Y-%m}"),
             kpi_html("Overlap factor k", f"{fit['k']:.1f}", "each date counts as 1/k of an observation"),
             kpi_html("Worst R-hat", f"{rh:.3f}", "chains agree under 1.01", "good" if rh < 1.01 else ("warn" if rh < 1.05 else "bad")),
             kpi_html("Fewest effective draws", f"{es:,.0f}", f"of {fit['chains'] * fit['keep']:,}", "good" if es >= 400 else "warn"),
             kpi_html("Tail thickness (nu)", f"{np.median(fit['nu']):.0f}", "Student-t degrees of freedom; under 5 = fat tails"),
             kpi_html("Sampling time", f"{fit['secs']:.1f}s", rec.get("msg", ""))])
    coef = fit["coef"]
    P_ = st.column_config.NumberColumn
    c1, c2 = st.columns(2)
    with c1:
        if len(coef):
            d = coef.assign(sign=np.select([coef["p_pos"] >= 0.95, coef["p_pos"] <= 0.05], ["helps", "hurts"], "unclear"))
            order = list(d.sort_values("med")["label"])
            col = alt.Color("sign:N", scale=alt.Scale(domain=["helps", "unclear", "hurts"], range=[C_GREEN, C_MUTED, C_RED]),
                            legend=alt.Legend(orient="top", title=None))
            ci = alt.Chart(d).mark_rule(strokeWidth=3).encode(
                y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                x=alt.X("lo:Q", title="R per 1 s.d. (90% interval)"),
                x2="hi:Q", color=col)
            pt = alt.Chart(d).mark_point(filled=True, size=70).encode(
                y=alt.Y("label:N", sort=order), x="med:Q", color=col,
                tooltip=["label", alt.Tooltip("med:Q", format="+.3f"), alt.Tooltip("lo:Q", format="+.3f"),
                         alt.Tooltip("hi:Q", format="+.3f"), alt.Tooltip("p_pos:Q", format=".0%", title="P(> 0)")])
            zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="x:Q")
            show_chart(_alt(alt.layer(ci, pt, zero).properties(title="What each indicator adds within a setup (pooled)"),
                            max(220, 40 * len(d) + 40)))
        else:
            note("No indicators chosen: the model is setup effects only.")
    with c2:
        ef = fit["eff"].copy()
        order = list(ef.sort_values("post")["setup"])
        ci = alt.Chart(ef).mark_rule(color=C_ACCENT, strokeWidth=3).encode(
            y=alt.Y("setup:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        x=alt.X("lo:Q", title="Expected R per trade (90%)"),
            x2="hi:Q")
        pt = alt.Chart(ef).mark_point(filled=True, size=70, color=C_ACCENT).encode(
            y=alt.Y("setup:N", sort=order), x="post:Q",
            tooltip=["setup", "family", alt.Tooltip("post:Q", format="+.3f", title="pooled"), alt.Tooltip("raw:Q", format="+.3f", title="raw mean"),
                     alt.Tooltip("p_pos:Q", format=".0%", title="P(> 0)"), "rows"])
        rw = alt.Chart(ef).mark_point(shape="diamond", size=60, color=C_BLUE, filled=False).encode(y=alt.Y("setup:N", sort=order), x="raw:Q")
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="x:Q")
        show_chart(_alt(alt.layer(ci, pt, rw, zero).properties(
            title="Setups after pooling (dot) vs their raw average (blue diamond)"), max(220, 26 * len(ef))))
    if len(coef):
        show_df(coef[["label", "med", "lo", "hi", "p_pos", "sd_raw"]], column_config={
            "label": st.column_config.TextColumn("indicator", width="medium"), "med": P_("R per 1 s.d.", format="%+.3f"),
            "lo": P_("5%", format="%+.3f"), "hi": P_("95%", format="%+.3f"), "p_pos": P_("P(helps)", format="percent"),
            "sd_raw": P_("1 s.d. in its own units", format="%.3g")})
    hold = fit.get("hold")
    if hold:
        sec("Did the indicators predict the holdout?")
        kpi_row([kpi_html("Holdout signal dates", f"{hold['rows']:,}", f"after {fit['cutoff']:%Y-%m-%d}"),
                 kpi_html("Information coefficient", f"{hold['ic']:+.3f}" if np.isfinite(hold["ic"]) else "n/a",
                          f"t {hold['t']:+.1f} after the overlap charge" if np.isfinite(hold["t"]) else "",
                          "good" if _n(hold["t"]) >= 2 else ("bad" if _n(hold["ic"]) < 0 else "")),
                 kpi_html("Out-of-sample R squared", f"{hold['r2_vs_setup'] * 100:+.2f}%", "vs the setup-only model",
                          "good" if hold["r2_vs_setup"] > 0 else "bad"),
                 kpi_html("Predicted vs realized", f"{hold['pred']:+.2f}R vs {hold['real']:+.2f}R", "average over the holdout")])
        b = hold["bins"].copy()
        if len(b) > 1:
            b["bin"] = b["bin"].map(lambda x: f"Q{int(x) + 1}")
            bars = alt.Chart(b).mark_bar(color=C_ACCENT, opacity=0.6).encode(
                x=alt.X("bin:N", title="Indicator part of the forecast, quintile (Q5 = most favourable)"),
                y=alt.Y("real:Q", title="Mean R"), tooltip=["bin", alt.Tooltip("real:Q", format="+.3f"),
                                                            alt.Tooltip("pred:Q", format="+.3f"), "rows"])
            pts = alt.Chart(b).mark_point(filled=True, size=80, color=C_BLUE).encode(x="bin:N", y="pred:Q")
            show_chart(_alt(alt.layer(bars, pts).properties(title="Holdout: realized (bars) vs predicted (blue)"), 240))
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Does the Student-t fit the rows?** Observed vs model quantiles of the per-date mean R")
        show_df(fit["ppc"], column_config={"observed": P_(format="%+.2f"), "model": P_(format="%+.2f")})
        pp = fit["ppc"].set_index("quantile")
        if pp.loc["1%", "model"] < pp.loc["1%", "observed"] - 0.5:
            note("R is bounded below near the stop and skewed right; the symmetric Student-t puts too much in the left "
                 "tail. That widens the intervals rather than moving the coefficients, and the Next trades view draws "
                 "from the setup's own residuals, not from the t.")
    with c4:
        opts = [f"beta:{f_}" for f_ in fit["feats"]] + [f"a:{s_}" for s_ in fit["setups"]] + ["tau", "sigma", "nu"]
        nm = {**{f"beta:{f_}": sim_label(f_) for f_ in fit["feats"]}, **{f"a:{s_}": LG_SETUPS[s_][1] for s_ in fit["setups"]},
              "tau": "tau (spread of setups in a family)", "sigma": "sigma (noise)", "nu": "nu (tails)"}
        _sim_sanitize("sim_trace", opts)
        which = st.selectbox("Trace", opts, key="sim_trace", format_func=lambda k_: nm.get(k_, k_))
        dr = fit["draws"]
        arr = (dr["beta"][:, :, fit["feats"].index(which[5:])] if which.startswith("beta:")
               else dr["a"][:, :, fit["setups"].index(which[2:])] if which.startswith("a:") else dr[which])
        step = max(1, arr.shape[1] // 300)
        tr = pd.concat([pd.DataFrame({"draw": np.arange(0, arr.shape[1], step), "value": arr[ci_, ::step],
                                      "chain": f"chain {ci_ + 1}"}) for ci_ in range(arr.shape[0])])
        show_chart(_alt(alt.Chart(tr).mark_line(strokeWidth=1, opacity=0.8).encode(
            x=alt.X("draw:Q", title="Draw (after warm-up)"), y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color("chain:N", scale=alt.Scale(range=[C_ACCENT, C_BLUE, C_GREEN, C_RED, C_MUTED, C_ACCENT2, "#9085e9", "#199e70"]),
                            legend=alt.Legend(orient="top", title=None))).properties(
            title="Chains should overlap like noise, with no trend"), 230))
    with st.expander("Diagnostics for every parameter"):
        show_df(fit["diag"], height=320, column_config={"rhat": P_("R-hat", format="%.3f"), "ess": P_("effective draws", format="%.0f")})
    note(f"Coefficients are in R per one standard deviation of each indicator (winsorized at 1-99%), measured "
         "within each setup (indicators are centred on the setup's own average) and pooled across setups; a setup's "
         "own level sits in its effect. Stop distance carries a mechanical part: costs are a bigger share of a "
         f"tight stop's R. Each row counts as 1/{fit['k']:.1f} of an observation, so "
         "the intervals are about that square root wider than a naive fit's. Priors: indicators N(0, 0.25R), "
         "family means N(0, 0.5R), spread of setups in a family half-Cauchy(0.25R). The posterior draws are saved for "
         "the Next trades view and for reuse outside the app.")


def _sim_predictive(run: Dict[str, Any], ev: pd.DataFrame) -> None:
    ss = st.session_state
    rec = ss.get("sim_fit")
    if not rec:
        note("Fit the indicator model first (view 2). This view runs its posterior forward as trades.")
        return
    fit = rec["fit"]
    if rec["sig"][0] != run["rid"]:
        warnbox("The fitted model comes from a different ledger build. Fit it again for this one.")
    ef = fit["eff"].sort_values("post", ascending=False)
    opts = ef["setup_id"].tolist()
    _sim_sanitize("sim_setup", opts)
    c = st.columns([3, 2, 3])
    post_of = {r_.setup_id: f"{r_.setup} ({r_.post:+.2f}R)" for r_ in ef.itertuples()}
    sid = c[0].selectbox("Setup", opts, key="sim_setup", format_func=lambda s_: post_of.get(s_, s_))
    C, _, _ = _sim_signal_set(ev, int(ss.get("sim_recent", 3)), str(ss.get("sim_src", "brief")),
                              int(ss.get("sim_nbrief", SU_TODAY_N + SU_WEEK_N)))
    C = C[C["setup"] == sid] if len(C) else C
    cond_opts = ["typical"] + (["signal"] if len(C) else [])
    _sim_sanitize("sim_cond", cond_opts)
    cond = c[1].radio("Indicators at", cond_opts, key="sim_cond", horizontal=True,
                      format_func={"typical": "the setup's typical",
                                   "signal": ("a Brief name's signal" if str(ss.get("sim_src")) == "brief"
                                              and ss.get("brief_top") else "a live signal")}.get)
    z, ctag = None, "typical"
    if cond == "signal":
        keys = C["key"].tolist()
        _sim_sanitize("sim_pcand", keys)
        lab_c = {r_["key"]: _sim_signal_label(r_) for _, r_ in C.iterrows()}
        pk = c[2].selectbox("Live signal", keys, key="sim_pcand", format_func=lambda k_: lab_c.get(k_, k_))
        row = C[C["key"] == pk]
        if len(row) and fit["feats"]:
            z = sim_transform(row[fit["feats"]].apply(pd.to_numeric, errors="coerce"), fit["sc"])[0]
            ctag = pk
    mu = sim_mu_draws(fit, sid, z)
    e = sim_resid_pool(fit, sid)
    r_emp = fit["resid"].loc[fit["resid"]["setup"] == sid, "r"].to_numpy(float)
    if len(e) < 20:
        warnbox("Fewer than 20 completed trades for this setup in the fit sample.")
        return
    bk = memo(("sim_bk", rec["tok"], sid, ctag), lambda: sim_bayes_kelly(mu, e, r_emp))
    T = memo(("ex_table", run["rid"]), lambda: exp_table(ev))
    open_n = (float(T.set_index("setup_id").loc[sid, "open"]) if T is not None and len(T) and sid in set(T["setup_id"])
              else np.nan)
    p_next = float(((mu[:, None] + e[None, :]) > 0).mean())
    lo, md_, hi = np.percentile(mu, [5, 50, 95])
    kpi_row([kpi_html("P(the edge is real)", pct((mu > 0).mean()), "share of posterior draws with E[R] > 0",
                      "good" if (mu > 0).mean() >= 0.95 else ("bad" if (mu > 0).mean() < 0.5 else "")),
             kpi_html("Expected R per trade", f"{md_:+.2f}R", f"90%: {lo:+.2f} to {hi:+.2f}"),
             kpi_html("Next trade wins", pct(p_next), "posterior predictive"),
             kpi_html("Bayesian Kelly", pct(bk["f_bayes"], 1), f"cautious {pct(bk['f_caut'], 1)} · plug-in {pct(bk['f_plug'], 1)} "
                      "(differs where pooling moved the edge)"),
             kpi_html("Per open trade", pct(bk["f_bayes"] / open_n, 2) if np.isfinite(open_n) and open_n >= 1 else "n/a",
                      f"Bayesian Kelly / {open_n:.1f} open at once" if np.isfinite(open_n) else "")])
    c1, c2 = st.columns(2)
    with c1:
        h_, ed = np.histogram(mu, bins=40)
        dh = pd.DataFrame({"x": (ed[:-1] + ed[1:]) / 2, "n": h_ / h_.sum()})
        dh["side"] = np.where(dh["x"] > 0, "edge > 0", "edge <= 0")
        ch = alt.Chart(dh).mark_bar().encode(
            x=alt.X("x:Q", title="Expected R per trade"), y=alt.Y("n:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("side:N", scale=alt.Scale(domain=["edge > 0", "edge <= 0"], range=[C_GREEN, C_RED]),
                            legend=alt.Legend(orient="top", title=None)))
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="x:Q")
        show_chart(_alt(alt.layer(ch, zero).properties(title=f"Posterior of the edge: {LG_SETUPS[sid][1]}"), 260))
    with c2:
        g = pd.DataFrame({"f": bk["grid"] * 100, "Bayesian (average over draws)": bk["g_bayes"], "plug-in (sample as truth)": bk["g_plug"],
                          "lo": bk["g_p10"], "hi": bk["g_p90"]}).replace([np.inf, -np.inf], np.nan)
        g = g[g["f"] <= max(5.0, 3 * max(bk["f_plug"], bk["f_bayes"]) * 100)]
        lg_ = g.melt("f", ["Bayesian (average over draws)", "plug-in (sample as truth)"], "curve", "growth").dropna()
        band = alt.Chart(g.dropna(subset=["lo", "hi"])).mark_area(color=C_ACCENT, opacity=0.15).encode(
            x=alt.X("f:Q", title="Stake, % of equity per 1R"), y=alt.Y("lo:Q", title="Expected log growth per trade"), y2="hi:Q")
        ln = alt.Chart(lg_).mark_line(strokeWidth=2).encode(
            x="f:Q", y="growth:Q", color=alt.Color("curve:N", scale=alt.Scale(range=[C_ACCENT, C_BLUE]),
                                                   legend=alt.Legend(orient="top", title=None, labelLimit=260)))
        mk = pd.DataFrame([{"f": bk["f_bayes"] * 100, "what": "Bayesian"}, {"f": bk["f_caut"] * 100, "what": "cautious"}])
        rl = alt.Chart(mk).mark_rule(strokeDash=[4, 3], color=C_GREEN).encode(x="f:Q", tooltip=["what", alt.Tooltip("f:Q", format=".2f")])
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=C_MUTED, opacity=0.5).encode(y="y:Q")
        show_chart(_alt(alt.layer(band, ln, rl, zero).properties(
            title="Growth by stake (band: 10-90% of draws; dashed: Bayesian and cautious Kelly)"), 260))
    c = st.columns([2.4, 1, 1, 1])
    size = c[0].radio("Stake for the fan", list(SIM_SIZES), key="sim_size", horizontal=True, format_func=SIM_SIZES.get)
    cust = float(c[1].number_input("Custom % per 1R", 0.0, 50.0, step=0.25, key="sim_custom", disabled=size != "custom"))
    ntr = int(c[2].number_input("Trades", 10, 1000, step=10, key="sim_ntr"))
    ddp = int(c[3].number_input("Drawdown of (%)", 5, 80, step=5, key="sim_dd"))
    f = {"bayes": bk["f_bayes"], "half": bk["f_bayes"] / 2, "caut": bk["f_caut"], "custom": cust / 100}[size]
    eq = memo(("sim_eq", rec["tok"], sid, ctag, round(f, 6), ntr, ddp),
              lambda: sim_equity(mu, e, f, ntr, 2000, ddp / 100, r_emp=r_emp))
    B_, Pl = eq["bayes"], eq.get("plug")
    kpi_row([kpi_html(f"P(a {ddp}% drawdown)", pct(B_["p_dd"]), f"plug-in {pct(Pl['p_dd'])}" if Pl else "",
                      "bad" if B_["p_dd"] > 0.25 else ""),
             kpi_html(f"P(behind after {ntr} trades)", pct(B_["p_loss"]), f"plug-in {pct(Pl['p_loss'])}" if Pl else ""),
             kpi_html("Median ending equity", f"{B_['med_end']:.2f}x", f"plug-in {Pl['med_end']:.2f}x" if Pl else ""),
             kpi_html("Median worst drawdown", pct(B_["mdd_med"]), f"plug-in {pct(Pl['mdd_med'])}" if Pl else ""),
             kpi_html("Stake", pct(f, 2), SIM_SIZES[size])])
    fb = B_["fan"]
    band = alt.Chart(fb).mark_area(color=C_ACCENT, opacity=0.12).encode(
        x=alt.X("trade:Q", title="Trades from now"), y=alt.Y("p05:Q", title="Equity (start = 1)", scale=alt.Scale(type="log")), y2="p95:Q")
    core = alt.Chart(fb).mark_area(color=C_ACCENT, opacity=0.25).encode(x="trade:Q", y="p25:Q", y2="p75:Q")
    med = alt.Chart(fb).mark_line(color=C_ACCENT, strokeWidth=2).encode(x="trade:Q", y="p50:Q")
    layers = [band, core, med]
    if Pl:
        pl = Pl["fan"].melt("trade", ["p05", "p50", "p95"], "q", "eq")
        layers.append(alt.Chart(pl).mark_line(color=C_BLUE, strokeDash=[5, 3], strokeWidth=1.4).encode(
            x="trade:Q", y="eq:Q", detail="q:N", tooltip=["trade", "q", alt.Tooltip("eq:Q", format=".2f")]))
    one = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color=C_MUTED, opacity=0.6).encode(y="y:Q")
    show_chart(_alt(alt.layer(*layers, one).properties(
        title="Equity fan: amber = each path keeps one draw of the edge (5-95%, 25-75%); blue dashed = plug-in 5/50/95%"), 320))
    note("The fans differ because the Bayesian paths carry the uncertainty about the edge itself: a path that drew a "
         "weak edge stays weak for all its trades, so the fan spreads with the number of trades instead of with its "
         "square root. Trades are taken one after another; for positions open at the same time, use the per-open-trade "
         "stake. These are the fitted sample's numbers: the holdout check in view 2 says how far to trust them.")


def _sim_exit_plan(run: Dict[str, Any], ev: pd.DataFrame, view: str, ab) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """The exits control shared by all three views. Returns the run with the plan in its parameters (and a run id that
    keeps each plan's caches apart) and the ledger's trades, re-run under the plan when it is trim and trail."""
    ss = st.session_state
    pl = sim_plan_of(ss)
    c = st.columns([2.6, 1.6])
    plan_k = c[0].radio("Exits", list(SIM_PLANS), key="sim_plan", horizontal=True, format_func=lambda k_: SIM_PLANS.get(k_, k_),
                        help="Trim and trail: sell part at the target, raise the stop on the rest, let it run on a "
                             "moving-average close, and cut trades that aren't working (TraderLion's selling rules). "
                             "The ledger's exits: the Setup ledger's own target or trailing stop and time limits.")
    pop_lbl = (f"No target · all on the {SIM_RUNNER_SHORT.get(pl['runner'], '')}" if not pl["trim_r"] > 0 else
               f"Trim {pl['frac_lbl']} at {pl['trim_r']:g}R · rest on the {SIM_RUNNER_SHORT.get(pl['runner'], '')}")
    with c[1].popover(pop_lbl):
        st.number_input("Trim at (R, 0 = no target)", 0.0, 10.0, step=0.5, key="sim_trim_r",
                        help="The price target, in multiples of the initial risk. TraderLion's examples sell part at 1-3R; "
                             "Kell sells 1/4-1/2 at 3-5R. The ledger's own target is "
                             f"{float(run['prm'].get('tgt', 2.0)):g}R. 0 = no target: the whole trade rides the exit "
                             "below (exit signals instead of a target R).")
        st.radio("Trim size", list(SIM_TRIM_FRACS), key="sim_trim_frac", horizontal=True,
                 format_func=lambda k_: {"1/4": "a quarter", "1/3": "a third", "1/2": "half"}.get(k_, k_),
                 help="Kullamaggie sells 1/3 to 1/2; Kell 1/4 to 1/2; TraderLion's scaling example 20-30% at the first target.")
        st.radio("Then move the stop on the rest to", list(SIM_TRIM_STOPS), key="sim_trim_stop", horizontal=True,
                 format_func=lambda k_: SIM_TRIM_STOPS.get(k_, k_))
        st.selectbox("The rest exits on", list(SIM_RUNNERS), key="sim_runner", format_func=lambda k_: SIM_RUNNERS.get(k_, k_),
                     help="TraderLion trails winners with the 10 or 21-day EMA (fast or slower movers), then the 50-day. "
                          "Exit signals: the first of a close under the 10-day EMA, a distribution day or a climax.")
        if ss.get("sim_runner") == "signals":
            s3 = st.columns(3)
            s3[0].number_input("Distribution: down (%)", 1.0, 15.0, step=0.5, key="sim_dist_drop",
                               help="A distribution day: the close down at least this much on the day...")
            s3[1].number_input("...on volume (x 50-day)", 1.0, 5.0, step=0.25, key="sim_dist_vol",
                               help="...on at least this multiple of the average volume of the 50 sessions before it.")
            s3[2].number_input("Climax: over the 50-day (%)", 5.0, 100.0, step=5.0, key="sim_climax_ext",
                               help="A climax: a close at least this far over the 50-day SMA. Simulated paths carry no "
                                    "volume, so they exit on the EMA and climaxes only.")
        st.radio("Closes under the average", ["1", "2"], key="sim_closes", horizontal=True,
                 format_func=lambda k_: {"1": "one", "2": "two in a row"}.get(k_, k_),
                 help="TraderLion's tip: wait for two closes under the average before selling.")
        st.number_input("Cut a trade not working at session (0 = off)", 0, 30, step=1, key="sim_fail_n",
                        help="Shorter losers: a trade not yet trimmed that closes under the level below at this session "
                             "is sold at that close (a time stop).")
        st.number_input("...if it closes under (R from the entry)", -0.75, 1.0, step=0.25, key="sim_fail_r",
                        help="0 = under the entry price: not working after 5 sessions. -0.25 = a quarter of the risk under it.")
        st.radio("Check", list(SIM_FAIL_MODES), key="sim_fail_mode", horizontal=True,
                 format_func=lambda k_: SIM_FAIL_MODES.get(k_, k_),
                 help="At that close only: one time stop. At any close from then on: stricter; on demo data it cut "
                      "half again as many trades, and some of them would have won.")
        st.number_input("Breakeven before the trim once the high reaches (R, 0 = off)", 0.0, 5.0, step=0.5, key="sim_be_r",
                        help="Kell moves the stop to breakeven once follow-through develops.")
    pl = sim_plan_of(ss)
    tag = zlib.crc32(repr((plan_k, sorted(pl.items()))).encode())
    prm_u = {**run["prm"], "sim_plan": pl if plan_k == "trim" else None,
             "sim_plan_cmp": {"kind": "ledger"} if plan_k == "trim" else pl}
    run_u = {**run, "rid": f"{run['rid']}|x{tag}", "prm": prm_u, "plan": plan_k}
    if plan_k != "trim":
        note("Exits: the Setup ledger's own rules for each setup. The single-signal view also runs the trim-and-trail "
             "plan on the same paths for comparison.")
        return run_u, ev
    rules = sim_trade_rules(prm_u, next(iter(LG_SETUPS)))
    if view != "list" or ab is None:
        note(f"Exits: {sim_plan_txt(rules)} The whole market's bars aren't kept, so the model and next-trades views "
             "score the ledger's own exits for this universe.")
        return {**run_u, "rid": run["rid"], "prm": {**prm_u, "sim_plan": None}, "plan": "ledger"}, ev
    with st.spinner("Re-running the ledger's trades under the trim-and-trail plan"):
        ev_u, _ = sim_relabel_cached(run, ev, ab, pl)
    note(f"Exits: {sim_plan_txt(rules)} Every view uses it: the paths are traded with it, and the ledger's "
         f"{int((ev_u['status'] == 0).sum()):,} trades were re-run with it (same entries and initial stops) for the "
         f"model and the next-trades views.")
    return run_u, ev_u


def render_simulation(cfg, ab, bench_bars, clim, bars) -> None:
    sec("Simulation: look-alike paths, an indicator model fitted by MCMC, and the next trades from its posterior")
    ss = st.session_state
    for k_ in SIM_PERSIST:                             # Streamlit drops a widget's value while the widget isn't drawn
        if k_ in ss:                                   # (view 1's settings while you're on view 3); re-assigning keeps it
            ss[k_] = ss[k_]
    for k_, v_ in SIM_DEFAULTS.items():
        ss.setdefault(k_, v_)
    res = ss.get("lg_res")
    if (not res or not res.get("runs")) and ab is not None:
        ph = st.empty()
        with ph.container():
            note("This tab simulates from the Setup ledger's trades. Build the ledger there, or here with its current settings.")
            go = st.button("Build the ledger with its current settings", key="sim_build")
        if go:
            fams, mset, prm, which, sig = lg_state_params()
            if fams:
                lg_build_store(cfg, ab, bench_bars, clim, bars, fams, mset, prm, which, sig)
            res = ss.get("lg_res")
            if res and res.get("runs"):
                ph.empty()
    if not res or not res.get("runs"):
        if ab is None:
            warnbox("Load a universe of at least 10 names first.")
        with st.expander("How the simulations work"):
            st.markdown(SIM_GUIDE)
        return
    runs = res["runs"]
    keys = [k_ for k_ in ("list", "market") if k_ in runs]
    view = (st.radio("Universe", keys, horizontal=True, key="sim_view", format_func={"list": "Your list", "market": "Whole market"}.get)
            if len(keys) > 1 else keys[0])
    run = runs[view]
    ev = run["ev"]
    if ev is None or not len(ev) or not (ev["status"] == 0).any():
        warnbox("No completed trades in the ledger.")
        return
    with st.expander("How the simulations work, and how to read them"):
        st.markdown(SIM_GUIDE)
    avail = sim_feature_list(ev)
    _sim_sanitize("sim_feats", avail, multi=True, default=SIM_FEATS_DEFAULT)
    feats = st.multiselect("Indicators (used for the look-alikes and the model)", avail, key="sim_feats",
                           format_func=sim_label)
    run, ev = _sim_exit_plan(run, ev, view, ab)
    part = st.radio("View", list(SIM_PARTS), key="sim_part", horizontal=True, format_func=SIM_PARTS.get)
    cutoff = _sim_cutoff(ev, float(ss.get("lg_hold", 0.4)))
    if part == "paths":
        if view != "list" or ab is None:
            note("Forward paths read the daily bars, which are kept for your list. Switch the universe to Your list.")
            return
        base = ev[~ev["setup"].isin(RK_SKIP)]
        sc = memo(("sim_sc", run["rid"], tuple(feats)), lambda: sim_scaler(base[feats]) if feats else {"cols": []})
        _sim_paths(run, ev, run["prm"], feats, sc, ab, cutoff)
    elif part == "model":
        _sim_model(run, ev, feats, cutoff)
    else:
        _sim_predictive(run, ev)


def render_simulation_safe(cfg, ab, bench_bars, clim, bars) -> None:
    try:
        render_simulation(cfg, ab, bench_bars, clim, bars)
    except Exception as e:
        warnbox(f"Simulation: {type(e).__name__}: {e}")
