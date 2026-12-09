"""Options > VRP desk (American) tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
from concurrent.futures import as_completed, ThreadPoolExecutor
from datetime import date, datetime
from typing import Any, Dict, List, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    AV_CHEAP, AV_ETFS, AV_HOLDOUT, AV_RICH, AV_SIM_DEFAULTS, AV_SIM_N, C_ACCENT, C_BLUE, C_MUTED, C_TEXT,
    UNIVERSE_DAYS, _alt, _av_sim_view, _clean_ticker, _n, av_build_structures, av_daily_var, av_default_dte,
    av_demo_remark, av_div_list, av_dividends, av_eval_structure, av_har_fit, av_name_read, av_pick_expiries, av_rate,
    av_signal, av_simulate, earnings_history, extract_contract, fetch_chain, get_bars, kpi_html, kpi_row, note, pct,
    sec, show_chart, show_df, warnbox,
)


# ── scan, then the tab ─────────────────────────────────────────────────────────────────────────────────────────────
AV_SIGNAL_COLOR = {"SELL PREMIUM": "#f5a623", "BUY PREMIUM": "#5b8dee", "FAIR": "#7a7060"}


def av_scan(cfg, names: List[str], bars, bench_bars, dte_hi: int = 200, progress=None) -> Dict[str, Any]:
    """Read every name: bars, the pooled HAR fit, then per name its chain, dividends and the American read."""
    src = cfg["source"]
    r, r_txt = av_rate(cfg)
    need = [t for t in names if t not in bars and t not in bench_bars]
    extra, _ = get_bars(need, UNIVERSE_DAYS, src, cfg["key"], cfg["drop_partial"]) if need else ({}, {})
    B = {t: (bars.get(t) if t in bars else bench_bars.get(t) if t in bench_bars else extra.get(t)) for t in names}
    B = {t: df for t, df in B.items() if df is not None and len(df) >= 300}
    var = {t: av_daily_var(df) for t, df in B.items()}
    model = av_har_fit(var)
    errs = [f"{t}: no daily bars (needs 300 sessions)" for t in names if t not in B]

    def one(t):
        df = B[t]
        spot = float(df["close"].iloc[-1])
        hv = _n(np.log(df["close"]).diff().iloc[-20:].std() * math.sqrt(252), 0.3)
        try:
            raw = fetch_chain(t, dte_hi, src, cfg["key"], spot, hv, cfg["strip"], band=0.30)
            cons = [x for x in (extract_contract(q, date.today()) for q in raw) if x]
            sp = next((x["spot"] for x in cons if x["spot"]), None) or spot
            keep_d = set(av_pick_expiries([c["dte"] for c in cons], 5, dte_hi))
            cons = [c for c in cons if c["dte"] in keep_d]
            try:
                dv = av_dividends(t, src, cfg["key"], sp)
            except Exception:
                dv = pd.DataFrame(columns=["ex_date", "amount", "kind"])
            if src == "demo":
                av_demo_remark(cons, sp, r, av_div_list(dv), t)
            rd = av_name_read(t, cons, sp, var[t], model, dv, r, dte_hi=dte_hi)
            if rd and rd["event"] and not rd["is_etf"]:
                try:
                    eh = earnings_history(t, df["close"], src, cfg["key"])
                    if len(eh) >= 2:
                        sd_real = float(eh["abs_move"].tail(4).mean()) * math.sqrt(math.pi / 2)
                        rd = av_name_read(t, cons, sp, var[t], model, dv, r, event_sd_real=sd_real, dte_hi=dte_hi)
                except Exception:
                    pass
            return t, rd, None if rd else "too few priced contracts"
        except Exception as e:
            return t, None, f"{type(e).__name__}: {e}"

    reads: Dict[str, Dict[str, Any]] = {}
    todo = [t for t in names if t in B]
    with ThreadPoolExecutor(max_workers=1 if src == "demo" else 4) as ex:
        futs = [ex.submit(one, t) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            t, rd, err = f.result()
            if rd:
                reads[t] = rd
            elif err:
                errs.append(f"{t}: {err}")
            if progress is not None:
                progress.progress(i / max(1, len(todo)), text=f"Chains {i}/{len(todo)}")
    order = {t: i for i, t in enumerate(names)}
    return {"reads": dict(sorted(reads.items(), key=lambda kv: order.get(kv[0], 999))), "model": model, "rate": r,
            "rate_txt": r_txt, "errors": errs, "as_of": datetime.now().isoformat(timespec="seconds"), "source": src,
            "strip": bool(cfg["strip"]), "closes": {t: B[t]["close"] for t in reads}}


def av_board(res: Dict[str, Any], rich: float = AV_RICH, cheap: float = AV_CHEAP) -> pd.DataFrame:
    rows = []
    for t, rd in res["reads"].items():
        tm = rd["term"]
        rows.append({"sym": t, "kind": "ETF" if rd["is_etf"] else "stock", "spot": rd["spot"], "signal": av_signal(rd, rich, cheap),
                     "iv30": rd["iv30"], "fair30": rd["fair30"], "vrp_pts": rd["vrp30_pts"], "vrp_log": rd["vrp30_log"],
                     "z": rd["z30"], "rv21": rd["rv21"], "har21": rd["har21"], "event": bool(tm["event_in"].any()),
                     "event_exp": rd["event"]["expiration"] if rd["event"] else "",
                     "eep_put": rd["eep_atm_put"], "next_ex": rd["next_ex"] or "", "next_div": rd["next_div"],
                     "from_marks": rd["from_marks"], "term_slope": float(tm["vrp_log"].iloc[-1] - tm["vrp_log"].iloc[0])})
    df = pd.DataFrame(rows)
    if len(df):
        st_ = df["kind"] == "stock"
        df["rank"] = np.nan
        if st_.sum() >= 3:
            df.loc[st_, "rank"] = df.loc[st_, "vrp_log"].rank(pct=True)
    return df


def _av_names(ss, ab) -> Tuple[List[str], str]:
    snap = ab["snap"] if ab else pd.DataFrame()
    pack = ss.get("brief_top") or {}
    brief = [r_["ticker"] for r_ in pack.get("rows", [])]
    scr = ss.get("screener_names") or []
    c = st.columns([1.7, 0.8, 2.2, 1.1])
    opts = ["brief", "screener", "top", "list"]
    pick = c[0].radio("Names", opts, key="av_src", index=0 if brief else (1 if scr else 3),
                      format_func={"brief": f"Brief ({len(brief)})", "screener": f"Screener ({len(scr)})",
                                   "top": "Top composite", "list": "My list"}.get, horizontal=True)
    n_top = int(c[1].number_input("How many", 3, 60, 15, 1, key="av_n"))
    txt = c[2].text_input("My list", "NVDA, AAPL, MSFT, AMZN, META", key="av_txt", disabled=pick != "list")
    with_idx = c[3].checkbox("Add SPY, QQQ, IWM", True, key="av_idx")
    if pick == "brief":
        names = brief[:n_top]
    elif pick == "screener":
        names = scr[:n_top]
    elif pick == "top" and len(snap):
        names = list(snap["composite"].dropna().sort_values(ascending=False).index[:n_top])
    else:
        names = [t for t in (_clean_ticker(x) for x in txt.split(",")) if t][:n_top]
    if with_idx:
        names = list(dict.fromkeys(list(AV_ETFS) + names))
    return names, pick


def render_vrp_desk(cfg, ab, bars, bench_bars) -> None:
    ss = st.session_state
    src = cfg["source"]
    if src not in ("massive", "demo"):
        warnbox("The VRP desk reads option chains: choose Massive or Demo.")
        return
    sec("VRP desk: American options, implied against forecast vol")
    names, _ = _av_names(ss, ab)
    with st.popover("Thresholds"):
        rich = st.number_input("Sell premium at ln(IV / forecast) of at least", 0.0, 1.0, AV_RICH, 0.01, key="av_rich",
                               help="30-day American ATM IV over the HAR forecast, in logs: 0.10 is IV about 10% above it.")
        cheap = st.number_input("Buy premium at ln(IV / forecast) of at most", -1.0, 0.5, AV_CHEAP, 0.01, key="av_cheap")
        dte_hi = int(st.number_input("Expiries out to (days)", 45, 400, 200, 5, key="av_dte_hi"))
    if st.button(f"Scan {len(names)} chains", key="av_go"):
        prog = st.progress(0.0, text="Bars and the vol forecast")
        ss["av_res"] = av_scan(cfg, names, bars, bench_bars, dte_hi, prog)
        ss.pop("av_sim", None)
        prog.empty()
    res = ss.get("av_res")
    if not res or not res["reads"]:
        note("Every US equity and ETF option is American: the holder can exercise any day, so a short call can be assigned "
             "the day before an ex-dividend date and a deep in-the-money short put once its time value drops under the "
             "interest on the strike. The desk prices every contract on a binomial tree with the name's dividends and the "
             "T-bill rate, backs the American IV out of the market's price, and compares it with a HAR-RV forecast of the "
             "vol the stock will deliver over each expiry. Rich names get credit spreads and condors, cheap ones debit "
             "spreads and calendars, and a simulator trades the chosen spread through to the correction under several exit "
             "rules, with and without a share delta hedge.")
        for e in (res or {}).get("errors", [])[:8]:
            st.caption(e)
        with st.expander("How the VRP desk works, and the sources"):
            st.markdown(AV_GUIDE)
        return
    reads, model = res["reads"], res["model"]
    if res["strip"] or res["source"] == "demo":
        warnbox("Approximate prices: Options Starter carries no bid or ask, so each contract's price is its last trade or the "
                "day's VWAP, which can be hours old. The desk backs an American IV out of each print, drops prints more than "
                "25% off the feed's IV as stale, and prices spreads off a smile fitted through the rest. Check a live quote "
                "before you trade any number here." + (" Demo data: chains and prints are synthetic." if res["source"] == "demo" else ""))
    n_div = sum(len(rd["divs_df"]) for rd in reads.values())
    n_dec = sum(int((rd["divs_df"]["kind"] == "declared").sum()) for rd in reads.values() if len(rd["divs_df"]))
    note(f"Rate: {res['rate_txt']}. Dividends: {n_div} ex-dates ahead across the names, {n_dec} declared, the rest projected "
         f"from the last regular dividend. Scanned {res['as_of']}.")

    # 1 · the forecast's own record
    sec("1 · The vol forecast, scored out of sample")
    oos = model.get("oos", {})
    o21, o63 = oos.get(21), oos.get(63)
    k_ = []
    for h_, o in ((21, o21), (63, o63)):
        if o:
            better = o["qlike_har"] < o["qlike_rv21"]
            k_.append(kpi_html(f"{h_}-session forecast loss (QLIKE)", f"{o['qlike_har']:.3f} vs {o['qlike_rv21']:.3f}",
                               f"HAR vs last month's realized vol; {1 - o['qlike_har'] / o['qlike_rv21']:+.0%} "
                               f"{'better' if better else 'worse'}", "good" if better else "bad"))
            k_.append(kpi_html(f"{h_}-session vol error", f"{o['rmse_har'] * 100:.1f} vs {o['rmse_rv21'] * 100:.1f} pts",
                               f"RMSE; HAR bias {o['bias_har'] * 100:+.1f} pts"))
    k_.append(kpi_html("Fitted on", f"{model['names']} names", f"last {AV_HOLDOUT} sessions held out, then refit on all"))
    kpi_row(k_)
    with st.expander("The HAR coefficients by horizon"):
        cf = pd.DataFrame([{"sessions ahead": h_, "const": b[0], "day": b[1], "week": b[2], "month": b[3], "year": b[4],
                            "resid sd (log var)": math.sqrt(model["s2"][h_]),
                            "out-of-sample QLIKE vs RV21": (oos[h_]["qlike_har"] / oos[h_]["qlike_rv21"]) if h_ in oos else np.nan}
                           for h_, b in model["coefs"].items()])
        show_df(cf.round(3))
        note("Each row is one regression, pooled over the scanned names: the log of the next h sessions' average daily "
             "variance on the logs of the last day's, week's, month's and year's (Corsi 2009, with a yearly term so each "
             "name reverts to its own level). Daily variance is the overnight gap squared plus Garman-Klass on the session. "
             "QLIKE is the loss that ranks variance forecasts robustly to noise in the realized proxy (Patton 2011); under "
             "1.0 in the last column means the HAR beat simply using last month's realized vol.")

    # 2 · the board
    bd = av_board(res, rich, cheap)
    sec("2 · VRP board: 30-day American ATM IV against the forecast")
    n_s, n_b = int((bd["signal"] == "SELL PREMIUM").sum()), int((bd["signal"] == "BUY PREMIUM").sum())
    etf_med = bd.loc[bd["kind"] == "ETF", "vrp_pts"].median()
    stk_med = bd.loc[bd["kind"] == "stock", "vrp_pts"].median()
    kpi_row([kpi_html("Sell premium", n_s, f"ln(IV/forecast) ≥ {rich:+.2f}", "warn" if n_s else ""),
             kpi_html("Buy premium", n_b, f"ln(IV/forecast) ≤ {cheap:+.2f}", "info" if n_b else ""),
             kpi_html("Fair", int((bd["signal"] == "FAIR").sum()), "no edge in the vol price: no position"),
             kpi_html("Median VRP, ETFs", f"{etf_med:+.1f} pts" if np.isfinite(_n(etf_med, np.nan)) else "n/a", "IV minus forecast"),
             kpi_html("Median VRP, stocks", f"{stk_med:+.1f} pts" if np.isfinite(_n(stk_med, np.nan)) else "n/a", "IV minus forecast"),
             kpi_html("Events in a window", int(bd["event"].sum()), "an earnings-style jump in the term structure")])
    P_ = st.column_config.NumberColumn
    show_df(bd.sort_values("vrp_log", ascending=False), height=min(560, 40 + 35 * len(bd)), column_config={
        "spot": P_(format="%.2f"), "iv30": P_("IV 30d (American)", format="percent"), "fair30": P_("forecast 30d", format="percent"),
        "vrp_pts": P_("VRP pts", format="%+.1f"), "vrp_log": P_("ln(IV/fcst)", format="%+.2f"),
        "z": P_("VRP / forecast error", format="%+.1f"), "rv21": P_("RV 1m", format="percent"), "har21": P_("HAR 1m", format="percent"),
        "event": st.column_config.CheckboxColumn("event"), "event_exp": st.column_config.TextColumn("event expiry"),
        "eep_put": P_("early-exercise share, ATM put", format="percent"), "next_ex": st.column_config.TextColumn("next ex-div"),
        "next_div": P_("dividend", format="$%.2f"), "from_marks": P_("IVs from prints", format="percent"),
        "term_slope": P_("VRP long − short", format="%+.2f"), "rank": P_("rank in stocks", format="percent")})
    bd_c = bd.assign(err=[reads[s_]["err30"] for s_ in bd["sym"]])
    bd_c["lo"], bd_c["hi"] = bd_c["vrp_log"] - bd_c["err"], bd_c["vrp_log"] + bd_c["err"]
    doms = [k for k in AV_SIGNAL_COLOR if k in set(bd_c["signal"])]
    base = alt.Chart(bd_c, title="VRP by name, with ±1 forecast error").encode(
        y=alt.Y("sym:N", sort=list(bd_c.sort_values("vrp_log", ascending=False)["sym"]), title=None))
    bars_ = base.mark_bar(size=12).encode(
        x=alt.X("vrp_log:Q", title="ln(30-day American IV / forecast)"),
        color=alt.Color("signal:N", scale=alt.Scale(domain=doms, range=[AV_SIGNAL_COLOR[k] for k in doms]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["sym", "signal", alt.Tooltip("vrp_pts:Q", format="+.1f", title="VRP pts"),
                 alt.Tooltip("iv30:Q", format=".1%"), alt.Tooltip("fair30:Q", format=".1%"), alt.Tooltip("z:Q", format="+.1f")])
    errb = base.mark_rule(color=C_TEXT, opacity=0.55).encode(x="lo:Q", x2="hi:Q")
    rules = alt.Chart(pd.DataFrame({"x": [cheap, 0.0, rich], "w": ["cheap", "zero", "rich"]})).mark_rule(
        strokeDash=[4, 3], color=C_MUTED).encode(x="x:Q")
    show_chart(_alt(alt.layer(bars_, errb, rules), 26 * len(bd_c) + 70))
    note("The forecast is for the vol the stock will deliver; implied vol normally sits above it, most for index ETFs, "
         "because sellers are paid to carry crash risk (Carr and Wu 2009; Bollerslev, Tauchen and Zhou 2009). For single "
         "names the premium is smaller and mostly the market's part of their risk (Driessen, Maenhout and Vilkov 2009; "
         "Duan and Wei 2009), so a rich single name is often a name with an event, or simply one the market fears. The "
         "thin line is one forecast error either way: a bar whose line crosses zero is not a reliable gap.")

    # 3 · one name
    sec("3 · One name: the term structure, the smile and the prints off it")
    order_ = list(bd.assign(a=bd["vrp_log"].abs()).sort_values("a", ascending=False)["sym"])
    pick = st.selectbox("Name", order_, key="av_pick")
    rd = reads[pick]
    tm, ct = rd["term"], rd["contracts"]
    sig = av_signal(rd, rich, cheap)
    tone = "warn" if sig == "SELL PREMIUM" else ("info" if sig == "BUY PREMIUM" else "")
    kpi_row([kpi_html("Read", sig, f"{pick} at {rd['spot']:,.2f}", tone),
             kpi_html("IV 30d (American)", pct(rd["iv30"], 1), f"forecast {pct(rd['fair30'], 1)}; RV 1m {pct(rd['rv21'], 1)}"),
             kpi_html("VRP", f"{rd['vrp30_pts']:+.1f} pts", f"{rd['z30']:+.1f}x the forecast's typical error"),
             kpi_html("Early-exercise premium", pct(rd["eep_atm_put"], 2), "share of the ATM put's price, 20-75 days"),
             kpi_html("Next ex-dividend", rd["next_ex"] or "none ahead", f"${rd['next_div']:.2f}" if rd["next_ex"] else ""),
             kpi_html("IVs from prints", pct(rd["from_marks"]), "the rest from the feed (no print, or a stale one)")])
    if rd["event"]:
        ev = rd["event"]
        how = ("the name's last four reports" if rd.get("event_sd_real") else "the market's own pricing (no report history, so no "
               "edge is claimed on the event)")
        warnbox(f"{pick}: an event is priced into the {ev['expiration']} expiry (about ±{ev['event_abs_move'] * 100:.1f}%). "
                f"The forecast for that expiry and later ones adds the event's variance from {how}.")
    c1, c2 = st.columns([1, 1])
    with c1:
        tl = tm.melt("dte", ["atm_iv", "fair_vol", "feed_atm"], var_name="line", value_name="vol").dropna()
        tl["line"] = tl["line"].map({"atm_iv": "market (American, from prints)", "fair_vol": "forecast", "feed_atm": "feed IV"})
        ch = alt.Chart(tl, title=f"{pick}: ATM IV by expiry against the forecast").mark_line(point=True).encode(
            x=alt.X("dte:Q", title="days to expiry"), y=alt.Y("vol:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
            color=alt.Color("line:N", scale=alt.Scale(domain=["market (American, from prints)", "forecast", "feed IV"],
                                                      range=[C_ACCENT, C_BLUE, C_MUTED]), legend=alt.Legend(orient="top", title=None)),
            strokeDash=alt.condition(alt.datum.line == "feed IV", alt.value([3, 3]), alt.value([1, 0])),
            tooltip=["dte", "line", alt.Tooltip("vol:Q", format=".1%")])
        show_chart(_alt(ch, 300))
    dsel = av_default_dte(rd)
    with c2:
        e_ = ct[(ct["dte"] == dsel)].copy()
        e_["k_rel"] = e_["strike"] / rd["spot"] - 1
        otm = e_[((e_["type"] == "put") & (e_["strike"] <= rd["spot"])) | ((e_["type"] == "call") & (e_["strike"] >= rd["spot"]))]
        pts = otm.dropna(subset=["iv_mark"])
        lines = otm.sort_values("k_rel").melt("k_rel", ["iv_smooth", "iv_fair"], var_name="curve", value_name="iv")
        lines["curve"] = lines["curve"].map({"iv_smooth": "market smile", "iv_fair": "fair (forecast x shape)"})
        lc = alt.Chart(lines, title=f"Smile at {dsel} days: prints, the fitted smile and the fair one").mark_line().encode(
            x=alt.X("k_rel:Q", title="strike vs spot", axis=alt.Axis(format="+%")), y=alt.Y("iv:Q", title=None, axis=alt.Axis(format="%"),
                                                                                          scale=alt.Scale(zero=False)),
            color=alt.Color("curve:N", scale=alt.Scale(domain=["market smile", "fair (forecast x shape)"], range=[C_ACCENT, C_BLUE]),
                            legend=alt.Legend(orient="top", title=None)))
        pc = alt.Chart(pts).mark_circle(size=34, color=C_TEXT, opacity=0.7).encode(
            x="k_rel:Q", y="iv_mark:Q", tooltip=["type", "strike", alt.Tooltip("mark:Q", format=".2f"), "mark_src",
                                                 alt.Tooltip("iv_mark:Q", format=".1%"), alt.Tooltip("iv_smooth:Q", format=".1%")])
        show_chart(_alt(lc + pc, 300))
    off = ct[((ct["type"] == "put") & (ct["strike"] <= rd["spot"])) | ((ct["type"] == "call") & (ct["strike"] >= rd["spot"]))]
    off = off[(off["iv_src"] == "mark") & (off["delta"].abs().between(0.05, 0.60)) & (off["resid_iv"].abs() >= 0.02)].copy()
    off["a"] = off["resid_iv"].abs()
    off = off.sort_values("a", ascending=False).head(12)
    if len(off):
        show_df(off[["expiration", "dte", "type", "strike", "mark", "mark_src", "iv_mark", "iv_smooth", "resid_iv", "resid_px",
                     "value_fair", "edge_vrp", "eep", "delta", "volume", "oi"]].assign(resid_iv=off["resid_iv"] * 100),
                height=min(460, 40 + 35 * len(off)), column_config={
                    "mark": P_("print", format="%.2f"), "iv_mark": P_("IV of the print", format="percent"),
                    "iv_smooth": P_("smile IV", format="percent"), "resid_iv": P_("off the smile, pts", format="%+.1f"),
                    "resid_px": P_("off the smile, $", format="%+.2f"), "value_fair": P_("fair value", format="%.2f"),
                    "edge_vrp": P_("smile − fair, $", format="%+.2f"), "eep": P_("early-exercise premium", format="%.3f"),
                    "delta": P_("American delta", format="%+.2f")})
        note("Out-of-the-money prints more than 2 vol points off the name's own fitted smile. Two different gaps: 'off the smile' "
             "is this one print against its neighbors (a real dislocation, or a print hours older than the spot it's being "
             "read against: with no quotes there is no telling them apart, so check the live market); 'smile − fair' is the "
             "whole smile against the forecast, the VRP itself, in dollars per share.")
    else:
        note("No out-of-the-money print sits 2 vol points or more off the fitted smile.")

    # 4 · structures
    sec("4 · Spreads that put the VRP to work, priced American")
    dtes = list(tm["dte"])
    cc = st.columns([1.3, 1, 1, 1])
    d_pick = cc[0].selectbox("Expiry", dtes, index=dtes.index(dsel) if dsel in dtes else 0, key=f"av_dte_{pick}",
                             format_func=lambda d: f"{tm.set_index('dte').loc[d, 'expiration']} ({d} days)")
    sd_ = cc[1].number_input("Short-leg delta", 0.10, 0.45, 0.25, 0.05, key="av_sd")
    wd_ = cc[2].number_input("Wing delta", 0.03, 0.30, 0.10, 0.01, key="av_wd")
    cost_f = cc[3].number_input("Half-spread, % of price", 0.0, 15.0, 2.0, 0.5, key="av_cost",
                                help="Capped at 1bp of the stock for ETFs and 5bp for single names, never under a cent.") / 100
    if wd_ >= sd_:
        warnbox("The wing delta has to be under the short-leg delta.")
        return
    S_ = av_build_structures(rd, int(d_pick), sd_, wd_)
    ev_ = {k: av_eval_structure(rd, k, v, cost_f) for k, v in S_.items()}
    want = "sell" if sig == "SELL PREMIUM" else ("buy" if sig == "BUY PREMIUM" else "")
    stab = pd.DataFrame([{"structure": k, "fits": ("yes" if e["side"] == want else "no") if want else "fair vol",
                          "strikes": e["strikes"], "kind": e["kind"], "price": abs(e["net"]) * 100,
                          "max_loss": e["max_loss"] * 100, "max_gain": e["max_gain"] * 100, "edge": e["edge"] * 100,
                          "costs": e["costs"] * 100, "edge_net": e["edge_after_costs"] * 100,
                          "edge_risk": 100 * e["edge_after_costs"] / e["max_loss"] if e["max_loss"] > 0 else np.nan,
                          "pop": e["pop"], "delta": e["delta"] * 100, "vega": e["vega"] * 100, "theta": e["theta"] * 100,
                          "eep": e["eep"] * 100, "flags": "; ".join(e["flags"])} for k, e in ev_.items()])
    if stab.empty:
        note("No spread fits the strikes listed for that expiry.")
        return
    stab = stab.sort_values(["fits", "edge_risk"], ascending=[False, False])
    show_df(stab, height=min(330, 40 + 35 * len(stab)), column_config={
        "price": P_("credit / debit", format="$%.0f"), "max_loss": P_("max loss", format="$%.0f"), "max_gain": P_("max gain", format="$%.0f"),
        "edge": P_("edge at forecast", format="$%+.0f"), "costs": P_("costs in and out", format="$%.0f"),
        "edge_net": P_("edge after costs", format="$%+.0f"), "edge_risk": P_("edge / max loss", format="%+.1f%%"),
        "pop": P_("P(profit) at expiry", format="percent"), "delta": P_("delta (shares)", format="%+.0f"),
        "vega": P_("vega $/pt", format="%+.0f"), "theta": P_("theta $/day", format="%+.1f"),
        "eep": P_("early-exercise premium $", format="%+.1f"), "flags": st.column_config.TextColumn("assignment", width="large")})
    note("Per contract. Prices are the tree's American value at the market's fitted smile; 'edge at forecast' is what the "
         "spread is worth at the forecast's smile minus what it costs: the profit a delta-hedger expects if the stock delivers "
         "the forecast vol. P(profit) is at expiry, lognormal at the forecast vol. The early-exercise premium is the part of "
         "the price that pays for the right to exercise early: positive when you hold it, negative when you've sold it to "
         "someone else. Credit spreads: the short leg near the short delta, the wing near the wing delta; debit spreads buy "
         "about 50 delta and sell the short delta; the calendar sells this expiry and buys one about a month later.")
    for k, e in ev_.items():
        for f_ in e["flags"]:
            warnbox(f"{k}: {f_}")

    # 5 · the simulator
    sec("5 · Exit or hedge when it corrects: the simulator")
    names_s = list(stab["structure"])
    s_pick = st.selectbox("Structure", names_s, key=f"av_struct_{pick}")
    st_e = ev_[s_pick]
    with st.popover("Simulator settings"):
        p_ = dict(AV_SIM_DEFAULTS)
        p_["n"] = int(st.number_input("Paths", 300, 6000, AV_SIM_N, 100, key="av_n_paths"))
        p_["half_life"] = int(st.number_input("IV correction half-life, sessions (0 = it never corrects)", 0, 120, 10, 1, key="av_hl"))
        p_["tp"] = st.number_input("Take profit at this share of the max gain", 0.1, 1.0, 0.50, 0.05, key="av_tp")
        p_["stop_credit"] = st.number_input("Credit spreads: stop at a loss of this many times the credit", 0.5, 5.0, 2.0, 0.25, key="av_stc")
        p_["stop_debit"] = st.number_input("Debit spreads: stop at a loss of this share of the debit", 0.1, 1.0, 0.50, 0.05, key="av_std")
        p_["vrp_close"] = st.number_input("Exit when this share of the VRP gap has closed", 0.25, 1.0, 0.75, 0.05, key="av_vc")
        p_["dte_exit"] = int(st.number_input("Time exit at this many days left", 1, 60, 21, 1, key="av_dx"))
        p_["band"] = st.number_input("Hedge: rebalance when net delta passes (per share)", 0.02, 0.5, 0.10, 0.01, key="av_band")
        p_["hedge_bp"] = st.number_input("Hedge: share cost, bp per trade", 0.0, 20.0, 2.0, 0.5, key="av_hbp")
        p_["cost_frac"] = cost_f
    key_ = (pick, s_pick, st_e["strikes"], st_e["dte"], tuple(sorted(p_.items())), res["as_of"])
    sim = ss.get("av_sim")
    if sim is None or sim.get("key") != key_:
        if st.button(f"Simulate the {s_pick}", key="av_sim_go"):
            with st.spinner("Trading the spread through the paths"):
                out = av_simulate(rd, st_e, res["closes"][pick], model, p_)
            ss["av_sim"] = {"key": key_, "out": out}
            sim = ss["av_sim"]
        else:
            note(f"{s_pick}: {st_e['strikes']}, {st_e['dte']} days. Paths are the stock's own returns at the forecast vol, "
                 "with the IV correcting toward the forecast at the half-life you set.")
            sim = None
    if sim and sim.get("key") == key_ and sim.get("out"):
        _av_sim_view(sim["out"], st_e, pick)
    elif sim and sim.get("key") == key_:
        note("Not enough history to simulate this name.")
    with st.expander("How the VRP desk works, and the sources"):
        st.markdown(AV_GUIDE)
    for e in res.get("errors", [])[:8]:
        st.caption(e)


AV_GUIDE = """
**What the desk is for.** You sell options when they are priced for more movement than the stock is likely to deliver,
buy them when they're priced for less, and get out (or hedge) as the gap closes. Spreads cap what a wrong call can cost.

**American, all the way through.** US equity and ETF options (SPY, QQQ and IWM included) can be exercised any day.
- *Pricing:* a 150-step Cox-Ross-Rubinstein tree with the name's cash dividends (Hull's escrowed-dividend tree: the
  stock less the dividends' present value is the random part, and the dividends are added back when the tree checks
  whether exercising beats holding) and the 3-month T-bill (FRED DTB3) as the rate. Delta, gamma and theta come off
  the tree; vega by a 1-point bump.
- *Implied vol:* backed out of each print by taking off the early-exercise premium (American minus European on the
  same tree, so the tree's error cancels), inverting the European price, and repeating twice.
- *Dividends:* Massive's dividends endpoint (declared ex-dates), then the last regular dividend carried forward at its
  frequency. Demo data uses a made-up schedule.
- *Assignment:* a short call is likely to be assigned the day before an ex-dividend date when it is in the money with
  less time value than the dividend; a deep in-the-money short put once its time value is under the interest on the
  strike. Both are flagged on the spreads and played out in the simulator.
- *Simulator repricing:* Barone-Adesi and Whaley (1987), with the dividends as an equivalent yield, because it's a few
  hundred times faster than a tree over thousands of paths. It runs a few cents under the tree on deep in-the-money
  puts, and each P&L is measured against its own entry value so that bias cancels.

**The forecast.** HAR-RV (Corsi 2009): next h sessions' average daily variance on the last day's, week's, month's and
year's, in logs, one regression per horizon pooled over the names you scan. Daily variance is the overnight gap squared
plus Garman-Klass. It is scored on the last 250 sessions it didn't see, against simply using last month's realized vol
(QLIKE loss, Patton 2011). If it doesn't beat that, the board's VRP isn't worth much.

**The VRP.** ln(30-day American ATM IV / forecast). The board marks it rich at +0.10 and cheap at −0.05 (change these
under Thresholds) and shows it against the forecast's typical error.
- Index options carry the largest and most reliable premium: sellers are paid for crash risk (Carr and Wu 2009;
  Bollerslev, Tauchen and Zhou 2009).
- In single stocks it is smaller and tied to how much of the name's risk is the market's (Duan and Wei 2009; Driessen,
  Maenhout and Vilkov 2009, who also find the correlation premium can't be harvested once trading costs are paid).
- Cross-sectionally, stocks whose realized vol runs well under implied have earned less on their options (Goyal and
  Saretto 2009).
- An earnings-style jump in the term structure is handled separately: the forecast adds the name's own average report
  move when the report history is available, else the market's, so no edge is claimed on an event the desk can't price.

**Mispricing, two kinds.** The whole smile against the forecast (the VRP, in dollars), and one print against its own
smile (a dislocation, or just an old print: with Options Starter there's no bid or ask to tell them apart). Fair value
keeps the market's skew: fair IV at each strike = forecast × (market IV there / market ATM IV), so a steep put skew
isn't counted as an edge by itself.

**Structures.** Rich: put credit spread, call credit spread, iron condor. Cheap: call and put debit spreads, an ATM
calendar. Strikes by American delta (short about 0.25, wing about 0.10; debits buy about 0.50). Each shows the edge at
the forecast in dollars and as a share of the max loss, costs in and out, P(profit) at expiry, net greeks and the
early-exercise premium in the legs. Calendars are long vol in the back month and short it in the front, so the edge
depends on the forecast's own term structure: a falling forecast makes the front cheap and the calendar rich.

**Exits and hedges.** The simulator runs the spread through simulated paths and scores seven rules on the same paths:
hold to expiry; take profit at 50% of the max gain; stop at 2× the credit (or half the debit); exit when 75% of the VRP
gap has closed; exit at 21 days left; all four together; all four plus a share delta hedge rebalanced when the net delta
passes the band. Take-profit-at-50% and 21-days-left are the common premium-seller rules (tastytrade's research made
them popular); the VRP-gap exit is the desk's own: you sold the gap, so you leave when it's gone. Costs: half the
spread in and out on each leg (a share of the price, capped at 1bp of the stock for ETFs and 5bp for single names),
$0.65 a contract, and 2bp on hedge shares. Assignment closes the position at that day's values.

**Limits.** No quotes means approximate prices. The paths have no drift and no new events. The IV model is simple: it
mean-reverts toward the forecast times a normal premium (0.10 in logs for ETFs, 0.05 for stocks), falls when the stock
rises, and has its own shocks. The early-exercise premium is small on calls without a dividend and on short-dated puts,
and largest on deep in-the-money puts and on calls just before an ex-date. Neither the board nor the simulator knows
your position size or taxes.
"""
