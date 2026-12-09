"""Options > Market odds tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import time
from datetime import timedelta
from typing import List

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BLUE, C_GREEN, C_MUTED, C_RED, C_TEXT, OD_DAYS, OD_ERP, OD_ETFS, OD_KS, OdClient, OdDemoClient,
    PlanError, _alt, _clean_ticker, _ncdf, get_bars, kpi_html, kpi_row, last_completed_session, note, now_et,
    od_brier, od_build, od_cmean, od_drift, od_group, od_live, od_load, od_lookup, od_prepare, od_rate_fn, od_save,
    od_table, sec, show_chart, show_df, warnbox,
)


OD_DTES = (7, 14, 30, 45)


OD_SIDE = {"up": "Call verticals (up moves)", "down": "Put verticals (down moves)"}


OD_VERDICT_COLOR = {"CHEAP": C_GREEN, "FAIR": C_MUTED, "RICH": C_RED, "THIN": "#4a4a5a"}


# ── the tab ────────────────────────────────────────────────────────────────────────────────────────────────────────
def od_list_names(ab) -> List[str]:
    """Your list, most traded first (20-day dollar volume): the names with the deepest option markets."""
    if not ab or "P" not in ab:
        return []
    c, v = ab["P"]["close"], ab["P"]["volume"]
    dv = (c * v).iloc[-20:].mean().sort_values(ascending=False)
    return [t for t in dv.index if t not in OD_ETFS]


def od_estimate(n_names: int, months: int, n_dtes: int) -> int:
    return int(n_names * (9 + months * (1 + 14 * (1 + 0.6 * (n_dtes - 1)))))


def render_odds(cfg, ab, bars, bench_bars) -> None:
    ss = st.session_state
    src = cfg["source"]
    if src not in ("massive", "demo"):
        warnbox("Market odds reads option prices: choose Massive or Demo.")
        return
    sec("Market odds: are the options market's odds any good?")
    lst = od_list_names(ab)
    listed = set(lst)
    c = st.columns([1.9, 0.8, 2.0, 1.5, 0.9])
    uni = c[0].radio("Names", ["etf", "list", "custom"], key="odx_uni", horizontal=True,
                     format_func={"etf": f"ETFs ({len(OD_ETFS)})", "list": "My list, most traded",
                                  "custom": "Tickers"}.get)
    n_ = int(c[1].number_input("How many", 1, 500, 30, 1, key="odx_n"))
    txt = c[2].text_input("Tickers", "SPY, QQQ, IWM, NVDA, AAPL", key="odx_txt", disabled=uni != "custom")
    dtes = sorted(c[3].multiselect("Entry: days before expiry", list(OD_DTES), default=[30], key="odx_dtes") or [30])
    months = int(c[4].number_input("Months back", 3, 24, 24, 1, key="odx_months"))
    if uni == "etf":
        names = list(OD_ETFS[:n_])
    elif uni == "list":
        names = lst[:n_]
    else:
        names = [t for t in (_clean_ticker(x) for x in txt.split(",")) if t][:n_]
    with st.popover("Settings"):
        erp = st.number_input("Drift check: equity risk premium (% a year)", 0.0, 15.0, OD_ERP * 100, 0.5, key="odx_erp",
                              help="The options are priced to the forward (the stock growing at the T-bill rate). Stocks "
                                   "have earned more than that over time; this re-prices every spread as if the stock "
                                   "earned this much extra, to show how much of the gap a normal equity premium explains.") / 100
        frac = st.number_input("Half-spread per leg (% of the option's price)", 0.0, 20.0, 3.0, 0.5, key="odx_cost",
                               help="No quotes on Starter, so crossing half the bid-ask is a share of each leg's price, "
                                    "capped at a basis point of the stock for ETFs and five for stocks, a cent at least, "
                                    "plus $0.65 a contract.") / 100
        inside = st.checkbox("Only spreads inside the strikes that printed", True, key="odx_inside",
                             help="A spread past the furthest print is priced off the smile's extrapolation; leave those out.")
    est = od_estimate(len(names), months, len(dtes))
    if src == "demo":
        lab_ = f"Build the study on demo data ({len(names)} names)"
    else:
        lab_ = f"Build the study: {len(names)} names, up to {est:,} requests (cached ones are free)"
    go = st.button(lab_, key="odx_build", disabled=not names)
    if go:
        end = last_completed_session()
        start = max(end - timedelta(days=int(months * 30.44)), end - timedelta(days=OD_DAYS))
        client = OdDemoClient() if src == "demo" else OdClient(cfg["key"])
        rate_fn, rate_txt = (lambda d: 0.04, "4% (demo)") if src == "demo" else od_rate_fn(cfg, start)
        groups = {t: od_group(t, listed) for t in names}
        prog = st.progress(0.0, text="Listed strikes")
        t0 = time.time()
        try:
            df, logs = od_build(client, names, groups, start, end, tuple(dtes), OD_KS, rate_fn,
                                8 if src == "massive" else 1, lambda f_, t_: prog.progress(min(max(f_, 0.0), 1.0), text=t_))
            full = od_save(df) if (src == "massive" and len(df)) else df
            ss["odx_res"] = {"df": full, "logs": logs, "calls": client.calls, "source": src, "secs": time.time() - t0,
                             "rate_txt": rate_txt, "new": len(df)}
        except PlanError as e:
            warnbox(f"Massive refused the request ({e}): historical option bars need Options Starter or higher.")
        prog.empty()
    res = ss.get("odx_res")
    if res and res.get("source") != src:
        res = None
    if res is None and src == "massive":
        saved = od_load()
        if saved is not None and len(saved):
            res = {"df": saved, "logs": [], "calls": 0, "source": src, "secs": 0.0, "rate_txt": "as saved", "new": 0,
                   "saved": True}
    if not res or res["df"] is None or not len(res["df"]):
        note("A vertical spread is a bet at stated odds. A 1-point call spread that costs 20 cents pays 4 to 1 if the "
             "stock finishes over the upper strike, so the market is pricing about a 20% chance of that (Moontower's "
             "framing). This tab asks whether those odds have been any good: on every monthly expiry for two years, it "
             "prices the tightest vertical fully in the money at moves of a quarter to two standard deviations either "
             "way, from the smile fitted through that day's last-hour prints, and scores the odds against what each "
             "spread paid at expiration. Then it prices today's verticals the same way, next to their record.")
        if res and res.get("logs"):
            with st.expander("Build log"):
                show_df(pd.DataFrame(res["logs"]))
        with st.expander("How Market odds works, and the sources"):
            st.markdown(OD_GUIDE)
        return
    raw = res["df"]
    if res.get("saved"):
        note(f"Saved study: {raw['ticker'].nunique()} names, {len(raw):,} spreads, built "
             f"{pd.Timestamp(raw['built'].max()):%b %d %H:%M}. Build again to add names or refresh the latest expiries.")
    else:
        note(f"Built {res['new']:,} spreads from {sum(1 for l_ in res['logs'] if l_.get('spreads'))} of "
             f"{len(res['logs'])} names in {res['secs']:.0f}s, {res['calls']:,} requests. Rate: {res['rate_txt']}."
             + (" Demo data: paths and prints are synthetic, with a vol premium, a put skew, a drift and rare gaps down "
                "planted, so the patterns are the demo's, not the market's." if src == "demo" else ""))
    f1, f2 = st.columns([2.2, 1.2])
    gopts = [g_ for g_ in ("ETF", "your list", "other stock") if g_ in set(raw["group"])]
    gdef = [g_ for g_ in gopts if g_ != "your list"] or gopts          # the fair test first: your list is picked on hindsight
    gsel = f1.multiselect("Names in the scoring", gopts, default=gdef, key="odx_groups_" + "_".join(gopts),
                          help="Your list is left out by default: it's today's strong names, so its past looks better than "
                               "anyone could have known. Add it to see what owning the winners' verticals was worth.")
    dopts = sorted(int(x) for x in raw["dte"].unique())
    dsel = f2.selectbox("Entry", dopts, index=dopts.index(30) if 30 in dopts else 0,
                        key="odx_dte_" + "_".join(map(str, dopts)), format_func=lambda x: f"{x} days before expiry")
    d = od_prepare(raw[raw["group"].isin(gsel) & (raw["dte"] == dsel)], erp, frac, inside)
    if not len(d):
        note("Nothing to score with these filters.")
        return
    if "your list" in gsel:
        warnbox("Your list is today's strong names, picked after the fact. Over the past two years they went up more "
                "than any option market could have known, so on them the call verticals will look cheap and the put "
                "verticals rich. The ETFs are the fair test; read your list as what it was worth to own the winners.")
    P_ = st.column_config.NumberColumn

    # 1 · calibration
    sec("1 · The market's odds against what the spreads paid")
    br = od_brier(d).set_index("side")
    dr, dr_se, _ = od_drift(d)
    k_ = [kpi_html("Spreads scored", f"{len(d):,}", f"{d['ticker'].nunique()} names, "
                   f"{d.drop_duplicates(['ticker', 'expiry']).shape[0]:,} smiles"),
          kpi_html("Expiries", d["expiry"].nunique(), "the real sample: names on one expiry move together")]
    for side in ("up", "down"):
        g = d[d["side"] == side]
        if len(g):
            m, se, _ = od_cmean(g["gap"], g["expiry"])
            t = m / se if se > 0 else 0
            k_.append(kpi_html(f"{'Up' if side == 'up' else 'Down'} moves: paid - odds", f"{m * 100:+.1f} pts",
                               f"±{2 * se * 100:.1f} (2 s.e.), t {t:+.1f}; odds {g['q'].mean():.0%}",
                               "good" if t >= 2 else ("bad" if t <= -2 else "")))
    if len(br):
        sk = br["skill"]
        k_.append(kpi_html("Skew's information", " / ".join(f"{sk.get(s_, np.nan):+.1%}" for s_ in ("up", "down")),
                           "Brier skill of smile odds over flat-vol odds, up / down"))
    k_.append(kpi_html("Drift over the forward", f"{dr:+.1%}/yr" if np.isfinite(dr) else "n/a",
                       f"±{2 * dr_se:.1%}; the drift check assumes {erp:.1%}" if np.isfinite(dr_se) else "",
                       "info"))
    kpi_row(k_)
    cal = od_table(d, ["side", "qbin"])
    if len(cal):
        cal["side_txt"] = cal["side"].map(OD_SIDE)
        cal["lo"], cal["hi"] = cal["paid"] - 2 * cal["se"], cal["paid"] + 2 * cal["se"]
        ch_ = cal[cal["verdict"] != "THIN"]
        ch_ = ch_ if len(ch_) else cal
        mx = float(min(max(ch_["odds"].max(), ch_["hi"].max(), 0.05), 1.0))
        diag = alt.Chart(pd.DataFrame({"x": [0.0, mx], "y": [0.0, mx]})).mark_line(color=C_MUTED, strokeDash=[4, 4]).encode(
            x="x:Q", y="y:Q")
        dom, rng_ = [OD_SIDE["up"], OD_SIDE["down"]], [C_BLUE, C_ACCENT]
        pts = alt.Chart(ch_, title="Calibration: odds the market priced (x) against the share of the width paid (y), ±2 s.e."
                        ).mark_point(filled=True).encode(
            x=alt.X("odds:Q", title="the market's odds (debit grown at the rate / width)", axis=alt.Axis(format="%")),
            y=alt.Y("paid:Q", title="paid at expiration (share of the width)", axis=alt.Axis(format="%")),
            color=alt.Color("side_txt:N", scale=alt.Scale(domain=dom, range=rng_), legend=alt.Legend(orient="top", title=None)),
            size=alt.Size("spreads:Q", legend=None, scale=alt.Scale(range=[30, 260])),
            tooltip=["side_txt", alt.Tooltip("odds:Q", format=".1%"), alt.Tooltip("paid:Q", format=".1%"),
                     alt.Tooltip("gap:Q", format="+.1%"), alt.Tooltip("t:Q", format="+.1f"), "spreads", "expiries", "verdict"])
        bars_ = alt.Chart(ch_).mark_rule().encode(x="odds:Q", y="lo:Q", y2="hi:Q",
                                                  color=alt.Color("side_txt:N", scale=alt.Scale(domain=dom, range=rng_), legend=None))
        show_chart(_alt(alt.layer(diag, bars_, pts), 340))
        view = cal.copy()
        view["odds bucket"] = view["qbin"].astype(str)
        show_df(view[["verdict", "side_txt", "odds bucket", "spreads", "names", "expiries", "odds", "flat", "paid", "gap", "t",
                      "ret_debit", "ret_net", "erp_odds", "gap_erp", "t_erp"]],
                height=min(520, 40 + 35 * len(view)), column_config={
                    "side_txt": st.column_config.TextColumn("verticals"), "odds": P_("market odds", format="percent"),
                    "flat": P_("flat-vol odds", format="percent"), "paid": P_("paid", format="percent"),
                    "gap": P_("paid - odds", format="percent"), "t": P_("t", format="%+.1f"),
                    "ret_debit": P_("return on debit", format="percent"), "ret_net": P_("net of costs", format="percent"),
                    "erp_odds": P_("drift-check odds", format="percent"), "gap_erp": P_("paid - drift-check", format="percent"),
                    "t_erp": P_("t", format="%+.1f")})
    note("Each point is a bucket of spreads by the odds the market priced. On the dashed line the odds were right: a "
         "spread priced at 20% paid 20% of its width on average. Over the line the market's odds were too low (the "
         "spreads were cheap to buy); under it too high (rich: cheap to sell). Errors are clustered by expiry, because "
         "every name's spread on one expiry rides the same market move. Flat-vol odds price the same strikes at the ATM "
         "vol, the lognormal benchmark (about 16% for a 1-sd rally); the drift check re-prices them as if the stock "
         f"earned {erp:.1%} a year over the T-bill rate.")

    # 2 · by target move
    sec("2 · By the move: a +1 sd call vertical, a -1 sd put vertical, and the rest")
    bk = od_table(d, ["side", "k"])
    if len(bk):
        bk["ksig"] = np.where(bk["side"] == "up", bk["k"], -bk["k"])
        bk["side_txt"] = bk["side"].map(OD_SIDE)
        bk["lo"], bk["hi"] = bk["gap"] - 2 * bk["se"], bk["gap"] + 2 * bk["se"]
        bk["lognormal"] = [float(_ncdf(-k_)) for k_ in bk["k"]]
        bk["move"] = [f"{x:+g} sd" for x in bk["ksig"]]
        ordm = list(bk.sort_values("ksig")["move"])
        vdom = [v for v in ("CHEAP", "FAIR", "RICH", "THIN") if v in set(bk["verdict"])]
        p1 = alt.Chart(bk, title="Paid - odds by target move, ±2 s.e. (gross: hollow = net of costs)").mark_point(
            filled=True, size=110).encode(
            x=alt.X("move:N", sort=ordm, title=None), y=alt.Y("gap:Q", title="paid - odds (share of width)", axis=alt.Axis(format="%")),
            color=alt.Color("verdict:N", scale=alt.Scale(domain=vdom, range=[OD_VERDICT_COLOR[v] for v in vdom]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["move", "verdict", alt.Tooltip("odds:Q", format=".1%"), alt.Tooltip("paid:Q", format=".1%"),
                     alt.Tooltip("gap:Q", format="+.2%"), alt.Tooltip("t:Q", format="+.1f"), "expiries"])
        p1n = alt.Chart(bk).mark_point(filled=False, size=110, color=C_MUTED).encode(x=alt.X("move:N", sort=ordm), y="net:Q")
        r1 = alt.Chart(bk).mark_rule(color=C_MUTED).encode(x=alt.X("move:N", sort=ordm), y="lo:Q", y2="hi:Q")
        z0 = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color=C_TEXT, strokeDash=[3, 3]).encode(y="y:Q")
        show_chart(_alt(alt.layer(r1, p1, p1n, z0), 300))
        show_df(bk.sort_values("ksig")[["verdict", "move", "spreads", "expiries", "lognormal", "flat", "odds", "paid", "gap",
                                         "t", "ret_debit", "net", "t_net", "ret_net", "gap_erp", "t_erp"]],
                height=min(480, 40 + 35 * len(bk)), column_config={
                    "lognormal": P_("N(-k)", format="percent", help="The textbook chance of a k-sd move one way: 16% at 1 sd."),
                    "flat": P_("flat-vol odds", format="percent"), "odds": P_("market odds", format="percent"),
                    "paid": P_("paid", format="percent"), "gap": P_("paid - odds", format="percent"), "t": P_("t", format="%+.1f"),
                    "ret_debit": P_("return on debit", format="percent"), "net": P_("net of costs", format="percent"),
                    "t_net": P_("t", format="%+.1f"), "ret_net": P_("net return on debit", format="percent"),
                    "gap_erp": P_("beyond the drift check", format="percent"), "t_erp": P_("t", format="%+.1f")})
        note("This is the table to read before using a verticals screen: the 1 sd call vertical's row says what that bet "
             "has paid against the odds it was sold at. Flat-vol odds sit near N(-k); the skew moves the market's odds "
             "off them in a set pattern. A smile that slopes down gives the risk-neutral distribution a fat left tail and "
             "puts its bulk a little above the forward, so near-the-money call verticals and far put verticals cost more "
             "than flat vol says, and near-the-money put verticals and far call verticals less (the smile's slope enters "
             "a vertical's odds directly: Breeden and Litzenberger). 'Net of costs' takes half the bid-ask on both legs "
             "plus fees, paid once (held to expiration). A buyer wants CHEAP after costs; a seller wants RICH after "
             "costs, and should look at section 4 before believing it.")

    # 3 · splits
    sec("3 · When: the gap by split")
    spl_opts = {"group": "Kind of name", "year": "Year of expiry", "spy": "SPY over or under its 200-day at entry",
                "vrp": "IV over 20-day realized vol at entry (thirds)", "ivl": "ATM IV level at entry (thirds)"}
    if len(dopts) > 1:
        spl_opts["dte_all"] = "Entry horizon (all horizons)"
    spl = st.selectbox("Split", list(spl_opts), key="odx_split", format_func=spl_opts.get)
    dd = d
    if spl == "spy":
        spy = (bench_bars or {}).get("SPY")
        if spy is not None and len(spy):
            cl = spy["close"].astype(float)
            up200 = (cl > cl.rolling(200, min_periods=150).mean()).reindex(pd.DatetimeIndex(sorted(d["entry"].unique())),
                                                                            method="ffill")
            dd = d.assign(spy=d["entry"].map(lambda x: "SPY over its 200-day" if bool(up200.get(x, False)) else "SPY under its 200-day"))
        else:
            dd = d.assign(spy="no SPY bars")
    elif spl == "vrp":
        ratio = d["atm_iv"] / d["hv20"]
        dd = d.assign(vrp=pd.qcut(ratio.rank(method="first"), 3, labels=["IV/RV low third", "middle", "IV/RV high third"]).astype(str))
    elif spl == "ivl":
        dd = d.assign(ivl=pd.qcut(d["atm_iv"].rank(method="first"), 3, labels=["IV low third", "middle", "IV high third"]).astype(str))
    elif spl == "dte_all":
        dd = od_prepare(raw[raw["group"].isin(gsel)], erp, frac, inside)
        if len(dd):
            dd = dd.assign(dte_all=dd["dte"].astype(str) + " days")
    col = {"group": "group", "year": "year", "spy": "spy", "vrp": "vrp", "ivl": "ivl", "dte_all": "dte_all"}[spl]
    st_ = od_table(dd, ["side", col])
    if len(st_):
        st_["side_txt"] = st_["side"].map(OD_SIDE)
        show_df(st_[["verdict", "side_txt", col, "spreads", "names", "expiries", "odds", "paid", "gap", "t", "ret_debit",
                     "ret_net", "gap_erp", "t_erp"]], height=min(480, 40 + 35 * len(st_)), column_config={
            "side_txt": st.column_config.TextColumn("verticals"), "odds": P_("market odds", format="percent"),
            "paid": P_("paid", format="percent"), "gap": P_("paid - odds", format="percent"), "t": P_("t", format="%+.1f"),
            "ret_debit": P_("return on debit", format="percent"), "ret_net": P_("net of costs", format="percent"),
            "gap_erp": P_("beyond the drift check", format="percent"), "t_erp": P_("t", format="%+.1f")})
        note("IV over realized vol is the variance premium at entry (the VRP desk's read, on realized rather than a "
             "forecast): if the market's odds are rich anywhere, it should be where vol was priced high against what the "
             "stock had been doing.")

    # 4 · risk premium or mispricing
    sec("4 · A risk premium, or a mispricing? The gap expiry by expiry")
    per = (d.groupby(["side", "expiry"])["gap"].mean().rename("gap").reset_index().sort_values("expiry"))
    per["cum"] = per.groupby("side")["gap"].cumsum()
    per["side_txt"] = per["side"].map(OD_SIDE)
    ln = alt.Chart(per, title="Cumulative paid - odds per expiry (average across that expiry's spreads)").mark_line(
        point=True).encode(
        x=alt.X("expiry:T", title=None), y=alt.Y("cum:Q", title="cumulative, share of width", axis=alt.Axis(format="%")),
        color=alt.Color("side_txt:N", scale=alt.Scale(domain=[OD_SIDE["up"], OD_SIDE["down"]], range=[C_BLUE, C_ACCENT]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["side_txt", alt.Tooltip("expiry:T", format="%b %d %Y"), alt.Tooltip("gap:Q", format="+.1%"),
                 alt.Tooltip("cum:Q", format="+.1%")])
    show_chart(_alt(alt.layer(ln, alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color=C_TEXT, strokeDash=[3, 3]).encode(y="y:Q")), 280))
    worst = per.assign(abs_=per["gap"].abs()).sort_values("abs_", ascending=False).head(6)
    share = []
    for side in ("up", "down"):
        g = per[per["side"] == side]
        if len(g) > 4:
            rest = g.drop(g["gap"].abs().sort_values(ascending=False).index[:3])
            share.append(f"{'call' if side == 'up' else 'put'} verticals average {g['gap'].mean() * 100:+.1f} pts an expiry, "
                         f"{rest['gap'].mean() * 100:+.1f} without their 3 biggest")
    show_df(worst[["side_txt", "expiry", "gap"]].rename(columns={"side_txt": "verticals"}), height=40 + 35 * len(worst),
            column_config={"gap": P_("paid - odds that expiry", format="percent"), "expiry": st.column_config.DateColumn()})
    note("A gap that builds steadily is the market's odds leaning one way; one that arrives in a few jumps is a risk "
         "premium being collected and occasionally paid back. Put verticals priced rich and quietly expiring worthless "
         "is the insurance premium (Bondarenko; Coval and Shumway): sellers earn it most months and give a lot back in "
         "a sell-off. Call verticals paying more than their odds in a rising market is mostly the equity premium, since "
         "the odds are set to the T-bill forward and stocks earned more (the drift KPI). Read 'beyond the drift check' "
         "for what's left. " + (("; ".join(share))[:1].upper() + ("; ".join(share))[1:] + "." if share else ""))

    # 5 · today
    sec("5 · Today's verticals, priced the same way, next to their record")
    t1 = st.columns([2.4, 1.0, 1.2, 1.2])
    ltxt = t1[0].text_input("Names", "SPY, QQQ, IWM, SMH, XLF, XLE, GLD, TLT", key="odx_ltxt")
    ldte = int(t1[1].number_input("Days to expiry", 2, 120, 30, 1, key="odx_ldte"))
    lk = float(t1[2].selectbox("Move", [-2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0], index=9,
                               key="odx_lk", format_func=lambda x: f"{x:+g} sd ({'call' if x > 0 else 'put'} vertical)"))
    lgo = t1[3].button("Price the verticals", key="odx_lgo")
    lnames = [t for t in (_clean_ticker(x) for x in ltxt.split(",")) if t][:40]
    if lgo and lnames:
        need = [t for t in lnames if t not in bars and t not in (bench_bars or {})]
        extra = {}
        if need:
            try:
                extra, _ = get_bars(need, 400, cfg["source"], cfg["key"], cfg["drop_partial"])
            except Exception:
                extra = {}
        out = []
        pg = st.progress(0.0, text="Chains")
        for i_, t_ in enumerate(lnames):
            pg.progress(i_ / len(lnames), text=f"{t_}: chain and smile")
            dfb = bars.get(t_) if t_ in bars else (bench_bars or {}).get(t_, extra.get(t_))
            try:
                out.append(od_live(cfg, t_, dfb, ldte, lk, frac))
            except PlanError as e:
                out.append({"ticker": t_, "error": f"plan: {e}"})
            except Exception as e:
                out.append({"ticker": t_, "error": f"{type(e).__name__}: {e}"})
        pg.empty()
        ss["odx_live"] = {"rows": out, "k": lk, "dte": ldte, "at": now_et().strftime("%b %d %H:%M ET")}
    lv = ss.get("odx_live")
    if lv:
        ok_ = [r_ for r_ in lv["rows"] if not r_.get("error")]
        bad = [r_ for r_ in lv["rows"] if r_.get("error")]
        if ok_:
            tb = pd.DataFrame(ok_)
            pr = od_prepare(raw[raw["group"].isin(gopts)], erp, frac, inside)
            recs = [od_lookup(pr, r_["side"], r_["q"], od_group(r_["ticker"], listed), r_["dte"]) for r_ in ok_]
            tb["hist_gap"] = [x["gap"] if x else np.nan for x in recs]
            tb["hist_t"] = [x["t"] if x else np.nan for x in recs]
            tb["hist_n"] = [x["expiries"] if x else np.nan for x in recs]
            tb["basis"] = [x["basis"] if x else "not enough history" for x in recs]
            tb["q_hist"] = (tb["q"] + tb["hist_gap"].fillna(0)).clip(0.0, 1.0).where(tb["hist_gap"].notna())
            tb["ev"] = tb["q_hist"] / tb["q"] - 1
            tb["ev_net"] = tb["q_hist"] / (tb["q"] + tb["cost"]) - 1
            tb["prints"] = np.where(tb["fresh"], "today's", "older")
            show_df(tb.sort_values("pays", ascending=False)[
                ["ticker", "expiry", "dte", "spot", "target", "legs", "debit", "width", "pays", "q", "q_flat", "hist_gap",
                 "hist_t", "hist_n", "q_hist", "ev", "ev_net", "basis", "prints", "inside"]],
                height=min(520, 40 + 35 * len(tb)), column_config={
                    "spot": P_(format="%.2f"), "target": P_(f"{lv['k']:+g} sd target", format="%.2f"),
                    "debit": P_("debit (fair, off the smile)", format="%.2f"), "width": P_(format="%.2f"),
                    "pays": P_("pays", format="%.2f to 1"), "q": P_("market odds", format="percent"),
                    "q_flat": P_("flat-vol odds", format="percent"), "hist_gap": P_("history: paid - odds", format="percent"),
                    "hist_t": P_("t", format="%+.1f"), "hist_n": P_("expiries", format="%.0f"),
                    "q_hist": P_("odds + history", format="percent"), "ev": P_("EV per $1 of debit", format="percent"),
                    "ev_net": P_("net of costs", format="percent"), "inside": st.column_config.CheckboxColumn("inside the prints")})
            note(f"Priced {lv['at']}: each name's expiry nearest {lv['dte']} days, the tightest vertical fully in the money "
                 f"at a {lv['k']:+g} sd move (sd from that expiry's ATM IV), its fair debit off the smile through the "
                 "out-of-the-money prints. 'Pays' is (width - debit) / debit. The history columns are the study's gap for "
                 "spreads on the same side in the same odds bucket (the same kind of name and entry horizon when there "
                 "are 12+ expiries of them); 'odds + history' adds it, and EV per $1 is what that would have returned. "
                 "On Starter the prints are last trades, not quotes: your fill will be worse than the fair debit by about "
                 "the cost column the net EV takes out. Check the live quote.")
        for r_ in bad[:10]:
            st.caption(f"{r_['ticker']}: {r_['error']}")
    with st.expander("Build log: what each name gave"):
        lg_ = pd.DataFrame([{**{k_: v for k_, v in l_.items() if k_ != 'why'},
                             "skipped": "; ".join(f"{k_} {v}" for k_, v in (l_.get("why") or {}).items())}
                            for l_ in res.get("logs") or []])
        if len(lg_):
            show_df(lg_)
        else:
            note("Loaded from the saved study; build again to see the log.")
    with st.expander("How Market odds works, and the sources"):
        st.markdown(OD_GUIDE)


OD_GUIDE = """
**The question.** Moontower's verticals screen finds, for each name, the tightest vertical spread that is fully in
the money if the stock makes a move of a chosen number of standard deviations, and ranks them by payout. A 1-point
spread that costs 20 cents pays 4 to 1, so the market prices roughly a 20% chance of the move; under a lognormal a
1-sd rally happens about 16% of the time, which would be fair at about 5.25 to 1. "Are the options market's odds any
good?" (Moontower, Oct 2026) scores those odds against where 42,500 spreads on 434 names actually expired. This tab
runs the same test on Massive's data, for the names you choose.

**Odds from a price.** A call spread long K1, short K2 pays K2 - K1 when the stock finishes over K2, nothing under
K1, and the difference between. Its price is the discounted risk-neutral expected payout, so
debit x e^(rT) / width is the risk-neutral chance of finishing past the spread, about the chance of finishing past its
midpoint (Breeden and Litzenberger 1978: as the width shrinks it becomes the digital). The same for a put spread on the
way down. That chance is *risk-neutral*: it is the price of the bet, and it is not a forecast. It differs from the
real-world chance by whatever premium the market charges for bearing the risk.

**How history is priced.**
- Expiries: the monthly options (the third Friday, or the Thursday before when that Friday is a holiday) over the last
  two years, the history Options Starter carries.
- Entry: the session on or before the expiry less 7, 14, 30 or 45 calendar days.
- Prices: about 14 contracts per expiry, at strikes spread from -2.75 to +2.75 sd of the stock's realized vol, each
  contract's last 30-minute bar that traded from 15:00 ET on, with the stock's price in the same bar. A contract that
  didn't trade in the last hour is left out (stale). Starter has no quotes, so these are trades.
- Smile: European IVs from those prints (the stock less its dividends' present value, so the forward is right), then
  the VRP desk's weighted quadratic in ln(K/F) through the out-of-the-money ones (at least five; every valid print
  when fewer traded). The smoothed curve
  stands in for Moontower's "fair value from a smoothed mark inside the bid-ask".
- Spreads: for moves of 0.25, 0.5, 0.75, 1, 1.5 and 2 sd each way (sd = the expiry's ATM IV x the square root of the
  time), the tightest listed vertical fully in the money at the target, priced off the smile. Spreads past the
  furthest strike that printed are left out by default.
- Outcome: what the spread paid on the expiration close, as a share of its width. An entry whose window holds a split
  is dropped.

**Reading it.**
- *Paid - odds* is the buyer's edge per dollar of width, before costs. Its standard error is clustered by expiry:
  every name's spread on one expiry rides the same market move, so 6,000 spreads on 24 expiries is closer to a sample
  of 24 than of 6,000 (Petersen 2009). Verdicts need 12+ expiries and t of 2.
- *Flat-vol odds* price the same strikes at the ATM vol, the lognormal benchmark. The skew moves the market's odds
  off them in a set pattern: a smile sloping down fattens the left tail and lifts the bulk of the distribution a little
  over the forward, so near-the-money call verticals and far put verticals carry higher odds than flat vol, and
  near-the-money put verticals and far call verticals lower. The Brier skill says whether the skew's odds beat flat
  vol's at predicting what paid.
- *Return on debit* is total paid over total debit, minus one: what buying every spread in the cell returned.
  *Net of costs* charges half the bid-ask on both legs (a share of each option's price, capped at a basis point of the
  stock for ETFs and five for stocks, a cent at least) plus $0.65 a contract, once, as if held to expiration. The
  market maker's edge is the gap between the fair debit and the one you pay; small edges die there.
- *The drift check* re-prices every spread as if the stock earned the equity risk premium (5% a year by default) on
  top of the T-bill rate, the smile riding along. Options are priced to the forward; stocks have earned more than the
  forward over time, so call verticals should pay a little more than their odds and put verticals a little less, with
  no mispricing. "Beyond the drift check" is what's left.

**What tends to show up, and why.**
- Put verticals priced rich: index puts have long cost more than their payoffs (Coval and Shumway 2001; Bondarenko
  2014), the premium for crash insurance and for the demand from hedgers (Bollen and Whaley 2004). Selling them is
  being paid to bear that risk, with rare large losses (section 4).
- Call verticals paying more than their odds in a rising market: mostly the equity premium. The drift KPI is the
  sample's own realized drift over the forward.
- A variance premium (IV over realized, Carr and Wu 2009) makes every out-of-the-money spread dearer; the split by IV
  over realized vol shows whether the gap is concentrated where that premium was high.
- Risk-neutral odds are lower than real-world odds for good outcomes and higher for bad ones whenever investors are
  risk averse (Bliss and Panigirtzoglou 2004). That is a price for risk, not an error to arbitrage.

**Traps.**
- *Survivorship.* Your list is today's strong names. Scored over the past two years they went up more than any market
  could have known, so their call verticals look cheap and put verticals rich. The ETFs are the fair test.
- *A short sample.* Two years of monthly expiries is about 24 independent draws of the market. A bull run, or one
  crash, sets the sign. Section 4 shows how much rides on a few expiries.
- *Prices.* Last trades, not marks inside the bid-ask; the smile smooths them, but a quiet name's tails are thin.
  European IVs on American options: near-the-money short-dated options are barely affected; deep in-the-money ones
  aren't used.
- *Odds vs payout.* A 5% bet that pays 25 to 1 can be fair and still lose 19 times in 20; the averages are per
  dollar of width over many bets. Size to that.
- *Prediction markets and binary bets* often show large "edges" against these odds (Moontower's arbitrage post
  compares Kalshi with option-implied odds); a betting market's long shots tend to be overpriced (Snowberg and Wolfers
  2010). Next to them, an option market whose odds are off by a point or two is very efficient, and a point or two
  of edge on a bet that loses most of the time needs a lot of bets.

**Today's verticals.** The same pricing on the live chain (today's prints when there are enough out of the money,
else older ones), with the study's record for spreads in the same odds bucket beside each. That record is history,
including all the traps above.

**Sources.**
- Moontower, "Are the options market's odds any good?" (moontower.substack.com, Oct 2026); "Prediction market
  arbitrage: using option chains to find mispriced bets" (moontowermeta.com).
- Breeden, D. and R. Litzenberger (1978), "Prices of state-contingent claims implicit in option prices", *Journal of
  Business* 51.
- Coval, J. and T. Shumway (2001), "Expected option returns", *Journal of Finance* 56.
- Bondarenko, O. (2014), "Why are put options so expensive?", *Quarterly Journal of Finance* 4.
- Bollen, N. and R. Whaley (2004), "Does net buying pressure affect the shape of implied volatility functions?",
  *Journal of Finance* 59.
- Bliss, R. and N. Panigirtzoglou (2004), "Option-implied risk aversion estimates", *Journal of Finance* 59.
- Carr, P. and L. Wu (2009), "Variance risk premiums", *Review of Financial Studies* 22.
- Petersen, M. (2009), "Estimating standard errors in finance panel data sets", *Review of Financial Studies* 22.
- Snowberg, E. and J. Wolfers (2010), "Explaining the favorite-long shot bias", *Journal of Political Economy* 118.
"""
