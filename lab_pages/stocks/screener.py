"""Stocks > Screener tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
from datetime import date
from typing import Any, Dict, List, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    AW_RECENT, AW_SCREEN_COLS, AW_STATES, CAT_LABEL, CAT_ORDER, C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED,
    C_TEXT, LG_VERDICT_FILE, MC_SETTINGS, MC_SETTING_LABEL, MC_SETUPS, MC_STATES, MC_STOP_KIND, MC_STOP_TXT, MC_ZLR,
    SCREEN_DEFAULTS, SCREEN_PRESETS, TL_KINDS, _alt, _esc, _n, aw_block, build_screen, disk_json, fip_flags,
    flows_frame, kpi_html, kpi_row, lbr_snapshot, mc_block, mc_favored, mc_posture, md, memo, note, resolve_groups,
    rs8_table, sec, show_chart, show_df, tl_panels, turnover_regime, warnbox, wilson,
)


UC_TECH = r"semicond|software|internet|electronics|computer|technology serv|communications comp"


UC_TARGET = {"names": 800, "grouped": 0.80, "top3": 0.35, "dv_m": 20.0, "above50_hot": 0.75, "near_hi_hot": 0.85}


def universe_check(uni: pd.DataFrame, bars: Dict[str, pd.DataFrame], min_group: int) -> Dict[str, Any]:
    """Is the list broad enough for cross-sectional ranks (RS rating, alpha percentiles, industry-neutral alphas, breadth)?"""
    _, ginfo = resolve_groups(uni, min_group)
    n = len(uni)
    ind = uni["industry"].astype(str).str.strip()
    vc = ind[ind != ""].value_counts()
    rows = []
    for tk, df in bars.items():
        c, v = df["close"].dropna(), df["volume"]
        if len(c) < 20:
            continue
        rows.append({"ticker": tk, "close": float(c.iloc[-1]), "dv_m": float((c * v).iloc[-20:].median() / 1e6),
                     "above50": float(c.iloc[-1] > c.iloc[-50:].mean()) if len(c) >= 50 else np.nan,
                     "from_hi": float(c.iloc[-1] / c.iloc[-252:].max() - 1)})
    T = pd.DataFrame(rows, columns=["ticker", "close", "dv_m", "above50", "from_hi"])
    grouped = (ginfo["industry"] + ginfo["theme"]) / max(n, 1)
    top3 = float(vc.head(3).sum() / max(n, 1))
    tech = float(ind.str.lower().str.contains(UC_TECH, regex=True).mean()) if n else np.nan
    liquid = float((T["dv_m"] >= UC_TARGET["dv_m"]).mean()) if len(T) else np.nan
    above50 = float(T["above50"].mean()) if len(T) else np.nan
    near_hi = float((T["from_hi"] >= -0.25).mean()) if len(T) else np.nan
    mc = pd.to_numeric(uni["mcap"], errors="coerce") if "mcap" in uni else pd.Series(dtype=float)
    why = []
    if n < UC_TARGET["names"]:
        why.append(f"{n} names: RS ratings and alpha percentiles rank you against a small, hand-picked field (aim for "
                   f"{UC_TARGET['names']:,}+)")
    if grouped < UC_TARGET["grouped"]:
        why.append(f"only {grouped:.0%} of names sit in a peer group (an industry or Theme with {min_group}+ names), so the "
                   "rest get no industry-neutral alphas")
    if top3 > UC_TARGET["top3"]:
        why.append(f"the three biggest industries hold {top3:.0%} of the list")
    if np.isfinite(above50) and (above50 >= UC_TARGET["above50_hot"] or near_hi >= UC_TARGET["near_hi_hot"]):
        why.append(f"{above50:.0%} of names are above their 50-day and {near_hi:.0%} within 25% of a 52-week high: the list "
                   "looks pre-filtered for strength, so breadth reads hot and the ledger's 'list' mode carries selection bias")
    if np.isfinite(liquid) and liquid < 0.6:
        why.append(f"only {liquid:.0%} trade $20M a day or more")
    verdict = "BROAD" if not why else ("NARROW" if len(why) >= 2 else "OK, ONE GAP")
    return {"n": n, "with_bars": len(T), "grouped": grouped, "grouped_ind": ginfo["industry"] / max(n, 1), "n_ind": int(len(vc)), "n_ind_ok": int((vc >= min_group).sum()),
            "top3": top3, "tech": tech, "liquid": liquid, "above50": above50, "near_hi": near_hi, "verdict": verdict,
            "why": why, "industries": vc, "ginfo": ginfo, "mcap_known": int(mc.notna().sum()),
            "mcap_med": float(mc.median()) if mc.notna().any() else np.nan, "T": T}


def tl_event_study(P: Dict[str, pd.DataFrame], horizons=(5, 10, 21), warmup: int = 260,
                   cooldown: int = 10, tight_pct: float = 3.0) -> pd.DataFrame:
    """Forward returns after each setup's first day (next open to close h sessions later),
    against two baselines on the same names: every day, and every uptrend day
    (close above a rising 50-day SMA). Overlapping returns across names make the
    intervals optimistic; read them as a ranking, not a p-value."""
    T = tl_panels(P, tight_pct)
    c, o = P["close"], P["open"]
    s50 = c.rolling(50, min_periods=50).mean()
    uptrend = (c > s50) & (s50 > s50.shift(5))
    rows = []
    valid = pd.DataFrame(False, index=c.index, columns=c.columns)
    valid.iloc[warmup:] = True
    for h in horizons:
        fwd = c.shift(-h) / o.shift(-1) - 1
        base_all = fwd.where(valid).stack().dropna()
        base_up = fwd.where(valid & uptrend).stack().dropna()
        for kind in ("full", "short", "deepvue", "power3"):
            sig = T[kind]
            first = sig & ~sig.shift(1, fill_value=False)
            recent = first.astype(int).rolling(cooldown, min_periods=1).sum().shift(1).fillna(0)
            ev = first & (recent == 0) & valid
            x = fwd.where(ev).stack().dropna()
            if len(x) < 5:
                rows.append({"setup": TL_KINDS[kind], "horizon": h, "events": len(x)})
                continue
            hit = float((x > 0).mean())
            lo, hi = wilson(int((x > 0).sum()), len(x))
            se = math.sqrt(x.var() / len(x) + base_up.var() / len(base_up))
            rows.append({"setup": TL_KINDS[kind], "horizon": h, "events": len(x), "mean": float(x.mean()),
                         "median": float(x.median()), "hit": hit, "hit_lo": lo, "hit_hi": hi,
                         "base_all_mean": float(base_all.mean()), "base_up_mean": float(base_up.mean()),
                         "base_up_hit": float((base_up > 0).mean()),
                         "excess_vs_up": float(x.mean() - base_up.mean()),
                         "t_vs_up": float((x.mean() - base_up.mean()) / se) if se > 0 else np.nan})
    return pd.DataFrame(rows)


VEHICLES = ["OPTIONS: call debit spread", "OPTIONS: put credit spread", "OPTIONS: long call", "SHARES + call spread",
            "SHARES (hold)", "SHARES (swing)", "OPTIONS: defined risk only", "WAIT (earnings)", "WATCH", "PASS"]


VEHICLE_SLEEVE = {"OPTIONS: call debit spread": "options", "OPTIONS: put credit spread": "options",
                  "OPTIONS: long call": "options", "OPTIONS: defined risk only": "options",
                  "SHARES + call spread": "both", "SHARES (hold)": "shares", "SHARES (swing)": "shares",
                  "WAIT (earnings)": "wait", "WATCH": "wait", "PASS": "wait"}


def vehicle_verdict(df: pd.DataFrame, min_opt_vol: float = 1000, earn_days: int = 30, wide_adr: float = 8.0,
                    min_price_opt: float = 10.0, recent: int = 5) -> pd.DataFrame:
    """One call per row: vehicle, sleeve, and the reasons behind it."""
    today = pd.Timestamp(date.today())
    g = lambda c: df[c] if c in df else pd.Series(np.nan, index=df.index)
    lp_age = pd.concat([g("tl_full_age"), g("tl_short_age"), g("tl_deepvue_age")], axis=1).min(axis=1)
    timing = ((lp_age <= recent) | g("chartmaster_pullback").fillna(False).astype(bool)
              | g("boxtrader_trigger").fillna(False).astype(bool) | (g("tl_power3_age") <= recent)
              | (g("fip").fillna(False).astype(bool) & (g("ext_8w").abs() <= 5)))
    leader = (g("rs_nh_252").fillna(False).astype(bool) | ((g("peer_rs") >= 80) & g("fip").fillna(False).astype(bool))) \
        & ~g("late_cycle").fillna(False).astype(bool)
    strong = (g("composite") >= 60) | (g("peer_rs") >= 70)
    opt_vol = g("bc_opt_vol")
    price = g("close").fillna(g("last"))
    opt_known = opt_vol.notna()
    opt_ok = np.where(opt_known, opt_vol >= min_opt_vol, (g("dollar_vol_m") >= 50) & (price >= 15)) & (price >= min_price_opt)
    opt_ok = pd.Series(opt_ok, index=df.index).fillna(False).astype(bool)
    ivp = g("bc_iv_pctl")
    vrp = g("vd_vrp")
    vol_state = pd.Series("unknown", index=df.index)
    vol_state[(ivp <= 0.30) | (ivp.isna() & (vrp < 0))] = "cheap"
    vol_state[(ivp >= 0.70) | (ivp.isna() & (vrp > 0.15))] = "rich"
    vol_state[((ivp > 0.30) & (ivp < 0.70)) | (ivp.isna() & vrp.between(0, 0.15))] = "fair"
    earn = g("bc_earn")
    days_to_earn = (pd.to_datetime(earn, errors="coerce") - today).dt.days if earn.notna().any() else pd.Series(np.nan, index=df.index)
    earn_soon = days_to_earn.between(0, earn_days)
    wide = g("adr20") > wide_adr
    out_v, out_why = [], []
    for t in df.index:
        why = []
        if not timing[t] and not strong[t] and not leader[t]:
            out_v.append("WATCH"); out_why.append("No timing setup, no leadership, rank below 60."); continue
        if wide[t]:
            if opt_ok[t]:
                out_v.append("OPTIONS: defined risk only")
                out_why.append(f"Wide and loose (ADR {df.at[t, 'adr20']:.1f}%): no clean stop for shares; cap the loss with a spread.")
            else:
                out_v.append("PASS"); out_why.append(f"Wide and loose (ADR {df.at[t, 'adr20']:.1f}%) and no liquid options.")
            continue
        if earn_soon[t]:
            out_v.append("WAIT (earnings)")
            out_why.append(f"Earnings in {int(days_to_earn[t])} days: a gap goes through a share stop and IV crush hits long "
                           "premium. Trade after the print, or size a deliberate event trade.")
            continue
        vs = vol_state[t]
        if timing[t] and opt_ok[t]:
            if vs == "rich":
                v = "OPTIONS: put credit spread"
                why.append("Timing setup with rich vol: get paid to wait (or an ITM call spread that sells the ATM).")
            elif vs == "cheap" and leader[t]:
                v = "OPTIONS: long call"
                why.append("Timing setup on a durable leader with cheap vol: own convexity.")
            else:
                v = "OPTIONS: call debit spread"
                why.append(f"Timing setup, liquid options, vol {vs}: your core bull call spread.")
            if leader[t] and vs in ("cheap", "fair", "unknown") and v != "OPTIONS: long call":
                v = "SHARES + call spread"
                why = ["Durable leader with a timing setup: shares carry the trend with a stop you can move; "
                       f"a call spread adds leverage for the burst (vol {vs})."]
        elif leader[t]:
            v = "SHARES (hold)"
            why.append("Durable leader without a fresh timing setup: shares forgive timing; buy pullbacks to the averages.")
        elif timing[t]:
            v = "SHARES (swing)"
            why.append("Timing setup, but options are thin or the price is too low for clean strikes.")
        else:
            v = "WATCH"
            why.append("Strong rank but no timing setup and not a durable leader yet: wait for a pullback setup.")
        if not opt_known[t] and v.startswith(("OPTIONS", "SHARES +")):
            why.append("Options liquidity assumed from stock dollar volume; add an options-volume column to the Barchart export.")
        if vs == "unknown" and v.startswith(("OPTIONS", "SHARES +")):
            why.append("Vol state unknown: add IV Percentile to the export or scan the name in Vol desk.")
        out_v.append(v)
        out_why.append(" ".join(why))
    res = pd.DataFrame({"vehicle": out_v, "vehicle_why": out_why, "vol_state": vol_state,
                        "opt_liquid": opt_ok, "days_to_earn": days_to_earn}, index=df.index)
    res["sleeve"] = res["vehicle"].map(VEHICLE_SLEEVE)
    return res


BARCHART_RECIPES = [
    ("0. Investable universe: load this as the Universe CSV (liquidity and listing only, no trend filters)",
     ["Exchange: NYSE, Nasdaq and NYSE American (leave OTC out)", "Last Price greater than 10",
      "Market Cap greater than $500 million", "20-Day Average Volume greater than 500,000",
      "Has Options = Yes (keeps the options sleeve open and drops most SPACs, units and closed-end funds)",
      "Nothing else: no moving-average, Weighted Alpha or % From High filters. The dashboard ranks relative strength, "
      "finds Stage 2 and LaunchPads and measures breadth across this whole list, which only works if the list isn't "
      "pre-filtered for strength",
      "Export with the custom view below. If the download is capped or slow, split it by Market Cap ($500M to $5B, and "
      "above $5B) and upload both files together"]),
    ("1. Stage 2 leaders (an overlay: the Screener finds these inside screen 0; run it in Barchart for a quick daily list)",
     ["Last Price greater than 10", "20-Day Average Volume greater than 500,000",
      "50-Day Moving Average less than Last Price", "200-Day Moving Average less than 50-Day Moving Average",
      "52-Week % From High greater than -25%", "Weighted Alpha greater than 20",
      "Sector / Industry: exclude clinical-stage biotech unless you trade catalysts"]),
    ("2. LaunchPad pre-filter (the dashboard confirms the six-average pad)",
     ["Screen 1, plus:", "% From 20-Day Moving Average between 0% and +4%", "% From 50-Day Moving Average between 0% and +8%",
      "50-Day Moving Average less than 20-Day Moving Average", "100-Day Moving Average less than 50-Day Moving Average",
      "20-Day Historic Volatility less than 60% (orderly personality)"]),
    ("3. Options-tradeable overlay (feeds the shares-or-options call)",
     ["Has Options = Yes", "Total Options Volume (or Total Call Volume) greater than 1,000",
      "Last Price greater than 20 for clean strikes"]),
    ("4. Rich vol in an uptrend (put credit spreads, ITM call spreads)",
     ["Screen 1 and 3, plus:", "IV Percentile greater than 70%", "IV/HV above 1 (implied above realized)",
      "Earnings Date more than 30 days out"]),
    ("5. Cheap vol on a leader (long calls, call debit spreads)",
     ["Screen 1 and 3, plus:", "IV Percentile less than 30%", "52-Week % From High greater than -10%"]),
]


BARCHART_VIEW = ["Symbol", "Name", "Last", "Sector / Industry", "Market Cap", "20-Day Average Volume", "Weighted Alpha", "% From 20-Day MA",
                 "% From 50-Day MA", "20-Day Historic Volatility", "Implied Volatility", "IV Rank", "IV Percentile",
                 "IV/HV", "Total Options Volume", "Put/Call Vol Ratio", "Earnings Date"]


def render_universe_check(cfg, uni, bars) -> None:
    uc = memo(("ucheck", tuple(sorted(bars)), len(uni), cfg["min_group"], cfg.get("uni_name", "")),
              lambda: universe_check(uni, bars, cfg["min_group"]))
    tone = {"BROAD": "good", "OK, ONE GAP": "warn", "NARROW": "bad"}[uc["verdict"]]
    items = [kpi_html("Universe", uc["verdict"], f"{uc['n']:,} names, {uc['with_bars']:,} with bars", tone),
             kpi_html("In a peer group", f"{uc['grouped']:.0%}", f"{uc['grouped_ind']:.0%} by industry alone ({uc['n_ind_ok']} of "
                      f"{uc['n_ind']} industries have {cfg['min_group']}+), the rest by Theme",
                      "good" if uc["grouped"] >= UC_TARGET["grouped"] else "warn"),
             kpi_html("Top 3 industries", f"{uc['top3']:.0%}", f"tech-type industries {uc['tech']:.0%} of the list",
                      "warn" if uc["top3"] > UC_TARGET["top3"] else ""),
             kpi_html("Above 50-day / near high", f"{uc['above50']:.0%} / {uc['near_hi']:.0%}",
                      "a broad list sits near market breadth; 75%+ / 85%+ means pre-filtered for strength",
                      "warn" if uc["above50"] >= UC_TARGET["above50_hot"] or uc["near_hi"] >= UC_TARGET["near_hi_hot"] else ""),
             kpi_html("$20M+ a day", f"{uc['liquid']:.0%}", "20-session median dollar volume", ""),
             kpi_html("Market cap column", f"{uc['mcap_known']:,} names", f"median ${uc['mcap_med'] / 1e9:,.1f}B" if np.isfinite(uc["mcap_med"])
                      else "none: the name stack's market-cap gate is skipped", "")]
    why_html = ("<div class='note'>" + ("Why: " + "; ".join(_esc(w) for w in uc["why"]) + "." if uc["why"] else
                                        "Broad enough for cross-sectional ranks.") +
                " Build a better one with Barchart screen 0 below (all the recipes sit under 'Shares or options?' further down this tab).</div>"
                ).replace("$", "&#36;")
    top = uc["industries"].head(20).rename_axis("industry").reset_index(name="names")
    thin = uc["industries"][uc["industries"] < cfg["min_group"]]
    with st.expander(f"Universe check: {uc['verdict']} · {uc['n']:,} names · {uc['grouped_ind']:.0%} in industry groups"):
        kpi_row(items)
        md(why_html)
        c1, c2 = st.columns([3, 2])
        with c1:
            if len(top):
                ch = alt.Chart(top, title="Largest industries in the list").mark_bar(color=C_ACCENT2, cornerRadiusEnd=3, size=12).encode(
                    y=alt.Y("industry:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                    x=alt.X("names:Q", title=None), tooltip=["industry", "names"])
                lab_ = alt.Chart(top).mark_text(align="left", dx=4, color=C_TEXT, fontSize=10).encode(
                    y=alt.Y("industry:N", sort=None), x="names:Q", text="names:Q")
                show_chart(_alt(ch + lab_, 22 * len(top) + 40))
        with c2:
            show_df(thin.rename_axis("industry").reset_index(name="names"), height=22 * min(len(thin), 14) + 60)
            note(f"{len(thin)} industries have fewer than {cfg['min_group']} names; their names get no industry-neutral "
                 "alphas unless their Theme group is big enough.")
        st.markdown(UNIVERSE_GUIDE)


UNIVERSE_GUIDE = """
**Why the universe matters here.** RS rating, the alpha composite, LaunchPad counts and breadth are all ranked across
whatever list is loaded, and the industry-neutral alphas need five or more names per industry. A list that came out of a
momentum screen makes everyone look like a leader, leaves most industries with one or two names, runs breadth hot,
and gives the Setup ledger's "list" mode selection bias (names picked today for being strong are tested on their past).
So let Barchart pick the pond and the dashboard pick the fish: screen for listing and liquidity only, then let the
Screener, RS 8-week and LaunchPad tabs do the selecting.

**Barchart screen 0, investable universe** (Stock Screener, save it as "Lab universe"):
1. Exchange: NYSE, Nasdaq, NYSE American
2. Last Price greater than 10
3. Market Cap greater than \\$500 million
4. 20-Day Average Volume greater than 500,000
5. Has Options = Yes
6. Nothing else (no moving averages, Weighted Alpha or % From High)

Export it with a custom view that has Symbol, Name, Last, Sector / Industry, Market Cap and 20-Day Average Volume (add
Implied Volatility, IV Percentile, IV/HV, Total Options Volume and Earnings Date to drive the shares-or-options call), and
upload it as the Universe CSV, or save it as Tickers.csv next to the app. If the export is capped, split by market cap
and upload both files at once. The name stack still applies its own tradeable gates (price \\$15+, market cap \\$2B+ by
default) to what you actually trade; the smaller names stay in for ranking and breadth.
"""


def render_screener(cfg, uni, ab, bars, bench_bars, stack, hits, fm=None, vc=None, clim=None) -> None:
    try:
        render_universe_check(cfg, uni, bars)
    except Exception as e:
        st.caption(f"Universe check: {type(e).__name__}: {e}")
    if ab is None:
        warnbox("The screener needs the alpha panel. Load a universe of at least 10 names.")
        return
    spy = bench_bars.get("SPY")
    rs8 = None
    if spy is not None:
        rs8, _ = memo(("rs8", tuple(sorted(bars)), str(spy.index[-1]), 4.5, -3.0, 6.0),
                      lambda: rs8_table(bars, spy["close"], 4.5, (-3.0, 6.0)))
    st.session_state.setdefault("sc_lp_tight", 3.0)
    tight = float(st.session_state["sc_lp_tight"])
    df = memo(("screen", tuple(sorted(bars)), str(ab["asof"]), len(stack) if stack is not None else 0,
               len(hits) if hits is not None else 0, tuple(sorted(cfg["refuse"])), tight),
              lambda: build_screen(uni, ab, rs8, stack, hits, cfg["refuse"], fm, vc, tight))
    df = df.copy()
    ff = flows_frame()
    if ff is not None and len(ff):
        keepc = [c for c in ("days_to_cover", "short_vol_ratio_5d", "opp_buys", "opp_buy_value", "news_net",
                             "events_n", "shares_out") if c in ff.columns]
        df = df.join(ff[keepc].apply(pd.to_numeric, errors="coerce"), how="left")
        if "shares_out" in df and "dollar_vol_m" in df and "close" in df:
            df["turnover"] = (df["dollar_vol_m"] * 1e6 / df["close"]) / df["shares_out"]
            df["turnover_regime"] = turnover_regime(df)
    qq = st.session_state.get("quality_res")
    if qq is not None and len(qq):
        df = df.join(qq[["f_score", "gross_prof", "accruals"]], how="left")
    bc_cols = [c for c in uni.columns if c.startswith("bc_")]
    if bc_cols:
        df = df.join(uni.set_index("ticker")[bc_cols], how="left")
    vd_ = st.session_state.get("vd_res")
    if vd_ and vd_.get("rows"):
        df["vd_vrp"] = pd.Series({r["sym"]: r.get("vrp_log") for r in vd_["rows"]})
    for k_, v_ in (("sc_veh_opt", 1000), ("sc_veh_earn", 30), ("sc_veh_adr", 8.0)):
        st.session_state.setdefault(k_, v_)
    veh = vehicle_verdict(df, float(st.session_state["sc_veh_opt"]), int(st.session_state["sc_veh_earn"]),
                          float(st.session_state["sc_veh_adr"]))
    df = df.join(veh, how="left")
    st.session_state["vehicle_map"] = df["vehicle"].to_dict()
    mset = st.session_state.get("sc_mc_set", "12/26/9")
    mcB = None
    try:
        mcB = mc_block(ab, mset if mset in MC_SETTINGS else "12/26/9")
        df = df.join(mcB["snap"], how="left")
    except Exception as e:
        warnbox(f"MACD: {type(e).__name__}: {e}")
    try:                                                 # anchored VWAPs (Stocks > VWAP)
        awS = aw_block(ab)["snap"]
        df = df.join(awS[[c_ for c_ in AW_SCREEN_COLS if c_ in awS]], how="left")
    except Exception as e:
        warnbox(f"VWAP: {type(e).__name__}: {e}")
    mc_post = mc_posture(clim)
    mc_fav, _ = mc_favored(mc_post)
    rk_now = st.session_state.get("ranker_today") or {}
    if rk_now:                                           # Stocks > Trade ranker's latest scores, for names with a live setup
        rkd = pd.DataFrame.from_dict(rk_now, orient="index")
        df["rk_p"] = rkd["p"].reindex(df.index).astype(float)
        df["rk_cons"] = rkd["cons"].reindex(df.index).astype(float)

    c = st.columns([2, 1, 1, 3])
    preset = c[0].selectbox("Start from a preset", ["(keep current filters)"] + list(SCREEN_PRESETS), key="sc_preset")
    if c[1].button("Apply preset") and preset in SCREEN_PRESETS:
        st.session_state.update(SCREEN_DEFAULTS)
        st.session_state.update(SCREEN_PRESETS[preset])
        st.rerun()
    if c[2].button("Clear filters"):
        st.session_state.update(SCREEN_DEFAULTS)
        st.rerun()
    for k, v in SCREEN_DEFAULTS.items():
        st.session_state.setdefault(k, v)

    sec("Core filters")
    c = st.columns([1.1, 1.2, 1.3, 1, 1.2])
    fip_mode = c[0].radio("Frog in the pan", ["any", "yes", "no"], horizontal=True, key="sc_fip")
    fip_share = c[1].slider("FIP = lowest % of ID among 12-1 winners", 10, 50, key="sc_fip_share")
    near8_on = c[2].checkbox("Near the 8-week average", key="sc_near8_on")
    near8 = c[2].slider("within +/- %", 0.5, 15.0, step=0.5, key="sc_near8", disabled=not near8_on)
    ma = c[3].radio("8-week average", ["EMA", "SMA"], horizontal=True, key="sc_ma")
    comp_min = c[4].slider("Min composite pct", 0, 100, key="sc_comp")

    with st.expander("Alpha categories (minimum category percentile)"):
        cc = st.columns(len(CAT_ORDER))
        cat_min = {cat: cc[i].slider(cat, 0, 100, key=f"sc_cat_{cat}", help=CAT_LABEL[cat]) for i, cat in enumerate(CAT_ORDER)}
    with st.expander("Relative strength and setups"):
        cc = st.columns(4)
        rs_mode = cc[0].selectbox("RS-line high", ["any", "252-day", "252-day or weekly", "252-day on breakout"], key="sc_rs")
        peer_min = cc[0].slider("Min peer RS (universe rank)", 0, 99, key="sc_peer")
        pct52 = cc[1].slider("Min % of 52-week high", 0, 100, key="sc_52w")
        e8up = cc[1].checkbox("8-week EMA rising", key="sc_e8up")
        pocket = cc[2].checkbox("In the 8-week pocket (-3% to +6%)", key="sc_pocket")
        cmp_ = cc[2].checkbox("ChartMaster (pocket + RS-line high)", key="sc_cm")
        box = cc[2].checkbox("BoxTrader trigger", key="sc_box")
        near1020 = cc[3].checkbox("Near the 10/20/50", key="sc_near1020")
        tengt = cc[3].checkbox("10-day above 20-day", key="sc_10gt20")
        no200 = cc[3].checkbox("Exclude 200-day overhead", key="sc_no200")
    with st.expander("State and style"):
        cc = st.columns(4)
        cluster = cc[0].radio("Name cluster", ["any", "QUIET", "ACTIVE"], horizontal=True, key="sc_cluster")
        ttt = cc[1].checkbox("Trade / trend / tail all up (UUU)", key="sc_ttt")
        garp = cc[2].multiselect("GARP proxy", ["GARP-ok", "MOM-only", "VALUE-only", "NONE"], key="sc_garp")
        dip = cc[3].multiselect("Dip flag", ["ALLOWED", "MAYBE", "NO"], key="sc_dip")
        ptouch = cc[0].slider("Min P(touch +3% in 21d), %", 0, 100, key="sc_ptouch")
    with st.expander("Volume, range and liquidity"):
        cc = st.columns(4)
        px_rng = cc[0].slider("Price", 0.0, float(max(10.0, np.ceil(np.nanmax(df["close"]) if "close" in df else 1000))),
                              (0.0, float(max(10.0, np.ceil(np.nanmax(df["close"]) if "close" in df else 1000)))), key="sc_px")
        adr_rng = cc[1].slider("ADR %", 0.0, 20.0, (0.0, 20.0), 0.5, key="sc_adr")
        ud_min = cc[2].number_input("Min U/D volume (50d)", 0.0, 5.0, step=0.1, key="sc_ud")
        rvol_min = cc[2].number_input("Min RVOL (today vs 50d)", 0.0, 10.0, step=0.1, key="sc_rvol")
        dvol_min = cc[3].number_input("Min $ volume, millions/day", 0.0, 10000.0, step=5.0, key="sc_dvol")
        hv1 = cc[3].checkbox("Highest volume in a year within 15 days", key="sc_hv1")
        quiet = cc[3].checkbox("Quiet accumulation in the last 10 days", key="sc_quiet")
    with st.expander("TraderLion setups: LaunchPad, Power of 3, HVE", expanded=st.session_state.get("sc_lp") != "off"):
        cc = st.columns(4)
        lp_mode = cc[0].selectbox("LaunchPad", ["off", "any LaunchPad", "Full pad (six averages)", "Short pad (10/21/23)",
                                                "Deepvue 1-3% rule"], key="sc_lp",
                                  help="Full: 10/21/50/200 SMA and 23/65 EMA bunched tight beneath price and turning up "
                                       "(Ross Haber). Short: 10/21 SMA and 23 EMA only. Deepvue: close within the band "
                                       "of the 21 SMA, 50 SMA and 65 EMA, rising and aligned 21 > 50 > 65.")
        lp_recent = cc[0].slider("Fired within the last N sessions", 0, 20, key="sc_lp_recent")
        cc[1].slider("Deepvue band (+/- %)", 1.0, 5.0, step=0.5, key="sc_lp_tight",
                     help="Deepvue's default flags a close within 1-3% of the three averages.")
        lp_risk_on = cc[1].checkbox("Max risk to the pad", key="sc_lp_risk_on",
                                    help="Distance from the close to the lowest of the 10 SMA, 21 SMA and 23 EMA. "
                                         "Haber: if the stop is more than 3% away, the entry isn't there yet.")
        lp_risk = cc[1].slider("risk %", 0.5, 10.0, step=0.5, key="sc_lp_risk", disabled=not lp_risk_on)
        lp_late = cc[2].checkbox("Exclude late cycle (doubled off the 52-week low)", key="sc_lp_late")
        lp_r200 = cc[2].checkbox("Require a rising 200-day", key="sc_lp_r200")
        lp_group = cc[2].slider("Min LaunchPads among the group's top-10 RS", 0, 10, key="sc_lp_group",
                                help="Haber: four or more in one group's top ten is the signal worth acting on.")
        p3_on = cc[3].checkbox("Power of 3 within N sessions", key="sc_p3",
                               help="Close goes from below the 10, 21 and 50-day SMAs to above all three in one session "
                                    "on above-average volume, with the 50-day not falling.")
        hve_on = cc[3].checkbox("HVE within 15 sessions", key="sc_hve",
                                help="Highest volume in the loaded history (about five years on Massive Starter).")
    mcf = mc_filter_ui()
    with st.expander("Anchored VWAP (Shannon)", expanded=bool(st.session_state.get("sc_vw_state")) or bool(st.session_state.get("sc_vw_setup"))):
        cc = st.columns(3)
        vw_state = cc[0].multiselect("AVWAP state", AW_STATES[::-1], key="sc_vw_state",
                                     help="Close vs the anchored VWAPs from the last 52-week high and the last 63-day low. "
                                          "ABOVE BOTH: everyone who bought since either is in profit (Stocks > VWAP).")
        vw_setup = cc[1].checkbox(f"A VWAP setup in the last {AW_RECENT} sessions", key="sc_vw_setup",
                                  help="Reclaim of the high's line, a pullback that held the low's or the gap's line, or a pinch.")
        vw_hi_min = cc[2].slider("Min % vs the AVWAP from the 52-week high", -50.0, 20.0, step=1.0, key="sc_vw_hi",
                                 help="-50 = off. 0 = only names over the line: the supply since the high has cleared.")
    with st.expander("Shares or options? (vehicle call)", expanded=bool(st.session_state.get("sc_veh"))):
        cc = st.columns(4)
        veh_sel = cc[0].multiselect("Vehicle", VEHICLES, key="sc_veh")
        cc[1].number_input("Min daily options volume", 0, 1_000_000, step=500, key="sc_veh_opt",
                           help="From the Barchart export's options-volume column. Without it, liquidity is assumed "
                                "from stock dollar volume (>= $50M a day and price >= $15).")
        cc[2].number_input("Earnings window (days)", 0, 90, step=5, key="sc_veh_earn",
                           help="Earnings inside this window = WAIT: a gap goes through a share stop, and IV crush hits long premium.")
        cc[3].number_input("Wide and loose above ADR %", 3.0, 20.0, step=0.5, key="sc_veh_adr",
                           help="Haber: wide, loose stocks give no clean stop; shares are a pass, defined-risk options only.")
        have_bc = any(c.startswith("bc_") for c in df.columns)
        st.caption("Barchart options columns: " + ("found." if have_bc else
                   "not found; vol state comes from Vol desk scans and liquidity is estimated. Add them via the sidebar."))
    with st.expander("Factors, flows, filings and quality"):
        cc = st.columns(4)
        rm_min = cc[0].slider("Min residual momentum pct", 0, 100, key="sc_rm")
        beta_rng = cc[0].slider("Market beta", -1.0, 4.0, step=0.1, key="sc_beta")
        obv_up = cc[1].checkbox("OBV rising (20d)", key="sc_obv")
        cmf_pos = cc[1].checkbox("Chaikin money flow > 0", key="sc_cmf")
        have_flows = "days_to_cover" in df.columns or "opp_buys" in df.columns
        dtc_max = cc[2].number_input("Max days to cover", 0.0, 100.0, step=0.5, key="sc_dtc", disabled=not have_flows)
        svr_max = cc[2].slider("Max short-volume ratio (5d)", 0.0, 1.0, step=0.05, key="sc_svr", disabled=not have_flows)
        insider = cc[3].checkbox("Opportunistic insider buy (90d)", key="sc_ins", disabled=not have_flows)
        news_min = cc[3].slider("Min news net sentiment", -1.0, 1.0, step=0.1, key="sc_news", disabled=not have_flows)
        have_q = "f_score" in df.columns
        f_min = cc[0].slider("Min F-score", 0, 9, key="sc_f", disabled=not have_q)
        gp_min = cc[1].slider("Min gross profit / assets", -0.2, 1.0, step=0.05, key="sc_gp", disabled=not have_q)
        tr_sel = cc[2].multiselect("Turnover regime", ["ST momentum (high turnover winner)", "ST momentum (high turnover loser)",
                                                       "ST reversal (low turnover loser)", "ST reversal (low turnover winner)"],
                                   key="sc_tr", disabled="turnover_regime" not in df.columns)
        if not have_flows:
            cc[3].caption("Load Stocks > Filings & flows to enable the flow filters.")
        if not have_q:
            cc[3].caption("Load Stocks > Quality to enable F-score and profitability.")
    with st.expander("Groups, lists and LBR"):
        cc = st.columns(3)
        themes = cc[0].multiselect("Theme", sorted(t for t in df["theme"].dropna().unique() if t), key="sc_theme")
        inds = cc[1].multiselect("Industry", sorted(t for t in df["industry"].dropna().unique() if t), key="sc_ind")
        excl_refuse = cc[2].checkbox("Exclude the refuse list", key="sc_refuse")
        lbr_on = cc[2].checkbox("Attach LBR setups (about 15 s the first time)", key="sc_lbr")
        lbr_env, lbr_need = [], False
        if lbr_on:
            lbr_env = cc[0].multiselect("LBR environment", ["TREND UP", "TREND DOWN", "LEAN TREND", "TRANSITION", "BALANCE"],
                                        key="sc_lbr_env")
            lbr_need = cc[1].checkbox("Has an LBR setup armed", key="sc_lbr_need")

    if lbr_on:
        def _all_lbr():
            out, names = {}, list(df.index)
            prog = st.progress(0.0, text="LBR")
            for i, t in enumerate(names):
                d = bars.get(t)
                if d is not None and len(d) >= 160:
                    try:
                        out[t] = lbr_snapshot(t, t, "stock", "RS", d.iloc[-320:])
                    except Exception:
                        pass
                if i % 25 == 0:
                    prog.progress(i / max(1, len(names)), text=f"LBR {i}/{len(names)}")
            prog.empty()
            return out
        lb = memo(("lbr_all", tuple(df.index), str(ab["asof"])), _all_lbr)
        df["lbr_env"] = pd.Series({t: r["env"] for t, r in lb.items()})
        df["lbr_route"] = pd.Series({t: r["pc"] for t, r in lb.items()})
        df["lbr_setup"] = pd.Series({t: (r["setups"][0] if r["setups"] else "") for t, r in lb.items()})
        df["lbr_5sma"] = pd.Series({t: r["sma_streak"] for t, r in lb.items()})

    df["fip"] = fip_flags(df, fip_share / 100.0)
    ext_col = "ext_8w" if ma == "EMA" else "ext_8w_sma"
    m = pd.Series(True, index=df.index)

    def need(col):
        return col in df.columns

    if fip_mode != "any":
        m &= df["fip"] if fip_mode == "yes" else ~df["fip"]
    if near8_on and need(ext_col):
        m &= df[ext_col].abs() <= near8
    m &= df["composite"].fillna(-1) >= comp_min
    for cat, v in cat_min.items():
        if v > 0:
            m &= df[f"cat_{cat}"].fillna(-1) >= v
    if rs_mode != "any" and need("rs_nh_252"):
        rs_ok = {"252-day": df["rs_nh_252"], "252-day on breakout": df["rs_nh_on_breakout"],
                 "252-day or weekly": df["rs_nh_252"] | df["rs_nh_weekly"] | df["rs_nh_week_forming"]}[rs_mode]
        m &= rs_ok.fillna(False).astype(bool)
    if peer_min and need("peer_rs"):
        m &= df["peer_rs"].fillna(-1) >= peer_min
    if pct52:
        m &= df["pct_of_52w_high"].fillna(0) >= pct52
    for flag, col in ((e8up, "e8_rising"), (pocket, "in_8w_pocket"), (cmp_, "chartmaster_pullback"),
                      (box, "boxtrader_trigger"), (near1020, "near_10_20_50"), (tengt, "sma10_gt_20"), (hv1, "hv1_15d")):
        if flag and need(col):
            m &= df[col].fillna(False).astype(bool)
    if no200 and need("overhead_200"):
        m &= ~df["overhead_200"].fillna(True).astype(bool)
    if cluster != "any" and need("cluster"):
        m &= df["cluster"] == cluster
    if ttt and need("ttt"):
        m &= df["ttt"] == "UUU"
    if garp and need("garp"):
        m &= df["garp"].isin(garp)
    if dip and need("dip"):
        m &= df["dip"].isin(dip)
    if ptouch and need("p_touch_3_21"):
        m &= df["p_touch_3_21"].fillna(0) * 100 >= ptouch
    if need("close"):
        m &= df["close"].between(*px_rng) | df["close"].isna() & (px_rng[0] == 0)
    if need("adr20"):
        m &= df["adr20"].fillna(0).between(*adr_rng)
    if ud_min and need("ud50"):
        m &= df["ud50"].fillna(0) >= ud_min
    if rvol_min:
        m &= df["rvol"].fillna(0) >= rvol_min
    if dvol_min:
        m &= df["dollar_vol_m"].fillna(0) >= dvol_min
    if quiet:
        m &= df["quiet_acc_days"].fillna(0) > 0
    if themes:
        m &= df["theme"].isin(themes)
    if inds:
        m &= df["industry"].isin(inds)
    if excl_refuse:
        m &= ~df["refuse"]
    if lbr_on and lbr_env:
        m &= df["lbr_env"].isin(lbr_env)
    if lbr_on and lbr_need:
        m &= df["lbr_setup"].fillna("").astype(bool)
    if rm_min and "resid_mom_pct" in df:
        m &= df["resid_mom_pct"].fillna(0) >= rm_min
    if "beta" in df and beta_rng != (-1.0, 4.0):
        m &= df["beta"].between(*beta_rng)
    if obv_up and "obv_slope" in df:
        m &= df["obv_slope"].fillna(0) > 0
    if cmf_pos and "cmf20" in df:
        m &= df["cmf20"].fillna(0) > 0
    if have_flows and dtc_max < 100 and "days_to_cover" in df:
        m &= df["days_to_cover"].fillna(0) <= dtc_max
    if have_flows and svr_max < 1 and "short_vol_ratio_5d" in df:
        m &= df["short_vol_ratio_5d"].fillna(0) <= svr_max
    if have_flows and insider and "opp_buys" in df:
        m &= df["opp_buys"].fillna(0) > 0
    if have_flows and news_min > -1 and "news_net" in df:
        m &= df["news_net"].fillna(-1) >= news_min
    if have_q and f_min:
        m &= df["f_score"].fillna(0) >= f_min
    if have_q and gp_min > -0.2:
        m &= df["gross_prof"].fillna(-1) >= gp_min
    if tr_sel and "turnover_regime" in df:
        m &= df["turnover_regime"].isin(tr_sel)
    if lp_mode != "off" and "tl_full_age" in df:
        n_ = max(lp_recent, 0)
        cols_ = {"any LaunchPad": ["tl_full_age", "tl_short_age", "tl_deepvue_age"], "Full pad (six averages)": ["tl_full_age"],
                 "Short pad (10/21/23)": ["tl_short_age"], "Deepvue 1-3% rule": ["tl_deepvue_age"]}[lp_mode]
        hit_ = pd.Series(False, index=df.index)
        for c_ in cols_:
            hit_ |= df[c_].fillna(999) <= n_
        m &= hit_
    if lp_risk_on and "risk_to_pad" in df:
        m &= df["risk_to_pad"].between(0, lp_risk)
    if lp_late and "late_cycle" in df:
        m &= ~df["late_cycle"].fillna(False).astype(bool)
    if lp_r200 and "sma200_rising" in df:
        m &= df["sma200_rising"].fillna(False).astype(bool)
    if lp_group and "group_lp" in df:
        m &= df["group_lp"].fillna(0) >= lp_group
    if p3_on and "tl_power3_age" in df:
        m &= df["tl_power3_age"].fillna(999) <= max(lp_recent, 0)
    if hve_on and "tl_hve_age" in df:
        m &= df["tl_hve_age"].fillna(999) <= 15
    if veh_sel and "vehicle" in df:
        m &= df["vehicle"].isin(veh_sel)
    if vw_state and "vw_state" in df:
        m &= df["vw_state"].isin(vw_state)
    if vw_setup and "vw_setup_key" in df:
        m &= df["vw_setup_key"].fillna("").astype(str) != ""
    if vw_hi_min > -50 and "vw_pos_hi" in df:
        m &= df["vw_pos_hi"] >= vw_hi_min
    if mcB is not None:
        m &= mc_mask(df, mcf, mc_fav)
    res = df[m.fillna(False)].copy()

    sort_col = st.selectbox("Sort by", ["composite", "fip_id", ext_col, "peer_rs", "rs_excess", "pret_12_1", "ret_1m",
                                        "pct_of_52w_high", "rvol", "p_touch_3_21", "mc_setup_age", "mc_macdv", "mc_risk_pct",
                                        "vw_setup_age", "vw_pos_hi", "rk_p", "rk_cons"],
                            key="sc_sort",
                            format_func=lambda k: {"fip_id": "FIP ID (lowest = smoothest)", ext_col: "Distance to 8-week (abs)",
                                                   "mc_setup_age": "MACD setup (freshest first)", "mc_macdv": "MACD-V",
                                                   "mc_risk_pct": "MACD plan risk % (tightest first)",
                                                   "vw_setup_age": "VWAP setup (freshest first)",
                                                   "vw_pos_hi": "vs the AVWAP from the 52-week high",
                                                   "rk_p": "Trade ranker P(win)", "rk_cons": "Trade ranker consensus"}.get(k, k))
    if sort_col == "fip_id":
        res = res.sort_values("fip_id")
    elif sort_col in ("mc_setup_age", "mc_risk_pct", "vw_setup_age") and sort_col in res:
        res = res.sort_values([sort_col, "composite"], ascending=[True, False])
    elif sort_col == ext_col:
        res = res.reindex(res[ext_col].abs().sort_values().index)
    elif sort_col in res:
        res = res.sort_values(sort_col, ascending=False)
    st.session_state["screener_names"] = list(res.index)

    kpi_row([kpi_html("Matches", len(res), f"of {len(df)} names in the universe", "good" if len(res) else "bad"),
             kpi_html("FIP yes (universe)", int(df["fip"].sum()), f"lowest {fip_share}% of ID among 12-1 winners"),
             kpi_html(f"Within +/-{near8:g}% of 8-week {ma}", int((df[ext_col].abs() <= near8).sum()) if need(ext_col) else 0,
                      "universe count"),
             kpi_html("Median composite (matches)", f"{res['composite'].median():.0f}" if len(res) else "—", "cross-sectional pct")])
    if res.empty:
        note("No names pass every filter. Loosen one at a time; the counts above show where the universe sits.")
        render_macd_panel(df, res, mcB, mc_post)
        render_tl_panel(ab, df, res, bars, tight)
        return

    c1, c2 = st.columns([3, 2])
    with c1:
        mc_cols = ["mc_setup", "mc_setup_age", "mc_risk_pct", "mc_state", "mc_macdv", "mc_imp", "mc_tide"]
        vw_cols = ["vw_state", "vw_setup", "vw_setup_age", "vw_pos_hi", "vw_pos_lo"]
        vw_on = bool(vw_state) or bool(vw_setup) or vw_hi_min > -50 or sort_col in ("vw_setup_age", "vw_pos_hi")
        cols = ["name", "theme", "composite", "rk_p", "rk_cons"] + (mc_cols if mc_active(mcf) else []) + (vw_cols if vw_on else []) + [f"cat_{c}" for c in CAT_ORDER] + [
            "fip", "fip_id", "pret_12_1", ext_col, "e8_rising", "peer_rs", "rs_nh_252", "in_8w_pocket",
            "chartmaster_pullback", "boxtrader_trigger", "pct_of_52w_high", "ret_1m", "rvol", "quiet_acc_days",
            "ep9_age", "adr20", "spread_bp", "ud50", "cluster", "ttt", "garp", "dip", "p_touch_3_21", "resid_mom_pct", "beta", "obv_slope", "cmf20",
            "days_to_cover", "short_vol_ratio_5d", "opp_buys", "news_net", "turnover_regime", "f_score", "gross_prof",
            "vehicle", "vol_state", "bc_iv_pctl", "days_to_earn",
            "lp_type", "tl_full_age", "tl_short_age", "tl_deepvue_age", "risk_to_pad", "lp_spread6", "group_lp",
            "tl_power3_age", "tl_hve_age", "lbr_env", "lbr_route", "lbr_setup", "close"] + ([] if mc_active(mcf) else mc_cols) + ([] if vw_on else vw_cols)
        cols = [c_ for c_ in cols if c_ in res.columns]
        cols = [c_ for c_ in cols if not (res[c_].dtype == object and res[c_].fillna("").astype(str).str.strip().eq("").all())]
        P, B = st.column_config.NumberColumn, st.column_config.CheckboxColumn
        show_df(res[cols].reset_index().rename(columns={"index": "ticker"}), height=min(560, 40 + 35 * len(res)),
                column_config={"composite": st.column_config.ProgressColumn("Composite", min_value=0, max_value=100, format="%.0f"),
                               "rk_p": st.column_config.ProgressColumn("Ranker P(win)", min_value=0.0, max_value=1.0, format="%.2f"),
                               "rk_cons": P("Ranker consensus", format="%.0f"),
                               **{f"cat_{c}": P(c, format="%.0f") for c in CAT_ORDER},
                               "fip": B("FIP"), "fip_id": P("FIP ID", format="%+.3f"), "pret_12_1": P("12-1 ret %", format="%+.1f"),
                               ext_col: P(f"vs 8w {ma} %", format="%+.1f"), "e8_rising": B("8w rising"),
                               "peer_rs": P("Peer RS", format="%.0f"), "rs_nh_252": B("RS NH"), "in_8w_pocket": B("Pocket"),
                               "chartmaster_pullback": B("ChartMaster"), "boxtrader_trigger": B("BoxTrader"),
                               "pct_of_52w_high": P("% of 52w hi", format="%.0f"), "ret_1m": P("1m %", format="%+.1f"),
                               "rvol": P("RVOL", format="%.2f"), "quiet_acc_days": P("Quiet acc", format="%.0f"),
                               "adr20": P("ADR %", format="%.1f"), "ud50": P("U/D 50", format="%.2f"),
                               "ep9_age": P("EP 9M (sessions ago)", format="%.0f",
                                            help="Stockbee's EP 9 million: 9M+ shares on 3x+ its usual volume, up on the "
                                                 "day, price $3+. Sessions since the last one (0 = the last bar), within 20."),
                               "spread_bp": P("est. spread bp", format="%.0f",
                                              help="Round-trip bid-ask spread estimated from daily bars (Abdi-Ranaldo, last 21 sessions). "
                                                   "Noisy for one name on one day, with a floor near 30 bp on volatile names; good for ranking which names cost more to trade."),
                               "p_touch_3_21": P("P touch +3% 21d", format="percent"), "close": P(format="%.2f"),
                               "resid_mom_pct": P("resid mom pct", format="%.0f"), "beta": P(format="%.2f"),
                               "obv_slope": P("OBV slope", format="%+.2f"), "cmf20": P("CMF", format="%+.2f"),
                               "days_to_cover": P("DTC", format="%.1f"), "short_vol_ratio_5d": P("short vol", format="percent"),
                               "opp_buys": P("opp buys", format="%.0f"), "news_net": P("news", format="%+.2f"),
                               "gross_prof": P("GP/A", format="percent"),
                               "lp_type": st.column_config.TextColumn("LaunchPad"),
                               "vehicle": st.column_config.TextColumn("vehicle", width="medium"),
                               "vol_state": st.column_config.TextColumn("vol"), "bc_iv_pctl": P("IV pctl", format="percent"),
                               "days_to_earn": P("days to earnings", format="%.0f"),
                               "tl_full_age": P("full pad age", format="%.0f"), "tl_short_age": P("short pad age", format="%.0f"),
                               "tl_deepvue_age": P("Deepvue age", format="%.0f"), "risk_to_pad": P("risk to pad %", format="%.1f"),
                               "lp_spread6": P("6-MA spread %", format="%.1f"), "group_lp": P("group pads", format="%.0f"),
                               "tl_power3_age": P("Power of 3 age", format="%.0f"), "tl_hve_age": P("HVE age", format="%.0f"),
                               "mc_setup": st.column_config.TextColumn("MACD setup", width="medium"),
                               "mc_setup_age": P("MACD age", format="%.0f"), "mc_risk_pct": P("MACD risk %", format="%.1f"),
                               "mc_state": st.column_config.TextColumn("MACD-V state"), "mc_macdv": P("MACD-V", format="%+.0f"),
                               "mc_imp": st.column_config.TextColumn("impulse"), "mc_tide": st.column_config.TextColumn("weekly tide"),
                               "vw_state": st.column_config.TextColumn("AVWAP state"),
                               "vw_setup": st.column_config.TextColumn("VWAP setup", width="medium"),
                               "vw_setup_age": P("VWAP age", format="%.0f"),
                               "vw_pos_hi": P("vs AVWAP from high %", format="%+.1f"), "vw_pos_lo": P("vs AVWAP from low %", format="%+.1f")})
    with c2:
        d = res.reset_index().rename(columns={"index": "ticker"})
        d["FIP"] = np.where(d["fip"], "FIP yes", "FIP no")
        if ext_col in d:
            ch = alt.Chart(d, title=f"Composite vs distance to the 8-week {ma}").mark_circle(size=60, opacity=0.9).encode(
                x=alt.X(f"{ext_col}:Q", title=f"% vs 8-week {ma}"), y=alt.Y("composite:Q", title="composite pct"),
                color=alt.Color("FIP:N", scale=alt.Scale(domain=["FIP yes", "FIP no"], range=[C_GREEN, C_MUTED]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["ticker", alt.Tooltip(f"{ext_col}:Q", format="+.1f"), alt.Tooltip("composite:Q", format=".0f"),
                         alt.Tooltip("fip_id:Q", format="+.3f")])
            band = alt.Chart(pd.DataFrame({"x": [-near8, near8]})).mark_rule(strokeDash=[4, 3], color=C_ACCENT).encode(x="x:Q")
            show_chart(_alt(ch + band if near8_on else ch, 360))
        note("FIP ID runs from -1 (every formation day moved with the trend) to +1. The paper's stronger momentum sits "
             "at the low end among winners.")

    if mc_active(mcf):
        render_macd_panel(df, res, mcB, mc_post)
        render_tl_panel(ab, df, res, bars, tight)
    else:
        render_tl_panel(ab, df, res, bars, tight)
        render_macd_panel(df, res, mcB, mc_post)
    render_vehicle_panel(df, res)
    sec("Send these names")
    a, b, c_, d_, e = st.columns(5)
    a.download_button("Download CSV", res.reset_index().rename(columns={"index": "ticker"}).to_csv(index=False),
                      "screener.csv", "text/csv")
    ranked_ok = [t for t in res.index if pd.notna(res.at[t, "composite"]) and t not in cfg["refuse"]]
    if b.button("To Debit screen"):
        st.session_state["deb_names"] = ranked_ok[:60]
        st.caption(f"{len(ranked_ok[:60])} names sent to Options > Debit screen.")
    if c_.button("To Flow tape"):
        st.session_state["flow_names"] = ranked_ok[:30]
        st.caption(f"{len(ranked_ok[:30])} names sent to Options > Flow tape.")
    if d_.button("To RS 8-week watchlist"):
        st.session_state["rs8_src"] = "custom"
        st.session_state["rs8_txt"] = ", ".join(list(res.index)[:150])
        st.caption("Sent to Stocks > RS 8-week.")
    e.caption("Kelly: stock trades can size these directly ('Names from: Screener results').")


def render_tl_panel(ab, df, res, bars, tight: float) -> None:
    if "lp_type" not in df:
        return
    sec("TraderLion: LaunchPad chart, group count and test")
    pads = df[df["lp_type"].fillna("") != ""]
    grp = df["industry"].where(df.groupby("industry")["industry"].transform("size") >= 3, df["theme"])
    by_g = pads.assign(group=grp.reindex(pads.index)).groupby("group").size().sort_values(ascending=False)
    kpi_row([kpi_html("LaunchPads today", len(pads), f"full {int((pads['lp_type'] == 'full').sum())}, short "
                      f"{int((pads['lp_type'] == 'short').sum())}, Deepvue {int((pads['lp_type'] == 'deepvue').sum())}"),
             kpi_html("Groups with 4+ pads in their top-10 RS", int((df.groupby(grp)["group_lp"].max() >= 4).sum())
                      if "group_lp" in df else 0, "Haber: the cluster is worth more than any one chart", "good"),
             kpi_html("Power of 3 in last 5 sessions", int((df["tl_power3_age"].fillna(999) <= 5).sum())),
             kpi_html("HVE in last 15 sessions", int((df["tl_hve_age"].fillna(999) <= 15).sum()))])
    c1, c2 = st.columns([3, 2])
    pool = [t for t in res.index if str(res.at[t, "lp_type"] or "")] or list(pads.index) or list(res.index[:30])
    with c1:
        if pool:
            tk = st.selectbox("Chart", pool, key="sc_lp_pick")
            d = bars.get(tk)
            if d is not None and len(d) > 260:
                P1 = {k: d[[k]].rename(columns={k: tk}) for k in ("open", "high", "low", "close", "volume")}
                T = tl_panels(P1, tight)
                n = 160
                frame = pd.DataFrame({"date": d.index[-n:], "close": d["close"].iloc[-n:].to_numpy()})
                for name, s in T["mas"].items():
                    frame[name] = s[tk].iloc[-n:].to_numpy()
                long = frame.melt("date", ["close"] + list(T["mas"]), var_name="line", value_name="price")
                dom = ["close", "SMA10", "SMA21", "EMA23", "SMA50", "EMA65", "SMA200"]
                rng = [C_TEXT, C_GREEN, C_BLUE, "#7aa2f7", C_ACCENT, "#c08457", C_RED]
                lines = alt.Chart(long).mark_line(strokeWidth=1.3).encode(
                    x=alt.X("date:T", title=None), y=alt.Y("price:Q", title=None, scale=alt.Scale(zero=False)),
                    color=alt.Color("line:N", scale=alt.Scale(domain=dom, range=rng), legend=alt.Legend(orient="top", title=None)),
                    strokeWidth=alt.condition(alt.datum.line == "close", alt.value(2.2), alt.value(1.1)))
                marks = []
                for kind, shape, col in (("full", "triangle-up", C_GREEN), ("short", "circle", C_BLUE), ("deepvue", "diamond", C_ACCENT),
                                         ("power3", "square", "#c084fc")):
                    sig = T[kind][tk].iloc[-n:]
                    pts = frame.loc[sig.to_numpy(), ["date", "close"]].assign(signal=TL_KINDS[kind])
                    if len(pts):
                        marks.append(pts)
                layers = [lines]
                if marks:
                    mk = pd.concat(marks)
                    layers.append(alt.Chart(mk).mark_point(filled=True, size=60).encode(
                        x="date:T", y="close:Q", shape=alt.Shape("signal:N", legend=None),
                        color=alt.Color("signal:N", scale=alt.Scale(domain=list(TL_KINDS.values()),
                                                                    range=[C_GREEN, C_BLUE, C_ACCENT, "#c084fc"]),
                                        legend=alt.Legend(orient="bottom", title=None, labelLimit=220)),
                        tooltip=["date:T", "signal", alt.Tooltip("close:Q", format=",.2f")]))
                show_chart(_alt(alt.layer(*layers).resolve_scale(color="independent"), 360))
                r = df.loc[tk] if tk in df.index else None
                if r is not None:
                    st.caption(f"{tk}: six-average spread {_n(r.get('lp_spread6'), np.nan):.1f}% of price "
                               f"({_n(r.get('lp_spread_pct'), np.nan):.0%} percentile of its own year); risk to the pad "
                               f"{_n(r.get('risk_to_pad'), np.nan):.1f}%; {'late cycle' if r.get('late_cycle') else 'not late cycle'}; "
                               f"200-day {'rising' if r.get('sma200_rising') else 'not rising'}.")
    with c2:
        if len(by_g):
            show_df(by_g.head(12).rename("pads today").reset_index().rename(columns={"index": "group"}), height=300)
    with st.expander("Test these setups on this universe (event study)"):
        note("For each setup's first day (10-session cooldown), the return from the next open to the close 5, 10 and 21 "
             "sessions later, against every uptrend day (close above a rising 50-day) on the same names. A setup earns "
             "a place in your process only if it beats the uptrend baseline, not just zero. Returns overlap across names, "
             "so treat the intervals as optimistic.")
        if st.button("Run the TraderLion event study", key="sc_tl_study"):
            st.session_state["tl_study"] = memo(("tl_study", str(ab["asof"]), ab["P"]["close"].shape[1], tight),
                                                lambda: tl_event_study(ab["P"], tight_pct=tight))
        stdy = st.session_state.get("tl_study")
        if stdy is not None and len(stdy) and "mean" in stdy:
            P_ = st.column_config.NumberColumn
            show_df(stdy, column_config={k_: P_(format="percent") for k_ in ("mean", "median", "hit", "hit_lo", "hit_hi",
                                                                             "base_all_mean", "base_up_mean", "base_up_hit",
                                                                             "excess_vs_up")} | {"t_vs_up": P_(format="%+.2f")})
            ch = alt.Chart(stdy.dropna(subset=["excess_vs_up"]), title="Average return minus the uptrend baseline").mark_bar().encode(
                x=alt.X("horizon:O", title="sessions"), y=alt.Y("excess_vs_up:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("setup:N", scale=alt.Scale(range=[C_GREEN, C_BLUE, C_ACCENT, "#c084fc"]),
                                legend=alt.Legend(orient="top", title=None)), xOffset="setup:N",
                tooltip=["setup", "horizon", "events", alt.Tooltip("excess_vs_up:Q", format="+.2%"), alt.Tooltip("t_vs_up:Q", format="+.2f")])
            show_chart(_alt(ch, 280))


def render_vehicle_panel(df, res) -> None:
    if "vehicle" not in df:
        return
    sec("Shares or options?")
    sl = res["sleeve"].value_counts() if len(res) else pd.Series(dtype=int)
    kpi_row([kpi_html("Options sleeve", int(sl.get("options", 0)), "debit spreads, credit spreads, long calls", "good"),
             kpi_html("Share sleeve", int(sl.get("shares", 0)), "hold leaders, swing setups without liquid options"),
             kpi_html("Both", int(sl.get("both", 0)), "shares core + call-spread satellite"),
             kpi_html("Wait / watch / pass", int(sl.get("wait", 0)), "earnings, no setup, or wide and loose", "warn"),
             kpi_html("Universe with options columns", int(df["bc_iv_pctl"].notna().sum()) if "bc_iv_pctl" in df else 0,
                      "from the Barchart export")])
    if len(res):
        c1, c2 = st.columns([2, 3])
        with c1:
            vc_ = res["vehicle"].value_counts().rename_axis("vehicle").reset_index(name="names")
            vc_["sleeve"] = vc_["vehicle"].map(VEHICLE_SLEEVE)
            ch = alt.Chart(vc_, title="Vehicle call for the matches").mark_bar().encode(
                y=alt.Y("vehicle:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)), x=alt.X("names:Q", title=None),
                color=alt.Color("sleeve:N", scale=alt.Scale(domain=["options", "both", "shares", "wait"],
                                                            range=[C_ACCENT, C_BLUE, C_GREEN, C_MUTED]),
                                legend=alt.Legend(orient="bottom", title=None)))
            show_chart(_alt(ch, max(180, 90 + 36 * len(vc_))))
        with c2:
            d = res.reset_index().rename(columns={"index": "ticker"})
            if "bc_iv_pctl" in d and d["bc_iv_pctl"].notna().any():
                d["x"] = d["bc_iv_pctl"]
                xt = "IV percentile (Barchart)"
            elif "vd_vrp" in d and d["vd_vrp"].notna().any():
                d["x"] = d["vd_vrp"]
                xt = "VRP from Vol desk"
            else:
                d["x"] = d.get("adr20")
                xt = "ADR % (no vol data yet)"
            d = d.dropna(subset=["x", "composite"])
            if len(d):
                ch = alt.Chart(d, title="Where each match sits: vol vs rank").mark_circle(size=80).encode(
                    x=alt.X("x:Q", title=xt), y=alt.Y("composite:Q", title="composite pct", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color("sleeve:N", scale=alt.Scale(domain=["options", "both", "shares", "wait"],
                                                                range=[C_ACCENT, C_BLUE, C_GREEN, C_MUTED]), legend=None),
                    tooltip=["ticker", "vehicle", "vol_state", alt.Tooltip("composite:Q", format=".0f")])
                lab = alt.Chart(d.head(40)).mark_text(dx=7, dy=-7, fontSize=9, color=C_TEXT).encode(x="x:Q", y="composite:Q", text="ticker")
                show_chart(_alt(alt.layer(ch, lab), 300))
        tab = res[[c for c in ("vehicle", "vol_state", "bc_iv_pctl", "opt_liquid", "days_to_earn", "adr20", "vehicle_why")
                   if c in res.columns]].reset_index().rename(columns={"index": "ticker"})
        show_df(tab, height=min(380, 40 + 35 * len(tab)), column_config={
            "bc_iv_pctl": st.column_config.NumberColumn("IV pctl", format="percent"),
            "opt_liquid": st.column_config.CheckboxColumn("liquid options"),
            "days_to_earn": st.column_config.NumberColumn("days to earnings", format="%.0f"),
            "adr20": st.column_config.NumberColumn("ADR %", format="%.1f"),
            "vehicle_why": st.column_config.TextColumn("why", width="large")})
        a, b, _ = st.columns([1, 1, 2])
        opt_syms = [t for t in res.index if res.at[t, "sleeve"] in ("options", "both")]
        sh_syms = [t for t in res.index if res.at[t, "sleeve"] in ("shares", "both")]
        a.download_button(f"Options watchlist ({len(opt_syms)})", "\n".join(opt_syms), "options_watchlist.txt", "text/plain",
                          help="One symbol per line: paste into a Barchart watchlist.")
        b.download_button(f"Shares watchlist ({len(sh_syms)})", "\n".join(sh_syms), "shares_watchlist.txt", "text/plain")
    with st.expander("Barchart Premier recipes that feed this dashboard"):
        note("Screen 0 is the universe: save it, export it weekly with the custom view below and load it as the Universe "
             "CSV (several files at once are combined). Screens 1 to 5 are overlays the dashboard already computes inside "
             "that universe; run them in Barchart only for a quick list. Filter names follow Barchart's labels; if one doesn't match, search for it "
             "in the screener's filter box. Barchart's 'Relative Strength' field is an RSI-style oscillator, not IBD RS; "
             "the dashboard ranks relative strength itself, so use Weighted Alpha or % change to screen for leaders.")
        for title, rules in BARCHART_RECIPES:
            md(f"<div style='margin-top:6px'><b>{title}</b></div>")
            md("<ul>" + "".join("<li>" + _esc(r).replace("$", "&#36;") + "</li>" for r in rules) + "</ul>")
        md("<b>Custom view for the export</b> (columns the dashboard reads automatically): " + ", ".join(BARCHART_VIEW) + ".")


MC_SETUP_HELP = {
    "pullback": "Weekly MACD above zero and weekly impulse not red; close above the 50-day; daily MACD-V above -50 "
                "(retracing, not reversing); histogram below zero ticks up for the first time.",
    "zero": "MACD crosses above zero (the 12 EMA crosses the 26 EMA) with the close above the 200-day and the weekly "
            "histogram rising.",
    "cross": "MACD crosses above its signal line while MACD is above zero, weekly MACD is above zero and MACD-V is "
             "below +150.",
    "rally": "MACD-V crosses above +50 while above its signal line, weekly MACD above zero, MACD-V not above +150.",
    "impulse": "Weekly impulse green; daily impulse flips from red to blue or green; the 3-day low reached the 13-day "
               "EMA and the close is above 97% of the 26-day EMA (Elder's value zone).",
    "bulldiv": "Lower low in price, shallower second histogram trough, histogram above zero between the troughs "
               "(troughs at most 60 sessions apart, the first at least 0.1 ATR deep); fires on the first uptick.",
    "flyby": "Joe Rabil's strongest zero-line reversal. In the last 40 sessions MACD-V reached +50 or more; MACD then "
             "pulled back to between 5% and 35% of that peak without touching zero, and today is its first uptick off "
             "the lowest point since the peak. Weekly MACD above zero.",
    "flyby_adx": "A fly-by where ADX(14) fell to 25 or lower at some point during the pullback: Rabil's 'low ADX "
                 "condition', the trend resting before it resumes.",
    "kiss": "Zero-line reversal where the MACD line comes back to zero (within 5% of the peak either side) and turns "
            "up: Rabil's 'kiss and go'. Same stretch, uptick and weekly rules as the fly-by.",
    "overrun": "Zero-line reversal where the MACD line dips slightly under zero (down to -30% of the peak) while the "
               "signal line stays above zero, then turns up. If both lines go under zero it isn't counted: Rabil says "
               "that takes longer to repair.",
}


MC_FILTER_OPTS = ["off", "regime", "any", "zlr"] + list(MC_SETUPS)


MC_FILTER_LABEL = {"off": "off", "regime": "Setups today's regime favors", "any": "Any bullish MACD setup",
                   "zlr": "Any zero-line reversal (Rabil: fly-by, kiss, overrun)", **MC_SETUPS}


MC_SHAPES = {"pullback": ("triangle-up", C_GREEN), "zero": ("diamond", C_ACCENT), "cross": ("circle", C_BLUE),
             "rally": ("square", "#c084fc"), "impulse": ("triangle-right", "#2dd4bf"), "bulldiv": ("cross", "#f0abfc"),
             "beardiv": ("triangle-down", C_RED), "flyby_adx": ("wedge", "#a3e635"), "flyby": ("arrow", "#38bdf8"),
             "kiss": ("triangle-left", "#fb923c"), "overrun": ("triangle", "#facc15")}


def mc_sentence(tk: str, r: pd.Series) -> str:
    f = lambda x, fmt="+.0f": "—" if not np.isfinite(_n(x, np.nan)) else format(float(x), fmt)
    tide = {"UP": "weekly tide UP", "DOWN": "weekly tide DOWN", "MIXED": "weekly tide mixed"}.get(str(r.get("mc_tide")), "weekly tide —")
    bits = [f"{tk}: {tide} (weekly MACD-V {f(r.get('mc_w_macdv'))}, weekly impulse {r.get('mc_w_imp') or '—'})",
            f"daily MACD-V {f(r.get('mc_macdv'))}, {r.get('mc_state') or '—'}",
            f"histogram {r.get('mc_hist_dir')} {abs(int(_n(r.get('mc_hist_run'), 0)))} session(s), impulse {r.get('mc_imp') or '—'}"]
    s = "; ".join(bits) + "."
    k_ = r.get("mc_setup_key") or ""
    if k_:
        a_ = int(_n(r.get("mc_setup_age"), 0))
        when = "today" if a_ == 0 else f"{a_} session{'s' if a_ > 1 else ''} ago"
        s += f" {MC_SETUPS[k_]} {when}."
        if np.isfinite(_n(r.get("mc_trigger"), np.nan)):
            adr = _n(r.get("adr20"), np.nan)
            in_adr = f" = {r['mc_risk_pct'] / adr:.1f} ADR" if np.isfinite(adr) and adr > 0 else ""
            s += (f" Plan: buy stop above {r['mc_trigger']:.2f} (signal-day high), stop under {r['mc_stop']:.2f} "
                  f"({MC_STOP_TXT.get(MC_STOP_KIND[k_], '10-day low')}), risk {r['mc_risk_pct']:.1f}%{in_adr}.")
            if np.isfinite(adr) and adr > 0 and r["mc_risk_pct"] > 1.5 * adr:
                s += " Wide: wait for a tighter hook or size down."
            if r.get("mc_triggered"):
                s += f" Already {r['mc_triggered']}: don't chase a stale trigger."
    elif bool(r.get("mc_zlr_forming")):
        s += (" Zero-line pullback forming: MACD is falling back toward zero after a stretched run. A fly-by is the "
              "first uptick while MACD is still above zero.")
    elif bool(r.get("mc_div_forming")):
        s += " Bullish divergence forming: waiting for the histogram's first uptick."
    else:
        s += " No bullish MACD setup in the last 5 sessions."
    warn = []
    if bool(r.get("mc_ext")):
        warn.append("MACD-V above +150 (stretched: trim or tighten, don't add)")
    if _n(r.get("mc_beardiv_age"), 99) <= 10:
        warn.append(f"bearish divergence {int(r['mc_beardiv_age'])} session(s) ago")
    elif bool(r.get("mc_bdiv_forming")):
        warn.append("bearish divergence forming")
    if r.get("mc_imp") == "red":
        warn.append("daily impulse red (no new longs)")
    if r.get("mc_tide") == "DOWN":
        warn.append("weekly tide down")
    if warn:
        s += " Exit cues: " + "; ".join(warn) + "."
    return s


def mc_event_study(M: Dict[str, Any], horizons=(5, 10, 21), warmup: int = 260, cooldown: int = 10) -> pd.DataFrame:
    """Forward return from the next open to the close h sessions later after each setup's first day, against every
    day and every uptrend day (close above a rising 50-day) on the same names. Same method as the TraderLion test."""
    c, o = M["close"], M["open"]
    s50 = M["s50"]
    uptrend = (c > s50) & (s50 > s50.shift(5))
    valid = pd.DataFrame(False, index=c.index, columns=c.columns)
    valid.iloc[warmup:] = True
    sigs = {**{MC_SETUPS[k_]: v for k_, v in M["S"].items()},
            "Bull cross, no filters (reference)": M["bull_x"], "Zero-line cross, no filters (reference)": M["zero_up"],
            "Bearish divergence (exit cue)": M["beardiv"]}
    rows = []
    for h in horizons:
        fwd = c.shift(-h) / o.shift(-1) - 1
        base_all = fwd.where(valid).stack().dropna()
        base_up = fwd.where(valid & uptrend).stack().dropna()
        for name, sig in sigs.items():
            sig = sig.astype(bool)
            recent = sig.astype(int).rolling(cooldown, min_periods=1).sum().shift(1).fillna(0)
            ev = sig & (recent == 0) & valid
            x = fwd.where(ev).stack().dropna()
            if len(x) < 5:
                rows.append({"setup": name, "horizon": h, "events": len(x)})
                continue
            lo, hi = wilson(int((x > 0).sum()), len(x))
            se = math.sqrt(x.var() / len(x) + base_up.var() / len(base_up))
            rows.append({"setup": name, "horizon": h, "events": len(x), "mean": float(x.mean()),
                         "median": float(x.median()), "hit": float((x > 0).mean()), "hit_lo": lo, "hit_hi": hi,
                         "base_all_mean": float(base_all.mean()), "base_up_mean": float(base_up.mean()),
                         "base_up_hit": float((base_up > 0).mean()), "excess_vs_up": float(x.mean() - base_up.mean()),
                         "t_vs_up": float((x.mean() - base_up.mean()) / se) if se > 0 else np.nan})
    return pd.DataFrame(rows)


def mc_filter_ui() -> Dict[str, Any]:
    with st.expander("MACD strategies (Appel, Elder, Spiroglou)", expanded=st.session_state.get("sc_mc_setup", "off") != "off"):
        cc = st.columns(4)
        setup = cc[0].selectbox("MACD strategy", MC_FILTER_OPTS, key="sc_mc_setup", format_func=MC_FILTER_LABEL.get,
                                help="Exact rules for each setup are in the MACD guide below the results.")
        recent = cc[0].slider("Fired within the last N sessions", 0, 20, key="sc_mc_recent", help="0 = today only.")
        cc[1].selectbox("Settings", list(MC_SETTINGS), key="sc_mc_set", format_func=MC_SETTING_LABEL.get,
                        help="The MACD-V levels (+/-50, +/-150) were calibrated on 12/26/9.")
        tide = cc[1].radio("Weekly tide", ["any", "up", "not down"], horizontal=True, key="sc_mc_tide",
                           help="Up: weekly MACD above zero and the weekly histogram rising (Elder's first screen). "
                                "Not down: weekly impulse is not red.")
        states = cc[2].multiselect("MACD-V state", MC_STATES, key="sc_mc_state",
                                   help="Spiroglou's momentum lifecycle. See the guide for the levels.")
        imps = cc[2].multiselect("Daily impulse", ["green", "blue", "red"], key="sc_mc_imp",
                                 help="Elder: green = 13 EMA and histogram both rising; red = both falling; blue = mixed.")
        divf = cc[2].checkbox("Bullish divergence forming", key="sc_mc_divf",
                              help="Lower low in price on a shallower histogram trough, no uptick yet. A watchlist, not an entry.")
        zero = cc[3].radio("MACD vs zero", ["any", "above", "below"], horizontal=True, key="sc_mc_zero")
        hdir = cc[3].radio("Histogram", ["any", "rising", "falling"], horizontal=True, key="sc_mc_hist")
        noext = cc[3].checkbox("Skip stretched (MACD-V > 150)", key="sc_mc_noext",
                               help="Above +150 is Spiroglou's risk zone: about 95% of readings sit inside +/-150.")
        nobd = cc[3].checkbox("Skip bearish divergence (10d)", key="sc_mc_nobd",
                              help="Drops names with an Elder bearish divergence in the last 10 sessions.")
        if setup in MC_SETUPS:
            st.caption(f"{MC_SETUPS[setup]}: {MC_SETUP_HELP[setup]}")
    return {"setup": setup, "recent": recent, "tide": tide, "states": states, "imps": imps, "divf": divf, "zero": zero,
            "hist": hdir, "noext": noext, "nobd": nobd}


def mc_active(f: Dict[str, Any]) -> bool:
    return bool(f and (f["setup"] != "off" or f["tide"] != "any" or f["states"] or f["imps"] or f["divf"]
                       or f["zero"] != "any" or f["hist"] != "any" or f["noext"] or f["nobd"]))


def mc_mask(df: pd.DataFrame, f: Dict[str, Any], favored: List[str]) -> pd.Series:
    m = pd.Series(True, index=df.index)
    if not f or "mc_state" not in df:
        return m
    n_ = max(int(f["recent"]), 0)
    if f["setup"] != "off":
        keys = (favored if f["setup"] == "regime" else list(MC_SETUPS) if f["setup"] == "any" else
                list(MC_ZLR) if f["setup"] == "zlr" else [f["setup"]])
        hit = pd.Series(False, index=df.index)
        for k_ in keys:
            hit |= df[f"mc_{k_}_age"].fillna(999) <= n_
        m &= hit
    if f["tide"] == "up":
        m &= df["mc_tide"] == "UP"
    elif f["tide"] == "not down":
        m &= df["mc_w_imp"].isin(["green", "blue"])
    if f["states"]:
        m &= df["mc_state"].isin(f["states"])
    if f["imps"]:
        m &= df["mc_imp"].isin(f["imps"])
    if f["divf"]:
        m &= df["mc_div_forming"].fillna(False).astype(bool)
    if f["zero"] != "any":
        m &= (df["mc_macd"] > 0) if f["zero"] == "above" else (df["mc_macd"] < 0)
    if f["hist"] != "any":
        m &= df["mc_hist_dir"] == f["hist"]
    if f["noext"]:
        m &= ~df["mc_ext"].fillna(False).astype(bool)
    if f["nobd"]:
        m &= df["mc_beardiv_age"].fillna(999) > 10
    return m


def _mc_charts(M: Dict[str, Any], tk: str, n: int = 160) -> None:
    c = M["close"][tk].iloc[-n:]
    idx = c.index
    d = pd.DataFrame({"date": idx, "close": c.to_numpy(), "13 EMA": M["e13"][tk].iloc[-n:].to_numpy(),
                      "26 EMA": M["e26"][tk].iloc[-n:].to_numpy(), "50 SMA": M["s50"][tk].iloc[-n:].to_numpy()})
    long = d.melt("date", ["close", "13 EMA", "26 EMA", "50 SMA"], var_name="line", value_name="price")
    ys = alt.Scale(zero=False)
    zone = alt.Chart(d).mark_area(opacity=0.14, color=C_ACCENT).encode(x="date:T", y=alt.Y("13 EMA:Q", scale=ys), y2="26 EMA:Q")
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("date:T", title=None), y=alt.Y("price:Q", title=None, scale=ys),
        color=alt.Color("line:N", scale=alt.Scale(domain=["close", "13 EMA", "26 EMA", "50 SMA"],
                                                  range=[C_TEXT, C_ACCENT, C_ACCENT2, C_GREEN]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeWidth=alt.condition(alt.datum.line == "close", alt.value(2.0), alt.value(1.1)))
    names = {**MC_SETUPS, "beardiv": "Bearish divergence"}
    pts = []
    for k_, lab in names.items():
        sig = (M["S"][k_] if k_ in M["S"] else M["beardiv"])[tk].iloc[-n:].to_numpy()
        if sig.any():
            pts.append(d.loc[sig, ["date", "close"]].assign(signal=lab))
    layers = [zone, lines]
    if pts:
        dom = [names[k_] for k_ in names]
        mk = pd.concat(pts)
        layers.append(alt.Chart(mk).mark_point(filled=True, size=80, opacity=1).encode(
            x="date:T", y=alt.Y("close:Q", scale=ys),
            shape=alt.Shape("signal:N", scale=alt.Scale(domain=dom, range=[MC_SHAPES[k_][0] for k_ in names]),
                            legend=alt.Legend(orient="bottom", title=None, labelLimit=200, columns=4)),
            color=alt.Color("signal:N", scale=alt.Scale(domain=dom, range=[MC_SHAPES[k_][1] for k_ in names]),
                            legend=alt.Legend(orient="bottom", title=None, labelLimit=200, columns=4)),
            tooltip=["date:T", "signal", alt.Tooltip("close:Q", format=",.2f")]))
    show_chart(_alt(alt.layer(*layers).resolve_scale(color="independent", shape="independent").properties(
        title=f"{tk}: price, Elder's value zone (13-26 EMA shaded) and MACD setups"), 380))

    fast, slow, nsig, kind = MC_SETTINGS[M["setting"]]
    imp = M["imp"][tk].iloc[-n:]
    e = pd.DataFrame({"date": idx, "MACD-V": M["mv"][tk].iloc[-n:].to_numpy(), "signal": M["mvs"][tk].iloc[-n:].to_numpy()})
    e["histogram"] = e["MACD-V"] - e["signal"]
    e["impulse"] = np.where(imp.to_numpy() == 1, "green", np.where(imp.to_numpy() == -1, "red", "blue"))
    bars_ = alt.Chart(e).mark_bar(size=3, opacity=0.8).encode(
        x=alt.X("date:T", title=None), y=alt.Y("histogram:Q", title=None),
        color=alt.Color("impulse:N", scale=alt.Scale(domain=["green", "blue", "red"], range=[C_GREEN, C_BLUE, C_RED]),
                        legend=alt.Legend(orient="top", title="impulse")),
        tooltip=["date:T", alt.Tooltip("histogram:Q", format="+.1f"), "impulse"])
    el = e.melt("date", ["MACD-V", "signal"], var_name="line", value_name="v")
    ln = alt.Chart(el).mark_line(strokeWidth=1.5).encode(
        x="date:T", y=alt.Y("v:Q", title=None),
        color=alt.Color("line:N", scale=alt.Scale(domain=["MACD-V", "signal"], range=[C_TEXT, C_ACCENT]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["date:T", "line", alt.Tooltip("v:Q", format="+.1f")])
    lv = pd.DataFrame({"y": [-150, -50, 50, 150], "zone": ["-150", "-50", "+50", "+150"]})
    r1 = alt.Chart(lv).mark_rule(strokeDash=[4, 3], opacity=0.55).encode(
        y="y:Q", color=alt.value(C_MUTED), tooltip=["zone"])
    r0 = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=C_MUTED, opacity=0.8).encode(y="y:Q")
    show_chart(_alt(alt.layer(bars_, ln, r1, r0).resolve_scale(color="independent").properties(
        title=f"MACD-V ({fast}/{slow}/{nsig}{' SMA' if kind == 'sma' else ''} ÷ ATR{slow} × 100): zones at ±50 and ±150"), 250))

    W = M["W"]
    wid = M["close"].index.to_period("W-FRI")
    wk = pd.DataFrame({"MACD-V": W["macdv"][tk], "histogram": W["histv"][tk], "imp": W["imp"][tk]}).groupby(wid).last().iloc[-60:]
    wk.index = wk.index.end_time.normalize()
    wk = wk.reset_index().rename(columns={"index": "week"})
    wk["impulse"] = np.where(wk["imp"] == 1, "green", np.where(wk["imp"] == -1, "red", "blue"))
    wb = alt.Chart(wk).mark_bar(size=6, opacity=0.8).encode(
        x=alt.X("week:T", title=None), y=alt.Y("histogram:Q", title=None),
        color=alt.Color("impulse:N", scale=alt.Scale(domain=["green", "blue", "red"], range=[C_GREEN, C_BLUE, C_RED]),
                        legend=None), tooltip=["week:T", alt.Tooltip("histogram:Q", format="+.1f"), "impulse"])
    wl = alt.Chart(wk).mark_line(color=C_TEXT, strokeWidth=1.5).encode(
        x="week:T", y="MACD-V:Q", tooltip=["week:T", alt.Tooltip("MACD-V:Q", format="+.0f")])
    show_chart(_alt(alt.layer(wb, wl, r0).properties(
        title="Weekly MACD-V (the tide), last 60 weeks; this week uses today's close"), 190))


def render_macd_guide() -> None:
    st.markdown(MC_GUIDE)


def render_macd_panel(df: pd.DataFrame, res: pd.DataFrame, mcB: Optional[Dict[str, Any]], post: Dict[str, Any]) -> None:
    if mcB is None or "mc_state" not in df:
        return
    M = mcB["M"]
    sec("MACD: regime fit, setups, chart and test")
    fav, why = mc_favored(post)
    p = post.get("posture")
    rec = int(st.session_state.get("sc_mc_recent", 3))
    reg_sub = (f"{post.get('src')}" + (f", entry mode {post['mode']}" if post.get("mode") else "")) if p else "no posture found"
    fav_txt = ", ".join(MC_SETUPS[k_] for k_ in fav) if p else "all setups"
    row1 = [kpi_html("Regime", p or "—", reg_sub, "info"),
            kpi_html("Favored MACD setups", len(fav) if p else "—", fav_txt or "none: exits only", "good" if fav else "warn"),
            kpi_html("Weekly tide up", int((df["mc_tide"] == "UP").sum()), f"of {len(df)} names: weekly MACD > 0, histogram rising"),
            kpi_html("Stretched (MACD-V > +150)", int(df["mc_ext"].fillna(False).sum()), "don't chase; trim or tighten", "warn"),
            kpi_html("Bearish divergence, 10d", int((df["mc_beardiv_age"].fillna(999) <= 10).sum()), "exit cue on holdings", "bad")]
    lgv = lg_verdicts()
    lgv_map = (lgv.get("verdicts") or {}) if lgv.get("setting") == M["setting"] else {}

    def _lg_tag(k_: str) -> str:
        v_ = lgv_map.get(f"macd:{k_}")
        return f" · ledger {v_['verdict']}" if v_ else ""

    def _tone(k_: str) -> str:
        v_ = (lgv_map.get(f"macd:{k_}") or {}).get("verdict")
        if v_ == "NEGATIVE":
            return "bad"
        return "good" if (p and k_ in fav) or v_ == "PROVEN" else ""

    row2 = [kpi_html(MC_SETUPS[k_], int((df[f"mc_{k_}_age"].fillna(999) <= rec).sum()),
                     f"within {rec} sessions" + (" · favored" if p and k_ in fav else "") + _lg_tag(k_), _tone(k_))
            for k_ in MC_SETUPS]
    kpi_row(row1)
    n_core = len(MC_SETUPS) - len(MC_ZLR)
    kpi_row(row2[:n_core])
    kpi_row(row2[n_core:] + [kpi_html("Zero-line pullbacks forming", int(df.get("mc_zlr_forming", pd.Series(False, index=df.index)).sum()),
                                      "MACD falling toward zero after a stretched run, weekly MACD > 0: fly-by watchlist")])
    note(why)
    if lgv_map:
        p_ = lgv.get("params") or {}
        note(f"Ledger verdicts from Stocks > Setup ledger ({lgv.get('universe', '')}, {lgv.get('asof', '')}; "
             f"{p_.get('tgt', '?')}R target, {p_.get('horizon', '?')}-session limit, {p_.get('mode', '?')} entry). "
             "PROVEN = beat same-date uptrend names with t >= 3, q <= 0.10 and a holdout that agrees.")
    elif lgv.get("verdicts"):
        note(f"The setup ledger was built with MACD {lgv.get('setting')}; rebuild it with {M['setting']} to see verdicts here.")
    lab = df["mc_setup"].fillna("").astype(str)
    have = [t for t in res.index if lab.get(t, "")]
    pool = (have + [t for t in res.index if t not in have]) if len(res) else list(lab[lab != ""].index)
    if pool:
        tk = st.selectbox("MACD chart", pool, key="sc_mc_pick",
                          format_func=lambda t: f"{t}: {lab.get(t, '')}" if lab.get(t, "") else t)
        r = df.loc[tk]
        md(f"<div class='note' style='color:var(--text)'>{_esc(mc_sentence(tk, r))}</div>")
        if tk in M["close"].columns and M["close"][tk].notna().sum() > 60:
            _mc_charts(M, tk)
    with st.expander("Test these MACD setups on this universe (event study)"):
        note("For each setup's first day (10-session cooldown), the return from the next open to the close 5, 10 and 21 "
             "sessions later, against every uptrend day (close above a rising 50-day) on the same names. The two "
             "'no filters' rows show what the bare crosses do; the bearish divergence row should come out below the "
             "baseline if it works as an exit cue. Returns overlap across names, so treat the t-stats as optimistic, "
             "and the universe is today's list (survivorship bias lifts every row, baseline included).")
        if st.button("Run the MACD event study", key="sc_mc_study"):
            st.session_state["mc_study"] = {"setting": M["setting"], "df": memo(
                ("mc_study", tuple(M["close"].columns), str(M["close"].index[-1]), M["setting"]), lambda: mc_event_study(M))}
        run_ = st.session_state.get("mc_study") or {}
        stdy = run_.get("df")
        if stdy is not None and len(stdy) and "mean" in stdy:
            if run_.get("setting") != M["setting"]:
                st.caption(f"These results are for {run_.get('setting')}; run it again for {M['setting']}.")
            P_ = st.column_config.NumberColumn
            lead = ["setup", "horizon", "events", "excess_vs_up", "t_vs_up", "hit", "hit_lo", "hit_hi", "mean", "median"]
            stdy = stdy[lead + [c_ for c_ in stdy.columns if c_ not in lead]]
            show_df(stdy, column_config={k_: P_(format="percent") for k_ in ("mean", "median", "hit", "hit_lo", "hit_hi",
                                                                             "base_all_mean", "base_up_mean", "base_up_hit",
                                                                             "excess_vs_up")} | {"t_vs_up": P_(format="%+.2f")})
            sd = stdy.dropna(subset=["excess_vs_up"]).copy()
            sd["horizon"] = sd["horizon"].astype(str) + "d"
            ch = alt.Chart(sd, title="Average return minus the uptrend baseline").mark_bar().encode(
                y=alt.Y("setup:N", title=None, sort=list(dict.fromkeys(sd["setup"])), axis=alt.Axis(labelLimit=260)),
                x=alt.X("excess_vs_up:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("horizon:N", scale=alt.Scale(domain=["5d", "10d", "21d"], range=[C_BLUE, C_ACCENT, C_GREEN]),
                                legend=alt.Legend(orient="top", title=None)),
                yOffset=alt.YOffset("horizon:N", sort=["5d", "10d", "21d"]),
                tooltip=["setup", "horizon", "events", alt.Tooltip("excess_vs_up:Q", format="+.2%"),
                         alt.Tooltip("t_vs_up:Q", format="+.2f")])
            show_chart(_alt(ch, 420))
    with st.expander("MACD guide: what it measures, the six setups, exits, and how to use this screen"):
        render_macd_guide()


MC_GUIDE = """
#### What MACD measures
**MACD line** = 12-day EMA − 26-day EMA. It is positive when the short-term average is above the long-term one, and
its size says how fast the trend is moving (a smoothed *velocity*). **Signal line** = 9-day EMA of the MACD line.
**Histogram** = MACD − signal: whether that speed is increasing or decreasing (*acceleration*). The histogram turns
first, the signal-line cross comes next, and the zero-line cross comes last.

Raw MACD is in price units, so a stock at 600 shows a reading 30 times bigger than a stock at 20 with the same trend. **MACD-V** (Spiroglou) divides by the 26-day
ATR and multiplies by 100, so one set of levels works for every name in the universe. That is why this screen filters
on MACD-V levels. Crosses and hooks use the classic histogram, which is what your charting platform shows.

| MACD-V state | Level | Read |
|---|---|---|
| Ranging | inside ±50 for 20+ sessions | no trend; crosses here whipsaw |
| Rebounding | −150 to +50, above signal | recovering from weakness |
| Rallying | +50 to +150, above signal | healthy trend: the place to be long |
| Risk (overbought) | above +150 | stretched; about 95% of readings sit inside ±150 |
| Retracing | above −50, below signal | a pullback inside an intact trend |
| Reversing | −150 to −50, below signal | the pullback has become a breakdown |
| Risk (oversold) | below −150 | capitulation; bounces are violent and unreliable |

#### How much to trust each signal
* **Signal-line cross on its own: weak.** Chong, Ng & Liew (2014) found 12/26/9 crosses had no predictive power
  in four of five major indexes over 1976–2002. Arthur Hill's S&P 100 test of the same cross, long and short, lost about 4% a year.
  It fires constantly in sideways markets. Use it only above zero and with the weekly trend up.
* **Zero-line cross: better.** It is a 12/26 EMA crossover, a plain trend-following rule. It was profitable after 1%
  costs in two of five indexes in the same study, and it was the best version in Hill's tests once a market filter
  (S&P 50-day above 200-day) and a stock filter (close above its 200-day) were added. It is late by design.
* **Histogram hook: earliest.** It is acceleration turning before the cross. Inside an uptrend it marks the end of a
  pullback. Against the trend it is noise, so the weekly tide decides whether a hook means anything.
* **Divergence: a warning, not a trigger.** Strong trends often show divergence for weeks while price keeps rising.
  Elder's stricter version (the histogram must cross zero between the two troughs, and you act on the first uptick)
  removes most of the false ones.
* **Zero-line reversals (fly-by): untested in print.** No published study tests Rabil's patterns. The idea, buying
  a short pullback inside an intact uptrend, leans on two well-documented effects (12-1 momentum, Jegadeesh &
  Titman 1993; one-month reversal, Jegadeesh 1990), but that is a rationale, not evidence. Treat the four variants as
  hypotheses until Stocks > Setup ledger scores them on the whole market.
* **The research use of MACD is different.** CTAs use volatility-normalized MACD over several time scales (8/24,
  16/48, 32/96) as a trend *strength* score (Baz et al. 2015), not as crossover signals. MACD-V in this screen is the same idea.

Bottom line: MACD is a timing tool, not a selection tool. Let RS, Stage 2 and the composite pick the name, and let
MACD pick the day and the stop.

#### The setups
| Setup | Fits | Rules (as coded) | Entry | Stop | Watch out for |
|---|---|---|---|---|---|
| **Pullback hook** (Elder Triple Screen; also Raschke's "Anti" idea) | BUY_DIP, NEUTRAL, TIGHT_MA | weekly MACD > 0 and weekly impulse not red; close > 50-day; MACD-V > −50 (retracing, not reversing); histogram below zero ticks up for the first time | buy stop just above the hook day's high. Elder trails it down to each new day's high while the weekly tide holds | under the pullback low (the low since the histogram went negative) | the weekly histogram turning down at the same time: then the pullback is the start of a correction |
| **Zero-line cross** | early BUY_RIP; Stage 1 → 2 | MACD crosses above zero; close > 200-day; weekly histogram rising | buy stop above the cross-day high | 10-day low. Hill exits when the PPO falls back below −1 | late entries after a vertical move; check the distance to the 50-day |
| **Bull cross above zero** | BUY_RIP, CONTINUATION | MACD crosses its signal while above zero; weekly MACD > 0; MACD-V < +150 | buy stop above the cross-day high | 10-day low | crosses inside the ±50 band (ranging) |
| **Rallying thrust** | BUY_RIP; breakouts, EPs, 8-week pivots | MACD-V crosses above +50 while above its signal; weekly MACD > 0; MACD-V ≤ +150 | on the breakout day or a buy stop above its high | 10-day low or the pivot low | Spiroglou: crosses outside ±50 carry more conviction; above +150 the odds flip to mean reversion |
| **Impulse value buy** (Elder) | BUY_DIP | weekly impulse green; daily impulse flips from red to blue or green; 3-day low touched the 13-day EMA; close ≥ 97% of the 26-day EMA | buy stop above the flip day's high | 10-day low (the pullback's low) | a red weekly impulse forbids the trade (Elder's censor) |
| **Bullish divergence** (Elder) | BUY_DIP; ANTICIPATION_ONLY as a watchlist | price makes a lower low; second histogram trough shallower; histogram above zero in between; troughs ≤ 60 sessions apart, the first at least 0.1 ATR deep (so a steady trend's wiggles don't count); fires on the first uptick | buy stop above the uptick day's high | just under the new low (tight and well defined) | in a Stage 4 downtrend most fail. Prefer names holding the 200-day or basing in Stage 1; small size |
| **Fly-by** (Rabil's zero-line reversal) | BUY_RIP, BUY_DIP, TIGHT_MA, ANTICIPATION_ONLY | MACD-V reached +50 or more in the last 40 sessions; MACD pulled back to 5-35% of that peak without touching zero; first uptick off the lowest point since the peak; weekly MACD > 0 | buy stop above the uptick day's high (Rabil triggers on the break of the pullback's trendline, or drops to an hourly chart) | under the pullback low, counted from the price high after the MACD peak (Rabil gives no stop rule) | a pullback that only goes to 60-70% of the peak is a shallow dip, not a zero-line test, and isn't counted |
| **Fly-by + ADX reset** | as above, plus NEUTRAL | a fly-by where ADX(14) fell to 25 or lower during the pullback | as above | as above | Rabil calls the low-ADX reset a strengthener, not a requirement; the ledger tests whether it adds anything |
| **Kiss and go** | BUY_DIP, TIGHT_MA | MACD comes back to zero (within 5% of the peak) and turns up | as above | as above | weaker than the fly-by in Rabil's ranking |
| **Slight overrun** | BUY_DIP | MACD line dips under zero (to -30% of the peak) while the signal line stays above zero, then turns up | as above | as above | if the signal line also goes under zero it isn't counted: Rabil says that takes longer to repair |

Every plan line on the chart follows this table: trigger = the signal day's high, stop = the pullback low or the
10-day low, risk % between them. If price has already traded through the trigger, the plan says so. Don't chase a
stale trigger; wait for the next hook.

#### Zero-line reversals and the fly-by (Joe Rabil)
Rabil reads MACD as an **oscillator**: after a strong run it is "stretched away from the zero line", and the
pullback works off that overbought reading. The **zero-line reversal** is MACD turning back up near zero while the
trend holds. His three versions, strongest first: the **fly-by** ("you come down and you get close to it but you
don't actually reach it"), **kiss and go** (touches zero), and a **slight overrun** of the MACD line only. He wants
**ADX back to about 25 and under both DI lines** during the pullback, and he always checks the **higher time
frame** first. It complements the other setups: they key on crosses and histogram hooks, while this one keys on how
far the MACD line itself has come back, so it catches pullbacks that never produce a signal-line cross. The lab
codes the fly-by on daily bars with weekly MACD > 0 as the higher-time-frame check; "Zero-line pullbacks forming"
lists names on the way down to a possible fly-by.

#### Exits and risk flags (for anything you hold)
* **MACD-V above +150:** stretched. Don't add; trim into strength or tighten the stop to the 10-day low.
* **Bearish divergence:** a new price high on a weaker histogram. Tighten or take partial profits. In a Stage 2
  leader it is not a short signal.
* **Daily impulse red:** Elder's censor. No new longs or adds until it turns blue.
* **Weekly tide down** (weekly MACD < 0 and weekly histogram falling): no new swing longs. Open trades get tighter stops.
* **Histogram back below zero after an entry** is normal in a pullback. The stop decides, not the histogram.

#### Settings
**12/26/9** is the default everyone sees; the numbers date from the six-day trading week (two weeks, a month, a
week and a half). **8/17/9** is Appel's faster setting for buys; he used the slower 12/25(26)/9 for sells. **3/10/16
(SMA)** is Linda Raschke's 3/10 oscillator, also on the LBR desk: fastest, for timing pullbacks in fast names. MACD-V's
±50/±150 levels were calibrated on 12/26/9, so read them loosely on the other settings.

#### A routine for this screen
1. Read the **Regime** chip above: it names the setups the War Room posture (or the climate suggestion) favors. In
   AVOID or CASH there are none, and MACD is for exits.
2. Start from a **MACD preset**, or set *MACD strategy* to *Setups today's regime favors*.
3. Keep your selection filters on (peer RS ≥ 70, RS-line high, 8-week pocket, LaunchPad, no 200-day overhead). MACD
   only times the entry.
4. Open each name's chart. Confirm the weekly tide, then read the plan line (trigger, stop, risk %). Pass when the
   risk is wider than about one ADR or your per-trade limit.
5. Before relying on a setup, run the **event study** on your universe and keep the setups that beat the uptrend
   baseline at your holding period. Re-run it each quarter.
6. Size in Kelly or the Grader. A tight hook with a 3–5% stop suits shares or a call debit spread. A divergence
   with a wide stop suits a small defined-risk options position.

#### Sources
[Wikipedia: MACD (history, 6-day week, velocity/acceleration)](https://en.wikipedia.org/wiki/MACD) ·
[Macroption: MACD histogram (Aspray, 1986)](https://macroption.com/macd-histogram) ·
[MoneyShow: Appel's 8-17-9 buy and 12-25-9 sell settings](https://moneyshow.com/articles/daytraders-18978) ·
[StockCharts ChartSchool: MACD-V and its lifecycle](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/macd-v) ·
[LuxAlgo: Elder Impulse System](https://www.luxalgo.com/library/concept/elder-impulse-system.md) ·
[Optuma forum: Elder's histogram divergence rules](https://forum.optuma.com/t/about-macd-histogram-divergence/2950) ·
[RoboForex: Triple Screen and the trailing buy stop](https://roboforex.com/blog/education/triple-screen-trading-system-how-to/) ·
[Financial Wisdom TV: Elder's value zone (13 and 26 EMA)](https://www.financialwisdomtv.com/post/dr-alexander-elder) ·
[Chong, Ng & Liew (2014), Revisiting the Performance of MACD and RSI Oscillators](https://mpra.ub.uni-muenchen.de/54149/) ·
[Arthur Hill (2017), testing signal-line and centerline crosses on the PPO](https://articles.stockcharts.com/article/articles-arthurhill-2017-03-systemtrader---testing-filters-for-signal-line-and-centerline-crosses-using-the-ppo-macd/) ·
[Tan, Roberts & Zohren (2023) on the Baz et al. (2015) MACD trend signal](https://arxiv.org/abs/2302.10175) ·
[Joe Rabil, StockCharts TV (2024), Mastering MACD: The Fly-By Pattern](https://articles.stockcharts.com/article/articles-stocktalk-2024-02-mastering-macd-the-flyby-patte-638/)
"""


def lg_verdicts() -> Dict[str, Any]:
    v = st.session_state.get("ledger_verdicts")
    if v:
        return v
    v = disk_json(LG_VERDICT_FILE, {}) or {}
    if v:
        st.session_state["ledger_verdicts"] = v
    return v
