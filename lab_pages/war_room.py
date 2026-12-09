"""War Room tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    BRIEF_COND_COLOR, BRIEF_SIZE, CAT_ORDER, C_ACCENT, LG_SETUPS, LK_CAP_LOOKUPS, LK_DEFAULTS, LK_MIN_FRESH,
    NAR_RISK_OFF, PK_MIN_N, POS_ACTIONS, PV_DEFAULTS, PlanError, REGIME_COLOR, SU_MIN_ADR, _kpi_txt, _n, aw_block,
    brief_phase, brief_snapshot, build_brief, et_today, hero_html, kpi_html, kpi_row, last_completed_session,
    lg_demo_market, lg_state_params, lk_apply_caps, lk_caps, lk_demo_snapshot, lk_ep_gap, lk_features, lk_live,
    lk_scan, lk_whole_panel, load_book, market_condition, mc_favored, mc_posture, md, memo, note, panel_from_bars,
    pct, pick_hits, pk_build, pk_name_rows, pk_paths, pos_book_rows, pos_status, pv_fetcher, pv_run, sec,
    session_phase, session_volume_frac, show_df, sim_brief_pack, sim_plan_of, sim_trade_rules, snap_asof,
    su_candidates, su_frame, su_rank, tl_metrics, warnbox,
)


# ═══════════════════════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════════════════════


def wr_build_brief_pack(cfg, ab, bars, bench_bars, clim, stack, hits, refuse) -> Dict[str, Any]:
    """Populate `brief_top` the same way Brief → Setups does, without the Setups UI."""
    ss = st.session_state
    uni = cfg.get("uni")
    if ab is None or uni is None or "SPY" not in (bench_bars or {}):
        return {"ok": False, "msg": "Need universe panel and SPY for Brief pack."}
    today, phase = et_today(), brief_phase()
    chip = str(clim["h"]["sticky"]) if clim else ""
    unwind = bool((ss.get("nar_last") or {}).get("unwind"))
    spy = bench_bars["SPY"]["close"]
    P = ab["P"]
    key = cfg["key"] if cfg.get("source") == "massive" else None
    snap = None
    if key and phase in ("pre-market", "intraday", "after the close"):
        try:
            snap, _ = brief_snapshot(key, force=False)
        except Exception:
            snap = None
    bars_today = pd.Timestamp(P["close"].index[-1]) >= pd.Timestamp(today)
    live_snap = snap if (phase in ("pre-market", "intraday") or (phase == "after the close" and not bars_today)) else None
    snap_t = snap_asof(snap) if snap else None
    vol_frac = session_volume_frac(snap_t) if (snap_t and phase == "intraday") else 1.0
    B = build_brief(P, uni, spy, live_snap, phase, False, today, chip, unwind, vol_frac or 1.0)
    F = su_frame(uni, ab, bars, bench_bars.get("SPY"), stack, hits, refuse, None, None, B.get("D"))
    post = mc_posture(clim)
    favored, _ = mc_favored(post)
    S = su_candidates(F, favored, SU_MIN_ADR)
    Rk = su_rank(S, F) if len(S) else pd.DataFrame()
    bar_date = str(F["bar_date"].iloc[0]) if len(F) else ""
    pack = sim_brief_pack(Rk, S, bar_date)
    ss["brief_top"] = pack
    return {"ok": True, "msg": f"Brief pack: {len(pack.get('rows') or [])} names (as of {bar_date or 'n/a'}).",
            "n": len(pack.get("rows") or []), "panel": "list"}


def wr_build_luk_premarket(cfg, ab, bars, bench_bars, whole: bool = False, n: int = 10) -> Dict[str, Any]:
    """Premarket top-n into `wr_luk_top` (scanner guts only)."""
    ss = st.session_state
    uni = cfg.get("uni")
    today, phase = et_today(), brief_phase()
    src = cfg.get("source")
    key = cfg["key"] if src == "massive" else None
    prm = dict(LK_DEFAULTS)
    panel = "list"
    P = None
    if whole and src == "massive" and key:
        try:
            P = memo(("lk_whole", last_completed_session().isoformat()), lambda: lk_whole_panel(key, None), capacity=4)
            panel = "whole market" if P is not None else "list"
        except Exception:
            P = None
    elif whole and src == "demo":
        try:
            P = memo(("lk_demo_whole",), lambda: lg_demo_market(bars)["P"], capacity=2)
            panel = "whole market (demo)" if P is not None else "list"
        except Exception:
            P = None
    if P is None:
        P = ab["P"] if ab is not None else (panel_from_bars(bars) if bars and len(bars) >= 10 else None)
        panel = "list"
    if P is None or not len(P.get("close", pd.DataFrame()).columns):
        return {"ok": False, "msg": "No bars for Luk Premarket.", "panel": panel}
    if "open" not in P:
        P = {**P, "open": P["close"]}
    snap, mode = None, "last session"
    if src == "demo":
        snap = memo(("lk_demo_snap", today.isoformat(), id(P["close"])), lambda: lk_demo_snapshot(P, today), capacity=4)
        mode = "pre-market"
    elif key and phase in ("pre-market", "intraday", "after the close"):
        try:
            snap, _ = brief_snapshot(key, force=False)
        except Exception:
            snap = None
    Lv = lk_live(snap, today) if snap else None
    if src != "demo" and Lv is not None and len(Lv):
        if phase == "pre-market" and int(Lv["fresh"].sum()) >= LK_MIN_FRESH:
            mode = "pre-market"
        elif phase in ("intraday", "after the close") and Lv["open_live"].notna().sum() >= LK_MIN_FRESH:
            mode = "session"
    if mode == "last session":
        F = lk_features(P, today, live=False, drop_last=True)
        Cl, Ol = P["close"], P["open"]
        if len(F):
            F = F.copy()
            F["next_open"] = Ol.iloc[-1].reindex(F.index)
            F["next_close"] = Cl.iloc[-1].reindex(F.index)
            F["next_date"] = Cl.index[-1]
    else:
        F = lk_features(P, today, live=True)
    rows, _ = lk_scan(F, Lv, "premarket", prm, mode, ascending=False)
    n_check = min(len(rows), max(LK_CAP_LOOKUPS, n + 10))
    caps = lk_caps(list(rows.index[:n_check]), uni, src, key) if len(rows) else {}
    capped = lk_apply_caps(rows, caps, prm["mcap"], n_check) if len(rows) else rows
    show = capped.head(n) if len(capped) else capped
    info = uni.set_index("ticker") if (uni is not None and "ticker" in uni) else pd.DataFrame()
    luk_rows = []
    if len(show):
        show = show.copy()
        show["ep_gap"] = lk_ep_gap(show["move"]).to_numpy() if "move" in show else ""
        show = show.reset_index().rename(columns={"index": "ticker"})
        for _, rr in show.iterrows():
            t = str(rr.get("ticker") or "")
            luk_rows.append({"ticker": t, "move": _n(rr.get("move"), np.nan),
                             "ep_gap": str(rr.get("ep_gap") or ""), "on_list": bool(t in info.index) if len(info) else False,
                             "status": "", "last": _n(rr.get("last", rr.get("next_open")), np.nan),
                             "kind": "premarket"})
    pack = {"asof": str(today), "kind": "premarket", "mode": mode, "rows": luk_rows, "saved": time.time(),
            "panel": panel, "whole": bool(whole and panel.startswith("whole"))}
    ss["wr_luk_top"] = pack
    return {"ok": True, "msg": f"Luk Premarket: {len(luk_rows)} names ({panel}, {mode}).",
            "n": len(luk_rows), "panel": panel}


def wr_build_plinko(cfg, ab) -> Dict[str, Any]:
    if ab is None:
        return {"ok": False, "msg": "Load a universe before building Plinko."}
    with st.spinner("Building Process plinko for the hub…"):
        rec = pk_build(cfg, ab, st.session_state)
        H = rec["H"]
        rec["paths_all"] = pk_paths(H["D"], min_n=1, min_dates=1)
        rec.setdefault("paths_by_n", {})[PK_MIN_N] = pk_paths(H["D"], min_n=PK_MIN_N)
    return {"ok": True, "msg": f"Plinko built on the loaded list ({ab['P']['close'].shape[1]} names).",
            "panel": "list"}


def wr_build_pv_pick(cfg, ab, pick: str) -> Dict[str, Any]:
    """Run (or refresh) the 30m study for one pick into `_pv_res`."""
    ss = st.session_state
    if ab is None or not pick:
        return {"ok": False, "msg": "Pick a name first (band B) to check 30m."}
    for k_, v_ in PV_DEFAULTS.items():
        ss.setdefault(k_, v_)
    src_ok = cfg.get("source") == "demo" or (cfg.get("source") == "massive" and cfg.get("key"))
    if not src_ok:
        return {"ok": False, "msg": "30m needs Massive or demo (Yahoo lacks long 30m history)."}
    plan = sim_plan_of(ss)
    prm = {"pp_band": ss["pvx_pp_band"], "pp_look": ss["pvx_pp_look"], "e8_lo": ss["pvx_e8_lo"], "e8_hi": ss["pvx_e8_hi"],
           "streak": ss["pvx_streak"], "pp30_n": ss["pvx_pp30_n"], "fh_rvol": ss["pvx_fh_rvol"], "min_risk": ss["pvx_min_risk"],
           "max_risk_atr": ss["pvx_max_risk_atr"], "cd": ss["pvx_cd"],
           "base_step": ss.get("pvx_base_step", PV_DEFAULTS.get("pvx_base_step", 5)),
           "cost": ss["pvx_cost"], "hold": ss["pvx_hold"]}
    P = ab["P"]
    n_d = int(ss.get("pvx_years", 2)) * 252
    Pw = {k: P[k].iloc[-(n_d + 120):] for k in ("open", "high", "low", "close", "volume") if k in P}
    start = Pw["close"].index[-n_d].date() if len(Pw["close"]) > n_d else Pw["close"].index[0].date()
    fetch = pv_fetcher(cfg, Pw, start)
    if fetch is None:
        return {"ok": False, "msg": "No 30m fetcher for this source."}
    prog = st.progress(0.0, text=f"30m for {pick}")
    try:
        res = pv_run(Pw, fetch, prm, plan, names=[pick], progress=prog, workers=2)
    except PlanError as e:
        prog.empty()
        return {"ok": False, "msg": f"Massive refused 30m bars ({e})."}
    except Exception as e:
        prog.empty()
        return {"ok": False, "msg": f"30m failed: {type(e).__name__}: {e}"}
    T = res.get("trades")
    if T is not None and len(T):
        T = T[T["date"] >= pd.Timestamp(start)] if "date" in T.columns else T
        res["trades"] = T
    sig = (ab["asof"], len(P["close"].columns), int(ss.get("pvx_years", 2)), repr(sorted(prm.items())),
           repr(sorted(plan.items())), cfg.get("source"), f"hub:{pick}")
    old = ss.get("_pv_res")
    if old and len(old.get("trades", [])) and res.get("trades") is not None and len(res["trades"]):
        keep = old["trades"]
        if "ticker" in keep.columns:
            keep = keep[keep["ticker"] != pick]
        merged = pd.concat([keep, res["trades"]], ignore_index=True)
        ss["_pv_res"] = {**old, "sig": sig, "start": start, "trades": merged, "hub_pick": pick}
    else:
        ss["_pv_res"] = {"sig": sig, "start": start, "hub_pick": pick, **res}
    n_tr = len(ss["_pv_res"].get("trades", []))
    return {"ok": True, "msg": f"30m updated for {pick} ({n_tr} trades in cache).", "panel": "list"}


def wr_seat_verb(pk_row: Optional[pd.Series], aw_failed: bool, bottom: bool) -> Tuple[str, str]:
    """Traffic-light seat verb: HOLD / WATCH / CUT / NO SEAT (Positions/Brief tone)."""
    if pk_row is None:
        return "NO SEAT", "bad"
    route = str(pk_row.get("route") or "")
    if "not in the funnel" in route:
        return "NO SEAT", "bad"
    if aw_failed or bottom:
        return "CUT", "bad"
    er = _n(pk_row.get("er"), np.nan)
    rank = str(pk_row.get("rank") or "")
    if rank.startswith("too thin") or (np.isfinite(er) and abs(er) < 0.15):
        return "WATCH", "warn"
    if np.isfinite(er) and er > 0:
        return "HOLD", "good"
    if np.isfinite(er) and er < 0:
        return "CUT", "bad"
    return "WATCH", "warn"


def wr_plan_verb(plan: Optional[Dict], luk_hit: Optional[Dict], mc_risk: str, seat_verb: str) -> Tuple[str, str]:
    """Plan verb aligned with seat + tape (HOLD / TRIM / CUT / WATCH / NO SEAT)."""
    if seat_verb == "NO SEAT":
        return "NO SEAT", "bad"
    if seat_verb == "CUT":
        return "CUT", "bad"
    if mc_risk == "High":
        return "WATCH", "warn"
    if luk_hit and luk_hit.get("kind") == "fade":
        return "WATCH", "warn"
    if plan and np.isfinite(_n(plan.get("trigger"), np.nan)) and np.isfinite(_n(plan.get("stop"), np.nan)):
        if mc_risk == "Medium" or seat_verb == "WATCH":
            return "TRIM", "warn"          # half size / caution — same tone as Positions TRIM
        return "HOLD", "good"
    if plan:
        return "WATCH", "warn"
    return "WATCH", "warn"


def wr_rank_bottom_decile(rank_txt: str, n_paths: int) -> bool:
    """True when plinko rank is in the worst 10% of ranked paths."""
    s = str(rank_txt or "")
    if "of" not in s or s.startswith("too thin"):
        return False
    try:
        left, right = s.split("of", 1)
        r, n = int(left.strip()), int(right.strip().split()[0])
        if n <= 0:
            return False
        return r > max(1, int(0.9 * n))
    except Exception:
        return False


def wr_clean(v: Any, fallback: str = "") -> str:
    """Scalar display text; blanks out None / NaN / 'None' / 'nan' so they never become chips."""
    return _kpi_txt(v, fallback)


def wr_seat_avwap_30m(pick: str, ab, ss) -> Tuple[bool, List[str]]:
    """Build short AVWAP + 30m fact lines for the hub. Returns (aw_failed, lines). No raw row dumps."""
    lines: List[str] = []
    aw_failed = False
    if ab is None:
        return False, ["AVWAP/30m: load the universe (need bars)."]
    try:
        snap = aw_block(ab)["snap"]
        if pick not in snap.index:
            lines.append(f"AVWAP: {pick} not in the snapshot (outside the loaded list?).")
        else:
            row = snap.loc[pick]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            st_ = wr_clean(row.get("vw_state"), "")
            setup = wr_clean(row.get("vw_setup"), "")
            trig = _n(row.get("vw_trigger"), np.nan)
            stop = _n(row.get("vw_stop"), np.nan)
            pos_hi = _n(row.get("vw_pos_hi"), np.nan)
            try:
                aw_failed = bool(row.get("vw_failed", False))
            except Exception:
                aw_failed = False
            bits = []
            if st_:
                bits.append(st_)
            if setup:
                bits.append(setup)
            if np.isfinite(pos_hi):
                bits.append(f"vs high-line {pos_hi:+.1f}%")
            if np.isfinite(trig) and np.isfinite(stop):
                bits.append(f"buy {trig:.2f} / stop {stop:.2f}")
            if aw_failed:
                bits.append("FAILED")
            if bits:
                lines.append("AVWAP · " + " · ".join(bits))
            else:
                lines.append("AVWAP: no state yet for this name (need more history).")
    except Exception as e:
        lines.append(f"AVWAP skipped: {type(e).__name__}: {e}")
    pv = ss.get("_pv_res")
    T = (pv or {}).get("trades")
    if pv is None or T is None or not len(T):
        lines.append("30m: press Check 30m for pick (or Stocks → 30-min pivots).")
        return aw_failed, lines
    sub = T[T["ticker"] == pick] if "ticker" in T.columns else T.iloc[0:0]
    if not len(sub):
        lines.append(f"30m: no trades for {pick} — press Check 30m for pick.")
        return aw_failed, lines
    last = sub.sort_values("date").iloc[-1] if "date" in sub.columns else sub.iloc[-1]

    def _cell(key: str) -> str:
        if not hasattr(last, "index") or key not in last.index:
            return ""
        return wr_clean(last.get(key), "")

    trig_s, verd = _cell("trigger"), _cell("verdict") or _cell("edge")
    bits = []
    if trig_s:
        bits.append(f"trigger {trig_s}")
    if verd:
        bits.append(verd)
    r_ = _n(last.get("r"), np.nan) if hasattr(last, "get") else np.nan
    if np.isfinite(r_):
        bits.append(f"R {r_:+.2f}")
    if bits:
        lines.append("30m · " + " · ".join(bits) + f" · {len(sub)} trades")
    else:
        lines.append(f"30m: {len(sub)} trades logged, no trigger/verdict fields to show.")
    return aw_failed, lines


def render_command(cfg, clim, mand, ab, stack, hits, refuse, bars=None, bench_bars=None, imk=None) -> None:
    """War Room morning hub: gate → names → seat → plan → book (Phase 2–3 build buttons + decision quality)."""
    ss = st.session_state
    bars = bars or {}
    bench_bars = bench_bars or {}
    uni = cfg.get("uni")
    phase = session_phase()
    n_list = int(ab["P"]["close"].shape[1]) if ab is not None else 0
    surv = f"Survivorship: hub reads your loaded list ({n_list} names)" if n_list else "Survivorship: no list loaded yet"
    note(f"War Room · {phase} · {surv}. Deep tabs stay for the full read.")

    # ── BUILD / REFRESH (Phase 2) ───────────────────────────────────────────
    sec("Build / refresh (same caches as Brief · Luk · Plinko · 30m)")
    whole = st.toggle("Luk Premarket: whole US market", value=False, key="wr_luk_whole",
                      help="Off = your list only (faster). On = Massive/demo whole-market panel when available.")
    b1, b2, b3, b4 = st.columns(4)
    go_brief = b1.button("Refresh Brief pack", key="wr_go_brief", help="Writes brief_top like Brief → Setups.")
    go_luk = b2.button("Refresh Luk Premarket", key="wr_go_luk", help="Top-10 Premarket into wr_luk_top.")
    go_pk = b3.button("Build Plinko", key="wr_go_pk", type="primary", help="Writes _pk like Stocks → Process plinko.")
    go_pv = b4.button("Check 30m for pick", key="wr_go_pv", help="Runs 30m for the selected name into _pv_res.")
    msgs = []
    if go_brief:
        with st.spinner("Brief Setups pack…"):
            msgs.append(wr_build_brief_pack(cfg, ab, bars, bench_bars, clim, stack, hits, refuse))
    if go_luk:
        with st.spinner("Luk Premarket top-10…"):
            msgs.append(wr_build_luk_premarket(cfg, ab, bars, bench_bars, whole=whole, n=10))
    if go_pk:
        msgs.append(wr_build_plinko(cfg, ab))
    if go_pv:
        msgs.append(wr_build_pv_pick(cfg, ab, ss.get("today_pick") or ""))
    for m in msgs:
        (note if m.get("ok") else warnbox)(m.get("msg", ""))

    # ── A · MARKET GATE (tight rail) ────────────────────────────────────────
    sec("A · Market gate")
    chip = str(clim["h"]["sticky"]) if clim else ""
    unwind = bool((ss.get("nar_last") or {}).get("unwind"))
    mc = None
    if ab is not None and "SPY" in bench_bars:
        try:
            mc = market_condition(bench_bars["SPY"]["close"], ab["P"]["close"], ab["P"]["volume"], chip=chip, unwind=unwind)
        except Exception as e:
            note(f"Market condition skipped: {type(e).__name__}: {e}")
    imk_row = (imk or {}).get("row") if imk else None
    conf = str(imk_row.get("imk_confirm") or "n/a") if imk_row is not None else ""
    cr = ss.get("credit_state")
    dip = mand["dip"] if mand else ""
    why_bits = []
    if mc:
        why_bits.append(f"Risk {mc['risk']} because " + "; ".join(mc["why"][:2]))
    if conf:
        why_bits.append(f"Intermarket {conf}")
    if cr:
        why_bits.append(f"credit {cr['state']}")
    if dip:
        why_bits.append(f"dip {dip}")
    if clim:
        why_bits.append(f"climate {chip}")
    why_sentence = ("; ".join(why_bits) + ".") if why_bits else "Gate inputs incomplete — open Market deep tabs."
    if mc:
        md(hero_html(mc["cond"], BRIEF_COND_COLOR.get(mc["cond"], C_ACCENT),
                     f"Risk {mc['risk'].upper()} · {BRIEF_SIZE[mc['risk']]}", why_sentence))
    elif clim:
        md(hero_html(chip, REGIME_COLOR.get(chip, C_ACCENT),
                     f"Climate day {int(clim['h']['age'])}, after {clim['h']['prev']}", why_sentence))
    else:
        warnbox("No climate / condition yet — see Market → Climate.")

    gate = []
    if mc:
        gate.append(kpi_html("Condition · risk", f"{mc['cond']} / {mc['risk'].upper()}",
                             f"T2108 {mc['t2108']:.0f}%" + (f" · 4% 10d {mc['rat10']:.2f}x" if np.isfinite(mc['rat10']) else ""),
                             {"STRONG": "good", "PULLBACK": "warn", "CHOPPY": "", "BOUNCING": "warn", "WEAK": "bad"}.get(mc["cond"], "")))
    if imk_row is not None:
        gate.append(kpi_html("Intermarket", conf, f"flow {imk_row.get('imk_flow') or 'n/a'}; Dow {imk_row.get('imk_dow') or 'n/a'}",
                             "good" if conf == "CONFIRMED" else ("bad" if conf in ("NARROW", "BROAD WEAKNESS") else "warn")))
    if cr:
        gate.append(kpi_html("Credit", cr["state"], cr.get("source") or "",
                             "bad" if cr["state"] == "STRESS" else ("warn" if cr["state"] in ("DIVERGENCE", "WIDENING") else "good")))
    elif mand:
        gate.append(kpi_html("Buy the dip", mand["dip"], mand["dip_why"],
                             "good" if mand["dip"] == "ALLOWED" else ("warn" if mand["dip"] == "MAYBE" else "bad")))
    if mand and cr:
        gate.append(kpi_html("Buy the dip", mand["dip"], mand["dip_why"],
                             "good" if mand["dip"] == "ALLOWED" else ("warn" if mand["dip"] == "MAYBE" else "bad")))
    if gate:
        kpi_row(gate[:4])
    with st.expander("More tape (climate age, narrative, style, gamma)"):
        extra = []
        if clim:
            extra.append(kpi_html("Climate", chip, f"day {int(clim['h']['age'])}, after {clim['h']['prev']}",
                                  "bad" if chip == "CRISIS" else ("warn" if chip in ("WOI", "INFLATION") else "good")))
        if mand:
            L = mand["last"]
            extra.append(kpi_html("SPY cluster", L["cluster"], f"day {L['age']}", "bad" if L["cluster"] == "ACTIVE" else "good"))
        nl = ss.get("nar_last")
        if nl:
            extra.append(kpi_html("Narrative", nl["tag"], f"RORO {nl['roro']:+.1f}" + ("; YEN UNWIND" if nl["unwind"] else ""),
                                  "bad" if nl["tag"] in NAR_RISK_OFF or nl["unwind"] else ""))
        il = ss.get("ilm_last")
        if il and il.get("tape"):
            extra.append(kpi_html("Style tape", il["tape"].replace(" STYLES", ""), str(il.get("confirm") or ""),
                                  "good" if il["tape"] == "RISK-ON STYLES" else ("bad" if il["tape"] == "DEFENSIVE STYLES" else "")))
        dp = (ss.get("dp_last") or {}).get("SPY")
        if dp:
            extra.append(kpi_html("SPY gamma", dp["regime"], "dealer strip",
                                  "good" if dp["regime"] == "POSITIVE" else "bad"))
        if extra:
            kpi_row(extra)
        else:
            note("Optional pills fill after Market / Options pages that write them (credit, gamma).")
    st.info("Open in **Market → Climate / Intermarket / Mandelbrot** · **Brief → Today's brief**.")

    # ── B · NAMES IN PLAY ───────────────────────────────────────────────────
    sec("B · Names in play")
    # Auto-fill Luk top-10 on hub if empty and we have bars (cheap list scan); whole-market only on button/toggle refresh
    luk = ss.get("wr_luk_top") or {}
    if (not luk.get("rows")) and ab is not None and not ss.get("_wr_luk_autoload_tried"):
        ss["_wr_luk_autoload_tried"] = True
        try:
            wr_build_luk_premarket(cfg, ab, bars, bench_bars, whole=False, n=10)
            luk = ss.get("wr_luk_top") or {}
        except Exception as e:
            note(f"Luk autoload skipped: {type(e).__name__}: {e}")
    pack = ss.get("brief_top") or {}
    brief_rows = list(pack.get("rows") or [])
    luk_rows = list(luk.get("rows") or [])
    luk_panel = str(luk.get("panel") or ("list" if luk_rows else "n/a"))
    st.caption(f"Brief pack: {'loaded list' if brief_rows else 'empty'} · Luk Premarket: {luk_panel}"
               + (" · whole-market panel" if luk.get("whole") else " · list panel"))
    filt = st.radio("Show", ["Both", "Brief", "Luk"], horizontal=True, key="wr_name_src",
                    help="Merged Luk Premarket + Brief Setups. Use Build / refresh above if a side is empty.")
    merged, seen = [], set()
    if filt in ("Both", "Brief"):
        for r in brief_rows:
            t = str(r.get("ticker") or "")
            if not t or t in seen:
                continue
            seen.add(t)
            merged.append({"ticker": t, "src": "Brief", "tier": str(r.get("tier") or ""),
                           "signal": str(r.get("signal") or r.get("family") or ""),
                           "status": str(r.get("status") or ""), "rank": _n(r.get("rank"), np.nan),
                           "move": np.nan, "ep_gap": "", "trigger": _n(r.get("trigger"), np.nan),
                           "stop": _n(r.get("stop"), np.nan)})
    if filt in ("Both", "Luk"):
        for r in luk_rows[:10] if filt == "Both" else luk_rows:
            t = str(r.get("ticker") or "")
            if not t:
                continue
            if t in seen:
                for m in merged:
                    if m["ticker"] == t:
                        m["src"] = "Both"
                        if not m.get("ep_gap") and r.get("ep_gap"):
                            m["ep_gap"] = str(r.get("ep_gap") or "")
                        if not np.isfinite(_n(m.get("move"), np.nan)) and np.isfinite(_n(r.get("move"), np.nan)):
                            m["move"] = _n(r.get("move"), np.nan)
                        break
                continue
            seen.add(t)
            merged.append({"ticker": t, "src": "Luk", "tier": str(r.get("kind") or luk.get("kind") or "premarket"),
                           "signal": str(r.get("status") or ""), "status": str(r.get("status") or ""),
                           "rank": np.nan, "move": _n(r.get("move"), np.nan), "ep_gap": str(r.get("ep_gap") or ""),
                           "trigger": _n(r.get("trigger"), np.nan), "stop": _n(r.get("stop"), np.nan)})
    if not brief_rows and filt in ("Both", "Brief"):
        note("Brief empty — press **Refresh Brief pack** (or open Brief → Setups).")
    if not luk_rows and filt in ("Both", "Luk"):
        note("Luk empty — press **Refresh Luk Premarket** (or open Brief → Luk).")
    board = pd.DataFrame(merged)
    pick_opts = list(board["ticker"]) if len(board) else []
    default_pick = ss.get("today_pick") if ss.get("today_pick") in pick_opts else (pick_opts[0] if pick_opts else "")
    c_pick, c_hint = st.columns([1.2, 3])
    pick = c_pick.selectbox("Selected name (drives Seat + Plan)", options=[""] + pick_opts,
                            index=([""] + pick_opts).index(default_pick) if default_pick in ([""] + pick_opts) else 0,
                            key="wr_pick_sel")
    if pick:
        ss["today_pick"] = pick
    else:
        ss.pop("today_pick", None)
    c_hint.caption("One name pins C–D. Luk table on the hub is Premarket top-10 (whole-market toggle above).")
    if len(board):
        view = board[["ticker", "src", "tier", "signal", "status", "rank", "move", "ep_gap", "trigger", "stop"]].copy()
        for c_ in ("signal", "status", "tier", "ep_gap", "src"):
            if c_ in view:
                view[c_] = view[c_].map(lambda x: wr_clean(x, "")).astype(str)
        # Leave numeric NaNs as blank cells (Streamlit's "None" chips are worse than empty)
        show_df(view, height=min(360, 40 + 32 * min(len(view), 18)),
                column_config={
                    "rank": st.column_config.NumberColumn(format="%.1f"),
                    "move": st.column_config.NumberColumn("move / gap", format="percent"),
                    "trigger": st.column_config.NumberColumn(format="%.2f"),
                    "stop": st.column_config.NumberColumn(format="%.2f"),
                    "ep_gap": st.column_config.TextColumn("EP / status")})
    else:
        note("No names in play yet for this filter.")
    st.info("Open in **Brief → Today's brief / Setups / Luk** for full cards. " + surv + ".")

    # ── C · SEAT ────────────────────────────────────────────────────────────
    sec("C · Seat")
    pick = ss.get("today_pick") or ""
    seat_verb, seat_tone = "NO SEAT", "bad"
    pk_row = None
    aw_failed = False
    bottom = False
    n_paths = 0
    if not pick:
        note("Pick a name in band B — or refresh Brief/Luk first.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**{pick}** · process seat · *list panel*")
            rec = ss.get("_pk")
            if not rec:
                note("Plinko missing — press **Build Plinko** above.")
            else:
                try:
                    H, S = rec["H"], rec["S"]
                    day = S["trend"].index[-1]
                    pbn = rec.setdefault("paths_by_n", {})
                    paths = pbn.get(PK_MIN_N)
                    if paths is None:
                        paths = pk_paths(H["D"], min_n=PK_MIN_N)
                        pbn[PK_MIN_N] = paths
                    n_paths = len(paths) if paths is not None else 0
                    if "paths_all" not in rec:
                        rec["paths_all"] = pk_paths(H["D"], min_n=1, min_dates=1)
                    NR = pk_name_rows(S, H, paths, day, [pick], paths_all=rec["paths_all"])
                    if len(NR):
                        pk_row = NR.iloc[0]
                        bottom = wr_rank_bottom_decile(str(pk_row.get("rank") or ""), n_paths)
                        er = _n(pk_row.get("er"), np.nan)
                        er_xs = _n(pk_row.get("er_xs"), np.nan)
                        tone = "good" if np.isfinite(er) and er > 0 else ("bad" if np.isfinite(er) and er < 0 else "")
                        kpi_row([kpi_html("Route", str(pk_row.get("rank") or "—"), str(pk_row.get("route") or "")[:90],
                                          "bad" if bottom else tone),
                                 kpi_html("E[R]", f"{er:+.2f}" if np.isfinite(er) else "n/a",
                                          f"xs {er_xs:+.2f}; {pk_row.get('state') or ''}" if np.isfinite(er_xs) else str(pk_row.get("state") or ""),
                                          "bad" if bottom else tone),
                                 kpi_html("Mix", f"{_n(pk_row.get('p_run'), np.nan):.0f}% run" if np.isfinite(_n(pk_row.get('p_run'), np.nan)) else "—",
                                          f"{_n(pk_row.get('p_cut'), np.nan):.0f}% cut · {int(_n(pk_row.get('trades'), 0))} trades"
                                          if np.isfinite(_n(pk_row.get("p_cut"), np.nan)) else f"{int(_n(pk_row.get('trades'), 0))} trades")])
                        if bottom:
                            warnbox(f"WORST-PATH: {pick} sits in the bottom decile of ranked plinko routes "
                                    f"({pk_row.get('rank')}). Prefer another name or size down.")
                    else:
                        note(f"{pick}: no plinko seat that session.")
                except Exception as e:
                    warnbox(f"Plinko seat: {type(e).__name__}: {e}")
            st.caption("Open in **Stocks → Process plinko**. Plinko history = today's loaded list (survivorship).")
        with c2:
            st.markdown(f"**{pick}** · AVWAP + 30m")
            aw_failed, aw_lines = wr_seat_avwap_30m(pick, ab, ss)
            # One short block only — never dump the AVWAP row (None/NaN cells become a chip wall in Streamlit)
            if not aw_lines:
                note("AVWAP/30m: nothing to show — press Check 30m for pick, or need bars.")
            else:
                for ln in aw_lines:
                    (warnbox if (aw_failed and ln.startswith("AVWAP")) else note)(ln)
            st.caption("Open in **Stocks → VWAP / 30-min pivots**.")
        seat_verb, seat_tone = wr_seat_verb(pk_row, aw_failed, bottom)
        kpi_row([kpi_html("Seat", seat_verb, f"{pick} · process + AVWAP", seat_tone)])

    # ── D · PLAN ────────────────────────────────────────────────────────────
    sec("D · Plan")
    pick = ss.get("today_pick") or ""
    nl = ss.get("nar_last")
    if not pick:
        note("Pick a name in band B for entry / stop / size.")
    else:
        plan = next((r for r in brief_rows if str(r.get("ticker")) == pick), None)
        luk_hit = next((r for r in luk_rows if str(r.get("ticker")) == pick), None)
        risk_lbl = (mc or {}).get("risk") or "Medium"
        plan_verb, plan_tone = wr_plan_verb(plan, luk_hit, risk_lbl, seat_verb)
        items = [kpi_html("Plan", plan_verb, "HOLD / TRIM / CUT / WATCH / NO SEAT", plan_tone)]
        if plan:
            trig, stop = _n(plan.get("trigger"), np.nan), _n(plan.get("stop"), np.nan)
            risk_pct = (trig - stop) / trig * 100 if np.isfinite(trig) and np.isfinite(stop) and trig > 0 else np.nan
            items += [kpi_html("Setup", str(plan.get("signal") or plan.get("family") or "—"),
                               f"{plan.get('tier') or ''} · {plan.get('status') or ''}", "info"),
                      kpi_html("Trigger", f"{trig:,.2f}" if np.isfinite(trig) else "n/a", "Brief Setups buy stop"),
                      kpi_html("Stop", f"{stop:,.2f}" if np.isfinite(stop) else "n/a",
                               f"risk {risk_pct:.1f}%" if np.isfinite(risk_pct) else "from the scan")]
        if luk_hit and luk_hit.get("kind") == "fade":
            trig, stop = _n(luk_hit.get("trigger"), np.nan), _n(luk_hit.get("stop"), np.nan)
            items.append(kpi_html("Fade short", f"{trig:,.2f}" if np.isfinite(trig) else "—",
                                  f"stop {stop:,.2f}" if np.isfinite(stop) else str(luk_hit.get("status") or ""), "warn"))
        items.append(kpi_html("Size hint", BRIEF_SIZE.get(risk_lbl, ""),
                              f"market risk {risk_lbl} · playbook stays external",
                              {"Low": "good", "Medium": "warn", "High": "bad"}.get(risk_lbl, "")))
        kpi_row(items)
        if not plan and not (luk_hit and luk_hit.get("kind") == "fade"):
            note(f"{pick}: no Brief plan cached — Refresh Brief pack, or use Luk/AVWAP levels.")
        cautions = []
        if bottom:
            cautions.append("Bottom-decile plinko route.")
        if mc and mc["risk"] == "High":
            cautions.append("Tape risk High: quarter size or cash.")
        if clim and str(clim["h"]["sticky"]) == "CRISIS":
            cautions.append("Climate CRISIS.")
        if nl and (nl.get("unwind") or nl.get("tag") in NAR_RISK_OFF):
            cautions.append(f"Narrative {nl.get('tag')}" + (" + yen unwind" if nl.get("unwind") else ""))
        if cautions:
            warnbox(" · ".join(cautions))
        st.info("Open in **Brief → Setups**. Playbook external. " + surv + ".")

    # ── E · OPEN BOOK ───────────────────────────────────────────────────────
    sec("E · Open book · To-do")
    book = load_book()
    rows0 = pos_book_rows(book)
    if ab is None:
        note("Load the universe to read open positions against the plan.")
    elif rows0.empty or not rows0["ticker"].isin(ab["P"]["close"].columns).any():
        note("No saved share positions in the loaded list. Open **Positions** to add rows.")
        st.info("Open in **Positions** for hold / trim / swap.")
    else:
        try:
            pos = rows0[rows0["ticker"].isin(ab["P"]["close"].columns)].copy()
            pl = sim_plan_of(ss)
            run = (ss.get("lg_res") or {}).get("runs", {}).get("list")
            prm_l = dict(run["prm"]) if run else lg_state_params()[2]
            rules = sim_trade_rules({**prm_l, "sim_plan": pl}, next(iter(LG_SETUPS)))
            tag = zlib.crc32(repr(("wr_todo", sorted(pl.items()))).encode())
            psig = zlib.crc32(pos.to_csv(index=False).encode())
            Sx = memo(("wr_pos", str(ab["asof"]), psig, tag), lambda: pos_status(ab["P"], pos, rules))
            good = Sx[Sx["action"] != "n/a"] if len(Sx) else Sx
            todo = good[good["action"] != "hold"] if len(good) else good
            holds = good[good["action"] == "hold"] if len(good) else good
            if len(todo):
                T = todo.assign(act=todo["actions"].map(lambda a_: " + ".join(POS_ACTIONS.get(x, x) for x in a_)))
                cols = [c for c in ("ticker", "act", "days", "open_r", "last", "stop_now", "plan_stop", "why") if c in T.columns]
                show_df(T[cols], height=min(320, 40 + 32 * len(T)),
                        column_config={"act": st.column_config.TextColumn("action", width="medium"),
                                       "open_r": st.column_config.NumberColumn(format="%+.2f"),
                                       "last": st.column_config.NumberColumn(format="%.2f"),
                                       "stop_now": st.column_config.NumberColumn(format="%.2f"),
                                       "plan_stop": st.column_config.NumberColumn(format="%.2f"),
                                       "why": st.column_config.TextColumn(width="large")})
            else:
                note("Nothing to do on open shares — plan says HOLD.")
            if len(holds):
                note("Holding: " + ", ".join(holds["ticker"].astype(str)))
            bad = Sx[Sx["action"] == "n/a"] if len(Sx) else Sx
            if len(bad):
                note("Not read: " + "; ".join(f"{r_['ticker']}: {r_['why']}" for _, r_ in bad.iterrows()))
        except Exception as e:
            warnbox(f"Open book: {type(e).__name__}: {e}")
        st.info("Open in **Positions** for continuation odds and hold-or-swap.")

    with st.expander("Alpha shortlist (composite · demoted)"):
        flow = ss.get("flow")
        items = []
        if ab is not None:
            try:
                tm = memo(("tl_cmd", str(ab["asof"]), ab["P"]["close"].shape[1]), lambda: tl_metrics(ab["P"]))
                items.append(kpi_html("LaunchPads", int(tm["lp_now"].sum()),
                                      f"full {int((tm['lp_type'] == 'full').sum())}, short {int((tm['lp_type'] == 'short').sum())}"))
            except Exception:
                pass
        br = ss.get("breadth_res")
        if br is not None and len(br.get("b", [])):
            bl = br["b"].iloc[-1]
            items.append(kpi_html("Breadth", f"{pct(bl['pct_above_50'])} > 50d", f"McClellan {_n(bl['mcclellan']):+.0f}",
                                  "good" if _n(bl["mcclellan"]) > 0 else "bad"))
        items.append(kpi_html("Flow tape", flow["regime"] if flow else "not run",
                              "unsigned" if flow and not flow.get("side_available") else ("run Flow tape" if not flow else "signed"),
                              "warn" if flow else ""))
        if items:
            kpi_row(items)
        if ab is None or stack is None:
            note("Load ≥10 names for the shortlist.")
        else:
            snap = ab["snap"]
            base = snap[["composite"] + [f"cat_{c}" for c in CAT_ORDER]].copy()
            base.index.name = "ticker"
            s = stack.set_index("ticker")[["status", "cluster", "ttt", "garp", "dip", "hv20", "r20"]]
            board2 = base.join(s, how="left")
            hp = pick_hits(hits, 21, 0.03, "UP")
            if not hp.empty:
                board2 = board2.join(hp[["p_hit", "p_term", "gbm_hit"]], how="left")
            board2 = board2[~board2.index.isin(refuse)].sort_values("composite", ascending=False).head(25).reset_index()
            show_df(board2, column_config={
                "composite": st.column_config.ProgressColumn("Composite pct", min_value=0, max_value=100, format="%.0f"),
                **{f"cat_{c}": st.column_config.NumberColumn(c, format="%.0f") for c in CAT_ORDER},
                "hv20": st.column_config.NumberColumn("HV20", format="percent"),
                "r20": st.column_config.NumberColumn("20d", format="percent"),
                "p_hit": st.column_config.NumberColumn("P touch +3% 21d", format="percent"),
                "p_term": st.column_config.NumberColumn("P close >= +3% 21d", format="percent"),
                "gbm_hit": st.column_config.NumberColumn("GBM touch", format="percent")})
