"""Grader tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import json
import math
import os
import zlib
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_PANEL, C_RED, C_TEXT, GR_WARROOM_DIR, HERE, PlanError,
    UNIVERSE_DAYS, _GW, _GZ, _alt, _clean_ticker, _esc, _n, _ncdf, chain_vol_read, extract_contract, fetch_chain,
    get_bars, gr_posture_from_climate, gr_warroom, hero_html, iv_rank, kpi_html, kpi_row, md, memo, note, pct, sec,
    session_phase, show_chart, show_df, vol_percentiles, warnbox,
)


# ═══════════════════════════════════════════════════════════════════════════
#  TRADE GRADER  (Python port of the War Room Trade Grader)
#  Grades one option trade before you place it: edge, entry, price and odds,
#  then a size and a plan for entry, hold and exit. The Regime view maps the
#  macro state (War Room posture x VIX level and term structure) to the option
#  structures that fit it. Sources: Sinclair & Mack, Retail Options Trading;
#  Moontower on verticals as odds and calendars; Johnson (VIX term structure);
#  Vasquez (IV term slope); Bollerslev, Tauchen & Zhou (variance premium);
#  Daniel & Moskowitz (momentum crashes); Hull & Sinclair (risk-reversal premium).
#  Black-Scholes with r = q = 0, as in the rest of the lab.
# ═══════════════════════════════════════════════════════════════════════════

GR_LOG = HERE / "data" / "grader_log.csv"


def _gnum(v) -> Optional[float]:
    """Float, or None for blank / NaN / junk (inputs come from widgets and CSV cells)."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(x) or math.isinf(x)) else x


def _gclamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _jr(x: float) -> int:
    """Round half up (JavaScript Math.round), so day counts match the artifact."""
    return int(math.floor(x + 0.5))


def _gninv(p: float) -> float:
    """Inverse standard normal CDF (Acklam)."""
    if p <= 0:
        return -math.inf
    if p >= 1:
        return math.inf
    a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239]
    b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1]
    c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
    d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p <= 1 - pl:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    q = math.sqrt(-2 * math.log(1 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)


def _gN(x):
    v = _ncdf(x)
    return float(v) if np.ndim(v) == 0 else v


def _gbs(S, K: float, T: float, vol: float, typ: str):
    """Black-Scholes, r = q = 0; S may be an array. typ 'C' or 'P'."""
    S = np.asarray(S, dtype=float)
    if T <= 1e-9 or vol <= 0:
        out = np.maximum(S - K, 0.0) if typ == "C" else np.maximum(K - S, 0.0)
    else:
        sd = vol * math.sqrt(T)
        d1 = (np.log(S / K) + 0.5 * sd * sd) / sd
        d2 = d1 - sd
        out = S * _ncdf(d1) - K * _ncdf(d2) if typ == "C" else K * _ncdf(-d2) - S * _ncdf(-d1)
    return float(out) if np.ndim(out) == 0 else out


def _gpos(legs, S, T: float, vol: float, vol2: Optional[float] = None):
    """Value of the legs with T years left on the front month. Legs are (type, K, qty, dT):
    dT = extra years for a back-month leg, which prices at vol2."""
    tot = 0.0
    for typ, K, q, dT in legs:
        tot = tot + q * np.asarray(_gbs(S, K, T + (dT or 0.0), (vol2 if (dT and vol2 is not None) else vol), typ))
    return float(tot) if np.ndim(tot) == 0 else tot


GR_STRUCTS: Dict[str, Dict[str, Any]] = {
    "debit_call": {"label": "Bull call debit spread", "dir": "bull", "mode": "dir", "kind": "debit", "strikes": ["lo", "hi"]},
    "long_call": {"label": "Long call", "dir": "bull", "mode": "dir", "kind": "debit", "strikes": ["k"]},
    "credit_put": {"label": "Bull put credit spread", "dir": "bull", "mode": "dir", "kind": "credit", "strikes": ["lo", "hi"]},
    "diagonal": {"label": "Call diagonal (buy back month, sell front)", "dir": "bull", "mode": "dir", "kind": "debit",
                 "strikes": ["lo", "hi"], "two": True},
    "debit_put": {"label": "Bear put debit spread", "dir": "bear", "mode": "dir", "kind": "debit", "strikes": ["lo", "hi"]},
    "long_put": {"label": "Long put", "dir": "bear", "mode": "dir", "kind": "debit", "strikes": ["k"]},
    "credit_call": {"label": "Bear call credit spread", "dir": "bear", "mode": "dir", "kind": "credit", "strikes": ["lo", "hi"]},
    "long_straddle": {"label": "Long straddle (buy vol)", "dir": "long_vol", "mode": "vol", "kind": "debit", "strikes": ["k"]},
    "iron_condor": {"label": "Iron condor (sell vol)", "dir": "short_vol", "mode": "vol", "kind": "credit",
                    "strikes": ["pl", "ps", "cs", "cl"]},
    # With r = q = 0 a call and a put calendar at one strike are worth the same (put-call parity), so one covers both.
    "calendar": {"label": "Calendar (sell front month, buy back)", "dir": "term", "mode": "vol", "kind": "debit",
                 "strikes": ["k"], "two": True},
}


GR_SETUPS: Dict[str, Dict[str, Any]] = {
    "pivot8w": {"label": "8W pivot pullback in a leader", "mode": "dir"},
    "breakout": {"label": "Breakout / burst anticipation", "mode": "dir"},
    "ep": {"label": "Episodic pivot (catalyst gap)", "mode": "dir"},
    "leader": {"label": "Durable trend leader", "mode": "dir"},
    "bear": {"label": "Breakdown / failed breakout (bear)", "mode": "dir"},
    "rich": {"label": "Rich vol: implied above realized (sell)", "mode": "vol", "side": "short_vol"},
    "cheap": {"label": "Cheap vol: realized above implied (buy)", "mode": "vol", "side": "long_vol"},
    "compress": {"label": "Compression into expansion (buy)", "mode": "vol", "side": "long_vol"},
    "event": {"label": "Event: implied move below history (buy)", "mode": "vol", "side": "long_vol"},
    "term": {"label": "Front IV rich vs back, or a range with cheap back vol (calendar)", "mode": "vol", "side": "term"},
    "none": {"label": "None: it just looks strong", "mode": "any"},
}


_GF = np.arange(0.005, 0.995, 0.005)


def _gdist(S: float, m: float, s: float) -> np.ndarray:
    return S * np.exp(m + s * _GZ)


def _conv_pts(c):
    if c is None:
        return 0
    return 20 if c >= 9 else 16 if c >= 7 else 11 if c >= 5 else 8 if c >= 4 else 3 if c >= 1 else 0


def _theme_pts(r):
    if r is None:
        return 0
    return 5 if r <= 1 else 3 if r <= 3 else 1 if r <= 5 else 0


def _ext_pts(x):
    return 17 if x <= 0 else 15 if x <= 0.5 else 11 if x <= 1 else 6 if x <= 1.5 else 2 if x <= 2 else 0


def gr_build(i: Dict[str, Any]) -> Dict[str, Any]:
    s = GR_STRUCTS.get(i.get("structure"))
    if not s:
        return {"errs": ["Pick a structure."]}
    p = _gnum(i.get("price"))
    errs: List[str] = []
    if p is None or p <= 0:
        errs.append("Enter the net price you expect to pay or collect.")
    lo, hi, k = _gnum(i.get("lo")), _gnum(i.get("hi")), _gnum(i.get("k"))
    dT, width = 0.0, None
    if s.get("two"):
        d1, d2 = _gnum(i.get("dte")), _gnum(i.get("dte2"))
        if d1 is None or d1 <= 0 or d2 is None or not d2 > d1:
            errs.append("Enter both expiries: the back month must be later than the front.")
        else:
            dT = (d2 - d1) / 365.0
    if len(s["strikes"]) == 2 and s.get("two"):
        if lo is None or hi is None or not hi > lo:
            errs.append("Enter the long (back-month) strike below the short (front-month) strike.")
    elif len(s["strikes"]) == 2:
        if lo is None or hi is None or not hi > lo:
            errs.append("Enter both strikes, lower then upper.")
        else:
            width = hi - lo
            if p is not None and p >= width:
                errs.append("The price must be less than the width between strikes.")
    if s["strikes"][0] == "k" and (k is None or k <= 0):
        errs.append("Enter the strike.")
    pl, ps, cs, cl = (_gnum(i.get(x)) for x in ("pl", "ps", "cs", "cl"))
    if i.get("structure") == "iron_condor" and (None in (pl, ps, cs, cl) or not (pl < ps < cs < cl)):
        errs.append("Condor strikes must run long put < short put < short call < long call.")
    if errs:
        return {"errs": errs, "meta": s}
    sid = i["structure"]
    max_gain, bes = None, []
    if sid == "debit_call":
        legs, max_loss, max_gain, bes = [("C", lo, 1, 0.0), ("C", hi, -1, 0.0)], p, width - p, [lo + p]
    elif sid == "credit_put":
        legs, max_loss, max_gain, bes = [("P", lo, 1, 0.0), ("P", hi, -1, 0.0)], width - p, p, [hi - p]
    elif sid == "debit_put":
        legs, max_loss, max_gain, bes = [("P", hi, 1, 0.0), ("P", lo, -1, 0.0)], p, width - p, [hi - p]
    elif sid == "credit_call":
        legs, max_loss, max_gain, bes = [("C", hi, 1, 0.0), ("C", lo, -1, 0.0)], width - p, p, [lo + p]
    elif sid == "long_call":
        legs, max_loss, max_gain, bes = [("C", k, 1, 0.0)], p, math.inf, [k + p]
    elif sid == "long_put":
        legs, max_loss, max_gain, bes = [("P", k, 1, 0.0)], p, k - p, [k - p]
    elif sid == "long_straddle":
        legs, max_loss, max_gain, bes = [("C", k, 1, 0.0), ("P", k, 1, 0.0)], p, math.inf, [k - p, k + p]
    elif sid == "iron_condor":
        legs = [("P", pl, 1, 0.0), ("P", ps, -1, 0.0), ("C", cs, -1, 0.0), ("C", cl, 1, 0.0)]
        width = max(ps - pl, cl - cs)
        if p >= width:
            return {"errs": ["The credit must be less than the wider wing."], "meta": s}
        max_loss, max_gain, bes = width - p, p, [ps - p, cs + p]
    elif sid == "calendar":   # max gain and breakevens depend on the back month's IV later: gr_grade solves them
        legs, max_loss = [("C", k, -1, 0.0), ("C", k, 1, dT)], p
    else:  # diagonal
        legs, max_loss = [("C", hi, -1, 0.0), ("C", lo, 1, dT)], p
    cost = p if s["kind"] == "debit" else -p
    return {"errs": [], "meta": s, "legs": legs, "cost": cost, "max_loss": max_loss, "max_gain": max_gain,
            "bes": bes, "width": width, "price": p, "dT": dT}


def gr_grade(i: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    ctx = ctx or {}
    st_ = gr_build(i)
    out: Dict[str, Any] = {"gates": [], "flags": [], "pillars": {}, "errs": list(st_.get("errs") or []), "meta": st_.get("meta")}
    if out["errs"]:
        return out
    meta = st_["meta"]
    mode, dr = meta["mode"], meta["dir"]
    S, IV, HV, IVR, DTE = (_gnum(i.get(x)) for x in ("spot", "iv", "hv", "ivr", "dte"))
    hold = _gnum(i.get("hold"))
    hold = 5.0 if hold is None else hold
    if S is None or S <= 0:
        out["errs"].append("Enter the stock price.")
    if IV is None or IV <= 0:
        out["errs"].append("Enter implied vol for this expiry.")
    if DTE is None or DTE <= 0:
        out["errs"].append("Enter days to expiry.")
    two = bool(meta.get("two"))
    DTE2 = _gnum(i.get("dte2")) if two else None
    IV2 = _gnum(i.get("iv2")) if two else None
    if two and (IV2 is None or IV2 <= 0):
        out["errs"].append("Enter the back-month IV.")
    if out["errs"]:
        return out
    iv, T = IV / 100.0, DTE / 365.0
    hold_cal_raw = _jr(hold * 7 / 5)
    hold_cal = min(DTE, hold_cal_raw)
    tau = hold_cal / 365.0
    t_rem = max(T - tau, 0.0)
    sH = iv * math.sqrt(tau)
    legs, cost, max_loss = st_["legs"], st_["cost"], st_["max_loss"]
    # Two-expiry structures are valued at the front expiry; the back month then prices at ivx, your view of its IV
    # on that day. The market's own answer is the forward vol between the expiries (no term-structure view).
    iv2 = T2 = ivx = iv_fwd = None
    if two:
        iv2, T2 = IV2 / 100.0, DTE2 / 365.0
        iv_fwd = math.sqrt(max((iv2 * iv2 * T2 - iv * iv * T) / (T2 - T), 0.0025))
        x = _gnum(i.get("ivx"))
        ivx = x / 100.0 if (x is not None and x > 0) else iv_fwd

    # ----- gates -----
    setup_k = i.get("setup")
    setup = GR_SETUPS.get(setup_k) or GR_SETUPS["none"]
    if setup_k == "none" or setup_k not in GR_SETUPS:
        out["gates"].append({"k": "edge", "t": "No named edge", "d": "Sinclair: if you cannot say what your edge is in one sentence, you should not trade."})
    elif setup["mode"] != mode:
        out["gates"].append({"k": "edge", "t": "Setup and structure disagree",
                             "d": "A volatility structure needs a volatility edge." if mode == "vol" else "A directional structure needs a directional setup."})
    elif mode == "vol" and setup.get("side") != dr:
        d_ = ("A calendar trades the term structure: pick \"Front IV rich vs back\"." if dr == "term" else
              "A term-structure edge is traded with a calendar." if setup.get("side") == "term" else
              "Your edge says sell vol; this structure buys it." if setup.get("side") == "short_vol" else
              "Your edge says buy vol; this structure sells it.")
        out["gates"].append({"k": "edge", "t": "Edge points the other way", "d": d_})
    # CASH means no new longs (narrative_regime_model.compute_entry_mode); bear and vol trades meet the regime playbook.
    if i.get("mode") == "CASH" and dr == "bull":
        out["gates"].append({"k": "regime", "t": "Entry mode is CASH",
                             "d": "No new longs: the War Room says stand aside. Bear and vol structures can still fit; see Regime."})
    if i.get("earnings") and not i.get("deliberate"):
        out["gates"].append({"k": "event", "t": "Earnings before expiry",
                             "d": "Retail buyers overpay into announcements (de Silva, Smith & So). Wait for the print, or mark it a deliberate event trade."})
    bid, ask = _gnum(i.get("bid")), _gnum(i.get("ask"))
    w = None
    if bid is not None and ask is not None and ask >= bid and (ask + bid) > 0:
        w = (ask - bid) / ((ask + bid) / 2)
    if w is not None and w > 0.30:
        out["gates"].append({"k": "exec", "t": "Market too wide", "d": f"Bid-ask is {w * 100:.0f}% of mid. Above 30% the spread eats the edge."})

    # ----- view and EV -----
    m_phys = s_phys = None
    p_user = p_mkt = target = vol_f = None
    if mode == "dir":
        target, p_user = _gnum(i.get("target")), _gnum(i.get("p"))
        if target is None or target <= 0 or p_user is None:
            out["gates"].append({"k": "view", "t": "No specific view",
                                 "d": "Write the target and your probability. A vague view is the most expensive one to express with options (Moontower)."})
        if p_user is not None:
            p_user = _gclamp(p_user / 100.0, 0.01, 0.99)
        cal = ctx.get("calibration")
        if p_user is not None and target:
            lnX, sRN = math.log(target / S), sH
            p_mkt = 1 - _gN((lnX + 0.5 * sRN * sRN) / sRN) if dr == "bull" else _gN((lnX + 0.5 * sRN * sRN) / sRN)
            out["p_user_raw"] = p_user
            if cal and cal.get("k") is not None and ctx.get("use_cal"):
                p_user = p_mkt + cal["k"] * (p_user - p_mkt)
                out["cal_applied"] = cal["k"]
            s_phys = sH
            m_phys = lnX - s_phys * _gninv(1 - p_user) if dr == "bull" else lnX - s_phys * _gninv(p_user)
    else:
        vol_f = _gnum(i.get("volf"))
        if vol_f is None:
            vol_f = HV
        if vol_f is None:
            out["gates"].append({"k": "view", "t": "No vol forecast", "d": "Enter the realized vol you expect over the hold (defaults to HV20)."})
        else:
            s_phys = (vol_f / 100.0) * math.sqrt(tau)
            m_phys = -0.5 * s_phys * s_phys

    ev = ev_r = p_win = None
    kelly, dist = 0.0, None
    if m_phys is not None:
        # Your view applies over the hold; after that the stock wanders at implied vol to expiry.
        sRNT = iv * math.sqrt(T)
        if mode == "dir":
            sT = sRNT
            mT = (m_phys + 0.5 * sH * sH) - 0.5 * sT * sT
        else:
            v = (vol_f / 100.0) ** 2 * tau + iv * iv * t_rem
            sT, mT = math.sqrt(v), -0.5 * v
        ST = _gdist(S, mT, sT)
        vals = np.asarray(_gpos(legs, ST, 0.0, iv, ivx), dtype=float)
        ev = float((_GW * vals).sum()) - cost
        ev_r = ev / max_loss
        p_win = float(_GW[vals > cost].sum())
        if not ctx.get("fast"):
            R = (vals - cost) / max_loss
            G_ = (_GW[None, :] * np.log(np.maximum(1 + _GF[:, None] * R[None, :], 1e-9))).sum(axis=1)
            j = int(np.argmax(G_))
            kelly = float(_GF[j]) if G_[j] > 0 else 0.0
        dist = {"m_phys": m_phys, "s_phys": s_phys, "mT": mT, "sT": sT, "mRN": -0.5 * sRNT * sRNT, "sRN": sRNT, "sH": sH,
                "excess": (m_phys + 0.5 * sH * sH) if mode == "dir" else 0.0}
        if ev_r < -0.005 and not any(g["k"] == "view" for g in out["gates"]):
            out["gates"].append({"k": "odds", "t": "Negative EV at your own odds", "d": "Even if your view is right, this price does not pay for it. No edge, no trade."})
    fair_flat = _gpos(legs, S, T, iv, iv2)
    out["fair_gap_r"] = (cost - fair_flat) / max_loss
    max_gain, bes = st_["max_gain"], list(st_["bes"])
    if two:   # the payoff at the front expiry is curved: solve max gain and breakevens on a grid
        span = 4 * max(iv2, iv) * math.sqrt(T2)
        grid = S * np.exp(np.linspace(-span, span, 801))
        gv = np.asarray(_gpos(legs, grid, 0.0, iv, ivx), dtype=float) - cost
        max_gain = float(gv.max())
        bes = []
        for j in range(len(grid) - 1):
            if (gv[j] < 0) != (gv[j + 1] < 0):
                bes.append(float(grid[j] + (grid[j + 1] - grid[j]) * (0 - gv[j]) / (gv[j + 1] - gv[j])))

    # vertical odds (Moontower)
    vert = None
    if st_["width"] and len(meta["strikes"]) == 2:
        lo, hi = _gnum(i.get("lo")), _gnum(i.get("hi"))
        mid, wd, p = (lo + hi) / 2, st_["width"], st_["price"]
        p_mkt_mid = p / wd if meta["kind"] == "debit" else 1 - p / wd
        odds = (wd - p) / p if meta["kind"] == "debit" else p / (wd - p)
        p_you_mid = None
        if dist:
            z = (math.log(mid / S) - dist["mT"]) / dist["sT"]
            p_you_mid = 1 - _gN(z) if dr == "bull" else _gN(z)
        vert = {"mid": mid, "p_mkt_mid": p_mkt_mid, "odds": odds, "p_you_mid": p_you_mid, "bullish": dr == "bull"}

    # ----- pillar: EDGE -----
    edge, edge_notes = 0.0, []
    if mode == "dir":
        conv, tr = _gnum(i.get("conv")), _gnum(i.get("themeRank"))
        edge = _conv_pts(conv) + _theme_pts(tr)
        edge_notes += [f"Conviction {'—' if conv is None else f'{conv:g}'} → {_conv_pts(conv)}/20",
                       f"Theme rank {'—' if tr is None else f'{tr:g}'} → {_theme_pts(tr)}/5"]
    else:
        edge = 5.0 if (setup_k in GR_SETUPS and GR_SETUPS[setup_k]["mode"] == "vol") else 0.0
        ev20 = 0.0
        vrp = math.log(IV / HV) if (HV and HV > 0) else None
        if setup_k == "rich":
            ev20 = 0 if vrp is None else 20 * _gclamp(vrp / 0.30, 0, 1)
            edge_notes.append(f"IV/HV log ratio {'—' if vrp is None else f'{vrp:.2f}'} (0.30+ is rich)")
        elif setup_k == "cheap":
            ev20 = 0 if vrp is None else 20 * _gclamp((0.15 - vrp) / 0.30, 0, 1)
            edge_notes.append(f"IV/HV log ratio {'—' if vrp is None else f'{vrp:.2f}'} (−0.15 or lower is cheap)")
        elif setup_k == "compress":
            b = _gnum(i.get("bbuw"))
            ev20 = 0 if b is None else 20 * _gclamp((b - 40) / 40, 0, 1)
            edge_notes.append(f"Daily BBUW {'—' if b is None else f'{b:g}'} (80+ full credit)")
        elif setup_k == "event":
            hist, k_ = _gnum(i.get("histMove")), _gnum(i.get("k"))
            implied = st_["price"] / k_ * 100 if (i.get("structure") == "long_straddle" and k_) else None
            r_ = hist / implied if (hist and implied) else None
            ev20 = 0 if r_ is None else 20 * _gclamp((r_ - 0.9) / 0.4, 0, 1)
            edge_notes.append(f"Past avg move {'—' if hist is None else f'{hist:g}'}% vs implied {'—' if not implied else f'{implied:.1f}'}%")
            out["event_ratio"] = r_
        elif setup_k == "term":
            # Two ways a calendar earns: the front month is rich against the back (Vasquez), or the stock ranges
            # below front IV while back-month vega is cheap.
            ratio = iv / iv2 if two else None
            tS = 0 if ratio is None else 20 * _gclamp((ratio - 0.95) / 0.15, 0, 1)
            cS = 0 if vrp is None else 20 * _gclamp(vrp / 0.30, 0, 1) * (0.5 if IVR is None else _gclamp((70 - IVR) / 40, 0, 1))
            ev20 = max(tS, cS)
            edge_notes += [f"Front/back IV {'—' if ratio is None else f'{ratio:.2f}'} (1.10+ is inverted)",
                           f"Front IV/HV log {'—' if vrp is None else f'{vrp:.2f}'} at IV rank {'—' if IVR is None else f'{IVR:g}'}"]
            out["term_ratio"] = ratio
        edge += ev20
    out["pillars"]["edge"] = {"pts": _gclamp(edge, 0, 25), "max": 25, "notes": edge_notes}

    # ----- pillar: ENTRY -----
    entry, entry_notes = 0.0, []
    if two:
        if mode == "vol":
            dte_fit = 4 if (10 <= DTE <= 45 and DTE2 - DTE >= 21) else 2
        else:
            dte_fit = 4 if (DTE2 >= max(21, 3 * hold_cal_raw) and DTE >= hold_cal_raw) else 2
            if DTE < hold_cal_raw:
                out["flags"].append({"s": "warn", "t": f"The short front call expires before your {hold:g}-day hold ends. Plan the roll."})
    elif meta["kind"] == "credit":
        dte_fit = 4 if 14 <= DTE <= 60 else 2
    else:
        dte_fit = 4 if DTE >= max(21, 3 * hold_cal) else (2 if DTE >= max(14, 2 * hold_cal) else 0)
        if dte_fit == 0:
            out["flags"].append({"s": "warn", "t": f"Theta race: {DTE:g} DTE for a {hold:g}-day hold. Aim for at least 3× the hold."})
    if mode == "dir":
        pivot, adr = _gnum(i.get("pivot")), _gnum(i.get("adr"))
        day = _gnum(i.get("burstDay"))
        day = 0 if day is None else day
        if pivot is None or adr is None or adr <= 0:
            entry_notes.append("No trigger or ADR entered: extension unknown → 0")
            out["flags"].append({"s": "bad", "t": "Enter the trigger price and ADR%. Without a trigger, every entry is a chase."})
        else:
            ext_pct = ((S - pivot) if dr == "bull" else (pivot - S)) / pivot * 100
            ext_adr = ext_pct / adr
            if i.get("mode") == "TIGHT_MA" and ext_adr > 0:
                ext_adr *= 2
            ep = _ext_pts(ext_adr)
            if ext_pct > 5:
                ep = min(ep, 4)
            entry += ep
            out["ext"] = {"pct": ext_pct, "adr": ext_pct / adr}
            entry_notes.append(f"{'+' if ext_pct >= 0 else ''}{ext_pct:.1f}% from trigger = {ext_pct / adr:.2f} ADR"
                               f"{' (doubled in TIGHT_MA)' if i.get('mode') == 'TIGHT_MA' else ''} → {ep}/17")
            if ext_pct / adr > 2 or ext_pct > 10:
                out["gates"].append({"k": "chase", "t": "Chasing",
                                     "d": f"{ext_pct:.1f}% past the trigger ({ext_pct / adr:.1f} ADR). O'Neil's buy zone ends 5% above the pivot; this is past any of them."})
            elif ext_pct > 5:
                out["flags"].append({"s": "bad", "t": f"{ext_pct:.1f}% past the trigger: outside O'Neil's 5% buy zone."})
            if i.get("mode") == "ANTICIPATION_ONLY" and ext_pct > 0:
                out["gates"].append({"k": "regime", "t": "Mode is ANTICIPATION_ONLY",
                                     "d": "The regime allows entries ahead of the trigger only; price is already through it."})
            cc = _gpos(legs, S, T, iv, iv2) - _gpos(legs, pivot, T, iv, iv2)
            out["chase"] = {"per_contract": cc * 100, "of_risk": cc / max_loss}
        d_pts = 4 if day <= 1 else (2 if day == 2 else 0)
        entry += d_pts
        entry_notes.append(f"Burst day {'3+' if day >= 3 else f'{day:g}'} → {d_pts}/4")
        if day >= 3:
            out["flags"].append({"s": "bad", "t": "Day 3+ of the move. Momentum bursts usually run 3–5 days; you are buying the late part."})
    else:
        if IVR is None:
            entry_notes.append("No IV rank: timing unknown → 0")
        else:
            if dr == "long_vol":
                ip = 21 if IVR <= 20 else 16 if IVR <= 35 else 10 if IVR <= 50 else 4 if IVR <= 70 else 0
            elif dr == "term":   # long back-month vega: cheaper is better
                ip = 21 if IVR <= 35 else 14 if IVR <= 50 else 8 if IVR <= 70 else 4
            else:
                ip = 21 if IVR >= 70 else 16 if IVR >= 50 else 10 if IVR >= 35 else 4 if IVR >= 20 else 0
            entry += ip
            entry_notes.append(f"IV rank {IVR:g} → {ip}/21")
            if dr == "long_vol" and IVR > 70:
                out["flags"].append({"s": "bad", "t": "Buying vol after it already spiked (IV rank above 70)."})
            if dr == "term" and IVR > 70:
                out["flags"].append({"s": "warn", "t": "A calendar is long back-month vega, and IV rank is above 70: a fall in vol across the curve hurts."})
            if dr == "short_vol" and IVR < 20:
                out["flags"].append({"s": "bad", "t": "Selling vol after it already collapsed (IV rank below 20)."})
    entry += dte_fit
    entry_notes.append(f"{DTE:g} DTE vs {hold:g}-day hold → {dte_fit}/4")
    out["pillars"]["entry"] = {"pts": _gclamp(entry, 0, 25), "max": 25, "notes": entry_notes}

    # ----- pillar: PRICE -----
    price, price_notes = 0.0, []
    exec_max = 10 if mode == "dir" else 25
    ex = 0.0 if w is None else exec_max * _gclamp((0.25 - w) / 0.20, 0, 1)
    price_notes.append("No bid/ask entered → execution 0" if w is None else f"Bid-ask {w * 100:.1f}% of mid → {ex:.1f}/{exec_max}")
    price += ex
    if mode == "dir":
        vrp = math.log(IV / HV) if (HV and HV > 0) else None
        cV = None if vrp is None else _gclamp((0.35 - vrp) / 0.45, 0, 1)
        cR = None if IVR is None else _gclamp((80 - IVR) / 60, 0, 1)
        cheap = 0.5 if (cV is None and cR is None) else (cR if cV is None else (cV if cR is None else 0.7 * cV + 0.3 * cR))
        is_long = i.get("structure") in ("long_call", "long_put")
        if is_long:
            vp = 15 * cheap
        elif meta["kind"] == "debit":
            vp = 15 * (0.5 + 0.5 * cheap)
        else:
            vp = 15 * (0.5 + 0.5 * (1 - cheap))
        price += vp
        out["vrp"], out["cheap"] = vrp, cheap
        price_notes.append(f"Vol {'cheap' if cheap >= 0.66 else 'fair' if cheap >= 0.4 else 'rich'} (IV/HV {'—' if vrp is None else f'{vrp:.2f}'}, "
                           f"IVR {'—' if IVR is None else f'{IVR:g}'}) for a {'long option' if is_long else meta['kind'] + ' spread'} → {vp:.1f}/15")
        if is_long and cheap < 0.35:
            out["flags"].append({"s": "warn", "t": "Buying an outright option while vol is rich. A debit spread sells some of that vol back."})
    out["pillars"]["price"] = {"pts": _gclamp(price, 0, 25), "max": 25, "notes": price_notes}

    # ----- pillar: ODDS -----
    odds_pts, odds_notes = 0.0, []
    if ev_r is not None:
        odds_pts = 25 * _gclamp(ev_r / 0.30, 0, 1)
        odds_notes.append(f"EV {'+' if ev_r >= 0 else ''}{ev_r * 100:.0f}¢ per $1 risked → {odds_pts:.1f}/25")
        if mode == "dir" and p_mkt is not None:
            odds_notes.append(f"Market {p_mkt * 100:.0f}% vs you {p_user * 100:.0f}% to reach target")
            raw = out.get("p_user_raw", p_user)
            if raw - p_mkt > 0.20:
                out["flags"].append({"s": "warn", "t": f"You claim {(raw - p_mkt) * 100:.0f} points more than the market. Big claims need a track record; check the Log."})
            if raw >= 0.75:
                out["flags"].append({"s": "warn", "t": "A 75%+ probability on a swing target is rare. Are you sure?"})
    else:
        odds_notes.append("No view entered → 0")
    out["pillars"]["odds"] = {"pts": odds_pts, "max": 25, "notes": odds_notes}

    # ----- regime fit: does this structure fit today's macro cell? -----
    adj, rg_mult = 0.0, 1.0
    rg = gr_regime_state(i)
    if rg:
        fit = gr_role_of(rg, i.get("structure"))
        out["regime"] = {"label": rg["label"], "dir": rg["dir"], "vol": rg["vol"], "role": fit["role"], "why": fit["why"],
                         "head": rg["cell"]["head"], "size": rg["size"]}
        if fit["role"] == "avoid":
            adj -= 10
            rg_mult *= 0.5
            out["flags"].append({"s": "bad", "t": f"{rg['label']}: {fit['why']} −10 points and half size."})
        elif fit["role"] == "ok":
            out["flags"].append({"s": "warn", "t": f"{rg['label']}: allowed, not the first choice. {fit['why']} First choice here: {gr_primary_names(rg)}."})
        rg_mult *= rg["size"]
        if dr == "bull" and i.get("mode") == "ANTICIPATION_ONLY":
            rg_mult *= 0.5
    if i.get("deliberate") and i.get("earnings"):
        out["flags"].append({"s": "warn", "t": "Event trade: the implied move must be smaller than past moves, and vol drops right after the print."})
    if out["fair_gap_r"] is not None and out["fair_gap_r"] > 0.08:
        out["flags"].append({"s": "warn", "t": f"You pay {out['fair_gap_r'] * 100:.0f}% of max risk over a flat-vol model value (skew plus spread). Work the order toward mid."})

    total = _gclamp(sum(v["pts"] for v in out["pillars"].values()) + adj, 0, 100)
    out["adj"], out["score"] = adj, total
    letter = "A" if total >= 80 else "B" if total >= 65 else "C" if total >= 50 else "D"
    mult = {"A": 1.0, "B": 0.7, "C": 0.4, "D": 0.0}[letter]
    if out["gates"]:
        letter, mult = "F", 0.0
    out["letter"] = letter
    out["verdict"] = {"A": "Take it", "B": "Take it smaller", "C": "Starter only", "D": "Pass", "F": "No trade"}[letter]

    # ----- sizing -----
    sleeve = _gnum(i.get("sleeve")) or 0.0
    base = (_gnum(i.get("baseRisk")) or 0.0) / 100.0
    cap_note = None
    if ctx.get("cap_until_calibrated") and (ctx.get("closed_count") or 0) < 20 and mult > 0.4:
        mult = 0.4
        cap_note = f"Starter size until 20 graded trades are resolved ({ctx.get('closed_count') or 0} so far)."
    budget = sleeve * base * mult * rg_mult
    kelly_half = min(kelly / 2, 0.25)
    kelly_cap = sleeve * kelly_half
    book = ctx.get("book")
    bh = gr_book_heat(book.get("open") or [], {"ticker": book.get("ticker"), "theme": book.get("theme")}, book) if book else None
    book_cut, headroom = 0.0, math.inf
    if bh:
        book_cut = bh["overlap"]
        headroom = max(0.0, (book.get("heat_cap") or 0.3) * sleeve - bh["total"])
        if bh["same_theme"]:
            n_ = len(bh["same_theme"])
            th_ = bh["theme"] or "same-theme"
            out["flags"].append({"s": "warn", "t": (f"An open {th_} trade already carries" if n_ == 1 else f"{n_} open {th_} trades already carry")
                                 + f" part of this bet: size cut by ${book_cut:,.0f}."})
        if bh["same_ticker"]:
            out["flags"].append({"s": "bad", "t": f"You already hold {book.get('ticker')}. This adds to that position."})
    budget_adj = max(0.0, budget - book_cut)
    risk_dollars = min(budget_adj, kelly_cap, headroom)
    per_contract = max_loss * 100
    contracts = int(math.floor(risk_dollars / per_contract)) if per_contract > 0 else 0
    if risk_dollars == headroom and headroom < min(budget_adj, kelly_cap):
        limited_by = "heat"
    elif book_cut > 0 and budget_adj <= kelly_cap:
        limited_by = "overlap"
    else:
        limited_by = "grade" if budget <= kelly_cap else "kelly"
    out["size"] = {"mult": mult, "regime_mult": rg_mult, "budget": budget, "budget_adj": budget_adj, "book_cut": book_cut,
                   "headroom": headroom, "kelly_half": kelly_half, "kelly_cap": kelly_cap, "risk_dollars": risk_dollars,
                   "per_contract": per_contract, "contracts": contracts, "cap_note": cap_note, "limited_by": limited_by, "book": bh}
    if limited_by == "heat" and mult > 0:
        out["flags"].append({"s": "bad", "t": f"Open option risk is near your cap ({(book.get('heat_cap') or 0.3) * 100:.0f}% of the sleeve). Only ${headroom:,.0f} of room left."})
    if mult > 0 and contracts == 0 and not out["gates"]:
        out["flags"].append({"s": "bad", "t": f"One contract risks ${per_contract:,.0f}, more than this trade can take (${risk_dollars:,.0f}). Narrow the spread or pass."})

    out.update({"width": st_["width"], "price": st_["price"], "S": S, "iv": iv, "T": T, "tau": tau, "hold_cal": hold_cal,
                "cost": cost, "max_loss": max_loss, "max_gain": max_gain, "bes": bes, "legs": legs, "p_user": p_user,
                "p_mkt": p_mkt, "target": target, "ev": ev, "ev_r": ev_r, "p_win": p_win, "kelly": kelly, "dist": dist,
                "vert": vert, "w": w, "vol_f": vol_f, "mode": mode, "dir": dr, "struct_label": meta["label"],
                "two": two, "iv2": iv2, "T2": T2, "ivx": ivx, "iv_fwd": iv_fwd})
    em = S * iv * math.sqrt(T)
    out["em"] = em
    if mode == "dir" and bes:
        be = bes[0]
        out["be_move"] = {"pct": (be / S - 1) * 100, "sd": (be - S) / em * (1 if dr == "bull" else -1)}
    return out


# ---------- log analytics ----------
def gr_tstat(xs: List[float]) -> Optional[Dict[str, float]]:
    n = len(xs)
    if n < 2:
        return None
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    se = math.sqrt(v / n)
    if se == 0:
        return {"m": m, "se": se, "t": None, "p": None, "n": n}
    t = m / se
    return {"m": m, "se": se, "t": t, "p": 2 * (1 - _gN(abs(t))), "n": n}


def gr_calibration(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """rows: dicts with target_hit (bool), p_user_raw, p_mkt. Shrink factor k after 20 resolved."""
    ok = [r for r in rows if isinstance(r.get("target_hit"), bool) and r.get("p_user_raw") is not None and r.get("p_mkt") is not None]
    if len(ok) < 20:
        return {"n": len(ok), "k": None}
    hit = sum(1 for r in ok if r["target_hit"]) / len(ok)
    pu = sum(r["p_user_raw"] for r in ok) / len(ok)
    pm = sum(r["p_mkt"] for r in ok) / len(ok)
    k = _gclamp((hit - pm) / (pu - pm), 0, 1) if pu - pm > 0.005 else 1.0
    return {"n": len(ok), "k": k, "hit": hit, "pu": pu, "pm": pm}


# ---------- trade plan: entry, hold, exit ----------
def _gtick(x: float) -> float:
    return _jr(x * 20) / 20


def _gcal_days(trading_days: float) -> int:
    return _jr(trading_days * 7 / 5)


def gr_solve(f, lo: float, hi: float, target: float, iters: int = 40) -> Optional[float]:
    flo, fhi = f(lo), f(hi)
    if not (np.isfinite(flo) and np.isfinite(fhi)) or (flo - target) * (fhi - target) > 0:
        return None
    for _ in range(iters):
        mid = (lo + hi) / 2
        fm = f(mid)
        if (fm - target) * (flo - target) <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return (lo + hi) / 2


def gr_price_limit(i: Dict[str, Any], ctx: Dict[str, Any], ev_target: float = 0.10) -> Optional[float]:
    """The most you can pay (debit) or the least you should collect (credit) and still clear +10¢ per $1."""
    st_ = gr_build(i)
    if st_["errs"]:
        return None
    upper = st_["width"] * 0.995 if st_["width"] else (_gnum(i.get("spot")) or 1) * 0.99

    def f(px):
        r = gr_grade({**i, "price": px}, {**ctx, "fast": True})
        return math.nan if r.get("ev_r") is None else r["ev_r"]
    return gr_solve(f, 0.01, upper, ev_target)


def gr_default_style(setup: Optional[str]) -> str:
    return "leader" if setup in ("pivot8w", "leader") else "burst"


def _gtranches(n: int, style: str) -> List[int]:
    if style == "leader":
        if n <= 1:
            return [n, 0, 0]
        if n == 2:
            return [1, 1, 0]
        a = _jr(n / 3)
        b = _jr(n / 3)
        return [a, b, n - a - b]
    a = int(math.ceil(n / 2))
    return [a, n - a, 0]


def _gmoney0(x: float) -> str:
    return ("−$" if x < 0 else "$") + f"{abs(_jr(x)):,}"


def gr_plan(i: Dict[str, Any], r: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None, with_limit: bool = True) -> Optional[Dict[str, Any]]:
    ctx = ctx or {}
    if not r or r.get("errs") or not r.get("legs"):
        return None
    S, iv, T, legs, cost, max_loss = r["S"], r["iv"], r["T"], r["legs"], r["cost"], r["max_loss"]
    hold = _gnum(i.get("hold"))
    hold = 5.0 if hold is None else hold
    hold_cal = _gcal_days(hold)
    H = _gclamp(_gnum(i.get("hurst")) or 0.6, 0.3, 0.9)
    hv = _gnum(i.get("hv"))
    sd = ((hv if hv is not None else iv * 100) / 100) / math.sqrt(252)
    sigH = sd * hold ** H                          # your realized-move scale over the hold (Hurst-scaled)
    sigI = iv * math.sqrt(hold / 252)              # the market's move scale over the hold
    sRN = iv * math.sqrt(hold_cal / 365)

    def value_at(x, tday):
        return _gpos(legs, x, max(T - _gcal_days(tday) / 365, 0.0), iv, r.get("iv2"))

    def pnl_at(x, tday):
        return (value_at(x, tday) - cost) * 100

    def limit_px(v):
        return v if r["meta"]["kind"] == "debit" else -v

    p: Dict[str, Any] = {"mode": r["mode"], "hold": hold, "hold_cal": hold_cal, "H": H, "sigH": sigH, "sigI": sigI}
    ts = _gnum(i.get("timeStop"))
    p["time_stop"] = ts if ts is not None else hold
    n = r["size"]["contracts"] if r.get("size") and r["size"]["contracts"] > 0 else 0
    p["contracts"] = n
    p["limit"] = gr_price_limit(i, ctx) if with_limit else None
    if p["limit"] is not None:
        p["limit"] = math.floor(p["limit"] * 20) / 20 if r["meta"]["kind"] == "debit" else math.ceil(p["limit"] * 20) / 20

    if r["mode"] == "dir":
        s = 1 if r["dir"] == "bull" else -1
        p["s"] = s
        adr, pivot = _gnum(i.get("adr")), _gnum(i.get("pivot"))
        a = adr / 100 if adr else None
        bd = _gnum(i.get("burstDay"))
        pre = (1 if bd is None else bd) == 0 and pivot is not None and s * (pivot - S) > 0
        E = pivot if pre else S
        p["E"], p["pre"] = E, pre
        stop_in = _gnum(i.get("stop"))
        p["stop_suggested"] = E * (1 - s * (a if a is not None else 0.05))
        p["stop"] = stop_in if stop_in is not None else p["stop_suggested"]
        p["stop_is_default"] = stop_in is None
        p["R"] = s * (E - p["stop"])
        if not p["R"] > 0:
            p["err"] = "The stop must be below the entry." if s == 1 else "The stop must be above the entry."
            return p
        lv: List[Dict[str, Any]] = []

        def add(k, label, price, note_):
            if price and np.isfinite(price):
                lv.append({"k": k, "label": label, "price": float(price), "note": note_})
        T1, T2_ = E * math.exp(s * sigH), E * math.exp(2 * s * sigH)
        resist = _gnum(i.get("resist"))
        resist_note = None
        if resist and s * (resist - E) > 0:
            if s * (resist - T1) < 0:
                resist_note, T1 = "T1 moved down to resistance", resist
                if s * (T2_ - T1) <= 0:
                    T2_ = E * math.exp(2 * s * sigH)
            elif s * (resist - T2_) < 0:
                resist_note, T2_ = "T2 moved down to resistance", resist
        add("t1", "T1", T1, "1 hold-move" + (" (at resistance)" if resist_note and resist_note.startswith("T1") else ""))
        add("t2", "T2", T2_, "2 hold-moves" + (" (at resistance)" if resist_note and resist_note.startswith("T2") else ""))
        add("imp", "Market 1σ", S * math.exp(s * sigI), "implied move over the hold")
        if resist and s * (resist - E) > 0 and abs(resist - T1) > 1e-6 and abs(resist - T2_) > 1e-6:
            add("res", "Resistance", resist, "your level")
        tg = _gnum(i.get("target"))
        if tg:
            add("you", "Your target", tg, "from Your view")
        d = r.get("dist")
        for L in lv:
            z = (math.log(L["price"] / S) + 0.5 * sRN * sRN) / sRN
            L["p_close"] = 1 - _gN(z) if s == 1 else _gN(z)
            L["passed"] = s * (L["price"] - S) <= 0
            L["p_touch"] = 1.0 if L["passed"] else min(1.0, 2 * L["p_close"])
            if d:
                zy = (math.log(L["price"] / S) - d["m_phys"]) / d["s_phys"]
                L["p_you"] = 1 - _gN(zy) if s == 1 else _gN(zy)
            L["R"] = s * (L["price"] - E) / p["R"]
            L["pct"] = (L["price"] / S - 1) * 100
            L["moves"] = math.log(L["price"] / E) / sigH * s
            L["v2"], L["vH"] = value_at(L["price"], 2), value_at(L["price"], hold)
            L["limit2"], L["limitH"] = limit_px(L["v2"]), limit_px(L["vH"])
            L["pnlH"] = pnl_at(L["price"], hold)
        p["levels"], p["T1"], p["T2"], p["resist_note"] = lv, T1, T2_, resist_note
        if lv and lv[0]["R"] < 1.5:
            p["rr_flag"] = f"T1 is only {lv[0]['R']:.1f}R. Minervini takes partials at 2–3R: tighten the stop or skip."
        if pivot and a:
            p["zone"] = {"trigger": pivot, "ideal": pivot * (1 + s * min(0.5 * a, 0.05)), "max": pivot * (1 + s * min(a, 0.05)),
                         "chase": pivot * (1 + s * min(2 * a, 0.10))}
        p["stop_pnl"] = pnl_at(p["stop"], 1)
        p["stop_of_risk"] = -p["stop_pnl"] / (max_loss * 100)
        p["flat_pnl"] = pnl_at(E, p["time_stop"])
        p["flat_of_risk"] = -p["flat_pnl"] / (max_loss * 100)
        p["progress"] = E * (1 + s * a) if a else None
        if r.get("width") and len(r["meta"]["strikes"]) == 2:
            vt = 0.8 * r["width"] if r["meta"]["kind"] == "debit" else -0.2 * r["price"]
            far = E * math.exp(s * 8 * max(sigH, 0.02))
            lvl = gr_solve(lambda x: value_at(x, hold), min(E, far), max(E, far), vt)
            p["capture"] = {"price": lvl, "mark": limit_px(vt), "note": "spread worth 80% of its width" if r["meta"]["kind"] == "debit" else "80% of the credit captured"} if lvl else None
        style = i.get("style") or gr_default_style(i.get("setup"))
        p["style"] = style
        a1, a2, a3 = _gtranches(max(n, 0), style)
        L1 = next(x for x in lv if x["k"] == "t1")
        L2 = next(x for x in lv if x["k"] == "t2")
        side_w = "At or above" if s == 1 else "At or below"
        if style == "leader":
            p["exits"] = [
                {"name": "Trim 1", "qty": a1, "rule": f"{side_w} ${L1['price']:.2f} (T1)", "limit": L1["limitH"], "then": "Raise the stop on the rest to your entry"},
                {"name": "Trim 2", "qty": a2, "rule": f"{side_w} ${L2['price']:.2f} (T2)", "limit": L2["limitH"], "then": "Trail the rest"},
                {"name": "Runner", "qty": a3, "rule": "Daily close through the 21 EMA (10 EMA once extended 2+ ADR)", "limit": None,
                 "then": f"Close or roll up once the spread marks {p['capture']['mark']:.2f}" if p.get("capture") else "Close or roll with 21 days left"}]
        else:
            p["exits"] = [
                {"name": "Trim 1", "qty": a1, "rule": f"{side_w} ${L1['price']:.2f} (T1)", "limit": L1["limitH"], "then": "Raise the stop on the rest to your entry"},
                {"name": "Exit", "qty": a2, "rule": f"${L2['price']:.2f} (T2) or day {p['time_stop']:g}, whichever comes first", "limit": L2["limitH"], "then": "Flat. Bursts last 3–5 days"}]
        if r.get("two"):
            p["exits"][-1]["then"] += (f". Roll the short call out and up if the stock is through ${_gnum(i.get('hi')):.2f} with a week left on the front month; "
                                       "close the whole diagonal before the back month is inside 21 days")
    elif r["dir"] == "term":
        # calendar: paid while the stock sits near the strike; the short front leg's gamma takes over in the last week
        K, front = _gnum(i.get("k")), _gnum(i.get("dte")) or 0
        tp = _gtick(min(r["price"] * 1.25, r["price"] + 0.5 * r["max_gain"]))
        exit_day = max(_jr((front - 7) * 5 / 7), 1)
        p.update({"tp": tp, "strike_line": K, "exit_day": exit_day, "ranges": None})
        b = r["bes"]
        rng_txt = f", or a daily close outside ${b[0]:.2f}–${b[1]:.2f}" if len(b) == 2 else ""
        p["exits"] = [
            {"name": "Take profit", "qty": n, "rule": f"Spread marks ${tp:.2f}", "limit": tp, "then": "A calendar gives back gains fast once the stock leaves the strike"},
            {"name": "Stop", "qty": n, "rule": f"Mark falls to ${_gtick(r['price'] * 0.5):.2f}{rng_txt}", "limit": None, "then": "The range thesis is broken"},
            {"name": "Time exit", "qty": n, "rule": f"With a week left on the front month (about trading day {exit_day})", "limit": None,
             "then": "Close, or roll the short leg: its gamma dominates the last week (Moontower)"}]
        vf = _gnum(i.get("volf"))
        vf = vf if vf is not None else (hv if hv is not None else iv * 100)
        p["sigV"] = vf / 100 * math.sqrt(hold / 252)
    else:
        vol_f = _gnum(i.get("volf"))
        vol_f = vol_f if vol_f is not None else (hv if hv is not None else iv * 100)
        sigV = (vol_f / 100) * math.sqrt(hold / 252)
        p["sigV"] = sigV
        if r["dir"] == "short_vol":
            credit = r["price"]
            dte_ = _gnum(i.get("dte")) or 0
            p["exits"] = [
                {"name": "Take profit", "qty": n, "rule": "Buy back at 50% of the credit", "limit": _gtick(credit * 0.5), "then": "tastylive manages short premium at 50% of max profit"},
                {"name": "Time exit", "qty": n, "rule": f"With 21 days left (day {max(dte_ - 21, 1):g} on the calendar)" if dte_ > 21 else "Already inside 21 days: hold to the planned exit",
                 "limit": None, "then": "Gamma grows fast in the last three weeks"},
                {"name": "Stop", "qty": n, "rule": "Daily close beyond a short strike", "limit": None, "then": "The range thesis is broken"}]
            p["ranges"] = {"lo": _gnum(i.get("ps")), "hi": _gnum(i.get("cs"))}
        else:
            up, dn = S * math.exp(sigV), S * math.exp(-sigV)
            half = int(math.ceil(hold / 2))
            v_up, v_dn = value_at(up, half), value_at(dn, half)
            p["exits"] = [
                {"name": "Take profit", "qty": n, "rule": f"Stock moves to ${dn:.2f} or ${up:.2f} (1 forecast move) by day {half}", "limit": _gtick(min(v_up, v_dn)),
                 "then": "The realized move you forecast has arrived; sell it"},
                {"name": "Time stop", "qty": n, "rule": f"Day {p['time_stop']:g} with no move", "limit": None,
                 "then": f"Flat by then costs about {_gmoney0(-pnl_at(S, p['time_stop']))} per contract"}]
    return p


def gr_hold_check(i: Dict[str, Any], r: Dict[str, Any], p: Optional[Dict[str, Any]], now: Dict[str, Any],
                  ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Holding is a new decision every day: would you put this position on at today's price?"""
    ctx = ctx or {}
    S1, mark = _gnum(now.get("spot")), _gnum(now.get("mark"))
    days = _gnum(now.get("days")) or 0
    trims = _gnum(now.get("trims")) or 0
    if not p or S1 is None or mark is None:
        return {"need": True}
    out: Dict[str, Any] = {"S1": S1, "mark": mark, "days": days}
    dte_now = max((_gnum(i.get("dte")) or 0) - _gcal_days(days), 1)
    hold_left = max((p.get("time_stop") or p["hold"]) - days, 1)
    has_view = (_gnum(now.get("p")) is not None and _gnum(now.get("target")) is not None) if p["mode"] == "dir" else True
    d2 = _gnum(i.get("dte2"))
    re_ = gr_grade({**i, "spot": S1, "price": mark, "dte": dte_now, "dte2": (d2 - _gcal_days(days)) if d2 is not None else i.get("dte2"),
                    "hold": hold_left, "p": now.get("p"), "target": now.get("target"), "volf": now.get("volf") or i.get("volf"),
                    "burstDay": 1, "pivot": "", "bid": "", "ask": "", "earnings": False}, {**ctx, "fast": True}) if has_view else {}
    out.update({"ev_r": re_.get("ev_r"), "p_mkt": re_.get("p_mkt"), "p_user": re_.get("p_user"), "vert": re_.get("vert"), "has_view": has_view})
    st_ = gr_build(i)
    out["pnl_r"] = ((mark - st_["price"]) if st_["meta"]["kind"] == "debit" else (st_["price"] - mark)) / st_["max_loss"]
    ret = lambda call, why: {**out, "call": call, "why": why}  # noqa: E731
    if p["mode"] == "dir":
        s = p["s"]
        if s * (S1 - p["stop"]) <= 0:
            return ret("EXIT", f"Price is through your stop at ${p['stop']:.2f}. The setup failed; the rest of the premium is not worth defending.")
        if st_["width"] and len(st_["meta"]["strikes"]) == 2:
            captured = mark / st_["width"] if st_["meta"]["kind"] == "debit" else 1 - mark / st_["price"]
            if captured >= 0.8:
                return ret("CLOSE", (f"The spread is worth {captured * 100:.0f}% of its width. Holding risks ${mark:.2f} to make ${st_['width'] - mark:.2f}: "
                                     f"you would need above {captured * 100:.0f}% confidence. Close it, or roll up if it still grades B or better.")
                           if st_["meta"]["kind"] == "debit" else f"You have kept {captured * 100:.0f}% of the credit. The rest is not worth the risk left on.")
        if trims >= 1 and s * (S1 - p["E"]) <= 0:
            return ret("EXIT", f"Back to your entry (${p['E']:.2f}) after a trim. The stop on the rest is breakeven.")
        L1 = next((x for x in p["levels"] if x["k"] == "t1"), None)
        L2 = next((x for x in p["levels"] if x["k"] == "t2"), None)
        if L2 and s * (S1 - L2["price"]) >= 0 and trims < 2:
            return ret("TRIM", f"At T2 (${L2['price']:.2f}). Sell the {'second third' if p['style'] == 'leader' else 'rest'} per the plan.")
        if L1 and s * (S1 - L1["price"]) >= 0 and trims < 1:
            return ret("TRIM", f"At T1 (${L1['price']:.2f}). Sell the first tranche and move the stop on the rest to ${p['E']:.2f} (your entry).")
        if days >= p["time_stop"] and p.get("progress") and s * (S1 - p["progress"]) < 0:
            return ret("EXIT", f"Day {days:g} and the stock is not 1 ADR past your entry. The burst window has passed and theta keeps charging.")
        if re_.get("ev_r") is not None and re_["ev_r"] < 0:
            return ret("EXIT", f"At today's mark this is a negative-EV bet on your own numbers ({re_['ev_r'] * 100:.0f}¢ per $1). What you paid does not matter now.")
        stop_now = f"${p['E']:.2f} (breakeven)" if trims >= 1 else f"${p['stop']:.2f}"
        return ret("HOLD", f"Still +{re_['ev_r'] * 100:.0f}¢ per $1 at today's mark on today's view. Stop {stop_now}." if re_.get("ev_r") is not None
                   else f"No rule has triggered. Stop {stop_now}. Add today's target and probability to re-grade the hold.")
    if st_["meta"]["dir"] == "term":
        if p.get("tp") is not None and mark >= p["tp"]:
            return ret("CLOSE", f"The calendar marks ${mark:.2f}, at your take-profit of ${p['tp']:.2f}. Close it before the stock walks away from the strike.")
        if mark <= st_["price"] * 0.5:
            return ret("EXIT", "Half the debit is gone. The range or the vol view has failed.")
        b = r.get("bes") or []
        if len(b) == 2 and (S1 < b[0] or S1 > b[1]):
            return ret("EXIT", f"The stock is outside the breakevens (${b[0]:.2f}–${b[1]:.2f}). A calendar pays only near its strike.")
        if dte_now <= 7:
            return ret("EXIT", "A week or less left on the front month. Close, or roll the short leg out: its gamma now outweighs the decay left.")
    elif st_["meta"]["kind"] == "credit":
        if mark <= st_["price"] * 0.5:
            return ret("CLOSE", "Half the credit is captured. Buy it back and redeploy.")
        ps_, cs_ = _gnum(i.get("ps")), _gnum(i.get("cs"))
        if (ps_ and S1 <= ps_) or (cs_ and S1 >= cs_):
            return ret("EXIT", "Price is beyond a short strike. The range thesis is broken.")
        if dte_now <= 21:
            return ret("EXIT", "Inside 21 days. Gamma risk now outweighs the decay left.")
    else:
        if days >= p["time_stop"]:
            return ret("EXIT", f"Day {days:g}: the move you forecast has not come. Theta keeps charging.")
    if re_.get("ev_r") is not None and re_["ev_r"] < 0:
        return ret("EXIT", "At today's mark this is a negative-EV bet on your vol forecast.")
    return ret("HOLD", f"Still +{re_['ev_r'] * 100:.0f}¢ per $1 at today's mark on your forecast." if re_.get("ev_r") is not None else "Hold to the plan.")


# ---------- book heat: overlapping bets ----------
# Same-theme momentum names move together (Moskowitz & Grinblatt), so their risk partly duplicates.
# First-order Kelly with correlation: a new bet's size drops by the correlation-weighted risk already on.
def _gcorr(a: Dict[str, Any], b: Dict[str, Any], o: Dict[str, Any]) -> float:
    if a.get("ticker") and b.get("ticker") and a["ticker"] == b["ticker"]:
        return 1.0
    if a.get("theme") and b.get("theme") and a["theme"] == b["theme"] and a["theme"] != "Unclassified":
        return o.get("rho_same", 0.6)
    return o.get("rho_cross", 0.2)


def gr_book_heat(open_: List[Dict[str, Any]], new: Optional[Dict[str, Any]], o: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    o = o or {}
    items = [x for x in (open_ or []) if (x.get("risk") or 0) > 0]
    total = sum(x["risk"] for x in items)
    overlap, same_theme, same_ticker = 0.0, [], []
    if new and (new.get("ticker") or new.get("theme")):
        for x in items:
            overlap += _gcorr(x, new, o) * x["risk"]
            if x.get("ticker") and x["ticker"] == new.get("ticker"):
                same_ticker.append(x)
            elif x.get("theme") and x["theme"] == new.get("theme") and x["theme"] != "Unclassified":
                same_theme.append(x)
    den = sum(a["risk"] * b["risk"] * (1.0 if a is b else _gcorr(a, b, o)) for a in items for b in items)
    eff = total * total / den if den > 0 else 0.0
    by_theme: Dict[str, float] = {}
    for x in items:
        by_theme[x.get("theme") or "Unclassified"] = by_theme.get(x.get("theme") or "Unclassified", 0.0) + x["risk"]
    return {"items": items, "total": total, "overlap": overlap, "same_theme": same_theme, "same_ticker": same_ticker,
            "eff_bets": eff, "by_theme": by_theme, "theme": new.get("theme") if new else None}


# ---------- strikes: Moontower's matrix of strike pairs up to a target ----------
def gr_auto_step(S: float) -> float:
    return 0.5 if S < 25 else 1.0 if S < 100 else 2.5 if S < 250 else 5.0


def _gskew_iv(K, S, iv, T, cs, ps):
    if T <= 1e-9 or iv <= 0:
        return iv            # at expiry only intrinsic value counts
    z = math.log(K / S) / (iv * math.sqrt(T))
    sk = cs if z >= 0 else ps
    return max(iv * 0.3, iv * (1 + sk * _gclamp(abs(z) / 0.674, 0, 2.5)))


def _gopt_px(S, K, T, iv, cs, ps, typ):
    return _gbs(S, K, T, _gskew_iv(K, S, iv, T, cs, ps), typ)


def gr_strike_matrix(i: Dict[str, Any], r: Dict[str, Any], o: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    o = o or {}
    if not r or not r.get("dist") or r["mode"] != "dir" or r.get("two"):
        return None
    S, iv, T, d, bull = r["S"], r["iv"], r["T"], r["dist"], r["dir"] == "bull"
    target = _gnum(i.get("target")) or S
    cs, ps = (_gnum(o.get("call_skew")) or 0) / 100, (_gnum(o.get("put_skew")) or 0) / 100
    sT = iv * math.sqrt(T)
    if bull:
        lo, hi = S * math.exp(-0.75 * sT), max(target, S) * math.exp(0.35 * sT)
    else:
        lo, hi = min(target, S) * math.exp(-0.35 * sT), S * math.exp(0.75 * sT)
    step = _gnum(o.get("step")) or gr_auto_step(S)
    typ = "C" if bull else "P"
    strikes, px, bidA, askA, oiA, src = [], [], [], [], [], "model"
    chain = o.get("chain")
    if chain:
        li = 1 if bull else 2
        rows = [row for row in chain if lo <= row[0] <= hi and row[li] and (row[li][0] is not None or row[li][3] is not None)]
        if len(rows) > 16:
            m_ = int(math.ceil(len(rows) / 16))
            anchor = min(range(len(rows)), key=lambda j: abs(rows[j][0] - target))
            rows = [row for j, row in enumerate(rows) if (j - anchor) % m_ == 0]
        if len(rows) >= 2:
            src = "chain"
            strikes = [row[0] for row in rows]
            px = [row[li][0] if row[li][0] is not None else _gbs(S, row[0], T, row[li][3], typ) for row in rows]
            bidA, askA, oiA = [row[li][1] for row in rows], [row[li][2] for row in rows], [row[li][5] for row in rows]
            step = min(b - a for a, b in zip(strikes, strikes[1:]))
    if src == "model":
        nk = math.floor(hi / step) - math.ceil(lo / step) + 1
        if nk > 16:
            step *= math.ceil(nk / 16)
        k = math.ceil(lo / step) * step
        while k <= hi + 1e-9:
            strikes.append(round(k, 2))
            k += step
        px = [_gopt_px(S, K, T, iv, cs, ps, typ) for K in strikes]
        bidA = askA = oiA = [None] * len(strikes)
    ST = _gdist(S, d["mT"], d["sT"])
    fB = _gclamp(_gnum(o.get("f_budget")) or 0.03, 0.001, 0.5)

    def ev_of(pay, cost):
        v = pay(ST)
        e = float((_GW * v).sum())
        pw = float(_GW[v > cost].sum())
        g = float((_GW * np.log(np.maximum(1 + fB * (v - cost) / cost, 1e-9))).sum())
        return e - cost, pw, g

    def p_above(x):
        return 1 - _gN((math.log(x / S) - d["mT"]) / d["sT"])
    cells = []
    for a in range(len(strikes)):
        for b in range(a + 1, len(strikes)):
            L, Hk = strikes[a], strikes[b]
            wd = Hk - L
            cost = (px[a] - px[b]) if bull else (px[b] - px[a])
            if not cost > 0.01 or cost >= wd:
                continue
            pay = (lambda x, L=L, wd=wd: np.clip(x - L, 0, wd)) if bull else (lambda x, Hk=Hk, wd=wd: np.clip(Hk - x, 0, wd))
            ev, pw, g = ev_of(pay, cost)
            ia, ib = (a, b) if bull else (b, a)
            natural = (askA[ia] - bidA[ib]) if (askA[ia] is not None and bidA[ib] is not None) else None
            oi_min = min(oiA[a], oiA[b]) if (oiA[a] is not None and oiA[b] is not None) else None
            mid = (L + Hk) / 2
            cells.append({"L": L, "H": Hk, "w": wd, "cost": cost, "p_mid": cost / wd, "odds": (wd - cost) / cost,
                          "p_you_mid": p_above(mid) if bull else 1 - p_above(mid), "ev_r": ev / cost, "ev": ev, "p_win": pw,
                          "growth": g, "natural": natural, "oi_min": oi_min})
    outright = []
    for j, K in enumerate(strikes):
        cost = px[j]
        if not cost > 0.01:
            continue
        pay = (lambda x, K=K: np.maximum(x - K, 0)) if bull else (lambda x, K=K: np.maximum(K - x, 0))
        ev, pw, g = ev_of(pay, cost)
        outright.append({"K": K, "cost": cost, "ev_r": ev / cost, "p_win": pw, "growth": g, "oi": oiA[j]})
    min_oi = _gnum(o.get("min_oi"))
    min_oi = 100 if min_oi is None else min_oi
    ok = [c for c in cells if c["p_win"] >= 0.15 and c["ev_r"] > 0 and (c["oi_min"] is None or c["oi_min"] >= min_oi)]
    picks = []
    if ok:
        picks.append({"why": "Most edge per $1", "c": max(ok, key=lambda c: c["ev_r"])})
        picks.append({"why": "Best for your bet size", "c": max(ok, key=lambda c: c["growth"])})
        steady = [c for c in ok if c["ev_r"] >= 0.10]
        if steady:
            picks.append({"why": "Highest hit rate (EV ≥ +10¢)", "c": max(steady, key=lambda c: c["p_win"])})
    return {"strikes": strikes, "cells": cells, "outright": outright, "step": step, "picks": picks, "bull": bull,
            "target": target, "f_budget": fB, "src": src, "min_oi": min_oi}


def gr_expiry_table(i: Dict[str, Any], r: Dict[str, Any], o: Optional[Dict[str, Any]] = None) -> Optional[List[Dict[str, Any]]]:
    o = o or {}
    if not r or not r.get("dist") or r["mode"] != "dir" or r.get("two"):
        return None
    S, iv, d, legs, hold_cal = r["S"], r["iv"], r["dist"], r["legs"], r["hold_cal"]
    cs, ps = (_gnum(o.get("call_skew")) or 0) / 100, (_gnum(o.get("put_skew")) or 0) / 100
    cur = _gnum(i.get("dte"))
    feed_exp = [e for e in (o.get("expiries") or []) if e["dte"] >= max(5, hold_cal) and e.get("atm")]
    if feed_exp:
        Ds = [e["dte"] for e in feed_exp]
    else:
        Ds = sorted({x for x in (max(7, hold_cal), max(14, 2 * hold_cal), 21, 30, 45, 60, cur) if x and x >= max(5, hold_cal)})
    rows = []
    for D in sorted(Ds):
        T = D / 365
        fe = next((e for e in feed_exp if e["dte"] == D), None)
        ivE = fe["atm"] if fe else iv
        csE = fe["c25"] / 100 if (fe and fe.get("c25") is not None) else cs
        psE = fe["p25"] / 100 if (fe and fe.get("p25") is not None) else ps

        def chain_px(K, ty, fe=fe, T=T):
            if not fe:
                return None
            row = next((x for x in fe["strikes"] if abs(x[0] - K) < 1e-6), None)
            lg = row and (row[1] if ty == "C" else row[2])
            if not lg:
                return None
            return lg[0] if lg[0] is not None else (_gbs(S, K, T, lg[3], ty) if lg[3] is not None else None)

        def val(x, t, ivE=ivE, csE=csE, psE=psE):
            return sum(q * _gopt_px(x, K, t, ivE, csE, psE, ty) for ty, K, q, _ in legs)
        from_chain = [chain_px(K, ty) for ty, K, _, _ in legs]
        cost = sum(q * fc for (_, _, q, _), fc in zip(legs, from_chain)) if all(v is not None for v in from_chain) else val(S, T)
        max_loss = cost if cost > 0 else ((r["width"] + cost) if r.get("width") else None)
        if not max_loss or max_loss <= 0:
            continue

        def ev_at(excess, T=T, ivE=ivE, cost=cost, max_loss=max_loss):
            sT = ivE * math.sqrt(T)
            mT = excess - 0.5 * sT * sT
            v = np.asarray(_gpos(legs, _gdist(S, mT, sT), 0.0, iv), dtype=float)
            return (float((_GW * v).sum()) - cost) / max_loss
        rows.append({"D": D, "exp": fe["exp"] if fe else None, "atm": ivE,
                     "src": ("chain" if all(v is not None for v in from_chain) else "feed IV") if fe else "model",
                     "cost": cost, "max_loss": max_loss, "ev_r": ev_at(d["excess"] * min(1, D / hold_cal)),
                     "late_ev_r": ev_at(d["excess"] * min(1, D / (2 * hold_cal))),
                     "flat_r": (val(S, max(T - hold_cal / 365, 0)) - cost) / max_loss,
                     "p_mid": (cost / r["width"] if cost > 0 else 1 + cost / r["width"]) if r.get("width") else None,
                     "current": D == cur})
    return rows


# ---------- regime playbook: macro state → option structures ----------
# Direction comes from the War Room posture (narrative_regime_model). Vol comes from VIX against its own
# 5-year history and the VIX/VIX3M term ratio. Each cell lists first-choice, allowed and avoid structures.
GR_DIRS = {"risk_on": {"label": "Risk-on", "posture": "BUY_RIP"}, "recovery": {"label": "Recovery", "posture": "BUY_DIP"},
           "chop": {"label": "Chop", "posture": "NEUTRAL"}, "risk_off": {"label": "Risk-off", "posture": "AVOID"}}


GR_VOLS = {"cheap": {"label": "Cheap vol", "def": "VIX in the bottom 35% of 5 years, curve in contango"},
           "fair": {"label": "Fair vol", "def": "VIX between the 35th and 65th percentile, contango"},
           "rich": {"label": "Rich vol", "def": "VIX above the 65th percentile, still in contango"},
           "stressed": {"label": "Stressed vol", "def": "VIX at or above VIX3M (backwardation), any level"}}


GR_SNAME = {"long_call": "Long calls", "debit_call": "Call debit spreads", "credit_put": "Put credit spreads", "long_put": "Long puts",
            "debit_put": "Put debit spreads", "credit_call": "Call credit spreads", "long_straddle": "Long straddles",
            "iron_condor": "Iron condors", "calendar": "Calendars", "diagonal": "Call diagonals", "hedge": "SPY put-spread hedge", "cash": "Cash"}


GR_GRID_NAME = {"long_call": "Calls", "debit_call": "Call spreads", "credit_put": "Put credit spreads", "long_put": "Puts",
                "debit_put": "Put spreads", "credit_call": "Call credit spreads", "long_straddle": "Straddles", "iron_condor": "Condors",
                "calendar": "Calendars", "diagonal": "Diagonals", "hedge": "SPY hedge", "cash": "Cash"}


GR_SHORT_VOL = {"iron_condor", "credit_put", "credit_call"}


_NO_SHORT_VOL = "No new short vol in backwardation: the variance premium is thinnest when the curve inverts (Johnson 2017)."


GR_PLAYBOOK: Dict[str, Dict[str, Dict[str, Any]]] = {
    "risk_on": {
        "cheap": {"size": 1.0, "head": "Own convexity: calls and call spreads on leaders at the pivot.",
                  "primary": [("long_call", "Vol is cheap, so an outright call costs little more than a spread and keeps paying past T2."),
                              ("debit_call", "The default: defined risk and better odds on a specific target.")],
                  "ok": [("diagonal", "For leaders you plan to hold for weeks: the short front call pays part of the decay.")],
                  "avoid": [("credit_put", "Selling cheap premium: a small credit for the gap risk."), ("iron_condor", "Trends break ranges.")],
                  "note": "Low VIX with a confirmed uptrend is when vol-targeting funds add exposure, your \"mechanical bid stacking\"."},
        "fair": {"size": 1.0, "head": "Call spreads first; outright calls for A grades only.",
                 "primary": [("debit_call", "Defined risk; the short leg at your target sells back vol you do not need.")],
                 "ok": [("long_call", "A grades only: you pay full price for the tail past the target."),
                        ("credit_put", "Sold at support on a pullback to the 10/21 EMA."), ("diagonal", "For a multi-week leader hold.")],
                 "avoid": [("iron_condor", "Trends break ranges."), ("long_straddle", "Paying fair vol with no event and no compression.")]},
        "rich": {"size": 1.0, "head": "Sell the expensive side: put credit spreads at support, call spreads with the short leg at your target.",
                 "primary": [("credit_put", "Rich puts pay you to be long: the risk-reversal premium (Hull & Sinclair)."),
                             ("debit_call", "The short call at T1 or T2 sells back the rich vol.")],
                 "ok": [("diagonal", "The short front call is rich.")],
                 "avoid": [("long_call", "Paying rich vol for convexity you do not need."), ("long_straddle", "Buying rich vol."),
                           ("iron_condor", "A range trade fights the trend.")]},
        "stressed": {"size": 0.5, "head": "A shock inside an uptrend: small, defined-risk call spreads only.",
                     "primary": [("debit_call", "Defined risk; the short leg offsets part of the expensive vol.")],
                     "ok": [("credit_put", "Only once VIX/VIX3M is back under 1.0, and well below support.")],
                     "avoid": [("long_call", "Vol is at its most expensive."), ("iron_condor", _NO_SHORT_VOL),
                               ("credit_call", "Shorting a shock inside an uptrend.")],
                     "note": "Momentum crashes happen in panic states, at the rebound (Daniel & Moskowitz). Leaders can lag the first leg back up; take profits faster."},
    },
    "recovery": {
        "cheap": {"size": 1.0, "head": "Anticipate the turn cheaply: call spreads ahead of the trigger.",
                  "primary": [("debit_call", "Ahead of the trigger, as ANTICIPATION_ONLY allows (half size)."), ("long_call", "Cheap convexity for the turn; small.")],
                  "ok": [("calendar", "At the pivot strike while the stock bases: paid to wait, and long vega if vol wakes up."),
                         ("diagonal", "Long the back month for the turn, short the front while it bases.")],
                  "avoid": [("credit_call", "Shorting the bounce."), ("iron_condor", "The range is about to break.")]},
        "fair": {"size": 1.0, "head": "Call spreads on the first names through their triggers.",
                 "primary": [("debit_call", "Defined risk while the turn is unconfirmed.")],
                 "ok": [("credit_put", "At the moving average the stock is testing."), ("diagonal", "For a longer base."),
                        ("calendar", "At the pivot strike while it bases.")],
                 "avoid": [("iron_condor", "The range is about to break."), ("long_straddle", "No event, fair vol.")]},
        "rich": {"size": 1.0, "head": "Sell the fear: put credit spreads at support; call spreads with the short leg at T1.",
                 "primary": [("credit_put", "Vol is rich after the selloff and puts carry the skew premium; defined risk under support."),
                             ("debit_call", "The short leg sells back the rich vol.")],
                 "ok": [("diagonal", "The short front call is rich.")],
                 "avoid": [("long_call", "Buying vol after the spike."), ("long_straddle", "Buying vol after the spike.")]},
        "stressed": {"size": 0.5, "head": "Wait for the curve to turn: VIX back under VIX3M first.",
                     "primary": [("debit_call", "Tiny and defined risk, only on the strongest names.")],
                     "ok": [("credit_put", "Once VIX/VIX3M is back under 1.0.")],
                     "avoid": [("credit_call", "Bear rallies squeeze shorts."), ("iron_condor", _NO_SHORT_VOL), ("long_call", "Vol is at its most expensive.")],
                     "note": "Rebounds out of panics are led by the beaten-down names, not momentum leaders (Daniel & Moskowitz). Expect your leaders to lag the first leg."},
    },
    "chop": {
        "cheap": {"size": 0.5, "head": "No directional edge, so trade vol: calendars at the pin, straddles only on compression.",
                  "primary": [("calendar", "Sells front-month decay while the stock ranges; the long back month gains if cheap vol wakes up."),
                              ("long_straddle", "Only on compression names (daily BBUW 75+), where realized vol is about to expand and owning it is cheap.")],
                  "ok": [("debit_call", "Starter size ahead of a trigger, and only if entry mode allows longs."), ("debit_put", "Starter size on a confirmed breakdown."),
                         ("iron_condor", "Index or sector ETFs only, where IV sits above realized. The credit is thin.")],
                  "avoid": [("long_call", "Outright premium bleeds in a range."), ("credit_put", "Selling cheap downside with no posture.")],
                  "extra": [("hedge", "If you hold longs: SPY put spreads cost the least when VIX is low. 30–60 DTE, long about 3% OTM, short about 10% OTM.")]},
        "fair": {"size": 0.75, "head": "Range trades: condors on ETFs, calendars on single names.",
                 "primary": [("iron_condor", "In a range, implied vol usually beats realized (the variance premium), and contango says the curve is calm."),
                             ("calendar", "Paid while the stock pins near the strike.")],
                 "ok": [("credit_put", "At the bottom of the range."), ("credit_call", "At the top of the range.")],
                 "avoid": [("long_call", "Outright premium bleeds in a range."), ("long_put", "Outright premium bleeds in a range."),
                           ("long_straddle", "Unless the name is compressed.")]},
        "rich": {"size": 0.75, "head": "Sell premium with defined risk: condors and credit spreads at the range edges.",
                 "primary": [("iron_condor", "Rich vol with a calm curve is the classic premium-selling state."), ("credit_put", "At the bottom of the range."),
                             ("credit_call", "At the top of the range.")],
                 "ok": [("calendar", "Only where the name's own front month is above its back month.")],
                 "avoid": [("long_straddle", "Buying rich vol with no direction."), ("long_call", "Buying rich vol with no direction."),
                           ("long_put", "Buying rich vol with no direction.")]},
        "stressed": {"size": 0.25, "head": "Cash first. If anything, sell the inverted front month with a calendar.",
                     "primary": [("cash", "No posture and a stressed curve: the best trade is usually none.")],
                     "ok": [("calendar", "Front IV above back, so the calendar sells the rich month (an ORATS backtest improved SPY calendars by entering only in backwardation). Small: realized vol is high."),
                            ("debit_put", "Starter size, on a breakdown trigger.")],
                     "avoid": [("iron_condor", _NO_SHORT_VOL), ("credit_put", _NO_SHORT_VOL), ("credit_call", _NO_SHORT_VOL),
                               ("long_straddle", "Vol is at its most expensive.")]},
    },
    "risk_off": {
        "cheap": {"size": 0.75, "head": "Protection is cheap: put spreads on breakdowns, and hedge the long book.",
                  "primary": [("debit_put", "Breakdown triggers, defined risk."), ("hedge", "SPY put spread, 30–60 DTE: insurance costs the least when VIX is low.")],
                  "ok": [("long_put", "Vol is cheap enough to own outright on the cleanest breakdowns.")],
                  "avoid": [("iron_condor", "Range trades get run over in a selloff."), ("credit_put", "Selling cheap downside into a downtrend.")]},
        "fair": {"size": 0.75, "head": "Put spreads on breakdowns; sell call spreads into reflex rallies.",
                 "primary": [("debit_put", "Breakdown triggers, defined risk."), ("hedge", "SPY put spread sized to your long book.")],
                 "ok": [("credit_call", "At resistance after a reflex rally."), ("long_put", "A grades only.")],
                 "avoid": [("iron_condor", "Range trades get run over in a selloff."), ("credit_put", "Selling downside into a downtrend.")]},
        "rich": {"size": 0.75, "head": "Sell the bounce: call credit spreads at resistance, put spreads instead of puts.",
                 "primary": [("credit_call", "Rich calls at resistance; bear rallies fade."), ("debit_put", "Put skew is steep, so the put you sell is rich too.")],
                 "ok": [("hedge", "Pricier now: use put spreads, never outright puts.")],
                 "avoid": [("long_put", "Paying the richest vol."), ("iron_condor", "A range trade in a downtrend."), ("credit_put", "Selling downside into a downtrend.")]},
        "stressed": {"size": 0.5, "head": "Defense: keep the hedges you have, add no short vol, take bear profits fast.",
                     "primary": [("cash", "Once the curve inverts, much of the move is often done.")],
                     "ok": [("debit_put", "Small, on fresh breakdowns only."), ("credit_call", "Far above resistance, after VIX/VIX3M turns down.")],
                     "avoid": [("long_put", "Vol is at its peak."), ("iron_condor", _NO_SHORT_VOL), ("credit_put", "Selling puts into a panic.")],
                     "note": "Panic states end in sharp rebounds led by the losers (Daniel & Moskowitz). Bear trades need fast profit-taking."},
    },
}


def _gordinal(n: float) -> str:
    k = _jr(n)
    v = k % 100
    suf = "th" if 11 <= v <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suf}"


def gr_regime_state(i: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    posture = i.get("posture") if i else None
    if not posture:
        return None
    dr = {"BUY_RIP": "risk_on", "BUY_DIP": "recovery", "AVOID": "risk_off"}.get(posture, "chop")
    vix, pctl, ratio, spy_hv = (_gnum(i.get(x)) for x in ("vix", "vixPct", "vixRatio", "spyHv"))
    why = [f"Posture {posture}{', entry mode ' + i['mode'] if i.get('mode') else ''} → {GR_DIRS[dr]['label'].lower()}"]
    notes: List[str] = []
    vol_known = True
    if ratio is not None and ratio >= 1:
        vol = "stressed"
        why.append(f"VIX/VIX3M {ratio:.2f}: the curve is inverted (backwardation)")
    elif pctl is not None:
        vol = "cheap" if pctl <= 35 else "rich" if pctl >= 65 else "fair"
        why.append(f"VIX {'—' if vix is None else f'{vix:g}'} sits at the {_gordinal(pctl)} percentile of 5 years")
    elif vix is not None:
        vol = "cheap" if vix <= 14 else "rich" if vix > 20 else "fair"
        why.append(f"VIX {vix:g} (no percentile, so level bands: 14 and below cheap, above 20 rich)")
    else:
        vol, vol_known = "fair", False
        why.append("No VIX data: vol assumed fair")
    if ratio is not None and ratio < 1:
        why.append(f"VIX/VIX3M {ratio:.2f}: contango{', steep' if ratio <= 0.9 else ''}")
    flat = ratio is not None and 0.95 <= ratio < 1
    if flat:
        notes.append("The VIX curve is nearly flat (0.95–1.0). Short-vol trades are treated as one step closer to stressed: none is a first choice.")
    vrp = None
    if vix is not None and spy_hv:
        vrp = math.log(vix / spy_hv)
        if vrp < 0 and vol != "stressed":
            notes.append(f"SPY is realizing {spy_hv:.1f}% against a VIX of {vix:g}: implied is below realized, so owning options is cheap and selling them is not paid.")
        elif vrp > 0.5:
            notes.append(f"VIX is {_jr((vix / spy_hv - 1) * 100)}% above SPY's realized vol ({spy_hv:.1f}%). A wide variance premium pays premium sellers, "
                         "and it has predicted better index returns over the next quarter (Bollerslev, Tauchen & Zhou).")
    cell = GR_PLAYBOOK[dr][vol]
    size = cell["size"]
    carry_unwind = i.get("carry") == "UNWIND"
    if carry_unwind:
        size *= 0.6
        notes.append("Carry unwind (USDJPY): size cut 40%, inside your Capital Flows rule of 30–50%.")
    bear_steep = i.get("curve") == "BEAR_STEEPENER"
    if bear_steep:
        notes.append("Bear steepener: multiple compression hits long-duration growth hardest. Outright calls drop to \"allowed\"; prefer spreads and tight MA entries.")
    if cell.get("note"):
        notes.append(cell["note"])
    return {"dir": dr, "vol": vol, "flat": flat, "vrp": vrp, "vol_known": vol_known, "carry_unwind": carry_unwind,
            "bear_steep": bear_steep, "posture": posture, "mode": i.get("mode") or None,
            "label": f"{GR_DIRS[dr]['label']} · {GR_VOLS[vol]['label']}", "cell": cell, "size": size, "why": why, "notes": notes}


def gr_role_of(rg: Dict[str, Any], sid: str) -> Dict[str, str]:
    c = rg["cell"]
    for role in ("primary", "ok", "avoid"):
        hit = next((x for x in c.get(role, []) if x[0] == sid), None)
        if hit:
            r = role
            if r == "primary" and rg.get("flat") and sid in GR_SHORT_VOL:
                r = "ok"
            if r == "primary" and rg.get("bear_steep") and sid == "long_call":
                r = "ok"
            return {"role": r, "why": hit[1]}
    d = GR_STRUCTS[sid]["dir"] if sid in GR_STRUCTS else None
    if rg["dir"] == "risk_off" and d == "bull":
        return {"role": "avoid", "why": "Posture AVOID: no new longs."}
    if rg["dir"] in ("risk_on", "recovery") and d == "bear":
        return {"role": "avoid", "why": "Shorts fight the tape."}
    if rg["vol"] == "stressed" and sid in GR_SHORT_VOL:
        return {"role": "avoid", "why": _NO_SHORT_VOL}
    return {"role": "neutral", "why": "Not on this cell's list: graded on its own merits."}


def gr_primary_names(rg: Dict[str, Any]) -> str:
    return ", ".join(GR_SNAME[x[0]].lower() for x in rg["cell"]["primary"])


def gr_iv_at(expiries: List[Dict[str, Any]], D: float) -> Optional[float]:
    """Total-variance interpolation of ATM IV at D days; None beyond the listed range (+25%)."""
    pts = sorted((e["dte"], e["atm"]) for e in (expiries or []) if e.get("atm") and e["dte"] > 0)
    if not pts:
        return None
    if D <= pts[0][0]:
        return pts[0][1]
    if D >= pts[-1][0]:
        return pts[-1][1] if D <= pts[-1][0] * 1.25 else None
    for (t1, v1), (t2, v2) in zip(pts, pts[1:]):
        if t2 >= D:
            w = v1 * v1 * t1 + (v2 * v2 * t2 - v1 * v1 * t1) * (D - t1) / (t2 - t1)
            return math.sqrt(max(w, 1e-8) / D)
    return None


def gr_name_vol(src: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A name's own vol: level against realized and its own history, term slope, skew."""
    if not src:
        return None
    c25 = p25 = None
    if src.get("expiries"):
        iv30 = src.get("iv30") or gr_iv_at(src["expiries"], 30)
        iv60 = gr_iv_at(src["expiries"], 60)
        es = [x for x in src["expiries"] if x.get("atm")]
        if es:
            e = min(es, key=lambda x: abs(x["dte"] - 30))
            c25, p25 = e.get("c25"), e.get("p25")
    else:
        iv30 = _gnum(src.get("iv")) / 100 if _gnum(src.get("iv")) is not None else None
        iv60 = _gnum(src.get("iv2")) / 100 if _gnum(src.get("iv2")) is not None else None
        c25, p25 = _gnum(src.get("callSkew")), _gnum(src.get("putSkew"))
    hv = _gnum(src.get("hv20") if src.get("hv20") is not None else src.get("hv"))
    ivr = _gnum(src.get("ivr"))
    vr = math.log(iv30 * 100 / hv) if (iv30 and hv) else None
    # IV usually sits ~15% (log) above realized, so 0.15 is "fair"; IV rank 50 is mid-range.
    rs = ws = 0.0
    if vr is not None:
        rs += 0.7 * _gclamp((vr - 0.15) / 0.30, -1, 1)
        ws += 0.7
    if ivr is not None:
        rs += 0.3 * _gclamp((ivr - 50) / 40, -1, 1)
        ws += 0.3
    rich = rs / ws if ws else None
    level = None if rich is None else "rich" if rich >= 0.35 else "cheap" if rich <= -0.35 else "fair"
    slope = iv30 / iv60 - 1 if (iv30 and iv60) else None
    term = None if slope is None else "inverted" if slope >= 0.05 else "steep" if slope <= -0.08 else "normal"
    return {"iv30": iv30, "iv60": iv60, "hv": hv, "ivr": ivr, "vr": vr, "rich": rich, "level": level, "slope": slope, "term": term,
            "c25": c25, "p25": p25}


def gr_name_fit(sid: str, nv: Optional[Dict[str, Any]], o: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    o = o or {}
    s, w = 0.0, []
    if not nv:
        return {"score": 0.0, "why": w}
    rich, cheap = nv["level"] == "rich", nv["level"] == "cheap"
    inv, steep = nv["term"] == "inverted", nv["term"] == "steep"
    vol_txt = ", ".join(x for x in ((f"IV/HV {math.exp(nv['vr']):.2f}" if nv["vr"] is not None else ""),
                                    (f"IV rank {_jr(nv['ivr'])}" if nv["ivr"] is not None else "")) if x)
    ed = o.get("earnings_days")
    e_soon = ed is not None and 0 <= ed <= 30
    calls_bid = nv["c25"] is not None and nv["c25"] >= 0
    put_skew = nv["p25"] is not None and nv["p25"] >= 12
    R, C = f"Rich vol ({vol_txt})", f"Cheap vol ({vol_txt})"

    def add(d, t):
        nonlocal s
        s += d
        w.append(t)
    if sid == "long_call":
        if cheap: add(2, f"{C}: convexity costs little")
        if rich: add(-2, f"{R}: a spread sells part of it back")
        if calls_bid: add(-0.5, "Calls are bid over ATM: upside is expensive")
    elif sid == "debit_call":
        if rich: add(1, f"{R}: the short call sells it back")
        if calls_bid: add(0.5, "Calls bid over ATM: the short leg collects that")
    elif sid == "credit_put":
        if rich: add(2, f"{R}: you are paid to be long")
        if cheap: add(-2, f"{C}: a thin credit for the gap risk")
        if put_skew: add(1, f"Puts carry {nv['p25']:.0f}% skew: the risk-reversal premium")
        if e_soon: add(-1.5, "Earnings inside 30 days: gap risk through the short put")
    elif sid == "long_put":
        if cheap: add(2, f"{C}: protection is cheap")
        if rich: add(-2, f"{R}: a put spread sells part of it back")
        if put_skew: add(-0.5, "Steep put skew: outright puts pay the most premium")
    elif sid == "debit_put":
        if put_skew: add(1, "Steep put skew makes the put you sell rich")
        if rich: add(0.5, f"{R}: the short put sells some back")
    elif sid == "credit_call":
        if rich: add(2, f"{R}: rich calls to sell")
        if cheap: add(-2, f"{C}: a thin credit")
        if calls_bid: add(1, "Calls bid over ATM: rich to sell")
        if e_soon: add(-1.5, "Earnings inside 30 days: gap risk through the short call")
    elif sid == "long_straddle":
        if cheap: add(2, f"{C}: owning the move is cheap")
        if rich: add(-2, f"{R}: you would pay up for the move")
        if steep: add(1, "Front IV well below the back month: short-dated vol is the cheap part (Vasquez)")
        if inv: add(-1, "Front IV above the back month: short-dated vol is the expensive part")
        if o.get("bbuw") is not None and o["bbuw"] >= 75: add(1, f"Daily BBUW {_jr(o['bbuw'])}: compression before expansion")
    elif sid == "iron_condor":
        if rich: add(2, f"{R}: premium worth selling")
        if cheap: add(-1.5, f"{C}: a thin credit")
        if e_soon: add(-2, "Earnings inside 30 days: a condor sells the event cheap")
        if inv: add(-0.5, "An inverted front month often means an event or stress")
    elif sid == "calendar":
        if inv: add(2, f"Front IV {nv['slope'] * 100:.0f}% over the back month: sell the rich front")
        if steep: add(-2, "Steep contango: the back month you buy is the expensive one")
        if nv["ivr"] is not None and nv["ivr"] <= 35: add(1, f"IV rank {_jr(nv['ivr'])}: back-month vega is cheap")
        if e_soon: add(-1, "Earnings inside the front month: the short leg holds the event")
    elif sid == "diagonal":
        if inv: add(1, "Inverted term: the short front call is rich")
        if rich: add(0.5, f"{R}: the short call sells it back")
    return {"score": s, "why": w}


def gr_name_advice(rg: Optional[Dict[str, Any]], nv: Optional[Dict[str, Any]], o: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Rank every gradeable structure for one name in today's cell: the cell's role first, then the name's own vol."""
    o = o or {}
    if not rg:
        return []
    W = {"primary": 3.0, "ok": 1.5, "neutral": -1.5, "avoid": -5.0}   # off-list needs a strong name fit to show
    out = []
    for sid in GR_STRUCTS:
        fit, f, d = gr_role_of(rg, sid), gr_name_fit(sid, nv, o), GR_STRUCTS[sid]["dir"]
        score = W[fit["role"]] + f["score"]
        why = ([] if fit["role"] == "neutral" else [fit["why"]]) + f["why"]
        if o.get("dir_hint") and d in ("bull", "bear"):
            if d == o["dir_hint"]:
                score += 1
            else:
                score -= 1.5
                why.append(f"The War Room trigger on this name is {'bullish' if o['dir_hint'] == 'bull' else 'bearish'}")
        if rg.get("mode") == "CASH" and d == "bull":
            score = -99.0
            why.insert(0, "Entry mode CASH: no new longs")
        out.append({"sid": sid, "label": GR_SNAME[sid], "role": fit["role"], "score": score, "why": why})
    return sorted(out, key=lambda a: -a["score"])


# ---------- grader data: the lab's chains and bars, plus War Room files when present ----------
def _gr_interp(x: float, pts: List[Tuple[float, float]]) -> Optional[float]:
    pts = sorted(p for p in pts if p[0] is not None and p[1] is not None)
    if not pts:
        return None
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def gr_expiries(cons: List[dict], spot: float) -> List[Dict[str, Any]]:
    """Chain contracts (extract_contract rows) -> per expiry: ATM IV at spot, Moontower 25-delta skew
    (25d IV / ATM IV - 1, in %), and compact strike rows [k, call[mid,bid,ask,iv,delta,oi], put[...]]."""
    by_exp: Dict[Tuple[str, int], List[dict]] = {}
    for c in cons:
        if c and c.get("strike") and c.get("expiration") and c.get("dte") is not None and c["dte"] > 0 and c.get("type") in ("call", "put"):
            by_exp.setdefault((c["expiration"], c["dte"]), []).append(c)
    out = []
    for (exp, dte), legs in sorted(by_exp.items(), key=lambda kv: kv[0][1]):
        by_k: Dict[float, List[float]] = {}
        for c in legs:
            if c.get("iv"):
                by_k.setdefault(c["strike"], []).append(c["iv"])
        atm = _gr_interp(spot, [(k, sum(v) / len(v)) for k, v in by_k.items()])
        c25 = _gr_interp(0.25, [(c["delta"], c["iv"]) for c in legs if c["type"] == "call" and c.get("iv") and c.get("delta") is not None])
        p25 = _gr_interp(-0.25, [(c["delta"], c["iv"]) for c in legs if c["type"] == "put" and c.get("iv") and c.get("delta") is not None])
        sk = (lambda v: round((v / atm - 1) * 100, 2) if (v and atm) else None)

        def leg(c):
            if not c:
                return None
            mid = c.get("mid")
            return [mid, c.get("bid"), c.get("ask"), c.get("iv"), c.get("delta"), None if c.get("oi") is None else int(c["oi"])]
        rows: Dict[float, Dict[str, dict]] = {}
        for c in legs:
            rows.setdefault(c["strike"], {})[c["type"]] = c
        out.append({"exp": exp, "dte": int(dte), "atm": atm, "c25": sk(c25), "p25": sk(p25),
                    "strikes": [[k, leg(v.get("call")), leg(v.get("put"))] for k, v in sorted(rows.items())]})
    return out


def gr_conviction_points(e: Dict[str, Any]) -> int:
    """Same points as daily_screener.assign_conviction (HIGH >= 7, MED >= 4)."""
    wb, db_, tt, ir = (e.get("weekly_bbuw") or 0), (e.get("daily_bbuw") or 0), (e.get("trend_template") or 0), (e.get("industry_rank") or 99)
    p = int(wb >= 60) + int(wb >= 75) + int(db_ >= 60) + int(db_ >= 75) + int(tt >= 6) + int(tt == 8) + int(ir <= 10) + int(ir <= 3)
    p += {"STANDARD": 1, "STRONG": 2}.get(e.get("pivot_8w_tier") or "", 0)
    p += {"WATCH": 1, "STANDARD": 2, "STRONG": 3}.get(e.get("ep_tier") or "", 0)
    return int(p)


def gr_warroom_fields(tk: str, wr: Dict[str, Any]) -> Dict[str, Any]:
    e = (wr or {}).get("entries", {}).get(tk)
    out: Dict[str, Any] = {}
    if e:
        out = {k: e.get(k) for k in ("conviction", "theme", "theme_rank", "daily_bbuw", "pivot_8w_tier", "ep_tier", "high_20d")}
        out["conviction_points"] = gr_conviction_points(e)
    t = (wr or {}).get("triggers", {}).get(tk)
    if t:
        bull = (t.get("direction") or "bullish") == "bullish"
        out["trigger"] = {"price": t.get("pivot_high") if bull else t.get("pivot_low"), "stop": t.get("stop_level"),
                          "direction": "bull" if bull else "bear",
                          "src": f"{t.get('trigger_type', 'trigger')} {t.get('timeframe', '')} {str(t.get('trigger_time', ''))[:16]}".strip()}
    elif e and e.get("high_20d"):
        out["trigger"] = {"price": e.get("high_20d"), "stop": None, "direction": "bull", "src": "20-day high"}
    return out


def gr_spy_read(cfg: Dict[str, Any], bench_bars: Dict[str, pd.DataFrame], hvs: Dict[str, float]) -> Optional[Dict[str, Any]]:
    """SPY 30- and 90-day ATM IV from one chain: a VIX and VIX/VIX3M proxy when the War Room files are absent."""
    rows = st.session_state.get("vol_res") or []
    hit = next((r for r in rows if r.get("sym") == "SPY"), None)
    if hit:
        return hit
    if cfg["source"] not in ("massive", "demo") or "SPY" not in bench_bars:
        return None
    spot = float(bench_bars["SPY"]["close"].iloc[-1])

    def build():
        raw = fetch_chain("SPY", 100, cfg["source"], cfg["key"], spot, hvs.get("SPY", 0.15), cfg["strip"], band=0.06)
        cons = [x for x in (extract_contract(r, date.today()) for r in raw) if x]
        sp = next((x["spot"] for x in cons if x["spot"]), None) or spot
        return chain_vol_read("SPY", cons, sp, hvs.get("SPY", np.nan))
    return memo(("gr_spy", date.today().isoformat(), session_phase(), cfg["source"], cfg["strip"]), build)


def gr_ticker(tk: str, cfg: Dict[str, Any], uni: pd.DataFrame, bars: Dict[str, pd.DataFrame],
              bench_bars: Dict[str, pd.DataFrame], wr: Dict[str, Any]) -> Dict[str, Any]:
    """Everything the grader fills for one ticker: spot, HV20, ADR, the chain by expiry, IV rank, earnings, War Room fields."""
    df = bars.get(tk) if tk in bars else bench_bars.get(tk)
    if df is None:
        got, _ = get_bars([tk], UNIVERSE_DAYS, cfg["source"], cfg["key"], cfg["drop_partial"])
        df = got.get(tk)
    if df is None or len(df) < 25:
        raise PlanError(f"No daily bars for {tk}.")
    close = df["close"].astype(float)
    spot = float(close.iloc[-1])
    hv = float(np.log(close).diff().iloc[-20:].std() * math.sqrt(252))
    adr = float(((df["high"] / df["low"] - 1) * 100).iloc[-20:].mean())

    def build():
        raw = fetch_chain(tk, 95, cfg["source"], cfg["key"], spot, hv, cfg["strip"], band=0.30)
        return [x for x in (extract_contract(r, date.today()) for r in raw) if x]
    cons = memo(("gr_chain", tk, date.today().isoformat(), session_phase(), cfg["source"], cfg["strip"]), build)
    sp = next((x["spot"] for x in cons if x.get("spot")), None) or spot
    exps = gr_expiries(cons, sp)
    iv30 = gr_iv_at(exps, 30)
    row = uni.set_index("ticker").loc[tk] if (len(uni) and tk in set(uni["ticker"])) else None
    ivr, ivr_src = None, None
    if row is not None and "bc_iv_rank" in row.index and pd.notna(row.get("bc_iv_rank")):
        ivr, ivr_src = float(row["bc_iv_rank"]) * 100, "Barchart"
    elif iv30:
        rk, _, n_ = iv_rank(tk, iv30)
        if rk is not None:
            ivr, ivr_src = rk * 100, f"Vol desk archive (n={n_})"
    earn = None
    if row is not None and "bc_earn" in row.index and pd.notna(row.get("bc_earn")):
        earn = pd.Timestamp(row["bc_earn"]).date().isoformat()
    theme = (str(row["theme"]) if (row is not None and row.get("theme")) else None)
    trank = _gnum(row.get("theme_rank")) if (row is not None and "theme_rank" in row.index) else None
    w = gr_warroom_fields(tk, wr)
    return {"t": tk, "spot": sp, "hv20": hv * 100, "adr": adr, "iv30": iv30, "ivr": ivr, "ivr_src": ivr_src, "earnings": earn,
            "theme": theme or w.get("theme"), "theme_rank": trank if trank is not None else _gnum(w.get("theme_rank")),
            "quotes": any(c.get("bid") is not None for c in cons), "warroom": w, "expiries": exps,
            "asof": datetime.now().isoformat(timespec="minutes"), "n_contracts": len(cons)}


def gr_quote(T: Dict[str, Any], E: Dict[str, Any], structure: str, strikes: Dict[str, Any],
             B: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Price a structure from the chain: mid (or IV-implied mid without quotes), and the natural bid/ask from the legs."""
    meta = GR_STRUCTS[structure]
    if meta.get("two") and not B:
        return None

    def snap(X, K, ty):
        li = 1 if ty == "C" else 2
        rows = [r for r in X["strikes"] if r[li] and (r[li][0] is not None or r[li][3] is not None)]
        return min(rows, key=lambda r: abs(r[0] - K)) if rows else None
    tmp = gr_build({"structure": structure, "price": 0.01, **strikes, "dte": E["dte"], "dte2": B["dte"] if B else ""})
    if tmp["errs"]:
        return None
    legs = []
    for ty, K, q, dT in tmp["legs"]:
        X = B if dT else E
        r = snap(X, K, ty)
        if not r:
            return None
        lg = r[1] if ty == "C" else r[2]
        mid = lg[0] if lg[0] is not None else _gbs(T["spot"], r[0], max(X["dte"], 1) / 365, lg[3], ty)
        legs.append({"ty": ty, "K": r[0], "q": q, "mid": float(mid), "bid": lg[1], "ask": lg[2], "back": bool(dT)})
    if structure == "calendar" and legs[0]["K"] != legs[1]["K"]:
        return None
    net = sum(l_["q"] * l_["mid"] for l_ in legs)
    has_q = all(l_["bid"] is not None and l_["ask"] is not None for l_ in legs)
    pay = sum(l_["q"] * (l_["ask"] if l_["q"] > 0 else l_["bid"]) for l_ in legs) if has_q else None
    get = sum(l_["q"] * (l_["bid"] if l_["q"] > 0 else l_["ask"]) for l_ in legs) if has_q else None
    debit = meta["kind"] == "debit"
    price = net if debit else -net
    bid = (get if debit else -pay) if has_q else None
    ask = (pay if debit else -get) if has_q else None
    ks = [l_["K"] for l_ in legs]
    if structure == "diagonal":
        snapped = {"lo": next(l_["K"] for l_ in legs if l_["back"]), "hi": next(l_["K"] for l_ in legs if not l_["back"])}
    elif len(meta["strikes"]) == 2:
        snapped = {"lo": min(ks), "hi": max(ks)}
    elif len(meta["strikes"]) == 4:
        s4 = sorted(ks)
        snapped = {"pl": s4[0], "ps": s4[1], "cs": s4[2], "cl": s4[3]}
    else:
        snapped = {"k": ks[0]}
    return {"price": price, "bid": bid, "ask": ask, "has_q": has_q, "snapped": snapped}


def gr_fill(T: Dict[str, Any], E: Dict[str, Any], vals: Dict[str, Any], fresh: bool = False,
            keep_setup: bool = False) -> Tuple[Dict[str, Any], List[str], str]:
    """Port of the artifact's Fill from feed: returns field updates, what was filled, and the price hint."""
    up: Dict[str, Any] = {}
    filled: List[str] = []
    up.update({"spot": round(T["spot"], 2), "dte": float(E["dte"]), "hv": round(T["hv20"], 1), "adr": round(T["adr"], 2)})
    if E.get("atm"):
        up["iv"] = round(E["atm"] * 100, 1)
    filled.append("price, IV, DTE, HV20, ADR")
    up["ivr"] = float(_jr(T["ivr"])) if T.get("ivr") is not None else None
    if T.get("ivr") is not None:
        filled.append(f"IV rank ({T['ivr_src']})")
    if E.get("c25") is not None:
        up["callSkew"] = float(E["c25"])
    if E.get("p25") is not None:
        up["putSkew"] = float(E["p25"])
    up["earnings"] = bool(T.get("earnings") and T["earnings"] <= E["exp"])
    if T.get("earnings"):
        filled.append(f"earnings {T['earnings']}")
    w = T.get("warroom") or {}
    up["conv"] = float(w["conviction_points"]) if w.get("conviction_points") is not None else None
    if w.get("conviction_points") is not None:
        filled.append(f"conviction {w['conviction_points']} ({w.get('conviction')})")
    else:
        filled.append("not on the War Room watchlist: conviction blank")
    up["themeRank"] = float(T["theme_rank"]) if T.get("theme_rank") is not None else None
    if w.get("daily_bbuw") is not None:
        up["bbuw"] = float(_jr(w["daily_bbuw"]))
    trig = w.get("trigger") or {}
    if trig.get("price"):
        up["pivot"] = round(float(trig["price"]), 2)
        filled.append(f"trigger {float(trig['price']):.2f} ({trig.get('src')})")
        up["stop"] = round(float(trig["stop"]), 2) if trig.get("stop") else None
    else:
        up["pivot"], up["stop"] = None, None
    up["resist"] = None
    structure = vals.get("structure")
    meta = GR_STRUCTS[structure]
    if not keep_setup and meta["mode"] == "dir" and vals.get("setup") != "bear":
        if w.get("pivot_8w_tier") in ("STRONG", "STANDARD", "PROXIMITY"):
            up["setup"] = "pivot8w"
        elif w.get("ep_tier") in ("WATCH", "STANDARD", "STRONG"):
            up["setup"] = "ep"
    B = None
    if meta.get("two"):
        cands = [e for e in T["expiries"] if e["dte"] >= E["dte"] + 21 and e.get("atm")]
        B = min(cands, key=lambda e: abs(e["dte"] - E["dte"] - 28)) if cands else None
        if B:
            up.update({"dte2": float(B["dte"]), "iv2": round(B["atm"] * 100, 1)})
            filled.append(f"back month {B['exp']} (IV {B['atm'] * 100:.1f}%)")
        else:
            filled.append("no back month 3+ weeks after this expiry: pick an earlier front month")
        up["ivx"] = None
    hold = _gnum(vals.get("hold")) or 5
    Hx = _gnum(vals.get("hurst")) or 0.6
    sigH = ((T["hv20"] or (E.get("atm") or 0.4) * 100) / 100) / math.sqrt(252) * hold ** Hx

    def listed_in(X, ty):
        li = 1 if ty == "C" else 2
        return [r[0] for r in X["strikes"] if r[li] and (r[li][0] is not None or r[li][3] is not None)] if X else []

    def near_in(ks, x, not_=None):
        ks = [k for k in ks if k != not_]
        return min(ks, key=lambda k: abs(k - x)) if ks else None

    def near(x, ty, not_=None):
        return near_in(listed_in(E, ty), x, not_)
    S0 = T["spot"]
    ks = listed_in(E, "C") + listed_in(E, "P")
    k_min, k_max = (min(ks), max(ks)) if ks else (0, 0)
    in_range = lambda v: _gnum(v) is not None and k_min <= _gnum(v) <= k_max  # noqa: E731
    back_c = listed_in(B, "C")
    fits = (not fresh and all(in_range(vals.get(f)) for f in meta["strikes"])
            and (len(meta["strikes"]) != 2 or (_gnum(vals.get("lo")) or 0) < (_gnum(vals.get("hi")) or 0))
            and (structure != "calendar" or _gnum(vals.get("k")) in back_c)
            and (structure != "diagonal" or _gnum(vals.get("lo")) in back_c))
    strikes = {f: _gnum(vals.get(f)) for f in ("lo", "hi", "k", "pl", "ps", "cs", "cl")}
    if not fits and ks:
        upm = lambda m: S0 * math.exp(m * sigH)  # noqa: E731
        if structure == "debit_call":
            a = near(S0, "C")
            strikes.update(lo=a, hi=near(max(upm(1), a * 1.001), "C", a))
        elif structure == "debit_put":
            a = near(S0, "P")
            strikes.update(hi=a, lo=near(min(upm(-1), a * 0.999), "P", a))
        elif structure == "credit_put":
            a = near(upm(-0.5), "P")
            strikes.update(hi=a, lo=near(upm(-1.5), "P", a))
        elif structure == "credit_call":
            a = near(upm(0.5), "C")
            strikes.update(lo=a, hi=near(upm(1.5), "C", a))
        elif structure == "iron_condor":
            ps_ = near(upm(-1), "P")
            cs_ = near(upm(1), "C")
            strikes.update(ps=ps_, pl=near(upm(-1.5), "P", ps_), cs=cs_, cl=near(upm(1.5), "C", cs_))
        elif structure == "calendar":
            both = [k for k in listed_in(E, "C") if k in back_c]
            strikes.update(k=near_in(both or listed_in(E, "C"), S0))
        elif structure == "diagonal":
            a = near_in(back_c or listed_in(E, "C"), S0)
            strikes.update(lo=a, hi=near_in([k for k in listed_in(E, "C") if a is not None and k > a], upm(1)))
        else:
            strikes.update(k=near(S0, "P" if structure == "long_put" else "C"))
        filled.append(("strike at the money, listed in both months" if structure == "calendar" else
                       "long call at the money (back month), short call near T1 (front)" if structure == "diagonal" else
                       "strikes set from ATM to the T1 move"))
    tg = _gnum(vals.get("target"))
    sgn = 1 if meta["dir"] == "bull" else -1
    stale = tg is None or tg <= 0 or sgn * math.log(tg / S0) <= 0 or abs(math.log(tg / S0)) > 4 * sigH
    if meta["mode"] == "dir" and stale:
        up["target"] = round(S0 * math.exp(sgn * sigH), 2)
        filled.append("target set to T1: set your probability")
    q = gr_quote(T, E, structure, strikes, B)
    hint = "Your limit, per share"
    for f in meta["strikes"]:
        up[f] = strikes.get(f)
    if q:
        up.update({k: float(v) for k, v in q["snapped"].items()})
        up["price"] = round(q["price"], 2)
        up["bid"] = round(q["bid"], 2) if q["bid"] is not None else None
        up["ask"] = round(q["ask"], 2) if q["ask"] is not None else None
        if q["has_q"]:
            hint = ("Mid from the chain. Bid/ask is the legs' natural, the worst case: a package order usually fills inside it, "
                    "so enter your broker's package quote." if structure not in ("long_call", "long_put") else "Mid from the chain.")
        else:
            hint = "IV-implied mid (no quotes on Options Starter). Add bid/ask from your broker."
        if fits:
            filled.append("strikes snapped to listed strikes")
    return up, filled, hint


# ---------- grader UI state ----------
# Widget values live in st.session_state["gr_vals"] as well as under each widget key, so a field hidden for one
# structure keeps its value, and buttons can fill fields through callbacks (which run before widgets exist).
GR_NUM = {"spot", "lo", "hi", "k", "pl", "ps", "cs", "cl", "price", "bid", "ask", "dte", "dte2", "hold", "conv", "themeRank", "bbuw",
          "histMove", "pivot", "adr", "iv", "iv2", "ivx", "hv", "ivr", "target", "p", "volf", "sleeve", "baseRisk", "stop", "resist",
          "timeStop", "hurst", "heatCap", "rhoSame", "rhoCross", "skStep", "callSkew", "putSkew", "vix", "vixPct", "vixRatio", "spyHv",
          "h_spot", "h_mark", "h_days", "h_target", "h_p"}


GR_TXT = {"ticker", "why", "wrdir"}


GR_SEL = {"structure", "setup", "posture", "mode", "carry", "curve", "style", "burstDay", "h_trims"}


GR_BOOL = {"earnings", "deliberate", "capCal", "useCal"}


GR_REGIME_KEYS = ("posture", "mode", "vix", "vixPct", "vixRatio", "spyHv", "carry", "curve")


GR_BOOK_KEYS = ("sleeve", "baseRisk", "heatCap", "rhoSame", "rhoCross", "capCal", "useCal")


GR_DEFAULTS: Dict[str, Any] = {"structure": "debit_call", "setup": "pivot8w", "hold": 5.0, "burstDay": 1, "sleeve": 20000.0,
                               "baseRisk": 7.5, "heatCap": 30.0, "rhoSame": 0.6, "rhoCross": 0.2, "capCal": True, "useCal": True,
                               "posture": "", "mode": "", "carry": "", "curve": "", "style": "", "h_trims": 0, "ticker": "",
                               "earnings": False, "deliberate": False, "why": ""}


_RG_ON = {"posture": "BUY_RIP", "mode": "CONTINUATION", "vix": 16.5, "vixPct": 45.0, "vixRatio": 0.88, "spyHv": 12.0, "carry": "STABLE", "curve": "NEUTRAL"}


GR_EXAMPLES: Dict[str, Dict[str, Any]] = {
    "Clean pullback": {"ticker": "DEMO", "structure": "debit_call", "spot": 52.40, "lo": 52.5, "hi": 57.5, "price": 1.75, "bid": 1.68, "ask": 1.82,
                       "dte": 35, "hold": 5, "setup": "pivot8w", "conv": 6, "themeRank": 1, **_RG_ON, "pivot": 51.80, "adr": 4.5, "burstDay": 1,
                       "iv": 48, "hv": 44, "ivr": 35, "earnings": False, "deliberate": False, "target": 56, "p": 25},
    "Chase": {"ticker": "DEMO", "structure": "debit_call", "spot": 56.80, "lo": 57.5, "hi": 62.5, "price": 1.95, "bid": 1.80, "ask": 2.10, "dte": 35,
              "hold": 5, "setup": "breakout", "conv": 6, "themeRank": 1, **_RG_ON, "pivot": 51.80, "adr": 4.5, "burstDay": 3,
              "iv": 62, "hv": 44, "ivr": 70, "earnings": False, "deliberate": False, "target": 61, "p": 35},
    "Rich-vol condor": {"ticker": "DEMO", "structure": "iron_condor", "spot": 52.40, "pl": 42, "ps": 45, "cs": 60, "cl": 63, "price": 0.70, "bid": 0.66,
                        "ask": 0.74, "dte": 30, "hold": 21, "setup": "rich", "posture": "NEUTRAL", "mode": "CASH", "vix": 24, "vixPct": 78,
                        "vixRatio": 0.92, "spyHv": 16, "carry": "STABLE", "curve": "NEUTRAL", "iv": 48, "hv": 36, "ivr": 65, "volf": 38,
                        "earnings": False, "deliberate": False},
    "Chop calendar": {"ticker": "DEMO", "structure": "calendar", "spot": 52.40, "k": 52.5, "price": 0.55, "bid": 0.50, "ask": 0.60, "dte": 28, "dte2": 56,
                      "hold": 15, "setup": "term", "posture": "NEUTRAL", "mode": "CASH", "vix": 15.3, "vixPct": 26, "vixRatio": 0.85, "spyHv": 11,
                      "carry": "STABLE", "curve": "FLATTENING", "iv": 50, "iv2": 42, "ivx": None, "hv": 38, "ivr": 30, "volf": 36,
                      "earnings": False, "deliberate": False},
}


GR_PREF_DTE = {"long_call": 35, "debit_call": 35, "credit_put": 40, "long_put": 35, "debit_put": 35, "credit_call": 40,
               "long_straddle": 30, "iron_condor": 40, "calendar": 28, "diagonal": 21}


GR_LETTER_COLOR = {"A": C_GREEN, "B": C_GREEN, "C": C_ACCENT, "D": C_RED, "F": C_RED}


GR_VOL_COLOR = {"cheap": C_GREEN, "fair": C_ACCENT, "rich": C_ACCENT2, "stressed": C_RED}


GR_CALL_COLOR = {"HOLD": C_GREEN, "TRIM": C_ACCENT, "CLOSE": C_ACCENT, "EXIT": C_RED}


GR_ROLE_TXT = {"primary": "first choice", "ok": "allowed", "avoid": "avoid", "neutral": "off-list"}


GR_LOG_COLS = ["id", "created", "ticker", "structure", "setup", "letter", "score", "verdict", "gates", "edge", "entry", "price_pts", "odds",
               "p_user_raw", "p_user", "p_mkt", "ev_r", "ext_adr", "chase_r", "contracts", "risk", "max_loss", "price", "kind", "mode",
               "regime", "fit", "why", "status", "contracts_filled", "pnl", "mark3", "target_hit", "followed_plan", "note", "plan", "inputs"]


def _gr_vals() -> Dict[str, Any]:
    return st.session_state.setdefault("gr_vals", dict(GR_DEFAULTS))


def _gr_coerce(f: str, v: Any) -> Any:
    if f in GR_NUM:
        x = _gnum(v)
        return None if x is None else float(x)
    if f in GR_BOOL:
        return bool(v)
    if f in ("burstDay", "h_trims"):
        x = _gnum(v)
        return int(x) if x is not None else (1 if f == "burstDay" else 0)
    return "" if v is None else str(v)


def _gr_set(f: str, v: Any) -> None:
    """Set a field and its widget. Only call before the widget is drawn in this run (callbacks, or the top of the tab)."""
    v = _gr_coerce(f, v)
    _gr_vals()[f] = v
    st.session_state["grw_" + f] = v


def _gr_seed(f: str) -> str:
    k = "grw_" + f
    if k not in st.session_state:
        st.session_state[k] = _gr_coerce(f, _gr_vals().get(f, GR_DEFAULTS.get(f)))
    return k


def gw_num(ct, label: str, f: str, step: float = 0.01, fmt: str = "%.2f", help: Optional[str] = None,
           minv: Optional[float] = None, maxv: Optional[float] = None) -> Optional[float]:
    k = _gr_seed(f)
    v = ct.number_input(label, key=k, step=float(step), format=fmt, help=help,
                        min_value=None if minv is None else float(minv), max_value=None if maxv is None else float(maxv))
    _gr_vals()[f] = v
    return v


def gw_sel(ct, label: str, f: str, options: List[Any], fmt=None, help: Optional[str] = None, horizontal: bool = False, radio: bool = False):
    k = _gr_seed(f)
    if st.session_state[k] not in options:
        st.session_state[k] = options[0]
    if radio:
        v = ct.radio(label, options, key=k, format_func=fmt or str, help=help, horizontal=horizontal)
    else:
        v = ct.selectbox(label, options, key=k, format_func=fmt or str, help=help)
    _gr_vals()[f] = v
    return v


def gw_chk(ct, label: str, f: str, help: Optional[str] = None, disabled: bool = False) -> bool:
    k = _gr_seed(f)
    v = ct.checkbox(label, key=k, help=help, disabled=disabled)
    _gr_vals()[f] = v
    return v


def gw_txt(ct, label: str, f: str, help: Optional[str] = None, placeholder: Optional[str] = None) -> str:
    k = _gr_seed(f)
    v = ct.text_input(label, key=k, help=help, placeholder=placeholder)
    _gr_vals()[f] = v
    return v


def _gr_setups_for(structure: str) -> List[str]:
    mode = GR_STRUCTS[structure]["mode"]
    return [k for k, v in GR_SETUPS.items() if v["mode"] in (mode, "any")]


def _gr_setup_for(sid: str, T: Optional[Dict[str, Any]], cur: Optional[str]) -> str:
    d, w = GR_STRUCTS[sid]["dir"], ((T or {}).get("warroom") or {})
    if sid == "calendar":
        return "term"
    if sid == "iron_condor":
        return "rich"
    if sid == "long_straddle":
        b = w.get("daily_bbuw") if w.get("daily_bbuw") is not None else _gnum(_gr_vals().get("bbuw"))
        return "compress" if (b is not None and b >= 60) else "cheap"
    if d == "bear":
        return "bear"
    if w.get("pivot_8w_tier") in ("STRONG", "STANDARD", "PROXIMITY"):
        return "pivot8w"
    if w.get("ep_tier") in ("WATCH", "STANDARD", "STRONG"):
        return "ep"
    return cur if (cur in GR_SETUPS and GR_SETUPS[cur]["mode"] == "dir" and cur not in ("bear", "none")) else "breakout"


def _gr_sync() -> Dict[str, Any]:
    """Start of every run: pick up widget edits, then keep the setup consistent with the structure."""
    vals = _gr_vals()
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith("grw_"):
            vals[k[4:]] = st.session_state[k]
    ex = st.session_state.get("gr_example")
    if ex in GR_EXAMPLES:   # any edit to the trade itself means these are no longer example inputs
        for k, v in GR_EXAMPLES[ex].items():
            if k in GR_REGIME_KEYS:
                continue
            a_, b_ = _gr_coerce(k, v), _gr_coerce(k, vals.get(k))
            if (a_ != b_) and not (isinstance(a_, float) and isinstance(b_, float) and abs(a_ - b_) < 1e-9):
                st.session_state.pop("gr_example", None)
                break
    s = vals.get("structure") if vals.get("structure") in GR_STRUCTS else "debit_call"
    vals["structure"] = s
    meta, cur = GR_STRUCTS[s], vals.get("setup")
    ok = _gr_setups_for(s)
    if cur not in ok or (meta["mode"] == "vol" and GR_SETUPS[cur].get("side") not in (None, meta["dir"])) or \
            (meta["mode"] == "dir" and (meta["dir"] == "bear") != (cur == "bear") and cur != "none"):
        _gr_set("setup", _gr_setup_for(s, None, cur) if meta["mode"] == "dir" else
                next(k for k in ok if GR_SETUPS[k].get("side") == meta["dir"]))
    return vals


def _gr_regime_from_sources(cfg, clim, bench_bars, hvs) -> Tuple[Dict[str, Any], List[str], Dict[str, Any]]:
    """Regime inputs from the War Room files first, then the lab (SPY chain read, climate). Returns values, sources, macro."""
    d = Path(_gr_vals().get("wrdir") or GR_WARROOM_DIR)
    m, _ = gr_warroom(d)
    out: Dict[str, Any] = {}
    src: List[str] = []
    if m.get("posture"):
        out.update(posture=m["posture"], mode=m.get("entry_mode") or "", carry=m.get("carry_signal") or "", curve=m.get("curve_regime") or "")
        src.append(f"Posture and entry mode from the War Room ({d.name}/narrative_regime.parquet)")
    else:
        p, why = gr_posture_from_climate(clim)
        if p:
            out.update(posture=p, mode="")
            src.append(why)
    if m.get("vix") is not None:
        out.update(vix=round(float(m["vix"]), 2), vixPct=m.get("vix_pct_5y"),
                   vixRatio=round(float(m["vix_term_ratio"]), 3) if m.get("vix_term_ratio") is not None else None)
        src.append("VIX, its 5-year percentile and VIX/VIX3M from the War Room tactical files")
    else:
        try:
            spy = gr_spy_read(cfg, bench_bars, hvs)
        except Exception:
            spy = None
        if spy and spy.get("iv30"):
            pc = vol_percentiles("SPY", spy) if cfg["source"] == "massive" else {}
            out.update(vix=round(spy["iv30"] * 100, 2), vixRatio=round(spy["term"], 3) if spy.get("term") else None,
                       vixPct=round(pc["iv30_pct"] * 100, 1) if pc.get("iv30_pct") is not None else None)
            src.append("VIX proxy: SPY 30-day ATM IV; VIX/VIX3M proxy: SPY 30- over 90-day IV"
                       + (" (percentile from the lab's vol archive)" if out.get("vixPct") is not None else " (no percentile yet: level bands)"))
    if hvs.get("SPY"):
        out["spyHv"] = round(hvs["SPY"] * 100, 1)
        src.append("SPY HV20 from the lab's bars")
    return out, src, m


def _gr_init(cfg, clim, bench_bars, hvs) -> Dict[str, Any]:
    vals = _gr_vals()
    if not st.session_state.get("gr_regime_seeded"):
        reg, src, _ = _gr_regime_from_sources(cfg, clim, bench_bars, hvs)
        for k, v in reg.items():
            _gr_set(k, v)
        st.session_state["gr_regime_src"] = src
        st.session_state["gr_regime_seeded"] = True
        if not vals.get("spot"):
            for k, v in GR_EXAMPLES["Clean pullback"].items():
                if k not in GR_REGIME_KEYS:
                    _gr_set(k, v)
            st.session_state["gr_example"] = "Clean pullback"
            st.session_state["gr_msg"] = ("Example trade loaded with today's regime. Type a ticker and Load chain & fill, "
                                          "or start from the Regime tab's first choices.")
    return _gr_sync()


# ---------- callbacks (run before the next rerun draws widgets) ----------
def _gr_cb_example(name: str) -> None:
    for k, v in GR_EXAMPLES[name].items():
        _gr_set(k, v)
    for f in ("lo", "hi", "k", "pl", "ps", "cs", "cl", "dte2", "iv2", "ivx", "pivot", "stop", "resist", "target", "p", "volf",
              "conv", "themeRank", "bbuw", "histMove", "timeStop"):
        if f not in GR_EXAMPLES[name]:
            _gr_set(f, None)
    st.session_state["gr_example"] = name
    st.session_state["gr_msg"] = f"Loaded the {name.lower()} example (its own regime included). Reset regime on the Regime tab to go back to today."


def _gr_cb_clear() -> None:
    keep = {k: _gr_vals().get(k) for k in GR_REGIME_KEYS + GR_BOOK_KEYS + ("wrdir",)}
    for f in list(GR_NUM | GR_TXT | GR_SEL | GR_BOOL):
        _gr_set(f, keep.get(f, GR_DEFAULTS.get(f)))
    st.session_state.pop("gr_example", None)
    st.session_state["gr_msg"] = "Cleared. Your regime and book settings were kept."


def _gr_cb_regime_reset(cfg, clim, bench_bars, hvs) -> None:
    reg, src, _ = _gr_regime_from_sources(cfg, clim, bench_bars, hvs)
    for k in GR_REGIME_KEYS:
        _gr_set(k, reg.get(k, GR_DEFAULTS.get(k)))
    st.session_state["gr_regime_src"] = src
    st.session_state["gr_preview"] = "today"


def _gr_load_ticker(tk: str, cfg, uni, bars, bench_bars) -> Optional[Dict[str, Any]]:
    d = Path(_gr_vals().get("wrdir") or GR_WARROOM_DIR)
    _, wr = gr_warroom(d)
    try:
        T = gr_ticker(tk, cfg, uni, bars, bench_bars, wr)
    except Exception as e:
        st.session_state["gr_msg"] = f"{tk}: {type(e).__name__}: {e}"
        return None
    st.session_state.setdefault("gr_tk", {})[tk] = T
    return T


def _gr_cb_fill(cfg, uni, bars, bench_bars, fresh: bool = False, keep_setup: bool = False) -> None:
    vals = _gr_vals()
    tk = _clean_ticker(st.session_state.get("grw_ticker", vals.get("ticker")))
    if not tk:
        st.session_state["gr_msg"] = "Type a ticker first."
        return
    if cfg["source"] not in ("massive", "demo"):
        st.session_state["gr_msg"] = "Filling from a chain needs Massive (Options Starter) or Demo as the data source."
        return
    T = _gr_load_ticker(tk, cfg, uni, bars, bench_bars)
    if not T or not T["expiries"]:
        if T is not None:
            st.session_state["gr_msg"] = f"{tk}: the chain came back empty."
        return
    want = st.session_state.get("gr_exp_pick")
    E = next((e for e in T["expiries"] if e["exp"] == want), None) or min(T["expiries"], key=lambda e: abs(e["dte"] - (_gnum(vals.get("dte")) or 35)))
    _gr_set("ticker", tk)
    up, filled, hint = gr_fill(T, E, {**vals, "ticker": tk}, fresh=fresh, keep_setup=keep_setup)
    for k, v in up.items():
        _gr_set(k, v)
    st.session_state["gr_exp_pick"] = E["exp"]
    st.session_state["gr_hint"] = hint
    st.session_state.pop("gr_example", None)
    st.session_state["gr_msg"] = f"{tk} {E['exp']}: filled " + " · ".join(filled) + "."


def _gr_cb_use(sid: str, tk: Optional[str], cfg, uni, bars, bench_bars) -> None:
    """Regime 'Grade this': switch structure and setup, then fill strikes and prices from the chain."""
    if tk:
        _gr_set("ticker", tk)
    tk = _clean_ticker(_gr_vals().get("ticker"))
    T = (st.session_state.get("gr_tk") or {}).get(tk)
    _gr_set("structure", sid)
    _gr_set("setup", _gr_setup_for(sid, T, _gr_vals().get("setup")))
    _gr_set("style", "")
    if tk and cfg["source"] in ("massive", "demo"):
        _gr_set("dte", GR_PREF_DTE.get(sid, 35))
        st.session_state["gr_exp_pick"] = None
        _gr_cb_fill(cfg, uni, bars, bench_bars, fresh=True, keep_setup=True)
        st.session_state["gr_msg"] = f"{GR_SNAME[sid]} on {tk}: open the Grade tab. " + st.session_state.get("gr_msg", "")
    else:
        st.session_state["gr_msg"] = f"Switched to {GR_SNAME[sid].lower()}. Open the Grade tab and enter strikes and prices."


def _gr_cb_target(price: float) -> None:
    _gr_set("target", round(price, 2))


def _gr_cb_ivx(v: Optional[float]) -> None:
    _gr_set("ivx", None if v is None else round(v, 1))


def _gr_cb_pair(L: float, H: float, cost: float, q: Optional[Dict[str, Any]]) -> None:
    bull = GR_STRUCTS[_gr_vals().get("structure")]["dir"] == "bull"
    _gr_set("structure", "debit_call" if bull else "debit_put")
    _gr_set("lo", L)
    _gr_set("hi", H)
    if q:
        _gr_set("price", round(q["price"], 2))
        _gr_set("bid", round(q["bid"], 2) if q.get("bid") is not None else None)
        _gr_set("ask", round(q["ask"], 2) if q.get("ask") is not None else None)
        st.session_state["gr_hint"] = "Mid from the chain." if q.get("has_q") else "IV-implied mid from the chain. Add bid/ask from your broker."
    else:
        _gr_set("price", _jr(cost * 20) / 20)
        _gr_set("bid", None)
        _gr_set("ask", None)
        st.session_state["gr_hint"] = "Model estimate from Strikes. Enter the real quote and bid/ask."
    st.session_state["gr_msg"] = f"Strikes {L:g}/{H:g} copied to the Grade tab."


# ---------- the log (data/grader_log.csv) ----------
def gr_load_log() -> pd.DataFrame:
    try:
        df = pd.read_csv(GR_LOG, dtype={"ticker": str, "why": str, "note": str, "plan": str, "inputs": str})
    except Exception:
        df = pd.DataFrame(columns=GR_LOG_COLS)
    for c in GR_LOG_COLS:
        if c not in df.columns:
            df[c] = np.nan
    return df[GR_LOG_COLS]


def gr_save_log(df: pd.DataFrame) -> None:
    GR_LOG.parent.mkdir(parents=True, exist_ok=True)
    tmp = GR_LOG.with_suffix(".tmp")
    df[GR_LOG_COLS].to_csv(tmp, index=False)
    os.replace(tmp, GR_LOG)


def _gr_bool(v) -> Optional[bool]:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    return True if s in ("true", "yes", "1", "1.0") else False if s in ("false", "no", "0", "0.0") else None


def _gr_r(row) -> Optional[float]:
    pnl, ml = _gnum(row.get("pnl")), _gnum(row.get("max_loss"))
    c = _gnum(row.get("contracts_filled")) or _gnum(row.get("contracts")) or 1
    return pnl / (c * ml * 100) if (pnl is not None and ml) else None


def _gr_clv(row) -> Optional[float]:
    m3, px, ml = _gnum(row.get("mark3")), _gnum(row.get("price")), _gnum(row.get("max_loss"))
    if m3 is None or px is None or not ml:
        return None
    return (m3 - px) / ml if row.get("kind") == "debit" else (px - m3) / ml


def _gr_ctx(vals: Dict[str, Any], log: pd.DataFrame, uni: pd.DataFrame) -> Dict[str, Any]:
    themes = dict(zip(uni["ticker"], uni["theme"])) if len(uni) else {}
    rows = log.to_dict("records")
    resolved = [r for r in rows if _gr_bool(r.get("target_hit")) is not None and r.get("status") in ("closed", "passed")]
    cal = gr_calibration([{"target_hit": _gr_bool(r.get("target_hit")), "p_user_raw": _gnum(r.get("p_user_raw")), "p_mkt": _gnum(r.get("p_mkt"))}
                          for r in resolved])
    open_ = []
    for r in rows:
        if r.get("status") == "open" and _gnum(r.get("max_loss")):
            tk = str(r.get("ticker") or "").upper()
            c = _gnum(r.get("contracts_filled"))
            c = c if c is not None else (_gnum(r.get("contracts")) or 0)
            open_.append({"ticker": tk, "theme": themes.get(tk) or "Unclassified", "risk": c * _gnum(r["max_loss"]) * 100})
    tk = _clean_ticker(vals.get("ticker")) or ""
    book = {"open": open_, "ticker": tk, "theme": themes.get(tk) or ("Unclassified" if tk and tk != "DEMO" else None),
            "heat_cap": (_gnum(vals.get("heatCap")) or 30) / 100, "rho_same": _gnum(vals.get("rhoSame")) or 0.6,
            "rho_cross": _gnum(vals.get("rhoCross")) or 0.2}
    return {"cap_until_calibrated": bool(vals.get("capCal")), "use_cal": bool(vals.get("useCal")), "closed_count": len(resolved),
            "calibration": cal, "book": book}


# ---------- small HTML pieces (built before entering columns) ----------
def _gr_money(x: Optional[float]) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return ("−$" if x < 0 else "$") + f"{abs(x):,.0f}"


def _gr_d2(x: Optional[float]) -> str:
    return "—" if x is None or not np.isfinite(_n(x, np.nan)) else f"${float(x):,.2f}"


def _gr_verdict_html(r: Dict[str, Any]) -> str:
    c = GR_LETTER_COLOR.get(r["letter"], C_MUTED)
    sz = r["size"]
    lim = {"kelly": "half-Kelly cap", "overlap": "cut for open same-theme risk", "heat": "open-risk cap"}.get(
        sz["limited_by"], f"{sz['mult'] * sz['regime_mult'] * 100:.0f}% of base")
    size = (f"<b>{sz['contracts']}</b> contract{'s' if sz['contracts'] != 1 else ''} · <b>{_gr_money(sz['contracts'] * sz['per_contract'])}</b> at risk"
            f"<br/>Budget {_gr_money(sz['risk_dollars'])} ({_esc(lim)})" + (f" · regime ×{sz['regime_mult']:.2g}" if sz["regime_mult"] < 1 else "")
            + (f" · {_esc(sz['cap_note'])}" if sz.get("cap_note") else "")) if sz["mult"] > 0 else "Size: none"
    return (f"<div class='gr-verdict' style='--vc:{c}'><div class='gr-letter'>{_esc(r['letter'])}</div><div>"
            f"<div class='gr-vt'>{_esc(r['verdict'])}</div><div class='gr-vs'>{r['score']:.0f} / 100 · {_esc(r['struct_label'])}</div>"
            f"<div class='gr-vs' style='color:var(--text)'>{size}</div></div></div>")


def _gr_pillars_html(r: Dict[str, Any]) -> str:
    names = {"edge": "Edge", "entry": "Entry", "price": "Price", "odds": "Odds"}
    h = "".join(f"<div class='gr-pil'><div class='gr-pil-top'><span>{names[k]}</span><span>{v['pts']:.1f} / {v['max']}</span></div>"
                f"<div class='gr-track'><div class='gr-fill' style='width:{v['pts'] / v['max'] * 100:.1f}%'></div></div>"
                f"<div class='gr-pn'>{_esc(' · '.join(v['notes']))}</div></div>" for k, v in r["pillars"].items())
    if r.get("adj"):
        h += f"<div class='gr-pn'>Regime adjustment {r['adj']:+.0f}</div>"
    return h


def _gr_line_html(r: Dict[str, Any]) -> str:
    def cell(lbl, big, sub, col="var(--text)"):
        return f"<div><div class='l'>{_esc(lbl)}</div><div class='b' style='color:{col}'>{_esc(big)}</div><div class='s'>{_esc(sub)}</div></div>"
    if r.get("vert"):
        v = r["vert"]
        side = "above" if v["bullish"] else "below"
        good = (v["p_you_mid"] or 0) > v["p_mkt_mid"]
        return ("<div class='gr-line'>" + cell("Market's line", pct(v["p_mkt_mid"]), f"to finish {side} ${v['mid']:.2f} · pays {v['odds']:.2f} to 1")
                + cell("Your line", pct(v["p_you_mid"]), "same bet, from your target and probability", C_GREEN if good else C_RED) + "</div>")
    if r["mode"] == "dir" and r.get("p_mkt") is not None:
        return ("<div class='gr-line'>" + cell("Market's line", pct(r["p_mkt"]), f"to reach ${r['target']:.2f} by exit day")
                + cell("Your line", pct(r["p_user"]), "your stated probability", C_GREEN if r["p_user"] > r["p_mkt"] else C_RED) + "</div>")
    if r["mode"] == "vol" and r.get("two"):
        col = C_TEXT if abs(r["ivx"] - r["iv_fwd"]) < 0.0005 else (C_GREEN if r["ivx"] > r["iv_fwd"] else C_RED)
        return ("<div class='gr-line'>" + cell("Front month", pct(r["iv"], 1), f"you sell · your realized {r['vol_f']:.1f}%" if r.get("vol_f") is not None else "you sell")
                + cell("Back month later", pct(r["ivx"], 1), f"your IV at the front expiry vs forward {r['iv_fwd'] * 100:.1f}%", col) + "</div>")
    if r["mode"] == "vol" and r.get("vol_f") is not None:
        good = (r["dir"] == "long_vol") == (r["vol_f"] > r["iv"] * 100)
        return ("<div class='gr-line'>" + cell("Market's vol", pct(r["iv"], 1), "implied for this expiry")
                + cell("Your vol", f"{r['vol_f']:.1f}%", "expected realized over the hold", C_GREEN if good else C_RED) + "</div>")
    return ""


def _gr_stats_df(r: Dict[str, Any], vals: Dict[str, Any]) -> pd.DataFrame:
    sz = r["size"]
    rows = [("Expected value", f"{'+' if (r['ev_r'] or 0) >= 0 else '−'}{abs((r['ev_r'] or 0) * 100):.0f}¢ per $1 risked" if r.get("ev_r") is not None else "—",
             f"{_gr_money(r['ev'] * 100)} per contract" if r.get("ev") is not None else ""),
            ("Max loss / max gain", f"{_gr_money(r['max_loss'] * 100)} / {_gr_money(r['max_gain'] * 100) if (r['max_gain'] is not None and np.isfinite(r['max_gain'])) else 'open'}", "per contract"),
            ("Win chance at the front expiry" if r.get("two") else "Win chance at expiry", pct(r.get("p_win")), "on your view")]
    if r.get("two"):
        rows.append(("Front / back IV", f"{r['iv'] * 100:.1f}% / {r['iv2'] * 100:.1f}%", f"forward vol between them {r['iv_fwd'] * 100:.1f}%"))
    if r.get("chase"):
        cc = r["chase"]
        rows.append(("Chase cost", f"{'+' if cc['per_contract'] >= 0 else '−'}{_gr_money(abs(cc['per_contract']))}", f"{pct(abs(cc['of_risk']))} of max loss vs at the trigger"))
    if r.get("be_move"):
        rows.append(("Breakeven at expiry", f"{r['be_move']['pct']:+.1f}%", f"{r['be_move']['sd']:.2f} expected moves"))
    if r["mode"] == "vol":
        rows.append(("Breakevens at the front expiry" if r.get("two") else "Breakevens", " / ".join(f"${b:.2f}" for b in r["bes"]) or "—",
                     f"expected move ±${r['em']:.2f}"))
    rows.append(("Paid over flat-vol value", f"{'+' if r['fair_gap_r'] >= 0 else '−'}{abs(r['fair_gap_r']) * 100:.1f}%", "of max loss (skew + spread)"))
    rows.append(("Half-Kelly", pct(sz["kelly_half"], 1), "of sleeve, capped at 25%"))
    bh = sz.get("book")
    if bh and bh["items"]:
        sl = _gnum(vals.get("sleeve")) or 0
        rows.append(("Open book", f"{len(bh['items'])} trades · {_gr_money(bh['total'])}",
                     f"{pct(bh['total'] / sl) + ' of sleeve · ' if sl else ''}{'this trade cut ' + _gr_money(sz['book_cut']) if sz['book_cut'] > 0 else 'no overlap'} · {bh['eff_bets']:.1f} independent bets"))
    return pd.DataFrame(rows, columns=["", "value", "note"])


def _gr_payoff_chart(r: Dict[str, Any]):
    d = r.get("dist")
    if not d:
        return None
    S = r["S"]
    s_max = max(d["sT"], d["sRN"])
    marks = [S, *r["bes"], *[l_[1] for l_ in r["legs"]]] + ([r["target"]] if r.get("target") else [])
    lo = min(S * math.exp(-3 * s_max), *[x * 0.97 for x in marks])
    hi = max(S * math.exp(3 * s_max), *[x * 1.03 for x in marks])
    xs = np.linspace(lo, hi, 180)

    def dens(m, s):
        return np.exp(-0.5 * ((np.log(xs / S) - m) / s) ** 2) / (xs * s * math.sqrt(2 * math.pi))
    pnl = (np.asarray(_gpos(r["legs"], xs, 0.0, r["iv"], r.get("ivx")), dtype=float) - r["cost"]) * 100
    df = pd.DataFrame({"price": xs, "Market (implied)": dens(d["mRN"], d["sRN"]), "Your view": dens(d["mT"], d["sT"]), "pnl": pnl})
    dl = df.melt("price", ["Market (implied)", "Your view"], var_name="distribution", value_name="density")
    area = alt.Chart(dl).mark_area(opacity=0.32).encode(
        x=alt.X("price:Q", title=None, scale=alt.Scale(domain=[lo, hi])), y=alt.Y("density:Q", axis=None, stack=None),
        color=alt.Color("distribution:N", scale=alt.Scale(domain=["Market (implied)", "Your view"], range=[C_MUTED, C_ACCENT]),
                        legend=alt.Legend(orient="top", title=None)))
    df["side"] = np.where(df["pnl"] > 0, "profit", "loss")
    pl = alt.Chart(df).mark_line(strokeWidth=2).encode(
        x=alt.X("price:Q", scale=alt.Scale(domain=[lo, hi])), y=alt.Y("pnl:Q", title="$ per contract"),
        color=alt.Color("side:N", scale=alt.Scale(domain=["profit", "loss"], range=[C_GREEN, C_RED]), legend=None),
        detail="side:N", tooltip=[alt.Tooltip("price:Q", format=",.2f"), alt.Tooltip("pnl:Q", format="+,.0f")])
    rules = pd.DataFrame([{"x": S, "what": "spot"}] + [{"x": b, "what": "breakeven"} for b in r["bes"]]
                         + ([{"x": r["target"], "what": "target"}] if r.get("target") else []))
    rl = alt.Chart(rules).mark_rule(strokeDash=[4, 3], strokeWidth=1.5).encode(
        x="x:Q", color=alt.Color("what:N", scale=alt.Scale(domain=["spot", "breakeven", "target"], range=[C_TEXT, C_MUTED, C_BLUE]), legend=None),
        tooltip=["what", alt.Tooltip("x:Q", format=",.2f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=C_MUTED).encode(y="y:Q")
    top = alt.layer(area, rl).resolve_scale(color="independent").properties(title="Where each side thinks it lands")
    bot = alt.layer(pl, zero).properties(title=f"P&L per contract at {'the front expiry' if r.get('two') else 'expiry'}")
    # Streamlit fits title, legend and axes inside the height, so these need room
    return [_alt(top, 250), _alt(bot, 230)]


def _gr_ladder(marks: List[Tuple[float, str, str]], band: Tuple[float, float], zone: Optional[Tuple[float, float]] = None, height: int = 170):
    """Price ladder: a tick per level, labels staggered in rows so they don't overlap, the market's (or your) move band,
    and the buy zone. marks = (price, label, color)."""
    marks = [(float(p_), l_, c_) for p_, l_, c_ in marks if p_ is not None and np.isfinite(p_)]
    xs = [m_[0] for m_ in marks] + list(band) + (list(zone) if zone else [])
    lo, hi = min(xs), max(xs)
    pad = (hi - lo) * 0.06 or lo * 0.02
    lo, hi = lo - pad, hi + pad
    per_px = (hi - lo) / 900.0
    ends = [-1e18] * 4
    rows = []
    for p_, l_, c_ in sorted(marks):
        txt = f"{l_} {p_:,.2f}"
        half = len(txt) * 3.6 * per_px
        row = next((j for j, e in enumerate(ends) if e < p_ - half), 3)
        ends[row] = p_ + half
        rows.append({"price": p_, "txt": txt, "color": c_, "y": 0.0, "y2": 1.2, "ty": 1.7 + row * 0.85})
    dm = pd.DataFrame(rows)
    ys = alt.Scale(domain=[0, 5.0])
    layers = [alt.Chart(pd.DataFrame({"x0": [band[0]], "x1": [band[1]], "y": [0.0], "y2": [1.2]})).mark_rect(opacity=0.2, color=C_MUTED).encode(
        x=alt.X("x0:Q", scale=alt.Scale(domain=[lo, hi], zero=False), title=None), x2="x1:Q", y=alt.Y("y:Q", scale=ys, axis=None), y2="y2:Q")]
    if zone:
        layers.append(alt.Chart(pd.DataFrame({"x0": [min(zone)], "x1": [max(zone)], "y": [0.0], "y2": [1.2]})).mark_rect(opacity=0.4, color=C_ACCENT).encode(
            x="x0:Q", x2="x1:Q", y=alt.Y("y:Q", scale=ys, axis=None), y2="y2:Q"))
    cs = alt.Scale(domain=list(dm["txt"]), range=list(dm["color"]))
    layers.append(alt.Chart(dm).mark_rule(strokeWidth=2).encode(x="price:Q", y=alt.Y("y:Q", scale=ys, axis=None), y2="y2:Q",
                                                                 color=alt.Color("txt:N", scale=cs, legend=None), tooltip=["txt"]))
    layers.append(alt.Chart(dm).mark_text(fontSize=10, baseline="middle").encode(x="price:Q", y=alt.Y("ty:Q", scale=ys, axis=None), text="txt:N",
                                                                                  color=alt.Color("txt:N", scale=cs, legend=None)))
    return _alt(alt.layer(*layers), height)


def _gr_li(k: str, main: str, sub: str = "") -> str:
    return f"<li><b style='color:var(--muted);font-family:var(--display);font-size:.55rem;letter-spacing:.12em'>{_esc(k.upper())}</b> &nbsp;{main}" + (f"<small>{sub}</small>" if sub else "") + "</li>"


# ---------- tabs ----------
def _gr_tab_regime(cfg, uni, bars, bench_bars, hvs, clim, vals, r) -> None:
    rg = gr_regime_state(vals)
    d = Path(vals.get("wrdir") or GR_WARROOM_DIR)
    m, _ = gr_warroom(d)
    c_main, c_side = st.columns([2.2, 1])
    with c_side:
        sec("Regime inputs")
        a, b = st.columns(2)
        gw_sel(a, "Posture", "posture", ["", "BUY_RIP", "BUY_DIP", "NEUTRAL", "AVOID"], fmt=lambda x: x or "Not set")
        gw_sel(b, "Entry mode", "mode", ["", "CONTINUATION", "TIGHT_MA", "ANTICIPATION_ONLY", "CASH"], fmt=lambda x: x or "Not set")
        gw_num(a, "VIX", "vix", 0.1, "%.2f")
        gw_num(b, "VIX 5-year percentile", "vixPct", 1.0, "%.0f", minv=0, maxv=100)
        gw_num(a, "VIX / VIX3M", "vixRatio", 0.01, "%.3f", help="1.0 or more = backwardation")
        gw_num(b, "SPY HV20 %", "spyHv", 0.1, "%.1f", help="For the variance premium")
        gw_sel(a, "Carry (USDJPY)", "carry", ["", "STABLE", "EXPANSION", "UNWIND"], fmt=lambda x: x or "Not set")
        gw_sel(b, "Curve regime", "curve", ["", "NEUTRAL", "FLATTENING", "BULL_STEEPENER", "BEAR_STEEPENER", "INVERTED"], fmt=lambda x: x or "Not set")
        st.button("Reset to War Room / lab data", key="gr_rg_reset", on_click=_gr_cb_regime_reset, args=(cfg, clim, bench_bars, hvs),
                  help="Reads the War Room files in the folder below; without them, the lab's climate and a SPY chain read.")
        gw_txt(st, "War Room data folder", "wrdir", placeholder=str(GR_WARROOM_DIR),
               help="Your pivot-scanner data/ folder (narrative_regime.parquet, tactical_macro_state.parquet, vol_compression.json, "
                    "index_read.json, daily_watchlist.json, latest_triggers.json). Set WARROOM_DATA to change the default.")
        src = st.session_state.get("gr_regime_src") or []
        note(("Sources: " + "; ".join(src) + ".") if src else "No War Room files found: set the inputs by hand, or point the folder at your pivot-scanner data.")
        if m:
            ctx_rows = []
            if m.get("current_state_name"):
                ctx_rows.append(("Narrative state", f"{m['current_state_name']} ({m.get('current_class') or ''})"))
            if m.get("tactical_label"):
                ctx_rows.append(("Tactical read", m["tactical_label"]))
            if m.get("spy"):
                sp = m["spy"]
                ctx_rows.append(("SPY", f"{'above' if sp.get('above_50') else 'below'} 50-day, {'above' if sp.get('above_200') else 'below'} 200-day"
                                 + (f", {sp['pct_from_52w_high']:.1f}% from the 52w high" if sp.get("pct_from_52w_high") is not None else "")))
            if m.get("credit_impulse"):
                ctx_rows.append(("Credit impulse", str(m["credit_impulse"])))
            if m.get("real_rate_10y") is not None:
                ctx_rows.append(("Real rate 10y", f"{m['real_rate_10y']:.2f}% {m.get('real_rate_label') or ''}"))
            if m.get("fed_stance"):
                ctx_rows.append(("Fed", str(m["fed_stance"])))
            if m.get("entry_mode_reason"):
                ctx_rows.append(("Entry mode", str(m["entry_mode_reason"])))
            show_df(pd.DataFrame(ctx_rows, columns=["War Room", "now"]), height=min(320, 38 + 35 * len(ctx_rows)))
            for w in m.get("warnings") or []:
                warnbox(w)
    with c_main:
        if not rg:
            warnbox("Set the posture (right) to see the playbook. With the War Room files in the folder it fills itself.")
            return
        keys = ["today"] + [f"{dd}|{vv}" for dd in GR_DIRS for vv in GR_VOLS]
        pv = st.session_state.get("gr_preview", "today")
        pv = pv if pv in keys else "today"
        key_ = (rg["dir"], rg["vol"]) if pv == "today" else tuple(pv.split("|"))
        is_now = key_ == (rg["dir"], rg["vol"])
        cell = GR_PLAYBOOK[key_[0]][key_[1]]
        view = rg if is_now else {**rg, "dir": key_[0], "vol": key_[1], "cell": cell,
                                  "label": f"{GR_DIRS[key_[0]]['label']} · {GR_VOLS[key_[1]]['label']}",
                                  "size": cell["size"] * (0.6 if rg["carry_unwind"] else 1.0)}
        md(hero_html(rg["label"].upper(), GR_VOL_COLOR[rg["vol"]],
                     f"Posture {rg['posture']} · entry mode {rg['mode'] or '—'} · size ×{rg['size']:.2g} of what the grade allows",
                     GR_PLAYBOOK[rg["dir"]][rg["vol"]]["head"]))
        vix_lbl = "VIX" if m.get("vix") is not None else "VIX (or SPY IV30)"
        kpi_row([kpi_html(vix_lbl, f"{_gnum(vals.get('vix')):.1f}" if _gnum(vals.get("vix")) is not None else "—", "level"),
                 kpi_html("5-year percentile", f"{_gnum(vals.get('vixPct')):.0f}" if _gnum(vals.get("vixPct")) is not None else "—",
                          "cheap ≤ 35, rich ≥ 65"),
                 kpi_html("VIX / VIX3M", f"{_gnum(vals.get('vixRatio')):.2f}" if _gnum(vals.get("vixRatio")) is not None else "—",
                          "1.0+ = backwardation", "bad" if (_gnum(vals.get("vixRatio")) or 0) >= 1 else ""),
                 kpi_html("Variance premium", f"{rg['vrp']:+.2f}" if rg.get("vrp") is not None else "—", "ln(VIX / SPY HV20)",
                          "info" if (rg.get("vrp") or 0) < 0 else ""),
                 kpi_html("Size", f"×{rg['size']:.2g}", "carry unwind cuts 40%" if rg["carry_unwind"] else "of the graded size")])
        lbl = {"today": f"Today: {rg['label']}"}
        lbl.update({f"{dd}|{vv}": f"{GR_DIRS[dd]['label']} · {GR_VOLS[vv]['label']}" for dd in GR_DIRS for vv in GR_VOLS})
        if st.session_state.get("gr_preview") not in keys:
            st.session_state["gr_preview"] = "today"
        st.selectbox("Playbook for", keys, key="gr_preview", format_func=lambda k: lbl[k],
                     help="Preview any cell: what you would trade if the regime moved there.")
        if not is_now:
            warnbox(f"Previewing {view['label']}. Today is {rg['label']}.")
        sec(f"{'Today' if is_now else 'Preview'}: {cell['head']}")
        cA, cB = st.columns([1.2, 1])
        prim_html = []
        for sid, why in cell["primary"]:
            role = gr_role_of(view, sid)["role"] if sid in GR_STRUCTS else "primary"
            blocked = rg.get("mode") == "CASH" and sid in GR_STRUCTS and GR_STRUCTS[sid]["dir"] == "bull"
            tag = (" <span class='gr-role avoid'>CASH: no longs</span>" if blocked else
                   (" <span class='gr-role ok'>downgraded</span>" if role != "primary" else ""))
            prim_html.append((sid, f"<div class='gr-pick' style='--pc:{C_GREEN}'><div class='n'>{_esc(GR_SNAME[sid])}{tag}</div><div class='w'>{_esc(why)}</div></div>", blocked))
        extra_html = [f"<div class='gr-pick' style='--pc:{C_BLUE}'><div class='n'>{_esc(GR_SNAME[sid])} <span class='gr-role'>if you hold longs</span></div>"
                      f"<div class='w'>{_esc(why)}</div></div>" for sid, why in cell.get("extra", [])]
        ok_html = "".join(f"<li>{_esc(GR_SNAME[s_])}<small>{_esc(w_)}</small></li>" for s_, w_ in cell["ok"]) or "<li>Nothing else.</li>"
        gen = [("long_call", "Posture AVOID: no new longs (every bull structure).")] if view["dir"] == "risk_off" else \
              ([("debit_put", "Shorts fight the tape (every bear structure not listed above).")] if view["dir"] in ("risk_on", "recovery") else [])
        listed = {x[0] for x in cell["primary"] + cell["ok"] + cell["avoid"]}
        av_html = "".join(f"<li>{_esc(GR_SNAME[s_])}<small>{_esc(w_)}</small></li>" for s_, w_ in cell["avoid"] + [g for g in gen if g[0] not in listed])
        tk = _clean_ticker(vals.get("ticker"))
        with cA:
            md("<div class='sec' style='margin-top:.2rem'>First choice</div>")
            for sid, h, blocked in prim_html:
                md(h)
                if sid in GR_STRUCTS and not blocked:
                    st.button(f"Grade {GR_SNAME[sid].lower()}{' on ' + tk if tk and tk != 'DEMO' else ''}", key=f"gr_use_p_{sid}",
                              on_click=_gr_cb_use, args=(sid, None, cfg, uni, bars, bench_bars))
            for h in extra_html:
                md(h)
        with cB:
            md(f"<div class='sec' style='margin-top:.2rem'>Allowed</div><ul class='gr-steps'>{ok_html}</ul>"
               f"<div class='sec'>Avoid</div><ul class='gr-steps'>{av_html}</ul>")
        why = rg["why"] + rg["notes"] if is_now else [f"{GR_DIRS[key_[0]]['label']}: posture {GR_DIRS[key_[0]]['posture']}",
                                                       f"{GR_VOLS[key_[1]]['label']}: {GR_VOLS[key_[1]]['def']}"] + ([cell["note"]] if cell.get("note") else [])
        if is_now and rg.get("mode") == "CASH":
            why = why + ["Entry mode CASH blocks new longs in the grade. Bear and vol structures are graded against this cell, at its size."]
        md("<div class='sec'>Why this cell</div><ul class='gr-steps'>" + "".join(f"<li>{_esc(x)}</li>" for x in why) + "</ul>")

        # this ticker
        sec(f"For {tk}" if tk else "This ticker")
        T = (st.session_state.get("gr_tk") or {}).get(tk) if tk else None
        src_ = T or ({"iv": vals.get("iv"), "iv2": vals.get("iv2") if GR_STRUCTS[vals["structure"]].get("two") else None, "hv": vals.get("hv"),
                      "ivr": vals.get("ivr"), "callSkew": vals.get("callSkew"), "putSkew": vals.get("putSkew")} if _gnum(vals.get("iv")) else None)
        if not tk or not src_:
            note("Type a ticker on the Grade tab and load its chain: the name's own IV, term structure and skew pick from this cell's menu.")
        else:
            nv = gr_name_vol(src_)
            w = (T or {}).get("warroom") or {}
            e_days = (pd.Timestamp(T["earnings"]) - pd.Timestamp(date.today())).days if (T and T.get("earnings")) else None
            adv = gr_name_advice(view, nv, {"dir_hint": (w.get("trigger") or {}).get("direction"),
                                            "bbuw": w.get("daily_bbuw") if w.get("daily_bbuw") is not None else _gnum(vals.get("bbuw")),
                                            "earnings_days": e_days})
            good = [x for x in adv if x["score"] > 0 and x["role"] != "avoid"][:3]
            bits = [f"IV30 {nv['iv30'] * 100:.1f}%" if nv.get("iv30") else "", f"HV20 {nv['hv']:.1f}%" if nv.get("hv") else "",
                    f"IV rank {_jr(nv['ivr'])}" if nv.get("ivr") is not None else "", f"front {nv['slope'] * 100:+.0f}% vs back" if nv.get("slope") is not None else "",
                    f"put skew {nv['p25']:.0f}%" if nv.get("p25") is not None else ""]
            note(" · ".join(b_ for b_ in bits if b_) + (f". Name vol reads {nv['level']}" if nv.get("level") else "")
                 + (f", term structure {nv['term']}." if nv.get("term") else ".") + ("" if T else " (from the Grade tab inputs; load the chain for term structure)"))
            if not good:
                note("Nothing in this cell suits this name. Passing is a position.")
            for x in good:
                md(f"<div class='gr-pick' style='--pc:{C_GREEN if x['role'] == 'primary' else C_ACCENT}'><div class='n'>{_esc(x['label'])}"
                   f" <span class='gr-role {x['role']}'>{GR_ROLE_TXT[x['role']]}</span></div><div class='w'>{_esc(' · '.join(x['why']))}</div></div>")
                st.button(f"Grade {x['label'].lower()} on {tk}", key=f"gr_use_n_{x['sid']}", on_click=_gr_cb_use, args=(x["sid"], tk, cfg, uni, bars, bench_bars))

        # grid
        sec("Every regime")
        hdr = "<tr><th></th>" + "".join(f"<th>{_esc(GR_VOLS[v_]['label'])}</th>" for v_ in GR_VOLS) + "</tr>"
        body = ""
        for dd in GR_DIRS:
            body += f"<tr><th>{_esc(GR_DIRS[dd]['label'])}<br/><span style='font-family:var(--mono)'>{GR_DIRS[dd]['posture']}</span></th>"
            for vv in GR_VOLS:
                now_ = (dd, vv) == (rg["dir"], rg["vol"])
                sel_ = (dd, vv) == key_ and not now_
                names = "<br/>".join(_esc(GR_GRID_NAME[x[0]]) for x in GR_PLAYBOOK[dd][vv]["primary"])
                body += f"<td class='{'now' if now_ else ''}{' sel' if sel_ else ''}'>{'<i>TODAY</i>' if now_ else ''}{names}</td>"
            body += "</tr>"
        md(f"<table class='gr-grid'>{hdr}{body}</table>")
        note("Rows are your posture. Columns: cheap = VIX in the bottom 35% of five years, rich = top 35%, stressed = VIX at or above "
             "VIX3M at any level. Pick a cell in 'Playbook for' above to read it.")

        # scan from the vol desk
        sec("Scan: best structure per name")
        vd = (st.session_state.get("vd_res") or {}).get("rows") or []
        loaded = st.session_state.get("gr_tk") or {}
        rows = []
        for rr in vd:
            curve = rr.get("curve")
            exps = [{"dte": int(a_), "atm": float(b_)} for a_, b_ in zip(curve["dte"], curve["atm_iv"])] if isinstance(curve, pd.DataFrame) and len(curve) else []
            rk = iv_rank(rr["sym"], rr.get("iv1m", np.nan))[0]
            src_r = {"expiries": exps, "iv30": rr.get("iv1m"), "hv20": (rr.get("rv21") or 0) * 100 or None,
                     "ivr": rk * 100 if rk is not None else None}
            nv = gr_name_vol(src_r)
            if nv and rr.get("put_skew") is not None:
                nv["p25"] = rr["put_skew"] * 100
            if nv and rr.get("call_skew") is not None:
                nv["c25"] = rr["call_skew"] * 100
            rows.append((rr["sym"], nv))
        for t_, T_ in loaded.items():
            if t_ not in {x[0] for x in rows}:
                rows.append((t_, gr_name_vol(T_)))
        out = []
        for t_, nv in rows:
            adv = [x for x in gr_name_advice(view, nv, {}) if x["score"] > 0 and x["role"] != "avoid"]
            out.append({"ticker": t_, "IV/HV": math.exp(nv["vr"]) if (nv and nv.get("vr") is not None) else np.nan,
                        "IV rank": nv.get("ivr") if nv else np.nan, "front vs back": nv.get("slope") if nv else np.nan,
                        "best fit": (adv[0]["label"] + f" ({GR_ROLE_TXT[adv[0]['role']]})") if adv else "pass",
                        "next": adv[1]["label"] if len(adv) > 1 else "", "score": adv[0]["score"] if adv else -99.0})
        if out:
            df = pd.DataFrame(out).sort_values("score", ascending=False)
            P_ = st.column_config.NumberColumn
            show_df(df.drop(columns="score"), height=min(420, 40 + 35 * len(df)), column_config={
                "IV/HV": P_(format="%.2f"), "IV rank": P_(format="%.0f"), "front vs back": P_(format="percent")})
            note("Names from your last Options > Vol desk scan plus any chain loaded here. The cell sets the menu; each name's "
                 "own IV against realized, IV rank, term slope and skew pick from it.")
        else:
            note("Run Options > Vol desk to scan names; they are ranked here by fit to today's cell.")


def _gr_tab_grade(cfg, uni, bars, bench_bars, vals, r, ctx, log) -> None:
    ex_cols = st.columns([1.5, 0.9, 1.6, 1.5, 0.9, 1.6])
    for j, name in enumerate(GR_EXAMPLES):
        ex_cols[j].button(name, key=f"gr_ex_{j}", on_click=_gr_cb_example, args=(name,))
    ex_cols[4].button("Clear", key="gr_clear", on_click=_gr_cb_clear)
    if st.session_state.get("gr_example"):
        ex_cols[5].caption(f"EXAMPLE INPUTS: {st.session_state['gr_example']}")
    msg = st.session_state.pop("gr_msg", None)
    if msg:
        st.info(msg)
    # chain loader
    c = st.columns([1, 2, 1])
    gw_txt(c[0], "Ticker", "ticker", placeholder="NVDA")
    tk = _clean_ticker(vals.get("ticker"))
    T = (st.session_state.get("gr_tk") or {}).get(tk) if tk else None
    if T:
        opts = [e["exp"] for e in T["expiries"]]
        lab = {e["exp"]: f"{e['exp']} · {e['dte']}d · IV {e['atm'] * 100:.1f}%" if e.get("atm") else f"{e['exp']} · {e['dte']}d" for e in T["expiries"]}
        if st.session_state.get("gr_exp_pick") not in opts:
            want = _gnum(vals.get("dte")) or 35
            st.session_state["gr_exp_pick"] = min(T["expiries"], key=lambda e: abs(e["dte"] - want))["exp"] if opts else None
        c[1].selectbox("Expiry from the chain", opts, key="gr_exp_pick", format_func=lambda x: lab.get(x, x))
    else:
        c[1].caption("Load the chain to pick an expiry. In Demo the chain is synthetic.")
    c[2].button("Load chain & fill" if not T else "Fill from chain", key="gr_fill", on_click=_gr_cb_fill, args=(cfg, uni, bars, bench_bars),
                help="Pulls the option chain (Massive or Demo), then fills price, IV, skew, HV20, ADR, strikes and quotes, plus "
                     "conviction and the trigger when the War Room files are present.")
    if T:
        w = T.get("warroom") or {}
        theme = T.get("theme") or w.get("theme")
        st.caption(f"{tk}: spot {T['spot']:.2f} · HV20 {T['hv20']:.1f}% · ADR {T['adr']:.2f}% · {T['n_contracts']} contracts "
                   f"({'quotes' if T['quotes'] else 'no quotes: IV-implied mids'}) · loaded {T['asof'][11:16]}"
                   + (f" · theme {theme}" if theme else "") + (f" · earnings {T['earnings']}" if T.get("earnings") else ""))
    # regime line
    rg = gr_regime_state(vals)
    if rg:
        fit = gr_role_of(rg, vals["structure"])
        md(f"<div class='gr-regline'>Regime <b>{_esc(rg['label'])}</b>{' · ' + _esc(rg['mode']) if rg.get('mode') else ''} → "
           f"{_esc(GR_STRUCTS[vals['structure']]['label'])}: <span class='gr-role {fit['role']}'>{GR_ROLE_TXT[fit['role']]}</span></div>")
    else:
        md("<div class='gr-regline'>Regime not set: no macro check on this trade. Set it on the Regime tab.</div>")

    left, right = st.columns([1.25, 1])
    with left:
        sec("The trade")
        a, b, c3 = st.columns([2, 1, 1])
        s = gw_sel(a, "Structure", "structure", list(GR_STRUCTS), fmt=lambda k: GR_STRUCTS[k]["label"])
        meta = GR_STRUCTS[s]
        gw_num(b, "Stock price", "spot", 0.01)
        gw_num(c3, "Debit you pay" if meta["kind"] == "debit" else "Credit you collect", "price", 0.01,
               help=st.session_state.get("gr_hint") or "Your limit, per share")
        a, b, c3, d4 = st.columns(4)
        if len(meta["strikes"]) == 2:
            gw_num(a, "Long call strike (back month)" if s == "diagonal" else "Lower strike", "lo", 0.5)
            gw_num(b, "Short call strike (front month)" if s == "diagonal" else "Upper strike", "hi", 0.5)
        elif len(meta["strikes"]) == 4:
            gw_num(a, "Long put", "pl", 0.5)
            gw_num(b, "Short put", "ps", 0.5)
            gw_num(c3, "Short call", "cs", 0.5)
            gw_num(d4, "Long call", "cl", 0.5)
        else:
            gw_num(a, "Strike", "k", 0.5)
        a, b, c3, d4 = st.columns(4)
        gw_num(a, "Package bid", "bid", 0.01)
        gw_num(b, "Package ask", "ask", 0.01)
        gw_num(c3, "Front-month DTE" if meta.get("two") else "Days to expiry", "dte", 1.0, "%.0f")
        if meta.get("two"):
            gw_num(d4, "Back-month DTE", "dte2", 1.0, "%.0f")
        gw_num(st.columns(4)[0], "Planned hold (trading days)", "hold", 1.0, "%.0f")

        sec("Edge")
        gw_sel(st, "Setup: name the edge in one sentence", "setup", _gr_setups_for(s), fmt=lambda k: GR_SETUPS[k]["label"])
        a, b, c3 = st.columns(3)
        if meta["mode"] == "dir":
            gw_num(a, "Conviction score", "conv", 1.0, "%.0f", help="0–10+ from the screener")
            gw_num(b, "Theme rank", "themeRank", 1.0, "%.0f")
        if vals.get("setup") == "compress":
            gw_num(c3, "Daily BBUW", "bbuw", 1.0, "%.0f")
        if vals.get("setup") == "event":
            gw_num(c3, "Avg past earnings move %", "histMove", 0.1, "%.1f")

        if meta["mode"] == "dir":
            sec("Entry")
            a, b, c3 = st.columns([1, 1, 2])
            gw_num(a, "Trigger / pivot price" if meta["dir"] == "bull" else "Breakdown level", "pivot", 0.01)
            gw_num(b, "ADR %", "adr", 0.1, "%.2f")
            gw_sel(c3, "Day of the move", "burstDay", [0, 1, 2, 3], fmt=lambda x: {0: "Pre", 1: "1", 2: "2", 3: "3+"}[x], radio=True, horizontal=True)
            if r.get("ext"):
                note(f"Price is {r['ext']['pct']:+.1f}% from the {'trigger' if meta['dir'] == 'bull' else 'breakdown'} = {r['ext']['adr']:.2f} ADR"
                     + (f" · this position costs {_gr_money(r['chase']['per_contract'])} more per contract than at the trigger" if r.get("chase") and r["chase"]["per_contract"] >= 0
                        else (f" · {_gr_money(-r['chase']['per_contract'])} less than at the trigger (early)" if r.get("chase") else "")))

        sec("Volatility")
        a, b, c3, d4 = st.columns(4)
        gw_num(a, "Front-month IV %" if meta.get("two") else "IV for this expiry %", "iv", 0.1, "%.1f")
        if meta.get("two"):
            gw_num(b, "Back-month IV %", "iv2", 0.1, "%.1f")
        gw_num(c3, "HV20 %", "hv", 0.1, "%.1f")
        gw_num(d4, "IV rank", "ivr", 1.0, "%.0f", minv=0, maxv=100)
        if meta.get("two"):
            gw_num(a, "Back-month IV when the front expires %", "ivx", 0.1, "%.1f",
                   help="Blank = the forward vol, the market's own answer (no term-structure view).")
            if r.get("iv_fwd") is not None:
                D1, D2 = _gnum(vals.get("dte")), _gnum(vals.get("dte2"))
                roll = gr_iv_at(T["expiries"], max(D2 - D1, 1)) if T else None
                if roll is None:
                    Dg = D2 - D1
                    roll = r["iv"] if Dg <= D1 else math.sqrt(max(r["iv"] ** 2 * D1 + (r["iv2"] ** 2 * D2 - r["iv"] ** 2 * D1) * (Dg - D1) / (D2 - D1), 1e-6) / Dg)
                bc = st.columns(3)
                bc[0].button(f"Forward {r['iv_fwd'] * 100:.1f}%", key="gr_ivx_f", on_click=_gr_cb_ivx, args=(None,),
                             help="The market's implied vol between the two expiries: no term-structure view")
                bc[1].button(f"Flat back {r['iv2'] * 100:.1f}%", key="gr_ivx_u", on_click=_gr_cb_ivx, args=(r["iv2"] * 100,),
                             help="The back month keeps today's IV")
                bc[2].button(f"Roll-down {roll * 100:.1f}%", key="gr_ivx_r", on_click=_gr_cb_ivx, args=(roll * 100,),
                             help="The curve keeps its shape: the back month rolls to today's IV at its remaining tenor")
        a, b = st.columns(2)
        gw_chk(a, "Earnings before expiry", "earnings")
        gw_chk(b, "This is a deliberate event trade", "deliberate", disabled=not vals.get("earnings"))
        iv_, hv_ = _gnum(vals.get("iv")), _gnum(vals.get("hv"))
        if iv_ and hv_:
            note(f"IV/HV = {iv_ / hv_:.2f} (log {math.log(iv_ / hv_):.2f}). Above 1.0 you pay more than the stock has been moving.")

        sec("Your view")
        if meta["mode"] == "dir":
            a, b = st.columns(2)
            gw_num(a, "Target price", "target", 0.01, help="Where the stock closes on your exit day")
            gw_num(b, f"Your probability it closes at or {'above' if meta['dir'] == 'bull' else 'below'} target, %", "p", 1.0, "%.0f", minv=1, maxv=99)
            if r.get("p_mkt") is not None:
                note(f"Market: {pct(r['p_mkt'])} in {r['hold_cal']} calendar days" + (f" · your number after calibration: {pct(r['p_user'])}" if r.get("cal_applied") is not None else ""))
            pl0 = gr_plan(vals, r, ctx, False) if not r.get("errs") else None
            if pl0 and not pl0.get("err") and pl0.get("levels"):
                lv = [L for L in pl0["levels"] if L["k"] != "you"]
                cols = st.columns(len(lv))
                for j, L in enumerate(lv):
                    cols[j].button(f"{'1σ' if L['k'] == 'imp' else L['label']} {L['price']:.2f}", key=f"gr_tgt_{L['k']}", on_click=_gr_cb_target, args=(L["price"],),
                                   help=f"{L['note']}: the market gives {pct(L['p_close'])} to close past it on exit day")
        else:
            gw_num(st.columns(3)[0], "Vol forecast % (realized over the hold)", "volf", 0.1, "%.1f", help="Defaults to HV20")

        with st.expander("Book and sizing"):
            a, b, c3 = st.columns(3)
            gw_num(a, "Options sleeve $", "sleeve", 100.0, "%.0f")
            gw_num(b, "Premium per trade, % of sleeve", "baseRisk", 0.5, "%.1f", help="An A-grade trade risks this much")
            gw_num(c3, "Max open option risk, % of sleeve", "heatCap", 5.0, "%.0f")
            gw_num(a, "Same-theme correlation", "rhoSame", 0.05, "%.2f", minv=0, maxv=1)
            gw_num(b, "Cross-theme correlation", "rhoCross", 0.05, "%.2f", minv=0, maxv=1)
            gw_chk(a, "Starter size until 20 graded trades are resolved", "capCal")
            gw_chk(b, "Shrink my probability by my track record (after 20)", "useCal")

    with right:
        if r.get("errs"):
            md(f"<div class='gr-verdict' style='--vc:{C_MUTED}'><div class='gr-letter'>–</div><div><div class='gr-vt'>Incomplete</div>"
               f"<div class='gr-vs'>{'<br/>'.join(_esc(e) for e in r['errs'])}</div></div></div>")
            return
        md(_gr_verdict_html(r))
        if r["gates"]:
            md("<div class='sec' style='margin-top:.2rem'>Hard stops</div>" + "".join(f"<div class='gr-gate'><b>{_esc(g['t'])}</b>{_esc(g['d'])}</div>" for g in r["gates"]))
        md("<div class='sec' style='margin-top:.4rem'>Four pillars</div>" + _gr_pillars_html(r))
        lh = _gr_line_html(r)
        if lh:
            md("<div class='sec'>The line</div>" + lh)
        sec("Numbers")
        show_df(_gr_stats_df(r, vals), height=38 + 35 * len(_gr_stats_df(r, vals)))
        ch = _gr_payoff_chart(r)
        if ch is not None:
            for c_ in ch:
                show_chart(c_)
            note("Dashed lines: spot (light), breakevens (grey), your target (blue). Hover for prices.")
        else:
            note("Add your view to see the distributions.")
        if r["flags"]:
            md("<div class='sec'>Flags</div>" + "".join(f"<div class='gr-flag {f_['s']}'>{_esc(f_['t'])}</div>" for f_ in r["flags"]))
        sec("Log it")
        gw_txt(st, "The edge in one sentence (saved with the grade)", "why")
        if st.button("Save grade to log", key="gr_save", disabled=bool(st.session_state.get("gr_example"))):
            pl = gr_plan(vals, r, ctx, True)
            plan_s = None
            if pl and not pl.get("err"):
                plan_s = json.dumps({"style": pl.get("style"), "entry": pl.get("E"), "stop": pl.get("stop"), "T1": pl.get("T1"), "T2": pl.get("T2"),
                                     "time_stop": pl.get("time_stop"), "limit": pl.get("limit"), "tp": pl.get("tp")}, default=str)
            row = {"id": f"{datetime.now():%Y%m%d%H%M%S}-{zlib.crc32(json.dumps(vals, default=str).encode()) % 10000:04d}",
                   "created": datetime.now().isoformat(timespec="seconds"), "ticker": _clean_ticker(vals.get("ticker")) or "",
                   "structure": vals["structure"], "setup": vals.get("setup"), "letter": r["letter"], "score": round(r["score"], 1),
                   "verdict": r["verdict"], "gates": "; ".join(g["t"] for g in r["gates"]),
                   "edge": round(r["pillars"]["edge"]["pts"], 1), "entry": round(r["pillars"]["entry"]["pts"], 1),
                   "price_pts": round(r["pillars"]["price"]["pts"], 1), "odds": round(r["pillars"]["odds"]["pts"], 1),
                   "p_user_raw": r.get("p_user_raw"), "p_user": r.get("p_user"), "p_mkt": r.get("p_mkt"), "ev_r": r.get("ev_r"),
                   "ext_adr": (r.get("ext") or {}).get("adr"), "chase_r": (r.get("chase") or {}).get("of_risk"),
                   "contracts": r["size"]["contracts"], "risk": r["size"]["risk_dollars"], "max_loss": r["max_loss"], "price": r["price"],
                   "kind": r["meta"]["kind"], "mode": r["mode"], "regime": (r.get("regime") or {}).get("label"), "fit": (r.get("regime") or {}).get("role"),
                   "why": vals.get("why") or "", "status": "passed" if r["letter"] in ("D", "F") else "open",
                   "plan": plan_s, "inputs": json.dumps({k: v for k, v in vals.items() if not k.startswith("h_")}, default=str)}
            log2 = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
            try:
                gr_save_log(log2)
                st.success(f"Saved {row['ticker'] or 'trade'} as {r['letter']} ({row['status']}) to {GR_LOG.name}. Add the outcome on the Log tab.")
            except Exception as e:
                st.error(f"Could not save: {type(e).__name__}: {e}")
        if st.session_state.get("gr_example"):
            st.caption("These are example inputs. Change them to a real trade before saving.")


def _gr_tab_strikes(cfg, vals, r, ctx) -> None:
    if r.get("errs"):
        note("Finish the trade on the Grade tab first.")
        return
    if r["mode"] != "dir":
        note("The strike picker covers directional spreads. Vol trades are priced on the Grade tab.")
        return
    if r.get("two"):
        note("The strike picker covers single-expiry spreads. A diagonal is priced on the Grade tab from both months.")
        return
    if not r.get("dist"):
        note("Add a target and your probability on the Grade tab; the picker ranks strikes against that view.")
        return
    tk = _clean_ticker(vals.get("ticker"))
    T = (st.session_state.get("gr_tk") or {}).get(tk) if tk else None
    E = next((e for e in T["expiries"] if e["dte"] == _gnum(vals.get("dte"))), None) if T else None
    c = st.columns(4)
    gw_num(c[0], "Strike step $", "skStep", 0.5, "%.2f", help=f"Auto {gr_auto_step(r['S'])}")
    gw_num(c[1], "25Δ call skew %", "callSkew", 1.0, "%.1f", help="vs ATM IV; −5 = calls cheaper")
    gw_num(c[2], "25Δ put skew %", "putSkew", 1.0, "%.1f", help="Moontower shows both")
    sleeve = _gnum(vals.get("sleeve")) or 0
    fB = max(r["size"]["risk_dollars"] or 0, sleeve * ((_gnum(vals.get("baseRisk")) or 5) / 100) * 0.4) / sleeve if sleeve > 0 else 0.03
    opt = {"step": vals.get("skStep"), "call_skew": vals.get("callSkew"), "put_skew": vals.get("putSkew"), "f_budget": fB,
           "chain": E["strikes"] if E else None, "expiries": T["expiries"] if T else None}
    m_ = gr_strike_matrix(vals, r, opt)
    c[3].caption(("Prices: " + (f"{E['exp']} chain" + (" (quote mids)" if T["quotes"] else " (IV-implied mids)") if m_["src"] == "chain" else "model (IV plus skew)"))
                 + f" · sized at {pct(fB, 1)} of the sleeve")
    kind = "call" if m_["bull"] else "put"
    nm = (lambda c_: f"{c_['L']:g} / {c_['H']:g}") if m_["bull"] else (lambda c_: f"{c_['H']:g} / {c_['L']:g}")
    sec(f"Three picks for {_gr_d2(r['target'])} · you {pct(r['p_user'])} vs market {pct(r['p_mkt'])} by day {_gnum(vals.get('hold')) or 5:g}")
    seen: Dict[Tuple[float, float], Dict[str, Any]] = {}
    for p_ in m_["picks"]:
        key = (p_["c"]["L"], p_["c"]["H"])
        if key in seen:
            seen[key]["why"] += " · " + p_["why"]
        else:
            seen[key] = {**p_}
    if not seen:
        note("No spread clears zero EV with at least a 15% win chance" + (f" and {m_['min_oi']:.0f}+ open interest" if m_["src"] == "chain" else "")
             + " on your view. That is an answer too: pass, or rethink the target.")
    else:
        cols = st.columns(len(seen))
        for j, p_ in enumerate(seen.values()):
            c_ = p_["c"]
            q = gr_quote(T, E, "debit_call" if m_["bull"] else "debit_put", {"lo": c_["L"], "hi": c_["H"]}) if (m_["src"] == "chain" and E) else None
            h = (f"<div class='gr-pick' style='--pc:{C_ACCENT}'><div class='w' style='color:var(--accent);font-family:var(--display);font-size:.55rem;letter-spacing:.12em;text-transform:uppercase'>{_esc(p_['why'])}</div>"
                 f"<div class='n' style='font-size:1rem'>{nm(c_)} {kind}s</div><div class='w'>{'Mid' if m_['src'] == 'chain' else 'Model cost'} ${c_['cost']:.2f}"
                 + (f" · natural ${c_['natural']:.2f}" if c_.get("natural") is not None else "") + (f" · OI {c_['oi_min']:,.0f}+" if c_.get("oi_min") is not None else "")
                 + f"<br/>Market line {pct(c_['p_mid'])} · your line {pct(c_['p_you_mid'])}<br/>Pays {c_['odds']:.2f} to 1 · EV {c_['ev_r'] * 100:+.0f}¢ per $1 · wins {pct(c_['p_win'])}</div></div>")
            cols[j].markdown(h, unsafe_allow_html=True)
            cols[j].button("Use these strikes", key=f"gr_pair_{j}", on_click=_gr_cb_pair, args=(c_["L"], c_["H"], c_["cost"], q))
    sec("Every strike pair: cents of EV per $1 risked")
    if m_["cells"]:
        dfc = pd.DataFrame(m_["cells"])
        dfc["buy"] = dfc["L"] if m_["bull"] else dfc["H"]
        dfc["sell"] = dfc["H"] if m_["bull"] else dfc["L"]
        dfc["ev_c"] = (dfc["ev_r"] * 100).round(0)
        dfc["faded"] = (dfc["p_win"] < 0.15) | (dfc["oi_min"].notna() & (dfc["oi_min"] < m_["min_oi"]))
        cur = (_gnum(vals.get("lo")), _gnum(vals.get("hi")))
        dfc["yours"] = (dfc["L"] == cur[0]) & (dfc["H"] == cur[1])
        base = alt.Chart(dfc).encode(x=alt.X("sell:O", title="sell strike", sort="ascending" if m_["bull"] else "descending"),
                                     y=alt.Y("buy:O", title="buy strike", sort="ascending" if m_["bull"] else "descending"))
        heat = base.mark_rect().encode(
            color=alt.Color("ev_r:Q", scale=alt.Scale(domain=[-0.3, 0, 0.3], range=[C_RED, C_PANEL, C_BLUE], clamp=True),
                            legend=alt.Legend(title="EV per $1", format="+.0%")),
            opacity=alt.condition("datum.faded", alt.value(0.35), alt.value(1.0)),
            tooltip=[alt.Tooltip("buy:Q"), alt.Tooltip("sell:Q"), alt.Tooltip("cost:Q", format=".2f", title="cost"),
                     alt.Tooltip("p_mid:Q", format=".0%", title="market line"), alt.Tooltip("p_you_mid:Q", format=".0%", title="your line"),
                     alt.Tooltip("odds:Q", format=".2f", title="pays x:1"), alt.Tooltip("ev_r:Q", format="+.0%", title="EV per $1"),
                     alt.Tooltip("p_win:Q", format=".0%", title="win chance")])
        txt = base.mark_text(fontSize=9, color=C_TEXT).encode(text=alt.Text("ev_c:Q", format="+.0f"))
        mine = base.transform_filter("datum.yours").mark_rect(fill=None, stroke=C_ACCENT, strokeWidth=2)
        show_chart(_alt(alt.layer(heat, txt, mine), max(260, 22 * len(m_["strikes"]))))
        note("Blue pays, red loses, on your view. Faded cells win under 15% of the time" + (" or have thin open interest" if m_["src"] == "chain" else "")
             + ". The amber box is the spread on the Grade tab. Moontower: cost ÷ width is the market's line; width ÷ cost − 1 is the payout.")
    a, b = st.columns(2)
    with a:
        sec("Outright vs spread")
        if m_["outright"]:
            ot = pd.DataFrame(m_["outright"])
            show_df(ot[["K", "cost", "ev_r", "p_win"]].rename(columns={"K": f"{kind} strike"}), height=min(320, 40 + 35 * len(ot)), column_config={
                "cost": st.column_config.NumberColumn(format="%.2f"), "ev_r": st.column_config.NumberColumn("EV per $1", format="percent"),
                "p_win": st.column_config.NumberColumn("win chance", format="percent")})
            best_o = max(m_["outright"], key=lambda x: x["ev_r"])
            best_s = m_["picks"][0]["c"] if m_["picks"] else None
            if best_s:
                note(f"Best outright {best_o['K']:g} {kind} at {best_o['ev_r'] * 100:+.0f}¢ per $1; best spread {nm(best_s)} at {best_s['ev_r'] * 100:+.0f}¢. "
                     + ("The outright wins on EV because your view lifts the whole distribution, tail included. If you only believe in the move to "
                        "the target, the spread is the cleaner bet. Far OTM options carry a lottery premium this model cannot see (Boyer & Vorkink)."
                        if best_o["ev_r"] > best_s["ev_r"] else "The spread wins: an outright keeps paying past your target, and you pay for that."))
    with b:
        sec("Which expiry")
        ex = gr_expiry_table(vals, r, opt) or []
        if ex:
            df = pd.DataFrame(ex)
            df["DTE"] = df["D"].astype(int).astype(str) + np.where(df["current"], " (now)", "")
            cols_ = ["DTE"] + (["exp"] if df["exp"].notna().any() else []) + ["atm", "cost", "ev_r", "late_ev_r", "flat_r"]
            show_df(df[cols_], height=min(360, 40 + 35 * len(df)), column_config={
                "exp": "expiry", "atm": st.column_config.NumberColumn("ATM IV", format="percent"), "cost": st.column_config.NumberColumn(format="%.2f"),
                "ev_r": st.column_config.NumberColumn("EV per $1", format="percent"),
                "late_ev_r": st.column_config.NumberColumn("move 2× slower", format="percent"),
                "flat_r": st.column_config.NumberColumn("flat through hold", format="percent")})
            note(("Each expiry priced from its own chain where your strikes are listed, otherwise its own ATM IV and skew. " if T else
                  "Same IV for every expiry: load the chain for each expiry's real IV. ") + "Short expiries pay most on time and lose most when late.")


def _gr_tab_plan(cfg, vals, r, ctx) -> None:
    if r.get("errs"):
        note("Finish the trade on the Grade tab first.")
        return
    meta = r["meta"]
    c = st.columns(5)
    if r["mode"] == "dir":
        auto = gr_default_style(vals.get("setup"))
        gw_sel(c[0], "Exit style", "style", ["", "burst", "leader"],
               fmt=lambda x: {"": f"Auto ({auto})", "burst": "Burst", "leader": "Leader"}[x], help="Burst: out in 3–5 days. Leader: a runner tranche.")
        gw_num(c[1], "Stop (stock price)" if meta["dir"] == "bull" else "Stop (stock price, above)", "stop", 0.01)
        gw_num(c[2], "Resistance / prior high" if meta["dir"] == "bull" else "Support / prior low", "resist", 0.01, help="Optional")
        gw_num(c[4], "Hurst exponent", "hurst", 0.01, "%.2f", minv=0.3, maxv=0.9, help="Your SPY work: about 0.6")
    gw_num(c[3], "Time stop (trading days)", "timeStop", 1.0, "%.0f", help="Blank = planned hold")
    i = {**vals, "style": vals.get("style") or None}
    pl = gr_plan(i, r, ctx, True)
    if not pl:
        return
    if pl.get("err"):
        warnbox(pl["err"])
        return
    debit = meta["kind"] == "debit"
    kv = []
    if pl["mode"] == "dir":
        kv = [("Buy-stop" if pl["pre"] else "Entry", _gr_d2(pl["E"]))] + ([("OK to", _gr_d2(pl["zone"]["max"]))] if pl.get("zone") else []) + [
            ("Pay ≤" if debit else "Collect ≥", _gr_d2(pl["limit"])), ("Stop", _gr_d2(pl["stop"])), ("T1", _gr_d2(pl["T1"])), ("T2", _gr_d2(pl["T2"])),
            ("Out by", f"day {pl['time_stop']:g}")]
    elif r["dir"] == "term":
        kv = [("Pay ≤", _gr_d2(pl["limit"])), ("Take profit", _gr_d2(pl["tp"])), ("Stop", _gr_d2(_jr(r["price"] * 10) / 20))] + \
             ([("Range", f"{_gr_d2(r['bes'][0])}–{_gr_d2(r['bes'][1])}")] if len(r["bes"]) == 2 else []) + [("Out by", f"day {pl['exit_day']}")]
    else:
        kv = [("Pay ≤" if debit else "Collect ≥", _gr_d2(pl["limit"]))] + [(e["name"], _gr_d2(e["limit"]) if e["limit"] is not None else e["rule"].split(" (")[0]) for e in pl["exits"]]
    kpi_row([kpi_html(k, v, "") for k, v in kv[:7]])
    if pl["mode"] == "dir":
        if not _gnum(vals.get("stop")):
            note(f"Suggested stop {_gr_d2(pl['stop_suggested'])} (1 ADR past entry) is in use.")
        sec("Price ladder")
        cmap = {"t1": C_GREEN, "t2": C_GREEN, "res": C_MUTED, "you": C_BLUE}
        mk = [(pl["stop"], "stop", C_RED), (r["S"], "now", C_TEXT)]
        if pl.get("zone"):
            mk += [(pl["zone"]["trigger"], "trigger", C_ACCENT), (pl["zone"]["chase"], "chase", C_ACCENT2)]
        mk += [(L["price"], "target" if L["k"] == "you" else L["label"], cmap.get(L["k"], C_MUTED)) for L in pl["levels"] if L["k"] != "imp"]
        show_chart(_gr_ladder(mk, (r["S"] * math.exp(-pl["sigI"]), r["S"] * math.exp(pl["sigI"])),
                              (pl["zone"]["trigger"], pl["zone"]["max"]) if pl.get("zone") else None))
        note(f"Grey band: the market's ±1σ over the hold. Amber: the buy zone. 1 hold-move = {pl['sigH'] * 100:.1f}% (HV20 × {pl['hold']:g}^{pl['H']:.2f}); "
             f"the market's = {pl['sigI'] * 100:.1f}%." + (f" {pl['resist_note']}." if pl.get("resist_note") else ""))
        lv = pd.DataFrame([{"level": L["label"], "note": L["note"], "price": L["price"], "move": L["pct"] / 100, "R": L["R"], "mkt close": L["p_close"],
                            "mkt touch": 1.0 if L["passed"] else L["p_touch"], "you": L.get("p_you"), "spread there": L["limitH"]} for L in pl["levels"]])
        P_ = st.column_config.NumberColumn
        show_df(lv, column_config={"price": P_(format="%.2f"), "move": P_(format="percent"), "R": P_(format="%.1f"), "mkt close": P_(format="percent"),
                                   "mkt touch": P_(format="percent"), "you": P_(format="percent"), "spread there": P_(format="%.2f")})
        note(f"Mkt close: chance the stock closes past the level on day {pl['hold']:g}. Touch: chance it trades there at all, about twice the close "
             "odds (Moontower's one-touch rule). Spread there: its value if the level is reached on the last day of the hold, IV unchanged.")
    else:
        sec("Range")
        mk = [(b_, "BE", C_MUTED) for b_ in r["bes"]] + [(r["S"], "now", C_TEXT)]
        if pl.get("strike_line"):
            mk.append((pl["strike_line"], "strike", C_ACCENT))
        if pl.get("ranges"):
            mk += [(pl["ranges"]["lo"], "short put", C_RED), (pl["ranges"]["hi"], "short call", C_RED)]
        show_chart(_gr_ladder(mk, (r["S"] * math.exp(-pl["sigV"]), r["S"] * math.exp(pl["sigV"]))))
        note(f"Grey band: your forecast move over the hold, ±{pl['sigV'] * 100:.1f}%.")

    sz = r["size"]
    ent, hold_l, ex_l = [], [], []
    if pl["mode"] == "dir":
        if pl.get("zone"):
            z = pl["zone"]
            ent.append(_gr_li("Where", f"{'Buy-stop at' if pl['pre'] else 'Trigger'} <b>{_gr_d2(z['trigger'])}</b> · ideal ≤ <b>{_gr_d2(z['ideal'])}</b> · OK ≤ <b>{_gr_d2(z['max'])}</b>",
                              f"Stop chasing at {_gr_d2(z['chase'])} (2 ADR or 10%). O'Neil's buy zone ends 5% past the pivot; Stockbee buys at the start of the move, never after two up days."))
        else:
            ent.append(_gr_li("Where", "Enter a trigger and ADR on the Grade tab to get a buy zone."))
    ent.append(_gr_li("Price", (f"{'Pay up to' if debit else 'Collect at least'} <b>{_gr_d2(pl['limit'])}</b>" if pl["limit"] is not None else "<b>No price works</b>"),
                      (f"Start at mid ({_gr_d2(r['price'])} entered) and work toward it. Past {_gr_d2(pl['limit'])} the trade earns less than +10¢ per $1 risked on your view."
                       if pl["limit"] is not None else "No price clears +10¢ per $1 risked on your view. Pass.")))
    ent.append(_gr_li("Size", f"<b>{sz['contracts']}</b> contracts · <b>{_gr_money(sz['contracts'] * sz['per_contract'])}</b> at risk" if sz["contracts"] > 0 else "<b>0 contracts</b>",
                      ("Max loss is the premium; the stop usually exits well before that." if debit else "Max loss is the width minus the credit; the stop exits before that.")
                      if sz["contracts"] > 0 else ("A hard stop is failing on the Grade tab." if r["gates"] else "The grade or the budget does not fit one contract.")))
    if r["gates"]:
        ent.append(_gr_li("Blocked", f"<b>{_esc(', '.join(g['t'] for g in r['gates']))}</b>", "Fix these before any entry."))
    if pl["mode"] == "dir":
        hold_l.append(_gr_li("Stop", f"Daily close {'below' if pl['s'] == 1 else 'above'} <b>{_gr_d2(pl['stop'])}</b>",
                             f"Stopped out on day 1, you lose about {_gr_money(-pl['stop_pnl'])} per contract ({pct(pl['stop_of_risk'])} of max loss) instead of the full {_gr_money(r['max_loss'] * 100)}."))
        hold_l.append(_gr_li("Time", f"Day <b>{pl['time_stop']:g}</b>: exit unless past <b>{_gr_d2(pl['progress'])}</b>",
                             f"That is 1 ADR in your favor. Sitting flat until then costs about {_gr_money(-pl['flat_pnl'])} per contract in decay."))
        hold_l.append(_gr_li("After T1", f"Stop on the rest moves to <b>{_gr_d2(pl['E'])}</b>", "Kullamägi sells a third to half within 3–5 days and holds the rest risk-free."))
    elif r["dir"] == "term":
        if len(r["bes"]) == 2:
            hold_l.append(_gr_li("Range", f"Exit on a daily close outside <b>{_gr_d2(r['bes'][0])}</b>–<b>{_gr_d2(r['bes'][1])}</b>",
                                 "Those are the breakevens at the front expiry. A calendar pays only near its strike."))
        hold_l.append(_gr_li("Time", f"Day <b>{pl['exit_day']}</b> at the latest", "A week before the front month expires: close, or roll the short leg out. Its gamma dominates the last week (Moontower)."))
        hold_l.append(_gr_li("Vol", "Watch the back month's IV", f"You are long the back month's vega. Your plan assumes {r['ivx'] * 100:.1f}% at the front expiry; a broad drop in vol hurts even with the stock at the strike."))
    else:
        hold_l.append(_gr_li("Time", f"Day <b>{pl['time_stop']:g}</b>", "If the move has not come by then, theta has won. Exit." if r["dir"] == "long_vol" else "Short premium: also exit with 21 days left."))
    hold_l.append(_gr_li("Daily", "Re-grade at today's price (panel below)", "Sinclair and Mack argue against 'taking profits' or 'letting it run': each day the only question is whether you would buy this position now."))
    if vals.get("earnings"):
        hold_l.append(_gr_li("Event", "This is an event trade" if vals.get("deliberate") else "<b>Exit before earnings</b>",
                             "Vol drops right after the print. Sell soon after it." if vals.get("deliberate") else "Earnings land before expiry. Holding through turns a setup into a coin flip on the print."))
    if pl["mode"] == "dir":
        if pl.get("capture"):
            ex_l.append(_gr_li("Cap", f"{'Close or roll at a mark of' if debit else 'Buy back at'} <b>{_gr_d2(pl['capture']['mark'])}</b>",
                               f"{pl['capture']['note']}, near {_gr_d2(pl['capture']['price'])} on the stock. Past that you risk most of the value to win the last sliver."))
        if pl.get("rr_flag"):
            ex_l.append(_gr_li("Check", f"<b>{_esc(pl['rr_flag'])}</b>"))
        ex_l.append(_gr_li("Limits", "Place the T1 and T2 sells as GTC limits right after the fill", "Prices assume the level is reached on the last day of the hold with IV unchanged."))
    ent_h = "<div class='sec'>1 · Entry</div><ul class='gr-steps'>" + "".join(ent) + "</ul>"
    hold_h = "<div class='sec'>2 · Hold</div><ul class='gr-steps'>" + "".join(hold_l) + "</ul>"
    a, b = st.columns(2)
    a.markdown(ent_h, unsafe_allow_html=True)
    b.markdown(hold_h, unsafe_allow_html=True)
    sec("3 · Exit")
    show_df(pd.DataFrame([{"tranche": e["name"], "qty": str(e["qty"]) if e["qty"] else "—", "trigger": e["rule"],
                           "GTC limit": "—" if e["limit"] is None else f"{e['limit']:.2f}", "then": e["then"]} for e in pl["exits"]]),
            column_config={"trigger": st.column_config.TextColumn(width="large"), "then": st.column_config.TextColumn(width="large")})
    if ex_l:
        md("<ul class='gr-steps'>" + "".join(ex_l) + "</ul>")
    sec("Check an open position")
    note("Holding is a new decision each day. Enter today's numbers: the plan's rules run first, then the trade is re-graded at today's price.")
    c = st.columns(6)
    gw_num(c[0], "Stock price now", "h_spot", 0.01)
    gw_num(c[1], "Spread mark now" if debit else "Cost to close now", "h_mark", 0.01)
    gw_num(c[2], "Trading days held", "h_days", 1.0, "%.0f")
    if pl["mode"] == "dir":
        gw_sel(c[3], "Trims done", "h_trims", [0, 1, 2], radio=True, horizontal=True)
        gw_num(c[4], "Today's target", "h_target", 0.01, help=f"e.g. T1 {pl['T1']:.2f}")
        gw_num(c[5], "Today's probability %", "h_p", 1.0, "%.0f", minv=1, maxv=99)
    now = {"spot": vals.get("h_spot"), "mark": vals.get("h_mark"), "days": vals.get("h_days"), "trims": vals.get("h_trims") or 0,
           "target": vals.get("h_target"), "p": vals.get("h_p")}
    hc = gr_hold_check(i, r, pl, now, ctx)
    if hc.get("need"):
        note("Enter today's stock price and mark to get a call: hold, trim, close or exit.")
    else:
        line = (f" · market line now {pct(hc['vert']['p_mkt_mid'])} past ${hc['vert']['mid']:.2f} vs you {pct(hc['vert']['p_you_mid'])}" if hc.get("vert") else
                (f" · market {pct(hc['p_mkt'])} vs you {pct(hc['p_user'])} to reach today's target" if hc.get("p_mkt") is not None else ""))
        md(hero_html(hc["call"], GR_CALL_COLOR[hc["call"]], f"Open P&L {hc['pnl_r']:+.2f}R of max loss{line}", hc["why"]))


def _gr_tab_log(log: pd.DataFrame, uni: pd.DataFrame, vals: Dict[str, Any]) -> None:
    rows = log.to_dict("records")
    closed = [x for x in rows if x.get("status") == "closed" and _gr_r(x) is not None]
    Rs = [_gr_r(x) for x in closed]
    s = gr_tstat(Rs)
    resolved = [x for x in rows if _gr_bool(x.get("target_hit")) is not None]
    hits = sum(1 for x in resolved if _gr_bool(x.get("target_hit")))
    clvs = [v for v in (_gr_clv(x) for x in rows) if v is not None]
    kpi_row([kpi_html("Graded", len(rows), f"{sum(1 for x in rows if x.get('status') == 'passed')} passed"),
             kpi_html("Closed", len(closed), f"{sum(1 for x in rows if x.get('status') == 'open')} open"),
             kpi_html("Avg R", f"{s['m']:+.2f}" if s else "—", f"p ≈ {s['p']:.2f} (n {s['n']})" if (s and s.get("p") is not None) else "needs 2+ closed"),
             kpi_html("Target hit", pct(hits / len(resolved)) if resolved else "—", f"{len(resolved)} resolved"),
             kpi_html("3-day CLV", f"{sum(clvs) / len(clvs):+.2f}R" if clvs else "—", f"{len(clvs)} marked")])
    if not rows:
        note(f"No graded trades yet. Grade a trade and Save it; the log is {GR_LOG}.")
        return
    a, b = st.columns(2)
    with a:
        sec("Grades vs results")
        g = []
        for L in ("A", "B", "C", "D"):
            xs = [_gr_r(x) for x in closed if x.get("letter") == L]
            ts = gr_tstat(xs)
            g.append({"grade": L, "n": len(xs), "avg_R": float(np.mean(xs)) if xs else np.nan,
                      "lo": (ts["m"] - 1.96 * ts["se"]) if ts else np.nan, "hi": (ts["m"] + 1.96 * ts["se"]) if ts else np.nan})
        gd = pd.DataFrame(g)
        if closed:
            bars_ = alt.Chart(gd).mark_bar(color=C_ACCENT).encode(x=alt.X("grade:N", title=None), y=alt.Y("avg_R:Q", title="avg R per closed trade"),
                                                                tooltip=["grade", "n", alt.Tooltip("avg_R:Q", format="+.2f")])
            err = alt.Chart(gd.dropna(subset=["lo"])).mark_rule(color=C_TEXT).encode(x="grade:N", y="lo:Q", y2="hi:Q")
            show_chart(_alt(alt.layer(bars_, err), 220))
        note(f"{len(closed)} closed so far. Read this after 30+; the 95% ranges are wide until then. If A's don't beat C's, the rubric needs work.")
    with b:
        sec("Your probabilities")
        rr_ = [x for x in resolved if _gnum(x.get("p_user_raw")) is not None]
        if rr_:
            bins = []
            for lo_, hi_ in ((0, .2), (.2, .35), (.35, .5), (.5, .65), (.65, 1.01)):
                xs = [x for x in rr_ if lo_ <= _gnum(x["p_user_raw"]) < hi_]
                if xs:
                    bins.append({"you said": np.mean([_gnum(x["p_user_raw"]) for x in xs]), "hit": np.mean([1.0 if _gr_bool(x["target_hit"]) else 0.0 for x in xs]),
                                 "market": np.mean([_gnum(x.get("p_mkt")) or 0 for x in xs]), "n": len(xs)})
            bd = pd.DataFrame(bins)
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color=C_MUTED).encode(x="x:Q", y="y:Q")
            pts = alt.Chart(bd).mark_circle(color=C_ACCENT, opacity=0.9).encode(
                x=alt.X("you said:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")), y=alt.Y("hit:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                size=alt.Size("n:Q", legend=None), tooltip=[alt.Tooltip("you said:Q", format=".0%"), alt.Tooltip("market:Q", format=".0%"), alt.Tooltip("hit:Q", format=".0%"), "n"])
            show_chart(_alt(alt.layer(diag, pts), 220))
        cal = gr_calibration([{"target_hit": _gr_bool(x.get("target_hit")), "p_user_raw": _gnum(x.get("p_user_raw")), "p_mkt": _gnum(x.get("p_mkt"))}
                              for x in resolved if x.get("status") in ("closed", "passed")])
        note(f"{cal['n']} of 20 resolved needed before the grader adjusts your probabilities." if cal["k"] is None else
             f"You keep {cal['k'] * 100:.0f}% of the edge you claim over the market (said {pct(cal['pu'])}, market {pct(cal['pm'])}, hit {pct(cal['hit'])}).")
    sec("Book heat")
    themes = dict(zip(uni["ticker"], uni["theme"])) if len(uni) else {}
    open_ = []
    for x in rows:
        if x.get("status") == "open" and _gnum(x.get("max_loss")):
            cf = _gnum(x.get("contracts_filled"))
            cf = cf if cf is not None else (_gnum(x.get("contracts")) or 0)
            tk = str(x.get("ticker") or "").upper()
            open_.append({"ticker": tk, "theme": themes.get(tk) or "Unclassified", "risk": cf * _gnum(x["max_loss"]) * 100})
    if open_:
        bh = gr_book_heat(open_, None, {"rho_same": _gnum(vals.get("rhoSame")) or 0.6, "rho_cross": _gnum(vals.get("rhoCross")) or 0.2})
        sleeve = _gnum(vals.get("sleeve")) or 0
        cap = (_gnum(vals.get("heatCap")) or 30) / 100 * sleeve
        kpi_row([kpi_html("Open option risk", _gr_money(bh["total"]), f"of {_gr_money(cap)} cap", "bad" if bh["total"] > cap else ""),
                 kpi_html("Of sleeve", pct(bh["total"] / sleeve) if sleeve else "—", f"cap {(_gnum(vals.get('heatCap')) or 30):.0f}%"),
                 kpi_html("Independent bets", f"{bh['eff_bets']:.1f}", f"{len(open_)} open trades at the book correlations")])
        bt = pd.DataFrame([{"theme": k, "risk": v, "names": ", ".join(o["ticker"] for o in open_ if o["theme"] == k)} for k, v in bh["by_theme"].items()]).sort_values("risk", ascending=False)
        show_df(bt, column_config={"risk": st.column_config.NumberColumn(format="$%.0f")})
    else:
        note("No open trades. Open trades are log rows with status 'open'; their risk is contracts × max loss.")
    near = [_gr_r(x) for x in closed if _gnum(x.get("ext_adr")) is not None and _gnum(x["ext_adr"]) <= 0.5]
    far = [_gr_r(x) for x in closed if _gnum(x.get("ext_adr")) is not None and _gnum(x["ext_adr"]) > 0.5]
    note(f"Chasing check: within 0.5 ADR of the trigger {len(near)} trades, avg {np.mean(near):+.2f}R · beyond 0.5 ADR {len(far)} trades, avg {np.mean(far):+.2f}R."
         if (near and far) else f"Chasing check: {len(near)} closed trades within 0.5 ADR of the trigger, {len(far)} beyond. Needs some of each.")
    sec("Trades: add outcomes")
    view = log.copy()
    yn = lambda v: {True: "yes", False: "no"}.get(_gr_bool(v), "")  # noqa: E731
    view["target_hit"] = view["target_hit"].map(yn)
    view["followed_plan"] = view["followed_plan"].map(yn)
    view["R"] = [_gr_r(x) for x in view.to_dict("records")]
    for c_ in ("note", "why", "status", "regime", "fit", "ticker", "structure", "letter"):
        view[c_] = view[c_].fillna("").astype(str).replace({"nan": ""})
    view = view.sort_values("created", ascending=False)
    cols = ["created", "ticker", "structure", "letter", "score", "regime", "fit", "status", "contracts", "contracts_filled", "pnl", "mark3",
            "target_hit", "followed_plan", "R", "note", "why", "id"]
    ed = st.data_editor(view[cols], key="gr_log_ed", hide_index=True, disabled=[c_ for c_ in cols if c_ not in
                        ("status", "contracts_filled", "pnl", "mark3", "target_hit", "followed_plan", "note")],
                        column_config={"status": st.column_config.SelectboxColumn(options=["open", "closed", "passed"]),
                                       "target_hit": st.column_config.SelectboxColumn("target there on exit day", options=["", "yes", "no"]),
                                       "followed_plan": st.column_config.SelectboxColumn("followed plan", options=["", "yes", "no"]),
                                       "pnl": st.column_config.NumberColumn("P&L $", format="%.0f"),
                                       "mark3": st.column_config.NumberColumn("mark 3 sessions in", format="%.2f"),
                                       "R": st.column_config.NumberColumn(format="%+.2f"), "score": st.column_config.NumberColumn(format="%.0f")})
    a, b, _ = st.columns([1, 1, 3])
    if a.button("Save outcomes", key="gr_log_save"):
        upd = log.set_index("id")
        for rec in ed.to_dict("records"):
            if rec["id"] in upd.index:
                for c_ in ("status", "contracts_filled", "pnl", "mark3", "target_hit", "followed_plan", "note"):
                    upd.at[rec["id"], c_] = rec[c_]
        gr_save_log(upd.reset_index()[GR_LOG_COLS])
        st.success("Outcomes saved.")
    b.download_button("Download log (CSV)", log.to_csv(index=False), "grader_log.csv", "text/csv")
    note("3-day CLV is the spread's mark three sessions after entry, in R: whether the market moved toward your bet long before the trade "
         "resolves, which needs far fewer trades to read than P&L (Mack). Delete rows by editing the CSV.")


def _gr_tab_rubric() -> None:
    sec("How a grade is built")
    md("""<ul class='gr-steps'>
<li><b>Hard stops.</b> Any one makes it "No trade": no named edge, no specific view, chasing past the trigger, earnings inside the expiry (unless a deliberate event trade), a market wider than 30% of mid, entry mode CASH on a long (or ANTICIPATION_ONLY once price is through the trigger), negative expected value at your own odds.</li>
<li><b>Four pillars, 25 points each.</b> Edge (War Room conviction and theme rank; or the vol edge's evidence), Entry (distance past the trigger in ADRs, day of the move, expiry fit; IV rank for vol trades), Price (bid-ask as % of mid, and IV vs HV20 and IV rank weighted by how much vol the structure owns), Odds (expected value per $1 risked on your view: +30¢ or more is full marks).</li>
<li><b>Size.</b> A (80+) risks the full per-trade premium, B 70%, C 40%, D passes. The regime cell scales it, ANTICIPATION_ONLY halves longs, a carry unwind cuts 40%, an avoided structure halves it. Half-Kelly on your own odds caps it, open same-theme risk cuts it (first-order Kelly with correlation), and until 20 grades are resolved every trade is starter size.</li>
</ul>""")
    sec("Regime playbook")
    md("""<ul class='gr-steps'>
<li><b>Direction</b> comes from the War Room posture: BUY_RIP risk-on, BUY_DIP recovery, NEUTRAL chop, AVOID risk-off. Without the War Room files, the lab's climate chip suggests one.</li>
<li><b>Vol</b> comes from VIX against its five-year history and VIX/VIX3M. Without the War Room files, SPY's 30-day ATM IV stands in for VIX and its 30/90-day ratio for VIX/VIX3M.</li>
<li><b>No new short vol in backwardation.</b> The VIX curve's slope predicts variance-asset returns; the flatter or more inverted, the worse for short vol (Johnson).</li>
<li><b>Own vol when cheap, sell it when rich.</b> A wide variance premium pays sellers and has preceded better index returns (Bollerslev, Tauchen &amp; Zhou); options where IV is far above realized have the worst returns (Goyal &amp; Saretto).</li>
<li><b>Calendars when the front month is rich.</b> Short-dated IV well above longer-dated IV is overpriced in the cross-section (Vasquez); a calendar is a bet on forward vol (Moontower), and an ORATS backtest improved SPY calendars by entering only with the curve flat or inverted.</li>
<li><b>Put credit spreads in rich bull markets</b>: OTM puts are priced above OTM calls by more than their risk justifies (Hull &amp; Sinclair, index options).</li>
<li><b>Small and fast after a panic</b>: momentum crashes come at the rebound, led by the losers (Daniel &amp; Moskowitz).</li>
</ul>""")
    sec("Calendars and diagonals")
    note("Valued at the front expiry. The back month then prices at the IV you choose: the forward vol by default (the market's own answer, "
         "so with no view the trade is worth what it costs), back IV unchanged, or the curve keeping its shape. The edge comes from realized "
         "vol below the front month's IV and from the back month holding its IV above the forward. Exits: about +25% of the debit, a stop at "
         "half the debit or a close outside the breakevens, and out a week before the front expires.")
    sec("Plan, strikes, log")
    note("Targets are hold-moves: HV20 scaled by days^H with H about 0.6 from your SPY work; T1 = 1, T2 = 2, pulled in by resistance. Burst "
         "trades take half at T1 and the rest at T2 or the time stop; leaders a third, a third and a runner on the 21 EMA. Debit spreads close or "
         "roll at 80% of width; short premium at 50% of the credit or 21 DTE (tastylive). The strike picker scores every vertical up to your "
         "target (Moontower's Blaster): most edge per $1, best log growth at your bet size, and highest hit rate above +10¢. The log tracks "
         "grades against R, your stated probabilities against hit rates, and 3-day closing line value; after 20 resolved trades it shrinks your "
         "probability toward the market's by your real hit rate.")
    sec("Limits")
    note("Black-Scholes with flat vol per expiry, no rates or dividends; skew enters through the price you pay and the chain. Thresholds are "
         "starting points from the sources, not fitted to your trades. The log is how you fit them.")


def render_grader(cfg: Dict[str, Any], uni: pd.DataFrame, bars: Dict[str, pd.DataFrame], bench_bars: Dict[str, pd.DataFrame],
                  hvs: Dict[str, float], clim: Optional[Dict[str, Any]]) -> None:
    vals = _gr_init(cfg, clim, bench_bars, hvs)
    log = gr_load_log()
    ctx = _gr_ctx(vals, log, uni)
    r = gr_grade(vals, ctx)
    T = st.tabs(["Regime", "Grade", "Strikes", "Plan", "Log", "Rubric"])
    with T[1]:
        _gr_tab_grade(cfg, uni, bars, bench_bars, vals, r, ctx, log)
    with T[0]:
        _gr_tab_regime(cfg, uni, bars, bench_bars, hvs, clim, vals, r)
    with T[2]:
        _gr_tab_strikes(cfg, vals, r, ctx)
    with T[3]:
        _gr_tab_plan(cfg, vals, r, ctx)
    with T[4]:
        _gr_tab_log(log, uni, vals)
    with T[5]:
        _gr_tab_rubric()
