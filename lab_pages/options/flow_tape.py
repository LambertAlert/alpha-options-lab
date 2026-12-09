"""Options > Flow tape tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import json
import math
import threading
from concurrent.futures import as_completed, ThreadPoolExecutor
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, HERE, INDEX_CORE, INDEX_SET, INDEX_TAPE, METAL_TAPE, REGIME_COLOR, SECTOR_CORE, VOL_TAPE, _esc,
    atomic_write_json, extract_contract, fetch_chain, hero_html, kpi_row, md, note, sec, show_df, warnbox,
)


EQUITY_TAPE = INDEX_CORE + SECTOR_CORE


# ═══════════════════════════════════════════════════════════════════════════
#  FLOW TAPE  (Flowseidon taxonomy; unsigned-safe)
# ═══════════════════════════════════════════════════════════════════════════

URGENT_OTM = (0.02, 0.06)


URGENT_DTE = 7


URGENT_PREMIUM = 1_000_000


OI_STATE = HERE / "data" / "flowseidon_oi_state.json"


PROTOTYPE = {
    "NVDA": "SMH", "AVGO": "SMH", "TSM": "SMH", "AMD": "SMH", "AMAT": "SMH", "LRCX": "SMH", "KLAC": "SMH",
    "ASML": "SMH", "MU": "SMH", "QCOM": "SMH", "AAPL": "XLK", "MSFT": "XLK", "GOOGL": "QQQ", "GOOG": "QQQ",
    "META": "QQQ", "AMZN": "QQQ", "NFLX": "QQQ", "TSLA": "QQQ", "XOM": "XLE", "CVX": "XLE", "COP": "XLE",
    "SLB": "XLE", "JPM": "XLF", "BAC": "XLF", "GS": "XLF", "WFC": "XLF", "MS": "XLF",
}


FLOW_LEGEND = [
    ("BULLISH_ASK", "Call printed at or through the ask.", "Someone paid for upside now. Could be a debit's long leg or a dealer, not 'buy the stock'."),
    ("BEARISH_ASK", "Put printed at or through the ask.", "Protection or a short was paid for. On the index this is hedge demand."),
    ("PUT_SELL_STO", "Put printed at or through the bid.", "Premium being sold; the best bullish index tell when it lives in 8-45 DTE."),
    ("CALL_SELL_STO", "Call printed at or through the bid.", "Upside rented out: mildly defensive or income."),
    ("MULTI_LEG", "Same expiry has both a call and a put above the floor.", "The loud wing is probably half of a spread; don't read it as naked conviction."),
    ("URGENT", "2-6% OTM, <= 7 DTE, >= $1M on an index ETF.", "Event or dealer urgency. Look, don't copy."),
    ("UNK / UNSIGNED", "No quote or trade to compare with (Options Starter).", "Premium is unsigned. It can size heat, never direction."),
    ("O/S", "Flagged premium / stock dollar volume.", "Loud options vs the equity tape (Johnson-So use contract/share volume)."),
    ("OI vs saved", "Snapshot OI minus the OI saved on the previous run.", "OI is end-of-prior-session, so this grades the PREVIOUS run's prints."),
]


def side_guess(c) -> str:
    last, bid, ask, mid = c.get("last"), c.get("bid"), c.get("ask"), c.get("mid")
    if last is None:
        return "UNK"
    if bid is not None and ask is not None and ask >= bid:
        pad = max((ask - bid) * 0.15, 0.01)
        return "ASK" if last >= ask - pad else ("BID" if last <= bid + pad else "MID")
    if mid is not None:
        return "ASK" if last >= mid else "BID"
    return "UNK"


def _intent(ctype, side) -> str:
    return {("call", "ASK"): "CALL_BUY", ("call", "BID"): "CALL_SELL",
            ("put", "ASK"): "PUT_BUY", ("put", "BID"): "PUT_SELL"}.get((ctype, side), "UNK")


def _otm(c, spot):
    k = c.get("strike")
    if not spot or not k:
        return None
    return (k - spot) / spot if c.get("type") == "call" else ((spot - k) / spot if c.get("type") == "put" else None)


def score_contract(c, spot, cfg, oi_state) -> Optional[Dict[str, Any]]:
    vol, oi, mark, dte, tk = c.get("volume") or 0.0, c.get("oi") or 0.0, c.get("mark"), c.get("dte"), c.get("underlying") or ""
    if mark is None or mark <= 0 or vol < cfg["min_volume"]:
        return None
    if dte is None or dte < cfg["dte_lo"] or dte > cfg["dte_hi"]:
        return None
    if oi < cfg["min_oi"] and vol < cfg["min_volume"] * 3:
        return None
    prem = vol * mark * 100.0
    floor = (cfg["min_premium_index"] if tk in INDEX_CORE or tk in VOL_TAPE else
             cfg["min_premium_sector"] if tk in SECTOR_CORE or tk in METAL_TAPE else cfg["min_premium"])
    if prem < floor:
        return None
    voi = vol / max(oi, 1.0)
    if voi < (cfg["min_vol_oi_index"] if tk in INDEX_CORE or tk in VOL_TAPE else cfg["min_vol_oi"]):
        return None
    otm = _otm(c, spot)
    dw = 0.6 if dte is None else (0.35 if dte <= 7 else (1.0 if dte <= 45 else 0.55))
    ow = 0.8 if otm is None else (0.40 if otm > 0.12 else (0.75 if otm > 0.05 else 1.0))
    side = side_guess(c)
    prev = oi_state.get(c.get("occ") or "")
    chg = None if prev is None or c.get("oi") is None else c["oi"] - prev
    return {**c, "spot": spot or c.get("spot"), "premium_usd": round(prem), "vol_oi": round(voi, 3),
            "otm_pct": None if otm is None else round(otm * 100, 2), "side": side,
            "intent": _intent(c.get("type"), side), "unusual_score": round(math.log1p(prem) * min(voi, 8.0) * dw * ow, 4),
            "oi_vs_saved": chg, "oi_up_vs_saved": None if chg is None else bool(chg > 0)}


def _bucket(c, multi) -> str:
    tag = {"CALL_BUY": "BULLISH_ASK", "PUT_BUY": "BEARISH_ASK", "PUT_SELL": "PUT_SELL_STO",
           "CALL_SELL": "CALL_SELL_STO"}.get(c.get("intent"), "UNK")
    if multi:
        tag += "/MULTI_LEG"
    if c.get("underlying") in INDEX_SET:
        tag = "ETF_FLOW/" + tag
        otm = (c.get("otm_pct") or -99) / 100
        if (c.get("premium_usd") or 0) >= URGENT_PREMIUM and (c.get("dte") or 99) <= URGENT_DTE \
                and URGENT_OTM[0] <= otm <= URGENT_OTM[1]:
            tag += "/URGENT"
    return tag


def rollup(tk: str, rows: List[dict], spot, dollar_vol, is_index: bool) -> Dict[str, Any]:
    def prem(pred):
        return float(sum(r.get("premium_usd") or 0 for r in rows if pred(r)))
    bull = prem(lambda r: "BULLISH_ASK" in r["bucket"])
    bear = prem(lambda r: "BEARISH_ASK" in r["bucket"])
    ps = prem(lambda r: "PUT_SELL_STO" in r["bucket"])
    cs = prem(lambda r: "CALL_SELL_STO" in r["bucket"])
    call_u, put_u = prem(lambda r: r.get("type") == "call"), prem(lambda r: r.get("type") == "put")
    side_known = (bull + bear + ps + cs) > 0
    if not side_known and (call_u + put_u) > 0:
        bull, bear, ps, cs = call_u, put_u, 0.0, 0.0      # display only; never votes
    p07 = prem(lambda r: (r.get("dte") if r.get("dte") is not None else 99) <= 7)
    p845 = prem(lambda r: 8 <= (r.get("dte") or 0) <= 45)
    total = bull + bear + ps + cs
    if total <= 0:
        bias = "NONE"
    elif not side_known:
        bias = "UNSIGNED"
    elif (bull + ps) >= total * 0.60 and (bull + ps) > (bear + cs):
        bias = "BULLISH_TAPE"
    elif (bear + cs) >= total * 0.60 and (bear + cs) > (bull + ps):
        bias = "BEARISH_TAPE"
    elif ps >= total * 0.40 and ps > bear:
        bias = "OVERWRITE_TAPE"
    else:
        bias = "MIXED"
    top = max(rows, key=lambda r: r.get("premium_usd") or 0) if rows else {}
    return {"ticker": tk, "universe": "INDEX" if is_index else "NAME", "spot": spot,
            "prototype_etf": None if is_index else PROTOTYPE.get(tk), "n_flagged": len(rows),
            "bullish_ask": bull, "bearish_ask": bear, "put_sell_sto": ps, "call_sell_sto": cs,
            "side_available": side_known, "multi_leg_prem": prem(lambda r: "MULTI_LEG" in r["bucket"]),
            "prem_0_7": p07, "prem_8_45": p845, "share_8_45": (p845 / (p07 + p845)) if (p07 + p845) else None,
            "urgent_n": sum(1 for r in rows if "URGENT" in r["bucket"]),
            "os_ratio": (total / dollar_vol) if (dollar_vol and total) else None,
            "bias": bias, "top_contract": top.get("occ"), "top_bucket": top.get("bucket"),
            "top_premium": top.get("premium_usd"), "top_dte": top.get("dte")}


def flow_regime(tape: List[Dict[str, Any]]) -> Tuple[str, str]:
    by = {r["ticker"]: r for r in tape}
    signed = {t for t, r in by.items() if r.get("side_available")}

    def g(t, k):
        return float(by[t].get(k) or 0) if t in signed else 0.0

    put_buy = sum(g(t, "bearish_ask") for t in EQUITY_TAPE)
    put_sell = sum(g(t, "put_sell_sto") for t in EQUITY_TAPE)
    call_buy = sum(g(t, "bullish_ask") for t in EQUITY_TAPE)
    call_sell = sum(g(t, "call_sell_sto") for t in EQUITY_TAPE)
    short_dte = sum(float(r.get("prem_0_7") or 0) for r in tape)
    mid_dte = sum(float(r.get("prem_8_45") or 0) for r in tape)
    total = put_buy + put_sell + call_buy + call_sell
    vol_bid = sum(g(t, "bullish_ask") for t in VOL_TAPE)
    signed_eq = bool(signed & set(EQUITY_TAPE))
    if not tape:
        return "MIXED", "No index rows cleared the floors."
    if short_dte > 0 and short_dte / (short_dte + mid_dte + 1) >= 0.70 and mid_dte < short_dte:
        return "PIN_NOISE", f"{short_dte / max(short_dte + mid_dte, 1):.0%} of flagged index premium is 0-7 DTE. Pin or lottery; not direction."
    if not signed_eq:
        return "MIXED", ("Trade side is unavailable on the equity index tape (no quotes or trades in this snapshot), "
                         "so premium is unsigned and cannot tag a regime. Sleeves stay on ranks.")
    if total <= 0:
        return "MIXED", "Index premium below the floors."
    if vol_bid >= 150_000:
        return "VOL_BID", f"VIXY/UVXY call buying ${vol_bid:,.0f}. Sit on short premium."
    iwm, spy = g("IWM", "bearish_ask"), g("SPY", "bearish_ask")
    if "IWM" in signed and "SPY" in signed and iwm > 0 and iwm >= spy * 1.15 and iwm >= 150_000:
        return "SMALLCAP_STRESS", f"IWM put buying ${iwm:,.0f} vs SPY ${spy:,.0f}. Cut the debit sleeve first."
    if put_buy >= total * 0.45 and put_buy > put_sell:
        return "HEDGE_BID", f"Index put buying ${put_buy:,.0f} dominates. Protection is being paid for."
    if put_sell >= total * 0.40 and put_sell > put_buy and mid_dte >= short_dte:
        return "OVERWRITE", f"Index put selling ${put_sell:,.0f} dominates with 8-45 DTE present. Credit permission."
    tech = g("SMH", "bullish_ask") + g("XLK", "bullish_ask") + g("QQQ", "bullish_ask")
    if tech > g("SMH", "bearish_ask") * 1.5 and tech >= 150_000 and "IWM" in signed and iwm < 150_000:
        return "TECH_LEAD", f"SMH/XLK/QQQ call buying ${tech:,.0f} with quiet IWM puts."
    return "MIXED", "No tag can be defended in one sentence."


PAIRS = [("IWM", "SPY"), ("QQQ", "SPY"), ("SMH", "QQQ"), ("XLK", "XLF"), ("XLE", "XLF"), ("DIA", "SPY"), ("VIXY", "SPY")]


def flow_cross(tape: List[Dict[str, Any]]) -> pd.DataFrame:
    by = {r["ticker"]: r for r in tape}
    signed = {t for t, r in by.items() if r.get("side_available")}
    out = []
    for a, b in PAIRS:
        if a not in signed or b not in signed:
            out.append({"pair": f"{a} / {b}", "lead": "NONE", "read": "Unsigned on one or both legs: no divergence read."})
            continue
        g = lambda t, k: float(by[t].get(k) or 0)
        lead, read = "NONE", "No divergence worth a sentence."
        if g(a, "bearish_ask") >= 150_000 and g(a, "bearish_ask") >= max(g(b, "bearish_ask"), 1) * 1.15:
            lead, read = f"{a} put buying", f"{a} put buying leads {b}. Veto the sleeve that inherits {a}."
        elif g(b, "bearish_ask") >= 150_000 and g(b, "bearish_ask") >= max(g(a, "bearish_ask"), 1) * 1.15:
            lead, read = f"{b} put buying", f"{b} put buying leads {a}: a {b}-side hedge, not a global short."
        elif g(a, "bullish_ask") >= 150_000 and g(a, "bullish_ask") >= max(g(b, "bullish_ask"), 1) * 1.15:
            lead, read = f"{a} call buying", f"{a} call buying leads {b}. Color only unless {a} is a prototype."
        elif g(a, "put_sell_sto") >= 150_000 and g(a, "put_sell_sto") >= max(g(b, "put_sell_sto"), 1) * 1.15:
            lead, read = f"{a} put selling", f"{a} put selling leads {b}: overwrite color on the {a} side."
        out.append({"pair": f"{a} / {b}", "lead": lead, "read": read})
    return pd.DataFrame(out)


def name_family(row, regime, proto) -> Tuple[str, str]:
    if row.get("refuse"):
        return "HARD_SKIP", "Refuse list. Flow cannot override."
    top_b, dte = row.get("top_bucket") or "", row.get("top_dte")
    if dte is not None and dte <= 7 and "URGENT" not in top_b and (row.get("prem_0_7") or 0) > (row.get("prem_8_45") or 0):
        return "IGNORE_0_7_LOTTERY", "Short-dated flow is not a 22-45 structure."
    if not row.get("side_available"):
        return "WATCH_UNSIGNED", "Trade side unavailable: flow can neither confirm nor veto."
    wings = sum(row.get(k) or 0 for k in ("bullish_ask", "bearish_ask", "put_sell_sto", "call_sell_sto"))
    multi = row.get("multi_leg_prem") or 0
    if multi > 0 and wings > 0 and multi >= 0.5 * wings and \
            abs((row.get("bullish_ask") or 0) - (row.get("bearish_ask") or 0)) < 0.25 * max(wings, 1):
        return "IC_OR_SIT", "Both wings printed at similar size in one expiry. Don't invent a direction."
    conflict = bool(proto and proto.get("side_available") and (proto.get("bearish_ask") or 0) >= 150_000
                    and (proto.get("bearish_ask") or 0) > (proto.get("bullish_ask") or 0))
    bias = row.get("bias")
    if regime in ("SMALLCAP_STRESS", "VOL_BID", "HEDGE_BID") and bias == "BULLISH_TAPE":
        return "SIT", f"Name tape is bullish but the index regime is {regime}."
    if conflict and bias == "BULLISH_TAPE":
        return "SIT_INHERIT", f"Prototype {proto['ticker']} is put-bid; inheritance vetoes the debit."
    if regime == "PIN_NOISE":
        return "WATCH", "Index tape is pin. Flow does not promote."
    if bias == "BULLISH_TAPE" and "BULLISH_ASK" in top_b:
        return "CONFIRM_BULL_CALL_DEBIT", "Call buying agrees with a bullish name tape. Still needs rank + IV + refuse check."
    if bias == "OVERWRITE_TAPE" or (bias == "BULLISH_TAPE" and "PUT_SELL_STO" in top_b):
        if regime in ("OVERWRITE", "MIXED", "TECH_LEAD"):
            return "CONFIRM_BULL_PUT_CREDIT", "Put selling in 8-45 is the bullish tell."
        return "SIT", f"Put selling on the name but the regime is {regime}."
    if bias == "BEARISH_TAPE" and "BEARISH_ASK" in top_b:
        return "SIT_OR_FLATTEN", "Put buying on the name. Sit on debits and short puts."
    if bias == "MIXED":
        return "IC_OR_SIT", "Both stories present."
    return "WATCH", "Heat without a clean story."


SLEEVES = {
    "OVERWRITE": [("Credit sleeve", "ON", "Permission if the name's neutral read holds"), ("Debit sleeve", "STUB", "A-setups only"),
                  ("0DTE sleeve", "OFF", "Unfed"), ("Dry powder", "HOLD", "Keep the 40-50% band")],
    "HEDGE_BID": [("Credit sleeve", "OFF", "No new short puts"), ("Debit sleeve", "STUB", "A only if the prototype agrees"),
                  ("0DTE sleeve", "OFF", "Unfed"), ("Dry powder", "HOLD", "Do not press size")],
    "TECH_LEAD": [("Credit sleeve", "STUB", "Overwrite only if the prototype is quiet"), ("Debit sleeve", "A-OK", "Already-A tech may keep size"),
                  ("0DTE sleeve", "OFF", "Unfed"), ("Dry powder", "HOLD", "Keep the 40-50% band")],
    "SMALLCAP_STRESS": [("Credit sleeve", "STUB", "Defined risk only"), ("Debit sleeve", "CUT", "One divergence vetoes the sleeve"),
                        ("0DTE sleeve", "OFF", "Unfed"), ("Dry powder", "HOLD", "Two divergences cut size globally")],
    "VOL_BID": [("Credit sleeve", "OFF", "Sit on short premium"), ("Debit sleeve", "STUB", "Don't size up into a variance bid"),
                ("0DTE sleeve", "OFF", "Unfed"), ("Dry powder", "HOLD", "Keep the 40-50% band")],
    "PIN_NOISE": [("Credit sleeve", "WATCH", "Tape may not change temperature"), ("Debit sleeve", "WATCH", "Names follow rank"),
                  ("0DTE sleeve", "OFF", "Don't narrate the weekly pin"), ("Dry powder", "HOLD", "Keep the 40-50% band")],
    "MIXED": [("Credit sleeve", "RANKS", "Follow IV rank, not the tape"), ("Debit sleeve", "RANKS", "Follow the composite"),
              ("0DTE sleeve", "OFF", "Unfed"), ("Dry powder", "HOLD", "Keep the 40-50% band")],
}


def load_oi_state() -> Dict[str, float]:
    try:
        raw = json.loads(OI_STATE.read_text())
        return {k: float(v) for k, v in (raw.get("oi") or {}).items() if v is not None}
    except Exception:
        return {}


def run_flow(index_syms: List[str], name_syms: List[str], refuse: set, spots: Dict[str, float],
             hvs: Dict[str, float], dollar_vol: Dict[str, float], source: str, key: Optional[str],
             strip_quotes: bool, cfg: Dict[str, Any], progress=None) -> Dict[str, Any]:
    today = date.today()
    oi_state = load_oi_state()
    all_oi: Dict[str, float] = {}
    lock = threading.Lock()

    def scan(sym):
        raw = fetch_chain(sym, cfg["dte_hi"], source, key, spots.get(sym) or 100.0, hvs.get(sym) or 0.25, strip_quotes)
        cons = [c for c in (extract_contract(r, today) for r in raw) if c]
        for c in cons:
            if not c["underlying"]:
                c["underlying"] = sym
        with lock:
            all_oi.update({c["occ"]: c["oi"] for c in cons if c["occ"] and c["oi"] is not None})
        spot = next((c["spot"] for c in cons if c["spot"]), None) or spots.get(sym)
        scored = [s for s in (score_contract(c, spot, cfg, oi_state) for c in cons) if s]
        both = {}
        for s in scored:
            k = (s["underlying"], s["expiration"])
            both.setdefault(k, set()).add(s["type"])
        for s in scored:
            s["multi_leg"] = both.get((s["underlying"], s["expiration"]), set()) >= {"call", "put"}
            s["bucket"] = _bucket(s, s["multi_leg"])
        scored.sort(key=lambda s: s["unusual_score"], reverse=True)
        roll = rollup(sym, scored, spot, dollar_vol.get(sym), sym in INDEX_SET)
        roll["refuse"] = sym in refuse
        return scored[:cfg["top_n"]], roll

    tape, names, contracts, errors = [], [], [], []
    syms = [(s, True) for s in index_syms] + [(s, False) for s in name_syms]
    with ThreadPoolExecutor(max_workers=1 if source == "demo" else 4) as ex:
        futs = {ex.submit(scan, s): (s, is_idx) for s, is_idx in syms}
        for i, f in enumerate(as_completed(futs), 1):
            s, is_idx = futs[f]
            try:
                keep, roll = f.result()
                contracts.extend(keep)
                (tape if is_idx else names).append(roll)
            except Exception as e:
                errors.append(f"{s}: {type(e).__name__}: {e}")
            if progress is not None:
                progress.progress(i / len(syms), text=f"Tape {i}/{len(syms)}")
    regime, sentence = flow_regime(tape)
    tape_by = {r["ticker"]: r for r in tape}
    for r in names:
        r["family"], r["family_why"] = name_family(r, regime, tape_by.get(r.get("prototype_etf")))
    if all_oi:
        try:
            atomic_write_json(OI_STATE, {"as_of": today.isoformat(), "oi": all_oi})
        except Exception as e:
            errors.append(f"OI state not saved: {e}")
    return {"regime": regime, "sentence": sentence, "tape": pd.DataFrame(tape), "names": pd.DataFrame(names),
            "contracts": pd.DataFrame(contracts).sort_values("unusual_score", ascending=False) if contracts else pd.DataFrame(),
            "cross": flow_cross(tape), "errors": errors, "side_available": any(r.get("side_available") for r in tape + names),
            "as_of": datetime.now().isoformat(timespec="seconds"), "oi_state_rows": len(oi_state)}


def sleeve_html(n: str, v: str, s: str) -> str:
    return (f"<div class='sleeve'><div class='sleeve-n'>{_esc(n)}</div><div class='sleeve-v'>{_esc(v)}</div>"
            f"<div class='sleeve-s'>{_esc(s)}</div></div>")


def render_flow(cfg, ab, spots, hvs, dvol) -> None:
    if cfg["source"] == "yahoo":
        warnbox("The flow tape needs option chains: choose Massive or Demo.")
        return
    ranked = ab["snap"]["composite"].dropna().sort_values(ascending=False) if ab else pd.Series(dtype=float)
    ranked = ranked[~ranked.index.isin(cfg["refuse"])]
    c1, c2 = st.columns([2, 3])
    idx = c1.multiselect("Index tape", INDEX_TAPE, default=INDEX_TAPE, key="flow_idx")
    if "flow_names" in st.session_state:
        st.session_state["flow_names"] = [t for t in st.session_state["flow_names"] if t in set(ranked.index)]
        names = c2.multiselect("Names after the tape", list(ranked.index), key="flow_names")
    else:
        names = c2.multiselect("Names after the tape", list(ranked.index), default=list(ranked.index[:10]), key="flow_names")
    with st.expander("Floors"):
        a, b, c, d = st.columns(4)
        fcfg = {"dte_lo": 0, "dte_hi": int(a.number_input("DTE to", 7, 90, 45, key="fl_dte")),
                "min_premium": b.number_input("Min premium, names", 0, 10_000_000, 50_000, step=10_000, key="fl_pn"),
                "min_premium_index": c.number_input("Min premium, index/vol", 0, 10_000_000, 150_000, step=10_000, key="fl_pi"),
                "min_premium_sector": d.number_input("Min premium, sector/metal", 0, 10_000_000, 75_000, step=5_000, key="fl_ps"),
                "min_volume": a.number_input("Min contract volume", 0, 100_000, 200, step=50, key="fl_v"),
                "min_oi": b.number_input("Min OI", 0, 100_000, 50, step=10, key="fl_oi"),
                "min_vol_oi": c.number_input("Min vol/OI, names", 0.0, 10.0, 0.5, step=0.05, key="fl_voi"),
                "min_vol_oi_index": d.number_input("Min vol/OI, index", 0.0, 10.0, 0.3, step=0.05, key="fl_voii"),
                "top_n": int(a.number_input("Contracts kept per symbol", 1, 50, 8, key="fl_top"))}
    if st.button("Scan the flow tape"):
        prog = st.progress(0.0, text="Tape")
        st.session_state["flow"] = run_flow(idx, names, cfg["refuse"], spots, hvs, dvol, cfg["source"], cfg["key"],
                                            cfg["strip"], fcfg, prog)
        prog.empty()
    res = st.session_state.get("flow")
    if not res:
        note("Index tape sizes the book; it does not pick a name. Flow may confirm, bump one notch, or force a sit.")
        return
    md(hero_html(res["regime"], REGIME_COLOR.get(res["regime"], C_ACCENT), f"Scanned {res['as_of']}", res["sentence"]))
    if not res["side_available"]:
        warnbox("Trade side is unavailable in this snapshot (Options Starter carries no quotes or trades). Premium is "
                "unsigned, so only the expiry mix, O/S and vol/OI are meaningful; regime and families stay neutral.")
    kpi_row([sleeve_html(n_, v, s) for n_, v, s in SLEEVES.get(res["regime"], SLEEVES["MIXED"])])
    sec("Index tape")
    money = {k: st.column_config.NumberColumn(format="dollar") for k in
             ("bullish_ask", "bearish_ask", "put_sell_sto", "call_sell_sto", "multi_leg_prem", "prem_0_7", "prem_8_45", "top_premium")}
    tcols = ["ticker", "side_available", "bias", "bullish_ask", "bearish_ask", "put_sell_sto", "call_sell_sto",
             "multi_leg_prem", "prem_0_7", "prem_8_45", "share_8_45", "urgent_n", "os_ratio", "top_contract", "top_bucket"]
    if len(res["tape"]):
        show_df(res["tape"][[c for c in tcols if c in res["tape"].columns]],
                column_config={**money, "share_8_45": st.column_config.NumberColumn(format="percent")})
    sec("Cross-section pairs")
    show_df(res["cross"])
    if len(res["names"]):
        sec("Names")
        ncols = ["ticker", "family", "family_why", "bias", "side_available", "prototype_etf", "bullish_ask", "bearish_ask",
                 "put_sell_sto", "call_sell_sto", "prem_0_7", "prem_8_45", "os_ratio"]
        show_df(res["names"][[c for c in ncols if c in res["names"].columns]], column_config=money)
    if len(res["contracts"]):
        sec("Flagged contracts")
        ccols = ["underlying", "occ", "type", "dte", "strike", "otm_pct", "premium_usd", "volume", "oi", "vol_oi", "side",
                 "bucket", "multi_leg", "oi_vs_saved", "unusual_score", "mark_src"]
        show_df(res["contracts"][[c for c in ccols if c in res["contracts"].columns]].head(80), height=360,
                column_config={"premium_usd": st.column_config.NumberColumn(format="dollar")})
    with st.expander("What each feature tells you"):
        show_df(pd.DataFrame(FLOW_LEGEND, columns=["feature", "definition", "tells you"]))
    note(f"OI state rows loaded from the previous run: {res['oi_state_rows']}. Snapshot OI is end-of-prior-session, "
         "so 'OI vs saved' grades the previous run's prints, not today's.")
    for e in res["errors"]:
        st.caption(e)
