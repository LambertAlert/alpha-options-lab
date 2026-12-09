"""Stocks > Filings & flows tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import zlib
from concurrent.futures import as_completed, ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    CACHE_DIR, PlanError, _latest, _n, atomic_write_json, disk_json, fetch_overview, fetch_short, flows_frame,
    kpi_html, kpi_row, massive_get_all, note, screen_metrics, sec, show_df, turnover_regime, volume_character,
    warnbox,
)


def fetch_news(tk: str, key: str, days: int = 14) -> Dict[str, Any]:
    rows = massive_get_all("/v2/reference/news", {"ticker": tk, "limit": 50, "order": "desc", "sort": "published_utc",
                                                  "published_utc.gte": (date.today() - timedelta(days=days)).isoformat()},
                           key, max_pages=1)
    pos = neg = neu = 0
    for r in rows:
        for ins in r.get("insights") or []:
            if (ins.get("ticker") or "").upper() == tk:
                s = (ins.get("sentiment") or "").lower()
                pos += s == "positive"
                neg += s == "negative"
                neu += s == "neutral"
    n = pos + neg + neu
    return {"news_n": len(rows), "news_net": (pos - neg) / n if n else None,
            "news_latest": rows[0].get("title") if rows else None}


def fetch_8k(tk: str, key: str, days: int = 45) -> Dict[str, Any]:
    rows = massive_get_all("/stocks/filings/8-K/vX/disclosures",
                           {"tickers": tk, "filing_date.gte": (date.today() - timedelta(days=days)).isoformat(),
                            "limit": 100}, key, max_pages=1)
    rows = _latest(rows, "filing_date")
    cats = [r.get("tertiary_category") for r in rows if r.get("tertiary_category")]
    earn = [r for r in rows if any(w in (r.get("tertiary_category") or "") for w in ("earning", "results", "guidance"))]
    return {"events_n": len(rows), "events": ", ".join(dict.fromkeys(cats))[:160] if cats else "",
            "last_event_date": rows[0].get("filing_date") if rows else None,
            "earnings_8k_date": earn[0].get("filing_date") if earn else None}


def insider_purchases(universe: set, key: str, days: int = 90, max_owner_checks: int = 150) -> pd.DataFrame:
    """Open-market purchases (Form 4, code P) in the window, split into routine vs
    opportunistic per Cohen, Malloy & Pomorski: routine = the insider also traded in
    the same calendar month in each of the three prior years."""
    since = (date.today() - timedelta(days=days)).isoformat()
    rows = massive_get_all("/stocks/filings/vX/form-4", {"transaction_code": "P", "filing_date.gte": since,
                                                         "limit": 1000, "sort": "filing_date.desc"}, key, max_pages=15)
    recs = []
    for r in rows:
        tks = [t for t in (r.get("tickers") or []) if t in universe]
        if not tks or r.get("security_type", "non_derivative") != "non_derivative":
            continue
        recs.append({"ticker": tks[0], "owner": r.get("owner_name"), "owner_cik": r.get("owner_cik"),
                     "date": r.get("transaction_date") or r.get("filing_date"),
                     "value": _n(r.get("transaction_value"), _n(r.get("transaction_shares")) * _n(r.get("transaction_price_per_share"))),
                     "officer": bool(r.get("is_officer")), "director": bool(r.get("is_director")),
                     "plan_10b5_1": bool(r.get("aff_10b5_one"))})
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    df["routine"] = False
    pairs = df.drop_duplicates(["ticker", "owner"]).head(max_owner_checks)
    for p in pairs.itertuples():
        params = {"tickers": p.ticker, "filing_date.gte": (date.today() - timedelta(days=4 * 366)).isoformat(),
                  "limit": 1000}
        if p.owner_cik:
            params["owner_cik"] = p.owner_cik
        try:
            hist = massive_get_all("/stocks/filings/vX/form-4", params, key, max_pages=2)
        except Exception:
            continue
        if not p.owner_cik:
            hist = [h for h in hist if h.get("owner_name") == p.owner]
        traded = {(int(str(h.get("transaction_date") or h.get("filing_date"))[:4]),
                   int(str(h.get("transaction_date") or h.get("filing_date"))[5:7]))
                  for h in hist if (h.get("transaction_date") or h.get("filing_date"))}
        for i in df.index[(df["ticker"] == p.ticker) & (df["owner"] == p.owner)]:
            y, m = int(str(df.at[i, "date"])[:4]), int(str(df.at[i, "date"])[5:7])
            df.at[i, "routine"] = all((y - k, m) in traded for k in (1, 2, 3))
    return df


def demo_flows(tickers: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(zlib.crc32(f"flows{date.today()}".encode()))
    rows = []
    for t in tickers:
        dtc = float(rng.lognormal(0.6, 0.7))
        rows.append({"ticker": t, "short_interest": int(rng.uniform(1e6, 4e7)), "days_to_cover": dtc,
                     "si_change": float(rng.normal(0, 0.12)), "short_vol_ratio_5d": float(rng.uniform(0.3, 0.6)),
                     "short_vol_ratio_20d": float(rng.uniform(0.35, 0.55)), "shares_out": float(rng.uniform(5e7, 2e9)),
                     "market_cap": float(rng.uniform(1e9, 5e11)), "sic": "DEMO", "news_n": int(rng.integers(0, 30)),
                     "news_net": float(rng.uniform(-0.6, 0.8)), "events_n": int(rng.integers(0, 4)),
                     "events": rng.choice(["", "ceo_departure", "guidance_issuance_or_update", "material_agreement"]),
                     "earnings_8k_date": None})
    ins = []
    for t in rng.choice(tickers, size=max(1, len(tickers) // 12), replace=False):
        for _ in range(int(rng.integers(1, 3))):
            ins.append({"ticker": t, "owner": f"Insider {rng.integers(1, 99)}", "owner_cik": None,
                        "date": (date.today() - timedelta(days=int(rng.integers(1, 80)))).isoformat(),
                        "value": float(rng.uniform(5e4, 2e6)), "officer": bool(rng.random() < 0.5),
                        "director": bool(rng.random() < 0.6), "plan_10b5_1": False, "routine": bool(rng.random() < 0.3)})
    return pd.DataFrame(rows).set_index("ticker"), pd.DataFrame(ins)


def load_flows(tickers: List[str], source: str, key: Optional[str], parts: Tuple[str, ...], progress=None) -> Dict[str, Any]:
    if source == "demo":
        f, ins = demo_flows(tickers)
        return {"table": f, "insiders": ins, "errors": [], "as_of": datetime.now().isoformat(timespec="seconds")}
    if source != "massive" or not key:
        raise PlanError("Filings and flows need a Massive key.")
    errors: List[str] = []
    cache_path = CACHE_DIR / f"flows_{date.today().isoformat()}.json"
    cache = disk_json(cache_path, {}) or {}

    def one(t):
        rec = dict(cache.get(t, {}))
        for part, fn in (("short", fetch_short), ("overview", fetch_overview), ("news", fetch_news), ("8k", fetch_8k)):
            if part in parts and f"_{part}" not in rec:
                try:
                    rec.update(fn(t, key))
                    rec[f"_{part}"] = True
                except Exception as e:
                    errors.append(f"{t} {part}: {type(e).__name__}")
        return t, rec

    out = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(one, t) for t in tickers]
        for i, f in enumerate(as_completed(futs), 1):
            t, rec = f.result()
            out[t] = rec
            if progress is not None:
                progress.progress(i / len(tickers), text=f"Filings and flows {i}/{len(tickers)}")
    cache.update(out)
    try:
        atomic_write_json(cache_path, cache)
    except Exception:
        pass
    ins = pd.DataFrame()
    if "insiders" in parts:
        try:
            ins = insider_purchases(set(tickers), key)
        except Exception as e:
            errors.append(f"Form 4: {type(e).__name__}: {e}")
    table = pd.DataFrame({t: {k: v for k, v in r.items() if not k.startswith("_")} for t, r in out.items()}).T
    return {"table": table, "insiders": ins, "errors": errors[:30], "as_of": datetime.now().isoformat(timespec="seconds")}


def render_flows(cfg, uni, ab, bars) -> None:
    src = cfg["source"]
    if src not in ("massive", "demo"):
        warnbox("Filings and flows come from Massive. Choose Massive (or Demo).")
        return
    if ab is None:
        warnbox("Load a universe first.")
        return
    snap = ab["snap"]
    scr = st.session_state.get("screener_names") or []
    c = st.columns([1.4, 1, 3])
    pick = c[0].radio("Names", ["screener", "top", "universe"], key="fl_src",
                      format_func={"screener": f"Screener results ({len(scr)})", "top": "Top composite",
                                   "universe": f"Whole universe ({len(snap)})"}.get)
    n_top = c[1].number_input("Top N", 10, 500, 60, 10, key="fl_n", disabled=pick != "top")
    parts = c[2].multiselect("Datasets", ["short", "overview", "news", "8k", "insiders"],
                             default=["short", "overview", "insiders", "8k", "news"], key="fl_parts",
                             format_func={"short": "Short interest and short volume", "overview": "Shares outstanding, sector",
                                          "news": "News sentiment (14d)", "8k": "8-K events (45d)",
                                          "insiders": "Insider purchases (Form 4, 90d)"}.get)
    if pick == "screener":
        names = [t for t in scr if t in snap.index]
    elif pick == "top":
        names = list(snap["composite"].dropna().sort_values(ascending=False).index[:int(n_top)])
    else:
        names = list(snap.index)
    if st.button(f"Load filings and flows for {len(names)} names", key="fl_go"):
        prog = st.progress(0.0, text="Filings and flows")
        try:
            st.session_state["flows_res"] = load_flows(names, src, cfg["key"], tuple(parts), prog)
        except Exception as e:
            warnbox(f"{type(e).__name__}: {e}")
        prog.empty()
    t = flows_frame()
    if t is None or t.empty:
        note("Short interest, short volume, float data, insider filings, 8-K events and news are included in every Massive "
             "Stocks plan. Results are cached to disk for the day; the Screener can filter on them once loaded.")
        return
    fr = st.session_state["flows_res"]
    m = screen_metrics(ab["P"])
    t = t.join(m[["ret_1m"]], how="left")
    vc = volume_character(ab["P"])
    t = t.join(vc[["adv20_shares"]], how="left")
    if "shares_out" in t:
        t["turnover"] = pd.to_numeric(t["adv20_shares"], errors="coerce") / pd.to_numeric(t["shares_out"], errors="coerce")
    t["turnover_regime"] = turnover_regime(t)
    ins = fr.get("insiders")
    kpi_row([
        kpi_html("Names loaded", len(t), f"as of {fr['as_of']}"),
        kpi_html("Opportunistic insider buys", int(t.get("opp_buys", pd.Series(dtype=float)).fillna(0).gt(0).sum()),
                 "names with a non-routine open-market purchase in 90 days", "good"),
        kpi_html("Days to cover >= 5", int(pd.to_numeric(t.get("days_to_cover"), errors="coerce").ge(5).sum())
                 if "days_to_cover" in t else 0, "crowded shorts: veto longs or treat as squeeze setups", "warn"),
        kpi_html("Short-volume ratio > 50% (5d)", int(pd.to_numeric(t.get("short_vol_ratio_5d"), errors="coerce").gt(0.5).sum())
                 if "short_vol_ratio_5d" in t else 0, "off-exchange short share of volume"),
        kpi_html("8-K events (45d)", int(pd.to_numeric(t.get("events_n"), errors="coerce").fillna(0).gt(0).sum())
                 if "events_n" in t else 0, "names with a tagged material event"),
    ])
    cols = ["opp_buys", "opp_buy_value", "routine_buys", "last_opp_buy", "days_to_cover", "si_change", "short_vol_ratio_5d",
            "short_vol_ratio_20d", "turnover", "turnover_regime", "ret_1m", "market_cap", "sic", "news_n", "news_net",
            "events_n", "events", "earnings_8k_date"]
    view = t[[c_ for c_ in cols if c_ in t.columns]].reset_index().rename(columns={"index": "ticker"})
    P_ = st.column_config.NumberColumn
    show_df(view.sort_values(["opp_buys", "days_to_cover"] if "opp_buys" in view else view.columns[:1].tolist(),
                             ascending=False), height=440, column_config={
        "opp_buy_value": P_("opp $", format="dollar"), "days_to_cover": P_(format="%.1f"), "si_change": P_("SI chg", format="percent"),
        "short_vol_ratio_5d": P_("short vol 5d", format="percent"), "short_vol_ratio_20d": P_("short vol 20d", format="percent"),
        "turnover": P_("turnover/day", format="percent"), "ret_1m": P_("1m %", format="%+.1f"),
        "market_cap": P_(format="dollar"), "news_net": P_("news net", format="%+.2f")})
    if ins is not None and len(ins):
        sec("Insider open-market purchases (90 days)")
        iv = ins.copy()
        iv["type"] = np.where(iv["routine"], "routine", np.where(iv["plan_10b5_1"], "10b5-1 plan", "OPPORTUNISTIC"))
        show_df(iv.sort_values(["type", "date"], ascending=[True, False])[
            ["ticker", "date", "owner", "officer", "director", "value", "type"]], height=300,
            column_config={"value": P_(format="dollar")})
    for e in fr.get("errors", [])[:8]:
        st.caption(e)
    note("Cohen, Malloy and Pomorski: opportunistic insiders (no same-month trading pattern in the prior three years) carried "
         "all the predictive power; routine traders' returns were about zero. Hong et al.: days to cover predicts poor "
         "returns better than short interest alone. Turnover regime follows Medhat and Schmeling: last month's winners keep "
         "going in high-turnover names and mean-revert in low-turnover names.")
