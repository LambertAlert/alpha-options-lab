"""Stocks > Quality tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import time
import zlib
from datetime import date
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    CACHE_DIR, _n, atomic_write_json, disk_json, kpi_html, kpi_row, note, pct, sec_get, show_df, warnbox,
)


# ---- quality from SEC XBRL frames (optional, free, outside Massive) --------

SEC_CONCEPTS = {
    "ni": [("NetIncomeLoss", "USD", "dur")],
    "cfo": [("NetCashProvidedByUsedInOperatingActivities", "USD", "dur")],
    "rev": [("Revenues", "USD", "dur"), ("RevenueFromContractWithCustomerExcludingAssessedTax", "USD", "dur")],
    "gp": [("GrossProfit", "USD", "dur")],
    "cogs": [("CostOfRevenue", "USD", "dur"), ("CostOfGoodsAndServicesSold", "USD", "dur")],
    "assets": [("Assets", "USD", "inst")],
    "ltd": [("LongTermDebtNoncurrent", "USD", "inst"), ("LongTermDebt", "USD", "inst")],
    "ca": [("AssetsCurrent", "USD", "inst")],
    "cl": [("LiabilitiesCurrent", "USD", "inst")],
    "shares": [("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", "dur")],
}


def sec_frame(concept: str, unit: str, kind: str, year: int, ua: str) -> pd.Series:
    period = f"CY{year}Q4I" if kind == "inst" else f"CY{year}"
    js = sec_get(f"https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/{unit}/{period}.json", ua)
    rows = js.get("data") or []
    return pd.Series({int(r["cik"]): float(r["val"]) for r in rows if r.get("val") is not None})


def sec_quality(tickers: List[str], ua: str, progress=None) -> pd.DataFrame:
    """Gross profitability (Novy-Marx), Piotroski F-score and accruals from SEC frames:
    about two dozen requests cover every filer."""
    y = date.today().year - (1 if date.today().month > 4 else 2)
    cache_path = CACHE_DIR / f"sec_quality_{y}.json"
    cached = disk_json(cache_path)
    if cached:
        df = pd.DataFrame(cached).T
    else:
        tmap = sec_get("https://www.sec.gov/files/company_tickers.json", ua)
        t2c = {v["ticker"].upper(): int(v["cik_str"]) for v in tmap.values()}
        data: Dict[str, Dict[int, pd.Series]] = {}
        jobs = [(name, yr) for name in SEC_CONCEPTS for yr in (y, y - 1)]
        for i, (name, yr) in enumerate(jobs, 1):
            s = pd.Series(dtype=float)
            for concept, unit, kind in SEC_CONCEPTS[name]:
                try:
                    part = sec_frame(concept, unit, kind, yr, ua)
                except Exception:
                    continue
                s = s.combine_first(part)
                time.sleep(0.12)                       # SEC asks for <= 10 requests/second
            data.setdefault(name, {})[yr] = s
            if progress is not None:
                progress.progress(i / len(jobs), text=f"SEC frames {i}/{len(jobs)}")
        rows = {}
        for t, cik in t2c.items():
            g = lambda n_, yr: _n(data.get(n_, {}).get(yr, pd.Series(dtype=float)).get(cik), np.nan)
            rows[t] = {f"{n_}_{tag}": g(n_, yr) for n_ in SEC_CONCEPTS for tag, yr in (("t", y), ("p", y - 1))}
        df = pd.DataFrame(rows).T
        try:
            atomic_write_json(cache_path, df.where(df.notna(), None).to_dict(orient="index"))
        except Exception:
            pass
    df = df.reindex([t for t in tickers]).astype(float)
    gp_t = df["gp_t"].fillna(df["rev_t"] - df["cogs_t"])
    gp_p = df["gp_p"].fillna(df["rev_p"] - df["cogs_p"])
    a_t, a_p = df["assets_t"], df["assets_p"]
    roa_t, roa_p = df["ni_t"] / a_t, df["ni_p"] / a_p
    sig = pd.DataFrame(index=df.index)
    sig["roa_pos"] = roa_t > 0
    sig["cfo_pos"] = df["cfo_t"] > 0
    sig["roa_up"] = roa_t > roa_p
    sig["accrual"] = df["cfo_t"] > df["ni_t"]
    sig["lev_down"] = (df["ltd_t"] / a_t) < (df["ltd_p"] / a_p)
    sig["liq_up"] = (df["ca_t"] / df["cl_t"]) > (df["ca_p"] / df["cl_p"])
    sig["no_dilution"] = df["shares_t"] <= df["shares_p"]
    sig["margin_up"] = (gp_t / df["rev_t"]) > (gp_p / df["rev_p"])
    sig["turnover_up"] = (df["rev_t"] / a_t) > (df["rev_p"] / a_p)
    avail = pd.DataFrame({c: s.notna() for c, s in {
        "roa_pos": roa_t, "cfo_pos": df["cfo_t"], "roa_up": roa_p, "accrual": df["cfo_t"] + df["ni_t"],
        "lev_down": df["ltd_t"] + df["ltd_p"], "liq_up": df["ca_t"] + df["cl_t"] + df["ca_p"] + df["cl_p"], "no_dilution": df["shares_t"] + df["shares_p"],
        "margin_up": gp_t + gp_p + df["rev_p"], "turnover_up": df["rev_t"] + df["rev_p"] + a_p}.items()})
    out = pd.DataFrame(index=df.index)
    out["f_score"] = (sig & avail).sum(axis=1)
    out["f_signals"] = avail.sum(axis=1)
    out["gross_prof"] = gp_t / a_t
    out["accruals"] = (df["ni_t"] - df["cfo_t"]) / a_t
    out["roa"] = roa_t
    out["fiscal_year"] = y
    return out


def demo_quality(tickers: List[str]) -> pd.DataFrame:
    rng = np.random.default_rng(zlib.crc32(b"quality"))
    return pd.DataFrame({"f_score": rng.integers(2, 10, len(tickers)), "f_signals": 9,
                         "gross_prof": rng.uniform(-0.05, 0.6, len(tickers)), "accruals": rng.normal(-0.03, 0.06, len(tickers)),
                         "roa": rng.normal(0.05, 0.08, len(tickers)), "fiscal_year": date.today().year - 1}, index=tickers)


def render_quality(cfg, uni) -> None:
    src = cfg["source"]
    names = list(uni["ticker"])
    if src == "demo":
        q = demo_quality(names)
        st.session_state["quality_res"] = q
    elif not cfg.get("sec_ua"):
        note("Financial statements are not in Massive Starter (they are a $29 expansion). This tab instead reads the SEC's "
             "free XBRL 'frames' API, about two dozen requests for every filer. Enter a name and email under "
             "'Optional outside data' in the sidebar; the SEC asks every client to identify itself.")
        return
    else:
        if st.button("Load SEC fundamentals", key="q_go"):
            prog = st.progress(0.0, text="SEC")
            try:
                st.session_state["quality_res"] = sec_quality(names, cfg["sec_ua"], prog)
            except Exception as e:
                warnbox(f"{type(e).__name__}: {e}")
            prog.empty()
    q = st.session_state.get("quality_res")
    if q is None or q.empty:
        return
    got = q["f_signals"].fillna(0) >= 6
    kpi_row([kpi_html("Names with data", int(got.sum()), f"of {len(q)}; fiscal year {int(q['fiscal_year'].iloc[0])}"),
             kpi_html("F-score 8-9", int((q["f_score"] >= 8).sum()), "strong across the nine signals", "good"),
             kpi_html("F-score 0-2", int((q["f_score"] <= 2).sum()), "weak fundamentals", "bad"),
             kpi_html("Median gross profitability", pct(q["gross_prof"].median()), "gross profit / assets")])
    view = q.reset_index().rename(columns={"index": "ticker"})
    show_df(view.sort_values(["f_score", "gross_prof"], ascending=False), height=420, column_config={
        "gross_prof": st.column_config.NumberColumn("GP / assets", format="percent"),
        "accruals": st.column_config.NumberColumn("accruals / assets", format="%+.3f"),
        "roa": st.column_config.NumberColumn("ROA", format="percent")})
    note("Novy-Marx: gross profits-to-assets predicts returns about as well as book-to-market and improves value strategies. "
         "Piotroski's F-score sums nine accounting signals; it worked in his 1976-1996 sample but has weakened since "
         "publication, so treat it as a filter to calibrate. Calendar-year frames approximate fiscal years.")
