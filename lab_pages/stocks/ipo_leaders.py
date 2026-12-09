"""Stocks > IPO leaders tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
import re
import time
import zlib
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    CACHE_DIR, C_BG, C_MUTED, C_RED, C_TEXT, IPO_IBD_DEFAULT, IPO_LOCKUP_DAYS, IPO_QUIET_DAYS, IPO_YEARS, NC_A, NC_B,
    NC_YEXT, RSX_LEAD, UNIVERSE_DAYS, _alt, _clean_ticker, _esc, _n, _nc_lines, _nc_xscale, atomic_write_json,
    disk_json, get_bars, ipo_demo, ipo_endpoint, kpi_html, kpi_row, last_completed_session, md, memo, note, pct, sec,
    sec_get, show_chart, show_df, warnbox,
)


IPO_BASE_LOOK, IPO_BASE_MIN, IPO_BASE_MAX_DEPTH, IPO_VOL_MULT = 25, 7, 0.50, 1.4


IPO_BASE_MAX_LEN, IPO_ZONE_DAYS = 65, 20


def _has_date(x) -> bool:
    try:
        return x is not None and bool(pd.notna(x))
    except (TypeError, ValueError):
        return False


def ipo_from_first_bar(bars: Dict[str, pd.DataFrame], years: int = IPO_YEARS, pad: int = 30) -> pd.DataFrame:
    """Names whose first bar comes well after the window's start: listed inside the loaded history."""
    firsts = pd.Series({t: df.index[0] for t, df in bars.items() if len(df)})
    if len(firsts) < 20:
        return pd.DataFrame(columns=["ticker", "list_date", "source"])
    w0 = firsts.quantile(0.05)
    cut = pd.Timestamp(last_completed_session()) - pd.Timedelta(days=int(365.25 * years))
    new = firsts[(firsts > w0 + pd.Timedelta(days=pad)) & (firsts >= cut)]
    return pd.DataFrame({"ticker": new.index, "list_date": new.to_numpy(), "source": "first bar in the data"})


def ipo_base(d: pd.DataFrame, look: int = IPO_BASE_LOOK, min_len: int = IPO_BASE_MIN, max_depth: float = IPO_BASE_MAX_DEPTH,
             vol_mult: float = IPO_VOL_MULT) -> Dict[str, Any]:
    """The first base after the debut (IBD rules): the high of the first `look` sessions is the pivot; the base runs until
    the first close above it. Valid with `min_len` to IPO_BASE_MAX_LEN sessions and a correction of at most `max_depth`.
    The buy zone (up to 5% over the pivot) lasts IPO_ZONE_DAYS sessions after the breakout."""
    d = d.dropna(subset=["close"])
    n = len(d)
    out = {"status": "TOO NEW", "pivot": np.nan, "base_lo": np.nan, "depth": np.nan, "base_len": np.nan, "hi_date": None,
           "brk_date": None, "brk_vol_ok": None, "vs_pivot": np.nan, "since_brk": np.nan}
    if n < 10:
        return out
    h, l, c, v = (d[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    k = min(look, n)
    hi = int(np.argmax(h[:k]))
    pivot = float(h[hi])
    above = np.where(c[hi + 1:] > pivot)[0]
    j = hi + 1 + int(above[0]) if len(above) else None
    end = j if j is not None else n
    lo = float(np.min(l[hi:end])) if end > hi else float(l[hi])
    depth = 1 - lo / pivot
    blen = (j if j is not None else n - 1) - hi
    out.update({"pivot": pivot, "base_lo": lo, "depth": depth, "base_len": blen, "hi_date": d.index[hi],
                "vs_pivot": c[-1] / pivot - 1})
    if j is None:
        out["status"] = ("FORMING" if blen < min_len else "TOO DEEP" if depth > max_depth else
                         "IN BASE" if blen <= IPO_BASE_MAX_LEN else "BELOW DEBUT HIGH")
        return out
    prior = v[max(0, j - 50):j]
    vol_ok = bool(len(prior) and v[j] >= vol_mult * float(np.mean(prior)))
    out.update({"brk_date": d.index[j], "brk_vol_ok": vol_ok, "since_brk": int(n - 1 - j)})
    if blen < min_len or depth > max_depth or blen > IPO_BASE_MAX_LEN:
        out["status"] = "NO VALID BASE"
    elif c[-1] < pivot * 0.92:
        out["status"] = "FAILED BREAKOUT"
    elif c[-1] <= pivot * 1.05:
        out["status"] = "BREAKOUT (buy zone)" if out["since_brk"] <= IPO_ZONE_DAYS else "BACK AT PIVOT"
    else:
        out["status"] = "EXTENDED"
    return out


def ipo_table(ipos: pd.DataFrame, bars: Dict[str, pd.DataFrame], spy: pd.Series, uni_close: Optional[pd.DataFrame],
              growth: Optional[pd.DataFrame] = None, names: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    today = pd.Timestamp(last_completed_session())
    r21 = r63 = None
    if uni_close is not None and len(uni_close) > 70:
        r21 = (uni_close.iloc[-1] / uni_close.iloc[-22] - 1).dropna()
        r63 = (uni_close.iloc[-1] / uni_close.iloc[-64] - 1).dropna()
    pct = lambda dist, x: float((dist < x).mean() * 98 + 1) if dist is not None and len(dist) and np.isfinite(x) else np.nan
    rows = []
    for r in ipos.itertuples():
        df = bars.get(r.ticker)
        if df is None or df.empty:
            continue
        ld = pd.Timestamp(r.list_date) if pd.notna(r.list_date) else df.index[0]
        d = df[df.index >= ld - pd.Timedelta(days=3)].dropna(subset=["close"])
        if len(d) < 3:
            continue
        c = d["close"]
        n = len(d)
        first_open = float(d["open"].iloc[0])
        ipo_px = _n(getattr(r, "ipo_price", np.nan), np.nan)
        sp = spy.reindex(d.index).ffill()
        ex = (c.iloc[-1] / c.iloc[0]) / (sp.iloc[-1] / sp.iloc[0]) - 1 if sp.notna().all() else np.nan
        b = ipo_base(d)
        hv = float(np.log(c).diff().iloc[-20:].std() * math.sqrt(252)) if n >= 21 else np.nan
        rng20 = float(d["high"].iloc[-20:].max() / d["low"].iloc[-20:].min() - 1) if n >= 20 else np.nan
        x21 = c.iloc[-1] / c.iloc[-22] - 1 if n > 22 else np.nan
        x63 = c.iloc[-1] / c.iloc[-64] - 1 if n > 64 else np.nan
        lock = ld + pd.Timedelta(days=IPO_LOCKUP_DAYS)
        rows.append({"ticker": r.ticker, "name": (names or {}).get(r.ticker) or getattr(r, "issuer", "") or "",
                     "list_date": ld, "sessions": n, "months": (today - ld).days / 30.44,
                     "ipo_price": ipo_px if np.isfinite(ipo_px) else first_open,
                     "ipo_px_src": "final issue price" if np.isfinite(ipo_px) else "first open",
                     "close": float(c.iloc[-1]), "vs_ipo": float(c.iloc[-1] / (ipo_px if np.isfinite(ipo_px) else first_open) - 1),
                     "from_high": float(c.iloc[-1] / d["high"].max() - 1), "ex_spy": float(ex) if np.isfinite(ex) else np.nan,
                     "rs1m": pct(r21, x21), "rs3m": pct(r63, x63), "dv_m": float((c * d["volume"]).iloc[-20:].median() / 1e6),
                     "hv20": hv, "pinned": bool(np.isfinite(hv) and hv < 0.08 and np.isfinite(rng20) and rng20 < 0.04),
                     "lockup": lock, "to_lockup": int((lock - today).days), "quiet_end": ld + pd.Timedelta(days=IPO_QUIET_DAYS),
                     "offer_m": _n(getattr(r, "offer_m", np.nan), np.nan), "source": getattr(r, "source", ""),
                     **{f"b_{k}": v_ for k, v_ in b.items()}})
    T = pd.DataFrame(rows)
    if T.empty:
        return T
    T = T.set_index("ticker")
    if growth is not None and len(growth):
        T = T.join(growth, how="left")
    prt = lambda s: s.rank(pct=True) * 98 + 1
    parts = [prt(T["ex_spy"]), prt(T["rs3m"].fillna(T["rs1m"])), prt(T["from_high"])]
    for gcol in ("rev_g", "eps_g"):
        if gcol in T and T[gcol].notna().sum() >= 5:
            parts.append(prt(T[gcol]))
    T["score"] = pd.concat(parts, axis=1).mean(axis=1)
    T.loc[T["pinned"], "score"] = np.nan
    return T.sort_values("score", ascending=False)


def ipo_age_curve(T: pd.DataFrame, bars: Dict[str, pd.DataFrame], spy: pd.Series, max_months: int = 30) -> pd.DataFrame:
    """Median excess return over SPY by months since listing, across the IPOs loaded (survivors only)."""
    rows = []
    for t, r in T.iterrows():
        df = bars.get(t)
        if df is None:
            continue
        c = df["close"][df.index >= r["list_date"] - pd.Timedelta(days=3)].dropna()
        sp = spy.reindex(c.index).ffill()
        for m_ in range(1, max_months + 1):
            k = 21 * m_
            if len(c) > k and sp.notna().iloc[[0, k]].all():
                rows.append({"months": m_, "ex": float((c.iloc[k] / c.iloc[0]) / (sp.iloc[k] / sp.iloc[0]) - 1)})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    return d.groupby("months")["ex"].agg(median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75),
                                         n="size").reset_index()


def ipo_breakout_study(T: pd.DataFrame, bars: Dict[str, pd.DataFrame], spy: pd.Series) -> pd.DataFrame:
    """What valid IPO-base breakouts did next: excess over SPY 20 and 60 sessions after the breakout close."""
    rows = []
    for t, r in T.iterrows():
        bd = r.get("b_brk_date")
        if not _has_date(bd) or r.get("b_status") in ("NO VALID BASE",):
            continue
        df = bars.get(t)
        if df is None or bd not in df.index:
            continue
        c = df["close"]
        i = c.index.get_loc(bd)
        for h_ in (20, 60):
            if i + h_ < len(c):
                sp = spy.reindex(c.index).ffill()
                rows.append({"horizon": f"{h_} sessions", "volume": "volume confirmed" if r.get("b_brk_vol_ok") else "light volume",
                             "ex": float((c.iloc[i + h_] / c.iloc[i]) / (sp.iloc[i + h_] / sp.iloc[i]) - 1)})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    allv = d.assign(volume="all breakouts")
    d = pd.concat([allv, d], ignore_index=True)
    return (d.groupby(["horizon", "volume"])["ex"].agg(breakouts="size", mean="mean", median="median",
                                                        beat_spy=lambda x: float((x > 0).mean())).reset_index())


SEC_REV = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
           "RevenuesNetOfInterestExpense", "InterestAndDividendIncomeOperating"]


SEC_EPS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]


SEC_IFRS_REV = ["Revenue", "RevenueFromContractsWithCustomers"]


SEC_IFRS_EPS = ["DilutedEarningsLossPerShare", "BasicEarningsLossPerShare"]


def _sec_quarters(facts: Dict[str, Any], taxonomy: str, concepts: List[str], unit_pred) -> pd.Series:
    """Quarterly (3-month frame) values for the first concept that has them: index like 'CY2026Q2'."""
    tx = (facts.get("facts") or {}).get(taxonomy) or {}
    for cpt in concepts:
        units = (tx.get(cpt) or {}).get("units") or {}
        for u, vals in units.items():
            if not unit_pred(u):
                continue
            q = {}
            for x in vals:
                fr = str(x.get("frame") or "")
                if re.fullmatch(r"CY\d{4}Q\d", fr) and x.get("val") is not None:
                    q[fr] = float(x["val"])
            if len(q) >= 2:
                return pd.Series(q).sort_index()
    return pd.Series(dtype=float)


def _yoy(q: pd.Series) -> Tuple[float, float, str]:
    """Latest quarter's growth over the same quarter a year earlier, the quarter before's, and the latest frame."""
    if q.empty:
        return np.nan, np.nan, ""
    def g(fr):
        y, k = int(fr[2:6]), fr[6:]
        prev = f"CY{y - 1}{k}"
        if prev not in q or fr not in q:
            return np.nan
        a, b = q[fr], q[prev]
        return (a - b) / abs(b) if b else np.nan
    frames = list(q.index)
    last = frames[-1]
    return g(last), (g(frames[-2]) if len(frames) >= 2 else np.nan), last


def sec_growth(tickers: List[str], ua: str, progress=None) -> pd.DataFrame:
    """Latest-quarter sales and EPS growth (year over year) and the quarter before, from SEC company facts; cached a day."""
    path = CACHE_DIR / f"sec_growth_{date.today().isoformat()}.json"
    cache = disk_json(path, {}) or {}
    need = [t for t in tickers if t not in cache]
    if need:
        tmap = sec_get("https://www.sec.gov/files/company_tickers.json", ua)
        t2c = {v["ticker"].upper().replace("-", "."): int(v["cik_str"]) for v in tmap.values()}
        for i, t in enumerate(need, 1):
            row = {}
            cik = t2c.get(t) or t2c.get(t.replace(".", "-"))
            if cik:
                try:
                    facts = sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", ua)
                    rev = _sec_quarters(facts, "us-gaap", SEC_REV, lambda u: u == "USD")
                    eps = _sec_quarters(facts, "us-gaap", SEC_EPS, lambda u: u.startswith("USD/"))
                    if rev.empty:
                        rev = _sec_quarters(facts, "ifrs-full", SEC_IFRS_REV, lambda u: len(u) == 3)
                    if eps.empty:
                        eps = _sec_quarters(facts, "ifrs-full", SEC_IFRS_EPS, lambda u: "/" in u)
                    rg, rg0, rq = _yoy(rev)
                    eg, eg0, eq = _yoy(eps)
                    row = {"rev_g": rg, "rev_g_prev": rg0, "eps_g": eg, "eps_g_prev": eg0, "fin_q": rq or eq,
                           "eps_last": float(eps.iloc[-1]) if len(eps) else np.nan}
                except Exception:
                    row = {}
                time.sleep(0.12)                       # SEC asks for <= 10 requests/second
            cache[t] = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}
            if progress is not None:
                progress.progress(i / len(need), text=f"SEC company facts {i}/{len(need)}")
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, cache)
        except Exception:
            pass
    df = pd.DataFrame({t: cache.get(t, {}) for t in tickers}).T
    for c in ("rev_g", "rev_g_prev", "eps_g", "eps_g_prev", "eps_last"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    df["fin_q"] = df["fin_q"].fillna("") if "fin_q" in df else ""
    df["accel"] = (df["rev_g"] > df["rev_g_prev"]) & (df["rev_g"] > 0)
    return df


def demo_growth(tickers: List[str]) -> pd.DataFrame:
    rng = np.random.default_rng(zlib.crc32(b"ipo-growth"))
    n = len(tickers)
    rg = rng.normal(0.35, 0.35, n)
    df = pd.DataFrame({"rev_g": rg, "rev_g_prev": rg - rng.normal(0.03, 0.12, n), "eps_g": rng.normal(0.4, 0.9, n),
                       "eps_g_prev": rng.normal(0.3, 0.9, n), "fin_q": "CY2026Q2", "eps_last": rng.normal(0.2, 0.5, n)},
                      index=tickers)
    df["accel"] = (df["rev_g"] > df["rev_g_prev"]) & (df["rev_g"] > 0)
    return df


IPO_GROUP = {"BREAKOUT (buy zone)": "buy zone", "IN BASE": "in base", "FORMING": "in base", "EXTENDED": "extended"}


IPO_GROUP_COLOR = {"buy zone": "#5b8dee", "in base": "#c97d1e", "extended": "#199e70", "other": "#3a3a4a"}


IPO_SHOW = {"all": "Every IPO that passes the liquidity gate", "setup": "In an IPO base or in the buy zone",
            "leaders": "Leaders (score 70+)", "lockup": "Lockup in the next 30 days", "growth": "Sales growth 25%+ (needs SEC data)"}


IPO_GUIDE = """
#### What this tab does
IBD's IPO Leaders page lists new issues that have traded for less than three years, with strong recent sales and
earnings growth and sponsorship from top-rated mutual funds. This tab builds the same cohort from your data and adds what
the newspaper page can't: where each name sits in its first base, when its lockup ends, and how the cohort has actually
done.

**Where the list comes from.** Massive's IPO list (listing date and final issue price) when your plan includes it; names
in your universe whose first daily bar falls inside the loaded history; and the tickers typed in the box (prefilled with
the names on IBD's page). Shell companies (SPACs) and warrants are dropped. Sales and EPS growth come from SEC company
facts: the latest quarter against the same quarter a year earlier, and the quarter before (acceleration). Fund
sponsorship needs 13F holdings data, which isn't wired in, so that part of IBD's screen is missing.

**The IPO base** (IBD's rules): it starts within about 25 sessions of the debut, usually corrects less than 20% (up to 50%
in rough markets), usually lasts under five weeks and can be as short as seven sessions. The buy point is the base's high,
on a volume pickup; the buy zone runs to 5% above it. Statuses: *forming* (under seven sessions since the high), *in base*,
*breakout (buy zone)* (within 20 sessions of the breakout and within 5% of the pivot), *extended*, *back at pivot*, *failed
breakout* (8% under the pivot), *no valid base* (it broke out too fast or the base was too deep or too long), *below debut
high* (never got back above its first-month high).

**Calendar risk.** Insider lockups usually end 180 days after the IPO. Field & Hanka (2001) measured a -1.5% three-day
abnormal return around expiry and a lasting 40% jump in volume, larger for venture-backed companies. Treat the week of a
lockup like earnings: size down or wait. The analysts' quiet period ends about 25 days after the IPO, when the underwriters'
analysts start coverage.

**Pinned.** 20-day volatility under 8% and a 20-day range under 4%: the chart looks pinned to a price, usually a pending
takeover (IBD's page notes two this week: Accelerant to Thoma Bravo, Bowhead to American Family). Pinned names get no
score.

**Score.** The average rank inside the IPO cohort of: return since the IPO against SPY, 3-month RS against your whole
universe, distance from the post-IPO high, and sales and EPS growth once SEC data is loaded.

**Base rate.** IPOs as a group have lagged similar stocks for years after listing (Ritter 1991; Loughran & Ritter 1995),
so a new issue needs to earn its place. The cohort charts at the bottom show how the IPOs loaded here have done by age and
what their IPO-base breakouts did next; only survivors are loaded, so both read better than reality.

#### Sources
IBD, IPO Leaders (weekly page) and *How To Find The First Buy Point In IPO Stocks* · William O'Neil, *How to Make Money in
Stocks* · [Field & Hanka (2001), The Expiration of IPO Share Lockups, *Journal of Finance*](https://ideas.repec.org/a/bla/jfinan/v56y2001i2p471-500.html) ·
Ritter (1991), The Long-Run Performance of Initial Public Offerings, *Journal of Finance* · Loughran & Ritter (1995), The New
Issues Puzzle, *Journal of Finance* · Bradley, Jordan & Ritter (2003), The Quiet Period Goes Out with a Bang, *Journal of
Finance* · Massive reference data: /vX/reference/ipos
"""


def render_ipos(cfg, uni: pd.DataFrame, ab, bars: Dict[str, pd.DataFrame], bench_bars: Dict[str, pd.DataFrame]) -> None:
    if "SPY" not in bench_bars:
        warnbox("IPO leaders needs SPY.")
        return
    spy = bench_bars["SPY"]["close"]
    src = cfg["source"]
    st.session_state.setdefault("ipo_manual", ", ".join(IPO_IBD_DEFAULT))
    c = st.columns([2.4, 1, 1, 1.8])
    manual_txt = c[0].text_input("Also track (tickers)", key="ipo_manual", help="Prefilled with IBD's IPO Leaders page.")
    px_min = c[1].number_input("Min price", 0.0, 1000.0, 10.0, 1.0, key="ipo_px")
    dv_min = c[2].number_input("Min $ vol (M)", 0.0, 1000.0, 5.0, 1.0, key="ipo_dv")
    show = c[3].selectbox("Show", list(IPO_SHOW), format_func=IPO_SHOW.get, key="ipo_show")
    # ---- the list
    frames, notes = [], []
    if src == "demo":
        frames.append(memo(("ipo_demo", tuple(uni["ticker"][:400])), lambda: ipo_demo(list(uni["ticker"]))))
    elif src == "massive" and cfg.get("key"):
        b1, b2 = st.columns([1, 3])
        if b1.button("Load the IPO list (Massive)", key="ipo_go") or st.session_state.get("ipo_loaded"):
            st.session_state["ipo_loaded"] = True
            try:
                frames.append(memo(("ipo_ep", date.today().isoformat()), lambda: ipo_endpoint(cfg["key"])))
            except Exception as e:
                notes.append(f"Massive's IPO list isn't available ({type(e).__name__}); using first-bar dates instead.")
        else:
            b2.caption("Without the IPO list, IPOs are found from the first daily bar of each name in your universe.")
    fb = ipo_from_first_bar(bars)
    frames.append(fb)
    manual = [t for t in (_clean_ticker(x) for x in manual_txt.replace("\n", ",").split(",")) if t]
    E = pd.concat([f for f in frames if f is not None and len(f)], ignore_index=True) if any(len(f) for f in frames) else \
        pd.DataFrame(columns=["ticker", "list_date", "source"])
    pending = E[E.get("status", pd.Series("", index=E.index)).astype(str) == "pending"] if "status" in E else E.iloc[0:0]
    E = E[~E.index.isin(pending.index)]
    E = E.drop_duplicates("ticker", keep="first")
    extra = [t for t in manual if t not in set(E["ticker"])]
    need = sorted({t for t in list(E["ticker"]) + extra if t not in bars})
    ib = dict(bars)
    if need:
        with st.spinner(f"Daily bars for {len(need)} IPOs"):
            got, _ = get_bars(need, UNIVERSE_DAYS, src, cfg["key"], cfg["drop_partial"])
        ib.update(got)
    if extra:
        rows_ = []
        cut = pd.Timestamp(last_completed_session()) - pd.Timedelta(days=int(365.25 * IPO_YEARS))
        w0 = pd.Series({t: df.index[0] for t, df in bars.items() if len(df)}).quantile(0.05) if len(bars) >= 20 else None
        for t in extra:
            df = ib.get(t)
            if df is None or df.empty:
                notes.append(f"No bars for {t}.")
                continue
            if w0 is not None and df.index[0] <= w0 + pd.Timedelta(days=30) and src != "demo":
                notes.append(f"{t} has traded since before the loaded history, so it isn't a recent IPO here.")
                continue
            if df.index[0] >= cut or src == "demo":
                rows_.append({"ticker": t, "list_date": df.index[0], "source": "your list (first bar)"})
        if rows_:
            E = pd.concat([E, pd.DataFrame(rows_)], ignore_index=True)
    cut = pd.Timestamp(last_completed_session()) - pd.Timedelta(days=int(365.25 * IPO_YEARS))
    E = E[pd.to_datetime(E["list_date"]) >= cut]
    if E.empty:
        warnbox("No IPOs from the last three years in the data. Load the IPO list, or type tickers in the box.")
        for n_ in notes:
            note(n_)
        return
    names = uni.drop_duplicates("ticker").set_index("ticker")["name"].to_dict() if "name" in uni else {}
    growth = st.session_state.get("ipo_growth")
    key_ = ("ipo_tab", tuple(sorted(E["ticker"])), str(spy.index[-1]), len(growth) if growth is not None else 0,
            ab["P"]["close"].shape if ab is not None else 0)
    T = memo(key_, lambda: ipo_table(E, ib, spy, ab["P"]["close"] if ab is not None else None, growth, names))
    if T.empty:
        warnbox("None of the IPOs had usable bars.")
        return
    liq = T[(T["close"] >= px_min) & (T["dv_m"].fillna(0) >= dv_min)]
    T_src = E.drop_duplicates("ticker").set_index("ticker")["source"].value_counts().to_dict()
    in_setup = liq["b_status"].isin(["IN BASE", "FORMING", "BREAKOUT (buy zone)"])
    brk20 = liq["b_brk_date"].notna() & (liq["b_since_brk"].fillna(999) <= 20) & ~liq["b_status"].isin(["NO VALID BASE"])
    lock30 = liq["to_lockup"].between(0, 30)
    med_ex = float(liq["ex_spy"].median()) if len(liq) else np.nan
    kpi_row([kpi_html("IPOs tracked", f"{len(liq):,}", " · ".join(f"{v} {k}" for k, v in T_src.items())[:110], "info"),
             kpi_html("In base or buy zone", int(in_setup.sum()), "IBD-style first base after the debut", "good" if in_setup.any() else ""),
             kpi_html("Breakouts, last 20 sessions", int(brk20.sum()), f"{int((brk20 & liq['b_brk_vol_ok'].fillna(False).astype(bool)).sum())} on "
                      f"{IPO_VOL_MULT:.1f}x volume", ""),
             kpi_html("Lockups in 30 days", int(lock30.sum()), "180 days after the IPO: -1.5% around expiry on average", "warn" if lock30.any() else ""),
             kpi_html("Pinned (deal pending?)", int(liq["pinned"].sum()), "tight, quiet chart: usually a takeover", ""),
             kpi_html("Cohort vs SPY", pct(med_ex, 0) if np.isfinite(med_ex) else "n/a", "median return since IPO minus SPY's",
                      "good" if med_ex > 0 else "bad" if med_ex < 0 else "")])
    for n_ in notes[:4]:
        note(n_)
    masks = {"all": pd.Series(True, index=liq.index), "setup": in_setup, "leaders": liq["score"] >= 70, "lockup": lock30,
             "growth": liq["rev_g"] >= 0.25 if "rev_g" in liq else pd.Series(False, index=liq.index)}
    view = liq[masks[show].reindex(liq.index).fillna(False).astype(bool)]
    # SEC growth loader
    g1, g2 = st.columns([1.5, 3])
    if src == "demo" or cfg.get("sec_ua"):
        if g1.button("Load sales and EPS growth (SEC)", key="ipo_sec"):
            tk_ = list(liq.sort_values("score", ascending=False).index[:150])
            if src == "demo":
                st.session_state["ipo_growth"] = demo_growth(tk_)
            else:
                prog = st.progress(0.0, text="SEC company facts")
                try:
                    st.session_state["ipo_growth"] = sec_growth(tk_, cfg["sec_ua"], prog)
                except Exception as e:
                    warnbox(f"SEC: {type(e).__name__}: {e}")
                prog.empty()
            st.rerun()
        g2.caption("Latest quarter vs the same quarter a year ago, from SEC filings (up to 150 names, cached for the day)."
                   if growth is None else f"SEC growth loaded for {int(growth['rev_g'].notna().sum())} names.")
    else:
        g2.caption("Add an SEC contact under 'Optional outside data' in the sidebar to load sales and EPS growth.")
    if view.empty:
        note("No IPOs match this view.")
        return
    view = view.sort_values("score", ascending=False, na_position="last")
    # ---- 1. map
    sec("The IPO cohort: age, relative strength and first-base status")
    M = view.copy()
    M["setup"] = M["b_status"].map(IPO_GROUP).fillna("other")
    M["sym"] = M.index
    M["months_c"] = M["months"].clip(0, 37)
    dom = list(IPO_GROUP_COLOR)
    y_col = "rs3m" if M["rs3m"].notna().sum() >= 3 else "rs1m"
    pts = alt.Chart(M.dropna(subset=[y_col])).mark_circle(stroke=C_BG, strokeWidth=0.8).encode(
        x=alt.X("months_c:Q", title="months since the IPO", scale=alt.Scale(domain=[0, 37])),
        y=alt.Y(f"{y_col}:Q", title=("3-month" if y_col == "rs3m" else "1-month") + " RS vs your universe (1-99)",
                scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("setup:N", scale=alt.Scale(domain=dom, range=[IPO_GROUP_COLOR[k] for k in dom]),
                        legend=alt.Legend(orient="top", title=None, labelFontSize=11)),
        size=alt.Size("dv_m:Q", scale=alt.Scale(type="sqrt", range=[20, 320]), legend=None),
        tooltip=["sym", "name", alt.Tooltip("list_date:T", format="%Y-%m-%d", title="listed"), "b_status",
                 alt.Tooltip("ex_spy:Q", format="+.0%", title="vs SPY since IPO"), alt.Tooltip(f"{y_col}:Q", format=".0f"),
                 alt.Tooltip("score:Q", format=".0f"), alt.Tooltip("dv_m:Q", format=",.0f", title="$ vol (M)")])
    lbl = alt.Chart(M.dropna(subset=[y_col]).head(14)).mark_text(dx=8, dy=-7, fontSize=10, color=C_TEXT, align="left").encode(
        x="months_c:Q", y=f"{y_col}:Q", text="sym:N")
    rule = alt.Chart(pd.DataFrame({"v": [RSX_LEAD]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y="v:Q")
    show_chart(_alt(alt.layer(pts, lbl, rule), 360))
    note("Dot size = dollar volume. Labels: the top 14 by score. Blue = breakout in the buy zone; copper = in its first base; "
         "aqua = extended past the buy zone; gray = no live IPO base.")
    # ---- 2. one name
    sec("One IPO: price since the debut, its first base and its calendar")
    pick = st.selectbox("Name", list(view.index[:250]), key="ipo_pick")
    r_ = T.loc[pick]
    df = ib[pick]
    d = df[df.index >= r_["list_date"] - pd.Timedelta(days=3)].copy()
    d.index.name = "date"
    gtxt = ""
    if "rev_g" in T and np.isfinite(_n(r_.get("rev_g"), np.nan)):
        gtxt = f" Sales {r_['rev_g']:+.0%} and EPS {_n(r_.get('eps_g'), np.nan):+.0%} last quarter ({r_.get('fin_q', '')})."
    head = (f"{pick} {('· ' + str(r_['name'])) if r_['name'] else ''} · listed {r_['list_date']:%b %d, %Y} "
            f"({r_['months']:.0f} months) at {r_['ipo_price']:.2f} ({r_['ipo_px_src']}); now {r_['close']:.2f}, "
            f"{r_['vs_ipo']:+.0%} vs the IPO price and {r_['ex_spy']:+.0%} vs SPY. First base: {r_['b_status'].lower()}"
            + (f", pivot {r_['b_pivot']:.2f}, {r_['b_depth']:.0%} deep, {int(r_['b_base_len'])} sessions" if np.isfinite(_n(r_['b_pivot'], np.nan)) else "")
            + (f"; broke out {pd.Timestamp(r_['b_brk_date']):%b %d} on {'heavy' if r_['b_brk_vol_ok'] else 'light'} volume"
               if _has_date(r_['b_brk_date']) else "")
            + f". Lockup {'ends' if r_['to_lockup'] >= 0 else 'ended'} {r_['lockup']:%b %d, %Y}"
            + (f" (in {r_['to_lockup']} days)." if r_['to_lockup'] >= 0 else ".") + gtxt
            + (" PINNED: looks like a pending deal." if r_["pinned"] else ""))
    md(f"<div class='note' style='color:var(--text)'>{_esc(head)}</div>")
    lines = _nc_lines(d[["close"]], ["close"], [C_TEXT], "Daily close since the IPO (log); dashed = IPO price, copper box = first base",
                      log=True, fmt=",.2f")
    layers = []
    if np.isfinite(_n(r_["b_pivot"], np.nan)) and _has_date(r_["b_hi_date"]):
        b_end = r_["b_brk_date"] if _has_date(r_["b_brk_date"]) else d.index[-1]
        layers.append(alt.Chart(pd.DataFrame({"start": [r_["b_hi_date"]], "end": [b_end], "lo": [r_["b_base_lo"]],
                                              "hi": [r_["b_pivot"]]})).mark_rect(color=NC_B, opacity=0.18).encode(
            x=alt.X("start:T", scale=_nc_xscale()), x2="end:T", y="lo:Q", y2="hi:Q"))
    layers.append(lines)
    refs = pd.DataFrame({"v": [r_["ipo_price"]], "what": ["IPO price"]})
    layers.append(alt.Chart(refs).mark_rule(color=C_MUTED, strokeDash=[4, 3]).encode(y="v:Q", tooltip=["what", alt.Tooltip("v:Q", format=",.2f")]))
    ev = [("lockup ends", r_["lockup"]), ("quiet period ends", r_["quiet_end"])]
    ev = pd.DataFrame([{"date": t_, "what": w_} for w_, t_ in ev if d.index[0] <= t_ <= d.index[-1]])
    if len(ev):
        layers.append(alt.Chart(ev).mark_rule(strokeDash=[2, 3]).encode(
            x=alt.X("date:T", scale=_nc_xscale()), color=alt.Color("what:N", scale=alt.Scale(domain=["lockup ends", "quiet period ends"],
                                                                                         range=[C_RED, C_MUTED]),
                                                                    legend=alt.Legend(orient="top", title=None, labelFontSize=11)),
            tooltip=["what", alt.Tooltip("date:T", format="%Y-%m-%d")]))
    if _has_date(r_["b_brk_date"]) and r_["b_brk_date"] in d.index:
        layers.append(alt.Chart(pd.DataFrame({"date": [r_["b_brk_date"]], "v": [float(d.loc[r_["b_brk_date"], "close"])]})).mark_point(
            shape="triangle-up", filled=True, size=120, color=NC_A, stroke=C_BG, strokeWidth=1).encode(
            x=alt.X("date:T", scale=_nc_xscale()), y="v:Q", tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d", title="breakout")]))
    show_chart(_alt(alt.layer(*layers).resolve_scale(color="independent"), 300))
    vv = d[["volume"]].reset_index()
    vch = alt.Chart(vv, title="Volume").mark_bar(color="#3a3a4a").encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %y", labelAngle=0, grid=False)),
        y=alt.Y("volume:Q", title=None, axis=alt.Axis(format="~s", minExtent=NC_YEXT, maxExtent=NC_YEXT)),
        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("volume:Q", format=",.0f")])
    show_chart(_alt(vch, 120))
    # ---- 3. lockup calendar + pending
    L = liq[liq["to_lockup"].between(-10, 75)].copy()
    sec("Lockup calendar (10 days back to 75 days ahead)")
    if len(L):
        L["sym"], L["when"] = L.index, np.where(L["to_lockup"] < 0, "ended", "ahead")
        order_l = list(L.sort_values("lockup").index)
        dots = alt.Chart(L).mark_circle(size=90, stroke=C_BG, strokeWidth=1).encode(
            x=alt.X("lockup:T", title=None, axis=alt.Axis(format="%b %d", labelAngle=0)),
            y=alt.Y("sym:N", sort=order_l, title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.Color("when:N", scale=alt.Scale(domain=["ahead", "ended"], range=[NC_B, "#3a3a4a"]),
                            legend=alt.Legend(orient="top", title=None, labelFontSize=11)),
            tooltip=["sym", alt.Tooltip("lockup:T", format="%Y-%m-%d"), "to_lockup", "b_status",
                     alt.Tooltip("offer_m:Q", format=",.0f", title="offer size ($M)")])
        today_ = alt.Chart(pd.DataFrame({"d": [pd.Timestamp(last_completed_session())]})).mark_rule(color=C_MUTED).encode(x="d:T")
        show_chart(_alt(dots + today_, 30 * len(L) + 110))
        note("Lockups usually end 180 days after the IPO (some deals use 90 or 365 days; check the prospectus). Around expiry "
             "the average IPO has dropped about 1.5% over three days on 40% more volume, more for venture-backed names.")
    else:
        note("No lockup ends in this window.")
    if len(pending):
        sec("Upcoming IPOs (Massive)")
        pp = pending[[c_ for c_ in ("ticker", "issuer", "list_date", "price_lo", "price_hi", "offer_m", "exchange") if c_ in pending]]
        show_df(pp.sort_values("list_date"), column_config={"list_date": st.column_config.DateColumn("expected"),
                                                             "offer_m": st.column_config.NumberColumn("offer ($M)", format="%.0f")})
    # ---- 4. table
    sec(f"Table: {IPO_SHOW[show].lower()} ({len(view):,} names)")
    keep = ["name", "list_date", "months", "ipo_price", "close", "vs_ipo", "ex_spy", "from_high", "rs1m", "rs3m", "score",
            "b_status", "b_pivot", "b_depth", "b_base_len", "b_brk_date", "b_brk_vol_ok", "b_vs_pivot", "rev_g", "rev_g_prev",
            "eps_g", "eps_g_prev", "accel", "fin_q", "lockup", "to_lockup", "pinned", "dv_m", "hv20", "offer_m", "source"]
    keep = [k for k in keep if k in view and not (k == "name" and not view["name"].astype(bool).any())]
    tab = view[keep].reset_index().rename(columns={"index": "ticker"})
    tab = tab.rename(columns={tab.columns[0]: "ticker"})
    N_, B_ = st.column_config.NumberColumn, st.column_config.CheckboxColumn
    show_df(tab, height=min(520, 40 + 35 * len(tab)), column_config={
        "list_date": st.column_config.DateColumn("listed"), "months": N_(format="%.0f"), "ipo_price": N_("IPO price", format="%.2f"),
        "close": N_(format="%.2f"), "vs_ipo": N_("vs IPO price", format="percent"), "ex_spy": N_("vs SPY since IPO", format="percent"),
        "from_high": N_("from high", format="percent"), "rs1m": N_("RS 1M", format="%.0f"), "rs3m": N_("RS 3M", format="%.0f"),
        "score": N_(format="%.0f"), "b_status": st.column_config.TextColumn("first base", width="medium"),
        "b_pivot": N_("pivot", format="%.2f"), "b_depth": N_("depth", format="percent"), "b_base_len": N_("base sessions", format="%.0f"),
        "b_brk_date": st.column_config.DateColumn("breakout"), "b_brk_vol_ok": B_("volume ok"), "b_vs_pivot": N_("vs pivot", format="percent"),
        "rev_g": N_("sales growth", format="percent"), "rev_g_prev": N_("prior qtr", format="percent"),
        "eps_g": N_("EPS growth", format="percent"), "eps_g_prev": N_("prior qtr EPS", format="percent"), "accel": B_("accelerating"),
        "fin_q": "quarter", "lockup": st.column_config.DateColumn("lockup ends"), "to_lockup": N_("days to lockup", format="%d"),
        "pinned": B_("pinned"), "dv_m": N_("$ vol (M)", format="%.0f"), "hv20": N_("HV20", format="percent"),
        "offer_m": N_("offer ($M)", format="%.0f")})
    a_, b_, _ = st.columns([1, 1, 2])
    a_.download_button("Download table (CSV)", tab.to_csv(index=False), "ipo_leaders.csv", "text/csv", key="ipo_dl")
    b_.download_button(f"Watchlist ({min(len(view), 100)})", "\n".join(view.index[:100]), "ipo_leaders.txt", "text/plain", key="ipo_wl")
    # ---- 5. the cohort's own record
    sec("The cohort's record (IPOs loaded here, survivors only)")
    A = memo(("ipo_age",) + key_, lambda: ipo_age_curve(T, ib, spy))
    Bk = memo(("ipo_brk",) + key_, lambda: ipo_breakout_study(T, ib, spy))
    c1, c2 = st.columns([3, 2])
    with c1:
        if len(A):
            A["med"], A["lo"], A["hi"] = A["median"] * 100, A["q25"] * 100, A["q75"] * 100
            band = alt.Chart(A).mark_area(color=NC_A, opacity=0.18).encode(x=alt.X("months:Q", title="months since the IPO"),
                                                                           y=alt.Y("lo:Q", title="return minus SPY's, %"), y2="hi:Q")
            ln = alt.Chart(A).mark_line(color=NC_A, strokeWidth=2).encode(
                x="months:Q", y="med:Q", tooltip=["months", alt.Tooltip("med:Q", format="+.1f", title="median %"),
                                                  alt.Tooltip("lo:Q", format="+.1f", title="25th pct"), alt.Tooltip("hi:Q", format="+.1f", title="75th pct"), "n"])
            zero = alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color=C_MUTED).encode(y="v:Q")
            show_chart(_alt((band + ln + zero).properties(title="Median IPO vs SPY by age (band = middle half)"), 260))
    with c2:
        if len(Bk):
            show_df(Bk, column_config={"mean": N_(format="percent"), "median": N_(format="percent"),
                                       "beat_spy": N_("beat SPY", format="percent")})
            note("What IPO-base breakouts did next, against SPY. A few dozen events at most: read the direction, not the decimals.")
    with st.expander("How the IPO tab works, and the sources"):
        st.markdown(IPO_GUIDE)
