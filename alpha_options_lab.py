#!/usr/bin/env python3
"""
alpha_options_lab.py
====================
One file, one Streamlit dashboard. Replaces:

    run_massive_alphas.py          -> Alphas tab (v2 fixes: share ADV, NaN-safe iif,
                                      price-neutral terms, min group size, ranked composite), told
                                      like IPO leaders: a rotation map of the composite (level vs
                                      5-session change), a per-name waterfall and category heat strip,
                                      weekly category IC, top/bottom decile paths and IC decay; and
                                      look-alikes: each name's 11-feature profile, its closest past
                                      cases (Mahalanobis, Kritzman-Turkington relevance), their outcome
                                      spread in % and R, and a walk-forward test vs the composite.
                                      Page: movers filter, sub-tabs Movers / Vectors (PCA map, archetypes
                                      with records, profile matrix) / One name (similar today) / Record;
                                      runs as a fragment so its controls rerun only the page
    run_alpha_calibration.py      -> Run calibration under Kelly rules in the sidebar (on demand)
    htmlV2.py                      -> Debit screen tab (on demand)
    run_flowseidon.py              -> Flow tape tab (on demand; unsigned-safe regime)
    run_hedgeye_mandelbrot_dashboard.py -> Mandelbrot tab
    run_regime_climate_dashboard.py     -> Climate tab
    run_name_stack.py              -> Name stack tab
    strike_hit_namestack.py        -> Strike / hit tab
    War Room Trade Grader (artifact) -> Grader tab: regime playbook (posture x VIX -> option structures),
                                      grade (edge, entry, price, odds), strikes, plan, log in data/grader_log.csv
    MACD strategies                -> Stocks > Screener: six MACD setups (Appel, Elder, Spiroglou's MACD-V) with the
                                      weekly tide, regime fit, per-name plan, event study and a guide
    Player card                    -> Stocks > Player card: one stock's baseball card. Team, stage and style; Savant
                                      percentile bars against your list; the persistence block (AR(1) of returns,
                                      snap-back half-life, VR(5), Hurst, what followed its own 2-sigma stretches) to
                                      pair with the mean-reversion alphas; season lines; splits
    Anchored VWAP                  -> Stocks > VWAP: Shannon's anchored VWAPs from the 52-week high, the 63-day low
                                      and the last gap-up day; state, breadth, chart, the reclaim / pullback / pinch
                                      setups (Setup ledger family VWAP, Brief > Setups scan, Screener filters)
    Setup ledger                   -> no tab: `python playbook.py nightly` builds it (every MACD, TraderLion, RS 8-week,
                                      LBR, Trend, Gap, VWAP, EP and Zanger long setup traded with a stop, target and
                                      time limit, scored per date) into data/setup_ledger.parquet (+ verdicts json); the
                                      Brief and the Screener read it
    Cross-asset narratives         -> Market > Narratives: Cieslak-Pang shock mix (growth / policy / risk premium /
                                      flight to safety), curve regime, stock-bond correlation, RORO, dollar, yen carry,
                                      credit divergence, growth-inflation quadrant, leadership pairs, jump-model regime;
                                      fed to the Setup ledger as features
    Daily Brief                    -> Brief: a Stocks-in-Play-style morning page: market condition (STRONG to WEAK) and
                                      risk, custom T2108 and 4% breadth, stocks in play tiered by the War Room's Episodic
                                      Pivot rules with catalysts, the focus name, FRED and earnings calendar;
                                      Top scans (after @mmonis): the list's funnel of gapped up (above yesterday's high or
                                      inside its range) / up since the close / up since the open / above VWAP and the
                                      mirrors, an alpha lens (#101 body, #20 zones, #42 VWAP), against 60 sessions,
                                      redrawing every 5 minutes live. Brief > Setups: the best names from the MACD,
                                      TraderLion, RS and 8-week scans as Brief cards (why, plan with sizing, evidence,
                                      caution) for today's focus and this week's potential focus, plus a table per scan
    Group leaders                -> Stocks > Group leaders: group strength (median RS rank, its 20-day
                                      change, breadth, depth) x asymmetric R:R in RS leaders (nearest clean stop vs the
                                      name's own run-ups), buy-below prices, a weekly replay, Brief points and ledger splits
    RS leaders, IPO leaders      -> Stocks > RS leaders (multi-timeframe RS ranks, resilience on SPY down days) and
                                      Stocks > IPO leaders (IBD-style first bases, lockups, SEC growth)
    Ilmanen lens, CMT, charts      -> Market > Climate (Ilmanen expected-returns style tape, non-voting), Market > CMT
                                      (Pring stages and KST, Murphy intermarket, Dow Theory), Market > Narrative charts
    Price action                   -> Market > Price action: the LBR desk (Raschke) and Trend systems: Dennis's Turtle
                                      Systems 1 and 2 (2N stop, channel exits, the System 1 filter) and a Seykota-style
                                      EMA crossover, long and short, each scored in R with Kelly and a dated bankroll,
                                      plus today's state and unit size per instrument
    Options additions              -> Options > Vol desk: Goyal-Saretto realized-minus-implied rank with a debit or credit
                                      call, smirk and lottery flags and a fat-tail check. Options > Strategy lab: Bender's
                                      backspread, Saliba's butterfly, Mai's OTM call and Okumus's put next to the
                                      standard structures, on the same expectancy map as the share setups
    Bull spreads                   -> Options > Bull spreads: RS leaders in Stage 2 and in leading groups, seven bull
                                      setups incl. the mean-reversion alphas' dip bought inside a leader, bought in R vs
                                      an uptrend baseline, then 3/5/10-session bull call debit and bull put credit spreads
    Bear spreads                   -> Options > Bear spreads: former leaders that topped (RS history), six bear setups
                                      incl. the mean-reversion alphas overbought, shorted in R vs a downtrend baseline,
                                      then 3/5/10-session bear put debit and bear call credit spreads on each path
    Breakout model (ORB)           -> Stocks > Breakout model: Luk's 4%+ gappers, 5/15/30-minute opening-range breaks
                                      (stop at the day's low, 2R), a PyTorch 1D CNN on the minute bars before the break vs
                                      boosted trees vs taking every break, walk-forward; today's breaks scored
    Intermarket                    -> Market > Intermarket: Murphy's three questions. Index confirmation and Dow Theory,
                                      Murphy's relationships, an AQR-style trend board across asset classes and sectors,
                                      the tape vs the quad (Hedgeye), trend-follower and vol-control positioning with
                                      their selling on a shock; each read is recorded on Setup ledger trades
    30-min pivots                  -> Stocks > 30-min pivots: pocket-pivot days and the 8-week EMA pocket x the War Room's
                                      30m pivot, a 30m pocket pivot and the first-hour break (vs the next open), managed
                                      Luk-style: cut on day 1, else breakeven and the trim-and-trail plan; tomorrow's watch list
    Market odds                    -> Options > Market odds: Moontower's "are the options market's odds any good?" on
                                      Massive's 2-year option bars: tight verticals at +/-k sd priced off each monthly
                                      expiry's last-hour smile, their odds scored against what they paid (clustered by
                                      expiry, flat-vol and drift checks, costs), and today's verticals next to the record
    VRP desk (American)            -> Options > VRP desk: every contract on a dividend-aware binomial tree at the T-bill
                                      rate, American IV from prints, a HAR-RV forecast scored out of sample, rich and
                                      cheap by ln(IV / forecast), credit or debit spreads by American delta, and a
                                      simulator of exit rules and a share delta hedge as the IV corrects

Run
---
    pip install streamlit pandas numpy requests        (openpyxl optional: xlsx export)
    python alpha_options_lab.py                        (launches Streamlit with the War Room theme)
    streamlit run alpha_options_lab.py                 (also works; widgets use your Streamlit theme)

For Streamlit Community Cloud, add .streamlit/config.toml so widgets and tables are dark too:
    [theme]
    base = "dark"
    primaryColor = "#f5a623"
    backgroundColor = "#09090e"
    secondaryBackgroundColor = "#0f0f17"
    textColor = "#ede8d9"

API key: MASSIVE_API_KEY (or POLYGON_API_KEY) from the environment, from
.streamlit/secrets.toml, or typed into the sidebar. Without a key the app uses
Yahoo daily bars (no VWAP, no options). "Demo" generates synthetic data so every
tab can be exercised offline.

Universe (Massive primary): daily rebuild writes data/universe.parquet from a
Massive whole-market snapshot + Luk-ish US common-stock filters, and includes all
leveraged ETFs Massive lists. Sidebar Rebuild Universe forces a refresh; auto-rebuild
runs when the file is missing or from a prior session day. A 30-min Refresh bars button
refetches daily bars/flow for that list only (does not re-filter). Optional CSV overlay
adds watchlist/highlight names. Yahoo/demo still use CSV / built-in demo list.

Environment overrides (handy for Streamlit Cloud / CI):
    LAB_SOURCE=massive|yahoo|demo     default source
    LAB_UNIVERSE=path/to/file.csv     optional CSV overlay / Yahoo fallback
    WARROOM_DATA=path/to/data         pivot-scanner data/ folder for the Grader's regime and War Room fields
                                      (default: data/ next to this file)
"""
from __future__ import annotations

import gzip
import importlib
import io
import json
import math
import os
import random
import re
import sys
import threading
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    from zoneinfo import ZoneInfo
    _ET = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    _ET = None

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = Path(__file__).resolve().parent
APP_TITLE = "Alpha & Options Lab"
MASSIVE_BASES = ("https://api.massive.com", "https://api.polygon.io")
REFUSE_DEFAULT = ("PLTR", "SOFI", "MRNA", "MARA", "GME")

# Benchmark ETFs used by the climate strip, Mandelbrot page, flow tape and prototypes
REG_CORE = ["SPY", "QQQ", "IWM", "SMH", "TLT", "HYG", "UUP", "VIXY"]
REG_STYLE = ["MTUM", "QUAL", "VLUE", "USMV"]
REG_CURVE = ["LQD", "IEF", "SHY", "TIP"]
REG_INTL = ["EFA", "EEM"]
REG_COMM = ["USO", "DBC", "GLD"]
INDEX_CORE = ["SPY", "QQQ", "IWM", "DIA"]
SECTOR_CORE = ["XLK", "XLF", "XLE", "SMH"]
VOL_TAPE = ["VIXY", "UVXY"]
METAL_TAPE = ["GLD"]
INDEX_TAPE = INDEX_CORE + SECTOR_CORE + VOL_TAPE + METAL_TAPE
INDEX_SET = set(INDEX_TAPE)
CMT_BENCH = ["XLV", "XLI", "XLC", "XLP", "XLY", "XLB", "XLRE", "XLU", "CPER", "SPHB", "SPLV", "RSP"]
NARRATIVE_ETFS = ["FXY", "SOXX", "IGV", "KRE", "IBB", "XRT", "ITB", "XHB", "OIH", "IYT", "XOP", "GDX", "CIBR", "ITA"]
BENCH = sorted(set(REG_CORE + REG_STYLE + REG_CURVE + REG_INTL + REG_COMM + CMT_BENCH
                   + INDEX_TAPE + ["XLE"] + NARRATIVE_ETFS))

UNIVERSE_DAYS = 1600      # calendar days of name history (5y cap on Stocks Starter)
BENCH_DAYS = 2800         # climate strip wants the longest history available

DEMO_UNIVERSE = [
    ("NVDA", "Electronics - Semiconductors", "AI_Compute"), ("AMD", "Electronics - Semiconductors", "AI_Compute"),
    ("AVGO", "Electronics - Semiconductors", "AI_Compute"), ("MU", "Electronics - Semiconductors", "AI_Compute"),
    ("AMAT", "Electronics - Semiconductors", "AI_Compute"), ("LRCX", "Electronics - Semiconductors", "AI_Compute"),
    ("KLAC", "Electronics - Semiconductors", "AI_Compute"), ("MRVL", "Electronics - Semiconductors", "AI_Compute"),
    ("CRWD", "Internet - Software", "Cloud_Security"), ("NET", "Internet - Software", "Cloud_Security"),
    ("DDOG", "Internet - Software", "Cloud_Security"), ("ZS", "Internet - Software", "Cloud_Security"),
    ("SNOW", "Internet - Software", "Cloud_Security"), ("MDB", "Internet - Software", "Cloud_Security"),
    ("PANW", "Internet - Software", "Cloud_Security"), ("NOW", "Internet - Software", "Cloud_Security"),
    ("JPM", "Banks - Money Center", "Financials"), ("GS", "Finance - Investment Bank", "Financials"),
    ("MS", "Finance - Investment Bank", "Financials"), ("BAC", "Banks - Money Center", "Financials"),
    ("WFC", "Banks - Money Center", "Financials"), ("SCHW", "Finance - Investment Bank", "Financials"),
    ("XOM", "Oil & Gas - Integrated", "Energy"), ("CVX", "Oil & Gas - Integrated", "Energy"),
    ("COP", "Oil & Gas - E&P", "Energy"), ("EOG", "Oil & Gas - E&P", "Energy"),
    ("SLB", "Oil & Gas - Field Services", "Energy"), ("OXY", "Oil & Gas - E&P", "Energy"),
    ("LLY", "Medical - Biomedical", "Healthcare"), ("VRTX", "Medical - Biomedical", "Healthcare"),
    ("REGN", "Medical - Biomedical", "Healthcare"), ("ISRG", "Medical Instruments", "Healthcare"),
    ("DXCM", "Medical Instruments", "Healthcare"), ("BSX", "Medical Instruments", "Healthcare"),
    ("CAT", "Machinery - Construction", "Reshoring"), ("DE", "Machinery - Farm", "Reshoring"),
    ("ETN", "Electrical - Equipment", "Reshoring"), ("PWR", "Building - Heavy Construction", "Reshoring"),
    ("GEV", "Electrical - Equipment", "Reshoring"), ("VRT", "Electrical - Equipment", "Reshoring"),
    ("AAPL", "Computer - Hardware", "Mega_Cap"), ("MSFT", "Computer - Software", "Mega_Cap"),
    ("GOOGL", "Internet - Content", "Mega_Cap"), ("META", "Internet - Content", "Mega_Cap"),
    ("AMZN", "Retail - Internet", "Mega_Cap"), ("TSLA", "Auto Manufacturers", "Mega_Cap"),
    ("PLTR", "Computer - Software", "Mega_Cap"), ("SOFI", "Finance - Consumer Loans", "Financials"),
    ("HOOD", "Finance - Investment Bank", "Financials"), ("COIN", "Finance - Investment Bank", "Financials"),
    ("UBER", "Internet - Services", "Consumer"), ("ABNB", "Internet - Services", "Consumer"),
    ("DASH", "Internet - Services", "Consumer"), ("CMG", "Retail - Restaurants", "Consumer"),
    ("COST", "Retail - Discount", "Consumer"), ("WMT", "Retail - Discount", "Consumer"),
]


# ═══════════════════════════════════════════════════════════════════════════
#  SMALL UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def _n(x, default=0.0) -> float:
    """Float or default for None / NaN / inf / junk."""
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def et_offset_hours(utc: datetime) -> int:
    """Hours Eastern time is behind UTC at that instant (4 in daylight time, 5 in standard), by the US rule (second
    Sunday of March to the first Sunday of November, switching at 2:00 local). Only used when the time zone database
    isn't installed."""
    y = utc.year
    mar = datetime(y, 3, 8) + timedelta(days=(6 - datetime(y, 3, 8).weekday()) % 7)
    nov = datetime(y, 11, 1) + timedelta(days=(6 - datetime(y, 11, 1).weekday()) % 7)
    naive = utc.replace(tzinfo=None)
    return 4 if mar + timedelta(hours=7) <= naive < nov + timedelta(hours=6) else 5


def now_et() -> datetime:
    if _ET:
        return datetime.now(_ET)
    u = datetime.utcnow()
    return u - timedelta(hours=et_offset_hours(u))


_HOLIDAY_YEARS: Dict[int, set] = {}


def is_market_holiday(d: date) -> bool:
    """A full-day NYSE holiday (nyse_holidays' rules; half days count as sessions)."""
    if d.year not in _HOLIDAY_YEARS:
        try:
            _HOLIDAY_YEARS[d.year] = {x.date() for x in nyse_holidays(date(d.year, 1, 1), date(d.year, 12, 31))}
        except Exception:
            _HOLIDAY_YEARS[d.year] = set()
    return d in _HOLIDAY_YEARS[d.year]


def session_phase() -> str:
    """'post' after 16:15 ET on a session day, and at any time on a weekend or a market holiday; else 'intra'."""
    t = now_et()
    if t.weekday() >= 5 or is_market_holiday(t.date()):
        return "post"
    return "post" if (t.hour, t.minute) >= (16, 15) else "intra"


def last_completed_session() -> date:
    t = now_et()
    d = t.date()
    if t.weekday() < 5 and (t.hour, t.minute) < (16, 15):
        d -= timedelta(days=1)
    while d.weekday() >= 5 or is_market_holiday(d):
        d -= timedelta(days=1)
    return d


def _ncdf(x):
    """Standard normal CDF, vectorised (Abramowitz-Stegun 7.1.26, |err| < 1.5e-7)."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * y)


def bs_call(S, K, T, sig, r=0.0):
    S, K, T, sig = (np.asarray(v, dtype=float) for v in (S, K, T, sig))
    T = np.maximum(T, 1e-6)
    sig = np.maximum(sig, 1e-6)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    return S * _ncdf(d1) - K * np.exp(-r * T) * _ncdf(d2)


def bs_delta(S, K, T, sig, call=True):
    T = max(float(T), 1e-6)
    sig = max(float(sig), 1e-6)
    d1 = (math.log(S / K) + 0.5 * sig ** 2 * T) / (sig * math.sqrt(T))
    c = float(_ncdf(d1))
    return c if call else c - 1.0


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def wilson(k: float, n: float, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# ═══════════════════════════════════════════════════════════════════════════
#  HTTP (shared backoff)
# ═══════════════════════════════════════════════════════════════════════════

class PlanError(Exception):
    """401/403 — the key or plan does not cover this endpoint."""


def http_json(url: str, params: Optional[dict] = None, retries: int = 6,
              max_delay: float = 30.0, headers: Optional[dict] = None) -> Optional[dict]:
    last: Optional[str] = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30, headers=headers)
        except requests.RequestException as e:
            last = f"{type(e).__name__}"
            if attempt >= 2:                 # network down or blocked: fail fast, let the fallback run
                break
            time.sleep(0.5 * (attempt + 1))
            continue
        if r.status_code in (401, 403):
            raise PlanError(f"HTTP {r.status_code}")
        if r.status_code == 404:
            return None
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP {r.status_code}"
            time.sleep(min(max_delay, 1.0 * 2 ** attempt) * random.uniform(0.8, 1.2))
            continue
        if r.status_code >= 400:                # not raise_for_status(): its message carries the URL, and the key with it
            raise RuntimeError(f"HTTP {r.status_code}")
        return r.json() if r.content else {}
    raise RuntimeError(f"retries exhausted ({last})")


# ═══════════════════════════════════════════════════════════════════════════
#  DAILY BARS: Massive, Yahoo, Demo
# ═══════════════════════════════════════════════════════════════════════════

BAR_COLS = ["open", "high", "low", "close", "volume", "vwap"]
BAR_RETRY_S = 600.0       # a name whose download failed is tried again after this many seconds


def _massive_daily(tk: str, start: str, end: str, key: str) -> Optional[pd.DataFrame]:
    for base in MASSIVE_BASES:
        try:
            js = http_json(f"{base}/v2/aggs/ticker/{tk}/range/1/day/{start}/{end}",
                           {"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": key})
        except PlanError:
            continue
        rows = (js or {}).get("results") or []
        if not rows:
            continue
        df = pd.DataFrame(rows)
        dt = (pd.to_datetime(df["t"], unit="ms", utc=True)
              .dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize())
        out = pd.DataFrame({
            "open": df.get("o"), "high": df.get("h"), "low": df.get("l"),
            "close": df.get("c"), "volume": df.get("v"),
            "vwap": df["vw"] if "vw" in df.columns else np.nan,
        })
        out.index = dt.values
        out = out[~out.index.duplicated(keep="last")].sort_index().astype(float)
        return out[out["close"] > 0]
    return None


def _yahoo_daily(tk: str, days: int) -> Optional[pd.DataFrame]:
    """Yahoo chart API. Uses the split-adjusted quote fields (NOT adjclose) so the
    series matches Massive's split-only adjustment; VWAP is unavailable (NaN)."""
    if "=" in tk or tk.startswith("^") or tk.endswith(".NYB"):
        sym = tk                                  # futures / index symbols pass through
    else:
        sym = tk.replace(".", "-") if "." in tk else tk
    rng = "5y" if days <= 1830 else "10y"
    try:
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                         params={"interval": "1d", "range": rng},
                         headers={"User-Agent": "Mozilla/5.0 alpha-options-lab/1.0"}, timeout=25)
        r.raise_for_status()
        res = (r.json().get("chart") or {}).get("result") or []
        if not res:
            return None
        node = res[0]
        q0 = ((node.get("indicators") or {}).get("quote") or [{}])[0]
        idx = (pd.to_datetime(node.get("timestamp") or [], unit="s", utc=True)
               .tz_convert("America/New_York").tz_localize(None).normalize())
        df = pd.DataFrame({k: q0.get(k) for k in ("open", "high", "low", "close", "volume")}, index=idx)
        df["vwap"] = np.nan
        df = df.dropna(subset=["close"]).astype(float)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        cutoff = pd.Timestamp(date.today() - timedelta(days=days))
        return df[df.index >= cutoff]
    except Exception:
        return None


_DEMO_LEN = 3200


@st.cache_resource(show_spinner=False)
def _demo_market_full(end_iso: str) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Shared GARCH-ish market factor so clusters / regimes have structure.
    Generated once at full length and sliced, so every ticker sees the same days."""
    n_days = _DEMO_LEN
    rng = np.random.default_rng(20240501)
    idx = pd.bdate_range(end=pd.Timestamp(end_iso), periods=n_days)
    var = np.empty(n_days)
    r = np.empty(n_days)
    v = 0.0001
    for t in range(n_days):
        shock = rng.standard_t(5) / math.sqrt(5 / 3)
        r[t] = math.sqrt(v) * shock + 0.0003
        v = 0.000002 + 0.10 * r[t] ** 2 + 0.88 * v
        var[t] = v
    rate = np.cumsum(rng.normal(0, 0.004, n_days))   # slow rates factor
    return idx, r, rate


def _demo_market(n: int) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    idx, r, rate = _demo_market_full(last_completed_session().isoformat())
    n = min(n, _DEMO_LEN)
    return idx[-n:], r[-n:], rate[-n:]


def _demo_daily(tk: str, days: int) -> pd.DataFrame:
    n = int(days * 252 / 365) + 5
    idx, mkt, rate = _demo_market(n)
    seed = zlib.crc32(tk.encode())
    rng = np.random.default_rng(seed)
    special = {
        "SPY": (1.0, 0.002, 560), "QQQ": (1.2, 0.003, 480), "IWM": (1.2, 0.006, 210),
        "DIA": (0.9, 0.003, 420), "SMH": (1.6, 0.008, 240), "XLK": (1.3, 0.004, 220),
        "XLF": (1.0, 0.005, 45), "XLE": (0.7, 0.010, 90), "TLT": (-0.25, 0.006, 92),
        "IEF": (-0.10, 0.003, 95), "SHY": (-0.01, 0.001, 82), "TIP": (-0.05, 0.003, 108),
        "HYG": (0.35, 0.002, 78), "LQD": (0.10, 0.003, 108), "UUP": (-0.10, 0.004, 28),
        "VIXY": (-4.0, 0.020, 14), "UVXY": (-6.0, 0.030, 22), "GLD": (0.05, 0.009, 230),
        "USO": (0.4, 0.018, 75), "DBC": (0.3, 0.009, 23), "EFA": (0.8, 0.005, 82),
        "EEM": (0.9, 0.007, 44), "MTUM": (1.1, 0.004, 200), "QUAL": (0.95, 0.003, 175),
        "VLUE": (0.9, 0.004, 105), "USMV": (0.65, 0.003, 90),
    }
    if tk in special:
        beta, idio, p0 = special[tk]
    else:
        beta = rng.uniform(0.6, 1.6)
        idio = rng.uniform(0.008, 0.024)
        p0 = float(np.exp(rng.uniform(np.log(20), np.log(700))))
    drift = rng.normal(0.0001, 0.0003)
    idr = rng.standard_t(4, n) * idio / math.sqrt(2)
    rate_beta = {"TLT": -1.2, "IEF": -0.5, "TIP": -0.4, "LQD": -0.6, "UUP": 0.3}.get(tk, 0.0)
    ret = beta * mkt + idr + drift + rate_beta * np.diff(np.r_[0.0, rate])
    if tk in ("VIXY", "UVXY"):
        ret = ret - 0.003                                   # contango decay
    lc = np.log(p0) + np.cumsum(ret)
    gap = rng.normal(0, 0.35, n) * np.abs(ret)
    c = np.exp(lc)
    o = np.exp(lc - ret + gap)
    ext = np.abs(rng.normal(0, 0.45, (n, 2))) * (np.abs(ret)[:, None] + idio * 0.6)
    h = np.maximum(o, c) * np.exp(ext[:, 0])
    l = np.minimum(o, c) * np.exp(-ext[:, 1])
    w = rng.dirichlet([2, 1, 1, 2], n)
    vw = w[:, 0] * o + w[:, 1] * h + w[:, 2] * l + w[:, 3] * c
    base_vol = float(np.exp(rng.uniform(np.log(4e5), np.log(4e7))))
    vol = base_vol * np.exp(rng.normal(0, 0.45, n) + 3.0 * np.abs(ret))
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": vol, "vwap": vw},
                        index=idx).astype(float)


@st.cache_resource(show_spinner=False)
def _bar_store() -> dict:
    return {"lock": threading.Lock(), "bars": {}}


def _fetch_one(tk: str, days: int, source: str, key: Optional[str]) -> Tuple[Optional[pd.DataFrame], str]:
    end = date.today()
    start = end - timedelta(days=days)
    if source == "demo":
        return _demo_daily(tk, days), "demo"
    if source == "massive" and key:
        df = _massive_daily(tk, start.isoformat(), end.isoformat(), key)
        if df is not None and len(df) >= 60:
            return df, "massive"
    df = _yahoo_daily(tk, days)
    if df is not None and len(df) >= 60:
        return df, "yahoo"
    return None, "miss"


def get_bars(tickers: List[str], days: int, source: str, key: Optional[str],
             drop_partial: bool, progress=None, label: str = "") -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Fetch (or reuse) daily bars. Store key includes the calendar date and
    whether the session had closed, so an intraday fetch is refetched after 16:15 ET."""
    store = _bar_store()
    stamp = (date.today().isoformat(), session_phase())
    want = [(tk, (tk, days, source, stamp)) for tk in tickers]
    with store["lock"]:                                     # bars from an earlier day or phase are never read again
        for k_old in [k for k in store["bars"] if k[3] != stamp]:
            del store["bars"][k_old]
        miss = store.setdefault("miss", {})
        for k_old in [k for k in miss if k[3] != stamp]:
            del miss[k_old]
    now_ = time.time()                                      # a failed download is tried again after BAR_RETRY_S, not kept
    need = [(tk, k) for tk, k in want if k not in store["bars"] and now_ - miss.get(k, 0.0) >= BAR_RETRY_S]
    done = len(want) - len(need)
    if need:
        workers = 1 if source == "demo" else (6 if source == "massive" else 4)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_fetch_one, tk, days, source, key): (tk, k) for tk, k in need}
            for f in as_completed(futs):
                tk, k = futs[f]
                try:
                    res = f.result()
                except Exception:
                    res = (None, "miss")
                with store["lock"]:
                    if res[0] is None or res[0].empty:
                        miss[k] = time.time()
                    else:
                        store["bars"][k] = res
                        miss.pop(k, None)
                done += 1
                if progress is not None:
                    progress.progress(min(1.0, done / max(1, len(want))), text=f"{label} {done}/{len(want)}")
    bars, src = {}, {}
    last_sess = pd.Timestamp(last_completed_session())
    for tk, k in want:
        df, s = store["bars"].get(k, (None, "miss"))
        src[tk] = s
        if df is None or df.empty:
            continue
        if drop_partial and df.index[-1] > last_sess:
            df = df[df.index <= last_sess]
        bars[tk] = df
    return bars, src


def clear_bar_store() -> None:
    store = _bar_store()
    with store["lock"]:
        store["bars"].clear()
        store.get("miss", {}).clear()


def panel_from_bars(bars: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    tickers = sorted(bars)
    P = {}
    for f in BAR_COLS:
        P[f] = pd.DataFrame({tk: bars[tk][f] for tk in tickers}).sort_index()
    return P


# ═══════════════════════════════════════════════════════════════════════════
#  UNIVERSE
# ═══════════════════════════════════════════════════════════════════════════

def _clean_ticker(raw: Any) -> Optional[str]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    s = str(raw).strip().upper().replace("$", "").replace('"', "").replace("'", "")
    if not s or s.startswith("#") or s.startswith("DOWNLOADED") or s in {
            "SYMBOL", "TICKER", "NAN", "NONE", "NULL"}:      # not "SYM": that's Symbotic
        return None
    if "." in s and not s.startswith("BRK"):
        head, tail = s.split(".", 1)
        if len(tail) <= 2 and tail.isalpha() and tail not in {"A", "B", "C"}:
            s = head
    s = s.split()[0].strip(",")
    if not s or not any(ch.isalpha() for ch in s) or len(s) > 8:
        return None
    return s


def _norm(h: str) -> str:
    return str(h or "").strip().lower().replace(" ", "_").replace("-", "_")


def _mcap_dollars(s: pd.Series, header: str = "", price: Optional[pd.Series] = None,
                  volume: Optional[pd.Series] = None) -> pd.Series:
    """Market cap in dollars. Handles 1.2B / 850M / 3.1T suffixes and Barchart's plain numbers in $ thousands.
    Plain numbers are read as thousands when the header says $K; else, with price and average volume, when reading them
    as dollars would mean more than half the company's shares trade every day; else when the median is under $100M or
    the 10th percentile under $10M (sizes that only make sense in thousands)."""
    t = s.astype(str).str.strip().str.upper().str.replace(r"[$,\s]", "", regex=True)
    mult = t.str[-1:].map({"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12})
    num = pd.to_numeric(t.where(mult.isna(), t.str[:-1]), errors="coerce")
    v = num * mult.fillna(1.0)
    plain = mult.isna() & num.notna()
    if plain.any():
        h = str(header).lower()
        if "$k" in h or "(k)" in h or "thousand" in h:
            thousands = True
        else:
            thousands = None
            if price is not None and volume is not None:
                turn = (volume / (num / price)).where(plain & (num > 0) & (price > 0)).replace([np.inf, -np.inf], np.nan).dropna()
                if len(turn):
                    thousands = bool(turn.median() > 0.5)
            if thousands is None:
                thousands = float(num[plain].median()) < 1e8 or float(num[plain].quantile(0.1)) < 1e7
        if thousands:
            v[plain] = num[plain] * 1e3
    return v


def read_universe(raw: bytes, name: str = "universe.csv") -> pd.DataFrame:
    """-> DataFrame[ticker, name, industry, theme, last, mcap] (one row per ticker)."""
    df = pd.read_csv(io.BytesIO(raw), dtype=str, on_bad_lines="skip", engine="python")
    cols = {_norm(c): c for c in df.columns}
    tcol = next((cols[c] for c in ("symbol", "ticker", "tickers", "sym") if c in cols), df.columns[0])
    out = pd.DataFrame({"ticker": df[tcol].map(_clean_ticker)})

    def col(*names):
        for n_ in names:
            if n_ in cols:
                return df[cols[n_]]
        return pd.Series([None] * len(df))

    out["name"] = col("name", "company", "description").fillna("").astype(str)
    out["industry"] = col("industry", "indclass", "gics_industry", "sector").fillna("").astype(str).str.strip()
    out["theme"] = col("theme").fillna("").astype(str).str.strip()
    out["last"] = _num(col("last", "price", "close"))
    mc = next((cols[c] for c in cols if c.startswith("market_cap") or c in ("mkt_cap", "marketcap", "mktcap")), None)
    vcol = next((cols[c] for c in ("20_day_average_volume", "20_day_avg_volume", "average_volume", "avg_volume", "volume")
                 if c in cols), None)
    out["avg_vol"] = _num(df[vcol]) if vcol is not None else np.nan
    out["mcap"] = (_mcap_dollars(df[mc], mc, out["last"], out["avg_vol"] if vcol is not None else None)
                   if mc is not None else np.nan)
    out["theme_rank"] = pd.to_numeric(col("themerank", "theme_rank"), errors="coerce")
    try:
        out = out.join(parse_barchart_columns(df, cols))
    except Exception:
        pass
    out = out.dropna(subset=["ticker"]).drop_duplicates("ticker").reset_index(drop=True)
    return out


def combine_universes(parts: List[pd.DataFrame]) -> pd.DataFrame:
    """Several screener exports -> one universe: each ticker once (first file wins), gaps filled from later files."""
    parts = [p_ for p_ in parts if p_ is not None and len(p_)]
    if not parts:
        return pd.DataFrame(columns=["ticker", "name", "industry", "theme", "last", "mcap"])
    if len(parts) == 1:
        return parts[0]
    allp = pd.concat(parts, ignore_index=True)
    txt = [c for c in ("name", "industry", "theme") if c in allp]
    allp[txt] = allp[txt].replace("", np.nan)
    out = allp.groupby("ticker", sort=False).first().reset_index()
    out[txt] = out[txt].fillna("")
    return out


def merge_barchart(uni: pd.DataFrame, extra: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Fill bc_* (Barchart options-view) columns from an extra export: the sidebar upload,
    or barchart_view.csv sitting next to the app."""
    src = extra
    if src is None:
        for base in (HERE, HERE / "data", Path.cwd()):
            p = base / "barchart_view.csv"
            if p.exists():
                src = read_universe(p.read_bytes(), p.name)
                break
    if src is None or src.empty:
        return uni
    bc = src.set_index("ticker")[[c for c in src.columns if c.startswith("bc_")]]
    if bc.empty:
        return uni
    for c in bc.columns:
        fill = uni["ticker"].map(bc[c])
        uni[c] = fill if c not in uni else uni[c].where(uni[c].notna(), fill)
    return uni


def find_default_universe() -> Optional[Path]:
    env = os.getenv("LAB_UNIVERSE")
    if env and Path(env).exists():
        return Path(env)
    for base in (HERE, HERE / "data", Path.cwd()):
        for fn in ("Tickers.csv", "sector_themes.csv", "watchlist_input.csv"):
            p = base / fn
            if p.exists():
                return p
    return None


def merge_themes(uni: pd.DataFrame) -> pd.DataFrame:
    """Fill missing Industry/Theme from sector_themes.csv when it sits nearby."""
    if uni["theme"].astype(bool).any() and uni["industry"].astype(bool).any():
        return uni
    for base in (HERE, HERE / "data", Path.cwd()):
        p = base / "sector_themes.csv"
        if p.exists():
            st_ = read_universe(p.read_bytes(), p.name).set_index("ticker")
            for c in ("industry", "theme"):
                fill = uni["ticker"].map(st_[c]) if c in st_.columns else None
                if fill is not None:
                    uni[c] = np.where(uni[c].astype(bool), uni[c], fill.fillna(""))
            break
    return uni


def demo_universe() -> pd.DataFrame:
    return pd.DataFrame([{"ticker": t, "name": t, "industry": i, "theme": th, "last": np.nan, "mcap": np.nan}
                         for t, i, th in DEMO_UNIVERSE])


def resolve_groups(uni: pd.DataFrame, min_group: int) -> Tuple[Dict[str, str], Dict[str, int]]:
    """Industry when it has >= min_group names; leftovers pooled by Theme (counted
    among leftovers only); anything else is ungrouped (its IND alphas are NaN)."""
    ind = {r.ticker: r.industry for r in uni.itertuples() if r.industry}
    th = {r.ticker: r.theme for r in uni.itertuples() if r.theme and r.theme.lower() != "unclassified"}
    ind_n = pd.Series(list(ind.values())).value_counts().to_dict() if ind else {}
    groups = {tk: g for tk, g in ind.items() if ind_n.get(g, 0) >= min_group}
    left = [tk for tk in uni["ticker"] if tk not in groups and tk in th]
    th_n = pd.Series([th[tk] for tk in left]).value_counts().to_dict() if left else {}
    for tk in left:
        if th_n.get(th[tk], 0) >= min_group:
            groups[tk] = f"theme:{th[tk]}"
    n_ind = sum(1 for g in groups.values() if not g.startswith("theme:"))
    return groups, {"industry": n_ind, "theme": len(groups) - n_ind,
                    "ungrouped": len(uni) - len(groups)}


# ═══════════════════════════════════════════════════════════════════════════
#  ALPHA ENGINE  (Kakushadze 2016 formulas, v2 fixes)
# ═══════════════════════════════════════════════════════════════════════════

CAT_ORDER = ["MOM", "MRV", "VOL", "CMP", "CND", "IND", "VWP"]
SELECTED_IDS = {
    "MOM": [9, 19, 52], "MRV": [4, 24, 30], "VOL": [12, 7, 43], "CMP": [1, 34],
    "CND": [101, 20, 53], "IND": [48, 82, 90], "VWP": [42, 41, 11],
}
REFERENCE_IDS = {"MOM": [8, 10], "MRV": [23], "VOL": [2, 6], "CMP": [18], "CND": [33],
                 "IND": [], "VWP": [5, 32, 57]}
CATEGORY_WEIGHTS = {"MOM": 0.22, "VOL": 0.18, "VWP": 0.16, "CND": 0.14,
                    "IND": 0.10, "CMP": 0.10, "MRV": 0.10}
CAT_LABEL = {"MOM": "Momentum", "MRV": "Mean-rev (inverted)", "VOL": "Volume",
             "CMP": "Compression", "CND": "Candle", "IND": "Industry-neutral", "VWP": "VWAP"}
ALPHA_DESC = {
    9: "5d one-way continuation; fade only in chop", 19: "Pullback-in-trend x 1y strength",
    52: "1y gain durability vs last month", 4: "Low-rank vs own 9d extreme",
    24: "Conditional fade from 100d low", 30: "Fade 3d streak, volume-weighted",
    12: "Quiet accumulation (gain on falling volume)", 7: "RVOL-gated 7d trend, else fade",
    43: "RVOL rank x 7d reversal rank", 1: "Recency of vol spike / price extreme",
    34: "2d vs 5d return-vol squeeze", 101: "Candle body / range",
    20: "Overnight gap vs yH/yC/yL", 53: "9d change in close location",
    48: "Industry-neutral price persistence", 82: "Industry-neutral volume vs open-delta",
    90: "Industry-neutral adv40 vs low", 42: "Close vs session VWAP",
    41: "sqrt(high x low) vs session VWAP", 11: "3d VWAP-close extrema x d-volume",
    8: "5d open x return acceleration", 10: "Twin of #9, 4d ranked",
    23: "Fade 2d high when extended vs 20d", 2: "Vol-change vs intraday-return corr",
    6: "Open vs volume corr", 18: "Open-close range volatility", 33: "Close vs open, ranked",
    5: "Open vs 10d VWAP x |close-VWAP|", 32: "7d close MR + long VWAP/close corr",
    57: "Close-VWAP / decay of 30d argmax rank",
}
SELECTED = sorted({i for ids in SELECTED_IDS.values() for i in ids})
ID_TO_CAT = {aid: cat for cat in CAT_ORDER
             for aid in SELECTED_IDS[cat] + REFERENCE_IDS.get(cat, [])}


def rank(df): return df.rank(axis=1, pct=True)
def delay(df, d): return df.shift(int(d))
def delta(df, d): return df - df.shift(int(d))
def ts_min(df, d): return df.rolling(int(d)).min()
def ts_max(df, d): return df.rolling(int(d)).max()
def sum_(df, d): return df.rolling(int(d)).sum()
def stddev(df, d): return df.rolling(int(d)).std()
def signedpower(df, a): return np.sign(df) * np.abs(df) ** a


def correlation(x, y, d):
    out = x.rolling(int(d)).corr(y)
    return out.replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)


def scale(df, a=1.0):
    return df.div(df.abs().sum(axis=1).replace(0, np.nan), axis=0) * a


def ts_rank(df, d):
    """Share of the other d-1 values in the window strictly below today (0..1).
    Same definition as the original rolling.apply, at C speed."""
    d = int(d)
    return (df.rolling(d).rank(method="min") - 1.0) / (d - 1)


def _window_reduce(df: pd.DataFrame, d: int, fn, chunk: int = 128) -> pd.DataFrame:
    """Apply fn(windows[T-d+1, n, d]) -> [T-d+1, n] over column chunks; NaN if the
    window contains any NaN (matches rolling(d) min_periods=d)."""
    a = df.to_numpy(dtype=float)
    out = np.full(a.shape, np.nan)
    if len(a) >= d:
        for j in range(0, a.shape[1], chunk):
            w = np.lib.stride_tricks.sliding_window_view(a[:, j:j + chunk], d, axis=0)
            bad = np.isnan(w).any(axis=2)
            res = fn(w).astype(float)
            res[bad] = np.nan
            out[d - 1:, j:j + chunk] = res
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def ts_argmax(df, d):
    """Days since the window maximum (0 = today)."""
    d = int(d)
    return _window_reduce(df, d, lambda w: (d - 1 - np.argmax(np.nan_to_num(w, nan=-np.inf), axis=2)))


def decay_linear(df, d):
    d = int(d)
    wts = np.arange(1, d + 1, dtype=float)
    wts /= wts.sum()
    return _window_reduce(df, d, lambda w: np.einsum("tnd,d->tn", np.nan_to_num(w), wts))


def cond(mask, *operands):
    """Boolean -> 1.0/0.0, NaN wherever an operand is NaN (warm-up)."""
    out = mask.astype(float)
    for o in operands:
        if isinstance(o, pd.DataFrame):
            out = out.mask(o.isna())
    return out


def iif(c, a, b):
    a_df = a if isinstance(a, pd.DataFrame) else pd.DataFrame(float(a), index=c.index, columns=c.columns)
    b_df = b if isinstance(b, pd.DataFrame) else pd.DataFrame(float(b), index=c.index, columns=c.columns)
    cf = c.astype(float)
    return a_df.where(cf == 1.0, b_df).mask(cf.isna())


class AlphaCtx:
    def __init__(self, P: Dict[str, pd.DataFrame], groups: Dict[str, str],
                 price_neutral: bool = True, min_group: int = 5):
        self.P, self.groups, self.pn, self.min_group = P, groups, price_neutral, min_group
        self.o, self.h, self.l, self.c = P["open"], P["high"], P["low"], P["close"]
        self.v, self.vw = P["volume"], P["vwap"]
        self.ret = self.c / self.c.shift(1) - 1.0
        self.adv20_sh = self.v.rolling(20).mean()
        self.adv40 = (self.c * self.v).rolling(40).mean()

    def pdelta(self, df, d):
        return (df / df.shift(int(d)) - 1.0) if self.pn else delta(df, d)

    def pgap(self, a, b):
        return (a / b - 1.0) if self.pn else (a - b)

    def indneutralize(self, df):
        gm = pd.Series({tk: self.groups.get(tk) for tk in df.columns}, dtype=object).dropna()
        out = pd.DataFrame(np.nan, index=df.index, columns=df.columns)
        for _, cols in gm.groupby(gm).groups.items():
            cols = [c for c in cols if c in df.columns]
            if len(cols) < self.min_group:
                continue
            sub = df[cols]
            out[cols] = sub.sub(sub.mean(axis=1), axis=0)
        return out


def _a1(x):
    v = iif(cond(x.ret < 0, x.ret), stddev(x.ret, 20), x.c)
    return rank(ts_argmax(signedpower(v, 2.0), 5)) - 0.5
def _a2(x):
    a = rank(delta(np.log(x.v.replace(0, np.nan)), 2))
    return -1 * correlation(a, rank((x.c - x.o) / x.o), 6)
def _a4(x): return -1 * ts_rank(rank(x.l), 9)
def _a5(x):
    return rank(x.pgap(x.o, sum_(x.vw, 10) / 10)) * (-1 * rank(x.pgap(x.c, x.vw)).abs())
def _a6(x): return -1 * correlation(x.o, x.v, 10)
def _a7(x):
    a = (-1 * ts_rank(delta(x.c, 7).abs(), 60)) * np.sign(delta(x.c, 7))
    return iif(cond(x.adv20_sh < x.v, x.adv20_sh, x.v), a, -1.0)
def _a8(x):
    s = sum_(x.o, 5) * sum_(x.ret, 5)
    return -1 * rank(s - delay(s, 10))
def _a9(x):
    d1 = x.pdelta(x.c, 1)
    lo, hi = ts_min(d1, 5), ts_max(d1, 5)
    return iif(cond(0 < lo, lo), d1, iif(cond(hi < 0, hi), d1, -1 * d1))
def _a10(x):
    d1 = x.pdelta(x.c, 1)
    lo, hi = ts_min(d1, 4), ts_max(d1, 4)
    return rank(iif(cond(0 < lo, lo), d1, iif(cond(hi < 0, hi), d1, -1 * d1)))
def _a11(x):
    g = x.pgap(x.vw, x.c)
    return (rank(ts_max(g, 3)) + rank(ts_min(g, 3))) * rank(delta(x.v, 3))
def _a12(x): return np.sign(delta(x.v, 1)) * (-1 * x.pdelta(x.c, 1))
def _a18(x):
    oc = (x.c - x.o).abs()
    return -1 * rank(stddev(oc, 5) + (x.c - x.o) + correlation(x.c, x.o, 10))
def _a19(x):
    a = -1 * np.sign((x.c - delay(x.c, 7)) + delta(x.c, 7))
    return a * (1 + rank(1 + sum_(x.ret, 250)))
def _a20(x):
    return ((-1 * rank(x.pgap(x.o, delay(x.h, 1)))) * rank(x.pgap(x.o, delay(x.c, 1)))
            * rank(x.pgap(x.o, delay(x.l, 1))))
def _a23(x):
    m20 = sum_(x.h, 20) / 20
    return iif(cond(m20 < x.h, m20), -1 * x.pdelta(x.h, 2), 0.0)
def _a24(x):
    m100 = sum_(x.c, 100) / 100
    chg = delta(m100, 100) / delay(x.c, 100)
    return iif(cond(chg <= 0.05, chg), -1 * x.pgap(x.c, ts_min(x.c, 100)), -1 * x.pdelta(x.c, 3))
def _a30(x):
    s = (np.sign(x.c - delay(x.c, 1)) + np.sign(delay(x.c, 1) - delay(x.c, 2))
         + np.sign(delay(x.c, 2) - delay(x.c, 3)))
    return ((1.0 - rank(s)) * sum_(x.v, 5)) / sum_(x.v, 20)
def _a32(x):
    return scale((sum_(x.c, 7) / 7) - x.c) + 20 * scale(correlation(x.vw, delay(x.c, 5), 230))
def _a33(x): return rank(-1 * (1 - (x.o / x.c)))
def _a34(x):
    return rank((1 - rank(stddev(x.ret, 2) / stddev(x.ret, 5))) + (1 - rank(x.pdelta(x.c, 1))))
def _a41(x): return x.pgap((x.h * x.l) ** 0.5, x.vw)
def _a42(x):
    if x.pn:
        return rank(x.pgap(x.vw, x.c))
    return rank(x.vw - x.c) / rank(x.vw + x.c)
def _a43(x): return ts_rank(x.v / x.adv20_sh, 20) * ts_rank(-1 * delta(x.c, 7), 8)
def _a48(x):
    d1, dd1 = delta(x.c, 1), delta(delay(x.c, 1), 1)
    num = x.indneutralize((correlation(d1, dd1, 250) * d1) / x.c)
    return num / sum_((delta(x.c, 1) / delay(x.c, 1)) ** 2, 250)
def _a52(x):
    m5 = ts_min(x.l, 5)
    a = x.pgap(delay(m5, 5), m5)
    b = rank((sum_(x.ret, 240) - sum_(x.ret, 20)) / 220)
    return a * b * ts_rank(x.v, 5)
def _a53(x):
    return -1 * delta(((x.c - x.l) - (x.h - x.c)) / (x.c - x.l).replace(0, np.nan), 9)
def _a57(x): return -1 * ((x.c - x.vw) / decay_linear(rank(ts_argmax(x.c, 30)), 2))
def _a82(x):
    a = rank(decay_linear(x.pdelta(x.o, 1), 14))
    b = ts_rank(decay_linear(correlation(x.indneutralize(x.v), x.o, 17), 6), 13)
    return np.minimum(a, b) * -1
def _a90(x):
    a = rank(x.pgap(x.c, ts_max(x.c, 4)))
    b = ts_rank(correlation(x.indneutralize(x.adv40), x.l, 5), 3)
    return (a ** b) * -1
def _a101(x): return (x.c - x.o) / ((x.h - x.l) + 0.001)


ALPHA_FUNCS = {1: _a1, 2: _a2, 4: _a4, 5: _a5, 6: _a6, 7: _a7, 8: _a8, 9: _a9, 10: _a10,
               11: _a11, 12: _a12, 18: _a18, 19: _a19, 20: _a20, 23: _a23, 24: _a24,
               30: _a30, 32: _a32, 33: _a33, 34: _a34, 41: _a41, 42: _a42, 43: _a43,
               48: _a48, 52: _a52, 53: _a53, 57: _a57, 82: _a82, 90: _a90, 101: _a101}


def compute_alphas(P, groups, price_neutral=True, min_group=5, ids=None) -> Dict[int, pd.DataFrame]:
    x = AlphaCtx(P, groups, price_neutral, min_group)
    out = {}
    for aid in (ids or sorted(ID_TO_CAT)):
        try:
            out[aid] = ALPHA_FUNCS[aid](x).replace([np.inf, -np.inf], np.nan)
        except Exception as e:  # keep the app alive if one alpha breaks
            out[aid] = pd.DataFrame(np.nan, index=P["close"].index, columns=P["close"].columns)
            print(f"alpha #{aid} failed: {e}")
    return out


def composite_frames(A: Dict[int, pd.DataFrame]) -> Dict[str, Any]:
    """Vectorised composite over all dates (identical per date to the scripts'
    score_ticker): category = mean of selected alpha percentiles, MRV inverted,
    raw = weighted mean over present categories, pct = daily cross-sectional rank."""
    pct = {aid: A[aid].rank(axis=1, pct=True) * 100.0 for aid in SELECTED if aid in A}
    ref = next(iter(pct.values()))
    cats = {}
    for cat, ids in SELECTED_IDS.items():
        frames = [pct[i].to_numpy() for i in ids if i in pct]
        if frames:
            with np.errstate(all="ignore"):
                m = np.nanmean(np.stack(frames), axis=0)
            cats[cat] = pd.DataFrame(m, index=ref.index, columns=ref.columns)
    num = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    den = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    for cat, w in CATEGORY_WEIGHTS.items():
        if cat not in cats:
            continue
        v = cats[cat]
        sup = (100.0 - v) if cat == "MRV" else v
        num += (w * sup).fillna(0.0)
        den += v.notna() * w
    raw = num / den.replace(0.0, np.nan)
    comp = raw.rank(axis=1, pct=True) * 100.0
    return {"pct": pct, "cats": cats, "raw": raw, "composite": comp}


def alpha_snapshot(A, frames) -> pd.DataFrame:
    """Last-date features per ticker -> table."""
    last = frames["composite"].index[-1]
    df = pd.DataFrame(index=frames["composite"].columns)
    df["composite"] = frames["composite"].loc[last]
    df["raw"] = frames["raw"].loc[last]
    for cat in CAT_ORDER:
        df[f"cat_{cat}"] = frames["cats"][cat].loc[last] if cat in frames["cats"] else np.nan
    for aid in sorted(A):
        row = A[aid].loc[last]
        df[f"a{aid}"] = row
        df[f"a{aid}_pct"] = row.rank(pct=True) * 100.0
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  CALIBRATION  (composite -> forward path statistics)
# ═══════════════════════════════════════════════════════════════════════════

CAL_BUCKETS = [(0, 40, "0-40 fade"), (40, 50, "40-50 below mid"), (50, 60, "50-60 mid"),
               (60, 70, "60-70 B-setup"), (70, 80, "70-80 A-setup"), (80, 101, "80-100 top tape")]


# ═══════════════════════════════════════════════════════════════════════════
#  MANDELBROT CLUSTER (shared by index page, name stack, strike/hit)
# ═══════════════════════════════════════════════════════════════════════════

def _walk(raw: np.ndarray, cool: np.ndarray, hyst: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Sticky QUIET(0)/ACTIVE(1): enter ACTIVE after 2 raw days, return to QUIET
    after `hyst` cool days; anything in between keeps the current state."""
    cur = pending = pending_to = state = age = 0
    states = np.zeros(len(raw), dtype=np.int8)
    ages = np.zeros(len(raw), dtype=np.int32)
    for i in range(len(raw)):
        want = 1 if raw[i] else (0 if cool[i] else cur)
        if want != cur:
            if want == pending_to:
                pending += 1
            else:
                pending_to, pending = want, 1
            if pending >= (2 if want == 1 else hyst):
                cur, pending = want, 0
        else:
            pending = 0
        age = age + 1 if state == cur else 1
        state = cur
        states[i], ages[i] = state, age
    return states, ages


def cluster_frame(px: pd.Series, large_k: float, hv_on: float, hv_off: float,
                  on_n: int = 3, off_n: int = 1, hyst: int = 3,
                  vol_gate: str = "absolute") -> pd.DataFrame:
    """Large-move clustering on one price series. vol_gate='relative' swaps the
    absolute HV20 cut-offs for the name's own 1y HV20 percentile (on >= 90th,
    cool < 60th)."""
    px = px.dropna().astype(float)
    r = np.log(px).diff()
    sig = r.rolling(252, min_periods=80).std().shift(1)      # lagged: today's move can't shrink its own z
    z = r / sig.replace(0, np.nan)
    large = (z.abs() >= large_k).astype(float)
    n20 = large.rolling(20, min_periods=10).sum()
    n60 = large.rolling(60, min_periods=20).sum()
    hv = r.rolling(20).std() * math.sqrt(252)
    f = pd.DataFrame({"px": px, "r": r, "z": z, "large": large, "n20": n20, "n60": n60, "hv20": hv})
    if vol_gate == "relative":
        hv_pct = hv.rolling(252, min_periods=126).rank(pct=True)
        f["hv_pct"] = hv_pct
        f = f.dropna(subset=["n20", "hv20", "z", "hv_pct"])
        raw = (f["n20"].to_numpy() >= on_n) | (f["hv_pct"].to_numpy() >= 0.90)
        cool = (f["n20"].to_numpy() <= off_n) & (f["hv_pct"].to_numpy() < 0.60)
    else:
        f = f.dropna(subset=["n20", "hv20", "z"])
        raw = (f["n20"].to_numpy() >= on_n) | (f["hv20"].to_numpy() >= hv_on)
        cool = (f["n20"].to_numpy() <= off_n) & (f["hv20"].to_numpy() < hv_off)
    s, a = _walk(raw, cool, hyst)
    f["cluster"] = np.where(s == 1, "ACTIVE", "QUIET")
    f["age"] = a
    return f


def robust_z_series(r: pd.Series) -> pd.Series:
    x = r.dropna()
    med = float(np.median(x)) if len(x) else 0.0
    mad = float(np.median(np.abs(x - med))) if len(x) else 0.0
    sd = 1.4826 * mad if mad > 0 else float(x.std() or 1e-8)
    return ((x - med) / sd)


def gaussian_compare(r: pd.Series) -> Dict[str, Any]:
    x = r.dropna().astype(float)
    x = x[np.isfinite(x)]
    if len(x) < 100:
        return {"n": 0}
    z = robust_z_series(x)
    emp = {k: float((z.abs() >= t).mean()) for k, t in (("gt2", 2), ("gt3", 3), ("gt4", 4))}
    g = {"gt2": 2 * (1 - 0.97725), "gt3": 2 * (1 - 0.99865), "gt4": 2 * 3.17e-5}
    bins = np.linspace(-5, 5, 31)
    hist, edges = np.histogram(z.clip(-5, 5), bins=bins, density=True)
    mid = 0.5 * (edges[:-1] + edges[1:])
    return {"n": int(len(x)), "emp": emp, "gauss": g,
            "ratio2": emp["gt2"] / g["gt2"], "ratio3": emp["gt3"] / g["gt3"], "ratio4": emp["gt4"] / g["gt4"],
            "hist": pd.DataFrame({"z": mid, "empirical": hist,
                                  "normal": np.exp(-0.5 * mid ** 2) / math.sqrt(2 * math.pi)}),
            "kurt": float(pd.Series(z).kurtosis())}


# ═══════════════════════════════════════════════════════════════════════════
#  MANDELBROT INDEX PAGE (Hedgeye companions)
# ═══════════════════════════════════════════════════════════════════════════

def _ls_index(c: pd.DataFrame, longs: List[str], shorts: List[str]) -> Optional[pd.Series]:
    have_l = [t for t in longs if t in c.columns]
    have_s = [t for t in shorts if t in c.columns]
    if not have_l or not have_s:
        return None
    lr = pd.concat([np.log(c[t]).diff() for t in have_l], axis=1).mean(axis=1)
    sr = pd.concat([np.log(c[t]).diff() for t in have_s], axis=1).mean(axis=1)
    return (lr - sr).cumsum()


BASKETS = [
    ("Flight to quality", "ftq", ["TLT", "GLD", "USMV", "LQD"], ["SPY", "HYG"],
     "Should rise in 2008-style stress. Flat with offered TLT is the 2022 fork."),
    ("Melt-up / WOI", "woi_b", ["QQQ", "SMH", "MTUM", "IWM"], ["USMV", "TLT"],
     "Leads in fragile risk-on. A lead with loud HV20 is WOI-shaped."),
    ("1970s inflation", "infl70", ["DBC", "TIP", "USO"], ["UUP", "TLT"],
     "Confirm only with a weak dollar. Not a Quad name."),
    ("Oil bid / rates", "oilbid", ["USO", "XLE"], ["UUP", "TLT"],
     "Crude and energy equity versus dollar and duration."),
    ("2022 rates", "rates22", ["UUP"], ["TLT", "TIP"],
     "Strong USD and a duration dump. Same inflation tell, opposite dollar."),
    ("Slow leak", "leak", ["SPY", "QUAL"], ["IWM", "MTUM"],
     "Narrow quality tape: index holds, size and momentum lag, vol quiet."),
]


def build_baskets(c: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    series, rows = {}, []
    for name, key, longs, shorts, read in BASKETS:
        s = _ls_index(c, longs, shorts)
        if s is None:
            continue
        series[name] = s
        rows.append({"basket": name, "legs": f"long {'+'.join(longs)} / short {'+'.join(shorts)}",
                     "r20": _n(s.iloc[-1] - s.iloc[-21]) if len(s.dropna()) > 21 else 0.0, "read": read})
    return pd.DataFrame(series), rows


def mandelbrot_page(c: pd.DataFrame) -> Dict[str, Any]:
    spy = c["SPY"].dropna()
    f = cluster_frame(spy, large_k=2.0, hv_on=0.22, hv_off=0.16)
    f["dd"] = f["px"] / f["px"].cummax() - 1.0
    absr = f["r"].abs()
    f["abs_ac1"] = absr.rolling(60, min_periods=30).corr(absr.shift(1))
    for n_ in (10, 15, 20, 63, 252):
        f[f"sma{n_}"] = spy.rolling(n_).mean().reindex(f.index)
    f["trade"] = np.where(f["px"] >= f["sma15"], "BULL", "BEAR")
    f["trend"] = np.where(f["px"] >= f["sma63"], "BULL", "BEAR")
    f["tail"] = np.where(f["px"] >= f["sma252"], "BULL", "BEAR")

    def r20(t):
        return float(np.log(c[t]).diff(20).reindex(f.index).iloc[-1]) if t in c.columns else 0.0

    def rel_z(num, den):
        if num not in c.columns or den not in c.columns:
            return 0.0
        x = np.log(c[num] / c[den]).diff(20)
        med = x.rolling(252, min_periods=80).median()
        mad = (x - med).abs().rolling(252, min_periods=80).median()
        return _n(((x - med) / (1.4826 * mad.replace(0, np.nan))).iloc[-1])

    row = f.iloc[-1]
    last = {"cluster": row["cluster"], "age": int(row["age"]), "n20": _n(row["n20"]), "n60": _n(row["n60"]),
            "hv20": _n(row["hv20"]), "abs_ac1": _n(row["abs_ac1"]), "dd": _n(row["dd"]),
            "trade": row["trade"], "trend": row["trend"], "tail": row["tail"],
            "spy_r20": r20("SPY"), "spy_r126": float(np.log(spy).diff(126).iloc[-1]),
            "tlt_r20": r20("TLT"), "uup_r20": r20("UUP"), "uso_r20": r20("USO"),
            "hyg_tlt_r20": (r20("HYG") - r20("TLT")) if "HYG" in c.columns else 0.0,
            "sma10": _n(row["sma10"]), "sma20": _n(row["sma20"]),
            "z_qual": rel_z("QUAL", "SPY"), "z_mtum": rel_z("MTUM", "SPY"), "z_vlue": rel_z("VLUE", "SPY")}
    cl = last["cluster"]
    if cl == "ACTIVE":
        dip, why = "NO", "Cluster is ACTIVE: the package of time is still open."
    elif last["trade"] == "BEAR" and last["trend"] == "BEAR":
        dip, why = "NO", "Trade and Trend both offered. The dip is not three-duration bullish."
    elif last["trade"] == "BEAR" and last["trend"] == "BULL" and last["tail"] == "BULL":
        dip, why = "MAYBE", "Trend and Tail still up. Trade is the only broken duration."
    elif last["trade"] == last["trend"] == last["tail"] == "BULL":
        dip, why = "ALLOWED", "All three durations bullish and cluster QUIET. Still not a ticket."
    else:
        dip, why = "NO", "Mixed durations. Sit."
    if cl == "ACTIVE":
        sentence = (f"ACTIVE cluster, day {last['age']}. {last['n20']:.0f} |z|>=2 days in the last 20, "
                    f"HV20 {last['hv20']*100:.1f}%. Extremes are arriving in a package; don't treat the last red day as an average dip.")
    else:
        sentence = (f"QUIET cluster, day {last['age']}. {last['n20']:.0f} large days in 20, HV20 {last['hv20']*100:.1f}%. "
                    "Quiet weeks also cluster; that is when short premium gets paid, until it doesn't.")
    if last["uso_r20"] >= 0.08:
        sentence += " Oil is bid over 20 days: a supply/geopolitics clause, not a Quad name."
    g126, oil, tlt = last["spy_r126"], last["uso_r20"], last["tlt_r20"]
    quad = {
        "growth": ("Growth impulse strong" if g126 >= 0.08 else "Growth impulse weak" if g126 <= -0.08
                   else "Growth impulse mixed") + " (equity 126d, not GDP)",
        "inflation": ("Inflation tell bid (oil and/or duration offered)" if (oil >= 0.08 or tlt <= -0.04)
                      else "Inflation tell cooling" if (oil <= -0.06 and tlt >= 0.03) else "Inflation tell quiet"),
    }
    q, m, v = last["z_qual"], last["z_mtum"], last["z_vlue"]
    garp = ("GARP-ok" if (q >= 0.3 and m < 1.2 and v < 1.2) else "MOM-only" if (m >= 0.9 and q < 0)
            else "VALUE-only" if (v >= 0.9 and q < 0.2) else "NONE")
    bser, brows = build_baskets(c)
    return {"frame": f, "last": last, "dip": dip, "dip_why": why, "sentence": sentence,
            "quad": quad, "garp": garp, "gauss": gaussian_compare(f["r"]),
            "cards": hedgeye_cards(last), "baskets": brows, "basket_series": bser}


def hedgeye_cards(L: Dict[str, Any]) -> List[Dict[str, str]]:
    """Plain-English dialects vs the SPY cluster. Every sentence is conditional
    on the data it describes (the old page had fixed text on three cards)."""
    quiet = L["cluster"] == "QUIET"
    spy20, hv, tlt20, hyg, uup = L["spy_r20"], L["hv20"], L["tlt_r20"], L["hyg_tlt_r20"], L["uup_r20"]
    sma10, sma20 = L["sma10"], L["sma20"]
    gap = ((sma10 / sma20) - 1) * 100 if sma10 and sma20 else 0.0

    def v(rhyme: bool, collide: bool) -> str:
        return "rhymes" if rhyme else ("collides" if collide else "neutral")

    eq_state = "Soft pullback" if -0.02 <= spy20 < 0 else ("Bear path" if spy20 < -0.02 else "Bull path")
    eq_mean = ("Essentially flat over 20 days: no longer an uptrend, not risk-off." if -0.02 <= spy20 < 0 else
               "SPY paid over 20 days, which fits a QUIET cluster." if spy20 >= 0 else
               "SPY has lost enough over 20 days to read bearish. It confirms ACTIVE only if vol is loud too.")
    vol_mean = ("Compressed realized vol is a QUIET signature." if hv < 0.16 else
                "Realized vol is elevated: the GARCH half of Mandelbrot clustering." if hv >= 0.22 else
                "Realized vol is in the middle band; it does not settle the cluster either way.")
    dur_mean = ("Duration is not being dumped; stress episodes like 2008 usually see TLT bid." if tlt20 > -0.02 else
                "Long bonds are offered. With a firm dollar that is the 2022 rates fork, not flight-to-quality.")
    cr_mean = ("High yield is holding versus Treasuries; a Crisis package would want this tile breaking." if hyg > -0.01 else
               "High yield is lagging Treasuries: credit is confirming stress.")
    usd_mean = ("A firm dollar is the 2022 rates analogue, not the 1970s one." if uup >= 0.01 else
                "A soft dollar is what a 1970s-style inflation read would need." if uup <= -0.01 else
                "The dollar is not taking a side.")
    tr_mean = ("The 10-day average has lost the 20-day. Inside a quiet cluster that is a leak, not a crash."
               if sma10 < sma20 else "Short-term trend still up, which fits a quiet package.")
    return [
        {"title": "Equity path", "state": eq_state, "now": f"SPY 20d {spy20*100:+.1f}%", "meaning": eq_mean,
         "verdict": v((quiet and spy20 >= 0) or (not quiet and spy20 < -0.02), quiet and spy20 < 0)},
        {"title": "Realized vol", "state": f"HV20 {hv*100:.1f}%", "now": "ACTIVE wants HV20 >= 22% or 3 large days in 20",
         "meaning": vol_mean, "verdict": v((quiet and hv < 0.16) or (not quiet and hv >= 0.22), quiet and hv >= 0.22)},
        {"title": "Treasuries", "state": "Duration bid" if tlt20 > -0.02 else "Duration offered",
         "now": f"TLT 20d {tlt20*100:+.1f}%", "meaning": dur_mean,
         "verdict": "collides" if (tlt20 <= -0.02 and not quiet) else ("rhymes" if (tlt20 > -0.01 and quiet) else "neutral")},
        {"title": "Credit", "state": "Credit quiet" if hyg > -0.01 else "Credit stress",
         "now": f"HYG vs TLT 20d {hyg*100:+.1f}%", "meaning": cr_mean,
         "verdict": v((quiet and hyg > -0.01) or (not quiet and hyg <= -0.01), not quiet and hyg > -0.01)},
        {"title": "Dollar", "state": "Dollar firm" if uup >= 0.01 else ("Dollar soft" if uup <= -0.01 else "Dollar mixed"),
         "now": f"UUP 20d {uup*100:+.1f}%", "meaning": usd_mean, "verdict": "neutral"},
        {"title": "Trend rule", "state": "10d below 20d" if sma10 < sma20 else "10d above 20d",
         "now": f"SMA10 vs SMA20 {gap:+.2f}%", "meaning": tr_mean,
         "verdict": v(quiet and sma10 >= sma20, quiet and sma10 < sma20)},
    ]


# ═══════════════════════════════════════════════════════════════════════════
#  NAME STACK
# ═══════════════════════════════════════════════════════════════════════════

def score_name(px: pd.Series, vol_gate: str) -> Optional[Dict[str, Any]]:
    px = px.dropna()
    if len(px) < 280:
        return None
    f = cluster_frame(px, large_k=3.0, hv_on=0.55, hv_off=0.40, vol_gate=vol_gate)
    if f.empty:
        return None
    last_px = float(px.iloc[-1])
    sma = {n_: float(px.rolling(n_).mean().iloc[-1]) for n_ in (15, 63, 252)}
    row = f.iloc[-1]
    return {
        "last": px.index[-1], "px": last_px, "z": _n(row["z"]), "n20": _n(row["n20"]), "n60": _n(row["n60"]),
        "hv20": _n(row["hv20"]), "r20": float(np.log(px.iloc[-1] / px.iloc[-21])),
        "r63": float(np.log(px.iloc[-1] / px.iloc[-64])),
        "trade": "BULL" if last_px >= sma[15] else "BEAR", "trend": "BULL" if last_px >= sma[63] else "BEAR",
        "tail": "BULL" if last_px >= sma[252] else "BEAR",
        "cluster": row["cluster"], "age": int(row["age"]), "frame": f,
    }


def garp_proxy(rec: Dict[str, Any], bench_r63: Dict[str, float]) -> str:
    hv, r63 = rec["hv20"], rec["r63"]
    spy63 = bench_r63.get("SPY", 0.0)
    vs_spy = r63 - spy63
    vs_qual = r63 - bench_r63.get("QUAL", spy63)
    vs_mtum = r63 - bench_r63.get("MTUM", spy63)
    if hv >= 0.70:
        return "MOM-only" if vs_spy > 0.04 else "NONE"
    if vs_qual >= -0.02 and vs_mtum < 0.08 and vs_spy > -0.04 and hv < 0.45:
        return "GARP-ok"
    if vs_mtum >= 0.06 and vs_qual < -0.03:
        return "MOM-only"
    if vs_spy < -0.06 and hv < 0.35:
        return "VALUE-only"
    return "NONE"


def dip_flag(rec: Dict[str, Any]) -> str:
    if rec.get("status") != "OK" or rec.get("cluster") == "ACTIVE":
        return "NO"
    if rec["trade"] == rec["trend"] == rec["tail"] == "BULL":
        return "ALLOWED"
    if rec["trade"] == "BEAR" and rec["trend"] == "BULL" and rec["tail"] == "BULL":
        return "MAYBE"
    return "NO"


def build_name_stack(uni: pd.DataFrame, bars: Dict[str, pd.DataFrame], bench_bars: Dict[str, pd.DataFrame],
                     refuse: set, px_min: float, px_max: float, mcap_min: float,
                     vol_gate: str) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    bench_r63 = {t: float(np.log(df["close"].iloc[-1] / df["close"].iloc[-64]))
                 for t, df in bench_bars.items() if len(df) > 64}
    rows, frames = [], {}
    for r in uni.itertuples():
        t = r.ticker
        base = {"ticker": t, "name": r.name, "industry": r.industry, "theme": r.theme, "status": "OK", "why": ""}
        if t in refuse:
            base.update(status="REFUSE", why="Refuse list. Do not express.")
        elif _n(r.last, 0) and not (px_min <= _n(r.last) <= px_max):
            base.update(status="SKIP", why=f"Last {_n(r.last):.2f} outside ${px_min:.0f}-{px_max:.0f}")
        elif _n(r.mcap, 0) and _n(r.mcap) < mcap_min:
            base.update(status="SKIP", why="Market cap under the floor")
        elif t not in bars:
            base.update(status="MISS", why="No daily history")
        else:
            sc = score_name(bars[t]["close"], vol_gate)
            if sc is None:
                base.update(status="MISS", why="Under 280 sessions of history")
            else:
                frames[t] = sc.pop("frame")
                base.update(sc)
                base["garp"] = garp_proxy(base, bench_r63)
        base["dip"] = dip_flag(base)
        rows.append(base)
    df = pd.DataFrame(rows)
    for col in ("cluster", "trade", "trend", "tail", "garp"):
        if col not in df.columns:
            df[col] = ""
    ud = {"BULL": "U", "BEAR": "D"}
    df["ttt"] = ["".join(ud.get(str(x), "") for x in (a, b, c)) for a, b, c in
                 zip(df["trade"].fillna(""), df["trend"].fillna(""), df["tail"].fillna(""))]
    order = {"OK": 0, "REFUSE": 1, "SKIP": 2, "MISS": 3}
    df["_o"] = df["status"].map(order)
    df = df.sort_values(["_o", "cluster", "ticker"], ascending=[True, True, True]).drop(columns="_o")
    return df.reset_index(drop=True), frames


# ═══════════════════════════════════════════════════════════════════════════
#  STRIKE / HIT  (per-name physical-measure touch vs finish)
# ═══════════════════════════════════════════════════════════════════════════

HIT_H = [5, 10, 21, 45]
HIT_K = [0.01, 0.02, 0.03, 0.05]
HIT_STEP = 5


def gbm_term(b: float, side: str, nu: float, sig: float, h: int) -> float:
    """P(close at h beyond the barrier) with log drift nu (not arithmetic mu)."""
    T = h / 252.0
    if sig <= 0:
        return float("nan")
    k = math.log(1 + b) if side == "UP" else math.log(1 - b)
    x = (k - nu * T) / (sig * math.sqrt(T))
    return float(1 - _ncdf(x)) if side == "UP" else float(_ncdf(x))


def gbm_hit(b: float, side: str, nu: float, sig: float, h: int) -> float:
    """P(touch the barrier within h days), Brownian motion with log drift nu."""
    T = h / 252.0
    if sig <= 0:
        return float("nan")
    B = math.log(1 + b) if side == "UP" else math.log(1 - b)
    sT = sig * math.sqrt(T)
    try:
        e = math.exp(2 * nu * B / sig ** 2)
    except OverflowError:
        e = float("inf")
    if B > 0:
        surv = _ncdf((B - nu * T) / sT) - e * _ncdf((-B - nu * T) / sT)
    else:
        surv = _ncdf((-B + nu * T) / sT) - e * _ncdf((B + nu * T) / sT)
    return float(np.clip(1 - surv, 0, 1))


def hit_cards(tk: str, ohlc: pd.DataFrame, frame: pd.DataFrame, drift: str = "zero") -> Optional[Dict[str, Any]]:
    close = ohlc["close"]
    sma252 = close.rolling(252).mean()
    idx = frame.index[sma252.reindex(frame.index).notna().to_numpy()]
    if len(idx) < 200:
        return None
    c = close.reindex(idx).to_numpy(float)
    hi = ohlc["high"].reindex(idx).to_numpy(float)
    lo = ohlc["low"].reindex(idx).to_numpy(float)
    clus = frame["cluster"].reindex(idx).to_numpy()
    now = clus[-1]
    L, maxh = len(idx), max(HIT_H)
    starts = np.arange(0, L - maxh - 1, HIT_STEP)
    match = clus[starts] == now
    r = np.log(pd.Series(c)).diff().dropna()
    hv = float(frame["hv20"].iloc[-1])
    rs = np.log(hi[-20:] / lo[-20:]) ** 2
    park = float(np.sqrt(np.nanmean(rs) / (4 * math.log(2))) * math.sqrt(252))
    nu = float(r.mean() * 252) if drift == "historical" else 0.0
    cards = []
    for h in HIT_H:
        W_hi = np.lib.stride_tricks.sliding_window_view(hi[1:], h)
        W_lo = np.lib.stride_tricks.sliding_window_view(lo[1:], h)
        fmax = np.nanmax(W_hi[starts], axis=1)
        fmin = np.nanmin(W_lo[starts], axis=1)
        s0 = c[starts]
        up, dn, term = fmax / s0 - 1, 1 - fmin / s0, c[starts + h] / s0 - 1
        for regime, m in (("ALL", np.ones_like(match, dtype=bool)), ("MATCH", match)):
            n = int(m.sum())
            if n < 12:
                continue
            for b in HIT_K:
                for side, hit, trm in (("UP", up[m] >= b, term[m] >= b), ("DN", dn[m] >= b, term[m] <= -b)):
                    n_eff = max(1.0, n * min(1.0, HIT_STEP / h))
                    ph = float(hit.mean())
                    ci = wilson(ph * n_eff, n_eff)
                    cards.append({"t": tk, "regime": regime, "h": h, "k": b, "side": side, "n": n,
                                  "n_eff": round(n_eff, 1), "p_hit": ph, "p_term": float(trm.mean()),
                                  "ci_lo": ci[0], "ci_hi": ci[1],
                                  "gbm_hit": gbm_hit(b, side, nu, hv, h), "gbm_term": gbm_term(b, side, nu, hv, h),
                                  "gbm_park": gbm_hit(b, side, nu, park, h)})
    return {"t": tk, "cluster": now, "hv20": hv, "park": park, "nu": nu, "cards": cards}


def build_hits(tickers: List[str], bars: Dict[str, pd.DataFrame], frames: Dict[str, pd.DataFrame],
               drift: str) -> pd.DataFrame:
    rows = []
    for tk in tickers:
        if tk not in bars or tk not in frames:
            continue
        res = hit_cards(tk, bars[tk], frames[tk], drift)
        if res:
            rows.extend(res["cards"])
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
#  CLIMATE STRIP (regime chip, factor weather, lab)
# ═══════════════════════════════════════════════════════════════════════════

LABELS = ("STEADY", "WOI", "CRISIS", "INFLATION")
Z_WIN, HV_WIN, HYST, CRISIS_FAST = 252, 20, 3, 2
GMM_COLS = ["z_equity", "z_size", "z_growth", "z_tech", "z_rates", "z_credit", "z_dollar", "z_vol"]


def _nn(v, default=np.nan) -> float:
    return _n(v, default)


def robust_z(s: pd.Series, win: int = Z_WIN) -> pd.Series:
    med = s.rolling(win, min_periods=win // 2).median()
    mad = (s - med).abs().rolling(win, min_periods=win // 2).median()
    return (s - med) / (1.4826 * mad.replace(0, np.nan))


def _ret_n(x: pd.Series, n: int) -> pd.Series:
    return x / x.shift(n) - 1.0


def climate_features(closes: pd.DataFrame) -> pd.DataFrame:
    need = ["SPY", "QQQ", "IWM", "SMH", "TLT", "HYG", "IEF", "UUP"]
    missing = [t for t in need if t not in closes.columns]
    if missing:
        raise ValueError(f"Climate strip needs {need}; missing {missing}")
    c = closes.dropna(subset=need).copy()
    f = pd.DataFrame(index=c.index)
    f["SPY"] = c["SPY"]
    for n_ in (1, 5, 20, 60, 126):
        f[f"spy_r{n_}"] = _ret_n(c["SPY"], n_)
    f["tlt_r5"], f["tlt_r20"], f["uup_r20"] = _ret_n(c["TLT"], 5), _ret_n(c["TLT"], 20), _ret_n(c["UUP"], 20)
    f["hv20"] = np.log(c["SPY"]).diff().rolling(HV_WIN).std() * math.sqrt(252)
    f["sma10"], f["sma20"] = c["SPY"].rolling(10).mean(), c["SPY"].rolling(20).mean()
    for key, num, den in (("size", "IWM", "SPY"), ("growth", "QQQ", "SPY"), ("tech", "SMH", "QQQ"),
                          ("credit", "HYG", "IEF")):
        f[f"{key}_r20"] = _ret_n(c[num] / c[den], 20)
    if "VIXY" in c.columns:
        f["vixy_r20"] = _ret_n(c["VIXY"], 20)
        f["z_vixy"] = robust_z(f["vixy_r20"])
    f["z_equity"], f["z_size"] = robust_z(f["spy_r20"]), robust_z(f["size_r20"])
    f["z_growth"], f["z_tech"] = robust_z(f["growth_r20"]), robust_z(f["tech_r20"])
    f["z_rates"], f["z_credit"] = robust_z(f["tlt_r20"]), robust_z(f["credit_r20"])
    f["z_dollar"], f["z_vol"] = robust_z(f["uup_r20"]), robust_z(f["hv20"])
    f["cross_15"] = (f["sma10"] > f["sma20"]).astype(int).diff().abs().rolling(15).sum()
    for num, den, key in (("MTUM", "SPY", "mom"), ("QUAL", "SPY", "qual"), ("VLUE", "SPY", "value"),
                          ("USMV", "SPY", "lowvol"), ("LQD", "HYG", "igjunk"), ("IEF", "TLT", "curve"),
                          ("TIP", "IEF", "breakeven"), ("EFA", "SPY", "intl"), ("EEM", "EFA", "em"),
                          ("IWM", "QUAL", "sizequal"), ("VLUE", "MTUM", "valmom"), ("QUAL", "USMV", "qualdef"),
                          ("MTUM", "USMV", "momdef")):
        if num in c.columns and den in c.columns:
            f[f"{key}_r20"] = _ret_n(c[num] / c[den], 20)
            f[f"z_{key}"] = robust_z(f[f"{key}_r20"])
    if "mom_r20" in f and "value_r20" in f:
        f["vm_gap"] = f["value_r20"] - f["mom_r20"]
        f["z_vm_gap"] = robust_z(f["vm_gap"])
    if "qual_r20" in f and "size_r20" in f:
        f["qs_gap"] = f["qual_r20"] - f["size_r20"]
        f["z_qs_gap"] = robust_z(f["qs_gap"])
    for t, k in (("DBC", "dbc"), ("GLD", "gld"), ("USO", "uso")):
        if t in c.columns:
            f[f"{k}_r20"] = _ret_n(c[t], 20)
            f[f"z_{k}"] = robust_z(f[f"{k}_r20"])
    return f


def raw_scores(row: pd.Series) -> Dict[str, float]:
    spy5, spy20 = _nn(row.get("spy_r5")), _nn(row.get("spy_r20"))
    tlt5, tlt20 = _nn(row.get("tlt_r5")), _nn(row.get("tlt_r20"))
    z_vol, z_credit, z_size = _nn(row.get("z_vol")), _nn(row.get("z_credit")), _nn(row.get("z_size"))
    z_growth, z_tech, z_dollar = _nn(row.get("z_growth")), _nn(row.get("z_tech")), _nn(row.get("z_dollar"))
    vol_proxy = max(z_vol, _n(row.get("z_vixy"), 0.0))
    zs = [_nn(row.get("z_equity")), z_size, z_growth, z_tech, _nn(row.get("z_rates")), z_credit, z_dollar, z_vol]
    max_abs = np.nanmax(np.abs(zs)) if np.isfinite(zs).any() else np.nan
    crisis = 0.0
    crisis += 2 if spy5 <= -0.03 else (1 if spy5 <= -0.015 else 0)
    crisis += 2 if vol_proxy >= 1.5 else (1 if vol_proxy >= 0.8 else 0)
    crisis += 1 if z_credit <= -1 else 0
    crisis += 1 if z_size <= -1 else 0
    crisis += 1 if (tlt5 > 0 and spy5 < 0) else 0
    woi = 0.0
    woi += 2 if (spy20 >= 0 and vol_proxy >= 0.5) else 0
    woi += 1 if (z_growth >= 0.8 or z_tech >= 0.8) else 0
    woi += 1 if _n(row.get("cross_15")) >= 3 else 0
    hv = _n(row.get("hv20"))
    woi += 1 if 0.15 <= hv <= 0.25 else 0
    woi -= 2 if spy5 <= -0.03 else 0
    woi += 1 if (_n(row.get("z_mom")) >= 0.8 and vol_proxy >= 0.5) else 0
    infl = 0.0
    infl += 2 if tlt20 <= -0.04 else 0
    infl += 1 if (spy20 <= 0 and tlt20 <= 0) else 0
    infl += 1 if abs(z_dollar) >= 1 else 0
    infl += 1 if (_n(row.get("z_breakeven")) >= 1 or _n(row.get("z_dbc")) >= 1) else 0
    steady = 0.0
    steady += 2 if (z_vol <= 0 and abs(z_credit) < 0.7) else 0
    steady += 1 if max_abs < 2 else 0
    steady += 1 if z_vol <= 0 else 0
    steady -= 2 if crisis >= 2 else 0
    return {"STEADY": max(steady, 0.0), "WOI": max(woi, 0.0), "CRISIS": max(crisis, 0.0), "INFLATION": max(infl, 0.0)}


def score_share(raw: Dict[str, float], tau: float = 1.0) -> Dict[str, float]:
    """Softmax of integer checklist points. Displayed as score share, not probability."""
    xs = np.array([raw[k] for k in LABELS], dtype=float)
    if np.nansum(xs) <= 0:
        return {k: 0.25 for k in LABELS}
    xs = xs / max(tau, 1e-6)
    e = np.exp(np.clip(xs - np.nanmax(xs), -20, 20))
    e /= e.sum()
    return {k: float(e[i]) for i, k in enumerate(LABELS)}


def annotations(row: pd.Series) -> Dict[str, str]:
    spy20, z_vol, tlt20 = _n(row.get("spy_r20")), _n(row.get("z_vol")), _n(row.get("tlt_r20"))
    sma10, sma20 = _nn(row.get("sma10")), _nn(row.get("sma20"))
    if _n(row.get("spy_r5")) <= -0.03 or spy20 < -0.02:
        eq = "EQ-BEAR"
    else:
        eq = "EQ-BULL" if spy20 >= 0 else "EQ-BEAR"
    zd = _n(row.get("z_dollar"))
    if _n(row.get("cross_15")) >= 3:
        trend = "TR-CHOP"
    elif sma10 == sma10 and sma20 == sma20:
        trend = "TR-UP" if sma10 > sma20 else "TR-DOWN"
    else:
        trend = "TR-CHOP"
    return {"eq": eq, "vol": "VOL-HIGH" if z_vol >= 0.8 else "VOL-LOW",
            "dur": "DUR-OFF" if tlt20 <= -0.02 else "DUR-BID",
            "credit": "CR-STRESS" if _n(row.get("z_credit")) <= -0.8 else "CR-QUIET",
            "usd": "USD-UP" if zd >= 0.4 else ("USD-DOWN" if zd <= -0.4 else "USD-FLAT"), "trend": trend}


def climate_cards(row: pd.Series, ann: Dict[str, str], sticky: str) -> List[Dict[str, str]]:
    spy20, spy5, hv = _n(row.get("spy_r20")), _n(row.get("spy_r5")), _n(row.get("hv20"))
    z_vol, tlt20, cr20 = _n(row.get("z_vol")), _n(row.get("tlt_r20")), _n(row.get("credit_r20"))
    uup20, zd = _n(row.get("uup_r20")), _n(row.get("z_dollar"))
    sma10, sma20 = _n(row.get("sma10")), _n(row.get("sma20"))
    gap = ((sma10 / sma20) - 1) * 100 if sma10 and sma20 else 0.0

    def verdict(rh, co):
        return "rhymes" if rh else ("collides" if co else "neutral")

    return [
        {"title": "Equity path",
         "state": "Soft pullback" if -0.02 <= spy20 < 0 else ("Bear path" if ann["eq"] == "EQ-BEAR" else "Bull path"),
         "now": f"SPY 20d {spy20*100:+.1f}%, 5d {spy5*100:+.1f}%",
         "meaning": ("Essentially flat over 20 days: read it as no longer an uptrend, not as risk-off."
                     if -0.02 < spy20 < 0 else
                     "SPY is up over 20 days." if spy20 >= 0 else
                     "SPY has lost enough to read as the weaker equity state; it rhymes with Crisis only if vol and credit also break."),
         "verdict": verdict((sticky == "STEADY" and ann["eq"] == "EQ-BULL") or (sticky == "CRISIS" and ann["eq"] == "EQ-BEAR")
                            or (sticky == "WOI" and ann["eq"] == "EQ-BULL"), sticky == "STEADY" and ann["eq"] == "EQ-BEAR")},
        {"title": "Realized vol",
         "state": ("Quiet tape" if ann["vol"] == "VOL-LOW" else "Loud tape") + f", HV20 {hv*100:.1f}%",
         "now": f"HV20 z {z_vol:+.2f}; VOL-HIGH needs z >= +0.8",
         "meaning": (f"Realized vol ({hv*100:.0f}% annualized) is not elevated versus the last year, a Steady signature."
                     if ann["vol"] == "VOL-LOW" else
                     f"Realized vol ({hv*100:.0f}% annualized) is elevated versus the last year; necessary for Crisis or WOI, not sufficient."),
         "verdict": verdict((sticky == "STEADY" and ann["vol"] == "VOL-LOW") or (sticky in ("WOI", "CRISIS") and ann["vol"] == "VOL-HIGH"),
                            sticky == "STEADY" and ann["vol"] == "VOL-HIGH")},
        {"title": "Treasuries", "state": "Duration bid" if ann["dur"] == "DUR-BID" else "Duration offered",
         "now": f"TLT 20d {tlt20*100:+.1f}%",
         "meaning": ("Bonds have not been dumped; a 2008-style Crisis usually sees TLT bid." if ann["dur"] == "DUR-BID" else
                     "Long bonds are selling off. With heavy equity and a firm dollar that is the 2022 fork."),
         "verdict": verdict((sticky == "CRISIS" and ann["dur"] == "DUR-BID") or (sticky == "INFLATION" and ann["dur"] == "DUR-OFF"),
                            sticky == "CRISIS" and ann["dur"] == "DUR-OFF")},
        {"title": "Credit", "state": "Credit quiet" if ann["credit"] == "CR-QUIET" else "Credit stress",
         "now": f"HYG vs IEF 20d {cr20*100:+.1f}%",
         "meaning": ("High yield is holding versus duration; a Crisis chip without this tile breaking is unconfirmed."
                     if ann["credit"] == "CR-QUIET" else "High yield is breaking versus duration: credit confirms stress."),
         "verdict": verdict(sticky == "STEADY" and ann["credit"] == "CR-QUIET", sticky == "CRISIS" and ann["credit"] == "CR-QUIET")},
        {"title": "Dollar",
         "state": {"USD-UP": "Dollar firm", "USD-DOWN": "Dollar soft"}.get(ann["usd"], "Dollar mixed"),
         "now": f"UUP 20d {uup20*100:+.1f}%, z {zd:+.2f}",
         "meaning": ("A firm dollar is the 2022 rates analogue, not the 1970s one." if ann["usd"] == "USD-UP" else
                     "A soft dollar is what a 1970s-style inflation read needs." if ann["usd"] == "USD-DOWN" else
                     "The dollar is not taking a side."),
         "verdict": "rhymes" if sticky == "INFLATION" else "neutral"},
        {"title": "Trend rule",
         "state": {"TR-DOWN": "10d below 20d", "TR-UP": "10d above 20d"}.get(ann["trend"], "Averages chopping"),
         "now": f"SMA10 vs SMA20 {gap:+.2f}%",
         "meaning": ("The short average has lost the longer one (a regime-aware trend flip, per Zakamulin). With quiet vol it is a leak, not a crash."
                     if ann["trend"] == "TR-DOWN" else
                     "Short-term trend still up." if ann["trend"] == "TR-UP" else "The 10/20 cross has flipped 3+ times in 15 sessions."),
         "verdict": verdict(sticky == "STEADY" and ann["trend"] == "TR-UP", sticky == "STEADY" and ann["trend"] == "TR-DOWN")},
    ]


def turbulence_pct(f: pd.DataFrame, win: int = Z_WIN) -> pd.Series:
    """Kritzman-Li Mahalanobis distance of the 8-z vector vs the trailing year,
    expressed as a trailing-year percentile."""
    x = f[GMM_COLS].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    out = np.full(len(x), np.nan)
    for i in range(win // 2, len(x)):
        sl = x[max(0, i - win):i]
        sl = sl[~np.isnan(sl).any(axis=1)]
        if len(sl) < 40 or np.isnan(x[i]).any():
            continue
        d = x[i] - sl.mean(axis=0)
        out[i] = float(d @ np.linalg.pinv(np.cov(sl, rowvar=False)) @ d)
    s = pd.Series(out, index=f.index)
    return s.rolling(win, min_periods=win // 2).apply(
        lambda w: pd.Series(w).rank(pct=True).iloc[-1] if np.isfinite(w[-1]) else np.nan, raw=True)


def walk_hysteresis(f: pd.DataFrame) -> pd.DataFrame:
    recs = []
    sticky, age, pending, pending_n, prev = "MIXED", 0, None, 0, "MIXED"
    for dt, row in f.dropna(subset=["z_vol", "z_equity", "hv20", "spy_r5"]).iterrows():
        raw = raw_scores(row)
        prob = score_share(raw)
        top = max(prob, key=prob.get)
        ptop = prob[top]
        vol_proxy = max(_n(row.get("z_vol")), _n(row.get("z_vixy")))
        fast = _n(row.get("spy_r5")) <= -0.04 and vol_proxy >= 2.0
        cand = top if ptop >= 0.55 else "MIXED"
        if sticky == "MIXED":
            if cand != "MIXED":
                pending, pending_n = (cand, pending_n + 1) if pending == cand else (cand, 1)
                need = CRISIS_FAST if (cand == "CRISIS" and fast) else HYST
                if pending_n >= need:
                    prev, sticky, age, pending, pending_n = sticky, cand, 1, None, 0
                else:
                    age += 1
            else:
                pending, pending_n = None, 0
                age += 1
        else:
            p_cur = prob.get(sticky, 0.0)
            rival = cand if cand not in (sticky, "MIXED") else None
            if fast and top == "CRISIS" and sticky != "CRISIS":
                pending, pending_n = ("CRISIS", pending_n + 1) if pending == "CRISIS" else ("CRISIS", 1)
                if pending_n >= CRISIS_FAST:
                    prev, sticky, age, pending, pending_n = sticky, "CRISIS", 1, None, 0
                else:
                    age += 1
            elif rival or p_cur < 0.35:
                new = rival or "MIXED"
                pending, pending_n = (new, pending_n + 1) if pending == new else (new, 1)
                if pending_n >= HYST:
                    prev, sticky, age, pending, pending_n = sticky, new, 1, None, 0
                else:
                    age += 1
            else:
                pending, pending_n = None, 0
                age += 1
        recs.append({"date": dt, "sticky": sticky, "age": age, "raw_top": top, "ptop": ptop, "prev": prev,
                     **{f"p_{k}": prob[k] for k in LABELS}, **{f"raw_{k}": raw[k] for k in LABELS},
                     **annotations(row)})
    return pd.DataFrame(recs).set_index("date")


# ---- lab: causal GMM (Two Sigma-style 4 regimes) --------------------------

def _log_diag_mvn(X, mu, var):
    var = np.clip(var, 1e-4, 1e4)
    d = X - mu
    return -0.5 * (np.sum(np.log(2 * np.pi * var)) + np.sum(d * d / var, axis=1))


def fit_gmm_diag(X, k=4, n_iter=18):
    n, _ = X.shape
    order = np.argsort(X[:, 0])
    cuts = np.linspace(0, n - 1, k + 1).astype(int)
    mu = np.stack([X[order[cuts[i]:max(cuts[i + 1], cuts[i] + 1)]].mean(axis=0) for i in range(k)])
    var = np.tile(X.var(axis=0) + 0.15, (k, 1))
    pi = np.ones(k) / k
    for _ in range(n_iter):
        logp = np.stack([_log_diag_mvn(X, mu[j], var[j]) + np.log(pi[j] + 1e-12) for j in range(k)], axis=1)
        logp -= logp.max(axis=1, keepdims=True)
        r = np.exp(logp)
        r /= r.sum(axis=1, keepdims=True) + 1e-12
        nk = r.sum(axis=0) + 1e-6
        pi = nk / nk.sum()
        mu = (r.T @ X) / nk[:, None]
        for j in range(k):
            var[j] = (r[:, j][:, None] * (X - mu[j]) ** 2).sum(axis=0) / nk[j] + 0.12
    return pi, mu, var


def pin_gmm_labels(mu: np.ndarray) -> List[str]:
    left = set(range(len(mu)))
    labels = [""] * len(mu)
    for name, score, pick in (("CRISIS", mu[:, 0] + mu[:, 5] - 0.6 * mu[:, 7], min),
                              ("INFLATION", mu[:, 4] - 0.4 * np.abs(mu[:, 6]), min),
                              ("STEADY", mu[:, 7], min)):
        j = int(pick(left, key=lambda i: score[i]))
        labels[j] = name
        left.remove(j)
    labels[left.pop()] = "WOI"
    return labels


def gmm_predict(X, pi, mu, var, names):
    logp = np.stack([_log_diag_mvn(X, mu[j], var[j]) + np.log(pi[j] + 1e-12) for j in range(len(names))], axis=1)
    logp -= logp.max(axis=1, keepdims=True)
    r = np.exp(logp)
    r /= r.sum(axis=1, keepdims=True) + 1e-12
    return np.array([names[j] for j in r.argmax(axis=1)], dtype=object), r


def walk_gmm_causal(f: pd.DataFrame, gmm_min: int = 252, refit: int = 21) -> pd.DataFrame:
    x = f[GMM_COLS].replace([np.inf, -np.inf], np.nan).dropna()
    X, n = x.to_numpy(float), len(x)
    lab = np.array(["MIXED"] * n, dtype=object)
    pmax = np.full(n, np.nan)
    peek = np.array(["MIXED"] * n, dtype=object)
    if n < gmm_min + 10:
        return pd.DataFrame({"gmm": lab, "gmm_peek": peek, "gmm_p": pmax}, index=x.index)
    pi_p, mu_p, var_p = fit_gmm_diag(X)
    peek, _ = gmm_predict(X, pi_p, mu_p, var_p, pin_gmm_labels(mu_p))
    model, last = None, -10 ** 9
    for t in range(gmm_min, n):
        if model is None or t - last >= refit:
            pi, mu, var = fit_gmm_diag(X[:t])
            model, last = (pi, mu, var, pin_gmm_labels(mu)), t
        labs, r = gmm_predict(X[t:t + 1], *model)
        lab[t], pmax[t] = labs[0], float(r.max())
    return pd.DataFrame({"gmm": lab, "gmm_peek": peek, "gmm_p": pmax}, index=x.index)


# ---- lab: Hamilton 2-state HMM (pure-Python scaled recursions) -------------

def _emis(y, mu, sig):
    b0 = np.exp(-0.5 * ((y - mu[0]) / sig[0]) ** 2) / sig[0]
    b1 = np.exp(-0.5 * ((y - mu[1]) / sig[1]) ** 2) / sig[1]
    m = np.maximum(np.maximum(b0, b1), 1e-300)
    return (b0 / m).tolist(), (b1 / m).tolist()


def fit_hmm2(y: np.ndarray, n_iter: int = 16) -> Dict[str, Any]:
    y = np.asarray(y, float)
    m = np.nanmedian(y)
    mu = np.array([np.nanmean(y[y <= m]), np.nanmean(y[y > m])])
    sig = np.clip(np.nan_to_num(np.array([np.nanstd(y[y <= m]), np.nanstd(y[y > m])]), nan=np.nanstd(y) or 0.01), 1e-5, 10)
    P = [[0.94, 0.06], [0.06, 0.94]]
    n = len(y)
    for _ in range(n_iter):
        b0, b1 = _emis(y, mu, sig)
        a0, a1, sc = [0.0] * n, [0.0] * n, [1.0] * n
        x0, x1 = 0.5 * b0[0], 0.5 * b1[0]
        s = x0 + x1 or 1e-300
        a0[0], a1[0], sc[0] = x0 / s, x1 / s, s
        for t in range(1, n):
            p0 = a0[t - 1] * P[0][0] + a1[t - 1] * P[1][0]
            p1 = a0[t - 1] * P[0][1] + a1[t - 1] * P[1][1]
            x0, x1 = p0 * b0[t], p1 * b1[t]
            s = x0 + x1 or 1e-300
            a0[t], a1[t], sc[t] = x0 / s, x1 / s, s
        be0, be1 = [1.0] * n, [1.0] * n
        xi = [[0.0, 0.0], [0.0, 0.0]]
        for t in range(n - 2, -1, -1):
            u0, u1 = b0[t + 1] * be0[t + 1], b1[t + 1] * be1[t + 1]
            c = sc[t + 1]
            be0[t] = (P[0][0] * u0 + P[0][1] * u1) / c
            be1[t] = (P[1][0] * u0 + P[1][1] * u1) / c
            e00, e01 = a0[t] * P[0][0] * u0, a0[t] * P[0][1] * u1
            e10, e11 = a1[t] * P[1][0] * u0, a1[t] * P[1][1] * u1
            tot = e00 + e01 + e10 + e11 or 1e-300
            xi[0][0] += e00 / tot; xi[0][1] += e01 / tot
            xi[1][0] += e10 / tot; xi[1][1] += e11 / tot
        g0 = np.array(a0) * np.array(be0)
        g1 = np.array(a1) * np.array(be1)
        tot = g0 + g1
        g0, g1 = g0 / tot, g1 / tot
        for i in (0, 1):
            rs = xi[i][0] + xi[i][1] or 1e-300
            P[i] = [min(max(xi[i][0] / rs, 0.02), 0.98), 0.0]
            P[i][1] = 1 - P[i][0]
        for s_, w in ((0, g0), (1, g1)):
            sw = w.sum() + 1e-8
            mu[s_] = float((w * y).sum() / sw)
            sig[s_] = float(np.sqrt((w * (y - mu[s_]) ** 2).sum() / sw) + 1e-5)
    return {"mu": mu.copy(), "sig": sig.copy(), "P": [row[:] for row in P]}


def walk_hmm2(series: pd.Series, low_name: str, high_name: str, pin: str,
              hmm_min: int = 252, refit: int = 21, tail: int = 300) -> pd.DataFrame:
    """Causal walk: refit every `refit` sessions on data up to t-1, filter forward.
    Labels are only produced for the last `tail` sessions (all the lab uses);
    the refit schedule keeps the same phase as a full walk."""
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    y, n = s.to_numpy(float), len(s)
    lab = np.array(["NA"] * n, dtype=object)
    p_hi = np.full(n, np.nan)
    if n < hmm_min + 10:
        return pd.DataFrame({"state": lab, "p_high": p_hi}, index=s.index)
    t_start = max(hmm_min, n - tail)
    t_fit = hmm_min + ((t_start - hmm_min) // refit) * refit
    mdl, a = None, None
    for t in range(t_fit, n):
        if mdl is None or (t - t_fit) % refit == 0:
            mdl = fit_hmm2(y[:t])
            b0, b1 = _emis(y[:t + 1], mdl["mu"], mdl["sig"])
            P = mdl["P"]
            a = [0.5 * b0[0], 0.5 * b1[0]]
            tot = sum(a) or 1e-300
            a = [a[0] / tot, a[1] / tot]
            for k in range(1, t + 1):
                p0 = a[0] * P[0][0] + a[1] * P[1][0]
                p1 = a[0] * P[0][1] + a[1] * P[1][1]
                x0, x1 = p0 * b0[k], p1 * b1[k]
                tot = x0 + x1 or 1e-300
                a = [x0 / tot, x1 / tot]
        else:
            b0, b1 = _emis(y[t:t + 1], mdl["mu"], mdl["sig"])
            P = mdl["P"]
            p0 = a[0] * P[0][0] + a[1] * P[1][0]
            p1 = a[0] * P[0][1] + a[1] * P[1][1]
            x0, x1 = p0 * b0[0], p1 * b1[0]
            tot = x0 + x1 or 1e-300
            a = [x0 / tot, x1 / tot]
        if t < t_start:
            continue
        if pin == "mean_low_is_bad":
            bad = int(np.argmin(mdl["mu"]))
            lab[t] = low_name if a[bad] >= 0.55 else high_name
            p_hi[t] = 1.0 - a[bad]
        else:
            hi = int(np.argmax(mdl["mu"]))
            lab[t] = high_name if a[hi] >= 0.55 else low_name
            p_hi[t] = a[hi]
    return pd.DataFrame({"state": lab, "p_high": p_hi}, index=s.index)


def walk_kritzman(f: pd.DataFrame) -> pd.DataFrame:
    recs, turb, infl, growth = [], "NORMAL", "NORMAL", "NORMAL"
    pt = pi = pg = 0
    for dt, row in f.iterrows():
        tp = _n(row.get("turb_pct"))
        i_on = _n(row.get("tlt_r20")) <= -0.04 or _n(row.get("z_breakeven")) >= 1.0 or _n(row.get("z_dbc")) >= 1.2
        i_off = _n(row.get("tlt_r20")) > -0.02 and _n(row.get("z_breakeven")) < 0.5 and _n(row.get("z_dbc")) < 0.6
        g126 = _n(row.get("spy_r126"))
        g_tgt = "WEAK" if g126 <= -0.08 else ("STRONG" if g126 >= 0.12 else "NORMAL")
        if turb == "NORMAL":
            pt = pt + 1 if tp >= 0.90 else 0
            if pt >= 2:
                turb, pt = "EVENT", 0
        else:
            pt = pt + 1 if tp < 0.75 else 0
            if pt >= 2:
                turb, pt = "NORMAL", 0
        if infl == "NORMAL":
            pi = pi + 1 if i_on else 0
            if pi >= 2:
                infl, pi = "EVENT", 0
        else:
            pi = pi + 1 if i_off else 0
            if pi >= 2:
                infl, pi = "NORMAL", 0
        if g_tgt == growth:
            pg = 0
        else:
            pg += 1
            if pg >= 2:
                growth, pg = g_tgt, 0
        recs.append({"date": dt, "k_turb": turb, "k_infl": infl, "k_growth": growth})
    return pd.DataFrame(recs).set_index("date")


def _flips(s: pd.Series) -> int:
    x = s.dropna().astype(str)
    return int((x != x.shift(1)).sum() - 1) if len(x) > 1 else 0


def climate_sentence(sticky, age, prev, row, ann, turb_on, term) -> Tuple[str, str]:
    mom, qual = _n(row.get("z_mom")), _n(row.get("z_qual"))
    eq, vol, dur, cr, usd, trend = (ann[k] for k in ("eq", "vol", "dur", "credit", "usd", "trend"))
    rhyme, clause = "collision", "checklist label in force; annotations are mixed. Read the two loudest tiles."
    if sticky == "STEADY" and eq == "EQ-BULL" and vol == "VOL-LOW" and cr == "CR-QUIET" and trend == "TR-UP":
        rhyme, clause = "rhyme", "quiet uptrend: no factor in a large drawdown."
        if age <= 5 and prev == "CRISIS":
            clause = "rebound inside a Steady chip right after Crisis. Treat it as early."
    elif sticky == "STEADY" and vol == "VOL-LOW" and trend == "TR-DOWN":
        clause = "Steady chip under a 10/20 breakdown with contained vol. Not a high-vol bear; don't rename it Crisis."
        if mom < -0.5:
            clause += " Momentum is lagging SPY too, so the leak has a style witness."
        if qual > 0.3 and _n(row.get("z_size")) < -0.8:
            clause += " Quality holding while size fades is a narrow tape, not a crash."
    elif sticky == "STEADY" and eq == "EQ-BEAR" and vol == "VOL-LOW":
        clause = "slow leak: contained vol, equity state flipped. Not Crisis."
    elif sticky == "STEADY" and turb_on:
        clause = "turbulence event inside a Steady label. Uncharacteristic cross-section; wait for hysteresis."
    elif sticky == "WOI" and eq == "EQ-BULL" and vol == "VOL-HIGH":
        rhyme = "rhyme"
        clause = ("WOI right after Crisis: rebound fragility." if prev == "CRISIS"
                  else "fragile melt-up: equity paying with elevated vol.")
    elif sticky == "WOI" and eq == "EQ-BEAR":
        clause = "WOI with bear equity should not last; WOI has a positive equity mean."
    elif sticky == "CRISIS" and dur == "DUR-OFF" and usd == "USD-UP":
        clause = "Crisis mechanics on a rates shock. Duration is not the hedge (2022 texture)."
    elif sticky == "CRISIS" and cr == "CR-QUIET":
        clause = "Crisis chip without credit confirmation. Name the miss."
    elif sticky == "CRISIS":
        rhyme, clause = "rhyme", "flight-to-quality cluster: equity, credit and size failing together."
    elif sticky == "INFLATION":
        rhyme, clause = (("rhyme", "2022-style rates shock with a strong dollar.") if usd == "USD-UP" else
                         ("rhyme", "1970s-style joint with a weak dollar; commodities should confirm.") if usd == "USD-DOWN" else
                         ("collision", "rates-up tape without a clean dollar fork."))
    elif sticky == "MIXED":
        clause = "no label has held three days."
    extra = []
    if term:
        extra.append(f"SPY term {term.replace('TERM-', '').lower()}")
    if turb_on:
        extra.append("turbulence event on")
    tail = (" (" + "; ".join(extra) + ")") if extra else ""
    return clause[0].upper() + clause[1:] + tail, rhyme


FACTOR_BOOK = [
    ("Market", "SPY 20d", "z_equity", "spy_r20", "Broad beta; everything else is relative to it."),
    ("Size", "IWM / SPY", "z_size", "size_r20", "Offered in Crisis; can lead in WOI and early recoveries."),
    ("Growth", "QQQ / SPY", "z_growth", "growth_r20", "Leads in Steady expansions and WOI melt-ups."),
    ("Momentum", "MTUM / SPY", "z_mom", "mom_r20", "Strongest long-run premium; dies at reversals."),
    ("Quality", "QUAL / SPY", "z_qual", "qual_r20", "Usually bid in Crisis; lags junk rallies."),
    ("Value", "VLUE / SPY", "z_value", "value_r20", "Long droughts; often the other side of momentum."),
    ("Low vol", "USMV / SPY", "z_lowvol", "lowvol_r20", "Flight-to-quality cousin; offered in melt-ups."),
    ("Tech", "SMH / QQQ", "z_tech", "tech_r20", "Chip residual; inheritance for NVDA-class names."),
]
OTHER_TILES = [
    ("IG vs junk", "LQD / HYG", "z_igjunk", "igjunk_r20"), ("Curve", "IEF / TLT", "z_curve", "curve_r20"),
    ("Breakeven", "TIP / IEF", "z_breakeven", "breakeven_r20"), ("International", "EFA / SPY", "z_intl", "intl_r20"),
    ("EM", "EEM / EFA", "z_em", "em_r20"), ("Commodities", "DBC 20d", "z_dbc", "dbc_r20"),
    ("Gold", "GLD 20d", "z_gld", "gld_r20"), ("Oil", "USO 20d", "z_uso", "uso_r20"),
]
EXPECTED = {
    "STEADY": "Momentum and quality in-line or leading; size not crashing; low vol not desperately bid.",
    "WOI": "Momentum, growth and often size lead; quality and low vol lag.",
    "CRISIS": "Quality and low vol lead; momentum and size lag hard; credit quality bid.",
    "INFLATION": "Value can lead; growth and long-duration defensives lag.",
    "MIXED": "No textbook leadership until one climate holds three days.",
}


def climate_page(closes: pd.DataFrame, term: Optional[str]) -> Dict[str, Any]:
    f = climate_features(closes)
    f["turb_pct"] = turbulence_pct(f)
    hist = walk_hysteresis(f)
    gmm = walk_gmm_causal(f)
    hmm_eq = walk_hmm2(f["spy_r1"], "EQ-BEAR", "EQ-BULL", "mean_low_is_bad")
    hmm_vol = walk_hmm2(np.log(f["hv20"].clip(lower=0.04)), "VOL-LOW", "VOL-HIGH", "mean_high_is_high")
    krt = walk_kritzman(f)
    lab = (hist.join(gmm, how="left")
           .join(hmm_eq.rename(columns={"state": "hmm_eq", "p_high": "hmm_eq_p"}), how="left")
           .join(hmm_vol.rename(columns={"state": "hmm_vol", "p_high": "hmm_vol_p"}), how="left")
           .join(krt, how="left"))
    last_dt = hist.index[-1]
    row, h = f.loc[last_dt], hist.loc[last_dt]
    ann = {k: h[k] for k in ("eq", "vol", "dur", "credit", "usd", "trend")}
    turb_on = _n(row.get("turb_pct")) >= 0.90
    sentence, rhyme = climate_sentence(h["sticky"], int(h["age"]), str(h["prev"]), row, ann, turb_on, term)
    book = []
    for name, proxy, zk, rk, job in FACTOR_BOOK:
        if zk in f.columns:
            z = _n(row.get(zk))
            book.append({"factor": name, "proxy": proxy, "z": z, "r20": _n(row.get(rk)), "job": job,
                         "status": "leading" if z >= 0.7 else ("lagging" if z <= -0.7 else "in-line")})
    other = [{"tile": a, "proxy": b, "z": _n(row.get(zk)), "r20": _n(row.get(rk))}
             for a, b, zk, rk in OTHER_TILES if zk in f.columns]
    tl = lab.tail(252)

    def agree(a, b):
        z = tl.dropna(subset=[a, b])
        z = z[(z[a] != "NA") & (z[b] != "NA")]
        return float((z[a].astype(str) == z[b].astype(str)).mean()) if len(z) else None

    labstats = {
        "gmm_vs_chip": agree("gmm", "sticky"), "gmm_vs_raw": agree("gmm", "raw_top"),
        "gmm_vs_peek": agree("gmm", "gmm_peek"),
        "flips": {"chip": _flips(tl["sticky"]), "raw": _flips(tl["raw_top"]), "gmm": _flips(tl["gmm"]),
                  "gmm_peek": _flips(tl["gmm_peek"]), "hmm_eq": _flips(tl["hmm_eq"][tl["hmm_eq"] != "NA"]),
                  "hmm_vol": _flips(tl["hmm_vol"][tl["hmm_vol"] != "NA"])},
    }
    return {"f": f, "hist": hist, "lab": lab, "row": row, "h": h, "ann": ann, "turb_on": turb_on,
            "sentence": sentence, "rhyme": rhyme, "cards": climate_cards(row, ann, str(h["sticky"])),
            "book": book, "other": other, "labstats": labstats, "term": term,
            "expected": EXPECTED.get(str(h["sticky"]), EXPECTED["MIXED"]),
            "events": {"turbulence": krt.loc[last_dt, "k_turb"], "inflation": krt.loc[last_dt, "k_infl"],
                       "growth": krt.loc[last_dt, "k_growth"], "turb_pct": _n(row.get("turb_pct"))}}


# ═══════════════════════════════════════════════════════════════════════════
#  EXPECTED-RETURNS LENS (Ilmanen 2011)  —  non-voting clauses on the climate chip (Market > Climate; ledger; ranker)
#  Ilmanen, Expected Returns (Wiley 2011): returns come from asset-class premia (equity, term, credit), style premia
#    (value, momentum, carry, defensive/quality) and the factors under them (growth, inflation, liquidity, tail risk).
#  1. Style clauses on the tape: size, quality vs junk, value vs momentum, defensive, credit, carry.
#  2. Slow condition variables that confirm or contradict the fast chip: drawdown depth and price vs its 5-year trend
#     (price stand-ins for valuation; CAPE isn't in Massive or FRED), the credit level, and with FRED the high-yield
#     spread, the 10y-2y slope and the 10y real yield.
#  3. Signature check: how many of the book's conditions for each climate hold today.
#  4. History check: what each style did over the next 20 sessions in each climate, on the loaded history.
#  All causal (rolling windows only); none of it votes on the chip.
# ═══════════════════════════════════════════════════════════════════════════

ILM_STYLES = [("size", "Size", "IWM", "SPY"), ("qmj", "Quality vs junk", "QUAL", "SPHB"),
              ("vm", "Value vs momentum", "VLUE", "MTUM"), ("def", "Defensive", "USMV", "SPY"),
              ("mom", "Momentum", "MTUM", "SPY"), ("credit", "Credit", "HYG", "IEF")]
ILM_EXPECT = {  # +1 = the book expects it to beat its benchmark in that climate, -1 to lag, 0 = no strong prior
    "size": {"STEADY": 1, "WOI": 1, "CRISIS": -1, "INFLATION": 0},
    "qmj": {"STEADY": -1, "WOI": -1, "CRISIS": 1, "INFLATION": 0},
    "vm": {"STEADY": -1, "WOI": -1, "CRISIS": 0, "INFLATION": 1},
    "def": {"STEADY": 0, "WOI": -1, "CRISIS": 1, "INFLATION": -1},
    "mom": {"STEADY": 1, "WOI": 1, "CRISIS": -1, "INFLATION": 0},
    "credit": {"STEADY": 1, "WOI": 0, "CRISIS": -1, "INFLATION": 0},
    "carry": {"STEADY": 1, "WOI": 0, "CRISIS": -1, "INFLATION": 0}}
ILM_CLAUSE = {"size": ("SIZE-ON", "SIZE-OFF", "SIZE-FLAT"), "qmj": ("QUALITY-BID", "JUNK-RALLY", "QMJ-FLAT"),
              "vm": ("VALUE-LEADS", "MOMENTUM-LEADS", "VM-FLAT"), "def": ("DEFENSIVE-BID", "DEFENSIVE-OFFERED", "DEF-FLAT"),
              "credit": ("CREDIT-ON", "CREDIT-OFF", "CREDIT-FLAT"), "carry": ("CARRY-ON", "CARRY-OFF", "CARRY-FLAT")}
ILM_LEDGER_NUM = ["z_qmj", "z_vm", "z_def", "z_carry", "spy_dd", "trend_pct", "credit_pct", "vm_pct"]
ILM_LEDGER_CAT = ["style_tape", "ilm_sig", "ilm_confirm"]
ILM_H = 20


def _cnd(mask: pd.Series, *inputs: pd.Series) -> pd.Series:
    """1/0 where at least one input is known, NaN where none is."""
    known = pd.concat(inputs, axis=1).notna().any(axis=1)
    return mask.astype(float).where(known)


def _cmax(a: pd.Series, b: pd.Series) -> pd.Series:
    return pd.concat([a, b], axis=1).max(axis=1)


ILM_SIGNATURE = {
    "STEADY": [("SPY up over 20 sessions", lambda D: _cnd(D["spy_r20"] > 0, D["spy_r20"])),
               ("Small caps keeping up (IWM / SPY)", lambda D: _cnd(D["z_size"] >= 0, D["z_size"])),
               ("Credit firm (HYG / IEF)", lambda D: _cnd(D["z_credit"] >= 0, D["z_credit"])),
               ("Realized vol moderate", lambda D: _cnd(D["z_vol"] <= 0.5, D["z_vol"])),
               ("Growth or tech supportive", lambda D: _cnd((D["z_growth"] >= 0) | (D["z_tech"] >= 0), D["z_growth"], D["z_tech"])),
               ("Momentum or junk favored", lambda D: _cnd((D["z_mom"] >= 0) | (D["z_qmj"] <= 0), D["z_mom"], D["z_qmj"]))],
    "CRISIS": [("SPY stressed", lambda D: _cnd((D["spy_r5"] <= -0.02) | (D["z_equity"] <= -1), D["spy_r5"], D["z_equity"])),
               ("Small caps lagging", lambda D: _cnd(D["z_size"] <= -0.5, D["z_size"])),
               ("Credit widening", lambda D: _cnd(D["z_credit"] <= -0.7, D["z_credit"])),
               ("Volatility rising", lambda D: _cnd(_cmax(D["z_vol"], D["z_vixy"]) >= 0.8, D["z_vol"], D["z_vixy"])),
               ("Treasuries bid (TLT)", lambda D: _cnd(D["z_rates"] >= 0.5, D["z_rates"])),
               ("Quality or defensive outperforming", lambda D: _cnd((D["z_qmj"] >= 0.5) | (D["z_def"] >= 0.5), D["z_qmj"], D["z_def"]))],
    "WOI": [("SPY still up over 20 sessions", lambda D: _cnd(D["spy_r20"] >= 0, D["spy_r20"])),
            ("Volatility elevated", lambda D: _cnd(_cmax(D["z_vol"], D["z_vixy"]) >= 0.5, D["z_vol"], D["z_vixy"])),
            ("Choppy: 10/20-day crosses", lambda D: _cnd(D["cross_15"] >= 3, D["cross_15"])),
            ("Style reversals (value vs momentum swinging)", lambda D: _cnd(D["z_vm"].abs() >= 1, D["z_vm"]))],
    "INFLATION": [("Long bonds weak (TLT)", lambda D: _cnd((D["tlt_r20"] <= -0.02) | (D["z_rates"] <= -0.7), D["tlt_r20"], D["z_rates"])),
                  ("Dollar or commodities confirming", lambda D: _cnd((D["z_dollar"].abs() >= 0.7) | (D["z_dbc"] >= 0.7), D["z_dollar"], D["z_dbc"])),
                  ("Equities under pressure", lambda D: _cnd(D["spy_r20"] <= 0, D["spy_r20"])),
                  ("Not a credit shock", lambda D: _cnd(D["z_credit"] > -0.7, D["z_credit"])),
                  ("Value beating momentum", lambda D: _cnd(D["z_vm"] >= 0.3, D["z_vm"]))],
}


def _clause(z: pd.Series, labels: Tuple[str, str, str], th: float = 0.5) -> List[str]:
    v = z.to_numpy(float)
    return ["" if not np.isfinite(x) else labels[0] if x >= th else labels[1] if x <= -th else labels[2] for x in v]


def ilmanen_features(closes: pd.DataFrame, clim: Dict[str, Any]) -> pd.DataFrame:
    f = clim["f"]
    c = closes.reindex(f.index)
    g = pd.DataFrame(index=f.index)
    for key, _, a, b in ILM_STYLES:
        g[f"z_{key}"] = robust_z(_ret_n(c[a] / c[b], 20)) if a in c and b in c else np.nan
    g["z_carry"] = -robust_z(_ret_n(c["FXY"], 20)) if "FXY" in c else np.nan      # yen falling = carry paying
    g["fxy_5"] = _ret_n(c["FXY"], 5) * 100 if "FXY" in c else np.nan
    for key in ILM_CLAUSE:
        g[f"cl_{key}"] = _clause(g[f"z_{key}"], ILM_CLAUSE[key])
    g.loc[g["fxy_5"] >= 1.5, "cl_carry"] = "UNWIND"
    on = ((g["cl_qmj"] == "JUNK-RALLY").astype(int) + (g["cl_def"] == "DEFENSIVE-OFFERED") + (g["cl_size"] == "SIZE-ON")
          + (g["cl_credit"] == "CREDIT-ON") + (g["cl_carry"] == "CARRY-ON"))
    off = ((g["cl_qmj"] == "QUALITY-BID").astype(int) + (g["cl_def"] == "DEFENSIVE-BID") + (g["cl_size"] == "SIZE-OFF")
           + (g["cl_credit"] == "CREDIT-OFF") + g["cl_carry"].isin(["CARRY-OFF", "UNWIND"]))
    known = g[["z_qmj", "z_def", "z_size", "z_credit"]].notna().any(axis=1)
    g["style_net"] = (on - off).astype(float).where(known)
    g["style_tape"] = np.where(~known, "", np.where(g["style_net"] >= 2, "RISK-ON STYLES",
                                                     np.where(g["style_net"] <= -2, "DEFENSIVE STYLES", "MIXED STYLES")))
    # slow condition variables
    spy = c["SPY"]
    g["spy_dd"] = spy / spy.rolling(252, min_periods=60).max() - 1
    ls = np.log(spy)
    g["trend5"] = ls - ls.rolling(1260, min_periods=504).mean()
    g["trend_pct"] = g["trend5"].rolling(2520, min_periods=252).rank(pct=True)
    if "HYG" in c and "IEF" in c:
        g["credit_pct"] = (c["HYG"] / c["IEF"]).rolling(756, min_periods=252).rank(pct=True)
    else:
        g["credit_pct"] = np.nan
    if "VLUE" in c and "MTUM" in c:
        g["vm3y"] = _ret_n(c["VLUE"] / c["MTUM"], 756)
        g["vm_pct"] = g["vm3y"].rolling(1260, min_periods=252).rank(pct=True)
    else:
        g["vm3y"] = g["vm_pct"] = np.nan
    # signature check against the chip
    D = f.join(g[["z_qmj", "z_vm", "z_def"]], how="left")
    for col in ("spy_r5", "spy_r20", "tlt_r20", "z_equity", "z_size", "z_credit", "z_vol", "z_vixy", "z_growth", "z_tech",
                "z_mom", "z_rates", "z_dollar", "z_dbc", "cross_15"):
        if col not in D:
            D[col] = np.nan
    for reg, conds in ILM_SIGNATURE.items():
        M = pd.concat([fn(D) for _, fn in conds], axis=1)
        g[f"sig_{reg}"] = M.mean(axis=1)                    # share of the book's conditions that hold (known ones)
    S = g[[f"sig_{r}" for r in ILM_SIGNATURE]].to_numpy(float)
    chip = clim["hist"]["sticky"].reindex(g.index).fillna("").astype(str).to_numpy()
    sig, conf = [], []
    regs = list(ILM_SIGNATURE)
    for s_row, ch in zip(S, chip):
        if not np.isfinite(s_row).any():
            sig.append("")
            conf.append("")
            continue
        top = np.nanmax(s_row)
        tops = [regs[j] for j in range(len(regs)) if np.isfinite(s_row[j]) and s_row[j] == top]
        best = tops[0] if (len(tops) == 1 and top >= 0.6) else "MIXED"
        sig.append(best)
        if ch not in ILM_SIGNATURE:
            conf.append("NO CHIP")
        else:
            mine = s_row[regs.index(ch)]
            conf.append("CONFIRMS" if mine >= 0.6 else
                        "CONTRADICTS" if (mine <= 0.34 and best not in (ch, "MIXED")) else "PARTIAL")
    g["ilm_sig"], g["ilm_confirm"] = sig, conf
    return g


def ilmanen_history(closes: pd.DataFrame, sticky: pd.Series, h: int = ILM_H) -> pd.DataFrame:
    """Next-`h`-session log return of each style ratio, grouped by the climate chip on the start day (descriptive)."""
    rows = []
    reg_order = list(LABELS) + ["MIXED"]
    for key, name, a, b in ILM_STYLES:
        if a not in closes or b not in closes:
            continue
        x = (closes[a] / closes[b]).dropna()
        fwd = (np.log(x.shift(-h) / x) * 100).rename("fwd")
        d = pd.concat([fwd, sticky.reindex(fwd.index).rename("reg")], axis=1).dropna()
        base = float(d["fwd"].mean()) if len(d) else np.nan
        for reg in reg_order:
            v = d.loc[d["reg"] == reg, "fwd"].to_numpy(float)
            if len(v) < 40:
                rows.append({"key": key, "style": name, "legs": f"{a}/{b}", "climate": reg, "sessions": len(v),
                             "mean": np.nan, "t": np.nan, "hit": np.nan, "all_days": base,
                             "expected": ILM_EXPECT[key].get(reg, 0)})
                continue
            mu, se = lg_nw(v, h - 1)
            rows.append({"key": key, "style": name, "legs": f"{a}/{b}", "climate": reg, "sessions": len(v), "mean": mu,
                         "t": mu / se if se and np.isfinite(se) and se > 0 else np.nan, "hit": float((v > 0).mean()),
                         "all_days": base, "expected": ILM_EXPECT[key].get(reg, 0)})
    out = pd.DataFrame(rows)
    if len(out):
        def verdict(r):
            if not np.isfinite(r["t"]) or r["expected"] == 0:
                return "no prior" if r["expected"] == 0 and np.isfinite(r["t"]) else "thin"
            if abs(r["t"]) < 2:
                return "unclear"
            return "agrees" if np.sign(r["mean"]) == r["expected"] else "disagrees"
        out["check"] = out.apply(verdict, axis=1)
    return out


def ilmanen_page(closes: pd.DataFrame, clim: Dict[str, Any]) -> Dict[str, Any]:
    g = ilmanen_features(closes, clim)
    row = g.iloc[-1]
    chip = str(clim["h"]["sticky"])
    D = clim["f"].join(g[["z_qmj", "z_vm", "z_def"]], how="left").iloc[[-1]]
    for col in ("spy_r5", "spy_r20", "tlt_r20", "z_equity", "z_size", "z_credit", "z_vol", "z_vixy", "z_growth", "z_tech",
                "z_mom", "z_rates", "z_dollar", "z_dbc", "cross_15"):
        if col not in D:
            D[col] = np.nan
    checks = []
    for reg, conds in ILM_SIGNATURE.items():
        for lab_, fn in conds:
            v = float(fn(D).iloc[0])
            checks.append({"climate": reg, "condition": lab_, "holds": "yes" if v == 1 else "no" if v == 0 else "n/a"})
    ck = pd.DataFrame(checks)
    ck = ck.iloc[np.argsort((ck["climate"] != chip).to_numpy(), kind="stable")].reset_index(drop=True)   # the chip's rows first
    return {"g": g, "row": row, "chip": chip, "checks": ck, "chip_hist": clim["hist"]["sticky"],
            "history": ilmanen_history(closes, clim["hist"]["sticky"])}


# ═══════════════════════════════════════════════════════════════════════════
#  CROSS-ASSET NARRATIVES  (Market > Narratives; also feeds the Setup ledger and the Trade ranker)
#  What stocks, bonds, the dollar, credit, carry and commodities are saying together, every day, causally.
#  Shock mix: Cieslak & Pang (2021, JFE) identify four common shocks from stock returns and 2y/10y yield changes
#    with sign restrictions: growth news (stocks +, yields +, short end more), monetary (stocks -, yields +, short
#    end more), common risk premium (stocks -, yields +, long end more) and hedging premium (stocks -, yields -,
#    long end more). Here each day's sign pattern of (SPY, yield level, 10y-2y slope) is tagged with the one shock
#    and sign it matches; the 20-day size-weighted net share of each is the narrative mix. Yields come from SHY and
#    IEF returns divided by duration. This is a tagging heuristic built on their restrictions, not their VAR.
#  Stock-bond correlation: positive when inflation and rates drive both (Campbell, Pflueger & Viceira 2020, JPE;
#    Baele, Bekaert & Inghelbrecht 2010, RFS): bonds stop hedging.
#  Risk-on/risk-off: the Kansas City Fed RORO index (Chari, Dilts Stedman & Lundblad 2024) is the first principal
#    component of daily changes in credit, equity volatility, funding and currency/gold series. Here: an equal-weight
#    average of signed daily z-scores of SPY, IWM, EEM, HYG/IEF, copper/gold, VIXY (-) and the yen (-).
#  Dollar: a strong dollar tightens global financial conditions (Avdjiev, Du, Koch & Shin 2019, AER: Insights).
#  Carry: yen carry trades crash when risk appetite falls (Brunnermeier, Nagel & Pedersen 2008); the War Room's
#    unwind rule (USDJPY down 1.5%) maps to FXY up 1.5% in five sessions.
#  Credit: credit spreads lead activity and equities (Gilchrist & Zakrajsek 2012, AER); equity strength on weak
#    credit is a divergence.
#  Quadrant: market-implied growth (risk appetite, copper/gold, credit) vs inflation (breakevens, yield level),
#    after Ilmanen, Maloney & Ross (2014, JPM) on how assets behave across growth and inflation environments.
#  Leadership pairs: the War Room's 12 ratios in four buckets; industries can lead the market (Hong, Torous &
#    Valkanov 2007, JFE).
#  Persistence: a statistical jump model (Nystrup et al.; Shu & Mulvey 2024) on the narrative features, refit
#    every quarter on past data only, with each day's state read from the forward pass (no look-ahead).
# ═══════════════════════════════════════════════════════════════════════════

NAR_DUR = {"SHY": 1.9, "IEF": 7.3}
NAR_SHOCKS = ["growth", "monetary", "premium", "hedging"]
NAR_TAG = {(1, 1, -1): ("growth", 1), (-1, -1, 1): ("growth", -1), (-1, 1, -1): ("monetary", 1), (1, -1, 1): ("monetary", -1),
           (-1, 1, 1): ("premium", 1), (1, -1, -1): ("premium", -1), (-1, -1, -1): ("hedging", 1), (1, 1, 1): ("hedging", -1)}
NAR_NAME = {("growth", 1): "GROWTH NEWS", ("growth", -1): "GROWTH SCARE", ("monetary", 1): "HAWKISH",
            ("monetary", -1): "DOVISH", ("premium", 1): "RISK PREMIUM UP", ("premium", -1): "PREMIUM COMPRESSION",
            ("hedging", 1): "FLIGHT TO SAFETY", ("hedging", -1): "SAFETY UNWIND"}
NAR_READ = {
    "GROWTH NEWS": ("stocks and yields up, short end leading: better cash-flow news. Cyclicals and small caps tend to lead; "
                    "normal size."),
    "GROWTH SCARE": ("stocks and yields down, short end falling faster (bull steepener): weaker growth. Defensive and "
                     "quality leadership; cyclicals and small caps lag. Smaller size on breakouts."),
    "HAWKISH": ("stocks down, short yields up, curve flattening: policy is the story. Long-duration growth suffers most; "
                "favor tight entries near the averages."),
    "DOVISH": "stocks up, short yields down: easier policy. Tailwind for duration and growth; continuation entries work.",
    "RISK PREMIUM UP": ("stocks down while long yields rise (bear steepener): stocks and bonds are both being re-priced. The "
                        "War Room's multiple-killer. Tight MA entries only, size down."),
    "PREMIUM COMPRESSION": ("stocks up, long yields falling: risk premia compressing across assets, an everything rally. "
                            "Continuation entries; watch for stretched names."),
    "FLIGHT TO SAFETY": ("stocks down, long yields falling hardest: investors buying bonds as a hedge. Sit or size down "
                         "until credit stabilizes."),
    "SAFETY UNWIND": "stocks up while long yields rise: money rotating out of bonds into stocks. Normal size.",
    "MIXED": "no single cross-asset story dominates the last 20 sessions.",
}
NAR_QUADS ={(1, -1): "GOLDILOCKS", (1, 1): "REFLATION", (-1, 1): "STAGFLATION SCARE", (-1, -1): "DEFLATION SCARE"}
NAR_CURVE = {(-1, 1): "BULL STEEPENER", (-1, -1): "BULL FLATTENER", (1, 1): "BEAR STEEPENER", (1, -1): "BEAR FLATTENER"}
LEAD_PAIRS = {"lead_spec": ("Speculative risk-on", [("SOXX", "SPY"), ("IGV", "SPY"), ("KRE", "XLF"), ("IBB", "XLV"), ("XRT", "XLY")]),
              "lead_cyc": ("Cyclical expansion", [("ITB", "XHB"), ("OIH", "XLE"), ("IYT", "SPY")]),
              "lead_comm": ("Commodity confirmation", [("XOP", "XLE"), ("GDX", "GLD")]),
              "lead_idio": ("Idiosyncratic", [("CIBR", "XLK"), ("ITA", "XLI")])}
NAR_RORO = [("SPY", 1), ("IWM", 1), ("EEM", 1), ("HYG/IEF", 1), ("CPER/GLD", 1), ("VIXY", -1), ("FXY", -1)]
NAR_JUMP_COLS = ["roro_20", "lvl_20", "slope_20", "sb_corr2", "usd_20", "credit_20", "cg_20", "vol_z"]
NAR_JUMP_K, NAR_JUMP_LAMBDA, NAR_JUMP_REFIT, NAR_JUMP_MIN, NAR_JUMP_WIN, NAR_JUMP_WARM = 4, 60.0, 63, 504, 1260, 252
NAR_LEDGER_NUM = ["nar_growth", "nar_monetary", "nar_premium", "nar_hedging", "sb_corr", "roro_20", "roro_acc", "usd_20",
                  "usd_acc", "carry_5", "credit_div", "cg_20", "be_20", "rr_20", "lvl_20", "slope_20", "lead_spec", "lead_cyc",
                  "lead_comm", "lead_idio", "lead_all"]
NAR_LEDGER_CAT = ["nar_tag", "nar_quad", "curve_regime", "nar_jump"]


def _sticky(raw: List[str], hyst: int = HYST, empty: str = "") -> Tuple[List[str], List[int]]:
    """A label changes only after the same new raw label shows up `hyst` sessions in a row ("" = no data)."""
    out, ages = [], []
    cur, age, pend, pn = empty, 0, None, 0
    for r in raw:
        if r == empty or r is None:
            out.append(cur)
            ages.append(age)
            continue
        if cur == empty:
            cur, age, pend, pn = r, 1, None, 0
        elif r == cur:
            age, pend, pn = age + 1, None, 0
        else:
            pend, pn = (r, pn + 1) if pend == r else (r, 1)
            if pn >= hyst:
                cur, age, pend, pn = r, 1, None, 0
            else:
                age += 1
        out.append(cur)
        ages.append(age)
    return out, ages


def _jm_dp(C: np.ndarray, lam: float) -> np.ndarray:
    """State path minimizing sum of costs plus `lam` per switch (Viterbi-style dynamic programming)."""
    T, K = C.shape
    Cl = C.tolist()
    V = list(Cl[0])
    back = [[0] * K for _ in range(T)]
    rng_k = range(K)
    for t in range(1, T):
        m = min(V)
        j = V.index(m)
        m += lam
        row, bt, nv = Cl[t], back[t], [0.0] * K
        for k in rng_k:
            if V[k] <= m:
                nv[k], bt[k] = row[k] + V[k], k
            else:
                nv[k], bt[k] = row[k] + m, j
        V = nv
    s = np.empty(T, dtype=np.int64)
    s[-1] = int(np.argmin(V))
    for t in range(T - 1, 0, -1):
        s[t - 1] = back[t][s[t]]
    return s


def jm_fit(X: np.ndarray, K: int = NAR_JUMP_K, lam: float = NAR_JUMP_LAMBDA, n_init: int = 3, iters: int = 10,
           seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Statistical jump model: minimize sum 0.5*||x_t - mu_s||^2 + lam * #switches by coordinate descent
    (Nystrup et al. 2020), k-means++ starts, best of n_init."""
    rng = np.random.default_rng(seed)
    T = len(X)
    best = (np.inf, None, None)
    for _ in range(n_init):
        mu = [X[rng.integers(T)]]
        for _k in range(1, K):
            d2 = np.min(((X[:, None, :] - np.array(mu)[None]) ** 2).sum(-1), axis=1)
            mu.append(X[rng.choice(T, p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(T)])
        mu = np.array(mu, dtype=float)
        prev = None
        for _it in range(iters):
            C = 0.5 * ((X[:, None, :] - mu[None]) ** 2).sum(-1)
            s = _jm_dp(C, lam)
            if prev is not None and np.array_equal(s, prev):
                break
            prev = s
            for k in range(K):
                if (s == k).any():
                    mu[k] = X[s == k].mean(axis=0)
        C = 0.5 * ((X[:, None, :] - mu[None]) ** 2).sum(-1)
        obj = float(C[np.arange(T), s].sum() + lam * (np.diff(s) != 0).sum())
        if obj < best[0]:
            best = (obj, mu.copy(), s.copy())
    return best[1], best[2]


def jm_names(mu: np.ndarray, cols: List[str]) -> List[str]:
    """Readable names from each state's centre: risk appetite and the direction of yields."""
    ix = {c_: i for i, c_ in enumerate(cols)}
    names = []
    for m in mu:
        risk = np.nanmean([m[ix[c_]] for c_ in ("roro_20", "credit_20", "cg_20") if c_ in ix])
        names.append(("Risk-on" if risk > 0 else "Risk-off") + (", yields up" if m[ix["lvl_20"]] > 0 else ", yields down"))
    seen: Dict[str, int] = {}
    out = []
    for nm in names:                                   # two states can share a description
        seen[nm] = seen.get(nm, 0) + 1
        out.append(nm if seen[nm] == 1 else f"{nm} ({seen[nm]})")
    return out


def jm_walk(X: pd.DataFrame, K: int = NAR_JUMP_K, lam: float = NAR_JUMP_LAMBDA, refit: int = NAR_JUMP_REFIT,
            min_train: int = NAR_JUMP_MIN, win: int = NAR_JUMP_WIN, warm: int = NAR_JUMP_WARM) -> pd.Series:
    """Walk forward: refit every `refit` sessions on the last `win` sessions before the refit date; between refits each
    day's state is the argmin of the forward recursion (the last state of the DP over data up to that day)."""
    valid = X.notna().all(axis=1).to_numpy()
    Xv = X[valid].to_numpy(float)
    dates = X.index[valid]
    out = pd.Series("", index=X.index, dtype=object)
    n = len(Xv)
    for r in range(min_train, n, refit):
        mu, _ = jm_fit(Xv[max(0, r - win):r], K, lam)
        names = jm_names(mu, list(X.columns))
        a, b = max(0, r - warm), min(n, r + refit)
        C = 0.5 * ((Xv[a:b, None, :] - mu[None]) ** 2).sum(-1)
        V = C[0].copy()
        for t in range(1, len(C)):
            V = C[t] + np.minimum(V, V.min() + lam)
            if a + t >= r:
                out.loc[dates[a + t]] = names[int(np.argmin(V))]
    return out


def narrative_features(closes: pd.DataFrame, jump: bool = True) -> pd.DataFrame:
    need = ["SPY", "SHY", "IEF"]
    missing = [t for t in need if t not in closes.columns]
    if missing:
        raise ValueError(f"Narratives need {need}; missing {missing}")
    c = closes.dropna(subset=need).copy()
    f = pd.DataFrame(index=c.index)
    r = lambda t: c[t].pct_change(fill_method=None) if t in c else pd.Series(np.nan, index=c.index)
    ratio = lambda a, b: (c[a] / c[b]) if a in c and b in c else pd.Series(np.nan, index=c.index)
    sd = lambda x: x.rolling(Z_WIN, min_periods=Z_WIN // 2).std()
    s = r("SPY")
    y2, y10 = -r("SHY") / NAR_DUR["SHY"] * 100, -r("IEF") / NAR_DUR["IEF"] * 100     # approx. yield changes, % points
    lvl, slope = (y2 + y10) / 2, y10 - y2
    zs, zl, zd = s / sd(s), lvl / sd(lvl), slope / sd(slope)
    ok = zs.notna() & zl.notna() & zd.notna()
    sg = lambda z: np.where(z.to_numpy() >= 0, 1, -1)
    pat = list(zip(sg(zs), sg(zl), sg(zd)))
    w = np.sqrt(zs ** 2 + zl ** 2 + zd ** 2).where(ok, 0.0)
    tags = [NAR_TAG[p] if o else (None, 0) for p, o in zip(pat, ok.to_numpy())]
    for k in NAR_SHOCKS:
        contrib = pd.Series([sgn if kk == k else 0 for kk, sgn in tags], index=c.index, dtype=float) * w
        f[f"nar_{k}"] = contrib.rolling(20, min_periods=15).sum() / w.rolling(20, min_periods=15).sum().replace(0, np.nan)
    f["tag_day"] = [NAR_NAME[t] if t[0] else "" for t in tags]
    mix = f[[f"nar_{k}" for k in NAR_SHOCKS]].to_numpy(float)
    raw = []
    for row in mix:
        if not np.isfinite(row).all():
            raw.append("")
            continue
        j = int(np.argmax(np.abs(row)))
        raw.append(NAR_NAME[(NAR_SHOCKS[j], 1 if row[j] >= 0 else -1)] if abs(row[j]) >= 0.15 else "MIXED")
    f["nar_tag"], f["nar_age"] = _sticky(raw)
    # curve over 20 sessions
    l20, d20 = lvl.rolling(20, min_periods=15).sum(), slope.rolling(20, min_periods=15).sum()
    f["lvl_20"], f["slope_20"] = robust_z(l20), robust_z(d20)
    curve = [("" if not (np.isfinite(a) and np.isfinite(b)) else "QUIET" if max(abs(a), abs(b)) < 0.25 else
              NAR_CURVE[(1 if l_ > 0 else -1, 1 if d_ > 0 else -1)])
             for a, b, l_, d_ in zip(f["lvl_20"], f["slope_20"], l20, d20)]
    f["curve_regime"], _ = _sticky(curve)
    f["sb_corr"] = s.rolling(63, min_periods=40).corr(r("IEF"))
    f["sb_corr2"] = 2 * f["sb_corr"]
    # risk-on / risk-off
    parts = []
    for key, sgn in NAR_RORO:
        x = (ratio(*key.split("/")).pct_change(fill_method=None) if "/" in key else r(key))
        if x.notna().sum() > 60:
            parts.append(sgn * x / sd(x))
    roro_d = pd.concat(parts, axis=1).mean(axis=1) if parts else pd.Series(np.nan, index=c.index)
    f["roro"] = roro_d.fillna(0).cumsum()
    f["roro_20"] = roro_d.rolling(20, min_periods=15).sum() / math.sqrt(20)
    f["roro_acc"] = (roro_d.rolling(10, min_periods=8).mean() - roro_d.rolling(20, min_periods=15).mean()) * math.sqrt(10)
    # dollar, carry, credit, commodities, inflation
    ret_n = lambda x, n: x / x.shift(n) - 1
    if "UUP" in c:
        f["usd_20"] = robust_z(ret_n(c["UUP"], 20))
        f["usd_acc"] = (ret_n(c["UUP"], 10) / 10 - ret_n(c["UUP"], 20) / 20) * 1e4
        em = ratio("EEM", "SPY")
        f["usd_wreck"] = ((f["usd_20"] > 1) & (ret_n(em, 20) < 0)).astype(float).where(f["usd_20"].notna())
    else:
        f["usd_20"] = f["usd_acc"] = f["usd_wreck"] = np.nan
    f["carry_5"] = ret_n(c["FXY"], 5) * 100 if "FXY" in c else np.nan
    f["carry_unwind"] = (f["carry_5"] >= 1.5).astype(float).where(pd.Series(f["carry_5"]).notna())
    f["credit_20"] = robust_z(ret_n(ratio("HYG", "IEF"), 20))
    eq20 = robust_z(ret_n(c["SPY"], 20))
    f["credit_div"] = eq20 - f["credit_20"]
    near_hi = c["SPY"] >= c["SPY"].rolling(252, min_periods=120).max() * 0.97
    f["credit_div_flag"] = ((f["credit_div"] >= 1.5) & near_hi).astype(float).where(f["credit_div"].notna())
    f["cg_20"] = robust_z(ret_n(ratio("CPER", "GLD"), 20))
    f["be_20"] = robust_z(ret_n(ratio("TIP", "IEF"), 20))
    f["rr_20"] = robust_z(-ret_n(c["TIP"], 20)) if "TIP" in c else np.nan
    f["vol_z"] = robust_z(s.rolling(20, min_periods=15).std() * math.sqrt(252))
    # growth / inflation quadrant (market-implied)
    with np.errstate(all="ignore"):
        G = np.nanmean(np.vstack([f["roro_20"].to_numpy(float), f["cg_20"].to_numpy(float), f["credit_20"].to_numpy(float)]), axis=0)
        I_ = np.nanmean(np.vstack([f["be_20"].to_numpy(float), f["lvl_20"].to_numpy(float)]), axis=0)
    f["growth_axis"], f["infl_axis"] = G, I_
    quad = [("" if not (np.isfinite(g) and np.isfinite(i_)) else "" if min(abs(g), abs(i_)) < 0.25 else
             NAR_QUADS[(1 if g > 0 else -1, 1 if i_ > 0 else -1)]) for g, i_ in zip(G, I_)]
    f["nar_quad"], f["nar_quad_age"] = _sticky(quad)
    # leadership pairs (War Room buckets): share of ratios above their 50-day average
    allp = []
    for key, (_, pairs) in LEAD_PAIRS.items():
        cols_ = []
        for a, b in pairs:
            x = ratio(a, b)
            if x.notna().sum() > 60:
                sma = x.rolling(50, min_periods=40).mean()
                cols_.append((x > sma).astype(float).where(sma.notna()))
        f[key] = pd.concat(cols_, axis=1).mean(axis=1) if cols_ else np.nan
        allp += cols_
    f["lead_all"] = pd.concat(allp, axis=1).mean(axis=1) if allp else np.nan
    if jump:
        X = f[NAR_JUMP_COLS].clip(-4, 4)
        f["nar_jump"] = jm_walk(X) if X.notna().all(axis=1).sum() > NAR_JUMP_MIN + 40 else ""
    else:
        f["nar_jump"] = ""
    return f


def narrative_sentence(row: pd.Series) -> str:
    tag = str(row.get("nar_tag") or "MIXED")
    bits = [f"Over the last 20 sessions the tape traded like {tag.lower()}: {NAR_READ.get(tag, '')}"]
    cr = str(row.get("curve_regime") or "")
    if cr:
        bits.append(f"Curve: {cr.lower()}.")
    sb = _n(row.get("sb_corr"), np.nan)
    if np.isfinite(sb):
        bits.append(f"Stock-bond correlation {sb:+.2f}: " + ("bonds and stocks are moving together, so rates and inflation are "
                                                            "the story and bonds aren't a hedge." if sb > 0.2 else
                                                            "bonds are hedging stocks (a growth-driven tape)." if sb < -0.2
                                                            else "no clear link between bonds and stocks."))
    rr, ra = _n(row.get("roro_20"), np.nan), _n(row.get("roro_acc"), np.nan)
    if np.isfinite(rr):
        bits.append(f"Risk appetite (RORO) {rr:+.1f}, {'improving' if ra > 0 else 'fading'} on the 10 vs 20-day view.")
    if _n(row.get("carry_unwind"), 0) == 1:
        bits.append(f"Yen carry unwind: FXY {_n(row.get('carry_5')):+.1f}% in five sessions, so cut size 30-50%.")
    if _n(row.get("usd_wreck"), 0) == 1:
        bits.append("Dollar wrecking ball: strong dollar with emerging markets lagging.")
    if _n(row.get("credit_div_flag"), 0) == 1:
        bits.append("Credit is not confirming: SPY near its high while high yield lags Treasuries.")
    return " ".join(bits)


def narrative_page(closes: pd.DataFrame) -> Dict[str, Any]:
    f = narrative_features(closes)
    row = f.iloc[-1]
    spy = closes["SPY"].reindex(f.index)
    fwd = spy.shift(-20) / spy - 1
    hist = (pd.DataFrame({"tag": f["nar_tag"], "fwd": fwd}).dropna().query("tag != ''")
            .groupby("tag")["fwd"].agg(days="size", mean="mean", hit=lambda x: float((x > 0).mean())).reset_index())
    jm = f["nar_jump"].replace("", np.nan).dropna()
    sw = int((jm != jm.shift()).sum() - 1) if len(jm) else 0
    return {"f": f, "row": row, "sentence": narrative_sentence(row), "hist": hist,
            "jump_switches_per_year": sw / max(len(jm) / 252, 1e-9) if len(jm) else np.nan}


def period_end_rows(df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """Last row of each calendar period (month 'M' or week 'W-FRI'); the final row is the latest session."""
    idx = df.index
    last = pd.Series(idx, index=idx).groupby(idx.to_period(freq)).max()
    return df.loc[last.to_numpy()]


def dow_theory(closes: pd.DataFrame, look: int = 252, recent: int = 63) -> Optional[Dict[str, Any]]:
    """Simplified Dow Theory: a 52-week closing high (low) in one average must be matched by the other within `recent`
    sessions. The primary trend is the last confirmed signal and stays in force until the opposite one is confirmed."""
    if "DIA" not in closes or "IYT" not in closes:
        return None
    c = closes[["DIA", "IYT"]].dropna()
    if len(c) < look + 40:
        return None
    hi = c >= c.rolling(look, min_periods=look).max()
    lo = c <= c.rolling(look, min_periods=look).min()
    hi_r, lo_r = hi.rolling(recent, min_periods=1).max().astype(bool), lo.rolling(recent, min_periods=1).max().astype(bool)
    up, dn = hi_r.all(axis=1) & hi.any(axis=1), lo_r.all(axis=1) & lo.any(axis=1)
    sig = pd.Series(np.where(up, "UP", np.where(dn, "DOWN", None)), index=c.index, dtype=object)
    trend = sig.ffill().fillna("UNSET")
    last_sig = sig.dropna()
    since = last_sig.index[last_sig.ne(last_sig.shift()).to_numpy()][-1] if len(last_sig) else None
    h20, l20 = hi.iloc[-20:].any(), lo.iloc[-20:].any()
    flags = []
    for a, b, nm_a, nm_b in (("DIA", "IYT", "industrials", "transports"), ("IYT", "DIA", "transports", "industrials")):
        if h20[a] and not hi_r[b].iloc[-1]:
            flags.append(f"{nm_a.capitalize()} made a 52-week high that the {nm_b} haven't confirmed")
        if l20[a] and not lo_r[b].iloc[-1]:
            flags.append(f"{nm_a.capitalize()} made a 52-week low that the {nm_b} haven't confirmed")
    return {"c": c, "hi": hi, "lo": lo, "trend": trend, "now": str(trend.iloc[-1]), "since": since, "flag": "; ".join(flags)}


# ═══════════════════════════════════════════════════════════════════════════
#  OPTION CHAINS (Massive snapshot, paginated; demo chain for offline use)
# ═══════════════════════════════════════════════════════════════════════════

def _g(obj, *names, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        for n_ in names:
            if obj.get(n_) is not None:
                return obj[n_]
        return default
    for n_ in names:
        v = getattr(obj, n_, None)
        if v is not None:
            return v
    return default


def _fnum(v) -> Optional[float]:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def massive_chain(underlying: str, exp_gte: str, exp_lte: str, key: str, max_pages: int = 60,
                  strike_lo: Optional[float] = None, strike_hi: Optional[float] = None) -> List[dict]:
    """/v3/snapshot/options/{u}, following next_url. Raises PlanError on 401/403."""
    out: List[dict] = []
    last_err: Optional[Exception] = None
    for base in MASSIVE_BASES:
        try:
            params = {"expiration_date.gte": exp_gte, "expiration_date.lte": exp_lte,
                      "limit": 250, "order": "asc", "sort": "ticker", "apiKey": key}
            if strike_lo:
                params["strike_price.gte"] = round(strike_lo, 2)
            if strike_hi:
                params["strike_price.lte"] = round(strike_hi, 2)
            js = http_json(f"{base}/v3/snapshot/options/{underlying.upper()}", params)
            pages = 0
            while js:
                out.extend(js.get("results") or [])
                nxt = js.get("next_url")
                pages += 1
                if not nxt or pages >= max_pages:
                    break
                js = http_json(nxt + ("&" if "?" in nxt else "?") + f"apiKey={key}")
            return out
        except PlanError as e:
            last_err = e
            continue
    if last_err:
        raise last_err
    return out


def demo_chain(underlying: str, spot: float, hv: float, exp_lte_days: int, strip_quotes: bool) -> List[dict]:
    """Synthetic chain shaped like the Massive snapshot (BS prices, put skew,
    random volume / OI / last trade). strip_quotes mimics Options Starter."""
    rng = np.random.default_rng(zlib.crc32(f"{underlying}{date.today()}".encode()))
    today = date.today()
    exps, d = [], today
    while (d - today).days <= exp_lte_days:
        if d.weekday() == 4 and d >= today:
            exps.append(d)
        d += timedelta(days=1)
    step = next((x for x in (0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0) if x >= spot * 0.006), 100.0)
    ks = np.arange(math.floor(spot * 0.75 / step) * step, spot * 1.25 + step, step)
    base_iv = max(0.12, hv * rng.uniform(0.9, 1.35))
    etf = underlying in INDEX_SET
    h_ = zlib.crc32(underlying.encode())
    event_day = today + timedelta(days=int(5 + h_ % 40)) if (h_ % 4 == 0 and not etf) else None
    event_sd = 0.04 + (h_ % 7) / 100.0
    out = []
    for e in exps:
        T = max((e - today).days, 1) / 365.0
        for k in ks:
            m = math.log(k / spot)
            for typ in ("call", "put"):
                iv = base_iv * (1 - 0.8 * m + 2.5 * m * m)
                if event_day and e >= event_day:          # demo earnings: add event variance to later expiries
                    iv = math.sqrt(iv * iv + event_sd ** 2 / T)
                px = float(bs_call(spot, k, T, iv)) if typ == "call" else float(bs_call(spot, k, T, iv)) - spot + k
                px = max(px, 0.01)
                spr = max(0.01, min(px * rng.uniform(0.02, 0.10), spot * 0.003 * rng.uniform(0.5, 1.5)))
                bid, ask = max(0.0, round(px - spr / 2, 2)), round(px + spr / 2, 2)
                heat = math.exp(-abs(m) * 12) * (3.0 if T < 0.03 else 1.0) * (6 if etf else 1)
                vol = int(rng.poisson(150 * heat)) if rng.random() < 0.8 else 0
                oi = int(rng.poisson(120 * heat)) + int(vol * rng.uniform(0.2, 1.6))
                if abs(k / (step * 5) - round(k / (step * 5))) < 1e-9:   # demo: open interest piles up at round strikes
                    oi = int(oi * 2.2)
                if typ == "put" and k < spot:
                    oi = int(oi * 1.2)
                elif typ == "call" and k > spot:
                    oi = int(oi * 1.9)
                last = round(float(rng.choice([bid, ask, (bid + ask) / 2, ask + 0.01])), 2)
                rec = {"details": {"contract_type": typ, "expiration_date": e.isoformat(), "strike_price": float(k),
                                   "ticker": f"O:{underlying}{e:%y%m%d}{typ[0].upper()}{int(k * 1000):08d}"},
                       "greeks": {"delta": bs_delta(spot, k, T, iv, typ == "call")},
                       "implied_volatility": iv, "open_interest": oi,
                       "day": {"close": last if vol else None, "vwap": round((bid + ask) / 2, 2) if vol else None,
                               "volume": vol},
                       "underlying_asset": {"price": spot}}
                if not strip_quotes:
                    rec["last_quote"] = {"bid": bid, "ask": ask, "midpoint": round((bid + ask) / 2, 3)}
                    if vol:
                        rec["last_trade"] = {"price": last}
                out.append(rec)
    return out


def fetch_chain(underlying: str, dte_hi: int, source: str, key: Optional[str],
                spot: float, hv: float, strip_quotes: bool, band: Optional[float] = None) -> List[dict]:
    today = date.today()
    if source == "demo":
        return demo_chain(underlying, spot, hv, dte_hi, strip_quotes)
    if source != "massive" or not key:
        raise PlanError("Option chains need a Massive key (Options Starter or higher).")
    lo, hi = (spot * (1 - band), spot * (1 + band)) if (band and spot) else (None, None)
    return massive_chain(underlying, today.isoformat(), (today + timedelta(days=dte_hi)).isoformat(), key,
                         strike_lo=lo, strike_hi=hi)


def event_from_term(contracts: List[dict], spot: float, jump: float = 2.0) -> Tuple[Optional[str], Optional[float]]:
    """Find the expiry where forward variance jumps (an earnings-style event sits
    between it and the previous expiry). Returns (expiration, forward-variance multiple)."""
    pts = {}
    for c in contracts:
        if c and c["iv"] and c["strike"] and c["dte"] and spot and abs(c["strike"] - spot) / spot < 0.05:
            pts.setdefault((c["expiration"], c["dte"]), []).append((abs(c["strike"] - spot), c["iv"]))
    curve = []
    for (exp, dte), v in sorted(pts.items(), key=lambda kv: kv[0][1]):
        best = min(x[0] for x in v)
        curve.append((exp, dte / 365.0, float(np.mean([iv for d, iv in v if d == best]))))
    if len(curve) < 3:
        return None, None
    fwd = []
    for (e0, t0, v0), (e1, t1, v1) in zip(curve, curve[1:]):
        if t1 > t0:
            fwd.append((e1, max(v1 * v1 * t1 - v0 * v0 * t0, 0) / (t1 - t0)))
    base = float(np.median([f for _, f in fwd])) if fwd else 0
    hit = [(e, f / base) for e, f in fwd if base > 0 and f / base >= jump]
    if hit:
        return hit[0][0], round(hit[0][1], 2)
    return None, None


def ts_et(v) -> Optional[datetime]:
    """A Massive timestamp (nanoseconds, milliseconds or seconds since the epoch) as an Eastern time."""
    x = _fnum(v)
    if not x or x <= 0:
        return None
    x = x / 1e9 if x > 1e17 else (x / 1e6 if x > 1e14 else (x / 1e3 if x > 1e11 else x))
    try:
        dt = datetime.fromtimestamp(x, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None
    return dt.astimezone(_ET) if _ET else (dt - timedelta(hours=et_offset_hours(dt))).replace(tzinfo=None)


def _pos(v) -> Optional[float]:
    x = _fnum(v)
    return x if (x is not None and x > 0) else None


def extract_contract(raw: Any, today: date) -> Optional[Dict[str, Any]]:
    """One contract from a chain snapshot. The mark is the quote midpoint, else the last trade, else the day bar's
    close, else its VWAP (Options Starter carries no quotes or trades, so it is the day bar there). mark_time is when
    that price was set (the day bar's last update on Starter): a day bar from an earlier session is the previous
    session's close, not today's 15-minute-delayed print. A zero price counts as no price."""
    det = _g(raw, "details")
    if det is None:
        return None
    lq, lt, day = _g(raw, "last_quote"), _g(raw, "last_trade"), _g(raw, "day")
    bid, ask = _fnum(_g(lq, "bid")), _fnum(_g(lq, "ask"))
    mid = _pos(_g(lq, "midpoint", "mid"))
    if mid is None and bid is not None and ask is not None and ask >= bid and ask > 0:
        mid = 0.5 * (bid + ask)
    last = _pos(_g(lt, "price"))
    dclose, dvwap = _pos(_g(day, "close", "c")), _pos(_g(day, "vwap", "vw"))
    day_t = ts_et(_g(day, "last_updated", "t"))
    if mid is not None:
        mark, src, mt = mid, "mid", ts_et(_g(lq, "last_updated", "sip_timestamp"))
    elif last is not None:
        mark, src, mt = last, "last", ts_et(_g(lt, "sip_timestamp", "last_updated", "participant_timestamp"))
    elif dclose is not None:
        mark, src, mt = dclose, "day_close", day_t
    elif dvwap is not None:
        mark, src, mt = dvwap, "day_vwap", day_t
    else:
        mark, src, mt = None, None, None
    ctype = str(_g(det, "contract_type") or "").lower() or None
    occ = str(_g(det, "ticker") or "")
    if ctype not in ("call", "put") and occ:
        tail = occ[-9:]
        ctype = "call" if ("C" in tail and "P" not in tail) else ("put" if "P" in tail else None)
    exp = _g(det, "expiration_date")
    try:
        dte = (datetime.strptime(str(exp)[:10], "%Y-%m-%d").date() - today).days if exp else None
    except ValueError:
        dte = None
    iv = _fnum(_g(raw, "implied_volatility"))
    if iv is not None and iv > 2.5:
        iv /= 100.0
    ua = _g(raw, "underlying_asset")
    return {"occ": occ, "underlying": str(_g(det, "underlying_ticker") or "").upper(), "type": ctype,
            "strike": _fnum(_g(det, "strike_price")), "expiration": str(exp)[:10] if exp else None,
            "dte": None if dte is None else max(dte, 0), "delta": _fnum(_g(_g(raw, "greeks"), "delta")),
            "iv": iv if (iv or 0) > 0 else None, "oi": _fnum(_g(raw, "open_interest")),
            "volume": _fnum(_g(day, "volume")), "bid": bid, "ask": ask, "mid": mid, "last": last,
            "mark": mark, "mark_src": src, "mark_time": mt, "mark_date": mt.date() if mt else None,
            "spot": _pos(_g(ua, "price", "value")), "spot_time": ts_et(_g(ua, "last_updated")),
            "spot_timeframe": _g(ua, "timeframe")}


def expected_session(delay_min: int = 15) -> date:
    """The session a 15-minute-delayed feed should be showing now: today from 9:30 ET plus the delay on a weekday,
    else the previous weekday (holidays aren't known here)."""
    t = now_et()
    d = t.date()
    if t.weekday() >= 5 or (t.hour * 60 + t.minute) < 9 * 60 + 30 + delay_min:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def chain_session(cons: List[dict]) -> Optional[date]:
    """The latest session any contract in the chain printed in: today once today's 15-minute-delayed prints arrive,
    the previous session before the open, on a holiday or for a name that hasn't traded yet today."""
    ds = [c["mark_date"] for c in cons if c and c.get("mark_date")]
    return max(ds) if ds else None


def massive_stock_spots(tickers: List[str], key: str) -> Dict[str, Dict[str, Any]]:
    """Stock prices from the snapshot, 15 minutes delayed on Stocks Starter: the latest minute bar's close when it's
    from today, else today's day-bar close, else the previous close (before the open). 100 names per request; names
    the plan doesn't cover come back with an error and are skipped."""
    out: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(tickers), 100):
        chunk = [t for t in tickers[i:i + 100] if t]
        if not chunk:
            continue
        js = None
        for base in MASSIVE_BASES:
            try:
                js = http_json(f"{base}/v2/snapshot/locale/us/markets/stocks/tickers",
                               {"tickers": ",".join(chunk), "apiKey": key})
                break
            except PlanError:
                continue
        for r_ in (js or {}).get("tickers") or []:
            if not isinstance(r_, dict) or r_.get("error") or not r_.get("ticker"):
                continue
            mn, dy, pv = r_.get("min") or {}, r_.get("day") or {}, r_.get("prevDay") or {}
            upd = ts_et(r_.get("updated"))
            mt = ts_et(mn.get("t"))
            today_ = now_et().date()
            if _pos(mn.get("c")) and mt and mt.date() == today_:
                out[r_["ticker"]] = {"price": float(mn["c"]), "time": mt, "src": "stock snapshot, latest minute"}
            elif _pos(dy.get("c")):
                out[r_["ticker"]] = {"price": float(dy["c"]), "time": upd or mt, "src": "stock snapshot, day bar"}
            elif _pos(pv.get("c")):
                out[r_["ticker"]] = {"price": float(pv["c"]), "time": None, "src": "previous close (before the open)"}
    return out


def pick_spot(cons: List[dict], live: Optional[Dict[str, Any]], bar_close: Optional[float]
              ) -> Tuple[Optional[float], str, Optional[datetime]]:
    """The freshest underlying price: the chain's own underlying, or the stock snapshot, whichever was set later;
    then the last daily bar's close, which is yesterday's during the session when the app drops today's unfinished
    bar."""
    c = next((x for x in cons if x and x.get("spot")), None)
    cands = []
    if c:
        cands.append((c.get("spot_time"), c["spot"], "chain underlying" + (f" ({str(c.get('spot_timeframe')).lower()})"
                                                                           if c.get("spot_timeframe") else "")))
    if live and live.get("price"):
        cands.append((live.get("time"), live["price"], live["src"]))
    if cands:
        dated = [x for x in cands if x[0] is not None]
        best = max(dated, key=lambda x: x[0]) if dated else cands[0]
        return float(best[1]), best[2], best[0]
    if bar_close:
        return float(bar_close), "last daily bar close", None
    return None, "none", None


def spy_term(source: str, key: Optional[str], spot: float, hv: float, strip_quotes: bool) -> Optional[Dict[str, Any]]:
    """Front (0-7 DTE) vs 21-45 DTE ATM IV for SPY, ATM = strike nearest spot."""
    try:
        raw = fetch_chain("SPY", 60, source, key, spot, hv, strip_quotes)
    except Exception:
        return None
    today = date.today()
    rows = [c for c in (extract_contract(r, today) for r in raw) if c and c["iv"] and c["strike"] and c["dte"] is not None]
    if not rows:
        return None
    s = next((c["spot"] for c in rows if c["spot"]), None) or spot

    def atm(lo, hi):
        pool = [c for c in rows if lo <= c["dte"] <= hi]
        if not pool:
            return None, None
        dte = min({c["dte"] for c in pool}, key=lambda d: (d < lo, d))
        leg = [c for c in pool if c["dte"] == dte]
        k = min({c["strike"] for c in leg}, key=lambda k: abs(k - s))
        ivs = [c["iv"] for c in leg if c["strike"] == k]
        return (float(np.mean(ivs)), dte) if ivs else (None, None)

    back, bdte = atm(21, 45)
    if back is None:
        back, bdte = atm(14, 60)
    front, fdte = atm(0, 7)
    if back is None:
        return None
    ratio = front / back if front else None
    term = ("TERM-INVERT" if ratio and ratio >= 1.08 else "TERM-CONTANGO" if ratio and ratio <= 0.92 else "TERM-FLAT")
    return {"term": term, "front_iv": front, "front_dte": fdte, "back_iv": back, "back_dte": bdte, "ratio": ratio}


# ═══════════════════════════════════════════════════════════════════════════
#  BULL CALL DEBIT SCREEN
# ═══════════════════════════════════════════════════════════════════════════

PREFERRED_DTE = [(14, 21), (8, 13), (0, 7)]
STALE_SRC = {"day_close", "day_vwap"}


def _spread_pct(c) -> Optional[float]:
    b, a, m = c.get("bid"), c.get("ask"), c.get("mark")
    if b is None or a is None or not m or a < b:
        return None
    return (a - b) / m


def _quality(spread_pct, oi, volume) -> float:
    q = 1.0
    q *= 0.7 if spread_pct is None else (0.4 if spread_pct > 0.25 else (0.7 if spread_pct > 0.12 else 1.0))
    if oi is None:
        q *= 0.85
    elif oi < 50:
        q *= 0.55
    elif oi < 200:
        q *= 0.85
    elif oi >= 1000:          # checked before 500 (the old order made this branch unreachable)
        q *= 1.12
    elif oi >= 500:
        q *= 1.08
    if volume is not None:
        q *= 1.08 if volume >= 500 else (0.85 if volume < 100 else 1.0)
    return q


def atm_iv(contracts: List[dict], spot: float) -> Tuple[Optional[float], Optional[int]]:
    """Mean of call and put IV at the strike nearest spot, same expiry, preferring 8-21 DTE."""
    pool = [c for c in contracts if c["iv"] and c["strike"] and c["dte"] is not None
            and abs(c["strike"] - spot) / spot <= 0.06]
    for lo, hi in ((8, 21), (0, 60)):
        band = [c for c in pool if lo <= c["dte"] <= hi]
        if not band:
            continue
        dte = min({c["dte"] for c in band}, key=lambda d: abs(d - 14))
        leg = [c for c in band if c["dte"] == dte]
        k = min({c["strike"] for c in leg}, key=lambda k: abs(k - spot))
        ivs = [c["iv"] for c in leg if c["strike"] == k]
        return float(np.mean(ivs)), dte
    return None, None


def _when(t: Optional[datetime]) -> str:
    return t.strftime("%b %d %H:%M ET") if t else ""


def list_debits(contracts: List[dict], spot: float, hv: float, min_oi: float, min_vol: float,
                min_rr: float, dte_lo: int, dte_hi: int, ref_date: Optional[date] = None,
                fresh_only: bool = False) -> List[Dict[str, Any]]:
    """Every nearby bull call debit that clears the filters. With ref_date (the latest session any chain printed in)
    and fresh_only, legs whose last print is from an earlier session are left out: their price is that session's
    close, not today's."""
    def old(c):
        return bool(ref_date and c.get("mark_date") and c["mark_date"] < ref_date)

    calls = [c for c in contracts if c["type"] == "call" and c["strike"] and c["mark"] is not None
             and c["dte"] is not None and dte_lo <= c["dte"] <= dte_hi and not (fresh_only and old(c))]
    bands = [b for b in PREFERRED_DTE if b[1] >= dte_lo and b[0] <= dte_hi] or [(dte_lo, dte_hi)]
    found: Dict[Tuple, Dict[str, Any]] = {}
    for lo, hi in bands:
        by_exp: Dict[str, List[dict]] = {}
        for c in calls:
            if lo <= c["dte"] <= hi:
                by_exp.setdefault(c["expiration"], []).append(c)
        for exp, legs in by_exp.items():
            legs.sort(key=lambda c: c["strike"])
            longs = [c for c in legs if (spot * 0.92 <= c["strike"] <= spot * 1.08)
                     or (c["delta"] is not None and 0.35 <= abs(c["delta"]) <= 0.70)]
            if not longs:
                longs = [c for c in legs if abs(c["strike"] - spot) / spot <= 0.12]
            for L in longs:
                for S in (c for c in legs if c["strike"] > L["strike"]):
                    oi_f = min(L["oi"] or 0.0, S["oi"] or 0.0)
                    vol_f = min(L["volume"] or 0.0, S["volume"] or 0.0)
                    if oi_f < min_oi or (min_vol > 0 and vol_f < min_vol):
                        continue
                    debit = L["mark"] - S["mark"]
                    width = S["strike"] - L["strike"]
                    if debit <= 0 or width < 1.0 or width > max(spot * 0.08, 2.5):
                        continue
                    ratio = debit / width
                    if not (0.12 <= ratio <= 0.80):
                        continue
                    rr = (width - debit) / debit
                    if rr < min_rr:
                        continue
                    atm_pen = abs(L["strike"] - spot) / spot
                    q = _quality(max(_spread_pct(L) or 0, _spread_pct(S) or 0), oi_f, vol_f)
                    T = max(L["dte"], 1) / 365.0
                    be = L["strike"] + debit
                    fair = (float(bs_call(spot, L["strike"], T, hv) - bs_call(spot, S["strike"], T, hv))
                            if hv else float("nan"))
                    p_be = float(1 - _ncdf((math.log(be / spot)) / (hv * math.sqrt(T)))) if hv else float("nan")
                    cand = {
                        "expiration": exp, "dte": L["dte"], "long_strike": L["strike"], "short_strike": S["strike"],
                        "debit": round(debit, 3), "width": round(width, 3), "debit_width": round(ratio, 3),
                        "reward_risk": round(rr, 2), "max_profit_pct": round(rr * 100, 1),
                        "pct_to_short": round((S["strike"] - spot) / spot * 100, 2),
                        "breakeven_pct": round((be / spot - 1) * 100, 2),
                        "value_at_hv": round(fair, 3), "value_minus_debit": round(fair - debit, 3),
                        "p_above_be_hv": round(p_be, 3),
                        "oi": oi_f, "volume": vol_f, "iv_long": L["iv"], "iv_short": S["iv"],
                        "pricing": f"{L['mark_src']}/{S['mark_src']}",
                        "stale": L["mark_src"] in STALE_SRC or S["mark_src"] in STALE_SRC,
                        "prior_session": old(L) or old(S),
                        "printed": " / ".join(_when(x.get("mark_time")) for x in (L, S)) if (L.get("mark_time") or S.get("mark_time")) else "",
                        "score": round(q * rr * (1 - min(atm_pen, 0.08) / 0.08 * 0.25), 4),
                    }
                    key = (exp, L["strike"], S["strike"])
                    if key not in found or cand["score"] > found[key]["score"]:
                        found[key] = cand
    return sorted(found.values(), key=lambda c: (c["max_profit_pct"], c["score"]), reverse=True)


def screen_debits(names: List[Tuple[str, float]], spots: Dict[str, float], hvs: Dict[str, float],
                  source: str, key: Optional[str], strip_quotes: bool, dte_lo: int, dte_hi: int,
                  min_oi: float, min_vol: float, min_rr: float, progress=None, fresh_only: bool = True,
                  live_spots: Optional[Dict[str, Dict[str, Any]]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pull every chain, then list the debits. Spot is the freshest of the chain's underlying price and the stock
    snapshot (both 15 minutes delayed on Starter plans), never the daily bars unless neither has one, because with
    today's unfinished bar dropped the last bar is yesterday's. Legs whose last print is from an earlier session
    than the latest one any chain printed in are left out when fresh_only is on."""
    today = date.today()
    if live_spots is None:
        live_spots = {}
        if source == "massive" and key:
            try:
                live_spots = massive_stock_spots([t for t, _ in names], key)
            except Exception:
                live_spots = {}

    def fetch(tk_sc):
        tk, sc = tk_sc
        try:
            raw = fetch_chain(tk, dte_hi, source, key, spots.get(tk) or 100.0, hvs.get(tk) or 0.3, strip_quotes)
        except Exception as e:
            return tk, sc, None, f"{type(e).__name__}: {e}"
        return tk, sc, [c for c in (extract_contract(r, today) for r in raw) if c], None

    got = []
    with ThreadPoolExecutor(max_workers=1 if source == "demo" else 4) as ex:
        futs = [ex.submit(fetch, x) for x in names]
        for i, f in enumerate(as_completed(futs), 1):
            got.append(f.result())
            if progress is not None:
                progress.progress(i / max(1, len(names)), text=f"Chains {i}/{len(names)}")
    sessions = [d for d in (chain_session(c) for _, _, c, _ in got if c) if d]
    ref = max(sessions) if sessions else None

    rows, verts = [], []
    for tk, sc, cons, err in got:
        row = {"ticker": tk, "score": sc, "spot": spots.get(tk), "hv20": hvs.get(tk), "atm_iv": None,
               "vrp": None, "n_contracts": 0, "n_verticals": 0, "pick": "", "error": err}
        if err is not None:
            rows.append(row)
            continue
        spot, s_src, s_t = pick_spot(cons, live_spots.get(tk), spots.get(tk))
        row["spot"], row["n_contracts"] = spot, len(cons)
        row["spot_src"], row["spot_time"] = s_src, _when(s_t)
        priced = [c for c in cons if c["mark"] is not None]
        if ref and priced:
            row["prints_this_session"] = sum(1 for c in priced if c.get("mark_date") == ref) / len(priced)
        if not cons or not spot:
            row["error"] = "empty chain" if not cons else "no spot"
            rows.append(row)
            continue
        iv, iv_dte = atm_iv(cons, spot)
        hv = hvs.get(tk)
        ev_exp, ev_mult = event_from_term(cons, spot)
        row["event_expiry"], row["event_fwdvar_x"] = ev_exp, ev_mult
        row["atm_iv"] = iv
        row["atm_iv_dte"] = iv_dte
        row["vrp"] = (iv - hv) if (iv is not None and hv) else None
        row["marked_by_quote"] = sum(1 for c in cons if c["mark_src"] == "mid")
        vs = list_debits(cons, spot, hv or 0.0, min_oi, min_vol, min_rr, dte_lo, dte_hi, ref, fresh_only)
        for v in vs:
            v.update({"ticker": tk, "score": sc, "spot": spot, "atm_iv": iv, "hv20": hv, "vrp": row["vrp"],
                      "event_inside": bool(ev_exp and v["expiration"] >= ev_exp)})
        row["n_verticals"] = len(vs)
        if vs:
            p = vs[0]
            row["pick"] = (f"{p['long_strike']:g}/{p['short_strike']:g}C {p['expiration']} ({p['dte']}d) "
                           f"debit {p['debit']:.2f} on {p['width']:g}, max profit {p['max_profit_pct']:.0f}%")
        rows.append(row)
        verts.extend(vs)
    order = {t: i for i, (t, _) in enumerate(names)}
    rows.sort(key=lambda r_: order.get(r_["ticker"], 999))
    R = pd.DataFrame(rows)
    R.attrs["session"] = ref.isoformat() if ref else None
    return R, pd.DataFrame(verts)


# ═══════════════════════════════════════════════════════════════════════════
#  KELLY SIZING
#  Scenarios: filtered-historical-simulation style paths (each historical h-day
#  path is rescaled from the vol at its start to today's vol), drift removed,
#  then the signal drift (from calibration) added back. Kelly maximizes
#  E[log(1 + f R)] over those scenarios. Estimation risk is handled with a block
#  Bayesian bootstrap (plus draws of the signal drift) and Baker-McHale-style
#  shrinkage k = f^2 / (f^2 + Var f). Optional Busseti-Ryu-Boyd drawdown cap:
#  E[(1 + f R)^-lambda] <= 1 with lambda = log(beta) / log(alpha).
# ═══════════════════════════════════════════════════════════════════════════

F_GRID = np.unique(np.concatenate([np.linspace(0.0, 0.05, 51), np.linspace(0.05, 0.995, 190)]))


def kelly_binary(p: float, b: float) -> float:
    """Classic Kelly: win b per 1 staked with probability p, else lose the stake."""
    if b <= 0:
        return 0.0
    return max(0.0, p - (1 - p) / b)


def kelly_two_outcome(p: float, gain: float, loss: float) -> float:
    """Position size (fraction of bankroll) for +gain with prob p, -loss otherwise.
    Capital at risk is f * loss."""
    if gain <= 0 or loss <= 0:
        return 0.0
    return max(0.0, p / loss - (1 - p) / gain)


def binary_shrink(p: float, b_or_gain: float, n: float, loss: Optional[float] = None) -> Tuple[float, float, float]:
    """Raw Kelly, Baker-McHale shrink factor and shrunk Kelly when p is estimated
    from n trials (Beta posterior variance)."""
    n = max(float(n), 1.0)
    var_p = p * (1 - p) / (n + 1)
    if loss is None:
        f = kelly_binary(p, b_or_gain)
        df_dp = 1 + 1 / b_or_gain
    else:
        f = kelly_two_outcome(p, b_or_gain, loss)
        df_dp = 1 / loss + 1 / b_or_gain
    var_f = var_p * df_dp ** 2
    k = f * f / (f * f + var_f) if f > 0 else 0.0
    return f, k, f * k


def growth_curve(R: np.ndarray, grid: np.ndarray = F_GRID) -> np.ndarray:
    R = R[np.isfinite(R)]
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.log1p(np.outer(R, grid)).mean(axis=0)
    return np.where(np.isfinite(g), g, -np.inf)


def kelly_from_returns(R: np.ndarray, f_cap: float = 0.995) -> Tuple[float, float]:
    """argmax_f E[log(1 + f R)] on [0, f_cap]: grid then golden-section refine."""
    R = R[np.isfinite(R)]
    if len(R) < 20 or R.mean() <= 0:
        return 0.0, 0.0
    grid = F_GRID[F_GRID <= f_cap]
    g = growth_curve(R, grid)
    i = int(np.argmax(g))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    fn = lambda f: float(np.mean(np.log1p(f * R))) if np.all(1 + f * R > 0) else -np.inf
    a, b = lo, hi
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(40):
        if fn(c) > fn(d):
            b = d
        else:
            a = c
        c, d = b - gr * (b - a), a + gr * (b - a)
    f = 0.5 * (a + b)
    return float(f), fn(f)


def drawdown_cap(R: np.ndarray, alpha: float, beta: float, f_cap: float = 0.995) -> float:
    """Largest f with E[(1+fR)^-lambda] <= 1 (Busseti, Ryu & Boyd 2016): keeps the
    probability of wealth ever falling to alpha below beta for repeated bets."""
    R = R[np.isfinite(R)]
    if len(R) < 20 or R.mean() <= 0 or not (0 < alpha < 1) or not (0 < beta < 1):
        return f_cap
    lam = math.log(beta) / math.log(alpha)
    h = lambda f: float(np.mean((1 + f * R) ** (-lam))) if np.all(1 + f * R > 0) else np.inf
    if h(f_cap) <= 1:
        return f_cap
    lo, hi = 0.0, f_cap
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if h(mid) <= 1:
            lo = mid
        else:
            hi = mid
    return lo


def path_scenarios(ohlc: pd.DataFrame, h: int, vol_now: float, mu_h: float = 0.0,
                   drift: str = "zero", frame: Optional[pd.DataFrame] = None,
                   condition: str = "ALL", min_n: int = 60) -> Optional[Dict[str, Any]]:
    """All overlapping h-session paths in the name's history, each rescaled by
    (today's daily vol / daily vol at its start). Arrays are log moves vs the
    start close, shape (n, h). drift='zero' removes the sample drift; 'historical'
    keeps it. mu_h (log return over h) is then added linearly."""
    df = ohlc.dropna(subset=["close"])
    c = df["close"].to_numpy(float)
    n = len(c)
    if n < 80 or h < 1 or vol_now <= 0:
        return None
    hi = df["high"].fillna(df["close"]).to_numpy(float)
    lo = df["low"].fillna(df["close"]).to_numpy(float)
    op = df["open"].fillna(df["close"]).to_numpy(float)
    lc = np.log(c)
    sig = pd.Series(np.r_[np.nan, np.diff(lc)]).rolling(20).std().to_numpy()
    starts = np.arange(21, n - h)
    ok = np.isfinite(sig[starts]) & (sig[starts] > 0)
    if condition == "MATCH" and frame is not None and "cluster" in frame:
        st_ = frame["cluster"].reindex(df.index).to_numpy()
        ok &= (st_[starts] == st_[-1])
    starts = starts[ok]
    if len(starts) < min_n:
        return None
    k = np.arange(1, h + 1)
    rows = starts[:, None] + k[None, :]
    base = lc[starts][:, None]
    scale = ((vol_now / math.sqrt(252)) / sig[starts])[:, None]
    C = (lc[rows] - base) * scale
    H = (np.log(hi[rows]) - base) * scale
    L = (np.log(lo[rows]) - base) * scale
    O = (np.log(op[rows]) - base) * scale
    adj = (mu_h / h) * k[None, :]
    if drift != "historical":
        adj = adj - (C[:, -1].mean() / h) * k[None, :]
    C, H, L, O = C + adj, H + adj, L + adj, O + adj
    return {"C": C, "H": H, "L": L, "O": O, "dates": df.index[starts], "blocks": (starts - starts[0]) // h,
            "n": len(starts), "n_eff": len(starts) / h, "h": h, "vol_now": vol_now, "mu_h": mu_h}


def shift_paths(sc: Dict[str, Any], dmu: float) -> Dict[str, Any]:
    """Same scenarios with the signal drift moved by dmu (log return over h)."""
    k = np.arange(1, sc["h"] + 1)[None, :] * (dmu / sc["h"])
    out = dict(sc)
    for key in ("C", "H", "L", "O"):
        out[key] = sc[key] + k
    out["mu_h"] = sc["mu_h"] + dmu
    return out


def vertical_returns(sc: Dict[str, Any], S0: float, K1: float, K2: float, debit: float) -> np.ndarray:
    """Return per $ of debit for a bull call spread held to expiry."""
    ST = S0 * np.exp(sc["C"][:, -1])
    payoff = np.clip(ST - K1, 0.0, K2 - K1)
    return payoff / debit - 1.0


def stock_trade_returns(sc: Dict[str, Any], stop: float, target: float) -> Tuple[np.ndarray, Dict[str, float]]:
    """Long from today's close with a stop and a target, exit at the horizon close
    otherwise. Gaps through a level fill at the open; a day that touches both
    levels is scored as a stop (daily bars can't order them)."""
    ls, lt = math.log(1 - stop), math.log(1 + target)
    n, h = sc["C"].shape
    out = np.full(n, np.nan)
    done = np.zeros(n, dtype=bool)
    hit_t = np.zeros(n, dtype=bool)
    hit_s = np.zeros(n, dtype=bool)
    for j in range(h):
        o, hh, ll = sc["O"][:, j], sc["H"][:, j], sc["L"][:, j]
        gap_dn = ~done & (o <= ls)
        out[gap_dn] = np.expm1(o[gap_dn]); hit_s |= gap_dn; done |= gap_dn
        gap_up = ~done & (o >= lt)
        out[gap_up] = np.expm1(o[gap_up]); hit_t |= gap_up; done |= gap_up
        s_ = ~done & (ll <= ls)
        out[s_] = -stop; hit_s |= s_; done |= s_
        t_ = ~done & (hh >= lt)
        out[t_] = target; hit_t |= t_; done |= t_
    left = ~done
    out[left] = np.expm1(sc["C"][left, -1])
    return out, {"p_target": float(hit_t.mean()), "p_stop": float(hit_s.mean()), "p_timeout": float(left.mean())}


def _block_dirichlet(blocks: np.ndarray, B: int, rng) -> np.ndarray:
    ub, inv = np.unique(blocks, return_inverse=True)
    w = rng.dirichlet(np.ones(len(ub)), size=B)[:, inv]
    counts = np.bincount(inv)[inv]
    w = w / counts
    return w / w.sum(axis=1, keepdims=True)


def kelly_with_uncertainty(make_R, sc: Dict[str, Any], mu_se: float = 0.0, f_cap: float = 0.995,
                           B: int = 120, seed: int = 7, dd: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    """make_R(scenarios) -> per-unit returns. Point estimate on the scenarios as
    given; uncertainty from block Bayesian bootstrap weights and, when mu_se > 0,
    draws of the signal drift. Returns raw f, shrink k, drawdown cap."""
    rng = np.random.default_rng(seed)
    R0 = make_R(sc)
    f_raw, g_raw = kelly_from_returns(R0, f_cap)
    res = {"f_raw": f_raw, "growth": g_raw, "mean_R": float(np.nanmean(R0)), "R": R0,
           "p_gain": float(np.mean(R0 > 0)), "n": sc["n"], "n_eff": sc["n_eff"]}
    zs = np.array([0.0]) if mu_se <= 0 else np.array([-1.38, -0.67, 0.0, 0.67, 1.38])
    grid = F_GRID[F_GRID <= f_cap]
    fb = []
    for z in zs:
        Rz = R0 if z == 0 else make_R(shift_paths(sc, z * mu_se))
        Rz = np.where(np.isfinite(Rz), Rz, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            Lm = np.log1p(np.outer(Rz, grid))
        Lm = np.where(np.isfinite(Lm), Lm, -1e6)
        W = _block_dirichlet(sc["blocks"], max(B // len(zs), 10), rng)
        gb = W @ Lm
        fb.append(grid[np.argmax(gb, axis=1)])
    fb = np.concatenate(fb)
    var_f = float(np.var(fb))
    res["f_boot_sd"] = math.sqrt(var_f)
    res["shrink"] = (f_raw ** 2 / (f_raw ** 2 + var_f)) if f_raw > 0 else 0.0
    res["f_dd"] = drawdown_cap(R0, dd[0], dd[1], f_cap) if dd else f_cap
    return res


# ---- calibration: the composite's percentile against what followed (run from the sidebar's Kelly rules) ----

CAL_WIDTHS = (0.5, 2.0, 3.0, 5.0)


def _fwd_extreme(df: pd.DataFrame, h: int, how: str) -> pd.DataFrame:
    """max/min over t+1..t+h (skips NaN inside the window)."""
    rev = df.iloc[::-1].rolling(h, min_periods=1)
    agg = rev.max() if how == "max" else rev.min()
    return agg.iloc[::-1].shift(-1)


def calibrate(comp: pd.DataFrame, P: Dict[str, pd.DataFrame], horizon: int = 5,
              warmup: int = 260, entry: str = "next_open", barrier: float = 0.03) -> Dict[str, Any]:
    c, hi, lo, op = P["close"], P["high"], P["low"], P["open"]
    comp = comp.reindex(index=c.index, columns=c.columns)
    E = op.shift(-1) if entry == "next_open" else c
    fh, fl = _fwd_extreme(hi, horizon, "max"), _fwd_extreme(lo, horizon, "min")
    end = c.shift(-horizon)
    ret = (end / E - 1.0) * 100.0
    mfe = (fh / E - 1.0) * 100.0
    mae = (1.0 - fl / E) * 100.0
    rngp = (fh - fl) / E * 100.0
    sig20 = np.log(c).diff().rolling(20).std()
    mfe_sig = (fh / E - 1.0) / (sig20 * math.sqrt(horizon))
    up_first = pd.DataFrame(np.inf, index=c.index, columns=c.columns)
    dn_first = up_first.copy()
    for k in range(1, horizon + 1):
        up_k = (hi.shift(-k) >= E * (1 + barrier)).to_numpy()
        dn_k = (lo.shift(-k) <= E * (1 - barrier)).to_numpy()
        u, d = up_first.to_numpy(), dn_first.to_numpy()
        up_first = pd.DataFrame(np.where(np.isinf(u) & up_k, k, u), index=c.index, columns=c.columns)
        dn_first = pd.DataFrame(np.where(np.isinf(d) & dn_k, k, d), index=c.index, columns=c.columns)
    # a same-day double touch counts as down-first (conservative)
    up_before = (up_first < dn_first).astype(float)

    n = len(c.index)
    lo_i, hi_i = warmup, n - horizon - 1
    if hi_i <= lo_i:
        return {"error": f"Need more history: {n} sessions, warm-up {warmup}, horizon {horizon}."}
    sl = slice(lo_i, hi_i)
    M = {"composite": comp, "fwd_ret_pct": ret, "range_pct": rngp, "mfe_pct": mfe,
         "mae_pct": mae, "mfe_sigma": mfe_sig, "up_first": up_before}
    arr = {k: v.iloc[sl].to_numpy(dtype=float) for k, v in M.items()}
    mask = np.isfinite(arr["composite"]) & np.isfinite(arr["fwd_ret_pct"]) & np.isfinite(arr["mfe_pct"])
    ri, ci = np.nonzero(mask)
    dates = c.index[sl][ri]
    df = pd.DataFrame({"date": dates, "ticker": c.columns[ci]})
    for k, v in arr.items():
        df[k] = v[ri, ci]
    df["close_up"] = (df["fwd_ret_pct"] > 0).astype(float)
    for w in CAL_WIDTHS:
        df[f"mfe_ge_{w:g}"] = (df["mfe_pct"] >= w).astype(float)
    df["bucket"] = pd.cut(df["composite"], [b[0] for b in CAL_BUCKETS] + [101],
                          labels=[b[2] for b in CAL_BUCKETS], right=False)
    df["xs_up"] = df["close_up"] - df.groupby("date")["close_up"].transform("mean")
    df["xs_ret"] = df["fwd_ret_pct"] - df.groupby("date")["fwd_ret_pct"].transform("mean")
    step_dates = set(c.index[sl][::horizon])
    return {
        "overlap": _cal_summary(df, "overlapping"),
        "nonoverlap": _cal_summary(df[df["date"].isin(step_dates)], "non-overlapping"),
        "daily": df.groupby(["date", "bucket"], observed=True).agg(
            n=("ticker", "size"), close_up=("close_up", "mean"), median_mfe=("mfe_pct", "median")
        ).reset_index(),
        "meta": {"score_start": str(c.index[lo_i].date()), "score_end": str(c.index[hi_i - 1].date()),
                 "n_dates": int(hi_i - lo_i), "n_name_days": int(len(df)), "horizon": horizon,
                 "warmup": warmup, "entry": entry, "barrier": barrier},
    }


def _cal_summary(df: pd.DataFrame, label: str) -> pd.DataFrame:
    out = []
    for lo, hi, name in CAL_BUCKETS:
        sub = df[df["bucket"] == name]
        n = int(len(sub))
        rec = {"sample": label, "bucket": name, "n": n,
               "n_names": int(sub["ticker"].nunique()) if n else 0,
               "n_dates": int(sub["date"].nunique()) if n else 0}
        if n >= 30:
            rec["close_up"] = float(sub["close_up"].mean())
            per_day = sub.groupby("date")["xs_up"].mean()
            rec["excess_up"] = float(per_day.mean())
            rec["t_excess"] = float(per_day.mean() / (per_day.std(ddof=1) / math.sqrt(len(per_day)))) \
                if len(per_day) > 2 and per_day.std(ddof=1) > 0 else np.nan
            per_ret = sub.groupby("date")["xs_ret"].mean()
            rec["excess_ret_pct"] = float(per_ret.mean())
            rec["excess_ret_se"] = float(per_ret.std(ddof=1) / math.sqrt(len(per_ret))) if len(per_ret) > 2 else np.nan
            rec["median_fwd_ret_pct"] = float(sub["fwd_ret_pct"].median())
            rec["median_range_pct"] = float(sub["range_pct"].median())
            rec["median_mfe_pct"] = float(sub["mfe_pct"].median())
            rec["median_mae_pct"] = float(sub["mae_pct"].median())
            rec["median_mfe_sigma"] = float(sub["mfe_sigma"].median())
            rec["p_up_first"] = float(sub["up_first"].mean())
            for w in CAL_WIDTHS:
                rec[f"p_mfe_ge_{w:g}"] = float(sub[f"mfe_ge_{w:g}"].mean())
            up, hit3 = rec["close_up"], rec.get("p_mfe_ge_3", 0)
            if up >= 0.55 and hit3 >= 0.55:
                rec["size_vs_unit"], rec["size_note"] = 1.0, "A - full unit"
            elif up >= 0.52 and hit3 >= 0.45:
                rec["size_vs_unit"], rec["size_note"] = 0.6, "B - 0.6x unit"
            else:
                rec["size_vs_unit"], rec["size_note"] = 0.0, "skip / research only"
        out.append(rec)
    return pd.DataFrame(out)


def signal_drift(calib: Optional[Dict[str, Any]], composite_pct: float, h: int) -> Tuple[float, float, str]:
    """Bucket excess return from the non-overlapping calibration sample, scaled to
    h sessions. Relative (cross-sectional) edge only; market drift stays zero."""
    if not calib or "res" not in calib or "error" in calib["res"] or not np.isfinite(_n(composite_pct, np.nan)):
        return 0.0, 0.0, "none"
    res = calib["res"]
    tab = res["nonoverlap"]
    cal_h = res["meta"]["horizon"]
    lab = next((b[2] for b in CAL_BUCKETS if b[0] <= composite_pct < b[1]), None)
    row = tab[tab["bucket"] == lab]
    if row.empty or "excess_ret_pct" not in row or not np.isfinite(_n(row["excess_ret_pct"].iloc[0], np.nan)):
        return 0.0, 0.0, "none"
    scale = h / cal_h
    mu = _n(row["excess_ret_pct"].iloc[0]) / 100.0 * scale
    se = _n(row["excess_ret_se"].iloc[0], 0.0) / 100.0 * scale
    return mu, se, lab


def atr_pct(ohlc: pd.DataFrame, n: int = 20) -> float:
    c, h, l = ohlc["close"], ohlc["high"], ohlc["low"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return _n(tr.iloc[-n:].mean() / c.iloc[-1], 0.03)


def size_rows(rows: List[Dict[str, Any]], bankroll: float, frac: float, max_loss_pct: float,
              regime_mult: float) -> List[Dict[str, Any]]:
    """Turn Kelly results into final fractions and dollars. Loss per unit staked
    is 1 for debits (premium) and the stop distance for stock trades."""
    out = []
    for r in rows:
        f_kelly = r["f_raw"] * r["shrink"] * frac * regime_mult
        f_dd = r.get("f_dd", 1.0)
        f_k = min(f_kelly, f_dd)
        loss_per_unit = r.get("loss_per_unit", 1.0)
        f_loss_cap = max_loss_pct / max(loss_per_unit, 1e-9)
        f_final = min(f_k, f_loss_cap)
        if r["f_raw"] <= 0:
            binding = "no edge"
        elif f_final < f_k - 1e-12:
            binding = "loss cap"
        elif f_dd < f_kelly - 1e-12:
            binding = "drawdown cap"
        else:
            binding = "kelly"
        if r.get("refuse"):
            f_final, binding = 0.0, "refuse list"
        r = dict(r)
        r.update({"f_final": f_final, "dollars": f_final * bankroll, "binding": binding,
                  "max_loss_pct_book": f_final * loss_per_unit})
        out.append(r)
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  EXPECTANCY AND KELLY  (Stocks > Expectancy & Kelly; also the Price action desk and the Strategy lab)
#  A trade's value is its whole distribution of outcomes, measured in R (profit / the risk taken):
#    win rate p, average win W and average loss L, payoff ratio b = W / L, breakeven win rate 1 / (1 + b),
#    expectancy E[R] = p W - (1 - p) L.
#  Kelly (Kelly 1956; Thorp 1997, "The Kelly criterion in blackjack, sports betting and the stock market") stakes the
#  fraction f of equity on 1R that maximizes E[log(1 + f R)]: p / L - (1 - p) / W for two outcomes, or the argmax over
#  the whole sample of R. Thorp's practical points carry the design: past Kelly, growth falls fast (about zero at twice
#  Kelly when outcomes are close to normal); half Kelly keeps about three quarters of the growth for half the
#  volatility; and estimated edges are smaller than they look, hence the Baker-McHale shrink. Bets here are taken in
#  sequence; trades that overlap in time share one bankroll, so per-trade Kelly is divided across the positions open.
#  Gates, judged only on trades that had closed by the signal close (no look-ahead):
#    Parker (Unknown Market Wizards): trade a system only while its equity curve is above its own average;
#    Soreide (2019 US Investing Champion): cut risk when recent trades stop paying (last n trades' mean R below zero).
#  Drawdown ladder (Dhaliwal, Unknown Market Wizards): halve size at a 5% drawdown, halve again at 8%, stop at 15%;
#    here a stopped book restarts at quarter size when the setup's own equity curve is back above its average.
# ═══════════════════════════════════════════════════════════════════════════

EXP_LADDER = ((0.05, 0.5), (0.08, 0.25), (0.15, 0.0))     # (drawdown from peak, size multiplier)
EXP_GATE_N = {"parker": 20, "recent": 10}
EXP_KEYS = ["n", "win", "avg_win", "avg_loss", "payoff", "be_win", "margin", "er", "kelly2", "kelly", "shrink",
            "kelly_shrunk", "half_share", "g_kelly", "g_double", "skew", "p05", "p25", "p50", "p75", "p95", "tail5", "big3"]


def growth_rate(r: np.ndarray, f: float) -> float:
    """E[log(1 + f R)] per bet; -inf if any outcome would wipe out the stake."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if not len(r):
        return np.nan
    x = 1.0 + f * r
    if np.any(x <= 0):
        return -np.inf
    return float(np.mean(np.log(x)))


def expectancy_stats(r: np.ndarray, n_eff: Optional[float] = None) -> Dict[str, float]:
    """The distribution of outcomes in R, summarized for expectancy and Kelly. n_eff = independent observations
    behind the estimate (signal dates for a setup), used by the Baker-McHale shrink."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    out: Dict[str, float] = {k: np.nan for k in EXP_KEYS}
    out["n"] = float(len(r))
    if not len(r):
        return out
    win = r > 0
    p = float(win.mean())
    W = float(r[win].mean()) if win.any() else 0.0
    L = float(-r[~win].mean()) if (~win).any() else 0.0
    b = W / L if L > 0 else np.inf
    be = 1.0 / (1.0 + b) if np.isfinite(b) else 0.0
    out.update({"win": p, "avg_win": W, "avg_loss": L, "payoff": b, "be_win": be, "margin": p - be, "er": float(r.mean())})
    if W > 0 and L > 0:
        out["kelly2"] = min(kelly_two_outcome(p, W, L), 1.0)
        _, k_, _ = binary_shrink(p, W, float(n_eff or len(r)), L)
        out["shrink"] = k_
    elif W > 0:
        out["kelly2"], out["shrink"] = 1.0, 1.0
    else:
        out["kelly2"], out["shrink"] = 0.0, 0.0
    f, g = kelly_from_returns(r)
    out["kelly"], out["g_kelly"] = f, (g if f > 0 else 0.0)
    out["kelly_shrunk"] = f * _n(out["shrink"], 0.0)
    if f > 0 and g > 0:
        out["half_share"] = growth_rate(r, f / 2) / g
        out["g_double"] = growth_rate(r, min(2 * f, 0.995))
    sd = float(r.std())
    out["skew"] = float(np.mean((r - r.mean()) ** 3) / sd ** 3) if sd > 0 else np.nan
    for q, k in ((5, "p05"), (25, "p25"), (50, "p50"), (75, "p75"), (95, "p95")):
        out[k] = float(np.percentile(r, q))
    tot = float(r.sum())
    top = np.sort(r)[::-1][:max(1, int(math.ceil(0.05 * len(r))))]
    out["tail5"] = float(top.sum() / tot) if tot > 0 else np.nan
    out["big3"] = float((r >= 3).mean())
    return out


def r_path_stats(r_seq: np.ndarray) -> Dict[str, float]:
    """For trades in the order they were taken: longest run of losers and the deepest fall of the running sum of R."""
    r = np.asarray(r_seq, float)
    r = r[np.isfinite(r)]
    if not len(r):
        return {"streak": 0.0, "dd_r": np.nan}
    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    cum = np.cumsum(r)
    dd = float(np.max(np.maximum.accumulate(np.r_[0.0, cum]) - np.r_[0.0, cum]))
    return {"streak": float(best), "dd_r": dd}


def open_at_once(e: np.ndarray, hold: np.ndarray) -> float:
    """Average number of trades open on the sessions when at least one is open (entry index e, `hold` sessions)."""
    e = np.asarray(e, np.int64)
    hold = np.asarray(hold, np.int64)
    ok = (e >= 0) & (hold > 0)
    if not ok.any():
        return np.nan
    e, hold = e[ok], hold[ok]
    n = int((e + hold).max()) + 2
    d = np.zeros(n)
    np.add.at(d, e, 1.0)
    np.add.at(d, e + hold, -1.0)
    live = np.cumsum(d)[:-1]
    busy = live > 0
    return float(live[busy].mean()) if busy.any() else np.nan


def gate_labels(ev: pd.DataFrame, mode: str = "parker", n: Optional[int] = None) -> np.ndarray:
    """Per event: 'gate on', 'gate off' or 'warming up', judged on the same setup's trades that had closed by the
    signal-day close. parker: running sum of R at or above its n-trade average. recent: the last n closed trades'
    mean R at or above zero."""
    n = int(n or EXP_GATE_N.get(mode, 20))
    out = np.full(len(ev), "warming up", dtype=object)
    if not len(ev) or "exit_date" not in ev:
        return out
    status = ev["status"].to_numpy()
    exits = pd.to_datetime(ev["exit_date"]).to_numpy("datetime64[ns]")
    sig = pd.to_datetime(ev["date"]).to_numpy("datetime64[ns]")
    rr = ev["r"].to_numpy(float)
    done = (status == 0) & ~np.isnat(exits) & np.isfinite(rr)
    for _, pos in ev.groupby("setup", sort=False).indices.items():
        pos = np.asarray(pos)
        cl = pos[done[pos]]
        if not len(cl):
            continue
        order = np.argsort(exits[cl], kind="stable")
        ex, r_ = exits[cl][order], rr[cl][order]
        cum = np.cumsum(r_)
        k = np.searchsorted(ex, sig[pos], side="right")             # trades closed on or before the signal day
        ok = k >= n
        last = np.clip(k - 1, 0, None)
        if mode == "recent":
            cs = np.r_[0.0, cum]
            on = (cs[k] - cs[np.clip(k - n, 0, None)]) / n >= 0
        else:
            ma = pd.Series(cum).rolling(n, min_periods=n).mean().to_numpy()
            on = cum[last] >= np.where(np.isfinite(ma[last]), ma[last], np.inf)
        out[pos] = np.where(~ok, "warming up", np.where(on, "gate on", "gate off"))
    return out


def ladder_mult(dd: float, ladder=EXP_LADDER) -> float:
    m = 1.0
    for lvl, mult in ladder:
        if dd >= lvl - 1e-12:
            m = mult
    return m


def simulate_sequence(r_seq: np.ndarray, f: float, ladder=None, resume: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Equity path from staking f of equity on 1R for each trade in order. With a ladder the stake shrinks with the
    drawdown from the peak; at a zero step trading stops and restarts at the last non-zero step when resume[i] is True
    (the setup's own equity curve back above its average), with the drawdown measured from that restart."""
    r = np.asarray(r_seq, float)
    eq, peak, path, taken, stopped, floor_eq = 1.0, 1.0, [1.0], 0, False, None
    restart = min((m for _, m in ladder if m > 0), default=0.25) if ladder else 1.0
    stop_lvl = max((lvl for lvl, m in ladder if m <= 0), default=1.0) if ladder else 1.0
    for i, x in enumerate(r):
        if not np.isfinite(x):
            path.append(eq)
            continue
        m = 1.0
        if ladder:
            if stopped:
                if resume is not None and bool(resume[i]):
                    stopped, floor_eq = False, eq
                else:
                    path.append(eq)
                    continue
            m = ladder_mult(1.0 - eq / peak, ladder)
            if m <= 0:
                if floor_eq is not None and eq > floor_eq * (1.0 - stop_lvl):
                    m = restart                                 # restarted: quarter size until the drawdown heals
                else:
                    stopped, floor_eq = True, None
                    path.append(eq)
                    continue
        eq = max(eq * (1.0 + f * m * x), 0.0)
        taken += 1
        if eq >= peak:
            peak, floor_eq = eq, None
        path.append(eq)
    p = np.array(path)
    dd = float(np.max(1 - p / np.maximum.accumulate(p))) if len(p) else np.nan
    return {"path": p, "final": float(p[-1]), "maxdd": dd, "taken": taken, "skipped": int(np.isfinite(r).sum()) - taken}


def simulate_dated(entry, exit_, r: np.ndarray, f: float, ladder=None, resume: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Overlapping trades on one bankroll. Each trade risks f (times the ladder step) of equity as of its entry date
    and books f x R on its exit date; on a date, entries are sized before that date's exits are booked. With a ladder,
    a zero step stops new entries until resume[i] is True for a later signal (restart at the last non-zero step);
    a restarted book stops again if it loses the zero step's depth from the restart point."""
    ent = pd.to_datetime(pd.Series(entry)).to_numpy("datetime64[ns]")
    ex = pd.to_datetime(pd.Series(exit_)).to_numpy("datetime64[ns]")
    r = np.asarray(r, float)
    ok = np.isfinite(r) & ~np.isnat(ent) & ~np.isnat(ex)
    idx = np.flatnonzero(ok)
    empty = {"dates": pd.DatetimeIndex([]), "path": np.array([1.0]), "final": 1.0, "maxdd": 0.0, "taken": 0, "skipped": 0,
             "cagr": np.nan, "years": np.nan}
    if not len(idx):
        return empty
    dates = np.unique(np.r_[ent[idx], ex[idx]])
    e_pos, x_pos = np.searchsorted(dates, ent[idx]), np.searchsorted(dates, ex[idx])
    x_pos = np.maximum(x_pos, e_pos)
    ent_at: Dict[int, List[int]] = {}
    ex_at: Dict[int, List[int]] = {}
    for k, (a, b) in enumerate(zip(e_pos, x_pos)):
        ent_at.setdefault(int(a), []).append(k)
        ex_at.setdefault(int(b), []).append(k)
    rr = r[idx]
    rs = (np.asarray(resume, bool)[idx] if resume is not None else None)
    stake = np.zeros(len(idx))
    taken = np.zeros(len(idx), bool)
    restart = min((m for _, m in ladder if m > 0), default=0.25) if ladder else 1.0
    stop_lvl = max((lvl for lvl, m in ladder if m <= 0), default=1.0) if ladder else 1.0
    eq, peak, stopped, floor_eq = 1.0, 1.0, False, None
    path = np.empty(len(dates))
    for di in range(len(dates)):
        for k in ent_at.get(di, []):
            m = 1.0
            if ladder:
                if stopped:
                    if rs is not None and rs[k]:
                        stopped, floor_eq = False, eq
                    else:
                        continue
                m = ladder_mult(1.0 - eq / peak, ladder)
                if m <= 0:
                    if floor_eq is not None and eq > floor_eq * (1.0 - stop_lvl):
                        m = restart
                    else:
                        stopped, floor_eq = True, None
                        continue
            stake[k], taken[k] = f * m * eq, True
        for k in ex_at.get(di, []):
            if taken[k]:
                eq = max(eq + stake[k] * rr[k], 0.0)
        if eq >= peak:
            peak, floor_eq = eq, None
        path[di] = eq
    full = np.r_[1.0, path]
    dd = float(np.max(1 - full / np.maximum.accumulate(full)))
    years = (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25
    final = float(path[-1])
    cagr = final ** (1 / years) - 1 if years > 0.25 and final > 0 else np.nan
    return {"dates": pd.DatetimeIndex(dates), "path": path, "final": final, "maxdd": dd, "taken": int(taken.sum()),
            "skipped": int(len(idx) - taken.sum()), "cagr": cagr, "years": years}


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def lbr_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Every LBR indicator as a time series (lower-case OHLC input)."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = _wilder(tr, 14)
    pdi = 100 * _wilder(pdm, 14) / atr.replace(0, np.nan)
    mdi = 100 * _wilder(mdm, 14) / atr.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = _wilder(dx, 14)
    f = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "atr": atr, "adx": adx, "pdi": pdi, "mdi": mdi})
    f["adx_up"] = adx > adx.shift()
    f["ema20"] = c.ewm(span=20, adjust=False).mean()
    f["sma5"] = c.rolling(5).mean()
    f["osc"] = c.rolling(3).mean() - c.rolling(10).mean()
    f["sig"] = f["osc"].rolling(16).mean()
    f["roc2"] = c.pct_change(2, fill_method=None) * 100
    rng = (h - l).replace(0, np.nan)
    f["rng"] = rng
    f["body"] = (c - o).abs() / rng * 100
    f["clv"] = (c - l) / rng
    f["strong"] = (adx >= 32) & f["adx_up"]
    f["trend_up"] = (adx >= 30) & f["adx_up"] & (pdi > mdi) & (c > f["ema20"])
    f["trend_dn"] = (adx >= 30) & f["adx_up"] & (mdi > pdi) & (c < f["ema20"])
    f["touch"] = ((l <= f["ema20"]) & (f["ema20"] <= h)) | ((c - f["ema20"]).abs() <= 0.25 * atr)
    # confirmed fractal swings (wing 2): a swing at j is known at j+2
    hv, lv = h.to_numpy(float), l.to_numpy(float)
    n = len(df)
    sh, sl = np.zeros(n, bool), np.zeros(n, bool)
    for j in range(2, n - 2):
        if hv[j] == hv[j - 2:j + 3].max() and hv[j] > hv[j - 1] and hv[j] > hv[j + 1]:
            sh[j] = True
        if lv[j] == lv[j - 2:j + 3].min() and lv[j] < lv[j - 1] and lv[j] < lv[j + 1]:
            sl[j] = True
    idx = np.arange(n, dtype=float)
    last_sh = pd.Series(np.where(sh, idx, np.nan)).ffill().shift(2).to_numpy()
    last_sl = pd.Series(np.where(sl, idx, np.nan)).ffill().shift(2).to_numpy()
    f["age_hi"] = idx - last_sh
    f["age_lo"] = idx - last_sl
    f["swing_hi_px"] = pd.Series(np.where(sh, hv, np.nan)).ffill().shift(2).to_numpy()
    f["swing_lo_px"] = pd.Series(np.where(sl, lv, np.nan)).ffill().shift(2).to_numpy()
    # 20-day extremes (prior 20 sessions) and how old they are
    f["h20"] = h.shift(1).rolling(20).max()
    f["l20"] = l.shift(1).rolling(20).min()
    f["h20_age"] = h.shift(1).rolling(20).apply(lambda w: 19 - int(np.argmax(w)), raw=True) + 1
    f["l20_age"] = l.shift(1).rolling(20).apply(lambda w: 19 - int(np.argmin(w)), raw=True) + 1
    f["nr7"] = rng <= rng.rolling(7).min() * 1.001
    small = rng < 0.75 * atr
    f["small3"] = small & small.shift(1, fill_value=False) & small.shift(2, fill_value=False)
    f["side5"] = np.where(c >= f["sma5"], 1, -1)
    f["cross5_up"] = (c.shift() <= f["sma5"].shift()) & (c > f["sma5"])
    f["cross5_dn"] = (c.shift() >= f["sma5"].shift()) & (c < f["sma5"])
    return f


def lbr_events(f: pd.DataFrame) -> pd.DataFrame:
    """Historical setup flags, one column per setup, +1 long / -1 short / 0 none."""
    c, h, l = f["close"], f["high"], f["low"]
    ev = pd.DataFrame(index=f.index)
    ev["holy_grail"] = np.where(f["trend_up"] & f["touch"], 1, np.where(f["trend_dn"] & f["touch"], -1, 0))
    soup_l = (l < f["l20"]) & (c > f["l20"]) & (f["l20_age"] >= 4)
    soup_s = (h > f["h20"]) & (c < f["h20"]) & (f["h20_age"] >= 4)
    ev["turtle_soup"] = np.where(soup_l, 1, np.where(soup_s, -1, 0))
    pb, pclv = f["body"].shift(), f["clv"].shift()
    t_long = (pb >= 80) & (pclv <= 0.20) & (l < l.shift()) & (c > l.shift())
    t_short = (pb >= 80) & (pclv >= 0.80) & (h > h.shift()) & (c < h.shift())
    ev["eighty_twenty"] = np.where(t_long, 1, np.where(t_short, -1, 0))
    ev["sma5_flip"] = np.where(f["cross5_up"], 1, np.where(f["cross5_dn"], -1, 0))
    strong_up = f["strong"] & (c > f["ema20"])
    strong_dn = f["strong"] & (c < f["ema20"])
    buy_age = np.where(strong_up, f["age_hi"].isin([1, 2]), f["age_hi"].isin([2, 3]))
    sell_age = np.where(strong_dn, f["age_lo"].isin([1, 2]), f["age_lo"].isin([2, 3]))
    buy_day = buy_age & (f["age_hi"] <= f["age_lo"].fillna(99))
    sell_day = sell_age & (f["age_lo"] <= f["age_hi"].fillna(99))
    ev["taylor"] = np.where(buy_day, 1, np.where(sell_day, -1, 0))
    lo5 = l.rolling(5).apply(lambda w: 4 - int(np.argmin(w)), raw=True)
    hi5 = h.rolling(5).apply(lambda w: 4 - int(np.argmax(w)), raw=True)
    c_at_lo = pd.Series([c.iloc[i - int(k)] if np.isfinite(k) else np.nan for i, k in enumerate(lo5)], index=f.index)
    c_at_hi = pd.Series([c.iloc[i - int(k)] if np.isfinite(k) else np.nan for i, k in enumerate(hi5)], index=f.index)
    rally = lo5.isin([2, 3, 4]) & (c > c_at_lo)      # rally off a relative low looks good -> she sells
    dip = hi5.isin([2, 3, 4]) & (c < c_at_hi)        # 2-4 days off a relative high -> buy time
    ev["wizard_rhythm"] = np.where(dip, 1, np.where(rally, -1, 0))
    ev["nr_contraction"] = np.where((f["nr7"] | f["small3"]) & ~f["strong"], 1, 0)  # direction-free
    return ev


def lbr_snapshot(sym: str, name: str, group: str, sleeve: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Today's read for one instrument (same fields the HTML desk shows)."""
    f = lbr_frame(df)
    ev = lbr_events(f)
    i = len(f) - 1
    r, p = f.iloc[i], f.iloc[i - 1]
    close, open_, hi, lo = float(r.close), float(r.open), float(r.high), float(r.low)
    adx_now, rising = float(r.adx), bool(r.adx_up)
    if r.trend_up:
        env = "TREND UP"
    elif r.trend_dn:
        env = "TREND DOWN"
    elif adx_now < 20:
        env = "BALANCE"
    elif adx_now >= 25:
        env = "LEAN TREND"
    else:
        env = "TRANSITION"
    age_hi, age_lo = r.age_hi, r.age_lo
    tay = int(ev["taylor"].iloc[i])
    if tay == 1:
        taylor = f"BUY-DAY search (swing high {int(age_hi)}d ago)"
    elif tay == -1:
        taylor = f"SELL-DAY search (swing low {int(age_lo)}d ago)"
    elif np.isfinite(age_hi) and age_hi <= 5:
        taylor = f"cycle day {int(age_hi)} off swing high"
    elif np.isfinite(age_lo):
        taylor = f"cycle day {int(age_lo)} off swing low"
    else:
        taylor = "—"
    s5, s5p = float(r.sma5), float(p.sma5)
    if r.cross5_dn:
        sma_state = "CROSS DOWN"
    elif r.cross5_up:
        sma_state = "CROSS UP"
    elif close > s5 and s5 >= s5p:
        sma_state = "ABOVE / rising"
    elif close < s5 and s5 <= s5p:
        sma_state = "BELOW / falling"
    else:
        sma_state = "ABOVE" if close > s5 else "BELOW"
    hist_now, hist_prev = float(r.osc - r.sig), float(p.osc - p.sig)
    if p.osc <= p.sig and r.osc > r.sig and r.osc > 0:
        osc_state = "FIRST CROSS UP"
    elif p.osc >= p.sig and r.osc < r.sig and r.osc < 0:
        osc_state = "FIRST CROSS DOWN"
    elif hist_now > hist_prev and r.osc > p.osc and close > r.ema20:
        osc_state = "BULL HOOK"
    elif hist_now < hist_prev and r.osc < p.osc and close < r.ema20:
        osc_state = "BEAR HOOK"
    else:
        osc_state = "ABOVE SIGNAL" if r.osc > r.sig else "BELOW SIGNAL"
    side = f["side5"].to_numpy()
    streak = 1
    for k in range(i - 1, 4, -1):
        if side[k] == side[i]:
            streak += 1
        else:
            break
    sma_streak = int(streak * side[i])
    setups = []
    hg, ts, et = int(ev["holy_grail"].iloc[i]), int(ev["turtle_soup"].iloc[i]), int(ev["eighty_twenty"].iloc[i])
    if hg:
        setups.append(f"HOLY GRAIL {'long' if hg > 0 else 'short'} armed (tag is not the entry)")
    if ts:
        setups.append(f"TURTLE SOUP {'long (20d low failed)' if ts > 0 else 'short (20d high failed)'}")
    if et:
        setups.append(f"80-20 triggered {'long' if et > 0 else 'short'}")
    elif float(p.body) >= 80 and (float(p.clv) <= 0.2 or float(p.clv) >= 0.8):
        setups.append("80-20 armed (one-sided prior candle; needs a break and close back inside)")
    if int(ev["nr_contraction"].iloc[i]):
        setups.append("NR7 / 3 small ranges: skip the first swing, watch the break")
    if close >= float(r.h20) * 0.998 or hi >= float(r.h20):
        if not ts:
            setups.append("testing 20-day high")
    if close <= float(r.l20) * 1.002 or lo <= float(r.l20):
        if not ts:
            setups.append("testing 20-day low")
    if np.isfinite(r.swing_hi_px) and hi > r.swing_hi_px and age_hi >= 3:
        setups.append("last swing high taken out")
    if np.isfinite(r.swing_lo_px) and lo < r.swing_lo_px and age_lo >= 3:
        setups.append("last swing low taken out")
    wiz = int(ev["wizard_rhythm"].iloc[i])
    rhythm = ("Buy window: 2-4 days off a relative high" if wiz == 1 else
              "Sell window: rally 2-4 days off a relative low looks good" if wiz == -1 else "Mid-rhythm")
    wk = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    weekly = "WEEKLY mixed"
    if len(wk) >= 8:
        w_c, w_s5 = float(wk["close"].iloc[-1]), float(wk["close"].rolling(5).mean().iloc[-1])
        w_hi, w_lo = float(wk["high"].iloc[-8:-1].max()), float(wk["low"].iloc[-8:-1].min())
        weekly = ("WEEKLY markup / 8w high" if (w_c > w_s5 and w_c >= w_hi) else
                  "WEEKLY markdown / 8w low" if (w_c < w_s5 and w_c <= w_lo) else
                  "WEEKLY above 5" if w_c > w_s5 else "WEEKLY below 5")
    prev_close = float(p.close)
    gap = (open_ / prev_close - 1) * 100
    session = (close / open_ - 1) * 100
    expansion = float(r.rng) > 1.5 * float(r.atr)
    if sleeve == "PC1" and (expansion or abs(session) > 0.4 or abs(gap) > 0.35):
        pc = "PC1 day piece"
    elif hg or tay:
        pc = "PC2 swing"
    elif weekly.startswith(("WEEKLY markup", "WEEKLY markdown")) or bool(r.strong):
        pc = "PC3 weekly"
    elif et or ts:
        pc = "PC4 fade"
    elif sleeve == "RS":
        pc = "RS color"
    else:
        pc = "SIT / one swing only"
    if bool(r.strong):
        play = "Do not fade. First pullback only; ADX above 32 and rising is off-limits for countertrend."
    elif env in ("BALANCE", "TRANSITION") or not (r.trend_up or r.trend_dn):
        play = "Balance: sell a test above yesterday's high, buy a test below yesterday's low. One trade."
    else:
        play = "Transition: wait for the check-mark off yesterday's high or low. No chase."
    working_long = close > open_ and close > prev_close and close > s5
    working_short = close < open_ and close < prev_close and close < s5
    carry = ("long carry allowed (working); a gap tomorrow is the take" if working_long and not r.trend_dn else
             "short carry allowed (working); a gap tomorrow is the take" if working_short and not r.trend_up else
             "do not carry a loser: scratch, play tomorrow")
    atr_now = float(r.atr)
    box_hi, box_lo = float(f["high"].iloc[i - 19:i + 1].max()), float(f["low"].iloc[i - 19:i + 1].min())
    box_mid = (box_hi + box_lo) / 2
    box_pos = (close - box_lo) / (box_hi - box_lo) if box_hi > box_lo else 0.5
    sells = []
    if tay == -1 or wiz == -1:
        sells.append("S1 Taylor time: sell the rally, no price target")
    if tay == 1 or wiz == 1:
        sells.append("S1 Taylor time: cover into the buy-day decline")
    trail_l = float(f["high"].iloc[i - 9:i + 1].max()) - 1.5 * atr_now
    trail_s = float(f["low"].iloc[i - 9:i + 1].min()) + 1.5 * atr_now
    if close < trail_l and close < r.ema20:
        sells.append(f"S2 ATR trail hit for longs ({trail_l:,.2f})")
    if close > trail_s and close > r.ema20:
        sells.append(f"S2 ATR trail hit for shorts ({trail_s:,.2f})")
    if "last swing low taken out" in setups or (box_pos < 0.5 and prev_close >= box_mid):
        sells.append("S3 structure: swing low or box midpoint lost")
    if "last swing high taken out" in setups or (box_pos > 0.5 and prev_close <= box_mid):
        sells.append("S3 structure: swing high or box midpoint reclaimed")
    if r.cross5_dn or r.cross5_up:
        sells.append(f"S4 5-SMA model flip {'down' if r.cross5_dn else 'up'}")
    elif abs(sma_streak) >= 3:
        sells.append(f"S4 5-SMA persistence intact ({sma_streak:+d} closes)")
    clv = float(r.clv)
    if hi > open_ and clv <= 0.30 and close < prev_close:
        sells.append("S5 last-hour tell: morning rally, weak close")
    if lo < open_ and clv >= 0.70 and close > prev_close:
        sells.append("S5 last-hour tell: morning weakness, strong close")
    if not sells:
        sells.append("no sell rule live: manage, do not invent a target")
    close_q = "strong close" if clv >= 0.7 else "weak close" if clv <= 0.3 else "mid close"
    sentence = (f"{name}: {env}, {weekly.lower()}, 5-SMA {sma_state.lower()}, 3/10 {osc_state.lower()}, {close_q}. "
                f"{taylor}. {setups[0] if setups else 'No classic setup armed'}. Route {pc}. {play}")
    c = f["close"]
    return {"symbol": sym, "name": name, "group": group, "sleeve": sleeve, "date": f.index[i].strftime("%Y-%m-%d"),
            "close": close, "adx": adx_now, "adx_rising": rising, "pdi": float(r.pdi), "mdi": float(r.mdi),
            "atr": atr_now, "env": env, "taylor": taylor, "sma5_state": sma_state, "sma_streak": sma_streak,
            "sma_flip": bool(r.cross5_dn or r.cross5_up), "osc_state": osc_state, "roc2": float(r.roc2),
            "rhythm": rhythm, "weekly": weekly, "setups": setups, "sells": sells, "pc": pc, "play": play,
            "carry": carry, "gap_pct": gap, "prev_high": float(p.high), "prev_low": float(p.low), "box_pos": box_pos,
            "ret_1": (close / prev_close - 1) * 100, "ret_20": float(c.pct_change(20, fill_method=None).iloc[i] * 100),
            "ret_120": float(c.pct_change(120, fill_method=None).iloc[i] * 100) if i >= 120 else float("nan"),
            "sentence": sentence}
RS8_PRESETS = {
    "all": ("All", lambda d: pd.Series(True, index=d.index)),
    "blue": ("RS-line high", lambda d: d["rs_nh_252"]),
    "break": ("NH on breakout", lambda d: d["rs_nh_on_breakout"]),
    "pocket": ("8-week pocket", lambda d: d["in_8w_pocket"]),
    "cm": ("ChartMaster", lambda d: d["chartmaster_pullback"]),
    "box": ("BoxTrader", lambda d: d["boxtrader_trigger"]),
    "near": ("Near 10/20/50", lambda d: d["near_10_20_50"]),
    "hv": ("HV1 in 15d", lambda d: d["hv1_15d"]),
    "ext": ("Extended > 15%", lambda d: d["ext_8w"] > 15),
    "dip": ("Short-term oversold: RSI(2) < 10 or IBS < 0.2", lambda d: d["st_oversold"]),
    "stretch": ("Short-term stretched: RSI(2) > 95 and IBS > 0.8 (wait)", lambda d: d["st_stretched"]),
    "atr3": ("More than 3 ATR over the 21-day EMA", lambda d: d["ext21_atr"] > 3),
}


def _ibd_raw(c: pd.Series) -> float:
    def r(n):
        return (c.iloc[-1] / c.iloc[-1 - n] - 1) * 100 if len(c) > n else np.nan
    return 0.4 * r(63) + 0.2 * r(126) + 0.2 * r(189) + 0.2 * r(252)


def _weekly_ema8(c: pd.Series) -> pd.Series:
    wk = c.resample("W-FRI").last().dropna()
    e = wk.ewm(span=8, adjust=False).mean()
    return e.reindex(c.index, method="bfill")


def rs8_one(sym: str, df: pd.DataFrame, spy: pd.Series, near_band: float = 4.5,
            pocket: Tuple[float, float] = (-3.0, 6.0)) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    d = df.join(spy.rename("spy"), how="inner").dropna(subset=["close", "spy"])
    if len(d) < 260:
        return None
    c, h, l, v = d["close"], d["high"], d["low"], d["volume"]
    rs = c / d["spy"]
    rs_max252 = rs.rolling(252, min_periods=200).max()
    nh_series = rs >= rs_max252 * 0.99999
    rs_w = rs.resample("W-FRI").last().dropna()
    last_day = d.index[-1]
    forming = last_day.weekday() != 4                       # last weekly bucket still open
    completed = rs_w.iloc[:-1] if forming else rs_w
    nh_weekly = bool(len(completed) > 52 and completed.iloc[-1] >= completed.iloc[-53:].max())
    nh_forming = bool(len(rs_w) > 52 and rs_w.iloc[-1] >= rs_w.iloc[-53:].max())
    sma = {n_: c.rolling(n_).mean() for n_ in (10, 20, 50, 200)}
    e21 = c.ewm(span=21, adjust=False).mean()
    e40 = c.ewm(span=40, adjust=False).mean()
    e8 = _weekly_ema8(c)
    wk_c = c.resample("W-FRI").last().dropna()
    s8 = wk_c.rolling(8).mean().reindex(c.index, method="bfill")
    e8_w = wk_c.ewm(span=8, adjust=False).mean()
    e8_rising = bool(len(e8_w) > 1 and e8_w.iloc[-1] > e8_w.iloc[-2])
    px = float(c.iloc[-1])

    def ext(line):
        return (px / float(line.iloc[-1]) - 1) * 100

    ex = {"ext_10": ext(sma[10]), "ext_20": ext(sma[20]), "ext_50": ext(sma[50]),
          "ext_21": ext(e21), "ext_8w": ext(e8), "ext_40": ext(e40), "ext_8w_sma": ext(s8)}
    near = min(abs(ex["ext_10"]), abs(ex["ext_20"]), abs(ex["ext_50"])) <= near_band
    in_pocket = pocket[0] <= ex["ext_8w"] <= pocket[1] and e8_rising
    rs_nh_252 = bool(nh_series.iloc[-1])
    rs_nh_63 = bool(rs.iloc[-1] >= rs.iloc[-63:].max() * 0.99999)
    price_nh = bool(px >= c.iloc[-252:].max() * 0.99999)
    sma10_gt_20 = bool(sma[10].iloc[-1] > sma[20].iloc[-1])
    brk_h = bool(px > float(h.iloc[-2]))
    brk_c = bool(px > float(c.iloc[-2]))
    vmax252 = v.rolling(252, min_periods=120).max()
    hv1 = v >= vmax252 * 0.99999
    up = c.diff() > 0
    vol50 = v.iloc[-50:]
    ud50 = float(vol50[up.iloc[-50:]].sum() / max(vol50[~up.iloc[-50:]].sum(), 1.0))
    loc = near and sma10_gt_20
    osd = lg_oversold(d[["open"]].rename(columns={"open": sym}) if "open" in d else c.to_frame(sym), h.to_frame(sym),
                      l.to_frame(sym), c.to_frame(sym))
    ibs_, rsi2_ = float(osd["ibs"][sym].iloc[-1]), float(osd["rsi2"][sym].iloc[-1])
    atr14 = float(_mc_atr(h.to_frame(sym), l.to_frame(sym), c.to_frame(sym), 14)[sym].iloc[-1])
    row = {"symbol": sym, "close": px,
           "ibs": ibs_, "rsi2": rsi2_, "st_oversold": bool(rsi2_ < LG_RSI2_LO or ibs_ < LG_IBS_LO),
           "st_stretched": bool(rsi2_ > 95 and ibs_ > 0.8),
           "ext21_atr": (px - float(e21.iloc[-1])) / atr14 if atr14 > 0 else np.nan,
           "ext50_atr": (px - float(sma[50].iloc[-1])) / atr14 if atr14 > 0 else np.nan, "rs_nh_252": rs_nh_252, "rs_nh_63": rs_nh_63, "rs_nh_weekly": nh_weekly,
           "rs_nh_week_forming": nh_forming, "rs_nh_on_breakout": rs_nh_252 and price_nh,
           "ibd_raw": _ibd_raw(c), **ex, "near_10_20_50": near, "in_8w_pocket": in_pocket,
           "brk_prior_high": brk_h, "brk_prior_close": brk_c, "hv1_today": bool(hv1.iloc[-1]),
           "hve_today": bool(v.iloc[-1] >= v.max() * 0.99999), "hv1_15d": bool(hv1.iloc[-15:].any()),
           "ud50": ud50, "adr20": float(((h / l - 1).iloc[-20:].mean()) * 100),
           "overhead_200": bool(px < float(sma[200].iloc[-1])), "sma10_gt_20": sma10_gt_20, "price_nh_252": price_nh,
           "chartmaster_pullback": in_pocket and (rs_nh_252 or nh_weekly or nh_forming),
           "boxtrader_location": loc, "boxtrader_trigger": loc and (brk_h or brk_c), "e8_rising": e8_rising}
    t = d.index[-90:]
    chart = pd.DataFrame({"date": t, "close": c.reindex(t).values, "21 EMA": e21.reindex(t).values,
                          "8-week EMA": e8.reindex(t).values, "40 EMA": e40.reindex(t).values,
                          "50 SMA": sma[50].reindex(t).values, "rs_nh": nh_series.reindex(t).fillna(False).values})
    return row, chart


def rs8_table(bars: Dict[str, pd.DataFrame], spy: pd.Series, near_band: float, pocket: Tuple[float, float]):
    rows, charts = [], {}
    spy_raw = _ibd_raw(spy.dropna())
    for sym, df in bars.items():
        try:
            out = rs8_one(sym, df, spy, near_band, pocket)
        except Exception:
            out = None
        if out:
            rows.append(out[0])
            charts[sym] = out[1]
    t = pd.DataFrame(rows)
    if t.empty:
        return t, charts
    t["rs_excess"] = t["ibd_raw"] - spy_raw
    t["peer_rs"] = (t["ibd_raw"].rank(method="first") / len(t) * 99).round()
    return t.set_index("symbol"), charts


def rs8_sentence(r: pd.Series) -> str:
    bits = [f"{r.name} at {r['close']:.2f}"]
    if r["rs_nh_on_breakout"]:
        bits.append("RS-line new high on the breakout")
    elif r["rs_nh_252"]:
        bits.append("RS-line 252-day high")
    elif r["rs_nh_weekly"] or r["rs_nh_week_forming"]:
        bits.append("weekly RS-line high")
    else:
        bits.append("no RS-line high")
    bits.append(f"{r['ext_8w']:+.1f}% vs the 8-week")
    if r["chartmaster_pullback"]:
        bits.append("ChartMaster pocket")
    elif r["in_8w_pocket"]:
        bits.append("in the pocket, RS-line high not confirmed")
    if r["boxtrader_trigger"]:
        bits.append("BoxTrader near-average break")
    elif r["near_10_20_50"]:
        bits.append("near an average, no break today")
    if r["ext_8w"] > 15:
        bits.append("extended: breakout mark, not a pullback")
    return ", ".join(bits) + "."


# ═══════════════════════════════════════════════════════════════════════════
#  RS LEADERS  (Stocks > RS leaders; also feeds the Setup ledger and the Trade ranker)
#  Relative strength on five time frames and resilience in pullbacks.
#  Ranks: each horizon's return ranked across the loaded universe each day, 1-99 (IBD convention), plus the IBD blend
#    0.4*C/C63 + 0.2*C/C126 + 0.2*C/C189 + 0.2*C/C252.
#  RS line: stock / SPY. A 252-day RS-line high before a price high is the classic leading tell (O'Neil). Mansfield RS
#    (Weinstein): the RS line against its own 52-week average; above zero and rising in Stage 2.
#  Resilience: on the days SPY fell in the last 63 sessions, how far the stock beat what its UP-day beta implies (up- and
#    down-day betas from the prior 252 sessions, known the day before): upside participation with less downside. Raw "held
#    up" mostly finds low-beta defensives, and low downside beta has earned less, not more, on average (Ang, Chen & Xing 2006). Plus the latest SPY pullback:
#    the stock's change from SPY's peak to its trough, and whether it made a 52-week high before SPY got back to its
#    peak (leaders come out of corrections first, O'Neil).
#  Caution: after sharp market declines the first leg of the rebound is often led by the losers (momentum crashes,
#    Daniel & Moskowitz 2016), so resilient leaders can lag right at the turn.
# ═══════════════════════════════════════════════════════════════════════════

RSX_H = [("1W", 5), ("1M", 21), ("3M", 63), ("6M", 126), ("12M", 252)]
RSX_KEYS = [k for k, _ in RSX_H]
RSX_LEAD = 80
RSX_WIN, RSX_BETA = 63, 252
RSX_TREND = {"ALL-TIMEFRAME LEADER": "top 20% on all five time frames", "EMERGING": "top 20% over 1 and 3 months, not yet over 12",
             "ACCELERATING": "rank rising from 6 months to 3 to 1", "FADING": "12-month leader slipping below the median this month",
             "LAGGARD": "IBD-style rating under 30", "": ""}


def rs_rank_panels(C: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Each horizon's return ranked across the universe every day, 1-99; plus the IBD blend."""
    out = {k: ((C / C.shift(n) - 1).rank(axis=1, pct=True) * 98 + 1).astype("float32") for k, n in RSX_H}
    out["IBD"] = lg_rs_rating(C)
    return out


def rs_tf_count(ranks: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """How many of the five horizons rank in the top 20% (NaN until three horizons have data)."""
    known = sum(ranks[k].notna().astype(np.int8) for k in RSX_KEYS)
    cnt = sum((ranks[k] >= RSX_LEAD).astype(np.int8) for k in RSX_KEYS)
    return cnt.astype("float32").where(known >= 3)


def resilience_panels(C: pd.DataFrame, spy: pd.Series, win: int = RSX_WIN, beta_win: int = RSX_BETA) -> Dict[str, pd.DataFrame]:
    """Over the prior `beta_win` sessions: beta, up-day beta (SPY up days only) and down-day beta. Resilience = the stock's
    return on SPY's down days in the last `win` sessions minus what its up-day beta implies, summed (%). A name that
    rises like a 1.5-beta stock and falls like a 0.5-beta one scores high; a low-beta defensive scores about zero, because
    it falls as little as it rises. Also the raw down-day capture (stock / SPY return on down days)."""
    R = np.log(C.astype(float)).diff()
    m = np.log(spy.reindex(C.index).ffill()).diff()
    mp = beta_win // 2

    def slope(mask: pd.Series, minp: int) -> pd.DataFrame:
        Mk = pd.DataFrame(np.repeat(mask.to_numpy()[:, None], R.shape[1], axis=1), index=R.index, columns=R.columns)
        x, mm_ = R.where(Mk), m.where(mask)
        mx = x.rolling(beta_win, min_periods=minp).mean()
        mmu = mm_.rolling(beta_win, min_periods=minp).mean()
        mxy = x.mul(m, axis=0).rolling(beta_win, min_periods=minp).mean()
        return (mxy - mx.mul(mmu, axis=0)).div(mm_.rolling(beta_win, min_periods=minp).var(ddof=0), axis=0)

    every = m.notna()
    beta = slope(every, mp)
    b_up, b_dn = slope(m > 0, mp // 2), slope(m < 0, mp // 2)
    down = pd.DataFrame(np.repeat((m < 0).to_numpy()[:, None], R.shape[1], axis=1), index=R.index, columns=R.columns)
    e = R - b_up.shift(1).mul(m, axis=0)
    alpha = e.where(down).rolling(win, min_periods=10).sum() * 100
    capture = R.where(down).rolling(win, min_periods=10).sum().div(m.where(m < 0).rolling(win, min_periods=10).sum(), axis=0)
    f32 = lambda x: x.astype("float32")
    return {"beta": f32(beta), "beta_up": f32(b_up), "beta_down": f32(b_dn), "down_alpha": f32(alpha), "down_capture": f32(capture)}


def correction_window(spy: pd.Series, look: int = 126, min_dd: float = 0.03, start=None, end=None) -> Optional[Dict[str, Any]]:
    """The deepest SPY pullback in the last `look` sessions (peak, then the low after it), or the one inside a chosen
    date range. None if the auto window finds nothing deeper than `min_dd`."""
    s = spy.dropna()
    if start is not None and end is not None:
        w = s.loc[pd.Timestamp(start):pd.Timestamp(end)]
        if len(w) < 3:
            return None
        peak = w.idxmax()
        trough = w.loc[peak:].idxmin()
    else:
        w = s.iloc[-look:]
        dd = w / w.cummax() - 1
        trough = dd.idxmin()
        peak = w.loc[:trough].idxmax()
    depth = float(s.loc[trough] / s.loc[peak] - 1)
    if start is None and depth > -min_dd:
        return None
    return {"peak": peak, "trough": trough, "depth": depth, "since": float(s.iloc[-1] / s.loc[trough] - 1),
            "recovered": bool(s.loc[trough:].max() >= s.loc[peak] * 0.999), "sessions": int(len(s.loc[peak:trough]) - 1),
            "custom": start is not None}


def rs_trend_label(r: pd.Series) -> str:
    g = lambda k: _n(r.get(k), np.nan)
    if g("tf") >= 5:
        return "ALL-TIMEFRAME LEADER"
    if g("1M") >= RSX_LEAD and g("3M") >= RSX_LEAD and g("12M") < 60:
        return "EMERGING"
    if g("1M") >= 70 and g("1M") > g("3M") > g("6M"):
        return "ACCELERATING"
    if g("12M") >= RSX_LEAD and g("1M") < 50:
        return "FADING"
    if g("IBD") < 30:
        return "LAGGARD"
    return ""


def rs_leaders(C: pd.DataFrame, V: pd.DataFrame, spy: pd.Series, uni: pd.DataFrame, window=None) -> Dict[str, Any]:
    """Latest multi-time-frame RS and resilience for every name, plus the panels the charts need."""
    C = C.astype(float)
    spy = spy.reindex(C.index).ffill()
    ranks = rs_rank_panels(C)
    tf = rs_tf_count(ranks)
    res = resilience_panels(C, spy)
    rs = C.div(spy, axis=0)
    phi = C.rolling(252, min_periods=200).max()
    T = pd.DataFrame(index=C.columns)
    for k in RSX_KEYS + ["IBD"]:
        T[k] = ranks[k].iloc[-1].astype(float)
    T["tf"] = tf.iloc[-1].astype(float)
    for k in ("beta", "beta_up", "beta_down", "down_alpha", "down_capture"):
        T[k] = res[k].iloc[-1].astype(float)
    T["rs_nh252"] = rs.iloc[-1] >= rs.rolling(252, min_periods=200).max().iloc[-1] * 0.99999
    T["rs_nh63"] = rs.iloc[-1] >= rs.iloc[-63:].max() * 0.99999
    price_nh = C.iloc[-1] >= phi.iloc[-1] * 0.99999
    T["rs_leads"] = T["rs_nh252"] & ~price_nh
    T["mansfield"] = (rs.iloc[-1] / rs.rolling(252, min_periods=200).mean().iloc[-1] - 1) * 100
    T["mansfield_up"] = rs.iloc[-1] > rs.iloc[-6]
    T["above50"] = C.iloc[-1] > C.rolling(50).mean().iloc[-1]
    T["above200"] = C.iloc[-1] > C.rolling(200).mean().iloc[-1]
    T["from_hi"] = (C.iloc[-1] / phi.iloc[-1] - 1) * 100
    T["close"] = C.iloc[-1]
    T["dv_m"] = (C * V.reindex_like(C)).iloc[-20:].median() / 1e6
    cw = correction_window(spy, start=(window or {}).get("start"), end=(window or {}).get("end"))
    if cw:
        pk, tr = cw["peak"], cw["trough"]
        T["corr_chg"] = (C.loc[tr] / C.loc[pk] - 1) * 100
        T["corr_rel"] = T["corr_chg"] - cw["depth"] * 100
        seg = C.loc[pk:tr]
        T["corr_dd"] = (seg / seg.cummax() - 1).min() * 100
        T["since_low"] = (C.iloc[-1] / C.loc[tr] - 1) * 100
        after = C.index > tr
        spy_below = (spy < spy.loc[pk] * 0.999).to_numpy()
        hit = ((C >= phi * 0.99999).to_numpy() & (after & spy_below)[:, None])
        T["first_out"] = hit.any(axis=0)
        fo_i = np.where(hit.any(axis=0), hit.argmax(axis=0), -1)
        T["first_out_date"] = [C.index[i].strftime("%Y-%m-%d") if i >= 0 else "" for i in fo_i]
    pr = lambda s_: s_.rank(pct=True) * 98 + 1
    parts = [pr(T["down_alpha"]), pr(-T["down_capture"])] + ([pr(T["corr_rel"])] if "corr_rel" in T else [])
    T["resilience"] = pd.concat(parts, axis=1).mean(axis=1)
    T["tf_mean"] = T[RSX_KEYS].mean(axis=1)
    T["leader"] = 0.5 * T["tf_mean"] + 0.5 * T["resilience"]
    T["trend"] = [rs_trend_label(r) for _, r in T.iterrows()]
    u = uni.drop_duplicates("ticker").set_index("ticker")
    for c in ("name", "industry", "theme"):
        T[c] = u[c].reindex(T.index).fillna("").astype(str) if c in u else ""
    T = T[T["IBD"].notna() | T["1M"].notna()]
    # industry groups
    G = (T[T["industry"] != ""].groupby("industry")
         .agg(n=("IBD", "size"), ibd=("IBD", "median"), resilience=("resilience", "median"), tf=("tf", "mean"),
              m1=("1M", "median"))
         .query("n >= 3").sort_values("ibd", ascending=False))
    G["leaders"] = [", ".join(T[T["industry"] == g_].sort_values("leader", ascending=False).index[:3]) for g_ in G.index]
    return {"T": T, "ranks": ranks, "tf": tf, "res": res, "rs": rs, "C": C, "spy": spy, "cw": cw, "groups": G,
            "asof": C.index[-1]}


# ═══════════════════════════════════════════════════════════════════════════
#  IPO LEADERS  (Stocks > IPO leaders)
#  IBD's IPO Leaders page: new issues trading less than three years, with strong recent sales and earnings growth and
#    sponsorship from top-rated funds. Here: the list comes from Massive's /vX/reference/ipos (listing date, final issue
#    price), or, when the plan or source lacks it, from universe names whose first daily bar falls inside the loaded
#    window. Sales and EPS growth come from SEC XBRL company facts (optional). Fund sponsorship needs 13F data and is
#    left out.
#  IPO base (IBD): it starts within about 25 sessions of the debut, usually corrects less than 20% (up to 50% in rough
#    markets), usually lasts under five weeks and can be as short as seven sessions; the buy point is the base's high,
#    taken on a volume pickup.
#  Calendar risk: the lockup usually ends 180 days after the IPO; Field & Hanka (2001) find a -1.5% three-day abnormal
#    return and a permanent ~40% rise in volume at expiry, larger for venture-backed firms. Analysts' quiet period ends
#    about 25 days after the IPO.
#  Base rate: IPOs as a group have lagged comparable stocks for years after listing (Ritter 1991; Loughran & Ritter 1995),
#    so the tab ranks inside the cohort and shows the cohort's own record.
# ═══════════════════════════════════════════════════════════════════════════

IPO_YEARS, IPO_LOCKUP_DAYS, IPO_QUIET_DAYS = 3, 180, 25
IPO_IBD_DEFAULT = ["ARX", "RBRK", "MRX", "HNGE", "NBBK", "BOW", "CAI"]
IPO_SPAC = r"acquisition corp|acquisition co\b|merger corp|blank check|\bspac\b"
IPO_KEEP_STATUS = {"history", "new", "direct_listing_process"}
IPO_STATUS_ORDER = ["BREAKOUT (buy zone)", "IN BASE", "FORMING", "EXTENDED", "BACK AT PIVOT", "FAILED BREAKOUT", "NO VALID BASE",
                    "TOO DEEP", "BELOW DEBUT HIGH", "TOO NEW"]


def ipo_endpoint(key: str, years: int = IPO_YEARS) -> pd.DataFrame:
    """US IPOs from Massive since `years` ago (final issue price, listing date); cached on disk for the day."""
    path = CACHE_DIR / f"ipos_{date.today().isoformat()}.json"
    rows = disk_json(path)
    if rows is None:
        start = (date.today() - timedelta(days=int(365.25 * years) + 30)).isoformat()
        rows = massive_get_all("/vX/reference/ipos", {"listing_date.gte": start, "limit": 1000, "order": "desc",
                                                      "sort": "listing_date"}, key, max_pages=10)
        rows += massive_get_all("/vX/reference/ipos", {"ipo_status": "pending", "limit": 1000}, key, max_pages=2)
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, rows)
        except Exception:
            pass
    d = pd.DataFrame(rows or [])
    if d.empty:
        return pd.DataFrame(columns=["ticker", "list_date", "ipo_price", "issuer", "exchange", "status", "source"])
    g = lambda c: d[c] if c in d else pd.Series([None] * len(d))
    out = pd.DataFrame({"ticker": g("ticker").map(_clean_ticker), "list_date": pd.to_datetime(g("listing_date"), errors="coerce"),
                        "ipo_price": pd.to_numeric(g("final_issue_price"), errors="coerce"),
                        "price_lo": pd.to_numeric(g("lowest_offer_price"), errors="coerce"),
                        "price_hi": pd.to_numeric(g("highest_offer_price"), errors="coerce"),
                        "issuer": g("issuer_name").fillna("").astype(str), "exchange": g("primary_exchange").fillna("").astype(str),
                        "status": g("ipo_status").fillna("").astype(str), "sec_type": g("security_type").fillna("").astype(str),
                        "offer_m": pd.to_numeric(g("total_offer_size"), errors="coerce") / 1e6})
    out = out.dropna(subset=["ticker"])
    out = out[~out["issuer"].str.contains(IPO_SPAC, case=False, regex=True)]
    out = out[out["sec_type"].isin(["", "CS", "ADRC", "OS"]) | out["sec_type"].str.startswith("CS")]
    out["source"] = "Massive IPO list"
    return out.sort_values("list_date", ascending=False).drop_duplicates("ticker").reset_index(drop=True)


def ipo_demo(tickers: List[str], seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(last_completed_session())
    names = list(dict.fromkeys(IPO_IBD_DEFAULT + list(rng.choice(tickers, size=min(45, len(tickers)), replace=False))))
    days = rng.integers(20, int(252 * IPO_YEARS * 0.97), len(names))
    ld = [pd.bdate_range(end=end, periods=int(k))[0] for k in days]
    up = pd.DataFrame({"ticker": names[:3], "list_date": [end + pd.Timedelta(days=int(x)) for x in (5, 9, 16)],
                       "ipo_price": np.nan, "issuer": [f"Demo pending {i}" for i in range(3)], "status": "pending"})
    return pd.concat([pd.DataFrame({"ticker": names, "list_date": ld, "ipo_price": np.nan, "issuer": "", "exchange": "",
                                    "status": "history", "offer_m": rng.uniform(100, 1500, len(names)).round(0)}),
                      up.assign(ticker=["DMOA", "DMOB", "DMOC"])], ignore_index=True).assign(source="demo")


# ═══════════════════════════════════════════════════════════════════════════
#  DAILY BRIEF  (top-level Brief tab: a Stocks-in-Play-style morning page)
#  At a glance (market condition, the open, risk on new positions, a custom T2108, the focus name, earnings, holdings),
#  situational awareness (Stockbee-style breadth: 4% breakouts and the 5/10-day ratios, % above the 40-day, stocks
#  up or down 25% in a month or quarter), today's stocks in play (gaps and relative volume tiered with the War Room's
#  Episodic Pivot thresholds, catalysts from news, earnings and short interest), the focus name with levels and a chart,
#  macro releases (FRED's release calendar), earnings, IPOs and a sector watch.
#  Live prices come from Massive's all-tickers snapshot (15-minute delayed on Starter); without it the page reads the
#  last completed session.
# ═══════════════════════════════════════════════════════════════════════════

EP_TIERS = [("STRONG", 0.25, 2.0), ("STANDARD", 0.15, 1.5), ("WATCH", 0.08, 1.3)]     # War Room Episodic Pivots
BRIEF_MIN_PX, BRIEF_MIN_DV, BRIEF_MIN_MOVE = 3.0, 5.0, 0.03     # $ price, $M median daily dollar volume, |move|
BRIEF_GRADE = [(7, "HIGH"), (4, "MED"), (0, "LOW")]
BRIEF_RISK = {"STRONG": "Low", "PULLBACK": "Medium", "CHOPPY": "Medium", "BOUNCING": "High", "WEAK": "High"}
BRIEF_SIZE = {"Low": "full size on A+ setups", "Medium": "half size; take partials early", "High": "quarter size or cash"}
BRIEF_COND_COLOR = {"STRONG": "#4caf7d", "PULLBACK": "#f5a623", "CHOPPY": "#7a7060", "BOUNCING": "#5b8dee", "WEAK": "#e05c5c"}
VOL_PROFILE = ((570, 0.0), (600, 0.12), (660, 0.27), (720, 0.38), (780, 0.47), (840, 0.57), (900, 0.70), (930, 0.80),
               (960, 1.0))     # typical cumulative share of a day's volume by minute of the day (ET)


def et_today() -> date:
    return now_et().date()


def brief_phase(t: Optional[datetime] = None) -> str:
    t = t or now_et()
    if t.weekday() >= 5:
        return "closed"
    hm = (t.hour, t.minute)
    return "pre-market" if hm < (9, 30) else "intraday" if hm < (16, 0) else "after the close"


def session_volume_frac(t: datetime) -> float:
    """Share of a normal day's volume that has usually traded by time t (ET): the U-shaped intraday profile."""
    xs, ys = zip(*VOL_PROFILE)
    return float(np.interp(t.hour * 60 + t.minute + t.second / 60, xs, ys))


def massive_snapshot(key: str) -> Dict[str, Dict[str, Any]]:
    """Every US stock and ETF in one call: today's bar so far, the latest minute, and the prior day."""
    last_err: Optional[Exception] = None
    for base in MASSIVE_BASES:
        try:
            js = http_json(f"{base}/v2/snapshot/locale/us/markets/stocks/tickers", {"apiKey": key})
            return {r["ticker"]: r for r in (js or {}).get("tickers") or [] if r.get("ticker")}
        except PlanError as e:
            last_err = e
    if last_err:
        raise last_err
    return {}


def snap_asof(snap: Dict[str, Dict[str, Any]]) -> Optional[datetime]:
    """When the snapshot's data is from (its `updated` stamps, nanoseconds), in ET."""
    ts = sorted(v for v in (_n(r.get("updated"), 0.0) for r in snap.values()) if v > 0)
    if not ts:
        return None
    v = float(np.median(ts[-min(200, len(ts)):]))
    sec_ = v / 1e9 if v > 1e17 else v / 1e3 if v > 1e11 else v
    if _ET:
        return datetime.fromtimestamp(sec_, tz=_ET)
    u_ = datetime.utcfromtimestamp(sec_)
    return u_ - timedelta(hours=et_offset_hours(u_))


def _bad_symbol(t: str) -> bool:
    """Warrants, units, rights, preferreds and test symbols in the whole-market snapshot."""
    return not re.fullmatch(r"[A-Z]{1,5}", t or "") or (len(t) == 5 and t[-1] in "WUR")


def in_play_table(P: Dict[str, pd.DataFrame], snap: Optional[Dict[str, Dict[str, Any]]] = None, vol_frac: float = 1.0,
                  whole: bool = False, today: Optional[date] = None, premarket: bool = False,
                  after_close: bool = False) -> Tuple[pd.DataFrame, str]:
    """Gap, change and relative volume for every name: live from the snapshot when there is one, else the last session.
    Relative volume is paced: today's volume against the share of a normal day that has usually traded by now."""
    C, O, V, H, L = (P[k] for k in ("close", "open", "volume", "high", "low"))
    today_ts = pd.Timestamp(today or et_today())
    done = (C.index < today_ts) if snap else np.r_[np.ones(len(C) - 1, bool), False]
    Ch, Vh = C[done], V[done]
    avg50 = Vh.iloc[-50:].mean()
    dv = (Ch * Vh).iloc[-20:].median() / 1e6
    if snap:
        names = [t for t in snap if not _bad_symbol(t)] if whole else [t for t in C.columns if t in snap]
        rows = {}
        for t in names:
            s = snap[t]
            day, prev, mn = s.get("day") or {}, s.get("prevDay") or {}, s.get("min") or {}
            pc = _n(prev.get("c"), np.nan)
            last = ((_n(day.get("c"), 0.0) or _n(mn.get("c"), 0.0)) if after_close     # the regular-session close
                    else (_n(mn.get("c"), 0.0) or _n(day.get("c"), 0.0)))
            if not (pc > 0 and last > 0):
                continue
            rows[t] = {"prev_close": pc, "open": _n(day.get("o"), np.nan) or np.nan, "last": last,
                       "vwap": _n(day.get("vw"), np.nan) or np.nan,
                       "high": _n(day.get("h"), np.nan) or np.nan, "low": _n(day.get("l"), np.nan) or np.nan,
                       "volume": _n(day.get("v"), 0.0), "prev_high": _n(prev.get("h"), np.nan),
                       "prev_low": _n(prev.get("l"), np.nan), "prev_volume": _n(prev.get("v"), np.nan)}
        D = pd.DataFrame.from_dict(rows, orient="index")
        mode = "live"
    else:
        D = pd.DataFrame({"prev_close": C.iloc[-2], "open": O.iloc[-1], "last": C.iloc[-1], "high": H.iloc[-1],
                          "vwap": P["vwap"].iloc[-1] if "vwap" in P else np.nan,
                          "low": L.iloc[-1], "volume": V.iloc[-1], "prev_high": H.iloc[-2], "prev_low": L.iloc[-2],
                          "prev_volume": V.iloc[-2]}).dropna(subset=["prev_close", "last"])
        mode, vol_frac, premarket = "last session", 1.0, False
    if D.empty:
        return D, mode
    D = D.astype(float)
    D["gap"] = D["open"] / D["prev_close"] - 1
    D["chg"] = D["last"] / D["prev_close"] - 1
    use_gap = D["gap"].notna() & (D["gap"].abs() > D["chg"].abs())
    D["move"] = np.where(use_gap, D["gap"], D["chg"])
    base = avg50.reindex(D.index)
    D["vol_base"] = np.where(base.notna(), "50-day average", "yesterday")
    base = base.fillna(D["prev_volume"]).where(lambda x: x > 0)
    if premarket:
        D["pm_share"], D["rvol"] = D["volume"] / base, np.nan
    else:
        D["pm_share"], D["rvol"] = np.nan, D["volume"] / (base * max(vol_frac, 0.02))
    D["dv_m"] = dv.reindex(D.index).fillna(D["prev_close"] * D["prev_volume"] / 1e6)
    a = D["move"].abs()
    tier = pd.Series("", index=D.index, dtype=object)
    for name, mv, rv in reversed(EP_TIERS):                      # WATCH first, STRONG last so the top tier wins
        tier[(a >= mv) & (D["rvol"].isna() | (D["rvol"] >= rv))] = name
    up = D["move"] > 0
    D["ep_tier"] = tier.where(up, "")
    D["down_tier"] = tier.where(~up, "")
    # Stockbee's EP 9 million: 9M+ shares so far, above the prior close, $3+, on 3x+ the usual pace when that is known
    D["ep9m"] = ((D["volume"] >= EP9M_VOL) & (D["chg"] > 0) & (D["last"] >= EP9M_MIN_PX)
                 & (D["rvol"].isna() | (D["rvol"] >= EP9M_RVOL)))
    D["vol_pending"] = D["rvol"].isna()
    return D, mode


def in_play_context(D: pd.DataFrame, P: Dict[str, pd.DataFrame], live: bool, today: Optional[date] = None) -> pd.DataFrame:
    """Where each mover sits on its chart before today's move: 52-week range, averages, ATR, 3-month RS, and a setup label."""
    C, H, L = P["close"], P["high"], P["low"]
    today_ts = pd.Timestamp(today or et_today())
    done = (C.index < today_ts) if live else np.r_[np.ones(len(C) - 1, bool), False]
    Ch, Hh, Lh = C[done], H[done], L[done]
    names = [t for t in D.index if t in Ch.columns]
    out = pd.DataFrame(index=D.index)
    if not names or len(Ch) < 30:
        return out
    Ch, Hh, Lh = Ch[names], Hh[names], Lh[names]
    pc1 = Ch.shift(1)
    tr = np.fmax(np.fmax(Hh - Lh, (Hh - pc1).abs()), (Lh - pc1).abs())
    ret63 = Ch.iloc[-1] / Ch.iloc[-64] - 1 if len(Ch) > 64 else Ch.iloc[-1] / Ch.iloc[0] - 1
    full = C[done]
    r63_all = (full.iloc[-1] / full.iloc[-64] - 1) if len(full) > 64 else full.iloc[-1] / full.iloc[0] - 1
    rs = (r63_all.rank(pct=True) * 98 + 1).reindex(names)
    ctx = pd.DataFrame({"hi52": Hh.iloc[-252:].max(), "lo52": Lh.iloc[-252:].min(), "ma50": Ch.iloc[-50:].mean(),
                        "ma200": Ch.iloc[-200:].mean() if len(Ch) >= 200 else np.nan,
                        "ema21": Ch.ewm(span=21, adjust=False).mean().iloc[-1], "atr": tr.iloc[-20:].mean(),
                        "adr": ((Hh / Lh - 1).iloc[-20:].mean() * 100), "ret63": ret63, "rs": rs,
                        "prev_close_h": Ch.iloc[-1]})
    out = out.join(ctx)
    last, pc = D["last"], out["prev_close_h"]
    up = D["move"] > 0
    out["new_hi"] = last > out["hi52"]
    out["new_lo"] = last < out["lo52"]
    out["from_hi"] = last / out["hi52"] - 1
    out["ext50_atr"] = (last - out["ma50"]) / out["atr"]
    lab_ = pd.Series("", index=out.index, dtype=object)
    has = out["hi52"].notna()
    lab_[has & up] = "Gap up"
    lab_[has & up & (last < out["ma200"])] = "Gap up in a downtrend (a bounce until proven otherwise)"
    lab_[has & up & (last > out["ma50"]) & (out["from_hi"] >= -0.15)] = "Gap up near highs, in an uptrend"
    lab_[has & up & (pc < out["ma50"]) & (last > out["ma50"])] = "Reclaims the 50-day"
    lab_[has & up & out["new_hi"]] = "Gap to a new 52-week high"
    lab_[has & ~up] = "Gap down"
    lab_[has & ~up & (last > out["ma50"])] = "Gap down inside an uptrend (watch for a reclaim)"
    lab_[has & ~up & (pc > out["ma50"]) & (last < out["ma50"])] = "Loses the 50-day"
    lab_[has & ~up & out["new_lo"]] = "Breakdown to a new 52-week low"
    out["setup"] = lab_
    return out


def in_play_points(D: pd.DataFrame) -> pd.Series:
    """0-10 'in play' points, scored like the War Room's conviction: the size of the move, its volume, liquidity, and
    whether the chart agrees (near highs and strong RS for gappers up; under the 50-day and weak RS for gappers down)."""
    a = D["move"].abs()
    p = (a >= 0.03).astype(int) + (a >= 0.08) + (a >= 0.15) + (a >= 0.25)
    rv, pm = D["rvol"], D.get("pm_share", pd.Series(np.nan, index=D.index))
    vol_pts = np.where(rv.notna(), (rv >= 1.3).astype(int) + (rv >= 2) + (rv >= 4),
                       (pm >= 0.05).astype(int) + (pm >= 0.10) + (pm >= 0.20))
    p = p + vol_pts + (D["dv_m"] >= 20)
    up = D["move"] > 0
    g = lambda c: D[c] if c in D else pd.Series(np.nan, index=D.index)
    p = p + np.where(up, (g("from_hi") >= -0.05).astype(int) + (g("rs") >= 80),
                     (D["last"] < g("ma50")).astype(int) + (g("rs") <= 20))
    return pd.Series(p, index=D.index).astype(int)


def brief_grade(points: float) -> str:
    return next(g for cut, g in BRIEF_GRADE if points >= cut)


def market_condition(spy: pd.Series, C: pd.DataFrame, V: pd.DataFrame, chip: str = "", unwind: bool = False) -> Dict[str, Any]:
    """SPY's trend plus Stockbee-style breadth across the loaded universe (completed sessions only)."""
    s = spy.dropna()
    e21, s50 = s.ewm(span=21, adjust=False).mean(), s.rolling(50).mean()
    ma40 = C.rolling(40, min_periods=40).mean()
    known = ma40.notna().sum(axis=1).replace(0, np.nan)
    t2108 = ((C > ma40).sum(axis=1) / known * 100).dropna()
    r1 = C / C.shift(1) - 1
    vup = V > V.shift(1)
    up4 = ((r1 >= 0.04) & vup).sum(axis=1)
    dn4 = ((r1 <= -0.04) & vup).sum(axis=1)
    def _ratio(w):
        u, d_ = up4.rolling(w).sum(), dn4.rolling(w).sum()
        return (u / d_.clip(lower=1)).where((u + d_) > 0)        # no breakdowns: count each breakout against one
    rat5, rat10 = _ratio(5), _ratio(10)
    r20, r65, r34 = C / C.shift(20) - 1, C / C.shift(65) - 1, C / C.shift(34) - 1
    hist = pd.DataFrame({"up4": up4, "dn4": dn4, "rat5": rat5, "rat10": rat10,
                         "up25q": (r65 >= 0.25).sum(axis=1), "dn25q": (r65 <= -0.25).sum(axis=1),
                         "up25m": (r20 >= 0.25).sum(axis=1), "dn25m": (r20 <= -0.25).sum(axis=1),
                         "up13": (r34 >= 0.13).sum(axis=1), "dn13": (r34 <= -0.13).sum(axis=1),
                         "t2108": t2108, "spy": s}).dropna(subset=["t2108"])
    hist = hist[hist.index.isin(s.index)].iloc[-250:]
    above21, above50 = bool(s.iloc[-1] > e21.iloc[-1]), bool(s.iloc[-1] > s50.iloc[-1])
    rising21 = bool(e21.iloc[-1] > e21.iloc[-6]) if len(e21) > 6 else False
    t = float(t2108.iloc[-1])
    t_prev = float(t2108.iloc[-4]) if len(t2108) > 4 else np.nan
    t_up = bool(t > t_prev) if np.isfinite(t_prev) else False
    r5_, r10_ = _n(rat5.iloc[-1], np.nan), _n(rat10.iloc[-1], np.nan)
    if above21 and above50 and t >= 55 and (not np.isfinite(r10_) or r10_ >= 1.2):
        cond = "STRONG"
    elif above50 and not above21:
        cond = "PULLBACK"
    elif not above50:
        cond = "BOUNCING" if (t_up and _n(r5_, 0) >= 1.0) else "WEAK"
    else:
        cond = "CHOPPY"
    risk = BRIEF_RISK[cond]
    why = [f"SPY {'above' if above21 else 'below'} its 21-day EMA ({'rising' if rising21 else 'falling'}) and "
           f"{'above' if above50 else 'below'} its 50-day",
           f"{t:.0f}% of the universe above its 40-day, {'up' if t_up else 'down'} from {t_prev:.0f}% three sessions ago"
           if np.isfinite(t_prev) else f"{t:.0f}% of the universe above its 40-day"]
    if np.isfinite(r5_) and np.isfinite(r10_):
        why.append(f"4% breakouts vs breakdowns {r5_:.1f}x over 5 days, {r10_:.1f}x over 10")
    if chip == "CRISIS" and risk != "High":
        risk = "High"
        why.append("the climate chip reads CRISIS")
    if unwind:
        risk = "High"
        why.append("the yen carry trade is unwinding")
    return {"cond": cond, "risk": risk, "why": why, "t2108": t, "t_up": t_up, "rat5": r5_, "rat10": r10_,
            "above21": above21, "above50": above50, "hist": hist, "asof": s.index[-1], "n": int(known.iloc[-1] or 0)}
BRIEF_RISK_MULT = {"Low": 1.0, "Medium": 0.5, "High": 0.25}        # BRIEF_SIZE: full, half, quarter


def brief_cond_series(spy: pd.Series, C: pd.DataFrame, V: pd.DataFrame) -> pd.Series:
    """The Brief's market condition on every date of C's index, with market_condition's rules and only data known
    at that close (the Setup ledger splits trades by it). '' before the 50-day and the 40-day breadth exist."""
    idx = C.index
    s = spy.dropna()
    e21, s50 = s.ewm(span=21, adjust=False).mean(), s.rolling(50).mean()

    def on_idx(b: pd.Series) -> pd.Series:
        return b.astype(float).reindex(idx).ffill()

    a21, a50, known50 = on_idx(s > e21), on_idx(s > s50), on_idx(s50.notna())
    ma40 = C.rolling(40, min_periods=40).mean()
    known = ma40.notna().sum(axis=1).replace(0, np.nan)
    t = (C > ma40).sum(axis=1) / known * 100
    t_up = t > t.shift(3)
    r1 = C / C.shift(1) - 1
    vup = V.reindex(index=idx, columns=C.columns) > V.reindex(index=idx, columns=C.columns).shift(1)
    up4, dn4 = ((r1 >= 0.04) & vup).sum(axis=1), ((r1 <= -0.04) & vup).sum(axis=1)

    def _ratio(w):
        u, d_ = up4.rolling(w).sum(), dn4.rolling(w).sum()
        return (u / d_.clip(lower=1)).where((u + d_) > 0)

    rat5, rat10 = _ratio(5), _ratio(10)
    above21, above50 = a21 == 1, a50 == 1
    strong = above21 & above50 & (t >= 55) & (rat10.isna() | (rat10 >= 1.2))
    pull = above50 & ~above21
    bounce = ~above50 & t_up & (rat5.fillna(0) >= 1.0)
    cond = np.select([strong, pull, ~above50 & bounce, ~above50], ["STRONG", "PULLBACK", "BOUNCING", "WEAK"], "CHOPPY")
    ok = t.notna() & (known50 == 1) & a21.notna()
    return pd.Series(np.where(ok, cond, ""), index=idx, dtype=object)


def demo_catalysts(tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    rng = np.random.default_rng(zlib.crc32(",".join(tickers).encode()))
    kinds = ["Earnings", "Analyst", "Contract", "FDA / clinical", "M&A", ""]
    out = {}
    for t in tickers:
        k = str(rng.choice(kinds, p=[0.45, 0.2, 0.12, 0.08, 0.05, 0.10]))
        hl = [] if not k else [{"title": f"(demo headline) {t}: {k.lower()} news", "published": now_et().isoformat(),
                                "publisher": "demo", "url": "", "sentiment": "positive", "reason": ""}]
        out[t] = {"headlines": hl, "short": {"short_interest": float(rng.uniform(1e6, 2e7)),
                                             "days_to_cover": float(rng.uniform(0.5, 8))},
                  "ov": {"market_cap": float(rng.uniform(1e9, 8e10)), "shares_out": float(rng.uniform(5e7, 6e8)),
                         "sic": "demo", "exchange": "XNAS"}}
    return out


def build_brief(P: Dict[str, pd.DataFrame], uni: pd.DataFrame, spy: pd.Series, snap: Optional[Dict[str, Dict[str, Any]]],
                phase: str, whole: bool = False, today: Optional[date] = None, chip: str = "", unwind: bool = False,
                vol_frac: float = 1.0) -> Dict[str, Any]:
    """Everything on the brief that comes from prices: market condition, the movers, their context and points."""
    today = today or et_today()
    live = bool(snap)                                   # the caller passes a snapshot only when it is newer than the bars
    C, V = P["close"], P["volume"]
    done = C.index < pd.Timestamp(today) if live else np.ones(len(C), bool)
    mc = market_condition(spy[spy.index < pd.Timestamp(today)] if live else spy, C[done], V[done], chip, unwind)
    D, mode = in_play_table(P, snap if live else None, vol_frac, whole and live, today, phase == "pre-market",
                            phase == "after the close")
    if live and len(D) < 20:                     # the snapshot was empty (before 4:00 ET, a holiday): read the last session
        D, mode = in_play_table(P, None)
        live = False
    ctx = in_play_context(D, P, live, today)
    D = D.join(ctx)
    D["points"] = in_play_points(D)
    D["grade"] = D["points"].map(brief_grade)
    info = uni.set_index("ticker") if "ticker" in uni else pd.DataFrame()
    for c_ in ("name", "industry", "theme", "bc_earn"):
        D[c_] = info[c_].reindex(D.index) if c_ in info else (pd.NaT if c_ == "bc_earn" else "")
    D["in_uni"] = D.index.isin(info.index)
    for c_ in ("name", "industry", "theme"):
        D[c_] = D[c_].fillna("").astype(str)
    cand = D[(D["prev_close"] >= BRIEF_MIN_PX) & (D["dv_m"].fillna(0) >= BRIEF_MIN_DV) & (D["move"].abs() >= BRIEF_MIN_MOVE)]
    cand = cand.assign(_k=cand["move"].abs() * np.minimum(cand["rvol"].fillna(cand["pm_share"].fillna(0) * 10), 10))
    cand = cand.sort_values(["points", "_k"], ascending=False).drop(columns="_k")
    return {"mc": mc, "D": D, "cand": cand, "mode": mode, "live": live, "today": today, "phase": phase}
SCAN_BODY_STRONG = 0.5          # alpha #101 at or above this: the close sits in the top half of the day's range above the open


@st.cache_resource(show_spinner=False)
def _brief_store() -> Dict[str, Any]:
    """One live snapshot at a time (it is large), shared across reruns."""
    return {}


def brief_snapshot(key: str, force: bool = False, ttl: int = 300) -> Tuple[Optional[Dict[str, Dict[str, Any]]], Optional[str]]:
    store = _brief_store()
    got = store.get("snap")
    if got and not force and time.time() - got[0] < ttl:
        return got[1], None
    try:
        raw = massive_snapshot(key)
    except PlanError:
        return None, "your Massive plan does not include the all-tickers snapshot"
    except Exception as e:
        return (got[1] if got else None), f"snapshot failed ({type(e).__name__})"
    keep = ("o", "h", "l", "c", "v", "vw", "t", "av")
    slim = {t: {"day": {k: (r.get("day") or {}).get(k) for k in keep}, "prevDay": {k: (r.get("prevDay") or {}).get(k) for k in keep},
                "min": {k: (r.get("min") or {}).get(k) for k in keep}, "updated": r.get("updated")}
            for t, r in raw.items()}
    store["snap"] = (time.time(), slim)
    return slim, None


def _fmt_big(v: Any) -> str:
    v = _n(v, np.nan)
    if not np.isfinite(v):
        return "n/a"
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"{v / div:.1f}{suf}"
    return f"{v:.0f}"


def focus_card_html(t: str, r: pd.Series, cat: Dict[str, Any], catalyst: str, head: Optional[Dict[str, Any]],
                    why: List[str], caution: List[str]) -> str:
    up = _n(r["move"]) > 0
    badges = [(f"{r['move']:+.1%}", "up" if up else "dn")]
    if r.get("ep_tier"):
        badges.append((f"EP {r['ep_tier']}", "hot"))
    if bool(r.get("ep9m", False)):
        badges.append(("EP 9M", "hot"))
    if r.get("down_tier"):
        badges.append((f"breakdown {r['down_tier']}", "dn"))
    badges.append((f"{r['grade']} · {int(r['points'])} pts", "hot" if r["grade"] == "HIGH" else ""))
    if catalyst:
        badges.append((catalyst, ""))
    if r.get("setup"):
        badges.append((r["setup"], ""))
    bhtml = "".join(f"<span class='bf-b {c}'>{_esc(b)}</span>" for b, c in badges)
    ov, sh = cat.get("ov") or {}, cat.get("short") or {}
    so = _n(ov.get("shares_out"), np.nan)
    si = _n(sh.get("short_interest"), np.nan)
    meta = [f"last {r['last']:,.2f}", f"prev close {r['prev_close']:,.2f}",
            f"gap {r['gap']:+.1%}" if np.isfinite(_n(r.get("gap"), np.nan)) else "",
            f"change {r['chg']:+.1%}",
            (f"rel. volume {r['rvol']:.1f}x (paced)" if np.isfinite(_n(r.get("rvol"), np.nan))
             else f"pre-market volume {r['pm_share']:.0%} of a normal day" if np.isfinite(_n(r.get("pm_share"), np.nan)) else ""),
            f"${_fmt_big(r['dv_m'] * 1e6)} a day", f"mkt cap ${_fmt_big(ov.get('market_cap'))}" if ov.get("market_cap") else "",
            f"short interest {si / so:.1%} of shares" if np.isfinite(si) and np.isfinite(so) and so > 0 else "",
            f"{_n(sh.get('days_to_cover')):.1f} days to cover" if sh.get("days_to_cover") else "",
            str(r.get("industry") or ov.get("sic") or "")]
    meta_html = " · ".join(_esc(m).replace("$", "&#36;") for m in meta if m)
    hl = ""
    if head:
        when = str(head.get("published") or "")[:16].replace("T", " ")
        title = _esc(head.get("title"))
        link = f"<a href='{_esc(head.get('url'))}' target='_blank'>{title}</a>" if head.get("url") else title
        hl = (f"<div class='bf-hl'>{link} <small>{_esc(head.get('publisher'))} {_esc(when)} UTC"
              f"{' · sentiment ' + _esc(head.get('sentiment')) if head.get('sentiment') else ''}</small></div>")
    why_html = "".join(f"<li>{_esc(w).replace('$', '&#36;')}</li>" for w in why)
    cau_html = "".join(f"<li>{_esc(w).replace('$', '&#36;')}</li>" for w in caution) or "<li>Nothing flagged.</li>"
    return (f"<div class='bf-card'><span class='bf-tk'>{_esc(t)}</span><span class='bf-name'>{_esc(r.get('name') or '')}</span>"
            f"<div class='bf-badges'>{bhtml}</div><div class='bf-meta'>{meta_html}</div>{hl}"
            f"<div class='bf-h'>Why it's in play</div><ul class='bf-list'>{why_html}</ul>"
            f"<div class='bf-h'>Caution</div><ul class='bf-list caution'>{cau_html}</ul></div>")
LK_DEFAULTS = {"mcap": 100.0, "avgvol": 500.0, "pxvol": 50.0, "vol1w": 3.5, "pxvol1w": 300.0, "band": 0.5}
LK_SESSIONS = 170        # grouped daily sessions for the whole market: enough for the 9/21/50 EMAs (150 is approximate)
LK_CAP_LOOKUPS = 60      # market caps looked up for the top rows the universe file doesn't cover
LK_MIN_FRESH = 50        # names with a pre-market print today before the snapshot counts as live pre-market


def lk_stock_set(key: str) -> set:
    """Active US common stocks and ADRs (TradingView's stock screener covers both), cached a week."""
    path = CACHE_DIR / "lk_stocks.json"
    cached = disk_json(path, {}) or {}
    if cached.get("date") and (date.today() - date.fromisoformat(cached["date"])).days < 7 and cached.get("tickers"):
        return set(cached["tickers"])
    cs = common_stock_set(key)
    rows = massive_get_all("/v3/reference/tickers", {"market": "stocks", "type": "ADRC", "active": "true", "limit": 1000},
                           key, max_pages=6)
    tks = sorted(set(cs) | {r.get("ticker") for r in rows if r.get("ticker")})
    if tks:
        atomic_write_json(path, {"date": date.today().isoformat(), "tickers": tks})
    return set(tks)


def lk_whole_panel(key: str, progress=None) -> Optional[Dict[str, pd.DataFrame]]:
    """Every US stock's daily bars for the last LK_SESSIONS sessions from Massive grouped bars (cached on disk, shared
    with Market > Breadth), common stocks and ADRs only, $1 and up."""
    try:
        only = lk_stock_set(key)
    except Exception:
        only = None
    return grouped_panel(LK_SESSIONS, key, only=only or None, min_price=1.0, progress=progress)


def lk_features(P: Dict[str, pd.DataFrame], today: Optional[date] = None, live: bool = False,
                drop_last: bool = False) -> pd.DataFrame:
    """Each name's screener fields as of its last completed session (today's unfinished bar left out when a live
    snapshot supplies today; drop_last=True steps back one more session, to see what the scanner saw that morning).
    TradingView's definitions where they're known: average volume over 10 sessions; price x volume = the last close x
    the last session's volume; price x volume 1W = the last close x the week's volume; volatility 1W read as the average
    daily high-low range of the last five sessions, in % of the low; ADR% = the 20-session average of high/low, less 1."""
    C, O, H, L, V = (P[k].astype(float) for k in ("close", "open", "high", "low", "volume"))
    keep = np.ones(len(C), bool)
    if live and today is not None:
        keep &= np.asarray(C.index < pd.Timestamp(today))
    if drop_last:
        idx = np.flatnonzero(keep)
        if len(idx):
            keep[idx[-1]] = False
    C, O, H, L, V = C[keep], O[keep], H[keep], L[keep], V[keep]
    if len(C) < 25:
        return pd.DataFrame()
    last = C.iloc[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rngp = H / L - 1.0
        f = pd.DataFrame({
            "close": last, "open": O.iloc[-1], "prev_close": C.iloc[-2], "high": H.iloc[-1], "low": L.iloc[-1],
            "volume": V.iloc[-1], "avg_vol10": V.iloc[-10:].mean(), "pxvol": last * V.iloc[-1],
            "pxvol_1w": last * V.iloc[-5:].sum(), "vol_1w": rngp.iloc[-5:].mean() * 100,
            "adr20": (H / L).iloc[-20:].mean() * 100 - 100, "chg": last / C.iloc[-2] - 1, "chg_open": last / O.iloc[-1] - 1,
            "perf_1w": last / C.iloc[-6] - 1, "perf_1m": last / C.iloc[-22] - 1,
            "perf_1m_wk_ago": C.iloc[-6] / C.iloc[-27] - 1 if len(C) > 27 else np.nan,
            "hi52": last / H.iloc[-252:].max() - 1})
        for s in (9, 21, 50, 150):
            f[f"ema{s}"] = C.ewm(span=s, min_periods=s).mean().iloc[-1]
        f["ext21"] = last / f["ema21"] - 1
        f["ext50"] = last / f["ema50"] - 1
        e3 = f[["ema9", "ema21", "ema50"]]
        f["ema_conv"] = (e3.max(axis=1) - e3.min(axis=1)) / last * 100
    f["asof"] = C.index[-1]
    return f[last.notna() & (last > 0)]


def lk_live(snap: Dict[str, Dict[str, Any]], today: date) -> pd.DataFrame:
    """From the all-tickers snapshot: the prior close, the latest price (today's latest minute, else today's bar), the
    volume so far today (the accumulated volume, pre-market included), the open, and whether the name printed today."""
    rows = {}
    for t, s in (snap or {}).items():
        if _bad_symbol(t):
            continue
        pv, dy, mn = s.get("prevDay") or {}, s.get("day") or {}, s.get("min") or {}
        pc = _n(pv.get("c"), np.nan)
        mt = ts_et(mn.get("t"))
        fresh = bool(mt is not None and mt.date() == today)
        last = _n(mn.get("c"), 0.0) if fresh else _n(dy.get("c"), 0.0)
        if not (pc > 0 and last > 0):
            continue
        o = _n(dy.get("o"), 0.0)
        rows[t] = {"prev_close_live": pc, "last": last, "open_live": o if o > 0 else np.nan,
                   "vol_today": max(_n(mn.get("av"), 0.0) if fresh else 0.0, _n(dy.get("v"), 0.0)),
                   "min_time": mt, "fresh": fresh}
    D = pd.DataFrame.from_dict(rows, orient="index")
    if len(D):
        D["chg_now"] = D["last"] / D["prev_close_live"] - 1
        D["gap_open"] = D["open_live"] / D["prev_close_live"] - 1
    return D


def lk_demo_snapshot(P: Dict[str, pd.DataFrame], today: date) -> Dict[str, Dict[str, Any]]:
    """A synthetic 8:45 ET pre-market snapshot on the demo panel: most names drift a little, a few gap hard either way
    on volume."""
    C, V, H, L, O = (P[k] for k in ("close", "volume", "high", "low", "open"))
    m = C.index < pd.Timestamp(today)
    C, V, H, L, O = C[m], V[m], H[m], L[m], O[m]
    rng = np.random.default_rng(zlib.crc32(f"lkdemo{today}".encode()))
    t_ms = int(pd.Timestamp(datetime.combine(today, datetime.min.time()) + timedelta(hours=8, minutes=45))
               .tz_localize("America/New_York").tz_convert("UTC").value // 10 ** 6)
    snap = {}
    for t in C.columns:
        c = C[t].dropna()
        if len(c) < 30:
            continue
        pc = float(c.iloc[-1])
        av10 = float(V[t].dropna().iloc[-10:].mean())
        big = rng.random() < 0.07
        g = rng.normal(0, 0.008) + ((1 if rng.random() < 0.75 else -1) * rng.uniform(0.03, 0.30) if big else 0.0)
        snap[t] = {"prevDay": {"o": float(O[t].iloc[-1]), "h": float(H[t].iloc[-1]), "l": float(L[t].iloc[-1]), "c": pc,
                               "v": float(V[t].iloc[-1])},
                   "day": {"o": 0, "h": 0, "l": 0, "c": 0, "v": 0},
                   "min": {"c": round(pc * (1 + g), 2), "t": t_ms,
                           "av": float(av10 * (rng.uniform(0.005, 0.02) + (abs(g) * rng.uniform(0.5, 2.5) if big else 0)))},
                   "updated": t_ms * 10 ** 6}
    return snap


def lk_scan(F: pd.DataFrame, Lv: Optional[pd.DataFrame], kind: str, prm: Dict[str, float], mode: str,
            ascending: bool = False) -> Tuple[pd.DataFrame, List[Tuple[str, int]]]:
    """One of Luk's screeners on the features (and the snapshot, when live). mode: 'pre-market' (live pre-market:
    sorted by the change from the prior close), 'session' (after the open: the gap at the open stands in for the
    pre-market's final change), or 'last session' (no live data: that session's open gap, on the fields as of the
    session before). Returns the rows passing every filter except market cap (checked on the top rows afterwards),
    sorted, and the funnel of how many names were left after each filter."""
    if F is None or not len(F):
        return pd.DataFrame(), []
    D = F.copy()
    live = bool(Lv is not None and len(Lv) and mode in ("pre-market", "session"))
    if live and (kind == "premarket" or (kind == "potent" and mode == "session")):
        D = D.join(Lv, how="inner")
    else:
        live = False
    funnel = [("US stocks with a close" if not live else "in the snapshot, with history", len(D))]
    if kind == "premarket":
        if mode == "pre-market":
            D = D[D["fresh"].astype(bool)]
            D["move"] = D["chg_now"]
            D["pm_share"] = D["vol_today"] / D["avg_vol10"]
            funnel.append(("printed in today's pre-market", len(D)))
        elif mode == "session":
            D["move"] = D["gap_open"]
            D["pm_share"] = np.nan
        else:
            D["move"] = D["next_open"] / D["close"] - 1 if "next_open" in D else np.nan
            D["pm_share"] = np.nan
        steps = [("10-day average volume over {:,.0f}K shares".format(prm["avgvol"]), D["avg_vol10"] >= prm["avgvol"] * 1e3),
                 ("price x volume over ${:,.0f}M".format(prm["pxvol"]), D["pxvol"] >= prm["pxvol"] * 1e6),
                 ("volatility, 1 week, over {:g}%".format(prm["vol1w"]), D["vol_1w"] >= prm["vol1w"])]
        sort_col = "move"
    elif kind == "leader":
        steps = [("10-day average volume over {:,.0f}K shares".format(prm["avgvol"]), D["avg_vol10"] >= prm["avgvol"] * 1e3),
                 ("price x volume, 1 week, over ${:,.0f}M".format(prm["pxvol1w"]), D["pxvol_1w"] >= prm["pxvol1w"] * 1e6)]
        sort_col = "perf_1m"
    else:
        if live and mode == "session":
            px = D["last"]
            D["chg"], D["chg_open"] = D["chg_now"], D["last"] / D["open_live"] - 1
            D["pxvol"] = D["last"] * D["vol_today"]
        else:
            px = D["close"]
        steps = [("price over the 50-day EMA", px > D["ema50"]), ("price at or over the 21-day EMA", px >= D["ema21"]),
                 ("volatility, 1 week, over {:g}%".format(prm["vol1w"]), D["vol_1w"] >= prm["vol1w"]),
                 ("price x volume over ${:,.0f}M".format(prm["pxvol"]), D["pxvol"] >= prm["pxvol"] * 1e6),
                 ("change from the open outside ±{:g}%".format(prm["band"]), D["chg_open"].abs() >= prm["band"] / 100)]
        sort_col = "chg"
    ok = pd.Series(True, index=D.index)
    for lab, m in steps:
        ok &= m.fillna(False).astype(bool)
        funnel.append((lab, int(ok.sum())))
    out = D[ok & D[sort_col].notna()].sort_values(sort_col, ascending=ascending)
    return out, funnel


def lk_caps(tickers: List[str], uni: pd.DataFrame, src: str, key: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Market cap (and an industry for names your file doesn't cover): your universe file first, then Massive's
    reference data (kept for the day), demo values on demo data."""
    out: Dict[str, Dict[str, Any]] = {}
    info = uni.set_index("ticker") if (uni is not None and "ticker" in uni) else pd.DataFrame()
    for t in tickers:
        if t in info.index and "mcap" in info and np.isfinite(_n(info.at[t, "mcap"], np.nan)) and _n(info.at[t, "mcap"]) > 0:
            out[t] = {"mcap": float(info.at[t, "mcap"]), "industry": str(info.at[t, "industry"]) if "industry" in info else "",
                      "src": "your file"}
    need = [t for t in tickers if t not in out]
    if not need:
        return out
    if src == "demo":
        for t, v in demo_catalysts(need).items():
            out[t] = {"mcap": v["ov"]["market_cap"], "industry": "", "src": "demo"}
        return out
    if not key:
        return out
    store = _brief_store().setdefault("lk_caps", {})
    today_ = date.today().isoformat()
    todo = [t for t in need if store.get(t, (None,))[0] != today_]

    def one(t):
        try:
            return t, fetch_overview(t, key)
        except Exception:
            return t, None
    if todo:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for fut in as_completed([ex.submit(one, t) for t in todo]):
                t, ov = fut.result()
                if ov is not None:
                    store[t] = (today_, ov)
    for t in need:
        ov = store.get(t, (None, None))[1]
        if ov:
            out[t] = {"mcap": _n(ov.get("market_cap"), np.nan), "industry": str(ov.get("sic") or "").title(), "src": "Massive"}
    return out


def lk_apply_caps(rows: pd.DataFrame, caps: Dict[str, Dict[str, Any]], mcap_min_m: float, n_check: int) -> pd.DataFrame:
    """Market cap on the top n_check rows: under the floor is dropped, unknown is kept (flagged)."""
    top = rows.head(n_check).copy()
    top["mcap"] = [caps.get(t, {}).get("mcap", np.nan) for t in top.index]
    top["cap_src"] = [caps.get(t, {}).get("src", "unknown") for t in top.index]
    top["ind_ref"] = [caps.get(t, {}).get("industry", "") for t in top.index]
    keep = top["mcap"].isna() | (top["mcap"] >= mcap_min_m * 1e6)
    return top[keep]


def lk_ep_gap(move: pd.Series) -> pd.Series:
    """The War Room's episodic-pivot tier by the gap alone (the volume test waits for the session)."""
    out = pd.Series("", index=move.index, dtype=object)
    for name, mv, _ in reversed(EP_TIERS):
        out[move >= mv] = name
    return out


def lk_fade(P: Dict[str, pd.DataFrame], spy: Optional[pd.Series], today: date, Lv: Optional[pd.DataFrame] = None,
            look: int = 2) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Luk's fade on the last completed session, with the same rules the bear ledger scores (br_fade_parts):
    REJECTED = the weak bounce was rejected at the converging EMAs in the last `look` sessions and the stock is still
    under the 21-day EMA (short a break of that day's low, stop at its high); TESTING = the setup is there and the
    price is at the 21-day EMA now, no rejection yet. With a live snapshot, 'triggered' = trading under the trigger."""
    C = P["close"]
    keep = np.asarray(C.index < pd.Timestamp(today))
    o, h, l, c, v = (P[k][keep].iloc[-260:].astype(float) for k in ("open", "high", "low", "close", "volume"))
    if len(c) < 70:
        return pd.DataFrame(), {}
    S = br_states(o, h, l, c, v, pd.DataFrame(np.nan, index=c.index, columns=c.columns))
    fp = br_fade_parts(o, h, l, c, v, S)
    rej = (fp["setup"] & fp["reject"]).fillna(False).astype(bool)
    recent = rej.iloc[-look:].to_numpy()
    ago = np.where(recent.any(axis=0), np.argmax(recent[::-1], axis=0), -1)       # sessions since the latest rejection
    e21 = S["e21"].iloc[-1]
    under = (c.iloc[-1] < e21).to_numpy()
    rejected = (ago >= 0) & under
    testing = (fp["setup"].iloc[-1].fillna(False) & fp["touched"].iloc[-1].fillna(False)).to_numpy() & ~rejected
    lo_since = np.array([l.iloc[len(l) - a_:, j].min() if a_ > 0 else np.inf for j, a_ in enumerate(ago)])
    lo_sig = np.array([l.iloc[len(l) - 1 - a_, j] if a_ >= 0 else np.nan for j, a_ in enumerate(ago)])
    fired_since = rejected & (lo_since < lo_sig)                # a later session already broke the rejection day's low
    pick = rejected | testing
    names = np.asarray(c.columns)[pick]
    if not len(names):
        out = pd.DataFrame()
    else:
        ii = np.where(rejected[pick], len(c) - 1 - ago[pick], len(c) - 1)
        jj = np.flatnonzero(pick)
        L_, H_ = l.to_numpy()[ii, jj], h.to_numpy()[ii, jj]
        out = pd.DataFrame({"status": np.where(fired_since[pick], "TRIGGERED SINCE",
                                               np.where(rejected[pick], "REJECTED", "TESTING")),
                            "signal_day": c.index[ii], "close": c.iloc[-1].to_numpy()[jj],
                            "trigger": L_, "stop": H_, "risk": H_ / L_ - 1,
                            "vs21": (c.iloc[-1] / e21 - 1).to_numpy()[jj],
                            "vs50": (c.iloc[-1] / S["e50"].iloc[-1] - 1).to_numpy()[jj],
                            # the setup as it stood on the rejection day (today's for names still testing)
                            "spread_atr": fp["spread_atr"].to_numpy()[ii, jj],
                            "bounce_atr": fp["bounce_atr"].to_numpy()[ii, jj],
                            "bounce_vol": fp["bounce_vol"].to_numpy()[ii, jj],
                            "adr20": ((h / l).iloc[-20:].mean() * 100 - 100).to_numpy()[jj],
                            "pxvol": (c.iloc[-1] * v.iloc[-1]).to_numpy()[jj],
                            "avg_vol10": v.iloc[-10:].mean().to_numpy()[jj]}, index=names)
        if Lv is not None and len(Lv):
            out["last"] = Lv["last"].reindex(out.index)
            out["triggered"] = out["last"] < out["trigger"]
        out["in_range"] = out["risk"] <= 0.05                      # his stops run 1.5-5%
        out["_o"] = out["status"].map({"REJECTED": 0, "TESTING": 1, "TRIGGERED SINCE": 2})
        out = out.sort_values(["_o", "spread_atr"]).drop(columns="_o")
    mpb = br_market_pullback(spy[spy.index < pd.Timestamp(today)] if spy is not None else None)
    info = {}
    if mpb is not None and len(mpb):
        r_ = mpb.iloc[-1]
        info = {"pullback": bool(r_["pullback"]), "vs21": float(r_["vs21"]), "off20": float(r_["off20"]), "asof": mpb.index[-1]}
    return out, info


# ═══════════════════════════════════════════════════════════════════════════
#  SCREENER  (one row per name, every module's read attached)
#  Frog in the pan (Da, Gurun & Warachka 2014): over the 12-1 month formation
#  window, ID = sign(PRET) x (% down days - % up days). Low ID = information
#  arriving in many small steps, which the paper finds produces stronger, longer
#  momentum. "FIP yes" = positive 12-1 return and ID in the lowest share of the
#  winners (default lowest third).
#  Quiet accumulation (Gervais, Kaniel & Mingelgrin 2001): a day in the window with
#  volume >= 2x its prior 20-day average while the close moved less than the
#  20-day average daily range.
# ═══════════════════════════════════════════════════════════════════════════

def screen_metrics(P: Dict[str, pd.DataFrame], quiet_window: int = 10) -> pd.DataFrame:
    c, h, l, v = P["close"], P["high"], P["low"], P["volume"]
    r = c.pct_change(fill_method=None)
    out = pd.DataFrame(index=c.columns)
    if len(c) >= 253:
        form = r.iloc[-252:-21]
        out["pret_12_1"] = (c.iloc[-22] / c.iloc[-253] - 1) * 100
        pos, neg = (form > 0).mean(), (form < 0).mean()
        out["fip_id"] = np.sign(out["pret_12_1"]) * (neg - pos)
    else:
        out["pret_12_1"] = np.nan
        out["fip_id"] = np.nan
    out["ret_1m"] = (c.iloc[-1] / c.iloc[-22] - 1) * 100
    out["ret_1d"] = (c.iloc[-1] / c.iloc[-2] - 1) * 100
    out["pct_of_52w_high"] = c.iloc[-1] / h.iloc[-252:].max() * 100
    vavg = v.shift(1).rolling(20).mean()
    out["rvol"] = v.iloc[-1] / v.iloc[-51:-1].mean()
    adr = ((h / l - 1).rolling(20).mean()).shift(1)
    quiet = (v >= 2 * vavg) & (r.abs() <= adr)
    out["quiet_acc_days"] = quiet.iloc[-quiet_window:].sum()
    out["dollar_vol_m"] = (c * v).iloc[-20:].mean() / 1e6
    return out


def fip_flags(m: pd.DataFrame, lowest_share: float = 1 / 3) -> pd.Series:
    win = m["pret_12_1"] > 0
    ids = m.loc[win, "fip_id"].dropna()
    if ids.empty:
        return pd.Series(False, index=m.index)
    cut = ids.quantile(lowest_share)
    return (win & (m["fip_id"] <= cut)).fillna(False)


# ---- Brief > Setups: the best names from the MACD, TraderLion, RS and 8-week scans, written up like the Brief's movers ----

SU_FAMILIES = ("MACD", "TraderLion", "RS", "8-week", "VWAP", "EP 9M")
SU_FAM_COLOR = {"MACD": "#5b8dee", "TraderLion": "#f5a623", "RS": "#199e70", "8-week": "#a77bf3", "VWAP": "#e8c547", "EP 9M": "#e05c5c"}
SU_STATUS_RANK = {"trig": 0, "today": 1, "week": 2, "watch": 3}
SU_TODAY_N, SU_WEEK_N, SU_TABLE_N, SU_FETCH = 3, 4, 25, 12
SU_NEAR_PCT = 5.0                 # this week: the trigger within 5% of the last price
SU_MIN_PX, SU_MIN_DV = 5.0, 5.0   # liquidity gate: price and $M a day
SU_MIN_ADR = 3.5                  # default minimum average daily range, % (20-day mean of high / low - 1)
SU_RS_TRENDS = ("ALL-TIMEFRAME LEADER", "EMERGING", "ACCELERATING")
SU_LEDGER_ID = {"Full pad (six averages)": "tl:full", "Short pad (10/21/23)": "tl:short", "Deepvue 1-3% rule": "tl:deepvue",
                "Power of 3": "tl:power3", "ChartMaster pocket": "rs8:pocket", "BoxTrader trigger": "rs8:box",
                "RS new high on a breakout": "rs8:rsnh_brk"}


def su_frame(uni: pd.DataFrame, ab: Dict[str, Any], bars: Dict[str, pd.DataFrame], spy: Optional[pd.DataFrame],
             stack: Optional[pd.DataFrame], hits: Optional[pd.DataFrame], refuse: set, fm=None, vc=None,
             D: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per name with everything the five scans read, from the same cached builders the Screener, RS 8-week and RS
    leaders tabs use (so nothing is computed twice in a run), plus today's tape from the Brief (move, gap, VWAP,
    relative volume, EP tier) and the price levels the plans need."""
    asof = str(ab["asof"])
    P = ab["P"]
    rs8 = None
    if spy is not None:
        rs8, _ = memo(("rs8", tuple(sorted(bars)), str(spy.index[-1]), 4.5, -3.0, 6.0),
                      lambda: rs8_table(bars, spy["close"], 4.5, (-3.0, 6.0)))
    tight = float(st.session_state.get("sc_lp_tight", 3.0))
    df = memo(("screen", tuple(sorted(bars)), asof, len(stack) if stack is not None else 0,
               len(hits) if hits is not None else 0, tuple(sorted(refuse)), tight),
              lambda: build_screen(uni, ab, rs8, stack, hits, refuse, fm, vc, tight)).copy()
    mset = st.session_state.get("sc_mc_set", "12/26/9")
    try:
        df = df.join(mc_block(ab, mset if mset in MC_SETTINGS else "12/26/9")["snap"], how="left")
    except Exception:
        pass
    try:                                               # anchored VWAPs (Stocks > VWAP)
        awS = aw_block(ab)["snap"]
        df = df.join(awS[[c_ for c_ in AW_SCREEN_COLS if c_ in awS and c_ not in df.columns]], how="left")
    except Exception:
        pass
    if spy is not None:
        C, V = P["close"], P["volume"]
        R = memo(("rsx", asof, C.shape, str(spy["close"].index[-1]), "auto"), lambda: rs_leaders(C, V, spy["close"], uni, None))
        T = R["T"].rename(columns={"from_hi": "rx_from_hi", "close": "rx_close", "dv_m": "rx_dv_m", "name": "rx_name",
                                   "industry": "rx_industry", "theme": "rx_theme"})
        df = df.join(T[[c_ for c_ in ("IBD", "tf", "trend", "rs_leads", "rs_nh252", "resilience", "leader", "rx_from_hi",
                                      "above50", "above200", "mansfield") if c_ in T]], how="left")
    H, L, Cl = P["high"], P["low"], P["close"]
    try:                                               # Stockbee's EP 9 million, the last one within the Brief's week
        E9 = memo(("su_ep9", asof, P["close"].shape), lambda: ep9m_last(P, EP9M_LOOK))
        df = df.drop(columns=[c_ for c_ in E9.columns if c_ in df.columns]).join(E9, how="left")   # the Screener's is 20 sessions
    except Exception:
        pass
    df["hi_today"] = H.iloc[-1].reindex(df.index)
    df["prev_hi"] = H.iloc[-2].reindex(df.index) if len(H) > 1 else np.nan
    df["hi3"] = H.iloc[-3:].max().reindex(df.index)
    df["lo10"] = L.iloc[-10:].min().reindex(df.index)
    df["hi252"] = H.iloc[-252:].max().reindex(df.index)
    df["ema21"] = Cl.ewm(span=21, adjust=False).mean().iloc[-1].reindex(df.index)
    df["bar_date"] = str(Cl.index[-1].date())
    if D is not None and len(D):
        keep = [c_ for c_ in ("move", "gap", "chg", "rvol", "pm_share", "vwap", "last", "prev_close", "dv_m", "ep_tier",
                              "down_tier", "setup", "rs", "ext50_atr", "from_hi", "atr", "adr", "bc_earn", "points", "grade",
                              "new_hi") if c_ in D]
        Dk = D[keep].rename(columns={"setup": "d_setup", "rs": "d_rs", "from_hi": "d_from_hi"})
        for c_ in [c_ for c_ in Dk.columns if c_ in df.columns]:       # today's tape (paced, live) wins over end-of-day
            df[c_] = Dk[c_].reindex(df.index).combine_first(df[c_])
        df = df.join(Dk[[c_ for c_ in Dk.columns if c_ not in df.columns]], how="left")
    if "last" not in df:
        df["last"] = df.get("close")
    df["last"] = df["last"].fillna(df.get("close"))
    df["vs_vwap"] = df["last"] / df["vwap"] - 1 if "vwap" in df else np.nan
    dv = df["dv_m"] if "dv_m" in df else df.get("dollar_vol_m", pd.Series(np.nan, index=df.index))
    df["su_dv"] = dv.fillna(df.get("dollar_vol_m", pd.Series(np.nan, index=df.index)))
    return df


def _su_when(age: float) -> str:
    a_ = int(_n(age, 0))
    return "today" if a_ == 0 else ("yesterday" if a_ == 1 else f"{a_} sessions ago")


def _su_row(t, fam, status, signal, trig, stop, why, score, trig_why, stop_why, ledger_id="") -> Dict[str, Any]:
    trig, stop = _n(trig, np.nan), _n(stop, np.nan)
    risk = (trig - stop) / trig * 100 if np.isfinite(trig) and np.isfinite(stop) and trig > stop > 0 else np.nan
    return {"ticker": t, "family": fam, "status": status, "signal": signal, "trigger": trig, "stop": stop, "risk_pct": risk,
            "why": why, "score": float(score), "trig_why": trig_why, "stop_why": stop_why, "ledger_id": ledger_id}


def su_adr(F: pd.DataFrame) -> pd.Series:
    """Average daily range, %: the 20-day mean of high / low - 1 (the Screener's ADR column), else the Brief's."""
    a = F["adr20"] if "adr20" in F else pd.Series(np.nan, index=F.index)
    return a.combine_first(F["adr"]) if "adr" in F else a


def su_candidates(F: pd.DataFrame, favored: Optional[List[str]] = None, min_adr: float = 0.0) -> pd.DataFrame:
    """Every name each scan would show, with its status (fired today, triggered today, setting up, or still far from the
    trigger), the plan (buy stop, protective stop, risk) and a 0-10 score of how clean the setup is."""
    favored = favored or list(MC_SETUPS)
    g = lambda r, c, d=np.nan: r[c] if c in r and pd.notna(r[c]) else d
    gate = (F["last"].fillna(F.get("close")) >= SU_MIN_PX) & (F["su_dv"].fillna(0) >= SU_MIN_DV)
    if min_adr > 0:
        gate &= su_adr(F).fillna(0) >= min_adr
    if "refuse" in F:
        gate &= ~F["refuse"].fillna(False).astype(bool)
    F = F[gate]
    rows: List[Dict[str, Any]] = []
    bar_date = str(F["bar_date"].iloc[0]) if len(F) else ""
    # ---- MACD: the freshest bullish setup in the last five sessions, with its own plan (mc_snapshot)
    if "mc_setup_key" in F:
        for t, r in F[F["mc_setup_key"].fillna("").astype(str) != ""].iterrows():
            k_, age = str(r["mc_setup_key"]), _n(r.get("mc_setup_age"), 0)
            trig_txt = str(g(r, "mc_triggered", "") or "")
            if age == 0:
                status = "today"
            elif trig_txt:
                if trig_txt.replace("triggered ", "") != bar_date:
                    continue                                   # triggered on an earlier day: stale, don't chase
                status = "trig"
            else:
                status = "week"
            adr = _n(g(r, "adr20"), np.nan)
            risk = _n(g(r, "mc_risk_pct"), np.nan)
            tide = str(g(r, "mc_tide", "") or "")
            s = (2 + (tide == "UP") + (k_ in favored) + (np.isfinite(risk) and np.isfinite(adr) and risk <= 1.5 * adr)
                 + (_n(g(r, "composite"), 0) >= 70) + (_n(g(r, "peer_rs"), 0) >= 70) + (not bool(g(r, "overhead_200", False)))
                 - 2 * bool(g(r, "mc_ext", False)))
            why = (f"{MC_SETUPS.get(k_, k_)} {_su_when(age)}; weekly tide {tide or 'n/a'}, daily MACD-V "
                   f"{_n(g(r, 'mc_macdv'), 0):+.0f}" + ("; favored by today's regime" if k_ in favored and len(favored) < len(MC_SETUPS) else ""))
            rows.append(_su_row(t, "MACD", status, MC_SETUPS.get(k_, k_), g(r, "mc_trigger"), g(r, "mc_stop"), why, s,
                                "the signal day's high", MC_STOP_TXT.get(MC_STOP_KIND.get(k_, "low10"), "10-day low"), f"macd:{k_}"))
    # ---- TraderLion: LaunchPads (full, short, Deepvue) and Power of 3 within five sessions
    if "tl_full_age" in F:
        kinds = [("full", "tl_full_age"), ("short", "tl_short_age"), ("deepvue", "tl_deepvue_age"), ("power3", "tl_power3_age")]
        near = pd.concat([F[c_].fillna(999) for _, c_ in kinds if c_ in F], axis=1).min(axis=1) <= 5
        for t, r in F[near].iterrows():
            ages = [(k_, _n(g(r, c_), 999)) for k_, c_ in kinds if c_ in F]
            k_, age = min(ages, key=lambda x: x[1]) if ages else ("", 999)
            if age > 5:
                continue
            last = _n(g(r, "last"), np.nan)
            rp = _n(g(r, "risk_to_pad"), np.nan)
            stop = last / (1 + rp / 100) if np.isfinite(rp) and np.isfinite(last) and rp > -50 else _n(g(r, "lo10"), np.nan)
            if not (np.isfinite(stop) and np.isfinite(last)) or last <= stop:
                continue                                       # back under the pad: the setup failed
            status = "today" if age == 0 else "week"
            trig = _n(g(r, "hi_today"), np.nan) if age == 0 else _n(g(r, "hi3"), np.nan)
            grp = _n(g(r, "group_lp"), 0)
            late, r200 = bool(g(r, "late_cycle", False)), bool(g(r, "sma200_rising", False))
            s = (2 + (k_ == "full") + (grp >= 2) + (grp >= 4) + (np.isfinite(rp) and rp <= 3) + r200 - late
                 + (_n(g(r, "peer_rs"), 0) >= 70) + (_n(g(r, "composite"), 0) >= 70))
            sp, spp = _n(g(r, "lp_spread6"), np.nan), _n(g(r, "lp_spread_pct"), np.nan)
            why = (f"{TL_KINDS[k_]} {_su_when(age)}"
                   + (f": six averages within {sp:.1f}% of price, tighter than {(1 - spp) * 100:.0f}% of its last year" if k_ != "power3" and np.isfinite(sp) and np.isfinite(spp) else "")
                   + (f"; risk to the pad {rp:.1f}%" if np.isfinite(rp) else "")
                   + f"; {grp:.0f} of its group's top-10 RS names have pads" + ("; 200-day rising" if r200 else "")
                   + ("; late cycle (doubled off its 52-week low)" if late else ""))
            rows.append(_su_row(t, "TraderLion", status, TL_KINDS[k_], trig, stop, why, s,
                                "the signal day's high" if age == 0 else "the 3-day high",
                                "the pad (lowest of the 10, 21 and 23-day)" if k_ != "power3" else "the pad (10/21/23-day)",
                                SU_LEDGER_ID.get(TL_KINDS[k_], "")))
    # ---- RS: leaders on several time frames, today's RS-line highs, and leaders sitting under their highs
    if "IBD" in F:
        lead = (F["IBD"].fillna(0) >= 80) & ((F["tf"].fillna(0) >= 4) | F["trend"].fillna("").isin(SU_RS_TRENDS))
        for t, r in F[lead].iterrows():
            nh, leads = bool(g(r, "rs_nh252", False)), bool(g(r, "rs_leads", False))
            brk = bool(g(r, "rs_nh_on_breakout", False)) or bool(g(r, "new_hi", False))
            fh = _n(g(r, "rx_from_hi"), np.nan)
            if nh and (leads or brk):
                status, signal = "today", ("RS-line new high ahead of price" if leads else "RS new high on a breakout")
                trig, tw = _n(g(r, "hi_today"), np.nan), "today's high"
            elif bool(g(r, "above50", False)) and np.isfinite(fh) and fh >= -8:
                status, signal = "week", "RS leader under its 52-week high"
                trig, tw = _n(g(r, "hi252"), np.nan), "the 52-week high"
            else:
                continue
            stop = _n(g(r, "lo10"), np.nan)
            s = (2 + (_n(g(r, "IBD"), 0) >= 90) + (_n(g(r, "tf"), 0) >= 5) + (_n(g(r, "resilience"), 0) >= 80) + leads + nh
                 + (_n(g(r, "composite"), 0) >= 70) + (np.isfinite(fh) and fh >= -3))
            line = ("RS line at a new 252-day high before price (leads)" if leads else "RS line at a new 252-day high" if nh
                    else "RS line not at a new high")
            tr_ = str(g(r, "trend", "") or "")
            why = (f"{tr_.capitalize() if tr_ else 'RS leader'}: IBD {_n(g(r, 'IBD'), 0):.0f}, top 20% on "
                   f"{_n(g(r, 'tf'), 0):.0f} of 5 time frames, resilience {_n(g(r, 'resilience'), 0):.0f}; {line}; "
                   f"{fh:+.1f}% from its 52-week high")
            rows.append(_su_row(t, "RS", status, signal, trig, stop, why, s, tw, "the 10-day low",
                                "rs8:rsnh_brk" if status == "today" else ""))
    # ---- 8-week: ChartMaster pocket pullbacks and BoxTrader triggers (RS 8-week tab)
    if "ext_8w" in F:
        b_ = lambda c_: F[c_].fillna(False).astype(bool) if c_ in F else pd.Series(False, index=F.index)
        cand8 = b_("boxtrader_trigger") | b_("chartmaster_pullback") | (b_("in_8w_pocket") & b_("e8_rising"))
        for t, r in F[cand8].iterrows():
            box, cm = bool(g(r, "boxtrader_trigger", False)), bool(g(r, "chartmaster_pullback", False))
            pocket, e8 = bool(g(r, "in_8w_pocket", False)), bool(g(r, "e8_rising", False))
            ext = _n(g(r, "ext_8w"), np.nan)
            bounce = cm and _n(g(r, "last"), 0) > _n(g(r, "prev_hi"), np.inf)
            if box or bounce:
                status = "today"
                signal = "BoxTrader trigger" if box else "ChartMaster pocket"
                trig = _n(g(r, "hi_today"), np.nan)
            elif cm or (pocket and e8):
                status, signal = "week", ("ChartMaster pocket" if cm else "8-week pocket, RS-line high not confirmed")
                trig = _n(g(r, "hi_today"), np.nan)
            else:
                continue
            e8w = _n(g(r, "close"), np.nan) / (1 + ext / 100) if np.isfinite(ext) else np.nan
            stop = e8w * 0.97 if np.isfinite(e8w) else _n(g(r, "lo10"), np.nan)
            s = (2 + 2 * cm + e8 + bool(g(r, "rs_nh_252", False)) + (_n(g(r, "composite"), 0) >= 70)
                 + (_n(g(r, "peer_rs"), 0) >= 70) - (np.isfinite(ext) and ext > 6))
            try:
                why = rs8_sentence(r).split(", ", 1)[1].rstrip(".")
                why = why[0].upper() + why[1:]
            except Exception:
                why = f"{signal}: {ext:+.1f}% vs the 8-week"
            rows.append(_su_row(t, "8-week", status, signal, trig, stop, why, s, "today's high",
                                "3% under the 8-week EMA (the pocket's floor)", SU_LEDGER_ID.get(signal, "")))
    # ---- VWAP (Shannon): the freshest anchored-VWAP setup in the last five sessions, with its plan (aw_snapshot)
    if "vw_setup_key" in F:
        for t, r in F[F["vw_setup_key"].fillna("").astype(str) != ""].iterrows():
            k_, age = str(r["vw_setup_key"]), _n(r.get("vw_setup_age"), 0)
            trig_txt = str(g(r, "vw_triggered", "") or "")
            if age == 0:
                status = "today"
            elif trig_txt:
                if trig_txt.replace("triggered ", "") != bar_date:
                    continue                                   # triggered on an earlier day: stale, don't chase
                status = "trig"
            else:
                status = "week"
            stop_ = _n(g(r, "vw_stop"), np.nan)
            if bool(g(r, "vw_failed", False)) or (np.isfinite(stop_) and _n(g(r, "last"), np.inf) <= stop_):
                continue                                       # back under the stop: the test failed
            adr, risk = _n(g(r, "adr20"), np.nan), _n(g(r, "vw_risk_pct"), np.nan)
            ph, pl = _n(g(r, "vw_pos_hi"), np.nan), _n(g(r, "vw_pos_lo"), np.nan)
            s = (2 + (str(g(r, "vw_state", "")) == "ABOVE BOTH") + (k_ in ("pull_lo", "pull_ev", "pinch"))
                 + (np.isfinite(risk) and np.isfinite(adr) and risk <= 1.5 * adr) + (_n(g(r, "composite"), 0) >= 70)
                 + (_n(g(r, "peer_rs"), 0) >= 70) + (not bool(g(r, "overhead_200", False)))
                 - (np.isfinite(ph) and ph > 15))
            why = (f"{AW_SETUPS.get(k_, k_)} {_su_when(age)}; "
                   + (f"{ph:+.1f}% vs the AVWAP from the 52-week high ({int(_n(g(r, 'vw_age_hi'), 0))} sessions back)" if np.isfinite(ph) else "")
                   + (f", {pl:+.1f}% vs the one from the 63-day low" if np.isfinite(pl) else "")
                   + (f", {_n(g(r, 'vw_pos_ev'), 0):+.1f}% vs the gap-up day's" if np.isfinite(_n(g(r, "vw_pos_ev"), np.nan)) else ""))
            rows.append(_su_row(t, "VWAP", status, AW_SETUPS.get(k_, k_), g(r, "vw_trigger"), stop_, why, s,
                                "the signal day's high", AW_STOP_TXT.get(AW_STOP_OF.get(k_, "avh"), "the line less 0.5 ATR"),
                                f"vw:{k_}"))
    # ---- EP 9 million (Stockbee): 9M+ shares on 3x+ usual volume, up on the day. Fired today, or in the last five
    # sessions and still holding above the EP day's low (the delayed entry: a break over its high since)
    if "ep9_age" in F:
        for t, r in F[F["ep9_age"].notna() & (F["ep9_age"] <= EP9M_LOOK)].iterrows():
            age = int(r["ep9_age"])
            lo, hi, mid, hi_s = (_n(r.get(k_), np.nan) for k_ in ("ep9_lo", "ep9_hi", "ep9_mid", "ep9_hi_since"))
            last_ = _n(g(r, "last"), _n(g(r, "close"), np.nan))
            if not (np.isfinite(lo) and np.isfinite(last_)) or last_ <= lo:
                continue                                       # back under the EP day's low: the pivot failed
            strong = _n(r.get("ep9_dcr"), 0) >= EP9M_DCR
            vol_m, rv, dcr = _n(r.get("ep9_vol_m"), 0), _n(r.get("ep9_rvol"), 0), _n(r.get("ep9_dcr"), 0)
            s = (2 + strong + (rv >= 5) + (vol_m >= 20) + (_n(g(r, "IBD"), 0) >= 80) + (_n(g(r, "composite"), 0) >= 70)
                 - (age > 0 and np.isfinite(mid) and last_ < mid))
            why = (f"{vol_m:.0f}M shares, {rv:.1f}x its 50-day average volume, closed {dcr * 100:.0f}% up the day's "
                   f"range {_su_when(age)}"
                   + ("" if age == 0 else f"; holding {(last_ / lo - 1) * 100:.1f}% above the EP day's low"
                      + ("; gave back more than half the EP day" if np.isfinite(mid) and last_ < mid else "")))
            rows.append(_su_row(t, "EP 9M", "today" if age == 0 else "week",
                                "EP 9 million, strong close" if strong else "EP 9 million",
                                hi if age == 0 else hi_s, lo, why, s,
                                "the EP day's high" if age == 0 else "the highest high from the EP day to yesterday",
                                "the EP day's low (Stockbee's low-of-day stop)", "ep:9m_dcr" if strong else "ep:9m"))
    S = pd.DataFrame(rows)
    if S.empty:
        return S
    tape = F.reindex(S["ticker"])
    last = tape["last"].to_numpy(float)
    S["last"] = last
    S["to_trig"] = (S["trigger"].to_numpy(float) / last - 1) * 100
    hit = (S["status"] == "week") & (S["to_trig"] <= 0)            # live price already through the trigger
    S.loc[hit, "status"] = "trig"
    S.loc[(S["status"] == "week") & (S["to_trig"] > SU_NEAR_PCT), "status"] = "watch"
    S["score"] = S["score"].clip(0, 10)
    return S


def su_rank(S: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    """One row per name: its best scan, the other scans it is on (confluence) and a ranking score that adds today's tape
    (relative volume, EP tier, a down day against it) for names that fired today, and closeness for names setting up."""
    if S.empty:
        return S
    S = S.assign(_st=S["status"].map(SU_STATUS_RANK)).sort_values(["ticker", "_st", "score"], ascending=[True, True, False])
    live = S[S["status"] != "watch"]
    fams = live.groupby("ticker")["family"].agg(lambda x: list(dict.fromkeys(x)))
    best = S.groupby("ticker").head(1).set_index("ticker")
    best["families"] = fams.reindex(best.index).apply(lambda v: v if isinstance(v, list) else [])
    best["n_fam"] = best["families"].apply(len)
    tape = F.reindex(best.index)
    col = lambda c_, d_: tape[c_].fillna(d_) if c_ in tape else pd.Series(d_, index=tape.index)
    rv, mv = col("rvol", 0.0), col("move", 0.0)
    ep = col("ep_tier", "").astype(str) != ""
    bonus_today = (rv >= 1.5).astype(int) + ep.astype(int) - (mv <= -0.03).astype(int)
    bonus_week = (best["to_trig"].between(0, 2)).astype(int)
    best["rank"] = (best["score"] + (best["n_fam"] - 1).clip(lower=0)
                    + np.where(best["status"].isin(["today", "trig"]), bonus_today, bonus_week))
    return best.drop(columns="_st").sort_values("rank", ascending=False)


# Stockbee's EP 9 million (Pradeep Bonde): a day trading at least 9 million shares, far above the stock's usual volume,
# usually on a catalyst. His scan is volume over 9M with price over $3; the 3x-usual-volume test keeps names that always
# trade 9M+ out, and the strong-close variant (top 30% of the day's range) follows the common write-ups. The stop is the
# EP day's low. Read with data through each day only.
EP9M_VOL, EP9M_RVOL, EP9M_MIN_PX, EP9M_DCR, EP9M_LOOK = 9e6, 3.0, 3.0, 0.70, 5


def ep9m_panels(P: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Dates x names: the EP 9M signal, its strong-close subset, relative volume (vs the prior 50-day average) and the
    close's place in the day's range (0 = low, 1 = high)."""
    h, l, c, v = (P[k].astype(float) for k in ("high", "low", "close", "volume"))
    rvol = v / v.rolling(50, min_periods=20).mean().shift(1)
    rng = h - l
    dcr = ((c - l) / rng.where(rng > 0)).clip(0, 1)
    sig = (v >= EP9M_VOL) & (rvol >= EP9M_RVOL) & (c >= EP9M_MIN_PX) & (c > c.shift(1))
    sig = sig.fillna(False)
    return {"sig": sig, "strong": sig & (dcr >= EP9M_DCR), "rvol": rvol, "dcr": dcr}


def ep9m_last(P: Dict[str, pd.DataFrame], look: int = 20) -> pd.DataFrame:
    """Per name, the most recent EP 9M within `look` sessions (NaN if none): sessions ago, volume (millions), relative
    volume, close in range, the EP day's high, low and midpoint, and the pivot for a delayed entry: the highest high from
    the EP day through the session before the last (so a break over it on the last bar reads as triggered)."""
    E = ep9m_panels({k: P[k].iloc[-(look + 60):] for k in ("high", "low", "close", "volume")})
    S = E["sig"].iloc[-(look + 1):].to_numpy()
    cols = P["close"].columns
    n = S.shape[0]
    has = S.any(axis=0)
    back = np.argmax(S[::-1], axis=0)                              # 0 = the last bar
    row = n - 1 - back
    take = lambda df: df.iloc[-(look + 1):].to_numpy(float)[row, np.arange(len(cols))]
    H = P["high"].iloc[-(look + 1):].to_numpy(float)
    hi_since = np.array([np.nanmax(H[row[j]:n - 1, j]) if has[j] and row[j] < n - 1 else np.nan
                         for j in range(len(cols))])
    hi, lo = take(P["high"]), take(P["low"])
    out = pd.DataFrame({"ep9_age": back.astype(float), "ep9_vol_m": take(P["volume"]) / 1e6, "ep9_rvol": take(E["rvol"]),
                        "ep9_dcr": take(E["dcr"]), "ep9_hi": hi, "ep9_lo": lo, "ep9_mid": (hi + lo) / 2,
                        "ep9_hi_since": hi_since}, index=cols)
    return out.where(pd.Series(has, index=cols), axis=0)


def build_screen(uni: pd.DataFrame, ab: Dict[str, Any], rs8: pd.DataFrame, stack: pd.DataFrame,
                 hits: pd.DataFrame, refuse: set, fm: Optional[pd.DataFrame] = None,
                 vc: Optional[pd.DataFrame] = None, tight_pct: float = 3.0) -> pd.DataFrame:
    base = uni.set_index("ticker")[["name", "industry", "theme"]]
    snap = ab["snap"][["composite", "raw"] + [f"cat_{c}" for c in CAT_ORDER]]
    m = screen_metrics(ab["P"])
    df = base.join(snap, how="inner").join(m, how="left")
    rs_cols = ["close", "peer_rs", "rs_excess", "rs_nh_252", "rs_nh_on_breakout", "rs_nh_weekly", "rs_nh_week_forming",
               "ext_8w", "ext_8w_sma", "ext_10", "ext_20", "ext_50", "in_8w_pocket", "chartmaster_pullback",
               "near_10_20_50", "boxtrader_trigger", "hv1_15d", "ud50", "adr20", "sma10_gt_20", "overhead_200", "e8_rising"]
    if rs8 is not None and len(rs8):
        df = df.join(rs8[[c for c in rs_cols if c in rs8.columns]], how="left")
    if stack is not None and len(stack):
        df = df.join(stack.set_index("ticker")[["status", "cluster", "age", "ttt", "garp", "dip", "hv20"]], how="left")
    hp = pick_hits(hits, 21, 0.03, "UP")
    if not hp.empty:
        df = df.join(hp[["p_hit", "p_term"]].rename(columns={"p_hit": "p_touch_3_21", "p_term": "p_close_3_21"}), how="left")
    if fm is not None and len(fm):
        df = df.join(fm[[c for c in ("beta", "idio_vol", "resid_mom", "resid_mom_pct") if c in fm.columns]], how="left")
    if vc is not None and len(vc):
        df = df.join(vc[["obv_slope", "cmf20"]], how="left")
    try:
        df = df.join(tl_metrics(ab["P"], tight_pct), how="left")
        df["group_lp"] = tl_group_confirmation(df)
    except Exception:
        pass
    try:                                               # Stockbee's EP 9 million: sessions since the last one (20 max)
        df["ep9_age"] = ep9m_last(ab["P"], 20)["ep9_age"].reindex(df.index)
    except Exception:
        pass
    try:                                               # estimated round-trip spread in bp, Abdi-Ranaldo on the last 21 sessions
        sp = spread_panel(ab["P"], "ar")
        df["spread_bp"] = (sp.ffill().iloc[-1] * 1e4).reindex(df.index) if len(sp) else np.nan
    except Exception:
        pass
    df["refuse"] = df.index.isin(refuse)
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  TRADERLION SETUPS
#  LaunchPad (Ross Haber, TraderLion): the key moving averages converge to the
#    upside in a tight bunch beneath price. Six averages: 10, 21, 50, 200-day SMA
#    plus 23 and 65-day EMA. Tight relative to the stock's own history, beneath
#    price and turning up, early in the cycle, on an orderly stock, with other
#    high-RS names in the group doing the same. Stop: the pivot low or a close
#    below the average the stock respects; more than ~3% away = no entry yet.
#  Short pad: the 10-day SMA, 21-day SMA and 23 EMA alone (Haber says it counts).
#  Deepvue rule: close within 1-3% of the 21-day SMA, 50-day SMA and 65-day EMA,
#    with those averages rising and aligned 21 > 50 > 65.
#  Power of 3: close moves from below the 10, 21 and 50-day SMAs to above all
#    three in one session, on rising volume, with the 50-day not falling.
#  HVE: highest volume in the loaded history (about 5 years on Massive Starter).
# ═══════════════════════════════════════════════════════════════════════════

TL_KINDS = {"full": "Full pad (six averages)", "short": "Short pad (10/21/23)", "deepvue": "Deepvue 1-3% rule",
            "power3": "Power of 3"}


def tl_panels(P: Dict[str, pd.DataFrame], tight_pct: float = 3.0, spread_q: float = 0.35,
              spread_cap: float = 0.08) -> Dict[str, pd.DataFrame]:
    c, v = P["close"], P["volume"]
    s10, s21, s50, s200 = (c.rolling(n, min_periods=n).mean() for n in (10, 21, 50, 200))
    e23, e65 = (c.ewm(span=n, adjust=False, min_periods=n).mean() for n in (23, 65))
    six = [s10, s21, s50, s200, e23, e65]
    hi6 = pd.concat(six).groupby(level=0).max().reindex(c.index)
    lo6 = pd.concat(six).groupby(level=0).min().reindex(c.index)
    spread6 = (hi6 - lo6) / c
    q6 = spread6.rolling(252, min_periods=120).quantile(spread_q)
    up = lambda s, k=5: s > s.shift(k)
    full = ((c > hi6) & up(s10) & up(s21) & up(e23) & up(s50) & (spread6 <= q6) & (spread6 <= spread_cap)
            & s200.notna() & e65.notna())
    hi3 = pd.concat([s10, s21, e23]).groupby(level=0).max().reindex(c.index)
    lo3 = pd.concat([s10, s21, e23]).groupby(level=0).min().reindex(c.index)
    spread3 = (hi3 - lo3) / c
    q3 = spread3.rolling(252, min_periods=120).quantile(spread_q)
    short = (c > hi3) & up(s10) & up(s21) & up(e23) & (spread3 <= q3) & (spread3 <= spread_cap / 2) & (c > s50)
    tp = tight_pct / 100.0
    near = ((c / s21 - 1).abs() <= tp) & ((c / s50 - 1).abs() <= tp) & ((c / e65 - 1).abs() <= tp)
    deepvue = near & (s21 > s50) & (s50 > e65) & up(s21) & up(s50) & up(e65)
    lo_p3 = pd.concat([s10, s21, s50]).groupby(level=0).min().reindex(c.index)
    hi_p3 = pd.concat([s10, s21, s50]).groupby(level=0).max().reindex(c.index)
    vavg = v.rolling(50, min_periods=20).mean().shift(1)
    power3 = (c.shift(1) < lo_p3.shift(1)) & (c > hi_p3) & (v > vavg) & (s50 >= s50.shift(10) * 0.99)
    hve = (v >= v.cummax()) & (v.notna()) & (v.expanding().count() >= 500)
    ref = pd.concat([s10, s21, e23]).groupby(level=0).min().reindex(c.index)
    return {"full": full.fillna(False), "short": short.fillna(False), "deepvue": deepvue.fillna(False),
            "power3": power3.fillna(False), "hve": hve.fillna(False), "spread6": spread6, "spread3": spread3,
            "risk_pct": (c / ref - 1) * 100, "late": (c / c.rolling(252, min_periods=120).min() - 1) > 1.0,
            "r200": up(s200, 20), "mas": {"SMA10": s10, "SMA21": s21, "SMA50": s50, "SMA200": s200, "EMA23": e23, "EMA65": e65}}


def _age(sig: pd.DataFrame) -> pd.Series:
    """Sessions since the signal last fired (0 = today); NaN if not in the last 60."""
    tail = sig.iloc[-60:]
    rev = tail.iloc[::-1].to_numpy()
    out = np.full(rev.shape[1], np.nan)
    for j in range(rev.shape[1]):
        idx = np.flatnonzero(rev[:, j])
        if idx.size:
            out[j] = idx[0]
    return pd.Series(out, index=sig.columns)


def tl_metrics(P: Dict[str, pd.DataFrame], tight_pct: float = 3.0) -> pd.DataFrame:
    T = tl_panels(P, tight_pct)
    out = pd.DataFrame(index=P["close"].columns)
    for k in ("full", "short", "deepvue", "power3", "hve"):
        out[f"tl_{k}_age"] = _age(T[k])
    out["lp_now"] = T["full"].iloc[-1] | T["short"].iloc[-1] | T["deepvue"].iloc[-1]
    out["lp_type"] = np.where(T["full"].iloc[-1], "full", np.where(T["short"].iloc[-1], "short",
                              np.where(T["deepvue"].iloc[-1], "deepvue", "")))
    out["lp_spread6"] = T["spread6"].iloc[-1] * 100
    sp = T["spread6"].iloc[-252:]
    out["lp_spread_pct"] = (sp <= sp.iloc[-1]).mean()
    out["risk_to_pad"] = T["risk_pct"].iloc[-1]
    out["late_cycle"] = T["late"].iloc[-1].astype(bool)
    out["sma200_rising"] = T["r200"].iloc[-1].astype(bool)
    return out


def tl_group_confirmation(df: pd.DataFrame, top_n: int = 10, recent: int = 5) -> pd.Series:
    """Haber step 3: among the top ten RS names in each industry (theme if the industry
    is too small), how many show a LaunchPad within `recent` sessions."""
    rank_col = "peer_rs" if "peer_rs" in df and df["peer_rs"].notna().any() else "composite"
    has = pd.Series(False, index=df.index)
    for k in ("full", "short", "deepvue"):
        col = f"tl_{k}_age"
        if col in df:
            has |= df[col].fillna(999) <= recent
    out = pd.Series(np.nan, index=df.index)
    grp = df["industry"].where(df.groupby("industry")["industry"].transform("size") >= 3, df["theme"])
    for g, idx in df.groupby(grp).groups.items():
        top = df.loc[idx, rank_col].sort_values(ascending=False).index[:top_n]
        out.loc[idx] = int(has.loc[top].sum())
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  BARCHART COLUMNS AND THE SHARES-OR-OPTIONS CALL
#  The weekly universe comes from Barchart Premier screeners. If the CSV export
#  uses a custom view with options columns (Implied Volatility, IV Rank, IV
#  Percentile, IV/HV, options volume, Put/Call, Earnings Date, Weighted Alpha),
#  those columns ride along with each ticker and drive the vehicle call below
#  with no extra API calls. Every column is optional.
#
#  Vehicle rules (Sinclair & Mack: edge first, then the structure that expresses
#  it; stocks forgive timing, options pay only when timing is right):
#    no setup and weak rank           -> WATCH
#    wide and loose (ADR above limit) -> OPTIONS defined risk, or PASS if no liquid options
#    earnings inside the horizon      -> WAIT for the print (or a deliberate event trade)
#    timing setup + liquid options    -> call debit spread (vol cheap/fair),
#                                        put credit spread (vol rich), long call (cheap + strong trend)
#    durable leader                   -> SHARES (hold); + a call spread satellite when vol is cheap
#    timing setup, no liquid options  -> SHARES (swing)
# ═══════════════════════════════════════════════════════════════════════════

BC_FIELDS = {
    "bc_iv": ("implied_volatility", "imp_vol", "iv", "implied_vol"),
    "bc_iv_rank": ("iv_rank",),
    "bc_iv_pctl": ("iv_percentile", "iv_pctl", "iv_percentile_rank"),
    "bc_iv_hv": ("iv/hv", "iv_hv", "ivhv", "iv/hv_ratio"),
    "bc_hv": ("20_day_historic_volatility", "30_day_historic_volatility", "historic_volatility", "hist_vol", "hv"),
    "bc_opt_vol": ("total_options_volume", "options_volume", "opt_volume", "total_volume_options", "option_volume",
                   "total_call_volume", "call_volume"),
    "bc_pc": ("put/call_vol_ratio", "put/call_ratio", "put/call_volume_ratio", "p/c_ratio", "put_call_ratio"),
    "bc_earn": ("next_earnings_date", "earnings_date", "next_earnings"),
    "bc_wa": ("weighted_alpha", "wtd_alpha"),
}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.replace("%", "").str.replace("+", "")
                         .str.strip().replace({"": None, "N/A": None, "unch": "0"}), errors="coerce")


def parse_barchart_columns(df: pd.DataFrame, cols: Dict[str, str]) -> pd.DataFrame:
    """Barchart custom-view columns -> bc_* fields (vol and ranks as fractions)."""
    out = pd.DataFrame(index=df.index)
    for key, names in BC_FIELDS.items():
        src = next((cols[n] for n in names if n in cols), None)
        if src is None:
            continue
        if key == "bc_earn":
            out[key] = pd.to_datetime(df[src], errors="coerce", format="mixed")
            continue
        v = _num(df[src])
        if key in ("bc_iv", "bc_iv_rank", "bc_iv_pctl", "bc_hv") and v.dropna().gt(1.5).mean() > 0.5:
            v = v / 100.0
        out[key] = v
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  CMT LAYER: market breadth, volatility & sentiment, rotation, intermarket
# ═══════════════════════════════════════════════════════════════════════════

CACHE_DIR = HERE / "data" / "cache"
GROUPED_DIR = HERE / "data" / "grouped"
VOL_HISTORY = HERE / "data" / "vol_history.csv"
SECTOR_ETFS = ["XLK", "XLV", "XLF", "XLY", "XLC", "XLI", "XLP", "XLE", "XLU", "XLB", "XLRE"]
CROSS_ETFS = {"SMH": "Semis", "MTUM": "Momentum", "QQQ": "Growth / QQQ", "UUP": "Dollar", "QUAL": "Quality",
              "VLUE": "Value", "USMV": "Min vol", "HYG": "Credit", "IWM": "Size / IWM", "TLT": "Duration", "GLD": "Gold"}
INTERMARKET = [
    ("Copper / gold", "CPER", "GLD", "Growth vs fear. Rising = reflation and risk appetite."),
    ("Discretionary / staples", "XLY", "XLP", "Consumer risk appetite. Rising = offense over defense."),
    ("High yield / Treasuries", "HYG", "IEF", "Credit appetite. Falling = credit leading equities lower."),
    ("High beta / low vol", "SPHB", "SPLV", "Speculative appetite inside equities."),
    ("Small / large", "IWM", "SPY", "Breadth of the rally by size."),
    ("Equal / cap weight", "RSP", "SPY", "Participation: rising = broad, falling = narrow leadership."),
    ("Semis / market", "SMH", "SPY", "Cycle leadership; semis tend to lead turns."),
    ("Financials / utilities", "XLF", "XLU", "Rate-cycle and risk appetite read."),
]
CMT_EXTRA = sorted(set(SECTOR_ETFS + list(CROSS_ETFS) + [a for _, a, b, _ in INTERMARKET] + [b for _, a, b, _ in INTERMARKET]))


def disk_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def massive_get_all(path: str, params: Dict[str, Any], key: str, max_pages: int = 20) -> List[dict]:
    """GET a Massive list endpoint and follow next_url. Returns every result row."""
    last_err: Optional[Exception] = None
    for base in MASSIVE_BASES:
        out: List[dict] = []
        try:
            js = http_json(f"{base}{path}", {**params, "apiKey": key})
            pages = 0
            while js:
                res = js.get("results")
                if isinstance(res, dict):
                    out.append(res)
                elif isinstance(res, list):
                    out.extend(res)
                nxt = js.get("next_url")
                pages += 1
                if not nxt or pages >= max_pages:
                    break
                js = http_json(nxt + ("&" if "?" in nxt else "?") + f"apiKey={key}")
            return out
        except PlanError as e:
            last_err = e
            continue
    if last_err:
        raise last_err
    return []


# ---- market breadth (grouped daily bars, every US ticker) -------------------

def _session_days(n: int, end: date) -> List[date]:
    days, d = [], end
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    return sorted(days)


def common_stock_reference(key: str) -> pd.DataFrame:
    """Active US common stocks (type CS) from /v3/reference/tickers with name/mcap; cached a week."""
    path = CACHE_DIR / "cs_tickers.json"
    cached = disk_json(path, {}) or {}
    if (cached.get("date") and (date.today() - date.fromisoformat(cached["date"])).days < 7
            and (cached.get("rows") or cached.get("tickers"))):
        if cached.get("rows"):
            return pd.DataFrame(cached["rows"])
        return pd.DataFrame({"ticker": cached["tickers"], "name": cached["tickers"], "market_cap": np.nan})
    rows = massive_get_all("/v3/reference/tickers", {"market": "stocks", "type": "CS", "active": "true", "limit": 1000},
                           key, max_pages=20)
    keep = []
    for r in rows:
        t = str(r.get("ticker") or "").upper()
        if not re.fullmatch(r"[A-Z]{1,5}", t or ""):
            continue
        keep.append({"ticker": t, "name": str(r.get("name") or t),
                     "market_cap": r.get("market_cap")})
    if keep:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, {"date": date.today().isoformat(),
                                 "tickers": sorted({x["ticker"] for x in keep}),
                                 "rows": keep})
    return pd.DataFrame(keep) if keep else pd.DataFrame(columns=["ticker", "name", "market_cap"])


def common_stock_set(key: str) -> set:
    """Active US common-stock tickers (type CS); thin wrapper over common_stock_reference."""
    ref = common_stock_reference(key)
    return set(ref["ticker"]) if len(ref) and "ticker" in ref.columns else set()


# ---- Massive daily universe (parquet) + leveraged ETFs -------------------------
# Spec (Nov 12): daily Massive rebuild → data/universe.parquet; 30-min refresh = bars
# for that list only; US common stock with Luk-ish filters; include all leveraged ETFs.
UNI_FILE = HERE / "data" / "universe.parquet"
UNI_FILE_FALLBACK = HERE / "data" / "universe.csv.gz"
UNI_DEFAULTS = {                       # Luk Premarket spirit, loosened for membership (not the gap screener)
    "px_min": 5.0,                     # $ price floor
    "adv_shares": 200_000.0,           # 20-session average volume (shares); Luk Premarket uses 500K
    "adv_dollar_m": 5.0,               # 20-session average dollar volume ($M); Luk Premarket pxvol is $50M/day
    "adr_min": 2.0,                    # 20-session ADR% (mean high/low - 1); Luk vol1w default 3.5%
    "mcap_min_m": 100.0,               # $M when market_cap is known; unknowns kept if ADV/ADR/price pass
    "lookback": 40,                    # grouped sessions for ADV/ADR
    "include_lev_etf": True,
}
# Name/description patterns for leveraged & inverse daily ETFs/ETNs Massive lists as type ETF/ETN.
LEV_ETF_NAME_RE = re.compile(
    r"(ultra\s*pro|ultrapro|ultra\s*short|ultrashort|direxion\s+daily|proshares\s+ultra|"
    r"proshares\s+short|2[\s\-]?x\b|3[\s\-]?x\b|-2x\b|-3x\b|leveraged|inverse\s+(?:daily|2|3)|"
    r"bull\s+[23]x|bear\s+[23]x|daily\s+(?:bull|bear|target)|target\s+[23]x)",
    re.I,
)


def uni_filter_params(ss=None) -> Dict[str, Any]:
    """Sidebar / session overrides over UNI_DEFAULTS."""
    ss = ss if ss is not None else st.session_state
    out = dict(UNI_DEFAULTS)
    for k, d in UNI_DEFAULTS.items():
        sk = f"uni_f_{k}"
        if sk in ss:
            out[k] = ss[sk]
        elif k in ss:
            out[k] = ss[k]
    return out


def leveraged_etf_reference(key: str) -> pd.DataFrame:
    """Active ETF + ETN rows from /v3/reference/tickers whose name looks leveraged/inverse daily.
    Detection: Massive `type` in {ETF, ETN} plus LEV_ETF_NAME_RE on name (and ticker as fallback).
    Cached one day in data/cache/lev_etfs.json."""
    path = CACHE_DIR / "lev_etfs.json"
    cached = disk_json(path, {}) or {}
    if cached.get("date") == date.today().isoformat() and cached.get("rows"):
        return pd.DataFrame(cached["rows"])
    rows: List[dict] = []
    for typ in ("ETF", "ETN"):
        try:
            rows.extend(massive_get_all("/v3/reference/tickers",
                                        {"market": "stocks", "type": typ, "active": "true", "limit": 1000},
                                        key, max_pages=30))
        except Exception:
            continue
    keep = []
    for r in rows:
        t = str(r.get("ticker") or "").upper()
        name = str(r.get("name") or r.get("description") or "")
        if not re.fullmatch(r"[A-Z]{1,5}", t or ""):
            continue
        if LEV_ETF_NAME_RE.search(name) or LEV_ETF_NAME_RE.search(t):
            keep.append({"ticker": t, "name": name, "type": str(r.get("type") or "ETF"),
                         "exchange": str(r.get("primary_exchange") or ""),
                         "market_cap": r.get("market_cap")})
    if keep:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, {"date": date.today().isoformat(), "rows": keep})
    return pd.DataFrame(keep) if keep else pd.DataFrame(columns=["ticker", "name", "type", "exchange", "market_cap"])


def _uni_metrics(P: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-ticker last, ADV shares, dollar ADV ($), ADR% from a close/high/low/volume panel."""
    C, H, L, V = P["close"].astype(float), P["high"].astype(float), P["low"].astype(float), P["volume"].astype(float)
    last = C.iloc[-1]
    adv = V.iloc[-20:].mean() if len(V) >= 5 else V.mean()
    dollar = (C.iloc[-20:] * V.iloc[-20:]).mean() if len(C) >= 5 else (last * adv)
    with np.errstate(invalid="ignore", divide="ignore"):
        adr = ((H / L) - 1.0).iloc[-20:].mean() * 100.0 if len(H) >= 5 else ((H / L) - 1.0).mean() * 100.0
    return pd.DataFrame({"last": last, "avg_vol": adv, "adv_dollar": dollar, "adr20": adr}).dropna(subset=["last"])


def build_massive_universe(key: str, prm: Optional[Dict[str, Any]] = None, progress=None) -> pd.DataFrame:
    """Daily Massive universe: Luk-ish filtered US common stocks + all leveraged ETFs. Uses grouped daily bars."""
    prm = {**UNI_DEFAULTS, **(prm or {})}
    asof = last_completed_session()
    if progress is not None:
        progress.progress(0.05, text="Reference: common stocks")
    try:
        cs_ref = common_stock_reference(key)
    except Exception as e:
        raise RuntimeError(f"common stock reference failed: {type(e).__name__}: {e}") from e
    cs = set(cs_ref["ticker"]) if len(cs_ref) else set()
    cs_meta = (cs_ref.drop_duplicates("ticker").set_index("ticker")
               if len(cs_ref) and "ticker" in cs_ref.columns else pd.DataFrame())
    lev = pd.DataFrame()
    if prm.get("include_lev_etf", True):
        if progress is not None:
            progress.progress(0.15, text="Reference: leveraged ETFs")
        try:
            lev = leveraged_etf_reference(key)
        except Exception:
            lev = pd.DataFrame()
    only = set(cs) | set(lev["ticker"]) if len(lev) else set(cs)
    if progress is not None:
        progress.progress(0.25, text="Grouped daily bars for filters")
    P = grouped_panel(int(prm.get("lookback", 40)), key, only=only or None, min_price=1.0, progress=progress, fetch=True)
    if P is None or "close" not in P:
        raise RuntimeError("grouped daily bars unavailable — cannot build universe filters")
    M = _uni_metrics(P)
    # ---- CS filter (Luk Premarket spirit — membership floors, not the gap screener)
    cs_m = M.reindex(sorted(cs)).dropna(subset=["last"])
    ok = (cs_m["last"] >= float(prm["px_min"])) & (cs_m["avg_vol"].fillna(0) >= float(prm["adv_shares"]))
    ok &= cs_m["adv_dollar"].fillna(0) >= float(prm["adv_dollar_m"]) * 1e6
    ok &= cs_m["adr20"].fillna(0) >= float(prm["adr_min"])
    cs_ok = cs_m[ok].copy()
    cs_out = cs_ok.rename_axis("ticker").reset_index()
    cs_out["kind"] = "CS"
    if len(cs_meta):
        cs_out["name"] = cs_out["ticker"].map(lambda t: str(cs_meta.at[t, "name"]) if t in cs_meta.index else t)
        cs_out["mcap"] = cs_out["ticker"].map(
            lambda t: _n(cs_meta.at[t, "market_cap"], np.nan) if t in cs_meta.index else np.nan)
    else:
        cs_out["name"] = cs_out["ticker"].astype(str)
        cs_out["mcap"] = np.nan
    cs_out["industry"] = ""
    cs_out["theme"] = ""
    # soft mcap on CS: drop only when market_cap is known and under floor
    mcap_floor = float(prm["mcap_min_m"]) * 1e6
    if mcap_floor > 0:
        known = cs_out["mcap"].notna()
        cs_out = cs_out.loc[~(known & (cs_out["mcap"] < mcap_floor))].copy()
    # ---- leveraged ETFs: keep all with a print (price >= $1), no Luk ADV/ADR gate
    etf_rows = []
    if len(lev):
        for _, r in lev.iterrows():
            t = str(r["ticker"])
            if t not in M.index:
                continue
            last = _n(M.at[t, "last"], np.nan)
            if not (np.isfinite(last) and last >= 1.0):
                continue
            etf_rows.append({"ticker": t, "name": str(r.get("name") or t), "kind": "LEV_ETF",
                             "last": float(last), "avg_vol": _n(M.at[t, "avg_vol"], np.nan),
                             "adv_dollar": _n(M.at[t, "adv_dollar"], np.nan),
                             "adr20": _n(M.at[t, "adr20"], np.nan),
                             "mcap": _n(r.get("market_cap"), np.nan),
                             "industry": "", "theme": "Leveraged_ETF"})
    parts = [cs_out]
    if etf_rows:
        parts.append(pd.DataFrame(etf_rows))
    uni = pd.concat(parts, ignore_index=True, sort=False)
    uni["asof"] = str(asof)
    uni["source"] = "massive"
    uni = uni.drop_duplicates("ticker").sort_values(["kind", "ticker"]).reset_index(drop=True)
    keep = ["ticker", "name", "industry", "theme", "last", "mcap", "avg_vol", "adv_dollar", "adr20", "kind", "asof", "source"]
    for c in keep:
        if c not in uni:
            uni[c] = np.nan if c in ("last", "mcap", "avg_vol", "adv_dollar", "adr20") else ""
    if progress is not None:
        progress.progress(1.0, text=f"Universe {len(uni)} names")
    return uni[keep]


def save_universe_parquet(uni: pd.DataFrame) -> Path:
    """Atomic write to data/universe.parquet (CSV.gz fallback without pyarrow)."""
    HERE.joinpath("data").mkdir(parents=True, exist_ok=True)
    try:
        tmp = UNI_FILE.with_suffix(".parquet.tmp")
        uni.to_parquet(tmp, index=False)
        os.replace(tmp, UNI_FILE)
        return UNI_FILE
    except Exception:
        tmp = UNI_FILE_FALLBACK.with_suffix(".tmp")
        uni.to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, UNI_FILE_FALLBACK)
        return UNI_FILE_FALLBACK


def load_universe_parquet() -> Optional[pd.DataFrame]:
    for path in (UNI_FILE, UNI_FILE_FALLBACK):
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
            if "ticker" in df.columns and len(df):
                df["ticker"] = df["ticker"].map(_clean_ticker)
                return df.dropna(subset=["ticker"]).drop_duplicates("ticker").reset_index(drop=True)
        except Exception:
            continue
    return None


def universe_asof(uni: Optional[pd.DataFrame]) -> Optional[date]:
    if uni is None or not len(uni) or "asof" not in uni.columns:
        return None
    try:
        return pd.Timestamp(uni["asof"].iloc[0]).date()
    except Exception:
        return None


def universe_is_stale(uni: Optional[pd.DataFrame]) -> bool:
    """Missing or built on a prior completed session day."""
    a = universe_asof(uni)
    return a is None or a < last_completed_session()


def overlay_universe_csv(uni: pd.DataFrame, raw: Optional[bytes], name: str = "overlay.csv") -> pd.DataFrame:
    """Optional CSV watchlist/highlight overlay: adds missing tickers and marks `overlay=True`."""
    if not raw:
        uni = uni.copy()
        uni["overlay"] = False
        return uni
    try:
        extra = read_universe(raw, name)
    except Exception:
        uni = uni.copy()
        uni["overlay"] = False
        return uni
    uni = uni.copy()
    uni["overlay"] = False
    if not len(extra):
        return uni
    have = set(uni["ticker"])
    add = extra[~extra["ticker"].isin(have)].copy()
    if len(add):
        add["kind"] = add.get("kind", "WATCH")
        add["kind"] = add["kind"].fillna("WATCH")
        add["overlay"] = True
        add["asof"] = uni["asof"].iloc[0] if "asof" in uni.columns and len(uni) else str(last_completed_session())
        add["source"] = "csv_overlay"
        for c in uni.columns:
            if c not in add:
                add[c] = np.nan if c in ("last", "mcap", "avg_vol", "adv_dollar", "adr20") else ""
        uni = pd.concat([uni, add[uni.columns]], ignore_index=True)
    # mark overlaps as overlay highlights too
    uni.loc[uni["ticker"].isin(set(extra["ticker"])), "overlay"] = True
    return uni.drop_duplicates("ticker").reset_index(drop=True)


def universe_highlights(ss=None) -> set:
    """Tickers the dashboard already pulled into Brief / Luk / War Room / Flow this session."""
    ss = ss if ss is not None else st.session_state
    out: set = set()
    for pack_key in ("brief_top", "wr_luk_top"):
        pack = ss.get(pack_key) or {}
        for r in pack.get("rows") or []:
            t = str(r.get("ticker") or "").upper()
            if t:
                out.add(t)
    pick = ss.get("today_pick")
    if pick:
        out.add(str(pick).upper())
    for t in ss.get("flow_names") or []:
        out.add(str(t).upper())
    flow = ss.get("flow") or {}
    for t in flow.get("names") or flow.get("tickers") or []:
        out.add(str(t).upper())
    return out


def ensure_massive_universe(key: str, prm: Dict[str, Any], force: bool = False, progress=None
                            ) -> Tuple[pd.DataFrame, str]:
    """Load parquet or rebuild when missing/stale/forced. Returns (uni, status message)."""
    cur = load_universe_parquet()
    if not force and cur is not None and not universe_is_stale(cur):
        return cur, f"loaded {UNI_FILE.name if UNI_FILE.exists() else UNI_FILE_FALLBACK.name} (asof {universe_asof(cur)})"
    uni = build_massive_universe(key, prm, progress=progress)
    path = save_universe_parquet(uni)
    return uni, f"rebuilt {path.name}: {int((uni['kind']=='CS').sum())} CS + {int((uni['kind']=='LEV_ETF').sum())} lev ETF (asof {universe_asof(uni)})"


def grouped_day(d: date, key: str) -> pd.DataFrame:
    """One session of grouped daily bars, cached on disk (today is never cached)."""
    GROUPED_DIR.mkdir(parents=True, exist_ok=True)
    f = GROUPED_DIR / f"{d.isoformat()}.csv.gz"
    if f.exists():
        try:
            return pd.read_csv(f)
        except Exception:
            pass
    rows = massive_get_all(f"/v2/aggs/grouped/locale/us/market/stocks/{d.isoformat()}", {"adjusted": "true"}, key,
                           max_pages=1)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.rename(columns={"T": "ticker", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "vw": "vwap"})
        df = df[[c for c in ("ticker", "open", "high", "low", "close", "volume", "vwap") if c in df.columns]]
    else:
        df = pd.DataFrame(columns=["ticker", "open", "high", "low", "close", "volume", "vwap"])
    if d < date.today():
        tmp = f.with_suffix(".tmp")
        df.to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, f)
    return df


def grouped_panel(n_sessions: int, key: str, only: Optional[set] = None, min_price: float = 2.0,
                  progress=None, fetch: bool = True) -> Optional[Dict[str, pd.DataFrame]]:
    """close / high / low / volume panels (dates x tickers) from grouped bars.
    fetch=False uses only what is already on disk (no API calls)."""
    end = last_completed_session()
    days = _session_days(int(n_sessions * 1.05) + 10, end)
    frames = {}
    todo = [d for d in days if fetch or (GROUPED_DIR / f"{d.isoformat()}.csv.gz").exists()]
    if not todo:
        return None
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(grouped_day, d, key): d for d in todo}
        for i, f in enumerate(as_completed(futs), 1):
            d = futs[f]
            try:
                df = f.result()
            except Exception:
                df = pd.DataFrame()
            if len(df):
                frames[d] = df
            if progress is not None and i % 10 == 0:
                progress.progress(i / len(todo), text=f"Grouped bars {i}/{len(todo)}")
    if len(frames) < 30:
        return None
    long = pd.concat([f.assign(date=pd.Timestamp(d)) for d, f in frames.items()], ignore_index=True)
    if only:
        long = long[long["ticker"].isin(only)]
    long = long[long["close"] >= min_price]
    out = {}
    for col in ("open", "close", "high", "low", "volume"):
        if col in long:
            out[col] = long.pivot_table(index="date", columns="ticker", values=col, aggfunc="last").sort_index().tail(n_sessions)
    return out


def breadth_read(b: pd.DataFrame, spy: Optional[pd.Series]) -> Dict[str, Any]:
    last = b.iloc[-1]
    state = "NA"
    why = ""
    if spy is not None and len(spy.dropna()) > 6 and len(b) > 6:
        s5 = float(spy.reindex(b.index).ffill().iloc[-1] / spy.reindex(b.index).ffill().iloc[-6] - 1)
        p5 = float(b["pct_above_20"].iloc[-1] - b["pct_above_20"].iloc[-6])
        prev = (float(spy.reindex(b.index).ffill().iloc[-2] / spy.reindex(b.index).ffill().iloc[-7] - 1),
                float(b["pct_above_20"].iloc[-2] - b["pct_above_20"].iloc[-7]))
        agree_now, agree_prev = np.sign(s5) == np.sign(p5), np.sign(prev[0]) == np.sign(prev[1])
        state = "CONFIRM" if agree_now or agree_prev else "DIVERGE"
        why = (f"SPY {'rose' if s5 > 0 else 'fell'} {abs(s5) * 100:.1f}% over 5 sessions while 20-day participation "
               f"{'rose' if p5 > 0 else 'fell'} {abs(p5) * 100:.0f} points. Two-session stick.")
    thrusts = b.index[b["zweig_thrust"].fillna(False)]
    return {"state": state, "why": why, "last": last,
            "last_thrust": thrusts[-1].date().isoformat() if len(thrusts) else None,
            "mcclellan_side": "positive" if _n(last.get("mcclellan")) > 0 else "negative"}


# ---- volatility & sentiment from index option chains -----------------------

def chain_vol_read(sym: str, contracts: List[dict], spot: float, hv20: float) -> Optional[Dict[str, Any]]:
    cons = [c for c in contracts if c and c["iv"] and c["strike"] and c["dte"] is not None and c["dte"] > 0]
    if not cons or not spot:
        return None
    by_exp: Dict[int, List[dict]] = {}
    for c in cons:
        by_exp.setdefault(c["dte"], []).append(c)
    atm = []
    for dte, legs in sorted(by_exp.items()):
        k = min({c["strike"] for c in legs}, key=lambda k: abs(k - spot))
        ivs = [c["iv"] for c in legs if c["strike"] == k]
        if ivs and abs(k - spot) / spot < 0.05:
            atm.append((dte, float(np.mean(ivs))))
    if not atm:
        return None

    def interp(target):
        xs = [d for d, _ in atm]
        if target <= xs[0]:
            return atm[0][1]
        if target >= xs[-1]:
            return atm[-1][1]
        for (d0, v0), (d1, v1) in zip(atm, atm[1:]):
            if d0 <= target <= d1:
                w0, w1 = v0 ** 2 * d0, v1 ** 2 * d1
                w = w0 + (w1 - w0) * (target - d0) / (d1 - d0)
                return math.sqrt(max(w, 0) / target)
        return atm[-1][1]

    iv30, iv90 = interp(30), interp(90)
    d30 = min(by_exp, key=lambda d: abs(d - 30))
    legs = by_exp[d30]
    puts = [c for c in legs if c["type"] == "put" and c["delta"] is not None]
    calls = [c for c in legs if c["type"] == "call" and c["delta"] is not None]
    skew = None
    if puts and calls:
        p25 = min(puts, key=lambda c: abs(c["delta"] + 0.25))
        c25 = min(calls, key=lambda c: abs(c["delta"] - 0.25))
        skew = p25["iv"] - c25["iv"]
    near = [c for c in cons if c["dte"] <= 45]
    pv = sum(c["volume"] or 0 for c in near if c["type"] == "put")
    cv = sum(c["volume"] or 0 for c in near if c["type"] == "call")
    po = sum(c["oi"] or 0 for c in near if c["type"] == "put")
    co = sum(c["oi"] or 0 for c in near if c["type"] == "call")
    front = atm[0]
    return {"sym": sym, "spot": spot, "iv30": iv30, "iv90": iv90, "term": iv30 / iv90 if iv90 else None,
            "skew25": skew, "pc_vol": pv / cv if cv else None, "pc_oi": po / co if co else None,
            "hv20": hv20, "vrp": iv30 - hv20 if hv20 else None, "front_dte": front[0], "front_iv": front[1],
            "move30_pct": iv30 * math.sqrt(30 / 365), "move7_pct": interp(7) * math.sqrt(7 / 365),
            "atm_curve": pd.DataFrame(atm, columns=["dte", "atm_iv"])}


def vol_percentiles(sym: str, row: Dict[str, Any]) -> Dict[str, Any]:
    try:
        h = pd.read_csv(VOL_HISTORY)
        h = h[h["sym"] == sym]
    except Exception:
        h = pd.DataFrame()
    out = {"n_days": len(h)}
    for k in ("iv30", "term", "skew25", "pc_vol", "vrp"):
        if len(h) >= 20 and row.get(k) is not None:
            out[f"{k}_pct"] = float((h[k].dropna() <= row[k]).mean())
    return out


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
#  INTERMARKET (Market > Intermarket): John Murphy's three questions, answered with ETFs and tested on your setups.
#    1 · What is confirming the move? Index confirmation (the leaders at highs while small caps, transports and the
#        equal-weight index lag = narrow), after Murphy, Trading with Intermarket Analysis (Wiley 2013); the lab's
#        Dow Theory (dow_theory, Market > Narrative charts) as a daily state; and SentimenTrader's test of the
#        Industrials/Transports divergence on the loaded history. Murphy's relationship map stays on Narrative charts.
#    2 · Where is capital rotating? A trend board across asset classes and sectors after AQR's time-series momentum
#        (Moskowitz, Ooi & Pedersen 2012, JFE; Hurst, Ooi & Pedersen, "A Century of Evidence on Trend-Following") with
#        12-1 month momentum beside it (Asness, Moskowitz & Pedersen 2013, "Value and Momentum Everywhere"); and whether
#        the tape matches the growth/inflation quad (Hedgeye's quads; the published playbooks summarised by Fidenza;
#        Ilmanen, Maloney & Ross 2014 on assets across growth and inflation regimes).
#    3 · Where is risk building? Mechanical positioning: a trend-follower (CTA) proxy after Macrosynergy's replication
#        (16/32/52-week momentum over 90-day volatility, capped), and a 10% vol-control fund's equity weight (target /
#        the higher of 20- and 60-day realized vol, as in Acadian's 2015 note), with what each would sell on a shock.
#    4 · Does it matter for your setups? Each read is a Setup ledger split, and the breakout-type trades are read by state.
#  All causal: rolling windows only, each day from data up to that close.
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
IMK_TREND_LB = (80, 160, 252)               # ~16, 32 and 52 weeks, in sessions
IMK_VOL_LB = 90
IMK_ASSETS = [("US large caps", "SPY", "Stocks"), ("Nasdaq 100", "QQQ", "Stocks"), ("Small caps", "IWM", "Stocks"),
              ("Developed ex-US", "EFA", "Stocks"), ("Emerging markets", "EEM", "Stocks"),
              ("Long Treasuries", "TLT", "Bonds"), ("7-10y Treasuries", "IEF", "Bonds"), ("TIPS", "TIP", "Bonds"),
              ("High yield", "HYG", "Credit"), ("Investment grade", "LQD", "Credit"),
              ("US dollar", "UUP", "Currency"), ("Japanese yen", "FXY", "Currency"),
              ("Gold", "GLD", "Commodities"), ("Broad commodities", "DBC", "Commodities"), ("Crude oil", "USO", "Commodities"),
              ("Copper", "CPER", "Commodities")]
IMK_SECTORS = [("Technology", "XLK"), ("Semiconductors", "SMH"), ("Communication", "XLC"), ("Discretionary", "XLY"),
               ("Financials", "XLF"), ("Industrials", "XLI"), ("Materials", "XLB"), ("Energy", "XLE"), ("Health care", "XLV"),
               ("Staples", "XLP"), ("Utilities", "XLU"), ("Real estate", "XLRE")]
IMK_DEFENSIVE, IMK_CYCLICAL = ("XLP", "XLU", "XLV"), ("XLY", "XLK", "XLI", "XLF", "SMH")
IMK_LEADERS, IMK_LEGS = ("SPY", "QQQ"), ("IWM", "IYT", "RSP")
IMK_HI_LEAD, IMK_HI_LEG = 0.03, 0.08        # 'at the high' for a leader; 'healthy' for a breadth leg (and over its 200-day)
IMK_QUAD_PLAY = {   # what tends to lead and lag in each market-implied quad (Hedgeye's quads as published; Fidenza's table)
    "GOLDILOCKS": (("SPY", "QQQ", "HYG", "EEM", "GLD"), ("DBC", "USO", "UUP")),
    "REFLATION": (("SPY", "IWM", "DBC", "USO", "CPER", "EEM"), ("TLT", "IEF", "UUP")),
    "STAGFLATION SCARE": (("DBC", "USO", "UUP"), ("SPY", "QQQ", "IWM", "TLT")),
    "DEFLATION SCARE": (("TLT", "IEF", "UUP", "GLD", "XLP", "XLU", "XLV"), ("IWM", "QQQ", "DBC", "USO", "HYG", "EEM")),
}
IMK_QUAD_BAR = 0.30
IMK_VC_TARGET, IMK_VC_CAP = 0.10, 1.5
IMK_FLOW_ORDER = ["STACKED", "NORMAL", "LIGHT", "UNWINDING"]
IMK_QUADTAPE_ORDER = ["CONFIRMS", "MIXED", "CONTRADICTS"]
IMK_LEDGER_CAT = ["imk_confirm", "imk_dow", "imk_flow", "imk_quad_tape", "imk_def"]
IMK_LEDGER_NUM = ["imk_cta", "imk_vc", "imk_def_gap", "imk_quad_gap"]
IMK_SHOCKS = (-0.02, -0.03, -0.05)


def imk_trend(c: pd.Series, lbs: Sequence[int] = IMK_TREND_LB, vol_lb: int = IMK_VOL_LB) -> pd.Series:
    """Trend-follower signal in [-1, 1] (after Macrosynergy's CTA replication, in daily terms): for each lookback, the
    lookback's log return in units of its own volatility (the 90-day daily vol x sqrt(lookback)), capped at +-1, then
    the average over the lookbacks. +1 = every lookback in a strong uptrend: what a trend follower would hold fully long."""
    lc = np.log(c.astype(float).where(c > 0))
    r = lc.diff()
    vol = r.rolling(vol_lb, min_periods=vol_lb // 2).std()
    parts = []
    for L in lbs:
        with np.errstate(invalid="ignore", divide="ignore"):
            parts.append(((lc - lc.shift(L)) / (vol * math.sqrt(L))).clip(-1, 1))
    return pd.concat(parts, axis=1).mean(axis=1, skipna=False)


def imk_trend_shocked(c: pd.Series, shock: float, lbs: Sequence[int] = IMK_TREND_LB, vol_lb: int = IMK_VOL_LB) -> float:
    """The trend signal after one more session that closes `shock` (e.g. -0.03) from today's close: the trend
    followers' position after a down day of that size."""
    c2 = c.astype(float).dropna()
    if len(c2) < max(lbs) + 2:
        return np.nan
    c2 = pd.concat([c2, pd.Series([c2.iloc[-1] * (1 + shock)], index=[c2.index[-1] + pd.Timedelta(days=1)])])
    return float(imk_trend(c2, lbs, vol_lb).iloc[-1])


def imk_volctl(c: pd.Series, target: float = IMK_VC_TARGET, cap: float = IMK_VC_CAP) -> pd.Series:
    """A vol-control fund's equity weight: target vol over the higher of 20- and 60-day realized vol (log returns,
    annualised by 252), capped (Acadian 2015). Falls when realized vol rises, which is when it sells."""
    r = np.log(c.astype(float)).diff()
    rv = pd.concat([r.rolling(20, min_periods=15).std(), r.rolling(60, min_periods=40).std()], axis=1).max(axis=1) * math.sqrt(252)
    return (target / rv.where(rv > 0)).clip(upper=cap)


def imk_volctl_shocked(c: pd.Series, shock: float) -> float:
    c2 = c.astype(float).dropna()
    c2 = pd.concat([c2, pd.Series([c2.iloc[-1] * (1 + shock)], index=[c2.index[-1] + pd.Timedelta(days=1)])])
    return float(imk_volctl(c2).iloc[-1])


def imk_frame(closes: pd.DataFrame, quad: Optional[pd.Series] = None) -> pd.DataFrame:
    """The daily intermarket reads, each from data up to that close."""
    c = closes.astype(float)
    f = pd.DataFrame(index=c.index)
    hi = c.rolling(252, min_periods=200).max()
    s200 = c.rolling(200, min_periods=150).mean()
    off = c / hi - 1
    # 1 · confirmation
    if all(t in c for t in IMK_LEADERS + IMK_LEGS):
        lead_hi = (off[list(IMK_LEADERS)] >= -IMK_HI_LEAD).any(axis=1)
        healthy = ((off[list(IMK_LEGS)] >= -IMK_HI_LEG) & (c[list(IMK_LEGS)] > s200[list(IMK_LEGS)])).sum(axis=1)
        below = (c[list(IMK_LEGS)] < s200[list(IMK_LEGS)]).sum(axis=1)
        spy_weak = (off["SPY"] <= -0.10) | (c["SPY"] < s200["SPY"])
        known = off[list(IMK_LEADERS + IMK_LEGS)].notna().all(axis=1) & s200[list(IMK_LEGS)].notna().all(axis=1)
        raw = np.select([spy_weak & (below >= 2), lead_hi & (healthy >= 2), lead_hi & (healthy <= 1)],
                        ["BROAD WEAKNESS", "CONFIRMED", "NARROW"], "MIXED")
        f["imk_confirm"] = np.where(known, raw, "")
        f["imk_legs_ok"] = healthy.where(known)
    dw = dow_theory(c)                                     # the lab's Dow Theory (Narrative charts), as a daily state
    if dw is not None:
        tr_ = dw["trend"].reindex(c.index)
        f["imk_dow"] = np.where(tr_.isin(["UP", "DOWN"]), "PRIMARY " + tr_.fillna("").astype(str), "")
    # 2 · rotation
    T = pd.DataFrame({t: imk_trend(c[t]) for t in set(t for _, t, _ in IMK_ASSETS) | set(t for _, t in IMK_SECTORS) if t in c})
    if all(t in T for t in IMK_DEFENSIVE + IMK_CYCLICAL):
        gap = T[list(IMK_DEFENSIVE)].mean(axis=1) - T[list(IMK_CYCLICAL)].mean(axis=1)
        f["imk_def_gap"] = gap
        f["imk_def"] = np.where(gap.isna(), "", np.where(gap >= 0.25, "DEFENSIVES LEAD", np.where(gap <= -0.25, "CYCLICALS LEAD", "MIXED")))
    if quad is not None:
        q = quad.reindex(c.index).fillna("").astype(str)
        gq = pd.Series(np.nan, index=c.index)
        for name, (lead, lag) in IMK_QUAD_PLAY.items():
            ld, lg = [t for t in lead if t in T], [t for t in lag if t in T]
            if ld and lg:
                m = (q == name).to_numpy()
                gq[m] = (T[ld].mean(axis=1) - T[lg].mean(axis=1))[m]
        f["imk_quad_gap"] = gq
        f["imk_quad_tape"] = np.where(gq.isna(), "", np.where(gq >= IMK_QUAD_BAR, "CONFIRMS",
                                                              np.where(gq <= -IMK_QUAD_BAR, "CONTRADICTS", "MIXED")))
    # 3 · risk building
    if "SPY" in c:
        cta, vc = imk_trend(c["SPY"]), imk_volctl(c["SPY"])
        f["imk_cta"], f["imk_vc"] = cta, vc
        vc_pct = vc.rolling(756, min_periods=252).rank(pct=True)
        f["imk_vc_pct"] = vc_pct
        unwind = (cta - cta.shift(10) <= -0.5) | (vc / vc.shift(10) - 1 <= -0.30)
        stacked = (cta >= 0.75) & (vc_pct >= 0.80)
        light = (cta <= 0.0) | (vc_pct <= 0.20)
        f["imk_flow"] = np.where(cta.isna() | vc_pct.isna(), "", np.select([unwind, stacked, light], ["UNWINDING", "STACKED", "LIGHT"], "NORMAL"))
    return f


def imk_board(closes: pd.DataFrame, items: Sequence[Tuple[str, str, str]], look_back: int = 20) -> pd.DataFrame:
    """One row per market: trend now and `look_back` sessions ago, the change (rotation), 12-1 month momentum (AQR's
    cross-sectional measure: the 12-month return skipping the last month), and their rank."""
    rows = []
    for name, t, grp in items:
        if t not in closes:
            continue
        x = closes[t].astype(float).dropna()
        if len(x) < max(IMK_TREND_LB) + look_back + 5:
            continue
        tr = imk_trend(x)
        m121 = float(x.iloc[-22] / x.iloc[-253] - 1) if len(x) > 253 else np.nan
        rows.append({"market": name, "etf": t, "group": grp, "trend": float(tr.iloc[-1]), "trend_before": float(tr.iloc[-1 - look_back]),
                     "change": float(tr.iloc[-1] - tr.iloc[-1 - look_back]), "mom_12_1": m121,
                     "r_1m": float(x.iloc[-1] / x.iloc[-22] - 1)})
    B = pd.DataFrame(rows)
    if len(B):
        B["rank"] = B["mom_12_1"].rank(ascending=False, method="min")
        B = B.sort_values("trend", ascending=False).reset_index(drop=True)
    return B


def imk_dow_record(closes: pd.DataFrame, horizon: int = 63) -> pd.DataFrame:
    """SentimenTrader's test on this history: after a Dow Industrials close at a 52-week high while the Transports sit
    8%+ under theirs (first day of each episode), what SPY did over the next `horizon` sessions, against every day."""
    if "DIA" not in closes or "IYT" not in closes or "SPY" not in closes:
        return pd.DataFrame()
    c = closes[["DIA", "IYT", "SPY"]].astype(float).dropna()
    off = c / c.rolling(252, min_periods=200).max() - 1
    sig = (off["DIA"] >= -0.01) & (off["IYT"] <= -IMK_HI_LEG)
    first = sig & ~sig.shift(1, fill_value=False).rolling(20, min_periods=1).max().astype(bool)
    fwd = c["SPY"].shift(-horizon) / c["SPY"] - 1
    rows = []
    for lab_, m in (("Transports not confirming (first day)", first), ("Every day", off["DIA"].notna())):
        x = fwd[m].dropna()
        rows.append({"when": lab_, "cases": len(x), "spy_fwd": float(x.mean()) if len(x) else np.nan,
                     "up_share": float((x > 0).mean()) if len(x) else np.nan})
    return pd.DataFrame(rows)


def imk_page(closes: pd.DataFrame, nar_f: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    quad = nar_f["nar_quad"] if nar_f is not None and "nar_quad" in nar_f else None
    f = imk_frame(closes, quad)
    row = f.iloc[-1] if len(f) else pd.Series(dtype=object)
    spy = closes["SPY"].astype(float).dropna() if "SPY" in closes else None
    shocks = []
    if spy is not None and len(spy) > max(IMK_TREND_LB) + 5:
        cta0, vc0 = float(f["imk_cta"].iloc[-1]), float(f["imk_vc"].iloc[-1])
        for s_ in IMK_SHOCKS:
            c1, v1 = imk_trend_shocked(spy, s_), imk_volctl_shocked(spy, s_)
            shocks.append({"shock": s_, "cta_after": c1, "cta_change": c1 - cta0, "vc_after": v1, "vc_change": v1 / vc0 - 1 if vc0 > 0 else np.nan})
    q_now = str(quad.iloc[-1]) if quad is not None and len(quad) else ""
    off = (closes / closes.rolling(252, min_periods=200).max() - 1).iloc[-1]
    s200 = closes.rolling(200, min_periods=150).mean().iloc[-1]
    legs = pd.DataFrame([{"index": nm, "etf": t, "role": role, "off_high": float(off[t]), "over_200d": bool(closes[t].iloc[-1] > s200[t]),
                          "r_1m": float(closes[t].iloc[-1] / closes[t].iloc[-22] - 1)}
                         for nm, t, role in (("S&P 500", "SPY", "leader"), ("Nasdaq 100", "QQQ", "leader"), ("Russell 2000", "IWM", "breadth leg"),
                                             ("Transports", "IYT", "breadth leg"), ("Equal-weight S&P", "RSP", "breadth leg"),
                                             ("Dow Industrials", "DIA", "Dow Theory")) if t in closes and np.isfinite(off.get(t, np.nan))])
    return {"f": f, "row": row, "legs": legs, "dow_now": dow_theory(closes), "assets": imk_board(closes, IMK_ASSETS),
            "sectors": imk_board(closes, [(n_, t, "Sector") for n_, t in IMK_SECTORS]), "shocks": pd.DataFrame(shocks),
            "quad": q_now, "dow": imk_dow_record(closes), "asof": closes.index[-1]}


# ═══════════════════════════════════════════════════════════════════════════
#  CFA LAYER: filings & flows, quality, macro, factor exposures, system tests
# ═══════════════════════════════════════════════════════════════════════════

FRED_SERIES = [
    ("BAMLH0A0HYM2", "High-yield OAS", "%", "Credit stress; rising spreads lead equity drawdowns."),
    ("BAMLC0A0CM", "Investment-grade OAS", "%", "Corporate funding cost."),
    ("T10Y2Y", "10y minus 2y", "%", "Curve shape; re-steepening out of inversion often precedes recessions."),
    ("T10Y3M", "10y minus 3m", "%", "The Fed's preferred recession curve."),
    ("NFCI", "Chicago Fed financial conditions", "index", "Above zero = tighter than average."),
    ("ICSA", "Initial jobless claims", "claims", "Earliest labor-market turn."),
    ("T5YIE", "5-year breakeven inflation", "%", "Market inflation expectations."),
    ("DFF", "Fed funds effective", "%", "Policy rate."),
    ("DFII10", "10-year real yield (TIPS)", "%", "Real cost of money; the War Room treats above 1.5% as restrictive."),
]


# ---- filings & flows (all included in Massive Stocks Starter) --------------

def _latest(rows: List[dict], datekey: str) -> List[dict]:
    return sorted([r for r in rows if r.get(datekey)], key=lambda r: r[datekey], reverse=True)


def fetch_short(tk: str, key: str) -> Dict[str, Any]:
    si = _latest(massive_get_all("/stocks/v1/short-interest",
                                 {"ticker": tk, "sort": "settlement_date.desc", "limit": 6}, key, max_pages=1),
                 "settlement_date")
    sv = _latest(massive_get_all("/stocks/v1/short-volume",
                                 {"ticker": tk, "date.gte": (date.today() - timedelta(days=45)).isoformat(),
                                  "limit": 1000}, key, max_pages=2), "date")
    out: Dict[str, Any] = {}
    if si:
        out.update({"short_interest": si[0].get("short_interest"), "days_to_cover": si[0].get("days_to_cover"),
                    "si_date": si[0].get("settlement_date")})
        if len(si) > 1 and si[1].get("short_interest"):
            out["si_change"] = _n(si[0].get("short_interest")) / _n(si[1].get("short_interest"), np.nan) - 1
    if sv:
        ratios = [_n(r.get("short_volume_ratio"), np.nan) for r in sv]
        out["short_vol_ratio_5d"] = float(np.nanmean(ratios[:5])) / 100.0
        out["short_vol_ratio_20d"] = float(np.nanmean(ratios[:20])) / 100.0
    return out


def fetch_overview(tk: str, key: str) -> Dict[str, Any]:
    rows = massive_get_all(f"/v3/reference/tickers/{tk}", {}, key, max_pages=1)
    r = rows[0] if rows else {}
    return {"market_cap": r.get("market_cap"), "shares_out": r.get("share_class_shares_outstanding")
            or r.get("weighted_shares_outstanding"), "sic": r.get("sic_description"), "cik": r.get("cik"),
            "exchange": r.get("primary_exchange"), "list_date": r.get("list_date")}


def insider_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["opp_buys", "opp_buy_value", "routine_buys", "last_opp_buy"])
    opp = df[~df["routine"] & ~df["plan_10b5_1"]]
    g = pd.DataFrame({"opp_buys": opp.groupby("ticker").size(), "opp_buy_value": opp.groupby("ticker")["value"].sum(),
                      "routine_buys": df[df["routine"]].groupby("ticker").size(),
                      "last_opp_buy": opp.groupby("ticker")["date"].max()})
    return g.fillna({"opp_buys": 0, "routine_buys": 0, "opp_buy_value": 0.0})


def sec_get(url: str, ua: str) -> Any:
    r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, timeout=40)
    r.raise_for_status()
    return r.json()


# ---- FRED macro (optional, free key) ----------------------------------------

def fred_series(series_id: str, key: str, start: str) -> pd.Series:
    js = http_json("https://api.stlouisfed.org/fred/series/observations",
                   {"series_id": series_id, "api_key": key, "file_type": "json", "observation_start": start})
    obs = (js or {}).get("observations") or []
    s = pd.Series({pd.Timestamp(o["date"]): float(o["value"]) for o in obs if o.get("value") not in (None, ".")})
    return s.sort_index()


def demo_macro() -> Dict[str, pd.Series]:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range(end=pd.Timestamp(last_completed_session()), periods=900)
    base = {"BAMLH0A0HYM2": 3.5, "BAMLC0A0CM": 1.1, "T10Y2Y": 0.3, "T10Y3M": 0.1, "NFCI": -0.45, "ICSA": 225000,
            "T5YIE": 2.3, "DFF": 4.3, "DFII10": 1.8}
    scale = {"ICSA": 2500, "NFCI": 0.01}
    return {k: pd.Series(v + np.cumsum(rng.normal(0, scale.get(k, 0.02), len(idx))), index=idx) for k, v in base.items()}


# ---- factor exposures, residual momentum, volume character -----------------

FACTOR_ETFS = ["MTUM", "QUAL", "VLUE", "USMV", "IWM"]


def factor_metrics(P: Dict[str, pd.DataFrame], bench_closes: pd.DataFrame, win: int = 252) -> pd.DataFrame:
    """Per name: market beta, style betas (factor ETF minus SPY), idiosyncratic vol,
    and residual momentum (Blitz, Huij & Martens): months 2-12 residual return / residual vol."""
    c = P["close"]
    r = np.log(c).diff()
    f = np.log(bench_closes).diff()
    if "SPY" not in f:
        return pd.DataFrame()
    X = pd.DataFrame({"mkt": f["SPY"]})
    for e in FACTOR_ETFS:
        if e in f:
            X[e.lower()] = f[e] - f["SPY"]
    X = X.reindex(r.index)
    out = {}
    tail = r.index[-win:]
    Xw = X.loc[tail]
    for tk in r.columns:
        y = r.loc[tail, tk]
        m = y.notna() & Xw.notna().all(axis=1)
        if m.sum() < 150:
            continue
        A = np.column_stack([np.ones(m.sum()), Xw[m].to_numpy()])
        coef, *_ = np.linalg.lstsq(A, y[m].to_numpy(), rcond=None)
        resid = pd.Series(y[m].to_numpy() - A @ coef, index=y[m].index)
        form = resid.iloc[:-21] if len(resid) > 60 else resid
        rm = float(form.sum() / (form.std() * math.sqrt(len(form)))) if form.std() > 0 else np.nan
        rec = {"beta": coef[1], "idio_vol": float(resid.std() * math.sqrt(252)), "resid_mom": rm}
        for j, col in enumerate(Xw.columns[1:], start=2):
            rec[f"b_{col}"] = coef[j]
        out[tk] = rec
    df = pd.DataFrame(out).T
    if len(df):
        df["resid_mom_pct"] = df["resid_mom"].rank(pct=True) * 100
    return df


def volume_character(P: Dict[str, pd.DataFrame], n: int = 20) -> pd.DataFrame:
    c, h, l, v = P["close"], P["high"], P["low"], P["volume"]
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    x = np.arange(n) - (n - 1) / 2
    seg = obv.iloc[-n:]
    slope = (seg.mul(x, axis=0)).sum() / (x ** 2).sum()
    rng_ = (h - l).replace(0, np.nan)
    mfm = ((c - l) - (h - c)) / rng_
    cmf = (mfm * v).iloc[-n:].sum() / v.iloc[-n:].sum()
    return pd.DataFrame({"obv_slope": slope / v.iloc[-n:].mean(), "cmf20": cmf,
                         "adv20_shares": v.iloc[-n:].mean()})


# ═══════════════════════════════════════════════════════════════════════════
#  VOL DESK  (single names, Moontower-style "measurement, not prediction")
#  Per name, from one Massive chain snapshot plus daily bars:
#    constant-maturity ATM IV (1m, 3m, 6m) by total-variance interpolation
#    expected move to every expiry (1 sd from IV, and the ATM straddle)
#    realized vol, its own 5-year percentile, and a realized-vol cone
#    VRP = ln(1m IV / 1m realized vol)       (the moontower.ai definition)
#    normalized skew = IV(25-delta) / IV(50-delta) - 1
#    implied forward vols between expiries, and the implied event move
#    when one expiry carries an earnings-style jump in forward variance
# ═══════════════════════════════════════════════════════════════════════════

VOLDESK_HISTORY = HERE / "data" / "voldesk_history.csv"
CONE_WINDOWS = [10, 21, 42, 63, 126, 252]


def _atm_curve(cons: List[dict], spot: float) -> pd.DataFrame:
    rows = []
    by_exp: Dict[Tuple[str, int], List[dict]] = {}
    for c in cons:
        by_exp.setdefault((c["expiration"], c["dte"]), []).append(c)
    for (exp, dte), legs in sorted(by_exp.items(), key=lambda kv: kv[0][1]):
        ks = sorted({c["strike"] for c in legs})
        if not ks:
            continue
        k = min(ks, key=lambda x: abs(x - spot))
        if abs(k - spot) / spot > 0.06:
            continue
        at = [c for c in legs if c["strike"] == k]
        ivs = [c["iv"] for c in at if c["iv"]]
        call = next((c for c in at if c["type"] == "call"), None)
        put = next((c for c in at if c["type"] == "put"), None)
        strad = (call["mark"] + put["mark"]) if (call and put and call["mark"] and put["mark"]) else None
        stale = bool(call and put and (call["mark_src"] in STALE_SRC or put["mark_src"] in STALE_SRC))
        if ivs:
            rows.append({"expiration": exp, "dte": dte, "T": dte / 365.0, "strike": k, "atm_iv": float(np.mean(ivs)),
                         "straddle": strad, "straddle_stale": stale})
    return pd.DataFrame(rows)


def _cm_iv(curve: pd.DataFrame, days: float) -> Tuple[float, bool]:
    """Constant-maturity IV by linear interpolation in total variance. Flag = extrapolated."""
    if curve.empty:
        return float("nan"), True
    d, v = curve["dte"].to_numpy(float), curve["atm_iv"].to_numpy(float)
    if days <= d[0]:
        return float(v[0]), days < d[0] * 0.5
    if days >= d[-1]:
        return float(v[-1]), days > d[-1] * 1.1
    i = int(np.searchsorted(d, days))
    w0, w1 = v[i - 1] ** 2 * d[i - 1], v[i] ** 2 * d[i]
    w = w0 + (w1 - w0) * (days - d[i - 1]) / (d[i] - d[i - 1])
    return float(math.sqrt(max(w, 0) / days)), False


def implied_event(curve: pd.DataFrame, jump: float = 2.0) -> Optional[Dict[str, Any]]:
    """Extract an event from the term structure: the expiry where forward variance
    jumps; event variance = variance added in that interval minus the base
    (median) forward variance over the same interval."""
    if len(curve) < 3:
        return None
    T = np.r_[0.0, curve["T"].to_numpy(float)]
    w = np.r_[0.0, (curve["atm_iv"].to_numpy(float) ** 2) * curve["T"].to_numpy(float)]
    dT = np.diff(T)
    fwd = np.diff(w) / np.where(dT > 0, dT, np.nan)
    base = float(np.nanmedian(fwd))
    if not np.isfinite(base) or base <= 0:
        return None
    idx = [i for i, f in enumerate(fwd) if np.isfinite(f) and f >= jump * base]
    if not idx:
        return None
    i = idx[0]
    ev_var = (w[i + 1] - w[i]) - base * dT[i]
    if ev_var <= 0:
        return None
    sd = math.sqrt(ev_var)
    return {"expiration": curve["expiration"].iloc[i], "dte": int(curve["dte"].iloc[i]), "event_sd": sd,
            "event_abs_move": sd * math.sqrt(2 / math.pi), "fwdvar_multiple": float(fwd[i] / base),
            "base_vol": math.sqrt(base)}


def forward_vols(curve: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    c = curve.head(n)
    labels = [f"{e} ({d}d)" for e, d in zip(c["expiration"], c["dte"])]
    M = pd.DataFrame(np.nan, index=labels, columns=labels)
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            t0, t1 = c["T"].iloc[i], c["T"].iloc[j]
            w0, w1 = c["atm_iv"].iloc[i] ** 2 * t0, c["atm_iv"].iloc[j] ** 2 * t1
            if t1 > t0 and w1 >= w0:
                M.iloc[i, j] = math.sqrt((w1 - w0) / (t1 - t0))
    return M


def skew_read(cons: List[dict], target_dte: int = 30) -> Dict[str, Any]:
    """Normalized skew at the expiry nearest target: IV(25d) / IV(50d) - 1, plus the smile by delta."""
    ok = [c for c in cons if c["iv"] and c["delta"] is not None and c["dte"]]
    if not ok:
        return {}
    dte = min({c["dte"] for c in ok}, key=lambda d: abs(d - target_dte))
    legs = [c for c in ok if c["dte"] == dte]

    def iv_at(ctype, d_target):
        pool = [c for c in legs if c["type"] == ctype]
        if not pool:
            return None
        best = min(pool, key=lambda c: abs(abs(c["delta"]) - d_target))
        return best["iv"] if abs(abs(best["delta"]) - d_target) < 0.08 else None

    mids = [x for x in (iv_at("call", 0.5), iv_at("put", 0.5)) if x]
    iv50 = float(np.mean(mids)) if mids else None
    p25, c25 = iv_at("put", 0.25), iv_at("call", 0.25)
    spot_ = next((c["spot"] for c in legs if c.get("spot")), None)
    if not spot_:
        atm_k = min(legs, key=lambda c: abs(abs(c["delta"]) - 0.5))["strike"]
        spot_ = atm_k
    smile = pd.DataFrame([{"moneyness": c["strike"] / spot_ - 1, "iv": c["iv"], "type": c["type"]}
                          for c in legs if 0.03 <= abs(c["delta"]) <= 0.97
                          and ((c["type"] == "put" and c["strike"] <= spot_) or (c["type"] == "call" and c["strike"] >= spot_))])
    return {"dte": dte, "iv50": iv50, "put_skew": (p25 / iv50 - 1) if (p25 and iv50) else None,
            "call_skew": (c25 / iv50 - 1) if (c25 and iv50) else None, "smile": smile}


def realized_profile(close: pd.Series) -> Dict[str, Any]:
    r = np.log(close.dropna()).diff().dropna()
    out = {}
    cone = []
    for w in CONE_WINDOWS:
        rv = r.rolling(w).std() * math.sqrt(252)
        rv = rv.dropna().iloc[-1260:]
        if len(rv) < 30:
            continue
        cone.append({"window": w, "min": rv.min(), "p25": rv.quantile(0.25), "median": rv.median(),
                     "p75": rv.quantile(0.75), "max": rv.max(), "now": rv.iloc[-1]})
        if w == 21:
            out["rv21"] = float(rv.iloc[-1])
            out["rv21_pct"] = float((rv <= rv.iloc[-1]).mean())
    out["cone"] = pd.DataFrame(cone)
    out["abs21"] = (close.dropna() / close.dropna().shift(21) - 1).abs().dropna().iloc[-1260:]
    return out


def vol_desk_name(sym: str, contracts: List[dict], spot: float, close: pd.Series) -> Optional[Dict[str, Any]]:
    cons = [c for c in contracts if c and c["iv"] and c["strike"] and c["dte"] and c["dte"] > 0]
    if not cons or not spot or close is None or len(close.dropna()) < 60:
        return None
    curve = _atm_curve(cons, spot)
    if curve.empty:
        return None
    iv1m, x1 = _cm_iv(curve, 30)
    iv3m, x3 = _cm_iv(curve, 91)
    iv6m, x6 = _cm_iv(curve, 182)
    rp = realized_profile(close)
    sk = skew_read(cons)
    ev = implied_event(curve)
    curve = curve.copy()
    curve["move_1sd"] = curve["atm_iv"] * np.sqrt(curve["T"])
    curve["move_straddle"] = curve["straddle"] / spot
    curve["lo"] = spot * (1 - curve["move_1sd"])
    curve["hi"] = spot * (1 + curve["move_1sd"])
    prevw = (curve["atm_iv"] ** 2 * curve["T"]).shift(1).fillna(0.0)
    prevT = curve["T"].shift(1).fillna(0.0)
    fv = ((curve["atm_iv"] ** 2 * curve["T"] - prevw) / (curve["T"] - prevT)).clip(lower=0)
    curve["fwd_vol"] = np.sqrt(fv)
    rv21 = rp.get("rv21", np.nan)
    move1m = iv1m * math.sqrt(30 / 365) if np.isfinite(iv1m) else np.nan
    abs21 = rp["abs21"]
    return {"sym": sym, "spot": spot, "iv1m": iv1m, "iv3m": iv3m, "iv6m": iv6m, "iv6m_extrap": x6,
            "term_6m_1m": iv6m / iv1m if (np.isfinite(iv1m) and iv1m > 0) else np.nan,
            "rv21": rv21, "rv21_pct": rp.get("rv21_pct", np.nan),
            "vrp_log": math.log(iv1m / rv21) if (np.isfinite(iv1m) and np.isfinite(rv21) and rv21 > 0 and iv1m > 0) else np.nan,
            "iv_rv": iv1m / rv21 if (np.isfinite(rv21) and rv21 > 0) else np.nan,
            "put_skew": sk.get("put_skew"), "call_skew": sk.get("call_skew"),
            "move_1w": iv1m * math.sqrt(7 / 365) if np.isfinite(iv1m) else np.nan, "move_1m": move1m,
            "move_1m_pct_hist": float((abs21 <= move1m).mean()) if (len(abs21) and np.isfinite(move1m)) else np.nan,
            "p1_hist": float((abs21 > move1m).mean()) if (len(abs21) and np.isfinite(move1m)) else np.nan,
            "p2_hist": float((abs21 > 2 * move1m).mean()) if (len(abs21) and np.isfinite(move1m)) else np.nan,
            "event_exp": ev["expiration"] if ev else None, "event_move": ev["event_abs_move"] if ev else np.nan,
            "event_sd": ev["event_sd"] if ev else np.nan,
            "curve": curve, "cone": rp["cone"], "smile": sk.get("smile", pd.DataFrame()), "skew_dte": sk.get("dte"),
            "fwd_matrix": forward_vols(curve), "event": ev, "abs21": abs21}


VOL_CALLS = {"OWN PREMIUM": "Options cheap to realized: long calls or call debit spreads (long vega)",
             "SELL PREMIUM": "Options rich to realized: put credit spreads or cash-secured puts on names you would own; avoid long calls",
             "DEBIT SPREAD": "Vol near fair: call debit spreads, little vega either way"}


def iv_rank(sym: str, iv_now: float) -> Tuple[Optional[float], Optional[float], int]:
    """IV rank (position in the min-max range) and IV percentile from the archive."""
    try:
        h = pd.read_csv(VOLDESK_HISTORY)
        s = h.loc[h["sym"] == sym, "iv1m"].dropna()
    except Exception:
        return None, None, 0
    if len(s) < 20 or not np.isfinite(iv_now):
        return None, None, len(s)
    lo, hi = s.min(), s.max()
    rank = (iv_now - lo) / (hi - lo) if hi > lo else None
    return rank, float((s <= iv_now).mean()), len(s)


def earnings_history(sym: str, close: pd.Series, source: str, key: Optional[str]) -> pd.DataFrame:
    """Realized moves around past earnings-style 8-K filings (Massive coverage starts 2022)."""
    if source == "demo":
        idx = close.index[-252 * 2:]
        dates = [idx[i] for i in range(40, len(idx), 63)][:8]
    elif source == "massive" and key:
        rows = massive_get_all("/stocks/filings/8-K/vX/disclosures", {"tickers": sym, "filing_date.gte": "2022-01-01",
                                                                       "limit": 1000}, key, max_pages=3)
        tags = [r for r in rows if any(w in (r.get("tertiary_category") or "") for w in ("earning", "results"))]
        dates = sorted({pd.Timestamp(r["filing_date"]) for r in tags if r.get("filing_date")})
    else:
        return pd.DataFrame()
    c = close.dropna()
    out = []
    for d in dates:
        pos = c.index.searchsorted(d)
        if pos < 1 or pos + 1 >= len(c):
            continue
        m0 = c.iloc[pos] / c.iloc[pos - 1] - 1
        m1 = c.iloc[pos + 1] / c.iloc[pos] - 1
        mv = m0 if abs(m0) >= abs(m1) else m1
        out.append({"filing_date": pd.Timestamp(d).date().isoformat(), "move": float(mv), "abs_move": abs(float(mv))})
    return pd.DataFrame(out)


# ═══════════════════════════════════════════════════════════════════════════
#  DEALER POSITIONING  (gamma, vanna, charm, walls, gamma flip, max pain)
#  Built from one Options Starter chain snapshot: open interest, IV, strike and
#  expiry per contract. Greeks are recomputed with Black-Scholes (r = q = 0) so
#  the gamma profile can be re-evaluated at hypothetical spot prices.
#  Who is long what is an ASSUMPTION (Starter cannot sign trades):
#    "standard": customers sell calls and buy puts, so dealers are long calls
#                and short puts (the SqueezeMetrics / SpotGamma convention)
#    "short_all": customers bought everything, dealers short calls and puts
#  Open interest is as of the prior session's close.
# ═══════════════════════════════════════════════════════════════════════════

def _phi(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def bs_greeks_vec(S, K, T, sig):
    """Gamma, vanna (per 1.00 vol) and charm (delta change per calendar day), r = q = 0."""
    S, K, T, sig = (np.asarray(v, dtype=float) for v in (S, K, T, sig))
    T = np.maximum(T, 0.5 / 365)
    sig = np.maximum(sig, 0.01)
    sq = sig * np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * sig ** 2 * T) / sq
    d2 = d1 - sq
    pd1 = _phi(d1)
    gamma = pd1 / (S * sq)
    vanna = -pd1 * d2 / sig
    charm = pd1 * d2 / (2 * T) / 365.0
    return gamma, vanna, charm


def dealer_frame(contracts: List[dict], spot: float, max_dte: int = 45, band: float = 0.15,
                 convention: str = "standard") -> pd.DataFrame:
    rows = [c for c in contracts if c and c["type"] in ("call", "put") and c["strike"] and c["iv"]
            and c["oi"] and c["dte"] is not None and c["dte"] <= max_dte
            and abs(c["strike"] / spot - 1) <= band]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([{k: c[k] for k in ("expiration", "dte", "type", "strike", "iv", "oi", "volume", "delta")} for c in rows])
    df["T"] = df["dte"].clip(lower=0.5) / 365.0
    g, va, ch = bs_greeks_vec(spot, df["strike"], df["T"], df["iv"])
    df["gamma"], df["vanna"], df["charm"] = g, va, ch
    if convention == "standard":
        df["sign"] = np.where(df["type"] == "call", 1.0, -1.0)
    else:
        df["sign"] = -1.0
    mult = df["oi"] * 100.0
    df["gex"] = df["sign"] * df["gamma"] * mult * spot * spot * 0.01        # $ of dealer delta per 1% spot move
    df["vex"] = df["sign"] * df["vanna"] * mult * spot * 0.01               # $ of dealer delta per +1 vol point
    df["cex"] = df["sign"] * df["charm"] * mult * spot                      # $ of dealer delta per day passing
    return df


def gamma_profile(df: pd.DataFrame, spot: float, lo: float = 0.88, hi: float = 1.12, n: int = 81) -> pd.DataFrame:
    grid = spot * np.linspace(lo, hi, n)
    K, T, sig = df["strike"].to_numpy(), df["T"].to_numpy(), df["iv"].to_numpy()
    w = (df["sign"] * df["oi"] * 100.0).to_numpy()
    S = grid[:, None]
    g, _, _ = bs_greeks_vec(S, K[None, :], T[None, :], sig[None, :])
    prof = (g * w[None, :]).sum(axis=1) * grid ** 2 * 0.01
    return pd.DataFrame({"spot": grid, "net_gex": prof})


def gamma_flip(profile: pd.DataFrame, spot: float) -> Optional[float]:
    x, y = profile["spot"].to_numpy(), profile["net_gex"].to_numpy()
    cross = [i for i in range(len(y) - 1) if np.sign(y[i]) != np.sign(y[i + 1]) and y[i] != 0]
    if not cross:
        return None
    pts = [x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]) for i in cross]
    return float(min(pts, key=lambda p: abs(p - spot)))


def max_pain(df: pd.DataFrame, expiration: str) -> Optional[float]:
    d = df[df["expiration"] == expiration]
    if d.empty:
        return None
    ks = np.sort(d["strike"].unique())
    calls, puts = d[d["type"] == "call"], d[d["type"] == "put"]
    pay = [(calls["oi"] * np.maximum(x - calls["strike"], 0)).sum() + (puts["oi"] * np.maximum(puts["strike"] - x, 0)).sum()
           for x in ks]
    return float(ks[int(np.argmin(pay))])


def dealer_read(sym: str, contracts: List[dict], spot: float, max_dte: int = 45, band: float = 0.15,
                convention: str = "standard") -> Optional[Dict[str, Any]]:
    df = dealer_frame(contracts, spot, max_dte, band, convention)
    if df.empty:
        return None
    by_k = df.groupby(["strike", "type"])[["gex", "oi", "vex", "cex"]].sum().unstack("type").fillna(0.0)
    strikes = by_k.index.to_numpy()
    call_gex = by_k[("gex", "call")] if ("gex", "call") in by_k else pd.Series(0.0, index=by_k.index)
    put_gex = by_k[("gex", "put")] if ("gex", "put") in by_k else pd.Series(0.0, index=by_k.index)
    call_oi = by_k[("oi", "call")] if ("oi", "call") in by_k else pd.Series(0.0, index=by_k.index)
    put_oi = by_k[("oi", "put")] if ("oi", "put") in by_k else pd.Series(0.0, index=by_k.index)
    strike_tab = pd.DataFrame({"strike": strikes, "call_gex": call_gex.to_numpy(), "put_gex": put_gex.to_numpy(),
                               "call_oi": call_oi.to_numpy(), "put_oi": put_oi.to_numpy()})
    strike_tab["net_gex"] = strike_tab["call_gex"] + strike_tab["put_gex"]
    vx = df.groupby("strike")[["vex", "cex"]].sum()
    strike_tab = strike_tab.merge(vx, left_on="strike", right_index=True, how="left")
    above = strike_tab[strike_tab["strike"] >= spot]
    below = strike_tab[strike_tab["strike"] <= spot]
    call_wall = float(above.loc[above["call_gex"].abs().idxmax(), "strike"]) if len(above) else None
    put_wall = float(below.loc[below["put_gex"].abs().idxmax(), "strike"]) if len(below) else None
    call_oi_wall = float(strike_tab.loc[strike_tab["call_oi"].idxmax(), "strike"])
    put_oi_wall = float(strike_tab.loc[strike_tab["put_oi"].idxmax(), "strike"])
    prof = gamma_profile(df, spot)
    flip = gamma_flip(prof, spot)
    by_exp = df.groupby(["expiration", "dte"])["gex"].agg(["sum", lambda s: s.abs().sum()]).reset_index()
    by_exp.columns = ["expiration", "dte", "net_gex", "abs_gex"]
    tot_abs = by_exp["abs_gex"].sum()
    near = by_exp[by_exp["dte"] <= 7]["abs_gex"].sum()
    front = df.loc[df["dte"] >= 1, "expiration"].min() if (df["dte"] >= 1).any() else df["expiration"].min()
    net = float(df["gex"].sum())
    vex, cex = float(df["vex"].sum()), float(df["cex"].sum())
    return {"sym": sym, "spot": spot, "net_gex": net, "regime": "POSITIVE" if net >= 0 else "NEGATIVE",
            "flip": flip, "flip_dist": (flip / spot - 1) if flip else None,
            "call_wall": call_wall, "call_wall_dist": (call_wall / spot - 1) if call_wall else None,
            "put_wall": put_wall, "put_wall_dist": (put_wall / spot - 1) if put_wall else None,
            "call_oi_wall": call_oi_wall, "put_oi_wall": put_oi_wall,
            "max_pain": max_pain(df, front), "max_pain_exp": front,
            "gamma_7d_share": float(near / tot_abs) if tot_abs else None,
            "vanna_flow_iv_down": vex, "charm_flow_day": -cex,
            "pc_oi": float(df.loc[df["type"] == "put", "oi"].sum() / max(df.loc[df["type"] == "call", "oi"].sum(), 1)),
            "contracts": len(df), "strikes": strike_tab, "profile": prof, "by_exp": by_exp, "convention": convention}


PLAYBOOK = [
    ("Breakout / momentum burst (2-5 days)",
     "Shares, tight stop under the breakout bar. Options only if vol is cheap: short-dated ATM call or ATM/+1sd call spread.",
     "Shares, tight stop. Skip options: you pay for vol the burst may not deliver in time.",
     "Shares, tight stop. Rich vol: no long options; a put credit spread under the base only if you would own the stock there.",
     "Stop-based R on shares; theta makes options a race against the clock."),
    ("Pullback in a leader (8-week pocket, FIP yes)",
     "ATM/+1sd call debit spread, 30-45 DTE: your core structure, and cheap vol helps it.",
     "Call debit spread or shares with a stop under the pocket; compare the vertical odds grid.",
     "Bull put credit spread under the pocket, or an ITM call spread that sells the ATM (rich vol funds it).",
     "Spread premium is the stop; size by max loss, not by contracts."),
    ("TraderLion LaunchPad (averages converging beneath price)",
     "ATM/+1sd call debit spread 30-45 DTE, or shares with the stop at a close below the average the stock respects.",
     "Shares with the stop at the pivot low or a close below the respected average, no more than ~3% away; a call "
     "spread only where the vertical odds grid is green.",
     "Shares; or a bull put credit spread below the pad, since rich vol pays you to wait for the move.",
     "Write the stop before the entry; if it is more than 3% away, the entry isn't there yet (Haber)."),
    ("Durable trend leader (RS-line high, H > 0.55)",
     "Long calls or wide call spreads, 45-90 DTE: options tend to be underpriced in a trend.",
     "Longer-dated call spreads plus a share runner with a structural stop.",
     "Shares runner; if using options, sell puts under support rather than buy calls.",
     "The edge is the trend, not the option. Confirm the trend before paying for it."),
    ("Earnings / episodic pivot",
     "Pre-event straddle only if the implied event move is below past realized moves (Vol desk).",
     "Trade the shares after the gap; no long front-month options into the event.",
     "Avoid long options into the event; consider shares after the print.",
     "Event risk is a gap: stops don't protect shares through it."),
    ("Range / no trend",
     "Calendar spread (sell front, buy back) or no trade.",
     "No trade: no edge, no position.",
     "Small defined-risk iron condor on the richer side, or no trade.",
     "Short premium needs a hard max loss; size for the 20x-expected-loss day."),
    ("Book hedge (protect the share sleeve)",
     "Buy an SPY put spread with 0.5-1% of capital: insurance is cheap.",
     "Hedge only if the cluster is ACTIVE; otherwise cut share gross instead.",
     "Skip buying hedges; reduce share gross and tighten stops instead.",
     "Insure against catastrophe, not discomfort (Sinclair and Mack)."),
]


# ═══════════════════════════════════════════════════════════════════════════
#  UI: THEME, HTML + CHART HELPERS  (War Room tokens: obsidian / amber / copper)
# ═══════════════════════════════════════════════════════════════════════════

C_BG, C_PANEL, C_TEXT, C_MUTED = "#09090e", "#0f0f17", "#ede8d9", "#7a7060"
C_ACCENT, C_ACCENT2, C_GREEN, C_RED, C_BLUE = "#f5a623", "#c97d1e", "#4caf7d", "#e05c5c", "#5b8dee"
REGIME_COLOR = {"STEADY": C_GREEN, "WOI": C_ACCENT, "CRISIS": C_RED, "INFLATION": C_BLUE, "MIXED": C_MUTED,
                "OVERWRITE": C_GREEN, "HEDGE_BID": C_RED, "TECH_LEAD": C_BLUE, "SMALLCAP_STRESS": C_ACCENT,
                "VOL_BID": C_RED, "PIN_NOISE": C_MUTED, "ACTIVE": C_RED, "QUIET": C_GREEN}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700;900&family=Fira+Code:wght@300;400;500&display=swap');
:root{--bg:#09090e;--panel:#0f0f17;--border:rgba(245,166,35,0.22);--border2:rgba(245,166,35,0.08);
--text:#ede8d9;--muted:#7a7060;--accent:#f5a623;--accent2:#c97d1e;--green:#4caf7d;--red:#e05c5c;--blue:#5b8dee;
--mono:'Fira Code',monospace;--display:'Orbitron',sans-serif;}
html,body,[class*="css"]{background-color:var(--bg)!important;color:var(--text)!important;font-family:var(--mono)!important;}
#MainMenu,footer{visibility:hidden;}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{background:#0f0f17!important;border-color:rgba(245,166,35,.22)!important;}
[data-baseweb="input"] input,[data-baseweb="base-input"] input,[data-baseweb="select"] *{color:#ede8d9!important;}
[data-testid="stFileUploaderDropzone"]{background:#0f0f17!important;border:1px dashed rgba(245,166,35,.22)!important;}
header[data-testid="stHeader"]{background:transparent!important;}
.stApp{background:radial-gradient(ellipse at 50% 0%,rgba(245,166,35,.06) 0%,transparent 55%),var(--bg)!important;}
.block-container{padding-top:1.2rem!important;max-width:1800px!important;}
section[data-testid="stSidebar"]{background:var(--panel)!important;border-right:1px solid var(--border2);}
.mast{border-bottom:1px solid var(--border);padding:.2rem 0 .9rem 0;margin-bottom:1rem;display:flex;
      justify-content:space-between;align-items:flex-end;gap:1rem;flex-wrap:wrap;}
.mast-title{font-family:var(--display);font-size:1.25rem;font-weight:900;letter-spacing:.16em;color:var(--accent);}
.mast-meta{font-family:var(--mono);font-size:.72rem;color:var(--muted);text-align:right;line-height:1.6;}
.stTabs [data-baseweb="tab-list"]{gap:0;border-bottom:1px solid var(--border);}
.stTabs [data-baseweb="tab"]{font-family:var(--display);font-size:.6rem;letter-spacing:.12em;text-transform:uppercase;
      color:var(--muted);padding:.65rem 1.1rem;background:transparent;}
.stTabs [aria-selected="true"]{color:var(--accent)!important;border-bottom:2px solid var(--accent)!important;}
.hero{border-left:3px solid var(--hc,#f5a623);padding:.4rem 0 .6rem 1.1rem;margin:.2rem 0 1.1rem 0;}
.hero-chip{font-family:var(--display);font-weight:900;font-size:3.1rem;letter-spacing:.06em;line-height:1;color:var(--hc,#f5a623);}
.hero-age{font-family:var(--display);font-size:.62rem;letter-spacing:.18em;color:var(--muted);margin:.45rem 0 .6rem 0;}
.hero-text{font-family:var(--mono);font-size:.92rem;line-height:1.6;color:var(--text);max-width:78ch;}
.kpi{background:var(--panel);border:1px solid var(--border2);padding:.7rem .85rem;min-height:5.2rem;margin-bottom:.9rem;}
.kpi-lbl{font-family:var(--display);font-size:.5rem;letter-spacing:.16em;color:var(--muted);text-transform:uppercase;}
.kpi-val{font-family:var(--display);font-size:1.15rem;font-weight:700;color:var(--text);margin-top:.35rem;}
.kpi-sub{font-family:var(--mono);font-size:.66rem;color:var(--muted);margin-top:.25rem;line-height:1.35;}
.kpi.good .kpi-val{color:var(--green);} .kpi.bad .kpi-val{color:var(--red);} .kpi.warn .kpi-val{color:var(--accent);}
.kpi.info .kpi-val{color:var(--blue);}
.sec{font-family:var(--display);font-size:.62rem;letter-spacing:.2em;color:var(--accent);text-transform:uppercase;
     margin:1.4rem 0 .55rem 0;border-bottom:1px solid var(--border2);padding-bottom:.35rem;}
.acard{background:var(--panel);border:1px solid var(--border2);border-left:3px solid var(--muted);padding:.75rem .9rem;margin-bottom:.7rem;}
.acard.rhymes{border-left-color:var(--green);} .acard.collides{border-left-color:var(--accent);}
.acard-hd{display:flex;justify-content:space-between;font-family:var(--display);font-size:.52rem;letter-spacing:.14em;color:var(--muted);text-transform:uppercase;}
.acard.rhymes .acard-hd span:last-child{color:var(--green);} .acard.collides .acard-hd span:last-child{color:var(--accent);}
.acard-st{font-family:var(--display);font-size:.95rem;font-weight:700;margin:.4rem 0 .25rem 0;color:var(--text);}
.acard-now{font-family:var(--mono);font-size:.72rem;color:var(--muted);}
.acard-mean{font-family:var(--mono);font-size:.76rem;color:var(--text);margin-top:.4rem;line-height:1.5;}
.note{font-family:var(--mono);font-size:.74rem;color:var(--muted);line-height:1.55;max-width:110ch;}
.warnbox{border:1px solid rgba(245,166,35,.35);background:rgba(245,166,35,.06);padding:.6rem .85rem;
         font-family:var(--mono);font-size:.76rem;color:var(--text);margin:.4rem 0 .8rem 0;line-height:1.5;}
.sleeve{background:var(--panel);border:1px solid var(--border2);padding:.6rem .8rem;}
.sleeve-n{font-family:var(--display);font-size:.5rem;letter-spacing:.15em;color:var(--muted);text-transform:uppercase;}
.sleeve-v{font-family:var(--display);font-size:1.05rem;font-weight:700;margin:.3rem 0;color:var(--accent);}
.sleeve-s{font-family:var(--mono);font-size:.68rem;color:var(--muted);}
[data-testid="stMetricValue"]{font-family:var(--display)!important;color:var(--accent)!important;}
.stButton>button{font-family:var(--display);font-size:.62rem;letter-spacing:.14em;text-transform:uppercase;
      background:transparent;border:1px solid var(--accent);color:var(--accent);}
.stButton>button:hover{background:rgba(245,166,35,.12);color:var(--accent);border-color:var(--accent);}
.gr-verdict{background:var(--panel);border:1px solid var(--border2);border-left:4px solid var(--vc);padding:.85rem 1rem;margin:.2rem 0 .8rem 0;display:flex;gap:1rem;align-items:center;}
.gr-letter{font-family:var(--display);font-weight:900;font-size:2.8rem;line-height:1;color:var(--vc);border:2px solid var(--vc);min-width:4.2rem;height:4.2rem;display:grid;place-items:center;}
.gr-vt{font-family:var(--display);font-size:.85rem;letter-spacing:.1em;text-transform:uppercase;color:var(--text);}
.gr-vs{font-family:var(--mono);font-size:.74rem;color:var(--muted);margin-top:.25rem;line-height:1.55;}
.gr-gate{border:1px solid rgba(224,92,92,.45);background:rgba(224,92,92,.08);padding:.5rem .7rem;margin:.35rem 0;font-family:var(--mono);font-size:.74rem;line-height:1.5;}
.gr-gate b{display:block;color:var(--red);font-family:var(--display);font-size:.58rem;letter-spacing:.12em;text-transform:uppercase;margin-bottom:.2rem;}
.gr-pil{margin:.5rem 0;}
.gr-pil-top{display:flex;justify-content:space-between;font-family:var(--display);font-size:.55rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);}
.gr-track{height:7px;background:#16161f;border:1px solid var(--border2);margin-top:.25rem;}
.gr-fill{height:100%;background:var(--accent);}
.gr-pn{font-family:var(--mono);font-size:.66rem;color:var(--muted);margin-top:.2rem;line-height:1.45;}
.gr-flag{font-family:var(--mono);font-size:.74rem;line-height:1.5;margin:.3rem 0;padding-left:1.2rem;text-indent:-1.2rem;}
.gr-flag.bad::before{content:"!! ";color:var(--red);} .gr-flag.warn::before{content:"!  ";color:var(--accent);}
.gr-line{display:grid;grid-template-columns:1fr 1fr;gap:.6rem;border:1px dashed var(--border);padding:.6rem .75rem;margin:.3rem 0 .6rem 0;}
.gr-line .l{font-family:var(--display);font-size:.5rem;letter-spacing:.14em;color:var(--muted);text-transform:uppercase;}
.gr-line .b{font-family:var(--display);font-size:1.15rem;font-weight:700;margin:.25rem 0;}
.gr-line .s{font-family:var(--mono);font-size:.66rem;color:var(--muted);line-height:1.4;}
.gr-role{display:inline-block;font-family:var(--display);font-size:.5rem;letter-spacing:.12em;text-transform:uppercase;padding:.12rem .45rem;border:1px solid var(--muted);color:var(--muted);margin-left:.35rem;vertical-align:middle;}
.gr-role.primary{border-color:var(--green);color:var(--green);} .gr-role.ok{border-color:var(--accent);color:var(--accent);} .gr-role.avoid{border-color:var(--red);color:var(--red);}
.gr-regline{font-family:var(--mono);font-size:.76rem;border:1px dashed var(--border);padding:.5rem .75rem;margin:.3rem 0 .9rem 0;}
.gr-pick{background:var(--panel);border:1px solid var(--border2);border-left:3px solid var(--pc,var(--muted));padding:.6rem .8rem;margin:.45rem 0 .35rem 0;}
.gr-pick .n{font-family:var(--display);font-size:.74rem;font-weight:700;letter-spacing:.06em;color:var(--text);}
.gr-pick .w{font-family:var(--mono);font-size:.72rem;color:var(--muted);margin-top:.3rem;line-height:1.5;}
.gr-grid{width:100%;border-collapse:separate;border-spacing:4px;font-family:var(--mono);font-size:.7rem;}
.gr-grid th{font-family:var(--display);font-size:.5rem;letter-spacing:.12em;color:var(--muted);text-transform:uppercase;text-align:left;font-weight:600;vertical-align:middle;}
.gr-grid td{background:var(--panel);border:1px solid var(--border2);padding:.45rem .55rem;vertical-align:top;line-height:1.45;color:var(--text);}
.gr-grid td.now{border:2px solid var(--accent);background:rgba(245,166,35,.10);}
.gr-grid td.sel{outline:1px dashed var(--text);}
.gr-grid td i{display:block;font-style:normal;color:var(--accent);font-family:var(--display);font-size:.5rem;letter-spacing:.14em;margin-bottom:.15rem;}
.gr-steps{padding-left:1.1rem;margin:.2rem 0;} .gr-steps li{font-family:var(--mono);font-size:.76rem;line-height:1.55;margin:.4rem 0;color:var(--text);}
.gr-steps small{display:block;color:var(--muted);font-size:.68rem;}
@media (prefers-reduced-motion: reduce){*{transition:none!important;animation:none!important;}}
</style>
"""


def _esc(s: Any) -> str:
    t = "" if s is None else str(s)
    return (t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace('"', "&quot;").replace("'", "&#x27;"))


def md(html_str: str, target=None) -> None:
    (target or st).markdown(html_str, unsafe_allow_html=True)


def sec(title: str) -> None:
    md(f"<div class='sec'>{_esc(title)}</div>")


def note(text: str, target=None) -> None:
    md(f"<div class='note'>{_esc(text)}</div>", target)


def warnbox(text: str, target=None) -> None:
    md(f"<div class='warnbox'>{_esc(text)}</div>", target)


def _kpi_txt(v: Any, empty: str = "—") -> str:
    """Display text for a KPI value: never the literals None / NaN / nan."""
    if v is None:
        return empty
    try:
        if isinstance(v, (float, np.floating)) and not np.isfinite(float(v)):
            return empty
        if pd.isna(v):
            return empty
    except Exception:
        pass
    s = str(v).strip()
    return empty if (not s or s.lower() in ("none", "nan", "nat", "<na>")) else s


def kpi_html(label: str, value: Any, sub: str = "", tone: str = "") -> str:
    val = _kpi_txt(value)
    if val == "—" and tone == "good":
        tone = ""                                 # don't paint empty/placeholder values green
    return (f"<div class='kpi {tone}'><div class='kpi-lbl'>{_esc(label)}</div>"
            f"<div class='kpi-val'>{_esc(val)}</div><div class='kpi-sub'>{_esc(_kpi_txt(sub, ''))}</div></div>")


def kpi_row(items: List[str]) -> None:
    """Items are finished HTML strings; built before entering the column context. Drops blanks/Nones."""
    items = [h for h in (items or []) if h and str(h).strip() and str(h).strip().lower() != "none"]
    if not items:
        return
    cols = st.columns(len(items))
    for col, h in zip(cols, items):
        col.markdown(h, unsafe_allow_html=True)


def hero_html(chip: str, color: str, age: str, text: str) -> str:
    return (f"<div class='hero' style='--hc:{color}'><div class='hero-chip'>{_esc(chip)}</div>"
            f"<div class='hero-age'>{_esc(age)}</div><div class='hero-text'>{_esc(text)}</div></div>")


def card_html(c: Dict[str, str]) -> str:
    v = c.get("verdict", "neutral")
    return (f"<div class='acard {v}'><div class='acard-hd'><span>{_esc(c['title'])}</span><span>{_esc(v)}</span></div>"
            f"<div class='acard-st'>{_esc(c['state'])}</div><div class='acard-now'>{_esc(c['now'])}</div>"
            f"<div class='acard-mean'>{_esc(c['meaning'])}</div></div>")


def card_grid(cards: List[Dict[str, str]], ncol: int = 3) -> None:
    htmls = [card_html(c) for c in cards]
    cols = st.columns(ncol)
    for i, h in enumerate(htmls):
        cols[i % ncol].markdown(h, unsafe_allow_html=True)


def pct(x, d: int = 0) -> str:
    return "—" if x is None or not np.isfinite(_n(x, np.nan)) else f"{float(x) * 100:.{d}f}%"


def show_df(df: pd.DataFrame, height: Optional[int] = None, **kw) -> None:
    args = {"hide_index": True, **kw}
    if height:
        args["height"] = height
    try:
        st.dataframe(df, width="stretch", **args)
    except TypeError:
        st.dataframe(df, use_container_width=True, **args)


def show_chart(ch) -> None:
    try:
        st.altair_chart(ch, width="stretch")
    except TypeError:
        st.altair_chart(ch, use_container_width=True)


def _alt(ch, height: int = 220):
    return (ch.properties(height=height, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=C_MUTED, titleColor=C_MUTED, gridColor="rgba(245,166,35,0.08)",
                            domainColor="rgba(245,166,35,0.22)", labelFont="Fira Code, monospace", titleFont="Fira Code, monospace",
                            labelFontSize=10, titleFontSize=10)
            .configure_legend(labelColor=C_MUTED, titleColor=C_MUTED, labelFont="Fira Code, monospace", titleFont="Fira Code, monospace")
            .configure_title(color=C_ACCENT, font="Orbitron, sans-serif", fontSize=11, anchor="start"))


def line_chart(df: pd.DataFrame, x: str, ys: List[str], height: int = 200, title: str = "",
               colors: Optional[List[str]] = None, y_fmt: str = "") -> None:
    long = df[[x] + ys].melt(x, var_name="series", value_name="value").dropna()
    enc_y = alt.Y("value:Q", title=None, axis=alt.Axis(format=y_fmt) if y_fmt else alt.Axis())
    ch = alt.Chart(long, title=title).mark_line(strokeWidth=1.6).encode(
        x=alt.X(f"{x}:{'T' if np.issubdtype(df[x].dtype, np.datetime64) else 'Q'}", title=None),
        y=enc_y,
        color=alt.Color("series:N", scale=alt.Scale(domain=ys, range=(colors or [C_ACCENT, C_BLUE, C_GREEN, C_RED, C_MUTED, C_ACCENT2])[:len(ys)]),
                        legend=alt.Legend(orient="top", title=None) if len(ys) > 1 else None),
        tooltip=[x, "series", alt.Tooltip("value:Q", format=".3f")])
    show_chart(_alt(ch, height))


def rail_chart(dates: pd.Series, states: pd.Series, flags: Optional[pd.Series] = None, height: int = 124,
               title: str = "") -> None:
    """One cell per session, colored by state (ordinal x avoids temporal x2 quirks)."""
    d = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates)).dt.strftime("%Y-%m-%d").values,
                      "state": pd.Series(states).astype(str).values})
    d["i"] = np.arange(len(d))
    if flags is not None:
        d.loc[np.asarray(flags, dtype=float) > 0, "state"] = "LARGE DAY"
    cmap = {**REGIME_COLOR, "LARGE DAY": C_RED, "ACTIVE": "#5a2a24", "QUIET": "#1e3a2f"}
    doms = [s for s in cmap if s in set(d["state"])]
    ticks = d["i"][:: max(1, len(d) // 6)].tolist()
    ch = alt.Chart(d, title=title).mark_rect().encode(
        x=alt.X("i:O", title=None, axis=alt.Axis(values=ticks, labelExpr=f"{json.dumps(dict(zip(d['i'].astype(str), d['date'])))}[datum.value]",
                                                  labelAngle=0, ticks=False)),
        color=alt.Color("state:N", scale=alt.Scale(domain=doms, range=[cmap[s] for s in doms]),
                        legend=alt.Legend(orient="right", title=None)),
        tooltip=["date", "state"])
    show_chart(_alt(ch, height))


# ═══════════════════════════════════════════════════════════════════════════
#  SETTINGS + COMPUTE ORCHESTRATION
# ═══════════════════════════════════════════════════════════════════════════

def _secret(name: str) -> Optional[str]:
    try:
        v = st.secrets.get(name)  # type: ignore[attr-defined]
        if v:
            return str(v)
    except Exception:
        pass
    v = os.getenv(name)
    return v if v and v.strip() not in ("", "***", "YOUR_API_KEY") else None


# Cloud mode (LAB_CLOUD = "1" in Streamlit Cloud's Secrets, or the environment): the hosted dashboard. Its disk is
# wiped on every restart, and building ledgers takes minutes and a lot of memory, so the tabs that build or need the
# ledgers, and the trade log, are left out. Everything else runs as it does locally.
CLOUD_HIDE = {"Bull spreads", "Bear spreads"}


def lab_cloud() -> bool:
    v = _secret("LAB_CLOUD")
    return bool(v) and str(v).strip().lower() not in ("0", "false", "no", "off")


def lab_tabs(names: Sequence[str]) -> Dict[str, Any]:
    """st.tabs for the names this deployment shows, keyed by name (cloud mode leaves CLOUD_HIDE out)."""
    keep = [n for n in names if not (lab_cloud() and n in CLOUD_HIDE)]
    return dict(zip(keep, st.tabs(keep)))


def sidebar() -> Dict[str, Any]:
    sb = st.sidebar
    md(f"<div class='mast-title' style='font-size:.9rem'>{_esc(APP_TITLE.upper())}</div>", sb)
    env_key = _secret("MASSIVE_API_KEY") or _secret("POLYGON_API_KEY")
    default_src = (os.getenv("LAB_SOURCE") or ("massive" if env_key else "yahoo")).lower()
    options = ["massive", "yahoo", "demo"]
    source = sb.radio("Data source", options, index=options.index(default_src) if default_src in options else 1,
                      format_func={"massive": "Massive (API key)", "yahoo": "Yahoo daily bars",
                                   "demo": "Demo (synthetic)"}.get, horizontal=False)
    key = None
    if source == "massive":
        if env_key:                                  # never put a stored key into a widget: its value goes to the browser
            sb.caption("Massive key: from Secrets / the environment.")
            key = sb.text_input("Use a different Massive key (optional)", value="", type="password") or env_key
        else:
            key = sb.text_input("Massive API key", value="", type="password") or None
        if not key:
            sb.warning("Add a key, or switch to Yahoo / Demo.")
    strip = True
    if source == "demo":
        strip = sb.checkbox("Demo chains without quotes (like Options Starter)", value=True)

    sb.markdown("---")
    sb.caption("Universe · Massive daily parquet (primary) · CSV overlay optional")
    with sb.expander("Universe filters (Luk-ish CS + all lev ETFs)", expanded=False):
        st.number_input("Price floor ($)", 1.0, 50.0, float(UNI_DEFAULTS["px_min"]), 1.0, key="uni_f_px_min",
                        help="US common stocks only. Leveraged ETFs keep a $1 floor.")
        st.number_input("ADV shares (20d)", 0.0, 5e6, float(UNI_DEFAULTS["adv_shares"]), 50_000.0, key="uni_f_adv_shares",
                        help="Luk Premarket uses 500K; membership default is looser.")
        st.number_input("Dollar ADV ($M, 20d)", 0.0, 500.0, float(UNI_DEFAULTS["adv_dollar_m"]), 1.0, key="uni_f_adv_dollar_m",
                        help="Luk Premarket day pxvol is $50M; membership default $5M.")
        st.number_input("ADR% floor (20d)", 0.0, 20.0, float(UNI_DEFAULTS["adr_min"]), 0.5, key="uni_f_adr_min",
                        help="Mean high/low − 1 over 20 sessions. Luk vol1w default 3.5%.")
        st.number_input("Mcap floor ($M, when known)", 0.0, 1e5, float(UNI_DEFAULTS["mcap_min_m"]), 50.0, key="uni_f_mcap_min_m",
                        help="Soft: unknowns are kept if price/ADV/ADR pass.")
        st.checkbox("Include all leveraged ETFs Massive lists", value=True, key="uni_f_include_lev_etf",
                    help="ETF/ETN reference rows whose name matches 2x/3x/UltraPro/Direxion Daily/…")
    uni_prm = uni_filter_params()
    uni_status, uni_name = "", ""
    uni: Optional[pd.DataFrame] = None
    rebuild = refresh_30m = False
    c_uni = sb.columns(2)
    if source == "massive" and key:
        rebuild = c_uni[0].button("Rebuild Universe", help="Daily Massive snapshot → data/universe.parquet (CS filters + lev ETFs).")
        refresh_30m = c_uni[1].button("Refresh bars (30m)", help="Refetch daily bars for the current list only — does not re-filter.")
    elif source == "massive":
        sb.warning("Massive key required to build data/universe.parquet.")
    # Optional CSV overlay / Yahoo-demo primary
    ups = sb.file_uploader("CSV overlay / Yahoo universe", type=["csv"], accept_multiple_files=True,
                           help="With Massive: optional watchlist/highlight overlay (adds names, marks overlay). "
                                "With Yahoo/demo: primary universe CSV (Tickers.csv etc. still auto-load).")
    overlay_raw, overlay_name = None, ""
    if ups and not (source == "massive" and key):
        uni = combine_universes([read_universe(u.getvalue(), u.name) for u in ups])
        uni_name = ups[0].name if len(ups) == 1 else f"{len(ups)} files"
    elif ups and source == "massive" and key:
        overlay_raw, overlay_name = ups[0].getvalue(), ups[0].name
    if source == "massive" and key:
        prog = sb.empty()
        try:
            if rebuild:
                with st.spinner("Rebuilding Massive universe…"):
                    pbar = prog.progress(0.0, text="Universe")
                    uni, uni_status = ensure_massive_universe(key, uni_prm, force=True, progress=pbar)
                    pbar.empty()
            else:
                cur = load_universe_parquet()
                if cur is None or universe_is_stale(cur):
                    with st.spinner("Universe missing/stale — building from Massive…"):
                        pbar = prog.progress(0.0, text="Universe")
                        uni, uni_status = ensure_massive_universe(key, uni_prm, force=False, progress=pbar)
                        pbar.empty()
                else:
                    uni, uni_status = cur, f"loaded asof {universe_asof(cur)}"
        except Exception as e:
            prog.empty()
            sb.error(f"Universe build failed: {type(e).__name__}: {e}")
            cur = load_universe_parquet()
            if cur is not None:
                uni, uni_status = cur, f"using prior parquet ({universe_asof(cur)})"
            else:
                p = find_default_universe()
                uni = read_universe(p.read_bytes(), p.name) if p is not None else demo_universe()
                uni_name = p.name if p is not None else "demo fallback"
                uni_status = "fallback after build error"
        else:
            prog.empty()
        if uni is not None:
            if overlay_raw:
                uni = overlay_universe_csv(uni, overlay_raw, overlay_name)
                uni_status += f" + overlay {overlay_name}"
            else:
                uni = overlay_universe_csv(uni, None)
            uni_name = f"universe.parquet ({universe_asof(uni) or 'n/a'})"
    if uni is None:
        p = find_default_universe()
        if p is not None:
            uni, uni_name = read_universe(p.read_bytes(), p.name), p.name
        else:
            uni, uni_name = demo_universe(), "built-in demo list"
        uni = overlay_universe_csv(uni, None)
    uni = merge_themes(uni)
    up_bc = sb.file_uploader("Barchart options view CSV (optional)", type=["csv"], key="bc_up",
                             help="A Barchart export with Implied Volatility, IV Percentile, IV/HV, options volume and "
                                  "Earnings Date. Drives the shares-or-options call in the Screener. Columns already in "
                                  "the universe CSV, or a barchart_view.csv next to the app, work too.")
    try:
        uni = merge_barchart(uni, read_universe(up_bc.getvalue(), up_bc.name) if up_bc is not None else None)
    except Exception:
        pass
    n_bc = int(uni["bc_iv_pctl"].notna().sum()) if "bc_iv_pctl" in uni else 0
    if n_bc:
        sb.caption(f"Barchart options columns found for {n_bc} names.")
    limit = sb.number_input("Use first N names (0 = all)", min_value=0, value=0, step=25)
    if limit:
        uni = uni.head(int(limit))
    n_cs = int((uni["kind"] == "CS").sum()) if "kind" in uni.columns else len(uni)
    n_etf = int((uni["kind"] == "LEV_ETF").sum()) if "kind" in uni.columns else 0
    sb.caption(f"{len(uni)} names from {uni_name}" + (f" · {n_cs} CS · {n_etf} lev ETF" if n_etf or "kind" in uni.columns else ""))
    if uni_status:
        sb.caption(uni_status)
    # Highlights the dashboard already pulled (prior rerun session state)
    hits = universe_highlights()
    if hits:
        uni = uni.copy()
        uni["highlight"] = uni["ticker"].isin(hits)
    elif "highlight" not in uni.columns:
        uni = uni.copy()
        uni["highlight"] = False
    with sb.expander("Universe view (highlights)", expanded=False):
        show = uni.copy()
        if hits:
            st.caption(f"{int(show['highlight'].sum())} names currently in Brief / Luk / War Room / Flow")
            top_h = show[show["highlight"]].head(40)
            if len(top_h):
                cols = [c for c in ("ticker", "kind", "last", "adr20", "theme", "overlay") if c in top_h.columns]
                show_df(top_h[cols], height=min(280, 40 + 28 * len(top_h)))
        else:
            st.caption("No Brief/Luk/War Room/Flow pulls yet this session — open those tabs or War Room Build.")
        st.caption(f"Parquet: {UNI_FILE if UNI_FILE.exists() else (UNI_FILE_FALLBACK if UNI_FILE_FALLBACK.exists() else 'not built')}")

    sb.markdown("---")
    drop_partial = sb.checkbox("Drop today's unfinished bar before 16:15 ET", value=True)
    literal = sb.checkbox("Paper-literal alpha formulas (dollar terms)", value=False,
                          help="Off = price-neutral restatement (v2). On = the formulas exactly as published.")
    min_group = int(sb.number_input("Min names per industry group", min_value=2, value=5, step=1))
    vol_gate = sb.radio("Name cluster vol gate", ["absolute", "relative"], horizontal=True,
                        help="absolute: HV20 >= 55% on / < 40% cool (original). relative: own 1y HV20 percentile >= 90th on / < 60th cool.")
    drift = sb.radio("Strike/hit GBM drift", ["zero", "historical"], horizontal=True,
                     help="zero log drift is the neutral baseline; historical uses the 5y mean log return.")
    with sb.expander("Name filters and refuse list"):
        px_min = st.number_input("Min price", value=15.0, step=1.0)
        px_max = st.number_input("Max price", value=800.0, step=10.0)
        mcap_min = st.number_input("Min market cap (Market_Cap column)", value=2e9, step=1e8, format="%.0f")
        refuse_txt = st.text_input("Refuse list", value=", ".join(REFUSE_DEFAULT))
    refuse = {t.strip().upper() for t in refuse_txt.replace(";", ",").split(",") if t.strip()}
    kelly = kelly_rules_sidebar()
    with sb.expander("Optional outside data (free)"):
        fred_env = _secret("FRED_API_KEY")
        fred_key = st.text_input("FRED API key" + (" (using the stored one; type to override)" if fred_env else ""), value="",
                                 type="password", help="Free at fred.stlouisfed.org. Enables the FRED readings on Market > Climate.") or fred_env or None
        sec_ua = st.text_input("SEC contact (name and email)", value=_secret("SEC_USER_AGENT") or "",
                               help="SEC asks every client to identify itself. Enables revenue growth on Stocks > IPO leaders.") or None
    # Full cache clear vs list-only 30m bar refresh
    if sb.button("Refresh data"):
        clear_bar_store()
        _compute_store().clear()
        for k in ("calib", "debits", "flow"):
            st.session_state.pop(k, None)
    if refresh_30m:
        # Bars/flow for the current list only — do not rebuild parquet / re-filter
        clear_bar_store()
        store = _compute_store()
        for k in [k for k in list(store) if isinstance(k, tuple) and k and k[0] in ("alpha", "stack", "hits", "factors", "volchar")]:
            store.pop(k, None)
        for k in ("calib", "debits", "flow", "flow_names"):
            st.session_state.pop(k, None)
        st.session_state["_uni_bars_refreshed"] = time.time()
        sb.success("Bars cache cleared for a 30m list refresh (universe parquet unchanged).")
    return {"source": source, "key": key, "strip": strip, "uni": uni, "uni_name": uni_name,
            "uni_prm": uni_prm, "uni_status": uni_status,
            "drop_partial": drop_partial, "price_neutral": not literal, "min_group": min_group,
            "vol_gate": vol_gate, "drift": drift, "px_min": px_min, "px_max": px_max,
            "mcap_min": mcap_min, "refuse": refuse, "kelly": kelly, "fred_key": fred_key, "sec_ua": sec_ua}


@st.cache_resource(show_spinner=False)
def _compute_store() -> dict:
    return {}


def memo(key: Tuple, fn, capacity: int = 300):
    """LRU cache shared across reruns: entries used on every run stay; stale ones age out."""
    store = _compute_store()
    if key in store:
        val = store.pop(key)
        store[key] = val
        return val
    val = fn()
    store[key] = val
    while len(store) > capacity:
        store.pop(next(iter(store)))
    return val


def alpha_block(bars: Dict[str, pd.DataFrame], groups: Dict[str, str], pn: bool, min_group: int) -> Dict[str, Any]:
    P = panel_from_bars(bars)
    A = compute_alphas(P, groups, pn, min_group)
    fr = composite_frames(A)
    snap = alpha_snapshot(A, fr)
    vw_cov = float(P["vwap"].iloc[-1].notna().mean()) if len(P["vwap"]) else 0.0
    return {"P": {k: P[k] for k in ("open", "high", "low", "close", "volume", "vwap")}, "composite": fr["composite"],
            "cats": fr["cats"], "snap": snap, "asof": P["close"].index[-1], "vwap_cov": vw_cov}


def hits_block(uni: pd.DataFrame, bars, frames, bench_bars, vol_gate: str, drift: str) -> pd.DataFrame:
    df = build_hits(list(frames), bars, frames, drift)
    pframes = {}
    for p in ("SPY", "QQQ", "IWM", "SMH", "XLE", "XLF"):
        if p in bench_bars:
            pframes[p] = cluster_frame(bench_bars[p]["close"], 3.0, 0.55, 0.40, vol_gate=vol_gate)
    pdf = build_hits(list(pframes), bench_bars, pframes, drift)
    out = pd.concat([df, pdf], ignore_index=True) if len(pdf) else df
    return out


def hv20_of(bars: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    return {t: _n(np.log(df["close"]).diff().iloc[-20:].std() * math.sqrt(252), 0.3) for t, df in bars.items() if len(df) > 21}


def pick_hits(hits: pd.DataFrame, h: int, k: float, side: str, regime: str = "MATCH") -> pd.DataFrame:
    if hits is None or hits.empty:
        return pd.DataFrame(columns=["t"])
    m = (hits["h"] == h) & (np.isclose(hits["k"], k)) & (hits["side"] == side) & (hits["regime"] == regime)
    return hits[m].set_index("t")
NAR_RISK_OFF = {"GROWTH SCARE", "HAWKISH", "RISK PREMIUM UP", "FLIGHT TO SAFETY"}


# ---- Narrative charts tab (CMT conventions) --------------------------------------------------------------------------
# Colors validated with the dataviz palette checker on the #09090e surface: copper + violet for moving averages (all
# pairs), blue + copper for two-series comparisons, blue <-> red with a gray midpoint for every diverging encoding
# (blue = tailwind for stocks / relationship holding, red = headwind / relationship broken). Price lines are ink.
NC_MA50, NC_MA200, NC_A, NC_B = "#c97d1e", "#9085e9", "#5b8dee", "#c97d1e"
NC_YEXT = 50


def _nc_xscale(dom=None):
    """Panes share the time axis by carrying the same session range in a full-range layer (an explicit numeric domain
    does not survive Streamlit's Arrow serialization of datetime columns)."""
    return alt.Scale(nice=False)


def _nc_x(dom, axis: bool = True):
    return alt.X("date:T", title=None, scale=_nc_xscale(dom),
                 axis=alt.Axis(format="%b %y", labelAngle=0, grid=False, tickCount=7) if axis else None)


def _nc_legend(items: List[Tuple[str, str, str]]) -> str:
    """Shared legend line for small multiples: (label, color, 'line'|'dash'|'box')."""
    out = []
    for lab_, col, kind in items:
        if kind == "box":
            sw = f"<span style='display:inline-block;width:12px;height:10px;background:{col};opacity:.75;margin-right:6px'></span>"
        else:
            st_ = "dashed" if kind == "dash" else "solid"
            sw = f"<span style='display:inline-block;width:18px;border-top:2px {st_} {col};margin:0 6px 3px 0'></span>"
        out.append(f"<span style='margin-right:18px;white-space:nowrap'>{sw}{_esc(lab_)}</span>")
    return f"<div class='note' style='margin:.1rem 0 .3rem 0'>{''.join(out)}</div>"


def _nc_lines(d: pd.DataFrame, cols: List[str], colors: List[str], title: str, dom=None, log: bool = False,
              rules: Optional[List[Tuple[float, bool]]] = None, dash: Optional[Dict[str, List[int]]] = None,
              fmt: str = ".2f", legend: bool = False, y_title: Optional[str] = None, widths: Optional[Dict[str, float]] = None):
    """Multi-line chart with a nearest-session hover rule that shows every series (one y-axis, fixed series order)."""
    t = d[cols].copy()
    t.index.name = "date"
    t = t.reset_index()
    long = t.melt("date", cols, "series", "value").dropna()
    dom = dom or (t["date"].iloc[0], t["date"].iloc[-1])
    xs = _nc_x(dom)
    vals = long["value"]
    if log and len(vals) and vals.min() > 0:
        ys = alt.Scale(type="log", domain=[float(vals.min()) * 0.985, float(vals.max()) * 1.015], nice=False)
    else:
        ys = alt.Scale(zero=False, nice=True)
    dash, widths = dash or {}, widths or {}
    lines = alt.Chart(long, title=title).mark_line().encode(
        x=xs, y=alt.Y("value:Q", scale=ys, title=y_title, axis=alt.Axis(minExtent=NC_YEXT, maxExtent=NC_YEXT, tickCount=5)),
        color=alt.Color("series:N", sort=cols, scale=alt.Scale(domain=cols, range=colors),
                        legend=alt.Legend(orient="top", title=None, labelFontSize=11) if legend else None),
        strokeDash=alt.StrokeDash("series:N", sort=cols, scale=alt.Scale(domain=cols, range=[dash.get(c_, [1, 0]) for c_ in cols]), legend=None),
        strokeWidth=alt.StrokeWidth("series:N", sort=cols, scale=alt.Scale(domain=cols, range=[widths.get(c_, 1.5) for c_ in cols]), legend=None))
    layers = [lines]
    for v, solid in rules or []:
        layers.append(alt.Chart(pd.DataFrame({"v": [v]})).mark_rule(color=C_MUTED, strokeWidth=1, strokeDash=[1, 0] if solid else [3, 3])
                      .encode(y="v:Q"))
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    layers.append(alt.Chart(t).mark_rule(color=C_MUTED, strokeWidth=1).encode(
        x=xs, opacity=alt.condition(hover, alt.value(0.7), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d")] + [alt.Tooltip(f"{c_}:Q", format=fmt) for c_ in cols]).add_params(hover))
    return alt.layer(*layers)
LA_K = 50                                # look-alikes per name
VX_K, VX_SIM, VX_MATRIX, VX_LABELS = 6, 8, 60, 10


def _growth_chart(fs: np.ndarray, g: np.ndarray, marks: Dict[str, float], title: str) -> None:
    d = pd.DataFrame({"f": fs * 100, "growth": g}).replace([np.inf, -np.inf], np.nan).dropna()
    if d.empty:
        return
    line = alt.Chart(d, title=title).mark_line(color=C_ACCENT, strokeWidth=1.8).encode(
        x=alt.X("f:Q", title="stake, % of bankroll"), y=alt.Y("growth:Q", title="expected log growth per bet"))
    m = pd.DataFrame([{"f": v * 100, "label": k} for k, v in marks.items() if v is not None and np.isfinite(v)])
    rules = alt.Chart(m).mark_rule(strokeDash=[4, 3]).encode(
        x="f:Q", color=alt.Color("label:N", scale=alt.Scale(range=[C_MUTED, C_BLUE, C_GREEN]), legend=alt.Legend(orient="top", title=None)))
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=C_MUTED, opacity=0.4).encode(y="y:Q")
    show_chart(_alt(line + rules + zero, 300))


def _final_kpis(f_full: float, k: float, f_after: float, f_final: float, dollars: float, unit_label: str, unit_count: Any) -> None:
    kpi_row([kpi_html("Full Kelly", pct(f_full, 2), "point estimate, no haircut"),
             kpi_html("Uncertainty shrink", f"{k:.2f}", "Baker-McHale factor, 1 = no estimation risk"),
             kpi_html("After multiplier", pct(f_after, 2), "shrunk x multiplier x regime"),
             kpi_html("Final stake", pct(f_final, 2), "after the per-trade loss cap", "good" if f_final > 0 else "bad"),
             kpi_html(unit_label, f"${dollars:,.0f}", f"{unit_count}")])


def kelly_rules_sidebar() -> Dict[str, Any]:
    """Bankroll and sizing rules live in the sidebar so stock and option sizing share them."""
    with st.sidebar.expander("Kelly rules (stock and option sizing)"):
        bankroll = st.number_input("Bankroll ($)", min_value=1000.0, value=100000.0, step=5000.0, key="k_bank")
        frac = st.slider("Kelly multiplier", 0.05, 1.0, 0.5, 0.05, key="k_frac",
                         help="Applied after the uncertainty shrink. Half Kelly keeps about 3/4 of full-Kelly growth with half the volatility.")
        max_loss = st.number_input("Max loss per trade, % of bankroll", 0.1, 25.0, 2.0, 0.1, key="k_maxloss") / 100.0
        sleeve = st.number_input("Debit sleeve cap, % of bankroll", 1.0, 100.0, 20.0, 1.0, key="k_sleeve") / 100.0
        haircut = st.number_input("Regime haircut", 0.0, 1.0, 0.5, 0.05, key="k_reg",
                                  help="Multiplier while the climate chip is CRISIS or the SPY cluster is ACTIVE.")
        drift_src = st.radio("Edge source", ["calibration", "zero", "historical"], key="k_drift",
                             format_func={"calibration": "Composite bucket (calibration)", "zero": "None (zero drift)",
                                          "historical": "Name's own past drift"}.get)
        if st.button("Run calibration", key="k_cal_go",
                     help="Maps the alpha composite's percentile to what followed over the next 5 sessions (next-open "
                          "entry, 260-session warm-up, 3% up-before-down barrier). Kelly, Strategy lab and Thesis read it."):
            st.session_state["calib_req"] = True
        cal_note = st.empty()                    # filled in by main() once the alpha panel exists
        vol_src = st.radio("Scenario vol (spreads)", ["HV20", "ATM IV"], key="k_vol", horizontal=True)
        cond = st.radio("History used", ["ALL", "MATCH"], key="k_cond", horizontal=True,
                        help="MATCH keeps only windows that began in the current cluster state.")
        bcond_on = st.checkbox("Scale by the Brief's market condition", False, key="k_bcond",
                               help="Full size in STRONG, half in PULLBACK and CHOPPY, quarter in BOUNCING and WEAK (the "
                                    "Brief's rule).")
        dd_on = st.checkbox("Drawdown constraint", True, key="k_ddon",
                            help="Busseti-Ryu-Boyd: P(wealth ever falls to alpha) <= beta if this bet were repeated.")
        alpha = st.number_input("Drawdown floor (alpha)", 0.3, 0.95, 0.70, 0.05, key="k_alpha", disabled=not dd_on)
        beta = st.number_input("Probability limit (beta)", 0.01, 0.5, 0.10, 0.01, key="k_beta", disabled=not dd_on)
    return {"bankroll": bankroll, "frac": frac, "max_loss": max_loss, "sleeve": sleeve, "haircut": haircut,
            "drift_src": drift_src, "vol_src": vol_src, "cond": cond, "dd": (alpha, beta) if dd_on else None,
            "bcond": bcond_on, "cal_note": cal_note}


def _kelly_ctx(cfg, ab, bars, bench_bars, frames, clim, mand) -> Dict[str, Any]:
    r = dict(cfg["kelly"])
    sticky = str(clim["h"]["sticky"]) if clim else "n/a"
    spy_cl = mand["last"]["cluster"] if mand else "n/a"
    hot = sticky == "CRISIS" or spy_cl == "ACTIVE"
    calib = st.session_state.get("calib")
    cal_ok = bool(calib and "res" in calib and "error" not in calib["res"])
    drift_src, cond = r["drift_src"], r["cond"]

    def scen(tk, h, vol, comp):
        ohlc = bars.get(tk) if tk in bars else bench_bars.get(tk)
        if ohlc is None:
            return None, (0.0, 0.0, "")
        mu, se, lab = signal_drift(calib, comp, h) if drift_src == "calibration" else (0.0, 0.0, "")
        sc = path_scenarios(ohlc, h, vol, mu, "historical" if drift_src == "historical" else "zero", frames.get(tk), cond)
        return sc, (mu, se, lab)

    regime_mult = r["haircut"] if hot else 1.0
    bc_now, bc_mult = "", 1.0
    if r.get("bcond") and ab is not None and "SPY" in bench_bars:
        try:
            P_ = ab["P"]
            mc = memo(("kelly_bcond", str(P_["close"].index[-1]), P_["close"].shape[1], sticky),
                      lambda: market_condition(bench_bars["SPY"]["close"], P_["close"], P_["volume"], sticky))
            bc_now, bc_mult = mc["cond"], BRIEF_RISK_MULT[mc["risk"]]
            regime_mult = min(regime_mult, bc_mult)
        except Exception:
            pass
    r.update({"sticky": sticky, "spy_cl": spy_cl, "hot": hot or bc_mult < 1.0, "regime_mult": regime_mult,
              "bcond_now": bc_now, "bcond_mult": bc_mult,
              "calib": calib, "cal_ok": cal_ok, "snap": ab["snap"] if ab else pd.DataFrame(), "scen": scen})
    return r


def _kelly_header(ctx, budget_label: str, budget: float) -> None:
    calib, cal_ok = ctx["calib"], ctx["cal_ok"]
    kpi_row([
        kpi_html("Regime multiplier", f"{ctx['regime_mult']:.2f}", f"climate {ctx['sticky']}, SPY cluster {ctx['spy_cl']}"
                 + (f", Brief {ctx['bcond_now']} ({ctx['bcond_mult']:.2f})" if ctx.get("bcond_now") else ""),
                 "warn" if ctx["hot"] else "good"),
        kpi_html("Edge source", {"calibration": "calibration", "zero": "none", "historical": "own drift"}[ctx["drift_src"]],
                 (f"horizon {calib['res']['meta']['horizon']}, entry {calib['res']['meta']['entry']}" if cal_ok
                  else "press Run calibration under Kelly rules, or edges are zero") if ctx["drift_src"] == "calibration" else "no signal input",
                 "" if (ctx["drift_src"] != "calibration" or cal_ok) else "bad"),
        kpi_html("Per-trade loss cap", pct(ctx["max_loss"], 1), f"${ctx['bankroll'] * ctx['max_loss']:,.0f}"),
        kpi_html(budget_label, pct(budget, 0), f"${ctx['bankroll'] * budget:,.0f}"),
    ])
    note("Bankroll, multiplier, caps and the edge source are set under 'Kelly rules' in the sidebar.")
    if ctx["drift_src"] == "calibration" and not cal_ok:
        warnbox("No calibration in this session, so every edge is zero and Kelly will usually say 'no edge'. "
                "Press Run calibration under Kelly rules in the sidebar.")


def _kelly_single(ctx, cfg, bars, bench_bars, hvs, kinds, tag) -> None:
    bankroll, frac, max_loss, regime_mult, dd, snap, scen = (ctx[k] for k in ("bankroll", "frac", "max_loss", "regime_mult", "dd", "snap", "scen"))
    # ---- single opportunity --------------------------------------------------
    sec("Size one opportunity as it appears")
    kind = kinds[0] if len(kinds) == 1 else st.radio("Type", kinds, horizontal=True, key=f"k_kind_{tag}")
    if kind == "Binary payoff":
        c = st.columns(3)
        p = c[0].number_input("Win probability", 0.01, 0.99, 0.55, 0.01, key="k_bp")
        b = c[1].number_input("Net payout per $1 risked", 0.05, 50.0, 1.0, 0.05, key="k_bb")
        n_obs = c[2].number_input("Observations behind p (0 = known exactly)", 0, 100000, 100, 10, key="k_bn")
        f, k, fs = binary_shrink(p, b, n_obs) if n_obs else (kelly_binary(p, b), 1.0, kelly_binary(p, b))
        f_after = fs * frac * regime_mult
        f_fin = min(f_after, max_loss)
        _final_kpis(f, k, f_after, f_fin, bankroll * f_fin, "Stake", f"loss if it fails ${bankroll * f_fin:,.0f}")
        fs_grid = np.linspace(0, min(0.99, max(3 * f, 0.05)), 200)
        g = p * np.log1p(b * fs_grid) + (1 - p) * np.log1p(-fs_grid)
        _growth_chart(fs_grid, g, {"full Kelly": f, "after shrink x multiplier": f_after, "final": f_fin}, "Growth curve")
    elif kind == "Stop / target trade":
        c = st.columns(4)
        p = c[0].number_input("P(target before stop)", 0.01, 0.99, 0.40, 0.01, key="k_tp")
        gain = c[1].number_input("Target, %", 0.1, 100.0, 8.0, 0.1, key="k_tg") / 100
        loss = c[2].number_input("Stop, %", 0.1, 50.0, 3.0, 0.1, key="k_tl") / 100
        n_obs = c[3].number_input("Observations behind p", 0, 100000, 60, 10, key="k_tn")
        f, k, fs = binary_shrink(p, gain, n_obs, loss) if n_obs else (kelly_two_outcome(p, gain, loss), 1.0, kelly_two_outcome(p, gain, loss))
        f_after = min(fs * frac * regime_mult, 1.0)
        f_fin = min(f_after, max_loss / loss)
        _final_kpis(f, k, f_after, f_fin, bankroll * f_fin, "Position", f"${bankroll * f_fin * loss:,.0f} at the stop")
        top = min(max(3 * f, 0.2), 0.99 / loss)
        fs_grid = np.linspace(0, top, 300)
        g = p * np.log1p(gain * fs_grid) + (1 - p) * np.log1p(-loss * fs_grid)
        _growth_chart(fs_grid, g, {"full Kelly": f, "after shrink x multiplier": f_after, "final": f_fin}, "Growth curve")
        note("This assumes only two outcomes. Use the stock table above for the full path model (gaps, time stops).")
    else:
        names = sorted(set(bars) | set(bench_bars))
        if not names:
            note("No price history loaded, so there is nothing to price a spread against.")
            return
        c = st.columns(5)
        tk = c[0].selectbox("Ticker", names, key="k_ctk")
        ohlc = bars.get(tk) if tk in bars else bench_bars.get(tk)
        S0 = float(ohlc["close"].iloc[-1])
        step_ = next((x for x in (0.5, 1.0, 2.5, 5.0, 10.0, 25.0) if x >= S0 * 0.006), 50.0)
        k1 = c[1].number_input("Long strike", 0.0, S0 * 3, float(round(S0 / step_) * step_), step_, key=f"k_k1_{tk}")
        k2 = c[2].number_input("Short strike", 0.0, S0 * 3, float(round(S0 * 1.05 / step_) * step_), step_, key=f"k_k2_{tk}")
        debit = c[3].number_input("Debit paid", 0.01, S0, max(0.05, round((k2 - k1) * 0.4, 2)), 0.05, key=f"k_db_{tk}")
        dte = int(c[4].number_input("Calendar DTE", 1, 120, 21, key="k_dte"))
        if k2 <= k1:
            warnbox("Short strike must be above the long strike.")
        else:
            h = max(1, int(round(dte * 252 / 365)))
            comp = _n(snap["composite"].get(tk), np.nan) if len(snap) else np.nan
            sc, (mu, se, lab) = scen(tk, h, hvs.get(tk, 0.3), comp)
            if sc is None:
                warnbox("Not enough history for scenarios.")
            else:
                res = kelly_with_uncertainty(lambda s: vertical_returns(s, S0, k1, k2, debit), sc, se, dd=dd)
                f_after = min(res["f_raw"] * res["shrink"] * frac * regime_mult, res["f_dd"])
                f_fin = min(f_after, max_loss)
                n_c = int(bankroll * f_fin // (debit * 100))
                _final_kpis(res["f_raw"], res["shrink"], f_after, f_fin, bankroll * f_fin, "Premium", f"{n_c} spreads")
                ST = S0 * np.exp(sc["C"][:, -1])
                kpi_row([kpi_html("P(profit at expiry)", pct(float(np.mean(ST > k1 + debit)))),
                         kpi_html("P(max value)", pct(float(np.mean(ST >= k2)))),
                         kpi_html("E[return] per $", f"{res['mean_R']:+.3f}", f"edge {pct(mu, 2)} over {h} sessions ({lab or 'no signal'})"),
                         kpi_html("Drawdown cap", (pct(res["f_dd"], 2) if res["f_raw"] > 0 else "n/a (no edge)") if dd else "off",
                                  f"n_eff {res['n_eff']:.0f}")])
                fs_grid = F_GRID[F_GRID <= min(0.99, max(3 * res["f_raw"], 0.05))]
                _growth_chart(fs_grid, growth_curve(res["R"], fs_grid),
                              {"full Kelly": res["f_raw"], "after shrink x multiplier": f_after, "final": f_fin}, "Growth curve")


SCREEN_PRESETS = {
    "FIP near the 8-week": {"sc_fip": "yes", "sc_near8_on": True, "sc_near8": 3.0, "sc_ma": "EMA", "sc_comp": 50},
    "RS leader on a pullback": {"sc_rs": "252-day or weekly", "sc_near8_on": True, "sc_near8": 6.0, "sc_e8up": True,
                                "sc_peer": 70, "sc_10gt20": True},
    "Quiet accumulation": {"sc_quiet": True, "sc_no200": True, "sc_comp": 40},
    "Anchored VWAP setup, leader": {"sc_vw_setup": True, "sc_peer": 70, "sc_52w": 75},
    "Over the AVWAP from the high, RS leader": {"sc_vw_state": ["ABOVE BOTH"], "sc_rs": "252-day or weekly", "sc_peer": 70},
    "BoxTrader near an average": {"sc_box": True, "sc_10gt20": True},
    "TraderLion LaunchPad": {"sc_lp": "any LaunchPad", "sc_lp_recent": 5, "sc_lp_risk_on": True, "sc_lp_risk": 3.0,
                             "sc_lp_late": True, "sc_lp_r200": True, "sc_peer": 70},
    "TraderLion LaunchPad, group confirmed": {"sc_lp": "any LaunchPad", "sc_lp_recent": 5, "sc_lp_risk_on": True,
                                              "sc_lp_risk": 3.0, "sc_lp_late": True, "sc_lp_group": 4},
    "TraderLion Power of 3": {"sc_p3": True, "sc_lp_recent": 5, "sc_no200": True},
    "Options sleeve candidates": {"sc_veh": ["OPTIONS: call debit spread", "OPTIONS: put credit spread", "OPTIONS: long call",
                                             "SHARES + call spread"]},
    "Share sleeve candidates": {"sc_veh": ["SHARES (hold)", "SHARES (swing)", "SHARES + call spread"]},
}
SCREEN_DEFAULTS = {"sc_fip": "any", "sc_fip_share": 33, "sc_near8_on": False, "sc_near8": 3.0, "sc_ma": "EMA",
                   "sc_comp": 0, "sc_rs": "any", "sc_peer": 0, "sc_pocket": False, "sc_cm": False, "sc_box": False,
                   "sc_near1020": False, "sc_10gt20": False, "sc_no200": False, "sc_52w": 0, "sc_e8up": False,
                   "sc_cluster": "any", "sc_ttt": False, "sc_hv1": False, "sc_quiet": False, "sc_rvol": 0.0,
                   "sc_ud": 0.0, "sc_dvol": 0.0, "sc_ptouch": 0, "sc_refuse": True,
                   "sc_garp": [], "sc_dip": [], "sc_theme": [], "sc_ind": [],
                   "sc_rm": 0, "sc_beta": (-1.0, 4.0), "sc_obv": False, "sc_cmf": False, "sc_dtc": 100.0, "sc_svr": 1.0,
                   "sc_ins": False, "sc_news": -1.0, "sc_tr": [],
                   "sc_lp": "off", "sc_lp_recent": 0, "sc_lp_risk_on": False, "sc_lp_risk": 3.0, "sc_lp_late": False,
                   "sc_lp_r200": False, "sc_lp_group": 0, "sc_p3": False, "sc_hve": False, "sc_veh": [],
                   "sc_vw_state": [], "sc_vw_setup": False, "sc_vw_hi": -50.0,
                   **{f"sc_cat_{c}": 0 for c in CAT_ORDER}}


def fred_bundle(cfg, force: bool = False) -> Optional[Dict[str, pd.Series]]:
    """FRED series for the day: synthetic in demo; otherwise fetched once a day when a FRED key is set."""
    if cfg["source"] == "demo":
        return demo_macro()
    if not cfg.get("fred_key"):
        return None

    def build():
        out = {}
        start = (date.today() - timedelta(days=5 * 365)).isoformat()
        for sid, *_ in FRED_SERIES:
            try:
                out[sid] = fred_series(sid, cfg["fred_key"], start)
            except Exception as e:
                st.caption(f"{sid}: {type(e).__name__}")
        return out
    return memo(("fred", date.today().isoformat(), len(FRED_SERIES)), build)


# ═══════════════════════════════════════════════════════════════════════════
#  STOCKS > FILINGS & FLOWS, QUALITY; CALIBRATION > SYSTEM TESTS
# ═══════════════════════════════════════════════════════════════════════════

def flows_frame() -> Optional[pd.DataFrame]:
    """Per-ticker flows table + insider summary, if loaded this session."""
    fr = st.session_state.get("flows_res")
    if not fr:
        return None
    t = fr["table"].copy()
    ins = insider_summary(fr.get("insiders"))
    if len(ins):
        t = t.join(ins, how="left")
    for col in ("opp_buys", "routine_buys", "opp_buy_value"):
        if col in t:
            t[col] = t[col].fillna(0)
    return t


def turnover_regime(df: pd.DataFrame) -> pd.Series:
    """Medhat & Schmeling: short-term momentum in high-turnover names, reversal in low-turnover names."""
    if "turnover" not in df or "ret_1m" not in df:
        return pd.Series("", index=df.index)
    tv = df["turnover"].rank(pct=True)
    r1 = df["ret_1m"].rank(pct=True)
    lab = pd.Series("", index=df.index)
    lab[(tv >= 2 / 3) & (r1 >= 2 / 3)] = "ST momentum (high turnover winner)"
    lab[(tv >= 2 / 3) & (r1 <= 1 / 3)] = "ST momentum (high turnover loser)"
    lab[(tv <= 1 / 3) & (r1 <= 1 / 3)] = "ST reversal (low turnover loser)"
    lab[(tv <= 1 / 3) & (r1 >= 2 / 3)] = "ST reversal (low turnover winner)"
    return lab


# ═══════════════════════════════════════════════════════════════════════════
#  VRP DESK (AMERICAN). US equity and ETF options are American: they can be exercised early, so a short call can be
#  assigned the day before an ex-dividend date and a deep in-the-money short put once its time value is under the
#  interest on the strike. The desk prices every contract on a binomial tree with the name's discrete dividends and
#  the T-bill rate, backs the American IV out of the market's mark, and compares it with a HAR-RV forecast of the
#  volatility the stock will deliver over the option's life (the variance risk premium, VRP). Rich names get credit
#  spreads and condors, cheap names debit spreads and calendars; a simulator then trades the chosen structure through
#  paths built from the stock's own returns, with IV mean-reverting toward the forecast (the "correction"), under
#  several exit rules and a share delta hedge.
#  References: Cox, Ross & Rubinstein (1979) binomial; Hull's escrowed-dividend tree; Barone-Adesi & Whaley (1987);
#  Corsi (2009) HAR-RV; Goyal & Saretto (2009); Duan & Wei (2009) and Driessen, Maenhout & Vilkov (2009): the
#  implied-over-realized gap is mostly systematic, largest for index options.
# ═══════════════════════════════════════════════════════════════════════════

AV_STEPS = 150                     # tree steps for pricing and greeks
AV_IV_STEPS = 100                  # tree steps for backing IV out of marks
AV_RATE_DEFAULT = 0.04             # used when FRED isn't available
AV_ETFS = ("SPY", "QQQ", "IWM")
AV_DEMO_YIELD = {"SPY": 0.012, "QQQ": 0.006, "IWM": 0.011}


def _av_arr(*xs):
    return [np.atleast_1d(np.asarray(x, dtype=float)) for x in xs]


def av_div_pv(divs: Sequence[Tuple[float, float]], t: np.ndarray, T: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Present value at time t (years, one per contract) of the dividends with t < ex-date < T."""
    out = np.zeros(len(T))
    for tau, D in divs:
        live = (tau > t + 1e-12) & (tau < T - 1e-12)
        out += np.where(live, D * np.exp(-r * (tau - t)), 0.0)
    return out


def av_tree(S, K, T, sig, r, call, divs: Sequence[Tuple[float, float]] = (), N: int = AV_STEPS,
            american: bool = True, greeks: bool = False, with_euro: bool = False) -> Dict[str, np.ndarray]:
    """Cox-Ross-Rubinstein tree for a batch of contracts on one underlying, with discrete cash dividends (Hull: the
    tree is built on the stock less the present value of the dividends before expiry, and the dividends' present value
    is added back at each node for the exercise decision) and a continuous rate. `divs` = [(years to ex-date, cash)].
    Returns the price and, with greeks=True, delta, gamma (per $1) and theta (per calendar day) from the tree;
    with_euro=True also rolls the European value back on the same tree ("euro")."""
    S, K, T, sig, r = _av_arr(S, K, T, sig, r)
    m = max(len(S), len(K), len(T), len(sig), np.size(call))
    S, K, T, sig, r = (np.broadcast_to(x, (m,)).astype(float) for x in (S, K, T, sig, r))
    call = np.broadcast_to(np.asarray(call, bool), (m,))
    T = np.maximum(T, 1.0 / (365.0 * 24))
    sig = np.clip(sig, 1e-4, 5.0)
    dt = T / N
    u = np.exp(sig * np.sqrt(dt))
    d = 1.0 / u
    a = np.exp(r * dt)
    p = np.clip((a - d) / (u - d), 0.0, 1.0)
    disc = 1.0 / a
    zero = np.zeros(m)
    Sx = S - av_div_pv(divs, zero, T, r)
    lu = np.log(u)
    U = Sx[:, None] * np.exp(lu[:, None] * np.arange(-N, N + 1)[None, :])    # node prices: step i, node j at U[:, N - i + 2j]
    ST = U[:, 0::2]
    V = np.where(call[:, None], np.maximum(ST - K[:, None], 0.0), np.maximum(K[:, None] - ST, 0.0))
    Ve = V.copy() if (with_euro and american) else None
    keep = {}
    pu, pd_ = (disc * p)[:, None], (disc * (1.0 - p))[:, None]
    for i in range(N - 1, -1, -1):
        V = pu * V[:, 1:i + 2] + pd_ * V[:, 0:i + 1]
        if Ve is not None:
            Ve = pu * Ve[:, 1:i + 2] + pd_ * Ve[:, 0:i + 1]
        if american or (greeks and i <= 2):
            Si = U[:, N - i:N + i + 1:2]
            if divs:
                Si = Si + av_div_pv(divs, i * dt, T, r)[:, None]
            if american:
                ex = np.where(call[:, None], Si - K[:, None], K[:, None] - Si)
                V = np.maximum(V, ex)
            if greeks and i in (1, 2):
                keep[i] = (V.copy(), Si)
    out = {"price": V[:, 0]}
    if with_euro:
        out["euro"] = Ve[:, 0] if Ve is not None else V[:, 0]
    if greeks:
        V1, S1 = keep[1]
        V2, S2 = keep[2]
        out["delta"] = (V1[:, 1] - V1[:, 0]) / (S1[:, 1] - S1[:, 0])
        g_up = (V2[:, 2] - V2[:, 1]) / (S2[:, 2] - S2[:, 1])
        g_dn = (V2[:, 1] - V2[:, 0]) / (S2[:, 1] - S2[:, 0])
        out["gamma"] = (g_up - g_dn) / (0.5 * (S2[:, 2] - S2[:, 0]))
        out["theta"] = (V2[:, 1] - V[:, 0]) / (2 * dt) / 365.0
    return out


def av_bs(S, K, T, sig, r, call, pv_div=0.0) -> np.ndarray:
    """European price with a continuous rate and escrowed cash dividends (spot less their present value)."""
    S, K, T, sig, r, pv = _av_arr(S, K, T, sig, r, pv_div)
    Sx = np.maximum(S - pv, 1e-9)
    T = np.maximum(T, 1e-6)
    sig = np.maximum(sig, 1e-6)
    sq = sig * np.sqrt(T)
    d1 = (np.log(Sx / K) + (r + 0.5 * sig * sig) * T) / sq
    d2 = d1 - sq
    dk = K * np.exp(-r * T)
    c = Sx * _ncdf(d1) - dk * _ncdf(d2)
    return np.where(np.asarray(call, bool), c, c - Sx + dk)


def av_bs_iv(price, S, K, T, r, call, pv_div=0.0, lo: float = 0.005, hi: float = 5.0, iters: int = 60) -> np.ndarray:
    """European IV by vectorized bisection; NaN where the price is outside the no-arbitrage range."""
    price, S, K, T, r, pv = _av_arr(price, S, K, T, r, pv_div)
    m = max(len(price), len(S), len(K), len(T), np.size(call))
    price, S, K, T, r, pv = (np.broadcast_to(x, (m,)).astype(float) for x in (price, S, K, T, r, pv))
    call = np.broadcast_to(np.asarray(call, bool), (m,))
    a, b = np.full(m, lo), np.full(m, hi)
    f_lo = av_bs(S, K, T, a, r, call, pv) - price
    f_hi = av_bs(S, K, T, b, r, call, pv) - price
    ok = (f_lo <= 0) & (f_hi >= 0) & np.isfinite(price)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        f = av_bs(S, K, T, mid, r, call, pv) - price
        a = np.where(f < 0, mid, a)
        b = np.where(f >= 0, mid, b)
    return np.where(ok, 0.5 * (a + b), np.nan)


def av_american_iv(mark, S, K, T, r, call, divs: Sequence[Tuple[float, float]] = (), iv_guess=None,
                   N: int = AV_IV_STEPS, passes: int = 2) -> Dict[str, np.ndarray]:
    """American IV from a market mark: take out the early-exercise premium (American minus European, both on the
    same tree so the tree's own error cancels), invert the European price, and repeat at the new IV. The premium
    barely moves with IV, so two passes settle it. Returns the IV and the premium (NaN where the mark sits under the
    exercise value: a stale print, or no time value left)."""
    mark, S, K, T, r = _av_arr(mark, S, K, T, r)
    m = max(len(mark), len(S), len(K), len(T), np.size(call))
    mark, S, K, T, r = (np.broadcast_to(x, (m,)).astype(float) for x in (mark, S, K, T, r))
    call = np.broadcast_to(np.asarray(call, bool), (m,))
    pv = av_div_pv(divs, np.zeros(m), T, r)
    intrinsic = np.where(call, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
    sig = (np.asarray(iv_guess, float) if iv_guess is not None else np.full(m, np.nan))
    sig = np.broadcast_to(sig, (m,)).astype(float).copy()
    seed = av_bs_iv(mark, S, K, T, r, call, pv)
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.where(np.isfinite(seed), seed, 0.3))
    eep = np.zeros(m)
    for _ in range(passes):
        tr = av_tree(S, K, T, sig, r, call, divs, N, american=True, with_euro=True)
        eep = np.maximum(tr["price"] - tr["euro"], 0.0)
        new = av_bs_iv(mark - eep, S, K, T, r, call, pv)
        sig = np.where(np.isfinite(new), new, sig)
    bad = ~np.isfinite(mark) | (mark < intrinsic - 1e-9) | ~np.isfinite(av_bs_iv(mark - eep, S, K, T, r, call, pv))
    return {"iv": np.where(bad, np.nan, sig), "eep": np.where(bad, np.nan, eep), "intrinsic": intrinsic}


def av_baw(S, K, T, sig, r, q, call, iters: int = 25) -> np.ndarray:
    """Barone-Adesi & Whaley (1987) quadratic approximation for American options with a continuous yield q:
    vectorized, a few hundred times faster than a tree, for repricing thousands of simulated paths each day. Calls
    with no yield are European; puts with no rate are European."""
    S, K, T, sig, r, q = _av_arr(S, K, T, sig, r, q)
    m = max(len(S), len(K), len(T), len(sig), len(q), np.size(call))
    S, K, T, sig, r, q = (np.broadcast_to(x, (m,)).astype(float) for x in (S, K, T, sig, r, q))
    call = np.broadcast_to(np.asarray(call, bool), (m,))
    T = np.maximum(T, 1e-6)
    sig = np.maximum(sig, 1e-4)
    b = r - q
    sq = sig * np.sqrt(T)

    def gbs(s_, cp):
        d1 = (np.log(s_ / K) + (b + 0.5 * sig * sig) * T) / sq
        d2 = d1 - sq
        c = s_ * np.exp((b - r) * T) * _ncdf(d1) - K * np.exp(-r * T) * _ncdf(d2)
        p_ = K * np.exp(-r * T) * _ncdf(-d2) - s_ * np.exp((b - r) * T) * _ncdf(-d1)
        return np.where(cp, c, p_), d1

    euro, _ = gbs(S, call)
    Kr = 1.0 - np.exp(-r * T)
    Kr = np.where(Kr > 1e-10, Kr, 1e-10)
    Nn = 2 * b / (sig * sig)
    M = 2 * r / (sig * sig)
    out = euro.copy()
    # calls
    c_m = call & (b < r - 1e-12)
    if c_m.any():
        q2 = (-(Nn - 1) + np.sqrt((Nn - 1) ** 2 + 4 * M / Kr)) / 2
        q2i = (-(Nn - 1) + np.sqrt((Nn - 1) ** 2 + 4 * M)) / 2
        s_inf = K / (1 - 1 / np.where(q2i > 1 + 1e-9, q2i, 1 + 1e-9))
        h2 = -(b * T + 2 * sq) * K / np.maximum(s_inf - K, 1e-9)
        Si = K + (s_inf - K) * (1 - np.exp(h2))
        for _ in range(iters):
            cv, d1 = gbs(Si, np.ones(m, bool))
            rhs = cv + (1 - np.exp((b - r) * T) * _ncdf(d1)) * Si / q2
            bi = (np.exp((b - r) * T) * _ncdf(d1) * (1 - 1 / q2)
                  + (1 - np.exp((b - r) * T) * np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) / sq) / q2)
            Si = np.where(np.abs(1 - bi) > 1e-12, (K + rhs - bi * Si) / (1 - bi), Si)
            Si = np.maximum(Si, K * 1.000001)
        _, d1s = gbs(Si, np.ones(m, bool))
        A2 = (Si / q2) * (1 - np.exp((b - r) * T) * _ncdf(d1s))
        am_c = np.where(S < Si, euro + A2 * (S / Si) ** q2, S - K)
        out = np.where(c_m, am_c, out)
    # puts
    p_m = ~call & (r > 1e-10)
    if p_m.any():
        q1 = (-(Nn - 1) - np.sqrt((Nn - 1) ** 2 + 4 * M / Kr)) / 2
        q1i = (-(Nn - 1) - np.sqrt((Nn - 1) ** 2 + 4 * M)) / 2
        s_inf = K / (1 - 1 / q1i)
        h1 = (b * T - 2 * sq) * K / np.maximum(K - s_inf, 1e-9)
        Si = s_inf + (K - s_inf) * np.exp(h1)
        for _ in range(iters):
            pv_, d1 = gbs(Si, np.zeros(m, bool))
            rhs = pv_ - (1 - np.exp((b - r) * T) * _ncdf(-d1)) * Si / q1
            bi = (-np.exp((b - r) * T) * _ncdf(-d1) * (1 - 1 / q1)
                  - (1 + np.exp((b - r) * T) * np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) / sq) / q1)
            Si = np.where(np.abs(1 + bi) > 1e-12, (K - rhs + bi * Si) / (1 + bi), Si)
            Si = np.clip(Si, 1e-6, K * 0.999999)
        _, d1s = gbs(Si, np.zeros(m, bool))
        A1 = -(Si / q1) * (1 - np.exp((b - r) * T) * _ncdf(-d1s))
        am_p = np.where(S > Si, euro + A1 * (S / Si) ** q1, K - S)
        out = np.where(p_m, am_p, out)
    intr = np.where(call, np.maximum(S - K, 0), np.maximum(K - S, 0))
    return np.maximum(out, intr)


def av_yield_equiv(S: float, divs: Sequence[Tuple[float, float]], T, r: float) -> np.ndarray:
    """The continuous yield that takes the same present value of dividends out of the stock before T."""
    T = np.atleast_1d(np.asarray(T, float))
    pv = av_div_pv(divs, np.zeros(len(T)), T, np.full(len(T), r))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = -np.log(np.clip(1 - pv / S, 1e-6, None)) / np.maximum(T, 1e-6)
    return np.where(np.isfinite(q), q, 0.0)


def av_rate(cfg) -> Tuple[float, str]:
    """The 3-month T-bill (FRED DTB3, discount basis) as a continuously compounded rate, else the default."""
    if cfg.get("fred_key") and cfg.get("source") != "demo":
        try:
            s = memo(("av_dtb3", date.today().isoformat()),
                     lambda: fred_series("DTB3", cfg["fred_key"], (date.today() - timedelta(days=30)).isoformat()))
            if len(s):
                dsc = float(s.iloc[-1]) / 100.0
                rc = -math.log(max(1 - dsc * 91 / 360, 1e-6)) / (91 / 365)
                return rc, f"3-month T-bill {dsc:.2%} (FRED DTB3, {s.index[-1]:%b %d})"
        except Exception:
            pass
    return AV_RATE_DEFAULT, f"{AV_RATE_DEFAULT:.2%} assumed (no FRED key{' in demo' if cfg.get('source') == 'demo' else ''})"


def av_dividends(sym: str, source: str, key: Optional[str], spot: float, horizon_days: int = 400) -> pd.DataFrame:
    """Ex-dividend dates and cash amounts from today out to the horizon: the ones Massive has (declared), then the
    last recurring dividend carried forward at its frequency (projected). Demo: a plausible schedule."""
    today = date.today()
    end = today + timedelta(days=horizon_days)
    rows: List[Dict[str, Any]] = []
    if source == "demo":
        h = zlib.crc32(sym.encode())
        y = AV_DEMO_YIELD.get(sym, (0.005 + (h % 25) / 1000.0) if h % 5 in (0, 1) else 0.0)
        if y > 0:
            amt = round(spot * y / 4, 4)
            d0 = today + timedelta(days=int(h % 91))
            while d0 <= end:
                rows.append({"ex_date": d0, "amount": amt, "kind": "projected"})
                d0 += timedelta(days=91)
        return pd.DataFrame(rows, columns=["ex_date", "amount", "kind"])
    if source != "massive" or not key:
        return pd.DataFrame(columns=["ex_date", "amount", "kind"])
    raw = massive_get_all("/stocks/v1/dividends", {"ticker": sym, "ex_dividend_date.gte": (today - timedelta(days=400)).isoformat(),
                                                   "limit": 1000}, key, max_pages=2)
    reg = []
    for x in sorted(raw, key=lambda z: str(z.get("ex_dividend_date") or "")):
        try:
            ex = datetime.strptime(str(x.get("ex_dividend_date"))[:10], "%Y-%m-%d").date()
        except ValueError:
            continue
        amt = _n(x.get("cash_amount"), np.nan)
        if not np.isfinite(amt) or amt <= 0 or (x.get("currency") or "USD") != "USD":
            continue
        kind = str(x.get("distribution_type") or "")
        if ex > today:
            rows.append({"ex_date": ex, "amount": amt, "kind": "declared"})
        if kind in ("recurring", "") and int(_n(x.get("frequency"), 0)) > 0:
            reg.append((ex, amt, int(_n(x.get("frequency"), 4))))
    if reg:
        last_ex, amt, freq = reg[-1]
        step = int(round(365 / max(freq, 1)))
        nxt = last_ex + timedelta(days=step)
        known = [r_["ex_date"] for r_ in rows]
        while nxt <= end:
            if nxt > today and all(abs((nxt - k).days) > step // 3 for k in known):
                rows.append({"ex_date": nxt, "amount": amt, "kind": "projected"})
            nxt += timedelta(days=step)
    return pd.DataFrame(rows, columns=["ex_date", "amount", "kind"]).sort_values("ex_date").reset_index(drop=True)


def av_div_list(divs: pd.DataFrame, today: Optional[date] = None) -> List[Tuple[float, float]]:
    today = today or date.today()
    if divs is None or not len(divs):
        return []
    return [((pd.Timestamp(r_["ex_date"]).date() - today).days / 365.0, float(r_["amount"]))
            for _, r_ in divs.iterrows() if (pd.Timestamp(r_["ex_date"]).date() - today).days > 0]


# ── volatility forecast: HAR-RV (Corsi 2009), pooled across the scanned names ──────────────────────────────────────
AV_HAR_H = (5, 10, 21, 42, 63, 126)          # sessions ahead
AV_HOLDOUT = 250                             # sessions held out for the out-of-sample check


def av_daily_var(df: pd.DataFrame) -> pd.Series:
    """One day's variance: the overnight gap squared plus Garman-Klass on the session's open, high, low and close.
    Squared close-to-close where the bar is incomplete."""
    o, h, l_, c = (df[k].astype(float) for k in ("open", "high", "low", "close"))
    pc = c.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        on = np.log(o / pc) ** 2
        gk = 0.5 * np.log(h / l_) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2
        cc = np.log(c / pc) ** 2
    v = on + gk.clip(lower=0)
    bad = ~np.isfinite(v) | ~(h >= l_) | ~(l_ > 0) | ~(o > 0)
    v = v.where(~bad, cc)
    v = v.iloc[1:]
    med = float(np.nanmedian(v)) if len(v) else 1e-4
    return v.clip(lower=max(med * 0.05, 1e-9)).dropna()


def av_har_features(v: pd.Series) -> pd.DataFrame:
    """Log of the average daily variance over the last day, week (5), month (22) and year (252), known at each close."""
    X = pd.DataFrame({"d": v, "w": v.rolling(5).mean(), "m": v.rolling(22).mean(), "y": v.rolling(252, min_periods=126).mean()})
    return np.log(X)


def av_har_target(v: pd.Series, h: int) -> pd.Series:
    """Log of the average daily variance over the next h sessions."""
    return np.log(v[::-1].rolling(h).mean()[::-1].shift(-1))


def av_har_fit(var_by_name: Dict[str, pd.Series], horizons: Sequence[int] = AV_HAR_H,
               holdout: int = AV_HOLDOUT) -> Dict[str, Any]:
    """Direct multi-horizon HAR in logs, one set of coefficients per horizon shared by every name (the yearly term
    anchors each name to its own level). Fitted twice: on everything before the last `holdout` sessions, to score the
    forecast out of sample against the trailing 21-day realized variance; then on all of it, for today's forecast.
    The log forecast is turned back into variance with exp(fit + s^2/2)."""
    coefs, s2, oos = {}, {}, {}
    for h in horizons:
        Xtr, ytr, Xall, yall, test = [], [], [], [], []
        for sym, v in var_by_name.items():
            if len(v) < 252 + h + 30:
                continue
            X = av_har_features(v)
            y = av_har_target(v, h)
            ok = X.notna().all(axis=1) & y.notna()
            Xs, ys = X[ok], y[ok]
            if len(ys) < 60:
                continue
            Xall.append(Xs.to_numpy())
            yall.append(ys.to_numpy())
            cut = len(v) - holdout - h
            pos = v.index.get_indexer(Xs.index)
            tr = pos < cut
            Xtr.append(Xs.to_numpy()[tr])
            ytr.append(ys.to_numpy()[tr])
            te = (pos >= cut) & (pos < len(v) - h)
            if te.any():
                naive = np.log(v.rolling(21).mean()).reindex(Xs.index).to_numpy()[te]
                test.append((Xs.to_numpy()[te], ys.to_numpy()[te], naive))
        if not Xall:
            continue
        A = np.vstack(Xall)
        A1 = np.c_[np.ones(len(A)), A]
        yv = np.concatenate(yall)
        b, *_ = np.linalg.lstsq(A1, yv, rcond=None)
        coefs[h] = b
        s2[h] = float(np.var(yv - A1 @ b))
        if Xtr and sum(len(x) for x in Xtr) > 200 and test:
            At = np.vstack(Xtr)
            At1 = np.c_[np.ones(len(At)), At]
            yt = np.concatenate(ytr)
            bt, *_ = np.linalg.lstsq(At1, yt, rcond=None)
            st2 = float(np.var(yt - At1 @ bt))
            Xe = np.vstack([t[0] for t in test])
            ye = np.concatenate([t[1] for t in test])
            nv = np.concatenate([t[2] for t in test])
            ok = np.isfinite(nv)
            fh = np.exp(np.c_[np.ones(len(Xe)), Xe] @ bt + st2 / 2)[ok]
            fn = np.exp(nv)[ok]
            tv = np.exp(ye)[ok]

            def qlike(f):
                return float(np.mean(tv / f - np.log(tv / f) - 1))

            oos[h] = {"n": int(ok.sum()), "qlike_har": qlike(fh), "qlike_rv21": qlike(fn),
                      "rmse_har": float(np.sqrt(np.mean((np.sqrt(252 * fh) - np.sqrt(252 * tv)) ** 2))),
                      "rmse_rv21": float(np.sqrt(np.mean((np.sqrt(252 * fn) - np.sqrt(252 * tv)) ** 2))),
                      "bias_har": float(np.mean(np.sqrt(252 * fh) - np.sqrt(252 * tv))),
                      "log_err_sd": float(np.std(np.log(tv) - np.log(fh)))}
    return {"coefs": coefs, "s2": s2, "oos": oos, "names": len(var_by_name)}


def av_har_forecast(model: Dict[str, Any], v: pd.Series) -> Optional[Dict[int, float]]:
    """Today's forecast of the annualized vol over each fitted horizon, for one name."""
    if not model.get("coefs") or v is None or len(v) < 130:
        return None
    x = av_har_features(v).iloc[-1]
    if not x.notna().all():
        return None
    out = {}
    for h, b in model["coefs"].items():
        out[h] = float(math.sqrt(252 * math.exp(b[0] + float(np.dot(b[1:], x.to_numpy())) + model["s2"][h] / 2)))
    return out


def av_vol_at(fc: Dict[int, float], sessions: float) -> float:
    """Forecast vol over any horizon: interpolate total variance between the fitted horizons, flat beyond them."""
    hs = sorted(fc)
    if sessions <= hs[0]:
        return float(fc[hs[0]])
    if sessions >= hs[-1]:
        return float(fc[hs[-1]])
    w = [fc[h] ** 2 * h for h in hs]
    return float(math.sqrt(np.interp(sessions, hs, w) / sessions))


def av_forecast_err(model: Dict[str, Any], sessions: float) -> float:
    """Typical error of the forecast, as the standard deviation of ln(realized vol / forecast vol), out of sample
    where it was scored, else in sample."""
    hs = sorted(model.get("s2", {}))
    if not hs:
        return 0.25
    sd = [0.5 * (model["oos"][h]["log_err_sd"] if h in model.get("oos", {}) else math.sqrt(model["s2"][h])) for h in hs]
    return float(np.interp(sessions, hs, sd))


# ── one name: American IVs, the smile, forecast vs implied by expiry, fair values ──────────────────────────────────
AV_TARGET_DTE = (7, 14, 21, 30, 45, 60, 90, 120, 180)
AV_RICH, AV_CHEAP = 0.10, -0.05              # ln(implied / forecast) at 30 days: sell above, buy below
AV_NORMAL_PREM = {"etf": 0.10, "stock": 0.05}  # where IV settles over forecast vol on a normal day (log)
AV_STALE_GAP = 0.25                          # a print whose IV is 25% off the feed's is treated as stale


def av_pick_expiries(dtes: Sequence[int], lo: int = 5, hi: int = 200, targets: Sequence[int] = AV_TARGET_DTE) -> List[int]:
    u = sorted({int(d) for d in dtes if d is not None and lo <= d <= hi})
    if len(u) <= len(targets):
        return u
    return sorted({min(u, key=lambda d: abs(d - t)) for t in targets if t <= hi + 10})


def av_demo_remark(cons: List[dict], spot: float, r: float, divs: Sequence[Tuple[float, float]], sym: str) -> None:
    """Demo chains are priced European with no rate. Re-mark the prints on the American tree with the rate and the
    demo dividends, plus print noise and a few dislocated strikes, so the desk has something real-looking to find."""
    live = [c for c in cons if c.get("mark") is not None and c.get("iv") and c.get("dte")]
    if not live:
        return
    rng = np.random.default_rng(zlib.crc32(f"avd{sym}{date.today()}".encode()))
    K = np.array([c["strike"] for c in live], float)
    T = np.array([c["dte"] / 365.0 for c in live])
    iv = np.array([c["iv"] for c in live], float)
    cp = np.array([c["type"] == "call" for c in live])
    shock = rng.normal(0, 0.015, len(live)) + np.where(rng.random(len(live)) < 0.04, rng.choice([-1, 1], len(live)) * 0.09, 0.0)
    px = av_tree(spot, K, T, iv * (1 + shock), r, cp, divs, N=60)["price"]
    for c, p_ in zip(live, px):
        c["mark"] = round(max(float(p_), 0.01), 2)


def av_smile_fit(x: np.ndarray, iv: np.ndarray, T: float) -> Optional[np.ndarray]:
    """Weighted quadratic in log-moneyness to the forward, weights falling off over a 1-sd move, then one refit
    without the points more than 3 robust sd off the curve."""
    ok = np.isfinite(x) & np.isfinite(iv) & (iv > 0.01)
    x, iv = x[ok], iv[ok]
    if len(x) < 4:
        return None
    a0 = float(np.median(iv[np.argsort(np.abs(x))[:4]]))
    w = np.exp(-0.5 * (x / max(a0 * math.sqrt(T), 0.03)) ** 2) + 0.05
    deg = 2 if len(x) >= 6 else 1
    p = np.polyfit(x, iv, deg, w=np.sqrt(w))
    res = iv - np.polyval(p, x)
    mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826
    keep = np.abs(res) <= max(3 * mad, 0.01)
    if keep.sum() >= 4 and keep.sum() < len(x):
        p = np.polyfit(x[keep], iv[keep], deg, w=np.sqrt(w[keep]))
    if deg == 1:
        p = np.r_[0.0, p]
    return p


def av_name_read(sym: str, cons: List[dict], spot: float, v: pd.Series, model: Dict[str, Any], divs_df: pd.DataFrame,
                 r: float, event_sd_real: Optional[float] = None, today: Optional[date] = None,
                 dte_lo: int = 5, dte_hi: int = 200, targets: Sequence[int] = AV_TARGET_DTE) -> Optional[Dict[str, Any]]:
    """Everything the desk knows about one name from one chain snapshot and its daily bars."""
    today = today or date.today()
    fc = av_har_forecast(model, v)
    if not fc or not spot:
        return None
    keep_d = set(av_pick_expiries([c["dte"] for c in cons if c], dte_lo, dte_hi, targets))
    rows = [c for c in cons if c and c["type"] in ("call", "put") and c["strike"] and c["dte"] in keep_d
            and 0.70 * spot <= c["strike"] <= 1.30 * spot]
    if len(rows) < 8:
        return None
    divs = av_div_list(divs_df, today)
    K = np.array([c["strike"] for c in rows], float)
    T = np.array([c["dte"] / 365.0 for c in rows])
    cp = np.array([c["type"] == "call" for c in rows])
    mark = np.array([_n(c["mark"], np.nan) for c in rows])
    feed = np.array([_n(c["iv"], np.nan) for c in rows])
    m = len(rows)
    iv_am = np.full(m, np.nan)
    eep_m = np.full(m, np.nan)
    have = np.isfinite(mark) & (mark >= 0.05)
    if have.any():
        res = av_american_iv(mark[have], spot, K[have], T[have], r, cp[have], divs, iv_guess=feed[have])
        iv_am[have] = res["iv"]
        eep_m[have] = res["eep"]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.abs(iv_am / feed - 1)
    from_mark = np.isfinite(iv_am) & (~np.isfinite(feed) | (gap <= AV_STALE_GAP))
    iv_use = np.where(from_mark, iv_am, feed)
    src = np.where(from_mark, "mark", np.where(np.isfinite(feed), "feed", ""))
    pv = av_div_pv(divs, np.zeros(m), T, np.full(m, r))
    F = (spot - pv) * np.exp(r * T)
    x = np.log(K / F)
    otm = np.where(cp, K >= F, K <= F)
    dtes = sorted(keep_d)
    fits, term = {}, []
    exp_of = {}
    for c in rows:
        exp_of[c["dte"]] = c["expiration"]
    dte_arr = np.array([c["dte"] for c in rows])
    for d in dtes:
        msk = (dte_arr == d)
        Td = d / 365.0
        p_ = av_smile_fit(x[msk & otm], iv_use[msk & otm], Td)
        if p_ is None:
            p_ = av_smile_fit(x[msk], iv_use[msk], Td)
        if p_ is None:
            continue
        atm = float(np.polyval(p_, 0.0))
        if not (0.02 < atm < 4):
            continue
        pf = av_smile_fit(x[msk & otm], feed[msk & otm], Td)
        sess = d * 252 / 365
        term.append({"expiration": exp_of[d], "dte": d, "T": Td, "sessions": sess, "atm_iv": atm,
                     "feed_atm": float(np.polyval(pf, 0.0)) if pf is not None else np.nan,
                     "forecast": av_vol_at(fc, sess), "n": int(msk.sum()),
                     "from_marks": float(from_mark[msk].mean())})
        fits[d] = p_
    if len(term) < 2:
        return None
    tm = pd.DataFrame(term)
    # an event priced between two expiries: take it out of the market side's comparison only if we know what
    # the name's own reports have moved; otherwise both sides carry the market's event (no edge claimed on it)
    ev = implied_event(tm.rename(columns={"atm_iv": "atm_iv"})[["expiration", "dte", "T", "atm_iv"]])
    tm["event_in"] = False
    tm["fair_var"] = tm["forecast"] ** 2 * tm["T"]
    if ev:
        ev_sd_fair = event_sd_real if (event_sd_real and np.isfinite(event_sd_real)) else ev["event_sd"]
        aft = tm["dte"] >= ev["dte"]
        tm.loc[aft, "event_in"] = True
        tm.loc[aft, "fair_var"] = tm.loc[aft, "fair_var"] + ev_sd_fair ** 2
    tm["fair_vol"] = np.sqrt(tm["fair_var"] / tm["T"])
    tm["vrp_pts"] = (tm["atm_iv"] - tm["fair_vol"]) * 100
    tm["vrp_log"] = np.log(tm["atm_iv"] / tm["fair_vol"])
    tm["err_sd"] = [av_forecast_err(model, s_) for s_ in tm["sessions"]]
    tm["z"] = tm["vrp_log"] / tm["err_sd"]

    def cm(col, days):
        d_, v_ = tm["dte"].to_numpy(float), tm[col].to_numpy(float)
        if days <= d_[0]:
            return float(v_[0])
        if days >= d_[-1]:
            return float(v_[-1])
        i = int(np.searchsorted(d_, days))
        w0, w1 = v_[i - 1] ** 2 * d_[i - 1], v_[i] ** 2 * d_[i]
        return float(math.sqrt(max(w0 + (w1 - w0) * (days - d_[i - 1]) / (d_[i] - d_[i - 1]), 0) / days))

    iv30, f30 = cm("atm_iv", 30), cm("fair_vol", 30)
    # per-contract values: the market's smooth smile (what a fill near the curve would cost) and the fair smile
    # (the same shape scaled to the forecast)
    ok_d = np.isin(dte_arr, list(fits))
    sm_iv = np.full(m, np.nan)
    fair_iv = np.full(m, np.nan)
    atm_by = dict(zip(tm["dte"], tm["atm_iv"]))
    fair_by = dict(zip(tm["dte"], tm["fair_vol"]))
    for d, p_ in fits.items():
        msk = dte_arr == d
        sm_iv[msk] = np.clip(np.polyval(p_, x[msk]), 0.03, 4.0)
        fair_iv[msk] = sm_iv[msk] * fair_by[d] / atm_by[d]
    idx = np.where(ok_d)[0]
    g_m = av_tree(spot, K[idx], T[idx], sm_iv[idx], r, cp[idx], divs, N=AV_IV_STEPS, greeks=True, with_euro=True)
    eu_m = g_m["euro"]
    g_f = av_tree(spot, K[idx], T[idx], fair_iv[idx], r, cp[idx], divs, N=AV_IV_STEPS)["price"]
    intr = np.where(cp, np.maximum(spot - K, 0), np.maximum(K - spot, 0))
    ct = pd.DataFrame({
        "expiration": [rows[i]["expiration"] for i in idx], "dte": dte_arr[idx], "type": np.where(cp[idx], "call", "put"),
        "strike": K[idx], "mark": mark[idx], "mark_src": [rows[i]["mark_src"] for i in idx], "iv_src": src[idx],
        "iv_mark": iv_am[idx], "iv_feed": feed[idx], "iv_smooth": sm_iv[idx], "iv_fair": fair_iv[idx],
        "value_mkt": g_m["price"], "value_euro": eu_m, "value_fair": g_f, "delta": g_m["delta"], "gamma": g_m["gamma"],
        "theta": g_m["theta"], "intrinsic": intr[idx], "oi": [rows[i]["oi"] for i in idx],
        "volume": [rows[i]["volume"] for i in idx], "x": x[idx]})
    ct["eep"] = (ct["value_mkt"] - ct["value_euro"]).clip(lower=0)
    ct["edge_vrp"] = ct["value_mkt"] - ct["value_fair"]          # + = the smile is rich to the forecast
    ct["resid_iv"] = ct["iv_mark"] - ct["iv_smooth"]             # + = this print is rich to its own smile
    ct["resid_px"] = ct["mark"] - ct["value_mkt"]
    nxt = [(t_, D) for t_, D in divs if t_ > 0]
    is_etf = sym in AV_ETFS or sym in INDEX_SET
    return {"sym": sym, "spot": spot, "r": r, "divs": divs, "divs_df": divs_df, "forecast": fc, "term": tm,
            "contracts": ct, "fits": fits, "event": ev, "event_sd_real": event_sd_real, "is_etf": is_etf,
            "iv30": iv30, "fair30": f30, "vrp30_pts": (iv30 - f30) * 100, "vrp30_log": math.log(iv30 / f30),
            "err30": av_forecast_err(model, 21), "z30": math.log(iv30 / f30) / av_forecast_err(model, 21),
            "rv21": float(math.sqrt(252 * v.iloc[-21:].mean())), "har21": av_vol_at(fc, 21),
            "from_marks": float(from_mark.mean()), "n_contracts": m,
            "next_ex": (today + timedelta(days=int(round(nxt[0][0] * 365)))).isoformat() if nxt else None,
            "next_div": nxt[0][1] if nxt else 0.0,
            "eep_atm_put": _av_atm_eep(ct, spot)}


def _av_atm_eep(ct: pd.DataFrame, spot: float) -> float:
    p_ = ct[(ct["type"] == "put") & (ct["dte"].between(20, 75))]
    if p_.empty:
        return np.nan
    row = p_.iloc[(p_["strike"] - spot).abs().argsort()[:1]].iloc[0]
    return float(row["eep"] / row["value_mkt"]) if row["value_mkt"] > 0 else np.nan


def av_signal(read: Dict[str, Any], rich: float = AV_RICH, cheap: float = AV_CHEAP) -> str:
    v = read["vrp30_log"]
    return "SELL PREMIUM" if v >= rich else ("BUY PREMIUM" if v <= cheap else "FAIR")


# ── structures: spreads by American delta, priced on the tree ──────────────────────────────────────────────────────
AV_STRUCTS = {
    "put credit spread": "sell", "call credit spread": "sell", "iron condor": "sell",
    "call debit spread": "buy", "put debit spread": "buy", "calendar (ATM)": "buy",
}


def _av_pick(ct_e: pd.DataFrame, typ: str, target_delta: float, below: Optional[float] = None,
             above: Optional[float] = None) -> Optional[pd.Series]:
    c = ct_e[ct_e["type"] == typ]
    if below is not None:
        c = c[c["strike"] < below]
    if above is not None:
        c = c[c["strike"] > above]
    if c.empty:
        return None
    return c.iloc[(c["delta"] - target_delta).abs().argsort()[:1]].iloc[0]


def av_build_structures(read: Dict[str, Any], dte: int, short_d: float = 0.25, wing_d: float = 0.10) -> Dict[str, List[dict]]:
    """Legs as dicts (type, strike, dte, expiration, qty: + long, - short). Credit spreads sell the short-delta strike and
    buy the wing; debit spreads buy the 50-delta strike and sell the short-delta one; the calendar sells this expiry
    and buys the next one about a month out, at the strike nearest spot."""
    ct = read["contracts"]
    e = ct[ct["dte"] == dte]
    S = read["spot"]
    out: Dict[str, List[dict]] = {}

    def leg(row, q):
        return {"type": row["type"], "strike": float(row["strike"]), "dte": int(row["dte"]),
                "expiration": row["expiration"], "qty": q}

    sp = _av_pick(e, "put", -short_d, below=S)
    if sp is not None:
        wp = _av_pick(e, "put", -wing_d, below=sp["strike"])
        if wp is not None:
            out["put credit spread"] = [leg(sp, -1), leg(wp, +1)]
    sc = _av_pick(e, "call", short_d, above=S)
    if sc is not None:
        wc = _av_pick(e, "call", wing_d, above=sc["strike"])
        if wc is not None:
            out["call credit spread"] = [leg(sc, -1), leg(wc, +1)]
    if "put credit spread" in out and "call credit spread" in out:
        out["iron condor"] = out["put credit spread"] + out["call credit spread"]
    lc = _av_pick(e, "call", 0.50)
    if lc is not None:
        scd = _av_pick(e, "call", short_d, above=lc["strike"])
        if scd is not None:
            out["call debit spread"] = [leg(lc, +1), leg(scd, -1)]
    lp = _av_pick(e, "put", -0.50)
    if lp is not None:
        spd = _av_pick(e, "put", -short_d, below=lp["strike"])
        if spd is not None:
            out["put debit spread"] = [leg(lp, +1), leg(spd, -1)]
    backs = sorted(d for d in ct["dte"].unique() if d >= dte + 20)
    if backs:
        bd = min(backs, key=lambda d: abs(d - (dte + 30)))
        b = ct[ct["dte"] == bd]
        ks = sorted(set(e["strike"]) & set(b["strike"]))
        if ks:
            k = min(ks, key=lambda k_: abs(k_ - S))
            typ = "call" if k >= S else "put"
            f_ = e[(e["strike"] == k) & (e["type"] == typ)]
            b_ = b[(b["strike"] == k) & (b["type"] == typ)]
            if len(f_) and len(b_):
                out["calendar (ATM)"] = [leg(f_.iloc[0], -1), leg(b_.iloc[0], +1)]
    return out


def av_eval_structure(read: Dict[str, Any], name: str, legs: List[dict], cost_frac: float = 0.02,
                      fee: float = 0.0065) -> Dict[str, Any]:
    """Market value (tree at the smooth smile), fair value (tree at the forecast smile), max loss and profit, a
    probability of profit at the forecast vol, net greeks, the early-exercise premium in the legs and assignment
    flags. Values per share; x100 per contract."""
    ct = read["contracts"]
    S, r, divs = read["spot"], read["r"], read["divs"]
    L_ = []
    for lg in legs:
        row = ct[(ct["dte"] == lg["dte"]) & (ct["strike"] == lg["strike"]) & (ct["type"] == lg["type"])].iloc[0]
        L_.append({**lg, **{k: row[k] for k in ("value_mkt", "value_fair", "value_euro", "eep", "delta", "gamma", "theta",
                                                 "iv_smooth", "iv_fair", "mark", "intrinsic")}})
    q = np.array([l_["qty"] for l_ in L_], float)
    mkt = np.array([l_["value_mkt"] for l_ in L_])
    fair = np.array([l_["value_fair"] for l_ in L_])
    net = float(q @ mkt)
    edge = float(q @ (fair - mkt))
    K = np.array([l_["strike"] for l_ in L_])
    T = np.array([l_["dte"] / 365.0 for l_ in L_])
    cp = np.array([l_["type"] == "call" for l_ in L_])
    iv = np.array([l_["iv_smooth"] for l_ in L_])
    up = av_tree(S, K, T, iv + 0.01, r, cp, divs, N=100)["price"]
    dn = av_tree(S, K, T, iv, r, cp, divs, N=100)["price"]
    vega = float(q @ (up - dn))
    one_exp = len({l_["dte"] for l_ in L_}) == 1
    kind_ = "etf" if read["is_etf"] else "stock"
    costs = float(np.sum(av_half_spread(mkt, S, kind_, cost_frac) + fee)) * 2
    if one_exp:
        grid = np.linspace(S * 0.3, S * 1.7, 1401)
        pay = sum(l_["qty"] * (np.maximum(grid - l_["strike"], 0) if l_["type"] == "call" else np.maximum(l_["strike"] - grid, 0))
                  for l_ in L_)
        pnl_T = pay - net
        max_loss = float(-pnl_T.min())
        max_gain = float(pnl_T.max())
        Td = T[0]
        fv = read["term"].set_index("dte")["fair_vol"].get(L_[0]["dte"], read["fair30"])
        pv = av_div_pv(divs, np.zeros(1), np.array([Td]), np.array([r]))[0]
        F = (S - pv) * math.exp(r * Td)
        z = (np.log(grid / F) + 0.5 * fv * fv * Td) / (fv * math.sqrt(Td))
        dens = np.diff(_ncdf(z), prepend=0.0)
        pop = float(np.sum(dens[pnl_T > 0]))
    else:
        max_loss = net if net > 0 else float("nan")
        max_gain = float("nan")
        pop = float("nan")
    flags = []
    for l_ in L_:
        if l_["qty"] >= 0:
            continue
        if l_["type"] == "call":
            exd = [(t_, D) for t_, D in divs if 0 < t_ < l_["dte"] / 365.0]
            if exd:
                put_tv = ct[(ct["dte"] == l_["dte"]) & (ct["strike"] == l_["strike"]) & (ct["type"] == "put")]
                tv = float(put_tv["value_mkt"].iloc[0]) if len(put_tv) else float(l_["value_mkt"] - l_["intrinsic"])
                D = exd[0][1]
                when = (date.today() + timedelta(days=int(round(exd[0][0] * 365)))).isoformat()
                if D > tv * 0.8 or l_["strike"] < S * 0.97:
                    flags.append(f"short {l_['strike']:g} call: ex-dividend {when} (${D:.2f}); if it's in the money with "
                                 f"less time value than the dividend, expect assignment the day before")
        else:
            tv = float(l_["value_mkt"] - l_["intrinsic"])
            carry = l_["strike"] * (1 - math.exp(-r * l_["dte"] / 365.0))
            if l_["strike"] > S and tv < carry:
                flags.append(f"short {l_['strike']:g} put: deep in the money, time value ${tv:.2f} under the interest on "
                             f"the strike (${carry:.2f}); early assignment is likely")
    kind = "credit" if net < 0 else "debit"
    risk = max_loss if np.isfinite(max_loss) and max_loss > 0 else abs(net)
    return {"structure": name, "legs": L_, "kind": kind, "net": net, "credit": -net if net < 0 else 0.0,
            "debit": net if net > 0 else 0.0, "edge": edge, "edge_per_risk": edge / risk if risk > 0 else np.nan,
            "max_loss": max_loss, "max_gain": max_gain, "pop": pop, "costs": costs,
            "edge_after_costs": edge - costs, "delta": float(q @ np.array([l_["delta"] for l_ in L_])),
            "gamma": float(q @ np.array([l_["gamma"] for l_ in L_])), "theta": float(q @ np.array([l_["theta"] for l_ in L_])),
            "vega": vega, "eep": float(q @ np.array([l_["eep"] for l_ in L_])), "flags": flags,
            "side": AV_STRUCTS.get(name, ""), "strikes": " / ".join(f"{'+' if l_['qty'] > 0 else '-'}{l_['strike']:g}{l_['type'][0].upper()}"
                                                                for l_ in L_),
            "dte": int(min(l_["dte"] for l_ in L_))}


def av_default_dte(read: Dict[str, Any], target: int = 45) -> int:
    d = sorted(read["term"]["dte"])
    pool = [x for x in d if 21 <= x <= 75] or d
    return int(min(pool, key=lambda x: abs(x - target)))


# ── exit and hedge simulator ───────────────────────────────────────────────────────────────────────────────────────
AV_SIM_N = 1500
AV_LEV = {"etf": -0.05, "stock": -0.025}     # change in ln IV per 1-sd daily stock move: IV jumps when the stock falls
AV_VOLVOL = 0.03                             # daily sd of the ln IV moves the stock's own move doesn't explain
AV_SPREAD_CAP_BP = {"etf": 1.0, "stock": 5.0}  # half-spread cap, bp of the stock price
AV_RULES = [("hold", "Hold to expiry"), ("tp", "Take profit only"), ("stop", "Stop only"), ("vrp", "Exit when the VRP gap closes"),
            ("dte", "Time exit (DTE)"), ("combined", "All four, first to hit"), ("hedged", "All four + share delta hedge")]
AV_SIM_DEFAULTS = {"n": AV_SIM_N, "half_life": 10, "tp": 0.50, "stop_credit": 2.0, "stop_debit": 0.50, "vrp_close": 0.75,
                   "dte_exit": 21, "band": 0.10, "cost_frac": 0.02, "cap_bp": None, "fee": 0.0065, "hedge_bp": 2.0,
                   "seed": 7}


def av_half_spread(px, S, kind: str, frac: float = 0.02, cap_bp: Optional[float] = None):
    """What crossing half the bid-ask costs per share, with no quotes to read it from: a share of the option's price,
    capped at a few basis points of the stock (penny-wide ETF markets, wider single names), never under a cent."""
    cap = (AV_SPREAD_CAP_BP[kind] if cap_bp is None else cap_bp) * np.asarray(S, float) / 1e4
    return np.maximum(0.01, np.minimum(frac * np.asarray(px, float), np.maximum(cap, 0.01)))


def av_std_returns(close: pd.Series) -> np.ndarray:
    """Daily log returns over the vol known the day before (EWMA, lambda 0.94): unit-variance shocks that keep the
    name's own fat tails and short-run clustering."""
    r = np.log(close.dropna()).diff().dropna().to_numpy(float)
    if len(r) < 80:
        return np.array([])
    ew = np.empty(len(r))
    ew[0] = r[:20].var()
    for i in range(1, len(r)):
        ew[i] = 0.94 * ew[i - 1] + 0.06 * r[i - 1] ** 2
    z = (r / np.sqrt(np.maximum(ew, 1e-10)))[30:]
    z = z[np.isfinite(z)]
    z = z - z.mean()
    return z / z.std()


def _av_smile_ratio(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    a = np.polyval(p, 0.0)
    return np.clip(np.polyval(p, x) / a, 0.4, 3.0) if a > 0 else np.ones_like(x)


def _av_bs_delta(S, K, T, sig, r, q, call):
    T = np.maximum(T, 1e-6)
    sq = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sig * sig) * T) / sq
    return np.where(call, np.exp(-q * T) * _ncdf(d1), np.exp(-q * T) * (_ncdf(d1) - 1))


def av_simulate(read: Dict[str, Any], st_eval: Dict[str, Any], close: pd.Series, model: Dict[str, Any],
                p: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Trade one structure through simulated paths and score each exit rule on the same paths.
    Stock: 5-day blocks of the name's own standardized returns at the forecast vol, times a per-path vol multiplier
    drawn from the forecast's out-of-sample error, with no drift. Implied vol: each expiry's ATM IV mean-reverts
    toward (forecast vol updated by what the path has realized) x the name's normal premium, with the stock-move
    elasticity and its own shocks; strikes keep the entry smile's shape in moneyness. Legs repriced daily with
    Barone-Adesi-Whaley (dividends as the equivalent yield); short legs are assigned when early exercise pays the
    holder. P&L per contract after costs."""
    p = {**AV_SIM_DEFAULTS, **(p or {})}
    z = av_std_returns(close)
    if len(z) < 120:
        return None
    rng = np.random.default_rng(int(p["seed"]))
    legs = st_eval["legs"]
    S0, r, divs = read["spot"], read["r"], read["divs"]
    tm = read["term"].set_index("dte")
    front = min(l_["dte"] for l_ in legs)
    H = max(2, int(round(front * 252 / 365)))
    cal_per = front / H
    n = int(p["n"])
    kind = "etf" if read["is_etf"] else "stock"
    sig_f = float(tm.loc[front, "fair_vol"])
    err = av_forecast_err(model, H)
    mult = np.exp(rng.normal(-err * err, err, n))
    blk = 5
    nb = H // blk + 1
    st_ = rng.integers(0, len(z) - blk, size=(n, nb))
    Z = z[(st_[:, :, None] + np.arange(blk)[None, None, :]).reshape(n, -1)[:, :H]]
    sd = (sig_f / math.sqrt(252)) * mult[:, None]
    lr = sd * Z - 0.5 * sd * sd
    cum = np.cumsum(lr, axis=1)
    gross = np.exp(cum)
    S = S0 * gross / gross.mean(axis=0, keepdims=True)
    if float(p.get("drift", 0.0) or 0.0):                 # a directional view: log drift per session
        S = S * np.exp(float(p["drift"]) * np.arange(1, H + 1))[None, :]
    S = np.c_[np.full(n, S0), S]
    LR = np.diff(np.log(S), axis=1)
    # implied vol per expiry in the structure
    exps = sorted({l_["dte"] for l_ in legs})
    kap = 0.0 if not p["half_life"] else 1 - 0.5 ** (1.0 / float(p["half_life"]))
    prem = AV_NORMAL_PREM[kind]
    lev = AV_LEV[kind]
    shocks = rng.normal(0, AV_VOLVOL, (n, H))
    zsd = LR / (sd + 1e-12)
    ATM = {}
    gap = {}
    for j, e in enumerate(exps):
        a0 = float(tm.loc[e, "atm_iv"])
        fe = float(tm.loc[e, "fair_vol"])
        damp = 1.0 if j == 0 else 0.7
        x = np.full(n, math.log(a0))
        A = np.empty((n, H + 1))
        G = np.empty((n, H + 1))
        A[:, 0] = a0
        G[:, 0] = math.log(a0 / fe) - prem
        for t in range(1, H + 1):
            lo = max(0, t - 10)
            rv = np.sqrt(252 * np.mean(LR[:, lo:t] ** 2, axis=1)) if t >= 3 else np.full(n, fe)
            tgt_v = np.sqrt(0.6 * fe * fe + 0.4 * rv * rv) if t >= 3 else np.full(n, fe)
            tgt = np.log(tgt_v) + prem
            x = x + kap * (tgt - x) + damp * (lev * zsd[:, t - 1] + shocks[:, t - 1])
            A[:, t] = np.exp(x)
            G[:, t] = x - np.log(tgt_v) - prem
        ATM[e] = A
        gap[e] = G
    fits = read["fits"]
    q_ = np.array([l_["qty"] for l_ in legs], float)
    K = np.array([l_["strike"] for l_ in legs], float)
    cp = np.array([l_["type"] == "call" for l_ in legs])
    Td0 = np.array([l_["dte"] for l_ in legs], float)
    V = np.zeros((n, H + 1))
    D = np.zeros((n, H + 1))
    P_leg = np.zeros((len(legs), n, H + 1))
    assigned = np.zeros((n, H + 1), bool)
    for t in range(H + 1):
        tcal = t * cal_per
        St = S[:, t]
        for i in range(len(legs)):
            Trem = (Td0[i] - tcal) / 365.0
            if Trem <= 1e-6:
                px = np.maximum(St - K[i], 0) if cp[i] else np.maximum(K[i] - St, 0)
                dl = np.where(cp[i], (St > K[i]).astype(float), -(St < K[i]).astype(float))
            else:
                rem = [(tau - tcal / 365.0, Dv) for tau, Dv in divs if tau * 365.0 > tcal]
                pvd = sum(Dv * math.exp(-r * tau) for tau, Dv in rem if tau < Trem)
                qv = -np.log(np.clip(1 - pvd / St, 1e-6, None)) / Trem
                Fw = (St - pvd) * math.exp(r * Trem)
                xm = np.log(K[i] / Fw)
                ivt = ATM[int(Td0[i])][:, t] * _av_smile_ratio(fits[int(Td0[i])], xm)
                px = av_baw(St, K[i], Trem, ivt, r, qv, cp[i], iters=12)
                dl = _av_bs_delta(St, K[i], Trem, ivt, r, qv, cp[i])
                if q_[i] < 0 and t < H:
                    intr = np.maximum(St - K[i], 0) if cp[i] else np.maximum(K[i] - St, 0)
                    tv = px - intr
                    if cp[i]:
                        nxt = [Dv for tau, Dv in rem if tcal / 365.0 < tau <= (tcal + cal_per) / 365.0 + 1e-9]
                        if nxt:
                            assigned[:, t] |= (intr > 0) & (tv < nxt[0])
                    else:
                        assigned[:, t] |= (intr > 0) & (tv < max(0.01, 1e-4 * K[i]))
            P_leg[i, :, t] = px
            V[:, t] += q_[i] * px
            D[:, t] += q_[i] * dl
    V0 = V[:, 0].mean()
    net0 = st_eval["net"]
    credit = -net0 if net0 < 0 else 0.0
    debit = net0 if net0 > 0 else 0.0
    if credit > 0:
        max_gain = credit
    elif np.isfinite(st_eval.get("max_gain", np.nan)):
        max_gain = st_eval["max_gain"]
    else:
        max_gain = 0.5 * debit
    risk = st_eval["max_loss"] if np.isfinite(st_eval.get("max_loss", np.nan)) and st_eval["max_loss"] > 0 else max(debit, credit)
    pnl = V - V[:, :1]
    def half(px_, S_):
        return av_half_spread(px_, S_, kind, p["cost_frac"], p["cap_bp"]) + p["fee"]

    entry_cost = np.sum(half(P_leg[:, :, 0], S[None, :, 0]), axis=0)
    alive_H = np.array([(Td0[i] - H * cal_per) > 0.5 for i in range(len(legs))])
    g_raw = gap[exps[0]]
    g = g_raw.copy()
    for t in range(1, H + 1):                     # the desk reads the gap through a 2-day smoother, not each print
        g[:, t] = 0.5 * g[:, t - 1] + 0.5 * g_raw[:, t]
    g0 = float(g[:, 0].mean())
    dte_exit = int(p["dte_exit"]) if front > p["dte_exit"] + 7 else max(1, front // 2)
    t_dte = next((t for t in range(1, H + 1) if front - t * cal_per <= dte_exit), H)
    first_assign = np.where(assigned.any(axis=1), assigned.argmax(axis=1), H + 1)

    def run(use_tp, use_stop, use_vrp, use_dte, hedge=False):
        exit_t = np.full(n, H)
        why = np.full(n, "expiry", dtype=object)
        done = np.zeros(n, bool)
        hpos = np.zeros(n)
        hpnl = np.zeros(n)
        hcost = np.zeros(n)
        if hedge:
            d0 = D[:, 0]
            hpos = np.where(np.abs(d0) > p["band"], -d0, 0.0)
            hcost += np.abs(hpos) * S[:, 0] * p["hedge_bp"] / 1e4
        for t in range(1, H + 1):
            live = ~done
            if hedge:
                hpnl += np.where(live, hpos * (S[:, t] - S[:, t - 1]), 0.0)
            hit = np.zeros(n, bool)
            lab = np.full(n, "", dtype=object)
            a_ = live & (first_assign == t)
            hit |= a_
            lab[a_] = "assigned"
            if use_stop:
                s_ = live & ~hit & ((pnl[:, t] <= -p["stop_credit"] * credit) if credit > 0 else (pnl[:, t] <= -p["stop_debit"] * debit))
                hit |= s_
                lab[s_] = "stop"
            if use_tp:
                t_ = live & ~hit & (pnl[:, t] >= p["tp"] * max_gain)
                hit |= t_
                lab[t_] = "target"
            if use_vrp and abs(g0) >= 0.02:
                v_ = live & ~hit & ((g[:, t] <= (1 - p["vrp_close"]) * g0) if g0 > 0 else (g[:, t] >= (1 - p["vrp_close"]) * g0))
                hit |= v_
                lab[v_] = "vrp closed"
            if use_dte and t >= t_dte and t < H:
                d_ = live & ~hit
                hit |= d_
                lab[d_] = "time"
            exit_t[hit] = t
            why[hit] = lab[hit]
            done |= hit
            if hedge and t < H:
                still = ~done
                net_d = D[:, t] + hpos
                reb = still & (np.abs(net_d) > p["band"])
                new = np.where(reb, -D[:, t], hpos)
                hcost += np.abs(new - hpos) * S[:, t] * p["hedge_bp"] / 1e4
                hpos = np.where(still, new, hpos)
            if done.all():
                break
        if hedge:
            hcost += np.abs(hpos) * S[np.arange(n), exit_t] * p["hedge_bp"] / 1e4
        ix = np.arange(n)
        gross = pnl[ix, exit_t]
        px_x = P_leg[:, ix, exit_t]
        s_x = S[ix, exit_t][None, :]
        at_exp = np.where(alive_H[:, None], half(px_x, s_x), np.where(px_x > 0.005, p["fee"], 0.0))
        ex_cost = np.where(exit_t < H, np.sum(half(px_x, s_x), axis=0), np.sum(at_exp, axis=0))
        net = (gross - entry_cost - ex_cost + hpnl - hcost) * 100
        return {"pnl": net, "days": exit_t, "why": why, "hedge_pnl": hpnl * 100}

    cfgs = {"hold": (0, 0, 0, 0), "tp": (1, 0, 0, 0), "stop": (0, 1, 0, 0), "vrp": (0, 0, 1, 0), "dte": (0, 0, 0, 1),
            "combined": (1, 1, 1, 1)}
    out = {k: run(*map(bool, v)) for k, v in cfgs.items()}
    out["hedged"] = run(True, True, True, True, hedge=True)
    rows = []
    for k, lab in AV_RULES:
        o = out[k]
        x = o["pnl"]
        q5 = float(np.quantile(x, 0.05))
        rows.append({"rule": lab, "key": k, "er": float(x.mean()), "er_risk": float(x.mean()) / (risk * 100) if risk > 0 else np.nan,
                     "win": float((x > 0).mean()), "p_loss": float((x < 0).mean()), "q5": q5,
                     "cvar5": float(x[x <= q5].mean()), "sd": float(x.std()), "days": float(o["days"].mean()),
                     "stop": float((o["why"] == "stop").mean()), "target": float((o["why"] == "target").mean()),
                     "vrp": float((o["why"] == "vrp closed").mean()), "time": float((o["why"] == "time").mean()),
                     "assigned": float((o["why"] == "assigned").mean())})
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    fan = pd.DataFrame({"t": np.arange(H + 1), **{f"iv_q{int(qq * 100)}": np.quantile(ATM[exps[0]], qq, axis=0) for qq in qs},
                        **{f"s_q{int(qq * 100)}": np.quantile(S / S0 - 1, qq, axis=0) for qq in (0.1, 0.5, 0.9)}})
    fan["target"] = float(tm.loc[front, "fair_vol"]) * math.exp(prem)
    return {"table": pd.DataFrame(rows), "runs": out, "H": H, "risk": risk, "credit": credit, "debit": debit,
            "max_gain": max_gain, "gap0": g0, "t_dte": t_dte, "fan": fan, "n": n, "err": err, "kind": kind,
            "sig_f": sig_f, "prem": prem, "params": p, "model_v0": V0}


def _av_sim_view(out: Dict[str, Any], st_e: Dict[str, Any], sym: str) -> None:
    T_ = out["table"]
    best = T_.loc[T_["er"].idxmax()]
    hold, comb, hed = (T_.set_index("key").loc[k] for k in ("hold", "combined", "hedged"))
    kpi_row([kpi_html("Best rule on these paths", best["rule"], f"E[P&L] ${best['er']:+,.0f} per contract", "good" if best["er"] > 0 else "bad"),
             kpi_html("Hold to expiry", f"${hold['er']:+,.0f}", f"win {pct(hold['win'])}; worst 5% ${hold['cvar5']:,.0f}"),
             kpi_html("All four rules", f"${comb['er']:+,.0f}", f"win {pct(comb['win'])}; worst 5% ${comb['cvar5']:,.0f}; "
                      f"{comb['days']:.0f} sessions held"),
             kpi_html("Plus delta hedge", f"${hed['er']:+,.0f}", f"sd ${hed['sd']:,.0f} vs ${comb['sd']:,.0f} unhedged"),
             kpi_html("VRP gap at entry", f"{out['gap0']:+.2f}", f"ln(IV/forecast) less the normal {out['prem']:+.2f}"),
             kpi_html("Max loss", f"${out['risk'] * 100:,.0f}", f"{out['n']:,} paths, {out['H']} sessions")])
    P_ = st.column_config.NumberColumn
    show_df(T_.drop(columns="key").assign(er_risk=T_["er_risk"] * 100), height=40 + 35 * len(T_), column_config={
        "er": P_("E[P&L] $", format="%+.0f"), "er_risk": P_("E / max loss", format="%+.1f%%"), "win": P_("win", format="percent"),
        "p_loss": P_("P(loss)", format="percent"), "q5": P_("5th pct $", format="%+.0f"), "cvar5": P_("worst 5% avg $", format="%+.0f"),
        "sd": P_("sd $", format="%.0f"), "days": P_("sessions held", format="%.1f"), "stop": P_("stopped", format="percent"),
        "target": P_("took profit", format="percent"), "vrp": P_("gap closed", format="percent"),
        "time": P_("time exit", format="percent"), "assigned": P_("assigned early", format="percent")})
    c1, c2 = st.columns([1.2, 1])
    with c1:
        rs = out["runs"]
        lab = dict(AV_RULES)
        dd = pd.concat([pd.DataFrame({"rule": lab[k], "pnl": rs[k]["pnl"]}) for k in ("hold", "combined", "hedged")])
        lo, hi = np.quantile(dd["pnl"], [0.005, 0.995])
        dd = dd[(dd["pnl"] >= lo) & (dd["pnl"] <= hi)]
        ch = alt.Chart(dd, title="P&L per contract: hold, all four rules, and hedged").transform_density(
            "pnl", as_=["pnl", "density"], groupby=["rule"], extent=[float(lo), float(hi)]).mark_area(opacity=0.35, line=True).encode(
            x=alt.X("pnl:Q", title="$ per contract after costs"), y=alt.Y("density:Q", title=None, axis=None, stack=None),
            color=alt.Color("rule:N", scale=alt.Scale(domain=[lab["hold"], lab["combined"], lab["hedged"]],
                                                      range=[C_MUTED, C_ACCENT, C_BLUE]), legend=alt.Legend(orient="top", title=None)))
        zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=C_TEXT, strokeDash=[3, 3]).encode(x="x:Q")
        show_chart(_alt(ch + zero, 300))
    with c2:
        fn = out["fan"]
        band = alt.Chart(fn, title="ATM IV on the paths (10-90%, 25-75%) and where it settles").mark_area(opacity=0.18, color=C_ACCENT).encode(
            x=alt.X("t:Q", title="sessions"), y=alt.Y("iv_q10:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)), y2="iv_q90:Q")
        band2 = alt.Chart(fn).mark_area(opacity=0.32, color=C_ACCENT).encode(x="t:Q", y="iv_q25:Q", y2="iv_q75:Q")
        med = alt.Chart(fn).mark_line(color=C_ACCENT).encode(x="t:Q", y="iv_q50:Q")
        tgt = alt.Chart(fn).mark_line(color=C_BLUE, strokeDash=[5, 3]).encode(x="t:Q", y="target:Q")
        show_chart(_alt(alt.layer(band, band2, med, tgt), 300))
    dr = float(out["params"].get("drift", 0.0) or 0.0)
    note(f"Blue dashes: the forecast {pct(out['sig_f'], 1)} times the normal premium for {'an ETF' if out['kind'] == 'etf' else 'a stock'}, "
         "where IV settles once the gap closes. The paths are 5-day blocks of the name's own standardized returns at the forecast "
         f"vol, each scaled by a draw from the forecast's own error (±{out['err']:.2f} in log vol), so some months come in "
         "far hotter than forecast; " + (f"a drift of {dr * 100:+.3f}% a session. " if dr else "no drift. ") +
         "IV falls when the stock rises and jumps when it drops, and shocks of its own add "
         "noise; strikes keep the entry smile's shape. Legs are repriced each session with Barone-Adesi-Whaley and short legs "
         "are assigned when exercising early pays the holder (a call the day before an ex-dividend date, a put once its time "
         "value is gone). Each rule runs on the same paths, so the rows compare like with like; the hedge rebalances shares "
         "to flat when the spread's delta passes the band.")


# ═══════════════════════════════════════════════════════════════════════════
#  BULL AND BEAR SPREADS. Who to lean on, when, and through which short-dated spread, one engine for both sides.
#  Bear, who: former leaders that have topped (an IBD-style RS rating of 90+ some time in the last year, now 15%+ under
#  the six-month high and under a falling 50-day: O'Neil's short-selling playbook, Morales & Kacher), or any name in a
#  downtrend. When: a failed rally into the falling 50-day, the first 50-day break on volume, a negative episodic pivot,
#  a 20-day-low breakdown in Stage 4, or the composite's mean-reversion alphas (#4, #24, #30) reading overbought.
#  Bull, who: RS leaders (rating 80+) in Stage 2, and the ones in leading groups (Moskowitz & Grinblatt; the group
#  strength + RS read Neil trades on), over the 40-day (BL_MA) where the bear side uses the 50-day. When: a pullback
#  to the rising 40-day that holds, a breakout to a new 55-day high
#  on volume, a positive episodic pivot, a 20-day-high breakout in Stage 2, or the mean-reversion alphas reading
#  oversold (the dip the long composite counts against a name, bought only inside an uptrend or a leader).
#  Each signal is traded in R (the long ledger's triple-barrier labeler; mirrored prices for shorts) against a
#  same-date baseline, then as two spreads on the same path: a debit spread (long at the money, short at the setup's
#  target) and a credit spread (short at the setup's stop, long a width beyond), both expiring when the trade's time
#  limit ends.
# ═══════════════════════════════════════════════════════════════════════════

BL_MA = 40               # the bull side's trend line (uptrend, Stage 2, the pullback); the bear side keeps the 50-day
BR_SETUPS: Dict[str, Tuple[str, str, str]] = {          # id: (family, label, stop kind)
    "br:fl_rally_fail": ("Former leader", "Rally into a falling 50-day fails (O'Neil short)", "hi3"),
    "br:fl_break50": ("Former leader", "First close under the 50-day on volume (O'Neil)", "day_hi"),
    "br:fl_mrv": ("Former leader", "Mean-reversion alphas overbought, in a topped leader", "hi3"),
    "br:mrv_fade": ("Mean reversion", "Mean-reversion alphas overbought, in a downtrend", "hi3"),
    "br:ep_down": ("Gap", "Negative episodic pivot: gap down 4%+ on 3x volume, weak close", "day_hi"),
    "br:dc20_dn": ("Trend", "20-day low breakdown under a falling 150-day (Stage 4)", "n2"),
    "br:luk_fade": ("Luk", "Weak bounce rejected at converging falling EMAs, market pulling back (Luk)", "day_hi"),
    "br:ema_reject": ("Luk", "Weak bounce rejected at converging falling EMAs, any market", "day_hi"),
    "base:downtrend": ("Baseline", "Any name under a falling 50-day (baseline)", "hi10"),
}
BL_SETUPS: Dict[str, Tuple[str, str, str]] = {
    "bl:pullback_ma": ("Leader", f"Pullback to a rising {BL_MA}-day holds (RS 80+, Stage 2)", "lo3"),
    "bl:breakout55": ("Leader", "New 55-day closing high on volume (RS 80+, Stage 2)", "day_lo"),
    "bl:group_dip": ("Leader", "Mean-reversion alphas oversold, RS leader in a leading group", "lo3"),
    "bl:lead_mrv": ("Leader", "Mean-reversion alphas oversold, RS leader in Stage 2", "lo3"),
    "bl:mrv_dip": ("Mean reversion", "Mean-reversion alphas oversold, in an uptrend", "lo3"),
    "bl:ep_up": ("Gap", "Positive episodic pivot: gap up 4%+ on 3x volume, strong close", "day_lo"),
    "bl:dc20_up": ("Trend", "20-day high breakout over a rising 150-day (Stage 2)", "n2"),
    "base:uptrend": ("Baseline", f"Any name over a rising {BL_MA}-day (baseline)", "lo10"),
}
BR_STOP_LABEL = {"hi3": "highest high of the last 3 sessions", "day_hi": "signal-day high",
                 "n2": "close plus 2N (20-day true range)", "hi10": "10-day high", "lo3": "lowest low of the last 3 sessions",
                 "day_lo": "signal-day low", "n2l": "close less 2N", "lo10": "10-day low"}
BR_SIDE = {
    "bear": {"setups": BR_SETUPS, "base": "base:downtrend", "dir": -1, "debit": "Bear put debit spread",
             "credit": "Bear call credit spread", "debit_s": "bear put debit", "credit_s": "bear call credit",
             "d_type": "put", "c_type": "call", "key": "bsp_", "word": "short", "trend": "downtrend",
             "base_txt": "any name under a falling 50-day", "title": "Bear spreads"},
    "bull": {"setups": BL_SETUPS, "base": "base:uptrend", "dir": 1, "debit": "Bull call debit spread",
             "credit": "Bull put credit spread", "debit_s": "bull call debit", "credit_s": "bull put credit",
             "d_type": "call", "c_type": "put", "key": "bls_", "word": "long", "trend": "uptrend",
             "base_txt": f"any name over a rising {BL_MA}-day", "title": "Bull spreads"},
}
BR_DEFAULTS = {"uni": "list", "h": 5, "tgt": 1.5, "mode": "next_open", "cd": 5, "ivm": 1.15, "skew": 0.5, "cost": 3.0,
               "stock_bp": 10.0, "mrv": 15.0, "hold": 0.4, "split": "none", "px": 10.0, "dv": 10.0, "cc": "stop",
               "pricer": "flat", "hs_n": 15, "au_n": 120}
BR_FADE = {"conv_atr": 1.0, "bounce_atr": 1.0, "touch": 0.01, "pb_off": 0.03}   # Luk's fade (see br_fade_parts)
BR_FL_RS = 90.0          # a former leader: RS rating 90+ at some point in the last 252 sessions
BR_FL_OFF = 0.15         # topped: 15%+ under the 126-session closing high, under a falling 50-day
BL_LEAD_RS = 80.0        # an RS leader now (IBD's line for leaders)
BL_GROUP_RS = 80.0       # a leading group: the group's RS ranked 80+ across groups
BR_FILE = HERE / "data" / "former_leaders.csv"
BR_RATE = 0.04
BR_FEE = 0.0065          # $0.65 a contract, per share
BR_CAP_BP = 20.0         # half-spread cap for short-dated single-name options, bp of the stock
BR_WARMUP = 260
BR_LIVE_DTE = (2, 3, 4, 5, 7, 10, 14, 21, 30)


def _br_side(prm_or_side) -> str:
    s = prm_or_side.get("side", "bear") if isinstance(prm_or_side, dict) else (prm_or_side or "bear")
    return s if s in BR_SIDE else "bear"


def br_setup_info(sid: str) -> Tuple[str, str, str]:
    return BR_SETUPS.get(sid) or BL_SETUPS[sid]


def br_mrv_pct(P: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The composite's mean-reversion category on this panel: alphas #4, #24 and #30 (Kakushadze 2016), each as a
    cross-sectional percentile, averaged, then ranked again across names (0-100). Low = the most overbought in
    reversal terms (up three days, the low at the top of its 9-day range, far over the 100-day low): the end a fade
    trades. High = the most oversold (down three days, the low at the bottom of its range): the dip a bounce trades."""
    Q = {k: P[k].astype(float) for k in ("open", "high", "low", "close", "volume")}
    Q["vwap"] = P["vwap"].astype(float) if "vwap" in P else (Q["high"] + Q["low"] + Q["close"]) / 3.0
    A = compute_alphas(Q, {}, True, 5, ids=SELECTED_IDS["MRV"])
    pct = [A[i].rank(axis=1, pct=True).to_numpy(np.float32) for i in SELECTED_IDS["MRV"] if i in A]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(np.stack(pct), axis=0)
    out = pd.DataFrame(m, index=Q["close"].index, columns=Q["close"].columns)
    return (out.rank(axis=1, pct=True) * 100.0).astype("float32")


def br_states(o, h, l, c, v, rs) -> Dict[str, pd.DataFrame]:
    """Trend states for both sides as of each close (no look-ahead)."""
    s50 = c.rolling(50, min_periods=50).mean()
    s150 = c.rolling(150, min_periods=150).mean()
    fall50, rise50 = s50 < s50.shift(10), s50 > s50.shift(10)
    fall150, rise150 = s150 < s150.shift(20), s150 > s150.shift(20)
    hi126 = c.rolling(126, min_periods=60).max()
    hi252 = h.rolling(252, min_periods=120).max()
    leader = rs.rolling(252, min_periods=60).max() >= BR_FL_RS
    down = (c < s50) & fall50
    topped = leader & (c <= (1 - BR_FL_OFF) * hi126) & down
    s_bl = c.rolling(BL_MA, min_periods=BL_MA).mean()           # the bull side's line
    rise_bl = s_bl > s_bl.shift(10)
    up = (c > s_bl) & rise_bl
    stage2 = (c > s150) & rise150 & (s_bl > s150)
    lead = rs >= BL_LEAD_RS
    e21, e50 = c.ewm(span=21, min_periods=21).mean(), c.ewm(span=50, min_periods=50).mean()
    atr14 = _mc_atr(h, l, c, 14)
    return {"s50": s50, "s150": s150, "fall50": fall50, "fall150": fall150, "rise50": rise50, "rise150": rise150,
            "s_bl": s_bl, "rise_bl": rise_bl, "e21": e21, "e50": e50, "atr14": atr14,
            "hi126": hi126, "hi252": hi252, "leader": leader, "down": down, "topped": topped, "up": up,
            "stage2": stage2, "lead": lead}


def br_market_pullback(spy: Optional[pd.Series], off: float = BR_FADE["pb_off"]) -> Optional[pd.DataFrame]:
    """The market pulling back, as of each close: SPY under its 21-day EMA, or 3%+ under its 20-day closing high."""
    if spy is None or len(spy.dropna()) < 30:
        return None
    x = spy.dropna().astype(float)
    e21 = x.ewm(span=21, min_periods=21).mean()
    off20 = x / x.rolling(20, min_periods=10).max() - 1
    return pd.DataFrame({"below21": x < e21, "off20": off20, "pullback": (x < e21) | (off20 <= -off),
                         "vs21": x / e21 - 1})


def br_fade_parts(o, h, l, c, v, S: Dict[str, pd.DataFrame], prm: Dict[str, float] = BR_FADE) -> Dict[str, pd.DataFrame]:
    """Martin Luk's fade of the weak bounce, piece by piece, as of each close. Weak on the higher timeframe: under the
    50-day EMA, the 21 under the 50, both falling. Converging: the 21 and 50 within conv_atr ATRs of each other (the
    tighter, the likelier the rejection). A bounce: a close in the last three sessions at least bounce_atr ATRs over the
    lowest close of the ten sessions before it (so a slow grind lower, whose daily ranges alone put the highs an ATR
    over the low, doesn't count, and neither does a drop), on lighter volume than the 50-day average (weak). Rejection: the day trades up to within touch of the 21-day EMA
    and closes back under it, red, in the bottom half of its range."""
    e21, e50, atr = S["e21"], S["e50"], S["atr14"]
    rng_ = (h - l).where(h > l)
    weak = (c < e50) & (e21 < e50) & (e50 < e50.shift(10)) & (e21 < e21.shift(5))
    conv = (e50 - e21).abs() <= prm["conv_atr"] * atr
    rise = (c - c.shift(1).rolling(10, min_periods=5).min()).rolling(3, min_periods=1).max()
    bounce = rise >= prm["bounce_atr"] * atr
    light = v.rolling(3, min_periods=2).mean() <= v.rolling(50, min_periods=20).mean().shift(3)
    touched = h >= (1 - prm["touch"]) * e21
    reject = touched & (c < e21) & (c < o) & ((c - l) <= 0.5 * rng_)
    return {"weak": weak, "conv": conv, "bounce": bounce, "light": light, "touched": touched, "reject": reject,
            "setup": weak & conv & bounce & light,
            "spread_atr": (e50 - e21).abs() / atr, "bounce_atr": rise / atr,
            "bounce_vol": v.rolling(3, min_periods=2).mean() / v.rolling(50, min_periods=20).mean().shift(3)}


def br_signals(o, h, l, c, v, S: Dict[str, pd.DataFrame], mrv: Optional[pd.DataFrame], mrv_thr: float,
               side: str = "bear", ind_rs: Optional[pd.DataFrame] = None,
               mkt_pb: Optional[pd.Series] = None) -> Dict[str, pd.DataFrame]:
    s50 = S["s50"]
    rng_ = (h - l).where(h > l)
    lower_half = (c - l) <= 0.5 * rng_
    upper_half = (c - l) >= 0.5 * rng_
    vol50 = v.rolling(50, min_periods=20).mean().shift(1)
    gap = o / c.shift(1) - 1
    out = {}
    if side == "bull":
        sb = S["s_bl"]
        touched = (l <= 1.02 * sb).astype(float).rolling(3, min_periods=1).max() > 0
        lead2 = S["lead"] & S["stage2"]
        out["bl:pullback_ma"] = (lead2 & touched & (c > sb) & (c > o) & upper_half & (c.shift(5) > sb.shift(5)))
        out["bl:breakout55"] = lead2 & (c > c.rolling(55, min_periods=55).max().shift(1)) & (v >= 1.4 * vol50)
        if mrv is not None:
            os_ = mrv >= 100.0 - float(mrv_thr)
            out["bl:lead_mrv"] = lead2 & os_
            out["bl:mrv_dip"] = S["up"] & os_
            if ind_rs is not None:
                out["bl:group_dip"] = lead2 & os_ & (ind_rs.reindex(index=c.index, columns=c.columns) >= BL_GROUP_RS)
        out["bl:ep_up"] = (gap >= 0.04) & (v >= 3.0 * vol50) & upper_half
        out["bl:dc20_up"] = (h > h.rolling(20, min_periods=20).max().shift(1)) & (c > S["s150"]) & S["rise150"]
        return {k: x.fillna(False).astype(bool) for k, x in out.items()}
    tested = (h >= 0.98 * s50).astype(float).rolling(3, min_periods=1).max() > 0
    out["br:fl_rally_fail"] = (S["topped"] & tested & (c < s50) & (c < o) & lower_half
                               & (c.shift(5) < s50.shift(5)))
    above = (c > s50).astype(float).rolling(20, min_periods=20).sum().shift(1) >= 15
    out["br:fl_break50"] = (S["leader"] & (c < s50) & (c.shift(1) >= s50.shift(1)) & above & (v >= 1.4 * vol50)
                            & (c >= 0.75 * S["hi252"]))
    if mrv is not None:
        ob = mrv <= float(mrv_thr)
        out["br:fl_mrv"] = S["topped"] & ob
        out["br:mrv_fade"] = S["down"] & ob
    out["br:ep_down"] = (gap <= -0.04) & (v >= 3.0 * vol50) & lower_half
    out["br:dc20_dn"] = (l < l.rolling(20, min_periods=20).min().shift(1)) & (c < S["s150"]) & S["fall150"]
    if "e21" in S:
        fp = br_fade_parts(o, h, l, c, v, S)
        er = (fp["setup"] & fp["reject"]).fillna(False).astype(bool)
        out["br:ema_reject"] = er
        if mkt_pb is not None:
            pb = mkt_pb.reindex(c.index).fillna(False).astype(bool).to_numpy()[:, None]
            out["br:luk_fade"] = er & np.broadcast_to(pb, er.shape)
    return {k: x.fillna(False).astype(bool) for k, x in out.items()}


def br_label(O, Hh, L, C, ATR, ii, jj, stop_lvl, mode: str, win: int, tgt_r: float, horizon: int, cap_atr: float,
             cost_bp) -> Dict[str, np.ndarray]:
    """Short trades with the long ledger's labeler run on mirrored prices: each name's prices reflected about a level
    M above anything it traded (open, close -> M - open, M - close; high <-> M - low), so a stop above the entry is a
    stop under the mirrored entry and every barrier rule (gaps, fills, the time limit) carries over. R and the %
    return are recomputed with costs on the real prices."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        M = np.nanmax(np.where(np.isfinite(Hh), Hh, np.nan), axis=0).astype(float) * 3.0 + 1.0
    M = np.where(np.isfinite(M), M, 1e6)[None, :]
    lab = lg_label(M - O, M - L, M - Hh, M - C, ATR, ii, jj, M[0, jj] - np.asarray(stop_lvl, float), mode, win, tgt_r,
                   horizon, cap_atr, 0.5, 0.0)
    traded = lab["status"] == 0
    Mj = M[0, jj]
    entry, stop, exit_ = Mj - lab["entry"], Mj - lab["stop"], Mj - lab["exit"]
    R = lab["risk"]
    cost = 2.0 * np.broadcast_to(np.asarray(cost_bp, float), (len(ii),)).astype(float) / 1e4
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(traded, (entry - exit_) / R - cost * entry / R, np.nan)
        ret = np.where(traded, (entry - exit_) / entry - cost, np.nan)
    return {**lab, "entry": np.where(traded | np.isfinite(lab["entry"]), entry, np.nan), "stop": stop,
            "target": Mj - lab["target"], "exit": exit_, "r": r, "ret": ret}


def br_strike_step(px) -> np.ndarray:
    px = np.asarray(px, float)
    return np.select([px < 25, px < 100, px < 250, px < 500], [0.5, 1.0, 2.5, 5.0], 10.0)


def br_strikes(S0, stop, target, side: str = "bear", credit_short: str = "stop") -> Tuple[np.ndarray, ...]:
    """K1 long and K2 short for the debit spread, K3 short and K4 long for the credit spread, on a listed-style grid.
    Bear: long put at the money, short put at or under the target; short call at or over the stop (or the first
    strike over the entry), long call the same width higher. Bull: long call at the money, short call at or over the
    target; short put at or under the stop (or the first strike under the entry), long put the same width lower."""
    S0, stop, target = (np.asarray(x, float) for x in (S0, stop, target))
    step = br_strike_step(S0)
    K1 = np.round(S0 / step) * step
    if side == "bull":
        K2 = np.maximum(np.ceil(target / step) * step, K1 + step)
        w = K2 - K1
        K3 = (np.minimum(np.floor(stop / step) * step, K1 - step) if credit_short == "stop"
              else np.ceil(S0 / step) * step - step)
        K4 = K3 - w
        K4 = np.where(K4 > 0, K4, np.nan)
    else:
        K2 = np.maximum(np.minimum(np.floor(target / step) * step, K1 - step), step)
        w = K1 - K2
        K3 = (np.maximum(np.ceil(stop / step) * step, K1 + step) if credit_short == "stop"
              else np.floor(S0 / step) * step + step)
        K4 = K3 + w
    return K1, K2, K3, K4


# ── Heston (stochastic volatility) pricing for the spread ledgers ─────────────────────────────────────────────────────
# Lorig, *Introduction to Financial Derivatives* (CFRM 504 notes, ch. on stochastic volatility and the Heston model;
# github.com/mattlorig/intro-financial-derivatives): dS = rS dt + sqrt(v) S dW, dv = kappa(theta - v) dt +
# xi sqrt(v) dB, d<W,B> = rho dt. Priced with Lewis's single-integral formula on the characteristic function of
# ln(S_T / F) in the "little Heston trap" form (Albrecher et al. 2007), which stays on the principal branch.
HS_NODES = 32                   # Gauss-Legendre nodes per panel
_HS_GX, _HS_GW = np.polynomial.legendre.leggauss(HS_NODES)
HS_DEFAULT = {"hs_kappa": 3.0, "hs_theta_ratio": 1.0, "hs_nu": 2.0, "hs_pow": 0.5, "hs_rho": -0.5}
HS_BOUNDS = {"v0": (0.0016, 6.0), "kappa": (0.2, 20.0), "theta": (0.0016, 6.0), "xi": (0.05, 10.0), "rho": (-0.95, 0.6)}
HS_FILE = Path(os.getenv("LAB_HESTON_FILE") or (HERE / "data" / "heston_fit.json"))
HS_FIT_DTE = (3, 45)            # expiries fitted, days (the spread ledgers live 3-10 sessions)
HS_FIT_BAND = 0.25              # strikes within 25% of spot
HS_MAX_RMSE = 0.04              # a name's fit counts toward the pooled shape at 4 vol points RMSE or better
HS_PRIOR = 0.02                 # weight of the soft pull of kappa toward 3 and theta toward v0 (vol units per e-fold)
HS_RATIO_CLIP = (0.25, 4.0)     # the pooled theta / v0 (short expiries barely identify theta)
HS_PB_T = 2.5                   # the playbook's bar for a spread: return on risk > 0 at t 2.5+ (playbook.py bar.t_spread)
HS_BATCH = 20000


def hs_cf(w, T, v0, kappa, theta, xi, rho):
    """Characteristic function E[exp(i w ln(S_T/F))] of the Heston log-return to the forward, at complex w."""
    b = kappa - 1j * rho * xi * w
    d = np.sqrt(b * b + xi * xi * (1j * w + w * w))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    D = (b - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e)
    C = kappa * theta / (xi * xi) * ((b - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    return np.exp(C + D * v0)


def hs_price(S, K, T, r, call, v0, kappa, theta, xi, rho) -> np.ndarray:
    """European Heston prices, vectorized over every argument (Lewis: C = S - sqrt(S K) e^(-rT/2) / pi x
    integral_0^inf Re[e^(iuX) phi(u - i/2)] / (u^2 + 1/4) du, X = ln(F/K)). Composite Gauss-Legendre on [0, U]: U is
    set by each option's own variance x time (the integrand has died off by then), and the range is cut into enough
    32-node panels to follow e^(iuX)'s oscillation, so short-dated far strikes stay accurate. Puts by parity. Held
    inside the no-arbitrage bounds."""
    arrs = np.broadcast_arrays(*(np.asarray(x, float) for x in (S, K, T, r, v0, kappa, theta, xi, rho)),
                               np.asarray(call, bool))
    shp = arrs[0].shape
    S, K, T, r, v0, kappa, theta, xi, rho = (a.ravel().copy() for a in arrs[:9])
    call = arrs[9].ravel()
    m = len(S)
    out = np.full(m, np.nan)
    T = np.maximum(T, 1e-6)
    xi = np.maximum(xi, 1e-4)
    vlo = np.maximum(np.minimum(v0, theta), 4e-4)
    kT = np.maximum(kappa * T, 1e-8)
    vbar = np.maximum(theta + (v0 - theta) * (1 - np.exp(-kT)) / kT, 1e-6)      # E[average variance to T]
    U = np.clip(np.sqrt(90.0 / (vlo * T)), 40.0, 8000.0)
    X = np.log(S / K) + r * T
    cyc = np.abs(X) * U / (2 * np.pi)
    npan = np.clip(2 ** np.ceil(np.log2(np.maximum(cyc / 6.0, 1.0))), 4, 64).astype(int)
    for pn in np.unique(npan):
        rows = np.flatnonzero(npan == pn)
        edges = np.linspace(0.0, 1.0, pn + 1)
        a_, b_ = edges[:-1], edges[1:]
        xs = ((b_ - a_)[:, None] * (_HS_GX[None, :] + 1) / 2 + a_[:, None]).ravel()      # on [0, 1]
        ws = ((b_ - a_)[:, None] / 2 * _HS_GW[None, :]).ravel()
        step = max(1, HS_BATCH // len(xs) * 32)
        for a in range(0, len(rows), step):
            rr = rows[a:a + step]
            u = U[rr][:, None] * xs[None, :]
            wq = U[rr][:, None] * ws[None, :]
            col = lambda x: x[rr][:, None]
            phi = hs_cf(u - 0.5j, col(T), col(v0), col(kappa), col(theta), col(xi), col(rho))
            # control variate: Black-Scholes at the expected average variance, whose integral is known in closed
            # form, so the quadrature only carries the (small, smooth) difference
            phb = np.exp(-0.5 * col(vbar) * col(T) * (u * u + 0.25))
            integ = np.real(np.exp(1j * u * X[rr][:, None]) * (phi - phb)) / (u * u + 0.25)
            I = np.sum(integ * wq, axis=1)
            dk = K[rr] * np.exp(-r[rr] * T[rr])
            c_bs = av_bs(S[rr], K[rr], T[rr], np.sqrt(vbar[rr]), r[rr], True)
            c = c_bs - np.sqrt(S[rr] * K[rr]) * np.exp(-0.5 * r[rr] * T[rr]) / np.pi * I
            c = np.clip(c, np.maximum(S[rr] - dk, 0.0), S[rr])
            out[rr] = np.where(call[rr], c, c - S[rr] + dk)
    return out.reshape(shp)


def hs_xi(v0, nu: float, pw: float):
    """Vol of variance for a variance level: xi = nu x v0^pw (pw 0.5 = a lognormal vol of variance of nu)."""
    return float(nu) * np.power(np.maximum(np.asarray(v0, float), 1e-6), float(pw))


def hs_event_params(iv, T0, r, hs: Dict[str, float], S=None):
    """Per-event Heston parameters for the ledger: the pooled shape (kappa, theta / v0, nu, pw, rho) at each event's own
    level, with v0 set so the at-the-money implied vol at the entry's time to expiry equals `iv` (the ledger's level,
    HV20 x the IV multiple), so the two pricers differ only in the smile."""
    iv = np.asarray(iv, float)
    T0 = np.maximum(np.broadcast_to(np.asarray(T0, float), iv.shape), 1e-4)
    S = np.ones_like(iv) if S is None else np.asarray(S, float)
    k_, tr, nu, pw, rho = (float(hs[k]) for k in ("hs_kappa", "hs_theta_ratio", "hs_nu", "hs_pow", "hs_rho"))
    v0 = iv * iv
    for _ in range(2):                                   # match the ATM level: two fixed-point steps
        th = tr * v0
        px = hs_price(S, S, T0, r, True, v0, k_, th, hs_xi(v0, nu, pw), rho)
        h = av_bs_iv(px, S, S, T0, r, True)
        v0 = np.where(np.isfinite(h) & (h > 0), v0 * (iv / h) ** 2, v0)
    v0 = np.clip(v0, *HS_BOUNDS["v0"])
    return {"v0": v0, "kappa": np.full_like(v0, k_), "theta": tr * v0, "xi": hs_xi(v0, nu, pw), "rho": np.full_like(v0, rho)}


def hs_chain_points(cons: List[dict], spot: float, dte_lo: int = HS_FIT_DTE[0], dte_hi: int = HS_FIT_DTE[1],
                    band: float = HS_FIT_BAND) -> pd.DataFrame:
    """The out-of-the-money contracts a fit uses: puts under spot, calls at or over it, with an implied vol, inside the
    strike band and the expiry window (one row per strike and expiry)."""
    rows = []
    for c_ in cons:
        if not c_ or not c_.get("iv") or not c_.get("strike") or c_.get("dte") is None or c_.get("type") not in ("call", "put"):
            continue
        K, dte, typ = float(c_["strike"]), int(c_["dte"]), c_["type"]
        if not (dte_lo <= dte <= dte_hi) or abs(math.log(K / spot)) > band:
            continue
        if (typ == "put") != (K < spot):
            continue
        rows.append({"K": K, "dte": dte, "T": dte / 365.0, "iv": float(c_["iv"]), "call": typ == "call"})
    d = pd.DataFrame(rows)
    return d.drop_duplicates(["K", "dte"]).reset_index(drop=True) if len(d) else d


_HS_KEYS = ("v0", "kappa", "theta", "xi", "rho")


def _hs_to(p: Dict[str, float]) -> np.ndarray:
    """Parameters to the unbounded space the fit moves in (log for the positives, a scaled atanh for rho)."""
    lo, hi = HS_BOUNDS["rho"]
    z = (2 * (p["rho"] - lo) / (hi - lo)) - 1
    return np.array([math.log(p["v0"]), math.log(p["kappa"]), math.log(p["theta"]), math.log(p["xi"]),
                     math.atanh(float(np.clip(z, -0.999, 0.999)))])


def _hs_from(x: np.ndarray) -> Dict[str, float]:
    lo, hi = HS_BOUNDS["rho"]
    p = {"v0": math.exp(x[0]), "kappa": math.exp(x[1]), "theta": math.exp(x[2]), "xi": math.exp(x[3]),
         "rho": lo + (hi - lo) * (math.tanh(x[4]) + 1) / 2}
    for k in ("v0", "kappa", "theta", "xi"):
        p[k] = float(np.clip(p[k], *HS_BOUNDS[k]))
    return p


def hs_fit(pts: pd.DataFrame, spot: float, r: float = BR_RATE, init: Optional[Dict[str, float]] = None,
           iters: int = 60) -> Optional[Dict[str, Any]]:
    """One name's Heston fit to its smile: Levenberg-Marquardt (numpy only) on price errors over each quote's
    Black-Scholes vega, which is the implied-vol error to first order, plus a soft pull of kappa toward 3 and theta
    toward v0 (short expiries barely see them). Returns the parameters, the fitted IVs and the RMSE in vol."""
    if pts is None or len(pts) < 8:
        return None
    K, T, iv, call = (pts[c].to_numpy() for c in ("K", "T", "iv", "call"))
    S = np.full(len(K), float(spot))
    mkt = av_bs(S, K, T, iv, r, call)
    sq = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * iv * iv) * T) / (iv * sq)
    vega = np.maximum(S * np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * sq, 1e-4 * spot * sq)
    near = np.argsort(np.abs(np.log(K / spot)) + 0.02 * np.abs(T - np.median(T)))[:4]
    atm = float(np.median(iv[near]))
    p0 = init or {"v0": atm * atm, "kappa": 3.0, "theta": atm * atm, "xi": 2.0 * atm, "rho": -0.4}
    x = _hs_to(p0)

    def resid(x_):
        p = _hs_from(x_)
        mod = hs_price(S, K, T, r, call, p["v0"], p["kappa"], p["theta"], p["xi"], p["rho"])
        pri = HS_PRIOR * np.array([math.log(p["kappa"] / 3.0), math.log(p["theta"] / p["v0"])])
        return np.concatenate([(mod - mkt) / vega, pri])

    rv = resid(x)
    cost = float(rv @ rv)
    lam = 1e-2
    for _ in range(iters):
        J = np.empty((len(rv), len(x)))
        for k in range(len(x)):
            h = 1e-4 * max(1.0, abs(x[k]))
            xk = x.copy()
            xk[k] += h
            J[:, k] = (resid(xk) - rv) / h
        A, g = J.T @ J, J.T @ rv
        improved = False
        for _try in range(8):
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            xn = x + step
            rn = resid(xn)
            cn = float(rn @ rn)
            if np.isfinite(cn) and cn < cost:
                x, rv, cost, lam, improved = xn, rn, cn, max(lam / 3, 1e-7), True
                break
            lam *= 4
        if not improved or float(np.max(np.abs(step))) < 1e-6:
            break
    p = _hs_from(x)
    mod = hs_price(S, K, T, r, call, p["v0"], p["kappa"], p["theta"], p["xi"], p["rho"])
    fit_iv = av_bs_iv(mod, S, K, T, r, call)
    err = fit_iv - iv
    return {**p, "n": int(len(K)), "rmse": float(np.sqrt(np.nanmean(err ** 2))), "atm_iv": atm,
            "fit_iv": fit_iv, "pts": pts.assign(fit_iv=fit_iv)}


def hs_pool(fits: Dict[str, Dict[str, Any]], max_rmse: float = HS_MAX_RMSE) -> Dict[str, Any]:
    """The shape the ledgers use, pooled over the names that fit well: medians of kappa, theta / v0 and rho, and the
    vol of variance as xi = nu x v0^pw (pw from a regression of ln xi on ln v0 across 8+ names, held to 0.25-1.25;
    0.5 otherwise)."""
    good = {k: f for k, f in fits.items() if f and np.isfinite(f.get("rmse", np.nan)) and f["rmse"] <= max_rmse}
    if not good:
        return {**HS_DEFAULT, "n_names": 0, "source": "defaults"}
    v0 = np.array([f["v0"] for f in good.values()])
    xi = np.array([f["xi"] for f in good.values()])
    pw = 0.5
    if len(good) >= 8 and np.ptp(np.log(v0)) > 0.3:
        pw = float(np.clip(np.polyfit(np.log(v0), np.log(xi), 1)[0], 0.25, 1.25))
    return {"hs_kappa": float(np.median([f["kappa"] for f in good.values()])),
            "hs_theta_ratio": float(np.clip(np.median([f["theta"] / f["v0"] for f in good.values()]), *HS_RATIO_CLIP)),
            "hs_nu": float(np.median(xi / v0 ** pw)), "hs_pow": pw,
            "hs_rho": float(np.median([f["rho"] for f in good.values()])), "n_names": len(good),
            "source": "fitted"}


def hs_load() -> Dict[str, Any]:
    """The saved fit (data/heston_fit.json), or the defaults with source 'defaults'."""
    try:
        d = json.loads(HS_FILE.read_text())
        if all(k in d.get("pooled", {}) for k in HS_DEFAULT):
            return d
    except Exception:
        pass
    return {"pooled": {**HS_DEFAULT, "n_names": 0, "source": "defaults"}, "names": {}, "asof": None}


def hs_calibrate(cfg, names: List[str], bars: Dict[str, pd.DataFrame], dte_hi: int = HS_FIT_DTE[1], progress=None,
                 save: bool = True) -> Dict[str, Any]:
    """Fit every name's smile from today's chains (Massive, or the demo chain), pool the shape and save it with each
    name's fit, its market ATM IV over its 20-day realized vol (the chains' own IV multiple) and the source."""
    fits, rows, smiles = {}, [], {}
    for k, sym in enumerate(names):
        if progress is not None:
            progress.progress(k / max(len(names), 1), text=f"Heston fit: {sym} ({k + 1} of {len(names)})")
        df = bars.get(sym)
        if df is None or len(df) < 30:
            continue
        spot = float(df["close"].iloc[-1])
        hv = _n(np.log(df["close"]).diff().iloc[-20:].std() * math.sqrt(252), 0.3)
        try:
            raw = fetch_chain(sym, dte_hi, cfg["source"], cfg.get("key"), spot, hv, cfg.get("strip", False), band=HS_FIT_BAND + 0.05)
        except Exception:
            continue
        cons = [x for x in (extract_contract(q, date.today()) for q in raw) if x]
        pts = hs_chain_points(cons, spot)
        f = hs_fit(pts, spot)
        if not f:
            continue
        fits[sym] = f
        smiles[sym] = f["pts"].assign(sym=sym, spot=spot)
        rows.append({"sym": sym, "spot": spot, "n": f["n"], "rmse": f["rmse"], "atm_iv": f["atm_iv"], "hv20": hv,
                     "iv_hv": f["atm_iv"] / hv if hv > 0 else np.nan, **{k_: f[k_] for k_ in _HS_KEYS}})
    if progress is not None:
        progress.empty()
    pooled = hs_pool(fits)
    T_ = pd.DataFrame(rows)
    out = {"pooled": pooled, "asof": date.today().isoformat(), "source": cfg["source"],
           "names": {r_["sym"]: {k_: (None if isinstance(v_, float) and not np.isfinite(v_) else v_) for k_, v_ in r_.items()}
                     for r_ in rows},
           "iv_hv_median": float(T_["iv_hv"].median()) if len(T_) else None}
    pts_all = pd.concat(list(smiles.values()), ignore_index=True) if smiles else pd.DataFrame()
    if save:
        HS_FILE.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(HS_FILE, json.loads(json.dumps(out, default=lambda o: float(o) if isinstance(o, np.floating) else str(o))))
        if len(pts_all):
            tmp = HS_FILE.with_suffix(".parquet.tmp")
            pts_all.to_parquet(tmp, index=False)
            os.replace(tmp, HS_FILE.with_suffix(".parquet"))
    out["table"] = T_
    out["smiles"] = pts_all
    return out


def hs_load_points() -> pd.DataFrame:
    """The quotes the saved fit used, with each name's own fitted IV (data/heston_fit.parquet)."""
    try:
        return pd.read_parquet(HS_FILE.with_suffix(".parquet"))
    except Exception:
        return pd.DataFrame()


def br_price_spreads(C: np.ndarray, dates: pd.DatetimeIndex, jj: np.ndarray, e: np.ndarray, entry: np.ndarray,
                     stop: np.ndarray, target: np.ndarray, exit_i: np.ndarray, hv: np.ndarray, horizon: int,
                     iv_mult: float = 1.15, skew: float = 0.5, cost_frac: float = 0.03, r: float = BR_RATE,
                     cap_bp: float = BR_CAP_BP, credit_short: str = "stop", side: str = "bear", pricer: str = "flat",
                     hs: Optional[Dict[str, float]] = None) -> Dict[str, np.ndarray]:
    """Both spreads on each traded event's actual path, expiring at the close of the trade's last session (entry
    session + horizon - 1). Opened at the entry price with T from the open to that close; marked at each close with
    Black-Scholes (short-dated, so the early-exercise premium is left out) at the entry IV: HV20 x iv_mult, with a
    put skew iv(K) = iv x (1 - skew x ln(K/S)) that holds its shape in moneyness. Strikes from br_strikes.
    Two exits: 'follow' closes the spread at the close of the day the share trade exits; 'hold' to expiry. Costs: half
    the estimated bid-ask on every leg traded (a share of the price, capped at cap_bp of the stock, a cent at least;
    nothing to close a leg that expires worthless) plus the commission. Returns return on the spread's risk (debit
    paid, or width less credit) for the debit (db_) and the credit (cr_) spread.
    pricer='heston': each event's legs are priced under Heston with the pooled shape `hs` (hs_event_params), its
    at-the-money vol at entry set to the same IV, so the two pricers differ only in the smile; marks keep the entry's
    parameters, as the fixed skew keeps its shape in moneyness."""
    m = len(e)
    n = C.shape[0]
    out = {k: np.full(m, np.nan) for k in ("K1", "K2", "K3", "K4", "dte", "iv", "db_debit", "db_risk", "db_follow",
                                            "db_hold", "cr_credit", "cr_risk", "cr_follow", "cr_hold")}
    if not m:
        return out
    exp_i = e + int(horizon) - 1
    ok = (e >= 0) & (exp_i < n) & np.isfinite(entry) & np.isfinite(stop) & np.isfinite(target) & np.isfinite(hv)
    if not ok.any():
        return out
    idx = np.flatnonzero(ok)
    e_, x_, j_ = e[idx], exp_i[idx], jj[idx]
    S0 = entry[idx]
    K1, K2, K3, K4 = br_strikes(S0, stop[idx], target[idx], side, credit_short)
    d_call = BR_SIDE[side]["d_type"] == "call"
    c_call = BR_SIDE[side]["c_type"] == "call"
    iv = np.maximum(hv[idx] * iv_mult, 0.12)
    dnum = dates.values.astype("datetime64[D]").astype(np.int64)
    days_left = lambda t_: (dnum[x_] - dnum[t_]).astype(float)
    use_hs = pricer == "heston"
    if use_hs:
        hp = hs_event_params(iv, (days_left(e_) + 0.27) / 365.0, r, {**HS_DEFAULT, **(hs or {})}, entry[idx])

    def one(S, K, T_, call):
        intr = np.maximum(S - K, 0) if call else np.maximum(K - S, 0)
        Kx = np.where(np.isfinite(K), K, S)
        if use_hs:
            live = np.broadcast_to(np.asarray(T_, float), np.shape(S)) > 1e-9
            px = np.array(intr, float, copy=True)
            if live.any():
                Tl = np.broadcast_to(np.asarray(T_, float), np.shape(S))[live]
                px[live] = hs_price(S[live], Kx[live], Tl, r, call, hp["v0"][live], hp["kappa"][live], hp["theta"][live],
                                    hp["xi"][live], hp["rho"][live])
            return np.where(np.isfinite(K), px, np.nan)
        sig = iv * np.clip(1 - skew * np.log(K / S), 0.5, 2.0)
        px = av_bs(S, Kx, np.maximum(T_, 1e-6), sig, r, call)
        return np.where(T_ <= 1e-9, intr, px)

    def legs(S, T_):
        return one(S, K1, T_, d_call), one(S, K2, T_, d_call), one(S, K3, T_, c_call), one(S, K4, T_, c_call)

    def hs(px, S):
        h_ = av_half_spread(px, S, "stock", cost_frac, cap_bp)
        return np.where(px > 0.005, h_ + BR_FEE, 0.0)

    T0 = (days_left(e_) + 0.27) / 365.0                     # from the open to the expiry close
    a1, a2, a3, a4 = legs(S0, T0)
    deb0, cred0 = a1 - a2, a3 - a4
    c_in_db = hs(a1, S0) + hs(a2, S0)
    c_in_cr = hs(a3, S0) + hs(a4, S0)
    width = np.abs(K2 - K1)

    def value_at(t_idx, at_expiry):
        S_ = C[t_idx, j_].astype(float)
        T_ = np.where(at_expiry, 0.0, days_left(t_idx) / 365.0)
        b1, b2, b3, b4 = legs(S_, T_)
        fee = lambda b: np.where(b > 0.005, BR_FEE, 0.0)
        c_db = np.where(at_expiry, fee(b1) + fee(b2), hs(b1, S_) + hs(b2, S_))
        c_cr = np.where(at_expiry, fee(b3) + fee(b4), hs(b3, S_) + hs(b4, S_))
        return b1 - b2, b3 - b4, c_db, c_cr

    xi = np.where((exit_i[idx] >= e_) & (exit_i[idx] <= x_), exit_i[idx], x_)
    vf, lf, cvf, clf = value_at(xi, xi >= x_)
    vh, lh, cvh, clh = value_at(x_, np.ones(len(idx), bool))
    db_risk = deb0 + c_in_db
    cr_risk = width - cred0 + c_in_cr
    with np.errstate(invalid="ignore", divide="ignore"):
        out["db_follow"][idx] = (vf - deb0 - c_in_db - cvf) / db_risk
        out["db_hold"][idx] = (vh - deb0 - c_in_db - cvh) / db_risk
        out["cr_follow"][idx] = (cred0 - lf - c_in_cr - clf) / cr_risk
        out["cr_hold"][idx] = (cred0 - lh - c_in_cr - clh) / cr_risk
    for k, val in (("K1", K1), ("K2", K2), ("K3", K3), ("K4", K4), ("iv", iv), ("db_debit", deb0), ("db_risk", db_risk),
                   ("cr_credit", cred0), ("cr_risk", cr_risk), ("dte", days_left(e_) + 0.27)):
        out[k][idx] = val
    bad = ~(out["db_risk"] > 0) | ~(out["cr_risk"] > 0) | ~(out["cr_credit"] > 0.01) | ~np.isfinite(out["K4"])
    for k in ("cr_follow", "cr_hold"):
        out[k][bad] = np.nan
    for k in ("db_follow", "db_hold"):
        out[k][~(out["db_risk"] > 0)] = np.nan
    return out


def br_chunk(P: Dict[str, pd.DataFrame], rs: pd.DataFrame, mrv: Optional[pd.DataFrame], prm: Dict[str, Any],
             X: Optional[Dict[str, pd.DataFrame]] = None, pb: Optional[pd.Series] = None) -> Dict[str, Any]:
    """Signals, labels, spread prices and entry features for one block of names (one shared date index)."""
    side = _br_side(prm)
    SET = BR_SIDE[side]["setups"]
    bull = side == "bull"
    o, h, l, c, v = (P[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    idx, cols = c.index, c.columns
    n = len(idx)
    H, cd, warm = int(prm["horizon"]), int(prm["cooldown"]), int(prm.get("warmup", BR_WARMUP))
    rs = rs.reindex(index=idx, columns=cols)
    mrv = mrv.reindex(index=idx, columns=cols) if mrv is not None else None
    ind = (X or {}).get("ind_rs")
    ind = ind.reindex(index=idx, columns=cols) if ind is not None else None
    atr = _mc_atr(h, l, c, 14)
    S = br_states(o, h, l, c, v, rs)
    dv20 = (c * v).rolling(20, min_periods=15).mean()
    elig = (c >= float(prm["min_price"])) & (dv20 >= float(prm["min_dv"]) * 1e6)
    elig.iloc[:warm] = False
    elig_np = elig.to_numpy()
    sigs = br_signals(o, h, l, c, v, S, mrv, float(prm.get("mrv_thr", 15.0)), side, ind, pb)
    n20 = _mc_atr(h, l, c, 20)
    stops = {"hi3": h.rolling(3, min_periods=1).max(), "day_hi": h, "n2": c + 2.0 * n20,
             "hi10": h.rolling(10, min_periods=5).max(), "lo3": l.rolling(3, min_periods=1).min(), "day_lo": l,
             "n2l": c - 2.0 * n20, "lo10": l.rolling(10, min_periods=5).min()}
    St = {k: x.to_numpy(float) for k, x in stops.items()}
    ids, II, JJ, LV = [], [], [], []
    for sid, sig in sigs.items():
        ev = lg_first(sig, cd).to_numpy() & elig_np
        ii, jj = np.nonzero(ev)
        if not len(ii):
            continue
        kind = SET[sid][2]
        kind = "n2l" if (bull and kind == "n2") else kind
        ids.append(np.full(len(ii), sid, dtype=object))
        II.append(ii)
        JJ.append(jj)
        LV.append(St[kind][ii, jj])
    trend = (S["up"] if bull else S["down"]).to_numpy() & elig_np
    rows_ok = np.zeros(n, bool)
    rows_ok[warm::max(1, int(prm.get("base_step", 5)))] = True
    bi, bj = np.nonzero(trend & rows_ok[:, None])
    base_id = BR_SIDE[side]["base"]
    if len(bi):
        ids.append(np.full(len(bi), base_id, dtype=object))
        II.append(bi)
        JJ.append(bj)
        LV.append(St["lo10" if bull else "hi10"][bi, bj])
    fwd = (BR_SIDE[side]["dir"] * (c.shift(-H) / o.shift(-1) - 1)).to_numpy(float)   # in at the next open, out at close i+H
    fu = np.where(trend & np.isfinite(fwd), fwd, np.nan)
    base_sum, base_cnt = np.nansum(fu, axis=1), np.isfinite(fu).sum(axis=1)
    if not II:
        return {"ev": pd.DataFrame(), "base_sum": base_sum, "base_cnt": base_cnt}
    sid_a, ii, jj, lvl = np.concatenate(ids), np.concatenate(II), np.concatenate(JJ), np.concatenate(LV)
    O, Hh, L, C, A = (x.to_numpy(np.float32) for x in (o, h, l, c, atr))
    ref = C[ii, jj].astype(float)
    if bull:
        bad = ~np.isfinite(lvl) | (lvl >= ref)
        lvl = np.where(bad, St["lo10"][ii, jj], lvl)
        bad = ~np.isfinite(lvl) | (lvl >= ref)
        lvl = np.where(bad, ref - A[ii, jj], lvl)
        lab = lg_label(O, Hh, L, C, A, ii, jj, lvl, str(prm["mode"]), int(prm.get("win", 1)), float(prm["tgt"]), H,
                       float(prm.get("cap", 3.0)), 0.5, float(prm["cost"]))
    else:
        bad = ~np.isfinite(lvl) | (lvl <= ref)
        lvl = np.where(bad, St["hi10"][ii, jj], lvl)
        bad = ~np.isfinite(lvl) | (lvl <= ref)
        lvl = np.where(bad, ref + A[ii, jj], lvl)
        lab = br_label(O, Hh, L, C, A, ii, jj, lvl, str(prm["mode"]), int(prm.get("win", 1)), float(prm["tgt"]), H,
                       float(prm.get("cap", 3.0)), float(prm["cost"]))
    hv = (np.log(c).diff().rolling(20, min_periods=15).std() * math.sqrt(252)).to_numpy(float)[ii, jj]
    tr = lab["status"] == 0
    sp = br_price_spreads(C, idx, jj, np.where(tr, lab["e"], -1), lab["entry"], lab["stop"], lab["target"],
                          lab["exit_i"], hv, H, float(prm["iv_mult"]), float(prm["skew"]), float(prm["opt_cost"]),
                          credit_short=str(prm.get("cc_short", "stop")), side=side, pricer=str(prm.get("pricer", "flat")),
                          hs=br_hs_params(prm))
    with np.errstate(invalid="ignore", divide="ignore"):
        s_ma = S["s_bl" if bull else "s50"].to_numpy(float)
        feats = {"atr_pct": (A[ii, jj] / ref * 100), "ext_ma": (ref / s_ma[ii, jj] - 1) * 100,
                 "off_hi126": (ref / S["hi126"].to_numpy(float)[ii, jj] - 1) * 100,
                 "off_hi252": (ref / S["hi252"].to_numpy(float)[ii, jj] - 1) * 100,
                 "rs_rating": rs.to_numpy(float)[ii, jj], "mrv_pct": mrv.to_numpy(float)[ii, jj] if mrv is not None else np.nan,
                 "topped": S["topped"].to_numpy(float)[ii, jj], "leader": S["leader"].to_numpy(float)[ii, jj],
                 "lead": S["lead"].to_numpy(float)[ii, jj], "stage2": S["stage2"].to_numpy(float)[ii, jj],
                 "ind_rs": ind.to_numpy(float)[ii, jj] if ind is not None else np.nan,
                 "hv20": hv, "dv20_m": dv20.to_numpy(float)[ii, jj] / 1e6,
                 "vol_ratio": (v / v.rolling(50, min_periods=20).mean().shift(1)).to_numpy(float)[ii, jj],
                 "gap": ((o / c.shift(1) - 1) * 100).to_numpy(float)[ii, jj]}
    out = pd.DataFrame({"setup": sid_a, "ticker": np.asarray(cols)[jj], "i": ii, "date": idx[ii], "status": lab["status"],
                        "outcome": lab["outcome"], "entry": lab["entry"], "stop": lab["stop"], "target": lab["target"],
                        "exit_px": lab["exit"], "risk": lab["risk"], "r": lab["r"], "ret": lab["ret"],
                        "mfe_r": lab["mfe_r"], "mae_r": lab["mae_r"], "hold": lab["hold"], "capped": lab["capped"],
                        "fwd": fwd[ii, jj], "signal_close": ref, "stop_plan": lvl,
                        "exit_date": pd.DatetimeIndex(idx[np.clip(lab["exit_i"], 0, n - 1)]).where(lab["exit_i"] >= 0)})
    for k, a in {**feats, **sp}.items():
        out[k] = np.asarray(a, float).astype(np.float32)
    return {"ev": out, "base_sum": base_sum, "base_cnt": base_cnt}


def br_run(P: Dict[str, pd.DataFrame], spy: Optional[pd.Series], clim, prm: Dict[str, Any], label: str,
           progress=None, chunk: Optional[int] = None, extra: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, Any]:
    """The ledger for one universe and one side. RS rating and the mean-reversion percentile are cross-sectional, so
    they're computed on every name at once; the rest goes block by block. `extra` adds name-by-date panels (the
    list universe passes its industry RS, which the leading-group setup needs)."""
    t0 = time.time()
    side = _br_side(prm)
    P = {k: P[k].iloc[-MC_MAX_ROWS:] for k in ("open", "high", "low", "close", "volume", "vwap") if k in P}
    idx = P["close"].index
    cols = list(P["close"].columns)
    if progress is not None:
        progress.progress(0.02, text=f"{label}: RS ratings and the mean-reversion alphas")
    chunk = int(chunk or LG_CHUNK)
    rs = lg_rs_rating(P["close"].astype(float))
    mrv = br_mrv_pct(P)
    X = {k: x.reindex(index=idx, columns=cols) for k, x in (extra or {}).items() if x is not None}
    mpb = br_market_pullback(spy)
    pb = mpb["pullback"].reindex(idx).fillna(False) if mpb is not None else None
    base_sum, base_cnt = np.zeros(len(idx)), np.zeros(len(idx))
    parts = []
    nb = max(1, math.ceil(len(cols) / chunk))
    for b in range(nb):
        cc = cols[b * chunk:(b + 1) * chunk]
        if progress is not None:
            progress.progress(0.05 + 0.9 * b / nb, text=f"{label}: names {b * chunk + 1}-{b * chunk + len(cc)} of {len(cols)}")
        res = br_chunk({k: P[k][cc] for k in P}, rs[cc], mrv[cc], prm, {k: x[cc] for k, x in X.items()}, pb)
        base_sum += res["base_sum"]
        base_cnt += res["base_cnt"]
        if len(res["ev"]):
            parts.append(res["ev"])
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    base = pd.Series(np.where(base_cnt > 0, base_sum / np.maximum(base_cnt, 1), np.nan), index=idx)
    if len(ev):
        ev["xs"] = (ev["fwd"].to_numpy() - base.to_numpy()[ev["i"].to_numpy()]).astype(float)
        ctx = lg_spy_context(spy, clim, idx)
        for k_ in ("spy_cycle", "spy_r20", "climate"):
            if k_ in ctx:
                ev[k_] = ctx[k_].to_numpy()[ev["i"].to_numpy()]
        ev["family"] = ev["setup"].map(lambda s: br_setup_info(s)[0])
        ev["outcome_txt"] = ev["outcome"].map(LG_OUTCOME).fillna("")
        ev["status_txt"] = ev["status"].map(LG_STATUS)
    c = P["close"]
    S_last = br_states(*(P[k].iloc[-300:].astype(float) for k in ("open", "high", "low", "close", "volume")),
                       rs.iloc[-300:])
    fl = pd.DataFrame({"close": c.iloc[-1], "rs_now": rs.iloc[-1], "rs_max_252": rs.iloc[-252:].max(),
                       "off_hi126": (c.iloc[-1] / S_last["hi126"].iloc[-1] - 1) * 100,
                       "off_hi252": (c.iloc[-1] / S_last["hi252"].iloc[-1] - 1) * 100,
                       "vs_50d": (c.iloc[-1] / S_last["s50"].iloc[-1] - 1) * 100,
                       "vs_bl_ma": (c.iloc[-1] / S_last["s_bl"].iloc[-1] - 1) * 100,
                       "topped": S_last["topped"].iloc[-1].astype(bool), "leader": S_last["leader"].iloc[-1].astype(bool),
                       "lead": S_last["lead"].iloc[-1].astype(bool), "stage2": S_last["stage2"].iloc[-1].astype(bool),
                       "mrv_pct": mrv.iloc[-1],
                       "ind_rs": X["ind_rs"].iloc[-1] if "ind_rs" in X else np.nan})
    return {"ev": ev, "base": base, "label": label, "n_names": len(cols), "first": idx[0], "last": idx[-1],
            "secs": time.time() - t0, "prm": dict(prm), "fl": fl, "mrv_last": mrv.iloc[-1], "idx_last": idx[-1],
            "side": side, "has_groups": "ind_rs" in X, "C": P["close"].astype(np.float32),
            "TP": (P["vwap"].where(P["vwap"].notna(), (P["high"] + P["low"] + P["close"]) / 3) if "vwap" in P
                   else (P["high"] + P["low"] + P["close"]) / 3).astype(np.float32)}


BR_SPREAD_COLS = ("db_follow", "db_hold", "cr_follow", "cr_hold")
BR_PRICE_COLS = ("K1", "K2", "K3", "K4", "dte", "iv", "db_debit", "db_risk", "db_follow", "db_hold", "cr_credit", "cr_risk",
                 "cr_follow", "cr_hold")


def br_hs_params(prm: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """The Heston shape a ledger was built with (its parameters carry it, so a saved ledger can be rebuilt the same
    way), or None under the fixed skew."""
    if str(prm.get("pricer", "flat")) != "heston":
        return None
    return {k: float(prm.get(k, v)) for k, v in HS_DEFAULT.items()}


def br_with_pricer(prm: Dict[str, Any], pricer: str, hs: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """The same parameters under another pricer (the Heston shape from `hs`, else the saved fit)."""
    out = {k: v for k, v in prm.items() if k not in HS_DEFAULT}
    out["pricer"] = pricer
    if pricer == "heston":
        src = hs or hs_load()["pooled"]
        out.update({k: round(float(src.get(k, v)), 4) for k, v in HS_DEFAULT.items()})
    return out


def br_reprice(run: Dict[str, Any], prm: Dict[str, Any]) -> pd.DataFrame:
    """The ledger's traded events with both spreads priced again under `prm` (another pricer or skew), on the same
    paths: same entries, stops, targets, exits and realized vol, so nothing but the option prices changes."""
    ev = run["ev"]
    C = run.get("C")
    if ev is None or not len(ev) or C is None:
        return ev
    idx, cols = C.index, C.columns
    jj = cols.get_indexer(ev["ticker"].to_numpy())
    xi = idx.get_indexer(pd.DatetimeIndex(ev["exit_date"]))
    hold = ev["hold"].to_numpy(np.int64)
    tr = (ev["status"].to_numpy() == 0) & (xi >= 0) & (jj >= 0)
    e = np.where(tr, xi - hold + 1, -1)
    sp = br_price_spreads(C.to_numpy(np.float32), idx, np.where(jj >= 0, jj, 0), e, ev["entry"].to_numpy(float),
                          ev["stop"].to_numpy(float), ev["target"].to_numpy(float), np.where(tr, xi, -1),
                          ev["hv20"].to_numpy(float), int(prm["horizon"]), float(prm["iv_mult"]), float(prm["skew"]),
                          float(prm["opt_cost"]), credit_short=str(prm.get("cc_short", "stop")), side=_br_side(prm),
                          pricer=str(prm.get("pricer", "flat")), hs=br_hs_params(prm))
    out = ev.copy()
    for k in BR_PRICE_COLS:
        out[k] = np.asarray(sp[k], float).astype(np.float32)
    return out


def br_pricer_compare(ev_a: pd.DataFrame, ev_b: pd.DataFrame, hold: float, horizon: int, side: str,
                      labels: Tuple[str, str] = ("flat", "heston")) -> Dict[str, Any]:
    """Both spreads' scoreboards under two pricers on the same trades, setup by setup: return on risk, its t, the win
    rate and whether the spread clears the playbook's bar (signal PROVEN or PROMISING, return on risk > 0 at t 2.5+),
    with the setups whose answer changes; plus how the entry prices themselves moved."""
    a, b = labels
    sa, _ = br_score(ev_a, "none", hold, horizon, side)
    sb_, _ = br_score(ev_b, "none", hold, horizon, side)
    if not len(sa) or not len(sb_):
        return {"table": pd.DataFrame(), "prices": {}}
    keep = ["setup_id", "verdict", "events", "db_follow", "t_db_follow", "win_db_follow", "cr_follow", "t_cr_follow",
            "win_cr_follow"]
    A = sa[sa["split"] == "all"][[c for c in keep if c in sa]].set_index("setup_id")
    B = sb_[sb_["split"] == "all"][[c for c in keep if c in sb_]].set_index("setup_id")
    T = A.join(B.drop(columns=["verdict", "events"], errors="ignore"), lsuffix=f"_{a}", rsuffix=f"_{b}", how="inner")
    sig_ok = T["verdict"].isin(["PROVEN", "PROMISING"])
    for book in ("db", "cr"):
        for lab in labels:
            ror, t_ = T[f"{book}_follow_{lab}"].astype(float), T[f"t_{book}_follow_{lab}"].astype(float)
            T[f"pass_{book}_{lab}"] = sig_ok & (ror > 0) & (t_ >= HS_PB_T)
        T[f"chg_{book}"] = T[f"pass_{book}_{a}"] != T[f"pass_{book}_{b}"]
        T[f"d_{book}"] = T[f"{book}_follow_{b}"].astype(float) - T[f"{book}_follow_{a}"].astype(float)
    T = T.reset_index()
    T["setup"] = T["setup_id"].map(lambda s_: br_setup_info(s_)[1])
    tr = (ev_a["status"] == 0) & np.isfinite(ev_a["db_debit"].astype(float)) & np.isfinite(ev_b["db_debit"].astype(float))
    trc = tr & np.isfinite(ev_a["cr_credit"].astype(float)) & np.isfinite(ev_b["cr_credit"].astype(float)) & (ev_a["cr_credit"] > 0.01)
    with np.errstate(invalid="ignore", divide="ignore"):
        prices = {"debit_ratio": float(np.nanmedian(ev_b.loc[tr, "db_debit"].astype(float) / ev_a.loc[tr, "db_debit"].astype(float))),
                  "credit_ratio": float(np.nanmedian(ev_b.loc[trc, "cr_credit"].astype(float) / ev_a.loc[trc, "cr_credit"].astype(float))),
                  "n": int(tr.sum())}
    return {"table": T, "prices": prices, "labels": labels}


# ── Pricer audit: the ledger's option prices against real prints ──────────────────────────────────────────────────────
# Massive's Options Starter keeps two years of daily bars for every contract, expired ones included (trades, not
# quotes; no past IVs or greeks). For the ledger's spreads in that window, each is mapped to the listed contracts
# (the first listed expiry on or after the ledger's own expiry, the listed strikes nearest the ledger's), their bars
# are fetched, and three things are checked on the same real contracts: the IV level (implied from the prints vs the
# stock's 20-day realized vol), the smile's shape (vs the fixed skew and vs Heston), and the spreads' returns on risk
# (from the prints vs both pricers).
AU_DAYS = 728                    # the Starter window: two years of option bars
AU_PER_SETUP = 120               # newest traded events audited per setup (and the baseline)
AU_WORKERS = 12
AU_EXP_SLACK = 14                # a listed expiry up to 14 days after the ledger's own
AU_DIR = Path(os.getenv("LAB_OPT_BARS") or (HERE / "data" / "opt_bars"))
AU_ATM = 0.03                    # |ln K/S| under 3%: an at-the-money leg for the level check
AU_BUCKETS = np.round(np.arange(-0.25, 0.2501, 0.05), 2)
AU_DEMO_MULT = 1.30              # demo truth: IV = HV20 x 1.30 x the demo smile (the audit should find 1.30)
AU_LEGS = ("K1", "K2", "K3", "K4")


def au_occ(und: str, exp: date, typ: str, K: float) -> str:
    """The OCC-style option ticker Massive uses: O:AAOI250926P00030000."""
    return f"O:{und.upper()}{exp:%y%m%d}{'C' if typ == 'call' else 'P'}{int(round(float(K) * 1000)):08d}"


def _au_safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def au_parse_bars(js: Optional[dict]) -> pd.DataFrame:
    """A Massive /v2/aggs response as a frame indexed by the session date (ET): o, h, l, c, vw, v, n."""
    res = (js or {}).get("results") or []
    if not res:
        return pd.DataFrame(columns=["o", "h", "l", "c", "vw", "v", "n"])
    d = pd.DataFrame(res)
    d["date"] = pd.to_datetime(d["t"], unit="ms", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    for c in ("o", "h", "l", "c", "vw", "v", "n"):
        if c not in d:
            d[c] = np.nan
    return d.set_index("date")[["o", "h", "l", "c", "vw", "v", "n"]].astype(float).sort_index()


def au_parse_listing(rows: List[dict]) -> pd.DataFrame:
    """Massive /v3/reference/options/contracts rows: ticker, type, expiry, strike."""
    if not rows:
        return pd.DataFrame(columns=["ticker", "type", "exp", "K"])
    d = pd.DataFrame(rows)
    out = pd.DataFrame({"ticker": d["ticker"], "type": d["contract_type"].str.lower(),
                        "exp": pd.to_datetime(d["expiration_date"]).dt.normalize(), "K": d["strike_price"].astype(float)})
    if "shares_per_contract" in d:                       # adjusted (non-standard) contracts are left out
        out = out[d["shares_per_contract"].fillna(100).astype(float) == 100]
    return out.drop_duplicates("ticker").reset_index(drop=True)


class AuMassive:
    """Listings and bars from Massive, cached on disk (a contract's bars once fetched don't change)."""

    def __init__(self, key: str, folder: Path = AU_DIR):
        self.key, self.dir = key, Path(folder)
        (self.dir / "listings").mkdir(parents=True, exist_ok=True)

    def listing(self, und: str, asof: date, exp_lo: date, exp_hi: date, k_lo: float, k_hi: float) -> pd.DataFrame:
        f = self.dir / "listings" / _au_safe(f"{und}_{asof}_{exp_lo}_{exp_hi}_{k_lo:.2f}_{k_hi:.2f}.parquet")
        if f.exists():
            try:
                return pd.read_parquet(f)
            except Exception:
                pass
        rows = massive_get_all("/v3/reference/options/contracts",
                               {"underlying_ticker": und.upper(), "as_of": asof.isoformat(), "expiration_date.gte": exp_lo.isoformat(),
                                "expiration_date.lte": exp_hi.isoformat(), "strike_price.gte": round(k_lo, 2),
                                "strike_price.lte": round(k_hi, 2), "limit": 1000, "order": "asc", "sort": "ticker"},
                               self.key, max_pages=5)
        out = au_parse_listing(rows)
        tmp = f.with_suffix(".tmp")
        out.to_parquet(tmp, index=False)
        os.replace(tmp, f)
        return out

    def bars(self, occ: str, frm: date, to: date) -> pd.DataFrame:
        """A contract's whole life in the window (from 120 days before its expiry), fetched once: an expired
        contract's bars never change, so they're kept on disk; a live one is fetched again each run."""
        exp = datetime.strptime(re.match(r"O:[A-Z.]+?(\d{6})[CP]\d{8}$", occ).group(1), "%y%m%d").date()
        f = self.dir / (_au_safe(occ) + ".parquet")
        if exp < date.today() and f.exists():
            try:
                return pd.read_parquet(f)
            except Exception:
                pass
        lo = max(exp - timedelta(days=120), date.today() - timedelta(days=AU_DAYS))
        js = None
        for base in MASSIVE_BASES:
            try:
                js = http_json(f"{base}/v2/aggs/ticker/{occ}/range/1/day/{lo.isoformat()}/{exp.isoformat()}",
                               {"adjusted": "true", "sort": "asc", "limit": 5000, "apiKey": self.key})
                break
            except PlanError:
                continue
        d = au_parse_bars(js)
        if exp < date.today():
            tmp = f.with_suffix(".tmp")
            d.to_parquet(tmp)
            os.replace(tmp, f)
        return d


class AuDemo:
    """A synthetic option history with a known truth, for the demo source and the tests: weekly Friday expiries on the
    ledger's strike grid, each contract's daily print = Black-Scholes at IV = HV20 x AU_DEMO_MULT x the demo smile
    (1 - 0.8 m + 2.5 m^2), plus 2% noise, with no print on some days (more often far from the money)."""

    def __init__(self, C: pd.DataFrame, TP: Optional[pd.DataFrame] = None, mult: float = AU_DEMO_MULT):
        self.C = C.astype(float)
        self.TP = (TP if TP is not None else C).astype(float)
        self.hv = (np.log(self.C).diff().rolling(20, min_periods=15).std() * math.sqrt(252))
        self.mult = float(mult)

    def listing(self, und, asof, exp_lo, exp_hi, k_lo, k_hi) -> pd.DataFrame:
        if und not in self.C.columns:
            return au_parse_listing([])
        s0 = float(self.C[und].asof(pd.Timestamp(asof)))
        step = float(br_strike_step(s0))
        ks = np.arange(math.floor(k_lo / step) * step, k_hi + step / 2, step)
        rows, d = [], exp_lo
        while d <= exp_hi:
            if d.weekday() == 4:
                for typ in ("call", "put"):
                    rows += [{"ticker": au_occ(und, d, typ, k), "contract_type": typ, "expiration_date": d.isoformat(),
                              "strike_price": float(k), "shares_per_contract": 100} for k in ks if k > 0]
            d += timedelta(days=1)
        return au_parse_listing(rows)

    def bars(self, occ: str, frm: date, to: date) -> pd.DataFrame:
        m_ = re.match(r"O:([A-Z.]+?)(\d{6})([CP])(\d{8})$", occ)
        und, exp = m_.group(1), datetime.strptime(m_.group(2), "%y%m%d").date()
        call, K = m_.group(3) == "C", int(m_.group(4)) / 1000.0
        idx = self.C.index[(self.C.index >= pd.Timestamp(frm)) & (self.C.index <= pd.Timestamp(min(to, exp)))]
        if und not in self.C.columns or not len(idx):
            return au_parse_bars(None)
        out = []
        for t in idx:
            rng = np.random.default_rng(zlib.crc32(f"{occ}{t:%Y%m%d}".encode()))   # the same print whatever window is asked for
            S_vw, S_c = float(self.TP.at[t, und]), float(self.C.at[t, und])
            hv = float(self.hv.at[t, und]) if np.isfinite(self.hv.at[t, und]) else 0.4
            res = {}
            for col, S_, extra in (("vw", S_vw, 0.35), ("c", S_c, 0.0)):
                T = max((exp - t.date()).days + extra, 0.0) / 365.0
                m = math.log(K / S_)
                iv = float(np.clip(hv * self.mult * (1 - 0.8 * m + 2.5 * m * m), 0.12, 3.0))
                px = float(np.ravel(av_bs(S_, K, max(T, 1e-6), iv, BR_RATE, call))[0]) if T > 0 else max((S_ - K) if call else (K - S_), 0.0)
                res[col] = max(0.01, round(px * (1 + rng.normal(0, 0.02)), 2))
            far = min(1.0, abs(math.log(K / S_c)) / 0.3)
            if rng.random() < 0.08 + 0.5 * far:
                continue
            out.append({"t": int(pd.Timestamp(t).tz_localize("America/New_York").value // 10 ** 6), "o": res["vw"],
                        "h": max(res["vw"], res["c"]), "l": min(res["vw"], res["c"]), "c": res["c"], "vw": res["vw"],
                        "v": float(rng.integers(1, 500)), "n": float(rng.integers(1, 50))})
        return au_parse_bars({"results": out})


def au_events(run: Dict[str, Any], per_setup: int = AU_PER_SETUP, days: int = AU_DAYS) -> pd.DataFrame:
    """The ledger's traded spreads inside the option-bar window, newest first, up to `per_setup` per setup (the
    baseline included): entry and exit sessions, the ledger's own expiry session, strikes, IV and HV20."""
    ev = run["ev"]
    C = run.get("C")
    if ev is None or not len(ev) or C is None:
        return pd.DataFrame()
    idx = C.index
    H = int(run["prm"]["horizon"])
    xi = idx.get_indexer(pd.DatetimeIndex(ev["exit_date"]))
    e = xi - ev["hold"].to_numpy(np.int64) + 1
    ok = (ev["status"].to_numpy() == 0) & (xi >= 0) & (e >= 0) & (e + H - 1 < len(idx)) & np.isfinite(ev["K1"].to_numpy(float))
    d = ev[ok].copy()
    d["e_i"], d["x_i"] = e[ok], xi[ok]
    d["entry_date"] = idx[d["e_i"].to_numpy()]
    d["ledger_exp"] = idx[d["e_i"].to_numpy() + H - 1]
    since = idx[-1] - pd.Timedelta(days=days) + pd.Timedelta(days=5)
    d = d[d["entry_date"] >= since]
    d = d.sort_values("entry_date", ascending=False).groupby("setup", group_keys=False).head(int(per_setup))
    d["ev_id"] = d.index
    return d.reset_index(drop=True)


def au_pick(listing: pd.DataFrame, ledger_exp: pd.Timestamp, K: Dict[str, float], types: Dict[str, str],
            slack: int = AU_EXP_SLACK) -> Optional[Dict[str, Any]]:
    """The real contracts for one ledger spread: the first listed expiry on or after the ledger's, within `slack`
    days, with every leg's type listed there; each leg at the listed strike nearest the ledger's. None if a leg can't
    be matched or two legs of one spread land on the same strike."""
    if listing is None or not len(listing):
        return None
    exps = sorted(e_ for e_ in listing["exp"].unique() if ledger_exp <= e_ <= ledger_exp + pd.Timedelta(days=slack))
    for ex in exps:
        g = listing[listing["exp"] == ex]
        pick = {}
        for leg, k in K.items():
            if not np.isfinite(k):
                pick = None
                break
            gt = g[g["type"] == types[leg]]
            if not len(gt):
                pick = None
                break
            j = int(np.argmin(np.abs(gt["K"].to_numpy() - k)))
            pick[leg] = (gt["ticker"].iloc[j], float(gt["K"].iloc[j]))
        if pick and pick["K1"][1] != pick["K2"][1] and pick["K3"][1] != pick["K4"][1]:
            return {"exp": ex, "legs": pick}
    return None


def _au_px(b: pd.DataFrame, d: pd.Timestamp, col: str) -> float:
    if b is None or not len(b) or d not in b.index:
        return np.nan
    v = float(b.at[d, col]) if col in b else np.nan
    if col == "vw" and not (np.isfinite(v) and v > 0):
        v = float(b.at[d, "c"])
    return v if np.isfinite(v) and v > 0 else np.nan


def au_run(run: Dict[str, Any], prm: Dict[str, Any], src, per_setup: int = AU_PER_SETUP, progress=None,
           hs: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """The audit for one built ledger: events → listed contracts → bars → per-leg IVs and model prices → per-spread
    returns on risk from the prints and from both pricers, on the same real contracts."""
    side = _br_side(prm)
    sd = BR_SIDE[side]
    d_call, c_call = sd["d_type"] == "call", sd["c_type"] == "call"
    types = {"K1": sd["d_type"], "K2": sd["d_type"], "K3": sd["c_type"], "K4": sd["c_type"]}
    E_ = au_events(run, per_setup)
    if not len(E_):
        return {"legs": pd.DataFrame(), "spreads": pd.DataFrame(), "n_events": 0, "n_matched": 0}
    C = run["C"].astype(float)
    TP = run.get("TP")
    TP = TP.astype(float) if TP is not None else C
    hs = hs or hs_load()["pooled"]

    def one_listing(r):
        Ks = [float(r[k]) for k in AU_LEGS if np.isfinite(r[k])]
        lo, hi = min(Ks) * 0.97, max(Ks) * 1.03
        try:
            lst = src.listing(r["ticker"], r["entry_date"].date(), r["ledger_exp"].date(),
                              (r["ledger_exp"] + pd.Timedelta(days=AU_EXP_SLACK)).date(), lo, hi)
        except Exception:
            return None
        return au_pick(lst, r["ledger_exp"], {k: float(r[k]) for k in AU_LEGS}, types)

    rows = E_.to_dict("records")
    picks: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    with ThreadPoolExecutor(AU_WORKERS) as ex:
        futs = {ex.submit(one_listing, r): i for i, r in enumerate(rows)}
        for k_, f in enumerate(as_completed(futs)):
            picks[futs[f]] = f.result()
            if progress is not None and k_ % 25 == 0:
                progress.progress(0.05 + 0.35 * k_ / len(rows), text=f"Listed contracts: {k_ + 1} of {len(rows)}")
    need: Dict[str, Tuple[date, date]] = {}
    for r, p in zip(rows, picks):
        if not p:
            continue
        for leg, (occ, _) in p["legs"].items():
            frm, to = r["entry_date"].date() - timedelta(days=3), p["exp"].date()
            a, b = need.get(occ, (frm, to))
            need[occ] = (min(a, frm), max(b, to))
    bars: Dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(AU_WORKERS) as ex:
        futs = {ex.submit(src.bars, occ, a, b): occ for occ, (a, b) in need.items()}
        for k_, f in enumerate(as_completed(futs)):
            try:
                bars[futs[f]] = f.result()
            except Exception:
                bars[futs[f]] = pd.DataFrame()
            if progress is not None and k_ % 50 == 0:
                progress.progress(0.4 + 0.5 * k_ / max(len(need), 1), text=f"Option bars: {k_ + 1} of {len(need)}")
    leg_rows, sp_rows = [], []
    r_ = BR_RATE
    for r, p in zip(rows, picks):
        if not p:
            continue
        t, ent, xd, ex_ = r["ticker"], r["entry_date"], r["exit_date"], p["exp"]
        if t not in C.columns:
            continue
        S_in = float(TP.at[ent, t]) if np.isfinite(TP.at[ent, t]) else float(C.at[ent, t])
        S_out = float(C.at[xd, t])
        T_in = ((ex_ - ent).days + 0.35) / 365.0
        T_out = max((ex_ - xd).days, 0) / 365.0
        iv0 = float(r["iv"]) if np.isfinite(r["iv"]) else max(float(r["hv20"]) * float(prm["iv_mult"]), 0.12)
        hv = float(r["hv20"])
        Kr = {leg: p["legs"][leg][1] for leg in AU_LEGS}
        calls = {"K1": d_call, "K2": d_call, "K3": c_call, "K4": c_call}
        px_in = {leg: _au_px(bars.get(p["legs"][leg][0]), ent, "vw") for leg in AU_LEGS}
        px_out = {leg: _au_px(bars.get(p["legs"][leg][0]), xd, "c") for leg in AU_LEGS}
        Kv = np.array([Kr[l_] for l_ in AU_LEGS])
        cv = np.array([calls[l_] for l_ in AU_LEGS])
        sk = float(prm["skew"])
        iv_flat = iv0 * np.clip(1 - sk * np.log(Kv / S_in), 0.5, 2.0)
        f_in = av_bs(np.full(4, S_in), Kv, np.full(4, T_in), iv_flat, r_, cv)
        f_out = (av_bs(np.full(4, S_out), Kv, np.full(4, max(T_out, 1e-6)), iv0 * np.clip(1 - sk * np.log(Kv / S_out), 0.5, 2.0), r_, cv)
                 if T_out > 0 else np.where(cv, np.maximum(S_out - Kv, 0), np.maximum(Kv - S_out, 0)))
        hp = hs_event_params(np.array([iv0]), np.array([T_in]), r_, hs, np.array([S_in]))
        hp4 = {k_: np.repeat(v_, 4) for k_, v_ in hp.items()}
        h_in = hs_price(np.full(4, S_in), Kv, np.full(4, T_in), r_, cv, **hp4)
        h_out = (hs_price(np.full(4, S_out), Kv, np.full(4, T_out), r_, cv, **hp4) if T_out > 0
                 else np.where(cv, np.maximum(S_out - Kv, 0), np.maximum(Kv - S_out, 0)))
        mk_in = np.array([px_in[l_] for l_ in AU_LEGS])
        iv_mkt = av_bs_iv(mk_in, np.full(4, S_in), Kv, np.full(4, T_in), r_, cv)
        iv_h = av_bs_iv(h_in, np.full(4, S_in), Kv, np.full(4, T_in), r_, cv)
        for k_, leg in enumerate(AU_LEGS):
            leg_rows.append({"ev_id": r["ev_id"], "setup": r["setup"], "ticker": t, "date": ent, "leg": leg,
                             "call": bool(cv[k_]), "K": Kv[k_], "S": S_in, "m": math.log(Kv[k_] / S_in), "T": T_in,
                             "dte": (ex_ - ent).days, "hv20": hv, "iv_ledger": iv0, "px_mkt": mk_in[k_], "iv_mkt": iv_mkt[k_],
                             "px_flat": f_in[k_], "iv_flat": iv_flat[k_], "px_hs": h_in[k_], "iv_hs": iv_h[k_]})
        mo = np.array([px_out[l_] for l_ in AU_LEGS])

        def spread(inp, out):
            """Both spreads' entry prices and returns on risk; a spread needs only its own two legs' prints."""
            hs_in = lambda x: np.where(x > 0.005, av_half_spread(x, S_in, "stock", float(prm["opt_cost"]), BR_CAP_BP) + BR_FEE, 0.0)
            hs_out = lambda x: np.where(x > 0.005, av_half_spread(x, S_out, "stock", float(prm["opt_cost"]), BR_CAP_BP) + BR_FEE, 0.0)
            deb, cred = inp[0] - inp[1], inp[2] - inp[3]
            w_cr = abs(Kv[3] - Kv[2])
            db = cr = np.nan
            if np.isfinite(inp[:2]).all() and np.isfinite(out[:2]).all():
                c_in, c_out = hs_in(inp[0]) + hs_in(inp[1]), hs_out(out[0]) + hs_out(out[1])
                risk = deb + c_in
                db = float((out[0] - out[1] - deb - c_in - c_out) / risk) if risk > 0 else np.nan
            if np.isfinite(inp[2:]).all() and np.isfinite(out[2:]).all():
                c_in, c_out = hs_in(inp[2]) + hs_in(inp[3]), hs_out(out[2]) + hs_out(out[3])
                risk = w_cr - cred + c_in
                cr = float((cred - (out[2] - out[3]) - c_in - c_out) / risk) if (risk > 0 and cred > 0.01) else np.nan
            return deb, cred, db, cr
        m_deb, m_cred, m_db, m_cr = spread(mk_in, mo)
        f_deb, f_cred, f_db, f_cr = spread(f_in, f_out)
        h_deb, h_cred, h_db, h_cr = spread(h_in, h_out)
        ok_db = bool(np.isfinite(mk_in[:2]).all() and np.isfinite(mo[:2]).all())
        ok_cr = bool(np.isfinite(mk_in[2:]).all() and np.isfinite(mo[2:]).all())
        if not ok_db:
            f_db = h_db = np.nan                         # the pricers are scored only where the prints exist
        if not ok_cr:
            f_cr = h_cr = np.nan
        sp_rows.append({"ev_id": r["ev_id"], "setup": r["setup"], "ticker": t, "date": ent, "exit_date": xd,
                        "exp": ex_, "ledger_exp": r["ledger_exp"], "dte": (ex_ - ent).days,
                        "db_mkt": m_deb, "db_flat": f_deb, "db_hs": h_deb, "cr_mkt": m_cred, "cr_flat": f_cred, "cr_hs": h_cred,
                        "ror_db_mkt": m_db, "ror_db_flat": f_db, "ror_db_hs": h_db,
                        "ror_cr_mkt": m_cr, "ror_cr_flat": f_cr, "ror_cr_hs": h_cr,
                        "ledger_db_follow": float(r.get("db_follow", np.nan)), "ledger_cr_follow": float(r.get("cr_follow", np.nan)),
                        "in_db": bool(np.isfinite(mk_in[:2]).all()), "in_cr": bool(np.isfinite(mk_in[2:]).all()),
                        "ok_db": ok_db, "ok_cr": ok_cr})
    if progress is not None:
        progress.empty()
    L_, S_ = pd.DataFrame(leg_rows), pd.DataFrame(sp_rows)
    return {"legs": L_, "spreads": S_, "n_events": len(rows), "n_matched": int(sum(p is not None for p in picks)),
            "n_contracts": len(need), "side": side, "iv_mult": float(prm["iv_mult"]), "skew": float(prm["skew"]),
            "hs": dict(hs), "horizon": int(prm["horizon"]), "asof": str(C.index[-1].date())}


def au_level(legs: pd.DataFrame) -> Dict[str, Any]:
    """The IV level: implied vol from the at-the-money prints over the stock's 20-day realized vol (the multiple the
    ledger assumes), overall, by month and by realized-vol tercile."""
    a = legs[(legs["m"].abs() <= AU_ATM) & np.isfinite(legs["iv_mkt"]) & (legs["hv20"] > 0)].copy() if len(legs) else legs
    if not len(a):
        return {"n": 0}
    a["ratio"] = a["iv_mkt"] / a["hv20"]
    a = a.drop_duplicates(["ev_id", "K"])
    by_m = a.groupby(a["date"].dt.to_period("M"))["ratio"].agg(["median", "count"]).reset_index()
    by_m["date"] = by_m["date"].dt.to_timestamp()
    a["hv_bin"] = pd.qcut(a["hv20"], 3, labels=["low realized vol", "middle", "high realized vol"], duplicates="drop") if len(a) >= 9 else "all"
    by_hv = a.groupby("hv_bin", observed=True)["ratio"].agg(["median", "count"]).reset_index()
    return {"n": int(len(a)), "median": float(a["ratio"].median()), "q25": float(a["ratio"].quantile(0.25)),
            "q75": float(a["ratio"].quantile(0.75)), "by_month": by_m, "by_hv": by_hv,
            "ledger_ratio": float((a["iv_ledger"] / a["hv20"]).median())}


def au_shape(legs: pd.DataFrame) -> pd.DataFrame:
    """The smile's shape: each leg's IV over its own spread's at-the-money (K1) leg, by moneyness bucket, from the
    prints and from both pricers, with each pricer's median absolute error."""
    if not len(legs):
        return pd.DataFrame()
    g = legs[np.isfinite(legs["iv_mkt"])].copy()
    atm = g[g["leg"] == "K1"].set_index("ev_id")
    g = g[g["ev_id"].isin(atm.index)]
    for c in ("iv_mkt", "iv_flat", "iv_hs"):
        g[f"rel_{c}"] = g[c] / g["ev_id"].map(atm[c])
    g = g[g["leg"] != "K1"]
    g["bucket"] = AU_BUCKETS[np.clip(np.searchsorted(AU_BUCKETS, g["m"].to_numpy()), 0, len(AU_BUCKETS) - 1)]
    rows = []
    for b, x in g.groupby("bucket"):
        if len(x) < 5:
            continue
        rows.append({"bucket": float(b), "n": len(x), "market": float(x["rel_iv_mkt"].median()),
                     "fixed_skew": float(x["rel_iv_flat"].median()), "heston": float(x["rel_iv_hs"].median()),
                     "err_flat": float((x["rel_iv_flat"] - x["rel_iv_mkt"]).abs().median()),
                     "err_hs": float((x["rel_iv_hs"] - x["rel_iv_mkt"]).abs().median())})
    return pd.DataFrame(rows)


def au_prices(sp: pd.DataFrame) -> Dict[str, float]:
    """Entry prices: each pricer's debit and credit over the prints' (median ratio and median absolute % error)."""
    out: Dict[str, float] = {}
    if not len(sp):
        return out
    for book in ("db", "cr"):
        ok = sp[f"in_{book}"] & (sp[f"{book}_mkt"] > 0.02)
        for p in ("flat", "hs"):
            rr = (sp.loc[ok, f"{book}_{p}"] / sp.loc[ok, f"{book}_mkt"]).replace([np.inf, -np.inf], np.nan).dropna()
            out[f"{book}_{p}_ratio"] = float(rr.median()) if len(rr) else np.nan
            out[f"{book}_{p}_abs"] = float((rr - 1).abs().median()) if len(rr) else np.nan
        out[f"{book}_n"] = int(ok.sum())
    return out


def au_setups(sp: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Per setup and spread: return on risk from the prints and from each pricer on the same trades, the pricer's
    bias (its return less the prints', date-averaged, Newey-West t) and a verdict: TOO KIND (the pricer makes the
    spread look better than it traded, t 2+), TOO HARSH (t -2 or less), CONSISTENT, or THIN under 20 trades."""
    rows = []
    if not len(sp):
        return pd.DataFrame()
    for sid, g in sp.groupby("setup"):
        for book in ("db", "cr"):
            x = g[np.isfinite(g[f"ror_{book}_mkt"])]
            r_ = {"setup_id": sid, "setup": br_setup_info(sid)[1], "book": book, "n": len(x),
                  "mkt": float(x[f"ror_{book}_mkt"].mean()) if len(x) else np.nan}
            for p in ("flat", "hs"):
                ok = x[np.isfinite(x[f"ror_{book}_{p}"])]
                r_[p] = float(ok[f"ror_{book}_{p}"].mean()) if len(ok) else np.nan
                dm = (ok[f"ror_{book}_{p}"] - ok[f"ror_{book}_mkt"]).groupby(ok["date"]).mean().sort_index().to_numpy()
                mu, se = lg_nw(dm, max(int(horizon), 1)) if len(dm) >= 3 else (np.nan, np.nan)
                tt = float(mu / se) if se and np.isfinite(se) and se > 0 else np.nan
                r_[f"bias_{p}"], r_[f"t_{p}"] = float(mu) if np.isfinite(mu) else np.nan, tt
                r_[f"v_{p}"] = ("THIN" if len(ok) < 20 else "TOO KIND" if np.isfinite(tt) and tt >= 2 else
                                "TOO HARSH" if np.isfinite(tt) and tt <= -2 else "CONSISTENT")
            dmk = x[f"ror_{book}_mkt"].groupby(x["date"]).mean().sort_index().to_numpy()
            mu, se = lg_nw(dmk, max(int(horizon), 1)) if len(dmk) >= 3 else (np.nan, np.nan)
            r_["t_mkt"] = float(mu / se) if se and np.isfinite(se) and se > 0 else np.nan
            rows.append(r_)
    return pd.DataFrame(rows)


def au_save(res: Dict[str, Any], side: str, folder: Optional[Path] = None) -> None:
    """The audit's legs and spreads, next to the bar cache (data/<side>_audit_legs.parquet, _spreads.parquet)."""
    folder = Path(folder or AU_DIR.parent)
    folder.mkdir(parents=True, exist_ok=True)
    for k in ("legs", "spreads"):
        d = res.get(k)
        if d is not None and len(d):
            f = folder / f"{side}_audit_{k}.parquet"
            tmp = f.with_suffix(".tmp")
            d.to_parquet(tmp, index=False)
            os.replace(tmp, f)


def br_cell(sid: str, lab: str, g: pd.DataFrame, horizon: int, cutoff: pd.Timestamp) -> Dict[str, Any]:
    fam, label_, _ = br_setup_info(sid)
    done = g[g["status"] == 0]
    tried = int(g["status"].isin([0, 1, 2]).sum())
    row = {"setup_id": sid, "family": fam, "setup": label_, "split": lab, "events": len(done),
           "fill": len(done) / tried if tried else np.nan}
    if not len(done):
        return {**row, "dates": 0}
    dm = done.groupby("date")[["r", "xs", *BR_SPREAD_COLS]].mean().sort_index()
    mu_r, se_r = lg_nw(dm["r"].to_numpy(), horizon)
    mu_x, se_x = lg_nw(dm["xs"].to_numpy(), horizon)
    hold = dm[dm.index >= cutoff]
    mh_, sh_ = lg_nw(hold["xs"].to_numpy(), horizon)
    oc = done["outcome"].to_numpy()
    t_ = lambda mu, se: mu / se if se and np.isfinite(se) and se > 0 else np.nan
    out = {**row, "dates": len(dm), "hit": float((oc == 0).mean()), "stop_rate": float((oc == 1).mean()),
           "time_rate": float((oc == 2).mean()), "er": float(np.nanmean(done["r"])), "er_date": mu_r, "se_r": se_r,
           "t_r": t_(mu_r, se_r), "win": float((done["r"] > 0).mean()), "xs": mu_x, "se_xs": se_x, "t_xs": t_(mu_x, se_x),
           "xs_hold": mh_, "t_hold": t_(mh_, sh_), "n_hold": len(hold), "med_ret": float(np.nanmedian(done["ret"])),
           "hold_med": float(np.median(done["hold"]))}
    for k in BR_SPREAD_COLS:
        x = done[k].to_numpy(float)
        x = x[np.isfinite(x)]
        mu, se = lg_nw(dm[k].dropna().to_numpy(), horizon)
        out[k] = mu
        out[f"t_{k}"] = t_(mu, se)
        out[f"win_{k}"] = float((x > 0).mean()) if len(x) else np.nan
        out[f"q5_{k}"] = float(np.quantile(x, 0.05)) if len(x) >= 20 else np.nan
        out[f"n_{k}"] = len(x)
    return out


def br_verdict(r: pd.Series, min_dates: int = 30, min_events: int = 40, side: str = "bear") -> Tuple[str, str]:
    sd = BR_SIDE[side]
    verb = "shorting" if side == "bear" else "buying"
    if r["setup_id"] == sd["base"]:
        return "BASELINE", f"What {verb} any {sd['trend']} name earned with the same stop, target and time limit."
    if _n(r.get("dates"), 0) < min_dates or _n(r.get("events"), 0) < min_events:
        return "THIN", f"{int(_n(r.get('events'), 0))} trades on {int(_n(r.get('dates'), 0))} dates: too few to judge."
    t, q = _n(r.get("t_xs"), np.nan), _n(r.get("q"), np.nan)
    er, xh = _n(r.get("er_date"), np.nan), _n(r.get("xs_hold"), np.nan)
    bits = [f"edge t {t:+.1f}", f"q {q:.2f}" if np.isfinite(q) else "q n/a", f"E[R] {er:+.2f} after costs",
            f"holdout edge {xh * 100:+.2f}%" if np.isfinite(xh) else "no holdout trades"]
    qn = _n(r.get("q_neg"), np.nan)
    if np.isfinite(t) and t <= -2.0 and np.isfinite(qn) and qn <= 0.10 and np.isfinite(xh) and xh < 0:
        return "NEGATIVE", f"Reliably worse than {verb} a random {sd['trend']} name: " + ", ".join(bits) + "."
    pos_hold = np.isfinite(xh) and xh > 0
    if np.isfinite(t) and t >= 3.0 and np.isfinite(q) and q <= 0.10 and pos_hold and er > 0:
        return "PROVEN", "Clears t >= 3, q <= 0.10, the holdout agrees and it pays after costs: " + ", ".join(bits) + "."
    if np.isfinite(t) and t >= 2.0 and pos_hold and er > 0:
        return "PROMISING", "Positive edge that hasn't cleared the t >= 3 / q <= 0.10 bar: " + ", ".join(bits) + "."
    return "NOISE", f"No edge over {verb} the {sd['trend']} baseline that survives the checks: " + ", ".join(bits) + "."


def br_split_col(ev: pd.DataFrame, split: str) -> Optional[pd.Series]:
    if split == "cycle" and "spy_cycle" in ev:
        return ev["spy_cycle"].replace("", "n/a")
    if split == "year":
        return pd.DatetimeIndex(ev["date"]).year.astype(str).to_series(index=ev.index)
    if split == "mrv" and "mrv_pct" in ev:
        lab = pd.cut(ev["mrv_pct"], [-0.1, 100 / 3, 200 / 3, 100.1], labels=["overbought third", "middle", "oversold third"])
        return lab.astype(object).where(lab.notna(), "n/a").astype(str)
    if split == "topped" and "topped" in ev:
        return ev["topped"].map({1.0: "topped leader", 0.0: "not"}).fillna("n/a")
    if split == "lead" and "lead" in ev:
        return ev["lead"].map({1.0: "RS 80+", 0.0: "under 80"}).fillna("n/a")
    if split == "group" and "ind_rs" in ev:
        lab = pd.cut(ev["ind_rs"], [0, 100 / 3, 200 / 3, 100.1], labels=["lagging group", "middle group", "leading group"])
        return lab.astype(object).where(lab.notna(), "no group").astype(str)
    return None


def br_score(ev: pd.DataFrame, split: str, hold_frac: float, horizon: int,
             side: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[pd.Timestamp]]:
    if ev is None or not len(ev) or not (ev["status"] == 0).any():
        return pd.DataFrame(), None
    side = side or ("bull" if ev["setup"].astype(str).str.startswith("bl:").any() or (ev["setup"] == "base:uptrend").any() else "bear")
    SET, base_id = BR_SIDE[side]["setups"], BR_SIDE[side]["base"]
    done = ev[ev["status"] == 0]
    ud = np.sort(done["date"].unique())
    cutoff = pd.Timestamp(ud[min(len(ud) - 1, int(len(ud) * (1 - hold_frac)))])
    sc = br_split_col(ev, split)
    sc_np = sc.to_numpy(object) if sc is not None else None
    gi = ev.groupby("setup", sort=False).indices
    rows = []
    for sid in [s for s in SET if s in gi]:
        pos = gi[sid]
        g = ev.iloc[pos]
        rows.append(br_cell(sid, "all", g, horizon, cutoff))
        if sc_np is not None:
            labs = sc_np[pos]
            for lab in sorted(set(labs)):
                rows.append(br_cell(sid, str(lab), g[labs == lab], horizon, cutoff))
    sb = pd.DataFrame(rows)
    for col_ in ("t_xs", "er_date", "xs_hold", "dates", "events"):
        if col_ not in sb:
            sb[col_] = np.nan
    test = (sb["setup_id"] != base_id).to_numpy()
    tx = sb["t_xs"].to_numpy(float)
    sb["p"] = np.where(test & np.isfinite(tx), 1.0 - _ncdf(tx), np.nan)
    sb["q"] = lg_bh(sb["p"].to_numpy())
    sb["q_neg"] = lg_bh(np.where(test & np.isfinite(tx), _ncdf(tx), np.nan))
    base = sb[sb["setup_id"] == base_id].set_index("split")["er_date"]
    sb["er_vs_base"] = sb["er_date"] - sb["split"].map(base)
    vv = [br_verdict(r, side=side) for _, r in sb.iterrows()]
    sb["verdict"], sb["why"] = [a for a, _ in vv], [b for _, b in vv]
    return sb, cutoff


# ── universe: your list plus former leaders, or the whole market ───────────────────────────────────────────────────
def br_former_list() -> pd.DataFrame:
    """data/former_leaders.csv: tickers that were on your past screens (build it with former_leaders_from_git.py, or
    add names in the tab). Columns: ticker, and optionally first_seen, last_seen, versions."""
    try:
        df = pd.read_csv(BR_FILE)
    except Exception:
        return pd.DataFrame(columns=["ticker"])
    col = next((c_ for c_ in df.columns if str(c_).lower() in ("ticker", "symbol")), df.columns[0] if len(df.columns) else None)
    if col is None:
        return pd.DataFrame(columns=["ticker"])
    df = df.rename(columns={col: "ticker"})
    df["ticker"] = [_clean_ticker(t) for t in df["ticker"]]
    return df.dropna(subset=["ticker"]).drop_duplicates("ticker")


def br_save_former(tickers: List[str]) -> int:
    old = br_former_list()
    new = pd.DataFrame({"ticker": [t for t in (_clean_ticker(x) for x in tickers) if t]})
    allr = pd.concat([old, new], ignore_index=True).drop_duplicates("ticker", keep="first")
    BR_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = BR_FILE.with_suffix(".tmp")
    allr.to_csv(tmp, index=False)
    os.replace(tmp, BR_FILE)
    return len(allr)


def br_list_panel(cfg, ab, max_extra: int = 400, with_former: bool = True) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    """Your universe's panels, plus (bear side) the former leaders' daily bars, on the universe's dates."""
    P = {k: ab["P"][k] for k in ("open", "high", "low", "close", "volume", "vwap") if k in ab["P"]}
    if not with_former:
        return P, []
    have = set(P["close"].columns)
    fl = br_former_list()
    need = [t for t in fl["ticker"] if t not in have][:max_extra]
    added: List[str] = []
    if need:
        got, _ = get_bars(need, UNIVERSE_DAYS, cfg["source"], cfg["key"], cfg["drop_partial"])
        if got:
            idx = P["close"].index
            ex = panel_from_bars(got)
            for k in P:
                if k in ex:
                    P[k] = pd.concat([P[k], ex[k].reindex(idx)], axis=1)
            added = sorted(got)
    return P, added


def br_candidates(run: Dict[str, Any], sb: pd.DataFrame, prm: Dict[str, Any], look: int = 2) -> pd.DataFrame:
    """Signals on the last `look` sessions, with a plan from the signal close: stop, target at tgt R, both spreads'
    strikes and estimated prices at the IV proxy, and the setup's record."""
    side = _br_side(prm)
    sd = BR_SIDE[side]
    ev = run["ev"]
    if ev is None or not len(ev):
        return pd.DataFrame()
    n_last = len(run["base"]) - 1
    c = ev[(ev["i"] >= n_last - look + 1) & (ev["setup"] != sd["base"])].copy()
    if not len(c):
        return pd.DataFrame()
    allr = sb[sb["split"] == "all"].set_index("setup_id") if len(sb) else pd.DataFrame()
    S0 = c["signal_close"].astype(float).to_numpy()
    atr = c["atr_pct"].astype(float).to_numpy() * S0 / 100.0
    R = np.abs(S0 - c["stop_plan"].astype(float).to_numpy())
    R = np.where(np.isfinite(atr), np.clip(R, 0.5 * atr, float(prm.get("cap", 3.0)) * atr), R)   # the labeler's cap and floor
    stop = S0 - sd["dir"] * R
    c["stop_plan"] = stop
    tgt = S0 + sd["dir"] * float(prm["tgt"]) * R
    H = int(prm["horizon"])
    hv = c["hv20"].astype(float).to_numpy()
    K1, K2, K3, K4 = br_strikes(S0, stop, tgt, side, prm.get("cc_short", "stop"))
    T = (H * 7.0 / 5.0) / 365.0
    iv = np.maximum(hv * float(prm["iv_mult"]), 0.12)
    sk = float(prm["skew"])
    hsp = br_hs_params(prm)
    if hsp is not None:
        hp = hs_event_params(np.where(np.isfinite(iv), iv, 0.3), T, BR_RATE, hsp, S0)
        px = lambda K, call: hs_price(S0, np.where(np.isfinite(K), K, S0), T, BR_RATE, call, hp["v0"], hp["kappa"],
                                      hp["theta"], hp["xi"], hp["rho"])
    else:
        px = lambda K, call: av_bs(S0, np.where(np.isfinite(K), K, S0), T, iv * np.clip(1 - sk * np.log(np.where(np.isfinite(K), K, S0) / S0), 0.5, 2.0),
                                   BR_RATE, call)
    dc, cc_ = sd["d_type"] == "call", sd["c_type"] == "call"
    deb = px(K1, dc) - px(K2, dc)
    cred = np.where(np.isfinite(K4), px(K3, cc_) - px(K4, cc_), np.nan)
    w = np.abs(K2 - K1)
    dl, cl = sd["d_type"][0].upper(), sd["c_type"][0].upper()
    c["R_pct"] = R / S0 * 100
    c["target_plan"] = tgt
    c["debit_legs"] = [f"+{a:g}{dl} / -{b:g}{dl}" for a, b in zip(K1, K2)]
    c["db_est"] = deb
    c["db_payoff"] = (w - deb) / np.maximum(deb, 1e-9)
    c["credit_legs"] = [f"-{a:g}{cl} / +{b:g}{cl}" if np.isfinite(b) else "" for a, b in zip(K3, K4)]
    c["cr_est"] = cred
    c["cr_payoff"] = cred / np.maximum(w - cred, 1e-9)
    for k in ("verdict", "er_date", "t_xs", "db_follow", "cr_follow", "events"):
        c[f"setup_{k}"] = c["setup"].map(allr[k]) if k in allr else np.nan
    c["setup_label"] = c["setup"].map(lambda s: br_setup_info(s)[1])
    c["days_ago"] = n_last - c["i"]
    c["vo"] = c["setup_verdict"].map({v: i for i, v in enumerate(["PROVEN", "PROMISING", "NOISE", "THIN", "NEGATIVE"])}).fillna(9)
    return c.sort_values(["days_ago", "vo", "setup_t_xs"], ascending=[True, True, False]).drop(columns="vo")


BR_FILES = {"bull": HERE / "data" / "bull_ledger.parquet", "bear": HERE / "data" / "bear_ledger.parquet"}


def br_save(side: str, res: Dict[str, Any], prm: Dict[str, Any], source: str, hold: float = 0.4,
            folder: Optional[Path] = None) -> str:
    """Write a spread ledger for playbook.py: every event (data/<side>_ledger.parquet), today's candidates with their
    strikes and estimated prices (<side>_candidates.parquet) and what it was built on (<side>_ledger_meta.json).
    Atomic."""
    run = res.get("run") if res else None
    if not run or run.get("ev") is None or not len(run["ev"]):
        return "nothing to save"
    folder = Path(folder) if folder is not None else BR_FILES[side].parent
    folder.mkdir(parents=True, exist_ok=True)
    ev = run["ev"].assign(universe=res.get("which", "list"))
    f = folder / f"{side}_ledger.parquet"
    tmp = f.with_suffix(".parquet.tmp")
    ev.to_parquet(tmp, index=False)
    os.replace(tmp, f)
    sb, _ = br_score(run["ev"], "none", hold, int(prm["horizon"]), side)
    cands = br_candidates(run, sb, prm) if len(sb) else pd.DataFrame()
    fc = folder / f"{side}_candidates.parquet"
    tmp = fc.with_suffix(".parquet.tmp")
    (cands if len(cands) else pd.DataFrame(columns=["setup", "ticker", "date"])).to_parquet(tmp, index=False)
    os.replace(tmp, fc)
    atomic_write_json(folder / f"{side}_ledger_meta.json",
                      {"asof": str(pd.Timestamp(run["last"]).date()), "built": datetime.now().isoformat(timespec="seconds"),
                       "source": source, "universe": res.get("which", "list"), "label": run.get("label", ""),
                       "prm": {k: (list(v) if isinstance(v, tuple) else v) for k, v in prm.items()}, "hold": hold})
    return f"Saved {len(ev):,} {side} events and {len(cands):,} candidates in {folder.name}/."


def br_live_read(cfg, sym: str, df: pd.DataFrame, spy_df: Optional[pd.DataFrame], dte_hi: int = 35) -> Optional[Dict[str, Any]]:
    """The VRP desk's American read of one name's short-dated chain: American IVs from prints, the smile, the HAR
    forecast (fitted on the name and SPY), and every contract's tree value."""
    src = cfg["source"]
    r, _ = av_rate(cfg)
    var = {sym: av_daily_var(df)}
    if spy_df is not None and sym != "SPY":
        var["SPY"] = av_daily_var(spy_df)
    model = av_har_fit(var)
    spot = float(df["close"].iloc[-1])
    hv = _n(np.log(df["close"]).diff().iloc[-20:].std() * math.sqrt(252), 0.3)
    raw = fetch_chain(sym, dte_hi, src, cfg["key"], spot, hv, cfg["strip"], band=0.30)
    cons = [x for x in (extract_contract(q, date.today()) for q in raw) if x]
    live = {}
    if src == "massive" and cfg.get("key"):
        try:
            live = massive_stock_spots([sym], cfg["key"])
        except Exception:
            live = {}
    sp, sp_src, _ = pick_spot(cons, live.get(sym), spot)
    keep_d = sorted({c_["dte"] for c_ in cons if c_["dte"] is not None and 1 <= c_["dte"] <= dte_hi})
    cons = [c_ for c_ in cons if c_["dte"] in set(keep_d)]
    try:
        dv = av_dividends(sym, src, cfg["key"], sp)
    except Exception:
        dv = pd.DataFrame(columns=["ex_date", "amount", "kind"])
    if src == "demo":
        av_demo_remark(cons, sp, r, av_div_list(dv), sym)
    rd = av_name_read(sym, cons, sp, var[sym], model, dv, r, dte_lo=1, dte_hi=dte_hi, targets=BR_LIVE_DTE)
    if rd:
        rd["spot_src"] = sp_src
    return {"read": rd, "model": model} if rd else None


def br_live_structures(rd: Dict[str, Any], stop: float, target: float, sessions: int, cc_short: str = "stop",
                       side: str = "bear") -> Tuple[int, Dict[str, List[dict]]]:
    """Both spreads from the chain at the expiry nearest the trade's life (sessions x 7/5 calendar days, 2 days at
    least). Debit: long the strike nearest spot, short the strike nearest the target beyond it. Credit: short the
    first strike at or beyond the stop (or past spot), long the same width further out. Keys 'debit' and 'credit'."""
    sd = BR_SIDE[side]
    ct = rd["contracts"]
    want = max(2.0, sessions * 7.0 / 5.0)
    dtes = sorted(d for d in ct["dte"].unique() if d >= 2)
    if not dtes:
        return -1, {}
    d = min(dtes, key=lambda x: (abs(x - want), x))
    e = ct[ct["dte"] == d]
    S = rd["spot"]
    dl = e[e["type"] == sd["d_type"]].sort_values("strike")
    cr = e[e["type"] == sd["c_type"]].sort_values("strike")
    up = side == "bull"
    out: Dict[str, List[dict]] = {}

    def leg(row, q):
        return {"type": row["type"], "strike": float(row["strike"]), "dte": int(row["dte"]),
                "expiration": row["expiration"], "qty": q}

    if len(dl) >= 2:
        lo = dl.iloc[(dl["strike"] - S).abs().argsort()[:1]].iloc[0]
        beyond = dl[dl["strike"] > lo["strike"]] if up else dl[dl["strike"] < lo["strike"]]
        if len(beyond):
            so = beyond.iloc[(beyond["strike"] - target).abs().argsort()[:1]].iloc[0]
            out["debit"] = [leg(lo, +1), leg(so, -1)]
    if len(cr) >= 2:
        if up:
            pool = cr[cr["strike"] <= stop] if cc_short == "stop" else cr[cr["strike"] < S]
            sc = pool.iloc[-1] if len(pool) else None
        else:
            pool = cr[cr["strike"] >= stop] if cc_short == "stop" else cr[cr["strike"] > S]
            sc = pool.iloc[0] if len(pool) else None
        if sc is not None:
            w = abs(out["debit"][0]["strike"] - out["debit"][1]["strike"]) if "debit" in out else max(sc["strike"] * 0.03, 1.0)
            far = cr[cr["strike"] < sc["strike"]] if up else cr[cr["strike"] > sc["strike"]]
            if len(far):
                tgt_k = sc["strike"] - w if up else sc["strike"] + w
                lc = far.iloc[(far["strike"] - tgt_k).abs().argsort()[:1]].iloc[0]
                out["credit"] = [leg(sc, -1), leg(lc, +1)]
    return int(d), out


# ═══════════════════════════════════════════════════════════════════════════
#  MARKET ODDS. Moontower, "Are the options market's odds any good?" (Oct 2026). A vertical spread's price over its
#  width is the market's risk-neutral chance the stock finishes past it, so a tight vertical a set number of standard
#  deviations away is a bet at stated odds. On every monthly expiry, price those verticals from the smile fitted
#  through the entry day's last-hour prints (Massive option 30-minute bars: two years on Options Starter), score the
#  odds against what each spread paid at expiration, then price today's verticals the same way.
# ═══════════════════════════════════════════════════════════════════════════

OD_ETFS = ("SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "SMH", "XBI",
           "KRE", "GLD", "SLV", "TLT", "HYG", "EEM", "EFA", "FXI", "GDX", "XOP", "IBB", "ITB", "XRT", "OIH", "USO")
OD_KS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)                   # target moves, in sd of the expiry's ATM IV, each way
OD_Z = (-2.75, -2.25, -1.75, -1.25, -0.75, -0.4, 0.0, 0.4, 0.75, 1.25, 1.75, 2.25, 2.75)   # strikes fetched, sd of realized vol x1.1
OD_BINS = (0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0)
OD_BIN_LABELS = [f"{a * 100:g}-{b * 100:g}%" for a, b in zip(OD_BINS[:-1], OD_BINS[1:])]
OD_FILE = HERE / "data" / "odds_study.parquet"
OD_CACHE = HERE / "data" / "odds_cache"
OD_DAYS = 730            # Options Starter: two years of option bars
OD_ERP = 0.05            # equity risk premium for the drift check, per year
OD_MIN_PTS = 5           # out-of-the-money prints a smile needs
OD_FEE = 0.0065          # $0.65 a contract, per share
OD_MIN_G = 12            # expiries a cell needs before it gets a verdict
OD_MIN_N = 40            # spreads a cell needs before it gets a verdict
OD_OCC_RE = re.compile(r"^O:([A-Z][A-Z0-9.]{0,9}?)(\d{6})([CP])(\d{8})$")


# ── small pieces ───────────────────────────────────────────────────────────────────────────────────────────────────
def od_occ(und: str, exp: date, kind: str, strike: float) -> str:
    return f"O:{und.replace('.', '')}{exp:%y%m%d}{'C' if kind == 'call' else 'P'}{int(round(strike * 1000)):08d}"


def od_parse_occ(t: Any) -> Optional[Tuple[str, date, str, float]]:
    """O:NVDA250117C00140000 -> ("NVDA", 2025-01-17, "call", 140.0)."""
    m = OD_OCC_RE.match(str(t or ""))
    if not m:
        return None
    und, ymd, cp, k = m.groups()
    try:
        exp = datetime.strptime(ymd, "%y%m%d").date()
    except ValueError:
        return None
    return und, exp, "call" if cp == "C" else "put", int(k) / 1000.0


def od_third_fridays(start: date, end: date) -> List[date]:
    out, d = [], date(start.year, start.month, 1)
    while d <= end:
        f = d + timedelta(days=(4 - d.weekday()) % 7 + 14)
        if start <= f <= end:
            out.append(f)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


def od_half_years(start: date, end: date):
    """Calendar half-years from the one holding `start`, so cached chunks keep their names as the window rolls."""
    a = date(start.year, 1 if start.month < 7 else 7, 1)
    while a <= end:
        nb = date(a.year, 7, 1) if a.month < 7 else date(a.year + 1, 1, 1)
        b = min(end, nb - timedelta(days=1))
        yield a, b
        a = nb


def od_bars(rows: Optional[List[dict]], daily: bool) -> pd.DataFrame:
    cols = ["open", "high", "low", "close", "volume"]
    if not rows:
        return pd.DataFrame(columns=cols, dtype=float)
    df = pd.DataFrame(rows)
    if "t" not in df:
        return pd.DataFrame(columns=cols, dtype=float)
    t = pd.to_datetime(df["t"], unit="ms", utc=True)
    try:
        t = t.dt.tz_convert("America/New_York").dt.tz_localize(None)
    except Exception:
        t = t.dt.tz_localize(None)
        t = t - pd.to_timedelta([et_offset_hours(x.to_pydatetime()) for x in t], unit="h")
    out = pd.DataFrame({c: pd.to_numeric(df.get(c[0]), errors="coerce") for c in cols})
    out.index = pd.DatetimeIndex(t.dt.normalize() if daily else t)
    return out[~out.index.duplicated(keep="last")].sort_index()


# ── Massive, with an on-disk cache ─────────────────────────────────────────────────────────────────────────────────
class OdClient:
    """Massive with a gzip-JSON cache per request under data/odds_cache: a stopped build resumes where it stopped and a
    rebuild costs nothing for what's already been fetched. Failed requests aren't cached, so they're retried next time.
    Raises PlanError when the key or plan doesn't cover an endpoint."""

    def __init__(self, key: str, cache: Path = OD_CACHE, offline: bool = False):
        self.key, self.cache, self.offline = key, Path(cache), offline
        self.calls = 0
        self._lock = threading.Lock()

    def _count(self) -> None:
        with self._lock:
            self.calls += 1

    def _get_all(self, path: str, params: Dict[str, Any], max_pages: int = 50) -> Optional[List[dict]]:
        last: Optional[Exception] = None
        for base in MASSIVE_BASES:
            try:
                js = http_json(f"{base}{path}", {**params, "apiKey": self.key})
            except PlanError as e:
                last = e
                continue
            except Exception:
                return None
            self._count()
            if js is None:                                    # 404: nothing there
                return []
            rows = list(js.get("results") or [])
            pages = 1
            while js and js.get("next_url") and pages < max_pages:
                nxt = js["next_url"]
                try:
                    js = http_json(nxt + ("&" if "?" in nxt else "?") + f"apiKey={self.key}")
                except PlanError:
                    raise
                except Exception:
                    return None
                self._count()
                rows += (js or {}).get("results") or []
                pages += 1
            return rows
        if last:
            raise last
        return None

    def _cached(self, rel: str, fetch):
        p = self.cache / rel
        if p.exists():
            try:
                return json.loads(gzip.decompress(p.read_bytes()))
            except Exception:
                pass
        if self.offline:
            return None
        data = fetch()
        if data is None:
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".{threading.get_ident()}.tmp")
        tmp.write_bytes(gzip.compress(json.dumps(data).encode()))
        os.replace(tmp, p)
        return data

    def daily(self, t: str, start: date, end: date, adjusted: bool = True) -> pd.DataFrame:
        rows = self._cached(f"stocks/{t}/d{'a' if adjusted else 'u'}_{start}_{end}.json.gz", lambda: self._get_all(
            f"/v2/aggs/ticker/{t}/range/1/day/{start}/{end}",
            {"adjusted": "true" if adjusted else "false", "sort": "asc", "limit": 50000}))
        return od_bars(rows, daily=True)

    def m30(self, t: str, start: date, end: date) -> pd.DataFrame:
        parts = []
        for a, b in od_half_years(start, end):
            rows = self._cached(f"stocks/{t}/m30_{a}_{b}.json.gz", lambda a=a, b=b: self._get_all(
                f"/v2/aggs/ticker/{t}/range/30/minute/{a}/{b}", {"adjusted": "false", "sort": "asc", "limit": 50000}))
            df = od_bars(rows, daily=False)
            if len(df):
                parts.append(df)
        if not parts:
            return od_bars(None, False)
        out = pd.concat(parts).sort_index()
        return out[~out.index.duplicated(keep="last")]

    def contracts(self, und: str, exp: date) -> List[dict]:
        def fetch():
            out = []
            for expired in (("true", "false") if exp >= date.today() - timedelta(days=3) else ("true",)):
                part = self._get_all("/v3/reference/options/contracts",
                                     {"underlying_ticker": und, "expiration_date": exp.isoformat(), "expired": expired,
                                      "limit": 1000})
                if part is None:
                    return None
                out += part
            return [{"ticker": r_.get("ticker"), "type": r_.get("contract_type"), "strike": r_.get("strike_price")}
                    for r_ in out if r_.get("ticker")]
        return self._cached(f"contracts/{und}/{exp}.json.gz", fetch) or []

    def option_m30(self, contract: str, start: date, end: date) -> pd.DataFrame:
        safe = contract.replace(":", "_")
        root = (od_parse_occ(contract) or ("X",))[0]
        rows = self._cached(f"options/{root}/{safe}_{start}_{end}.json.gz", lambda: self._get_all(
            f"/v2/aggs/ticker/{contract}/range/30/minute/{start}/{end}", {"adjusted": "false", "sort": "asc", "limit": 50000}))
        return od_bars(rows, daily=False)

    def dividends(self, t: str, start: date, end: date) -> List[Tuple[date, float]]:
        prm = {"ticker": t, "ex_dividend_date.gte": start.isoformat(), "ex_dividend_date.lte": end.isoformat(), "limit": 1000}

        def fetch():
            rows_ = self._get_all("/stocks/v1/dividends", prm, max_pages=3)
            return rows_ if rows_ else self._get_all("/v3/reference/dividends", prm, max_pages=3)
        rows = self._cached(f"divs/{t}_{start}_{end}.json.gz", fetch)
        out = []
        for x in rows or []:
            try:
                ex = datetime.strptime(str(x.get("ex_dividend_date"))[:10], "%Y-%m-%d").date()
            except ValueError:
                continue
            amt = _n(x.get("cash_amount"), np.nan)
            if np.isfinite(amt) and amt > 0 and (x.get("currency") or "USD") == "USD":
                out.append((ex, float(amt)))
        return sorted(set(out))


class OdDemoClient:
    """Synthetic Massive for the demo and the tests. Each name follows a path with its own vol (constant, or wandering),
    a drift, rare gaps down and an optional market factor; option prints come from a 'market' smile, the true vol times
    a premium with a put skew, priced with the name's dividends escrowed. A print exists in the last hour with a chance
    that falls away from the money."""

    def __init__(self, today: Optional[date] = None, vol_mult: float = 1.10, skew: float = 0.8, curve: float = 1.5,
                 drift: float = 0.08, jump_p: float = 0.002, jump: float = -0.06, r: float = 0.04, seed: int = 11,
                 print_p: float = 0.92, vol_walk: float = 0.06, mkt_corr: float = 0.5,
                 vols: Optional[Dict[str, float]] = None, div_yield: Optional[Dict[str, float]] = None,
                 splits: Optional[Dict[str, Tuple[date, float]]] = None, thursday: Sequence[date] = ()):
        self.today = today or last_completed_session()
        self.vol_mult, self.skew, self.curve, self.drift = vol_mult, skew, curve, drift
        self.jump_p, self.jump, self.r, self.seed, self.print_p = jump_p, jump, r, seed, print_p
        self.vol_walk, self.mkt_corr = vol_walk, mkt_corr
        self.vols, self.div_yield, self.splits = vols or {}, div_yield, splits or {}
        self.thursday = set(thursday)
        self.calls = 0
        self._p: Dict[str, Dict[str, Any]] = {}
        idx = pd.bdate_range(self.today - timedelta(days=1150), self.today)
        self.idx = idx[idx <= pd.Timestamp(self.today)]
        self.mkt = np.random.default_rng(seed).standard_normal(len(self.idx))

    def _path(self, sym: str) -> Dict[str, Any]:
        if sym in self._p:
            return self._p[sym]
        h = zlib.crc32(sym.encode())
        rng = np.random.default_rng((h ^ (self.seed * 7919)) & 0xFFFFFFFF)
        n = len(self.idx)
        base = self.vols.get(sym, (0.13 + (h % 40) / 100.0) if sym not in OD_ETFS else (0.12 + (h % 15) / 100.0))
        a = np.zeros(n)
        if self.vol_walk > 0:
            e = rng.normal(0, self.vol_walk, n)
            for i in range(1, n):
                a[i] = 0.97 * a[i - 1] + e[i]
        sig = base * np.exp(np.clip(a, -0.6, 0.6))
        dt = 1.0 / 252
        rho = self.mkt_corr
        z = rho * self.mkt + math.sqrt(max(1 - rho * rho, 0.0)) * rng.standard_normal(n)
        jumps = np.where(rng.random(n) < self.jump_p, self.jump, 0.0)
        comp = -self.jump_p * (math.exp(self.jump) - 1.0)
        lr = (self.drift + comp * 252 - 0.5 * sig * sig) * dt + sig * math.sqrt(dt) * z + jumps
        lr[0] = 0.0
        c = (25.0 + h % 300) * np.exp(np.cumsum(lr))
        y = (self.div_yield or {}).get(sym, 0.0) if self.div_yield is not None else (0.015 if h % 3 == 0 else 0.0)
        divs: List[Tuple[date, float]] = []
        if y > 0:
            for i in range(20 + h % 40, n, 63):
                amt = round(float(c[i - 1]) * y / 4, 4)
                divs.append((self.idx[i].date(), amt))
                c[i:] = c[i:] * (1 - amt / c[i - 1])
        unadj = c.copy()
        if sym in self.splits:
            d0, ratio = self.splits[sym]
            unadj = np.where(self.idx >= pd.Timestamp(d0), c / ratio, c)
        out = {"c": c, "u": unadj, "sig": sig, "divs": divs, "pos": {d: i for i, d in enumerate(self.idx)}}
        self._p[sym] = out
        return out

    def _frame(self, close: np.ndarray, sel: np.ndarray) -> pd.DataFrame:
        cl = close[sel]
        op = np.r_[cl[0], cl[:-1]]
        return pd.DataFrame({"open": op, "high": np.maximum(op, cl) * 1.004, "low": np.minimum(op, cl) * 0.996,
                             "close": cl, "volume": 1e6}, index=self.idx[sel])

    def daily(self, t: str, start: date, end: date, adjusted: bool = True) -> pd.DataFrame:
        self.calls += 1
        p = self._path(t)
        sel = (self.idx >= pd.Timestamp(start)) & (self.idx <= pd.Timestamp(end))
        return self._frame(p["c"] if adjusted else p["u"], sel)

    def m30(self, t: str, start: date, end: date) -> pd.DataFrame:
        self.calls += 1
        p = self._path(t)
        sel = (self.idx >= pd.Timestamp(start)) & (self.idx <= pd.Timestamp(end))
        days, cl = self.idx[sel], p["u"][sel]
        ts = list(days + pd.Timedelta(hours=14, minutes=30)) + list(days + pd.Timedelta(hours=15)) + \
            list(days + pd.Timedelta(hours=15, minutes=30))
        vals = list(cl * 0.999) + list(cl * 1.0005) + list(cl)
        df = pd.DataFrame({"open": vals, "high": vals, "low": vals, "close": vals, "volume": 1e5}, index=pd.DatetimeIndex(ts))
        return df.sort_index()

    def contracts(self, und: str, exp: date) -> List[dict]:
        self.calls += 1
        fri = exp + timedelta(days=(4 - exp.weekday()) % 7)
        if (exp.weekday() == 4 and exp in self.thursday) or (exp.weekday() == 3 and fri not in self.thursday):
            return []
        p = self._path(und)
        lo_d, hi_d = pd.Timestamp(exp - timedelta(days=75)), pd.Timestamp(exp)
        sel = (self.idx >= lo_d) & (self.idx <= hi_d)
        if sel.sum() < 5 or pd.Timestamp(exp) > self.idx[-1] + pd.Timedelta(days=60):
            return []
        u = p["u"][sel]
        step = float(br_strike_step(float(np.median(u))))
        ks = np.arange(math.floor(0.45 * u.min() / step) * step, 1.7 * u.max() + step, step)
        ks = ks[ks > 0]
        return [{"ticker": od_occ(und, exp, typ, float(k)), "type": typ, "strike": round(float(k), 3)}
                for k in ks for typ in ("call", "put")]

    def market_iv(self, sym: str, i: int, x: np.ndarray, T: float) -> np.ndarray:
        p = self._path(sym)
        atm = p["sig"][i] * self.vol_mult
        return np.maximum(atm * (1.0 - self.skew * x + self.curve * x * x), 0.3 * atm)

    def pv_div(self, sym: str, d: date, exp: date, r: float) -> float:
        return float(sum(a_ * math.exp(-r * (x_ - d).days / 365.0) for x_, a_ in self._path(sym)["divs"] if d < x_ <= exp))

    def option_m30(self, contract: str, start: date, end: date) -> pd.DataFrame:
        self.calls += 1
        und, exp, kind, K = od_parse_occ(contract)
        p = self._path(und)
        sel = (self.idx >= pd.Timestamp(start)) & (self.idx <= pd.Timestamp(min(end, exp - timedelta(days=1))))
        rows_t, rows_px = [], []
        for d in self.idx[sel]:
            i = p["pos"][d]
            g = np.random.default_rng(zlib.crc32(f"{contract}{d:%Y%m%d}{self.seed}".encode()))
            late = g.random() < 0.8                           # most last prints in the 15:30 bar, the rest at 15:00
            S = float(p["u"][i]) * (1.0 if late else 1.0005)  # the stock's price in that bar (see m30)
            T = (exp - d.date()).days / 365.0
            pv = self.pv_div(und, d.date(), exp, self.r)
            F = (S - pv) * math.exp(self.r * T)
            x = np.array([math.log(K / F)])
            iv = self.market_iv(und, i, x, T)
            atm = p["sig"][i] * self.vol_mult
            chance = self.print_p * math.exp(-abs(float(x[0])) / max(4.0 * atm * math.sqrt(T), 0.02))
            if g.random() > chance:
                continue
            px = float(av_bs(S, K, T, iv, self.r, kind == "call", pv)[0])
            if px < 0.01:
                continue
            rows_t.append(d + pd.Timedelta(hours=15, minutes=30 if late else 0))
            rows_px.append(round(px, 2))
        if not rows_t:
            return od_bars(None, False)
        return pd.DataFrame({"open": rows_px, "high": rows_px, "low": rows_px, "close": rows_px,
                             "volume": 10.0}, index=pd.DatetimeIndex(rows_t))

    def dividends(self, t: str, start: date, end: date) -> List[Tuple[date, float]]:
        self.calls += 1
        return [(d, a) for d, a in self._path(t)["divs"] if start <= d <= end]


# ── one name's history ─────────────────────────────────────────────────────────────────────────────────────────────
def od_listed(client, sym: str, friday: date) -> Tuple[Optional[date], List[dict]]:
    """The monthly expiry's listed contracts: the third Friday, or the Thursday before when that Friday was a holiday.
    Adjusted contracts (a different root after a split or a special dividend) are left out."""
    root = sym.replace(".", "")
    for exp in (friday, friday - timedelta(days=1)):
        out = []
        for c in client.contracts(sym, exp):
            p = od_parse_occ(c.get("ticker"))
            if p and p[0] == root and p[1] == exp and c.get("strike") and c.get("type") in ("call", "put"):
                out.append({"ticker": c["ticker"], "type": c["type"], "strike": float(c["strike"])})
        if out:
            return exp, out
    return None, []


def od_last_hour(opt: Optional[pd.DataFrame], stock: Optional[pd.DataFrame], day: pd.Timestamp
                 ) -> Optional[Tuple[float, float, pd.Timestamp]]:
    """The option's last traded 30-minute bar starting at 15:00 ET or later that session, with the stock's close in the
    same bar: (price, spot, bar start). None when it didn't trade in the last hour (a stale price)."""
    if opt is None or opt.empty or stock is None or stock.empty:
        return None
    o = opt[(opt.index.normalize() == pd.Timestamp(day).normalize()) & (opt["volume"].fillna(0) > 0)]
    o = o[(o.index.hour == 15)]
    if o.empty:
        return None
    t = o.index[-1]
    px = float(o["close"].iloc[-1])
    sp = stock["close"].get(t)
    if sp is None or not np.isfinite(px) or px <= 0 or not np.isfinite(float(sp)):
        return None
    return px, float(sp), t


def od_fit(K, px, S, call, T: float, r: float, pv: float, min_pts: int = OD_MIN_PTS) -> Optional[Dict[str, Any]]:
    """European IVs from the prints (the stock less its dividends' present value, so the forward is right), then the
    VRP desk's smile (a weighted quadratic in ln K/F) through the out-of-the-money ones; through every print with a
    valid IV when fewer than `min_pts` out-of-the-money ones traded (in-the-money last trades are noisier)."""
    K, px, S = (np.asarray(x, float) for x in (K, px, S))
    call = np.asarray(call, bool)
    if len(K) < min_pts:
        return None
    F = (S - pv) * math.exp(r * T)
    iv = av_bs_iv(px, S, K, np.full(len(K), T), r, call, pv)
    otm = np.where(call, K >= F, K <= F)
    use = otm & np.isfinite(iv)
    if int(use.sum()) < min_pts:
        use = np.isfinite(iv)
    if int(use.sum()) < min_pts:
        return None
    x = np.log(K / F)
    p = av_smile_fit(x[use], iv[use], T)
    if p is None:
        return None
    atm = float(np.polyval(p, 0.0))
    if not (0.02 < atm < 4.0):
        return None
    res = iv[use] - np.polyval(p, x[use])
    return {"p": np.asarray(p, float), "atm": atm, "rmse": float(np.sqrt(np.mean(res ** 2))), "n": int(use.sum()),
            "kmin": float(K[use].min()), "kmax": float(K[use].max()),
            "n_put": int((use & ~call).sum()), "n_call": int((use & call).sum()), "otm_only": bool((use <= otm).all())}


def od_strikes_for(strikes: np.ndarray, Kt: float, side: str) -> Optional[Tuple[float, float]]:
    """The tightest listed vertical that is fully in the money if the stock reaches the target: for a rally, the call
    spread whose upper strike is the highest at or under the target; for a drop, the put spread whose lower strike is
    the lowest at or over it."""
    s = np.asarray(strikes, float)
    if len(s) < 2 or not np.isfinite(Kt):
        return None
    if side == "up":
        i = int(np.searchsorted(s, Kt + 1e-9, side="right")) - 1
        return (float(s[i - 1]), float(s[i])) if i >= 1 else None
    i = int(np.searchsorted(s, Kt - 1e-9, side="left"))
    return (float(s[i]), float(s[i + 1])) if i <= len(s) - 2 else None


def od_price(S, T, r, pv, P, k_lo, k_hi, up, drift: float = 0.0, flat=None) -> Tuple[np.ndarray, ...]:
    """Each vertical's debit off its smile, and the odds that implies: the debit grown at the rate over the width, the
    market's risk-neutral expected payout as a share of the width (about the chance of finishing past the midpoint).
    P: (n, 3) quadratic coefficients in ln K/F. flat: one vol for every strike (the lognormal benchmark). drift: shift
    the stock by this rate a year before pricing, the smile riding along (what the odds would be if the stock earned it).
    Returns (debit, odds, lower-strike leg value, upper-strike leg value)."""
    S, T, r, pv, k_lo, k_hi = (np.atleast_1d(np.asarray(x, float)) for x in (S, T, r, pv, k_lo, k_hi))
    up = np.atleast_1d(np.asarray(up, bool))
    P = np.atleast_2d(np.asarray(P, float))
    Se = S * np.exp(drift * T)
    F = (Se - pv) * np.exp(r * T)

    def vol(K):
        if flat is not None:
            return np.clip(np.broadcast_to(np.asarray(flat, float), K.shape), 0.03, 4.0)
        x = np.log(K / F)
        return np.clip(P[:, 0] * x * x + P[:, 1] * x + P[:, 2], 0.03, 4.0)

    v_lo = av_bs(Se, k_lo, T, vol(k_lo), r, up, pv)
    v_hi = av_bs(Se, k_hi, T, vol(k_hi), r, up, pv)
    D = np.where(up, v_lo - v_hi, v_hi - v_lo)
    q = D * np.exp(r * T) / (k_hi - k_lo)
    return D, q, v_lo, v_hi


def od_name(client, sym: str, start: date, end: date, dtes: Sequence[int] = (30,), ks: Sequence[float] = OD_KS,
            rate_fn=None, workers: int = 8, group: str = "", min_pts: int = OD_MIN_PTS) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Every scored vertical for one name: for each monthly expiry and entry (expiry less each of `dtes` calendar days,
    the session on or before), fetch about 14 contracts spread over +/-2.75 sd of realized vol, take their last-hour
    prints, fit the smile, price the tightest vertical fully in the money at each +/-k sd target (k in ATM-IV sd), and
    read what it paid on the expiration close. Entries whose window holds a split are dropped."""
    log: Dict[str, Any] = {"ticker": sym, "group": group, "expiries": 0, "smiles": 0, "spreads": 0, "why": {}}

    def skip(w):
        log["why"][w] = log["why"].get(w, 0) + 1

    rate_fn = rate_fn or (lambda d: AV_RATE_DEFAULT)
    pre = start - timedelta(days=140)
    du = client.daily(sym, pre, end, adjusted=False)
    da = client.daily(sym, pre, end, adjusted=True)
    if du is None or len(du) < 80 or da is None or da.empty:
        skip("no daily bars")
        return pd.DataFrame(), log
    du, da = du.astype(float), da.astype(float)
    sess = du.index
    lr = np.log(da["close"]).diff()
    hvg = pd.concat([lr.rolling(20, min_periods=15).std(), lr.rolling(60, min_periods=40).std()], axis=1).max(axis=1)
    hvg = (hvg * math.sqrt(252)).reindex(sess)
    hv20 = (lr.rolling(20, min_periods=15).std() * math.sqrt(252)).reindex(sess)
    ratio = (du["close"] / da["close"].reindex(sess)).astype(float)
    last_sess = sess[-1].date()
    divs = client.dividends(sym, pre, last_sess + timedelta(days=60))
    plan = []
    for fr in od_third_fridays(start + timedelta(days=min(dtes)), min(end, last_sess) + timedelta(days=1)):
        exp, listed = od_listed(client, sym, fr)
        if exp is None:
            skip("no listed contracts")
            continue
        if exp > last_sess:
            continue
        calls = np.array(sorted({c["strike"] for c in listed if c["type"] == "call"}))
        puts = np.array(sorted({c["strike"] for c in listed if c["type"] == "put"}))
        by = {(c["type"], c["strike"]): c["ticker"] for c in listed}
        log["expiries"] += 1
        for d in dtes:
            i = int(sess.searchsorted(pd.Timestamp(exp - timedelta(days=int(d))), side="right")) - 1
            if i < 0:
                continue
            ent = sess[i]
            if ent.date() < start or ent.date() >= exp:
                continue
            sg = _n(hvg.iloc[i], np.nan)
            if not np.isfinite(sg):
                skip("no realized vol yet")
                continue
            S0 = float(du["close"].iloc[i])
            T = (exp - ent.date()).days / 365.0
            sg = float(np.clip(sg * 1.1, 0.08, 2.0))
            want = set()
            for z in OD_Z:
                Kz = S0 * math.exp(z * sg * math.sqrt(T))
                if z <= 0 and len(puts):
                    want.add(("put", float(puts[np.argmin(np.abs(puts - Kz))])))
                if z >= 0 and len(calls):
                    want.add(("call", float(calls[np.argmin(np.abs(calls - Kz))])))
            legs = [(w[0], w[1], by[w]) for w in sorted(want) if w in by]
            plan.append({"exp": exp, "dte": int(d), "entry": ent, "i": i, "S0": S0, "T": T, "legs": legs,
                         "calls": calls, "puts": puts})
    if not plan:
        return pd.DataFrame(), log
    m30 = client.m30(sym, min(p_["entry"] for p_ in plan).date(), max(p_["entry"] for p_ in plan).date())
    span: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {}
    for p_ in plan:
        for _, _, t_ in p_["legs"]:
            a_, b_ = span.get(t_, (p_["entry"], p_["entry"]))
            span[t_] = (min(a_, p_["entry"]), max(b_, p_["entry"]))
    bars: Dict[str, pd.DataFrame] = {}

    def get(t_):
        a_, b_ = span[t_]
        return t_, client.option_m30(t_, a_.date(), b_.date())

    if workers > 1 and len(span) > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as ex:
            for fut in as_completed([ex.submit(get, t_) for t_ in span]):
                t_, b_ = fut.result()
                bars[t_] = b_
    else:
        for t_ in span:
            bars[t_] = get(t_)[1]
    rows = []
    for p_ in plan:
        ent, exp, T = p_["entry"], p_["exp"], p_["T"]
        pts = []
        for typ, K, t_ in p_["legs"]:
            pr = od_last_hour(bars.get(t_), m30, ent)
            if pr:
                pts.append((typ == "call", K, pr[0], pr[1]))
        if len(pts) < min_pts:
            skip("too few last-hour prints")
            continue
        r = float(rate_fn(ent))
        pv = float(sum(a_ * math.exp(-r * (x_ - ent.date()).days / 365.0) for x_, a_ in divs if ent.date() < x_ <= exp))
        cp, K, px, S = (np.array([x[j] for x in pts]) for j in range(4))
        fit = od_fit(K, px, S, cp.astype(bool), T, r, pv, min_pts)
        if fit is None:
            skip("too few valid IVs for a smile")
            continue
        j = int(sess.searchsorted(pd.Timestamp(exp), side="right")) - 1
        if j <= p_["i"] or (exp - sess[j].date()).days > 3:
            skip("no close at expiry")
            continue
        if abs(ratio.iloc[j] / ratio.iloc[p_["i"]] - 1) > 0.01:
            skip("split before expiry")
            continue
        S_ref, ST = p_["S0"], float(du["close"].iloc[j])
        sdT = fit["atm"] * math.sqrt(T)
        log["smiles"] += 1
        base = {"ticker": sym, "group": group, "expiry": pd.Timestamp(exp), "entry": ent, "dte": p_["dte"], "T": T, "r": r,
                "spot": S_ref, "pv_div": pv, "fwd": (S_ref - pv) * math.exp(r * T), "atm_iv": fit["atm"],
                "hv20": _n(hv20.iloc[p_["i"]], np.nan), "n_pts": fit["n"], "rmse": fit["rmse"], "kmin": fit["kmin"],
                "kmax": fit["kmax"], "p2": fit["p"][0], "p1": fit["p"][1], "p0": fit["p"][2], "otm_only": fit["otm_only"],
                "s_T": ST}
        for side in ("up", "down"):
            arr = p_["calls"] if side == "up" else p_["puts"]
            for k in ks:
                Kt = S_ref * math.exp((k if side == "up" else -k) * sdT)
                kk = od_strikes_for(arr, Kt, side)
                if kk is None:
                    continue
                rows.append({**base, "side": side, "k": float(k), "target": Kt, "k_lo": kk[0], "k_hi": kk[1]})
    if not rows:
        return pd.DataFrame(), log
    df = pd.DataFrame(rows)
    up = df["side"].eq("up").to_numpy()
    a_ = [df[c].to_numpy(float) for c in ("spot", "T", "r", "pv_div")]
    P = df[["p2", "p1", "p0"]].to_numpy(float)
    lo, hi = df["k_lo"].to_numpy(float), df["k_hi"].to_numpy(float)
    D, q, v_lo, v_hi = od_price(*a_, P, lo, hi, up)
    _, qf, _, _ = od_price(*a_, P, lo, hi, up, flat=df["atm_iv"].to_numpy(float))
    W = hi - lo
    ST = df["s_T"].to_numpy(float)
    df["width"], df["debit"], df["q"], df["q_flat"], df["v_lo"], df["v_hi"] = W, D, q, qf, v_lo, v_hi
    df["paid"] = np.clip(np.where(up, (ST - lo) / W, (hi - ST) / W), 0.0, 1.0)
    df["inside"] = (lo >= df["kmin"].to_numpy() - 1e-9) & (hi <= df["kmax"].to_numpy() + 1e-9)
    df = df[np.isfinite(df["q"]) & (df["q"] > 0.0005) & (df["q"] < 0.9995)].reset_index(drop=True)
    log["spreads"] = len(df)
    return df, log


def od_build(client, names: Sequence[str], groups: Dict[str, str], start: date, end: date, dtes: Sequence[int] = (30,),
             ks: Sequence[float] = OD_KS, rate_fn=None, workers: int = 8, progress=None) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    parts, logs = [], []
    for n_, sym in enumerate(names):
        if progress is not None:
            progress(n_ / max(len(names), 1), f"{sym}: listed strikes, prints and smiles ({n_ + 1} of {len(names)}; "
                                              f"{client.calls:,} requests so far)")
        try:
            df, lg = od_name(client, sym, start, end, dtes, ks, rate_fn, workers, groups.get(sym, ""))
        except PlanError:
            raise
        except Exception as e:
            df, lg = pd.DataFrame(), {"ticker": sym, "group": groups.get(sym, ""), "error": f"{type(e).__name__}: {e}"}
        logs.append(lg)
        if len(df):
            parts.append(df)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(out):
        out["built"] = pd.Timestamp(datetime.now()).floor("s")
    return out, logs


def od_load(path: Optional[Path] = None) -> Optional[pd.DataFrame]:
    path = Path(path or OD_FILE)
    try:
        return pd.read_parquet(path) if path.exists() else None
    except Exception:
        return None


def od_save(new: pd.DataFrame, path: Optional[Path] = None) -> pd.DataFrame:
    """Merge into the saved study: the names and entry horizons just built replace their old rows; the rest stay."""
    path = Path(path or OD_FILE)
    old = od_load(path)
    out = new
    if old is not None and len(old) and len(new):
        built = set(zip(new["ticker"], new["dte"]))
        keep = [(t, d) not in built for t, d in zip(old["ticker"], old["dte"])]
        out = pd.concat([old[np.array(keep, bool)], new], ignore_index=True)
    elif old is not None and len(old):
        out = old
    if len(out):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        out.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    return out


def od_rate_fn(cfg, start: date):
    """Each entry day's 3-month T-bill (FRED DTB3, continuously compounded) when there's a FRED key, else the default."""
    if cfg.get("fred_key") and cfg.get("source") == "massive":
        try:
            s = memo(("od_dtb3", start.isoformat(), date.today().isoformat()),
                     lambda: fred_series("DTB3", cfg["fred_key"], (start - timedelta(days=20)).isoformat()))
            if len(s):
                rc = (-np.log(np.clip(1 - s / 100.0 * 91 / 360, 1e-6, None)) / (91 / 365)).sort_index()

                def f(d, rc=rc):
                    i = int(rc.index.searchsorted(pd.Timestamp(d), side="right")) - 1
                    return float(rc.iloc[max(i, 0)])
                return f, "3-month T-bill on each entry day (FRED DTB3)"
        except Exception:
            pass
    return (lambda d: AV_RATE_DEFAULT), f"{AV_RATE_DEFAULT:.0%} assumed (add a FRED key for each day's T-bill)"


# ── scoring ────────────────────────────────────────────────────────────────────────────────────────────────────────
def od_prepare(df: pd.DataFrame, erp: float = OD_ERP, frac: float = 0.03, inside_only: bool = True) -> pd.DataFrame:
    """Adds the drift-check odds (q_erp), the cost of crossing half the spread on both legs plus fees (in width units,
    grown to expiry like the odds), and the gaps: paid - odds, net of costs, and beyond the drift check."""
    if df is None or not len(df):
        return pd.DataFrame()
    d = (df[df["inside"].astype(bool)] if inside_only else df).copy()
    if not len(d):
        return d
    up = d["side"].eq("up").to_numpy()
    S, T, r, pv = (d[c].to_numpy(float) for c in ("spot", "T", "r", "pv_div"))
    lo, hi = d["k_lo"].to_numpy(float), d["k_hi"].to_numpy(float)
    _, qe, _, _ = od_price(S, T, r, pv, d[["p2", "p1", "p0"]].to_numpy(float), lo, hi, up, drift=erp)
    etf = d["group"].eq("ETF").to_numpy()

    def hs(px):
        return np.where(etf, av_half_spread(px, S, "etf", frac), av_half_spread(px, S, "stock", frac))

    W = hi - lo
    d["q_erp"] = qe
    d["cost"] = (hs(d["v_lo"].to_numpy(float)) + hs(d["v_hi"].to_numpy(float)) + 2 * OD_FEE) / W * np.exp(r * T)
    d["gap"] = d["paid"] - d["q"]
    d["net"] = d["gap"] - d["cost"]
    d["gap_erp"] = d["paid"] - d["q_erp"]
    d["ksig"] = np.where(up, d["k"], -d["k"])
    d["qbin"] = pd.cut(d["q"], list(OD_BINS), labels=OD_BIN_LABELS, include_lowest=True)
    d["year"] = d["expiry"].dt.year.astype(str)
    return d


def od_cmean(y, g) -> Tuple[float, float, int]:
    """Mean with a standard error clustered on g (the expiry): spreads on one expiry share the market's move, so the
    real sample is the number of expiries, not the number of spreads (Petersen 2009)."""
    y = np.asarray(y, float)
    g = np.asarray(g)
    ok = np.isfinite(y)
    y, g = y[ok], g[ok]
    n = len(y)
    if n == 0:
        return np.nan, np.nan, 0
    m = float(y.mean())
    s = pd.Series(y - m).groupby(g).sum().to_numpy(float)
    G = len(s)
    se = math.sqrt(G / (G - 1) * float((s ** 2).sum())) / n if G > 1 else np.nan
    return m, se, G


def od_verdict(rec: Dict[str, Any]) -> str:
    if rec["expiries"] < OD_MIN_G or rec["spreads"] < OD_MIN_N or not np.isfinite(_n(rec.get("t"), np.nan)):
        return "THIN"
    return "CHEAP" if rec["t"] >= 2 else ("RICH" if rec["t"] <= -2 else "FAIR")


def od_table(d: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Per cell: spreads, names, expiries, mean odds and payout, the gap (paid - odds) with its clustered s.e. and t,
    return on the debit gross and net of costs, the flat-vol and drift-check odds, and a verdict: CHEAP (paid more than
    the odds, t >= 2), RICH (paid less, t <= -2), FAIR, or THIN (under 12 expiries or 40 spreads)."""
    out = []
    if d is None or not len(d):
        return pd.DataFrame()
    for key, g in d.groupby(list(by), observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        gap, se, G = od_cmean(g["gap"], g["expiry"])
        net, se_n, _ = od_cmean(g["net"], g["expiry"])
        ge, se_e, _ = od_cmean(g["gap_erp"], g["expiry"])
        rec = dict(zip(by, key))
        sq = float(g["q"].sum())
        rec.update({"spreads": len(g), "names": int(g["ticker"].nunique()), "expiries": G, "odds": float(g["q"].mean()),
                    "paid": float(g["paid"].mean()), "gap": gap, "se": se,
                    "t": gap / se if (se and np.isfinite(se) and se > 0) else np.nan,
                    "ret_debit": float(g["paid"].sum()) / sq - 1 if sq > 0 else np.nan,
                    "net": net, "t_net": net / se_n if (se_n and np.isfinite(se_n) and se_n > 0) else np.nan,
                    "ret_net": float(g["paid"].sum()) / float((g["q"] + g["cost"]).sum()) - 1,
                    "flat": float(g["q_flat"].mean()), "erp_odds": float(g["q_erp"].mean()), "gap_erp": ge,
                    "t_erp": ge / se_e if (se_e and np.isfinite(se_e) and se_e > 0) else np.nan})
        rec["verdict"] = od_verdict(rec)
        out.append(rec)
    return pd.DataFrame(out)


def od_brier(d: pd.DataFrame) -> pd.DataFrame:
    """Brier score (mean squared error of odds against the share paid) for the market's smile odds and for flat-vol
    odds on the same spreads. Skill = 1 - smile / flat: above zero, the skew carried information."""
    out = []
    for side, g in d.groupby("side"):
        bm = float(((g["paid"] - g["q"]) ** 2).mean())
        bf = float(((g["paid"] - g["q_flat"]) ** 2).mean())
        out.append({"side": side, "brier_smile": bm, "brier_flat": bf, "skill": 1 - bm / bf if bf > 0 else np.nan})
    return pd.DataFrame(out)


def od_drift(d: pd.DataFrame) -> Tuple[float, float, int]:
    """The sample's realized drift over the forward, a year: ln(close at expiry / forward) / T, one per entry, clustered
    by expiry. The options were priced to the forward, so this is the premium the stocks actually earned."""
    e = d.drop_duplicates(["ticker", "expiry", "dte"])
    return od_cmean(np.log(e["s_T"] / e["fwd"]) / e["T"], e["expiry"])


def od_lookup(prep: pd.DataFrame, side: str, q: float, group: Optional[str] = None, dte: Optional[int] = None
              ) -> Optional[Dict[str, Any]]:
    """The study's record for a spread like this one: same side and odds bucket, the same kind of name and the nearest
    entry horizon when there are enough of those, else wider."""
    if prep is None or not len(prep) or not np.isfinite(q):
        return None
    b = pd.cut(pd.Series([q]), list(OD_BINS), labels=OD_BIN_LABELS, include_lowest=True).iloc[0]
    base = prep[(prep["side"] == side) & (prep["qbin"] == b)]
    tries = []
    if dte is not None and len(base):
        near = int(min(base["dte"].unique(), key=lambda x: abs(x - dte)))
        if group:
            tries.append((base[(base["group"] == group) & (base["dte"] == near)], f"{group}, {near}-day entries"))
        tries.append((base[base["dte"] == near], f"all names, {near}-day entries"))
    if group:
        tries.append((base[base["group"] == group], group))
    tries.append((base, "all names"))
    for g, lab in tries:
        if len(g) >= OD_MIN_N and g["expiry"].nunique() >= OD_MIN_G:
            gap, se, G = od_cmean(g["gap"], g["expiry"])
            return {"gap": gap, "se": se, "t": gap / se if se > 0 else np.nan, "expiries": G, "spreads": len(g),
                    "basis": lab, "bucket": str(b)}
    return None


# ── today's verticals ──────────────────────────────────────────────────────────────────────────────────────────────
def od_live(cfg, sym: str, df: Optional[pd.DataFrame], dte_target: int, k: float, frac: float = 0.03
            ) -> Dict[str, Any]:
    """Today's tightest vertical fully in the money at a k-sd move (k > 0 a rally, k < 0 a drop) on the expiry nearest
    `dte_target`, priced exactly as the study prices history: European IVs from the prints, the smile through the
    out-of-the-money ones, the vertical off the smile."""
    src = cfg["source"]
    out: Dict[str, Any] = {"ticker": sym}
    spot0 = float(df["close"].iloc[-1]) if df is not None and len(df) else 0.0
    hv = _n(np.log(df["close"]).diff().iloc[-20:].std() * math.sqrt(252), 0.25) if df is not None and len(df) > 21 else 0.25
    raw = fetch_chain(sym, int(dte_target) + 25, src, cfg["key"], spot0 or 100.0, hv, cfg["strip"],
                      band=0.45 if spot0 else None)
    today = date.today()
    cons = [c for c in (extract_contract(x, today) for x in raw) if c and c["type"] in ("call", "put") and c["strike"]
            and c["dte"] is not None]
    live = {}
    if src == "massive" and cfg.get("key"):
        try:
            live = massive_stock_spots([sym], cfg["key"])
        except Exception:
            live = {}
    sp, sp_src, _ = pick_spot(cons, live.get(sym), spot0 or None)
    if not sp:
        return {**out, "error": "no spot"}
    dtes = sorted({c["dte"] for c in cons if c["dte"] >= 2})
    if not dtes:
        return {**out, "error": "no expiries 2+ days out"}
    d = min(dtes, key=lambda x: (abs(x - dte_target), x))
    e = [c for c in cons if c["dte"] == d]
    T = max(d, 1) / 365.0
    r, _ = av_rate(cfg)
    try:
        dv = av_dividends(sym, src, cfg["key"], sp)
    except Exception:
        dv = pd.DataFrame(columns=["ex_date", "amount", "kind"])
    pv = float(sum(a_ * math.exp(-r * t_) for t_, a_ in av_div_list(dv, today) if t_ <= T + 1e-9))
    F = (sp - pv) * math.exp(r * T)
    sess = chain_session(cons)
    priced = [c for c in e if c.get("mark")]
    fresh = [c for c in priced if c.get("mark_date") == sess]
    n_otm_f = sum(1 for c in fresh if (c["type"] == "call") == (c["strike"] >= F))
    use = fresh if n_otm_f >= OD_MIN_PTS else priced
    if len(use) < OD_MIN_PTS:
        return {**out, "error": f"{len(use)} priced contracts on the {d}-day expiry"}
    fit = od_fit([c["strike"] for c in use], [c["mark"] for c in use], np.full(len(use), sp),
                 [c["type"] == "call" for c in use], T, r, pv)
    if fit is None:
        return {**out, "error": "smile didn't fit"}
    side = "up" if k > 0 else "down"
    Kt = sp * math.exp(k * fit["atm"] * math.sqrt(T))
    arr = np.array(sorted({c["strike"] for c in e if c["type"] == ("call" if side == "up" else "put")}))
    kk = od_strikes_for(arr, Kt, side)
    if kk is None:
        return {**out, "error": "no listed strikes past the target"}
    D, q, v_lo, v_hi = od_price([sp], [T], [r], [pv], fit["p"][None, :], [kk[0]], [kk[1]], [side == "up"])
    _, qf, _, _ = od_price([sp], [T], [r], [pv], fit["p"][None, :], [kk[0]], [kk[1]], [side == "up"], flat=[fit["atm"]])
    W = kk[1] - kk[0]
    kind = "etf" if (sym in OD_ETFS or sym in INDEX_SET or sym in BENCH) else "stock"
    cost = float((av_half_spread(v_lo, sp, kind, frac) + av_half_spread(v_hi, sp, kind, frac) + 2 * OD_FEE)[0])
    Dv, qv = float(D[0]), float(q[0])
    leg = "C" if side == "up" else "P"
    legs = (f"+{kk[0]:g}{leg} / -{kk[1]:g}{leg}" if side == "up" else f"+{kk[1]:g}{leg} / -{kk[0]:g}{leg}")
    return {**out, "expiry": e[0]["expiration"], "dte": d, "spot": sp, "spot_src": sp_src, "atm_iv": fit["atm"],
            "move": k, "target": Kt, "side": side, "legs": legs, "k_lo": kk[0], "k_hi": kk[1], "width": W,
            "debit": Dv, "pays": (W - Dv) / Dv if Dv > 0 else np.nan, "q": qv, "q_flat": float(qf[0]),
            "cost": cost * math.exp(r * T) / W, "fresh": use is fresh, "n_pts": fit["n"],
            "inside": bool(kk[0] >= fit["kmin"] - 1e-9 and kk[1] <= fit["kmax"] + 1e-9), "group_kind": kind}


def od_group(sym: str, listed: set) -> str:
    if sym in OD_ETFS or sym in INDEX_SET or sym in BENCH:
        return "ETF"
    return "your list" if sym in listed else "other stock"
GR_WARROOM_DIR = Path(os.getenv("WARROOM_DATA") or (HERE / "data"))

_GZ = np.linspace(-6.5, 6.5, 801)
_GW = np.exp(-0.5 * _GZ * _GZ)
_GW = _GW / _GW.sum()


def _gr_py(v: Any) -> Any:
    """numpy / pandas scalars -> plain values (np.bool_ is not a bool; NaN becomes None)."""
    if v is None:
        return None
    if hasattr(v, "item") and not isinstance(v, (list, dict, str)):
        try:
            v = v.item()
        except Exception:
            pass
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _gr_last_row(path: Path) -> Dict[str, Any]:
    try:
        df = pd.read_parquet(path)
        return {k: _gr_py(v) for k, v in df.iloc[-1].to_dict().items()} if len(df) else {}
    except Exception:
        return {}


def _gr_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _gr_stamp(d: Path, names: Tuple[str, ...]) -> Tuple:
    out = []
    for n_ in names:
        try:
            out.append((n_, (d / n_).stat().st_mtime))
        except OSError:
            out.append((n_, None))
    return tuple(out)


def gr_load_macro(d: Path) -> Dict[str, Any]:
    """The War Room's macro read: posture and entry mode, VIX, its 5-year percentile, VIX/VIX3M, SPY trend,
    credit and carry. Empty when the War Room files are not in the folder."""
    nr = _gr_last_row(d / "narrative_regime.parquet")
    tm = _gr_last_row(d / "tactical_macro_state.parquet")
    vc = _gr_json(d / "vol_compression.json") or {}
    ir = _gr_json(d / "index_read.json") or {}
    if not (nr or tm or vc or ir):
        return {}
    m: Dict[str, Any] = {k: nr.get(k) for k in (
        "posture", "entry_mode", "entry_mode_reason", "regime_score", "current_state_name", "current_class",
        "acceleration_label", "real_rate_10y", "real_rate_label", "carry_signal", "carry_jpy_5d", "curve_regime",
        "spread_2s10s", "fed_stance", "dxy_signal", "generated_at")}
    m["tactical_label"] = tm.get("regime_label")
    m["vix"] = tm.get("headline_vix_level") if tm.get("headline_vix_level") is not None else vc.get("vix")
    m["vix_term_ratio"] = tm.get("headline_vix_term_ratio")
    m["vix_pct_5y"] = vc.get("vix_pct_5y")
    m["credit_impulse"] = tm.get("stress_credit_impulse_signal")
    m["hyg_lqd_above_50"] = tm.get("stress_hyg_lqd_above_50")
    m["rsp_spy_above_50"] = tm.get("participation_rsp_spy_above_sma")
    m["iwm_spy_above_50"] = tm.get("participation_iwm_spy_above_sma")
    spy = next((x for x in ir.get("indices", []) if x.get("ticker") == "SPY"), None)
    if spy:
        dd, ww = spy.get("daily") or {}, spy.get("weekly") or {}
        m["spy"] = {"above_50": dd.get("above_50sma"), "above_200": dd.get("above_200sma"),
                    "pct_from_52w_high": ww.get("pct_from_52w_high"), "weekly_trend": ww.get("trend")}
    warnings = []
    if tm and tm.get("headline_spy_close") is None:
        warnings.append("tactical_macro_state has no SPY close, so its SPY 50/200-day flags and sector breadth read False/0. "
                        "SPY trend here comes from index_read.json instead.")
    m["warnings"] = warnings
    return m


def gr_load_warroom(d: Path) -> Dict[str, Any]:
    wl = _gr_json(d / "daily_watchlist.json") or {}
    trig = _gr_json(d / "latest_triggers.json") or {}
    entries = {e["ticker"]: e for e in wl.get("entries", []) if e.get("ticker")}
    triggers: Dict[str, dict] = {}
    for t in trig.get("triggers", []):
        tk = t.get("ticker")
        if tk and (tk not in triggers or str(t.get("trigger_time") or "") > str(triggers[tk].get("trigger_time") or "")):
            triggers[tk] = t
    return {"entries": entries, "triggers": triggers}


def gr_warroom(d: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    files = ("narrative_regime.parquet", "tactical_macro_state.parquet", "vol_compression.json", "index_read.json",
             "daily_watchlist.json", "latest_triggers.json")
    stamp = _gr_stamp(d, files)
    return memo(("gr_wr", str(d), stamp), lambda: (gr_load_macro(d), gr_load_warroom(d)))


def gr_posture_from_climate(clim: Optional[Dict[str, Any]]) -> Tuple[Optional[str], str]:
    """No War Room posture: suggest one from the lab's climate chip (a judgment call, labeled as such)."""
    if not clim or clim.get("h") is None:
        return None, ""
    sticky = str(clim["h"].get("sticky"))
    trend = str((clim.get("ann") or {}).get("trend"))
    if sticky == "STEADY":
        p = "BUY_RIP" if trend == "TR-UP" else "NEUTRAL"
    else:
        p = {"WOI": "BUY_DIP", "CRISIS": "AVOID"}.get(sticky, "NEUTRAL")
    return p, f"Climate {sticky}{' with ' + trend if trend and trend != 'None' else ''} → {p} (suggested; the War Room posture overrides it)"


def _gr_pct(x: Optional[float], d: int = 0) -> str:
    return pct(x, d)


# ═══════════════════════════════════════════════════════════════════════════
#  MACD STRATEGIES  (Stocks > Screener)
#  MACD (Gerald Appel, late 1970s): fast EMA - slow EMA of the close. Signal: EMA of MACD.
#    Histogram: MACD - signal (Thomas Aspray, 1986). MACD is a smoothed estimate of trend
#    velocity; the histogram estimates its acceleration. 12/26/9 dates from the six-day week
#    (two weeks, a month, a week and a half). Appel used 8/17/9 for buys and 12/25(26)/9 for sells.
#  MACD-V (Alex Spiroglou, 2022; NAAIM Founders Award, CMT Charles H. Dow Award):
#    (EMA12 - EMA26) / ATR26 x 100, signal = EMA9 of MACD-V. Volatility-normalized, so the same
#    levels mean the same thing on every name. Lifecycle states (StockCharts ChartSchool):
#      Risk (oversold) below -150            Rebounding  -150..+50, above signal
#      Rallying  +50..+150, above signal     Risk (overbought) above +150, above signal
#      Retracing above -50, below signal     Reversing  -150..-50, below signal
#      Ranging   inside +/-50 for 20+ sessions (checked first)
#  Elder (Trading for a Living, 1993; Come Into My Trading Room, 2002):
#    Triple Screen: the weekly MACD-histogram slope is the tide; trade the daily pullback against
#      it; enter on a buy stop above the prior day's high.
#    Impulse: green = 13 EMA rising and histogram rising; red = both falling; blue = mixed.
#      A censor, not a signal: red forbids new longs, green forbids new shorts.
#    Bullish divergence: price makes a lower low, the histogram's second trough is shallower, and
#      the histogram crossed above zero between the troughs. The signal is the first uptick.
#  Rabil (StockCharts TV, "Mastering MACD: The Fly-By Pattern", 1 Feb 2024): treat MACD as an
#    oscillator. After a stretched run it pulls back toward zero; the zero-line reversal is the turn
#    back up. Fly-by = turns before reaching zero ("you get close to it but you don't actually
#    reach it"), his strongest version; kiss and go = touches zero; slight overrun = the MACD line
#    dips a little under zero while the signal line stays above. A pullback with ADX back to 25 or
#    lower (under both DI lines) strengthens it. Check the higher time frame first.
#  Evidence: a signal-line cross alone predicts little (Chong, Ng & Liew 2014: 4 of 5 indexes;
#    Hill 2017: S&P 100 long-short lost ~4%/yr). The zero-line cross and trend filters do better.
#    Volatility-normalized MACD over several time scales is a standard CTA trend signal
#    (Baz, Granger, Harvey, Le Roux & Rattray 2015).
#  No look-ahead: weekly values are computed as of each day (the forming week uses that day's
#  close), so the event study only uses what was known on the signal day.
# ═══════════════════════════════════════════════════════════════════════════

MC_SETTINGS = {"12/26/9": (12, 26, 9, "ema"), "8/17/9": (8, 17, 9, "ema"), "3/10/16": (3, 10, 16, "sma")}
MC_SETTING_LABEL = {"12/26/9": "12/26/9 (standard)", "8/17/9": "8/17/9 (Appel's faster buy setting)",
                    "3/10/16": "3/10/16 SMA (Raschke's 3/10 oscillator)"}
MC_SETUPS = {
    "pullback": "Pullback hook",
    "zero": "Zero-line cross",
    "cross": "Bull cross above zero",
    "rally": "Rallying thrust",
    "impulse": "Impulse value buy",
    "bulldiv": "Bullish divergence",
    "flyby_adx": "Fly-by + ADX reset",
    "flyby": "Fly-by (zero-line reversal)",
    "kiss": "Kiss and go (zero line)",
    "overrun": "Slight overrun (zero line)",
}
MC_ZLR = ["flyby_adx", "flyby", "kiss", "overrun"]          # Rabil's zero-line reversal family
FB_LOOK = 40              # sessions back to find the run's MACD peak
FB_STRETCH = 50.0         # MACD-V the run must have reached first ("stretched away from the zero line")
FB_BANDS = {"flyby": (0.05, 0.35), "kiss": (-0.05, 0.05), "overrun": (-0.30, -0.05)}   # trough as a share of the peak
FB_ADX = 25.0
MC_STATES = ["Ranging", "Rebounding", "Rallying", "Risk (overbought)", "Retracing", "Reversing", "Risk (oversold)"]
MC_STOP_KIND = {"pullback": "wave", "bulldiv": "wave", "impulse": "low10", "zero": "low10", "cross": "low10", "rally": "low10",
                "flyby_adx": "pull", "flyby": "pull", "kiss": "pull", "overrun": "pull"}
MC_STOP_TXT = {"wave": "pullback low", "low10": "10-day low", "pull": "pullback low after the run's high"}
MC_REGIME = {
    "BUY_RIP": (["cross", "rally", "pullback", "zero", "flyby_adx", "flyby"],
                "Trend is paying: continuation first (bull cross above zero, rallying thrust, fly-bys); pullback hooks for adds."),
    "BUY_DIP": (["pullback", "impulse", "bulldiv", "flyby_adx", "flyby", "kiss", "overrun"],
                "Buy weakness inside uptrends: pullback hooks, Elder value buys and Rabil's zero-line reversals; divergences "
                "only in names holding the 200-day."),
    "NEUTRAL": (["pullback", "flyby_adx"],
                "Pullback hooks and fly-bys after an ADX reset only, in names whose weekly tide is up, at reduced size. Skip "
                "crosses inside the +/-50 band."),
    "AVOID": ([], "No new MACD longs. Use MACD for exits: bearish divergence, daily impulse red, weekly tide down."),
}
MC_MODE = {
    "TIGHT_MA": (["pullback", "impulse", "flyby_adx", "flyby", "kiss"],
                 "TIGHT_MA: entries near the averages only, so pullback hooks, value buys and zero-line reversals."),
    "ANTICIPATION_ONLY": (["pullback", "bulldiv", "flyby_adx", "flyby"],
                          "ANTICIPATION_ONLY: act on hooks, fly-bys and divergences before the cross, half size; "
                          "don't chase crosses."),
    "CASH": ([], "CASH: no new longs. MACD is for exits today."),
}
MC_MAX_ROWS = 1500        # sessions kept for MACD panels (about six years)


def _mc_ma(x: pd.DataFrame, n: int, kind: str) -> pd.DataFrame:
    if kind == "sma":
        return x.rolling(n, min_periods=n).mean()
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def _mc_atr(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, n: int) -> pd.DataFrame:
    pc = c.shift(1)
    tr = np.fmax(np.fmax((h - l).to_numpy(float), (h - pc).abs().to_numpy(float)), (l - pc).abs().to_numpy(float))
    tr = pd.DataFrame(tr, index=c.index, columns=c.columns)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def mc_week_live(c: pd.DataFrame, h: pd.DataFrame, l: pd.DataFrame, n_fast: int = 12, n_slow: int = 26,
                 n_sig: int = 9, n_imp: int = 13) -> Dict[str, pd.DataFrame]:
    """Weekly MACD, MACD-V and 13-week EMA as of each day. The forming week's close is that day's close, so a
    Friday value equals the completed weekly bar and a Tuesday value is what a weekly chart showed on Tuesday."""
    wid = c.index.to_period("W-FRI")
    wk_c = c.groupby(wid).last()
    wk_h, wk_l = h.groupby(wid).max(), l.groupby(wid).min()

    def ema(x, n):
        return x.ewm(span=n, adjust=False).mean()

    def prev(x):                                    # last completed week's value, on every day of the next week
        return x.shift(1).reindex(wid).set_axis(c.index)

    def live(prev_val, today, n):
        a = 2.0 / (n + 1)
        return a * today + (1 - a) * prev_val

    ef, es, e13 = ema(wk_c, n_fast), ema(wk_c, n_slow), ema(wk_c, n_imp)
    mw = ef - es
    sw = ema(mw, n_sig)
    macd = live(prev(ef), c, n_fast) - live(prev(es), c, n_slow)
    sig = live(prev(sw), macd, n_sig)
    hist = macd - sig
    hist_prev = prev(mw - sw)
    e13_live, e13_prev = live(prev(e13), c, n_imp), prev(e13)
    hi_sofar = h.groupby(wid).cummax()
    lo_sofar = l.groupby(wid).cummin()
    pc = prev(wk_c)
    tr_live = np.fmax(np.fmax((hi_sofar - lo_sofar).to_numpy(float), (hi_sofar - pc).abs().to_numpy(float)),
                      (lo_sofar - pc).abs().to_numpy(float))
    tr_live = pd.DataFrame(tr_live, index=c.index, columns=c.columns)
    wtr = np.fmax(np.fmax((wk_h - wk_l).to_numpy(float), (wk_h - wk_c.shift(1)).abs().to_numpy(float)),
                  (wk_l - wk_c.shift(1)).abs().to_numpy(float))
    watr = pd.DataFrame(wtr, index=wk_c.index, columns=c.columns).ewm(alpha=1.0 / n_slow, adjust=False).mean()
    atr_live = tr_live / n_slow + prev(watr) * (1 - 1.0 / n_slow)
    up_h, dn_h = hist > hist_prev, hist < hist_prev
    up_e, dn_e = e13_live > e13_prev, e13_live < e13_prev
    imp = pd.DataFrame(np.where(up_h & up_e, 1, np.where(dn_h & dn_e, -1, 0)), index=c.index, columns=c.columns)
    imp = imp.where(hist_prev.notna() & e13_prev.notna())
    atr_ok = atr_live.replace(0, np.nan)
    f32 = lambda x: x.astype("float32")
    return {"macd": macd, "hist": hist, "hist_up": up_h, "macdv": f32(macd / atr_ok * 100),
            "histv": f32(hist / atr_ok * 100), "imp": f32(imp)}


def mc_divergences(low: pd.DataFrame, high: pd.DataFrame, hist: pd.DataFrame, atr: pd.DataFrame, max_gap: int = 60,
                   min_depth: float = 10.0) -> Dict[str, Any]:
    """Elder's histogram divergences, scanned bar by bar across all names at once.
    A wave is a run of same-sign histogram bars. Bullish: inside a negative wave, price's low so far is below the
    previous negative wave's low, the histogram's trough so far is shallower than that wave's trough, the troughs are
    at most max_gap sessions apart, and the histogram ticks up (first time only). Bearish mirrors it.
    The first trough must be at least min_depth deep in MACD-V units (0.1 ATR at 10), so the small wiggles of a
    steady trend, where the histogram hugs zero, don't count as divergences."""
    L, Hh, X = low.to_numpy(float), high.to_numpy(float), hist.to_numpy(float)
    A = (hist / atr.replace(0, np.nan) * 100).to_numpy(float)
    n, k = X.shape
    bull, bear = np.zeros((n, k), bool), np.zeros((n, k), bool)
    wave_low = np.full((n, k), np.nan)
    nan = np.full(k, np.nan)
    in_neg, in_pos = np.zeros(k, bool), np.zeros(k, bool)
    c_lo, c_hmin, c_imin, p_lo, p_hmin, p_imin, c_amin, p_amin = (nan.copy() for _ in range(8))
    c_hi, c_hmax, c_imax, q_hi, q_hmax, q_imax, c_amax, q_amax = (nan.copy() for _ in range(8))
    fired_b, fired_s = np.zeros(k, bool), np.zeros(k, bool)
    last_lo, prev_x = nan.copy(), nan.copy()
    for i in range(n):
        x = X[i]
        ok = np.isfinite(x)
        neg, pos = ok & (x < 0), ok & (x > 0)
        end_n, end_p = in_neg & ok & ~neg, in_pos & ok & ~pos
        p_lo, p_hmin, p_imin, p_amin = (np.where(end_n, a, b) for a, b in ((c_lo, p_lo), (c_hmin, p_hmin),
                                                                            (c_imin, p_imin), (c_amin, p_amin)))
        q_hi, q_hmax, q_imax, q_amax = (np.where(end_p, a, b) for a, b in ((c_hi, q_hi), (c_hmax, q_hmax),
                                                                            (c_imax, q_imax), (c_amax, q_amax)))
        st_n, st_p = neg & ~in_neg, pos & ~in_pos
        c_lo = np.where(st_n, L[i], np.where(neg, np.fmin(c_lo, L[i]), c_lo))
        c_hi = np.where(st_p, Hh[i], np.where(pos, np.fmax(c_hi, Hh[i]), c_hi))
        nm = neg & (st_n | (x < c_hmin))
        c_hmin, c_imin, c_amin = np.where(nm, x, c_hmin), np.where(nm, i, c_imin), np.where(nm, A[i], c_amin)
        nx = pos & (st_p | (x > c_hmax))
        c_hmax, c_imax, c_amax = np.where(nx, x, c_hmax), np.where(nx, i, c_imax), np.where(nx, A[i], c_amax)
        fired_b, fired_s = fired_b & ~st_n, fired_s & ~st_p
        have = np.isfinite(prev_x)
        tb = (neg & ~fired_b & np.isfinite(p_hmin) & (c_lo < p_lo) & (c_hmin > p_hmin) & have & (x > prev_x)
              & ((c_imin - p_imin) <= max_gap) & (p_amin <= -min_depth))
        ts = (pos & ~fired_s & np.isfinite(q_hmax) & (c_hi > q_hi) & (c_hmax < q_hmax) & have & (x < prev_x)
              & ((c_imax - q_imax) <= max_gap) & (q_amax >= min_depth))
        bull[i], bear[i] = tb, ts
        fired_b, fired_s = fired_b | tb, fired_s | ts
        in_neg, in_pos = np.where(ok, neg, in_neg), np.where(ok, pos, in_pos)
        last_lo = np.where(neg, c_lo, last_lo)
        wave_low[i] = last_lo
        prev_x = np.where(ok, x, prev_x)
    forming_b = (in_neg & ~fired_b & np.isfinite(p_hmin) & (c_lo < p_lo) & (c_hmin > p_hmin)
                 & ((c_imin - p_imin) <= max_gap) & (p_amin <= -min_depth))
    forming_s = (in_pos & ~fired_s & np.isfinite(q_hmax) & (c_hi > q_hi) & (c_hmax < q_hmax)
                 & ((c_imax - q_imax) <= max_gap) & (q_amax >= min_depth))
    idx, cols = low.index, low.columns
    return {"bull": pd.DataFrame(bull, index=idx, columns=cols), "bear": pd.DataFrame(bear, index=idx, columns=cols),
            "wave_low": pd.DataFrame(wave_low, index=idx, columns=cols),
            "forming_bull": pd.Series(forming_b, index=cols), "forming_bear": pd.Series(forming_s, index=cols)}


def mc_states(mv: pd.DataFrame, mvs: pd.DataFrame) -> pd.DataFrame:
    """MACD-V lifecycle code per day (index into MC_STATES; -1 = not enough data)."""
    above = mv > mvs
    ranging = (mv.abs() < 50).astype(float).rolling(20, min_periods=20).sum() >= 20
    conds = [ranging, mv < -150, (mv > 150) & above, (mv > 50) & above, (mv >= -150) & above,
             (mv > -50) & ~above, (mv >= -150) & ~above]
    codes = [0, 6, 3, 2, 1, 4, 5]
    out = np.select([cd.to_numpy() for cd in conds], codes, default=-1)
    out = np.where(mv.notna().to_numpy() & mvs.notna().to_numpy(), out, -1)
    return pd.DataFrame(out, index=mv.index, columns=mv.columns)


def _adx_wilder(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, n: int = 14) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Wilder ADX, +DI and -DI for every name at once (same arithmetic as the LBR desk)."""
    have = h.notna()
    up, dn = h.diff(), -l.diff()
    pdm = pd.DataFrame(np.where((up > dn) & (up > 0), up, 0.0), index=c.index, columns=c.columns).where(have)
    mdm = pd.DataFrame(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index, columns=c.columns).where(have)
    pc = c.shift(1)
    tr = np.fmax(np.fmax((h - l).to_numpy(float), (h - pc).abs().to_numpy(float)), (l - pc).abs().to_numpy(float))
    tr = pd.DataFrame(tr, index=c.index, columns=c.columns).where(have)
    wil = lambda s: s.ewm(alpha=1.0 / n, adjust=False).mean()
    atr = wil(tr).replace(0, np.nan)
    pdi, mdi = 100 * wil(pdm) / atr, 100 * wil(mdm) / atr
    adx = wil(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan))
    return adx, pdi, mdi


def _sh(a: np.ndarray, k: int) -> np.ndarray:
    """Rows shifted down by k (row t holds row t-k), NaN-filled."""
    if k == 0:
        return a
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def mc_zero_reversals(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, macd: pd.DataFrame, sig: pd.DataFrame,
                      mv: pd.DataFrame, w_macd: pd.DataFrame, look: int = FB_LOOK, stretch: float = FB_STRETCH,
                      bands: Optional[Dict[str, Tuple[float, float]]] = None, adx_max: float = FB_ADX) -> Dict[str, Any]:
    """Joe Rabil's MACD zero-line reversals, as of each day for every name.
    The run: MACD's highest point in the last `look` sessions, at least 4 sessions back, with MACD-V >= `stretch` there.
    The pullback: MACD falls from that peak; yesterday was its lowest point since the peak and today MACD ticks up.
    The trough as a share of the peak sorts it: fly-by (stays above zero, within 35% of the peak), kiss and go (back to
    zero), slight overrun (MACD line a little under zero, signal line still above). Weekly MACD must be above zero."""
    bands = bands or FB_BANDS
    M_, V_ = macd.to_numpy(float), mv.to_numpy(float)
    L_ = l.to_numpy(float)
    adx = _adx_wilder(h, l, c)[0].to_numpy(float)
    trough = _sh(M_, 1)
    pk, pk_v = np.full_like(M_, -np.inf), np.full_like(M_, np.nan)
    pk_age = np.zeros(M_.shape, dtype=np.int16)
    n_fin = np.zeros(M_.shape, dtype=np.int16)
    for k in range(1, look + 1):                          # the run's peak, lags 1..look (ties keep the older one)
        mk = _sh(M_, k)
        n_fin += np.isfinite(mk)
        upd = np.isfinite(mk) & (mk >= pk)
        pk, pk_v, pk_age = np.where(upd, mk, pk), np.where(upd, _sh(V_, k), pk_v), np.where(upd, k, pk_age)
    n_, k_ = M_.shape                                     # the peak must be a swing high, not the window's edge on a slide
    r_ = np.arange(n_)[:, None] - pk_age.astype(np.int64) - 1
    pre = M_[np.clip(r_, 0, n_ - 1), np.arange(k_)[None, :]]
    peak_ok = (r_ >= 0) & np.isfinite(pre) & (pre <= pk)
    low_ok = np.ones(M_.shape, bool)
    adx_min = adx.copy()
    H_ = h.to_numpy(float)
    hh, hh_age = H_.copy(), np.zeros(M_.shape, dtype=np.int16)
    for k in range(1, look + 1):                          # yesterday must be the MACD low since the peak; ADX low; price high
        inside = k <= pk_age
        mk = _sh(M_, k)
        low_ok &= ~(inside & (k >= 2) & np.isfinite(mk) & (mk < trough))
        adx_min = np.where(inside, np.fmin(adx_min, _sh(adx, k)), adx_min)
        hk = _sh(H_, k)
        up_ = inside & np.isfinite(hk) & ~(hk <= hh)      # strictly higher (or today's high missing): ties keep the recent one
        hh, hh_age = np.where(up_, hk, hh), np.where(up_, k, hh_age)
    pull_low = L_.copy()                                  # stop: the pullback's low, counted from the price high after the MACD peak
    for k in range(1, look + 1):
        pull_low = np.where(k <= hh_age, np.fmin(pull_low, _sh(L_, k)), pull_low)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = trough / pk
    turn = (M_ > trough) & (trough <= _sh(M_, 2))
    w_up = (w_macd > 0).to_numpy()
    base = (turn & low_ok & peak_ok & (n_fin == look) & (pk_age >= 4) & np.isfinite(pk) & (pk > 0) & (pk_v >= stretch) & np.isfinite(ratio) & w_up)
    sig_t = _sh(sig.to_numpy(float), 1)
    lo, hi = bands["flyby"]
    fly = base & (ratio > lo) & (ratio <= hi)
    lo, hi = bands["kiss"]
    kiss = base & (ratio >= lo) & (ratio <= hi)
    lo, hi = bands["overrun"]
    over = base & (ratio >= lo) & (ratio < hi) & (sig_t > 0)
    fly_adx = fly & (adx_min <= adx_max)
    df = lambda a: pd.DataFrame(a, index=c.index, columns=c.columns)
    return {"flyby": df(fly), "flyby_adx": df(fly_adx), "kiss": df(kiss), "overrun": df(over),
            "pull_low": df(pull_low).astype("float32"),
            "zlr_ratio": df(np.where(base, ratio, np.nan)).astype("float32"),
            "adx_min": df(np.where(base, adx_min, np.nan)).astype("float32")}


def mc_panels(P: Dict[str, pd.DataFrame], setting: str = "12/26/9") -> Dict[str, Any]:
    fast, slow, nsig, kind = MC_SETTINGS.get(setting, MC_SETTINGS["12/26/9"])
    o, h, l, c = (P[k].iloc[-MC_MAX_ROWS:].astype(float) for k in ("open", "high", "low", "close"))
    macd = _mc_ma(c, fast, kind) - _mc_ma(c, slow, kind)
    sig = _mc_ma(macd, nsig, kind)
    hist = macd - sig
    atr = _mc_atr(h, l, c, slow)
    mv = macd / atr.replace(0, np.nan) * 100
    mvs = mv.ewm(span=nsig, adjust=False, min_periods=nsig).mean() if kind == "ema" else mv.rolling(nsig, min_periods=nsig).mean()
    ppo = macd / _mc_ma(c, slow, kind) * 100
    state = mc_states(mv, mvs)
    e13, e26 = c.ewm(span=13, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    s50, s200 = c.rolling(50, min_periods=50).mean(), c.rolling(200, min_periods=200).mean()
    h1, h2 = hist.shift(1), hist.shift(2)
    hist_up, hist_dn = hist > h1, hist < h1
    imp = pd.DataFrame(np.where((e13 > e13.shift(1)) & hist_up, 1, np.where((e13 < e13.shift(1)) & hist_dn, -1, 0)),
                       index=c.index, columns=c.columns).where(hist.notna() & h1.notna())
    W = mc_week_live(c, h, l)
    D = mc_divergences(l, h, hist, atr)
    bull_x = (hist > 0) & (h1 <= 0)
    bear_x = (hist < 0) & (h1 >= 0)
    zero_up = (macd > 0) & (macd.shift(1) <= 0)
    hook = (hist < 0) & (hist > h1) & (h1 <= h2)
    w_up = W["macd"] > 0
    w_imp = W["imp"]
    S = {
        "pullback": hook & (mv > -50) & w_up & (w_imp != -1) & w_imp.notna() & (c > s50),
        "zero": zero_up & (c > s200) & W["hist_up"],
        "cross": bull_x & (macd > 0) & w_up & (mv < 150),
        "rally": (mv > 50) & (mv.shift(1) <= 50) & (mv > mvs) & (mv <= 150) & w_up,
        "impulse": (imp.notna() & (imp != -1) & (imp.shift(1) == -1) & (w_imp == 1) & (l.rolling(3).min() <= e13) & (c >= 0.97 * e26)),
        "bulldiv": D["bull"],
    }
    Z = mc_zero_reversals(h, l, c, macd, sig, mv, W["macd"])
    S.update({k_: Z[k_] for k_ in MC_ZLR})
    S = {k_: v.fillna(False).astype(bool) for k_, v in S.items()}
    f32 = lambda x: x.astype("float32")
    D["wave_low"] = f32(D["wave_low"])
    return {"setting": setting, "open": o, "high": h, "low": l, "close": c, "macd": macd, "sig": sig, "hist": hist,
            "mv": f32(mv), "mvs": f32(mvs), "ppo_last": ppo.iloc[-1], "state": state.astype("int8"), "imp": f32(imp),
            "e13": f32(e13), "e26": f32(e26), "s50": f32(s50), "W": W, "D": D, "S": S,
            "pull_low": Z["pull_low"], "zlr_ratio": Z["zlr_ratio"], "zlr_adx": Z["adx_min"],
            "bull_x": bull_x.fillna(False), "bear_x": bear_x.fillna(False), "zero_up": zero_up.fillna(False),
            "beardiv": D["bear"]}


def _mc_streak(x: pd.DataFrame, look: int = 30) -> pd.Series:
    """Signed run of the histogram's direction at the last bar: +3 = rising three sessions in a row."""
    d = np.sign(x.diff().iloc[-look:].to_numpy(float))
    out = np.zeros(d.shape[1])
    for j in range(d.shape[1]):
        col = d[::-1, j]
        if not len(col) or not np.isfinite(col[0]) or col[0] == 0:
            continue
        s = col[0]
        run = 0
        for v in col:
            if v == s:
                run += 1
            else:
                break
        out[j] = s * run
    return pd.Series(out, index=x.columns)


def _mc_plan(M: Dict[str, Any], tk: str, key: str, age: float) -> Tuple[float, float, str]:
    """Trigger (buy stop above the signal day's high), protective stop and whether it has already triggered."""
    if not np.isfinite(age):
        return np.nan, np.nan, ""
    i = len(M["close"]) - 1 - int(age)
    hi = float(M["high"][tk].iloc[i])
    low10 = float(M["low"][tk].iloc[max(0, i - 9):i + 1].min())
    kind = MC_STOP_KIND.get(key)
    stop = (float(M["D"]["wave_low"][tk].iloc[i]) if kind == "wave" else
            float(M["pull_low"][tk].iloc[i]) if kind == "pull" else low10)
    if not np.isfinite(stop) or stop >= hi:
        stop = low10
    after = M["high"][tk].iloc[i + 1:]
    trig = ""
    if len(after) and float(after.max()) > hi:
        trig = f"triggered {str(after.index[int(np.argmax(after.to_numpy() > hi))])[:10]}"
    return hi, stop, trig


def mc_snapshot(M: Dict[str, Any], recent: int = 5) -> pd.DataFrame:
    c = M["close"]
    cols = c.columns
    out = pd.DataFrame(index=cols)
    last = lambda x: x.iloc[-1]
    out["mc_macd"], out["mc_signal"], out["mc_hist"] = last(M["macd"]), last(M["sig"]), last(M["hist"])
    out["mc_ppo"], out["mc_macdv"] = M["ppo_last"], last(M["mv"]).astype(float)
    out["mc_macdv_sig"] = last(M["mvs"]).astype(float)
    out["mc_hist_v"] = out["mc_macdv"] - out["mc_macdv_sig"]
    code = last(M["state"]).astype(int)
    out["mc_state"] = [MC_STATES[k] if k >= 0 else "" for k in code]
    run = _mc_streak(M["hist"])
    out["mc_hist_run"] = run
    out["mc_hist_dir"] = np.where(run > 0, "rising", np.where(run < 0, "falling", "flat"))
    out["mc_zero"] = np.where(out["mc_macd"] > 0, "above", "below")
    imp = last(M["imp"])
    out["mc_imp"] = np.where(imp == 1, "green", np.where(imp == -1, "red", np.where(imp == 0, "blue", "")))
    W = M["W"]
    out["mc_w_macdv"] = last(W["macdv"]).astype(float)
    w_up, w_hist_up, w_imp = last(W["macd"]) > 0, last(W["hist_up"]).astype(bool), last(W["imp"])
    out["mc_w_imp"] = np.where(w_imp == 1, "green", np.where(w_imp == -1, "red", np.where(w_imp == 0, "blue", "")))
    out["mc_tide"] = np.where(last(W["macd"]).isna(), "", np.where(w_up & w_hist_up, "UP",
                              np.where(~w_up & ~w_hist_up, "DOWN", "MIXED")))
    out["mc_ext"] = out["mc_macdv"] > 150
    for k_, sig in list(M["S"].items()) + [("bullx", M["bull_x"]), ("zerox", M["zero_up"]), ("beardiv", M["beardiv"]),
                                           ("bearx", M["bear_x"])]:
        out[f"mc_{k_}_age"] = _age(sig)
    mm = M["macd"].iloc[-FB_LOOK:].to_numpy(float)
    if len(mm) >= 6:                                     # fly-by watchlist: MACD falling toward zero after a stretched run
        pos = np.where(np.isfinite(mm), mm, -np.inf).argmax(axis=0)
        jj = np.arange(mm.shape[1])
        pk, pk_v = mm[pos, jj], M["mv"].iloc[-FB_LOOK:].to_numpy(float)[pos, jj]
        now, prev = mm[-1], mm[-2]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = now / pk
        out["mc_zlr_forming"] = ((now < prev) & (pk > 0) & (pk_v >= FB_STRETCH) & (ratio >= -0.05) & (ratio <= 0.5)
                                 & (len(mm) - 1 - pos >= 3) & (last(W["macd"]).to_numpy(float) > 0))
    else:
        out["mc_zlr_forming"] = False
    out["mc_div_forming"] = M["D"]["forming_bull"].reindex(cols).fillna(False).astype(bool)
    out["mc_bdiv_forming"] = M["D"]["forming_bear"].reindex(cols).fillna(False).astype(bool)
    ages = out[[f"mc_{k_}_age" for k_ in MC_SETUPS]].to_numpy(float)
    ages = np.where(ages <= recent, ages, np.nan)
    best = np.full(len(out), "", dtype=object)
    best_age = np.full(len(out), np.nan)
    keys = list(MC_SETUPS)
    for j in range(len(out)):
        row = ages[j]
        if np.isfinite(row).any():
            kk = int(np.nanargmin(row))         # freshest; ties go to the earlier key in MC_SETUPS
            best[j], best_age[j] = keys[kk], row[kk]
    out["mc_setup_key"] = best
    out["mc_setup"] = [MC_SETUPS.get(k_, "") for k_ in best]
    out["mc_setup_age"] = best_age
    trig, stop, done = [], [], []
    for tk, k_, a_ in zip(out.index, best, best_age):
        t_, s_, d_ = _mc_plan(M, tk, k_, a_) if k_ else (np.nan, np.nan, "")
        trig.append(t_), stop.append(s_), done.append(d_)
    out["mc_trigger"], out["mc_stop"], out["mc_triggered"] = trig, stop, done
    out["mc_risk_pct"] = (out["mc_trigger"] - out["mc_stop"]) / out["mc_trigger"] * 100
    return out


def mc_block(ab: Dict[str, Any], setting: str) -> Dict[str, Any]:
    P = ab["P"]
    key = ("mc_block", tuple(P["close"].columns), str(ab["asof"]), setting)

    def run():
        M = mc_panels(P, setting)
        return {"M": M, "snap": mc_snapshot(M)}
    return memo(key, run, capacity=300)


def mc_posture(clim: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Posture and entry mode from the War Room files (as the Grader reads them), else the lab's climate suggestion."""
    out = {"posture": None, "mode": "", "src": ""}
    try:
        d = Path((st.session_state.get("gr_vals") or {}).get("wrdir") or GR_WARROOM_DIR)
        m, _ = gr_warroom(d)
        if m.get("posture"):
            return {"posture": str(m["posture"]), "mode": str(m.get("entry_mode") or ""), "src": "War Room"}
    except Exception:
        pass
    try:
        p, why = gr_posture_from_climate(clim)
        if p:
            out.update(posture=p, src="climate (suggested)")
    except Exception:
        pass
    return out


def mc_favored(post: Dict[str, Any]) -> Tuple[List[str], str]:
    p = post.get("posture")
    if not p or p not in MC_REGIME:
        return list(MC_SETUPS), "No posture available: every setup is shown. Add the War Room files for a regime read."
    keys, why = MC_REGIME[p]
    mode = post.get("mode") or ""
    if mode in MC_MODE:
        mk, mwhy = MC_MODE[mode]
        keys = [k_ for k_ in keys if k_ in mk]
        why = f"{why} {mwhy}"
    return keys, why


# ── Screener UI ─────────────────────────────────────────────────────────────

MC_DEFAULTS = {"sc_mc_setup": "off", "sc_mc_recent": 3, "sc_mc_set": "12/26/9", "sc_mc_tide": "any", "sc_mc_state": [],
               "sc_mc_imp": [], "sc_mc_zero": "any", "sc_mc_hist": "any", "sc_mc_noext": False, "sc_mc_nobd": False,
               "sc_mc_divf": False}
MC_PRESETS = {
    "MACD: pullback hook in a Stage 2 leader": {"sc_mc_setup": "pullback", "sc_mc_recent": 2, "sc_mc_tide": "not down",
                                                "sc_mc_nobd": True, "sc_no200": True, "sc_peer": 70},
    "MACD: zero-line cross (new uptrend)": {"sc_mc_setup": "zero", "sc_mc_recent": 3, "sc_no200": True, "sc_peer": 50},
    "MACD: rallying thrust": {"sc_mc_setup": "rally", "sc_mc_recent": 2, "sc_mc_noext": True, "sc_peer": 70},
    "MACD: Elder value buy": {"sc_mc_setup": "impulse", "sc_mc_recent": 3, "sc_mc_nobd": True},
    "MACD: bullish divergence watchlist": {"sc_mc_setup": "bulldiv", "sc_mc_recent": 5},
    "MACD: fly-by / zero-line reversal (Rabil)": {"sc_mc_setup": "zlr", "sc_mc_recent": 3, "sc_mc_nobd": True,
                                                  "sc_mc_tide": "not down", "sc_peer": 50},
    "MACD: what today's regime favors": {"sc_mc_setup": "regime", "sc_mc_recent": 3, "sc_mc_noext": True,
                                         "sc_mc_nobd": True},
}


SCREEN_PRESETS.update(MC_PRESETS)
SCREEN_DEFAULTS.update(MC_DEFAULTS)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
#  SETUP LEDGER  (Stocks > Setup ledger)
#  Every long MACD, TraderLion, RS 8-week, LBR, Trend and Gap setup in the loaded history, each traded with a stop,
#  a target and an optional time limit, off, one for all, or per family (the triple barrier: López de Prado 2018,
#  ch. 3, with the vertical barrier optional), then scored the honest way:
#    - results in R after costs, with each setup's own stop (10-day low fallback; clamped to 0.5-3 ATR)
#    - edge = the setup's forward return minus the same-date average of every uptrend name (does the setup
#      add anything beyond "an uptrend stock on that day"?), so a bull market can't flatter it
#    - one observation per signal date (names that fire together share the market), Newey-West t with lags
#      equal to the edge window (and, for E[R], at least the 75th-percentile hold), because trades overlap
#    - Benjamini-Hochberg false-discovery control across every setup x split tested in the run
#    - PROVEN needs t >= 3 (Harvey, Liu & Zhu 2016 hurdle for a mined factor), q <= 0.10, a holdout period
#      that agrees in sign, and a positive E[R] after costs
#    - tail share: how much of the net R came from the best 5% of trades
#  Universe: your list (today's names: survivorship and selection bias lift every row), or the whole market
#  from Massive grouped daily bars with delisted names kept (survivorship-free). Compare the two side by side.
#  Entry: next open, or a buy stop above the signal-day high (filled at the open on a gap). Inside one daily
#  bar the order of high and low is unknown, so a bar that touches both barriers counts as a stop, a gap
#  through a barrier fills at the open, and on an intraday buy-stop fill the stop counts only if the close
#  is at or below it (the low may have come before the fill).
# ═══════════════════════════════════════════════════════════════════════════

# Anchored VWAP settings (the VWAP family; the functions are in the ANCHORED VWAP block after zg_signals)
AW_HI_LB, AW_LO_LB = 252, 63           # the high: a 52-week high; the low: a 63-day low
AW_EV_GAP, AW_EV_VOL, AW_EV_LB = 0.04, 2.5, 63
AW_MIN_AGE = 10                         # sessions an anchor needs before a test of its line means anything
AW_RECLAIM_AGE = 20                     # the line from the high must be this old before a reclaim counts
AW_TOUCH = 0.25                         # a test: the low within 0.25 ATR of the line (or through it), close back over
AW_HOLD_CLV = 0.5                       # ... and the close in the top half of the day's range
AW_HOLD_MAX = 1.5                       # ... and no more than 1.5 ATR over the line (else the stop is too far away)
AW_PINCH = 1.0                          # the pinch: the lines from the high and the low within 1 ATR of each other
AW_STOP_ATR = 0.5                       # the stop: the tested line less half an ATR
AW_OFF_HI = -0.25                       # pullbacks: within 25% of the 52-week high
AW_RECENT = 5                           # the snapshot's freshest setup: within 5 sessions
AW_STATES = ["BELOW BOTH", "BETWEEN", "ABOVE BOTH"]   # code 0, 1, 2: the close vs the lines from the high and the low
AW_SETUPS = {"reclaim": "Reclaim of the AVWAP from the 52-week high",
             "pull_lo": "Pullback holding the AVWAP from the swing low",
             "pull_ev": "Pullback holding the AVWAP from a gap-up day",
             "pinch": "AVWAP pinch: first close over the lines from the high and the low"}
AW_SCREEN_COLS = ["vw_state", "vw_setup", "vw_setup_key", "vw_setup_age", "vw_failed", "vw_pos_hi", "vw_pos_lo", "vw_pos_ev", "vw_age_hi",
                  "vw_age_lo", "vw_age_ev", "vw_trigger", "vw_stop", "vw_risk_pct", "vw_triggered", "vw_pinch_w", "vw_ev"]
AW_STOP_OF = {"reclaim": "avh", "pull_lo": "avl", "pull_ev": "ave", "pinch": "avp", "cross_raw": "avh"}
AW_STOP_TXT = {"avh": "the AVWAP from the high less 0.5 ATR", "avl": "the AVWAP from the low less 0.5 ATR",
               "ave": "the AVWAP from the gap day less 0.5 ATR", "avp": "the lower of the two pinched lines less 0.5 ATR"}


LG_FAMILIES = ["MACD", "TraderLion", "RS 8-week", "VWAP", "LBR", "Trend", "Gap", "EP", "Pullback", "Zanger"]
LG_SETUPS: Dict[str, Tuple[str, str, str]] = {          # id: (family, label, stop kind)
    "macd:pullback": ("MACD", "Pullback hook", "wave"),
    "macd:zero": ("MACD", "Zero-line cross", "low10"),
    "macd:cross": ("MACD", "Bull cross above zero", "low10"),
    "macd:rally": ("MACD", "Rallying thrust", "low10"),
    "macd:impulse": ("MACD", "Impulse value buy", "low10"),
    "macd:bulldiv": ("MACD", "Bullish divergence", "wave"),
    "macd:flyby_adx": ("MACD", "Fly-by + ADX reset (Rabil)", "pull"),
    "macd:flyby": ("MACD", "Fly-by: zero-line reversal above zero (Rabil)", "pull"),
    "macd:kiss": ("MACD", "Kiss and go at the zero line (Rabil)", "pull"),
    "macd:overrun": ("MACD", "Slight overrun under zero (Rabil)", "pull"),
    "macd:bullx_raw": ("MACD", "Bull cross, no filters (reference)", "low10"),
    "macd:zerox_raw": ("MACD", "Zero-line cross, no filters (reference)", "low10"),
    "tl:full": ("TraderLion", "LaunchPad: full pad", "pad"),
    "tl:short": ("TraderLion", "LaunchPad: short pad", "pad"),
    "tl:deepvue": ("TraderLion", "LaunchPad: Deepvue 1-3% rule", "pad"),
    "tl:power3": ("TraderLion", "Power of 3", "day"),
    "rs8:pocket": ("RS 8-week", "8-week pocket with an RS new high", "e8w"),
    "rs8:box": ("RS 8-week", "Box trader trigger (near 10/20/50)", "low2"),
    "rs8:rsnh_brk": ("RS 8-week", "RS new high on a price breakout", "low10"),
    "lbr:holy_grail": ("LBR", "Holy Grail (long)", "low2"),
    "lbr:turtle_soup": ("LBR", "Turtle Soup (long)", "day"),
    "lbr:eighty_twenty": ("LBR", "80-20 (long)", "day"),
    "lbr:sma5_flip": ("LBR", "5-SMA flip up", "low2"),
    "lbr:taylor": ("LBR", "Taylor buy day", "low2"),
    "lbr:wizard_rhythm": ("LBR", "Wizard rhythm dip buy", "low2"),
    "trend:dc20": ("Trend", "20-day breakout (Turtle System 1 entry, Dennis)", "n2"),
    "trend:dc55": ("Trend", "55-day breakout (Turtle System 2 entry, Dennis)", "n2"),
    "trend:ema_x": ("Trend", "EMA 20 / 200 cross up (Seykota-style entry)", "atr3"),
    "gap:hi_any": ("Gap", "Gap up 1%+ above yesterday's high (#20), any close", "day"),
    "gap:hi_strong": ("Gap", "Gap above yesterday's high, strong close (#101 >= 0.5)", "day"),
    "gap:hi_faded": ("Gap", "Gap above yesterday's high, closed below its open (#101 < 0)", "day"),
    "gap:in_any": ("Gap", "Gap up 1%+ inside yesterday's range (#20), any close", "day"),
    "gap:in_strong": ("Gap", "Gap up inside yesterday's range, strong close (#101 >= 0.5)", "day"),
    "gap:in_faded": ("Gap", "Gap up inside yesterday's range, closed below its open (#101 < 0)", "day"),
    "ep:9m": ("EP", "EP 9 million (Stockbee): 9M+ shares on 3x+ usual volume, up day", "day"),
    "ep:9m_dcr": ("EP", "EP 9 million, strong close (top 30% of the day's range)", "day"),
    "pb:ibs": ("Pullback", "Closed in the bottom 20% of its range (IBS < 0.2), in an uptrend", "n2"),
    "pb:rsi2": ("Pullback", "RSI(2) under 10, in an uptrend (Connors)", "n2"),
    "pb:down3": ("Pullback", "Three lower closes in a row, in an uptrend", "n2"),
    "pb:low5": ("Pullback", "Close at a 5-day low, in an uptrend", "n2"),
    "zg:vol": ("Zanger", "Base breakout on 1.5x+ the 30-day volume, within 5% of the line (Zanger)", "zgb"),
    "zg:quiet": ("Zanger", "The same base breakout on under 1.5x volume (the control)", "zgb"),
    "vw:reclaim": ("VWAP", "Reclaim of the AVWAP from the 52-week high (Shannon)", "avh"),
    "vw:pull_lo": ("VWAP", "Pullback holding the AVWAP from the swing low, in an uptrend (Shannon)", "avl"),
    "vw:pull_ev": ("VWAP", "Pullback holding the AVWAP from a gap-up day (Shannon)", "ave"),
    "vw:pinch": ("VWAP", "AVWAP pinch: first close over the converged lines from the high and the low (Shannon)", "avp"),
    "vw:cross_raw": ("VWAP", "Close over the AVWAP from the high, no filters (reference)", "avh"),
    "base:uptrend": ("Baseline", "Any uptrend name, any day (baseline)", "low10"),
}
# Zanger family (Dan Zanger's published rules): buy as the stock breaks out of a well-formed base with volume rising
# over recent levels, don't chase more than 5% past the line, sell fast if it falls back into the base, hold the strong
# ones. The base here is a testable stand-in for his trend lines: the prior ZG_BASE sessions, no deeper than ZG_DEPTH
# from high to low, within 15% of the 52-week high, in a name over its rising 50-day. The line is the base's high.
# zg:quiet is the same breakout without the volume, so the ledger shows what the volume adds on your list.
ZG_BASE, ZG_DEPTH, ZG_VOL, ZG_CHASE = 15, 0.15, 1.5, 0.05
# Pullback family (Quantified Strategies' short-term oversold readings, Connors' RSI(2)): a washout inside a trend, the
# uptrend being a close over the 200-day and over a rising 50-day. Index tests on their site: a 5-day low +0.45% a
# trade (393 trades, S&P 500), three down days +0.13-0.35% at 60-65% wins. Exits are quick by default (a 2R target and
# a 5-session limit); the stop is close less 2N.
LG_IBS_LO, LG_RSI2_LO = 0.2, 10.0
LG_GAP_MIN = 0.01        # Gap family: open at least 1% over the prior close
LG_GAP_FLAT = 0.005      # gap-zone feature: an open within 0.5% of the prior close counts as no gap
LG_GAPZONE_LABELS = ["gapped above yesterday's high", "gapped up inside the range", "no gap (within 0.5%)",
                     "gapped down inside the range", "gapped below yesterday's low"]
LG_CYCLE = ["Bull", "Correction", "Bear", "Rebound"]
LG_VERDICT_COLOR = {"PROVEN": C_GREEN, "PROMISING": C_ACCENT, "NOISE": C_MUTED, "NEGATIVE": C_RED, "THIN": "#4a4a5a",
                    "BASELINE": C_BLUE}
LG_OUTCOME = {0: "target", 1: "stop", 2: "time", 3: "trailing exit", 4: "open (marked at the last close)",
              5: "cut: not working", 6: "exit signal"}
LG_STATUS = {0: "traded", 1: "no fill", 2: "opened below stop", 3: "not enough future bars", 4: "bad data"}
LG_CLIM_COLS = ["z_equity", "z_size", "z_growth", "z_credit", "z_rates", "z_vol", "z_mom", "turb_pct"]
LG_CONFLUENCE_SKIP = {"base:uptrend", "macd:bullx_raw", "macd:zerox_raw", "macd:flyby_adx", "ep:9m_dcr", "vw:cross_raw"}
LG_FILE = HERE / "data" / "setup_ledger.parquet"
LG_VERDICT_FILE = HERE / "data" / "setup_ledger_verdicts.json"
LG_WARMUP = 260
LG_CHUNK = 350
LG_TL_SEED = {"MACD": 10, "TraderLion": 0, "RS 8-week": 0, "LBR": 10, "Trend": 0, "Gap": 0, "EP": 5,
              "Pullback": 5, "Zanger": 0, "VWAP": 0, "Baseline": 10}   # 0 = none; EP: Stockbee takes most of an EP in 3-5 days
LG_EXIT_SEED = {"MACD": "target", "TraderLion": "trail", "RS 8-week": "trail", "LBR": "target", "Trend": "trail",
                "Gap": "trail", "EP": "trail", "Pullback": "target", "Zanger": "trail", "VWAP": "trail", "Baseline": "target"}
LG_DEFAULTS = {"lg_fams": list(LG_FAMILIES), "lg_mset": "12/26/9", "lg_mode": "next_open", "lg_win": 1, "lg_tgt": 2.0,
               "lg_h": 10, "lg_cost": 10.0, "lg_cost_mode": "flat", "lg_spread_m": "ar", "lg_dsr_extra": 0, "lg_cd": 10, "lg_cap": 3.0, "lg_uni": "list", "lg_px": 10.0, "lg_dv": 10.0,
               "lg_nsess": 1000, "lg_hold": 0.4, "lg_split": "none", "lg_base_step": 5,
               "lg_tl_mode": "off", "lg_tl": 10, "lg_exit_mode": "family", "lg_trail": "chandelier", "lg_trail_k": 3.0,
               "lg_trail_ma": 21, "lg_open": True}


def lg_time_limits(prm: Dict[str, Any]) -> Dict[str, int]:
    """Time limit per family in sessions (0 = none). Settings saved before the time limit became optional (no
    'tl_mode') keep the old rule: the edge window doubles as the time limit for every setup."""
    fams = list(LG_TL_SEED)
    mode = prm.get("tl_mode")
    if mode is None:
        return {f: int(prm["horizon"]) for f in fams}
    if mode == "off":
        return {f: 0 for f in fams}
    if mode == "all":
        return {f: int(prm.get("tl", prm["horizon"])) for f in fams}
    per = dict(prm.get("tl_fam") or ())
    return {f: int(per.get(f, LG_TL_SEED[f])) for f in fams}


def lg_exit_rules(prm: Dict[str, Any]) -> Dict[str, str]:
    """'target' or 'trail' per family. Settings saved before exits became a choice keep the fixed R target."""
    mode = prm.get("exit_mode")
    if mode in (None, "target"):
        return {f: "target" for f in LG_EXIT_SEED}
    if mode == "trail":
        return {f: "trail" for f in LG_EXIT_SEED}
    per = dict(prm.get("exit_fam") or ())
    return {f: str(per.get(f, LG_EXIT_SEED[f])) for f in LG_EXIT_SEED}


def lg_first(sig: pd.DataFrame, cooldown: int) -> pd.DataFrame:
    """First day of a signal, then no new event for the same name until `cooldown` sessions pass without one."""
    s = sig.fillna(False).astype(bool)
    first = s & ~s.shift(1, fill_value=False)
    if cooldown > 1:
        prior = first.astype(np.int8).rolling(cooldown, min_periods=1).sum().shift(1).fillna(0)
        first = first & (prior == 0)
    return first


def lg_rs8_signals(c: pd.DataFrame, h: pd.DataFrame, spy: pd.Series, near_band: float = 4.5,
                   pocket: Tuple[float, float] = (-3.0, 6.0)) -> Dict[str, pd.DataFrame]:
    """The RS 8-week tab's setups as of every day (no look-ahead: the forming week uses that day's close),
    matching rs8_one on the last day."""
    idx = c.index
    sp = spy.reindex(idx).ffill()
    rs = c.div(sp, axis=0)
    nh252 = rs >= rs.rolling(252, min_periods=200).max() * 0.99999
    wid = idx.to_period("W-FRI")

    def asof(x):
        return x.reindex(wid).set_axis(idx)

    rs_w = rs.groupby(wid).last()
    nh_forming = rs >= asof(rs_w.shift(1).rolling(52, min_periods=52).max())
    wk_nh = (rs_w >= rs_w.rolling(53, min_periods=53).max()).astype(float)
    nh_prevwk = (asof(wk_nh.shift(1)) == 1.0) & (idx.weekday != 4)[:, None]   # on a Friday the week itself is complete
    wk_c = c.groupby(wid).last()
    prev_e8 = asof(wk_c.ewm(span=8, adjust=False).mean().shift(1))
    a = 2.0 / 9.0
    e8 = a * c + (1 - a) * prev_e8
    ext8 = (c / e8 - 1) * 100
    in_pocket = (ext8 >= pocket[0]) & (ext8 <= pocket[1]) & (e8 > prev_e8)
    s10, s20, s50 = (c.rolling(n, min_periods=n).mean() for n in (10, 20, 50))
    dist = np.minimum(np.minimum(((c / s10 - 1) * 100).abs().to_numpy(float), ((c / s20 - 1) * 100).abs().to_numpy(float)),
                      ((c / s50 - 1) * 100).abs().to_numpy(float))
    near = pd.DataFrame(dist <= near_band, index=idx, columns=c.columns)
    trig = (c > h.shift(1)) | (c > c.shift(1))
    price_nh = c >= c.rolling(252, min_periods=252).max() * 0.99999
    return {"rs8:pocket": in_pocket & (nh252 | nh_forming | nh_prevwk), "rs8:box": near & (s10 > s20) & trig,
            "rs8:rsnh_brk": nh252 & price_nh, "_e8": e8}


def _lg_age_extreme(x: pd.DataFrame, n: int, lag0: int, want_max: bool) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Over the window x.shift(lag0) .. x.shift(lag0+n-1): the extreme and how many sessions ago it was
    (ties go to the oldest, like np.argmax on the window). NaN unless the window is full."""
    best = x.shift(lag0)
    age = pd.DataFrame(np.where(best.notna(), float(lag0), np.nan), index=x.index, columns=x.columns)
    for k in range(lag0 + 1, lag0 + n):
        xk = x.shift(k)
        upd = (xk >= best) if want_max else (xk <= best)
        best = best.where(~upd, xk)
        age = age.where(~upd, float(k))
    full = x.shift(lag0).rolling(n, min_periods=n).count() == n
    return best.where(full), age.where(full)


def lg_lbr_signals(o: pd.DataFrame, h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Long side of the LBR desk's setups for every name at once (same rules as lbr_frame / lbr_events)."""
    have = h.notna()
    up, dn = h.diff(), -l.diff()
    pdm = pd.DataFrame(np.where((up > dn) & (up > 0), up, 0.0), index=c.index, columns=c.columns).where(have)
    mdm = pd.DataFrame(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index, columns=c.columns).where(have)
    pc = c.shift(1)
    tr = np.fmax(np.fmax((h - l).to_numpy(float), (h - pc).abs().to_numpy(float)), (l - pc).abs().to_numpy(float))
    tr = pd.DataFrame(tr, index=c.index, columns=c.columns).where(have)
    wil = lambda s: s.ewm(alpha=1.0 / 14, adjust=False).mean()
    atr = wil(tr)
    pdi = 100 * wil(pdm) / atr.replace(0, np.nan)
    mdi = 100 * wil(mdm) / atr.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = wil(dx)
    adx_up = adx > adx.shift()
    ema20 = c.ewm(span=20, adjust=False).mean()
    touch = ((l <= ema20) & (ema20 <= h)) | ((c - ema20).abs() <= 0.25 * atr)
    trend_up = (adx >= 30) & adx_up & (pdi > mdi) & (c > ema20)
    l20, l20_age = _lg_age_extreme(l, 20, 1, want_max=False)
    rng = (h - l).replace(0, np.nan)
    body, clv = (c - o).abs() / rng * 100, (c - l) / rng
    sma5 = c.rolling(5).mean()
    strong_up = (adx >= 32) & adx_up & (c > ema20)
    # confirmed fractal swings (wing 2): a swing at j is known at j+2
    sh = (h == h.rolling(5, center=True).max()) & (h > h.shift(1)) & (h > h.shift(-1))
    sl = (l == l.rolling(5, center=True).min()) & (l < l.shift(1)) & (l < l.shift(-1))
    pos = np.arange(len(c), dtype=float)[:, None]
    last_sh = pd.DataFrame(np.where(sh.to_numpy(), pos, np.nan), index=c.index, columns=c.columns).ffill().shift(2)
    last_sl = pd.DataFrame(np.where(sl.to_numpy(), pos, np.nan), index=c.index, columns=c.columns).ffill().shift(2)
    age_hi = pd.DataFrame(pos - last_sh.to_numpy(), index=c.index, columns=c.columns)
    age_lo = pd.DataFrame(pos - last_sl.to_numpy(), index=c.index, columns=c.columns)
    buy_age = pd.DataFrame(np.where(strong_up, age_hi.isin([1, 2]), age_hi.isin([2, 3])), index=c.index, columns=c.columns)
    taylor = buy_age & (age_hi <= age_lo.fillna(99))
    _, hi5 = _lg_age_extreme(h, 5, 0, want_max=True)
    c_at_hi = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
    for k in range(5):
        c_at_hi = c_at_hi.where(hi5 != k, c.shift(k))
    dip = hi5.isin([2, 3, 4]) & (c < c_at_hi)
    return {"lbr:holy_grail": trend_up & touch,
            "lbr:turtle_soup": (l < l20) & (c > l20) & (l20_age >= 4),
            "lbr:eighty_twenty": (body.shift() >= 80) & (clv.shift() <= 0.20) & (l < l.shift()) & (c > l.shift()),
            "lbr:sma5_flip": (c.shift() <= sma5.shift()) & (c > sma5),
            "lbr:taylor": taylor, "lbr:wizard_rhythm": dip}


def lg_label(O: np.ndarray, Hh: np.ndarray, L: np.ndarray, C: np.ndarray, ATR: np.ndarray, ii: np.ndarray,
             jj: np.ndarray, lvl: np.ndarray, mode: str = "next_open", win: int = 1, tgt_r: Any = 2.0,
             horizon: Any = 10, cap_atr: float = 3.0, floor_atr: float = 0.5, cost_bp: Any = 10.0,
             trail: Any = False, trail_kind: str = "chandelier", trail_k: float = 3.0, ma: Optional[np.ndarray] = None,
             mark_open: bool = False, trim_frac: Any = 0.0, trim_stop_r: float = 0.0, trail_from: str = "entry",
             ma_closes: int = 1, fail_n: int = 0, fail_r: float = 0.0, be_r: float = 0.0,
             runner_horizon: Any = 0, fail_once: bool = False,
             exit_sig: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Triple-barrier label for each event (row ii, column jj, protective stop level lvl), all events at once.
    Arrays are dates x names. Returns per-event status (LG_STATUS), entry/stop/target/exit, outcome
    (LG_OUTCOME), R multiple after round-trip costs, % return, MFE/MAE in R and sessions held.
    tgt_r, horizon and trail may be one value or one per event: a target of inf or 0 means none, a horizon of 0 means
    no time limit. A trailing stop only ratchets up from the initial stop, from the close of each bar for the next
    one: 'chandelier' = highest high since entry - trail_k x ATR, 'atr_close' = highest close - trail_k x ATR, 'ma' =
    exit at the close when it ends under `ma` (the moving average panel). With no time limit, a trade still open when
    the data ends is marked at the last close (outcome 'open') when mark_open, else left unresolved (status 3).
    Trim and trail (all off by default, which leaves every result above unchanged):
    * trim_frac (0-1, one value or one per event): reaching the target sells that share instead of the whole trade.
      The rest runs on with no target; its stop moves up to entry + trim_stop_r x R (0 = breakeven, nan = leave it)
      and its time limit becomes runner_horizon (0 = none), so winners are held longer.
    * trail_from='trim': the trailing stop or moving-average exit applies only to what is left after the trim.
    * ma_closes: closes in a row under the average before the average exit fires (TraderLion's two-close rule = 2).
    * fail_n, fail_r: a trade not yet trimmed that closes under entry + fail_r x R at session fail_n or later is cut
      at that close (outcome 'cut: not working'), so losers are held shorter. fail_once: check session fail_n only.
    * be_r: before the trim, a high of entry + be_r x R moves the stop to breakeven (0 = off).
    * exit_sig: a dates x names panel of exit-signal codes (0 = none; see sim_sig_panel). Where the trailing rule is
      live, a close on a signal day ends the trade at that close (outcome 'exit signal'); 'sig_code' says which.
    A raised stop applies from the next bar. R and the return blend the trimmed share (at the target, or the open if
    it gapped over) with the rest (at its exit)."""
    n = O.shape[0]
    m = len(ii)
    ii, jj = np.asarray(ii, np.int64), np.asarray(jj, np.int64)
    status = np.zeros(m, np.int8)
    e = np.full(m, -1, np.int64)
    entry = np.full(m, np.nan)
    full_bar = np.ones(m, bool)                       # the whole entry bar is in the trade
    post = np.zeros(m, bool)                          # bought before the first bar opened (close mode): its open can gap
    stop0 = np.asarray(lvl, float)
    atr = ATR[ii, jj].astype(float)
    if mode == "close":                               # bought at the signal day's close; the trade's first bar is the next
        d = ii + 1
        ok = d < n
        px = C[ii, jj].astype(float)
        good = ok & np.isfinite(px) & (px > 0)
        e = np.where(good, d, -1)
        entry = np.where(good, px, np.nan)
        post[:] = True
        status[~ok] = 3
        status[ok & ~good] = 4
    elif mode == "next_open":
        d = ii + 1
        ok = d < n
        px = O[np.minimum(d, n - 1), jj].astype(float)
        good = ok & np.isfinite(px) & (px > 0)
        e = np.where(good, d, -1)
        entry = np.where(good, px, np.nan)
        status[~ok] = 3
        status[ok & ~good] = 4
    else:
        trig = Hh[ii, jj].astype(float)
        alive = np.isfinite(trig)
        status[~alive] = 4
        full_bar[:] = False
        for w in range(1, int(win) + 1):
            d = ii + w
            ok = alive & (e < 0) & (d < n)
            dc = np.minimum(d, n - 1)
            oo, hh, cc = O[dc, jj].astype(float), Hh[dc, jj].astype(float), C[dc, jj].astype(float)
            fill = ok & np.isfinite(hh) & (hh >= trig)
            gap = np.isfinite(oo) & (oo >= trig)
            e = np.where(fill, d, e)
            entry = np.where(fill, np.where(gap, oo, trig), entry)
            full_bar = np.where(fill, gap, full_bar)
            alive = alive & ~(ok & ~fill & np.isfinite(cc) & (cc < stop0))   # closed under the stop: cancel the order
        unfilled = (e < 0) & (status == 0)
        status[unfilled & (ii + int(win) >= n)] = 3
        status[unfilled & (ii + int(win) < n)] = 1
    R = entry - stop0
    status[(status == 0) & (e >= 0) & np.isfinite(R) & (R <= 0)] = 2     # opened at or under the stop: no trade
    capR, floorR = cap_atr * atr, floor_atr * atr
    capped = (status == 0) & np.isfinite(capR) & (R > capR)
    R = np.where(capped, capR, R)
    R = np.where((R > 0) & np.isfinite(floorR) & (R < floorR), floorR, R)
    status[(status == 0) & ~(np.isfinite(R) & (R > 0))] = 4
    tg_r = np.broadcast_to(np.asarray(tgt_r, float), (m,)).astype(float)
    tg_r = np.where(np.isfinite(tg_r) & (tg_r > 0), tg_r, np.inf)        # 0 or inf = no target
    stop, tgt = entry - R, entry + tg_r * R
    stop_init, tgt0 = stop.copy(), tgt.copy()
    tf = np.broadcast_to(np.asarray(trim_frac, float), (m,)).astype(float)
    tf = np.clip(np.where(np.isfinite(tf), tf, 0.0), 0.0, 1.0)
    scale = (tf > 0) & (tf < 1)                                         # 1 = the whole trade at the target, as before
    trimmed, trim_px, trim_i = np.zeros(m, bool), np.full(m, np.nan), np.full(m, -1, np.int64)
    hz_run = np.broadcast_to(np.asarray(runner_horizon, float), (m,)).astype(float)
    hz_run = np.where(np.isfinite(hz_run) & (hz_run > 0), hz_run, np.inf)
    from_trim = str(trail_from) == "trim"
    under = np.zeros(m, np.int64)                                       # closes in a row under the average
    sig_code = np.zeros(m, np.int8)                                     # which exit signal ended the trade
    ma_need = max(1, int(ma_closes))
    tr_on = np.broadcast_to(np.asarray(trail, bool), (m,)).copy()
    hi_run = np.full(m, -np.inf)                                         # highest high (or close) since entry
    hz = np.broadcast_to(np.asarray(horizon, float), (m,)).astype(float)
    hz = np.where(np.isfinite(hz) & (hz > 0), hz, np.inf)                # 0 or less = no time limit
    status[(status == 0) & np.isfinite(hz) & (e + hz - 1 >= n)] = 3       # the full window isn't in the data yet
    live = status == 0
    exit_px, exit_i = np.full(m, np.nan), np.full(m, -1, np.int64)
    outcome = np.full(m, -1, np.int8)
    mfe, mae = np.full(m, -np.inf), np.full(m, np.inf)
    last_c, last_i = np.full(m, np.nan), np.full(m, -1, np.int64)
    open_ = live.copy()
    ran_out = np.zeros(m, bool)                       # no time limit and no exit before the data ends: unresolved
    ec = np.where(e >= 0, e, 0)
    k = 0
    while True:                                       # one bar at a time, only over the trades still open
        idx = np.flatnonzero(open_)
        if not len(idx):
            break
        d = ec[idx] + k
        past = d >= n
        if past.any():
            ran_out[idx[past]] = True
            open_[idx[past]] = False
            idx, d = idx[~past], d[~past]
            if not len(idx):
                break
        j_ = jj[idx]
        oo, hh, ll, cc = (A[d, j_].astype(float) for A in (O, Hh, L, C))
        st_, tg_ = stop[idx], tgt[idx]
        act = np.isfinite(cc) & np.isfinite(hh) & np.isfinite(ll)
        if k == 0:
            fb, ps = full_bar[idx], post[idx]
            lo_hit = np.where(fb | ps, ll <= st_, cc <= st_)
            g_dn = ps & np.isfinite(oo) & (oo <= st_)            # close mode: the first bar's open can gap either way
            g_up = ps & np.isfinite(oo) & (oo >= tg_)
            lo_ref = np.where(fb | ps, ll, np.fmin(entry[idx], cc))
        else:
            lo_hit = ll <= st_
            g_dn, g_up = np.isfinite(oo) & (oo <= st_), np.isfinite(oo) & (oo >= tg_)
            lo_ref = ll
        hi_hit = hh >= tg_
        mfe[idx] = np.where(act, np.fmax(mfe[idx], hh), mfe[idx])
        mae[idx] = np.where(act, np.fmin(mae[idx], lo_ref), mae[idx])
        x_gd = act & g_dn
        x_gu = act & ~g_dn & g_up
        x_st = act & ~g_dn & ~g_up & lo_hit                 # both barriers in one bar: assume the stop came first
        x_tg = act & ~g_dn & ~g_up & ~lo_hit & hi_hit
        sc_ = scale[idx]
        was_trim = trimmed[idx]
        gap_trim = x_gu & sc_                               # opened over the target: the trim fills at the open
        trim_now = (x_gu | x_tg) & sc_                      # sell the trim share; the rest keeps going
        x_gu, x_tg = x_gu & ~sc_, x_tg & ~sc_
        trailed = st_ > stop_init[idx] + 1e-12                              # the stop had already moved up
        trail_ok = tr_on[idx] & (was_trim | (not from_trim))                # the trailing rule is live on this bar
        x_ma = np.zeros(len(idx), bool)
        if trail_kind == "ma" and ma is not None:
            mv = ma[d, j_].astype(float)
            cnt = np.where(act & trail_ok & np.isfinite(mv) & (cc < mv), under[idx] + 1, 0)
            under[idx] = cnt
            x_ma = act & trail_ok & ~(x_gd | x_gu | x_st | x_tg | trim_now) & (cnt >= ma_need)
        x_sg = np.zeros(len(idx), bool)
        if exit_sig is not None:                            # a signal day (distribution, climax): out at the close
            sv = exit_sig[d, j_]
            x_sg = act & trail_ok & ~(x_gd | x_gu | x_st | x_tg | trim_now) & (sv > 0)
            x_ma = x_ma & ~x_sg
            sig_code[idx[x_sg]] = sv[x_sg]
        x_fail = np.zeros(len(idx), bool)
        if int(fail_n) > 0:                                 # not working by session fail_n: cut at the close
            on_day = (k + 1 == int(fail_n)) if fail_once else (k + 1 >= int(fail_n))
            x_fail = (act & ~(x_gd | x_gu | x_st | x_tg | x_ma | x_sg | trim_now) & ~was_trim & on_day
                      & (cc < entry[idx] + float(fail_r) * R[idx]))
        done = x_gd | x_gu | x_st | x_tg | x_ma | x_sg | x_fail
        px_ = np.where(x_gd | x_gu, oo, np.where(x_st, st_, np.where(x_tg, tg_, np.where(x_ma | x_sg | x_fail, cc, np.nan))))
        exit_px[idx[done]] = px_[done]
        exit_i[idx[done]] = d[done]
        oc_ = np.where(x_gd | x_st, np.where(trailed, 3, 1),
                       np.where(x_ma, 3, np.where(x_sg, 6, np.where(x_fail, 5, 0))))
        outcome[idx[done]] = oc_[done]
        last_c[idx[act]], last_i[idx[act]] = cc[act], d[act]
        open_[idx[done]] = False
        if trim_now.any():                                  # record the trim; raise the stop and lift the limits
            t_ = idx[trim_now]
            trimmed[t_] = True
            trim_px[t_] = np.where(gap_trim[trim_now], oo[trim_now], tg_[trim_now])
            trim_i[t_] = d[trim_now]
            tgt[t_] = np.inf
            hz[t_] = hz_run[t_]
            if np.isfinite(float(trim_stop_r)):
                stop[t_] = np.fmax(stop[t_], entry[t_] + float(trim_stop_r) * R[t_])
        if float(be_r) > 0:                                 # follow-through before the trim: stop to breakeven
            b_ = act & ~done & ~trimmed[idx] & (hh >= entry[idx] + float(be_r) * R[idx])
            if b_.any():
                stop[idx[b_]] = np.fmax(stop[idx[b_]], entry[idx[b_]])
        up_ = act & ~done & tr_on[idx]                                      # ratchet the trailing stop for the next bar
        if up_.any() and trail_kind in ("chandelier", "atr_close"):
            u = idx[up_]
            ref = hh[up_] if trail_kind == "chandelier" else cc[up_]
            hi_run[u] = np.fmax(hi_run[u], ref)
            lv_ = hi_run[u] - float(trail_k) * ATR[d[up_], j_[up_]].astype(float)
            live_ = trimmed[u] | (not from_trim)
            stop[u] = np.where(np.isfinite(lv_) & live_, np.fmax(stop[u], lv_), stop[u])
        tl = open_[idx] & (k + 1 >= hz[idx])                # the time limit ends the trade at this bar's close
        if tl.any():
            t_ = idx[tl]
            ok_ = np.isfinite(last_c[t_])
            exit_px[t_[ok_]], exit_i[t_[ok_]] = last_c[t_[ok_]], last_i[t_[ok_]]
            outcome[t_[ok_]] = 2
            status[t_[~ok_]] = 4
            open_[t_] = False
        k += 1
    if mark_open:                                     # still open when the data ends: marked at the last close
        mk = ran_out & np.isfinite(last_c)
        exit_px[mk], exit_i[mk], outcome[mk] = last_c[mk], last_i[mk], 4
        status[ran_out & ~mk] = 3
    else:
        status[ran_out] = 3
    traded = status == 0
    cost = 2.0 * np.broadcast_to(np.asarray(cost_bp, float), (m,)).astype(float) / 1e4   # one value or one per event
    tm = traded & trimmed
    f_ = np.where(tm, tf, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        gross = np.where(tm, f_ * (trim_px - entry) + (1 - f_) * (exit_px - entry), exit_px - entry)
        r = np.where(traded, np.where(tm, gross, exit_px - entry) / R - cost * entry / R, np.nan)
        ret = np.where(traded, np.where(tm, gross / entry, exit_px / entry - 1) - cost, np.nan)
        mfe_r = np.where(traded, (mfe - entry) / R, np.nan)
        mae_r = np.where(traded, (mae - entry) / R, np.nan)
    return {"status": status, "e": e, "entry": entry, "stop": np.where(traded, stop_init, np.nan),
            "target": np.where(traded & np.isfinite(tgt0), tgt0, np.nan), "exit": exit_px, "exit_i": exit_i,
            "outcome": np.where(traded, outcome, -1).astype(np.int8), "risk": np.where(traded, R, np.nan),
            "r": r, "ret": ret, "mfe_r": mfe_r, "mae_r": mae_r,
            "hold": np.where(traded, exit_i - e + 1, -1), "capped": capped & traded,
            "trimmed": tm, "trim_px": np.where(tm, trim_px, np.nan), "trim_i": np.where(tm, trim_i, -1),
            "sig_code": np.where(traded & (outcome == 6), sig_code, 0).astype(np.int8)}


def lg_oversold(o, h, l, c) -> Dict[str, pd.DataFrame]:
    """Short-term stretch readings: IBS = (close - low) / (high - low), the close's place in the day's range (NaN on a
    zero-range day); RSI(2), Wilder's smoothing (alpha 1/2), as Connors uses it."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ibs = (c - l) / (h - l).where(h > l)
        d = c.diff()
        up_ = d.clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
        dn_ = (-d).clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
        rsi2 = 100 - 100 / (1 + up_ / dn_.where(dn_ > 0))
        rsi2 = rsi2.where(dn_ > 0, 100.0).where(d.notna() & up_.notna())
    return {"ibs": ibs, "rsi2": rsi2}


def zg_signals(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, v: pd.DataFrame, s50: Optional[pd.DataFrame] = None,
               atr: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    """Zanger's base breakout, from each day's close. The base is the ZG_BASE sessions before today: its high is the
    line, and it qualifies when it is no deeper than ZG_DEPTH (high to low), its high is within 15% of the prior
    52-week high, and the name closes over a 50-day that is higher than 10 sessions ago. A breakout is a close over the
    line and no more than ZG_CHASE past it. 'vol' = on ZG_VOL x the prior 30 sessions' average volume or more;
    'quiet' = the same breakout on less. Also the line, the volume ratio and the stop (the line less 1 ATR)."""
    s50 = c.rolling(50, min_periods=50).mean() if s50 is None else s50
    atr = _mc_atr(h, l, c, 14) if atr is None else atr
    line = h.rolling(ZG_BASE, min_periods=ZG_BASE).max().shift(1)
    floor = l.rolling(ZG_BASE, min_periods=ZG_BASE).min().shift(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tight = (line / floor - 1) <= ZG_DEPTH
        near_hi = line >= h.rolling(252, min_periods=120).max().shift(1) * 0.85
        vr = v / v.rolling(30, min_periods=20).mean().shift(1)
    up = (c > s50) & (s50 > s50.shift(10))
    brk = (c > line) & (c <= line * (1 + ZG_CHASE)) & tight & near_hi & up
    return {"vol": brk & (vr >= ZG_VOL), "quiet": brk & (vr < ZG_VOL), "line": line, "vr": vr, "stop": line - atr}


# ══════════════════════════════════════════════════════════════════
#  ANCHORED VWAP  (Stocks > VWAP; the Setup ledger's VWAP family; a Brief > Setups scan; Screener columns)
#  Brian Shannon (*Maximum Trading Gains with Anchored VWAP*, 2023; *Technical Analysis Using Multiple Timeframes*,
#  2008): a VWAP started at a meaningful event is the average price paid by everyone who bought since then. Over it,
#  that whole group is in profit and has little reason to sell; under it, they are under water and supply sits
#  overhead. Anchored lines are read the way the lab reads the 8-week EMA: where price sits against them, and what
#  happens when it crosses or tests them. Three anchors, each found point-in-time from data up to that day:
#    the high:  the last session that made a new 52-week high, over every high of the prior 252 sessions (its
#               buyers are the overhead supply in a pullback or base);
#    the low:   the last session that made a new 63-day low, under every low of the prior 63 (the swing low under the
#               move: support in an uptrend). Strict, so a flat base doesn't move the anchor every day.
#    the event: the last gap up of AW_EV_GAP+ on AW_EV_VOL x the 50-day volume, within AW_EV_LB sessions (an
#               earnings or news day: Shannon's and Stockbee's episodic pivot anchor).
#  Each bar's price is its own VWAP on Massive and demo bars and the typical price (H+L+C)/3 on Yahoo bars, so the
#  lines are close to, not exactly, a charting package's anchored VWAP from that day's open.
#  Setups (all long): the reclaim of the line from the high, a pullback that holds the line from the low or the
#  event, and the pinch (the lines from the high and the low converge in a base, then price closes over both).
#  The anchors are this lab's testable stand-ins for anchors Shannon picks by eye.
# ══════════════════════════════════════════════════════════════════
def aw_typical(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, vw: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Each bar's price for the anchored VWAP: the bar's own VWAP where it is known and inside the bar's range, else
    the typical price (H+L+C)/3."""
    tp = (h + l + c) / 3.0
    if vw is None:
        return tp
    vw = vw.reindex(index=c.index, columns=c.columns).astype(float)
    ok = vw.notna() & (vw > 0) & (vw >= l * 0.999) & (vw <= h * 1.001)
    return vw.where(ok, tp)


def _aw_anchor(flag: pd.DataFrame) -> np.ndarray:
    """Row of the last True at or before each row (-1 before the first)."""
    n = len(flag)
    ar = np.where(flag.to_numpy(bool), np.arange(n)[:, None], -1)
    return np.maximum.accumulate(ar, axis=0) if n else ar


def _aw_line(cpv: np.ndarray, cv: np.ndarray, anc: np.ndarray) -> np.ndarray:
    """The VWAP from each row's anchor to that row: sum(price x volume) / sum(volume), anchor bar included."""
    a1 = np.clip(anc - 1, 0, None)
    before_pv = np.where(anc > 0, np.take_along_axis(cpv, a1, 0), 0.0)
    before_v = np.where(anc > 0, np.take_along_axis(cv, a1, 0), 0.0)
    num, den = cpv - before_pv, cv - before_v
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where((anc >= 0) & (den > 0), out, np.nan)


def aw_panels(o: pd.DataFrame, h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, v: pd.DataFrame,
              tp: Optional[pd.DataFrame] = None, atr: Optional[pd.DataFrame] = None,
              s50: Optional[pd.DataFrame] = None, s200: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """The three anchored VWAPs per name per day (point-in-time), their anchors' ages, the close's position against
    them, the AVWAP state, the four setups plus a no-filter reference cross, and their stops."""
    idx, cols = c.index, c.columns
    n = len(idx)
    tp = (h + l + c) / 3.0 if tp is None else tp
    atr = _mc_atr(h, l, c, 14) if atr is None else atr
    s50 = c.rolling(50, min_periods=50).mean() if s50 is None else s50
    s200 = c.rolling(200, min_periods=200).mean() if s200 is None else s200
    pv = (tp * v).to_numpy(float)
    vv = v.to_numpy(float)
    bad = ~(np.isfinite(pv) & np.isfinite(vv) & (vv > 0))
    cpv, cv = np.cumsum(np.where(bad, 0.0, pv), axis=0), np.cumsum(np.where(bad, 0.0, vv), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_hi = h.rolling(AW_HI_LB, min_periods=1).max().shift(1)      # a new high / low must beat the prior window
        p_lo = l.rolling(AW_LO_LB, min_periods=1).min().shift(1)      # strictly, so a flat base doesn't re-anchor daily
        f_hi = h.notna() & ((h > p_hi) | p_hi.isna())
        f_lo = l.notna() & ((l < p_lo) | p_lo.isna())
        vavg = v.rolling(50, min_periods=20).mean().shift(1)
        f_ev = (o / c.shift(1) - 1 >= AW_EV_GAP) & (v >= AW_EV_VOL * vavg) & (c > c.shift(1))
    rows = np.arange(n)[:, None]
    A_hi, A_lo, A_ev = _aw_anchor(f_hi), _aw_anchor(f_lo), _aw_anchor(f_ev)
    age = lambda a_: np.where(a_ >= 0, rows - a_, np.nan).astype(float)
    g_hi, g_lo, g_ev = age(A_hi), age(A_lo), age(A_ev)
    hi_np, lo_np, ev_np = _aw_line(cpv, cv, A_hi), _aw_line(cpv, cv, A_lo), _aw_line(cpv, cv, A_ev)
    ev_np = np.where(g_ev <= AW_EV_LB, ev_np, np.nan)
    ev_low = np.where((A_ev >= 0) & (g_ev <= AW_EV_LB), np.take_along_axis(l.to_numpy(float), np.clip(A_ev, 0, None), 0), np.nan)
    D = lambda x: pd.DataFrame(x, index=idx, columns=cols)
    a_hi, a_lo, a_ev = D(hi_np), D(lo_np), D(ev_np)
    with np.errstate(invalid="ignore", divide="ignore"):
        pos_hi, pos_lo, pos_ev = (c / a_hi - 1) * 100, (c / a_lo - 1) * 100, (c / a_ev - 1) * 100
        clv = (c - l) / (h - l).where(h > l)
        off_hi = c / h.rolling(AW_HI_LB, min_periods=120).max() - 1
    above_h, above_l = (c > a_hi), (c > a_lo)
    state = D(np.where(a_hi.isna() | a_lo.isna(), np.nan, above_h.astype(float) + above_l.astype(float)))
    c1 = c.shift(1)
    cross = (c > a_hi) & (c1 <= a_hi.shift(1)) & (D(A_hi) == D(A_hi).shift(1))   # same anchor yesterday
    trend_ok = (s50 > s50.shift(10)) & (c > s200) & (off_hi >= AW_OFF_HI)

    def held(line: pd.DataFrame) -> pd.DataFrame:
        return (l <= line + AW_TOUCH * atr) & (c > line) & (c <= line + AW_HOLD_MAX * atr) & (clv >= AW_HOLD_CLV)
    S = {"reclaim": cross & (D(g_hi) >= AW_RECLAIM_AGE) & (c > s50),
         "pull_lo": held(a_lo) & (D(g_lo) >= AW_MIN_AGE) & trend_ok,
         "pull_ev": held(a_ev) & (D(g_ev) >= 3) & (c > D(ev_low)),
         "cross_raw": cross}
    top, bot = np.fmax(hi_np, lo_np), np.fmin(hi_np, lo_np)
    with np.errstate(invalid="ignore"):
        pinched = (np.abs(hi_np - lo_np) <= AW_PINCH * atr.to_numpy(float)) & (A_hi < A_lo) & (g_lo >= AW_MIN_AGE)
    topD = D(top)
    S["pinch"] = D(pinched) & (c > topD) & (c1 <= topD.shift(1))
    S = {k: x.fillna(False).astype(bool) for k, x in S.items()}
    stops = {"avh": a_hi - AW_STOP_ATR * atr, "avl": a_lo - AW_STOP_ATR * atr, "ave": a_ev - AW_STOP_ATR * atr,
             "avp": D(bot) - AW_STOP_ATR * atr}
    return {"hi": a_hi, "lo": a_lo, "ev": a_ev, "age_hi": D(g_hi), "age_lo": D(g_lo), "age_ev": D(g_ev),
            "pos_hi": pos_hi, "pos_lo": pos_lo, "pos_ev": pos_ev, "state": state, "S": S, "stops": stops,
            "pinch_w": D(np.abs(hi_np - lo_np)) / atr, "ev_low": D(ev_low)}


def aw_state_label(code: Any) -> str:
    x = _n(code, np.nan)
    return AW_STATES[int(x)] if np.isfinite(x) and 0 <= x < len(AW_STATES) else ""


def aw_snapshot(A: Dict[str, Any], P: Dict[str, pd.DataFrame], recent: int = AW_RECENT) -> pd.DataFrame:
    """One row per name: the three lines, the close against each, anchor ages, the AVWAP state, and the freshest
    setup within `recent` sessions with its plan (buy stop over the signal day's high, the setup's stop)."""
    c, h = P["close"], P["high"]
    cols = c.columns
    last = lambda x: x.iloc[-1].reindex(cols)
    out = pd.DataFrame(index=cols)
    for k_ in ("hi", "lo", "ev", "pos_hi", "pos_lo", "pos_ev", "age_hi", "age_lo", "age_ev", "pinch_w"):
        out[f"vw_{k_}"] = last(A[k_]).astype(float)
    out["vw_state_code"] = last(A["state"]).astype(float)
    out["vw_state"] = [aw_state_label(x) for x in out["vw_state_code"]]
    keys = list(AW_SETUPS)
    ages = np.column_stack([_age(A["S"][k_]).reindex(cols).to_numpy(float) for k_ in keys]) if len(cols) else np.empty((0, len(keys)))
    for j_, k_ in enumerate(keys):
        out[f"vw_{k_}_age"] = ages[:, j_] if len(cols) else []
    ages = np.where(ages <= recent, ages, np.nan)
    best, best_age, trig, stop, done, failed = [], [], [], [], [], []
    n = len(c)
    for j, tk in enumerate(cols):
        row = ages[j] if len(cols) else np.array([])
        if not np.isfinite(row).any():
            best.append(""), best_age.append(np.nan), trig.append(np.nan), stop.append(np.nan), done.append(""), failed.append(False)
            continue
        kk = int(np.nanargmin(row))
        k_, a_ = keys[kk], float(row[kk])
        i = n - 1 - int(a_)
        hi_ = float(h[tk].iloc[i])
        s_ = float(A["stops"][AW_STOP_OF[k_]][tk].iloc[i])
        if not np.isfinite(s_) or s_ >= hi_:
            s_ = float(P["low"][tk].iloc[max(0, i - 9):i + 1].min())
        after = h[tk].iloc[i + 1:]
        d_ = ""
        if len(after) and float(after.max()) > hi_:
            d_ = f"triggered {str(after.index[int(np.argmax(after.to_numpy() > hi_))])[:10]}"
        # any close after the signal under the stop (not only the last bar: a stop-then-recover still failed)
        after_c = c[tk].iloc[i + 1:].to_numpy(float)
        failed_ = bool(np.isfinite(s_) and len(after_c) and np.nanmin(after_c) <= s_)
        best.append(k_), best_age.append(a_), trig.append(hi_), stop.append(s_), done.append(d_), failed.append(failed_)
    out["vw_setup_key"], out["vw_setup_age"] = best, best_age
    out["vw_setup"] = [AW_SETUPS.get(k_, "") for k_ in best]
    out["vw_trigger"], out["vw_stop"], out["vw_triggered"] = trig, stop, done
    with np.errstate(invalid="ignore", divide="ignore"):
        out["vw_risk_pct"] = (out["vw_trigger"] - out["vw_stop"]) / out["vw_trigger"] * 100
    out["vw_failed"] = failed
    return out


def aw_block(ab: Dict[str, Any]) -> Dict[str, Any]:
    """The anchored-VWAP panels and snapshot for the loaded universe, cached once per data load."""
    P = ab["P"]
    key = ("aw_block", tuple(P["close"].columns), str(ab["asof"]), P["close"].shape)

    def run():
        Q = {k: P[k].iloc[-MC_MAX_ROWS:].astype(float) for k in ("open", "high", "low", "close", "volume")}
        tp = aw_typical(Q["high"], Q["low"], Q["close"], P["vwap"].iloc[-MC_MAX_ROWS:] if "vwap" in P else None)
        A = aw_panels(Q["open"], Q["high"], Q["low"], Q["close"], Q["volume"], tp)
        return {"A": A, "Q": Q, "tp": tp, "snap": aw_snapshot(A, Q)}
    return memo(key, run, capacity=300)


def aw_breadth(A: Dict[str, Any]) -> pd.DataFrame:
    """Share of names over the AVWAP from their own 52-week high, and under both lines, each day: a breadth read of
    how much of the list has its overhead supply cleared."""
    s = A["state"]
    n = s.notna().sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({"above_hi": (A["pos_hi"] > 0).sum(axis=1) / A["pos_hi"].notna().sum(axis=1),
                            "above_both": (s == 2).sum(axis=1) / n, "below_both": (s == 0).sum(axis=1) / n,
                            "names": n})
    return out[out["names"] >= 5]


# ══════════════════════════════════════════════════════════════════
#  PLAYER CARD  (Stocks > Player card)
#  One stock's card, the way a baseball card reads a player: who it is (team = theme and industry, position = its
#  Weinstein stage, style = how it moves day to day), its stats ranked against the rest of the list in Savant's
#  percentile bars, its season lines on the back, and its splits. The centrepiece is the persistence block, which
#  goes with the lab's mean-reversion alphas (#4, #24, #30): those say the name is oversold today; these say whether
#  this name has actually tended to snap back.
#    - AR(1) of daily returns: r_t = a + phi r_(t-1) + e. phi < 0: a down day tends to follow an up day (short-term
#      reversal, Lehmann 1990 / Lo & MacKinlay 1990 for the cross-section); phi > 0: days continue. Newey-West t.
#    - The stretch: z = (close - 20-day mean) / 20-day standard deviation (a Bollinger z). Its AR(1) phi_z gives the
#      half-life of a stretch, -ln 2 / ln phi_z sessions (the Ornstein-Uhlenbeck reading in Chan's *Algorithmic
#      Trading*, 2013). Part of any reversion here is mechanical (the mean moves toward price), so compare names, not
#      the number on its own.
#    - Variance ratio VR(5) = var(5-day returns) / (5 var(1-day returns)) with the Lo-MacKinlay (1988)
#      heteroskedasticity-robust z: under 1 = mean-reverting over a week, over 1 = trending.
#    - Hurst exponent from how the spread of log-price changes grows with the lag (2 to 20 sessions): 0.5 = random
#      walk, under = reverting, over = trending.
#    - What happened after this name's own stretches (z under -2 or over +2): the next 1, 5 and 10 sessions against
#      any day's, so the card shows the reversion in returns, not just in a coefficient.
# ══════════════════════════════════════════════════════════════════
PC_LOOK = 252                          # the card's window: the last year of sessions
PC_Z_N, PC_Z_THR = 20, 2.0             # the stretch: 20-day Bollinger z; a stretch is |z| >= 2
PC_HS = (1, 5, 10)                     # forward sessions read after a stretch
PC_HURST_LAGS = tuple(range(2, 21))
PC_VR_Q = 5
PC_NW_LAGS = 5
PC_STYLE_PHI, PC_STYLE_VR = 0.05, 0.15  # the style label: |phi| >= 0.05 with |t| >= 2, or VR(5) off 1 by 0.15+
PC_STATS = [   # group, column, label, how to rank (+1 = higher is the high percentile, -1 = lower is), what it means
    ("Momentum", "rs_rating", "RS rating", 1, "0.4 C/C63 + 0.2 C/C126 + 0.2 C/C189 + 0.2 C/C252, ranked"),
    ("Momentum", "mom_12_1", "12-1 month", 1, "the year's return, skipping the last month (AQR)"),
    ("Momentum", "r3m_spy", "3 months vs SPY", 1, "the last 63 sessions' return less SPY's"),
    ("Momentum", "off_hi", "Off 52-week high", 1, "close / the year's highest high - 1"),
    ("Mean reversion", "rev_ar1", "Day-to-day reversal", -1, "the AR(1) of daily returns: high = more reversal"),
    ("Mean reversion", "hl_z", "Snap-back speed", -1, "half-life of a 20-day stretch: high = faster"),
    ("Mean reversion", "vr5", "Weekly reversion", -1, "variance ratio over 5 sessions: high = more reverting"),
    ("Mean reversion", "hurst", "Choppiness", -1, "Hurst exponent: high percentile = lower Hurst = choppier"),
    ("Volatility", "adr", "Daily range", 1, "20-day average of high / low - 1"),
    ("Volatility", "beta", "Beta", 1, "a year of daily returns"),
    ("Volume", "dv_m", "Dollar volume", 1, "20-day average close x volume"),
    ("Volume", "ud_vol", "Up / down volume", 1, "50 sessions: volume on up days over volume on down days"),
]


def pc_ar1(x: np.ndarray, lags: int = PC_NW_LAGS) -> Dict[str, float]:
    """OLS of x_t on x_(t-1) with a Newey-West (Bartlett) standard error on the slope."""
    x = np.asarray(x, float)
    y, z = x[1:], x[:-1]
    m = np.isfinite(y) & np.isfinite(z)
    y, z = y[m], z[m]
    n = len(y)
    if n < 30:
        return {"phi": np.nan, "a": np.nan, "se": np.nan, "t": np.nan, "n": n}
    zc = z - z.mean()
    sxx = float((zc * zc).sum())
    if sxx <= 0:
        return {"phi": np.nan, "a": np.nan, "se": np.nan, "t": np.nan, "n": n}
    phi = float((zc * (y - y.mean())).sum() / sxx)
    a = float(y.mean() - phi * z.mean())
    u = zc * (y - a - phi * z)
    S = float((u * u).sum())
    for l_ in range(1, min(lags, n - 1) + 1):
        S += 2 * (1 - l_ / (lags + 1)) * float((u[l_:] * u[:-l_]).sum())
    se = np.sqrt(max(S, 0.0)) / sxx
    return {"phi": phi, "a": a, "se": float(se), "t": phi / se if se > 0 else np.nan, "n": n}


def pc_half_life(phi: float) -> float:
    """Sessions for half of a deviation to fade under an AR(1) with coefficient phi: -ln 2 / ln phi. Infinite for
    phi >= 1 (no pull back); under one session for phi <= 0 (it flips sign the next day)."""
    if not np.isfinite(phi):
        return np.nan
    if phi >= 1:
        return np.inf
    if phi <= 0:
        return 0.0
    return float(-np.log(2) / np.log(phi))


def pc_stretch(c: pd.Series, n: int = PC_Z_N) -> pd.Series:
    m, s = c.rolling(n, min_periods=n).mean(), c.rolling(n, min_periods=n).std()
    return (c - m) / s.where(s > 0)


def pc_hurst(logp: np.ndarray, lags: Sequence[int] = PC_HURST_LAGS) -> float:
    """Hurst exponent from the scaling of the spread of lagged log-price changes: std(p_(t+l) - p_t) ~ l^H."""
    p = np.asarray(logp, float)
    p = p[np.isfinite(p)]
    if len(p) < max(lags) * 4:
        return np.nan
    tau = np.array([np.std(p[l_:] - p[:-l_]) for l_ in lags])
    ok = tau > 0
    if ok.sum() < 3:
        return np.nan
    return float(np.polyfit(np.log(np.asarray(lags, float)[ok]), np.log(tau[ok]), 1)[0])


def pc_vr(r: np.ndarray, q: int = PC_VR_Q) -> Dict[str, float]:
    """Lo-MacKinlay (1988) variance ratio with overlapping q-sums and the heteroskedasticity-robust z*."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < q * 10:
        return {"vr": np.nan, "z": np.nan, "n": n}
    mu = r.mean()
    d = r - mu
    ss = float((d * d).sum())
    var1 = ss / (n - 1)
    rq = np.convolve(r, np.ones(q), "valid")
    m_ = q * (n - q + 1) * (1 - q / n)
    varq = float(((rq - q * mu) ** 2).sum()) / m_
    vr = varq / var1 if var1 > 0 else np.nan
    theta = 0.0
    for j in range(1, q):
        delta = n * float((d[j:] ** 2 * d[:-j] ** 2).sum()) / ss ** 2
        theta += (2 * (q - j) / q) ** 2 * delta
    z = np.sqrt(n) * (vr - 1) / np.sqrt(theta) if theta > 0 else np.nan
    return {"vr": vr, "z": float(z), "n": n}


def pc_cond_fwd(c: pd.Series, z: pd.Series, thr: float = PC_Z_THR, hs: Sequence[int] = PC_HS,
                cooldown: int = 5) -> pd.DataFrame:
    """After the name's own stretches (the first close with z <= -thr, or >= +thr, then cooldown sessions), the
    average next-h-session return, against every day's, with a t on the difference and the share that went up."""
    rows = []
    for side, cond in ((f"z <= -{thr:g}", z <= -thr), (f"z >= +{thr:g}", z >= thr)):
        ev = cond.fillna(False).to_numpy()
        keep = np.zeros(len(ev), bool)
        last = -10 ** 9
        for i in np.flatnonzero(ev):
            if i - last > cooldown:
                keep[i] = True
                last = i
        for h in hs:
            fwd = (c.shift(-h) / c - 1).to_numpy()
            base = fwd[np.isfinite(fwd)]
            x = fwd[keep & np.isfinite(fwd)]
            if len(x) < 3 or len(base) < 30:
                rows.append({"case": side, "h": h, "n": int(len(x)), "mean": np.nan, "base": np.nan, "edge": np.nan,
                             "t": np.nan, "up": np.nan})
                continue
            edge = float(x.mean() - base.mean())
            se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan
            rows.append({"case": side, "h": h, "n": int(len(x)), "mean": float(x.mean()), "base": float(base.mean()),
                         "edge": edge, "t": edge / se if se and se > 0 else np.nan, "up": float((x > 0).mean())})
    return pd.DataFrame(rows)


def pc_stage(c: pd.Series) -> str:
    """Weinstein's stage from the 30-week (150-session) average: over a rising one = Stage 2, under a falling one =
    Stage 4, else Stage 1 or 3."""
    s = c.rolling(150, min_periods=150).mean()
    if len(s.dropna()) < 21:
        return "n/a"
    up, rising = c.iloc[-1] > s.iloc[-1], s.iloc[-1] > s.iloc[-21]
    return "Stage 2 (uptrend)" if up and rising else ("Stage 4 (downtrend)" if not up and not rising else "Stage 1 or 3 (basing / topping)")


def pc_style(ar: Dict[str, float], vr: Dict[str, float]) -> str:
    phi, t, v = ar.get("phi", np.nan), ar.get("t", np.nan), vr.get("vr", np.nan)
    rev = (np.isfinite(phi) and phi <= -PC_STYLE_PHI and np.isfinite(t) and t <= -2) or (np.isfinite(v) and v <= 1 - PC_STYLE_VR)
    mom = (np.isfinite(phi) and phi >= PC_STYLE_PHI and np.isfinite(t) and t >= 2) or (np.isfinite(v) and v >= 1 + PC_STYLE_VR)
    if rev and not mom:
        return "MEAN-REVERTER"
    if mom and not rev:
        return "TRENDER"
    return "RANDOM WALKER"


def pc_universe(P: Dict[str, pd.DataFrame], spy: Optional[pd.Series], look: int = PC_LOOK) -> pd.DataFrame:
    """The card's stats for every name on the list (last `look` sessions), so each can be ranked."""
    c = P["close"].astype(float)
    h, l, v = P["high"].astype(float), P["low"].astype(float), P["volume"].astype(float)
    r = c.pct_change(fill_method=None)
    rr = r.iloc[-look:]
    out = pd.DataFrame(index=c.columns)

    def ar1_cols(X: pd.DataFrame) -> pd.Series:
        a, b = X.iloc[1:].to_numpy(float), X.iloc[:-1].to_numpy(float)
        m = np.isfinite(a) & np.isfinite(b)
        cnt = m.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ma = np.where(m, a, 0).sum(0) / cnt
            mb = np.where(m, b, 0).sum(0) / cnt
            bc = np.where(m, b - mb, 0)
            phi = (bc * np.where(m, a - ma, 0)).sum(0) / (bc * bc).sum(0)
        return pd.Series(np.where(cnt >= 60, phi, np.nan), index=X.columns)
    out["ar1"] = ar1_cols(rr)
    out["rev_ar1"] = out["ar1"]
    z = pc_stretch(c).iloc[-look:]                      # vectorised over the columns
    out["ar1_z"] = ar1_cols(z)
    out["hl_z"] = out["ar1_z"].map(pc_half_life).replace(np.inf, 999.0)
    rq = rr.rolling(PC_VR_Q, min_periods=PC_VR_Q).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["vr5"] = rq.var() / (PC_VR_Q * rr.var())
    lp = np.log(c.iloc[-look:])
    taus = np.vstack([lp.diff(l_).std().to_numpy(float) for l_ in PC_HURST_LAGS])
    X = np.log(np.asarray(PC_HURST_LAGS, float))
    with np.errstate(invalid="ignore", divide="ignore"):
        Y = np.log(taus)
        xc = X - X.mean()
        out["hurst"] = (xc[:, None] * (Y - np.nanmean(Y, axis=0))).sum(0) / (xc * xc).sum()
        raw = (0.4 * c / c.shift(63) + 0.2 * c / c.shift(126) + 0.2 * c / c.shift(189) + 0.2 * c / c.shift(252)).iloc[-1]
    out["rs_raw"] = raw
    out["rs_rating"] = (raw.rank(pct=True) * 98 + 1).round()
    if len(c) > 252:
        out["mom_12_1"] = c.iloc[-22] / c.iloc[-253] - 1
    out["r3m"] = c.iloc[-1] / c.iloc[-64] - 1 if len(c) > 64 else np.nan
    sp = spy.reindex(c.index).ffill() if spy is not None else None
    out["r3m_spy"] = out["r3m"] - (float(sp.iloc[-1] / sp.iloc[-64] - 1) if sp is not None and len(sp) > 64 else 0.0)
    out["off_hi"] = c.iloc[-1] / h.iloc[-252:].max() - 1
    out["adr"] = (h / l - 1).iloc[-20:].mean() * 100
    out["rv20"] = np.log(c).diff().iloc[-20:].std() * np.sqrt(252)
    if sp is not None:
        rs_ = sp.pct_change().iloc[-look:]
        with np.errstate(invalid="ignore", divide="ignore"):
            out["beta"] = rr.apply(lambda col: col.cov(rs_)) / rs_.var()
    else:
        out["beta"] = np.nan
    out["dv_m"] = (c * v).iloc[-20:].mean() / 1e6
    upd = r.iloc[-50:] > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        out["ud_vol"] = v.iloc[-50:].where(upd).sum() / v.iloc[-50:].where(r.iloc[-50:] < 0).sum().replace(0, np.nan)
    return out


def pc_percentiles(U: pd.DataFrame) -> pd.DataFrame:
    """Each card stat as a 0-100 percentile across the list, ranked the way PC_STATS says (100 = the most)."""
    out = pd.DataFrame(index=U.index)
    for _, col, _, sign, _ in PC_STATS:
        if col in U:
            x = U[col].astype(float) * sign
            out[col] = x.rank(pct=True) * 100
    return out


def pc_seasons(c: pd.Series, spy: Optional[pd.Series]) -> pd.DataFrame:
    """The back of the card: one line per calendar year and a career line."""
    c = c.dropna()
    r = c.pct_change()
    s50 = c.rolling(50, min_periods=50).mean()
    sp = spy.reindex(c.index).ffill() if spy is not None else None
    rows = []
    groups = [(str(y), c.index.year == y) for y in sorted(set(c.index.year))] + [("Career", np.ones(len(c), bool))]
    for lab, m in groups:
        cc = c[m]
        if len(cc) < 20:
            continue
        rv = r[m].dropna()
        first = c.index.get_loc(cc.index[0])
        start = c.iloc[first - 1] if first > 0 else cc.iloc[0]
        ret = float(cc.iloc[-1] / start - 1)
        dd = float((cc / cc.cummax() - 1).min())
        ar = pc_ar1(rv.to_numpy())
        spr = np.nan
        if sp is not None:
            ss = sp[m]
            s0 = sp.iloc[first - 1] if first > 0 else ss.iloc[0]
            spr = float(ss.iloc[-1] / s0 - 1)
        above = (cc > s50[m])[s50[m].notna()]
        rows.append({"season": lab, "sessions": int(len(cc)), "return": ret, "vs_spy": ret - spr if np.isfinite(spr) else np.nan,
                     "best_day": float(rv.max()), "worst_day": float(rv.min()), "max_dd": dd,
                     "vol": float(rv.std() * np.sqrt(252)), "ar1": ar["phi"], "ar1_t": ar["t"],
                     "hurst": pc_hurst(np.log(cc.to_numpy())), "above_50d": float(above.mean()) if len(above) else np.nan,
                     "up_days": float((rv > 0).mean())})
    return pd.DataFrame(rows)


def pc_splits(o: pd.Series, c: pd.Series, spy: Optional[pd.Series], look: int = PC_LOOK * 3) -> Dict[str, Any]:
    """Splits over the last few years: SPY up and down days (capture), weekday, month of year, and the day after a
    gap up of 3%+."""
    c, o = c.dropna().iloc[-look - 1:], o.reindex(c.index).iloc[-look - 1:]
    r = c.pct_change().iloc[1:]
    out: Dict[str, Any] = {}
    if spy is not None:
        rs = spy.reindex(c.index).ffill().pct_change().iloc[1:]
        upm, dnm = rs > 0, rs < 0
        out["up_capture"] = float(r[upm].mean() / rs[upm].mean()) if upm.any() and rs[upm].mean() else np.nan
        out["down_capture"] = float(r[dnm].mean() / rs[dnm].mean()) if dnm.any() and rs[dnm].mean() else np.nan
        out["up_day"], out["down_day"] = float(r[upm].mean()), float(r[dnm].mean())
        out["corr"] = float(r.corr(rs))
    wd = r.groupby(r.index.dayofweek).agg(["mean", "count"])
    days_ = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    out["weekday"] = pd.DataFrame({"day": [days_[int(k)] for k in wd.index],
                                   "mean": wd["mean"].to_numpy(), "n": wd["count"].to_numpy()})
    mr = c.resample("ME").last().pct_change().dropna() if hasattr(c, "resample") else pd.Series(dtype=float)
    mm = mr.groupby(mr.index.month).agg(["mean", "count"])
    out["month"] = pd.DataFrame({"month": [date(2000, int(k), 1).strftime("%b") for k in mm.index], "mean": mm["mean"].to_numpy(),
                                 "n": mm["count"].to_numpy()})
    gap = (o / c.shift(1) - 1).iloc[1:]
    nxt = r.shift(-1)
    same_day = (c / o - 1).iloc[1:]
    gm = gap >= 0.03
    out["gaps"] = {"n": int(gm.sum()), "same_day": float(same_day[gm].mean()) if gm.any() else np.nan,
                   "next_day": float(nxt[gm].mean()) if gm.any() else np.nan, "held": float((same_day[gm] > 0).mean()) if gm.any() else np.nan}
    return out


def pc_card(c: pd.Series, o: pd.Series, spy: Optional[pd.Series], look: int = PC_LOOK) -> Dict[str, Any]:
    """The persistence block and the rest of one name's card, from its own bars."""
    c = c.dropna()
    r = c.pct_change()
    rw = r.iloc[-look:].to_numpy()
    z = pc_stretch(c)
    ar = pc_ar1(rw)
    ar_full = pc_ar1(r.to_numpy())
    arz = pc_ar1(z.iloc[-look:].to_numpy())
    vr = pc_vr(rw, PC_VR_Q)
    vr10 = pc_vr(rw, 10)
    roll = r.rolling(126, min_periods=100).apply(lambda x: pc_ar1(x, 0)["phi"], raw=True)
    return {"ar": ar, "ar_full": ar_full, "ar_z": arz, "half_life": pc_half_life(arz["phi"]), "vr": vr, "vr10": vr10,
            "hurst": pc_hurst(np.log(c.iloc[-look:].to_numpy())), "z_now": float(z.iloc[-1]) if len(z.dropna()) else np.nan,
            "z": z, "fwd": pc_cond_fwd(c, z), "roll_ar1": roll, "stage": pc_stage(c), "style": pc_style(ar, vr),
            "seasons": pc_seasons(c, spy), "splits": pc_splits(o, c, spy)}


def lg_chunk(P: Dict[str, pd.DataFrame], spy: Optional[pd.Series], fams: Tuple[str, ...], setting: str,
             prm: Dict[str, Any]) -> Dict[str, Any]:
    """Events, labels and entry features for one block of names. Panels must share one date index."""
    o, h, l, c, v = (P[k].iloc[-MC_MAX_ROWS:].astype(float) for k in ("open", "high", "low", "close", "volume"))
    idx, cols = c.index, c.columns
    n = len(idx)
    H, cd, warm = int(prm["horizon"]), int(prm["cooldown"]), int(prm.get("warmup", LG_WARMUP))
    atr = _mc_atr(h, l, c, 14)
    s50, s200 = c.rolling(50, min_periods=50).mean(), c.rolling(200, min_periods=200).mean()
    low10 = l.rolling(10, min_periods=5).min()
    dv20 = (c * v).rolling(20, min_periods=15).mean()
    elig = (c >= float(prm["min_price"])) & (dv20 >= float(prm["min_dv"]) * 1e6)
    elig.iloc[:warm] = False
    elig_np = elig.to_numpy()
    stops: Dict[str, pd.DataFrame] = {"low10": low10, "day": l,
                                      "low2": pd.DataFrame(np.fmin(l.to_numpy(float), l.shift(1).to_numpy(float)),
                                                           index=idx, columns=cols)}
    sigs: Dict[str, pd.DataFrame] = {}
    nanf = pd.DataFrame(np.nan, index=idx, columns=cols)
    mfeat = {"mv": nanf, "mv_state": nanf, "imp": nanf, "w_macdv": nanf, "w_imp": nanf, "zlr_ratio": nanf, "zlr_adx": nanf}
    if "MACD" in fams:
        M = mc_panels({"open": o, "high": h, "low": l, "close": c}, setting)
        for key in MC_SETUPS:
            sigs[f"macd:{key}"] = M["S"][key]
        sigs["macd:bullx_raw"], sigs["macd:zerox_raw"] = M["bull_x"], M["zero_up"]
        stops["wave"] = M["D"]["wave_low"].astype(float)
        stops["pull"] = M["pull_low"].astype(float)
        mfeat = {"mv": M["mv"], "mv_state": M["state"].astype(float), "imp": M["imp"], "w_macdv": M["W"]["macdv"],
                 "w_imp": M["W"]["imp"], "zlr_ratio": M["zlr_ratio"], "zlr_adx": M["zlr_adx"]}
        del M
    T = tl_panels({"close": c, "volume": v})                # also feeds the ranker's LaunchPad features
    if "TraderLion" in fams:
        for key in ("full", "short", "deepvue", "power3"):
            sigs[f"tl:{key}"] = T[key]
    mas = T["mas"]
    stops["pad"] = pd.DataFrame(np.fmin(np.fmin(mas["SMA10"].to_numpy(float), mas["SMA21"].to_numpy(float)),
                                        mas["EMA23"].to_numpy(float)), index=idx, columns=cols)
    lp_on = (T["full"] | T["short"] | T["deepvue"]).astype(float)
    lp_spread = T["spread6"] * 100
    del T, mas
    wid = idx.to_period("W-FRI")                           # weekly 8 EMA as of each day (forming week = today's close)
    prev_e8 = c.groupby(wid).last().ewm(span=8, adjust=False).mean().shift(1).reindex(wid).set_axis(idx)
    e8 = 2.0 / 9.0 * c + 7.0 / 9.0 * prev_e8
    rs_nh = nanf
    if spy is not None and len(spy):
        rs_ = c.div(spy.reindex(idx).ffill(), axis=0)
        rs_nh = (rs_ >= rs_.rolling(252, min_periods=200).max() * 0.99999).astype(float).where(rs_.notna())
    if "RS 8-week" in fams and spy is not None and len(spy):
        R8 = lg_rs8_signals(c, h, spy)
        stops["e8w"] = R8.pop("_e8")
        sigs.update(R8)
    if "LBR" in fams:
        sigs.update(lg_lbr_signals(o, h, l, c))
    if "Trend" in fams:                                    # Market > Price action > Trend systems, entries only
        sigs["trend:dc20"] = h > h.rolling(20, min_periods=20).max().shift(1)
        sigs["trend:dc55"] = h > h.rolling(55, min_periods=55).max().shift(1)
        ef, es = c.ewm(span=20, adjust=False).mean(), c.ewm(span=200, adjust=False, min_periods=200).mean()
        sigs["trend:ema_x"] = (ef > es) & (ef.shift(1) <= es.shift(1)) & es.shift(1).notna()
        n20 = _mc_atr(h, l, c, 20)
        stops["n2"] = c - 2.0 * n20
        stops["atr3"] = c - 3.0 * atr
        del ef, es, n20
    with np.errstate(invalid="ignore", divide="ignore"):    # the 101 Alphas' raw inputs (Top scans on the Brief)
        pc1, ph1, pl1 = c.shift(1), h.shift(1), l.shift(1)
        gp = o / pc1 - 1
        body101 = ((c - o) / (h - l).where(h > l)).clip(-1.0, 1.0)
        zone = pd.DataFrame(np.select([(o > ph1) & (gp > 0), (o < pl1) & (gp < 0), gp >= LG_GAP_FLAT, gp <= -LG_GAP_FLAT,
                                       gp.notna()], [2.0, -2.0, 1.0, -1.0, 0.0], np.nan), index=idx, columns=cols)
        vw = P["vwap"].iloc[-MC_MAX_ROWS:].astype(float).reindex(index=idx, columns=cols) if "vwap" in P else None
        vwap_pos = ((c / vw.where(vw > 0) - 1) * 100) if vw is not None else nanf
    AW = aw_panels(o, h, l, c, v, aw_typical(h, l, c, vw), atr, s50, s200)   # anchored VWAPs: features for every setup
    if "VWAP" in fams:
        for k_ in ("reclaim", "pull_lo", "pull_ev", "pinch", "cross_raw"):
            sigs[f"vw:{k_}"] = AW["S"][k_]
    stops.update(AW["stops"])
    aw_feat = {"aw_hi_pos": AW["pos_hi"], "aw_lo_pos": AW["pos_lo"], "aw_state": AW["state"]}
    del AW
    if "Pullback" in fams:                                # short-term oversold inside an uptrend (Quantified Strategies)
        ind = lg_oversold(o, h, l, c)
        upt = (c > s200) & (c > s50) & (s50 > s50.shift(10))
        sigs["pb:ibs"] = upt & (ind["ibs"] < LG_IBS_LO)
        sigs["pb:rsi2"] = upt & (ind["rsi2"] < LG_RSI2_LO)
        sigs["pb:down3"] = upt & (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3))
        sigs["pb:low5"] = upt & (c <= c.rolling(5, min_periods=5).min())
        if "n2" not in stops:
            stops["n2"] = c - 2.0 * _mc_atr(h, l, c, 20)
        del ind, upt
    if "Zanger" in fams:                                   # a base breakout with (and, as the control, without) volume
        Z = zg_signals(h, l, c, v, s50, atr)
        sigs["zg:vol"], sigs["zg:quiet"] = Z["vol"], Z["quiet"]
        stops["zgb"] = Z["stop"]
        del Z
    if "EP" in fams:                                       # Stockbee's EP 9 million, stop at the EP day's low
        E9 = ep9m_panels({"high": h, "low": l, "close": c, "volume": v})
        sigs["ep:9m"], sigs["ep:9m_dcr"] = E9["sig"], E9["strong"]
        del E9
    if "Gap" in fams:
        big = gp >= LG_GAP_MIN
        hi_, in_ = big & (o > ph1), big & (o <= ph1)
        sigs.update({"gap:hi_any": hi_, "gap:hi_strong": hi_ & (body101 >= 0.5), "gap:hi_faded": hi_ & (body101 < 0),
                     "gap:in_any": in_, "gap:in_strong": in_ & (body101 >= 0.5), "gap:in_faded": in_ & (body101 < 0)})
    # entry features (as of the signal day's close)
    spy_al = spy.reindex(idx).ffill() if spy is not None else None
    with np.errstate(invalid="ignore", divide="ignore"):
        feats = {
            "atr_pct": atr / c * 100, "ext50": (c / s50 - 1) * 100, "ext200": (c / s200 - 1) * 100,
            "rs63": ((c / c.shift(63) - 1).sub(spy_al / spy_al.shift(63) - 1, axis=0) * 100) if spy_al is not None else nanf,
            "dist_hi252": (c / h.rolling(252, min_periods=120).max() - 1) * 100,
            "vol_ratio": v / v.rolling(50, min_periods=20).mean().shift(1),
            "adr20": (h / l - 1).rolling(20, min_periods=15).mean() * 100,
            "gap": (o / c.shift(1) - 1) * 100, "clv": (c - l) / (h - l).replace(0, np.nan), "dv20_m": dv20 / 1e6,
            "above200": (c > s200).astype(float).where(s200.notna()), "ext8w": (c / e8 - 1) * 100,
            "lp_spread6": lp_spread, "lp_on": lp_on.where(lp_spread.notna()), "rs_nh": rs_nh,
            "gap_hi": (o / ph1 - 1) * 100, "body101": body101, "gap_zone": zone, "vwap_pos": vwap_pos, **aw_feat, **mfeat}
    F = {k: x.to_numpy(np.float32) for k, x in feats.items()}
    O, Hh, L, C, A = (x.to_numpy(np.float32) for x in (o, h, l, c, atr))
    S = {k: x.to_numpy(float) for k, x in stops.items()}
    ids, II, JJ, LV = [], [], [], []
    for sid, sig in sigs.items():
        ev = lg_first(sig, cd).to_numpy() & elig_np
        ii, jj = np.nonzero(ev)
        if not len(ii):
            continue
        lvl = S.get(LG_SETUPS[sid][2], S["low10"])[ii, jj]
        ids.append(np.full(len(ii), sid, dtype=object))
        II.append(ii)
        JJ.append(jj)
        LV.append(lvl)
    # baseline: every uptrend name (close above a rising 50-day), every base_step-th session
    up = ((c > s50) & (s50 > s50.shift(5))).to_numpy() & elig_np
    step = max(1, int(prm.get("base_step", 5)))
    rows_ok = np.zeros(n, bool)
    rows_ok[warm::step] = True
    bi, bj = np.nonzero(up & rows_ok[:, None])
    if len(bi):
        ids.append(np.full(len(bi), "base:uptrend", dtype=object))
        II.append(bi)
        JJ.append(bj)
        LV.append(S["low10"][bi, bj])
    # same-date uptrend average of the next-open -> close-at-i+H return, for the edge (xs) column
    fwd = (c.shift(-H) / o.shift(-1) - 1).to_numpy(float)
    fu = np.where(up & np.isfinite(fwd), fwd, np.nan)
    base_sum, base_cnt = np.nansum(fu, axis=1), np.isfinite(fu).sum(axis=1)
    if not II:
        return {"ev": pd.DataFrame(), "base_sum": base_sum, "base_cnt": base_cnt}
    sid_a, ii, jj, lvl = np.concatenate(ids), np.concatenate(II), np.concatenate(JJ), np.concatenate(LV)
    ref = C[ii, jj].astype(float)
    bad = ~np.isfinite(lvl) | (lvl >= ref)
    lvl = np.where(bad, S["low10"][ii, jj], lvl)                       # fallback 1: 10-day low
    bad = ~np.isfinite(lvl) | (lvl >= ref)
    lvl = np.where(bad, ref - A[ii, jj], lvl)                          # fallback 2: one ATR under the close
    with np.errstate(invalid="ignore", divide="ignore"):
        plan_risk = ((ref - lvl) / A[ii, jj]).astype(np.float32)       # risk known at the signal close (no entry price yet)
    tlm = lg_time_limits(prm)
    tl_sid = {s_: tlm.get(LG_SETUPS[s_][0], int(prm["horizon"])) for s_ in set(sid_a)}
    hz_ev = np.array([tl_sid[s_] for s_ in sid_a], float)
    exr = lg_exit_rules(prm)
    ex_sid = {s_: exr.get(LG_SETUPS[s_][0], "target") for s_ in set(sid_a)}
    tr_ev = np.array([ex_sid[s_] == "trail" for s_ in sid_a], bool)
    tg_ev = np.where(tr_ev, np.inf, float(prm["tgt"]))
    kind = str(prm.get("trail", "chandelier"))
    ma_np = (c.rolling(int(prm.get("trail_ma", 21)), min_periods=int(prm.get("trail_ma", 21))).mean().to_numpy(np.float32)
             if kind == "ma" and tr_ev.any() else None)
    sp_np = spread_panel({"high": h, "low": l, "close": c}, str(prm.get("spread_m", "ar"))).to_numpy(float)
    spread_ev = sp_np[ii, jj]                                          # estimated at the signal close: known then
    cost_ev = float(prm["cost"])
    if prm.get("cost_mode", "flat") == "spread":
        cost_ev = float(prm["cost"]) + np.where(np.isfinite(spread_ev), spread_ev, np.nanmedian(spread_ev)) / 2 * 1e4
    lab = lg_label(O, Hh, L, C, A, ii, jj, lvl, prm["mode"], int(prm["win"]), tg_ev, hz_ev,
                   float(prm["cap"]), 0.5, cost_ev, trail=tr_ev, trail_kind=kind,
                   trail_k=float(prm.get("trail_k", 3.0)), ma=ma_np, mark_open=bool(prm.get("mark_open", False)))
    out = pd.DataFrame({"setup": sid_a, "ticker": np.asarray(cols)[jj], "i": ii, "date": idx[ii],
                        "status": lab["status"], "outcome": lab["outcome"], "entry": lab["entry"], "stop": lab["stop"],
                        "target": lab["target"], "exit_px": lab["exit"], "risk": lab["risk"], "r": lab["r"],
                        "ret": lab["ret"], "mfe_r": lab["mfe_r"], "mae_r": lab["mae_r"], "hold": lab["hold"],
                        "capped": lab["capped"], "fwd": fwd[ii, jj],
                        "exit_date": pd.DatetimeIndex(idx[np.clip(lab["exit_i"], 0, n - 1)]).where(lab["exit_i"] >= 0)})
    with np.errstate(invalid="ignore", divide="ignore"):
        out["risk_atr"] = (lab["risk"] / A[ii, jj]).astype(np.float32)
    out["plan_risk_atr"] = plan_risk
    out["spread_bp"] = (spread_ev * 1e4).astype(np.float32)
    out["cost_bp"] = (np.broadcast_to(np.asarray(cost_ev, float), (len(ii),)) * 1.0).astype(np.float32)
    out["tlimit"] = hz_ev.astype(np.int16)
    out["exit_rule"] = np.where(tr_ev, "trail", "target")
    for k, arr in F.items():
        out[k] = arr[ii, jj]
    return {"ev": out, "base_sum": base_sum, "base_cnt": base_cnt}


def lg_spy_context(spy: Optional[pd.Series], clim: Optional[Dict[str, Any]], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """SPY cycle (50/200-day), SPY 20-day return and the climate chip on each date."""
    out = pd.DataFrame(index=dates)
    if spy is not None and len(spy):
        s50, s200 = spy.rolling(50, min_periods=50).mean(), spy.rolling(200, min_periods=200).mean()
        a200, a50 = spy > s200, spy > s50
        code = np.select([a200 & a50, a200 & ~a50, ~a200 & ~a50, ~a200 & a50], [0, 1, 2, 3], default=-1)
        cyc = pd.Series(np.where(s200.notna(), code, -1), index=spy.index)
        out["spy_cycle"] = [LG_CYCLE[k] if k >= 0 else "" for k in cyc.reindex(dates, method="ffill").fillna(-1).astype(int)]
        out["spy_r20"] = ((spy / spy.shift(20) - 1) * 100).reindex(dates, method="ffill").to_numpy()
    else:
        out["spy_cycle"], out["spy_r20"] = "", np.nan
    try:
        st_ = clim["hist"]["sticky"] if clim else None
        out["climate"] = st_.reindex(dates, method="ffill").fillna("").astype(str).to_numpy() if st_ is not None else ""
    except Exception:
        out["climate"] = ""
    f = (clim or {}).get("f")                              # the Market > Climate inputs, as of each date
    for k_ in LG_CLIM_COLS:
        try:
            out[k_] = f[k_].reindex(dates, method="ffill").to_numpy(float) if f is not None and k_ in f else np.nan
        except Exception:
            out[k_] = np.nan
    try:
        hv = clim["lab"]["hmm_vol"] if clim and "lab" in clim else None
        out["hmm_vol"] = hv.reindex(dates, method="ffill").fillna("").astype(str).to_numpy() if hv is not None else ""
    except Exception:
        out["hmm_vol"] = ""
    gf = (clim or {}).get("ilm")                           # Market > Climate, Ilmanen lens, as of each date
    for k_ in ILM_LEDGER_NUM:
        try:
            out[k_] = gf[k_].reindex(dates, method="ffill").to_numpy(float) if gf is not None and k_ in gf else np.nan
        except Exception:
            out[k_] = np.nan
    for k_ in ILM_LEDGER_CAT:
        try:
            out[k_] = gf[k_].reindex(dates, method="ffill").fillna("").astype(str).to_numpy() if gf is not None and k_ in gf else ""
        except Exception:
            out[k_] = ""
    kf = (clim or {}).get("imk")                           # Market > Intermarket, as of each date
    for k_ in IMK_LEDGER_NUM:
        try:
            out[k_] = kf[k_].reindex(dates, method="ffill").to_numpy(float) if kf is not None and k_ in kf else np.nan
        except Exception:
            out[k_] = np.nan
    for k_ in IMK_LEDGER_CAT:
        try:
            out[k_] = kf[k_].reindex(dates, method="ffill").fillna("").astype(str).to_numpy() if kf is not None and k_ in kf else ""
        except Exception:
            out[k_] = ""
    nf = (clim or {}).get("nar")                           # Market > Narratives, as of each date
    for k_ in NAR_LEDGER_NUM:
        try:
            out[k_] = nf[k_].reindex(dates, method="ffill").to_numpy(float) if nf is not None and k_ in nf else np.nan
        except Exception:
            out[k_] = np.nan
    for k_ in NAR_LEDGER_CAT:
        try:
            out[k_] = nf[k_].reindex(dates, method="ffill").fillna("").astype(str).to_numpy() if nf is not None and k_ in nf else ""
        except Exception:
            out[k_] = ""
    return out


def lg_confluence(ev: pd.DataFrame, look: int = 3) -> np.ndarray:
    """For each event: how many distinct setups fired on the same name over the last `look` sessions, itself included
    (reference rows and the ADX duplicate of the fly-by don't count). Only past and same-day signals are used."""
    if not len(ev):
        return np.zeros(0)
    base = ev.loc[~ev["setup"].isin(LG_CONFLUENCE_SKIP), ["ticker", "i", "setup"]]
    active = pd.concat([base.assign(i=base["i"] + w) for w in range(look + 1)], ignore_index=True)
    cnt = active.drop_duplicates().groupby(["ticker", "i"]).size()
    key = pd.MultiIndex.from_arrays([ev["ticker"].to_numpy(), ev["i"].to_numpy()])
    return cnt.reindex(key).fillna(0).to_numpy(np.float32)


def lg_rs_rating(c: pd.DataFrame) -> pd.DataFrame:
    """IBD-style RS rating, 1-99: 0.4*C/C63 + 0.2*C/C126 + 0.2*C/C189 + 0.2*C/C252, ranked across the universe each day."""
    raw = 0.4 * (c / c.shift(63)) + 0.2 * (c / c.shift(126)) + 0.2 * (c / c.shift(189)) + 0.2 * (c / c.shift(252))
    return (raw.rank(axis=1, pct=True) * 98 + 1).astype("float32")


def industry_rs_panels(c: pd.DataFrame, groups: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    """Moskowitz & Grinblatt (1999): industry momentum explains much of stock momentum. For each name and date: its
    group's average IBD-style RS rating ranked across groups (1-99), and the name's own RS rating minus its group's
    average (a leader in a leading group scores high on both). Groups come from resolve_groups (industry, or the theme
    for small industries); names without a group are NaN."""
    rs = lg_rs_rating(c.astype(float))
    g = pd.Series(groups).reindex(c.columns)
    if g.notna().sum() < 10:
        nan_ = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        return {"ind_rs": nan_, "rs_vs_ind": nan_}
    member = rs.loc[:, g.notna().to_numpy()]
    gm = member.T.groupby(g[g.notna()].to_numpy()).mean().T                     # dates x groups
    size = g.value_counts()
    gm = gm.loc[:, [k for k in gm.columns if size.get(k, 0) >= 3]]
    grank = gm.rank(axis=1, pct=True) * 98 + 1
    keys = g.fillna("__none__").to_numpy()
    ind_rs = grank.reindex(columns=keys)
    ind_rs.columns = c.columns
    gmean = gm.reindex(columns=keys)
    gmean.columns = c.columns
    return {"ind_rs": ind_rs.astype("float32"), "rs_vs_ind": (rs - gmean).astype("float32")}


def lg_run(P: Dict[str, pd.DataFrame], spy: Optional[pd.Series], clim: Optional[Dict[str, Any]], fams: Tuple[str, ...],
           setting: str, prm: Dict[str, Any], label: str, progress=None, chunk: int = LG_CHUNK,
           extra: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, Any]:
    """The ledger for one universe: names processed in blocks so a whole-market panel fits in memory.
    `extra` adds name-by-date panels as event features (the list universe passes its alpha composite)."""
    t0 = time.time()
    P = {k: P[k].iloc[-MC_MAX_ROWS:] for k in ("open", "high", "low", "close", "volume", "vwap") if k in P}
    idx = P["close"].index
    cols = list(P["close"].columns)
    cfull = P["close"].astype(float)
    rs_rating = lg_rs_rating(cfull)                        # cross-sectional: needs every name at once
    rs_tf = rs_tf_count(rs_rank_panels(cfull))             # Stocks > RS leaders: time frames in the top 20%
    res_alpha = ((resilience_panels(cfull, spy)["down_alpha"].rank(axis=1, pct=True) * 98 + 1).astype("float32")
                 if spy is not None else None)               # resilience, ranked across the universe that day
    s50 = cfull.rolling(50, min_periods=50).mean()
    with np.errstate(invalid="ignore"):
        breadth50 = ((cfull > s50).sum(axis=1) / s50.notna().sum(axis=1).replace(0, np.nan)).to_numpy(float)
    try:                                                   # the Brief's market condition, with this universe's breadth
        bcond = (brief_cond_series(spy, cfull, P["volume"].astype(float)).to_numpy(object)
                 if spy is not None and len(spy) else np.full(len(idx), "", dtype=object))
    except Exception:
        bcond = np.full(len(idx), "", dtype=object)
    del cfull, s50
    base_sum, base_cnt = np.zeros(len(idx)), np.zeros(len(idx))
    parts = []
    nb = max(1, math.ceil(len(cols) / chunk))
    for b in range(nb):
        cc = cols[b * chunk:(b + 1) * chunk]
        if progress is not None:
            progress.progress(b / nb, text=f"{label}: names {b * chunk + 1}-{b * chunk + len(cc)} of {len(cols)}")
        res = lg_chunk({k: P[k][cc] for k in P}, spy, fams, setting, prm)
        base_sum += res["base_sum"]
        base_cnt += res["base_cnt"]
        if len(res["ev"]):
            parts.append(res["ev"])
    if progress is not None:
        progress.progress(1.0, text=f"{label}: scoring")
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    base_up = pd.Series(np.where(base_cnt > 0, base_sum / np.maximum(base_cnt, 1), np.nan), index=idx)
    if len(ev):
        ev["xs"] = (ev["fwd"].to_numpy() - base_up.to_numpy()[ev["i"].to_numpy()]).astype(float)
        ctx = lg_spy_context(spy, clim, idx)
        for k_ in ctx.columns:
            ev[k_] = ctx[k_].to_numpy()[ev["i"].to_numpy()]
        ev["family"] = ev["setup"].map(lambda s: LG_SETUPS[s][0])
        ev["outcome_txt"] = ev["outcome"].map(LG_OUTCOME).fillna("")
        ev["status_txt"] = ev["status"].map(LG_STATUS)
        ii_ = ev["i"].to_numpy()
        jj_ = pd.Index(cols).get_indexer(ev["ticker"].to_numpy())
        ev["rs_rating"] = rs_rating.to_numpy()[ii_, jj_]
        ev["rs_tf"] = rs_tf.to_numpy()[ii_, jj_]
        ev["res_alpha"] = res_alpha.to_numpy()[ii_, jj_] if res_alpha is not None else np.nan
        ev["breadth50"] = breadth50[ii_].astype(np.float32)
        ev["bcond"] = bcond[ii_]
        ev["n_setups"] = lg_confluence(ev)
        ev["log_dv"] = np.log10(ev["dv20_m"].clip(lower=0.01)).astype(np.float32)
        for k_, pan in (extra or {}).items():
            try:
                pa = pan.reindex(index=idx, columns=cols).to_numpy(float)
                ev[k_] = pa[ii_, jj_].astype(np.float32)
            except Exception:
                ev[k_] = np.nan
    return {"ev": ev, "base_up": base_up, "label": label, "n_names": len(cols), "first": idx[0], "last": idx[-1],
            "secs": time.time() - t0, "prm": dict(prm), "fams": tuple(fams), "setting": setting}


def lg_nw(x: np.ndarray, lags: int) -> Tuple[float, float]:
    """Mean and Newey-West (Bartlett) standard error of a series."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return (float(x.mean()) if n else np.nan), np.nan
    mu = float(x.mean())
    e = x - mu
    s = float(e @ e) / n
    L = int(min(max(lags, 0), n - 1))
    for k in range(1, L + 1):
        s += 2.0 * (1.0 - k / (L + 1.0)) * float(e[k:] @ e[:-k]) / n
    return mu, math.sqrt(max(s, 1e-18) / n)


def lg_bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaN p stays NaN and doesn't count toward the family)."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if not m:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def nyse_holidays(start, end) -> pd.DatetimeIndex:
    """NYSE full-day holidays (rules, not a list): New Year's (Sunday to Monday), MLK, Presidents, Good Friday,
    Memorial, Juneteenth (from 2022), Independence, Labor, Thanksgiving, Christmas (nearest weekday)."""
    from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                        USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)

    class _NYSE(AbstractHolidayCalendar):
        rules = [Holiday("NewYear", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
                 GoodFriday, USMemorialDay, Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01",
                                                    observance=nearest_workday),
                 Holiday("July4", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
                 Holiday("Christmas", month=12, day=25, observance=nearest_workday)]
    return _NYSE().holidays(pd.Timestamp(start), pd.Timestamp(end))


def lg_calendar(dates) -> pd.DataFrame:
    """For each signal date, the entry session (the next trading day) and where it sits: its place in the month
    from the start and from the end, its weekday, and whether it falls in an options-expiration week."""
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if not len(d):
        return pd.DataFrame(index=d)
    lo, hi = d.min() - pd.Timedelta(days=40), d.max() + pd.Timedelta(days=40)
    days = pd.bdate_range(lo, hi)
    days = days[~days.isin(nyse_holidays(lo, hi))]
    pos = days.searchsorted(d, side="right")                       # the next trading day after the signal
    ent = days[np.clip(pos, 0, len(days) - 1)]
    s_ = pd.Series(np.arange(len(days)), index=days)
    per = days.to_period("M")
    first = s_.groupby(per).transform("min")
    last = s_.groupby(per).transform("max")
    from_start = (s_ - first + 1).reindex(ent).to_numpy()
    from_end = (last - s_ + 1).reindex(ent).to_numpy()
    third_fri = pd.DatetimeIndex([pd.Timestamp(y, m_, 15) + pd.Timedelta(days=(4 - pd.Timestamp(y, m_, 15).weekday()) % 7)
                                  for y, m_ in zip(ent.year, ent.month)])
    wk = ent.to_period("W-FRI")
    return pd.DataFrame({"entry_day": ent, "from_start": from_start, "from_end": from_end, "weekday": ent.day_name(),
                         "opex_week": wk == third_fri.to_period("W-FRI")}, index=range(len(d)))


def lg_split_col(ev: pd.DataFrame, split: str) -> Optional[pd.Series]:
    if split in ("tom", "opex", "weekday"):
        K = lg_calendar(ev["date"])
        if split == "tom":
            v = np.where((K["from_end"] <= 4) | (K["from_start"] <= 3), "turn of the month", "rest of the month")
        elif split == "opex":
            v = np.where(K["opex_week"], "options-expiration week", "other weeks")
        else:
            v = K["weekday"].to_numpy()
        return pd.Series(v, index=ev.index)
    if split == "cycle":
        return ev["spy_cycle"].replace("", "n/a")
    if split == "climate":
        return ev["climate"].replace("", "n/a")
    if split == "bcond":
        return (ev["bcond"].astype(str).replace("", "n/a") if "bcond" in ev else pd.Series("n/a", index=ev.index))
    if split in ("gate_parker", "gate_recent"):
        return pd.Series(gate_labels(ev, split.split("_")[1]), index=ev.index)
    col = {"narrative": "nar_tag", "quad": "nar_quad", "curve": "curve_regime", "jump": "nar_jump", "style": "style_tape",
           "imk_confirm": "imk_confirm", "imk_dow": "imk_dow", "imk_flow": "imk_flow", "imk_quad_tape": "imk_quad_tape", "imk_def": "imk_def",
           "signature": "ilm_confirm"}.get(split)
    if col:
        return (ev[col].replace("", "n/a") if col in ev else pd.Series("n/a", index=ev.index))
    if split == "rstf":
        v = ev["rs_tf"] if "rs_tf" in ev else pd.Series(np.nan, index=ev.index)
        return pd.Series(np.select([v >= 4, v >= 2, v >= 0], ["4-5 of 5", "2-3 of 5", "0-1 of 5"], "n/a"), index=ev.index)
    if split == "resil":
        v = ev["res_alpha"] if "res_alpha" in ev else pd.Series(np.nan, index=ev.index)
        return pd.Series(np.select([v > 67, v > 34, v >= 0], ["most resilient third", "middle third", "least resilient third"],
                                   "n/a"), index=ev.index)
    if split == "indrs":
        v = ev["ind_rs"] if "ind_rs" in ev else pd.Series(np.nan, index=ev.index)
        return pd.Series(np.select([v > 67, v > 34, v >= 0], ["leading groups (top third)", "middle third", "lagging groups"],
                                   "n/a"), index=ev.index)
    if split in ("lead_conc", "ga_rule_lead"):
        if "lead_conc_pct" not in ev:
            return pd.Series("n/a (rebuild the ledger)", index=ev.index)
        if split == "lead_conc":
            return ga_entropy_regime(ev["lead_conc_pct"]).set_axis(ev.index)
        top = float(st.session_state.get("lg_ga_top", 0.2))
        rl = ga_rule_labels(ev["ga_gpct"], ev["ga_bucket"], ev["ga_leader"], top)
        short = rl.map({"The rule: RS leader, leading group, R:R 3+": "The rule", "RS leader, other": "Other RS leaders",
                        "Not an RS leader": "Not an RS leader"}).fillna("n/a")
        v = ev["lead_conc_pct"].astype(float)
        half = np.where(v >= 0.5, "narrower leadership than usual", np.where(v < 0.5, "broader leadership than usual", ""))
        lab = short.to_numpy(object) + " · " + half
        return pd.Series(np.where((short.to_numpy() == "n/a") | ~np.isfinite(v.to_numpy()), "n/a", lab), index=ev.index)
    if split in ("ga_rule", "ga_group", "ga_rr"):
        if "ga_gpct" not in ev:
            return pd.Series("n/a (rebuild the ledger)", index=ev.index)
        top = float(st.session_state.get("lg_ga_top", 0.2))
        if split == "ga_rule":
            return ga_rule_labels(ev["ga_gpct"], ev["ga_bucket"], ev["ga_leader"], top)
        if split == "ga_group":
            return ga_group_labels(ev["ga_gpct"], top)
        return ga_rr_labels(ev["ga_bucket"])
    if split == "gapzone":
        v = ev["gap_zone"] if "gap_zone" in ev else pd.Series(np.nan, index=ev.index)
        return pd.Series(np.select([v == 2, v == 1, v == 0, v == -1, v == -2], LG_GAPZONE_LABELS, "n/a"), index=ev.index)
    if split == "body":
        v = ev["body101"] if "body101" in ev else pd.Series(np.nan, index=ev.index)
        return pd.Series(np.select([v >= 0.5, v >= 0, v > -0.5, v >= -1], ["+0.5 to +1: strong close", "0 to +0.5",
                                                                           "-0.5 to 0", "-1 to -0.5: weak close"], "n/a"),
                         index=ev.index)
    if split == "vwap":
        v = ev["vwap_pos"] if "vwap_pos" in ev else pd.Series(np.nan, index=ev.index)
        return pd.Series(np.select([v > 0, v <= 0], ["close above VWAP", "close at or below VWAP"], "n/a"), index=ev.index)
    if split == "aw_state":
        v = ev["aw_state"] if "aw_state" in ev else None
        if v is None:
            return pd.Series("n/a (rebuild the ledger)", index=ev.index)
        return v.map(lambda x: aw_state_label(x) or "n/a")
    if split == "aw_hi":
        if "aw_hi_pos" not in ev:
            return pd.Series("n/a (rebuild the ledger)", index=ev.index)
        v = ev["aw_hi_pos"]
        return pd.Series(np.select([v < -10, v < 0, v < 5, v < 15, v >= 15], ["10%+ under it", "0-10% under it", "0-5% over it",
                                                                            "5-15% over it", "15%+ over it"], "n/a"), index=ev.index)
    if split == "spread":
        v = ev["spread_bp"] if "spread_bp" in ev else pd.Series(np.nan, index=ev.index)
        return pd.Series(np.select([v < 10, v < 30, v < 80, v >= 80], ["under 10 bp", "10-30 bp", "30-80 bp", "80 bp or more"],
                                   "n/a"), index=ev.index)
    if split == "above200":
        return pd.Series(np.where(ev["above200"] == 1, "above 200-day", np.where(ev["above200"] == 0, "below 200-day", "n/a")),
                         index=ev.index)
    if split == "state":
        return ev["mv_state"].map(lambda k: MC_STATES[int(k)] if np.isfinite(k) and 0 <= k < len(MC_STATES) else "n/a")
    if split == "year":
        return ev["date"].dt.year.astype(str)
    return None


# ---- Deflated Sharpe, spreads from daily bars, excursions (MAE / MFE) ------------------------------------------
# Deflated Sharpe Ratio: Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio: Correcting for Selection Bias,
# Backtest Overfitting and Non-Normality". The Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012) is the chance
# the true Sharpe beats a benchmark, given the sample's length, skew and kurtosis; the deflated version sets that
# benchmark to the Sharpe the best of N unskilled trials would show by luck.
# Spreads: Corwin & Schultz (2012) from two days' highs and lows; Abdi & Ranaldo (2017) from the close against the
# day's and the next day's mid-range. Both estimate the stock's bid-ask spread from daily bars alone.
# Excursions: Sweeney's MAE / MFE study ("Maximum Adverse Excursion", 1997) and Faith's edge ratio ("Way of the
# Turtle", 2007), read from the ledger's own trades.

DSR_GAMMA = 0.5772156649015329                     # Euler-Mascheroni
SPREAD_W = 21                                      # trailing sessions for the spread estimate
SPREAD_CAP = 0.05                                  # estimates above 5% of price are treated as noise and capped


def sharpe_stats(x: np.ndarray, se_nw: Optional[float] = None) -> Dict[str, float]:
    """Per-observation Sharpe ratio of a return series, its skew and (non-excess) kurtosis, and the effective number
    of independent observations: sample variance over the Newey-West variance of the mean when that is given, so
    overlapping trades are not counted as independent."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"sr": np.nan, "skew": np.nan, "kurt": np.nan, "n_obs": n, "n_eff": np.nan}
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    if not sd > 0:
        return {"sr": np.nan, "skew": np.nan, "kurt": np.nan, "n_obs": n, "n_eff": np.nan}
    z = (x - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    n_eff = float(n)
    if se_nw is not None and np.isfinite(se_nw) and se_nw > 0:
        n_eff = float(np.clip(sd ** 2 / se_nw ** 2, 2.0, n))
    return {"sr": mu / sd, "skew": skew, "kurt": kurt, "n_obs": n, "n_eff": n_eff}


def psr(sr: float, sr_star: float, n_eff: float, skew: float, kurt: float) -> float:
    """Probabilistic Sharpe Ratio: P(true SR > sr_star) = Phi((SR - SR*) sqrt(n - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2))."""
    if not all(np.isfinite(v) for v in (sr, sr_star, n_eff, skew, kurt)) or n_eff < 2:
        return np.nan
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if den <= 0:
        return np.nan
    return float(_ncdf((sr - sr_star) * math.sqrt(n_eff - 1.0) / math.sqrt(den)))


def expected_max_sr(n_trials: int, var_sr: float) -> float:
    """E[max SR] over n_trials unskilled trials with cross-trial variance var_sr (Bailey & Lopez de Prado 2014, eq. 2):
    sqrt(V) ((1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e)))."""
    if n_trials <= 1 or not np.isfinite(var_sr) or var_sr <= 0:
        return 0.0
    from statistics import NormalDist
    inv = NormalDist().inv_cdf
    n = float(n_trials)
    return float(math.sqrt(var_sr) * ((1 - DSR_GAMMA) * inv(1 - 1 / n) + DSR_GAMMA * inv(1 - 1 / (n * math.e))))


def deflate_table(sb: pd.DataFrame, extra_trials: int = 0, test_mask: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Adds psr (vs zero) and dsr (vs the best-of-N luck benchmark) to a scoreboard with sr / skew / kurt / n_eff.
    N = the tested cells on the board (every setup x split row, not the baseline) plus extra_trials; the cross-trial
    variance of SR comes from those same rows."""
    sb = sb.copy()
    for c_ in ("sr", "skew", "kurt", "n_eff"):
        if c_ not in sb:
            sb[c_] = np.nan
    test = np.ones(len(sb), bool) if test_mask is None else np.asarray(test_mask, bool)
    ok = test & np.isfinite(sb["sr"].to_numpy(float))
    n_tr = int(ok.sum()) + int(max(0, extra_trials))
    v = float(np.var(sb.loc[ok, "sr"].to_numpy(float), ddof=1)) if ok.sum() >= 2 else np.nan
    sr_star = expected_max_sr(n_tr, v)
    sb["psr"] = [psr(a, 0.0, n, s, k) for a, n, s, k in zip(sb["sr"], sb["n_eff"], sb["skew"], sb["kurt"])]
    sb["dsr"] = [psr(a, sr_star, n, s, k) if t else np.nan
                 for a, n, s, k, t in zip(sb["sr"], sb["n_eff"], sb["skew"], sb["kurt"], test)]
    sb.attrs["dsr_trials"], sb.attrs["dsr_sr_star"], sb.attrs["dsr_var"] = n_tr, sr_star, v
    return sb


def spread_corwin_schultz(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, w: int = SPREAD_W) -> pd.DataFrame:
    """Corwin-Schultz (2012) high-low spread, as a fraction of price, averaged over the last w two-day pairs ending at
    each date (pairs (t-1, t), so nothing after t is used). Overnight adjustment: when day t's range sits wholly above
    or below the prior close, it is shifted to touch it. Negative two-day estimates count as zero (the paper's rule)."""
    h, l, c = (x.astype(float) for x in (h, l, c))
    pc = c.shift(1)
    up = (l - pc).clip(lower=0)                         # gap up: the whole day above the prior close
    dn = (pc - h).clip(lower=0)                         # gap down
    h2, l2 = h - up + dn, l - up + dn                   # only the second day of each pair is shifted (the paper's rule)
    h1, l1 = h.shift(1), l.shift(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.log(h2 / l2) ** 2 + np.log(h1 / l1) ** 2
        gam = np.log(np.maximum(h2, h1) / np.minimum(l2, l1)) ** 2
        k = 3 - 2 * math.sqrt(2)
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gam / k)
        s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    s = s.where(np.isfinite(s)).clip(lower=0)
    return s.rolling(w, min_periods=max(5, w // 2)).mean().clip(upper=SPREAD_CAP)


def spread_abdi_ranaldo(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, w: int = SPREAD_W) -> pd.DataFrame:
    """Abdi-Ranaldo (2017) close-high-low spread, as a fraction of price: S^2 = 4 E[(c_t - eta_t)(c_t - eta_t+1)], with
    c the log close and eta the log mid-range. Pairs (t-1, t) over the last w sessions ending at each date; a negative
    window average gives zero."""
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.log(c.astype(float))
        eta = (np.log(h.astype(float)) + np.log(l.astype(float))) / 2
        prod = (lc.shift(1) - eta.shift(1)) * (lc.shift(1) - eta)
        s2 = 4 * prod.rolling(w, min_periods=max(5, w // 2)).mean()
    return np.sqrt(s2.clip(lower=0)).clip(upper=SPREAD_CAP)


def spread_panel(P: Dict[str, pd.DataFrame], method: str = "ar", w: int = SPREAD_W) -> pd.DataFrame:
    h, l, c = P["high"], P["low"], P["close"]
    if method == "cs":
        return spread_corwin_schultz(h, l, c, w)
    if method == "avg":
        return (spread_corwin_schultz(h, l, c, w) + spread_abdi_ranaldo(h, l, c, w)) / 2
    return spread_abdi_ranaldo(h, l, c, w)


def lg_cell(sid: str, lab: str, g: pd.DataFrame, horizon: int, cutoff: pd.Timestamp) -> Dict[str, Any]:
    done = g[g["status"] == 0]
    tried = int(g["status"].isin([0, 1, 2]).sum())
    row = {"setup_id": sid, "family": LG_SETUPS[sid][0], "setup": LG_SETUPS[sid][1], "split": lab,
           "events": len(done), "fill": len(done) / tried if tried else np.nan}
    if not len(done):
        return {**row, "dates": 0}
    dm = done.groupby("date")[["r", "xs"]].mean().sort_index()
    hold75 = int(np.nanpercentile(done["hold"], 75)) if "hold" in done and done["hold"].notna().any() else horizon
    mu_r, se_r = lg_nw(dm["r"].to_numpy(), max(int(horizon), hold75))       # trades overlap for as long as they are held
    mu_x, se_x = lg_nw(dm["xs"].to_numpy(), horizon)
    disc, hold = dm[dm.index < cutoff], dm[dm.index >= cutoff]
    md_, sd_ = lg_nw(disc["xs"].to_numpy(), horizon)
    mh_, sh_ = lg_nw(hold["xs"].to_numpy(), horizon)
    r = done["r"].to_numpy(float)
    top = np.sort(r)[::-1][:max(1, int(math.ceil(0.05 * len(r))))]
    tot = float(np.nansum(r))
    oc = done["outcome"].to_numpy()
    shp = sharpe_stats(dm["r"].to_numpy(), se_r)          # se_r: Newey-West s.e. of the mean, so n_eff counts overlap
    return {**row, "dates": len(dm), "sr": shp["sr"], "skew": shp["skew"], "kurt": shp["kurt"], "n_eff": shp["n_eff"],
            "hit": float((oc == 0).mean()), "stop_rate": float((oc == 1).mean()),
            "time_rate": float((oc == 2).mean()), "trail_rate": float((oc == 3).mean()), "open_rate": float((oc == 4).mean()),
            "er": float(np.nanmean(r)), "er_date": mu_r, "se_r": se_r,
            "t_r": mu_r / se_r if se_r and np.isfinite(se_r) and se_r > 0 else np.nan,
            "xs": mu_x, "se_xs": se_x, "t_xs": mu_x / se_x if se_x and np.isfinite(se_x) and se_x > 0 else np.nan,
            "xs_disc": md_, "t_disc": md_ / sd_ if sd_ and np.isfinite(sd_) and sd_ > 0 else np.nan,
            "xs_hold": mh_, "t_hold": mh_ / sh_ if sh_ and np.isfinite(sh_) and sh_ > 0 else np.nan,
            "n_hold": len(hold), "tail5": float(top.sum() / tot) if tot > 0 else np.nan,
            "med_ret": float(np.nanmedian(done["ret"])), "hold_med": float(np.median(done["hold"])),
            "capped": float(done["capped"].mean())}


def lg_verdict(r: pd.Series, min_dates: int = 30, min_events: int = 40) -> Tuple[str, str]:
    if r["setup_id"] == "base:uptrend":
        return "BASELINE", "What any uptrend name earned with the same stop, target and time limit."
    if _n(r.get("dates"), 0) < min_dates or _n(r.get("events"), 0) < min_events:
        return "THIN", f"{int(_n(r.get('events'), 0))} trades on {int(_n(r.get('dates'), 0))} dates: too few to judge."
    t, q = _n(r.get("t_xs"), np.nan), _n(r.get("q"), np.nan)
    er, xh = _n(r.get("er_date"), np.nan), _n(r.get("xs_hold"), np.nan)
    bits = [f"edge t {t:+.1f}", f"q {q:.2f}" if np.isfinite(q) else "q n/a", f"E[R] {er:+.2f} after costs",
            f"holdout edge {xh * 100:+.2f}%" if np.isfinite(xh) else "no holdout trades"]
    qn = _n(r.get("q_neg"), np.nan)
    if np.isfinite(t) and t <= -2.0 and np.isfinite(qn) and qn <= 0.10 and np.isfinite(xh) and xh < 0:
        return "NEGATIVE", ("Reliably worse than a random uptrend name (lower-tail q {:.2f}, holdout agrees): ".format(qn)
                            + ", ".join(bits) + ".")
    pos_hold = np.isfinite(xh) and xh > 0
    if np.isfinite(t) and t >= 3.0 and np.isfinite(q) and q <= 0.10 and pos_hold and er > 0:
        return "PROVEN", "Clears t >= 3, q <= 0.10, the holdout agrees and it pays after costs: " + ", ".join(bits) + "."
    if np.isfinite(t) and t >= 2.0 and pos_hold and er > 0:
        return "PROMISING", "Positive edge that hasn't cleared the t >= 3 / q <= 0.10 bar: " + ", ".join(bits) + "."
    return "NOISE", "No edge over the uptrend baseline that survives the checks: " + ", ".join(bits) + "."


def lg_score(ev: pd.DataFrame, split: str, hold_frac: float, horizon: int,
             extra_trials: int = 0) -> Tuple[pd.DataFrame, Optional[pd.Timestamp]]:
    if ev is None or not len(ev) or not (ev["status"] == 0).any():
        return pd.DataFrame(), None
    done = ev[ev["status"] == 0]
    ud = np.sort(done["date"].unique())
    cutoff = pd.Timestamp(ud[min(len(ud) - 1, int(len(ud) * (1 - hold_frac)))])
    sc = lg_split_col(ev, split)
    sc_np = sc.to_numpy(object) if sc is not None else None
    gi = ev.groupby("setup", sort=False).indices
    rows = []
    for sid in [s for s in LG_SETUPS if s in gi]:
        pos = gi[sid]
        g = ev.iloc[pos]
        rows.append(lg_cell(sid, "all", g, horizon, cutoff))
        if sc_np is not None:
            labs = sc_np[pos]
            for lab in sorted(set(labs)):
                rows.append(lg_cell(sid, str(lab), g[labs == lab], horizon, cutoff))
    sb = pd.DataFrame(rows)
    for col_ in ("t_xs", "er_date", "xs_hold", "dates", "events", "se_xs"):
        if col_ not in sb:
            sb[col_] = np.nan
    test = (sb["setup_id"] != "base:uptrend").to_numpy()
    tx = sb["t_xs"].to_numpy(float)
    p = np.where(test & np.isfinite(tx), 1.0 - _ncdf(tx), np.nan)
    sb["p"] = p
    sb["q"] = lg_bh(p)                                      # one-sided: the setup beats the uptrend baseline
    sb["q_neg"] = lg_bh(np.where(test & np.isfinite(tx), _ncdf(tx), np.nan))   # ...or reliably trails it
    for col_ in ("xs", "se_xs", "t_xs", "xs_disc", "t_disc", "xs_hold", "t_hold"):
        if col_ in sb:                                      # the baseline's edge over itself is zero by construction
            sb.loc[~test, col_] = np.nan
    base = sb[sb["setup_id"] == "base:uptrend"].set_index("split")["er_date"]
    sb["er_vs_base"] = sb["er_date"] - sb["split"].map(base)
    sb = deflate_table(sb, extra_trials, test)              # Deflated Sharpe: every tested cell on the board is a trial
    vv = [lg_verdict(r) for _, r in sb.iterrows()]
    sb["verdict"], sb["why"] = [a for a, _ in vv], [b for _, b in vv]
    return sb, cutoff


def lg_verdict_map(sb: pd.DataFrame, setting: str, label: str, prm: Dict[str, Any]) -> Dict[str, Any]:
    allr = sb[sb["split"] == "all"]
    return {"asof": date.today().isoformat(), "universe": label, "setting": setting,
            "params": {**{k: prm[k] for k in ("mode", "tgt", "horizon", "cost", "cooldown")},
                       "time_limits": lg_time_limits(prm)},
            "verdicts": {r["setup_id"]: {"verdict": r["verdict"], "events": int(_n(r.get("events"), 0)),
                                         "er": _n(r.get("er_date"), np.nan), "xs": _n(r.get("xs"), np.nan),
                                         "t": _n(r.get("t_xs"), np.nan), "q": _n(r.get("q"), np.nan)}
                         for _, r in allr.iterrows()}}


# ---- survivorship-free market universe -----------------------------------------

def lg_cs_all(key: str) -> Tuple[set, set]:
    """Active and delisted US common stocks (type CS) from /v3/reference/tickers; cached a week."""
    path = CACHE_DIR / "cs_tickers_all.json"
    cached = disk_json(path, {}) or {}
    if (cached.get("date") and (date.today() - date.fromisoformat(cached["date"])).days < 7
            and cached.get("active")):
        return set(cached["active"]), set(cached.get("inactive") or [])
    act = common_stock_set(key)
    rows = massive_get_all("/v3/reference/tickers", {"market": "stocks", "type": "CS", "active": "false", "limit": 1000},
                           key, max_pages=80)
    ina = sorted({r.get("ticker") for r in rows if r.get("ticker")})
    if act:
        atomic_write_json(path, {"date": date.today().isoformat(), "active": sorted(act), "inactive": ina})
    return set(act), set(ina)


def lg_split_reused(P: Dict[str, pd.DataFrame], max_gap: int = 20, min_len: int = 120) -> Dict[str, pd.DataFrame]:
    """A ticker that disappears for more than max_gap sessions and comes back is usually a reused symbol (a new
    company). Keep the latest run under the ticker and earlier runs as TICKER~1, ~2 so indicators don't splice
    two companies together."""
    c = P["close"].to_numpy()
    extra = {k: {} for k in P}
    blank = []
    for j, tk in enumerate(P["close"].columns):
        iv = np.flatnonzero(np.isfinite(c[:, j]))
        if len(iv) < 2:
            continue
        br = np.flatnonzero(np.diff(iv) > max_gap)
        if not len(br):
            continue
        starts = np.r_[iv[0], iv[br + 1]]
        ends = np.r_[iv[br], iv[-1]]
        for s_no, (a, b) in enumerate(zip(starts[:-1], ends[:-1]), 1):
            if b - a + 1 >= min_len:
                for k in P:
                    col = np.full(len(c), np.nan, dtype=np.float32)
                    col[a:b + 1] = P[k].iloc[a:b + 1, j].to_numpy(np.float32)
                    extra[k][f"{tk}~{s_no}"] = col
        blank.append((j, starts[-1]))
    out = {}
    for k in P:
        arr = P[k].to_numpy(np.float32, copy=True)
        for j, s0 in blank:
            arr[:s0, j] = np.nan
        df = pd.DataFrame(arr, index=P[k].index, columns=P[k].columns)
        if extra[k]:
            df = pd.concat([df, pd.DataFrame(extra[k], index=P[k].index)], axis=1)
        out[k] = df
    return out


def lg_market_panel(n_sessions: int, key: str, min_price: float, min_dv_m: float, progress=None) -> Optional[Dict[str, Any]]:
    """Every US common stock, delisted names included, from Massive grouped daily bars (cached on disk, shared
    with Market > Breadth). Names that never reach the price or dollar-volume floor are dropped up front; the
    floors are applied again per event, on data known at the time."""
    try:
        act, ina = lg_cs_all(key)
    except Exception:
        act, ina = set(), set()
    cs = act | ina
    end = last_completed_session()
    days = _session_days(int(n_sessions * 1.05) + 10, end)
    tid: Dict[str, int] = {}
    per_day: Dict[date, Tuple[np.ndarray, np.ndarray]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(grouped_day, d, key): d for d in days}
        for i, f in enumerate(as_completed(futs), 1):
            d = futs[f]
            try:
                df = f.result()
            except Exception:
                df = pd.DataFrame()
            if len(df) and {"open", "high", "low", "close", "volume"} <= set(df.columns):
                if cs:
                    df = df[df["ticker"].isin(cs)]
                else:
                    df = df[df["ticker"].astype(str).str.fullmatch(r"[A-Z]{1,5}")]
                tks = df["ticker"].astype(str).to_numpy()
                codes = np.fromiter((tid.setdefault(t, len(tid)) for t in tks), dtype=np.int64, count=len(tks))
                per_day[d] = (codes, df[["open", "high", "low", "close", "volume"]].to_numpy(np.float32))
            if progress is not None and i % 20 == 0:
                progress.progress(i / len(days), text=f"Grouped daily bars {i}/{len(days)}")
    dts = sorted(per_day)[-int(n_sessions):]
    if len(dts) < LG_WARMUP + 60:
        return None
    nt = len(tid)
    mx_px, mx_dv, cnt = np.zeros(nt), np.zeros(nt), np.zeros(nt)
    for d in dts:
        codes, a = per_day[d]
        np.maximum.at(mx_px, codes, np.nan_to_num(a[:, 3]))
        np.maximum.at(mx_dv, codes, np.nan_to_num(a[:, 3] * a[:, 4]))
        np.add.at(cnt, codes, 1)
    keep = np.flatnonzero((mx_px >= min_price) & (mx_dv >= min_dv_m * 1e6) & (cnt >= 120))
    names = np.array(sorted(tid, key=tid.get), dtype=object)[keep]
    pos = np.full(nt, -1)
    pos[keep] = np.arange(len(keep))
    arr = np.full((5, len(dts), len(keep)), np.nan, dtype=np.float32)
    for r, d in enumerate(dts):
        codes, a = per_day[d]
        m = pos[codes] >= 0
        arr[:, r, pos[codes[m]]] = a[m].T
    per_day.clear()
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dts])
    P = {k: pd.DataFrame(arr[n_], index=idx, columns=names) for n_, k in enumerate(("open", "high", "low", "close", "volume"))}
    del arr
    P = lg_split_reused(P)
    lastv = P["close"].notna().to_numpy()[::-1].argmax(axis=0)
    gone = set(P["close"].columns[lastv > 5])
    return {"P": P, "gone": gone, "n_cs": len(cs), "n_inactive": len(ina),
            "label": f"Whole market: {P['close'].shape[1]:,} US common stocks, {len(gone):,} delisted or gone"}


def lg_demo_market(bars: Dict[str, pd.DataFrame], n_extra: int = 120, seed: int = 11) -> Dict[str, Any]:
    """Demo stand-in for the whole market: your demo names plus synthetic names that fail (slide 55-85% and
    delist) or get bought out, so the survivorship comparison has something to show."""
    rng = np.random.default_rng(seed)
    out = {tk: df for tk, df in bars.items()}
    gone = set()
    for k in range(n_extra):
        tk = f"ZD{k:03d}"
        df = _demo_daily(tk, UNIVERSE_DAYS).copy()
        n = len(df)
        cut = int(rng.uniform(0.45, 0.97) * n)
        path = np.ones(n)
        if rng.random() < 0.7:
            span = int(rng.integers(60, 200))
            s0 = max(1, cut - span)
            path[s0:cut] = np.exp(np.linspace(0, np.log(1 - rng.uniform(0.55, 0.85)), cut - s0))
        else:
            path[cut - 1:] = 1 + rng.uniform(0.25, 0.45)
        for col in ("open", "high", "low", "close", "vwap"):
            df[col] = df[col].to_numpy() * path
        out[tk] = df.iloc[:cut]
        gone.add(tk)
    P = panel_from_bars(out)
    return {"P": {k: P[k] for k in ("open", "high", "low", "close", "volume")}, "gone": gone, "n_cs": len(out),
            "n_inactive": len(gone), "label": f"Demo market: {len(out)} names, {len(gone)} synthetic delistings"}


def _lg_market_ok(cfg) -> Tuple[bool, str]:
    if cfg["source"] == "massive" and cfg["key"]:
        return True, "massive"
    if cfg["source"] == "demo":
        return True, "demo"
    return False, ("The whole-market universe needs Massive grouped daily bars (or Demo for a synthetic stand-in). "
                   "Yahoo can't list delisted names, so it would just rebuild the survivorship bias.")


def expectancy_map(pts: pd.DataFrame, color_col: str, domain: List[str], colors: List[str], title: str,
                   label_col: str = "setup", show_label: Optional[pd.Series] = None, height: int = 420):
    """Win rate against payoff ratio over the breakeven curve p = 1 / (1 + b). A relationship between two measures
    is a scatter (CFA); a ratio goes on a log axis (CMT). Above the curve = positive expectancy. The view is zoomed
    to the points, with the curve drawn across it."""
    d = pts.copy()
    d["payoff"] = d["payoff"].replace([np.inf], 10.0).clip(0.2, 10.0)
    d = d.dropna(subset=["payoff", "win"])
    if d.empty:
        return None
    lo = max(0.2, float(d["payoff"].min()) / 1.6)
    hi = min(10.0, float(d["payoff"].max()) * 1.6)
    if hi / lo < 3:
        mid = math.sqrt(lo * hi)
        lo, hi = max(0.2, mid / 1.8), min(10.0, mid * 1.8)
    ylo = max(0.0, math.floor((float(d["win"].min()) - 0.12) * 10) / 10)
    yhi = min(1.0, math.ceil((float(d["win"].max()) + 0.12) * 10) / 10)
    b = np.exp(np.linspace(math.log(lo), math.log(hi), 120))
    curve = pd.DataFrame({"payoff": b, "be": 1.0 / (1.0 + b), "top": yhi, "bot": ylo})
    curve["be_a"] = curve["be"].clip(ylo, yhi)                 # the shaded areas stop at the frame; the line runs off it
    ticks = [t for t in (0.25, 0.33, 0.5, 0.67, 1, 1.5, 2, 3, 4, 6, 8) if lo <= t <= hi]
    xs = alt.Scale(type="log", domain=[lo, hi], nice=False)
    ys = alt.Scale(domain=[ylo, yhi], nice=False)
    x = alt.X("payoff:Q", scale=xs, title="Payoff ratio: average win / average loss (log scale)", axis=alt.Axis(values=ticks))
    good = alt.Chart(curve).mark_area(color=C_GREEN, opacity=0.07).encode(
        x=x, y=alt.Y("be_a:Q", scale=ys, title="Win rate", axis=alt.Axis(format="%")), y2="top:Q")
    bad = alt.Chart(curve).mark_area(color=C_RED, opacity=0.05).encode(x=x, y="be_a:Q", y2="bot:Q")
    line = alt.Chart(curve).mark_line(color=C_MUTED, strokeWidth=1.4, clip=True).encode(
        x=x, y="be:Q", tooltip=[alt.Tooltip("payoff:Q", format=".2f"), alt.Tooltip("be:Q", format=".0%", title="breakeven")])
    tips = [label_col, color_col, alt.Tooltip("n:Q", format=",.0f", title="trades"), alt.Tooltip("win:Q", format=".0%", title="win rate"),
            alt.Tooltip("be_win:Q", format=".0%", title="breakeven"), alt.Tooltip("payoff:Q", format=".2f"),
            alt.Tooltip("er:Q", format="+.2f", title="E[R]"), alt.Tooltip("kelly_shrunk:Q", format=".1%", title="Kelly, shrunk")]
    tips = [t for t in tips if (t in d.columns if isinstance(t, str) else t.to_dict().get("field") in d.columns)]
    dots = alt.Chart(d).mark_circle(opacity=0.85, stroke=C_BG, strokeWidth=0.6).encode(
        x=alt.X("payoff:Q", scale=xs), y=alt.Y("win:Q", scale=ys),
        size=alt.Size("n:Q", scale=alt.Scale(range=[40, 600]), legend=None),
        color=alt.Color(f"{color_col}:N", scale=alt.Scale(domain=domain, range=colors), legend=alt.Legend(orient="top", title=None)),
        tooltip=tips)
    layers = [good, bad, line, dots]
    lab = d[show_label.reindex(d.index).fillna(False).astype(bool)] if show_label is not None else d.iloc[0:0]
    if len(lab):
        lab = place_labels(lab, d, lo, hi, ylo, yhi, label_col, height)
        for (dx_, dy_, al_), part in lab.groupby(["dx", "dy", "align"]):
            layers.append(alt.Chart(part).mark_text(dx=int(dx_), dy=int(dy_), align=al_, color=C_TEXT, fontSize=10).encode(
                x=alt.X("payoff:Q", scale=xs), y=alt.Y("win:Q", scale=ys), text=f"{label_col}:N"))
    return _alt(alt.layer(*layers).properties(title=title), height)


def place_labels(lab: pd.DataFrame, allpts: pd.DataFrame, lo: float, hi: float, ylo: float, yhi: float, label_col: str,
                 height: int, width: float = 900.0) -> pd.DataFrame:
    """Greedy label placement on the expectancy map: for each label in turn, the first of a few offsets whose text box
    clears the labels already placed and every dot (positions estimated for a ~900 px plot)."""
    W, Hh = width, max(height - 90, 120)
    px = lambda b: (math.log(b) - math.log(lo)) / (math.log(hi) - math.log(lo)) * W
    py = lambda w: (yhi - w) / max(yhi - ylo, 1e-9) * Hh
    dots = [(px(b), py(w)) for b, w in zip(allpts["payoff"], allpts["win"])]
    cands = [(10, -12, "left"), (10, 16, "left"), (-10, -12, "right"), (-10, 16, "right"), (10, -28, "left"),
             (-10, 32, "right"), (10, 32, "left"), (-10, -28, "right")]
    boxes, out = [], []

    def hit(bx):
        x0, y0, x1, y1 = bx
        if any(not (x1 < a0 or x0 > a1 or y1 < b0 or y0 > b1) for a0, b0, a1, b1 in boxes):
            return True
        return any(x0 - 7 < dx < x1 + 7 and y0 - 7 < dy < y1 + 7 for dx, dy in dots)

    for _, r in lab.iterrows():
        x, y = px(r["payoff"]), py(r["win"])
        tw = 5.9 * len(str(r[label_col]))
        pick = cands[0]
        for dx, dy, al in cands:
            x0 = x + dx if al == "left" else x + dx - tw
            bx = (x0, y + dy - 7, x0 + tw, y + dy + 7)
            if x0 >= -40 and x0 + tw <= W + 160 and not hit(bx):
                pick = (dx, dy, al)
                break
        dx, dy, al = pick
        x0 = x + dx if al == "left" else x + dx - tw
        boxes.append((x0, y + dy - 7, x0 + tw, y + dy + 7))
        out.append(pick)
    return lab.assign(dx=[o[0] for o in out], dy=[o[1] for o in out], align=[o[2] for o in out])


def _exp_hist(g: pd.DataFrame, title: str):
    h = g.assign(R=g["r"].clip(-3, 8), side=np.where(g["r"] > 0, "win", "loss"))
    bars_ = alt.Chart(h).mark_bar(opacity=0.85).encode(
        x=alt.X("R:Q", bin=alt.Bin(step=0.25, extent=[-3, 8]), title="R per trade (clipped at -3 and +8)"),
        y=alt.Y("count():Q", title="trades"),
        color=alt.Color("side:N", scale=alt.Scale(domain=["win", "loss"], range=[C_GREEN, C_RED]), legend=None),
        tooltip=[alt.Tooltip("count():Q", title="trades")])
    mu, med = float(g["r"].mean()), float(g["r"].median())
    refs = pd.DataFrame({"x": [mu, med], "what": [f"mean {mu:+.2f}R", f"median {med:+.2f}R"]})
    rules = alt.Chart(refs).mark_rule(strokeDash=[4, 3], strokeWidth=1.6).encode(
        x="x:Q", color=alt.Color("what:N", scale=alt.Scale(range=[C_ACCENT, C_TEXT]), legend=alt.Legend(orient="top", title=None)))
    return _alt(alt.layer(bars_, rules).resolve_scale(color="independent").properties(title=title), 280)


def _exp_growth(r: np.ndarray, marks: Dict[str, float], title: str):
    top = max([v for v in marks.values() if np.isfinite(v)] + [0.02]) * 1.6
    fs = np.linspace(0, min(0.95, top), 160)
    g = np.array([growth_rate(r, f) for f in fs])
    d = pd.DataFrame({"f": fs, "g": g}).replace([np.inf, -np.inf], np.nan).dropna()
    if d.empty:
        return None
    line = alt.Chart(d).mark_line(color=C_ACCENT, strokeWidth=2).encode(
        x=alt.X("f:Q", title="stake: share of equity lost at a full 1R stop", axis=alt.Axis(format="%")),
        y=alt.Y("g:Q", title="expected log growth per trade"), tooltip=[alt.Tooltip("f:Q", format=".1%"), alt.Tooltip("g:Q", format="+.4f")])
    m = pd.DataFrame([{"f": v, "stake": k} for k, v in marks.items() if np.isfinite(v) and v > 0])
    rules = alt.Chart(m).mark_rule(strokeDash=[4, 3], strokeWidth=1.5).encode(
        x="f:Q", color=alt.Color("stake:N", scale=alt.Scale(domain=list(m["stake"]), range=[
            {"full Kelly": C_GREEN, "half Kelly": C_BLUE, "2x Kelly": C_RED}.get(k_, C_TEXT) for k_ in m["stake"]]),
                                 legend=alt.Legend(orient="top", title=None, columns=2)), tooltip=["stake", alt.Tooltip("f:Q", format=".2%")])
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color=C_MUTED).encode(y="y:Q")
    return _alt(alt.layer(line, rules, zero).properties(title=title), 280)


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
#  30-MINUTE PIVOTS: Stocks > 30-min pivots. The dashboard finds the section (a daily setup); this finds the seat: a
#  30-minute entry with a tight stop, cut the same day if it isn't working (Martin Luk: losers cut fast), otherwise
#  breakeven overnight and the playbook's trim and trail. Daily setups, known at the prior close:
#    pocket pivot (Morales & Kacher): an up day on more volume than any down day of the prior 10 sessions, at the
#      10-day (not more than pp_band% over it) or bouncing off the 50-day, in an uptrend; eligible for pp_look sessions
#      while the close stays within pp_band% of the 10-day
#    8-week EMA pocket (the War Room's / @1ChartMaster's): close -3% to +6% around a rising 8-week EMA (point in time:
#      the forming week's EMA from today's close and the last completed week's EMA)
#    any uptrend name (the baseline): close over a rising 50-day, sampled every base_step sessions
#  30-minute triggers, regular session, first one of the day:
#    pivot30: pivot_scanner.py's PIVOT: 3+ red 30m bars, a green pivot bar, a bar closing over the pivot's high; in at
#      the next bar's open, stop at the pivot bar's low
#    pp30: an intraday pocket pivot: a green 30m bar (over the prior close, closing in its upper half) whose volume,
#      against the same half-hour's usual volume, beats every red bar's of the prior 10; bought on a stop over its high,
#      stop at its low
#    fh: pivot_scanner.py's RANGE_BREAK: a bar after 10:30 closing over the first hour's high on 1.3x+ the average
#      volume of the last 20 bars; in at the next bar's open, stop at the first hour's low
#  and "open": the ballpark entry for comparison: the session's open, stop under the low of the prior 3 sessions.
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
PV_CACHE = Path(os.getenv("LAB_PV_CACHE") or (HERE / "data" / "pv_cache"))
PV_CTX = {"pp": "Pocket pivot", "e8": "8-week EMA pocket", "any": "Any uptrend name (baseline)"}
PV_TRIG = {"pivot30": "30m pivot (War Room)", "pp30": "30m pocket pivot", "fh": "First-hour range break",
           "open": "Next open, stop under the 3-day low (ballpark)"}
PV_DEFAULTS = {"pvx_years": 2, "pvx_pp_band": 4.0, "pvx_pp_look": 3, "pvx_e8_lo": -3.0, "pvx_e8_hi": 6.0,
               "pvx_streak": 3, "pvx_pp30_n": 10, "pvx_fh_rvol": 1.3, "pvx_min_risk": 0.2, "pvx_max_risk_atr": 1.5,
               "pvx_cd": 5, "pvx_base_step": 5, "pvx_cost": 5.0, "pvx_hold": 60, "pvx_n_today": 40}
PV_SLOTS = 13                               # 9:30 ... 15:30 bars
PV_PROFILE = np.array([2.2, 1.4, 1.1, 0.9, 0.8, 0.75, 0.7, 0.7, 0.75, 0.8, 0.9, 1.1, 1.6])   # demo half-hour volume shape
PV_OUTCOMES = {"stop_d1": "stopped on day 1", "cut_d1": "cut at day 1's close", "stop": "stopped later",
               "trail": "trailed out", "signal": "exit signal", "time": "time limit", "open": "still open"}
PV_MIN_DATES = 30


class PvClient(OdClient):
    """Adjusted 30-minute bars from Massive, cached per half-year under data/pv_cache (the current half-year is
    fetched again as it grows)."""

    def __init__(self, key: str, cache: Path = PV_CACHE, offline: bool = False):
        super().__init__(key, cache, offline)

    def m30(self, t: str, start: date, end: date) -> pd.DataFrame:
        parts = []
        for a, b in od_half_years(start, end):
            path = f"/v2/aggs/ticker/{t}/range/30/minute/{a}/{b}"
            prm = {"adjusted": "true", "sort": "asc", "limit": 50000}
            rows = (self._get_all(path, prm) if b >= date.today() - timedelta(days=1)
                    else self._cached(f"m30a/{t}/{a}_{b}.json.gz", lambda p=path: self._get_all(p, prm)))
            df = od_bars(rows, daily=False)
            if len(df):
                parts.append(df)
        if not parts:
            return od_bars(None, False)
        out = pd.concat(parts).sort_index()
        return pv_regular(out[~out.index.duplicated(keep="last")])


def pv_regular(df: pd.DataFrame) -> pd.DataFrame:
    """Regular-session 30-minute bars only (9:30 to the 15:30 bar), with the session date and the half-hour slot."""
    if df is None or not len(df):
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "day", "slot"])
    mins = df.index.hour * 60 + df.index.minute
    out = df[(mins >= 570) & (mins <= 930)].copy()
    out["day"] = out.index.normalize()
    out["slot"] = ((out.index.hour * 60 + out.index.minute - 570) // 30).astype(int)
    return out


def pv_demo_m30(P: Dict[str, pd.DataFrame], t: str, seed: int = 11, sub: int = 6) -> pd.DataFrame:
    """Synthetic 30-minute bars for the demo: each session a Brownian bridge from the day's open to its close (sub steps
    a bar, scaled to the day's range), aggregated into consistent bars; a U-shaped volume day. The bars' own high and
    low stand in for the daily ones (no forced spikes, which would bias tight stops)."""
    try:
        o, h, l_, c, v = (P[k][t].astype(float) for k in ("open", "high", "low", "close", "volume"))
    except KeyError:
        return pv_regular(None)
    ok = (o > 0) & (h > 0) & (l_ > 0) & (c > 0) & v.notna()
    o, h, l_, c, v = o[ok], h[ok], l_[ok], c[ok], v[ok]
    nd = len(o)
    if not nd:
        return pv_regular(None)
    g = np.random.default_rng(zlib.crc32(f"{t}{seed}".encode()))
    n, m_ = PV_SLOTS, PV_SLOTS * sub
    z = np.cumsum(g.normal(0, 1, (nd, m_)), axis=1)
    z = z - np.linspace(1 / m_, 1, m_)[None, :] * z[:, -1:]                       # bridge: ends at 0
    O_, C_ = o.to_numpy()[:, None], c.to_numpy()[:, None]
    sd = ((h - l_).to_numpy()[:, None] / 3.0) / math.sqrt(m_)
    path = O_ + (C_ - O_) * np.linspace(1 / m_, 1, m_)[None, :] + z * sd
    path = np.maximum(path, 0.01)
    allp = np.concatenate([O_, path], axis=1)
    seg = allp[:, :-1].reshape(nd, n, sub)
    ends = allp[:, 1:].reshape(nd, n, sub)
    opn = seg[:, :, 0]
    cls = ends[:, :, -1]
    hi = np.maximum(seg.max(axis=2), ends.max(axis=2))
    lo = np.minimum(seg.min(axis=2), ends.min(axis=2))
    prof = PV_PROFILE / PV_PROFILE.sum()
    vol = v.to_numpy()[:, None] * prof[None, :] * g.uniform(0.6, 1.4, (nd, n))
    idx = (pd.DatetimeIndex(np.repeat(o.index.values, n)) +
           pd.to_timedelta(np.tile(570 + 30 * np.arange(n), nd), unit="m"))
    df = pd.DataFrame({"open": opn.ravel(), "high": hi.ravel(), "low": lo.ravel(), "close": cls.ravel(),
                       "volume": vol.ravel()}, index=idx)
    return pv_regular(df)


def pv_ema8w(C: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The 8-week EMA as of each day, with no look-ahead: the forming week's EMA from today's close and the last
    completed week's EMA (alpha 2/9), and that completed EMA (so 'rising' = forming > last week's)."""
    wk = C.index.to_period("W-FRI")
    weekly = C.groupby(wk).last()
    ema = weekly.ewm(span=8, adjust=False, min_periods=8).mean()
    prev = ema.shift(1).reindex(wk).to_numpy()
    a = 2.0 / 9.0
    form = a * C.to_numpy() + (1 - a) * prev
    return pd.DataFrame(form, index=C.index, columns=C.columns), pd.DataFrame(prev, index=C.index, columns=C.columns)


def pv_context(P: Dict[str, pd.DataFrame], prm: Dict[str, Any]) -> Dict[str, Any]:
    """Each daily setup as a dates x names panel of 'eligible today', from the PRIOR close (known before the open),
    plus the daily fields the trades need (ATR14, the 3-day low, the 10-day SMA, the 8-week EMA)."""
    C, O, H, L, V = (P[k].astype(float) for k in ("close", "open", "high", "low", "volume"))
    s10, s50 = C.rolling(10, min_periods=10).mean(), C.rolling(50, min_periods=50).mean()
    atr = _mc_atr(H, L, C, 14)
    dv20 = (C * V).rolling(20, min_periods=15).mean()
    liq = (C >= float(LG_DEFAULTS["lg_px"])) & (dv20 >= float(LG_DEFAULTS["lg_dv"]) * 1e6)
    up = (C > s50) & (s50 > s50.shift(10)) & liq
    band = float(prm.get("pp_band", 4.0)) / 100
    down = C < C.shift(1)
    vdown = V.where(down)
    maxdown = vdown.shift(1).rolling(10, min_periods=1).max()          # NaN when no down day in the window: no pivot
    pp_day = ((C > C.shift(1)) & (V > maxdown) & up &
              (((C >= s10) & (C <= s10 * (1 + band))) | ((L <= s50 * 1.01) & (C >= s50))))
    look = int(prm.get("pp_look", 3))
    recent_pp = pp_day.astype(float).rolling(look, min_periods=1).max() > 0
    pp_ok = recent_pp & (C <= s10 * (1 + band)) & up
    e8, e8_prev = pv_ema8w(C)
    ext8 = (C / e8 - 1) * 100
    e8_ok = (ext8 >= float(prm.get("e8_lo", -3.0))) & (ext8 <= float(prm.get("e8_hi", 6.0))) & (e8 > e8_prev) & up
    step = max(1, int(prm.get("base_step", 5)))
    pos = np.arange(len(C.index))[:, None]
    off = np.array([zlib.crc32(c_.encode()) % step for c_ in C.columns])[None, :]
    any_ok = up & pd.DataFrame((pos % step) == off, index=C.index, columns=C.columns)
    sh = lambda x: x.shift(1).fillna(False).astype(bool)
    return {"elig": {"pp": sh(pp_ok), "e8": sh(e8_ok), "any": sh(any_ok)},
            "now": {"pp": pp_ok.iloc[-1].fillna(False).astype(bool), "e8": e8_ok.iloc[-1].fillna(False).astype(bool)},
            "pp_day": pp_day, "e8": e8, "ext8": ext8,
            "atr_prev": atr.shift(1), "lo3_prev": L.rolling(3, min_periods=1).min().shift(1), "s10": s10,
            "C": C, "O": O, "H": H, "L": L}


def pv_rv(m: pd.DataFrame) -> np.ndarray:
    """Each 30-minute bar's volume over the median of the same half-hour in the prior 20 sessions."""
    piv = m.pivot_table(index="day", columns="slot", values="volume", aggfunc="sum")
    med = piv.rolling(20, min_periods=5).median().shift(1)
    ref = med.stack().rename("ref")
    key = pd.MultiIndex.from_arrays([m["day"], m["slot"]])
    r = ref.reindex(key).to_numpy()
    return np.where(np.isfinite(r) & (r > 0), m["volume"].to_numpy() / r, np.nan)


PV_PACE_BANDS = ((60.0, "drying up"), (120.0, "normal"), (200.0, "heavy"), (np.inf, "extreme"))   # this lab's bands


def pv_pace(m: pd.DataFrame, look: int = 20) -> np.ndarray:
    """Volume pace, in the spirit of Zanger's volume ratio: the session's volume so far at each 30-minute bar, as a
    percentage of the median volume by that same time of day over the prior `look` sessions (5 needed). 100 = a
    normal day so far; a breakout he would trust runs well over it."""
    if m is None or not len(m):
        return np.zeros(0)
    piv = m.pivot_table(index="day", columns="slot", values="volume", aggfunc="sum").sort_index()
    cum = piv.fillna(0.0).cumsum(axis=1).where(piv.notna().iloc[:, ::-1].cummax(axis=1).iloc[:, ::-1])
    ref = cum.rolling(look, min_periods=5).median().shift(1)
    key = pd.MultiIndex.from_arrays([m["day"], m["slot"]])
    c_, r_ = cum.stack().reindex(key).to_numpy(float), ref.stack().reindex(key).to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(r_) & (r_ > 0), c_ / r_ * 100.0, np.nan)


def pv_svwap(m: pd.DataFrame) -> np.ndarray:
    """The session's VWAP at each 30-minute bar: cumulative (bar price x volume) / cumulative volume since the
    session's first bar. The bar price is its own VWAP when the bars carry one, else (H+L+C)/3."""
    if m is None or not len(m):
        return np.zeros(0)
    tp = (m["high"] + m["low"] + m["close"]) / 3.0
    if "vwap" in m:
        vw = m["vwap"].astype(float)
        tp = vw.where(vw.notna() & (vw >= m["low"] * 0.999) & (vw <= m["high"] * 1.001), tp)
    v = m["volume"].astype(float).fillna(0.0)
    g = m["day"].to_numpy()
    num = (tp * v).fillna(0.0).groupby(g).cumsum().to_numpy(float)
    den = v.groupby(g).cumsum().to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def pv_pace_label(x: float) -> str:
    return "" if not np.isfinite(_n(x, np.nan)) else next(lab for top, lab in PV_PACE_BANDS if x < top)


def pv_triggers(m: pd.DataFrame, prm: Dict[str, Any], live: bool = False) -> Dict[str, Dict[pd.Timestamp, Tuple[int, float, float]]]:
    """Every trigger's first fill of each session: {trigger: {day: (fill bar index, entry price, stop)}}.
    pivot30 and fh fill at the next bar's open (the scanner sees a bar after it closes); pp30 fills on a stop over the
    pocket-pivot bar's high (cancelled if a later bar closes under its low first). live: a signal on the last bar so
    far (no next bar yet) is kept as pending, with index -1 and the price to buy at (the close, or pp30's stop level)."""
    o, h, l, c, v = (m[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    day = m["day"].to_numpy()
    slot = m["slot"].to_numpy()
    n = len(o)
    out: Dict[str, Dict[pd.Timestamp, Tuple[int, float, float]]] = {"pivot30": {}, "pp30": {}, "fh": {}}
    if n < 5:
        return out
    green, red = c > o, c <= o
    run = np.zeros(n, int)
    for i in range(n):
        run[i] = run[i - 1] + 1 if (i and red[i]) else (1 if red[i] else 0)
    same_next = np.r_[day[1:] == day[:-1], live]
    k_str = int(prm.get("streak", 3))
    # pivot30
    for j in range(2, n):
        if green[j - 1] and run[j - 2] >= k_str and c[j] > h[j - 1] and same_next[j]:
            d = pd.Timestamp(day[j])
            if d not in out["pivot30"]:
                out["pivot30"][d] = (j + 1, float(o[j + 1]), float(l[j - 1])) if j + 1 < n else (-1, float(c[j]), float(l[j - 1]))
    # pp30
    rv = pv_rv(m)
    nn = int(prm.get("pp30_n", 10))
    rng_ = np.where(h > l, h - l, np.nan)
    clv = (c - l) / rng_
    for j in range(nn, n if live else n - 1):
        d = pd.Timestamp(day[j])
        if d in out["pp30"] or not (green[j] and c[j] > c[j - 1] and clv[j] >= 0.5 and np.isfinite(rv[j])):
            continue
        w = slice(j - nn, j)
        rr = rv[w][red[w]]
        rr = rr[np.isfinite(rr)]
        if not len(rr) or rv[j] <= rr.max():
            continue
        lvl, stp = float(h[j]), float(l[j])
        k = j + 1
        while k < n and day[k] == day[j]:
            if h[k] >= lvl:
                out["pp30"][d] = (k, float(max(lvl, o[k])), stp)
                break
            if c[k] < stp:
                break
            k += 1
        else:
            if live and (k >= n or day[k] != day[j]) and k >= n:
                out["pp30"][d] = (-1, lvl, stp)
    # fh
    fr = float(prm.get("fh_rvol", 1.3))
    vm20 = pd.Series(v).shift(1).rolling(20, min_periods=10).mean().to_numpy()
    for d_, idx in pd.Series(np.arange(n)).groupby(day).groups.items():
        idx = np.asarray(idx)
        fh_i = idx[slot[idx] <= 1]
        if len(fh_i) < 2:
            continue
        fhh, fhl = h[fh_i].max(), l[fh_i].min()
        for j in idx[slot[idx] >= 2]:
            if c[j] > fhh and np.isfinite(vm20[j]) and v[j] >= fr * vm20[j] and same_next[j]:
                out["fh"][pd.Timestamp(d_)] = (j + 1, float(o[j + 1]), float(fhl)) if j + 1 < n else (-1, float(c[j]), float(fhl))
                break
    return out


def pv_manage(o, h, l, c, k, entry, stop, R, D: Dict[str, np.ndarray], di: int, rules: Dict[str, Any],
              cut_d1: bool, hold_max: int, cost_bp: float) -> Dict[str, Any]:
    """One trade from its fill bar k (30-minute arrays o/h/l/c, session = the fill bar's day), then daily bars D from
    session index di+1. Day 1: the stop (ties go to the stop), a trim at the plan's target. cut_d1 (Luk): a trade not
    trimmed that closes day 1 under its entry is sold at that close; one that holds goes to breakeven. Then the plan:
    a gap through the stop fills at the open, the trim at its target, the rest on the plan's exit (moving-average
    closes, exit signals or the chandelier), a time limit of hold_max sessions; trades open at the data's end are marked
    at the last close (outcome 'open')."""
    tgt_r, frac = float(rules["tgt"]), float(rules.get("trim", 0.0))
    tgt = entry + tgt_r * R if np.isfinite(tgt_r) else np.inf
    scale = 0 < frac < 1
    raise_r = float(rules.get("trim_stop_r", 0.0))
    from_trim = rules.get("trail_from", "entry") == "trim"
    need = max(1, int(rules.get("ma_closes", 1)))
    kind = rules.get("kind", "ma")
    st_, trimmed, tpx = float(stop), False, np.nan
    hi_run, mfe = entry, entry
    out_px, outcome, held = np.nan, "", 0
    end = len(o)
    i = k
    day_end = k
    while day_end + 1 < end and D["bar_day"][day_end + 1] == D["bar_day"][k]:
        day_end += 1
    nxt_stop = st_
    for i in range(k, day_end + 1):
        st_ = nxt_stop
        mfe = max(mfe, h[i])
        if l[i] <= st_:
            out_px = min(st_, o[i]) if i > k else st_
            outcome = "stop_d1" if not trimmed else "stop"
            break
        if not trimmed and h[i] >= tgt:
            tpx = max(tgt, o[i]) if i > k else tgt
            if scale:
                trimmed = True
                if np.isfinite(raise_r):
                    nxt_stop = max(nxt_stop, entry + raise_r * R)
            else:
                out_px, outcome = tpx, "target"
                break
    if not outcome:
        c1 = c[day_end]
        if cut_d1 and not trimmed and c1 < entry:
            out_px, outcome = c1, "cut_d1"
        elif cut_d1:
            nxt_stop = max(nxt_stop, entry)
    d1 = outcome if outcome in ("stop_d1", "cut_d1") else "held"
    st_ = nxt_stop
    under = 0
    nD = len(D["O"])
    j = di + 1
    while not outcome:
        if j >= nD:
            out_px, outcome = float(D["C"][nD - 1]), "open"
            break
        held += 1
        od, hd, ld, cd = D["O"][j], D["H"][j], D["L"][j], D["C"][j]
        if not np.isfinite(od):
            j += 1
            continue
        if od <= st_:
            out_px, outcome = od, "stop"
            break
        if ld <= st_:
            out_px, outcome = st_, "stop"
            break
        mfe = max(mfe, hd)
        new_st = st_
        if not trimmed and hd >= tgt:
            tpx = max(tgt, od)
            if scale:
                trimmed = True
                if np.isfinite(raise_r):
                    new_st = max(new_st, entry + raise_r * R)
            else:
                out_px, outcome = tpx, "target"
                break
        live = trimmed or not from_trim
        if live and kind == "ma" and D.get("MA") is not None:
            mv = D["MA"][j]
            under = under + 1 if (np.isfinite(mv) and cd < mv) else 0
            if under >= need:
                out_px, outcome = cd, "trail"
                break
        if live and D.get("SIG") is not None and D["SIG"][j] > 0:
            out_px, outcome = cd, "signal"
            break
        if live and kind in ("chandelier", "atr_close"):
            hi_run = max(hi_run, hd if kind == "chandelier" else cd)
            if np.isfinite(D["ATR"][j]):
                new_st = max(new_st, hi_run - float(rules.get("trail_k", 3.0)) * D["ATR"][j])
        if held >= hold_max:
            out_px, outcome = cd, "time"
            break
        st_ = new_st
        j += 1
    cost = 2 * float(cost_bp) / 1e4 * entry / R
    gross = (frac * (tpx - entry) + (1 - frac) * (out_px - entry)) if trimmed else (out_px - entry)
    return {"r": gross / R - cost, "outcome": outcome, "d1": d1, "trimmed": trimmed, "exit_px": out_px,
            "hold": held + 1, "mfe_r": (mfe - entry) / R}


def pv_name(t: str, m: pd.DataFrame, ctx: Dict[str, Any], rules: Dict[str, Any], prm: Dict[str, Any],
            panels: Dict[str, Optional[pd.DataFrame]]) -> List[Dict[str, Any]]:
    """Every trade on one name: for each daily setup it's eligible for, each trigger's first fill of that session
    (and the session's open as the ballpark entry), managed both ways (with and without the day-1 cut)."""
    rows: List[Dict[str, Any]] = []
    if m is None or not len(m) or t not in ctx["C"].columns:
        return rows
    idx = ctx["C"].index
    pos = {d: i for i, d in enumerate(idx)}
    trg = pv_triggers(m, prm)
    o, h, l, c = (m[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    first_bar = m.reset_index().groupby("day").head(1)
    first_of = {pd.Timestamp(d): i for d, i in zip(first_bar["day"], first_bar.index)}
    D = {"O": ctx["O"][t].to_numpy(float), "H": ctx["H"][t].to_numpy(float), "L": ctx["L"][t].to_numpy(float),
         "C": ctx["C"][t].to_numpy(float), "bar_day": m["day"].to_numpy(),
         "MA": panels["MA"][t].to_numpy(float) if panels.get("MA") is not None else None,
         "SIG": panels["SIG"][t].to_numpy(float) if panels.get("SIG") is not None else None,
         "ATR": panels["ATR"][t].to_numpy(float)}
    atr_p = ctx["atr_prev"][t].to_numpy(float)
    lo3 = ctx["lo3_prev"][t].to_numpy(float)
    mn, mx = float(prm.get("min_risk", 0.2)) / 100, float(prm.get("max_risk_atr", 1.5))
    cd, hold_max, cost = int(prm.get("cd", 5)), int(prm.get("hold", 60)), float(prm.get("cost", 5.0))
    memo_: Dict[Tuple[str, pd.Timestamp], Optional[Dict[str, Any]]] = {}

    def trade(tr: str, d: pd.Timestamp) -> Optional[Dict[str, Any]]:
        if (tr, d) in memo_:
            return memo_[(tr, d)]
        di = pos.get(d)
        res = None
        a = atr_p[di] if di is not None else np.nan
        if di is not None and np.isfinite(a) and a > 0:
            if tr == "open":
                k = first_of.get(d)
                if k is not None:
                    entry = float(o[k])
                    stop = float(np.clip(lo3[di], entry - 3 * a, entry - 0.5 * a)) if np.isfinite(lo3[di]) else entry - a
                    res = (k, entry, stop)
            elif d in trg[tr]:
                k, entry, stop = trg[tr][d]
                R = entry - stop
                if R > 0:
                    if R < mn * entry:
                        stop = entry - mn * entry
                    res = (k, entry, stop) if entry - stop <= mx * a else ("wide", entry, stop)
        if res is None or res[0] == "wide":
            memo_[(tr, d)] = None if res is None else {"wide": True}
            return memo_[(tr, d)]
        k, entry, stop = res
        R = entry - stop
        a1 = pv_manage(o, h, l, c, k, entry, stop, R, D, di, rules, True, hold_max, cost)
        a2 = pv_manage(o, h, l, c, k, entry, stop, R, D, di, rules, False, hold_max, cost)
        rec = {"ticker": t, "trigger": tr, "date": d, "time": m.index[k], "entry": entry, "stop": stop, "risk_pct": R / entry * 100,
               "risk_atr": R / a, "r": a1["r"], "outcome": a1["outcome"], "d1": a1["d1"], "trimmed": a1["trimmed"],
               "hold": a1["hold"], "mfe_r": a1["mfe_r"], "exit_px": a1["exit_px"], "r_nocut": a2["r"],
               "outcome_nocut": a2["outcome"], "hold_nocut": a2["hold"]}
        memo_[(tr, d)] = rec
        return rec

    days_m = set(first_of)
    for cx, E_ in ctx["elig"].items():
        col = E_[t].to_numpy()
        for tr in ("pivot30", "pp30", "fh", "open"):
            next_ok = -1
            for di in np.flatnonzero(col):
                d = idx[di]
                if di < next_ok or d not in days_m:
                    continue
                rec = trade(tr, d)
                if rec is None:
                    continue
                if rec.get("wide"):
                    rows.append({"ticker": t, "context": cx, "trigger": tr, "date": d, "wide": True})
                    continue
                rows.append({**rec, "context": cx, "wide": False})
                next_ok = di + cd + 1
    return rows


def pv_run(P: Dict[str, pd.DataFrame], fetch, prm: Dict[str, Any], plan: Dict[str, Any], names: Optional[List[str]] = None,
           progress=None, workers: int = 8) -> Dict[str, Any]:
    """The study: daily setups on the panel, 30-minute bars per name (fetch(t) -> regular-session frame), every trade,
    the eligible name-days per setup (for fill rates). `plan` is the Simulation's trim-and-trail plan."""
    t0 = time.time()
    ctx = pv_context(P, prm)
    rules = sim_trade_rules({"mode": "next_open", "win": 1, "cap": 3.0, "trail_k": 3.0, "tgt": 2.0, "horizon": 10,
                             "sim_plan": {**plan, "kind": "trim"}}, next(iter(LG_SETUPS)))
    panels = {"MA": None, "SIG": None, "ATR": _mc_atr(P["high"], P["low"], P["close"], 14)}
    ma = sim_ma_panel(P["close"], rules)
    if ma is not None:
        panels["MA"] = pd.DataFrame(ma, index=P["close"].index, columns=P["close"].columns)
    sg = sim_sig_panel(P["close"], rules, P.get("volume"))
    if sg is not None:
        panels["SIG"] = pd.DataFrame(sg, index=P["close"].index, columns=P["close"].columns)
    cols = names or [c_ for c_ in P["close"].columns if any(ctx["elig"][k][c_].any() for k in ctx["elig"])]
    rows: List[Dict[str, Any]] = []
    done = 0
    bars_n = 0

    def one(t):
        try:
            return t, fetch(t)
        except PlanError:
            raise
        except Exception:
            return t, None
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, t) for t in cols]
        for f in as_completed(futs):
            t, m = f.result()
            done += 1
            if m is not None and len(m):
                bars_n += len(m)
                rows += pv_name(t, m, ctx, rules, prm, panels)
            if progress is not None and done % 10 == 0:
                progress.progress(min(0.99, done / max(len(cols), 1)), text=f"30-minute bars and trades: {done} of {len(cols)} names")
    if progress is not None:
        progress.empty()
    T = pd.DataFrame(rows)
    elig_n = {k: int(e[cols].to_numpy().sum()) for k, e in ctx["elig"].items()}
    return {"trades": T, "elig_n": elig_n, "names": len(cols), "bars": bars_n, "secs": time.time() - t0,
            "first": P["close"].index[0], "last": P["close"].index[-1], "plan": dict(plan), "prm": dict(prm),
            "rules": rules, "ctx": ctx}


def _pv_nw(x: pd.Series, dates: pd.Series, lags: int = 5) -> Tuple[float, float]:
    dm = x.groupby(dates).mean().sort_index().to_numpy()
    if len(dm) < 3:
        return (float(dm.mean()) if len(dm) else np.nan), np.nan
    mu, se = lg_nw(dm, lags)
    return float(mu), float(se) if se and np.isfinite(se) else np.nan


def pv_score(T: pd.DataFrame, elig_n: Dict[str, int]) -> pd.DataFrame:
    """Per daily setup x entry: how often it fills, how tight the stop is, how many trades are cut on day 1 and what they
    cost, what the survivors make, E[R] (date-averaged, Newey-West t), the day-1 cut's own value (the same trades
    managed without it, paired by date) and, for the 30-minute entries, the gain over the session's open with a 3-day-low
    stop on the same setup. Trades still open are left out."""
    if T is None or not len(T):
        return pd.DataFrame()
    rows = []
    base = {}
    for (cx, tr), g in T.groupby(["context", "trigger"]):
        wide = int(g["wide"].sum()) if "wide" in g else 0
        x = g[~g["wide"].astype(bool) & (g["outcome"] != "open")]
        n_d = int(x["date"].nunique()) if len(x) else 0
        r = x["r"].astype(float)
        mu, se = _pv_nw(r, x["date"]) if len(x) else (np.nan, np.nan)
        dmu, dse = _pv_nw(r - x["r_nocut"].astype(float), x["date"]) if len(x) else (np.nan, np.nan)
        d1l = x["d1"].isin(["stop_d1", "cut_d1"])
        top = np.sort(r.to_numpy())[::-1][: max(1, int(np.ceil(0.05 * len(r))))] if len(r) else np.array([np.nan])
        t_ = mu / se if np.isfinite(se) and se > 0 else np.nan
        verdict = ("THIN" if n_d < PV_MIN_DATES else "EDGE" if (mu > 0 and t_ >= 2) else "PROMISING" if (mu > 0 and t_ >= 1.5)
                   else "NEGATIVE" if t_ <= -2 else "NOISE")
        row = {"context": cx, "trigger": tr, "trades": len(x), "dates": n_d, "too_wide": wide,
               "per100": 100 * (len(x) + wide) / max(elig_n.get(cx, 0), 1),
               "risk_pct": float(x["risk_pct"].median()) if len(x) else np.nan,
               "risk_atr": float(x["risk_atr"].median()) if len(x) else np.nan,
               "p_stop_d1": float((x["d1"] == "stop_d1").mean()) if len(x) else np.nan,
               "p_cut_d1": float((x["d1"] == "cut_d1").mean()) if len(x) else np.nan,
               "p_held": float((x["d1"] == "held").mean()) if len(x) else np.nan,
               "r_d1_losers": float(r[d1l].mean()) if d1l.any() else np.nan,
               "r_held": float(r[~d1l].mean()) if (~d1l).any() else np.nan,
               "er": float(r.mean()) if len(r) else np.nan, "er_date": mu, "se": se, "t": t_,
               "win": float((r > 0).mean()) if len(r) else np.nan, "p_big": float((r >= 3).mean()) if len(r) else np.nan,
               "r_top5": float(top.mean()), "hold_held": float(x.loc[~d1l, "hold"].median()) if (~d1l).any() else np.nan,
               "er_nocut": float(x["r_nocut"].mean()) if len(x) else np.nan, "cut_gain": dmu,
               "t_cut": dmu / dse if np.isfinite(dse) and dse > 0 else np.nan, "verdict": verdict}
        rows.append(row)
        if tr == "open":
            base[cx] = (mu, se)
    S = pd.DataFrame(rows)
    S["vs_open"] = [r_["er_date"] - base[r_["context"]][0] if (r_["trigger"] != "open" and r_["context"] in base) else np.nan
                    for _, r_ in S.iterrows()]
    S["t_vs_open"] = [((r_["er_date"] - base[r_["context"]][0]) / math.sqrt(r_["se"] ** 2 + base[r_["context"]][1] ** 2))
                      if (r_["trigger"] != "open" and r_["context"] in base and np.isfinite(r_["se"]) and np.isfinite(base[r_["context"]][1]))
                      else np.nan for _, r_ in S.iterrows()]
    S["ctx_lbl"] = S["context"].map(PV_CTX)
    S["trig_lbl"] = S["trigger"].map(PV_TRIG)
    order = {k: i for i, k in enumerate(PV_CTX)}
    S["o1"], S["o2"] = S["context"].map(order), S["trigger"].map({k: i for i, k in enumerate(PV_TRIG)})
    return S.sort_values(["o1", "o2"]).drop(columns=["o1", "o2"]).reset_index(drop=True)


def pv_today(m: pd.DataFrame, prm: Dict[str, Any], day: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """Today's 30-minute triggers on one name so far (the last session in its bars): each one's entry, stop and risk."""
    if m is None or not len(m):
        return {}
    d = pd.Timestamp(day) if day is not None else pd.Timestamp(m["day"].iloc[-1])
    trg = pv_triggers(m, prm, live=True)
    pace = pv_pace(m)
    sv = pv_svwap(m)
    out = {}
    for tr, dd in trg.items():
        if d in dd:
            k, entry, stop = dd[d]
            pc_ = float(pace[k if k >= 0 else -1]) if len(pace) else np.nan      # the day's volume pace at that bar
            j_ = k if k >= 0 else len(m) - 1
            sv_ = float(sv[j_]) if len(sv) else np.nan                          # the session VWAP at that bar
            up_ = j_ > 0 and m["day"].iloc[j_ - 1] == m["day"].iloc[j_] and np.isfinite(sv_) and sv_ > float(sv[j_ - 1])
            vs_ = (entry / sv_ - 1) * 100 if np.isfinite(sv_) and sv_ > 0 else np.nan
            out[tr] = {"time": m.index[k] if k >= 0 else m.index[-1], "pending": k < 0, "entry": entry, "stop": stop,
                       "risk_pct": (entry - stop) / entry * 100, "vol_pace": pc_, "pace": pv_pace_label(pc_),
                       "vs_svwap": vs_, "svwap": ("" if not np.isfinite(vs_) else
                                                  ("over a rising VWAP" if vs_ > 0 and up_ else "over VWAP" if vs_ > 0 else "under VWAP"))}
    return out


def pv_fetcher(cfg, P: Dict[str, pd.DataFrame], start: date):
    """fetch(t) for the study: Massive's adjusted 30-minute bars, or the demo's synthetic ones."""
    if cfg["source"] == "demo":
        return lambda t: pv_demo_m30(P, t)
    if cfg["source"] == "massive" and cfg.get("key"):
        cl = PvClient(cfg["key"])
        return lambda t: cl.m30(t, start, date.today())
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  LEARNED MODELS (PyTorch): Stocks > Breakout model (ORB) and Stocks > Learned ranker.
#  1. Breakout model: liquid US stocks gapping up 4%+ (Martin Luk's Premarket filters, the whole market, delisted
#     names included), each opening range (5, 15, 30 minutes) bought on a break of its high with the stop at the
#     day's low so far, 2R target. A small 1D CNN reads the session's minute bars up to the break, plus the gap,
#     pre-market and daily context, and predicts two outcomes: target before stop by the close (intraday) and
#     within five sessions (swing).
#  2. Learned ranker: the alpha engine's 27 alphas (industry-neutral ones left out: no industry map for the whole
#     market), ranked across the day's 1,000 most-traded names, into a small network trained to maximize the
#     cross-sectional correlation (IC) with the next 5, 10 and 20 sessions' returns.
#  The Trade ranker's honesty rules apply to both: walk-forward (each test block scored by a model trained only on
#  what had finished before it, with an embargo), the same inputs given to boosted trees (LightGBM, else
#  scikit-learn) and to the simple rule they would replace, and a verdict that recommends the network only when it
#  beats both by a Newey-West t of 2.5, positive in both halves of the test period. Trees often win on tabular data
#  (Grinsztajn et al. 2022); the network's edge has to show here, not be assumed.
#  PyTorch is optional: without it the tabs say how to install it and still run the trees and the baselines.
# ═══════════════════════════════════════════════════════════════════════════

ML_DIR = HERE / "data" / "ml"
OB_MS = (5, 15, 30)                     # opening-range lengths, minutes
OB_L = 60                               # minute bars the network sees before the break
OB_CH = ("ret", "hl", "oc", "vol", "or_pos", "vwap")
OB_STATIC = ("m", "entry_min", "gap", "gap_adr", "pm_vol_share", "pm_range", "open_vs_pmh", "or_range_adr", "risk_adr",
             "pace", "vwap_dist", "clv_pre", "perf_1w", "perf_1m", "perf_3m", "ext21", "ext50", "ema_conv", "hi52",
             "adr20", "vol_1w", "log_pxvol", "log_avgvol", "log_px", "rs3m", "mkt_gap", "mkt_r5", "mkt_trend")
OB_HEADS = ("intra", "swing")
OB_DEFAULTS = {"gap": 4.0, "avgvol": 500.0, "pxvol": 50.0, "vol1w": 3.5, "min_px": 3.0, "per_day": 25, "years": 5,
               "cost_bp": 5.0, "tgt": 2.0, "swing_days": 5}
AR_IDS = tuple(i for i in sorted(ALPHA_FUNCS) if i not in (48, 82, 90))
ML_T_USE = 2.5


def _torch():
    try:
        import torch
        return torch
    except Exception:
        return None


def _gbm_kind() -> str:
    try:
        import lightgbm  # noqa: F401
        return "LightGBM"
    except Exception:
        pass
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401
        return "scikit-learn"
    except Exception:
        return ""


def ml_auc(y, p) -> float:
    """Area under the ROC curve (Mann-Whitney), ties averaged."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(p).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ml_save(obj: Any, name: str) -> Path:
    """Atomic pickle into data/ml."""
    import pickle
    ML_DIR.mkdir(parents=True, exist_ok=True)
    p = ML_DIR / name
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p)
    return p


def ml_load(name: str) -> Optional[Any]:
    import pickle
    p = ML_DIR / name
    if not p.exists():
        return None
    try:
        with open(p, "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return None


def ml_gbm_fit(X: np.ndarray, y: np.ndarray, kind: str = "clf", seed: int = 7):
    """Boosted trees with conservative settings (shallow, slow, subsampled); LightGBM when installed, else
    scikit-learn's histogram GBM."""
    try:
        import lightgbm as lgb
        common = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)
        m = lgb.LGBMClassifier(**common) if kind == "clf" else lgb.LGBMRegressor(**common)
        m.fit(X, y)
        return m
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        common = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0,
                      random_state=seed)
        m = HistGradientBoostingClassifier(**common) if kind == "clf" else HistGradientBoostingRegressor(**common)
        m.fit(X, y)
        return m


def ml_gbm_predict(m, X: np.ndarray, kind: str = "clf") -> np.ndarray:
    return m.predict_proba(X)[:, 1] if kind == "clf" else m.predict(X)


class ObDemoClient:
    """Synthetic minute bars for a demo session that agree with its daily bar (open, high, low, close). Planted for the
    demo and the tests: a day that closes near its high trades heavier in its first hour, so early volume carries
    information the model can find. Pre-market prints from 8:00."""

    def __init__(self, P: Dict[str, pd.DataFrame], seed: int = 5):
        self.P, self.seed, self.calls = P, seed, 0

    def minute(self, t: str, d: date) -> pd.DataFrame:
        self.calls += 1
        ts = pd.Timestamp(d)
        try:
            o, h, l_, c = (float(self.P[k].at[ts, t]) for k in ("open", "high", "low", "close"))
            v = float(self.P["volume"].at[ts, t])
        except KeyError:
            return od_bars(None, False)
        if not all(np.isfinite([o, h, l_, c, v])) or min(o, h, l_, c) <= 0:
            return od_bars(None, False)
        g = np.random.default_rng(zlib.crc32(f"{t}{d}{self.seed}".encode()))
        n = 390
        clv = (c - l_) / (h - l_) if h > l_ else 0.5
        w = np.cumsum(g.normal(0, 1, n))
        w = w - np.linspace(0, 1, n) * (w[-1] - 0.0)                 # a bridge from the open...
        base = o + (c - o) * np.linspace(0, 1, n) + w / max(np.abs(w).max(), 1e-9) * (h - l_) * 0.35
        base = np.clip(base, l_, h)
        base[0], base[-1] = o, c
        base[int(g.integers(5, n - 5))] = h
        base[int(g.integers(5, n - 5))] = l_
        prof = np.exp(-np.linspace(0, 4, n)) * (1.0 + 2.0 * clv * (np.arange(n) < 60)) + 0.3
        vol = v * prof / prof.sum() * g.uniform(0.8, 1.2, n)
        idx = pd.date_range(ts + pd.Timedelta(hours=9, minutes=30), periods=n, freq="1min")
        noise = np.abs(g.normal(0, 0.0007, n)) * base
        op = np.r_[o, base[:-1]]
        hi = np.maximum(op, base) + noise
        lo = np.minimum(op, base) - noise
        hi, lo = np.clip(hi, None, h), np.clip(lo, l_, None)
        df = pd.DataFrame({"open": op, "high": hi, "low": lo, "close": base, "volume": vol}, index=idx)
        pc = float(self.P["close"][t].shift(1).get(ts, np.nan))
        if np.isfinite(pc):
            pidx = pd.date_range(ts + pd.Timedelta(hours=8), periods=30, freq="3min")
            pp = np.linspace(pc, o, 30) * (1 + g.normal(0, 0.003, 30))
            pre = pd.DataFrame({"open": pp, "high": pp * 1.002, "low": pp * 0.998, "close": pp,
                                "volume": v * 0.002 * (1 + 3 * clv) * g.uniform(0.5, 1.5, 30)}, index=pidx)
            df = pd.concat([pre, df])
        return df


def ob_daily_context(P: Dict[str, pd.DataFrame], mkt: Optional[pd.Series] = None) -> Dict[str, pd.DataFrame]:
    """Per name and date, the fields as of the PRIOR close (known before the open), plus the day's gap."""
    C, O, H, L, V = (P[k].astype("float32") for k in ("close", "open", "high", "low", "volume"))
    pc = C.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        e9, e21, e50 = (C.ewm(span=s, min_periods=s).mean() for s in (9, 21, 50))
        conv = (np.maximum(np.maximum(e9, e21), e50) - np.minimum(np.minimum(e9, e21), e50)) / C * 100
        f = {"gap": O / pc - 1, "prev_close": pc,
             "avg_vol10": V.rolling(10, min_periods=8).mean().shift(1),
             "pxvol": (C * V).shift(1), "vol_1w": ((H / L - 1).rolling(5, min_periods=4).mean() * 100).shift(1),
             "adr20": (((H / L).rolling(20, min_periods=15).mean() - 1) * 100).shift(1),
             "perf_1w": pc / C.shift(6) - 1, "perf_1m": pc / C.shift(22) - 1, "perf_3m": pc / C.shift(64) - 1,
             "ext21": (C / e21 - 1).shift(1), "ext50": (C / e50 - 1).shift(1), "ema_conv": conv.shift(1),
             "hi52": pc / H.rolling(252, min_periods=60).max().shift(1) - 1}
        f["rs3m"] = f["perf_3m"].rank(axis=1, pct=True)
    if mkt is None:
        r = np.log(C).diff()
        mkt = np.exp(r.median(axis=1).fillna(0).cumsum())
    mkt = mkt.reindex(C.index).ffill()
    f["mkt_r5"] = pd.DataFrame(np.repeat((mkt.shift(1) / mkt.shift(6) - 1).to_numpy()[:, None], C.shape[1], 1),
                               index=C.index, columns=C.columns)
    f["mkt_trend"] = pd.DataFrame(np.repeat((mkt.shift(1) / mkt.rolling(50, min_periods=30).mean().shift(1) - 1)
                                            .to_numpy()[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
    return f


def ob_events(P: Dict[str, pd.DataFrame], prm: Dict[str, Any], start: Optional[pd.Timestamp] = None,
              mkt: Optional[pd.Series] = None) -> pd.DataFrame:
    """Gap-up days that pass Luk's Premarket filters as of the prior close: gap at the open of gap% or more, 10-day
    average volume, the prior day's price x volume, 1-week volatility, a price floor; at most per_day names a day
    (the biggest gaps). Each row carries the prior-close context, the market's gap that morning (the median gap across
    every name) and the next sessions' bars for the swing label."""
    Cf, Vf = P["close"], P["volume"]
    keep = ((Cf * Vf).max() >= prm["pxvol"] * 1e6) & (Cf.max() >= prm["min_px"])     # names that could ever qualify
    mkt_gap = (P["open"] / Cf.shift(1) - 1).median(axis=1)
    if mkt is None:
        mkt = np.exp(np.log(Cf).diff().median(axis=1).fillna(0).cumsum())
    P = {k: P[k].loc[:, keep] for k in ("open", "high", "low", "close", "volume")}
    if not P["close"].shape[1]:
        return pd.DataFrame()
    ctx = ob_daily_context(P, mkt)
    C, O, H, L = (P[k].astype("float32") for k in ("close", "open", "high", "low"))
    ok = ((ctx["gap"] >= prm["gap"] / 100) & (ctx["avg_vol10"] >= prm["avgvol"] * 1e3) & (ctx["pxvol"] >= prm["pxvol"] * 1e6)
          & (ctx["vol_1w"] >= prm["vol1w"]) & (ctx["prev_close"] >= prm["min_px"]))
    if start is not None:
        ok.loc[C.index < pd.Timestamp(start)] = False
    g = ctx["gap"].where(ok)
    rk = g.rank(axis=1, ascending=False, method="first")
    ok &= rk <= int(prm["per_day"])
    ii, jj = np.nonzero(ok.fillna(False).to_numpy())
    if not len(ii):
        return pd.DataFrame()
    cols = np.asarray(C.columns)
    out = pd.DataFrame({"ticker": cols[jj], "date": C.index[ii], "i": ii})
    for k, df in ctx.items():
        out[k] = df.to_numpy()[ii, jj]
    nd = int(prm.get("swing_days", 5))
    n = len(C)
    for k_ in range(1, nd):
        r = np.clip(ii + k_, 0, n - 1)
        valid = (ii + k_) < n
        for nm, df in (("o", O), ("h", H), ("l", L), ("c", C)):
            out[f"d{k_}_{nm}"] = np.where(valid, df.to_numpy()[r, jj], np.nan)
    out["mkt_gap"] = mkt_gap.reindex(C.index).to_numpy()[ii]
    return out.sort_values(["date", "gap"], ascending=[True, False]).reset_index(drop=True)


def ob_break(mb: pd.DataFrame, day: pd.Timestamp, m: int, need_close: bool = False) -> Optional[Dict[str, Any]]:
    """The opening-range break: OR = the first m minutes from 9:30; the entry is the first minute bar after the range
    (by 15:30) trading over its high, filled at the high, or at the bar's open if it opened above; the stop is the
    session's low before the entry bar, floored at 0.2% under the fill. None when the range is too thin (or, with
    need_close, the session too short to label)."""
    d0 = pd.Timestamp(day).normalize()
    t0 = d0 + pd.Timedelta(hours=9, minutes=30)
    reg = mb[(mb.index >= t0) & (mb.index < d0 + pd.Timedelta(hours=16))]
    win = reg[reg.index < t0 + pd.Timedelta(minutes=m)]
    if len(win) < max(2, m // 3) or (need_close and len(reg) < m + 10):
        return None
    orh, orl = float(win["high"].max()), float(win["low"].min())
    after = reg[(reg.index >= t0 + pd.Timedelta(minutes=m)) & (reg.index <= d0 + pd.Timedelta(hours=15, minutes=30))]
    hit = np.flatnonzero(after["high"].to_numpy() > orh)
    base = {"m": m, "orh": orh, "orl": orl, "trig": bool(len(hit))}
    if not len(hit):
        return base
    k = int(hit[0])
    te = after.index[k]
    bar = after.iloc[k]
    fill = max(orh, float(bar["open"]))
    stop = min(float(reg[reg.index < te]["low"].min()), fill * 0.998)
    return {**base, "entry_time": te, "fill": fill, "stop": stop, "R": fill - stop, "bar": bar}


def ob_trade(mb: pd.DataFrame, day: pd.Timestamp, m: int, nxt: Sequence[Tuple[float, float, float, float]],
             tgt: float = 2.0, cost_bp: float = 5.0) -> Optional[Dict[str, Any]]:
    """One opening-range trade. OR = the first m minutes from 9:30. Entry: the first minute bar after the range (by
    15:30) trading over its high, filled at the high or the bar's open if it opened above. Stop: the session's low
    before the entry bar (floored at 0.2% under the fill). Target: tgt R. Intraday: stop or target by the close, else
    out at the last regular-session close. Swing: the same, then up to swing_days-1 more sessions on daily bars (a
    gap through either level fills at the open; both touched in one bar = the stop). An entry bar that also trades
    through the stop counts as stopped. Costs: cost_bp a side, in R. Returns None when the range is too thin."""
    br = ob_break(mb, day, m, need_close=True)
    if br is None or not br["trig"]:
        return br
    d0 = pd.Timestamp(day).normalize()
    reg = mb[(mb.index >= d0 + pd.Timedelta(hours=9, minutes=30)) & (mb.index < d0 + pd.Timedelta(hours=16))]
    te, fill, stop, R, bar = br["entry_time"], br["fill"], br["stop"], br["R"], br["bar"]
    base = {k: br[k] for k in ("m", "orh", "orl", "trig")}
    target = fill + tgt * R
    cost_r = 2 * cost_bp / 1e4 * fill / R
    rest = reg[reg.index > te]
    lows, highs = rest["low"].to_numpy(), rest["high"].to_numpy()
    if float(bar["low"]) <= stop:
        out_i, how = -1.0, "stop"
    else:
        s_i = np.flatnonzero(lows <= stop)
        t_i = np.flatnonzero(highs >= target)
        s0 = s_i[0] if len(s_i) else 10 ** 9
        g0 = t_i[0] if len(t_i) else 10 ** 9
        if s0 <= g0 and s0 < 10 ** 9:
            out_i, how = -1.0, "stop"
        elif g0 < 10 ** 9:
            out_i, how = tgt, "target"
        else:
            out_i, how = (float(reg["close"].iloc[-1]) - fill) / R, "close"
    sw, how_s = out_i, how
    if how == "close":                                       # still open at the close: carry it into the next sessions
        sw, how_s = np.nan, "no later bars"
        for o_, h_, l_, c_ in nxt:
            if not np.isfinite(o_):
                break
            if o_ <= stop:
                sw, how_s = (o_ - fill) / R, "gap through the stop"
                break
            if o_ >= target:
                sw, how_s = (o_ - fill) / R, "gap through the target"
                break
            if l_ <= stop:
                sw, how_s = -1.0, "stop"
                break
            if h_ >= target:
                sw, how_s = tgt, "target"
                break
            sw, how_s = (c_ - fill) / R, "time"             # out at this close if it's the last session
    return {**base, "entry_time": te, "fill": fill, "stop": stop, "R": R, "target": target,
            "intra_R": out_i - cost_r, "intra_win": float(how == "target"), "intra_how": how,
            "swing_R": (sw - cost_r) if np.isfinite(sw) else np.nan,
            "swing_win": (float(how_s in ("target", "gap through the target")) if np.isfinite(sw) else np.nan),
            "swing_how": how_s}


def ob_features(mb: pd.DataFrame, day: pd.Timestamp, tr: Dict[str, Any], ev: Dict[str, Any]) -> Tuple[Dict[str, float], np.ndarray]:
    """What was known at the break, from bars that closed before the entry bar: the static inputs and the last OB_L
    minute bars as OB_CH channels (scaled by the stock's ADR)."""
    d0 = pd.Timestamp(day).normalize()
    t0 = d0 + pd.Timedelta(hours=9, minutes=30)
    te = tr["entry_time"]
    pre = mb[(mb.index >= t0) & (mb.index < te)]
    pm = mb[(mb.index < t0) & (mb.index >= d0 + pd.Timedelta(hours=4))]
    adr = max(_n(ev.get("adr20"), 3.0), 0.5) / 100.0
    pc = _n(ev.get("prev_close"), np.nan)
    av = max(_n(ev.get("avg_vol10"), 1.0), 1.0)
    o = float(pre["open"].iloc[0])
    c, h, l_, v = (pre[k].to_numpy(float) for k in ("close", "high", "low", "volume"))
    tp = (h + l_ + c) / 3
    vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1e-9)
    mins = (te - t0).total_seconds() / 60.0
    frac = session_volume_frac(datetime.combine(d0.date(), datetime.min.time()) + timedelta(minutes=570 + mins))
    pmh = float(pm["high"].max()) if len(pm) else np.nan
    st_ = {"m": tr["m"], "entry_min": mins / 390.0, "gap": ev["gap"], "gap_adr": ev["gap"] / adr,
           "pm_vol_share": float(pm["volume"].sum()) / av if len(pm) else 0.0,
           "pm_range": (pmh - float(pm["low"].min())) / pc if (len(pm) and pc > 0) else 0.0,
           "open_vs_pmh": o / pmh - 1 if np.isfinite(pmh) and pmh > 0 else 0.0,
           "or_range_adr": (tr["orh"] - tr["orl"]) / o / adr, "risk_adr": tr["R"] / tr["fill"] / adr,
           "pace": float(v.sum()) / (av * max(frac, 0.02)), "vwap_dist": tr["fill"] / vw[-1] - 1,
           "clv_pre": (c[-1] - l_.min()) / (h.max() - l_.min()) if h.max() > l_.min() else 0.5}
    for k in ("perf_1w", "perf_1m", "perf_3m", "ext21", "ext50", "ema_conv", "hi52", "adr20", "vol_1w", "rs3m",
              "mkt_gap", "mkt_r5", "mkt_trend"):
        st_[k] = _n(ev.get(k), 0.0)
    st_["log_pxvol"] = math.log10(max(_n(ev.get("pxvol"), 1.0), 1.0))
    st_["log_avgvol"] = math.log10(av)
    st_["log_px"] = math.log10(max(pc, 0.01)) if np.isfinite(pc) else 1.0
    prev_c = np.r_[pc if np.isfinite(pc) else o, c[:-1]]
    rng_or = max(tr["orh"] - tr["orl"], 1e-9)
    seq = np.stack([np.log(c / prev_c) / adr, np.log(h / np.maximum(l_, 1e-9)) / adr,
                    np.log(c / pre["open"].to_numpy(float)) / adr, np.log1p(v / (av / 390.0)),
                    np.clip((c - tr["orl"]) / rng_or, -1, 3), np.log(c / vw) / adr], axis=1).astype(np.float32)
    seq = np.nan_to_num(seq[-OB_L:], nan=0.0, posinf=0.0, neginf=0.0)
    if len(seq) < OB_L:
        seq = np.vstack([np.zeros((OB_L - len(seq), len(OB_CH)), np.float32), seq])
    return {k: float(np.nan_to_num(_n(st_.get(k), 0.0))) for k in OB_STATIC}, seq


# ── 1 · breakout model: the alpha engine's view of each gapper ───────────────────────────────────────────────────
OB_ALPHA_IDS = AR_IDS                                            # the 27 the ranker uses (no industry map: 48/82/90 out)
OB_ALPHA_CATS = tuple(c for c in CAT_ORDER if c != "IND")
OB_ALPHA_COLS = tuple([f"al_a{i}" for i in OB_ALPHA_IDS] + [f"al_cat_{c}" for c in OB_ALPHA_CATS] + ["al_composite"])
OB_ALPHA_TOPN = 1000
OB_VARIANTS = ("base", "alphas", "pca", "select")
OB_VAR_LABEL = {"base": "without alphas", "alphas": "+ every alpha", "pca": "+ alpha components (PCA)",
                "select": "+ the most informative alphas"}
OB_VAR_SHORT = {"base": "", "alphas": " + ALPHAS", "pca": " + ALPHA PCA", "select": " + TOP ALPHAS"}
OB_PCA_VAR, OB_PCA_MAX, OB_SELECT_K = 0.80, 8, 8


def ob_alpha_label(col: str) -> str:
    """al_a4 -> '#4 Low-rank vs own 9d extreme'; al_cat_MOM -> 'Momentum (category)'."""
    if col.startswith("al_a"):
        aid = int(col[4:])
        return f"#{aid} {ALPHA_DESC.get(aid, '')}".strip()
    if col.startswith("al_cat_"):
        return f"{AM_CAT_LABEL.get(col[7:], col[7:])} (category)"      # the score itself isn't inverted
    if col == "al_composite":
        return "Alpha composite"
    return col


def ob_alpha_universe(P: Dict[str, pd.DataFrame], top_n: int = OB_ALPHA_TOPN, min_px: float = 5.0) -> pd.DataFrame:
    """The crowd each gapper's alphas are ranked against: the day's top_n names by 20-day median dollar volume, $5
    and up (the learned ranker's universe), known at that close."""
    C, V = P["close"].astype("float32"), P["volume"].astype("float32")
    dv = (C * V).rolling(20, min_periods=15).median()
    return (dv.rank(axis=1, ascending=False, method="first") <= top_n) & (C >= min_px)


def ob_alpha_frames(P: Dict[str, pd.DataFrame], cols: Sequence[str]) -> Dict[int, pd.DataFrame]:
    """The engine's alphas on the given names (the typical price stands in for VWAP, as in the ranker)."""
    Q = {k: P[k][list(cols)].astype("float64") for k in ("open", "high", "low", "close", "volume")}
    Q["vwap"] = (Q["high"] + Q["low"] + Q["close"]) / 3.0
    return compute_alphas(Q, {}, True, 5, ids=list(OB_ALPHA_IDS))


def _ob_mid_pct(ref_sorted: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Where each value sits in the reference crowd, 0..1 (ties at the middle); NaN for NaN or a crowd under 20."""
    v = np.asarray(v, float)
    if len(ref_sorted) < 20:
        return np.full(v.shape, np.nan)
    vv = np.where(np.isfinite(v), v, 0.0)
    out = (np.searchsorted(ref_sorted, vv, "left") + np.searchsorted(ref_sorted, vv, "right")) / (2.0 * len(ref_sorted))
    return np.where(np.isfinite(v), out, np.nan)


def _ob_cats(pct: Dict[int, np.ndarray]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Category scores (the mean of the category's selected alphas' percentiles) and the composite's raw score (the
    weighted mean over the categories present, mean reversion inverted), as composite_frames computes them."""
    cats: Dict[str, np.ndarray] = {}
    for cat in OB_ALPHA_CATS:
        fr = [pct[i] for i in SELECTED_IDS[cat] if i in pct]
        if fr:
            st_ = np.stack(fr)
            n_ = np.isfinite(st_).sum(0)
            cats[cat] = np.where(n_ > 0, np.nansum(st_, 0) / np.maximum(n_, 1), np.nan)
    num, den = 0.0, 0.0
    for cat, w in CATEGORY_WEIGHTS.items():
        if cat not in cats:
            continue
        v = cats[cat]
        sup = 1.0 - v if cat == "MRV" else v
        num = num + w * np.nan_to_num(sup)
        den = den + w * np.isfinite(v)
    den = np.asarray(den, float)
    raw = np.asarray(num, float) / np.where(den > 0, den, np.nan)
    return cats, raw


def ob_alpha_rows(A: Dict[int, pd.DataFrame], U: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Each (ticker, asof) pair's alphas as percentiles of that day's crowd (U), centred (-0.5..0.5; NaN when the
    alpha or the crowd is missing), then the categories and the composite built from those percentiles and ranked
    against the crowd's own. A gapper outside the crowd is still placed in it."""
    out = np.full((len(pairs), len(OB_ALPHA_COLS)), np.nan, np.float32)
    ids = [i for i in OB_ALPHA_IDS if i in A]
    if not len(pairs) or not ids:
        return pd.DataFrame(out, columns=list(OB_ALPHA_COLS), index=pairs.index)
    ref0 = A[ids[0]]
    dpos = {pd.Timestamp(d): i for i, d in enumerate(ref0.index)}
    cpos = {t: j for j, t in enumerate(ref0.columns)}
    Um = U.reindex(index=ref0.index, columns=ref0.columns).fillna(False).to_numpy(bool)
    Am = {aid: A[aid].reindex(index=ref0.index, columns=ref0.columns).to_numpy(float) for aid in ids}
    col_of = {c: k for k, c in enumerate(OB_ALPHA_COLS)}
    tick = pairs["ticker"].to_numpy()
    for d, ix in pairs.groupby("asof").indices.items():
        i = dpos.get(pd.Timestamp(d))
        if i is None:
            continue
        ref = np.flatnonzero(Um[i])
        if len(ref) < 20:
            continue
        jj = np.array([cpos.get(t, -1) for t in tick[ix]])
        okj = jj >= 0
        pe, pr = {}, {}
        for aid in ids:
            M = Am[aid]
            rv = M[i, ref]
            rs = np.sort(rv[np.isfinite(rv)])
            ev = np.where(okj, M[i, np.where(okj, jj, 0)], np.nan)
            pe[aid] = _ob_mid_pct(rs, ev)
            pr[aid] = _ob_mid_pct(rs, rv)
            out[ix, col_of[f"al_a{aid}"]] = pe[aid]
        ce, raw_e = _ob_cats(pe)
        _, raw_r = _ob_cats(pr)
        for cat, v in ce.items():
            out[ix, col_of[f"al_cat_{cat}"]] = v
        rr = np.sort(raw_r[np.isfinite(raw_r)])
        out[ix, col_of["al_composite"]] = _ob_mid_pct(rr, raw_e)
    return pd.DataFrame(out - 0.5, columns=list(OB_ALPHA_COLS), index=pairs.index)


def ob_alpha_inputs(P: Dict[str, pd.DataFrame], ev: pd.DataFrame, top_n: int = OB_ALPHA_TOPN, progress=None,
                    lag: int = 1) -> pd.DataFrame:
    """For every gap day, the alpha engine's view of the name at the PRIOR close (lag 1; lag 0 = the event's own
    close, for ledger signals that enter the next session): each of the 27 alphas as a percentile of that day's
    1,000 most-traded names, the categories and the composite. The panel is cut at the last close needed, so nothing
    after it can leak in. Returns ticker, date and OB_ALPHA_COLS."""
    if ev is None or not len(ev):
        return pd.DataFrame(columns=["ticker", "date", *OB_ALPHA_COLS])
    C = P["close"]
    idx = C.index
    pos = idx.get_indexer(pd.to_datetime(ev["date"]))
    asof = pd.Series([idx[p - lag] if (p >= 0 and p - lag >= 0) else pd.NaT for p in pos], index=ev.index)
    okp = asof.notna().to_numpy()
    if not okp.any():
        return pd.DataFrame(columns=["ticker", "date", *OB_ALPHA_COLS])
    end, first = asof[okp].max(), asof[okp].min()
    i0 = max(int(idx.get_loc(first)) - 300, 0)
    sl = slice(idx[i0], end)
    U = ob_alpha_universe({k: P[k].loc[sl] for k in ("close", "volume")}, top_n)
    need = sorted(set(asof[okp]))
    Un = U.reindex(need)
    crowd = set(Un.columns[Un.fillna(False).any(axis=0).to_numpy()])
    names = set(ev["ticker"]) & set(C.columns)
    cols = [c for c in C.columns if c in crowd or c in names]
    if progress is not None:
        progress(0.0, f"Alpha inputs: 27 alphas on {len(cols):,} names x {len(U):,} days")
    A = ob_alpha_frames({k: P[k].loc[sl] for k in ("open", "high", "low", "close", "volume")}, cols)
    pairs = pd.DataFrame({"ticker": ev["ticker"].to_numpy(), "asof": asof.to_numpy()})
    pairs = pairs[okp]
    al = ob_alpha_rows(A, U[cols], pairs.reset_index(drop=True))
    out = pd.DataFrame({"ticker": ev["ticker"].to_numpy()[okp], "date": pd.to_datetime(ev["date"]).to_numpy()[okp]})
    return pd.concat([out, al.reset_index(drop=True)], axis=1)


def ob_attach_alphas(rows: pd.DataFrame, al: pd.DataFrame) -> pd.DataFrame:
    """The trades with their gap day's alpha inputs (one gap day carries one set to each of its opening ranges)."""
    base = rows[[c for c in rows.columns if not c.startswith("al_")]].copy()
    if al is None or not len(al):
        return base
    k = al.drop_duplicates(["ticker", "date"]).copy()
    k["date"] = pd.to_datetime(k["date"])
    base["date"] = pd.to_datetime(base["date"])
    out = base.merge(k[["ticker", "date", *OB_ALPHA_COLS]], on=["ticker", "date"], how="left", sort=False)
    out.index = rows.index
    return out


def ob_has_alphas(rows: Optional[pd.DataFrame]) -> bool:
    return rows is not None and len(rows) > 0 and all(c in rows.columns for c in OB_ALPHA_COLS)


def ob_alpha_today(P: Dict[str, pd.DataFrame], names: Sequence[str], top_n: int = OB_ALPHA_TOPN, hist: int = 320) -> pd.DataFrame:
    """Today's gappers' alpha inputs as of the last completed close (P ends there), computed the same way as in
    training: the same crowd (that close's 1,000 most-traded names), the same percentiles."""
    names = [t for t in names if t in P["close"].columns]
    if not names:
        return pd.DataFrame(columns=list(OB_ALPHA_COLS))
    sub = {k: P[k].iloc[-hist:] for k in ("open", "high", "low", "close", "volume")}
    U = ob_alpha_universe(sub, top_n)
    crowd = set(U.columns[U.any(axis=0).to_numpy()])
    cols = [c for c in sub["close"].columns if c in crowd or c in set(names)]
    A = ob_alpha_frames(sub, cols)
    pairs = pd.DataFrame({"ticker": names, "asof": [sub["close"].index[-1]] * len(names)})
    al = ob_alpha_rows(A, U[cols], pairs)
    al.index = names
    return al


def ob_alpha_mat(rows: pd.DataFrame) -> np.ndarray:
    """The alpha inputs as a matrix, missing = 0 (the middle of the crowd)."""
    return np.nan_to_num(rows[list(OB_ALPHA_COLS)].to_numpy(np.float32), nan=0.0)


def ob_pca_fit(Am: np.ndarray, var: float = OB_PCA_VAR, kmax: int = OB_PCA_MAX) -> Dict[str, Any]:
    """Principal components of the alpha inputs (fit on training rows only): the fewest components that explain var
    of their variance, at most kmax. Unsupervised: it finds alphas that move together, not ones that predict."""
    mu = Am.mean(0)
    Z = Am - mu
    cov = (Z.T @ Z) / max(len(Z) - 1, 1)
    w, V = np.linalg.eigh(cov)
    o = np.argsort(w)[::-1]
    w, V = np.clip(w[o], 0, None), V[:, o]
    evr = w / w.sum() if w.sum() > 0 else np.zeros_like(w)
    k = int(min(kmax, np.searchsorted(np.cumsum(evr), var - 1e-12) + 1, len(w)))
    Vt = V[:, :k].T.copy()
    flip = np.sign(Vt[np.arange(k), np.abs(Vt).argmax(1)])          # the heaviest loading positive, for reading
    Vt *= flip[:, None]
    return {"mu": mu.astype(np.float32), "V": Vt.astype(np.float32), "k": k, "evr": evr.astype(np.float32)}


def ob_pca_apply(p: Dict[str, Any], Am: np.ndarray) -> np.ndarray:
    return ((Am - p["mu"]) @ p["V"].T).astype(np.float32)


def ob_mi_decile(x: np.ndarray, y: np.ndarray) -> float:
    """Mutual information (nats) between an alpha's decile in the crowd and a win: catches U-shapes a correlation
    misses. Every alpha uses the same ten bins, so their small-sample bias is the same and the ranking is fair."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 50 or len(np.unique(y)) < 2:
        return np.nan
    b = np.clip(np.floor((x + 0.5) * 10), 0, 9).astype(int)
    n = len(x)
    joint = np.zeros((10, 2))
    np.add.at(joint, (b, (y > 0.5).astype(int)), 1.0)
    pj = joint / n
    pb, py = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = pj * np.log(pj / (pb * py))
    return float(np.nansum(t))


def ob_select_fit(Am: np.ndarray, Y: np.ndarray, k: int = OB_SELECT_K) -> Dict[str, Any]:
    """The k alpha inputs most informative about a win on the training rows (decile mutual information, averaged
    over both heads)."""
    mi = np.array([np.nanmean([ob_mi_decile(Am[:, j], Y[:, h]) for h in range(Y.shape[1])]) for j in range(Am.shape[1])])
    order = np.argsort(np.nan_to_num(mi, nan=-1.0))[::-1]
    return {"idx": np.sort(order[:k]), "mi": mi.astype(np.float32)}


def ob_variant_fit(Am: Optional[np.ndarray], Y: np.ndarray, v: str) -> Dict[str, Any]:
    if v == "pca":
        return {"pca": ob_pca_fit(Am)}
    if v == "select":
        return {"select": ob_select_fit(Am, Y)}
    return {}


def ob_variant_X(Xb: np.ndarray, Am: Optional[np.ndarray], v: str, fit: Dict[str, Any]) -> np.ndarray:
    """The model's inputs for one input set: the 28 break inputs, plus every alpha, their components, or the most
    informative ones."""
    if v == "base" or Am is None:
        return Xb
    if v == "alphas":
        return np.hstack([Xb, Am]).astype(np.float32)
    if v == "pca":
        return np.hstack([Xb, ob_pca_apply(fit["pca"], Am)]).astype(np.float32)
    if v == "select":
        return np.hstack([Xb, Am[:, fit["select"]["idx"]]]).astype(np.float32)
    raise ValueError(v)


def ob_variant_names(v: str, fit: Dict[str, Any]) -> List[str]:
    if v == "alphas":
        return list(OB_STATIC) + list(OB_ALPHA_COLS)
    if v == "pca":
        return list(OB_STATIC) + [f"pc{i + 1}" for i in range(fit["pca"]["k"])]
    if v == "select":
        return list(OB_STATIC) + [OB_ALPHA_COLS[j] for j in fit["select"]["idx"]]
    return list(OB_STATIC)


def ob_col(w: str, h: str, v: str = "base", sel: bool = False) -> str:
    """Out-of-sample column names: the base inputs keep the original names (nn_intra, sel_gbm_swing), the others
    carry the input set (gbm.pca_intra)."""
    p = "sel_" if sel else ""
    return f"{p}{w}_{h}" if v == "base" else f"{p}{w}.{v}_{h}"


def ob_pca_describe(rows: pd.DataFrame, n_show: int = 6, top: int = 4) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptive PCA on every trade's alpha inputs: how much each component explains, and which alphas load on it
    (the redundancy the PCA input set compresses)."""
    if not ob_has_alphas(rows):
        return pd.DataFrame(), pd.DataFrame()
    g = rows.drop_duplicates(["ticker", "date"])
    p = ob_pca_fit(ob_alpha_mat(g), var=1.0, kmax=n_show)
    ev = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(p["evr"]))], "explains": p["evr"],
                       "cumulative": np.cumsum(p["evr"])}).head(max(n_show, OB_PCA_MAX))
    load = []
    for i in range(p["k"]):
        o = np.argsort(np.abs(p["V"][i]))[::-1][:top]
        load.append({"component": f"PC{i + 1}", "explains": float(p["evr"][i]),
                     "loads on": "; ".join(f"{'+' if p['V'][i, j] > 0 else '-'}{ob_alpha_label(OB_ALPHA_COLS[j])}" for j in o)})
    return ev, pd.DataFrame(load)


# ── 1 · breakout model: the network and the walk-forward ─────────────────────────────────────────────────────────
def ob_net(torch, n_static: int, n_ch: int = len(OB_CH), width: int = 32):
    nn = torch.nn

    class ObNet(nn.Module):
        """A small 1D CNN over the minute bars before the break, pooled (mean and max), joined with the static
        inputs, two logits: target before stop by the close, and within the swing window."""

        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(n_ch, width, 5, padding=2), nn.GELU(),
                                      nn.Conv1d(width, width, 5, padding=2), nn.GELU(), nn.Dropout(0.1))
            self.head = nn.Sequential(nn.Linear(2 * width + n_static, 64), nn.GELU(), nn.Dropout(0.2),
                                      nn.Linear(64, len(OB_HEADS)))

        def forward(self, xs, xq):
            h = self.conv(xq.transpose(1, 2))
            z = torch.cat([h.mean(dim=2), h.amax(dim=2), xs], dim=1)
            return self.head(z)
    return ObNet()


def ob_fit_nn(Xs: np.ndarray, Xq: np.ndarray, Y: np.ndarray, val_frac: float = 0.15, epochs: int = 30,
              seed: int = 7, lr: float = 1e-3, batch: int = 256, patience: int = 4) -> Optional[Dict[str, Any]]:
    """Trains the network on rows in time order; the last val_frac of them (the latest dates) decides early stopping.
    Inputs are standardized with the training rows' means and spreads (kept with the model). Y: [n, 2] with NaN
    where a head has no label."""
    torch = _torch()
    if torch is None or len(Xs) < 200:
        return None
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(Xs)
    nv = max(int(n * val_frac), 50)
    tr_, va_ = np.arange(0, n - nv), np.arange(n - nv, n)
    mu_s, sd_s = Xs[tr_].mean(0), Xs[tr_].std(0) + 1e-6
    mu_q, sd_q = Xq[tr_].reshape(-1, Xq.shape[2]).mean(0), Xq[tr_].reshape(-1, Xq.shape[2]).std(0) + 1e-6
    S = torch.tensor(np.clip((Xs - mu_s) / sd_s, -6, 6), dtype=torch.float32)
    Q = torch.tensor(np.clip((Xq - mu_q) / sd_q, -6, 6), dtype=torch.float32)
    Yt = torch.tensor(np.nan_to_num(Y, nan=0.0), dtype=torch.float32)
    M = torch.tensor(np.isfinite(Y).astype(np.float32))
    net = ob_net(torch, Xs.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")

    def loss_on(ix):
        out = net(S[ix], Q[ix])
        l_ = bce(out, Yt[ix]) * M[ix]
        return l_.sum() / M[ix].sum().clamp(min=1.0)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr_)
        for b in range(0, len(perm), batch):
            ix = torch.tensor(perm[b:b + batch])
            opt.zero_grad()
            loss_on(ix).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(loss_on(torch.tensor(va_)))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return {"net": net, "mu_s": mu_s, "sd_s": sd_s, "mu_q": mu_q, "sd_q": sd_q, "n_static": Xs.shape[1], "epochs": ep + 1,
            "val_loss": best}


def ob_predict_nn(model: Dict[str, Any], Xs: np.ndarray, Xq: np.ndarray) -> np.ndarray:
    torch = _torch()
    S = torch.tensor(np.clip((Xs - model["mu_s"]) / model["sd_s"], -6, 6), dtype=torch.float32)
    Q = torch.tensor(np.clip((Xq - model["mu_q"]) / model["sd_q"], -6, 6), dtype=torch.float32)
    with torch.no_grad():
        return torch.sigmoid(model["net"](S, Q)).numpy()


def ob_tab(rows: pd.DataFrame) -> np.ndarray:
    return rows[[f"x_{k}" for k in OB_STATIC]].to_numpy(np.float32)


def ob_folds(dates: pd.Series, n_folds: int = 6, min_train: float = 0.4, embargo_sessions: int = 8) -> List[Dict[str, Any]]:
    """Walk-forward: the dates after the first min_train share are cut into n_folds blocks; each block is scored by a
    model trained on rows dated before the block's start less an embargo of trading sessions (the swing window plus
    slack). Sessions, not calendar days: a Monday test block must not keep Friday gap days whose swing labels read
    Monday–Thursday prices inside the test window."""
    d = pd.to_datetime(dates)
    u = np.array(sorted(d.unique()))
    if len(u) < 40:
        return []
    first = int(len(u) * min_train)
    cuts = np.array_split(np.arange(first, len(u)), n_folds)
    out = []
    for c_ in cuts:
        if not len(c_):
            continue
        i0 = int(c_[0])
        t0, t1 = u[i0], u[c_[-1]]
        # train dates strictly before the embargo_sessions-th unique event date prior to the test block
        if i0 >= embargo_sessions:
            train = np.flatnonzero(d < pd.Timestamp(u[i0 - embargo_sessions]))
        else:
            train = np.array([], dtype=int)
        out.append({"test_start": pd.Timestamp(t0), "test_end": pd.Timestamp(t1),
                    "train": train, "test": np.flatnonzero((d >= t0) & (d <= t1))})
    return [f for f in out if len(f["train"]) >= 200 and len(f["test"])]


def ob_perm(predict, X: np.ndarray, Y: np.ndarray, names: Sequence[str], cols: Sequence[int], seed: int = 3) -> List[Dict[str, Any]]:
    """Permutation importance on a test block: each input shuffled in turn, the drop in AUC per head. Inputs that
    move together share the credit (shuffling one leaves its twin), so read it with the PCA table."""
    rng = np.random.default_rng(seed)
    p0 = predict(X)
    base = [ml_auc(Y[:, hj], p0[:, hj]) for hj in range(Y.shape[1])]
    out = []
    for j in cols:
        Xp = X.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        p1 = predict(Xp)
        for hj, h in enumerate(OB_HEADS):
            if np.isfinite(base[hj]):
                out.append({"feature": names[j], "head": h, "auc_drop": base[hj] - ml_auc(Y[:, hj], p1[:, hj])})
    return out


def ob_walk_forward(rows: pd.DataFrame, seqs: np.ndarray, n_folds: int = 6, use_nn: bool = True, top_q: float = 0.2,
                    progress=None, variants: Optional[Sequence[str]] = None, perm: bool = True) -> Dict[str, Any]:
    """Out-of-sample probabilities from the network and from boosted trees on the same inputs (the trees see the
    static inputs, which include the sequence's summaries: pace, VWAP distance, position in the range). Each fold's
    selection threshold is the top_q cut of that model's scores on its own validation rows, so it is fixed before the
    test block.
    With alpha inputs on the trades, each input set in `variants` is run the same way: the 28 break inputs alone
    (base), plus every alpha, plus their principal components, plus the most informative ones. The components and
    the selection are fit on each fold's training rows only. On the every-alpha set, permutation importance on each
    test block says which inputs the models lean on."""
    rows = rows.reset_index(drop=True)
    X = ob_tab(rows)
    Y = rows[["intra_win", "swing_win"]].to_numpy(float)
    has_al = ob_has_alphas(rows)
    Am = ob_alpha_mat(rows) if has_al else None
    vs = [v for v in (variants or (OB_VARIANTS if has_al else ("base",))) if v == "base" or has_al]
    if "base" not in vs:
        vs = ["base"] + vs
    folds = ob_folds(rows["date"], n_folds)
    cols_ = [ob_col(w, h, v, s) for v in vs for s in (False, True) for w in ("nn", "gbm") for h in OB_HEADS]
    oos = pd.DataFrame(np.nan, index=rows.index, columns=cols_ + ["fold"], dtype=float)
    info, perm_rows, fits = [], [], []
    gk = _gbm_kind()
    nn_on = use_nn and _torch() is not None
    steps = max(len(folds) * len(vs), 1)
    for fi, f in enumerate(folds):
        tr, te = f["train"], f["test"]
        nv = max(int(len(tr) * 0.15), 50)
        va = tr[-nv:]
        rec = {"fold": fi + 1, "test_start": f["test_start"], "test_end": f["test_end"], "train": len(tr), "test": len(te)}
        oos.loc[te, "fold"] = fi + 1
        for vi, v in enumerate(vs):
            if progress is not None:
                progress((fi * len(vs) + vi) / steps, f"Fold {fi + 1} of {len(folds)}, inputs {OB_VAR_LABEL[v]}: "
                                                      f"training on {len(tr):,} trades")
            fit = ob_variant_fit(Am[tr] if Am is not None else None, Y[tr], v)
            Xv = ob_variant_X(X, Am, v, fit)
            fits.append({"fold": fi + 1, "variant": v,
                         **({"pca_k": fit["pca"]["k"], "pca_explained": float(np.cumsum(fit["pca"]["evr"])[fit["pca"]["k"] - 1])}
                            if "pca" in fit else {}),
                         **({"selected": [OB_ALPHA_COLS[j] for j in fit["select"]["idx"]], "mi": fit["select"]["mi"]}
                            if "select" in fit else {})})
            names = ob_variant_names(v, fit)
            if use_nn:
                mdl = ob_fit_nn(Xv[tr], seqs[tr], Y[tr])
                if mdl is not None:
                    pv, pt = ob_predict_nn(mdl, Xv[va], seqs[va]), ob_predict_nn(mdl, Xv[te], seqs[te])
                    for hj, h in enumerate(OB_HEADS):
                        cut = np.nanquantile(pv[:, hj], 1 - top_q)
                        oos.loc[te, ob_col("nn", h, v)] = pt[:, hj]
                        oos.loc[te, ob_col("nn", h, v, True)] = (pt[:, hj] >= cut).astype(float)
                    rec["nn_epochs" if v == "base" else f"nn_epochs.{v}"] = mdl["epochs"]
                    if perm and v == "alphas":
                        sq_te = seqs[te]
                        for r_ in ob_perm(lambda Z: ob_predict_nn(mdl, Z, sq_te), Xv[te], Y[te], names, range(Xv.shape[1])):
                            perm_rows.append({"fold": fi + 1, "model": "nn", **r_})
            if gk:
                gms = {}
                for hj, h in enumerate(OB_HEADS):
                    ok_tr = np.isfinite(Y[tr, hj])
                    if ok_tr.sum() < 200 or len(np.unique(Y[tr, hj][ok_tr])) < 2:
                        continue
                    tr_fit = tr[ok_tr][:-nv] if ok_tr.sum() > 2 * nv else tr[ok_tr]
                    g = ml_gbm_fit(Xv[tr_fit], Y[tr_fit, hj])
                    gms[h] = g
                    pv_ = ml_gbm_predict(g, Xv[va])
                    cut = np.nanquantile(pv_, 1 - top_q)
                    pt_ = ml_gbm_predict(g, Xv[te])
                    oos.loc[te, ob_col("gbm", h, v)] = pt_
                    oos.loc[te, ob_col("gbm", h, v, True)] = (pt_ >= cut).astype(float)
                if perm and v == "alphas" and len(gms) == len(OB_HEADS):
                    pred = lambda Z: np.stack([ml_gbm_predict(gms[h], Z) for h in OB_HEADS], axis=1)
                    for r_ in ob_perm(pred, Xv[te], Y[te], names, range(Xv.shape[1])):
                        perm_rows.append({"fold": fi + 1, "model": "gbm", **r_})
        info.append(rec)
    keep = [c for c in oos.columns if c == "fold" or oos[c].notna().any() or not ("." in c)]
    return {"oos": oos[keep], "folds": pd.DataFrame(info), "gbm": gk, "nn": nn_on, "variants": list(vs),
            "perm": pd.DataFrame(perm_rows), "fits": pd.DataFrame(fits)}


def ob_daily_diff(d: pd.DataFrame, a: str, b: Optional[str], col: str) -> Tuple[float, float, int, float, float]:
    """Paired by day: the average R of trades picked by `a` less the average of `b`'s picks (b None: every trade that
    day). Returns (mean, Newey-West t, days, first-half mean, second-half mean)."""
    g = d.groupby("date")
    pa = g.apply(lambda x: x.loc[x[a] == 1, col].mean() if (x[a] == 1).any() else np.nan)
    pb = g.apply(lambda x: x[col].mean()) if b is None else g.apply(
        lambda x: x.loc[x[b] == 1, col].mean() if (x[b] == 1).any() else np.nan)
    dif = (pa - pb).dropna()
    if len(dif) < 10:
        return np.nan, np.nan, len(dif), np.nan, np.nan
    m, se = lg_nw(dif.to_numpy(), 5)
    h = len(dif) // 2
    return m, (m / se if se and np.isfinite(se) and se > 0 else np.nan), len(dif), float(dif.iloc[:h].mean()), float(dif.iloc[h:].mean())


def _ob_stats(x: pd.DataFrame, w: str, h: str, v: str = "base") -> Optional[Dict[str, Any]]:
    """One model on one input set, one head, one range: AUC, its picks' average R, the edge over every break paired
    by day (Newey-West t, both halves) and the picks' own t."""
    col, win = f"{h}_R", f"{h}_win"
    sc_, sl_ = ob_col(w, h, v), ob_col(w, h, v, True)
    if sc_ not in x or x[sc_].isna().all():
        return None
    s = x[x[sl_] == 1]
    out = {"auc": ml_auc(x[win], x[sc_]), "R": float(s[col].mean()) if len(s) else np.nan, "n": len(s)}
    e, t, nd, a1, a2 = ob_daily_diff(x, sl_, None, col)
    out["edge"], out["t"], out["halves"] = e, t, bool(np.isfinite(a1) and a1 > 0 and a2 > 0)
    pdays = s.groupby("date")[col].mean()
    mu_p, se_p = lg_nw(pdays.to_numpy(), 5) if len(pdays) >= 10 else (np.nan, np.nan)
    out["t_pick"] = mu_p / se_p if se_p and np.isfinite(se_p) and se_p > 0 else np.nan
    return out


def ob_score_variants(rows: pd.DataFrame, wf: Dict[str, Any]) -> pd.DataFrame:
    """Every input set x model x range x head, long: the same statistics as the scoreboard, plus the comparison that
    answers 'do the alphas add information?': the picks with the alpha inputs against the same model's picks without
    them, paired by day (Newey-West t, both halves), with Benjamini-Hochberg q across every such comparison.
    Status: ADDS INFORMATION at t >= 2.5, both halves, q <= 0.10; MAYBE at t >= 2; WORSE at t <= -2 (the extra
    inputs cost more than they gave: overfitting); NO DIFFERENCE otherwise."""
    vs = wf.get("variants") or ["base"]
    d = pd.concat([rows.reset_index(drop=True), wf["oos"].reset_index(drop=True)], axis=1)
    d = d[d["fold"].notna()]
    out = []
    for m in sorted(d["m"].unique()):
        dm = d[d["m"] == m]
        for h in OB_HEADS:
            col = f"{h}_R"
            x = dm[dm[col].notna()]
            if len(x) < 30:
                continue
            for v in vs:
                for w in ("nn", "gbm"):
                    st_ = _ob_stats(x, w, h, v)
                    if st_ is None:
                        continue
                    rec = {"m": int(m), "head": h, "inputs": v, "model": w, **st_}
                    if v != "base" and ob_col(w, h) in x and x[ob_col(w, h)].notna().any():
                        e, t, nd, a1, a2 = ob_daily_diff(x, ob_col(w, h, v, True), ob_col(w, h, "base", True), col)
                        rec.update({"vs_base": e, "t_vs_base": t, "halves_vs_base": bool(np.isfinite(a1) and a1 > 0 and a2 > 0),
                                    "p_vs_base": math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else np.nan})
                    out.append(rec)
    V = pd.DataFrame(out)
    if not len(V):
        return V
    for c_ in ("vs_base", "t_vs_base", "halves_vs_base", "p_vs_base"):
        if c_ not in V:
            V[c_] = np.nan
    V["q_vs_base"] = lg_bh(V["p_vs_base"].to_numpy(float))

    def status(r):
        if r["inputs"] == "base":
            return "WITHOUT ALPHAS"
        t = _n(r.get("t_vs_base"), np.nan)
        if not np.isfinite(t):
            return "NO DIFFERENCE"
        if t >= ML_T_USE and bool(r.get("halves_vs_base")) and _n(r.get("q_vs_base"), 1) <= 0.10:
            return "ADDS INFORMATION"
        if t >= 2.0:
            return "MAYBE"
        if t <= -2.0:
            return "WORSE"
        return "NO DIFFERENCE"
    V["status"] = [status(r) for r in V.to_dict("records")]
    return V


def ob_score(rows: pd.DataFrame, wf: Dict[str, Any]) -> pd.DataFrame:
    """Per opening range and head: every trade's average R (the strategy itself), each model's AUC and the average R
    of its picks, the paired-by-day edges, and a verdict. With alpha input sets in the walk-forward, the verdict can
    move to a model with alphas, but only when those picks beat the same model without them (ob_score_variants:
    ADDS INFORMATION) and also pass the usual bar: beat every break and make money on their own. `use` names the
    model today's odds should come from."""
    d = pd.concat([rows.reset_index(drop=True), wf["oos"].reset_index(drop=True)], axis=1)
    d = d[d["fold"].notna()]
    V = ob_score_variants(rows, wf) if len(wf.get("variants") or []) > 1 else pd.DataFrame()
    out = []
    for m in sorted(d["m"].unique()):
        dm = d[d["m"] == m]
        for h in OB_HEADS:
            col, win = f"{h}_R", f"{h}_win"
            x = dm[dm[col].notna()]
            if len(x) < 30:
                continue
            per_day = x.groupby("date")[col].mean()
            mu, se = lg_nw(per_day.to_numpy(), 5)
            rec = {"m": int(m), "head": h, "trades": len(x), "days": x["date"].nunique(), "win_all": float(x[win].mean()),
                   "R_all": float(x[col].mean()), "t_all": mu / se if se and se > 0 else np.nan}
            for w in ("nn", "gbm"):
                st_ = _ob_stats(x, w, h)
                if st_ is None:
                    continue
                rec[f"auc_{w}"], rec[f"R_{w}"], rec[f"n_{w}"] = st_["auc"], st_["R"], st_["n"]
                rec[f"edge_{w}"], rec[f"t_{w}"], rec[f"halves_{w}"], rec[f"t_pick_{w}"] = (
                    st_["edge"], st_["t"], st_["halves"], st_["t_pick"])
            if "R_nn" in rec and "R_gbm" in rec:
                e, t, nd, a1, a2 = ob_daily_diff(x, "sel_nn_" + h, "sel_gbm_" + h, col)
                rec["nn_vs_gbm"], rec["t_nn_vs_gbm"] = e, t
            rec["verdict"] = ob_verdict(rec)
            rec["use"] = {"USE THE NETWORK": "nn", "USE THE TREES": "gbm"}.get(rec["verdict"], "")
            if len(V):
                cand = V[(V["m"] == m) & (V["head"] == h) & (V["inputs"] != "base")]
                if len(cand):
                    best = cand.sort_values("t_vs_base", ascending=False, na_position="last").iloc[0]
                    rec["alphas"] = best["status"]
                    rec["alphas_best"] = f"{'network' if best['model'] == 'nn' else 'trees'} {OB_VAR_LABEL[best['inputs']]}"
                    rec["t_alphas"] = best["t_vs_base"]
                    ok = cand[(cand["status"] == "ADDS INFORMATION") & (cand["t"] >= ML_T_USE) & cand["halves"]
                              & (cand["t_pick"] >= 2.0)]
                    if len(ok):
                        b = ok.sort_values("R", ascending=False).iloc[0]
                        if not rec["use"] or b["R"] > _n(rec.get(f"R_{rec['use']}"), -9):
                            rec["verdict"] = f"USE THE {'NETWORK' if b['model'] == 'nn' else 'TREES'}{OB_VAR_SHORT[b['inputs']]}"
                            rec["use"] = f"{b['model']}.{b['inputs']}"
            out.append(rec)
    return pd.DataFrame(out)


def ob_importance(wf: Dict[str, Any], alpha_only: bool = True) -> pd.DataFrame:
    """Permutation importance from the every-alpha input set, by input, model and head: the average AUC lost when
    the input is shuffled across the test blocks, how many blocks it helped in, and a t across blocks. Joined with
    how often the selection picked it (folds) and its average mutual information with a win."""
    P_ = wf.get("perm")
    if P_ is None or not len(P_):
        return pd.DataFrame()
    g = P_.groupby(["feature", "model", "head"])["auc_drop"]
    T = g.agg(["mean", "std", "count"]).reset_index()
    T["blocks_helped"] = g.apply(lambda s: int((s > 0).sum())).to_numpy()
    T["t"] = T["mean"] / (T["std"] / np.sqrt(T["count"])).replace(0, np.nan)
    if alpha_only:
        T = T[T["feature"].str.startswith("al_")]
    fits = wf.get("fits")
    if fits is not None and len(fits) and "selected" in fits:
        sel = fits[fits["variant"] == "select"]
        cnt = pd.Series([c for s in sel["selected"] for c in s]).value_counts()
        mi = pd.DataFrame(np.stack(sel["mi"].to_numpy()), columns=list(OB_ALPHA_COLS)).mean() if len(sel) else pd.Series(dtype=float)
        T["selected_folds"] = T["feature"].map(cnt).fillna(0).astype(int)
        T["mi"] = T["feature"].map(mi)
    T["input"] = T["feature"].map(ob_alpha_label)
    return T.rename(columns={"mean": "auc_drop", "count": "blocks"}).sort_values("auc_drop", ascending=False).reset_index(drop=True)


def ob_verdict(r: Dict[str, Any]) -> str:
    """A model is recommended when its picks beat taking every break (paired by day, t >= 2.5, both halves) AND the
    picks themselves make money after costs (t >= 2); picks that only lose less than the rest get LOSES LESS."""
    def beats(w):
        return _n(r.get(f"t_{w}"), 0) >= ML_T_USE and bool(r.get(f"halves_{w}"))

    def pays(w):
        return _n(r.get(f"t_pick_{w}"), 0) >= 2.0
    nn_ok = beats("nn") and pays("nn") and _n(r.get("t_nn_vs_gbm"), 0) >= 0
    gb_ok = beats("gbm") and pays("gbm")
    if nn_ok and (not gb_ok or _n(r.get("R_nn"), -9) >= _n(r.get("R_gbm"), -9)):
        return "USE THE NETWORK"
    if gb_ok:
        return "USE THE TREES"
    if beats("nn") or beats("gbm"):
        return "LOSES LESS, STILL LOSES" if r["R_all"] < 0 else "BETTER, NOT YET SURE"
    if r["R_all"] > 0 and _n(r.get("t_all"), 0) >= 2:
        return "TAKE THEM ALL"
    if r["R_all"] < 0 and _n(r.get("t_all"), 0) <= -2:
        return "AVOID"
    return "NO EDGE YET"


def _ob_fit_models(X: np.ndarray, seqs: np.ndarray, Y: np.ndarray, use_nn: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if use_nn:
        mdl = ob_fit_nn(X, seqs, Y)
        if mdl is not None:
            out["nn"] = {k: v for k, v in mdl.items() if k != "net"}
            out["nn"]["state"] = {k: v.cpu().numpy() for k, v in mdl["net"].state_dict().items()}
    if _gbm_kind():
        out["gbm"] = {}
        for hj, h in enumerate(OB_HEADS):
            ok = np.isfinite(Y[:, hj])
            if ok.sum() >= 200 and len(np.unique(Y[ok, hj])) == 2:
                out["gbm"][h] = ml_gbm_fit(X[ok], Y[ok, hj])
    return out


def ob_fit_final(rows: pd.DataFrame, seqs: np.ndarray, use_nn: bool = True,
                 variants: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Models on every trade, for scoring today's breaks: the base inputs, and each alpha input set in `variants`
    (its components or selection fit on every trade, kept with the model)."""
    X = ob_tab(rows)
    Y = rows[["intra_win", "swing_win"]].to_numpy(float)
    out: Dict[str, Any] = {"features": OB_STATIC, "n": len(rows), "built": datetime.now().isoformat(timespec="seconds")}
    out.update(_ob_fit_models(X, seqs, Y, use_nn))
    others = [v for v in (variants or []) if v != "base"]
    if others and ob_has_alphas(rows):
        Am = ob_alpha_mat(rows)
        out["variants"] = {}
        for v in others:
            fit = ob_variant_fit(Am, Y, v)
            out["variants"][v] = {"fit": fit, "names": ob_variant_names(v, fit),
                                  **_ob_fit_models(ob_variant_X(X, Am, v, fit), seqs, Y, use_nn)}
    return out


def ob_restore_nn(saved: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    torch = _torch()
    if torch is None or not saved or "nn" not in saved:
        return None
    s = saved["nn"]
    net = ob_net(torch, int(s["n_static"]))
    net.load_state_dict({k: torch.tensor(v) for k, v in s["state"].items()})
    net.eval()
    return {**{k: v for k, v in s.items() if k != "state"}, "net": net}


# ── today's breaks ───────────────────────────────────────────────────────────────────────────────────────────────
def ob_context_today(P: Dict[str, pd.DataFrame], names: List[str], today: date, opens: Dict[str, float]) -> pd.DataFrame:
    """Prior-close context for today's gappers, computed exactly as in training: the panel plus a row for today with
    only the open filled; RS ranked inside the same ever-qualify floor training uses (not the full unfiltered panel)."""
    tday = pd.Timestamp(today)
    C, V = P["close"], P["volume"]
    keep = ((C * V).max() >= OB_DEFAULTS["pxvol"] * 1e6) & (C.max() >= OB_DEFAULTS["min_px"])
    keep_cols = [c for c in C.columns if bool(keep.get(c, False))]
    if not keep_cols:
        keep_cols = list(C.columns)
    # include today's gappers even if they sit outside the floor (same as training attach)
    cols = list(dict.fromkeys(list(keep_cols) + list(names)))
    mkt = np.exp(np.log(C[cols]).diff().median(axis=1).fillna(0).cumsum())
    mkt = pd.concat([mkt, pd.Series([mkt.iloc[-1]], index=[tday])])
    sub = {}
    for k in ("open", "high", "low", "close", "volume"):
        x = P[k][cols].iloc[-300:]
        sub[k] = pd.concat([x, pd.DataFrame([[np.nan] * len(cols)], index=[tday], columns=cols)])
    sub["open"].loc[tday, names] = [opens.get(t, np.nan) for t in names]
    ctx = ob_daily_context(sub, mkt)
    out = pd.DataFrame({k: v.iloc[-1] for k, v in ctx.items()}).reindex(names)
    return out


def ob_use_map(score: Optional[pd.DataFrame]) -> Dict[Tuple[int, str], str]:
    """(range, head) -> the model the verdict recommends ('gbm', 'nn', 'gbm.pca', ...)."""
    if score is None or not len(score) or "use" not in score:
        return {}
    return {(int(r["m"]), r["head"]): r["use"] for r in score.to_dict("records") if r.get("use")}


def ob_use_label(u: str) -> str:
    w, _, v = u.partition(".")
    return f"{'network' if w == 'nn' else 'trees'} {OB_VAR_LABEL.get(v or 'base', '')}".strip()


def ob_today(client, P: Dict[str, pd.DataFrame], cands: List[str], today: date, opens: Dict[str, float],
             mkt_gap: float, saved: Optional[Dict[str, Any]], ms: Sequence[int] = OB_MS,
             alpha_today: Optional[pd.DataFrame] = None, use: Optional[Dict[Tuple[int, str], str]] = None) -> pd.DataFrame:
    """Today's gappers: the break so far per range, and each saved model's odds once it breaks. With the alpha
    inputs (as of the prior close) every alpha model scores too, and best_<head> carries the odds from the model
    the verdict recommends for that range and head (blank when none is recommended)."""
    names = [t for t in cands if t in P["close"].columns]
    if not names:
        return pd.DataFrame()
    ctx = ob_context_today(P, names, today, opens)
    net = ob_restore_nn(saved) if saved else None
    var = (saved or {}).get("variants") or {}
    nets_v = {v: ob_restore_nn(ent) for v, ent in var.items()}
    rows = []
    now = now_et()
    for t in names:
        try:
            mb = client.minute(t, today)
        except Exception:
            mb = None
        ev = {**ctx.loc[t].to_dict(), "mkt_gap": mkt_gap}
        a_row = None
        if alpha_today is not None and t in alpha_today.index:
            a_row = np.nan_to_num(alpha_today.loc[[t], list(OB_ALPHA_COLS)].to_numpy(np.float32), nan=0.0)
        for m in ms:
            rec = {"ticker": t, "m": m, "gap": ev.get("gap")}
            if alpha_today is not None and t in alpha_today.index:
                rec["alpha_composite"] = float(alpha_today.at[t, "al_composite"]) + 0.5
            br = ob_break(mb, today, m) if (mb is not None and len(mb)) else None
            ready = now.replace(tzinfo=None) >= datetime.combine(today, datetime.min.time()) + timedelta(minutes=570 + m + 16)
            if br is None:
                rec["status"] = "range still forming (bars arrive 15 minutes late)" if not ready else "no bars yet"
            elif not br["trig"]:
                rec.update({"orh": br["orh"], "orl": br["orl"], "status": "no break yet"})
            else:
                st_, sq = ob_features(mb, today, br, ev)
                xs = np.array([[st_[k] for k in OB_STATIC]], np.float32)
                rec.update({"orh": br["orh"], "orl": br["orl"], "status": f"broke at {br['entry_time']:%H:%M}",
                            "fill": br["fill"], "stop": br["stop"], "risk_pct": br["R"] / br["fill"],
                            "target_2r": br["fill"] + 2 * br["R"]})
                probs: Dict[str, float] = {}
                if net is not None:
                    p = ob_predict_nn(net, xs, sq[None])[0]
                    rec["nn_intra"], rec["nn_swing"] = float(p[0]), float(p[1])
                    probs.update({"nn|intra": float(p[0]), "nn|swing": float(p[1])})
                for h in OB_HEADS:
                    g = (saved or {}).get("gbm", {}).get(h)
                    if g is not None:
                        rec[f"gbm_{h}"] = float(ml_gbm_predict(g, xs)[0])
                        probs[f"gbm|{h}"] = rec[f"gbm_{h}"]
                if a_row is not None:
                    for v, ent in var.items():
                        Xv = ob_variant_X(xs, a_row, v, ent["fit"])
                        if nets_v.get(v) is not None:
                            p = ob_predict_nn(nets_v[v], Xv, sq[None])[0]
                            probs.update({f"nn.{v}|intra": float(p[0]), f"nn.{v}|swing": float(p[1])})
                        for h in OB_HEADS:
                            g = (ent.get("gbm") or {}).get(h)
                            if g is not None:
                                probs[f"gbm.{v}|{h}"] = float(ml_gbm_predict(g, Xv)[0])
                for h in OB_HEADS:
                    u = (use or {}).get((int(m), h))
                    if u and f"{u}|{h}" in probs:
                        rec[f"best_{h}"] = probs[f"{u}|{h}"]
                        rec[f"best_{h}_by"] = ob_use_label(u)
            rows.append(rec)
    return pd.DataFrame(rows)


# ── the tabs ─────────────────────────────────────────────────────────────────────────────────────────────────────
def ml_panel(cfg, bars: Dict[str, pd.DataFrame], years: int, progress=None) -> Tuple[Optional[Dict[str, pd.DataFrame]], str]:
    """The survivorship-free whole-market panel (Massive grouped daily bars, delisted names included; shared with the
    Setup ledger's market universe), or the demo market."""
    n = int(years * 252 + 300)
    if cfg["source"] == "massive" and cfg.get("key"):
        mk = memo(("ml_panel", n, last_completed_session().isoformat()),
                  lambda: lg_market_panel(n, cfg["key"], 3.0, 10.0, progress), capacity=2)
        return (mk["P"], mk["label"]) if mk else (None, "the whole-market panel didn't load")
    if cfg["source"] == "demo":
        mk = memo(("lk_demo_whole_ml",), lambda: lg_demo_market(bars), capacity=2)
        P = {k: v.iloc[-n:] for k, v in mk["P"].items()}
        return P, f"Demo market: {P['close'].shape[1]:,} synthetic names, delisted ones included"
    return None, "the learned models need Massive (whole-market bars) or Demo"


def ml_torch_note() -> None:
    if _torch() is None:
        warnbox("PyTorch isn't installed, so the network is skipped: install it with `pip install torch` (on Windows "
                "the default is the CPU build) and restart the app. The boosted trees and the baselines still run.")
    gk = _gbm_kind()
    if not gk:
        note("Neither LightGBM nor scikit-learn is installed: `pip install lightgbm` adds the trees benchmark.")


def ob_importance_by_category(imp: pd.DataFrame, h: str) -> pd.DataFrame:
    """Permutation importance added up by alpha category (its alphas and its category score), per model, with the
    category's strongest input and what high and low mean."""
    if imp is None or not len(imp):
        return pd.DataFrame()
    it = imp[imp["head"] == h].copy()
    it["cat"] = it["feature"].map(am_alpha_cat)
    it = it[it["cat"].isin(OB_ALPHA_CATS)]
    if not len(it):
        return pd.DataFrame()
    rows = []
    for cat, d in it.groupby("cat"):
        g = d[d["model"] == "gbm"]
        n_ = d[d["model"] == "nn"]
        hi, lo = AM_CAT_SIDES.get(cat, ("", ""))
        rows.append({"category": AM_CAT_LABEL.get(cat, cat), "_c": cat,
                     "auc_drop_gbm": float(g["auc_drop"].sum()) if len(g) else np.nan,
                     "auc_drop_nn": float(n_["auc_drop"].sum()) if len(n_) else np.nan,
                     "helping": int((g["auc_drop"] > 0).sum()) if len(g) else 0, "inputs": int(d["feature"].nunique()),
                     "top": g.sort_values("auc_drop", ascending=False)["input"].iloc[0] if len(g) else "",
                     "high_means": hi, "low_means": lo})
    out = pd.DataFrame(rows)
    sort_c = "auc_drop_gbm" if out["auc_drop_gbm"].notna().any() else "auc_drop_nn"
    return out.sort_values(sort_c, ascending=False).drop(columns=["_c"]).reset_index(drop=True)


ML_GUIDE = """
**Why these two.** A neural network earns its place where there are many independent examples or a custom loss
trees can't use. Breakouts on gap days give thousands of trades with a sequence (the minute bars) to read; the
ranker needs a loss that is the thing you want (cross-sectional correlation with future returns), which a network
optimizes directly. On plain tabular data trees usually win (Grinsztajn, Oyallon and Varoquaux 2022), and even on
sixty years of US stocks shallow networks only edged trees (Gu, Kelly and Xiu 2020), so both tabs make the network
beat trees and a simple rule out of sample before recommending it.

**Breakout model.**
- *Gap days:* every US common stock (delisted ones included) with a gap at the open of 4%+ that passed Luk's
  Premarket filters on the prior close: 10-day average volume over 500K, the prior day's price x volume over $50M,
  1-week volatility over 3.5% (the average daily high-low range), $3 and up; at most 25 a day, biggest gaps first.
- *The trade:* the opening range is the first 5, 15 or 30 minutes; the entry is the first minute bar after it trading
  over its high (filled at the high, or the bar's open if it opened above); the stop is the session's low before
  that bar (at least 0.2% away); the target is 2R. Intraday: target, stop or the close. Swing: target or stop within
  five sessions (daily bars after the first; a gap through a level fills at the open; both levels in one bar count
  as the stop), else the fifth close. An entry bar that also trades through the stop counts as stopped. 5bp a side.
- *Inputs, all known at the break:* the last 60 minute bars before it (return, range, body, volume pace, position in
  the opening range, distance from VWAP, scaled by the stock's ADR), and the gap, the pre-market's volume and range,
  the range's width, the risk, the volume pace so far, VWAP distance, where the price sits in the day, the prior
  close's trend and extension (1-week, 1-month and 3-month performance, the 21 and 50-day EMAs, EMA convergence,
  the 52-week high, ADR, volatility, dollar volume, RS) and the market's gap and trend that morning.
- *Network:* two 1D convolutions over the minute bars, pooled, joined with the static inputs, two outputs (intraday,
  swing), trained with early stopping on the latest 15% of each training period.
- *Trees:* boosted trees on the static inputs (which include the sequence's summaries).
- *Walk-forward:* six test blocks after the first 40% of the dates; each trained on trades dated more than eight
  days before the block. Each model's picks are its top fifth by score, the cut set on validation rows.

**The alpha engine's inputs (breakout model).**
- *What:* for every gap day, the engine's 27 alphas (as in the learned ranker; the industry-neutral three need an
  industry map) at the PRIOR close, each placed among that close's 1,000 most-traded names ($5 and up) as a
  percentile, plus the six category scores and the composite built the way the Alpha engine builds them, also ranked
  against those 1,000. A gapper outside the 1,000 is still placed among them. The panel is cut at the prior close, so
  the gap day can't leak in. Today's gappers get the same inputs from the last completed close.
- *Four input sets, same walk-forward, network and trees:* the 28 break inputs alone; plus every alpha input (34);
  plus their principal components (the fewest that explain 80% of their variance, at most eight); plus the eight
  with the most mutual information with a win (an alpha's decile against win or lose, so a U-shape counts). The
  components and the selection are fit on each fold's training rows only.
- *The test:* each alpha model's picks against the same model's picks without alphas, paired by day.
  ADDS INFORMATION at a Newey-West t of 2.5+, positive in both halves, and a Benjamini-Hochberg q of 0.10 or less
  across every comparison (three sets x two models x ranges x heads is a lot of tries). The verdict moves to an alpha
  model only when it also passes the usual bar (beats every break, and its picks make money on their own).
- *Which alphas matter:* permutation importance on each test block (shuffle one input, measure the AUC lost) in the
  models that saw every alpha, how often the selection picked each one, and a PCA table of how the alphas group.
  PCA is unsupervised: it finds alphas that say the same thing, not ones that predict; the comparison decides.
- *Why it might not help:* the alphas were built to rank stocks over days, not to call the first hours after a gap,
  and the break inputs already carry the trend, extension, RS and volume context. If they help anywhere, the swing
  head (five sessions, closer to their horizon) is the likelier place.

**Learned ranker.**
- *Universe:* each day's 1,000 most-traded US common stocks by 20-day median dollar volume, $5 and up, from the
  whole-market panel (delisted names included, so failures count).
- *Inputs:* the engine's 27 alphas (the three industry-neutral ones need an industry map the whole market doesn't
  have), each as a percentile across the day's universe, plus dollar-volume and volatility ranks and the market's
  20-day return and volatility.
- *Targets:* the return from the next open to the close 5, 10 and 20 sessions later (a delisted name exits at its
  last price), ranked across the universe.
- *Network:* a two-layer net, one output per horizon, trained on whole days with the negative average daily Pearson
  correlation (an IC loss), early stopping on the latest 15% of each training period.
- *Benchmarks:* the lab's composite (the rule it would replace), ridge regression and boosted trees on the same
  inputs.
- *Walk-forward:* half-year test blocks after a year of warm-up and a year of training; each block's models train on
  dates more than 25 sessions before it (the longest horizon plus an embargo), as López de Prado's purging asks.
- *Scoring:* daily rank IC, Newey-West t, IC by year, and a top-minus-bottom decile long-short rebalanced every h
  sessions with costs on turnover.

**Traps.** Overfitting is the default outcome for a network on market data: the walk-forward, the embargo, early
stopping and the benchmarks are there to catch it, and a verdict of KEEP THE COMPOSITE or NO EDGE YET is a useful
answer. Minute bars on Starter are 15 minutes late. The demo data is synthetic; only the real build says anything.

**Sources.** Grinsztajn, Oyallon and Varoquaux (2022), "Why do tree-based models still outperform deep learning on
tabular data?", NeurIPS. Gu, Kelly and Xiu (2020), "Empirical asset pricing via machine learning", *Review of
Financial Studies* 33. López de Prado (2018), *Advances in Financial Machine Learning* (purged walk-forward,
embargo). Kakushadze (2016), "101 formulaic alphas". Breiman (2001), "Random forests", *Machine Learning* 45
(permutation importance). Benjamini and Hochberg (1995), "Controlling the false discovery rate", *JRSS B* 57.
Martin Luk's screener settings from martinluk.com (unofficial).
"""
AM_CAT_LABEL = {"MOM": "Momentum", "MRV": "Mean reversion", "VOL": "Volume", "CMP": "Compression", "CND": "Candle",
                "VWP": "VWAP"}
AM_CAT_SIDES = {   # what high and low percentiles mean for each category's selected alphas (VWAP = typical price)
    "MOM": ("1-year winners pulling back (#19, #52) or a run that keeps going (#9)",
            "up over the week with rising lows in a winner (extended), or a long-term laggard"),
    "MRV": ("oversold: down closes, near the 100-day low, the low at the bottom of its 9-day range",
            "overbought: up closes, stretched above the 100-day low, the low at the top of its 9-day range"),
    "VOL": ("selling on heavy volume (a 7-day drop on high relative volume), or rising on falling volume",
            "rising on heavy volume, or quiet trade"),
    "CMP": ("coiled: two-day volatility quiet against five-day, the 5-day high a few days old",
            "expanding: volatility picking up, a fresh 5-day high"),
    "CND": ("a strong body that day, a low open vs the day before, closes weaker in the range than 9 days ago",
            "a red body, a gap up, closes stronger in the range than 9 days ago"),
    "VWP": ("closing under VWAP (low in the day's range), over the last few days",
            "closing over VWAP (strong in the day's range)"),
}


def am_alpha_cat(col: str) -> str:
    """The category an alpha input belongs to (the engine's map: selected and reference alphas), or the category
    score's own; 'ALL' for the composite."""
    if col.startswith("al_cat_"):
        return col[7:]
    if col.startswith("al_a"):
        return ID_TO_CAT.get(int(col[4:]), "")
    return "ALL"
RK_SKIP = {"base:uptrend", "macd:bullx_raw", "macd:zerox_raw", "vw:cross_raw"}


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP LEADERS: group strength x asymmetric R:R in RS names, and burst odds
#  (was group_asym.py; inlined so the lab stays one file; names carry a ga_ prefix)
# ═══════════════════════════════════════════════════════════════════════════
# Neil's rule: "Seek out group strength and search for asymmetric risk-to-reward spots in RS names."
# Compute functions take the wide panels (one DataFrame per field, index = dates, columns = tickers,
# as built by panel_from_bars) and a ticker -> group map. No Streamlit in the compute functions;
# ga_render_group_asym() is the one UI entry point (wired up in render_group_leaders below).
#
# Three reads, each using only data through day t (no look-ahead):
#
# 1. Group strength (0-100 per industry or theme, groups of at least GA_MIN_GROUP members)
#      40%  group RS: the members' median IBD-style RS rating, ranked across groups
#      20%  momentum: the 20-session change in that rank (catches groups that are improving)
#      20%  breadth: share of members above their 50-day average
#      20%  depth: share of members with RS >= 80
#    Each piece is a percentile across groups that day. Leading = top GA_TOP_PCT of groups.
#
# 2. RS leader: RS rating >= GA_RS_MIN and above its own group's median RS.
#    RS rating = 0.4*C/C63 + 0.2*C/C126 + 0.2*C/C189 + 0.2*C/C252, ranked 1-99 across the universe.
#
# 3. Asymmetry, in ATR(14):
#      risk    distance from the close to the nearest support below it that is at least
#              GA_MIN_STOP_ATR away: 5-day low, 10-day low, 21 EMA, 50-day, each less a
#              GA_STOP_BUFFER_ATR buffer. Closer supports are skipped (noise).
#      reward  the name's own 75th-percentile 20-session run-up (MFE, in ATR) over the past
#              year, from completed windows only. Optional: cap at the 52-week high (overhead).
#      R:R     reward / risk. Asymmetric = R:R >= GA_RR_MIN, risk <= GA_MAX_RISK_ATR, and
#              not extended (close no more than GA_EXT_MAX ATR above the 21 EMA).
#      Buy-below: the highest price at which the same stop and target still give the minimum
#              R:R and the risk cap, so a name that is not asymmetric yet shows where it would be.
#
# Does it pay? ga_event_study() replays weekly signals: enter at the next open, stop at the
# logical stop (gaps fill at the open), exit at the close after h sessions. Cells: leading group
# or not x R:R bucket, by year, with a Newey-West t on the date-averaged R. The lab's Setup ledger
# (with its own exits) is the fuller test: ga_split_labels() supplies the two splits for it.
#
# Burst odds (gamma-Poisson) are further down: ga_burst_state, ga_burst_odds, ga_burst_calibration.
#
# Wiring in this file:
#   - Stocks > Group leaders:           render_group_leaders -> ga_render_group_asym(P, group_maps=..., state_fn=...)
#   - Shared state for other pages:     ga_lab_state (memo), reading the tab's settings via ga_params
#   - Brief > Setups ranking:           su_group_read -> ga_brief_points (points and card badges)
#   - Setup ledger splits / ranker:     ga_ledger_panels in lg_build; ga_rule / ga_group / ga_rr in lg_split_col
#   - Command KPI:                      st.session_state["ga_last"] set by the tab

# ─────────────────────────────────────────────────────────────────────────────
# Defaults (all exposed as controls in the UI)
# ─────────────────────────────────────────────────────────────────────────────
GA_MIN_GROUP = 3            # members with data needed for a group read
GA_TOP_PCT = 0.20           # leading = top 20% of groups by strength
GA_RS_MIN = 80              # RS leader threshold
GA_RR_MIN = 3.0             # asymmetric R:R
GA_MAX_RISK_ATR = 1.5       # widest stop that still counts as asymmetric
GA_EXT_MAX = 3.0            # ATR above the 21 EMA before a name is "extended"
GA_MIN_STOP_ATR = 0.5       # supports closer than this are skipped
GA_STOP_BUFFER_ATR = 0.1    # stop sits this far under the support level
GA_MFE_H = 20               # run-up window for the reward estimate (sessions)
GA_MFE_Q = 0.75             # reward = this quantile of the name's past run-ups
GA_MFE_LOOKBACK = 252
GA_MOM_N = 20               # group-rank momentum window
GA_MIN_PX = 5.0
GA_MIN_DV = 5e6             # 20-day median dollar volume
GA_WEIGHTS = {"rs": 0.40, "mom": 0.20, "breadth": 0.20, "depth": 0.20}
GA_STOP_KINDS = ["5-day low", "10-day low", "21 EMA", "50-day"]
GA_STATUS = ["Asymmetric now", "Wait for pullback", "Extended", "No clean stop"]
GA_RR_BUCKETS = ["R:R 3+", "R:R 2-3", "R:R < 2", "Extended", "No clean stop"]
GA_NAME_COLS = ["ticker", "group", "group_rank", "group_strength", "rs", "rs_vs_group", "close", "status", "stop",
                "stop_kind", "risk_atr", "risk_pct", "target", "reward_atr", "rr", "ext_atr", "buy_below",
                "to_buy_below", "atr_pct", "lead_group"]
GA_STATUS_COLOR = {"Asymmetric now": "#4caf7d", "Wait for pullback": "#f5a623", "Extended": "#e05c5c",
                   "No clean stop": "#7a7060"}


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────
def ga_rs_rating(close: pd.DataFrame) -> pd.DataFrame:
    """IBD-style RS rating, 1-99 across the universe each day (NaN until 252 sessions of history)."""
    c = close
    raw = 0.4 * c / c.shift(63) + 0.2 * c / c.shift(126) + 0.2 * c / c.shift(189) + 0.2 * c / c.shift(252)
    pct = raw.rank(axis=1, pct=True)
    return np.ceil(pct * 99).clip(1, 99).where(raw.notna())


def ga_atr(P: Dict[str, pd.DataFrame], n: int = 14) -> pd.DataFrame:
    h, l, c = P["high"], P["low"], P["close"]
    pc = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
    tr = tr.where(pc.notna(), h - l)
    return tr.rolling(n, min_periods=n).mean()


def ga_ema(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.ewm(span=n, adjust=False, min_periods=n).mean()


def ga_clean_groups(groups: pd.Series, columns: Sequence[str]) -> pd.Series:
    """ticker -> group for the panel's columns; blanks and 'Unclassified' dropped."""
    g = pd.Series(groups).reindex(list(columns))
    g = g.astype("object").where(g.notna(), None)
    bad = {"", "nan", "none", "unclassified", "other"}
    return g[[isinstance(v, str) and v.strip().lower() not in bad for v in g.values]].astype(str)


def _ga_group_stat(df: pd.DataFrame, groups: pd.Series, how: str) -> pd.DataFrame:
    sub = df[groups.index]
    gb = sub.T.groupby(groups.values)
    out = gb.median() if how == "median" else (gb.mean() if how == "mean" else gb.count())
    return out.T


def _ga_to_names(gpanel: pd.DataFrame, groups: pd.Series, columns: Sequence[str]) -> pd.DataFrame:
    """Broadcast a dates x groups panel to dates x tickers (NaN for names without a group)."""
    cols = list(columns)
    gmap = groups.reindex(cols)
    out = pd.DataFrame(np.nan, index=gpanel.index, columns=cols)
    has = gmap.notna()
    if has.any():
        vals = gpanel.reindex(columns=gmap[has].values).to_numpy()
        out.loc[:, has[has].index] = vals
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 1. Group strength
# ─────────────────────────────────────────────────────────────────────────────
def ga_group_strength(P: Dict[str, pd.DataFrame], groups: pd.Series, rs: Optional[pd.DataFrame] = None,
                   min_group: int = GA_MIN_GROUP, mom_n: int = GA_MOM_N, rs_min: float = GA_RS_MIN,
                   weights: Dict[str, float] = GA_WEIGHTS) -> Dict[str, pd.DataFrame]:
    """Dates x groups panels: med_rs, rank (pct across groups), mom (rank change), breadth, depth,
    count, score (0-100) and score_pct (pct across groups)."""
    close = P["close"]
    g = ga_clean_groups(groups, close.columns)
    if rs is None:
        rs = ga_rs_rating(close)
    rs = rs[g.index]
    count = _ga_group_stat(rs.notna().astype(float).where(rs.notna()), g, "count")
    ok = count >= min_group
    med_rs = _ga_group_stat(rs, g, "median").where(ok)
    sma50 = close[g.index].rolling(50, min_periods=50).mean()
    above = (close[g.index] > sma50).astype(float).where(sma50.notna() & rs.notna())
    breadth = _ga_group_stat(above, g, "mean").where(ok)
    depth = _ga_group_stat((rs >= rs_min).astype(float).where(rs.notna()), g, "mean").where(ok)
    rank = med_rs.rank(axis=1, pct=True)
    mom = rank - rank.shift(mom_n)

    def xs(df):
        return df.rank(axis=1, pct=True)

    parts = {"rs": xs(med_rs), "mom": xs(mom), "breadth": xs(breadth), "depth": xs(depth)}
    num = sum(weights[k] * parts[k].fillna(0) for k in parts)
    den = sum(weights[k] * parts[k].notna() for k in parts)
    score = (100 * num / den.where(den > 0)).where(ok & med_rs.notna())
    return {"med_rs": med_rs, "rank": rank, "mom": mom, "breadth": breadth, "depth": depth,
            "count": count.where(ok), "score": score, "score_pct": score.rank(axis=1, pct=True)}


def ga_quadrant(level: float, change: float) -> str:
    if not (np.isfinite(level) and np.isfinite(change)):
        return "—"
    if level >= 0.5:
        return "Leading" if change >= 0 else "Weakening"
    return "Improving" if change >= 0 else "Lagging"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Asymmetry
# ─────────────────────────────────────────────────────────────────────────────
def ga_forward_mfe_atr(P: Dict[str, pd.DataFrame], a: pd.DataFrame, h: int = GA_MFE_H) -> pd.DataFrame:
    """Run-up over the next h sessions from the close, in ATR at t. Known only at t + h."""
    fut_hi = P["high"][::-1].rolling(h, min_periods=h).max()[::-1].shift(-1)
    return (fut_hi - P["close"]) / a


def ga_asymmetry(P: Dict[str, pd.DataFrame], a: Optional[pd.DataFrame] = None, *,
              min_stop_atr: float = GA_MIN_STOP_ATR, buffer_atr: float = GA_STOP_BUFFER_ATR,
              mfe_h: int = GA_MFE_H, mfe_q: float = GA_MFE_Q, lookback: int = GA_MFE_LOOKBACK,
              rr_min: float = GA_RR_MIN, max_risk: float = GA_MAX_RISK_ATR, ext_max: float = GA_EXT_MAX,
              cap_overhead: bool = False) -> Dict[str, pd.DataFrame]:
    """Dates x tickers panels: stop, stop_kind (index into GA_STOP_KINDS), risk_atr, reward_atr,
    target, rr, ext_atr, asym, buy_below, status code, rr_bucket code."""
    c, lo = P["close"], P["low"]
    a = ga_atr(P) if a is None else a
    e21 = ga_ema(c, 21)
    cands = [lo.rolling(5, min_periods=5).min(), lo.rolling(10, min_periods=10).min(), e21,
             c.rolling(50, min_periods=50).mean()]
    C, A = c.to_numpy(float), a.to_numpy(float)
    best = np.full(C.shape, np.inf)
    kind = np.full(C.shape, -1, dtype=int)
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, lev in enumerate(cands):
            stop_k = lev.to_numpy(float) - buffer_atr * A
            d = (C - stop_k) / A
            ok = np.isfinite(d) & (d >= min_stop_atr) & (lev.to_numpy(float) < C)
            better = ok & (d < best)
            best = np.where(better, d, best)
            kind = np.where(better, k, kind)
    risk = np.where(np.isfinite(best), best, np.nan)
    stop = C - risk * A
    # reward: past completed run-ups only (the window that started h sessions ago ended today)
    mfe = ga_forward_mfe_atr(P, a, mfe_h).shift(mfe_h)
    reward = mfe.rolling(lookback, min_periods=60).quantile(mfe_q).to_numpy(float)
    if cap_overhead:
        hi = P["high"].rolling(252, min_periods=120).max().to_numpy(float)
        over = (hi - C) / A
        reward = np.where(np.isfinite(over) & (hi > C * 1.02), np.minimum(reward, over), reward)
    target = C + reward * A
    with np.errstate(invalid="ignore", divide="ignore"):
        rr = reward / risk
        ext = (C - e21.to_numpy(float)) / A
    asym = (rr >= rr_min) & (risk <= max_risk) & (ext <= ext_max)
    # buy-below: price p with (target - p) / (p - stop) >= rr_min and (p - stop) <= max_risk * ATR
    with np.errstate(invalid="ignore"):
        p_rr = (target + rr_min * stop) / (1 + rr_min)
        buy_below = np.minimum(p_rr, stop + max_risk * A)
        buy_below = np.where(buy_below > stop, buy_below, np.nan)
    status = np.where(~np.isfinite(risk), 3, np.where(ext > ext_max, 2, np.where(asym, 0, 1)))
    bucket = np.where(~np.isfinite(risk), 4, np.where(ext > ext_max, 3,
                      np.where(rr >= 3, 0, np.where(rr >= 2, 1, 2))))
    idx, cols = c.index, c.columns
    mk = lambda x: pd.DataFrame(x, index=idx, columns=cols)
    return {"stop": mk(stop), "stop_kind": mk(kind), "risk_atr": mk(risk), "reward_atr": mk(reward),
            "target": mk(target), "rr": mk(rr), "ext_atr": mk(ext), "asym": mk(asym),
            "buy_below": mk(buy_below), "status": mk(status), "rr_bucket": mk(bucket), "atr": a}


# ─────────────────────────────────────────────────────────────────────────────
# Everything at once
# ─────────────────────────────────────────────────────────────────────────────
def ga_state(P: Dict[str, pd.DataFrame], groups: pd.Series, *, min_group: int = GA_MIN_GROUP,
             rs_min: float = GA_RS_MIN, top_pct: float = GA_TOP_PCT, **asym_kw) -> Dict[str, Any]:
    """All panels in one dict. Name-level: rs, rs_vs_group, group_score, group_pct, lead_group,
    leader, liquid, plus the asymmetry panels. Group-level under 'G'."""
    close = P["close"]
    g = ga_clean_groups(groups, close.columns)
    rs = ga_rs_rating(close)
    G = ga_group_strength(P, g, rs, min_group=min_group, rs_min=rs_min)
    cols = close.columns
    grp_med = _ga_to_names(G["med_rs"], g, cols)
    grp_pct = _ga_to_names(G["score_pct"], g, cols)
    grp_score = _ga_to_names(G["score"], g, cols)
    AS = ga_asymmetry(P, **asym_kw)
    dv = (close * P["volume"]).rolling(20, min_periods=10).median() if "volume" in P else None
    liquid = (close >= GA_MIN_PX) & ((dv >= GA_MIN_DV) if dv is not None else True)
    lead_group = grp_pct > (1 - top_pct) + 1e-12   # strict: top 20% of 90 groups = 18, of 4 = 0.8 -> 1
    leader = (rs >= rs_min) & (rs > grp_med)
    return {"P": P, "groups": g, "rs": rs, "G": G, "rs_vs_group": rs - grp_med, "group_score": grp_score,
            "group_pct": grp_pct, "lead_group": lead_group, "leader": leader, "liquid": liquid,
            "top_pct": top_pct, "rs_min": rs_min, **AS}


def ga_group_table(state: Dict[str, Any], date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """One row per group on a date: strength, parts, quadrant, leaders and asymmetric names."""
    G = state["G"]
    d = G["score"].index[-1] if date is None else date
    s = G["score"].loc[d].dropna()
    if s.empty:
        return pd.DataFrame()
    g = state["groups"]
    lead_names = state["leader"].loc[d] & state["liquid"].loc[d]
    asym = state["asym"].loc[d] & lead_names
    rows = []
    for grp in s.index:
        mem = g[g == grp].index
        rs_now = state["rs"].loc[d, mem]
        L = [t for t in mem if lead_names.get(t, False)]
        Aq = [t for t in mem if asym.get(t, False)]
        L = sorted(L, key=lambda t: -_ga_f(rs_now.get(t)))
        rows.append({"group": grp, "strength": s[grp], "strength_pct": G["score_pct"].at[d, grp],
                     "median_rs": G["med_rs"].at[d, grp], "rank_change": G["mom"].at[d, grp],
                     "breadth": G["breadth"].at[d, grp], "depth": G["depth"].at[d, grp],
                     "members": int(G["count"].at[d, grp]), "rs_leaders": len(L), "asymmetric": len(Aq),
                     "quadrant": ga_quadrant(G["rank"].at[d, grp], G["mom"].at[d, grp]),
                     "leaders": ", ".join(L[:8]), "asymmetric_names": ", ".join(Aq[:8])})
    t = pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    t["leading"] = t["strength_pct"] > (1 - state["top_pct"]) + 1e-12
    return t


def _ga_f(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else -1e9
    except Exception:
        return -1e9


def ga_name_table(state: Dict[str, Any], date: Optional[pd.Timestamp] = None, only_leading: bool = True) -> pd.DataFrame:
    """RS leaders (liquid) on a date with their group read and asymmetry. Status order:
    Asymmetric now, Wait for pullback, Extended, No clean stop."""
    d = state["rs"].index[-1] if date is None else date
    m = state["leader"].loc[d] & state["liquid"].loc[d]
    if only_leading:
        m &= state["lead_group"].loc[d]
    tick = m[m].index
    if len(tick) == 0:
        return pd.DataFrame(columns=GA_NAME_COLS)
    P = state["P"]
    gt = ga_group_table(state, d)
    grank = dict(zip(gt["group"], gt["rank"])) if len(gt) else {}
    c = P["close"].loc[d, tick]
    a = state["atr"].loc[d, tick]
    get = lambda k: state[k].loc[d, tick]
    st_code = get("status").astype(int)
    kind = get("stop_kind").astype(int)
    df = pd.DataFrame({
        "ticker": tick, "group": state["groups"].reindex(tick).values,
        "group_rank": [grank.get(x) for x in state["groups"].reindex(tick).values],
        "group_strength": get("group_score").values, "rs": get("rs").values,
        "rs_vs_group": get("rs_vs_group").values, "close": c.values,
        "status": [GA_STATUS[i] for i in st_code.values],
        "stop": get("stop").values, "stop_kind": [GA_STOP_KINDS[i] if i >= 0 else "—" for i in kind.values],
        "risk_atr": get("risk_atr").values, "risk_pct": (get("risk_atr") * a / c).values,
        "target": get("target").values, "reward_atr": get("reward_atr").values, "rr": get("rr").values,
        "ext_atr": get("ext_atr").values, "buy_below": get("buy_below").values,
        "to_buy_below": (get("buy_below") / c - 1).values, "atr_pct": (a / c).values,
        "lead_group": state["lead_group"].loc[d, tick].values,
    })
    order = {s: i for i, s in enumerate(GA_STATUS)}
    df["_o"] = df["status"].map(order)
    df = df.sort_values(["_o", "group_rank", "rr"], ascending=[True, True, False], na_position="last")
    return df.drop(columns="_o").reset_index(drop=True)


def ga_kpis(state: Dict[str, Any], date: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    d = state["rs"].index[-1] if date is None else date
    gt = ga_group_table(state, d)
    nt = ga_name_table(state, d, True)
    return {"date": d, "groups": len(gt), "leading_groups": int(gt["leading"].sum()) if len(gt) else 0,
            "leaders_in_leading": len(nt),
            "asymmetric": int((nt["status"] == "Asymmetric now").sum()) if len(nt) else 0,
            "extended": int((nt["status"] == "Extended").sum()) if len(nt) else 0,
            "top_groups": gt["group"].head(5).tolist() if len(gt) else []}


# ─────────────────────────────────────────────────────────────────────────────
# Does it pay? Weekly replay
# ─────────────────────────────────────────────────────────────────────────────
def ga_newey_west_t(x: Sequence[float], lags: int) -> float:
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    n = len(x)
    if n < 5:
        return np.nan
    e = x - x.mean()
    lags = max(0, min(lags, n - 1))
    s = e @ e / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return float(x.mean() / math.sqrt(max(s, 1e-18) / n))


def ga_event_study(state: Dict[str, Any], h: int = 20, step: int = 5, start: Optional[str] = None,
                   leaders_only: bool = True) -> pd.DataFrame:
    """One row per (signal date, RS leader): next-open entry, logical stop, exit at the stop (gap
    fills at the open) or at the close h sessions later. Columns: date, ticker, lead_group,
    group_pct, rr_bucket, rr, R, mfe_R, stopped, year."""
    P = state["P"]
    O, H, L, C = (P[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    stop = state["stop"].to_numpy(float)
    ready = state["rs"].notna().sum(axis=1) > 0
    ready &= state["group_pct"].notna().sum(axis=1) > 0
    ready &= state["reward_atr"].notna().sum(axis=1) > 0
    dates = state["rs"].index
    first = int(np.argmax(ready.to_numpy())) if ready.any() else len(dates)
    if start is not None:
        first = max(first, int(dates.searchsorted(pd.Timestamp(start))))
    mask_all = (state["leader"] if leaders_only else state["rs"].notna()) & state["liquid"]
    out = []
    cols = state["rs"].columns.to_numpy()
    for i in range(first, len(dates) - h - 1, step):
        m = mask_all.iloc[i].to_numpy() & np.isfinite(stop[i])
        if not m.any():
            continue
        j = np.where(m)[0]
        entry, s = O[i + 1, j], stop[i, j]
        good = np.isfinite(entry) & (entry > s)
        j, entry, s = j[good], entry[good], s[good]
        if len(j) == 0:
            continue
        Lw, Ow, Hw = L[i + 1:i + h + 1, j], O[i + 1:i + h + 1, j], H[i + 1:i + h + 1, j]
        hit = Lw <= s
        anyhit = hit.any(axis=0)
        fh = np.argmax(hit, axis=0)
        ex_stop = np.minimum(Ow[fh, np.arange(len(j))], s)
        exit_ = np.where(anyhit, ex_stop, C[i + h, j])
        risk = entry - s
        # MFE only up to the stop-out day
        upto = np.where(anyhit, fh, h - 1)
        mfe = np.array([np.nanmax(Hw[:k + 1, n]) for n, k in enumerate(upto)])
        out.append(pd.DataFrame({
            "date": dates[i], "ticker": cols[j], "lead_group": state["lead_group"].iloc[i].to_numpy()[j],
            "group_pct": state["group_pct"].iloc[i].to_numpy()[j],
            "rr_bucket": [GA_RR_BUCKETS[int(b)] for b in state["rr_bucket"].iloc[i].to_numpy()[j]],
            "rr": state["rr"].iloc[i].to_numpy()[j], "R": (exit_ - entry) / risk,
            "mfe_R": (mfe - entry) / risk, "stopped": anyhit}))
    if not out:
        return pd.DataFrame(columns=["date", "ticker", "lead_group", "group_pct", "rr_bucket", "rr", "R",
                                     "mfe_R", "stopped", "year"])
    ev = pd.concat(out, ignore_index=True)
    ev["year"] = pd.to_datetime(ev["date"]).dt.year
    ev["group"] = np.where(ev["lead_group"], "Leading group", "Other groups")
    return ev


def ga_cells(ev: pd.DataFrame, by: Sequence[str] = ("group", "rr_bucket"), h: int = 20) -> pd.DataFrame:
    """Mean / median R, win rate, stop-out rate, mean MFE in R and a Newey-West t per cell."""
    if ev.empty:
        return pd.DataFrame()
    lags = max(0, h // 5 - 1)   # weekly signals with an h-session hold overlap h/5 - 1 neighbours
    rows = []
    for k, g in ev.groupby(list(by)):
        k = k if isinstance(k, tuple) else (k,)
        daily = g.groupby("date")["R"].mean()
        rows.append({**dict(zip(by, k)), "trades": len(g), "dates": daily.size, "mean_R": g["R"].mean(),
                     "median_R": g["R"].median(), "win": (g["R"] > 0).mean(), "stopped": g["stopped"].mean(),
                     "mean_mfe_R": g["mfe_R"].mean(), "nw_t": ga_newey_west_t(daily.to_numpy(), lags)})
    t = pd.DataFrame(rows)
    if "rr_bucket" in by:
        t["_o"] = t["rr_bucket"].map({b: i for i, b in enumerate(GA_RR_BUCKETS)})
        t = t.sort_values([c for c in by if c != "rr_bucket"] + ["_o"]).drop(columns="_o")
    return t.reset_index(drop=True)


def ga_edge_summary(ev: pd.DataFrame, h: int = 20) -> Dict[str, Any]:
    """The rule's cell (leading group AND R:R 3+) against every other RS-leader trade."""
    if ev.empty:
        return {}
    rule = ev["lead_group"] & (ev["rr_bucket"] == "R:R 3+")
    a, b = ev[rule], ev[~rule]
    diff = (a.groupby("date")["R"].mean() - b.groupby("date")["R"].mean()).dropna()
    return {"rule_trades": len(a), "rest_trades": len(b), "rule_mean_R": a["R"].mean() if len(a) else np.nan,
            "rest_mean_R": b["R"].mean() if len(b) else np.nan, "diff_dates": diff.size,
            "diff_mean": diff.mean() if diff.size else np.nan,
            "diff_t": ga_newey_west_t(diff.to_numpy(), max(0, h // 5 - 1))}


# ─────────────────────────────────────────────────────────────────────────────
# Leadership entropy: how concentrated the RS leaders are across groups
# ─────────────────────────────────────────────────────────────────────────────
# Each date, the RS leaders (RS rating at or above the tab's "RS at least") are counted by group and compared with how
# all names are spread across the same groups. Shannon entropy H of the leaders' group shares gives the effective
# number of leading groups, exp(H), with the Miller-Madow small-sample correction (+ (groups with leaders - 1) / 2N).
# Relative entropy (KL divergence) of the leaders' shares from the groups' size shares is the concentration: 0 when
# leaders are spread like the names, large when a few groups hold more than their size. Random allocation alone
# gives KL near (groups - 1) / 2N (2N KL is the G-statistic, about chi-square with groups - 1 degrees of freedom), so
# that is subtracted. Both are averaged over GA_ENT_SMOOTH sessions; the percentile is against the trailing year only.
GA_ENT_SMOOTH = 5
GA_ENT_PCT_WIN = 252
GA_ENT_MIN_LEADERS = 10
GA_ENT_NARROW, GA_ENT_BROAD = 2 / 3, 1 / 3
GA_ENT_REGIMES = ("Narrow leadership", "Middle", "Broad leadership")


def ga_leadership_entropy(state: Dict[str, Any], smooth: int = GA_ENT_SMOOTH, win: int = GA_ENT_PCT_WIN,
                          min_leaders: int = GA_ENT_MIN_LEADERS) -> Dict[str, Any]:
    """Dates-indexed series: leaders N, groups with leaders, effective leading groups (raw and smoothed), the same
    if leaders were spread like the names, bias-corrected concentration (raw and smoothed), its trailing-year
    percentile, and the share of leaders in the top three groups; plus dates x groups leader and name counts."""
    g = state["groups"]
    R = state["rs"][g.index]
    valid = R.notna()
    lead = (R >= float(state["rs_min"])) & valid
    n = lead.T.groupby(g.values).sum().T.astype(float)
    m = valid.T.groupby(g.values).sum().T.astype(float)
    N, M = n.sum(axis=1), m.sum(axis=1)
    ok = N >= min_leaders
    with np.errstate(divide="ignore", invalid="ignore"):
        p = n.div(N.where(ok), axis=0)
        q = m.div(M.where(M > 0), axis=0)
        H = -(p * np.log(p)).where(p > 0, 0.0).sum(axis=1)
        Hq = -(q * np.log(q)).where(q > 0, 0.0).sum(axis=1)
        kl = (p * np.log(p / q)).where(p > 0, 0.0).sum(axis=1)
    k_nz, g_act = (n > 0).sum(axis=1), (m > 0).sum(axis=1)
    H_mm = (H + (k_nz - 1) / (2 * N)).where(ok)
    conc = (kl - (g_act - 1) / (2 * N)).where(ok)
    eff = np.exp(H_mm)
    top3 = p.apply(lambda r: np.sort(r.dropna().to_numpy())[::-1][:3].sum() if r.notna().any() else np.nan, axis=1).where(ok)
    conc_s = conc.rolling(smooth, min_periods=1).mean().where(ok)
    eff_s = eff.rolling(smooth, min_periods=1).mean().where(ok)

    def _pct(x):
        if not np.isfinite(x[-1]):
            return np.nan
        f = x[np.isfinite(x)]
        return float(np.mean(f <= x[-1])) if len(f) else np.nan
    pct = conc_s.rolling(win, min_periods=min(60, win)).apply(_pct, raw=True)
    return {"N": N.where(ok), "groups_with": k_nz.where(ok), "groups": g_act, "eff": eff, "eff_s": eff_s,
            "eff_names": np.exp(Hq), "conc": conc, "conc_s": conc_s, "pct": pct, "top3": top3, "n": n, "m": m,
            "rs_min": float(state["rs_min"])}


def ga_entropy_cached(state: Dict[str, Any]) -> Dict[str, Any]:
    """ga_leadership_entropy memoized by the state's data, not its id (ids get reused once a state is dropped)."""
    rs = state["rs"]
    key = ("ga_ent", rs.shape, str(rs.index[-1]), float(state["rs_min"]),
           zlib.crc32(repr(sorted(state["groups"].items())).encode()), float(np.nansum(rs.iloc[-1].to_numpy())))
    return memo(key, lambda: ga_leadership_entropy(state), capacity=300)


def ga_entropy_regime(pct: pd.Series) -> pd.Series:
    v = pd.Series(pct, dtype=float)
    return pd.Series(np.select([v >= GA_ENT_NARROW, v <= GA_ENT_BROAD, v.notna()],
                               [GA_ENT_REGIMES[0], GA_ENT_REGIMES[2], GA_ENT_REGIMES[1]], "n/a"), index=v.index)


def ga_entropy_table(ent: Dict[str, Any], date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """One row per group on a date (default: the last with enough leaders): leaders, names, their shares, how
    over-represented the group is among leaders (share of leaders / share of names) and its part of the concentration."""
    N = ent["N"].dropna()
    if N.empty:
        return pd.DataFrame()
    d = N.index[-1] if date is None else N.index[N.index.get_indexer([pd.Timestamp(date)], method="pad")[0]]
    nl, nm = ent["n"].loc[d], ent["m"].loc[d]
    p, q = nl / nl.sum(), nm / nm.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        contrib = np.where(p > 0, p * np.log(p / q), 0.0)
    T = pd.DataFrame({"group": nl.index, "leaders": nl.to_numpy(int), "names": nm.to_numpy(int), "share_leaders": p.to_numpy(),
                      "share_names": q.to_numpy(), "over": (p / q).to_numpy(), "contrib": contrib})
    T = T[T["names"] > 0].sort_values(["leaders", "over"], ascending=False).reset_index(drop=True)
    T.attrs["date"] = d
    return T


def ga_entropy_edge(ev: pd.DataFrame, ent: Dict[str, Any], h: int = 20) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """The rule (leading group and R:R 3+) minus every other RS leader, per weekly date, split by the leadership
    regime on that date, with Newey-West t's, and narrow minus broad with its own t."""
    if ev is None or ev.empty:
        return pd.DataFrame(), {}
    dts = pd.DatetimeIndex(pd.to_datetime(ev["date"]).unique())
    reg = ga_entropy_regime(ent["pct"].reindex(dts))
    rule = ev["lead_group"].astype(bool) & (ev["rr_bucket"] == "R:R 3+")
    daily = pd.DataFrame({"rule": ev[rule].groupby("date")["R"].mean(), "rest": ev[~rule].groupby("date")["R"].mean()})
    daily.index = pd.DatetimeIndex(daily.index)
    daily["diff"] = daily["rule"] - daily["rest"]
    daily["regime"] = reg.reindex(daily.index).fillna("n/a").to_numpy()
    ev_reg = pd.Series(pd.to_datetime(ev["date"])).map(reg).fillna("n/a").to_numpy()
    lags = max(0, h // 5 - 1)
    rows, ser = [], {}
    for r_ in GA_ENT_REGIMES:
        d = daily[daily["regime"] == r_]
        x = d["diff"].dropna().to_numpy()
        mu, se = lg_nw(x, lags) if len(x) >= 3 else (np.nan, np.nan)
        ser[r_] = (mu, se)
        rows.append({"regime": r_, "dates": int(len(d)), "rule_trades": int((rule.to_numpy() & (ev_reg == r_)).sum()),
                     "rule_R": float(d["rule"].mean()) if len(d) else np.nan, "rest_R": float(d["rest"].mean()) if len(d) else np.nan,
                     "diff": mu, "t": mu / se if np.isfinite(se) and se > 0 else np.nan})
    (mn, sn), (mb, sb) = ser[GA_ENT_REGIMES[0]], ser[GA_ENT_REGIMES[2]]
    gap = mn - mb if np.isfinite(mn) and np.isfinite(mb) else np.nan
    se_g = math.sqrt(sn ** 2 + sb ** 2) if np.isfinite(sn) and np.isfinite(sb) else np.nan
    return pd.DataFrame(rows), {"gap": gap, "gap_t": gap / se_g if np.isfinite(se_g) and se_g > 0 else np.nan}


# ─────────────────────────────────────────────────────────────────────────────
# Burst odds: P(target before stop by a date), from a gamma-Poisson burst model
# ─────────────────────────────────────────────────────────────────────────────
# A burst is a day whose close-to-close move is at least GA_BURST_K ATRs (prior day's ATR), up or down.
# Bursts arrive as a Poisson process with rate lambda; lambda has a gamma prior centred on the name's group
# (GA_PRIOR_SESS sessions of the group's rate), so a thin record is shrunk toward its group and the burst count
# over the next t sessions is negative binomial (the gamma-Poisson predictive). Each burst is up with probability
# p (beta prior from the group, GA_PRIOR_BURSTS bursts of weight) and moves the average up / down burst size.
# The walk from today's close is absorbed at the target (reward) or the stop (risk), on a 0.25 ATR grid.
# Time to the target follows: the k-th burst arrives after a Gamma(k, lambda) wait, mixed over lambda.
# Moves between bursts are ignored, which is the model's main simplification (calibration checks it).
GA_BURST_K = 1.0
GA_BURST_W = 126
GA_PRIOR_SESS = 63.0
GA_PRIOR_BURSTS = 10.0
GA_SIZE_PRIOR = 5.0
GA_GRID_ATR = 0.25
GA_PGRID = 9
GA_TMAX = 120
GA_TOUCH = 0.5826           # Broadie-Glasserman-Kou: a daily-close model sees an intraday touch this many daily s.d.s early


def ga_burst_state(P: Dict[str, pd.DataFrame], a: pd.DataFrame, groups: pd.Series, k: float = GA_BURST_K,
                w: int = GA_BURST_W) -> Dict[str, Any]:
    """Name x date panels of trailing burst counts and sizes, with group (else universe) averages as priors.
    Everything at t uses moves through t only."""
    c = P["close"]
    d = c.diff() / a.shift(1)                       # move in ATRs of the day before
    valid = d.notna()
    up, dn = (d >= k) & valid, (d <= -k) & valid
    mp = max(20, w // 2)
    nobs = valid.astype(float).rolling(w, min_periods=mp).sum()
    nu = up.astype(float).rolling(w, min_periods=mp).sum().where(nobs.notna())
    nd = dn.astype(float).rolling(w, min_periods=mp).sum().where(nobs.notna())
    su = d.where(up).rolling(w, min_periods=1).sum().fillna(0.0).where(nobs.notna())
    sd = (-d).where(dn).rolling(w, min_periods=1).sum().fillna(0.0).where(nobs.notna())
    sig = d.rolling(63, min_periods=30).std()
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = (nu + nd) / nobs
        pup = nu / (nu + nd)
        mu = su / nu
        md = sd / nd
    g = ga_clean_groups(groups, c.columns)
    cols = c.columns

    def prior(x: pd.DataFrame) -> pd.DataFrame:
        gx = _ga_to_names(_ga_group_stat(x, g, "mean"), g, cols) if len(g) else pd.DataFrame(np.nan, index=x.index, columns=cols)
        uni = x.mean(axis=1).to_numpy()[:, None]
        return pd.DataFrame(np.where(np.isfinite(gx.to_numpy(float)), gx.to_numpy(float), uni), index=x.index, columns=cols)

    return {"k": k, "w": w, "d": d, "nobs": nobs, "nu": nu, "nd": nd, "su": su, "sd": sd, "sig": sig,
            "g_rate": prior(rate), "g_pup": prior(pup), "g_mu": prior(mu.where(np.isfinite(mu))),
            "g_md": prior(md.where(np.isfinite(md)))}


def ga_burst_params(B: Dict[str, Any], i: int, j: int) -> Optional[Dict[str, float]]:
    """Posterior for one name on one date (row i, column j): gamma(alpha, beta) on the burst rate per session,
    beta(ap, bp) on the up share, shrunk mean burst sizes in ATR, and the daily move s.d. in ATR."""
    g = lambda key: float(B[key].iat[i, j])
    nobs, nu, nd = g("nobs"), g("nu"), g("nd")
    if not np.isfinite(nobs) or nobs <= 0:
        return None
    gr, gp, gmu, gmd = g("g_rate"), g("g_pup"), g("g_mu"), g("g_md")
    if not all(np.isfinite(v) for v in (gr, gp, gmu, gmd)) or gr <= 0:
        return None
    gp = min(max(gp, 0.02), 0.98)
    alpha = GA_PRIOR_SESS * gr + nu + nd
    beta = GA_PRIOR_SESS + nobs
    ap, bp = GA_PRIOR_BURSTS * gp + nu, GA_PRIOR_BURSTS * (1 - gp) + nd
    s_up = (g("su") + GA_SIZE_PRIOR * gmu) / (nu + GA_SIZE_PRIOR)
    s_dn = (g("sd") + GA_SIZE_PRIOR * gmd) / (nd + GA_SIZE_PRIOR)
    return {"alpha": alpha, "beta": beta, "ap": ap, "bp": bp, "s_up": max(s_up, B["k"]), "s_dn": max(s_dn, B["k"]),
            "sig": g("sig"), "nu": nu, "nd": nd, "nobs": nobs, "rate": alpha / beta, "p_up": ap / (ap + bp)}


def _ga_beta_grid(ap: float, bp: float, n: int = GA_PGRID) -> np.ndarray:
    q = (np.arange(n) + 0.5) / n
    try:
        from scipy.stats import beta as _b
        return np.clip(_b.ppf(q, ap, bp), 1e-4, 1 - 1e-4)
    except Exception:                                # normal approximation
        m = ap / (ap + bp)
        s = math.sqrt(m * (1 - m) / (ap + bp + 1))
        z = np.array([_ga_norm_ppf(x) for x in q])
        return np.clip(m + s * z, 1e-4, 1 - 1e-4)


def _ga_norm_ppf(p: float) -> float:
    # Acklam's rational approximation
    a = [-39.6968302866538, 220.946098424521, -275.928510446969, 138.357751867269, -30.6647980661472, 2.50662827745924]
    b = [-54.4760987982241, 161.585836858041, -155.698979859887, 66.8013118877197, -13.2806815528857]
    c = [-0.00778489400243029, -0.322396458041136, -2.40075827716184, -2.54973253934373, 4.37466414146497, 2.93816398269878]
    d = [0.00778469570904146, 0.32246712907004, 2.445134137143, 3.75440866190742]
    if p < 0.02425:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - 0.02425:
        return -_ga_norm_ppf(1 - p)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def ga_burst_walk(p_grid: np.ndarray, up_step: int, dn_step: int, U: int, L: int, kmax: int):
    """Two-barrier walk on a grid: start at 0, each burst +up_step with prob p, else -dn_step; absorbed at >= U
    (target) or <= -L (stop). Returns, averaged over p_grid, the mass absorbed at the target and at the stop on
    burst n (n = 0..kmax) and the surviving mass's summed position after n bursts."""
    G, S = len(p_grid), U + L - 1
    dist = np.zeros((G, S))
    dist[:, L - 1] = 1.0
    pos = np.arange(S) - (L - 1)
    pg = p_grid[:, None]
    hu, hd, mark = np.zeros((G, kmax + 1)), np.zeros((G, kmax + 1)), np.zeros((G, kmax + 1))
    idx = np.arange(S)
    ui, di = idx + up_step, idx - dn_step
    ku, kd = ui < S, di >= 0
    for n in range(1, kmax + 1):
        new = np.zeros_like(dist)
        new[:, ui[ku]] += pg * dist[:, ku]
        new[:, di[kd]] += (1 - pg) * dist[:, kd]
        hu[:, n] = (pg * dist[:, ~ku]).sum(axis=1)
        hd[:, n] = ((1 - pg) * dist[:, ~kd]).sum(axis=1)
        dist = new
        mark[:, n] = (dist * pos).sum(axis=1)
    return hu.mean(axis=0), hd.mean(axis=0), mark.mean(axis=0)


def _ga_lgamma(x):
    try:
        from scipy.special import gammaln
        return gammaln(x)
    except Exception:
        return np.vectorize(math.lgamma)(x)


def ga_nb_pmf_matrix(alpha: float, beta: float, t: np.ndarray, kmax: int) -> np.ndarray:
    """Gamma-Poisson predictive: P(N_t = k) for each horizon t (rows) and k = 0..kmax (columns),
    N_t ~ NegBin(r = alpha, q = beta / (beta + t))."""
    t = np.asarray(t, float)[:, None]
    k = np.arange(kmax + 1, dtype=float)[None, :]
    q = beta / (beta + t)
    lp = _ga_lgamma(k + alpha) - _ga_lgamma(alpha) - _ga_lgamma(k + 1) + alpha * np.log(q) + k * np.log1p(-q)
    return np.exp(lp)


def ga_touch_shift(sig_atr: float, on: bool = True) -> float:
    """Barrier shift (in ATR) that turns a daily-close model into an intraday-touch one (BGK continuity correction)."""
    return GA_TOUCH * sig_atr if (on and np.isfinite(sig_atr) and sig_atr > 0) else 0.0


def ga_burst_odds(prm: Dict[str, float], risk_atr: float, reward_atr: float, t: Sequence[int],
               grid: float = GA_GRID_ATR, touch: float = 0.0) -> Dict[str, np.ndarray]:
    """For each horizon in t (sessions): P(target first by t), P(stop first by t), and the model's E[R] by t
    (target = reward/risk R, stop = -1R, still open = its expected position in R). touch (ATR) moves both barriers
    toward the start so an intraday touch counts (see touch_shift); the payoffs keep the true distances."""
    t = np.asarray(list(t), float)
    U = max(1, int(math.ceil(max(reward_atr - touch, grid) / grid - 1e-9)))
    L = max(1, int(math.ceil(max(risk_atr - touch, grid) / grid - 1e-9)))
    us = max(1, int(round(prm["s_up"] / grid)))
    ds = max(1, int(round(prm["s_dn"] / grid)))
    lam = prm["alpha"] / prm["beta"]
    tm = float(t.max())
    mean = lam * tm
    var = mean * (1 + tm / prm["beta"])
    kmax = int(min(600, math.ceil(mean + 7 * math.sqrt(max(var, 1e-9)) + 8)))
    hu, hd, mark = ga_burst_walk(_ga_beta_grid(prm["ap"], prm["bp"]), us, ds, U, L, kmax)
    pm = ga_nb_pmf_matrix(prm["alpha"], prm["beta"], t, kmax)          # T x (kmax + 1)
    surv = 1.0 - np.cumsum(pm, axis=1) + pm                         # P(N_t >= k)
    p_t = surv @ hu
    p_s = surv @ hd
    rew_r = reward_atr / risk_atr
    open_r = pm @ (mark * grid / risk_atr)
    return {"t": t, "p_target": np.clip(p_t, 0, 1), "p_stop": np.clip(p_s, 0, 1),
            "e_r": p_t * rew_r - p_s + open_r, "U": U, "L": L, "up_step": us, "dn_step": ds}


def ga_burst_timing(odds: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Sessions to the target among the paths that reach it within the horizon: median and middle half."""
    p, t = odds["p_target"], odds["t"]
    if len(p) == 0 or p[-1] <= 1e-6:
        return {"median": np.nan, "q25": np.nan, "q75": np.nan, "p_max": float(p[-1]) if len(p) else np.nan}
    f = p / p[-1]
    q = lambda x: float(t[np.argmax(f >= x)])
    return {"median": q(0.5), "q25": q(0.25), "q75": q(0.75), "p_max": float(p[-1])}


def ga_gauss_odds(sig_atr: float, risk_atr: float, reward_atr: float, h: int, grid: float = GA_GRID_ATR,
               touch: float = 0.0) -> Tuple[float, float]:
    """Comparison model: driftless Gaussian daily closes with the name's daily s.d. in ATRs, same two barriers
    (and the same touch shift). Returns P(target first within h), P(stop first within h)."""
    if not (np.isfinite(sig_atr) and sig_atr > 0):
        return np.nan, np.nan
    U = max(1, int(math.ceil(max(reward_atr - touch, grid) / grid - 1e-9)))
    L = max(1, int(math.ceil(max(risk_atr - touch, grid) / grid - 1e-9)))
    S = U + L - 1
    s = sig_atr / grid
    m = max(1, int(math.ceil(4 * s)))
    o = np.arange(-m, m + 1)
    kern = np.exp(-0.5 * (o / s) ** 2)
    kern /= kern.sum()
    dist = np.zeros(S)
    dist[L - 1] = 1.0
    pu = pd_ = 0.0
    for _ in range(int(h)):
        full = np.convolve(dist, kern)               # index f = i + (o + m)
        pd_ += full[:m].sum()
        pu += full[S + m:].sum()
        dist = full[m:S + m]
    return float(pu), float(pd_)


def ga_barrier_outcome(P: Dict[str, pd.DataFrame], i: int, j: np.ndarray, stop: np.ndarray, target: np.ndarray,
                    h: int) -> Tuple[np.ndarray, np.ndarray]:
    """What happened from the close of row i: target first (high >= target) or stop first (low <= stop) within h
    sessions. Both on the same day counts as the stop (we can't tell the order inside a daily bar)."""
    Hh = P["high"].to_numpy(float)[i + 1:i + h + 1][:, j]
    Ll = P["low"].to_numpy(float)[i + 1:i + h + 1][:, j]
    ht, hs = Hh >= target, Ll <= stop
    big = Hh.shape[0] + 1
    ft = np.where(ht.any(axis=0), np.argmax(ht, axis=0), big)
    fs = np.where(hs.any(axis=0), np.argmax(hs, axis=0), big)
    tgt = (ft < big) & (ft < fs)
    stp = (fs < big) & (fs <= ft)
    return tgt, stp


def ga_burst_table(state: Dict[str, Any], B: Dict[str, Any], tickers: Sequence[str], h: int = GA_MFE_H,
                   touch_on: bool = True) -> pd.DataFrame:
    """Burst odds for named tickers on the last date: P(target first), P(stop first), E[R], median sessions."""
    i = len(state["rs"].index) - 1
    cols = state["rs"].columns
    rows = []
    for t in tickers:
        if t not in cols:
            continue
        j = cols.get_loc(t)
        risk, rew = state["risk_atr"].iat[i, j], state["reward_atr"].iat[i, j]
        prm = ga_burst_params(B, i, j)
        if prm is None or not (np.isfinite(risk) and np.isfinite(rew)) or risk <= 0 or rew <= 0:
            rows.append({"ticker": t})
            continue
        o = ga_burst_odds(prm, risk, rew, np.arange(1, max(h, GA_TMAX) + 1), touch=ga_touch_shift(prm["sig"], touch_on))
        tm = ga_burst_timing(o)
        rows.append({"ticker": t, "p_target": float(o["p_target"][h - 1]), "p_stop": float(o["p_stop"][h - 1]),
                     "burst_er": float(o["e_r"][h - 1]), "days_median": tm["median"],
                     "bursts_per_month": prm["rate"] * 21, "up_share": prm["p_up"]})
    return pd.DataFrame(rows)


def ga_burst_calibration(state: Dict[str, Any], B: Dict[str, Any], h: int = GA_MFE_H, start: Optional[str] = None,
                         step: int = 5, max_n: int = 3000, seed: int = 7) -> pd.DataFrame:
    """Weekly RS-leader signals: the burst model's and the Gaussian model's P(target before stop within h) from the
    close, against what happened (high / low path). One row per (date, name)."""
    P = state["P"]
    idx = state["rs"].index
    ok = state["leader"] & state["liquid"] & state["stop"].notna() & state["target"].notna()
    ok &= state["risk_atr"] > 0
    first = int(np.argmax(state["reward_atr"].notna().any(axis=1).to_numpy())) if state["reward_atr"].notna().any().any() else len(idx)
    first = max(first, int(B["nobs"].notna().any(axis=1).to_numpy().argmax()))
    if start is not None:
        first = max(first, int(idx.searchsorted(pd.Timestamp(start))))
    pairs = []
    for i in range(first, len(idx) - h - 1, step):
        js = np.where(ok.iloc[i].to_numpy())[0]
        pairs += [(i, j) for j in js]
    if not pairs:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    if len(pairs) > max_n:
        pairs = [pairs[k] for k in sorted(rng.choice(len(pairs), max_n, replace=False))]
    out = []
    by_i: Dict[int, List[int]] = {}
    for i, j in pairs:
        by_i.setdefault(i, []).append(j)
    cols = state["rs"].columns
    Cn, An = P["close"].to_numpy(float), state["atr"].to_numpy(float)
    for i, js in by_i.items():
        js = np.array(js)
        tgt, stp = ga_barrier_outcome(P, i, js, state["stop"].iloc[i].to_numpy(float)[js],
                                   state["target"].iloc[i].to_numpy(float)[js], h)
        for n, j in enumerate(js):
            mark_r = (Cn[i + h, j] - Cn[i, j]) / (state["risk_atr"].iat[i, j] * An[i, j])
            risk, rew = state["risk_atr"].iat[i, j], state["reward_atr"].iat[i, j]
            prm = ga_burst_params(B, i, j)
            if prm is None:
                continue
            tch = ga_touch_shift(prm["sig"])
            o = ga_burst_odds(prm, risk, rew, [h], touch=tch)
            o0 = ga_burst_odds(prm, risk, rew, [h])
            pg, sg = ga_gauss_odds(prm["sig"], risk, rew, h, touch=tch)
            out.append({"date": idx[i], "ticker": cols[j], "risk_atr": risk, "reward_atr": rew,
                        "p_burst": float(o["p_target"][0]), "p_burst_stop": float(o["p_stop"][0]),
                        "p_burst_raw": float(o0["p_target"][0]),
                        "er_burst": float(o["e_r"][0]), "p_gauss": pg, "p_gauss_stop": sg,
                        "y": int(tgt[n]), "y_stop": int(stp[n]),
                        "r_real": float(rew / risk if tgt[n] else (-1.0 if stp[n] else mark_r)),
                        "lead_group": bool(state["lead_group"].iat[i, j])})
    return pd.DataFrame(out)


def ga_calibration_scores(cal: pd.DataFrame, y: str = "y", models: Sequence[str] = ("p_burst", "p_gauss")) -> pd.DataFrame:
    """Brier score, log loss and Brier skill against the base rate (the base rate is in-sample, which flatters it)."""
    if cal.empty:
        return pd.DataFrame()
    yv = cal[y].to_numpy(float)
    base = float(yv.mean())
    bs0 = float(np.mean((base - yv) ** 2))
    rows = [{"model": "Base rate (every signal gets the average)", "mean_p": base, "brier": bs0,
             "log_loss": float(-np.mean(yv * np.log(max(base, 1e-6)) + (1 - yv) * np.log(max(1 - base, 1e-6)))),
             "skill": 0.0}]
    names = {"p_burst": "Burst model (gamma-Poisson)", "p_gauss": "Random walk (Gaussian closes)",
             "p_burst_raw": "Burst model, closes only (no touch correction)",
             "p_burst_stop": "Burst model (gamma-Poisson)", "p_gauss_stop": "Random walk (Gaussian closes)"}
    for m in models:
        p = np.clip(cal[m].to_numpy(float), 1e-6, 1 - 1e-6)
        okm = np.isfinite(p)
        bs = float(np.mean((p[okm] - yv[okm]) ** 2))
        rows.append({"model": names.get(m, m), "mean_p": float(p[okm].mean()), "brier": bs,
                     "log_loss": float(-np.mean(yv[okm] * np.log(p[okm]) + (1 - yv[okm]) * np.log(1 - p[okm]))),
                     "skill": 1 - bs / bs0 if bs0 > 0 else np.nan})
    return pd.DataFrame(rows)


def ga_reliability(cal: pd.DataFrame, col: str, y: str = "y", bins: int = 10) -> pd.DataFrame:
    """Predicted vs realized by bins of the prediction (quantile bins, so each holds the same count)."""
    if cal.empty or cal[col].nunique() < 3:
        return pd.DataFrame()
    q = pd.qcut(cal[col].rank(method="first"), bins, labels=False)
    g = cal.assign(_b=q).groupby("_b")
    return pd.DataFrame({"predicted": g[col].mean(), "realized": g[y].mean(), "n": g.size()}).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Lab hooks
# ─────────────────────────────────────────────────────────────────────────────
def ga_brief_points(ticker: str, latest: pd.DataFrame) -> Tuple[int, List[str]]:
    """Points and badges for Brief > Setups (su_rank): +1 leading group, +1 asymmetric now,
    -1 extended. latest = name_table(state, only_leading=False)."""
    if latest is None or latest.empty or ticker not in set(latest["ticker"]):
        return 0, []
    r = latest[latest["ticker"] == ticker].iloc[0]
    pts, badges = 0, []
    if bool(r["lead_group"]):
        pts += 1
        badges.append(f"Leading group #{int(r['group_rank'])}" if pd.notna(r["group_rank"]) else "Leading group")
    if r["status"] == "Asymmetric now":
        pts += 1
        badges.append(f"Asymmetric {r['rr']:.1f}:1")
    elif r["status"] == "Extended":
        pts -= 1
        badges.append(f"Extended {r['ext_atr']:.1f} ATR")
    return pts, badges


def ga_split_labels(events: pd.DataFrame, state: Dict[str, Any], date_col: str = "date",
                    ticker_col: str = "ticker") -> pd.DataFrame:
    """Setup ledger splits, read on each event's signal date: ga_group (Leading group / Middle /
    Lagging group by group-strength percentile, top_pct and bottom third) and ga_rr (R:R bucket)."""
    ev = events.copy()
    gp, bk = state["group_pct"], state["rr_bucket"]
    di = gp.index.get_indexer(pd.to_datetime(ev[date_col]), method="ffill")
    ci = gp.columns.get_indexer(ev[ticker_col])
    ok = (di >= 0) & (ci >= 0)
    g = np.full(len(ev), np.nan)
    b = np.full(len(ev), -1)
    g[ok] = gp.to_numpy()[di[ok], ci[ok]]
    b[ok] = bk.to_numpy()[di[ok], ci[ok]]
    top = 1 - state["top_pct"]
    ev["ga_group"] = np.where(~np.isfinite(g), "No group read", np.where(g > top + 1e-12, "Leading group",
                              np.where(g <= 1 / 3, "Lagging group", "Middle")))
    ev["ga_rr"] = [GA_RR_BUCKETS[int(x)] if x >= 0 else "—" for x in b]
    return ev


def ga_params(ss: Any = None, key: str = "ga") -> Dict[str, Any]:
    """The tab's control values (from st.session_state or any dict), with defaults, as ga_state keywords.
    Lets the Brief, the ledger and the Command tab read exactly what the Group leaders tab shows."""
    ss = ss if ss is not None else {}
    g = lambda k, d: ss.get(f"{key}_{k}", d) if hasattr(ss, "get") else d
    return {"min_group": int(g("ming", GA_MIN_GROUP)), "top_pct": float(g("top", int(GA_TOP_PCT * 100))) / 100,
            "rs_min": float(g("rs", GA_RS_MIN)), "rr_min": float(g("rr", GA_RR_MIN)),
            "max_risk": float(g("risk", GA_MAX_RISK_ATR)), "ext_max": float(g("ext", GA_EXT_MAX)),
            "cap_overhead": bool(g("cap", False))}


def ga_rule_labels(gpct: pd.Series, bucket: pd.Series, leader: pd.Series, top_pct: float) -> pd.Series:
    """Setup ledger split for the rule itself."""
    lead = gpct > (1 - top_pct) + 1e-12
    rule = lead & (bucket == 0) & (leader == 1)
    return pd.Series(np.where(rule, "The rule: RS leader, leading group, R:R 3+",
                              np.where(leader == 1, "RS leader, other", np.where(leader == 0, "Not an RS leader", "n/a"))),
                     index=gpct.index)


def ga_group_labels(gpct: pd.Series, top_pct: float) -> pd.Series:
    return pd.Series(np.where(~np.isfinite(gpct), "n/a", np.where(gpct > (1 - top_pct) + 1e-12, "Leading groups",
                              np.where(gpct <= 1 / 3, "Lagging groups (bottom third)", "Middle groups"))), index=gpct.index)


def ga_rr_labels(bucket: pd.Series) -> pd.Series:
    b = bucket.to_numpy(float)
    return pd.Series([GA_RR_BUCKETS[int(x)] if np.isfinite(x) and 0 <= x < len(GA_RR_BUCKETS) else "n/a" for x in b],
                     index=bucket.index)


# ─────────────────────────────────────────────────────────────────────────────
# Demo panel (group factors, so the demo has groups worth finding)
# ─────────────────────────────────────────────────────────────────────────────
def ga_demo_panel(groups: pd.Series, n: int = 900, seed: int = 11, end=None) -> Dict[str, pd.DataFrame]:
    """Synthetic OHLCV with a market factor, a persistent group factor whose drift wanders, and
    idiosyncratic noise. Groups really do take turns leading."""
    rng = np.random.default_rng(seed)
    g = pd.Series(groups).dropna().astype(str)
    names = list(g.index)
    grp = sorted(set(g.values))
    idx = pd.bdate_range(end=pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize(), periods=n)
    mkt = rng.normal(0.0003, 0.009, n)
    gdrift = {k: np.cumsum(rng.normal(0, 0.00006, n)) + rng.normal(0, 0.0004) for k in grp}
    gret = {k: gdrift[k] + rng.normal(0, 0.008, n) for k in grp}
    O, H, L, C, V = {}, {}, {}, {}, {}
    for t in names:
        beta = rng.uniform(0.7, 1.4)
        vol = rng.uniform(0.012, 0.03)
        r = beta * mkt + gret[g[t]] + rng.normal(0, vol, n)
        c = 30 * math.exp(rng.normal(0, 0.6)) * np.exp(np.cumsum(r))
        pc = np.r_[c[0], c[:-1]]
        o = pc * np.exp(rng.normal(0, vol * 0.3, n))
        span = np.abs(rng.normal(0, vol * 0.7, n))
        H[t] = np.maximum(o, c) * np.exp(span * rng.random(n))
        L[t] = np.minimum(o, c) * np.exp(-span * rng.random(n))
        O[t], C[t] = o, c
        V[t] = rng.integers(300_000, 3_000_000, n) * 1.0
    mk = lambda d: pd.DataFrame(d, index=idx)
    return {"open": mk(O), "high": mk(H), "low": mk(L), "close": mk(C), "volume": mk(V)}


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP LEADERS: shared state for the tab, the Brief, the ledger and Command
# ═══════════════════════════════════════════════════════════════════════════

GA_MAP_LABELS = ("Lab groups (industry, Theme for small ones)", "Industry", "Theme")


def ga_lab_maps(cfg) -> Dict[str, pd.Series]:
    """Group maps offered on the tab. The first is resolve_groups, the same map the Alphas, industry RS split and ranker use."""
    uni = cfg["uni"]
    grp, _ = resolve_groups(uni, int(cfg.get("min_group", 5)))
    u = uni.set_index("ticker")
    return {GA_MAP_LABELS[0]: pd.Series(grp, dtype=object).map(lambda g: g.replace("theme:", "Theme: ")),
            GA_MAP_LABELS[1]: u["industry"].replace("", np.nan),
            GA_MAP_LABELS[2]: u["theme"].replace("", np.nan)}


def ga_lab_state(cfg, ab, label: Optional[str] = None, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """ga_state on the universe panel, memoized by data, group map and settings. With no label / params it uses what the
    Group leaders tab is set to (session state), so the Brief, the ledger and Command read the same thing the tab shows."""
    if ab is None:
        return None
    ss = st.session_state
    label = label or ss.get("ga_by", GA_MAP_LABELS[0])
    params = params or ga_params(ss, "ga")
    maps = ga_lab_maps(cfg)
    gmap = maps.get(label, maps[GA_MAP_LABELS[0]])
    cols = ab["P"]["close"].columns
    gsig = zlib.crc32(repr(sorted(gmap.dropna().items())).encode())
    key = ("ga_state", str(ab["asof"]), zlib.crc32(",".join(cols).encode()), label, gsig) + tuple(sorted(params.items()))
    return memo(key, lambda: ga_state(ab["P"], gmap, **params), capacity=300)
SIM_TRIM_FRACS = {"1/4": 0.25, "1/3": 1.0 / 3.0, "1/2": 0.5}
SIM_TRIM_STOPS = {"be": "breakeven", "lock": "+0.5R", "keep": "the initial stop"}
SIM_TRIM_STOP_R = {"be": 0.0, "lock": 0.5, "keep": np.nan}
SIM_RUNNERS = {"ema10": "Close under the 10-day EMA", "ema21": "Close under the 21-day EMA",
               "sma50": "Close under the 50-day SMA", "chandelier": "Chandelier (high - k ATR, the ledger's k)",
               "signals": "Exit signals: a close under the 10-day EMA, a distribution day or a climax"}
SIM_RUNNER_SHORT = {"ema10": "10-day EMA", "ema21": "21-day EMA", "sma50": "50-day SMA", "chandelier": "chandelier",
                    "signals": "exit signals"}
SIM_RUNNER_SPEC = {"ema10": ("ma", 10, "ema"), "ema21": ("ma", 21, "ema"), "sma50": ("ma", 50, "sma"),
                   "chandelier": ("chandelier", 21, "sma"), "signals": ("ma", 10, "ema")}
# Exit signals (the "signals" runner): the first of a close under the 10-day EMA (ma_closes in a row), a distribution
# day (down at least dist_drop % on at least dist_vol x the average volume of the 50 sessions before it) or a climax
# (a close at least climax_ext % over the 50-day SMA). Each ends the trade at that close.
SIM_SIG_DEFAULT = {"dist_drop": 3.0, "dist_vol": 1.5, "climax_ext": 20.0}
SIM_BIG_R = 3.0                  # a "big winner" for the exit comparison
SIM_DEFAULTS = {"sim_part": "paths", "sim_recent": 3, "sim_k": 150, "sim_h": 90, "sim_fit_on": "disc",
                "sim_chains": 4, "sim_iters": 1000, "sim_warm": 500, "sim_cond": "typical", "sim_size": "half",
                "sim_custom": 1.0, "sim_ntr": 100, "sim_dd": 20, "sim_src": "brief", "sim_nbrief": SU_TODAY_N + SU_WEEK_N,
                "sim_plan": "trim", "sim_trim_r": 2.0, "sim_trim_frac": "1/3", "sim_trim_stop": "be", "sim_runner": "ema21",
                "sim_closes": "1", "sim_fail_n": 5, "sim_fail_r": 0.0, "sim_fail_mode": "once", "sim_be_r": 0.0,
                "sim_dist_drop": 3.0, "sim_dist_vol": 1.5, "sim_climax_ext": 20.0}


def sim_brief_pack(Rk: pd.DataFrame, S: pd.DataFrame, bar_date: str, n_max: int = 25) -> Dict[str, Any]:
    """The Brief's names in the order it shows them: today's focus cards, then this week's, then the rest of the names
    that fired, triggered or are setting up, by the Brief's rank. Each keeps the ledger setups its live scans map to,
    so the Simulation can pick the matching ledger signal. Saved by Brief > Setups, read by Stocks > Simulation."""
    if Rk is None or not len(Rk):
        return {"asof": bar_date, "rows": [], "saved": time.time()}
    act, wk = Rk[Rk["status"].isin(["today", "trig"])], Rk[Rk["status"] == "week"]
    focus, week = list(act.index[:SU_TODAY_N]), list(wk.index[:SU_WEEK_N])
    rest = [t for t in list(act.index[SU_TODAY_N:]) + list(wk.index[SU_WEEK_N:]) if t not in focus + week]
    rest.sort(key=lambda t: -_n(Rk.loc[t, "rank"], 0.0))
    rows = []
    for i, t in enumerate((focus + week + rest)[:n_max]):
        r = Rk.loc[t]
        live = S[(S["ticker"] == t) & (S["status"] != "watch")] if S is not None and len(S) else pd.DataFrame()
        ids = [str(x) for x in (live["ledger_id"] if "ledger_id" in live else []) if str(x) and str(x) != "nan"]
        tier = ("today's focus" if t in focus else "this week's focus" if t in week
                else "fired or triggered" if str(r.get("status")) in ("today", "trig") else "setting up")
        rows.append({"ticker": str(t), "order": i + 1, "tier": tier, "status": str(r.get("status", "")),
                     "family": str(r.get("family", "")), "signal": str(r.get("signal", "")),
                     "rank": _n(r.get("rank"), np.nan), "ledger_ids": list(dict.fromkeys(ids)),
                     "trigger": _n(r.get("trigger"), np.nan), "stop": _n(r.get("stop"), np.nan)})
    return {"asof": bar_date, "rows": rows, "saved": time.time()}


def sim_plan_of(ss) -> Dict[str, Any]:
    """The Simulation's trim-and-trail settings (session state) as one plan."""
    g = lambda k_: ss.get(k_, SIM_DEFAULTS[k_])
    return {"kind": "trim", "trim_r": float(g("sim_trim_r")), "frac": SIM_TRIM_FRACS.get(str(g("sim_trim_frac")), 1 / 3),
            "frac_lbl": str(g("sim_trim_frac")), "stop": str(g("sim_trim_stop")), "runner": str(g("sim_runner")),
            "closes": int(g("sim_closes")), "fail_n": int(g("sim_fail_n")), "fail_r": float(g("sim_fail_r")),
            "fail_once": str(g("sim_fail_mode")) != "every", "be_r": float(g("sim_be_r")),
            "dist_drop": float(g("sim_dist_drop")), "dist_vol": float(g("sim_dist_vol")),
            "climax_ext": float(g("sim_climax_ext"))}


def sim_trade_rules(prm: Dict[str, Any], sid: str) -> Dict[str, Any]:
    """One setup's exit rules as lg_label arguments: the ledger's, or the trim-and-trail plan in prm['sim_plan']
    (the same for every setup: trim at the target, the stop raised on the rest, a moving-average or chandelier exit
    for the rest, and a cut for trades not working by a given session)."""
    fam = LG_SETUPS[sid][0]
    base = {"mode": prm["mode"], "win": int(prm["win"]), "cap": float(prm["cap"]), "trail_k": float(prm.get("trail_k", 3.0)),
            "trim": 0.0, "trim_stop_r": 0.0, "trail_from": "entry", "ma_closes": 1, "fail_n": 0, "fail_r": 0.0, "be_r": 0.0,
            "fail_once": False, "ma_type": "sma", "plan": "ledger"}
    pl = prm.get("sim_plan") or {}
    if pl.get("kind") == "trim":
        runner = pl.get("runner", "ema21")
        kind, n_ma, typ = SIM_RUNNER_SPEC.get(runner, SIM_RUNNER_SPEC["ema21"])
        trim_r = float(pl.get("trim_r", 2.0))
        no_tgt = not (np.isfinite(trim_r) and trim_r > 0)        # 0 = no target: the runner's exit takes the whole trade
        sig = ({k_: float(pl.get(k_, v_)) for k_, v_ in SIM_SIG_DEFAULT.items()} if runner == "signals" else None)
        return {**base, "tgt": (np.inf if no_tgt else trim_r), "tlimit": 0, "trail": True, "kind": kind, "trail_ma": n_ma,
                "ma_type": typ, "trim": (0.0 if no_tgt else float(pl.get("frac", 1 / 3))),
                "trim_stop_r": float(SIM_TRIM_STOP_R.get(pl.get("stop", "be"), 0.0)),
                "trail_from": ("entry" if no_tgt else "trim"), "no_target": no_tgt, "sig": sig,
                "ma_closes": int(pl.get("closes", 1)), "fail_n": int(pl.get("fail_n", 0)), "fail_r": float(pl.get("fail_r", 0.0)),
                "fail_once": bool(pl.get("fail_once", True)),
                "be_r": float(pl.get("be_r", 0.0)), "plan": "trim", "runner": runner,
                "stop_lbl": SIM_TRIM_STOPS.get(pl.get("stop", "be"), ""), "frac_lbl": pl.get("frac_lbl", "")}
    trail = lg_exit_rules(prm).get(fam, "target") == "trail"
    return {**base, "tgt": (np.inf if trail else float(prm["tgt"])),
            "tlimit": int(lg_time_limits(prm).get(fam, int(prm["horizon"]))), "trail": trail,
            "kind": str(prm.get("trail", "chandelier")), "trail_ma": int(prm.get("trail_ma", 21))}


def sim_ma_panel(C: pd.DataFrame, rules: Dict[str, Any]) -> Optional[np.ndarray]:
    """The moving average a moving-average exit reads (EMA or SMA), or None for other exits."""
    if not (rules["trail"] and rules["kind"] == "ma"):
        return None
    n_ = int(rules["trail_ma"])
    m_ = C.ewm(span=n_, adjust=False, min_periods=n_).mean() if rules.get("ma_type") == "ema" else C.rolling(n_, min_periods=n_).mean()
    return m_.to_numpy()


def sim_sig_panel(C: pd.DataFrame, rules: Dict[str, Any], V: Optional[pd.DataFrame] = None) -> Optional[np.ndarray]:
    """The exit-signal codes the 'signals' runner reads (dates x names, int8; None for other exits): 1 = a distribution
    day (the close down at least dist_drop % on the day, on at least dist_vol x the average volume of the 50 sessions
    before it; needs volume, so none without it), 2 = a climax (a close at least climax_ext % over the 50-day SMA),
    3 = both. The 10-day EMA part of the runner is the moving-average panel (sim_ma_panel)."""
    sg = rules.get("sig") if rules.get("trail") else None
    if not sg:
        return None
    C = C.astype(float)
    code = np.zeros(C.shape, np.int8)
    s50 = C.rolling(50, min_periods=50).mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        clim = (C / s50 - 1.0 >= float(sg.get("climax_ext", 20.0)) / 100.0).to_numpy()
        if V is not None:
            V = V.reindex(index=C.index, columns=C.columns).astype(float)
            v50 = V.shift(1).rolling(50, min_periods=40).mean()
            dist = ((C / C.shift(1) - 1.0 <= -float(sg.get("dist_drop", 3.0)) / 100.0)
                    & (V >= float(sg.get("dist_vol", 1.5)) * v50)).to_numpy()
            code[dist] |= 1
    code[clim] |= 2
    return code


def sim_label_kw(rules: Dict[str, Any]) -> Dict[str, Any]:
    """The trim-and-trail keywords for lg_label (all neutral under the ledger's exits)."""
    return {"trim_frac": rules.get("trim", 0.0), "trim_stop_r": rules.get("trim_stop_r", 0.0),
            "trail_from": rules.get("trail_from", "entry"), "ma_closes": rules.get("ma_closes", 1),
            "fail_n": rules.get("fail_n", 0), "fail_r": rules.get("fail_r", 0.0), "be_r": rules.get("be_r", 0.0),
            "fail_once": bool(rules.get("fail_once", False))}


def sim_relabel(P: Dict[str, pd.DataFrame], ev: pd.DataFrame, prm: Dict[str, Any], sid: Optional[str] = None) -> pd.DataFrame:
    """The ledger's completed trades re-run under the Simulation's exit plan: the same entries and initial stops on the
    same bars, new exits. Feeds the indicator model and the next-trades view, so all three views score one plan."""
    out = ev.copy()
    rules = sim_trade_rules(prm, sid or next(iter(LG_SETUPS)))
    st0 = out["status"].to_numpy()
    ri = P["close"].index.get_indexer(pd.DatetimeIndex(out["date"]))
    cj = P["close"].columns.get_indexer(out["ticker"].to_numpy())
    lvl = out["stop"].to_numpy(float)
    ok = (st0 == 0) & (ri >= 0) & (cj >= 0) & np.isfinite(lvl)
    out["trimmed"] = False
    if not ok.any():
        return out
    O, Hh, L, C = (P[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    A = _mc_atr(P["high"], P["low"], P["close"], 14).to_numpy()
    ma = sim_ma_panel(P["close"], rules)
    sig = sim_sig_panel(P["close"], rules, P.get("volume"))
    cost = out["cost_bp"].to_numpy(float)[ok] if "cost_bp" in out else float(prm["cost"])
    cost = np.where(np.isfinite(cost), cost, float(prm["cost"])) if np.ndim(cost) else cost
    lab = lg_label(O, Hh, L, C, A, ri[ok], cj[ok], lvl[ok], rules["mode"], rules["win"], rules["tgt"],
                   0 if rules["tlimit"] <= 0 else rules["tlimit"], rules["cap"], 0.5, cost, trail=rules["trail"],
                   trail_kind=rules["kind"], trail_k=rules["trail_k"], ma=ma, mark_open=bool(prm.get("mark_open", False)),
                   exit_sig=sig, **sim_label_kw(rules))
    pos = np.flatnonzero(ok)
    n = len(P["close"].index)

    def put(col, vals, dtype=float):
        arr = out[col].to_numpy(dtype).copy() if col in out else np.full(len(out), np.nan if dtype is float else 0, dtype)
        arr[pos] = vals
        out[col] = arr
    put("status", lab["status"], np.int8)
    put("outcome", lab["outcome"], np.int8)
    for col, k_ in (("r", "r"), ("ret", "ret"), ("mfe_r", "mfe_r"), ("mae_r", "mae_r"), ("exit_px", "exit"),
                    ("target", "target")):
        put(col, lab[k_])
    put("hold", lab["hold"], np.int64)
    ex = (pd.to_datetime(out["exit_date"]).to_numpy().astype("datetime64[ns]").copy() if "exit_date" in out
          else np.full(len(out), np.datetime64("NaT"), "datetime64[ns]"))
    nv = np.full(len(pos), np.datetime64("NaT"), "datetime64[ns]")
    good = lab["exit_i"] >= 0
    nv[good] = pd.DatetimeIndex(P["close"].index[np.clip(lab["exit_i"][good], 0, n - 1)]).to_numpy().astype("datetime64[ns]")
    ex[pos] = nv
    out["exit_date"] = ex
    put("trimmed", lab["trimmed"], bool)
    put("trim_px", lab["trim_px"])
    put("exit_sig", lab["sig_code"], np.int8)
    tdt = np.full(len(out), np.datetime64("NaT"), "datetime64[ns]")
    tv = np.full(len(pos), np.datetime64("NaT"), "datetime64[ns]")
    gt = lab["trim_i"] >= 0
    tv[gt] = pd.DatetimeIndex(P["close"].index[np.clip(lab["trim_i"][gt], 0, n - 1)]).to_numpy().astype("datetime64[ns]")
    tdt[pos] = tv
    out["trim_date"] = tdt
    out["exit_rule"] = np.where(ok, "trim", out["exit_rule"] if "exit_rule" in out else "")
    return out


def sim_plan_txt(rules: Dict[str, Any], tail: str = "no time limit") -> str:
    """The trim-and-trail plan in one sentence."""
    if rules.get("plan") != "trim":
        return ""
    nc = int(rules.get("ma_closes", 1))
    closes_ = 'a close' if nc <= 1 else f'{nc} closes in a row'
    sg = rules.get("sig")
    if sg:
        run_ = (f"the first exit signal: {closes_} under the 10-day EMA, a distribution day (down {sg['dist_drop']:g}%+ "
                f"on {sg['dist_vol']:g}x+ the 50-day volume) or a climax (a close {sg['climax_ext']:g}%+ over the 50-day SMA)")
    elif rules["kind"] == "ma":
        run_ = f"{closes_} under the {SIM_RUNNER_SHORT.get(rules.get('runner', ''), 'average')}"
    else:
        run_ = f"a chandelier stop ({rules['trail_k']:g} ATR under the high)"
    if rules.get("no_target"):
        bits = [f"no target: the whole trade exits on {run_}, or the stop"]
    else:
        bits = [f"sell {rules.get('frac_lbl', '')} at {rules['tgt']:g}R",
                f"then the stop on the rest goes to {rules.get('stop_lbl', 'breakeven')}" if rules.get("stop_lbl") != "the initial stop"
                else "the rest keeps the initial stop",
                f"the rest exits on {run_}"]
    if float(rules.get("be_r", 0)) > 0:
        bits.insert(0, f"breakeven once the high reaches +{rules['be_r']:g}R")
    if int(rules.get("fail_n", 0)) > 0:
        fr = float(rules.get("fail_r", 0))
        thr = ("under the entry" if abs(fr) < 1e-9 else f"more than {abs(fr):g}R under the entry" if fr < 0
               else f"under +{fr:g}R")
        n_ = int(rules["fail_n"])
        bits.append(f"a trade not yet trimmed that closes {thr} at session {n_} is cut there" if rules.get("fail_once", False)
                    else f"a trade not yet trimmed is cut at its first close {thr} from session {n_} on")
    return "; ".join(bits) + (f"; {tail}." if tail else ".")
POS_ACTION_TONE = {"stopped": "bad", "cut": "bad", "sell_rest": "bad", "sell_signal": "bad", "trim": "warn", "raise": "warn",
                   "extended": "warn", "hold": "good", "n/a": ""}


def pos_setup_id(txt: str) -> str:
    """A ledger setup id from what was typed: an id, a setup's label, or nothing."""
    t = str(txt or "").strip()
    if not t:
        return ""
    if t in LG_SETUPS:
        return t
    low = t.lower()
    for sid, v in LG_SETUPS.items():
        if v[1].lower() == low:
            return sid
    for sid, v in LG_SETUPS.items():
        if low in v[1].lower() and sid not in RK_SKIP:
            return sid
    return ""

LAB_PAGES = ("lab_pages.war_room", "lab_pages.brief", "lab_pages.grader", "lab_pages.thesis", "lab_pages.notes",
             "lab_pages.market.climate", "lab_pages.market.narratives", "lab_pages.market.narrative_charts",
             "lab_pages.market.intermarket", "lab_pages.market.mandelbrot", "lab_pages.market.price_action",
             "lab_pages.market.breadth", "lab_pages.market.vol_sentiment", "lab_pages.market.cmt",
             "lab_pages.stocks.screener", "lab_pages.stocks.player_card", "lab_pages.stocks.rs8",
             "lab_pages.stocks.vwap", "lab_pages.stocks.rs_leaders", "lab_pages.stocks.group_leaders",
             "lab_pages.stocks.ipo_leaders", "lab_pages.stocks.alphas", "lab_pages.stocks.orb",
             "lab_pages.stocks.pivots_30m", "lab_pages.stocks.name_stack", "lab_pages.stocks.flows",
             "lab_pages.stocks.kelly_stocks", "lab_pages.options.vol_desk", "lab_pages.options.vrp_desk",
             "lab_pages.options.spreads", "lab_pages.options.market_odds", "lab_pages.options.strategy_lab",
             "lab_pages.options.dealer", "lab_pages.options.debit_screen", "lab_pages.options.strike_hit",
             "lab_pages.options.flow_tape", "lab_pages.options.kelly_spreads")


_THIS_MODULE = sys.modules[__name__]      # this copy, whatever name it runs under


def load_pages() -> None:
    """Import the tab modules (lab_pages/) against this copy of the lab.

    The tab modules import their engines from alpha_options_lab. Streamlit runs this file as __main__, so while they
    load, this copy stands in under that name (otherwise Python would load the 2.7 MB file a second time), and the
    name is put back afterwards. The tab modules are reloaded on every run, so they bind to this run's names, the way
    every rerun of the single file started fresh, and anything a caller set on the module before main()
    (apptest_ep9m_planted_app.py) reaches them."""
    prev = sys.modules.get("alpha_options_lab")
    sys.modules["alpha_options_lab"] = _THIS_MODULE
    try:
        for name in LAB_PAGES:
            if name in sys.modules:
                importlib.reload(sys.modules[name])
            else:
                importlib.import_module(name)
    finally:
        if prev is None:
            del sys.modules["alpha_options_lab"]
        else:
            sys.modules["alpha_options_lab"] = prev


def main() -> None:
    load_pages()
    from lab_pages.war_room import render_command
    from lab_pages.brief import render_brief, render_brief_setups, render_luk
    from lab_pages.grader import render_grader
    from lab_pages.thesis import render_thesis
    from lab_pages.notes import render_notes
    from lab_pages.market.climate import render_climate, render_credit
    from lab_pages.market.narratives import render_narratives
    from lab_pages.market.narrative_charts import render_narrative_charts
    from lab_pages.market.intermarket import render_imk
    from lab_pages.market.mandelbrot import render_mandelbrot
    from lab_pages.market.price_action import render_lbr, render_trend
    from lab_pages.market.breadth import render_breadth
    from lab_pages.market.vol_sentiment import render_volsent
    from lab_pages.market.cmt import render_cmt
    from lab_pages.stocks.screener import render_screener
    from lab_pages.stocks.player_card import render_pc
    from lab_pages.stocks.rs8 import render_rs8
    from lab_pages.stocks.vwap import render_aw
    from lab_pages.stocks.rs_leaders import render_rs_leaders
    from lab_pages.stocks.group_leaders import render_group_leaders
    from lab_pages.stocks.ipo_leaders import render_ipos
    from lab_pages.stocks.alphas import render_alphas
    from lab_pages.stocks.orb import render_orb
    from lab_pages.stocks.pivots_30m import render_pv
    from lab_pages.stocks.name_stack import render_stack
    from lab_pages.stocks.flows import render_flows
    from lab_pages.stocks.kelly_stocks import render_kelly_stocks
    from lab_pages.options.vol_desk import render_voldesk
    from lab_pages.options.vrp_desk import render_vrp_desk
    from lab_pages.options.spreads import render_bull, render_bear
    from lab_pages.options.market_odds import render_odds
    from lab_pages.options.strategy_lab import render_strategy
    from lab_pages.options.dealer import render_dealer
    from lab_pages.options.debit_screen import render_debits
    from lab_pages.options.strike_hit import render_hits
    from lab_pages.options.flow_tape import render_flow
    from lab_pages.options.kelly_spreads import render_kelly_options
    st.set_page_config(page_title=APP_TITLE, page_icon="◈", layout="wide")
    md(CSS)
    cfg = sidebar()
    mast = st.empty()
    status = st.empty()
    top = st.tabs(["War Room", "Brief", "Market", "Stocks", "Options", "Grader", "Thesis", "Notes"])
    with top[2]:
        M = st.tabs(["Climate", "Narratives", "Narrative charts", "Intermarket", "Mandelbrot", "Price action",
                     "Breadth", "Vol & sentiment", "CMT"])
    with top[3]:
        S = lab_tabs(["Screener", "Player card", "RS 8-week", "VWAP", "RS leaders", "Group leaders", "IPO leaders",
                      "Alphas", "Breakout model (ORB)", "30-min pivots", "Name stack", "Filings & flows",
                      "Kelly: stock trades"])
    with top[4]:
        O = lab_tabs(["Vol desk", "VRP desk (American)", "Bull spreads", "Bear spreads", "Market odds", "Strategy lab",
                     "Dealer positioning", "Debit screen", "Strike / hit", "Flow tape", "Kelly: spreads"])
    stamp = (date.today().isoformat(), session_phase())
    base = (stamp, cfg["source"], cfg["drop_partial"], bool(cfg["key"]))

    prog = status.progress(0.0, text="Benchmark ETFs")
    bench_bars, bench_src = get_bars(BENCH, BENCH_DAYS, cfg["source"], cfg["key"], cfg["drop_partial"], prog, "Benchmarks")
    status.empty()
    closes = pd.DataFrame({t: df["close"] for t, df in bench_bars.items()}).sort_index()
    hv_b, spot_b = hv20_of(bench_bars), {t: float(df["close"].iloc[-1]) for t, df in bench_bars.items()}
    dvol_b = {t: float(df["close"].iloc[-1] * df["volume"].iloc[-1]) for t, df in bench_bars.items()}
    term_info = None
    if cfg["source"] in ("massive", "demo") and "SPY" in spot_b:
        term_info = memo(("term",) + base + (cfg["strip"],),
                         lambda: spy_term(cfg["source"], cfg["key"], spot_b["SPY"], hv_b.get("SPY", 0.15), cfg["strip"]))
    clim = mand = None
    clim_err = mand_err = None
    if closes.empty or "SPY" not in closes.columns:
        clim_err = mand_err = (f"no benchmark bars loaded from {cfg['source']}. Check the network, the API key, "
                               "or switch the data source in the sidebar.")
    if not clim_err:
        try:
            clim = memo(("clim",) + base + ((term_info or {}).get("term"),),
                        lambda: climate_page(closes, (term_info or {}).get("term")))
        except Exception as e:
            clim_err = f"{type(e).__name__}: {e}"
        try:
            mand = memo(("mand",) + base, lambda: mandelbrot_page(closes))
        except Exception as e:
            mand_err = f"{type(e).__name__}: {e}"
    nar, nar_err = None, clim_err
    if not clim_err:
        try:
            nar = memo(("nar",) + base, lambda: narrative_page(closes))
        except Exception as e:
            nar_err = f"{type(e).__name__}: {e}"
    ilm = None
    if clim is not None:
        try:
            ilm = memo(("ilm",) + base + ((term_info or {}).get("term"),), lambda: ilmanen_page(closes, clim))
        except Exception as e:
            st.session_state["ilm_err"] = f"{type(e).__name__}: {e}"
    if ilm is not None:
        r_ = ilm["row"]
        st.session_state["ilm_last"] = {"tape": str(r_.get("style_tape") or ""), "sig": str(r_.get("ilm_sig") or ""),
                                        "confirm": str(r_.get("ilm_confirm") or ""), "qmj": str(r_.get("cl_qmj") or ""),
                                        "chip": ilm["chip"]}
    if nar is not None:
        r_ = nar["row"]
        st.session_state["nar_last"] = {"tag": str(r_.get("nar_tag") or "MIXED"), "curve": str(r_.get("curve_regime") or ""),
                                        "roro": _n(r_.get("roro_20"), 0.0), "unwind": _n(r_.get("carry_unwind")) == 1,
                                        "div": _n(r_.get("credit_div_flag")) == 1}
    imk, imk_err = None, clim_err
    if not closes.empty and "SPY" in closes.columns:
        try:
            imk = memo(("imk",) + base + (nar is not None,), lambda: imk_page(closes, nar["f"] if nar is not None else None))
        except Exception as e:
            imk_err = f"{type(e).__name__}: {e}"
    with M[0]:
        render_climate(clim, clim_err, term_info, ilm, fred_bundle(cfg))
        if not closes.empty and "SPY" in closes.columns:
            try:
                render_credit(cfg, closes)
            except Exception as e:
                st.caption(f"Credit canary: {type(e).__name__}: {e}")
    with M[1]:
        try:
            render_narratives(nar, nar_err, closes)
        except Exception as e:
            warnbox(f"Narratives: {type(e).__name__}: {e}")
    with M[2]:
        try:
            render_narrative_charts(nar, nar_err, closes)
        except Exception as e:
            warnbox(f"Narrative charts: {type(e).__name__}: {e}")
    with M[3]:
        try:
            render_imk(cfg, imk, imk_err)
        except Exception as e:
            warnbox(f"Intermarket: {type(e).__name__}: {e}")
    with M[4]:
        render_mandelbrot(mand, mand_err)

    uni = cfg["uni"]
    tickers = list(uni["ticker"])
    prog = status.progress(0.0, text="Universe")
    bars, src = get_bars(tickers, UNIVERSE_DAYS, cfg["source"], cfg["key"], cfg["drop_partial"], prog, "Universe")
    status.empty()
    groups, ginfo = resolve_groups(uni, cfg["min_group"])
    ufp = base + (zlib.crc32(",".join(tickers).encode()),)
    ab = None
    if len(bars) >= 10:
        ab = memo(("alpha",) + ufp + (cfg["price_neutral"], cfg["min_group"]),
                  lambda: alpha_block(bars, groups, cfg["price_neutral"], cfg["min_group"]))
    if st.session_state.pop("calib_req", False) and ab is not None:     # the sidebar's Run calibration button
        with st.spinner("Calibrating the composite"):
            st.session_state["calib"] = {"settings": (5, 260, "next_open", 0.03),
                                         "res": calibrate(ab["composite"], ab["P"], 5, 260, "next_open", 0.03)}
    cal_ = (st.session_state.get("calib") or {}).get("res") or {}
    cfg["kelly"]["cal_note"].caption(f"Calibrated {cal_['meta']['score_start']} to {cal_['meta']['score_end']}."
                                     if cal_.get("meta") else "Not calibrated in this session.")
    stack, frames = memo(("stack",) + ufp + (cfg["vol_gate"], cfg["px_min"], cfg["px_max"], cfg["mcap_min"],
                                             tuple(sorted(cfg["refuse"]))),
                         lambda: build_name_stack(uni, bars, bench_bars, cfg["refuse"], cfg["px_min"], cfg["px_max"],
                                                  cfg["mcap_min"], cfg["vol_gate"]))
    hits = memo(("hits",) + ufp + (cfg["vol_gate"], cfg["drift"], tuple(sorted(cfg["refuse"])), cfg["px_min"],
                                   cfg["px_max"], cfg["mcap_min"]),
                lambda: hits_block(uni, bars, frames, bench_bars, cfg["vol_gate"], cfg["drift"]))
    spots = {**spot_b, **{t: float(df["close"].iloc[-1]) for t, df in bars.items()}}
    hvs = {**hv_b, **hv20_of(bars)}
    dvol = {**dvol_b, **{t: float(df["close"].iloc[-1] * df["volume"].iloc[-1]) for t, df in bars.items()}}
    src_counts = pd.Series(src).value_counts().to_dict()

    with M[5]:
        PA = st.tabs(["LBR desk (Raschke)", "Trend systems (Dennis, Seykota)"])
        with PA[0]:
            render_lbr(cfg, bars, ab["snap"] if ab else None)
        with PA[1]:
            try:
                render_trend(cfg, bars, ab["snap"] if ab else None)
            except Exception as e:
                warnbox(f"Trend systems: {type(e).__name__}: {e}")
    with M[6]:
        render_breadth(cfg, ab, bench_bars)
    with M[7]:
        render_volsent(cfg, bench_bars, hvs)
    with M[8]:
        render_cmt(cfg, bench_bars)
    fm = vc = None
    if ab is not None:
        fm = memo(("factors",) + ufp, lambda: factor_metrics(ab["P"], closes))
        vc = memo(("volchar",) + ufp, lambda: volume_character(ab["P"]))
    if "Screener" in S:
        with S["Screener"]:
            render_screener(cfg, uni, ab, bars, bench_bars, stack, hits, fm, vc, clim)
    if "Player card" in S:
        with S["Player card"]:
            try:
                render_pc(cfg, uni, ab, bars, bench_bars)
            except Exception as e:
                warnbox(f"Player card: {type(e).__name__}: {e}")
    if "RS 8-week" in S:
        with S["RS 8-week"]:
            render_rs8(cfg, bars, bench_bars)
    if "VWAP" in S:
        with S["VWAP"]:
            try:
                render_aw(cfg, ab)
            except Exception as e:
                warnbox(f"VWAP: {type(e).__name__}: {e}")
    if "RS leaders" in S:
        with S["RS leaders"]:
            try:
                render_rs_leaders(cfg, uni, ab, bench_bars)
            except Exception as e:
                warnbox(f"RS leaders: {type(e).__name__}: {e}")
    if "Group leaders" in S:
        with S["Group leaders"]:
            try:
                (st.fragment(render_group_leaders) if hasattr(st, "fragment") else render_group_leaders)(cfg, ab)
            except Exception as e:
                warnbox(f"Group leaders: {type(e).__name__}: {e}")
    if "IPO leaders" in S:
        with S["IPO leaders"]:
            try:
                render_ipos(cfg, uni, ab, bars, bench_bars)
            except Exception as e:
                warnbox(f"IPO leaders: {type(e).__name__}: {e}")
    if "Alphas" in S:
        with S["Alphas"]:                                         # a fragment: the page's own controls rerun only this page
            (st.fragment(render_alphas) if hasattr(st, "fragment") else render_alphas)(ab, cfg, ginfo, src_counts, cfg["refuse"])
    if "Breakout model (ORB)" in S:
        with S["Breakout model (ORB)"]:                                        # fragments: their buttons rerun only the page
            try:
                (st.fragment(render_orb) if hasattr(st, "fragment") else render_orb)(cfg, uni, ab, bars, bench_bars)
            except Exception as e:
                warnbox(f"Breakout model: {type(e).__name__}: {e}")
    if "30-min pivots" in S:
        with S["30-min pivots"]:                                        # a fragment: its buttons rerun only the page
            try:
                (st.fragment(render_pv) if hasattr(st, "fragment") else render_pv)(cfg, ab, bars)
            except Exception as e:
                warnbox(f"30-min pivots: {type(e).__name__}: {e}")
    if "Name stack" in S:
        with S["Name stack"]:
            render_stack(stack, frames, bars)
    if "Filings & flows" in S:
        with S["Filings & flows"]:
            render_flows(cfg, uni, ab, bars)
    if "Kelly: stock trades" in S:
        with S["Kelly: stock trades"]:
            render_kelly_stocks(cfg, ab, bars, bench_bars, frames, clim, mand, hvs)
    if "Vol desk" in O:
        with O["Vol desk"]:
            render_voldesk(cfg, ab, bars, bench_bars, hvs)
    if "VRP desk (American)" in O:
        with O["VRP desk (American)"]:
            try:
                render_vrp_desk(cfg, ab, bars, bench_bars)
            except Exception as e:
                warnbox(f"VRP desk: {type(e).__name__}: {e}")
    if "Bull spreads" in O:
        with O["Bull spreads"]:
            try:
                render_bull(cfg, ab, bars, bench_bars, clim)
            except Exception as e:
                warnbox(f"Bull spreads: {type(e).__name__}: {e}")
    if "Bear spreads" in O:
        with O["Bear spreads"]:
            try:
                render_bear(cfg, ab, bars, bench_bars, clim)
            except Exception as e:
                warnbox(f"Bear spreads: {type(e).__name__}: {e}")
    if "Market odds" in O:
        with O["Market odds"]:
            try:
                render_odds(cfg, ab, bars, bench_bars)
            except Exception as e:
                warnbox(f"Market odds: {type(e).__name__}: {e}")
    if "Strategy lab" in O:
        with O["Strategy lab"]:
            render_strategy(cfg, ab, bars, bench_bars)
    if "Dealer positioning" in O:
        with O["Dealer positioning"]:
            render_dealer(cfg, bars, bench_bars, hvs)
    if "Debit screen" in O:
        with O["Debit screen"]:
            render_debits(cfg, ab, spots, hvs)
    if "Strike / hit" in O:
        with O["Strike / hit"]:
            render_hits(hits, stack)
    if "Flow tape" in O:
        with O["Flow tape"]:
            render_flow(cfg, ab, spots, hvs, dvol)
    if "Kelly: spreads" in O:
        with O["Kelly: spreads"]:
            render_kelly_options(cfg, ab, bars, bench_bars, frames, clim, mand, hvs)
    with top[5]:
        try:
            render_grader(cfg, uni, bars, bench_bars, hvs, clim)
        except Exception as e:
            warnbox(f"Grader: {type(e).__name__}: {e}")
    with top[6]:
        render_thesis(cfg, ab, bars, bench_bars, stack, hits, frames, fm, clim, mand)
    with top[7]:
        render_notes(src_counts, bench_src, [t for t, s in src.items() if s == "miss"])
    with top[1]:
        BT = st.tabs(["Today's brief", "Setups: today & this week", "Pre-market scanner (Luk)"])
        brief_ctx = None
        with BT[0]:
            try:
                brief_ctx = render_brief(cfg, uni, ab, bars, bench_bars, clim)
            except Exception as e:
                warnbox(f"Brief: {type(e).__name__}: {e}")
        with BT[1]:
            try:
                (st.fragment(render_brief_setups) if hasattr(st, "fragment") else render_brief_setups)(
                    cfg, uni, ab, bars, bench_bars, stack, hits, fm, vc, clim, brief_ctx)
            except Exception as e:
                warnbox(f"Setups: {type(e).__name__}: {e}")
        with BT[2]:
            try:
                (st.fragment(render_luk) if hasattr(st, "fragment") else render_luk)(cfg, uni, ab, bars, bench_bars)
            except Exception as e:
                warnbox(f"Pre-market scanner: {type(e).__name__}: {e}")
    with top[0]:
        render_command(cfg, clim, mand, ab, stack, hits, cfg["refuse"], bars, bench_bars, imk)

    asof = str(ab["asof"].date()) if ab else (str(closes.index[-1].date()) if len(closes) else "n/a")
    via = ", ".join(f"{v} {k}" for k, v in src_counts.items())
    mast.markdown(
        f"<div class='mast'><div class='mast-title'>{_esc(APP_TITLE.upper())}</div>"
        f"<div class='mast-meta'>Close of {_esc(asof)}<br/>{len(bars)} of {len(tickers)} names loaded ({_esc(via)})<br/>"
        f"Source: {_esc(cfg['source'])}{' (quotes stripped)' if cfg['source'] == 'demo' and cfg['strip'] else ''}</div></div>",
        unsafe_allow_html=True)


THEME_FLAGS = ["--theme.base=dark", f"--theme.primaryColor={C_ACCENT}", f"--theme.backgroundColor={C_BG}",
               f"--theme.secondaryBackgroundColor={C_PANEL}", f"--theme.textColor={C_TEXT}"]


def _launch() -> None:
    """`python alpha_options_lab.py [streamlit flags]` starts the dashboard with the War Room theme."""
    import sys
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())] + THEME_FLAGS + sys.argv[1:]
    sys.exit(stcli.main())


def _in_streamlit() -> bool:
    try:
        from streamlit.runtime import exists
        return bool(exists())
    except Exception:
        return False


if __name__ == "__main__":
    if _in_streamlit():
        main()
    else:
        _launch()
