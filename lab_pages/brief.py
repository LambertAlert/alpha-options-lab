"""Brief (Today's brief, Setups, Pre-market scanner) tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import re
import time
import zlib
from concurrent.futures import as_completed, ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    BRIEF_COND_COLOR, BRIEF_MIN_DV, BRIEF_MIN_PX, BRIEF_RISK_MULT, BRIEF_SIZE, C_ACCENT, C_BLUE, C_MUTED, C_RED,
    C_TEXT, LA_K, LG_FILE, LG_SETUPS, LK_CAP_LOOKUPS, LK_DEFAULTS, LK_MIN_FRESH, MC_SETUPS, NC_A, NC_B, NC_MA200,
    NC_YEXT, PlanError, SU_FAMILIES, SU_FETCH, SU_MIN_ADR, SU_MIN_DV, SU_MIN_PX, SU_NEAR_PCT, SU_STATUS_RANK,
    SU_TABLE_N, SU_TODAY_N, SU_WEEK_N, UNIVERSE_DAYS, VX_K, _ET, _alt, _brief_store, _compute_store, _esc, _fmt_big,
    _n, _nc_legend, brief_grade, brief_phase, brief_snapshot, build_brief, demo_catalysts, et_offset_hours, et_today,
    fetch_overview, fetch_short, focus_card_html, fred_series, ga_brief_points, ga_group_table, ga_lab_state,
    ga_name_table, get_bars, hero_html, http_json, in_play_table, ipo_demo, ipo_endpoint, kpi_html, kpi_row,
    last_completed_session, lg_demo_market, lk_apply_caps, lk_caps, lk_demo_snapshot, lk_ep_gap, lk_fade, lk_features,
    lk_live, lk_scan, lk_whole_panel, load_book, massive_get_all, mc_favored, mc_posture, md, memo, note,
    panel_from_bars, sec, session_volume_frac, show_chart, show_df, sim_brief_pack, snap_asof, su_adr, su_candidates,
    su_frame, su_rank, warnbox,
)


BRIEF_FETCH, BRIEF_SHOW = 8, 30                                 # names whose catalysts are looked up; rows shown


BRIEF_COND_READ = {
    "STRONG": "SPY is above a rising 21-day and its 50-day, most stocks are above their 40-day and 4% breakouts outnumber "
              "breakdowns. Press the good setups.",
    "PULLBACK": "SPY is under its 21-day but above its 50-day: a pullback inside an uptrend. Buy only names that are "
                "holding their own averages.",
    "CHOPPY": "Price, breadth and momentum disagree. Trade smaller and take profits quicker.",
    "BOUNCING": "SPY is under its 50-day and breadth is weak, but it is turning up. Bounces in weak tapes fail more "
                "often, so wait for follow-through before adding risk.",
    "WEAK": "SPY is under its 50-day, most stocks are under their 40-day and breakdowns outnumber breakouts. "
            "Protect capital.",
}


CATALYST_WORDS = [("Earnings", r"earnings|results|quarter|revenue|\beps\b|guidance|beats|misses|outlook|q[1-4]\b"),
                  ("FDA / clinical", r"\bfda\b|approval|approved|trial|phase [123i]|data readout|clinical|pdufa"),
                  ("M&A", r"acquire|acquisition|merger|buyout|to buy |takeover|deal to|tender offer"),
                  ("Offering", r"offering|priced|private placement|dilut|convertible notes|at-the-market"),
                  ("Analyst", r"upgrade|downgrade|price target|initiat|reiterat"),
                  ("Contract", r"contract|award|order|partnership|agreement|collaborat|selected by")]


FRED_RELEASE_TIMES = {"Consumer Price Index": "8:30", "Employment Situation": "8:30", "Gross Domestic Product": "8:30",
                      "Personal Income and Outlays": "8:30", "Producer Price Index": "8:30",
                      "Advance Monthly Sales for Retail and Food Services": "8:30",
                      "Unemployment Insurance Weekly Claims": "8:30", "New Residential Construction": "8:30",
                      "Durable Goods": "8:30", "Employment Cost Index": "8:30", "Job Openings and Labor Turnover Survey": "10:00",
                      "New Residential Sales": "10:00", "Surveys of Consumers": "10:00",
                      "Industrial Production and Capacity Utilization": "9:15", "FOMC Press Release": "14:00"}


FRED_RELEASE_PREV = {"Consumer Price Index": ("CPIAUCSL", "yoy", "CPI, year over year"),
                     "Employment Situation": ("PAYEMS", "diff", "payrolls, monthly change (thousands)"),
                     "Unemployment Insurance Weekly Claims": ("ICSA", "level", "initial claims"),
                     "Producer Price Index": ("PPIFIS", "yoy", "PPI final demand, year over year"),
                     "Personal Income and Outlays": ("PCEPILFE", "yoy", "core PCE prices, year over year"),
                     "Advance Monthly Sales for Retail and Food Services": ("RSAFS", "mom", "retail sales, month over month"),
                     "Gross Domestic Product": ("A191RL1Q225SBEA", "level", "real GDP growth, annualized %"),
                     "Job Openings and Labor Turnover Survey": ("JTSJOL", "level", "job openings (thousands)"),
                     "Surveys of Consumers": ("UMCSENT", "level", "Michigan sentiment"),
                     "FOMC Press Release": ("DFEDTARU", "level", "fed funds target, upper bound %")}


SECTOR_WATCH = {"XLK": "Technology", "SMH": "Semiconductors", "IGV": "Software", "CIBR": "Cybersecurity",
                "XLC": "Communications", "XLY": "Discretionary", "XRT": "Retail", "ITB": "Homebuilders", "XLF": "Financials",
                "KRE": "Regional banks", "XLV": "Health care", "IBB": "Biotech", "XLI": "Industrials", "ITA": "Aerospace & defense",
                "IYT": "Transports", "XLE": "Energy", "XOP": "Oil & gas E&P", "OIH": "Oil services", "XLB": "Materials",
                "GDX": "Gold miners", "XLP": "Staples", "XLU": "Utilities", "XLRE": "Real estate"}


def classify_catalyst(text: str) -> str:
    t = (text or "").lower()
    for name, pat in CATALYST_WORDS:
        if re.search(pat, t):
            return name
    return "News" if t.strip() else ""


def pick_catalyst(headlines: List[Dict[str, Any]], earned: bool = False) -> Tuple[str, Optional[Dict[str, Any]]]:
    """The most specific catalyst among the headlines (earnings first when the company just reported)."""
    order = [n for n, _ in CATALYST_WORDS] + ["News"]
    tagged = [(classify_catalyst(h.get("title", "")), h) for h in headlines]
    if earned:
        hit = next((h for c, h in tagged if c == "Earnings"), headlines[0] if headlines else None)
        return "Earnings", hit
    tagged = [x for x in tagged if x[0]]
    if not tagged:
        return "", None
    best = min(tagged, key=lambda x: order.index(x[0]))
    return best


def fetch_headlines(tk: str, key: str, since: date, n: int = 4) -> List[Dict[str, Any]]:
    rows = massive_get_all("/v2/reference/news", {"ticker": tk, "limit": 10, "order": "desc", "sort": "published_utc",
                                                  "published_utc.gte": since.isoformat()}, key, max_pages=1)
    out = []
    for r in rows[:n]:
        ins = next((i for i in (r.get("insights") or []) if (i.get("ticker") or "").upper() == tk), {})
        out.append({"title": r.get("title") or "", "published": r.get("published_utc") or "",
                    "publisher": (r.get("publisher") or {}).get("name") or "", "url": r.get("article_url") or "",
                    "sentiment": ins.get("sentiment") or "", "reason": ins.get("sentiment_reasoning") or ""})
    return out


def lookup_catalysts(tickers: List[str], key: str, since: date) -> Dict[str, Dict[str, Any]]:
    """Headlines, short interest and the reference profile for each name, in parallel."""
    def one(t):
        out: Dict[str, Any] = {"headlines": [], "short": {}, "ov": {}}
        for k, fn in (("headlines", lambda: fetch_headlines(t, key, since)), ("short", lambda: fetch_short(t, key)),
                      ("ov", lambda: fetch_overview(t, key))):
            try:
                out[k] = fn()
            except Exception as e:
                out.setdefault("errors", []).append(f"{k}: {type(e).__name__}")
        return t, out
    res: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(one, t) for t in tickers]):
            t, o = fut.result()
            res[t] = o
    return res


def earnings_calendar(key: str, start: date, end: date) -> pd.DataFrame:
    """Benzinga earnings via Massive (date, time, estimates, surprises), when the plan includes it."""
    rows = massive_get_all("/benzinga/v1/earnings", {"date.gte": start.isoformat(), "date.lte": end.isoformat(),
                                                     "limit": 1000, "sort": "date.asc"}, key, max_pages=8)
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    keep = [c for c in ("ticker", "company_name", "date", "time", "estimated_eps", "actual_eps", "eps_surprise_percent",
                        "estimated_revenue", "actual_revenue", "revenue_surprise_percent", "importance", "date_status")
            if c in d]
    d = d[keep].copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    return d.dropna(subset=["date"])


def earnings_slot(time_str: Any) -> str:
    """Before the open, after the close, or during the day, from an HH:MM:SS time (ET)."""
    m = re.match(r"(\d{1,2}):(\d{2})", str(time_str or ""))
    if not m:
        return "time n/a"
    h, mi = int(m.group(1)), int(m.group(2))
    return "before the open" if (h, mi) < (9, 30) else "after the close" if h >= 16 else "during the day"


def split_earnings(E: pd.DataFrame, today: date) -> Dict[str, pd.DataFrame]:
    """Reported since the last close (today's catalysts), tonight after the close, the next session before the open, and
    the rest of the week."""
    if E is None or E.empty:
        return {k: pd.DataFrame() for k in ("reported", "tonight", "tomorrow", "later")}
    E = E.copy()
    E["slot"] = E["time"].map(earnings_slot) if "time" in E else "time n/a"
    t0 = pd.Timestamp(today)
    prev = t0 - pd.offsets.BDay(1)
    nxt = t0 + pd.offsets.BDay(1)
    d = E["date"].dt.normalize()
    rep = ((d == prev) & (E["slot"] == "after the close")) | ((d == t0) & (E["slot"] == "before the open"))
    ton = (d == t0) & E["slot"].isin(["after the close", "during the day", "time n/a"])
    tom = (d == nxt) & E["slot"].isin(["before the open", "time n/a"])
    later = (d > t0) & ~tom
    return {"reported": E[rep], "tonight": E[ton], "tomorrow": E[tom], "later": E[later & (d <= t0 + pd.Timedelta(days=7))]}


def fred_calendar(key: str, start: date, days: int = 10) -> pd.DataFrame:
    """Upcoming release dates for the market-moving FRED releases (no consensus: FRED doesn't carry forecasts)."""
    end = start + timedelta(days=days)
    js = http_json("https://api.stlouisfed.org/fred/releases/dates",
                   {"api_key": key, "file_type": "json", "realtime_start": start.isoformat(), "realtime_end": end.isoformat(),
                    "include_release_dates_with_no_data": "true", "order_by": "release_date", "sort_order": "asc",
                    "limit": 1000})
    return match_fred_releases((js or {}).get("release_dates") or [], start, end)


def match_fred_releases(rows: List[Dict[str, Any]], start: date, end: date) -> pd.DataFrame:
    out = []
    for r in rows:
        name = str(r.get("release_name") or "")
        hit = next((k for k in FRED_RELEASE_TIMES if k.lower() in name.lower()), None)
        d = pd.Timestamp(r.get("date"))
        if hit and pd.Timestamp(start) <= d <= pd.Timestamp(end):
            out.append({"date": d, "release": hit, "time_et": FRED_RELEASE_TIMES[hit], "fred_name": name})
    if not out:
        return pd.DataFrame(columns=["date", "release", "time_et", "fred_name"])
    out = pd.DataFrame(out).drop_duplicates(["date", "release"])
    out["_m"] = out["time_et"].map(lambda x: int(x.split(":")[0]) * 60 + int(x.split(":")[1]))
    return out.sort_values(["date", "_m", "release"]).drop(columns="_m").reset_index(drop=True)


def fred_prev(series: Dict[str, pd.Series], release: str) -> Tuple[str, str]:
    """The last print of the headline series behind a release, in the units the market quotes it."""
    spec = FRED_RELEASE_PREV.get(release)
    if not spec:
        return "", ""
    sid, how, lab_ = spec
    s = series.get(sid)
    if s is None or s.dropna().empty:
        return "", lab_
    s = s.dropna()
    if how == "yoy":
        if len(s) < 13:
            return "", lab_
        v = f"{(s.iloc[-1] / s.iloc[-13] - 1) * 100:.1f}% ({s.index[-1]:%b})"
    elif how == "mom":
        v = f"{(s.iloc[-1] / s.iloc[-2] - 1) * 100:+.1f}% ({s.index[-1]:%b})"
    elif how == "diff":
        v = f"{s.iloc[-1] - s.iloc[-2]:+,.0f} ({s.index[-1]:%b})"
    else:
        v = f"{s.iloc[-1]:,.2f} ({s.index[-1]:%b %d})" if s.iloc[-1] < 100 else f"{s.iloc[-1]:,.0f} ({s.index[-1]:%b %d})"
    return v, lab_


def demo_brief_extras(tickers: List[str], today: date) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(zlib.crc32(b"brief" + today.isoformat().encode()))
    t0 = pd.Timestamp(today)
    days = [t0 - pd.offsets.BDay(1)] + [t0 + pd.offsets.BDay(k) for k in range(0, 5)]
    n = min(24, len(tickers))
    earn = pd.DataFrame({"ticker": rng.choice(tickers, n, replace=False), "date": rng.choice(days, n),
                         "time": rng.choice(["07:00:00", "16:05:00", "08:30:00", "16:30:00"], n),
                         "estimated_eps": rng.normal(0.8, 0.5, n).round(2), "importance": rng.integers(1, 5, n)})
    earn["company_name"] = "(demo)"
    earn["date"] = pd.to_datetime(earn["date"])
    rel = ["Unemployment Insurance Weekly Claims", "Consumer Price Index", "Advance Monthly Sales for Retail and Food Services",
           "Surveys of Consumers"]
    macro = pd.DataFrame({"date": [days[2], days[3], days[4], days[5]], "release": rel})
    macro["time_et"] = macro["release"].map(FRED_RELEASE_TIMES)
    return {"earn": earn, "macro": macro}


def brief_levels(d: pd.DataFrame, live: Optional[Dict[str, float]] = None, today: Optional[date] = None) -> pd.DataFrame:
    """Key prices for the focus name: the gap-fill line, yesterday's range, today's range, the averages and the 52-week
    extremes, with distance from the last price. `live` holds today's snapshot values; without it the last bar is today."""
    d = d.dropna(subset=["close"])
    if live:
        hist = d[d.index < pd.Timestamp(today or et_today())]
        cur = live
    else:
        hist, row = d.iloc[:-1], d.iloc[-1]
        cur = {"open": row["open"], "high": row["high"], "low": row["low"], "last": row["close"]}
    if len(hist) < 25:
        return pd.DataFrame(columns=["level", "price", "vs_last", "side"])
    c = hist["close"]
    lv = [("Prior close (gap fill)", c.iloc[-1]), ("Prior day high", hist["high"].iloc[-1]),
          ("Prior day low", hist["low"].iloc[-1]), ("Today's open", cur.get("open")), ("Today's high", cur.get("high")),
          ("Today's low", cur.get("low")), ("21-day EMA", c.ewm(span=21, adjust=False).mean().iloc[-1]),
          ("50-day", c.iloc[-50:].mean() if len(c) >= 50 else np.nan), ("200-day", c.iloc[-200:].mean() if len(c) >= 200 else np.nan),
          ("52-week high", hist["high"].iloc[-252:].max()), ("52-week low", hist["low"].iloc[-252:].min())]
    last = float(cur["last"])
    out = pd.DataFrame([{"level": k, "price": _n(v, np.nan)} for k, v in lv]).dropna()
    out = out[out["price"] > 0]
    out["vs_last"] = out["price"] / last - 1
    out = out[out["vs_last"].abs() <= 0.6]
    out["side"] = np.where(out["price"] > last, "resistance", "support")
    return out.sort_values("price", ascending=False).reset_index(drop=True)


def trade_updates(book: pd.DataFrame, bars: Dict[str, pd.DataFrame], live: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Each share position against its entry and stop: R multiple, room to the stop in ATRs, distance from the 21-day,
    and a plain action."""
    rows = []
    if book is None or book.empty or "ticker" not in book:
        return pd.DataFrame()
    sleeve = book["sleeve"].astype(str).str.lower() if "sleeve" in book else pd.Series("shares", index=book.index)
    qty = pd.to_numeric(book["shares"], errors="coerce").fillna(0) if "shares" in book else pd.Series(0.0, index=book.index)
    sh = book[sleeve.isin(["shares", "both"]) & qty.ne(0)]
    for r in sh.itertuples():
        t = str(r.ticker).upper()
        d = bars.get(t)
        if d is None or len(d) < 25:
            rows.append({"ticker": t, "action": "no price history loaded"})
            continue
        last = float(d["close"].iloc[-1])
        day = float(d["close"].iloc[-1] / d["close"].iloc[-2] - 1)
        if live is not None and t in live.index:
            last, day = float(live.at[t, "last"]), float(live.at[t, "chg"])
        q, entry, stop = _n(r.shares), _n(r.entry, np.nan), _n(r.stop, np.nan)
        side = 1 if q > 0 else -1
        risk = (entry - stop) * side
        R = (last - entry) * side / risk if risk > 0 else np.nan
        tr = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift()).abs(), (d["low"] - d["close"].shift()).abs()],
                       axis=1).max(axis=1)
        atr = float(tr.iloc[-20:].mean())
        ema21 = float(d["close"].ewm(span=21, adjust=False).mean().iloc[-1])
        room = (last - stop) * side / atr if atr > 0 and np.isfinite(stop) else np.nan
        ext21 = (last - ema21) / atr if atr > 0 else np.nan
        if np.isfinite(stop) and (last - stop) * side <= 0:
            act = "STOP HIT: through the stop"
        elif np.isfinite(room) and room < 1:
            act = "Within 1 ATR of the stop"
        elif np.isfinite(R) and R >= 2 and side * (stop - entry) < 0:
            act = "Up 2R+: move the stop to breakeven"
        elif side > 0 and np.isfinite(ext21) and ext21 >= 4:
            act = f"{ext21:.0f} ATRs over the 21-day: consider a partial"
        elif side > 0 and last < ema21:
            act = "Below the 21-day EMA: tighten"
        else:
            act = "Holding"
        rows.append({"ticker": t, "shares": q, "entry": entry, "stop": stop, "last": last, "day": day,
                     "pnl": (last / entry - 1) * side if entry > 0 else np.nan, "R": R, "room_atr": room, "ext21_atr": ext21,
                     "value": abs(q) * last, "action": act, "note": getattr(r, "note", "")})
    return pd.DataFrame(rows)


def sector_watch(bench_bars: Dict[str, pd.DataFrame], live: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    rows = []
    spy = bench_bars.get("SPY")
    s1m = float(spy["close"].iloc[-1] / spy["close"].iloc[-22] - 1) if spy is not None and len(spy) > 22 else np.nan
    for etf, name in SECTOR_WATCH.items():
        d = bench_bars.get(etf)
        if d is None or len(d) < 60:
            continue
        c = d["close"]
        day = float(c.iloc[-1] / c.iloc[-2] - 1)
        if live is not None and etf in live.index:
            day = float(live.at[etf, "chg"])
        rows.append({"etf": etf, "group": name, "day": day, "w1": float(c.iloc[-1] / c.iloc[-6] - 1),
                     "m1": float(c.iloc[-1] / c.iloc[-22] - 1), "m3": float(c.iloc[-1] / c.iloc[-64] - 1) if len(c) > 64 else np.nan,
                     "vs50": float(c.iloc[-1] / c.iloc[-50:].mean() - 1), "vs_spy_1m": float(c.iloc[-1] / c.iloc[-22] - 1) - s1m,
                     "hi52": float(c.iloc[-1] / d["high"].iloc[-252:].max() - 1)})
    out = pd.DataFrame(rows)
    if len(out):
        out["rank_1m"] = out["vs_spy_1m"].rank(ascending=False).astype(int)
        out = out.sort_values("vs_spy_1m", ascending=False).reset_index(drop=True)
    return out


# ---- Brief: top scans (the list's funnel since the close and since the open) -----------------------------------------

SCAN_ROWS = {"gap_up": "gapped up", "gap_up_hi": "above yesterday's high", "gap_up_in": "inside yesterday's range",
             "pos": "up since last close", "up_open": "moved up since open", "above_vwap": "above VWAP",
             "gap_dn": "gapped down", "gap_dn_lo": "below yesterday's low", "gap_dn_in": "inside yesterday's range",
             "neg": "down since last close", "dn_open": "moved down since open", "below_vwap": "below VWAP"}


SCAN_UP = ("gap_up", "gap_up_hi", "gap_up_in", "pos", "up_open", "above_vwap")


SCAN_DN = ("gap_dn", "gap_dn_lo", "gap_dn_in", "neg", "dn_open", "below_vwap")


SCAN_SUBROWS = {"gap_up_hi", "gap_up_in", "gap_dn_lo", "gap_dn_in"}


SCAN_OPEN_KEYS = {"up_open", "dn_open"}


SCAN_VWAP_KEYS = {"above_vwap", "below_vwap"}


SCAN_PICK_LABEL = {**SCAN_ROWS, "gap_up_hi": "gapped up above yesterday's high", "gap_up_in": "gapped up inside yesterday's range",
                   "gap_dn_lo": "gapped down below yesterday's low", "gap_dn_in": "gapped down inside yesterday's range"}


SCAN_HIST_N = 60


SCAN_REFRESH_S = 300


def _scan_frame(D: pd.DataFrame) -> pd.DataFrame:
    cols = ["prev_close", "open", "last", "prev_high", "prev_low", "high", "low", "vwap"]
    d = D.reindex(columns=cols).astype(float)
    return d[(d["prev_close"] > 0) & (d["last"] > 0)]


def scan_sets(D: pd.DataFrame, premarket: bool = False) -> Dict[str, pd.Series]:
    """Boolean masks, one per scan, over the names with a prior close and a last price.
    The gap rows split by where the open landed against yesterday's range (the inputs of alpha #20); the VWAP rows
    compare the last price with the session VWAP (alpha #42). Before the open there is no open yet: the gap is the
    indicated one (last vs the prior close) and the since-open and VWAP scans stay empty."""
    d = _scan_frame(D)
    nan_ = pd.Series(np.nan, index=d.index)
    o = nan_ if premarket else d["open"].where(d["open"] > 0)
    ref = d["last"] if premarket else o
    gap = ref / d["prev_close"] - 1
    chg = d["last"] / d["prev_close"] - 1
    since = d["last"] / o - 1
    vw = nan_ if premarket else d["vwap"].where(d["vwap"] > 0)
    hi, lo = d["prev_high"].where(d["prev_high"] > 0), d["prev_low"].where(d["prev_low"] > 0)
    gu, gd = gap > 0, gap < 0
    return {"all": pd.Series(True, index=d.index), "gap_up": gu, "gap_up_hi": gu & (ref > hi), "gap_up_in": gu & (ref <= hi),
            "gap_dn": gd, "gap_dn_lo": gd & (ref < lo), "gap_dn_in": gd & (ref >= lo),
            "pos": chg > 0, "neg": chg < 0, "up_open": since > 0, "dn_open": since < 0,
            "above_vwap": d["last"] > vw, "below_vwap": d["last"] < vw}


def scan_body(D: pd.DataFrame, premarket: bool = False) -> pd.Series:
    """Alpha #101 (Kakushadze 2016): (close - open) / (high - low), with the last price for the close intraday.
    +1 opened at the low and trades at the high; -1 the reverse. Undefined before the open or on a zero range
    (the paper adds 0.001 to the range instead; here a zero range is left out)."""
    d = _scan_frame(D)
    if premarket:
        return pd.Series(np.nan, index=d.index)
    rng_ = (d["high"] - d["low"]).where(d["high"] > d["low"])
    return ((d["last"] - d["open"].where(d["open"] > 0)) / rng_).clip(-1.0, 1.0)


def scan_funnel(D: pd.DataFrame, premarket: bool = False) -> Dict[str, Any]:
    """Counts per scan (after @mmonis's 'Top scans'), how the gaps are behaving (gap-ups above their open: held; above
    the prior close: kept; gap-downs back above their open: bounced), split by gap zone, and the #101 body averages."""
    S = scan_sets(D, premarket)
    n = int(S["all"].sum())
    cnt = {k: int(v.sum()) for k, v in S.items() if k != "all"}
    has_open = (not premarket) and bool(D["open"].astype(float).gt(0).any())
    has_vwap = (not premarket) and "vwap" in D and bool(D["vwap"].astype(float).gt(0).any())
    body = scan_body(D, premarket).reindex(S["all"].index)
    ratio = lambda a, b: float((a & b).sum() / b.sum()) if b.sum() else np.nan
    bmean = lambda m: float(body[m].mean()) if bool(m.any()) and body[m].notna().any() else np.nan
    up_o = S["up_open"]
    return {"n": n, "counts": cnt, "share": {k: (v / n if n else np.nan) for k, v in cnt.items()}, "has_open": has_open,
            "has_vwap": has_vwap, "held": ratio(up_o, S["gap_up"]) if has_open else np.nan, "kept": ratio(S["pos"], S["gap_up"]),
            "held_hi": ratio(up_o, S["gap_up_hi"]) if has_open else np.nan,
            "held_in": ratio(up_o, S["gap_up_in"]) if has_open else np.nan,
            "bounced": ratio(up_o, S["gap_dn"]) if has_open else np.nan,
            "body": body, "body_all": bmean(S["all"]), "body_gu": bmean(S["gap_up"]), "body_hi": bmean(S["gap_up_hi"]),
            "body_in": bmean(S["gap_up_in"]), "sets": S}


def scan_funnel_history(P: Dict[str, pd.DataFrame], before: Optional[Any] = None, n: int = SCAN_HIST_N) -> pd.DataFrame:
    """The same scans at each past close: shares of the list (gap zones, up on the day, above the open, above VWAP and
    their mirrors), how many gap-ups held their open overall and per zone, and the #101 body averages.
    Sessions strictly before `before` only, so today's reading is never part of its own baseline."""
    C = P["close"]
    if before is not None:
        C = C[C.index < pd.Timestamp(before)]
    C = C.iloc[-(n + 1):]
    O, Hh, Ll = (P[k].reindex(index=C.index, columns=C.columns) for k in ("open", "high", "low"))
    VW = P["vwap"].reindex(index=C.index, columns=C.columns) if "vwap" in P else None
    pc, ph, pl = C.shift(1), Hh.shift(1), Ll.shift(1)
    ok = pc.gt(0) & C.gt(0) & O.gt(0)
    k = ok.sum(axis=1).astype(float).replace(0, np.nan)
    gu, gd = (O > pc) & ok, (O < pc) & ok
    gu_hi, gu_in = gu & (O > ph), gu & (O <= ph)
    gd_lo, gd_in = gd & (O < pl), gd & (O >= pl)
    pos, neg = (C > pc) & ok, (C < pc) & ok
    uo, do = (C > O) & ok, (C < O) & ok
    nz = lambda m: m.sum(axis=1).astype(float).replace(0, np.nan)
    body = ((C - O) / (Hh - Ll).where(Hh > Ll)).clip(-1.0, 1.0).where(ok)
    H = pd.DataFrame({"n": k, "gap_up": gu.sum(axis=1) / k, "gap_up_hi": gu_hi.sum(axis=1) / k, "gap_up_in": gu_in.sum(axis=1) / k,
                      "pos": pos.sum(axis=1) / k, "up_open": uo.sum(axis=1) / k,
                      "gap_dn": gd.sum(axis=1) / k, "gap_dn_lo": gd_lo.sum(axis=1) / k, "gap_dn_in": gd_in.sum(axis=1) / k,
                      "neg": neg.sum(axis=1) / k, "dn_open": do.sum(axis=1) / k,
                      "held": (gu & uo).sum(axis=1) / nz(gu), "kept": (gu & pos).sum(axis=1) / nz(gu),
                      "held_hi": (gu_hi & uo).sum(axis=1) / nz(gu_hi), "held_in": (gu_in & uo).sum(axis=1) / nz(gu_in),
                      "bounced": (gd & uo).sum(axis=1) / nz(gd),
                      "body_all": body.mean(axis=1), "body_gu": body.where(gu).mean(axis=1),
                      "body_hi": body.where(gu_hi).mean(axis=1), "body_in": body.where(gu_in).mean(axis=1)})
    if VW is not None:
        okv = ok & VW.gt(0)
        kv = okv.sum(axis=1).astype(float).replace(0, np.nan)
        H["above_vwap"] = ((C > VW) & okv).sum(axis=1) / kv
        H["below_vwap"] = ((C < VW) & okv).sum(axis=1) / kv
    else:
        H["above_vwap"] = H["below_vwap"] = np.nan
    return H.iloc[1:].dropna(subset=["n"]).iloc[-n:]


def pct_rank(hist: pd.Series, x: float) -> float:
    """Percentile of x within a history (ties count half), 0-100."""
    h = pd.Series(hist).dropna().to_numpy(float)
    if not len(h) or not np.isfinite(_n(x, np.nan)):
        return np.nan
    return float(((h < x).sum() + 0.5 * (h == x).sum()) / len(h) * 100)


def scan_read(F: Dict[str, Any], H: pd.DataFrame) -> str:
    """Plain sentences on the day's character: are the gap-ups holding their open against the usual close, and does
    it matter whether they gapped out of yesterday's range (alpha #20) or stayed inside it?"""
    n_gu = F["counts"]["gap_up"]
    if F["n"] == 0:
        return "No names to scan."
    if not F["has_open"]:
        return (f"Before the open: {n_gu} of {F['n']} names indicated higher ({F['counts']['gap_up_hi']} above yesterday's "
                f"high), {F['counts']['gap_dn']} lower. The since-open, VWAP and body readings fill in after 9:30 ET.")
    if n_gu < 5:
        return f"Only {n_gu} gap-ups, too few to read how gaps are behaving."
    med = float(H["held"].median()) if len(H) and "held" in H and H["held"].notna().any() else np.nan
    held, kept = F["held"], F["kept"]
    s = (f"Of {n_gu} gap-ups, {int(round(held * n_gu))} ({held:.0%}) trade above their open and "
         f"{int(round(kept * n_gu))} ({kept:.0%}) above yesterday's close")
    if np.isfinite(med):
        s += f"; on the last {len(H)} sessions a median {med:.0%} of gap-ups closed above their open"
        s += (". Gaps are fading more than usual: the open has been sold." if held <= med - 0.15 else
              ". Gaps are holding better than usual: buyers kept adding after the open." if held >= med + 0.15 else
              ". Gaps are behaving about as usual.")
    else:
        s += "."
    nh, ni = F["counts"]["gap_up_hi"], F["counts"]["gap_up_in"]
    if nh >= 3 and ni >= 3:
        hh, hi_ = F["held_hi"], F["held_in"]
        s += (f" Above yesterday's high: {int(round(hh * nh))} of {nh} hold their open (#101 body {F['body_hi']:+.2f}); "
              f"inside the range: {int(round(hi_ * ni))} of {ni} (body {F['body_in']:+.2f}).")
    return s


def _ordinal(k: int) -> str:
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def scan_funnel_html(F: Dict[str, Any], keys: Tuple[str, ...], color: str, title: str, list_label: str,
                     H: Optional[pd.DataFrame] = None) -> str:
    """The funnel panel: the list count, then one row per scan with its count and a bar filled to its share of the list;
    the gap-zone rows sit indented under their gap row. Built as one finished HTML string before any column context."""
    n = max(F["n"], 1)
    rows = [f"<div class='sf-row'><div class='sf-lbl'>{_esc(list_label)}</div><div class='sf-n'>{F['n']:,}</div>"
            f"<div class='sf-bar'><div class='sf-fill' style='width:100%;background:var(--muted)'></div></div></div>"]
    for k in keys:
        c = F["counts"][k]
        waits = (k in SCAN_OPEN_KEYS and not F["has_open"]) or (k in SCAN_VWAP_KEYS and not F.get("has_vwap", False))
        if waits:
            sub = ("needs VWAP: Massive or demo bars" if k in SCAN_VWAP_KEYS and F["has_open"] else "after the open")
        else:
            sub = f"{c / n:.0%} of list"
            if H is not None and len(H) >= 20 and k in H:
                pr = pct_rank(H[k], c / n)
                if np.isfinite(pr):
                    sub += f" · {_ordinal(int(round(pr)))} pctl of {len(H)} sessions"
        w = 0 if waits else min(100.0, c / n * 100)
        cn = "" if waits else f"{c:,}"
        cls = "sf-row sf-subrow" if k in SCAN_SUBROWS else "sf-row"
        rows.append(f"<div class='{cls}'><div class='sf-lbl'>{_esc(SCAN_ROWS[k])}<div class='sf-sub'>{_esc(sub)}</div></div>"
                    f"<div class='sf-n'>{cn}</div>"
                    f"<div class='sf-bar'><div class='sf-fill' style='width:{w:.1f}%;background:{color}'></div></div></div>")
    return f"<div class='sf-box'><div class='sf-hd'>{_esc(title)}</div>{''.join(rows)}</div>"


def scan_by_theme(D: pd.DataFrame, S: Dict[str, pd.Series], min_names: int = 3) -> pd.DataFrame:
    """The funnel per theme: which groups are holding their gains since the close and since the open."""
    if "theme" not in D:
        return pd.DataFrame()
    th = D["theme"].reindex(S["all"].index).fillna("").astype(str)
    th = th[th != ""]
    if th.empty:
        return pd.DataFrame()
    X = pd.DataFrame({k: S[k].reindex(th.index).astype(float) for k in ("gap_up", "pos", "up_open")})
    X["chg"] = (D["last"] / D["prev_close"] - 1).reindex(th.index).astype(float)
    X["theme"] = th
    g = X.groupby("theme").agg(names=("chg", "size"), gap_up=("gap_up", "mean"), pos=("pos", "mean"),
                               up_open=("up_open", "mean"), med_chg=("chg", "median"))
    g = g[g["names"] >= min_names]
    return g.sort_values(["up_open", "pos"], ascending=False).reset_index()


# ---- Brief: rendering ---------------------------------------------------------

BRIEF_CSS = """<style>
.bf-card{background:var(--panel);border:1px solid var(--border2);border-left:3px solid var(--accent);padding:.9rem 1.1rem;margin:.3rem 0 1rem 0;}
.bf-tk{font-family:var(--display);font-size:1.6rem;font-weight:900;letter-spacing:.06em;color:var(--text);}
.bf-name{font-family:var(--mono);font-size:.8rem;color:var(--muted);margin-left:.6rem;}
.bf-badges{margin:.5rem 0 .25rem 0;}
.bf-b{display:inline-block;font-family:var(--display);font-size:.5rem;letter-spacing:.14em;padding:.2rem .45rem;border:1px solid var(--border);
 margin:0 .35rem .3rem 0;color:var(--text);text-transform:uppercase;}
.bf-b.hot{border-color:var(--accent);color:var(--accent);} .bf-b.up{border-color:var(--blue);color:var(--blue);}
.bf-b.dn{border-color:var(--red);color:var(--red);}
.bf-meta{font-family:var(--mono);font-size:.72rem;color:var(--muted);line-height:1.6;}
.bf-h{font-family:var(--display);font-size:.52rem;letter-spacing:.16em;color:var(--accent);text-transform:uppercase;margin:.75rem 0 .25rem 0;}
.bf-list{margin:0;padding-left:1.05rem;} .bf-list li{font-family:var(--mono);font-size:.76rem;line-height:1.55;color:var(--text);margin:.15rem 0;}
.bf-list.caution li::marker{color:var(--red);}
.bf-hl{font-family:var(--mono);font-size:.74rem;color:var(--text);line-height:1.5;margin:.25rem 0;}
.bf-hl a{color:var(--blue);text-decoration:none;} .bf-hl small{color:var(--muted);}
.bf-stamp{font-family:var(--mono);font-size:.72rem;color:var(--muted);margin:-.2rem 0 .8rem 0;}
.sf-box{background:var(--panel);border:1px solid var(--border2);padding:.55rem .95rem .3rem .95rem;margin:.2rem 0 .6rem 0;}
.sf-hd{font-family:var(--display);font-size:.52rem;letter-spacing:.16em;color:var(--accent);text-transform:uppercase;margin:.1rem 0 .3rem 0;}
.sf-row{display:grid;grid-template-columns:minmax(0,1fr) 3.4rem minmax(5rem,42%);align-items:center;column-gap:.7rem;
 padding:.42rem 0;border-bottom:1px solid var(--border2);}
.sf-row:last-child{border-bottom:none;}
.sf-subrow{padding:.22rem 0 .22rem 1.1rem;border-bottom:1px dashed var(--border2);}
.sf-subrow .sf-lbl{font-size:.74rem;color:#b9b2a1;} .sf-subrow .sf-n{font-size:.85rem;font-weight:500;}
.sf-subrow .sf-bar{height:.5rem;}
.sf-lbl{font-family:var(--mono);font-size:.82rem;color:var(--text);line-height:1.25;}
.sf-sub{font-family:var(--mono);font-size:.64rem;color:var(--muted);margin-top:.1rem;}
.sf-n{font-family:var(--display);font-size:1rem;font-weight:700;color:var(--text);text-align:right;}
.sf-bar{height:.7rem;border:1px solid rgba(237,232,217,0.35);}
.sf-fill{height:100%;}
.sf-read{font-family:var(--mono);font-size:.78rem;color:var(--text);line-height:1.55;border-left:3px solid var(--accent);
 padding:.35rem .8rem;margin:.1rem 0 .7rem 0;background:var(--panel);}
</style>"""


BRIEF_GUIDE = """
**What this page is.** A one-screen morning brief in the spirit of the *Stocks in Play* newsletter: the state of the
market and how much risk to take, the names gapping on news with real volume, the single best one with its levels, how
your open trades are doing, and what is on the calendar.

**Market condition** combines SPY's trend with breadth across your loaded universe (Stockbee's Market Monitor method):

- *STRONG*: SPY above its 21-day EMA and 50-day, at least 55% of stocks above their 40-day, and 4% breakouts
  outnumbering 4% breakdowns by 1.2x over 10 days. *PULLBACK*: under the 21-day but above the 50-day. *WEAK*: under the
  50-day. *BOUNCING*: under the 50-day but breadth turning up. *CHOPPY*: anything else.
- *Custom T2108* is the share of your universe above its 40-day average (Worden's T2108 uses all US stocks). Under 20 is
  washed out, over 80 is stretched.
- *4% breakouts / breakdowns* count names up or down 4% on volume above the prior day; the 5- and 10-day ratios smooth them.
- *Risk on new positions* follows the condition (Low / Medium / High). The climate chip reading CRISIS or a yen carry
  unwind forces High.

**Stocks in play** are names moving at least 3% (the larger of the opening gap and the change), priced over \\$3 and
trading at least \\$5M a day. Relative volume is *paced*: today's volume against the share of a normal day that has
usually traded by now (about 12% by 10:00 ET, 38% by noon, 70% by 3:00). Pre-market it shows the share of a normal day
already traded, and the volume test waits for the open. The **EP tier** uses the War Room's Episodic Pivot thresholds:
STRONG at +25% on 2x volume, STANDARD at +15% on 1.5x, WATCH at +8% on 1.3x. **Points** (0-10; HIGH at 7+, MED at 4+)
add up the size of the move, the volume, liquidity, and whether the chart agrees: near the 52-week high with RS of 80+
for a gap up; under the 50-day with RS of 20 or less for a gap down.

**Catalysts** come from Massive's news feed (headlines since the prior session, sorted into earnings, FDA, M&A,
offering, analyst and contract news by keywords), short interest (FINRA, twice a month) and the reference profile. A
name with no headline that moves with others in its industry is tagged as sympathy. Earnings times and surprises come
from Benzinga through Massive when your plan includes it; otherwise the Barchart *Next Earnings Date* column gives the
date without the time.

**Levels** are the ones day traders watch: the prior close (where a gap fills), yesterday's high and low, today's range,
the 21-day EMA, the 50- and 200-day, and the 52-week extremes.

**Macro events** are FRED's release calendar for the market-moving reports, with the usual release time and the last
print. FRED carries no consensus forecasts, so there is no "expected" column.

**Limits.** Massive Stocks Starter quotes are 15 minutes delayed and there is no options or futures pre-market read
here. A sector catalyst calendar (FDA PDUFA dates) needs a separate data source.
"""


def after_hours_movers(snap: Dict[str, Dict[str, Any]], tickers: List[str], today: date, min_move: float = 0.03) -> pd.DataFrame:
    """Universe names whose latest minute (after 16:00 ET) is far from the regular-session close."""
    rows = []
    cut = pd.Timestamp(datetime.combine(today, datetime.min.time())) + pd.Timedelta(hours=16)
    for t in tickers:
        s = snap.get(t)
        if not s:
            continue
        mn, day = s.get("min") or {}, s.get("day") or {}
        c, last, ts = _n(day.get("c"), 0.0), _n(mn.get("c"), 0.0), _n(mn.get("t"), 0.0)
        if c <= 0 or last <= 0 or ts <= 0:
            continue
        when = pd.Timestamp(ts, unit="ms", tz="UTC")
        when = when.tz_convert("America/New_York").tz_localize(None) if _ET else when.tz_localize(None) - pd.Timedelta(hours=et_offset_hours(when.tz_localize(None).to_pydatetime()))
        if when < cut:
            continue
        rows.append({"ticker": t, "close": c, "after_hours": last, "ah_move": last / c - 1, "minute": when})
    d = pd.DataFrame(rows)
    return d[d["ah_move"].abs() >= min_move].sort_values("ah_move", key=np.abs, ascending=False) if len(d) else d


def brief_candles(d: pd.DataFrame, live_row: Optional[Dict[str, float]], levels: pd.DataFrame, today: date,
                  n: int = 130) -> Tuple[Any, Any]:
    """Daily candles (blue up, red down) with the 21-day EMA and the 50-day, today's live bar appended, and the
    prior close and 52-week high drawn as reference lines."""
    full = d[["open", "high", "low", "close", "volume"]].dropna(subset=["close"]).copy()
    if live_row:
        full = full[full.index < pd.Timestamp(today)]
        full.loc[pd.Timestamp(today)] = [live_row.get("open") or live_row["prev_close"], live_row.get("high") or live_row["last"],
                                         live_row.get("low") or live_row["last"], live_row["last"], live_row.get("volume") or 0]
    full["ema21"] = full["close"].ewm(span=21, adjust=False).mean()
    full["ma50"] = full["close"].rolling(50).mean()
    x = full.iloc[-n:].copy()
    x.index.name = "date"
    x = x.reset_index()
    x["dir"] = np.where(x["close"] >= x["open"], "up", "down")
    lo, hi = float(x["low"].min()), float(x["high"].max())
    ys = alt.Scale(zero=False, nice=False, domain=[lo * 0.97, hi * 1.03])
    xs = alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", labelAngle=0, grid=False, tickCount=7))
    col = alt.Color("dir:N", scale=alt.Scale(domain=["up", "down"], range=[NC_A, C_RED]), legend=None)
    tip = [alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("open:Q", format=",.2f"), alt.Tooltip("high:Q", format=",.2f"),
           alt.Tooltip("low:Q", format=",.2f"), alt.Tooltip("close:Q", format=",.2f"), alt.Tooltip("volume:Q", format=",.0f"),
           alt.Tooltip("ema21:Q", format=",.2f", title="21-day EMA"), alt.Tooltip("ma50:Q", format=",.2f", title="50-day")]
    wick = alt.Chart(x).mark_rule(strokeWidth=1).encode(x=xs, y=alt.Y("low:Q", scale=ys, title=None,
                                                                         axis=alt.Axis(minExtent=NC_YEXT, maxExtent=NC_YEXT)),
                                                        y2="high:Q", color=col)
    body = alt.Chart(x).mark_bar(size=4).encode(x=xs, y=alt.Y("open:Q", scale=ys), y2="close:Q", color=col, tooltip=tip)
    ma = x.melt("date", ["ema21", "ma50"], "series", "value").dropna()
    lines = alt.Chart(ma).mark_line(strokeWidth=1.5).encode(
        x=xs, y=alt.Y("value:Q", scale=ys), color=alt.Color("series:N", scale=alt.Scale(domain=["ema21", "ma50"],
                                                                                       range=[NC_B, NC_MA200]), legend=None))
    layers = [wick, body, lines]
    keep = levels[levels["level"].isin(["Prior close (gap fill)", "52-week high", "Prior day high"])] if len(levels) else levels
    keep = keep[(keep["price"] >= lo * 0.97) & (keep["price"] <= hi * 1.03)] if len(keep) else keep
    if len(keep):
        layers.append(alt.Chart(keep).mark_rule(color=C_MUTED, strokeDash=[4, 3], strokeWidth=1).encode(
            y=alt.Y("price:Q", scale=ys), tooltip=["level", alt.Tooltip("price:Q", format=",.2f")]))
    price = alt.layer(*layers).resolve_scale(color="independent")
    vol = alt.Chart(x).mark_bar(size=4, opacity=0.6).encode(
        x=xs, y=alt.Y("volume:Q", title=None, axis=alt.Axis(format="~s", minExtent=NC_YEXT, maxExtent=NC_YEXT, tickCount=3)),
        color=col, tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("volume:Q", format=",.0f")])
    return price, vol


def focus_reasons(t: str, r: pd.Series, catalyst: str, head: Optional[Dict[str, Any]], cat: Dict[str, Any], mc: Dict[str, Any],
                  sympathy: str, phase: str, today: date) -> Tuple[List[str], List[str]]:
    why, cau = [], []
    move_kind = "Gapped" if np.isfinite(_n(r.get("gap"), np.nan)) and abs(_n(r.get("gap"))) >= abs(_n(r.get("chg"))) else "Moved"
    vol = (f"on {r['rvol']:.1f}x its {r['vol_base']} volume, paced for the time of day" if np.isfinite(_n(r.get("rvol"), np.nan))
           else f"with {r['pm_share']:.0%} of a normal day's volume already traded pre-market"
           if np.isfinite(_n(r.get("pm_share"), np.nan)) else "")
    tier = f" (EP {r['ep_tier']})" if r.get("ep_tier") else ""
    why.append(f"{move_kind} {r['move']:+.1%}{tier} {vol}".strip())
    if catalyst and head:
        why.append(f"Catalyst ({catalyst.lower()}): {head.get('title', '')[:140]}")
    elif sympathy:
        why.append(f"No headline of its own: moving in sympathy with {sympathy}")
    if r.get("setup"):
        extra = f"; RS {r['rs']:.0f}" if np.isfinite(_n(r.get("rs"), np.nan)) else ""
        why.append(f"Setup: {r['setup'].lower()}{extra}")
    if _n(r.get("dv_m")) >= 20:
        why.append(f"Liquid: about ${r['dv_m']:,.0f}M traded on a normal day")
    sh, ov = cat.get("short") or {}, cat.get("ov") or {}
    si, so = _n(sh.get("short_interest"), np.nan), _n(ov.get("shares_out"), np.nan)
    if np.isfinite(si) and so > 0 and si / so >= 0.10 and _n(r["move"]) > 0:
        why.append(f"Short interest is {si / so:.0%} of shares ({_n(sh.get('days_to_cover')):.1f} days to cover): fuel for a squeeze")
    up = _n(r["move"]) > 0
    ext = _n(r.get("ext50_atr"), np.nan)
    if up and np.isfinite(ext) and ext >= 6:
        cau.append(f"Extended: {ext:.0f} ATRs above the 50-day. Wait for an opening-range break or the first pullback.")
    fh = _n(r.get("from_hi"), np.nan)
    if up and np.isfinite(fh) and -0.04 <= fh < 0:
        cau.append(f"Runs into the 52-week high {abs(fh):.1%} overhead ({r['hi52']:,.2f}).")
    g, c = _n(r.get("gap"), np.nan), _n(r.get("chg"), np.nan)
    if np.isfinite(g) and abs(g) >= 0.04 and np.sign(g) == np.sign(c) and abs(c) < abs(g) / 2 and phase != "pre-market":
        cau.append(f"Fading: gapped {g:+.1%} but is {c:+.1%} now.")
    elif np.isfinite(g) and abs(g) >= 0.04 and np.sign(g) != np.sign(c) and phase != "pre-market":
        cau.append(f"Gap reversed: opened {g:+.1%}, now {c:+.1%}.")
    if catalyst == "Offering":
        cau.append("The catalyst is a share offering: supply overhead.")
    if mc["cond"] in ("WEAK", "BOUNCING"):
        cau.append(f"The tape is {mc['cond']}: episodic pivots fail more often in weak markets. Size down.")
    if phase == "pre-market":
        cau.append("Pre-market: the volume test is not done until the open.")
    if _n(r.get("adr"), 0) > 8:
        cau.append(f"Wide daily range ({r['adr']:.0f}% average): size by the stop, not by conviction.")
    if r["last"] < 10:
        cau.append("Under $10: spreads and slippage are wider.")
    be = r.get("bc_earn")
    if catalyst != "Earnings" and pd.notna(be):
        dd = (pd.Timestamp(be) - pd.Timestamp(today)).days
        if 0 <= dd <= 10:
            cau.append(f"Earnings in {dd} days ({pd.Timestamp(be):%b %d}).")
    return why, cau


SCAN_GUIDE = """
**What the scans count.** Every name in the list with a prior close and a last price, then: *gapped up* (today's open
above yesterday's close), *up since last close* (the last price above yesterday's close) and *moved up since open* (the
last price above today's open), with the same three on the downside. The scans overlap; they are not nested. The idea
comes from @mmonis's "Top scans" panel: when 97 of 108 names gap up but only 31 are above their open, the open was the
high for most of the list.

**The alpha lens.** Three of Kakushadze's *101 Formulaic Alphas* (2016) use the same pieces as the scans and sharpen
them. *#20* ranks the open against yesterday's high, close and low: here it splits the gap-ups into those that opened
above yesterday's high (out of the range) and those still inside it. *#101* is (close - open) / (high - low): instead of
counting names above their open, it says how much of the day's range the move covers, from -1 (opened at the high,
trades at the low) to +1; the panel averages it over the list and over each gap zone. *#42* compares the close with
VWAP: a name above its open but under VWAP made its gain early and has given it back on volume. The paper built these to
rank stocks for the next few days (holding periods of 0.6 to 6.4 days), and #20's negative sign says big gaps over the
prior range tended to fade in WorldQuant's sample; whether that holds on your list is what the ledger's Gap family and
its gap-zone, body and VWAP splits test.

**Gaps holding or fading.** The line under the panels compares the share of gap-ups trading above their open with the
share that closed above their open over the last 60 sessions (your universe, end-of-day bars). A share 15 points or
more below the usual says buyers are selling the open; 15 points above says they are adding to it.

**Percentiles** place each count against the same scan at the last 60 closes. The gap scans are fixed at the open, so
they compare cleanly at any time; the since-close and since-open scans are still moving intraday while the history is
end-of-day, so read those percentiles as rough until the close.

**Timing.** Live counts come from Massive's all-tickers snapshot, 15 minutes delayed on Starter. With refresh on, the
panel re-reads it every 5 minutes during the session and redraws only itself. Before 9:30 ET there is no open: the
gap is the indicated one (the latest pre-market trade against the close) and the since-open scans wait. Without a
Massive key, or with the market closed, the panel reads the last completed session.

**VWAP** comes with Massive's snapshot and daily bars (and the demo data); Yahoo bars carry none, so the VWAP rows
stay empty on that source.

**Whole market** keeps names over \\$3 trading at least \\$5M a day, from the live snapshot only, and has no history
baseline (the history is your universe's).
"""


SCAN_STRIP = ("gap_up", "gap_up_hi", "pos", "up_open", "above_vwap", "held", "held_hi", "held_in", "gap_dn", "neg", "dn_open")


SCAN_STRIP_LABEL = {**SCAN_ROWS, "gap_up_hi": "gapped above yesterday's high", "held": "gap-ups above their open",
                    "held_hi": "  gaps above y-high, above open", "held_in": "  inside gaps, above open"}


SCAN_BODY_STRIP = ("body_all", "body_hi", "body_in")


SCAN_BODY_LABEL = {"body_all": "whole list", "body_hi": "gap-ups above yesterday's high", "body_in": "gap-ups inside the range"}


SCAN_NEEDS_OPEN = {"up_open", "dn_open", "held", "held_hi", "held_in", "body_all", "body_hi", "body_in", "body_gu"}


def scan_now_value(F: Dict[str, Any], k: str) -> float:
    """The live reading for one strip row, or NaN when it isn't defined yet (before the open, no VWAP)."""
    if (k in SCAN_NEEDS_OPEN and not F["has_open"]) or (k in SCAN_VWAP_KEYS and not F.get("has_vwap", False)):
        return np.nan
    v = F[k] if (k.startswith("held") or k.startswith("body")) else F["share"].get(k, np.nan)
    return float(v) if np.isfinite(_n(v, np.nan)) else np.nan


def scan_strip_frames(H: pd.DataFrame, F: Optional[Dict[str, Any]], keys: Tuple[str, ...] = SCAN_STRIP,
                      labels: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Long tables for a strip chart: every past close per row, each row's median, and the reading now."""
    labels = labels or SCAN_STRIP_LABEL
    keys = [k for k in keys if k in H and H[k].notna().any()]
    past = H[keys].copy()
    past.index.name = "date"
    past = past.reset_index().melt("date", keys, "k", "share").dropna(subset=["share"])
    past["scan"] = past["k"].map(labels)
    med = past.groupby("k", sort=False)["share"].median().reset_index()
    med["scan"] = med["k"].map(labels)
    rows = []
    if F is not None and F.get("n"):
        for k in keys:
            v = scan_now_value(F, k)
            if np.isfinite(v):
                side = ("gaps" if k.startswith("held") or k.startswith("body") else "up" if k in SCAN_UP else "down")
                rows.append({"k": k, "scan": labels[k], "share": v, "pct": pct_rank(H[k], v), "side": side})
    return past, med, pd.DataFrame(rows, columns=["k", "scan", "share", "pct", "side"])


def scan_strip_chart(H: pd.DataFrame, F: Optional[Dict[str, Any]], keys: Tuple[str, ...] = SCAN_STRIP,
                     labels: Optional[Dict[str, str]] = None, domain: Tuple[float, float] = (0.0, 1.0),
                     xtitle: str = "share of the list (the 'above open' gap rows: share of those gap-ups)", fmt: str = "%",
                     title: Optional[str] = None):
    """One row per reading: the last closes as ticks, the median as a white tick, now as a dot (a distribution view)."""
    labels = labels or SCAN_STRIP_LABEL
    past, med, now_ = scan_strip_frames(H, F, keys, labels)
    order = [labels[k] for k in keys if k in set(past["k"])]
    tf = ".0%" if fmt == "%" else "+.2f"
    y = alt.Y("scan:N", title=None, sort=order, axis=alt.Axis(labelLimit=280, labelFontSize=11))
    x = alt.X("share:Q", title=xtitle, scale=alt.Scale(domain=list(domain)), axis=alt.Axis(format=fmt if fmt == "%" else "+.1f", grid=True))
    ticks = alt.Chart(past).mark_tick(color=C_MUTED, opacity=0.6, thickness=1.5, size=16).encode(
        x=x, y=y, tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "scan", alt.Tooltip("share:Q", format=tf)])
    mid = alt.Chart(med).mark_tick(color=C_TEXT, thickness=2.5, size=22).encode(
        x="share:Q", y=alt.Y("scan:N", sort=order), tooltip=["scan", alt.Tooltip("share:Q", format=tf, title="median")])
    layers = [ticks, mid]
    if fmt != "%":
        layers.insert(0, alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="v:Q"))
    if len(now_):
        layers.append(alt.Chart(now_).mark_point(filled=True, size=130, opacity=1).encode(
            x="share:Q", y=alt.Y("scan:N", sort=order),
            color=alt.Color("side:N", scale=alt.Scale(domain=["up", "down", "gaps"], range=[C_BLUE, C_RED, C_ACCENT]), legend=None),
            tooltip=["scan", alt.Tooltip("share:Q", format=tf, title="now"), alt.Tooltip("pct:Q", format=".0f", title="percentile")]))
    return alt.layer(*layers).properties(title=title or f"Now (dot) against each of the last {len(H)} closes (ticks)")


def _scan_data(P: Dict[str, pd.DataFrame], phase: str, today: date, key: Optional[str], whole: bool
               ) -> Tuple[pd.DataFrame, str, bool, Optional[datetime]]:
    """The scan table: live from the snapshot when it is newer than the bars, else the last session. Kept in a one-slot
    store (a whole-market table is large and changes every refresh)."""
    snap, snap_t = None, None
    if key and phase in ("pre-market", "intraday", "after the close"):
        snap, _ = brief_snapshot(key)
        snap_t = snap_asof(snap) if snap else None
    bars_today = pd.Timestamp(P["close"].index[-1]) >= pd.Timestamp(today)
    use = snap if (snap and (phase in ("pre-market", "intraday") or (phase == "after the close" and not bars_today))) else None
    vol_frac = session_volume_frac(snap_t) if (snap_t and phase == "intraday") else 1.0
    k = ("scan_D", today.isoformat(), phase, str(P["close"].index[-1]), P["close"].shape,
         int(snap_t.timestamp()) if (snap_t and use) else 0, bool(whole and use))
    store = _brief_store()
    got = store.get("scan_D")
    if got and got[0] == k:
        return got[1]
    D, mode = in_play_table(P, use, vol_frac, bool(whole and use), today, phase == "pre-market", phase == "after the close")
    live = bool(use)
    if live and len(D) < 20:                      # an empty snapshot (a holiday, the small hours): read the last session
        D, mode = in_play_table(P, None)
        live = False
    out = (D, mode, live, snap_t if live else None)
    store["scan_D"] = (k, out)
    return out


def scan_lens_tiles(F: Dict[str, Any], H: Optional[pd.DataFrame]) -> List[str]:
    """Four tiles that read the funnel through the 101 Alphas: the #101 body of the whole list, how the two #20 gap
    zones are holding, and the #42 VWAP share. H is None for the whole market (no baseline of its own)."""
    has_h = H is not None and len(H) >= 20
    med = lambda k: float(H[k].median()) if has_h and k in H and H[k].notna().any() else np.nan
    pr_txt = lambda k, v: (f"{_ordinal(int(round(pct_rank(H[k], v))))} pctl of {len(H)} sessions"
                           if has_h and k in H and np.isfinite(pct_rank(H[k], v)) else "")
    b = F["body_all"]
    tiles = [kpi_html("#101 body, whole list", f"{b:+.2f}" if np.isfinite(_n(b, np.nan)) else "n/a",
                      "; ".join(x for x in ["(last - open) / day's range", pr_txt("body_all", b)] if x),
                      "good" if _n(b, 0) >= 0.2 else "bad" if _n(b, 0) <= -0.2 else "")]
    for zone, lab in (("hi", "#20: gaps above yesterday's high"), ("in", "#20: gaps inside yesterday's range")):
        nz_, held, bz, m_ = F["counts"][f"gap_up_{zone}"], F[f"held_{zone}"], F[f"body_{zone}"], med(f"held_{zone}")
        val = f"{int(round(held * nz_))} of {nz_} holding" if nz_ and np.isfinite(_n(held, np.nan)) else f"{nz_} names"
        sub = "; ".join(x for x in [f"body {bz:+.2f}" if np.isfinite(_n(bz, np.nan)) else "",
                                    f"usually {m_:.0%} close above the open" if np.isfinite(m_) else ""] if x)
        tone = ("" if not (nz_ and np.isfinite(_n(held, np.nan)) and np.isfinite(m_)) else
                "good" if held >= m_ + 0.15 else "bad" if held <= m_ - 0.15 else "")
        tiles.append(kpi_html(lab, val, sub, tone))
    if F.get("has_vwap"):
        sh = F["share"]["above_vwap"]
        tiles.append(kpi_html("#42: above VWAP", f"{sh:.0%}", "; ".join(
            x for x in [f"{F['counts']['above_vwap']:,} of {F['n']:,} names", pr_txt("above_vwap", sh)] if x),
            "good" if sh >= 0.6 else "bad" if sh <= 0.4 else ""))
    else:
        tiles.append(kpi_html("#42: above VWAP", "n/a", "needs VWAP: Massive or demo bars (Yahoo has none)"))
    return tiles


def _scan_panel(P: Dict[str, pd.DataFrame], info: pd.DataFrame, phase: str, today: date, key: Optional[str],
                scope: str, auto: bool) -> None:
    whole = scope == "market"
    D, mode, live, snap_t = _scan_data(P, phase, today, key, whole)
    D = D.copy()
    if whole and not live:
        note("Whole market needs the live Massive snapshot during the session; showing your universe.")
        whole = False
    if whole:
        D = D[(D["prev_close"] >= BRIEF_MIN_PX) & (D["dv_m"].fillna(0) >= BRIEF_MIN_DV)]
    for c_ in ("name", "industry", "theme"):
        D[c_] = info[c_].reindex(D.index).fillna("").astype(str) if c_ in info else ""
    premarket = live and phase == "pre-market"
    F = scan_funnel(D, premarket)
    asof = pd.Timestamp(today) if live else pd.Timestamp(P["close"].index[-1])
    H = memo(("scan_hist", str(P["close"].index[-1]), P["close"].shape, str(asof.date()), "vwap" in P),
             lambda: scan_funnel_history(P, before=asof))
    Hs = None if whole else H
    if live:
        stamp = (f"{phase} · Massive snapshot as of {snap_t:%H:%M} ET, 15 minutes delayed"
                 + (f" · redraws every {SCAN_REFRESH_S // 60} minutes" if auto else " · press Refresh above for a new snapshot")
                 if snap_t else f"{phase} · Massive snapshot")
    else:
        why_ = "no Massive key" if not key else ("market closed" if phase == "closed" else "no live snapshot")
        stamp = f"session of {asof:%a %b %d} ({why_}) · open, close and prior close from daily bars"
    md(f"<div class='bf-stamp'>{_esc(stamp)}</div>")
    lab = "whole market (liquid)" if whole else "your universe"
    up_html = scan_funnel_html(F, SCAN_UP, C_BLUE, "Up scans", lab, Hs)
    dn_html = scan_funnel_html(F, SCAN_DN, C_RED, "Down scans", lab, Hs)
    read_html = f"<div class='sf-read'>{_esc(scan_read(F, H))}</div>"
    cc = st.columns(2)
    cc[0].markdown(up_html, unsafe_allow_html=True)
    cc[1].markdown(dn_html, unsafe_allow_html=True)
    md(read_html)
    if F["has_open"]:
        md("<div class='bf-h'>Alpha lens (Kakushadze 2016, 101 Formulaic Alphas)</div>")
        kpi_row(scan_lens_tiles(F, Hs))

    # names in one scan
    N_ = st.column_config.NumberColumn
    opts = ["up_open", "gap_up_hi", "gap_up_in", "gap_up", "pos", "above_vwap",
            "dn_open", "gap_dn_lo", "gap_dn_in", "gap_dn", "neg", "below_vwap"]
    cs = st.columns([1.6, 3])
    pick = cs[0].selectbox("Names in a scan", opts, key="sc_pick",
                           format_func=lambda k_: f"{SCAN_PICK_LABEL[k_]} ({F['counts'][k_]:,})")
    m = F["sets"][pick]
    T = D.loc[m[m].index].copy()
    if len(T):
        o_ = T["open"].where(T["open"] > 0)
        T["since_open"] = T["last"] / o_ - 1
        T["gap"] = o_ / T["prev_close"] - 1
        T["vs_yhigh"] = o_ / T["prev_high"].where(T["prev_high"] > 0) - 1 if "prev_high" in T else np.nan
        T["chg"] = T["last"] / T["prev_close"] - 1
        T["body"] = F["body"].reindex(T.index)
        T["vs_vwap"] = T["last"] / T["vwap"].where(T["vwap"] > 0) - 1 if "vwap" in T else np.nan
        sort_col = ("since_open" if pick in SCAN_OPEN_KEYS else "vs_vwap" if pick in SCAN_VWAP_KEYS else
                    "gap" if pick.startswith("gap") else "chg")
        if premarket and sort_col == "gap":
            sort_col = "chg"
        T = T.sort_values(sort_col, ascending=pick in SCAN_DN, na_position="last").head(60)
        cols = [c_ for c_ in ("name", "theme", "last", "gap", "vs_yhigh", "chg", "since_open", "body", "vs_vwap", "rvol",
                              "pm_share", "dv_m") if c_ in T]
        cols = [c_ for c_ in cols if c_ not in ("name", "theme") or T[c_].astype(bool).any()]
        cols = [c_ for c_ in cols if c_ in ("name", "theme", "last", "chg", "dv_m") or T[c_].notna().any()]
        tab = T[cols].reset_index().rename(columns={"index": "ticker"})
        tab = tab.rename(columns={tab.columns[0]: "ticker"})
        show_df(tab, height=min(420, 40 + 35 * len(tab)), column_config={
            "last": N_(format="%.2f"), "gap": N_(format="percent"), "vs_yhigh": N_("open vs y-high (#20)", format="percent"),
            "chg": N_("since close", format="percent"), "since_open": N_("since open", format="percent"),
            "body": N_("body (#101)", format="%+.2f"), "vs_vwap": N_("vs VWAP (#42)", format="percent"),
            "rvol": N_("rel vol (paced)", format="%.1fx"), "pm_share": N_("pre-mkt vol", format="percent"),
            "dv_m": N_("$M / day", format="%.0f")})
        if F["counts"][pick] > len(tab):
            by_ = {"since_open": "the move since the open", "gap": "the gap", "chg": "the move since the close",
                   "vs_vwap": "the distance from VWAP"}[sort_col]
            note(f"Showing the {len(tab)} largest of {F['counts'][pick]:,}, sorted by {by_}.")
    else:
        note("No names in this scan right now.")

    with st.expander(f"Context: the scans over the last {SCAN_HIST_N} sessions, and by theme"):
        if len(H) >= 5:
            Fc = None if whole else F
            show_chart(_alt(scan_strip_chart(H, Fc), 26 * len(SCAN_STRIP) + 70))
            show_chart(_alt(scan_strip_chart(H, Fc, SCAN_BODY_STRIP, SCAN_BODY_LABEL, (-1.0, 1.0),
                                             "alpha #101: (close - open) / (high - low), averaged over the names", "+",
                                             "Intraday body (#101): now against each of the last closes"), 230))
            note("Each tick is one of the last closes for your universe; the white tick is the median and the dot is now. "
                 "Intraday, the since-close, since-open, VWAP and body dots are still moving while the ticks are full "
                 "sessions; the gap rows are fixed at the open and compare cleanly any time."
                 + (" Whole market has no history of its own, so no dots." if whole else ""))
        TH = scan_by_theme(D, F["sets"])
        if len(TH):
            md("<div class='bf-h'>By theme (three or more names)</div>")
            TH = TH.assign(**{k_: TH[k_] * 100 for k_ in ("gap_up", "pos", "up_open", "med_chg")})
            show_df(TH, height=min(420, 40 + 35 * len(TH)), column_config={
                "names": N_(format="%d"), "gap_up": N_("gapped up", format="%.0f%%"), "pos": N_("up since close", format="%.0f%%"),
                "up_open": N_("up since open", format="%.0f%%"), "med_chg": N_("median move", format="%+.2f%%")})
    with st.expander("How the scans work"):
        st.markdown(SCAN_GUIDE)


def brief_scans(P: Dict[str, pd.DataFrame], uni: pd.DataFrame, phase: str, today: date, key: Optional[str]) -> None:
    """The Top scans panel. With refresh on during the session it runs as a fragment that redraws itself every
    SCAN_REFRESH_S seconds without rerunning the rest of the app."""
    sec("Top scans: how your list is trading since the close and since the open")
    live_ok = bool(key) and phase in ("pre-market", "intraday")
    c = st.columns([1.7, 1.5, 2.5])
    scope = c[0].radio("List", ["universe", "market"], horizontal=True, key="sc_scope",
                       format_func={"universe": "Your universe", "market": "Whole market (liquid)"}.get,
                       help="Whole market reads every US stock in the live snapshot over \\$3 trading \\$5M a day.")
    auto = c[1].toggle(f"Redraw every {SCAN_REFRESH_S // 60} minutes", value=live_ok, key="sc_auto", disabled=not live_ok,
                       help="During the session, re-reads the Massive snapshot (15 minutes delayed on Starter) and redraws "
                            "only this panel.")
    info = uni.set_index("ticker") if "ticker" in uni else pd.DataFrame()

    def body() -> None:
        try:
            _scan_panel(P, info, phase, today, key, scope, bool(auto and live_ok))
        except Exception as e:
            warnbox(f"Top scans failed: {type(e).__name__}: {e}")

    if auto and live_ok:
        st.fragment(run_every=SCAN_REFRESH_S)(body)()
    else:
        body()


# ═══════════════════════════════════════════════════════════════════════════
#  MARTIN LUK'S SCANNERS (Brief > Pre-market scanner). Luk, a US Investing Championship winner, runs three TradingView
#  screeners every morning: Premarket (gap-ups on heavy volume before the open, his episodic-pivot list), Leader (the
#  month's strongest liquid names) and Potent (the prior session's strongest, for rotation and themes). Settings as
#  captured from his 28 Oct 2026 stream by martinluk.com (an unofficial fan site). The same filters here, on the whole
#  US market (Massive's all-tickers snapshot and grouped daily bars) or your list.
# ═══════════════════════════════════════════════════════════════════════════

LK_KIND = {"premarket": "Premarket", "leader": "Leader", "potent": "Potent", "fade": "Fade (shorts)"}


LK_FETCH = 8             # names whose headlines are looked up


def lk_render_fade(uni: pd.DataFrame, P: Dict[str, pd.DataFrame], Lv: Optional[pd.DataFrame], mode: str,
                   prm: Dict[str, float], n_show: int, bench_bars: Dict[str, pd.DataFrame], today: date, whole: bool,
                   key: Optional[str], src: str, snap_t) -> None:
    spy = (bench_bars or {}).get("SPY")
    rows, info = lk_fade(P, spy["close"] if spy is not None else None, today,
                         Lv if mode in ("pre-market", "session") else None)
    if len(rows):
        rows = rows[(rows["avg_vol10"] >= prm["avgvol"] * 1e3) & (rows["pxvol"] >= prm["pxvol"] * 1e6)]
    n_check = min(len(rows), max(LK_CAP_LOOKUPS, n_show + 10))
    if len(rows):
        rows = lk_apply_caps(rows, lk_caps(list(rows.index[:n_check]), uni, src, key), prm["mcap"], n_check).head(n_show)
    when = (f"live, snapshot as of {snap_t:%H:%M} ET" if (snap_t and mode in ("pre-market", "session")) else
            "demo pre-market" if (src == "demo" and mode == "pre-market") else "no live prices")
    md(f"<div class='bf-stamp'>{_esc(f'{today:%A, %B %d, %Y} · Fade (shorts) · setups as of the last close; {when}')}</div>")
    pb = info.get("pullback")
    rej = rows[rows["status"] == "REJECTED"] if len(rows) else rows      # fresh: the trigger hasn't been hit yet
    kpi_row([kpi_html("Market pulling back", "YES" if pb else ("NO" if pb is not None else "n/a"),
                      (f"SPY {info['vs21']:+.1%} vs its 21-day EMA, {info['off20']:+.1%} off its 20-day high"
                       if info else "no SPY bars"), "warn" if pb else ""),
             kpi_html("Rejected at the EMAs", len(rej), "weak bounce turned back at converging falling EMAs",
                      "bad" if len(rej) and pb else ""),
             kpi_html("Testing the EMAs", int((rows["status"] == "TESTING").sum()) if len(rows) else 0,
                      "the bounce is at the 21-day EMA now"),
             kpi_html("Tightest", rows.index[0] if len(rows) else "none",
                      f"EMAs {rows['spread_atr'].iloc[0]:.2f} ATR apart" if len(rows) else "", "info")])
    if not pb and pb is not None:
        note("The market isn't pulling back (SPY over its 21-day EMA and within 3% of its 20-day high). Luk takes these "
             "shorts during pullbacks; outside one they're the 'any market' version, which Options > Bear spreads scores "
             "separately so you can see the difference.")
    if not len(rows):
        note("No weak bounce is at or rejected from converging EMAs among the names passing the volume filters.")
        return
    info_u = uni.set_index("ticker") if (uni is not None and "ticker" in uni) else pd.DataFrame()
    show = rows.copy()
    show["industry"] = [str(info_u.at[t, "industry"]) if (t in info_u.index and "industry" in info_u) else show.at[t, "ind_ref"]
                        for t in show.index]
    show["on_list"] = show.index.isin(info_u.index)
    show["mcap_b"] = show["mcap"] / 1e9
    show["pxvol_m"] = show["pxvol"] / 1e6
    show = show.reset_index().rename(columns={"index": "ticker"})
    # War Room hub reads Fade tops without re-running the scanner
    luk_rows = []
    for _, rr in show.head(25).iterrows():
        luk_rows.append({"ticker": str(rr.get("ticker") or ""), "move": _n(rr.get("bounce_atr"), np.nan),
                         "ep_gap": str(rr.get("status") or ""), "on_list": bool(rr.get("on_list", False)),
                         "status": str(rr.get("status") or ""), "last": _n(rr.get("last", rr.get("close")), np.nan),
                         "kind": "fade", "trigger": _n(rr.get("trigger"), np.nan), "stop": _n(rr.get("stop"), np.nan),
                         "risk": _n(rr.get("risk"), np.nan)})
    st.session_state["wr_luk_top"] = {"asof": str(today), "kind": "fade", "mode": mode, "rows": luk_rows,
                                     "saved": time.time()}
    P_ = st.column_config.NumberColumn
    cols = [c_ for c_ in ("ticker", "status", "signal_day", "close", "last", "triggered", "trigger", "stop", "risk", "in_range", "vs21",
                          "vs50", "spread_atr", "bounce_atr", "bounce_vol", "adr20", "pxvol_m", "mcap_b", "industry",
                          "on_list") if c_ in show]
    show_df(show[cols], height=min(640, 40 + 35 * len(show)), column_config={
        "signal_day": st.column_config.DateColumn("signal day"), "close": P_(format="%.2f"), "last": P_("last", format="%.2f"),
        "triggered": st.column_config.CheckboxColumn("under the trigger"),
        "trigger": P_("trigger (day's low)", format="%.2f"), "stop": P_("stop (day's high)", format="%.2f"),
        "risk": P_("risk", format="percent"), "in_range": st.column_config.CheckboxColumn("stop within 5%"),
        "vs21": P_("vs 21 EMA", format="percent", help="Today's close"), "vs50": P_("vs 50 EMA", format="percent", help="Today's close"),
        "spread_atr": P_("21/50 EMA gap (ATR)", format="%.2f", help="How far apart the 21 and 50-day EMAs are, in ATRs: "
                         "the tighter, the likelier the rejection holds. On the rejection day (today for names testing)."),
        "bounce_atr": P_("bounce (ATRs off the low close)", format="%.1f"),
        "bounce_vol": P_("bounce volume / 50-day avg", format="percent"), "adr20": P_("ADR% 20d", format="%.1f"),
        "pxvol_m": P_("price x vol ($M)", format="%.0f"), "mcap_b": P_("mkt cap ($B)", format="%.2f"),
        "on_list": st.column_config.CheckboxColumn("on your list"), "industry": st.column_config.TextColumn("industry")})
    note("Luk's fade of the weak bounce: names already weak on the higher timeframe (under a falling 50-day EMA, the 21 "
         "under it and falling), bouncing on light volume into 21 and 50-day EMAs that have converged, and turned back. "
         "Short a break of the rejection day's low with the stop at its high; his stops run 1.5-5%, so a wide 'risk' "
         "here is one to skip. He refines the entry on hourly and 5-minute bars (the prior hourly bar's low, a VWAP "
         "retest). Options > Bear spreads scores the setup in R and as bear put and call spreads, with and without the "
         "market pullback, so the record sits next to today's list.")


def render_luk(cfg, uni: pd.DataFrame, ab, bars: Dict[str, pd.DataFrame], bench_bars: Dict[str, pd.DataFrame]) -> None:
    today, phase = et_today(), brief_phase()
    src = cfg["source"]
    key = cfg["key"] if src == "massive" else None
    sec("Martin Luk's scanners: Premarket, Leader, Potent, Fade")
    c = st.columns([1.9, 1.2, 1.3, 0.8])
    kind = c[0].radio("Scanner", list(LK_KIND), format_func=LK_KIND.get, horizontal=True, key="lkx_kind")
    whole = c[1].toggle("Whole US market", value=src == "massive", key="lkx_whole",
                        help="Every US common stock and ADR (Massive's grouped daily bars and all-tickers snapshot), as his "
                             "TradingView screener scans. Off: your universe file only.")
    asc = c[2].toggle("Weakest first (shorts)", value=False, key="lkx_asc", disabled=kind in ("leader", "fade"),
                      help="Sort the other way: the biggest gaps down (Premarket) or the weakest closes (Potent).")
    refresh = c[3].button("Refresh", key="lkx_refresh", help="A fresh snapshot (otherwise reused for 5 minutes).")
    with st.popover("Filters (Luk's settings)"):
        prm = {"mcap": st.number_input("Market cap over ($M)", 0.0, 1e6, LK_DEFAULTS["mcap"], 50.0, key="lkx_mcap"),
               "avgvol": st.number_input("Average volume, 10 days, over (thousand shares)", 0.0, 1e6, LK_DEFAULTS["avgvol"],
                                         100.0, key="lkx_avgvol"),
               "pxvol": st.number_input("Price x volume over ($M)", 0.0, 1e5, LK_DEFAULTS["pxvol"], 10.0, key="lkx_pxvol",
                                        help="The last session's close x its volume. He has said he may raise this to $100M."),
               "vol1w": st.number_input("Volatility, 1 week, over (%)", 0.0, 50.0, LK_DEFAULTS["vol1w"], 0.5, key="lkx_vol1w",
                                        help="Read here as the average daily high-low range of the last five sessions, in "
                                             "% of the low. TradingView's exact formula isn't public in what I could reach."),
               "pxvol1w": st.number_input("Leader: price x volume, 1 week, over ($M)", 0.0, 1e6, LK_DEFAULTS["pxvol1w"], 50.0,
                                          key="lkx_pxvol1w"),
               "band": st.number_input("Potent: change from the open outside ± (%)", 0.0, 10.0, LK_DEFAULTS["band"], 0.25,
                                       key="lkx_band")}
        n_show = int(st.number_input("Rows", 10, 200, 40, 10, key="lkx_rows"))
        auto = st.checkbox(f"Look up headlines for the top {LK_FETCH}", True, key="lkx_auto")
    # the panel
    if whole and src == "massive" and key:
        prog = st.progress(0.0, text="Grouped daily bars (cached after the first run)")
        P = memo(("lk_whole", last_completed_session().isoformat()), lambda: lk_whole_panel(key, prog), capacity=4)
        prog.empty()
        if P is None:
            warnbox("The whole-market panel didn't load (grouped daily bars); scanning your list instead.")
    elif whole and src == "demo":
        P = memo(("lk_demo_whole",), lambda: lg_demo_market(bars)["P"], capacity=2)
    else:
        P = None
    if P is None:
        P = ab["P"] if ab is not None else (panel_from_bars(bars) if len(bars) >= 10 else None)
        whole = False
    if P is None or not len(P["close"].columns):
        warnbox("No bars loaded: check the data source in the sidebar.")
        return
    if "open" not in P:
        P = {**P, "open": P["close"]}
    # live data
    snap, snap_err, snap_t, mode = None, None, None, "last session"
    if src == "demo":
        snap = memo(("lk_demo_snap", today.isoformat(), id(P["close"])), lambda: lk_demo_snapshot(P, today), capacity=4)
        mode = "pre-market"
    elif key and phase in ("pre-market", "intraday", "after the close"):
        snap, snap_err = brief_snapshot(key, force=refresh)
        snap_t = snap_asof(snap) if snap else None
    Lv = lk_live(snap, today) if snap else None
    if src != "demo" and Lv is not None and len(Lv):
        if phase == "pre-market" and int(Lv["fresh"].sum()) >= LK_MIN_FRESH:
            mode = "pre-market"
        elif phase in ("intraday", "after the close") and Lv["open_live"].notna().sum() >= LK_MIN_FRESH:
            mode = "session"
    if kind == "fade":
        lk_render_fade(uni, P, Lv, mode, prm, n_show, bench_bars, today, whole, key, src, snap_t)
        with st.expander("How the scanners work, and the sources"):
            st.markdown(LK_GUIDE)
        return
    if mode == "last session" and kind == "premarket":
        F = lk_features(P, today, live=False, drop_last=True)
        Cl, Ol = P["close"], P["open"]
        if len(F):
            F["next_open"] = Ol.iloc[-1].reindex(F.index)
            F["next_close"] = Cl.iloc[-1].reindex(F.index)
            F["next_date"] = Cl.index[-1]
    else:
        F = lk_features(P, today, live=mode != "last session")
    rows, funnel = lk_scan(F, Lv, kind, prm, mode, ascending=bool(asc) and kind != "leader")
    n_check = min(len(rows), max(LK_CAP_LOOKUPS, n_show + 10))
    caps = lk_caps(list(rows.index[:n_check]), uni, src, key)
    capped = lk_apply_caps(rows, caps, prm["mcap"], n_check)
    show = capped.head(n_show)
    funnel = funnel + [(f"market cap over ${prm['mcap']:,.0f}M (checked on the top {n_check}: "
                        f"{n_check - len(capped)} under it, {int(capped['mcap'].isna().sum())} unknown and kept)",
                        len(rows) - (n_check - len(capped)))]
    info = uni.set_index("ticker") if (uni is not None and "ticker" in uni) else pd.DataFrame()
    show = show.copy()
    show["industry"] = [str(info.at[t, "industry"]) if (t in info.index and "industry" in info) else show.at[t, "ind_ref"]
                        for t in show.index]
    show["on_list"] = show.index.isin(info.index)
    # stamp
    if mode == "pre-market":
        when = ("demo pre-market (synthetic gaps on the demo panel)" if src == "demo" else
                f"live pre-market, Massive snapshot as of {snap_t:%H:%M} ET (15-minute delayed on Starter)" if snap_t
                else "live pre-market")
    elif mode == "session":
        when = (f"{phase}: the gap at the open stands in for the pre-market's final change; snapshot as of "
                f"{snap_t:%H:%M} ET" if snap_t else phase)
    else:
        nd = F["next_date"].iloc[0] if len(F) and "next_date" in F else None
        why_ = ("no Massive key" if not key else snap_err or ("the market is closed" if phase == "closed" else
                "the snapshot had no pre-market prints yet (before 4:00 ET or a holiday)"))
        when = (f"the open of {pd.Timestamp(nd):%a %b %d}, as the scanner saw it that morning ({why_})" if nd is not None
                else why_)
    md(f"<div class='bf-stamp'>{_esc(f'{today:%A, %B %d, %Y} · {LK_KIND[kind]} · ' + when)}</div>")
    P_ = st.column_config.NumberColumn
    if kind == "premarket":
        up = rows["move"] if len(rows) else pd.Series(dtype=float)
        lab_mv = {"pre-market": "pre-mkt chg", "session": "gap at the open"}.get(mode, "open gap")
        k_ = [kpi_html("Passing the filters", f"{len(rows):,}", f"of {funnel[0][1]:,} {'US stocks' if whole else 'names on your list'}"),
              kpi_html("Up 3%+", int((up >= 0.03).sum()), f"{lab_mv}; {int((up >= 0.08).sum())} at 8%+ (EP gap)", "good" if (up >= 0.08).any() else ""),
              kpi_html("Down 3%+", int((up <= -0.03).sum()), f"{int((up <= -0.08).sum())} at -8% or worse", "bad" if (up <= -0.08).any() else ""),
              kpi_html("Top of the list", show.index[0] if len(show) else "none",
                       f"{show['move'].iloc[0]:+.1%}" if len(show) else "nothing passed", "info")]
        kpi_row(k_)
    elif kind == "leader":
        n_now = int((rows["perf_1m"] >= 0.20).sum()) if len(rows) else 0
        n_then = int((rows["perf_1m_wk_ago"] >= 0.20).sum()) if len(rows) else 0
        kpi_row([kpi_html("Passing the filters", f"{len(rows):,}", f"of {funnel[0][1]:,}; sorted by the month's performance"),
                 kpi_html("Up 20%+ in a month", n_now, f"of those; {n_then} a week ago: leaders {'expanding' if n_now > n_then else 'contracting' if n_now < n_then else 'flat'}",
                          "good" if n_now > n_then else "bad" if n_now < n_then else ""),
                 kpi_html("Median month", f"{rows['perf_1m'].median():+.1%}" if len(rows) else "n/a", "of the names passing"),
                 kpi_html("Top of the list", show.index[0] if len(show) else "none",
                          f"{show['perf_1m'].iloc[0]:+.1%} in a month" if len(show) else "", "info")])
    else:
        kpi_row([kpi_html("Passing the filters", f"{len(rows):,}", f"of {funnel[0][1]:,}; sorted by the day's change"),
                 kpi_html("Up 3%+", int((rows["chg"] >= 0.03).sum()) if len(rows) else 0, "strong closes over a rising trend"),
                 kpi_html("Session", f"{pd.Timestamp(F['asof'].iloc[0]):%a %b %d}" if (len(F) and mode != "session") else "today, live",
                          "the prior session's strongest, before the open" if mode != "session" else "live from the snapshot"),
                 kpi_html("Top of the list", show.index[0] if len(show) else "none",
                          f"{show['chg'].iloc[0]:+.1%}" if len(show) else "", "info")])
    if not len(show):
        note("Nothing passed every filter. Loosen one in the Filters popover, or check the funnel below.")
    else:
        # headlines and earnings for the top names
        if kind == "premarket" and auto:
            look = list(show.index[:LK_FETCH])
            cats: Dict[str, Dict[str, Any]] = {}
            since = (pd.Timestamp(today) - pd.offsets.BDay(1)).date() - timedelta(days=1)
            if src == "demo":
                cats = demo_catalysts(look)
            elif key:
                cats = memo(("br_cat", today.isoformat(), tuple(look), int(time.time() // 1800)),
                            lambda: lookup_catalysts(look, key, since))
            E = pd.DataFrame()
            try:
                if src == "demo":
                    E = demo_brief_extras(list(show.index), today)["earn"]
                elif key:
                    E = memo(("br_earn", today.isoformat()), lambda: earnings_calendar(
                        key, (pd.Timestamp(today) - pd.offsets.BDay(1)).date(), today + timedelta(days=8)))
            except Exception:
                E = pd.DataFrame()
            rep = set(split_earnings(E, today)["reported"]["ticker"]) if (E is not None and len(E)) else set()
            kinds_, heads_ = {}, {}
            for t in show.index:
                hl = (cats.get(t) or {}).get("headlines") or []
                k2, h2 = pick_catalyst(hl, earned=t in rep) if (hl or t in rep) else ("", None)
                kinds_[t], heads_[t] = k2, (h2 or {}).get("title", "")
            show["catalyst"] = pd.Series(kinds_).reindex(show.index).fillna("")
            show["headline"] = pd.Series(heads_).reindex(show.index).fillna("")
            show["reported"] = show.index.isin(rep)
        show["mcap_b"] = show["mcap"] / 1e9
        show["pxvol_m"] = show["pxvol"] / 1e6
        show["pxvol_1w_m"] = show["pxvol_1w"] / 1e6
        show["avg_vol10_k"] = show["avg_vol10"] / 1e3
        show = show.reset_index().rename(columns={"index": "ticker"})
        common = {"ticker": st.column_config.TextColumn("ticker"), "mcap_b": P_("mkt cap ($B)", format="%.2f"),
                  "adr20": P_("ADR% 20d", format="%.1f"), "vol_1w": P_("vol 1W %", format="%.1f"),
                  "pxvol_m": P_("price x vol ($M)", format="%.0f"), "pxvol_1w_m": P_("price x vol 1W ($M)", format="%.0f"),
                  "avg_vol10_k": P_("avg vol 10D (K)", format="%.0f"), "ext21": P_("vs 21 EMA", format="percent"),
                  "ext50": P_("vs 50 EMA", format="percent"), "ema_conv": P_("9/21/50 EMA spread %", format="%.1f",
                  help="How far apart the 9, 21 and 50-day EMAs are, in % of price: small = converged, his pre-breakout tell."),
                  "hi52": P_("off 52W high", format="percent"), "on_list": st.column_config.CheckboxColumn("on your list"),
                  "industry": st.column_config.TextColumn("industry"), "cap_src": st.column_config.TextColumn("cap from")}
        if kind == "premarket":
            show["ep_gap"] = lk_ep_gap(show["move"]).to_numpy()
            cols = ["ticker", "move", "last" if "last" in show else "next_open", "pm_share", "vol_today", "ep_gap", "catalyst",
                    "headline", "reported", "adr20", "vol_1w", "pxvol_m", "avg_vol10_k", "mcap_b", "ext21", "ext50", "ema_conv",
                    "hi52", "industry", "on_list", "cap_src"]
            if mode == "session":
                cols.insert(2, "chg_now")
            if mode == "last session":
                show["day_after"] = show["next_close"] / show["next_open"] - 1
                cols.insert(2, "day_after")
            cfg_ = {**common, "move": P_(lab_mv, format="percent"), "last": P_("last", format="%.2f"),
                    "next_open": P_("open", format="%.2f"), "chg_now": P_("change now", format="percent"),
                    "day_after": P_("open to close that day", format="percent"),
                    "pm_share": P_("pre-mkt vol / 10D avg", format="percent"), "vol_today": P_("volume so far", format="%.0f"),
                    "ep_gap": st.column_config.TextColumn("EP gap tier", help="War Room tiers by the gap: WATCH 8%+, STANDARD "
                                                          "15%+, STRONG 25%+. The volume test (1.3x / 1.5x / 2x) waits for the session."),
                    "catalyst": st.column_config.TextColumn("catalyst"), "headline": st.column_config.TextColumn("headline", width="large"),
                    "reported": st.column_config.CheckboxColumn("reported earnings")}
        elif kind == "leader":
            cols = ["ticker", "perf_1m", "perf_1w", "pxvol_1w_m", "avg_vol10_k", "adr20", "vol_1w", "ext21", "ext50", "ema_conv",
                    "hi52", "mcap_b", "industry", "on_list", "cap_src"]
            cfg_ = {**common, "perf_1m": P_("perf 1M", format="percent"), "perf_1w": P_("perf 1W", format="percent")}
        else:
            cols = ["ticker", "chg", "chg_open", "ext21", "ext50", "ema_conv", "vol_1w", "adr20", "pxvol_m", "hi52", "mcap_b",
                    "industry", "on_list", "cap_src"]
            cfg_ = {**common, "chg": P_("chg", format="percent"), "chg_open": P_("chg from open", format="percent")}
        cols = [c_ for c_ in cols if c_ in show]
        # War Room hub reads Premarket tops without re-running the scanner
        if kind == "premarket" and len(show):
            luk_rows = []
            for _, rr in show.head(25).iterrows():
                luk_rows.append({"ticker": str(rr.get("ticker") or rr.name), "move": _n(rr.get("move"), np.nan),
                                 "ep_gap": str(rr.get("ep_gap") or ""), "on_list": bool(rr.get("on_list", False)),
                                 "status": str(rr.get("status") or ""), "last": _n(rr.get("last", rr.get("next_open")), np.nan),
                                 "kind": "premarket"})
            st.session_state["wr_luk_top"] = {"asof": str(today), "kind": kind, "mode": mode, "rows": luk_rows,
                                             "saved": time.time()}
        show_df(show[cols], height=min(720, 40 + 35 * len(show)), column_config=cfg_)
        if kind == "potent" and show["industry"].astype(str).str.len().gt(0).any():
            ind = show[show["industry"].astype(str) != ""].groupby("industry").agg(names=("ticker", "count"),
                                                                                 avg_chg=("chg", "mean")).sort_values(
                ["names", "avg_chg"], ascending=False).head(10).reset_index()
            st.caption("Where the strength is (his rotation read): industries with the most Potent names")
            show_df(ind, height=40 + 35 * len(ind), column_config={"avg_chg": P_("average change", format="percent")})
    with st.expander("The funnel: names left after each filter"):
        show_df(pd.DataFrame(funnel, columns=["filter", "names left"]))
    note({"premarket": "Luk's Premarket screener finds the gap-ups on heavy volume before the open: his list for "
                       "episodic pivots, where he buys a break of the opening range high and puts the stop at the day's "
                       "low or the low of the 5-minute entry candle. Sorted by the change from the prior close (his "
                       "'Pre-mkt chg %' column, not the separate gap column). The market cap floor is checked on the top "
                       "rows only. 'Volume so far' is the snapshot's running total, pre-market included.",
          "leader": "The Leader screener: liquid names sorted by the month's performance, the stocks he wants to own. "
                    "He judges the market by whether his leaders expand or contract; the KPI counts how many passing "
                    "names are up 20%+ over a month now against a week ago.",
          "potent": "The Potent screener: the prior session's strongest names in a rising trend (over the 50-day EMA, "
                    "at or over the 21-day), moving clearly off the open, for spotting rotation into a theme. His "
                    "screener also limits industries (the list wasn't visible in the stream), so this one doesn't."}[kind])
    with st.expander("How the scanners work, and the sources"):
        st.markdown(LK_GUIDE)


LK_GUIDE = """
**Who.** Martin Luk is a US Investing Championship winner who trades fast-moving leaders and episodic pivots,
interviewed on the TraderLion podcast. He runs three TradingView screeners each morning, then reads the charts
himself: "The screeners narrow down my universe and give me potential candidates."

**The settings** (US market, as captured from his 28 Oct 2026 stream on martinluk.com, an unofficial fan site;
he says they change a little over time):

| Screener | Filters | Sort |
|---|---|---|
| Premarket | market cap > $100M; average volume 10D > 500K; price x volume > $50M; volatility 1W > 3.5% | pre-market change %, highest first |
| Leader | market cap > $100M; average volume 10D > 500K; price x volume 1W > $300M | performance 1M, highest first |
| Potent | price > 50-day EMA; price >= 21-day EMA; market cap > $100M; volatility 1W > 3.5%; price x volume > $50M; selected industries; change from the open outside ±0.5% | change %, highest first |

**Fade (his shorts).** Luk doesn't short a stock because it looks extended. He shorts weak technical bounces during
market pullbacks, when the price is rejected at converging EMAs (TraderLion, Nov 2026: "Fade the weak bounce"). From a
study of his shorts: names already weak on the higher timeframe, rejected at declining 21 and 50-day EMAs (the
tighter the EMAs, the higher the rejection rate), entered on a break of the prior hourly bar's low or a VWAP retest,
stopped at the day's high (1.5-5%), 0.5% risk, a partial at 3R and at support, out on an hourly close over the 50-day
EMA. The Fade screen applies the daily version (the same rules the bear-spread ledger scores): under a falling
50-day EMA with the 21 under it and falling; the 21 and 50 within one ATR; a bounce (a close in the last three
sessions at least one ATR over the lowest close of the ten before) on lighter-than-usual volume; the day trading to
within 1% of the 21-day EMA and closing back under it, red, in the bottom half of its range. The market condition:
SPY under its 21-day EMA or 3%+ off its 20-day high.

**How he uses them.** Premarket finds the gap-ups on heavy volume before the open, for episodic pivots. Leader is
where the month's strongest liquid names show up; he files names into Leading, Mediocre, Lagging and Pillar
(mega-cap) lists and reads the market by whether the leaders expand or contract. Potent is the prior day's strongest,
for rotation into a theme. He likes liquid names with an average daily range over 5%, waits for the 9, 21 and 50-day
EMAs to converge, and enters on tight inside days or a break of the opening range high, with the stop at the
breakout day's low (or the 5-minute entry candle's low when that is too wide). He risks about 0.5% of the account per
trade, with up to 35% in one position.

**How the lab computes the fields.**
- *Universe:* the whole market is every active US common stock and ADR in Massive's grouped daily bars, $1 and up.
  Off, your universe file.
- *Pre-market change:* the latest minute in Massive's all-tickers snapshot against the prior close, for names that
  printed today. On Starter the snapshot is 15 minutes behind, so run it after about 8:15 ET for the 8:00 picture.
  After the open, the gap at the open stands in for the pre-market's final change (TradingView freezes it at 9:30).
  With no live data (weekends, overnight), it shows the last session's open gaps on the fields as of the session
  before, with how the day went from the open, so you can see what the list would have told you.
- *Average volume 10D:* the last 10 completed sessions. *Price x volume:* the last close x its volume.
  *Price x volume 1W:* the last close x the last five sessions' volume.
- *Volatility 1W:* read as the average daily high-low range of the last five sessions in % of the low (an ADR-style
  number, which fits his ADR focus). TradingView doesn't publish its formula where I could reach it; if your
  TradingView values differ, move the threshold.
- *Market cap:* from your universe file, else Massive's reference data for the top 60 rows (kept for the day). Unknown
  caps stay on the list, marked.
- *Potent's industry list* isn't reproduced: it wasn't visible in the stream.
- *Columns from his layout:* ADR% over 20 sessions, price against the 21 and 50-day EMAs, how far apart the 9/21/50
  EMAs are (convergence), dollar volume, and distance from the 52-week high. The EP gap tier uses the War Room's gap
  thresholds; the volume test waits for the session.

**Sources.**
- martinluk.com: Screeners, Layout and FAQ pages (unofficial; summaries of his streams with timestamps).
- Financial Wisdom, "Martin Luk's swing trading strategy: from GameStop blow-up to US Investing Champion".
- Trading Resource Hub, "Martin Luk's low-friction study process" (his short-selling study). TraderLion on X,
  "Fade the weak bounce" (Nov 2026).
- Martin Luk on the TraderLion podcast; his YouTube streams (youtube.com/@martinlukkt).
"""


def render_brief(cfg, uni: pd.DataFrame, ab, bars: Dict[str, pd.DataFrame], bench_bars: Dict[str, pd.DataFrame], clim) -> None:
    md(BRIEF_CSS)
    today, phase = et_today(), brief_phase()
    src = cfg["source"]
    key = cfg["key"] if src == "massive" else None
    P = ab["P"] if ab is not None else (panel_from_bars(bars) if len(bars) >= 10 else None)
    if P is None or "SPY" not in bench_bars:
        warnbox("The brief needs the universe and SPY loaded. Check the data source in the sidebar.")
        return
    c = st.columns([1.1, 1.1, 0.8, 3])
    whole = c[0].toggle("Whole market", value=False, key="br_whole",
                        help="Scan every US stock in the live snapshot, not just your universe. Names outside the universe "
                             "have no chart context, and their relative volume is against yesterday's volume.")
    auto = c[1].toggle("Look up catalysts", value=True, key="br_auto",
                       help=f"Headlines, short interest and the profile for the top {BRIEF_FETCH} names (Massive).")
    refresh = c[2].button("Refresh", key="br_refresh", help="Pull a fresh snapshot (otherwise it is reused for 5 minutes).")
    snap, snap_err, snap_t = None, None, None
    if key and phase in ("pre-market", "intraday", "after the close"):
        snap, snap_err = brief_snapshot(key, force=refresh)
        snap_t = snap_asof(snap) if snap else None
    vol_frac = session_volume_frac(snap_t) if (snap_t and phase == "intraday") else 1.0
    chip = str(clim["h"]["sticky"]) if clim else ""
    unwind = bool((st.session_state.get("nar_last") or {}).get("unwind"))
    spy = bench_bars["SPY"]["close"]
    bars_today = pd.Timestamp(P["close"].index[-1]) >= pd.Timestamp(today)
    live_snap = snap if (phase in ("pre-market", "intraday") or (phase == "after the close" and not bars_today)) else None
    bucket = int(snap_t.timestamp()) if (snap_t and live_snap) else 0
    bkey = ("brief", today.isoformat(), phase, str(P["close"].index[-1]), P["close"].shape, bucket, whole and bool(live_snap),
            chip, unwind)
    B = memo(bkey, lambda: build_brief(P, uni, spy, live_snap, phase, whole, today, chip, unwind, vol_frac), capacity=300)
    mc, D, cand = B["mc"], B["D"], B["cand"]

    # ---- stamp + hero
    if B["live"]:
        stamp = (f"{today:%A, %B %d, %Y} · {phase} · Massive snapshot as of {snap_t:%H:%M} ET (15-minute delayed on Starter)"
                 + ("; today's regular session from the snapshot, after-hours moves further down" if phase == "after the close" else "")
                 if snap_t else f"{today:%A, %B %d, %Y} · {phase} · Massive snapshot")
    else:
        last_d = pd.Timestamp(P["close"].index[-1])
        why_ = ("no Massive key: switch the source to Massive for live gaps" if not key else
                snap_err or ("the market is closed" if phase == "closed" else
                             "after the close: the day's movers are below, after-hours moves further down"
                             if phase == "after the close" else "the snapshot was empty"))
        stamp = f"{today:%A, %B %d, %Y} · {phase} · reading the session of {last_d:%a %b %d} ({why_})"
    md(f"<div class='bf-stamp'>{_esc(stamp)}</div>")
    sentence = BRIEF_COND_READ[mc["cond"]] + " " + "; ".join(mc["why"]) + "."
    md(hero_html(mc["cond"], BRIEF_COND_COLOR.get(mc["cond"], C_ACCENT),
                 f"Market condition · risk on new positions {mc['risk'].upper()} · {BRIEF_SIZE[mc['risk']]}", sentence))

    # ---- catalysts for the top names
    top_up = cand[cand["move"] > 0].head(BRIEF_FETCH)
    look = list(dict.fromkeys(list(top_up.index) + list(cand.head(BRIEF_FETCH).index)))[:BRIEF_FETCH + 4]
    cats: Dict[str, Dict[str, Any]] = {}
    if look and auto:
        since = (pd.Timestamp(today) - pd.offsets.BDay(1)).date() - timedelta(days=1)
        if src == "demo":
            cats = demo_catalysts(look)
        elif key:
            cats = memo(("br_cat", today.isoformat(), tuple(look), int(time.time() // 1800)),
                        lambda: lookup_catalysts(look, key, since))
    # earnings
    E, e_src = pd.DataFrame(), ""
    if src == "demo":
        E, e_src = demo_brief_extras(list(uni["ticker"]), today)["earn"], "demo"
    elif key:
        try:
            E = memo(("br_earn", today.isoformat()), lambda: earnings_calendar(
                key, (pd.Timestamp(today) - pd.offsets.BDay(1)).date(), today + timedelta(days=8)))
            e_src = "Benzinga via Massive"
        except PlanError:
            e_src = ""
        except Exception as e:
            e_src = f"Benzinga failed ({type(e).__name__})"
            E = pd.DataFrame()
    if (E is None or E.empty) and "bc_earn" in uni:
        u = uni.dropna(subset=["bc_earn"])
        if len(u):
            E = pd.DataFrame({"ticker": u["ticker"], "company_name": u.get("name", ""), "date": pd.to_datetime(u["bc_earn"]),
                              "time": None})
            e_src = "Barchart Next Earnings Date (no time of day)"
    ES = split_earnings(E, today)
    uni_set = set(uni["ticker"])
    reported = set(ES["reported"]["ticker"]) if len(ES["reported"]) else set()
    # catalyst per name
    catalyst, heads = {}, {}
    for t in cand.index:
        hl = (cats.get(t) or {}).get("headlines") or []
        k, h = pick_catalyst(hl, earned=t in reported)
        catalyst[t], heads[t] = k, h
    has_cat = {t for t, k in catalyst.items() if k}
    sympathy = {}
    for t in cand.index:
        if t in has_cat or not cand.at[t, "industry"]:
            continue
        peers = [p for p in cand.index if p != t and p in has_cat and cand.at[p, "industry"] == cand.at[t, "industry"]
                 and np.sign(cand.at[p, "move"]) == np.sign(cand.at[t, "move"])]
        if peers:
            sympathy[t] = ", ".join(peers[:3])
            catalyst[t] = "Sympathy"
    pts = cand["points"] + pd.Series({t: 1 for t in has_cat}, dtype=float).reindex(cand.index).fillna(0)
    cand = cand.assign(points=pts.astype(int), catalyst=pd.Series(catalyst).reindex(cand.index).fillna(""),
                       headline=pd.Series({t: (h or {}).get("title", "") for t, h in heads.items()}).reindex(cand.index).fillna(""))
    cand["grade"] = cand["points"].map(brief_grade)
    cand = cand.sort_values(["points"], ascending=False, kind="stable")
    # the focus name: the best gap up with an EP tier and a catalyst, else the best gap up
    ups = cand[cand["move"] > 0]
    pool = ups[(ups["ep_tier"] != "") & ~ups["catalyst"].isin(["", "Sympathy"])]
    focus = (pool.index[0] if len(pool) else ups.index[0] if len(ups) else cand.index[0] if len(cand) else None)

    # ---- at a glance
    def _live_or_bar(t: str) -> Tuple[float, str]:
        if B["live"] and live_snap and t in live_snap:
            s_ = live_snap[t]
            pc = _n((s_.get("prevDay") or {}).get("c"), np.nan)
            o = _n((s_.get("day") or {}).get("o"), 0.0)
            last = _n((s_.get("min") or {}).get("c"), 0.0) or _n((s_.get("day") or {}).get("c"), 0.0)
            if pc > 0 and last > 0:
                return last / pc - 1, (f"opened {o / pc - 1:+.2%}" if o > 0 else "pre-market")
        d_ = bench_bars.get(t)
        if d_ is not None and len(d_) > 2:
            return float(d_["close"].iloc[-1] / d_["close"].iloc[-2] - 1), f"session of {d_.index[-1]:%b %d}"
        return np.nan, ""
    spy_ch, spy_sub = _live_or_bar("SPY")
    qqq_ch, _ = _live_or_bar("QQQ")
    iwm_ch, _ = _live_or_bar("IWM")
    book = load_book()
    TU = trade_updates(book, {**bench_bars, **bars}, D if B["live"] else None)
    n_alert = int(TU["action"].str.contains("STOP|Within|tighten", case=False).sum()) if len(TU) and "action" in TU else 0
    ton_u = ES["tonight"][ES["tonight"]["ticker"].isin(uni_set)] if len(ES["tonight"]) else ES["tonight"]
    tom_u = ES["tomorrow"][ES["tomorrow"]["ticker"].isin(uni_set)] if len(ES["tomorrow"]) else ES["tomorrow"]
    items1 = [kpi_html("SPY", f"{spy_ch:+.2%}" if np.isfinite(spy_ch) else "n/a",
                       f"{spy_sub}; QQQ {qqq_ch:+.2%}, IWM {iwm_ch:+.2%}" if np.isfinite(qqq_ch) and np.isfinite(iwm_ch) else spy_sub,
                       "good" if _n(spy_ch) > 0 else "bad"),
              kpi_html("Risk on new positions", mc["risk"].upper(), BRIEF_SIZE[mc["risk"]],
                       {"Low": "good", "Medium": "warn", "High": "bad"}[mc["risk"]]),
              kpi_html("Custom T2108", f"{mc['t2108']:.0f}%", f"{'rising' if mc['t_up'] else 'falling'}; % of {mc['n']:,} names "
                       "above their 40-day", "bad" if mc["t2108"] < 20 else "warn" if mc["t2108"] > 80 else ""),
              kpi_html("4% ratio, 10 days", f"{mc['rat10']:.2f}x" if np.isfinite(mc["rat10"]) else "n/a",
                       f"5-day {mc['rat5']:.2f}x; breakouts / breakdowns" if np.isfinite(mc["rat5"]) else "",
                       "good" if _n(mc["rat10"]) >= 1.2 else "bad" if 0 < _n(mc["rat10"], 1) < 0.8 else "")]
    fr = cand.loc[focus] if focus is not None else None
    items2 = [kpi_html("In focus", focus or "none", (f"{fr['move']:+.1%} · {fr['catalyst'] or 'no catalyst found'}"
                                                    + (f" · EP {fr['ep_tier']}" if fr["ep_tier"] else "")) if fr is not None else
                       "no name cleared the filters", "info"),
              kpi_html("In play", f"{(cand['grade'] == 'HIGH').sum()} HIGH · {(cand['grade'] == 'MED').sum()} MED",
                       f"of {len(cand)} moving 3%+; {(cand['ep_tier'] != '').sum()} EP tiers up, "
                       f"{(cand['down_tier'] != '').sum()} breakdowns"),
              kpi_html("Earnings", f"{len(ton_u)} tonight · {len(tom_u)} tomorrow",
                       ("universe names; " + (e_src or "no earnings source")) if e_src else "no earnings source"),
              kpi_html("Book", f"{len(TU)} positions" if len(TU) else "no share positions",
                       f"{n_alert} need attention" if len(TU) else "add positions in the Book tab", "bad" if n_alert else "")]
    kpi_row(items1)
    kpi_row(items2)

    # ---- top scans (the list's funnel since the close and since the open)
    brief_scans(P, uni, phase, today, key)

    # ---- situational awareness
    sec("Situational awareness (Stockbee-style market monitor on your universe)")
    h = mc["hist"]
    if len(h) > 30:
        hh = h.iloc[-120:].copy()
        hh.index.name = "date"
        hr = hh.reset_index()
        t_line = alt.Chart(hr, title="Custom T2108: % of the universe above its 40-day").mark_line(color=C_TEXT, strokeWidth=1.5).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", labelAngle=0, grid=False)),
            y=alt.Y("t2108:Q", title=None, scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(minExtent=NC_YEXT, maxExtent=NC_YEXT)),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("t2108:Q", format=".0f", title="T2108 %")])
        rules = alt.Chart(pd.DataFrame({"v": [20, 80]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y="v:Q")
        bars4 = hr[["date", "up4", "dn4"]].assign(dn4=-hr["dn4"]).melt("date", ["up4", "dn4"], "side", "n")
        bars4["side"] = bars4["side"].map({"up4": "up 4% on volume", "dn4": "down 4% on volume"})
        b4 = alt.Chart(bars4, title="4% breakouts (up) and breakdowns (down), daily count").mark_bar(size=3).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", labelAngle=0, grid=False)),
            y=alt.Y("n:Q", title=None, axis=alt.Axis(minExtent=NC_YEXT, maxExtent=NC_YEXT)),
            color=alt.Color("side:N", scale=alt.Scale(domain=["up 4% on volume", "down 4% on volume"], range=[NC_A, C_RED]),
                            legend=alt.Legend(orient="top", title=None, labelFontSize=11)),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "side", alt.Tooltip("n:Q", format=".0f")])
        cc = st.columns(2)
        with cc[0]:
            show_chart(_alt(t_line + rules, 220))
        with cc[1]:
            show_chart(_alt(b4, 220))
    mm = h.iloc[-10:][["up4", "dn4", "rat5", "rat10", "up25q", "dn25q", "up25m", "dn25m", "up13", "dn13", "t2108", "spy"]].iloc[::-1]
    mm.index = [f"{d_:%a %b %d}" for d_ in mm.index]
    N_ = st.column_config.NumberColumn
    show_df(mm.reset_index().rename(columns={"index": "session"}), column_config={
        "up4": N_("up 4%", format="%d"), "dn4": N_("down 4%", format="%d"), "rat5": N_("5-day ratio", format="%.2f"),
        "rat10": N_("10-day ratio", format="%.2f"), "up25q": N_("up 25% / qtr", format="%d"), "dn25q": N_("down 25% / qtr", format="%d"),
        "up25m": N_("up 25% / month", format="%d"), "dn25m": N_("down 25% / month", format="%d"),
        "up13": N_("up 13% / 34d", format="%d"), "dn13": N_("down 13% / 34d", format="%d"), "t2108": N_("T2108 %", format="%.0f"),
        "spy": N_("SPY", format="%.2f")})
    note("Counts across your loaded universe (Stockbee uses every US stock). More names down 25% in a quarter than up is a "
         "bear-market reading; a 10-day ratio under 0.5 with T2108 under 20 has marked washed-out lows.")

    # ---- today in focus
    sec("Today in focus")
    if focus is None:
        md("<div class='note'>No name cleared the filters (a 3%+ move, over &#36;3, &#36;5M a day).</div>")
    else:
        r = cand.loc[focus]
        cat = cats.get(focus) or {}
        why, cau = focus_reasons(focus, r, r["catalyst"], heads.get(focus), cat, mc, sympathy.get(focus, ""), phase, today)
        card = focus_card_html(focus, r, cat, r["catalyst"], heads.get(focus), why, cau)
        d_f = bars.get(focus)
        if d_f is None and src != "demo":
            try:
                got, _ = get_bars([focus], UNIVERSE_DAYS, src, cfg["key"], cfg["drop_partial"])
                d_f = got.get(focus)
            except Exception:
                d_f = None
        live_row = {k: _n(r.get(k), np.nan) for k in ("open", "high", "low", "last", "prev_close", "volume")} if B["live"] else None
        if live_row:
            live_row = {k: (None if not np.isfinite(v) else v) for k, v in live_row.items()}
        lv = brief_levels(d_f, live_row, today) if d_f is not None else pd.DataFrame()
        cc = st.columns([1.35, 1])
        with cc[0]:
            md(card)
        with cc[1]:
            if len(lv):
                show_df(lv, height=min(440, 38 + 35 * len(lv)), column_config={
                    "price": N_(format="%.2f"), "vs_last": N_("vs last", format="percent")})
            else:
                note("No price history for levels.")
        if d_f is not None and len(d_f) > 30:
            pch, vch = brief_candles(d_f, live_row, lv, today)
            md(_nc_legend([("up day", NC_A, "box"), ("down day", C_RED, "box"), ("21-day EMA", NC_B, "line"),
                           ("50-day", NC_MA200, "line"), ("prior close, prior high, 52-week high", C_MUTED, "dash")]))
            show_chart(_alt(pch.properties(title=f"{focus}: last six months, daily"), 300))
            show_chart(_alt(vch, 90))

    # ---- also in play
    sec(f"Also in play ({'whole market' if (whole and B['live']) else 'your universe'}, {B['mode']})")
    rest = cand.drop(index=[focus] if focus is not None else []).head(BRIEF_SHOW)
    if len(rest):
        cols = ["name", "industry", "move", "gap", "chg", "rvol", "pm_share", "dv_m", "ep_tier", "ep9m", "down_tier", "points",
                "grade", "setup", "rs", "catalyst", "headline"]
        if "ep9m" in rest and not rest["ep9m"].fillna(False).astype(bool).any():
            cols.remove("ep9m")
        if not rest["pm_share"].notna().any():
            cols.remove("pm_share")
        if not rest["rvol"].notna().any():
            cols.remove("rvol")
        if not rest["name"].astype(bool).any():
            cols.remove("name")
        tab = rest[[c_ for c_ in cols if c_ in rest]].reset_index().rename(columns={"index": "ticker"})
        tab = tab.rename(columns={tab.columns[0]: "ticker"})
        show_df(tab, height=min(560, 40 + 35 * len(tab)), column_config={
            "move": N_(format="percent"), "gap": N_(format="percent"), "chg": N_("change", format="percent"),
            "rvol": N_("rel vol (paced)", format="%.1fx"), "pm_share": N_("pre-mkt vol", format="percent"),
            "dv_m": N_("$M / day", format="%.0f"), "ep_tier": st.column_config.TextColumn("EP tier", width=95),
            "ep9m": st.column_config.CheckboxColumn("EP 9M", help="Stockbee's EP 9 million: 9M+ shares so far, on 3x+ "
                                                                   "the usual pace, up on the day, price $3+."),
            "down_tier": st.column_config.TextColumn("breakdown", width=95), "points": N_(format="%d"),
            "rs": N_("RS", format="%.0f"), "setup": st.column_config.TextColumn(width="medium"),
            "headline": st.column_config.TextColumn(width="large")})
        grp = cand[cand["industry"] != ""].groupby("industry").agg(n=("move", "size"), avg=("move", "mean"),
                                                                  names=("move", lambda s: ", ".join(s.index[:6])))
        grp = grp[grp["n"] >= 2].sort_values("n", ascending=False)
        if len(grp):
            md("<div class='bf-h'>Industries with two or more names in play</div>")
            show_df(grp.reset_index(), column_config={"n": N_("names", format="%d"), "avg": N_("avg move", format="percent")})
    else:
        note("Nothing else cleared the filters.")
    if phase == "after the close" and snap:
        ah = after_hours_movers(snap, list(uni["ticker"]), today)
        sec("After-hours movers (your universe, 3%+ from the close)")
        if len(ah):
            show_df(ah.head(25), column_config={"ah_move": N_("after hours", format="percent"), "close": N_(format="%.2f"),
                                                "after_hours": N_(format="%.2f"), "minute": st.column_config.DatetimeColumn(format="HH:mm")})
        else:
            note("No universe name is 3% away from its close after hours (yet).")

    # ---- trade updates
    sec("Trade updates (share positions in the Book)")
    if len(TU) and "R" in TU:
        show_df(TU, column_config={"entry": N_(format="%.2f"), "stop": N_(format="%.2f"), "last": N_(format="%.2f"),
                                   "day": N_("today", format="percent"), "pnl": N_("P&L", format="percent"),
                                   "R": N_(format="%.1f"), "room_atr": N_("ATRs to stop", format="%.1f"),
                                   "ext21_atr": N_("ATRs over 21d", format="%.1f"), "value": N_(format="dollar"),
                                   "action": st.column_config.TextColumn(width="medium")})
        note("R = gain divided by the risk at entry (entry minus stop). Options positions live in the Book tab.")
    else:
        note("No share positions in the Book. Add them in the Book tab and they will be marked here every morning.")

    # ---- macro, earnings, IPOs
    sec("Macro events (next 10 days, ET)")
    MAC = pd.DataFrame()
    if src == "demo":
        MAC = demo_brief_extras(list(uni["ticker"]), today)["macro"]
    elif cfg.get("fred_key"):
        try:
            MAC = memo(("br_fred", today.isoformat()), lambda: fred_calendar(cfg["fred_key"], today, 10))
        except Exception as e:
            note(f"FRED calendar: {type(e).__name__}.")
    if len(MAC):
        need = sorted({FRED_RELEASE_PREV[r_][0] for r_ in MAC["release"] if r_ in FRED_RELEASE_PREV})
        series = {}
        if cfg.get("fred_key") and src != "demo":
            def _load():
                out = {}
                start = (today - timedelta(days=800)).isoformat()
                for sid in need:
                    try:
                        out[sid] = fred_series(sid, cfg["fred_key"], start)
                    except Exception:
                        pass
                return out
            series = memo(("br_fred_prev", today.isoformat(), tuple(need)), _load)
        prev = [fred_prev(series, r_) for r_ in MAC["release"]]
        M_ = MAC.assign(previous=[p[0] for p in prev], measure=[p[1] for p in prev])
        M_["day"] = M_["date"].dt.strftime("%a %b %d")
        M_["today"] = M_["date"].dt.date == today
        show_df(M_[["day", "time_et", "release", "measure", "previous", "today"]],
                column_config={"time_et": "time (ET)", "today": st.column_config.CheckboxColumn("today")})
        note("Release times are the usual ones for each report. FRED has no consensus forecasts; the previous print is the "
             "last value of the headline series.")
    else:
        note("Add a free FRED API key in the sidebar (Optional outside data) for the release calendar.")

    sec("Earnings")
    if E is None or E.empty:
        note("No earnings source: Benzinga earnings need the Massive add-on, or add Barchart's Next Earnings Date column to "
             "your universe file.")
    else:
        show_all = st.toggle("All companies (not just your universe)", value=False, key="br_earn_all")
        ecols = [c_ for c_ in ("ticker", "company_name", "date", "slot", "estimated_eps", "actual_eps", "eps_surprise_percent",
                               "revenue_surprise_percent", "importance") if c_ in E.columns or c_ == "slot"]
        ecfg = {"date": st.column_config.DateColumn(), "estimated_eps": N_("EPS est.", format="%.2f"),
                "actual_eps": N_("EPS", format="%.2f"), "eps_surprise_percent": N_("EPS surprise %", format="%.1f"),
                "revenue_surprise_percent": N_("sales surprise %", format="%.1f")}
        parts = [("Reported since the last close", ES["reported"]), ("Tonight after the close", ES["tonight"]),
                 ("Next session before the open", ES["tomorrow"]), ("Rest of the week", ES["later"])]
        cc = st.columns(2)
        for i, (lab_, df_) in enumerate(parts):
            with cc[i % 2]:
                md(f"<div class='bf-h'>{_esc(lab_)}</div>")
                if df_ is None or df_.empty:
                    note("None.")
                    continue
                v = df_ if show_all else df_[df_["ticker"].isin(uni_set)]
                if "importance" in v and show_all:
                    v = v.sort_values("importance", ascending=False)
                if v.empty:
                    note(f"None in your universe ({len(df_)} companies in all).")
                    continue
                show_df(v[[c_ for c_ in ecols if c_ in v]].head(40), height=min(320, 40 + 35 * min(len(v), 40)), column_config=ecfg)
        note(f"Source: {e_src}.")

    sec("IPOs this week")
    IP = pd.DataFrame()
    try:
        if src == "demo":
            IP = ipo_demo(list(uni["ticker"]))
        elif key:
            IP = memo(("br_ipo", today.isoformat()), lambda: ipo_endpoint(key))
    except Exception as e:
        note(f"IPO list: {type(e).__name__}.")
    if len(IP):
        w = IP[(IP["list_date"] >= pd.Timestamp(today) - pd.Timedelta(days=3)) & (IP["list_date"] <= pd.Timestamp(today) + pd.Timedelta(days=8))]
        if len(w):
            w = w[[c_ for c_ in ("ticker", "issuer", "list_date", "status", "ipo_price", "price_lo", "price_hi", "offer_m", "exchange")
                   if c_ in w]].replace("", np.nan).dropna(axis=1, how="all")
            show_df(w.sort_values("list_date"),
                    column_config={"list_date": st.column_config.DateColumn("date"), "offer_m": N_("offer ($M)", format="%.0f")})
        else:
            note("No IPOs listed in the last three days or expected in the next eight.")
        note("The full IPO screen, with first-base and lockup tracking, is in Stocks > IPO leaders.")
    else:
        note("The IPO calendar needs Massive.")

    # ---- sector watch
    sec("Sector and industry watch")
    SW = sector_watch(bench_bars, D if B["live"] else None)
    if len(SW):
        SW["lab"] = SW["etf"] + " " + SW["group"]
        SW["sign"] = np.where(SW["vs_spy_1m"] >= 0, "beating SPY", "lagging SPY")
        ch = alt.Chart(SW, title="One month vs SPY").mark_bar(cornerRadiusEnd=3, size=12).encode(
            y=alt.Y("lab:N", sort=list(SW["lab"]), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=240)),
            x=alt.X("vs_spy_1m:Q", title=None, axis=alt.Axis(format="+.0%")),
            color=alt.Color("sign:N", scale=alt.Scale(domain=["beating SPY", "lagging SPY"], range=[NC_A, C_RED]),
                            legend=alt.Legend(orient="top", title=None, labelFontSize=11)),
            tooltip=["etf", "group", alt.Tooltip("day:Q", format="+.2%", title="today"), alt.Tooltip("w1:Q", format="+.1%", title="1 week"),
                     alt.Tooltip("m1:Q", format="+.1%", title="1 month"), alt.Tooltip("vs_spy_1m:Q", format="+.1%", title="1M vs SPY"),
                     alt.Tooltip("vs50:Q", format="+.1%", title="vs 50-day")])
        zero = alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color=C_MUTED).encode(x="v:Q")
        cc = st.columns([1, 1.3])
        with cc[0]:
            show_chart(_alt(ch + zero, 22 * len(SW) + 60))
        with cc[1]:
            show_df(SW[["etf", "group", "day", "w1", "m1", "m3", "vs50", "hi52", "rank_1m"]], height=22 * len(SW) + 100, column_config={
                "day": N_("today", format="percent"), "w1": N_("1W", format="percent"), "m1": N_("1M", format="percent"),
                "m3": N_("3M", format="percent"), "vs50": N_("vs 50d", format="percent"), "hi52": N_("from 52w high", format="percent"),
                "rank_1m": N_("rank", format="%d")})
    with st.expander("How this page works"):
        st.markdown(BRIEF_GUIDE)
    return {"B": B, "today": today, "phase": phase, "cats": cats, "auto": auto, "key": key, "reported": reported, "bkey": bkey}


SU_STATUS = {"today": "fired today", "trig": "triggered today", "week": "setting up", "watch": "watch (not near yet)"}


def su_ledger_stats() -> Dict[str, Dict[str, float]]:
    """Win rate, E[R] and trade count per setup id from the saved Setup ledger, when one has been built."""
    try:
        if not LG_FILE.exists():
            return {}
        mt = LG_FILE.stat().st_mtime

        def _load():
            ev = pd.read_parquet(LG_FILE)
            if not {"setup", "r"}.issubset(ev.columns):
                return {}
            if "status" in ev:
                ev = ev[ev["status"] == 0]
            g_ = ev.groupby("setup")["r"]
            return {s_: {"n": int(v.notna().sum()), "win": float((v > 0).mean()), "er": float(v.mean())} for s_, v in g_}
        return memo(("su_ledger", mt), _load)
    except Exception:
        return {}


def su_cautions(t: str, row: pd.Series, f: pd.Series, mc: Dict[str, Any], today: date) -> List[str]:
    out = []
    g = lambda c, d=np.nan: f[c] if c in f and pd.notna(f[c]) else d
    ext = _n(g("ext50_atr"), np.nan)
    if np.isfinite(ext) and ext >= 6:
        out.append(f"Extended: {ext:.0f} ATRs above the 50-day.")
    risk, adr = _n(row.get("risk_pct"), np.nan), _n(g("adr20", g("adr")), np.nan)
    if np.isfinite(risk) and ((np.isfinite(adr) and adr > 0 and risk > 1.5 * adr) or risk > 8):
        out.append(f"Wide stop: {risk:.1f}% of risk" + (f" ({risk / adr:.1f}x its daily range)" if np.isfinite(adr) and adr > 0 else "")
                   + ". Size down or wait for a tighter entry.")
    mv = _n(g("move"), np.nan)
    if np.isfinite(mv) and mv <= -0.03:
        out.append(f"Down {abs(mv):.1%} today: let it settle before a buy stop.")
    if g("down_tier", ""):
        out.append(f"Breakdown tier today ({g('down_tier')}).")
    gp, ch = _n(g("gap"), np.nan), _n(g("chg"), np.nan)
    if np.isfinite(gp) and gp >= 0.04 and np.isfinite(ch) and ch < gp / 2:
        out.append(f"Gap fading: opened {gp:+.1%}, now {ch:+.1%}.")
    if row.get("family") == "MACD" and bool(g("mc_ext", False)):
        out.append("MACD-V above +150: stretched.")
    if bool(g("late_cycle", False)):
        out.append("Late cycle: doubled off its 52-week low.")
    ph = _n(g("vw_pos_hi"), np.nan)
    if np.isfinite(ph) and ph < 0 and row.get("family") != "VWAP":
        out.append(f"Under the anchored VWAP from its 52-week high ({ph:+.1f}%): everyone who bought since the high is "
                   "losing, so expect supply into the line (Stocks > VWAP).")
    if bool(g("overhead_200", False)):
        out.append("The 200-day is overhead.")
    if row.get("status") == "week" and _n(row.get("to_trig"), 0) > 3:
        out.append(f"Needs {row['to_trig']:.1f}% to reach the trigger.")
    be = g("bc_earn", None)
    if be is not None and pd.notna(be):
        dd = (pd.Timestamp(be) - pd.Timestamp(today)).days
        if 0 <= dd <= 10:
            out.append(f"Earnings in {dd} days ({pd.Timestamp(be):%b %d}): a gap can jump the stop.")
    if mc.get("cond") in ("WEAK", "BOUNCING"):
        out.append(f"The tape is {mc['cond']}: breakouts fail more often. Size down.")
    if _n(g("last"), 99) < 10:
        out.append("Under $10: wider spreads and slippage.")
    return out


def su_plan(row: pd.Series, mc: Dict[str, Any], risk_pct: float, bankroll: float, f: Optional[pd.Series] = None) -> List[str]:
    trig, stop, risk = _n(row.get("trigger"), np.nan), _n(row.get("stop"), np.nan), _n(row.get("risk_pct"), np.nan)
    if not (np.isfinite(trig) and np.isfinite(stop) and np.isfinite(risk) and trig > stop):
        return ["No clean plan: the trigger or the stop is missing."]
    lines = [f"Buy stop above {trig:,.2f} ({row.get('trig_why', '')}); protective stop {stop:,.2f} ({row.get('stop_why', '')}); "
             f"risk {risk:.1f}% a share."]
    atr = _n(f.get("atr"), np.nan) if f is not None else np.nan
    adr = _n(f.get("adr20", f.get("adr")), np.nan) if f is not None else np.nan
    wide = max(8.0, 2 * adr) if np.isfinite(adr) else 8.0
    if risk > wide and np.isfinite(atr) and atr > 0 and trig - 1.5 * atr > stop:
        stop = trig - 1.5 * atr
        risk = (trig - stop) / trig * 100
        lines.append(f"That stop is too far for a clean trade. The practical stop is 1.5 ATR under the trigger, {stop:,.2f} "
                     f"(risk {risk:.1f}%); the size below uses it. Or wait for a tighter entry.")
    mult = BRIEF_RISK_MULT.get(mc.get("risk", "Medium"), 0.5)
    budget = risk_pct * mult
    pos = budget / risk if risk > 0 else np.nan
    shares = int(bankroll * budget / 100 / (trig - stop)) if bankroll > 0 else 0
    lines += [
             f"Size: {BRIEF_SIZE.get(mc.get('risk', 'Medium'), '')} (the tape is {mc.get('cond', '')}): {budget:.2g}% of the account "
             f"at risk, about {pos:.0%} of the account in the position" + (f", {shares:,} shares on {bankroll:,.0f}" if shares else "") + ".",
             f"First target 2R at {trig + 2 * (trig - stop):,.2f}, then trail (3 ATR under the high)."]
    if row.get("status") == "week" and np.isfinite(_n(row.get("to_trig"), np.nan)):
        lines.append(f"Not triggered: the last price is {row['to_trig']:.1f}% under the trigger. Set the order; no fill, no trade.")
    elif row.get("status") == "trig":
        lines.append("Already through the trigger today: only if it holds above it into the close; don't chase a stretched move.")
    return lines


SU_GUIDE = """
#### What this tab does
It runs the Lab's six setup scans every morning and writes up the best names the way the Brief writes up movers, so
you don't have to click through the Screener and note them down. Nothing in the Screener changes; this tab reads the same
cached results.

* **MACD**: the freshest bullish MACD setup in the last five sessions (pullback hook, zero-line cross, bull cross above
  zero, rallying thrust, impulse value buy, bullish divergence, Rabil's fly-by family), with its own plan: buy stop above
  the signal day's high, stop at the setup's own low. A setup that triggered on an earlier day is left out (stale).
* **TraderLion**: LaunchPads (full, short, Deepvue 1-3%) and Power of 3 within five sessions, still above the pad. Buy
  stop above the signal day's high (or the 3-day high once it is a few days old); stop under the pad.
* **RS**: leaders (IBD-style rating 80+ and top 20% on four or five time frames, or an emerging or accelerating trend).
  *Today*: the RS line made a new 252-day high, ahead of price or on a breakout. *This week*: leaders above the 50-day
  within 8% of the 52-week high; the trigger is the 52-week high, the stop the 10-day low.
* **8-week**: @1ChartMaster's pocket (-3% to +6% around the 8-week EMA, rising, with an RS-line high) and BoxTrader
  near-average breaks. Buy stop above today's high; stop 3% under the 8-week EMA, the pocket's floor.
* **VWAP**: Brian Shannon's anchored VWAP (Stocks > VWAP): the freshest reclaim of the line from the 52-week high,
  pullback that held the line from the swing low or a gap-up day, or pinch, in the last five sessions. Buy stop above
  the signal day's high; stop at the line the setup leaned on, less half an ATR. Names back under the stop drop off.
  Every other scan's card warns when the name is still under its AVWAP from the 52-week high.
* **EP 9M**: Stockbee's (Pradeep Bonde's) *EP 9 million*, an episodic pivot read from volume alone: 9 million shares or
  more on a day, at least 3x the stock's 50-day average, closing up, price \\$3+. *Fired today*: the buy stop is today's
  high. *Setting up*: an EP 9M in the last five sessions that still holds above the EP day's low; the trigger is the
  highest high from the EP day to yesterday (the delayed entry). The stop is the EP day's low, as Stockbee uses it.
  Names that slip back under that low drop off.

**The gate.** Price \\$5+, \\$5M+ traded a day, off the refuse list, and an average daily range (ADR, the 20-day
mean of high / low - 1) of at least the minimum you set, 3.5% by default: enough movement for a swing trade to pay
for its stop. Set it to 0 to see every name. The gate applies to EP 9M too, so its \\$3-5 names don't show here.

**Status.** *Fired today*: the signal printed on the last bar. *Triggered today*: price went through the buy stop
today. *Setting up*: signal in the last few sessions, the trigger within 5% of the last price. *Watch*: further away.

**Score (0-10)** adds what makes each setup cleaner in its own method: MACD (weekly tide up, favored by the regime, risk
within 1.5 daily ranges, composite and peer RS 70+, no 200-day overhead, minus 2 when MACD-V is stretched); TraderLion
(full pad, group confirmation of 2 and 4 pads among the group's top-10 RS, risk to the pad 3% or less, rising 200-day,
minus late cycle); VWAP (above both lines, a pullback or pinch rather than a reclaim, risk within 1.5 daily ranges,
composite and peer RS 70+, no 200-day overhead, minus one when 15%+ over the high's line); RS (IBD 90+, all five time frames, resilience 80+, RS line leading price, within 3% of the high); 8-week
(ChartMaster's RS confirmation counts double, the 8-week EMA rising, extension past +6% counts against); EP 9M (a close
in the top 30% of the day's range, 5x+ volume, 20M+ shares, IBD 80+, composite 70+, minus a point once it has given back
more than half the EP day). The ranking adds
one point per extra scan the name is on, and for names that fired today, relative volume of 1.5x+, an EP tier, and a
point off for a 3%+ down day; for names setting up, a point when the trigger is within 2%. With the group toggle on
(Stocks > Group leaders), a name in a leading group gets a point, an RS leader that is asymmetric now gets another, and
one extended more than the limit above its 21 EMA loses one; the card badges and the group / R:R column show why.

**The plan** sizes from your risk per trade, cut by the Brief's market condition (full, half or quarter size). **The
evidence** quotes your Setup ledger for the same setup when a ledger has been built and saved, and the name's
look-alikes from the Alphas tab.
"""


def su_card_html(t: str, best: pd.Series, rows: pd.DataFrame, f: pd.Series, cat: Dict[str, Any], catalyst: str,
                 head: Optional[Dict[str, Any]], plan: List[str], caution: List[str], evidence: List[str]) -> str:
    g = lambda c, d=np.nan: f[c] if c in f and pd.notna(f[c]) else d
    st_ = str(best["status"])
    badges = [(SU_STATUS[st_], "hot" if st_ in ("today", "trig") else "")]
    for fam in (best.get("families") or [best["family"]]):
        badges.append((fam, ""))
    badges.append((f"score {best['score']:.0f}/10", "hot" if best["score"] >= 7 else ""))
    mv = _n(g("move"), np.nan)
    if np.isfinite(mv):
        badges.append((f"{mv:+.1%} today", "up" if mv > 0 else "dn"))
    if g("ep_tier", ""):
        badges.append((f"EP {g('ep_tier')}", "hot"))
    if g("down_tier", ""):
        badges.append((f"breakdown {g('down_tier')}", "dn"))
    if catalyst:
        badges.append((catalyst, ""))
    for b_ in (best.get("ga_badges") if isinstance(best.get("ga_badges"), list) else []):
        badges.append((b_, "dn" if b_.startswith("Extended") else ("up" if b_.startswith("Asymmetric") else "hot")))
    bhtml = "".join(f"<span class='bf-b {c}'>{_esc(b)}</span>" for b, c in badges)
    rv, vw = _n(g("rvol"), np.nan), _n(g("vs_vwap"), np.nan)
    meta = [f"last {_n(g('last'), 0):,.2f}",
            f"gap {g('gap'):+.1%}" if np.isfinite(_n(g("gap"), np.nan)) else "",
            f"rel. volume {rv:.1f}x" if np.isfinite(rv) else "",
            f"{vw:+.1%} vs VWAP" if np.isfinite(vw) else "",
            f"${_fmt_big(_n(g('su_dv'), 0) * 1e6)} a day" if np.isfinite(_n(g("su_dv"), np.nan)) else "",
            f"IBD RS {g('IBD'):.0f}" if np.isfinite(_n(g("IBD"), np.nan)) else "",
            f"composite {g('composite'):.0f}" if np.isfinite(_n(g("composite"), np.nan)) else "",
            f"ADR {_n(g('adr20', g('adr')), 0):.1f}%" if np.isfinite(_n(g("adr20", g("adr")), np.nan)) else "",
            str(g("industry", "") or "")]
    meta_html = " · ".join(_esc(m).replace("$", "&#36;") for m in meta if m)
    hl = ""
    if head:
        when = str(head.get("published") or "")[:16].replace("T", " ")
        title = _esc(head.get("title"))
        link = f"<a href='{_esc(head.get('url'))}' target='_blank'>{title}</a>" if head.get("url") else title
        hl = f"<div class='bf-hl'>{link} <small>{_esc(head.get('publisher'))} {_esc(when)} UTC</small></div>"
    li = lambda xs: "".join(f"<li>{_esc(x).replace('$', '&#36;')}</li>" for x in xs)
    whys = [f"{r_['family']}: {r_['signal']}, {SU_STATUS[r_['status']]}. {r_['why']}." for _, r_ in rows.iterrows()]
    if catalyst and head:
        whys.append(f"Catalyst ({catalyst.lower()}): {str(head.get('title', ''))[:140]}")
    ev_html = f"<div class='bf-h'>Evidence</div><ul class='bf-list'>{li(evidence)}</ul>" if evidence else ""
    return (f"<div class='bf-card'><span class='bf-tk'>{_esc(t)}</span><span class='bf-name'>{_esc(g('name', '') or '')}</span>"
            f"<div class='bf-badges'>{bhtml}</div><div class='bf-meta'>{meta_html}</div>{hl}"
            f"<div class='bf-h'>Why it's on the list</div><ul class='bf-list'>{li(whys)}</ul>"
            f"<div class='bf-h'>The plan</div><ul class='bf-list'>{li(plan)}</ul>{ev_html}"
            f"<div class='bf-h'>Caution</div><ul class='bf-list caution'>{li(caution) or '<li>Nothing flagged.</li>'}</ul></div>")


def _su_evidence(t: str, rows: pd.DataFrame, f: pd.Series, ab: Dict[str, Any], led: Dict[str, Dict[str, float]]) -> List[str]:
    out = []
    for _, r_ in rows.iterrows():
        s_ = led.get(str(r_.get("ledger_id") or ""))
        if s_ and s_["n"] >= 20:
            out.append(f"Your Setup ledger, {LG_SETUPS.get(r_['ledger_id'], ('', r_['signal']))[1]}: {s_['n']:,} trades, "
                       f"{s_['win']:.0%} winners, E[R] {s_['er']:+.2f}R.")
    ss = st.session_state
    try:
        akey = (str(ab["asof"]), ab["composite"].shape)
        h = int(ss.get("la_h", 10))
        lv = _compute_store().get(("la_live",) + akey + (h, int(ss.get("la_k", LA_K)), ss.get("la_mode", "closest")))
        if lv is not None and len(lv["table"]) and t in lv["table"].index:
            r_ = lv["table"].loc[t]
            out.append(f"Look-alikes ({h} sessions): median {r_['fc_med'] * 100:+.1f}% against the median name, "
                       f"{r_['beat']:.0%} beat it ({int(r_['dates'])} dates).")
        A = _compute_store().get(("vx_arch",) + akey + (h, int(ss.get("ax_k", VX_K))))
        if A and t in A.get("tickers", []):
            out.append(f"Archetype: {A['names'][A['lab'][A['tickers'].index(t)]]}.")
    except Exception:
        pass
    return out


def _su_levels(d_f: Optional[pd.DataFrame], live_row, today: date, best: pd.Series) -> pd.DataFrame:
    lv = brief_levels(d_f, live_row, today) if d_f is not None else pd.DataFrame(columns=["level", "price", "vs_last", "side"])
    last = _n(best.get("last"), np.nan)
    extra = [(f"Trigger ({best.get('trig_why', '')})", best.get("trigger")), (f"Stop ({best.get('stop_why', '')})", best.get("stop"))]
    rows = [{"level": k, "price": _n(v, np.nan), "vs_last": _n(v, np.nan) / last - 1 if np.isfinite(last) and last > 0 else np.nan,
             "side": "plan"} for k, v in extra if np.isfinite(_n(v, np.nan))]
    out = pd.concat([pd.DataFrame(rows), lv], ignore_index=True) if rows else lv
    return out.sort_values("price", ascending=False).reset_index(drop=True) if len(out) else out


def render_brief_setups(cfg, uni: pd.DataFrame, ab, bars: Dict[str, pd.DataFrame], bench_bars: Dict[str, pd.DataFrame],
                        stack, hits, fm, vc, clim, ctx: Optional[Dict[str, Any]]) -> None:
    md(BRIEF_CSS)
    if ab is None or ctx is None or "SPY" not in bench_bars:
        warnbox("Setups need the universe panel and SPY. Check the data source in the sidebar.")
        return
    B, today, phase = ctx["B"], ctx["today"], ctx["phase"]
    mc, D = B["mc"], B["D"]
    spy = bench_bars["SPY"]
    ss = st.session_state
    c = st.columns([1.2, 1.2, 1.0, 3.2])
    risk_pct = float(c[0].number_input("Risk per trade, % of account", 0.1, 5.0, 1.0, 0.1, key="su_risk",
                                       help="Before the market-condition cut (full, half or quarter size)."))
    bankroll = float(c[1].number_input("Account ($)", 1000.0, 1e9, float(ss.get("k_bank", 100000.0)), 5000.0, key="su_bank"))
    min_adr = float(c[2].number_input("Min ADR %", 0.0, 20.0, SU_MIN_ADR, 0.5, key="su_adr",
                                      help="Average daily range: the 20-day mean of (high / low - 1). 0 turns the filter off."))
    fams_on = c[3].multiselect("Scans", list(SU_FAMILIES), default=list(SU_FAMILIES), key="su_fams")
    use_ga = st.toggle("Favor group strength and asymmetric R:R (Stocks > Group leaders)", True, key="su_ga",
                       help="+1 for a name in a leading group, +1 for an RS leader that is asymmetric now (R:R and risk inside "
                            "the Group leaders limits), -1 for one extended above its 21 EMA. Badges show on the cards.")
    fkey = ctx["bkey"] + (len(stack) if stack is not None else 0, len(hits) if hits is not None else 0, tuple(sorted(cfg["refuse"])),
                          ss.get("sc_mc_set", "12/26/9"), float(ss.get("sc_lp_tight", 3.0)))
    F = memo(("su_F",) + fkey, lambda: su_frame(uni, ab, bars, spy, stack, hits, cfg["refuse"], fm, vc, D))
    post = mc_posture(clim)
    favored, fav_why = mc_favored(post)
    S_all = memo(("su_S",) + fkey + (tuple(favored), min_adr), lambda: su_candidates(F, favored, min_adr))
    adr_s = su_adr(F)
    n_adr = int(((adr_s.fillna(0) >= min_adr) & (F["last"].fillna(F.get("close")) >= SU_MIN_PX)
                 & (F["su_dv"].fillna(0) >= SU_MIN_DV)).sum())
    S = S_all[S_all["family"].isin(fams_on)] if len(S_all) else S_all
    Rk = su_rank(S, F) if len(S) else pd.DataFrame()
    ga_txt = pd.Series(dtype=object)
    if use_ga and len(Rk):
        try:
            ga_pts, ga_badges, ga_txt = su_group_read(cfg, ab, Rk)
            Rk = Rk.assign(rank=Rk["rank"] + ga_pts, ga_badges=ga_badges).sort_values("rank", ascending=False)
        except Exception as e:
            note(f"Group leaders read skipped: {type(e).__name__}: {e}")
    bar_date = str(F["bar_date"].iloc[0]) if len(F) else ""
    try:                                               # for Stocks > Simulation: the names the Brief puts first
        ss["brief_top"] = sim_brief_pack(Rk, S, bar_date)
    except Exception:
        pass
    stamp = f"{today:%A, %B %d, %Y} · {phase} · setups read from the session of {bar_date}"
    if B["live"]:
        stamp += " · today's tape (move, gap, VWAP, relative volume) live from the Massive snapshot"
    md("<div class='bf-stamp'>" + _esc(stamp) + "</div>")
    if Rk.empty:
        note(f"None of the scans has a name today that passes the gate (price {SU_MIN_PX:g}+, {SU_MIN_DV:g}M a day"
             + (f", ADR {min_adr:g}%+" if min_adr > 0 else "") + "). Lower the minimum ADR to widen it.")
        return
    act = Rk[Rk["status"].isin(["today", "trig"])]
    wk = Rk[Rk["status"] == "week"]
    by_fam = S[S["status"].isin(["today", "trig"])].groupby("family")["ticker"].nunique()
    kpi_row([kpi_html("Fired or triggered today", f"{len(act)}", " · ".join(f"{f_} {int(by_fam.get(f_, 0))}" for f_ in fams_on), "good" if len(act) else ""),
             kpi_html("Setting up this week", f"{len(wk)}", f"signal in the last 5 sessions, trigger within {SU_NEAR_PCT:g}%", "info"),
             kpi_html("Names that qualify", f"{n_adr:,}", (f"ADR {min_adr:g}%+ " if min_adr > 0 else "") +
                      f"of {len(F):,}; price {SU_MIN_PX:g}+, {SU_MIN_DV:g}M a day", ""),
             kpi_html("On two or more scans", int((Rk["n_fam"] >= 2).sum()), "confluence: more than one method agrees", ""),
             kpi_html("Market condition", mc["cond"], f"risk on new positions {mc['risk'].lower()}: {BRIEF_SIZE[mc['risk']]}",
                      {"Low": "good", "Medium": "warn", "High": "bad"}[mc["risk"]])])
    # ---- catalysts for the names that get a card or top a table
    look = list(dict.fromkeys(list(act.index[:SU_TODAY_N + 2]) + list(wk.index[:SU_WEEK_N + 2])
                              + [t for f_ in fams_on for t in S[(S["family"] == f_) & (S["status"] != "watch")]
                                 .sort_values("score", ascending=False)["ticker"].head(3)]))[:SU_FETCH]
    cats = dict(ctx.get("cats") or {})
    need = [t for t in look if t not in cats]
    if need and ctx.get("auto"):
        if cfg["source"] == "demo":
            cats.update(demo_catalysts(need))
        elif ctx.get("key"):
            since = (pd.Timestamp(today) - pd.offsets.BDay(1)).date() - timedelta(days=1)
            cats.update(memo(("su_cat", today.isoformat(), tuple(need), int(time.time() // 1800)),
                             lambda: lookup_catalysts(need, ctx["key"], since)))
    reported = ctx.get("reported") or set()
    catalyst, heads = {}, {}
    for t in look:
        k_, h_ = pick_catalyst((cats.get(t) or {}).get("headlines") or [], earned=t in reported)
        catalyst[t], heads[t] = k_, h_
    led = su_ledger_stats()
    N_ = st.column_config.NumberColumn

    def _cards(sub: pd.DataFrame, chart_first: bool) -> None:
        for i, (t, best) in enumerate(sub.iterrows()):
            f = F.loc[t]
            rows = S[(S["ticker"] == t) & (S["status"] != "watch")]
            rows = rows if len(rows) else S[S["ticker"] == t]
            ev = _su_evidence(t, rows, f, ab, led)
            cau = su_cautions(t, best, f, mc, today)
            mk = [str(x).split(":", 1)[1] for x in rows["ledger_id"] if str(x).startswith("macd:")]
            if mk and len(favored) < len(MC_SETUPS) and not any(k_ in favored for k_ in mk):
                cau.append("Today's MACD regime filter doesn't favor this MACD setup (see the note below).")
            plan = su_plan(best, mc, risk_pct, bankroll, f)
            if (rows["family"] == "EP 9M").any():                # Stockbee's own habits for an EP
                plan.append("Taken as an EP 9M: Stockbee expects most of the move in the first 3 to 5 days, so take some "
                            "off into that strength and trail the rest; the stop is the EP day's low.")
                if not catalyst.get(t):
                    cau.append("EP 9M with no catalyst in the headlines: Stockbee rates a volume spike without news lower. "
                               "Check what drove it.")
            card = su_card_html(t, best, rows, f, cats.get(t) or {}, catalyst.get(t, ""), heads.get(t), plan, cau, ev)
            d_f = bars.get(t)
            live_row = None
            if B["live"] and t in D.index:
                r_ = D.loc[t]
                live_row = {k: (None if not np.isfinite(_n(r_.get(k), np.nan)) else float(r_.get(k)))
                            for k in ("open", "high", "low", "last", "prev_close", "volume")}
            lv = _su_levels(d_f, live_row, today, best)
            cc = st.columns([1.35, 1])
            with cc[0]:
                md(card)
            with cc[1]:
                if len(lv):
                    show_df(lv, height=min(480, 38 + 35 * len(lv)), column_config={
                        "price": N_(format="%.2f"), "vs_last": N_("vs last", format="percent")})
            if chart_first and i == 0 and d_f is not None and len(d_f) > 30:
                lv_c = lv[lv["side"] != "plan"] if len(lv) else lv
                pch, vch = brief_candles(d_f, live_row, lv_c, today)
                md(_nc_legend([("up day", NC_A, "box"), ("down day", C_RED, "box"), ("21-day EMA", NC_B, "line"),
                               ("50-day", NC_MA200, "line"), ("prior close, prior high, 52-week high", C_MUTED, "dash")]))
                show_chart(_alt(pch.properties(title=f"{t}: last six months, daily"), 280))
                show_chart(_alt(vch, 80))

    sec("Today's focus: setups that fired or triggered on the last bar")
    if len(act):
        _cards(act.head(SU_TODAY_N), True)
    else:
        note("Nothing fired or triggered today. The names setting up are below.")
    sec(f"This week's potential focus: set up in the last five sessions, trigger within {SU_NEAR_PCT:g}%")
    if len(wk):
        _cards(wk.head(SU_WEEK_N), True)
    else:
        note("Nothing is set up within reach of its trigger.")
    note(f"MACD regime filter: {fav_why}")

    # ---- best names by scan, in the Brief's table format
    sec("Best names by scan")
    tape_cols = ["move", "gap", "vs_vwap", "rvol", "ep_tier", "down_tier", "IBD", "composite", "industry", "bc_earn", "adr_p",
                 "group_read"]
    F = F.assign(adr_p=adr_s, group_read=ga_txt.reindex(F.index).fillna("") if len(ga_txt) else "")

    def _table(rows: pd.DataFrame, fam_col: bool) -> None:
        if rows.empty:
            note("No names from this scan pass the gate.")
            return
        T_ = rows.copy()
        tp = F.reindex(T_["ticker"])
        for c_ in tape_cols:
            T_[c_] = tp[c_].to_numpy() if c_ in tp else np.nan
        T_["catalyst"] = T_["ticker"].map(catalyst).fillna("")
        T_["headline"] = T_["ticker"].map(lambda t: (heads.get(t) or {}).get("title", "") if heads.get(t) else "")
        be = pd.to_datetime(T_["bc_earn"], errors="coerce")
        T_["earn_d"] = (be - pd.Timestamp(today)).dt.days.where(lambda x: (x >= 0) & (x <= 60))
        T_["status"] = T_["status"].map(SU_STATUS)
        cols = (["ticker"] + (["family"] if fam_col else []) + ["status", "signal", "score", "trigger", "stop", "risk_pct",
                "to_trig", "move", "gap", "vs_vwap", "rvol", "adr_p", "ep_tier", "down_tier", "IBD", "composite", "group_read",
                "industry", "catalyst", "earn_d", "why", "headline"])
        T_ = T_[cols]
        for c_ in ("ep_tier", "down_tier", "catalyst", "headline", "group_read"):
            if not T_[c_].fillna("").astype(str).str.strip().astype(bool).any():
                T_ = T_.drop(columns=c_)
        show_df(T_, height=min(620, 40 + 35 * len(T_)), column_config={
            "family": st.column_config.TextColumn("scan", width=180), "status": st.column_config.TextColumn(width=120),
            "signal": st.column_config.TextColumn(width="medium"), "score": N_(format="%.0f"),
            "why": st.column_config.TextColumn("why", width="large"), "trigger": N_(format="%.2f"), "stop": N_(format="%.2f"),
            "risk_pct": N_("risk %", format="%.1f"), "to_trig": N_("to trigger %", format="%+.1f"),
            "move": N_("move", format="percent"), "gap": N_(format="percent"), "vs_vwap": N_("vs VWAP", format="percent"),
            "rvol": N_("rel vol", format="%.1fx"), "ep_tier": st.column_config.TextColumn("EP tier", width=90),
            "down_tier": st.column_config.TextColumn("breakdown", width=90), "IBD": N_("RS", format="%.0f"),
            "composite": N_(format="%.0f"), "headline": st.column_config.TextColumn(width="large"),
            "earn_d": N_("earnings in (days)", format="%.0f"), "adr_p": N_("ADR %", format="%.1f"),
            "group_read": st.column_config.TextColumn("group / R:R", width="medium")})

    tabs = st.tabs(list(fams_on) + ["All scans"])
    for i, fam in enumerate(fams_on):
        with tabs[i]:
            R_ = S[S["family"] == fam].assign(_st=lambda d_: d_["status"].map(SU_STATUS_RANK))
            R_ = R_.sort_values(["_st", "score"], ascending=[True, False]).drop(columns="_st").head(SU_TABLE_N)
            n_today = int(S[(S["family"] == fam) & S["status"].isin(["today", "trig"])]["ticker"].nunique())
            n_week = int(S[(S["family"] == fam) & (S["status"] == "week")]["ticker"].nunique())
            note(f"{fam}: {n_today} fired or triggered today, {n_week} setting up, "
                 f"{int((S['family'] == fam).sum())} in all. Sorted by status, then score.")
            _table(R_, False)
    with tabs[-1]:
        A_ = Rk.reset_index().rename(columns={"index": "ticker"})
        A_ = A_.rename(columns={A_.columns[0]: "ticker"})
        A_["family"] = [" + ".join(v) if isinstance(v, list) and v else f_ for v, f_ in zip(A_["families"], A_["family"])]
        note("One row per name, its best setup first; the scan column lists every scan it is on (confluence).")
        _table(A_.head(SU_TABLE_N * 2), True)
    d1, d2 = st.columns(2)
    d1.download_button("Download setups (CSV)", S.to_csv(index=False), "brief_setups.csv", "text/csv", key="su_dl")
    d2.download_button(f"Watchlist ({min(len(Rk[Rk['status'] != 'watch']), 60)})",
                       "\n".join(Rk[Rk["status"] != "watch"].index[:60]), "brief_setups.txt", "text/plain", key="su_wl")
    with st.expander("How the setups tab works"):
        st.markdown(SU_GUIDE)


def su_group_read(cfg, ab, Rk: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Brief > Setups: points (+1 leading group, +1 asymmetric now, -1 extended), card badges and a short table text."""
    pts = pd.Series(0, index=Rk.index, dtype=float)
    badges = pd.Series([[] for _ in range(len(Rk))], index=Rk.index, dtype=object)
    txt = pd.Series("", index=Rk.index, dtype=object)
    S_ = ga_lab_state(cfg, ab)
    if S_ is None or Rk.empty:
        return pts, badges, txt
    latest = memo(("ga_latest", id(S_)), lambda: ga_name_table(S_, only_leading=False))
    gt = memo(("ga_gt", id(S_)), lambda: ga_group_table(S_))
    grank = dict(zip(gt["group"], gt["rank"])) if len(gt) else {}
    gpct = S_["group_pct"].iloc[-1]
    for t in Rk.index:
        p_, b_ = ga_brief_points(t, latest)
        if t not in set(latest["ticker"]):                 # not an RS leader: still credit a leading group
            g_ = S_["groups"].get(t)
            if g_ is not None and np.isfinite(_n(gpct.get(t), np.nan)) and gpct.get(t) > 1 - S_["top_pct"] + 1e-12:
                p_, b_ = 1, [f"Leading group #{grank.get(g_, 0)}"]
        pts[t], badges[t] = p_, b_
        txt[t] = " · ".join(b_)
    return pts, badges, txt
