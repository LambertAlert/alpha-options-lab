"""Market > Price action (LBR desk, Trend systems) tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_GREEN, C_MUTED, C_RED, EXP_LADDER, HERE, UNIVERSE_DAYS, _alt, _esc, _exp_growth, _exp_hist, _n,
    binary_shrink, expectancy_map, expectancy_stats, get_bars, hero_html, kpi_html, kpi_row, lbr_events, lbr_frame,
    lbr_snapshot, md, memo, note, open_at_once, pct, r_path_stats, sec, show_chart, show_df, simulate_dated, warnbox,
    wilson,
)


# ═══════════════════════════════════════════════════════════════════════════
#  LBR DESK  (educational reconstruction of Linda Bradford Raschke's public rules)
#  Ported from lbr_outlook_dashboard.py. Changes vs that script:
#    * 2-4 day rhythm labels were inverted: 2-4 days off a relative LOW is when the
#      rally "looks good" (her sell time); 2-4 days off a relative HIGH is the buy
#      time. Sell rule S1 now follows the corrected labels (and agrees with Taylor).
#    * "3 small ranges" = three ranges each under 0.75 ATR (was: under 1 ATR, which
#      fires on most quiet weeks and inflated the armed-setup count).
#    * Turtle Soup requires the prior 20-day extreme to be at least 4 sessions old
#      (Connors & Raschke, Street Smarts).
#    * 80-20 is split into "armed" (one-sided prior candle) and "triggered" (today
#      traded through the prior extreme and closed back inside).
#    * Signals score completed bars; the color board uses the live (partial) bar.
#    * Futures come from Yahoo; with Massive the desk can run on ETF proxies.
# ═══════════════════════════════════════════════════════════════════════════

LBR_DESK = [  # yahoo future, ETF proxy (Massive), name, group, sleeve
    ("ES=F", "SPY", "S&P", "index", "PC1"), ("NQ=F", "QQQ", "Nasdaq", "index", "PC2"),
    ("RTY=F", "IWM", "Russell", "index", "PC2"), ("YM=F", "DIA", "Dow", "index", "PC2"),
    ("GC=F", "GLD", "Gold", "metal", "PC3"), ("SI=F", "SLV", "Silver", "metal", "PC3"),
    ("HG=F", "CPER", "Copper", "metal", "PC2"), ("CL=F", "USO", "Crude", "energy", "PC2"),
    ("RB=F", "UGA", "Unleaded", "energy", "PC2"), ("NG=F", "UNG", "NatGas", "energy", "PC2"),
    ("ZB=F", "TLT", "Bonds", "rate", "PC3"), ("ZN=F", "IEF", "10Y", "rate", "PC3"),
    ("ZC=F", "CORN", "Corn", "grain", "PC2"), ("ZW=F", "WEAT", "Wheat", "grain", "PC2"),
    ("6E=F", "FXE", "EuroFX", "fx", "PC2"), ("6J=F", "FXY", "Yen", "fx", "PC2"),
    ("6M=F", None, "Peso", "fx", "PC2"), ("DX-Y.NYB", "UUP", "Dollar", "fx", "PC3"),
]


LBR_RS = ["SPY", "QQQ", "IWM", "SMH", "XLE", "XLF", "XLK", "GLD", "TLT", "USO", "UUP", "EWW", "IBM", "DE"]


LBR_TAPE_FILE = HERE / "data" / "lbr_tape.csv"


def lbr_board_cell(df_live: pd.DataFrame) -> Tuple[float, str]:
    """% off today's open from the live (possibly partial) bar."""
    r = df_live.iloc[-1]
    return (float(r["close"]) / float(r["open"]) - 1) * 100, df_live.index[-1].strftime("%Y-%m-%d")


def lbr_scoreboard(frames: Dict[str, pd.DataFrame], horizon: int = 3, barrier_atr: float = 1.0,
                   entry: str = "next_open") -> pd.DataFrame:
    """Event study: for every setup, did price reach +barrier ATR (in the setup's
    direction) before -barrier ATR within `horizon` sessions? Baseline is every
    day in the same direction. Pooled across instruments."""
    rows = []
    for sym, df in frames.items():
        if len(df) < 80:
            continue
        f = lbr_frame(df)
        ev = lbr_events(f)
        o, h, l, c, atr = (f[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr"))
        n = len(f)
        E = np.r_[o[1:], np.nan] if entry == "next_open" else c.copy()
        res = np.full((n, 2), np.nan)        # [long outcome, short outcome] in ATR units
        first = np.zeros((n, 2))             # +1 target first, -1 stop first, 0 neither
        for t in range(30, n - horizon - 1):
            e, a = E[t], atr[t]
            if not (np.isfinite(e) and np.isfinite(a) and a > 0):
                continue
            for d_i, d in enumerate((1, -1)):
                tgt, stp, out = e + d * barrier_atr * a, e - d * barrier_atr * a, 0
                for k in range(t + 1, t + 1 + horizon):
                    hit_s = (l[k] <= stp) if d == 1 else (h[k] >= stp)
                    hit_t = (h[k] >= tgt) if d == 1 else (l[k] <= tgt)
                    if hit_s:
                        out = -1
                        break
                    if hit_t:
                        out = 1
                        break
                first[t, d_i] = out
                res[t, d_i] = d * (c[t + horizon] - e) / a
        ok = np.isfinite(res[:, 0])
        for col in ev.columns:
            if col == "nr_contraction":      # direction-free: not scored as a long or short
                continue
            sig = ev[col].to_numpy()
            for d_i, d in enumerate((1, -1)):
                m = ok & (sig == d)
                for t in np.flatnonzero(m):
                    rows.append((col, "long" if d == 1 else "short", sym, t, first[t, d_i], res[t, d_i]))
        for d_i, d in enumerate((1, -1)):
            for t in np.flatnonzero(ok):
                rows.append(("baseline (every day)", "long" if d == 1 else "short", sym, t, first[t, d_i], res[t, d_i]))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["setup", "side", "symbol", "t", "first", "ret_atr"])
    out = []
    for (setup, side), g in df.groupby(["setup", "side"]):
        win, loss = int((g["first"] == 1).sum()), int((g["first"] == -1).sum())
        resolved = win + loss
        p = win / resolved if resolved else np.nan
        f_raw, k, f_s = binary_shrink(p, 1.0, resolved) if resolved >= 5 and np.isfinite(p) else (0.0, 0.0, 0.0)
        lo_, hi_ = wilson(win, resolved) if resolved else (np.nan, np.nan)
        out.append({"setup": setup, "side": side, "events": len(g), "instruments": g["symbol"].nunique(),
                    "p_target_first": p, "ci_lo": lo_, "ci_hi": hi_, "p_neither": float((g["first"] == 0).mean()),
                    "mean_ret_atr": float(g["ret_atr"].mean()), "kelly_risk": f_s, "kelly_shrink": k})
    tab = pd.DataFrame(out)
    base = tab[tab["setup"].str.startswith("baseline")].set_index("side")["p_target_first"]
    tab["lift_vs_baseline"] = tab["p_target_first"] - tab["side"].map(base)
    return tab.sort_values(["setup", "side"]).reset_index(drop=True)


def load_lbr_tape() -> pd.DataFrame:
    try:
        return pd.read_csv(LBR_TAPE_FILE)
    except Exception:
        return pd.DataFrame(columns=["date", "market", "note"])


def save_lbr_tape(df: pd.DataFrame) -> None:
    LBR_TAPE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = LBR_TAPE_FILE.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, LBR_TAPE_FILE)


# ═══════════════════════════════════════════════════════════════════════════
#  TREND SYSTEMS  (Market > Price action > Trend systems; entries also feed the Setup ledger's Trend family)
#  Richard Dennis's Turtles (Market Wizards; rules as published in Curtis Faith's "Way of the Turtle" and restated in
#  the MQL5 "Original Turtle Trading Rules" article): N = 20-day Wilder average of true range. System 1 buys a break
#  of the prior 20-day high and exits on a break of the prior 10-day low; System 2 uses 55 and 20 days. Every unit
#  starts with a stop 2N from its entry; there is no profit target. System 1 skips a breakout when the previous
#  System 1 breakout (taken or not) was a winner. Pyramiding (a unit per N/2 to four) is left out: one unit per
#  signal keeps every trade in R = 2N.
#  Ed Seykota (Market Wizards): trend following by computer, losses cut, winners ridden, bets kept small. His
#  published accounts describe exponential-average crossover systems; the reconstruction here buys a fast EMA crossing
#  above a slow one at the next open, exits at the next open after it crosses back, with a stop k ATR under the entry
#  (defaults 20/200 and 3 ATR, as in the MQL5 reconstruction; the lengths are inputs, not his settings).
#  Shorts use the same code on the price series turned upside down (high <-> -low), so the rules mirror exactly.
#  Daily bars can't order a day's high and low: a stop or exit level touched intraday fills there (or at the open on a
#  gap through it), and on the entry day only a close under the stop counts.
# ═══════════════════════════════════════════════════════════════════════════

TREND_SYSTEMS = {"turtle1": "Turtle System 1 (Dennis): 20-day breakout, 10-day exit",
                 "turtle2": "Turtle System 2 (Dennis): 55-day breakout, 20-day exit",
                 "seykota": "EMA crossover (Seykota-style), ATR stop"}


TREND_SHORT = {"turtle1": "Turtle S1", "turtle2": "Turtle S2", "seykota": "EMA cross"}


TREND_DEFAULTS = {"tr_fast": 20, "tr_slow": 200, "tr_k": 3.0, "tr_cost": 10.0, "tr_filter": True}


def trend_n(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 20) -> np.ndarray:
    """Turtle N: Wilder's n-day average of true range, (19 N + TR) / 20, seeded with the first n-day mean."""
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    tr[0] = h[0] - l[0]
    out = np.full(len(c), np.nan)
    if len(c) < n:
        return out
    out[n - 1] = np.nanmean(tr[:n])
    for t in range(n, len(c)):
        out[t] = (out[t - 1] * (n - 1) + tr[t]) / n if np.isfinite(tr[t]) else out[t - 1]
    return out


def _roll_ext(x: np.ndarray, n: int, want_max: bool) -> np.ndarray:
    """Extreme of the n bars before each bar (excludes the bar itself)."""
    s = pd.Series(x)
    r = s.rolling(n, min_periods=n).max() if want_max else s.rolling(n, min_periods=n).min()
    return r.shift(1).to_numpy(float)


def trend_trades(df: pd.DataFrame, system: str, side: int = 1, fast: int = 20, slow: int = 200, k_atr: float = 3.0,
                 cost_bp: float = 10.0, s1_filter: bool = True) -> pd.DataFrame:
    """Every signal of one trend system on one instrument, traded one at a time (a new entry only after the last exit).
    R = profit / initial risk (2N for the Turtles, k ATR for the crossover) after round-trip costs. 'taken' is False for
    System 1 breakouts skipped by the last-breakout filter (their outcome still decides the next one). A trade still
    running at the last bar is marked open at the last close."""
    d = df.dropna(subset=["open", "high", "low", "close"])
    cols = ["entry_i", "exit_i", "entry_date", "exit_date", "side", "entry", "exit", "stop", "risk", "r", "taken", "open", "how"]
    if len(d) < 80:
        return pd.DataFrame(columns=cols)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    if side < 0:
        o, h, l, c = -o, -l, -h, -c
    n = len(c)
    N = trend_n(h, l, c, 20)
    Np = np.r_[np.nan, N[:-1]]
    cost = 2.0 * cost_bp / 1e4
    rows = []

    def add(e, x, fill, px, stop, risk, how, op, taken=True):
        r_ = (px - fill) / risk - cost * abs(fill) / risk
        rows.append({"entry_i": e, "exit_i": x, "entry_date": d.index[e], "exit_date": d.index[x], "side": side,
                     "entry": side * fill, "exit": side * px, "stop": side * stop, "risk": risk, "r": r_, "taken": taken,
                     "open": op, "how": how})
        return r_

    if system in ("turtle1", "turtle2"):
        en, xn = (20, 10) if system == "turtle1" else (55, 20)
        hp, lp = _roll_ext(h, en, True), _roll_ext(l, xn, False)
        brk = np.flatnonzero(np.isfinite(hp) & (h > hp) & np.isfinite(Np))
        i, last_r = 0, None
        while True:
            k = np.searchsorted(brk, i)
            if k >= len(brk):
                break
            e = int(brk[k])
            lvl = hp[e]
            fill = o[e] if o[e] > lvl else lvl
            risk = 2.0 * Np[e]
            if not np.isfinite(risk) or risk <= 0:
                i = e + 1
                continue
            stop = fill - risk
            if c[e] <= stop:
                x, px, how, op = e, c[e], "stop", False
            else:
                lv = np.fmax(stop, lp[e + 1:])
                hit = l[e + 1:] <= lv
                if hit.any():
                    j = int(np.argmax(hit))
                    x = e + 1 + j
                    px = min(o[x], lv[j])
                    how, op = ("stop" if lv[j] <= stop else f"{xn}-day exit"), False
                else:
                    x, px, how, op = n - 1, c[-1], "open", True
            take = not (s1_filter and system == "turtle1" and last_r is not None and last_r > 0)
            r_ = add(e, x, fill, px, stop, risk, how, op, take)
            if op:
                break
            last_r = r_
            i = x + 1
    elif system == "seykota":
        ef = pd.Series(c).ewm(span=fast, adjust=False).mean().to_numpy()
        es = pd.Series(c).ewm(span=slow, adjust=False, min_periods=slow).mean().to_numpy()
        ok = np.isfinite(es) & np.r_[False, np.isfinite(es[:-1])]
        efp, esp = np.r_[np.nan, ef[:-1]], np.r_[np.nan, es[:-1]]
        up = np.flatnonzero(ok & (ef > es) & (efp <= esp))
        dn = ok & (ef < es) & (efp >= esp)
        i = 0
        while True:
            k = np.searchsorted(up, i)
            if k >= len(up):
                break
            sday = int(up[k])
            e = sday + 1
            if e >= n:
                break
            risk = k_atr * N[sday]
            if not np.isfinite(risk) or risk <= 0:
                i = sday + 1
                continue
            fill = o[e]
            stop = fill - risk
            sh = np.flatnonzero(l[e:] <= stop)
            cd = np.flatnonzero(dn[e:])
            s_at = e + int(sh[0]) if len(sh) else None
            c_at = e + int(cd[0]) if len(cd) else None
            if s_at is not None and (c_at is None or s_at <= c_at):
                x, px, how, op = s_at, (stop if s_at == e else min(o[s_at], stop)), "stop", False
            elif c_at is not None and c_at + 1 < n:
                x, px, how, op = c_at + 1, o[c_at + 1], "cross back", False
            else:
                x, px, how, op = n - 1, c[-1], "open", True
            add(e, x, fill, px, stop, risk, how, op)
            if op:
                break
            i = x
    return pd.DataFrame(rows, columns=cols)


def trend_run(frames: Dict[str, pd.DataFrame], systems: List[str], sides: List[int], prm: Dict[str, Any]) -> pd.DataFrame:
    """Every system x side x instrument; one row per trade."""
    parts = []
    for tk, df in frames.items():
        for sysk in systems:
            for sd in sides:
                t = trend_trades(df, sysk, sd, int(prm["tr_fast"]), int(prm["tr_slow"]), float(prm["tr_k"]),
                                 float(prm["tr_cost"]), bool(prm["tr_filter"]))
                if len(t):
                    parts.append(t.assign(ticker=tk, system=sysk))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def trend_now(df: pd.DataFrame, trades: pd.DataFrame, system: str, side: int, prm: Dict[str, Any]) -> Dict[str, Any]:
    """Where the system stands on the last bar: in a trade (entry, stop, exit level) or flat (the entry trigger)."""
    d = df.dropna(subset=["open", "high", "low", "close"])
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    N = trend_n(h, l, c, 20)
    last = float(c[-1])
    out = {"N": float(N[-1]), "close": last, "state": "flat", "entry": np.nan, "stop": np.nan, "exit_lvl": np.nan,
           "trigger": np.nan, "since": None, "r_now": np.nan}
    t = trades[(trades["system"] == system) & (trades["side"] == side)] if len(trades) else trades
    if len(t) and bool(t["open"].iloc[-1]):
        r = t.iloc[-1]
        out.update({"state": "LONG" if side > 0 else "SHORT", "entry": r["entry"], "stop": r["stop"], "since": r["entry_date"],
                    "r_now": r["r"]})
    if system in ("turtle1", "turtle2"):
        en, xn = (20, 10) if system == "turtle1" else (55, 20)
        hi_n, lo_n = float(np.max(h[-en:])), float(np.min(l[-en:]))
        hi_x, lo_x = float(np.max(h[-xn:])), float(np.min(l[-xn:]))
        if out["state"] == "flat":
            out["trigger"] = hi_n if side > 0 else lo_n
        else:
            out["exit_lvl"] = max(lo_x, out["stop"]) if side > 0 else min(hi_x, out["stop"])
    else:
        cs = pd.Series(c)
        ef = float(cs.ewm(span=int(prm["tr_fast"]), adjust=False).mean().iloc[-1])
        es = float(cs.ewm(span=int(prm["tr_slow"]), adjust=False).mean().iloc[-1])
        out["fast"], out["slow"] = ef, es
        if out["state"] != "flat":
            out["exit_lvl"] = out["stop"]
    return out


LBR_CSS = """
<style>
.lbr-board{display:grid;grid-template-columns:repeat(auto-fill,minmax(108px,1fr));gap:6px;margin:.3rem 0 1rem 0;}
.lbr-sq{padding:.5rem .55rem;min-height:4.6rem;display:flex;flex-direction:column;justify-content:space-between;
  border:1px solid rgba(245,166,35,.08);}
.lbr-sq b{font-family:var(--display);font-size:.58rem;letter-spacing:.1em;color:#ede8d9;}
.lbr-sq span{font-family:var(--mono);font-size:1rem;color:#ede8d9;}
.lbr-sq em{font-style:normal;font-family:var(--mono);font-size:.6rem;color:rgba(237,232,217,.75);}
.lcard{background:var(--panel);border:1px solid var(--border2);padding:.8rem .9rem;margin-bottom:.75rem;}
.lcard-hd{display:flex;justify-content:space-between;align-items:flex-start;gap:.6rem;}
.lcard-t{font-family:var(--display);font-size:.8rem;font-weight:700;color:var(--text);letter-spacing:.06em;}
.lcard-m{font-family:var(--mono);font-size:.66rem;color:var(--muted);margin-top:.15rem;}
.lcard-p{font-family:var(--mono);font-size:.95rem;padding:.35rem .55rem;color:#ede8d9;}
.lchips{display:flex;flex-wrap:wrap;gap:.3rem;margin:.5rem 0;}
.lchip{font-family:var(--display);font-size:.48rem;letter-spacing:.12em;padding:.22rem .4rem;border:1px solid var(--border);color:var(--muted);}
.lchip.up{border-color:var(--green);color:var(--green);} .lchip.dn{border-color:var(--red);color:var(--red);}
.lchip.bal{border-color:var(--accent);color:var(--accent);} .lchip.pc{color:var(--accent);}
.lcard-s{font-family:var(--mono);font-size:.74rem;line-height:1.5;color:var(--text);margin:.2rem 0 .5rem 0;}
.lcard dl{display:grid;grid-template-columns:4.8rem 1fr;gap:.15rem .5rem;margin:0;font-family:var(--mono);font-size:.68rem;}
.lcard dt{color:var(--muted);} .lcard dd{margin:0;color:var(--text);}
.lcard ul{margin:.45rem 0 0 0;padding-left:1rem;font-family:var(--mono);font-size:.68rem;color:var(--accent);}
</style>
"""


LBR_RULES = [
    "Game plan before the open. Know the stop (yesterday's high or low, or the swing) before the order.",
    "Environment. ADX(14) at or above 32 and rising: do not fade. Balance (ADX under 20): sell above yesterday's high, buy below yesterday's low.",
    "Taylor count. Buy-day search starts two sessions after a swing high; sell-day two sessions after a swing low. One day earlier in a strong trend.",
    "Profit center. PC1 is the S&P day piece only. PC2 the 1-3 day swing. PC3 the weekly structure. PC4 a modeled fade (80-20, Turtle Soup); otherwise sit.",
    "One entry or one exit. If it works, carry overnight; a gap next morning is the take. If not, scratch. Never average a loser.",
    "Time exit, no price target. Direction, not magnitude. NR7 or three small ranges: skip the first swing.",
    "5-SMA and 3/10 are models, not opinions. Most trades are ordinary; about 1 in 20 makes the month.",
]


LBR_SEED_TAPE = [
    ("2026-10-02", "PESO", "5-SMA model went short; flagged as the rare 1-of-20 large winner."),
    ("2026-10-02", "GC / SI", "240-minute negative continuation to the downside."),
    ("2026-10-01", "Unleaded", "Going for 20-day highs."),
    ("2026-10-01", "GC / DE", "Gold at the first upside level; last swing high or low taken out is what matters. DE back up into a gap."),
]


def _board_color(pct_: float) -> str:
    if pct_ >= 0.80:
        return "#2f7a52"
    if pct_ >= 0.25:
        return "#24503b"
    if pct_ > -0.25:
        return "#22242c"
    if pct_ > -0.80:
        return "#5a2a30"
    return "#8a2f3a"


def _env_kind(env: str) -> str:
    return {"TREND UP": "up", "TREND DOWN": "dn", "BALANCE": "bal"}.get(env, "")


def _lbr_card(r: Dict[str, Any], board_pct: float) -> str:
    chips = "".join(f"<span class='lchip {k}'>{_esc(t)}</span>" for t, k in
                    ((r["env"], _env_kind(r["env"])), (r["pc"], "pc"), (r["sma5_state"], ""), (r["osc_state"], "")))
    rows = [("Taylor", r["taylor"]), ("Rhythm", r["rhythm"]), ("5-SMA", f"{r['sma_streak']:+d} closes, 2d ROC {r['roc2']:+.2f}%"),
            ("Sell", r["sells"][0]), ("Weekly", r["weekly"]),
            ("ADX 14", f"{r['adx']:.1f} {'rising' if r['adx_rising'] else 'falling'}, +DI {r['pdi']:.0f} / -DI {r['mdi']:.0f}"),
            ("Pivots", f"yday H {r['prev_high']:,.2f}, L {r['prev_low']:,.2f}"), ("Gap", f"{r['gap_pct']:+.2f}%"),
            ("Carry", r["carry"]), ("Play", r["play"])]
    dl = "".join(f"<dt>{_esc(a)}</dt><dd>{_esc(b)}</dd>" for a, b in rows)
    ul = "".join(f"<li>{_esc(s)}</li>" for s in r["setups"]) or "<li>none armed</li>"
    return (f"<div class='lcard'><div class='lcard-hd'><div><div class='lcard-t'>{_esc(r['name'])} "
            f"<span class='lcard-m'>{_esc(r['symbol'])}</span></div><div class='lcard-m'>{_esc(r['date'])}, close {r['close']:,.2f}</div></div>"
            f"<div class='lcard-p' style='background:{_board_color(board_pct)}'>{board_pct:+.2f}%</div></div>"
            f"<div class='lchips'>{chips}</div><div class='lcard-s'>{_esc(r['sentence'])}</div><dl>{dl}</dl><ul>{ul}</ul></div>")


def render_lbr(cfg, uni_bars: Dict[str, pd.DataFrame], snap: Optional[pd.DataFrame]) -> None:
    md(LBR_CSS)
    src = cfg["source"]
    opts = ["futures", "proxies"]
    mode = st.radio("Desk instruments", opts, index=0 if src != "massive" else 1, horizontal=True, key="lbr_mode",
                    format_func={"futures": "Futures (Yahoo continuous front month)",
                                 "proxies": f"ETF proxies ({src})"}.get)
    if mode == "futures":
        desk = [(fut, name, grp, pc) for fut, _, name, grp, pc in LBR_DESK]
        fsrc = "demo" if src == "demo" else "yahoo"
    else:
        desk = [(etf, name, grp, pc) for _, etf, name, grp, pc in LBR_DESK if etf]
        fsrc = src
    rs = [(t, t, "etf" if t not in ("IBM", "DE") else "stock", "RS") for t in LBR_RS]
    syms = list(dict.fromkeys([d[0] for d in desk] + [r[0] for r in rs]))
    prog = st.progress(0.0, text="Desk")
    done_bars, _ = get_bars(syms, 600, fsrc, cfg["key"], True, prog, "Desk")
    live_bars, _ = get_bars(syms, 600, fsrc, cfg["key"], False, None, "")
    prog.empty()
    rows, boards = [], {}
    for sym, name, grp, pc in desk + rs:
        if sym not in done_bars or len(done_bars[sym]) < 140:
            continue
        try:
            rows.append(memo(("lbr", sym, str(done_bars[sym].index[-1]), len(done_bars[sym])),
                             lambda s=sym, n=name, g=grp, p=pc: lbr_snapshot(s, n, g, p, done_bars[s])))
            boards[sym] = lbr_board_cell(live_bars.get(sym, done_bars[sym]))
        except Exception as e:
            st.caption(f"{sym}: {type(e).__name__}: {e}")
    if not rows:
        warnbox("No desk data. Futures need Yahoo (internet); proxies need the main data source.")
        return
    desk_rows = [r for r in rows if r["sleeve"] != "RS"]
    n_trend = sum(r["env"].startswith("TREND") for r in desk_rows)
    n_bal = sum(r["env"] == "BALANCE" for r in desk_rows)
    n_armed = sum(bool(r["setups"]) for r in desk_rows)
    es = next((r for r in desk_rows if r["sleeve"] == "PC1"), None)
    if es:
        md(hero_html(es["env"], {"TREND UP": C_GREEN, "TREND DOWN": C_RED, "BALANCE": C_ACCENT}.get(es["env"], C_MUTED),
                     f"S&P, the only day-trade market. Route {es['pc']}.", es["sentence"]))
    kpi_row([kpi_html("In trend", n_trend, "ADX >= 30 rising, DI and 20 EMA agree"),
             kpi_html("In balance", n_bal, "ADX under 20: fade the extremes"),
             kpi_html("Armed", n_armed, "instruments with at least one setup"),
             kpi_html("Bar date", desk_rows[0]["date"], "signals use completed bars; the board uses the live bar")])
    if mode == "futures" and src == "massive":
        note("Futures come from Yahoo (Massive Starter has no futures). Continuous front-month series carry roll gaps "
             "that can distort ADX, ATR and swings around expiries.")

    sec("Color board: % off today's open")
    cells = []
    for r in sorted(rows, key=lambda x: boards.get(x["symbol"], (0, ""))[0], reverse=True):
        pct_, _ = boards.get(r["symbol"], (0.0, ""))
        cells.append(f"<div class='lbr-sq' style='background:{_board_color(pct_)}'><b>{_esc(r['name'])}</b>"
                     f"<span>{pct_:+.2f}%</span><em>{_esc(r['sma5_state'])}</em></div>")
    md("<div class='lbr-board'>" + "".join(cells) + "</div>")

    sec("Outlook")
    flt = st.radio("Show", ["armed", "all"], horizontal=True, key="lbr_flt",
                   format_func={"armed": "Armed or routed", "all": "Every instrument"}.get)
    show = [r for r in desk_rows if flt == "all" or r["setups"] or not r["pc"].startswith("SIT")]
    htmls = [_lbr_card(r, boards.get(r["symbol"], (0.0, ""))[0]) for r in show]
    cols = st.columns(2)
    for i, h in enumerate(htmls):
        cols[i % 2].markdown(h, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        sec("5-SMA night sheet")
        def night(r):
            if r["sma_flip"]:
                return "Model flipped " + ("up: long candidate at the open" if r["sma_streak"] > 0 else "down: short or stand aside")
            if abs(r["sma_streak"]) >= 3:
                return "Persistence " + ("long" if r["sma_streak"] > 0 else "short") + ": leave it, check tonight"
            return "No persistence yet"
        ns = pd.DataFrame([{"name": r["name"], "streak": r["sma_streak"], "state": r["sma5_state"], "night action": night(r)}
                           for r in sorted(rows, key=lambda x: x["sma_streak"])])
        show_df(ns, height=360)
    with c2:
        sec("Relative strength 1 / 20 / 120 vs SPY")
        spy = next((r for r in rows if r["symbol"] in ("SPY", "ES=F")), None)
        rsr = []
        for r in rows:
            if not np.isfinite(r["ret_120"]) or spy is None:
                continue
            e20, e120 = r["ret_20"] - spy["ret_20"], r["ret_120"] - spy["ret_120"]
            job = ("momentum leader" if e120 > 0 and e20 > 0 else "leader on a pullback: 5-SMA check" if e120 > 0 else
                   "laggard bounce: not the RS book" if e20 > 0 else "laggard")
            rsr.append({"name": r["name"], "1d %": r["ret_1"], "20d excess %": e20, "120d excess %": e120, "job": job})
        show_df(pd.DataFrame(rsr).sort_values("120d excess %", ascending=False), height=360,
                column_config={k: st.column_config.NumberColumn(format="%+.2f") for k in ("1d %", "20d excess %", "120d excess %")})

    sec("Setup scoreboard: do these rules carry an edge here?")
    c = st.columns(5)
    scope = c[0].radio("Scope", ["desk", "universe"], key="lbr_scope",
                       format_func={"desk": "Desk instruments", "universe": "Stock universe (top composite)"}.get)
    n_u = c[1].slider("Universe names", 20, 300, 100, 20, key="lbr_nu", disabled=scope == "desk")
    hz = c[2].selectbox("Horizon (sessions)", [1, 2, 3, 5], index=2, key="lbr_h")
    bar = c[3].selectbox("Target / stop (ATR)", [0.5, 1.0, 1.5], index=1, key="lbr_b")
    ent = c[4].radio("Entry", ["next_open", "signal_close"], key="lbr_e",
                     format_func={"next_open": "Next open", "signal_close": "Signal close"}.get)
    if st.button("Score the setups"):
        if scope == "desk":
            frames = {s: done_bars[s] for s, *_ in desk if s in done_bars}
        else:
            names = (list(snap["composite"].dropna().sort_values(ascending=False).index[:n_u]) if snap is not None
                     else list(uni_bars)[:n_u])
            frames = {s: uni_bars[s] for s in names if s in uni_bars}
        with st.spinner(f"Scoring {len(frames)} instruments"):
            st.session_state["lbr_score"] = {"tab": lbr_scoreboard(frames, int(hz), float(bar), ent),
                                             "meta": f"{scope}, {len(frames)} instruments, {hz}-session horizon, "
                                                     f"{bar} ATR target and stop, entry {ent.replace('_', ' ')}"}
    sc = st.session_state.get("lbr_score")
    if sc and len(sc["tab"]):
        note(sc["meta"])
        P = st.column_config.NumberColumn
        show_df(sc["tab"], column_config={
            "p_target_first": P("P(target first)", format="percent"), "ci_lo": P("95% lo", format="percent"),
            "ci_hi": P("95% hi", format="percent"), "p_neither": P("neither", format="percent"),
            "mean_ret_atr": P("mean close-out (ATR)", format="%+.3f"), "lift_vs_baseline": P("lift", format="%+.3f"),
            "kelly_risk": P("Kelly risk (shrunk)", format="percent"), "kelly_shrink": P("shrink", format="%.2f")})
        note("Each setup's hit rate is compared with taking the same side on every day. Lift near zero means the rule "
             "adds nothing over a random entry here. Kelly risk is the share of bankroll to risk per trade for a "
             "symmetric 1:1 bracket, after the Baker-McHale shrink; most rules will not earn one. Events overlap and "
             "eight rules are tested at once, so treat small lifts as noise.")
    else:
        note("Runs every rule on history and measures whether price reached the target before the stop. "
             "This is the step the original desk skipped: it turns the rules into numbers Kelly can size.")

    with st.expander("How a day is read (her public rules)"):
        md("<ol class='note'>" + "".join(f"<li>{_esc(x)}</li>" for x in LBR_RULES) + "</ol>")
    with st.expander("Five sell rules, every desk instrument"):
        show_df(pd.DataFrame([{"name": r["name"], "box position": r["box_pos"], "sell rules": " | ".join(r["sells"])}
                              for r in desk_rows]),
                column_config={"box position": st.column_config.NumberColumn(format="percent")})
    with st.expander("Public tape: your notes on her posts"):
        tape = load_lbr_tape()
        if tape.empty:
            tape = pd.DataFrame(LBR_SEED_TAPE, columns=["date", "market", "note"])
        edited = st.data_editor(tape, num_rows="dynamic", key="lbr_tape_ed", hide_index=True)
        if st.button("Save tape"):
            save_lbr_tape(edited)
            st.caption(f"Saved {len(edited)} rows to {LBR_TAPE_FILE.name}.")
    note("Educational reconstruction of Linda Raschke's public framework (Street Smarts; The New Market Wizards; "
         "TraderLion sessions). Not her book, not a live signal, not affiliated.")


TREND_POINT_VALUE = {"ES=F": 50, "NQ=F": 20, "RTY=F": 50, "YM=F": 5, "GC=F": 100, "SI=F": 5000, "HG=F": 25000, "CL=F": 1000,
                     "RB=F": 42000, "NG=F": 10000, "ZB=F": 1000, "ZN=F": 1000, "ZC=F": 50, "ZW=F": 50, "6E=F": 125000,
                     "6J=F": 12500000, "6M=F": 500000, "DX-Y.NYB": 1000}     # standard contracts; Yahoo grain prices are in cents


TREND_SYS_COLOR = {"Turtle S1": "#5b8dee", "Turtle S2": "#9085e9", "EMA cross": "#c97d1e"}


TREND_GUIDE = """
#### What runs here
* **Turtle System 1 (Richard Dennis)**: buy when price trades above the prior 20-day high; sell when it trades below
  the prior 10-day low; the stop starts 2N under the entry (N = 20-day Wilder average true range). A breakout is skipped
  when the previous System 1 breakout, taken or not, made money: the published filter.
* **Turtle System 2**: 55-day breakout, 20-day exit, same 2N stop, no filter.
* **EMA crossover (Seykota-style)**: buy at the next open after the fast EMA closes above the slow one; sell at the next
  open after it closes back under, or at a stop k ATR under the entry. Seykota describes exponential-average systems;
  the lengths here are inputs, not his settings.
* **Shorts** run the same rules on the price series turned upside down.

#### How to read it
Trend following wins rarely and big: the expectancy map puts these systems bottom right, and the R histogram shows a
long right tail. The whole edge sits in a few trades, so the share of net R from the best 5% is often above 100%,
losing runs are long, and Kelly with the shrink is small. That is Seykota's "keep bets small" in numbers. The desk
runs on the futures (or ETF proxies) the LBR desk uses; the universe runs on stocks, long only by default. Breakouts in
the Setup ledger (the Trend family) use the same entries with the ledger's own stop, target and time limit, so the two
can be compared.

#### Limits
One unit per signal (no pyramiding), daily bars (a level touched intraday fills there), continuous front-month futures
carry roll gaps, and the stock universe is today's list, so survivorship lifts it.
"""


def _trend_frames(cfg, scope: str, uni_bars: Dict[str, pd.DataFrame], snap: Optional[pd.DataFrame], n_u: int
                  ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str], str]:
    if scope == "desk":
        src = cfg["source"]
        mode = st.session_state.get("lbr_mode", "futures" if src != "massive" else "proxies")
        if mode == "futures":
            pairs, fsrc = [(fut, name) for fut, _, name, _, _ in LBR_DESK], ("demo" if src == "demo" else "yahoo")
        else:
            pairs, fsrc = [(etf, name) for _, etf, name, _, _ in LBR_DESK if etf], src
        got, _ = get_bars([p_[0] for p_ in pairs], UNIVERSE_DAYS, fsrc, cfg["key"], True)
        names = {p_[0]: p_[1] for p_ in pairs}
        return {t: got[t] for t, _ in pairs if t in got}, names, f"desk {mode} ({fsrc})"
    order = (list(snap["composite"].dropna().sort_values(ascending=False).index) if snap is not None and len(snap) else list(uni_bars))
    pick = [t for t in order if t in uni_bars][:int(n_u)]
    return {t: uni_bars[t] for t in pick}, {t: t for t in pick}, f"stock universe, {len(pick)} names"


def trend_summary(T: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per system x side: the distribution of closed, taken trades in R, Kelly, path and overlap."""
    rows = []
    done = T[~T["open"].astype(bool) & T["taken"].astype(bool)] if len(T) else T
    for (sysk, sd), g in done.groupby(["system", "side"], sort=False):
        g = g.sort_values("entry_date")
        r = g["r"].to_numpy(float)
        e = calendar.searchsorted(pd.DatetimeIndex(g["entry_date"]))
        x = calendar.searchsorted(pd.DatetimeIndex(g["exit_date"]))
        rows.append({"key": sysk, "side": sd, "setup": f"{TREND_SHORT[sysk]} {'long' if sd > 0 else 'short'}",
                     "family": TREND_SHORT[sysk], **expectancy_stats(r, n_eff=g["entry_date"].nunique()), **r_path_stats(r),
                     "open": open_at_once(e, x - e + 1), "hold_med": float(np.median(g["exit_i"] - g["entry_i"] + 1)),
                     "names": g["ticker"].nunique()})
    S = pd.DataFrame(rows)
    if len(S):
        S["kelly_trade"] = S["kelly_shrunk"] / S["open"].clip(lower=1).fillna(1)
    return S


def render_trend(cfg, uni_bars: Dict[str, pd.DataFrame], snap: Optional[pd.DataFrame]) -> None:
    sec("Trend systems: Dennis's Turtles and a Seykota-style crossover, each traded with its own exits")
    for k_, v_ in TREND_DEFAULTS.items():
        st.session_state.setdefault(k_, v_)
    c = st.columns([1.6, 1, 1.8, 1.2])
    scope = c[0].radio("Instruments", ["desk", "universe"], key="tr_scope",
                       format_func={"desk": "Desk (as on the LBR desk)", "universe": "Stock universe"}.get)
    n_u = int(c[1].number_input("Universe names", 20, 2000, 200, 20, key="tr_nu", disabled=scope == "desk"))
    systems = c[2].multiselect("Systems", list(TREND_SYSTEMS), default=list(TREND_SYSTEMS), key="tr_sys",
                               format_func=TREND_SYSTEMS.get)
    sides_txt = c[3].radio("Sides", ["long", "both"], key="tr_sides", index=1 if scope == "desk" else 0,
                           format_func={"long": "Long only", "both": "Long and short"}.get)
    with st.expander("System settings"):
        c2 = st.columns(5)
        c2[0].number_input("Fast EMA", 5, 100, step=1, key="tr_fast")
        c2[1].number_input("Slow EMA", 50, 400, step=10, key="tr_slow")
        c2[2].number_input("Crossover stop (ATR)", 1.0, 10.0, step=0.5, key="tr_k")
        c2[3].number_input("Costs (bp per side)", 0.0, 100.0, step=1.0, key="tr_cost")
        c2[4].checkbox("System 1 last-breakout filter", key="tr_filter")
    prm = {k: st.session_state[k] for k in TREND_DEFAULTS}
    if st.button("Run the systems", key="tr_go"):
        if not systems:
            warnbox("Pick at least one system.")
        else:
            frames, names, lab = _trend_frames(cfg, scope, uni_bars, snap, n_u)
            if not frames:
                warnbox(f"No bars loaded for the {lab}. Check the data source in the sidebar, or switch the instruments.")
            sides = [1] if sides_txt == "long" else [1, -1]
            with st.spinner(f"Running {len(systems)} systems on {len(frames)} instruments"):
                T = trend_run(frames, systems, sides, prm)
            cal = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for df in frames.values()]))) if frames else pd.DatetimeIndex([])
            st.session_state["tr_res"] = {"T": T, "frames": frames, "names": names, "label": lab, "prm": dict(prm),
                                          "sides": sides, "systems": list(systems), "cal": cal,
                                          "S": trend_summary(T, cal) if len(T) else pd.DataFrame()}
    res = st.session_state.get("tr_res")
    if not res or res["T"] is None or not len(res["T"]):
        note("Runs each system on every instrument with its own entries and exits (no target, no time limit), one unit "
             "per signal, and scores the trades in R the way the Expectancy & Kelly tab scores ledger setups.")
        with st.expander("How the systems work"):
            st.markdown(TREND_GUIDE)
        return
    T, S = res["T"], res["S"]
    if S.empty:
        warnbox("No closed trades yet: load more history.")
        return
    kc = cfg.get("kelly") or {}
    cal = res["cal"]
    yrs = (cal[-1] - cal[0]).days / 365.25 if len(cal) > 1 else np.nan
    best = S.sort_values("er", ascending=False).iloc[0]
    kpi_row([kpi_html("Instruments", len(res["frames"]), res["label"]),
             kpi_html("Closed trades", f"{int(S['n'].sum()):,}", f"over {yrs:.1f} years" if np.isfinite(yrs) else ""),
             kpi_html("Best expectancy", f"{_n(best['er']):+.2f}R", str(best["setup"]), "good" if _n(best["er"]) > 0 else "bad"),
             kpi_html("Its win rate", pct(best["win"]), f"payoff {_n(best['payoff'], np.nan):.1f}; breakeven {pct(best['be_win'])}"),
             kpi_html("Top 5% of its trades", pct(best["tail5"]) if np.isfinite(_n(best["tail5"], np.nan)) else "n/a",
                      "share of the net R", "warn" if _n(best["tail5"], 0) > 1 else ""),
             kpi_html("Open now", int(T["open"].sum()), "trades running at the last bar")])
    doms = [k for k in TREND_SYS_COLOR if k in set(S["family"])]
    ch = expectancy_map(S, "family", doms, [TREND_SYS_COLOR[k] for k in doms],
                        f"{int((S['margin'] > 0).sum())} of {len(S)} system and side pairs sit above breakeven",
                        "setup", pd.Series(True, index=S.index), 380)
    if ch is not None:
        show_chart(ch)
    P_ = st.column_config.NumberColumn
    cols = {"setup": "System", "n": "Trades", "names": "Instruments", "win": "Win rate", "be_win": "Breakeven win rate",
            "avg_win": "Avg win (R)", "avg_loss": "Avg loss (R)", "payoff": "Payoff ratio", "er": "E[R]", "kelly": "Kelly, full",
            "kelly_shrunk": "Kelly, shrunk", "open": "Open at once", "kelly_trade": "Shrunk Kelly per open trade",
            "tail5": "Top 5% / net R", "big3": "Trades >= 3R", "streak": "Longest losing run", "dd_r": "Worst drawdown (R)",
            "hold_med": "Median hold"}
    show_df(S[list(cols)].rename(columns=cols), column_config={
        "Trades": P_(format="%d"), "Instruments": P_(format="%d"), "Win rate": P_(format="percent"),
        "Breakeven win rate": P_(format="percent"), "Avg win (R)": P_(format="%.2f"), "Avg loss (R)": P_(format="%.2f"),
        "Payoff ratio": P_(format="%.2f"), "E[R]": P_(format="%+.2f"), "Kelly, full": P_(format="percent"),
        "Kelly, shrunk": P_(format="percent"), "Open at once": P_(format="%.1f"), "Shrunk Kelly per open trade": P_(format="percent"),
        "Top 5% / net R": P_(format="percent"), "Trades >= 3R": P_(format="percent"), "Longest losing run": P_(format="%d"),
        "Worst drawdown (R)": P_(format="%.1f"), "Median hold": P_(format="%d")})
    note("R is profit over the initial risk (2N for the Turtles, the ATR stop for the crossover), after costs. Trend systems "
         "should sit bottom right on the map: low win rate, high payoff. Shrunk Kelly per open trade is the stake per "
         "unit when the usual number of positions run together.")

    sec("One system: its distribution of outcomes and its bankroll")
    pick = st.selectbox("System", list(S["setup"]), key="tr_pick")
    row = S[S["setup"] == pick].iloc[0]
    g = T[(T["system"] == row["key"]) & (T["side"] == row["side"]) & ~T["open"].astype(bool) & T["taken"].astype(bool)]
    g = g.sort_values("entry_date")
    r = g["r"].to_numpy(float)
    kf, kt = _n(row["kelly"], 0.0), _n(row["kelly_trade"], 0.0)
    c = st.columns([1, 1, 3])
    f_in = c[0].number_input("Stake per trade, % of equity at the initial stop", 0.01, 25.0,
                             round(max(min(kt if kt > 0 else 0.005, 0.25), 0.0001) * 100, 2), 0.05, key=f"tr_f_{pick}") / 100.0
    lad_on = c[1].checkbox("Drawdown ladder (5% / 8% / 15%)", False, key="tr_lad")
    c1, c2 = st.columns(2)
    with c1:
        show_chart(_exp_hist(g, f"{pick}: wins {pct(row['win'])} of {len(g):,} trades, {_n(row['avg_win']):.2f}R won vs "
                                f"{_n(row['avg_loss']):.2f}R lost"))
    with c2:
        ch = _exp_growth(r, {"full Kelly": kf, "half Kelly": kf / 2, "2x Kelly": 2 * kf, "your stake": f_in},
                         "Growth peaks at Kelly and falls fast past it (Thorp)")
        if ch is not None:
            show_chart(ch)
    sim = simulate_dated(g["entry_date"], g["exit_date"], r, f_in, EXP_LADDER if lad_on else None)
    kpi_row([kpi_html("Compound return", f"{pct(sim['cagr'], 1)} a year" if np.isfinite(_n(sim["cagr"], np.nan)) else f"{sim['final']:.2f}x",
                      f"{sim['final']:.2f}x over {_n(sim['years'], 0):.1f} years"),
             kpi_html("Worst drawdown", pct(sim["maxdd"]), "on one bankroll, marked at exits", "bad" if sim["maxdd"] >= 0.2 else ""),
             kpi_html("Risk open at once", pct(f_in * _n(row["open"], 1), 1), f"stake x {_n(row['open'], 1):.1f} open on average",
                      "bad" if f_in * _n(row["open"], 1) > 0.10 else ""),
             kpi_html("Trades skipped", f"{sim['skipped']:,}", "by the ladder" if lad_on else "ladder off")])
    if len(sim["dates"]):
        eqd = pd.DataFrame({"date": sim["dates"], "equity": sim["path"]})
        ch = alt.Chart(eqd, title="Equity on one bankroll (log scale)").mark_line(color=C_ACCENT, strokeWidth=1.6).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("equity:Q", title="equity (start = 1)", scale=alt.Scale(type="log", domain=[max(1e-3, float(eqd["equity"].min()) * 0.97),
                                                                                                float(eqd["equity"].max()) * 1.03], nice=False)),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("equity:Q", format=".3f")])
        show_chart(_alt(ch, 240))

    sec("Today: where each instrument stands")
    eq_ = float(kc.get("bankroll", 100000.0))
    risk_u = st.columns([1, 4])[0].number_input("Risk per unit at the stop, % of equity", 0.1, 5.0, 1.0, 0.1, key="tr_risk_u") / 100.0
    rows = []
    for tk, df in res["frames"].items():
        tt = T[T["ticker"] == tk]
        st_ = trend_now(df, tt, row["key"], int(row["side"]), res["prm"])
        if not np.isfinite(_n(st_["N"], np.nan)):
            continue
        risk_pts = 2.0 * st_["N"] if row["key"] != "seykota" else float(res["prm"]["tr_k"]) * st_["N"]
        pv = TREND_POINT_VALUE.get(tk, 1.0)
        units = eq_ * risk_u / (risk_pts * pv) if risk_pts > 0 else np.nan
        lvl = st_["trigger"] if st_["state"] == "flat" else st_["exit_lvl"]
        rows.append({"instrument": res["names"].get(tk, tk), "symbol": tk, "state": st_["state"],
                     "since": pd.Timestamp(st_["since"]).date() if st_["since"] is not None else None,
                     "close": st_["close"], "entry": st_["entry"], "level": lvl,
                     "level_is": "entry trigger" if st_["state"] == "flat" and row["key"] != "seykota" else
                                 ("EMA cross" if st_["state"] == "flat" else "exit / stop"),
                     "dist": (lvl / st_["close"] - 1) if np.isfinite(_n(lvl, np.nan)) and st_["close"] else np.nan,
                     "R_now": st_["r_now"], "N": st_["N"], "units": units})
    if rows:
        now = pd.DataFrame(rows)
        now["_o"] = now["state"].map({"LONG": 0, "SHORT": 0}).fillna(1)
        now = now.sort_values(["_o", "dist"], key=lambda x: x.abs() if x.name == "dist" else x).drop(columns="_o")
        show_df(now, height=min(560, 40 + 35 * len(now)), column_config={
            "close": P_(format="%.4g"), "entry": P_(format="%.4g"), "level": P_(format="%.4g"), "dist": P_("distance", format="percent"),
            "R_now": P_("open R", format="%+.2f"), "N": P_(format="%.4g"), "units": P_("units (shares or contracts)", format="%.3g"),
            "level_is": st.column_config.TextColumn("level is")})
        note(f"Units risk {risk_u * 100:.1f}% of ${eq_:,.0f} (the sidebar bankroll) at the initial stop: shares for stocks and "
             "ETFs, standard contracts for futures (point values: ES 50, GC 100, CL 1,000, ...; Yahoo quotes grains in cents; "
             "a fraction of a contract means the micro contract or a smaller unit). "
             "The original Turtles sized one unit so a 1N move was 1% of equity, which puts 2% at the 2N stop.")
    with st.expander("How the systems work"):
        st.markdown(TREND_GUIDE)
