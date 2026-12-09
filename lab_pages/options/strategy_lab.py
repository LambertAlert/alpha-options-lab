"""Options > Strategy lab tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_ACCENT2, C_BLUE, C_GREEN, C_MUTED, C_RED, C_TEXT, UNIVERSE_DAYS, _alt, _clean_ticker, _n, _ncdf,
    bs_call, event_from_term, expectancy_map, expectancy_stats, extract_contract, fetch_chain, get_bars, hero_html,
    kelly_from_returns, kpi_html, kpi_row, md, note, path_scenarios, pct, sec, show_chart, show_df, signal_drift,
    warnbox,
)


# ═══════════════════════════════════════════════════════════════════════════
#  STRATEGY LAB  (Sinclair & Mack: edge first, then the structure that expresses
#  it; Moontower: measure implied vs realized, skew and term, read spreads as odds)
#  Every leg is priced at its own IV from the chain (Black-Scholes, r = q = 0), so
#  the market price is the implied (risk-neutral) view. Each structure's payoff is
#  then evaluated on a physical distribution built from the stock's own history.
#  Edge = expected P&L under the physical distribution, since the price already is
#  the implied expectation.
# ═══════════════════════════════════════════════════════════════════════════

def bs_price(S, K, T, iv, typ):
    c = bs_call(S, K, T, iv)
    return c if typ == "call" else c - S + K


def bs_greeks_full(S, K, T, iv, typ):
    T = max(T, 0.5 / 365)
    iv = max(iv, 0.01)
    sq = iv * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * iv * iv * T) / sq
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    delta = float(_ncdf(d1)) - (0 if typ == "call" else 1)
    gamma = pdf / (S * sq)
    vega = S * pdf * math.sqrt(T) / 100.0              # per vol point
    theta = -S * pdf * iv / (2 * math.sqrt(T)) / 365.0   # per day
    return delta, gamma, vega, theta


class Smile:
    """Per-expiry IV lookup with a quadratic fit in log-moneyness as fallback."""

    def __init__(self, contracts: List[dict], spot: float):
        self.spot = spot
        self.iv: Dict[Tuple[str, str, float], float] = {}
        self.fit: Dict[str, np.ndarray] = {}
        self.dte: Dict[str, int] = {}
        by_exp: Dict[str, List[dict]] = {}
        for c in contracts:
            if c and c["iv"] and c["strike"] and c["dte"] and c["type"] in ("call", "put"):
                self.iv[(c["expiration"], c["type"], c["strike"])] = c["iv"]
                self.dte[c["expiration"]] = c["dte"]
                by_exp.setdefault(c["expiration"], []).append(c)
        for e, legs in by_exp.items():
            otm = [c for c in legs if (c["type"] == "put" and c["strike"] <= spot) or (c["type"] == "call" and c["strike"] >= spot)]
            x = np.array([math.log(c["strike"] / spot) for c in otm])
            y = np.array([c["iv"] for c in otm])
            if len(x) >= 4:
                self.fit[e] = np.polyfit(x, y, 2)
            elif len(y):
                self.fit[e] = np.array([0.0, 0.0, float(np.median(y))])
        self.strikes = {e: sorted({c["strike"] for c in legs}) for e, legs in by_exp.items()}

    def get(self, exp: str, typ: str, K: float) -> float:
        v = self.iv.get((exp, typ, K))
        if v:
            return v
        p = self.fit.get(exp)
        return float(max(0.03, np.polyval(p, math.log(K / self.spot)))) if p is not None else 0.3

    def smooth(self, exp: str, K: float) -> float:
        p = self.fit.get(exp)
        return float(max(0.03, np.polyval(p, math.log(K / self.spot)))) if p is not None else 0.3


def _snap(strikes: List[float], target: float) -> float:
    return min(strikes, key=lambda k: abs(k - target))


def build_structures(sm: Smile, front: str, back: Optional[str]) -> Dict[str, List[Tuple[str, float, int, str]]]:
    """Legs as (type, strike, qty, which expiry). Strikes are placed in units of the
    front expiry's 1-sd move so every name gets comparable structures."""
    S = sm.spot
    T = sm.dte[front] / 365.0
    atm_iv = sm.smooth(front, S)
    sd = S * atm_iv * math.sqrt(T)
    ks = sm.strikes[front]
    k = lambda n: _snap(ks, S + n * sd)
    out = {
        "Long call (ATM)": [("call", k(0), 1, "f")],
        "Bull call spread ATM / +1sd": [("call", k(0), 1, "f"), ("call", k(1), -1, "f")],
        "Bull call spread -0.5sd / ATM": [("call", k(-0.5), 1, "f"), ("call", k(0), -1, "f")],
        "Bull put credit -1.5sd / -0.5sd": [("put", k(-0.5), -1, "f"), ("put", k(-1.5), 1, "f")],
        "Risk reversal -1sd put / +1sd call": [("put", k(-1), -1, "f"), ("call", k(1), 1, "f")],
        "Call ratio 1x2 ATM / +1sd": [("call", k(0), 1, "f"), ("call", k(1), -2, "f")],
        "Long straddle (ATM)": [("call", k(0), 1, "f"), ("put", k(0), 1, "f")],
        "Short strangle ±1sd": [("call", k(1), -1, "f"), ("put", k(-1), -1, "f")],
        "Iron condor ±1sd / ±1.75sd": [("call", k(1), -1, "f"), ("call", k(1.75), 1, "f"),
                                       ("put", k(-1), -1, "f"), ("put", k(-1.75), 1, "f")],
        "Bear put spread ATM / -1sd": [("put", k(0), 1, "f"), ("put", k(-1), -1, "f")],
        "Long call +1sd (Mai, Camillo)": [("call", k(1), 1, "f")],
        "Call backspread: sell ATM, buy 2x +1sd (Bender)": [("call", k(0), -1, "f"), ("call", k(1), 2, "f")],
        "Call butterfly -1sd / ATM / +1sd (Saliba)": [("call", k(-1), 1, "f"), ("call", k(0), -2, "f"), ("call", k(1), 1, "f")],
        "Cash-secured put -0.5sd (Okumus)": [("put", k(-0.5), -1, "f")],
    }
    if back:
        kb = _snap(sm.strikes[back], k(0))
        out["Call calendar (ATM, sell front / buy back)"] = [("call", k(0), -1, "f"), ("call", kb, 1, "b")]
    return {name: legs for name, legs in out.items() if len({(t, s, w) for t, s, _, w in legs}) == len(legs)}


def structure_eval(name: str, legs, sm: Smile, front: str, back: Optional[str], ST: np.ndarray,
                   defined_floor: float = 3.0) -> Dict[str, Any]:
    S = sm.spot
    Tf = sm.dte[front] / 365.0
    Tb = (sm.dte[back] / 365.0) if back else None
    cost = 0.0
    dl = gm = vg = th = 0.0
    for typ, K, q, w in legs:
        exp, T = (front, Tf) if w == "f" else (back, Tb)
        iv = sm.get(exp, typ, K)
        cost += q * float(bs_price(S, K, T, iv, typ))
        d, g, v, t = bs_greeks_full(S, K, T, iv, typ)
        dl, gm, vg, th = dl + q * d, gm + q * g, vg + q * v, th + q * t
    def back_vol(typ, K):
        """Forward vol between the two expiries at this strike, so variance the front
        expiry already contains (an earnings event, say) is not counted twice."""
        vb, vf = sm.get(back, typ, K), sm.get(front, typ, K)
        fv = (vb * vb * Tb - vf * vf * Tf) / max(Tb - Tf, 1 / 365)
        return math.sqrt(max(fv, 0.03 ** 2))

    value = np.zeros_like(ST)
    for typ, K, q, w in legs:
        if w == "f":
            value += q * (np.maximum(ST - K, 0) if typ == "call" else np.maximum(K - ST, 0))
        else:
            value += q * np.asarray(bs_price(ST, K, max(Tb - Tf, 1 / 365), back_vol(typ, K), typ), dtype=float)
    pnl = value - cost
    grid = S * np.exp(np.linspace(-defined_floor, defined_floor, 241) * sm.smooth(front, S) * math.sqrt(Tf))
    gv = np.zeros_like(grid)
    for typ, K, q, w in legs:
        if w == "f":
            gv += q * (np.maximum(grid - K, 0) if typ == "call" else np.maximum(K - grid, 0))
        else:
            gv += q * np.asarray(bs_price(grid, K, max(Tb - Tf, 1 / 365), back_vol(typ, K), typ), dtype=float)
    gpnl = gv - cost
    max_loss = float(-min(gpnl.min(), pnl.min()))
    max_gain = float(max(gpnl.max(), pnl.max()))
    net_short_calls = sum(q for t, _, q, w in legs if t == "call") < 0
    net_short_puts = sum(q for t, _, q, w in legs if t == "put") < 0
    undefined = net_short_calls or (net_short_puts and not any(t == "put" and q > 0 for t, _, q, _ in legs))
    risk = max(max_loss, 1e-6)
    R = pnl / risk
    f, _ = kelly_from_returns(R) if np.isfinite(R).all() else (0.0, 0.0)
    xs = expectancy_stats(R)
    be = []
    sgn = np.sign(gpnl)
    for i in range(len(grid) - 1):
        if sgn[i] != sgn[i + 1] and sgn[i] != 0:
            be.append(float(grid[i] - gpnl[i] * (grid[i + 1] - grid[i]) / (gpnl[i + 1] - gpnl[i])))
    return {"structure": name, "legs": " / ".join(f"{'+' if q > 0 else ''}{q} {t[0].upper()}{K:g}{'(b)' if w == 'b' else ''}" for t, K, q, w in legs),
            "cost": cost, "max_loss": max_loss, "max_gain": max_gain, "undefined_risk": bool(undefined),
            "p_profit": float((pnl > 0).mean()), "exp_pnl": float(pnl.mean()), "median_pnl": float(np.median(pnl)),
            "p5_pnl": float(np.percentile(pnl, 5)), "edge_per_risk": float(pnl.mean() / risk),
            "kelly": float(f), "delta": dl, "gamma": gm, "vega": vg, "theta": th,
            "win": xs["win"], "avg_win": xs["avg_win"], "avg_loss": xs["avg_loss"], "payoff": xs["payoff"],
            "be_win": xs["be_win"], "margin": xs["margin"], "er": xs["er"], "n": xs["n"], "kelly_shrunk": float(f),
            "skew": xs["skew"], "tail5": xs["tail5"],
            "breakevens": ", ".join(f"{b:,.2f}" for b in be[:3]), "pnl": pnl, "grid": grid, "grid_pnl": gpnl}


def physical_ST(close: pd.Series, ohlc: Optional[pd.DataFrame], spot: float, h: int, model: str, vol: float,
                mu_h: float, hurst: float) -> np.ndarray:
    """Terminal prices under the chosen physical model."""
    if model == "empirical" and ohlc is not None:
        sc = path_scenarios(ohlc, h, vol, mu_h, "zero")
        if sc is not None:
            return spot * np.exp(sc["C"][:, -1])
    rng = np.random.default_rng(11)
    z = rng.standard_normal(20000)
    H = hurst if model == "hurst" else 0.5
    sig_h = vol / math.sqrt(252) * (h ** H)
    return spot * np.exp(mu_h - 0.5 * sig_h ** 2 + sig_h * z)


def hurst_estimate(close: pd.Series, kmax: int = 20) -> Tuple[float, pd.DataFrame]:
    """Scaling exponent from std of k-day log returns vs k (k = 1..kmax): std(k) ~ k^H.
    H > 0.5 = moves compound (trend); H < 0.5 = mean reversion."""
    lc = np.log(close.dropna()).iloc[-1260:]
    rows = []
    for k in range(1, 64):
        r = (lc - lc.shift(k)).dropna().iloc[::max(1, k // 4)]
        if len(r) > 30:
            rows.append({"k": k, "std": float(r.std())})
    df = pd.DataFrame(rows)
    if len(df) < 5:
        return 0.5, df
    sub = df[df["k"] <= kmax]
    H = float(np.polyfit(np.log(sub["k"]), np.log(sub["std"]), 1)[0])
    d1 = float(df.loc[df["k"] == 1, "std"].iloc[0])
    df["ann_empirical"] = df["std"] / np.sqrt(df["k"] / 252)
    df["ann_sqrtT"] = d1 * math.sqrt(252)
    return float(np.clip(H, 0.3, 0.8)), df


def vertical_grid(sm: Smile, front: str, ST: np.ndarray, typ: str = "call", n: int = 13) -> pd.DataFrame:
    """Every debit vertical in the front expiry (calls: buy low strike, sell high;
    puts: buy high, sell low): cost/width = implied odds, physical probability of
    finishing beyond the midpoint, and the gap between them."""
    S = sm.spot
    T = sm.dte[front] / 365.0
    sd = S * sm.smooth(front, S) * math.sqrt(T)
    ks = [k for k in sm.strikes[front] if S - 1.5 * sd <= k <= S + 2.0 * sd] if typ == "call" else \
         [k for k in sm.strikes[front] if S - 2.0 * sd <= k <= S + 1.5 * sd]
    if len(ks) > n:
        idx = np.linspace(0, len(ks) - 1, n).round().astype(int)
        ks = [ks[i] for i in sorted(set(idx))]
    px = {k: float(bs_price(S, k, T, sm.get(front, typ, k), typ)) for k in ks}
    rows = []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            lo, hi = a, b
            if typ == "call":
                debit = px[lo] - px[hi]
                p_phys = float((ST > (lo + hi) / 2).mean())
                p_full = float((ST >= hi).mean())
            else:
                debit = px[hi] - px[lo]
                p_phys = float((ST < (lo + hi) / 2).mean())
                p_full = float((ST <= lo).mean())
            width = hi - lo
            if debit <= 0.01 or width <= 0:
                continue
            rows.append({"long": lo if typ == "call" else hi, "short": hi if typ == "call" else lo, "debit": debit,
                         "width": width, "implied_p": debit / width, "phys_p": p_phys, "p_max": p_full,
                         "odds": width / debit - 1, "edge": p_phys - debit / width})
    return pd.DataFrame(rows)


def densities(sm: Smile, front: str, ST: np.ndarray, n: int = 160) -> pd.DataFrame:
    """Risk-neutral density from the smoothed smile (second derivative of call prices,
    Breeden-Litzenberger) next to the physical density of terminal prices."""
    S = sm.spot
    T = sm.dte[front] / 365.0
    sd = sm.smooth(front, S) * math.sqrt(T)
    K = S * np.exp(np.linspace(-3.2 * sd, 3.2 * sd, n))
    C = np.array([float(bs_call(S, k, T, sm.smooth(front, k))) for k in K])
    dK = np.gradient(K)
    q = np.gradient(np.gradient(C, K), K)
    q = np.clip(q, 0, None)
    q = q / max((q * dK).sum(), 1e-12)
    hist, edges = np.histogram(ST, bins=np.r_[K[0], (K[1:] + K[:-1]) / 2, K[-1]], density=True)
    return pd.DataFrame({"price": K, "implied": q, "physical": hist[:len(K)]})


def strategy_hint(vrp: float, dir_edge: float, term: float, put_skew: Optional[float], event: bool) -> List[str]:
    """Context rules (not a ranking): which families tend to fit the measured conditions."""
    rich, cheap = vrp > 0.15, vrp < 0.0
    up, down = dir_edge > 0.005, dir_edge < -0.005
    out = []
    if up and cheap:
        out.append("Bullish view with cheap vol: own optionality. Long calls or ATM-anchored call debit spreads.")
    if up and rich:
        out.append("Bullish view with rich vol: get paid for it. Bull put credit spreads, ITM call spreads (sell the ATM), or risk reversals.")
    if up and not rich and not cheap:
        out.append("Bullish view, vol fair: call debit spreads are the clean expression; compare their odds below.")
    if down and cheap:
        out.append("Bearish view with cheap vol: long puts or put debit spreads.")
    if down and rich:
        out.append("Bearish view with rich vol: bear call credit spreads.")
    if not up and not down:
        if rich:
            out.append("No directional edge, vol rich: trade the vol by selling it, defined-risk (iron condor, or credit "
                       "spreads on the richer side).")
        elif cheap:
            out.append("No directional edge, vol cheap: trade the vol by owning it (long straddle, or a calendar if the "
                       "front is the cheap part).")
        else:
            out.append("No directional edge and vol near fair: there may be no trade here. Sinclair and Mack: no edge, no position.")
    if term and term > 1.08:
        out.append("Term structure is steep upward: calendars (sell front, buy back) cost more; long-dated vol is the expensive part.")
    if term and term < 0.95:
        out.append("Term structure inverted: front vol is rich. Sell front-month premium or use calendars that sell the front.")
    if put_skew is not None and put_skew > 0.15:
        out.append("Put skew is steep: put credit spreads collect more, and call spreads are relatively cheap.")
    if event:
        out.append("An event is priced: compare the implied event move with past realized moves before owning or selling the front.")
    return out


def _strategy_map(snap: pd.DataFrame) -> None:
    vd = st.session_state.get("vd_res")
    if not vd or not vd.get("rows"):
        note("Scan names in Options > Vol desk to populate the strategy map (VRP against directional edge).")
        return
    d = pd.DataFrame([{k: r.get(k) for k in ("sym", "vrp_log", "iv1m", "rv21", "term_6m_1m", "put_skew")} for r in vd["rows"]])
    d["composite"] = d["sym"].map(snap["composite"]) if len(snap) else np.nan
    d = d.dropna(subset=["vrp_log", "composite"])
    if d.empty:
        note("The scanned names have no composite rank (index ETFs are not in the stock universe).")
        return
    quads = pd.DataFrame([
        {"x0": 50, "x1": 100, "y0": 0.15, "y1": 1.5, "label": "Bullish + rich vol: put credit spreads, ITM call spreads, risk reversals"},
        {"x0": 50, "x1": 100, "y0": -1.0, "y1": 0.0, "label": "Bullish + cheap vol: long calls, call debit spreads"},
        {"x0": 0, "x1": 50, "y0": 0.15, "y1": 1.5, "label": "Bearish + rich vol: call credit spreads"},
        {"x0": 0, "x1": 50, "y0": -1.0, "y1": 0.0, "label": "Bearish + cheap vol: long puts, put debit spreads"},
    ])
    lo_y = float(min(-0.3, d["vrp_log"].min() - 0.05))
    hi_y = float(max(0.5, d["vrp_log"].max() + 0.05))
    quads["y0"] = quads["y0"].clip(lo_y, hi_y)
    quads["y1"] = quads["y1"].clip(lo_y, hi_y)
    bg = alt.Chart(quads).mark_rect(opacity=0.10).encode(
        x="x0:Q", x2="x1:Q", y="y0:Q", y2="y1:Q",
        color=alt.Color("label:N", scale=alt.Scale(range=[C_ACCENT, C_GREEN, C_RED, C_BLUE]), legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=420)))
    pts = alt.Chart(d, title="Strategy map: directional edge (composite) vs VRP").mark_circle(size=90, color=C_TEXT).encode(
        x=alt.X("composite:Q", title="composite percentile (directional edge)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("vrp_log:Q", title="VRP = ln(IV 1m / RV 1m)", scale=alt.Scale(domain=[lo_y, hi_y])),
        tooltip=["sym", alt.Tooltip("composite:Q", format=".0f"), alt.Tooltip("vrp_log:Q", format="+.2f"),
                 alt.Tooltip("iv1m:Q", format=".1%"), alt.Tooltip("rv21:Q", format=".1%")])
    lab = alt.Chart(d).mark_text(dx=8, dy=-8, color=C_TEXT, fontSize=10).encode(x="composite:Q", y="vrp_log:Q", text="sym")
    show_chart(_alt(alt.layer(bg, pts, lab), 380))
    note("The middle band (VRP between 0 and 0.15, composite near 50) is where neither the direction nor the vol price "
         "gives an edge. Sinclair and Mack's first rule: with no edge, the right position is no position.")


def _strategy_expectancy(ev: pd.DataFrame) -> None:
    sec("Expectancy of each structure on this name's distribution")
    if "margin" not in ev:
        note("Rebuild the lab to see each structure's expectancy.")
        return
    P_ = st.column_config.NumberColumn
    ex_ = ev.copy()
    ex_["kind"] = np.where(ex_["vega"] > 0.02, "long vol", np.where(ex_["vega"] < -0.02, "short vol", "mostly direction"))
    n_above = int((ex_["margin"] > 0).sum())
    lab_ = pd.Series(ex_.index.isin(ex_.sort_values("edge_per_risk", ascending=False).head(4).index), index=ex_.index)
    ch = expectancy_map(ex_.rename(columns={"structure": "setup"}), "kind", ["long vol", "mostly direction", "short vol"],
                        [C_BLUE, C_ACCENT, C_RED], f"{n_above} of {len(ex_)} structures sit above their breakeven win rate",
                        "setup", lab_, 400)
    if ch is not None:
        show_chart(ch)
    show_df(ex_.sort_values("margin", ascending=False)[["structure", "kind", "win", "be_win", "margin", "avg_win", "avg_loss",
                                                         "payoff", "er", "kelly", "skew", "tail5"]],
            height=min(560, 40 + 35 * len(ex_)), column_config={
                "win": P_("win rate", format="percent"), "be_win": P_("breakeven", format="percent"),
                "margin": P_(format="percent"), "avg_win": P_("avg win (R)", format="%.2f"), "avg_loss": P_("avg loss (R)", format="%.2f"),
                "payoff": P_(format="%.2f"), "er": P_("E[R]", format="%+.3f"), "kelly": P_("Kelly (of risk)", format="percent"),
                "skew": P_(format="%+.2f"), "tail5": P_("top 5% / net", format="percent")})
    note("The same map the Expectancy & Kelly tab draws for share setups, so shares and options are read on one scale. "
         "R here is P&L over the structure's worst loss. Short premium sits top left (wins often, pays little: Cook, "
         "Okumus), long calls and backspreads bottom right (wins rarely, pays a lot: Mai, Bender), butterflies in "
         "between (Saliba). Above the curve, the physical distribution beats the price; that is the edge, whichever "
         "corner it is in.")


def render_strategy(cfg, ab, bars, bench_bars) -> None:
    src = cfg["source"]
    if src not in ("massive", "demo"):
        warnbox("The strategy lab prices option chains: choose Massive or Demo.")
        return
    snap = ab["snap"] if ab else pd.DataFrame()
    sec("Strategy map")
    _strategy_map(snap)
    sec("Structure lab")
    vd = st.session_state.get("vd_res") or {}
    default_t = (vd.get("rows") or [{"sym": "SPY"}])[0]["sym"]
    c = st.columns([1, 1, 1.6, 1.6, 1])
    tk = (_clean_ticker(c[0].text_input("Ticker", default_t, key="sl_tk")) or "SPY")
    dte_t = int(c[1].number_input("Target DTE", 5, 120, 30, 5, key="sl_dte"))
    model = c[2].radio("Physical distribution", ["empirical", "hurst", "implied"], key="sl_model",
                       format_func={"empirical": "Own history (vol-scaled paths)", "hurst": "Hurst-scaled realized vol",
                                    "implied": "Implied vol (direction only)"}.get)
    edge_src = c[3].radio("Directional edge", ["none", "calibration", "custom"], key="sl_edge",
                          format_func={"none": "None (zero drift)", "calibration": "Composite bucket (calibration)",
                                       "custom": "My forecast"}.get)
    custom = c[4].number_input("My forecast to expiry, %", -50.0, 50.0, 3.0, 0.5, key="sl_custom", disabled=edge_src != "custom")
    if st.button(f"Build the lab for {tk}", key="sl_go"):
        df = bars.get(tk) if tk in bars else bench_bars.get(tk)
        if df is None:
            got, _ = get_bars([tk], UNIVERSE_DAYS, src, cfg["key"], cfg["drop_partial"])
            df = got.get(tk)
        if df is None:
            warnbox(f"No daily bars for {tk}.")
            return
        spot0 = float(df["close"].iloc[-1])
        hv = _n(np.log(df["close"]).diff().iloc[-21:].std() * math.sqrt(252), 0.3)
        try:
            raw = fetch_chain(tk, max(int(dte_t * 2.5), 75), src, cfg["key"], spot0, hv, cfg["strip"], band=0.35)
        except Exception as e:
            warnbox(f"{type(e).__name__}: {e}")
            return
        cons = [x for x in (extract_contract(r, date.today()) for r in raw) if x]
        spot = next((x["spot"] for x in cons if x["spot"]), None) or spot0
        sm = Smile(cons, spot)
        exps = sorted([e for e, d in sm.dte.items() if d >= 5 and e in sm.fit], key=lambda e: sm.dte[e])
        if not exps:
            warnbox("No usable expiries in the chain.")
            return
        front = min(exps, key=lambda e: abs(sm.dte[e] - dte_t))
        backs = [e for e in exps if sm.dte[e] >= sm.dte[front] + 14]
        back = min(backs, key=lambda e: abs(sm.dte[e] - 2 * sm.dte[front])) if backs else None
        h = max(1, int(round(sm.dte[front] * 252 / 365)))
        H, scal = hurst_estimate(df["close"])
        comp = _n(snap["composite"].get(tk), np.nan) if len(snap) else np.nan
        mu = 0.0
        if edge_src == "calibration":
            mu, _, _ = signal_drift(st.session_state.get("calib"), comp, h)
        elif edge_src == "custom":
            mu = math.log(1 + custom / 100.0)
        atm_iv = sm.smooth(front, spot)
        vol = atm_iv if model == "implied" else hv
        ST = physical_ST(df["close"], df, spot, h, model if model != "implied" else "lognormal", vol, mu, H)
        structs = build_structures(sm, front, back)
        evals = [structure_eval(n_, legs, sm, front, back, ST) for n_, legs in structs.items()]
        ev_exp, ev_mult = event_from_term(cons, spot)
        long_e = exps[-1]
        st.session_state["sl_res"] = {
            "tk": tk, "spot": spot, "front": front, "back": back, "dte": sm.dte[front], "h": h, "H": H, "scal": scal,
            "atm_iv": atm_iv, "rv": hv, "vrp": math.log(atm_iv / hv) if hv > 0 else np.nan,
            "term": sm.smooth(long_e, spot) / atm_iv if long_e != front else np.nan, "long_dte": sm.dte[long_e],
            "put_skew": sm.smooth(front, spot * math.exp(-atm_iv * math.sqrt(sm.dte[front] / 365))) / atm_iv - 1,
            "event": ev_exp, "mu": mu, "model": model, "edge_src": edge_src, "comp": comp, "evals": evals,
            "vcall": vertical_grid(sm, front, ST, "call"), "vput": vertical_grid(sm, front, ST, "put"),
            "dens": densities(sm, front, ST),
            "ivcurve": pd.DataFrame([{"k": sm.dte[e] * 252 / 365, "iv": sm.smooth(e, spot)} for e in exps]),
            "n_scen": len(ST)}
    res = st.session_state.get("sl_res")
    if not res:
        note("Pick a ticker and expiry. Every leg is priced at its own implied vol, so the price is the market's view; each "
             "structure is then scored on the stock's own distribution. Edge = expected P&L under that distribution.")
        return
    hints = strategy_hint(_n(res["vrp"]), res["mu"], _n(res["term"], 1.0), res["put_skew"], bool(res["event"]))
    md(hero_html(f"{res['tk']} {res['front']}", C_ACCENT, f"{res['dte']} days ({res['h']} sessions); physical model: "
                 f"{res['model']}; directional edge {res['mu'] * 100:+.1f}% to expiry", " ".join(hints)))
    kpi_row([
        kpi_html("Spot / ATM IV", f"{res['spot']:,.2f} / {pct(res['atm_iv'], 1)}", f"1 sd to expiry ±{pct(res['atm_iv'] * math.sqrt(res['dte'] / 365), 1)}"),
        kpi_html("Realized vol (21d)", pct(res["rv"], 1), f"VRP {res['vrp']:+.2f}", "warn" if _n(res["vrp"]) > 0.15 else ("info" if _n(res["vrp"]) < 0 else "")),
        kpi_html("Term (longest / front)", f"{_n(res['term'], np.nan):.2f}" if np.isfinite(_n(res["term"], np.nan)) else "n/a", f"{res['long_dte']}d vs {res['dte']}d"),
        kpi_html("Put skew (-1 sd vs ATM)", f"{res['put_skew'] * 100:+.1f}%", "normalized, front expiry"),
        kpi_html("Scaling exponent H", f"{res['H']:.2f}", "> 0.5 trends (moves compound), < 0.5 mean-reverts",
                 "good" if res["H"] > 0.55 else ("warn" if res["H"] < 0.45 else "")),
        kpi_html("Event priced", res["event"] or "none", "forward-variance jump in the term structure"),
    ])
    ev = pd.DataFrame([{k: v for k, v in e.items() if k not in ("pnl", "grid", "grid_pnl")} for e in res["evals"]])
    ev = ev.sort_values("edge_per_risk", ascending=False)
    P_ = st.column_config.NumberColumn
    show_df(ev[["structure", "legs", "cost", "max_loss", "max_gain", "undefined_risk", "p_profit", "exp_pnl", "edge_per_risk",
                "kelly", "p5_pnl", "delta", "gamma", "vega", "theta", "breakevens"]], height=min(460, 40 + 35 * len(ev)), column_config={
        "cost": P_("debit (+) / credit (-)", format="%+.2f"), "max_loss": P_(format="%.2f"), "max_gain": P_(format="%.2f"),
        "undefined_risk": st.column_config.CheckboxColumn("open risk"), "p_profit": P_("P(profit)", format="percent"),
        "exp_pnl": P_("E[P&L]/sh", format="%+.3f"), "edge_per_risk": P_("edge / risk", format="%+.1%"),
        "kelly": P_("Kelly (of risk)", format="percent"), "p5_pnl": P_("5th pct P&L", format="%+.2f"),
        "delta": P_(format="%+.2f"), "gamma": P_(format="%+.4f"), "vega": P_("vega /pt", format="%+.3f"),
        "theta": P_("theta /day", format="%+.3f")})
    note("Per share (multiply by 100 per contract). Risk for open-risk structures is the worst loss within ±3 sd or the "
         "scenarios, so treat it as a floor. Greeks show what you are trading: positive vega and gamma = long vol, "
         "negative = short vol. A bull call spread near the money is mostly delta with little vega; a long straddle is "
         "almost pure vol.")
    _strategy_expectancy(ev)
    c1, c2 = st.columns(2)
    with c1:
        sc = ev.copy()
        sc["kind"] = np.where(sc["vega"] > 0.02, "long vol", np.where(sc["vega"] < -0.02, "short vol", "mostly direction"))
        ch = alt.Chart(sc, title="Edge vs probability of profit").mark_circle(opacity=0.9).encode(
            x=alt.X("p_profit:Q", title="P(profit)", axis=alt.Axis(format="%")),
            y=alt.Y("edge_per_risk:Q", title="expected P&L / risk", axis=alt.Axis(format="%")),
            size=alt.Size("max_loss:Q", legend=None, scale=alt.Scale(range=[60, 600])),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["long vol", "mostly direction", "short vol"],
                                                      range=[C_BLUE, C_ACCENT, C_RED]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["structure", alt.Tooltip("p_profit:Q", format=".0%"), alt.Tooltip("edge_per_risk:Q", format="+.1%"),
                     alt.Tooltip("max_loss:Q", format=".2f")])
        lab = alt.Chart(sc).mark_text(dx=10, dy=-8, color=C_TEXT, fontSize=9, align="left").encode(
            x="p_profit:Q", y="edge_per_risk:Q", text="structure")
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y="y:Q")
        show_chart(_alt(alt.layer(ch, lab, zero), 380))
        note("High P(profit) with negative edge is the classic short-premium trap; low P(profit) with positive edge is a "
             "long-vol or lottery payoff. Above zero is where the physical distribution beats the price.")
    with c2:
        names = list(ev["structure"])
        default = [n_ for n_ in ("Bull call spread ATM / +1sd", "Long call (ATM)", "Bull put credit -1.5sd / -0.5sd", "Long straddle (ATM)") if n_ in names]
        pick = st.multiselect("Payoff at expiry", names, default=default, key="sl_pay")
        rows = []
        for e in res["evals"]:
            if e["structure"] in pick:
                rows.append(pd.DataFrame({"price": e["grid"], "pnl": e["grid_pnl"] * 100, "structure": e["structure"]}))
        if rows:
            pay = pd.concat(rows)
            dens = res["dens"]
            lo, hi = float(pay["price"].min()), float(pay["price"].max())
            dens = dens[(dens["price"] >= lo) & (dens["price"] <= hi)]
            area = alt.Chart(dens).mark_area(opacity=0.18, color=C_MUTED).encode(
                x=alt.X("price:Q", scale=alt.Scale(domain=[lo, hi])), y=alt.Y("physical:Q", axis=None))
            lines = alt.Chart(pay, title="P&L per contract at expiry over the physical distribution").mark_line(strokeWidth=2).encode(
                x=alt.X("price:Q", title="price at expiry", scale=alt.Scale(domain=[lo, hi])), y=alt.Y("pnl:Q", title="$ per contract"),
                color=alt.Color("structure:N", scale=alt.Scale(range=[C_ACCENT, C_GREEN, C_BLUE, C_RED, C_ACCENT2, C_TEXT]),
                                legend=alt.Legend(orient="top", title=None, columns=2, labelLimit=260)))
            spot_r = alt.Chart(pd.DataFrame({"x": [res["spot"]]})).mark_rule(color=C_TEXT, strokeDash=[4, 3]).encode(x="x:Q")
            zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=C_MUTED).encode(y="y:Q")
            show_chart(_alt(alt.layer(area, alt.layer(lines, zero, spot_r)).resolve_scale(y="independent"), 380))
    box = []
    rng = np.random.default_rng(1)
    for e in res["evals"]:
        p = e["pnl"] / max(e["max_loss"], 1e-6)
        if len(p) > 1500:
            p = rng.choice(p, 1500, replace=False)
        box.append(pd.DataFrame({"structure": e["structure"], "ret": p}))
    bx = pd.concat(box)
    order = list(ev["structure"])
    ch = alt.Chart(bx, title="Distribution of P&L per $ of risk (physical scenarios)").mark_boxplot(extent="min-max", size=14, color=C_ACCENT).encode(
        y=alt.Y("structure:N", sort=order, title=None), x=alt.X("ret:Q", title="P&L / risk", axis=alt.Axis(format="%")))
    show_chart(_alt(ch, 40 + 28 * len(order)))
    sec("Vertical spreads as odds")
    side = st.radio("Spreads", ["call", "put"], horizontal=True, key="sl_side",
                    format_func={"call": "Call debit spreads (bullish)", "put": "Put debit spreads (bearish)"}.get)
    vg = res["vcall"] if side == "call" else res["vput"]
    if len(vg):
        c1, c2 = st.columns([3, 2])
        with c1:
            ch = alt.Chart(vg, title="Physical minus implied probability (green = the spread is cheap to your distribution)").mark_rect().encode(
                x=alt.X("long:O", title="long strike"), y=alt.Y("short:O", title="short strike", sort="descending"),
                color=alt.Color("edge:Q", scale=alt.Scale(scheme="redyellowgreen", domainMid=0), legend=alt.Legend(format="+.0%")),
                tooltip=["long", "short", alt.Tooltip("debit:Q", format=".2f"), alt.Tooltip("width:Q", format=".2f"),
                         alt.Tooltip("implied_p:Q", format=".0%", title="implied (cost/width)"),
                         alt.Tooltip("phys_p:Q", format=".0%", title="physical P(beyond mid)"),
                         alt.Tooltip("odds:Q", format=".1f", title="pays x to 1"), alt.Tooltip("edge:Q", format="+.1%")])
            show_chart(_alt(ch, 380))
        with c2:
            top = vg.sort_values("edge", ascending=False).head(10)
            show_df(top[["long", "short", "debit", "odds", "implied_p", "phys_p", "p_max", "edge"]], column_config={
                "debit": P_(format="%.2f"), "odds": P_("pays x:1", format="%.1f"), "implied_p": P_("implied", format="percent"),
                "phys_p": P_("physical", format="percent"), "p_max": P_("P(max)", format="percent"), "edge": P_(format="%+.1%")})
        note("Moontower reads a vertical as a bet: cost / width is the market's probability of finishing past the midpoint, "
             "and width / cost - 1 is the payout odds. Green cells are spreads your distribution says finish in the money "
             "more often than the price implies. Steep call skew makes the short call rich, which improves call-spread odds.")
    c1, c2 = st.columns(2)
    with c1:
        dn = res["dens"].melt("price", ["implied", "physical"], var_name="distribution", value_name="density")
        ch = alt.Chart(dn, title="Implied (risk-neutral) vs physical distribution at expiry").mark_area(opacity=0.35).encode(
            x=alt.X("price:Q", scale=alt.Scale(zero=False)), y=alt.Y("density:Q", axis=None),
            color=alt.Color("distribution:N", scale=alt.Scale(domain=["implied", "physical"], range=[C_ACCENT, C_BLUE]),
                            legend=alt.Legend(orient="top", title=None)))
        spot_r = alt.Chart(pd.DataFrame({"x": [res["spot"]]})).mark_rule(color=C_TEXT, strokeDash=[4, 3]).encode(x="x:Q")
        show_chart(_alt(alt.layer(ch, spot_r), 300))
        note("Where amber sits above blue, options there are priced for more probability than the stock's own history "
             "delivers (sell those); where blue sits above amber, they are cheap (buy those).")
    with c2:
        scal = res["scal"]
        if len(scal):
            lines = scal.melt("k", ["ann_empirical", "ann_sqrtT"], var_name="series", value_name="vol")
            lines["series"] = lines["series"].map({"ann_empirical": "realized k-day vol (annualized)", "ann_sqrtT": "1-day vol scaled by sqrt(T)"})
            ivc = res["ivcurve"].rename(columns={"iv": "vol"}).assign(series="implied vol by expiry")
            allv = pd.concat([lines, ivc[ivc["k"] <= 63]])
            ch = alt.Chart(allv, title=f"Does vol scale faster than sqrt(T)? H = {res['H']:.2f}").mark_line(point=True).encode(
                x=alt.X("k:Q", title="horizon (sessions)"), y=alt.Y("vol:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("series:N", scale=alt.Scale(range=[C_ACCENT, C_MUTED, C_BLUE]), legend=alt.Legend(orient="top", title=None, columns=1)))
            show_chart(_alt(ch, 300))
            note("If realized vol rises with the horizon (H above 0.5) while implied vol is flat, longer-dated options are "
                 "cheap relative to how this stock actually trends: Mack and Sinclair's point that options are underpriced in a "
                 "trend, and that the edge is in identifying the trend.")
