"""Stocks > Alphas tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import json
import math
import time
import warnings
import zlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    ALPHA_DESC, CATEGORY_WEIGHTS, CAT_LABEL, CAT_ORDER, C_ACCENT, C_ACCENT2, C_BG, C_BLUE, C_MUTED, C_RED, C_TEXT,
    ID_TO_CAT, LA_K, NC_A, REFERENCE_IDS, SELECTED, SELECTED_IDS, VX_K, VX_LABELS, VX_MATRIX, VX_SIM, _alt,
    _compute_store, _esc, _mc_atr, _n, expectancy_stats, kpi_html, kpi_row, lg_label, lg_nw, lg_rs_rating, md, memo,
    note, pct, sec, show_chart, show_df, warnbox,
)


def alpha_json(ab, cfg, n_names) -> str:
    snap = ab["snap"]
    feats = {}
    for tk, r in snap.iterrows():
        d = {"weighted_composite_pct": r["composite"], "weighted_composite_raw": r["raw"]}
        d.update({f"cat_{c}": r[f"cat_{c}"] for c in CAT_ORDER})
        for aid in sorted(ID_TO_CAT):
            if f"a{aid}" in r:
                d[f"alpha_{aid}"], d[f"alpha_{aid}_pct"] = r[f"a{aid}"], r[f"a{aid}_pct"]
        feats[tk] = {k: (round(float(v), 6) if v is not None and np.isfinite(v) else None) for k, v in d.items()}
    payload = {"generated_at": datetime.now().isoformat(), "as_of_date": str(ab["asof"].date()),
               "source": f"alpha_options_lab.py ({cfg['source']})", "universe_size": n_names,
               "composite_version": 2, "price_neutral": cfg["price_neutral"], "min_group": cfg["min_group"],
               "selected_ids": SELECTED_IDS, "reference_ids": REFERENCE_IDS, "category_weights": CATEGORY_WEIGHTS,
               "features": feats}
    return json.dumps(payload, indent=2)


# ---- Alpha stories (Stocks > Alphas): the composite told the way the IPO tab tells the IPO cohort ------------------

AX_QUADS = ["Leading", "Weakening", "Improving", "Lagging"]


AX_QUAD_COLOR = {"Leading": "#5b8dee", "Weakening": "#c97d1e", "Improving": "#199e70", "Lagging": "#4a4a5a"}


AX_QUAD_TEXT = {"Leading": "high and rising", "Weakening": "high but slipping", "Improving": "low but rising",
                "Lagging": "low and falling"}


AX_SHOW = {"all": "Every name that passes the liquidity gate", "leading": "Leading: high and rising",
           "improving": "Improving: low but rising", "weakening": "Weakening: high but slipping",
           "lagging": "Lagging: low and falling", "top": "Top decile now (composite 90+)",
           "new": "New to the top decile in the last 5 sessions"}


AX_LEVEL_N, AX_MOM_N, AX_TAIL = 10, 5, 6      # level = 10-session mean of the composite; momentum = its 5-session change


AX_TAIL_NAMES = 6


AX_TOP, AX_BOTTOM = 90.0, 10.0


AX_H = (1, 3, 5, 10, 20)                      # forward horizons for the information coefficient (sessions)


AX_PATH_H, AX_STEP, AX_IC_STEP = 20, 5, 3     # event paths: 20 sessions, a signal date every 5; IC sampled every 3


AX_WEEKS = 26


AX_DIV = ("#e05c5c", "#383835", "#5b8dee")    # diverging: low / neutral / high (red - gray - blue, as elsewhere)


def alpha_scores(ab: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """The composite and its seven categories, each pointing the way the composite uses it (mean reversion inverted)."""
    out = {"Composite": ab["composite"]}
    for c in CAT_ORDER:
        if c in ab["cats"]:
            v = ab["cats"][c]
            out[CAT_LABEL[c]] = (100.0 - v) if c == "MRV" else v
    return out


def alpha_rotation(comp: pd.DataFrame, level_n: int = AX_LEVEL_N, mom_n: int = AX_MOM_N, tail: int = AX_TAIL
                   ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """A relative-rotation view of the composite (after de Kempenaer's RRG): level = its 10-session mean, momentum = that
    level's change over 5 sessions. Quadrants: Leading (50+ and rising), Weakening (50+ and falling), Improving (under
    50 and rising), Lagging (under 50 and falling). Also flags names that just entered the top decile."""
    lvl = comp.rolling(level_n, min_periods=level_n).mean()
    mom = lvl - lvl.shift(mom_n)
    now = pd.DataFrame({"comp": comp.iloc[-1], "level": lvl.iloc[-1], "mom": mom.iloc[-1]})
    prev = comp.iloc[-(mom_n + 1)] if len(comp) > mom_n else pd.Series(np.nan, index=comp.columns)
    now["comp_prev"] = prev
    now["new_top"] = (now["comp"] >= AX_TOP) & (prev < AX_TOP)
    hi, up = now["level"] >= 50, now["mom"] >= 0
    now["quad"] = np.select([hi & up, hi & ~up, ~hi & up, ~hi & ~up], AX_QUADS, "")
    now.loc[now["level"].isna() | now["mom"].isna(), "quad"] = ""
    L_, M_ = lvl.iloc[-tail:], mom.iloc[-tail:]
    tails = pd.DataFrame({"level": L_.stack(), "mom": M_.stack()}).reset_index()
    tails.columns = ["date", "ticker", "level", "mom"]
    tails["k"] = tails.groupby("ticker").cumcount()
    return now, tails


def alpha_attribution(cat_row: pd.Series, weights: Optional[Dict[str, float]] = None) -> Tuple[pd.DataFrame, float]:
    """Why a name scores what it does: the composite's raw value is the weighted mean of its category percentiles
    (mean reversion inverted), so raw = 50 + sum of w_c x (score_c - 50) / sum of w. One waterfall step per category."""
    weights = weights or CATEGORY_WEIGHTS
    rows, present = [], []
    for c in CAT_ORDER:
        v = _n(cat_row.get(c), np.nan)
        if not np.isfinite(v) or c not in weights:
            continue
        present.append((c, (100.0 - v) if c == "MRV" else v, weights[c]))
    W = sum(w for _, _, w in present)
    if not W:
        return pd.DataFrame(columns=["step", "start", "end", "contrib", "score", "weight", "kind"]), np.nan
    cum = 50.0
    rows.append({"step": "neutral", "start": 0.0, "end": 50.0, "contrib": np.nan, "score": np.nan, "weight": np.nan, "kind": "total"})
    for c, s, w in sorted(present, key=lambda x: -abs(x[2] * (x[1] - 50.0))):
        d = w * (s - 50.0) / W
        rows.append({"step": CAT_LABEL[c], "start": cum, "end": cum + d, "contrib": d, "score": s, "weight": w / W,
                     "kind": "up" if d >= 0 else "down"})
        cum += d
    rows.append({"step": "raw score", "start": 0.0, "end": cum, "contrib": np.nan, "score": np.nan, "weight": np.nan, "kind": "total"})
    return pd.DataFrame(rows), cum


def _rank_rows(X: np.ndarray) -> np.ndarray:
    return pd.DataFrame(X).rank(axis=1).to_numpy(float)


def _row_corr(a: np.ndarray, b: np.ndarray, min_n: int = 20) -> np.ndarray:
    """Pearson correlation per row over the cells both arrays have (applied to ranks: a Spearman IC per date)."""
    m = np.isfinite(a) & np.isfinite(b)
    x, y = np.where(m, a, np.nan), np.where(m, b, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x = x - np.nanmean(x, axis=1, keepdims=True)
        y = y - np.nanmean(y, axis=1, keepdims=True)
        num = np.nansum(x * y, axis=1)
        den = np.sqrt(np.nansum(x * x, axis=1) * np.nansum(y * y, axis=1))
        ic = num / den
    ic[m.sum(axis=1) < min_n] = np.nan
    return ic


def _fwd_at(C: np.ndarray, O: np.ndarray, pos: np.ndarray, h: int) -> np.ndarray:
    """Tradable forward return: enter at the next open, exit at the close h sessions after the signal."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return C[pos + h] / O[pos + 1] - 1.0


def alpha_ic_table(scores: Dict[str, pd.DataFrame], P: Dict[str, pd.DataFrame], horizons: Tuple[int, ...] = AX_H,
                   step: int = AX_IC_STEP, min_names: int = 20) -> pd.DataFrame:
    """Rank IC of every score against the forward return at each horizon (next-open entry), on signal dates sampled
    every `step` sessions; mean IC with a Newey-West error over the overlapping windows."""
    C = P["close"].to_numpy(float)
    O = P["open"].reindex(index=P["close"].index, columns=P["close"].columns).to_numpy(float)
    n = len(C)
    rows = []
    ranked = {k: S.reindex(index=P["close"].index, columns=P["close"].columns).to_numpy(float) for k, S in scores.items()}
    for h in horizons:
        pos = np.arange(0, n - h - 1, step)
        if len(pos) < 10:
            continue
        rf = _rank_rows(_fwd_at(C, O, pos, h))
        for k, S in ranked.items():
            ic = _row_corr(_rank_rows(S[pos]), rf, min_names)
            mu, se = lg_nw(ic, max(1, int(math.ceil(h / step))))
            rows.append({"score": k, "h": h, "ic": mu, "se": se, "t": mu / se if se and np.isfinite(se) and se > 0 else np.nan,
                         "dates": int(np.isfinite(ic).sum())})
    return pd.DataFrame(rows)


def alpha_ic_weekly(scores: Dict[str, pd.DataFrame], P: Dict[str, pd.DataFrame], weeks: int = AX_WEEKS, h: int = 5,
                    min_names: int = 20) -> pd.DataFrame:
    """Which scores have been paying lately: the daily rank IC against the next h sessions, averaged by week, for the
    last `weeks` weeks of signal dates that already have their h sessions of outcome."""
    idx = P["close"].index
    C = P["close"].to_numpy(float)
    O = P["open"].reindex(index=idx, columns=P["close"].columns).to_numpy(float)
    n = len(C)
    last = n - h - 1
    pos = np.arange(max(0, last - weeks * 5 - 5), last)
    if len(pos) < 5:
        return pd.DataFrame()
    rf = _rank_rows(_fwd_at(C, O, pos, h))
    wk = pd.DatetimeIndex(idx[pos]).to_period("W-FRI").start_time
    out = []
    for k, S in scores.items():
        Sv = S.reindex(index=idx, columns=P["close"].columns).to_numpy(float)[pos]
        ic = _row_corr(_rank_rows(Sv), rf, min_names)
        g = pd.DataFrame({"week": wk, "ic": ic}).groupby("week")["ic"].agg(["mean", "count"]).reset_index()
        g["score"] = k
        out.append(g.rename(columns={"mean": "ic", "count": "days"}))
    W_ = pd.concat(out, ignore_index=True)
    keep = sorted(W_["week"].unique())[-weeks:]
    return W_[W_["week"].isin(keep)]


def alpha_record(comp: pd.DataFrame, P: Dict[str, pd.DataFrame], H: int = AX_PATH_H, step: int = AX_STEP,
                 top: float = AX_TOP, bottom: float = AX_BOTTOM, min_names: int = 20) -> Dict[str, Any]:
    """The composite's own record, like the IPO cohort's: on signal dates every `step` sessions, the path of each name's
    return (next-open entry) minus the same day's universe median over the next H sessions. The curve is the median
    and middle half of top-decile and bottom-decile paths; the decile table reads 5, 10 and 20 sessions out."""
    idx, cols = P["close"].index, P["close"].columns
    C = P["close"].to_numpy(float)
    O = P["open"].reindex(index=idx, columns=cols).to_numpy(float)
    K = comp.reindex(index=idx, columns=cols).to_numpy(float)
    n = len(C)
    ok_rows = np.flatnonzero(np.isfinite(K).sum(axis=1) >= min_names)
    if not len(ok_rows):
        return {"curve": pd.DataFrame(), "deciles": pd.DataFrame(), "dates": 0}
    pos = np.arange(ok_rows[0], n - H - 1, step)
    if len(pos) < 5:
        return {"curve": pd.DataFrame(), "deciles": pd.DataFrame(), "dates": 0}
    with np.errstate(invalid="ignore", divide="ignore"):
        paths = np.stack([C[pos + h] / O[pos + 1] - 1.0 for h in range(1, H + 1)], axis=1)    # dates x H x names
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ex = paths - np.nanmedian(paths, axis=2, keepdims=True)        # medians and beat rates: vs the median name
        exm = paths - np.nanmean(paths, axis=2, keepdims=True)         # means: vs the average name (sums to zero)
    Kp = K[pos]
    rows = []
    for grp, m in (("top decile (90+)", Kp >= top), ("bottom decile (10 or less)", Kp <= bottom)):
        for h in range(1, H + 1):
            v = ex[:, h - 1, :][m]
            v = v[np.isfinite(v)]
            if len(v) < 10:
                continue
            rows.append({"group": grp, "h": h, "median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)),
                         "q75": float(np.quantile(v, 0.75)), "mean": float(v.mean()), "beat": float((v > 0).mean()), "n": len(v)})
    dec = np.ceil(np.clip(Kp, 0.0001, 100) / 10.0)
    drows = []
    for d in range(1, 11):
        m = dec == d
        r = {"decile": d}
        for h in (5, 10, 20):
            if h > H:
                continue
            v = ex[:, h - 1, :][m]
            vm = exm[:, h - 1, :][m]
            v, vm = v[np.isfinite(v)], vm[np.isfinite(vm)]
            r[f"mean_{h}"] = float(vm.mean()) if len(vm) else np.nan
            r[f"median_{h}"] = float(np.median(v)) if len(v) else np.nan
            r[f"beat_{h}"] = float((v > 0).mean()) if len(v) else np.nan
            r["n"] = len(v)
        drows.append(r)
    return {"curve": pd.DataFrame(rows), "deciles": pd.DataFrame(drows), "dates": len(pos),
            "start": idx[pos[0]], "end": idx[pos[-1]]}


def alpha_story(pick: str, comp: pd.DataFrame, rot: pd.DataFrame, cat_row: pd.Series, name: str = "") -> str:
    """One sentence per name, the way the IPO tab writes its header."""
    s = comp[pick].dropna()
    if s.empty:
        return f"{pick}: no composite yet."
    r = rot.loc[pick] if pick in rot.index else None
    scored = [(CAT_LABEL[c], (100.0 - v) if c == "MRV" else v) for c in CAT_ORDER
              for v in [_n(cat_row.get(c), np.nan)] if np.isfinite(v)]
    scored.sort(key=lambda x: -x[1])
    last20 = s.iloc[-20:]
    ups = s[(s >= AX_TOP) & (s.shift(1) < AX_TOP)]
    s1 = f"{pick}{(' · ' + name) if name else ''} ranks {s.iloc[-1]:.0f} of 100 on the composite"
    if r is not None and r["quad"]:
        s1 += (f", {r['quad'].lower()} ({AX_QUAD_TEXT[r['quad']]}: 10-session level {r['level']:.0f}, {r['mom']:+.0f} "
               f"over 5 sessions)")
    parts = [s1]
    if scored:
        parts.append("Strongest: " + ", ".join(f"{k} {v:.0f}" for k, v in scored[:2])
                     + f"; weakest: {scored[-1][0]} {scored[-1][1]:.0f}")
    parts.append(f"Top decile on {int((last20 >= AX_TOP).sum())} of the last {len(last20)} sessions"
                 + (f", last entered {ups.index[-1]:%b %d, %Y}" if len(ups) else ""))
    return ". ".join(parts) + "."


ALPHA_STORY_GUIDE = """
#### What this tab shows
The alpha composite ranks every name each day from about 20 of Kakushadze's *101 Formulaic Alphas* (2016), grouped
into seven categories and weighted (momentum 22%, volume 18%, VWAP 16%, candle 14%, industry-neutral, compression and
inverted mean reversion 10% each). The tab tells that ranking as a story, the way IPO leaders tells the IPO cohort:

* **The rotation map** (after Julius de Kempenaer's relative rotation graphs, a CMT staple): across, the composite's
  5-session average; up, how much that average moved over 5 sessions. *Leading* names are high and rising, *weakening*
  high but slipping, *improving* low but rising, *lagging* low and falling. Names usually rotate clockwise; the tails
  show the last six sessions for the labeled names. Dot size is dollar volume.
* **One name** explains a rank. The waterfall starts at a neutral 50 and adds each category's weighted pull
  (weight x (score - 50)), so the bars sum to the raw score; the composite is that raw score re-ranked across the list.
  The heat strip shows each category's percentile for the last 120 sessions (blue high, red low), and the price chart
  marks every day the name entered the top decile.
* **Which categories are paying** is the weekly rank information coefficient (IC): the cross-sectional correlation
  between a score and the next 5 sessions' returns, averaged by week. Blue weeks rewarded that category; red weeks
  punished it. Factors take turns; a category that has been red for months is one to weight down in your head.
* **The record** follows top-decile and bottom-decile names for 20 sessions after the signal (entry at the next open,
  return minus that day's universe median): the median path and its middle half. The decile bars check whether the
  ranking sorts returns in order, and the decay grid shows how long each category's edge lasts (the paper reports
  holding periods of 0.6 to 6.4 days for the alphas it published).

#### Limits
The universe is today's list, so history carries survivorship and selection bias. Signal dates overlap (every 5
sessions for the record, every 3 for the IC), so the t-statistics use Newey-West errors. Category signs are the
composite's assumptions (mean reversion inverted; #101 and #53 pull opposite ways inside the candle category). This
is description, not a backtest: the Setup ledger and Calibration tabs are where trades get scored.
"""


# ---- Look-alikes (Stocks > Alphas): each name's profile as a vector, and what happened next to the closest past cases --

LA_H = (5, 10, 20)                       # outcome horizons (sessions after the signal; entry at the next open)


LA_STEP = 5                              # a history sample every 5 sessions, on a grid that ends today


LA_POOL = 300                            # nearest candidates per name before the caps


LA_CAP_DATE, LA_CAP_NAME = 3, 3          # at most 3 look-alikes from one date and 3 from one ticker


LA_COVER = 0.8                           # a feature joins the vector when 80% of today's ranked names have it


LA_STOP_K, LA_COST_BP = 2.0, 10.0        # R outcomes: stop k x ATR(14) under the signal close; costs in bp per side


LA_MODES = {"closest": "Closest profile", "relevance": "Closest and unusual (relevance)"}


LA_SHOW = 10                             # closest cases listed for the picked name


LA_TEST_EVERY, LA_TEST_NAMES, LA_MIN_DATES = 3, 300, 60   # walk-forward: every 3rd grid date (15 sessions), up to 300


#                                                           names a date, once 60 dates of complete history exist
LA_METHODS = ["Look-alikes: closest", "Look-alikes: relevance", "Linear fit, same features", "Composite"]


LA_METHOD_COLOR = {"Look-alikes: closest": "#5b8dee", "Look-alikes: relevance": "#8fb3f5",
                   "Linear fit, same features": "#c97d1e", "Composite": "#8a8578"}


LA_AGREE = {"both": "Both strong", "comp": "Composite only", "la": "Look-alikes only", "weak": "Both weak", "": "Mixed"}


LA_AGREE_COLOR = {"Both strong": "#5b8dee", "Composite only": "#c97d1e", "Look-alikes only": "#199e70",
                  "Both weak": "#e05c5c", "Mixed": "#4a4a5a"}


def la_features(ab: Dict[str, Any]) -> Dict[str, Any]:
    """Every name's profile on a grid of dates (one every LA_STEP sessions, ending today): the seven category scores the
    way the composite points them (mean reversion inverted), the RS rating, nearness to the 52-week high and ATR % (both
    ranked across the list that day) and the list's breadth (% of names above their 50-day). A feature that fewer than
    LA_COVER of today's ranked names have is left out. Outcomes: the return from the next open to the close h sessions
    later, minus that day's median name. History samples are flattened in date order so a date cut is a prefix."""
    P = ab["P"]
    C = P["close"].astype(float)
    idx, cols = C.index, C.columns
    H = P["high"].reindex(index=idx, columns=cols).astype(float)
    Lo = P["low"].reindex(index=idx, columns=cols).astype(float)
    O = P["open"].reindex(index=idx, columns=cols).astype(float)
    n = len(idx)
    F: Dict[str, pd.DataFrame] = {}
    for c in CAT_ORDER:
        if c in ab["cats"]:
            v = ab["cats"][c].reindex(index=idx, columns=cols)
            F[CAT_LABEL[c]] = (100.0 - v) if c == "MRV" else v
    F["RS rating"] = lg_rs_rating(C).astype(float)
    F["Near 52-week high"] = (C / H.rolling(252, min_periods=200).max()).rank(axis=1, pct=True) * 100.0
    atr = _mc_atr(H, Lo, C, 14)
    F["Volatility (ATR %)"] = (atr / C).rank(axis=1, pct=True) * 100.0
    s50 = C.rolling(50, min_periods=50).mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        br = ((C > s50).sum(axis=1) / s50.notna().sum(axis=1).replace(0, np.nan) * 100.0).to_numpy(float)
    F["Breadth (% above 50-day)"] = pd.DataFrame(np.where(C.notna().to_numpy(), br[:, None], np.nan), index=idx, columns=cols)
    live = ab["composite"].reindex(columns=cols).iloc[-1].notna().to_numpy()
    used = [k for k, v in F.items() if live.any() and np.isfinite(v.iloc[-1].to_numpy(float)[live]).mean() >= LA_COVER]
    grid = np.arange((n - 1) % LA_STEP, n, LA_STEP)
    if used:
        X = np.stack([F[k].to_numpy(np.float32)[grid] for k in used], axis=2)
        ok = np.isfinite(X).all(axis=2)
    else:
        X, ok = np.empty((len(grid), len(cols), 0), np.float32), np.zeros((len(grid), len(cols)), bool)
    Cn, On = C.to_numpy(float), O.to_numpy(float)
    ex = {}
    for h in LA_H:
        f = np.full((len(grid), len(cols)), np.nan)
        g_ok = grid + h <= n - 1
        with np.errstate(invalid="ignore", divide="ignore"):
            f[g_ok] = Cn[grid[g_ok] + h] / On[grid[g_ok] + 1] - 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ex[h] = (f - np.nanmedian(f, axis=1, keepdims=True)).astype(np.float32)
    hg, hj = np.nonzero(ok)                                   # row-major: sorted by date, then name
    return {"used": used, "X": X, "ok": ok, "grid": grid, "ex": ex, "n": n, "idx": idx, "cols": cols,
            "comp": ab["composite"].reindex(index=idx, columns=cols).to_numpy(np.float32)[grid],
            "atr": atr.to_numpy(float), "hg": hg, "hj": hj, "hpos": grid[hg], "Xh": X[hg, hj],
            "yh": {h: ex[h][hg, hj] for h in LA_H}, "hdates": np.unique(grid[hg])}


def la_whiten(Xh: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and whitening matrix W, so z = (x - mean) @ W has identity covariance: Euclidean distance between z's is the
    Mahalanobis distance between the profiles, which discounts features that move together."""
    X64 = np.asarray(Xh, np.float64)
    mu = X64.mean(axis=0)
    S = np.atleast_2d(np.cov(X64, rowvar=False))
    S = S + np.eye(len(S)) * 1e-6 * max(float(np.trace(S)) / len(S), 1e-12)
    W = np.linalg.inv(np.linalg.cholesky(S)).T
    return mu, W


def la_tree(Zh: np.ndarray):
    """A KD-tree on the whitened history (scipy), or None to fall back on brute force."""
    try:
        from scipy.spatial import cKDTree
        return cKDTree(Zh, leafsize=32)
    except Exception:
        return None


def la_candidates(Zh: np.ndarray, Zq: np.ndarray, pool: int = LA_POOL, tree=None) -> Tuple[np.ndarray, np.ndarray]:
    """The `pool` nearest history samples to each query, nearest first: (distances, indices), queries x pool."""
    m, kk = len(Zq), int(min(pool, len(Zh)))
    if not m or not kk:
        return np.empty((m, 0)), np.empty((m, 0), np.int64)
    if tree is not None:
        d, i = tree.query(Zq, k=kk, workers=-1)
        return np.asarray(d, float).reshape(m, kk), np.asarray(i, np.int64).reshape(m, kk)
    hn = (Zh * Zh).sum(axis=1)
    D, I = np.empty((m, kk)), np.empty((m, kk), np.int64)
    for a in range(0, m, 128):
        zq = Zq[a:a + 128]
        d2 = np.maximum((zq * zq).sum(axis=1)[:, None] + hn[None, :] - 2.0 * zq @ Zh.T, 0.0)
        part = np.argpartition(d2, kk - 1, axis=1)[:, :kk] if kk < len(Zh) else np.tile(np.arange(len(Zh)), (len(zq), 1))
        dd = np.take_along_axis(d2, part, 1)
        o = np.argsort(dd, axis=1, kind="stable")
        D[a:a + 128], I[a:a + 128] = np.sqrt(np.take_along_axis(dd, o, 1)), np.take_along_axis(part, o, 1)
    return D, I


def la_pick(d: np.ndarray, i: np.ndarray, Zh: np.ndarray, Zq: np.ndarray, h_date: np.ndarray, h_name: np.ndarray,
            k: int = LA_K, mode: str = "closest", cap_date: int = LA_CAP_DATE, cap_name: int = LA_CAP_NAME
            ) -> Tuple[np.ndarray, np.ndarray]:
    """The k look-alikes per query from its candidate pool. 'closest' keeps the pool's distance order; 'relevance' re-sorts
    the pool by Czasonis, Kritzman and Turkington's relevance, similarity plus informativeness:
    -1/2 d(x_i, x_t)^2 + 1/2 (d(x_i, mean)^2 + d(x_t, mean)^2), all Mahalanobis, which works out to the dot product of the
    two whitened profiles, so among close cases it prefers the unusual ones. Then at most cap_date per date and cap_name
    per ticker. Returns history indices (-1 where fewer than k survive) and their distances."""
    m = len(Zq)
    out_i, out_d = np.full((m, k), -1, np.int64), np.full((m, k), np.nan)
    if not m or not i.size:
        return out_i, out_d
    if mode == "relevance":
        rel = np.einsum("qp,qkp->qk", Zq, Zh[i])
        o = np.argsort(-rel, axis=1, kind="stable")
        i, d = np.take_along_axis(i, o, 1), np.take_along_axis(d, o, 1)
    kk = i.shape[1]
    q = np.repeat(np.arange(m), kk)
    fl = i.ravel()
    df = pd.DataFrame({"q": q, "dt": h_date[fl], "nm": h_name[fl]})
    keep = ((df.groupby(["q", "dt"], sort=False).cumcount() < cap_date) &
            (df.groupby(["q", "nm"], sort=False).cumcount() < cap_name)).to_numpy()
    run = pd.Series(keep.astype(np.int64)).groupby(q).cumsum().to_numpy()
    take = keep & (run <= k)
    out_i[q[take], run[take] - 1] = fl[take]
    out_d[q[take], run[take] - 1] = d.ravel()[take]
    return out_i, out_d


def la_gather(v: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """v[nb] with NaN where nb is -1."""
    return np.where(nb >= 0, np.asarray(v, float)[np.maximum(nb, 0)], np.nan)


def la_distinct(D: np.ndarray) -> np.ndarray:
    """Distinct non-negative values per row (look-alike dates; -1 = empty slot)."""
    S = np.sort(D, axis=1)
    new = np.ones_like(S, bool)
    new[:, 1:] = S[:, 1:] != S[:, :-1]
    return (new & (S >= 0)).sum(axis=1)


def la_r_outcomes(P: Dict[str, pd.DataFrame], atr: np.ndarray, pos: np.ndarray, j: np.ndarray, h: int,
                  stop_k: float = LA_STOP_K, cost_bp: float = LA_COST_BP) -> np.ndarray:
    """Each history sample traded in R with the ledger's labeler: entry at the next open, stop stop_k x ATR(14) under
    the signal close (risk capped at stop_k x ATR after a gap up), no target, out at the close h sessions later."""
    out = np.full(len(pos), np.nan)
    if not len(pos):
        return out
    C = P["close"].to_numpy(float)
    cols, idx = P["close"].columns, P["close"].index
    O = P["open"].reindex(index=idx, columns=cols).to_numpy(float)
    H = P["high"].reindex(index=idx, columns=cols).to_numpy(float)
    L = P["low"].reindex(index=idx, columns=cols).to_numpy(float)
    lvl = C[pos, j] - stop_k * atr[pos, j]
    lab = lg_label(O, H, L, C, atr, pos, j, lvl, "next_open", 1, np.inf, int(h), float(stop_k), 0.5, float(cost_bp))
    good = lab["status"] == 0
    out[good] = np.asarray(lab["r"], float)[good]
    return out


def la_live(FT: Dict[str, Any], h: int, k: int = LA_K, mode: str = "closest") -> Dict[str, Any]:
    """Today's look-alikes for every ranked name, from history whose h-session outcome was complete by today's close."""
    n, grid = FT["n"], FT["grid"]
    cut = int(np.searchsorted(FT["hpos"], n - 1 - h, side="right"))
    gq = len(grid) - 1
    jq = np.flatnonzero(FT["ok"][gq])
    res = {"h": h, "k": k, "mode": mode, "cut": cut, "jq": jq, "tickers": list(FT["cols"][jq]), "nb": np.full((len(jq), k), -1),
           "nd": np.full((len(jq), k), np.nan), "table": pd.DataFrame(), "d0": np.nan, "mu": None, "W": None}
    if cut < 5 * k or not len(jq) or not FT["used"]:
        return res
    Xh = FT["Xh"][:cut]
    mu, W = la_whiten(Xh)
    Zh = (Xh - mu) @ W
    Zq = (FT["X"][gq, jq] - mu) @ W
    d, i = la_candidates(Zh, Zq, LA_POOL, la_tree(Zh))
    nb, nd = la_pick(d, i, Zh, Zq, FT["hpos"][:cut], FT["hj"][:cut], k, mode)
    rng = np.random.default_rng(7)
    a_, b_ = rng.integers(0, cut, 4000), rng.integers(0, cut, 4000)
    d0 = float(np.median(np.sqrt(((Zh[a_] - Zh[b_]) ** 2).sum(axis=1))))
    Y = la_gather(FT["yh"][h], nb)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fin = np.isfinite(Y)
        T = pd.DataFrame({"fc_mean": np.nanmean(Y, axis=1), "fc_med": np.nanmedian(Y, axis=1),
                          "beat": np.where(fin.sum(axis=1) > 0, (Y > 0).sum(axis=1) / np.maximum(fin.sum(axis=1), 1), np.nan),
                          "n": (nb >= 0).sum(axis=1), "dates": la_distinct(np.where(nb >= 0, FT["hpos"][np.maximum(nb, 0)], -1)),
                          "tight": np.nanmedian(nd, axis=1) / d0 if d0 > 0 else np.nan,
                          "comp": FT["comp"][gq, jq]}, index=FT["cols"][jq])
    res.update({"nb": nb, "nd": nd, "table": T, "d0": d0, "mu": mu, "W": W, "Zq": Zq})
    return res


def la_walk(FT: Dict[str, Any], k: int = LA_K, every: int = LA_TEST_EVERY, names: int = LA_TEST_NAMES,
            min_dates: int = LA_MIN_DATES, progress=None) -> Dict[str, Any]:
    """Walk-forward test. On every `every`-th grid date whose 20-session outcome is known, for up to `names` names:
    the look-alikes come only from samples whose 20-session outcome was complete by that date's close, the whitening is
    re-estimated on that history, and the linear fit (relevance over the whole history, which is ordinary least squares)
    is refit on it. Each method's forecast is compared with what happened by rank IC, alongside the composite's."""
    n, grid, hpos = FT["n"], FT["grid"], FT["hpos"]
    Hm = max(LA_H)
    test_g = [g for g in range(len(grid) - 1, -1, -every) if grid[g] + Hm <= n - 1][::-1]
    ic_rows, dec_rows = [], []
    t0 = time.time()
    for t, g in enumerate(test_g):
        if progress is not None:
            progress(t / max(len(test_g), 1))
        pq = int(grid[g])
        cut = int(np.searchsorted(hpos, pq - Hm, side="right"))
        if int(np.searchsorted(FT["hdates"], pq - Hm, side="right")) < min_dates or cut < 5 * k:
            continue
        jq = np.flatnonzero(FT["ok"][g])
        if len(jq) < 30:
            continue
        if len(jq) > names:
            jq = np.sort(np.random.default_rng(pq).choice(jq, names, replace=False))
        Xh = FT["Xh"][:cut]
        mu, W = la_whiten(Xh)
        Zh, Zq = (Xh - mu) @ W, (FT["X"][g, jq] - mu) @ W
        d, i = la_candidates(Zh, Zq, LA_POOL, la_tree(Zh))
        nbs = {m_: la_pick(d, i, Zh, Zq, hpos[:cut], FT["hj"][:cut], k, md_)[0]
               for m_, md_ in (("Look-alikes: closest", "closest"), ("Look-alikes: relevance", "relevance"))}
        A = np.c_[np.ones(cut), Xh.astype(np.float64)]
        Aq = np.c_[np.ones(len(jq)), FT["X"][g, jq].astype(np.float64)]
        for h in LA_H:
            real = FT["ex"][h][g, jq].astype(float)
            y = FT["yh"][h][:cut].astype(float)
            gd = np.isfinite(y)
            beta = np.linalg.lstsq(A[gd], y[gd], rcond=None)[0] if gd.sum() > A.shape[1] * 10 else np.zeros(A.shape[1])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                fc = {m_: np.nanmean(la_gather(FT["yh"][h], nb_), axis=1) for m_, nb_ in nbs.items()}
            fc["Linear fit, same features"] = Aq @ beta
            fc["Composite"] = FT["comp"][g, jq].astype(float)
            rr = _rank_rows(real[None, :])
            for m_ in LA_METHODS:
                f_ = fc[m_]
                ic = float(_row_corr(_rank_rows(f_[None, :]), rr, 20)[0])
                ic_rows.append({"date": FT["idx"][pq], "method": m_, "h": h, "ic": ic, "names": int((np.isfinite(f_) & np.isfinite(real)).sum())})
                okm = np.isfinite(f_) & np.isfinite(real)
                if okm.sum() >= 30:
                    dec = np.ceil(pd.Series(f_[okm]).rank(pct=True).to_numpy() * 10).clip(1, 10)
                    mr = pd.Series(real[okm]).groupby(dec).mean()
                    dec_rows += [{"date": FT["idx"][pq], "method": m_, "h": h, "decile": int(dd), "ex": float(v)} for dd, v in mr.items()]
    if progress is not None:
        progress(1.0)
    IC = pd.DataFrame(ic_rows)
    rows = []
    if len(IC):
        lag_step = every * LA_STEP
        for (m_, h), g_ in IC.groupby(["method", "h"], sort=False):
            mu_, se = lg_nw(g_.sort_values("date")["ic"].to_numpy(float), max(1, int(math.ceil(h / lag_step))))
            rows.append({"method": m_, "h": h, "ic": mu_, "se": se, "t": mu_ / se if se and np.isfinite(se) and se > 0 else np.nan,
                         "hit": float((g_["ic"] > 0).mean()), "dates": int(g_["ic"].notna().sum())})
    S = pd.DataFrame(rows)
    D = pd.DataFrame(dec_rows)
    Dm = D.groupby(["method", "h", "decile"], as_index=False)["ex"].mean() if len(D) else D
    return {"ic": IC, "summary": S, "deciles": Dm, "secs": time.time() - t0, "tested": IC["date"].nunique() if len(IC) else 0,
            "start": IC["date"].min() if len(IC) else None, "end": IC["date"].max() if len(IC) else None}


def la_verdict(S: pd.DataFrame, h: int) -> Tuple[str, str]:
    """One sentence on whether the look-alikes earn a place next to the composite, and a tone for it."""
    if S is None or not len(S):
        return "Not enough history to test yet.", ""
    s = S.set_index(["method", "h"])
    def g(m_, hh, c="ic"):
        return float(s.at[(m_, hh), c]) if (m_, hh) in s.index else np.nan
    la_best = max(("Look-alikes: closest", "Look-alikes: relevance"), key=lambda m_: _n(g(m_, h), -9))
    ic_la, t_la = g(la_best, h), g(la_best, h, "t")
    ic_c, ic_l = g("Composite", h), g("Linear fit, same features", h)
    wins_c = sum(1 for hh in LA_H if _n(max(g("Look-alikes: closest", hh), g("Look-alikes: relevance", hh)), -9) > _n(g("Composite", hh), 9))
    wins_l = sum(1 for hh in LA_H if _n(max(g("Look-alikes: closest", hh), g("Look-alikes: relevance", hh)), -9)
                 > _n(g("Linear fit, same features", hh), 9))
    head = (f"At {h} sessions the better look-alike rule ({la_best.split(': ')[1]}) has a mean rank IC of {ic_la:+.3f} "
            f"(t {t_la:+.1f}) against {ic_c:+.3f} for the composite and {ic_l:+.3f} for a linear fit on the same features. "
            f"Across 5, 10 and 20 sessions the look-alikes beat the composite at {wins_c} of 3 horizons and the linear fit "
            f"at {wins_l} of 3.")
    lin_ties = np.isfinite(ic_l) and ic_l >= _n(ic_la, 9)
    if np.isfinite(ic_la) and ic_la > max(_n(ic_c, -9), 0) and _n(t_la, 0) >= 2:
        return head + (" They earn a place next to the composite at this horizon"
                       + (", though a linear fit on the same features does as well." if lin_ties else
                          ", and beat a linear fit on the same features: the shape of the profile carries information.")), "good"
    if np.isfinite(ic_la) and ic_la > 0 and ic_la >= _n(ic_c, -9):
        return head + (" Ahead of the composite, but not by a margin the t-statistic separates from noise"
                       + (", and no better than the linear fit, so the shape of the profile adds nothing here" if lin_ties else "")
                       + ": use them alongside the composite, not instead."), "warn"
    tail = " Read them for the spread of outcomes and the stories, not as a ranking."
    if not np.isfinite(ic_la) or ic_la <= 0:
        lead = (" The composite does have an edge here." if _n(ic_c, 0) > 0 and _n(g("Composite", h, "t"), 0) >= 2 else "")
        return head + " The look-alikes show no out-of-sample edge at this horizon." + lead + tail, "bad"
    return head + " The composite ranks better at this horizon." + tail, "bad"


LA_GUIDE = """
#### How the look-alikes work
Each name's profile on a date is a vector of eleven readings: the seven category scores as the composite points them
(mean reversion inverted), the IBD-style RS rating, how near it sits to its 52-week high and how volatile it is (ATR %,
both ranked across the list that day), and the list's breadth (% of names above their 50-day), so the market's
backdrop is part of the match. Features fewer than 80% of today's names have (VWAP on Yahoo bars, industry-neutral
without groups) are left out.

* **History:** every name's profile every 5 sessions, about five years back. A past case only counts once its outcome was
  complete before today's close, so nothing peeks.
* **Distance:** Mahalanobis. The profiles are whitened first, so features that move together (momentum and RS, for
  instance) are not counted twice, and a 10-point gap means more on a feature that rarely moves.
* **Closest profile** takes the nearest cases. **Closest and unusual (relevance)** re-sorts the 300 nearest by
  Czasonis, Kritzman and Turkington's relevance, similarity plus informativeness. It works out to the dot product of the
  two whitened profiles, so among close cases it prefers the ones furthest from the average: unusual profiles carry
  more information than ordinary ones.
* **Caps:** at most 3 cases from any one date and 3 from any one ticker. On a selloff day hundreds of names look alike,
  and the same ticker on consecutive samples is one story, not ten. *Dates* is the honest sample size.
* **Outcomes:** the return from the next open to the close h sessions later, minus that day's median name (so a bull
  year does not flatter the cases), and the trade in R with the ledger's labeler: stop k x ATR(14) under the signal close,
  no target, out after h sessions, 10 bp a side as in the ledger. Kelly is the full-distribution Kelly on those R outcomes, shrunk for
  the number of distinct dates, the same way the Expectancy tab does it.
* **Tightness** is the look-alikes' median distance as a share of the typical distance between two random profiles:
  under 40% is a close match; near 100% means nothing in history looks like this name.

#### The walk-forward test
Every 15 sessions, for up to 300 names, the look-alikes are drawn only from cases whose 20-session outcome was complete
by that date, with the whitening re-estimated on that history. Four forecasts are ranked against what happened (rank
IC): the two look-alike rules, the composite, and a linear fit on the same eleven features. Relevance weighting over
the whole history is exactly that linear fit (Czasonis, Kritzman and Turkington show it), so the look-alikes only add
something when they beat it: that is the part a weighted average cannot see, such as momentum that works on rising
volume and fails on drying volume.

#### Limits
Today's list only, so history is survivors. Five years is one or two market regimes. Fifty cases from twenty dates is
a small sample: read the spread of outcomes, not the second decimal of the median. Daily-bar look-alikes usually find a
small edge at best; the value is the distribution of outcomes and the stories, and the test says whether there is more.
"""


def la_paths(P: Dict[str, pd.DataFrame], pos: np.ndarray, j: np.ndarray, H: int = AX_PATH_H) -> np.ndarray:
    """Each case's path, sessions 1..H after the signal: return from the next open minus that day's median name."""
    C = P["close"].to_numpy(float)
    O = P["open"].reindex(index=P["close"].index, columns=P["close"].columns).to_numpy(float)
    n = len(C)
    out = np.full((len(pos), H), np.nan)
    for p_ in np.unique(pos):
        s_max = int(min(H, n - 1 - p_))
        if s_max < 1:
            continue
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            R = C[p_ + 1:p_ + s_max + 1] / O[p_ + 1] - 1.0
            med = np.nanmedian(R, axis=1)
        sel = np.flatnonzero(pos == p_)
        out[np.ix_(sel, np.arange(s_max))] = (R[:, j[sel]] - med[:, None]).T
    return out


def la_agree(comp: pd.Series, la_pct: pd.Series) -> pd.Series:
    """Composite vs look-alikes: both strong, composite only (the look-alikes disagree), look-alikes only (the composite
    misses it), both weak, or mixed."""
    c, l_ = comp.astype(float), la_pct.astype(float)
    lab = np.select([(c >= 70) & (l_ >= 70), (c >= 70) & (l_ <= 30), (c < 50) & (l_ >= 70), (c < 30) & (l_ <= 30)],
                    ["both", "comp", "la", "weak"], "")
    return pd.Series([LA_AGREE[x] for x in lab], index=comp.index)


def _ax_heat(L_: pd.DataFrame, order: List[str], dom: Tuple[float, float, float], title: str, fmt: str, legend_title: str,
             x_title: Optional[str] = None, x_fmt: str = "%b %d"):
    """Rows x dates heat strip on a diverging red-gray-blue scale (blue = high / good)."""
    return alt.Chart(L_).mark_rect(stroke=C_BG, strokeWidth=0.5).encode(
        x=alt.X("date:T", title=x_title, axis=alt.Axis(format=x_fmt, labelAngle=0, grid=False)), x2="end:T",
        y=alt.Y("row:N", sort=order, title=None, axis=alt.Axis(labelLimit=200, labelFontSize=11, labelOverlap=False)),
        color=alt.Color("v:Q", scale=alt.Scale(domain=list(dom), range=list(AX_DIV), clamp=True),
                        legend=alt.Legend(orient="top", title=legend_title, gradientLength=180)),
        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("row:N", title="score"),
                 alt.Tooltip("v:Q", format=fmt, title=legend_title)]).properties(title=title)


# ---- Movers and vectors (Stocks > Alphas): filter to what moved, and lay today's profiles side by side ---------------

AX_MOVERS = {"all": "All names", "up": "Up movers", "down": "Down movers", "either": "Big movers, either way"}


AX_MV_WIN = {1: "Today", 5: "5 sessions", 20: "20 sessions"}


VX_COLOR = {"fc": "Look-alike forecast", "move": "% move", "comp": "Composite", "arch": "Archetype"}


VX_SHORT = {"Momentum": "momentum", "Mean-rev (inverted)": "mean-rev (inv.)", "Volume": "volume", "Compression": "compression",
            "Candle": "candle", "Industry-neutral": "ind.-neutral", "VWAP": "VWAP", "RS rating": "RS",
            "Near 52-week high": "near 52w high", "Volatility (ATR %)": "volatility", "Breadth (% above 50-day)": "breadth"}


VX_ARCH_COLORS = ["#5b8dee", "#f5a623", "#199e70", "#e05c5c", "#a77bf3", "#2dd4bf", "#c97d1e", "#8a8578"]


def ax_moves(C: pd.DataFrame, windows: Tuple[int, ...] = tuple(AX_MV_WIN)) -> pd.DataFrame:
    """Each name's % change over the last w sessions, close to close, as of the last bar."""
    last = C.iloc[-1]
    out = {}
    for w in windows:
        out[f"mv{w}"] = ((last / C.iloc[-1 - w] - 1.0) * 100.0) if len(C) > w else pd.Series(np.nan, index=C.columns)
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)


def ax_mover_mask(mv: pd.DataFrame, mode: str, w: int, min_pct: float) -> pd.Series:
    """Names whose w-session move clears min_pct in the chosen direction ('all' keeps every name)."""
    if mode == "all" or f"mv{w}" not in mv:
        return pd.Series(True, index=mv.index)
    x = mv[f"mv{w}"]
    m = (x >= min_pct) if mode == "up" else ((x <= -min_pct) if mode == "down" else (x.abs() >= min_pct))
    return m.fillna(False).astype(bool)


def ax_sort_view(view: pd.DataFrame, mode: str, w: int) -> pd.DataFrame:
    """Movers first by the size of the move in the chosen direction; otherwise by composite."""
    col = f"mv{w}"
    if mode == "all" or col not in view:
        return view.sort_values("composite", ascending=False)
    key = view[col] if mode == "up" else (-view[col] if mode == "down" else view[col].abs())
    return view.assign(_k=key).sort_values("_k", ascending=False).drop(columns="_k")


def vx_pca(X: np.ndarray, feats: List[str]) -> Dict[str, Any]:
    """Principal components of today's profiles, each feature standardized across the list. A feature with no spread
    today (breadth is the same number for every name) is left out. Each component's sign is fixed so its largest
    loading is positive."""
    X = np.asarray(X, float)
    if len(X) < 5:
        return {}
    sd = X.std(axis=0)
    keep = np.isfinite(sd) & (sd > 1e-9)
    if keep.sum() < 2:
        return {}
    Xs = (X[:, keep] - X[:, keep].mean(axis=0)) / sd[keep]
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    scores, load = U[:, :2] * S[:2], Vt[:2].T.copy()
    for c in range(2):
        if load[int(np.argmax(np.abs(load[:, c]))), c] < 0:
            load[:, c] *= -1.0
            scores[:, c] *= -1.0
    ev = S ** 2 / max(float((S ** 2).sum()), 1e-12)
    return {"scores": scores, "load": load, "ev": ev[:2], "feats": [f for f, k_ in zip(feats, keep) if k_]}


def vx_axis_title(load: np.ndarray, feats: List[str], c: int, ev: float, n: int = 3) -> str:
    """Name a component by its strongest loadings: 'PC1, 31% of the spread: low <- volatility | momentum, RS -> high'."""
    l_ = load[:, c]
    o = np.argsort(l_)
    lo = [VX_SHORT.get(feats[i], feats[i]) for i in o[:n] if l_[i] < -0.2]
    hi = [VX_SHORT.get(feats[i], feats[i]) for i in o[::-1][:n] if l_[i] > 0.2]
    return f"PC{c + 1}, {ev:.0%} of the spread:  ← {', '.join(lo) or 'nothing strong'}   |   {', '.join(hi) or 'nothing strong'} →"


def vx_kmeans(Z: np.ndarray, k: int, seed: int = 0, iters: int = 100, n_init: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """k-means (k-means++ starts, best of n_init). Clusters are renumbered largest first so labels are stable."""
    Z = np.asarray(Z, float)
    n = len(Z)
    k = int(max(1, min(k, n)))
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        cen = [Z[int(rng.integers(n))]]
        for _ in range(1, k):
            d2 = ((Z[:, None, :] - np.array(cen)[None]) ** 2).sum(axis=2).min(axis=1)
            tot = float(d2.sum())
            cen.append(Z[int(rng.choice(n, p=d2 / tot))] if tot > 0 else Z[int(rng.integers(n))])
        C_ = np.array(cen)
        lab = np.zeros(n, int)
        for _ in range(iters):
            lab = ((Z[:, None, :] - C_[None]) ** 2).sum(axis=2).argmin(axis=1)
            newC = np.array([Z[lab == j].mean(axis=0) if (lab == j).any() else C_[j] for j in range(k)])
            if np.allclose(newC, C_):
                break
            C_ = newC
        inertia = float(((Z - C_[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab, C_)
    _, lab, C_ = best
    order = np.argsort(-np.bincount(lab, minlength=k), kind="stable")
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    return remap[lab], C_[order]


def vx_name(prof: np.ndarray, base: np.ndarray, feats: List[str], gap: float = 8.0) -> str:
    """An archetype's name from where its average profile stands out against the list: up to two highs and one low."""
    d = np.asarray(prof, float) - np.asarray(base, float)
    o = np.argsort(d)
    hi = [VX_SHORT.get(feats[i], feats[i]) for i in o[::-1][:2] if d[i] >= gap]
    lo = [VX_SHORT.get(feats[i], feats[i]) for i in o[:1] if d[i] <= -gap]
    if not hi and not lo:
        return "Middle of the pack"
    s = " · ".join(([f"high {' + '.join(hi)}"] if hi else []) + ([f"low {lo[0]}"] if lo else []))
    return s[0].upper() + s[1:]


def vx_archetypes(FT: Dict[str, Any], lv: Dict[str, Any], k: int = VX_K, h: int = 10) -> Dict[str, Any]:
    """Profile archetypes. Today's names are clustered (k-means) in the whitened space of the name-level features
    (the market-level ones, the same for everyone today, are left out), so a cluster is a kind of profile. Every past
    case whose outcome was complete by today is then assigned to the nearest archetype, which gives each one a record:
    how names with that kind of profile did over the next h sessions against the median name."""
    jq = lv.get("jq", np.array([], int))
    cut = int(lv.get("cut", 0))
    if len(jq) < 5 * k or cut < 1000:
        return {}
    gq = len(FT["grid"]) - 1
    Xq = FT["X"][gq, jq].astype(float)
    sd = Xq.std(axis=0)
    nf = np.flatnonzero(np.isfinite(sd) & (sd > 1e-9))
    feats = [FT["used"][i] for i in nf]
    Xh = FT["Xh"][:cut][:, nf]
    mu, W = la_whiten(Xh)
    Zq = (Xq[:, nf] - mu) @ W
    lab, Cz = vx_kmeans(Zq, k)
    prof = np.array([Xq[lab == j][:, nf].mean(axis=0) for j in range(len(Cz))])
    base = Xq[:, nf].mean(axis=0)
    names, seen = [], {}
    for j in range(len(Cz)):
        nm_ = vx_name(prof[j], base, feats)
        seen[nm_] = seen.get(nm_, 0) + 1
        names.append(nm_ if seen[nm_] == 1 else f"{nm_} ({seen[nm_]})")
    ah = np.empty(cut, int)
    for a in range(0, cut, 50000):
        z = (Xh[a:a + 50000] - mu) @ W
        ah[a:a + 50000] = ((z[:, None, :] - Cz[None]) ** 2).sum(axis=2).argmin(axis=1)
    y = FT["yh"][h][:cut].astype(float)
    hp = FT["hpos"][:cut]
    fin = np.isfinite(y)
    rows = []
    for j in range(len(Cz)):
        m = (ah == j) & fin
        v = y[m]
        rows.append({"arch": names[j], "j": j, "today": int((lab == j).sum()), "hist_n": int(m.sum()),
                     "hist_dates": int(len(np.unique(hp[m]))), "med": float(np.median(v)) if len(v) else np.nan,
                     "mean": float(v.mean()) if len(v) else np.nan, "beat": float((v > 0).mean()) if len(v) else np.nan,
                     "share": float(m.sum() / max(int(fin.sum()), 1))})
    return {"lab": lab, "names": names, "prof": prof, "base": base, "feats": feats, "rec": pd.DataFrame(rows),
            "tickers": list(FT["cols"][jq]), "h": h}


def vx_similar(Zq: np.ndarray, row: int, n: int = VX_SIM) -> Tuple[np.ndarray, np.ndarray]:
    """The n names whose profiles today are closest to row's (Mahalanobis, the look-alikes' whitening)."""
    d = np.sqrt(((np.asarray(Zq, float) - np.asarray(Zq, float)[row]) ** 2).sum(axis=1))
    d[row] = np.inf
    o = np.argsort(d, kind="stable")[:n]
    return o, d[o]


VX_GUIDE = """
#### How to read the vectors
Every name today is a list of eleven numbers, its **profile**: the seven alpha categories (as the composite points
them), RS rating, nearness to the 52-week high, volatility, and the list's breadth. Breadth is the same for every name
on a given day, so it matters when today is compared with the past (look-alikes) and drops out when names are compared
with each other today.

* **The vector map** squeezes the profiles onto the two directions along which today's list differs most (principal
  components of the standardized features). The arrows show which features pull a name which way: a name far along an
  arrow is high on that feature. Names close together on the map have similar profiles; the thin lines from the picked
  name go to its eight closest names by the full eleven-feature distance (Mahalanobis), which the flat map can only
  approximate, so a line can cross the map.
* **Archetypes** are groups of today's names with similar profiles (k-means on the whitened profiles). Each is named by
  where its average profile stands out from the list. Its **record** comes from history: every past case is assigned to
  the archetype it is closest to, and the bar shows how that kind of profile did over the horizon against the median
  name. A kind of profile that has paid for years is worth more attention when today's movers fall into it.
* **The profile matrix** shows the names in view row by row (blue = high percentile, red = low), grouped by archetype,
  with the move and the look-alike forecast on the right. Read down a column to compare names on one feature, across
  a row to see one name's shape.

The map and the archetypes describe; the look-alike forecast and the walk-forward test (Record & tests) say whether a
profile has predicted anything.
"""


def _vx_heat_layers(names: List[str], X: Dict[str, Any], title: str, show_text: bool, legend: bool = True) -> Optional[Any]:
    """A profile matrix: names x features (blue high, red low), an archetype strip on the left, the move and the
    look-alike forecast on the right. Built as one layered chart with independent color scales."""
    T, FT, lv = X["T"], X["FT"], X["lv"]
    if lv is None or not names:
        return None
    gq = len(FT["grid"]) - 1
    pos = {t: i for i, t in enumerate(lv["tickers"])}
    names = [t for t in names if t in pos]
    if not names:
        return None
    A = X.get("arch") or {}
    feats = A.get("feats") or [f for f in FT["used"] if not f.startswith("Breadth")]
    fi = [FT["used"].index(f) for f in feats]
    cols_f = [VX_SHORT.get(f, f) for f in feats]
    mvc, w = f"mv{X['mv_w']}", X["mv_w"]
    move_lab, fc_lab = f"move {AX_MV_WIN[w].lower()}", f"look-alikes {X['h']}d"
    xorder = ["archetype"] + cols_f + [move_lab, fc_lab]
    rowsF, rowsE, rowsA = [], [], []
    for t in names:
        x_ = FT["X"][gq, lv["jq"][pos[t]]]
        for c_, i_ in zip(cols_f, fi):
            rowsF.append({"ticker": t, "col": c_, "v": float(x_[i_]), "lab": f"{x_[i_]:.0f}"})
        mvv = _n(T.at[t, mvc], np.nan) if t in T.index else np.nan
        fcv = _n(T.at[t, "fc_med"], np.nan) * 100 if t in T.index else np.nan
        rowsE.append({"ticker": t, "col": move_lab, "v": mvv, "lab": f"{mvv:+.1f}" if np.isfinite(mvv) else "", "kind": "move"})
        rowsE.append({"ticker": t, "col": fc_lab, "v": fcv, "lab": f"{fcv:+.1f}" if np.isfinite(fcv) else "", "kind": "fc"})
        rowsA.append({"ticker": t, "col": "archetype", "a": T.at[t, "arch"] if t in T.index and "arch" in T else ""})
    LF, LE, LA_ = pd.DataFrame(rowsF), pd.DataFrame(rowsE), pd.DataFrame(rowsA)

    def _lim(kind, floor):
        v_ = LE.loc[LE["kind"] == kind, "v"].to_numpy(float)
        return max(floor, float(np.nanpercentile(np.abs(v_), 95))) if np.isfinite(v_).any() else floor
    xe = alt.X("col:N", sort=xorder, title=None, axis=alt.Axis(orient="top", labelAngle=-30, labelLimit=120, labelFontSize=10,
                                                                labelOverlap=False))
    ye = alt.Y("ticker:N", sort=names, title=None, axis=alt.Axis(labelFontSize=10, labelOverlap=False))
    heat = alt.Chart(LF).mark_rect(stroke=C_BG, strokeWidth=0.6).encode(
        x=xe, y=ye, color=alt.Color("v:Q", scale=alt.Scale(domain=[0, 50, 100], range=list(AX_DIV), clamp=True),
                                    legend=alt.Legend(orient="bottom", title="percentile today", gradientLength=160) if legend else None),
        tooltip=["ticker", alt.Tooltip("col:N", title="feature"), alt.Tooltip("v:Q", format=".0f", title="percentile")])
    layers = [heat]
    for kind, floor in (("move", 2.0), ("fc", 0.5)):
        lim = _lim(kind, floor)
        layers.append(alt.Chart(LE[LE["kind"] == kind]).mark_rect(stroke=C_BG, strokeWidth=0.6).encode(
            x=xe, y=ye, color=alt.Color("v:Q", scale=alt.Scale(domain=[-lim, 0, lim], range=list(AX_DIV), clamp=True), legend=None),
            tooltip=["ticker", alt.Tooltip("col:N", title="column"), alt.Tooltip("lab:N", title="%")]))
    layers.append(alt.Chart(LE).mark_text(fontSize=9, color=C_TEXT).encode(x=xe, y=ye, text="lab:N"))
    if len(LA_) and LA_["a"].astype(bool).any() and A.get("names"):
        dom = list(A["names"])
        arc = alt.Chart(LA_).mark_rect(stroke=C_BG, strokeWidth=0.6).encode(
            x=xe, y=ye, color=alt.Color("a:N", scale=alt.Scale(domain=dom, range=VX_ARCH_COLORS[:len(dom)]), legend=None),
            tooltip=["ticker", alt.Tooltip("a:N", title="archetype")])
        layers.append(arc)
    if show_text:
        layers.append(alt.Chart(LF).mark_text(fontSize=9, color=C_TEXT, opacity=0.85).encode(x=xe, y=ye, text="lab:N"))
    return _alt(alt.layer(*layers).resolve_scale(color="independent").properties(title=title),
                (18 if len(names) > 15 else 26) * len(names) + (190 if legend else 130))


def _ax_rotation(X: Dict[str, Any]) -> None:
    view, tails = X["view"], X["tails"]
    sec("The alpha cohort: where each name's composite sits, and which way it is moving")
    M = view.dropna(subset=["level", "mom"]).copy()
    if not len(M):
        note("No rotation readings for these names yet.")
        return
    mvc = f"mv{X['mv_w']}"
    M["sym"], M["mv"] = M.index, M[mvc]
    ylim = max(5.0, float(np.nanpercentile(M["mom"].abs(), 98)) * 1.15)
    M["mom_c"] = M["mom"].clip(-ylim, ylim)
    cs_ = alt.Scale(domain=AX_QUADS, range=[AX_QUAD_COLOR[k] for k in AX_QUADS])
    x_ = alt.X("level:Q", title="composite, 10-session average (0-100)", scale=alt.Scale(domain=[0, 100]))
    y_ = alt.Y("mom_c:Q", title="change in that average over 5 sessions", scale=alt.Scale(domain=[-ylim, ylim]))
    lab = list((M.reindex(M["mv"].abs().sort_values(ascending=False).index) if X["mv_mode"] != "all"
                else M.sort_values("composite", ascending=False)).index[:12])
    tl = tails[tails["ticker"].isin(lab[:AX_TAIL_NAMES])].merge(M[["quad"]], left_on="ticker", right_index=True)
    tl["mom_c"] = tl["mom"].clip(-ylim, ylim)
    tail_l = alt.Chart(tl).mark_line(strokeWidth=1.3, opacity=0.55).encode(
        x=x_, y=y_, detail="ticker:N", order="k:Q", color=alt.Color("quad:N", scale=cs_, legend=None))
    tail_p = alt.Chart(tl).mark_circle(size=14, opacity=0.6).encode(x="level:Q", y="mom_c:Q", color=alt.Color("quad:N", scale=cs_, legend=None))
    pts = alt.Chart(M).mark_circle(stroke=C_BG, strokeWidth=0.8, opacity=0.92).encode(
        x=x_, y=y_, color=alt.Color("quad:N", scale=cs_, legend=alt.Legend(orient="top", title=None, labelFontSize=11)),
        size=alt.Size("dv_m:Q", scale=alt.Scale(type="sqrt", range=[20, 320]), legend=None),
        tooltip=["sym", "name", alt.Tooltip("mv:Q", format="+.1f", title=f"move {AX_MV_WIN[X['mv_w']].lower()} %"),
                 alt.Tooltip("composite:Q", format=".0f", title="composite today"), alt.Tooltip("level:Q", format=".0f", title="10-session level"),
                 alt.Tooltip("mom:Q", format="+.1f", title="5-session change"), "quad", alt.Tooltip("dv_m:Q", format=",.0f", title="$ vol (M)")])
    lbl = alt.Chart(M.loc[lab]).mark_text(dx=8, dy=-7, fontSize=10, color=C_TEXT, align="left").encode(x="level:Q", y="mom_c:Q", text="sym:N")
    rules = [alt.Chart(pd.DataFrame({"v": [50.0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="v:Q"),
             alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y="v:Q")]
    corners = pd.DataFrame([{"x": 99, "y": ylim * 0.93, "t": "LEADING", "a": "right"}, {"x": 99, "y": -ylim * 0.93, "t": "WEAKENING", "a": "right"},
                            {"x": 1, "y": ylim * 0.93, "t": "IMPROVING", "a": "left"}, {"x": 1, "y": -ylim * 0.93, "t": "LAGGING", "a": "left"}])
    ctxt = [alt.Chart(corners[corners["a"] == a_]).mark_text(align=a_, fontSize=10, color=C_MUTED, font="Fira Code, monospace").encode(
        x="x:Q", y="y:Q", text="t:N") for a_ in ("left", "right")]
    show_chart(_alt(alt.layer(*rules, *ctxt, tail_l, tail_p, pts, lbl), 400))
    note("Dot size = dollar volume. Labels: the 12 biggest movers in view (or the highest composites with the movers filter off); "
         "six-session tails for the first 6. Names tend to rotate clockwise: improving, leading, weakening, lagging.")


def _ax_list_map(X: Dict[str, Any]) -> None:
    h = X["h"]
    sec(f"Composite vs look-alikes: two reads of the same names ({h}-session look-alike median vs the median name)")
    if X["lv"] is None:
        note("Look-alikes need about a year of history after the alphas warm up.")
        return
    M = X["view"][X["view"]["fc_med"].notna()].copy()
    if not len(M):
        note("No look-alike forecasts for these names.")
        return
    M["sym"], M["fc_pct"], M["mv"] = M.index, M["fc_med"] * 100, M[f"mv{X['mv_w']}"]
    ylim = max(1.0, float(np.nanpercentile(M["fc_pct"].abs(), 98)) * 1.15)
    M["fc_c"] = M["fc_pct"].clip(-ylim, ylim)
    order_a = [LA_AGREE[k_] for k_ in ("both", "comp", "la", "weak", "")]
    ca = alt.Scale(domain=order_a, range=[LA_AGREE_COLOR[k_] for k_ in order_a])
    xm = alt.X("composite:Q", title="composite today (0-100)", scale=alt.Scale(domain=[0, 100]))
    ym = alt.Y("fc_c:Q", title=f"look-alikes' {h}d median vs the median name, %", scale=alt.Scale(domain=[-ylim, ylim]))
    pts = alt.Chart(M).mark_circle(stroke=C_BG, strokeWidth=0.7, opacity=0.9).encode(
        x=xm, y=ym, color=alt.Color("agree:N", scale=ca, legend=alt.Legend(orient="top", title=None, labelFontSize=11)),
        size=alt.Size("dv_m:Q", scale=alt.Scale(type="sqrt", range=[16, 260]), legend=None),
        tooltip=["sym", "name", "agree", "arch", alt.Tooltip("mv:Q", format="+.1f", title=f"move {AX_MV_WIN[X['mv_w']].lower()} %"),
                 alt.Tooltip("composite:Q", format=".0f"), alt.Tooltip("fc_pct:Q", format="+.2f", title="look-alikes median %"),
                 alt.Tooltip("beat:Q", format=".0%", title="beat the median"), alt.Tooltip("er:Q", format="+.2f", title="E[R]"),
                 alt.Tooltip("dates:Q", title="dates"), alt.Tooltip("tight:Q", format=".0%", title="tightness")])
    lab_ = (list(M[M["agree"] == "Both strong"].nlargest(6, "fc_med").index) + list(M[M["agree"] == "Composite only"].nlargest(3, "composite").index)
            + list(M[M["agree"] == "Look-alikes only"].nlargest(3, "fc_med").index))
    if X["pick"] in M.index and X["pick"] not in lab_:
        lab_.append(X["pick"])
    lbl = alt.Chart(M.loc[lab_]).mark_text(dx=8, dy=-7, fontSize=10, color=C_TEXT, align="left").encode(x="composite:Q", y="fc_c:Q", text="sym:N")
    rules = [alt.Chart(pd.DataFrame({"v": [50.0, 70.0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="v:Q"),
             alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(color=C_MUTED).encode(y="v:Q")]
    show_chart(_alt(alt.layer(*rules, pts, lbl), 380))
    cnt_ = M["agree"].value_counts()
    note(f"Both strong {int(cnt_.get('Both strong', 0))} · composite only {int(cnt_.get('Composite only', 0))} (the look-alikes disagree: "
         f"caution) · look-alikes only {int(cnt_.get('Look-alikes only', 0))} (the composite misses them: worth a look) · both weak "
         f"{int(cnt_.get('Both weak', 0))}. Strong = composite 70+ or look-alikes in the top 30% of the gated list; dot size = dollar volume.")


def _ax_table(X: Dict[str, Any]) -> None:
    view, h = X["view"], X["h"]
    sec(f"Table: {len(view):,} names in view")
    cols = (["mv1", "mv5", "mv20", "composite", "quad", "fc_med", "beat", "er", "arch", "agree", "dv_m"] +
            [f"cat_{c_}" for c_ in CAT_ORDER] + ["name", "theme"])
    tbl = view[[c_ for c_ in cols if c_ in view]].copy()
    tbl["fc_med"] = tbl["fc_med"] * 100
    if "beat" in tbl:
        tbl["beat"] = tbl["beat"] * 100
    tbl.insert(0, "refuse", tbl.index.isin(X["refuse"]))
    tbl = tbl.reset_index()
    tbl = tbl.rename(columns={tbl.columns[0]: "ticker"})
    for c_ in ("name", "theme"):
        if c_ in tbl and not tbl[c_].astype(bool).any():
            tbl = tbl.drop(columns=c_)
    N_ = st.column_config.NumberColumn
    show_df(tbl, height=min(480, 40 + 35 * len(tbl)), column_config={
        "mv1": N_("1d %", format="%+.1f"), "mv5": N_("5d %", format="%+.1f"), "mv20": N_("20d %", format="%+.1f"),
        "composite": st.column_config.ProgressColumn("Composite", min_value=0, max_value=100, format="%.0f"),
        "quad": st.column_config.TextColumn("rotation", width=95), "fc_med": N_(f"Look-alikes {h}d %", format="%+.2f"),
        "beat": N_("Beat the median", format="%.0f%%"), "er": N_("E[R]", format="%+.2f"),
        "arch": st.column_config.TextColumn("archetype", width=190), "agree": st.column_config.TextColumn("read", width=120),
        "dv_m": N_("$ vol (M)", format="%.0f"), **{f"cat_{c_}": N_(c_, help=CAT_LABEL[c_], format="%.0f") for c_ in CAT_ORDER}})
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Download alpha_features.json", alpha_json(X["ab"], X["cfg"], len(X["snap"])), "alpha_features.json", "application/json")
    d2.download_button("Download table (CSV)", tbl.to_csv(index=False), "alpha_view.csv", "text/csv")
    d3.download_button(f"Watchlist ({min(len(view), 100)})", "\n".join(view.index[:100]), "alpha_view.txt", "text/plain", key="ax_wl")
    lo = view[view["agree"] == "Look-alikes only"].sort_values("fc_med", ascending=False).index if "agree" in view else []
    d4.download_button(f"Look-alikes only ({len(lo)})", "\n".join(lo), "lookalikes_only.txt", "text/plain", key="la_wl")


def _ax_vector_map(X: Dict[str, Any], color_by: str) -> None:
    FT, lv, T, liq, view, pick = X["FT"], X["lv"], X["T"], X["liq"], X["view"], X["pick"]
    gq = len(FT["grid"]) - 1
    pos = {t: i for i, t in enumerate(lv["tickers"])}
    base_names = [t for t in liq.index if t in pos]
    if len(base_names) < 10:
        note("Too few names with a full profile for the map.")
        return
    A = X.get("arch") or {}
    feats = A.get("feats") or FT["used"]
    fi = [FT["used"].index(f) for f in feats]
    Xb = np.stack([FT["X"][gq, lv["jq"][pos[t]]][fi] for t in base_names]).astype(float)
    pc = memo(("vx_pca",) + X["akey"] + (X["h"], tuple(feats), zlib.crc32(",".join(base_names).encode())), lambda: vx_pca(Xb, feats))
    if not pc:
        note("Not enough spread across today's profiles for a map.")
        return
    mvc = f"mv{X['mv_w']}"
    D = pd.DataFrame({"sym": base_names, "pc1": pc["scores"][:, 0], "pc2": pc["scores"][:, 1]}).set_index("sym", drop=False)
    for c_ in ("composite", "fc_med", mvc, "arch", "dv_m", "name", "beat"):
        D[c_] = T[c_].reindex(D.index) if c_ in T else np.nan
    D["fc_pct"], D["mv"] = D["fc_med"] * 100, D[mvc]
    D["in_view"] = D.index.isin(view.index)
    lim1 = float(np.nanpercentile(np.abs(D["pc1"]), 99)) * 1.08
    lim2 = float(np.nanpercentile(np.abs(D["pc2"]), 99)) * 1.08
    D["x"], D["y"] = D["pc1"].clip(-lim1, lim1), D["pc2"].clip(-lim2, lim2)
    xs = alt.X("x:Q", title=vx_axis_title(pc["load"], pc["feats"], 0, pc["ev"][0]), scale=alt.Scale(domain=[-lim1, lim1], nice=False),
               axis=alt.Axis(labels=False, ticks=False, titleFontSize=10))
    ys = alt.Y("y:Q", title=vx_axis_title(pc["load"], pc["feats"], 1, pc["ev"][1]), scale=alt.Scale(domain=[-lim2, lim2], nice=False),
               axis=alt.Axis(labels=False, ticks=False, titleFontSize=10))
    bg = alt.Chart(D[~D["in_view"]]).mark_circle(size=14, color="#3a3a46", opacity=0.55).encode(x=xs, y=ys, tooltip=["sym"])
    F_ = D[D["in_view"]].copy()
    tip = ["sym", "name", "arch", alt.Tooltip("mv:Q", format="+.1f", title=f"move {AX_MV_WIN[X['mv_w']].lower()} %"),
           alt.Tooltip("composite:Q", format=".0f"), alt.Tooltip("fc_pct:Q", format="+.2f", title=f"look-alikes {X['h']}d %"),
           alt.Tooltip("beat:Q", format=".0%", title="beat the median")]
    if color_by == "arch" and A.get("names"):
        col = alt.Color("arch:N", scale=alt.Scale(domain=list(A["names"]), range=VX_ARCH_COLORS[:len(A["names"])]),
                        legend=alt.Legend(orient="top", title=None, labelFontSize=10, columns=3, labelLimit=260))
    elif color_by == "comp":
        col = alt.Color("composite:Q", scale=alt.Scale(domain=[0, 50, 100], range=list(AX_DIV), clamp=True),
                        legend=alt.Legend(orient="top", title="composite", gradientLength=160))
    else:
        f_ = "mv" if color_by == "move" else "fc_pct"
        lim = max(0.5, float(np.nanpercentile(np.abs(F_[f_].to_numpy(float)), 95)) if F_[f_].notna().any() else 1.0)
        col = alt.Color(f"{f_}:Q", scale=alt.Scale(domain=[-lim, 0, lim], range=list(AX_DIV), clamp=True),
                        legend=alt.Legend(orient="top", title=f"{'move' if f_ == 'mv' else 'look-alikes'} %", gradientLength=160))
    fg = alt.Chart(F_).mark_circle(stroke=C_BG, strokeWidth=0.6, opacity=0.95).encode(
        x=xs, y=ys, color=col, size=alt.Size("dv_m:Q", scale=alt.Scale(type="sqrt", range=[18, 240]), legend=None), tooltip=tip)
    sc = 0.85 * min(lim1, lim2) / max(float(np.abs(pc["load"]).max()), 1e-9)
    AR = pd.DataFrame({"f": [VX_SHORT.get(f, f) for f in pc["feats"]], "x": 0.0, "y": 0.0,
                       "x2": pc["load"][:, 0] * sc, "y2": pc["load"][:, 1] * sc})
    arrows = alt.Chart(AR).mark_rule(color=C_ACCENT2, strokeWidth=1.1, opacity=0.6).encode(x="x:Q", y="y:Q", x2="x2:Q", y2="y2:Q")
    heads = alt.Chart(AR).mark_point(shape="circle", size=16, filled=True, color=C_ACCENT2, opacity=0.85).encode(x="x2:Q", y="y2:Q")
    alab = alt.Chart(AR).mark_text(fontSize=10, color=C_ACCENT2, dy=-8, font="Fira Code, monospace").encode(x="x2:Q", y="y2:Q", text="f:N")
    layers = [bg, arrows, heads, fg, alab]
    sim_names = []
    if pick in D.index and pick in pos:
        o, d = vx_similar(lv["Zq"], pos[pick])
        sim_names = [lv["tickers"][i] for i in o if lv["tickers"][i] in D.index]
        P0 = D.loc[pick]
        if sim_names:
            S_ = D.loc[sim_names, ["x", "y", "sym"]].assign(x0=float(P0["x"]), y0=float(P0["y"]))
            layers.insert(1, alt.Chart(S_).mark_rule(color=C_TEXT, strokeWidth=0.8, opacity=0.45).encode(x="x0:Q", y="y0:Q", x2="x:Q", y2="y:Q"))
            layers.append(alt.Chart(S_).mark_point(shape="circle", size=80, filled=False, color=C_TEXT, strokeWidth=1.2).encode(x="x:Q", y="y:Q"))
            layers.append(alt.Chart(S_).mark_text(dx=7, dy=7, fontSize=9, color=C_TEXT, align="left").encode(x="x:Q", y="y:Q", text="sym:N"))
        layers.append(alt.Chart(D.loc[[pick]]).mark_point(size=240, shape="circle", filled=False, color=C_ACCENT, strokeWidth=2.5).encode(x="x:Q", y="y:Q"))
        layers.append(alt.Chart(D.loc[[pick]]).mark_text(dx=10, dy=-10, fontSize=12, fontWeight="bold", color=C_ACCENT, align="left").encode(
            x="x:Q", y="y:Q", text="sym:N"))
    mv_key = F_["mv"].abs() if X["mv_mode"] != "all" else F_["fc_pct"].abs()
    lab = [t for t in mv_key.sort_values(ascending=False).index[:VX_LABELS] if t != pick and t not in sim_names]
    if lab:
        layers.append(alt.Chart(F_.loc[lab]).mark_text(dx=7, dy=-6, fontSize=9, color=C_MUTED, align="left").encode(x="x:Q", y="y:Q", text="sym:N"))
    show_chart(_alt(alt.layer(*layers).properties(
        title=f"Today's profiles on two axes: {len(F_):,} names in view with a full profile (gray: the rest of the list); "
              f"{pick} and its {len(sim_names)} closest names"), 540))
    pct_ = float(sum(pc["ev"]))
    note(f"The two axes keep {pct_:.0%} of how today's profiles differ ({len(pc['feats'])} name-level features, standardized). "
         f"Arrows: where each feature pulls a name. The lines join {pick} to its eight closest profiles by the full distance, "
         "so a line can cross the map when two names differ on features the flat view hides.")


def _ax_archetypes(X: Dict[str, Any]) -> None:
    A, view, h = X.get("arch") or {}, X["view"], X["h"]
    if not A:
        note("Archetypes need a year of history and at least 30 names with a full profile.")
        return
    feats, names = A["feats"], list(A["names"])
    R = A["rec"].copy()
    R["in_view"] = [int((view["arch"] == a_).sum()) if "arch" in view else 0 for a_ in R["arch"]]
    R["med_pct"] = R["med"] * 100
    pick_a = X["T"].at[X["pick"], "arch"] if X["pick"] in X["T"].index and "arch" in X["T"] else ""
    if pick_a:
        r0 = R[R["arch"] == pick_a].iloc[0]
        md(f"<div class='note' style='color:var(--text)'>{_esc(X['pick'])} is in <b>{_esc(pick_a)}</b> ({int(r0['today'])} names today, "
           f"{int(r0['in_view'])} in view). Over five years, cases with this kind of profile went on to a median "
           f"{r0['med_pct']:+.2f}% against the median name over {h} sessions and beat it {r0['beat']:.0%} of the time "
           f"({int(r0['hist_dates'])} dates, {int(r0['hist_n']):,} cases).</div>")
    cf = [VX_SHORT.get(f, f) for f in feats]
    rec_c, beat_c = f"record {h}d %", "beat the median"
    xorder = ["type"] + cf + ["today", "in view", rec_c, beat_c]
    HF = pd.DataFrame([{"row": names[j], "col": cf[i], "v": float(A["prof"][j, i]), "lab": f"{A['prof'][j, i]:.0f}",
                        "d": float(A["prof"][j, i] - A["base"][i])} for j in range(len(names)) for i in range(len(feats))])
    HT = pd.DataFrame({"row": names, "col": "type", "a": names})
    HC = pd.DataFrame([{"row": a_, "col": c_, "lab": str(int(v_))} for a_, t_, iv in zip(R["arch"], R["today"], R["in_view"])
                       for c_, v_ in (("today", t_), ("in view", iv))])
    HR = pd.DataFrame([{"row": a_, "col": rec_c, "v": m_, "lab": f"{m_:+.2f}" if np.isfinite(m_) else ""} for a_, m_ in zip(R["arch"], R["med_pct"])])
    HB = pd.DataFrame([{"row": a_, "col": beat_c, "v": b_ * 100, "lab": f"{b_:.0%}" if np.isfinite(b_) else ""} for a_, b_ in zip(R["arch"], R["beat"])])
    xe = alt.X("col:N", sort=xorder, title=None, axis=alt.Axis(orient="top", labelAngle=-30, labelLimit=130, labelFontSize=10, labelOverlap=False))
    ye = alt.Y("row:N", sort=names, title=None, axis=alt.Axis(labelLimit=420, labelFontSize=11, labelOverlap=False))
    lim = max(0.05, float(np.nanmax(np.abs(R["med_pct"].to_numpy(float)))) if R["med_pct"].notna().any() else 0.05)
    blim = max(2.0, float(np.nanmax(np.abs(HB["v"].to_numpy(float) - 50))) if HB["v"].notna().any() else 2.0)
    layers = [
        alt.Chart(HF).mark_rect(stroke=C_BG, strokeWidth=1).encode(
            x=xe, y=ye, color=alt.Color("v:Q", scale=alt.Scale(domain=[0, 50, 100], range=list(AX_DIV), clamp=True),
                                        legend=alt.Legend(orient="bottom", title="avg percentile", gradientLength=160)),
            tooltip=[alt.Tooltip("row:N", title="archetype"), alt.Tooltip("col:N", title="feature"), alt.Tooltip("v:Q", format=".0f", title="average"),
                     alt.Tooltip("d:Q", format="+.0f", title="vs the list")]),
        alt.Chart(HT).mark_rect(stroke=C_BG, strokeWidth=1).encode(
            x=xe, y=ye, color=alt.Color("a:N", scale=alt.Scale(domain=names, range=VX_ARCH_COLORS[:len(names)]), legend=None)),
        alt.Chart(HC).mark_rect(stroke=C_BG, strokeWidth=1, color="#1c1c26").encode(x=xe, y=ye),
        alt.Chart(HR).mark_rect(stroke=C_BG, strokeWidth=1).encode(
            x=xe, y=ye, color=alt.Color("v:Q", scale=alt.Scale(domain=[-lim, 0, lim], range=list(AX_DIV), clamp=True), legend=None),
            tooltip=[alt.Tooltip("row:N", title="archetype"), alt.Tooltip("v:Q", format="+.3f", title=f"median {h}d vs the median name, %")]),
        alt.Chart(HB).mark_rect(stroke=C_BG, strokeWidth=1).encode(
            x=xe, y=ye, color=alt.Color("v:Q", scale=alt.Scale(domain=[50 - blim, 50, 50 + blim], range=list(AX_DIV), clamp=True), legend=None),
            tooltip=[alt.Tooltip("row:N", title="archetype"), alt.Tooltip("v:Q", format=".1f", title="beat the median, %")]),
    ]
    for D_ in (HF, HC, HR, HB):
        layers.append(alt.Chart(D_).mark_text(fontSize=10, color=C_TEXT).encode(x=xe, y=ye, text="lab:N"))
    show_chart(_alt(alt.layer(*layers).resolve_scale(color="independent").properties(
        title=f"Archetypes: each kind of profile today (average percentiles), how many names have it, and its five-year record over {h} sessions"),
        40 * len(names) + 200))
    note("Archetypes come from today's whole gated list; the counts in view follow the filters above. The record assigns every past "
         "case (five years, every 5 sessions) to its closest archetype, the same kind of profile in any market, and reads its "
         f"{h}-session return against the median name: the median, and how often it beat the median name.")


def _ax_vectors(X: Dict[str, Any]) -> None:
    if X["lv"] is None:
        note("The vector views need about a year of history after the alphas warm up.")
        return
    sec("Vectors: every name's profile today, side by side")
    md("<div class='note'>Each name is a vector of eleven readings: seven alpha categories, RS rating, nearness to the 52-week high, "
       "volatility and breadth. Names with similar vectors sit close together; the look-alikes search the same space across "
       "five years of history.</div>")
    c = st.columns([2.2, 1.2, 3])
    color_by = c[0].radio("Color by", list(VX_COLOR), format_func=VX_COLOR.get, horizontal=True, key="ax_color")
    c[1].number_input("Archetypes", 3, 8, VX_K, 1, key="ax_k", help="How many kinds of profile to group today's names into.")
    _ax_vector_map(X, color_by)
    sec("Archetypes: the kinds of profile on the list today, and how each has done")
    _ax_archetypes(X)
    sec(f"Profile matrix: the names in view, grouped by archetype (first {VX_MATRIX})")
    names = list(X["view"].index)
    if "arch" in X["view"]:
        ordA = {a_: i for i, a_ in enumerate((X.get("arch") or {}).get("names", []))}
        V_ = X["view"].assign(_a=X["view"]["arch"].map(ordA).fillna(99), _f=-X["view"]["fc_med"].fillna(-9))
        names = list(V_.sort_values(["_a", "_f"]).index)
    names = names[:VX_MATRIX]
    ch = _vx_heat_layers(names, X, "Each row is one name's vector (blue high, red low); right: the move and the look-alike forecast (%)",
                         show_text=len(names) <= 30)
    if ch is not None:
        show_chart(ch)
    with st.expander("How to read the vectors"):
        st.markdown(VX_GUIDE)


def _ax_one_alpha(X: Dict[str, Any]) -> None:
    ab, snap, comp, P, T, pick, nm, rot = X["ab"], X["snap"], X["comp"], X["P"], X["T"], X["pick"], X["nm"], X["rot"]
    sec(f"{pick}: why it ranks where it does, and its composite through time")
    cat_row = pd.Series({c_: snap.at[pick, f"cat_{c_}"] for c_ in CAT_ORDER})
    story = alpha_story(pick, comp, rot, cat_row, nm.get(pick, ""))
    mvs = " · ".join(f"{AX_MV_WIN[w_].lower()} {T.at[pick, f'mv{w_}']:+.1f}%" for w_ in AX_MV_WIN if np.isfinite(_n(T.at[pick, f"mv{w_}"], np.nan)))
    arch_s = f" Archetype: {T.at[pick, 'arch']}." if "arch" in T and T.at[pick, "arch"] else ""
    md(f"<div class='note' style='color:var(--text)'>{_esc(story)} Moves: {_esc(mvs)}.{_esc(arch_s)}</div>")
    WF, raw = alpha_attribution(cat_row)
    hist = pd.DataFrame({"Composite": comp[pick]})
    for c_ in CAT_ORDER:
        if c_ in ab["cats"]:
            v_ = ab["cats"][c_][pick]
            hist[CAT_LABEL[c_]] = (100.0 - v_) if c_ == "MRV" else v_
    hist = hist.iloc[-120:]
    cc = st.columns([1, 1.35])
    with cc[0]:
        if len(WF) > 2:
            order_ = list(WF["step"])
            WF["lab"] = [f"{d_:+.1f}" if np.isfinite(_n(d_, np.nan)) else f"{e_:.1f}" for d_, e_ in zip(WF["contrib"], WF["end"])]
            WF["right"] = WF[["start", "end"]].max(axis=1)
            yb = alt.Y("step:N", sort=order_, title=None, axis=alt.Axis(labelLimit=200, labelFontSize=11))
            bars = alt.Chart(WF).mark_bar(size=16, cornerRadius=2).encode(
                y=yb, x=alt.X("start:Q", title="composite raw score (0-100); dashed = neutral 50", scale=alt.Scale(domain=[0, 100])),
                x2="end:Q", color=alt.Color("kind:N", scale=alt.Scale(domain=["up", "down", "total"], range=[C_BLUE, C_RED, "#5a5548"]), legend=None),
                tooltip=["step", alt.Tooltip("score:Q", format=".0f", title="category score"), alt.Tooltip("weight:Q", format=".0%", title="weight"),
                         alt.Tooltip("contrib:Q", format="+.2f", title="pull"), alt.Tooltip("end:Q", format=".1f", title="running total")])
            txt = alt.Chart(WF).mark_text(dx=5, align="left", fontSize=10, color=C_TEXT).encode(y=yb, x="right:Q", text="lab:N")
            mid = alt.Chart(pd.DataFrame({"v": [50.0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="v:Q")
            show_chart(_alt(alt.layer(mid, bars, txt).properties(
                title=f"Why {pick} scores {raw:.1f} raw (rank {T.at[pick, 'composite']:.0f} after re-ranking)"), 34 * len(WF) + 60))
    with cc[1]:
        L_ = hist.reset_index().melt(hist.index.name or "index", var_name="row", value_name="v")
        L_ = L_.rename(columns={L_.columns[0]: "date"})
        nxt = pd.Series(hist.index[1:].append(pd.DatetimeIndex([hist.index[-1] + pd.offsets.BDay(1)])), index=hist.index)
        L_["end"] = L_["date"].map(nxt)
        order_h = list(hist.columns)
        show_chart(_alt(_ax_heat(L_, order_h, (0, 50, 100), f"{pick}: each category's percentile, last {len(hist)} sessions",
                                 ".0f", "percentile"), 36 * len(order_h) + 120))
    px_ = P["close"][pick].dropna().iloc[-250:]
    cp_ = comp[pick].reindex(px_.index)
    ent = cp_[(cp_ >= AX_TOP) & (cp_.shift(1) < AX_TOP)]
    pdf = pd.DataFrame({"date": px_.index, "close": px_.values, "composite": cp_.values})
    lo_, hi_ = float(px_.min()) * 0.97, float(px_.max()) * 1.03
    pl = alt.Chart(pdf).mark_line(color=C_TEXT, strokeWidth=1.5).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %y", labelAngle=0, grid=False)),
        y=alt.Y("close:Q", title="close (log)", scale=alt.Scale(type="log", domain=[lo_, hi_], nice=False), axis=alt.Axis(format=",.0f")),
        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("close:Q", format=",.2f"), alt.Tooltip("composite:Q", format=".0f")])
    tri = alt.Chart(pd.DataFrame({"date": ent.index, "close": px_.reindex(ent.index).values})).mark_point(
        shape="triangle-up", filled=True, size=90, color=NC_A, stroke=C_BG, strokeWidth=1).encode(
        x="date:T", y="close:Q", tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d", title="entered the top decile")])
    show_chart(_alt(alt.layer(pl, tri).properties(title=f"{pick}: price, last {len(px_)} sessions (triangles: entered the top decile)"), 240))
    pdf["avg"] = pd.Series(cp_.values).rolling(AX_LEVEL_N, min_periods=AX_LEVEL_N).mean().values
    xc = alt.X("date:T", title=None, axis=alt.Axis(format="%b %y", labelAngle=0, grid=False))
    cl = alt.Chart(pdf).mark_line(color="#5a5548", strokeWidth=1).encode(
        x=xc, y=alt.Y("composite:Q", title="composite", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("composite:Q", format=".0f"),
                 alt.Tooltip("avg:Q", format=".0f", title=f"{AX_LEVEL_N}-session average")])
    ca = alt.Chart(pdf).mark_line(color=NC_A, strokeWidth=2).encode(x=xc, y="avg:Q")
    bands = alt.Chart(pd.DataFrame({"v": [AX_BOTTOM, 50.0, AX_TOP]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(y="v:Q")
    show_chart(_alt(alt.layer(bands, cl, ca).properties(
        title=f"Composite (gray) and its {AX_LEVEL_N}-session average (blue); dashed at 10, 50 and 90"), 140))
    with st.expander(f"Every alpha for {pick}, and the raw score's distribution"):
        r = snap.loc[pick]
        det = pd.DataFrame([{"alpha": f"#{aid}", "category": ID_TO_CAT[aid], "in composite": aid in SELECTED,
                             "what it measures": ALPHA_DESC.get(aid, ""), "value": r.get(f"a{aid}"),
                             "pct": r.get(f"a{aid}_pct")} for aid in sorted(ID_TO_CAT)])
        show_df(det, height=320, column_config={"value": st.column_config.NumberColumn(format="%.4g"),
                                                "pct": st.column_config.NumberColumn(format="%.0f")})
        hd = pd.DataFrame({"raw": snap["raw"].dropna()})
        ch = alt.Chart(hd, title="Raw average-of-percentiles across the list (why it is re-ranked)").mark_bar(color=C_ACCENT2).encode(
            x=alt.X("raw:Q", bin=alt.Bin(maxbins=30), title=None), y=alt.Y("count()", title=None))
        show_chart(_alt(ch, 200))


def _ax_one_lookalikes(X: Dict[str, Any]) -> None:
    FT, lv, Rall, T, pick, nm, h, stop_k = X["FT"], X["lv"], X["Rall"], X["T"], X["pick"], X["nm"], X["h"], X["stop_k"]
    sec(f"Look-alikes: past cases with {pick}'s profile today, and what happened next")
    if lv is None or pick not in lv["tickers"]:
        note("No look-alikes for this name: it needs a full profile today and a year of history on the list.")
        return
    nb = lv["nb"]
    row = lv["tickers"].index(pick)
    sel = nb[row][nb[row] >= 0]
    dist = lv["nd"][row][:len(sel)]
    y_, r_ = FT["yh"][h][sel].astype(float), Rall[sel]
    pos_, jj_ = FT["hpos"][sel], FT["hj"][sel]
    n_dates, n_names = len(np.unique(pos_)), len(np.unique(jj_))
    rf = r_[np.isfinite(r_)]
    es = expectancy_stats(rf, n_eff=n_dates) if len(rf) >= 10 else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med_, beat_ = float(np.nanmedian(y_)), float(np.nanmean(y_[np.isfinite(y_)] > 0))
    tight = float(np.median(dist) / lv["d0"]) if lv["d0"] > 0 and len(dist) else np.nan
    ag = T.at[pick, "agree"] if "agree" in T else ""
    kel = _n(es.get("kelly_shrunk"), 0.0)
    kpi_row([kpi_html("Look-alikes", f"{len(sel)}", f"{n_dates} dates, {n_names} tickers; tightness {tight:.0%}",
                      "good" if tight < 0.4 else ("warn" if tight > 0.7 else "")),
             kpi_html("Median vs the list", f"{med_ * 100:+.2f}%", f"{h}-session return minus the median name", "good" if med_ > 0 else "bad"),
             kpi_html("Beat the median", f"{beat_:.0%}", "share of look-alikes ahead of the median name",
                      "good" if beat_ > 0.55 else ("bad" if beat_ < 0.45 else "")),
             kpi_html("E[R]", f"{_n(es.get('er'), np.nan):+.2f}R" if es else "n/a",
                      f"win {es['win']:.0%}, payoff {es['payoff']:.1f}; {stop_k:g}-ATR stop, out after {h}" if es else "too few outcomes",
                      "good" if _n(es.get("er"), 0) > 0 else ("bad" if es else "")),
             kpi_html("Kelly, shrunk", f"{kel:.1%}" if es else "n/a",
                      ("shrunk to zero: the edge is too small for this many dates" if es and kel <= 0 and _n(es.get("er"), 0) > 0
                       else "no edge to size" if es and kel <= 0 else "of capital at risk per trade, shrunk for the sample size"),
                      "good" if kel > 0 else ""),
             kpi_html("Composite today", f"{T.at[pick, 'composite']:.0f}", ag, "good" if ag == "Both strong" else
                      ("warn" if ag in ("Composite only", "Look-alikes only") else ("bad" if ag == "Both weak" else "")))])
    if len(sel):
        first = int(np.argmin(dist))
        story = (f"{pick}{(' · ' + nm[pick]) if nm.get(pick) else ''}: its {len(sel)} closest past cases ({n_dates} dates, {n_names} tickers) "
                 f"went on to a median {med_ * 100:+.1f}% against the median name over {h} sessions, and {beat_:.0%} of them beat it. "
                 f"The closest is {FT['cols'][jj_[first]]} on {FT['idx'][pos_[first]]:%b %d, %Y} ({y_[first] * 100:+.1f}%"
                 + (f", {r_[first]:+.1f}R" if np.isfinite(r_[first]) else "") + ").")
        md(f"<div class='note' style='color:var(--text)'>{_esc(story)}</div>")
    feats = FT["used"]
    xn = FT["X"][len(FT["grid"]) - 1, lv["jq"][row]].astype(float)
    Xn = FT["Xh"][sel].astype(float)
    prof = pd.DataFrame({"feature": feats, "name": xn, "lo": np.percentile(Xn, 25, axis=0), "med": np.median(Xn, axis=0),
                         "hi": np.percentile(Xn, 75, axis=0)})
    cc = st.columns([1, 1.25])
    with cc[0]:
        yf = alt.Y("feature:N", sort=feats, title=None, axis=alt.Axis(labelLimit=200, labelFontSize=11, labelOverlap=False))
        xs = alt.X("lo:Q", title="percentile across the list (breadth: %)", scale=alt.Scale(domain=[0, 100]))
        band = alt.Chart(prof).mark_bar(size=12, cornerRadius=3, color=C_BLUE, opacity=0.35).encode(
            y=yf, x=xs, x2="hi:Q", tooltip=["feature", alt.Tooltip("lo:Q", format=".0f", title="look-alikes 25th pct"),
                                            alt.Tooltip("med:Q", format=".0f", title="look-alikes median"),
                                            alt.Tooltip("hi:Q", format=".0f", title="look-alikes 75th pct"), alt.Tooltip("name:Q", format=".0f", title=pick)])
        tick = alt.Chart(prof).mark_tick(color=C_BLUE, thickness=2.5, size=16).encode(y=yf, x="med:Q")
        dot = alt.Chart(prof).mark_circle(size=90, color=C_ACCENT, stroke=C_BG, strokeWidth=1, opacity=1).encode(
            y=yf, x="name:Q", tooltip=["feature", alt.Tooltip("name:Q", format=".0f", title=pick)])
        mid = alt.Chart(pd.DataFrame({"v": [50.0]})).mark_rule(color=C_MUTED, strokeDash=[3, 3]).encode(x="v:Q")
        show_chart(_alt(alt.layer(mid, band, tick, dot).properties(
            title=f"{pick} today (amber) vs its look-alikes then (blue: middle half and median)"), 30 * len(feats) + 80))
    with cc[1]:
        PT = la_paths(X["P"], pos_, jj_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            qs = {q_: np.nanpercentile(PT, q_, axis=0) for q_ in (10, 25, 50, 75, 90)}
        cnt = np.isfinite(PT).sum(axis=0)
        FP = pd.DataFrame({"s": np.arange(1, PT.shape[1] + 1), **{f"q{q_}": v * 100 for q_, v in qs.items()}, "n": cnt})
        FP = FP[FP["n"] >= max(10, len(sel) // 3)]
        xsx = alt.X("s:Q", title="sessions after the signal (entry at the next open)", scale=alt.Scale(domain=[1, AX_PATH_H], nice=False),
                    axis=alt.Axis(values=[1, 5, 10, 15, 20]))
        a90 = alt.Chart(FP).mark_area(color=C_BLUE, opacity=0.08).encode(x=xsx, y=alt.Y("q10:Q", title="return minus the median name, %"), y2="q90:Q")
        a50 = alt.Chart(FP).mark_area(color=C_BLUE, opacity=0.2).encode(x=xsx, y="q25:Q", y2="q75:Q")
        ln = alt.Chart(FP).mark_line(color=C_BLUE, strokeWidth=2.2).encode(
            x=xsx, y="q50:Q", tooltip=[alt.Tooltip("s:Q", title="session"), alt.Tooltip("q50:Q", format="+.2f", title="median %"),
                                        alt.Tooltip("q25:Q", format="+.2f", title="25th pct"), alt.Tooltip("q75:Q", format="+.2f", title="75th pct"),
                                        alt.Tooltip("q10:Q", format="+.2f", title="10th pct"), alt.Tooltip("q90:Q", format="+.2f", title="90th pct"), "n"])
        zero = alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(color=C_MUTED).encode(y="v:Q")
        hz = alt.Chart(pd.DataFrame({"s": [h]})).mark_rule(color=C_ACCENT, strokeDash=[4, 3]).encode(x="s:Q")
        show_chart(_alt(alt.layer(a90, a50, zero, hz, ln).properties(
            title=f"What the look-alikes did next: median, middle half, 10th-90th (dashed: {h} sessions)"), 30 * len(feats) + 80))
    cc = st.columns([1, 1.25])
    with cc[0]:
        if len(rf):
            Hd = pd.DataFrame({"r": np.clip(rf, -3.0, 6.0)})
            Hd["side"] = np.where(rf > 0, "win", "loss")
            hist_ = alt.Chart(Hd).mark_bar(cornerRadius=2).encode(
                x=alt.X("r:Q", bin=alt.Bin(step=0.5, extent=[-3, 6]), title=f"R multiple ({stop_k:g}-ATR stop, out after {h}; clipped at -3 and +6)"),
                y=alt.Y("count()", title="look-alikes"),
                color=alt.Color("side:N", scale=alt.Scale(domain=["win", "loss"], range=[C_BLUE, C_RED]), legend=None))
            er_ = alt.Chart(pd.DataFrame({"v": [float(rf.mean())]})).mark_rule(color=C_ACCENT, strokeWidth=2).encode(x="v:Q")
            show_chart(_alt(alt.layer(hist_, er_).properties(title=f"Their outcomes in R (amber: E[R] {rf.mean():+.2f}R)"), 260))
    with cc[1]:
        order = np.argsort(dist)[:LA_SHOW]
        hgs = FT["hg"][sel[order]]
        tb = pd.DataFrame({"ticker": FT["cols"][jj_[order]], "date": [FT["idx"][p_].date() for p_ in pos_[order]],
                           "tight": dist[order] / lv["d0"] * 100, "comp then": FT["comp"][hgs, jj_[order]],
                           **{f"{hh}d": [f"{v:+.1f}%" if np.isfinite(v) else "pending" for v in FT["ex"][hh][hgs, jj_[order]] * 100]
                              for hh in LA_H}, "R": r_[order]})
        md(f"<div class='note'>The {len(order)} closest past cases: return vs the median name 5, 10 and 20 sessions on, and the trade in R</div>")
        N_ = st.column_config.NumberColumn
        show_df(tb, height=40 + 35 * len(tb), column_config={
            "tight": N_("Tight", format="%.0f%%", help="Distance as a share of the typical gap between two random profiles"),
            "comp then": N_("Comp then", format="%.0f"), **{f"{hh}d": st.column_config.TextColumn(f"{hh}d") for hh in LA_H},
            "R": N_(format="%+.2f")})


def _ax_one_similar(X: Dict[str, Any]) -> None:
    lv, T, pick, h, w = X["lv"], X["T"], X["pick"], X["h"], X["mv_w"]
    sec(f"Similar names today: the profiles on the list closest to {pick}'s")
    if lv is None or pick not in lv["tickers"]:
        note("Needs a full profile for this name today.")
        return
    o, d = vx_similar(lv["Zq"], lv["tickers"].index(pick))
    sim = [lv["tickers"][i] for i in o]
    S = pd.DataFrame({"ticker": sim, "tight": d / lv["d0"] * 100 if lv["d0"] > 0 else np.nan})
    for c_, src in (("move", f"mv{w}"), ("composite", "composite"), ("fc", "fc_med"), ("arch", "arch"), ("name", "name")):
        S[c_] = [T.at[t, src] if t in T.index and src in T else np.nan for t in sim]
    S["fc"] = S["fc"].astype(float) * 100
    S["gated"] = S["ticker"].isin(X["liq"].index)
    cc = st.columns([1, 1.3])
    with cc[0]:
        N_ = st.column_config.NumberColumn
        show_df(S, height=40 + 35 * len(S), column_config={
            "tight": N_("Tight", format="%.0f%%", help="Distance as a share of the typical gap between two random profiles"),
            "move": N_(f"move {AX_MV_WIN[w].lower()} %", format="%+.1f"), "composite": N_("Composite", format="%.0f"),
            "fc": N_(f"Look-alikes {h}d %", format="%+.2f"), "arch": st.column_config.TextColumn("archetype", width=180),
            "gated": st.column_config.CheckboxColumn("passes the gate")})
        note("Same distance as the look-alikes (Mahalanobis on the whitened profile), searched across today's list instead of "
             "across history. Names that moved together today with similar profiles are a theme; one that has not moved yet is a laggard to watch.")
    with cc[1]:
        ch = _vx_heat_layers([pick] + sim, X, f"{pick} (top row) and its {len(sim)} closest profiles today", show_text=True, legend=False)
        if ch is not None:
            show_chart(ch)


def _ax_record(X: Dict[str, Any]) -> None:
    rec, ict, icw, scores, h, k = X["rec"], X["ict"], X["icw"], X["scores"], X["h"], X["k"]
    sec(f"Which categories are paying: weekly rank IC against the next 5 sessions (last {AX_WEEKS} weeks)")
    if len(icw):
        W_ = icw.rename(columns={"week": "date", "score": "row", "ic": "v"}).copy()
        W_["end"] = W_["date"] + pd.Timedelta(days=7)
        order_w = list(scores)
        show_chart(_alt(_ax_heat(W_, order_w, (-0.15, 0.0, 0.15), "Blue weeks rewarded the score; red weeks punished it", "+.3f",
                                 "rank IC"), 36 * len(order_w) + 120))
        note("Each cell is the average of that week's daily cross-sectional rank correlations between the score and the return "
             "from the next open to the close 5 sessions later. Around +0.05 is a strong week for a daily factor; read runs of color.")
    else:
        note("Needs a few weeks of history after the warm-up.")
    sec("The composite's record (your list, survivors only)")
    cur, dec = rec.get("curve", pd.DataFrame()), rec.get("deciles", pd.DataFrame())
    c1, c2 = st.columns([3, 2])
    with c1:
        if len(cur):
            A_ = cur.assign(med=cur["median"] * 100, lo=cur["q25"] * 100, hi=cur["q75"] * 100)
            gs = alt.Scale(domain=["top decile (90+)", "bottom decile (10 or less)"], range=[C_BLUE, C_RED])
            xh = alt.X("h:Q", title="sessions after the signal (entry at the next open)", scale=alt.Scale(domain=[1, AX_PATH_H + 4], nice=False),
                       axis=alt.Axis(values=[1, 5, 10, 15, 20]))
            band = alt.Chart(A_).mark_area(opacity=0.12).encode(x=xh, y=alt.Y("lo:Q", title="return minus the universe median, %"), y2="hi:Q",
                                                                color=alt.Color("group:N", scale=gs, legend=None))
            ends = A_[A_["h"] == A_["h"].max()].assign(short=lambda d_: d_["group"].str.split(" ").str[0] + " decile")
            etxt = alt.layer(*[alt.Chart(ends[ends["group"] == g_]).mark_text(dx=6, dy=dy_, align="left", fontSize=10).encode(
                x=xh, y="med:Q", text="short:N", color=alt.Color("group:N", scale=gs, legend=None))
                for g_, dy_ in (("top decile (90+)", -8), ("bottom decile (10 or less)", 10))])
            ln = alt.Chart(A_).mark_line(strokeWidth=2).encode(
                x=xh, y="med:Q", color=alt.Color("group:N", scale=gs, legend=None),
                tooltip=["group", "h", alt.Tooltip("med:Q", format="+.2f", title="median %"), alt.Tooltip("lo:Q", format="+.2f", title="25th pct"),
                         alt.Tooltip("hi:Q", format="+.2f", title="75th pct"), alt.Tooltip("beat:Q", format=".0%", title="beat the median"), "n"])
            zero = alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(color=C_MUTED).encode(y="v:Q")
            show_chart(_alt(alt.layer(band, zero, ln, etxt).properties(title="Top (blue) vs bottom (red) decile: median path and middle half"), 300))
    with c2:
        if len(dec) and "mean_5" in dec:
            D_ = dec.assign(m5=dec["mean_5"] * 100, sign=np.where(dec["mean_5"] >= 0, "up", "down"))
            bar = alt.Chart(D_).mark_bar(size=18, cornerRadius=2).encode(
                x=alt.X("decile:O", title="composite decile (10 = top)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("m5:Q", title="5-session return vs the average name, %"),
                color=alt.Color("sign:N", scale=alt.Scale(domain=["up", "down"], range=[C_BLUE, C_RED]), legend=None),
                tooltip=["decile", alt.Tooltip("m5:Q", format="+.2f", title="mean 5-session %"), alt.Tooltip("median_5:Q", format="+.2%", title="median"),
                         alt.Tooltip("beat_5:Q", format=".0%", title="beat the median"), alt.Tooltip("mean_20:Q", format="+.2%", title="mean 20-session"), "n"])
            zero = alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(color=C_MUTED).encode(y="v:Q")
            show_chart(_alt(alt.layer(bar, zero).properties(title="Does the ranking sort returns in order?"), 300))
    if rec.get("dates"):
        note(f"{rec['dates']} signal dates from {rec['start']:%b %Y} to {rec['end']:%b %Y}, one every {AX_STEP} sessions. "
             "Survivors only (today's list), so the absolute level flatters; the gap between top and bottom is the read.")
    if len(ict):
        G_ = ict.copy()
        G_["sig"] = np.where(G_["t"].abs() >= 2, "t 2+", "t under 2")
        G_["lab"] = G_["ic"].map(lambda v: f"{v:+.3f}" if np.isfinite(v) else "")
        order_s = list(scores)
        base_ = alt.Chart(G_).encode(x=alt.X("h:O", title="horizon (sessions after the signal)", axis=alt.Axis(labelAngle=0)),
                                     y=alt.Y("score:N", sort=order_s, title=None, axis=alt.Axis(labelLimit=200, labelFontSize=11, labelOverlap=False)))
        cells = base_.mark_rect(stroke=C_BG, strokeWidth=1.5).encode(
            color=alt.Color("ic:Q", scale=alt.Scale(domain=[-0.06, 0, 0.06], range=list(AX_DIV), clamp=True),
                            legend=alt.Legend(orient="top", title="mean rank IC", gradientLength=180)),
            opacity=alt.Opacity("sig:N", scale=alt.Scale(domain=["t 2+", "t under 2"], range=[1.0, 0.35]), legend=None),
            tooltip=["score", "h", alt.Tooltip("ic:Q", format="+.4f", title="mean IC"), alt.Tooltip("t:Q", format="+.1f", title="t (Newey-West)"), "dates"])
        txt = base_.mark_text(fontSize=10, color=C_TEXT).encode(text="lab:N")
        show_chart(_alt(alt.layer(cells, txt).properties(title="How long each score's edge lasts: mean rank IC by horizon"), 40 * len(order_s) + 140))
        note("Faded cells have a Newey-West t under 2. A category whose IC peaks at 1-3 sessions and fades is a short-term "
             "timing tool; one that holds or grows to 20 sessions is a holding signal.")
    sec("Do the look-alikes earn their place? Walk-forward test against the composite")
    if X["lv"] is None:
        note("Look-alikes need about a year of history after the alphas warm up.")
    else:
        FT = X["FT"]
        wkey = ("la_walk",) + X["akey"] + (k,)
        store = _compute_store()
        if st.button("Run the walk-forward test", key="la_walk_btn",
                     help="About 10 seconds for 500 names, 20 for 1,800. Look-alikes come only from cases that had finished before each test date."):
            bar_ = st.progress(0.0, text="Walking forward")
            store[wkey] = la_walk(FT, k, progress=lambda f: bar_.progress(float(min(max(f, 0.0), 1.0)), text=f"Walking forward: {f:.0%}"))
            bar_.empty()
        W = store.get(wkey)
        if not W:
            note("Runs every look-alike forecast as it would have stood on past dates and ranks it against what happened, next to "
                 "the composite and a linear fit on the same features.")
        elif not len(W["summary"]):
            note("Not enough history for a walk-forward test: it needs 60 dates of complete look-alike history before the first test date.")
        else:
            S = W["summary"]
            txt_, tone = la_verdict(S, h)
            s_ = S.set_index(["method", "h"])

            def _t(m_):
                if (m_, h) not in s_.index:
                    return kpi_html(m_, "n/a")
                r0 = s_.loc[(m_, h)]
                return kpi_html(m_, f"{r0['ic']:+.3f}", f"mean rank IC at {h}; t {r0['t']:+.1f}; IC above 0 on {r0['hit']:.0%} of dates",
                                "good" if r0["ic"] > 0 and r0["t"] >= 2 else ("bad" if r0["ic"] < 0 else ""))
            kpi_row([_t(m_) for m_ in LA_METHODS])
            md(f"<div class='{'warnbox' if tone == 'bad' else 'note'}' style='color:var(--text)'>{_esc(txt_)}</div>")
            cc = st.columns([1, 1])
            with cc[0]:
                G2 = S.copy()
                G2["sig"] = np.where(G2["t"].abs() >= 2, "t 2+", "t under 2")
                cm = alt.Scale(domain=LA_METHODS, range=[LA_METHOD_COLOR[m_] for m_ in LA_METHODS])
                bars_ = alt.Chart(G2).mark_bar(cornerRadius=2).encode(
                    x=alt.X("h:O", title="horizon (sessions)", axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("method:N", sort=LA_METHODS),
                    y=alt.Y("ic:Q", title="mean rank IC"),
                    color=alt.Color("method:N", scale=cm, legend=alt.Legend(orient="top", title=None, columns=2, labelLimit=260, labelFontSize=11)),
                    opacity=alt.Opacity("sig:N", scale=alt.Scale(domain=["t 2+", "t under 2"], range=[1.0, 0.45]), legend=None),
                    tooltip=["method", "h", alt.Tooltip("ic:Q", format="+.4f", title="mean IC"), alt.Tooltip("t:Q", format="+.1f", title="t (Newey-West)"),
                             alt.Tooltip("hit:Q", format=".0%", title="dates with IC > 0"), "dates"])
                zero = alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(color=C_MUTED).encode(y="v:Q")
                show_chart(_alt(alt.layer(zero, bars_).properties(title="Out-of-sample rank IC by horizon (faded: t under 2)"), 300))
            with cc[1]:
                Dm = W["deciles"]
                Dh = Dm[Dm["h"] == h].assign(exp=lambda d_: d_["ex"] * 100) if len(Dm) else pd.DataFrame()
                if len(Dh):
                    cm = alt.Scale(domain=LA_METHODS, range=[LA_METHOD_COLOR[m_] for m_ in LA_METHODS])
                    xd = alt.X("decile:O", title="forecast decile on the test date (10 = best)", axis=alt.Axis(labelAngle=0))
                    lnd = alt.Chart(Dh).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=36)).encode(
                        x=xd, y=alt.Y("exp:Q", title=f"{h}-session return vs the median name, %"), color=alt.Color("method:N", scale=cm, legend=None),
                        tooltip=["method", "decile", alt.Tooltip("exp:Q", format="+.2f", title="mean %")])
                    zero = alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(color=C_MUTED).encode(y="v:Q")
                    show_chart(_alt(alt.layer(zero, lnd).properties(title="Does each forecast sort what happened, in order?"), 300))
            note(f"{W['tested']} test dates from {W['start']:%b %Y} to {W['end']:%b %Y}, one every {LA_TEST_EVERY * LA_STEP} sessions, up to "
                 f"{LA_TEST_NAMES} names each; look-alikes drawn only from cases whose 20-session outcome was complete by the test date; "
                 f"whitening and the linear fit re-estimated each date ({W['secs']:.0f} s). Survivors only, as everywhere on this tab.")
    with st.expander("How the alpha stories work, and their limits"):
        st.markdown(ALPHA_STORY_GUIDE)
    with st.expander("How the look-alikes work, and their limits"):
        st.markdown(LA_GUIDE)
    with st.expander("How to read the vectors"):
        st.markdown(VX_GUIDE)
    note("MRV is inverted in the composite (a high mean-reversion reading counts against a name). Category signs are "
         "assumptions: #101 and #53 in CND are mechanically opposed, so that category partly cancels itself.")


def render_alphas(ab, cfg, ginfo, src_counts, refuse) -> None:
    if ab is None:
        warnbox("Alphas need at least 10 names with daily history. Check the universe and data source.")
        return
    snap, comp, P = ab["snap"], ab["composite"], ab["P"]
    akey = (str(ab["asof"]), comp.shape)
    uni = cfg.get("uni")
    info = uni.drop_duplicates("ticker").set_index("ticker") if uni is not None and "ticker" in uni else pd.DataFrame()
    nm = info["name"].to_dict() if "name" in info else {}
    th = info["theme"].to_dict() if "theme" in info else {}
    rot, tails = memo(("ax_rot",) + akey, lambda: alpha_rotation(comp))
    dv = memo(("ax_dv",) + akey, lambda: (P["close"] * P["volume"]).iloc[-20:].median() / 1e6)
    mv = memo(("ax_mv",) + akey, lambda: ax_moves(P["close"]))
    scores = alpha_scores(ab)
    rec = memo(("ax_rec",) + akey, lambda: alpha_record(comp, P))
    ict = memo(("ax_ic",) + akey, lambda: alpha_ic_table(scores, P))
    icw = memo(("ax_icw",) + akey, lambda: alpha_ic_weekly(scores, P))
    # ---- controls: liquidity gate, rotation, movers, look-alike settings
    c = st.columns([2.0, 1, 1, 2.4])
    q = c[0].text_input("Filter tickers", "", key="alpha_q").upper().strip()
    px_min = c[1].number_input("Min price", 0.0, 1000.0, 5.0, 1.0, key="ax_px")
    dv_min = c[2].number_input("Min $ vol (M)", 0.0, 1000.0, 5.0, 1.0, key="ax_dv")
    show = c[3].selectbox("Rotation", list(AX_SHOW), format_func=AX_SHOW.get, key="ax_show")
    c = st.columns([2.0, 1.1, 1.0, 2.3])
    mv_mode = c[0].selectbox("Movers", list(AX_MOVERS), format_func=AX_MOVERS.get, key="ax_mv",
                             help="Keep only names that moved at least the minimum over the window, close to close.")
    mv_w = int(c[1].selectbox("Move over", list(AX_MV_WIN), format_func=AX_MV_WIN.get, key="ax_mv_w"))
    mv_min = float(c[2].number_input("Min move %", 0.0, 200.0, 3.0, 0.5, key="ax_mv_min", disabled=mv_mode == "all"))
    ss = st.session_state
    with c[3].popover(f"Look-alikes: {ss.get('la_h', 10)} sessions, {ss.get('la_k', LA_K)} per name, "
                      f"{'relevance' if ss.get('la_mode') == 'relevance' else 'closest'}"):
        h = int(st.selectbox("Horizon (sessions)", list(LA_H), index=1, key="la_h"))
        k = int(st.number_input("Look-alikes per name", 20, 200, LA_K, 10, key="la_k"))
        mode = st.radio("Pick them by", list(LA_MODES), format_func=LA_MODES.get, key="la_mode",
                        help="Closest: the nearest profiles. Relevance: among the 300 nearest, the ones furthest from the "
                             "average profile first (Czasonis, Kritzman and Turkington).")
        stop_k = float(st.number_input("Stop for R (ATR)", 0.5, 6.0, LA_STOP_K, 0.5, key="la_stop",
                                       help="R outcomes: stop this many ATR(14) under the signal close, no target, out after the horizon."))
    n_arch = int(ss.get("ax_k", VX_K))
    # ---- look-alikes and archetypes for the whole list
    FT = memo(("la_ft",) + akey, lambda: la_features(ab))
    lv = None
    if FT["used"] and len(FT["hdates"]) >= 40:
        lv = memo(("la_live",) + akey + (h, k, mode), lambda: la_live(FT, h, k, mode))
        if lv["table"].empty:
            lv = None
    Rall, arch = None, {}
    T = snap[["composite", "raw"] + [f"cat_{c_}" for c_ in CAT_ORDER]].join(rot[["level", "mom", "quad", "new_top", "comp_prev"]])
    T["dv_m"], T["close"] = dv.reindex(T.index), P["close"].iloc[-1].reindex(T.index)
    T = T.join(mv)
    T["name"], T["theme"] = [nm.get(t, "") for t in T.index], [th.get(t, "") for t in T.index]
    for c_ in ("fc_med", "beat", "er", "win", "dates", "tight"):
        T[c_] = np.nan
    T["arch"], T["agree"] = "", ""
    if lv is not None:
        nb = lv["nb"]

        def _r_all():
            u = np.unique(nb[nb >= 0])
            r_ = np.full(len(FT["hpos"]), np.nan)
            r_[u] = la_r_outcomes(P, FT["atr"], FT["hpos"][u], FT["hj"][u], h, stop_k)
            return r_

        Rall = memo(("la_r",) + akey + (h, k, mode, stop_k), _r_all)
        RR = la_gather(Rall, nb)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            LT = lv["table"].assign(er=np.nanmean(RR, axis=1), win=(RR > 0).sum(axis=1) / np.maximum(np.isfinite(RR).sum(axis=1), 1))
        for c_ in ("fc_med", "beat", "er", "win", "dates", "tight"):
            T[c_] = LT[c_].reindex(T.index)
        arch = memo(("vx_arch",) + akey + (h, n_arch), lambda: vx_archetypes(FT, lv, n_arch, h))
        if arch:
            T.loc[arch["tickers"], "arch"] = [arch["names"][j] for j in arch["lab"]]
    liq = T[(T["close"] >= px_min) & (T["dv_m"].fillna(0) >= dv_min) & T["composite"].notna()].copy()
    if lv is not None and liq["fc_med"].notna().any():
        liq["agree"] = la_agree(liq["composite"], liq["fc_med"].rank(pct=True) * 100)
        T.loc[liq.index, "agree"] = liq["agree"]
    masks = {"all": pd.Series(True, index=liq.index), "leading": liq["quad"] == "Leading", "improving": liq["quad"] == "Improving",
             "weakening": liq["quad"] == "Weakening", "lagging": liq["quad"] == "Lagging", "top": liq["composite"] >= AX_TOP,
             "new": liq["new_top"].fillna(False).astype(bool)}
    keep = masks[show].reindex(liq.index).fillna(False).astype(bool) & ax_mover_mask(liq, mv_mode, mv_w, mv_min).reindex(liq.index).fillna(False)
    view = liq[keep]
    if q:
        view = view[view.index.str.contains(q, regex=False)]
    view = ax_sort_view(view, mv_mode, mv_w)
    # ---- headline
    pay_txt, pay_val = "n/a", np.nan
    if len(icw):
        recent = icw[icw["week"].isin(sorted(icw["week"].unique())[-4:]) & (icw["score"] != "Composite")]
        if len(recent):
            pay = recent.groupby("score")["ic"].mean().sort_values(ascending=False)
            pay_txt, pay_val = pay.index[0], float(pay.iloc[0])
    qc = view["quad"].value_counts()
    mvc = f"mv{mv_w}"
    med_mv = float(view[mvc].median()) if len(view) and view[mvc].notna().any() else np.nan
    flt = (f"moved {({'up': 'up', 'down': 'down'}).get(mv_mode, 'up or down')} {mv_min:g}%+ "
           f"{'today' if mv_w == 1 else 'over ' + AX_MV_WIN[mv_w]}" if mv_mode != "all" else "movers filter off")
    n_lo = int((view["agree"] == "Look-alikes only").sum())
    kpi_row([kpi_html("Names in view", f"{len(view):,}", f"of {len(liq):,} past the price and $ volume gate; {flt}", "info"),
             kpi_html(f"Median move, {AX_MV_WIN[mv_w].lower()}", f"{med_mv:+.1f}%" if np.isfinite(med_mv) else "n/a",
                      f"list median {T.loc[liq.index, mvc].median():+.1f}%" if len(liq) else "",
                      "good" if med_mv > 0 else ("bad" if med_mv < 0 else "")),
             kpi_html("Leading", int(qc.get("Leading", 0)), "in view: 10-session composite 50+ and rising", "good" if qc.get("Leading", 0) else ""),
             kpi_html("New to the top decile", int(view["new_top"].fillna(False).astype(bool).sum()), "in view: crossed 90 within 5 sessions", ""),
             kpi_html("Look-alikes only", n_lo, "in view: the composite misses them, their look-alikes did well", "good" if n_lo else ""),
             kpi_html("Paying lately", pay_txt, f"mean weekly IC {pay_val:+.3f}, last 4 weeks" if np.isfinite(pay_val) else "needs history",
                      "good" if pay_val > 0 else "bad" if pay_val < 0 else "")])
    asof_ = pd.Timestamp(ab["asof"]).date()
    note(f"As of {asof_} · industry groups {ginfo['industry']} + {ginfo['theme']} via theme ({ginfo['ungrouped']} ungrouped) · "
         f"{'price-neutral' if cfg['price_neutral'] else 'paper-literal'} formulas · VWAP coverage {pct(ab['vwap_cov'])}")
    if ab["vwap_cov"] < 0.9:
        warnbox("Some names have no VWAP (Yahoo bars). Their VWAP category is missing and the composite re-weights over the "
                "categories they do have.")
    if view.empty:
        note("No names match these filters. Lower the minimum move or widen the window.")
        return
    def _fmt(t):
        parts = [t, f"composite {T.at[t, 'composite']:.0f}"]
        m_ = _n(T.at[t, mvc], np.nan)
        if np.isfinite(m_):
            parts.append(f"{m_:+.1f}% {AX_MV_WIN[mv_w].lower()}")
        f_ = _n(T.at[t, "fc_med"], np.nan)
        if np.isfinite(f_):
            parts.append(f"look-alikes {f_ * 100:+.1f}%")
        if T.at[t, "arch"]:
            parts.append(str(T.at[t, "arch"]))
        return "  ·  ".join(parts)

    pick = st.selectbox("Name", list(view.index[:400]), key="alpha_pick", format_func=_fmt)
    X = {"ab": ab, "cfg": cfg, "snap": snap, "comp": comp, "P": P, "akey": akey, "T": T, "liq": liq, "view": view, "pick": pick,
         "nm": nm, "rot": rot, "tails": tails, "FT": FT, "lv": lv, "Rall": Rall, "arch": arch, "h": h, "k": k, "mode": mode,
         "stop_k": stop_k, "mv_mode": mv_mode, "mv_w": mv_w, "refuse": refuse, "scores": scores, "rec": rec, "ict": ict, "icw": icw}
    tabs = st.tabs(["Movers", "Vectors", "One name", "Record & tests"])
    with tabs[0]:
        for fn in (_ax_rotation, _ax_list_map, _ax_table):
            try:
                fn(X)
            except Exception as e:
                warnbox(f"{fn.__name__.strip('_').replace('_', ' ')}: {type(e).__name__}: {e}")
    with tabs[1]:
        try:
            _ax_vectors(X)
        except Exception as e:
            warnbox(f"Vectors: {type(e).__name__}: {e}")
    with tabs[2]:
        for fn in (_ax_one_alpha, _ax_one_lookalikes, _ax_one_similar):
            try:
                fn(X)
            except Exception as e:
                warnbox(f"{fn.__name__.strip('_').replace('_', ' ')}: {type(e).__name__}: {e}")
    with tabs[3]:
        try:
            _ax_record(X)
        except Exception as e:
            warnbox(f"Record & tests: {type(e).__name__}: {e}")
