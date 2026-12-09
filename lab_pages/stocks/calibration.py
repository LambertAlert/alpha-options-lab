"""Stocks > Calibration tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import io
import math
from typing import Any, Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    CAL_BUCKETS, C_ACCENT, C_BLUE, _alt, _ncdf, kpi_html, kpi_row, line_chart, note, pct, sec, show_chart, show_df,
    warnbox,
)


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


# ---- system testing: rank IC, fundamental law, PBO, deflated Sharpe ---------

def _norm_ppf(p: float) -> float:
    """Inverse standard normal (Acklam's rational approximation)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    p = min(max(p, 1e-12), 1 - 1e-12)
    if p < 0.02425:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - 0.02425:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def rank_ic(score: pd.DataFrame, P: Dict[str, pd.DataFrame], horizon: int = 5, warmup: int = 260) -> Dict[str, Any]:
    c, o = P["close"], P["open"]
    fwd = c.shift(-horizon) / o.shift(-1) - 1
    s = score.reindex_like(c)
    dates = c.index[warmup:len(c) - horizon - 1]
    ics = []
    for d in dates:
        a, b = s.loc[d], fwd.loc[d]
        m = a.notna() & b.notna()
        if m.sum() >= 20:
            ics.append((d, float(np.corrcoef(a[m].rank(), b[m].rank())[0, 1])))
    if not ics:
        return {}
    ic = pd.Series(dict(ics))
    step = ic.iloc[::horizon]
    mean, sd = float(ic.mean()), float(ic.std())
    n_names = int(s.iloc[-1].notna().sum())
    breadth = n_names * 252 / horizon
    return {"ic": ic, "mean_ic": mean, "icir": mean / sd if sd else np.nan,
            "t_nonoverlap": float(step.mean() / (step.std() / math.sqrt(len(step)))) if len(step) > 2 and step.std() > 0 else np.nan,
            "hit_rate": float((ic > 0).mean()), "n_dates": len(ic), "breadth": breadth,
            "ir_upper": mean * math.sqrt(breadth)}


def long_short_returns(scores: Dict[str, pd.DataFrame], P: Dict[str, pd.DataFrame], warmup: int = 260,
                       q: float = 0.2) -> pd.DataFrame:
    """Daily top-minus-bottom quintile returns (next open to the following open)."""
    o = P["open"]
    fwd = o.shift(-2) / o.shift(-1) - 1
    out = {}
    for name, s in scores.items():
        s = s.reindex_like(o)
        r = s.rank(axis=1, pct=True)
        top = fwd.where(r >= 1 - q).mean(axis=1)
        bot = fwd.where(r <= q).mean(axis=1)
        out[name] = (top - bot)
    df = pd.DataFrame(out).iloc[warmup:-2]
    return df.dropna(how="all").fillna(0.0)


def pbo_cscv(R: pd.DataFrame, S: int = 10) -> Dict[str, Any]:
    """Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado & Zhu):
    split time into S blocks, take every half as in-sample, pick the best Sharpe
    in-sample, and see where it ranks out-of-sample."""
    from itertools import combinations
    T, N = R.shape
    if N < 2 or T < S * 20:
        return {}
    blocks = np.array_split(np.arange(T), S)
    X = R.to_numpy()
    lam, degr = [], []
    for combo in combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[i] for i in combo])
        oos_idx = np.concatenate([blocks[i] for i in range(S) if i not in combo])

        def sharpe(idx):
            m, s = X[idx].mean(axis=0), X[idx].std(axis=0)
            return np.where(s > 0, m / s, 0.0)
        sr_is, sr_oos = sharpe(is_idx), sharpe(oos_idx)
        best = int(np.argmax(sr_is))
        rank = (sr_oos < sr_oos[best]).sum() + 1
        w = rank / (N + 1)
        lam.append(math.log(w / (1 - w)))
        degr.append((sr_is[best], sr_oos[best]))
    lam = np.array(lam)
    d = np.array(degr)
    return {"pbo": float((lam <= 0).mean()), "n_combos": len(lam), "lambda": lam,
            "is_sr": d[:, 0] * math.sqrt(252), "oos_sr": d[:, 1] * math.sqrt(252)}


def deflated_sharpe(R: pd.DataFrame) -> Dict[str, Any]:
    """Deflated Sharpe ratio of the best strategy given N trials (Bailey & Lopez de Prado)."""
    T, N = R.shape
    sr = (R.mean() / R.std()).replace([np.inf, -np.inf], np.nan).dropna()
    if len(sr) < 2:
        return {}
    best = sr.idxmax()
    x = R[best]
    g3 = float(x.skew())
    g4 = float(x.kurt() + 3)
    emc = 0.5772156649
    sr0 = math.sqrt(sr.var()) * ((1 - emc) * _norm_ppf(1 - 1 / N) + emc * _norm_ppf(1 - 1 / (N * math.e)))
    s = float(sr[best])
    z = (s - sr0) * math.sqrt(T - 1) / math.sqrt(max(1e-12, 1 - g3 * s + (g4 - 1) / 4 * s * s))
    return {"best": best, "sr_annual": s * math.sqrt(252), "sr0_annual": sr0 * math.sqrt(252),
            "dsr": float(_ncdf(z)), "n_trials": N, "T": T}


def render_calibration(ab) -> None:
    if ab is None:
        warnbox("Calibration needs the alpha panel. Load a universe first.")
        return
    n_sess = len(ab["P"]["close"])
    c1, c2, c3, c4 = st.columns(4)
    horizon = c1.selectbox("Horizon (sessions)", [3, 5, 10, 21], index=1, key="cal_h")
    warm = c2.number_input("Warm-up sessions", min_value=100, value=260, step=10, key="cal_w",
                           help="#19, #48 and #52 need about 252 sessions before they exist.")
    entry = c3.radio("Entry", ["next_open", "signal_close"], format_func={"next_open": "Next open (tradable)",
                                                                          "signal_close": "Signal close (original)"}.get)
    barrier = c4.selectbox("Up-before-down barrier", [0.02, 0.03, 0.05], index=1, format_func=lambda x: f"{x:.0%}")
    note(f"Panel has {n_sess} sessions: about {max(0, n_sess - warm - horizon - 1)} score dates, "
         f"{max(0, (n_sess - warm - horizon - 1) // horizon)} non-overlapping.")
    if st.button("Run calibration"):
        with st.spinner("Scoring forward paths"):
            st.session_state["calib"] = {"settings": (horizon, warm, entry, barrier),
                                         "res": calibrate(ab["composite"], ab["P"], horizon, int(warm), entry, barrier)}
    res = (st.session_state.get("calib") or {}).get("res")
    if not res:
        note("Maps the composite percentile to what happened over the next sessions. Use it for sizing, "
             "not as the probability of finishing past a strike.")
        return
    if "error" in res:
        warnbox(res["error"])
        return
    m = res["meta"]
    kpi_row([kpi_html("Score dates", f"{m['n_dates']}", f"{m['score_start']} to {m['score_end']}"),
             kpi_html("Name-days", f"{m['n_name_days']:,}", "overlapping sample"),
             kpi_html("Entry", m["entry"].replace("_", " "), f"horizon {m['horizon']}, warm-up {m['warmup']}")])
    fmt = {"close_up": st.column_config.NumberColumn(format="percent"),
           **{c: st.column_config.NumberColumn(format="%.2f") for c in
              ("median_fwd_ret_pct", "median_range_pct", "median_mfe_pct", "median_mae_pct")},
           "excess_up": st.column_config.NumberColumn("excess vs same-day", format="%+.3f"),
           "t_excess": st.column_config.NumberColumn(format="%+.2f"),
           "p_up_first": st.column_config.NumberColumn(f"P +{barrier:.0%} before -{barrier:.0%}", format="percent"),
           "median_mfe_sigma": st.column_config.NumberColumn("median MFE (sigma)", format="%.2f"),
           **{f"p_mfe_ge_{w:g}": st.column_config.NumberColumn(format="percent") for w in CAL_WIDTHS}}
    sec("Non-overlapping sample (read this first)")
    show_df(res["nonoverlap"], column_config=fmt)
    sec("Overlapping sample (more N, dependent windows)")
    show_df(res["overlap"], column_config=fmt)
    ov = res["overlap"].dropna(subset=["close_up"]) if "close_up" in res["overlap"] else pd.DataFrame()
    if not ov.empty:
        long = ov.melt("bucket", ["close_up", "p_up_first"], var_name="metric", value_name="value")
        ch = alt.Chart(long, title="By composite bucket").mark_bar().encode(
            x=alt.X("bucket:N", sort=None, title=None), xOffset="metric:N", y=alt.Y("value:Q", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("metric:N", scale=alt.Scale(range=[C_ACCENT, C_BLUE]), legend=alt.Legend(orient="top")))
        show_chart(_alt(ch, 220))
    note("Excess is the bucket's up-rate minus the same day's universe up-rate, averaged across days, with a t-stat "
         "across days. MFE in sigma units removes the volatility tilt. Size notes use the original absolute rule. "
         "The universe is today's list, so history is survivorship-biased.")
    d1, d2 = st.columns(2)
    d1.download_button("Download buckets (CSV)", pd.concat([res["nonoverlap"], res["overlap"]]).to_csv(index=False),
                       "alpha_score_calibration.csv", "text/csv")
    try:
        import openpyxl  # noqa: F401
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            res["nonoverlap"].to_excel(xw, sheet_name="buckets_nonoverlap", index=False)
            res["overlap"].to_excel(xw, sheet_name="buckets_overlapping", index=False)
            res["daily"].to_excel(xw, sheet_name="daily", index=False)
            pd.DataFrame([m]).to_excel(xw, sheet_name="meta", index=False)
        d2.download_button("Download workbook (xlsx)", buf.getvalue(), "Alpha_Score_Calibration.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except Exception:
        d2.caption("Install openpyxl for the xlsx export.")


def render_systests(ab, horizon: int, warm: int) -> None:
    sec("System testing (CMT) and information coefficient (CFA)")
    note("Rank IC: each day, the rank correlation between the composite and the next-open-to-horizon return. The fundamental "
         "law says information ratio is about IC times the square root of breadth. PBO checks whether the best of the "
         "composite and its seven categories, picked in-sample, holds up out-of-sample; the deflated Sharpe ratio adjusts "
         "the winner's Sharpe for how many strategies were tried.")
    if st.button("Run system tests", key="sys_go"):
        with st.spinner("Scoring"):
            ic = rank_ic(ab["composite"], ab["P"], horizon, warm)
            scores = {"composite": ab["composite"], **{f"cat_{k}": v for k, v in ab["cats"].items()}}
            R = long_short_returns(scores, ab["P"], warm)
            st.session_state["systest"] = {"ic": ic, "R": R, "pbo": pbo_cscv(R), "dsr": deflated_sharpe(R),
                                           "horizon": horizon}
    res = st.session_state.get("systest")
    if not res:
        return
    ic, R, pb, ds = res["ic"], res["R"], res["pbo"], res["dsr"]
    if ic:
        kpi_row([kpi_html("Mean rank IC", f"{ic['mean_ic']:+.3f}", f"{ic['n_dates']} dates, horizon {res['horizon']}",
                          "good" if ic["mean_ic"] > 0.02 else ("bad" if ic["mean_ic"] < 0 else "")),
                 kpi_html("IC information ratio", f"{ic['icir']:+.2f}", "mean IC / IC volatility"),
                 kpi_html("t (non-overlapping)", f"{ic['t_nonoverlap']:+.2f}", "about 2 or more to take seriously"),
                 kpi_html("IC > 0", pct(ic["hit_rate"]), "share of days"),
                 kpi_html("Fundamental-law IR", f"{ic['ir_upper']:.2f}", f"IC x sqrt({ic['breadth']:,.0f}); an upper bound, names are correlated")])
        s = ic["ic"].rolling(21).mean().dropna().reset_index()
        s.columns = ["date", "ic_21d"]
        line_chart(s, "date", ["ic_21d"], 200, "Rank IC, 21-day average")
    if len(R):
        sr = (R.mean() / R.std() * math.sqrt(252)).rename("Sharpe (ann.)")
        tab = pd.DataFrame({"Sharpe (ann.)": sr, "mean daily": R.mean(), "days": R.notna().sum()}).sort_values("Sharpe (ann.)", ascending=False)
        c1, c2 = st.columns([2, 3])
        with c1:
            show_df(tab.reset_index().rename(columns={"index": "strategy"}), column_config={
                "Sharpe (ann.)": st.column_config.NumberColumn(format="%+.2f"),
                "mean daily": st.column_config.NumberColumn(format="%+.5f")})
        with c2:
            items = []
            if pb:
                items.append(kpi_html("Probability of overfitting", pct(pb["pbo"]), f"{pb['n_combos']} in/out-of-sample splits",
                                      "bad" if pb["pbo"] > 0.5 else ("warn" if pb["pbo"] > 0.25 else "good")))
            if ds:
                items.append(kpi_html("Deflated Sharpe (best)", pct(ds["dsr"]), f"{ds['best']}: SR {ds['sr_annual']:+.2f} vs "
                                      f"{ds['sr0_annual']:+.2f} expected from {ds['n_trials']} tries",
                                      "good" if ds["dsr"] > 0.95 else "warn"))
            if items:
                kpi_row(items)
            if pb:
                d = pd.DataFrame({"in-sample Sharpe": pb["is_sr"], "out-of-sample Sharpe": pb["oos_sr"]})
                ch = alt.Chart(d, title="Best in-sample pick: in vs out of sample").mark_circle(size=30, opacity=0.6, color=C_ACCENT).encode(
                    x="in-sample Sharpe:Q", y="out-of-sample Sharpe:Q")
                show_chart(_alt(ch, 240))
        note("PBO above 50% means the in-sample winner usually lands in the bottom half out of sample: the choice is mostly "
             "noise. A deflated Sharpe above 95% means the winner's Sharpe is unlikely to be luck given the number of tries.")
