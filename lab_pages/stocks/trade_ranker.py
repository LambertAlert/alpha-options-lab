"""Stocks > Trade ranker tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BLUE, C_GREEN, C_MUTED, C_RED, ILM_LEDGER_NUM, LG_SETUPS, MC_STATES, NAR_LEDGER_CAT, NAR_LEDGER_NUM,
    RK_FEATURES, RK_SKIP, _alt, _esc, _n, hero_html, kpi_html, kpi_row, lg_build_store, lg_nw, lg_state_params,
    line_chart, md, memo, note, rk_alive, sec, show_chart, show_df, warnbox,
)


RK_CATS: Dict[str, str] = {"setup": "Setup", "climate": "Climate regime", "spy_cycle": "SPY cycle", "state_txt": "MACD-V state",
                           "hmm_vol": "Volatility regime", "nar_tag": "Cross-asset narrative", "nar_quad": "Growth/inflation quadrant",
                           "curve_regime": "Curve regime", "nar_jump": "Jump-model regime", "style_tape": "Style tape (Ilmanen)",
                           "ilm_confirm": "Ilmanen signature vs chip", "bcond": "Brief market condition"}


RK_MARKET = ({"lead_conc", "lead_conc_pct", "lead_eff_groups", "breadth50", "spy_r20", "z_equity", "z_size", "z_growth", "z_credit", "z_rates", "z_vol", "z_mom", "turb_pct",
              "climate", "spy_cycle", "hmm_vol"} | set(NAR_LEDGER_NUM) | set(NAR_LEDGER_CAT) | set(ILM_LEDGER_NUM)
             | {"style_tape", "ilm_confirm", "bcond"})


# Market inputs are the same for every name on a date, and five years is only ~1,200 dates, so many of them let the trees
# memorize dates. The compact set keeps the coarse regime labels and four summary numbers.
RK_MARKET_COMPACT = {"climate", "spy_cycle", "nar_tag", "nar_quad", "curve_regime", "nar_jump", "roro_20", "sb_corr",
                     "breadth50", "z_vol", "bcond"}


RK_MARKET_MODES = {"compact": "Compact (regime labels + 4 numbers)", "full": "Full (every climate and narrative input)",
                   "none": "None (the name's screens only)"}


RK_CONSENSUS = {"rs_rating": 1, "alpha_pct": 1, "ext8w": 0, "lp_spread6": -1, "w_macdv": 1, "n_setups": 1}   # 0 = closer is better


RK_VERDICT_COLOR = {"USE THE MODEL": C_GREEN, "USE THE CONSENSUS RANK": C_ACCENT, "NO RANKING HELPS": C_RED, "TOO LITTLE DATA": C_MUTED}


RK_DEFAULTS = {"rk_recent": 3, "rk_k": 5, "rk_only_list": True, "rk_folds": 5}


RK_T = 2.5                # t a ranking must clear, paired per date, and it must hold in both halves of the test period


def _rk_sklearn() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("sklearn") is not None
    except Exception:
        return False


def rk_prepare(ev: pd.DataFrame) -> pd.DataFrame:
    d = ev[~ev["setup"].isin(RK_SKIP)].copy()
    for k in RK_FEATURES:
        if k not in d:
            d[k] = np.nan
    st_ = d["mv_state"] if "mv_state" in d else pd.Series(np.nan, index=d.index)
    d["state_txt"] = [MC_STATES[int(x)] if np.isfinite(x) and 0 <= x < len(MC_STATES) else "" for x in st_.to_numpy(float)]
    for k in RK_CATS:
        d[k] = d[k].astype(str).replace({"nan": "", "None": ""}) if k in d else ""
    d["y"] = (d["r"] > 0).astype(float).where(d["status"] == 0)
    d["cons_in"] = rk_consensus(d, by="date")             # where the name sits among that day's candidates
    return d


def rk_encode(d: pd.DataFrame, feats: List[str], vocab: Optional[Dict[str, List[str]]] = None,
              cats: Optional[List[str]] = None) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Numeric inputs as float; categories as small integer codes (unknown = missing), which the trees split on directly.
    The categories used are the vocabulary's keys (or `cats`, or every RK_CATS column)."""
    X = d[feats].astype(float).copy()
    if vocab is None:
        vocab = {k: [v for v in d[k].value_counts().index if v != ""][:250] for k in (cats if cats is not None else RK_CATS)}
    for k in vocab:
        X[k] = d[k].map({v: i for i, v in enumerate(vocab[k])}).astype(float)
    return X, vocab


def rk_model(n_rows: int, n_num: int, n_cat: int = len(RK_CATS)):
    from sklearn.ensemble import HistGradientBoostingClassifier
    mask = np.array([False] * n_num + [True] * n_cat)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=int(min(200, max(20, n_rows // 300))), l2_regularization=1.0,
                                          early_stopping=False, categorical_features=mask, random_state=7)


def rk_consensus(N: pd.DataFrame, by: Optional[str] = "date") -> np.ndarray:
    """Equal-weight average of each screen's percentile within the day's candidates (0-100)."""
    parts = []
    for k, sgn in RK_CONSENSUS.items():
        if k not in N or not N[k].notna().any():
            continue
        x = N[k].astype(float)
        x = -x.abs() if sgn == 0 else x * sgn
        parts.append((x.groupby(N[by]).rank(pct=True) if by else x.rank(pct=True)).to_numpy(float))
    if not parts:
        return np.full(len(N), np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(np.vstack(parts), axis=0) * 100


def _auc_within(E: pd.DataFrame, min_rows: int = 10) -> float:
    """AUC computed inside each signal date (who to pick among that day's candidates), averaged over dates.
    Market inputs are constant within a day, so they can only help here through interactions."""
    g = E[["date", "y", "score"]].dropna()
    rk = g.groupby("date")["score"].rank()
    t = pd.DataFrame({"date": g["date"], "y": g["y"], "rk": rk})
    agg = t.groupby("date").agg(n=("y", "size"), npos=("y", "sum"), rpos=("rk", lambda x: 0.0))
    agg["rpos"] = t[t["y"] == 1].groupby("date")["rk"].sum().reindex(agg.index).fillna(0.0)
    agg["nneg"] = agg["n"] - agg["npos"]
    agg = agg[(agg["n"] >= min_rows) & (agg["npos"] > 0) & (agg["nneg"] > 0)]
    if agg.empty:
        return np.nan
    auc = (agg["rpos"] - agg["npos"] * (agg["npos"] + 1) / 2) / (agg["npos"] * agg["nneg"])
    return float(auc.mean())


def _rk_names(E: pd.DataFrame, score_col: Optional[str]) -> pd.DataFrame:
    """One row per name per signal date: the average R of that name's setups, the best model score, the screens."""
    agg = {"r": ("r", "mean"), "y": ("y", "mean")}
    if score_col:
        agg["score"] = (score_col, "max")
    if "fold" in E:
        agg["fold"] = ("fold", "first")
    for k in RK_CONSENSUS:
        agg[k] = (k, "first")
    return E.groupby(["date", "ticker"], sort=False).agg(**agg).reset_index()


def _rk_topk(N: pd.DataFrame, col: str, K: int) -> pd.Series:
    t = N.sort_values(["date", col], ascending=[True, False], na_position="last").groupby("date", sort=False).head(K)
    return t.groupby("date")["r"].mean().sort_index()


def rk_train(ev: pd.DataFrame, horizon: int, K: int = 5, folds: int = 5, progress=None, market: str = "compact") -> Dict[str, Any]:
    """Walk-forward test, calibration and the final model. Returns everything the tab shows.
    market: "full" uses every Climate and Narratives input, "compact" only RK_MARKET_COMPACT, "none" no market input."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import roc_auc_score
    d = rk_prepare(ev)
    D = d[d["status"] == 0].reset_index(drop=True)
    keep = lambda k: k not in RK_MARKET or market == "full" or (market == "compact" and k in RK_MARKET_COMPACT)
    feats = [k for k in RK_FEATURES if D[k].notna().any() and keep(k)]
    cats = [k for k in RK_CATS if keep(k)]
    out: Dict[str, Any] = {"feats": feats, "cats": cats, "n_train": len(D), "dates": D["date"].nunique() if len(D) else 0,
                           "market": market}
    if len(D) < 2000 or out["dates"] < 150:
        out["verdict"] = "TOO LITTLE DATA"
        out["why"] = f"{len(D):,} trades on {out['dates']} dates; the ranker wants at least 2,000 trades over 150 dates."
        return out
    X, vocab = rk_encode(D, feats, cats=cats)
    y = D["y"].to_numpy()
    dates = np.sort(D["date"].unique())
    blocks = np.array_split(dates, folds)
    oos = np.full(len(D), np.nan)
    fold_of = np.full(len(D), -1)
    best = {}
    last = None
    for b in range(1, folds):
        if progress is not None:
            progress.progress(b / (folds + 1), text=f"Walk-forward block {b} of {folds - 1}")
        t0, t1 = blocks[b][0], blocks[b][-1]
        trn = (D["exit_date"] < t0).to_numpy()                 # purged: only trades closed before the block starts
        tst = ((D["date"] >= t0) & (D["date"] <= t1)).to_numpy()
        if trn.sum() < 1000 or tst.sum() < 100 or len(np.unique(y[trn])) < 2:
            continue
        m = rk_model(int(trn.sum()), len(feats), len(cats))
        m.fit(X[trn], y[trn])
        oos[tst] = m.predict_proba(X[tst])[:, 1]
        fold_of[tst] = b
        mr = D[trn].groupby("setup")["r"].agg(["mean", "size"])
        mr = mr[mr["size"] >= 50]
        best[b] = str(mr["mean"].idxmax()) if len(mr) else None
        last = (m, tst)
    ok = np.isfinite(oos)
    if ok.sum() < 500:
        out["verdict"] = "TOO LITTLE DATA"
        out["why"] = "Not enough out-of-sample trades to judge the model."
        return out
    E = D.loc[ok].assign(score=oos[ok], fold=fold_of[ok])
    out["auc"] = float(roc_auc_score(E["y"], E["score"])) if E["y"].nunique() > 1 else np.nan
    out["auc_day"] = _auc_within(E)
    iso_p = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(E["score"], E["y"])
    iso_r = IsotonicRegression(out_of_bounds="clip").fit(E["score"], E["r"])
    E["p_cal"] = iso_p.predict(E["score"])
    N = _rk_names(E, "score")
    N["cons"] = rk_consensus(N)
    m_ser, c_ser = _rk_topk(N, "score", K), _rk_topk(N, "cons", K)
    a_ser = N.groupby("date")["r"].mean().sort_index()
    bsel = E[[best.get(f) == s for f, s in zip(E["fold"], E["setup"])]]
    b_ser = _rk_names(bsel, None).groupby("date")["r"].mean().sort_index() if len(bsel) else pd.Series(dtype=float)
    diff = (m_ser - c_ser).dropna()
    mu, se = lg_nw(diff.to_numpy(), horizon)
    t_mc = mu / se if se and np.isfinite(se) and se > 0 else np.nan
    common = m_ser.index.intersection(b_ser.index)
    mb, sb_ = lg_nw((m_ser.reindex(common) - b_ser.reindex(common)).to_numpy(), horizon) if len(common) > 10 else (np.nan, np.nan)
    stats = {}
    for name, s_ in (("model", m_ser), ("consensus", c_ser), ("best setup", b_ser), ("all candidates", a_ser)):
        mm, ss = lg_nw(s_.to_numpy(), horizon)
        stats[name] = {"er": mm, "t": mm / ss if ss and np.isfinite(ss) and ss > 0 else np.nan, "dates": len(s_)}
    # board strength: the day's top-K model score, and what the top K went on to earn on weak / middle / strong days
    board = N.sort_values(["date", "score"], ascending=[True, False]).groupby("date").head(K).groupby("date")["score"].mean()
    terc = pd.qcut(board.rank(method="first"), 3, labels=["weak", "middle", "strong"])
    board_tbl = m_ser.groupby(terc.reindex(m_ser.index)).agg(["mean", "size"]).rename(columns={"mean": "er", "size": "dates"})
    # calibration table: the map fitted on the earlier test blocks, read on the last one (which it never saw). With one
    # block only, the fit itself is shown and flagged.
    fl_ = np.sort(E["fold"].unique())
    calib_oos = len(fl_) >= 2 and (E["fold"] == fl_[-1]).sum() >= 200 and E.loc[E["fold"] != fl_[-1], "y"].nunique() > 1
    if calib_oos:
        tr_c, te_c = E[E["fold"] != fl_[-1]], E[E["fold"] == fl_[-1]].copy()
        te_c["p_c"] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tr_c["score"], tr_c["y"]).predict(te_c["score"])
    else:
        te_c = E.assign(p_c=E["p_cal"])
    te_c["bin"] = pd.qcut(te_c["p_c"].rank(method="first"), 10, labels=False)
    calib = te_c.groupby("bin").agg(pred=("p_c", "mean"), actual=("y", "mean"), er=("r", "mean"), n=("y", "size")).reset_index()
    # importance on the last block, with the model that never saw it
    imp = pd.DataFrame(columns=["feature", "drop_auc"])
    if last is not None:
        try:
            from sklearn.inspection import permutation_importance
            m_, tst_ = last
            Xi, yi = X[tst_], y[tst_]
            if len(Xi) > 8000:
                pick = np.random.default_rng(0).choice(len(Xi), 8000, replace=False)
                Xi, yi = Xi.iloc[pick], yi[pick]
            pi = permutation_importance(m_, Xi, yi, scoring="roc_auc", n_repeats=2, random_state=0)
            names = [RK_FEATURES.get(c_, RK_CATS.get(c_, c_)) for c_ in Xi.columns]
            imp = pd.DataFrame({"feature": names, "drop_auc": pi.importances_mean,
                                "market": [c_ in RK_MARKET for c_ in Xi.columns]}).sort_values("drop_auc", ascending=False)
        except Exception:
            pass
    if progress is not None:
        progress.progress(folds / (folds + 1), text="Final model on every closed trade")
    final = rk_model(len(D), len(feats), len(cats))
    final.fit(X, y)
    base_vals = {c_: (float(np.nanmedian(X[c_])) if c_ not in RK_CATS else (X[c_].mode().iloc[0] if X[c_].notna().any() else np.nan))
                 for c_ in X.columns}
    # verdict: every comparison is paired by date with Newey-West errors; each needs t >= RK_T and both halves positive
    sm, sc, sa = stats["model"]["er"], stats["consensus"]["er"], stats["all candidates"]["er"]
    sbest = stats["best setup"]["er"]

    def _pt(a_, b_):
        x_ = (a_ - b_.reindex(a_.index)).dropna()
        m_, s_ = lg_nw(x_.to_numpy(), horizon)
        h_ = len(x_) // 2
        both = bool(h_ >= 20 and x_.iloc[:h_].mean() > 0 and x_.iloc[h_:].mean() > 0)
        return (m_ / s_ if s_ and np.isfinite(s_) and s_ > 0 else np.nan), both
    (t_mc, h_mc), (t_ma, h_ma), (t_ca, h_ca) = _pt(m_ser, c_ser), _pt(m_ser, a_ser), _pt(c_ser, a_ser)
    passes = lambda t_, h_: bool(np.isfinite(t_) and t_ >= RK_T and h_)
    beats_best = not np.isfinite(sbest) or sm > sbest
    if passes(t_mc, h_mc) and beats_best:
        verdict, why = "USE THE MODEL", (f"Out of sample, the model's top {K} a day beat the consensus rank by {mu:+.2f}R per "
                                         f"trade (t {t_mc:+.1f}, both halves of the test period agree) and the best single "
                                         f"setup ({sm:+.2f}R vs {sbest:+.2f}R).")
    elif passes(t_ca, h_ca):
        verdict, why = "USE THE CONSENSUS RANK", (f"The simple consensus's top {K} beat taking every candidate ({sc:+.2f}R vs "
                                                  f"{sa:+.2f}R, t {t_ca:+.1f}), and the model didn't add enough on top "
                                                  f"(difference {mu:+.2f}R, t {t_mc:+.1f}; it needs t >= {RK_T:g} with both "
                                                  "halves of the test period agreeing).")
    elif passes(t_ma, h_ma) and beats_best:
        verdict, why = "USE THE MODEL", (f"The consensus rank doesn't help here, but the model's top {K} beat taking every "
                                         f"candidate ({sm:+.2f}R vs {sa:+.2f}R, t {t_ma:+.1f}) and the best single setup.")
    else:
        verdict, why = "NO RANKING HELPS", (f"Neither the model ({sm:+.2f}R, t {t_ma:+.1f} vs everything) nor the consensus "
                                            f"({sc:+.2f}R, t {t_ca:+.1f}) reliably beat taking every candidate ({sa:+.2f}R) "
                                            "out of sample. The order of the screens carries no proven edge here; lean on the "
                                            "Setup ledger verdicts instead.")
    out.update({"verdict": verdict, "why": why, "t_mc": t_mc, "t_ma": t_ma, "t_ca": t_ca, "diff": mu, "t_mb": mb / sb_ if sb_ and np.isfinite(sb_) and sb_ > 0 else np.nan,
                "stats": stats, "series": pd.DataFrame({"Model top K": m_ser, "Consensus top K": c_ser, "Every candidate": a_ser}),
                "board": board, "board_tbl": board_tbl, "calib": calib, "calib_oos": bool(calib_oos), "imp": imp, "model": final, "iso_p": iso_p, "iso_r": iso_r,
                "vocab": vocab, "base_vals": base_vals, "K": K, "best": best, "oos_from": pd.Timestamp(E["date"].min())})
    return out


def rk_today(ev: pd.DataFrame, R: Dict[str, Any], recent: int, only: Optional[set] = None, n_reasons: int = 60,
             P: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
    """Score today's candidates (setups that fired in the last `recent` sessions and, when the price panel P is given,
    whose stop hasn't traded since), one row per name."""
    d = rk_prepare(ev)
    last_i = int(ev["i"].max())
    C = d[(d["status"] == 3) & (d["i"] >= last_i - int(recent))]
    if only:
        C = C[C["ticker"].isin(only)]
    C = C[rk_alive(C, P)]
    if C.empty:
        return pd.DataFrame()
    C = C.reset_index(drop=True)
    feats = R["feats"]
    X, _ = rk_encode(C, feats, R["vocab"])
    model = R["model"]
    raw = model.predict_proba(X)[:, 1]
    C["score"], C["p"], C["er"] = raw, R["iso_p"].predict(raw), R["iso_r"].predict(raw)
    C["age"] = last_i - C["i"]
    best = C.sort_values("score", ascending=False).drop_duplicates("ticker")
    setups = C.groupby("ticker")["setup"].apply(lambda s: ", ".join(LG_SETUPS[x][1] for x in dict.fromkeys(s)))
    T = best.set_index("ticker")
    T["setups"] = setups
    N = T.reset_index()
    N["cons"] = rk_consensus(N, by=None)
    N = N.sort_values("score", ascending=False).reset_index(drop=True)
    # reasons: reset one input at a time to its typical value and see how far the score moves
    top = N.head(n_reasons)
    Xt, _ = rk_encode(top, feats, R["vocab"])
    s0 = model.predict_proba(Xt)[:, 1]
    contrib = np.zeros((len(Xt), Xt.shape[1]))
    for j, col in enumerate(Xt.columns):
        X2 = Xt.copy()
        X2[col] = R["base_vals"][col]
        contrib[:, j] = s0 - model.predict_proba(X2)[:, 1]
    why = []
    for r_i in range(len(Xt)):
        order = np.argsort(-np.abs(contrib[r_i]))[:3]
        bits = []
        for j in order:
            col = Xt.columns[j]
            if abs(contrib[r_i, j]) < 0.005:
                continue
            v = top.iloc[r_i][col]
            vtxt = (str(v) if col in RK_CATS else "n/a" if not np.isfinite(_n(v, np.nan)) else
                    f"{float(v):.0f}" if col in ("rs_rating", "alpha_pct", "n_setups") else f"{float(v):+.1f}"
                    if col in ("ext8w", "ext50", "ext200", "rs63", "dist_hi252", "gap", "mv", "w_macdv", "spy_r20") else f"{float(v):.2f}")
            bits.append(f"{RK_FEATURES.get(col, RK_CATS.get(col, col))} {vtxt} ({contrib[r_i, j] * 100:+.0f})")
        why.append("; ".join(bits))
    N["why"] = why + [""] * (len(N) - len(why))
    return N


# ---- Trade ranker UI ----------------------------------------------------------------

RK_GUIDE = """
#### What the ranker does
Every setup in the Setup ledger is a candidate trade. The ranker learns, from thousands of past candidates and what
became of them, which combination of screen readings and market context made a candidate worth taking. Today it scores
every setup that fired in the last few sessions and returns one list: the chance the trade makes money after costs,
its expected R, and the three readings that moved its score most.

#### Why trust it (or not)
* **Tested forward only.** History is cut into blocks. Each block is scored by a model trained only on trades that had
  closed before the block began, so no outcome leaks into its own prediction.
* **The bar is a simple consensus.** Each screen (RS rating, alpha composite, distance to the 8-week EMA, LaunchPad
  spread, weekly MACD-V, setups firing together) is turned into a percentile among the day's candidates and averaged
  with equal weights. Simple averages are hard to beat out of sample. The model must beat it, paired day by day, with
  t >= 2.5 and in both halves of the test period, and must also beat the best single setup chosen on training data.
  The consensus has to clear the same bar against taking every candidate. If neither does, the tab tells you to sort
  by the consensus instead.
* **Calibrated.** Probabilities are mapped onto what actually happened out of sample, so 60% means about 60%.
* **Board strength.** The market inputs can't pick a name (they're the same for everyone that day), but they move every
  score up or down together. When the day's best scores are weak, the top names have historically earned less: take
  fewer or smaller trades.

#### Limits
Five years of daily bars is a small, overlapping sample with few regimes. Expect a few points of hit rate, not a
crystal ball. Retrain after each ledger rebuild. Train on the whole market when you can: your list's history is
survivorship-biased, and the model will learn that bias too.

Sources: Gu, Kelly & Xiu (2020), *Empirical Asset Pricing via Machine Learning*; Grinsztajn, Oyallon & Varoquaux
(2022), *Why do tree-based models still outperform deep learning on tabular data?*; López de Prado (2018), *Advances
in Financial Machine Learning* (meta-labeling, purged cross-validation); Poh, Lim, Zohren & Roberts (2021),
*Building Cross-Sectional Systematic Strategies by Learning to Rank*.
"""


def render_ranker(cfg, ab, bench_bars, clim, bars, uni) -> None:
    sec("Trade ranker: every screen in one list, trained on your setup ledger")
    if ab is None:
        warnbox("The ranker needs the price panel. Load a universe of at least 10 names.")
        return
    for k_, v_ in RK_DEFAULTS.items():
        st.session_state.setdefault(k_, v_)
    have_sk = _rk_sklearn()
    if not have_sk:
        warnbox("scikit-learn isn't installed, so only the consensus rank is available. Add scikit-learn to "
                "requirements.txt (Streamlit Cloud) or run: pip install scikit-learn")
    res = st.session_state.get("lg_res")
    runs = (res or {}).get("runs") or {}
    if not runs:
        note("The ranker learns from the Setup ledger. Build the ledger first (Stocks > Setup ledger), or build it here "
             "with the ledger tab's current settings.")
        if st.button("Build the ledger now", key="rk_build_lg"):
            fams, mset, prm, which, sig_now = lg_state_params()
            lg_build_store(cfg, ab, bench_bars, clim, bars, fams, mset, prm, which, sig_now)
            st.rerun()
        with st.expander("How the ranker works"):
            st.markdown(RK_GUIDE)
        return
    keys = [k for k in ("market", "list") if k in runs]
    c = st.columns([2, 1, 1, 1, 1])
    if len(keys) > 1:
        tk_ = c[0].radio("Train on", keys, horizontal=True, key="rk_train_on",
                         format_func={"market": "Whole market (recommended)", "list": "Your list"}.get)
    else:
        tk_ = keys[0]
        c[0].caption(f"Training on {'the whole market' if tk_ == 'market' else 'your list'} from the Setup ledger. Build the "
                     "ledger with 'Both' to train on the survivorship-free market.")
    recent = c[1].number_input("Candidates: fired within N sessions", 0, 10, step=1, key="rk_recent")
    K = int(c[2].number_input("Top K per day (test)", 1, 20, step=1, key="rk_k"))
    folds = int(c[3].number_input("Walk-forward blocks", 3, 8, step=1, key="rk_folds"))
    only = c[4].checkbox("Only my list", key="rk_only_list", disabled=tk_ != "market",
                         help="Training on the whole market can still rank only the names in your universe.")
    run = runs[tk_]
    ev = run["ev"]
    hz = int(run["prm"]["horizon"])
    st.session_state.setdefault("rk_market", "compact")
    mmode = st.radio("Market context in the model", list(RK_MARKET_MODES), key="rk_market", horizontal=True,
                     format_func=RK_MARKET_MODES.get,
                     help="Market inputs are the same for every name on a date. With only a few years of dates, the full set "
                          "lets the trees memorize days; the compact set keeps the regime labels and four summary numbers. "
                          "The market-context test below compares all three on your data.")
    rkey = ("rk", run["rid"], K, folds, mmode)
    go = st.button("Train the ranker", key="rk_go", disabled=not have_sk)
    st.caption("Trains one model per walk-forward block plus a final one: about 15-60 seconds for your list, longer for "
               "the whole market. The result is kept until the ledger is rebuilt.")
    if go and have_sk:
        prog = st.progress(0.0, text="Training")
        try:
            st.session_state["rk_res"] = {"key": rkey, "R": memo(rkey, lambda: rk_train(ev, hz, K, folds, prog, market=mmode),
                                                                 capacity=300)}
        finally:
            prog.empty()
    R_ = (st.session_state.get("rk_res") or {})
    R = R_.get("R") if R_.get("key") == rkey else None
    only_set = set(uni["ticker"]) if (tk_ == "market" and only) else None
    if R is None or "model" not in R:
        if R is not None:
            md(hero_html(R["verdict"], RK_VERDICT_COLOR[R["verdict"]], "Ranker", R["why"]))
        # consensus-only list, always available
        d = rk_prepare(ev)
        C = d[(d["status"] == 3) & (d["i"] >= int(ev["i"].max()) - int(recent))]
        if only_set:
            C = C[C["ticker"].isin(only_set)]
        C = C[rk_alive(C, ab["P"])]
        if len(C):
            N = C.drop_duplicates("ticker").copy()
            N["cons"] = rk_consensus(N, by=None)
            N["setups"] = N["ticker"].map(C.groupby("ticker")["setup"].apply(lambda s: ", ".join(LG_SETUPS[x][1] for x in dict.fromkeys(s))))
            note("Consensus rank of today's candidates (train the model to compare):")
            show_df(N.sort_values("cons", ascending=False)[["ticker", "cons", "setups", "rs_rating", "alpha_pct", "ext8w",
                                                            "lp_spread6", "w_macdv", "n_setups"]].round(1), height=420,
                    column_config={"cons": st.column_config.ProgressColumn("Consensus", min_value=0, max_value=100, format="%.0f")})
        with st.expander("How the ranker works"):
            st.markdown(RK_GUIDE)
        return
    md(hero_html(R["verdict"], RK_VERDICT_COLOR[R["verdict"]],
                 f"Trained on {R['n_train']:,} {'whole-market' if tk_ == 'market' else 'list'} trades; out-of-sample from "
                 f"{R['oos_from'].date()}", R["why"]))
    stt = R["stats"]
    T = rk_today(ev, R, int(recent), only_set, P=ab["P"])
    board_now = float(T.head(K)["score"].mean()) if len(T) else np.nan
    pct_now = float((R["board"] < board_now).mean()) if np.isfinite(board_now) else np.nan
    bt = R["board_tbl"]
    weak_er = float(bt.loc["weak", "er"]) if "weak" in bt.index else np.nan
    strong_er = float(bt.loc["strong", "er"]) if "strong" in bt.index else np.nan
    btxt = "n/a" if not np.isfinite(pct_now) else ("strong" if pct_now >= 2 / 3 else "weak" if pct_now < 1 / 3 else "middling")
    kpi_row([kpi_html("Within-day AUC (picking names)", f"{_n(R.get('auc_day'), np.nan):.3f}",
                      f"pooled {_n(R.get('auc'), np.nan):.3f}; 0.50 = coin flip, 0.53+ is useful in markets",
                      "good" if _n(R.get("auc_day"), 0) >= 0.53 else ""),
             kpi_html(f"Model top {K} a day", f"{stt['model']['er']:+.2f}R", f"t {stt['model']['t']:+.1f} per trade, after costs",
                      "good" if stt["model"]["er"] > stt["consensus"]["er"] else ""),
             kpi_html(f"Consensus top {K}", f"{stt['consensus']['er']:+.2f}R", f"model minus consensus {R['diff']:+.2f}R, t {R['t_mc']:+.1f}"),
             kpi_html("Best single setup", f"{stt['best setup']['er']:+.2f}R" if np.isfinite(stt["best setup"]["er"]) else "n/a",
                      "picked on each block's training data"),
             kpi_html("Every candidate", f"{stt['all candidates']['er']:+.2f}R", "take everything the screens flag"),
             kpi_html("Today's board", btxt.upper(), f"{pct_now:.0%} percentile of past days; top {K} earned {weak_er:+.2f}R on weak "
                      f"days, {strong_er:+.2f}R on strong" if np.isfinite(pct_now) else "no candidates today",
                      "good" if btxt == "strong" else "bad" if btxt == "weak" else "warn")])
    sec(f"Today's candidates ({len(T)} names, setups from the last {int(recent) + 1} sessions)")
    if T.empty:
        note("No setups fired in the window. Widen it, or wait for the next session.")
    else:
        sort_by = "cons" if R["verdict"] == "USE THE CONSENSUS RANK" else "score"
        T = T.sort_values(sort_by, ascending=False).reset_index(drop=True)
        T.insert(0, "rank", np.arange(1, len(T) + 1))
        view = T[["rank", "ticker", "p", "er", "cons", "why", "setups", "age", "rs_rating", "alpha_pct", "ext8w", "lp_spread6",
                  "w_macdv", "plan_risk_atr"]]
        P_ = st.column_config.NumberColumn
        show_df(view, height=min(640, 38 + 35 * len(view)), column_config={
            "p": st.column_config.ProgressColumn("P(win)", min_value=0.0, max_value=1.0, format="%.2f"),
            "er": P_("E[R]", format="%+.2f"), "cons": P_("Consensus", format="%.0f"), "age": P_("Days since signal", format="%d"),
            "rs_rating": P_("RS", format="%.0f"), "alpha_pct": P_("Alpha", format="%.0f"), "ext8w": P_("vs 8-wk EMA %", format="%+.1f"),
            "lp_spread6": P_("LP spread %", format="%.1f"), "w_macdv": P_("Wkly MACD-V", format="%+.0f"),
            "plan_risk_atr": P_("Stop (ATR)", format="%.1f"), "why": st.column_config.TextColumn("Why (points of P(win))", width="large")})
        note(("Sorted by the consensus rank, as the verdict says. " if sort_by == "cons" else "Sorted by the model. ")
             + "P(win) is the calibrated chance the ledger trade made money after costs; E[R] its expected R. "
             "'Why' lists the three readings that moved this name's score most, in points of probability.")
        st.download_button("Download today's ranking (CSV)", view.to_csv(index=False).encode(),
                           file_name=f"trade_ranker_{date.today().isoformat()}.csv", mime="text/csv", key="rk_dl")
        st.session_state["ranker_today"] = T.set_index("ticker")[["p", "er", "cons"]].to_dict("index")
    c1, c2 = st.columns(2)
    with c1:
        s_ = R["series"].dropna(how="all").fillna(0).cumsum().reset_index().rename(columns={"index": "date"})
        s_ = s_.rename(columns={s_.columns[0]: "date"})
        line_chart(s_, "date", ["Model top K", "Consensus top K", "Every candidate"], 260,
                   f"Out of sample: running sum of each day's average R (top {K})", colors=[C_GREEN, C_ACCENT, C_MUTED])
    with c2:
        cal = R["calib"]
        pts = alt.Chart(cal).mark_circle(size=70, color=C_ACCENT).encode(
            x=alt.X("pred:Q", title="predicted P(win)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("actual:Q", title="actual share that made money", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("pred:Q", format=".2f"), alt.Tooltip("actual:Q", format=".2f"), alt.Tooltip("er:Q", format="+.2f"), "n"])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=C_MUTED, strokeDash=[4, 3]).encode(x="x:Q", y="y:Q")
        show_chart(_alt(alt.layer(diag, pts).properties(
            title=("Calibration on the last test block, mapped from the earlier ones (on the dashed line = honest)"
                   if R.get("calib_oos") else "Calibration: the fit itself (one test block, so not a test)")), 260))
    imp = R["imp"]
    if len(imp):
        top = imp.head(15).copy()
        top["kind"] = np.where(top["market"], "market context", "the name's screens")
        ch = alt.Chart(top, title="What the model leans on: AUC lost when one input is scrambled (last test block)").mark_bar().encode(
            y=alt.Y("feature:N", sort=list(top["feature"]), title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            x=alt.X("drop_auc:Q", title=None),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["the name's screens", "market context"], range=[C_ACCENT, C_BLUE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["feature", alt.Tooltip("drop_auc:Q", format=".4f")])
        show_chart(_alt(ch, alt.Step(20)))
    sec("Does market context help? (Climate + Narratives)")
    note("Trains the same model with no market input, with the compact set and with the full set, on the same "
         "walk-forward blocks, then compares their top picks day by day. Real information should improve the within-day "
         "AUC and the top picks out of sample; if only the pooled AUC moves, the inputs are judging days, not names.")
    akey = ("rk_abl", run["rid"], K, folds)
    if st.button("Run the market-context test", key="rk_ablate", disabled=not have_sk):
        prog = st.progress(0.0, text="Market-context test")
        try:
            modes = {}
            for m in RK_MARKET_MODES:
                modes[m] = R if m == mmode else memo(("rk", run["rid"], K, folds, m), lambda m=m: rk_train(ev, hz, K, folds, prog, market=m),
                                                     capacity=300)
            st.session_state["rk_abl"] = {"key": akey, "modes": modes}
        finally:
            prog.empty()
    A_ = st.session_state.get("rk_abl") or {}
    if A_.get("key") == akey and all("series" in r_ for r_ in A_["modes"].values()):
        base_ = A_["modes"]["none"]
        rows = []
        for m, r_ in A_["modes"].items():
            ab_ = rk_ablation(r_, base_, hz) if m != "none" else None
            rows.append({"market context": RK_MARKET_MODES[m], "inputs": len(r_["feats"]) + len(r_["cats"]),
                         "within-day AUC": _n(r_.get("auc_day"), np.nan), "pooled AUC": _n(r_.get("auc"), np.nan),
                         f"top {K} E[R]": r_["stats"]["model"]["er"], "vs none": ab_["diff"] if ab_ else np.nan,
                         "t vs none": ab_["t"] if ab_ else np.nan, "verdict": r_["verdict"]})
        P_ = st.column_config.NumberColumn
        show_df(pd.DataFrame(rows), column_config={"within-day AUC": P_(format="%.3f"), "pooled AUC": P_(format="%.3f"),
                                                   f"top {K} E[R]": P_(format="%+.3f"), "vs none": P_(format="%+.3f"),
                                                   "t vs none": P_(format="%+.1f")})
        pick = "compact" if mmode == "none" else mmode
        md(f"<div class='note' style='color:var(--text)'>{_esc(rk_ablation(A_['modes'][pick], base_, hz)['text'])}</div>")
    with st.expander("How the ranker works, and its limits"):
        st.markdown(RK_GUIDE)


def rk_ablation(R1: Dict[str, Any], R0: Dict[str, Any], horizon: int) -> Dict[str, Any]:
    """Model with market context vs without: top-K R per date, paired, Newey-West, both halves."""
    a, b = R1["series"]["Model top K"], R0["series"]["Model top K"]
    x = (a - b.reindex(a.index)).dropna()
    mu, se = lg_nw(x.to_numpy(), horizon)
    t = mu / se if se and np.isfinite(se) and se > 0 else np.nan
    h = len(x) // 2
    halves = bool(h >= 20 and x.iloc[:h].mean() > 0 and x.iloc[h:].mean() > 0)
    helps = bool(np.isfinite(t) and t >= RK_T and halves)
    er1, er0 = lg_nw(a.to_numpy(), horizon)[0], lg_nw(b.to_numpy(), horizon)[0]
    if helps:
        text = (f"Market context earns its place: with it the top picks made {mu:+.2f}R more per trade out of sample "
                f"(t {t:+.1f}, both halves agree). Keep the Climate and Narratives inputs on.")
    elif np.isfinite(t) and t <= -RK_T:
        text = (f"Market context hurts the picks out of sample ({mu:+.2f}R, t {t:+.1f}): the model is fitting noise in the "
                "date-level inputs. Use the regime layers for sizing and the board-strength gate, not for picking names.")
    else:
        text = (f"No provable difference ({mu:+.2f}R, t {t:+.1f}; it needs t >= {RK_T:g} with both halves agreeing). The market "
                "layers move every name's score together, so they matter for how much to trade today (board strength), "
                "not which name. Five years holds few regimes; re-run this as the history grows.")
    return {"diff": mu, "t": t, "halves": halves, "helps": helps, "er_with": er1, "er_without": er0, "text": text}
