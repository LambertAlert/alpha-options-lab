"""Stocks > Breakout model (ORB) tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import math
from concurrent.futures import as_completed, ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    C_ACCENT, C_BLUE, C_MUTED, HERE, LK_DEFAULTS, ML_GUIDE, ML_T_USE, OB_CH, OB_DEFAULTS, OB_HEADS, OB_L, OB_MS,
    OB_PCA_MAX, OB_PCA_VAR, OB_SELECT_K, OB_VARIANTS, OB_VAR_LABEL, ObDemoClient, OdClient, PlanError, _clean_ticker,
    _n, brief_snapshot, et_today, kpi_html, kpi_row, lk_demo_snapshot, lk_features, lk_live, lk_scan, ml_load,
    ml_panel, ml_save, ml_torch_note, note, ob_alpha_inputs, ob_alpha_today, ob_attach_alphas, ob_events, ob_features,
    ob_fit_final, ob_has_alphas, ob_importance, ob_importance_by_category, ob_pca_describe, ob_score,
    ob_score_variants, ob_today, ob_trade, ob_use_map, ob_walk_forward, od_bars, sec, show_df, warnbox,
)


OB_CACHE = HERE / "data" / "orb_cache"


# ── 1 · breakout model: events ───────────────────────────────────────────────────────────────────────────────────
class ObClient(OdClient):
    """Massive minute bars, one session per request, cached under data/orb_cache (today is never cached)."""

    def __init__(self, key: str, cache: Path = OB_CACHE, offline: bool = False):
        super().__init__(key, cache, offline)

    def minute(self, t: str, d: date) -> pd.DataFrame:
        root = t.split("~")[0]
        path = f"/v2/aggs/ticker/{root}/range/1/minute/{d}/{d}"
        prm = {"adjusted": "true", "sort": "asc", "limit": 50000}
        if d >= date.today():
            return od_bars(self._get_all(path, prm), daily=False)
        rows = self._cached(f"min/{root}/{d}.json.gz", lambda: self._get_all(path, prm))
        return od_bars(rows, daily=False)


def ob_build(client, ev: pd.DataFrame, ms: Sequence[int] = OB_MS, tgt: float = 2.0, cost_bp: float = 5.0,
             workers: int = 8, progress=None) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    """Fetch each event's minute bars (cached), run every opening range, and keep the trades with their inputs.
    Returns (rows, sequences [n, OB_L, channels], log)."""
    log = {"events": len(ev), "no_bars": 0, "thin": 0, "no_break": {m: 0 for m in ms}, "trades": {m: 0 for m in ms}}
    if not len(ev):
        return pd.DataFrame(), np.zeros((0, OB_L, len(OB_CH)), np.float32), log
    recs = ev.to_dict("records")

    def get(j):
        r_ = recs[j]
        try:
            return j, client.minute(r_["ticker"], pd.Timestamp(r_["date"]).date())
        except PlanError:
            raise
        except Exception:
            return j, None
    rows, seqs = [], []
    nxt_cols = [(f"d{k}_o", f"d{k}_h", f"d{k}_l", f"d{k}_c") for k in range(1, 10) if f"d{k}_o" in ev]

    def handle(j, mb):
        r_ = recs[j]
        if mb is None or mb.empty:
            log["no_bars"] += 1
            return
        nxt = [tuple(_n(r_[c_], np.nan) for c_ in cs) for cs in nxt_cols]
        for m in ms:
            tr = ob_trade(mb, r_["date"], m, nxt, tgt, cost_bp)
            if tr is None:
                log["thin"] += 1
                continue
            if not tr["trig"]:
                log["no_break"][m] += 1
                continue
            st_, sq = ob_features(mb, r_["date"], tr, r_)
            log["trades"][m] += 1
            rows.append({"ticker": r_["ticker"], "date": r_["date"], **{k: tr[k] for k in (
                "m", "entry_time", "fill", "stop", "R", "intra_R", "intra_win", "intra_how", "swing_R", "swing_win", "swing_how")},
                **{f"x_{k}": v for k, v in st_.items()}})
            seqs.append(sq)
    idx = list(range(len(recs)))
    if workers > 1 and not isinstance(client, ObDemoClient):
        with ThreadPoolExecutor(max_workers=int(workers)) as ex:
            futs = [ex.submit(get, j) for j in idx]
            for n_, fut in enumerate(as_completed(futs), 1):
                j, mb = fut.result()
                handle(j, mb)
                if progress is not None and n_ % 25 == 0:
                    progress(n_ / len(idx), f"Minute bars {n_:,} of {len(idx):,} gap days ({client.calls:,} requests)")
    else:
        for n_, j in enumerate(idx, 1):
            handle(*get(j))
            if progress is not None and n_ % 50 == 0:
                progress(n_ / len(idx), f"Minute bars {n_:,} of {len(idx):,} gap days")
    if not rows:
        return pd.DataFrame(), np.zeros((0, OB_L, len(OB_CH)), np.float32), log
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    order = df.sort_values(["date", "ticker", "m"], kind="stable").index.to_numpy()
    return df.iloc[order].reset_index(drop=True), np.stack(seqs)[order], log


def ob_by_bucket(rows: pd.DataFrame, wf: Dict[str, Any], h: str, w: str, q: int = 5) -> pd.DataFrame:
    """Average R and win rate by out-of-sample score quintile."""
    d = pd.concat([rows.reset_index(drop=True), wf["oos"].reset_index(drop=True)], axis=1)
    d = d[d["fold"].notna() & d[f"{w}_{h}"].notna() & d[f"{h}_R"].notna()]
    if len(d) < q * 10:
        return pd.DataFrame()
    d["bucket"] = pd.qcut(d[f"{w}_{h}"].rank(method="first"), q, labels=[f"Q{i}" for i in range(1, q + 1)])
    return d.groupby(["m", "bucket"], observed=True).agg(trades=(f"{h}_R", "size"), R=(f"{h}_R", "mean"),
                                                         win=(f"{h}_win", "mean"), p=(f"{w}_{h}", "mean")).reset_index()


def ob_render_alpha_section(res: Dict[str, Any], rows: pd.DataFrame, h_sel: str) -> None:
    """Section 3 of the breakout tab: do the alpha inputs add information, which alphas the models lean on, and how
    the alphas group."""
    sec("3 · The alpha engine: does it add information beyond the break?")
    V = res.get("vscore")
    if V is None or not len(V) or len(res.get("variants") or []) < 2:
        note("These results were trained on the break inputs only. " + (
            "Press Train and test to run the alpha input sets next to them." if ob_has_alphas(rows) else
            "Add the alpha inputs (the button above), then Train and test."))
        return
    P_ = st.column_config.NumberColumn
    sc = res["score"]
    tone = {"ADDS INFORMATION": "good", "WORSE": "bad"}
    kpi_row([kpi_html(f"Alphas, {r['m']}-min {r['head']}", r.get("alphas", "n/a"),
                      f"best: {r.get('alphas_best', '')}, t {_n(r.get('t_alphas'), np.nan):+.1f} vs without",
                      tone.get(r.get("alphas"), "")) for r in sc.to_dict("records")][:6])
    show = V[V["head"] == h_sel].copy()
    show["inputs"] = show["inputs"].map(lambda v: "break inputs only" if v == "base" else OB_VAR_LABEL[v])
    show["model"] = show["model"].map({"nn": "network", "gbm": "trees"})
    cols = [c_ for c_ in ("m", "inputs", "model", "status", "auc", "R", "n", "edge", "t", "t_pick", "vs_base", "t_vs_base",
                          "q_vs_base") if c_ in show]
    show_df(show[cols], column_config={
        "m": P_("range (min)"), "status": st.column_config.TextColumn("alphas"), "auc": P_("AUC", format="%.3f"),
        "R": P_("avg R, picks", format="%+.3f"), "n": P_("picks"), "edge": P_("edge over all (R/day)", format="%+.3f"),
        "t": P_("t", format="%+.1f"), "t_pick": P_("picks' own t", format="%+.1f"),
        "vs_base": P_("picks less the same model without alphas (R/day)", format="%+.3f"),
        "t_vs_base": P_("t", format="%+.1f"), "q_vs_base": P_("BH q", format="%.3f")})
    note("Each input set runs through the same walk-forward. The question is the last three columns: the picks with the "
         "alpha inputs against the same model's picks without them, paired by day. ADDS INFORMATION needs t of "
         f"{ML_T_USE:g}+, positive in both halves, and a Benjamini-Hochberg q of 0.10 or less across every comparison "
         "shown (three alpha sets, two models, each range and head: many tries, so the bar corrects for them). WORSE "
         "means the extra inputs cost more than they gave: the model overfit them. The components and the selection are "
         "fit on each fold's training rows only.")
    imp = ob_importance(res)
    if len(imp):
        it = imp[imp["head"] == h_sel]
        piv = it.pivot_table(index=["feature", "input"], columns="model", values=["auc_drop", "blocks_helped"], aggfunc="first")
        piv.columns = [f"{a}_{b}" for a, b in piv.columns]
        piv = piv.reset_index()
        extra = it.drop_duplicates("feature").set_index("feature")
        for c_ in ("selected_folds", "mi"):
            if c_ in extra:
                piv[c_] = piv["feature"].map(extra[c_])
        sort_c = "auc_drop_gbm" if "auc_drop_gbm" in piv else ("auc_drop_nn" if "auc_drop_nn" in piv else None)
        if sort_c:
            piv = piv.sort_values(sort_c, ascending=False)
        n_blk = int(it["blocks"].max()) if len(it) else 0
        show_df(piv.drop(columns=["feature"]).head(15), column_config={
            "input": st.column_config.TextColumn("alpha input"),
            "auc_drop_gbm": P_("trees: AUC lost when shuffled", format="%+.4f"),
            "blocks_helped_gbm": P_(f"trees: blocks it helped (of {n_blk})"),
            "auc_drop_nn": P_("network: AUC lost when shuffled", format="%+.4f"),
            "blocks_helped_nn": P_(f"network: blocks it helped (of {n_blk})"),
            "selected_folds": P_("picked by the selection (folds)"),
            "mi": P_("mutual information with a win (nats)", format="%.5f")})
        note("Which alphas the models lean on: each alpha input shuffled in turn on every test block, in the models "
             "that saw every alpha, and the AUC that costs (permutation importance). Near zero or negative means the "
             "model didn't use it out of sample. Alphas that move together share the credit, so a pair of near-twins can "
             "each look small: the components table below shows which ones move together. The selection column counts "
             f"the folds where the input was among the {OB_SELECT_K} with the most mutual information with a win on "
             "that fold's training rows (deciles, so U-shapes count).")
        bc = ob_importance_by_category(imp, h_sel)
        if len(bc):
            show_df(bc, column_config={
                "category": st.column_config.TextColumn("category"),
                "auc_drop_gbm": P_("trees: AUC lost, all its inputs", format="%+.4f"),
                "auc_drop_nn": P_("network: AUC lost, all its inputs", format="%+.4f"),
                "helping": P_("inputs that helped (trees)"), "inputs": P_("inputs"),
                "top": st.column_config.TextColumn("its strongest input (trees)"),
                "high_means": st.column_config.TextColumn("high means"), "low_means": st.column_config.TextColumn("low means")})
            note("By category: each category's alphas (the selected and reference ones) plus its category score, their "
                 "AUC losses added up. A category the models lean on for these gap-up breaks shows here first; Stocks > "
                 "Alphas by trade reads the same categories for every other kind of trade (shorts, pullbacks, rebounds).")
    ev_, ld_ = ob_pca_describe(rows)
    if len(ld_):
        fits = res.get("fits")
        kk = fits.loc[fits["variant"] == "pca", "pca_k"] if fits is not None and "pca_k" in fits else pd.Series(dtype=float)
        ex = fits.loc[fits["variant"] == "pca", "pca_explained"] if fits is not None and "pca_explained" in fits else pd.Series(dtype=float)
        here = ""
        if len(kk):
            here = (f" (here {int(kk.min())} in every fold" if kk.min() == kk.max() else f" (here {int(kk.min())} to {int(kk.max())}")
            here += f", explaining {ex.min():.0%} to {ex.max():.0%})" if len(ex) and ex.min() != ex.max() else (
                f", explaining {ex.min():.0%})" if len(ex) else ")")
        show_df(ld_, column_config={"explains": P_("share of the alphas' variance", format="percent"),
                                    "loads on": st.column_config.TextColumn("heaviest loadings (sign)")})
        note(f"How the alpha inputs group (principal components of every gap day's alphas). The PCA input set keeps the "
             f"fewest components that explain {OB_PCA_VAR:.0%} of the variance, at most {OB_PCA_MAX}"
             + here
             + ". PCA doesn't know about breakouts: it compresses alphas that say the same thing, which can help the "
               "network with fewer trades; whether that's information is the table above.")


def render_orb(cfg, uni: pd.DataFrame, ab, bars: Dict[str, pd.DataFrame], bench_bars: Dict[str, pd.DataFrame]) -> None:
    ss = st.session_state
    src = cfg["source"]
    sec("Breakout model: Luk's gappers, the opening-range break, scored by a network")
    if src not in ("massive", "demo"):
        warnbox("The breakout model needs minute bars: choose Massive or Demo.")
        return
    ml_torch_note()
    c = st.columns([1, 1, 1, 1.6, 1])
    years = int(c[0].number_input("Years of history", 1, 5, 5 if src == "massive" else 3, 1, key="obx_years"))
    demo = src == "demo"                                 # the demo market rarely gaps 4%: looser defaults there
    gap = float(c[1].number_input("Gap up of at least (%)", 1.0, 30.0, 2.0 if demo else OB_DEFAULTS["gap"], 0.5, key="obx_gap"))
    per_day = int(c[2].number_input("Most gaps a day", 1, 100, OB_DEFAULTS["per_day"], 1, key="obx_per_day",
                                    help="The biggest gaps each day, to bound the minute-bar requests (one per gap day)."))
    ms = sorted(c[3].multiselect("Opening ranges (minutes)", list(OB_MS), default=list(OB_MS), key="obx_ms")) or [15]
    cost = float(c[4].number_input("Cost a side (bp)", 0.0, 50.0, OB_DEFAULTS["cost_bp"], 1.0, key="obx_cost"))
    with st.popover("Luk's Premarket filters"):
        prm = {"gap": gap, "per_day": per_day, "min_px": OB_DEFAULTS["min_px"], "swing_days": OB_DEFAULTS["swing_days"],
               "avgvol": st.number_input("Average volume, 10 days, over (thousand shares)", 0.0, 1e5,
                                         100.0 if demo else OB_DEFAULTS["avgvol"], 100.0, key="obx_avgvol"),
               "pxvol": st.number_input("Prior day's price x volume over ($M)", 0.0, 1e4, 5.0 if demo else OB_DEFAULTS["pxvol"],
                                        5.0, key="obx_pxvol"),
               "vol1w": st.number_input("Volatility, 1 week, over (%)", 0.0, 50.0, 1.0 if demo else OB_DEFAULTS["vol1w"], 0.5,
                                        key="obx_vol1w")}
        if demo:
            st.caption("Demo defaults are looser (2% gaps) so the synthetic market has enough trades to train on.")
        st.caption("Market cap isn't applied: there's no history of it. The price x volume floor does most of that work.")
    saved_tr = ml_load("orb_trades.pkl") if src == "massive" else ss.get("obx_trades")
    b1, b2, b3 = st.columns([1.2, 1.2, 3])
    go_b = b1.button("Build the trades", key="obx_build",
                     help="Finds the gap days, fetches each one's minute bars (cached on disk) and runs every opening range. "
                          "On the whole market over 5 years that's thousands of requests: `python ml_models.py orb` runs it "
                          "from the command line instead.")
    if go_b:
        prog = st.progress(0.0, text="Whole-market daily bars")
        P, lab = ml_panel(cfg, bars, years, prog)
        if P is None:
            warnbox(f"No panel: {lab}.")
        else:
            start = P["close"].index[-1] - pd.Timedelta(days=int(years * 365.25))
            ev = ob_events(P, prm, start=start)
            client = ObDemoClient(P) if src == "demo" else ObClient(cfg["key"])
            try:
                rows, seqs, log = ob_build(client, ev, ms, OB_DEFAULTS["tgt"], cost, 8,
                                           lambda f_, t_: prog.progress(min(max(f_, 0.0), 1.0), text=t_))
                if len(rows):
                    try:
                        prog.progress(0.97, text="Alpha inputs: the engine's 27 alphas at each gap day's prior close")
                        rows = ob_attach_alphas(rows, ob_alpha_inputs(P, ev))
                    except Exception as e:
                        warnbox(f"Breakout model: the alpha inputs failed ({e}); the trades are kept without them.")
                pack = {"rows": rows, "seqs": seqs, "log": log, "prm": prm, "ms": ms, "label": lab, "calls": client.calls,
                        "built": datetime.now().isoformat(timespec="seconds"), "cost_bp": cost}
                if src == "massive":
                    ml_save(pack, "orb_trades.pkl")
                ss["obx_trades"] = pack
                saved_tr = pack
            except PlanError as e:
                warnbox(f"Massive refused the minute bars ({e}).")
        prog.empty()
    has_al = saved_tr is not None and ob_has_alphas(saved_tr["rows"])
    if saved_tr is not None and len(saved_tr["rows"]) and not has_al:
        if b3.button("Add the alpha inputs", key="obx_add_alphas",
                     help="These trades were built without the alpha engine's inputs. This computes them from the daily "
                          "panel (no minute bars needed) and saves them with the trades."):
            prog = st.progress(0.0, text="Whole-market daily bars")
            span = (pd.to_datetime(saved_tr["rows"]["date"]).max() - pd.to_datetime(saved_tr["rows"]["date"]).min()).days
            P, lab = ml_panel(cfg, bars, max(years, int(math.ceil(span / 365.25)) + 1), prog)
            if P is None:
                warnbox(f"No panel: {lab}.")
            else:
                try:
                    prog.progress(0.5, text="Alpha inputs: the engine's 27 alphas at each gap day's prior close")
                    ev_ = saved_tr["rows"][["ticker", "date"]].drop_duplicates()
                    saved_tr = {**saved_tr, "rows": ob_attach_alphas(saved_tr["rows"], ob_alpha_inputs(P, ev_))}
                    if src == "massive":
                        ml_save(saved_tr, "orb_trades.pkl")
                    ss["obx_trades"] = saved_tr
                    has_al = ob_has_alphas(saved_tr["rows"])
                except Exception as e:
                    warnbox(f"Breakout model: the alpha inputs failed ({e}).")
            prog.empty()
    vsel = ["base"]
    if has_al:
        vsel = b3.multiselect("Input sets to compare", list(OB_VARIANTS), default=list(OB_VARIANTS), key="obx_variants",
                              format_func=lambda v: "break inputs only" if v == "base" else f"break inputs {OB_VAR_LABEL[v]}",
                              help="Each set runs through the same walk-forward with the network and the trees. The "
                                   "break inputs alone are always run: they are what the alphas have to improve on.")
        vsel = ["base"] + [v for v in vsel if v != "base"]
    go_t = b2.button("Train and test", key="obx_train", disabled=saved_tr is None)     # drawn after a build, so it's live
    if go_t and saved_tr is not None and len(saved_tr["rows"]):
        prog = st.progress(0.0, text="Walk-forward")
        wf = ob_walk_forward(saved_tr["rows"], saved_tr["seqs"], progress=lambda f_, t_: prog.progress(min(f_, 1.0), text=t_),
                             variants=vsel)
        sc = ob_score(saved_tr["rows"], wf)
        prog.progress(0.95, text="The final models on every trade")
        final = ob_fit_final(saved_tr["rows"], saved_tr["seqs"], variants=wf["variants"])
        res = {"score": sc, "folds": wf["folds"], "gbm": wf["gbm"], "nn": wf["nn"], "oos": wf["oos"],
               "built": datetime.now().isoformat(timespec="seconds"), "final": final, "variants": wf["variants"],
               "vscore": ob_score_variants(saved_tr["rows"], wf) if len(wf["variants"]) > 1 else pd.DataFrame(),
               "perm": wf["perm"], "fits": wf["fits"]}
        if src == "massive":
            ml_save(res, "orb_results.pkl")
        ss["obx_res"] = res
        prog.empty()
    res = ss.get("obx_res") or (ml_load("orb_results.pkl") if src == "massive" else None)
    if saved_tr is None:
        note("Luk buys gappers on a break of the opening-range high with the stop at the day's low. This tab rebuilds that "
             "trade on every liquid US stock that gapped up 4%+ (his Premarket filters, delisted names included), for 5, "
             "15 and 30-minute ranges, labels each break by what happened (2R before the stop by the close, and within "
             "five sessions), and trains a small network on the minute bars before the break plus the gap, pre-market "
             "and daily context. The network has to beat taking every break and boosted trees on the same inputs. "
             "Each gap day also carries the alpha engine's view at the prior close (27 alphas, their categories and the "
             "composite, ranked among the 1,000 most-traded names), run as extra input sets: every alpha, their "
             "principal components, and the most informative ones, each against the same models without them.")
        with st.expander("How the breakout model works, and the sources"):
            st.markdown(ML_GUIDE)
        return
    rows, log = saved_tr["rows"], saved_tr["log"]
    note(f"{saved_tr['label']}. Built {saved_tr['built']}: {log['events']:,} gap days, "
         + ", ".join(f"{m}-minute range: {log['trades'].get(m, 0):,} breaks ({log['no_break'].get(m, 0):,} without)"
                     for m in saved_tr["ms"]) + f"; {log['no_bars']:,} days without minute bars."
         + (" Demo data: synthetic minute paths with early volume planted to carry information." if src == "demo" else ""))
    sec("1 · The trade itself: every break, after costs")
    base = rows.groupby("m").agg(trades=("intra_R", "size"), intra_win=("intra_win", "mean"), intra_R=("intra_R", "mean"),
                                 swing_win=("swing_win", "mean"), swing_R=("swing_R", "mean")).reset_index()
    P_ = st.column_config.NumberColumn
    show_df(base, column_config={"m": P_("range (min)"), "intra_win": P_("2R by the close", format="percent"),
                                 "intra_R": P_("avg R, intraday", format="%+.3f"), "swing_win": P_("2R within 5 sessions", format="percent"),
                                 "swing_R": P_("avg R, swing", format="%+.3f")})
    if res is None:
        note("Press Train and test to score the network and the trees out of sample.")
        return
    sec("2 · Out of sample: does a model pick better breaks than taking them all?")
    sc = res["score"]
    if not len(sc):
        note("Too few out-of-sample trades to score.")
    else:
        kpi_row([kpi_html(f"{r['m']}-min, {r['head']}", r["verdict"],
                          f"all {r['R_all']:+.2f}R; net {_n(r.get('R_nn'), np.nan):+.2f}R, trees {_n(r.get('R_gbm'), np.nan):+.2f}R",
                          "good" if r["verdict"].startswith("USE") else ("bad" if r["verdict"] == "AVOID" else ""))
                 for r in sc.to_dict("records")][:6])
        cols = [c_ for c_ in ("verdict", "m", "head", "trades", "days", "win_all", "R_all", "t_all", "auc_nn", "R_nn", "edge_nn",
                              "t_nn", "auc_gbm", "R_gbm", "edge_gbm", "t_gbm", "nn_vs_gbm", "t_nn_vs_gbm", "alphas",
                              "alphas_best", "t_alphas") if c_ in sc]
        show_df(sc[cols], column_config={
            "m": P_("range (min)"), "win_all": P_("win, all", format="percent"), "R_all": P_("avg R, all", format="%+.3f"),
            "t_all": P_("t", format="%+.1f"), "auc_nn": P_("AUC, network", format="%.3f"), "R_nn": P_("avg R, network's picks", format="%+.3f"),
            "edge_nn": P_("edge over all (R/day)", format="%+.3f"), "t_nn": P_("t", format="%+.1f"),
            "auc_gbm": P_("AUC, trees", format="%.3f"), "R_gbm": P_("avg R, trees' picks", format="%+.3f"),
            "edge_gbm": P_("edge over all", format="%+.3f"), "t_gbm": P_("t", format="%+.1f"),
            "nn_vs_gbm": P_("network less trees", format="%+.3f"), "t_nn_vs_gbm": P_("t", format="%+.1f"),
            "alphas": st.column_config.TextColumn("alpha inputs"), "alphas_best": st.column_config.TextColumn("best with alphas"),
            "t_alphas": P_("t vs without", format="%+.1f")})
        note(f"Each model's picks are its top fifth by score, with the cut set on its own validation rows before the test "
             f"block. 'Edge' pairs by day: the picks' average R less every break's average R that day, Newey-West t. "
             f"A model is recommended at t of {ML_T_USE:g}+, positive in both halves of the test period, and only if its "
             "picks make money themselves (t of 2+). AUC 0.5 is a coin flip. Trees: " + (res["gbm"] or "not installed") + "; network: " + ("on" if res["nn"] else "PyTorch not installed") + ".")
        h_sel = st.radio("Head", list(OB_HEADS), horizontal=True, key="obx_head",
                         format_func={"intra": "Intraday (2R by the close)", "swing": "Swing (2R within 5 sessions)"}.get)
        parts = []
        for w, lab_w in (("nn", "network"), ("gbm", "trees")):
            if f"{w}_{h_sel}" in res["oos"] and res["oos"][f"{w}_{h_sel}"].notna().any():
                bq = ob_by_bucket(rows, {"oos": res["oos"]}, h_sel, w)
                if len(bq):
                    parts.append(bq.assign(model=lab_w))
        if parts:
            bq = pd.concat(parts)
            bq["range"] = bq["m"].astype(int).astype(str) + "-min"
            ch = alt.Chart(bq, title="Average R by out-of-sample score fifth (Q5 = the model's favourites)").mark_bar().encode(
                x=alt.X("bucket:N", title=None), y=alt.Y("R:Q", title="average R after costs"),
                color=alt.Color("model:N", scale=alt.Scale(domain=["network", "trees"], range=[C_ACCENT, C_BLUE]),
                                legend=alt.Legend(orient="top", title=None)),
                xOffset="model:N", column=alt.Column("range:N", title=None),
                tooltip=["range", "model", "bucket", "trades", alt.Tooltip("R:Q", format="+.3f"), alt.Tooltip("win:Q", format=".1%"),
                         alt.Tooltip("p:Q", format=".1%")])
            try:
                st.altair_chart(ch.properties(height=220, width=220).configure_view(strokeWidth=0)
                                .configure_axis(labelColor=C_MUTED, titleColor=C_MUTED, gridColor="rgba(245,166,35,0.08)")
                                .configure_legend(labelColor=C_MUTED).configure_header(labelColor=C_MUTED))
            except Exception:
                show_df(bq)
        with st.expander("The folds"):
            show_df(res["folds"])
        ob_render_alpha_section(res, rows, h_sel)
    sec("4 · Today's gappers: the break so far, and the odds")
    fin = res.get("final") if res else None
    t1, t2 = st.columns([3, 1])
    names_txt = t1.text_input("Gappers (blank: today's Premarket list from the scanner, 4%+ up)", "", key="obx_today_names")
    go_today = t2.button("Score today's breaks", key="obx_today")
    if go_today:
        today = et_today()
        P, _ = ml_panel(cfg, bars, 1)
        names = [t for t in (_clean_ticker(x) for x in names_txt.split(",")) if t]
        opens: Dict[str, float] = {}
        mg = 0.0
        if src == "demo":
            snap = lk_demo_snapshot(P, today)
        else:
            snap, _ = brief_snapshot(cfg["key"])
        Lv = lk_live(snap, today) if snap else pd.DataFrame()
        if len(Lv):
            mv = Lv["gap_open"].where(Lv["gap_open"].notna(), Lv["chg_now"])
            mg = float(mv.median())
            if not names:
                F = lk_features(P, today, live=True)
                rows_, _ = lk_scan(F, Lv, "premarket", {**LK_DEFAULTS, "avgvol": prm["avgvol"], "pxvol": prm["pxvol"],
                                                        "vol1w": prm["vol1w"]}, "pre-market")
                names = list(rows_[rows_["move"] >= gap / 100].index[:15])
            for t in names:
                if t in Lv.index:
                    o_ = Lv.at[t, "open_live"]
                    opens[t] = float(o_) if np.isfinite(o_) else float(Lv.at[t, "last"])
        if src == "demo":
            today = P["close"].index[-1].date()
            opens = {t: float(P["open"][t].iloc[-1]) for t in (names or list(P["close"].columns[:10]))}
            names = names or list(P["close"].columns[:10])
            # history for context/alphas; client gets a stub today (OHLC = open) so minutes can't plant volume from the close
            P_hist = {k: v.iloc[:-1] for k, v in P.items()}
            stub = {}
            o_last = P["open"].iloc[-1]
            for k in P:
                row = P[k].iloc[[-1]].copy()
                if k in ("high", "low", "close"):
                    row.iloc[0] = o_last.reindex(row.columns).to_numpy()
                stub[k] = pd.concat([P_hist[k], row])
            client = ObDemoClient(stub)
            P = P_hist
        else:
            client = ObClient(cfg["key"])
        a_today = None
        if names and ob_has_alphas(saved_tr["rows"]):
            try:
                a_today = ob_alpha_today(P, names)
            except Exception as e:
                note(f"Today's alpha inputs didn't compute ({e}); the alpha models are skipped.")
        ss["obx_today_res"] = ob_today(client, P, names, today, opens, mg, fin, saved_tr["ms"], a_today,
                                       ob_use_map(res.get("score") if res else None))
    tdy = ss.get("obx_today_res")
    if tdy is not None and len(tdy):
        lead = [c_ for c_ in ("ticker", "m", "status", "best_intra", "best_intra_by", "best_swing", "best_swing_by") if c_ in tdy]
        tdy = tdy[lead + [c_ for c_ in tdy.columns if c_ not in lead]]
        cfg_ = {"m": P_("range (min)"), "gap": P_(format="percent"), "orh": P_("range high", format="%.2f"),
                "orl": P_("range low", format="%.2f"), "fill": P_(format="%.2f"), "stop": P_(format="%.2f"),
                "risk_pct": P_("risk", format="percent"), "target_2r": P_("2R target", format="%.2f"),
                "nn_intra": P_("network: 2R by the close", format="percent"), "nn_swing": P_("network: 2R in 5 sessions", format="percent"),
                "gbm_intra": P_("trees: 2R by the close", format="percent"), "gbm_swing": P_("trees: 2R in 5 sessions", format="percent"),
                "best_intra": P_("recommended: 2R by the close", format="percent"),
                "best_intra_by": st.column_config.TextColumn("from"),
                "best_swing": P_("recommended: 2R in 5 sessions", format="percent"),
                "best_swing_by": st.column_config.TextColumn("from"),
                "alpha_composite": P_("alpha composite (pct of the 1,000)", format="percent",
                                      help="The engine's composite at the prior close, placed among that day's 1,000 "
                                           "most-traded names.")}
        show_df(tdy, column_config=cfg_)
        note("The 'recommended' columns carry the odds from the model section 2's verdict names for that range and head "
             "(with or without the alpha inputs); they're blank where no model beat taking every break out of sample, "
             "and the raw model columns are then a description, not an edge. Bars on Starter are 15 minutes late, so a "
             "break shows up about 15 minutes after it happens.")
    with st.expander("How the breakout model works, and the sources"):
        st.markdown(ML_GUIDE)
