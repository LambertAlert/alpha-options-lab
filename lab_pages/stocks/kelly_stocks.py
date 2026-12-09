"""Stocks > Kelly: stock trades tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    _kelly_ctx, _kelly_header, _kelly_single, _n, atr_pct, kelly_with_uncertainty, kpi_html, kpi_row, note, sec,
    show_df, size_rows, stock_trade_returns, warnbox,
)


def render_kelly_stocks(cfg, ab, bars, bench_bars, frames, clim, mand, hvs) -> None:
    ctx = _kelly_ctx(cfg, ab, bars, bench_bars, frames, clim, mand)
    bankroll, frac, max_loss, sleeve, regime_mult, dd, vol_src, snap, scen = (ctx[k] for k in ("bankroll", "frac", "max_loss", "sleeve", "regime_mult", "dd", "vol_src", "snap", "scen"))
    _kelly_header(ctx, "Stock book gross cap", 1.0)
    # ---- stocks --------------------------------------------------------------
    sec("Stock trades from the shortlist (stop and target)")
    if ab is None:
        note("Load a universe first.")
    else:
        ranked = snap["composite"].dropna().sort_values(ascending=False)
        ranked = ranked[~ranked.index.isin(cfg["refuse"])]
        scr = st.session_state.get("screener_names") or []
        src_n = st.radio("Names from", ["composite", "screener"], horizontal=True, key="k_src",
                         format_func={"composite": "Top composite", "screener": f"Screener results ({len(scr)})"}.get)
        c = st.columns(5)
        n_s = c[0].slider("Top names", 5, 50, 15, key="k_sn")
        units = c[1].radio("Levels in", ["ATR", "%"], horizontal=True, key="k_units")
        stop_in = c[2].number_input("Stop", 0.1, 30.0, 1.0 if units == "ATR" else 4.0, 0.1, key=f"k_stop_{units}")
        tgt_in = c[3].number_input("Target", 0.1, 60.0, 2.0 if units == "ATR" else 8.0, 0.1, key=f"k_tgt_{units}")
        h_s = int(c[4].number_input("Max hold (sessions)", 1, 45, 5, key="k_hs"))
        if st.button("Size these trades"):
            rows = []
            pool = ([t for t in scr if t not in cfg["refuse"]] if src_n == "screener" else list(ranked.index))[:n_s]
            for tk in pool:
                ohlc = bars.get(tk)
                if ohlc is None:
                    continue
                a = atr_pct(ohlc)
                stop, tgt = (stop_in * a, tgt_in * a) if units == "ATR" else (stop_in / 100, tgt_in / 100)
                if stop >= 0.95:
                    continue
                sc, (mu, se, lab) = scen(tk, h_s, hvs.get(tk, 0.3), _n(ranked.get(tk), np.nan))
                if sc is None:
                    continue
                res = kelly_with_uncertainty(lambda s, a_=stop, b_=tgt: stock_trade_returns(s, a_, b_)[0], sc, se, dd=dd)
                _, info = stock_trade_returns(sc, stop, tgt)
                px = float(ohlc["close"].iloc[-1])
                rows.append({"ticker": tk, "composite": ranked.get(tk), "bucket": lab, "price": px, "stop": stop, "target": tgt,
                             "p_target": info["p_target"], "p_stop": info["p_stop"], "p_timeout": info["p_timeout"],
                             "exp_return": res["mean_R"], "f_raw": res["f_raw"], "shrink": res["shrink"], "f_dd": res["f_dd"],
                             "n_eff": res["n_eff"], "loss_per_unit": stop, "refuse": False})
            sized = size_rows(rows, bankroll, frac, max_loss, regime_mult)
            gross = sum(r["f_final"] for r in sized)
            scale = min(1.0, 1.0 / gross) if gross > 0 else 1.0
            for r in sized:
                r["f_book"] = r["f_final"] * scale
                r["shares"] = int(bankroll * r["f_book"] // r["price"])
                r["risk_dollars"] = r["shares"] * r["price"] * r["stop"]
            st.session_state["kelly_stocks"] = sized
        sized = st.session_state.get("kelly_stocks")
        if sized:
            df = pd.DataFrame(sized).sort_values("f_book", ascending=False)
            P = st.column_config.NumberColumn
            cols = ["ticker", "composite", "bucket", "price", "stop", "target", "p_target", "p_stop", "p_timeout", "exp_return",
                    "f_raw", "shrink", "f_dd", "f_final", "f_book", "shares", "risk_dollars", "binding", "n_eff"]
            show_df(df[cols], height=380, column_config={
                "composite": P(format="%.0f"), "price": P(format="%.2f"), "stop": P(format="percent"), "target": P(format="percent"),
                "p_target": P("P(target first)", format="percent"), "p_stop": P("P(stop first)", format="percent"),
                "p_timeout": P("P(neither)", format="percent"), "exp_return": P("E[return]", format="%+.4f"),
                "f_raw": P("full Kelly (position)", format="percent"), "shrink": P(format="%.2f"),
                "f_dd": P("drawdown cap", format="percent"), "f_final": P("sized", format="percent"),
                "f_book": P("after gross cap", format="percent"), "risk_dollars": P("$ at stop", format="dollar"),
                "n_eff": P(format="%.0f")})
            note("Position size is a share of bankroll; loss at the stop is position x stop distance. Gaps through the stop "
                 "fill at the open. Days that touch both levels count as stopped.")

    _kelly_single(ctx, cfg, bars, bench_bars, hvs, ["Stop / target trade"], "stk")
    # ---- journal calibration -------------------------------------------------
    with st.expander("Check your probabilities against your trade journal"):
        note("Kelly is only as good as the probabilities fed to it. Upload a CSV with a column 'p' (the probability you "
             "used when sizing) and 'win' (1/0). Overconfident probabilities make Kelly oversize.")
        up = st.file_uploader("Journal CSV", type=["csv"], key="k_journal")
        if up is not None:
            j = pd.read_csv(up)
            cols = {c_.lower(): c_ for c_ in j.columns}
            if "p" in cols and ("win" in cols or "outcome" in cols):
                pj = pd.to_numeric(j[cols["p"]], errors="coerce")
                wj = pd.to_numeric(j[cols.get("win", cols.get("outcome"))], errors="coerce")
                m = pj.notna() & wj.notna()
                pj, wj = pj[m].clip(0, 1), wj[m].clip(0, 1)
                bins = pd.cut(pj, np.linspace(0, 1, 11), include_lowest=True)
                rel = pd.DataFrame({"p": pj, "w": wj, "bin": bins}).groupby("bin", observed=True).agg(
                    n=("w", "size"), predicted=("p", "mean"), observed=("w", "mean")).reset_index()
                rel["bin"] = rel["bin"].astype(str)
                brier = float(((pj - wj) ** 2).mean())
                kpi_row([kpi_html("Trades", len(pj)), kpi_html("Brier score", f"{brier:.3f}", "lower is better; 0.25 = coin flip at 50%"),
                         kpi_html("Mean predicted vs observed", f"{pj.mean():.1%} / {wj.mean():.1%}",
                                  "overconfident" if pj.mean() > wj.mean() + 0.03 else "in line",
                                  "bad" if pj.mean() > wj.mean() + 0.03 else "good")])
                show_df(rel, column_config={"predicted": st.column_config.NumberColumn(format="percent"),
                                            "observed": st.column_config.NumberColumn(format="percent")})
            else:
                warnbox("Need columns 'p' and 'win'.")
