"""Options > Kelly: spreads tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from alpha_options_lab import (
    _kelly_ctx, _kelly_header, _kelly_single, _n, bs_call, kelly_with_uncertainty, kpi_html, kpi_row, note, pct, sec,
    show_df, size_rows, vertical_returns,
)


def joint_kelly(Rmat: np.ndarray, upper: np.ndarray, cap: float, iters: int = 600) -> np.ndarray:
    """max mean log(1 + R f) s.t. 0 <= f <= upper, sum f <= cap (projected gradient)."""
    m = Rmat.shape[1]
    cap = min(cap, 0.98)

    def proj(f):
        f = np.clip(f, 0, upper)
        if f.sum() <= cap:
            return f
        lo, hi = 0.0, float(f.max())
        for _ in range(60):
            t = 0.5 * (lo + hi)
            if np.clip(f - t, 0, upper).sum() > cap:
                lo = t
            else:
                hi = t
        return np.clip(f - hi, 0, upper)

    def obj(f):
        p = 1 + Rmat @ f
        return float(np.mean(np.log(p))) if np.all(p > 0) else -np.inf

    f = np.zeros(m)
    cur, eta = obj(f), 0.5
    for _ in range(iters):
        p = 1 + Rmat @ f
        g = (Rmat / p[:, None]).mean(axis=0)
        while eta > 1e-6:
            fn = proj(f + eta * g)
            v = obj(fn)
            if v > cur + 1e-12:
                f, cur = fn, v
                eta *= 1.3
                break
            eta *= 0.5
        else:
            break
    return f


def render_kelly_options(cfg, ab, bars, bench_bars, frames, clim, mand, hvs) -> None:
    ctx = _kelly_ctx(cfg, ab, bars, bench_bars, frames, clim, mand)
    bankroll, frac, max_loss, sleeve, regime_mult, dd, vol_src, snap, scen = (ctx[k] for k in ("bankroll", "frac", "max_loss", "sleeve", "regime_mult", "dd", "vol_src", "snap", "scen"))
    _kelly_header(ctx, "Debit sleeve", sleeve)
    # ---- spreads -------------------------------------------------------------
    sec("Debit spreads from the screen")
    deb = st.session_state.get("debits")
    verts = deb["verts"] if deb else None
    if verts is None or len(verts) == 0:
        note("Run the Debit screen first; its verticals are sized here.")
    else:
        c = st.columns(4)
        order = c[0].selectbox("Take the top spreads by", ["value_minus_debit", "p_above_be_hv", "max_profit_pct"], key="k_vsort",
                               format_func={"value_minus_debit": "Value at HV20 minus debit", "p_above_be_hv": "P(above breakeven)",
                                            "max_profit_pct": "Max profit %"}.get)
        n_top = c[1].slider("How many", 5, 60, 20, key="k_vn")
        per_name = c[2].slider("Max per ticker", 1, 5, 2, key="k_vper")
        fill = c[3].number_input("Fill haircut, % of debit", 0.0, 50.0, 5.0, 1.0, key="k_fill") / 100.0
        joint = st.checkbox("Also solve the sleeve jointly (correlation-aware, same historical dates)", True, key="k_joint")
        conservative = st.checkbox("For stale prints, pay the larger of the print and the legs' own-IV model price", True,
                                   key="k_cons", help="End-of-day prints on two legs taken at different times can make a "
                                   "spread look cheap; Kelly would size that noise as edge.")
        if st.button("Size these spreads"):
            pool = verts.sort_values(order, ascending=False).groupby("ticker").head(per_name).head(n_top)
            rows, prog = [], st.progress(0.0, text="Scenarios")
            for i, v in enumerate(pool.to_dict("records"), 1):
                tk = v["ticker"]
                h = max(1, int(round(v["dte"] * 252 / 365)))
                vol = v.get("atm_iv") if (vol_src == "ATM IV" and _n(v.get("atm_iv"), 0) > 0) else hvs.get(tk, 0.3)
                sc, (mu, se, lab) = scen(tk, h, vol, _n(v.get("score"), np.nan))
                prog.progress(i / len(pool), text=f"Scenarios {i}/{len(pool)}")
                if sc is None:
                    continue
                S0, K1, K2 = v["spot"], v["long_strike"], v["short_strike"]
                d_eff = v["debit"] * (1 + fill)
                priced = "print"
                if conservative and v.get("stale") and _n(v.get("iv_long"), 0) > 0 and _n(v.get("iv_short"), 0) > 0:
                    T = max(v["dte"], 1) / 365.0
                    d_model = float(bs_call(S0, K1, T, v["iv_long"]) - bs_call(S0, K2, T, v["iv_short"])) * (1 + fill)
                    if d_model > d_eff:
                        d_eff, priced = d_model, "model (print looked cheap)"
                res = kelly_with_uncertainty(lambda s, S0=S0, K1=K1, K2=K2, d=d_eff: vertical_returns(s, S0, K1, K2, d),
                                             sc, se, dd=dd)
                ST = S0 * np.exp(sc["C"][:, -1])
                rows.append({"ticker": tk, "spread": f"{K1:g}/{K2:g}C {v['expiration']}", "dte": v["dte"], "h": h,
                             "debit_eff": d_eff, "priced_at": priced, "composite": v.get("score"), "bucket": lab, "edge_mu": mu,
                             "p_max": float(np.mean(ST >= K2)), "p_profit": float(np.mean(ST > K1 + d_eff)),
                             "exp_return": res["mean_R"], "f_raw": res["f_raw"], "shrink": res["shrink"], "f_dd": res["f_dd"],
                             "n_eff": res["n_eff"], "loss_per_unit": 1.0, "refuse": tk in cfg["refuse"],
                             "_R": res["R"], "_dates": sc["dates"]})
            prog.empty()
            sized = size_rows(rows, bankroll, frac, max_loss, regime_mult)
            tot = sum(r["f_final"] for r in sized)
            scale = min(1.0, sleeve / tot) if tot > 0 else 1.0
            for r in sized:
                r["f_sleeve"] = r["f_final"] * scale
                r["contracts"] = int(bankroll * r["f_sleeve"] // (r["debit_eff"] * 100)) if r["debit_eff"] > 0 else 0
            if joint:
                live = [r for r in sized if r["f_raw"] > 0 and not r["refuse"]]
                if len(live) >= 2:
                    common = live[0]["_dates"]
                    for r in live[1:]:
                        common = common.intersection(r["_dates"])
                    if len(common) >= 60:
                        Rm = np.column_stack([pd.Series(r["_R"], index=r["_dates"]).reindex(common).to_numpy() for r in live])
                        upper = np.full(len(live), 0.95)
                        fj = joint_kelly(np.nan_to_num(Rm), upper, sleeve / max(frac * regime_mult, 1e-6))
                        for r, f_ in zip(live, fj):
                            # same order of haircuts as the single-spread sizing
                            r["f_joint"] = min(f_ * r["shrink"] * frac * regime_mult, r["f_dd"], max_loss)
                            r["contracts_joint"] = int(bankroll * r["f_joint"] // (r["debit_eff"] * 100))
            st.session_state["kelly_spreads"] = sized
        sized = st.session_state.get("kelly_spreads")
        if sized:
            df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in sized])
            df = df.sort_values("f_sleeve", ascending=False)
            tot = df["f_sleeve"].sum()
            kpi_row([kpi_html("Spreads with an edge", int((df["f_raw"] > 0).sum()), f"of {len(df)} sized"),
                     kpi_html("Premium at risk", pct(tot, 1), f"${bankroll * tot:,.0f} after the sleeve cap"),
                     kpi_html("Joint solution", pct(df.get("f_joint", pd.Series(dtype=float)).fillna(0).sum(), 1),
                              "correlation-aware total" if "f_joint" in df else "not solved")])
            cols = ["ticker", "spread", "dte", "debit_eff", "priced_at", "composite", "bucket", "edge_mu", "p_profit", "p_max", "exp_return",
                    "f_raw", "shrink", "f_dd", "f_final", "f_sleeve", "contracts", "f_joint", "contracts_joint", "binding", "n_eff"]
            P = st.column_config.NumberColumn
            show_df(df[[c_ for c_ in cols if c_ in df.columns]], height=420, column_config={
                "debit_eff": P("debit (with haircut)", format="%.2f"), "composite": P(format="%.0f"),
                "edge_mu": P("edge over h", format="percent"), "p_profit": P("P(profit)", format="percent"),
                "p_max": P("P(max)", format="percent"), "exp_return": P("E[return] per $", format="%+.3f"),
                "f_raw": P("full Kelly", format="percent"), "shrink": P(format="%.2f"),
                "f_dd": P("drawdown cap", format="percent"), "f_final": P("sized", format="percent"),
                "f_sleeve": P("after sleeve cap", format="percent"), "f_joint": P("joint", format="percent"),
                "n_eff": P(format="%.0f")})
            note("Stakes are premium as a share of bankroll; the premium is the maximum loss. Held to expiry, no early "
                 "management. 'Joint' re-solves all positive-edge spreads together on the same historical dates, so "
                 "spreads on correlated names share one budget instead of each taking a full Kelly bet.")

    _kelly_single(ctx, cfg, bars, bench_bars, hvs, ["Call spread on a ticker", "Binary payoff"], "opt")
