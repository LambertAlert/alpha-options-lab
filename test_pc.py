"""Tests for Stocks > Player card: the AR(1) and its Newey-West t on simulated series, the half-life, the variance
ratio against its AR(1) formula, the Hurst exponent on a random walk, a mean-reverting and a trending price, the
returns after planted stretches, the stage and the style labels, the list-wide stats against the one-name ones, the
percentile ranking, the season lines and the splits by hand.
Run: python test_pc.py"""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import alpha_options_lab as L

PASS, FAIL = 0, []


def check(name, cond, info=""):
    global PASS
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL.append(name)
        print(f"  FAIL {name} {info}")


def ar_series(phi, n, seed, sd=0.01):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sd, n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


print("AR(1)")
a = L.pc_ar1(ar_series(-0.3, 4000, 1))
check("recovers phi = -0.3 from 4,000 days, t strongly negative", abs(a["phi"] + 0.3) < 0.04 and a["t"] < -10, a)
w = L.pc_ar1(ar_series(0.0, 4000, 2))
check("white noise: phi near 0, |t| under 2.5", abs(w["phi"]) < 0.04 and abs(w["t"]) < 2.5, w)
x = ar_series(0.0, 2000, 3)
ols_se = np.sqrt(np.var(x[1:] - w["a"] - w["phi"] * x[:-1]) / ((x[:-1] - x[:-1].mean()) ** 2).sum())
check("on independent data the Newey-West error is close to the plain OLS one", abs(L.pc_ar1(x)["se"] / ols_se - 1) < 0.15)
check("too short: no estimate", np.isnan(L.pc_ar1(np.arange(10.0))["phi"]))

print("Half-life")
check("phi 0.5 -> 1 session; phi 0.9 -> ln 2 / -ln 0.9 = 6.58", abs(L.pc_half_life(0.5) - 1) < 1e-12 and abs(L.pc_half_life(0.9) - 6.5788) < 1e-3)
check("phi 1 never comes back; phi <= 0 is under a day", L.pc_half_life(1.0) == np.inf and L.pc_half_life(-0.2) == 0.0)
z = ar_series(0.8, 5000, 4)
check("a simulated stretch with phi 0.8 gives a half-life near 3.1 sessions", abs(L.pc_half_life(L.pc_ar1(z)["phi"]) - 3.106) < 0.4)

print("Variance ratio")
v0 = L.pc_vr(ar_series(0.0, 3000, 5))
check("random returns: VR(5) near 1, |z| under 2.5", abs(v0["vr"] - 1) < 0.08 and abs(v0["z"]) < 2.5, v0)
for phi in (-0.3, 0.3):
    vv = L.pc_vr(ar_series(phi, 6000, 6))
    theory = 1 + 2 * sum((1 - k / 5) * phi ** k for k in range(1, 5))
    check(f"AR(1) returns with phi {phi:+.1f}: VR(5) matches 1 + 2 sum (1 - k/q) phi^k = {theory:.3f}, and the z has the right sign",
          abs(vv["vr"] - theory) < 0.07 and np.sign(vv["z"]) == np.sign(phi) and abs(vv["z"]) > 3, vv)

print("Hurst")
rng = np.random.default_rng(7)
rw = np.cumsum(rng.normal(0, 0.01, 3000))
check("a random walk: about 0.5", abs(L.pc_hurst(rw) - 0.5) < 0.07, L.pc_hurst(rw))
mr = ar_series(0.7, 3000, 8)
check("a mean-reverting price (AR(1) level, phi 0.7): well under 0.5", L.pc_hurst(mr) < 0.3, L.pc_hurst(mr))
tr = np.cumsum(ar_series(0.4, 3000, 9))
check("a trending price (returns with phi +0.4): over 0.5", L.pc_hurst(tr) > 0.55, L.pc_hurst(tr))

print("After its own stretches")
idx = pd.bdate_range("2021-01-01", periods=400)
c = pd.Series(100.0 + 0.1 * (-1.0) ** np.arange(400), index=idx)   # a tiny zigzag: never stretched on its own
for d0 in (100, 200, 300):                                  # three planted dips, each followed by a rally
    c.iloc[d0] -= 5
    c.iloc[d0 + 1:d0 + 6] += np.linspace(1, 5, 5)
zz = L.pc_stretch(c)
F = L.pc_cond_fwd(c, zz)
row = F[(F["case"].str.startswith("z <=")) & (F["h"] == 5)].iloc[0]
hand = np.mean([c.iloc[d0 + 5] / c.iloc[d0] - 1 for d0 in (100, 200, 300)])
check("the three planted dips are the events, read 5 sessions on, by hand", row["n"] == 3 and abs(row["mean"] - hand) < 1e-12, (row.to_dict(), hand))
check("they beat any day's 5-session return, and all went up", row["edge"] > 0.03 and row["up"] == 1.0)

print("Stage, style")
up = pd.Series(np.linspace(50, 150, 400), index=pd.bdate_range("2020-01-01", periods=400))
check("a steady rise: Stage 2; a steady fall: Stage 4", L.pc_stage(up).startswith("Stage 2") and L.pc_stage(up[::-1].set_axis(up.index)).startswith("Stage 4"))
check("styles: reverting returns, trending returns, random returns",
      L.pc_style(L.pc_ar1(ar_series(-0.2, 2000, 11)), L.pc_vr(ar_series(-0.2, 2000, 11))) == "MEAN-REVERTER"
      and L.pc_style(L.pc_ar1(ar_series(0.2, 2000, 12)), L.pc_vr(ar_series(0.2, 2000, 12))) == "TRENDER"
      and L.pc_style(L.pc_ar1(ar_series(0.0, 2000, 13)), L.pc_vr(ar_series(0.0, 2000, 13))) == "RANDOM WALKER")

print("The list and its percentiles")
names = list(L.demo_universe()["ticker"])[:25]
bars = {t: L._demo_daily(t, L.UNIVERSE_DAYS) for t in names + ["SPY"]}
spy = bars.pop("SPY")["close"]
P = L.panel_from_bars(bars)
U = L.pc_universe(P, spy)
t0 = names[3]
r0 = P["close"][t0].pct_change().iloc[-L.PC_LOOK:].to_numpy()
check("the list's AR(1) equals the one-name AR(1)", abs(U.at[t0, "ar1"] - L.pc_ar1(r0)["phi"]) < 1e-9, (U.at[t0, "ar1"], L.pc_ar1(r0)["phi"]))
z0 = L.pc_stretch(P["close"][t0]).iloc[-L.PC_LOOK:].to_numpy()
check("the list's stretch AR(1) equals the one-name one", abs(U.at[t0, "ar1_z"] - L.pc_ar1(z0)["phi"]) < 1e-9)
check("the list's Hurst is the one-name Hurst (sample vs population spread: within 0.01)",
      abs(U.at[t0, "hurst"] - L.pc_hurst(np.log(P["close"][t0].iloc[-L.PC_LOOK:].to_numpy()))) < 0.01)
raw = (0.4 * P["close"] / P["close"].shift(63) + 0.2 * P["close"] / P["close"].shift(126) + 0.2 * P["close"] / P["close"].shift(189)
       + 0.2 * P["close"] / P["close"].shift(252)).iloc[-1]
check("the RS rating ranks the IBD formula from 1 to 99", U["rs_rating"].between(1, 99).all() and U["rs_rating"].idxmax() == raw.idxmax())
Pc = L.pc_percentiles(U)
lo_phi = U["rev_ar1"].idxmin()
check("percentiles: the most negative AR(1) ranks highest for reversal; the highest RS ranks highest",
      Pc["rev_ar1"].idxmax() == lo_phi and Pc["rs_rating"].idxmax() == U["rs_rating"].idxmax() and Pc.stack().between(0, 100).all())

print("Season lines and splits")
S = L.pc_seasons(P["close"][t0], spy)
cc = P["close"][t0].dropna()
y = sorted(set(cc.index.year))[1]
yr = cc[cc.index.year == y]
prev = cc[cc.index < yr.index[0]].iloc[-1]
row = S[S["season"] == str(y)].iloc[0]
check("a season's return runs from the prior year's last close", abs(row["return"] - (yr.iloc[-1] / prev - 1)) < 1e-12)
check("its worst drawdown by hand", abs(row["max_dd"] - (yr / yr.cummax() - 1).min()) < 1e-12)
check("a career line closes the table", S["season"].iloc[-1] == "Career" and S["sessions"].iloc[-1] == len(cc))
Sp = L.pc_splits(P["open"][t0], P["close"][t0], spy)
c3 = cc.iloc[-L.PC_LOOK * 3 - 1:]
rr = c3.pct_change().iloc[1:]
rs = spy.reindex(c3.index).ffill().pct_change().iloc[1:]
check("up capture by hand: the name's mean on SPY up days over SPY's", abs(Sp["up_capture"] - rr[rs > 0].mean() / rs[rs > 0].mean()) < 1e-12)
check("weekday and month tables", len(Sp["weekday"]) == 5 and 1 <= len(Sp["month"]) <= 12)
K = L.pc_card(P["close"][t0], P["open"][t0], spy)
check("the whole card builds", {"ar", "half_life", "vr", "hurst", "fwd", "seasons", "splits", "style", "stage"} <= set(K) and len(K["roll_ar1"].dropna()) > 100)

print(f"\n{PASS} passed, {len(FAIL)} failed")
if FAIL:
    raise SystemExit(1)
