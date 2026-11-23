# Stocks > Player card (Nov 22 2026)

Neil asked for a stat page like a baseball card for a stock he likes, with an AR(1) to complement the mean-reverting
alpha. The new Stocks tab "Player card" (`render_pc`, right after the Screener) does it.

## The front
- **Header**
  - The ticker, name and price.
  - **Team** (theme · industry).
  - **Position**: Weinstein stage from the 150-session average (`pc_stage`).
  - **Style** (`pc_style`):
    - MEAN-REVERTER: day-to-day AR(1) ≤ −0.05 with t ≤ −2, or VR(5) ≤ 0.85;
    - TRENDER: the mirror image;
    - otherwise RANDOM WALKER.
  - The 52-week range.
- **KPIs**: RS rating, 12-1 month, day-to-day AR(1) with its t, snap-back half-life, VR(5) / Hurst, today's stretch z.
- **Savant percentile bars** (`savant_bars`, the Scorecard's look) against the whole list (`pc_universe`,
  `pc_percentiles`):
  - Momentum: RS rating (IBD formula), 12-1, 3 months vs SPY, off the 52-week high.
  - Mean reversion: today's reversal alphas (the MRV category, #4 / #24 / #30; high = oversold), day-to-day
    reversal, snap-back speed, weekly reversion, choppiness.
  - Volatility: ADR, beta.
  - Volume: dollar volume, up/down volume.
  - In the mean-reversion rows a high percentile means "reverts more than most names".

## The persistence block (pairs with the mean-reversion alphas)
- `pc_ar1`: OLS of x_t on x_(t−1) with a Newey-West (Bartlett, 5 lags) error. On daily returns over the last 252
  sessions: phi < 0 = reversal.
- Stretch z = (close − 20-day mean) / 20-day sd (`pc_stretch`). Its AR(1) gives the half-life −ln2 / ln phi
  (`pc_half_life`). Part of that is mechanical, so read it against other names.
- `pc_vr`: Lo-MacKinlay variance ratio (overlapping q-sums, robust z*). VR(5) < 1 = weekly reversion.
- `pc_hurst`: the slope of log std(p_(t+l) − p_t) on log l, l = 2..20. Neil's regime study found ~0.59–0.61 at the
  market level, for reference.
- `pc_cond_fwd`: after the name's own first closes at z ≤ −2 or ≥ +2 (5-session cooldown), the next 1, 5 and 10
  sessions against any day's, with a t on the difference and the share that went up. When today is stretched, a
  sentence quotes the matching 5-session record.
- A rolling 126-session AR(1) chart with ±2 standard-error dashes.

## The back and the splits
- **Season lines** (`pc_seasons`): one per calendar year plus a career line:
  - return (from the prior year's last close) and the return against SPY;
  - best and worst day, worst drawdown, volatility;
  - that season's AR(1), its t and Hurst;
  - days over the 50-day, up days.
- **Splits** (`pc_splits`, last ~3 years):
  - up and down capture against SPY, and the correlation;
  - weekday and month-of-year averages;
  - the 3%+ gap-up day and the day after.
- **Ledger record** (local only, when a ledger is built): per setup on this name, trades, average R, batting average
  (win rate), slugging (average winning R) and best R. Hidden in cloud mode.
- **Scouting notes**: the AVWAP state and setup, and the leveraged fund, if there is one.
- **Any ticker**: the text box fetches a name that isn't on the list and ranks it against the list.

## Tests
- `test_pc.py`, 28 checks:
  - AR(1) recovers −0.3 on simulated data; white noise gives |t| < 2.5; Newey-West ≈ OLS errors on independent data;
  - half-life by hand and on a simulated OU;
  - VR(5) matches 1 + 2Σ(1 − k/q)φ^k for φ = ±0.3, with a z of the right sign;
  - Hurst ≈ 0.5 on a random walk, < 0.3 when reverting, > 0.55 when trending;
  - planted dips are the stretch events, with the forward return checked by hand;
  - stage and style labels;
  - the list-wide AR(1), stretch AR(1) and Hurst equal the one-name ones;
  - RS rating and percentile directions;
  - season return and drawdown by hand; career line; up capture by hand.
- `apptest_pc.py`:
  - the header, KPIs, stretch table, season lines and splits;
  - another stock;
  - an outside ticker (QQQ);
  - cloud mode without the ledger section.
