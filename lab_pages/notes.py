"""Notes tab of the Alpha & Options Lab.

The page code and the helpers only this tab uses. The engines, data loading and shared helpers stay in
alpha_options_lab.py, which imports this module from main()."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from alpha_options_lab import (
    kpi_html, kpi_row, note, sec,
)


def render_notes(src_counts: Dict[str, int], bench_src: Dict[str, str], misses: List[str]) -> None:
    sec("Data")
    note("Massive daily aggregates are split-adjusted, not dividend-adjusted; the Yahoo fallback here uses the same "
         "split-only fields so mixed sources stay consistent. Bond-ETF baskets therefore exclude distributions.")
    kpi_row([kpi_html("Universe bars", ", ".join(f"{k} {v}" for k, v in src_counts.items()) or "none", "per source"),
             kpi_html("Benchmarks", ", ".join(f"{k} {v}" for k, v in pd.Series(bench_src).value_counts().items()),
                      "per source"),
             kpi_html("Misses", len(misses), ", ".join(misses[:12]) + (" ..." if len(misses) > 12 else ""))])
    sec("Layout")
    note("Brief is the morning page (today's brief, setups, the pre-market scanner). Market holds the context pages "
         "(Climate, Narratives, Narrative charts, Intermarket, Mandelbrot, Price action, Breadth, Vol & sentiment, CMT). "
         "Stocks holds share analysis and stock-trade sizing (Screener, Player card, RS 8-week, VWAP, Leveraged, RS, Group "
         "and IPO leaders, Alphas, Breakout model, 30-min pivots, Name stack, Filings & flows, Kelly: stock trades); the "
         "Screener's MACD expander adds six MACD setups, a plan per name, an event study and a guide. Options holds chain "
         "work and spread sizing (Vol desk, VRP desk, Bull and Bear spreads, Market odds, Strategy lab, Dealer positioning, "
         "Debit screen, Strike / hit, Flow tape, Kelly: spreads). Grader picks the option "
         "structure the regime calls for (War Room posture x VIX level and term structure), grades one trade (edge, entry, price, "
         "odds), sizes it and writes the entry/hold/exit plan; its log is data/grader_log.csv. Thesis "
         "drafts a card per trade (edge, variant perception, base rates, probability, kill criteria) and scores it later. Kelly rules "
         "and optional outside data are in the sidebar.")
    sec("Data used by the CMT and CFA layer")
    note("Massive Stocks Starter: grouped daily bars (breadth), short interest, short volume, ticker overview, Form 4, "
         "8-K disclosures, news sentiment. Massive Options Starter: chain snapshots for SPY/QQQ/IWM vol, skew, put/call and "
         "earnings-style event detection. Optional and free: FRED (macro) and the SEC XBRL frames API (F-score, gross "
         "profitability), since financial statements are a paid Massive expansion. Disk caches live in data/grouped, "
         "data/cache and data/vol_history.csv.")
    sec("What changed versus the eight scripts")
    note("One data fetch feeds every tab. Alphas carry the v2 fixes (share ADV for #7/#43, NaN-safe conditions, "
         "price-neutral terms, min group size with theme fallback, daily re-ranked composite). Calibration adds warm-up "
         "control, next-open entry, up-before-down, sigma-scaled MFE and same-day excess. The debit screen fixes the "
         "open-interest quality tier, flags stale pricing and adds a realized-vol value. The flow tape keeps unsigned "
         "premium out of the regime and saves OI for every contract. Strike/hit uses log drift correctly and shows "
         "intervals. The climate strip's HMM runs only over the window the lab displays, and SPY term structure uses "
         "the strike nearest spot across all chain pages.")
    sec("Kelly sizing")
    note("Scenarios are the name's own historical h-session paths rescaled to today's vol (filtered historical "
         "simulation), drift removed, then the composite bucket's calibrated excess return added back. Kelly maximizes "
         "expected log growth over those paths; a block Bayesian bootstrap plus draws of the signal drift give the "
         "Baker-McHale shrink factor; the optional drawdown constraint is Busseti-Ryu-Boyd. Then your multiplier, the "
         "regime haircut, the per-trade loss cap and the sleeve cap apply, in that order. With no calibrated edge, the "
         "correct Kelly answer is usually zero.")
    sec("Not fixed here")
    note("Category signs (e.g. #101 vs #53) still need out-of-sample IC estimates. Regime labels are not yet "
         "validated against forward outcomes. The universe is today's list, so any backtest here is survivorship-biased.")
