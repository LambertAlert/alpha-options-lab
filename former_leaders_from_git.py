#!/usr/bin/env python3
"""former_leaders_from_git.py: build data/former_leaders.csv from a repo's history of watchlist files.

Every past version of the given files (e.g. watchlist_input.csv, Tickers.csv in the War Room repo) is read with
`git show <commit>:<file>`. A ticker that was on any earlier version but isn't on the current one is a former leader.
The lab adds them to your list's universe, so names that dropped off your screens are still in the bear scans
(Options > Bear spreads, the former-leader short setups).

Usage:
    python former_leaders_from_git.py --repo ../pivot-scanner --files watchlist_input.csv Tickers.csv
    python former_leaders_from_git.py --repo ../pivot-scanner --files watchlist_input.csv --out data/former_leaders.csv

Output columns: ticker, first_seen, last_seen (commit dates, YYYY-MM-DD), versions (how many versions it was on),
most recently dropped first. Written atomically (.tmp then os.replace).
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

SYMBOL_COLS = ("symbol", "ticker", "tickers", "sym")
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def file_versions(repo: Path, path: str) -> List[Tuple[str, str]]:
    """(commit, YYYY-MM-DD commit date) for every commit that touched the file, oldest first."""
    out = git(repo, "log", "--follow", "--format=%H %cs", "--", path)
    rows = [ln.split() for ln in out.splitlines() if ln.strip()]
    return [(h, d) for h, d in reversed(rows)]


def symbols(text: str) -> Set[str]:
    """Tickers from a CSV: the Symbol / Ticker column if there is one, else the first column."""
    text = text.lstrip("﻿")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return set()
    head = [h.strip().lower() for h in rows[0]]
    col = next((head.index(c) for c in SYMBOL_COLS if c in head), None)
    body = rows[1:] if col is not None else rows
    col = 0 if col is None else col
    out = set()
    for r in body:
        if len(r) > col:
            t = r[col].strip().upper().lstrip("$")
            if TICKER_RE.match(t):
                out.add(t)
    return out


def former_leaders(repo: Path, files: List[str]) -> List[Dict[str, object]]:
    seen: Dict[str, Dict[str, object]] = {}
    current: Set[str] = set()
    for path in files:
        vers = file_versions(repo, path)
        if not vers:
            continue
        for h, d in vers:
            try:
                txt = git(repo, "show", f"{h}:{path}")
            except RuntimeError:                       # deleted in that commit
                continue
            for t in symbols(txt):
                rec = seen.setdefault(t, {"ticker": t, "first_seen": d, "last_seen": d, "versions": 0})
                rec["first_seen"] = min(str(rec["first_seen"]), d)
                rec["last_seen"] = max(str(rec["last_seen"]), d)
                rec["versions"] = int(rec["versions"]) + 1
        try:
            current |= symbols(git(repo, "show", f"HEAD:{path}"))
        except RuntimeError:
            pass
    gone = [r for t, r in seen.items() if t not in current]
    return sorted(gone, key=lambda r: (str(r["last_seen"]), str(r["ticker"])), reverse=True)


def write_atomic(rows: List[Dict[str, object]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ticker", "first_seen", "last_seen", "versions"])
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True, help="the git repo holding the watchlist files")
    ap.add_argument("--files", nargs="+", default=["watchlist_input.csv"], help="watchlist files, paths inside the repo")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "former_leaders.csv"))
    a = ap.parse_args(argv)
    rows = former_leaders(Path(a.repo), a.files)
    write_atomic(rows, Path(a.out))
    print(f"{len(rows)} former leaders written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
