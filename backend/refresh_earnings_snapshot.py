"""
Refresh earnings_snapshot.json, the fallback earnings.py serves when Yahoo
refuses the live earnings-dates call.

    python refresh_earnings_snapshot.py            # default universe
    python refresh_earnings_snapshot.py AAPL KO    # add or refresh specific names

The "Options model vs real quotes" workflow runs it: Yahoo refused GitHub's
runners under yfinance 0.2.54 but answers them since 1.8.0. It also works by
hand from a home connection.

A ticker keeps its previous rows when the call fails or the answer is worse
than what is saved (see worse()), so a blocked or stale run can never damage
the snapshot. The script exits non-zero if no ticker at all refreshed.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import pandas as pd

import earnings as earn
import pead

# Everything the PEAD study pools, plus the Predictor's quick-pick names.
UNIVERSE = sorted(set(pead.DEFAULT_UNIVERSE) | {'NVDA', 'AAPL', 'MSFT', 'TSLA', 'AMZN', 'JPM'})


def _rows(frame: pd.DataFrame) -> list[dict]:
    def num(v):
        return None if pd.isna(v) else round(float(v), 4)
    return [{'date': ts.strftime('%Y-%m-%d'),
             'eps_est': num(r['eps_est']),
             'eps_actual': num(r['eps_actual']),
             'surprise_pct': num(r['surprise_pct'])}
            for ts, r in frame.iterrows()]


def _reported(rows: list[dict]) -> list[str]:
    return [r['date'] for r in rows if r['eps_actual'] is not None]


def worse(old: list[dict], new: list[dict], today: str) -> str | None:
    """Why `new` must not replace `old`, or None when it may."""
    was, now = _reported(old), _reported(new)
    if not now:
        return 'no reported earnings'
    if max(now) > today:
        return f'a report dated in the future ({max(now)})'
    if was and max(now) < max(was):              # yfinance 0.2.54 answered with data 19 months old
        return f'newest report went back from {max(was)} to {max(now)}'
    if len(now) < 0.8 * len(was):                # Yahoo's 25 rows shift a little; a big drop is a partial answer
        return f'only {len(now)} reports, {len(was)} saved'
    return None


def _facts(rows: list[dict]) -> list[dict]:
    """The rows without the analysts' estimate for reports still to come: it moves daily and nothing reads it."""
    return [r if r['eps_actual'] is not None else {**r, 'eps_est': None} for r in rows]


def main(extra: list[str]) -> int:
    try:
        with open(earn.SNAPSHOT_PATH, encoding='utf-8') as fh:
            snap = json.load(fh)
    except (OSError, ValueError):
        snap = {}
    tickers = dict(snap.get('tickers') or {})

    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    refreshed, changed, failed = [], [], []
    for t in sorted(set(UNIVERSE) | {s.upper() for s in extra}):
        old = tickers.get(t) or []
        try:
            frame = earn._fetch_live_frame(t)
            rows = [] if frame is None else _rows(frame)
            problem = worse(old, rows, today)
        except Exception as exc:                 # one bad ticker never stops the others
            problem = f'{type(exc).__name__}: {exc}'
        if problem:
            print(f'{t}: kept the saved rows ({problem})')
            failed.append(t)
            continue
        refreshed.append(t)
        if _facts(rows) != _facts(old):
            tickers[t] = rows
            changed.append(t)

    if not refreshed:
        print(f'No ticker refreshed (failed: {", ".join(failed)}); snapshot left unchanged.')
        return 1
    if not changed:
        # Only the timestamp would change; skip the write so an unchanged
        # refresh doesn't produce a commit (and a redeploy).
        print(f'Refreshed {len(refreshed)}, no earnings data changed; snapshot left as is.')
        return 0

    out = {
        'captured_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
        'source': 'yfinance get_earnings_dates(limit=16)',
        'tickers': dict(sorted(tickers.items())),
    }
    with open(earn.SNAPSHOT_PATH, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
        fh.write('\n')
    print(f'Refreshed {len(refreshed)}; changed: {", ".join(changed)}')
    if failed:
        print(f'Kept previous rows for {len(failed)}: {", ".join(failed)}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
