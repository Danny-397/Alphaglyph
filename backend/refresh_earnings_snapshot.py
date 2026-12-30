"""
Refresh earnings_snapshot.json, the fallback earnings.py serves when Yahoo
refuses the live earnings-dates call.

    python refresh_earnings_snapshot.py            # default universe
    python refresh_earnings_snapshot.py AAPL KO    # add or refresh specific names
    python refresh_earnings_snapshot.py --check    # exit 1 if the saved data is overdue

The "Options model vs real quotes" workflow runs it: Yahoo refused GitHub's
runners under yfinance 0.2.54 but answers them since 1.8.0. It also works by
hand from a home connection.

A ticker keeps its previous rows when the call fails or the answer is worse
than what is saved (see worse()), so a blocked or stale run can never damage
the snapshot. The script exits non-zero if no ticker at all refreshed.

"captured" holds one date per ticker: the last day Yahoo's answer is known to
have matched the saved rows. An unchanged answer alone does not rewrite the file
until that date is CONFIRM_DAYS old, so it can lag the real last check by that
long but never claims more than was checked. A date older than STALE_DAYS
therefore means the refresh keeps failing, which --check reports.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime, timezone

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


CONFIRM_DAYS = 28       # rewrite an unchanged ticker's date at most this often
STALE_DAYS = 45         # no confirmation for this long: the refresh keeps failing
OVERDUE_DAYS = 10       # a scheduled report this long past should be in the data
MAX_REPORT_AGE = 200    # companies report quarterly; an older newest report is a stale answer
SHIFT_DAYS = 10         # Yahoo sometimes moves a past report's date a little


def _days(a: str, b: str) -> int:
    """Days from a to b."""
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def _today() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%d')


def worse(old: list[dict], new: list[dict], today: str) -> str | None:
    """Why `new` must not replace `old`, or None when it may."""
    was, now = ([r for r in rows if r['eps_actual'] is not None] for rows in (old, new))
    if not now:
        return 'no reported earnings'
    newest = max(now, key=lambda r: r['date'])
    if newest['date'] > today:
        return f'a report dated in the future ({newest["date"]})'
    if _days(newest['date'], today) > MAX_REPORT_AGE:         # yfinance 0.2.54 answered with data 19 months old
        return f'newest report is from {newest["date"]}'
    if newest['surprise_pct'] is None and newest['eps_est'] is None:
        return f'no estimate or surprise for the newest report ({newest["date"]})'
    if was and newest['date'] < max(_reported(old)):
        return f'newest report went back from {max(_reported(old))} to {newest["date"]}'
    if len(now) < 0.8 * len(was):                             # the 25 rows roll forward; a big drop is a partial answer
        return f'only {len(now)} reports, {len(was)} saved'
    for r in was:
        if r['date'] < min(_reported(new)):
            continue                                          # rolled off the end
        same = min(now, key=lambda n: abs(_days(r['date'], n['date'])))
        if abs(_days(r['date'], same['date'])) > SHIFT_DAYS:
            return f'the {r["date"]} report is missing'
        for col in ('eps_est', 'surprise_pct'):
            if r[col] is not None and same[col] is None:
                return f'{col} is missing for the {r["date"]} report'
    return None


def overdue(snap: dict, today: str) -> list[str]:
    """What is too old in the saved file, one line per ticker; empty when all is well."""
    out = []
    for t, rows in (snap.get('tickers') or {}).items():
        seen = earn.captured_on(snap, t)
        passed = [r['date'] for r in rows if r['eps_actual'] is None and _days(r['date'], today) > OVERDUE_DAYS]
        reported = max(_reported(rows), default='0001-01-01')
        # A report can come out weeks from its scheduled day, but the one before it is a quarter back.
        if passed and _days(reported, max(passed)) > 30:
            out.append(f'{t}: a report was due {max(passed)}, the newest saved one is from {reported}')
        elif not seen or _days(seen, today) > STALE_DAYS:
            out.append(f'{t}: not confirmed since {seen or "ever"}')
    return out


def _facts(rows: list[dict]) -> list[dict]:
    """The rows without the analysts' estimate for reports still to come: it moves daily and nothing reads it."""
    return [r if r['eps_actual'] is not None else {**r, 'eps_est': None} for r in rows]


def main(args: list[str]) -> int:
    try:
        with open(earn.SNAPSHOT_PATH, encoding='utf-8') as fh:
            snap = json.load(fh)
    except (OSError, ValueError):
        snap = {}
    tickers = dict(snap.get('tickers') or {})
    today = _today()

    if '--check' in args:
        late = overdue(snap, today) if tickers else ['the snapshot is missing or unreadable']
        print('\n'.join(late) or f'All {len(tickers)} tickers are current.')
        return 1 if late else 0

    captured = {t: earn.captured_on(snap, t) for t in tickers}
    refreshed, changed, failed, unconfirmed = [], [], [], []
    for t in sorted(set(UNIVERSE) | set(tickers) | {s.upper() for s in args}):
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
            changed.append(t)
        elif not captured.get(t) or _days(captured[t], today) >= CONFIRM_DAYS:
            unconfirmed.append(t)
        tickers[t], captured[t] = rows, today

    if not refreshed:
        print(f'No ticker refreshed (failed: {", ".join(failed)}); snapshot left unchanged.')
        return 1
    if not changed and not unconfirmed:
        # Skip the write so an unchanged refresh doesn't produce a commit (and a redeploy).
        print(f'Refreshed {len(refreshed)}, no earnings data changed; snapshot left as is.')
        return 0

    out = {
        'captured_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
        'captured': dict(sorted(captured.items())),
        'source': 'yfinance get_earnings_dates(limit=16)',
        'tickers': dict(sorted(tickers.items())),
    }
    tmp = earn.SNAPSHOT_PATH + '.tmp'            # then swap: the workflow can stop this script at any moment
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
        fh.write('\n')
    os.replace(tmp, earn.SNAPSHOT_PATH)
    print(f'Refreshed {len(refreshed)}; changed: {", ".join(changed) or "none, dates confirmed"}')
    if failed:
        print(f'Kept previous rows for {len(failed)}: {", ".join(failed)}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
