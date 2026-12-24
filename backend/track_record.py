"""
Grading rules for a forward track record, shared by the live ledger (ledger.py)
and the committed daily record (tools/forward_ledger.py).

Pure functions with no database or network access, so both records grade a
call the same way and the rules can be tested on fixed numbers:

  - a call made on day d with horizon h matures on d + h trading days
    (weekends and NYSE holidays skipped);
  - it is graded against the first close on or after that day;
  - BULLISH is right when the price rose, BEARISH when it fell; NEUTRAL calls
    are recorded but never scored;
  - the summary scores only directional calls, and compares the probabilities
    with the base rate (Brier skill), so "always say up in a rising market"
    earns no credit.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd


def market_holidays(year: int) -> set[date]:
    """NYSE full-day closures in `year`, by the exchange's rules (a Saturday holiday
    closes the Friday before, a Sunday one the Monday after; New Year's Day on a
    Saturday closes nothing). One-off closures are not modelled. Same rules as
    Tradeski's options capture, so both projects agree on the calendar."""
    def nth(month, weekday, n):           # n-th given weekday of a month (n=-1: the last)
        if n > 0:
            d = date(year, month, 1)
            return d + timedelta(days=(weekday - d.weekday()) % 7 + 7 * (n - 1))
        d = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
        return d - timedelta(days=(d.weekday() - weekday) % 7)

    def observed(d):
        return d - timedelta(days=1) if d.weekday() == 5 else d + timedelta(days=1) if d.weekday() == 6 else d

    # Easter Sunday (anonymous Gregorian algorithm), for Good Friday.
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    k = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * k) // 451
    easter = date(year, (h + k - 7 * m + 114) // 31, (h + k - 7 * m + 114) % 31 + 1)
    days = {nth(1, 0, 3), nth(2, 0, 3), easter - timedelta(days=2), nth(5, 0, -1),
            observed(date(year, 7, 4)), nth(9, 0, 1), nth(11, 3, 4), observed(date(year, 12, 25))}
    if year >= 2022:
        days.add(observed(date(year, 6, 19)))
    if date(year, 1, 1).weekday() != 5:
        days.add(observed(date(year, 1, 1)))
    return days


def is_market_day(day: date) -> bool:
    """A weekday the NYSE is open (by rule; see market_holidays)."""
    return day.weekday() < 5 and day not in market_holidays(day.year)


def due_date(created: date, horizon: int) -> pd.Timestamp:
    """The trading day the call matures on: created + `horizon` trading days,
    skipping weekends and NYSE holidays."""
    day = pd.Timestamp(created).date()
    left = max(1, int(horizon))
    while left:
        day += timedelta(days=1)
        if is_market_day(day):
            left -= 1
    return pd.Timestamp(day)


def grade(entry: float, close: float, direction: str) -> dict:
    """Outcome of one call: realized move, whether it rose, and whether the call was right."""
    realized = (close - entry) / entry * 100.0 if entry else 0.0
    up = 1 if realized > 0 else 0
    if direction == 'BULLISH':
        correct = up
    elif direction == 'BEARISH':
        correct = 1 - up
    else:
        correct = None
    return {'realized_pct': round(realized, 4), 'realized_up': up, 'correct': correct}


def summary(graded: list[dict]) -> dict:
    """Track-record stats over the graded, directional (non-neutral) calls."""
    scored = [g for g in graded if g.get('correct') is not None]
    if not scored:
        return {'n_graded': len(graded), 'n_scored': 0, 'hit_rate': None, 'brier': None,
                'brier_skill': None, 'avg_realized_pct': None,
                'avg_when_bullish': None, 'avg_when_bearish': None}

    correct = np.array([g['correct'] for g in scored], dtype=float)
    p_up = np.array([g['p_up'] for g in scored], dtype=float)
    up = np.array([g['realized_up'] for g in scored], dtype=float)
    realized = np.array([g['realized_pct'] for g in scored], dtype=float)

    base = float(up.mean())                                    # unconditional up-rate
    brier = float(np.mean((p_up - up) ** 2))
    brier_base = float(np.mean((base - up) ** 2))
    bss = (1.0 - brier / brier_base) if brier_base > 1e-9 else None

    bull = realized[[g['direction'] == 'BULLISH' for g in scored]]
    bear = realized[[g['direction'] == 'BEARISH' for g in scored]]

    return {
        'n_graded':         len(graded),
        'n_scored':         len(scored),
        'hit_rate':         round(float(correct.mean()) * 100, 1),
        'base_up_rate':     round(base * 100, 1),
        'brier':            round(brier, 4),
        'brier_skill':      round(bss, 4) if bss is not None else None,
        'avg_realized_pct': round(float(realized.mean()), 3),
        'avg_when_bullish': round(float(bull.mean()), 3) if bull.size else None,
        'avg_when_bearish': round(float(bear.mean()), 3) if bear.size else None,
    }
