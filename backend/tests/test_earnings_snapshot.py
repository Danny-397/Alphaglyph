"""
Unit tests for the earnings snapshot fallback (earnings.py).

Yahoo refuses the live earnings-dates call from datacenter IPs, so production
depends on earnings_snapshot.json. These tests pin the fallback's contract:
live data wins when present, the snapshot fills in when it isn't, callers can
tell which they got, and a missing snapshot degrades instead of raising.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import pytest

import earnings


SNAP = {
    'captured_at': '2026-10-25T17:30Z',
    'tickers': {
        'TEST': [
            {'date': '2099-01-30', 'eps_est': 1.5, 'eps_actual': None, 'surprise_pct': None},
            {'date': '2026-07-30', 'eps_est': 1.0, 'eps_actual': 1.1, 'surprise_pct': 10.0},
            {'date': '2026-04-30', 'eps_est': 0.9, 'eps_actual': 0.9, 'surprise_pct': 0.0},
        ],
    },
}


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    path = tmp_path / 'earnings_snapshot.json'
    path.write_text(json.dumps(SNAP), encoding='utf-8')
    monkeypatch.setattr(earnings, 'SNAPSHOT_PATH', str(path))
    monkeypatch.setattr(earnings, '_SNAPSHOT', None)
    monkeypatch.setattr(earnings, '_CACHE', {})
    return path


def test_live_data_wins_over_the_snapshot(snapshot, monkeypatch):
    live = pd.DataFrame({'eps_est': [2.0], 'eps_actual': [2.2], 'surprise_pct': [10.0]},
                        index=pd.to_datetime(['2026-10-01']))
    monkeypatch.setattr(earnings, '_fetch_live_frame', lambda t: live)
    frame = earnings._fetch_earnings_frame('TEST')
    assert frame is live
    assert 'snapshot_date' not in frame.attrs


def test_snapshot_fills_in_when_live_is_blocked(snapshot, monkeypatch):
    monkeypatch.setattr(earnings, '_fetch_live_frame', lambda t: None)
    frame = earnings._fetch_earnings_frame('TEST')
    assert list(frame.columns) == ['eps_est', 'eps_actual', 'surprise_pct']
    assert frame.index.is_monotonic_decreasing                  # newest first, like live
    assert frame['eps_actual'].isna().iloc[0]                   # the future report
    assert frame['surprise_pct'].iloc[1] == pytest.approx(10.0)
    assert frame.attrs['snapshot_date'] == '2026-10-25'


def test_signal_from_snapshot_says_so(snapshot, monkeypatch):
    monkeypatch.setattr(earnings, '_fetch_live_frame', lambda t: None)
    sig = earnings.earnings_signal('TEST')
    assert sig['available'] is True
    assert any('saved snapshot (2026-10-25)' in f for f in sig['factors'])


def test_ticker_missing_from_both_degrades(snapshot, monkeypatch):
    monkeypatch.setattr(earnings, '_fetch_live_frame', lambda t: None)
    assert earnings._fetch_earnings_frame('NOPE') is None
    assert earnings.earnings_signal('NOPE')['available'] is False


def test_unreadable_snapshot_degrades(tmp_path, monkeypatch):
    bad = tmp_path / 'earnings_snapshot.json'
    bad.write_text('{not json', encoding='utf-8')
    monkeypatch.setattr(earnings, 'SNAPSHOT_PATH', str(bad))
    monkeypatch.setattr(earnings, '_SNAPSHOT', None)
    monkeypatch.setattr(earnings, '_fetch_live_frame', lambda t: None)
    assert earnings._fetch_earnings_frame('TEST') is None


def test_committed_snapshot_covers_the_pead_universe():
    """The shipped file must cover every name the PEAD study pools, or the study
    silently shrinks in production."""
    import pead
    with open(os.path.join(os.path.dirname(earnings.__file__), 'earnings_snapshot.json'),
              encoding='utf-8') as fh:
        shipped = json.load(fh)['tickers']
    assert set(pead.DEFAULT_UNIVERSE) <= set(shipped)


# ── The refresh script ────────────────────────────────────────────────────────

def _frame(*rows):
    """Live-shaped frame from (date, eps_est, eps_actual) rows."""
    return pd.DataFrame({'eps_est': [r[1] for r in rows], 'eps_actual': [r[2] for r in rows],
                         'surprise_pct': [None if r[2] is None else 10.0 for r in rows]},
                        index=pd.to_datetime([r[0] for r in rows])).astype(float)


GOOD = _frame(('2099-01-30', 1.5, None), ('2026-10-30', 1.2, 1.3), ('2026-07-30', 1.0, 1.1), ('2026-04-30', 0.9, 0.9))


def _refresh(monkeypatch, answers):
    """Run the script with `answers` (ticker -> frame, None or an exception) in place of Yahoo."""
    import refresh_earnings_snapshot as ref

    def live(ticker):
        a = answers[ticker]
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(ref, 'UNIVERSE', sorted(answers))
    monkeypatch.setattr(earnings, '_fetch_live_frame', live)
    return ref.main([])


def test_refresh_saves_a_new_report(snapshot, monkeypatch):
    assert _refresh(monkeypatch, {'TEST': GOOD}) == 0
    saved = json.loads(snapshot.read_text(encoding='utf-8'))
    assert [r['date'] for r in saved['tickers']['TEST']] == ['2099-01-30', '2026-10-30', '2026-07-30', '2026-04-30']
    assert saved['captured_at'] != SNAP['captured_at']


@pytest.mark.parametrize('answer', [
    None,                                                                        # refused
    _frame(('2099-01-30', 1.5, None)),                                           # nothing reported
    _frame(('2025-04-29', 1.0, 1.1), ('2025-01-29', 0.9, 1.0), ('2024-10-29', 0.9, 1.0)),   # older than what is saved
    _frame(('2026-07-30', 1.0, 1.1)),                                            # most of the history missing
    _frame(('2099-01-30', 1.5, 1.6), ('2026-07-30', 1.0, 1.1)),                  # "reported" in the future
    ValueError('Yahoo changed its page'),
])
def test_a_worse_answer_never_replaces_the_saved_rows(snapshot, monkeypatch, answer):
    before = snapshot.read_text(encoding='utf-8')
    assert _refresh(monkeypatch, {'TEST': answer}) == 1
    assert snapshot.read_text(encoding='utf-8') == before


def test_one_bad_ticker_does_not_block_the_others(snapshot, monkeypatch):
    assert _refresh(monkeypatch, {'AAA': ValueError('boom'), 'TEST': None, 'ZZZ': GOOD}) == 0
    saved = json.loads(snapshot.read_text(encoding='utf-8'))['tickers']
    assert saved['TEST'] == SNAP['tickers']['TEST']
    assert len(saved['ZZZ']) == 4 and 'AAA' not in saved


def test_a_moved_estimate_alone_is_not_a_change(snapshot, monkeypatch):
    """Estimates for coming reports move daily; writing them would redeploy the server for nothing."""
    before = snapshot.read_text(encoding='utf-8')
    same = pd.DataFrame({'eps_est': [1.7, 1.0, 0.9], 'eps_actual': [None, 1.1, 0.9], 'surprise_pct': [None, 10.0, 0.0]},
                        index=pd.to_datetime(['2099-01-30', '2026-07-30', '2026-04-30'])).astype(float)
    assert _refresh(monkeypatch, {'TEST': same}) == 0
    assert snapshot.read_text(encoding='utf-8') == before
