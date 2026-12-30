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

TODAY = '2026-12-30'
DATES = ['2099-01-30', '2026-10-30', '2026-07-30', '2026-04-30', '2026-01-30', '2025-10-30', '2025-07-30']


def _rows(dates=DATES, **changes):
    """Saved-file rows, the first still to come; changes={date: {column: value}} with '_' for '-'."""
    rows = [{'date': d, 'eps_est': 1.0, 'eps_actual': 1.1 if i else None, 'surprise_pct': 10.0 if i else None}
            for i, d in enumerate(dates)]
    for r in rows:
        r.update(changes.get('d' + r['date'].replace('-', '_'), {}))
    return rows


def _live(rows):
    """The same rows as earnings._fetch_live_frame returns them."""
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df.pop('date')) + pd.Timedelta(hours=16)
    return df.astype(float)


@pytest.fixture
def refresh(tmp_path, monkeypatch):
    """refresh(saved, answers, captured) -> (exit code, file before, file after, frame reader)."""
    import refresh_earnings_snapshot as ref
    path = tmp_path / 'earnings_snapshot.json'
    monkeypatch.setattr(earnings, 'SNAPSHOT_PATH', str(path))
    monkeypatch.setattr(earnings, '_SNAPSHOT', None)
    monkeypatch.setattr(ref, '_today', lambda: TODAY)

    def run(saved, answers, captured='2026-12-20', args=()):
        before = {'captured_at': captured + 'T00:00Z', 'tickers': saved}
        path.write_text(json.dumps(before), encoding='utf-8')

        def live(ticker):
            a = answers.get(ticker)
            if isinstance(a, Exception):
                raise a
            return None if a is None else _live(a)
        monkeypatch.setattr(ref, 'UNIVERSE', sorted(set(saved) | set(answers)))
        monkeypatch.setattr(earnings, '_fetch_live_frame', live)
        code = ref.main(list(args))
        return code, before, json.loads(path.read_text(encoding='utf-8'))
    return run


def test_refresh_saves_a_new_report(refresh):
    code, _, after = refresh({'AAA': _rows(DATES[:1] + DATES[2:])}, {'AAA': _rows()})
    assert code == 0
    assert after['tickers']['AAA'] == _rows()
    assert after['captured'] == {'AAA': TODAY}


HOLE = [d for d in DATES if d not in ('2026-01-30', '2025-10-30')]
NO_SURPRISE = [{**r, 'surprise_pct': None} for r in _rows()]


@pytest.mark.parametrize('answer', [
    None,                                                            # refused
    ValueError('Yahoo changed its page'),
    _rows(DATES[:1]),                                                # nothing reported
    _rows(['2099-01-30', '2025-04-29', '2025-01-29', '2024-10-29']),  # 0.2.54's answer: older than what is saved
    _rows(['2099-01-30'] + DATES[2:]),                               # newest report gone
    _rows(DATES[:3]),                                                # most of the history gone
    _rows(HOLE),                                                     # reports missing from the middle
    [r for r in _rows() if r['date'] != '2026-04-30'],               # one missing: year-over-year would be wrong
    NO_SURPRISE,                                                     # surprises gone
    [{**r, 'eps_est': None} for r in NO_SURPRISE],                   # surprises and estimates gone
    _rows(d2026_07_30={'eps_est': None}),                            # one saved value gone
    _rows(d2099_01_30={'eps_actual': 1.0}),                          # "reported" in the future
])
def test_a_worse_answer_never_replaces_the_saved_rows(refresh, answer):
    code, before, after = refresh({'AAA': _rows()}, {'AAA': answer})
    assert code == 1 and after == before


def test_a_small_date_shift_and_a_rolled_off_quarter_are_fine(refresh):
    new = _rows(['2099-01-30', '2026-10-30', '2026-07-28', '2026-04-30', '2026-01-30', '2025-10-30'])
    code, _, after = refresh({'AAA': _rows()}, {'AAA': new})
    assert code == 0 and after['tickers']['AAA'] == new


@pytest.mark.parametrize('answer', [
    _rows(['2099-01-30', '2025-04-29', '2025-01-29', '2024-10-29']),   # ancient
    [{**r, 'surprise_pct': None, 'eps_est': None} for r in _rows()],   # would read as "in line with estimates"
])
def test_a_ticker_with_no_saved_rows_needs_a_current_answer(refresh, answer):
    code, before, after = refresh({'AAA': _rows()}, {'AAA': _rows(), 'NEW': answer})
    assert code == 0 and after == before


def test_each_ticker_shows_the_day_its_own_rows_were_confirmed(refresh, monkeypatch):
    """15 of 16 refused and one changed: the refused ones must not take the new date."""
    code, before, after = refresh({'JPM': _rows(), 'NVDA': _rows(DATES[:1] + DATES[2:])},
                                  {'JPM': None, 'NVDA': _rows(), 'BAD': ValueError('boom')})
    assert code == 0
    assert after['tickers']['JPM'] == before['tickers']['JPM'] and 'BAD' not in after['tickers']
    assert after['captured'] == {'JPM': '2026-12-20', 'NVDA': TODAY}
    monkeypatch.setattr(earnings, '_fetch_live_frame', lambda t: None)
    monkeypatch.setattr(earnings, '_CACHE', {})
    assert earnings._fetch_earnings_frame('JPM').attrs['snapshot_date'] == '2026-12-20'
    assert any('saved snapshot (2026-12-20)' in f for f in earnings.earnings_signal('JPM')['factors'])
    assert any(f'saved snapshot ({TODAY})' in f for f in earnings.earnings_signal('NVDA')['factors'])


def test_an_unchanged_answer_only_renews_the_date_every_four_weeks(refresh):
    moved = _rows(d2099_01_30={'eps_est': 1.7})             # the estimate for a coming report moves daily
    code, before, after = refresh({'AAA': _rows()}, {'AAA': moved}, captured='2026-12-03')     # 27 days
    assert code == 0 and after == before
    code, before, after = refresh({'AAA': _rows()}, {'AAA': moved}, captured='2026-12-02')     # 28 days
    assert code == 0 and after['captured'] == {'AAA': TODAY}


@pytest.mark.parametrize('rows, captured, code', [
    (_rows(), '2026-12-20', 0),
    (_rows(['2026-12-21'] + DATES[1:]), '2026-12-20', 0),   # due 9 days ago: give Yahoo time
    (_rows(['2026-12-19'] + DATES[1:]), '2026-12-20', 1),   # due 11 days ago and still not in the data
    (_rows(['2026-11-05'] + DATES[1:]), '2026-12-20', 0),   # came out six days before its scheduled date
    (_rows()[1:], '2026-12-20', 0),                          # no next date published yet
    (_rows(), '2026-11-15', 0),                              # 45 days
    (_rows(), '2026-11-14', 1),                              # 46 days without one confirmed answer
])
def test_check_reports_overdue_data(refresh, rows, captured, code):
    assert refresh({'AAA': rows}, {}, captured, ['--check'])[0] == code


def test_check_finds_one_overdue_ticker_among_good_ones(refresh, capsys):
    late = _rows(['2026-12-15'] + DATES[1:])
    assert refresh({'AAA': _rows(), 'JPM': late}, {}, args=['--check'])[0] == 1
    out = capsys.readouterr().out
    assert 'JPM: a report was due 2026-12-15' in out and 'AAA' not in out


def test_pead_note_gives_the_range_of_snapshot_dates(monkeypatch):
    import numpy as np
    import pead
    idx = pd.bdate_range('2023-01-02', periods=900)
    rng = np.random.default_rng(0)
    monkeypatch.setattr(pead.feat, 'fetch_ohlcv', lambda *a, **k: pd.DataFrame(
        {'Close': 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 900)))}, index=idx))
    monkeypatch.setattr(pead, '_CACHE', {})
    saved = {'AAA': '2026-12-02', 'BBB': '2026-12-30', 'CCC': '2026-12-20'}

    def frame(ticker):
        n = 24
        df = pd.DataFrame({'eps_est': 1.0, 'eps_actual': 1.1, 'surprise_pct': rng.normal(0, 5, n)},
                          index=idx[100:100 + n * 30:30])
        df.attrs['snapshot_date'] = saved[ticker]
        return df
    monkeypatch.setattr(pead.earn, '_fetch_earnings_frame', frame)
    note = pead.compute_pead(['AAA', 'BBB', 'CCC'])['note']
    assert 'saved snapshot (2026-12-02 to 2026-12-30)' in note
