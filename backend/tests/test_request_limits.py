"""The server enforces its own limits instead of trusting the page that calls it."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import app as app_module  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module.limiter, 'enabled', False)
    return app_module.app.test_client()


def test_rate_limit_key_ignores_a_client_written_forwarded_for():
    with app_module.app.test_request_context(headers={
            'X-Forwarded-For': '6.6.6.6', 'CF-Connecting-IP': '1.2.3.4'}):
        assert app_module._client_ip() == '1.2.3.4'
    with app_module.app.test_request_context(headers={'X-Forwarded-For': '6.6.6.6'}):
        assert app_module._client_ip() != '6.6.6.6'


def test_compare_runs_at_most_max_tickers(client, monkeypatch):
    seen = []

    def fake_backtest(strategy, tickers, *args, **kwargs):
        seen.append(len(tickers))
        return {'error': 'stub'}

    monkeypatch.setattr(app_module.backtester, 'run_backtest', fake_backtest)
    r = client.post('/api/compare', json={'tickers': [f'T{i}' for i in range(300)]})
    assert r.status_code == 200
    assert seen and set(seen) == {app_module.MAX_TICKERS}


def test_optimize_clamps_tickers_and_frontier_points(client, monkeypatch):
    seen = {}

    def fake_frontier(tickers, start, end, n_points, shrink=False):
        seen.update(tickers=len(tickers), n_points=n_points)
        return {'ok': True}

    monkeypatch.setattr(app_module.portopt, 'compute_efficient_frontier', fake_frontier)
    r = client.post('/api/portfolio/optimize',
                    json={'tickers': [f'T{i}' for i in range(300)], 'n_points': 10_000_000})
    assert r.status_code == 200
    assert seen == {'tickers': app_module.MAX_TICKERS, 'n_points': 200}


def test_a_field_that_is_not_a_number_is_a_400_naming_it(client):
    for path, body, field in (('/api/backtest', {'tickers': ['SPY'], 'initial_capital': 'lots'}, 'initial_capital'),
                              ('/api/research/datamine', {'n_strategies': 'many'}, 'n_strategies'),
                              ('/api/portfolio/optimize', {'tickers': ['A', 'B'], 'n_points': 'NaN'}, 'n_points')):
        r = client.post(path, json=body)
        assert r.status_code == 400, path
        assert field in r.get_json()['error']


@pytest.mark.parametrize('ticker', ['AAPL/../../x', 'A&b=1', '<IMG SRC=X>', 'A' * 40, 'AAPL\n'])
def test_text_that_is_not_a_ticker_never_reaches_a_data_provider(monkeypatch, ticker):
    def boom(*a, **k):
        raise AssertionError('provider called')
    for source in ('_try_tiingo', '_try_yfinance', '_try_stooq'):
        monkeypatch.setattr(app_module.features, source, boom)
    assert app_module.features._download_sources(ticker, '1mo', '1d', '', '') is None


def test_the_tiingo_token_is_not_logged(monkeypatch, caplog):
    features = app_module.features
    monkeypatch.setenv('TIINGO_API_KEY', 'secret-token')

    def fail(url, **kwargs):
        raise features.requests.ConnectionError('GET /prices?token=secret-token failed')
    monkeypatch.setattr(features.requests, 'get', fail)
    features._try_tiingo('AAPL', '1mo', '', '')
    assert 'Tiingo fetch failed' in caplog.text and 'secret-token' not in caplog.text


def test_server_errors_do_not_show_the_exception(client, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError('/srv/private/path')
    monkeypatch.setattr(app_module.datamining, 'run_sweep', fail)
    r = client.post('/api/research/datamine', json={})
    assert r.status_code == 500 and 'private' not in r.get_data(as_text=True)


def test_optimize_rejects_tickers_that_are_not_a_list(client):
    assert client.post('/api/portfolio/optimize', json={'tickers': 5}).status_code == 400


def test_huge_bodies_are_refused(client):
    r = client.post('/api/backtest', data=b'x' * (2 * 1024 * 1024), content_type='application/json')
    assert r.status_code in (400, 413)
