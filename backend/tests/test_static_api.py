"""The site reads /api/ml/info and /api/options/presets from saved copies in
frontend/data/api/ so those pages open without waking the Render backend.
If the model or the presets change, the copies must be regenerated with
`python tools/static_api.py fixed`, or the site would show stale data."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('static_api', ROOT / 'tools' / 'static_api.py')
static_api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(static_api)


@pytest.mark.parametrize('name', sorted(static_api.FIXED))
def test_committed_copy_matches_live_answer(name, monkeypatch):
    # Other tests swap in a fake model; load the real files the server ships.
    import ml_runtime
    for attr in ('_session', '_meta', '_load_err'):
        monkeypatch.setattr(ml_runtime, attr, None)
    monkeypatch.setattr(ml_runtime, 'MODEL_PATH', str(ROOT / 'backend' / 'ml_model.onnx'))
    monkeypatch.setattr(ml_runtime, 'META_PATH', str(ROOT / 'backend' / 'ml_model_meta.json'))
    live = static_api.fixed_payloads()[name]
    saved = json.loads((static_api.OUT / name).read_text(encoding='utf-8'))
    assert saved == json.loads(json.dumps(live)), (
        f'frontend/data/api/{name} is stale: run python tools/static_api.py fixed')


def test_screener_tickers_match_frontend_default():
    js = (ROOT / 'frontend' / 'app.js').read_text(encoding='utf-8')
    default = "[" + ", ".join(f"'{t}'" for t in static_api.SCREENER_TICKERS) + "]"
    assert default in js


def test_quick_tickers_match_frontend():
    js = (ROOT / 'frontend' / 'app.js').read_text(encoding='utf-8')
    assert "const QUICK = [" + ", ".join(f"'{t}'" for t in static_api.QUICK_TICKERS) + "]" in js


def test_failed_prediction_keeps_the_old_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(static_api, 'OUT', tmp_path)
    monkeypatch.setattr(static_api, 'ROOT', tmp_path)
    (tmp_path / 'predict.json').write_text(json.dumps({'predictions': {'NVDA': {'old': 1}}}))

    class Resp:
        def __init__(self, ok): self.status_code, self.ok = (200 if ok else 503), ok
        def get_json(self, silent=False): return {'ticker': 'x'} if self.ok else {'error': 'down'}

    class Client:
        def get(self, path): return Resp('NVDA' not in path)

    static_api.predictions(Client(), '2026-12-02T21:30Z')
    saved = json.loads((tmp_path / 'predict.json').read_text())['predictions']
    assert saved['NVDA'] == {'old': 1}
    assert saved['AAPL']['snapshot_at'] == '2026-12-02T21:30Z' and set(saved) == set(static_api.QUICK_TICKERS)


class _Client:
    """/api/predict answers: 200 for every ticker, `unavailable` for the ones given."""
    def __init__(self, thin=()):
        self.thin = thin

    def get(self, path):
        t = path.rsplit('=', 1)[1]
        body = {'ticker': t, 'available': False, 'reason': 'thin data'} if t in self.thin else {'ticker': t}
        return type('R', (), {'status_code': 200, 'get_json': lambda self, silent=False: body})()


def test_unavailable_prediction_keeps_the_old_copy(tmp_path, monkeypatch):
    # A thin-data night answers 200 with available: false; yesterday's real prediction stays.
    monkeypatch.setattr(static_api, 'OUT', tmp_path)
    monkeypatch.setattr(static_api, 'ROOT', tmp_path)
    (tmp_path / 'predict.json').write_text(json.dumps({'predictions': {'NVDA': {'old': 1}}}))
    static_api.predictions(_Client(thin=('NVDA',)), '2026-12-02T21:30Z')
    saved = json.loads((tmp_path / 'predict.json').read_text())['predictions']
    assert saved['NVDA'] == {'old': 1}
    assert saved['AAPL']['snapshot_at'] == '2026-12-02T21:30Z'


@pytest.mark.parametrize('text', ['{not json', '{"other": {}}', '[]'])
def test_unreadable_predict_file_does_not_stop_the_run(tmp_path, monkeypatch, text):
    monkeypatch.setattr(static_api, 'OUT', tmp_path)
    monkeypatch.setattr(static_api, 'ROOT', tmp_path)
    (tmp_path / 'predict.json').write_text(text)
    static_api.predictions(_Client(), '2026-12-02T21:30Z')
    saved = json.loads((tmp_path / 'predict.json').read_text())['predictions']
    assert set(saved) == set(static_api.QUICK_TICKERS)
