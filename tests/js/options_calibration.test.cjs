// node --test tests/js/*.test.cjs
const test = require('node:test')
const assert = require('node:assert/strict')
const m = require('../../frontend/options-import.js')

const cal = {
  n_days: 25, tickers: { GOOGL: { factor: 1.253 }, TSLA: { factor: 0.876 } },
  validation: {
    fit_days: ['2026-11-06', '2026-11-25'], test_days: ['2026-11-27', '2026-12-24'], before: 6.21, after: 7.55, improved: 1,
    by_symbol: { GOOGL: { before: 5.6, after: 13.1 }, TSLA: { before: 11.03, after: 7.16 } },
  },
}

test('the factor is offered only where it did not make the later days worse', () => {
  const off = m.obCalibrationText(cal, 'GOOGL')
  assert.equal(off.ok, false)
  assert.match(off.text, /worse \(5\.6 to 13\.1 points\)/)
  assert.equal(m.obCalibrationText(cal, 'TSLA').ok, true)
  assert.match(m.obCalibrationText(cal, 'SPY').text, /quotes: TSLA\./)       // GOOGL is off, so not listed
})

test('the summary says which way the typical miss moved', () => {
  assert.match(m.obFactorResult(cal.validation), /raised the typical miss .* from 6\.2 to 7\.5 points, helping 1 of 2 .* the 1 it made worse/)
  assert.match(m.obFactorResult({ ...cal.validation, after: 4.4 }), /cut the typical miss .* from 6\.2 to 4\.4 points/)
  assert.match(m.obFactorResult({ ...cal.validation, after: 6.2 }), /left the typical miss .* at 6\.2 points/)
  assert.equal(m.obFactorResult(null), '')
})
