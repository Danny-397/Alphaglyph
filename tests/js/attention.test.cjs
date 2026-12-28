// node --test tests/js/*.test.cjs
const test = require('node:test')
const assert = require('node:assert/strict')
const m = require('../../frontend/attention.js')

// Daily items for `n` days ending 2026-12-25 (a Friday); views(date) sets each count.
function items(n, views) {
  return Array.from({ length: n }, (_, i) => {
    const d = new Date(Date.UTC(2026, 11, 25) - (n - 1 - i) * 864e5)
    return { timestamp: d.toISOString().slice(0, 10).replace(/-/g, '') + '00', views: views(d) }
  })
}
const weekend = d => [0, 6].includes(d.getUTCDay())

test('attention is the last 5 weekdays over the median of the 8 weeks before', () => {
  const s = m.attSummary(items(91, d => weekend(d) ? 99999 : d >= Date.UTC(2026, 11, 21) ? 300 : 100))
  assert.equal(s.ratio, 3)
  assert.deepEqual([s.from, s.to, s.usual], ['2026-12-21', '2026-12-25', 100])
})

test('one freak week does not move the usual level', () => {
  const s = m.attSummary(items(91, d => d >= Date.UTC(2026, 10, 9) && d <= Date.UTC(2026, 10, 13) ? 50000 : 100))
  assert.equal(s.ratio, 1)
})

test('too little history, or none, gives no number', () => {
  assert.equal(m.attSummary(items(60, () => 100)), null)
  assert.equal(m.attSummary(items(91, () => 0)), null)
  assert.equal(m.attSummary(undefined), null)
})

test('the request covers complete days and encodes the title', () => {
  const url = m.attUrl('Johnson & Johnson', new Date('2026-12-28T03:00:00Z'))
  assert.match(url, /\/user\/Johnson_%26_Johnson\/daily\/20260928\/20261227$/)
  const days = (Date.UTC(2026, 11, 27) - Date.UTC(2026, 8, 28)) / 864e5 + 1
  assert.ok(m.attSummary(items(days - 2, () => 100)), 'still enough when the newest two days are missing')
})

test('tickers: share-class spelling works, unknown ones and object keys do not', () => {
  assert.equal(m.attArticle('brk-b'), 'Berkshire Hathaway')
  assert.equal(m.attArticle('ZZZZ'), null)
  assert.equal(m.attArticle('CONSTRUCTOR'), null)
})

test('news tone reads the sentiment channel, or says it is missing', () => {
  assert.match(m.attTone([{ key: 'sentiment', available: true, tone: -0.55 }]), /^negative \(-0\.[56] on/)
  assert.match(m.attTone([{ key: 'sentiment', available: true, tone: 0.4 }]), /^neutral \(\+0\.4 on/)
  assert.equal(m.attTone([{ key: 'sentiment', available: false }]), 'not available right now')
  assert.equal(m.attTone([]), 'not available right now')
})
