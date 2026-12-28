// The Attention panel on the Predictor page. Compares a company's Wikipedia views over
// the last five weekdays with its usual level, the same measure used in the study the
// panel reports. The browser asks Wikimedia directly, so the backend is not involved.
// It is context only: nothing here feeds the Predictor's forecast.

// Exact English Wikipedia titles: views of a redirect are not counted under its target.
// All checked against Wikipedia on 2026-12-28.
const ATT_ARTICLES = {
  AAPL: 'Apple Inc.', MSFT: 'Microsoft', GOOGL: 'Google', GOOG: 'Google', AMZN: 'Amazon (company)',
  META: 'Meta Platforms', NVDA: 'Nvidia', AVGO: 'Broadcom', ORCL: 'Oracle Corporation', CRM: 'Salesforce',
  ADBE: 'Adobe Inc.', AMD: 'AMD', INTC: 'Intel', QCOM: 'Qualcomm', TXN: 'Texas Instruments', CSCO: 'Cisco',
  IBM: 'IBM', NFLX: 'Netflix', DIS: 'The Walt Disney Company', TMUS: 'T-Mobile US', VZ: 'Verizon',
  JPM: 'JPMorgan Chase', BAC: 'Bank of America', WFC: 'Wells Fargo', GS: 'Goldman Sachs', MS: 'Morgan Stanley',
  C: 'Citigroup', BLK: 'BlackRock', SCHW: 'Charles Schwab Corporation', AXP: 'American Express', V: 'Visa Inc.',
  MA: 'Mastercard', COF: 'Capital One', UNH: 'UnitedHealth Group', JNJ: 'Johnson & Johnson',
  LLY: 'Eli Lilly and Company', PFE: 'Pfizer', MRK: 'Merck & Co.', ABBV: 'AbbVie', TMO: 'Thermo Fisher Scientific',
  ABT: 'Abbott Laboratories', BMY: 'Bristol Myers Squibb', AMGN: 'Amgen', GILD: 'Gilead Sciences',
  CVS: 'CVS Health', WMT: 'Walmart', PG: 'Procter & Gamble', KO: 'The Coca-Cola Company', PEP: 'PepsiCo',
  COST: 'Costco', MCD: "McDonald's", NKE: 'Nike, Inc.', SBUX: 'Starbucks', TGT: 'Target Corporation',
  HD: 'Home Depot', LOW: "Lowe's", TSLA: 'Tesla, Inc.', CAT: 'Caterpillar Inc.', DE: 'John Deere', BA: 'Boeing',
  GE: 'GE Aerospace', UPS: 'United Parcel Service', UNP: 'Union Pacific Corporation', LMT: 'Lockheed Martin',
  RTX: 'RTX Corporation', MMM: '3M', XOM: 'ExxonMobil', CVX: 'Chevron Corporation', COP: 'ConocoPhillips',
  SLB: 'SLB', EOG: 'EOG Resources', LIN: 'Linde plc', FCX: 'Freeport-McMoRan', NEM: 'Newmont',
  NEE: 'NextEra Energy', DUK: 'Duke Energy', SO: 'Southern Company', AMT: 'American Tower', PLD: 'Prologis',
  SPG: 'Simon Property Group', CL: 'Colgate-Palmolive', KMB: 'Kimberly-Clark', GIS: 'General Mills', MO: 'Altria',
  PLTR: 'Palantir', SOFI: 'SoFi', COIN: 'Coinbase', UBER: 'Uber', SHOP: 'Shopify', F: 'Ford Motor Company',
  GM: 'General Motors', EXC: 'Exelon', AIG: 'American International Group', DD: 'DuPont', BKNG: 'Booking Holdings',
  CHTR: 'Charter Communications', GME: 'GameStop', AMC: 'AMC Theatres', HOOD: 'Robinhood (company)', T: 'AT&T',
  'BRK.B': 'Berkshire Hathaway', RIVN: 'Rivian', SMCI: 'Supermicro', MSTR: 'MicroStrategy',
}
const ATT_DAYS = 5, ATT_WEEKS = 8

function attArticle(sym) {
  const key = String(sym).toUpperCase().replace('-', '.')
  return Object.hasOwn(ATT_ARTICLES, key) ? ATT_ARTICLES[key] : null
}

const attDay = d => d.toISOString().slice(0, 10).replace(/-/g, '')

// 13 weeks, ending yesterday (UTC): today's count is still running.
function attUrl(title, now = new Date()) {
  const end = new Date(now - 864e5), start = new Date(end - 90 * 864e5)
  return 'https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/' +
    `${encodeURIComponent(title.replace(/ /g, '_'))}/daily/${attDay(start)}/${attDay(end)}`
}

// Weekday views, oldest first, then: the average of the latest 5 weekdays over the median
// of the 8 five-weekday averages before them. Null when there is not enough history.
function attSummary(items) {
  const days = (items || []).map(i => {
    const t = i.timestamp
    return { date: `${t.slice(0, 4)}-${t.slice(4, 6)}-${t.slice(6, 8)}`, views: i.views }
  }).filter(d => ![0, 6].includes(new Date(d.date + 'T00:00:00Z').getUTCDay()))
  if (days.length < ATT_DAYS * (ATT_WEEKS + 1)) return null
  const mean = (from, to) => days.slice(from, to).reduce((s, d) => s + d.views, 0) / ATT_DAYS
  const n = days.length, before = []
  for (let k = 1; k <= ATT_WEEKS; k++) before.push(mean(n - ATT_DAYS * (k + 1), n - ATT_DAYS * k))
  before.sort((a, b) => a - b)
  const usual = (before[ATT_WEEKS / 2 - 1] + before[ATT_WEEKS / 2]) / 2
  if (!usual) return null
  const recent = mean(n - ATT_DAYS, n)
  return { days, recent, usual, ratio: recent / usual, from: days[n - ATT_DAYS].date, to: days[n - 1].date }
}

function attLevel(ratio) {
  if (ratio >= 1.25) return 'more than usual'
  if (ratio <= 0.8) return 'less than usual'
  return 'about usual'
}

// The news-tone line, from the Predictor's own sentiment channel.
function attTone(components) {
  const c = (components || []).find(x => x.key === 'sentiment')
  if (!c || !c.available || typeof c.tone !== 'number') return 'not available right now'
  const mood = c.tone > 0.5 ? 'positive' : c.tone < -0.5 ? 'negative' : 'neutral'
  return `${mood} (${c.tone > 0 ? '+' : ''}${c.tone.toFixed(1)} on a scale of about \u221210 to +10)`
}

if (typeof module !== 'undefined') module.exports = { ATT_ARTICLES, attArticle, attUrl, attSummary, attLevel, attTone }

// ── Page ─────────────────────────────────────────────────────────────────────
let attChart = null, attStudyChart = null, attAsked = 0

const attNum = n => Math.round(n).toLocaleString('en-US')
const attDate = s => new Date(s + 'T00:00:00Z').toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' })
const ATT_AXIS = { ticks: { color: '#5e6a63', maxRotation: 0, autoSkipPadding: 24 }, grid: { color: 'rgba(22,32,27,0.06)' } }

async function attShow(sym) {
  const card = document.getElementById('att-card'), body = document.getElementById('att-body')
  const asked = ++attAsked
  card.hidden = false
  document.getElementById('att-title').textContent = `Public attention: ${sym}`
  attShowTone(null)
  if (attChart) { attChart.destroy(); attChart = null }
  const title = attArticle(sym)
  if (!title) {
    body.innerHTML = '<p class="text-muted">No Wikipedia article is matched to this ticker yet. The panel covers about 100 large companies.</p>'
    return
  }
  body.innerHTML = '<p class="text-muted">Counting Wikipedia views…</p>'
  let s = null
  try {
    const r = await fetch(attUrl(title))
    if (r.ok) s = attSummary((await r.json()).items)
  } catch (_) { /* shown below */ }
  if (asked !== attAsked) return                // a newer ticker was asked for meanwhile
  if (!s) {
    body.innerHTML = '<p class="text-muted">Wikipedia’s view counts didn’t load. Try again in a minute.</p>'
    return
  }
  const link = 'https://en.wikipedia.org/wiki/' + encodeURIComponent(title.replace(/ /g, '_'))
  body.innerHTML = `
    <div class="att-head"><span class="att-ratio">${s.ratio.toFixed(1)}×</span>
      <span>its usual Wikipedia views, ${attLevel(s.ratio)}</span></div>
    <p class="text-muted"><a href="${link}" target="_blank" rel="noopener">${title}</a> averaged ${attNum(s.recent)} views a
      weekday from ${attDate(s.from)} to ${attDate(s.to)}. Over the eight weeks before that, ${attNum(s.usual)} was typical.</p>
    <div class="chart-wrap att-chart"><canvas id="att-canvas" role="img"
      aria-label="Daily Wikipedia views of ${title} on weekdays, with its usual level"></canvas></div>`
  if (typeof Chart === 'undefined') { body.querySelector('.att-chart').remove(); return }
  const line = (label, data, extra) => ({ label, data, pointRadius: 0, pointHitRadius: 12, borderWidth: 2, ...extra })
  attChart = new Chart(document.getElementById('att-canvas'), {
    type: 'line',
    data: {
      labels: s.days.map(d => attDate(d.date)),
      datasets: [line('Views per weekday', s.days.map(d => d.views), { borderColor: '#0e7a3b', backgroundColor: '#0e7a3b' }),
        line('Usual level', s.days.map(() => s.usual), { borderColor: '#5e6a63', backgroundColor: '#5e6a63', borderDash: [6, 5], borderWidth: 1.5 })],
    },
    options: {
      responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
      scales: { x: { ...ATT_AXIS, grid: { display: false } }, y: { ...ATT_AXIS, beginAtZero: true } },
      plugins: { legend: { labels: { color: '#5e6a63', usePointStyle: true, pointStyle: 'line' } },
        tooltip: { callbacks: { label: c => `${c.dataset.label}: ${attNum(c.raw)}` } } },
    },
  })
}

function attShowTone(components) {
  document.getElementById('att-tone').textContent = components ? attTone(components) : 'loading…'
}

// Averages from the study's exploratory check (see the text beside the chart).
function attDrawStudy() {
  if (attStudyChart || typeof Chart === 'undefined') return
  const bar = (label, data, color) => ({ label, data, backgroundColor: color, borderRadius: 3, maxBarThickness: 34 })
  attStudyChart = new Chart(document.getElementById('att-study'), {
    type: 'bar',
    data: {
      labels: ['Least', '2nd fifth', 'Middle', '4th fifth', 'Most'],
      datasets: [bar('Same week', [-7.5, -3.7, 1.1, 3.1, 7.8], '#0e7a3b'), bar('Next week', [-6.2, -1.6, 2.6, 1.7, 3.8], '#a85200')],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        x: { grid: { display: false }, ticks: { color: '#5e6a63', autoSkip: false }, title: { display: true, text: 'Wikipedia attention this week', color: '#5e6a63' } },
        y: { min: -10, max: 10, ticks: { color: '#5e6a63', stepSize: 5 }, grid: { color: c => c.tick.value === 0 ? '#5e6a63' : 'rgba(22,32,27,0.06)' },
          title: { display: true, text: 'Trading vs. usual (%)', color: '#5e6a63' } },
      },
      plugins: { legend: { labels: { color: '#5e6a63', usePointStyle: true, pointStyle: 'rect' } },
        tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.raw > 0 ? '+' : ''}${c.raw}%` } } },
    },
  })
}

if (typeof document !== 'undefined') {
  const more = document.getElementById('att-more')
  if (more) more.addEventListener('toggle', () => { if (more.open) attDrawStudy() })
}
