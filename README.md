<div align="center">

<a href="https://alphaglyph.org"><img src="docs/hero.png" alt="AlphaGlyph — backtest any strategy, then find out if the edge is real" width="880"></a>

<p>
  <a href="https://github.com/Danny-397/Alphaglyph/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Danny-397/Alphaglyph/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI status"></a>
  <a href="https://alphaglyph.org"><img src="https://img.shields.io/badge/live-alphaglyph.org-3fb950?style=flat-square&logo=vercel&logoColor=white" alt="Live demo"></a>
  <img src="https://img.shields.io/badge/python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Flask-3.0-000000?style=flat-square&logo=flask&logoColor=white" alt="Flask 3.0">
  <img src="https://img.shields.io/github/license/Danny-397/Alphaglyph?style=flat-square&color=3fb950" alt="License: MIT">
  <br>
  <img src="https://img.shields.io/badge/tests-395%20passing-3fb950?style=flat-square&logo=pytest&logoColor=white" alt="395 tests passing">
  <img src="https://img.shields.io/badge/validation-PSR·DSR·PBO·Fama–French-3fb950?style=flat-square" alt="Statistical validation">
  <img src="https://img.shields.io/badge/ML-ONNX%20transformer-3fb950?style=flat-square&logo=onnx&logoColor=white" alt="ONNX transformer">
</p>

<strong>Backtest any trading strategy on real historical prices, then do what almost no student project does &mdash; run the same statistical tests institutional quant funds use to decide whether the edge is genuine skill or just luck.</strong>

<br><br>

<a href="https://alphaglyph.org"><b>Live demo</b></a> &nbsp;&middot;&nbsp;
<a href="#the-thesis-is-the-edge-real"><b>The thesis</b></a> &nbsp;&middot;&nbsp;
<a href="#does-the-edge-survive-scrutiny"><b>Evidence</b></a> &nbsp;&middot;&nbsp;
<a href="#feature-overview"><b>Features</b></a> &nbsp;&middot;&nbsp;
<a href="#api-reference"><b>API</b></a> &nbsp;&middot;&nbsp;
<a href="#methodology--honest-limitations"><b>Honest limits</b></a>

</div>

AlphaGlyph is a full-stack **backtesting & strategy-validation lab**. Run classical
quant strategies, a patient "dip-buyer," build-your-own-rule custom strategies, or a
multi-modal machine-learning transformer on real historical prices with simulated
capital — every trade explained in plain English — then subject the result to a
battery of tests designed to *disprove* it: a random-timing permutation test, the
Deflated Sharpe Ratio, Fama-French factor attribution, a live **Probability of
Backtest Overfitting**, a transaction-cost sensitivity sweep, and an append-only
**forward track record** that grades predictions after the fact.

<p align="center">
  <a href="https://alphaglyph.org"><img src="docs/demo.gif" width="860" alt="A real backtest, recorded: the Ride the trend preset (SMA 20/50 on SPY and QQQ) runs, earns +2.41% against +61.9% for buying SPY, and the Monte Carlo, Validation and Trades tabs show why"></a>
</p>
<p align="center"><sub>A real run, recorded by <code>tools/capture_site.py</code>: every number was computed by the backend during the capture.</sub></p>

> ⚠️ **Disclaimer — educational, simulated only.** AlphaGlyph backtests strategies at
> **real historical market prices** with **simulated capital**. There is no brokerage
> account, no API keys, and **no real money is ever involved.** Nothing here is
> financial advice, and past backtested performance does not predict future results.

---

## The thesis: *is the edge real?*

I started out wanting to build a bot that beat the market. I got one — on the
backtest. Then I changed the date range and it lost. Then I added a second strategy,
kept the better of the two, and got an even nicer number. That was the moment the
project got interesting: I had built a machine for **fooling myself**, and almost
every "my strategy returns 40%" project is doing exactly that without noticing.

So the real engineering here isn't the prediction — it's the **epistemics**: building
the instruments that tell you when you're wrong, and being honest when they succeed.
The ML model lands at roughly a coin flip (test AUC ≈ 0.51), and that number is in
this README on purpose. A project about statistical honesty that hid its worst result
would be a lie.

Every capability below exists to answer one question — *is this edge real, or am I
being fooled?* — from a different angle.

| Layer | Module(s) | The question it answers |
|-------|-----------|-------------------------|
| **1. Simulate** | [`backtest.py`](backend/backtest.py) | What would this strategy have done — with costs, Kelly sizing, walk-forward splits, and no look-ahead? |
| **2. Validate** | [`stats.py`](backend/stats.py), [`monte_carlo.py`](backend/monte_carlo.py) | Is the Sharpe real after correcting for luck, multiple testing, fat tails, and known factor premia? |
| **3. Stress-test** | [`cpcv.py`](backend/cpcv.py), [`costsweep.py`](backend/costsweep.py) | Does the in-sample winner survive out-of-sample, and does the edge survive realistic frictions? |
| **4. Forecast & prove** | [`predictor.py`](backend/predictor.py), [`calibration.py`](backend/calibration.py), [`ledger.py`](backend/ledger.py) | Is the forecaster calibrated on past data — and does it hold up on a live, append-only forward record? |

---

## Does the edge survive scrutiny?

The point of AlphaGlyph is that these numbers are *measured, not asserted* — every
figure below is live output you can reproduce from the app or the API.

### Overfitting probability (CSCV → PBO)

A real trend + mean-reversion **hyperparameter grid** (42 variants) is cross-validated
on SPY using Combinatorially-Symmetric Cross-Validation (Bailey, Borwein, López de Prado
& Zhu, 2017), with the seam between splits purged/embargoed so serial correlation can't
leak the edge:

| Metric | Result | Reading |
|---|---|---|
| Probability of Backtest Overfitting | **72%** | The in-sample winner lands in the bottom half OOS more often than not |
| Median in-sample Sharpe surviving OOS | **~52%** | Roughly half the "edge" evaporates the moment you leave the fitting window |
| IS→OOS degradation slope | **−0.59** | Inverted: looking better in-sample predicted doing *worse* out-of-sample |
| Chosen strategy loses money OOS | **~5%** | It doesn't blow up — selection just fails to find the good ones |
| Grid size × CV splits | **42 × 252** | A genuine search, exactly the situation PBO was built to police |

**Run 2026-08-01.** These figures move: CSCV runs against a rolling window, so PBO is a
property of the window, not a constant. An earlier run reported 63% / ~38%. Quoting any
single PBO as fixed is the exact error the metric exists to catch — see
[docs/technical-report.md](docs/technical-report.md) for both runs and why the drift
matters.

**Reproducible.** The table is pinned to a committed snapshot: SPY closes for
2021-08-02 → 2026-07-31 in
[`docs/data/`](docs/data/SPY_close_2021-08-02_2026-07-31.csv). Running
`python tools/pbo_snapshot.py` recomputes every figure above from that file, using the
same code as the live research page, and writes
[`pbo_snapshot.json`](docs/data/pbo_snapshot.json) with the data's SHA-256. The live
page still uses a rolling window, so its number will differ.

*Takeaway: on a broad-market index, hyperparameter search is essentially picking
noise. The tool says so out loud — reproduce via `POST /api/research/cpcv`.*

### Is the edge just one regime? (regime-conditional performance)

The Dip Buyer on `AAPL, MSFT` from **2021-01-01 to 2024-01-01** (default settings,
$100k), split by the market regime each invested day fell in, strategy return vs.
buy-and-hold **within** that regime:

| Regime | % of time | Strategy | SPY | Excess |
|---|--:|--:|--:|--:|
| Ranging / sideways | 55.8% | +21.6% | +5.6% | **+16.1%** |
| High volatility | 9.8% | −5.9% | −12.8% | **+7.0%** |
| Trending down | 15.9% | +8.0% | +32.2% | −24.2% |
| Trending up | 18.5% | −4.1% | +3.2% | −7.2% |

**The window is load-bearing.** Extending the same run by one year, to 2025-01-01,
leaves the high-volatility row unchanged but shrinks the ranging-market excess from
+16.1 to **+3.6** points (strategy +24.4% vs SPY +20.8%), because 2024's ranging days
were good ones to simply hold the index. Rerun on 2026-10-27; the original July figures
(+21.8% / +5.6%) differed only by data revisions.

*Takeaway: in this window the Dip Buyer's edge lives almost entirely in ranging markets
and it defends capital in high-vol — but it gives ground in trends, and one more year of
data nearly erases the ranging edge. A strategy whose whole edge lives in one regime, in
one window, is far more fragile than a blended Sharpe makes it look.*

### Is the forecaster honest? (out-of-sample calibration)

The ML price forecaster, scored only on data after its train/val cutoff: a prediction
of "60% up" is worthless unless the market actually rises ~60% of the time it's said.

| Metric | Result | Reading |
|---|---|---|
| Test AUC | **≈ 0.51** | Near a coin flip — next-week direction is genuinely hard, and we say so |
| Brier skill vs. base rate | **≈ 0** | No meaningful edge over always guessing the base rate — honestly reported |
| Out-of-sample predictions scored | **thousands** | Across a liquid universe, gated to post-cutoff data only |

*Takeaway: the value is the **rigour of the evaluation**, not a magic edge. The
**live ledger** ([`ledger.py`](backend/ledger.py)) then takes this forward: it logs
every real prediction the moment it's made and grades it once the horizon elapses, so
the forward hit rate can't be fitted in hindsight.*

### Does it use its macro and news inputs? (a modality ablation)

The architecture takes three input blocks, but the shipped checkpoint had been trained
with macro and news zero-filled. [`ml/ablation.py`](ml/ablation.py) retrains the same
model on three input sets, three seeds each, plus a logistic-regression baseline, and
scores every arm on the untouched test split: 85 tickers, 5-day direction, 60,945 test
windows from Dec 2023 on, 54.2% of them up. Confidence intervals come from a 20-day
block bootstrap over test *dates* (1,000 resamples), because the tickers on one day share
a market. News is GDELT tone, lagged a day, and covers 57 of the 85 tickers (67% of test
windows). Full output: [`ml/ablation.json`](ml/ablation.json).

| Inputs | Test AUC (3-seed ensemble) | 95% CI | Resamples with AUC ≤ 0.5 | Validation AUC |
|---|---:|---:|---:|---:|
| Price only | 0.509 | 0.492 – 0.527 | 18% | 0.525 |
| Price + macro | 0.502 | 0.477 – 0.527 | 44% | 0.529 |
| Price + macro + news | 0.508 | 0.487 – 0.532 | 22% | 0.525 |
| Logistic regression (last day's features) | 0.513 | 0.493 – 0.537 | 9% | 0.528 |

| Comparison (same resampled dates) | AUC difference | 95% CI |
|---|---:|---:|
| Adding macro to price | −0.008 | −0.027 – +0.015 |
| Adding news to price + macro | +0.007 | −0.007 – +0.020 |
| All three vs price only | −0.001 | −0.015 – +0.017 |
| Transformer (all three) vs logistic regression | −0.005 | −0.024 – +0.013 |

*Takeaway: nothing here predicts better than chance with confidence: every interval
includes 0.5, and no input set beats another. Macro and news add nothing measurable, and the transformer does no
better than a logistic regression. Validation picked "price + macro", which then scored
worst on test, a small case of the selection noise this project measures. The shipped
model is unchanged: no arm cleared the bar of a test interval clear of the price-only
model.*

---

## Feature overview

### Predictor (multi-signal, fully transparent)
A forward lean for the next few trading days on any ticker, blended from three
independent, individually-explained channels — **not** a black box:
- **Price / technical** — the ML transformer's probability-of-up-move and its q10–q90
  return distribution (degrades to a transparent momentum read if the model is offline).
- **Earnings** — post-earnings-announcement drift (PEAD) + YoY EPS growth.
- **News sentiment** — GDELT news tone and its recent momentum.

Each channel emits a score in [−1, +1] and a confidence in [0, 1]; the blend weights
each by **(prior × confidence)**, renormalised over whatever's available, and channel
**disagreement lowers** the combined confidence. Every number on the card traces back
to a component you can see, and it never claims better than "moderate" confidence
because this is still a near-coin-flip domain.

Under the forecast, a **Public attention** panel compares a company's Wikipedia views over the
last five weekdays with its usual level. It is context only and does not feed the forecast: a
test with the rules fixed in advance (10 stocks, 249 weeks, the last 83 held out) found that
attention cut next-week trading-volume forecast error by 0.00%.
Plan, prediction and code: [attention-study](https://github.com/Danny-397/attention-study).

### Research Lab (the "am I fooling myself?" toolkit)
- **Post-Earnings Drift (PEAD) event study** — pools every earnings event across a
  basket, plots the average market-adjusted cumulative return by surprise tercile, and
  runs a beat-minus-miss t-test. Honest by construction: if free data can't prove it,
  the verdict says so.
- **Data-Mining Lab** — generates hundreds of *purely random* timing strategies, keeps
  the luckiest, and shows the trap: naive statistics call it significant, the Deflated
  Sharpe deflates it back to noise.
- **CSCV + PBO** — Combinatorially-Symmetric Cross-Validation over a real
  hyperparameter grid → the Probability of Backtest Overfitting, with a λ-histogram,
  an in-sample-vs-out-of-sample Sharpe scatter, and the purged split-structure grid.
- **Cost sensitivity** — reruns a strategy across a 0→100 bp/side cost grid and solves
  for the break-even cost at which its edge over buy-and-hold vanishes. An edge that
  dies at 5 bp is a frictionless artefact; one that survives 50 bp is believable.

### Live forward ledger (the forward test)
An **append-only**, time-stamped track record. Every prediction is logged the moment
it's made (ticker, probability, price, horizon) and **lazily graded** once its horizon
elapses — nothing is ever edited after the fact. This is the honest counterpart to
calibration: calibration measures the model on historical out-of-sample data; the
ledger measures it on the *future*, one real day at a time.

**The record is kept in git.** A daily workflow ([`tools/forward_ledger.py`](tools/forward_ledger.py))
asks the live Predictor about a fixed basket of ten tickers near the close, appends each
call to [`frontend/data/forward_ledger.csv`](frontend/data/forward_ledger.csv), grades calls
whose horizon has passed, and commits. Each call is in a commit dated before its outcome,
so the record can't be revised in hindsight. The backend's own SQLite ledger still logs
visitors' predictions, but on Render's free tier it resets on every redeploy.

**Note, December 29, 2026:** some calls were made with out-of-date earnings reports. Between
November 6 and 27, 68 calls on AAPL, MSFT, AMZN, GOOGL and NVDA used a saved file from
October 25 that was missing the company's newest report, and 35 of them, mostly AMZN and
GOOGL, would have been different with it. On December 21, the calls on the eight individual
stocks used reports from spring 2025 returned by an old data library; with current reports,
AMZN and TSLA would have been neutral and META bearish. The saved file was updated on
December 1 and the library on December 29, and every call stays exactly as logged, with none
removed from the results because of this.

### Strategies (6 + adaptive + custom)
- **MA Crossover** — trend stance with a 1% hysteresis band (dead band kills whipsaw churn).
- **RSI Mean Reversion** — buy oversold dips *only within an uptrend*; no falling knives.
- **MACD Momentum** — long while the MACD line is above zero (far less churn than the signal-line cross).
- **Dip Buyer (52-week value)** — buys more as price falls toward its 52-week low, averages down, keeps dry powder, sells on recovery.
- **ML Transformer** — multi-modal architecture (price + macro + news blocks with modality dropout), served via ONNX. *Honest note: the shipped checkpoint predicts from price alone. A modality ablation retrained it with the macro and news blocks switched on; neither helped, so it stays price-only (see [Does it use its macro and news inputs?](#does-it-use-its-macro-and-news-inputs-a-modality-ablation)).*
- **Custom (no-code rule builder)** — BUY/SELL from indicators (price, SMAs, RSI, MACD, volume, returns, 52-week range) with below / above / crosses-above / crosses-below, combined with ALL/ANY.
- **Adaptive Mode** — detects the current SPY regime and auto-selects the fitting strategy.

### Options strategy backtester
A separate **Options** page backtests option strategies day by day on an underlying's real
history ([`options_bt.py`](backend/options_bt.py)): it opens the position, marks every leg
to market each day, applies the exit rules, and rolls into the next position, or staggers
several at once.

- **One to six legs.** 19 presets plus the wheel: long and short calls and puts, covered calls, protective
  puts, vertical spreads, straddles, strangles, a calendar, collars, butterflies, iron
  condors and iron butterflies. Or build your own legs (stock included), with strikes at the
  money, a percent from the price, a target delta, or an offset from another leg's strike.
- **Takes strategies from Tradeski.** [Tradeski](https://github.com/Danny-397/Tradeski) plans a trade on today's
  chain; its "Backtest this in AlphaGlyph" button opens the Options page with the same legs (strikes as a percent
  from the price, the expiry as days to expiry) and runs it. Any link in that form works
  ([`options-import.js`](frontend/options-import.js), tested with `node --test tests/js/*.test.cjs`).
- **Says exactly what it tests.** Every run is spelled out: *"Protective collar: a
  three-leg backtest (long stock, long put, short call)"*, then each leg, the first
  position's actual strikes and expiries, and its payoff at expiry.
- **Says why it made or lost money.** Each day a position is open, its change in value is
  split by Greek (direction, size of moves, time decay, volatility) using that day's
  exposures, and the remainder is shown as "other", so the parts add up to the P&L exactly.
  Every trade lists its biggest driver, and a chart shows delta, theta and vega over time.
  On SPY, 57% of the cash-secured put's profit was the T-bill interest on its collateral.
- **Asks whether the edge is real.** The leaderboard ranks by Sharpe, shows each strategy's
  worst month and the share of the account it ties up, and deflates every Sharpe for the 20
  strategies tried (on SPY the best Sharpe, the iron butterfly's, has a PSR of 91% alone but
  a Deflated Sharpe of 29%: nothing passes). A robustness test reruns one strategy with 20 settings
  (days to expiry × exit rule), runs CSCV on them for the probability of backtest
  overfitting, and deflates the best setting's Sharpe for the 20 tries. It also reruns your
  settings from five start dates a week apart: an SPY iron condor ranges from −13.7% to
  +2.2% a year on the start date alone.
- **Share and export.** "Copy link to this backtest" puts every setting in the URL, so the
  link reruns the exact backtest; trades (with each one's P&L split by Greek) and daily
  values download as CSV, with spreadsheet formulas neutralised.
- **Entry rules.** Open new positions only when the VIX, the underlying's IV rank, or its
  trend versus the 200-day average passes a rule, or only when a position would (or would
  not) hold through an earnings report; open positions are never closed by them.
- **The wheel.** Sell puts until one is assigned, take the shares, sell calls on them until
  they are called away, and start again. On SPY over 2018-2024 it returned +7.7% a year against
  +5.2% for the cash-secured put alone, with the same drawdown.
- **Staggered positions and rolls.** Open a new position every N days alongside the ones still
  open (a ladder), and close or roll a position when a short option's delta reaches a level.
- **Single stocks priced for what they are.** Options trade the actual price (not
  split-adjusted: NVDA was $240 in January 2020, not $6) and open positions are adjusted on a
  split's ex-date as the exchange does. Earnings reports add their expected move to any option
  that holds through one, and it drops out after the report (the volatility crush); dates and
  report times for 105 optionable stocks are saved in the repo for when Yahoo is blocked.
- **Shows how much of a result is the model.** Every backtest is rerun with implied
  volatility 10% lower and higher and without the skew. The spread is large (an SPY iron
  condor goes from −14.2% to +6.2% a year), so results are shown as a range.
- **Exit rules and costs:** hold to expiry or close N days before, profit targets and stop
  losses, a short-delta exit, closing the day before earnings (one click sets the common 45-day,
  close-at-21-days-or-50% routine); $0.65 a contract plus a bid/ask cost per side (1% on index ETFs, 3% on single
  stocks by default). Cash earns the T-bill rate; sizing is by each position's worst case.
  Expiries are the Friday nearest the chosen days (weeklies) or the third-Friday monthlies.
  Dividends are paid to stock legs and priced into options; short calls are assigned early
  before ex-dates when the dividend beats their time value.
- **Model-priced, labelled so, and checked against real returns.** Free historical option
  quotes don't exist, so prices are Black-Scholes on each day's close. At-the-money IV is
  0.875 × the VIX for SPY (other tickers scale their realized volatility by the market's
  implied-to-realized ratio), the term structure is the real VIX curve that day (VIX9D,
  VIX, VIX3M, VIX6M), and the skew is fitted to Cboe's indices. The UI says this above
  every result.

On SPY over five years (2021-11-08 → 2026-11-06, 30 days to expiry, default settings),
none of the 20 beat buying and holding on return, which is what a strong bull market does
to option overlays. The cash-secured put cut the drawdown most; the long call, iron condor and long straddle lost money:

| Strategy (legs) | Return | CAGR | Sharpe | Max drawdown | Capital at risk |
|---|---:|---:|---:|---:|---:|
| Buy and hold SPY | +67.7% | +10.9% | 0.46 | −24.5% | 100% |
| The wheel (cycle) | +50.8% | +8.6% | 0.48 | −12.5% | 87% |
| Cash-secured put (1) | +41.8% | +7.3% | 0.46 | −9.5% | 77% |
| Covered call (2) | +29.7% | +5.4% | 0.16 | −19.4% | 81% |
| Protective collar (3) | +23.7% | +4.4% | 0.08 | −21.3% | 74% |
| Long call (1) | −6.7% | −1.4% | 0.06 | −50.5% | 9% |
| Iron condor (4) | −41.2% | −10.1% | −0.73 | −53.9% | 9% |
| Long straddle (2) | −43.3% | −10.8% | −0.47 | −48.7% | 9% |

**How close are the model prices to real ones?** Cboe publishes the real returns of option
strategies as indices. [`tools/options_validation.py`](tools/options_validation.py) runs six
of them here on SPY by their published methods, rolled on the same third-Friday expiries.
The volatility level and the skew were fitted on 2007-2015 only (against PUT, PPUT and
BXMD); the check is 2016 on, and BXM, CLL and CNDR weren't used at all:

| Index | Strategy | Model | Real | Gap | Gap before the skew fit | Monthly correlation | If rolled weekly |
|---|---|---:|---:|---:|---:|---:|---:|
| PUT | sell a one-month at-the-money put | 9.4% | 8.2% | +1.3 | +1.3 | 0.97 | 0.87 |
| BXM | own the index, sell a one-month at-the-money call | 9.1% | 7.6% | +1.5 | +1.5 | 0.97 | 0.85 |
| BXMD | own the index, sell a one-month 30-delta call | 10.0% | 10.3% | −0.3 | +2.0 | 0.98 | 0.94 |
| PPUT | own the index, buy a one-month put 5% out of the money | 13.3% | 11.7% | +1.6 | −2.3 | 0.98 | 0.95 |
| CLL | own the index, buy a three-month put 5% below, sell a one-month call 10% above | 8.9% | 10.8% | −1.9 | −1.9 | 0.92 | 0.87 |
| CNDR | sell one-month 20-delta puts and calls, buy 5-delta wings | 1.2% | 0.8% | +0.5 | +4.4 | 0.82 | 0.47 |

Monthly returns correlate at 0.82 to 0.98 and annual returns are within 1.9 points. Before the
skew fit the iron condor was 4.4 points a year too generous. Rolled every four to five weeks
instead of on the third Friday, the replicas track far less closely (the last column): in a
crash, the day an option was sold decides most of the loss. The Options page shows this
table and charts each index.

**And against real option quotes?** The indices only check SPY. Tradeski now archives the
closing option chains of twelve underlyings every day, and
[`tools/options_quotes_check.py`](tools/options_quotes_check.py) prices each quoted contract
with the same model, scored against the bid/ask midpoint (a daily workflow keeps it
current). On the first day the model's volatility was typically 1.9 points off on SPY but
6-11 points off on most single stocks, in both directions, so single-stock backtests are far
rougher than SPY's. The Options page shows the latest figures.

### Statistical validation (after every backtest)
- **Skill test vs. random timing** — 1,000 "monkey" traders long the benchmark on a random subset of days, matched to the strategy's exposure; the real "beats random?" test (a bootstrap of a strategy's *own* returns sits at ~the 50th percentile by construction and can't separate skill from luck).
- **Monte Carlo fan chart** — 1,000 stationary block-bootstrap paths (Politis & Romano, 1994); labelled as an outcome-*spread* view, **not** a skill test.
- **Probabilistic & Deflated Sharpe Ratio** (López de Prado, 2014) — corrects for non-normality, finite samples, and multiple-testing bias.
- **Fama-French 3-factor decomposition** — separates genuine alpha from passive size/value/market exposure a factor ETF would give for free.

### Portfolio Optimizer
- **Markowitz efficient frontier** via `scipy.optimize` (SLSQP): max-Sharpe (tangency) and global min-variance portfolios, asset scatter, and a correlation heatmap.
- **Ledoit-Wolf shrinkage** (optional) — pulls the noisy sample covariance toward a scaled-identity target by the analytically optimal amount; the professional fix for naive-Markowitz over-concentration. Reports the shrinkage intensity δ and the resulting weight concentration (HHI).
- **Honest caveat (shown in the UI):** expected returns are historical means, so plain Markowitz is hypersensitive to that estimate — turn shrinkage on and watch the weights spread out.

### Market regime detection
Classifies the market into four states from SPY using **ADX** (Wilder), **Bollinger
Band Width**, and **30-day realized volatility**:

| Regime | Trigger | Default strategy |
|---|---|---|
| Trending Up | ADX ≥ 25, +DI > −DI | MA Crossover |
| Trending Down | ADX ≥ 25, −DI > +DI | MA Crossover |
| Ranging | ADX < 20 | RSI Mean Reversion |
| High Volatility | 30-day realized vol > 25% | RSI (reduced size) |

### Backtesting engine
Day-by-day simulation over any date range and ticker set, with **walk-forward
cross-validation** (train 70% / evaluate 30%), configurable **transaction costs**,
**rolling Kelly sizing** (no look-ahead), **regime tagging** on every trade, a **SPY
benchmark**, and a plain-English reason for every trade.

---

## What makes this different

| Typical student trading project | AlphaGlyph |
|---|---|
| "My Sharpe is 1.4" | "My Sharpe is 1.4, the Deflated Sharpe gives 91% it's real after 5 strategies, and the **PBO says the search that found it overfits 72% of the time**" |
| Backtest and stop | After the backtest: skill test, DSR, Fama-French, CSCV/PBO, and a cost-sensitivity sweep |
| Return metric only | Fama-French alpha decomposition — skill vs. passive factor exposure |
| One blended Sharpe | **Regime-conditional** performance — is the edge real, or just one lucky regime? |
| Backtest = truth | A live **append-only forward ledger** that grades predictions after the fact |
| Fixed stop / fixed sizing | Trailing stop + rolling Kelly Criterion sizing |
| Black-box decisions | Every trade explained in plain English (what it saw, the regime, why it acted) |
| Naive Markowitz | Efficient frontier **+ Ledoit-Wolf shrinkage** with an honest caveat |
| No cost realism | Costs on every fill **+** a sweep showing the break-even cost where the edge dies |

---

## Screenshots

The fastest way to see it is the **[live demo → alphaglyph.org](https://alphaglyph.org)**.

| Backtest — equity curve vs SPY and a plain-English verdict | Monte Carlo outcome-spread fan chart |
|---|---|
| ![Backtest: the Ride the trend preset earned +2.41% against +61.88% for buying SPY, with the equity curves of both](docs/screenshots/backtest.png) | ![Monte Carlo: the range of outcomes from resampling the same run, with the actual result drawn over it](docs/screenshots/montecarlo.png) |

| Screener — every strategy's stance (ML honestly near a coin flip) | Portfolio Optimizer — efficient frontier + naive-mean caveat |
|---|---|
| ![Screener: where the moving-average, RSI, MACD and ML strategies stand on seven tickers](docs/screenshots/scanner.png) | ![Portfolio optimizer: the efficient frontier with max-Sharpe and minimum-variance weights](docs/screenshots/optimizer.png) |

---

## Architecture

A deliberately simple design: the browser holds all UI state, the backend is a
compute layer (each request is a self-contained market computation), and the ML model
is trained **offline** and shipped as a portable ONNX artifact — so the live server
never trains and survives a free-tier cold start with nothing to recover. The one
piece of server-side state is the **forward ledger**, which persists to SQLite/Postgres;
everything else runs statelessly.

```mermaid
flowchart LR
    subgraph Client["🌐 Browser — Vercel (static)"]
        H[Home] --- B[Backtester] --- T[Tools:<br/>Predictor · Scanner · Optimizer · Research Lab]
    end

    subgraph API["⚙️ Flask API — Render"]
        BT[backtest.py<br/>walk-forward · Kelly · costs · regime]
        ST[stats.py<br/>PSR · DSR · Fama-French]
        MC[monte_carlo.py<br/>skill permutation + fan chart]
        PF[portfolio.py<br/>Markowitz + Ledoit-Wolf]
        PR[predictor.py<br/>price + earnings + sentiment]
        RS[cpcv.py · costsweep.py<br/>PBO · cost sensitivity]
        CAL[calibration.py · ledger.py<br/>reliability + forward record]
        ML[ml_runtime.py<br/>ONNX inference]
    end

    subgraph Store["🗄️ Ledger store"]
        DB[(SQLite / Postgres)]
    end

    subgraph Data["📊 Market data (cascading fallback)"]
        TI[Tiingo] --> YF[yfinance] --> SQ[Stooq]
    end

    subgraph Offline["🧪 Offline ML pipeline (Colab)"]
        DS[dataset.py] --> MD[model.py<br/>multi-modal transformer] --> TR[train.py<br/>+ ONNX export]
    end

    Client -->|JSON over HTTPS| API
    API --> Data
    CAL --> DB
    TR -.->|ships model.onnx| ML
```

---

## API reference

The core endpoints are **stateless** pure computations; only the ledger touches a
store. All are per-IP rate-limited.

| Endpoint | Method | Description |
|---|---|---|
| `/api/backtest` | POST | Full backtest — walk-forward, Kelly, costs, skill test, Monte Carlo, DSR, Fama-French, **regime-conditional** breakdown |
| `/api/compare` | POST | Run every strategy on the same inputs → ranked leaderboard |
| `/api/options/backtest` | POST | Backtest one options strategy (a preset or up to six custom legs, stock included) on one underlying |
| `/api/options/compare` | POST | Run all 20 preset options strategies (19 structures and the wheel) on the same underlying and window → ranked leaderboard |
| `/api/options/sweep` | POST | Robustness test: one strategy over 20 settings (days to expiry × exit rule), with PBO and a Deflated Sharpe |
| `/api/options/presets` | GET | The preset options strategies, grouped by leg count, each with what its backtest holds |
| `/api/predict` | GET | Multi-signal Predictor (price + earnings + sentiment); also logs the call to the forward ledger |
| `/api/predict/calibration` | GET | Out-of-sample reliability of the ML forecaster (reliability diagram + Brier/skill scores) |
| `/api/predict/ledger` | GET | The live append-only forward track record (lazily grades matured rows) |
| `/api/research/pead` | GET | Pooled post-earnings-drift event study with a beat-minus-miss t-test |
| `/api/research/datamine` | POST | Random-strategy sweep → Deflated Sharpe deflation (p-hacking demo) |
| `/api/research/cpcv` | POST | Combinatorially-Symmetric CV → Probability of Backtest Overfitting (route name kept for compatibility) |
| `/api/research/cost-sensitivity` | POST | Cost-sweep: net-return decay + break-even cost vs. buy-and-hold |
| `/api/scan` | GET | Live Signal Scanner: current stance of every strategy + ML per ticker |
| `/api/regime` | GET | Detect the current market regime from live SPY data |
| `/api/portfolio/optimize` | POST | Markowitz efficient frontier (optional Ledoit-Wolf shrinkage) |
| `/api/ml/info` | GET | ML model status, architecture, train/val/test metrics, thresholds |
| `/api/validate_ticker` | GET | Check whether a ticker symbol exists |
| `/health` | GET | Health check (`{"status": "ok", "ml": "loaded"}`) |

<details>
<summary><b>Backtest request body</b></summary>

```json
{
  "strategy":        "dip_buyer",
  "tickers":         ["AAPL", "MSFT", "NVDA", "GOOGL", "TSLA", "JPM", "SPY"],
  "start_date":      "2023-01-01",
  "end_date":        "2024-01-01",
  "initial_capital": 100000,
  "walk_forward":    false,
  "risk_tolerance":  "moderate",
  "commission_pct":  0.0003,
  "slippage_pct":    0.0003,
  "use_markowitz":   false,
  "range_sizing":    false,
  "custom_rules":    null
}
```

For `"strategy": "custom"`, supply `custom_rules`:

```json
{
  "buy":  {"logic": "all", "conditions": [{"left": "rsi14", "op": "lt", "right": 30}]},
  "sell": {"logic": "any", "conditions": [{"left": "rsi14", "op": "gt", "right": 70}]}
}
```
</details>

---

## Tech stack

**Backend** — Python 3.11 · Flask 3.0 · pandas 2.2 · numpy 1.26 · scipy 1.13 (SLSQP
Markowitz) · onnxruntime 1.19 (ONNX inference) · psycopg2 (Postgres ledger) · gunicorn
22. Market data cascades **Tiingo → yfinance → Stooq**. All indicator maths (SMA, EMA,
RSI, MACD, ADX, Bollinger Bands) is implemented from first principles — no TA-Lib.

**Frontend** — vanilla HTML5 / CSS3 / ES2022 + Chart.js 4.4 (with the annotation
plugin). No React, no build step — open any `.html` in a browser.

**CI/CD** — GitHub Actions: `py_compile` syntax check, flake8 lint, **pytest (337
tests)**, and a database smoke test; a non-blocking pip-audit security job.

---

## Project structure

```
alphaglyph/
├── backend/                  (Flask API — stateless core + optional ledger store)
│   ├── app.py           REST API — 19 endpoints
│   ├── strategies.py    Signal generators + current-stance scanner
│   ├── backtest.py      Simulation — walk-forward, Kelly, costs, regime tagging + conditional split
│   ├── predictor.py     Multi-signal Predictor (price + earnings + sentiment blend)
│   ├── earnings.py      PEAD + YoY EPS-growth signal
│   ├── calibration.py   Out-of-sample reliability of the ML forecaster
│   ├── ledger.py        Append-only forward prediction record + lazy grading
│   ├── cpcv.py          Combinatorially-Symmetric CV (CSCV) → Probability of Backtest Overfitting
│   ├── costsweep.py     Transaction-cost sensitivity sweep + break-even solver
│   ├── pead.py          Pooled post-earnings-drift event study
│   ├── datamining.py    Random-strategy sweep (p-hacking demo)
│   ├── options_bt.py    Options strategy backtester — model-priced legs, rolls, costs
│   ├── portfolio.py     Markowitz efficient frontier + Ledoit-Wolf shrinkage (SciPy SLSQP)
│   ├── monte_carlo.py   Random-timing skill test + stationary block-bootstrap fan chart
│   ├── stats.py         PSR, Deflated Sharpe Ratio, Fama-French 3-factor OLS
│   ├── regime.py        Regime detection (ADX, BB Width, realized vol)
│   ├── ml_runtime.py    ONNX inference (lazy load, graceful degrade)
│   ├── ml_features.py   Multi-modal feature frames (price + macro + news)
│   ├── features.py      Indicator engineering — from scratch
│   ├── risk.py          Risk profiles: trailing stop, Kelly caps, daily limits
│   ├── database.py      SQLite/Postgres layer (backs the ledger)
│   └── tests/           395 tests, fully offline
├── ml/                       (offline training — Colab, not on the server)
│   ├── dataset.py · model.py · train.py   (12y dataset · transformer · ONNX export)
├── frontend/                 (vanilla HTML/CSS/JS + Chart.js — green dark theme)
│   ├── index.html · backtest.html · options.html · predict.html
│   ├── screener.html · portfolio.html · research.html
│   └── style.css · config.js · app.js · options.js
├── .github/workflows/   ci.yml · forward-ledger.yml · static-api.yml · options-quotes.yml
└── render.yaml · .flake8 · .env.example · README.md
```

---

## Setup

```bash
# 1) Clone
git clone https://github.com/Danny-397/Alphaglyph && cd Alphaglyph

# 2) Install backend deps
pip install -r backend/requirements.txt

# 3) Run the API (no keys required; creates the ledger table automatically)
python backend/app.py                      # → http://localhost:5000  (health: /health)

# 4) Serve the frontend (any static server avoids CORS issues)
python -m http.server 3000 -d frontend     # → http://localhost:3000

# 5) Run the tests (fully offline, deterministic)
cd backend && pytest -q                    # 337 passing
```

No API keys or brokerage account are needed. A free [Tiingo](https://www.tiingo.com)
key is optional but recommended — yfinance/Stooq are heavily rate-limited from cloud
IPs, while Tiingo's free tier is reliable from anywhere.

### Environment variables (all optional)

| Variable | Purpose |
|---|---|
| `TIINGO_API_KEY` | Primary market-data source (recommended for production) |
| `DATABASE_URL` | Postgres connection string — makes the **forward ledger survive redeploys** (SQLite used if unset) |
| `PORT` | Flask port (default 5000) |
| `CORS_ORIGINS` | Allowed origins (default `*`; set to your Vercel URL in prod) |
| `KEEPALIVE` | `1` turns on a weekday 09:00-16:30 ET self-ping that keeps the instance awake. Off by default: it uses about 205 of Render's 750 shared free hours a month |
| `KEEPALIVE_SECONDS` | Self-ping interval when `KEEPALIVE=1` (default 600) |

---

## Deployment

- **Backend → Render** — new Web Service, root directory `backend/`, start
  `gunicorn app:app`. `render.yaml` configures it automatically; no persistent disk is
  required to run, but set `DATABASE_URL` (free Neon/Supabase Postgres) if you want the
  ledger to accrue across redeploys.
- **Frontend → Vercel** — root directory `frontend/`, no build step; point
  `frontend/config.js` (`window.RENDER_URL`) at your Render API URL.
- **`workers = 1`** keeps the in-process cache, rate limiter, and (opt-in) keep-warm thread
  coherent; the free instance self-pings `RENDER_EXTERNAL_URL` every ~10 min so it
  stays warm without an external uptime service.

---

## Mathematical background

<details>
<summary><b>Expand the formulas & references</b></summary>

**Kelly Criterion** — `f* = (b·p − q) / b`, `b = avg_win/avg_loss`, `p = win_rate`.
Half-Kelly in practice; falls back to fixed sizing under 10 closed trades.

**Probabilistic Sharpe Ratio** — `PSR(SR*) = Φ[(SR_hat − SR*)√(T−1) / √(1 − γ₃·SR_hat + (γ₄−1)/4·SR_hat²)]`.
Corrects for skewness (γ₃) and kurtosis (γ₄). *López de Prado (2014), "The Deflated Sharpe Ratio."*

**Deflated Sharpe Ratio** — PSR where `SR* = E[max Sharpe | N strategies]`, scaled by
`√(252/T)`. A DSR > 95% means the best of N is unlikely to be the luckiest.

**Probability of Backtest Overfitting (CSCV)** — split T rows into S groups; over every
choice of S/2 as in-sample, pick the best-Sharpe variant, find its OOS rank
ω = rank/(N+1), logit λ = ln(ω/(1−ω)); **PBO = P(λ ≤ 0)**. Purge/embargo the block
seams. *Bailey, Borwein, López de Prado & Zhu (2014).*

**Ledoit-Wolf shrinkage** — `Σ̂ = δ·μI + (1−δ)·S` with the analytically optimal
intensity δ that minimises expected Frobenius loss. *Ledoit & Wolf (2004), "Honey, I
Shrunk the Sample Covariance Matrix."*

**Fama-French 3-factor** — `R_p − R_f = α + β_mkt(R_m−R_f) + β_smb·SMB + β_hml·HML + ε`,
OLS via `numpy.linalg.lstsq`; |t| > 2 ≈ significant. *Fama & French (1993).*

**Markowitz** — `min wᵀΣw` s.t. `Σw = 1, w ≥ 0`; max-Sharpe minimises
`−(wᵀμ − r_f)/√(wᵀΣw)` via SLSQP. *Markowitz (1952).*

**Random-timing permutation test** — 1,000 schedules long the benchmark on a random
`k = round(exposure·T)` days; the statistic is the strategy Sharpe's percentile rank in
that null. Related: *Masters (2018).*

</details>

---

## Methodology & honest limitations

Backtesting is easy to get wrong in ways that flatter the result. Here is what this
engine does — and, just as importantly, what it does **not** claim.

- **The ML model is roughly a coin flip (test AUC ≈ 0.51).** Not a bug to hide —
  next-week direction is close to unpredictable. The value is the rigour of the
  evaluation (chronological 60/20/20 splits, out-of-sample gating, DSR, PBO), not an edge.
- **The shipped model is price-only, on purpose.** The architecture is multi-modal, but
  the committed checkpoint was trained with the macro/news blocks zero-filled (their
  entries in `ml_model_meta.json` have mean/std of exactly `0.0`). The modality ablation
  retrained it with them switched on and found no measurable gain, so it was not replaced.
  News covers only 57 of the 85 tickers, so a fuller news history could still change that.
- **The forward ledger resets on redeploy without `DATABASE_URL`.** Without a Postgres
  connection string it lives in ephemeral SQLite and is wiped whenever Render redeploys.
  Set `DATABASE_URL` for the track record to genuinely accumulate over time.
- **No look-ahead** — every signal at day *T* uses only data through *T*; verified by
  `test_backtest.py::TestNoLookahead` (truncating the future must not change a past trade).
  Rolling Kelly uses only trades that closed *before* the current date.
- **"Beats the market" is period-dependent.** Simple technical strategies frequently
  *underperform* buy-and-hold, especially in trends — which is exactly why the skill
  test, DSR, Fama-French, PBO, and cost-sweep exist: to ask whether a result is real.
- **The Monte Carlo fan chart is not a skill test.** A bootstrap of a strategy's own
  returns is centered on its actual result by construction; the random-timing permutation
  test is the one that asks "did this beat random?"
- **The portfolio optimizer is naive Markowitz** (historical-mean returns) unless
  Ledoit-Wolf shrinkage is enabled; weights are illustrative, not advice.
- **Fills are modelled at the daily close** with a flat commission + slippage per side;
  next-open fills, market impact, and partial fills are not modelled. The cost-sensitivity
  sweep exists precisely to show how much the result depends on that assumption.
- **Paper trading only — no real money, not financial advice.** Past backtested
  performance does not predict future returns.

---

## License

[MIT](LICENSE) — free to use, fork, and build on with attribution.

## Author

**Danny** — independent project demonstrating quantitative finance, statistical
inference, machine learning, and full-stack engineering. Concepts implemented from
scratch include Wilder's ADX / RSI / MACD, rolling Kelly sizing, the random-timing
permutation and stationary block-bootstrap tests, Probabilistic & Deflated Sharpe,
Combinatorially-Symmetric CV → PBO, Ledoit-Wolf shrinkage, and Fama-French 3-factor OLS.
</content>
</invoke>
