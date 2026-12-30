# AlphaGlyph — Technical Report

**A backtesting laboratory built to measure how much its own results should be believed.**

---

## Summary

Any strategy that looks good in a backtest looks good for one of two reasons: it
found something real, or it was the luckiest of the many variants that were tried.
The backtest itself cannot tell you which. That ambiguity is not a detail — it is
the central problem of quantitative finance, and most tooling ignores it entirely.

AlphaGlyph is a backtesting engine with the second question built in. It simulates
strategies on real historical prices, then subjects every result to the statistical
tests that quantify selection bias: the Probabilistic and Deflated Sharpe Ratios,
Combinatorially-Symmetric Cross-Validation for the Probability of Backtest
Overfitting, Fama-French factor decomposition, and a forward-only prediction ledger
that cannot be retroactively edited.

Pointed at its own strategy grid, the system reports a **72% probability of backtest
overfitting** (SPY, run 2026-08-01) — the in-sample winner lands in the bottom half
out-of-sample more often than not. That is the headline result, and it is a negative
one.

- 19 REST endpoints, 358 automated tests in CI
- Indicators implemented from first principles (SMA, EMA, RSI, MACD, ADX, Bollinger)
- Live at [alphaglyph.org](https://alphaglyph.org)

---

## 1. The problem: a backtest is a contaminated experiment

A backtest looks like an experiment, but it usually violates the rule that makes
experiments meaningful: the hypothesis is chosen after seeing the data.

The mechanism is simple. Suppose you test 42 variants of a moving-average strategy
and keep the one with the best Sharpe ratio. Even if none of the 42 has any genuine
edge, the *maximum* of 42 noisy estimates is systematically above zero. You will
always find a winner. Its in-sample Sharpe is not an estimate of its true
performance — it is an estimate of true performance *plus a selection premium*, and
nothing in the backtest separates the two.

The standard response is to report the winner's Sharpe ratio and move on. AlphaGlyph
treats that as the bug, and the rest of this report describes the instrumentation
built to measure it.

---

## 2. The demonstration: the Data-Mining Lab

Before arguing that selection bias is severe, the system demonstrates it on
strategies that are *known* to have no edge.

`backend/datamining.py` generates N random long/flat timing strategies on a real
price series. Each goes long on a random ~50% of days. By construction, none of them
contains any information about future prices — every one is a coin flip.

The lab then backtests all N, keeps the single best Sharpe ratio, and reports two
verdicts side by side:

| Verdict | What it assumes | Typical result |
|---|---|---|
| **Naive PSR** | the winner was the only strategy tried | often "significant" |
| **Deflated Sharpe** | N strategies were tried; corrects for it | "not significant" |

The gap between those two numbers is the entire lesson. The winning strategy is
100% luck — this is guaranteed by how it was generated — yet naive statistics
frequently call it significant. The expected maximum Sharpe of N noise strategies
is drawn on the histogram, and the winner sits exactly where chance predicts.

This is the argument the rest of the system is built to act on: **a Sharpe ratio is
meaningless without knowing how many were tried to find it.**

---

## 3. Probabilistic and Deflated Sharpe Ratios

Implemented in `backend/stats.py`, following López de Prado (2014).

### 3.1 PSR

The naive Sharpe ratio assumes returns are normal and the sample is large. Financial
returns are neither — they are skewed and fat-tailed, which makes the Sharpe estimate
noisier than it appears. PSR returns the probability that the *true* Sharpe exceeds a
benchmark, correcting for both:

```
PSR(SR*) = Φ[ (SR̂ − SR*) · √(T−1) / √(1 − γ₃·SR̂ + (γ₄−1)/4 · SR̂²) ]
```

where γ₃ is skewness and γ₄ raw kurtosis. Since SciPy reports *excess* kurtosis,
the implementation uses `(excess + 2)/4`, which is the same quantity. All Sharpe
values are held in daily units internally and converted only at the boundary — a
detail that is easy to get wrong and silently changes the answer.

### 3.2 DSR

The Deflated Sharpe Ratio is PSR with the benchmark raised to the Sharpe you would
expect from the luckiest of N independent trials:

```
SR*_annual = E[max Z_k] · √(252 / T)
```

`E[max Z_k]` uses the standard Euler-Mascheroni approximation to the expected maximum
of N unit normals.

The `√(252/T)` scaling matters and is frequently omitted in third-party
implementations. The expected maximum is expressed in units of the *sampling
distribution* of the Sharpe estimate, whose width depends on how many observations
you have. Without rescaling for T, the deflation is applied at the wrong magnitude and
the test is miscalibrated. With `n_strategies = 1`, DSR reduces exactly to PSR against
a zero benchmark, which is the correct degenerate case and is asserted in the tests.

---

## 4. CSCV and the Probability of Backtest Overfitting

`backend/cpcv.py`. Method from Bailey, Borwein, López de Prado & Zhu (2017), via
Combinatorially-Symmetric Cross-Validation (CSCV). An earlier version of this report called it
CPCV, which is a different method: López de Prado's Combinatorial *Purged* CV builds many
backtest paths, while CSCV measures how often the in-sample winner fails out of sample. The
module and the `/api/research/cpcv` route keep the old name so existing links work.

### 4.1 The strategy grid

The grid is deliberately made of strategies people actually tune, not strawmen:

- **Trend-following** — long when fast SMA > slow SMA, else flat. Fast ∈ {5, 10, 15,
  20, 30, 40}, slow ∈ {50, 80, 100, 150, 200}, keeping only fast < slow → 30 variants.
- **Mean-reversion** — stateful RSI entry/exit: enter below a buy threshold, exit
  above 55. Period ∈ {7, 14, 21}, threshold ∈ {25, 30, 35, 40} → 12 variants.

**42 variants total.** Positions are shifted one day, so a decision made on the close
of day *t* is held over *t → t+1*. There is no look-ahead. The first 205 rows are
dropped to clear the longest indicator's warm-up.

### 4.2 The procedure

1. Build a T×N matrix of per-period returns, one column per variant.
2. Split the T rows into S contiguous groups (S even, clamped to 6–12; C(12,6) = 924
   combinations is the computational ceiling).
3. For every way of choosing S/2 groups as in-sample:
   - pick the variant with the best in-sample Sharpe, `n*`
   - find `n*`'s **rank** among all variants out-of-sample
   - ω = rank / (N+1); logit λ = ln(ω / (1−ω))
4. **PBO** = the fraction of splits where λ ≤ 0 — i.e. the in-sample champion lands in
   the bottom half out-of-sample.

A PBO near 0.5 means selection told you nothing at all.

### 4.3 Purging and embargo

Financial returns are serially correlated, so an in-sample block sitting immediately
adjacent to an out-of-sample block can leak its edge straight across the seam. The
implementation trims `embargo` rows from each end of every in-sample block — and
critically, **only** from the in-sample side. Trimming both would discard
out-of-sample data that is legitimately available and bias the result optimistically.

### 4.4 Degenerate columns

A variant that stays flat across an entire block has zero variance and therefore an
undefined Sharpe. These are assigned `-inf` so they can never be selected as the
in-sample champion, and are filtered out before the degradation regression, medians
and scatter. Silently letting a no-trade outcome count as a performance figure would
distort every downstream statistic — this is the kind of edge case that turns a
correct method into a wrong number.

### 4.5 What it also reports

- **Performance degradation** — OLS of OOS Sharpe on IS Sharpe. A slope well below 1
  means the in-sample edge mostly evaporates.
- **Probability of OOS loss** — how often the selected strategy actually loses money.
- Logit histogram, IS-vs-OOS scatter, and a split diagram for the interface.

### 4.6 Calibrated by simulation

Checking a formula on one worked example shows the code matches the paper. It does not show
the statistic does its job. `backend/tests/test_stats_calibration.py` checks the property each
statistic exists for, on simulated data where the right answer is known (seeded, two years of
daily returns):

| Check | Should be | Measured |
|---|---|---|
| PSR at 95% calls pure noise significant (normal returns, 2,000 draws) | about 5% | **5.05%** |
| Same, fat-tailed returns (Student-t, 4 df) | about 5% | **5.1%** |
| Best of 20 noise strategies: PSR calls the winner significant | often (selection bias) | **63%** |
| Best of 20 noise strategies: DSR calls the winner significant | under 5% | **0.5%** |
| PBO when all 30 strategies are noise | about 0.5 | **0.49** |
| PBO when one of 30 has a real edge (Sharpe ≈ 2.4) | near 0 | **0.07** |

The middle rows are the reason the Deflated Sharpe Ratio exists: picking the best of 20 coin
flips and testing it as if it were the only one fools the plain test most of the time. DSR is
conservative here, because it tests against the *expected* best of N. To make the simulation
possible, PBO's core was split from the price-driven grid into `pbo_from_matrix`, which
accepts any matrix of strategy returns.

---

## 5. Factor decomposition

A strategy can post real returns and still have no alpha, if it is merely capturing
well-known risk premia that a passive factor ETF sells for a few basis points.
`fama_french_decomposition` regresses daily excess returns on the three Fama-French
factors:

```
R_p − R_f = α + β_mkt(R_m − R_f) + β_smb·SMB + β_hml·HML + ε
```

and reports Jensen's alpha annualised, factor loadings, R², and per-coefficient
t-statistics. Factors are the real daily series from Ken French's data library, not
a proxy.

**An engineering note worth recording:** this test kept intermittently reporting
"n/a" in production. Two causes, both environmental rather than statistical — Ken
French had moved the file from `/data_library/` to `/ftp/`, and Dartmouth blocks the
default `python-requests` user agent from some cloud IPs. The fix was a browser-like
UA, both URLs tried in order, retries with backoff, and a disk cache of the last good
copy as an offline fallback. A statistical test is only as reliable as its data
pipeline, and this one was failing for reasons that had nothing to do with
statistics.

---

## 6. Calibration and the forward ledger

Two components address a claim the backtest cannot make: whether the forecaster's
*probabilities* are honest.

**`calibration.py`** — the model emits statements like "~58% chance of an up move."
A forecaster is well-calibrated when, across every day it said 60%, the market
actually rose about 60% of the time. Predictions are binned into deciles to produce a
reliability diagram and scored with Brier score and log loss, each against a
"always predict the base rate" baseline so the number means something.

**`ledger.py`** — the harder test. Every directional call is written to an
append-only table *at the moment it is made*, with price, p_up, direction and horizon.
Once the horizon elapses, the row is graded against what actually happened. **Nothing
is ever edited or deleted.** The resulting hit rate and Brier score are a genuine
forward record that cannot be retro-fitted.

Calibration measures the model on historical out-of-sample data already in hand; the
ledger measures it on the future, one real day at a time. Grading is lazy — a plain
GET matures any elapsed rows, so the record stays current without a cron job.

**The live ledger turned out not to accrue.** After three months it held three graded
calls. The backend runs on Render's free tier with no database configured, so the table
lived in a SQLite file on an ephemeral disk that every redeploy wiped, and it only
recorded predictions a visitor happened to ask for. A forward record that resets is not
a forward record.

**So the forward record now lives in git** ([`tools/forward_ledger.py`](../tools/forward_ledger.py),
run by `.github/workflows/forward-ledger.yml`). Every trading day near the close, the live
Predictor is asked about a fixed basket of ten tickers (SPY, QQQ and eight large caps), and
each call is appended to `frontend/data/forward_ledger.csv` and committed. Calls whose
horizon has passed are graded against the first close on or after the due date and filled
in once. The commit history is the audit trail: each call sits in a commit dated before its
outcome existed. The first scheduled runs started about three hours late, and a logging
window that closed at 16:15 ET would have recorded nothing. Calls are now accepted from
15:15 ET until midnight New York time, priced at that day's close, which is still days
before the outcome. A third, later schedule is a backup. Both records grade with the same rules
([`track_record.py`](../backend/track_record.py)), and `/health` now reports which database
the live ledger is using.

**Note, December 29, 2026:** some calls were made with out-of-date earnings reports.
Between November 6 and 27, 68 calls on AAPL, MSFT, AMZN, GOOGL and NVDA used a saved file
from October 25 that was missing the company's newest report, and 35 of them, mostly AMZN
and GOOGL, would have been different with it. On December 21, the calls on the eight
individual stocks used reports from spring 2025 returned by an old data library; with
current reports, AMZN and TSLA would have been neutral and META bearish. The saved file
was updated on December 1 and the library on December 29, and every call stays exactly as
logged, with none removed from the results because of this.

---

## 7. Results

> **Reproduce before citing.** CSCV runs live against a rolling window of fetched
> price data, so PBO is a function of the window it was run on. Every figure below
> carries the date it was produced.

**CSCV on SPY — 42 variants, 10 groups, 252 splits, 1,050 rows after warm-up,
embargo 5. Run 2026-08-01:**

*Reproducible from committed data:* the window this run used (SPY closes,
2021-08-02 → 2026-07-31) is committed at
`docs/data/SPY_close_2021-08-02_2026-07-31.csv`, and `python tools/pbo_snapshot.py`
recomputes every figure in this table from it, through the same `cpcv_from_prices` the
live endpoint calls. Re-downloading the same dates would not be the same data: Yahoo
revises adjusted closes as later dividends are paid.

| Metric | Value | Reading |
|---|---|---|
| Probability of backtest overfitting | **72%** | selection is worse than a coin flip |
| Median in-sample Sharpe | **1.26** | looks like a good strategy |
| Median out-of-sample Sharpe | **0.65** | ~52% of the edge survives |
| IS→OOS degradation slope | **−0.59** | see below |
| Probability of OOS loss | **5%** | it rarely *loses* money |
| ML forecaster test AUC | **≈0.51** | a coin flip on next-week direction |

### The window-dependence is itself a result

An earlier run of the identical procedure reported **PBO 63%** with **~38%** Sharpe
retention. This run reports **72%** and **~52%**. Same code, same grid, same ticker —
a different rolling window.

That instability is not a defect in the measurement; it is the measurement working.
A single PBO number is a statement about one window, and anyone quoting it as a fixed
property of a strategy has made the same category error the metric exists to catch.
This report therefore dates every figure.

### The degradation slope is negative

The regression of out-of-sample Sharpe on in-sample Sharpe has a slope of **−0.59**.
A slope near 1 would mean in-sample performance predicts out-of-sample performance; a
slope near 0 would mean it predicts nothing.

A *negative* slope means the relationship is inverted — across these splits, the
variants that looked best in-sample tended to do **worse** out-of-sample. Selecting
on in-sample Sharpe was actively worse than selecting at random.

### What the 5% OOS-loss rate means

Worth stating precisely, because it is easy to over-claim. The selected strategy loses
money out-of-sample only about 5% of the time. The failure is not that these
strategies are ruinous — it is that **choosing among them on in-sample performance
does not identify the good ones.** The money is mostly fine; the selection procedure
is what's worthless.

**The one clean positive, with its conditions:** a dip-buying strategy on AAPL/MSFT
from 2021-01-01 to 2024-01-01 returned **+21.6%** in ranging markets against SPY's
**+5.6%** over the same days — an excess of +16.1 percentage points. Both conditions are
load-bearing. The regime one is the obvious one; the window is the other: extending the
run to 2025-01-01 shrinks the ranging-market excess to **+3.6** points, because 2024's
ranging days rewarded simply holding the index. It is not a claim that the strategy
works in general. (Rerun on 2026-10-27; the July figures, +21.8% vs +5.6%, differed
only by data revisions.)

The AUC of 0.51 is worth stating plainly. The machine-learning forecaster, which took
the most work to build, cannot predict next-week direction. It is reported at 0.51
rather than quietly dropped, because a system whose entire premise is honest
measurement does not get to hide its own null results.

### A modality ablation: do macro and news inputs help?

The forecaster is a transformer over 60-day windows with three input blocks: price
features, macro series from FRED, and GDELT news tone. The shipped checkpoint had been
trained with the macro and news blocks zero-filled, so the multi-modal design had never
been tested. The ablation (`ml/ablation.py`, output in `ml/ablation.json`) retrains the
same architecture, with the same splits and early stopping, on three input sets: price
only, price + macro, and all three. Each is trained from three seeds, and the seeds'
probabilities are averaged. An L2 logistic regression on the last day's 13 features is
the baseline a deep model has to beat.

Training data runs to 2020-12-23 and validation to 2023-11-29, with a 10-day purge at
each boundary. Every figure below is on the test split after that: 85 tickers, 5-day
direction, 60,945 windows, 54.2% of them up. Nothing was tuned on it. Uncertainty comes
from a moving-block bootstrap over test dates (20-trading-day blocks, 1,000 resamples),
not over rows. The 85 tickers on one day share a market and the 5-day labels overlap,
so resampling rows would make every interval far too narrow. Arms are compared on the
same resampled dates. News tone is lagged one day, because GDELT buckets by UTC day and
a same-day value would leak. It was found for 57 of the 85 tickers, which is 67% of test
windows.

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

Three findings, all null:

1. **Neither extra input helps.** Every paired difference is under 0.01 AUC, and every
   interval spans zero.
2. **The transformer does not beat a linear model.** The logistic regression has the
   highest test AUC (0.513), though not by a margin the intervals can tell apart.
3. **Validation chose the worst arm.** Price + macro had the highest validation AUC and
   the lowest test AUC. With differences this small, picking on validation is
   close to picking at random, which is the selection problem of §4 in miniature.

The rule for this experiment was set before it ran: report the result whatever it is,
and replace the shipped model only if validation picked a different input set *and* its
test interval was clear of the current model's. Neither held, so the shipped model, the
price-only network, is unchanged.

---

## 8. Limitations

- **PBO is window-dependent.** A single PBO figure describes one data window and one
  grid. It is not a universal constant.
- **The grid is only two strategy families.** Trend and mean-reversion are
  representative of what retail practitioners tune, but a wider grid could produce a
  different number.
- **CSCV assumes reasonably comparable variants.** With a grid mixing wildly different
  exposure profiles, rank-based comparison is less meaningful.
- **Transaction costs are modelled, not measured.** Real fills, slippage and market
  impact are not simulated.
- **Option prices in the options backtester are modelled.** Black-Scholes-Merton with a
  fitted volatility level and skew, the real VIX term structure and trailing dividend yields;
  only short calls are assigned early. Checked against six Cboe strategy indices out of
  sample, it tracks them closely (monthly correlations 0.82-0.98, annual returns within
  1.9 points), but the level fitted on 2007-2015 is about 1.3 points a year generous on
  later years (§9.1). Single backtests also depend heavily on their start date (§9.4).
- **The forward record is young.** It accrues ten calls a trading day from November
  2026. Until it holds a few hundred graded calls, its hit rate and Brier skill are
  noise, and a single market regime dominates it.

---

## 9. Options strategy backtests

The options backtester extends the same question, whether an edge is real, to option
strategies. By default it holds one position at a time on one underlying: it opens the
legs, marks them to market at every close, closes on the first of expiry, a
days-before-expiry rule, a profit target, a stop loss, a short-delta level or the eve of an
earnings report, and opens the next position the same day. It can also open a new position
every N days alongside those still open, or run the wheel (§9.6). Units are sized
so that each position's worst case at expiry (or, for uncovered short calls, the loss on a
30% rally) uses at most a set share of the account. Idle cash earns the 3-month T-bill.
Expiries are the Friday nearest the chosen days to expiry by default (weekly options), or
the standard monthly expiry, the third Friday, as Cboe's indices use.

**Prices are modelled, and this is the central limitation.** No free source has
historical option quotes, so each leg is priced with Black-Scholes on that day's close.
Three choices set the prices, and §9.1 checks them against real option returns:

1. *Level.* For SPY, at-the-money implied volatility is 0.875 × the VIX. The VIX is a
   variance-swap rate that includes the skew, so 30-day at-the-money IV sits below it.
   Other tickers use their own 21-day realized volatility times the market's
   implied-to-realized ratio that day (clipped to 0.8-2.0), so their IV rises in fearful
   markets, as real IV does.
2. *Skew.* IV changes with standardized moneyness, by 0.175 per standard deviation on the
   put side and 0.325 on the call side, floored at 0.75 × at-the-money. An early version
   used the raw VIX with a mild symmetric skew and showed an SPY iron condor at a 26% CAGR
   over 2021-2025; the next used 0.40 on puts and 0.15 on calls. Both were wrong in ways
   §9.1 measured.
3. *Term structure.* IV at other maturities comes from the real VIX curve that day: the
   VIX9D, VIX, VIX3M and VIX6M give 9, 30, 93 and 183 days, interpolated linearly in total
   variance, and the same ratios are applied to every ticker. Before 2011, when the VIX9D
   starts, the short end falls back to a modelled slope, (T / 30 days)^β with β falling from
   about +0.10 in calm markets to below zero in panics. That slope was the first version
   of the term structure. Against the real curve it was right on average at 93 days (a
   mean ratio of 1.113 against 1.111) but too steep at 9 days (0.888 against 0.946), and
   it tracked the day-to-day shape loosely (correlations of 0.46 to 0.77).

**Dividends.** Options are priced on unadjusted prices with the trailing 12-month dividend
yield (Black-Scholes-Merton: Black-Scholes on the spot discounted by the yield), stock legs
are paid each dividend in cash on its ex-date, and a short call is assigned early the day
before an ex-date when the dividend is worth more than its remaining time value, which is
when real holders exercise. The buy-and-hold benchmark stays on total-return prices. Puts
are treated as European. An earlier version priced options on dividend-adjusted prices with
no yield, which lets calls finish in the money too often, since adjusted prices grow at the
total return.

**Splits.** Options trade the price that actually traded: Tiingo's unadjusted close, or
Yahoo's close multiplied back by every later split (Yahoo's "unadjusted" close is still
split-adjusted). On a split's ex-date every open leg is adjusted as the exchange adjusts
listed options: the strike divided by the ratio, the contracts multiplied by it. The first
version traded split-adjusted prices, which put NVDA at $6 in January 2020 instead of $240:
strikes on the wrong grid (a "30-delta" put came out 8% out of the money), a one-cent cost
floor that dwarfed the premium, and 183 contracts instead of 4. Fixing it alone moved a
2020-2024 NVDA cash-secured put from +465% to +420% and its costs from $24k to $18k.

**Earnings.** For single stocks the first version took implied volatility from the last 21
days of realized volatility, which makes options cheap before a report and rich for a month
after it, when the report-day jump sits in the window: the opposite of real chains. Now each
report's reaction day is found (after the close: the next day; before the open: that day),
ordinary volatility is measured without those days, and an option still open on a reaction
day carries the report's expected move as extra variance, σ² + E²/T, where E² is the mean
square of the previous eight reactions, so no reaction is known early. After the report it
drops out, which is the crush; the P&L split shows it as vega. An at-the-money 30-day AAPL
option goes from 25.0% to 28.7% the day before a report and back to 25.0% the day after.
Dates and report times come from Yahoo, or, where Yahoo is blocked (the server, GitHub's
runners), from a file of 105 optionable stocks back to about 2002, refreshed from a home
connection.

Calendars depend most on shapes no index checks (the term structure between two
maturities, at moving strikes), so they are the least reliable results: the SPY calendar
returns −9.2% a year on the window of §9.2. Every result in the UI carries a
"model-priced" banner and the volatility source.

### 9.1 Checked against real option returns

The model can be tested after all, because Cboe publishes the returns of real option
strategies as indices: the PutWrite index on Yahoo (daily closes from 1996) and five more
as CSV files on Cboe's site. Each is replicated in the backtester on SPY by its published
method, simplified: the same legs, rolled on the third-Friday monthly expiry and held to
it (the collar's three-month put is rolled monthly), one unit per 100 shares' worth of SPY
as the indices are sized, and no costs, since the indices have none.

**Fitted on 2007-2015 only.** The model's free settings were chosen on that window, each on
a grid, so that a replica's annual return matched its index: the volatility level against
the PutWrite index (5.90% against 5.91%, giving 0.875), then the put-side skew
against the put-protection index PPUT, whose puts are 5% out of the money, and the call-side
skew against the 30-delta buy-write index BXMD. Everything below is 2016-01-04 to
2026-11-06, which the fit never saw; BXM, CLL and CNDR were not used at all
(`tools/options_validation.py`, output in `frontend/data/options_validation.json`):

| Index | Strategy | Model | Real | Gap | Gap before the skew fit | Monthly correlation | If rolled weekly |
|---|---|---:|---:|---:|---:|---:|---:|
| PUT | sell a one-month at-the-money put | 9.4% | 8.2% | +1.3 | +1.3 | 0.97 | 0.87 |
| BXM | own the index, sell a one-month at-the-money call | 9.1% | 7.6% | +1.5 | +1.5 | 0.97 | 0.85 |
| BXMD | own the index, sell a one-month 30-delta call | 10.0% | 10.3% | −0.3 | +2.0 | 0.98 | 0.94 |
| PPUT | own the index, buy a one-month put 5% out of the money | 13.3% | 11.7% | +1.6 | −2.3 | 0.98 | 0.95 |
| CLL | own the index, buy a three-month put 5% below, sell a one-month call 10% above | 8.9% | 10.8% | −1.9 | −1.9 | 0.92 | 0.87 |
| CNDR | sell one-month 20-delta puts and calls, buy 5-delta wings | 1.2% | 0.8% | +0.5 | +4.4 | 0.82 | 0.47 |

The gaps are the model's annual return minus the real index's, in points. Monthly returns
correlate at 0.82 to 0.98, and annual returns are within 1.9 points. Before the skew fit,
with 0.40 on puts and 0.15 on calls, protective puts were 2.3 points a year off, 30-delta call
writing 2.0, and the iron condor, which neither fit used, 4.4; the fit brought
those to +1.6, −0.3 and +0.5. The level fitted on 2007-2015, a window that includes 2008, is a little
generous afterwards: the PutWrite replica earns 1.3 points a year more than the index from 2016
on. The premium option sellers collected was not the same in the two periods, and the
docs report that rather than refit on the test window.

**The schedule matters more than the volatility model in a crash.** An earlier version
rolled the replicas every four to five weeks (weekly expiries nearest 30 days), which
drifts off the indices' third-Friday cycle. That version tracked far less closely (the last
column; the condor's correlation was 0.47) and seemed to understate crash months: the
PutWrite replica's worst month was −8.7% against the index's −13.4%. It looked like
the smooth volatility model missing a crash. It was the calendar: in March 2020 the day a
put was sold decided most of the loss. On the indices' own schedule the worst month is
−18.0%, now worse than the index's; most of the remaining difference is that the indices
settle at Cboe's opening quotation on the third Friday and the replicas at SPY's close,
and on 20 March 2020 the S&P 500 fell 5.2% between its open and its close. A crash-jump model would
have made the fit worse, so there isn't one.

The fitted settings absorb the average effect of the replicas' simplifications, so they
are effective values, not measurements of implied volatility. Cboe's files are used for
these figures only; the repository commits the derived results, not the files.

**Against real option quotes.** The indices check SPY strategies; they say nothing about
single stocks, or about any one strike. Tradeski's daily job now keeps the closing option
chains of twelve underlyings (`data/options-archive/` in the Tradeski repository), and
`tools/options_quotes_check.py` prices every quoted out-of-the-money contract with the
backtester's model on the same day: the same inputs `run()` uses, from `pricing_context`,
which a test pins to the backtest's own entry prices. Each contract's error is the model's
implied volatility minus the one the bid/ask midpoint implies, with the same rate and
dividend yield. On the first day, 2026-11-06, over 3,467 contracts:

| | Model minus market IV | Typical miss | Contracts |
|---|---:|---:|---:|
| SPY | +1.3 pts | 1.9 pts | 816 |
| QQQ | +3.9 pts | 3.9 pts | 657 |
| AAPL | −0.2 pts | 1.4 pts | 220 |
| MSFT, TSLA, AMZN | +9.2, +9.5, +10.9 pts | 9-11 pts | 795 |
| META, NVDA, GOOGL | −6.1, −6.1, −7.3 pts | 6-7 pts | 783 |
| All single stocks | +0.8 pts | 6.9 pts | 1,994 |

On SPY the model is about a point and a half of volatility rich, in line with the Cboe
check. On single stocks it misses by six to eleven points either way: a stock's own
implied volatility often sits far from its recent realized volatility times the market's
ratio, which is all the model knows. So single-stock backtests are much rougher than SPY's,
and the misses don't cancel within a stock. One day is a snapshot (the VIX was 25.6); the
job reruns after every close as the archive grows, and the Options page shows the current
figures.

**A report the prices hadn't reached.** Until 2026-11-18 the check never priced an upcoming
earnings report: `reaction_days` places each report on the trading day the price reacts, and
a report after the last close has no such day yet, so it was dropped. Every archived
contract counted as "not spanning a report" and was priced without the report's move (the
backtests themselves were unaffected: a past report's reaction day is in the prices).
`pricing_context` now estimates an upcoming report's reaction day from the calendar and
prices its move by the same rule as any other report. Over 2026-11-06 to 11-17, NVDA's 1,343
contracts spanning its 11-17 report are now flagged, and the honest split is: single stocks
miss by 6.0 points on expiries before their next report and by 16.2 points through one.

That second figure is one report: NVDA's was the only one inside the archive's expiries, and
NVDA's options were already 22 points under the market before it. Measured directly, the
market priced NVDA's report as a 7-9% move against the model's 4-5% (the mean square of its
last eight reactions). An earlier version of this section generalised that into "the market
prices a coming report more richly than past reactions"; a cross-section says otherwise.
`earnings_moves()` takes every single stock in Tradeski's nightly chains with a report between
two saved expiries and compares the move the market prices (the variance the first expiry
after the report carries beyond the last one before it) with the model's. On 2026-11-18,
across 13 stocks, the median ratio was 1.0 (0.80-1.21 for the middle half, 0.42 for MU to
1.73 for JPM): the model's earnings premium is right on average and wrong for individual
stocks, and a market-wide factor fitted on the other stocks, scored on each in turn, cut the
typical move error only from 1.8 to 1.7 points (better for 7 of 13). So the earnings model is unchanged; the check reruns
nightly and the Options page shows it.

**An opt-in factor per stock.** Most of a single stock's miss is a level the model doesn't
know: META's options trade well above its recent realized volatility times the market's
ratio. `calibration()` fits, per single stock, the median ratio of market to model IV over
near-the-money contracts (25-60 delta, 11-60 days, no report inside), on the first half of
the archived days, and scores it on the second half over every usable contract. On
2026-11-12 to 11-17 the typical single-stock miss fell from 6.0 to 4.4 points, but only 4 of 9
stocks improved: large, persistent gaps (META 14.2 to 7.4, GOOGL 12.6 to 7.0, TSLA 5.6 to 4.0)
shrink, while stocks the model already priced well (AAPL, MSFT, JPM, RDW) get slightly worse.
Index funds got worse too, so they are left out. Eight days can't say whether a stock's
premium held over a five-year backtest, so the factor is off by default; ticking "Match
recent real quotes" applies it (refit on every archived day), and the result shows the
default model's figures beside it. The gain didn't last for every stock: once the model's
own volatility caught up after the late-November swings, the factors fitted before them
overshot, and on 2026-11-27 to 12-24 the typical miss rose from 6.2 to 7.5 points (GOOGL 5.6
to 13.1, META 4.8 to 12.1). So the factor is unavailable for any stock whose later days it
made worse, rechecked at every run. It matters: META short puts 2021-2026 return +17.4% a
year with the default model and +39.6% with the factor of the first eight days (×1.39); long
calls +10.7% and −12.0%.

### 9.2 Results on SPY

On SPY over 2021-11-08 → 2026-11-06 (30 days to expiry, weekly expiries, default sizing
and costs):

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

On this window the covered call's stock legs were paid $5.8k in dividends and one short
call was assigned early. Handling dividends properly moved results more than the yield
alone would suggest: the covered call from +8.3% to +5.3% a year and the iron
condor from +1.7% to −10.1%. Most of that is not the dividend; it is the schedule. One early
assignment, in June 2023, closed the condor at a loss and moved every later roll by a week,
and §9.4 shows how much a week's shift alone does.

None beat buy-and-hold on return in a window where SPY rose 67%. The cash-secured put
earned three-fifths of the market's return with two-fifths of its drawdown; the straddle paid theta every
month. The tests check the parts that do not depend on the volatility model: Black-Scholes
against a textbook value and put-call parity, expiries on Fridays, delta strikes, offsets
that always form a spread, the capital rule for each structure, no look-ahead (changing
later prices leaves the first trade unchanged), costs that only ever lower the result, and
an exact accounting identity: final equity equals starting capital plus the sum of every
trade's P&L.

### 9.3 Where the P&L comes from

A return figure doesn't say what earned it. Each day a position is open, the backtester
splits its change in value with the previous close's Greeks: delta × the price move,
½ gamma × the move squared, theta × the days elapsed, and, for each leg separately, vega ×
the change in that leg's own implied volatility (legs move by different amounts because
of the skew and the term structure). What the Taylor expansion misses is reported as
"other": higher-order terms, rate moves, and above all the last days before expiry, when
the Greeks change fastest. By construction the parts add to each trade's P&L, and with
commissions, spreads and interest on idle cash they add to the account's (both are tested).

On the same SPY window:

| Strategy | Direction (delta) | Size of moves (gamma) | Time decay (theta) | Volatility (vega) | Other | Costs | Interest | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cash-secured put | +$19.8k | −$48.1k | +$48.8k | −$1.8k | +$0.0k | −$0.6k | +$23.6k | **+$41.7k** |
| Covered call | +$20.2k | −$43.7k | +$42.8k | −$4.9k | +$8.7k | −$3.8k | +$4.3k | **+$29.4k** |
| Iron condor | −$33.3k | −$126.7k | +$110.0k | −$20.3k | +$17.7k | −$4.2k | +$15.2k | **−$41.6k** |
| Long straddle | −$25.5k | +$235.1k | −$257.3k | +$9.2k | −$15.2k | −$5.3k | +$15.7k | **−$43.4k** |

Three readings the headline returns hide. The cash-secured put's +$41.7k includes
$23.6k of T-bill interest on its collateral, 57% of the total: much of what
put-selling "earns" is the cash yield, which a buy-and-hold comparison doesn't separate.
The iron condor collected $110.0k of time decay and gave back
$126.7k on large moves. And the straddle shows the long-volatility bargain: big moves
paid $235.1k, and time decay took $257.3k.

### 9.4 Is an options edge real?

The options lab is a new way to fool oneself, and the tools of §3 and §4 apply to it
directly. They run on the options backtester's daily excess returns.

**The leaderboard is 20 tries.** "Compare all strategies" runs every preset and ranks
them, which is a selection from 20. On the SPY window, the luckiest of 20 strategies with no
edge would show a Sharpe near 0.85 by chance. The best row, the iron butterfly with a
Sharpe of 0.61 and a PSR of 91% on its own, has a Deflated Sharpe of 29% once judged as
the best of 20. No row comes near 95%, and the leaderboard shows the deflated figure next to
each Sharpe.

**Settings are tries too.** Options traders tune days to expiry and exit rules. The
robustness test reruns one strategy at 7, 14, 30, 45 and 60 days, each held to expiry,
closed at 50% profit, closed halfway to expiry, or stopped at a 100% loss: 20 backtests. It
deflates the best setting's Sharpe for 20 tries and runs the CSCV procedure of §4 on the
20 return streams (10 groups, 252 splits). On SPY, 2021-11 to 2026-11:

| Strategy | Best of 20 settings | Its Sharpe | Deflated Sharpe | PBO | Best setting loses out of sample |
|---|---|---:|---:|---:|---:|
| Cash-secured put | 14 days, close halfway to expiry | 0.89 | 53% | 54% | 12% of splits |
| Covered call | 60 days, hold to expiry | 0.52 | 23% | 5% | 14% |
| Iron condor | 60 days, take 50% profit | 0.35 | 13% | 41% | 79% |
| Long straddle | 7 days, hold to expiry | 0.13 | 5% | 27% | 77% |

No best setting reaches 95%. A low PBO says the ranking of settings holds up from one half of
history to the other; a Deflated Sharpe below 95% says the best Sharpe is no more than 20
tries of luck would produce. The cash-secured put's weekly setting with a stop has the
best Sharpe (0.89) and a low PBO (54%), but a Deflated Sharpe of 53%; it is also
where the model is least tested, with weekly options and a stop checked once a day at the
close. These PBO figures move with the window as §7 found for stocks: ending the same test
two days later, on 2026-11-08, puts the iron condor's PBO at 41% rather than
41%. A pass on either test would check the selection, not the prices, so the page
says a pass is a reason to test with real quotes, not proof of an edge.

**Start dates are tries nobody chooses.** A strategy that rolls monthly opens its positions
on different days depending on where the test happens to start. The robustness test also
reruns your settings from five start dates a week apart, with the same end date. On SPY:
the cash-secured put returns between +4.5% and +7.3% a year, the covered call between
+4.8% and +8.4%, and the iron condor between −13.7% and +2.2%. A 16-point spread from the
start date alone means a single condor backtest says very little; it is the same lesson as
the roll schedule in §9.1, from the other side.

Two engineering notes. A robustness test is 25 full backtests in one web request, so the
delta-strike search, which priced all 201 candidate strikes for every new position, now
bisects (|delta| is monotone in the strike) and then compares the neighbouring strikes;
results are identical to the full search (tested on 300 random cases), and runs are about
2.5 times faster. Even so, a five-year sweep takes about a minute on the free hosting tier, so
sweeps are limited to five years of history to stay inside the server's request time.

### 9.5 Entry rules, and how much of a result is the model

**Entry rules.** A position can be made to open only when the VIX is in a range, when the
underlying's IV rank (today's implied volatility against its past year) is in a range, or
when the underlying is above or below its 200-day average. The rules gate entries only;
a position that is open when a rule stops passing runs to its own exit. On the SPY window,
no rule improved the plain cash-secured put:

| Cash-secured put, only when… | CAGR | Sharpe | Max drawdown | Days allowed |
|---|---:|---:|---:|---:|
| (no rule) | +7.3% | 0.46 | −9.5% | 100% |
| the VIX is 20 or higher | +6.8% | 0.41 | −8.7% | 33% |
| the VIX is below 20 | +4.6% | 0.11 | −11.4% | 67% |
| IV rank is 50 or higher | +4.8% | 0.13 | −12.6% | 49% |
| SPY is above its 200-day average | +5.8% | 0.25 | −12.8% | 77% |
| SPY is below its 200-day average | +4.5% | 0.09 | −11.4% | 23% |

The closest was selling only when the VIX is 20 or higher, which kept a Sharpe of
0.41 against 0.46 in 33% of the days. Each rule is also one more try in the
sense of §9.4.

**Model sensitivity.** Every backtest is rerun three more times with the volatility model
changed: implied volatility 10% lower throughout, 10% higher, and without the skew.

| Strategy | As run | IV 10% lower | IV 10% higher | No skew |
|---|---:|---:|---:|---:|
| Cash-secured put | +7.3% | +5.5% | +10.1% | +5.8% |
| Covered call | +5.3% | +4.1% | +8.3% | +9.8% |
| Iron condor | −10.2% | −14.2% | +6.2% | +14.1% |
| Long call | −1.4% | +10.4% | −9.7% | −1.3% |
| Long straddle | −10.8% | −2.2% | −16.2% | −11.2% |

A 10% error in the volatility level is worth more than most of the differences between
strategies: it moves the iron condor between −14.2% and +6.2% a year and the long call
between −9.7% and +10.4%. Short-premium returns are, roughly, the gap between implied and
realized volatility, and a 10% shift in implied volatility is a large share of that gap.
This is why §9.1 matters: the indices pin the level to a point or so a year of returns,
which is an error of a few percent in volatility, well inside 10%. The skew column shows
why the skew fit mattered: without a skew, the covered call and the condor look far better
than with it. Each result shows the range next to its headline, flagged when it spans five
points or more.

### 9.6 The wheel, staggered positions and earnings

**The wheel.** Sell a 0.30-delta put; if it expires in the money, the shares are bought at the
strike and a 0.30-delta call is sold on them every cycle until they are called away, and then
puts start again. Shares carried from one call to the next change hands without a trade, so
without slippage; dividends and early assignment before ex-dates apply. Entry and earnings
rules gate the puts; once assigned, a call is always sold. With default settings:

| 30 days to expiry | The wheel | Cash-secured put | Buy and hold |
|---|---:|---:|---:|
| SPY 2018-2024: CAGR, Sharpe, max drawdown | +7.7%, 0.50, −22.2% | +5.2%, 0.33, −22.1% | +13.7%, 0.63, −33.7% |
| AAPL 2019-2024 | +19.0%, 0.94, −20.5% | +18.9%, 1.32, −13.9% | +37.4%, 1.10, −31.4% |
| NVDA 2020-2024 | +30.1%, 1.05, −48.7% | +38.5%, 1.51, −24.1% | +87.5%, 1.39, −66.3% |

On SPY the wheel was assigned 12 times and called away 12 times, and holding the shares
between paid. On the two stocks that rose fastest it did the opposite: the shares were
called away below where the stock went, and the puts alone had the better Sharpe. Neither
came near holding the stock.

**Staggered positions.** One iron condor at a time can make a whole backtest hinge on a few
roll dates (§9.4). Opening a new one every week, each with a smaller share, keeps about the
same capital at risk but spreads the dates. SPY 2018-2024, 45 days to expiry, closed at 21
days or 50% profit:

| Iron condor | CAGR | Sharpe | Max drawdown | Capital at risk | Positions |
|---|---:|---:|---:|---:|---:|
| One at a time, 10% each | −9.9% | −1.17 | −55.1% | 9.4% | 128 |
| A new one each week, 3% each (up to 4 open) | −3.0% | −0.67 | −25.7% | 7.9% | 361 |
| A new one each week, 10% each | −16.6% | −0.60 | −75.5% | 28.1% | 361 |

The ladder halved the drawdown at the same capital at risk; at the same share per position
it simply tripled the exposure. Still, none of them made money.

**Closing on delta.** Closing a short strangle once a short option's delta reached 0.50, 0.40
or 0.30, and opening a fresh one the same day (a roll), lowered the SPY return from +3.7% a
year to +1.6-2.0% and the Sharpe from 0.32 to below zero: it sold the losers at their worst
and paid the spread again.

**Earnings.** An AAPL short strangle over 2019-2024 (30 days, 50% of the account):

| Earnings rule | CAGR | Sharpe | Max drawdown | Positions |
|---|---:|---:|---:|---:|
| Hold through reports | +3.3% | 0.17 | −7.8% | 77 |
| Skip positions that would hold through one | +1.8% | −0.12 | −10.0% | 68 |
| Close the day before a report | +1.7% | −0.13 | −10.3% | 92 |
| Only positions that hold through one | +3.2% | 0.22 | −6.5% | 24 |
| (before earnings were modelled) | +2.8% | 0.08 | −7.3% | 77 |

Avoiding reports cost more than it saved here, but this is the model's assumption showing,
not a finding: each report is priced at the size of the stock's past reactions, so on
average it is fair, and the result turns on whether real chains price reports richer than
that, which free data cannot check.

---

## 10. Reproducing

```bash
git clone https://github.com/Danny-397/Alphaglyph
cd Alphaglyph/backend
pip install -r requirements.txt
pytest                     # 368 tests
python app.py              # http://localhost:5000
cd .. && node --test tests/js/*.test.cjs        # the page's link and CSV helpers
python tools/options_validation.py              # refit and recheck against Cboe's indices
```

Any options result can be reproduced from the page itself: "Copy link to this backtest"
puts every setting (strategy or custom legs, dates, sizing, exits, costs, entry rules,
expiries) in the URL, and opening the link reruns the same backtest. The trades, with each
one's P&L split by Greek, and the daily account values download as CSV files.

Architecture: the browser holds all UI state and the backend is a stateless compute
layer; the ML model is trained offline and shipped as a portable ONNX artifact. Data
resolves through a three-stage cascade — Tiingo, then yfinance, then Stooq — so a
single upstream outage does not take the system down.

---

## 11. References

1. Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. *The Probability of
   Backtest Overfitting.* **Journal of Computational Finance, 20(4), 39–70 (2017).**
   Circulated as an SSRN working paper from 2014; the 2014 date commonly cited refers
   to that preprint, not the journal publication.
2. Bailey, D. H., & López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting
   for Selection Bias, Backtest Overfitting and Non-Normality.* **Journal of Portfolio
   Management, 40(5), 94–107.**
3. Fama, E. F., & French, K. R. (1993). *Common Risk Factors in the Returns on Stocks
   and Bonds.* **Journal of Financial Economics, 33(1), 3–56.**

*Citations verified against publication records on 2026-08-01.*
