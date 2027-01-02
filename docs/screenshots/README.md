# Screenshots

Captured from [alphaglyph.org](https://alphaglyph.org) in its current light design.
All but `verdict.png` are in the main README's **Screenshots** section:

- `backtest.png`: a finished backtest (the "Ride the trend" preset), its verdict and equity curve vs SPY
- `montecarlo.png`: the same run's Monte Carlo fan chart
- `verdict.png`: the same run's Validation tab (skill test, Deflated Sharpe, Fama-French)
- `scanner.png`: the Screener, with each strategy's stance on the watchlist
- `optimizer.png`: the efficient frontier, with the naive-mean caveat

To refresh them, with the README hero and demo GIF, run `python tools/capture_site.py`,
then update the numbers in the README's alt text. `python tools/make_og.py` redraws the
link preview.
