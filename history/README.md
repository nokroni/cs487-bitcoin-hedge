# Earlier protocol and data provenance

The [main replay](../reproduce.py) uses frozen inputs and runs from the repository root. This directory preserves the earlier study code and the records used to explain the original 50-week comparison. Its original paths are arranged under two subdirectories.

* [Original study programs](group_dro_project/studies/cs487_hedge/src) and [checks](group_dro_project/studies/cs487_hedge/checks) include the release calendar, feature construction, tuning, backtesting, bootstrap and independent checks.
* [Weekly supervised examples](research/studies/cs487_hedge/data01/derived/weeks.csv) give the release timestamp and last published long and short counts. The [hourly closes](research/studies/cs487_hedge/data01/derived/closes_hourly.csv) and [calendar](research/studies/cs487_hedge/data01/derived/release_calendar.csv) accompany them.
* [Tuning](research/studies/cs487_hedge/tune01/SELECTED01.json), [held-out weekly results](research/studies/cs487_hedge/test01/weekly.csv), [summary](research/studies/cs487_hedge/test01/RESULTS.json) and [worked example](research/studies/cs487_hedge/test01/worked_week.json) document the initial 2025 experiment. The split used the Tuesday label date. The later replay groups by the Wednesday decision date, so January 1, 2025 belongs in the replay's 2025 row. Its target was December 31, 2024.
* [Weekly fitting](research/studies/cs487_hedge/walkforward01/study.py), [release-window scoring](research/studies/cs487_hedge/horizon01/score.py), [sizing](research/studies/cs487_hedge/sizing01/compare.py) and [panel preparation](../study/analysis/prepare.py) show how the later inputs were assembled. The historical sizing helper uses a relative study path in this copy.

The preparation and historical pipeline scripts document the original process. Some expect the original research journal, historical raw responses, a separately frozen environment, scikit-learn or network access. Those dependencies are unnecessary for the offline replay. It uses the derived panel, which preserves the historical values and timing. External data providers can revise past observations.

## Data sources

- [CFTC Traders in Financial Futures, futures only](https://publicreporting.cftc.gov/Commitments-of-Traders/TFF-Futures-Only/gpe5-46if) and [publication calendar](https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm). The target is the leveraged funds' long count minus short count.
- [CME chapter 350](https://www.cmegroup.com/content/dam/cmegroup/rulebook/CME/IV/350/350.pdf) for the five-BTC futures multiplier.
- [Coinbase Exchange product candles](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles) for BTC–USD and ETH–USD. Candle opening timestamps are advanced by an hour to identify closes.
- The archived exploratory equity panel uses daily [SPY](https://finance.yahoo.com/quote/SPY/history/), [QQQ](https://finance.yahoo.com/quote/QQQ/history/) and [S&P 500](https://finance.yahoo.com/quote/%5EGSPC/history/) closes, and the CFTC E-mini S&P 500 series.

Python, NumPy and Jupyter support the paper and notebook. One original independent ridge check uses scikit-learn.
