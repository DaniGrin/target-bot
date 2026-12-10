# target-bot

Paper money only. One question: **does any rule earn at least +10% every 2-3 months (or +5% every month)?**

72 arms, $10,000 each, in two markets:

* **crypto**, 45 arms: 28 coins, 4-hour bars from Kraken
* **etf**, 27 arms: 70 ETFs (indexes, sectors, bonds, commodities, currencies, leveraged), daily bars from Yahoo (adjusted)

State, curves and the log are committed back to this repo after every run. It all runs free on GitHub Actions (hourly
cron; GitHub delays runs, the bot catches up on every closed bar it missed).

Together with the other six repos (paper-bot, stock-orb-bot, swing-bot, news-bot, trend-bot, m15-bot; 28 accounts) that
makes **100 paper accounts under test**.

## What we already know (before any live data)

Searching 2-3 years of history for a rule that meets the target found **nothing that survives**:

* crypto, 12 classic rules, 1x and 3x: at most 28-40% of rolling 60-day windows reached +10%. Worst 60-day window -23% to -45%.
* crypto, 107 more variants chosen on 2023-09..2025-06 and judged on 2025-07..2026-11: the rule that looked best in
  training (51% of windows at +10%, +320%) went to 12% of windows and -21% in the test. Best of all rows on the test: 42%.
* ETFs, 310 variants chosen on 2012-2020 and judged on 2021-2026: no rule had 40% of windows at +10% in training with a
  drawdown better than -50%. Best in the test: 47%, on a leveraged ETF with an 80% drawdown.
* In hindsight the best coin always did +22% or more in every 60 days, so the target is reachable only by
  *predicting*, and nothing tested predicts.

So the arms below are **a spread of candidates to test going forward**, not proven edges. The ETF numbers carry
survivorship bias (leveraged ETFs that closed are missing; the "bull" list was chosen with hindsight).

## The population (chosen as a spread of families, not as a list of backtest winners)

| family | crypto | etf |
|---|---|---|
| Donchian breakout (20/40/80d, with and without the bank rule, 1x/2x) | 11 | 3 |
| momentum (time-series) | 5 | 5 |
| rotation into the strongest | | 5 |
| beta-hedged stat-arb | 3 | |
| mean reversion / dip buying / RSI2 | 9 | 3 |
| cross-sectional reversal | 6 | 2 |
| regime / trend filter on leveraged ETFs | 3 | 6 |
| low-vol, spike fade | 5 | |
| **controls**: BTC hold, equal-weight basket, SPY hold, TQQQ hold | 3 | 2 |
| **canary** (`meanrev_x3`, the rule the crypto search liked most; expected to fail) | 1 | |

The *bank rule* (`*_bank`): in every 60-day window, once equity is +10% go flat until the window ends; at -10% go flat too.

Costs 0.08% per unit of turnover. Perp funding is not modelled. Shorts are simulated.

## Backtest on the stored history (same code as the live bot)

`python backtest.py 2025-01-01` prints every arm. Result on 10 Dec 2026: **no arm meets the rule**; median arm has 21%
of its 60-day windows at +10%; 7 of 72 are above 50%, all of them ETF arms that rode the 2025-26 rally.

## How to judge it (decided now, so the goalposts cannot move later)

With 72 arms, some will look good by luck alone. So:

1. **Stage 1, six months of live data (checkpoint 10 June 2027).** An arm *qualifies* only if at least 80% of its rolling
   60-day windows are +10% or better, or at least 80% of its calendar months are +5% or better, **and** it does this in each
   3-month half separately, **and** its drawdown is no worse than -25%, **and** it beats its market's control.
2. **Count the qualifiers.** A couple of qualifiers out of 72 is what luck produces. The canary and the controls
   show how much luck there is.
3. **Stage 2.** Anything that qualifies is watched six more months, untouched, before it is trusted with more than paper.

## Files

`core.py` signals + paper account (shared by everything) · `bot.py` data + the live tick · `backtest.py` · `test_bot.py`
(no look-ahead for all 72 arms, chunked runs equal one pass, the bank rule, cost accounting, a full fake-exchange tick) ·
`bootstrap.py` (one-off crypto history build) · `data/` 4h bars per coin, `data/etf/` daily bars per ETF ·
`state_<arm>.json`, `curve_<arm>.csv`, `target_bot.log`.

```
python bot.py --once      one tick (what Actions runs)
python bot.py --dry       show what every arm wants right now
python bot.py --reset     put every arm back to $10,000 at the latest closed bar
python test_bot.py
```
