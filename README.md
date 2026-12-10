# target-bot

Paper money only. One question: **does any rule earn at least +10% every 2-3 months (or +5% every month)?**

172 arms, $10,000 each, in three markets:

* **crypto 4h**, 93 arms: 28 coins, 4-hour bars from Kraken
* **crypto 15m**, 10 arms: 19 coins, 15-minute bars from Coinbase (120 days stored, appended every run)
* **etf**, 69 arms: 70 ETFs (indexes, sectors, bonds, commodities, currencies, leveraged), daily bars from Yahoo (adjusted),
  plus VIX (Yahoo) and, for the overnight/intraday arms, the adjusted open prices

Side data: the Crypto Fear & Greed index (alternative.me, daily; a day's value is used only from the next day on).

State, curves and the log are committed back to this repo after every run. It all runs free on GitHub Actions (hourly
cron; GitHub delays runs, the bot catches up on every closed bar it missed).

Together with the other six repos (paper-bot, stock-orb-bot, swing-bot, news-bot, trend-bot, m15-bot; 28 accounts) that
makes **200 paper accounts under test**.

On 10 Dec 2026 the first 72 arms (below) were joined by 100 more (`lab.py`), 10 + 10 + 10 + 10 + 20 + 20 + 20:

| prefix | count | idea |
|---|---|---|
| `q15_` | 10 | what the 15-minute research taught: only slow trend on a 15m clock works, gate it by BTC regime, watch costs and weekends/sessions; one deliberate negative control (`q15_fade_control`) |
| `q4h_` | 10 | what the 4h research taught: trade only trending coins (ER/ADX), ATR trails with a limited give-back, volatile alts, inverse-vol sizing |
| `my_` | 10 | my own picks: gold/silver ratio, SPY-vs-TLT, VIX jump, ETH/BTC rotation, sector rotation, min-vol, credit regime, EM vs DM, Fear&Greed, ER-ranked coins |
| `wild_` | 10 | silly ideas (moon phase, prime days, random coins, yesterday's winner/loser, alphabet rotation). Several are **luck controls**: they show what no-information rules do |
| `web_` | 20 | documented anomalies and textbook rules found on the web: IBS, turn of the month, overnight drift, Faber 10-month average, Antonacci dual momentum, weekend effect, VIX rules, Turtles, sell-in-May, Mayer multiple, halving cycle |
| `near_` | 20 | web ideas close to what we learned: KAMA, Ichimoku, chandelier exits, multi-speed EMA, vol-scaled momentum, ADX/variance-ratio gates, Keltner/Bollinger, Parabolic SAR, squeeze, residual momentum, trend/mean-reversion hybrid |
| `win_` | 20 | well-known strategies with a long record: permanent portfolio, risk parity, 60/40 (control), asset-class rotation, Faber GTAA, paired switching, low-vol, sector 12-1, CTA 3-speed, Hedgefundie, TQQQ+VIX, Connors RSI2, Halloween, Santa |

Overnight/intraday arms (`web_overnight_*`, `web_intraday_spy`) pay a round trip every day (2 x cost x weight each bar).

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
For the 100 added arms (replay of 10 Dec, 15m arms only ~80 days): 8 of 172 arms are above 50% in total; no arm meets the 80% rule
except one 15m arm whose replay is only 80 days long (a handful of windows, not evidence). Several no-information `wild_` arms lose 90%+
(daily turnover costs alone eat ~40% a year), which is the point of having them.

## How to judge it (decided now, so the goalposts cannot move later)

With 172 arms, some will look good by luck alone. So:

1. **Stage 1, six months of live data (checkpoint 10 June 2027).** An arm *qualifies* only if at least 80% of its rolling
   60-day windows are +10% or better, or at least 80% of its calendar months are +5% or better, **and** it does this in each
   3-month half separately, **and** its drawdown is no worse than -25%, **and** it beats its market's control (`btc_hold` for crypto 4h and 15m, `e_hold_SPY` for ETFs).
2. **Count the qualifiers.** A handful of qualifiers out of 172 is what luck produces. The canary, the controls and
   the `wild_random_*` arms show how much luck there is: if the random arms qualify at the same rate as the real ideas, nothing was found.
3. **Stage 2.** Anything that qualifies is watched six more months, untouched, before it is trusted with more than paper.

## Files

`core.py` signals + paper account (shared by everything) · `bot.py` data + the live tick · `backtest.py` · `test_bot.py`
(no look-ahead for all 172 arms, chunked runs equal one pass, the bank rule, cost accounting incl. round trips, a full fake-exchange tick) ·
`lab.py` the 100 arms added 10 Dec 2026 · `bootstrap.py` (one-off crypto history build) · `data/` 4h bars per coin, `data/c15/` 15m bars, `data/etf/` daily bars per ETF (+ `VIX.csv`), `data/fng.csv` ·
`state_<arm>.json`, `curve_<arm>.csv`, `target_bot.log`.

```
python bot.py --once      one tick (what Actions runs)
python bot.py --dry       show what every arm wants right now
python bot.py --reset     put every arm back to $10,000 at the latest closed bar
python test_bot.py
```
