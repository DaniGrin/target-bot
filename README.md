# target-bot

Paper money only. One question: **does any rule earn at least +10% every 2-3 months (or +5% every month)?**

Seven arms, $10,000 each, 28 coins, 4-hour bars from Kraken. State, curves and the log are committed back to this repo
after every run. Everything runs free on GitHub Actions (hourly cron; GitHub delays runs, the bot catches up on every
closed bar it missed).

## What we already know (4 Dec 2026, before any live data)

Searching the last 2-3 years for a rule that meets the target found **nothing that survives**:

* 12 classic rules (buy&hold, momentum, Donchian, cross-sectional momentum), 1x and 3x: at most 28-40% of rolling 60-day
  windows reached +10%. Worst 60-day window -23% to -45%.
* 107 more variants in six families (mean reversion, dip-buying, reversal, beta-hedged stat-arb, low-vol, spike fade),
  chosen on 2023-09..2025-06 and judged on 2025-07..2026-11: the rule that looked best in training (51% of windows
  at +10%, +320%) went to 12% of windows and -21% in the test. Best of all 321 rows on the test period: 42%.
* In hindsight the best coin always did +22% or more in every 60 days, so the target is reachable only by predicting,
  and nothing tested predicts.

So these arms are **candidates to be tested going forward**, not proven edges. Judge them only on live data.

## The arms

| arm | what it does | lev |
|---|---|---|
| `donch40_bank` | Donchian 40-day long/short on 28 coins. In every 60-day window: once equity is +10%, go flat until the window ends; at -10%, go flat too | 1x |
| `donch40` | the same signal without the bank rule - tells us whether the rule helps | 1x |
| `btc_regime` | long every coin with positive 30-day momentum while BTC is above its 200-day EMA | 1x |
| `dip_uptrend` | buy RSI<35 dips above the 100-day EMA, sell at RSI 55 | 2x |
| `xs_reversal` | weekly: long the 3 worst and short the 3 best coins of the last 24 hours | 1x |
| `meanrev_x3` | **canary**: the rule the 2023-25 search liked most. Expected to fail; measures how much a search result is worth | 3x |
| `btc_hold` | **control**: buy and hold BTC | 1x |

Costs 0.08% per unit of turnover. Perp funding is not modelled. Shorts are simulated.

## Backtest on the stored history (same code as the live bot)

`python backtest.py 2025-01-01` and `python backtest.py 2025-12-04`: the numbers are weak and unstable, which is the
point of running them forward. Unleveraged results of the best arms: `donch40_bank` +36% with -25% drawdown since
2025-01, `donch40` +32% / -38%. None reaches +10% in more than about a third of the 60-day windows.

## How to judge it (decided now, so we cannot move the goalposts later)

* An arm "meets the target" only if, over **at least six months of live data**, at least 80% of its rolling 60-day
  windows are +10% or better, or at least 80% of its calendar months are +5% or better, **with a drawdown no worse
  than -25%**.
* Compare against `btc_hold` and against `donch40` (the control for the bank rule). If `meanrev_x3` fails live as
  predicted, that confirms that picking by backtest pass rate is not evidence.
* First checkpoint: 4 June 2027.

## Files

`core.py` signals + paper account (shared by everything) · `bot.py` data + the live tick · `backtest.py` · `test_bot.py`
(29 checks: no look-ahead, chunked runs equal one pass, the bank rule, cost accounting, a full fake-exchange tick) ·
`bootstrap.py` (one-off history build) · `data/` 4h bars per coin · `state_<arm>.json`, `curve_<arm>.csv`,
`target_bot.log`.

```
python bot.py --once      one tick (what Actions runs)
python bot.py --dry       show what every arm wants right now
python bot.py --reset     put every arm back to $10,000 at the latest closed bar
python test_bot.py
```
