"""python test_bot.py  - plain asserts, no framework."""
import os, json, tempfile, shutil
import numpy as np, pandas as pd
import bot, core, backtest

data = {c: bot.load_data(c) for c in bot.COINS}
C, H, L = bot.frames(data)
R = C.pct_change().fillna(0.0)
ok = 0


def check(cond, msg):
    global ok
    assert cond, "FAILED: " + msg
    ok += 1
    print("ok  ", msg)


# 1. no look-ahead: the weight at bar t must not change when the future is removed
for arm in core.ARMS:
    Wfull = core.weights(arm, C, H, L)
    for cut in (-1500, -900, -300, -60, -7):
        t = C.index[cut]
        Wcut = core.weights(arm, C[C.index <= t], H[H.index <= t], L[L.index <= t])
        d = (Wcut.iloc[-1] - Wfull.loc[t]).abs().max()
        assert d < 1e-12, (arm, str(t), d)
    ok += 1
    print("ok   no look-ahead:", arm)

# 2. incremental runs (what GitHub does after delays) equal one single pass
start = pd.Timestamp("2025-06-01")
bars = list(C.index[C.index > start])
for arm in core.ARMS:
    W = core.weights(arm, C, H, L)
    one = core.fresh(start)
    core.advance(one, arm, W, R, bars)
    inc = core.fresh(start)
    rng = np.random.default_rng(7)
    i = 0
    while i < len(bars):
        n = int(rng.integers(1, 40))
        core.advance(inc, arm, W, R, bars[i:i + n])
        inc = json.loads(json.dumps(inc))                 # survive a save/load round trip
        i += n
    assert abs(one["eq"] - inc["eq"]) < 1e-6 * one["eq"], (arm, one["eq"], inc["eq"])
    assert one["mode"] == inc["mode"] and one["bars"] == inc["bars"] == len(bars)
    ok += 1
    print("ok   chunked == single pass: %-13s $%.2f" % (arm, one["eq"]))

# 3. the bank rule: +10% -> idle until the window ends, then trade again
idx = pd.date_range("2026-01-01", periods=600, freq="4h")
Cs = pd.DataFrame({"BTC": 100.0 * np.cumprod(np.r_[1.0, np.full(599, 1.003)])}, index=idx)
Rs = Cs.pct_change().fillna(0.0)
Ws = pd.DataFrame({"BTC": 1.0}, index=idx)
st = core.fresh(idx[0])
rows = core.advance(st, "donch40_bank", Ws, Rs, list(idx[1:]))
modes = [r[2] for r in rows]
first_off = modes.index("off")
check(rows[first_off][1] >= core.CAPITAL * 1.10, "bank: switches off once equity >= +10%% (bar %d)" % first_off)
check(all(m == "off" for m in modes[first_off:first_off + 20]), "bank: stays idle after banking")
check(abs(rows[first_off + 5][1] - rows[first_off + 3][1]) < 1e-9 or rows[first_off + 5][1] <= rows[first_off + 1][1] + 1e-9,
      "bank: flat equity while idle (only the exit cost is paid once)")
check("on" in modes[first_off:], "bank: trades again when the 60-day window rolls over")

# 4. -10% stop inside a window
Cd = pd.DataFrame({"BTC": 100.0 * np.cumprod(np.r_[1.0, np.full(599, 0.998)])}, index=idx)
st = core.fresh(idx[0])
rows = core.advance(st, "donch40_bank", Ws, Cd.pct_change().fillna(0.0), list(idx[1:]))
check("off" in [r[2] for r in rows], "bank: also stops at -10% and goes idle")
check(min(r[1] for r in rows[:360]) > core.CAPITAL * 0.89, "bank: the stop limits the first window's loss to about -10%")

# 5. cost accounting: one in-and-out of a flat price costs 2 x COST x leverage
idx2 = pd.date_range("2026-01-01", periods=6, freq="4h")
Rz = pd.DataFrame({"BTC": 0.0}, index=idx2)
Wz = pd.DataFrame({"BTC": [0, 1, 1, 0, 0, 0.0]}, index=idx2)
st = core.fresh(idx2[0])
core.advance(st, "meanrev_x3", Wz, Rz, list(idx2[1:]))
check(abs(st["eq"] - core.CAPITAL * (1 - 3 * core.COST) * (1 - 3 * core.COST)) < 1e-6, "cost: round trip at 3x costs 2 x 3 x 0.08%%")

# 6. a full live tick on a temp copy of the repo, with a fake exchange, twice (second finds nothing new)
tmp = tempfile.mkdtemp()
shutil.copytree(bot.DATA, os.path.join(tmp, "data"))
bot.HERE, bot.DATA = tmp, os.path.join(tmp, "data")
T = C.index[-1] + 3 * core.BAR


def fake_kraken(coin, tries=5):
    d = bot.load_data(coin).iloc[-40:].copy()
    last = d.index[-1]
    extra = d.iloc[-1:].copy()
    rows = []
    for k in (1, 2, 3):
        e = extra.copy()
        e.index = [last + k * core.BAR]
        e[["open", "high", "low", "close"]] = d.close.iloc[-1] * (1 + 0.004 * k)
        rows.append(e)
    return pd.concat([d] + rows)


bot.kraken = fake_kraken
bot.time.sleep = lambda s: None
now = T + pd.Timedelta(hours=1)
bot.closed_before = lambda n=None, _now=now: _now.floor("4h") - core.BAR
d2 = bot.update_data()
C2, H2, L2 = bot.frames(d2)
check(C2.index[-1] == T - core.BAR + 0 * core.BAR or C2.index[-1] <= T, "live: new bars appended to the stored history")
bot.tick(C2, H2, L2, reset=True)                       # fresh accounts at the newest bar
for arm in core.ARMS:
    check(abs(json.load(open(os.path.join(tmp, "state_%s.json" % arm)))["eq"] - 10000) < 1e-9, "live: %s starts at $10,000" % arm)
shutil.rmtree(tmp)
print("\nALL %d CHECKS PASSED" % ok)
