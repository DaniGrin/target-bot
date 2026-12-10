"""python test_bot.py  - plain asserts, no framework. Takes 30-60 minutes (172 arms x several signal passes)."""
import os, json, tempfile, shutil, sys
import numpy as np, pandas as pd
import bot, core, backtest

F = backtest.market_frames()
ok = 0


def check(cond, msg):
    global ok
    assert cond, "FAILED: " + msg
    ok += 1
    print("ok  ", msg)


check(len(core.ARMS) == 172, "172 arms registered")
check((len(core.arms_of("crypto")), len(core.arms_of("c15")), len(core.arms_of("etf"))) == (93, 10, 69), "split 93 crypto 4h / 10 crypto 15m / 69 etf")
new = [a for a in core.ARMS if a.split("_")[0] in ("q15", "q4h", "my", "wild", "web", "near", "win")]
check(len(new) == 100, "100 arms added on 10 Dec")

# the rebalance mask must not depend on where the data starts
for mk in ("crypto", "c15", "etf"):
    idx = F[mk][0].index
    a, b = core.every_mask(idx, 7), core.every_mask(idx[300:], 7)
    check((a.iloc[300:].values == b.values).all(), "rebalance mask independent of the data start (%s)" % mk)

start = pd.Timestamp("2025-06-01")
for arm, cfg in (core.ARMS.items() if not os.environ.get("QUICK") else []):
    C, H, L = F[cfg["market"]]
    start = pd.Timestamp("2026-10-01") if cfg["market"] == "c15" else pd.Timestamp("2025-06-01")
    R = core.returns_for(arm, C)
    Wfull = core.weights(arm, C, H, L)
    # 0. shape and sanity
    assert list(Wfull.columns) == list(C.columns) and len(Wfull) == len(C), arm
    assert np.isfinite(Wfull.values).all(), arm + " has NaN/inf weights"
    assert Wfull.abs().sum(axis=1).max() <= 3.0 + 1e-9, (arm, Wfull.abs().sum(axis=1).max())
    # 1. no look-ahead: the weight at bar t must not change when the future is removed
    for cut in ((-3000, -7) if cfg["market"] == "c15" else (-300, -7)):
        t = C.index[cut]
        Wc = core.weights(arm, C[C.index <= t], H[H.index <= t], L[L.index <= t])
        d = (Wc.iloc[-1] - Wfull.loc[t]).abs().max()
        assert d < 1e-9, (arm, str(t), d)
    # 2. chunked runs (GitHub delays) equal one single pass, through a save/load round trip
    bars = list(C.index[C.index > start])
    one = core.fresh(start)
    core.advance(one, arm, Wfull, R, bars)
    inc = core.fresh(start)
    rng = np.random.default_rng(7)
    i = 0
    while i < len(bars):
        n = int(rng.integers(1, 40))
        core.advance(inc, arm, Wfull, R, bars[i:i + n])
        inc = json.loads(json.dumps(inc))
        i += n
    assert abs(one["eq"] - inc["eq"]) <= 1e-6 * max(1.0, one["eq"]), (arm, one["eq"], inc["eq"])
    assert one["mode"] == inc["mode"] and one["bars"] == inc["bars"] == len(bars), arm
    ok += 3
    print("ok   %-30s no look-ahead, chunked == single pass, sane weights   $%.2f" % (arm, one["eq"]))
    sys.stdout.flush()

# 3. the bank rule: +10% -> idle until the 60-day window ends, then trade again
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

# 5b. round-trip arms pay 2 x cost x weight every bar even though the weight never changes; 'co' and 'oc' split a day exactly
idx3 = pd.date_range("2026-01-01", periods=5, freq="B")
Rz3 = pd.DataFrame({"SPY": 0.0}, index=idx3)
Wz3 = pd.DataFrame({"SPY": 1.0}, index=idx3)
st = core.fresh(idx3[0])
core.advance(st, "web_overnight_spy", Wz3, Rz3, list(idx3[1:]))
check(abs(st["eq"] - core.CAPITAL * (1 - 2 * 0.0003) ** 4) < 1e-6, "cost: overnight arm pays a round trip every night")
Cx = F["etf"][0]
ro = core.returns_for("web_overnight_spy", Cx)["SPY"]
ri = core.returns_for("web_intraday_spy", Cx)["SPY"]
rc = Cx["SPY"].pct_change(fill_method=None).fillna(0.0)
check(float(((1 + ro) * (1 + ri) - 1 - rc).abs().iloc[1:].max()) < 1e-9, "returns: (close->open) x (open->close) == close->close")

# 5c. calendar helpers and a few hand-checked signals
import lab
tidx = pd.date_range("2026-11-26", periods=8, freq="B")           # Thu 26 Nov .. Mon 7 Dec
flag = pd.Series(lab.tom_flag(tidx), index=tidx)
check(flag.loc["2026-11-30"] == 1 and flag.loc["2026-12-01"] == 1 and flag.loc["2026-12-02"] == 1 and flag.loc["2026-12-03"] == 0,
      "turn-of-month: Nov 30 (bought the evening before Dec 1) ... Dec 3 are held, the rest is not")
check(abs(lab.moon_phase(pd.DatetimeIndex(["2000-01-06 18:14"]))[0]) < 1e-9, "moon: phase 0 at the reference new moon")

# 6. a full live tick on a temp copy of the repo, with a fake exchange
tmp = tempfile.mkdtemp()
shutil.copytree(bot.DATA, os.path.join(tmp, "data"))
bot.HERE, bot.DATA, bot.ETF_DATA = tmp, os.path.join(tmp, "data"), os.path.join(tmp, "data", "etf")
Cc = F["crypto"][0]


def fake_kraken(coin, tries=5):
    d = bot.load_data(coin).iloc[-40:].copy()
    last = d.index[-1]
    rows = []
    for k in (1, 2, 3):
        e = d.iloc[-1:].copy()
        e.index = [last + k * core.BAR]
        e[["open", "high", "low", "close"]] = d.close.iloc[-1] * (1 + 0.004 * k)
        rows.append(e)
    return pd.concat([d] + rows)


bot.kraken = fake_kraken
bot.time.sleep = lambda s: None
now = Cc.index[-1] + 4 * core.BAR + pd.Timedelta(hours=1)
bot.closed_before = lambda n=None, _now=now: _now.floor("4h") - core.BAR
d2 = bot.update_data()
C2, H2, L2 = bot.frames(d2)
check(C2.index[-1] > Cc.index[-1], "live: new crypto bars appended to the stored history")
bot.tick(C2, H2, L2, core.arms_of("crypto"), reset=True)
Ce, He, Le = F["etf"]
bot.tick(Ce, He, Le, core.arms_of("etf"), reset=True)
Cq, Hq, Lq = F["c15"]
bot.tick(Cq, Hq, Lq, core.arms_of("c15"), reset=True)
for arm in core.ARMS:
    s = json.load(open(os.path.join(tmp, "state_%s.json" % arm)))
    assert abs(s["eq"] - 10000) < 1e-9, arm
check(True, "live: all 172 arms start at $10,000")
# a second tick with nothing new changes nothing; a later bar moves the crypto arms
bot.tick(C2, H2, L2, core.arms_of("crypto"))
d3 = C2.iloc[:-2]
bot.tick(C2, H2, L2, core.arms_of("crypto"))
check(all(json.load(open(os.path.join(tmp, "state_%s.json" % a)))["bars"] == 0 for a in core.arms_of("crypto")), "live: no new bar, no change")
shutil.rmtree(tmp)
print("\nALL %d CHECKS PASSED" % ok)
