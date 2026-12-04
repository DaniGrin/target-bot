"""Shared logic for the TARGET bot: the signals and the paper account. The backtest, the tests and the live bot
all import this one file, so they cannot drift apart.

Everything runs on 4-hour bars (00/04/08/12/16/20 UTC). A weight vector is decided at the CLOSE of bar t-1 and is
held over bar t. Costs are charged on every change of weight.
"""
import numpy as np
import pandas as pd

COST = 0.0008          # fee + slippage per unit of turnover, one side
BANK_DAYS = 60
BANK_UP, BANK_DOWN = 0.10, 0.10
CAPITAL = 10000.0
BAR = pd.Timedelta(hours=4)


# ---------------------------------------------------------------- helpers
def hold_state(entry, exit_):
    """1 from an entry bar until an exit bar, else 0. Exit wins if both fire on the same bar."""
    s = pd.DataFrame(np.nan, index=entry.index, columns=entry.columns)
    s[entry] = 1.0
    s[exit_] = 0.0
    return s.ffill().fillna(0.0)


def every_mask(index, every):
    """True on bars whose absolute 4h bar number is a multiple of `every` (independent of where the data starts)."""
    n = (index - pd.Timestamp(0)) // BAR
    return pd.Series(np.asarray(n) % every == 0, index=index)


def rsi(C, n):
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


# ---------------------------------------------------------------- strategies: (C, H, L) -> weights DataFrame
def donchian_ls(C, H, L, n=240):
    """Long on a close above the prior n-bar high, short below the prior n-bar low; exit at the half-channel."""
    up, dn = H.rolling(n).max().shift(1), L.rolling(n).min().shift(1)
    mu, md = H.rolling(n // 2).max().shift(1), L.rolling(n // 2).min().shift(1)
    long_ = hold_state(C > up, C < md)
    short = hold_state(C < dn, C > mu)
    return (long_ - short) / C.shape[1]


def btc_regime_long(C, H, L, n=180, ema_n=1200):
    """Every coin with a positive n-bar return, but only while BTC is above its slow EMA."""
    on = (C["BTC"] > C["BTC"].ewm(span=ema_n, adjust=False).mean()).astype(float)
    return ((C / C.shift(n) - 1) > 0).astype(float).mul(on, axis=0) / C.shape[1]


def dip_in_uptrend(C, H, L, ema_n=600, rsi_n=14, lo=35):
    """Buy an oversold coin that is still above its slow EMA; sell when RSI recovers past 55."""
    r = rsi(C, rsi_n)
    up = C > C.ewm(span=ema_n, adjust=False).mean()
    return hold_state((r < lo) & up, r > 55) / C.shape[1]


def xs_reversal_ls(C, H, L, n=6, k=3, every=42):
    """Every 7 days: long the k worst and short the k best coins of the last n bars."""
    rk = (C / C.shift(n) - 1).rank(axis=1)
    N = C.shape[1]
    w = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    w[rk <= k] = 1.0 / k
    w[rk > N - k] = -1.0 / k
    w[~every_mask(C.index, every)] = np.nan
    return w.ffill().fillna(0.0)


def meanrev_long(C, H, L, n=120, k=3.0):
    """Buy a coin that is k standard deviations under its n-bar mean; sell when it is back at the mean."""
    z = (C - C.rolling(n).mean()) / C.rolling(n).std()
    return hold_state(z < -k, z > 0) / C.shape[1]


def btc_hold(C, H, L):
    w = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    w["BTC"] = 1.0
    return w


ARMS = {
    "donch40_bank": dict(fn=donchian_ls, lev=1, bank=True,
                         desc="Donchian 40d long/short, 1x, bank +10% then idle to the end of the 60-day window, stop -10%"),
    "donch40":      dict(fn=donchian_ls, lev=1, bank=False,
                         desc="the same signal without the bank-and-idle rule (control for the rule)"),
    "btc_regime":   dict(fn=btc_regime_long, lev=1, bank=False,
                         desc="long every coin with positive 30d momentum while BTC is above its 200d EMA"),
    "dip_uptrend":  dict(fn=dip_in_uptrend, lev=2, bank=False,
                         desc="buy RSI<35 dips above the 100d EMA, 2x"),
    "xs_reversal":  dict(fn=xs_reversal_ls, lev=1, bank=False,
                         desc="weekly long 3 worst / short 3 best of the last 24h (a regime bet: lost on the train years)"),
    "meanrev_x3":   dict(fn=meanrev_long, lev=3, bank=False,
                         desc="CANARY: the rule the search liked most on 2023-25 (3x). Expected to fail; measures overfit"),
    "btc_hold":     dict(fn=btc_hold, lev=1, bank=False,
                         desc="CONTROL: buy and hold BTC"),
}


def weights(name, C, H, L):
    return ARMS[name]["fn"](C, H, L)


# ---------------------------------------------------------------- the paper account
def fresh(t0):
    return {"eq": CAPITAL, "held": {}, "last_ts": str(t0), "win_start": str(t0), "win_base": CAPITAL, "mode": "on",
            "bars": 0}


def advance(st, name, W, R, bars):
    """Run the account over `bars` (closed bars, ascending). W: weights decided at each bar's close; R: bar returns.
    Returns [(ts, equity, mode, gross_exposure)]."""
    cfg = ARMS[name]
    lev, bank = cfg["lev"], cfg["bank"]
    idx = R.index
    cols = list(R.columns)
    out = []
    for t in bars:
        i = idx.get_loc(t)
        if bank and t - pd.Timestamp(st["win_start"]) >= pd.Timedelta(days=BANK_DAYS):
            st["win_start"], st["win_base"], st["mode"] = str(t), st["eq"], "on"
        tgt = W.iloc[i - 1] if st["mode"] == "on" else pd.Series(0.0, index=cols)
        held = pd.Series(st["held"]).reindex(cols).fillna(0.0)
        r = float((tgt * R.iloc[i]).sum()) - COST * float((tgt - held).abs().sum())
        st["eq"] = float(st["eq"] * max(0.0, 1.0 + lev * r))
        st["held"] = {c: float(v) for c, v in tgt.items() if v != 0.0}
        if bank and st["mode"] == "on" and (st["eq"] >= st["win_base"] * (1 + BANK_UP)
                                            or st["eq"] <= st["win_base"] * (1 - BANK_DOWN)):
            st["mode"] = "off"
        st["last_ts"] = str(t)
        st["bars"] += 1
        out.append((t, st["eq"], st["mode"], float(tgt.abs().sum()) * lev))
    return out
