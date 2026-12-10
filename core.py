"""Shared logic for the TARGET bot: the signals and the paper account. The backtest, the tests and the live bot
all import this one file, so they cannot drift apart.

Two markets share one account engine:
  crypto  28 coins, 4-hour bars (Kraken)
  etf     70 ETFs, daily bars (Yahoo, adjusted close)
A weight vector is decided at the CLOSE of bar t-1 and is held over bar t. Costs are charged on every change of weight.
"""
import numpy as np
import pandas as pd

COST = 0.0008          # fee + slippage per unit of turnover, one side
BANK_DAYS = 60
BANK_UP, BANK_DOWN = 0.10, 0.10
CAPITAL = 10000.0
BAR = pd.Timedelta(hours=4)

ETF_GROUPS = {
    "index":  "SPY QQQ IWM DIA MDY EFA EEM VGK EWJ FXI EWZ INDA EWY EWT EWG",
    "sector": "XLK XLF XLE XLV XLY XLP XLI XLU XLB SMH XBI KRE ITB XME XOP GDX GDXJ IYR XRT",
    "bond":   "TLT IEF SHY HYG LQD EMB TIP",
    "commod": "GLD SLV USO UNG DBA CPER DBB",
    "fx":     "UUP FXE FXY FXB FXA",
    "lever":  "TQQQ SQQQ UPRO SPXU SOXL SOXS TMF TMV TNA TZA FAS FAZ ERX ERY NUGT DUST LABU",
}
ETF_GROUPS = {k: v.split() for k, v in ETF_GROUPS.items()}
ETFS = [t for g in ETF_GROUPS.values() for t in g]
BULL = "TQQQ UPRO SOXL TMF TNA FAS ERX NUGT LABU".split()
UNIV = {
    "ALL": ETFS,
    "UNLEV": [t for k, g in ETF_GROUPS.items() if k != "lever" for t in g],
    "EQ+COM": ETF_GROUPS["index"] + ETF_GROUPS["sector"] + ETF_GROUPS["commod"],
    "LEVBULL": BULL,
    "HIVOL": "XBI KRE SMH XME XOP GDX GDXJ ITB EWZ FXI EEM EWY SLV UNG USO".split(),
}


# ---------------------------------------------------------------- helpers
def hold_state(entry, exit_):
    """1 from an entry bar until an exit bar, else 0. Exit wins if both fire on the same bar."""
    s = pd.DataFrame(np.nan, index=entry.index, columns=entry.columns)
    s[entry] = 1.0
    s[exit_] = 0.0
    return s.ffill().fillna(0.0)


def every_mask(index, every):
    """True on bars whose absolute bar number is a multiple of `every`, independent of where the data starts.
    4h data counts 4-hour slots since 1970; daily data counts business days since 1970."""
    step = (index[1:] - index[:-1]).median() if len(index) > 1 else BAR
    if step >= pd.Timedelta(hours=20):
        n = np.busday_count(np.datetime64("1970-01-01"), index.values.astype("datetime64[D]"))
    else:
        n = np.asarray((index - pd.Timestamp(0)) // step)
    return pd.Series(n % every == 0, index=index)


def rsi(C, n):
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _full(C, w):
    return w.reindex(columns=C.columns).fillna(0.0)


def _cols(C, names):
    return [c for c in names if c in C.columns]


# ---------------------------------------------------------------- crypto strategies: (C, H, L) -> weights
def donchian_ls(C, H, L, n=240, cols=None):
    """Long on a close above the prior n-bar high, short below the prior n-bar low; exit at the half-channel."""
    cols = cols or list(C.columns)
    c, h, l = C[cols], H[cols], L[cols]
    up, dn = h.rolling(n).max().shift(1), l.rolling(n).min().shift(1)
    mu, md = h.rolling(n // 2).max().shift(1), l.rolling(n // 2).min().shift(1)
    long_ = hold_state(c > up, c < md)
    short = hold_state(c < dn, c > mu)
    return _full(C, (long_ - short) / len(cols))


def tsmom(C, H, L, n=180, long_only=False, cols=None):
    cols = cols or list(C.columns)
    s = np.sign(C[cols] / C[cols].shift(n) - 1).fillna(0.0)
    s = s.clip(lower=0) if long_only else s
    return _full(C, s / len(cols))


def btc_regime_long(C, H, L, n=180, ema_n=1200):
    """Every coin with a positive n-bar return, but only while BTC is above its slow EMA."""
    on = (C["BTC"] > C["BTC"].ewm(span=ema_n, adjust=False).mean()).astype(float)
    return ((C / C.shift(n) - 1) > 0).astype(float).mul(on, axis=0) / C.shape[1]


def dip_in_uptrend(C, H, L, ema_n=600, rsi_n=14, lo=35, cols=None):
    """Buy an oversold coin that is still above its slow EMA; sell when RSI recovers past 55."""
    cols = cols or list(C.columns)
    r = rsi(C[cols], rsi_n)
    up = C[cols] > C[cols].ewm(span=ema_n, adjust=False).mean()
    return _full(C, hold_state((r < lo) & up, r > 55) / len(cols))


def xs_reversal_ls(C, H, L, n=6, k=3, every=42, long_only=False, cols=None):
    """Every `every` bars: long the k worst and short the k best coins of the last n bars."""
    cols = cols or list(C.columns)
    rk = (C[cols] / C[cols].shift(n) - 1).rank(axis=1)
    N = len(cols)
    w = pd.DataFrame(0.0, index=C.index, columns=cols)
    w[rk <= k] = 1.0 / k
    if not long_only:
        w[rk > N - k] = -1.0 / k
    w[~every_mask(C.index, every)] = np.nan
    return _full(C, w.ffill().fillna(0.0))


def meanrev_long(C, H, L, n=120, k=3.0):
    """Buy a coin that is k standard deviations under its n-bar mean; sell when it is back at the mean."""
    z = (C - C.rolling(n).mean()) / C.rolling(n).std()
    return hold_state(z < -k, z > 0) / C.shape[1]


def meanrev_ls(C, H, L, n=120, k=3.0):
    z = (C - C.rolling(n).mean()) / C.rolling(n).std()
    return (hold_state(z < -k, z > 0) - hold_state(z > k, z < 0)) / C.shape[1]


def stat_arb(C, H, L, n=180, k=2.5, beta_n=180):
    """Each coin's BTC-beta-hedged residual mean-reverts: buy a residual k sigma low, short one k sigma high.
    The BTC hedge is carried as a BTC weight so costs are charged on it."""
    R = C.pct_change().fillna(0.0)
    rb = R["BTC"]
    beta = R.rolling(beta_n).cov(rb).div(rb.rolling(beta_n).var(), axis=0).fillna(1.0)
    res = R - beta.shift(1) * rb.values.reshape(-1, 1)
    idx = res.cumsum()
    z = (idx - idx.rolling(n).mean()) / idx.rolling(n).std()
    pos = (hold_state(z < -k, z > 0) - hold_state(z > k, z < 0)) / C.shape[1]
    out = pos.copy()
    out["BTC"] = out["BTC"] - (pos * beta).sum(axis=1)
    return out


def lowvol_long(C, H, L, n=180, k=5, every=42):
    vol = C.pct_change().rolling(n).std()
    rk = vol.rank(axis=1)
    w = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    w[rk <= k] = 1.0 / k
    w[~every_mask(C.index, every)] = np.nan
    return w.ffill().fillna(0.0)


def fade_spike(C, H, L, n=60, k=3.5, hold=3):
    """Fade a single bar move larger than k sigma, holding `hold` bars."""
    R = C.pct_change()
    z = R / R.rolling(n).std()
    lg, sh = z < -k, z > k
    pos = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    for h in range(hold):
        pos += lg.shift(h).fillna(False).astype(float) - sh.shift(h).fillna(False).astype(float)
    return pos / C.shape[1]


def hold_coins(C, H, L, coins=("BTC",)):
    w = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    for c in coins:
        w[c] = 1.0 / len(coins)
    return w


def hold_all(C, H, L):
    return pd.DataFrame(1.0 / C.shape[1], index=C.index, columns=C.columns)


# ---------------------------------------------------------------- ETF strategies (daily)
def etf_tsmom(C, H, L, u="ALL", n=252, long_only=False):
    cols = _cols(C, UNIV[u])
    return tsmom(C, H, L, n=n, long_only=long_only, cols=cols)


def etf_rotation(C, H, L, u="ALL", n=126, k=3, reb=5):
    cols = _cols(C, UNIV[u])
    m = C[cols] / C[cols].shift(n) - 1
    rk = m.rank(axis=1, ascending=False)
    w = ((rk <= k) & (m > 0)).astype(float) / k
    w[~every_mask(C.index, reb)] = np.nan
    return _full(C, w.ffill().fillna(0.0))


def etf_donchian(C, H, L, u="UNLEV", n=55):
    return donchian_ls(C, H, L, n=n, cols=_cols(C, UNIV[u]))


def etf_rsi2(C, H, L, u="UNLEV", lo=10, ex=50, trend=200):
    cols = _cols(C, UNIV[u])
    r = rsi(C[cols], 2)
    up = C[cols] > C[cols].rolling(trend).mean()
    return _full(C, hold_state((r < lo) & up, r > ex) / len(cols))


def etf_levtrend(C, H, L, cols=tuple(BULL), n=200):
    cols = _cols(C, list(cols))
    on = (C[cols] > C[cols].rolling(n).mean()).astype(float)
    return _full(C, on / len(cols))


def etf_xs_reversal(C, H, L, u="EQ+COM", n=5, k=5, reb=5):
    cols = _cols(C, UNIV[u])
    return xs_reversal_ls(C, H, L, n=n, k=k, every=reb, cols=cols)


def etf_hold(C, H, L, tickers=("SPY",)):
    w = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    for t in tickers:
        w[t] = 1.0 / len(tickers)
    return w


# ---------------------------------------------------------------- the arms
ARMS = {}


EXTRA = {}     # side data set by the bot / tests before weights are computed: etf_open (DataFrame), fng (Series)


def reg(name, market, fn, lev=1, bank=False, desc="", cost=None, ret="cc", rt=False, **kw):
    """ret: 'cc' close-to-close, 'co' overnight (close -> next open), 'oc' intraday (open -> close).
    rt: the position is opened and closed inside every bar (overnight / intraday arms): costs 2 x weight each bar."""
    ARMS[name] = dict(fn=lambda C, H, L, fn=fn, kw=kw: fn(C, H, L, **kw), lev=lev, bank=bank, market=market, desc=desc,
                      cost=COST if cost is None else cost, ret=ret, rt=rt)


def returns_for(name, C):
    mode = ARMS[name]["ret"]
    if mode == "cc":
        return C.pct_change(fill_method=None).fillna(0.0)
    O = EXTRA["etf_open"].reindex(index=C.index, columns=C.columns)
    r = (O / C.shift(1) - 1) if mode == "co" else (C / O - 1)
    return r.fillna(0.0)


# ----- the original seven (unchanged since 5 Dec 2026)
reg("donch40_bank", "crypto", donchian_ls, 1, True, "Donchian 40d long/short, bank +10% then idle to the end of the 60-day window, stop -10%", n=240)
reg("donch40", "crypto", donchian_ls, 1, False, "the same signal without the bank rule (control for the rule)", n=240)
reg("btc_regime", "crypto", btc_regime_long, 1, False, "long every coin with positive 30d momentum while BTC is above its 200d EMA", n=180, ema_n=1200)
reg("dip_uptrend", "crypto", dip_in_uptrend, 2, False, "buy RSI<35 dips above the 100d EMA, 2x", ema_n=600, rsi_n=14, lo=35)
reg("xs_reversal", "crypto", xs_reversal_ls, 1, False, "weekly long 3 worst / short 3 best of the last 24h", n=6, k=3, every=42)
reg("meanrev_x3", "crypto", meanrev_long, 3, False, "CANARY: the rule the 2023-25 search liked most, 3x", n=120, k=3.0)
reg("btc_hold", "crypto", hold_coins, 1, False, "CONTROL: buy and hold BTC", coins=("BTC",))

# ----- 38 more crypto arms: a systematic spread of the families, not a hand-picked winners list
for n, lev in ((120, 1), (120, 2), (240, 2), (480, 1), (480, 2)):
    reg("c_donch%dd_x%d" % (n // 6, lev), "crypto", donchian_ls, lev, False, "Donchian %dd L/S, %dx" % (n // 6, lev), n=n)
for n, lev in ((120, 1), (240, 2), (480, 1)):
    reg("c_donch%dd_bank_x%d" % (n // 6, lev), "crypto", donchian_ls, lev, True, "Donchian %dd L/S + bank, %dx" % (n // 6, lev), n=n)
for n, lo_ in ((42, False), (180, False), (540, False), (180, True), (540, True)):
    reg("c_tsmom%dd_%s" % (n // 6, "long" if lo_ else "ls"), "crypto", tsmom, 1, False,
        "momentum %dd %s" % (n // 6, "long only" if lo_ else "long/short"), n=n, long_only=lo_)
for n, e, lev in ((180, 600, 1), (540, 1200, 1), (180, 1200, 2)):
    reg("c_btcregime_n%d_e%d_x%d" % (n // 6, e // 6, lev), "crypto", btc_regime_long, lev, False,
        "BTC regime long, momentum %dd, EMA %dd, %dx" % (n // 6, e // 6, lev), n=n, ema_n=e)
for e, r_, lo_, lev in ((200, 6, 35, 1), (600, 14, 35, 1), (600, 6, 25, 2)):
    reg("c_dip_e%d_r%d_%d_x%d" % (e, r_, lo_, lev), "crypto", dip_in_uptrend, lev, False,
        "dip buy RSI%d<%d above EMA%d, %dx" % (r_, lo_, e, lev), ema_n=e, rsi_n=r_, lo=lo_)
for n, k, ev, lo_ in ((6, 5, 42, False), (18, 3, 42, False), (42, 5, 42, False), (6, 3, 42, True), (84, 5, 42, False)):
    reg("c_xsrev_n%d_k%d%s" % (n, k, "_long" if lo_ else ""), "crypto", xs_reversal_ls, 1, False,
        "weekly reversal n%d k%d%s" % (n, k, " long only" if lo_ else ""), n=n, k=k, every=ev, long_only=lo_)
for n, k, lev in ((60, 3.0, 1), (120, 3.0, 1), (120, 2.5, 2), (240, 3.0, 1)):
    reg("c_meanrev_n%d_k%g_x%d" % (n, k, lev), "crypto", meanrev_long, lev, False, "mean reversion long n%d k%g %dx" % (n, k, lev), n=n, k=k)
reg("c_meanrev_ls_n120_k3", "crypto", meanrev_ls, 1, False, "mean reversion long/short n120 k3", n=120, k=3.0)
for n, k, lev in ((180, 2.5, 2), (360, 2.5, 2), (360, 2.0, 1)):
    reg("c_statarb_n%d_k%g_x%d" % (n, k, lev), "crypto", stat_arb, lev, False, "beta-hedged stat-arb n%d k%g %dx" % (n, k, lev), n=n, k=k)
for n in (180, 540):
    reg("c_lowvol_n%d" % n, "crypto", lowvol_long, 1, False, "5 lowest-volatility coins, rebalanced weekly, vol window %d" % n, n=n, k=5, every=42)
for n, k, lev in ((60, 3.5, 1), (60, 3.5, 2), (180, 3.5, 1)):
    reg("c_fade_n%d_k%g_x%d" % (n, k, lev), "crypto", fade_spike, lev, False, "fade a %g-sigma bar, hold 3 bars, %dx" % (k, lev), n=n, k=k)
reg("c_hold_basket", "crypto", hold_all, 1, False, "CONTROL: equal-weight buy and hold of all 28 coins")

# ----- 3 approved on 10 Dec 2026 + 24 more ETF arms (daily, Yahoo)
reg("e_levtrend_TQQQ_sma200", "etf", etf_levtrend, 1, False, "TQQQ while above its 200d average, else cash", cols=("TQQQ",), n=200)
reg("e_rot_HIVOL_n126_top3", "etf", etf_rotation, 1, False, "top 3 of 15 volatile ETFs by 126d momentum, weekly", u="HIVOL", n=126, k=3, reb=5)
reg("e_hold_TQQQ", "etf", etf_hold, 1, False, "CONTROL (aggressive): buy and hold TQQQ", tickers=("TQQQ",))
for t, n in (("TQQQ", 50), ("TQQQ", 150), ("UPRO", 200), ("SOXL", 200)):
    reg("e_levtrend_%s_sma%d" % (t, n), "etf", etf_levtrend, 1, False, "%s while above its %dd average, else cash" % (t, n), cols=(t,), n=n)
reg("e_levtrend_LEVBULL_sma200", "etf", etf_levtrend, 1, False, "9 bull leveraged ETFs, each held while above its 200d average", n=200)
for u, n, k, reb in (("LEVBULL", 21, 5, 5), ("HIVOL", 126, 5, 5), ("HIVOL", 21, 3, 21), ("UNLEV", 126, 3, 5), ("EQ+COM", 126, 3, 5)):
    reg("e_rot_%s_n%d_top%d_r%d" % (u, n, k, reb), "etf", etf_rotation, 1, False, "rotation %s momentum %dd top %d every %d days" % (u, n, k, reb), u=u, n=n, k=k, reb=reb)
for u, n, lo_, lev in (("ALL", 252, False, 1), ("UNLEV", 126, False, 1), ("UNLEV", 252, True, 1), ("HIVOL", 252, True, 2), ("LEVBULL", 126, True, 1)):
    reg("e_tsmom_%s_n%d_%s_x%d" % (u, n, "long" if lo_ else "ls", lev), "etf", etf_tsmom, lev, False,
        "momentum %s %dd %s, %dx" % (u, n, "long only" if lo_ else "long/short", lev), u=u, n=n, long_only=lo_)
for u, n in (("UNLEV", 55), ("EQ+COM", 100), ("HIVOL", 55)):
    reg("e_donch_%s_n%d" % (u, n), "etf", etf_donchian, 1, False, "Donchian %dd L/S on %s" % (n, u), u=u, n=n)
for u, lo_, ex, lev in (("UNLEV", 10, 50, 1), ("EQ+COM", 10, 70, 1), ("LEVBULL", 15, 50, 2)):
    reg("e_rsi2_%s_%d_%d_x%d" % (u, lo_, ex, lev), "etf", etf_rsi2, lev, False, "RSI2<%d dip buy above SMA200 on %s, exit RSI>%d, %dx" % (lo_, u, ex, lev), u=u, lo=lo_, ex=ex)
for u, n, k, reb in (("EQ+COM", 5, 5, 5), ("UNLEV", 10, 3, 10)):
    reg("e_xsrev_%s_n%d_k%d" % (u, n, k), "etf", etf_xs_reversal, 1, False, "reversal %s n%d k%d" % (u, n, k), u=u, n=n, k=k, reb=reb)
reg("e_hold_SPY", "etf", etf_hold, 1, False, "CONTROL: buy and hold SPY", tickers=("SPY",))


def arms_of(market):
    return [a for a, c in ARMS.items() if c["market"] == market]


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
    lev, bank, cost, rt = cfg["lev"], cfg["bank"], cfg.get("cost", COST), cfg.get("rt", False)
    idx = R.index
    cols = list(R.columns)
    out = []
    for t in bars:
        i = idx.get_loc(t)
        if bank and t - pd.Timestamp(st["win_start"]) >= pd.Timedelta(days=BANK_DAYS):
            st["win_start"], st["win_base"], st["mode"] = str(t), st["eq"], "on"
        tgt = W.iloc[i - 1] if st["mode"] == "on" else pd.Series(0.0, index=cols)
        held = pd.Series(st["held"]).reindex(cols).fillna(0.0)
        turn = 2.0 * float(tgt.abs().sum()) if rt else float((tgt - held).abs().sum())
        r = float((tgt * R.iloc[i]).sum()) - cost * turn
        st["eq"] = float(st["eq"] * max(0.0, 1.0 + lev * r))
        st["held"] = {c: float(v) for c, v in tgt.items() if v != 0.0}
        if bank and st["mode"] == "on" and (st["eq"] >= st["win_base"] * (1 + BANK_UP)
                                            or st["eq"] <= st["win_base"] * (1 - BANK_DOWN)):
            st["mode"] = "off"
        st["last_ts"] = str(t)
        st["bars"] += 1
        out.append((t, st["eq"], st["mode"], float(tgt.abs().sum()) * lev))
    return out


import lab  # noqa: E402,F401  (registers the 100 arms added on 10 Dec 2026)
