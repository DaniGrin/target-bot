"""100 more arms, added 10 Dec 2026, in seven groups of ideas:

  q15_*   10  what we learned about 15-minute bars (market c15, 19 Coinbase coins)
  q4h_*   10  what we learned about 4-hour bars (market crypto)
  my_*    10  my own picks
  wild_*  10  deliberately silly ideas (they double as luck controls)
  web_*   20  ideas found on the web (documented anomalies, textbook rules)
  near_*  20  web ideas close to what we learned (trend, regime, trail, efficiency ratio)
  win_*   20  well-known strategies with a long record

Every function takes (C, H, L) of its market and returns a weights frame decided at each bar's close.
Calendar rules look at the bar being HELD (the next bar), which is known in advance, so nothing here peeks at the future.
"""
import numpy as np
import pandas as pd
import core
from core import hold_state, every_mask, rsi, _full, _cols, reg, EXTRA, UNIV, ETF_GROUPS

COINS19 = "BTC ETH SOL XRP DOGE ADA AVAX LINK LTC DOT UNI AAVE BCH ETC NEAR XLM ATOM FIL SHIB".split()


# ---------------------------------------------------------------- helpers
def Z(C):
    return pd.DataFrame(0.0, index=C.index, columns=C.columns)


def hs1(entry, exit_):
    s = pd.Series(np.nan, index=entry.index)
    s[entry] = 1.0
    s[exit_] = 0.0
    return s.ffill().fillna(0.0)


def ema_df(C, n):
    return C.ewm(span=n, adjust=False).mean()


def atr_df(C, H, L, n):
    pc = C.shift(1)
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def er_df(C, n):
    return (C - C.shift(n)).abs() / C.diff().abs().rolling(n).sum()


def hold_time(idx):
    """Timestamp of the bar that the weights decided at `idx` will be held over."""
    step = (idx[1:] - idx[:-1]).median() if len(idx) > 1 else pd.Timedelta(hours=4)
    if step >= pd.Timedelta(hours=20):
        return idx + pd.offsets.BDay(1)
    return idx + step


def fng_on(C):
    """Fear&Greed value of day D is published at D 00:00 UTC; to be safe it is used only from D+1 00:00."""
    s = EXTRA["fng"].copy()
    s.index = s.index + pd.Timedelta(days=1)
    return s.reindex(C.index.union(s.index)).ffill().reindex(C.index)


def vix_on(C):
    s = EXTRA["vix"]
    return s.reindex(C.index.union(s.index)).ffill().reindex(C.index)


def reb(W, C, every):
    """Rebalance on a fixed schedule: keep the weights of the last rebalance bar."""
    W = W.copy()
    W[~every_mask(C.index, every)] = np.nan
    return W.ffill().fillna(0.0)


def inv_vol_norm(sig, C, n):
    """Signal x inverse volatility, scaled so the gross exposure never exceeds 1."""
    vol = C.pct_change(fill_method=None).rolling(n).std().replace(0, np.nan)
    iv = (1.0 / vol)
    return (sig * iv).div(iv.sum(axis=1), axis=0).fillna(0.0)


def trail_states(c, h, l, atr, up, dn, mult, long_only=False, init_mult=None, arm_r=None, give_r=None, max_bars=None):
    """Trailing-stop positions per bar for one asset. Closes only (the decision is made at the close)."""
    n = len(c)
    pos = np.zeros(n)
    side, ext, stop, R, entry, ei = 0, 0.0, 0.0, 0.0, 0.0, 0
    for i in range(n):
        a = atr[i]
        if side != 0:
            if side == 1:
                ext = max(ext, c[i])
                if arm_r is None:
                    if np.isfinite(a):
                        stop = max(stop, ext - mult * a)
                elif ext - entry >= arm_r * R:
                    stop = max(stop, ext - give_r * R)
                if c[i] < stop or (max_bars and i - ei >= max_bars):
                    side = 0
            else:
                ext = min(ext, c[i])
                if arm_r is None:
                    if np.isfinite(a):
                        stop = min(stop, ext + mult * a)
                elif entry - ext >= arm_r * R:
                    stop = min(stop, ext + give_r * R)
                if c[i] > stop or (max_bars and i - ei >= max_bars):
                    side = 0
        if side == 0 and np.isfinite(a) and a > 0:
            if up[i]:
                side, entry, ext, R, ei = 1, c[i], c[i], (init_mult or mult) * a, i
                stop = entry - R
            elif dn[i] and not long_only:
                side, entry, ext, R, ei = -1, c[i], c[i], (init_mult or mult) * a, i
                stop = entry + R
        pos[i] = side
    return pos


def per_coin(C, fn):
    out = np.zeros(C.shape)
    for j in range(C.shape[1]):
        out[:, j] = fn(j)
    return pd.DataFrame(out, index=C.index, columns=C.columns)


def don_signals(C, H, L, n):
    up = C > H.rolling(n).max().shift(1)
    dn = C < L.rolling(n).min().shift(1)
    return up, dn


def supertrend_dir(c, h, l, period, mult):
    n = len(c)
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
    a = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().values
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fu, fl, d = ub.copy(), lb.copy(), np.zeros(n)
    d[0] = 0
    for i in range(1, n):
        if not np.isfinite(a[i]):
            continue
        fu[i] = min(ub[i], fu[i - 1]) if c[i - 1] <= fu[i - 1] else ub[i]
        fl[i] = max(lb[i], fl[i - 1]) if c[i - 1] >= fl[i - 1] else lb[i]
        d[i] = 1 if c[i] > fu[i - 1] else (-1 if c[i] < fl[i - 1] else d[i - 1])
    return d


def kama(c, er_n, fast, slow):
    n = len(c)
    out = np.full(n, np.nan)
    fa, sl = 2.0 / (fast + 1), 2.0 / (slow + 1)
    if n <= er_n:
        return out
    out[er_n] = c[er_n]
    ch = np.abs(c[er_n:] - c[:-er_n])
    vol = pd.Series(np.abs(np.diff(c, prepend=c[0]))).rolling(er_n).sum().values
    for i in range(er_n + 1, n):
        er = abs(c[i] - c[i - er_n]) / vol[i] if vol[i] > 0 else 0.0
        sc = (er * (fa - sl) + sl) ** 2
        out[i] = out[i - 1] + sc * (c[i] - out[i - 1])
    return out


def psar_dir(h, l, af0=0.02, afmax=0.2):
    n = len(h)
    d = np.zeros(n)
    if n < 3:
        return d
    up, sar, ep, af = True, l[0], h[0], af0
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], af0
            elif h[i] > ep:
                ep, af = h[i], min(af + af0, afmax)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], af0
            elif l[i] < ep:
                ep, af = l[i], min(af + af0, afmax)
        d[i] = 1 if up else -1
    return d


def bull_btc(C, span):
    return C["BTC"] > C["BTC"].ewm(span=span, adjust=False).mean()


# ================================================================ q15: 15-minute lessons (market c15)
def q15_dc(C, H, L, n=640, ema_n=1600, regime=True, long_only=False, vol_scale=False, session=False, weekend_flat=False):
    N = C.shape[1]
    up, dn = don_signals(C, H, L, n)
    mu, md = H.rolling(n // 2).max().shift(1), L.rolling(n // 2).min().shift(1)
    e = ema_df(C, ema_n)
    bull = bull_btc(C, 3200)
    gl = up & (C > e)
    gs = (dn & (C < e)) & (not long_only)
    if regime:
        gl = gl.mul(bull, axis=0)
        gs = gs.mul(~bull, axis=0)
    st = hold_state(gl, C < md) - hold_state(gs, C > mu)
    if vol_scale:
        rng = (H.rolling(16).max() - L.rolling(16).min()) / C
        iv = 1.0 / rng.ewm(span=224, adjust=False).mean().replace(0, np.nan)
        w = (st * iv).div(iv.sum(axis=1), axis=0).fillna(0.0)
    else:
        w = st / N
    ht = hold_time(C.index)
    if session:
        w = w.mul(((ht.hour >= 13) & (ht.hour < 21)).astype(float), axis=0)
    if weekend_flat:
        wd, hr = ht.weekday, ht.hour
        flat = (wd == 5) | (wd == 6) | ((wd == 4) & (hr >= 21))
        w = w.mul((~flat).astype(float), axis=0)
    return w


def q15_pullback(C, H, L):
    N = C.shape[1]
    e96 = ema_df(C, 192)
    trend_up = (ema_df(C, 800) > ema_df(C, 3200)) & bull_btc(C, 3200).values.reshape(-1, 1)
    trend_dn = (ema_df(C, 800) < ema_df(C, 3200)) & (~bull_btc(C, 3200)).values.reshape(-1, 1)
    cross_up = (C > e96) & (C.shift(1) <= e96.shift(1))
    cross_dn = (C < e96) & (C.shift(1) >= e96.shift(1))
    lg = hold_state(cross_up & trend_up, C < e96)
    sh = hold_state(cross_dn & trend_dn, C > e96)
    return (lg - sh) / N


def q15_xs_regime(C, H, L, n=2880, k=3, every=96):
    r = np.log(C / C.shift(n))
    rs = r.sub(r.median(axis=1), axis=0)
    rk = rs.rank(axis=1)
    N = C.shape[1]
    bull = bull_btc(C, 3200)
    w = Z(C)
    w[rk > N - k] = 1.0 / k
    w = w.mul(bull, axis=0)
    ws = Z(C)
    ws[rk <= k] = -1.0 / k
    w = w + ws.mul(~bull, axis=0)
    return reb(w, C, every)


def q15_fade(C, H, L, n=480, k=4.0, hold=4):
    R = C.pct_change(fill_method=None)
    z = R / R.rolling(n).std()
    lg, sh = z < -k, z > k
    pos = Z(C)
    for h in range(hold):
        pos += lg.shift(h).fillna(False).astype(float) - sh.shift(h).fillna(False).astype(float)
    return pos / C.shape[1]


# ================================================================ q4h: 4-hour lessons (market crypto)
def q4h_er_donchian(C, H, L, n=240, er_n=240, thr=0.25):
    up, dn = don_signals(C, H, L, n)
    mu, md = H.rolling(n // 2).max().shift(1), L.rolling(n // 2).min().shift(1)
    gate = er_df(C, er_n) > thr
    return (hold_state(up & gate, C < md) - hold_state(dn & gate, C > mu)) / C.shape[1]


def q4h_trail(C, H, L, n=240, mult=4.0, atr_n=60, long_only=False, init_mult=None, arm_r=None, give_r=None, max_bars=None):
    up, dn = don_signals(C, H, L, n)
    a = atr_df(C, H, L, atr_n)
    cc, hh, ll, aa, uu, dd = C.values, H.values, L.values, a.values, up.values, dn.values
    pos = per_coin(C, lambda j: trail_states(cc[:, j], hh[:, j], ll[:, j], aa[:, j], uu[:, j], dd[:, j], mult, long_only,
                                             init_mult, arm_r, give_r, max_bars))
    return pos / C.shape[1]


def q4h_volatile_only(C, H, L, n=240, vol_n=360, top=8, every=42):
    st = core.donchian_ls(C, H, L, n=n) * C.shape[1]
    vol = C.pct_change(fill_method=None).rolling(vol_n).std()
    rk = vol.rank(axis=1, ascending=False)
    m = (rk <= top).astype(float)
    m = reb(m, C, every)
    return st * m / top


def q4h_invvol(C, H, L, n=240, vol_n=360):
    st = core.donchian_ls(C, H, L, n=n) * C.shape[1]
    return inv_vol_norm(st, C, vol_n)


def q4h_donchian_regime(C, H, L, n=240, ema_n=1200):
    up, dn = don_signals(C, H, L, n)
    mu, md = H.rolling(n // 2).max().shift(1), L.rolling(n // 2).min().shift(1)
    bull = bull_btc(C, ema_n)
    return (hold_state(up.mul(bull, axis=0), C < md) - hold_state(dn.mul(~bull, axis=0), C > mu)) / C.shape[1]


def q4h_ema_cross(C, H, L, fast=300, slow=1200):
    return np.sign(ema_df(C, fast) - ema_df(C, slow)).fillna(0.0) / C.shape[1]


def q4h_supertrend(C, H, L, period=60, mult=3.0):
    cc, hh, ll = C.values, H.values, L.values
    d = per_coin(C, lambda j: supertrend_dir(cc[:, j], hh[:, j], ll[:, j], period, mult))
    return d / C.shape[1]


def q4h_pullback(C, H, L, n=240, recent=60, fast=120, slow=360):
    up, _ = don_signals(C, H, L, n)
    recent_bo = up.rolling(recent).max().fillna(0).astype(bool)
    ef, es = ema_df(C, fast), ema_df(C, slow)
    entry = recent_bo & (C <= ef * 1.01) & (C > es)
    return hold_state(entry, C < es) / C.shape[1]


# ================================================================ my_: my own picks
def my_goldsilver(C, H, L, n=120, k=2.0):
    z = np.log(C["GLD"] / C["SLV"])
    z = (z - z.rolling(n).mean()) / z.rolling(n).std()
    a = hs1(z > k, z < 0)       # silver cheap vs gold: long SLV, short GLD
    b = hs1(z < -k, z > 0)      # gold cheap vs silver
    w = Z(C)
    w["SLV"] = 0.5 * a - 0.5 * b
    w["GLD"] = -0.5 * a + 0.5 * b
    return w


def my_spy_tlt(C, H, L, n=126, every=21):
    m = C[["SPY", "TLT"]] / C[["SPY", "TLT"]].shift(n) - 1
    w = Z(C)
    w["SPY"] = ((m.SPY >= m.TLT) & (m.SPY > 0)).astype(float)
    w["TLT"] = ((m.TLT > m.SPY) & (m.TLT > 0)).astype(float)
    return reb(w, C, every)


def my_vix_jump(C, H, L, jump=0.20, hold=5):
    v = vix_on(C)
    ev = (v / v.shift(1) - 1) > jump
    on = ev.copy().astype(float)
    for h in range(1, hold):
        on = np.maximum(on, ev.shift(h).fillna(False).astype(float))
    w = Z(C)
    w["SPY"] = on
    return w


def my_eth_btc(C, H, L, n=180):
    alts = [c for c in C.columns if c != "BTC"]
    strong = (C["ETH"] / C["ETH"].shift(n)) > (C["BTC"] / C["BTC"].shift(n))
    w = Z(C)
    for c in alts:
        w[c] = strong.astype(float) / len(alts)
    w["BTC"] = (~strong).astype(float)
    return w


def my_sector_rotation(C, H, L, n=126, k=3, every=21):
    sec = _cols(C, "XLK XLF XLE XLV XLY XLP XLI XLU XLB".split())
    m = C[sec] / C[sec].shift(n) - 1
    rk = m.rank(axis=1, ascending=False)
    w = _full(C, (rk <= k).astype(float) / k)
    return reb(w, C, every)


def my_minvol(C, H, L, n=60, k=5, every=21):
    cols = _cols(C, ETF_GROUPS["index"] + ETF_GROUPS["sector"] + ETF_GROUPS["bond"])
    vol = C[cols].pct_change(fill_method=None).rolling(n).std()
    rk = vol.rank(axis=1)
    return reb(_full(C, (rk <= k).astype(float) / k), C, every)


def my_credit_regime(C, H, L, n=100):
    ratio = C["HYG"] / C["IEF"]
    risk_on = ratio > ratio.rolling(n).mean()
    w = Z(C)
    w["SPY"] = risk_on.astype(float)
    w["IEF"] = (~risk_on).astype(float)
    return w


def my_em_dm(C, H, L, n=63, every=21):
    m = C[["EEM", "EFA"]] / C[["EEM", "EFA"]].shift(n) - 1
    w = Z(C)
    w["EEM"] = ((m.EEM >= m.EFA) & (m.EEM > 0)).astype(float)
    w["EFA"] = ((m.EFA > m.EEM) & (m.EFA > 0)).astype(float)
    return reb(w, C, every)


def my_fng_contrarian(C, H, L, buy=30, sell=50):
    f = fng_on(C)
    w = Z(C)
    w["BTC"] = hs1(f < buy, f >= sell)
    return w


def my_er_trending(C, H, L, er_n=360, ema_n=600, k=5, every=42):
    er = er_df(C, er_n)
    elig = (C > ema_df(C, ema_n))
    score = er.where(elig)
    rk = score.rank(axis=1, ascending=False)
    return reb((rk <= k).astype(float) / k, C, every)


# ================================================================ wild_: silly ideas (also luck controls)
SYN = 29.530588853
REF_NEW_MOON = pd.Timestamp("2000-01-06 18:14")


def moon_phase(idx):
    return np.asarray(((idx - REF_NEW_MOON) / pd.Timedelta(days=1)) % SYN / SYN)


def wild_moon(C, H, L, first_half=True):
    ph = moon_phase(hold_time(C.index))
    on = (ph < 0.5) if first_half else (ph >= 0.5)
    w = Z(C)
    w["BTC"] = on.astype(float)
    return w


def day_number(idx):
    return np.asarray((hold_time(idx).normalize() - pd.Timestamp(0)).days).astype(np.int64)


def wild_random_daily(C, H, L, seed=1):
    d = day_number(C.index)
    N = C.shape[1]
    pick = ((d * 2654435761 + seed * 40503) % (2 ** 32)) % N
    w = np.zeros(C.shape)
    w[np.arange(len(C)), pick] = 1.0
    return pd.DataFrame(w, index=C.index, columns=C.columns)


def wild_random_ls_weekly(C, H, L, k=5, seed=7):
    d = day_number(C.index) // 7
    N = C.shape[1]
    w = np.zeros(C.shape)
    for wk in np.unique(d):
        perm = np.random.default_rng(int(wk) * 1000 + seed).permutation(N)
        row = np.zeros(N)
        row[perm[:k]] = 1.0 / k
        row[perm[k:2 * k]] = -1.0 / k
        w[d == wk] = row
    return pd.DataFrame(w, index=C.index, columns=C.columns)


def wild_prime_days(C, H, L):
    primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31}
    day = hold_time(C.index).day
    w = Z(C)
    w["BTC"] = np.array([1.0 if x in primes else 0.0 for x in day])
    return w


def wild_hot_hand(C, H, L, bars=6, worst=False):
    r = C / C.shift(bars) - 1
    rk = r.rank(axis=1, ascending=worst)
    w = Z(C)
    w[rk == 1] = 1.0
    return reb(w, C, bars)


def wild_alphabet(C, H, L):
    names = sorted(C.columns)
    wk = (day_number(C.index) // 7) % len(names)
    w = np.zeros(C.shape)
    pos = {c: i for i, c in enumerate(C.columns)}
    for k, nm in enumerate(names):
        w[wk == k, pos[nm]] = 1.0
    return pd.DataFrame(w, index=C.index, columns=C.columns)


def wild_santa_basket(C, H, L):
    ht = hold_time(C.index)
    md = ht.month * 100 + ht.day
    on = ((md >= 1215) | (md <= 105)).astype(float)
    return pd.DataFrame(np.outer(on, np.ones(C.shape[1])) / C.shape[1], index=C.index, columns=C.columns)


def wild_alpha_faller(C, H, L, u="UNLEV"):
    cols = sorted(_cols(C, UNIV[u]))
    fell = (C[cols] < C[cols].shift(1))
    first = fell.values.argmax(axis=1)
    anyf = fell.values.any(axis=1)
    w = np.zeros((len(C), len(cols)))
    w[np.arange(len(C)), first] = anyf.astype(float)
    return _full(C, pd.DataFrame(w, index=C.index, columns=cols))


# ================================================================ web_: ideas found on the web
def web_ibs(C, H, L, tick="SPY", lo=0.25):
    ibs = (C[tick] - L[tick]) / (H[tick] - L[tick]).replace(0, np.nan)
    w = Z(C)
    w[tick] = hs1(ibs < lo, C[tick] > C[tick].shift(1))
    return w


def web_ibs_xs(C, H, L, u="index"):
    cols = _cols(C, ETF_GROUPS[u])
    ibs = ((C[cols] - L[cols]) / (H[cols] - L[cols]).replace(0, np.nan))
    lo = ibs.rank(axis=1) == 1
    hi = ibs.rank(axis=1, ascending=False) == 1
    w = Z(C)
    w[cols] = lo.astype(float) - hi.astype(float)
    return w


def tom_flag(idx):
    ht = hold_time(idx)
    month_start = ht.values.astype("datetime64[M]").astype("datetime64[D]")
    bdnum = np.busday_count(month_start, ht.values.astype("datetime64[D]")) + 1
    return (bdnum <= 3).astype(float)


def web_tom(C, H, L, tick="SPY"):
    w = Z(C)
    w[tick] = tom_flag(C.index)
    return w


def web_const(C, H, L, tick="SPY"):
    w = Z(C)
    w[tick] = 1.0
    return w


def web_faber(C, H, L, assets=("SPY", "EFA", "IEF", "IYR", "DBA"), n=210):
    a = _cols(C, list(assets))
    return _full(C, (C[a] > C[a].rolling(n).mean()).astype(float) / len(a))


def web_dual_momentum(C, H, L, n=252, every=21):
    m = C[["SPY", "EFA"]] / C[["SPY", "EFA"]].shift(n) - 1
    best_spy = m.SPY >= m.EFA
    best = np.where(best_spy, m.SPY, m.EFA)
    w = Z(C)
    w["SPY"] = (best_spy & (best > 0)).astype(float)
    w["EFA"] = ((~best_spy) & (best > 0)).astype(float)
    w["IEF"] = (best <= 0).astype(float)
    return reb(w, C, every)


def web_weekdays(C, H, L, days=(4, 5, 6, 0)):
    wd = hold_time(C.index).weekday
    w = Z(C)
    w["BTC"] = np.isin(wd, list(days)).astype(float)
    return w


def web_fng_extremes(C, H, L, lo=20, hi=80):
    f = fng_on(C)
    w = Z(C)
    w["BTC"] = hs1(f <= lo, f > 40) - hs1(f >= hi, f < 60)
    return w


def web_vix_level(C, H, L, enter=25, leave=20):
    v = vix_on(C)
    w = Z(C)
    w["SPY"] = hs1(v > enter, v < leave)
    return w


def web_connors_vix(C, H, L, mult=1.10, n=10):
    v = vix_on(C)
    sma = v.rolling(n).mean()
    w = Z(C)
    w["SPY"] = hs1(v > sma * mult, v < sma)
    return w


def web_turtle(C, H, L, entry=120, exit_=60):
    up, dn = don_signals(C, H, L, entry)
    xl, xs = L.rolling(exit_).min().shift(1), H.rolling(exit_).max().shift(1)
    return (hold_state(up, C < xl) - hold_state(dn, C > xs)) / C.shape[1]


def web_months(C, H, L, months=(10, 11, 12, 1, 2, 3, 4), tick="BTC"):
    m = hold_time(C.index).month
    w = Z(C)
    w[tick] = np.isin(m, list(months)).astype(float)
    return w


def web_mayer(C, H, L, n=1200, cap=2.4):
    sma = C["BTC"].rolling(n).mean()
    mm = C["BTC"] / sma
    w = Z(C)
    w["BTC"] = ((mm > 1.0) & (mm < cap)).astype(float)
    return w


HALVINGS = [pd.Timestamp(x) for x in ("2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20")]


def web_halving(C, H, L, weeks=80):
    ht = hold_time(C.index)
    on = np.zeros(len(ht))
    for h in HALVINGS:
        on = np.maximum(on, ((ht >= h) & (ht < h + pd.Timedelta(weeks=weeks))).astype(float))
    w = Z(C)
    w["BTC"] = on
    return w


# ================================================================ near_: close to what we learned
def near_kama(C, H, L, er_n=40, fast=2, slow=30):
    cc = C.values
    k = per_coin(C, lambda j: np.nan_to_num(np.sign(cc[:, j] - kama(cc[:, j], er_n, fast, slow))))
    return k / C.shape[1]


def near_ichimoku(C, H, L, t=54, k=156, s=312):
    ten = (H.rolling(t).max() + L.rolling(t).min()) / 2
    kij = (H.rolling(k).max() + L.rolling(k).min()) / 2
    a = ((ten + kij) / 2).shift(k)
    b = ((H.rolling(s).max() + L.rolling(s).min()) / 2).shift(k)
    top, bot = np.maximum(a, b), np.minimum(a, b)
    return ((C > top).astype(float) - (C < bot).astype(float)) / C.shape[1]


def near_multispeed(C, H, L, vol_n=360):
    pairs = ((8, 32), (16, 64), (32, 128), (64, 256), (128, 512))
    sig = sum(np.sign(ema_df(C, f) - ema_df(C, s)) for f, s in pairs) / len(pairs)
    return inv_vol_norm(sig.fillna(0.0), C, vol_n)


def near_tsmom_vol(C, H, L, n=540, vol_n=360, cols=None):
    cols = cols or list(C.columns)
    s = np.sign(C[cols] / C[cols].shift(n) - 1).fillna(0.0)
    return _full(C, inv_vol_norm(s, C[cols], vol_n))


def near_er_tsmom(C, H, L, u="UNLEV", n=126, er_n=60, thr=0.3):
    cols = _cols(C, UNIV[u])
    s = np.sign(C[cols] / C[cols].shift(n) - 1).fillna(0.0) * (er_df(C[cols], er_n) > thr)
    return _full(C, s / len(cols))


def near_donchian_trail(C, H, L, u="UNLEV", n=55, mult=3.0, atr_n=20):
    cols = _cols(C, UNIV[u])
    c, h, l = C[cols], H[cols], L[cols]
    up, dn = don_signals(c, h, l, n)
    a = atr_df(c, h, l, atr_n)
    cc, hh, ll, aa, uu, dd = c.values, h.values, l.values, a.values, up.values, dn.values
    pos = per_coin(c, lambda j: trail_states(cc[:, j], hh[:, j], ll[:, j], aa[:, j], uu[:, j], dd[:, j], mult, True))
    return _full(C, pos / len(cols))


def near_golden(C, H, L, u="EQ+COM", fast=50, slow=200):
    cols = _cols(C, UNIV[u])
    return _full(C, (ema_df(C[cols], fast) > ema_df(C[cols], slow)).astype(float) / len(cols))


def near_supertrend_etf(C, H, L, u="HIVOL", period=10, mult=3.0):
    cols = _cols(C, UNIV[u])
    cc, hh, ll = C[cols].values, H[cols].values, L[cols].values
    d = per_coin(C[cols], lambda j: supertrend_dir(cc[:, j], hh[:, j], ll[:, j], period, mult))
    return _full(C, d / len(cols))


def adx_df(C, H, L, n):
    up, dn = H.diff(), -L.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    a = atr_df(C, H, L, n)
    pdi = 100 * pdm.ewm(alpha=1.0 / n, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1.0 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False).mean()


def near_adx_donchian(C, H, L, n=240, adx_n=84, thr=25):
    up, dn = don_signals(C, H, L, n)
    mu, md = H.rolling(n // 2).max().shift(1), L.rolling(n // 2).min().shift(1)
    g = adx_df(C, H, L, adx_n) > thr
    return (hold_state(up & g, C < md) - hold_state(dn & g, C > mu)) / C.shape[1]


def near_keltner(C, H, L, n=120, atr_n=60, mult=2.0):
    mid = ema_df(C, n)
    a = atr_df(C, H, L, atr_n)
    up, dn = C > mid + mult * a, C < mid - mult * a
    return (hold_state(up, C < mid) - hold_state(dn, C > mid)) / C.shape[1]


def near_bb_breakout(C, H, L, n=120, k=2.0):
    m, s = C.rolling(n).mean(), C.rolling(n).std()
    return (hold_state(C > m + k * s, C < m) - hold_state(C < m - k * s, C > m)) / C.shape[1]


def near_bb_dip(C, H, L, n=120, k=2.0, trend=1200):
    m, s = C.rolling(n).mean(), C.rolling(n).std()
    return hold_state((C < m - k * s) & (C > ema_df(C, trend)), C > m) / C.shape[1]


def near_sar(C, H, L, af0=0.02, afmax=0.2):
    hh, ll = H.values, L.values
    return per_coin(C, lambda j: psar_dir(hh[:, j], ll[:, j], af0, afmax)) / C.shape[1]


def near_vr_donchian(C, H, L, n=240, win=360, q=10, thr=1.15):
    R = C.pct_change(fill_method=None)
    vr = C.pct_change(q, fill_method=None).rolling(win).var() / (q * R.rolling(win).var())
    up, dn = don_signals(C, H, L, n)
    mu, md = H.rolling(n // 2).max().shift(1), L.rolling(n // 2).min().shift(1)
    g = vr > thr
    return (hold_state(up & g, C < md) - hold_state(dn & g, C > mu)) / C.shape[1]


def near_tanh(C, H, L, n=180, steps=4):
    r = C.pct_change(n, fill_method=None)
    vol = C.pct_change(fill_method=None).rolling(n).std() * np.sqrt(n)
    z = (r / vol).replace([np.inf, -np.inf], np.nan)
    return (np.round(np.tanh(z) * steps) / steps).fillna(0.0) / C.shape[1]


def near_hybrid(C, H, L, er_n=360, thr=0.2):
    trending = (er_df(C[["BTC"]], er_n)["BTC"] > thr)
    trend_w = core.donchian_ls(C, H, L, n=240)
    mr = near_bb_dip(C, H, L)
    return trend_w.mul(trending.astype(float), axis=0) + mr.mul((~trending).astype(float), axis=0)


def near_residual_mom(C, H, L, n=180, k=5, every=42, beta_n=180):
    R = C.pct_change(fill_method=None).fillna(0.0)
    rb = R["BTC"]
    beta = R.rolling(beta_n).cov(rb).div(rb.rolling(beta_n).var(), axis=0).fillna(1.0)
    res = (R - beta.shift(1) * rb.values.reshape(-1, 1)).rolling(n).sum()
    res["BTC"] = np.nan
    rk = res.rank(axis=1)
    N = res.notna().sum(axis=1)
    w = Z(C)
    w[rk.gt(N - k, axis=0)] = 1.0 / k
    w[rk <= k] = -1.0 / k
    w = reb(w, C, every)
    w["BTC"] = -(w.drop(columns="BTC") * beta.shift(1).drop(columns="BTC")).sum(axis=1)
    return w


def near_squeeze(C, H, L, n=120, q=0.2, look=720, recent=12, k=2.0):
    m, s = C.rolling(n).mean(), C.rolling(n).std()
    bw = 4 * s / m
    sq = (bw <= bw.rolling(look).quantile(q)).rolling(recent).max().fillna(0).astype(bool)
    up, dn = C > m + k * s, C < m - k * s
    return (hold_state(up & sq, C < m) - hold_state(dn & sq, C > m)) / C.shape[1]


# ================================================================ win_: well-known strategies
def win_fixed(C, H, L, weights=None):
    w = Z(C)
    for t, x in weights.items():
        w[t] = x
    return w


def win_riskparity(C, H, L, assets=("SPY", "TLT", "IEF", "GLD", "DBA"), n=60):
    a = _cols(C, list(assets))
    vol = C[a].pct_change(fill_method=None).rolling(n).std().replace(0, np.nan)
    iv = 1.0 / vol
    return _full(C, iv.div(iv.sum(axis=1), axis=0))


def win_rotation(C, H, L, assets=None, n=126, k=3, every=21):
    a = _cols(C, list(assets))
    m = C[a] / C[a].shift(n) - 1
    rk = m.rank(axis=1, ascending=False)
    w = _full(C, ((rk <= k) & (m > 0)).astype(float) / k)
    return reb(w, C, every)


def win_paired(C, H, L, a="SPY", b="TLT", n=21, every=21):
    m = C[[a, b]] / C[[a, b]].shift(n) - 1
    w = Z(C)
    w[a] = (m[a] >= m[b]).astype(float)
    w[b] = (m[b] > m[a]).astype(float)
    return reb(w, C, every)


def win_lowvol(C, H, L, n=60, k=10, every=21):
    cols = _cols(C, ETF_GROUPS["index"] + ETF_GROUPS["sector"])
    vol = C[cols].pct_change(fill_method=None).rolling(n).std()
    return reb(_full(C, (vol.rank(axis=1) <= k).astype(float) / k), C, every)


def win_sector_12_1(C, H, L, k=3, every=21):
    sec = _cols(C, "XLK XLF XLE XLV XLY XLP XLI XLU XLB".split())
    m = C[sec] / C[sec].shift(252) - C[sec] / C[sec].shift(21)
    return reb(_full(C, (m.rank(axis=1, ascending=False) <= k).astype(float) / k), C, every)


def win_cta3(C, H, L, u="UNLEV", vol_n=60):
    cols = _cols(C, UNIV[u])
    c = C[cols]
    sig = sum(np.sign(ema_df(c, f) - ema_df(c, s)) for f, s in ((10, 40), (20, 80), (50, 200))) / 3.0
    return _full(C, inv_vol_norm(sig.fillna(0.0), c, vol_n))


def win_sma_hold(C, H, L, tickers=("BTC",), n=1200):
    a = _cols(C, list(tickers))
    return _full(C, (C[a] > C[a].rolling(n).mean()).astype(float) / len(a))


def win_crypto_mom_top(C, H, L, n=540, k=5, every=180, ema_n=1200):
    m = C / C.shift(n) - 1
    w = (m.rank(axis=1, ascending=False) <= k).astype(float) / k
    w = w.mul(bull_btc(C, ema_n), axis=0)
    return reb(w, C, every)


def win_switch(C, H, L, risk="QQQ", safe="TLT", n=200):
    on = C[risk] > C[risk].rolling(n).mean()
    w = Z(C)
    w[risk] = on.astype(float)
    w[safe] = (~on).astype(float)
    return w


def win_tqqq_vix(C, H, L, n=200, vix=30):
    on = (C["TQQQ"] > C["TQQQ"].rolling(n).mean()) & (vix_on(C) < vix)
    w = Z(C)
    w["TQQQ"] = on.astype(float)
    return w


def win_rsi2_spy(C, H, L, lo=5, ex=70):
    r = rsi(C[["SPY"]], 2)["SPY"]
    up = C["SPY"] > C["SPY"].rolling(200).mean()
    w = Z(C)
    w["SPY"] = hs1((r < lo) & up, r > ex)
    return w


def win_three_down(C, H, L):
    c = C["SPY"]
    down3 = (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3))
    up = c > c.rolling(200).mean()
    w = Z(C)
    w["SPY"] = hs1(down3 & up, c > c.shift(1))
    return w


def win_santa_spy(C, H, L):
    ht = hold_time(C.index)
    md = ht.month * 100 + ht.day
    on = ((md >= 1224) | (md <= 103)).astype(float)
    w = Z(C)
    w["SPY"] = on
    return w


# ================================================================ registration
UNLEV_CORE = ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "DBA", "IYR")

# ---- q15 (10)
reg("q15_dc640_regime", "c15", q15_dc, 1, False, "15m Donchian 6.7d + EMA 16d + BTC regime, long/short", n=640)
reg("q15_dc640_longonly", "c15", q15_dc, 1, False, "same, long only (flat when BTC is bearish)", n=640, long_only=True)
reg("q15_dc1280_regime", "c15", q15_dc, 1, False, "15m Donchian 13d + BTC regime", n=1280)
reg("q15_dc320_regime", "c15", q15_dc, 1, False, "15m Donchian 3.3d + BTC regime", n=320)
reg("q15_pullback_trend", "c15", q15_pullback, 1, False, "enter on a 15m cross of the 2-day EMA, in the direction of the 4h trend + BTC regime")
reg("q15_dc640_invvol", "c15", q15_dc, 1, False, "Donchian 6.7d regime, weights by inverse volatility", n=640, vol_scale=True)
reg("q15_xs_rs_regime", "c15", q15_xs_regime, 1, False, "daily: top/bottom 3 by demeaned 30d strength, gated by BTC regime")
reg("q15_dc640_us_session", "c15", q15_dc, 1, False, "same signal, holds only 13:00-21:00 UTC", n=640, session=True)
reg("q15_dc640_weekend_flat", "c15", q15_dc, 1, False, "same signal, flat from Friday 21:00 to Sunday night", n=640, weekend_flat=True)
reg("q15_fade_control", "c15", q15_fade, 1, False, "CONTROL: fade a 4-sigma 15m bar, hold 1h (the lessons say costs kill this)")

# ---- q4h (10)
reg("q4h_er_donchian", "crypto", q4h_er_donchian, 1, False, "Donchian 40d only while Kaufman ER(40d) > 0.25")
reg("q4h_chandelier_ls", "crypto", q4h_trail, 1, False, "Donchian 40d entry, 4 ATR chandelier trail, long/short", n=240, mult=4.0, atr_n=60)
reg("q4h_volatile_only", "crypto", q4h_volatile_only, 1, False, "Donchian 40d only on the 8 most volatile coins (reselected weekly)")
reg("q4h_invvol_donchian", "crypto", q4h_invvol, 1, False, "Donchian 40d, weights by inverse volatility")
reg("q4h_trail_2R_give1R", "crypto", q4h_trail, 1, False, "stop 2 ATR; after +2R trail 1R behind the extreme (the m15 rule on 4h)", n=240, init_mult=2.0, arm_r=2.0, give_r=1.0, atr_n=60, mult=2.0)
reg("q4h_donchian_btc_regime", "crypto", q4h_donchian_regime, 1, False, "Donchian 40d: longs only when BTC > EMA 200d, shorts only below")
reg("q4h_golden_cross", "crypto", q4h_ema_cross, 1, False, "EMA 50d vs 200d cross, long/short")
reg("q4h_supertrend", "crypto", q4h_supertrend, 1, False, "Supertrend (10d, 3x), long/short")
reg("q4h_donchian_timestop", "crypto", q4h_trail, 1, False, "Donchian 40d entry, 6x ATR trail, forced exit after 30 days", n=240, mult=6.0, atr_n=60, max_bars=180)
reg("q4h_breakout_pullback", "crypto", q4h_pullback, 1, False, "buy the first dip to the 20d EMA after a 40d breakout, while above the 60d EMA")

# ---- my (10)
reg("my_gold_silver_ratio", "etf", my_goldsilver, 1, False, "gold/silver ratio 2-sigma mean reversion (long the cheap metal, short the other)", cost=0.0005)
reg("my_spy_tlt_switch", "etf", my_spy_tlt, 1, False, "monthly: the stronger of SPY and TLT over 6 months, cash if both negative", cost=0.0005)
reg("my_vix_jump_spy", "etf", my_vix_jump, 1, False, "buy SPY for 5 days after VIX jumps 20% in a day", cost=0.0005)
reg("my_eth_btc_rotation", "crypto", my_eth_btc, 1, False, "alts basket while ETH beats BTC over 30d, else BTC")
reg("my_sector_rotation", "etf", my_sector_rotation, 1, False, "monthly: top 3 of 9 sector ETFs by 6-month momentum", cost=0.0005)
reg("my_min_vol", "etf", my_minvol, 1, False, "monthly: the 5 least volatile of index, sector and bond ETFs", cost=0.0005)
reg("my_credit_regime", "etf", my_credit_regime, 1, False, "SPY while HYG/IEF is above its 100d average, else IEF", cost=0.0005)
reg("my_em_vs_dm", "etf", my_em_dm, 1, False, "monthly: EEM or EFA, whichever is stronger over 3 months, cash if negative", cost=0.0005)
reg("my_fear_greed_buy", "crypto", my_fng_contrarian, 1, False, "buy BTC when Fear&Greed < 30, sell at 50")
reg("my_er_trending_top5", "crypto", my_er_trending, 1, False, "weekly: the 5 most trending (ER) coins that are above their 100d EMA")

# ---- wild (10)
reg("wild_moon_new_to_full", "crypto", wild_moon, 1, False, "BTC from new moon to full moon", first_half=True)
reg("wild_moon_full_to_new", "crypto", wild_moon, 1, False, "BTC from full moon to new moon", first_half=False)
reg("wild_random_coin_daily", "crypto", wild_random_daily, 1, False, "LUCK CONTROL: a random coin every day", seed=1)
reg("wild_random_coin_daily_b", "crypto", wild_random_daily, 1, False, "LUCK CONTROL: another random coin-a-day sequence", seed=2)
reg("wild_random_ls_weekly", "crypto", wild_random_ls_weekly, 1, False, "LUCK CONTROL: 5 random longs and 5 random shorts every week")
reg("wild_prime_days", "crypto", wild_prime_days, 1, False, "BTC only on prime days of the month")
reg("wild_hot_hand", "crypto", wild_hot_hand, 1, False, "daily: yesterday's best coin", bars=6, worst=False)
reg("wild_yesterdays_loser", "crypto", wild_hot_hand, 1, False, "daily: yesterday's worst coin", bars=6, worst=True)
reg("wild_alphabet_week", "crypto", wild_alphabet, 1, False, "a different coin each week, in alphabetical order")
reg("wild_alpha_faller", "etf", wild_alpha_faller, 1, False, "daily: the alphabetically first ETF that fell yesterday", cost=0.0005)

# ---- web (20)
reg("web_ibs_spy", "etf", web_ibs, 1, False, "buy SPY when its close is in the bottom quarter of the day's range, sell on a higher close", cost=0.0003, tick="SPY")
reg("web_ibs_qqq", "etf", web_ibs, 1, False, "the same on QQQ", cost=0.0003, tick="QQQ")
reg("web_ibs_countries", "etf", web_ibs_xs, 1, False, "daily: long the lowest-IBS and short the highest-IBS index ETF", cost=0.0005, u="index")
reg("web_tom_spy", "etf", web_tom, 1, False, "turn of the month: hold SPY on the first 3 business days (bought the day before)", cost=0.0003, tick="SPY")
reg("web_tom_qqq", "etf", web_tom, 1, False, "turn of the month on QQQ", cost=0.0003, tick="QQQ")
reg("web_overnight_spy", "etf", web_const, 1, False, "buy the SPY close, sell the next open, every day", cost=0.0003, ret="co", rt=True, tick="SPY")
reg("web_overnight_qqq", "etf", web_const, 1, False, "the same on QQQ", cost=0.0003, ret="co", rt=True, tick="QQQ")
reg("web_intraday_spy", "etf", web_const, 1, False, "CONTROL: buy the SPY open, sell the close (the other half of the day)", cost=0.0003, ret="oc", rt=True, tick="SPY")
reg("web_faber_gtaa5", "etf", web_faber, 1, False, "Faber: 5 asset classes, each held while above its 10-month average", cost=0.0005)
reg("web_dual_momentum", "etf", web_dual_momentum, 1, False, "Antonacci: SPY vs EFA by 12-month return, bonds if negative, monthly", cost=0.0005)
reg("web_btc_weekend", "crypto", web_weekdays, 1, False, "BTC Friday to Monday only", days=(4, 5, 6, 0))
reg("web_btc_mon_sat", "crypto", web_weekdays, 1, False, "BTC on Mondays and Saturdays only", days=(0, 5))
reg("web_fear_greed_ls", "crypto", web_fng_extremes, 1, False, "BTC long at extreme fear (<=20), short at extreme greed (>=80)")
reg("web_vix_over_25", "etf", web_vix_level, 1, False, "buy SPY while VIX is above 25 (exit under 20)", cost=0.0003)
reg("web_connors_vix", "etf", web_connors_vix, 1, False, "buy SPY when VIX closes 10% above its 10-day average, sell when it falls under", cost=0.0003)
reg("web_turtle_s1", "crypto", web_turtle, 1, False, "Turtle system 1: 20-day breakout, 10-day exit", entry=120, exit_=60)
reg("web_turtle_s2", "crypto", web_turtle, 1, False, "Turtle system 2: 55-day breakout, 20-day exit", entry=330, exit_=120)
reg("web_sell_in_may_btc", "crypto", web_months, 1, False, "BTC only from October to April", months=(10, 11, 12, 1, 2, 3, 4))
reg("web_mayer_multiple", "crypto", web_mayer, 1, False, "BTC while above its 200d average but under 2.4x it")
reg("web_halving_cycle", "crypto", web_halving, 1, False, "BTC for 80 weeks after each halving")

# ---- near (20)
reg("near_kama", "crypto", near_kama, 1, False, "price vs Kaufman adaptive average, long/short")
reg("near_ichimoku", "crypto", near_ichimoku, 1, False, "price above/below the Ichimoku cloud (daily-equivalent settings)")
reg("near_chandelier_long", "crypto", q4h_trail, 1, False, "Donchian 40d entry, 3 ATR chandelier exit, long only", n=240, mult=3.0, atr_n=132, long_only=True)
reg("near_multispeed_ema", "crypto", near_multispeed, 1, False, "5-speed EMA crossover ensemble, inverse-volatility weights")
reg("near_tsmom_volscaled", "crypto", near_tsmom_vol, 1, False, "90d time-series momentum, inverse-volatility weights, long/short")
reg("near_tsmom_etf_volscaled", "etf", near_tsmom_vol, 1, False, "12-month time-series momentum on 55 ETFs, inverse-volatility", cost=0.0005, n=252, cols=[t for t in UNIV["UNLEV"]])
reg("near_er_tsmom_etf", "etf", near_er_tsmom, 1, False, "6-month momentum on ETFs, only where ER(60d) > 0.3", cost=0.0005)
reg("near_donchian_trail_etf", "etf", near_donchian_trail, 1, False, "ETFs: 55d breakout, 3 ATR trailing exit, long only", cost=0.0005)
reg("near_golden_cross_etf", "etf", near_golden, 1, False, "EMA 50 over EMA 200 on index, sector and commodity ETFs", cost=0.0005)
reg("near_supertrend_etf", "etf", near_supertrend_etf, 1, False, "Supertrend (10, 3) on 15 volatile ETFs", cost=0.0005)
reg("near_adx_donchian", "crypto", near_adx_donchian, 1, False, "Donchian 40d only while ADX(14d) > 25")
reg("near_keltner", "crypto", near_keltner, 1, False, "Keltner channel breakout (20d EMA +- 2 ATR), exit at the mid line")
reg("near_bollinger_breakout", "crypto", near_bb_breakout, 1, False, "Bollinger (20d, 2 sigma) breakout, exit at the mean")
reg("near_bollinger_dip_uptrend", "crypto", near_bb_dip, 1, False, "buy below the lower Bollinger band while above the 200d EMA")
reg("near_parabolic_sar", "crypto", near_sar, 1, False, "Parabolic SAR, long/short")
reg("near_variance_ratio_gate", "crypto", near_vr_donchian, 1, False, "Donchian 40d only while the variance ratio shows trending (VR>1.15)")
reg("near_tanh_momentum", "crypto", near_tanh, 1, False, "position sized by tanh of the 30d momentum z-score")
reg("near_regime_hybrid", "crypto", near_hybrid, 1, False, "trend rules while BTC is trending (ER), dip-buying when it is not")
reg("near_residual_momentum", "crypto", near_residual_mom, 1, False, "weekly market-neutral: long 5 / short 5 by BTC-hedged 30d residual momentum")
reg("near_squeeze_breakout", "crypto", near_squeeze, 1, False, "Bollinger squeeze then breakout, exit at the mean")

# ---- win (20)
reg("win_permanent_portfolio", "etf", win_fixed, 1, False, "25% SPY, TLT, GLD, SHY (Harry Browne)", cost=0.0005, weights={"SPY": .25, "TLT": .25, "GLD": .25, "SHY": .25})
reg("win_risk_parity5", "etf", win_riskparity, 1, False, "inverse-volatility mix of SPY, TLT, IEF, GLD, DBA", cost=0.0005)
reg("win_60_40", "etf", win_fixed, 1, False, "CONTROL: 60% SPY, 40% TLT", cost=0.0005, weights={"SPY": .6, "TLT": .4})
reg("win_rotation_top3", "etf", win_rotation, 1, False, "monthly: top 3 of 10 asset classes by 6-month momentum", cost=0.0005, assets=UNLEV_CORE)
reg("win_faber_gtaa7", "etf", web_faber, 1, False, "Faber with 7 asset classes", cost=0.0005, assets=("SPY", "EFA", "EEM", "IEF", "TLT", "GLD", "IYR"))
reg("win_paired_switching", "etf", win_paired, 1, False, "monthly: SPY or TLT, whichever did better last month", cost=0.0005)
reg("win_low_volatility", "etf", win_lowvol, 1, False, "monthly: the 10 least volatile index and sector ETFs", cost=0.0005)
reg("win_sector_momentum_12_1", "etf", win_sector_12_1, 1, False, "monthly: top 3 sectors by 12-month minus 1-month return", cost=0.0005)
reg("win_cta_3speed", "etf", win_cta3, 1, False, "CTA style: 3-speed EMA trend on 55 ETFs, inverse volatility, long/short", cost=0.0005)
reg("win_btc_eth_sma200", "crypto", win_sma_hold, 1, False, "BTC and ETH, each held while above its 200d average", tickers=("BTC", "ETH"))
reg("win_crypto_top5_momentum", "crypto", win_crypto_mom_top, 1, False, "top 5 coins by 90d momentum, only while BTC is above its 200d EMA")
reg("win_btc_sma200", "crypto", win_sma_hold, 1, False, "BTC while above its 200d average", tickers=("BTC",))
reg("win_qqq_tlt_switch", "etf", win_switch, 1, False, "QQQ above its 200d average, otherwise TLT", cost=0.0005)
reg("win_hedgefundie", "etf", win_fixed, 1, False, "55% UPRO + 45% TMF (the 'Hedgefundie' portfolio)", cost=0.0008, weights={"UPRO": .55, "TMF": .45})
reg("win_tqqq_sma_vix", "etf", win_tqqq_vix, 1, False, "TQQQ while above its 200d average and VIX < 30", cost=0.0005)
reg("win_gold_sma200", "etf", win_sma_hold, 1, False, "GLD while above its 200d average", cost=0.0005, tickers=("GLD",), n=200)
reg("win_connors_rsi2_spy", "etf", win_rsi2_spy, 1, False, "buy SPY at RSI(2)<5 above its 200d, sell at RSI(2)>70", cost=0.0003)
reg("win_three_down_days", "etf", win_three_down, 1, False, "buy SPY after 3 down closes above its 200d, sell on an up close", cost=0.0003)
reg("win_halloween_spy", "etf", web_months, 1, False, "SPY only from November to April", cost=0.0003, months=(11, 12, 1, 2, 3, 4), tick="SPY")
reg("win_santa_rally_spy", "etf", win_santa_spy, 1, False, "SPY only around Christmas (Dec 24 - Jan 3)", cost=0.0003)
