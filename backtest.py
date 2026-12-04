"""Replay every arm over the stored history with the SAME account code the live bot uses.
Usage: python backtest.py [start-date]     (default 2025-01-01; the data starts 2024-06-01 for indicator warm-up)"""
import sys
import numpy as np, pandas as pd
import bot, core


def replay(arm, C, H, L, start):
    R = C.pct_change().fillna(0.0)
    W = core.weights(arm, C, H, L)
    bars = list(C.index[C.index > pd.Timestamp(start)])
    st = core.fresh(pd.Timestamp(start))
    rows = core.advance(st, arm, W, R, bars)
    return pd.Series([r[1] for r in rows], index=[r[0] for r in rows]), st


def summarize(eq):
    d = eq.resample("1D").last().dropna()
    w60 = (d / d.shift(60) - 1).dropna()
    mo = d.resample("MS").last().pct_change().dropna()
    return dict(ret=(eq.iloc[-1] / core.CAPITAL - 1) * 100, dd=(eq / eq.cummax() - 1).min() * 100,
                p60=(w60 >= 0.10).mean() * 100 if len(w60) else np.nan, worst60=w60.min() * 100 if len(w60) else np.nan,
                m5=(mo >= 0.05).mean() * 100 if len(mo) else np.nan, months=len(mo))


if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else "2025-01-01"
    data = {c: bot.load_data(c) for c in bot.COINS}
    C, H, L = bot.frames(data)
    print("data %s .. %s, %d coins, account starts %s" % (C.index[0], C.index[-1], C.shape[1], start))
    print("%-13s %9s %8s %9s %9s %8s" % ("arm", "return%", "maxDD%", "60d>=10%", "worst60d", "mo>=5%"))
    for arm in core.ARMS:
        eq, st = replay(arm, C, H, L, start)
        s = summarize(eq)
        print("%-13s %+9.0f %8.0f %8.0f%% %+8.0f%% %7.0f%%" % (arm, s["ret"], s["dd"], s["p60"], s["worst60"], s["m5"]))
