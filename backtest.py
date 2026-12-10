"""Replay every arm over the stored history with the SAME account code the live bot uses.
Usage: python backtest.py [start-date]     (default 2025-01-01; the 15m arms start 2026-09-20, their data begins 2026-08-12; crypto data starts 2024-06-01, ETF data 2022-12-01,
the rest is indicator warm-up)"""
import sys
import numpy as np, pandas as pd
import bot, core


def market_frames():
    cdata = {c: bot.load_data(c) for c in bot.COINS}
    edata = bot.etf_stored()
    c15 = {c: bot.load_data(c, bot.C15_DATA) for c in bot.C15_COINS}
    E = bot.etf_frames(edata)
    fng = pd.read_csv(bot.os.path.join(bot.DATA, "fng.csv"), index_col=0, parse_dates=True)["value"]
    fng.index = pd.DatetimeIndex(fng.index).as_unit("ns")
    vix = pd.read_csv(bot.os.path.join(bot.ETF_DATA, "VIX.csv"), index_col=0, parse_dates=True)["close"]
    vix.index = pd.DatetimeIndex(vix.index).as_unit("ns")
    bot.set_extra(fng=fng, vix=vix, opens=bot.etf_open(edata).reindex(E[0].index))
    return {"crypto": bot.frames(cdata), "c15": bot.frames(c15), "etf": E}


def replay(arm, F, start):
    C, H, L = F[core.ARMS[arm]["market"]]
    R = core.returns_for(arm, C)
    W = core.weights(arm, C, H, L)
    bars = list(C.index[C.index > pd.Timestamp(start)])
    st = core.fresh(pd.Timestamp(start))
    rows = core.advance(st, arm, W, R, bars)
    return pd.Series([r[1] for r in rows], index=[r[0] for r in rows]), st


def summarize(eq, daily_bars=False):
    d = eq.resample("1D").last().dropna()
    w60 = (d / d.shift(60) - 1).dropna()
    mo = d.resample("MS").last().pct_change().dropna()
    return dict(ret=(eq.iloc[-1] / core.CAPITAL - 1) * 100, dd=(eq / eq.cummax() - 1).min() * 100,
                p60=(w60 >= 0.10).mean() * 100 if len(w60) else np.nan, worst60=w60.min() * 100 if len(w60) else np.nan,
                m5=(mo >= 0.05).mean() * 100 if len(mo) else np.nan, months=len(mo))


if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else "2025-01-01"
    F = market_frames()
    print("crypto %s .. %s | c15 %s .. %s | etf %s .. %s | account starts %s" % (
        F["crypto"][0].index[0].date(), F["crypto"][0].index[-1].date(), F["c15"][0].index[0].date(), F["c15"][0].index[-1].date(),
        F["etf"][0].index[0].date(), F["etf"][0].index[-1].date(), start))
    print("%-30s %-6s %8s %7s %9s %9s %7s" % ("arm", "market", "return%", "maxDD%", "60d>=10%", "worst60d", "mo>=5%"))
    rows = []
    for arm, cfg in core.ARMS.items():
        eq, st = replay(arm, F, "2026-09-20" if cfg["market"] == "c15" else start)
        s = summarize(eq, cfg["market"] == "etf")
        rows.append((arm, cfg["market"], s))
        print("%-30s %-6s %+8.0f %7.0f %8.0f%% %+8.0f%% %6.0f%%" % (arm, cfg["market"], s["ret"], s["dd"], s["p60"], s["worst60"], s["m5"]))
    ok = [a for a, m, s in rows if s["p60"] >= 80 or s["m5"] >= 80]
    print("\narms that would already meet the 80%% rule on this replay: %s" % (ok or "none"))
    print("arms with p60>=50%%: %d of %d ; median p60 %.0f%%" % (sum(s["p60"] >= 50 for _, _, s in rows), len(rows), np.nanmedian([s["p60"] for _, _, s in rows])))
