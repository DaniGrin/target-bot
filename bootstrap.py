"""One-off, local only: build data/<COIN>.csv = 4h bars since 2024-06-01 for 28 coins.
Old part comes from the earlier Bybit research files (scaled to Kraken at the seam), the newest 120 days from Kraken."""
import os, sys, glob
import pandas as pd
import bot

OLD = sys.argv[1]                       # folder with d_<COIN>.csv research files
START = pd.Timestamp("2024-06-01")
os.makedirs(bot.DATA, exist_ok=True)
for c in bot.COINS:
    old = pd.read_csv(os.path.join(OLD, "d_%s.csv" % c))
    old.index = pd.to_datetime(old.ts, unit="ms")
    old = old[["open", "high", "low", "close"]]
    old = old[old.index >= START]
    new = bot.kraken(c)
    new = new[new.index + bot.BAR <= pd.Timestamp.utcnow().tz_localize(None)]       # closed bars only
    seam = new.index[0]
    ov = old.index.intersection(new.index)[:20]
    k = float((new.loc[ov, "close"] / old.loc[ov, "close"]).median())
    old = old[old.index < seam] * k
    df = pd.concat([old, new])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = bot.regrid(df)
    bot.save_data(c, df)
    print("%-5s rows %5d  seam scale %.5f  %s .. %s" % (c, len(df), k, df.index[0], df.index[-1]))
    import time; time.sleep(1.2)
