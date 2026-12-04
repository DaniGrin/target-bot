"""TARGET BOT - paper money only. Seven arms on 28 coins, 4-hour bars, one question:
does any rule deliver +10% per 2-3 months (or +5% per month)?  The honest history is in README.md.

  python bot.py --once      fetch the newest closed bars, advance every arm, write state + curve + log
  python bot.py --dry       fetch and show the weights each arm wants right now, change nothing
  python bot.py --reset     put every arm back to $10,000 at the latest closed bar
"""
import os, sys, json, time, argparse, traceback, urllib.request
import numpy as np, pandas as pd
import core

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
UA = {"User-Agent": "Mozilla/5.0"}
BAR = core.BAR
COINS = ("AAVE ADA APT ARB ATOM AVAX BCH BNB BTC DOGE DOT ETC ETH FIL HBAR INJ LINK LTC NEAR OP PEPE SHIB SOL "
         "SUI TRX UNI XLM XRP").split()
KRAKEN = {"BTC": "XBT", "DOGE": "XDG"}


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(HERE, "target_bot.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------ data
def kraken(coin, tries=5):
    u = "https://api.kraken.com/0/public/OHLC?pair=%sUSD&interval=240" % KRAKEN.get(coin, coin)
    last = None
    for a in range(tries):
        try:
            j = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30).read())
            if j.get("error"):
                raise RuntimeError(j["error"])
            rows = j["result"][[k for k in j["result"] if k != "last"][0]]
            df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "vwap", "vol", "n"])
            df.index = pd.to_datetime(df.ts.astype(float), unit="s")
            return df[["open", "high", "low", "close"]].astype(float)
        except Exception as ex:
            last = ex
            time.sleep(2 + 3 * a)
    raise RuntimeError("kraken %s: %s" % (coin, last))


def regrid(df):
    """Gap-free 4h grid. Kraken omits a candle when nothing traded: carry the last close flat."""
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq="4h"))
    df["close"] = df["close"].ffill()
    for c in ("open", "high", "low"):
        df[c] = df[c].fillna(df["close"])
    return df


def load_data(coin):
    df = pd.read_csv(os.path.join(DATA, coin + ".csv"), index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).as_unit("ns")
    return df


def save_data(coin, df):
    os.makedirs(DATA, exist_ok=True)
    df.to_csv(os.path.join(DATA, coin + ".csv"), float_format="%.8g", index_label="ts")


def closed_before(now=None):
    """Open time of the newest bar that has fully closed."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) if now is None else now
    return now.floor("4h") - BAR


def update_data(now=None):
    last_closed = closed_before(now)
    out = {}
    for c in COINS:
        old = load_data(c)
        new = kraken(c)
        new = new[new.index <= last_closed]
        df = regrid(pd.concat([old, new[~new.index.isin(old.index)]]))
        df = df[df.index <= last_closed]
        save_data(c, df)
        out[c] = df
        time.sleep(1.2)
    return out


def frames(data):
    C = pd.DataFrame({c: d.close for c, d in data.items()})
    H = pd.DataFrame({c: d.high for c, d in data.items()})
    L = pd.DataFrame({c: d.low for c, d in data.items()})
    return C, H, L


# ------------------------------------------------------------------ state
def sfile(arm): return os.path.join(HERE, "state_%s.json" % arm)
def cfile(arm): return os.path.join(HERE, "curve_%s.csv" % arm)


def load_state(arm):
    return json.load(open(sfile(arm))) if os.path.exists(sfile(arm)) else None


def save_state(arm, st):
    json.dump(st, open(sfile(arm), "w"), indent=1)


def write_curve(arm, rows):
    new = not os.path.exists(cfile(arm))
    with open(cfile(arm), "a", encoding="utf-8") as f:
        if new:
            f.write("ts,equity,mode,exposure\n")
        for t, eq, mode, ex in rows:
            f.write("%s,%.2f,%s,%.3f\n" % (t, eq, mode, ex))


# ------------------------------------------------------------------ main
def tick(C, H, L, reset=False, dry=False):
    R = C.pct_change().fillna(0.0)
    end = C.index[-1]
    for arm, cfg in core.ARMS.items():
        W = core.weights(arm, C, H, L)
        if dry:
            w = W.iloc[-1]
            top = w[w != 0].sort_values()
            log("  [%-12s] wants %s" % (arm, ", ".join("%s %+.3f" % (k, v) for k, v in top.items()) or "flat"))
            continue
        st = load_state(arm)
        if st is None or reset:
            st = core.fresh(end)
            save_state(arm, st)
            for f in (cfile(arm),):
                if os.path.exists(f) and reset:
                    os.remove(f)
            write_curve(arm, [(end, st["eq"], st["mode"], 0.0)])
            log("  [%-12s] started fresh at $%.0f on bar %s - trades only NEW bars from here" % (arm, st["eq"], end))
            continue
        bars = list(C.index[C.index > pd.Timestamp(st["last_ts"])])
        if bars:
            rows = core.advance(st, arm, W, R, bars)
            save_state(arm, st)
            write_curve(arm, rows)
        log("  [%-12s] $%9.2f (%+6.2f%%)  mode %-3s  held %2d coins  %s  | %d bars processed %s"
            % (arm, st["eq"], (st["eq"] / core.CAPITAL - 1) * 100, st["mode"], len(st["held"]),
               "(%+d new bars)" % len(bars), st["bars"], ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    data = update_data()
    C, H, L = frames(data)
    log("=== TARGET tick | %d coins | last closed bar %s UTC ===" % (C.shape[1], C.index[-1]))
    tick(C, H, L, reset=a.reset, dry=a.dry)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FATAL:\n" + traceback.format_exc())
        sys.exit(1)
