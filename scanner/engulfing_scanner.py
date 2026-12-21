#!/usr/bin/env python3
"""1 saatlik yutan mum (outside bar) tarayicisi.

Tanim (kullanicinin tanimi): yutan mum, bir onceki mumun tepesinden daha yuksek
tepeye VE dibinden daha dusuk dibe sahip mumdur.
  - Kapanis > acilis  -> YUTAN BOGA
  - Kapanis < acilis  -> YUTAN AYI
  - Kapanis = acilis  -> yon yok, raporlanmaz

Her sembol icin yalnizca son KAPANMIS 1 saatlik mum incelenir ve yalnizca
kapanisi son `--window` dakika icinde olan mumlar raporlanir. Saatlik calistirmada
her mum bir kez raporlanir; hafta sonu kapali piyasalar sinyal uretmez.

ATR: Wilder ATR(14), yutan mumun kendisi dahil.
Trend (1 saatlik, yutan mumun kapanisinda):
  YUKARI : EMA50 > EMA200 ve kapanis > EMA200
  ASAGI  : EMA50 < EMA200 ve kapanis < EMA200
  YATAY  : diger durumlar
Trend yonlu: boga+YUKARI veya ayi+ASAGI.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

YAHOO_UNIVERSE = {
    "FOREX": {
        "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "USDJPY=X",
        "USDCHF": "USDCHF=X", "AUDUSD": "AUDUSD=X", "USDCAD": "USDCAD=X",
        "NZDUSD": "NZDUSD=X", "EURJPY": "EURJPY=X", "GBPJPY": "GBPJPY=X",
        "EURGBP": "EURGBP=X", "AUDJPY": "AUDJPY=X", "EURCHF": "EURCHF=X",
        "USDTRY": "USDTRY=X", "EURTRY": "EURTRY=X",
    },
    "EMTIA": {
        "BAKIR": "HG=F", "PLATIN": "PL=F",
    },
    "ENDEKS": {
        "S&P500 (ES)": "ES=F", "NASDAQ100 (NQ)": "NQ=F", "DOW (YM)": "YM=F",
        "RUSSELL2000 (RTY)": "RTY=F", "DAX": "^GDAXI", "FTSE100": "^FTSE",
        "NIKKEI225": "^N225", "BIST100": "XU100.IS",
    },
}

ATR_LEN, EMA_FAST, EMA_SLOW = 14, 50, 200
# Yahoo forex gercek zamanli; vadeli ve endeksler 10-15 dk gecikmeli. Bu semboller son mumu bir sonraki saatte raporlanir.
YAHOO_DELAY_MIN = 20


# ---------------------------------------------------------------- indicators
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / ATR_LEN, adjust=False, min_periods=ATR_LEN).mean()
    df["EMA_F"] = df["Close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["EMA_S"] = df["Close"].ewm(span=EMA_SLOW, adjust=False).mean()
    return df


def evaluate(name: str, market: str, df: pd.DataFrame, now: datetime, window_min: int, delay_min: int = 0):
    """df: index = bar START time (UTC aware), cols Open High Low Close. Returns signal dict or None."""
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["High"] > 0) & (df["Low"] > 0)]
    if len(df) < EMA_SLOW + 2:
        return None
    df = add_indicators(df)
    eff_now = now - timedelta(minutes=delay_min)  # gecikmeli veri: mum tamamen gelmeden degerlendirme
    closed = df[df.index + timedelta(hours=1) <= eff_now]
    if len(closed) < 2:
        return None
    bar, prev = closed.iloc[-1], closed.iloc[-2]
    bar_end = closed.index[-1] + timedelta(hours=1)
    if bar_end <= eff_now - timedelta(minutes=window_min):
        return None  # stale (market closed) or already reported in a previous run
    if not (bar["High"] > prev["High"] and bar["Low"] < prev["Low"]):
        return None
    if bar["Close"] > bar["Open"]:
        side = "BOGA"
    elif bar["Close"] < bar["Open"]:
        side = "AYI"
    else:
        return None
    if bar["EMA_F"] > bar["EMA_S"] and bar["Close"] > bar["EMA_S"]:
        trend = "YUKARI"
    elif bar["EMA_F"] < bar["EMA_S"] and bar["Close"] < bar["EMA_S"]:
        trend = "ASAGI"
    else:
        trend = "YATAY"
    aligned = (side == "BOGA" and trend == "YUKARI") or (side == "AYI" and trend == "ASAGI")
    rng = bar["High"] - bar["Low"]
    return {
        "market": market,
        "symbol": name,
        "side": side,
        "bar_close_utc": bar_end.strftime("%Y-%m-%d %H:%M"),
        "close": float(bar["Close"]),
        "atr14": float(bar["ATR"]),
        "range_atr": float(rng / bar["ATR"]) if bar["ATR"] else None,
        "trend": trend,
        "trend_aligned": "EVET" if aligned else ("YATAY" if trend == "YATAY" else "HAYIR (karsi trend)"),
    }


# ---------------------------------------------------------------- data: Yahoo
def fetch_yahoo(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    raw = yf.download(
        tickers, period="60d", interval="1h", group_by="ticker",
        auto_adjust=False, progress=False, threads=True,
    )
    out = {}
    for t in tickers:
        try:
            df = raw[t][["Open", "High", "Low", "Close"]].copy()
        except KeyError:
            continue
        df.index = pd.to_datetime(df.index, utc=True)
        out[t] = df
    return out


# ---------------------------------------------------------------- data: OKX
# Bybit bulut sunucusunun ulkesini engelledigi icin kripto ve hisse vadeli verisi OKX USDT perpetual'larindan.
OKX_HOSTS = ["https://www.okx.com", "https://aws.okx.com"]
# Gercek zamanli emtia: Yahoo'daki gecikmeli vadeliler yerine her saat sabit taranir.
OKX_COMMODITIES = {
    "XAU-USDT-SWAP": "ALTIN (XAU)", "XAG-USDT-SWAP": "GUMUS (XAG)",
    "CL-USDT-SWAP": "WTI PETROL (CL)", "BZ-USDT-SWAP": "BRENT (BZ)", "NG-USDT-SWAP": "DOGALGAZ (NG)",
}


def _okx_get(path: str) -> list:
    last = None
    for host in OKX_HOSTS:
        for attempt in range(3):
            try:
                req = urllib.request.Request(host + path, headers={"User-Agent": "engulfing-scanner/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = json.loads(r.read().decode())
                if data.get("code") == "0":
                    return data["data"]
                last = RuntimeError(str(data)[:200])
            except Exception as e:  # noqa: BLE001
                last = e
            time.sleep(1 + attempt)
    raise RuntimeError(f"OKX erisilemedi: {last}")


def okx_universe(n_crypto: int, n_stock: int) -> list[tuple[str, str, str]]:
    """(instId, pazar) listesi: hacme gore ilk n kripto ve ilk n hisse+emtia USDT perp."""
    cat = {x["instId"]: x.get("instCategory") for x in _okx_get("/api/v5/public/instruments?instType=SWAP")
           if x["instId"].endswith("-USDT-SWAP") and x.get("state") == "live"}
    vol = {r["instId"]: float(r.get("volCcy24h") or 0) * float(r.get("last") or 0)
           for r in _okx_get("/api/v5/market/tickers?instType=SWAP")}
    out = [(i, "EMTIA", n) for i, n in OKX_COMMODITIES.items() if i in cat]
    # OKX instCategory: 1 kripto, 3 hisse, 4 emtia (sabit emtialar ilk-N listesine tekrar girmez)
    for codes, n, label in ((("1",), n_crypto, "KRIPTO"), (("3", "4"), n_stock, "HISSE/EMTIA VADELI")):
        ids = sorted((i for i, c in cat.items() if c in codes and i not in OKX_COMMODITIES),
                     key=lambda i: vol.get(i, 0), reverse=True)
        out += [(i, label, i.replace("-USDT-SWAP", "USDT")) for i in ids[:n]]
    return out


def fetch_okx(inst_id: str) -> pd.DataFrame:
    rows = _okx_get(f"/api/v5/market/candles?instId={inst_id}&bar=1H&limit=300")
    # en yeni once: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
    df = pd.DataFrame([r[:5] for r in rows], columns=["t", "Open", "High", "Low", "Close"]).iloc[::-1]
    df.index = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
    return df[["Open", "High", "Low", "Close"]].astype(float)


# ---------------------------------------------------------------- formatting
def fmt_price(x: float) -> str:
    if x >= 1000:
        return f"{x:,.2f}"
    if x >= 1:
        return f"{x:.4f}"
    return f"{x:.6g}"


def fmt_atr(x: float) -> str:
    if x >= 100:
        return f"{x:,.2f}"
    if x >= 0.001:
        return f"{x:.4g}"
    return f"{x:.10f}".rstrip("0")


def format_report(signals: list[dict], errors: list[str], now: datetime) -> str:
    tr_time = (now + timedelta(hours=3)).strftime("%d.%m %H:%M")
    if not signals:
        lines = [f"1S YUTAN MUM TARAMASI ({tr_time} TSI): yeni sinyal yok."]
    else:
        lines = [f"1S YUTAN MUM SINYALLERI ({tr_time} TSI) - {len(signals)} sinyal"]
        order = {"KRIPTO": 0, "HISSE/EMTIA": 1, "FOREX": 2, "EMTIA": 3, "ENDEKS": 4}
        signals.sort(key=lambda s: (order.get(s["market"].split(" ")[0], 9),s["trend_aligned"] != "EVET", s["symbol"]))
        cur = None
        for s in signals:
            if s["market"] != cur:
                cur = s["market"]
                lines.append(f"\n[{cur}]")
            icon = "🟢" if s["side"] == "BOGA" else "🔴"
            bar_tr = (datetime.strptime(s["bar_close_utc"], "%Y-%m-%d %H:%M") + timedelta(hours=3)).strftime("%H:%M")
            lines.append(
                f"{icon} {s['symbol']} YUTAN {s['side']} | kapanis {fmt_price(s['close'])} ({bar_tr} TSI) | "
                f"ATR14 {fmt_atr(s['atr14'])} | mum/ATR {s['range_atr']:.2f} | "
                f"trend {s['trend']} | trend yonlu: {s['trend_aligned']}"
            )
    if errors:
        lines.append("\nUyari: " + "; ".join(errors))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, default=60, help="raporlanacak mum kapanis penceresi (dk)")
    ap.add_argument("--crypto-top", type=int, default=75, help="hacme gore ilk N kripto USDT perp (OKX)")
    ap.add_argument("--stock-top", type=int, default=50, help="hacme gore ilk N hisse+emtia USDT perp (OKX)")
    ap.add_argument("--no-crypto", action="store_true")
    ap.add_argument("--no-yahoo", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--now", help="test icin UTC zaman, ornek 2026-12-21T10:05")
    args = ap.parse_args()

    now = (datetime.fromisoformat(args.now).replace(tzinfo=timezone.utc) if args.now
           else datetime.now(timezone.utc))
    signals, errors = [], []

    if not args.no_yahoo:
        names = {t: (m, n) for m, d in YAHOO_UNIVERSE.items() for n, t in d.items()}
        try:
            data = fetch_yahoo(list(names))
        except Exception as e:  # noqa: BLE001
            data, _ = {}, errors.append(f"Yahoo verisi alinamadi: {e}")
        missing = [names[t][1] for t in names if t not in data or data[t].dropna().empty]
        if missing:
            errors.append("veri yok: " + ", ".join(missing))
        for t, df in data.items():
            m, n = names[t]
            delay = 0 if t.endswith("=X") else YAHOO_DELAY_MIN
            s = evaluate(n, m, df, now, args.window, delay)
            if s:
                signals.append(s)

    if not args.no_crypto:
        try:
            for inst, label, name in okx_universe(args.crypto_top, args.stock_top):
                try:
                    sig = evaluate(name, label, fetch_okx(inst), now, args.window)
                    if sig:
                        signals.append(sig)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{name}: {str(e)[:80]}")
                time.sleep(0.07)
        except Exception as e:  # noqa: BLE001
            errors.append(str(e)[:160])

    if args.json:
        print(json.dumps({"now_utc": now.isoformat(), "signals": signals, "errors": errors}, ensure_ascii=False, indent=1))
    else:
        print(format_report(signals, errors, now))
    return 0


if __name__ == "__main__":
    sys.exit(main())
