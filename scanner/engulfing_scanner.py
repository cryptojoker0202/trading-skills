#!/usr/bin/env python3
"""1 saatlik yutan mum (outside bar) tarayicisi.

Tanim (kullanicinin tanimi): yutan mum, bir onceki mumun tepesinden daha yuksek
tepeye VE dibinden daha dusuk dibe sahip mumdur.
  - Kapanis > acilis  -> YUTAN BOGA
  - Kapanis < acilis  -> YUTAN AYI
  - Kapanis = acilis  -> yon yok, raporlanmaz

Veri: Bybit USDT perpetual (kripto, hisse, emtia) Coinalyze uzerinden; Bybit'te olmayan
forex ve endeksler Yahoo'dan. Coinalyze erisilemezse Bybit sinyali verilmez, hata raporlanir.

Coinalyze ucretsiz plani dakikada 40 sembol verdigi icin iki bolum:
  --part 1 --wait 10 : :58'de baslar, saat basi +10 sn'de emtia + forex + endeks + en hacimli
                       20 kripto + 10 hisse (37 Bybit sembolu) -> saat basi ~1 dk gece bildirim
  --part 2 --wait 72 : :59'da baslar, saat basi +72 sn'den itibaren kalan 95 Bybit paritesi
                       (kota acildikca) -> saat basi ~3-4 dk gece bildirim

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
import urllib.error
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


# ---------------------------------------------------------------- data: Bybit (Coinalyze uzerinden)
# Bybit API bulut sunucusunun ulkesini engelledigi icin Bybit USDT perpetual mumlari Coinalyze'dan
# (api.coinalyze.net, anahtar ortamin ag sirri olarak proxy tarafindan eklenir), hacim siralamasi ve
# kripto / hisse-emtia ayrimi CoinGecko'dan (rwa_id dolu = hisse/ETF/emtia).
BYBIT_COMMODITIES = {
    "XAUUSDT": "ALTIN (XAU)", "XAGUSDT": "GUMUS (XAG)", "CLUSDT": "WTI PETROL (CL)",
    "BZUSDT": "BRENT (BZ)", "NATGASUSDT": "DOGALGAZ (NATGAS)", "XCUUSDT": "BAKIR (XCU)",
    "XPTUSDT": "PLATIN (XPT)",
}
# CoinGecko'nun yanlislikla hisse (rwa) olarak etiketledigi kripto pariteler
CRYPTO_OVERRIDE = {"COMPUSDT"}
COINALYZE = "https://api.coinalyze.net/v1"
# Coinalyze ucretsiz plan: dakikada 40 sembol. 1. bolum 37 sembol (7 emtia + 20 kripto + 10 hisse)
PRIO_CRYPTO, PRIO_STOCK = 20, 10
CZ_PER_MIN = 40
_cz_log: list[tuple[float, int]] = []  # (zaman, sembol sayisi) - kota takibi


def _cz_pace(n: int) -> None:
    """Son 61 sn'de istenen sembol + n, dakikalik kotayi asacaksa yer acilana kadar bekler."""
    while True:
        t = time.time()
        _cz_log[:] = [(a, b) for a, b in _cz_log if t - a < 61]
        if sum(b for _, b in _cz_log) + n <= CZ_PER_MIN:
            _cz_log.append((t, n))
            return
        time.sleep(max(0.5, 61 - (t - _cz_log[0][0])))


def _http_json(url: str, tries: int = 6):
    import os
    headers = {"User-Agent": "engulfing-scanner/1.0"}
    if os.environ.get("COINALYZE_API_KEY") and "coinalyze" in url:
        headers["api_key"] = os.environ["COINALYZE_API_KEY"]
    last = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            last = e
            wait = float(e.headers.get("Retry-After") or 0) if e.code == 429 else 0
            time.sleep(min(max(wait, 2 + 2 * attempt), 65))
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 + 2 * attempt)
    raise RuntimeError(f"{url.split('?')[0]}: {last}")


def bybit_universe(n_crypto: int, n_stock: int):
    """(coinalyze sembolu, pazar, ad): sabit emtialar + hacme gore ilk n kripto + ilk n hisse/emtia."""
    _cz_pace(1)
    markets = {m["symbol_on_exchange"]: m["symbol"] for m in _http_json(f"{COINALYZE}/future-markets")
               if m["exchange"] == "6" and m.get("is_perpetual") and m["quote_asset"] == "USDT"
               and m.get("has_ohlcv_data", True)}
    cg = _http_json("https://api.coingecko.com/api/v3/derivatives/exchanges/bybit?include_tickers=unexpired")
    tick = [t for t in cg["tickers"] if t.get("contract_type") == "perpetual" and t.get("target") == "USDT"
            and t["symbol"] in markets]
    tick.sort(key=lambda t: float((t.get("converted_volume") or {}).get("usd") or 0), reverse=True)
    out = [(markets[s], "EMTIA", n) for s, n in BYBIT_COMMODITIES.items() if s in markets]
    is_rwa = lambda t: bool(t.get("rwa_id")) and t["symbol"] not in CRYPTO_OVERRIDE  # noqa: E731
    crypto = [t["symbol"] for t in tick if not is_rwa(t)]
    stock = [t["symbol"] for t in tick if is_rwa(t) and t["symbol"] not in BYBIT_COMMODITIES]
    crypto = [(markets[s], "KRIPTO", s) for s in crypto[:n_crypto]]
    stock = [(markets[s], "HISSE/EMTIA VADELI", s) for s in stock[:n_stock]]
    # 1. bolum (oncelikli, saat basi hemen): emtialar + en hacimli PRIO_CRYPTO kripto + PRIO_STOCK hisse
    part1 = out + crypto[:PRIO_CRYPTO] + stock[:PRIO_STOCK]
    part2 = crypto[PRIO_CRYPTO:] + stock[PRIO_STOCK:]
    return part1, part2


def fetch_coinalyze(symbols: list[str], now: datetime) -> dict[str, pd.DataFrame]:
    to = int(now.timestamp())
    out = {}
    for i in range(0, len(symbols), 20):  # en fazla 20 sembol / istek, 40 istek / dk
        chunk = symbols[i:i + 20]
        _cz_pace(len(chunk))
        url = f"{COINALYZE}/ohlcv-history?symbols={','.join(chunk)}&interval=1hour&from={to - 300 * 3600}&to={to}"
        # Coinalyze hiz siniri sembol basina (~40/dk); 429 gelirse Retry-After kadar beklenir
        for item in _http_json(url):
            h = item.get("history") or []
            if not h:
                continue
            df = pd.DataFrame(h).rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close"})
            df.index = pd.to_datetime(df["t"].astype("int64"), unit="s", utc=True)
            out[item["symbol"]] = df[["Open", "High", "Low", "Close"]].astype(float).sort_index()
    return out


def scan_bybit(uni: list, now: datetime, window: int, signals: list, errors: list) -> None:
    data = fetch_coinalyze([u[0] for u in uni], now)
    missing = [name for sym, _, name in uni if sym not in data]
    if missing:
        errors.append("Bybit veri yok: " + ", ".join(missing[:15]))
    for sym, label, name in uni:
        if sym in data:
            sig = evaluate(name, label, data[sym], now, window)
            if sig:
                signals.append(sig)


def wait_after_hour(offset_s: int) -> None:
    """:50'den sonra baslatildiysa sonraki saat basi + offset_s'ye kadar bekler; saat basindan
    sonra baslatildiysa saat basi + offset_s'ye kadar (gerekirse) bekler."""
    now = datetime.now(timezone.utc)
    hour = now.replace(minute=0, second=0, microsecond=0)
    if now.minute >= 50:
        hour += timedelta(hours=1)
    target = hour + timedelta(seconds=offset_s)
    time.sleep(max(0.0, (target - datetime.now(timezone.utc)).total_seconds()))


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


def format_report(signals: list[dict], errors: list[str], now: datetime, part: str = "all") -> str:
    tr_time = (now + timedelta(hours=3)).strftime("%d.%m %H:%M") + " TSI"
    if part != "all":
        tr_time += {"1": ", BOLUM 1/2: emtia, forex, endeks, oncelikli Bybit",
                    "2": ", BOLUM 2/2: diger Bybit pariteleri"}[part]
    if not signals:
        lines = [f"1S YUTAN MUM TARAMASI ({tr_time}): yeni sinyal yok."]
    else:
        lines = [f"1S YUTAN MUM SINYALLERI ({tr_time}) - {len(signals)} sinyal"]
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
    ap.add_argument("--crypto-top", type=int, default=75, help="hacme gore ilk N kripto USDT perp (Bybit)")
    ap.add_argument("--stock-top", type=int, default=50, help="hacme gore ilk N hisse+emtia USDT perp (Bybit)")
    ap.add_argument("--part", choices=["all", "1", "2"], default="all",
                    help="1: emtia+forex+endeks+oncelikli 37 Bybit, 2: kalan Bybit pariteleri")
    ap.add_argument("--wait", type=int, default=None, metavar="SN",
                    help="saat basi + SN saniyeye kadar bekle (:50'den sonra baslatilirsa sonraki saat)")
    ap.add_argument("--no-crypto", action="store_true")
    ap.add_argument("--no-yahoo", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--now", help="test icin UTC zaman, ornek 2026-12-21T10:05")
    args = ap.parse_args()

    signals, errors = [], []
    uni = None
    if not args.no_crypto:
        try:
            p1, p2 = bybit_universe(args.crypto_top, args.stock_top)  # bekleme oncesi hazirlik
            uni = {"1": p1, "2": p2, "all": p1 + p2}[args.part]
        except Exception as e:  # noqa: BLE001
            errors.append(f"Bybit (Coinalyze) alinamadi: {str(e)[:120]}")
    if args.wait is not None and not args.now:
        wait_after_hour(args.wait)
    now = (datetime.fromisoformat(args.now).replace(tzinfo=timezone.utc) if args.now
           else datetime.now(timezone.utc))

    if not args.no_yahoo and args.part != "2":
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

    if uni is not None:
        try:
            scan_bybit(uni, now, args.window, signals, errors)
        except Exception as e:  # noqa: BLE001
            errors.append(f"Bybit (Coinalyze) alinamadi: {str(e)[:120]}")

    if args.json:
        print(json.dumps({"now_utc": now.isoformat(), "signals": signals, "errors": errors}, ensure_ascii=False, indent=1))
    else:
        print(format_report(signals, errors, now, args.part))
    return 0


if __name__ == "__main__":
    sys.exit(main())
