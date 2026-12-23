#!/usr/bin/env python3
"""1 saatlik yutan mum (outside bar) tarayicisi.

Tanim (kullanicinin tanimi): yutan mum, bir onceki mumun tepesinden daha yuksek
tepeye VE dibinden daha dusuk dibe sahip mumdur.
  - Kapanis > acilis  -> YUTAN BOGA
  - Kapanis < acilis  -> YUTAN AYI
  - Kapanis = acilis  -> yon yok, raporlanmaz

Veri (karma, tek bildirim): evren Bybit USDT perpetual'lari (hacme gore ilk 75 kripto + ilk 50
hisse/emtia + 7 emtia). Coinalyze ucretsiz plani dakikada 40 sembol verdigi icin 38 sembol gercek Bybit
verisiyle (Coinalyze), kriptolar Binance'ten, kalan hisseler Bitget'ten cekilir; her satirda kaynak
yazar. 150 saatlik testte bu karisim Bybit sinyallerinin ~%93'unu ayni saatte, ayni yonde verdi.
Forex ve endeksler Yahoo'dan. --wait 10 ile :58'de baslatilir, saat basi +10 sn'de veriyi ceker.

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
import math
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

YAHOO_UNIVERSE = {
    # en cok islem goren 20 parite (majorler + ana caprazlar) + TRY paritleri
    "FOREX": {t[:6]: t for t in (
        "EURUSD=X", "USDJPY=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X", "USDCHF=X", "NZDUSD=X",
        "EURJPY=X", "GBPJPY=X", "EURGBP=X", "AUDJPY=X", "EURCHF=X", "EURAUD=X", "EURCAD=X",
        "GBPCHF=X", "CADJPY=X", "AUDNZD=X", "GBPAUD=X", "CHFJPY=X", "AUDCAD=X",
        "USDTRY=X", "EURTRY=X",
    )},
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
    # Ichimoku bulutu (9/26/52, 26 bar ileri kaydirilmis Senkou A/B); sadece bulut cizilir
    hi9, lo9 = df["High"].rolling(9).max(), df["Low"].rolling(9).min()
    hi26, lo26 = df["High"].rolling(26).max(), df["Low"].rolling(26).min()
    hi52, lo52 = df["High"].rolling(52).max(), df["Low"].rolling(52).min()
    span_a = (((hi9 + lo9) / 2 + (hi26 + lo26) / 2) / 2).shift(26)
    span_b = ((hi52 + lo52) / 2).shift(26)
    df = df.assign(SA=span_a, SB=span_b)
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
    tail = closed.iloc[-50:]
    ohlc = [[(t + timedelta(hours=3)).strftime("%H:%M"), float(r["Open"]), float(r["High"]), float(r["Low"]),
             float(r["Close"]), None if pd.isna(r["SA"]) else float(r["SA"]),
             None if pd.isna(r["SB"]) else float(r["SB"])]
            for t, r in tail.iterrows()]
    return {
        "ohlc": ohlc,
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
    import tempfile
    import yfinance as yf
    # Ortak sqlite onbellegi ('database is locked') yerine her calistirmaya ozel onbellek klasoru
    yf.set_tz_cache_location(tempfile.mkdtemp(prefix="yf_tz_"))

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
        if df.dropna(how="all").empty:
            continue
        df.index = pd.to_datetime(df.index, utc=True)
        out[t] = df
    missing = [t for t in tickers if t not in out]
    if missing and len(missing) < len(tickers):  # ornegin 'database is locked': tek tek tekrar dene
        for t in missing:
            try:
                df = yf.download(t, period="60d", interval="1h", auto_adjust=False, progress=False,
                                 threads=False, multi_level_index=False)[["Open", "High", "Low", "Close"]]
            except Exception:
                continue
            if not df.dropna(how="all").empty:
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
BINANCE = "https://www.binance.com/fapi/v1"
BITGET = "https://api.bitget.com/api/v2/mix/market"
CZ_BUDGET = 38  # saat basinda Coinalyze'dan (gercek Bybit) cekilecek sembol sayisi
# Coinalyze ucretsiz plan: dakikada 40 sembol. 1. bolum 37 sembol (7 emtia + 20 kripto + 10 hisse)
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


def _norm(base: str) -> str:
    """1000PEPE / PEPE gibi carpanli isimleri ayni temel varliga indirger."""
    return re.sub(r"^(1000000|100000|10000|1000|1M)(?=[A-Z])", "", base.upper())


def bybit_universe(n_crypto: int, n_stock: int) -> list[dict]:
    """Bybit USDT perp evreni: sabit emtialar + hacme gore ilk n kripto + ilk n hisse/emtia."""
    _cz_pace(1)
    markets = {m["symbol_on_exchange"]: m["symbol"] for m in _http_json(f"{COINALYZE}/future-markets")
               if m["exchange"] == "6" and m.get("is_perpetual") and m["quote_asset"] == "USDT"
               and m.get("has_ohlcv_data", True)}
    cg = _http_json("https://api.coingecko.com/api/v3/derivatives/exchanges/bybit?include_tickers=unexpired")
    tick = {t["symbol"]: t for t in cg["tickers"] if t.get("contract_type") == "perpetual"
            and t.get("target") == "USDT" and t["symbol"] in markets}
    ranked = sorted(tick.values(), key=lambda t: float((t.get("converted_volume") or {}).get("usd") or 0),
                    reverse=True)
    is_rwa = lambda t: bool(t.get("rwa_id")) and t["symbol"] not in CRYPTO_OVERRIDE  # noqa: E731
    crypto = [t["symbol"] for t in ranked if not is_rwa(t)][:n_crypto]
    stock = [t["symbol"] for t in ranked if is_rwa(t) and t["symbol"] not in BYBIT_COMMODITIES][:n_stock]
    items = [(s, "EMTIA", n) for s, n in BYBIT_COMMODITIES.items() if s in markets]
    items += [(s, "KRIPTO", s) for s in crypto] + [(s, "HISSE/EMTIA VADELI", s) for s in stock]
    return [{"sym": s, "cz": markets[s], "label": lab, "name": n, "base": _norm(s[:-4]),
             "last": float(((tick.get(s) or {}).get("converted_last") or {}).get("usd")
                          or (tick.get(s) or {}).get("last") or 0)} for s, lab, n in items]


def plan_sources(uni: list[dict], errors: list) -> None:
    """Her sembole kaynak atar: CZ_BUDGET sembol Coinalyze (gercek Bybit), kripto Binance, kalan Bitget.
    Coinalyze onceligi: emtialar > Binance/Bitget'te olmayanlar > hisseler (diger borsalar hissede
    Bybit'ten daha cok sapiyor) > Binance'te olmayan kriptolar."""
    try:
        bn = {_norm(x["baseAsset"]): x["symbol"] for x in _http_json(f"{BINANCE}/exchangeInfo")["symbols"]
              if x["contractType"] == "PERPETUAL" and x["quoteAsset"] == "USDT" and x["status"] == "TRADING"}
    except Exception as e:  # noqa: BLE001
        bn, _ = {}, errors.append(f"Binance listesi alinamadi: {str(e)[:60]}")
    try:
        bg = {_norm(x["baseCoin"]): x["symbol"] for x in
              _http_json(f"{BITGET}/contracts?productType=USDT-FUTURES")["data"]
              if x.get("symbolStatus") == "normal" and x.get("quoteCoin") == "USDT"}
    except Exception as e:  # noqa: BLE001
        bg, _ = {}, errors.append(f"Bitget listesi alinamadi: {str(e)[:60]}")

    def prio(i: int, u: dict):
        if u["label"] == "EMTIA":
            return (0, i)
        if u["base"] not in bn and u["base"] not in bg:
            return (1, i)
        if u["label"] != "KRIPTO":
            return (2, i)
        if u["base"] not in bn:
            return (3, i)
        return (9, i)
    order = sorted(range(len(uni)), key=lambda i: prio(i, uni[i]))
    for rank, i in enumerate(order):
        u = uni[i]
        u["alt"] = []  # yedek kaynaklar
        if u["label"] == "KRIPTO" and u["base"] in bn:
            u["alt"].append(("Binance", bn[u["base"]]))
        if u["base"] in bg:
            u["alt"].append(("Bitget", bg[u["base"]]))
        if u["label"] != "KRIPTO" and u["base"] in bn:
            u["alt"].append(("Binance", bn[u["base"]]))
        u["src"] = "Bybit" if rank < CZ_BUDGET else (u["alt"][0][0] if u["alt"] else None)


def fetch_coinalyze(symbols: list[str], now: datetime) -> dict[str, pd.DataFrame]:
    to = int(now.timestamp())
    out = {}
    for i in range(0, len(symbols), 20):  # en fazla 20 sembol / istek
        chunk = symbols[i:i + 20]
        _cz_pace(len(chunk))
        url = f"{COINALYZE}/ohlcv-history?symbols={','.join(chunk)}&interval=1hour&from={to - 300 * 3600}&to={to}"
        for item in _http_json(url):
            h = item.get("history") or []
            if not h:
                continue
            df = pd.DataFrame(h).rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close"})
            df.index = pd.to_datetime(df["t"].astype("int64"), unit="s", utc=True)
            out[item["symbol"]] = df[["Open", "High", "Low", "Close"]].astype(float).sort_index()
    return out


def fetch_binance(sym: str) -> pd.DataFrame:
    rows = _http_json(f"{BINANCE}/klines?symbol={sym}&interval=1h&limit=300", tries=3)
    df = pd.DataFrame([r[:5] for r in rows], columns=["t", "Open", "High", "Low", "Close"])
    df.index = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
    return df[["Open", "High", "Low", "Close"]].astype(float).sort_index()


def fetch_bitget(sym: str) -> pd.DataFrame:
    rows = _http_json(f"{BITGET}/candles?symbol={sym}&productType=USDT-FUTURES&granularity=1H&limit=300",
                      tries=3)["data"]
    df = pd.DataFrame([r[:5] for r in rows], columns=["t", "Open", "High", "Low", "Close"])
    df.index = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
    return df[["Open", "High", "Low", "Close"]].astype(float).sort_index()


FETCH = {"Binance": fetch_binance, "Bitget": fetch_bitget}


def _same_asset(df: pd.DataFrame, bybit_last: float) -> bool:
    """Isim cakismasi kontrolu: fiyat, Bybit fiyatinin (10'un kuvveti carpaniyla) %10 yakininda mi."""
    if not bybit_last or df.empty:
        return True
    r = float(df["Close"].iloc[-1]) / bybit_last
    if r <= 0:
        return False
    k = 10 ** round(math.log10(r))
    return abs(r / k - 1) < 0.10


def scan_mixed(uni: list[dict], now: datetime, window: int, signals: list, errors: list) -> None:
    from concurrent.futures import ThreadPoolExecutor

    cz_items = [u for u in uni if u["src"] == "Bybit"]
    other = [u for u in uni if u["src"] not in ("Bybit", None)]
    for u in uni:
        if u["src"] is None:
            errors.append(f"{u['name']}: kaynak yok")

    def fetch_alt(u: dict, skip: str | None = None):
        for src, sym in u["alt"]:
            if src == skip:
                continue
            try:
                df = FETCH[src](sym)
                if _same_asset(df, u["last"]):
                    return u, src, df
            except Exception:  # noqa: BLE001
                continue
        return u, None, None

    with ThreadPoolExecutor(max_workers=10) as ex:
        fut = [ex.submit(fetch_alt, u) for u in other]
        try:
            cz = fetch_coinalyze([u["cz"] for u in cz_items], now)
        except Exception as e:  # noqa: BLE001
            cz, _ = {}, errors.append(f"Bybit (Coinalyze) alinamadi, yedek borsa kullanildi: {str(e)[:80]}")
        results = [f.result() for f in fut]
        missing_cz = [u for u in cz_items if u["cz"] not in cz]
        results += [r for r in ex.map(fetch_alt, missing_cz)]
    results += [(u, "Bybit", cz[u["cz"]]) for u in cz_items if u["cz"] in cz]
    failed = [u["name"] for u, src, df in results if df is None]
    if failed:
        errors.append("veri yok: " + ", ".join(failed[:15]))
    for u, src, df in results:
        if df is None:
            continue
        sig = evaluate(u["name"], u["label"], df, now, window)
        if sig:
            sig["src"] = src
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


def format_report(signals: list[dict], errors: list[str], now: datetime) -> str:
    tr_time = (now + timedelta(hours=3)).strftime("%d.%m %H:%M") + " TSI"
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
                f"{icon} {s['symbol']}{' [' + s['src'] + ']' if s.get('src') else ''} YUTAN {s['side']} | kapanis {fmt_price(s['close'])} ({bar_tr} TSI) | "
                f"ATR14 {fmt_atr(s['atr14'])} | mum/ATR {s['range_atr']:.2f} | "
                f"trend {s['trend']} | trend yonlu: {s['trend_aligned']}"
            )
    if errors:
        lines.append("\nUyari: " + "; ".join(errors))
    return "\n".join(lines)


def signal_rank(s: dict) -> tuple:
    """En iyi sinyal en ustte: once trend yonlu, sonra yatay, sonra karsi trend; esitlikte
    mum/ATR buyuk olan (mum ne kadar guclu)."""
    t = {"EVET": 0, "YATAY": 1}.get(s["trend_aligned"], 2)
    return (t, -(s["range_atr"] or 0), s["symbol"])


def format_table(signals: list[dict], errors: list[str], now: datetime) -> str:
    """Telefonda okunakli Markdown tablo; en iyi sinyal en ustte."""
    tr_time = (now + timedelta(hours=3)).strftime("%d.%m %H:%M") + " TSI"
    if not signals:
        out = f"**1S YUTAN MUM TARAMASI ({tr_time})**: yeni sinyal yok."
    else:
        aligned = sum(s["trend_aligned"] == "EVET" for s in signals)
        lines = [f"**1S YUTAN MUM SINYALLERI ({tr_time})**: {len(signals)} sinyal, {aligned} trend yonlu", "",
                 "| # | Sembol | Yon | Trend yonlu | Mum/ATR | ATR14 | Kapanis | Pazar | Kaynak |",
                 "|---|---|---|---|---|---|---|---|---|"]
        mk = {"KRIPTO": "Kripto", "HISSE/EMTIA VADELI": "Hisse", "FOREX": "Forex", "EMTIA": "Emtia",
              "ENDEKS": "Endeks"}
        for i, s in enumerate(sorted(signals, key=signal_rank), 1):
            yon = "🟢 BOGA" if s["side"] == "BOGA" else "🔴 AYI"
            ty = {"EVET": "✅ Evet", "YATAY": "➖ Yatay"}.get(s["trend_aligned"], "❌ Karsi")
            bar_tr = (datetime.strptime(s["bar_close_utc"], "%Y-%m-%d %H:%M") + timedelta(hours=3)).strftime("%H:%M")
            sym = s["symbol"].replace("USDT", "") if s["market"] in ("KRIPTO", "HISSE/EMTIA VADELI") else s["symbol"]
            src = s.get("src") or ("Yahoo" if s["market"] in ("FOREX", "ENDEKS") else "")
            lines.append(f"| {i} | **{sym}** | {yon} | {ty} | {s['range_atr']:.2f} | {fmt_atr(s['atr14'])} | "
                         f"{fmt_price(s['close'])} ({bar_tr}) | {mk.get(s['market'], s['market'])} | {src} |")
        lines += ["", "Siralama: trend yonlu > yatay > karsi trend; esitlikte mum/ATR buyuk olan ustte. "
                  "Trend: EMA50/EMA200 (1S). Yatirim tavsiyesi degildir."]
        out = "\n".join(lines)
    if errors:
        out += "\n\nUyari: " + "; ".join(errors)
    return out


def render_png(signals: list[dict], errors: list[str], now: datetime, path: str) -> None:
    """Tum sinyaller tek tabloda, kucuk yazi, telefona uygun PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr_time = (now + timedelta(hours=3)).strftime("%d.%m.%Y %H:%M") + " TSİ"
    rows = sorted(signals, key=signal_rank)
    aligned = sum(s["trend_aligned"] == "EVET" for s in rows)
    mk = {"KRIPTO": "Kripto", "HISSE/EMTIA VADELI": "Hisse", "FOREX": "Forex", "EMTIA": "Emtia",
          "ENDEKS": "Endeks"}
    head = ["#", "Sembol", "Yön", "Trend", "Mum/ATR", "ATR14", "Kapanış", "Saat", "Pazar", "Kaynak"]
    data, colors = [], []
    for i, s in enumerate(rows, 1):
        sym = s["symbol"].replace("USDT", "") if s["market"] in ("KRIPTO", "HISSE/EMTIA VADELI") else s["symbol"]
        bar_tr = (datetime.strptime(s["bar_close_utc"], "%Y-%m-%d %H:%M") + timedelta(hours=3)).strftime("%H:%M")
        src = s.get("src") or ("Yahoo" if s["market"] in ("FOREX", "ENDEKS") else "")
        ty = {"EVET": "Evet", "YATAY": "Yatay"}.get(s["trend_aligned"], "Karşı")
        data.append([str(i), sym, "BOĞA" if s["side"] == "BOGA" else "AYI", ty, f"{s['range_atr']:.2f}",
                     fmt_atr(s["atr14"]), fmt_price(s["close"]), bar_tr, mk.get(s["market"], s["market"]), src])
        bg = "#f7f7f7" if i % 2 else "#ffffff"
        c = [bg] * len(head)
        c[2] = "#d9f2dd" if s["side"] == "BOGA" else "#f8d7da"
        c[3] = {"Evet": "#d9f2dd", "Yatay": "#eeeeee"}.get(ty, "#f8d7da")
        colors.append(c)
    n = max(len(data), 1)
    fig_h = 0.62 + 0.21 * (n + 1) + (0.25 if errors else 0)
    fig, ax = plt.subplots(figsize=(7.2, fig_h), dpi=200)
    ax.axis("off")
    title = (f"1S Yutan Mum Sinyalleri · {tr_time} · {len(rows)} sinyal, {aligned} trend yönlü"
             if rows else f"1S Yutan Mum Taraması · {tr_time} · yeni sinyal yok")
    fig.text(0.01, 1 - 0.18 / fig_h, title, fontsize=8, fontweight="bold", va="top")
    if data:
        tb = ax.table(cellText=data, colLabels=head, cellColours=colors, loc="upper center", cellLoc="center",
                      colLoc="center", bbox=[0, 0, 1, 1])
        tb.auto_set_font_size(False)
        tb.set_fontsize(6.5)
        widths = [0.04, 0.17, 0.07, 0.07, 0.09, 0.12, 0.13, 0.07, 0.08, 0.08]
        for (r, c), cell in tb.get_celld().items():
            cell.set_width(widths[c])
            cell.set_edgecolor("#dddddd")
            cell.set_linewidth(0.4)
            if r == 0:
                cell.set_facecolor("#263238")
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            elif c == 1:
                cell.get_text().set_fontweight("bold")
                cell._loc = "left"
                cell.PAD = 0.04
    foot = ("Sadece trend yönlü sinyaller; Mum/ATR büyük olan üstte." if rows and aligned == len(rows) else
            "Sıralama: trend yönlü > yatay > karşı; eşitlikte Mum/ATR büyük olan üstte.")
    foot += " Trend: EMA50/200 (1S). Yatırım tavsiyesi değildir."
    if errors:
        foot = "Uyarı: " + "; ".join(errors)[:160] + "\n" + foot
    fig.text(0.01, 0.02 / fig_h * 4, foot, fontsize=5, color="#555555", va="bottom")
    top = 1 - 0.32 / fig_h
    bottom = (0.30 + (0.25 if errors else 0)) / fig_h
    ax.set_position([0.01, bottom, 0.98, top - bottom])
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


BG = "#f7eecb"  # sari tonu, hafif loş zemin


def render_charts(signals: list[dict], errors: list[str], now: datetime, path: str) -> list[str]:
    """Her sinyal icin son 50 mumun buyuk grafigi; sinyal basina ayri PNG. Dosya yollarini doner."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rows = sorted(signals, key=signal_rank)
    root, ext = os.path.splitext(path)
    out = []
    for k, s in enumerate(rows, 1):
        bars = s["ohlc"]
        import numpy as np
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200, facecolor=BG)
        ax.set_facecolor(BG)
        xs = np.arange(len(bars))
        sa = np.array([np.nan if b[5] is None else b[5] for b in bars], dtype=float)
        sb = np.array([np.nan if b[6] is None else b[6] for b in bars], dtype=float)
        ax.fill_between(xs, sa, sb, where=sa >= sb, color="#a5d6a7", alpha=0.45, interpolate=True, linewidth=0, zorder=1)
        ax.fill_between(xs, sa, sb, where=sa < sb, color="#616161", alpha=0.35, interpolate=True, linewidth=0, zorder=1)
        ax.plot(xs, sa, color="#43a047", linewidth=1.6, zorder=1)  # Senkou Span A: orta kalinlik
        ax.plot(xs, sb, color="#8e24aa", linewidth=2.8, zorder=1)  # Senkou Span B: kalin
        for i, (t, o, h, l, c, *_rest) in enumerate(bars):
            body = "#0d47a1" if c >= o else "#000000"  # yukselis: koyu mavi, dusus: koyu siyah
            ax.vlines(i, l, h, color="#000000", linewidth=0.8)  # igneler her iki yonde siyah
            ax.add_patch(Rectangle((i - 0.35, min(o, c)), 0.7, max(abs(c - o), 1e-12), color=body, zorder=3))
        last = len(bars) - 1
        lo = min([b[3] for b in bars] + list(sa[~np.isnan(sa)]) + list(sb[~np.isnan(sb)]))
        hi = max([b[2] for b in bars] + list(sa[~np.isnan(sa)]) + list(sb[~np.isnan(sb)]))
        pad = (hi - lo) * 0.05 or 1e-9
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(-1, len(bars))
        ax.axvspan(last - 0.5, last + 0.5, color="#ffb74d", alpha=0.6, zorder=0)
        ticks = [0, len(bars) // 4, len(bars) // 2, 3 * len(bars) // 4, last]
        ax.set_xticks(ticks)
        ax.set_xticklabels([bars[i][0] for i in ticks], fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.6)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
            sp.set_color("#cccccc")
        sym = s["symbol"].replace("USDT", "")
        side = "BOĞA" if s["side"] == "BOGA" else "AYI"
        tr = (datetime.strptime(s["bar_close_utc"], "%Y-%m-%d %H:%M") + timedelta(hours=3)).strftime("%d.%m %H:%M")
        ax.set_title(f"{sym} · {side} · Mum/ATR {s['range_atr']:.2f} · mum kapanışı {tr} TSİ (son 50 mum)",
                     fontsize=11, fontweight="bold",
                     color="#2e7d32" if s["side"] == "BOGA" else "#c62828", pad=8)
        fig.tight_layout()
        fp = f"{root}_{k}{ext}"
        fig.savefig(fp, dpi=200, facecolor=BG)
        plt.close(fig)
        out.append(fp)
    if not rows:
        fig, ax = plt.subplots(figsize=(9, 3), dpi=200)
        ax.axis("off")
        ax.text(0.5, 0.5, "Trend yönlü sinyal yok", ha="center", va="center", fontsize=12)
        fp = f"{root}_0{ext}"
        fig.savefig(fp, dpi=200, facecolor="white")
        plt.close(fig)
        out.append(fp)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, default=60, help="raporlanacak mum kapanis penceresi (dk)")
    ap.add_argument("--crypto-top", type=int, default=75, help="hacme gore ilk N kripto USDT perp (Bybit)")
    ap.add_argument("--stock-top", type=int, default=50, help="hacme gore ilk N hisse+emtia USDT perp (Bybit)")
    ap.add_argument("--wait", type=int, default=None, metavar="SN",
                    help="saat basi + SN saniyeye kadar bekle (:50'den sonra baslatilirsa sonraki saat)")
    ap.add_argument("--no-crypto", action="store_true")
    ap.add_argument("--no-yahoo", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--plain", action="store_true", help="tablo yerine eski duz metin cikti")
    ap.add_argument("--trend-only", action="store_true", help="sadece trend yonlu sinyaller")
    ap.add_argument("--charts", metavar="DOSYA", help="sinyallerin son 10 mum grafigini PNG olarak kaydet")
    ap.add_argument("--png", metavar="DOSYA", help="tabloyu ayrica PNG resim olarak kaydet")
    ap.add_argument("--now", help="test icin UTC zaman, ornek 2026-12-21T10:05")
    args = ap.parse_args()

    signals, errors = [], []
    uni = None
    if not args.no_crypto:
        try:
            uni = bybit_universe(args.crypto_top, args.stock_top)  # bekleme oncesi hazirlik
            plan_sources(uni, errors)
        except Exception as e:  # noqa: BLE001
            errors.append(f"Bybit (Coinalyze) alinamadi: {str(e)[:120]}")
    if args.wait is not None and not args.now:
        wait_after_hour(args.wait)
    now = (datetime.fromisoformat(args.now).replace(tzinfo=timezone.utc) if args.now
           else datetime.now(timezone.utc))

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

    if uni is not None:
        try:
            scan_mixed(uni, now, args.window, signals, errors)
        except Exception as e:  # noqa: BLE001
            errors.append(f"vadeli tarama hatasi: {str(e)[:120]}")

    if args.trend_only:
        signals = [x for x in signals if x["trend_aligned"] == "EVET"]

    if args.json:
        slim = [{k: v for k, v in x.items() if k != "ohlc"} for x in signals]
        print(json.dumps({"now_utc": now.isoformat(), "signals": slim, "errors": errors}, ensure_ascii=False, indent=1))
    else:
        print(format_report(signals, errors, now) if args.plain else format_table(signals, errors, now))
        if args.charts:
            try:
                for fp in render_charts(signals, errors, now, args.charts):
                    print(f"GRAFIK: {fp}")
            except Exception as e:  # noqa: BLE001
                print(f"\nGRAFIK olusturulamadi: {e}")
        if args.png:
            try:
                render_png(signals, errors, now, args.png)
                print(f"\nPNG: {args.png}")
            except Exception as e:  # resim olmasa da metin rapor gitsin
                print(f"\nPNG olusturulamadi: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
