#!/usr/bin/env python3
"""Sanal (kagit uzerinde) takip: yutan mum sinyallerini borsa mumlarindan yeniden oynatir.

Gercek emir GONDERMEZ, hesap/anahtar kullanmaz. Durum saklamaz: her calistirmada baslangic
tarihinden bugune kadar butun saatleri ayni kurallarla bastan hesaplar. Strateji ayarlari
--cfg ile JSON olarak verilir. Kripto: Binance, hisse/emtia vadeli: Bitget (herkese acik veri).
"""
import argparse, collections, datetime as dt, json, threading, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

M = 60_000
H = 60 * M
DAY = 24 * H
TR = 3 * H  # TSI = UTC+3
WARM = 1000 * H
BN = "https://www.binance.com/fapi/v1"
BG = "https://api.bitget.com/api/v2/mix/market"
COM = {"XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT", "NATGASUSDT", "COPPERUSDT", "XPTUSDT", "PAXGUSDT", "XAUTUSDT"}
SKIP_BG = {x + "USDT" for x in "EURUSD USDJPY GBPUSD USDBRL DXY SP500 NDX100 JP225 KR200 HSI XPD H100 B200".split()}
SKIP_BN = {"PAXGUSDT", "XAUTUSDT"}
ERR: list[str] = []


class Rate:
    """Agirlik bazli hiz siniri (saniyede en fazla `per` birim)."""

    def __init__(self, per):
        self.per, self.next, self.lock = per, 0.0, threading.Lock()

    def wait(self, w=1):
        with self.lock:
            t = max(time.time(), self.next)
            self.next = t + w / self.per
        time.sleep(max(0.0, t - time.time()))


R_BN, R_BG = Rate(33), Rate(15)


def get(url, rate, w=1):
    for i in range(7):
        rate.wait(w)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return json.load(urllib.request.urlopen(req, timeout=25))
        except urllib.error.HTTPError as e:
            if e.code == 400:
                return None
            time.sleep(25 if e.code in (418, 429) else 2 + i)
        except Exception:  # noqa: BLE001
            time.sleep(2 + i)
    raise RuntimeError(url.split("?")[0].rsplit("/", 1)[-1])


q_ = urllib.parse.quote


def kl_bn(s, iv, a, b, lim=1500):
    step = {"1h": H, "1d": DAY, "1m": M}[iv]
    out = []
    while a < b:
        n = min(lim, (b - a) // step + 1)
        w = 1 if n < 100 else 2 if n < 500 else 5 if n <= 1000 else 10
        r = get(f"{BN}/klines?symbol={q_(s)}&interval={iv}&startTime={a}&endTime={b - 1}&limit={n}", R_BN, w)
        if not r:
            break
        out += [(int(x[0]), *(float(x[i]) for i in (1, 2, 3, 4, 7))) for x in r]
        a = int(r[-1][0]) + step
        if len(r) < n:
            break
    return out


def kl_bg(s, gr, a, b):
    out, e = {}, b
    while e > a:
        r = (get(f"{BG}/history-candles?symbol={s}&productType=USDT-FUTURES&granularity={gr}&endTime={e}&limit=200", R_BG) or {}).get("data")
        if not r:
            break
        for x in r:
            if a <= int(x[0]) < b:
                out[int(x[0])] = (int(x[0]), *(float(x[i]) for i in (1, 2, 3, 4, 6)))
        ne = int(r[0][0])
        if ne >= e:
            break
        e = ne
    return [out[k] for k in sorted(out)]


def pmap(f, items, n=8):
    def g(x):
        try:
            return f(x)
        except Exception as ex:  # noqa: BLE001
            ERR.append(f"{x if isinstance(x, str) else x[0]}: {ex}")
            return None
    with ThreadPoolExecutor(n) as p:
        return list(p.map(g, items))


def shortlist(daily, k):
    """Herhangi bir ardisik iki gunun toplam hacminde ilk k'ye giren semboller (24s siralamasinin ust kumesi)."""
    v = pd.DataFrame({s: pd.Series({r[0]: r[5] for r in d}) for s, d in daily.items() if d}).sort_index().fillna(0)
    two = v + v.shift(1).fillna(0)
    return list(two.columns[(two.rank(axis=1, ascending=False) <= k).any()])


def load(cfg, start, now):
    a = (start - WARM) // H * H
    ex = get(f"{BN}/exchangeInfo", R_BN)["symbols"]
    co = [x for x in ex if x["quoteAsset"] == "USDT" and x["contractType"] == "PERPETUAL" and x.get("underlyingType") == "COIN"
          and x["status"] in ("TRADING", "SETTLING") and x["symbol"] not in SKIP_BN]
    tick = {("BN", x["symbol"]): float(next(f["tickSize"] for f in x["filters"] if f["filterType"] == "PRICE_FILTER")) for x in co}
    ct = [x for x in get(f"{BG}/contracts?productType=USDT-FUTURES", R_BG)["data"] if x["isRwa"] == "YES" and x["symbol"] not in SKIP_BG]
    tick.update({("BG", x["symbol"]): float(x["priceEndStep"]) * 10 ** -int(x["pricePlace"]) for x in ct})
    d0 = start // DAY * DAY - 2 * DAY
    cs, st = [x["symbol"] for x in co], [x["symbol"] for x in ct if x["symbol"] not in COM]
    with ThreadPoolExecutor(2) as p:
        f1 = p.submit(lambda: dict(zip(cs, pmap(lambda s: kl_bn(s, "1d", d0, now, 99), cs))))
        f2 = p.submit(lambda: dict(zip(st, pmap(lambda s: kl_bg(s, "1Dutc", d0, now), st))))
        dc, ds = f1.result(), f2.result()
    keep_c = shortlist(dc, cfg["n_crypto"] * 2)
    keep_s = shortlist(ds, cfg["n_stock"] * 2)
    with ThreadPoolExecutor(2) as p:
        f1 = p.submit(lambda: dict(zip(keep_c, pmap(lambda s: kl_bn(s, "1h", a, now), keep_c))))
        com = [x["symbol"] for x in ct if x["symbol"] in COM]
        f2 = p.submit(lambda: dict(zip(keep_s + com, pmap(lambda s: kl_bg(s, "1H", a, now), keep_s + com))))
        hc, hs = f1.result(), f2.result()
    out = {}
    for ex_, dd in (("BN", hc), ("BG", hs)):
        for s, rows in dd.items():
            rows = [r for r in rows or [] if r[0] + H <= now]
            if len(rows) < 2:
                continue
            df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "q"])
            df["t"] = df["t"].astype("int64")
            pc = df.c.shift(1)
            tr = pd.concat([df.h - df.l, (df.h - pc).abs(), (df.l - pc).abs()], axis=1).max(axis=1)
            df["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
            df["ef"] = df.c.ewm(span=50, adjust=False).mean()
            df["es"] = df.c.ewm(span=200, adjust=False).mean()
            rg = df.h - df.l
            df["k"] = rg / rg.rolling(10).mean().shift(1)
            cat = "KRIPTO" if ex_ == "BN" else "EMTIA" if s in COM else "HISSE"
            out[(ex_, s)] = dict(cat=cat, tick=tick[(ex_, s)], df=df, bars=list(zip(df.t, df.o, df.h, df.l, df.c)))
    return out


def topn(data, cat, n):
    v = pd.DataFrame({k: pd.Series(d["df"].q.values, index=d["df"].t.values) for k, d in data.items() if d["cat"] == cat}).sort_index()
    v.columns = pd.MultiIndex.from_tuples(v.columns) if not isinstance(v.columns, pd.MultiIndex) else v.columns
    v = v.reindex(range(int(v.index[0]), int(v.index[-1]) + H, H)).fillna(0).rolling(24).sum()
    m = (v.rank(axis=1, ascending=False, method="first") <= n) & (v > 0)
    return {k: dict(zip(m.index, m[k].values)) for k in m.columns}


def signals(data, cfg, start, now):
    top = {"KRIPTO": topn(data, "KRIPTO", cfg["n_crypto"]), "HISSE": topn(data, "HISSE", cfg["n_stock"])}
    S = []
    for key, d in data.items():
        f, cat, tick = d["df"], d["cat"], d["tick"]
        o, h, l, c, t, ef, es, at, kk = (f[x].values for x in ("o", "h", "l", "c", "t", "ef", "es", "atr", "k"))
        ph, pl, pb = np.r_[np.nan, h[:-1]], np.r_[np.nan, l[:-1]], np.r_[np.nan, abs(c - o)[:-1]]
        with np.errstate(invalid="ignore"):
            ok = (h > ph) & (l < pl) & (c < o) & (abs(c - o) >= cfg["body"] * pb) & (c < pl) & (ef < es) & (c < es) & (kk >= cfg["range_x"])
        for i in np.flatnonzero(ok):
            T = int(t[i]) + H
            if i < 200 or not start <= T <= now:
                continue
            if cat != "KRIPTO" and not 4 <= (T // M % 1440) / 60 < 19:  # 07:00-21:00 TSI
                continue
            if cat in top and not top[cat][key].get(int(t[i]), False):
                continue
            e, st = float(pl[i]), float(h[i]) + tick
            rr = cfg["rr"].get(cat, cfg["rr"]["_"])
            tp = e - rr * (st - e)
            if c[i] <= tp:
                continue
            S.append(dict(key=key, cat=cat, T=T, i=int(i), entry=e, stop=st, tp=tp, score=(h[i] - l[i]) / at[i], risk=cfg["risk"][cat]))
    return S


_fine = {}


def fine(key, h):
    """h saatinin 1 dakikalik mumlari (ayni saatte hem stop hem hedef gorulurse siralama icin)."""
    if (key, h) not in _fine:
        try:
            r = kl_bn(key[1], "1m", h, h + H, 60) if key[0] == "BN" else kl_bg(key[1], "1m", h, h + H)
            _fine[(key, h)] = [x[:5] for x in r if h <= x[0] < h + H]
        except Exception as ex:  # noqa: BLE001
            ERR.append(f"{key[1]} 1dk: {ex}")
            _fine[(key, h)] = []
    return _fine[(key, h)]


def walk(bars, g, filled):
    ft = None
    for t, o, h, l, _ in bars:
        new = False
        if not filled:
            if h >= g["entry"]:
                filled, ft, new = True, t, True
            elif l <= g["tp"]:
                return False, None, t, None, "IPTAL"
            else:
                continue
        if h >= g["stop"]:
            return True, ft, t, (g["stop"] if new else max(o, g["stop"])), "STOP"
        if not new and l <= g["tp"]:
            return True, ft, t, g["tp"], "HEDEF"
    return filled, ft, None, None, None


def outcome(g, d, expiry):
    """g['st']: yok | bekliyor | acik | kapali ; g['out']=(giris, cikis, fiyat, neden)"""
    bars, nc = d["bars"], g["cat"] != "KRIPTO"
    cut = (g["T"] + TR) // DAY * DAY - TR + 23 * H + 45 * M  # 23:45 TSI
    lim = min(g["T"] + expiry * H, cut - 105 * M) if nc else g["T"] + expiry * H  # 22:00 TSI
    filled, ft, last = False, None, None
    for t, o, h, l, c in bars[g["i"] + 1:]:
        if nc and t >= cut:
            break
        if not filled and t >= lim:
            g["st"] = "yok"
            return
        hit_e, hs, hp = filled or h >= g["entry"], h >= g["stop"], l <= g["tp"]
        if not hit_e:
            if hp:
                g["st"], g["cancel"] = "yok", t + H
                return
            continue
        final, amb = nc and t + H > cut, hp and (hs or not filled)
        if amb or final:
            b = fine(g["key"], t)
            if b:
                f2, ft2, xt, xp, w = walk([x for x in b if not (nc and x[0] >= cut)], g, filled)
                if w == "IPTAL":
                    g["st"], g["cancel"] = "yok", t + H
                    return
                if not f2:
                    continue
                ft, filled = ft or ft2, True
                if w or final:
                    g["st"] = "kapali"
                    g["out"] = (ft, xt, xp, w) if w else (ft, cut, [x for x in b if x[0] < cut][-1][4], "23:45")
                    return
                last = c
                continue
        new, filled, ft = not filled, True, ft or t
        if hs or (hp and not new) or final:
            g["st"] = "kapali"
            g["out"] = ((ft, t + H - 1, g["stop"] if new else max(o, g["stop"]), "STOP") if hs
                        else (ft, t + H - 1, g["tp"], "HEDEF") if hp and not new else (ft, cut, c, "23:45"))
            return
        last = c
    if filled:
        if nc and bars[-1][0] + H >= cut:
            g["st"], g["out"] = "kapali", (ft, cut, last, "23:45")
        else:
            g["st"], g["fill"], g["last"] = "acik", ft, last
    else:
        g["st"] = "yok" if bars[-1][0] + H >= lim else "bekliyor"


_fund = {}


def funding(sym, a, b, start):
    if sym not in _fund:
        try:
            r = get(f"{BN}/fundingRate?symbol={q_(sym)}&startTime={start}&limit=1000", R_BN, 5) or []
            _fund[sym] = [(int(round(int(x["fundingTime"]) / H)) * H, float(x["fundingRate"])) for x in r]
        except Exception as ex:  # noqa: BLE001
            ERR.append(f"{sym} fonlama: {ex}")
            _fund[sym] = []
    return sum(f for t, f in _fund[sym] if a < t <= b)


def portfolio(S, cfg, start, now, cost):
    by = collections.defaultdict(list)
    for g in S:
        by[g["T"]].append(g)
    bal, act, tr, perh = float(cfg["balance"]), [], [], collections.Counter()
    hist, peak_all, maxdd, tot = collections.deque([(0, bal)]), bal, 0.0, collections.Counter()
    B, step = cfg["brake"], H // 2

    def brake(T):
        lo = T - B["days"] * DAY
        while len(hist) > 1 and hist[1][0] <= lo:
            hist.popleft()
        pk = max(bal, max(v for _, v in hist))
        return max(B["min"], min(1.0, 1 - (1 - bal / pk) / B["dd"])), pk

    for T in range(start, now + 1, step):
        for a in sorted((a for a in act if a["end"] <= T), key=lambda a: a["end"]):
            act.remove(a)
            g = a["g"]
            if g["st"] != "kapali":
                continue
            ft, xt, xp, w = g["out"]
            u, e = a["u"], g["entry"]
            gross, c = u * (e - xp), collections.Counter()
            if cost:
                fm, ft_ = cfg["fee"][g["cat"]]
                c["komisyon"] = u * (e * fm + xp * (fm if w == "HEDEF" else ft_))
                c["kayma"] = 0.0 if w == "HEDEF" else u * e * cfg["slip"]
                c["fonlama"] = -u * e * funding(g["key"][1], ft, xt, start) if g["cat"] == "KRIPTO" else 0.0
            p = gross - sum(c.values())
            tot.update(c)
            bal += p
            peak_all = max(peak_all, bal)
            maxdd = max(maxdd, 1 - bal / peak_all)
            hist.append((xt, bal))
            tr.append(dict(sym=g["key"][1], cat=g["cat"], sinyal=g["T"], giris_t=ft, cikis_t=xt, giris=e, stop=g["stop"], hedef=g["tp"],
                           cikis=xp, neden=w, R=(e - xp) / (g["stop"] - e), risk=a["risk"], pnl=p, bakiye=bal))
        if bal <= 0:
            break
        first, rest, seen = [], [], set()
        for g in sorted(by.get(T, []), key=lambda g: -g["score"]):
            (rest if g["cat"] in seen else first).append(g)
            seen.add(g["cat"])
        for g in first + rest:
            if (perh[T] >= cfg["per_hour"] or len(act) >= cfg["max_open"] or sum(a["g"]["cat"] == g["cat"] for a in act) >= cfg["max_cat"]
                    or any(a["g"]["key"] == g["key"] for a in act)):
                continue
            dist, m = g["stop"] - g["entry"], brake(T)[0]
            want = g["risk"] * m * bal / dist
            room = max(0.0, cfg["lev_total"] * bal - sum(a["u"] * a["g"]["entry"] for a in act)) / g["entry"]
            u = min(want, cfg["lev"] * bal / g["entry"], room)
            if u <= want * .02:
                continue
            x = g["out"][1] + 1 if g["st"] == "kapali" else g.get("cancel", g["T"] + cfg["expiry"] * H) if g["st"] == "yok" else now + DAY
            act.append(dict(g=g, u=u, end=-(-x // step) * step, risk=u * dist / bal, lev=u * g["entry"] / bal))
            perh[T] += 1
    m, pk = brake(now)
    return dict(bal=bal, tr=pd.DataFrame(tr), act=act, brake=m, peak=pk, maxdd=maxdd, tot=tot)


def tl(t, f="%d.%m %H:%M"):
    return dt.datetime.fromtimestamp((t + TR) / 1000, dt.timezone.utc).strftime(f)


def num(x, n=0):
    return f"{x:,.{n}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def px(x):
    return f"{x:.6g}".replace(".", ",")


def report(A, C, cfg, start, now, nsig):
    n0, t = cfg["balance"], A["tr"]
    day = now - DAY
    prev = n0 if not len(t) or not (t.cikis_t < day).any() else t[t.cikis_t < day].bakiye.iloc[-1]
    new = t[t.cikis_t >= day] if len(t) else t
    gun = (now - start) / DAY
    L = [f"BILDIRIM: Sanal bakiye {num(A['bal'])} $ (son 24 saat {'+' if A['bal'] >= prev else ''}{num(A['bal'] - prev)} $), {len(new)} işlem kapandı, "
         f"{sum(a['g']['st'] == 'acik' for a in A['act'])} açık", "",
         f"**Sanal takip · {tl(now, '%d.%m.%Y %H:%M')} TSİ · {gun:.0f}. gün**", "",
         "| | Gerçek maliyetli | Maliyetsiz |", "|---|---|---|",
         f"| Bakiye | **{num(A['bal'])} $** | {num(C['bal'])} $ |",
         f"| Başlangıçtan beri | {num(100 * (A['bal'] / n0 - 1), 1)}% | {num(100 * (C['bal'] / n0 - 1), 1)}% |",
         f"| En derin düşüş | -{num(100 * A['maxdd'], 1)}% | -{num(100 * C['maxdd'], 1)}% |",
         f"| Fren katsayısı | {num(A['brake'], 2)} | {num(C['brake'], 2)} |", ""]
    if len(t):
        L += [f"Toplam {len(t)} kapanan işlem, %{num(100 * (t.R > 0).mean(), 1)} kazandı. Komisyon {num(A['tot']['komisyon'], 1)} $, "
              f"kayma (varsayım) {num(A['tot']['kayma'], 1)} $, fonlama {num(A['tot']['fonlama'], 1)} $ (eksi = gelir).", ""]
    if len(new):
        L += ["Son 24 saatte kapananlar:", "", "| Parite | Giriş | Çıkış | Sonuç | Kâr/zarar |", "|---|---|---|---|---|"]
        L += [f"| {r.sym} | {tl(r.giris_t)} · {px(r.giris)} | {tl(r.cikis_t)} · {px(r.cikis)} | {r.neden} | {num(r.pnl, 1)} $ |" for r in new.itertuples()]
        L.append("")
    op = [a for a in A["act"] if a["g"]["st"] in ("acik", "bekliyor")]
    if op:
        L += ["Açık ve bekleyenler:", "", "| Parite | Durum | Giriş | Stop | Hedef | Risk |", "|---|---|---|---|---|---|"]
        L += [f"| {a['g']['key'][1]} | {'açık' if a['g']['st'] == 'acik' else 'emir bekliyor'} | {px(a['g']['entry'])} | {px(a['g']['stop'])} | "
              f"{px(a['g']['tp'])} | %{num(100 * a['risk'], 2)} |" for a in op]
        L.append("")
    if not len(t) and not op:
        L += ["Henüz işlem yok.", ""]
    L.append(f"Taranan sinyal: {nsig}. Gerçek emir gönderilmedi. Yatırım tavsiyesi değildir.")
    if ERR:
        L.append(f"EKSIK VERI ({len(ERR)}): " + "; ".join(ERR[:5]))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--now", help="test icin: UTC ISO zamani")
    ap.add_argument("--csv")
    z = ap.parse_args()
    cfg = json.loads(z.cfg)
    iso = lambda s: int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)  # noqa: E731
    start = iso(cfg["start"])
    now = (iso(z.now) if z.now else int(time.time() * 1000)) // H * H
    if now <= start:
        print("BILDIRIM: Sanal takip henüz başlamadı")
        return
    data = load(cfg, start, now)
    S = signals(data, cfg, start, now)
    pmap(lambda g: outcome(g, data[g["key"]], cfg["expiry"]), S, 6)
    S = [g for g in S if "st" in g]
    A, C = portfolio(S, cfg, start, now, True), portfolio(S, cfg, start, now, False)
    if z.csv:
        A["tr"].to_csv(z.csv, index=False)
    print(report(A, C, cfg, start, now, len(S)))


if __name__ == "__main__":
    main()
