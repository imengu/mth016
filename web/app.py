"""Haber Analizi web sitesi: site/ altındaki sayfayı ve tahmin API'sini sunar.

Depo kökünden çalıştırma: uvicorn web.app:app
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from haber.clickbait.ozellikler import ABARTI, MERAK, SORU
from haber.veri.alanlar import paragraflari_ayir
from haber.veri.temizleme import kucult

from . import ornekler

KOK = Path(__file__).resolve().parents[1]
SITE = Path(__file__).resolve().parent / "site"
EN_UZUN_BASLIK, EN_UZUN_METIN = 300, 20_000

ISARET_ADI = {
    "soru_yogunlugu": "Soru işareti", "unlem_yogunlugu": "Ünlem", "uc_nokta": "Üç nokta",
    "tamami_buyuk_kelime": "Büyük harfli kelime", "merak_kalibi": "Merak kalıbı",
    "abarti_kalibi": "Abartılı kelime", "soru_sozcugu": "Soru sözcüğü",
}


@lru_cache(maxsize=1)
def modeller():
    konu = joblib.load(KOK / "modeller" / "konu.joblib")
    tespit = joblib.load(KOK / "modeller" / "clickbait.joblib")
    # Tek haberde iş parçacığı açmak hesaplamadan uzun sürüyor.
    tespit.uslup[-1].n_jobs = tespit.uyum[-1].n_jobs = 1
    return konu, tespit


def karar(skor: float) -> str:
    """Model 0,5'te karar verir. 0,5-0,8 arası sitede kararsız gösterilir."""
    return "tuzak" if skor >= 0.8 else "kararsiz" if skor >= 0.5 else "normal"


def parcala(baslik: str) -> list[dict]:
    """Başlığı, modelin üslup özelliklerine giren yerler işaretli parçalara böler."""
    aralik = [m.span() for m in re.finditer(r"[!?]+|\.\.\.|…", baslik)]
    aralik += [m.span() for m in re.finditer(r"\w+", baslik) if len(m[0]) > 1 and m[0].isupper()]
    kucuk = kucult(baslik)
    if len(kucuk) == len(baslik):  # konumlar ancak uzunluk aynıysa örtüşür
        for kalip in (MERAK, ABARTI, SORU):
            aralik += [m.span() for m in kalip.finditer(kucuk)]
    parcalar, son = [], 0
    for bas, bit in sorted(aralik):
        if bit <= son:
            continue
        bas = max(bas, son)
        if bas > son:
            parcalar.append({"t": baslik[son:bas], "i": False})
        parcalar.append({"t": baslik[bas:bit], "i": True})
        son = bit
    if son < len(baslik):
        parcalar.append({"t": baslik[son:], "i": False})
    return parcalar


def incele(baslik: str, metin: str) -> dict:
    konu, tespit = modeller()
    tam = paragraflari_ayir(baslik, metin).tam_metin
    skorlar = sorted(zip(konu.classes_, map(float, konu.decision_function([tam])[0])),
                     key=lambda c: -c[1])
    s = tespit.incele(baslik, metin)
    return {
        "konu": skorlar[0][0], "skorlar": skorlar, "skor": s.skor, "karar": karar(s.skor),
        "uslup": s.uslup_olasiligi, "uyumsuzluk": s.uyumsuzluk_olasiligi,
        "parcalar": parcala(baslik),
        "isaretler": [ad for k, ad in ISARET_ADI.items() if s.uslup.get(k)],
    }


@lru_cache(maxsize=1)
def ornek_listesi() -> list[dict]:
    """Kurgu haberler ve modelin onlar için tahmini (toplu, tek seferde)."""
    konu, tespit = modeller()
    tablo = ornekler.tablo()
    haberler = [paragraflari_ayir(b, m) for b, m in zip(tablo["baslik"], tablo["metin"])]
    alan = pd.DataFrame([{"baslik": h.baslik, "spot": h.spot, "govde": h.govde} for h in haberler])
    uslup = tespit.uslup.predict_proba(alan["baslik"])[:, 1]
    uyum = tespit.uyum.predict_proba(alan)[:, 1]
    tahmin = konu.predict([h.tam_metin for h in haberler])
    return [
        {"baslik": o.baslik, "metin": o.metin, "kategori": o.kategori,
         "tur": "normal" if o.tur == "Normal" else "tuzak", "tahmin": str(t),
         "skor": float(max(a, b)), "karar": karar(max(a, b))}
        for o, t, a, b in zip(tablo.itertuples(), tahmin, uslup, uyum)
    ]


@lru_cache(maxsize=1)
def deney_sonuclari() -> dict:
    """sonuclar/ altındaki tabloları grafiklerin beklediği biçime çevirir."""
    oku = lambda ad: pd.read_csv(KOK / "sonuclar" / f"{ad}.csv")

    def grafik(tablo, satir, sutun, deger, satirlar, sutunlar, adlar=None):
        p = tablo.pivot(index=satir, columns=sutun, values=deger).loc[satirlar, sutunlar]
        return {"seriler": [(adlar or {}).get(s, s) for s in sutunlar],
                "satirlar": [{"ad": str(i), "degerler": [float(v) for v in d]}
                             for i, d in zip(p.index, p.to_numpy())]}

    konu, girdi, denge, cb = map(oku, ("konu_modeller", "girdi_ttc4900", "dengesizlik",
                                       "clickbait_baslik"))
    sira = list(konu["model"].unique())
    denge["ad"] = [f"%{o * 100:.0f}" for o in denge["oran"]]
    return {
        "modeller": grafik(konu, "model", "vektor", "macro_f1", sira, ["tfidf", "bm25"],
                           {"tfidf": "TF-IDF", "bm25": "BM25"}),
        "girdi": grafik(girdi, "model", "girdi", "macro_f1", sira,
                        ["Başlık", "İlk paragraf", "Tam metin"]),
        "denge": grafik(denge, "ad", "strateji", "azinlik_recall", list(denge["ad"].unique()),
                        list(denge["strateji"].unique())),
        "clickbait": grafik(cb, "model", "bolme", "macro_f1", list(cb["model"].unique()),
                            ["Rastgele", "Kaynak dışı"],
                            {"Rastgele": "Bilinen kaynaklar", "Kaynak dışı": "Yeni kaynaklar"}),
    }


async def api_incele(istek: Request) -> JSONResponse:
    try:
        veri = await istek.json()
        baslik, metin = str(veri["baslik"]).strip(), str(veri.get("metin") or "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return JSONResponse({"hata": "Geçersiz istek."}, 400)
    if not baslik or len(baslik) > EN_UZUN_BASLIK or len(metin) > EN_UZUN_METIN:
        return JSONResponse({"hata": "Başlık boş ya da metin çok uzun."}, 422)
    try:
        return JSONResponse(await run_in_threadpool(incele, baslik, metin))
    except ValueError:  # temizlikten sonra başlıkta kelime kalmadı
        return JSONResponse({"hata": "Başlıkta okunabilir kelime yok."}, 422)


async def api_veri(istek: Request) -> JSONResponse:
    govde = {"ornekler": await run_in_threadpool(ornek_listesi), "sonuclar": deney_sonuclari()}
    return JSONResponse(govde, headers={"Cache-Control": "public, max-age=300, s-maxage=86400"})


app = Starlette(routes=[
    Route("/api/incele", api_incele, methods=["POST"]),
    Route("/api/veri", api_veri),
    Mount("/", StaticFiles(directory=SITE, html=True)),
])
