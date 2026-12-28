"""Veri setlerini indirme, okuma ve ortak şemaya çevirme.

Konu verisi şeması:     baslik, spot, govde, etiket, kesin, dil
Clickbait verisi şeması: baslik, etiket (1 = clickbait), kaynak
"""

from __future__ import annotations

import re
import shutil
import ssl
import urllib.request
from pathlib import Path

import certifi
import pandas as pd

from .alanlar import duz_metni_ayir
from .temizleme import ham_temizle

VERI_DIZINI = Path(__file__).resolve().parents[2] / "veri"
_HAM = "https://raw.githubusercontent.com"
# Adresler commit'e sabitlenmiştir: depo değişse de aynı veri iner.
_TTC = f"{_HAM}/savasy/TurkishTextClassification/c4134d12686da86f520eed618fd012dda8e59251"
_AG = f"{_HAM}/mhjabreel/CharCnn_Keras/555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv"
_CB = (
    f"{_HAM}/clickbaittr/turkish-clickbait-dataset/"
    "1ad823f16a103e73f7d2b4ec8a18236090114a98/dataset"
)
DOSYALAR = {
    "ttc4900.csv": f"{_TTC}/7allV03.csv",
    "ag_train.csv": f"{_AG}/train.csv",
    "ag_test.csv": f"{_AG}/test.csv",
    "limon.csv": f"{_CB}/limon_clickbait.csv",
    "spoiler.csv": f"{_CB}/spoiler_clickbait.csv",
    "evrensel.csv": f"{_CB}/evrensel_non-clickbait.csv",
    "diken.csv": f"{_CB}/diken_non-clickbait.csv",
}
TTC_KATEGORILER = {
    "ekonomi": "Ekonomi", "dunya": "Dünya", "spor": "Spor",
    "teknoloji": "Teknoloji", "saglik": "Sağlık", "kultur": "Kültür",
}
AG_KATEGORILER = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
CLICKBAIT_KAYNAK = {"limon": 1, "spoiler": 1, "evrensel": 0, "diken": 0}


def indir(dizin: Path = VERI_DIZINI) -> None:
    """Eksik veri dosyalarını indirir, var olanlara dokunmaz."""
    dizin.mkdir(parents=True, exist_ok=True)
    # Mac'te Python kurulumu kök sertifikaları tanımayabiliyor, certifi listesi eklenir.
    guven = ssl.create_default_context()
    guven.load_verify_locations(certifi.where())
    for ad, adres in DOSYALAR.items():
        hedef = dizin / ad
        if hedef.exists():
            continue
        gecici = hedef.with_suffix(".indiriliyor")
        try:
            with urllib.request.urlopen(adres, timeout=60, context=guven) as kaynak:
                with open(gecici, "wb") as dosya:
                    shutil.copyfileobj(kaynak, dosya)
        except OSError as hata:
            gecici.unlink(missing_ok=True)
            raise RuntimeError(f"{ad} indirilemedi ({adres}): {hata}") from hata
        gecici.replace(hedef)
        print(f"indirildi: {ad}")


def _yol(ad: str, dizin: Path) -> Path:
    yol = dizin / ad
    if not yol.exists():
        raise FileNotFoundError(f"{yol} yok. Önce 'python -m betikler.veri_hazirla' çalıştırın.")
    return yol


def ttc4900(dizin: Path = VERI_DIZINI) -> pd.DataFrame:
    """TTC4900'ün proje kapsamındaki altı kategorisi, tekrarlar silinmiş halde."""
    ham = pd.read_csv(_yol("ttc4900.csv", dizin))
    ham["category"] = ham["category"].str.strip()
    # Tekrarlar eğitim ve teste birden düşerse skor yapay olarak yükselir.
    ham = ham[ham["category"].isin(TTC_KATEGORILER)].drop_duplicates("text")
    haberler = [duz_metni_ayir(m) for m in ham["text"]]
    return pd.DataFrame({
        "baslik": [h.baslik for h in haberler],
        "spot": [h.spot for h in haberler],
        "govde": [h.govde for h in haberler],
        "etiket": ham["category"].map(TTC_KATEGORILER).to_numpy(),
        "kesin": [h.kesin for h in haberler],
        "dil": "tr",
    })


def ag_news(bolum: str, dizin: Path = VERI_DIZINI, orneklem: int | None = None) -> pd.DataFrame:
    """AG News. Veri yalnızca başlık ve kısa özet içerdiği için gövde alanı boştur."""
    ham = pd.read_csv(_yol(f"ag_{bolum}.csv", dizin), header=None, names=["e", "b", "s"])
    if orneklem and orneklem < len(ham):
        ham = ham.sample(orneklem, random_state=42)
    return pd.DataFrame({
        "baslik": ham["b"].map(ham_temizle).to_numpy(),
        "spot": ham["s"].map(ham_temizle).to_numpy(),
        "govde": "",
        "etiket": ham["e"].map(AG_KATEGORILER).to_numpy(),
        "kesin": True,
        "dil": "en",
    })


_ETIKET_ISARETI = re.compile(r"[@#]\w+")
_KAYNAK_IZI = re.compile(r"\s*[-|]\s*(?:Diken|Evrensel(?:\.net)?|MedyaTava)\s*$", re.IGNORECASE)
_KESIK = re.compile(r"\s*(?:…|\.\.\.)\s*$")


def tweet_basligi(metin: object) -> str:
    """Tweet'ten yalnızca haber başlığını çıkarır.

    Bağlantı, kullanıcı adı, etiket ve gazete imzası silinir. Kalsalardı model
    clickbait'i değil, tweet'i hangi hesabın attığını öğrenirdi.
    """
    if not isinstance(metin, str):
        return ""
    # Twitter bağlantıyı kısaltınca ardından " …" bırakıyor, bu başlığa ait değil.
    metin = re.sub(r"(https?://\S+)\s*…", r"\1", metin)
    metin = _ETIKET_ISARETI.sub(" ", ham_temizle(metin))
    metin = re.sub(r"^RT\s*:?\s*", "", metin.strip())
    metin = _KAYNAK_IZI.sub("", metin).strip(" |-")
    # Diken tweetlerinde başlık iki kez yazılmış olabiliyor, ilk kopya tutulur.
    kelimeler = metin.split()
    for i in range(4, len(kelimeler) - 3):
        if kelimeler[i : i + 3] == kelimeler[:3]:
            metin = " ".join(kelimeler[:i])
            break
    # Üç nokta clickbait ipucudur; tek biçime indirilir.
    return _KESIK.sub("...", metin).strip()


def clickbait_tr(dizin: Path = VERI_DIZINI) -> pd.DataFrame:
    """ClickbaitTR başlıkları (Genç ve Surer, 2021), kaynak bilgisiyle birlikte."""
    parcalar = []
    for kaynak, etiket in CLICKBAIT_KAYNAK.items():
        ham = pd.read_csv(_yol(f"{kaynak}.csv", dizin), encoding="utf-8-sig")
        parcalar.append(pd.DataFrame({
            "baslik": ham["full_text"].map(tweet_basligi), "etiket": etiket, "kaynak": kaynak,
        }))
    veri = pd.concat(parcalar, ignore_index=True)
    veri = veri[veri["baslik"].str.split().str.len() >= 3]
    anahtar = veri["baslik"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    return veri[~anahtar.duplicated()].reset_index(drop=True)
