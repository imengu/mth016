"""Clickbait sınıflandırıcıları ve ikisini birleştiren tespit sınıfı.

ClickbaitTR yalnızca başlık içerdiği için iki sinyal ayrı modellerle öğrenilir:
  üslup modeli: gerçek etiketli başlıklar (ClickbaitTR)
  uyum modeli:  TTC4900'den üretilen eşleşen / eşleşmeyen başlık-gövde çiftleri
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from haber.ozellik.vektor import TfidfVektor
from haber.veri.alanlar import paragraflari_ayir

from .ozellikler import USLUP_ADLARI, UslupOzellikleri, UyumOzellikleri, uslup_ozellikleri

TOHUM = 42


def agac_modeli(ad: str):
    """Random Forest ya da Gradient Boosted Trees."""
    if ad == "Random Forest":
        return RandomForestClassifier(
            300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=TOHUM
        )
    if ad == "Gradient Boosted Trees":
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=TOHUM
        )
    raise ValueError(f"Bilinmeyen model: {ad!r}")


AGACLAR = ("Random Forest", "Gradient Boosted Trees")


def uslup_modeli(ad: str):
    """Yalnızca üslup özelliklerini kullanan başlık sınıflandırıcısı."""
    return make_pipeline(UslupOzellikleri(), agac_modeli(ad))


def kelime_modeli():
    """Karşılaştırma tabanı: başlık kelimeleri üzerinde TF-IDF + LinearSVC."""
    return make_pipeline(TfidfVektor(), LinearSVC(C=0.5, class_weight="balanced",
                                                  random_state=TOHUM))


def uyum_modeli(ad: str):
    """Başlık-gövde uyum özelliklerini kullanan sınıflandırıcı."""
    return make_pipeline(UyumOzellikleri(), agac_modeli(ad))


def uyumsuz_ciftler(haberler: pd.DataFrame, tohum: int = TOHUM) -> pd.DataFrame:
    """Her haberden bir uyumlu, bir uyumsuz örnek üretir (uyumsuz = 1).

    Uyumsuz örnekte başlık, aynı kategorideki başka bir haberin metniyle eşlenir.
    Kategori aynı tutulur ki model konu farkını değil içerik uyumunu öğrensin.
    """
    rng = np.random.default_rng(tohum)
    parcalar = []
    for _, grup in haberler.groupby("etiket"):
        if len(grup) < 2:
            continue
        # Rastgele sıradaki halkada bir kaydırma: hiçbir haber kendisiyle eşleşmez.
        sira = rng.permutation(len(grup))
        kaynak = np.empty(len(grup), dtype=int)
        kaynak[sira] = np.roll(sira, 1)
        karisik = grup[["spot", "govde"]].iloc[kaynak].reset_index(drop=True)
        karisik.insert(0, "baslik", grup["baslik"].to_numpy())
        parcalar += [grup[["baslik", "spot", "govde"]].assign(uyumsuz=0),
                     karisik.assign(uyumsuz=1)]
    return pd.concat(parcalar, ignore_index=True)


@dataclass(frozen=True)
class Sonuc:
    """Tek haber için clickbait çıktısı."""

    uslup_olasiligi: float
    uyumsuzluk_olasiligi: float | None  # gövde verilmediyse None
    kosinus: float | None
    uslup: dict[str, float]

    @property
    def skor(self) -> float:
        """İki sinyalin büyüğü: biri bile güçlüyse haber şüphelidir."""
        return max(self.uslup_olasiligi, self.uyumsuzluk_olasiligi or 0.0)

    @property
    def clickbait(self) -> bool:
        return self.skor >= 0.5


class ClickbaitTespiti:
    """Eğitilmiş üslup ve uyum modellerini birlikte çalıştırır."""

    def __init__(self, uslup, uyum):
        self.uslup = uslup
        self.uyum = uyum

    def incele(self, baslik: str, metin: str = "") -> Sonuc:
        haber = paragraflari_ayir(baslik, metin)
        if not haber.baslik:
            raise ValueError("Başlık boş olamaz.")
        p_uslup = float(self.uslup.predict_proba([haber.baslik])[0, 1])
        p_uyum = kosinus = None
        if haber.icerik:
            tablo = pd.DataFrame([{"baslik": haber.baslik, "spot": haber.spot,
                                   "govde": haber.govde}])
            p_uyum = float(self.uyum.predict_proba(tablo)[0, 1])
            kosinus = float(self.uyum[0].transform(tablo)[0, 0])
        ozellik = dict(zip(USLUP_ADLARI, uslup_ozellikleri(haber.baslik)))
        return Sonuc(p_uslup, p_uyum, kosinus, ozellik)
