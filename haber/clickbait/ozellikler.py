"""Clickbait için üslup özellikleri ve başlık-gövde uyum özellikleri."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from haber.ozellik.vektor import TfidfVektor
from haber.veri.temizleme import kucult

# Merak boşluğu yaratan ya da abartı taşıyan kalıplar.
MERAK = re.compile(
    r"\b(?:işte|bakın|meğer|sır\w*|gizli|gizem\w*|nedeni|sebebi|belli oldu|ortaya çıktı|"
    r"böyle|bunu|bunlar|öyle bir|o isim|o anlar?|görenler|duyanlar|bilmeniz)\b"
)
ABARTI = re.compile(
    r"\b(?:şok\w*|flaş|bomba|olay|inanılmaz|dikkat|müthiş|büyük|dev|çılgın\w*|skandal|"
    r"korkunç|dehşet|son dakika|yıkıldı|sarstı|gündeme oturdu)\b"
)
SORU = re.compile(r"\b(?:neden|nasıl|kim|kimdir|ne|nerede|kaç|hangi|m[ıiuü])\b")
SES = re.compile(r"[^\W\d_]")

USLUP_ADLARI = [
    "soru_yogunlugu", "unlem_yogunlugu", "uc_nokta", "buyuk_harf_orani",
    "tamami_buyuk_kelime", "kelime_sayisi", "ort_kelime_uzunlugu", "rakam_var",
    "iki_nokta", "merak_kalibi", "abarti_kalibi", "soru_sozcugu",
]
UYUM_ADLARI = ["kosinus", "spot_kosinus", "kapsama", "idf_kapsama"]


def uslup_ozellikleri(baslik: str) -> list[float]:
    """Tek başlığın üslup vektörü, sırası USLUP_ADLARI ile aynıdır."""
    kelimeler = baslik.split()
    n = max(len(kelimeler), 1)
    harfler = SES.findall(baslik)
    kucuk = kucult(baslik)
    return [
        baslik.count("?") / n,
        baslik.count("!") / n,
        float("..." in baslik or "…" in baslik),
        sum(h.isupper() for h in harfler) / max(len(harfler), 1),
        sum(len(k) > 1 and k.isupper() for k in kelimeler) / n,
        float(len(kelimeler)),
        len(harfler) / n,
        float(any(c.isdigit() for c in baslik)),
        float(":" in baslik),
        float(len(MERAK.findall(kucuk))),
        float(len(ABARTI.findall(kucuk))),
        float(len(SORU.findall(kucuk))),
    ]


class UslupOzellikleri(TransformerMixin, BaseEstimator):
    """Başlık listesini yoğun üslup matrisine çevirir."""

    def fit(self, X, y=None):
        self.n_features_in_ = 1
        return self

    def transform(self, X):
        return np.array([uslup_ozellikleri(b) for b in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(USLUP_ADLARI)


class UyumOzellikleri(TransformerMixin, BaseEstimator):
    """Başlık ile içerik arasındaki sözcük uyumunu ölçer.

    Girdi: baslik, spot ve govde sütunları olan tablo.
      kosinus:      başlık ile spot + gövdenin TF-IDF kosinüsü
      spot_kosinus: başlık ile yalnızca spotun kosinüsü
      kapsama:      başlık terimlerinin içerikte geçen oranı
      idf_kapsama:  aynı oranın nadir terimlere daha çok ağırlık veren hali
    """

    def __init__(self, dil="tr"):
        self.dil = dil

    @staticmethod
    def _icerik(X: pd.DataFrame) -> pd.Series:
        return X["spot"] + " " + X["govde"]

    def fit(self, X: pd.DataFrame, y=None):
        self.vektor_ = TfidfVektor(dil=self.dil, ngram=(1, 1), min_df=1, max_ozellik=None)
        self.vektor_.fit(X["baslik"] + " " + self._icerik(X))
        return self

    def transform(self, X: pd.DataFrame):
        b = self.vektor_.transform(X["baslik"])
        s = self.vektor_.transform(X["spot"])
        i = self.vektor_.transform(self._icerik(X))
        # Vektörler L2 normlu olduğundan iç çarpım kosinüse eşittir.
        kosinus = np.asarray(b.multiply(i).sum(axis=1)).ravel()
        spot = np.asarray(b.multiply(s).sum(axis=1)).ravel()
        var = b.astype(bool).astype(float).tocsr()
        ortak = var.multiply(i.astype(bool)).tocsr()
        terim = np.maximum(np.asarray(var.sum(axis=1)).ravel(), 1)
        kapsama = np.asarray(ortak.sum(axis=1)).ravel() / terim
        idf = self.vektor_.idf_
        idf_kapsama = (ortak @ idf) / np.maximum(var @ idf, 1e-9)
        return np.column_stack([kosinus, spot, kapsama, idf_kapsama])

    def get_feature_names_out(self, input_features=None):
        return np.array(UYUM_ADLARI)
