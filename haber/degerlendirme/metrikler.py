"""Sınıflandırma ölçütleri: karışıklık matrisi, Precision, Recall, F1, Macro/Micro-F1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _bol(pay, payda):
    """0/0 durumunda 0 döndüren bölme."""
    pay, payda = np.asarray(pay, float), np.asarray(payda, float)
    return np.divide(pay, payda, out=np.zeros_like(pay), where=payda > 0)


def karisiklik(gercek, tahmin, siniflar) -> np.ndarray:
    """Satırları gerçek, sütunları tahmin edilen sınıf olan matris."""
    n = len(siniflar)
    g = np.searchsorted(siniflar, np.asarray(gercek))
    t = np.searchsorted(siniflar, np.asarray(tahmin))
    return np.bincount(g * n + t, minlength=n * n).reshape(n, n)


@dataclass(frozen=True)
class Rapor:
    """Bir modelin test sonucu."""

    tablo: pd.DataFrame  # sınıf bazında precision, recall, f1, destek
    matris: pd.DataFrame
    macro_f1: float
    micro_f1: float

    @classmethod
    def hesapla(cls, gercek, tahmin) -> "Rapor":
        gercek, tahmin = np.asarray(gercek), np.asarray(tahmin)
        if len(gercek) != len(tahmin) or not len(gercek):
            raise ValueError("Gerçek ve tahmin dizileri boş olmamalı ve eşit uzunlukta olmalı.")
        siniflar = np.unique(np.concatenate([gercek, tahmin]))
        m = karisiklik(gercek, tahmin, siniflar)
        dogru = np.diag(m)
        p, r = _bol(dogru, m.sum(axis=0)), _bol(dogru, m.sum(axis=1))
        f1 = _bol(2 * p * r, p + r)
        tablo = pd.DataFrame(
            {"precision": p, "recall": r, "f1": f1, "destek": m.sum(axis=1)}, index=siniflar
        )
        # Tek etiketli sınıflandırmada Micro-F1 doğruluğa (accuracy) eşittir.
        return cls(tablo, pd.DataFrame(m, siniflar, siniflar),
                   float(f1.mean()), float(dogru.sum() / m.sum()))


def bootstrap_araligi(gercek, tahmin, tekrar=1000, guven=0.95, tohum=42) -> tuple[float, float]:
    """Test kümesini yeniden örnekleyerek Macro-F1 güven aralığı hesaplar."""
    gercek, tahmin = np.asarray(gercek), np.asarray(tahmin)
    siniflar = np.unique(np.concatenate([gercek, tahmin]))
    n = len(siniflar)
    kod = np.searchsorted(siniflar, gercek) * n + np.searchsorted(siniflar, tahmin)
    olasilik = np.bincount(kod, minlength=n * n) / len(kod)
    # Örnekleri tek tek çekmek yerine matris hücreleri çok terimli dağılımdan çekilir.
    m = np.random.default_rng(tohum).multinomial(len(kod), olasilik, size=tekrar)
    m = m.reshape(tekrar, n, n)
    dogru = np.einsum("tii->ti", m)
    f1 = _bol(2 * dogru, m.sum(axis=1) + m.sum(axis=2)).mean(axis=1)
    kenar = (1 - guven) / 2 * 100
    alt, ust = np.percentile(f1, [kenar, 100 - kenar])
    return float(alt), float(ust)
