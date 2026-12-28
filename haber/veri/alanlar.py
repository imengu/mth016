"""Haberi başlık, spot ve gövde alanlarına ayırma."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .temizleme import ham_temizle

YEDEK_BASLIK = 8   # sınır bulunamazsa başlık sayılan kelime sayısı
YEDEK_SPOT = 40    # sınır bulunamazsa ilk paragraf sayılan kelime sayısı


@dataclass(frozen=True)
class Haber:
    """Alanlarına ayrılmış tek bir haber."""

    baslik: str
    spot: str = ""
    govde: str = ""
    kesin: bool = True  # alan sınırları veriden mi geldi, tahmin mi edildi

    @property
    def tam_metin(self) -> str:
        return " ".join(p for p in (self.baslik, self.spot, self.govde) if p)

    @property
    def icerik(self) -> str:
        """Başlık dışındaki her şey (başlık-gövde benzerliği için)."""
        return " ".join(p for p in (self.spot, self.govde) if p)


def _tekrar_bul(
    kelimeler: list[str], n: int = 5, en_uzun_baslik: int = 25, en_uzun_spot: int = 120
) -> tuple[int, int] | None:
    """Spotun başladığı ve gövdede tekrarlandığı yeri arar.

    TTC4900'de başlık, spot ve gövde ayraçsız birleştirilmiş. Birçok haberde gövde
    spotun aynısıyla başlıyor. n kelimelik bir dizinin ilk tekrarı (p, q) ise
    başlık = [0, p), spot = [p, q), gövde = [q, son) olur.
    """
    for p in range(2, min(en_uzun_baslik, len(kelimeler) - n) + 1):
        dizi = kelimeler[p : p + n]
        for q in range(p + n, min(len(kelimeler) - n + 1, p + en_uzun_spot)):
            if kelimeler[q] == dizi[0] and kelimeler[q : q + n] == dizi:
                return p, q
    return None


def duz_metni_ayir(metin: str) -> Haber:
    """Ayraçsız haberi alanlara böler, sınır yoksa sabit uzunluk kullanır."""
    kelimeler = ham_temizle(metin).split()
    sinir = _tekrar_bul(kelimeler)
    if sinir:
        p, q = sinir
    else:
        p, q = YEDEK_BASLIK, YEDEK_BASLIK + YEDEK_SPOT
    return Haber(
        " ".join(kelimeler[:p]),
        " ".join(kelimeler[p:q]),
        " ".join(kelimeler[q:]),
        kesin=sinir is not None,
    )


def paragraflari_ayir(baslik: str, metin: str) -> Haber:
    """Başlığı ayrı verilen haberde ilk paragrafı spot kabul eder."""
    paragraflar = [ham_temizle(p) for p in re.split(r"\n+", metin or "")]
    paragraflar = [p for p in paragraflar if p]
    spot = paragraflar[0] if paragraflar else ""
    return Haber(ham_temizle(baslik), spot, " ".join(paragraflar[1:]))
