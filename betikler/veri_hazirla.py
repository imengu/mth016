"""Verileri indirir ve özet tablosunu yazar: python -m betikler.veri_hazirla"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from haber.veri import yukleme

SONUC = Path(__file__).resolve().parents[1] / "sonuclar"


def ozet() -> pd.DataFrame:
    ttc, ag, cb = yukleme.ttc4900(), yukleme.ag_news("train"), yukleme.clickbait_tr()
    satirlar = [("TTC4900", k, n) for k, n in ttc["etiket"].value_counts().items()]
    satirlar += [("AG News (eğitim)", k, n) for k, n in ag["etiket"].value_counts().items()]
    satirlar += [("ClickbaitTR", k, n) for k, n in cb["kaynak"].value_counts().items()]
    print(f"TTC4900'de alan sınırı veriden bulunan haber oranı: {ttc['kesin'].mean():.1%}")
    return pd.DataFrame(satirlar, columns=["veri", "sinif", "adet"])


if __name__ == "__main__":
    yukleme.indir()
    SONUC.mkdir(exist_ok=True)
    tablo = ozet()
    tablo.to_csv(SONUC / "veri_ozeti.csv", index=False)
    print(tablo.to_string(index=False))
