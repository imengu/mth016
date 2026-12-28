"""Demo için gereken veriyi ve modelleri hazırlar: python -m betikler.modelleri_hazirla

Deneyleri baştan çalıştırmaz. Konu modelinin ayarlarını sonuclar/konu_modeller.csv
dosyasından alır, yani deneylerde çapraz doğrulamayla seçilen modelin aynısını eğitir.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from haber.clickbait.model import ClickbaitTespiti, uslup_modeli, uyum_modeli, uyumsuz_ciftler
from haber.konu import deneyler
from haber.veri import yukleme

from .konu_deneyleri import MODEL, SONUC


def konu_modeli():
    tablo = pd.read_csv(SONUC / "konu_modeller.csv")
    en_iyi = tablo.loc[tablo["cv_macro_f1"].idxmax()]
    ad, deger = en_iyi["parametre"].split("=")
    deger = int(deger) if ad == "k" else float(deger)
    return deneyler.son_model(yukleme.ttc4900(), en_iyi["vektor"], en_iyi["model"], **{ad: deger})


def clickbait_modeli() -> ClickbaitTespiti:
    basliklar, ciftler = yukleme.clickbait_tr(), uyumsuz_ciftler(yukleme.ttc4900())
    return ClickbaitTespiti(
        uslup_modeli("Random Forest").fit(basliklar["baslik"], basliklar["etiket"]),
        uyum_modeli("Random Forest").fit(ciftler, ciftler["uyumsuz"]),
    )


def kaydet(model, hedef: Path) -> None:
    """Yarım kalan yazma bozuk model bırakmasın diye önce geçici dosyaya yazar."""
    gecici = hedef.with_suffix(".yaziliyor")
    joblib.dump(model, gecici, compress=3)
    gecici.replace(hedef)


def main() -> None:
    eksik = [(ad, egit) for ad, egit in (("konu", konu_modeli), ("clickbait", clickbait_modeli))
             if not (MODEL / f"{ad}.joblib").exists()]
    if not eksik:
        print("Modeller hazır.")
        return
    print("Veriler kontrol ediliyor (ilk çalıştırmada yaklaşık 48 MB iner)", flush=True)
    yukleme.indir()
    MODEL.mkdir(exist_ok=True)
    for ad, egit in eksik:
        print(f"{ad} modeli eğitiliyor", flush=True)
        kaydet(egit(), MODEL / f"{ad}.joblib")


if __name__ == "__main__":
    main()
