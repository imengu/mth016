"""Konu deneylerini çalıştırır: python -m betikler.konu_deneyleri"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from haber.degerlendirme import grafikler
from haber.degerlendirme.metrikler import Rapor
from haber.konu import deneyler
from haber.veri import yukleme

KOK = Path(__file__).resolve().parents[1]
SONUC, MODEL = KOK / "sonuclar", KOK / "modeller"


def yaz(tablo: pd.DataFrame, ad: str, index: bool = False) -> None:
    tablo.to_csv(SONUC / f"{ad}.csv", index=index, float_format="%.4f")
    print(f"\n== {ad}\n{tablo.round(3).to_string(index=index)}", flush=True)


def main() -> None:
    SONUC.mkdir(exist_ok=True)
    MODEL.mkdir(exist_ok=True)
    veri = yukleme.ttc4900()
    egitim, test = deneyler.bol(veri)

    # 1. Dört model ve iki vektör, tam metin
    tablo, tahminler = deneyler.model_karsilastir(egitim, test)
    yaz(tablo, "konu_modeller")
    grafikler.gruplu_cubuk(
        tablo.pivot(index="model", columns="vektor", values="macro_f1")
        .loc[list(deneyler.IZGARALAR), ["tfidf", "bm25"]]
        .rename(columns={"tfidf": "TF-IDF", "bm25": "BM25"}),
        "Modellerin Macro-F1 skoru (TTC4900, tam metin)", SONUC / "konu_modeller.png")

    # En iyi çift çapraz doğrulama skoruyla seçilir, test skoru seçimde kullanılmaz.
    en_iyi = tablo.loc[tablo["cv_macro_f1"].idxmax()]
    rapor = Rapor.hesapla(test["etiket"], tahminler[en_iyi["vektor"], en_iyi["model"]])
    yaz(rapor.tablo.rename_axis("kategori"), "konu_siniflar", index=True)
    rapor.matris.to_csv(SONUC / "konu_karisiklik.csv")
    grafikler.matris_grafigi(rapor.matris, f"Karışıklık matrisi ({en_iyi['model']})",
                             SONUC / "konu_karisiklik.png")

    # 2. Başlık / ilk paragraf / tam metin
    girdi = deneyler.girdi_deneyi(egitim, test)
    yaz(girdi, "girdi_ttc4900")
    grafikler.gruplu_cubuk(
        girdi.pivot(index="model", columns="girdi", values="macro_f1")
        .loc[list(deneyler.IZGARALAR), list(deneyler.GIRDILER)],
        "Girdi alanına göre Macro-F1 (TTC4900)", SONUC / "girdi_ttc4900.png")
    ag_egitim, ag_test = yukleme.ag_news("train", orneklem=20_000), yukleme.ag_news("test")
    yaz(deneyler.girdi_deneyi(ag_egitim, ag_test, dil="en"), "girdi_agnews")

    # 3. Sınıf dengesizliği
    denge = deneyler.dengesizlik_deneyi(egitim, test)
    yaz(denge, "dengesizlik")
    grafikler.dengesizlik_grafigi(denge, SONUC / "dengesizlik.png")

    # 4. Ayırt edici terimler ve demo modeli
    yaz(deneyler.en_ayirt_edici(egitim), "ayirt_edici_terimler")
    ad, deger = en_iyi["parametre"].split("=")
    deger = int(deger) if ad == "k" else float(deger)
    model = deneyler.son_model(veri, en_iyi["vektor"], en_iyi["model"], **{ad: deger})
    joblib.dump(model, MODEL / "konu.joblib", compress=3)


if __name__ == "__main__":
    main()
