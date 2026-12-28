"""Konu sınıflandırma deneyleri: model karşılaştırma, girdi alanı, sınıf dengesizliği."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline

from haber.degerlendirme.metrikler import Rapor, bootstrap_araligi
from haber.ozellik.vektor import vektor_kur

from .modeller import IZGARALAR, model_kur

TOHUM = 42
GIRDILER = {
    "Başlık": ["baslik"],
    "İlk paragraf": ["spot"],
    "Tam metin": ["baslik", "spot", "govde"],
}


def girdi_metni(veri: pd.DataFrame, girdi: str) -> pd.Series:
    """Seçilen alanları tek metinde birleştirir."""
    return veri[GIRDILER[girdi]].agg(" ".join, axis=1)


def bol(veri: pd.DataFrame, test_orani: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sınıf oranlarını koruyan sabit tohumlu eğitim/test ayrımı."""
    return train_test_split(
        veri, test_size=test_orani, stratify=veri["etiket"], random_state=TOHUM
    )


def ayarla(ad: str, X, y, n_jobs: int = -1) -> GridSearchCV:
    """Modelin parametresini yalnızca eğitim verisinde 5 katlı doğrulamayla seçer."""
    kat = StratifiedKFold(5, shuffle=True, random_state=TOHUM)
    return GridSearchCV(
        model_kur(ad), IZGARALAR[ad], scoring="f1_macro", cv=kat, n_jobs=n_jobs
    ).fit(X, y)


def _satir(y, tahmin, **bilgi) -> dict:
    rapor = Rapor.hesapla(y, tahmin)
    alt, ust = bootstrap_araligi(y, tahmin)
    return {**bilgi, "macro_f1": rapor.macro_f1, "micro_f1": rapor.micro_f1,
            "ga_alt": alt, "ga_ust": ust}


def model_karsilastir(egitim, test, girdi="Tam metin", vektorler=("tfidf", "bm25"), dil="tr"):
    """Her vektör ve model çiftini ayarlayıp test eder.

    Dönüş: (sonuç tablosu, {(vektör, model): test tahminleri})
    """
    satirlar, tahminler = [], {}
    y, y_test = egitim["etiket"].to_numpy(), test["etiket"].to_numpy()
    for v_ad in vektorler:
        vektor = vektor_kur(v_ad, dil=dil)
        X = vektor.fit_transform(girdi_metni(egitim, girdi))
        X_test = vektor.transform(girdi_metni(test, girdi))
        for m_ad in IZGARALAR:
            arama = ayarla(m_ad, X, y)
            tahmin = arama.predict(X_test)
            tahminler[v_ad, m_ad] = tahmin
            satirlar.append(_satir(
                y_test, tahmin, vektor=v_ad, model=m_ad,
                parametre=", ".join(f"{k}={d}" for k, d in arama.best_params_.items()),
                cv_macro_f1=arama.best_score_,
            ))
    return pd.DataFrame(satirlar), tahminler


def girdi_deneyi(egitim, test, dil="tr", girdiler=tuple(GIRDILER)):
    """Başlık, ilk paragraf ve tam metin girdilerini aynı bölünmede karşılaştırır.

    kesin_macro_f1, alan sınırı veriden bulunan test haberlerindeki skordur; sabit
    uzunlukla yapılan bölmenin sonucu etkileyip etkilemediğini gösterir.
    """
    tablolar = []
    kesin = test["kesin"].to_numpy()
    y_test = test["etiket"].to_numpy()
    for girdi in girdiler:
        tablo, tahminler = model_karsilastir(egitim, test, girdi, ("tfidf",), dil)
        tablo.insert(0, "girdi", girdi)
        tablo["kesin_macro_f1"] = [
            Rapor.hesapla(y_test[kesin], t[kesin]).macro_f1 for t in tahminler.values()
        ]
        tablolar.append(tablo)
    return pd.concat(tablolar, ignore_index=True)


def seyrelt(veri: pd.DataFrame, siniflar, oran: float, tohum: int = TOHUM) -> pd.DataFrame:
    """Verilen sınıfların örneklerini oran kadarına indirir."""
    azinlik = veri["etiket"].isin(siniflar)
    kalan = veri[azinlik].groupby("etiket").sample(frac=oran, random_state=tohum)
    return pd.concat([veri[~azinlik], kalan]).sample(frac=1, random_state=tohum)


def cogalt(veri: pd.DataFrame, tohum: int = TOHUM) -> pd.DataFrame:
    """Rastgele çoğaltma: her sınıfı en kalabalık sınıfın boyuna getirir."""
    hedef = veri["etiket"].value_counts().max()
    parcalar = [
        pd.concat([grup, grup.sample(hedef - len(grup), replace=True, random_state=tohum)])
        for _, grup in veri.groupby("etiket")
    ]
    return pd.concat(parcalar)


def dengesizlik_deneyi(egitim, test, azinlik=("Sağlık", "Teknoloji"),
                       oranlar=(1.0, 0.25, 0.1, 0.05), tekrar=5):
    """Azınlık sınıflarını seyrelterek dengesizliğin etkisini ölçer.

    Eğitim ve test aynı oranda seyreltilir, böylece Macro-F1 ile Micro-F1'in
    ayrışması görülür. Seyreltme rastgele olduğu için farklı tohumlarla tekrarlanır.
    """
    stratejiler = {
        "Naive Bayes": ("Naive Bayes", {}, False),
        "LinearSVC": ("LinearSVC", {}, False),
        "LinearSVC (sınıf ağırlıklı)": ("LinearSVC", {"class_weight": "balanced"}, False),
        "LinearSVC (çoğaltma)": ("LinearSVC", {}, True),
    }
    satirlar = []
    for oran in oranlar:
        for tohum in range(tekrar if oran < 1 else 1):
            az_egitim = seyrelt(egitim, azinlik, oran, tohum)
            az_test = seyrelt(test, azinlik, oran, tohum)
            vektor = vektor_kur("tfidf").fit(girdi_metni(az_egitim, "Tam metin"))
            X_test = vektor.transform(girdi_metni(az_test, "Tam metin"))
            for strateji, (ad, ayar, cogaltma) in stratejiler.items():
                kaynak = cogalt(az_egitim, tohum) if cogaltma else az_egitim
                X = vektor.transform(girdi_metni(kaynak, "Tam metin"))
                tahmin = model_kur(ad, **ayar).fit(X, kaynak["etiket"]).predict(X_test)
                rapor = Rapor.hesapla(az_test["etiket"], tahmin)
                az = rapor.tablo.loc[list(azinlik)]
                satirlar.append({
                    "oran": oran, "strateji": strateji, "tohum": tohum,
                    "macro_f1": rapor.macro_f1, "micro_f1": rapor.micro_f1,
                    "azinlik_recall": az["recall"].mean(), "azinlik_f1": az["f1"].mean(),
                })
    ham = pd.DataFrame(satirlar).drop(columns="tohum")
    return ham.groupby(["oran", "strateji"], sort=False).mean().reset_index()


def en_ayirt_edici(egitim, k: int = 15, dil: str = "tr") -> pd.DataFrame:
    """LinearSVC katsayılarına göre her kategoriyi en çok destekleyen k terim.

    Okunabilir olsun diye gövdeleme yapılmaz.
    """
    vektor = vektor_kur("tfidf", dil=dil, govdele=False, min_df=5)
    X = vektor.fit_transform(girdi_metni(egitim, "Tam metin"))
    model = model_kur("LinearSVC").fit(X, egitim["etiket"])
    terimler = vektor.get_feature_names_out()
    satirlar = []
    for sinif, katsayi in zip(model.classes_, model.coef_):
        for sira, i in enumerate(np.argsort(-katsayi)[:k], 1):
            satirlar.append({"kategori": sinif, "sira": sira, "terim": terimler[i],
                             "katsayi": katsayi[i]})
    return pd.DataFrame(satirlar)


def son_model(veri: pd.DataFrame, vektor: str, model: str, **ayarlar):
    """Demo için seçilen modeli bütün veriyle eğitir."""
    hat = make_pipeline(vektor_kur(vektor), model_kur(model, **ayarlar))
    return hat.fit(girdi_metni(veri, "Tam metin"), veri["etiket"])
