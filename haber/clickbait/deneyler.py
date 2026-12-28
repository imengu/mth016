"""Clickbait deneyleri: rastgele bölme, görülmemiş kaynak ve başlık-gövde uyumu."""

from __future__ import annotations

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from haber.degerlendirme.metrikler import Rapor, bootstrap_araligi

from .model import AGACLAR, TOHUM, kelime_modeli, uslup_modeli, uyum_modeli, uyumsuz_ciftler


def _olc(hat, X, y, X_test, y_test, **bilgi) -> dict:
    tahmin = hat.fit(X, y).predict(X_test)
    rapor = Rapor.hesapla(y_test, tahmin)
    alt, ust = bootstrap_araligi(y_test, tahmin)
    pozitif = rapor.tablo.loc[1]
    return {**bilgi, "macro_f1": rapor.macro_f1, "ga_alt": alt, "ga_ust": ust,
            "micro_f1": rapor.micro_f1, "precision": pozitif["precision"],
            "recall": pozitif["recall"], "f1": pozitif["f1"]}


def bolmeler(veri: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Rastgele bölme ve kaynak dışı bölme.

    ClickbaitTR'de etiket haber kaynağına bağlı. Rastgele bölmede model kaynağın
    yazım alışkanlığını ezberleyebilir. Kaynak dışı bölmede test edilen iki kaynak
    eğitimde hiç görülmez, bu yüzden gerçek genelleme başarısına daha yakındır.
    """
    rastgele = train_test_split(veri, test_size=0.2, stratify=veri["kaynak"], random_state=TOHUM)
    egitimde = veri["kaynak"].isin(["limon", "evrensel"])
    return {"Rastgele": tuple(rastgele), "Kaynak dışı": (veri[egitimde], veri[~egitimde])}


def baslik_deneyi(veri: pd.DataFrame) -> pd.DataFrame:
    """Üslup modellerini kelime tabanlı modelle iki bölmede karşılaştırır."""
    satirlar = []
    for bolme, (egitim, test) in bolmeler(veri).items():
        modeller = {f"{ad} (üslup)": uslup_modeli(ad) for ad in AGACLAR}
        modeller["LinearSVC (kelimeler)"] = kelime_modeli()
        for ad, model in modeller.items():
            satirlar.append(_olc(model, egitim["baslik"], egitim["etiket"],
                                 test["baslik"], test["etiket"], bolme=bolme, model=ad))
    return pd.DataFrame(satirlar)


def ozellik_onemi(veri: pd.DataFrame) -> pd.DataFrame:
    """Her üslup özelliği karıştırılınca Macro-F1'in ne kadar düştüğü."""
    egitim, test = bolmeler(veri)["Rastgele"]
    hat = uslup_modeli("Random Forest").fit(egitim["baslik"], egitim["etiket"])
    onem = permutation_importance(
        hat[-1], hat[0].transform(test["baslik"]), test["etiket"],
        scoring="f1_macro", n_repeats=5, random_state=TOHUM,
    )
    return pd.DataFrame({"ozellik": hat[0].get_feature_names_out(),
                         "dusus": onem.importances_mean}).sort_values("dusus", ascending=False)


def uyum_deneyi(egitim: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Uyum modellerini ölçer. Çiftler bölmeden sonra üretilir, haber iki tarafa düşmez."""
    a, b = uyumsuz_ciftler(egitim), uyumsuz_ciftler(test)
    return pd.DataFrame([
        _olc(uyum_modeli(ad), a, a["uyumsuz"], b, b["uyumsuz"], model=ad) for ad in AGACLAR
    ])
