"""Clickbait özellikleri, uyum çiftleri ve ölçüt testleri."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_recall_fscore_support

from haber.clickbait.deneyler import bolmeler
from haber.clickbait.model import (
    ClickbaitTespiti, Sonuc, agac_modeli, uslup_modeli, uyum_modeli, uyumsuz_ciftler)
from haber.clickbait.ozellikler import USLUP_ADLARI, UyumOzellikleri, uslup_ozellikleri
from haber.degerlendirme.metrikler import Rapor, bootstrap_araligi


def _ozellik(baslik):
    return dict(zip(USLUP_ADLARI, uslup_ozellikleri(baslik), strict=True))


def test_uslup_ozellikleri():
    o = _ozellik("ŞOK karar! Peki neden?..")
    assert o["unlem_yogunlugu"] == o["soru_yogunlugu"] == 0.25
    assert o["tamami_buyuk_kelime"] == 0.25
    assert o["abarti_kalibi"] == o["soru_sozcugu"] == 1
    assert _ozellik("Son durum: 3 il...")["uc_nokta"] == 1


def test_bos_baslik_sifira_bolmez():
    assert np.isfinite(uslup_ozellikleri("")).all()


@pytest.fixture
def haberler():
    konular = ["banka kredi", "maç gol", "ilaç tedavi", "film sinema"]
    return pd.DataFrame([
        {"baslik": f"{k} ad{i}{k[0]}x", "spot": f"{k} ad{i}{k[0]}x açıklandı",
         "govde": f"ayrıntı ad{i}{k[0]}x haberi", "etiket": k}
        for k in konular for i in range(12)
    ])


def test_uyum_ozellikleri_sirali(haberler):
    ayni = haberler.iloc[[0]]
    farkli = ayni.assign(spot=haberler["spot"].iloc[20], govde=haberler["govde"].iloc[20])
    m = UyumOzellikleri().fit(haberler).transform(pd.concat([ayni, farkli]))
    assert (m[0] > m[1]).all()
    assert m.min() >= 0 and m.max() <= 1 + 1e-9


def test_uyumsuz_ciftler(haberler):
    ciftler = uyumsuz_ciftler(haberler)
    assert ciftler["uyumsuz"].value_counts().to_dict() == {0: 48, 1: 48}
    asil = haberler.set_index("baslik")["govde"]
    kotu = ciftler[ciftler["uyumsuz"] == 1]
    # Hiçbir başlık kendi gövdesiyle uyumsuz diye etiketlenmez.
    assert (kotu["govde"].to_numpy() != asil[kotu["baslik"]].to_numpy()).all()


def test_kaynak_disi_bolme():
    veri = pd.DataFrame({"baslik": "x", "etiket": [1, 1, 0, 0] * 10,
                         "kaynak": ["limon", "spoiler", "evrensel", "diken"] * 10})
    egitim, test = bolmeler(veri)["Kaynak dışı"]
    assert set(egitim["kaynak"]) == {"limon", "evrensel"}
    assert set(test["kaynak"]) == {"spoiler", "diken"}


def test_tespit_uctan_uca(haberler):
    basliklar = ["ŞOK! Bakın ne oldu...", "Meclis bütçeyi kabul etti"] * 40
    ciftler = uyumsuz_ciftler(haberler)
    tespit = ClickbaitTespiti(
        uslup_modeli("Random Forest").fit(basliklar, [1, 0] * 40),
        uyum_modeli("Random Forest").fit(ciftler, ciftler["uyumsuz"]))
    assert tespit.incele("FLAŞ! Bakın kim geldi...").clickbait
    sakin = tespit.incele("Meclis yasayı kabul etti")
    assert not sakin.clickbait and sakin.uyumsuzluk_olasiligi is None
    with pytest.raises(ValueError, match="Başlık"):
        tespit.incele("  ")


def test_skor_iki_sinyalin_buyugu():
    assert Sonuc(0.2, 0.9, 0.0, {}).clickbait
    assert Sonuc(0.2, None, None, {}).skor == 0.2


def test_bilinmeyen_agac():
    with pytest.raises(ValueError):
        agac_modeli("XGBoost")


def test_olcutler_sklearn_ile_ayni():
    rng = np.random.default_rng(1)
    y, t = rng.choice(list("abc"), 300), rng.choice(list("abc"), 300)
    rapor = Rapor.hesapla(y, t)
    p, r, f, d = precision_recall_fscore_support(y, t, average=None)
    np.testing.assert_allclose(rapor.tablo.to_numpy().T, [p, r, f, d])
    assert rapor.macro_f1 == pytest.approx(f.mean())
    assert rapor.micro_f1 == pytest.approx(np.mean(y == t))
    alt, ust = bootstrap_araligi(y, t)
    assert alt < rapor.macro_f1 < ust


def test_hic_tahmin_edilmeyen_sinif():
    rapor = Rapor.hesapla(["a", "a", "b"], ["a", "a", "a"])
    assert rapor.tablo.loc["b", "f1"] == 0
    with pytest.raises(ValueError):
        Rapor.hesapla([], [])
