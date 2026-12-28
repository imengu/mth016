"""Konu modelleri ve deney yardımcılarının testleri."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier

from haber.konu import deneyler
from haber.konu.modeller import KNN, MODELLER, NaiveBayes, Rocchio, model_kur


@pytest.fixture
def ornek():
    """Üç sınıflı rastgele sayım verisi."""
    rng = np.random.default_rng(0)
    y = np.repeat(["a", "b", "c"], 40)
    oran = np.full((3, 12), 0.3)
    for i in range(3):
        oran[i, i * 4 : i * 4 + 4] = 2.0
    X = rng.poisson(oran[np.repeat(range(3), 40)]).astype(float)
    X[X.sum(axis=1) == 0, 0] = 1
    return sp.csr_matrix(X), y


def test_naive_bayes_sklearn_ile_ayni(ornek):
    X, y = ornek
    bizim, referans = NaiveBayes(alfa=0.5).fit(X, y), MultinomialNB(alpha=0.5).fit(X, y)
    np.testing.assert_allclose(bizim.log_olasilik_, referans.feature_log_prob_)
    np.testing.assert_allclose(bizim.decision_function(X), referans.predict_joint_log_proba(X))


def test_naive_bayes_negatif_agirlik():
    with pytest.raises(ValueError, match="negatif"):
        NaiveBayes().fit(sp.csr_matrix([[-1.0], [1.0]]), ["a", "b"])


def test_knn_sklearn_ile_ayni(ornek):
    X, y = ornek
    referans = KNeighborsClassifier(
        1, metric="cosine", algorithm="brute").fit(X[::2], y[::2])
    np.testing.assert_array_equal(
        KNN(k=1, parca=7).fit(X[::2], y[::2]).predict(X[1::2]), referans.predict(X[1::2]))


def test_knn_k_veriden_buyuk():
    model = KNN(k=50).fit(sp.eye(3).tocsr(), ["a", "b", "c"])
    assert list(model.predict(sp.eye(3).tocsr())) == ["a", "b", "c"]


def test_rocchio_merkezi():
    X = sp.csr_matrix([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    model = Rocchio().fit(X, ["a", "b", "b"])
    np.testing.assert_allclose(model.merkezler_, [[1, 0], [0, 1]])
    assert list(model.predict(sp.csr_matrix([[3.0, 1.0]]))) == ["a"]


def test_rocchio_gama_negatifi_kirpar(ornek):
    assert Rocchio(gama=0.5).fit(*ornek).merkezler_.min() >= 0


@pytest.mark.parametrize("ad", MODELLER)
def test_butun_modeller_ogrenir(ad, ornek):
    X, y = ornek
    assert np.mean(model_kur(ad).fit(X, y).predict(X) == y) > 0.9


def test_bilinmeyen_model():
    with pytest.raises(ValueError, match="Bilinmeyen model"):
        model_kur("BERT")


@pytest.fixture
def haberler():
    return pd.DataFrame({
        "baslik": [f"b{i}" for i in range(60)], "spot": "s", "govde": "g",
        "etiket": np.repeat(["Spor", "Sağlık", "Dünya"], 20), "kesin": True,
    })


def test_girdi_alanlari(haberler):
    assert deneyler.girdi_metni(haberler, "Başlık").iloc[0] == "b0"
    assert deneyler.girdi_metni(haberler, "İlk paragraf").iloc[0] == "s"
    assert deneyler.girdi_metni(haberler, "Tam metin").iloc[0] == "b0 s g"


def test_bolme_katmanli_ve_ayrik(haberler):
    egitim, test = deneyler.bol(haberler)
    assert set(test["etiket"].value_counts()) == {4}
    assert not set(egitim["baslik"]) & set(test["baslik"])


def test_seyrelt_ve_cogalt(haberler):
    az = deneyler.seyrelt(haberler, ["Sağlık"], 0.25)
    assert az["etiket"].value_counts().to_dict() == {"Spor": 20, "Dünya": 20, "Sağlık": 5}
    cok = deneyler.cogalt(az)
    assert set(cok["etiket"].value_counts()) == {20}
    assert set(cok["baslik"]) == set(az["baslik"])
