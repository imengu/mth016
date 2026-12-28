"""Konu sınıflandırma modelleri.

Naive Bayes, Rocchio ve kNN formüllerinden sıfırdan yazılmıştır. LinearSVC'nin
eniyileme adımı için scikit-learn (liblinear) kullanılır. Hepsi seyrek matris alır
ve scikit-learn arayüzüne uyar, bu yüzden Pipeline ve GridSearchCV ile çalışır.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted


def _sinif_gostergesi(y, siniflar) -> sp.csr_matrix:
    """Sınıf x belge boyutunda 0/1 matrisi. X ile çarpımı sınıf toplamlarını verir."""
    satir = np.searchsorted(siniflar, y)
    return sp.csr_matrix((np.ones(len(y)), (satir, np.arange(len(y)))),
                         shape=(len(siniflar), len(y)))


class _SkorluModel(ClassifierMixin, BaseEstimator):
    """En yüksek skorlu sınıfı seçen modellerin tabanı."""

    def predict(self, X):
        check_is_fitted(self, "classes_")
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class NaiveBayes(_SkorluModel):
    """Çok terimli (multinomial) Naive Bayes, Lidstone yumuşatmalı.

    P(t|c) = (N_tc + alfa) / (N_c + alfa * |V|)
    skor(c, d) = ln P(c) + toplam_t w_td * ln P(t|c)
    """

    def __init__(self, alfa=0.1):
        self.alfa = alfa

    def fit(self, X, y):
        X = sp.csr_matrix(X)
        if X.nnz and X.data.min() < 0:
            raise ValueError("Naive Bayes negatif ağırlık kabul etmez.")
        y = np.asarray(y)
        self.classes_, adet = np.unique(y, return_counts=True)
        self.log_onsel_ = np.log(adet / adet.sum())
        toplam = (_sinif_gostergesi(y, self.classes_) @ X).toarray() + self.alfa
        self.log_olasilik_ = np.log(toplam) - np.log(toplam.sum(axis=1, keepdims=True))
        return self

    def decision_function(self, X):
        return X @ self.log_olasilik_.T + self.log_onsel_


class Rocchio(_SkorluModel):
    """Her sınıfı belgelerinin ağırlık merkeziyle temsil eder.

    merkez(c) = beta * ort(c içindekiler) - gama * ort(c dışındakiler)
    Belge, kosinüs benzerliği en yüksek merkeze atanır. gama = 0 iken klasik
    en yakın merkez sınıflandırıcısıdır.
    """

    def __init__(self, beta=1.0, gama=0.0):
        self.beta = beta
        self.gama = gama

    def fit(self, X, y):
        X = normalize(sp.csr_matrix(X))
        y = np.asarray(y)
        self.classes_, adet = np.unique(y, return_counts=True)
        toplam = (_sinif_gostergesi(y, self.classes_) @ X).toarray()
        ic = toplam / adet[:, None]
        dis = (toplam.sum(axis=0) - toplam) / np.maximum(len(y) - adet, 1)[:, None]
        # Negatif ağırlıklar sıfırlanır (Rocchio'nun standart uygulaması).
        self.merkezler_ = normalize(np.maximum(self.beta * ic - self.gama * dis, 0))
        return self

    def decision_function(self, X):
        return normalize(sp.csr_matrix(X)) @ self.merkezler_.T


class KNN(_SkorluModel):
    """Kosinüs benzerliğiyle ağırlıklı oylama yapan k en yakın komşu."""

    def __init__(self, k=15, parca=512):
        self.k = k
        self.parca = parca

    def fit(self, X, y):
        self.X_ = normalize(sp.csr_matrix(X))
        self.classes_, self.y_ = np.unique(np.asarray(y), return_inverse=True)
        return self

    def decision_function(self, X):
        X = normalize(sp.csr_matrix(X))
        k = min(self.k, self.X_.shape[0])
        skor = np.zeros((X.shape[0], len(self.classes_)))
        # Benzerlik matrisi belleğe sığsın diye belgeler parça parça işlenir.
        for bas in range(0, X.shape[0], self.parca):
            benzerlik = (X[bas : bas + self.parca] @ self.X_.T).toarray()
            komsu = np.argpartition(-benzerlik, k - 1, axis=1)[:, :k]
            satir = np.arange(len(benzerlik))[:, None]
            np.add.at(skor, (satir + bas, self.y_[komsu]), benzerlik[satir, komsu])
        return skor


MODELLER = {
    "Naive Bayes": lambda: NaiveBayes(),
    "Rocchio": lambda: Rocchio(),
    "kNN": lambda: KNN(),
    "LinearSVC": lambda: LinearSVC(random_state=42),
}
# Eğitim kümesinde çapraz doğrulamayla denenen değerler.
IZGARALAR = {
    "Naive Bayes": {"alfa": [0.01, 0.1, 0.5, 1.0]},
    "Rocchio": {"gama": [0.0, 0.25, 0.5]},
    "kNN": {"k": [5, 15, 25, 45]},
    "LinearSVC": {"C": [0.1, 0.5, 1.0, 5.0]},
}


def model_kur(ad: str, **ayarlar):
    """Adı verilen modeli kurar."""
    if ad not in MODELLER:
        raise ValueError(f"Bilinmeyen model: {ad!r}. Seçenekler: {list(MODELLER)}")
    return MODELLER[ad]().set_params(**ayarlar)
