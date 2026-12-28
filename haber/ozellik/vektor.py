"""TF-IDF ve BM25 vektörleştiricileri.

Ağırlıklar formüllerden doğrudan hesaplanır, scikit-learn yalnızca terim sayımı ve
fit/transform arayüzü için kullanılır.

TF-IDF (ltc):  w = (1 + ln tf) * ln(N / df),  ardından L2 normu
BM25:          w = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / ort|d|))
               idf = ln(1 + (N - df + 0.5) / (df + 0.5))
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from haber.veri.temizleme import terimlere_ayir


class _SayimTabanli(TransformerMixin, BaseEstimator):
    """Terim sayımı, df ve idf hesabını paylaşan taban sınıf."""

    def __init__(self, dil="tr", ngram=(1, 2), min_df=2, max_ozellik=100_000, govdele=True):
        self.dil = dil
        self.ngram = ngram
        self.min_df = min_df
        self.max_ozellik = max_ozellik
        self.govdele = govdele

    def _terimler(self, metin: str) -> list[str]:
        return terimlere_ayir(metin, self.dil, govdele=self.govdele)

    def fit(self, X, y=None):
        self.sayac_ = CountVectorizer(
            analyzer="word", tokenizer=self._terimler, token_pattern=None, lowercase=False,
            ngram_range=tuple(self.ngram), min_df=self.min_df, max_features=self.max_ozellik,
        )
        sayim = self.sayac_.fit_transform(X)
        self.belge_sayisi_ = sayim.shape[0]
        self.df_ = np.bincount(sayim.indices, minlength=sayim.shape[1])
        self.ort_uzunluk_ = float(sayim.sum() / sayim.shape[0])
        self.idf_ = self._idf()
        return self

    def transform(self, X) -> sp.csr_matrix:
        sayim = self.sayac_.transform(X).astype(np.float64).tocsr()
        return self._agirlikla(sayim)

    def get_feature_names_out(self, input_features=None):
        return self.sayac_.get_feature_names_out()

    def _idf(self) -> np.ndarray:
        raise NotImplementedError

    def _agirlikla(self, sayim: sp.csr_matrix) -> sp.csr_matrix:
        raise NotImplementedError


class TfidfVektor(_SayimTabanli):
    """Logaritmik tf, idf ve kosinüs normu (ltc)."""

    def _idf(self):
        return np.log(self.belge_sayisi_ / self.df_)

    def _agirlikla(self, sayim):
        sayim.data = (1.0 + np.log(sayim.data)) * self.idf_[sayim.indices]
        return normalize(sayim, copy=False)


class Bm25Vektor(_SayimTabanli):
    """Okapi BM25 terim ağırlıkları. k1 tf doygunluğunu, b uzunluk cezasını ayarlar."""

    def __init__(self, dil="tr", ngram=(1, 2), min_df=2, max_ozellik=100_000, govdele=True,
                 k1=1.2, b=0.75, l2=True):
        super().__init__(dil, ngram, min_df, max_ozellik, govdele)
        self.k1 = k1
        self.b = b
        self.l2 = l2

    def _idf(self):
        return np.log1p((self.belge_sayisi_ - self.df_ + 0.5) / (self.df_ + 0.5))

    def _agirlikla(self, sayim):
        uzunluk = np.asarray(sayim.sum(axis=1)).ravel()
        ceza = self.k1 * (1 - self.b + self.b * uzunluk / self.ort_uzunluk_)
        ceza = np.repeat(ceza, np.diff(sayim.indptr))
        sayim.data = self.idf_[sayim.indices] * sayim.data * (self.k1 + 1) / (sayim.data + ceza)
        return normalize(sayim, copy=False) if self.l2 else sayim


VEKTORLER = {"tfidf": TfidfVektor, "bm25": Bm25Vektor}


def vektor_kur(ad: str, **ayarlar) -> _SayimTabanli:
    """Adı verilen vektörleştiriciyi kurar ('tfidf' veya 'bm25')."""
    if ad not in VEKTORLER:
        raise ValueError(f"Bilinmeyen vektör: {ad!r}. Seçenekler: {sorted(VEKTORLER)}")
    return VEKTORLER[ad](**ayarlar)
