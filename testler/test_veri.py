"""Temizleme, alan ayırma ve vektör testleri."""

import numpy as np
import pytest

from haber.ozellik.vektor import Bm25Vektor, TfidfVektor, vektor_kur
from haber.veri.alanlar import YEDEK_BASLIK, duz_metni_ayir, paragraflari_ayir
from haber.veri.temizleme import ham_temizle, kucult, terimlere_ayir
from haber.veri.yukleme import tweet_basligi


def test_turkce_kucuk_harf():
    assert kucult("IŞIK İZMİR") == "ışık izmir"
    assert kucult("TITLE", "en") == "title"


def test_ham_temizle_uslubu_korur():
    ham = "<b>ŞOK!</b> Neden?  http://t.co/abc\x93 &amp; son"
    assert ham_temizle(ham) == "ŞOK! Neden? & son"
    assert ham_temizle(None) == ""


def test_terimler_durak_ve_alt_cizgi():
    assert terimlere_ayir("yüce_divan ve bir karar 2012", govdele=False) == [
        "yüce", "divan", "karar"]


def test_terimler_bilinmeyen_dil():
    with pytest.raises(ValueError, match="Desteklenmeyen dil"):
        terimlere_ayir("metin", "xx")


def test_duz_metin_tekrardan_ayrilir():
    spot = "bir iki üç dört beş altı"
    haber = duz_metni_ayir(f"kısa haber başlığı {spot} {spot} yedi sekiz")
    assert (haber.baslik, haber.spot, haber.kesin) == ("kısa haber başlığı", spot, True)
    assert haber.govde == f"{spot} yedi sekiz"


def test_duz_metin_yedek_bolme():
    kelimeler = [f"k{i}" for i in range(100)]
    haber = duz_metni_ayir(" ".join(kelimeler))
    assert not haber.kesin
    assert haber.baslik.split() == kelimeler[:YEDEK_BASLIK]
    assert haber.tam_metin.split() == kelimeler


def test_paragraflar():
    haber = paragraflari_ayir("Başlık", "İlk paragraf.\n\nİkinci.\nÜçüncü.")
    assert (haber.spot, haber.govde) == ("İlk paragraf.", "İkinci. Üçüncü.")


@pytest.mark.parametrize("tweet, beklenen", [
    ("Damada büyük şok! https://t.co/a https://t.co/b", "Damada büyük şok!"),
    ("Karar açıklandı bugün http://www.diken.com.tr/x/ …", "Karar açıklandı bugün"),
    ("Kim oldu? | #MedyaTava https://t.co/a", "Kim oldu?"),
    ("Gelin ile düğünde çalan DJ… https://t.co/a", "Gelin ile düğünde çalan DJ..."),
    ("HRW: Çin, izliyor onları HRW: Çin, izliyor onları - Diken", "HRW: Çin, izliyor onları"),
    (float("nan"), ""),
])
def test_tweet_kaynak_izi_silinir(tweet, beklenen):
    assert tweet_basligi(tweet) == beklenen


BELGELER = ["elma armut elma", "armut kiraz", "kiraz üzüm kiraz kiraz"]


def test_tfidf_formulu():
    v = TfidfVektor(ngram=(1, 1), min_df=1, govdele=False).fit(BELGELER)
    ad = list(v.get_feature_names_out())
    satir = v.transform(BELGELER[:1]).toarray()[0]
    elma, armut = (1 + np.log(2)) * np.log(3), np.log(3 / 2)
    norm = np.hypot(elma, armut)
    assert satir[ad.index("elma")] == pytest.approx(elma / norm)
    assert satir[ad.index("armut")] == pytest.approx(armut / norm)


def test_bm25_formulu():
    v = Bm25Vektor(ngram=(1, 1), min_df=1, govdele=False, l2=False).fit(BELGELER)
    ad = list(v.get_feature_names_out())
    skor = v.transform(BELGELER)[2, ad.index("kiraz")]
    idf = np.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    beklenen = idf * 3 * 2.2 / (3 + 1.2 * (0.25 + 0.75 * 4 / 3))
    assert skor == pytest.approx(beklenen)


def test_gorulmemis_kelime_ve_bilinmeyen_vektor():
    v = TfidfVektor(ngram=(1, 1), min_df=1).fit(BELGELER)
    assert v.transform(["bambaşka"]).nnz == 0
    with pytest.raises(ValueError):
        vektor_kur("word2vec")
