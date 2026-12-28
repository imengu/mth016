"""Web sitesinin modelden bağımsız parçaları."""

import pytest

from haber.veri.yukleme import TTC_KATEGORILER
from web import ornekler
from web.app import deney_sonuclari, karar, parcala


@pytest.mark.parametrize("skor, beklenen", [
    (0.0, "normal"), (0.49, "normal"), (0.5, "kararsiz"), (0.79, "kararsiz"), (0.8, "tuzak"),
])
def test_karar_araliklari(skor, beklenen):
    assert karar(skor) == beklenen


@pytest.mark.parametrize("baslik", [
    "ŞOK! Bakın ne oldu...", "İhracat yüzde 6 arttı", "!?", "Bu mu? İŞTE o an",
])
def test_parcalar_basligi_eksiksiz_verir(baslik):
    assert "".join(p["t"] for p in parcala(baslik)) == baslik


def test_isaretler_bulunur():
    isaretli = [p["t"] for p in parcala("ŞOK! Bakın neden gitti...") if p["i"]]
    assert isaretli == ["ŞOK", "!", "Bakın", "neden", "..."]


def test_ornekler_dengeli_ve_tekrarsiz():
    tablo = ornekler.tablo()
    assert set(tablo["kategori"]) == set(TTC_KATEGORILER.values())
    assert set(tablo.groupby(["kategori", "tur"]).size()) == {4, 6}
    assert tablo["baslik"].is_unique


def test_deney_sonuclari_grafik_bicimi():
    for grafik in deney_sonuclari().values():
        for satir in grafik["satirlar"]:
            assert len(satir["degerler"]) == len(grafik["seriler"])
            assert all(0 <= d <= 1 for d in satir["degerler"])
