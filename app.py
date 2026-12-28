"""Demo arayüzü: streamlit run app.py"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from haber.clickbait.model import ClickbaitTespiti, Sonuc
from haber.veri.alanlar import paragraflari_ayir

MODEL = Path(__file__).resolve().parent / "modeller"
SONUC = Path(__file__).resolve().parent / "sonuclar"
ORNEKLER = {
    "Kendi metnim": ("", ""),
    "Ekonomi haberi": (
        "Merkez Bankası politika faizini sabit tuttu",
        "Merkez Bankası Para Politikası Kurulu, politika faizini değiştirmeme kararı aldı.\n"
        "Kurul açıklamasında enflasyon görünümü ve kredi büyümesinin yakından izlendiği "
        "belirtildi. Kararın ardından döviz kurunda sınırlı bir hareket görüldü.",
    ),
    "Tıklama tuzağı": (
        "ŞOK! Ünlü futbolcu bakın ne yaptı... Görenler inanamadı!",
        "Takım, hafta sonu oynanacak maç için hazırlıklarını sürdürdü.\n"
        "Teknik direktör yönetimindeki antrenman bir buçuk saat sürdü. Oyuncular ısınma "
        "hareketlerinin ardından taktik çalışması yaptı.",
    ),
    "Başlığı içeriğe uymayan haber": (
        "Kanser tedavisinde yeni ilaç onay aldı",
        "Grip mevsimi başlarken uzmanlar el yıkamanın önemini hatırlattı.\n"
        "Kapalı alanların sık havalandırılması ve bol sıvı tüketilmesi öneriliyor.",
    ),
}


@st.cache_resource
def modeller():
    """Eğitilmiş modelleri bir kez yükler."""
    return joblib.load(MODEL / "konu.joblib"), joblib.load(MODEL / "clickbait.joblib")


def konu_goster(model, metin: str) -> None:
    skor = pd.Series(model.decision_function([metin])[0], index=model.classes_)
    st.metric("Konu", skor.idxmax())
    st.caption("Kategori skorları (LinearSVC uzaklığı, yüksek olan kazanır)")
    st.bar_chart(skor.sort_values(ascending=False), horizontal=True, height=230)


def clickbait_goster(sonuc: Sonuc) -> None:
    st.metric("Clickbait skoru", f"%{sonuc.skor * 100:.0f}")
    st.markdown("**Tıklama tuzağı olabilir**" if sonuc.clickbait else "**Normal başlık**")
    st.progress(sonuc.uslup_olasiligi, f"Başlık üslubu: %{sonuc.uslup_olasiligi * 100:.0f}")
    if sonuc.uyumsuzluk_olasiligi is None:
        st.info("Haber metni girilirse başlık-gövde uyumu da ölçülür.")
    else:
        st.progress(sonuc.uyumsuzluk_olasiligi,
                    f"Başlık-gövde uyumsuzluğu: %{sonuc.uyumsuzluk_olasiligi * 100:.0f}")
        st.caption(f"Başlık-gövde kosinüs benzerliği: {sonuc.kosinus:.2f}")
    with st.expander("Üslup özellikleri"):
        st.dataframe(pd.Series(sonuc.uslup, name="değer").round(3))


def tahmin_sayfasi(konu, tespit: ClickbaitTespiti) -> None:
    baslik_ornek, metin_ornek = ORNEKLER[st.selectbox("Örnek seç", list(ORNEKLER))]
    baslik = st.text_input("Haber başlığı", baslik_ornek)
    metin = st.text_area("Haber metni", metin_ornek, height=180,
                         help="İlk paragraf spot kabul edilir.")
    if not baslik.strip():
        st.info("Başlamak için bir başlık yazın.")
        return
    sol, sag = st.columns(2)
    with sol:
        konu_goster(konu, paragraflari_ayir(baslik, metin).tam_metin)
    with sag:
        clickbait_goster(tespit.incele(baslik, metin))
    st.caption("Skor üslup ve sözcük uyumuna dayanır. Haberin doğruluğunu denetlemez.")


def sonuc_sayfasi() -> None:
    for ad, aciklama in [
        ("konu_modeller", "Model ve vektör karşılaştırması"),
        ("girdi_ttc4900", "Başlık, ilk paragraf ve tam metin"),
        ("dengesizlik", "Sınıf dengesizliği"),
        ("clickbait_baslik", "Clickbait modelleri"),
    ]:
        st.subheader(aciklama)
        st.image(str(SONUC / f"{ad}.png"))
        with st.expander("Tablo"):
            st.dataframe(pd.read_csv(SONUC / f"{ad}.csv"), hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Haber Analizi", layout="wide")
    st.title("Haber konu sınıflandırma ve clickbait tespiti")
    try:
        konu, tespit = modeller()
    except FileNotFoundError:
        st.error("Eğitilmiş model yok. README'deki kurulum adımlarını çalıştırın.")
        st.stop()
    tahmin, sonuclar = st.tabs(["Haberi incele", "Deney sonuçları"])
    with tahmin:
        tahmin_sayfasi(konu, tespit)
    with sonuclar:
        sonuc_sayfasi()


main()
