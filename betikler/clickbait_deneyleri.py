"""Clickbait deneylerini çalıştırır: python -m betikler.clickbait_deneyleri"""

from __future__ import annotations

import joblib

from haber.clickbait import deneyler
from haber.clickbait.model import ClickbaitTespiti, uslup_modeli, uyum_modeli, uyumsuz_ciftler
from haber.degerlendirme import grafikler
from haber.konu.deneyler import bol
from haber.veri import yukleme

from .konu_deneyleri import MODEL, SONUC, yaz


def main() -> None:
    SONUC.mkdir(exist_ok=True)
    MODEL.mkdir(exist_ok=True)
    basliklar, haberler = yukleme.clickbait_tr(), yukleme.ttc4900()

    tablo = deneyler.baslik_deneyi(basliklar)
    yaz(tablo, "clickbait_baslik")
    grafikler.gruplu_cubuk(
        tablo.pivot(index="model", columns="bolme", values="macro_f1")
        .loc[tablo["model"].unique(), ["Rastgele", "Kaynak dışı"]],
        "Clickbait Macro-F1: rastgele ve kaynak dışı test", SONUC / "clickbait_baslik.png")

    onem = deneyler.ozellik_onemi(basliklar)
    yaz(onem, "clickbait_ozellikler")
    grafikler.yatay_cubuk(onem["ozellik"], onem["dusus"], "Üslup özelliklerinin önemi",
                          SONUC / "clickbait_ozellikler.png", "Karıştırılınca Macro-F1 düşüşü")

    yaz(deneyler.uyum_deneyi(*bol(haberler)), "clickbait_uyum")

    ciftler = uyumsuz_ciftler(haberler)
    tespit = ClickbaitTespiti(
        uslup_modeli("Random Forest").fit(basliklar["baslik"], basliklar["etiket"]),
        uyum_modeli("Random Forest").fit(ciftler, ciftler["uyumsuz"]),
    )
    joblib.dump(tespit, MODEL / "clickbait.joblib", compress=3)


if __name__ == "__main__":
    main()
