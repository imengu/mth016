"""Metin temizleme ve terimlere ayırma (Türkçe ve İngilizce)."""

from __future__ import annotations

import html
import re
from functools import lru_cache

import snowballstemmer

TURKCE_DURAK = frozenset(
    """acaba ama ancak artık aslında az bana bazı belki ben beni benim beri bile bir
    biraz birçok biri birkaç biz bize bizi bizim böyle bu buna bunda bundan bunlar
    bunları bunların bunu bunun burada çok çünkü da daha dahi de defa değil diğer
    diye dolayı dolayısıyla en etti ettiği fakat gibi göre hala halen hangi hatta
    hem henüz hep hepsi her herhangi herkes hiç hiçbir için ile ilgili ise işte
    itibaren kadar karşın kendi kendine kendini ki kim kimse mı mi mu mü nasıl ne
    neden nedenle nerede niye o olan olarak oldu olduğu olduğunu olmak olması olsa
    olsun olup olur on ona ondan onlar onları onların onu onun oysa öyle pek rağmen
    sadece sanki sen seni senin siz size sizi şey şu şuna şunu tarafından tüm ve
    veya ya yani yapılan yerine yine yoksa zaten nin nın nun nün in ın un ün ye ya
    yi yı yu yü na ne ni nı nu nü nda nde ndan nden dan den tan ten ta te la le si
    sı su sü dedi""".split()
)
INGILIZCE_DURAK = frozenset(
    """a about after all also an and any are as at be been before but by can could did
    do for from had has have he her his how if in into is it its just more most new
    no not of on one or other our out over s said she so some such t than that the
    their them then there these they this to up us was we were what when which who
    will with would you your""".split()
)
DURAK_KELIMELER = {"tr": TURKCE_DURAK, "en": INGILIZCE_DURAK}
_GOVDELEYICI = {
    "tr": snowballstemmer.stemmer("turkish"),
    "en": snowballstemmer.stemmer("english"),
}

_URL = re.compile(r"(?:https?://|www\.|pic\.twitter\.com/)\S*", re.IGNORECASE)
_HTML = re.compile(r"<[^>]+>")
_KONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\ufeff]")
_BOSLUK = re.compile(r"\s+")
_TERIM = re.compile(r"[^\W\d_]+", re.UNICODE)


def kucult(metin: str, dil: str = "tr") -> str:
    """Küçük harfe çevirir. Türkçede I->ı ve İ->i kuralı elle uygulanır."""
    if dil == "tr":
        metin = metin.replace("I", "ı").replace("İ", "i")
    # Python'da "İ".lower() sonucu "i" + U+0307 üretir, birleşen nokta silinir.
    return metin.lower().replace("\u0307", "")


def ham_temizle(metin: object) -> str:
    """HTML, URL, kontrol karakteri ve fazla boşluğu siler.

    Büyük harf ve noktalama korunur, çünkü clickbait özellikleri bunları kullanır.
    """
    if not isinstance(metin, str):
        return ""
    metin = _HTML.sub(" ", html.unescape(metin))
    metin = _URL.sub(" ", metin)
    # AG News satır sonlarını ters eğik çizgiyle tutuyor.
    metin = _KONTROL.sub(" ", metin.replace("\\", " "))
    return _BOSLUK.sub(" ", metin).strip()


@lru_cache(maxsize=300_000)
def _govdele(kelime: str, dil: str) -> str:
    return _GOVDELEYICI[dil].stemWord(kelime)


def terimlere_ayir(
    metin: str, dil: str = "tr", govdele: bool = True, durak_sil: bool = True
) -> list[str]:
    """Metni küçük harfli, durak kelimesiz ve gövdelenmiş terimlere böler."""
    if dil not in DURAK_KELIMELER:
        raise ValueError(f"Desteklenmeyen dil: {dil!r}. 'tr' veya 'en' olmalı.")
    # TTC4900 özel adları alt çizgiyle birleştiriyor (yüce_divan), _TERIM bunları böler.
    kelimeler = _TERIM.findall(kucult(metin, dil))
    if durak_sil:
        durak = DURAK_KELIMELER[dil]
        kelimeler = [k for k in kelimeler if len(k) > 1 and k not in durak]
    return [_govdele(k, dil) for k in kelimeler] if govdele else kelimeler
