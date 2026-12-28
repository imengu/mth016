"""Projeyi tek komutla çalıştırır: python main.py

Eksikse verileri indirir ve modelleri eğitir, sonra web sitesini açar.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import webbrowser

EN_DUSUK = (3, 11)


def bos_kapi(ilk: int) -> int:
    """İstenen kapı doluysa sonraki boş kapıyı bulur."""
    for kapi in range(ilk, ilk + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", kapi)) != 0:
                return kapi
    raise SystemExit(f"{ilk}-{ilk + 49} arasında boş kapı bulunamadı. --kapi ile başka bir sayı verin.")


def main() -> None:
    if sys.version_info < EN_DUSUK:
        raise SystemExit("Python 3.11 veya üstü gerekir. Kurulu sürüm: " + sys.version.split()[0])
    # Eski Windows konsolları Türkçe karakterde hata vermesin.
    for akis in (sys.stdout, sys.stderr):
        akis.reconfigure(errors="replace")

    p = argparse.ArgumentParser(description="Verileri ve modelleri hazırlar, web sitesini açar.")
    p.add_argument("--kapi", type=int, default=8000, help="sitenin kapı numarası (varsayılan 8000)")
    p.add_argument("--tarayici-acma", action="store_true", help="tarayıcıyı kendiliğinden açma")
    secenek = p.parse_args()

    try:
        import uvicorn

        from betikler import modelleri_hazirla
    except ModuleNotFoundError as hata:
        raise SystemExit(f"Eksik paket: {hata.name}. Önce: python -m pip install -r requirements.txt")

    modelleri_hazirla.main()
    kapi = bos_kapi(secenek.kapi)
    adres = f"http://127.0.0.1:{kapi}"
    print(f"\nSite hazır: {adres}\nKapatmak için Ctrl+C", flush=True)
    if not secenek.tarayici_acma:
        threading.Timer(2, webbrowser.open, [adres]).start()
    uvicorn.run("web.app:app", host="127.0.0.1", port=kapi, log_level="warning")


if __name__ == "__main__":
    main()
