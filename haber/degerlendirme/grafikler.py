"""Rapor grafikleri."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RENKLER = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MUREKKEP, IKINCIL, IZGARA, EKSEN = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MAVI = LinearSegmentedColormap.from_list("mavi", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({
    "font.size": 10, "text.color": MUREKKEP, "axes.labelcolor": IKINCIL,
    "axes.edgecolor": EKSEN, "xtick.color": IKINCIL, "ytick.color": IKINCIL,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titlesize": 12, "axes.axisbelow": True, "grid.color": IZGARA,
})


def _kaydet(sekil, yol: Path) -> None:
    sekil.savefig(yol, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(sekil)


def gruplu_cubuk(tablo: pd.DataFrame, baslik: str, yol: Path, eksen="Macro-F1") -> None:
    """Satırları grup, sütunları seri olan çubuk grafik."""
    sekil, ax = plt.subplots(figsize=(8.4, 4))
    n, genislik = tablo.shape[1], 0.8 / tablo.shape[1]
    for i, seri in enumerate(tablo.columns):
        x = [g + (i - (n - 1) / 2) * genislik for g in range(len(tablo))]
        ax.bar(x, tablo[seri], genislik * 0.92, color=RENKLER[i], label=seri)
        for xi, deger in zip(x, tablo[seri]):
            ax.text(xi, deger + 0.01, f"{deger:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(tablo)), tablo.index)
    ax.set(ylim=(0, 1.08), ylabel=eksen)
    ax.set_title(baslik, pad=28)
    ax.grid(axis="y")
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=n, loc="lower left", bbox_to_anchor=(0, 1.0))
    _kaydet(sekil, yol)


def matris_grafigi(matris: pd.DataFrame, baslik: str, yol: Path) -> None:
    """Satır bazında oranla renklendirilmiş karışıklık matrisi."""
    oran = matris.div(matris.sum(axis=1), axis=0)
    sekil, ax = plt.subplots(figsize=(5.6, 5))
    ax.imshow(oran, cmap=MAVI, vmin=0, vmax=1)
    for i in range(len(matris)):
        for j in range(len(matris)):
            ax.text(j, i, matris.iat[i, j], ha="center", va="center",
                    color="white" if oran.iat[i, j] > 0.45 else MUREKKEP)
    ax.set_xticks(range(len(matris)), matris.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(matris)), matris.index)
    ax.set(xlabel="Tahmin", ylabel="Gerçek")
    ax.set_title(baslik)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    _kaydet(sekil, yol)


def dengesizlik_grafigi(tablo: pd.DataFrame, yol: Path) -> None:
    """Azınlık oranına göre Macro-F1 ve Micro-F1, yan yana iki panel."""
    sekil, eksenler = plt.subplots(1, 2, figsize=(9.6, 4), sharey=True)
    oranlar = sorted(tablo["oran"].unique(), reverse=True)
    for ax, olcut, ad in zip(eksenler, ("macro_f1", "micro_f1"), ("Macro-F1", "Micro-F1")):
        for renk, (strateji, grup) in zip(RENKLER, tablo.groupby("strateji", sort=False)):
            ax.plot(range(len(oranlar)), grup[olcut], color=renk, lw=2, marker="o", ms=7,
                    markeredgecolor="white", label=strateji)
        ax.set_xticks(range(len(oranlar)), [f"%{o * 100:g}" for o in oranlar])
        ax.set_xlabel("Azınlık sınıflarında bırakılan örnek")
        ax.set_title(ad)
        ax.grid(axis="y")
        ax.tick_params(length=0)
    sekil.legend(*eksenler[0].get_legend_handles_labels(), frameon=False, ncol=2,
                 loc="lower center", bbox_to_anchor=(0.5, 0.98))
    _kaydet(sekil, yol)


def yatay_cubuk(adlar, degerler, baslik: str, yol: Path, eksen: str) -> None:
    """Tek serili sıralı çubuk grafik."""
    sekil, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(list(adlar)[::-1], list(degerler)[::-1], 0.65, color=RENKLER[0])
    ax.set_xlabel(eksen)
    ax.set_title(baslik)
    ax.grid(axis="x")
    ax.tick_params(length=0)
    _kaydet(sekil, yol)
