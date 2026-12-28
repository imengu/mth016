# Haber Konu Sınıflandırma ve Clickbait Tespiti

Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği dersi, Proje 5.6.

Sistem bir haberi altı kategoriden birine atar (Ekonomi, Dünya, Spor, Teknoloji, Sağlık,
Kültür) ve başlığın tıklama tuzağı olup olmadığını tahmin eder.

## Ekip ve modüller

| Modül | Sorumlu | Dosyalar |
|---|---|---|
| Veri toplama, ön işleme, TF-IDF/BM25 | Kübra Yardım (2309111090) | `haber/veri`, `haber/ozellik`, `betikler/veri_hazirla.py`, `testler/test_veri.py` |
| Konu modelleri, girdi ve dengesizlik deneyleri, demo | İbrahim Mengü (2309011112) | `haber/konu`, `betikler/konu_deneyleri.py`, `betikler/modelleri_hazirla.py`, `main.py`, `app.py`, `web`, `testler/test_konu.py`, `testler/test_web.py` |
| Clickbait, değerlendirme, raporlama | Elif İrem Şakrak (2309111024) | `haber/clickbait`, `haber/degerlendirme`, `betikler/clickbait_deneyleri.py`, `testler/test_clickbait.py` |

## Çalıştırma

**Gerekenler:** Python 3.11, 3.12, 3.13 veya 3.14 (64 bit), git ve internet bağlantısı. Başka bir
sistem kütüphanesi, ortam değişkeni ya da API anahtarı gerekmez.

**1. Depoyu indirin**

```bash
git clone https://github.com/imengu/mth016.git
cd mth016
```

**2. Sanal ortamı kurun ve açın**

Mac ve Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (Komut İstemi):

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

Windows PowerShell'de ikinci satır yerine `.venv\Scripts\Activate.ps1` yazın. PowerShell betiği
engellerse Komut İstemi'ni kullanın.

**3. Paketleri kurun**

```bash
python -m pip install -r requirements.txt
```

**4. Çalıştırın**

```bash
python main.py
```

İlk çalıştırmada veriler iner (yaklaşık 48 MB) ve modeller eğitilir, bu genellikle 1-2 dakika sürer. Sonra
tarayıcıda http://127.0.0.1:8000 açılır. Açılmazsa terminalde yazan adresi tarayıcıya yazın. Sonraki
çalıştırmalarda site hemen açılır. Kapatmak için Ctrl+C'ye basın.

## Deneyleri yeniden üretme

Siteyi çalıştırmak için gerekmez. `sonuclar/` klasöründeki tabloları ve grafikleri baştan üretir:

```bash
python -m betikler.veri_hazirla          # verileri indirir
python -m betikler.konu_deneyleri        # 4 çekirdekte yaklaşık 3 dakika
python -m betikler.clickbait_deneyleri   # yaklaşık 1 dakika
python -m pytest                         # testler
```

Aynı modelleri kullanan Streamlit arayüzü de var: `python -m streamlit run app.py`

Veriler `veri/`, eğitilmiş modeller `modeller/` klasörüne yazılır. İkisi de depoya eklenmez,
yukarıdaki komutlarla üretilir.

## Yöntem

- **Alanlar:** Haber başlık, spot ve gövde olarak ayrılır (`haber/veri/alanlar.py`).
- **Vektörler:** TF-IDF (ltc) ve Okapi BM25 ağırlıkları formülden hesaplanır.
- **Konu modelleri:** Naive Bayes, Rocchio ve kNN sıfırdan yazıldı. LinearSVC için
  scikit-learn kullanıldı. Parametreler eğitim kümesinde 5 katlı doğrulamayla seçilir.
- **Clickbait:** İki sinyal var. Üslup modeli başlıktaki 12 özelliğe bakar (soru işareti,
  ünlem, büyük harf oranı vb.). Uyum modeli başlık ile gövdenin kosinüs benzerliğini ve
  ortak terim oranını kullanır. İkisi de Random Forest ve Gradient Boosted Trees ile denendi.

Bulgular ve sınırlar için: [docs/ANALIZ.md](docs/ANALIZ.md)

## Web sitesi

Canlı sürüm: [haber-analizi.vercel.app](https://haber-analizi.vercel.app)

`web/` klasöründeki site, demo ile aynı eğitilmiş modelleri kullanır. Sitedeki 60 örnek haber
kurgudur, eğitimde ve deneylerde kullanılmaz. Model kısa başlıklara fazla şüpheci olduğu için
%50 ile %80 arasındaki clickbait skorları "Kararsız" gösterilir.

## Veri kaynakları

| Veri | İçerik | Kaynak |
|---|---|---|
| TTC4900 | Türkçe haber, tekrarsız 3.849 metin (6 kategori) | [savasy/TurkishTextClassification](https://github.com/savasy/TurkishTextClassification) |
| AG News | İngilizce başlık ve özet, 4 kategori | [mhjabreel/CharCnn_Keras](https://github.com/mhjabreel/CharCnn_Keras) |
| ClickbaitTR | Türkçe başlık, temizlik sonrası 43.108 örnek (CC BY-SA 4.0) | [clickbaittr/turkish-clickbait-dataset](https://github.com/clickbaittr/turkish-clickbait-dataset) |

Genç Ş, Surer E. ClickbaitTR: Dataset for clickbait detection from Turkish news sites and
social media with a comparative analysis via machine learning algorithms. *Journal of
Information Science*, 2021. doi:10.1177/01655515211007746
