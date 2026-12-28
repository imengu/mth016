# Haber Metni Analiz Raporu

Bütün sayılar `sonuclar/` klasöründeki tablolardan alınmıştır ve README'deki komutlarla
yeniden üretilir. Köşeli parantez içindekiler Macro-F1 için %95 bootstrap güven aralığıdır.

## 1. Deney düzeni

TTC4900'ün altı kategorisi kullanıldı, `siyaset` proje kapsamında olmadığı için alınmadı.
Tekrar eden metinler silindikten sonra 3.849 haber kaldı. Verinin %80'i eğitim (3.079),
%20'si test (770) için ayrıldı. Parametreler yalnızca eğitim kısmında seçildi.

## 2. Model karşılaştırması (tam metin)

| Model | TF-IDF Macro-F1 | BM25 Macro-F1 |
|---|---|---|
| Naive Bayes | 0,913 [0,894-0,931] | 0,911 [0,892-0,931] |
| Rocchio | 0,900 [0,879-0,919] | 0,900 [0,877-0,918] |
| kNN | **0,926** [0,907-0,942] | 0,920 [0,901-0,939] |
| LinearSVC | 0,918 [0,899-0,937] | 0,921 [0,902-0,940] |

![Model karşılaştırması](../sonuclar/konu_modeller.png)

Güven aralıkları büyük ölçüde örtüşüyor. Bu test boyutunda modellerden birinin kesin olarak
daha iyi olduğu söylenemez. TF-IDF ile BM25 arasında da belirgin bir fark yok. Demo için
çapraz doğrulama skoru en yüksek olan TF-IDF + LinearSVC (0,931) seçildi.

### Kategori bazında (TF-IDF + LinearSVC)

| Kategori | Precision | Recall | F1 | Test örneği |
|---|---|---|---|---|
| Dünya | 0,917 | 0,897 | 0,907 | 136 |
| Ekonomi | 0,841 | 0,884 | 0,862 | 138 |
| Kültür | 0,930 | 0,947 | 0,939 | 113 |
| Sağlık | 0,937 | 0,937 | 0,937 | 126 |
| Spor | 0,976 | 0,976 | 0,976 | 127 |
| Teknoloji | 0,911 | 0,869 | 0,890 | 130 |

En kolay kategori Spor, en zoru Ekonomi. En sık hata, Teknoloji haberlerinin Ekonomi
sayılması (10 haber).

![Karışıklık matrisi](../sonuclar/konu_karisiklik.png)

### Ayırt edici terimler

| Kategori | LinearSVC katsayısı en yüksek terimler |
|---|---|
| Dünya | cihan, israil, suriye, aa, askeri, cumhurbaşkanı |
| Ekonomi | yüzde, kredi, vergi, enerji, euro, lira |
| Kültür | kültür, sanat, film, yazar, ünlü, sinema |
| Sağlık | sağlık, dr, ilaç, tedavi, kalp, sağlık bakanlığı |
| Spor | spor, federasyonu, takım, maçında, yarış, şampiyonası |
| Teknoloji | google, internet, apple, bilgisayar, iphone, nasa |

Dünya kategorisinde `cihan`, `aa` ve `bbc` gibi ajans adları öne çıkıyor. Model burada konuyu
değil haber kaynağını da öğreniyor, bu yüzden başka kaynaklarda başarı daha düşük olabilir.

## 3. Başlık, ilk paragraf ve tam metin

| Model | Başlık | İlk paragraf | Tam metin |
|---|---|---|---|
| Naive Bayes | 0,786 | 0,873 | 0,913 |
| Rocchio | 0,763 | 0,861 | 0,900 |
| kNN | 0,769 | 0,879 | 0,926 |
| LinearSVC | 0,785 | 0,870 | 0,918 |

![Girdi alanları](../sonuclar/girdi_ttc4900.png)

Bütün modellerde sıralama aynı: tam metin, ilk paragraf, başlık. En büyük kazanç başlıktan
ilk paragrafa geçerken geliyor (0,09-0,11), tam metin buna 0,04-0,05 ekliyor. AG News'te de
aynı sıra görülüyor (LinearSVC: başlık 0,845, özet 0,892, ikisi birlikte 0,906). AG News
haber gövdesi içermez, oradaki "tam metin" başlık ile özetin birleşimidir. Eğitim için
20.000 haberlik örneklem, test için 7.600 haberin tamamı kullanıldı.

**Alan sınırları:** TTC4900 metinlerinde başlık, spot ve gövde ayraçsız birleştirilmiş.
Haberlerin %20'sinde spot gövdede aynen tekrarlandığı için sınır veriden bulunabildi.
Kalanında ilk 8 kelime başlık, sonraki 40 kelime ilk paragraf sayıldı. Yalnızca sınırı kesin
olan test haberlerinde de sıra değişmiyor (LinearSVC: 0,752, 0,871, 0,917).

## 4. Sınıf dengesizliği

TTC4900 dengeli bir veri. Etkiyi görmek için Sağlık ve Teknoloji sınıfları hem eğitimde hem
testte seyreltildi. Seyreltme beş farklı tohumla tekrarlandı, tabloda ortalamalar var.

| Bırakılan örnek | Naive Bayes Macro / Micro | LinearSVC Macro / Micro | LinearSVC, sınıf ağırlıklı Macro / Micro |
|---|---|---|---|
| %100 | 0,913 / 0,912 | 0,918 / 0,917 | 0,918 / 0,917 |
| %25 | 0,831 / 0,896 | 0,898 / 0,921 | 0,909 / 0,925 |
| %10 | 0,681 / 0,903 | 0,838 / 0,923 | 0,862 / 0,927 |
| %5 | 0,622 / 0,921 | 0,756 / 0,929 | 0,778 / 0,930 |

![Sınıf dengesizliği](../sonuclar/dengesizlik.png)

Micro-F1 neredeyse hiç düşmezken Macro-F1 hızla düşüyor. %5 düzeyinde Naive Bayes azınlık
sınıflarını hiç bulamıyor (recall 0), Micro-F1 ise hâlâ 0,92 görünüyor. Dengesiz veride
yalnızca Micro-F1'e bakmak yanıltıcı olur. Sınıf ağırlığı ve rastgele çoğaltma benzer
oranda yardımcı oluyor ama kaybı tamamen kapatmıyor. %5 düzeyinde testte azınlık sınıfı
başına 6 civarında haber kaldığı için o satırdaki değerler oynaktır.

## 5. Clickbait tespiti

### Başlık üslubu

ClickbaitTR'de etiket haber kaynağından geliyor: Limon Haber ve Spoiler Haber clickbait,
Evrensel ve Diken normal sayılıyor. Bu yüzden iki test yapıldı. Rastgele testte dört kaynak
da eğitimde var. Kaynak dışı testte model Limon ve Evrensel ile eğitilip hiç görmediği
Spoiler ve Diken üzerinde ölçülüyor.

| Model | Rastgele Macro-F1 | Kaynak dışı Macro-F1 |
|---|---|---|
| Random Forest (üslup) | 0,829 | 0,838 |
| Gradient Boosted Trees (üslup) | 0,827 | **0,845** |
| LinearSVC (kelimeler) | **0,867** | 0,514 |

![Clickbait](../sonuclar/clickbait_baslik.png)

Kelime tabanlı model rastgele testte en iyi görünüyor ama yeni kaynaklarda çöküyor, çünkü
büyük ölçüde gazetelerin söz dağarcığını öğreniyor. Üslup özellikleri yeni kaynaklarda da
çalışıyor. Bu nedenle sistemde üslup modeli kullanıldı.

En etkili özellikler kelime sayısı, iki nokta, ünlem yoğunluğu ve üç nokta
(`sonuclar/clickbait_ozellikler.csv`).

### Başlık-gövde uyumu

ClickbaitTR gövde metni içermediği için kosinüs benzerliği orada ölçülemedi. Uyum modeli
TTC4900'den üretilen çiftlerle eğitildi: bir başlık kendi metniyle (uyumlu) ve aynı
kategorideki başka bir haberin metniyle (uyumsuz) eşlendi. Random Forest 0,958, Gradient
Boosted Trees 0,953 Macro-F1 aldı.

Bu skor **yapay uyumsuzluğu** yakalama başarısıdır. Gerçek clickbait haberlerde başlık
genellikle aynı konudan söz eder, fark daha incedir. Skor gerçek haberlerde daha düşük
beklenmelidir.

## 6. Sınırlar

- Clickbait etiketleri başlık başlık değil, kaynak hesaba göre verilmiş. Gürültü içerir.
- Uyum modelinin gerçek clickbait gövdeleri üzerindeki başarısı ölçülmedi.
- TTC4900 küçük harfli ve noktalamasız. Bu veride üslup özellikleri hesaplanamaz.
- Clickbait skoru haberin doğruluğunu denetlemez, yalnızca üslup ve sözcük uyumuna bakar.
