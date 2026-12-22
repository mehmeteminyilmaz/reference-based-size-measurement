# 10 Slaytlık Akademik Sunum Taslağı ve Konuşma Rehberi

**Proje Adı:** Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi  
**Sunum Süresi:** ~8–10 dakika (Slaytlar: 6–7 dk + Canlı Web Demo: 2 dk)

---

## Slayt 1 — Kapak
- **Başlık:** Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi
- **Alt Başlık:** Klasik Bilgisayarlı Görü ve OpenCV ile Temassız En, Boy (mm) ve İzdüşüm Alanı (mm²) Ölçümü
- **Görsel:** `docs/result_multi.jpg` (küçük kapak önizlemesi olarak sağ tarafta)
- **Alt Bilgi:** Ad Soyad — Ders Adı — Tarih — GitHub: `github.com/mehmeteminyilmaz/reference-based-size-measurement`
- **Konuşma Notu:** Merhaba hocam ve arkadaşlar. Bugün standart bir kamera görüntüsünden, hiçbir derin öğrenme modeli eğitmeden ve pahalı lazer sensörlere ihtiyaç duymadan nesnelerin gerçek boyutlarını ve alanlarını milimetrik olarak ölçen görüntü işleme projemi sunacağım.

---

## Slayt 2 — Problem Tanımı, Amaç ve Yaklaşım Tercihi
- **Ekrana Koyulacak Maddeler:**
  - **Problem:** Dijital fotoğraf yalnızca piksel matrisidir; kamera-nesne mesafesi bilinmeden piksel sayısı gerçek boyuta (`mm`) dönüştürülemez.
  - **Amaç:** Standart boyutlu bir referans nesne yardımıyla sahnedeki tek veya çoklu nesnelerin en, boy ve izdüşüm alanını temassız ölçmek.
  - **Neden Klasik Görüntü İşleme (Derin Öğrenme Değil)?**
    - Hedefimiz nesne sınıflandırma değil, **piksel düzeyinde hassas sınır/geometri ölçümü**.
    - Veri toplama/etiketleme ve GPU gerektirmez; milisaniyeler içinde çalışır.
    - **%100 deterministik** ve matematiksel olarak açıklanabilir sonuç üretir.
- **Konuşma Notu:** Derin öğrenme modelleri nesnenin "ne olduğunu" tanımakta güçlüdür ama kutu sınırları birkaç piksel kayabilir. Hassas geometrik ölçümde klasik kenar ve kontur analizi hem eğitim gerektirmez hem de doğrudan gerçek piksel sınırını yakalar.

---

## Slayt 3 — Referans Nesne Yaklaşımı ve Kalibrasyon Matematiği
- **Ekrana Koyulacak Maddeler:**
  - **Referans Nesne:** ISO/IEC 7810 ID-1 standart kimlik/banka kartı (**85,6 × 54,0 mm**, en/boy oranı $\approx 1{,}585$).
  - **Renkten Bağımsız Otomatik Tespit:** Kart yeşil veya siyah olabilir; algoritma kartı rengine göre değil **en/boy oranına, dikdörtgenlik doluluğuna (`extent > 0.88`) ve sol önceliğe** göre seçer.
  - **Çift Eksenli Kalibrasyon Formülü:**
    $$s_{\text{uzun}} = \frac{L_{\text{px}}}{85{,}6}, \quad s_{\text{kısa}} = \frac{S_{\text{px}}}{54{,}0}, \quad \text{px/mm} = \frac{s_{\text{uzun}} + s_{\text{kısa}}}{2}$$
    *(İki eksen %4 içinde tutarlıysa ortalaması alınarak hafif açı/kenar yanlılığı dengelenir.)*
- **Konuşma Notu:** Sağ tarafta karta çok yakın oranda başka bir nesne — örneğin iskambil kağıdı — dursa bile, sol öncelikli oran filtremiz referans kartı hatasız ayırt eder ve hem uzun hem kısa kenardan ortalama ölçek çıkarır.

---

## Slayt 4 — Görüntü İşleme Hattı (1/2): Ön İşleme, Canny ve CIELAB Zemin Maskesi
- **Görsel:** `docs/pipeline_5tl.jpg` (5 aşamalı işlem hattı şeridi — slaydın tamamına yatay yerleştirilir)
- **Ekrana Koyulacak Maddeler:**
  1. **Ön İşleme:** Gri tonlama (`cv2.cvtColor`) + `GaussianBlur (7×7)` ile kağıt dokusu ve kamera kumlanması yumuşatılır.
  2. **Otomatik Canny + Morfolojik Kapatma:** Medyan tabanlı dinamik eşikleme ile kenarlar bulunur; `dilate → erode` ile kopuk sınırlar kapatılır.
  3. **CIELAB Gölge-Bastırmalı Zemin Maskesi:** Zemin rengi kadraj kenarlarından doğrusal gradyan olarak modellenir. Hafif koyulaşan ama renk (`a*, b*`) farkı taşımayan pikseller (**yumuşak gölgeler**) bastırılır, soluk nesneler tek parça halinde kurtarılır.
- **Konuşma Notu:** Sadece Canny kullandığımızda açık renkli banknotlar parçalanabiliyordu. Bu sorunu çözmek için CIELAB renk uzayında zemin gradyanını modelleyen ve yumuşak gölgeleri bastıran ikinci bir maske geliştirdim.

---

## Slayt 5 — Görüntü İşleme Hattı (2/2): Kontur Temizleme ve `minAreaRect` Ölçümü
- **Görsel:** `docs/result_calculator_rotated.jpg` (eğik duran hesap makinesinin açılı yeşil kutusu)
- **Ekrana Koyulacak Maddeler:**
  4. **Kontur Temizleme ve Aday Seçimi:**
     - Kadraj kenarına değen gürültüler (defter spirali, masa kenarı) ve nesne içindeki logolar elenir.
     - Morfolojik açma (`MORPH_OPEN`) ile kenardan taşan ince gölge kuyrukları kesilir.
     - İki aday hat (*yalnız Canny* vs. *Canny + CIELAB maskesi*) arasından **hiçbir nesneyi kaçırmayan ve en az parçalı olan** otomatik seçilir.
  5. **Yönelimden Bağımsız Ölçüm (`cv2.minAreaRect`):**
     - Nesne eğik dursa bile tam oturan döndürülmüş dikdörtgenin köşe noktaları arasındaki Öklid mesafesi milimetreye çevrilir; doldurulmuş kontur alanından izdüşüm alanı ($\text{mm}^2$) hesaplanır.
- **Konuşma Notu:** Görselde gördüğünüz gibi hesap makinesi 30–35 derece eğik dursa bile `minAreaRect` kutuyu nesnenin açısına tam oturtur ve düz duruşla aynı sonucu verir.

---

## Slayt 6 — Teorik Doğrulama: Sentetik Sahne Testi (`sentetik_test.py`)
- **Görsel:** `outputs/sentetik_olcum.jpg` (veya `outputs/sentetik_adimlar.jpg`)
- **Ekrana Koyulacak Maddeler:**
  - Kamera perspektifi, mercek bozulması ve gölge olmadan algoritmanın saf matematiksel doğruluğunu ölçmek için `6,000 px/mm` ölçeğinde sanal test sahnesi üretildi.
  - **Hesaplanan Kalibrasyon:** `6,027 px/mm`
  - **Sonuç Tablosu:**
    | Sentetik Nesne | Gerçek Boyut (mm) | Ölçülen Boyut (mm) | Boy / En Hata (%) | Alan Hata (%) |
    |---|---|---|---|---|
    | Düz Dikdörtgen | 100,0 × 60,0 | 99,9 × 60,1 | %0,11 / %0,11 | **%0,02** |
    | Eğik Dikdörtgen (35°) | 80,0 × 40,0 | 80,1 × 40,2 | %0,14 / %0,54 | **%0,02** |
    | Daire (Çap 50 mm) | 50,0 × 50,0 | 50,0 × 50,0 | %0,04 / %0,04 | **%0,02** |
  - **Sentetik Ortalama Boyut Hatası:** **%0,16**
- **Konuşma Notu:** Bu test çok kritik bir mühendislik sorusunu yanıtlıyor: Gerçek fotoğraflardaki hata algoritmadan mı, fiziksel çekim koşullarından mı kaynaklanıyor? Sentetik sahnede hatanın %0,16 çıkması, geometrik hattımızın teorik olarak sıfıra yakın hatayla çalıştığını kanıtlıyor.

---

## Slayt 7 — Veri Seti ve Deneysel Kurulum (36 Fotoğraf, 41 Nesne)
- **Ekrana Koyulacak Maddeler:**
  - **Toplam Veri Seti:** Kendi çektiğim **36 gerçek fotoğraf**, toplam **41 ölçülen hedef nesne**.
  - **Çeşitlilik Matrisi:**
    - *Nesne Geometrisi:* İnce/düz nesneler (26 adet: banknotlar, iskambil/tombala kartı, madeni para, küçük parçalar) ve kalın 3B nesneler (15 adet: hesap makinesi, kutular, şişe, yapıştırıcı).
    - *Açı ve Kompozisyon:* Düz pozlar, 30°–45° eğik pozlar, dikey pozlar ve **aynı karede 2–3 nesneli çoklu sahneler**.
    - *Zemin ve Referans:* Beyaz ve mavi mat zeminler; yeşil ve siyah referans kartlar.
  - **Gerçek Değer (Ground Truth) Kaynağı:** Banknotlar için TCMB ve ECB resmi standart boyutları; diğer nesneler için cetvel ölçümleri.
- **Konuşma Notu:** Sistemi tek tip kolay fotoğraflarla değil; farklı renk kartlar, iki farklı zemin, eğik açılar ve çoklu nesne kombinasyonlarından oluşan 36 fotoğraflık kapsamlı bir veri setiyle sınadım.

---

## Slayt 8 — Görsel Sonuçlar: Tekli ve Çoklu Nesne Sahneleri
- **Görseller (2×2 Grid):**
  1. `docs/result_50euro.jpg` — 50 Euro (140,0 × 77,0 → **140,9 × 77,4 mm**, hata %0,7 / %0,5)
  2. `outputs/29_50_tl_duz_olcum.jpg` — 50 TL (148,0 × 68,0 → **148,6 × 68,0 mm**, hata %0,4 / %0,0)
  3. `docs/result_multi.jpg` — Çoklu sahne 1: **50 Euro + İskambil Kağıdı + 5 TL Madeni Para** (üçü birden <%1,6 hata)
  4. `docs/result_multi_rotated.jpg` — Çoklu sahne 2: **Eğik 5 TL + Eğik Tombala Kartı + Zımba Teli Kutusu**
- **Konuşma Notu:** Çoklu sahnelerde sistem soldaki referans kartı bulduktan sonra sağdaki tüm nesneleri tek tek numaralandırarak hem düz hem çapraz açıda milimetrik ölçüyor; örneğin aynı karedeki madeni para %0,2, iskambil kağıdı %0,3 hatayla ölçüldü.

---

## Slayt 9 — Nicel Hata Analizi ve Kontrollü Zemin Deneyi
- **Görsel:** Streamlit `Veri Seti ve Hata Analizi` sekmesindeki **Kategori Bazlı** ve **Tüm Nesneler** hata grafikleri
- **Ana Performans Tablosu (36 Fotoğraf, 41 Nesne):**
  | Nesne Sınıfı | Nesne Sayısı | Ortalama Bağıl Hata |
  |---|---|---|
  | **İnce / Düz Nesneler** | 26 | **%1,9** |
  | **Kalın 3B Nesneler** | 15 | **%11,4** |
  | **Genel Ortalama** | **41** | **%5,3** |
- **Kontrollü Zemin & Gölge Deneyi (Aynı Banknot: Beyaz vs. Mavi Mat Zemin):**
  | Nesne | Beyaz Zemin (Boy / En Hata) | Mavi Mat Zemin (Boy / En Hata) |
  |---|---|---|
  | **200 TL Banknot** | %9,1 / %0,6 *(sert yan gölge)* | **%2,0 / %1,6** |
  | **50 TL Banknot** | %0,4 / %6,5 *(kenar gölgesi)* | **%0,9 / %2,1** |
- **Konuşma Notu:** İnce nesnelerde 26 ölçümün ortalaması %1,9. Ayrıca yaptığımız kontrollü zemin deneyinde, beyaz kağıtta gölge yüzünden %9,1 hata veren 200 TL'nin mat mavi zeminde %2,0'ye düştüğünü gösterdik.

---

## Slayt 10 — Sınırlılıklar, Perspektif Yükseklik Düzeltmesi ve Canlı Demo
- **Görsel:** `outputs/36_coklu_50tl_hesap_makinesi_olcum.jpg` (aynı karede ince 50 TL vs. kalın hesap makinesi)
- **Ekrana Koyulacak Maddeler:**
  - **1. Yükseklik Farkı (Perspektif Etkisi):** Referans kart zemindedir; kalınlığı $h$ olan 3B nesnenin üst yüzeyi kameraya daha yakın olduğu için büyük görünür *(aynı karede ince 50 TL **%1,3** hata verirken yanındaki kalın hesap makinesi **%8,6** büyük çıkmıştır)*.
  - **Analitik Çözüm:** Kamera yüksekliği $H$ ve nesne kalınlığı $h$ biliniyorsa yazılımdaki $(H - h)/H$ çarpanı hatayı düzeltir *(yapıştırıcıda boy hatası %15,8 → **%1,2**'ye düşer)*.
  - **2. Diğer Sınırlılıklar:** $90^\circ$ dik çekim gereksinimi, sert gölgeler ve şeffaf yüzeyler.
  - **Gerçek Dünya Uygulamaları:** Üretim bandı tolerans kontrolü, lojistik paket boyutlandırma, atölye/laboratuvar numune alan ölçümü.
  - **Şimdi: Canlı Web Arayüzü Demosu (`app.py`)**

---

## Canlı Web Arayüzü (`app.py`) İçin 90 Saniyelik Sunum Senaryosu
1. **Açılış (`Canlı Ölçüm` sekmesi):** Sayfa doğrudan `34_coklu_euro_iskambil_para.jpeg` (3 nesneli kare) ile açılır. Yeşil doğruluk bandını ve alttaki **5 Aşamalı Görüntü İşleme Hattı** panelini göster.
2. **Eğik Çoklu Sahne:** Listeden `35_coklu_5tl_tombala_zimba.jpeg` veya `36_coklu_50tl_hesap_makinesi.jpeg` seç; aynı karede ince 50 TL ile kalın hesap makinesi farkını göster.
3. **Canlı Yükseklik Düzeltmesi Şovu:** Listeden `33_yapistirici_mavi_zemin.jpeg` seç (hata %15,8 görünüyor). Sol paneldeki **Yükseklik Düzeltmesi** kısmına `h = 29.5` ve `H = 200` gir → hatanın canlı olarak **~%1,2**'ye düştüğünü göster! *(Sonra `0`'a geri al.)*
4. **Hata Analizi & Sentetik Sekmesi:** `Veri Seti ve Hata Analizi` sekmesinde interaktif grafikleri göster, ardından `Sentetik Doğrulama` sekmesinde açı kaydırıcısını `35° → 65°` oynatıp hatanın hep **~%0,16** kaldığını göstererek sunumu bitir.

---

## Jüri / Hocadan Gelebilecek 5 Olası Soru ve Cevapları
1. **"Neden derin öğrenme (YOLO / Mask R-CNN) kullanmadın?"**
   - Nesne tanıma değil milimetrik sınır ölçümü yapıyoruz. Klasik kenar ve kontur analizi eğitim verisi veya GPU olmadan piksel sınırını doğrudan bulur, sentetik sahnede %0,16 hata verir ve %100 deterministiktir.
2. **"Kalın nesnelerdeki %11,4 hata algoritmanın başarısızlığı mı?"**
   - Hayır; `36` numaralı karede aynı fotoğraftaki ince 50 TL %1,3 çıkarken yanındaki kalın hesap makinesinin %8,6 çıkması bunun iğne deliği kamera (pinhole) perspektif geometrisinden kaynaklandığını kanıtlar. Yazılıma eklediğimiz $(H-h)/H$ düzeltmesiyle bu etki analitik olarak giderilebilmektedir.
3. **"Sahnedeki başka bir dikdörtgen nesne referans kartla karışır mı?"**
   - İlk sürümde iskambil kağıdı (oranı 1,53) kartla (1,585) karışabiliyordu. Bunu çözmek için oran ve dikdörtgenlik filtresine **sol konum önceliği** ekledik; 36 fotoğrafın tamamında (%100) referans kart doğru seçiliyor (otomatik birim testi ile doğrulanıyor).
4. **"Sadece Canny kenar tespiti yetmiyor muydu, neden CIELAB maskesi eklediniz?"**
   - Beyaz zeminde açık renkli banknotlarda Canny iç desenleri bölüp dış kenarı koparabiliyordu. CIELAB uzayında parlaklık (`L`) ağırlığını düşürüp renk (`a, b`) farkına dayalı gradyan zemin maskesi ekleyerek hem yumuşak gölgeleri bastırdık hem de nesneleri tek parça halinde yakaladık.
5. **"Kodda bir değişiklik yaptığında eski fotoğrafların bozulmadığından nasıl emin oluyorsun?"**
   - Projede `tests/test_pipeline.py` altında 6 otomatik regresyon testi ve GitHub Actions CI hattı bulunuyor; her değişiklikte 36 fotoğrafın tamamında kart tespiti, çoklu nesne sayısı, sentetik dönme bağımsızlığı ve hata eşikleri otomatik test ediliyor.
