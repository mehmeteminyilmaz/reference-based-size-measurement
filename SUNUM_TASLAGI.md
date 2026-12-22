# 6 Slaytlık Sunum Taslağı ve Konuşma Notları

**Proje Adı:** Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi

---

## Slayt 1 — Kapak ve Problem Tanımı
- **Başlık:** Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi
- **Alt başlık:** Standart kamera ve klasik bilgisayarlı görü ile temassız boyut (mm) ve alan (mm²) ölçümü
- **Ekrana koyulacak maddeler:**
  - **Problem:** Dijital görüntüler yalnızca piksel matrisidir; kamera tek başına gerçek dünya ölçeğini bilemez.
  - **Çözüm:** Sahneye konulan standart kimlik/kredi kartı (ISO/IEC 7810 ID-1: 85,6 × 54,0 mm) dijital cetvel görevi görür.
  - **Yaklaşım:** Derin öğrenme, veri etiketleme veya GPU gerektirmez; tamamen deterministik ve açıklanabilir klasik görüntü işleme.
- **Konuşma notu:** Pahalı lazer sensörlere veya endüstriyel cihazlara ihtiyaç duymadan, üstten çekilmiş tek bir fotoğrafla sahnedeki tek veya birden fazla nesnenin milimetrik boyutlarını ve izdüşüm alanlarını otomatik hesaplayan bir sistem geliştirdim.

---

## Slayt 2 — Teknik Mimari (Görüntü İşleme Hattı)
- **Görsel:** `docs/pipeline_5tl.jpg` (5 aşamalı işlem hattı görseli)
- **Ekrana koyulacak maddeler:**
  1. **Ön İşleme:** Gri tonlama (`cvtColor`) ve `GaussianBlur` ile yüzey dokusu ve sensör gürültüsü azaltma.
  2. **Kenar + Zemin Maskesi:** Otomatik eşikli `Canny` + morfolojik kapatma + CIELAB uzayında gölge-bastırmalı zemin rengi maskesi.
  3. **Kontur Temizleme ve Aday Seçimi:** Kadraj kenarı, iç logo/baskı ve gölge kuyruğu (`MORPH_OPEN`) eleme; hiçbir nesneyi kaçırmayan en az parçalı adayı seçme.
  4. **Referans Kalibrasyonu:** En/boy oranı (~1,585), dikdörtgenlik ve sol öncelikle referans kart tespiti; çift eksenli `px/mm` ölçek hesabı.
  5. **Geometrik Ölçüm:** Yönelimden bağımsız `cv2.minAreaRect` ve Öklid mesafesi ile en, boy (mm) ve izdüşüm alanı (mm²).
- **Konuşma notu:** Klasik Canny kenar tespitini CIELAB zemin maskesiyle birleştirdiğimiz için hem koyu nesnelerde hem de soluk banknotlarda ve çoklu nesne sahnelerinde kesintisiz kontur elde ediyoruz.

---

## Slayt 3 — Örnek Sonuçlar (Tekli, Eğik ve Çoklu Nesne Sahneleri)
- **Görseller (2×2 grid olarak koyulabilir):**
  - `docs/result_50euro.jpg` — Tekli düz ölçüm (50 Euro: 140,0 × 77,0 → 140,9 × 77,4 mm)
  - `docs/result_calculator_rotated.jpg` — Eğik nesne ölçümü (`minAreaRect`)
  - `docs/result_multi.jpg` — Çoklu nesne: 50 Euro + İskambil kağıdı + Madeni para aynı karede
  - `docs/result_multi_rotated.jpg` — Çoklu eğik nesneler: 5 TL + Tombala kartı + Zımba teli kutusu
- **Ekrana koyulacak maddeler:**
  - **36 gerçek test fotoğrafı** (tekli, eğik ve çoklu nesneli sahneler; beyaz ve mavi zemin; yeşil ve siyah referans kart).
  - **Teorik doğrulama (`sentetik_test.py`):** Sıfır gürültülü sanal sahnede ortalama boyut hatası **%0,16**, alan hatası **%0,02**.
- **Konuşma notu:** Nesneler eğik dursa da veya aynı karede farklı geometrilerde (dikdörtgen, kart, daire) birden fazla nesne bulunsa da sistem hepsini tek seferde doğru kutulayıp ölçüyor.

---

## Slayt 4 — Doğrulama ve Hata Analizi (36 Fotoğraf, 39 Nesne)
- **Görsel:** Streamlit `Veri Seti ve Hata Analizi` sekmesinden grafik ekran görüntüsü
- **Özet tablo:**
  | Kategori | Ölçülen Nesne | Ortalama Bağıl Hata |
  |---|---|---|
  | İnce / Düz Nesneler (banknot, kart, para vb.) | 25 | **%1,9** |
  | Kalın 3B Nesneler (kutu, şişe, hesap makinesi) | 14 | **%11,2** |
  | **Genel Ortalama (36 Fotoğraf)** | **39** | **%5,2** |
- **Öne çıkan ölçümler:**
  - 50 TL (düz): 148,0 × 68,0 → 148,6 × 68,0 mm (**%0,4 / %0,0**)
  - 5 TL (eğik): 130,0 × 64,0 → 130,6 × 63,9 mm (**%0,5 / %0,1**)
  - Madeni para (çoklu sahne): 28,5 × 28,5 → 28,4 × 28,3 mm (**%0,2 / %0,6**)
  - İskambil kağıdı (çoklu sahne): 87,0 × 57,0 → 87,2 × 57,3 mm (**%0,3 / %0,5**)
- **Zemin ve gölge deneyi:**
  - 200 TL: Beyaz zeminde (sert gölge) **%9,1** → Mavi mat zeminde **%2,0**
  - 50 TL: Beyaz zeminde (kenar gölgesi) **%6,5** → Mavi mat zeminde **%2,1**

---

## Slayt 5 — Sınırlılıklar ve Mühendislik Analizi
- **Ekrana koyulacak maddeler:**
  - **Yükseklik / Düzlem Farkı (Ana Hata Kaynağı):** Referans kart ince olduğu için yüksekliği 2–6 cm olan 3B nesnelerin üst yüzeyi kameraya daha yakındır ve perspektif gereği büyük ölçülür (`36_coklu_50tl_hesap_makinesi` karesinde aynı fotoğraftaki ince 50 TL **%1,3** hata verirken yanındaki kalın hesap makinesi **%8,6** büyük çıkmıştır).
  - **Analitik Yükseklik Düzeltmesi:** Nesne kalınlığı $h$ ve kamera yüksekliği $H$ biliniyorsa ölçümler $(H - h) / H$ çarpanıyla düzeltilir (ör. yapıştırıcıda boy hatası %15,8'den ~%1,2–2,2 bandına iner).
  - **Çekim Açısı (90°) ve Aydınlatma:** Dik çekim, mat kontrastlı zemin ve dağınık ışık en yüksek doğruluğu sağlar.
- **Konuşma notu:** Aynı karenin içine hem ince 50 TL'yi hem kalın hesap makinesini koyduğumuz deney, kalın nesnelerdeki farkın kod hatası değil perspektif geometrisi olduğunu doğrudan kanıtlıyor.

---

## Slayt 6 — Gerçek Dünya Kullanım Alanları ve Canlı Demo
- **Ekrana koyulacak maddeler:**
  - **Üretim ve Kalite Kontrol:** Banttan geçen düzlemsel parçaların temassız tolerans kontrolü.
  - **Lojistik ve E-Ticaret:** Kargo ve ürünlerin hızlı ön boyutlandırılması.
  - **Laboratuvar ve Atölye:** Mekanik parça, numune ve kesitlerin alan hesabı.
  - **Canlı Demo (`python -m streamlit run app.py`):**
    1. Tekli ve çoklu nesne fotoğraflarında anlık ölçüm ve 5 aşamalı işlem hattı
    2. Sol panelden CIELAB zemin maskesi ve yükseklik düzeltmesi etkisi
    3. 36 fotoğraf / 39 nesne interaktif hata grafikleri ve sentetik açı testi

---

## Yarınki Sunum Öncesi 1 Dakikalık Kontrol Listesi
1. Sunumdan önce proje klasöründe terminali açıp hazır beklet:
   ```bash
   python -m streamlit run app.py
   ```
2. Tarayıcıda 3 sekmeyi de (`Canlı Ölçüm`, `Veri Seti ve Hata Analizi`, `Sentetik Doğrulama`) bir kez aç ki önbelleğe (`cache`) alınsın; sunum sırasında sıfır bekleme ile anında açılır.
3. **Canlı Ölçüm** sekmesinde açılış görseli olarak `34_coklu_euro_iskambil_para.jpeg` veya `35_coklu_5tl_tombala_zimba.jpeg` seçmek çok etkileyici bir ilk izlenim bırakır.

---

## Hocadan Gelebilecek 3 Olası Soru ve Kısa Cevaplar
1. **"Neden derin öğrenme (YOLO/CNN) kullanmadın?"**
   - Amacımız nesne sınıflandırmak değil, piksel düzeyinde hassas geometrik ölçüm yapmak. Klasik kenar ve kontur analizi eğitim verisi veya GPU gerektirmeden milimetrik sınırlara doğrudan ulaşır, sentetik sahnede %0,16 hata verir ve %100 açıklanabilir sonuç üretir.
2. **"Kalın nesnelerdeki %11,2 hatayı nasıl çözersin?"**
   - İki yolu var ve ikisini de projede gösterdim: ya referans kartı nesnenin üst yüzeyiyle aynı düzleme getirmek, ya da kamera yüksekliği $H$ ve nesne yüksekliği $h$ girildiğinde yazılımdaki $(H - h) / H$ perspektif düzeltmesini uygulamak.
3. **"Aynı fotoğrafın içinde kartın rengi değişirse veya birden fazla nesne olursa ne olur?"**
   - Algoritma kartı rengine göre değil, en/boy oranına (~1,585), dikdörtgenliğine ve sol önceliğe göre bulur; yeşil ve siyah kartla, beyaz ve mavi zeminde, aynı karede 3 farklı nesneyle test edilip doğrulanmıştır.
