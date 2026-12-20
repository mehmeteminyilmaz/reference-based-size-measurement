# 6 Slaytlık Sunum Taslağı ve Konuşma Notları

**Proje Adı:** Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi

---

## Slayt 1 — Kapak ve Problem Tanımı
- **Başlık:** Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi
- **Alt başlık:** Standart kamera ve klasik bilgisayarlı görü ile temassız boyut (mm) ve alan (mm²) ölçümü
- **Ekrana koyulacak maddeler:**
  - Problem: Dijital görüntüler yalnızca piksel matrisidir; tek başına gerçek dünya ölçeği taşımaz.
  - Çözüm: Sahneye konulan standart kimlik/kredi kartı (ISO/IEC 7810 ID-1: 85,6 × 54,0 mm) dijital cetvel görevi görür.
  - Derin öğrenme / GPU / model eğitimi gerektirmez; tamamen deterministik ve açıklanabilir klasik görüntü işleme.
- **Konuşma notu:** Pahalı lazer ölçüm cihazlarına gerek kalmadan, tek bir üstten çekilmiş fotoğrafla sahnedeki nesnelerin milimetrik boyut ve izdüşüm alanlarını hesaplayan bir sistem geliştirdim.

---

## Slayt 2 — Teknik Mimari (Görüntü İşleme Hattı)
- **Görsel:** `docs/pipeline_5tl.jpg` (5 aşamalı işlem hattı görseli)
- **Ekrana koyulacak maddeler:**
  1. **Ön İşleme:** Gri tonlama + `GaussianBlur` ile doku ve sensör gürültüsü azaltma.
  2. **Kenar ve Zemin Maskesi:** Otomatik eşikli `Canny` + morfolojik kapatma + CIELAB uzayında gölge-bastırmalı zemin rengi maskesi.
  3. **Kontur Temizleme:** Kadraj kenarı, iç baskı/logo ve gölge kuyruğu (`MORPH_OPEN`) eleme.
  4. **Referans Kalibrasyonu:** En/boy oranı (~1,585), dikdörtgenlik ve sol öncelikle referans kart tespiti; çift eksenli `px/mm` ölçek hesabı.
  5. **Geometrik Ölçüm:** Yönelimden bağımsız `cv2.minAreaRect` ve Öklid mesafesi ile en, boy (mm) ve alan (mm²).
- **Konuşma notu:** Sistem klasik Canny kenar tespitini CIELAB tabanlı zemin maskesiyle birleştirerek hem koyu hem soluk nesnelerde kesintisiz kontur çıkarır.

---

## Slayt 3 — Örnek Sonuçlar (Düz, Eğik ve Farklı Zeminler)
- **Görseller (yan yana 2 görsel):**
  - `docs/result_50euro.jpg` (50 Euro — 140,0 × 77,0 mm gerçek, 140,9 × 77,4 mm ölçüm)
  - `docs/result_calculator_rotated.jpg` (Hesap makinesi — eğik pozda `minAreaRect` kutulaması)
- **Ekrana koyulacak maddeler:**
  - 30 gerçek fotoğraf (beyaz ve mavi mat zemin, yeşil ve siyah referans kart).
  - Aynı nesnelerin hem düz hem eğik açılarda tutarlı ölçümü (`minAreaRect`).
  - Teorik doğrulama (`sentetik_test.py`): Sıfır gürültülü sanal sahnede < %0,5 hata.
- **Konuşma notu:** Nesne eğik dursa bile `minAreaRect` algoritması minimum çevreleyen dikdörtgeni nesnenin açısına göre döndürdüğü için ölçüm sapmaz.

---

## Slayt 4 — Doğrulama ve Hata Analizi (30 Fotoğraf)
- **Görsel:** Streamlit `Veri Seti ve Hata Analizi` sekmesinden ekran görüntüsü (veya canlı demo)
- **Özet tablo:**
  | Kategori | Fotoğraf Sayısı | Ortalama Bağıl Hata |
  |---|---|---|
  | İnce / Düz Nesneler (banknot, kart, para vb.) | 18 | **%2,0** |
  | Kalın 3B Nesneler (kutu, şişe, hesap makinesi) | 12 | **%10,7** |
  | **Genel Ortalama** | **30** | **%5,5** |
- **Öne çıkan ölçümler:**
  - 50 TL (düz): 148,0 × 68,0 → 148,6 × 68,0 mm (**%0,4 / %0,0**)
  - 5 TL (eğik): 130,0 × 64,0 → 130,6 × 63,9 mm (**%0,5 / %0,1**)
  - 50 Euro (düz): 140,0 × 77,0 → 140,9 × 77,4 mm (**%0,7 / %0,5**)
  - Tombala kartı (düz): 137,0 × 57,0 → 135,8 × 57,2 mm (**%0,9 / %0,4**)

---

## Slayt 5 — Sınırlılıklar ve Mühendislik Analizi
- **Ekrana koyulacak maddeler:**
  - **Yükseklik / Düzlem Farkı (Ana Hata Kaynağı):** Referans kart ince olduğu için yüksekliği 2–6 cm olan 3B nesnelerin üst yüzeyi kameraya daha yakındır ve perspektif gereği olduğundan büyük ölçülür (ör. Spectrum kutu: %19–22, ince nesneler: %2,0).
  - **Dikey Çekim (90°):** Kamera eğik tutulursa perspektif bozulması oluşur.
  - **Gölge ve Kontrast:** Sert yan gölgeler ve şeffaf/parlak cam yüzeyler kenar sınırını şişirebilir; dağınık ışık ve mat kontrastlı zemin en yüksek doğruluğu verir.
- **Konuşma notu:** Kalın nesnelerdeki %10–22'lik fark bir kod hatası değil, tek kameralı 2B projeksiyon geometrisinin beklenen fiziksel sonucudur.

---

## Slayt 6 — Gerçek Dünya Kullanım Alanları ve Canlı Demo
- **Ekrana koyulacak maddeler:**
  - **Üretim ve Kalite Kontrol:** Banttan geçen düzlemsel parçaların hızlı tolerans denetimi.
  - **Lojistik ve E-Ticaret:** Paket ve ürünlerin temassız ön boyutlandırılması.
  - **Laboratuvar ve Atölye:** Pul, plaka, numune ve kesitlerin hızlı alan hesabı.
  - **Canlı Demo:** `streamlit run app.py` (anlık fotoğraf yükleme + 5 adım görüntüleme + hata grafikleri).

---

## Hocadan Gelebilecek 3 Olası Soru ve Kısa Cevaplar
1. **"Neden derin öğrenme (YOLO/CNN) kullanmadın?"**
   - Amacımız nesne sınıflandırmak değil, piksel düzeyinde hassas geometrik ölçüm yapmak. Klasik kenar ve kontur analizi eğitim verisi veya GPU gerektirmeden milimetrik sınırlara doğrudan ulaşır ve %100 deterministik/açıklanabilir sonuç üretir.
2. **"Kalın nesnelerdeki %10,7 hatayı nasıl azaltırsın?"**
   - İki yol var: ya referans kartı nesnenin üst yüzeyiyle aynı yüksekliğe getirmek, ya da nesne yüksekliği biliniyorsa kamera-zemin mesafesi $H$ ve nesne yüksekliği $h$ kullanılarak $(H - h) / H$ perspektif düzeltme çarpanı uygulamak.
3. **"Aynı fotoğrafın içinde kartın rengi veya yeri değişirse ne olur?"**
   - Algoritma kartı rengine göre değil, en/boy oranına (~1,585) ve dikdörtgenliğine göre bulur; sol öncelikli seçim sayesinde sağda benzer oranlı başka bir kart (ör. iskambil kağıdı) olsa bile referans kart doğru seçilir.
