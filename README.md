# Reference-Based Size & Area Measurement

> 🇬🇧 **English** | 🇹🇷 **[Türkçe Proje Özeti için aşağı kaydırın](#-türkçe-proje-özeti)**

An automated contactless object dimension ($\text{mm}$) and projected area ($\text{mm}^2$) measurement system built with **Python** and **OpenCV**. Using a standard ID/credit card ($85.6 \times 54\text{ mm}$) placed on the left side of a top-down photograph as a reference scale, the system computes the pixel-to-millimeter ratio and measures all target objects regardless of in-plane rotation.

---

## Processing Pipeline

1. **Preprocessing:** Grayscale conversion (`cv2.cvtColor`) and noise smoothing (`cv2.GaussianBlur`).
2. **Edge Detection & Morphology:** Canny edge detection (`cv2.Canny`) followed by morphological closing (`cv2.dilate` + `cv2.erode`) to bridge edge gaps.
3. **Contour Extraction & Sorting:** Extracting closed contours (`cv2.findContours`), filtering noise, and sorting objects left-to-right (`imutils.contours.sort_contours`).
4. **Reference Calibration:** Identifying the leftmost contour as the reference card ($85.6 \times 54\text{ mm}$) to compute the `pixels_per_mm` calibration factor.
5. **Geometric Measurement:** Fitting orientation-independent minimum bounding boxes (`cv2.minAreaRect`) and calculating Euclidean edge lengths (`mm`) and projected area (`mm²`).
6. **Visualization & Reporting:** Annotating bounding boxes and dimensions onto output images in `outputs/` and printing a summary measurement report.

## Project Structure

```text
reference-based-size-measurement/
├── images/          # Raw top-down test photographs & synthetic test images
├── outputs/         # Annotated measurement result images
├── main.py          # Core 6-stage computer vision measurement pipeline
├── sentetik_test.py # Synthetic image generator for algorithm verification
└── requirements.txt # Python dependencies
```

## Installation & Quick Start

```bash
git clone https://github.com/mehmeteminyilmaz/reference-based-size-measurement.git
cd reference-based-size-measurement
pip install -r requirements.txt
```

---

## 🇹🇷 Türkçe Proje Özeti

### Proje Adı
**Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi**

### Proje Açıklaması
Bu proje, üstten fotoğraflanan sahnelerde bilinen boyutlu bir referans nesne (standart kimlik/kredi kartı: $85{,}6 \times 54\text{ mm}$) üzerinden piksel-milimetre oranını hesaplar. Gaussian filtreleme, Canny kenar tespiti, morfolojik işlemler ve minimum çevreleyen kutu (`minAreaRect`) algoritmalarıyla hedef nesnelerin sınırlarını belirleyerek nesnelerin en, boy ve izdüşüm alanını milimetre cinsinden hesaplamayı amaçlar. Elde edilen ölçümler, cetvel veya kumpasla alınan gerçek değerlerle karşılaştırılarak hata oranı ve sınırlılıklar raporlanacaktır.

### Çalışma Koşulları ve Varsayımlar
- **Dikey Çekim ($90^\circ$ Açı):** Perspektif bozulmasını önlemek için kamera düzleme dik konumlandırılmalıdır.
- **Düzlem ve Yükseklik Farkı:** Referans kart ince olduğundan, sistem en yüksek doğruluğu düzlemsel ve düşük profilli nesnelerde verir.
- **Kontrast ve Aydınlatma:** Nesne sınırlarının net ayrışması için zemin ile nesneler arasında belirgin kontrast bulunmalı, sert gölgelerden kaçınılmalıdır.
