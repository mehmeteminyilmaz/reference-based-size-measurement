# Reference-Based Size Measurement

Contactless measurement of object dimensions (mm) and projected area (mm²) from a single top-down photograph, using a standard ID/credit card as a scale reference. Implemented with classical computer vision (Python, OpenCV). No model training, datasets, or GPU required.

Turkish summary: [Türkçe Proje Özeti](#türkçe-proje-özeti)

---

## Overview

A camera image contains only pixels; it carries no information about real-world size. This project recovers metric scale by placing an object of known size in the scene. A standard ISO/IEC 7810 ID-1 card (85.6 × 54.0 mm) is detected automatically, the pixel-to-millimetre ratio is computed from it, and every other object in the frame is measured with a rotation-invariant minimum-area bounding rectangle.

**Input:** a top-down photo containing a reference card and one or more objects.
**Output:** an annotated image (bounding boxes, width, height, area) and a summary table in the terminal.

![Pipeline stages](docs/pipeline_5tl.jpg)

*Pipeline stages for a 5 TL banknote: original, grayscale and blur, Canny and morphology, contours, final measurement.*

| Measurement of a 50 Euro banknote | Rotated object (calculator) |
|---|---|
| ![50 Euro](docs/result_50euro.jpg) | ![Calculator](docs/result_calculator_rotated.jpg) |

| Multi-object scene (banknote, playing card, coin) | Multi-object scene with rotated objects |
|---|---|
| ![Multi](docs/result_multi.jpg) | ![Multi rotated](docs/result_multi_rotated.jpg) |

## Method

1. **Preprocessing.** Grayscale conversion and Gaussian blur suppress texture and sensor noise.
2. **Edge detection and morphology.** Canny edges with automatic thresholds, followed by dilation and erosion (morphological closing) to obtain closed boundaries.
3. **Background-colour mask.** The background is modelled as a slowly varying colour field estimated from the image borders (linear interpolation in CIELAB). Pixels that differ from it are segmented, with low weight on lightness so that soft shadows are largely ignored. This recovers pale or low-contrast objects that edge detection alone fragments.
4. **Contour extraction and filtering.** External contours are extracted and cleaned: a morphological opening removes thin shadow tails, and holes are filled (convex hull fallback for open edge rings). Small noise, contours touching the image border (spiral bindings, table edges), and contours nested inside other objects (printed logos) are removed.
5. **Candidate selection.** The pipeline is run with and without the colour mask. The reference card is taken from the first candidate in which it is found. Objects are taken from the candidate that misses no object found by the other candidate, then from the one with fewer fragments.
6. **Reference detection and calibration.** The card is identified by aspect ratio (≈ 1.585) and rectangularity, not by colour; among matches the left-most one is preferred so that a similarly shaped object to the right (e.g. a playing card) is never mistaken for it. The scale is

   `pixels_per_mm = mean(card_long_px / 85.6, card_short_px / 54.0)`

   (the two axes are averaged when they agree within 4 %, otherwise the long side is used).

7. **Measurement.** For each remaining contour, `cv2.minAreaRect` yields the tightest rotated rectangle. Side lengths are computed from corner Euclidean distances (`scipy.spatial.distance.euclidean`) and converted to millimetres; area is derived from the filled contour.
8. **Visualisation and reporting.** Boxes and dimensions are drawn on the image, and a per-image table is printed.

## Installation

```bash
git clone https://github.com/mehmeteminyilmaz/reference-based-size-measurement.git
cd reference-based-size-measurement
pip install -r requirements.txt
```

Requirements: Python 3.9+, `opencv-python`, `numpy`, `imutils`, `scipy`, `streamlit`, `pandas`.

## Usage

```bash
# Launch interactive web interface (live upload, 5-stage view, error charts, CSV export)
python -m streamlit run app.py

# Process every image in images/
python main.py

# Process a single image
python main.py images/26_5_tl_duz.jpeg

# Also save the edge map and a five-panel pipeline figure
python main.py --debug

# Compare measurements with ground truth and report relative error
python evaluate.py

# Same, with height correction (camera ~250 mm above the table; uses the
# optional yukseklik_mm column of ground_truth.csv)
python evaluate.py --camera-height 250

# Run the automated regression tests
python -m unittest discover -s tests -v

# Verify theoretical accuracy on a synthetic zero-noise scene
python sentetik_test.py
```

Results are written to `outputs/`:

| File | Content |
|---|---|
| `*_olcum.jpg` | Annotated measurement result |
| `*_adimlar.jpg` | Side-by-side pipeline stages (with `--debug`) |
| `*_edges.jpg` | Edge/mask image (with `--debug`) |
| `hata_analizi.md` | Relative error table (from `evaluate.py`) |

## Project Structure

```text
reference-based-size-measurement/
├── app.py             Interactive Streamlit web UI for live demos and charts
├── main.py            Measurement pipeline
├── evaluate.py        Error analysis against ground_truth.csv
├── sentetik_test.py   Synthetic scene generator and theoretical verification
├── tests/             Automated regression tests (also run by GitHub Actions)
├── ground_truth.csv   Reference dimensions of the single-object test photographs
├── ground_truth_multi.csv  Reference dimensions for multi-object scenes
├── Proje_Raporu_Mehmet_Emin_Yilmaz_235541078.pdf  Academic project paper (PDF)
├── Sunum_Boyut_Olcum_Sistemi.pptx                 11-slide project presentation
├── SUNUM_TASLAGI.md   10-slide presentation outline and speaker notes
├── images/            Test photographs (landscape, card on the left)
├── images_orijinal/   Unrotated original photographs
├── docs/              Figures used in this README
├── outputs/           Annotated measurement results (*_olcum.jpg) and error table
└── requirements.txt
```

## Dataset and Capture Protocol

- 36 photographs (`images/`): flat objects, three-dimensional objects, banknotes, the same object in both aligned and rotated poses, the same banknote on white and on blue backgrounds, and three multi-object scenes (3, 3 and 2 objects per frame).
- Two reference cards (green and black) on white and blue backgrounds.
- Camera held perpendicular to the surface, flash off, diffuse light.
- Banknotes use official dimensions as ground truth (TCMB for TRY, ECB for EUR); other objects were measured with a ruler.

## Results

Evaluated on all 41 measured objects in 36 photographs (`ground_truth.csv`, `ground_truth_multi.csv`). In multi-object scenes each measured object is matched to its reference size automatically.

| Object class | Objects | Mean relative error |
|---|---|---|
| Thin, flat objects (banknotes, cards, coin, etc.) | 26 | 1.9 % |
| Thick three-dimensional objects | 15 | 11.4 % |
| Overall | 41 | 5.3 % |

Selected measurements:

| Object | True (mm) | Measured (mm) | Error (length / width) |
|---|---|---|---|
| 50 TL banknote (aligned) | 148.0 × 68.0 | 148.6 × 68.0 | 0.4 % / 0.0 % |
| 5 TL banknote (rotated) | 130.0 × 64.0 | 130.6 × 63.9 | 0.5 % / 0.1 % |
| Playing card (multi-object scene) | 87.0 × 57.0 | 87.2 × 57.3 | 0.3 % / 0.5 % |
| Coin (multi-object scene) | 28.5 × 28.5 | 28.4 × 28.3 | 0.2 % / 0.6 % |
| 50 Euro banknote (aligned) | 140.0 × 77.0 | 140.9 × 77.4 | 0.7 % / 0.5 % |
| 200 TL banknote (blue background) | 160.0 × 72.0 | 156.8 × 70.9 | 2.0 % / 1.6 % |
| Calculator (rotated, thick) | 147.5 × 82.5 | 156.8 × 87.4 | 6.3 % / 6.0 % |
| Spectrum box (thick) | 104.0 × 84.0 | 124.6 × 103.0 | 19.8 % / 22.7 % |

**Effect of the background.** The same banknote photographed on white paper (hard cast shadow) and on a matte blue surface:

| Object | White background (length / width) | Blue background (length / width) |
|---|---|---|
| 200 TL banknote | 9.1 % / 0.6 % | 2.0 % / 1.6 % |
| 50 TL banknote | 0.4 % / 6.5 % | 0.9 % / 2.1 % |

For a thick object (glue stick) the background does not help (19.2 % / 21.7 % on white, 15.8 % / 25.1 % on blue), because its error is dominated by height, not by shadow.

The full table is regenerated by `python evaluate.py`; a synthetic zero-noise scene (flat, 35°-rotated and circular objects) yields 0.16 % mean error, confirming that the remaining error on real photographs comes from imaging conditions rather than from the geometry code.

### Height correction

The 10–23 % error on thick objects is the perspective effect described below. If the object height `h` and the camera height `H` above the table are known, measurements of target objects are scaled by `(H - h) / H`. This is available in the web UI (sidebar), in `measure_image(..., object_height_mm, camera_height_mm)` and in `python evaluate.py --camera-height <mm>` using the optional `yukseklik_mm` column of `ground_truth.csv` (currently empty; fill it in after measuring object thickness with a caliper).

Sensitivity check on the glue stick (cylinder, diameter ≈ height h = 29.5 mm; true size 120.5 × 29.5 mm). The camera height was not measured during capture, so a plausible range is shown rather than a fitted value:

| Photo | No correction | H = 200 mm | H = 250 mm | H = 300 mm |
|---|---|---|---|---|
| White background | 19.2 % / 21.7 % | 1.6 % / 3.8 % | 5.1 % / 7.4 % | 7.5 % / 9.7 % |
| Blue background | 15.8 % / 25.1 % | 1.2 % / 6.6 % | 2.2 % / 10.3 % | 4.5 % / 12.8 % |

With a measured camera height the correction would replace this range by a single figure.

## Assumptions and Limitations

- **Camera perpendicular to the plane.** Oblique shots introduce perspective distortion.
- **Single plane.** The card is thin; the top face of a tall object is closer to the camera and appears larger. This is the dominant error source for thick objects (10–23 % here) and is expected from the geometry, not a segmentation fault.
- **Shadows.** Hard cast shadows adjacent to an object can be absorbed into its contour and inflate the measurement. Diffuse lighting is recommended.
- **Contrast.** Objects with colour very close to the background, as well as transparent or highly reflective objects, are measured less reliably.
- **Reference card.** Detection relies on the card aspect ratio; a different object with a similar ratio in the same frame can be confused with it.
- **Area.** Computed from the filled contour, so concave objects are slightly overestimated.

---

## Türkçe Proje Özeti

### Proje Adı
**Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi**

### Açıklama
Bu proje, üstten fotoğraflanan sahnelerde bilinen boyutlu bir referans nesne (standart kimlik/kredi kartı: 85,6 × 54 mm) üzerinden piksel-milimetre oranını hesaplar. Gaussian filtreleme, Canny kenar tespiti, morfolojik işlemler, zemin rengi maskesi ve minimum çevreleyen kutu (`minAreaRect`) algoritmalarıyla hedef nesnelerin sınırlarını belirleyerek en, boy ve izdüşüm alanını milimetre cinsinden hesaplar. Ölçümler, cetvel veya kumpas ya da resmi banknot ölçüleri ile karşılaştırılarak bağıl hata ve sınırlılıklar raporlanır.

### Veri Seti Açıklaması
Bu çalışmada kullanılan test veri seti internetten hazır alınmamış, **tamamı proje kapsamında özgün olarak fotoğraflanıp oluşturulmuştur**:
- **Kapsam:** Toplam **36 adet üstten dik (90°) çekilmiş gerçek fotoğraf** (`1600 × 1200` piksel yatay format, referans kart sol tarafta) ve bu fotoğraflarda yer alan **41 adet ölçülen hedef nesne**.
- **Nesne Sınıfları:**
  - *İnce ve Düz Nesneler (26 nesne):* 5 TL, 50 TL, 200 TL, 50 Euro ve 100 Euro banknotlar; iskambil kağıdı, tombala kartı, 5 TL madeni para, bardak altlığı ve küçük plastik parça.
  - *Kalın 3 Boyutlu Nesneler (15 nesne):* Hesap makinesi, pastel boya kutusu, fosforlu kalem seti, parfüm şişesi, yapıştırıcı, kalem ucu kutusu, zımba teli kutusu ve hediye kutusu.
- **Deneysel Çeşitlilik:** Aynı nesnelerin hem düz hem 30°–45° eğik çekimleri; beyaz kağıt ve mat mavi zemin karşılaştırması; yeşil ve siyah renkli iki farklı ISO/IEC 7810 ID-1 referans kartı (`85,6 × 54,0 mm`); tekli (33 kare) ve aynı karede 2–3 nesneli çoklu sahneler (3 kare).
- **Gerçek Değer (Ground Truth) Kayıtları:** Banknotlarda TCMB ve Avrupa Merkez Bankası (ECB) resmi milimetrik boyutları, diğer nesnelerde fiziksel cetvel ölçümleri esas alınmış olup `ground_truth.csv` ve `ground_truth_multi.csv` dosyalarında kayıtlıdır.
- **Teslim Paketi Kullanımı:** Ödev teslim kuralları gereği `235541078_YMH463_Kodlar.zip` arşivinde veri seti görselleri yer almamaktadır. Özgün veri seti `235541078_YMH463_VeriSeti.zip` dosyasında ayrı olarak sunulmuştur; kodu çalıştırmadan önce veri seti arşivindeki `images/` klasörünü proje ana dizinine çıkarmanız yeterlidir (ayrıca GitHub deposunda mevcuttur: https://github.com/mehmeteminyilmaz/reference-based-size-measurement).

### Sonuç Özeti
36 fotoğraftaki 41 ölçülür nesnenin tamamı (tek ve çoklu nesneli kareler) üzerinde yapılan değerlendirmede ince/düz nesnelerde (26 nesne) ortalama bağıl hata %1,9, kalın üç boyutlu nesnelerde (15 nesne) %11,4, genel ortalama %5,3 olarak ölçülmüştür. Kalın nesnelerdeki fark, kart ile nesne üst yüzeyinin farklı yüksekliklerde olmasından kaynaklanan beklenen bir geometrik etkidir; nesne ve kamera yüksekliği biliniyorsa (H−h)/H oranıyla düzeltilebilir.

### Çalıştırma
```bash
pip install -r requirements.txt
python main.py --debug     # images/ içindeki tüm görselleri işler
python -m unittest discover -s tests -v   # regression tests
python evaluate.py         # hata tablosunu üretir
```

### Çekim Koşulları
- Kamera yüzeye dik, flaş kapalı, yumuşak ve dağınık ışık.
- Referans kart ve nesneler birbirine değmeden, kadraj kenarlarından uzakta.
- Zemin düz ve mat; nesne ile zemin arasında belirgin renk farkı.
