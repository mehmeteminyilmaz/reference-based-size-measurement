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

## Method

1. **Preprocessing.** Grayscale conversion and Gaussian blur suppress texture and sensor noise.
2. **Edge detection and morphology.** Canny edges with automatic thresholds, followed by dilation and erosion (morphological closing) to obtain closed boundaries.
3. **Background-colour mask.** The background is modelled as a slowly varying colour field estimated from the image borders (linear interpolation in CIELAB). Pixels that differ from it are segmented, with low weight on lightness so that soft shadows are largely ignored. This recovers pale or low-contrast objects that edge detection alone fragments.
4. **Contour extraction and filtering.** External contours are extracted and filled via their convex hull. Small noise, contours touching the image border (spiral bindings, table edges), and contours nested inside other objects (printed logos) are removed.
5. **Candidate selection.** The pipeline is run with and without the colour mask. The reference card is taken from the first candidate in which it is found; objects are taken from the candidate with fewer fragments.
6. **Reference detection and calibration.** The card is identified by aspect ratio (≈ 1.585) and rectangularity, not by position or colour. Then

   `pixels_per_mm = card_long_side_px / 85.6`

7. **Measurement.** For each remaining contour, `cv2.minAreaRect` yields the tightest rotated rectangle. Side lengths are computed from corner Euclidean distances (`scipy.spatial.distance.euclidean`) and converted to millimetres; area is derived from the filled contour.
8. **Visualisation and reporting.** Boxes and dimensions are drawn on the image, and a per-image table is printed.

## Installation

```bash
git clone https://github.com/mehmeteminyilmaz/reference-based-size-measurement.git
cd reference-based-size-measurement
pip install -r requirements.txt
```

Requirements: Python 3.9+, `opencv-python`, `numpy`, `imutils`, `scipy`.

## Usage

```bash
# Process every image in images/
python main.py

# Process a single image
python main.py images/26_5_tl_duz.jpeg

# Also save the edge map and a five-panel pipeline figure
python main.py --debug

# Compare measurements with ground truth and report relative error
python evaluate.py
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
├── main.py            Measurement pipeline
├── evaluate.py        Error analysis against ground_truth.csv
├── ground_truth.csv   Reference dimensions of test objects
├── sentetik_test.py   Placeholder for synthetic test generation
├── images/            Test photographs (landscape, card on the left)
├── images_orijinal/   Unrotated original photographs
├── docs/              Figures used in this README
├── outputs/           Generated results (not tracked)
└── requirements.txt
```

## Dataset and Capture Protocol

- 30 photographs (`images/`), covering flat objects, three-dimensional objects, banknotes, and the same object in both aligned and rotated poses.
- Two reference cards (green and black) on white and blue backgrounds.
- Camera held perpendicular to the surface, flash off, diffuse light.
- Banknotes use official dimensions as ground truth (TCMB for TRY, ECB for EUR); other objects were measured with a ruler.

## Results

Evaluated on the 15 photographs that currently have ground-truth values.

| Object class | Mean relative error |
|---|---|
| Thin, flat objects (banknotes, coin) | 2.4 % |
| Thick three-dimensional objects | 14.2 % |
| Overall | 5.5 % |

Selected measurements:

| Object | True (mm) | Measured (mm) | Error (length / width) |
|---|---|---|---|
| 50 Euro banknote | 140.0 × 77.0 | 141.2 × 77.5 | 0.8 % / 0.6 % |
| 50 TL banknote | 148.0 × 68.0 | 149.6 × 68.5 | 1.1 % / 0.7 % |
| 5 TL banknote | 130.0 × 64.0 | 131.7 × 65.0 | 1.3 % / 1.6 % |
| Coin | 28.5 × 28.5 | 29.7 × 28.6 | 4.2 % / 0.4 % |
| Perfume bottle (thick) | 102.0 × 55.0 | 114.2 × 64.5 | 11.9 % / 17.2 % |

The full table is regenerated by `python evaluate.py`.

## Assumptions and Limitations

- **Camera perpendicular to the plane.** Oblique shots introduce perspective distortion.
- **Single plane.** The card is thin; the top face of a tall object is closer to the camera and appears larger. This is the dominant error source for thick objects (12–16 % here) and is expected from the geometry, not a segmentation fault.
- **Shadows.** Hard cast shadows adjacent to an object can be absorbed into its contour and inflate the measurement. Diffuse lighting is recommended.
- **Contrast.** Objects with colour very close to the background, as well as transparent or highly reflective objects, are measured less reliably.
- **Reference card.** Detection relies on the card aspect ratio; a different object with a similar ratio in the same frame can be confused with it.
- **Area.** Computed from the filled convex hull of the contour, so concave objects are slightly overestimated.

---

## Türkçe Proje Özeti

### Proje Adı
**Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi**

### Açıklama
Bu proje, üstten fotoğraflanan sahnelerde bilinen boyutlu bir referans nesne (standart kimlik/kredi kartı: 85,6 × 54 mm) üzerinden piksel-milimetre oranını hesaplar. Gaussian filtreleme, Canny kenar tespiti, morfolojik işlemler, zemin rengi maskesi ve minimum çevreleyen kutu (`minAreaRect`) algoritmalarıyla hedef nesnelerin sınırlarını belirleyerek en, boy ve izdüşüm alanını milimetre cinsinden hesaplar. Ölçümler, cetvel veya kumpas ya da resmi banknot ölçüleri ile karşılaştırılarak bağıl hata ve sınırlılıklar raporlanır.

### Sonuç Özeti
Gerçek değeri bilinen 15 fotoğrafta ince/düz nesnelerde ortalama bağıl hata %2,4, kalın üç boyutlu nesnelerde %14,2, genel ortalama %5,5 olarak ölçülmüştür. Kalın nesnelerdeki fark, kart ile nesne üst yüzeyinin farklı yüksekliklerde olmasından kaynaklanan beklenen bir geometrik etkidir.

### Çalıştırma
```bash
pip install -r requirements.txt
python main.py --debug     # images/ içindeki tüm görselleri işler
python evaluate.py         # hata tablosunu üretir
```

### Çekim Koşulları
- Kamera yüzeye dik, flaş kapalı, yumuşak ve dağınık ışık.
- Referans kart ve nesneler birbirine değmeden, kadraj kenarlarından uzakta.
- Zemin düz ve mat; nesne ile zemin arasında belirgin renk farkı.
