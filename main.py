"""
Referans nesne yaklaşımı ile temassız boyut ve alan ölçümü.

Kullanım:
    python main.py                      # images/ içindeki tüm görselleri işler
    python main.py images/foto.jpeg     # tek görsel
    python main.py --debug              # kenar haritasını da kaydeder

Hat: gri+blur -> Canny -> dilate/erode -> findContours -> soldan sağa sırala
     -> referans kart kalibrasyonu -> minAreaRect ölçüm -> görselleştirme.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
from imutils import contours as imcontours
from scipy.spatial.distance import euclidean

REF_W_MM, REF_H_MM = 85.6, 54.0
REF_RATIO = REF_W_MM / REF_H_MM  # ~1.585
MIN_CONTOUR_AREA = 100          # piksel^2 (gürültü eleme)
MIN_OBJECT_AREA_RATIO = 0.0005  # görüntü alanının oranı (küçük lekeleri ele)

OUT_DIR = "outputs"


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (7, 7), 0)


def detect_edges(blurred):
    # Otomatik Canny eşikleri (medyan tabanlı)
    med = np.median(blurred)
    lo = int(max(0, 0.66 * med * 0.5))
    hi = int(min(255, 1.33 * med * 0.5 + 20))
    edges = cv2.Canny(blurred, lo, hi)
    # Morfolojik kapatma: kopuk kenarları birleştir (dilate -> erode)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    edges = cv2.dilate(edges, kernel, iterations=3)
    edges = cv2.erode(edges, kernel, iterations=3)
    return edges


def find_objects(edges, img_shape):
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(MIN_CONTOUR_AREA, MIN_OBJECT_AREA_RATIO * img_shape[0] * img_shape[1])
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]
    # Dış kontur alanını doldur: iç baskı/yazı kenarları alanı etkilemesin
    filled = []
    for c in cnts:
        m = np.zeros(img_shape[:2], np.uint8)
        cv2.drawContours(m, [cv2.convexHull(c)], -1, 255, cv2.FILLED)
        cc, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled.extend(cc)
    cnts = filled
    # Başka bir nesnenin içinde kalan konturı (baskı/logo) ele
    keep = []
    for i, c in enumerate(cnts):
        x, y, w, h = cv2.boundingRect(c)
        inside = False
        for j, d in enumerate(cnts):
            if i == j:
                continue
            X, Y, W, H = cv2.boundingRect(d)
            if (X <= x and Y <= y and x + w <= X + W and y + h <= Y + H
                    and cv2.contourArea(d) > cv2.contourArea(c)):
                inside = True
                break
        if not inside:
            keep.append(c)
    cnts = keep
    # Çok ince çubuk/çizgi artefaktlarını (gölge kenarı, kadraj kenarı) ele
    cnts = [c for c in cnts if min(rect_dims(c)[1:]) > 0.1 * max(rect_dims(c)[1:])]
    if not cnts:
        return []
    cnts, _ = imcontours.sort_contours(cnts, method="left-to-right")
    return list(cnts)


def rect_dims(contour):
    """minAreaRect köşeleri arasından Öklid mesafesiyle (uzun, kısa) kenar."""
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    d1 = euclidean(box[0], box[1])
    d2 = euclidean(box[1], box[2])
    return box, max(d1, d2), min(d1, d2)


def pick_reference(cnts):
    """Referans kartı en/boy oranı (~1.585) ve dikdörtgenliğe göre seç.
    Bulunamazsa en soldaki nesneye düş (proje varsayılanı)."""
    best, best_score = None, 0.0
    for i, c in enumerate(cnts):
        _, L, S = rect_dims(c)
        if S == 0:
            continue
        ratio = L / S
        rect_area = L * S
        extent = cv2.contourArea(c) / rect_area  # dikdörtgene doluluk
        err = abs(ratio - REF_RATIO) / REF_RATIO
        if err < 0.06 and extent > 0.90:
            score = 1.0 - err  # oranı 7.585'e en yakın dikdörtgen = kart
            if score > best_score:
                best, best_score = i, score
    return (best, True) if best is not None else (0, False)


def save_steps_figure(image, blurred, edges, cnts, result, path):
    """Sunum için: orijinal -> blur -> kenar -> kontur -> sonuç panelleri."""
    h = 600
    def fit(img, title):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        s = h / img.shape[0]
        img = cv2.resize(img, (int(img.shape[1] * s), h))
        cv2.putText(img, title, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 255), 3, cv2.LINE_AA)
        return img
    cont = image.copy()
    cv2.drawContours(cont, cnts, -1, (0, 255, 255), 4)
    panels = [fit(image, "1 Orijinal"), fit(blurred, "2 Gri+Blur"),
              fit(edges, "3 Canny+Morfoloji"), fit(cont, "4 Konturlar"),
              fit(result, "5 Olcum")]
    cv2.imwrite(path, np.hstack(panels))


def process(path, debug=False):
    image = cv2.imread(path)
    if image is None:
        print(f"[HATA] Okunamadı: {path}")
        return None

    blurred = preprocess(image)
    edges = detect_edges(blurred)
    cnts = find_objects(edges, image.shape)
    if len(cnts) < 2:
        print(f"[HATA] {path}: yeterli nesne bulunamadı ({len(cnts)})")
        return None

    ref_idx, by_ratio = pick_reference(cnts)
    _, ref_long, ref_short = rect_dims(cnts[ref_idx])
    px_per_mm = ref_long / REF_W_MM
    px_per_mm_short = ref_short / REF_H_MM

    out = image.copy()
    rows = []
    for i, c in enumerate(cnts):
        box, L, S = rect_dims(c)
        w_mm, h_mm = L / px_per_mm, S / px_per_mm
        area_mm2 = cv2.contourArea(c) / (px_per_mm ** 2)
        is_ref = i == ref_idx
        color = (255, 128, 0) if is_ref else (0, 255, 0)
        b = box.astype(int)
        cv2.drawContours(out, [b], -1, color, 3)
        mid = lambda p, q: (int((p[0] + q[0]) / 2), int((p[1] + q[1]) / 2))
        # Uzun kenarın ortası: uzun ölçü, kısa kenarın ortası: kısa ölçü
        e = [(b[k], b[(k + 1) % 4]) for k in range(4)]
        e.sort(key=lambda pq: -euclidean(pq[0], pq[1]))
        sc = max(0.6, image.shape[1] / 1500)
        cv2.putText(out, f"{w_mm:.1f}mm", mid(*e[0]), cv2.FONT_HERSHEY_SIMPLEX,
                    sc, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(out, f"{h_mm:.1f}mm", mid(*e[2]), cv2.FONT_HERSHEY_SIMPLEX,
                    sc, (255, 0, 0), 2, cv2.LINE_AA)
        x, y = int(b[:, 0].min()), int(b[:, 1].max()) + int(40 * sc)
        tag = "REF " if is_ref else f"#{i} "
        cv2.putText(out, f"{tag}{area_mm2:.0f}mm2", (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    sc, (0, 120, 255), 2, cv2.LINE_AA)
        rows.append((i, is_ref, w_mm, h_mm, area_mm2))

    os.makedirs(OUT_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0].replace(" ", "_")
    cv2.imwrite(os.path.join(OUT_DIR, f"{name}_olcum.jpg"), out)
    if debug:
        cv2.imwrite(os.path.join(OUT_DIR, f"{name}_edges.jpg"), edges)
        save_steps_figure(image, blurred, edges, cnts, out,
                          os.path.join(OUT_DIR, f"{name}_adimlar.jpg"))

    print(f"\n=== {os.path.basename(path)} ===")
    print(f"Referans: {'oran/şekil ile bulundu' if by_ratio else 'UYARI: oranla bulunamadı, en soldaki alındı'}"
          f" | {px_per_mm:.3f} px/mm (kısa kenar kontrolü: {px_per_mm_short:.3f})")
    print(f"{'No':>3} {'Tür':<6} {'En(mm)':>8} {'Boy(mm)':>8} {'Alan(mm2)':>10}")
    for i, is_ref, w, h, a in rows:
        print(f"{i:>3} {'REF' if is_ref else 'Nesne':<6} {w:>8.1f} {h:>8.1f} {a:>10.0f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    paths = args.paths or sorted(
        p for ext in ("jpg", "jpeg", "png", "bmp")
        for p in glob.glob(os.path.join("images", f"*.{ext}")))
    if not paths:
        print("images/ klasöründe görsel yok.")
        sys.exit(1)
    for p in paths:
        process(p, args.debug)


if __name__ == "__main__":
    main()
