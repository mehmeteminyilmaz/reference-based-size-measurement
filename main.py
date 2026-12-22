"""
Referans nesne yaklaşımı ile temassız boyut ve alan ölçümü.

Kullanım:
    python main.py                      # images/ içindeki tüm görselleri işler
    python main.py images/foto.jpeg     # tek görsel
    python main.py --debug              # kenar haritası ve 5 panelli adım görselini kaydeder

Hat: gri+blur -> Canny+morfoloji + Lab gölge-bastırmalı zemin maskesi
     -> kontur temizleme (kenar/iç/gölge kuyruğu eleme) -> sol öncelikli referans kart tespiti
     -> çift eksenli kalibrasyon -> minAreaRect ölçüm -> okunaklı görselleştirme.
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
MIN_CONTOUR_AREA = 100           # piksel^2 (gürültü eleme)
MIN_OBJECT_AREA_RATIO = 0.0005   # görüntü alanının oranı (küçük lekeleri ele)

OUT_DIR = "outputs"


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (7, 7), 0)


def detect_edges(blurred):
    med = np.median(blurred)
    lo = int(max(0, 0.66 * med * 0.5))
    hi = int(min(255, 1.33 * med * 0.5 + 20))
    edges = cv2.Canny(blurred, lo, hi)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    edges = cv2.dilate(edges, kernel, iterations=3)
    edges = cv2.erode(edges, kernel, iterations=3)
    return edges


def color_mask(image):
    """Zemin rengini (kenar şeridi medyanı) CIELAB uzayında gradyan olarak modeller.
    Hafif koyulaşan ama renk farkı düşük pikselleri (yumuşak gölge) bastırarak
    nesne sınırlarını gölgeden ayırır."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = 20

    def smooth(v):
        return cv2.GaussianBlur(v.astype(np.float32), (1, 0), sigmaX=0.1, sigmaY=15).reshape(v.shape)

    lc = smooth(np.median(lab[:, :b], axis=1))
    rc = smooth(np.median(lab[:, -b:], axis=1))
    tc = smooth(np.median(lab[:b], axis=0))
    bc = smooth(np.median(lab[-b:], axis=0))
    tx = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    ty = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    bg = 0.5 * (((1 - tx) * lc[:, None, :] + tx * rc[:, None, :]) +
                ((1 - ty) * tc[None, :, :] + ty * bc[None, :, :]))
    d = lab - bg
    chroma = np.sqrt(d[..., 1] ** 2 + d[..., 2] ** 2)
    l_diff = np.abs(d[..., 0])
    # Yumuşak gölge bastırma: hafif koyulaşan ve renk farkı düşük pikselleri zayıflat
    shadow_like = (d[..., 0] < 0) & (l_diff < 38.0) & (chroma < 6.0)
    l_eff = np.where(shadow_like, l_diff * 0.08, l_diff * 0.25)
    dist = np.sqrt(l_eff ** 2 + chroma ** 2)

    dist8 = np.clip(dist * 6, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = float(np.clip(t, 8 * 6, 12 * 6))
    mask = (dist8 > t).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def rect_dims(contour):
    """minAreaRect köşeleri arasından Öklid mesafesiyle (kutu, uzun, kısa) kenar."""
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    d1 = euclidean(box[0], box[1])
    d2 = euclidean(box[1], box[2])
    return box, max(d1, d2), min(d1, d2)


def clean_contour(contour, img_shape):
    """Konturu doldurup morfolojik açma (MORPH_OPEN) ile kenardan taşan ince gölge
    kuyruklarını temizler; kırık/açık kontur kalırsa convexHull'a düşer."""
    h, w = img_shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.drawContours(m, [contour], -1, 255, cv2.FILLED)
    _, L, S = rect_dims(contour)
    if S > 0:
        extent = cv2.contourArea(contour) / (L * S)
        if extent < 0.50:
            # İçi tam kapanmamış Canny halkasıysa önce convexHull ile doldur
            cv2.drawContours(m, [cv2.convexHull(contour)], -1, 255, cv2.FILLED)
        k_sz = max(5, min(15, int(S * 0.22))) | 1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        if cv2.countNonZero(opened) > 0.5 * cv2.countNonZero(m):
            m = opened
    cc, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cc:
        return contour
    return max(cc, key=cv2.contourArea)


def find_objects(edges, img_shape):
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(MIN_CONTOUR_AREA, MIN_OBJECT_AREA_RATIO * img_shape[0] * img_shape[1])
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]

    # Kadraj kenarına değen konturları (defter spirali, masa kenarı) ele
    h_, w_ = img_shape[:2]

    def touches_border(c, margin=3):
        x, y, w, h = cv2.boundingRect(c)
        return x <= margin or y <= margin or x + w >= w_ - margin or y + h >= h_ - margin

    cnts = [c for c in cnts if not touches_border(c)]
    cnts = [clean_contour(c, img_shape) for c in cnts]
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]

    # Başka bir nesnenin içinde kalan konturları (baskı/logo) ele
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

    # Çok ince çubuk/çizgi artefaktlarını ele
    cnts = [c for c in cnts if min(rect_dims(c)[1:]) > 0.1 * max(rect_dims(c)[1:])]
    if not cnts:
        return []
    cnts, _ = imcontours.sort_contours(cnts, method="left-to-right")
    return list(cnts)


def pick_reference(cnts):
    """Referans kartı en/boy oranı (~1.585), dikdörtgenlik ve sol tarafta bulunma
    önceliğine göre seçer. Böylece sağdaki benzer oranlı nesneler (örn. iskambil
    kağıdı) kartla karıştırılmaz."""
    matches = []
    for i, c in enumerate(cnts):
        _, L, S = rect_dims(c)
        if S == 0:
            continue
        ratio = L / S
        extent = cv2.contourArea(c) / (L * S)
        err = abs(ratio - REF_RATIO) / REF_RATIO
        if err < 0.08 and extent > 0.88:
            cx = cv2.minAreaRect(c)[0][0]
            matches.append((cx, err, i))
    if matches:
        matches.sort(key=lambda item: item[0])
        return matches[0][2], True
    return 0, False


def draw_pill_label(img, text, center_xy, scale, text_color=(255, 255, 255), bg_color=(25, 25, 25)):
    """Okunaklı yarı-saydam koyu etiket kutusu çizer."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    pad_x, pad_y = int(8 * scale), int(6 * scale)
    h, w = img.shape[:2]
    x1 = int(np.clip(center_xy[0] - tw // 2 - pad_x, 4, w - tw - 2 * pad_x - 4))
    y1 = int(np.clip(center_xy[1] - th // 2 - pad_y, 4, h - th - 2 * pad_y - 4))
    x2, y2 = x1 + tw + 2 * pad_x, y1 + th + 2 * pad_y

    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, bg_color, dtype=np.uint8)
    cv2.addWeighted(overlay, 0.72, roi, 0.28, 0, roi)
    cv2.rectangle(img, (x1, y1), (x2, y2), text_color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x1 + pad_x, y2 - pad_y - 1), font, scale, text_color, thick, cv2.LINE_AA)


def save_steps_figure(image, blurred, edges, cnts, result, path):
    """Sunum için 5 panelli işlem hattı görseli (temiz üst başlık şeridi ile)."""
    h, header_h = 560, 48

    def fit(img, title):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        s = h / img.shape[0]
        body = cv2.resize(img, (int(img.shape[1] * s), h))
        header = np.full((header_h, body.shape[1], 3), (30, 30, 35), dtype=np.uint8)
        cv2.putText(header, title, (14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                    (240, 240, 240), 2, cv2.LINE_AA)
        return np.vstack([header, body])

    cont = image.copy()
    cv2.drawContours(cont, cnts, -1, (0, 230, 255), 4)
    panels = [
        fit(image, "1. Orijinal"),
        fit(blurred, "2. Gri + Gaussian Blur"),
        fit(edges, "3. Kenar + Zemin Maskesi"),
        fit(cont, "4. Temiz Konturlar"),
        fit(result, "5. Olcum Sonucu"),
    ]
    cv2.imwrite(path, np.hstack(panels))


def measure_image(image, use_color_mask=True, dual_axis_calib=True,
                  ref_w_mm=REF_W_MM, ref_h_mm=REF_H_MM,
                  object_height_mm=0.0, camera_height_mm=0.0):
    """Tek bir BGR görüntü üzerinde tüm ölçüm hattını çalıştırır ve ara adımları döndürür.

    object_height_mm / camera_height_mm (ikisi de > 0 ise): hedef nesnenin üst yüzeyi
    kameraya (H - h) / H oranında yakın olduğundan büyük görünür; ölçümler bu
    oranla küçültülerek perspektif (yükseklik farkı) etkisi düzeltilir.
    """
    blurred = preprocess(image)
    canny_edges = detect_edges(blurred)
    cand_inputs = [canny_edges]
    if use_color_mask:
        mask = color_mask(image)
        cand_inputs.append(cv2.bitwise_or(canny_edges, mask))

    # Aday 1: yalnız Canny; Aday 2: Canny + gölge-bastırmalı Lab zemin maskesi
    cands = []
    for cand in cand_inputs:
        cc = find_objects(cand, image.shape)
        if len(cc) < 2:
            continue
        ri, ok = pick_reference(cc)
        cands.append((cand, cc, ri, ok))
    if not cands:
        return None

    ref_src = next((c for c in cands if c[3]), cands[0])

    def missed(me, other):
        """Diğer adayda bulunup bu adayda hiç karşılığı (sınır kutusu) olmayan nesne sayısı."""
        boxes = [cv2.boundingRect(x) for x in me[1]]
        n = 0
        for c in other[1]:
            cx, cy = np.array(cv2.minAreaRect(c)[0])
            if not any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in boxes):
                n += 1
        return n

    # Nesne kaynağı: önce hiçbir nesneyi kaçırmayan, sonra daha az parçalı, sonra daha kıçık alanlı
    obj_src = min(
        cands,
        key=lambda c: (sum(missed(c, o) for o in cands if o is not c),
                       len(c[1]), sum(cv2.contourArea(x) for x in c[1])))
    ref_c = ref_src[1][ref_src[2]]
    rc = np.array(cv2.minAreaRect(ref_c)[0])
    dists = [np.linalg.norm(np.array(cv2.minAreaRect(x)[0]) - rc) for x in obj_src[1]]
    skip = int(np.argmin(dists))
    objs = [x for i, x in enumerate(obj_src[1]) if i != skip]
    cnts = [ref_c] + objs
    cnts, _ = imcontours.sort_contours(cnts, method="left-to-right")
    cnts = list(cnts)
    edges = obj_src[0]

    ref_idx, by_ratio = pick_reference(cnts)
    _, ref_long, ref_short = rect_dims(cnts[ref_idx])
    px_long = ref_long / ref_w_mm
    px_short = ref_short / ref_h_mm
    # İki eksen tutarlıysa (%4 içi) ortalama ölçek al -> perspektif/kenar yanlılığını azaltır
    if dual_axis_calib and abs(px_long - px_short) / px_long < 0.04:
        px_per_mm = 0.5 * (px_long + px_short)
    else:
        px_per_mm = px_long

    # Yükseklik düzeltmesi: yalnız hedef nesnelere uygulanır (kart zemin düzlemindedir)
    height_corr = 1.0
    if object_height_mm > 0 and camera_height_mm > object_height_mm:
        height_corr = (camera_height_mm - object_height_mm) / camera_height_mm

    out = image.copy()
    contours_img = image.copy()
    cv2.drawContours(contours_img, cnts, -1, (0, 230, 255), 4)

    sc = max(0.55, image.shape[1] / 1800)
    rows = []
    for i, c in enumerate(cnts):
        box, L, S = rect_dims(c)
        is_ref = i == ref_idx
        k = 1.0 if is_ref else height_corr
        w_mm, h_mm = k * L / px_per_mm, k * S / px_per_mm
        area_mm2 = k * k * cv2.contourArea(c) / (px_per_mm ** 2)
        box_color = (255, 160, 0) if is_ref else (40, 220, 80)
        b = box.astype(int)
        cv2.drawContours(out, [b], -1, box_color, 3, cv2.LINE_AA)
        for pt in b:
            cv2.circle(out, tuple(pt), 5, box_color, -1, cv2.LINE_AA)

        cx, cy = box.mean(axis=0)
        edges_pts = [(box[k], box[(k + 1) % 4]) for k in range(4)]
        edges_pts.sort(key=lambda pq: -euclidean(pq[0], pq[1]))

        def outside_mid(p, q, offset_px):
            mid = 0.5 * (p + q)
            vec = mid - np.array([cx, cy])
            norm = np.linalg.norm(vec)
            if norm > 1e-3:
                mid = mid + (vec / norm) * offset_px
            return (int(mid[0]), int(mid[1]))

        off = int(28 * sc)
        # Kısa kenar etiketini her zaman üstteki kısa kenara koy (alttaki alan etiketiyle çakışmasın)
        short_edge = min(edges_pts[2:4], key=lambda pq: 0.5 * (pq[0][1] + pq[1][1]))
        draw_pill_label(out, f"{w_mm:.1f} mm", outside_mid(*edges_pts[0], off), sc,
                        text_color=(120, 210, 255) if is_ref else (120, 255, 150))
        draw_pill_label(out, f"{h_mm:.1f} mm", outside_mid(*short_edge, off), sc,
                        text_color=(120, 210, 255) if is_ref else (120, 255, 150))

        tag = f"REF | {area_mm2:.0f} mm2" if is_ref else f"#{i} | {area_mm2:.0f} mm2"
        bot_xy = (int(cx), int(box[:, 1].max()) + int(76 * sc))
        draw_pill_label(out, tag, bot_xy, sc * 0.95, text_color=(255, 220, 120))
        rows.append((i, is_ref, w_mm, h_mm, area_mm2))

    hud_text = f"Kalibrasyon: {px_per_mm:.2f} px/mm | Tespit: {len(cnts) - 1} nesne"
    draw_pill_label(out, hud_text, (int(240 * sc), int(30 * sc)), sc * 0.9,
                    text_color=(240, 240, 240), bg_color=(20, 25, 35))

    return {
        "result": out,
        "blurred": blurred,
        "edges": edges,
        "contours_img": contours_img,
        "cnts": cnts,
        "rows": rows,
        "px_per_mm": px_per_mm,
        "px_long": px_long,
        "px_short": px_short,
        "by_ratio": by_ratio,
    }


def process(path, debug=False, quiet=False):
    image = cv2.imread(path)
    if image is None:
        print(f"[HATA] Okunamadı: {path}")
        return None

    res = measure_image(image)
    if res is None:
        print(f"[HATA] {path}: yeterli nesne bulunamadı")
        return None

    os.makedirs(OUT_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0].replace(" ", "_")
    cv2.imwrite(os.path.join(OUT_DIR, f"{name}_olcum.jpg"), res["result"])
    if debug:
        cv2.imwrite(os.path.join(OUT_DIR, f"{name}_edges.jpg"), res["edges"])
        save_steps_figure(image, res["blurred"], res["edges"], res["cnts"], res["result"],
                          os.path.join(OUT_DIR, f"{name}_adimlar.jpg"))

    if quiet:
        return res["rows"]
    print(f"\n=== {os.path.basename(path)} ===")
    print(f"Referans: {'oran/şekil ile bulundu' if res['by_ratio'] else 'UYARI: oranla bulunamadı, en soldaki alındı'}"
          f" | {res['px_per_mm']:.3f} px/mm (uzun: {res['px_long']:.3f}, kısa: {res['px_short']:.3f})")
    print(f"{'No':>3} {'Tür':<6} {'En(mm)':>8} {'Boy(mm)':>8} {'Alan(mm2)':>10}")
    for i, is_ref, w, h, a in res["rows"]:
        print(f"{i:>3} {'REF' if is_ref else 'Nesne':<6} {w:>8.1f} {h:>8.1f} {a:>10.0f}")
    return res["rows"]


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
