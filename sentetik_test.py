"""
Sentetik (Sanal) Test Görseli Üretici ve Teorik Doğrulama Modülü (sentetik_test.py)

Kamera perspektifi, gölge ve yükseklik farkı olmadan algoritmanın teorik
doğruluğunu doğrulamak için bilinen piksel/mm ölçeğinde sanal bir sahne üretir:
  - Referans Kart: 85.6 x 54.0 mm (sol tarafta)
  - Düz Dikdörtgen: 100.0 x 60.0 mm
  - Eğik Dikdörtgen (35 derece): 80.0 x 40.0 mm
  - Daire (Çap 50.0 mm): 50.0 x 50.0 mm (Alan: 1963.5 mm²)

Kullanım:
    python sentetik_test.py
"""
import math
import os

import cv2
import numpy as np

import main

SCALE_PX_PER_MM = 6.0  # 1 mm = 6 piksel (1600x1100 tuval)

SYNTHETIC_GROUND_TRUTH = [
    {"ad": "Duz Dikdortgen", "boy_mm": 100.0, "en_mm": 60.0, "alan_mm2": 6000.0},
    {"ad": "Egik Dikdortgen (35°)", "boy_mm": 80.0, "en_mm": 40.0, "alan_mm2": 3200.0},
    {"ad": "Daire (Cap 50 mm)", "boy_mm": 50.0, "en_mm": 50.0, "alan_mm2": math.pi * 25.0 ** 2},
]


def _draw_rotated_rect(canvas, center_xy, w_mm, h_mm, angle_deg, color_bgr, scale=SCALE_PX_PER_MM):
    rect = (center_xy, (w_mm * scale, h_mm * scale), angle_deg)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillConvexPoly(canvas, box, color_bgr, lineType=cv2.LINE_AA)


def generate_synthetic_image(angle_deg=35.0, scale=SCALE_PX_PER_MM):
    """Sıfır gürültülü, kesin ölçekli sentetik test görseli (BGR) üretir."""
    canvas = np.full((1100, 1600, 3), (242, 244, 247), dtype=np.uint8)

    # 1. Referans Kart (sol tarafta, dikey: 54 x 85.6 mm)
    _draw_rotated_rect(canvas, (260, 550), 54.0, 85.6, 0.0, (60, 130, 40), scale=scale)

    # 2. Düz Dikdörtgen (100 x 60 mm) - orta üst
    _draw_rotated_rect(canvas, (760, 310), 100.0, 60.0, 0.0, (175, 85, 45), scale=scale)

    # 3. Eğik Dikdörtgen (80 x 40 mm, değişken açı) - orta alt
    _draw_rotated_rect(canvas, (820, 780), 80.0, 40.0, angle_deg, (45, 70, 180), scale=scale)

    # 4. Daire (Çap 50 mm -> yarıçap 25 mm) - sağ taraf
    radius_px = int(round(25.0 * scale))
    cv2.circle(canvas, (1320, 540), radius_px, (55, 55, 65), -1, lineType=cv2.LINE_AA)

    return canvas


def run_synthetic_verification(save_outputs=True, angle_deg=35.0, scale=SCALE_PX_PER_MM):
    img = generate_synthetic_image(angle_deg=angle_deg, scale=scale)
    res = main.measure_image(img)
    if res is None:
        raise RuntimeError("Sentetik görselde nesne tespiti başarısız oldu.")

    objs = [r for r in res["rows"] if not r[1]]
    gt_list = [
        {"ad": "Duz Dikdortgen", "boy_mm": 100.0, "en_mm": 60.0, "alan_mm2": 6000.0},
        {"ad": f"Egik Dikdortgen ({angle_deg:.0f}°)", "boy_mm": 80.0, "en_mm": 40.0, "alan_mm2": 3200.0},
        {"ad": "Daire (Cap 50 mm)", "boy_mm": 50.0, "en_mm": 50.0, "alan_mm2": math.pi * 25.0 ** 2},
    ]
    report = []
    errs = []
    for gt, obj in zip(gt_list, objs):
        _, _, m_boy, m_en, m_alan = obj
        err_boy = abs(m_boy - gt["boy_mm"]) / gt["boy_mm"] * 100.0
        err_en = abs(m_en - gt["en_mm"]) / gt["en_mm"] * 100.0
        err_alan = abs(m_alan - gt["alan_mm2"]) / gt["alan_mm2"] * 100.0
        errs.extend([err_boy, err_en])
        report.append({
            "nesne": gt["ad"],
            "gercek_boy": gt["boy_mm"],
            "olculen_boy": m_boy,
            "hata_boy": err_boy,
            "gercek_en": gt["en_mm"],
            "olculen_en": m_en,
            "hata_en": err_en,
            "gercek_alan": gt["alan_mm2"],
            "olculen_alan": m_alan,
            "hata_alan": err_alan,
        })

    if save_outputs:
        os.makedirs(main.OUT_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(main.OUT_DIR, "sentetik_orijinal.jpg"), img)
        cv2.imwrite(os.path.join(main.OUT_DIR, "sentetik_olcum.jpg"), res["result"])
        main.save_steps_figure(
            img, res["blurred"], res["edges"], res["cnts"], res["result"],
            os.path.join(main.OUT_DIR, "sentetik_adimlar.jpg"),
        )

    return {
        "image": img,
        "res": res,
        "report": report,
        "mean_error_pct": sum(errs) / len(errs) if errs else 0.0,
    }


if __name__ == "__main__":
    out = run_synthetic_verification(save_outputs=True)
    print(f"Sentetik Ölçek: Gerçek = {SCALE_PX_PER_MM:.3f} px/mm | "
          f"Hesaplanan = {out['res']['px_per_mm']:.3f} px/mm\n")
    print(f"{'Nesne':<24} {'Gerçek (mm)':>13} {'Ölçülen (mm)':>14} {'Boy %':>7} {'En %':>7} {'Alan %':>8}")
    print("-" * 78)
    for r in out["report"]:
        print(f"{r['nesne']:<24} {r['gercek_boy']:5.1f} x {r['gercek_en']:4.1f}  "
              f"{r['olculen_boy']:6.1f} x {r['olculen_en']:4.1f}  "
              f"{r['hata_boy']:6.2f} {r['hata_en']:6.2f} {r['hata_alan']:7.2f}")
    print(f"\nSentetik ortalama boyut hatası: {out['mean_error_pct']:.2f} %")
    print("Çıktılar kaydedildi: outputs/sentetik_olcum.jpg ve outputs/sentetik_adimlar.jpg")
