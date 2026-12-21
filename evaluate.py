"""Ölçüm sonuçlarını ground_truth.csv ile karşılaştırıp bağıl hata tablosu üretir.

Kullanım:
    python evaluate.py                          # standart değerlendirme
    python evaluate.py --camera-height 250      # yükseklik düzeltmeli (kamera ~250 mm yukarıda)

ground_truth.csv içindeki isteğe bağlı `yukseklik_mm` sütunu, nesnenin kalınlığıdır.
Düzeltme yalnızca --camera-height verilir ve satırda yükseklik varsa uygulanır.
Çıktı: terminal tablosu + outputs/hata_analizi.md
"""
import argparse
import csv
import os

import cv2

import main


def evaluate(camera_height_mm=0.0, quiet=False):
    lines = ["| Nesne | Gerçek Boy | Ölçülen Boy | Hata % | Gerçek En | Ölçülen En | Hata % |",
             "|---|---|---|---|---|---|---|"]
    errs, thin_errs, thick_errs = [], [], []
    with open("ground_truth.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["gercek_boy_mm"]:
                continue
            img = cv2.imread(os.path.join("images", r["dosya"]))
            if img is None:
                print(f"[UYARI] Görsel okunamadı: {r['dosya']}")
                continue
            h_obj = float(r.get("yukseklik_mm") or 0.0)
            res = main.measure_image(img, object_height_mm=h_obj, camera_height_mm=camera_height_mm)
            objs = [x for x in (res["rows"] if res else []) if not x[1]]
            if not objs:
                print(f"[UYARI] Nesne bulunamadı: {r['dosya']}")
                continue
            o = max(objs, key=lambda x: x[4])  # en büyük alanlı nesne
            gl, gw = float(r["gercek_boy_mm"]), float(r["gercek_en_mm"])
            el = abs(o[2] - gl) / gl * 100
            ew = abs(o[3] - gw) / gw * 100
            errs += [el, ew]
            (thick_errs if "kalin" in r.get("not", "").lower() else thin_errs).extend([el, ew])
            lines.append(f"| {r['nesne']} | {gl:.1f} | {o[2]:.1f} | {el:.1f} | "
                         f"{gw:.1f} | {o[3]:.1f} | {ew:.1f} |")
    lines.append("")
    if thin_errs:
        lines.append(f"İnce/düz nesneler ortalama hata: {sum(thin_errs)/len(thin_errs):.1f} %")
    if thick_errs:
        lines.append(f"Kalın 3B nesneler ortalama hata: {sum(thick_errs)/len(thick_errs):.1f} %")
    lines.append(f"Genel ortalama bağıl hata: {sum(errs)/len(errs):.1f} %")
    text = "\n".join(lines)
    if not quiet:
        print("\n" + text)
    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "hata_analizi.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return {
        "thin": sum(thin_errs) / len(thin_errs) if thin_errs else 0.0,
        "thick": sum(thick_errs) / len(thick_errs) if thick_errs else 0.0,
        "all": sum(errs) / len(errs) if errs else 0.0,
        "n": len(errs) // 2,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-height", type=float, default=0.0,
                    help="Kameranın zemine uzaklığı (mm). Verilirse yükseklik düzeltmesi uygulanır.")
    args = ap.parse_args()
    evaluate(args.camera_height)
