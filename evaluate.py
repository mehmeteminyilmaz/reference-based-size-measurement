"""Ölçüm sonuçlarını gerçek değerlerle karşılaştırıp bağıl hata tablosu üretir.

Veri kaynakları:
  ground_truth.csv        Tek nesneli kareler (en büyük alanlı nesne gerçek değerle eşleşir)
  ground_truth_multi.csv  Çoklu nesneli kareler (nesneler boyutlarına göre eşleştirilir)

Kullanım:
    python evaluate.py                          # standart değerlendirme
    python evaluate.py --camera-height 250      # yükseklik düzeltmeli (kamera ~250 mm yukarıda)

ground_truth.csv içindeki isteğe bağlı `yukseklik_mm` sütunu nesnenin kalınlığıdır.
Düzeltme yalnızca --camera-height verilir ve satırda yükseklik varsa uygulanır.
Çıktı: terminal tablosu + outputs/hata_analizi.md
"""
import argparse
import csv
import os

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import main

MATCH_COST_LIMIT = 0.7  # eşleşen nesnelerin toplam göreceli boyut farkı bunu aşarsa aynı nesne sayılmaz


def _kategori(note):
    return "Kalın 3B" if "kalin" in (note or "").lower() else "İnce / Düz"


def _record(dosya, nesne, kategori, kaynak, gl, gw, o):
    el = abs(o[2] - gl) / gl * 100
    ew = abs(o[3] - gw) / gw * 100
    return {
        "Dosya": dosya, "Nesne": nesne, "Kategori": kategori, "Kaynak": kaynak,
        "Gerçek Boy (mm)": round(gl, 1), "Ölçülen Boy (mm)": round(o[2], 1), "Boy Hata (%)": round(el, 2),
        "Gerçek En (mm)": round(gw, 1), "Ölçülen En (mm)": round(o[3], 1), "En Hata (%)": round(ew, 2),
        "Ortalama Hata (%)": round(0.5 * (el + ew), 2), "Alan (mm²)": round(o[4], 0),
    }


def collect_records(camera_height_mm=0.0, **measure_kwargs):
    """Tüm gerçek-değer dosyaları için ölçüm yapıp kayıt listesi döndürür."""
    records = []
    if os.path.exists("ground_truth.csv"):
        with open("ground_truth.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if not r["gercek_boy_mm"]:
                    continue
                img = cv2.imread(os.path.join("images", r["dosya"]))
                if img is None:
                    print(f"[UYARI] Görsel okunamadı: {r['dosya']}")
                    continue
                h_obj = float(r.get("yukseklik_mm") or 0.0)
                res = main.measure_image(img, object_height_mm=h_obj,
                                         camera_height_mm=camera_height_mm, **measure_kwargs)
                objs = [x for x in (res["rows"] if res else []) if not x[1]]
                if not objs:
                    print(f"[UYARI] Nesne bulunamadı: {r['dosya']}")
                    continue
                o = max(objs, key=lambda x: x[4])  # en büyük alanlı nesne
                records.append(_record(r["dosya"], r["nesne"], _kategori(r.get("not")), "tek",
                                       float(r["gercek_boy_mm"]), float(r["gercek_en_mm"]), o))

    # Çoklu nesneli kareler: Macar algoritması ile ölçülen nesne <-> gerçek değer eşleşmesi
    if os.path.exists("ground_truth_multi.csv"):
        groups = {}
        with open("ground_truth_multi.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                groups.setdefault(r["dosya"], []).append(r)
        for dosya, gts in groups.items():
            img = cv2.imread(os.path.join("images", dosya))
            res = main.measure_image(img, **measure_kwargs) if img is not None else None
            objs = [x for x in (res["rows"] if res else []) if not x[1]]
            if not objs:
                print(f"[UYARI] Nesne bulunamadı: {dosya}")
                continue
            cost = np.zeros((len(objs), len(gts)))
            for i, o in enumerate(objs):
                for j, g in enumerate(gts):
                    gl, gw = float(g["gercek_boy_mm"]), float(g["gercek_en_mm"])
                    cost[i, j] = abs(o[2] - gl) / gl + abs(o[3] - gw) / gw
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] > MATCH_COST_LIMIT:
                    continue
                g = gts[j]
                records.append(_record(dosya, g["nesne"], _kategori(g.get("not")), "çoklu",
                                       float(g["gercek_boy_mm"]), float(g["gercek_en_mm"]), objs[i]))
    return records


def summarize(records):
    def mean_err(rs):
        e = [x for r in rs for x in (r["Boy Hata (%)"], r["En Hata (%)"])]
        return sum(e) / len(e) if e else 0.0

    thin = [r for r in records if r["Kategori"] == "İnce / Düz"]
    thick = [r for r in records if r["Kategori"] == "Kalın 3B"]
    return {"thin": mean_err(thin), "thick": mean_err(thick), "all": mean_err(records),
            "n": len(records), "n_thin": len(thin), "n_thick": len(thick),
            "n_images": len({r["Dosya"] for r in records})}


def evaluate(camera_height_mm=0.0, quiet=False):
    records = collect_records(camera_height_mm)
    lines = ["| Nesne | Gerçek Boy | Ölçülen Boy | Hata % | Gerçek En | Ölçülen En | Hata % |",
             "|---|---|---|---|---|---|---|"]
    for r in records:
        lines.append(f"| {r['Nesne']} | {r['Gerçek Boy (mm)']:.1f} | {r['Ölçülen Boy (mm)']:.1f} | "
                     f"{r['Boy Hata (%)']:.1f} | {r['Gerçek En (mm)']:.1f} | {r['Ölçülen En (mm)']:.1f} | "
                     f"{r['En Hata (%)']:.1f} |")
    s = summarize(records)
    lines += ["",
              f"İnce/düz nesneler ({s['n_thin']}) ortalama hata: {s['thin']:.1f} %",
              f"Kalın 3B nesneler ({s['n_thick']}) ortalama hata: {s['thick']:.1f} %",
              f"Genel ortalama bağıl hata ({s['n']} nesne, {s['n_images']} fotoğraf): {s['all']:.1f} %"]
    text = "\n".join(lines)
    if not quiet:
        print("\n" + text)
    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "hata_analizi.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-height", type=float, default=0.0,
                    help="Kameranın zemine uzaklığı (mm). Verilirse yükseklik düzeltmesi uygulanır.")
    args = ap.parse_args()
    evaluate(args.camera_height)
