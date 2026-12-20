"""Ölçüm sonuçlarını ground_truth.csv ile karşılaştırıp bağıl hata tablosu üretir.

Kullanım: python evaluate.py   ->  terminal tablosu + outputs/hata_analizi.md
"""
import csv
import os

import main


def main_eval():
    lines = ["| Nesne | Gerçek Boy | Ölçülen Boy | Hata % | Gerçek En | Ölçülen En | Hata % |",
             "|---|---|---|---|---|---|---|"]
    errs, thin_errs, thick_errs = [], [], []
    with open("ground_truth.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["gercek_boy_mm"]:
                continue
            rows = main.process(os.path.join("images", r["dosya"]))
            objs = [x for x in rows or [] if not x[1]]
            if not objs:
                continue
            o = max(objs, key=lambda x: x[4])  # en büyük alanlı nesne
            gl, gw = float(r["gercek_boy_mm"]), float(r["gercek_en_mm"])
            el = abs(o[2] - gl) / gl * 100
            ew = abs(o[3] - gw) / gw * 100
            errs += [el, ew]
            if "kalin" in r.get("not", "").lower():
                thick_errs += [el, ew]
            else:
                thin_errs += [el, ew]
            lines.append(f"| {r['nesne']} | {gl:.1f} | {o[2]:.1f} | {el:.1f} | "
                         f"{gw:.1f} | {o[3]:.1f} | {ew:.1f} |")
    lines.append("")
    if thin_errs:
        lines.append(f"İnce/düz nesneler ortalama hata: {sum(thin_errs)/len(thin_errs):.1f} %")
    if thick_errs:
        lines.append(f"Kalın 3B nesneler ortalama hata: {sum(thick_errs)/len(thick_errs):.1f} %")
    lines.append(f"Genel ortalama bağıl hata: {sum(errs)/len(errs):.1f} %")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join("outputs", "hata_analizi.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main_eval()
