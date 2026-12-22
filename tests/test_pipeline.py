"""Otomatik regresyon testleri. Çalıştırma: python -m unittest discover -s tests -v

Gerçek fotoğraflar ve sentetik sahne üzerinde algoritmanın doğruluğunun
belirli eşiklerin altında kaldığını doğrular; böylece kod değişikliği sonrası
gerilemeler (regresyon) fark edilir.
"""
import os
import sys
import unittest

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaluate  # noqa: E402
import main  # noqa: E402
import sentetik_test  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        os.chdir(ROOT)

    def test_synthetic_accuracy(self):
        out = sentetik_test.run_synthetic_verification(save_outputs=False)
        self.assertLess(out["mean_error_pct"], 1.0)
        for r in out["report"]:
            self.assertLess(r["hata_alan"], 2.0, r["nesne"])

    def test_synthetic_rotation_invariance(self):
        errs = []
        for angle in (0, 20, 45, 70):
            out = sentetik_test.run_synthetic_verification(save_outputs=False, angle_deg=angle)
            errs.append(out["mean_error_pct"])
        self.assertLess(max(errs), 1.5)

    def test_reference_card_found_in_all_images(self):
        for name in sorted(os.listdir("images")):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            res = main.measure_image(cv2.imread(os.path.join("images", name)))
            self.assertIsNotNone(res, name)
            self.assertTrue(res["by_ratio"], f"{name}: referans kart oranla bulunamadı")
            self.assertGreaterEqual(len(res["rows"]), 2, name)

    def test_thin_object_mean_error(self):
        stats = evaluate.evaluate(quiet=True)
        self.assertGreaterEqual(stats["n_images"], 36)
        self.assertGreaterEqual(stats["n"], 39)
        self.assertLess(stats["thin"], 3.0)
        self.assertLess(stats["all"], 7.0)

    def test_multi_object_scene_finds_all_objects(self):
        res = main.measure_image(cv2.imread("images/34_coklu_euro_iskambil_para.jpeg"))
        self.assertEqual(len([r for r in res["rows"] if not r[1]]), 3)
        res = main.measure_image(cv2.imread("images/35_coklu_5tl_tombala_zimba.jpeg"))
        self.assertEqual(len([r for r in res["rows"] if not r[1]]), 3)

    def test_height_correction_reduces_error(self):
        img = cv2.imread("images/17_kalem_seti_duz.jpeg")
        base = main.measure_image(img)
        corr = main.measure_image(img, object_height_mm=20.0, camera_height_mm=250.0)
        b = [r for r in base["rows"] if not r[1]][0]
        c = [r for r in corr["rows"] if not r[1]][0]
        self.assertAlmostEqual(c[2] / b[2], (250.0 - 20.0) / 250.0, places=3)
        self.assertLess(abs(c[2] - 170.0), abs(b[2] - 170.0))


if __name__ == "__main__":
    unittest.main()
