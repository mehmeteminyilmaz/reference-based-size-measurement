"""
Sentetik Test Görseli Üretici ve Doğrulama Modülü (sentetik_test.py)

Gerçek fotoğraf çekmeyi beklemeden algoritmayı test etmek için:
- Beyaz bir zemin oluşturur.
- Sol tarafa 85.6 x 54.0 mm oranında sanal bir referans kart çizer.
- Sağ tarafa bilinen boyutlarda (düz ve açılı) test nesneleri yerleştirir.
- Görseli images/ klasörüne kaydeder.
"""


def generate_synthetic_image() -> None:
    print("Sentetik test görseli üretici iskeleti hazır.")


if __name__ == "__main__":
    generate_synthetic_image()
