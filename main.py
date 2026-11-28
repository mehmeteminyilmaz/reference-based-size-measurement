"""
Temassız Boyut ve Alan Ölçüm Sistemi - Ana Modül (main.py)

Görüntü İşleme Hattı (6 Aşama):
1. Ön İşleme (Gri tonlama + Gaussian Blur)
2. Kenar Tespiti ve Morfolojik İyileştirme (Canny + Dilate + Erode)
3. Kontur Tespiti ve Soldan Sağa Sıralama
4. Kalibrasyon (Referans Kart: 85.6 x 54.0 mm -> Piksel/mm Oranı)
5. Geometrik Ölçüm (minAreaRect + Öklid Mesafesi -> En, Boy, Alan)
6. Görselleştirme ve Raporlama (outputs/ klasörüne kayıt ve terminal çıktısı)
"""

# Standart kimlik / kredi kartı boyutları (mm)
REF_CARD_WIDTH_MM = 85.6
REF_CARD_HEIGHT_MM = 54.0


def main() -> None:
    print("Proje iskeleti hazır. Ölçüm algoritması bu dosyaya eklenecek.")


if __name__ == "__main__":
    main()
