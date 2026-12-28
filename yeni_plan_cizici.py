import cv2
import numpy as np

# 1. Boş bir asfalt zemin (Koyu Gri) oluşturalım
# Genişlik: 1200, Yükseklik: 800
img = np.zeros((800, 1200, 3), dtype=np.uint8)
img[:] = (30, 30, 30) # Asfalt rengi

# 2. Üst Başlık Ekleme
cv2.putText(img, "YAPAY ZEKA ILE OPTIMIZE EDILMIS OTOPARK PLANI (YENI KAPASITE: 102 ARAC)", 
            (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

# 3. K-Means Sonuçlarımız (Senin verilerin)
veriler = {
    "Kucuk": {"adet": 31, "renk": (255, 200, 0), "genislik": 35, "etiket": "Kucuk (8m2)"},   # Açık Mavi
    "Standart": {"adet": 38, "renk": (0, 255, 0), "genislik": 50, "etiket": "Standart (12m2)"}, # Yeşil
    "Buyuk": {"adet": 33, "renk": (0, 100, 255), "genislik": 70, "etiket": "Buyuk (15m2)"}   # Turuncu
}

# 4. Çizim Parametreleri
baslangic_x = 50
baslangic_y = 100
satir_yuksekligi = 120
aradaki_bosluk = 5
mevcut_x = baslangic_x
mevcut_y = baslangic_y

# 5. Araçları Ekrana Çizme Döngüsü
for tip, detay in veriler.items():
    for i in range(detay["adet"]):
        
        # Eğer sağ kenara çok yaklaştıysak alt satıra in
        if mevcut_x + detay["genislik"] > 1150:
            mevcut_x = baslangic_x
            mevcut_y += satir_yuksekligi
            
        # Park yerini çizen dikdörtgen
        cv2.rectangle(img, (mevcut_x, mevcut_y), 
                      (mevcut_x + detay["genislik"], mevcut_y + 100), 
                      detay["renk"], 2)
        
        mevcut_x += detay["genislik"] + aradaki_bosluk
        
# 6. Alt Kısma Lejant (Harita Açıklaması) Ekleme
lejant_y = 700
cv2.rectangle(img, (50, lejant_y), (80, lejant_y+30), veriler["Kucuk"]["renk"], -1)
cv2.putText(img, f"31 Adet Kucuk Arac Alani", (90, lejant_y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

cv2.rectangle(img, (350, lejant_y), (380, lejant_y+30), veriler["Standart"]["renk"], -1)
cv2.putText(img, f"38 Adet Standart Arac Alani", (390, lejant_y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

cv2.rectangle(img, (680, lejant_y), (710, lejant_y+30), veriler["Buyuk"]["renk"], -1)
cv2.putText(img, f"33 Adet SUV/Ticari Alani", (720, lejant_y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

# Resmi Kaydet ve Göster
cv2.imwrite("optimize_edilmis_otopark.png", img)
cv2.imshow("Optimize Plan", img)
cv2.waitKey(0)
cv2.destroyAllWindows()