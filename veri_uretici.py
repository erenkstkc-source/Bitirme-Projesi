import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# ==========================================
# 1. GERÇEK DÜNYA ARAÇ BOYUTLARI (Santimetre)
# ==========================================
arac_tipleri = {
    'Hatchback': {'uzunluk_mu': 400, 'uzunluk_sigma': 15, 'genislik_mu': 170, 'genislik_sigma': 5},
    'Sedan': {'uzunluk_mu': 460, 'uzunluk_sigma': 20, 'genislik_mu': 180, 'genislik_sigma': 5},
    'SUV': {'uzunluk_mu': 470, 'uzunluk_sigma': 25, 'genislik_mu': 185, 'genislik_sigma': 8}
}

# ==========================================
# 2. 1000 ARAÇLIK VERİ ÜRETİMİ
# ==========================================
veriler = []
baslangic_tarihi = datetime(2026, 4, 1) # Veriler 1 Nisan'dan itibaren başlasın

for i in range(1000):
    # Otoparka gelen araçların dağılımı (Örn: %30 Hatchback, %50 Sedan, %20 SUV)
    tip = random.choices(['Hatchback', 'Sedan', 'SUV'], weights=[30, 50, 20])[0]
    
    # İstatistiksel olarak (Normal Dağılım) gerçeğe çok yakın boyutlar üret
    uzunluk = np.random.normal(arac_tipleri[tip]['uzunluk_mu'], arac_tipleri[tip]['uzunluk_sigma'])
    genislik = np.random.normal(arac_tipleri[tip]['genislik_mu'], arac_tipleri[tip]['genislik_sigma'])
    
    # Araç alanını metrekare cinsinden hesapla
    alan_m2 = round((uzunluk * genislik) / 10000, 2)
    
    # Rastgele giriş zamanı ve kalınan süre (dakika) belirle
    giris_saati = baslangic_tarihi + timedelta(days=random.randint(0, 20), hours=random.randint(8, 20), minutes=random.randint(0, 59))
    kalinan_sure = int(np.random.normal(120, 45)) # Ortalama 2 saat kalıyorlar
    if kalinan_sure < 15: kalinan_sure = 15 # En az 15 dakika kalsın
    
    veriler.append({
        'Arac_Tipi': tip,
        'Uzunluk_cm': round(uzunluk, 1),
        'Genislik_cm': round(genislik, 1),
        'Alan_m2': alan_m2,
        'Giris_Zamani': giris_saati.strftime("%Y-%m-%d %H:%M"),
        'Kalinan_Sure_Dk': kalinan_sure
    })

# ==========================================
# 3. CSV DOSYASINA KAYDET
# ==========================================
df = pd.DataFrame(veriler)
df.to_csv('otopark_optimizasyon_verisi.csv', index=False)

print("🚀 1000 satırlık kusursuz 'otopark_optimizasyon_verisi.csv' dosyası başarıyla oluşturuldu!")
print("Artık Makine Öğrenmesi aşamasına geçmeye hazırız.")