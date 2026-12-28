import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

print("📊 Otopark Verileri 3 Kategori İçin Analiz Ediliyor...\n")

# ==========================================
# 1. VERİYİ OKUMA VE HAZIRLIK
# ==========================================
df = pd.read_csv('otopark_optimizasyon_verisi.csv')
X = df[['Alan_m2']]

# ==========================================
# 2. MAKİNE ÖĞRENMESİ: K-MEANS (3 KÜME)
# ==========================================
# Bu sefer n_clusters=3 diyerek Küçük, Standart ve Büyük ayrımını yapıyoruz
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Kume'] = kmeans.fit_predict(X)

# Kümelerin merkezlerini bul ve sırala (En küçük alandan en büyük alana doğru)
merkezler = kmeans.cluster_centers_.flatten()
sirali_indeksler = np.argsort(merkezler)

kucuk_id = sirali_indeksler[0]
standart_id = sirali_indeksler[1]
buyuk_id = sirali_indeksler[2]

# Veri setine net etiketler ekle
def etiketle(x):
    if x == kucuk_id: return 'Küçük Park Yeri'
    elif x == standart_id: return 'Standart Park Yeri'
    else: return 'Büyük Park Yeri'

df['Optimizasyon_Sinifi'] = df['Kume'].apply(etiketle)

# Oranları hesapla
toplam_arac = len(df)
kucuk_oran = len(df[df['Kume'] == kucuk_id]) / toplam_arac
standart_oran = len(df[df['Kume'] == standart_id]) / toplam_arac
buyuk_oran = len(df[df['Kume'] == buyuk_id]) / toplam_arac

# ==========================================
# 3. MÜHENDİSLİK RAPORU (X, Y, Z DAĞILIMI)
# ==========================================
# Varsayım: Otoparkın mevcut fiziksel alanı 100 standart araçlık (100 * 12 m2 = 1200 m2)
# Yeni park boyutları: Küçük=8 m2, Standart=12 m2, Büyük=15 m2
toplam_fiziksel_alan = 1200 
ortalama_arac_alani = (kucuk_oran * 8) + (standart_oran * 12) + (buyuk_oran * 15)

# 1200 m2'lik alana bu yeni oranlarla toplam kaç araç sığar?
yeni_kapasite = int(toplam_fiziksel_alan / ortalama_arac_alani)

# Yeni kapasiteyi oranlara göre dağıt (Senin istediğin X, Y, Z formatı)
kucuk_park_yeri = int(round(yeni_kapasite * kucuk_oran))
standart_park_yeri = int(round(yeni_kapasite * standart_oran))
buyuk_park_yeri = int(round(yeni_kapasite * buyuk_oran))

# Yuvarlamalardan doğan 1-2 araçlık farkı düzeltmek için (Sağlama)
fark = yeni_kapasite - (kucuk_park_yeri + standart_park_yeri + buyuk_park_yeri)
standart_park_yeri += fark 

print("==================================================")
print(" 🚀 3'LÜ KATEGORİ YAPAY ZEKA OPTİMİZASYON RAPORU ")
print("==================================================")
print(f"Araç Dağılımı: Küçük %{kucuk_oran*100:.1f} | Standart %{standart_oran*100:.1f} | Büyük %{buyuk_oran*100:.1f}")
print("--------------------------------------------------")
print("MEVCUT DURUM:")
print("Toplam Kapasite: 100 Araç (Tümü Standart 12 m2)")
print("--------------------------------------------------")
print("YAPAY ZEKA FİZİKSEL DAĞILIM TAVSİYESİ:")
print(f"Küçük Park Yeri (Z)    = {kucuk_park_yeri} adet (8 m2'den)")
print(f"Standart Park Yeri (Y) = {standart_park_yeri} adet (12 m2'den)")
print(f"Büyük Park Yeri (X)    = {buyuk_park_yeri} adet (15 m2'den)")
print("--------------------------------------------------")
print(f"YENİ TOPLAM KAPASİTE   = {yeni_kapasite} Araç")
print(f"Kapasite Artışı        = %{((yeni_kapasite - 100) / 100) * 100:.1f}")
print("==================================================\n")

# ==========================================
# 4. GÖRSELLEŞTİRME (3 KÜMELİ YENİ GRAFİK)
# ==========================================
plt.figure(figsize=(10, 6))
renkler = {'Küçük Park Yeri': 'blue', 'Standart Park Yeri': 'green', 'Büyük Park Yeri': 'red'}
sns.scatterplot(data=df, x=df.index, y='Alan_m2', hue='Optimizasyon_Sinifi', palette=renkler, alpha=0.6)

plt.axhline(y=merkezler[kucuk_id], color='blue', linestyle='--', label='Küçük Araç Ort.')
plt.axhline(y=merkezler[standart_id], color='green', linestyle='--', label='Standart Araç Ort.')
plt.axhline(y=merkezler[buyuk_id], color='red', linestyle='--', label='Büyük Araç Ort.')

plt.title("Araç Yüzey Alanlarına Göre 3'lü Makine Öğrenmesi (K-Means) Kümelemesi")
plt.xlabel("Giriş Yapan Araçlar (Sıra)")
plt.ylabel("Araç Yüzey Alanı (m2)")
plt.legend()
plt.tight_layout()
plt.savefig('ml_optimizasyon_grafigi_3lu.png')
print("📈 'ml_optimizasyon_grafigi_3lu.png' başarıyla kaydedildi!")