import cv2
import numpy as np
import streamlit as st
import pickle
import re
import sqlite3
from datetime import datetime
from PIL import Image
from ultralytics import YOLO

# ==========================================
# 1. STREAMLIT HAFIZA VE VERİTABANI BAŞLATMA
# ==========================================
def init_db():
    conn = sqlite3.connect('otopark_veri_sistemi.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS park_kayitlari (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plaka TEXT,
            hacim_skoru REAL,
            arac_tipi TEXT,
            park_yeri INTEGER,
            giris_saati TEXT,
            cikis_saati TEXT,
            durum TEXT
        )
    ''')
    conn.commit()
    conn.close()

# Sistem başlar başlamaz veritabanını hazırla
init_db()

# --- F5 (YENİLEME) ÇÖZÜMÜ: VERİTABANINDAN HAFIZAYI GERİ YÜKLE ---
if 'icerideki_araclar' not in st.session_state:
    st.session_state.icerideki_araclar = {}
    
    # Sayfa yenilendiğinde veritabanına bağlan ve durumu 'İçeride' olanları bul
    try:
        conn = sqlite3.connect('otopark_veri_sistemi.db')
        c = conn.cursor()
        c.execute("SELECT plaka, park_yeri, arac_tipi, giris_saati FROM park_kayitlari WHERE durum='İçeride'")
        aktif_kayitlar = c.fetchall()
        
        # Veritabanındaki araçları Streamlit hafızasına (Haritaya) geri yükle
        for kayit in aktif_kayitlar:
            db_plaka, db_park_yeri, db_arac_tipi, db_giris_saati = kayit
            
            # Zamanı metinden tekrar datetime formatına çevir (Süre hesabı bozulmasın diye)
            zaman_objesi = datetime.strptime(db_giris_saati, "%Y-%m-%d %H:%M:%S")
            
            st.session_state.icerideki_araclar[db_plaka] = {
                'spot_index': db_park_yeri,
                'giris_zaman': zaman_objesi,
                'arac_tipi': db_arac_tipi
            }
        conn.close()
    except Exception as e:
        print("Hafıza yüklenirken hata oluştu:", e)

# --- FOTOĞRAFI TEMİZLEMEK İÇİN ANAHTAR ---
if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0

def db_kayit_giris(plaka, hacim_skoru, arac_tipi, park_yeri):
    conn = sqlite3.connect('otopark_veri_sistemi.db')
    c = conn.cursor()
    su_an = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('''
        INSERT INTO park_kayitlari (plaka, hacim_skoru, arac_tipi, park_yeri, giris_saati, durum)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (plaka, hacim_skoru, arac_tipi, park_yeri, su_an, 'İçeride'))
    conn.commit()
    conn.close()

def db_kayit_cikis(plaka):
    conn = sqlite3.connect('otopark_veri_sistemi.db')
    c = conn.cursor()
    su_an = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('''
        UPDATE park_kayitlari 
        SET cikis_saati = ?, durum = 'Çıktı' 
        WHERE plaka = ? AND durum = 'İçeride'
    ''', (su_an, plaka))
    conn.commit()
    conn.close()

# ==========================================
# 2. YAPAY ZEKA MODELLERİNİ YÜKLEME
# ==========================================
@st.cache_resource
def load_models():
    yolo_plaka = YOLO('best.pt')   
    yolo_harf = YOLO('harf_modeli.pt') 
    yolo_arac = YOLO('yolov8n.pt') 
    return yolo_plaka, yolo_harf, yolo_arac

st.spinner("Yapay Zeka Modelleri Yükleniyor...")
plaka_modeli, harf_modeli, arac_modeli = load_models()

# ==========================================
# 3. ÖZEL YOLO OCR VE GÖRSEL HATA AYIKLAYICI
# ==========================================
def plaka_duzeltici(ham_plaka):
    temiz = "".join(c for c in ham_plaka if c.isalnum()).upper()
    if temiz.startswith("TR"): temiz = temiz[2:]
    if temiz.startswith("1TR") or temiz.startswith("ITR"): temiz = temiz[3:]
    
    while len(temiz) > 0 and temiz[0] not in "0123456789OISZB":
        temiz = temiz[1:]

    if len(temiz) >= 2:
        il_kodu = temiz[:2].translate(str.maketrans('OISZBG', '015286'))
        if il_kodu.startswith('9'): 
            il_kodu = '0' + il_kodu[1]
        temiz = il_kodu + temiz[2:]

    match = re.search(r'^([0-9]{2})([A-Z01258]{1,3}?)([0-9OQSGBZ]{2,4})$', temiz)
    
    if match:
        il = match.group(1)
        harfler = match.group(2).translate(str.maketrans('01258', 'OIZSB'))
        rakamlar = match.group(3).translate(str.maketrans('OQSGBZ', '005682'))
        return il + harfler + rakamlar
        
    return temiz

def plaka_oku_yolo(plaka_resmi):
    results = harf_modeli(plaka_resmi, verbose=False)
    harf_listesi = []
    debug_resmi = plaka_resmi.copy()
    
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0].item()
            cls_id = int(box.cls[0].item())
            karakter = harf_modeli.names[cls_id]
            
            if conf > 0.35: 
                merkez_x = (x1 + x2) / 2
                harf_listesi.append({'x': merkez_x, 'char': karakter, 'conf': conf})
                
                cv2.rectangle(debug_resmi, (x1, y1), (x2, y2), (0, 0, 255), 1)
                cv2.putText(debug_resmi, f"{karakter}({conf:.2f})", (x1, y1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    harf_listesi.sort(key=lambda item: item['x'])
    ham_okuma = "".join([h['char'] for h in harf_listesi])
    gercek_plaka = plaka_duzeltici(ham_okuma)
    
    return gercek_plaka, ham_okuma, debug_resmi

# ==========================================
# 4. ARAÇ BOYUTU TESPİT FONKSİYONU (EN-BOY ORANI TAKTİĞİ)
# ==========================================
def detect_vehicle_type(img):
    results = arac_modeli(img, verbose=False)
    vehicle_type = "Standart" 
    ekrana_yazilacak_deger = 0.0 
    
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])
            
            if class_id in [2, 5, 7] and conf > 0.6: 
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                genislik = x2 - x1
                yukseklik = y2 - y1
                ham_piksel_alani = genislik * yukseklik 
                
                if class_id in [5, 7]: 
                    return "Büyük", img[y1:y2, x1:x2], ham_piksel_alani
                    
                else: 
                    # --- MESAFEYİ YENEN SİHİR: EN-BOY ORANI ---
                    # Aracın genişliğini yüksekliğine bölüyoruz
                    en_boy_orani = genislik / yukseklik
                    ekrana_yazilacak_deger = en_boy_orani
                    
                    # Doblo, Caddy, SUV tarzı araçlar arkadan "Kare" gibidir. Oranları 1.0 ile 1.15 arasındadır.
                    # Sedan ve Hatchback'ler ise basıktır. Oranları 1.25 ile 1.50 arasındadır.
                    
                    if en_boy_orani < 1.10: 
                        vehicle_type = "Büyük" # Doblo gibi dik/kutu araçları yakaladık!
                        
                    # 2. Aşama: Hatchback / Kompakt Araçlar 
                    elif en_boy_orani <= 1.17:
                        vehicle_type = "Küçük"
                        
                    # 3. Aşama: Sedan / Geniş Araçlar 
                    else:
                        vehicle_type = "Standart"
                            
                return vehicle_type, img[y1:y2, x1:x2], ekrana_yazilacak_deger
                
    return vehicle_type, None, ekrana_yazilacak_deger

# ==========================================
# 5. OTOPARK KOORDİNAT VE DURUM FONKSİYONU
# ==========================================
posList = []
try:
    with open('CarParkPos', 'rb') as f:
        posList = pickle.load(f)
except:
    st.error("Koordinat dosyası (CarParkPos) bulunamadı!")

def get_parking_status(img):
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (3, 3), 1)
    imgThreshold = cv2.adaptiveThreshold(imgBlur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 16)
    imgMedian = cv2.medianBlur(imgThreshold, 5)
    kernel = np.ones((3, 3), np.uint8)
    imgDilate = cv2.dilate(imgMedian, kernel, iterations=1)

    bos_yerler_indeksleri = []
    dolu_indeksler = {data['spot_index']: (plaka, data['arac_tipi']) for plaka, data in st.session_state.icerideki_araclar.items()}

    spaceCounter = 0
    for i, pos in enumerate(posList):
        x, y, w, h = pos
        margin = 5
        
        if w > margin*2 and h > margin*2:
            imgCrop = imgDilate[y + margin : y + h - margin, x + margin : x + w - margin]
            count = cv2.countNonZero(imgCrop)
            alan = (w - margin * 2) * (h - margin * 2)
        else:
            imgCrop = imgDilate[y:y + h, x:x + w]
            count = cv2.countNonZero(imgCrop)
            alan = w * h

        if i in dolu_indeksler:
            color = (0, 0, 255)
            thickness = 2
            plaka, tip = dolu_indeksler[i]
            cv2.putText(img, f"{plaka}", (x, y + h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            cv2.putText(img, f"({tip})", (x, y + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        elif count < (alan * 0.20):
            color = (0, 255, 0)
            thickness = 3
            spaceCounter += 1
            bos_yerler_indeksleri.append(i)
        else:
            color = (0, 0, 255)
            thickness = 2

        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(img, f"P-{i}", (x + 2, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    
    return img, spaceCounter, len(posList), bos_yerler_indeksleri

# ==========================================
# 6. ANA ARAYÜZ (STREAMLIT) VE MODERN TASARIM
# ==========================================
st.set_page_config(layout="wide", page_title="AI Park | Akıllı Otopark", page_icon="🚘")

# --- ÖZEL CSS TASARIM ENJEKSİYONU ---
st.markdown("""
<style>
    /* Arka planı hafif lacivert/koyu gri yaparak fütüristik bir hava katalım */
    .stApp {
        background-color: #0E1117;
    }
    
    /* Ana Başlık Tasarımı (Gradient Renk Geçişi) */
    .ana-baslik {
        background: linear-gradient(90deg, #1E3A8A 0%, #3B82F6 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
        margin-bottom: 30px;
    }
    
    /* Metrik (Mevcut Boş Yer) Kartını Neonlaştırma */
    [data-testid="stMetricValue"] {
        font-size: 4rem !important;
        color: #10B981 !important; /* Parlak Zümrüt Yeşili */
        text-shadow: 0px 0px 10px rgba(16, 185, 129, 0.4);
        font-weight: 800;
    }
    [data-testid="stMetricLabel"] {
        font-size: 1.2rem !important;
        color: #A1A1AA !important;
    }
    
    /* Butonlara Hover (Üzerine Gelince Parlama) Efekti */
    .stButton>button {
        background-color: #3B82F6;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #2563EB;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.5);
        transform: translateY(-2px);
    }
    
    /* Fotoğraf Yükleme Alanını Kesik Çizgili ve Renkli Yapma */
    [data-testid="stFileUploadDropzone"] {
        border: 2px dashed #3B82F6;
        border-radius: 15px;
        background-color: rgba(59, 130, 246, 0.05);
        transition: all 0.3s ease;
    }
    [data-testid="stFileUploadDropzone"]:hover {
        background-color: rgba(59, 130, 246, 0.1);
        border-color: #60A5FA;
    }
    
    /* Alt Başlıkları Şıklaştırma */
    h3 {
        color: #E4E4E7 !important;
        border-bottom: 2px solid #3B82F6;
        padding-bottom: 10px;
        margin-bottom: 20px;
    }
</style>

<div class="ana-baslik">
    <h1 style="margin:0; font-size: 2.5rem;">🚘 AI PARK</h1>
    <p style="margin:0; font-size: 1.2rem; opacity: 0.9;">Yapay Zeka Destekli Otonom Otopark ve Kapasite Optimizasyon Sistemi</p>
</div>
""", unsafe_allow_html=True)
# --- CSS BİTİŞ ---



col1, col2 = st.columns([7, 3])

img_otopark = cv2.imread('kusbakisi_otopark.png')
bos_yerler = []

if img_otopark is not None and posList:
    processed_img, bos_yer, toplam_yer, bos_yerler = get_parking_status(img_otopark.copy())
else:
    img_otopark = np.ones((600, 800, 3), dtype=np.uint8) * 100
    processed_img, bos_yer, toplam_yer, bos_yerler = img_otopark, 0, 0, []

with col1:
    st.subheader("📷 Otopark Canlı Kamera Görünümü")
    processed_img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
    st.image(processed_img_rgb, use_container_width=True)

with col2:
    st.subheader("📊 Sistem Özeti")
    col_m1, col_m2 = st.columns(2)
    col_m1.metric(label="Mevcut Boş Yer", value=f"{bos_yer} / {toplam_yer if toplam_yer > 0 else 1}")
    
    st.markdown("---")
    st.subheader("🚧 Giriş / Çıkış Kapısı")
    
    # --- FOTOĞRAF YÜKLEYİCİYE KEY EKLENDİ ---
    uploaded_file = st.file_uploader("Bütün bir araç fotoğrafını yükleyin", type=['jpg', 'png', 'jpeg'], key=f"uploader_{st.session_state.uploader_key}")
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        st.image(image, caption="Taranan Araç", use_container_width=True)
        
        with st.spinner("Yapay Zeka aracı ve plakayı analiz ediyor..."):
            
            # AŞAMA 1: Araç Türünü ve Hacim Skorunu Bul
            arac_tipi, arac_crop, hacim_skoru = detect_vehicle_type(img_bgr)
            st.info(f"🔮 **YOLO Araç Tespiti:** {arac_tipi}")

            gercek_plaka = ""
            
            # AŞAMA 2: Plakayı Bul
            plaka_sonuclari = plaka_modeli(img_bgr, verbose=False)
            
            for r in plaka_sonuclari:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    pad = 3
                    h_img, w_img = img_bgr.shape[:2]
                    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
                    x2, y2 = min(w_img, x2 + pad), min(h_img, y2 + pad)
                    
                    plaka_crop = img_bgr[y1:y2, x1:x2]
                    
                    gercek_plaka, ham_okuma, debug_resmi = plaka_oku_yolo(plaka_crop)
                    
                    st.image(cv2.cvtColor(debug_resmi, cv2.COLOR_BGR2RGB), caption=f"Yapay Zeka Gözü (Ham Okuma: {ham_okuma})", width=350)
                    break 

            if gercek_plaka:
                st.success(f"🔍 **Sonuç (Filtrelenmiş):** {gercek_plaka}")
            else:
                st.error("🔴 Özel modelimiz resimde plaka veya harf tespit edemedi!")

            # ==========================================
            # AŞAMA 4: GİRİŞ / ÇIKIŞ YÖNLENDİRME VE DB KAYIT
            # ==========================================
            if gercek_plaka:
                # ÇIKIŞ YAPAN ARAÇ KONTROLÜ
                if gercek_plaka in st.session_state.icerideki_araclar:
                    giris_bilgisi = st.session_state.icerideki_araclar[gercek_plaka]
                    kalinan_sure = datetime.now() - giris_bilgisi['giris_zaman']
                    saniye = int(kalinan_sure.total_seconds())
                    
                    st.warning("🚪 Araç çıkış yapıyor.")
                    st.info(f"⏱️ **Süre:** {saniye} saniye. ✅ **Boşalan Yer:** P-{giris_bilgisi['spot_index']}")
                    
                    if st.button("Çıkışı Onayla", type="primary"):
                        db_kayit_cikis(gercek_plaka) # DB'de çıkış saatini güncelle
                        del st.session_state.icerideki_araclar[gercek_plaka] # Hafızadan sil
                        st.session_state.uploader_key += 1 # --- KEY DEĞİŞTİRİLDİ ---
                        st.rerun()
                
                # YENİ GİRİŞ YAPAN ARAÇ KONTROLÜ
                else:
                    st.success("🟢 Giriş uygun.")
                    
                    if len(bos_yerler) > 0:
                        # YENİ VİZYON: Hiçbir ayrım yok, ilk boş standart yeri ver!
                        hedef_yer_index = bos_yerler[0] 
                        
                        st.info(f"📍 **Yönlendirilen Yer:** P-{hedef_yer_index} (Standart Alan)")
                        st.info(f"📊 **Arka Plan Verisi (Sessiz Kayıt):** Hacim Skoru {hacim_skoru:.2f}")

                        if st.button("Girişi Onayla", type="primary"):
                            # 1. Veritabanına kalıcı kayıt at
                            db_kayit_giris(gercek_plaka, hacim_skoru, arac_tipi, hedef_yer_index)
                            
                            # 2. Arayüzün (Kameranın) çizim yapabilmesi için geçici hafızaya al
                            st.session_state.icerideki_araclar[gercek_plaka] = {
                                'spot_index': hedef_yer_index,
                                'giris_zaman': datetime.now(),
                                'arac_tipi': arac_tipi
                            }
                            st.session_state.uploader_key += 1 # --- KEY DEĞİŞTİRİLDİ ---
                            st.rerun()
                    else: 
                        st.error("🔴 Otopark tamamen dolu!")