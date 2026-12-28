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

init_db()

if 'icerideki_araclar' not in st.session_state:
    st.session_state.icerideki_araclar = {}
    try:
        conn = sqlite3.connect('otopark_veri_sistemi.db')
        c = conn.cursor()
        c.execute("SELECT plaka, park_yeri, arac_tipi, giris_saati FROM park_kayitlari WHERE durum='İçeride'")
        aktif_kayitlar = c.fetchall()
        for kayit in aktif_kayitlar:
            db_plaka, db_park_yeri, db_arac_tipi, db_giris_saati = kayit
            zaman_objesi = datetime.strptime(db_giris_saati, "%Y-%m-%d %H:%M:%S")
            st.session_state.icerideki_araclar[db_plaka] = {
                'spot_index': db_park_yeri,
                'giris_zaman': zaman_objesi,
                'arac_tipi': db_arac_tipi
            }
        conn.close()
    except Exception as e:
        pass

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
# 5. YENİ: DİNAMİK ALAN HARİTASI VE OTOPARK DURUMU
# ==========================================
posList = []
try:
    with open('CarParkPos', 'rb') as f:
        posList = pickle.load(f)
except:
    st.error("Koordinat dosyası (CarParkPos) bulunamadı!")

# Otopark alanlarının tiplerini dağıtan fonksiyon (%31, %38, %31 oranlarına göre)
def get_spot_type(index, total_spots):
    kucuk_limit = int(total_spots * 0.31)
    standart_limit = kucuk_limit + int(total_spots * 0.38)
    if index < kucuk_limit:
        return "Küçük"
    elif index < standart_limit:
        return "Standart"
    else:
        return "Büyük"

def get_parking_status(img):
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (3, 3), 1)
    imgThreshold = cv2.adaptiveThreshold(imgBlur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 16)
    imgMedian = cv2.medianBlur(imgThreshold, 5)
    kernel = np.ones((3, 3), np.uint8)
    imgDilate = cv2.dilate(imgMedian, kernel, iterations=1)

    # 3 Farklı sınıf için boş yerleri tutan liste
    bos_yerler = {"Küçük": [], "Standart": [], "Büyük": []}
    dolu_indeksler = {data['spot_index']: (plaka, data['arac_tipi']) for plaka, data in st.session_state.icerideki_araclar.items()}
    spaceCounter = 0
    
    for i, pos in enumerate(posList):
        x, y, w, h = pos
        margin = 5
        spot_type = get_spot_type(i, len(posList))
        
        if w > margin*2 and h > margin*2:
            imgCrop = imgDilate[y + margin : y + h - margin, x + margin : x + w - margin]
            alan = (w - margin * 2) * (h - margin * 2)
        else:
            imgCrop = imgDilate[y:y + h, x:x + w]
            alan = w * h
        count = cv2.countNonZero(imgCrop)

        # Park Yeri Tiplerine Göre Renkler (BGR)
        color_map = {
            "Küçük": (255, 200, 0),     # Açık Mavi
            "Standart": (0, 255, 0),    # Yeşil
            "Büyük": (0, 100, 255)      # Turuncu
        }

        if i in dolu_indeksler:
            color = (0, 0, 255) # Kırmızı (Dolu)
            thickness = 2
            plaka, tip = dolu_indeksler[i]
            cv2.putText(img, f"{plaka}", (x, y + h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            cv2.putText(img, f"({tip})", (x, y + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        elif count < (alan * 0.20):
            color = color_map[spot_type] # Boşsa ait olduğu sınıfın rengini al
            thickness = 2
            spaceCounter += 1
            bos_yerler[spot_type].append(i)
        else:
            color = (0, 0, 255) # Kırmızı (Görüntü İşleme ile tespit edilen dolu)
            thickness = 2

        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
        # Kutunun içine park tipinin baş harfini (K, S, B) yazalım
        cv2.putText(img, f"P-{i} [{spot_type[0]}]", (x + 2, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    
    return img, spaceCounter, len(posList), bos_yerler

# ==========================================
# 6. ANA ARAYÜZ (STREAMLIT) VE MODERN TASARIM
# ==========================================
st.set_page_config(layout="wide", page_title="AI Park | Akıllı Otopark", page_icon="🚘")

st.markdown("""
<style>
    .stApp { background-color: #0E1117; }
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
    [data-testid="stMetricValue"] { font-size: 4rem !important; color: #10B981 !important; text-shadow: 0px 0px 10px rgba(16, 185, 129, 0.4); font-weight: 800; }
    [data-testid="stMetricLabel"] { font-size: 1.2rem !important; color: #A1A1AA !important; }
    .stButton>button { background-color: #3B82F6; color: white; border-radius: 8px; border: none; padding: 10px 24px; font-weight: 600; transition: all 0.3s ease; width: 100%; }
    .stButton>button:hover { background-color: #2563EB; box-shadow: 0 4px 15px rgba(59, 130, 246, 0.5); transform: translateY(-2px); }
    h3 { color: #E4E4E7 !important; border-bottom: 2px solid #3B82F6; padding-bottom: 10px; margin-bottom: 20px; }
</style>
<div class="ana-baslik">
    <h1 style="margin:0; font-size: 2.5rem;">🚘 AI PARK - FAZ 2 (OPTİMİZE EDİLMİŞ)</h1>
    <p style="margin:0; font-size: 1.2rem; opacity: 0.9;">Yapay Zeka Destekli Otonom Sınıflandırma ve Alan Eşleştirme</p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([7, 3])

img_otopark = cv2.imread('kusbakisi_otopark.png')
bos_yerler = {"Küçük": [], "Standart": [], "Büyük": []}

if img_otopark is not None and posList:
    processed_img, bos_yer, toplam_yer, bos_yerler = get_parking_status(img_otopark.copy())
else:
    img_otopark = np.ones((600, 800, 3), dtype=np.uint8) * 100
    processed_img, bos_yer, toplam_yer, bos_yerler = img_otopark, 0, 0, {"Küçük": [], "Standart": [], "Büyük": []}

with col1:
    st.subheader("📷 Optimize Edilmiş Canlı Harita")
    st.markdown("**Alan Renkleri:** 🟦 Küçük (8m2) | 🟩 Standart (12m2) | 🟧 Büyük (15m2)")
    processed_img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
    st.image(processed_img_rgb, use_container_width=True)

with col2:
    st.subheader("📊 Sistem Özeti")
    col_m1, col_m2 = st.columns(2)
    col_m1.metric(label="Mevcut Boş Yer", value=f"{bos_yer} / {toplam_yer if toplam_yer > 0 else 1}")
    
    st.markdown("---")
    st.subheader("🚧 Giriş / Çıkış Kapısı")
    
    uploaded_file = st.file_uploader("Bütün bir araç fotoğrafını yükleyin", type=['jpg', 'png', 'jpeg'], key=f"uploader_{st.session_state.uploader_key}")
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        st.image(image, caption="Taranan Araç", use_container_width=True)
        
        with st.spinner("Yapay Zeka analiz ediyor..."):
            arac_tipi, arac_crop, oransal_skor = detect_vehicle_type(img_bgr)
            st.info(f"🔮 **AI Araç Sınıfı:** {arac_tipi} (Oran: {oransal_skor:.2f})")

            gercek_plaka = ""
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
                    break 

            if gercek_plaka:
                st.success(f"🔍 **Tespit Edilen Plaka:** {gercek_plaka}")
                
                # --- ÇIKIŞ KONTROLÜ VE DİNAMİK FİYATLANDIRMA ---
                if gercek_plaka in st.session_state.icerideki_araclar:
                    giris_bilgisi = st.session_state.icerideki_araclar[gercek_plaka]
                    saniye = int((datetime.now() - giris_bilgisi['giris_zaman']).total_seconds())
                    
                    # 1. Park Edilen Yerin Tipini Bul
                    park_edilen_yer_index = giris_bilgisi['spot_index']
                    yer_tipi = get_spot_type(park_edilen_yer_index, len(posList))
                    
                    # 2. Dinamik Fiyat Tarifesi Belirleme
                    if yer_tipi == "Küçük":
                        saatlik_ucret = 5
                    elif yer_tipi == "Standart":
                        saatlik_ucret = 10
                    else: # Büyük
                        saatlik_ucret = 15
                        
                    # 3. Tutar Hesaplama (Asgari 1 Saat Ücreti Alınır)
                    # Saniyeyi saate çevirip yukarı yuvarlıyoruz (örn: 30 saniye = 1 saat, 3605 saniye = 2 saat)
                    kalinan_saat = max(1, (saniye // 3600) + 1)
                    toplam_tutar = kalinan_saat * saatlik_ucret
                    
                    st.warning("🚪 Araç Çıkış ve Ödeme Ekranı")
                    st.info(f"⏱️ **İçeride Kalınan Süre:** {saniye} saniye")
                    
                    # Şık bir fatura tasarımı
                    st.success(f"""
                    💳 **FATURA DETAYI**
                    * **Kullanılan Alan Tipi:** {yer_tipi} Park Yeri (P-{park_edilen_yer_index})
                    * **Uygulanan Tarife:** {saatlik_ucret} TL / Saat
                    * **ÖDENECEK TOPLAM TUTAR:** **{toplam_tutar} TL**
                    """)
                    
                    if st.button("Çıkışı Onayla ve Ödemeyi Al", type="primary"):
                        db_kayit_cikis(gercek_plaka)
                        del st.session_state.icerideki_araclar[gercek_plaka]
                        st.session_state.uploader_key += 1 
                        st.rerun()
                
                # --- GİRİŞ KONTROLÜ (AKILLI YÖNLENDİRME) ---
                else:
                    hedef_yer_index = None
                    uyari_mesaji = ""
                    
                    # 1. Tam Uyum (Kendi Sınıfı Boş Mu?)
                    if len(bos_yerler[arac_tipi]) > 0:
                        hedef_yer_index = bos_yerler[arac_tipi][0]
                        uyari_mesaji = f"📍 **Yönlendirilen Yer:** P-{hedef_yer_index} (TAM UYUM: {arac_tipi} Alan)"
                        st.success("🟢 Kendi boyut sınıfında yer bulundu.")
                    
                    # 2. Taşma Mantığı (Fallback)
                    else:
                        st.warning(f"⚠️ {arac_tipi} alanlar tamamen dolu. Alternatif aranıyor...")
                        if arac_tipi == "Küçük" and len(bos_yerler["Standart"]) > 0:
                            hedef_yer_index = bos_yerler["Standart"][0]
                            uyari_mesaji = f"📍 **Yönlendirilen Yer:** P-{hedef_yer_index} (Yükseltme: Standart Alan)"
                        elif arac_tipi == "Küçük" and len(bos_yerler["Büyük"]) > 0:
                            hedef_yer_index = bos_yerler["Büyük"][0]
                            uyari_mesaji = f"📍 **Yönlendirilen Yer:** P-{hedef_yer_index} (Acil Durum: Büyük Alan)"
                        elif arac_tipi == "Standart" and len(bos_yerler["Büyük"]) > 0:
                            hedef_yer_index = bos_yerler["Büyük"][0]
                            uyari_mesaji = f"📍 **Yönlendirilen Yer:** P-{hedef_yer_index} (Yükseltme: Büyük Alan)"
                    
                    if hedef_yer_index is not None:
                        st.info(uyari_mesaji)
                        if st.button("Girişi Onayla", type="primary"):
                            db_kayit_giris(gercek_plaka, oransal_skor, arac_tipi, hedef_yer_index)
                            st.session_state.icerideki_araclar[gercek_plaka] = {
                                'spot_index': hedef_yer_index,
                                'giris_zaman': datetime.now(),
                                'arac_tipi': arac_tipi
                            }
                            st.session_state.uploader_key += 1
                            st.rerun()
                    else: 
                        st.error("🔴 Otoparkta bu araç için sığabileceği hiçbir alan kalmadı!")
            else:
                st.error("🔴 Plaka okunamadı, lütfen tekrar deneyin.")

                