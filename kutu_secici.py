import cv2
import pickle

posList = []
# Eğer önceden çizilmiş bir dosya varsa onu yükle (kaldığın yerden devam et)
try:
    with open('CarParkPos', 'rb') as f:
        posList = pickle.load(f)
except:
    pass

drawing = False
ix, iy = -1, -1

def mouseClick(event, x, y, flags, param):
    global ix, iy, drawing, posList
    
    # Sol Tık Basıldığında (Çizmeye Başla)
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        
    # Sol Tık Bırakıldığında (Kutuyu Bitir ve Kaydet)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        w = x - ix
        h = y - iy
        if w > 0 and h > 0:  # Sadece düzgün çizildiyse ekle
            posList.append((ix, iy, w, h))
        with open('CarParkPos', 'wb') as f:
            pickle.dump(posList, f)
            
    # Sağ Tık (Kutuyu Sil)
    elif event == cv2.EVENT_RBUTTONDOWN:
        for i, pos in enumerate(posList):
            px, py, pw, ph = pos
            if px < x < px + pw and py < y < py + ph:
                posList.pop(i) # Üzerine sağ tıklanan kutuyu sil
        with open('CarParkPos', 'wb') as f:
            pickle.dump(posList, f)

# OpenCV Penceresini Aç
cv2.namedWindow("100 Kutu Secici")
cv2.setMouseCallback("100 Kutu Secici", mouseClick)

while True:
    img = cv2.imread('kusbakisi_otopark.png')
    if img is None:
        print("Hata: sanal_otopark.png dosyası bulunamadı!")
        break
        
    # Çizilmiş olan tüm kutuları ekranda göster
    for i, pos in enumerate(posList):
        cv2.rectangle(img, (pos[0], pos[1]), (pos[0]+pos[2], pos[1]+pos[3]), (0, 255, 0), 2)
        cv2.putText(img, str(i+1), (pos[0], pos[1]+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,0), 1)
        
    cv2.imshow("100 Kutu Secici", img)
    
    # 'q' tuşuna basarak çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
        
cv2.destroyAllWindows()