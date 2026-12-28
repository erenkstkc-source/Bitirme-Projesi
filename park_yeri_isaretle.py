import cv2
import pickle

# Yeni resme göre tahmini kutu boyutları (Büyük/küçük gelirse buradaki sayıları değiştirebilirsin)
width, height = 30, 60 

try:
    with open('CarParkPos', 'rb') as f:
        posList = pickle.load(f)
except:
    posList = []

def mouseClick(events, x, y, flags, params):
    if events == cv2.EVENT_LBUTTONDOWN:
        posList.append((x, y)) # Sol tık ile ekle
    if events == cv2.EVENT_RBUTTONDOWN:
        for i, pos in enumerate(posList):
            x1, y1 = pos
            if x1 < x < x1 + width and y1 < y < y1 + height:
                posList.pop(i) # Sağ tık ile sil

    with open('CarParkPos', 'wb') as f:
        pickle.dump(posList, f)

while True:
    # Yeni resmimizin adını buraya yazdık
    img = cv2.imread('otopark_gercek.jpg') 
    
    for pos in posList:
        cv2.rectangle(img, pos, (pos[0] + width, pos[1] + height), (255, 0, 255), 2)

    cv2.imshow("Gercek Otopark - Park Yeri Isaretleme", img)
    cv2.setMouseCallback("Gercek Otopark - Park Yeri Isaretleme", mouseClick)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()