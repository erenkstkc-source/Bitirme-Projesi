import sqlite3
import pandas as pd

# Veritabanına bağlan
conn = sqlite3.connect('otopark_veri_sistemi.db')

# Tüm tabloyu oku
df = pd.read_sql_query("SELECT * FROM park_kayitlari", conn)

# CSV olarak kaydet
df.to_csv('gercek_otopark_verileri.csv', index=False)

conn.close()
print("Gerçek veriler 'gercek_otopark_verileri.csv' adıyla kaydedildi!")