# Cara menjalankan dashboard

## Yang perlu diinstal
1. Python 3.11 atau lebih baru (python.org). Di Windows, centang "Add python.exe to PATH".
2. Visual Studio Code (opsional, untuk membaca atau mengubah kode).
3. Browser (Chrome atau Edge).

## Langkah
1. Ekstrak zip ini ke sebuah folder.
2. Unduh "Bitcoin Historical Data" (mczielinski) dari Kaggle, lalu ekstrak.
3. Taruh btcusd_1-min_data.csv di folder yang sama dengan app.py.
4. Windows: klik dua kali jalankan.bat.
   Mac/Linux: python3 -m pip install -r requirements.txt, lalu python3 -m streamlit run app.py
5. Dashboard terbuka di http://localhost:8501. Pemuatan pertama lebih lama.

## Isi dashboard
- Deskriptif: KPI, grafik harga dan volume, ringkasan tahunan, statistik, return bulanan.
- Diagnostik: korelasi, volume vs gejolak, perbandingan kelompok, hari paling ekstrem.
- Prediktif: baseline, Ridge, Random Forest; MAE, RMSE, MAPE, R2, akurasi arah.
- Kognitif: rekomendasi dan chatbot berbasis aturan (bukan model AI generatif).
