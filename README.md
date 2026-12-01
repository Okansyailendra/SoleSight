# SoleSight — Deteksi Kerapian Rak Sandal & Sepatu

Aplikasi web untuk mengklasifikasikan kerapian rak sandal/sepatu (`Rapi` vs `Berantakan`) dengan fitur perpindahan model (**Ensemble Soft Voting** dan **YOLOv8n-cls**) serta dua mode input (**Upload Gambar** dan **Kamera Real-Time**).

## Fitur Utama
- **Model Switcher**: Pindah antara **Ensemble (Soft Voting)** (`Extra Trees`, `Random Forest`, `SVM RBF`, `Gradient Boosting`), **YOLOv8n-cls**, atau **Bandingkan Keduanya**.
- **Upload Gambar & Quick Test Samples**: Mendukung `JPG`, `PNG`, `WEBP`, dan `HEIC` beserta 4 sampel uji instan dari dataset.
- **Visualisasi Proses Citra (Ensemble)**: Toggle overlay `Asli`, `Tepi & Garis (Canny/Hough)`, dan `Kontur Objek`.
- **Deteksi Kamera Real-Time**: Live HUD overlay, pengaturan interval deteksi (`200 ms`, `500 ms`, `1000 ms`), slider ambang ragu-ragu (`Uncertain Threshold`), dan pengambilan snapshot.
- **Info & Benchmark Model**: Ringkasan metrik evaluasi uji dan arsitektur kedua model.

## Cara Menjalankan
```bash
cd /home/kannz/Documents/Deteksi_Kerapian_Sandal_Sepatu
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Kemudian buka `http://127.0.0.1:8000` di browser.
