# SoleSight — Deteksi Kerapian Rak Sandal & Sepatu

Aplikasi web untuk mengklasifikasikan kerapian rak sandal/sepatu (`Rapi` vs `Berantakan`) dengan fitur perpindahan model (**Ensemble Soft Voting** dan **YOLOv8n-cls**) serta dua mode input (**Upload Gambar** dan **Kamera Real-Time**).

## Fitur Utama
- **Model Switcher**: Pindah antara **Ensemble (Soft Voting)** (`Extra Trees`, `Random Forest`, `SVM RBF`, `Gradient Boosting`), **YOLOv8n-cls**, atau **Bandingkan Keduanya**.
- **Upload Gambar & Quick Test Samples**: Mendukung `JPG`, `PNG`, `WEBP`, dan `HEIC` beserta 4 sampel uji instan dari dataset.
- **Visualisasi Proses Citra (Ensemble)**: Toggle overlay `Asli`, `Tepi & Garis (Canny/Hough)`, dan `Kontur Objek`.
- **Deteksi Kamera Real-Time**: Live HUD overlay, pengaturan interval deteksi (`200 ms`, `500 ms`, `1000 ms`), slider ambang ragu-ragu (`Uncertain Threshold`), dan pengambilan snapshot.
- **Info & Benchmark Model**: Ringkasan metrik evaluasi uji dan arsitektur kedua model.

## Cara Menjalankan

### 1. Menggunakan Docker (Linux & Windows)
Cara ini sama di **Linux** maupun **Windows** (dengan Docker Desktop aktif):

```bash
docker compose up -d --build
```
Kemudian buka `http://localhost:8088` di browser.

Untuk menghentikan container:
```bash
docker compose down
```

> **Catatan Linux (jika menggunakan `podman-docker`):** Pastikan socket aktif terlebih dahulu dengan `systemctl --user enable --now podman.socket` sebelum menjalankan `docker compose up -d --build`.

### 2. Menjalankan Lokal Tanpa Docker

#### Linux / macOS
Jika belum memiliki virtual environment, buat dan install dependensi terlebih dahulu:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
Jalankan server:
```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Kemudian buka `http://127.0.0.1:8000` di browser.

#### Windows (PowerShell / CMD)
Buat virtual environment dan install dependensi:
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
Jalankan server:
```powershell
.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Kemudian buka `http://127.0.0.1:8000` di browser.
