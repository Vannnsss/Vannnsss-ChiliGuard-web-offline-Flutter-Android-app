# ChiliGuard AI — Deteksi Penyakit & Hama Tanaman Cabai (YOLOv8n)

Aplikasi web berbasis **FastAPI** dan **Ultralytics YOLOv8n** untuk mendeteksi 7 kelas kondisi/penyakit/hama pada tanaman cabai (`Anthracnose`, `Aphid`, `Armyworm`, `Healthy`, `Leaf spot`, `Whitefly`, `Yellowish`) menggunakan bobot model `hasil_YOLOv8n_cabai/YOLOv8n/weights/best.pt`.

## Fitur Utama
- **Deteksi Gambar:** Upload drag-and-drop atau pilih langsung dari 6 gambar sampel testing, atur Confidence & IoU threshold, lihat bounding box, rekomendasi penanganan Bahasa Indonesia, serta unduh hasil anotasi (`.jpg`) dan laporan (`.json` / `.csv`).
- **Kamera / Webcam:** Ambil foto langsung atau jalankan deteksi berkala dari kamera browser.
- **Evaluasi Model:** Menampilkan ringkasan metrik validasi & test (`ringkasan_evaluasi_YOLOv8n.csv`), statistik dataset (`statistik_dataset.csv`), dan grafik evaluasi (`results.png`, `confusion_matrix.png`, `BoxPR_curve.png`).

## Cara Menjalankan

1. Aktifkan virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(Jika `.venv` belum ada: `python -m venv .venv`, aktifkan, lalu jalankan `pip install -r requirements.txt`)*

2. Jalankan server FastAPI:
   ```powershell
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```

3. Buka browser dan akses `http://127.0.0.1:8000`.
