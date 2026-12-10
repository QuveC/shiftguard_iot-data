# ShiftGuard AIoT — Hasil Modeling

Bagian *machine learning* dari **ShiftGuard**, sistem pendeteksi kantuk dan microsleep untuk pengemudi atau operator shift malam (Samsung Innovation Campus, Stage 3).

Model menerima fitur wajah per jendela 3 detik dan memprediksi status:

| Kode | Status | Arti |
|---|---|---|
| `0` | SAFE | Mata terbuka, kedip normal |
| `1` | LELAH | Mata sayu, kedip lambat, menguap |
| `2` | BAHAYA | Mata tertutup 1,5–5 detik, kepala jatuh (microsleep) |

> Model ini **tidak mendeteksi wajah dari gambar**. Wajah dan 478 titiknya dideteksi oleh MediaPipe Face Landmarker. Model ini hanya mengklasifikasikan **angka fitur** (EAR, MAR, PERCLOS, gerak kepala, dan lain-lain) yang dihitung dari titik-titik itu.

## Alur sistem

```
ESP32-CAM ─▶ MediaPipe Face Landmarker ─▶ fitur per frame (EAR, MAR, pitch)
          ─▶ rangkuman per jendela 3 detik (14 fitur)
          ─▶ kalibrasi per sesi (selisih terhadap 30 detik pertama)
          ─▶ model scikit-learn  ─▶  0 / 1 / 2  ─▶  Serial ke ESP32 DevKit (LED, OLED, relay, buzzer)
```

Dokumen ini menjelaskan tahap **pelatihan, evaluasi, dan model**. Perekam dan fitur per frame ada di `python/common.py` dan `python/record_dataset.py` (lihat [README.md](README.md)).

## Hasil (dataset v2)

Model final: **Logistic Regression** dengan **fitur wajah terkalibrasi per sesi**. Validasi utama: **lintas orang** (latih di satu subjek, uji di subjek lain).

| Metrik (lintas orang) | Nilai |
|---|---|
| F1 makro | **0,70** |
| Accuracy | 0,71 |
| Recall BAHAYA | **0,83** (0,89 dengan voting 3 jendela) |
| SAFE terbaca BAHAYA (alarm palsu) | 0 dari 81 jendela |
| Waktu prediksi | < 1 ms per jendela |

Perbandingan model (F1 makro):

| Model | Fitur mentah, lintas orang | Fitur terkalibrasi, lintas orang | Split acak *(terlalu optimis)* |
|---|---|---|---|
| Dummy (kelas terbanyak) | 0,27 | 0,27 | 0,18 |
| Logistic Regression | 0,43 | **0,70** | 0,81 |
| Random Forest | 0,46 | 0,68 | 0,83 |
| HistGradientBoosting | 0,50 | 0,68 | 0,83 |
| SVC (RBF) | 0,36 | 0,60 | 0,83 |

Temuan penting:

- **Split acak menipu.** Jendela yang bersebelahan hampir identik, jadi skornya bocor. Angka yang dilaporkan berasal dari validasi lintas orang.
- **Suhu, kelembapan, dan LDR bocor.** Fitur lingkungan saja mendapat F1 0,54 di split acak, tetapi hanya 0,26 lintas orang (recall BAHAYA 0). Menambahkannya ke fitur wajah juga menurunkan skor lintas orang (0,43 → 0,35). Karena itu fitur lingkungan **tidak dipakai model** dan hanya tampil sebagai konteks di dashboard.
- **Kalibrasi per sesi menaikkan F1 lintas orang dari 0,43 ke 0,70.** Urutan fitur antar kelas konsisten di dalam satu orang, tetapi tingkatnya berbeda antar orang. Mengukur fitur relatif terhadap 30 detik pertama sesi menghilangkan perbedaan itu.

Semua angka ada di [`reports/metrics.json`](reports/metrics.json), grafiknya di [`reports/figures/`](reports/figures/), dan penjelasan lengkapnya di [`notebooks/modeling.ipynb`](notebooks/modeling.ipynb).

![Perbandingan model](reports/figures/perbandingan_model.png)

## Cara menjalankan

Instalasi: lihat [README.md](README.md) bagian 3. Perintah di bawah dijalankan dari folder utama repositori.

Melatih dan mengevaluasi (sekitar 4 menit). Perintah ini menulis ulang `models/` dan `reports/`:

```powershell
python python/train.py --data data/dataset_v2.csv
```

Menjalankan unit test:

```powershell
python -m pytest tests
```

Menjalankan notebook (setelah `train.py`):

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/modeling.ipynb
```

Analisis pola kantuk dari data pemakaian nyata (butuh `data/live.db`):

```powershell
python python/patterns.py --db data/live.db
```

Uji alur model peringatan dini (tanpa `--db` memakai data SIMULASI):

```powershell
python python/early_warning.py
```

## Memakai model di engine live

```python
import sys
import joblib
sys.path.insert(0, "python")
from features import calibration_baseline, apply_calibration, check_bundle_features

bundle = joblib.load("models/shiftguard_model.joblib")
features = check_bundle_features(bundle, bundle["features"])

baseline = calibration_baseline(calib_windows)
row = apply_calibration(window_df, baseline)
status = int(bundle["model"].predict(row[features])[0])
```

Syarat:

1. **Kalibrasi wajib** (`bundle["calibration"]["dipakai"] == True`). Di awal sesi, kumpulkan 10 jendela (30 detik) saat pengguna duduk tegak dan mata terbuka normal. Jangan memprediksi selama kalibrasi.
2. **Fungsi fitur harus sama persis** dengan yang dipakai perekam. Engine wajib memeriksa nama dan urutan fitur dengan `check_bundle_features` sebelum mulai.
3. **Voting mayoritas 3 jendela** disarankan sebelum menyalakan alarm. Cara ini mengurangi status yang kedip-kedip dan menaikkan recall BAHAYA.
4. **Fail-safe:** skrip yang membuka Serial wajib mengirim `0` saat keluar.
5. File `.joblib` dibuat dengan **scikit-learn 1.7.2**. Pakai versi yang sama (lihat `requirements.txt`) agar model bisa dimuat.

## Batasan

- Data LELAH dan BAHAYA **diperagakan**, bukan kantuk sungguhan.
- Baru **2 subjek, masing-masing 1 sesi**, dengan satu kondisi cahaya. Protokol meminta minimal 3 orang × 2 sesi (terang dan redup).
- Validasi lintas orang hanya punya 2 lipatan, jadi ketidakpastiannya besar. Varian kalibrasi dipilih pada lipatan yang sama, jadi angka 0,70 bisa sedikit optimis.
- LELAH masih kelas tersulit (recall 0,42).
- Kamera adalah detektor utama. DHT11 dan LDR hanya konteks risiko.
- ShiftGuard adalah **alat bantu**, bukan pengganti istirahat yang cukup.

Detail lengkap ada di [`models/model_card.json`](models/model_card.json).
