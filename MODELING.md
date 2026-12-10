# ShiftGuard AIoT — Instruksi Modeling (Computer Vision + Machine Learning)

Dokumen ini untuk anggota tim (atau Claude Code) yang mengerjakan bagian model. Baca sampai habis sebelum menulis kode. Semua angka di bagian "Audit Dataset v1" dihitung langsung dari `data/dataset.csv` yang sudah direkam.

## 1. Konteks singkat

ShiftGuard mendeteksi kantuk dan microsleep pada pengemudi atau operator shift malam.

- **Computer vision:** ESP32-CAM mengirim video ke laptop. MediaPipe Face Landmarker mengambil 478 titik wajah, lalu dihitung fitur mata (EAR), mulut (MAR), dan posisi kepala (pitch).
- **Machine learning:** fitur per jendela 3 detik diklasifikasi oleh model scikit-learn menjadi `0` SAFE, `1` LELAH, `2` BAHAYA.
- **IoT:** prediksi model dikirim lewat Serial ke ESP32 DevKit yang menggerakkan LED, OLED, relay (kipas dan lampu), dan buzzer. DHT11 dan LDR memberi konteks suhu, kelembapan, dan cahaya.

Kita sengaja memakai **fitur landmark + model klasik**, bukan melatih CNN dari nol. Alasannya: data kecil (ratusan baris), pedoman SIC meminta scikit-learn, model harus jalan real-time di laptop tanpa GPU, dan fitur seperti PERCLOS mudah dijelaskan ke juri.

## 2. Syarat dari pedoman SIC Stage 3 yang WAJIB dipenuhi bagian ini

| Syarat pedoman | Cara kita memenuhinya |
|---|---|
| Tema berbasis ML, bukan if-else | Keputusan status berasal dari `model.predict`, bukan ambang manual |
| Dataset sensor nyata, minimal 150 baris, minimal 3 kelas, CSV berlabel | `data/dataset.csv`, 3 kelas, direkam dari ESP32-CAM + DHT11 + LDR |
| scikit-learn atau Edge Impulse | scikit-learn |
| Accuracy, precision, recall/F1, confusion matrix | Semua dihitung dan disimpan sebagai angka dan gambar |
| Aktuator dipicu prediksi model | Engine mengirim `0/1/2` hasil model ke ESP32 (lihat SOFTWARE.md) |

## 3. Aturan proyek (dari CLAUDE.md, jangan dilanggar)

- Jangan menambah sensor di luar kit. Dilarang: MPU6050, MAX30102, MQ-135, PIR, IR Obstacle, sensor suara.
- Kode Python modular, tanpa komentar, tanpa boilerplate berlebihan.
- Fail-safe: skrip apa pun yang membuka Serial wajib mengirim `0` saat keluar.
- Tidak ada API key di kode atau laporan.

## 4. Audit Dataset v1 (WAJIB dibaca)

Dataset sekarang: 300 baris, 1 subjek (`A`), label 0/1/2 = 93/100/107. Direkam dalam satu sesi panjang dengan dua blok: blok 1 (baris 1–157) lalu blok 2 (baris 158–300). Tiap blok berurutan SAFE → LELAH → BAHAYA.

Median per segmen:

| Segmen | Label | Baris | LDR | ear_rel_mean | perclos | longest_closure_s |
|---|---|---|---|---|---|---|
| 1 | SAFE | 50 | 2452 | 0.87 | 0.12 | 0.24 |
| 2 | LELAH | 50 | 2485 | 0.44 | 1.00 | 9.88 |
| 3 | BAHAYA | 57 | 2544 | 0.35 | 0.96 | 4.85 |
| 4 | SAFE | 43 | 764 | 1.20 | 0.02 | 0.00 |
| 5 | LELAH | 50 | 2658 | 0.65 | 0.43 | 1.22 |
| 6 | BAHAYA | 50 | 3720 | 0.66 | 0.47 | 1.29 |

Hasil uji cepat (Random Forest dan Logistic Regression, macro F1):

| Fitur | Split acak 5-fold | Latih blok 1 → uji blok 2 dan sebaliknya |
|---|---|---|
| Fitur wajah saja | 0.79–0.81 | **0.43** |
| Wajah + suhu, kelembapan, LDR | 0.85–0.91 | 0.43–0.44 |
| Suhu, kelembapan, LDR saja | 0.81–0.82 | 0.12–0.27 |
| Ditambah `session_s` | 0.93–0.99 | 0.23–0.30 |

Kesimpulan audit, urut dari yang paling penting:

1. **Split acak menipu.** Jendela yang bersebelahan hampir sama, jadi split acak membocorkan jawaban. Angka 0.8–0.99 itu palsu. Angka yang jujur adalah uji lintas blok, sekitar 0.43.
2. **Label tidak konsisten antar blok.** Di blok 1, LELAH diperagakan dengan mata tertutup terus (perclos 1.0, tertutup sampai 41 detik). Itu perilaku BAHAYA, bukan LELAH. Di blok 2, BAHAYA justru lebih ringan (perclos 0.47). Model tidak bisa belajar batas yang konsisten.
3. **Suhu, kelembapan, dan LDR bocor lewat urutan rekam.** Lampu dan waktu berubah bersamaan dengan pergantian label (misalnya blok 2 BAHAYA direkam paling gelap, LDR 3720). Fitur lingkungan saja sudah "menebak" 0.82 di split acak tapi jatuh ke 0.12 lintas blok. Artinya fitur itu mengenali **kapan** direkam, bukan **ngantuk atau tidak**.
4. **`session_s`, `window_id`, `timestamp` adalah kebocoran total** karena label direkam berurutan. Tidak boleh jadi fitur.
5. **13 baris SAFE berisi mata tertutup lama** (perclos > 0.5 atau longest_closure_s > 1.5). Kemungkinan diperagakan sebelum tombol label ditekan.
6. **Bug di perekam:** `longest_closure_s` terbawa dari jendela sebelumnya (bisa 41 detik padahal jendela 3 detik), dan ada 2 baris dengan perclos 0 tapi longest_closure_s > 0.
7. **Hanya 1 orang**, jadi belum bisa membuktikan model jalan untuk orang lain.

Keputusan: **rekam ulang dataset v2** dengan protokol di bagian 5. Dataset v1 tetap disimpan dan dipakai di laporan sebagai bukti proses ("kami menemukan kebocoran dan memperbaikinya"). Ini justru nilai plus di mata juri.

## 5. Perbaikan perekam dan protokol Dataset v2

### 5.1 Ubah `python/record_dataset.py` dan `python/common.py`

1. Tambah kolom `session_id` (misalnya `A_S1`), diisi lewat argumen `--session`. Wajib untuk validasi lintas sesi.
2. `longest_closure_s` hanya menghitung durasi mata tertutup **di dalam jendela** (maksimum 3.0). Tambah fitur terpisah `closure_carry_s` = berapa detik mata sudah tertutup sejak sebelum jendela dimulai, dibatasi maksimum 10.
3. Pastikan konsisten: jika `perclos == 0` maka `longest_closure_s == 0`. Tambah unit test untuk ini.
4. **Buang 1 jendela setelah label diganti** (jendela transisi berisi perilaku lama). Juga buang jendela saat status JEDA.
5. Perekam menampilkan peringatan di layar kalau perilaku jelas bertentangan dengan label aktif (misalnya label SAFE tapi perclos > 0.6), supaya perekam sadar dan menekan JEDA. Peringatan saja, jangan mengubah label otomatis.
6. Fungsi penghitung fitur harus **satu fungsi yang sama** dipakai perekam dan engine live (taruh di `common.py`). Kalau berbeda sedikit saja, model rusak saat dipakai live.

### 5.2 Definisi perilaku per kelas (beri ke semua perekam)

| Kelas | Yang diperagakan | Yang TIDAK boleh |
|---|---|---|
| 0 SAFE | Mata terbuka, kedip normal (cepat), melihat ke depan, sesekali melirik spion atau bicara | Menutup mata lebih dari 0.5 detik, menguap |
| 1 LELAH | Mata sayu tapi masih terbuka, kedip lambat (0.4–1 detik), menguap 2–3 kali per menit, kucek mata, kepala terasa berat | Mata tertutup lebih dari 1.5 detik |
| 2 BAHAYA | Mata tertutup 1.5–5 detik lalu tersentak, kepala jatuh perlahan lalu terangkat, diulang | Mata tertutup terus lebih dari 6 detik tanpa henti, wajah keluar frame |

### 5.3 Protokol rekam

- Minimal **3 orang**, tiap orang **2 sesi**: satu dengan lampu terang, satu dengan lampu redup.
- Di **setiap sesi**, rekam **ketiga kelas** sekitar 40–50 baris per kelas. Dengan begitu LDR tidak lagi menempel pada satu label.
- **Acak urutan kelas** per sesi (misalnya sesi 1: LELAH, SAFE, BAHAYA; sesi 2: BAHAYA, LELAH, SAFE) supaya suhu dan waktu tidak ikut terkorelasi dengan label.
- Kalibrasi ulang di awal setiap sesi: duduk tegak, tatap lensa, mata terbuka normal.
- Target total: sekitar 3 orang × 2 sesi × 3 kelas × 45 baris ≈ **800 baris**.
- Simpan dataset v1 sebagai `data/dataset_v1.csv`. Dataset baru: `data/dataset_v2.csv`.

## 6. Pipeline modeling

### 6.1 File yang dibuat

```
python/train.py            pelatihan + evaluasi, bisa diulang dengan satu perintah
python/features.py         daftar kolom fitur (sumber tunggal, dipakai train dan engine)
notebooks/modeling.ipynb   EDA + penjelasan + grafik untuk laporan (memanggil fungsi di python/)
models/shiftguard_model.joblib
models/model_card.json
reports/metrics.json
reports/figures/*.png
```

### 6.2 Fitur

- **Fitur wajah (utama):** `ear_mean, ear_min, ear_std, ear_rel_mean, perclos, blink_count, longest_closure_s, closure_carry_s, mar_mean, mar_max, yawn, pitch_mean, pitch_delta_max, face_ratio`.
- **Fitur lingkungan (diuji, bukan otomatis dipakai):** `temp, hum, ldr`.
- **Dilarang sebagai fitur:** `timestamp, subject, session_id, window_id, session_s, label`.

### 6.2a Kalibrasi per sesi (ditambahkan setelah evaluasi dataset v2)

- Dataset v2 menunjukkan urutan kelas konsisten di dalam satu orang, tetapi tingkat fiturnya bergeser antar orang. Karena itu fitur wajah diukur relatif terhadap **10 jendela pertama (30 detik) tiap sesi**: `fitur_dkal = fitur - rata-rata fitur pada 10 jendela kalibrasi`.
- Set fitur `wajah-terkalibrasi` **mengganti** 11 fitur wajah mentah dengan versi `_dkal` (daftarnya di `CALIB_BASE`, `python/features.py`), sedangkan `closure_carry_s, yawn, face_ratio` tetap mentah.
- Engine live: setelah kalibrasi, kumpulkan 10 jendela saat pengguna duduk tegak dengan mata terbuka normal. Lalu panggil `features.calibration_baseline(...)` sekali dan `features.apply_calibration(...)` untuk setiap jendela berikutnya. Jangan memprediksi selama kalibrasi. Bundle model menyimpan `calibration.dipakai` untuk menandai apakah langkah ini wajib.
- Perekam: setiap sesi wajib diawali **minimal 30 detik SAFE** (atau kalibrasi yang dicatat terpisah). `train.py` menolak varian ini kalau 10 jendela pertama sebuah sesi bukan SAFE.

### 6.3 Validasi yang jujur

- Validasi utama: **GroupKFold berdasarkan `subject`** (leave-one-subject-out). Kalau subjek kurang dari 3, pakai grup `session_id`.
- Untuk dataset v1 (tanpa `session_id`), pakai grup blok: segmen 1–3 = blok 1, segmen 4–6 = blok 2.
- Laporkan juga hasil split acak, **diberi label "terlalu optimis"**, untuk menunjukkan selisihnya. Ini bukti pemahaman, bukan kelemahan.
- Tuning hyperparameter memakai `GridSearchCV` dengan `GroupKFold` di dalam data latih saja. Grid kecil, jangan sampai lama.

### 6.4 Model yang dibandingkan

1. `DummyClassifier(strategy="most_frequent")` sebagai garis dasar.
2. `LogisticRegression` (dengan `StandardScaler`, `class_weight="balanced"`).
3. `RandomForestClassifier` (`class_weight="balanced"`).
4. `HistGradientBoostingClassifier`.
5. `SVC(kernel="rbf", probability=True)` (dengan `StandardScaler`).

### 6.5 Ablation (bahan cerita yang kuat untuk juri)

Untuk model terbaik, latih dan evaluasi tiga varian: fitur wajah saja, wajah + lingkungan, lingkungan saja. Tampilkan dalam satu tabel dan satu grafik batang. Keputusan:
- Kalau wajah + lingkungan **tidak lebih baik** secara lintas grup, model final memakai **fitur wajah saja**. Suhu, kelembapan, dan LDR tetap ditampilkan di dashboard dan dipakai asisten sebagai konteks risiko.
- Kalau dengan dataset v2 (lingkungan sudah tidak terkorelasi dengan label) wajah + lingkungan lebih baik, pakai keduanya dan jelaskan alasannya.

### 6.6 Metrik dan grafik yang wajib keluar

- Per model: accuracy, precision, recall, F1 (macro dan per kelas), dari validasi berkelompok.
- **Recall kelas BAHAYA** disorot khusus. Melewatkan microsleep lebih berbahaya daripada alarm palsu, jadi model final dipilih dengan mempertimbangkan recall BAHAYA, bukan accuracy saja.
- Confusion matrix (jumlah dan versi dinormalisasi per baris), disimpan sebagai PNG.
- Permutation importance pada data uji (bukan `feature_importances_` saja), disimpan sebagai PNG.
- Grafik perbandingan model dan grafik ablation.
- **Efek smoothing:** pada data uji yang diurutkan waktu, bandingkan prediksi mentah dengan voting mayoritas 3 jendela terakhir. Laporkan perubahan F1 dan jumlah perpindahan status per menit (ukuran "kedip-kedip" alarm).
- Waktu prediksi per jendela (milidetik) untuk membuktikan real-time.

Semua angka masuk ke `reports/metrics.json`, semua grafik ke `reports/figures/`, dengan judul dan label sumbu dalam bahasa Indonesia supaya bisa langsung masuk laporan.

### 6.7 Model final dan ekspor

- Latih ulang model terpilih pada **seluruh** data.
- Simpan dengan `joblib` sebagai satu dict: `model`, `features` (urutan kolom), `classes`, `version`, `trained_at`, `dataset_file`, `dataset_rows`, `cv_scheme`, `cv_metrics`.
- Simpan juga **rata-rata dan simpangan baku tiap fitur untuk kelas SAFE** (dari seluruh data latih) di `model_card.json`. Dashboard memakainya untuk menjelaskan alasan setiap peringatan (SOFTWARE.md bagian 6.8 C).
- `models/model_card.json` berisi ringkasan yang sama dalam bentuk mudah dibaca, termasuk batasan model.
- Engine live wajib memeriksa bahwa nama dan urutan fitur cocok dengan `features` di file model sebelum mulai.

## 7. Pola kantuk pribadi dan model peringatan dini

Fitur dashboard "Pola Kantuk Saya" (lihat SOFTWARE.md) menyentuh modeling dengan tiga cara. Bagian ini menjelaskan apa yang dikerjakan sekarang dan apa yang masuk rencana pengembangan.

### 7.1 Jangan masukkan jam, suhu, atau lama sesi ke model deteksi

Model deteksi (bagian 6) menjawab "apakah orang ini sedang ngantuk **sekarang**", dan jawabannya harus datang dari wajah. Jam, lama sesi, suhu, dan cahaya **tidak** dimasukkan sebagai fitur model ini:
- Di dataset peragaan, semuanya ikut berubah mengikuti urutan rekam, jadi menjadi kebocoran (sudah terbukti di audit: `session_s` dan fitur lingkungan menaikkan skor palsu).
- Kalau dimasukkan, model bisa menyatakan BAHAYA hanya karena "sudah jam 3 pagi" walaupun mata orangnya terbuka lebar. Itu alarm palsu yang membuat pengguna mengabaikan sistem.

Faktor-faktor ini dipakai di tempat yang tepat: analisis pola (7.2) dan model peringatan dini (7.3).

### 7.2 Analisis pola (dikerjakan sekarang, untuk dashboard)

Buat modul `python/patterns.py` yang membaca tabel `windows` di `data/live.db` dan menghasilkan:
- **Laju risiko per kelompok**: episode BAHAYA per jam pemakaian dan persentase waktu LELAH, untuk kelompok jam (per 2 jam), lama sesi (0–30, 30–60, 60–120, lebih dari 120 menit), suhu, dan cahaya. Pembaginya selalu lama waktu pemakaian di kelompok itu.
- **Ketidakpastian**: tampilkan rentang keyakinan 95% untuk laju episode (interval Poisson), supaya kelompok dengan data sedikit terlihat jelas tidak pasti.
- **Ambang data minimum**: kelompok dengan kurang dari 30 menit data ditandai "data belum cukup".
- **Kalimat ringkasan** hanya untuk kelompok yang datanya cukup dan rentangnya tidak tumpang tindih dengan kelompok lain.
- Unit test dengan data buatan yang polanya sudah diketahui, untuk membuktikan perhitungan benar.

Ini statistik deskriptif, bukan klaim sebab-akibat. Tulis begitu juga di laporan.

### 7.3 Model peringatan dini (rencana pengembangan, rancang sekarang)

Model kedua yang menjawab "seberapa besar kemungkinan BAHAYA dalam 5 menit ke depan", supaya sistem bisa mengingatkan **sebelum** microsleep terjadi:
- Fitur: tren PERCLOS dan kedip 5–10 menit terakhir (kemiringan dan rata-rata), lama sesi, jam, suhu, cahaya, dan profil risiko pribadi dari 7.2.
- Label: apakah ada episode BAHAYA dalam 5 menit setelah titik waktu itu.
- Validasi: lintas hari dan lintas orang, metrik ROC-AUC dan recall pada tingkat alarm palsu yang wajar.

**Tidak bisa dilatih dari dataset peragaan**, karena dataset itu tidak punya perjalanan kantuk yang alami (urutan kelasnya diatur perekam). Untuk lomba, kerjakan sampai tahap: rancangan fitur dan label, kode pembuat dataset dari `live.db`, dan uji alur dengan data simulasi berlabel "SIMULASI". Di laporan dan pitching, ini menjadi rencana ke depan yang konkret: "setelah ShiftGuard dipakai di kendaraan nyata selama beberapa minggu, data ini melatih model peringatan dini."

## 8. Kriteria selesai

- [ ] `python python/train.py --data data/dataset_v2.csv` (dijalankan dari folder utama proyek) berjalan dari awal sampai akhir tanpa error dan menghasilkan semua file di 6.1.
- [ ] Tabel perbandingan 5 model dengan validasi berkelompok, plus hasil split acak berlabel "terlalu optimis".
- [ ] Tabel dan grafik ablation fitur.
- [ ] Confusion matrix, permutation importance, efek smoothing, dan waktu prediksi.
- [ ] Unit test untuk fungsi fitur (data landmark sintetis) dan konsistensi perclos dengan longest_closure_s.
- [ ] `python/patterns.py` beserta unit test, dan rancangan model peringatan dini (7.3) tertulis di `reports/early_warning_plan.md`.
- [ ] `model_card.json` menuliskan batasan dengan jujur: data diperagakan (bukan kantuk sungguhan), jumlah subjek, kondisi cahaya yang diuji.
- [ ] Bagian laporan "Dataset & Labeling" dan "Hasil Training" bisa ditulis langsung dari `reports/`.

## 9. Yang ditulis jujur di laporan

- Data LELAH dan BAHAYA diperagakan, bukan kantuk asli. Untuk validasi lanjutan perlu data dari situasi nyata.
- Kamera adalah detektor utama. DHT11 dan LDR adalah konteks risiko, bukan pendeteksi microsleep.
- Angka performa yang dilaporkan berasal dari validasi lintas orang atau lintas sesi, bukan split acak.
- ShiftGuard adalah alat bantu, bukan pengganti istirahat yang cukup.
