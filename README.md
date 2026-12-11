# ShiftGuard AIoT

Sistem pemantau kelelahan dan microsleep pekerja shift. Proyek studi kasus Samsung Innovation Campus Batch 8 Stage 3.

- **Detektor utama:** kamera ESP32-CAM. Wajah diolah di laptop dengan MediaPipe FaceLandmarker untuk menghitung EAR (mata), MAR (mulut), dan pitch (kepala).
- **Konteks risiko:** DHT11 (suhu, kelembapan) dan LDR (cahaya) di ESP32 DevKit.
- **Aktuator:** OLED, LED hijau/kuning/merah, buzzer, dan relay kipas + lampu.

## Struktur

```
shiftguard/
  firmware/shiftguard_esp32/shiftguard_esp32.ino   ESP32 DevKit: sensor, OLED, LED, buzzer, relay
  firmware/shiftguard_cam/shiftguard_cam.ino       ESP32-CAM: Access Point + stream MJPEG
  python/common.py           konstanta, skema CSV, fitur wajah, kalibrasi, serial, kamera
  python/shiftguard_rule.py  baseline rule-based (pembanding, BUKAN sistem inti)
  python/record_dataset.py   rekam dataset berlabel per jendela 3 detik
  python/check_dataset.py    cek jumlah, keseimbangan, kualitas label, dan kebocoran dataset
  python/features.py         daftar fitur model + kalibrasi per sesi (memakai FACE_FEATURES dari common.py)
  python/train.py            pelatihan + evaluasi model ML (5 model, validasi lintas orang, ablation)
  python/evaluation.py       skema validasi, metrik, smoothing
  python/plots.py            grafik laporan
  python/patterns.py         analisis "Pola Kantuk Saya" (CLI dari data/live.db + fungsi halaman Pola Kantuk)
  python/early_warning.py    pembuat dataset + uji alur model peringatan dini
  python/engine.py           engine live sebagai layanan: SIAGA, kalibrasi, sesi, Cek Kesiapan; kamera, model, aktuator, database
  python/calibration.py      langkah kalibrasi di dashboard + cek kualitas (wajah, posisi, kepala, cahaya, kedip)
  python/stream.py           server MJPEG lokal (hanya 127.0.0.1) untuk video live di dashboard
  python/overlay.py          kotak wajah, titik mata, dan teks status di atas gambar kamera
  python/simulator.py        data simulasi (riwayat, skenario, replay) tanpa hardware
  python/predictor.py        pemuat model + pemeriksaan fitur
  python/storage.py          database SQLite data/live.db
  python/status.py, awareness.py, readiness.py, explain.py, summary.py, profiles.py, settings.py, assistant.py
  app/Live.py                router dashboard Streamlit (navigasi sidebar)
  app/views/                 halaman dashboard: live, kalibrasi, cek_kesiapan, riwayat, laporan_sesi, pola_kantuk, model, asisten, pengaturan
  app/ui.py, app/charts.py   satu-satunya tempat CSS, komponen kartu, header, dan gaya grafik
  config.yaml                pengaturan engine dan dashboard
  SOFTWARE.md                spesifikasi bagian software
  tests/                     pytest (fitur jendela, perekam, pengecek, modeling, pola, peringatan dini, engine, dashboard)
  data/dataset_v2.csv        dataset aktif
  data/dataset_v1.csv        arsip v1 (bermasalah, jangan dipakai melatih)
  data/sessions/<sesi>.json  baseline kalibrasi dan ringkasan peringatan per sesi
  models/face_landmarker.task
  models/shiftguard_model.joblib  model ML final (scikit-learn)
  models/model_card.json     ringkasan model, metrik, baseline SAFE, batasan
  reports/                   metrics.json, figures/*.png, rencana peringatan dini
  notebooks/modeling.ipynb   EDA + hasil training untuk laporan
  MODELING.md                instruksi modeling
  HASIL_MODELING.md          ringkasan hasil modeling dan cara memakai model
  lama/                      file asli sebelum dirapikan (arsip)
```

## Hardware dan pin (ESP32 DevKit)

| Komponen | Pin | Catatan |
|---|---|---|
| DHT11 DATA | GPIO4 | |
| LDR modul AO | GPIO34 | terang ~2100-2400, gelap ~2900-3300 |
| OLED SSD1306 128x64 | SDA GPIO21, SCL GPIO22 | alamat 0x3C/0x3D dideteksi otomatis |
| Relay IN1 (kipas) / IN2 (lampu) | GPIO26 / GPIO27 | Active-LOW, VCC ke VIN |
| Buzzer aktif 5V (low-side) | GPIO25 | LOW = bunyi, HIGH = diam |
| LED hijau / kuning / merah | GPIO14 / GPIO12 / GPIO13 | resistor 220 Ω |

## 1. Upload firmware (Arduino IDE 2.3.x, esp32 core 3.3.x)

**ESP32 DevKit (COM7)**
1. Library Manager: pasang `DHT sensor library` (Adafruit), `Adafruit SSD1306`, `Adafruit GFX Library`.
2. Buka `firmware/shiftguard_esp32/shiftguard_esp32.ino`.
3. Board **ESP32 Dev Module**, Port **COM7**, lalu Upload.
4. Serial Monitor 115200: muncul `TEMP:..,HUM:..,LDR:..` tiap 2 detik. Ketik `0`/`1`/`2` untuk menguji aktuator.

**ESP32-CAM AI Thinker (COM8)**
1. Buka `firmware/shiftguard_cam/shiftguard_cam.ino`.
2. Board **AI Thinker ESP32-CAM**, Partition Scheme **Huge APP (3MB No OTA)**, Port **COM8**.
3. Masuk mode flash (IO0 ke GND jika memakai FTDI), Upload, lalu lepas IO0 dan tekan RESET.
4. Serial Monitor 115200: `BOOT`, `CAMERA_OK`, lalu alamat stream. `CAMERA_FAIL` berarti kabel pita kamera atau PSRAM bermasalah. `AP_FAIL` berarti WiFi AP gagal dibuat.

Daya pancar WiFi kamera sengaja dibatasi 8.5 dBm (`WIFI_POWER_8_5dBm`) karena papan sempat reset akibat daya kurang. Jangan dinaikkan.

## 2. Menyambung ke kamera

1. Nyalakan ESP32-CAM, lalu sambungkan laptop ke WiFi **ShiftGuard-CAM** (password `danis123`). Ini WiFi milik kamera sendiri, bukan WiFi rumah.
2. Selama tersambung, **laptop tidak punya internet**. Semua skrip berjalan offline, jadi `models/face_landmarker.task` harus sudah ada. Kalau file itu hilang, skrip berhenti dengan pesan yang menjelaskan cara mengunduhnya (saat laptop tersambung internet biasa).
3. Stream: `http://192.168.4.1:81/stream`. **Hanya satu klien dalam satu waktu.** Tutup tab browser yang membuka stream sebelum menjalankan skrip Python.

## 3. Instalasi Python

```
pip install -r requirements.txt
```

Jalankan skrip dari folder `python/`:
```
cd "C:\backup file d\sic\shiftguard\python"
```

## 4. Menjalankan skrip

| Perintah | Fungsi |
|---|---|
| `python shiftguard_rule.py` | Baseline rule-based dari stream ESP32-CAM |
| `python shiftguard_rule.py 0` | Baseline dengan webcam laptop indeks 0 |
| `python record_dataset.py --subject A --session A_S1` | Rekam sesi A_S1 dari ESP32-CAM ke `data/dataset_v2.csv` |
| `python record_dataset.py --subject A --session A_S1 --source 0` | Rekam dengan webcam |
| `python record_dataset.py --subject TES --session TES_1 --source 0 --out ../data/coba.csv` | Coba-coba tanpa mengotori dataset |
| `python record_dataset.py ... --target 60` | Ubah target baris per kelas per sesi (default 45) |
| `python check_dataset.py` | Cek `data/dataset_v2.csv`, tulis `dataset_summary.csv` dan `dataset_check.txt` |
| `python check_dataset.py --data ../data/dataset_v1.csv` | Cek dataset lama (cek per sesi dilewati) |

Tes otomatis (dari folder proyek): `python -m pytest tests`

`--session` harus unik di dalam file CSV. Jika nama sesi sudah ada, skrip berhenti. Jika header file `--out` berbeda dengan format v2 (misalnya file v1), skrip juga berhenti, supaya format v1 dan v2 tidak tercampur.

Semua skrip memakai serial **COM7**. Jika COM7 tidak tersedia (misalnya Serial Monitor Arduino masih terbuka atau kabel lepas), skrip tetap berjalan dengan peringatan di terminal. Kolom `temp`/`hum`/`ldr` akan kosong. Saat skrip keluar karena `q`, error, atau Ctrl+C, ESP32 selalu dikirimi `'0'` (SAFE: relay OFF, buzzer diam).

**Kontrol `record_dataset.py`** (klik jendela video dulu supaya tombol terbaca):

| Tombol | Aksi |
|---|---|
| `0` / `1` / `2` | Ganti label aktif ke SAFE / LELAH / BAHAYA. Jendela yang sedang berjalan dibuang supaya tidak tercampur label. |
| `SPASI` | Mulai / jeda rekam. Skrip dimulai dalam keadaan **JEDA** setelah kalibrasi. |
| `q` | Keluar |

Alur: tatap kamera dengan wajah netral selama 3 detik (kalibrasi), pilih label, tekan SPASI, lalu peragakan skenario. Layar menampilkan status REKAM/JEDA, label aktif, jumlah baris per kelas **sesi ini** dibanding target (hijau jika tercapai), total baris di file, dan nilai sensor. Selama merekam, ESP32 dikirimi `'0'` tiap 5 detik supaya buzzer dan relay tidak menyala.

Aturan penulisan jendela:
- Jendela hanya ditulis jika seluruh 3 detiknya berada dalam satu label dan dalam status REKAM.
- Setelah label diganti atau setelah keluar dari JEDA, **1 jendela penuh dibuang** sebagai masa transisi. Jadi tunggu sekitar 3 detik sebelum perilaku baru dihitung.
- Jendela dengan wajah di kurang dari 50% frame dibuang.

Peringatan di layar hanya bersifat informasi; label tidak diubah otomatis:
- SAFE tapi mata tertutup (perclos > 0.5 atau tertutup > 1.0 s): "Label SAFE tapi mata tertutup, tekan SPASI"
- LELAH tapi mata tertutup > 1.5 s: "Terlalu lama untuk LELAH, ini perilaku BAHAYA"
- BAHAYA tapi mata terbuka dan kepala tegak: "Belum terlihat BAHAYA"

Jumlah peringatan per jenis, baseline EAR/pitch, dan median LDR saat kalibrasi disimpan di `data/sessions/<sesi>.json`. Jika ESP32 tersambung, kalibrasi menunggu data LDR pertama (paling lama 5 detik tambahan).

## 5. Format dataset (`data/dataset_v2.csv`)

Satu baris mewakili satu jendela 3 detik. File di-append, header hanya ditulis sekali, dan setiap baris langsung di-flush ke disk. Jendela yang wajahnya terdeteksi di kurang dari 50% frame dibuang.

| Kolom | Arti |
|---|---|
| `timestamp`, `subject`, `session_id`, `window_id` | Metadata (bukan fitur) |
| `session_s` | Detik sejak kalibrasi selesai |
| `ear_mean`, `ear_min`, `ear_std` | Statistik EAR pada frame berwajah |
| `ear_rel_mean` | `ear_mean / baseline EAR` orang tersebut |
| `perclos` | Proporsi frame berwajah dengan EAR < 0.7 × baseline |
| `blink_count` | Jumlah episode mata tertutup yang berakhir di jendela ini dan total durasinya < 1 detik |
| `longest_closure_s` | Durasi mata tertutup terpanjang **di dalam jendela saja** (maksimum 3.0). Memakai ambang yang sama dengan perclos, jadi perclos 0 berarti longest_closure_s 0. |
| `closure_carry_s` | Berapa detik mata sudah tertutup sebelum jendela dimulai, jika di awal jendela mata masih tertutup (maksimum 10.0, nol jika mata terbuka di awal jendela) |
| `mar_mean`, `mar_max` | Statistik bukaan mulut |
| `yawn` | 1 jika MAR > 0.6 terus-menerus ≥ 1.5 detik (boleh melewati batas jendela) |
| `pitch_mean`, `pitch_delta_max` | Rata-rata pitch kepala dan simpangan maksimum dari baseline (positif = menunduk) |
| `face_ratio` | Proporsi frame dengan wajah terdeteksi |
| `temp`, `hum`, `ldr` | Nilai serial ESP32 terbaru saat jendela ditutup. Kosong jika serial tidak ada atau `DHT_FAIL`. |
| `label` | 0 SAFE, 1 LELAH, 2 BAHAYA |

Untuk scikit-learn: `X = df[FEATURES]`, `y = df["label"]` (daftar `FEATURES` ada di `common.py`). Hal yang perlu diperhatikan untuk tahap pelatihan:
- **Jangan masukkan `session_s` sebagai fitur.** Kelas direkam berurutan, jadi waktu sesi bisa "membocorkan" label. Perhatikan juga hasil cek kebocoran `check_dataset.py` untuk `ldr`, `temp`, dan `hum`.
- Isi nilai kosong `temp`/`hum`/`ldr` (imputasi) atau buang baris tersebut sebelum melatih.
- Bagi data latih dan uji **per subjek** (misalnya `GroupKFold` dengan `groups=df["subject"]`). Jendela yang berurutan dari orang yang sama sangat mirip satu sama lain, sehingga split acak membuat akurasi terlihat terlalu bagus.

## 6. Protokol Rekam Data

**Kejujuran data.** Data kelas LELAH dan BAHAYA adalah **perilaku yang diperagakan (acted)** oleh relawan yang sebenarnya sadar, bukan kantuk atau microsleep sungguhan. Model yang dilatih dari data ini belajar mengenali *pola visual* kantuk (mata menutup, menguap, kepala menunduk), bukan kondisi fisiologis kantuk. Hal ini perlu disebutkan di laporan sebagai batasan.

**Peran sensor.** Kamera adalah detektor utama. DHT11 dan LDR **bukan** detektor microsleep. Keduanya adalah fitur *konteks risiko*: ruangan panas atau gelap meningkatkan risiko kantuk, tetapi tidak membuktikan seseorang mengantuk.

**Target:** 300-600 baris dengan kelas seimbang (rasio terbesar/terkecil ≤ 1.5), minimal 50 baris per kelas, dan minimal 2-3 orang.

**Durasi.** Satu jendela berlangsung 3 detik, jadi 1 menit rekam bersih menghasilkan sekitar 20 baris. Sebagian jendela mungkin terbuang karena wajah tidak terdeteksi.

| Rencana | Per orang per kelas | Total |
|---|---|---|
| 2 orang | ±4 menit (~80 baris) | ~480 baris |
| 3 orang | ±3 menit (~60 baris) | ~540 baris |

Pecah menjadi beberapa sesi pendek 1-2 menit. Akting BAHAYA terus-menerus selama 3 menit itu melelahkan dan hasilnya jadi tidak wajar.

**Langkah per orang:**
1. Duduk di posisi kerja, kamera kira-kira setinggi wajah, jarak 40-70 cm.
2. Jalankan `python record_dataset.py --subject A --session A_S1` (subjek A, B, C; sesi A_S1, A_S2, …) dan lakukan kalibrasi dengan wajah netral.
3. Rekam **ketiga kelas di setiap sesi**, dengan **urutan kelas diacak** antar-blok (misalnya 2-0-1-0-2-1, bukan selalu 0-1-2). Urutan yang selalu sama membuat label terkorelasi dengan waktu, LDR, dan suhu (ini masalah utama dataset v1).
4. Variasikan kondisi antar-sesi:
   - **Cahaya:** lampu ruangan nyala, redup, dan lampu meja saja. Pastikan nilai LDR di layar benar-benar berubah, dan setiap kondisi cahaya dipakai untuk **ketiga kelas**, bukan satu kelas saja.
   - **Posisi:** tegak, agak bersandar, sedikit miring kiri/kanan, kacamata dipakai/dilepas.
   - **Waktu:** jika bisa, rekam di jam berbeda (siang dan malam).
5. Setelah setiap orang selesai, jalankan `python check_dataset.py` untuk memantau keseimbangan.

**Contoh skenario akting:**

| Kelas | Peragakan | Hindari |
|---|---|---|
| 0 SAFE | Menatap layar, membaca, mengetik, sesekali melihat ke samping lalu kembali, berkedip normal, berbicara singkat | Menatap kaku tanpa berkedip |
| 1 LELAH | Menguap lebar 2-4 detik, kedipan lambat (mata menutup ±0.5 detik), mata sayu setengah terbuka, mengucek mata, kepala sesekali turun sedikit lalu kembali | Menutup mata lebih dari 1.5 detik (itu BAHAYA) |
| 2 BAHAYA | Mata tertutup penuh 2-5 detik, kepala perlahan menunduk lalu tersentak bangun, kepala menunduk dengan mata tertutup | Wajah keluar dari frame atau tertutup tangan (jendela akan dibuang) |

**Tips kualitas:**
- Ganti label **sebelum** mulai berakting. Jendela yang sedang berjalan saat label diganti otomatis dibuang.
- Tekan SPASI (jeda) saat transisi, saat tertawa, atau saat ada yang masuk ke frame.
- Saat kepala menunduk dalam, wajah bisa tidak terdeteksi. Menunduklah secukupnya agar wajah masih terlihat oleh kamera.
- Satu orang satu ID subjek. Jika satu orang merekam ulang di hari lain, tetap gunakan ID yang sama.

## 7. Model ML

Dari folder proyek (bukan `python/`):

```
python python/train.py --data data/dataset_v2.csv
python -m pytest tests
```

`train.py` membandingkan 5 model dengan validasi **lintas orang**, menjalankan ablation fitur, lalu menyimpan `models/shiftguard_model.joblib`, `models/model_card.json`, `reports/metrics.json`, dan grafik di `reports/figures/`.

Hasil dataset v2: **Logistic Regression dengan fitur wajah terkalibrasi per sesi**, F1 makro lintas orang **0,70**, recall BAHAYA **0,83**. Suhu, kelembapan, dan LDR terbukti bocor (skor tinggi di split acak, setara tebakan lintas orang), jadi tidak masuk model. Penjelasan lengkap ada di [HASIL_MODELING.md](HASIL_MODELING.md).

**Penting untuk engine live:** model memakai **kalibrasi per sesi**. Di awal sesi, kumpulkan 10 jendela (30 detik) saat wajah netral, lalu pakai `features.calibration_baseline` dan `features.apply_calibration` sebelum `model.predict`. Karena itu, setiap sesi rekam baru juga wajib diawali minimal 30 detik SAFE.

## 8. Engine, dashboard, dan simulator

Spesifikasi lengkap bagian software ada di `SOFTWARE.md`.

**Instalasi** (Python 3.13, sama dengan versi tim):
```
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Cara paling mudah (tanpa terminal).** Klik dua kali `Start ShiftGuard.bat` di folder proyek. Dashboard terbuka di browser. Di sidebar, bagian **Start ShiftGuard**:
1. Pilih nama di **Who is using ShiftGuard?** (pengguna baru dibuat dulu di halaman Calibration, karena ada persetujuan data).
2. Pilih kamera: ESP32-CAM (laptop tersambung ke WiFi ShiftGuard-CAM) atau webcam laptop.
3. Tekan **Start**. Dashboard menjalankan `engine.py` di belakang layar. Kalau pengguna sudah punya kalibrasi, sesi langsung dimulai. Kalau belum, dashboard mengarahkan ke halaman Calibration.
4. **Stop engine** menghentikan sesi, mengirim `0` ke ESP32 (LED hijau, relay mati, buzzer diam), lalu menutup kamera.

Hanya satu engine yang bisa berjalan. Selama engine hidup, tombol Start disembunyikan. Kalau engine gagal menyala (kamera atau model tidak bisa dibuka), pesan terakhirnya tampil di sidebar; log lengkap ada di `data/engine.log`. Kalau proses engine macet lebih dari 30 detik tanpa detak, muncul tombol **Force stop**.

**Menjalankan engine lewat terminal** (cara lama, tetap bisa; laptop tersambung ke WiFi ShiftGuard-CAM, ESP32 di COM7, Serial Monitor Arduino ditutup). Dua terminal:
```
python python/engine.py
streamlit run app/Live.py
```

Engine berjalan sebagai layanan. Setelah mulai, engine masuk mode **SIAGA**: kamera, model, dan stream video aktif, aktuator tetap `0`, dan belum ada sesi. Semua langkah berikutnya dijalankan dari dashboard lewat tabel `commands`:
1. Halaman **Kalibrasi**: pilih pengguna atau buat baru (dengan persetujuan data), lalu tekan **Mulai kalibrasi**. Engine pindah ke mode **KALIBRASI**.
2. Ikuti instruksi besar di layar ("Duduk tegak, tatap lensa kamera, mata terbuka normal"). Hitung mundur hanya berjalan saat wajah terlihat di tengah. Setelah itu bukaan mata dan sudut kepala diukur 3 detik. Untuk model `*_dkal`, pola 30 detik juga diukur (10 jendela 3 detik).
3. Lima cek kualitas tampil sebagai centang hijau atau peringatan kuning: wajah terdeteksi terus, wajah di tengah dan cukup besar, kepala tegak, cahaya cukup (kecerahan gambar dan LDR), tanpa kedip panjang. Kalau gagal, kalibrasi diulang dengan alasan yang jelas, paling banyak 3 kali (`calibration.max_attempts`).
4. Setelah berhasil, baseline dan tanggalnya disimpan di `data/profiles/<nama>.json`, dan tombol **Mulai sesi** langsung tersedia. Patokan 30 detik dipakai langsung oleh sesi yang dimulai dalam 2 menit (`calibration.reuse_s`). Lewat dari itu, sesi mengukur ulang 30 detik pertamanya.
5. **Mulai sesi**: mode **SESI**, aktuator mengikuti status. **Hentikan sesi** mengirim `0`, menutup sesi, dan kembali ke SIAGA.
6. **Cek Kesiapan** saat SIAGA menjalankan mode **CEK_KESIAPAN** 60 detik, lalu kembali ke SIAGA.

Halaman Kalibrasi memberi peringatan kalau kalibrasi terakhir lebih dari 30 hari lalu (`calibration.stale_days`) atau dilakukan malam hari (`calibration.night_hours`, saat orang biasanya sudah lelah).

Engine menulis tabel `engine_state` (mode, pengguna aktif, status kamera, Serial, versi model, detak terakhir). Header setiap halaman membacanya. Kalau detak lebih tua dari `dashboard.stale_s`, header menulis **ENGINE MATI**.

| Opsi | Fungsi |
|---|---|
| `--user A` | Cara lama, tetap jalan: langsung kalibrasi (kalau belum ada baseline) lalu mulai sesi untuk A, tanpa menunggu dashboard. Pengguna baru ditanya persetujuan dulu (`--setuju` untuk melewati pertanyaan). |
| `--calibrate` | Bersama `--user`: kalibrasi ulang walaupun baseline tersimpan. |
| `--source 0` | Pakai webcam laptop, bukan ESP32-CAM. |
| `--port COM5` | Port Serial lain. Jika port gagal dibuka, engine tetap jalan tanpa aktuator dan mencatat kejadian `serial_putus`. |
| `--preview` | Jendela video OpenCV dengan status dan titik landmark mata. Tekan `q` untuk keluar. |
| `--no-stream` | Jangan kirim gambar kamera ke dashboard. Bisa juga lewat `stream.show_camera: false` di `config.yaml`. |
| `--debug-ack` | Tampilkan EAR relatif, pitch relatif, dan detik uji kesadaran di video, untuk menyetel ambang. |

**Video live di dashboard.** Hanya engine yang membuka kamera, karena ESP32-CAM hanya melayani satu klien. Engine menjalankan server MJPEG kecil di thread sendiri pada `http://127.0.0.1:8765/stream` (bagian `stream` di `config.yaml`: lebar 640 px, kualitas JPEG 70, 12 fps). Halaman Live dan Kalibrasi menampilkannya dengan tag `<img>`. Gambarnya diberi kotak wajah, titik mata, dan status; saat kalibrasi juga instruksi dan hitung mundur.
- Server menolak bind ke alamat selain loopback, dan membalas 403 untuk klien selain 127.0.0.1.
- Frame hanya di-encode di memori dan tidak pernah ditulis ke disk.
- Kalau stream mati (engine belum berjalan, kamera terputus, port 8765 dipakai program lain, atau stream dimatikan), dashboard menampilkan kartu "Kamera tidak aktif" dengan penyebab dan cara memperbaikinya. Engine tetap berjalan tanpa stream.

**Berjalan terus tanpa restart.** Siklus SAFE → LELAH/BAHAYA → SAFE bisa berulang selama sesi. Lulus uji kesadaran hanya mengubah status dan mencatat kejadian; kamera, stream, model, Serial, dan sesi tetap hidup.
- Kamera dibaca di thread sendiri dengan batas waktu buka 5 detik dan baca 3 detik, sehingga stream ESP32-CAM yang macet tidak membekukan loop utama.
- **Watchdog:** kalau tidak ada frame baru selama 3 detik (`camera.stall_s`), engine mencatat kejadian `kamera_putus`, menyambung ulang kamera, dan mencoba lagi tiap 3 detik. Dashboard menampilkan "Menyambung ulang kamera...". Setelah gambar kembali, kejadian `kamera_tersambung` dicatat dan pemantauan lanjut di sesi yang sama.
- Exception di dalam loop (membaca kamera, MediaPipe, model, database, perintah dashboard) dicetak ke terminal dan dicatat sebagai kejadian `galat`, lalu loop lanjut ke frame berikutnya. Galat yang sama dicatat paling sering sekali per 10 detik.
- Kamera hanya ditutup saat engine benar-benar keluar (Ctrl+C, jendela ditutup). Saat itu ESP32 tetap dikirimi `0`.

Cara kerja engine: kalibrasi (atau baseline tersimpan) → **kalibrasi awal sesi**: 10 jendela 3 detik pertama yang tidak saling tumpang tindih dan wajahnya terlihat (±30 detik, duduk tegak dengan mata terbuka normal) dirata-rata menjadi patokan fitur `*_dkal`, dan selama itu model belum memprediksi → fitur dihitung dengan fungsi `common.py` yang sama dengan perekam dataset, jendela 3 detik digeser tiap ±1 detik → `predict_proba` → status final = voting mayoritas 3 prediksi terakhir, kecuali probabilitas BAHAYA ≥ 0.6 yang langsung menjadi BAHAYA → perintah `0/1/2` dikirim ke ESP32 hanya saat status berubah → jendela, alasan, dan kejadian dicatat ke database. Jendela dengan wajah di kurang dari 50% frame tidak diprediksi dan status dipertahankan. Saat keluar karena `q`, Ctrl+C, jendela terminal ditutup, atau error, ESP32 selalu dikirimi `0` dan sesi ditandai selesai.

**Uji kesadaran.** Masuk BAHAYA selalu dari keluaran model. Setelah itu engine menahan BAHAYA (LED merah, buzzer) walaupun prediksi berikutnya sudah SAFE, sampai pengguna **membuka mata dan menatap kamera selama 3 detik berturut-turut**:
- Mata terbuka berarti EAR di atas 80% baseline pengguna. Kepala tegak berarti pitch tidak lebih dari 0.08 di atas baseline.
- Kedip normal di bawah 0.5 detik tidak mereset hitungan, tapi waktunya tidak ikut dihitung.
- Mata tertutup lebih dari 0.5 detik, kepala menunduk, atau wajah hilang lebih dari 0.5 detik mereset hitungan ke 0.
- Hitungan memakai waktu frame, bukan jumlah frame, jadi tetap benar pada 5–15 fps. Kalau tidak ada frame lebih dari 0.5 detik, hitungan juga direset.
- Ambangnya di `config.yaml` bagian `awareness`: `hold_s` 3.0, `open_ratio` 0.8, `max_pitch_up` 0.08, `blink_s` 0.5, `face_gap_s` 0.5, `grace_s` 10.

Instruksi besar "Buka mata dan tatap kamera selama 3 detik untuk mematikan alarm" tampil di kartu Live dan di video, dengan bar progres 0–3 detik yang kembali ke 0 saat direset (beserta alasannya), lalu "Lulus". Setelah lulus:
- Status turun ke hasil model saat itu, paling tinggi LELAH, dan riwayat voting dikosongkan.
- Waktu dari masuk BAHAYA sampai lulus disimpan sebagai waktu respons (kejadian `uji_lulus`).
- **Masa tenggang 10 detik.** Jendela yang masih berisi data sebelum lulus diabaikan. BAHAYA hanya bisa menyala lagi kalau ada penutupan mata baru (lebih dari 0.5 detik) setelah lulus. LELAH tetap bisa tampil. Setelah 10 detik, aturan biasa berlaku lagi.

Untuk menyetel ambang dengan kamera asli, jalankan `python python/engine.py --debug-ack` (bisa ditambah `--preview`). Video menampilkan EAR relatif, pitch relatif, detik uji, dan jumlah reset.

Tombol merah "Matikan alarm (darurat)" di sidebar (dengan konfirmasi) melepas alarm dengan aturan yang sama dan dicatat sebagai kejadian `alarm_darurat`. Waktunya tidak dihitung sebagai waktu respons.

**Cek Kesiapan.** Engine yang sedang berjalan membaca permintaan dari halaman Cek Kesiapan (tabel `commands`, diperiksa tiap 1 detik), lalu menilai 60 detik video. Dari SIAGA engine masuk mode CEK_KESIAPAN; saat sesi berjalan, cek ikut berjalan di dalam sesi.
- Cek memakai baseline tersimpan milik pengguna yang dipilih dan tidak pernah kalibrasi ulang. Profil tanpa baseline ditolak. Untuk model `*_dkal`, patokan kalibrasi 30 detik juga diambil dari profil. Patokan ini disimpan oleh halaman Kalibrasi, saat sesi pertama pengguna, atau saat engine dijalankan dengan `--user A --calibrate`. Profil yang belum punya patokan ini ditolak.
- Setiap jendela dinilai dengan aturan status yang sama (voting dan ambang BAHAYA).
- Hasilnya:
  - **Siap**: minimal 90% SAFE dan tanpa BAHAYA.
  - **Sebaiknya istirahat dulu**: ada BAHAYA atau LELAH minimal 50%.
  - **Kurang fit**: sisanya, yaitu LELAH 20% atau lebih, atau SAFE di bawah 90%.

  Kasus "SAFE di bawah 90% tetapi LELAH di bawah 20%" tidak diatur SOFTWARE.md, jadi dimasukkan ke Kurang fit.
- Kalau lebih dari separuh jendela tanpa wajah, cek dinyatakan gagal.
- Pemantauan biasa tetap berjalan selama cek, jadi alarm tetap bisa menyala.
- Perintah yang dibuat sebelum engine berjalan ditandai kedaluwarsa saat engine mulai.

**Penjelasan peringatan.** Setiap jendela LELAH dan BAHAYA diberi alasan singkat di kolom `reason`, misalnya "Mata tertutup 2.3 detik · PERCLOS 78% (saat segar 5%) · kepala menunduk".
- **Cara menghitung.** Enam fitur wajah (mata tertutup terlama, PERCLOS, bukaan mata relatif, kepala menunduk, mulut terbuka atau menguap, jumlah kedip) dibandingkan dengan rata-rata dan simpangan baku kelas SAFE. Paling banyak 3 fitur yang menyimpang minimal 2 simpangan baku ke arah kantuk ditampilkan. Ambang dan jumlahnya diatur di `config.yaml` bagian `explain`.
- **Sumber statistik.** `safe_stats` di `reports/model_card.json`. Selama file itu belum ada, statistik dihitung dari baris SAFE `data/dataset_v2.csv`, dan engine mencetak sumber yang dipakai saat mulai.
- **Fitur pribadi.** Bukaan mata dan sudut kepala sudah relatif terhadap baseline pengguna.
- **Yang tidak dipakai.** Suhu, kelembapan, dan cahaya tidak dijadikan alasan, karena ketiganya faktor risiko, bukan tanda kantuk.
- **Tanpa tanda menonjol.** Kalau tidak ada fitur yang menonjol, alasannya ditulis jujur: keputusan dari gabungan beberapa tanda.
- **Tempat tampil.** Alasan tampil di kartu status Live, daftar peringatan dan kejadian di Riwayat, dan bagian "Kenapa alarm berbunyi" di Laporan Sesi.

**Daftar uji manual dengan hardware asli** (belum bisa diuji otomatis):

| Uji | Hasil yang diharapkan |
|---|---|
| Duduk normal, menatap kamera | Dashboard SAFE, LED hijau, relay mati, buzzer diam |
| Peragakan LELAH (menguap, kedip lambat) | LELAH, LED kuning, kipas dan lampu menyala |
| Peragakan BAHAYA (mata tertutup 2–5 detik) | BAHAYA, LED merah, relay menyala, buzzer berbunyi; kejadian "Masuk BAHAYA" di Riwayat |
| Tutup wajah lebih dari 5 detik | Kejadian "Wajah tidak terlihat" tercatat |
| Cabut daya ESP32-CAM, lalu sambungkan lagi | Kejadian "Kamera terputus", engine mencoba menyambung ulang, lalu "Kamera tersambung lagi"; header dashboard menunjukkan titik Kamera merah selama terputus |
| `python python/engine.py` lalu buka dashboard | Header SIAGA, titik Kamera/Serial/Model hijau, video live tampil di Live dan Kalibrasi dengan kotak wajah dan titik mata, LED hijau |
| Kalibrasi → Mulai kalibrasi, duduk tegak | Hitung mundur, bilah kemajuan, lima cek kualitas hijau, "Kalibrasi berhasil", tombol Mulai sesi muncul |
| Kalibrasi sambil menoleh, menjauh, atau menutup mata | Kalibrasi diulang dengan alasan (kepala belum tegak, wajah terlalu kecil, mata tertutup terlalu lama), gagal setelah 3 kali |
| Mulai sesi → Hentikan sesi dari sidebar | Header SESI lalu SIAGA; LED kembali hijau, relay dan buzzer mati |
| Cabut kabel USB ESP32 saat berjalan | Kejadian "Serial ESP32 terputus", engine tetap jalan |
| Setelah BAHAYA, buka mata dan tatap kamera 3 detik (boleh kedip normal) | Bar progres penuh, "Lulus", buzzer berhenti, status turun; kejadian "Lulus uji kesadaran (waktu respons ... detik)" |
| Saat uji, tutup mata ±1 detik, menunduk, atau menoleh keluar kamera | Bar kembali ke 0 dengan alasannya; alarm tetap menyala |
| Dalam 10 detik setelah lulus, tetap membuka mata | BAHAYA tidak menyala lagi |
| Dalam 10 detik setelah lulus, tutup mata 2–3 detik | BAHAYA boleh menyala lagi |
| `--debug-ack`: duduk normal lalu menunduk | Angka EAR relatif sekitar 1.0 saat mata terbuka; pitch relatif naik saat menunduk. Setel `open_ratio` dan `max_pitch_up` dari angka ini bila perlu |
| Tekan "Matikan alarm (darurat)" di Live saat BAHAYA | Buzzer berhenti; kejadian "Alarm dimatikan lewat tombol darurat" |
| Halaman Cek Kesiapan → Mulai cek, tatap kamera 60 detik | Bilah kemajuan berjalan, lalu hasil Siap/Kurang fit/Istirahat muncul di halaman |
| Ctrl+C saat status BAHAYA | Semua aktuator mati (LED hijau, relay mati, buzzer diam) |

**Menjalankan tanpa hardware** (dari folder proyek, bukan dari `python/`):
```
python python/simulator.py --mode riwayat --user Demo
python python/simulator.py --mode skenario --user Demo
streamlit run app/Live.py
```

| Perintah | Fungsi |
|---|---|
| `--mode riwayat` | Data buatan 14 hari (`--days`) untuk halaman Pola Kantuk dan Cek Kesiapan. Menjalankan ulang akan mengganti data riwayat lama milik pengguna itu. |
| `--mode skenario` | Perjalanan 10 menit (`--minutes`) yang makin lelah: SAFE, LELAH, lalu beberapa episode BAHAYA dengan uji kesadaran buatan. Tombol darurat, Hentikan sesi, dan Cek Kesiapan (untuk pengguna simulasi) juga ditanggapi; kalibrasi dan mulai sesi ditolak karena simulator tidak memakai kamera. Berjalan waktu nyata; `--speed 3` mempercepat. |
| `--mode replay` | Memutar ulang `data/dataset_v2.csv` (satu baris = 3 detik) dan memprediksinya dengan model asli. 10 baris pertama tiap sesi dipakai sebagai kalibrasi awal sesi, sama seperti saat pelatihan. Butuh `models/shiftguard_model.joblib`. Karena model dilatih dari data yang sama, mode ini hanya untuk demo alur, bukan bukti akurasi. |

Mode skenario dan replay mengisi `engine_state` (dengan tanda simulasi) dan mengirim gambar placeholder abstrak, bukan wajah, berlabel "MODE SIMULASI" ke `http://127.0.0.1:8765/stream`, sehingga header dan video di dashboard bisa dicoba tanpa hardware. `--no-stream` mematikannya.

Mode riwayat menolak nama pengguna nyata (profil yang dibuat lewat halaman Pengaturan) supaya riwayat asli tidak tercampur data buatan. Semua halaman menampilkan label **MODE SIMULASI** atau **DATA SIMULASI** saat datanya dari simulator.

**Halaman dashboard**

Tema gelap (`.streamlit/config.toml`). Warna status sama di semua halaman: hijau SAFE, kuning LELAH, merah BAHAYA, abu-abu SIAGA. Header setiap halaman: ShiftGuard, pengguna, mode engine, titik kamera/Serial/model, dan label MODE SIMULASI bila datanya dari simulator. Sidebar berisi navigasi dan tombol kendali engine: Mulai sesi, Hentikan sesi, Kalibrasi, Cek Kesiapan, dan Matikan alarm (darurat) dengan konfirmasi.

| Halaman | Isi |
|---|---|
| Live | Kiri: video live. Kanan: kartu status besar (sejak kapan dan alasannya; berkedip merah dengan instruksi uji kesadaran dan bar progres 0–3 detik saat BAHAYA), batang probabilitas tiga kelas, kartu PERCLOS, mata tertutup terlama, dan menguap, kartu suhu/kelembapan/cahaya beserta catatan risiko. Di bawahnya grafik 5 menit terakhir. Diperbarui tiap 1 detik. |
| Kalibrasi | Pilih atau buat pengguna, info baseline (umur, peringatan lama atau malam hari), tombol Mulai kalibrasi, instruksi besar, hitung mundur, bilah kemajuan, cek kualitas, tombol Batalkan, lalu Mulai sesi setelah berhasil. |
| Riwayat | Grafik probabilitas kantuk dan PERCLOS dengan latar warna status, grafik suhu dan LDR pada sumbu waktu yang sama, daftar kejadian, pilihan sesi. |
| Laporan Sesi | Durasi, persentase waktu tiap status, episode BAHAYA, kapan pertama LELAH, waktu respons, rekomendasi istirahat (2 episode BAHAYA dalam 30 menit), unduh CSV dan PNG. |
| Model | Kartu metrik dari `models/model_card.json` (F1 makro, recall BAHAYA, akurasi, data latih), batasan, grafik dari `reports/figures/`, dan isi JSON/MD laporan. |
| Pola Kantuk | Heatmap jam × hari, risiko per lama bekerja, kelompok suhu, kelompok cahaya, dan tren waktu respons uji kesadaran. Semua ukuran risiko dibagi lama pemakaian; kelompok di bawah 30 menit ditandai "data belum cukup". |
| Cek Kesiapan | Tombol mulai cek 60 detik (dijalankan engine), bilah kemajuan, hasil terakhir, perbandingan PERCLOS dan laju kedip dengan normal pengguna, tren dari hari ke hari. |
| Asisten | Jawaban dari ringkasan angka sesi lewat template offline, Gemini, atau Ollama (pilihan di sidebar), dengan JSON yang dipakai bisa dibuka. |
| Pengaturan | Buat pengguna baru dengan persetujuan data, ekspor data saya (CSV), hapus data saya dengan konfirmasi. |

**Data dan privasi.** Engine dan simulator menulis ke `data/live.db` (SQLite, mode WAL); dashboard hanya membaca, kecuali tabel `commands` (pilih pengguna, kalibrasi, mulai/hentikan sesi, cek kesiapan, matikan alarm) serta pembuatan profil dan penghapusan data. Dashboard tidak pernah membuka kamera atau Serial. Baseline per pengguna ada di `data/profiles/<nama>.json`. Kedua lokasi itu masuk `.gitignore`. Video dan foto wajah tidak pernah disimpan. Statistik penggunaan Streamlit dimatikan di `.streamlit/config.toml`.

**Asisten LLM (opsional).** Sistem inti tidak pernah bergantung pada LLM, dan LLM tidak pernah mengendalikan aktuator.
- **Gemini.** Salin `.env.example` menjadi `.env`, isi `GEMINI_API_KEY`, lalu pilih Gemini di sidebar halaman Asisten. `.env` sudah ada di `.gitignore`. Model bawaan `gemini-3.8-flash` bisa diganti di `config.yaml` (`assistant.gemini_model`) atau lewat `GEMINI_MODEL` di `.env`.
- **Ollama.** Jalankan `ollama serve` dan unduh modelnya (`ollama pull llama3.2`), lalu pilih Ollama di sidebar. Ollama tidak butuh internet.
- **Isi yang dikirim.** LLM hanya menerima JSON ringkasan sesi, aturan istirahat, dan kalimat pola pribadi, bukan video atau data mentah.
- **Pemeriksaan angka.** Setiap angka di jawaban LLM dicek terhadap JSON itu. Kalau ada angka yang tidak ada di data, jawaban LLM dibuang dan diganti template.
- **Cadangan offline.** Tanpa key, tanpa internet (misalnya saat tersambung ke WiFi kamera), saat Ollama mati, atau saat terjadi error, jawaban memakai template offline. Penyebabnya ditulis di bawah jawaban.

**Format model untuk tim yang melatih.** Engine dan simulator mode replay membaca:
- `models/shiftguard_model.joblib`: dict berisi `model` (estimator scikit-learn dengan `predict_proba`, kelas 0/1/2), `features` (urutan nama fitur input, harus bagian dari `features.MODEL_INPUTS`, yaitu `FEATURES` di `common.py` ditambah fitur `*_dkal`), dan `version` (teks). Pipeline yang dilatih dari DataFrame juga diterima; daftar fitur diambil dari `feature_names_in_`.
- Jika model memakai `temp`, `hum`, atau `ldr`, model harus tetap bisa memprediksi saat nilai itu kosong (Serial putus atau `DHT_FAIL`), misalnya dengan `SimpleImputer` di pipeline. Engine memeriksa ini saat mulai dan berhenti dengan pesan jelas jika gagal.
- `reports/model_card.json`: minimal `version`, `features`, dan `safe_stats` berbentuk `{"perclos": {"mean": 0.05, "std": 0.09}, ...}` dari baris SAFE data latih, untuk penjelasan setiap peringatan. Fitur yang dipakai penjelasan: `longest_closure_s`, `perclos`, `ear_rel_mean`, `pitch_delta_max`, `mar_max`, `blink_count`.

**Tes.** `python -m pytest tests` (sekitar 40 detik, tanpa hardware dan tanpa internet) menjalankan:
- tes asli tim: fitur, perekam, dan pengecek dataset;
- jendela geser, yang hasilnya identik dengan perekam dataset saat digeser 3 detik;
- pemuat model, termasuk penolakan model tanpa imputer;
- parser Serial (baris normal, `DHT_FAIL`, baris rusak);
- engine dengan kamera dan port Serial tiruan, termasuk fail-safe Ctrl+C dan error saat BAHAYA;
- uji kesadaran pada 5, 10, dan 15 fps dengan urutan data buatan (mata terbuka 3 detik, kedip singkat, mata tertutup 1 detik, setengah terpejam, kepala menunduk, wajah hilang sesaat dan lama, frame terputus), masa tenggang 10 detik, dan BAHAYA lagi dengan penutupan mata baru;
- alarm bertahan, tombol darurat, dan Cek Kesiapan lewat tabel `commands`;
- penjelasan peringatan;
- database, voting status, ringkasan sesi, pola kantuk, simulator;
- asisten, termasuk penolakan jawaban LLM yang memuat angka karangan dan fallback saat offline;
- layanan engine: alur perintah dashboard (pilih pengguna → kalibrasi → mulai sesi → matikan alarm → hentikan sesi), transisi mode SIAGA/KALIBRASI/SESI/CEK_KESIAPAN/MATI, penolakan perintah saat sibuk, dan cara lama `--user`;
- cek kualitas kalibrasi dengan data buatan (wajah hilang, tidak di tengah, terlalu kecil, kepala miring atau bergerak, gambar gelap, kedip panjang, ulang lalu gagal);
- server stream: menolak bind dan klien di luar 127.0.0.1, MJPEG ke localhost, batas fps, tidak menulis ke disk;
- siklus penuh SAFE → BAHAYA → lulus → SAFE tiga kali berturut-turut dengan kamera dan Serial tiruan (kamera tidak pernah dilepas, stream terus mengirim frame, sesi tetap sama, Serial 0, 2, 0, 2, 0, 2, 0), watchdog 3 detik tanpa frame, dan exception di satu frame yang tidak menghentikan loop;
- AppTest yang membuka kesembilan halaman dashboard lewat router dengan data simulasi dan dengan database kosong, termasuk tombol yang mengirim perintah ke engine.

| Diuji otomatis | Hanya bisa diuji dengan hardware atau layanan asli |
|---|---|
| Logika engine, voting, alarm bertahan, uji tatap 3 detik, Cek Kesiapan, penjelasan, fail-safe `0` (dengan port Serial tiruan) | LED, relay, buzzer, dan OLED benar-benar mengikuti status (daftar uji manual di atas) |
| Engine asli dengan MediaPipe pada video tanpa wajah dan port COM yang tidak ada (dicoba manual saat pengembangan) | Deteksi wajah, bukaan mata, dan pitch dari ESP32-CAM pada jarak dan cahaya nyata (ambang uji kesadaran mungkin perlu disetel dengan `--debug-ack`) |
| Semua halaman dashboard tampil tanpa error | Akurasi model pada kantuk sungguhan (data latih masih diperagakan) |
| Format permintaan Gemini dan Ollama (dengan server tiruan) | Jawaban Gemini asli (butuh key) dan Ollama asli (butuh Ollama terpasang) |

## Catatan

`shiftguard_rule.py` adalah baseline rule-based (ambang EAR/MAR/pitch). Pedoman SIC melarang sistem inti rule-based, sehingga file ini hanya menjadi pembanding. Sistem inti memakai model ML di `models/shiftguard_model.joblib`.
