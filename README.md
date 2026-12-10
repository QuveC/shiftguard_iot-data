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
  python/patterns.py         analisis "Pola Kantuk Saya" dari data/live.db
  python/early_warning.py    pembuat dataset + uji alur model peringatan dini
  tests/                     pytest (fitur jendela, perekam, pengecek, modeling, pola, peringatan dini)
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

## Catatan

`shiftguard_rule.py` adalah baseline rule-based (ambang EAR/MAR/pitch). Pedoman SIC melarang sistem inti rule-based, sehingga file ini hanya menjadi pembanding. Sistem inti memakai model ML di `models/shiftguard_model.joblib`.
