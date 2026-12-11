# ShiftGuard AIoT — Instruksi Software (Engine, Dashboard, Asisten)

Dokumen ini untuk anggota tim (atau Claude Code) yang mengerjakan bagian software. Baca juga `MODELING.md`, karena engine memakai model dan fungsi fitur dari sana. Hardware dan firmware sudah jadi dan sudah dites. **Jangan ubah firmware, pin, atau protokol Serial.**

## 1. Tujuan

Membuat ShiftGuard terasa seperti **produk jadi**, bukan sekadar skrip: sistem real-time yang keputusannya dari model ML, menggerakkan aktuator lewat IoT, dan punya dashboard yang menjelaskan apa yang terjadi kepada pengguna dan juri.

## 2. Syarat pedoman SIC Stage 3 yang harus terpenuhi

| Syarat pedoman | Komponen yang memenuhi |
|---|---|
| Aktuator dipicu prediksi model, bukan if-else manual | `engine.py`: `model.predict` → perintah `0/1/2` ke ESP32 |
| Komunikasi IoT (Serial/MQTT/HTTP) | Serial ESP32 ↔ laptop, HTTP stream ESP32-CAM → laptop |
| Dashboard Streamlit: data real-time, hasil prediksi, minimal 1 grafik historis | Halaman Live dan Riwayat |
| Mode simulasi boleh | `simulator.py`, dashboard tetap jalan tanpa hardware |
| (Opsional) asisten LLM: tidak mengarang nilai sensor, sistem inti jalan tanpa internet, tanpa API key di kode | Halaman Asisten, key lewat variabel lingkungan, fallback offline |

## 3. Aturan proyek (dari CLAUDE.md)

- Jangan menambah sensor di luar kit. Dilarang: MPU6050, MAX30102, MQ-135, PIR, IR Obstacle, sensor suara.
- Kode modular, tanpa komentar, tanpa boilerplate berlebihan.
- Fail-safe: setiap proses yang membuka Serial wajib mengirim `0` saat keluar, termasuk saat error atau Ctrl+C.
- Tidak ada API key di kode, di repo, atau di laporan. Pakai `.env` dan masukkan `.env` ke `.gitignore`.

## 4. Hardware dan protokol yang sudah ada (jangan diubah)

- ESP32 DevKit di **COM7**, 115200 baud. Mengirim `TEMP:<f>,HUM:<f>,LDR:<int>` tiap 2 detik (`DHT_FAIL,LDR:<int>` kalau DHT gagal). Menerima satu karakter: `0` SAFE (LED hijau, relay mati, buzzer diam), `1` LELAH (LED kuning, kipas dan lampu nyala), `2` BAHAYA (LED merah, relay nyala, buzzer bunyi). OLED menampilkan status dan suhu.
- ESP32-CAM membuat WiFi `ShiftGuard-CAM`, stream di `http://192.168.4.1:81/stream`. **Hanya satu klien stream sekaligus.** Laptop tidak punya internet selama tersambung ke WiFi kamera.
- ESP32-CAM diberi daya dari powerbank, DevKit dari USB laptop.

Akibat dua batasan di atas: **hanya satu proses** yang boleh membuka kamera dan Serial. Dashboard tidak boleh membuka keduanya langsung.

## 5. Arsitektur

```
ESP32-CAM ──HTTP MJPEG──► engine.py ──Serial '0/1/2'──► ESP32 DevKit ──► LED, OLED, relay, buzzer
                             ▲   │
           ESP32 DevKit ─────┘   │  TEMP/HUM/LDR lewat Serial
                                 ▼
                         data/live.db (SQLite, mode WAL)
                                 ▼
                         dashboard (Streamlit, baca saja)
                                 ▼
                         asisten (opsional, LLM atau template offline)

simulator.py ──► data/live.db   (pengganti engine.py saat tidak ada hardware)
```

## 6. Komponen

### 6.1 `python/engine.py` (inti sistem)

1. Muat `models/shiftguard_model.joblib`. Periksa daftar fitur cocok dengan `features.py`. Kalau tidak cocok, berhenti dengan pesan jelas.
2. Buka kamera (default URL ESP32-CAM, argumen `--source 0` untuk webcam) dengan reconnect, dan buka Serial COM7. Kalau Serial gagal, tetap jalan tanpa aktuator dan tulis peringatan.
3. Kalibrasi per orang 3 detik di awal sesi. Simpan baseline ke `data/profiles/<nama>.json` supaya bisa dipakai ulang (argumen `--user`).
4. Hitung fitur memakai **fungsi yang sama persis** dengan perekam dataset (`common.py`). Jendela 3 detik, **digeser tiap 1 detik** (sliding), supaya respons cepat.
5. Prediksi dengan `predict_proba`. Status final = voting mayoritas 3 prediksi terakhir, dengan satu pengecualian: kalau probabilitas BAHAYA ≥ ambang (default 0.6, bisa diatur di config), langsung BAHAYA. Kedua aturan ini adalah pengolahan keluaran model, bukan aturan manual pada fitur, dan harus dijelaskan di laporan.
6. Kirim perintah ke ESP32 **hanya saat status berubah**.
7. Catat ke SQLite: setiap jendela (waktu, fitur utama, suhu, kelembapan, LDR, probabilitas tiap kelas, status) dan setiap kejadian (mulai sesi, masuk BAHAYA, wajah hilang lebih dari 5 detik, kamera putus, Serial putus).
8. Jendela preview OpenCV opsional (`--preview`), menampilkan status, probabilitas, dan landmark mata.
9. `finally`: kirim `0`, tutup Serial, tutup kamera, tandai sesi selesai di database.

### 6.2 `python/storage.py`

SQLite `data/live.db` dengan `PRAGMA journal_mode=WAL` supaya engine menulis dan dashboard membaca bersamaan tanpa saling kunci. Tabel minimal:
- `sessions(id, user, started_at, ended_at, source, model_version)`
- `windows(session_id, ts, ear_rel_mean, perclos, longest_closure_s, mar_max, pitch_delta_max, temp, hum, ldr, p_safe, p_lelah, p_bahaya, state)`
- `events(session_id, ts, type, detail)`
- `commands(id, ts, type, payload, status)` untuk permintaan dari dashboard ke engine
- `readiness(user, ts, verdict, safe_pct, lelah_pct, bahaya_pct, perclos, blink_rate)`
- Kolom `reason` di tabel `windows` untuk penjelasan peringatan

### 6.3 `python/simulator.py`

Menulis data ke database dengan format yang sama seperti engine, tanpa hardware:
- Mode `replay`: memutar ulang baris dari `data/dataset_v2.csv` (atau `data/dataset_v1.csv` kalau v2 belum ada) dan memprediksinya dengan model asli.
- Mode `skenario`: perjalanan buatan 10 menit yang makin lama makin lelah (SAFE → LELAH → BAHAYA), untuk demo dan pengembangan dashboard.
- Mode `riwayat`: data buatan beberapa hari dengan variasi jam, suhu, cahaya, dan lama sesi, untuk halaman Pola Kantuk Saya.
Dashboard menampilkan label "MODE SIMULASI" yang jelas saat data berasal dari simulator.

### 6.4 `app/` (dashboard Streamlit, multipage)

Pembaruan otomatis tiap 1 detik dengan `st.fragment(run_every=1)` (butuh Streamlit 1.37 atau lebih baru, tulis di `requirements.txt`). Dashboard hanya membaca database.

1. **Live**
   - Kartu status besar dengan warna yang sama dengan LED (hijau, kuning, merah).
   - Probabilitas tiga kelas (bar), PERCLOS, durasi mata tertutup terpanjang, jumlah menguap.
   - Suhu, kelembapan, cahaya beserta keterangan risikonya (misalnya "ruangan gelap meningkatkan risiko kantuk").
   - Indikator koneksi: kamera, Serial, model, dan mode (live atau simulasi).
2. **Riwayat**
   - Grafik garis probabilitas kantuk dan PERCLOS sepanjang sesi, dengan area berwarna sesuai status.
   - Grafik suhu dan cahaya pada sumbu waktu yang sama.
   - Daftar kejadian (waktu masuk BAHAYA, wajah hilang, dan lain-lain).
   - Pilihan sesi dari database.
3. **Laporan Sesi**
   - Ringkasan: durasi, persentase waktu di tiap status, jumlah episode BAHAYA, waktu pertama kali LELAH, kondisi lingkungan rata-rata.
   - **Rekomendasi istirahat** kalau dalam 30 menit ada 2 episode BAHAYA atau lebih. Ini saran di dashboard, tidak mengubah aktuator.
   - Tombol unduh CSV data sesi dan grafik PNG.
4. **Model**
   - Menampilkan isi `reports/`: tabel perbandingan model, confusion matrix, permutation importance, ablation, dan `model_card.json`. Juri bisa melihat bukti ML langsung dari aplikasi.
5. **Pola Kantuk Saya (insight pribadi)**
   - Tujuan: menunjukkan kapan dan dalam kondisi apa pengguna paling rawan, dari **riwayat pemakaian nyata** yang terkumpul di database selama beberapa hari.
   - Ukuran yang dipakai: **episode BAHAYA per jam pemakaian** dan **persentase waktu LELAH**, selalu dibagi dengan lama waktu yang dihabiskan di kondisi itu. Tanpa pembagian ini, kondisi yang paling sering dialami akan terlihat paling berbahaya padahal belum tentu.
   - Grafik:
     - Heatmap **jam dalam sehari × hari dalam seminggu**: risiko per jam pemakaian.
     - Grafik **lama berkendara/bekerja dalam sesi** (0–30, 30–60, 60–120, lebih dari 120 menit) terhadap risiko, karena kantuk umumnya naik seiring lamanya bekerja tanpa istirahat.
     - Batang risiko per **kelompok suhu** (misalnya di bawah 26, 26–29, 29–32, di atas 32 °C) dan per **kelompok cahaya** (terang, sedang, gelap, dari LDR).
   - Setiap kelompok menampilkan **berapa menit datanya**. Kelompok dengan data kurang dari 30 menit ditandai "data belum cukup" dan tidak boleh disimpulkan.
   - Kalimat ringkasan otomatis, misalnya: "Risiko Anda paling tinggi pukul 02.00–04.00 dan setelah 90 menit bekerja tanpa istirahat." Hanya ditampilkan kalau datanya cukup.
   - **Pengingat proaktif**: kalau sesi dimulai di jam rawan pengguna atau sudah melewati durasi rawannya, dashboard menampilkan saran istirahat lebih awal. Saran saja, tidak mengubah aktuator.
   - Wajib ada catatan di halaman: ini **pola keterkaitan dari data pribadi, bukan bukti sebab-akibat**, karena jam, cahaya, dan suhu saling berkaitan (malam hari biasanya juga gelap dan lebih dingin).
   - Untuk demo, simulator menyediakan mode `riwayat` yang membuat data buatan beberapa hari dengan pola jelas. Halaman menampilkan label "DATA SIMULASI" saat memakai data ini. **Jangan memakai dataset rekaman peragaan untuk halaman ini**, karena kondisinya diatur saat merekam, bukan pola alami.
6. **Cek Kesiapan**
   - Lihat bagian 6.8 B.
7. **Asisten (opsional)**
   - Lihat bagian 6.5. Asisten boleh memakai ringkasan dari halaman Pola Kantuk Saya sebagai masukan, dengan aturan yang sama: tidak mengarang angka.

Desain: rapi, satu warna aksen per status, angka besar dan mudah dibaca dari jauh (untuk video demo), label dalam bahasa Indonesia.

### 6.5 Asisten (LLM opsional)

- Penyedia: Gemini (key dari variabel lingkungan `GEMINI_API_KEY`) atau Ollama lokal. Pilihan di sidebar.
- Masukan ke LLM **hanya** ringkasan sesi dalam bentuk JSON yang dihitung dari database. Prompt sistem melarang mengarang angka, dan setiap angka di jawaban harus berasal dari JSON itu. Tampilkan JSON yang dipakai di bawah jawaban (bisa dibuka-tutup) supaya bisa dicek.
- Kalau tidak ada internet atau key, pakai **ringkasan template offline** dari data yang sama. Sistem inti tidak pernah bergantung pada LLM.
- LLM **tidak pernah** mengendalikan aktuator.
- Contoh pertanyaan: "Kenapa tadi alarm bunyi?", "Kapan saya mulai lelah?", "Apa yang sebaiknya saya lakukan?".

### 6.6 Data pengguna dan privasi

Supaya pola kantuk tiap orang bisa dipelajari, ShiftGuard menyimpan riwayat pemakaian per pengguna. Aturannya:
- **Yang disimpan hanya angka**: fitur per jendela (EAR, PERCLOS, MAR, pitch), probabilitas, status, suhu, kelembapan, LDR, waktu, dan nama atau ID pengguna. **Video dan foto wajah tidak pernah disimpan**, hanya diproses di memori lalu dibuang.
- Data disimpan **lokal** di `data/live.db`, tidak dikirim ke internet. Asisten LLM hanya menerima ringkasan angka, dan hanya kalau pengguna memakai fitur itu.
- Profil per pengguna (`data/profiles/<nama>.json`) berisi baseline kalibrasi dan ringkasan pola.
- Saat pengguna baru dibuat, tampilkan persetujuan singkat: data apa yang disimpan dan untuk apa.
- Halaman pengaturan menyediakan tombol **ekspor data saya** (CSV) dan **hapus data saya** (menghapus semua sesi dan profil pengguna itu, dengan konfirmasi).
- Tulis kebijakan ini di laporan dan sebut di video. Juri menilai produk yang memikirkan privasi sejak awal.

### 6.7 Konfigurasi

`config.yaml` berisi port Serial, URL kamera, ambang probabilitas BAHAYA, panjang voting, dan lokasi model. Tidak ada rahasia di file ini. `.env.example` berisi nama variabel tanpa nilai.

### 6.8 Fitur unggulan tambahan

Ketiga fitur ini **tidak butuh dataset baru dan tidak butuh hardware baru**. Semuanya memakai kamera, model, dan fungsi fitur yang sudah ada. ShiftGuard tidak punya speaker untuk suara, jadi semua penjelasan tampil di dashboard.

#### A. Uji kesadaran sebelum alarm berhenti

Tujuan: mencegah alarm dimatikan oleh orang yang masih setengah tidur.
- Saat model memutuskan BAHAYA, engine mengirim `2` dan **mempertahankan status BAHAYA** sampai pengguna lulus uji kesadaran, walaupun prediksi berikutnya sudah SAFE.
- Uji kesadaran: **mata terbuka sambil menatap kamera selama 3 detik berturut-turut**. Syarat tiap saat:
  - mata terbuka: EAR dibagi EAR baseline pengguna di atas 0.8;
  - wajah terdeteksi dan kepala tegak menghadap kamera: pitch tidak lebih dari 0.08 di atas pitch baseline.
- Kedip normal yang singkat (mata tertutup kurang dari 0.5 detik) tidak mereset hitungan, tapi waktunya juga tidak ikut dihitung. Mata tertutup lebih dari 0.5 detik, kepala menunduk, atau wajah hilang lebih dari 0.5 detik mereset hitungan ke 0.
- Hitungan memakai waktu (stempel waktu frame), bukan jumlah frame, sehingga tetap benar pada kamera 5–15 fps. Jeda antarframe lebih dari 0.5 detik dianggap wajah tidak terlihat.
- Semua ambang ada di `config.yaml` bagian `awareness` (`hold_s`, `open_ratio`, `max_pitch_up`, `blink_s`, `face_gap_s`, `grace_s`).
- Setelah lulus, status turun ke hasil model saat itu (paling tinggi LELAH) dan riwayat voting dikosongkan. Waktu dari masuk BAHAYA sampai lulus disimpan sebagai **waktu respons** di tabel `events` (kejadian `uji_lulus`). Angka ini juga dipakai di laporan sesi dan halaman Pola Kantuk.
- **Masa tenggang 10 detik** setelah lulus: jendela fitur yang masih berisi data dari sebelum lulus diabaikan, dan BAHAYA hanya boleh masuk lagi jika ada penutupan mata baru (lebih dari 0.5 detik) setelah waktu lulus. LELAH tetap bisa tampil. Setelah masa tenggang, aturan biasa berlaku lagi.
- Dashboard halaman Live dan overlay video menampilkan instruksi besar: "Buka mata dan tatap kamera selama 3 detik untuk mematikan alarm", dengan bar progres 0 sampai 3 detik yang kembali ke 0 kalau direset, lalu "Lulus".
- Engine dengan `--debug-ack` menampilkan EAR relatif, pitch relatif, detik uji, dan jumlah reset di overlay video, untuk menyetel ambang.
- Tombol **"Matikan alarm (darurat)"** di dashboard untuk keadaan tertentu (misalnya demo atau kamera bermasalah). Dashboard menulis permintaan ke tabel `commands`, engine membacanya, menjalankannya, dan mencatatnya sebagai kejadian.
- Masuk ke status BAHAYA tetap 100% dari model. Uji kesadaran hanya mengatur kapan status BAHAYA boleh dilepas. Jelaskan ini di laporan.
- Unit test pada 5, 10, dan 15 fps dengan urutan data buatan: mata terbuka 3 detik (lulus), kedip singkat di tengah (tetap lulus), mata tertutup 1 detik di tengah (reset), kepala menunduk (reset), wajah hilang kurang dari 0.5 detik (tidak reset), dan masuk BAHAYA lagi setelah masa tenggang dengan penutupan mata baru.

#### B. Cek Kesiapan sebelum shift

Tujuan: pencegahan sebelum berangkat, bukan hanya alarm saat sudah ngantuk.
- Halaman dashboard baru **Cek Kesiapan**. Pengguna memilih nama, lalu menekan "Mulai cek". Dashboard menulis permintaan ke tabel `commands`, engine menjalankan cek 60 detik dan menulis hasilnya ke tabel `readiness`.
- **Wajib memakai baseline dari profil pengguna** yang dikalibrasi saat dia segar. Jangan kalibrasi ulang saat cek, karena baseline dari orang yang sedang lelah membuat cek tidak berguna. Kalau profil belum ada, minta pengguna kalibrasi dulu saat kondisi segar.
- Selama 60 detik, model memprediksi tiap jendela (geser 1 detik). Hasil dihitung dari prediksi model:
  - **Siap**: minimal 90% jendela SAFE dan tidak ada BAHAYA.
  - **Kurang fit**: LELAH 20% atau lebih, tanpa BAHAYA.
  - **Sebaiknya istirahat dulu**: ada jendela BAHAYA, atau LELAH 50% atau lebih.
  Ambang ini ditaruh di `config.yaml`.
- Tampilkan juga PERCLOS, laju kedip, dan perbandingannya dengan profil pengguna. Simpan riwayat cek supaya terlihat tren dari hari ke hari.
- Tulis batasannya di halaman: cek 60 detik tidak menjamin pengguna bebas kantuk sepanjang shift.

#### C. Penjelasan setiap peringatan

Tujuan: pengguna dan juri tahu **kenapa** alarm bunyi, sehingga peringatan dipercaya dan tidak diabaikan.
- Setiap jendela LELAH atau BAHAYA disertai alasan singkat, misalnya: "Mata tertutup 2.3 detik · PERCLOS 78% (normal Anda 8%) · kepala menunduk."
- Cara menghitung: bandingkan fitur jendela dengan rata-rata dan simpangan baku kelas SAFE dari data latih (disimpan di `model_card.json` saat training), lalu ambil 2–3 fitur yang paling menyimpang. Fitur pribadi seperti EAR dibandingkan dengan profil pengguna.
- Alasan disimpan di kolom `reason` tabel `windows`, lalu ditampilkan di kartu status halaman Live, di daftar kejadian halaman Riwayat, dan di laporan sesi.
- Pakai kalimat Indonesia sederhana. Jangan tampilkan nama variabel seperti `ear_rel_mean` ke pengguna.

## 7. Pembeda dari proyek juara sebelumnya

Juara kategori universitas SIC Batch 5 (tim BINUS, proyek "Daely") juga membuat deteksi kantuk pengemudi dengan ESP32-CAM dan LCD I2C. Artinya ide ini **terbukti disukai juri**, tapi kita harus jelas lebih maju. Pembeda ShiftGuard yang harus terlihat di aplikasi, laporan, dan video:

1. **Keputusan dari model ML yang divalidasi jujur** (lintas orang atau sesi), bukan ambang tetap.
2. **Kalibrasi per orang**: mata tiap orang berbeda ukurannya, jadi baseline pribadi mengurangi alarm palsu. Alarm palsu membuat pengguna mengabaikan peringatan.
3. **Respons bertingkat**: LELAH menyalakan kipas dan lampu dulu (mencegah), BAHAYA baru membunyikan buzzer (membangunkan).
4. **Konteks lingkungan IoT**: suhu, kelembapan, dan cahaya dicatat dan dijelaskan sebagai faktor risiko.
5. **Dashboard, laporan sesi, dan pola kantuk pribadi**: ada riwayat, rekomendasi istirahat, jam dan kondisi rawan tiap pengguna, serta bukti model, bukan hanya alarm.
6. **Jalan sepenuhnya offline**: kamera membuat WiFi sendiri, model lokal, LLM opsional.
7. **Uji kesadaran, Cek Kesiapan, dan penjelasan peringatan**: alarm tidak bisa dimatikan sambil setengah tidur, ada pencegahan sebelum berangkat, dan setiap peringatan ada alasannya.
8. **Transparan soal batasan**: data diperagakan, alat bantu bukan pengganti istirahat.

Kriteria penilaian final SIC Batch 6 mencakup kelayakan, dampak, segmentasi pengguna, alur bisnis, produk final, fitur, pitching, dan rencana ke depan. Siapkan juga di laporan dan video: pengguna sasaran (sopir bus, truk, dan travel; operator shift malam), alur pemakaian, dan rencana pengembangan (casing di dasbor, uji di kendaraan nyata, data kantuk asli).

## 8. Struktur file tambahan

```
python/engine.py
python/storage.py
python/simulator.py
python/assistant.py
app/Live.py
app/pages/1_Riwayat.py
app/pages/2_Laporan_Sesi.py
app/pages/3_Model.py
app/pages/4_Pola_Kantuk.py
app/pages/5_Cek_Kesiapan.py
app/pages/6_Asisten.py
config.yaml
.env.example
.gitignore
tests/
```

## 9. Pengujian

- Unit test: parser Serial (baris normal, `DHT_FAIL`, baris rusak), voting dan ambang status, penulisan dan pembacaan SQLite, ringkasan sesi.
- Uji ujung-ke-ujung tanpa hardware: `simulator.py` + dashboard, semua halaman tampil tanpa error.
- Uji fail-safe: matikan engine dengan Ctrl+C saat status BAHAYA, pastikan `0` terkirim (dengan port Serial tiruan).
- Daftar uji manual dengan hardware asli di `README.md`: normal → hijau; LELAH → kuning dan relay; BAHAYA → merah dan buzzer; cabut kamera → kejadian tercatat dan engine mencoba reconnect; keluar → semua aktuator mati.
- Laporkan dengan jelas mana yang sudah diuji otomatis dan mana yang harus diuji dengan hardware.

## 10. Bahan laporan dan video

- Screenshot tiap halaman dashboard (live dan simulasi), diagram arsitektur di bagian 5, dan alur kerja engine.
- Naskah video 3–7 menit: masalah (microsleep dan kecelakaan), solusi, demo hardware (SAFE → LELAH → BAHAYA dengan aktuator), dashboard dan laporan sesi, bukti model (confusion matrix), batasan dan rencana ke depan.
- Pastikan tidak ada API key atau password WiFi rumah yang terlihat di screenshot dan video.

## 11. Kriteria selesai

- [ ] `python python/engine.py --user A` jalan dengan hardware dan aktuator mengikuti prediksi model.
- [ ] `python python/simulator.py --mode skenario` + `streamlit run app/Live.py` jalan di laptop tanpa hardware.
- [ ] Tujuh halaman dashboard tampil dan terisi.
- [ ] Uji kesadaran, Cek Kesiapan, dan penjelasan peringatan berjalan (6.8), lengkap dengan unit test.
- [ ] Laporan sesi bisa diunduh.
- [ ] Asisten menjawab dari data sesi, dan memakai template offline saat tidak ada internet.
- [ ] Semua tes otomatis lulus.
