# Rancangan Model Peringatan Dini ShiftGuard

Status: **rencana pengembangan**. Kode pembuat dataset dan uji alur sudah ada (`python/early_warning.py`), tetapi model ini **belum dilatih dengan data nyata**. Semua angka di `reports/early_warning_simulasi.json` berasal dari data **SIMULASI** dan hanya membuktikan kodenya berjalan.

## 1. Pertanyaan yang dijawab

Model deteksi (bagian 6 MODELING.md) menjawab: *apakah orang ini mengantuk sekarang?*
Model peringatan dini menjawab: *seberapa besar kemungkinan terjadi episode BAHAYA dalam 5 menit ke depan?*

Dengan begitu sistem bisa menyarankan istirahat **sebelum** microsleep terjadi, bukan hanya membunyikan alarm saat sudah terjadi.

## 2. Kenapa tidak bisa dilatih dari dataset peragaan

Di `dataset_v2.csv`, urutan kelas diatur oleh perekam (misalnya SAFE lalu LELAH lalu BAHAYA). Tidak ada perjalanan kantuk yang alami, jadi "BAHAYA dalam 5 menit ke depan" hanya mencerminkan jadwal rekam. Model peringatan dini butuh data pemakaian sungguhan dari `data/live.db`, beberapa minggu, dari beberapa orang.

## 3. Satuan data dan label

| Hal | Rancangan |
|---|---|
| Sumber | Tabel `windows` di `data/live.db` (satu baris per jendela 3 detik: `timestamp, session_id, status, perclos, blink_count, temp, ldr`) |
| Titik prediksi | Setiap 1 menit di dalam sesi, setelah ada riwayat minimal 10 menit |
| Label | `1` jika ada awal episode BAHAYA (status berubah menjadi 2) dalam 5 menit berikutnya, selain itu `0` |
| Titik yang dibuang | Titik yang sedang berstatus BAHAYA, dan titik yang 5 menit ke depannya melewati akhir sesi (masa depannya tidak diketahui) |
| Episode | Jendela BAHAYA berurutan dihitung satu episode |

Catatan: label berasal dari **prediksi model deteksi**, bukan dari pengamatan manusia. Kesalahan model deteksi ikut terbawa. Untuk evaluasi akhir, sebagian episode perlu dicek manual dari rekaman.

## 4. Fitur

| Fitur | Isi | Alasan |
|---|---|---|
| `perclos_rata_5`, `perclos_rata_10` | Rata-rata PERCLOS 5 dan 10 menit terakhir | Tingkat kantuk saat ini |
| `perclos_kemiringan_10` | Kemiringan garis PERCLOS per menit, 10 menit terakhir | Kantuk sedang naik atau turun |
| `kedip_rata_5`, `kedip_kemiringan_10` | Jumlah kedip per menit dan trennya | Kedip melambat atau makin sering menjelang kantuk |
| `porsi_lelah_10` | Porsi waktu berstatus LELAH dalam 10 menit terakhir | Tanda awal dari model deteksi |
| `menit_sesi` | Lama mengemudi atau bekerja sejauh ini | Kelelahan bertambah seiring waktu |
| `jam_sin`, `jam_cos` | Jam dalam bentuk siklus 24 jam | Ritme sirkadian (jam 2 sampai 5 pagi paling rawan) |
| `temp`, `ldr` | Suhu dan cahaya saat ini | Ruangan hangat dan gelap memperberat kantuk |
| Profil risiko pribadi (tahap berikutnya) | Laju episode per jam dari `python/patterns.py` untuk kelompok jam dan lama sesi yang sesuai | Pola tiap orang berbeda |

Semua fitur hanya memakai data **sampai titik prediksi**. Unit test `test_features_do_not_see_future` membuktikan data masa depan tidak ikut terbaca. Profil risiko pribadi wajib dihitung hanya dari hari-hari **sebelum** hari yang diuji, supaya tidak bocor.

Di sini jam, suhu, dan lama sesi **boleh** dipakai, berbeda dengan model deteksi. Model ini memprediksi risiko ke depan, bukan keadaan mata saat ini.

## 5. Model dan validasi

- Model awal: `LogisticRegression` dengan `StandardScaler` dan `class_weight="balanced"`. Model ini sederhana, cepat, dan koefisiennya mudah dijelaskan. Kalau datanya sudah banyak, bandingkan dengan `HistGradientBoostingClassifier`.
- Validasi **lintas orang** (latih tanpa orang X, uji pada orang X) dan **lintas hari** (latih tanpa hari Y, uji pada hari Y). Split acak tidak dipakai karena titik yang bersebelahan hampir sama.
- Metrik:
  - ROC-AUC dan PR-AUC (dibandingkan dengan garis dasar = porsi positif).
  - Recall dan presisi pada ambang yang menjaga alarm palsu sekitar **10%**. Ambang dipilih dari data latih, bukan data uji.
  - Skor Brier untuk memeriksa apakah probabilitasnya bisa dipercaya.
- Laporkan per grup beserta rata-rata dan simpangan baku. Jumlah orang sedikit, jadi ketidakpastiannya harus terlihat.

## 6. Kebutuhan data sebelum melatih sungguhan

- Minimal 5 orang, masing-masing minimal 10 sesi nyata lebih dari 60 menit.
- Minimal sekitar 50 episode BAHAYA di seluruh data. Kalau episodenya terlalu jarang, model tidak bisa belajar.
- Sesi harus mencakup jam malam dan dini hari, serta kondisi cahaya terang dan gelap.

## 7. Cara menjalankan

```powershell
python python/early_warning.py
```
Tanpa `--db`, skrip memakai data SIMULASI dan menulis `reports/early_warning_simulasi.json`, yang setiap angkanya diberi label `"sumber": "SIMULASI"`.

```powershell
python python/early_warning.py --db data/live.db --out reports/early_warning_live.json
```
Ini dijalankan setelah `live.db` berisi data pemakaian nyata.

## 8. Kalimat untuk laporan dan pitching

> Setelah ShiftGuard dipakai di kendaraan nyata selama beberapa minggu, data `live.db` akan melatih model peringatan dini yang memperkirakan kemungkinan microsleep 5 menit ke depan, supaya pengemudi diminta beristirahat sebelum bahaya terjadi. Rancangan fitur, label, kode pembuat dataset, dan uji alurnya sudah kami siapkan dan uji dengan data simulasi.
