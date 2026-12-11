import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import evaluation as ev
import plots
from features import (CALIB_BASE, CALIB_SUFFIX, CALIB_WINDOWS, CLASSES, ENV_FEATURES, FACE_FEATURES, FEATURE_SETS,
                      add_session_calibration, check_columns)

VERSION = "2.0"
ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ("kelompok", "blok_waktu", "acak")


def parse_args():
    ap = argparse.ArgumentParser(description="Latih dan evaluasi model ShiftGuard")
    ap.add_argument("--data", default=str(ROOT / "data" / "dataset_v2.csv"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    return ap.parse_args()


def load(path):
    df = ev.sort_by_time(pd.read_csv(path))
    check_columns(df.columns, FACE_FEATURES + ENV_FEATURES)
    if df[FACE_FEATURES + ENV_FEATURES + ["label"]].isna().any().any():
        raise ValueError("Ada nilai kosong di kolom fitur atau label")
    if not set(df["label"].unique()) <= set(CLASSES):
        raise ValueError(f"Label di luar {sorted(CLASSES)}")
    for col, lo, hi in [("perclos", 0, 1), ("face_ratio", 0, 1), ("yawn", 0, 1), ("longest_closure_s", 0, 3.0), ("closure_carry_s", 0, 10.0), ("blink_count", 0, 60)]:
        if not df[col].between(lo, hi).all():
            raise ValueError(f"Nilai {col} di luar rentang [{lo}, {hi}]")
    groups, scheme = ev.primary_groups(df)
    df["_group"] = groups
    return df, scheme


def audit(df):
    seg = ev.segments(df)
    cols = ["ldr", "temp", "ear_rel_mean", "perclos", "longest_closure_s", "closure_carry_s", "mar_max"]
    table = df.assign(_seg=seg).groupby("_seg").agg(
        grup=("_group", "first"), label=("label", "first"), baris=("label", "size"),
        **{c: (c, "median") for c in cols})
    table["kelas"] = table["label"].map(CLASSES)
    order = table.groupby("grup", sort=False)["kelas"].apply(list).to_dict()
    checks = {
        "nilai_kosong": int(df.isna().sum().sum()),
        "perclos_0_tapi_longest_closure_gt_0": int(((df.perclos == 0) & (df.longest_closure_s > 0)).sum()),
        "longest_closure_gt_3s": int((df.longest_closure_s > 3.0).sum()),
        "closure_carry_gt_10s": int((df.closure_carry_s > 10.0).sum()),
        "safe_mata_tertutup_lama": int(((df.label == 0) & ((df.perclos > 0.6) | (df.longest_closure_s > 1.5))).sum()),
        "lelah_tertutup_gt_1_5s": int(((df.label == 1) & (df.longest_closure_s > 1.5)).sum()),
        "wajah_hilang_face_ratio_lt_0_8": int((df.face_ratio < 0.8).sum()),
    }
    return {
        "baris": int(len(df)),
        "subjek": sorted(df["subject"].astype(str).unique()),
        "sesi": sorted(df["session_id"].astype(str).unique()) if "session_id" in df else [],
        "jumlah_per_kelas": {CLASSES[k]: int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "jumlah_per_grup_kelas": {str(g): {CLASSES[k]: int(v) for k, v in s.items()} for g, s in df.groupby("_group")["label"].value_counts().unstack(fill_value=0).iterrows()},
        "urutan_kelas_per_grup": order,
        "rentang_ldr": [float(df.ldr.min()), float(df.ldr.max())],
        "rentang_suhu": [float(df.temp.min()), float(df.temp.max())],
        "median_per_segmen": table.reset_index(drop=True).round(3).to_dict(orient="records"),
        "pemeriksaan_kualitas": checks,
    }


def splits_for(df):
    return {
        "kelompok": (ev.grouped_splits(df["_group"].to_numpy()), "kelompok"),
        "blok_waktu": (ev.grouped_splits(ev.time_chunks(df)), "kelompok"),
        "acak": (ev.random_splits(df["label"].to_numpy()), "acak"),
    }


def run_model(name, spec, df, features, splits, schemes=SCHEMES):
    est, grid = spec
    out, keep = {}, {}
    for s in schemes:
        sp, inner = splits[s]
        pred, proba, folds = ev.nested_oof(est, grid, df, features, sp, inner)
        out[s] = {**ev.score(df["label"].to_numpy(), pred), "per_fold": [{k: v for k, v in f.items() if not k.startswith("_")} for f in folds]}
        keep[s] = (pred, proba, folds)
        print(f"  {name:28s} {s:11s} F1={out[s]['f1_macro']:.3f} recall_BAHAYA={out[s]['recall_bahaya']:.3f}")
    return out, keep


def fold_permutation(df, features, folds):
    per_fold = []
    for f in folds:
        test = df.iloc[f["_test_idx"]]
        r = permutation_importance(f["_model"], test[features], test["label"], scoring="f1_macro",
                                   n_repeats=20, random_state=ev.SEED, n_jobs=-1)
        per_fold.append(r.importances_mean)
    arr = np.vstack(per_fold)
    return {feat: {"mean": float(arr[:, i].mean()), "std": float(arr[:, i].std()), "per_fold": arr[:, i].round(4).tolist()}
            for i, feat in enumerate(features)}


def latency(model, df, features, repeats=300):
    row = df[features].iloc[[0]]
    for _ in range(10):
        model.predict_proba(row)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(row)
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)), "max_ms": float(np.max(times)),
            "keterangan": "predict_proba untuk 1 jendela 3 detik, diukur di laptop pelatihan"}


def select_config(comparison):
    flat = {f"{m}|{fs}": r["kelompok"] for fs, models in comparison.items() for m, r in models.items()}
    return ev.select_model(flat).split("|")


def decide_env(abl):
    face, both = abl["wajah"]["kelompok"], abl["wajah+lingkungan"]["kelompok"]
    return both["f1_macro"] - face["f1_macro"] >= 0.02 and both["recall_bahaya"] >= face["recall_bahaya"]


def feature_reason(base_set, use_env, comparison, best):
    parts = []
    if "wajah-terkalibrasi" in comparison:
        a, b = comparison["wajah"][best]["kelompok"], comparison["wajah-terkalibrasi"][best]["kelompok"]
        verdict = "dipakai" if base_set == "wajah-terkalibrasi" else "tidak dipakai"
        parts.append(f"Kalibrasi per sesi {verdict}: untuk {best}, F1 makro lintas orang {a['f1_macro']:.3f} dengan fitur wajah mentah vs {b['f1_macro']:.3f} dengan fitur wajah terkalibrasi "
                     f"(recall BAHAYA {a['recall_bahaya']:.3f} vs {b['recall_bahaya']:.3f}). Fitur terkalibrasi menggantikan nilai mentah (bukan ditambahkan), "
                     "karena dengan satu orang di data latih nilai mentah dan selisihnya hanya beda konstanta, sehingga model bisa memilih nilai mentah yang tidak berlaku untuk orang lain.")
    if use_env:
        parts.append("Wajah + lingkungan lebih baik pada validasi lintas orang (F1 makro naik >= 0.02 tanpa menurunkan recall BAHAYA), jadi suhu, kelembapan, dan LDR ikut dipakai.")
    else:
        parts.append("Wajah + lingkungan tidak lebih baik pada validasi lintas orang, jadi suhu, kelembapan, dan LDR tidak masuk model. "
                     "Ketiganya tetap ditampilkan di dashboard sebagai konteks risiko.")
    return " ".join(parts)


def rel(path):
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name


def to_json(obj):
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def main():
    args = parse_args()
    models_dir, reports_dir = Path(args.models), Path(args.reports)
    fig_dir = reports_dir / "figures"
    for d in (models_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    df_full, cv_scheme = load(args.data)
    data_audit = audit(df_full)
    print(f"Data: {len(df_full)} baris, grup validasi: {sorted(df_full['_group'].unique())} -> {cv_scheme}")
    plots.feature_boxes(df_full, ["ear_rel_mean", "perclos", "longest_closure_s", "mar_max", "ldr", "temp"],
                        fig_dir / "distribusi_fitur.png", "Sebaran fitur per kelas dan per sesi")
    try:
        df, baselines = add_session_calibration(df_full, "session_id")
        calib_note = (f"{CALIB_WINDOWS} jendela pertama ({CALIB_WINDOWS * 3:.0f} detik) tiap sesi dipakai sebagai kalibrasi dan tidak ikut dilatih atau diuji, "
                      "untuk semua varian fitur, supaya semua angka dihitung pada baris yang sama.")
    except ValueError as e:
        df, baselines = df_full, {}
        calib_note = f"Kalibrasi per sesi dilewati: {e}"
    print(calib_note)
    base_sets = ["wajah", "wajah-terkalibrasi"] if baselines else ["wajah"]

    splits = splits_for(df)
    specs = ev.model_specs()
    comparison, kept = {fs: {} for fs in base_sets}, {fs: {} for fs in base_sets}
    for fs in base_sets:
        print(f"Perbandingan model (fitur {fs}):")
        for name, spec in specs.items():
            comparison[fs][name], kept[fs][name] = run_model(name, spec, df, FEATURE_SETS[fs], splits)
    best, base_set = select_config(comparison)
    print(f"Konfigurasi terpilih: {best} dengan fitur {base_set}")

    abl = {fs: comparison[fs][best] for fs in base_sets}
    abl_kept = {fs: kept[fs][best] for fs in base_sets}
    print("Ablation:")
    for fs in ("wajah+lingkungan", "lingkungan"):
        abl[fs], abl_kept[fs] = run_model(f"{best} [{fs}]", specs[best], df, FEATURE_SETS[fs], splits, ("kelompok", "acak"))
    use_env = decide_env(abl)
    chosen_set = base_set + "+lingkungan" if use_env and base_set != "wajah" else ("wajah+lingkungan" if use_env else base_set)
    features = FEATURE_SETS.get(chosen_set, FEATURE_SETS[base_set] + ENV_FEATURES)
    if chosen_set not in abl:
        abl[chosen_set], abl_kept[chosen_set] = run_model(f"{best} [{chosen_set}]", specs[best], df, features, splits, ("kelompok", "acak"))
    reason = feature_reason(base_set, use_env, comparison, best)
    pred, proba, folds = abl_kept[chosen_set]["kelompok"]
    y = df["label"].to_numpy()
    final_cv = abl[chosen_set]["kelompok"]

    plots.model_comparison(comparison, fig_dir / "perbandingan_model.png")
    plots.ablation(abl, best, fig_dir / "ablation_fitur.png")
    plots.confusion(final_cv["confusion_matrix"], f"Confusion matrix {best} (fitur {chosen_set}, validasi lintas orang)",
                    fig_dir / "confusion_matrix.png")
    brier = ev.brier_multiclass(y, proba)
    plots.calibration(y, proba, fig_dir / "kalibrasi_probabilitas.png", f"Kalibrasi probabilitas {best} (lintas orang)")

    imp = fold_permutation(df, features, folds)
    plots.permutation(imp, fig_dir / "permutation_importance.png", f"Permutation importance {best} pada data uji lintas orang")

    smooth, smoothed = ev.smoothing_effect(df, pred, df["_group"].to_numpy())
    g0 = np.flatnonzero(df["_group"].to_numpy() == df["_group"].iloc[-1])
    plots.smoothing_timeline(y[g0], pred[g0], smoothed[g0], f"Efek voting 3 jendela – data uji grup {df['_group'].iloc[-1]}",
                             fig_dir / "efek_smoothing.png")

    print("Melatih model final pada seluruh data...")
    est, grid = specs[best]
    final_model, final_params = ev.fit_tuned(est, grid, df, features, "final")
    lat = latency(final_model, df, features)

    safe = df[df["label"] == 0]
    safe_stats = {f: {"mean": float(safe[f].mean()), "std": float(safe[f].std(ddof=1))} for f in dict.fromkeys(FACE_FEATURES + ENV_FEATURES + list(features))}
    trained_at = datetime.now().isoformat(timespec="seconds")
    cv_summary = {k: final_cv[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "recall_bahaya", "per_kelas")}

    bundle = {
        "model": final_model,
        "features": list(features),
        "classes": {int(k): v for k, v in CLASSES.items()},
        "version": VERSION,
        "trained_at": trained_at,
        "dataset_file": rel(args.data),
        "dataset_rows": int(len(df)),
        "cv_scheme": cv_scheme,
        "cv_metrics": cv_summary,
        "calibration": {"dipakai": "kalibrasi" in chosen_set, "jendela": CALIB_WINDOWS, "fitur_dasar": CALIB_BASE, "akhiran": CALIB_SUFFIX},
    }
    joblib.dump(bundle, models_dir / "shiftguard_model.joblib")  # ml-ignore P12 metadata ada di bundle dan model_card.json
    reloaded = joblib.load(models_dir / "shiftguard_model.joblib")
    if not np.allclose(reloaded["model"].predict_proba(df[features]), final_model.predict_proba(df[features])):
        raise RuntimeError("Model hasil muat ulang memberi prediksi berbeda")

    random_best = abl[chosen_set]["acak"]
    limitations = [
        "Data LELAH dan BAHAYA diperagakan, bukan kantuk sungguhan. Perlu validasi dengan data dari situasi nyata.",
        f"Hanya {len(data_audit['subjek'])} subjek ({', '.join(data_audit['subjek'])}), masing-masing 1 sesi. Protokol meminta minimal 3 orang x 2 sesi.",
        f"Kondisi cahaya yang diuji sempit: median LDR per segmen {min(r['ldr'] for r in data_audit['median_per_segmen']):.0f}-{max(r['ldr'] for r in data_audit['median_per_segmen']):.0f} (satu kondisi ruangan, sesi lampu redup belum direkam).",
        f"Validasi lintas orang hanya punya {df['_group'].nunique()} lipatan, jadi angka performa punya ketidakpastian besar.",
        "Cara memperagakan kelas berbeda antar orang (contoh: LELAH subjek B lebih mirip BAHAYA subjek A), ini menurunkan skor lintas orang.",
        "Kelas SAFE selalu direkam pertama di tiap sesi, jadi suhu yang turun perlahan masih ikut berkorelasi dengan label.",
        *(["Kalibrasi per sesi di dataset v2 diambil dari 30 detik pertama rekaman SAFE, bukan dari langkah kalibrasi terpisah. "
           "Rekaman berikutnya sebaiknya mencatat kalibrasi 30 detik sendiri, persis seperti yang dilakukan engine live."] if "kalibrasi" in chosen_set else []),
        "Kamera adalah detektor utama. DHT11 dan LDR adalah konteks risiko, bukan pendeteksi microsleep.",
        "ShiftGuard adalah alat bantu, bukan pengganti istirahat yang cukup.",
    ]
    card = {
        "nama": "ShiftGuard drowsiness classifier",
        "versi": VERSION,
        "dilatih_pada": trained_at,
        "model": best,
        "hyperparameter": {k: ev._plain(v) for k, v in final_params.items()},
        "fitur": list(features),
        "kelas": {int(k): v for k, v in CLASSES.items()},
        "panjang_jendela_s": 3.0,
        "dataset": {"file": bundle["dataset_file"], "baris": int(len(df)), "subjek": data_audit["subjek"], "sesi": data_audit["sesi"],
                    "jumlah_per_kelas": data_audit["jumlah_per_kelas"], "rentang_ldr": data_audit["rentang_ldr"]},
        "validasi": {"skema": cv_scheme, "metrik": cv_summary, "brier_multikelas": brier,
                     "split_acak_terlalu_optimis": {k: random_best[k] for k in ("accuracy", "f1_macro", "recall_bahaya")}},
        "aturan_pemilihan_model": "F1 makro lintas orang tertinggi; di antara model dalam selisih 0.03 dari yang terbaik, dipilih recall BAHAYA tertinggi.",
        "keputusan_fitur": reason,
        "kalibrasi_sesi": {
            "dipakai": "kalibrasi" in chosen_set,
            "jendela": CALIB_WINDOWS,
            "fitur_dasar": CALIB_BASE,
            "rumus": f"fitur{CALIB_SUFFIX} = fitur jendela sekarang - rata-rata fitur pada {CALIB_WINDOWS} jendela kalibrasi di awal sesi",
            "catatan": calib_note,
            "cara_di_engine": "Kumpulkan 10 jendela pertama saat pengguna duduk tegak dan mata terbuka normal, hitung features.calibration_baseline, lalu features.apply_calibration untuk setiap jendela berikutnya. Jangan memprediksi selama kalibrasi.",
        },
        "smoothing_disarankan": {"voting_mayoritas_jendela": 3, **{k: smooth[k] for k in smooth if k != "per_grup"}},
        "waktu_prediksi": lat,
        "baseline_safe": safe_stats,
        "batasan": limitations,
        "penggunaan": "Engine live wajib memeriksa daftar dan urutan fitur dengan features.check_bundle_features sebelum mulai.",
    }
    (models_dir / "model_card.json").write_text(json.dumps(to_json(card), indent=2, ensure_ascii=False), encoding="utf-8")

    metrics = {
        "dataset": data_audit,
        "skema_validasi_utama": cv_scheme,
        "keterangan_skema": {
            "kelompok": "Validasi utama: latih di satu orang/sesi, uji di orang/sesi lain.",
            "blok_waktu": "Uji pada potongan waktu yang ditahan dari setiap segmen, orang yang sama ikut di data latih (masih optimis).",
            "acak": "Split acak 5-fold, TERLALU OPTIMIS karena jendela bersebelahan hampir identik.",
        },
        "perbandingan_model": comparison,
        "model_terpilih": best,
        "fitur_dasar_terpilih": base_set,
        "kalibrasi_sesi": calib_note,
        "baris_dievaluasi": int(len(df)),
        "catatan_pemilihan": ("Model dan set fitur dipilih dengan lipatan lintas orang yang sama dengan yang dilaporkan. Sebelum versi ini juga dicoba varian "
                              "fitur mentah + selisih kalibrasi (F1 Random Forest sekitar 0.57) pada lipatan yang sama. Dengan hanya 2 lipatan, angka terpilih bisa sedikit optimis "
                              "dan perlu dikonfirmasi dengan subjek baru."),
        "aturan_pemilihan_model": card["aturan_pemilihan_model"],
        "ablation": {k: {sc: {m: v[sc][m] for m in ("accuracy", "f1_macro", "recall_bahaya")} for sc in v} for k, v in abl.items()},
        "fitur_final": chosen_set,
        "keputusan_fitur": reason,
        "brier_multikelas_lintas_orang": brier,
        "permutation_importance": imp,
        "efek_smoothing": smooth,
        "waktu_prediksi": lat,
        "hyperparameter_final": card["hyperparameter"],
    }
    (reports_dir / "metrics.json").write_text(json.dumps(to_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nModel final: {best} | fitur: {chosen_set} | F1 makro lintas orang {final_cv['f1_macro']:.3f} | "
          f"recall BAHAYA {final_cv['recall_bahaya']:.3f} | split acak (terlalu optimis) {random_best['f1_macro']:.3f}")
    print(f"Prediksi: median {lat['median_ms']:.2f} ms per jendela")
    print(f"Tersimpan: {models_dir}/shiftguard_model.joblib, {models_dir}/model_card.json, {reports_dir}/metrics.json, {fig_dir}/*.png")


if __name__ == "__main__":
    main()
