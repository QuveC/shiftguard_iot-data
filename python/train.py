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
    ap = argparse.ArgumentParser(description="Train and evaluate the ShiftGuard model")
    ap.add_argument("--data", default=str(ROOT / "data" / "dataset_v2.csv"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    return ap.parse_args()


def load(path):
    df = ev.sort_by_time(pd.read_csv(path))
    check_columns(df.columns, FACE_FEATURES + ENV_FEATURES)
    if df[FACE_FEATURES + ENV_FEATURES + ["label"]].isna().any().any():
        raise ValueError("There are missing values in the feature or label columns")
    if not set(df["label"].unique()) <= set(CLASSES):
        raise ValueError(f"Labels outside {sorted(CLASSES)}")
    for col, lo, hi in [("perclos", 0, 1), ("face_ratio", 0, 1), ("yawn", 0, 1), ("longest_closure_s", 0, 3.0), ("closure_carry_s", 0, 10.0), ("blink_count", 0, 60)]:
        if not df[col].between(lo, hi).all():
            raise ValueError(f"Value of {col} is outside the range [{lo}, {hi}]")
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
        print(f"  {name:28s} {s:11s} F1={out[s]['f1_macro']:.3f} recall_DANGER={out[s]['recall_bahaya']:.3f}")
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
            "keterangan": "predict_proba for 1 three-second window, measured on the training laptop"}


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
        verdict = "used" if base_set == "wajah-terkalibrasi" else "not used"
        parts.append(f"Per-session calibration {verdict}: for {best}, cross-person macro F1 is {a['f1_macro']:.3f} with raw face features vs {b['f1_macro']:.3f} with calibrated face features "
                     f"(DANGER recall {a['recall_bahaya']:.3f} vs {b['recall_bahaya']:.3f}). Calibrated features replace the raw values (not added to them), "
                     "because with a single person in the training data the raw values and their differences differ only by a constant, so the model could pick raw values that do not generalize to other people.")
    if use_env:
        parts.append("Face + environment performed better in cross-person validation (macro F1 rose >= 0.02 without lowering DANGER recall), so temperature, humidity, and LDR are also used.")
    else:
        parts.append("Face + environment did not perform better in cross-person validation, so temperature, humidity, and LDR are not included in the model. "
                     "All three are still shown on the dashboard as risk context.")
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
    print(f"Data: {len(df_full)} rows, validation group: {sorted(df_full['_group'].unique())} -> {cv_scheme}")
    plots.feature_boxes(df_full, ["ear_rel_mean", "perclos", "longest_closure_s", "mar_max", "ldr", "temp"],
                        fig_dir / "distribusi_fitur.png", "Feature distribution per class and per session")
    try:
        df, baselines = add_session_calibration(df_full, "session_id")
        calib_note = (f"The first {CALIB_WINDOWS} windows ({CALIB_WINDOWS * 3:.0f} seconds) of each session are used as calibration and are excluded from training and testing, "
                      "for all feature variants, so that all figures are computed on the same rows.")
    except ValueError as e:
        df, baselines = df_full, {}
        calib_note = f"Per-session calibration skipped: {e}"
    print(calib_note)
    base_sets = ["wajah", "wajah-terkalibrasi"] if baselines else ["wajah"]

    splits = splits_for(df)
    specs = ev.model_specs()
    comparison, kept = {fs: {} for fs in base_sets}, {fs: {} for fs in base_sets}
    for fs in base_sets:
        print(f"Model comparison (feature set {fs}):")
        for name, spec in specs.items():
            comparison[fs][name], kept[fs][name] = run_model(name, spec, df, FEATURE_SETS[fs], splits)
    best, base_set = select_config(comparison)
    print(f"Selected configuration: {best} with feature set {base_set}")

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
    plots.confusion(final_cv["confusion_matrix"], f"Confusion matrix {best} (feature set {chosen_set}, cross-person validation)",
                    fig_dir / "confusion_matrix.png")
    brier = ev.brier_multiclass(y, proba)
    plots.calibration(y, proba, fig_dir / "kalibrasi_probabilitas.png", f"Probability calibration {best} (cross-person)")

    imp = fold_permutation(df, features, folds)
    plots.permutation(imp, fig_dir / "permutation_importance.png", f"Permutation importance {best} on cross-person test data")

    smooth, smoothed = ev.smoothing_effect(df, pred, df["_group"].to_numpy())
    g0 = np.flatnonzero(df["_group"].to_numpy() == df["_group"].iloc[-1])
    plots.smoothing_timeline(y[g0], pred[g0], smoothed[g0], f"Effect of 3-window voting – test data group {df['_group'].iloc[-1]}",
                             fig_dir / "efek_smoothing.png")

    print("Training the final model on all data...")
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
    joblib.dump(bundle, models_dir / "shiftguard_model.joblib")  # ml-ignore P12 metadata lives in the bundle and model_card.json
    reloaded = joblib.load(models_dir / "shiftguard_model.joblib")
    if not np.allclose(reloaded["model"].predict_proba(df[features]), final_model.predict_proba(df[features])):
        raise RuntimeError("The reloaded model produces different predictions")

    random_best = abl[chosen_set]["acak"]
    limitations = [
        "DROWSY and DANGER data were acted out, not genuine drowsiness. Validation with data from real situations is needed.",
        f"Only {len(data_audit['subjek'])} subjects ({', '.join(data_audit['subjek'])}), 1 session each. The protocol asks for at least 3 people x 2 sessions.",
        f"The light conditions tested are narrow: median LDR per segment {min(r['ldr'] for r in data_audit['median_per_segmen']):.0f}-{max(r['ldr'] for r in data_audit['median_per_segmen']):.0f} (a single room condition, the dim-light session was not recorded).",
        f"Cross-person validation has only {df['_group'].nunique()} folds, so the performance figures have large uncertainty.",
        "The way classes were acted out differs between people (for example: subject B's DROWSY looks more like subject A's DANGER), which lowers the cross-person score.",
        "The SAFE class is always recorded first in each session, so a temperature that slowly drops still correlates with the label.",
        *(["Per-session calibration in dataset v2 is taken from the first 30 seconds of the SAFE recording, not from a separate calibration step. "
           "Future recordings should record their own 30-second calibration, exactly as the live engine does."] if "kalibrasi" in chosen_set else []),
        "The camera is the primary detector. The DHT11 and LDR provide risk context, not microsleep detection.",
        "ShiftGuard is an aid, not a substitute for adequate rest.",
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
        "aturan_pemilihan_model": "Highest cross-person macro F1; among models within 0.03 of the best, the highest DANGER recall is chosen.",
        "keputusan_fitur": reason,
        "kalibrasi_sesi": {
            "dipakai": "kalibrasi" in chosen_set,
            "jendela": CALIB_WINDOWS,
            "fitur_dasar": CALIB_BASE,
            "rumus": f"feature{CALIB_SUFFIX} = current window feature - average of the feature over the {CALIB_WINDOWS} calibration windows at the start of the session",
            "catatan": calib_note,
            "cara_di_engine": "Collect the first 10 windows while the user sits upright with eyes open normally, compute features.calibration_baseline, then features.apply_calibration for every following window. Do not predict during calibration.",
        },
        "smoothing_disarankan": {"voting_mayoritas_jendela": 3, **{k: smooth[k] for k in smooth if k != "per_grup"}},
        "waktu_prediksi": lat,
        "baseline_safe": safe_stats,
        "batasan": limitations,
        "penggunaan": "The live engine must check the feature list and order with features.check_bundle_features before starting.",
    }
    (models_dir / "model_card.json").write_text(json.dumps(to_json(card), indent=2, ensure_ascii=False), encoding="utf-8")

    metrics = {
        "dataset": data_audit,
        "skema_validasi_utama": cv_scheme,
        "keterangan_skema": {
            "kelompok": "Primary validation: train on one person/session, test on another person/session.",
            "blok_waktu": "Test on held-out time slices from each segment; the same person is still in the training data (still optimistic).",
            "acak": "Random 5-fold split, TOO OPTIMISTIC because adjacent windows are nearly identical.",
        },
        "perbandingan_model": comparison,
        "model_terpilih": best,
        "fitur_dasar_terpilih": base_set,
        "kalibrasi_sesi": calib_note,
        "baris_dievaluasi": int(len(df)),
        "catatan_pemilihan": ("The model and feature set were selected using the same cross-person folds that are reported. Before this version, a variant with "
                              "raw features + calibration delta (Random Forest F1 around 0.57) was also tried on the same folds. With only 2 folds, the selected figures may be slightly optimistic "
                              "and need to be confirmed with new subjects."),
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

    print(f"\nFinal model: {best} | feature set: {chosen_set} | cross-person macro F1 {final_cv['f1_macro']:.3f} | "
          f"DANGER recall {final_cv['recall_bahaya']:.3f} | random split (too optimistic) {random_best['f1_macro']:.3f}")
    print(f"Prediction: median {lat['median_ms']:.2f} ms per window")
    print(f"Saved: {models_dir}/shiftguard_model.joblib, {models_dir}/model_card.json, {reports_dir}/metrics.json, {fig_dir}/*.png")


if __name__ == "__main__":
    main()
