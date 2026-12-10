import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from features import WINDOW_S

TABLE = "windows"
COLUMNS = {"timestamp": "timestamp", "session_id": "session_id", "status": "status", "temp": "temp", "ldr": "ldr"}
MIN_MINUTES = 30.0
HOUR_BIN = 2
DURATION_BINS = [0, 30, 60, 120, np.inf]
DURATION_LABELS = ["0-30 menit", "30-60 menit", "60-120 menit", "> 120 menit"]
TEMP_BINS = [-np.inf, 24, 27, 30, np.inf]
TEMP_LABELS = ["< 24 °C", "24-27 °C", "27-30 °C", ">= 30 °C"]
LDR_BINS = [-np.inf, 2600, 2900, np.inf]
LDR_LABELS = ["terang", "sedang", "redup"]
DIMENSIONS = {"jam": "kelompok jam", "lama_sesi": "lama sesi", "suhu": "suhu", "cahaya": "cahaya"}


def load_windows(db_path, table=TABLE):
    if not Path(db_path).is_file():
        raise FileNotFoundError(f"Database tidak ditemukan: {db_path}")
    with sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True) as con:
        df = pd.read_sql_query(f"SELECT * FROM {table}", con)
    return df.rename(columns={v: k for k, v in COLUMNS.items()})


def validate(df):
    missing = [c for c in COLUMNS if c not in df]
    if missing:
        raise ValueError(f"Kolom live.db tidak ada: {missing}")
    if df[["timestamp", "session_id", "status"]].isna().any().any():
        raise ValueError("timestamp, session_id, atau status kosong")
    if not set(df["status"].unique()) <= {0, 1, 2}:
        raise ValueError("status harus 0, 1, atau 2")
    return {c: int(df[c].isna().sum()) for c in ("temp", "ldr")}


def prepare(df):
    validate(df)
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.sort_values(["session_id", "timestamp"], kind="stable").reset_index(drop=True)
    start = out.groupby("session_id")["timestamp"].transform("min")
    out["menit_sesi"] = (out["timestamp"] - start).dt.total_seconds() / 60.0
    prev = out.groupby("session_id")["status"].shift(fill_value=-1)
    out["awal_episode"] = (out["status"] == 2) & (prev != 2)
    h = (out["timestamp"].dt.hour // HOUR_BIN) * HOUR_BIN
    out["jam"] = h.map(lambda v: f"{v:02d}-{v + HOUR_BIN:02d}")
    out["lama_sesi"] = pd.cut(out["menit_sesi"], DURATION_BINS, labels=DURATION_LABELS, right=False)
    out["suhu"] = pd.cut(out["temp"], TEMP_BINS, labels=TEMP_LABELS, right=False)
    out["cahaya"] = pd.cut(out["ldr"], LDR_BINS, labels=LDR_LABELS, right=False)
    return out


def poisson_ci(k, exposure_h, alpha=0.05):
    if exposure_h <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else chi2.ppf(alpha / 2, 2 * k) / 2
    hi = chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    return float(lo / exposure_h), float(hi / exposure_h)


def group_rates(df, by):
    rows = []
    for key, g in df.groupby(by, observed=True, sort=True):
        minutes = len(g) * WINDOW_S / 60.0
        hours = minutes / 60.0
        k = int(g["awal_episode"].sum())
        lo, hi = poisson_ci(k, hours)
        rows.append({
            "kelompok": str(key),
            "menit_pemakaian": round(minutes, 2),
            "episode_bahaya": k,
            "episode_per_jam": round(k / hours, 3) if hours else None,
            "ci95_bawah": round(lo, 3),
            "ci95_atas": round(hi, 3),
            "persen_waktu_lelah": round(100.0 * (g["status"] == 1).mean(), 2),
            "data_cukup": minutes >= MIN_MINUTES,
            "catatan": "" if minutes >= MIN_MINUTES else "data belum cukup",
        })
    return rows


def summary_sentences(dimension, rows):
    ok = [r for r in rows if r["data_cukup"]]
    sentences = []
    if len(ok) < 2:
        return sentences
    for r in ok:
        others = [o for o in ok if o is not r]
        above = all(r["ci95_bawah"] > o["ci95_atas"] for o in others)
        below = all(r["ci95_atas"] < o["ci95_bawah"] for o in others)
        if not (above or below):
            continue
        arah = "lebih tinggi" if above else "lebih rendah"
        sentences.append(
            f"Pada {DIMENSIONS[dimension]} {r['kelompok']}, episode BAHAYA terjadi sekitar {r['episode_per_jam']:.1f} kali per jam "
            f"(rentang 95%: {r['ci95_bawah']:.1f}-{r['ci95_atas']:.1f}), {arah} daripada kelompok {DIMENSIONS[dimension]} lain yang datanya cukup."
        )
    return sentences


def analyze(df):
    data = prepare(df)
    result = {
        "total_menit": round(len(data) * WINDOW_S / 60.0, 2),
        "total_episode_bahaya": int(data["awal_episode"].sum()),
        "nilai_kosong_sensor": validate(df),
        "ambang_data_minimum_menit": MIN_MINUTES,
        "catatan": "Statistik deskriptif, bukan hubungan sebab-akibat.",
        "kelompok": {},
        "ringkasan": [],
    }
    for dim in DIMENSIONS:
        rows = group_rates(data, dim)
        result["kelompok"][dim] = rows
        result["ringkasan"].extend(summary_sentences(dim, rows))
    return result


def main():
    ap = argparse.ArgumentParser(description="Analisis pola kantuk dari data/live.db")
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--db", default=str(root / "data" / "live.db"))
    ap.add_argument("--out", default=str(root / "reports" / "patterns.json"))
    args = ap.parse_args()
    result = analyze(load_windows(args.db))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for s in result["ringkasan"] or ["Belum ada kelompok dengan data cukup dan perbedaan yang jelas."]:
        print(s)


if __name__ == "__main__":
    main()
