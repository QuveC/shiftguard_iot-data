import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import WINDOW_S
from patterns import TABLE, load_windows

LOOKBACK_MIN = 10
HORIZON_MIN = 5
TARGET_FPR = 0.10
REQUIRED = ["timestamp", "session_id", "status", "perclos", "blink_count", "temp", "ldr"]
FEATURES = [
    "perclos_rata_5", "perclos_rata_10", "perclos_kemiringan_10",
    "kedip_rata_5", "kedip_kemiringan_10", "porsi_lelah_10",
    "menit_sesi", "jam_sin", "jam_cos", "temp", "ldr",
]


def _slope(values):
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values, 1)[0]) if len(values) >= 2 else 0.0


def per_minute(session):
    s = session.sort_values("timestamp").copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"])
    start = s["timestamp"].min()
    s["menit"] = ((s["timestamp"] - start).dt.total_seconds() // 60).astype(int)
    prev = s["status"].shift(fill_value=-1)
    s["awal_episode"] = (s["status"] == 2) & (prev != 2)
    m = s.groupby("menit").agg(
        waktu=("timestamp", "last"),
        perclos=("perclos", "mean"),
        kedip=("blink_count", "sum"),
        porsi_lelah=("status", lambda v: float((v == 1).mean())),
        episode=("awal_episode", "sum"),
        status_akhir=("status", "last"),
        temp=("temp", "mean"),
        ldr=("ldr", "mean"),
    )
    return m.reindex(range(m.index.max() + 1)).ffill()


def build_dataset(df, lookback=LOOKBACK_MIN, horizon=HORIZON_MIN):
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    rows = []
    for sid, session in df.groupby("session_id", sort=False):
        m = per_minute(session)
        n = len(m)
        for t in range(lookback - 1, n - horizon):
            past = m.iloc[t - lookback + 1: t + 1]
            now = m.iloc[t]
            if now["status_akhir"] == 2:
                continue
            hour = now["waktu"].hour + now["waktu"].minute / 60.0
            rows.append({
                "session_id": sid,
                "waktu": now["waktu"],
                "perclos_rata_5": past["perclos"].iloc[-5:].mean(),
                "perclos_rata_10": past["perclos"].mean(),
                "perclos_kemiringan_10": _slope(past["perclos"].to_numpy()),
                "kedip_rata_5": past["kedip"].iloc[-5:].mean(),
                "kedip_kemiringan_10": _slope(past["kedip"].to_numpy()),
                "porsi_lelah_10": past["porsi_lelah"].mean(),
                "menit_sesi": float(t + 1),
                "jam_sin": np.sin(2 * np.pi * hour / 24),
                "jam_cos": np.cos(2 * np.pi * hour / 24),
                "temp": now["temp"],
                "ldr": now["ldr"],
                "label": int(m["episode"].iloc[t + 1: t + 1 + horizon].sum() > 0),
            })
    out = pd.DataFrame(rows)
    for c in ("subject", "hari", "sumber"):
        if c in df:
            out[c] = out["session_id"].map(df.groupby("session_id")[c].first())
    return out


def simulate(n_people=4, n_days=5, seed=7):
    rng = np.random.default_rng(seed)
    frames = []
    for p in range(n_people):
        sens = rng.normal(0, 0.25)
        for d in range(n_days):
            start = pd.Timestamp("2026-11-01 20:00") + pd.Timedelta(days=d) + pd.Timedelta(minutes=int(rng.integers(0, 300)))
            n = int(rng.integers(90, 240) * 60 / WINDOW_S)
            ts = start + pd.to_timedelta(np.arange(n) * WINDOW_S, unit="s")
            hours = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0
            circ = np.cos(2 * np.pi * (hours - 4) / 24)
            drift = np.cumsum(rng.normal(0, 0.01, n))
            d_lat = np.clip(0.15 + sens + 0.25 * np.arange(n) * WINDOW_S / 3600 + 0.25 * circ + drift, 0, 1.5)
            status = np.where(d_lat > 0.55, 1, 0)
            i = 0
            while i < n:
                if rng.random() < 0.0003 * np.exp(3.5 * d_lat[i]):
                    k = int(rng.integers(1, 4))
                    status[i:i + k] = 2
                    i += k + 20
                else:
                    i += 1
            frames.append(pd.DataFrame({
                "timestamp": ts,
                "session_id": f"SIM_P{p + 1}_D{d + 1}",
                "subject": f"SIM_P{p + 1}",
                "hari": d + 1,
                "status": status,
                "perclos": np.clip(0.05 + 0.35 * d_lat + rng.normal(0, 0.08, n), 0, 1),
                "blink_count": rng.poisson(1 + d_lat),
                "temp": 26 + 2 * np.sin(np.arange(n) / 2000) + rng.normal(0, 0.2, n),
                "ldr": rng.normal(2600, 150, n),
                "sumber": "SIMULATION",
            }))
    return pd.concat(frames, ignore_index=True)


def evaluate(ds, group_col):
    results = []
    for g in sorted(ds[group_col].unique()):
        train, test = ds[ds[group_col] != g], ds[ds[group_col] == g]
        if test["label"].nunique() < 2 or train["label"].nunique() < 2:
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        model.fit(train[FEATURES], train["label"])
        thr = np.quantile(model.predict_proba(train.loc[train["label"] == 0, FEATURES])[:, 1], 1 - TARGET_FPR)
        p = model.predict_proba(test[FEATURES])[:, 1]
        y = test["label"].to_numpy()
        results.append({
            "grup_uji": str(g),
            "n": int(len(test)),
            "positif": int(y.sum()),
            "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "pr_auc_garis_dasar": float(y.mean()),
            "brier": float(brier_score_loss(y, p)),
            "recall_pada_ambang": float((p[y == 1] >= thr).mean()),
            "presisi_pada_ambang": float(y[p >= thr].mean()) if (p >= thr).any() else 0.0,
            "alarm_palsu_pada_ambang": float((p[y == 0] >= thr).mean()),
        })
    keys = ("roc_auc", "pr_auc", "pr_auc_garis_dasar", "brier", "recall_pada_ambang", "presisi_pada_ambang", "alarm_palsu_pada_ambang")
    summary = {f"rata_{k}": float(np.mean([r[k] for r in results])) for k in keys}
    summary.update({f"sd_{k}": float(np.std([r[k] for r in results])) for k in ("roc_auc", "pr_auc")})
    return {"per_grup": results, **summary}


def main():
    ap = argparse.ArgumentParser(description="Dataset builder and stream test for the early-warning model")
    ap.add_argument("--db", help="data/live.db; without this it uses SIMULATION data")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "early_warning_simulasi.json"))
    args = ap.parse_args()
    raw = load_windows(args.db, TABLE) if args.db else simulate()
    ds = build_dataset(raw)
    sumber = "LIVE" if args.db else "SIMULATION"
    report = {
        "sumber": sumber,
        "peringatan": "These figures come from SIMULATION data; they only test the code path, not real performance." if sumber == "SIMULATION" else "",
        "horizon_menit": HORIZON_MIN,
        "lookback_menit": LOOKBACK_MIN,
        "target_alarm_palsu": TARGET_FPR,
        "fitur": FEATURES,
        "titik_waktu": int(len(ds)),
        "porsi_positif": float(ds["label"].mean()),
    }
    if "subject" in ds:
        report["lintas_orang"] = evaluate(ds, "subject")
    if "hari" in ds:
        report["lintas_hari"] = evaluate(ds, "hari")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("fitur",)}, indent=2, ensure_ascii=False, default=str)[:1500])


if __name__ == "__main__":
    main()
