import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import CLASSES, WINDOW_S

LABELS = sorted(CLASSES)
SEED = 42


def model_specs():
    return {
        "Dummy (majority class)": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
            {"logisticregression__C": [0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1),
            {"max_depth": [None, 5], "min_samples_leaf": [1, 5]},
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(class_weight="balanced", max_iter=200, random_state=SEED),
            {"learning_rate": [0.05, 0.1], "max_depth": [3, None]},
        ),
        "SVC (RBF)": (
            make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED)),
            {"svc__C": [1.0, 10.0], "svc__gamma": ["scale", 0.1]},
        ),
    }


def sort_by_time(df):
    out = df.copy()
    out["_ts"] = pd.to_datetime(out["timestamp"])
    key = ["session_id", "_ts"] if "session_id" in out else ["_ts"]
    return out.sort_values(key, kind="stable").drop(columns="_ts").reset_index(drop=True)


def segments(df):
    keys = [c for c in ("subject", "session_id") if c in df] + ["label"]
    change = (df[keys] != df[keys].shift()).any(axis=1)
    return change.cumsum().to_numpy()


def primary_groups(df):
    if df["subject"].nunique() >= 3:
        return df["subject"].astype(str).to_numpy(), "leave-one-subject-out (group = subject)"
    if "session_id" in df and df["session_id"].nunique() >= 2:
        same = df.groupby("session_id")["subject"].nunique().max() == 1 and df["session_id"].nunique() == df["subject"].nunique()
        note = "; each session is one subject, so it is equivalent to cross-person" if same else ""
        return df["session_id"].astype(str).to_numpy(), f"leave-one-session-out (group = session_id{note})"
    block = (df["label"].diff() < 0).cumsum()
    groups = df["subject"].astype(str) + "_blok" + (block + 1).astype(str)
    return groups.to_numpy(), "across recording blocks (a new block each time the label sequence drops again)"


def time_chunks(df, k=5):
    seg = segments(df)
    chunk = np.zeros(len(df), dtype=int)
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        chunk[idx] = np.minimum((np.arange(len(idx)) * k) // len(idx), k - 1)
    return chunk


def grouped_splits(groups):
    uniq = np.unique(groups)
    return [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in uniq]


def random_splits(y, k=5):
    return list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def inner_cv(df_train, scheme):
    if scheme == "acak":
        return StratifiedKFold(3, shuffle=True, random_state=SEED), None
    if scheme == "final":
        groups = df_train["_group"].to_numpy()
        return GroupKFold(n_splits=min(len(np.unique(groups)), 5)), groups
    chunks = time_chunks(df_train)
    n = len(np.unique(chunks))
    return GroupKFold(n_splits=min(n, 5)), chunks


def fit_tuned(estimator, grid, df_train, features, scheme="kelompok"):
    X, y = df_train[features], df_train["label"].to_numpy()
    if not grid:
        return clone(estimator).fit(X, y), {}
    cv, groups = inner_cv(df_train, scheme)
    gs = GridSearchCV(clone(estimator), grid, scoring="f1_macro", cv=cv, n_jobs=-1)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_


def nested_oof(estimator, grid, df, features, splits, scheme="kelompok"):
    pred = np.full(len(df), -1)
    proba = np.full((len(df), len(LABELS)), np.nan)
    folds = []
    for train_idx, test_idx in splits:
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        model, params = fit_tuned(estimator, grid, train, features, scheme)
        pred[test_idx] = model.predict(test[features])
        cols = [LABELS.index(c) for c in model.classes_]
        proba[np.ix_(test_idx, cols)] = model.predict_proba(test[features])
        folds.append({
            "test_grup": sorted(map(str, test["_group"].unique())) if "_group" in test else None,
            "n_test": int(len(test_idx)),
            "params": {k: _plain(v) for k, v in params.items()},
            **score(test["label"].to_numpy(), pred[test_idx], brief=True),
            "_model": model,
            "_test_idx": test_idx,
        })
    return pred, np.nan_to_num(proba), folds


def brier_multiclass(y, proba):
    onehot = np.eye(len(LABELS))[np.searchsorted(LABELS, y)]
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def score(y, p, brief=False):
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y, p)),
        "f1_macro": float(f1.mean()),
        "recall_bahaya": float(rec[2]),
    }
    if brief:
        return out
    out.update({
        "precision_macro": float(prec.mean()),
        "recall_macro": float(rec.mean()),
        "per_kelas": {
            CLASSES[c]: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])}
            for i, c in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(y, p, labels=LABELS).tolist(),
    })
    return out


def majority_smooth(pred, k=3):
    out = np.empty_like(pred)
    for i in range(len(pred)):
        window = pred[max(0, i - k + 1): i + 1]
        values, counts = np.unique(window, return_counts=True)
        best = values[counts == counts.max()]
        out[i] = pred[i] if len(best) > 1 else best[0]
    return out


def switches_per_minute(seq):
    if len(seq) < 2:
        return 0.0
    return float((np.diff(seq) != 0).sum() / (len(seq) * WINDOW_S / 60.0))


def smoothing_effect(df, pred, groups, k=3):
    rows = []
    raw_all, smooth_all, y_all = [], [], []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        y, p = df["label"].to_numpy()[idx], pred[idx]
        s = majority_smooth(p, k)
        raw_all.append(p), smooth_all.append(s), y_all.append(y)
        rows.append({
            "grup": str(g),
            "f1_mentah": score(y, p)["f1_macro"],
            "f1_smoothing": score(y, s)["f1_macro"],
            "pindah_per_menit_mentah": switches_per_minute(p),
            "pindah_per_menit_smoothing": switches_per_minute(s),
            "pindah_per_menit_label_asli": switches_per_minute(y),
        })
    y, p, s = map(np.concatenate, (y_all, raw_all, smooth_all))
    return {
        "jendela_voting": k,
        "f1_macro_mentah": score(y, p)["f1_macro"],
        "f1_macro_smoothing": score(y, s)["f1_macro"],
        "recall_bahaya_mentah": score(y, p)["recall_bahaya"],
        "recall_bahaya_smoothing": score(y, s)["recall_bahaya"],
        "pindah_per_menit_mentah": float(np.mean([r["pindah_per_menit_mentah"] for r in rows])),
        "pindah_per_menit_smoothing": float(np.mean([r["pindah_per_menit_smoothing"] for r in rows])),
        "pindah_per_menit_label_asli": float(np.mean([r["pindah_per_menit_label_asli"] for r in rows])),
        "per_grup": rows,
    }, s


def select_model(results, tolerance=0.03):
    candidates = {k: v for k, v in results.items() if not k.startswith("Dummy")}
    best_f1 = max(v["f1_macro"] for v in candidates.values())
    near = {k: v for k, v in candidates.items() if v["f1_macro"] >= best_f1 - tolerance}
    return max(near, key=lambda k: (near[k]["recall_bahaya"], near[k]["f1_macro"]))


def _plain(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v
