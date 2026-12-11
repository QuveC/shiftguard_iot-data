import math

import pandas as pd

from predictor import load_card

WHOLE_WINDOW_S = 2.9
NO_FACE = "Wajah tidak terdeteksi, status dipertahankan"
HOLDING = "Alarm bertahan sampai Anda lulus uji kesadaran"
MIXED = "Tidak ada satu tanda yang menonjol, model menilai dari gabungan beberapa tanda"


def closure_text(row, value, mean):
    carry = number(row.get("closure_carry_s")) or 0.0
    total = value + carry if carry > 0 and value >= WHOLE_WINDOW_S else value
    return f"mata tertutup {total:.1f} detik"


SIGNS = {
    "longest_closure_s": (1, closure_text),
    "perclos": (1, lambda row, value, mean: f"PERCLOS {value:.0%} (saat segar {mean:.0%})"),
    "ear_rel_mean": (-1, lambda row, value, mean: f"bukaan mata {value / mean:.0%} dari saat segar"),
    "pitch_delta_max": (1, lambda row, value, mean: "kepala menunduk"),
    "mar_max": (1, lambda row, value, mean: "menguap" if row.get("yawn") == 1 else "mulut terbuka lebar"),
    "blink_count": (1, lambda row, value, mean: f"berkedip {value:.0f} kali dalam 3 detik"),
}


KINDS = (
    ("mata tertutup", "mata tertutup lama"),
    ("perclos", "PERCLOS tinggi"),
    ("bukaan mata", "mata menyipit"),
    ("kepala menunduk", "kepala menunduk"),
    ("menguap", "menguap"),
    ("mulut terbuka", "mulut terbuka lebar"),
    ("berkedip", "sering berkedip"),
)


def sign_counts(reasons, top=3):
    counts = {}
    for reason in reasons:
        text = str(reason).lower()
        for needle, kind in KINDS:
            if needle in text:
                counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1])[:top])


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def dataset_stats(path):
    frame = pd.read_csv(path)
    safe = frame[frame["label"] == 0]
    return {name: {"mean": float(safe[name].mean()), "std": float(safe[name].std())} for name in SIGNS if name in safe}


def load_stats(card_path, dataset_path):
    card = load_card(card_path) or {}
    if card.get("safe_stats"):
        return card["safe_stats"], f"model_card.json (model {card.get('version', '-')})"
    if dataset_path is not None:
        return dataset_stats(dataset_path), f"baris SAFE {dataset_path.name}"
    return {}, "tidak ada"


def sentence(parts):
    text = " · ".join(parts)
    return text[:1].upper() + text[1:]


class Explainer:
    def __init__(self, stats, min_z=2.0, max_items=3):
        self.stats = stats
        self.min_z = min_z
        self.max_items = max_items

    def signs(self, row):
        found = []
        for name, (direction, text) in SIGNS.items():
            value, stat = number(row.get(name)), self.stats.get(name)
            if value is None or not stat:
                continue
            z = direction * (value - stat["mean"]) / max(stat["std"], 1e-6)
            if name == "mar_max" and row.get("yawn") == 1:
                z = max(z, self.min_z)
            if z >= self.min_z:
                found.append((z, text(row, value, stat["mean"])))
        found.sort(key=lambda item: -item[0])
        return [text for _, text in found[: self.max_items]]

    def reason(self, row, state, predicted=True, holding=False):
        if state == 0:
            return None
        if not predicted:
            return NO_FACE
        parts = self.signs(row)
        if holding:
            return sentence([HOLDING] + parts)
        return sentence(parts) if parts else MIXED


def from_config(cfg, settings):
    stats, source = load_stats(settings.resolve(cfg["model"]["card"]), settings.dataset())
    rules = cfg.get("explain", {})
    return Explainer(stats, rules.get("min_z", 2.0), rules.get("max_items", 3)), source
