import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"
CONFIG_ENV = "SHIFTGUARD_CONFIG"

STATES = {0: "SAFE", 1: "DROWSY", 2: "DANGER"}
COLORS = {0: "#22C55E", 1: "#FACC15", 2: "#EF4444"}
IDLE = "#6B7280"
SIMULATED_MODES = ("skenario", "riwayat", "replay")


def load(path=None):
    with open(path or os.environ.get(CONFIG_ENV) or CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve(relative):
    path = Path(relative)
    return path if path.is_absolute() else ROOT / path


def dataset():
    for name in ("dataset_v2.csv", "dataset_v1.csv"):
        path = ROOT / "data" / name
        if path.is_file():
            return path
    return None
