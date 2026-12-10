import csv
import random

import pytest

import check_dataset as cd
from common import COLUMNS

PROFILE = {
    0: {"perclos": 0.0, "longest_closure_s": 0.0},
    1: {"perclos": 0.2, "longest_closure_s": 0.5},
    2: {"perclos": 0.9, "longest_closure_s": 2.7},
}


def row(subject, session, label, t, ldr=2400.0, **overrides):
    base = {c: 0.5 for c in COLUMNS}
    base.update(timestamp="2026-12-10T10:00:00", subject=subject, session_id=session, window_id=1,
                session_s=t, temp=29.0, hum=70.0, ldr=ldr, label=label, **PROFILE[label])
    base.update(overrides)
    return base


def write(path, rows, columns=COLUMNS):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def run(path, tmp_path):
    return cd.main(["--data", path, "--summary", str(tmp_path / "summary.csv"), "--report", str(tmp_path / "check.txt")])


def has(check, text):
    return any(text in w for w in check.warnings)


@pytest.fixture
def clean_rows():
    rng = random.Random(1)
    rows = []
    for subject in "ABC":
        for s in (1, 2):
            labels = [0, 1, 2] * 20
            rng.shuffle(labels)
            rows += [row(subject, f"{subject}_S{s}", l, i * 3.0, ldr=rng.uniform(2100, 3200),
                         temp=rng.uniform(27, 31), hum=rng.uniform(60, 80)) for i, l in enumerate(labels)]
    return rows


def test_clean_dataset_has_no_warnings(clean_rows, tmp_path):
    check = run(write(tmp_path / "d.csv", clean_rows), tmp_path)
    assert check.warnings == []
    summary = list(csv.DictReader(open(tmp_path / "summary.csv", encoding="utf-8")))
    assert [(s["kelas"], s["n"]) for s in summary] == [("SAFE", "120"), ("LELAH", "120"), ("BAHAYA", "120")]
    assert "RINGKASAN PERINGATAN (0)" in (tmp_path / "check.txt").read_text(encoding="utf-8")


def test_problem_dataset(tmp_path):
    rows = []
    for i in range(30):
        rows.append(row("A", "A_S1", 0, i * 3.0, ldr=2200))
    for i in range(20):
        rows.append(row("A", "A_S1", 1, 90 + i * 3.0, ldr=2700))
    for i in range(10):
        rows.append(row("A", "A_S1", 2, 150 + i * 3.0, ldr=3100))
    rows += [row("B", "B_S1", 0, i * 3.0) for i in range(5)]
    rows[0].update(perclos=0.8)
    rows[1].update(perclos=0.0, longest_closure_s=0.4)
    rows[30].update(longest_closure_s=2.0, perclos=0.6)
    rows[2].update(longest_closure_s=12.0, perclos=0.9)
    rows[3].update(ear_mean="")
    rows[4].update(mar_max="abc")
    check = run(write(tmp_path / "bad.csv", rows), tmp_path)
    assert has(check, "< 150")
    assert sum("< 50" in w for w in check.warnings) == 3
    assert has(check, "tidak seimbang")
    assert has(check, "Sesi B_S1 tidak punya kelas: LELAH, BAHAYA")
    assert has(check, "Hanya 2 subjek")
    assert has(check, "2 baris SAFE dengan perclos > 0.5 atau longest_closure_s > 1.5")
    assert has(check, "1 baris LELAH dengan longest_closure_s > 1.5")
    assert has(check, "1 baris perclos 0 tapi longest_closure_s > 0")
    assert has(check, "1 baris longest_closure_s > 3.0")
    assert has(check, "Kebocoran ldr")
    assert has(check, "Kebocoran sesi A_S1")
    text = (tmp_path / "check.txt").read_text(encoding="utf-8")
    assert "Baris kosong/rusak: 2" in text
    assert "ear_mean kosong" in text and "mar_max='abc' bukan angka" in text


def test_v1_without_session_id(tmp_path):
    v1_columns = [c for c in COLUMNS if c not in ("session_id", "closure_carry_s")]
    rows = [row("A", "", l, i * 3.0) for i, l in enumerate([0] * 60 + [1] * 60 + [2] * 60)]
    check = run(write(tmp_path / "v1.csv", rows, v1_columns), tmp_path)
    assert not check.has_session
    text = (tmp_path / "check.txt").read_text(encoding="utf-8")
    assert "cek per sesi dilewati" in text
    assert "Tabel subject x label" in text
    assert has(check, "Kebocoran subjek A")


def test_spearman():
    assert cd.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert cd.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert cd.spearman([1, 1, 1], [1, 2, 3]) is None
    assert cd.ranks([10, 20, 20, 30]) == [1, 2.5, 2.5, 4]
