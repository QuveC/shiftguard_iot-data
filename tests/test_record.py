import csv
import json

import pytest

import record_dataset as rd
from common import COLUMNS

FPS = 20
DT = 1 / FPS
OPEN = (0.30, 0.10, 0.40)
CLOSED = (0.08, 0.10, 0.40)
ENV = {"TEMP": 29.0, "HUM": 70.0, "LDR": 2400.0}


class Session:
    def __init__(self, tmp_path, session_id="A_S1", need_ldr=False, env=ENV):
        self.path = tmp_path / "dataset_v2.csv"
        self.writer = rd.DatasetWriter(str(self.path))
        self.recorder = rd.Recorder("A", session_id, self.writer, target=45, need_ldr=need_ldr)
        self.env = env
        self.i = 0

    def play(self, metrics, s, env=None):
        for _ in range(round(s * FPS)):
            self.recorder.frame(self.i * DT, metrics, self.env if env is None else env)
            self.i += 1

    def rows(self):
        self.writer.file.flush()
        with open(self.path, newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))


def calibrated(tmp_path, **kwargs):
    s = Session(tmp_path, **kwargs)
    s.play(OPEN, 3.1)
    assert s.recorder.calibrated
    return s


def test_nothing_written_before_space(tmp_path):
    s = calibrated(tmp_path)
    s.play(OPEN, 9)
    assert s.rows() == []


def test_first_window_after_resume_is_dropped(tmp_path):
    s = calibrated(tmp_path)
    s.recorder.key(" ")
    s.play(OPEN, 2.5)
    assert s.rows() == [] and s.recorder.dropped["transisi"] == 0
    s.play(OPEN, 1.0)
    assert s.recorder.dropped["transisi"] == 1 and s.rows() == []
    s.play(OPEN, 3.0)
    rows = s.rows()
    assert len(rows) == 1 and rows[0]["label"] == "0" and rows[0]["session_id"] == "A_S1"


def test_label_change_drops_partial_and_one_full_window(tmp_path):
    s = calibrated(tmp_path)
    s.recorder.key(" ")
    s.play(OPEN, 6.5)
    assert len(s.rows()) == 1
    s.play(OPEN, 1.5)
    s.recorder.key("2")
    s.play(CLOSED, 9.5)
    rows = s.rows()
    assert [r["label"] for r in rows] == ["0", "2", "2"]
    assert s.recorder.dropped["transisi"] == 2
    assert all(float(r["perclos"]) == 1.0 for r in rows[1:])


def test_pause_stops_writing_and_resume_drops_one(tmp_path):
    s = calibrated(tmp_path)
    s.recorder.key(" ")
    s.play(OPEN, 6.5)
    s.recorder.key(" ")
    s.play(OPEN, 9)
    assert len(s.rows()) == 1
    s.recorder.key(" ")
    s.play(OPEN, 6.5)
    assert len(s.rows()) == 2
    assert s.recorder.dropped["transisi"] == 2


def test_window_with_little_face_is_dropped(tmp_path):
    s = calibrated(tmp_path)
    s.recorder.key(" ")
    s.play(OPEN, 3.5)
    s.play(None, 2)
    s.play(OPEN, 0.7)
    assert s.rows() == [] and s.recorder.dropped["wajah"] == 1


def test_label_warnings_counted_but_label_kept(tmp_path):
    s = calibrated(tmp_path)
    s.recorder.key(" ")
    s.play(OPEN, 3.5)
    s.play(CLOSED, 2.5)
    s.play(OPEN, 0.2)
    rows = s.rows()
    assert rows[0]["label"] == "0"
    assert s.recorder.warnings["safe_mata_tertutup"] == 1
    assert s.recorder.active_warning(s.i * DT) == rd.WARNINGS["safe_mata_tertutup"]
    path = rd.save_session(s.recorder.info("0"), str(tmp_path / "sessions"))
    info = json.loads(open(path, encoding="utf-8").read())
    assert info["warnings"]["safe_mata_tertutup"]["jendela"] == 1
    assert info["baseline"]["ear"] == pytest.approx(0.30)
    assert info["baseline"]["ldr_median"] == 2400.0
    assert info["rows"]["SAFE"] == 1


def test_bahaya_warning_when_eyes_open(tmp_path):
    s = calibrated(tmp_path)
    s.recorder.key("2")
    s.recorder.key(" ")
    s.play(OPEN, 6.5)
    assert s.recorder.warnings["bahaya_belum_terlihat"] == 1


def test_calibration_waits_for_ldr_then_stores_median(tmp_path):
    s = Session(tmp_path, need_ldr=True, env={})
    s.play(OPEN, 4)
    assert not s.recorder.calibrated and s.recorder.waiting_ldr
    s.play(OPEN, 0.1, env={"LDR": 3000.0})
    assert s.recorder.calibrated
    assert s.recorder.info("x")["baseline"]["ldr_median"] == 3000.0


def test_without_serial_env_empty(tmp_path):
    s = calibrated(tmp_path, env={})
    s.recorder.key(" ")
    s.play(OPEN, 6.5)
    row = s.rows()[0]
    assert row["temp"] == row["hum"] == row["ldr"] == ""


def test_header_written_once_and_ids_continue(tmp_path):
    s = calibrated(tmp_path)
    s.recorder.key(" ")
    s.play(OPEN, 9.5)
    s.writer.close()
    writer = rd.DatasetWriter(str(s.path))
    assert writer.next_id == 3 and writer.total == 2 and writer.sessions == {"A_S1"}
    writer.close()
    with open(s.path, encoding="utf-8") as file:
        assert next(csv.reader(file)) == COLUMNS


def test_different_header_rejected(tmp_path):
    path = tmp_path / "v1.csv"
    path.write_text("timestamp,subject,window_id,label\n2026,A,1,0\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="tidak boleh dicampur"):
        rd.DatasetWriter(str(path))


def test_duplicate_session_rejected(tmp_path):
    s = calibrated(tmp_path)
    s.recorder.key(" ")
    s.play(OPEN, 6.5)
    s.writer.close()
    writer = rd.DatasetWriter(str(s.path))
    with pytest.raises(SystemExit, match="sudah ada"):
        writer.require_new_session("A_S1")
    writer.require_new_session("A_S2")
    writer.close()


def test_args_require_session_and_validate_name():
    with pytest.raises(SystemExit):
        rd.parse_args(["--subject", "A"])
    with pytest.raises(SystemExit):
        rd.parse_args(["--subject", "A", "--session", "A S1"])
    args = rd.parse_args(["--subject", "A", "--session", "A_S1"])
    assert args.target == 45 and args.out.endswith("dataset_v2.csv")
