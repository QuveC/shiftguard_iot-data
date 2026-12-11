from helpers import window
from storage import Store

RESULT = {"verdict": "Siap", "safe_pct": 95.0, "lelah_pct": 5.0, "bahaya_pct": 0.0, "perclos": 6.0, "blink_rate": 15.0}


def test_database_uses_wal(store):
    assert store.query("PRAGMA journal_mode").iloc[0, 0] == "wal"


def test_session_roundtrip(store):
    sid = store.start_session("A", "http://cam", "v1", started_at="2026-12-10T20:00:00")
    store.add_windows(sid, [window("2026-12-10T20:00:02", 0), window("2026-12-10T20:00:01", 1, reason="Mata tertutup 2.0 detik")])
    store.add_event(sid, "masuk_bahaya", "uji", ts="2026-12-10T20:00:02")
    store.end_session(sid, "2026-12-10T20:10:00")
    windows = store.windows(sid)
    assert windows["ts"].tolist() == ["2026-12-10T20:00:01", "2026-12-10T20:00:02"]
    assert windows.iloc[0]["reason"] == "Mata tertutup 2.0 detik"
    assert store.last_window(sid)["state"] == 0
    assert store.session(sid)["ended_at"] == "2026-12-10T20:10:00"
    assert store.events(sid)["type"].tolist() == ["masuk_bahaya"]


def test_reader_sees_writer_rows(cfg):
    writer = Store(cfg["storage"]["database"])
    reader = Store(cfg["storage"]["database"])
    sid = writer.start_session("A", "cam", "v1")
    writer.add_window(sid, window("2026-12-10T20:00:01"))
    assert len(reader.windows(sid)) == 1
    writer.close()
    reader.close()


def test_latest_session_skips_history(store):
    live = store.start_session("A", "cam", "v1")
    store.start_session("A", "simulator:riwayat", "simulasi", mode="riwayat")
    assert store.latest_session()["id"] == live


def test_commands_flow(store):
    command_id = store.add_command("alarm_off", {"session_id": 3})
    pending = store.pending_commands()
    assert [(c["id"], c["type"], c["payload"]) for c in pending] == [(command_id, "alarm_off", {"session_id": 3})]
    store.set_command(command_id, "selesai")
    assert store.pending_commands() == []
    assert store.command(command_id)["status"] == "selesai"


def test_heartbeat_keeps_one_row_per_session(store):
    sid = store.start_session("A", "cam", "v1")
    store.beat(sid, camera=True, serial=False)
    store.beat(sid, camera=False, serial=True)
    beat = store.heartbeat(sid)
    assert (beat["camera"], beat["serial"]) == (0, 1)
    assert len(store.query("SELECT * FROM heartbeat")) == 1


def test_readiness_and_users(store):
    store.add_readiness("B", RESULT, ts="2026-12-10T19:50:00")
    store.start_session("A", "cam", "v1")
    assert store.users() == ["A", "B"]
    assert store.readiness("B").iloc[0]["verdict"] == "Siap"


def test_delete_user_removes_only_that_user(store):
    a = store.start_session("A", "cam", "v1")
    store.add_window(a, window("2026-12-10T20:00:01"))
    store.add_event(a, "mulai_sesi")
    store.beat(a, True, True)
    store.add_readiness("A", RESULT)
    b = store.start_session("B", "cam", "v1")
    store.add_window(b, window("2026-12-10T20:00:01"))
    assert store.delete_user("A") == 1
    assert store.sessions(user="A").empty
    assert store.readiness("A").empty
    assert store.query("SELECT COUNT(*) AS n FROM events").iloc[0]["n"] == 0
    assert len(store.windows(b)) == 1
