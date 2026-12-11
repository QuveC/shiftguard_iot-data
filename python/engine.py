import argparse
import signal
import sys
import time

import cv2

import explain
import settings
from awareness import BlinkTest
from common import LABELS, LEFT_EYE, RIGHT_EYE, Calibrator, FaceTracker, SerialLink, VideoSource, put_text, require_model
from features import (CALIB_WINDOWS, MIN_FACE_RATIO, MODEL_INPUTS, WINDOW_S, SessionCalibration, SlidingWindow, calibrate_row,
                      needs_calibration, with_env)
from predictor import ModelError, load
from profiles import CONSENT, Profiles, valid_name
from readiness import summarize
from status import Alarm, StateFilter
from storage import Store
from storage import now as stamp

WINDOW_KEYS = (
    "ear_rel_mean", "perclos", "longest_closure_s", "mar_max", "pitch_delta_max",
    "blink_count", "yawn", "face_ratio", "temp", "hum", "ldr",
)


class CameraError(RuntimeError):
    pass


class Actuator:
    def __init__(self, link, on_lost=None):
        self.link = link
        self.on_lost = on_lost
        self.sent = None

    @property
    def connected(self):
        return self.link.connected

    def guard(self, action):
        if not self.link.connected:
            return
        try:
            action()
        except Exception as error:
            self.lost(error)

    def poll(self):
        self.guard(self.link.poll)
        return self.link.env

    def send(self, state, force=False):
        if state == self.sent and not force:
            return
        self.sent = state
        self.guard(lambda: self.link.send(str(state)))

    def lost(self, error):
        port, self.link.port = self.link.port, None
        self.link.env.clear()
        try:
            port.close()
        except Exception:
            pass
        print(f"PERINGATAN: Serial terputus ({error}). Engine lanjut tanpa aktuator.")
        if self.on_lost:
            self.on_lost(str(error))

    def close(self):
        self.link.close()


class ReadinessCheck:
    def __init__(self, predictor, baseline, cfg, user, command_id, started):
        status = cfg["status"]
        self.predictor = predictor
        self.window = SlidingWindow(baseline["ear"], baseline["pitch"], status["step_s"])
        self.filter = StateFilter(status["vote_length"], status["bahaya_threshold"])
        self.rules = cfg["readiness"]
        self.user = user
        self.command_id = command_id
        self.started = started
        self.states, self.perclos, self.blinks, self.faceless = [], [], [], 0
        self.dkal = baseline.get("dkal") if needs_calibration(predictor.features) else None

    def remaining(self, now):
        return max(0.0, self.rules["duration_s"] - (now - self.started))

    def add(self, now, metrics, env):
        for features in self.window.add(now, metrics):
            if features["face_ratio"] < MIN_FACE_RATIO:
                self.faceless += 1
                continue
            row = with_env(features, env)
            if self.dkal is not None:
                row = calibrate_row(row, self.dkal)
            _, state = self.filter.update(self.predictor.proba(row))
            self.states.append(state)
            self.perclos.append(features["perclos"])
            self.blinks.append(features["blink_count"])
        return self.remaining(now) == 0

    def result(self):
        return summarize(self.states, self.perclos, self.blinks, self.faceless, self.rules)


class Engine:
    def __init__(self, predictor, store, actuator, cfg, session_id, baseline, explainer=None, profiles=None, user=None, fresh=False):
        status, awareness = cfg["status"], cfg["awareness"]
        self.predictor = predictor
        self.store = store
        self.actuator = actuator
        self.cfg = cfg
        self.session_id = session_id
        self.explainer = explainer or explain.Explainer({})
        self.profiles = profiles
        self.window = SlidingWindow(baseline["ear"], baseline["pitch"], status["step_s"])
        self.alarm = Alarm(StateFilter(status["vote_length"], status["bahaya_threshold"]), WINDOW_S)
        self.blink = BlinkTest(baseline["ear"], awareness["blinks"], awareness["within_s"], awareness["fast_blink_s"])
        self.face_lost_s = status["face_lost_s"]
        self.state = 0
        self.last = None
        self.last_face = None
        self.face_lost = False
        self.check = None
        self.calibration = SessionCalibration() if needs_calibration(predictor.features) else None
        self.user = user
        self.save_dkal = profiles is not None and user is not None and (fresh or not baseline.get("dkal"))

    @property
    def calibrating(self):
        return self.calibration is not None and not self.calibration.done

    def event(self, kind, detail=""):
        self.store.add_event(self.session_id, kind, detail)

    def frame(self, now, metrics, env):
        self.track_face(now, metrics)
        if self.alarm.active and self.blink.update(now, metrics):
            self.release(now, "uji_lulus")
        if self.check is not None and self.check.add(now, metrics, env):
            self.finish_check()
        return [self.decide(now, features, env) for features in self.window.add(now, metrics)]

    def track_face(self, now, metrics):
        if metrics is not None or self.last_face is None:
            self.last_face, self.face_lost = now, False
            return
        if not self.face_lost and now - self.last_face > self.face_lost_s:
            self.face_lost = True
            self.event("wajah_hilang", f"wajah tidak terlihat {now - self.last_face:.0f} detik")

    def decide(self, now, features, env):
        row = with_env(features, env)
        if self.calibrating:
            return self.calibrate_window(now, features, row)
        if self.calibration is not None:
            row = calibrate_row(row, self.calibration.baseline)
        proba = pred = None
        entered = False
        predicted = features["face_ratio"] >= MIN_FACE_RATIO
        if predicted:
            proba = self.predictor.proba(row)
            pred, state, entered = self.alarm.decide(now, proba)
            self.set_state(state)
        reason = self.explainer.reason(row, self.state, predicted, self.alarm.held)
        if entered:
            self.blink.reset()
            self.event("masuk_bahaya", f"probabilitas BAHAYA {proba[2]:.0%} · {reason}")
            print(f"BAHAYA: {reason}. Kedipkan mata 2 kali dengan cepat untuk mematikan alarm.")
        return self.save_window(row, proba, pred, reason)

    def calibrate_window(self, now, features, row):
        if self.calibration.add(now, features):
            self.finish_calibration()
            return self.save_window(row, None, None, "Kalibrasi awal sesi selesai")
        return self.save_window(row, None, None, f"Kalibrasi awal sesi ({len(self.calibration.rows)}/{CALIB_WINDOWS} jendela), belum memprediksi")

    def finish_calibration(self):
        baseline = self.calibration.baseline
        self.event("kalibrasi_sesi", f"{CALIB_WINDOWS} jendela, EAR rata-rata {baseline['ear_mean']:.3f}, PERCLOS {baseline['perclos']:.0%}")
        print("Kalibrasi awal sesi selesai. Prediksi model dimulai.")
        if self.save_dkal:
            self.profiles.set_dkal(self.user, baseline)
            self.save_dkal = False

    def save_window(self, row, proba, pred, reason):
        record = {
            "ts": stamp(),
            **{key: row.get(key) for key in WINDOW_KEYS},
            "p_safe": None if proba is None else round(proba[0], 4),
            "p_lelah": None if proba is None else round(proba[1], 4),
            "p_bahaya": None if proba is None else round(proba[2], 4),
            "pred": pred,
            "state": self.state,
            "reason": reason,
        }
        self.store.add_window(self.session_id, record)
        self.last = record
        return record

    def set_state(self, state):
        self.state = state
        self.actuator.send(state)

    def release(self, now, kind):
        response, state = self.alarm.release(now)
        self.set_state(state)
        if kind == "uji_lulus":
            self.event(kind, f"{response:.1f}")
            print(f"Lulus uji kesadaran dalam {response:.1f} detik. Alarm dimatikan.")
        else:
            self.event(kind, f"{response:.1f} detik setelah masuk BAHAYA")
            print("Alarm dimatikan lewat tombol darurat di dashboard.")

    def handle_commands(self, now):
        for command in self.store.pending_commands():
            handler = {"alarm_off": self.alarm_off, "readiness": self.start_check}.get(command["type"])
            status = handler(now, command) if handler else "diabaikan: jenis perintah tidak dikenal"
            self.store.set_command(command["id"], status)

    def alarm_off(self, now, command):
        if command["payload"].get("session_id") not in (None, self.session_id):
            return "kedaluwarsa"
        if not self.alarm.active:
            return "diabaikan: alarm tidak sedang aktif"
        self.release(now, "alarm_darurat")
        return "selesai"

    def start_check(self, now, command):
        user = command["payload"].get("user")
        if self.check is not None:
            return "ditolak: cek lain sedang berjalan"
        profile = (self.profiles.load(user) if self.profiles and user else None) or {}
        if not profile.get("baseline"):
            return f"ditolak: profil {user} belum punya baseline, kalibrasi dulu saat segar"
        if needs_calibration(self.predictor.features) and not profile["baseline"].get("dkal"):
            return f"ditolak: profil {user} belum punya kalibrasi 30 detik, jalankan engine dengan --calibrate saat segar"
        self.check = ReadinessCheck(self.predictor, profile["baseline"], self.cfg, user, command["id"], now)
        self.event("cek_kesiapan", f"mulai untuk {user}")
        print(f"Cek kesiapan {user} dimulai, {self.cfg['readiness']['duration_s']} detik. Tatap kamera dengan santai.")
        return "berjalan"

    def finish_check(self):
        check, self.check = self.check, None
        result = check.result()
        if result is None:
            self.store.set_command(check.command_id, "gagal: wajah kurang terlihat selama cek, ulangi sambil menatap kamera")
            self.event("cek_kesiapan", f"{check.user}: gagal, wajah kurang terlihat")
            return
        self.store.add_readiness(check.user, result)
        self.store.set_command(check.command_id, "selesai")
        self.event("cek_kesiapan", f"{check.user}: {result['verdict']} (SAFE {result['safe_pct']:.0f}%)")
        print(f"Cek kesiapan {check.user}: {result['verdict']}.")


class Capture:
    def __init__(self, landmarker):
        self.landmarker = landmarker
        self.landmarks = None

    def detect_for_video(self, image, timestamp_ms):
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        self.landmarks = result.face_landmarks[0] if result.face_landmarks else None
        return result

    def close(self):
        self.landmarker.close()


class Preview:
    def __init__(self, tracker):
        self.capture = Capture(tracker.landmarker)
        tracker.landmarker = self.capture

    def show(self, frame, lines):
        height, width = frame.shape[:2]
        if self.capture.landmarks is not None:
            for index in RIGHT_EYE + LEFT_EYE:
                point = self.capture.landmarks[index]
                cv2.circle(frame, (int(point.x * width), int(point.y * height)), 2, (0, 255, 255), -1)
        for i, (text, color, scale) in enumerate(lines):
            put_text(frame, text, 35 + i * 32, color, scale, 2)
        cv2.imshow("ShiftGuard Engine", frame)
        return cv2.waitKey(1) & 0xFF == ord("q")

    def close(self):
        cv2.destroyAllWindows()


def status_lines(engine, now=None):
    name, color = LABELS[str(engine.state)]
    lines = [(name, color, 1.1)]
    if engine.calibrating:
        lines.append((f"Kalibrasi awal sesi: {len(engine.calibration.rows)}/{CALIB_WINDOWS} jendela", (255, 255, 0), 0.7))
    if engine.alarm.active:
        lines.append(("Kedipkan mata 2x dengan cepat", (0, 0, 255), 0.7))
    if engine.check is not None and now is not None:
        lines.append((f"Cek kesiapan: {engine.check.remaining(now):.0f} s lagi", (255, 255, 0), 0.65))
    last = engine.last
    if last is None:
        return lines
    if last["p_safe"] is None:
        return lines if engine.calibrating else lines + [("Wajah tidak terdeteksi", (0, 0, 255), 0.7)]
    return lines + [
        (f"SAFE {last['p_safe']:.0%}  LELAH {last['p_lelah']:.0%}  BAHAYA {last['p_bahaya']:.0%}", (255, 255, 255), 0.65),
        (f"PERCLOS {last['perclos']:.0%}  mata tertutup {last['longest_closure_s']:.1f} s", (255, 255, 255), 0.65),
    ]


def calibrate(source, tracker, actuator, preview=None, clock=time.monotonic):
    calibrator = Calibrator()
    print("Kalibrasi: tatap kamera dengan wajah netral selama 3 detik.")
    while not calibrator.done:
        frame = source.read()
        if frame is None:
            raise CameraError("Kamera tidak mengirim gambar saat kalibrasi.")
        now = clock()
        frame, metrics = tracker.process(frame, now)
        actuator.poll()
        if metrics is not None:
            calibrator.add(metrics[0], metrics[2], now)
        if preview and preview.show(frame, [("Kalibrasi: tatap kamera", (255, 255, 255), 0.8)]):
            raise KeyboardInterrupt
    return {"ear": calibrator.base_ear, "pitch": calibrator.base_pitch}


def baseline_for(profiles, user, recalibrate, source, tracker, actuator, preview, clock):
    saved = (profiles.load(user) or {}).get("baseline")
    if saved and not recalibrate:
        print(f"Memakai baseline {user} yang dikalibrasi {saved.get('calibrated_at', '-')}. Pakai --calibrate untuk mengulang saat segar.")
        return saved
    baseline = calibrate(source, tracker, actuator, preview, clock)
    profiles.set_baseline(user, baseline["ear"], baseline["pitch"])
    print(f"Kalibrasi selesai: EAR {baseline['ear']:.3f}, pitch {baseline['pitch']:.3f}. Disimpan ke profil {user}.")
    return baseline


def run(engine, source, tracker, preview=None, clock=time.monotonic, pause=time.sleep, beat_s=1.0):
    camera_ok, last_beat = True, None
    while True:
        frame = source.read()
        now = clock()
        if last_beat is None or now - last_beat >= beat_s:
            engine.store.beat(engine.session_id, camera_ok and frame is not None, engine.actuator.connected)
            engine.handle_commands(now)
            last_beat = now
        if frame is None:
            if camera_ok:
                camera_ok = False
                engine.event("kamera_putus", "stream tidak mengirim gambar, mencoba menyambung ulang")
                print("Kamera terputus, mencoba menyambung ulang...")
            pause(1.0)
            continue
        if not camera_ok:
            camera_ok = True
            engine.event("kamera_tersambung")
            print("Kamera tersambung lagi.")
        frame, metrics = tracker.process(frame, now)
        engine.frame(now, metrics, engine.actuator.poll())
        if preview and preview.show(frame, status_lines(engine, now)):
            break


def shutdown(actuator, store, session_id, closers):
    steps = [actuator.close]
    if session_id is not None:
        steps += [lambda: store.add_event(session_id, "selesai_sesi"), lambda: store.end_session(session_id)]
    for step in steps + list(closers):
        try:
            step()
        except Exception as error:
            print(f"Gagal saat menutup: {error}")


def serve(predictor, store, profiles, actuator, source, tracker, cfg, user, recalibrate=False, preview=None,
          clock=time.monotonic, pause=time.sleep, explainer=None):
    session_id = None
    fresh = recalibrate or not ((profiles.load(user) or {}).get("baseline"))
    closers = [source.release, tracker.close] + ([preview.close] if preview else []) + [store.close]
    try:
        baseline = baseline_for(profiles, user, recalibrate, source, tracker, actuator, preview, clock)
        session_id = store.start_session(user, str(getattr(source, "source", "")), predictor.version, "live", cfg["status"]["step_s"])
        actuator.on_lost = lambda detail: store.add_event(session_id, "serial_putus", detail)
        store.add_event(session_id, "mulai_sesi", f"baseline EAR {baseline['ear']:.3f}, pitch {baseline['pitch']:.3f}")
        if not actuator.connected:
            store.add_event(session_id, "serial_putus", "Serial tidak tersedia saat mulai, aktuator tidak dikendalikan")
        expired = store.expire_commands()
        if expired:
            print(f"{expired} perintah lama dari dashboard diabaikan karena dibuat sebelum engine berjalan.")
        engine = Engine(predictor, store, actuator, cfg, session_id, baseline, explainer, profiles, user, fresh)
        print(f"Engine berjalan untuk {user} (sesi {session_id}, model {predictor.version}). Ctrl+C untuk berhenti.")
        if engine.calibrating:
            print(f"Kalibrasi awal sesi: duduk tegak dan tatap kamera dengan mata terbuka normal selama sekitar {CALIB_WINDOWS * WINDOW_S:.0f} detik. Model belum memprediksi selama kalibrasi.")
        run(engine, source, tracker, preview, clock, pause)
    except KeyboardInterrupt:
        print("Dihentikan.")
    finally:
        connected = actuator.connected
        shutdown(actuator, store, session_id, closers)
        print("ESP32 dikirimi '0': LED hijau, relay mati, buzzer diam." if connected else "Serial tidak tersambung, tidak ada perintah ke ESP32.")
    return session_id


def ensure_profile(profiles, user, agreed, ask=input):
    if not valid_name(user):
        sys.exit("--user hanya boleh huruf, angka, garis bawah, atau tanda minus (maksimal 32 karakter).")
    profile = profiles.load(user)
    if profile is not None:
        if profile.get("simulated"):
            sys.exit(f"{user} adalah pengguna data simulasi. Pakai nama lain untuk pemakaian nyata.")
        return profile
    print(CONSENT)
    if not agreed and ask("Setuju? (y/n): ").strip().lower() not in ("y", "ya"):
        sys.exit("Tanpa persetujuan, data tidak disimpan dan engine tidak dijalankan.")
    return profiles.create(user)


def interrupt(signum, frame):
    raise KeyboardInterrupt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Engine ShiftGuard: kamera, model ML, aktuator ESP32, dan database.")
    parser.add_argument("--user", required=True, help="nama atau ID pengguna, misal A")
    parser.add_argument("--source", default=None, help="URL stream ESP32-CAM atau indeks webcam (misal 0)")
    parser.add_argument("--port", default=None, help="port Serial ESP32, default dari config.yaml")
    parser.add_argument("--preview", action="store_true", help="tampilkan jendela video dengan status dan landmark mata")
    parser.add_argument("--calibrate", action="store_true", help="kalibrasi ulang walaupun baseline tersimpan")
    parser.add_argument("--setuju", action="store_true", help="setujui penyimpanan data untuk pengguna baru tanpa ditanya")
    parser.add_argument("--config", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = settings.load(args.config)
    try:
        predictor = load(settings.resolve(cfg["model"]["path"]), MODEL_INPUTS)
    except ModelError as error:
        sys.exit(f"Model tidak bisa dipakai: {error}")
    profiles = Profiles(settings.resolve(cfg["storage"]["profiles"]))
    ensure_profile(profiles, args.user, args.setuju)
    explainer, stats_source = explain.from_config(cfg, settings)
    print(f"Penjelasan peringatan dibandingkan dengan statistik SAFE dari {stats_source}.")
    require_model()
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)
    store = Store(settings.resolve(cfg["storage"]["database"]))
    actuator = Actuator(SerialLink.open(args.port or cfg["serial"]["port"], cfg["serial"]["baud"]))
    try:
        actuator.send(0, force=True)
        source = VideoSource(args.source or cfg["camera"]["url"])
        tracker = FaceTracker()
    except BaseException:
        shutdown(actuator, store, None, [store.close])
        raise
    try:
        serve(predictor, store, profiles, actuator, source, tracker, cfg, args.user, args.calibrate,
              Preview(tracker) if args.preview else None, explainer=explainer)
    except CameraError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
