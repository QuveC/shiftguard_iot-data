import argparse
import signal
import sys
import threading
import time
import traceback

import cv2
import numpy as np

import explain
import settings
from awareness import INSTRUCTION as ACK_INSTRUCTION
from awareness import GazeTest, rules_from
from calibration import INSTRUCTION, CalibrationRun
from common import FaceTracker, SerialLink, VideoSource, require_model
from features import (CALIB_BASE, CALIB_WINDOWS, MIN_FACE_RATIO, MODEL_INPUTS, WINDOW_S, SessionCalibration, SlidingWindow,
                      calibrate_row, needs_calibration, with_env)
from overlay import compose, face_box
from predictor import ModelError, load
from profiles import CONSENT, Profiles, valid_name
from readiness import label as verdict_label
from readiness import summarize
from status import Alarm, StateFilter
from storage import Store
from storage import now as stamp
from stream import open_stream, placeholder_frame

WINDOW_KEYS = (
    "ear_rel_mean", "perclos", "longest_closure_s", "mar_max", "pitch_delta_max",
    "blink_count", "yawn", "face_ratio", "temp", "hum", "ldr",
)
SIAGA, KALIBRASI, SESI, CEK_KESIAPAN, MATI = "SIAGA", "KALIBRASI", "SESI", "CEK_KESIAPAN", "MATI"
MODE_COLORS = {SIAGA: "#6B7280", KALIBRASI: "#38BDF8", CEK_KESIAPAN: "#A78BFA"}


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
        print(f"WARNING: Serial disconnected ({error}). The engine continues without actuators.")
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


def new_check(predictor, profiles, cfg, user, command_id, now):
    profile = (profiles.load(user) if profiles and user else None) or {}
    if not profile.get("baseline"):
        return None, f"ditolak: profile {user} has no baseline yet, calibrate first while fresh"
    if needs_calibration(predictor.features) and not profile["baseline"].get("dkal"):
        return None, f"ditolak: profile {user} has no 30-second calibration yet, calibrate first on the Calibration page while fresh"
    return ReadinessCheck(predictor, profile["baseline"], cfg, user, command_id, now), "berjalan"


def finish_readiness(store, check, event):
    result = check.result()
    if result is None:
        store.set_command(check.command_id, "gagal: face not visible enough during the check, try again while looking at the camera")
        event("cek_kesiapan", f"{check.user}: failed, face not visible enough")
        return None
    store.add_readiness(check.user, result)
    store.set_command(check.command_id, "selesai")
    event("cek_kesiapan", f"{check.user}: {verdict_label(result['verdict'])} ({settings.STATES[0]} {result['safe_pct']:.0f}%)")
    print(f"Cek kesiapan {check.user}: {result['verdict']}.")
    return result


STALL_S = 3.0
READ_JOIN_S = 5.0
ERROR_REPEAT_S = 10.0


class Engine:
    def __init__(self, predictor, store, actuator, cfg, session_id, baseline, explainer=None, profiles=None, user=None,
                 fresh=False, dkal=None):
        status = cfg["status"]
        self.ack_rules = rules_from(cfg.get("awareness"))
        self.predictor = predictor
        self.store = store
        self.actuator = actuator
        self.cfg = cfg
        self.session_id = session_id
        self.explainer = explainer or explain.Explainer({})
        self.profiles = profiles
        self.window = SlidingWindow(baseline["ear"], baseline["pitch"], status["step_s"])
        self.alarm = Alarm(StateFilter(status["vote_length"], status["bahaya_threshold"]), WINDOW_S,
                           self.ack_rules["grace_s"], self.ack_rules["blink_s"])
        self.ack = GazeTest(baseline["ear"], baseline["pitch"], self.ack_rules)
        self.passed_at = None
        self.response = None
        self.face_lost_s = status["face_lost_s"]
        self.state = 0
        self.last = None
        self.last_face = None
        self.face_lost = False
        self.check = None
        self.calibration = SessionCalibration() if needs_calibration(predictor.features) else None
        if self.calibration is not None and dkal:
            self.calibration.baseline = {name: float(dkal[name]) for name in CALIB_BASE}
        self.user = user
        self.save_dkal = profiles is not None and user is not None and (fresh or not baseline.get("dkal"))

    @property
    def calibrating(self):
        return self.calibration is not None and not self.calibration.done

    def event(self, kind, detail=""):
        self.store.add_event(self.session_id, kind, detail)

    def frame(self, now, metrics, env):
        self.track_face(now, metrics)
        if not self.alarm.active:
            self.ack.measure(metrics)
        elif self.ack.update(now, metrics):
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
            self.event("wajah_hilang", f"face not visible for {now - self.last_face:.0f} seconds")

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
            pred, state, entered = self.alarm.decide(now, proba, features.get("longest_closure_s"))
            self.set_state(state)
        reason = self.explainer.reason(row, self.state, predicted, self.alarm.held)
        if entered:
            self.ack.reset()
            self.passed_at = None
            self.event("masuk_bahaya", f"{settings.STATES[2]} probability {proba[2]:.0%} · {reason}")
            print(f"DANGER: {reason}. {ACK_INSTRUCTION}.")
        return self.save_window(row, proba, pred, reason)

    def calibrate_window(self, now, features, row):
        if self.calibration.add(now, features):
            self.finish_calibration()
            return self.save_window(row, None, None, "Session start calibration done")
        return self.save_window(row, None, None, f"Session start calibration ({len(self.calibration.rows)}/{CALIB_WINDOWS} windows), not predicting yet")

    def finish_calibration(self):
        baseline = self.calibration.baseline
        self.event("kalibrasi_sesi", f"{CALIB_WINDOWS} windows, average EAR {baseline['ear_mean']:.3f}, PERCLOS {baseline['perclos']:.0%}")
        print("Start-of-session calibration complete. Model predictions begin.")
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
            self.passed_at, self.response = now, response
            self.event(kind, f"{response:.1f}")
            print(f"Passed the awareness test in {response:.1f} seconds. Alarm turned off, grace period {self.ack_rules['grace_s']:.0f} seconds.")
        else:
            self.event(kind, f"{response:.1f} seconds after entering {settings.STATES[2]}")
            print("Alarm turned off via the emergency button on the dashboard.")

    def ack_status(self, now):
        if self.alarm.active:
            return {"active": True, **self.ack.status()}
        if self.passed_at is not None and now - self.passed_at < self.ack_rules["passed_show_s"]:
            hold = self.ack_rules["hold_s"]
            return {"active": False, "passed": True, "held_s": hold, "hold_s": hold, "progress": 1.0, "reason": None,
                    "response_s": round(self.response, 1)}
        return None

    def alarm_off(self, now, command):
        if command["payload"].get("session_id") not in (None, self.session_id):
            return "kedaluwarsa"
        if not self.alarm.active:
            return "diabaikan: the alarm is not active"
        self.release(now, "alarm_darurat")
        return "selesai"

    def start_check(self, now, command):
        user = command["payload"].get("user")
        if self.check is not None:
            return "ditolak: another check is running"
        check, status = new_check(self.predictor, self.profiles, self.cfg, user, command["id"], now)
        if check is None:
            return status
        self.check = check
        self.event("cek_kesiapan", f"started for {user}")
        print(f"Readiness check for {user} started, {self.cfg['readiness']['duration_s']} seconds. Look at the camera calmly.")
        return status

    def finish_check(self):
        check, self.check = self.check, None
        finish_readiness(self.store, check, self.event)

    def abort_check(self, reason):
        if self.check is not None:
            self.store.set_command(self.check.command_id, f"gagal: {reason}")
            self.check = None


class Service:
    def __init__(self, predictor, store, profiles, actuator, cfg, explainer=None, source="", stream_url=None, debug_ack=False):
        self.predictor = predictor
        self.store = store
        self.profiles = profiles
        self.actuator = actuator
        self.cfg = cfg
        self.explainer = explainer
        self.source = source
        self.stream_url = stream_url
        self.debug_ack = debug_ack
        self.ack_written = None
        self.ack_key = None
        self.user = None
        self.engine = None
        self.calibration = None
        self.calibration_command = None
        self.last_calibration = None
        self.check = None
        self.camera_ok = True
        self.reconnecting = False
        self.errors = {}
        self.auto_session = False
        self.fresh_dkal = None
        self.sessions = []
        self.printed = None
        self.started = stamp()
        self.stopping = False

    @property
    def mode(self):
        if self.calibration is not None:
            return KALIBRASI
        if self.check is not None or (self.engine is not None and self.engine.check is not None):
            return CEK_KESIAPAN
        return SESI if self.engine is not None else SIAGA

    @property
    def last_session(self):
        return self.sessions[-1] if self.sessions else None

    @property
    def step_s(self):
        return self.cfg["status"]["step_s"]

    def event(self, kind, detail=""):
        if self.engine is not None:
            self.engine.event(kind, detail)

    def detail(self, now):
        engine = self.engine
        check = self.check or (engine.check if engine else None)
        return {
            "started_at": self.started,
            "source": self.source,
            "calibration": None if self.calibration is None else self.calibration.status(),
            "last_calibration": self.last_calibration,
            "check": None if check is None else {
                "user": check.user, "remaining_s": round(check.remaining(now), 1), "duration_s": check.rules["duration_s"],
            },
            "session_calibration": {"rows": len(engine.calibration.rows), "needed": CALIB_WINDOWS} if engine and engine.calibrating else None,
            "state": None if engine is None else engine.state,
            "alarm": bool(engine and engine.alarm.active),
            "ack": None if engine is None else engine.ack_status(now),
            "grace": bool(engine and engine.alarm.in_grace(now)),
            "reconnecting": self.reconnecting,
        }

    def write_state(self, now, mode=None):
        session_id = None if self.engine is None else self.engine.session_id
        self.store.set_engine_state(
            mode or self.mode, user=self.user, session_id=session_id, camera=self.camera_ok, serial=self.actuator.connected,
            model_version=self.predictor.version, stream_url=self.stream_url, simulated=False, detail=self.detail(now),
        )
        if session_id is not None:
            self.store.beat(session_id, self.camera_ok, self.actuator.connected)

    def beat(self, now):
        self.handle_commands(now)
        self.write_state(now)

    def handle_commands(self, now):
        handlers = {
            "select_user": self.select_user, "calibrate": self.start_calibration, "cancel_calibration": self.cancel_calibration,
            "start_session": self.start_session_command, "stop_session": self.stop_session_command,
            "readiness": self.readiness, "alarm_off": self.alarm_off, "shutdown": self.shutdown_command,
        }
        for command in self.store.pending_commands():
            handler = handlers.get(command["type"])
            try:
                status = handler(now, command) if handler else "diabaikan: unknown command type"
            except Exception as error:
                self.report_error(f"command {command['type']}", error)
                status = f"gagal: {type(error).__name__}: {error}"
            self.store.set_command(command["id"], status)

    def report_error(self, where, error):
        key = (where, type(error).__name__, str(error))
        moment = time.monotonic()
        last = self.errors.get(key)
        self.errors[key] = moment
        if last is not None and moment - last < ERROR_REPEAT_S:
            return
        print(f"ERROR while {where}: {type(error).__name__}: {error}. Monitoring continues with the next frame.")
        if last is None:
            traceback.print_exception(error)
        try:
            self.event("galat", f"{where}: {type(error).__name__}: {error}")
        except Exception as failure:
            print(f"The error also could not be recorded to the database: {failure}")

    def camera_lost(self, now, stalled):
        self.camera_ok, self.reconnecting = False, True
        self.event("kamera_putus", f"no new frame for {stalled:.0f} seconds, reconnecting the camera")
        print(f"No new frame from the camera for {stalled:.0f} seconds. Reconnecting the camera... (session keeps running)")
        self.write_state(now)

    def camera_back(self, now):
        self.camera_ok, self.reconnecting = True, False
        self.event("kamera_tersambung")
        print("Camera reconnected. Monitoring continues in the same session.")
        self.write_state(now)

    def busy(self):
        if self.calibration is not None:
            return "ditolak: a calibration is running"
        if self.engine is not None:
            return "ditolak: a session is running, stop the session first"
        if self.check is not None:
            return "ditolak: a readiness check is running"
        return None

    def real_user(self, user, consent=False):
        if not valid_name(user or ""):
            return None, "ditolak: invalid user name"
        profile = self.profiles.load(user)
        if profile is None:
            if not consent:
                return None, f"ditolak: user {user} does not exist, create it first with data consent"
            profile = self.profiles.create(user)
        if profile.get("simulated"):
            return None, f"ditolak: {user} is a simulated-data user"
        return profile, None

    def select_user(self, now, command):
        payload = command["payload"]
        busy = self.busy()
        if busy:
            return busy
        profile, error = self.real_user(payload.get("user"), payload.get("setuju", False))
        if error:
            return error
        self.user = payload["user"]
        return "selesai"

    def start_calibration(self, now, command):
        busy = self.busy()
        if busy:
            return busy
        user = command["payload"].get("user") or self.user
        profile, error = self.real_user(user, command["payload"].get("setuju", False))
        if error:
            return error
        self.begin_calibration(user, command["id"])
        return "berjalan"

    def begin_calibration(self, user, command_id=None):
        self.user = user
        self.calibration = CalibrationRun(self.cfg.get("calibration"), needs_calibration(self.predictor.features), self.step_s,
                                          self.cfg["environment"]["ldr_bins"][-1])
        self.calibration_command = command_id
        self.printed = None
        print(f"Calibration for {user} started. {INSTRUCTION}.")

    def cancel_calibration(self, now, command):
        if self.calibration is None:
            return "diabaikan: no calibration is running"
        if self.calibration_command is not None:
            self.store.set_command(self.calibration_command, "dibatalkan")
        self.calibration = None
        self.auto_session = False
        self.last_calibration = {"ok": False, "user": self.user, "reason": "cancelled from the dashboard", "ts": stamp()}
        print("Calibration cancelled from the dashboard.")
        return "selesai"

    def finish_calibration(self, now):
        run, self.calibration = self.calibration, None
        if run.done:
            result = run.result
            self.profiles.set_baseline(self.user, result["ear"], result["pitch"])
            if result["dkal"]:
                self.profiles.set_dkal(self.user, result["dkal"])
                self.fresh_dkal = (self.user, result["dkal"], now)
            self.last_calibration = {"ok": True, "user": self.user, "ear": result["ear"], "pitch": result["pitch"], "ts": stamp()}
            if self.calibration_command is not None:
                self.store.set_command(self.calibration_command, "selesai")
            print(f"Calibration complete: EAR {result['ear']:.3f}, pitch {result['pitch']:.3f}. Saved to profile {self.user}.")
            if self.auto_session:
                self.auto_session = False
                self.start_session(now, self.user)
            return
        self.last_calibration = {"ok": False, "user": self.user, "reason": run.reason, "ts": stamp()}
        if self.calibration_command is not None:
            self.store.set_command(self.calibration_command, f"gagal: {run.reason}")
        self.auto_session = False
        print(f"Calibration failed after {run.rules['max_attempts']} attempts: {run.reason}. Retry from the Calibration page on the dashboard.")

    def start_session_command(self, now, command):
        busy = self.busy()
        if busy:
            return busy
        user = command["payload"].get("user") or self.user
        profile, error = self.real_user(user)
        if error:
            return error
        if not profile.get("baseline"):
            return f"ditolak: profile {user} is not calibrated, open the Calibration page first"
        self.start_session(now, user)
        return "selesai"

    def start_session(self, now, user):
        baseline = self.profiles.load(user)["baseline"]
        session_id = self.store.start_session(user, self.source, self.predictor.version, "live", self.step_s)
        self.actuator.on_lost = lambda detail: self.store.add_event(session_id, "serial_putus", detail)
        self.store.add_event(session_id, "mulai_sesi", f"baseline EAR {baseline['ear']:.3f}, pitch {baseline['pitch']:.3f}")
        if not self.actuator.connected:
            self.store.add_event(session_id, "serial_putus", "Serial not available at start, actuators are not controlled")
        dkal = None
        if self.fresh_dkal and self.fresh_dkal[0] == user and now - self.fresh_dkal[2] <= self.cfg.get("calibration", {}).get("reuse_s", 120):
            dkal = self.fresh_dkal[1]
        self.fresh_dkal = None
        self.engine = Engine(self.predictor, self.store, self.actuator, self.cfg, session_id, baseline, self.explainer,
                             self.profiles, user, dkal=dkal)
        if dkal is not None:
            self.store.add_event(session_id, "kalibrasi_sesi", "using the 30-second reference from the calibration just done")
        self.user = user
        self.sessions.append(session_id)
        print(f"Session {session_id} started for {user} (model {self.predictor.version}).")
        if self.engine.calibrating:
            print(f"Start-of-session calibration: sit upright and look at the camera with eyes open normally for about {CALIB_WINDOWS * WINDOW_S:.0f} seconds. The model does not predict during calibration.")

    def shutdown_command(self, now, command):
        self.stopping = True
        print("Engine stopped from the dashboard.")
        return "selesai"

    def stop_session_command(self, now, command):
        if self.engine is None:
            return "diabaikan: no session is running"
        self.stop_session()
        return "selesai"

    def stop_session(self, send_zero=True):
        engine, self.engine = self.engine, None
        engine.abort_check("session stopped")
        self.store.add_event(engine.session_id, "selesai_sesi")
        self.store.end_session(engine.session_id)
        self.actuator.on_lost = None
        if send_zero:
            self.actuator.send(0, force=True)
        print(f"Session {engine.session_id} ended. Engine back to STANDBY.")

    def readiness(self, now, command):
        if self.engine is not None:
            return self.engine.start_check(now, command)
        busy = self.busy()
        if busy:
            return busy
        user = command["payload"].get("user")
        check, status = new_check(self.predictor, self.profiles, self.cfg, user, command["id"], now)
        if check is None:
            return status
        self.check = check
        self.user = user
        print(f"Readiness check for {user} started, {self.cfg['readiness']['duration_s']} seconds. Look at the camera calmly.")
        return status

    def alarm_off(self, now, command):
        if self.engine is None:
            return "diabaikan: no session is running"
        return self.engine.alarm_off(now, command)

    def begin(self, user, recalibrate, now):
        profile = self.profiles.load(user) or {}
        self.user = user
        saved = profile.get("baseline")
        if saved and not recalibrate:
            print(f"Using the {user} baseline calibrated at {saved.get('calibrated_at', '-')}. Use --calibrate to repeat while fresh.")
            self.start_session(now, user)
            return
        self.auto_session = True
        self.begin_calibration(user)

    def frame(self, now, metrics, env, box=None, brightness=None):
        if self.engine is not None:
            records = self.engine.frame(now, metrics, env)
            self.write_ack(now)
            return records
        if self.calibration is not None:
            self.calibration.add(now, metrics, box, brightness, env.get("LDR"))
            self.report_calibration()
            if self.calibration.finished:
                self.finish_calibration(now)
        elif self.check is not None and self.check.add(now, metrics, env):
            check, self.check = self.check, None
            finish_readiness(self.store, check, lambda kind, detail="": None)
        return []

    def write_ack(self, now):
        if self.engine is None:
            return
        ack = self.engine.ack_status(now)
        key = None if ack is None else (ack["active"], ack["passed"], ack["reason"])
        due = ack is not None and (self.ack_written is None or now - self.ack_written >= 0.25)
        if key != self.ack_key or due:
            self.write_state(now)
            self.ack_written, self.ack_key = now, key

    def report_calibration(self):
        status = self.calibration.status()
        key = (status["phase"], status["attempt"])
        if key == self.printed:
            return
        self.printed = key
        if status["reason"] and status["phase"] == "persiapan" and status["attempt"] > 1:
            print(f"Kalibrasi diulang ({status['attempt']}/{status['max_attempts']}): {status['reason']}")
        print(f"Kalibrasi: {status['message']}")

    def view(self, now):
        if self.calibration is not None:
            status = self.calibration.status()
            problems = [item["teks"] for item in status["checks"] if item["status"] == "fail"][:2]
            retry = [f"Restarted: {status['reason']}"] if status["reason"] and status["attempt"] > 1 else []
            return {
                "title": "CALIBRATING", "color": MODE_COLORS[KALIBRASI], "note": self.user or "",
                "lines": [status["message"], *problems, *retry][:3], "big": [INSTRUCTION],
                "countdown": status["countdown"], "progress": status["progress"],
            }
        if self.engine is not None:
            return self.session_view(now)
        if self.check is not None:
            remaining = self.check.remaining(now)
            return {
                "title": "READINESS CHECK", "color": MODE_COLORS[CEK_KESIAPAN], "note": self.user or "",
                "lines": [f"{remaining:.0f} seconds left", "Look at the camera calmly"],
                "progress": 1 - remaining / self.check.rules["duration_s"],
            }
        return {"title": "STANDBY", "color": MODE_COLORS[SIAGA], "note": self.user or "",
                "lines": ["Waiting for commands from the dashboard"]}

    def session_view(self, now):
        engine = self.engine
        lines, big = [], None
        if engine.calibrating:
            lines.append(f"Session start calibration {len(engine.calibration.rows)}/{CALIB_WINDOWS} windows")
            big = [INSTRUCTION]
        last = engine.last
        if last is not None and last["p_safe"] is not None:
            lines.append(f"{settings.STATES[0]} {last['p_safe']:.0%}  {settings.STATES[1]} {last['p_lelah']:.0%}  "
                         f"{settings.STATES[2]} {last['p_bahaya']:.0%}")
            lines.append(f"PERCLOS {last['perclos']:.0%}  eyes closed {last['longest_closure_s']:.1f} s")
        elif last is not None and not engine.calibrating:
            lines.append("No face detected")
        if engine.check is not None:
            lines.append(f"Readiness check: {engine.check.remaining(now):.0f} s left")
        progress = None
        ack = engine.ack_status(now)
        if ack is not None and ack["active"]:
            big = ["Open your eyes and look at the camera", "for 3 seconds to turn off the alarm"]
            progress = ack["progress"]
            lines.append(f"Look at the camera: {ack['held_s']:.1f} / {ack['hold_s']:.0f} s")
            if ack["reason"]:
                lines.append(f"Restarted from 0: {ack['reason']}")
        elif ack is not None:
            big = [f"Passed ({ack['response_s']:.1f} s)"]
            progress = 1.0
        if self.debug_ack:
            lines.extend(debug_lines(engine.ack))
        return {"title": settings.STATES[engine.state], "color": settings.COLORS[engine.state], "note": self.user or "",
                "lines": lines, "big": big, "progress": progress}

    def close(self):
        if self.engine is not None:
            self.stop_session(send_zero=False)
        if self.calibration is not None and self.calibration_command is not None:
            self.store.set_command(self.calibration_command, "dibatalkan")
        self.calibration = None
        self.store.set_engine_state(MATI, user=self.user, camera=False, serial=False, model_version=self.predictor.version)


def debug_lines(ack):
    rules = ack.rules
    ear = "-" if ack.ear_rel is None else f"{ack.ear_rel:.2f}"
    pitch = "-" if ack.pitch_rel is None else f"{ack.pitch_rel:+.3f}"
    return [
        f"DEBUG EAR rel {ear} (pass > {rules['open_ratio']:.2f})  pitch rel {pitch} (max +{rules['max_pitch_up']:.2f})",
        f"DEBUG gaze {min(ack.held, rules['hold_s']):.1f} / {rules['hold_s']:.1f} s  resets {ack.resets}",
    ]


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


class View:
    def __init__(self, tracker, hub=None, window=False):
        self.hub = hub
        self.window = window
        self.capture = None
        if hasattr(tracker, "landmarker"):
            self.capture = Capture(tracker.landmarker)
            tracker.landmarker = self.capture

    @property
    def landmarks(self):
        return None if self.capture is None else self.capture.landmarks

    def face_box(self):
        return face_box(self.landmarks)

    def brightness(self, frame):
        if not isinstance(frame, np.ndarray):
            return None
        height, width = frame.shape[:2]
        small = cv2.resize(frame, (160, max(1, round(height * 160 / width))))
        return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())

    def show(self, frame, view, now):
        if not isinstance(frame, np.ndarray):
            return False
        publish = self.hub is not None and self.hub.due(now)
        if not (publish or self.window):
            return False
        image = compose(frame, self.landmarks, view)
        if publish:
            self.hub.publish(image, now)
        if self.window:
            cv2.imshow("ShiftGuard Engine", image)
            return cv2.waitKey(1) & 0xFF == ord("q")
        return False

    def offline(self, now):
        if self.hub is not None and self.hub.due(now):
            self.hub.publish(placeholder_frame(now, (60, 60, 200), "RECONNECTING CAMERA",
                                               ["No new frame from the camera", "Session and alarm keep running"]), now)

    def close(self):
        if self.window:
            cv2.destroyAllWindows()


class CameraFeed:
    def __init__(self, source, wait_s=0.5, retry_s=1.0):
        self.camera = source
        self.source = getattr(source, "source", "")
        self.wait_s = wait_s
        self.retry_s = retry_s
        self.condition = threading.Condition()
        self.frame = None
        self.count = 0
        self.taken = 0
        self.reconnects = 0
        self.restart = threading.Event()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.loop, name="shiftguard-kamera", daemon=True)
        self.thread.start()

    def loop(self):
        while not self.stopping.is_set():
            if self.restart.is_set():
                self.restart.clear()
                self.reopen()
                continue
            try:
                frame = self.camera.read()
            except Exception as error:
                print(f"Gagal membaca kamera ({type(error).__name__}: {error}), mencoba lagi.")
                frame = None
            if frame is None:
                self.stopping.wait(self.retry_s)
                continue
            with self.condition:
                self.frame = frame
                self.count += 1
                self.condition.notify_all()

    def reopen(self):
        self.reconnects += 1
        try:
            if not self.camera.reopen():
                print("Kamera belum bisa dibuka lagi, dicoba terus.")
                self.stopping.wait(self.retry_s)
        except Exception as error:
            print(f"Gagal membuka ulang kamera ({type(error).__name__}: {error}), dicoba terus.")
            self.stopping.wait(self.retry_s)

    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.count != self.taken or self.stopping.is_set(), self.wait_s)
            if self.count == self.taken:
                return None
            self.taken = self.count
            return self.frame

    def reconnect(self):
        self.restart.set()

    def release(self):
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=READ_JOIN_S)
        self.camera.release()


def attempt(service, where, action, *args):
    try:
        return action(*args)
    except Exception as error:
        service.report_error(where, error)
        return None


def process(service, tracker, view, frame, now):
    frame, metrics = tracker.process(frame, now)
    env = service.actuator.poll()
    box = view.face_box() if view is not None else None
    brightness = view.brightness(frame) if view is not None and service.calibration is not None else None
    service.frame(now, metrics, env, box, brightness)
    return view is not None and view.show(frame, service.view(now), now)


def run(service, source, tracker, view=None, clock=time.monotonic, pause=time.sleep, beat_s=1.0, stall_s=None):
    stall_s = stall_s or service.cfg.get("camera", {}).get("stall_s", STALL_S)
    camera_ok, last_beat, last_frame, last_retry = True, None, None, None
    while True:
        frame = attempt(service, "reading the camera", source.read)
        now = clock()
        if frame is not None or last_frame is None:
            last_frame = now
        if last_beat is None or now - last_beat >= beat_s:
            service.camera_ok = camera_ok
            attempt(service, "engine heartbeat", service.beat, now)
            last_beat = now
            if getattr(service, "stopping", False):
                break
        if frame is None:
            stalled = now - last_frame
            if stalled >= stall_s:
                if camera_ok:
                    camera_ok = False
                    attempt(service, "recording camera loss", service.camera_lost, now, stalled)
                if last_retry is None or now - last_retry >= stall_s:
                    last_retry = now
                    if hasattr(source, "reconnect"):
                        attempt(service, "reconnecting the camera", source.reconnect)
            if view is not None:
                attempt(service, "video view", view.offline, now)
            pause(0.02)
            continue
        if not camera_ok:
            camera_ok, last_retry = True, None
            attempt(service, "recording camera reconnect", service.camera_back, now)
        if attempt(service, "processing a frame", process, service, tracker, view, frame, now):
            break


def shutdown(actuator, closers):
    for step in [actuator.close, *closers]:
        try:
            step()
        except Exception as error:
            print(f"Gagal saat menutup: {error}")


def serve(predictor, store, profiles, actuator, source, tracker, cfg, user=None, recalibrate=False, view=None,
          clock=time.monotonic, pause=time.sleep, explainer=None, stream_url=None, debug_ack=False):
    service = None
    closers = [source.release, tracker.close] + ([view.close] if view else []) + [store.close]
    try:
        expired = store.expire_commands()
        if expired:
            print(f"{expired} perintah lama dari dashboard diabaikan karena dibuat sebelum engine berjalan.")
        service = Service(predictor, store, profiles, actuator, cfg, explainer, str(getattr(source, "source", "")), stream_url,
                          debug_ack)
        service.write_state(clock())
        if user:
            service.begin(user, recalibrate, clock())
        else:
            print("Engine SIAGA: kamera aktif, aktuator '0'. Pilih pengguna, kalibrasi, atau mulai sesi dari dashboard.")
        if stream_url:
            print(f"Tampilan kamera untuk dashboard: {stream_url} (hanya bisa dibuka dari laptop ini).")
        print("Ctrl+C untuk berhenti.")
        run(service, source, tracker, view, clock, pause)
    except KeyboardInterrupt:
        print("Dihentikan.")
    finally:
        connected = actuator.connected
        shutdown(actuator, ([service.close] if service else []) + closers)
        print("ESP32 dikirimi '0': LED hijau, relay mati, buzzer diam." if connected else "Serial tidak tersambung, tidak ada perintah ke ESP32.")
    return service.last_session if service else None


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
    parser.add_argument("--user", default=None, help="langsung mulai sesi untuk pengguna ini (tanpa opsi ini engine menunggu perintah dashboard)")
    parser.add_argument("--source", default=None, help="URL stream ESP32-CAM atau indeks webcam (misal 0)")
    parser.add_argument("--port", default=None, help="port Serial ESP32, default dari config.yaml")
    parser.add_argument("--preview", action="store_true", help="tampilkan jendela video OpenCV dengan status dan landmark mata")
    parser.add_argument("--calibrate", action="store_true", help="kalibrasi ulang walaupun baseline tersimpan (bersama --user)")
    parser.add_argument("--setuju", action="store_true", help="setujui penyimpanan data untuk pengguna baru tanpa ditanya")
    parser.add_argument("--no-stream", action="store_true", help="jangan kirim gambar kamera ke dashboard")
    parser.add_argument("--debug-ack", action="store_true", help="tampilkan EAR relatif, pitch relatif, dan detik uji kesadaran di video")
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
    if args.user:
        ensure_profile(profiles, args.user, args.setuju)
    explainer, stats_source = explain.from_config(cfg, settings)
    print(f"Penjelasan peringatan dibandingkan dengan statistik SAFE dari {stats_source}.")
    require_model()
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)
    store = Store(settings.resolve(cfg["storage"]["database"]))
    actuator = Actuator(SerialLink.open(args.port or cfg["serial"]["port"], cfg["serial"]["baud"]))
    server = None
    try:
        actuator.send(0, force=True)
        source = CameraFeed(VideoSource(args.source or cfg["camera"]["url"]))
        tracker = FaceTracker()
        hub, server = open_stream(cfg, not args.no_stream)
    except BaseException:
        shutdown(actuator, ([server.close] if server else []) + [store.close])
        raise
    try:
        serve(predictor, store, profiles, actuator, source, tracker, cfg, args.user, args.calibrate,
              View(tracker, hub, args.preview), explainer=explainer, stream_url=server.url if server else None,
              debug_ack=args.debug_ack)
    finally:
        if server is not None:
            server.close()


if __name__ == "__main__":
    main()
