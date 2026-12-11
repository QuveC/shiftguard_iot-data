import argparse
import math
import random
import sys
import time
from datetime import datetime, timedelta

import explain
import settings
from profiles import Profiles
from readiness import label, summarize, verdict
from status import Alarm, StateFilter
from storage import Store
from stream import open_stream, placeholder_frame

FEATURES = {
    0: {"ear_rel_mean": (1.1, 0.08), "perclos": (0.05, 0.04), "longest_closure_s": (0.12, 0.1), "mar_max": (0.12, 0.05), "pitch_delta_max": (0.03, 0.03), "blink_count": (0.6, 0.7)},
    1: {"ear_rel_mean": (0.85, 0.1), "perclos": (0.3, 0.12), "longest_closure_s": (0.75, 0.3), "mar_max": (0.3, 0.15), "pitch_delta_max": (0.02, 0.05), "blink_count": (1.2, 0.9)},
    2: {"ear_rel_mean": (0.55, 0.1), "perclos": (0.65, 0.15), "longest_closure_s": (1.8, 0.6), "mar_max": (0.1, 0.05), "pitch_delta_max": (0.16, 0.08), "blink_count": (0.8, 0.8)},
}
MICROSLEEPS = ((0.67, 6), (0.775, 7), (0.875, 8), (0.95, 7))
NIGHT_PEAK = 3.0
MODEL_VERSION = "simulation"


def sample_features(state, rng, yawning=False):
    values = {name: rng.gauss(mean, std) for name, (mean, std) in FEATURES[state].items()}
    values["ear_rel_mean"] = max(0.2, values["ear_rel_mean"])
    values["perclos"] = min(1.0, max(0.0, values["perclos"]))
    values["longest_closure_s"] = min(3.0, max(0.0, values["longest_closure_s"]))
    values["mar_max"] = rng.uniform(0.65, 0.95) if yawning else max(0.02, values["mar_max"])
    values["blink_count"] = max(0, round(values["blink_count"]))
    values["yawn"] = int(yawning)
    values["face_ratio"] = min(1.0, rng.gauss(0.99, 0.01))
    return {name: round(value, 3) if isinstance(value, float) else value for name, value in values.items()}


def sample_proba(state, rng):
    logits = [rng.gauss(0.0, 0.5) for _ in range(3)]
    logits[state] += rng.uniform(1.5, 3.0)
    exps = [math.exp(value) for value in logits]
    return [value / sum(exps) for value in exps]


def proba_columns(proba):
    return {"p_safe": round(proba[0], 3), "p_lelah": round(proba[1], 3), "p_bahaya": round(proba[2], 3)}


def scenario_condition(second, total, rng):
    if any(start * total <= second < start * total + length for start, length in MICROSLEEPS):
        return 2
    fraction = second / total
    if fraction < 0.3:
        return int(rng.random() < 0.03)
    if fraction < 0.6:
        return int(rng.random() < 0.1 + 0.6 * (fraction - 0.3) / 0.3)
    return int(rng.random() < 0.75)


def scenario_environment(fraction, rng):
    return {
        "temp": round(26.0 + 2.5 * fraction + rng.gauss(0, 0.15), 1),
        "hum": round(60.0 + rng.gauss(0, 1.0), 1),
        "ldr": int(2400 + 650 * fraction + rng.gauss(0, 30)),
    }


def show(hub, now, state, lines):
    if hub is not None and hub.due(now):
        hub.publish(placeholder_frame(now, settings_bgr(state), "SIMULATION MODE", lines), now)


def settings_bgr(state):
    value = settings.COLORS.get(state, "#6B7280").lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def wait(seconds, hub=None, state=0, lines=(), pause=time.sleep):
    if hub is None:
        pause(seconds)
        return
    end = time.monotonic() + seconds
    while True:
        now = time.monotonic()
        show(hub, now, state, lines)
        if now >= end:
            return
        pause(min(end - now, 1.0 / 12))


def engine_state(store, mode, user, session_id, stream_url, detail=None):
    store.set_engine_state(mode, user=user, session_id=session_id, camera=True, serial=False, model_version=MODEL_VERSION,
                           stream_url=stream_url, simulated=True, detail=detail or {})


class Scenario:
    def __init__(self, store, session_id, cfg, minutes, rng, explainer, profiles=None, user=None, hub=None, stream_url=None):
        self.user = user
        self.hub = hub
        self.stream_url = stream_url
        self.stopped = False
        self.state = 0
        self.store = store
        self.session_id = session_id
        self.cfg = cfg
        self.total = int(minutes * 60)
        self.rng = rng
        self.explainer = explainer
        self.profiles = profiles
        self.start = datetime.now()
        self.elapsed = 0
        self.alarm = Alarm(StateFilter(cfg["status"]["vote_length"], cfg["status"]["bahaya_threshold"]), 3.0)
        self.release_at = None
        self.yawn_until = -1
        self.passed_at = None
        self.check = None

    def clock(self, second):
        return (self.start + timedelta(seconds=second)).isoformat(timespec="milliseconds")

    def event(self, second, kind, detail=""):
        self.store.add_event(self.session_id, kind, detail, ts=self.clock(second))

    def handle_commands(self, second):
        for command in self.store.pending_commands():
            if command["type"] == "alarm_off":
                status = self.alarm_off(second)
            elif command["type"] == "readiness":
                status = self.start_check(second, command)
            elif command["type"] == "stop_session":
                self.stopped = True
                status = "selesai"
            elif command["type"] in ("select_user", "calibrate", "start_session", "cancel_calibration"):
                status = "ditolak: the simulator does not use a camera, run engine.py for calibration and real sessions"
            else:
                status = "diabaikan: unknown command type"
            self.store.set_command(command["id"], status)

    def alarm_off(self, second):
        if not self.alarm.active:
            return "diabaikan: the alarm is not active"
        response, _ = self.alarm.release(second)
        self.release_at = None
        self.event(second, "alarm_darurat", f"{response:.1f} seconds after entering DANGER")
        return "selesai"

    def start_check(self, second, command):
        user = command["payload"].get("user")
        profile = (self.profiles.load(user) if self.profiles and user else None) or {}
        if self.check is not None:
            return "ditolak: another check is running"
        if not profile.get("simulated"):
            return "ditolak: the simulator can only check simulated users, run the engine for real users"
        self.check = {"id": command["id"], "user": user, "until": second + self.cfg["readiness"]["duration_s"],
                      "states": [], "perclos": [], "blinks": []}
        self.event(second, "cek_kesiapan", f"started for {user} (simulation)")
        return "berjalan"

    def collect_check(self, second, state, features):
        check = self.check
        check["states"].append(state)
        check["perclos"].append(features["perclos"])
        check["blinks"].append(features["blink_count"])
        if second + 1 < check["until"]:
            return
        self.check = None
        result = summarize(check["states"], check["perclos"], check["blinks"], 0, self.cfg["readiness"])
        self.store.add_readiness(check["user"], result, ts=self.clock(second))
        self.store.set_command(check["id"], "selesai")
        self.event(second, "cek_kesiapan", f"{check['user']}: {label(result['verdict'])} (SAFE {result['safe_pct']:.0f}%)")

    def step(self, second):
        condition = scenario_condition(second, self.total, self.rng)
        if condition != 2 and second >= self.total * 0.3 and second > self.yawn_until and self.rng.random() < 1 / 90:
            self.yawn_until = second + 3
        yawning = condition != 2 and second < self.yawn_until
        proba = sample_proba(condition, self.rng)
        features = sample_features(condition, self.rng, yawning)
        pred, state, entered = self.alarm.decide(second, proba, features.get("longest_closure_s"))
        reason = self.explainer.reason(features, state, True, self.alarm.held)
        if entered:
            self.event(second, "masuk_bahaya", f"DANGER probability {proba[2]:.0%} · {reason}")
        if self.alarm.active and condition != 2 and self.release_at is None:
            self.release_at = second + 3.0 + self.rng.uniform(0.0, 2.0)
        if self.alarm.active and self.release_at is not None and second >= self.release_at:
            response, state = self.alarm.release(second)
            self.release_at = None
            self.passed_at = second
            self.event(second, "uji_lulus", f"{response:.1f}")
            reason = self.explainer.reason(features, state, True, False)
        window = {
            "ts": self.clock(second),
            **features,
            **scenario_environment(second / self.total, self.rng),
            **proba_columns(proba),
            "pred": pred,
            "state": state,
            "reason": reason,
        }
        self.store.add_window(self.session_id, window)
        self.store.beat(self.session_id, camera=True, serial=False)
        self.state = state
        if self.check is not None:
            self.collect_check(second, state, features)
        engine_state(self.store, "CEK_KESIAPAN" if self.check is not None else "SESI", self.user, self.session_id, self.stream_url, {
            "state": state, "alarm": self.alarm.active, "source": "simulator:skenario", "ack": self.ack_status(second),
            "grace": self.alarm.in_grace(second),
            "check": None if self.check is None else {"user": self.check["user"], "remaining_s": self.check["until"] - second - 1,
                                                      "duration_s": self.cfg["readiness"]["duration_s"]},
        })

    def ack_status(self, second):
        if self.alarm.active:
            held = 0.0 if self.release_at is None else max(0.0, min(3.0, 3.0 - (self.release_at - second)))
            return {"active": True, "held_s": held, "hold_s": 3.0, "progress": held / 3.0, "reason": None, "resets": 0, "passed": False}
        if self.passed_at is not None and second - self.passed_at < 3:
            return {"active": False, "passed": True, "held_s": 3.0, "hold_s": 3.0, "progress": 1.0, "reason": None}
        return None

    def run(self, speed):
        for second in range(self.total):
            self.handle_commands(second)
            if self.stopped:
                print("Simulation session stopped from the dashboard.")
                return
            self.step(second)
            self.elapsed = second + 1
            lines = [f"Simulated state: {settings.STATES[self.state]}", f"Minute {second / 60:.1f} of {self.total / 60:.0f}"]
            wait(1.0 / speed, self.hub, self.state, lines)


def run_scenario(store, cfg, user, minutes, speed, seed, explainer, profiles=None, hub=None, stream_url=None):
    store.expire_commands()
    session_id = store.start_session(user, "simulator:skenario", MODEL_VERSION, mode="skenario", step_s=1.0)
    store.add_event(session_id, "mulai_sesi", "simulation scenario")
    print(f"SIMULATION MODE scenario: session {session_id}, {minutes} minutes, speed {speed}x. Ctrl+C to stop.")
    scenario = Scenario(store, session_id, cfg, minutes, random.Random(seed), explainer, profiles, user, hub, stream_url)
    try:
        scenario.run(speed)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        end = scenario.clock(scenario.elapsed)
        store.add_event(session_id, "selesai_sesi", "", ts=end)
        store.end_session(session_id, end)
        store.set_engine_state("MATI", user=user, simulated=True, model_version=MODEL_VERSION)
    return session_id


def hour_factor(hour):
    distance = min(abs(hour - NIGHT_PEAK), 24 - abs(hour - NIGHT_PEAK))
    return 1 + 3 * math.exp(-(distance ** 2) / (2 * 1.5 ** 2))


def duration_factor(minutes):
    return 1 + max(0.0, (minutes - 75) / 35)


def session_environment(start, lamp, rng):
    night = start.hour >= 19 or start.hour < 6
    if night:
        return {"temp": rng.uniform(24.5, 27.5), "hum": rng.uniform(65, 80), "ldr": rng.uniform(2550, 2850) if lamp else rng.uniform(2950, 3250)}
    return {"temp": rng.uniform(28.5, 33.0), "hum": rng.uniform(55, 70), "ldr": rng.uniform(2150, 2450) if lamp else rng.uniform(2450, 2750)}


def history_session(store, user, start, minutes, rng, step_s, explainer):
    session_id = store.start_session(user, "simulator:riwayat", MODEL_VERSION, mode="riwayat", step_s=step_s, started_at=start.isoformat(timespec="seconds"))
    base = session_environment(start, rng.random() < 0.5, rng)
    store.add_event(session_id, "mulai_sesi", "simulation history", ts=start.isoformat(timespec="seconds"))
    rows, state, bahaya_left, entered = [], 0, 0, None
    for i in range(int(minutes * 60 / step_s)):
        moment = start + timedelta(seconds=i * step_s)
        elapsed = i * step_s / 60
        env = {
            "temp": round(base["temp"] + rng.gauss(0, 0.2), 1),
            "hum": round(base["hum"] + rng.gauss(0, 1.0), 1),
            "ldr": int(base["ldr"] + rng.gauss(0, 40)),
        }
        risk = hour_factor(moment.hour + moment.minute / 60) * duration_factor(elapsed)
        risk *= (1.3 if env["ldr"] >= 2900 else 1.0) * (1.2 if env["temp"] >= 29 else 1.0)
        if bahaya_left:
            bahaya_left -= 1
            state = 2 if bahaya_left else 1
            if not bahaya_left:
                response = (moment - entered).total_seconds() + rng.uniform(1.0, 4.0)
                store.add_event(session_id, "uji_lulus", f"{response:.1f}", ts=moment.isoformat(timespec="seconds"))
        elif rng.random() < 0.00045 * risk * step_s / 5:
            state, bahaya_left, entered = 2, rng.randint(1, 3), moment
        else:
            share = min(0.85, 0.04 * risk)
            enter = min(1.0, share * 0.2 / (1 - share))
            state = (1 if rng.random() < 0.8 else 0) if state == 1 else int(rng.random() < enter)
        proba = sample_proba(state, rng)
        features = sample_features(state, rng, yawning=state == 1 and rng.random() < 0.05)
        reason = explainer.reason(features, state)
        if entered == moment:
            store.add_event(session_id, "masuk_bahaya", f"DANGER probability {proba[2]:.0%} · {reason}", ts=moment.isoformat(timespec="seconds"))
        rows.append({
            "ts": moment.isoformat(timespec="seconds"),
            **features,
            **env,
            **proba_columns(proba),
            "pred": state,
            "state": state,
            "reason": reason,
        })
    end = start + timedelta(minutes=minutes)
    store.add_windows(session_id, rows)
    store.add_event(session_id, "selesai_sesi", "", ts=end.isoformat(timespec="seconds"))
    store.end_session(session_id, end.isoformat(timespec="seconds"))


def history_readiness(store, cfg, user, moment, rng):
    tired = rng.random()
    lelah = min(90.0, max(0.0, rng.gauss(3 + 35 * tired ** 2, 3)))
    bahaya = 3.3 if tired > 0.85 else 0.0
    safe = 100.0 - lelah - bahaya
    result = {
        "safe_pct": round(safe, 1),
        "lelah_pct": round(lelah, 1),
        "bahaya_pct": bahaya,
        "perclos": round(max(0.0, 5 + 0.4 * lelah + rng.gauss(0, 2)), 1),
        "blink_rate": round(max(0.0, rng.gauss(15 + 0.1 * lelah, 2)), 1),
    }
    result["verdict"] = verdict(safe, lelah, bahaya, cfg["readiness"])
    store.add_readiness(user, result, ts=moment.isoformat(timespec="seconds"))


def run_history(store, profiles, cfg, user, days, seed, explainer, step_s=5.0):
    profile = profiles.load(user)
    if profile is not None and not profile.get("simulated"):
        raise SystemExit(f"{user} is a real user. Use another name for simulation data so the real history is not mixed in.")
    rng = random.Random(seed)
    removed = store.delete_sessions(user, mode="riwayat")
    store.delete_readiness(user)
    if profile is None:
        profiles.create(user, simulated=True)
        profiles.set_baseline(user, 0.21, 0.40)
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    hours = [7, 9, 13, 16, 19, 20, 21, 22, 23, 0, 1, 2]
    count = 0
    for day in range(days, 0, -1):
        date = today - timedelta(days=day)
        starts = sorted(date + timedelta(hours=rng.choice(hours), minutes=rng.randrange(60)) for _ in range(rng.choice([1, 1, 2])))
        history_readiness(store, cfg, user, starts[0] - timedelta(minutes=10), rng)
        for start in starts:
            history_session(store, user, start, rng.randint(25, 200), rng, step_s, explainer)
            count += 1
    print(f"SIMULATION MODE history: {count} sessions for {user} over {days} days ({removed} old history sessions replaced).")
    return count


def replay_source():
    path = settings.dataset()
    if path is None:
        raise SystemExit("Dataset not found: data/dataset_v2.csv or data/dataset_v1.csv.")
    return path


def run_replay(store, cfg, predictor, path, user, speed, explainer, pause=time.sleep, hub=None, stream_url=None):
    import pandas as pd

    from features import add_session_calibration, needs_calibration

    step_s = 3.0
    frame = pd.read_csv(path)
    if needs_calibration(predictor.features):
        try:
            frame, _ = add_session_calibration(frame)
        except (KeyError, ValueError) as error:
            raise SystemExit(f"The model needs start-of-session calibration, but {path.name} cannot be calibrated: {error}")
    rows = frame.to_dict("records")
    session_id = store.start_session(user, f"replay:{path.name}", predictor.version, mode="replay", step_s=step_s)
    store.add_event(session_id, "mulai_sesi", f"replay {len(rows)} windows from {path.name}")
    print(f"SIMULATION MODE replay: {len(rows)} windows from {path.name} with model {predictor.version}, speed {speed}x.")
    state_filter = StateFilter(cfg["status"]["vote_length"], cfg["status"]["bahaya_threshold"])
    start = datetime.now()
    try:
        for i, row in enumerate(rows):
            proba = predictor.proba(row)
            previous = state_filter.state
            pred, state = state_filter.update(proba)
            ts = (start + timedelta(seconds=i * step_s)).isoformat(timespec="milliseconds")
            reason = explainer.reason(row, state)
            if state == 2 and previous != 2:
                store.add_event(session_id, "masuk_bahaya", f"DANGER probability {proba[2]:.0%} · {reason}", ts=ts)
            store.add_window(session_id, {
                "ts": ts,
                **{key: row.get(key) for key in ("ear_rel_mean", "perclos", "longest_closure_s", "mar_max", "pitch_delta_max",
                                                 "blink_count", "yawn", "face_ratio", "temp", "hum", "ldr")},
                **proba_columns(proba),
                "pred": pred,
                "state": state,
                "reason": reason,
            })
            store.beat(session_id, camera=True, serial=False)
            engine_state(store, "SESI", user, session_id, stream_url, {"state": state, "source": f"replay:{path.name}"})
            if any(command["type"] == "stop_session" for command in store.pending_commands()):
                for command in store.pending_commands():
                    store.set_command(command["id"], "selesai" if command["type"] == "stop_session" else "diabaikan: replay mode")
                print("Replay stopped from the dashboard.")
                break
            wait(step_s / speed, hub, state, [f"Replay {path.name}", f"Window {i + 1} of {len(rows)}"], pause)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        store.add_event(session_id, "selesai_sesi", "")
        store.end_session(session_id)
        store.set_engine_state("MATI", user=user, simulated=True, model_version=MODEL_VERSION)
    return session_id


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ShiftGuard simulator: writes data to the database without hardware.")
    parser.add_argument("--mode", choices=["skenario", "riwayat", "replay"], required=True)
    parser.add_argument("--user", default="Demo")
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-stream", action="store_true", help="do not send placeholder frames to the dashboard")
    parser.add_argument("--config", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = settings.load(args.config)
    predictor = None
    if args.mode == "replay":
        from features import MODEL_INPUTS
        from predictor import ModelError, load

        try:
            predictor = load(settings.resolve(cfg["model"]["path"]), MODEL_INPUTS)
        except ModelError as error:
            sys.exit(f"Replay mode needs a model: {error}")
    store = Store(settings.resolve(cfg["storage"]["database"]))
    profiles = Profiles(settings.resolve(cfg["storage"]["profiles"]))
    explainer, _ = explain.from_config(cfg, settings)
    hub, server = open_stream(cfg, args.mode != "riwayat" and not args.no_stream)
    url = server.url if server else None
    if url:
        print(f"SIMULATION MODE placeholder frames for the dashboard: {url}")
    try:
        if args.mode == "replay":
            run_replay(store, cfg, predictor, replay_source(), args.user, args.speed, explainer, hub=hub, stream_url=url)
        elif args.mode == "riwayat":
            run_history(store, profiles, cfg, args.user, args.days, args.seed if args.seed is not None else 7, explainer)
        else:
            if not profiles.exists(args.user):
                profiles.create(args.user, simulated=True)
                profiles.set_baseline(args.user, 0.21, 0.40)
            run_scenario(store, cfg, args.user, args.minutes, args.speed, args.seed, explainer, profiles, hub, url)
    finally:
        if server is not None:
            server.close()
        store.close()


if __name__ == "__main__":
    main()
