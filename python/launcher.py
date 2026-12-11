import ctypes
import json
import os
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ENGINE = Path(__file__).resolve().parent / "engine.py"
STILL_ACTIVE = 259
QUERY_LIMITED = 0x1000
NOISE = ("W0000", "I0000", "E0000", "INFO:", "WARNING: All log", "WARNING: Logging", "=== Source", "./third_party", "=====")


class LaunchError(RuntimeError):
    pass


def alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(QUERY_LIMITED, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Launcher:
    def __init__(self, folder, python=sys.executable, popen=subprocess.Popen, is_alive=alive):
        self.folder = Path(folder)
        self.pid_file = self.folder / "engine.pid"
        self.log_file = self.folder / "engine.log"
        self.python = python
        self.popen = popen
        self.is_alive = is_alive

    def info(self):
        try:
            return json.loads(self.pid_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def running(self):
        info = self.info()
        return bool(info and self.is_alive(info.get("pid")))

    def command(self, source=None, port=None):
        command = [self.python, "-u", str(ENGINE)]
        if source not in (None, ""):
            command += ["--source", str(source)]
        if port:
            command += ["--port", port]
        return command

    def start(self, source=None, port=None):
        if self.running():
            raise LaunchError("The engine is already running.")
        self.folder.mkdir(parents=True, exist_ok=True)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        with open(self.log_file, "w", encoding="utf-8") as log:
            process = self.popen(self.command(source, port), cwd=str(ENGINE.parents[1]), stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env, creationflags=flags)
        info = {"pid": process.pid, "started": datetime.now().isoformat(timespec="seconds"), "source": source or "esp32"}
        self.pid_file.write_text(json.dumps(info), encoding="utf-8")
        return info

    def kill(self):
        info = self.info()
        if info and self.is_alive(info.get("pid")):
            os.kill(int(info["pid"]), signal.SIGTERM)
        self.clear()

    def clear(self):
        try:
            self.pid_file.unlink()
        except FileNotFoundError:
            pass

    def log_tail(self, lines=12):
        try:
            text = self.log_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        useful = [line for line in text.splitlines() if line.strip() and not line.startswith(NOISE) and "absl" not in line]
        return useful[-lines:]
