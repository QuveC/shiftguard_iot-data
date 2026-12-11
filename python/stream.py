import json
import math
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

BOUNDARY = b"frame"
LOOPBACK_NAMES = ("localhost",)


def is_loopback(address):
    address = str(address)
    return address in LOOPBACK_NAMES or address == "::1" or address.startswith("127.") or address.startswith("::ffff:127.")


def encode(frame, width=640, quality=70):
    height, current = frame.shape[:2]
    if current != width:
        frame = cv2.resize(frame, (width, max(1, round(height * width / current))), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("Failed to encode the frame as JPEG")
    return data.tobytes()


class FrameHub:
    def __init__(self, width=640, quality=70, fps=12):
        self.width = width
        self.quality = quality
        self.interval = 1.0 / max(1, fps)
        self.condition = threading.Condition()
        self.jpeg = None
        self.count = 0
        self.last = None

    def due(self, now):
        return self.last is None or now - self.last >= self.interval - 1e-6

    def publish(self, frame, now=None):
        now = time.monotonic() if now is None else now
        if not self.due(now):
            return False
        self.last = now
        data = encode(frame, self.width, self.quality)
        with self.condition:
            self.jpeg = data
            self.count += 1
            self.condition.notify_all()
        return True

    def clear(self):
        with self.condition:
            self.jpeg = None
            self.count += 1
            self.condition.notify_all()

    def wait(self, seen, timeout=1.0):
        with self.condition:
            self.condition.wait_for(lambda: self.count != seen, timeout)
            return self.count, self.jpeg


class Handler(BaseHTTPRequestHandler):
    hub = None
    stopping = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        if not is_loopback(self.client_address[0]):
            self.send_error(HTTPStatus.FORBIDDEN, "Stream is only available on 127.0.0.1")
            return
        path = self.path.split("?", 1)[0]
        if path == "/stream":
            self.stream()
        elif path == "/health":
            body = json.dumps({"ok": True, "ada_gambar": self.hub.jpeg is not None}).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def stream(self):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY.decode()}")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        seen = -1
        try:
            while not self.stopping.is_set():
                seen, jpeg = self.hub.wait(seen)
                if jpeg is None:
                    continue
                self.wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass


class ExclusiveServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class StreamServer:
    def __init__(self, hub, host="127.0.0.1", port=8765):
        if not is_loopback(host):
            raise ValueError(f"The stream server may only run on 127.0.0.1, not {host}")
        self.stopping = threading.Event()
        handler = type("StreamHandler", (Handler,), {"hub": hub, "stopping": self.stopping})
        self.httpd = ExclusiveServer(("127.0.0.1" if host == "localhost" else host, port), handler)
        self.hub = hub
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)

    @property
    def url(self):
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/stream"

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self.stopping.set()
        self.hub.clear()
        self.httpd.shutdown()
        self.httpd.server_close()


def open_stream(cfg, enabled=True):
    rules = cfg.get("stream") or {}
    if not enabled or not rules.get("show_camera", True):
        return None, None
    hub = FrameHub(rules.get("width", 640), rules.get("quality", 70), rules.get("fps", 12))
    try:
        server = StreamServer(hub, rules.get("host", "127.0.0.1"), rules.get("port", 8765)).start()
    except (OSError, ValueError) as error:
        print(f"WARNING: the dashboard camera view is inactive ({error}). The engine keeps running.")
        return None, None
    return hub, server


def placeholder_frame(t, color=(128, 128, 128), title="SIMULATION MODE", lines=(), width=640, height=360):
    frame = np.zeros((height, width, 3), np.uint8)
    rows = np.linspace(0.0, 1.0, height)[:, None]
    frame[:] = (np.stack([28 + 20 * rows, 22 + 14 * rows, 18 + 10 * rows], axis=-1)).astype(np.uint8)
    center = (width // 2, height // 2 + 10)
    for i in range(5):
        radius = int(40 + i * 34 + 10 * math.sin(t * 2.0 + i))
        fade = 1.0 - i / 6
        cv2.circle(frame, center, radius, tuple(int(c * fade) for c in color), 2, cv2.LINE_AA)
    cv2.circle(frame, center, int(26 + 6 * math.sin(t * 3.0)), color, -1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (width, 44), (40, 30, 110), -1)
    cv2.putText(frame, title, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "Not a camera image", (width - 250, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (16, height - 20 - 28 * (len(lines) - 1 - i)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (235, 235, 235), 2, cv2.LINE_AA)
    return frame
