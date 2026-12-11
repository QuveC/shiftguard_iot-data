import socket
import urllib.request

import numpy as np
import pytest

import stream
from stream import FrameHub, StreamServer, encode, is_loopback, open_stream, placeholder_frame


def local_ip():
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("10.255.255.255", 1))
        return probe.getsockname()[0]
    except OSError:
        return None
    finally:
        probe.close()


@pytest.fixture
def server():
    hub = FrameHub(width=320, quality=70, fps=30)
    running = StreamServer(hub, "127.0.0.1", 0).start()
    yield running
    running.close()


def test_server_refuses_to_bind_outside_loopback():
    for host in ("0.0.0.0", "192.168.4.2", "::"):
        with pytest.raises(ValueError):
            StreamServer(FrameHub(), host, 0)
    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("localhost")
    assert not is_loopback("192.168.1.10") and not is_loopback("0.0.0.0")


def test_request_from_other_address_gets_403():
    sent = []
    handler = object.__new__(type("H", (stream.Handler,), {"hub": FrameHub()}))
    handler.client_address = ("192.168.1.20", 50000)
    handler.path = "/stream"
    handler.send_error = lambda code, message=None: sent.append(code)
    handler.stream = lambda: sent.append("stream")
    handler.do_GET()
    assert sent == [403]


def test_connection_via_lan_address_is_refused(server):
    address = local_ip()
    if address is None or address.startswith("127."):
        pytest.skip("Laptop tidak punya alamat jaringan selain loopback")
    port = server.httpd.server_address[1]
    with pytest.raises(OSError):
        socket.create_connection((address, port), timeout=1).close()


def test_stream_serves_latest_jpeg_to_localhost(server):
    server.hub.publish(placeholder_frame(0.5), now=1.0)
    with urllib.request.urlopen(server.url, timeout=5) as response:
        assert response.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        chunk = response.read(4096)
    assert chunk.startswith(b"--frame") and b"\xff\xd8" in chunk


def test_health_and_unknown_paths(server):
    base = server.url.rsplit("/", 1)[0]
    with urllib.request.urlopen(base + "/health", timeout=5) as response:
        assert b'"ok": true' in response.read()
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(base + "/foto.jpg", timeout=5)
    assert error.value.code == 404


def test_hub_limits_frame_rate_and_resizes():
    hub = FrameHub(width=640, quality=70, fps=10)
    frame = np.zeros((960, 1280, 3), np.uint8)
    assert hub.publish(frame, 0.0) and not hub.publish(frame, 0.05) and hub.publish(frame, 0.11)
    import cv2

    image = cv2.imdecode(np.frombuffer(hub.jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[1] == 640 and image.shape[0] == 480
    assert encode(frame, 320)[:2] == b"\xff\xd8"


def test_stream_can_be_disabled_from_config():
    assert open_stream({"stream": {"show_camera": False}}) == (None, None)
    assert open_stream({"stream": {"show_camera": True}}, enabled=False) == (None, None)


def test_port_in_use_keeps_engine_running(server, capsys):
    port = server.httpd.server_address[1]
    hub, other = open_stream({"stream": {"show_camera": True, "port": port}})
    assert hub is None and other is None
    assert "tidak aktif" in capsys.readouterr().out


def test_placeholder_is_abstract_simulation_image():
    frame = placeholder_frame(1.0, (0, 0, 255), "MODE SIMULASI", ["Status simulasi: BAHAYA"])
    assert frame.shape == (360, 640, 3) and frame.dtype == np.uint8
    assert frame[:44].mean() > 20
