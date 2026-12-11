from common import SerialLink, parse_env_line
from engine import Actuator
from fakes import Port


def test_parse_normal_line():
    env = {}
    parse_env_line("TEMP:27.5,HUM:61.0,LDR:2950", env)
    assert env == {"TEMP": 27.5, "HUM": 61.0, "LDR": 2950.0}


def test_dht_fail_clears_temperature_and_humidity():
    env = {"TEMP": 27.5, "HUM": 61.0, "LDR": 2950.0}
    parse_env_line("DHT_FAIL,LDR:3010", env)
    assert env == {"LDR": 3010.0}


def test_broken_and_unrelated_lines_are_ignored():
    env = {"TEMP": 27.5}
    for line in ("TEMP:abc,HUM:61", "TEMP:27.5,HUM", "OLED_FAIL", ""):
        parse_env_line(line, env)
    assert env == {"TEMP": 27.5}


def test_actuator_sends_only_on_change_and_zero_on_close():
    port = Port()
    actuator = Actuator(SerialLink(port))
    for state in (0, 0, 1, 1, 2, 2, 0):
        actuator.send(state)
    actuator.close()
    assert port.writes == [b"0", b"1", b"2", b"0", b"0"]
    assert port.closed


def test_actuator_without_serial_does_nothing():
    actuator = Actuator(SerialLink())
    actuator.send(2)
    actuator.close()
    assert actuator.poll() == {}
