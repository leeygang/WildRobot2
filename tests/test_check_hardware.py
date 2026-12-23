"""Exercise the Pi wiring check without opening physical devices."""

import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from wr2.tools import check_hardware as check


class ReadOnlyBus:
    """Any motion, ID programming or torque write is an unexpected call."""

    def __init__(self, ids):
        self.ids = set(ids)
        self.closed = False

    def read_id(self, sid):
        return sid if sid in self.ids else None

    def read_position(self, sid):
        assert sid in self.ids
        return 500

    def read_voltage_v(self, sid):
        return 11.1

    def read_temperature_c(self, sid):
        return 30

    def read_loaded(self, sid):
        return False

    def close(self):
        self.closed = True


@pytest.fixture
def rig(tmp_path, monkeypatch):
    config = yaml.safe_load(check.servo_setup.TEMPLATE.read_text())
    ids = {
        "left_leg": [10, 11, 12, 13, 14, 15],
        "right_leg": [20, 21, 22, 23, 24, 25],
        "upper_body": [1, 30, 31, 32, 40, 41, 42],
    }
    buses = {}
    for role, board in config["boards"].items():
        board["port"] = f"/dev/{role}"
        buses[board["port"]] = ReadOnlyBus(ids[role])
        for name, sid in zip(board["joints"], ids[role], strict=True):
            config["motors"][name]["id"] = sid
    path = tmp_path / "motors.yml"
    output = tmp_path / "check"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(check, "check_port", lambda port: None)
    monkeypatch.setattr(check.servo_setup, "open_bus", buses.__getitem__)
    monkeypatch.setattr(check, "check_imu", lambda config, output: {"passed": True})
    monkeypatch.setattr(
        sys, "argv", ["check_hardware", "--config", str(path), "--output", str(output)]
    )
    return path, output / "summary.json", buses


def test_checks_all_servos_without_calibration_and_preserves_config(rig):
    path, summary, buses = rig
    original = path.read_bytes()
    assert check.main() == 0
    assert path.read_bytes() == original
    result = json.loads(summary.read_text())
    assert result["passed"] and result["imu"]["passed"]
    boards = result["servos"]["boards"]
    assert sorted(len(b["readings"]) for b in boards.values()) == [6, 6, 7]
    ankle = boards["left_leg"]["readings"][-1]
    assert ankle["joint"] == "left_ankle_roll" and ankle["id"] == 15
    assert ankle["torque_on"] is False
    assert all(b.closed for b in buses.values())


def test_disconnected_board_misplaced_and_extra_ids_are_reported_together(
    rig, monkeypatch
):
    _, summary, buses = rig
    buses["/dev/left_leg"].ids.remove(15)
    buses["/dev/right_leg"].ids.update([15, 111])

    def disconnected(port):
        if port == "/dev/upper_body":
            raise FileNotFoundError("USB board disconnected")

    monkeypatch.setattr(check, "check_port", disconnected)
    assert check.main() == 1
    result = json.loads(summary.read_text())
    assert result["imu"]["passed"] and not result["passed"]
    boards = result["servos"]["boards"]
    assert "Missing ID 15 (left_ankle_roll)" in boards["left_leg"]["errors"]
    assert (
        "Unexpected ID 15 (expected on left_leg for left_ankle_roll)"
        in boards["right_leg"]["errors"]
    )
    assert "Unexpected ID 111 (no configured joint)" in boards["right_leg"]["errors"]
    assert "USB board disconnected" in boards["upper_body"]["errors"]
    assert buses["/dev/left_leg"].closed and buses["/dev/right_leg"].closed


def test_bad_imu_does_not_hide_servo_faults(rig, monkeypatch):
    _, summary, buses = rig
    buses["/dev/left_leg"].read_position = lambda sid: None if sid == 15 else 500
    buses["/dev/right_leg"].read_voltage_v = lambda sid: 9.0

    def missing_spi(config, output):
        raise OSError("SPI unavailable")

    monkeypatch.setattr(check, "check_imu", missing_spi)
    assert check.main() == 1
    result = json.loads(summary.read_text())
    assert result["imu"]["errors"] == ["SPI unavailable"]
    boards = result["servos"]["boards"]
    assert "ID 15" in boards["left_leg"]["errors"][0]
    assert not boards["right_leg"]["passed"] and boards["upper_body"]["passed"]
    assert all(b.closed for b in buses.values())


def test_duplicate_configuration_cannot_pass_or_open_a_bus(rig, monkeypatch):
    path, summary, _ = rig
    config = yaml.safe_load(path.read_text())
    config["motors"]["left_ankle_roll"]["id"] = 14
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        check.servo_setup, "open_bus", lambda _: pytest.fail("Opened bus")
    )
    assert check.main() == 1
    result = json.loads(summary.read_text())
    assert "duplicate" in result["servos"]["errors"][0]
    assert result["imu"]["passed"]


def test_busy_device_fails_before_any_servo_request(tmp_path, monkeypatch):
    port = tmp_path / "port"
    port.touch()
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="123"),
    )
    monkeypatch.setattr(
        check.servo_setup, "open_bus", lambda _: pytest.fail("Opened busy port")
    )
    result = check.check_board(str(port), {15: "left_ankle_roll"}, {})
    assert not result["passed"] and "123" in result["errors"][0]
