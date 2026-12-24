"""Exercise the Pi wiring check without opening physical devices."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from wr2.tools import check_hardware as check
from wr2.tools import pi_os, servo_setup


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
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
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
    monkeypatch.setattr(servo_setup, "open_bus", buses.__getitem__)
    monkeypatch.setattr(check, "check_os", lambda config: {"passed": True})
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
    monkeypatch.setattr(servo_setup, "open_bus", lambda _: pytest.fail("Opened bus"))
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
        servo_setup, "open_bus", lambda _: pytest.fail("Opened busy port")
    )
    result = check.check_board(str(port), {15: "left_ankle_roll"}, {})
    assert not result["passed"] and "123" in result["errors"][0]


@pytest.fixture
def pi(monkeypatch):
    monkeypatch.setattr(pi_os.platform, "system", lambda: "Linux")
    monkeypatch.setattr(pi_os.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(
        pi_os.platform,
        "freedesktop_os_release",
        lambda: {"PRETTY_NAME": "Ubuntu"},
        raising=False,
    )
    monkeypatch.setattr(
        pi_os.shutil, "which", lambda cmd: "/usr/bin/fuser" if cmd == "fuser" else None
    )
    monkeypatch.setattr(
        pi_os,
        "_read",
        lambda path: "performance" if path.endswith("governor") else None,
    )
    monkeypatch.setattr(
        pi_os,
        "_device",
        lambda path, hint, errors: dict(resolved=path, read_write=True),
    )
    provider = SimpleNamespace(
        Serial=object, get_available_providers=lambda: ["CPUExecutionProvider"]
    )
    monkeypatch.setattr(pi_os.importlib, "import_module", lambda name: provider)
    return provider


def test_os_only_uses_configured_interfaces_without_touching_buses(
    rig, pi, monkeypatch
):
    path, summary, _ = rig
    config = yaml.safe_load(path.read_text())
    config["spi"]["int_pin"] = None
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(check, "check_os", pi_os.check_os)
    monkeypatch.setattr(check, "check_servos", lambda *_: pytest.fail("Opened USB"))
    monkeypatch.setattr(check, "check_imu", lambda *_: pytest.fail("Opened SPI"))
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--os-only"])
    assert check.main() == 0
    result = json.loads(summary.read_text())
    assert set(result) == {"os", "passed"} and result["passed"]
    assert result["os"]["cpu_governor"] == "performance"
    assert set(result["os"]["devices"]) == {
        "spi",
        "left_leg",
        "right_leg",
        "upper_body",
    }
    assert "RPi.GPIO" not in result["os"]["packages"]


def test_os_failures_do_not_hide_working_hardware(rig, pi, monkeypatch):
    _, summary, buses = rig
    monkeypatch.setattr(check, "check_os", pi_os.check_os)
    monkeypatch.setattr(pi_os.shutil, "which", lambda _: None)
    pi.get_available_providers = lambda: []
    assert check.main() == 1
    result = json.loads(summary.read_text())
    assert not result["passed"] and not result["os"]["passed"]
    assert result["servos"]["passed"] and result["imu"]["passed"]
    assert all(bus.closed for bus in buses.values())
    errors = " ".join(result["os"]["errors"])
    assert "psmisc" in errors and "CPUExecutionProvider" in errors
    assert "RPi.GPIO" in result["os"]["packages"] and "gpio" in result["os"]["devices"]


def test_device_check_distinguishes_missing_and_denied_access(tmp_path, monkeypatch):
    errors = []
    node = tmp_path / "spi0"
    assert not pi_os._device(str(node), "Enable SPI", errors)["read_write"]
    assert "Enable SPI" in errors[0]
    node.touch()
    monkeypatch.setattr(pi_os.os, "access", lambda path, mode: False)
    assert not pi_os._device(str(node), "Enable SPI", errors)["read_write"]
    assert "read/write" in errors[-1] and "group" in errors[-1]


def test_firmware_throttle_flags_warn_without_failing_os_setup(rig, pi, monkeypatch):
    monkeypatch.setattr(pi_os.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    monkeypatch.setattr(
        pi_os.subprocess, "check_output", lambda *a, **kw: "throttled=0x40001\n"
    )
    report = pi_os.check_os(yaml.safe_load(rig[0].read_text()))
    assert report["passed"] and report["throttled"] == "0x40001"
    assert report["warnings"] == [
        "Active undervoltage",
        "Earlier throttling since boot",
    ]


@pytest.mark.parametrize("os_only", [False, True])
def test_missing_yaml_skips_configured_checks_without_claiming_unassigned_ports(
    tmp_path, os_only
):
    output = tmp_path / "os"
    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "wr2.tools.check_hardware",
            *(["--os-only"] if os_only else []),
            "--output",
            str(output),
        ],
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 1 and "Traceback" not in proc.stderr
    result = json.loads((output / "summary.json").read_text())
    assert not result["passed"] and result["os"]["packages"]["yaml"] is None
    assert "uv sync --locked" in proc.stdout
    assert "PyYAML" in proc.stdout and "Set the USB port" not in proc.stdout
    assert "Set the USB port" not in json.dumps(result)
    assert set(result["os"]["devices"]) == {"spi"}
    if os_only:
        assert "servos" not in result and "imu" not in result
    else:
        assert result["servos"]["skipped"] and result["imu"]["skipped"]


def test_loaded_config_still_reports_a_missing_port(rig, pi):
    path, _, _ = rig
    config = yaml.safe_load(path.read_text())
    config["boards"]["left_leg"]["port"] = None
    report = pi_os.check_os(config)
    assert not report["passed"]
    assert report["errors"] == ["Set the USB port for left_leg in motors.yml"]
