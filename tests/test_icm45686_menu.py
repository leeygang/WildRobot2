"""Exercise the interactive menu with three simulated USB buses and an IMU."""

import hashlib
import json
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from wr2.sensing.icm45686 import GRAVITY
from wr2.sensing.imu import quaternion_conjugate_wxyz, rotate_vector_wxyz
from wr2.tools import calibrate_icm45686 as tool
from wr2.tools import servo_setup, servo_zero


class Bus:
    def __init__(self, positions):
        self.pos = positions
        self.enabled = set()
        self.commands = []
        self.closed = False

    def read_id(self, sid):
        return sid if sid in self.pos else None

    def read_position(self, sid):
        return self.pos[sid]

    def read_angle_limits(self, sid):
        return (0, 1000)

    def read_motor_mode(self, sid):
        return (0, 0)

    def read_voltage_v(self, sid):
        return 11.1

    def read_temperature_c(self, sid):
        return 27

    def read_loaded(self, sid):
        return sid in self.enabled

    def set_loaded(self, sid, enabled):
        self.commands.append(("load", sid, enabled))
        if enabled:
            self.enabled.add(sid)
        else:
            self.enabled.discard(sid)

    def move(self, sid, target, duration):
        self.commands.append(("move", sid, target, duration))
        self.pos[sid] = target

    def close(self):
        self.closed = True


@pytest.fixture
def rig(tmp_path, monkeypatch):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    for sid, motor in enumerate(config["motors"].values(), 1):
        motor.update(id=sid, zero_unit=0 if sid == 1 else 480 + sid)
    # Exercise older Pi files that still contain the two unused entries.
    for sid, name in enumerate(("neck_yaw", "head_pitch"), 20):
        config["motors"][name] = dict(id=sid, zero_unit=None)
        config["boards"]["upper_body"]["joints"].append(name)
    config["imu"]["calibration"].update(
        gyro_bias_rad_s=[0.001, 0.0, 0.0],
        accel_bias_m_s2=[0.0, 0.0, 0.0],
        accel_scale=[1.0, 1.0, 1.0],
    )
    config["timing"]["qualified"] = True
    buses = {}
    for i, board in enumerate(config["boards"].values()):
        port = f"/dev/fake_bus{i}"
        board["port"] = port
        buses[port] = Bus(
            {
                config["motors"][name]["id"]: 510
                for name in board["joints"]
                if name not in ("neck_yaw", "head_pitch")
            }
        )
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    monkeypatch.setattr(servo_setup, "open_bus", buses.__getitem__)
    return path, config, buses


def run_menu(path, commands, output=None):
    replies = iter(commands)
    sensor = SimpleNamespace(open=lambda: None, close=lambda: None)
    return tool.calibrate(
        path,
        "wizard",
        one_test=True,
        output=output,
        input_fn=lambda _: next(replies),
        factory=lambda _: sensor,
        sleep=lambda _: None,
    )


def level_rows():
    return np.tile(
        [0, 0, 0.4, np.sqrt(GRAVITY**2 - 0.4**2), 0.001, 0, 0, 25], (2000, 1)
    )


def menu_statuses(capsys):
    menus = capsys.readouterr().out.split("ICM-45686  |  Choose one test\n")[1:]
    return [[line.split()[-1] for line in menu.splitlines()[:6]] for menu in menus]


def test_menu_marks_only_completed_measurements(rig, monkeypatch, capsys):
    path, config, _ = rig
    measured, missing = "[measured]", "[unmeasured]"
    config["imu"]["calibration"].update(gyro_bias_rad_s=None, accel_scale=None)
    path.write_text(yaml.safe_dump(config))
    run_menu(path, ["q"])
    assert menu_statuses(capsys) == [[missing] * 6]

    config["imu"]["calibration"].update(
        gyro_bias_rad_s=[0, 0, 0], accel_scale=[1, 1, 1]
    )
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(tool, "capture", lambda *_: level_rows())
    run_menu(path, ["4", "1", "s", "0", "s", "q"])
    assert menu_statuses(capsys)[-1] == [
        measured,
        measured,
        missing,
        measured,
        missing,
        missing,
    ]
    run_menu(path, ["3", "1", "s", "0", "q"])
    assert menu_statuses(capsys)[-1] == [measured] * 4 + [missing] * 2


def test_menu_refreshes_direction_and_verification_status(rig, monkeypatch, capsys):
    path, config, _ = rig
    measured, missing = "[measured]", "[unmeasured]"
    config["imu"].update(
        axis_map=tool.AXIS_MAP,
        level_quat_wxyz=[1, 0, 0, 0],
        axis_map_measurements={"body_z": [0, 0, 1], "body_y": [-1, 0, 0]},
    )
    path.write_text(yaml.safe_dump(config))
    original = path.read_bytes()
    monkeypatch.setattr(tool, "capture", lambda *_: level_rows())
    monkeypatch.setattr(
        tool, "verify", Mock(side_effect=[{"passed": True}, {"passed": False}])
    )

    def directions(sensor, candidate, input_fn, measured, checkpoint):
        measured.update(body_z=[0, 0, 1], body_y=[-1, 0, 0], body_x=[0, 1, 0])

    monkeypatch.setattr(tool, "check_directions", directions)
    run_menu(path, ["5", "s", "6", "s", "", "6", "s", "", "3", "1", "s", "0", "q"])
    assert [status[-2:] for status in menu_statuses(capsys)] == [
        [missing, missing],
        [measured, missing],
        [measured, measured],
        [measured, missing],
        [missing, missing],
    ]
    assert path.read_bytes() == original


def test_menu_reuses_only_matching_stationary_verification(
    rig, monkeypatch, capsys, tmp_path
):
    path, config, _ = rig
    config["imu"].update(axis_map=tool.AXIS_MAP, level_quat_wxyz=[1, 0, 0, 0])
    path.write_text(yaml.safe_dump(config))
    output = tmp_path / "20261222_190000_000000"
    report = dict(passed=True, duration_s=60, imu=config["imu"], spi=config["spi"])
    previous = tmp_path / "20261222_180000_000000"
    previous.mkdir()
    (previous / "summary.json").write_text(json.dumps(report))
    config["imu"]["calibration"]["accel_bias_m_s2"][0] += 1.5e-16
    assert tool.verification_status(config, output) == {"stability": True}
    config["imu"]["calibration"]["accel_bias_m_s2"][0] = 0.002
    assert tool.verification_status(config, output) == {}
    config["imu"]["calibration"]["accel_bias_m_s2"][0] = 0.0
    run_menu(path, ["3", "q", "q"], output)
    assert [status[5] for status in menu_statuses(capsys)] == ["[measured]"] * 2
    monkeypatch.setattr(tool, "capture", lambda *_: level_rows())
    run_menu(path, ["3", "1", "s", "0", "q"], output)
    assert menu_statuses(capsys)[-1][5] == "[unmeasured]"
    latest = tmp_path / "20261222_183000_000000" / "verify_001"
    latest.mkdir(parents=True)
    summary = latest / "summary.json"
    for change in ({"duration_s": 10}, {"imu": {}}, {"spi": {}}):
        summary.write_text(json.dumps(dict(report, passed=False, **change)))
        run_menu(path, ["q"], output)
        assert menu_statuses(capsys)[-1][5] == "[measured]"
    summary.write_text(json.dumps(dict(report, passed=False)))
    run_menu(path, ["q"], output)
    assert menu_statuses(capsys)[-1][5] == "[unmeasured]"


def test_direct_forward_check_uses_installed_file_without_servo_access(
    rig, tmp_path, monkeypatch
):
    import sys

    path, config, buses = rig
    config["imu"].update(axis_map=tool.AXIS_MAP, level_quat_wxyz=[1, 0, 0, 0])
    path.write_text(yaml.safe_dump(config))
    before = path.read_bytes()
    output = tmp_path / "verify"
    monkeypatch.setattr(
        sys,
        "argv",
        ["calibrate", "verify-forward", "--config", str(path), "--output", str(output)],
    )
    monkeypatch.setattr("builtins.input", lambda _: "+1.7")
    monkeypatch.setattr(tool.signal, "signal", lambda *_: None)
    verify = Mock(return_value={"passed": True})
    monkeypatch.setattr(tool, "verify", verify)
    tool.main()
    verify.assert_called_once_with(
        path, 10, output, candidate=config, level_check=("forward", 1.7)
    )
    assert before == path.read_bytes() and all(not b.commands for b in buses.values())


@pytest.mark.parametrize("first, second", [("3", "4"), ("4", "3")])
def test_independent_levels_save_and_resume_in_either_order(
    rig, monkeypatch, first, second, capsys
):
    path, _, buses = rig
    # A different cross-axis tilt is present in each of the two nonzero poses.
    trim = np.array([np.sqrt(1 - 0.03**2 - 0.04**2), 0.03, -0.04, 0])
    angles = {"3": "+2.3", "4": "-1.6"}
    x, y = GRAVITY * np.sin(np.deg2rad([-2.3, -1.6]))
    poses = {"3": [x, -0.8], "4": [-0.8, y]}
    order = iter([first, second])

    def capture(sensor, seconds):
        assert seconds == 10 and sum(len(b.enabled) for b in buses.values()) == 19
        a, b = poses[next(order)]
        x, y, z = rotate_vector_wxyz(
            quaternion_conjugate_wxyz(trim), [a, b, np.sqrt(GRAVITY**2 - a**2 - b**2)]
        )
        rows = level_rows()
        rows[:, 1:4] = [-y, x, z]
        return rows

    monkeypatch.setattr(tool, "capture", capture)
    run_menu(path, [first, "1", "", angles[first], "s", "q"])
    partial = tool.load_config(path)["imu"]
    assert partial.get("level_quat_wxyz") is None and partial["axis_map"] is None
    before = [len(b.commands) for b in buses.values()]
    run_menu(path, ["5", "6", first, "2", "q"])
    assert "Complete both level" in capsys.readouterr().out
    assert before == [len(b.commands) for b in buses.values()]
    run_menu(path, [second, "1", "", angles[second], "s", "q"])
    saved = tool.load_config(path)["imu"]
    np.testing.assert_allclose(saved["level_quat_wxyz"], trim, atol=1e-6)
    assert saved["level_references"]["forward"]["reference_deg"] == 2.3
    assert saved["level_references"]["left-right"]["reference_deg"] == -1.6
    assert saved["axis_map"] == tool.AXIS_MAP
    assert all(not b.enabled for b in buses.values())


def test_level_submenu_verifies_fresh_signed_angles_without_editing(
    rig, monkeypatch, capsys, tmp_path
):
    path, config, buses = rig
    config["imu"].update(axis_map=tool.AXIS_MAP, level_quat_wxyz=[1, 0, 0, 0])
    path.write_text(yaml.safe_dump(config))
    before = path.read_bytes()
    checks = []

    def verify(path, duration, output, *, candidate, level_check):
        assert candidate == config and duration == 10
        assert all(not b.enabled for b in buses.values())
        checks.append((output.name, level_check))
        return {"passed": level_check[0] == "forward"}

    monkeypatch.setattr(tool, "verify", verify)
    run_menu(
        path,
        [
            "3",
            "2",
            "s",
            "",
            "nan",
            "inf",
            "-10.1",
            "bad",
            "-1.2",
            "4",
            "2",
            "s",
            "+3.1",
            "3",
            "q",
            "4",
            "q",
            "s",
            "q",
        ],
        tmp_path,
    )
    assert checks == [
        ("verify_001", ("forward", -1.2)),
        ("verify_002", ("left-right", 3.1)),
    ]
    output = capsys.readouterr().out
    assert output.count("Enter a number between") == 5
    assert output.count("Verify with a fresh reading   [measured]") == 1
    assert "Nothing new to save" in output
    assert path.read_bytes() == before and all(not b.commands for b in buses.values())


def test_level_skip_never_needs_servo_setup_or_touches_a_bus(rig, monkeypatch):
    path, config, buses = rig
    config.pop("motors")
    config.pop("boards")
    path.write_text(yaml.safe_dump(config))
    before = path.read_bytes()
    captures = []

    def capture(sensor, seconds):
        assert path.read_bytes() == before
        captures.append(seconds)
        return level_rows()

    monkeypatch.setattr(tool, "capture", capture)
    monkeypatch.setattr(
        servo_zero, "zero_targets", lambda *_: pytest.fail("Checked servos")
    )
    monkeypatch.setattr(
        servo_setup, "open_bus", lambda *_: pytest.fail("Opened servo bus")
    )
    run_menu(
        path, ["3", "1", "s", "q", "3", "1", "s", "0", "4", "1", "s", "0", "s", "q"]
    )
    assert captures == [10, 10]
    assert tool.load_config(path)["imu"]["level_quat_wxyz"][2] < 0
    assert all(not b.commands for b in buses.values())


@pytest.mark.parametrize(
    "key, operation",
    [
        ("1", "measure_gyro"),
        ("2", "collect_poses"),
        ("5", "check_directions"),
        ("6", "verify"),
    ],
)
def test_skip_runs_selected_imu_test_without_servo_setup(
    rig, monkeypatch, key, operation
):
    path, config, buses = rig
    config.pop("motors")
    config.pop("boards")
    config["imu"].update(axis_map=tool.AXIS_MAP, level_quat_wxyz=[1, 0, 0, 0])
    path.write_text(yaml.safe_dump(config))
    before = path.read_bytes()
    measurement = Mock(return_value={"passed": True} if key == "6" else {})
    monkeypatch.setattr(tool, operation, measurement)
    monkeypatch.setattr(
        servo_zero, "zero_targets", lambda *_: pytest.fail("Checked servos")
    )
    monkeypatch.setattr(
        servo_setup, "open_bus", lambda *_: pytest.fail("Opened servo bus")
    )
    commands = [key, "s"]
    if key in ("1", "6"):
        commands.append("")  # Confirm the stationary measurement.
    run_menu(path, [*commands, "q"])
    measurement.assert_called_once()
    assert path.read_bytes() == before and all(not b.commands for b in buses.values())


def test_skip_applies_to_one_level_capture_only(rig, monkeypatch):
    path, _, buses = rig
    loaded = []

    def capture(sensor, seconds):
        loaded.append(sum(len(b.enabled) for b in buses.values()))
        return level_rows()

    monkeypatch.setattr(tool, "capture", capture)
    run_menu(path, ["3", "1", "s", "0", "4", "1", "", "0", "q"])
    assert loaded == [0, 19]
    assert all(not b.enabled for b in buses.values())


def test_standalone_level_commands_preserve_the_other_reading(rig, monkeypatch):
    path, _, _ = rig
    sensor = SimpleNamespace(open=lambda: None, close=lambda: None)
    readings = iter([0.4, -0.4, 0.0, -0.4, 0.0])

    def capture(sensor, seconds):
        rows = level_rows()
        rows[:, 1] = next(readings)
        return rows

    def measure(operation):
        tool.calibrate(
            path, operation, factory=lambda _: sensor, input_fn=lambda _: "0"
        )
        return tool.load_config(path)["imu"]

    monkeypatch.setattr(tool, "capture", capture)
    first = measure("level-left-right")
    with pytest.raises(ValueError, match="Complete both level"):
        tool.verify(path)
    second = measure("level-forward")
    assert (
        second["level_references"]["left-right"]
        == first["level_references"]["left-right"]
    )
    assert second["level_quat_wxyz"][1] < 0
    third = measure("level-left-right")
    assert third["level_references"]["forward"] == second["level_references"]["forward"]
    assert abs(third["level_quat_wxyz"][1]) < 1e-6
    np.testing.assert_allclose(
        measure("level")["level_quat_wxyz"], third["level_quat_wxyz"], atol=1e-7
    )


def test_menu_uses_staged_level_and_quit_preserves_last_save(
    rig, monkeypatch, tmp_path
):
    path, _, buses = rig
    original = path.read_bytes()
    calls = []

    def verify(config_path, duration, output, *, candidate):
        assert all(not bus.enabled for bus in buses.values())
        calls.append(output.name)
        assert candidate["imu"]["level_quat_wxyz"][2] < 0
        assert config_path.read_bytes() == original
        return {"passed": True}

    monkeypatch.setattr(tool, "verify", verify)
    offsets = iter([0.4, 0.0, -0.4])

    def capture(sensor, seconds):
        rows = level_rows()
        rows[:, 2] = next(offsets)
        return rows

    monkeypatch.setattr(tool, "capture", capture)
    run_menu(
        path,
        [
            "3",
            "1",
            "",
            "0",
            "4",
            "1",
            "",
            "0",
            "6",
            "",
            "",
            "6",
            "",
            "",
            "s",
            "3",
            "1",
            "",
            "0",
            "q",
        ],
        tmp_path,
    )
    assert calls == ["verify_001", "verify_002"]
    assert tool.load_config(path)["imu"]["level_quat_wxyz"][2] < 0
    assert all(not b.enabled for b in buses.values())
    for b in buses.values():
        for sid in b.pos:
            assert b.commands.count(("load", sid, True)) == 5
            assert b.commands.count(("load", sid, False)) == 5


def test_failed_level_after_drift_is_not_staged(rig, monkeypatch, capsys):
    path, _, buses = rig
    original = path.read_bytes()

    def capture(sensor, seconds):
        buses["/dev/fake_bus2"].pos[1] += 20
        return level_rows()

    monkeypatch.setattr(tool, "capture", capture)
    run_menu(path, ["3", "1", "", "0", "s", "q"])
    assert "did not hold zero" in capsys.readouterr().out
    assert path.read_bytes() == original and all(not b.enabled for b in buses.values())


@pytest.mark.parametrize("unused", ["unset", "calibrated", "absent"])
def test_relevel_only_addresses_19_joints_and_saves_only_on_s(rig, monkeypatch, unused):
    path, config, buses = rig
    # A previous combined level supplies the left-right reference.
    config["imu"].update(axis_map=tool.AXIS_MAP, level_quat_wxyz=[1, 0, 0, 0])
    upper = config["boards"]["upper_body"]
    for name in ("neck_yaw", "head_pitch"):
        if unused == "absent":
            config["motors"].pop(name)
            upper["joints"].remove(name)
        elif unused == "calibrated":
            config["motors"][name]["zero_unit"] = 500
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    before = path.read_bytes()
    bus = buses[upper["port"]]

    def read_id(sid):
        assert sid in bus.pos, "Attempted to contact the head or neck"
        return sid

    bus.read_id = read_id

    def capture(sensor, seconds):
        assert seconds == 10 and path.read_bytes() == before
        assert sum(len(b.enabled) for b in buses.values()) == 19
        for board in config["boards"].values():
            bus = buses[board["port"]]
            for joint in board["joints"]:
                if joint in ("neck_yaw", "head_pitch"):
                    continue
                motor = config["motors"][joint]
                assert motor["id"] in bus.enabled
                assert bus.pos[motor["id"]] == motor["zero_unit"]
        return level_rows()

    monkeypatch.setattr(tool, "capture", capture)

    def commands():
        yield "3"
        yield "1"
        assert all(not b.commands for b in buses.values())
        yield ""
        yield "0"
        assert all(b.closed and not b.enabled for b in buses.values())
        assert all(
            command[1] in b.pos for b in buses.values() for command in b.commands
        )
        assert path.read_bytes() == before
        yield "s"
        saved = tool.load_config(path)
        assert saved["imu"]["axis_map"] == ["+Y", "-X", "+Z"]
        assert saved["imu"]["level_quat_wxyz"][2] < 0
        assert saved["imu"]["calibration"] == config["imu"]["calibration"]
        assert (
            saved["motors"] == config["motors"] and saved["boards"] == config["boards"]
        )
        assert not saved["timing"]["qualified"]
        yield "q"

    assert run_menu(path, commands())


def test_zero_move_waits_for_all_joints_together_without_repeating_commands(rig):
    _, config, buses = rig
    targets = servo_zero.zero_targets(config)
    port, _, sid, target = targets[-1]
    bus = buses[port]
    original = bus.read_position
    positions = iter([target + 6] * 5 + [target + 3] * 3)

    def read_position(servo_id):
        if servo_id == sid and original(sid) == target:
            return next(positions)
        return original(servo_id)

    bus.read_position = read_position
    sleeps = []
    with servo_zero.hold_zero(targets, sleep=sleeps.append):
        assert list(positions) == []
        assert sleeps[1:] == [0.1] * 7
        assert all(
            len([cmd for cmd in b.commands if cmd[0] == "move"]) == 2 * len(b.pos)
            for b in buses.values()
        )
    assert all(not b.enabled and b.closed for b in buses.values())


@pytest.mark.parametrize("missing", [3, 4])
def test_zero_pose_retries_only_torque_reads_and_always_releases(rig, missing):
    _, config, buses = rig
    targets = servo_zero.zero_targets(config)
    port, _, sid, target = targets[-1]
    bus = buses[port]
    original = bus.read_loaded
    misses = 0

    def read_loaded(servo_id):
        nonlocal misses
        if (
            servo_id == sid
            and bus.pos[sid] == target
            and original(sid)
            and misses < missing
        ):
            misses += 1
            return None
        return original(servo_id)

    bus.read_loaded = read_loaded
    if missing == 3:
        with servo_zero.hold_zero(targets, sleep=lambda _: None) as check:
            check()
    else:
        with pytest.raises(RuntimeError, match="torque_on=None"):
            with servo_zero.hold_zero(targets, sleep=lambda _: None):
                pytest.fail("Accepted an unverified zero pose")
    assert misses == missing
    assert all(b.closed and not b.enabled for b in buses.values())
    assert [c[0] for c in bus.commands if c[1] == sid] == [
        "move",
        "load",
        "move",
        "load",
    ]


def test_menu_reuses_wizard_poses_and_preserves_them_across_save(rig, monkeypatch):
    path, config, buses = rig
    config["imu"]["calibration"].update(accel_bias_m_s2=None, accel_scale=None)
    config["motors"]["left_hip_yaw"]["zero_unit"] = None
    path.write_text(yaml.safe_dump(config))
    poses = np.array(
        [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
            [1, 1, 0],
            [-1, 1, 0],
            [0, 1, 1],
            [0, -1, 1],
            [1, 0, 1],
            [-1, 0, 1],
        ],
        float,
    )
    poses *= GRAVITY / np.linalg.norm(poses, axis=1, keepdims=True)
    progress = path.with_name(".motors.yml.icm45686-progress.json")
    state = dict(
        config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        fit=poses[:9].tolist(),
        checks=poses[9:].tolist(),
        level=[np.sqrt(1 - 0.025**2), -0.025, 0, 0],
        directions={"body_z": [0, 0, 1]},
    )
    progress.write_text(json.dumps(state))

    # The original Pi checkpoint stored just a checksum of the full YAML.
    # Recover its exact inputs from history after two servo-only revisions.
    def git(*args):
        subprocess.run(["git", *args], cwd=path.parent, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "calibration@example.com")
    git("config", "user.name", "Calibration")
    git("add", path.name)
    git("commit", "-qm", "Initial capture")
    for value in (487, 488):
        config["motors"]["left_hip_yaw"]["zero_unit"] = value
        path.write_text(yaml.safe_dump(config))
        git("commit", "-qam", "Calibrate a servo")
    before = path.read_bytes(), progress.read_bytes()
    assert run_menu(path, ["q"])
    assert (path.read_bytes(), progress.read_bytes()) == before
    assert all(not b.commands for b in buses.values())
    monkeypatch.setattr(tool, "capture", lambda *_: level_rows())
    assert run_menu(path, ["3", "1", "", "0", "s", "q"])
    saved = tool.load_config(path)
    pending = json.loads(progress.read_text())
    assert pending["fit"] == state["fit"] and pending["checks"] == state["checks"]
    assert pending["level"] == saved["imu"]["level_quat_wxyz"] != state["level"]
    old_up = rotate_vector_wxyz(quaternion_conjugate_wxyz(state["level"]), [0, 0, 1])
    assert abs(rotate_vector_wxyz(pending["level"], old_up)[1]) < 1e-6
    assert pending["directions"] == {}
    assert pending["config_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert saved["motors"] == config["motors"]
    assert pending["capture_inputs"]["imu"] == saved["imu"]
    np.testing.assert_allclose(saved["imu"]["calibration"]["accel_scale"], 1)


def test_active_menu_does_not_overwrite_a_concurrent_servo_edit(rig, monkeypatch):
    path, config, _ = rig
    monkeypatch.setattr(tool, "capture", lambda *_: level_rows())

    def answers():
        yield "3"
        yield "1"
        yield ""
        yield "0"
        config["motors"]["right_elbow_pitch"]["zero_unit"] = 503
        path.write_text(yaml.safe_dump(config))
        yield "s"

    with pytest.raises(RuntimeError, match="Hardware file changed"):
        run_menu(path, answers())
    assert tool.load_config(path) == config


@pytest.mark.parametrize(
    "commands",
    [
        ["q"],
        ["3", "q", "q"],
        ["3", "1", "q", "q"],
        ["3", "1", "", "q", "q"],
        ["3", "1", "", "0", "q"],
    ],
)
def test_menu_quit_does_not_save_or_leave_torque_on(rig, monkeypatch, commands):
    path, config, buses = rig
    before = path.read_bytes()
    monkeypatch.setattr(tool, "capture", lambda *_: level_rows())
    run_menu(path, commands)
    assert path.read_bytes() == before and all(not b.enabled for b in buses.values())
    if "" not in commands:
        assert all(not b.commands for b in buses.values())


@pytest.mark.parametrize(
    "failure", ["unset", "duplicate", "unused_id", "port", "late_health", "missing_id"]
)
def test_all_buses_must_pass_before_first_write(rig, failure, capsys):
    path, config, buses = rig
    last = buses["/dev/fake_bus2"]
    if failure == "unset":
        config["motors"]["right_elbow_pitch"]["zero_unit"] = None
    elif failure == "duplicate":
        config["motors"]["right_elbow_pitch"]["id"] = 1
    elif failure == "unused_id":
        config["motors"]["right_elbow_pitch"]["id"] = config["motors"]["neck_yaw"]["id"]
    elif failure == "port":
        config["boards"]["upper_body"]["port"] = "/dev/fake_bus0"
    elif failure == "late_health":
        last.read_temperature_c = lambda sid: 80
    else:
        last.pos.clear()
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    run_menu(path, ["3", "1", "", "q"])
    assert all(not b.commands for b in buses.values())
    assert "Test stopped" in capsys.readouterr().out


@pytest.mark.parametrize(
    "failure", ["partial_load", "drift", "interrupt", "timeout", "unload"]
)
def test_zero_pose_cleanup_on_fault(rig, failure):
    _, config, buses = rig
    last = buses["/dev/fake_bus2"]
    setter = last.set_loaded

    def load(sid, enabled):
        setter(sid, enabled)
        if enabled and failure == "partial_load":
            raise RuntimeError("load failed")
        if not enabled and failure == "unload":
            raise OSError("bus disconnected")

    last.set_loaded = load
    expected = {
        "interrupt": KeyboardInterrupt,
        "timeout": TimeoutError,
        "unload": servo_zero.UnloadError,
    }
    with pytest.raises(expected.get(failure, RuntimeError)):
        with servo_zero.hold_zero(
            servo_zero.zero_targets(config), sleep=lambda _: None
        ) as check:
            if failure == "drift":
                last.pos[1] += 10
                check()
            elif failure == "interrupt":
                raise KeyboardInterrupt
            elif failure == "timeout":
                signal.raise_signal(signal.SIGALRM)
    assert all(b.closed and not b.enabled for b in buses.values())
    assert signal.alarm(0) == 0
