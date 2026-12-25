"""Isolated-servo setup checks; no physical USB ports or servos are used."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from wr2.actuation.htd45h import Htd45hBus, build_packet, parse_packets
from wr2.tools import servo_setup


class FakeBus:
    def __init__(self, ids=(7,)):
        self.positions = dict.fromkeys(ids, 500)
        self.writes = []
        self.loaded = False
        self.closed = False
        self.limits = (0, 1000)
        self.mode = (0, 0)
        self.voltage = 11.1
        self.temperature = 25

    def read_id(self, sid):
        return sid if sid in self.positions else None

    def write_id(self, old, new):
        self.writes.append(("id", old, new))
        self.positions[new] = self.positions.pop(old)

    def read_position(self, sid):
        return self.positions.get(sid)

    def read_move_time(self, sid):
        return next(
            (
                (write[2], write[3])
                for write in reversed(self.writes)
                if write[0] == "move" and write[1] == sid
            ),
            None,
        )

    def read_angle_limits(self, sid):
        return self.limits

    def read_motor_mode(self, sid):
        return self.mode

    def read_voltage_v(self, sid):
        return self.voltage

    def read_temperature_c(self, sid):
        return self.temperature

    def move(self, sid, position, duration):
        self.writes.append(("move", sid, position, duration))
        self.positions[sid] = position

    def set_loaded(self, sid, loaded):
        self.writes.append(("loaded", sid, loaded))
        self.loaded = loaded

    def read_loaded(self, sid):
        return self.loaded

    def close(self):
        self.closed = True


class MultiServoBus(FakeBus):
    def __init__(self):
        super().__init__((13, 14))
        self.positions = {13: 600, 14: 800}
        self.torque = {13: True, 14: False}

    def set_loaded(self, sid, loaded):
        self.writes.append(("loaded", sid, loaded))
        self.torque[sid] = loaded

    def read_loaded(self, sid):
        return self.torque[sid]


def replies(values):
    values = iter(values)
    return lambda prompt: next(values)


def calibration_input(input_fn):
    return lambda prompt: "13" if "Select servo ID" in prompt else input_fn(prompt)


@pytest.fixture
def calibration_setup(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    config["motors"]["left_knee_pitch"]["id"] = 13
    config["direction"] = -1
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    return config, path, FakeBus((13,))


@pytest.fixture
def connected_boards(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    entries = [
        ("left_leg", "left_knee_pitch", 13, 540),
        ("right_leg", "right_knee_pitch", 23, 513),
        ("upper_body", "left_shoulder_pitch", 30, 518),
    ]
    buses = {}
    for index, (role, joint, servo_id, zero) in enumerate(entries):
        port = f"/dev/ttyACM{index}"
        config["boards"][role]["port"] = port
        config["motors"][joint].update(id=servo_id, zero_unit=zero)
        buses[port] = FakeBus((servo_id,))
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    return config, path, buses


def test_move_selects_servo_across_assigned_boards_without_port_prompt(
    connected_boards, capsys
):
    config, path, buses = connected_boards
    answers = replies(["2", "23", "530", "q", "q"])

    def input_fn(prompt):
        assert "Select board port" not in prompt
        return answers(prompt)

    servo_setup.setup(
        path,
        ports=list(buses),
        bus_factory=buses.__getitem__,
        input_fn=input_fn,
        sleep_fn=lambda _: None,
    )
    assert buses["/dev/ttyACM1"].positions[23] == 530
    assert not buses["/dev/ttyACM0"].writes and not buses["/dev/ttyACM2"].writes
    assert all(bus.closed and not bus.loaded for bus in buses.values())
    assert yaml.safe_load(path.read_text()) == config
    output = capsys.readouterr().out
    assert "Available USB board ports" not in output
    for joint, role in [
        ("left_knee_pitch", "left_leg"),
        ("right_knee_pitch", "right_leg"),
        ("left_shoulder_pitch", "upper_body"),
    ]:
        assert f"{joint}; board: {role}" in output


def test_calibration_initializes_all_assigned_boards_before_servo_selection(
    connected_boards
):
    config, path, buses = connected_boards
    answers = replies(["4", "23", "a", "s", "q", "q"])

    def input_fn(prompt):
        assert "Select board port" not in prompt
        if "Select servo ID" in prompt:
            assert [bus.positions for bus in buses.values()] == [
                {13: 540},
                {23: 513},
                {30: 518},
            ]
            assert all(bus.loaded for bus in buses.values())
        return answers(prompt)

    servo_setup.setup(
        path,
        ports=list(buses),
        bus_factory=buses.__getitem__,
        input_fn=input_fn,
        sleep_fn=lambda _: None,
    )
    config["motors"]["right_knee_pitch"]["zero_unit"] = 514
    assert yaml.safe_load(path.read_text()) == config
    assert [bus.positions for bus in buses.values()] == [{13: 540}, {23: 514}, {30: 518}]
    assert all(bus.closed and not bus.loaded for bus in buses.values())


@pytest.mark.parametrize("option", ["2", "4"])
def test_duplicate_ids_across_boards_prevent_motion(connected_boards, option):
    config, path, buses = connected_boards
    buses["/dev/ttyACM1"].positions = {13: 500}
    with pytest.raises(RuntimeError, match="both left_leg and right_leg"):
        servo_setup.setup(
            path,
            ports=list(buses),
            bus_factory=buses.__getitem__,
            input_fn=replies([option]),
            sleep_fn=lambda _: None,
        )
    assert all(bus.closed and not bus.writes for bus in buses.values())
    assert yaml.safe_load(path.read_text()) == config


def test_update_id_selects_board_first_and_opens_only_that_board(connected_boards):
    config, path, buses = connected_boards
    buses["/dev/ttyACM1"].positions = {13: 500}
    opened, prompts = [], []
    answers = replies(["1", "2", "4", "16", "SET 16", "q"])

    def bus_factory(port):
        opened.append(port)
        return buses[port]

    def input_fn(prompt):
        prompts.append(prompt)
        return answers(prompt)

    servo_setup.setup(
        path,
        ports=list(buses),
        bus_factory=bus_factory,
        input_fn=input_fn,
        sleep_fn=lambda _: None,
    )
    assert prompts[0] == "Select option: "
    assert prompts[1].startswith("Select board port")
    assert opened == ["/dev/ttyACM1"] and buses["/dev/ttyACM1"].closed
    assert not buses["/dev/ttyACM0"].writes and not buses["/dev/ttyACM2"].writes
    config["motors"]["right_knee_pitch"].update(id=16, zero_unit=None)
    assert yaml.safe_load(path.read_text()) == config


def test_startup_only_prompts_for_unassigned_ports(connected_boards, capsys):
    config, path, buses = connected_boards
    config["boards"]["upper_body"]["port"] = None
    path.write_text(yaml.safe_dump(config))
    servo_setup.setup(
        path,
        ports=list(buses),
        bus_factory=lambda port: pytest.fail("Opened a servo board during assignment"),
        input_fn=replies(["3", "q"]),
    )
    config["boards"]["upper_body"]["port"] = "/dev/ttyACM2"
    assert yaml.safe_load(path.read_text()) == config
    output = capsys.readouterr().out
    assert "/dev/ttyACM2 => unassigned" in output
    assert "/dev/ttyACM0" not in output and "/dev/ttyACM1" not in output


def test_open_failure_closes_previously_opened_boards(connected_boards):
    config, path, buses = connected_boards

    def bus_factory(port):
        if port == "/dev/ttyACM1":
            raise OSError("Board open failed")
        return buses[port]

    with pytest.raises(OSError, match="Board open failed"):
        servo_setup.setup(
            path, ports=list(buses), bus_factory=bus_factory, input_fn=replies(["2"])
        )
    assert buses["/dev/ttyACM0"].closed
    assert all(not bus.writes for bus in buses.values())
    assert yaml.safe_load(path.read_text()) == config


def test_calibration_failure_unloads_previous_boards(connected_boards):
    config, path, buses = connected_boards
    buses["/dev/ttyACM1"].temperature = 80
    with pytest.raises(RuntimeError, match="health does not permit"):
        servo_setup.setup(
            path,
            ports=list(buses),
            bus_factory=buses.__getitem__,
            input_fn=replies(["4"]),
            sleep_fn=lambda _: None,
        )
    assert buses["/dev/ttyACM0"].positions[13] == 540
    assert not buses["/dev/ttyACM1"].writes and not buses["/dev/ttyACM2"].writes
    assert all(bus.closed and not bus.loaded for bus in buses.values())
    assert yaml.safe_load(path.read_text()) == config


@pytest.mark.parametrize("option", ["2", "4"])
def test_multi_servo_selection_keeps_other_servo_untouched(
    tmp_path, capsys, monkeypatch, option
):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    config["motors"]["left_knee_pitch"].update(id=13, zero_unit=550)
    config["motors"]["left_ankle_pitch"]["id"] = 14
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = MultiServoBus()
    monkeypatch.setattr(
        servo_setup,
        "detect_single_servo_id",
        lambda bus: pytest.fail("Single-servo check outside ID update"),
    )
    actions = ["850", "860", "q"] if option == "2" else ["a", "a", "A", "s", "q"]
    prompts = []
    answers = replies([option, "14", *actions, "q"])

    def input_fn(prompt):
        prompts.append(prompt)
        return answers(prompt)

    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=input_fn,
        sleep_fn=lambda _: None,
    )
    assert bus.closed
    assert bus.positions[13] == (600 if option == "2" else 550)
    assert bus.torque[13] is (option == "2")
    assert (
        bus.positions[14] == (860 if option == "2" else 505) and bus.torque[14] is False
    )
    if option == "2":
        assert all(write[1] == 14 for write in bus.writes)
    assert not any("ONE physical" in prompt for prompt in prompts)
    if option == "4":
        config["motors"]["left_ankle_pitch"].update(zero_unit=505)
    assert yaml.safe_load(path.read_text()) == config
    output = capsys.readouterr().out
    assert "ID 13: left_knee_pitch" in output and "ID 14: left_ankle_pitch" in output


def test_calibration_initializes_all_saved_zeros_before_servo_selection(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    config["motors"]["left_knee_pitch"].update(id=13, zero_unit=540)
    config["motors"]["left_ankle_pitch"].update(id=14, zero_unit=513)
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = MultiServoBus()
    answers = replies(["4", "14", "a", "s", "q", "q"])

    def input_fn(prompt):
        if "Select servo ID" in prompt:
            assert bus.positions == {13: 540, 14: 513}
            assert bus.torque == {13: True, 14: True}
        return answers(prompt)

    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=input_fn,
        sleep_fn=lambda _: None,
    )
    config["motors"]["left_ankle_pitch"]["zero_unit"] = 514
    assert yaml.safe_load(path.read_text()) == config
    assert bus.positions == {13: 540, 14: 514}
    assert bus.torque == {13: False, 14: False} and bus.closed


def test_calibration_servo_selection_cancel_unloads_initialized_servos(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    config["motors"]["left_knee_pitch"].update(id=13, zero_unit=540)
    config["motors"]["left_ankle_pitch"].update(id=14, zero_unit=513)
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = MultiServoBus()
    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["4", "q", "q"]),
        sleep_fn=lambda _: None,
    )
    assert bus.positions == {13: 540, 14: 513} and bus.torque == {13: False, 14: False}
    assert yaml.safe_load(path.read_text()) == config


def test_calibration_unmapped_id_prevents_all_initialization(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["motors"]["left_knee_pitch"].update(id=13, zero_unit=540)
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = MultiServoBus()
    with pytest.raises(ValueError, match="mapped"):
        servo_setup.calibrate_unit(
            {"left_leg": bus},
            config,
            path,
            replies([]),
            lambda _: None,
        )
    assert not bus.writes and bus.positions == {13: 600, 14: 800}
    assert bus.torque == {13: True, 14: False}


def test_calibration_partial_initialization_failure_unloads_controlled_ids(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["motors"]["left_knee_pitch"].update(id=13, zero_unit=540)
    config["motors"]["left_ankle_pitch"].update(id=14, zero_unit=513)
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = MultiServoBus()
    bus.read_temperature_c = lambda sid: 80 if sid == 14 else 25
    with pytest.raises(RuntimeError, match="health does not permit"):
        servo_setup.calibrate_unit(
            {"left_leg": bus},
            config,
            path,
            replies([]),
            lambda _: None,
        )
    assert bus.positions == {13: 540, 14: 800}
    assert bus.torque == {13: False, 14: False}
    assert all(write[1] == 13 for write in bus.writes)


def test_calibration_unloads_other_ids_even_when_one_unload_is_unverified(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["motors"]["left_knee_pitch"].update(id=13, zero_unit=540)
    config["motors"]["left_ankle_pitch"].update(id=14, zero_unit=513)
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = MultiServoBus()
    original = bus.read_loaded
    bus.read_loaded = lambda sid: True if sid == 13 else original(sid)
    with pytest.raises(RuntimeError, match="Servo 13.*unload"):
        servo_setup.calibrate_unit(
            {"left_leg": bus},
            config,
            path,
            replies(["q"]),
            lambda _: None,
        )
    assert ("loaded", 14, False) in bus.writes and bus.torque[14] is False


def test_calibration_zero_unit_zero_is_not_replaced_by_500(calibration_setup):
    config, path, bus = calibration_setup
    config["motors"]["left_knee_pitch"]["zero_unit"] = 0
    servo_setup.calibrate_unit(
        {"left_leg": bus},
        config,
        path,
        replies(["q"]),
        lambda _: None,
    )
    assert bus.positions[13] == 0 and not bus.loaded


def test_select_servo_accepts_actual_available_id_not_list_index(capsys):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["motors"]["left_knee_pitch"]["id"] = 13
    config["motors"]["left_ankle_pitch"]["id"] = 14
    bus = MultiServoBus()
    selected = servo_setup.select_servo(
        {"left_leg": bus}, config, replies(["1", "bad", "255", "14"])
    )
    assert selected == (14, "left_ankle_pitch", bus)
    assert "Choose an available servo ID" in capsys.readouterr().out


def test_servo_selection_accepts_id_zero():
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["motors"]["waist_yaw_drive"]["id"] = 0
    bus = FakeBus((0, 13))
    assert servo_setup.select_servo({"upper_body": bus}, config, replies(["0"])) == (
        0,
        "waist_yaw_drive",
        bus,
    )
    assert not bus.writes


def test_servo_selection_cancel_does_not_move_any_servo(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = MultiServoBus()
    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["2", "q", "q"]),
    )
    assert not bus.writes and bus.positions == {13: 600, 14: 800}
    assert bus.torque == {13: True, 14: False} and bus.closed


def test_board_reassignment_works_without_any_servo(tmp_path, monkeypatch):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = FakeBus(())
    bus.read_id = lambda sid: pytest.fail("Servo query during board configuration")
    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["3", "1", "2", "q"]),
    )
    assert (
        yaml.safe_load(path.read_text())["boards"]["right_leg"]["port"]
        == "/dev/ttyACM0"
    )
    assert not bus.writes and not bus.closed


def test_id_update_scans_without_isolation_confirmation(tmp_path, capsys):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = FakeBus()
    answers = replies(["1", "1", "q"])

    def input_fn(prompt):
        assert "ONE physical" not in prompt and "Continue?" not in prompt
        return answers(prompt)

    with pytest.raises(KeyboardInterrupt, match="Cancelled"):
        servo_setup.setup(
            path,
            ports=["/dev/ttyACM0"],
            bus_factory=lambda port: bus,
            input_fn=input_fn,
        )
    assert "servo ID: 7; position: 500" in capsys.readouterr().out
    assert not bus.writes and bus.closed


@pytest.mark.parametrize("option", ["2", "4"])
def test_no_available_servos_returns_to_menu_without_motion(tmp_path, option, capsys):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = FakeBus(())
    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=replies([option, "q"]),
    )
    assert "No responding servos" in capsys.readouterr().out
    assert not bus.writes and bus.closed


def test_calibrate_unit_option_saves_absolute_505_and_repeats(
    calibration_setup, capsys
):
    config, path, bus = calibration_setup
    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["4", "13", "a", "a", "A", "s", "q", "q"]),
        sleep_fn=lambda _: None,
    )
    saved = yaml.safe_load(path.read_text())
    config["motors"]["left_knee_pitch"].update(zero_unit=505)
    assert saved == config
    assert bus.positions[13] == 505 and not bus.loaded and bus.closed
    targets = [write[2] for write in bus.writes if write[0] == "move"]
    assert targets == [500, 500, 501, 502, 505]
    output = capsys.readouterr().out
    assert "left_knee_pitch (ID 13)" in output
    assert output.count("a: +1 unit") == 5
    assert "zero_unit=505" in output


@pytest.mark.parametrize("unit", [0, 507, 1000])
def test_calibrate_unit_absolute_target_saves_and_quit_discards_later_move(
    calibration_setup, capsys, unit
):
    config, path, bus = calibration_setup
    servo_setup.calibrate_unit(
        {"left_leg": bus},
        config,
        path,
        calibration_input(replies([f"c {unit}", "s", "c 500", "q"])),
        lambda _: None,
    )
    saved = yaml.safe_load(path.read_text())
    assert saved == config
    assert saved["motors"]["left_knee_pitch"]["zero_unit"] == unit
    assert bus.positions[13] == 500 and not bus.loaded
    targets = [write[2] for write in bus.writes if write[0] == "move"]
    assert targets == [500, 500, unit, 500]
    output = capsys.readouterr().out
    assert f"target={unit}, measured={unit}" in output
    assert output.count("a: +1 unit") == 4


@pytest.mark.parametrize(
    "limits,command",
    [
        ((0, 1000), "c"),
        ((0, 1000), "c invalid"),
        ((0, 1000), "c 507.5"),
        ((0, 1000), "c 507 extra"),
        ((0, 1000), "c -1"),
        ((0, 1000), "c 1001"),
        ((499, 600), "c 498"),
        ((499, 600), "c 601"),
    ],
)
def test_calibrate_unit_invalid_absolute_target_does_not_move_or_advance(
    calibration_setup, limits, command
):
    config, path, bus = calibration_setup
    bus.limits = limits
    servo_setup.calibrate_unit(
        {"left_leg": bus},
        config,
        path,
        calibration_input(replies([command, "s", "q"])),
        lambda _: None,
    )
    assert (
        yaml.safe_load(path.read_text())["motors"]["left_knee_pitch"]["zero_unit"]
        == 500
    )
    assert [write[2] for write in bus.writes if write[0] == "move"] == [500, 500]
    assert bus.positions[13] == 500 and not bus.loaded


def test_calibrate_unit_save_removes_obsolete_fields(calibration_setup):
    config, path, bus = calibration_setup
    config["motors"]["left_knee_pitch"].update(center_rad=0.0, calibrated=False)
    servo_setup.calibrate_unit(
        {"left_leg": bus}, config, path, calibration_input(replies(["a", "s", "q"])), lambda _: None
    )
    assert yaml.safe_load(path.read_text())["motors"]["left_knee_pitch"] == {
        "id": 13,
        "zero_unit": 501,
    }


@pytest.mark.parametrize("new_id", [13, 16])
def test_id_assignment_preserves_noop_zero_and_invalidates_changed_id(
    calibration_setup, new_id
):
    config, path, bus = calibration_setup
    config["motors"]["left_knee_pitch"]["zero_unit"] = 514
    config["timing"]["qualified"] = True
    path.write_text(yaml.safe_dump(config))
    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["1", "1", "4", str(new_id), f"SET {new_id}", "q"]),
        sleep_fn=lambda _: None,
    )
    saved = yaml.safe_load(path.read_text())
    assert saved["motors"]["left_knee_pitch"] == {
        "id": new_id,
        "zero_unit": 514 if new_id == 13 else None,
    }
    assert saved["timing"]["qualified"] is (new_id == 13)
    assert bus.closed


def test_calibrate_unit_decrements_are_case_sensitive(calibration_setup):
    config, path, bus = calibration_setup
    servo_setup.calibrate_unit(
        {"left_leg": bus},
        config,
        path,
        calibration_input(replies(["D", "d", "s", "q"])),
        lambda _: None,
    )
    assert (
        yaml.safe_load(path.read_text())["motors"]["left_knee_pitch"]["zero_unit"]
        == 496
    )
    targets = [write[2] for write in bus.writes if write[0] == "move"]
    assert targets == [500, 500, 497, 496]
    assert not bus.loaded


def test_calibrate_unit_q_preserves_previous_zero(calibration_setup):
    config, path, bus = calibration_setup
    config["motors"]["left_knee_pitch"].update(zero_unit=497)
    path.write_text(yaml.safe_dump(config))
    original = path.read_text()
    servo_setup.calibrate_unit(
        {"left_leg": bus}, config, path, calibration_input(replies(["a", "A", "q"])), lambda _: None
    )
    assert path.read_text() == original
    assert bus.positions[13] == 501 and not bus.loaded


def test_calibrate_unit_s_continues_and_q_discards_later_jog(calibration_setup):
    config, path, bus = calibration_setup
    servo_setup.calibrate_unit(
        {"left_leg": bus},
        config,
        path,
        calibration_input(replies(["a", "s", "A", "q"])),
        lambda _: None,
    )
    assert (
        yaml.safe_load(path.read_text())["motors"]["left_knee_pitch"]["zero_unit"]
        == 501
    )
    assert bus.positions[13] == 504 and not bus.loaded


@pytest.mark.parametrize(
    "limits,actions,expected",
    [
        ((0, 501), ["a", "A", "d", "s", "q"], 500),
        ((499, 1000), ["d", "D", "a", "s", "q"], 500),
        ((500, 503), ["a", "A", "d", "s", "q"], 500),
    ],
)
def test_calibrate_unit_respects_limits_without_advancing_target(
    calibration_setup, limits, actions, expected
):
    config, path, bus = calibration_setup
    bus.limits = limits
    servo_setup.calibrate_unit(
        {"left_leg": bus}, config, path, calibration_input(replies(actions)), lambda _: None
    )
    assert (
        yaml.safe_load(path.read_text())["motors"]["left_knee_pitch"]["zero_unit"]
        == expected
    )
    assert all(
        limits[0] <= write[2] <= limits[1] for write in bus.writes if write[0] == "move"
    )
    assert not bus.loaded


def test_calibrate_unit_starts_from_saved_zero(calibration_setup):
    config, path, bus = calibration_setup
    config["motors"]["left_knee_pitch"].update(zero_unit=540)
    path.write_text(yaml.safe_dump(config))
    original = path.read_text()
    bus.positions[13] = 600

    def input_fn(prompt):
        assert bus.positions[13] == 540 and bus.loaded
        return "q"

    servo_setup.calibrate_unit(
        {"left_leg": bus}, config, path, calibration_input(input_fn), lambda _: None
    )
    assert path.read_text() == original and not bus.loaded


@pytest.mark.parametrize("exception", [KeyboardInterrupt, EOFError])
def test_calibrate_unit_interruption_discards_and_unloads(calibration_setup, exception):
    config, path, bus = calibration_setup
    original = path.read_text()

    def input_fn(prompt):
        raise exception()

    with pytest.raises(exception):
        servo_setup.calibrate_unit(
            {"left_leg": bus}, config, path, calibration_input(input_fn), lambda _: None
        )
    assert path.read_text() == original and not bus.loaded


def test_calibrate_unit_saves_target_and_reports_readback_separately(
    calibration_setup, capsys
):
    config, path, bus = calibration_setup

    def move(sid, position, duration):
        bus.positions[sid] = position - 1

    bus.move = move
    servo_setup.calibrate_unit(
        {"left_leg": bus},
        config,
        path,
        calibration_input(replies(["a", "a", "A", "s", "q"])),
        lambda _: None,
    )
    assert (
        yaml.safe_load(path.read_text())["motors"]["left_knee_pitch"]["zero_unit"]
        == 505
    )
    assert "measured=504" in capsys.readouterr().out and not bus.loaded


def test_calibrate_unit_refuses_unverified_save(calibration_setup):
    config, path, bus = calibration_setup
    original = path.read_text()

    def input_fn(prompt):
        bus.positions[13] = 510
        return "s"

    with pytest.raises(RuntimeError, match="Cannot save unverified"):
        servo_setup.calibrate_unit(
            {"left_leg": bus}, config, path, calibration_input(input_fn), lambda _: None
        )
    assert path.read_text() == original and not bus.loaded


def test_calibrate_unit_requires_a_joint_mapping(calibration_setup):
    config, path, bus = calibration_setup
    config["motors"]["left_knee_pitch"]["id"] = None
    with pytest.raises(ValueError, match="mapped"):
        servo_setup.calibrate_unit(
            {"left_leg": bus}, config, path, calibration_input(replies([])), lambda _: None
        )
    assert not bus.writes


def test_copied_motors_example_can_bootstrap_setup(tmp_path):
    path = tmp_path / "motors.yml"
    path.write_text(
        (servo_setup.DESCRIPTION_ROOT / "wr2" / "motors.yml.example").read_text()
    )
    bus = FakeBus()
    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["1", "q"]),
    )
    config = yaml.safe_load(path.read_text())
    assert config["boards"]["left_leg"]["port"] == "/dev/ttyACM0"
    assert len(config["motors"]) == 19
    assert {"head_pitch", "neck_yaw"}.isdisjoint(config["motors"])
    assert config["imu"]["sensor"] == "icm45686"
    assert config["spi"]["mode"] == 3 and config["spi"]["baudrate"] == 1000000
    assert not config["timing"]["qualified"]
    assert not bus.writes and not bus.closed


def test_complete_setup_maps_board_and_joint_then_moves(tmp_path, capsys):
    bus = FakeBus()
    path = tmp_path / "motors.yml"
    servo_setup.setup(
        path,
        ports=["/dev/serial/by-id/left"],
        bus_factory=lambda port: bus,
        sleep_fn=lambda _: None,
        input_fn=replies(
            ["1", "1", "1", "1", "20", "SET 20", "2", "20", "750", "q", "q"]
        ),
    )
    config = yaml.safe_load(path.read_text())
    assert config["boards"]["left_leg"]["port"] == "/dev/serial/by-id/left"
    assert config["motors"]["left_hip_pitch"]["id"] == 20
    assert config["motors"]["left_hip_pitch"]["zero_unit"] is None
    assert not config["timing"]["qualified"]
    assert config["motors"]["right_hip_pitch"]["id"] is None
    assert not path.with_suffix(".yml.bak").exists()
    assert bus.closed and not bus.loaded
    assert bus.positions == {20: 750}
    assert bus.writes == [
        ("id", 7, 20),
        ("move", 20, 500, 500),
        ("loaded", 20, True),
        ("move", 20, 750, 3000),
        ("loaded", 20, False),
    ]
    output = capsys.readouterr().out
    assert "servo ID: 7; position: 500" in output
    assert "0–1000 = 0–240°" in output


def test_continuous_move_option_shows_joint_and_repeats_without_enter(tmp_path, capsys):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    config["motors"]["left_knee_pitch"]["id"] = 13
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = FakeBus((13,))
    prompts = []
    answers = replies(["2", "13", "510", "520", "q", "q"])

    def input_fn(prompt):
        prompts.append(prompt)
        return answers(prompt)

    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=input_fn,
        sleep_fn=lambda _: None,
    )
    assert bus.positions[13] == 520 and not bus.loaded and bus.closed
    assert bus.writes == [
        ("move", 13, 500, 500),
        ("loaded", 13, True),
        ("move", 13, 510, 500),
        ("move", 13, 520, 500),
        ("loaded", 13, False),
    ]
    assert not any("Press Enter" in prompt for prompt in prompts)
    output = capsys.readouterr().out
    assert "2: Move servo" in output and "4: Move servo" not in output
    assert "left_knee_pitch (ID 13)" in output
    assert "target=510, measured=510" in output and "target=520, measured=520" in output
    assert yaml.safe_load(path.read_text()) == config


def test_continuous_move_retries_invalid_units_and_eeprom_limits():
    bus = FakeBus()
    bus.limits = (200, 900)
    servo_setup.move_servo(
        bus,
        7,
        "unassigned",
        replies(["bad", "-1", "1001", "1.5", "100", "700", "q"]),
        lambda _: None,
    )
    assert bus.positions[7] == 700 and not bus.loaded
    assert len([write for write in bus.writes if write[0] == "move"]) == 2


def test_quit_continuous_move_before_target_preserves_torque():
    bus = FakeBus()
    bus.loaded = True
    servo_setup.move_servo(bus, 7, "unassigned", replies(["q"]), lambda _: None)
    assert not bus.writes and bus.loaded


@pytest.mark.parametrize("exception", [KeyboardInterrupt, EOFError])
def test_continuous_move_interrupt_after_target_unloads(exception):
    bus = FakeBus()
    prompts = 0

    def input_fn(prompt):
        nonlocal prompts
        prompts += 1
        if prompts == 1:
            return "750"
        assert bus.positions[7] == 750 and bus.loaded
        raise exception()

    with pytest.raises(exception):
        servo_setup.move_servo(bus, 7, "unassigned", input_fn, lambda _: None)
    assert not bus.loaded


def test_continuous_move_failed_readback_unloads():
    bus = FakeBus()

    def move(sid, position, duration):
        bus.writes.append(("move", sid, position, duration))

    bus.move = move
    with pytest.raises(RuntimeError, match="verification failed"):
        servo_setup.move_servo(bus, 7, "unassigned", replies(["750"]), lambda _: None)
    assert not bus.loaded


@pytest.mark.parametrize(
    "responses",
    [
        [True],
        [None, True],
        [None, None, None, True],
        [None, None, None, None],
        [False],
        [None, False],
    ],
)
def test_torque_feedback_retries_only_missing_replies(responses, capsys):
    bus = FakeBus((23,))
    bus.positions[23], bus.voltage, bus.temperature = 526, 12.138, 34
    replies_left = iter(responses)
    reads = []

    def read_loaded(sid):
        reads.append(sid)
        return next(replies_left)

    bus.read_loaded = read_loaded
    if responses[-1] is True:
        assert servo_setup.read_position_feedback(bus, 23) == (526, 12.138, 34)
    else:
        with pytest.raises(RuntimeError, match=f"servo 23: torque_on={responses[-1]}"):
            servo_setup.read_position_feedback(bus, 23)
    assert reads == [23] * len(responses)
    assert not bus.writes
    assert capsys.readouterr().out.count("Torque read retry") == len(responses) - 1


def test_missing_torque_acknowledgements_never_repeat_enable_or_unload():
    bus = FakeBus((23,))
    states = iter([None, False, None, True, None, False])
    bus.read_loaded = lambda sid: next(states)
    servo_setup.load_at_position(bus, 23, 526)
    servo_setup.unload_servo(bus, 23)
    assert list(states) == []
    assert bus.writes == [
        ("move", 23, 526, 500),
        ("loaded", 23, True),
        ("loaded", 23, False),
    ]


@pytest.mark.parametrize(
    "positions",
    [
        [497, 494, 494, 494],  # Recorded right hip pitch, ID 20.
        [496, 486, 497, 494, 494, 494],  # One miss resets the streak.
        [None, 491, 491, 491],  # Missing position with healthy torque and power.
        [497] * 17 + [496, 491, 486],  # Final three reads of retry 3.
    ],
)
def test_settling_requires_three_consecutive_good_reads_without_reissuing_move(
    positions, capsys
):
    bus = FakeBus((20,))
    bus.loaded = True
    readings = iter(positions)
    bus.read_position = lambda sid: next(readings)
    sleeps = []
    servo_setup.apply_position_move(bus, 20, 491, 535, 528, sleeps.append)
    assert list(readings) == []
    # Missing frames are retried inside a read, without consuming a settling sample.
    count = len(positions) - positions.count(None)
    assert sleeps == pytest.approx([0.778] + [0.1] * (count - 1))
    assert bus.writes == [("move", 20, 491, 528)]
    output = capsys.readouterr().out
    assert f"target=491, measured={positions[-1]}" in output
    assert output.count("Verification retry") == (count - 1) // 5


@pytest.mark.parametrize(
    "fault", ["torque", "voltage", "temperature", "invalid_position"]
)
def test_settling_stops_immediately_on_fault_and_unloads(fault):
    bus = FakeBus()
    sleeps = []

    def wait(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            if fault == "torque":
                bus.loaded = False
            elif fault == "voltage":
                bus.voltage = 9.5
            elif fault == "temperature":
                bus.temperature = 80
            else:
                bus.positions[7] = -1

    with pytest.raises(RuntimeError, match="feedback for servo 7"):
        servo_setup.move_servo(bus, 7, "test", replies(["510"]), wait)
    assert sleeps == [0.75, 0.1]
    assert bus.writes[-1] == ("loaded", 7, False)
    assert not bus.loaded


@pytest.mark.parametrize("positions", [[506] * 20, [506, 512, 512] * 6 + [506, 506]])
def test_move_failure_diagnostics_after_three_retries(positions, capsys):
    bus = FakeBus()
    bus.loaded = True
    readings = iter(positions)
    bus.read_position = lambda sid: next(readings)
    sleeps = []
    with pytest.raises(RuntimeError, match="verification failed") as error:
        servo_setup.apply_position_move(bus, 7, 512, 508, 500, sleeps.append)
    message = str(error.value)
    assert "target=512, measured=506" in message
    assert f"position_samples={positions}" in message
    assert "stored_move=(512, 500)" in message
    assert "torque_on=True" in message
    assert "voltage_v=11.1" in message and "temperature_c=25" in message
    assert "retries=3" in message
    assert capsys.readouterr().out.count("Verification retry") == 3
    assert sleeps == [0.75] + [0.1] * 19
    assert bus.writes == [("move", 7, 512, 500)]


@pytest.mark.parametrize("diagnostic_failure", [False, True])
def test_calibration_move_failure_diagnostics_unload_without_saving(
    calibration_setup, diagnostic_failure
):
    config, path, bus = calibration_setup
    original = path.read_text()
    move = bus.move

    def blocked_move(sid, position, duration):
        move(sid, position, duration)
        if position == 512:
            bus.positions[sid] = 506

    bus.move = blocked_move
    if diagnostic_failure:

        def disconnected(sid):
            raise OSError("USB disconnected")

        bus.read_move_time = disconnected
    with pytest.raises(RuntimeError, match="target=512, measured=506") as error:
        servo_setup.calibrate_unit(
            {"left_leg": bus}, config, path, calibration_input(replies(["c 512"])), lambda _: None
        )
    assert (
        "diagnostic_error=USB disconnected" if diagnostic_failure else "stored_move=(512, 500)"
    ) in str(error.value)
    assert path.read_text() == original and not bus.loaded


def test_continuous_move_reports_measured_unit_not_requested_unit(capsys):
    bus = FakeBus()

    def move(sid, position, duration):
        bus.positions[sid] = position - 2 if position == 700 else position

    bus.move = move
    servo_setup.move_servo(bus, 7, "unassigned", replies(["700", "q"]), lambda _: None)
    assert "target=700, measured=698, error=-2 units" in capsys.readouterr().out
    assert bus.positions[7] == 698 and not bus.loaded


def test_continuous_move_allows_multiple_servos_and_moves_only_selected_id():
    bus = FakeBus((7, 8))
    servo_setup.move_servo(bus, 7, "unassigned", replies(["750", "q"]), lambda _: None)
    assert bus.positions == {7: 750, 8: 500}
    assert all(write[1] == 7 for write in bus.writes)


def test_continuous_move_health_failure_after_target_unloads():
    bus = FakeBus()
    prompts = 0

    def input_fn(prompt):
        nonlocal prompts
        prompts += 1
        if prompts == 1:
            return "510"
        bus.temperature = 80
        return "520"

    with pytest.raises(RuntimeError, match="health does not permit"):
        servo_setup.move_servo(bus, 7, "unassigned", input_fn, lambda _: None)
    assert bus.positions[7] == 510 and not bus.loaded


@pytest.mark.parametrize("ids", [(), (1, 2)])
def test_zero_or_multiple_servos_reject_id_update_before_any_write(
    tmp_path, ids, capsys
):
    bus = FakeBus(ids)
    path = tmp_path / "motors.yml"
    servo_setup.setup(
        path,
        ports=["/dev/ttyUSB0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["1", "1", "1", "q"]),
    )
    assert not bus.writes and bus.closed
    assert "Expected exactly one" in capsys.readouterr().out
    assert (
        yaml.safe_load(path.read_text())["motors"]
        == yaml.safe_load(servo_setup.TEMPLATE.read_text())["motors"]
    )


def test_cancelled_board_selection_precedes_servo_access(tmp_path):
    def forbidden(port):
        pytest.fail("Opened servo bus before board selection")

    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyUSB0"
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    original = path.read_text()
    with pytest.raises(KeyboardInterrupt, match="Cancelled"):
        servo_setup.setup(
            path,
            ports=["/dev/ttyUSB0"],
            bus_factory=forbidden,
            input_fn=replies(["1", "q"]),
        )
    assert path.read_text() == original


def test_no_usb_ports_does_not_write_configuration(tmp_path):
    with pytest.raises(RuntimeError, match="No USB"):
        servo_setup.setup(tmp_path / "motors.yml", ports=[])
    assert not (tmp_path / "motors.yml").exists()


@pytest.mark.parametrize("use_alias", [False, True])
def test_named_port_reuses_mapping_without_assignment_prompt(tmp_path, use_alias, capsys):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    device = tmp_path / "ttyACM0"
    device.touch()
    port = device
    if use_alias:
        port = tmp_path / "usb-board"
        port.symlink_to(device)
    config["boards"]["left_leg"]["port"] = str(device)
    config["timing"]["qualified"] = True
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = FakeBus()
    prompts = []
    answers = replies(["q"])

    def input_fn(prompt):
        prompts.append(prompt)
        assert "Assign this port" not in prompt
        assert "Select board port" not in prompt
        assert not prompt.startswith("Use ")
        return answers(prompt)

    servo_setup.setup(
        path, ports=[str(port)], bus_factory=lambda port: bus, input_fn=input_fn
    )
    assert not any("Assign this port" in prompt for prompt in prompts)
    assert yaml.safe_load(path.read_text()) == config
    assert not bus.writes and not bus.closed
    assert "Available USB board ports" not in capsys.readouterr().out


def test_reassign_board_port_is_saved_and_used_by_joint_menu(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    config["timing"]["qualified"] = True
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = FakeBus()
    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["3", "1", "2", "1", "1", "1", "20", "SET 20", "q"]),
        sleep_fn=lambda _: None,
    )
    saved = yaml.safe_load(path.read_text())
    assert saved["boards"]["right_leg"]["port"] == "/dev/ttyACM0"
    assert saved["boards"]["left_leg"]["port"] is None
    assert (
        saved["boards"]["left_leg"]["joints"] == config["boards"]["left_leg"]["joints"]
    )
    assert saved["motors"]["right_hip_pitch"]["id"] == 20
    assert saved["motors"]["left_hip_pitch"]["id"] is None
    assert not saved["timing"]["qualified"]
    assert bus.closed and bus.writes == [("id", 7, 20)]
    # A cleared old role must not break discovery when this file is reopened.
    next_bus = FakeBus((20,))
    servo_setup.setup(
        path,
        ports=["/dev/ttyACM0"],
        bus_factory=lambda port: next_bus,
        input_fn=replies(["q"]),
    )
    assert not next_bus.writes and not next_bus.closed


def test_cancel_board_reassignment_preserves_saved_mapping(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["boards"]["left_leg"]["port"] = "/dev/ttyACM0"
    config["timing"]["qualified"] = True
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = FakeBus()
    with pytest.raises(KeyboardInterrupt):
        servo_setup.setup(
            path,
            ports=["/dev/ttyACM0"],
            bus_factory=lambda port: bus,
            input_fn=replies(["3", "1", "q"]),
        )
    assert yaml.safe_load(path.read_text()) == config
    assert not bus.writes and not bus.closed


@pytest.mark.parametrize("target", [-1, 1001, 1.5])
def test_invalid_position_is_rejected_before_writes(target):
    bus = FakeBus()
    with pytest.raises(ValueError, match="integer"):
        servo_setup.prepare_position_move(bus, 7, target)
    assert not bus.writes


@pytest.mark.parametrize("target", [0, 1000])
def test_position_endpoints_are_legal_and_unloaded(target):
    bus = FakeBus()
    servo_setup.move_servo(
        bus, 7, "unassigned", replies([str(target), "q"]), lambda _: None
    )
    assert bus.positions[7] == target
    assert not bus.loaded
    assert ("move", 7, target, 6000) in bus.writes


@pytest.mark.parametrize(
    "limits,mode,voltage,temperature",
    [
        ((100, 900), (0, 0), 11.1, 25),
        ((0, 1000), (1, 0), 11.1, 25),
        ((0, 1000), (0, 0), 9.0, 25),
        ((0, 1000), (0, 0), 11.1, 80),
    ],
)
def test_servo_specific_limits_and_health_prevent_motion(
    limits, mode, voltage, temperature
):
    bus = FakeBus()
    bus.limits, bus.mode, bus.voltage, bus.temperature = (
        limits,
        mode,
        voltage,
        temperature,
    )
    with pytest.raises((ValueError, RuntimeError)):
        servo_setup.prepare_position_move(bus, 7, 0)
    assert not bus.writes


def test_id_zero_is_valid_and_old_id_disappears():
    bus = FakeBus()
    assert servo_setup.change_id(bus, 7, 0, lambda _: None) == 0
    assert bus.positions == {0: 500}
    assert bus.writes == [("id", 7, 0)]


def test_failed_id_verification_stops():
    bus = FakeBus()
    bus.write_id = lambda old, new: None
    with pytest.raises(RuntimeError, match="verification failed"):
        servo_setup.change_id(bus, 7, 100, lambda _: None)
    assert not bus.writes


def test_duplicate_joint_id_does_not_change_hardware(tmp_path):
    config = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    config["motors"]["right_hip_pitch"]["id"] = 20
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    bus = FakeBus()
    servo_setup.setup(
        path,
        ports=["/dev/ttyUSB0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["1", "1", "1", "1", "20", "q"]),
    )
    assert not bus.writes and bus.closed
    assert yaml.safe_load(path.read_text())["motors"]["right_hip_pitch"]["id"] == 20


def test_id_change_cancelled_before_writes(tmp_path):
    bus = FakeBus()
    servo_setup.setup(
        tmp_path / "motors.yml",
        ports=["/dev/ttyUSB0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["1", "1", "1", "1", "20", "n", "q"]),
    )
    assert not bus.writes


def test_unstable_id_inventory_is_rejected():
    bus = FakeBus((1,))
    count = 0

    def read(sid):
        nonlocal count
        if sid == 1:
            count += 1
            return 1 if count == 1 else None
        return None

    bus.read_id = read
    with pytest.raises(RuntimeError, match="inventory changed"):
        servo_setup.detect_single_servo_id(bus)


def test_usb_enumeration_uses_stable_paths_and_deduplicates(tmp_path, monkeypatch):
    from serial.tools import list_ports

    by_id, by_path = tmp_path / "by-id", tmp_path / "by-path"
    by_id.mkdir()
    by_path.mkdir()
    device = tmp_path / "ttyUSB0"
    device.touch()
    stable = by_id / "usb-serial"
    stable.symlink_to(device)
    (by_path / "usb-port").symlink_to(device)
    usb = SimpleNamespace(device=str(device), vid=1234, hwid="USB", serial_number="123")
    bt = SimpleNamespace(
        device="/dev/bluetooth", vid=None, hwid="BLUETOOTH", serial_number=None
    )
    monkeypatch.setattr(list_ports, "comports", lambda: [usb, usb, bt])
    real_path = Path

    def fake_path(value):
        return {"/dev/serial/by-id": by_id, "/dev/serial/by-path": by_path}.get(
            str(value), real_path(value)
        )

    monkeypatch.setattr(servo_setup, "Path", fake_path)
    assert servo_setup.detect_usb_serial_ports() == [str(stable)]
    usb.serial_number = None
    assert servo_setup.detect_usb_serial_ports() == [str(by_path / "usb-port")]


def test_signed_position_and_id_write_protocol():
    class Transport:
        writes = []

        def write(self, packet):
            self.writes.append(packet)

        def reset_input_buffer(self):
            pass

        def read_available(self, **kwargs):
            request = parse_packets(self.writes[-1])[0]
            if request.command == 14:
                return build_packet(0, 14, [0]) if request.servo_id == 0 else b""
            return build_packet(7, 28, [255, 255])

    transport = Transport()
    bus = Htd45hBus(transport)
    assert bus.read_position(7) == -1
    bus.write_id(7, 0, sleep_fn=lambda _: None)
    packet = parse_packets(transport.writes[1])[0]
    assert packet.servo_id == 7 and packet.command == 13 and packet.params == (0,)
    count = len(transport.writes)
    for old, new in [(7, -1), (7, 254), (254, 7)]:
        with pytest.raises(ValueError):
            bus.write_id(old, new)
    assert len(transport.writes) == count


@pytest.mark.parametrize("params,expected", [([0, 2, 244, 1], (512, 500)), ([0, 2], None)])
def test_read_move_time_reports_stored_command(params, expected):
    class Transport:
        def write(self, packet):
            request = parse_packets(packet)[0]
            assert request.servo_id == 7 and request.command == 2
            assert not request.params

        def reset_input_buffer(self):
            pass

        def read_available(self, **kwargs):
            return build_packet(7, 2, params)

    assert Htd45hBus(Transport()).read_move_time(7) == expected
