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


def replies(values):
    values = iter(values)
    return lambda prompt: next(values)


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
        input_fn=replies(["1", "1", "y", "q"]),
    )
    config = yaml.safe_load(path.read_text())
    assert config["boards"]["left_leg"]["port"] == "/dev/ttyACM0"
    assert len(config["motors"]) == 21
    assert config["spi"]["sampling_hz"] == 50
    assert not config["timing"]["qualified"]
    assert not bus.writes and bus.closed


def test_complete_setup_maps_board_and_joint_then_moves(tmp_path, capsys):
    bus = FakeBus()
    path = tmp_path / "motors.yml"
    servo_setup.setup(
        path,
        ports=["/dev/serial/by-id/left"],
        bus_factory=lambda port: bus,
        sleep_fn=lambda _: None,
        input_fn=replies(
            ["1", "1", "y", "1", "1", "20", "SET 20", "2", "750", "", "q"]
        ),
    )
    config = yaml.safe_load(path.read_text())
    assert config["boards"]["left_leg"]["port"] == "/dev/serial/by-id/left"
    assert config["motors"]["left_hip_pitch"]["id"] == 20
    assert not config["motors"]["left_hip_pitch"]["calibrated"]
    assert not config["timing"]["qualified"]
    assert config["motors"]["right_hip_pitch"]["id"] is None
    assert path.with_suffix(".yml.bak").exists()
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
    answers = replies(["1", "y", "4", "510", "520", "q", "q"])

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


def test_continuous_move_reports_measured_unit_not_requested_unit(capsys):
    bus = FakeBus()

    def move(sid, position, duration):
        bus.positions[sid] = position - 2 if position == 700 else position

    bus.move = move
    servo_setup.move_servo(bus, 7, "unassigned", replies(["700", "q"]), lambda _: None)
    assert "target=700, measured=698, error=-2 units" in capsys.readouterr().out
    assert bus.positions[7] == 698 and not bus.loaded


def test_continuous_move_rejects_multiple_servos_before_motion():
    bus = FakeBus((7, 8))
    with pytest.raises(RuntimeError, match="exactly one"):
        servo_setup.move_servo(bus, 7, "unassigned", replies([]), lambda _: None)
    assert not bus.writes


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
def test_zero_or_multiple_servos_error_before_any_write(tmp_path, ids):
    bus = FakeBus(ids)
    path = tmp_path / "motors.yml"
    with pytest.raises(RuntimeError, match="exactly one"):
        servo_setup.setup(
            path,
            ports=["/dev/ttyUSB0"],
            bus_factory=lambda port: bus,
            input_fn=replies(["1", "1", "y"]),
        )
    assert not bus.writes and bus.closed
    assert not path.exists()


def test_board_confirmation_precedes_servo_access(tmp_path):
    def forbidden(port):
        pytest.fail("Opened servo bus before board confirmation")

    with pytest.raises(KeyboardInterrupt, match="selection cancelled"):
        servo_setup.setup(
            tmp_path / "motors.yml",
            ports=["/dev/ttyUSB0"],
            bus_factory=forbidden,
            input_fn=replies(["1", "1", "n"]),
        )
    assert not (tmp_path / "motors.yml").exists()


def test_no_usb_ports_does_not_write_configuration(tmp_path):
    with pytest.raises(RuntimeError, match="No USB"):
        servo_setup.setup(tmp_path / "motors.yml", ports=[])
    assert not (tmp_path / "motors.yml").exists()


@pytest.mark.parametrize("use_alias", [False, True])
def test_named_port_reuses_mapping_without_assignment_prompt(tmp_path, use_alias):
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
    answers = replies(["1", "y", "q"])

    def input_fn(prompt):
        prompts.append(prompt)
        assert "Assign this port" not in prompt
        return answers(prompt)

    servo_setup.setup(
        path, ports=[str(port)], bus_factory=lambda port: bus, input_fn=input_fn
    )
    assert not any("Assign this port" in prompt for prompt in prompts)
    assert yaml.safe_load(path.read_text()) == config
    assert not bus.writes and bus.closed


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
        input_fn=replies(["1", "y", "3", "2", "1", "1", "20", "SET 20", "q"]),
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
        input_fn=replies(["1", "y", "q"]),
    )
    assert not next_bus.writes and next_bus.closed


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
            input_fn=replies(["1", "y", "3", "q"]),
        )
    assert yaml.safe_load(path.read_text()) == config
    assert not bus.writes and bus.closed


@pytest.mark.parametrize("target", [-1, 1001, 1.5])
def test_invalid_position_is_rejected_before_writes(target):
    bus = FakeBus()
    with pytest.raises(ValueError, match="integer"):
        servo_setup.set_position(bus, 7, target, replies([]), lambda _: None)
    assert not bus.writes


@pytest.mark.parametrize("target", [0, 1000])
def test_position_endpoints_are_legal_and_unloaded(target):
    bus = FakeBus()
    servo_setup.set_position(bus, 7, target, replies([""]), lambda _: None)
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
        servo_setup.set_position(bus, 7, 0, replies([]), lambda _: None)
    assert not bus.writes


@pytest.mark.parametrize("exception", [KeyboardInterrupt, EOFError])
def test_interrupt_after_move_unloads(exception):
    bus = FakeBus()

    def input_fn(prompt):
        assert bus.positions[7] == 750
        raise exception()

    with pytest.raises(exception):
        servo_setup.set_position(bus, 7, 750, input_fn, lambda _: None)
    assert not bus.loaded


def test_failed_motion_readback_unloads():
    bus = FakeBus()

    def move(sid, position, duration):
        bus.writes.append(("move", sid, position, duration))

    bus.move = move
    with pytest.raises(RuntimeError, match="verification failed"):
        servo_setup.set_position(bus, 7, 750, replies([]), lambda _: None)
    assert not bus.loaded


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
        input_fn=replies(["1", "1", "y", "1", "1", "20", "q"]),
    )
    assert not bus.writes and bus.closed
    assert yaml.safe_load(path.read_text())["motors"]["right_hip_pitch"]["id"] == 20


def test_id_change_cancelled_before_writes(tmp_path):
    bus = FakeBus()
    servo_setup.setup(
        tmp_path / "motors.yml",
        ports=["/dev/ttyUSB0"],
        bus_factory=lambda port: bus,
        input_fn=replies(["1", "1", "y", "1", "1", "20", "n", "q"]),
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
            return build_packet(7, 28, [255, 255])

    transport = Transport()
    bus = Htd45hBus(transport)
    assert bus.read_position(7) == -1
    bus.write_id(7, 0)
    packet = parse_packets(transport.writes[-1])[0]
    assert packet.servo_id == 7 and packet.command == 13 and packet.params == (0,)
    count = len(transport.writes)
    for old, new in [(7, -1), (7, 254), (254, 7)]:
        with pytest.raises(ValueError):
            bus.write_id(old, new)
    assert len(transport.writes) == count
