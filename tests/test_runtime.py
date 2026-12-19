"""Runtime parity and physical-I/O failure checks without a robot attached."""

from dataclasses import replace
import json
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from wr2.actuation.servo_worker import ServoCalibration, ServoWorker
from wr2.policies.bundle import LAYOUT, PolicyBundle, PolicyContract, file_sha256
from wr2.policies.run_policy import MockBackend, SessionLog, run_trial
from wr2.policies.walk import WalkPolicy
from wr2.sensing.bno085 import ImuReading, SpiSensor, packet_prefix
from wr2.sim.interface import RobotObservation
from wr2.sim.real_world import HardwareBuild, RealWorld
from wr2.sim.robot import RobotDescription


@pytest.fixture
def contract():
    robot = RobotDescription.load(include_local_calibration=False)
    actuator = robot.config["actuators"]["htd45hServo"]
    c = PolicyContract(
        LAYOUT,
        robot.actuator_names,
        tuple(int(i) for i in robot.active_actuator_indices()),
        tuple(float(v) for v in robot.home_position_rad),
        tuple(float(v) for v in robot.home_position_rad),
        tuple(float(v) for v in robot.lower_limit_rad),
        tuple(float(v) for v in robot.upper_limit_rad),
        0.02,
        0.8306033601851704,
        0.6,
        15,
        True,
        1,
        0.25,
        (-0.08, -0.08, -0.6),
        (0.16, 0.08, 0.6),
        actuator["command_resolution_rad"],
        27 * actuator["command_resolution_rad"],
        robot.imu_sensor_to_torso_quat_wxyz,
        80.0,
        (9.6, 12.6),
        file_sha256(robot.directory / "wr2_mjx.xml"),
    )
    c.validate()
    return c


class Actor:
    def __init__(self):
        self.index = 0

    def predict(self, observation):
        self.index += 1
        return np.full(12, self.index * 0.03, dtype=np.float32)


class Log:
    def __init__(self):
        self.records = []

    def emit(self, record):
        self.records.append(record)


def test_runtime_imports_do_not_load_training_or_gpio():
    code = "import sys; import wr2.policies.run_policy; assert not any(x in sys.modules for x in ('jax', 'torch', 'mujoco', 'RPi.GPIO', 'spidev'))"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_paper_history_and_targets_match_native_transitions(contract):
    import jax
    import jax.numpy as jp
    from wr2.locomotion.configs import load_training_config
    from wr2.locomotion.walking_env import WR2WalkingEnv
    from wr2.reference.paper_walk import PaperWalkReference

    cfg = load_training_config(
        Path(__file__).resolve().parents[1]
        / "wr2/locomotion/configs/ppo_walking_cad20261127.yaml"
    )
    nominal = replace(
        cfg.environment,
        command_resample_steps=10000,
        randomization=replace(cfg.environment.randomization, enabled=False),
    )

    def reference(model, **kwargs):
        return PaperWalkReference(model, **kwargs, command_vectors=[[0, 0, 0]])

    with patch("wr2.locomotion.walking_env.PaperWalkReference", reference):
        env = WR2WalkingEnv(nominal, add_observation_noise=False)
    contract = replace(
        contract,
        observation_home_rad=tuple(np.asarray(env._home_ctrl)),
        action_center_rad=tuple(np.asarray(env._action_center)),
        command_lower=tuple(
            v[0]
            for v in (
                nominal.command_forward_range_m_s,
                nominal.command_lateral_range_m_s,
                nominal.command_yaw_range_rad_s,
            )
        ),
        command_upper=tuple(
            v[1]
            for v in (
                nominal.command_forward_range_m_s,
                nominal.command_lateral_range_m_s,
                nominal.command_yaw_range_rad_s,
            )
        ),
    )
    policy = WalkPolicy(contract, Actor(), action_delay_steps=1)
    command = np.asarray([0.05, 0, 0.1], dtype=np.float32)
    state = jax.jit(env.reset)(jax.random.PRNGKey(3), jp.asarray(command))
    step = jax.jit(env.step)
    for i in range(7):
        pipeline = state.pipeline_state
        quat, angular, _, _ = env._kinematic_observation(pipeline)
        observation = RobotObservation(
            i * 0.02,
            np.asarray(pipeline.q[env._joint_qpos_indices]),
            np.asarray(pipeline.qd[env._joint_qvel_indices]),
            np.asarray(quat),
            np.asarray(angular),
        )
        target, values = policy.step(observation, command)
        np.testing.assert_allclose(
            values["actor_input"], state.obs["state"], atol=3e-6, rtol=2e-6
        )
        state = step(state, jp.asarray(values["action"]))
        assert not bool(state.done)
        np.testing.assert_allclose(target, state.info["last_applied_target"], atol=3e-7)


def test_action_center_is_separate_and_targets_are_slew_limited(contract):
    center = np.asarray(contract.action_center_rad).copy()
    center[contract.active_indices[0]] += 0.4
    c = replace(contract, action_center_rad=tuple(center))
    policy = WalkPolicy(c, Actor(), action_delay_steps=0)
    backend = MockBackend(c)
    before = policy.previous_target.copy()
    target, values = policy.step(backend.read(), [0, 0, 0])
    assert np.max(abs(target - before)) <= c.max_target_step_rad + 1e-7
    assert (
        values["requested_rad"][c.active_indices[0]]
        != c.observation_home_rad[c.active_indices[0]]
    )
    policy.reset()
    assert not policy.history.any()
    assert policy.step_index == 0


@pytest.mark.parametrize("action", [np.full(12, np.nan), np.ones(1)])
def test_invalid_actions_never_become_targets(contract, action):
    actor = SimpleNamespace(predict=lambda observation: action)
    policy = WalkPolicy(contract, actor, action_delay_steps=0)
    with pytest.raises(ValueError):
        policy.step(MockBackend(contract).read(), [0, 0, 0])


def test_sensor_freshness_uses_reports_and_keeps_gyro_quaternion_ages_separate():
    sensor = SpiSensor({})

    def report(kind, sequence, values):
        return bytes([kind, sequence, 3, 0]) + struct.pack(
            "<" + "h" * len(values), *values
        )

    quat = report(8, 0, [0, 0, 0, 16384])
    gyro = report(2, 0, [0, 0, 0])
    sensor.handle_packet(3, 0, bytes([0xFB, 0, 0, 0, 0]) + quat + gyro, 1.0)
    reading = sensor.sample([1, 0, 0, 0])
    assert reading.quaternion_time_s == reading.gyro_time_s == 1
    sensor.handle_packet(3, 1, report(8, 1, [0, 0, 0, 16384]), 2.0)
    reading = sensor.sample([1, 0, 0, 0])
    assert reading.quaternion_time_s == 2 and reading.gyro_time_s == 1
    sensor.handle_packet(3, 2, report(8, 1, [0, 0, 0, 16384]), 3.0)
    assert sensor.sample([1, 0, 0, 0]).quaternion_time_s == 2
    np.testing.assert_array_equal(reading.quaternion, [1, 0, 0, 0])
    with pytest.raises(ValueError, match="Truncated"):
        sensor.handle_packet(3, 3, bytes([8, 3]), 4.0)


def test_spi_header_tolerance_and_truncation():
    header = struct.pack("<HBB", 16, 3, 7)
    assert packet_prefix(b"\0\0" + header, 2) == (3, 7, b"", 12)
    assert packet_prefix(header + b"ab", 2) == (3, 7, b"ab", 10)
    with pytest.raises(ValueError):
        packet_prefix(b"\xff" * 6, 2)


class Bus:
    def __init__(self):
        self.loaded = False
        self.calls = []

    def record(self, name, *values):
        self.calls.append((name, threading.get_ident(), values))

    def move(self, *values):
        self.record("move", *values)

    def set_loaded(self, sid, loaded):
        self.record("load", sid, loaded)
        self.loaded = loaded

    def read_loaded(self, sid):
        return self.loaded

    def read_position(self, sid):
        time.sleep(0.001)
        return 500

    def read_voltage_v(self, sid):
        return 11.1

    def read_temperature_c(self, sid):
        return 25

    def close(self):
        self.record("close")


def test_bus_watchdog_unloads_without_a_running_policy():
    bus = Bus()
    motor = ServoCalibration("test", 1, 1, 500)
    worker = ServoWorker(
        "test",
        bus,
        [motor],
        command_timeout_s=0.03,
        health_interval_s=0.01,
        move_time_ms=20,
    )
    worker.start()
    worker.arm([500])
    assert worker.arm_done.wait(1)
    worker.thread.join(1)
    assert worker.error == "Command watchdog expired"
    assert not bus.loaded
    assert all(call[1] == worker.thread.ident for call in bus.calls)
    assert any(call[0] == "load" and call[2] == (1, False) for call in bus.calls)


def test_read_only_worker_leaves_torque_unchanged():
    bus = Bus()
    bus.loaded = True
    worker = ServoWorker(
        "test",
        bus,
        [ServoCalibration("test", 1, 1, 500)],
        command_timeout_s=0.1,
        health_interval_s=0.01,
        move_time_ms=20,
    )
    worker.start()
    time.sleep(0.01)
    worker.stop()
    worker.join()
    assert bus.loaded
    assert not any(call[0] in ("move", "load") for call in bus.calls)


def test_bus_replaces_pending_targets_and_reports_unverified_unload():
    entered, release, delivered = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    class PausedBus(Bus):
        def read_position(self, sid):
            entered.set()
            assert release.wait(1)
            return 500

        def move(self, sid, value, duration):
            super().move(sid, value, duration)
            if value == 709:
                delivered.set()

    bus = PausedBus()
    worker = ServoWorker(
        "test",
        bus,
        [ServoCalibration("test", 1, 1, 500)],
        command_timeout_s=0.5,
        health_interval_s=0.01,
        move_time_ms=20,
    )
    worker.arm([500])
    worker.start()
    try:
        assert worker.arm_done.wait(1) and entered.wait(1)
        for value in range(700, 710):
            worker.submit([value])
        assert worker.snapshot()["replaced_targets"] == 9
        release.set()
        assert delivered.wait(1)
    finally:
        release.set()
        worker.stop()
        worker.join()
    moves = [call[2][1] for call in bus.calls if call[0] == "move"]
    assert moves == [500, 709]

    bus = Bus()
    bus.read_loaded = lambda sid: True
    worker = ServoWorker(
        "test",
        bus,
        [ServoCalibration("test", 1, 1, 500)],
        command_timeout_s=0.5,
        health_interval_s=0.01,
        move_time_ms=20,
    )
    worker.arm([500])
    worker.start()
    assert worker.arm_done.wait(1)
    worker.stop()
    with pytest.raises(RuntimeError, match="Unload unverified"):
        worker.join()


def test_encoder_velocity_uses_actual_sample_interval():
    worker = ServoWorker(
        "test",
        Bus(),
        [ServoCalibration("test", 1, 1, 500)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.record_position(0, 500, 10.0)
    worker.record_position(0, 506, 10.06)
    assert worker.snapshot()["velocity_units_s"][0] == pytest.approx(100)


@pytest.mark.parametrize("direction", [-1, 1])
def test_electrical_rounding_respects_physical_joint_limits(direction):
    motor = ServoCalibration("test", 1, direction, 500.25)
    for position in (-0.133, 0.187):
        units = motor.safe_units(position, 0.0041887902, -0.133, 0.187)
        delivered = motor.radians(units, 0.0041887902)
        assert -0.133 <= delivered <= 0.187
        assert abs(delivered - position) <= 0.0041887902


def make_hardware(contract, direction=1):
    groups = {"left_leg": [], "right_leg": [], "upper_body": []}
    motors = {}
    for i, name in enumerate(contract.actuator_names):
        group = (
            ("left_leg" if name.startswith("left_") else "right_leg")
            if i in contract.active_indices
            else "upper_body"
        )
        midpoint = (contract.lower_rad[i] + contract.upper_rad[i]) / 2
        zero_unit = 500 - direction * midpoint / contract.command_resolution_rad
        groups[group].append(ServoCalibration(name, i + 1, direction, zero_unit))
        motors[name] = {
            "id": i + 1,
            "zero_unit": zero_unit,
        }
    config = {
        "schema_version": 1,
        "direction": direction,
        "motors": motors,
        "boards": {
            role: {
                "port": f"/dev/serial/by-id/{role}",
                "joints": [m.name for m in entries],
            }
            for role, entries in groups.items()
        },
        "timing": {
            "qualified": True,
            "command_timeout_s": 0.1,
            "max_imu_age_s": 0.1,
            "max_health_age_s": 3.0,
            "health_poll_interval_s": 1.0,
            "max_cycle_overrun_s": 0.005,
            "max_tilt_rad": 0.5,
            "max_position_age_s": dict.fromkeys(groups, 0.1),
        },
        "spi": {
            "cs_pin": 8,
            "int_pin": 17,
            "reset_pin": 27,
            "wake_pin": 25,
            "baudrate": 50000,
            "read_skip_bytes": 2,
            "sampling_hz": 50,
        },
    }
    return HardwareBuild(
        config, {role: tuple(entries) for role, entries in groups.items()}, True
    )


def test_icm_hardware_build_and_arming_require_measured_calibration(contract, tmp_path):
    import yaml
    from wr2.sensing.icm45686 import DEFAULT_SPI
    from wr2.sensing.icm45686_imu import Icm45686Worker

    config = make_hardware(contract).config
    config["spi"] = dict(DEFAULT_SPI)
    config["imu"] = {"sensor": "icm45686", "axis_map": None}
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    build = HardwareBuild.load(path, contract)
    backend = RealWorld(contract, build, workers={})
    assert isinstance(backend.imu, Icm45686Worker)
    with pytest.raises(ValueError, match="calibration"):
        backend.arm()
    config["imu"]["calibration"] = {"gyro_bias_rad_s": [0, 0, 0], "accel_bias_m_s2": [0, 0, 0], "accel_scale": [1, 1, 1]}
    with pytest.raises(ValueError, match="robot axes"):
        backend.arm()
    config["imu"]["axis_map"] = ["+Z", "-X", "-Y"]
    unqualified = HardwareBuild(config, build.boards, False)
    with pytest.raises(ValueError, match="timing"):
        RealWorld(contract, unqualified, workers={}).arm()
    config["imu"]["calibration"]["accel_scale"] = [np.nan, 1, 1]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="accel_scale"):
        HardwareBuild.load(path, contract)


def test_icm_runtime_rejects_old_feedback_even_with_permissive_build_limit(contract):
    from wr2.sensing.icm45686 import DEFAULT_SPI

    build = make_hardware(contract)
    build.config["spi"] = dict(DEFAULT_SPI)
    build.config["imu"] = {"sensor": "icm45686"}
    now = time.monotonic()
    reading = ImuReading(np.array([1, 0, 0, 0]), np.zeros(3), now - .075, now - .075)
    backend = RealWorld(contract, build, workers={}, imu=SimpleNamespace(read=lambda: reading))
    with pytest.raises(RuntimeError, match="Stale IMU"):
        backend.read()


def test_hardware_build_rejects_missing_and_duplicate_mapping(contract, tmp_path):
    import yaml

    build = make_hardware(contract)
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(build.config))
    assert len(HardwareBuild.load(path, contract).boards) == 3
    build.config["motors"][contract.actuator_names[1]]["id"] = 1
    path.write_text(yaml.safe_dump(build.config))
    with pytest.raises(ValueError, match="duplicate"):
        HardwareBuild.load(path, contract)


def test_hardware_build_rejects_left_handed_imu_calibration(contract, tmp_path):
    import yaml

    config = make_hardware(contract).config
    config["imu"] = {"axis_map": ["+X", "+Y", "-Z"]}
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="right-handed"):
        HardwareBuild.load(path, contract)


@pytest.mark.parametrize(
    "zero", [None, "missing", float("nan"), float("inf"), -1, 1001, True]
)
def test_runtime_requires_valid_zero_units_without_calibrated_flag(
    contract, tmp_path, zero
):
    import yaml

    config = make_hardware(contract).config
    if zero == "missing":
        config["motors"]["left_knee_pitch"].pop("zero_unit")
    else:
        config["motors"]["left_knee_pitch"]["zero_unit"] = zero
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="zero_unit"):
        HardwareBuild.load(path, contract)


def test_zero_unit_zero_is_a_valid_calibration(contract, tmp_path):
    import yaml

    config = make_hardware(contract, direction=-1).config
    config["motors"]["left_knee_pitch"]["zero_unit"] = 0
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    build = HardwareBuild.load(path, contract)
    knee = next(m for m in build.boards["left_leg"] if m.name == "left_knee_pitch")
    assert knee.radians(0, contract.command_resolution_rad) == 0


@pytest.mark.parametrize("direction", [-1, 1])
def test_global_direction_applies_to_all_commands_and_feedback(
    contract, tmp_path, direction
):
    import yaml

    config = make_hardware(contract, direction).config
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    build = HardwareBuild.load(path, contract)

    class Worker:
        def __init__(self, motors):
            self.motors = motors
            self.position = np.full(len(motors), 500)

        def submit(self, units):
            self.position = np.asarray(units)

        def snapshot(self):
            now = time.monotonic()
            n = len(self.motors)
            return {
                "position_units": self.position.copy(),
                "velocity_units_s": np.full(n, direction * 50.0),
                "position_time_s": np.full(n, now - 0.001),
                "health": np.tile([25.0, 11.1, 1.0], (n, 1)),
                "health_time_s": np.full((n, 3), now - 0.001),
            }

    workers = {role: Worker(motors) for role, motors in build.boards.items()}

    def imu_read():
        now = time.monotonic()
        return ImuReading(
            np.array([1, 0, 0, 0], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            now - 0.001,
            now - 0.001,
        )

    backend = RealWorld(
        contract, build, workers=workers, imu=SimpleNamespace(read=imu_read)
    )
    backend.armed = True
    target = np.asarray(
        [
            direction
            * (500 - config["motors"][name]["zero_unit"])
            * contract.command_resolution_rad
            + 10 * contract.command_resolution_rad
            for name in contract.actuator_names
        ],
        dtype=np.float32,
    )
    backend.write_joint_targets(target)
    for worker in workers.values():
        assert all(motor.direction == direction for motor in worker.motors)
        np.testing.assert_array_equal(worker.position, 500 + direction * 10)
    observation = backend.read()
    np.testing.assert_allclose(observation.joint_position_rad, target, atol=2e-7)
    np.testing.assert_allclose(
        observation.joint_velocity_rad_s,
        50 * contract.command_resolution_rad,
        atol=2e-8,
    )


@pytest.mark.parametrize("direction", [None, 0, 2, True, 1.0, "missing"])
def test_global_direction_must_be_measured_and_valid(contract, tmp_path, direction):
    import yaml

    config = make_hardware(contract).config
    if direction == "missing":
        config.pop("direction")
    else:
        config["direction"] = direction
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="shared.*direction"):
        HardwareBuild.load(path, contract)


def test_per_servo_direction_override_is_rejected(contract, tmp_path):
    import yaml

    config = make_hardware(contract).config
    config["motors"]["left_knee_pitch"]["direction"] = -1
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="shared.*direction"):
        HardwareBuild.load(path, contract)


def test_hardware_stale_feedback_and_inclusive_temperature_stop(contract):
    build = make_hardware(contract)

    def snapshot(n, temperature=25, stale=False):
        now = time.monotonic()
        return {
            "position_units": np.full(n, 500.0),
            "velocity_units_s": np.zeros(n),
            "position_time_s": np.full(n, now - (1 if stale else 0.001)),
            "health": np.tile([temperature, 11.1, 1], (n, 1)),
            "health_time_s": np.full((n, 3), now - 0.001),
        }

    workers = {
        role: SimpleNamespace(
            motors=entries, snapshot=lambda n=len(entries): snapshot(n)
        )
        for role, entries in build.boards.items()
    }

    def imu_read():
        now = time.monotonic()
        return ImuReading(
            np.array([1, 0, 0, 0], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            now - 0.001,
            now - 0.001,
        )

    backend = RealWorld(
        contract, build, workers=workers, imu=SimpleNamespace(read=imu_read)
    )
    backend.read().validate(21)
    workers["left_leg"].snapshot = lambda: snapshot(6, stale=True)
    with pytest.raises(RuntimeError, match="Stale encoder"):
        backend.read()
    workers["left_leg"].snapshot = lambda: snapshot(6, temperature=80)
    with pytest.raises(RuntimeError, match="temperature shutdown"):
        backend.read()


def test_three_bus_runner_starts_and_unloads_all_bus_owners(contract):
    build = make_hardware(contract)
    buses = {role: Bus() for role in build.boards}
    workers = {
        role: ServoWorker(
            role,
            buses[role],
            motors,
            command_timeout_s=0.1,
            health_interval_s=0.02,
            move_time_ms=20,
        )
        for role, motors in build.boards.items()
    }

    def imu_read():
        now = time.monotonic()
        return ImuReading(
            np.array([1, 0, 0, 0], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            now - 0.001,
            now - 0.001,
        )

    imu = SimpleNamespace(
        start=lambda: None, read=imu_read, close=lambda: None, error=None
    )
    backend = RealWorld(contract, build, workers=workers, imu=imu)
    log = Log()
    run_trial(
        WalkPolicy(contract, Actor(), action_delay_steps=0),
        backend,
        [0, 0, 0],
        max_steps=3,
        logger=log,
        preparation_s=0,
        hold_s=0,
        realtime=False,
    )
    assert len({worker.thread.ident for worker in workers.values()}) == 3
    for role, bus in buses.items():
        assert not bus.loaded
        assert all(call[1] == workers[role].thread.ident for call in bus.calls)
    assert log.records[-1]["event"] == "disabled"


def test_runner_read_only_and_fault_cleanup(contract):
    actor = Actor()
    policy = WalkPolicy(contract, actor, action_delay_steps=1)
    backend, log = MockBackend(contract), Log()
    arm = backend.arm
    backend.arm = lambda: pytest.fail("Read-only trial enabled torque")
    backend.write_joint_targets = lambda target: pytest.fail(
        "Read-only trial submitted a target"
    )
    run_trial(
        policy,
        backend,
        [0, 0, 0],
        max_steps=3,
        logger=log,
        read_only=True,
        realtime=False,
    )
    assert not backend.armed and policy.step_index == actor.index == 3
    ticks = [record for record in log.records if record["event"] == "tick"]
    assert len(ticks) == 3
    assert all(
        record["actor_input"].shape == (contract.observation_size,) for record in ticks
    )
    assert log.records[-1]["event"] == "disabled"
    backend.arm = arm
    with pytest.raises(ValueError, match="trained range"):
        run_trial(
            policy,
            backend,
            [10, 0, 0],
            max_steps=3,
            logger=log,
            preparation_s=0,
            hold_s=0,
            realtime=False,
        )
    assert not backend.armed
    assert any(r["event"] == "fault" for r in log.records)


def test_runner_checks_deadline_before_submitting_targets(contract):
    policy = WalkPolicy(contract, Actor(), action_delay_steps=0)
    backend = MockBackend(contract)
    backend.write_joint_targets = lambda targets: pytest.fail(
        "Late target was submitted"
    )
    ticks = iter([0.0, 0.0, 0.04, 0.04, 0.04, 0.04])
    with pytest.raises(RuntimeError, match="deadline"):
        run_trial(
            policy,
            backend,
            [0, 0, 0],
            max_steps=1,
            logger=Log(),
            preparation_s=0,
            hold_s=0,
            clock=lambda: next(ticks),
            sleep=lambda _: None,
        )
    assert not backend.armed


def test_logger_flushes_bounded_session(contract, tmp_path):
    path = tmp_path / "trial.jsonl"
    logger = SessionLog(path)
    try:
        run_trial(
            WalkPolicy(contract, Actor(), action_delay_steps=1),
            MockBackend(contract),
            [0, 0, 0],
            max_steps=3,
            logger=logger,
            preparation_s=0,
            hold_s=0,
            realtime=False,
        )
    finally:
        logger.close()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len([r for r in records if r["event"] == "tick"]) == 3
    assert records[-1]["event"] == "disabled"


def test_bundle_checksums_and_model_identity(contract, tmp_path):
    from dataclasses import asdict

    for name in ("policy.onnx", "training_config.yaml", "run_config.json"):
        (tmp_path / name).write_text("fixture")
    (tmp_path / "contract.json").write_text(json.dumps(asdict(contract)))
    names = ("policy.onnx", "training_config.yaml", "run_config.json", "contract.json")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sha256": {name: file_sha256(tmp_path / name) for name in names},
            }
        )
    )
    assert PolicyBundle.load(tmp_path).contract == contract
    (tmp_path / "policy.onnx").write_text("corrupted")
    with pytest.raises(ValueError, match="checksum"):
        PolicyBundle.load(tmp_path)
    with pytest.raises(ValueError, match="model differs"):
        replace(contract, model_sha256="0" * 64).validate()
