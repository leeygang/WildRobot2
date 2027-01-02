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

from wr2.actuation.htd45h import (
    CMD_LOAD_OR_UNLOAD_READ,
    CMD_POS_READ,
    CMD_TEMP_READ,
    CMD_VIN_READ,
    Htd45hBus,
    SerialTransport,
    SerialTransportConfig,
    build_packet,
)
from wr2.actuation.servo_worker import DeliveryProgress, ServoCalibration, ServoWorker
from wr2.policies.bundle import LAYOUT, ZERO_PHASE_LAYOUT, PolicyBundle, PolicyContract, file_sha256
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


@pytest.mark.parametrize("zero_phase", [False, True])
def test_paper_history_and_targets_match_native_transitions(contract, zero_phase):
    import jax
    import jax.numpy as jp
    from wr2.locomotion.configs import load_training_config
    from wr2.locomotion.paper_evaluation import set_command
    from wr2.locomotion.walking_env import WR2WalkingEnv
    from wr2.reference.paper_walk import PaperWalkReference

    cfg = load_training_config(
        Path(__file__).resolve().parents[1]
        / "wr2/locomotion/configs/ppo_walking_cad20261127.yaml"
    )
    nominal = replace(
        cfg.environment,
        zero_phase_at_rest=zero_phase,
        command_resample_steps=10000,
        randomization=replace(cfg.environment.randomization, enabled=False),
    )

    def reference(model, **kwargs):
        return PaperWalkReference(model, **kwargs, command_vectors=[[0, 0, 0]])

    with patch("wr2.locomotion.walking_env.PaperWalkReference", reference):
        env = WR2WalkingEnv(nominal, add_observation_noise=False)
    contract = replace(
        contract,
        layout_id=ZERO_PHASE_LAYOUT if zero_phase else LAYOUT,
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
    command = np.asarray([0., 0., 0.] if zero_phase else [0.05, 0, 0.1], dtype=np.float32)
    state = jax.jit(env.reset)(jax.random.PRNGKey(3), jp.asarray(command))
    step = jax.jit(env.step)
    for i in range(7):
        if zero_phase:
            if i in (2, 4, 6):
                command = np.asarray(
                    {2: [0.05, 0, 0], 4: [0, 0, 0], 6: [0, 0, -0.2]}[i],
                    dtype=np.float32,
                )
                state = set_command(
                    state, jp.asarray(command), nominal.normalization_scale, zero_phase_at_rest=True
                )
            assert float(jp.linalg.norm(state.obs["privileged_state"][:2])) == pytest.approx(1)
            assert float(jp.linalg.norm(state.obs["state"][:2])) == pytest.approx(float(command.any()))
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


@pytest.mark.parametrize("tempo", [1, 2])
def test_phase_layout_changes_only_zero_command_frames(contract, tempo):
    v2 = replace(contract, layout_id=ZERO_PHASE_LAYOUT)
    v2.validate()
    obs = MockBackend(contract).read()
    old, new = [WalkPolicy(c, Actor(), action_delay_steps=0, tempo_divisor=tempo)
                for c in (contract, v2)]
    commands = [[0.05, 0, 0]] * 5 + [[0, 0, 0]] * 7 + [[0, 0, -0.3]] * 4
    commands += [[0, 0.00001, 0], [0, 0, 0], [0.04, 0, 0]]
    for i, command in enumerate(commands):
        a, b = [policy.step(obs, command)[1]["actor_input"].reshape(15, contract.frame_size)
                for policy in (old, new)]
        np.testing.assert_array_equal(a[:, 2:], b[:, 2:])
        for j in range(min(15, i // tempo + 1)):
            expected = a[j, :2] if any(commands[i - j * tempo]) else [0, 0]
            np.testing.assert_array_equal(b[j, :2], expected)
    assert new.step_index == old.step_index


def test_supported_tempo_keeps_live_feedback_and_slows_history(contract):
    slow = WalkPolicy(contract, Actor(), action_delay_steps=0, tempo_divisor=2)
    standard = WalkPolicy(contract, Actor(), action_delay_steps=0)
    obs = MockBackend(contract).read()
    for i in range(35):
        obs.joint_position_rad[0] = i * 0.001
        before = slow.previous_target.copy()
        target, v = slow.step(obs, [0.05, 0, 0])
        standard.step(obs, [0.05, 0, 0])
        assert (
            np.max(abs(target - before)) <= 13 * contract.command_resolution_rad + 1e-7
        )
    assert slow.gait_cycle_s == pytest.approx(1.2) and contract.gait_cycle_s == 0.6
    frames = v["actor_input"].reshape(contract.history_frames, contract.frame_size)
    np.testing.assert_allclose(frames[:, 5], np.arange(34, 5, -2) * 0.001, atol=1e-7)
    np.testing.assert_allclose(
        frames[:, 0], np.sin(2 * np.pi * np.arange(33, 4, -2) / 60), atol=1e-6
    )
    assert slow.step_index == standard.step_index == 35
    slow.reset()
    assert not slow.history.any()


@pytest.mark.parametrize(
    "answer,expected",
    [("y", "passed"), ("n", "failed"), ("", "unverified"), ("unclear", "unverified")],
)
def test_walk_verdict_needs_operator_and_stability(monkeypatch, answer, expected):
    from wr2.tools.qualify_walk import physical_review

    report = dict(
        execution_passed=True,
        release_verified=True,
        passed=True,
        stability={"passed": True},
    )
    monkeypatch.setattr("builtins.input", lambda _: answer)
    assert physical_review(report, 0)["verdict"] == expected
    monkeypatch.setattr(
        "builtins.input", lambda _: pytest.fail("Asked to override a failed trial")
    )
    assert physical_review(report, 1)["verdict"] == "failed"
    assert (
        physical_review(dict(report, stability={"passed": False}), 0)["verdict"]
        == "failed"
    )
    assert (
        physical_review(dict(report, release_verified=False), 0)["verdict"] == "failed"
    )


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


def test_only_requested_servo_reissues_unchanged_target_in_delivery():
    bus = Bus()
    worker = ServoWorker(
        "test",
        bus,
        [ServoCalibration("hip", 20, -1, 491), ServoCalibration("knee", 23, -1, 525)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.armed = True
    worker.last_sent = {20: 481, 23: 525}
    with pytest.raises(RuntimeError, match="delivery"):
        worker.submit([481, 525], retry_ids=(20,))
    worker.delivery_trace = []
    with pytest.raises(RuntimeError, match="existing targets"):
        worker.submit([482, 525], retry_ids=(20,))
    worker.submit([481, 525], retry_ids=(20,))
    bus.read_position = lambda _: worker.stop()
    worker.run()
    assert worker.error is None
    assert [values for op, _, values in bus.calls if op == "move"] == [(20, 481, 20)]
    assert worker.delivery_trace[0]["retry_ids"] == (20,)
    assert worker.duplicate_writes_skipped == 1


def test_walk_watchdog_tracks_the_oldest_inflight_write(monkeypatch):
    # The controller can post sequence 1 while the bus is stuck on sequence 0.
    bus = Bus()
    worker = ServoWorker(
        "right_leg",
        bus,
        [ServoCalibration("knee", 23, 1, 500)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.delivery_progress = DeliveryProgress(worker.name, 0.02, 0.1)
    worker.delivery_trace = []
    worker.armed = True
    worker.last_sent = {23: 500}
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    entered, release = threading.Event(), threading.Event()

    def blocked_move(*args):
        entered.set()
        release.wait(2)

    bus.move = blocked_move
    worker.submit([501])
    worker.start()
    try:
        assert entered.wait(1)
        now[0] = 1.020
        worker.submit([502])
        now[0] = 1.039
        snapshot = worker.snapshot()["delivery_progress"]
        assert snapshot["outstanding"] == [0, 1] and snapshot["oldest_submit_s"] == 1.0
        assert snapshot["submitted"] == 1 and snapshot["completed"] == -1
        with pytest.raises(RuntimeError, match="backlog"):
            worker.submit([503])
        assert worker.replaced_targets == 0 and worker.pending[0] == (502,)
        now[0] = 1.040
        with pytest.raises(
            RuntimeError, match="right_leg delivery watchdog expired on sequence 0"
        ):
            worker.snapshot()
    finally:
        worker.stop()
        release.set()
        worker.join()
    assert "delivery watchdog" in worker.error and not bus.loaded
    assert len(worker.delivery_trace) == 1


def test_late_walk_completion_survives_newer_completion_between_polls(monkeypatch):
    events = []
    bus = Bus()
    worker = ServoWorker(
        "left_leg",
        bus,
        [ServoCalibration("hip", 10, 1, 500)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.delivery_progress = DeliveryProgress(worker.name, 0.02, 0.1, events.append)
    worker.delivery_trace = []
    worker.armed = True
    worker.last_sent = {10: 500}
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def move(sid, value, duration):
        if value == 501:
            now[0] = 1.020
            worker.submit([502])
            now[0] = 1.021638
        else:
            now[0] = 1.026

    def read(sid):
        # Sequence 1 was queued during sequence 0. No feedback request
        # should delay its delivery.
        assert len(worker.delivery_trace) == 2
        worker.stop()
        return 500

    bus.move = move
    bus.read_position = read
    worker.submit([501])
    now[0] = 1.005693
    worker.run()
    assert not worker.error and not worker.shutdown_errors
    assert len(events) == 1 and "21.64 ms" in events[0]
    assert [row["sequence"] for row in worker.delivery_trace] == [0, 1]
    (late,) = worker.delivery_progress.late_writes
    assert late["queue_s"] == pytest.approx(0.005693)
    assert late["write_s"] == pytest.approx(0.015945)
    assert late["recovered_sequence"] == 1 and late["recovered_s"] == 1.026
    assert worker.snapshot()["delivery_progress"]["outstanding"] == []


def test_walk_watchdog_boundaries_and_sequence_integrity():
    monitor = DeliveryProgress("left_leg", 0.020, 0.100)
    for i, delay in enumerate((0.02, 0.021, 0.023, 0.019)):
        submitted = 1 + i * 0.02
        seq = monitor.submit(submitted, queued=False)
        monitor.complete(
            dict(
                sequence=seq,
                submit_s=submitted,
                start_s=submitted + 0.005,
                finish_s=submitted + delay,
                writes=1,
            )
        )
    assert [(w["sequence"], w["recovered_sequence"]) for w in monitor.late_writes] == [
        (1, 3),
        (2, 3),
    ]
    monitor.submit(2.0, queued=False)
    with pytest.raises(RuntimeError, match="backlog"):
        monitor.submit(2.01, queued=True)
    with pytest.raises(RuntimeError, match="Unexpected delivery sequence"):
        monitor.complete(
            dict(sequence=5, submit_s=2.0, start_s=2.0, finish_s=2.01, writes=1)
        )
    shorter = DeliveryProgress("right_leg", 0.020, 0.030)
    shorter.submit(0.0, queued=False)
    with pytest.raises(RuntimeError, match="watchdog"):
        shorter.check(0.030)


@pytest.mark.parametrize("outcome", ["recover", "watchdog", "tick_deadline"])
def test_walk_backlog_waits_before_sending_to_any_bus(contract, monkeypatch, outcome):
    # In session 20261228_001346_625252 the controller caught up to two
    # outstanding left-leg batches before the third walking submission.
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    workers = {}
    for role in ("left_leg", "right_leg", "upper_body"):
        worker = ServoWorker(
            role,
            Bus(),
            [ServoCalibration(role, 1, 1, 500)],
            command_timeout_s=0.1,
            health_interval_s=1,
            move_time_ms=20,
        )
        worker.armed = True
        worker.delivery_progress = DeliveryProgress(role, 0.02, 0.1)
        workers[role] = worker
    backend = RealWorld(
        contract, make_hardware(contract), workers=workers, imu=object()
    )
    right = workers["right_leg"]
    warnings = []
    right.feedback_warning = lambda kind, message, **details: warnings.append(
        (kind, details)
    )
    right.delivery_progress.submit(now[0], queued=False)
    now[0] += 0.020
    right.submit([502])
    now[0] = 1.0396

    def release_slot(timeout):
        assert workers["left_leg"].pending is None
        assert workers["upper_body"].pending is None
        assert right.pending[0] == (502,)
        if outcome != "recover":
            now[0] += timeout
            return False
        now[0] += 0.0002
        right.delivery_progress.complete(
            dict(sequence=0, submit_s=1.0, start_s=1.001, finish_s=now[0], writes=1)
        )
        right.pending = None  # The owner takes sequence 1.
        return True

    monkeypatch.setattr(right.slot_ready, "wait", release_slot)
    commands = {role: [503] for role in workers}
    if outcome == "recover":
        backend._submit_units(commands, (), deadline_s=1.045)
        assert all(worker.pending[0] == (503,) for worker in workers.values())
        assert right.pending[3] == 2 and right.replaced_targets == 0
        assert list(right.delivery_progress.outstanding) == [1, 2]
    else:
        deadline = 1.0397 if outcome == "tick_deadline" else 1.045
        with pytest.raises(
            RuntimeError, match="deadline" if outcome == "tick_deadline" else "watchdog"
        ):
            backend._submit_units(commands, (), deadline_s=deadline)
        assert (
            workers["left_leg"].pending is None
            and workers["upper_body"].pending is None
        )
        assert right.pending[0] == (502,)
    assert len(warnings) == 1 and warnings[0][0] == "delivery_backlog"
    assert warnings[0][1]["pending_sequence"] == 1
    assert warnings[0][1]["recovered"] == (outcome == "recover")


def test_walk_queued_command_wakes_controller_in_order(monkeypatch):
    bus = Bus()
    worker = ServoWorker(
        "left_leg",
        bus,
        [ServoCalibration("hip", 10, 1, 500)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.delivery_progress = DeliveryProgress(worker.name, 0.02, 0.1)
    worker.delivery_trace = []
    worker.armed = True
    monkeypatch.setattr(time, "monotonic", lambda: 1.0)
    entered = threading.Event()
    release = threading.Event()
    complete = threading.Event()
    sent = []

    def move(sid, value, duration):
        sent.append(value)
        if value == 501:
            entered.set()
            assert release.wait(2)

    def read(sid):
        if len(worker.delivery_trace) == 3:
            complete.set()
        return 500

    wait = worker.slot_ready.wait

    def unblock_owner(timeout):
        release.set()
        assert wait(2)  # Real condition notification, independent of test CPU load.

    monkeypatch.setattr(worker.slot_ready, "wait", unblock_owner)
    bus.move = move
    bus.read_position = read
    worker.submit([501])
    worker.start()
    try:
        assert entered.wait(2)
        worker.submit([502])
        assert worker.check_submission(deadline_s=1.025)
        worker.submit([503])
        assert complete.wait(2)
    finally:
        release.set()
        worker.stop()
        worker.join()
    assert worker.error is None and worker.replaced_targets == 0
    assert sent == [501, 502, 503]
    assert [b["sequence"] for b in worker.delivery_trace] == [0, 1, 2]


def test_walk_interrupted_batch_does_not_report_completion():
    bus = Bus()
    worker = ServoWorker(
        "right_leg",
        bus,
        [ServoCalibration("knee", 23, 1, 500), ServoCalibration("ankle", 24, 1, 500)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.delivery_progress = DeliveryProgress(worker.name, 0.02, 0.1)
    worker.delivery_trace = []
    worker.armed = True
    with pytest.raises(RuntimeError, match="Incomplete walking command"):
        worker.submit([501])
    worker.submit([501, 502])
    bus.move = lambda *args: worker.stop()
    worker.run()
    assert worker.delivery_trace == [] and worker.write_commands == 1
    assert worker.delivery_progress.snapshot()["outstanding"] == [0]
    assert worker.delivery_progress.completed == -1
    assert not bus.loaded and not worker.shutdown_errors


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


@pytest.mark.parametrize("field", ["position", "temperature_c", "voltage_v", "loaded"])
@pytest.mark.parametrize("stamp, attempts", [(1.0, 1), (0.999, 4), (-np.inf, 4)])
def test_walk_poll_retry_budget_uses_field_timestamp(
    monkeypatch, field, stamp, attempts
):
    monkeypatch.setattr(time, "monotonic", lambda: 1.2)
    bus = Bus()
    worker = ServoWorker(
        "left_leg",
        bus,
        [ServoCalibration("hip", 11, 1, 500)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.walk_step_units = 13
    calls = []
    setattr(bus, "read_" + field, lambda sid: calls.append(sid))
    value, retries = worker._poll(getattr(worker.bus, "read_" + field), 11, 0, stamp)
    assert value is None and calls == [11] * attempts
    assert retries == worker.bus.read_retries == attempts - 1


@pytest.mark.parametrize("next_value", [500, 504, 506, 520])
def test_walk_missed_move_uses_only_next_safe_setpoint(monkeypatch, next_value):
    monkeypatch.setattr(time, "monotonic", lambda: 1.0)
    bus = Bus()
    worker = ServoWorker(
        "left_leg",
        bus,
        [ServoCalibration("hip", 11, 1, 500)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.walk_step_units = 13
    worker.delivery_progress = DeliveryProgress(worker.name, 0.02, 0.1)
    worker.delivery_trace = []
    worker.armed = True
    worker.last_sent[11] = 500
    calls, warnings = [], []
    worker.feedback_warning = lambda kind, message, **details: warnings.append(
        (kind, details)
    )

    def move(sid, units, duration):
        calls.append(units)
        if len(calls) == 1:
            worker.submit([next_value])
            raise TimeoutError("command timeout")
        assert worker.last_sent[sid] == 500

    def read(sid):
        worker.stop()
        return 500

    bus.move = move
    bus.read_position = read
    bus.read_move_time = lambda sid: pytest.fail("Unexpected command readback")
    worker.submit([504])
    worker.run()
    assert worker.bus.write_retries == 0
    assert len(warnings) == 1 and warnings[0][0] == "missed_write"
    assert worker.delivery_trace[0]["writes"] == 0
    assert worker.delivery_trace[0]["missed_ids"] == [11]
    if next_value == 520:
        assert calls == [504] and "Unsafe walking command" in worker.error
    else:
        assert worker.error is None and calls == [504, next_value]
        assert worker.delivery_trace[1]["writes"] == 1
        assert not worker.uncertain_moves


def test_read_only_worker_resumes_after_exhausted_feedback_retries():
    bus = Bus()
    worker = ServoWorker(
        "test",
        bus,
        [ServoCalibration("hip", 11, 1, 500)],
        command_timeout_s=0.1,
        health_interval_s=0,
        move_time_ms=20,
    )
    worker.read_only = True
    worker.record_position(0, 508, time.monotonic() - 1)
    stamp = worker.position_time[0]
    attempts = []

    def position(sid):
        attempts.append(sid)
        if len(attempts) <= 4:
            raise TimeoutError("query timeout")
        assert worker.snapshot()["position_time_s"][0] == stamp
        worker.stop()
        return 509

    bus.read_position = position
    bus.read_temperature_c = lambda sid: None
    worker.run()
    assert worker.error is None and attempts == [11] * 5
    state = worker.snapshot()
    assert state["position_units"][0] == 509
    assert state["position_misses"][0] == 4
    assert state["health_misses"][0, 0] == 4
    assert not any(call[0] in ("move", "load") for call in bus.calls)


@pytest.mark.parametrize(
    "limit,expected",
    [(0.1, ["pos10", "pos15", "temp10"]), (0.25, ["pos10", "temp10"])],
)
def test_health_poll_yields_to_aging_encoder_on_its_bus(limit, expected, monkeypatch):
    # Replay an encoder at 74 ms when the next health request comes due.
    monkeypatch.setattr(time, "monotonic", lambda: 1.0)
    bus, calls = Bus(), []
    worker = ServoWorker(
        "test",
        bus,
        [ServoCalibration(str(sid), sid, -1, 500) for sid in (10, 15)],
        command_timeout_s=0.1,
        max_position_age_s=limit,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.record_position(1, 500, 0.926)

    def position(sid):
        calls.append(f"pos{sid}")
        if len(calls) > 3:
            worker.stop()
        return 500

    def temperature(sid):
        calls.append(f"temp{sid}")
        worker.stop()
        return 25

    bus.read_position, bus.read_temperature_c = position, temperature
    worker.run()
    assert calls == expected
    assert worker.snapshot()["health"][0, 0] == 25


def test_continuous_encoder_pressure_does_not_starve_health_checks(monkeypatch):
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    bus, calls = Bus(), []
    worker = ServoWorker(
        "left_leg",
        bus,
        [ServoCalibration(str(sid), sid, -1, 500) for sid in range(10, 16)],
        command_timeout_s=0.1,
        max_position_age_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )

    def position(sid):
        calls.append(sid)
        now[0] += 0.015
        if len(calls) > 12:
            worker.stop()
        return 500

    def temperature(sid):
        worker.stop()
        return 25

    bus.read_position, bus.read_temperature_c = position, temperature
    worker.run()
    assert calls == list(range(10, 16))
    assert worker.snapshot()["health"][0, 0] == 25


@pytest.mark.parametrize("missing", [1, 2, 3, 4])
def test_position_retries_before_next_motor_without_refreshing_on_failure(
    missing,
):
    bus = Bus()
    calls = []
    worker = ServoWorker(
        "left_leg",
        bus,
        [ServoCalibration(str(sid), sid, -1, 500) for sid in (15, 10)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.record_position(0, 495, 1.0)

    def read(sid):
        calls.append(sid)
        if sid == 10:
            worker.stop()
            return 528
        if len(calls) > 4:
            pytest.fail("Retry starved the next servo")
        return None if len(calls) <= missing else 494

    bus.read_position = read
    worker.run()
    assert calls == [15] * min(4, missing + 1) + [10]
    state = worker.snapshot()
    assert state["position_misses"].tolist() == [missing, 0]
    assert state["read_retries"] == min(3, missing)
    assert state["position_recoveries"].tolist() == [int(missing < 4), 0]
    if missing == 4:
        assert state["position_time_s"][0] == 1.0 and state["position_units"][0] == 495
    else:
        assert state["position_time_s"][0] > 1.0 and state["position_units"][0] == 494
    assert not any(call[0] in ("move", "load") for call in bus.calls)


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize(
    "missing, interrupts", [(1, {1}), (3, {1, 2, 3}), (3, {2}), (4, {1, 3, 4})]
)
def test_knee_read_resumes_after_commands_with_one_retry_budget(
    monkeypatch, missing, interrupts, timeout
):
    # Recorded standing failure: a command arrived while waiting for ID 23.
    bus = Bus()
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    ids = (23, 24, 25, 20, 21, 22)
    worker = ServoWorker(
        "right_leg",
        bus,
        [ServoCalibration(str(i), i, -1, 500) for i in ids],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.armed = True
    worker.last_sent = dict.fromkeys(ids, 516)
    worker.record_position(0, 516, 0.955)
    attempts = []
    warnings = []
    worker.feedback_warning = lambda kind, msg, **event: warnings.append(event)

    def read(sid):
        bus.record("read", sid)
        if sid != 23:
            worker.stop()
            return 457
        attempts.append(sid)
        n = len(attempts)
        now[0] += 0.008
        if n in interrupts:
            worker.submit([516 - n, 516, 516, 516, 516, 516])
        if timeout and n <= missing:
            raise TimeoutError("Write timeout")
        return None if n <= missing else 515

    bus.read_position = read
    worker.run()
    expected = []
    for attempt in range(1, min(missing + 1, 4) + 1):
        expected.append(("read", (23,)))
        if attempt in interrupts:
            expected.append(("move", (23, 516 - attempt, 20)))
    expected.append(("read", (24,)))
    assert [
        (op, args) for op, _, args in bus.calls if op in ("read", "move")
    ] == expected
    state = worker.snapshot()
    assert state["read_retries"] == min(3, missing)
    assert state["position_misses"][0] == missing
    assert state["position_recoveries"][0] == int(missing < 4)
    assert state["position_time_s"][0] == (now[0] if missing < 4 else 0.955)
    assert [w["attempt"] for w in warnings] == (
        list(range(1, missing + 1)) if timeout else []
    )
    assert not worker.shutdown_errors and not bus.loaded


@pytest.mark.parametrize("field", ["position", "temperature_c", "voltage_v", "loaded"])
def test_hold_query_write_timeout_yields_to_queued_hold_and_resumes(monkeypatch, field):
    # Session 20261227_041941_846471: the pending batch repeated the last goal.
    bus = Bus()
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    worker = ServoWorker(
        "right_leg",
        bus,
        [ServoCalibration("right_hip_pitch", 20, -1, 491)],
        command_timeout_s=0.1,
        health_interval_s=0,
        move_time_ms=20,
    )
    worker.delivery_progress = DeliveryProgress(worker.name, 0.02, 0.1)
    worker.delivery_trace = []
    worker.armed = bus.loaded = True
    worker.last_sent = {20: 399}
    worker.record_position(0, 402, 0.995)
    worker.health_time[:] = 0.995
    warnings = []
    worker.feedback_warning = lambda kind, msg, **data: warnings.append((kind, data))
    bus.read_position = lambda sid: 402
    original = getattr(bus, "read_" + field)
    attempts = []

    def query(sid):
        if not worker.armed or worker.stop_event.is_set():
            return original(sid)  # Torque release must still be confirmed.
        attempts.append(sid)
        if len(attempts) == 1:
            worker.submit([399])
            now[0] += 0.021
            raise TimeoutError("Write timeout")
        assert worker.delivery_progress.completed == 0
        stamp = (
            worker.position_time[0]
            if field == "position"
            else worker.health_time[
                0, ("temperature_c", "voltage_v", "loaded").index(field)
            ]
        )
        assert stamp == 0.995
        worker.stop()
        return original(sid)

    setattr(bus, "read_" + field, query)
    worker.run()
    assert worker.error is None and not worker.shutdown_errors
    assert attempts == [20, 20]
    assert warnings == [
        (
            "feedback_timeout",
            dict(
                bus="right_leg",
                id=20,
                field=field,
                attempt=1,
                time_s=1.021,
                command_pending=True,
            ),
        )
    ]
    assert worker.bus.read_retries == 1 and worker.bus.write_retries == 0
    assert worker.delivery_trace[0]["writes"] == 0
    assert not worker.delivery_progress.outstanding and not bus.loaded


@pytest.mark.parametrize("fragmented", [False, True])
@pytest.mark.parametrize(
    "command,params,method,expected",
    [
        (CMD_POS_READ, [238, 1], "read_position", 494),
        (CMD_TEMP_READ, [34], "read_temperature_c", 34),
        (CMD_VIN_READ, [0x5C, 0x2B], "read_voltage_v", 11.1),
        (CMD_LOAD_OR_UNLOAD_READ, [0], "read_loaded", False),
    ],
)
def test_serial_feedback_returns_on_matching_packet_without_trailing_wait(
    fragmented, monkeypatch, command, params, method, expected
):
    response = build_packet(15, command, params)
    chunks = [response]
    if fragmented:
        chunks = [
            build_packet(15, command),  # Adapter echo.
            build_packet(10, command, params),
            build_packet(15, 13, params),
            response[:-1] + bytes([response[-1] ^ 1]),
            response[:3],
            b"",
            response[3:],
        ]
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def read(size):
        assert chunks, "Waited after a complete matching response"
        now[0] += 0.001
        return chunks.pop(0)

    transport = SerialTransport(SerialTransportConfig("/dev/test"))
    transport._serial = SimpleNamespace(
        is_open=True,
        in_waiting=8,
        read=read,
        flush=lambda: None,
        write=lambda packet: None,
        reset_input_buffer=lambda: None,
    )
    assert getattr(Htd45hBus(transport), method)(15) == expected
    assert not chunks


def test_unmatched_position_traffic_does_not_extend_each_read_deadline(monkeypatch):
    starts = []
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def read(size):
        now[0] += 0.001
        assert now[0] - starts[-1] <= 0.00901
        return build_packet(10, CMD_POS_READ, [16, 2])

    transport = SerialTransport(SerialTransportConfig("/dev/test"))
    transport._serial = SimpleNamespace(
        is_open=True,
        in_waiting=8,
        read=read,
        flush=lambda: None,
        write=lambda packet: starts.append(now[0]),
        reset_input_buffer=lambda: None,
    )
    assert Htd45hBus(transport).read_position(15) is None
    assert len(starts) == 4
    assert np.allclose(np.diff(starts + now), 0.008, atol=1e-3)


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


def test_stale_imu_preserves_rejected_age_and_final_trace(contract, monkeypatch, tmp_path):
    from wr2.sensing.icm45686 import DEFAULT_SPI
    from wr2.sensing.icm45686_imu import Icm45686Worker
    from wr2.sim.real_world import StaleImuError
    from wr2.tools.qualify_runtime import summarize

    build = make_hardware(contract)
    build.config.update(spi=dict(DEFAULT_SPI), imu={"sensor": "icm45686"})
    worker = Icm45686Worker(None, None, None)
    backend = RealWorld(contract, build, workers={}, imu=worker)
    monkeypatch.setattr(time, "monotonic", lambda: 10.052)
    worker.latest = ImuReading(np.array([1, 0, 0, 0]), np.zeros(3), 10.0, 10.0)
    worker.diagnostics = {"sample_count": 4611}
    worker.last_poll = (10.002, 2)
    worker.start = lambda: None
    pause = dict(kind="register_read", begin_s=10.003, end_s=10.06)
    worker.close = lambda: worker.timing_events.append(pause)
    backend.wait_ready = MockBackend(contract).read
    log = Log()
    policy = WalkPolicy(contract, Actor(), action_delay_steps=1)
    with pytest.raises(ValueError, match="read-only"):
        run_trial(
            policy, backend, [0, 0, 0], max_steps=1, logger=log, diagnose_timing=True
        )
    with pytest.raises(StaleImuError):
        run_trial(
            policy,
            backend,
            [0, 0, 0],
            max_steps=1,
            logger=log,
            read_only=True,
            diagnose_timing=True,
            realtime=False,
        )
    path = tmp_path / "ticks.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in log.records))
    result = summarize(path, build, contract, steps=1)
    assert not result["passed"] and result["ticks"] == 0 and result["shutdown_complete"]
    assert result["imu_fault"]["age_s"] == pytest.approx([0.052, 0.052])
    assert result["imu_fault"]["limit_s"] == 0.05
    assert result["imu_fault"]["sample_count"] == 4611
    assert result["imu_poll"] == {"completed_s": 10.002, "consecutive_empty": 2}
    assert result["imu_timing_events"] == [pause]


def test_support_walk_reads_installed_voltage_limits_before_arming(
    contract, monkeypatch
):
    from wr2.tools import qualify_delivery

    build = make_hardware(contract)
    bus = Bus()
    bus.read_id = lambda sid: sid
    bus.read_angle_limits = lambda sid: (0, 1000)
    bus.read_motor_mode = lambda sid: (0, 0)
    bus.read_voltage_limits_v = lambda sid: (8.0 + sid / 100, 13.0)
    monkeypatch.setattr(qualify_delivery.servo_setup, "open_bus", lambda _: bus)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1)
    )
    _, voltages = qualify_delivery.check_buses(build, walk=True)
    assert voltages == {
        motor.name: bus.read_voltage_limits_v(motor.servo_id)
        for motors in build.boards.values()
        for motor in motors
    }
    bus.read_voltage_limits_v = lambda sid: None
    with pytest.raises(RuntimeError, match="EEPROM voltage limits"):
        qualify_delivery.check_buses(build, walk=True)
    assert qualify_delivery.check_buses(build)[1] == {}
    assert all(call[0] == "close" for call in bus.calls)


@pytest.mark.parametrize(
    "method,reply,message",
    [
        ("read_loaded", True, "torque ON"),
        ("read_loaded", None, "valid torque state"),
        ("read_id", 100, "ID read returned 100"),
        ("read_motor_mode", (1, 0), "position mode"),
        ("read_angle_limits", (800, 200), "angle limits"),
    ],
)
def test_bus_preflight_identifies_the_failing_check(
    contract, monkeypatch, method, reply, message
):
    from wr2.tools import qualify_delivery

    build = make_hardware(contract)
    bus = Bus()
    bus.read_id = lambda sid: sid
    bus.read_angle_limits = lambda sid: (0, 1000)
    bus.read_motor_mode = lambda sid: (0, 0)
    setattr(bus, method, lambda sid: reply)
    monkeypatch.setattr(qualify_delivery.servo_setup, "open_bus", lambda _: bus)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1)
    )
    with pytest.raises(RuntimeError, match=f"left_hip_pitch .*{message}"):
        qualify_delivery.check_buses(build)
    if method == "read_loaded":
        assert all(
            op == "close" or (op == "load" and args[1] is False)
            for op, _, args in bus.calls
        )
    else:
        assert [op for op, _, _ in bus.calls] == ["close"]


def test_powered_preflight_resets_only_residual_torque_each_time(contract, monkeypatch):
    from wr2.tools import qualify_delivery

    build = make_hardware(contract)
    motors = list(build.boards["left_leg"])
    motors[1] = replace(motors[1], servo_id=11)
    build.boards["left_leg"] = tuple(motors)
    buses = {}
    for role in build.boards:
        port = build.config["boards"][role]["port"]
        bus = buses[port] = Bus()
        bus.read_id = lambda sid: sid
        bus.read_angle_limits = lambda sid: (0, 1000)
        bus.read_motor_mode = lambda sid: (0, 0)
        bus.read_voltage_limits_v = lambda sid: (9.0, 13.0)
    left = buses[build.config["boards"]["left_leg"]["port"]]
    left.read_loaded = lambda sid: sid == 11 and left.loaded
    monkeypatch.setattr(qualify_delivery.servo_setup, "open_bus", buses.__getitem__)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1)
    )
    for loaded in (True, False, True):
        left.loaded = loaded
        log = {}
        qualify_delivery.check_buses(build, walk=True, initialization=log)
        assert not left.loaded
        assert log == ({"left_leg": {11: [{"loaded": False}]}} if loaded else {})
    assert [
        args for bus in buses.values() for op, _, args in bus.calls if op != "close"
    ] == [(11, False), (11, False)]


def test_pi_saves_failed_servo_preflight_before_opening_workers(
    tmp_path, monkeypatch, contract
):
    from wr2.tools import qualify_delivery, qualify_walk

    monkeypatch.setattr(
        sys,
        "argv",
        ["qualify_delivery", "--session", str(tmp_path), "--measure-stand", "matching"],
    )
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(qualify_delivery.signal, "signal", lambda *_: None)
    monkeypatch.setattr(
        PolicyBundle, "load", lambda *_: SimpleNamespace(contract=contract)
    )
    monkeypatch.setattr(HardwareBuild, "load", lambda *_: make_hardware(contract))

    def diagnostic(*args, **kwargs):
        assert kwargs["diagnostic_only"]
        return {
            "passed": True,
            "warnings": [{"kind": "read_only", "message": "IMU late"}],
        }

    monkeypatch.setattr(qualify_delivery, "summarize", diagnostic)
    monkeypatch.setattr(
        qualify_walk, "evidence", lambda *a, **kw: {"stand_sha256": "matching"}
    )
    with (
        patch.object(
            qualify_delivery,
            "check_buses",
            side_effect=RuntimeError("left_hip_roll (ID 11) reports torque ON"),
        ),
        patch.object(qualify_delivery, "RealWorld") as hardware,
    ):
        assert qualify_delivery.main() == 1
        hardware.assert_not_called()
    report = json.loads((tmp_path / "standing_orientation.json").read_text())
    assert (
        report["preflight_only"]
        and not report["passed"]
        and not report["release_verified"]
    )
    assert report["fault"]["stage"] == "bus_preflight"
    assert "ID 11" in report["errors"][0]


def test_read_only_voltage_fault_keeps_rejected_readings(contract, tmp_path):
    from wr2.sim.real_world import ServoVoltageError
    from wr2.tools.qualify_runtime import summarize

    build = make_hardware(contract)
    readings = [9.6, 12.6, 9.5, 11.0, 12.7, 12.0]
    state = dict(
        health=np.array([[30, v, 0] for v in readings]),
        health_time_s=np.full((6, 3), 9.98),
    )
    backend, log = MockBackend(contract), Log()
    backend.wait_ready = backend.read

    def fail():
        raise ServoVoltageError(
            "left_leg", build.boards["left_leg"], state, 10.0, contract.voltage_range_v
        )

    backend.read = fail
    with pytest.raises(ServoVoltageError):
        run_trial(
            WalkPolicy(contract, Actor(), action_delay_steps=0),
            backend,
            [0, 0, 0],
            max_steps=1,
            logger=log,
            read_only=True,
            realtime=False,
        )
    path = tmp_path / "ticks.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in log.records))
    result = summarize(path, build, contract, steps=1)
    assert result["shutdown_complete"] and not result["passed"] and result["ticks"] == 0
    assert [v["voltage_v"] for v in result["voltage_fault"]["readings"]] == [9.5, 12.7]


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


def test_walking_hardware_uses_only_19_bus_servos(contract, tmp_path):
    import yaml

    config = make_hardware(contract, direction=-1).config
    path = tmp_path / "motors.yml"
    for name in ("neck_yaw", "head_pitch"):
        config["motors"][name]["zero_unit"] = None
    config["motors"]["left_shoulder_pitch"]["zero_unit"] = 874
    config["motors"]["right_shoulder_pitch"]["zero_unit"] = 141
    for legacy in (True, False):
        if not legacy:
            for name in ("neck_yaw", "head_pitch"):
                config["motors"].pop(name)
                config["boards"]["upper_body"]["joints"].remove(name)
        path.write_text(yaml.safe_dump(config))
        build = HardwareBuild.load(path, contract)
        assert sorted(map(len, build.boards.values())) == [6, 6, 7]
        assert {m.name for motors in build.boards.values() for m in motors} == (
            set(contract.actuator_names) - {"neck_yaw", "head_pitch"}
        )
        for motor in build.boards["upper_body"]:
            index = contract.actuator_names.index(motor.name)
            assert (
                0
                <= motor.safe_units(
                    contract.observation_home_rad[index],
                    contract.command_resolution_rad,
                    contract.lower_rad[index],
                    contract.upper_rad[index],
                )
                <= 1000
            )
        # The upper-body range exception must not allow a physically invalid command.
        shoulder = next(
            m for m in build.boards["upper_body"] if m.name == "right_shoulder_pitch"
        )
        with pytest.raises(ValueError, match="electrical"):
            shoulder.units(np.deg2rad(-210), contract.command_resolution_rad)

    config["motors"]["right_knee_pitch"]["zero_unit"] = 0
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="right_knee_pitch"):
        HardwareBuild.load(path, contract)
    config["motors"].pop("left_ankle_roll")
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="19"):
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
    velocities = np.full_like(target, 50 * contract.command_resolution_rad)
    for name in ("neck_yaw", "head_pitch"):
        index = contract.actuator_names.index(name)
        target[index] = contract.observation_home_rad[index]
        velocities[index] = 0
    assert len(workers["upper_body"].position) == 7
    np.testing.assert_allclose(observation.joint_position_rad, target, atol=2e-7)
    np.testing.assert_allclose(
        observation.joint_velocity_rad_s,
        velocities,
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


def test_hardware_stale_feedback_and_inclusive_temperature_stop(contract, capsys):
    from wr2.policies.run_policy import json_value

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

    def stale_ankle():
        result = snapshot(6)
        result["position_time_s"][-1] = time.monotonic() - 1.2
        result["health_time_s"][-1, 1] = time.monotonic() - 3.1
        result["position_misses"] = [0] * 5 + [2]
        result["position_recoveries"] = [0] * 6
        return result

    workers["left_leg"].snapshot = stale_ankle
    # The read-only loop can keep sampling a populated cache without
    # manufacturing a new encoder or health timestamp.
    with (
        patch.object(backend, "start"),
        patch.object(backend, "wait_ready", MockBackend(contract).read),
        patch.object(backend, "close"),
    ):
        log = Log()
        run_trial(
            WalkPolicy(contract, Actor(), action_delay_steps=0),
            backend,
            [0, 0, 0],
            max_steps=3,
            logger=log,
            read_only=True,
            realtime=False,
        )
    assert [r["event"] for r in log.records] == [
        "start",
        "tick",
        "tick",
        "tick",
        "complete",
        "disabled",
    ]
    leg = log.records[1]["hardware"]["buses"]["left_leg"]
    assert leg["position_age_s"][-1] >= 1.2 and leg["health_age_s"][-1, 1] >= 3.1
    invalid = stale_ankle()
    invalid["position_time_s"][0] = -np.inf
    with patch.object(workers["left_leg"], "snapshot", return_value=invalid):
        with pytest.raises(RuntimeError, match="Stale encoder"):
            backend.read(read_only=True)
    with pytest.raises(
        RuntimeError, match=r"left_ankle_roll \(ID \d+\) age .* ms, missed reads 2"
    ):
        backend.read()
    with pytest.raises(RuntimeError, match="Stale encoder"):
        backend.read(suspended_stand=True)  # The pre-arm check is still strict.
    missing = snapshot(6)
    missing["position_units"][1] = np.nan
    missing["position_time_s"][1] = -np.inf
    missing["health"][2, 2] = np.nan
    missing["health_time_s"][2, 2] = -np.inf
    with patch.object(workers["left_leg"], "snapshot", side_effect=missing.copy):
        with patch.object(backend, "read_only", True):
            obs = backend.wait_ready(timeout_s=0)
            with pytest.raises(RuntimeError, match="read-only"):
                backend.arm()
        i = contract.actuator_names.index("left_hip_roll")
        assert obs.joint_position_rad[i] == pytest.approx(
            contract.observation_home_rad[i]
        )
        assert obs.joint_velocity_rad_s[i] == 0
        assert "left_hip_roll" in backend.last_diagnostics["unobserved_joints"]
        assert backend.last_diagnostics["neutral_input_joints"] == ["left_hip_roll"]
        state = backend.last_diagnostics["buses"]["left_leg"]
        assert state["position_units"][1] is None
        assert state["health"][2, 2] is None
        json.dumps(backend.last_diagnostics, default=json_value, allow_nan=False)
        with pytest.raises(RuntimeError):
            backend.read()
    backend.armed = True
    with pytest.raises(RuntimeError, match="Stale encoder"):
        backend.read(read_only=True)
    with pytest.raises(RuntimeError, match="Stale encoder"):
        backend.read()  # Walking and delivery keep their original limits.
    backend.read(suspended_stand=True)
    assert backend.last_diagnostics["buses"]["left_leg"]["position_age_s"][-1] >= 1.2
    workers["left_leg"].snapshot = lambda: snapshot(6, stale=True)
    with pytest.raises(RuntimeError, match="left_leg bus unavailable"):
        backend.read(suspended_stand=True)
    with pytest.raises(RuntimeError, match="Stale encoder"):
        backend.read()
    workers["left_leg"].snapshot = lambda: snapshot(6, temperature=80)
    with pytest.raises(RuntimeError, match="temperature shutdown"):
        backend.read()
    with pytest.raises(RuntimeError, match="temperature shutdown"):
        backend.read(read_only=True)  # Already armed.
    backend.armed = False
    for _ in range(2):
        backend.read(read_only=True)
    assert capsys.readouterr().out.count("WARNING left_hip_roll ") == 1
    with pytest.raises(RuntimeError, match="temperature shutdown"):
        backend.read()  # Fresh independent check before arming.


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


def test_supported_stand_holds_home_without_invoking_walking_policy(contract):
    actor, backend, log = Actor(), MockBackend(contract), Log()
    policy = WalkPolicy(contract, actor, action_delay_steps=0)
    backend.position = np.zeros_like(backend.position)
    run_trial(
        policy,
        backend,
        [0, 0, 0],
        max_steps=10,
        stand_only=True,
        logger=log,
        realtime=False,
    )
    assert not backend.armed and actor.index == 0
    stand = [r for r in log.records if r.get("state") == "stand"]
    assert len(stand) == 10
    for tick in stand:
        np.testing.assert_allclose(
            tick["joint_position_rad"], contract.observation_home_rad, atol=1e-6
        )
    with pytest.raises(ValueError, match="stand"):
        run_trial(
            policy, backend, [0.05, 0, 0], max_steps=5, stand_only=True, logger=log
        )


def test_startup_accepts_real_encoder_offsets_without_modifying_feedback(contract):
    backend, log = MockBackend(contract), Log()
    policy = WalkPolicy(contract, Actor(), action_delay_steps=0)
    for name, sign in (
        ("left_knee_pitch", 1),
        ("right_knee_pitch", -1),
        ("right_shoulder_roll", 1),
    ):
        backend.position[contract.actuator_names.index(name)] = (
            sign * contract.command_resolution_rad
        )
    raw = backend.position.copy()
    run_trial(
        policy,
        backend,
        [0, 0, 0],
        max_steps=3,
        stand_only=True,
        logger=log,
        realtime=False,
    )
    ticks = [r for r in log.records if r["event"] == "tick"]
    np.testing.assert_array_equal(ticks[0]["joint_position_rad"], raw)
    previous = raw
    for tick in ticks:
        target = tick["target_rad"]
        assert np.all(target >= contract.lower_rad) and np.all(
            target <= contract.upper_rad
        )
        assert np.max(np.abs(target - previous)) <= contract.max_target_step_rad + 1e-7
        previous = target


def test_walk_zeroing_never_jumps_reverses_or_skips_zero(contract):
    calls = []
    ready = threading.Event()
    ready.set()
    worker = SimpleNamespace(
        motors=[ServoCalibration("left_hip_roll", 11, -1, 508)],
        submit=calls.append,
        arm=calls.append,
        arm_done=ready,
        error=None,
    )
    backend = RealWorld(
        contract, make_hardware(contract), workers={"left_leg": worker}, imu=object()
    )
    backend.last_diagnostics = {
        "buses": {"left_leg": {"position_units": np.array([523])}}
    }
    obs = MockBackend(contract).read()
    obs.joint_position_rad[contract.actuator_names.index("left_hip_roll")] = (
        -15 * contract.command_resolution_rad
    )
    backend._hold_start_pose(obs, zero_first=True)
    for bad in (524, 521, 508):
        with pytest.raises(RuntimeError, match="Unsafe zeroing step"):
            backend.write_zero_step({"left_hip_roll": bad})
    with pytest.raises(RuntimeError, match="zeroing is incomplete"):
        backend.write_joint_targets(np.zeros(len(contract.actuator_names)))
    assert calls == [[523]]
    for value in range(522, 507, -1):
        backend.write_zero_step({"left_hip_roll": value})
    with pytest.raises(RuntimeError, match="Unsafe zeroing step"):
        backend.write_zero_step({"left_hip_roll": 507})
    backend.write_joint_targets(np.zeros(len(contract.actuator_names)))
    assert calls[-2:] == [[508], [508]]
    with pytest.raises(RuntimeError, match="not active"):
        backend.write_zero_step({"left_hip_roll": 508})


def test_startup_refuses_jump_beyond_existing_slew_limit(contract):
    backend = MockBackend(contract)
    backend.position[contract.actuator_names.index("left_knee_pitch")] = (
        contract.max_target_step_rad + contract.command_resolution_rad
    )
    backend.arm = lambda: pytest.fail("Armed outside the reachable start range")
    with pytest.raises(RuntimeError, match="left_knee_pitch"):
        run_trial(
            WalkPolicy(contract, Actor(), action_delay_steps=0),
            backend,
            [0, 0, 0],
            max_steps=1,
            logger=Log(),
            realtime=False,
        )


@pytest.mark.parametrize(
    "mode, fault",
    [
        (mode, fault)
        for mode in ("delivery", "elbows", "hold_42")
        for fault in (
            None,
            "cancel",
            "bad_limit",
            "tilt",
            "stuck",
            "late",
            "replaced",
            "interrupt",
            "unload",
        )
    ]
    + [
        ("hold_42", fault)
        for fault in (
            "wrong_id",
            "offset_below",
            "at_home",
            "delayed_home",
            "frozen_home",
            "stuck_home",
            "home_drift",
            "moved_before_arm",
            "home_unreachable",
            "alignment_late",
            "alignment_drift",
            "short_return",
            "retry_return",
            "retry_out",
            "retry_late",
            "retry_stale",
        )
    ],
)
def test_delivery_uses_only_bounded_targets_and_requires_clean_release(
    contract, tmp_path, monkeypatch, fault, mode
):
    import yaml
    from wr2.tools import elbow_comparison, qualify_delivery as delivery

    elbows, hold_42 = mode == "elbows", mode == "hold_42"
    hip_retry = fault in (
        "short_return",
        "retry_return",
        "retry_out",
        "retry_late",
        "retry_stale",
    )
    config = make_hardware(contract, -1).config
    config["timing"]["qualified"] = False
    offsets = {
        "left_knee_pitch": (495, -1),
        "right_knee_pitch": (525, 1),
        "right_shoulder_roll": (139, -1),
    }
    for name, (zero, _) in offsets.items():
        config["motors"][name]["zero_unit"] = zero
    if elbows or hold_42:
        config["motors"]["left_elbow_pitch"].update(id=32, zero_unit=475)
        config["motors"]["right_elbow_pitch"].update(id=42, zero_unit=503)
    if hold_42:
        if hip_retry:
            # Reproduce the recorded ID 20 targets 481 -> 471 -> 481.
            for motor in config["motors"].values():
                if motor["id"] == 20:
                    motor["id"] = 60
            config["motors"]["right_hip_pitch"].update(id=20, zero_unit=491)
            offsets["right_hip_pitch"] = (491, -10)
        displacement = {"offset_below": -32, "at_home": 0}.get(fault, 10)
        offsets["right_elbow_pitch"] = (503, displacement)
        if fault == "wrong_id":
            config["motors"]["right_elbow_pitch"]["id"] = 43
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    build = HardwareBuild.load(path, contract)
    if elbows:
        build = elbow_comparison.elbow_build(build)
        assert list(build.boards) == ["upper_body"]
        assert [m.servo_id for m in build.boards["upper_body"]] == [32, 42]
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)

    class Worker:
        error = None
        armed = closed = False
        delivery_trace = None
        replaced_targets = int(fault == "replaced")

        def __init__(self, motors):
            self.motors = motors
            self.arm_done = threading.Event()
            self.retries = []
            self.pos = np.array(
                [round(m.zero_unit) + offsets.get(m.name, (0, 0))[1] for m in motors]
            )

        def start(self):
            pass

        def snapshot(self):
            n = len(self.pos)
            timestamps = np.full(n, clock.now)
            if self.retries and fault == "retry_stale":
                timestamps[:] = self.retries[0][0]
            if fault == "frozen_home":
                for i, motor in enumerate(self.motors):
                    if motor.servo_id == 42:
                        timestamps[i] = 100.0
            return dict(
                position_units=self.pos.copy(),
                position_time_s=timestamps,
                velocity_units_s=np.zeros(n),
                health_time_s=np.full((n, 3), clock.now),
                health=np.tile([29, 12, int(self.armed)], (n, 1)),
            )

        def arm(self, hold):
            for i, (motor, value) in enumerate(zip(self.motors, hold)):
                if (hold_42 and motor.servo_id == 42) or (
                    hip_retry and motor.servo_id == 20
                ):
                    assert (
                        value == self.pos[i]
                    )  # Stage the actual position before torque.
                elif motor.name in offsets:
                    assert value == offsets[motor.name][0]
            self.pos = np.asarray(hold)
            self.last_target = self.pos.copy()
            self.arm_done.set()
            self.armed = True

        def submit(self, units, *, retry_ids=()):
            if retry_ids:
                np.testing.assert_array_equal(self.last_target, units)
                self.retries.append((clock.now, retry_ids))
            writes = int(np.count_nonzero(self.last_target != units)) + len(retry_ids)
            self.last_target = np.asarray(units)
            late = fault == "late" or (
                fault == "alignment_late" and not self.delivery_trace
            )
            if retry_ids and fault == "retry_late":
                late = True
            self.delivery_trace.append(
                dict(
                    units=units,
                    writes=writes,
                    retry_ids=retry_ids,
                    submit_s=clock.now,
                    start_s=clock.now + 0.001,
                    finish_s=clock.now + (0.030 if late else 0.005),
                )
            )
            if fault == "interrupt":
                raise KeyboardInterrupt()
            # Separate a stuck stroke from a stuck alignment ("stuck_home").
            if fault != "stuck" or (
                hold_42 and len(self.delivery_trace) <= abs(displacement)
            ):
                self.pos = np.asarray(units)
            for i, motor in enumerate(self.motors):
                if hip_retry and motor.servo_id == 20:
                    if units[i] == 471:
                        self.pos[i] = (
                            477 if fault == "retry_out" and not self.retries else 474
                        )
                    if units[i] == 481 and len(self.delivery_trace) > 100:
                        if fault == "short_return" or (
                            fault != "retry_out" and len(self.retries) < 3
                        ):
                            self.pos[i] = 478
                if motor.servo_id != 42:
                    continue
                if fault == "home_drift" and len(self.delivery_trace) == 65:
                    self.pos[i] += 6
                if fault == "stuck_home":
                    self.pos[i] = 513
                if fault == "delayed_home" and len(self.delivery_trace) <= 20:
                    self.pos[i] = 513
                if fault == "alignment_drift":
                    self.pos[i] = 520

        def stop(self):
            self.armed = False

        def join(self):
            self.closed = True
            if fault == "unload":
                raise RuntimeError("unverified torque release")

    workers = {k: Worker(v) for k, v in build.boards.items()}
    quat = (
        np.array([0.0, 1.0, 0.0, 0.0])
        if fault == "tilt"
        else np.array([1.0, 0.0, 0.0, 0.0])
    )
    imu = SimpleNamespace(
        start=lambda: None,
        close=lambda: None,
        error=None,
        read=lambda: ImuReading(quat, np.zeros(3), clock.now, clock.now),
    )
    backend = RealWorld(contract, build, workers=workers, imu=imu)
    limits = {name: (0, 1000) for name in config["motors"]}
    if fault == "home_unreachable":
        limits["right_elbow_pitch"] = (510, 1000)
    if fault == "bad_limit":
        if elbows:
            limits["right_elbow_pitch"] = (0, 532)
        else:
            limits["left_knee_pitch"] = (500, 1000)
    actor = Actor()

    def confirm(prompt):
        if hold_42:
            assert f"{503 + displacement} to home 503" in prompt
        if fault == "moved_before_arm":
            upper = workers["upper_body"]
            index = next(i for i, m in enumerate(upper.motors) if m.servo_id == 42)
            upper.pos[index] = 507
        return "" if fault == "cancel" else "ARM"

    result = delivery.run_check(
        backend,
        WalkPolicy(contract, actor, action_delay_steps=0),
        limits,
        elbows=elbows,
        hold_42=hold_42,
        confirm=confirm,
        clock=time.monotonic,
        sleep=lambda dt: setattr(clock, "now", clock.now + dt),
    )
    success = fault in (
        None,
        "offset_below",
        "at_home",
        "delayed_home",
        "retry_return",
        "retry_out",
    )
    assert result["passed"] == success, result["errors"]
    assert result["shutdown_complete"] == (fault != "unload")
    assert all(w.closed and not w.armed for w in workers.values())
    assert not build.timing_qualified and not backend.armed
    if fault in (
        "bad_limit",
        "tilt",
        "cancel",
        "wrong_id",
        "home_unreachable",
        "moved_before_arm",
    ):
        assert all(not w.arm_done.is_set() for w in workers.values())
    if fault == "home_drift":
        assert result["held_home"]["max_error_units"] == 6
        assert "Servo 42" in result["errors"][0]
        assert result["release_verified"]
    if fault in ("stuck_home", "frozen_home", "alignment_late", "alignment_drift"):
        assert result["release_verified"]
        assert all(not b["writes"] for b in result["delivery_trace"]["left_leg"])
        assert all(not b["writes"] for b in result["delivery_trace"]["right_leg"])
    if fault == "stuck_home":
        assert "right_elbow_pitch failed to settle at 503" in result["errors"][0]
        assert result["held_home"]["settling_units"] == [513] * 3
        assert result["held_home"]["alignment_writes"] == 10
        assert len(result["ticks"]) == 10 + 4 * delivery.HOLD
        assert len(result["position_retries"]) == 3
    if hip_retry:
        attempts = result["position_retries"]
        expected = 3 if fault in ("short_return", "retry_return") else 1
        assert len(attempts) == expected
        assert [ids for _, ids in workers["right_leg"].retries] == [(20,)] * expected
        assert not workers["left_leg"].retries and not workers["upper_body"].retries
        assert result["release_verified"]
        for i, row in enumerate(attempts, 1):
            assert row["attempt"] == i
            assert row["hold"] == ("out" if fault == "retry_out" else "return")
            hip = row["joints"]["right_hip_pitch"]
            assert hip["target_units"] == (471 if fault == "retry_out" else 481)
            if fault != "retry_out":
                assert hip["before_units"] == [478, 478, 478]
                assert hip["travel_units"] == 4
        if fault == "short_return":
            assert hip["after_units"] == [478] * 3
            assert "moved 4 units toward 481" in result["errors"][0]
            assert "3 retries" in result["errors"][0]
            check_short_return_review(result, build, contract)
        elif fault == "retry_late":
            assert "Delivery exceeded" in result["errors"][0]
        elif fault == "retry_stale":
            assert "Stale encoder" in result["errors"][0]
        else:
            assert hip["passed"]
            assert result["metrics"]["right_leg"]["individual_writes"] == 120
            assert result["metrics"]["right_leg"]["position_retry_writes"] == expected
        return
    if fault == "stuck" and not elbows:
        assert len(result["position_retries"]) == 3
        for row in result["position_retries"]:
            assert row["hold"] == "out"
            assert len(row["joints"]) == (18 if hold_42 else 19)
            if hold_42:
                assert "right_elbow_pitch" not in row["joints"]
        assert result["release_verified"]
    if success and not elbows:
        assert result["position_retries"] == []
    if fault == "frozen_home":
        assert "Stale encoder feedback" in result["errors"][0]
    if fault == "alignment_late":
        assert "Delivery exceeded" in result["errors"][0]
    if fault == "alignment_drift":
        assert "alignment" in result["errors"][0]
    if fault is None and elbows:
        assert result["release_verified"] and actor.index == 0
        assert len(result["strokes"]) == 60
        assert len(result["samples"]) == 4255
        cmds = np.array(
            [row["units"] for row in result["delivery_trace"]["upper_body"]]
        )
        relative = cmds - [475, 503]
        np.testing.assert_array_equal(relative[:, 0], -relative[:, 1])
        assert (relative.min(axis=0) == -30).all() and (
            relative.max(axis=0) == 30
        ).all()
        assert np.abs(np.diff(cmds, axis=0)).max() == 1
        for motor in (32, 42):
            for a in (-30, -20, -10, 10, 20, 30):
                metric = result["metrics"][f"{motor}/{a:+d}"]
                assert metric["passed"] == metric["trials"] == 5
                assert metric["median_return"] == abs(a)
                assert metric["repeatability_std_units"] == 0
                assert metric["median_response_ms"] == pytest.approx(35)
        assert not yaml.safe_load(path.read_text())["timing"]["qualified"]
    elif success:
        n = abs(displacement) if hold_42 else 0
        assert actor.index == delivery.STEPS + n + 1
        if hold_42:
            held = result["held_home"]
            assert held["preflight_units"] == [[503 + displacement]] * 2
            assert held["alignment_ticks"] == n
            assert held["alignment_writes"] == n
            assert held["settling_units"] == [503] * 3
        assert result["release_verified"]
        for role, worker in workers.items():
            assert result["metrics"][role]["moving_batches"] == 20
            trajectory = np.array([b["units"] for b in worker.delivery_trace])
            for i, motor in enumerate(worker.motors):
                if hold_42 and motor.servo_id == 42:
                    expected = 503 + np.sign(displacement) * np.arange(n - 1, -1, -1)
                    np.testing.assert_array_equal(trajectory[:n, i], expected)
                    assert (trajectory[n:, i] == 503).all()
                    assert result["held_home"]["max_error_units"] == 0
                    assert result["metrics"][role]["individual_writes"] == 120
                else:
                    assert np.ptp(trajectory[:, i]) == 10
                    assert np.ptp(trajectory[:n + delivery.HOLD, i]) == 0
            assert np.abs(np.diff(trajectory, axis=0)).max() == 1
            np.testing.assert_array_equal(trajectory[n], trajectory[-1])
        assert not yaml.safe_load(path.read_text())["timing"]["qualified"]


def test_stand_keeps_an_existing_gc_pause_on_error(monkeypatch):
    import gc
    from wr2.tools import qualify_delivery, qualify_stand

    def fail(*args, **kwargs):
        assert not gc.isenabled()
        raise RuntimeError("startup failure")

    monkeypatch.setattr(qualify_stand, "exercise", fail)
    backend = SimpleNamespace(workers={}, close=lambda: None)
    enabled = gc.isenabled()
    try:
        gc.disable()
        report = qualify_delivery.run_check(backend, None, {}, stand=True)
        assert report["errors"] == ["startup failure"]
        assert not gc.isenabled()
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize(
    "request_motion, passed, launch",
    [
        (None, True, False),
        ("delivery", False, False),
        ("delivery", True, True),
        ("hold_42", False, False),
        ("hold_42", True, True),
        ("elbows", False, False),
        ("elbows", True, True),
        ("stand", False, False),
        ("stand", True, True),
        ("diagnostic", True, True),
        ("walk", False, False),
        ("walk", True, True),
        ("measure_stand", False, False),
        ("measure_stand", True, True),
        ("setup_stand", False, False),
        ("setup_stand", True, True),
        ("review", False, False),
        ("review", True, True),
    ],
)
def test_mac_offers_delivery_only_after_explicit_request_and_read_only_pass(
    tmp_path, monkeypatch, capsys, contract, request_motion, passed, launch
):
    from wr2.tools import qualify_runtime as runtime

    calls = []
    supported = request_motion in ("walk", "measure_stand", "setup_stand")
    if request_motion == "setup_stand":
        (tmp_path / "wr2/descriptions/wr2").mkdir(parents=True)
    evidence = {"delivery_session": "prior", "delivery_review": {"session": "latest"}}

    class Pi:
        target = "fixture"
        repository = "/fixture"
        options = []

        def python(self, *_):
            return "1"

        def copy(self, local, remote, download=False):
            if download and local.name == "right_leg.usbmon":
                assert request_motion == "setup_stand"
                local.write_text("USB trace")
            if download and local.name in (
                "delivery.json",
                "elbows.json",
                "stand.json",
                "walk.json",
                "standing_orientation.json",
                "standing_setup.json",
            ):
                local.write_text(
                    json.dumps(
                        dict(
                            passed=request_motion != "diagnostic",
                            completed=True,
                            saved_pose=dict(
                                version=1,
                                model_sha256=contract.model_sha256,
                                joint_rad=dict(
                                    zip(
                                        contract.actuator_names,
                                        contract.observation_home_rad,
                                    )
                                ),
                            ),
                            execution_passed=True,
                            stability={"passed": True},
                            pitch_in_range=True,
                            level_comparison=dict(
                                level_pitch_deg=2.4,
                                imu_pitch_deg=2.5,
                                error_deg=0.1,
                                sample_delay_ms=4.2,
                                within_tolerance=True,
                            )
                            if request_motion == "measure_stand"
                            else None,
                            pose_verified=request_motion != "diagnostic",
                            command_trace_verified=True,
                            release_verified=True,
                            **evidence,
                        )
                    )
                )

    def ssh(args):
        calls.append(args)
        if request_motion == "measure_stand" and len(calls) == 1:
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)

    bundle = SimpleNamespace(root=tmp_path, manifest={}, contract=contract)
    config = {
        "imu": {
            "sensor": "icm45686",
            "level_quat_wxyz": [1, 0, 0, 0],
            "calibration": {
                "gyro_bias_rad_s": [0] * 3,
                "accel_bias_m_s2": [0] * 3,
                "accel_scale": [1] * 3,
            },
        }
    }
    monkeypatch.setattr(runtime, "Remote", lambda host: Pi())
    monkeypatch.setattr(
        runtime, "git", lambda root, cmd, *args: "" if cmd == "status" else "test"
    )
    monkeypatch.setattr(runtime, "digest", lambda _: "test")
    monkeypatch.setattr(runtime.PolicyBundle, "load", lambda _: bundle)
    monkeypatch.setattr(
        runtime.HardwareBuild, "load", lambda *_: SimpleNamespace(config=config)
    )
    monkeypatch.setattr(runtime.launcher, "ROOT", tmp_path)
    monkeypatch.setattr(
        runtime.launcher,
        "prepare_pi",
        lambda remote, local, manifest: local.mkdir(parents=True),
    )

    def summarize(
        *args, stand=False, walk=False, walk_policy=None, diagnostic_only=False
    ):
        assert stand == (request_motion in ("stand", "review", "diagnostic"))
        assert diagnostic_only == (stand or supported or request_motion is None)
        assert walk == supported
        if request_motion in ("measure_stand", "setup_stand"):
            assert walk_policy is None
            return dict(
                passed=passed,
                errors=[],
                diagnostic_only=True,
                shutdown_complete=passed,
                fault_type="StaleImuError",
                warnings=[dict(kind="read_only", message="IMU late")],
            )
        elif walk:
            assert walk_policy.walk_command == [0.045, 0, 0]
            assert walk_policy.tempo_divisor == 1
        return {"passed": passed, "errors": []}

    monkeypatch.setattr(runtime, "summarize", summarize)
    monkeypatch.setattr(runtime.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(runtime.subprocess, "run", ssh)
    reviewed = []
    monkeypatch.setattr(
        "wr2.tools.qualify_stand.assess", lambda *args, **kwargs: reviewed.append(args)
    )
    mode = {request_motion: True} if request_motion else {}
    if request_motion == "setup_stand":
        mode["usbmon"] = True
    if request_motion == "diagnostic":
        mode = dict(stand=True)
    if supported:
        evidence.update(stand_session="stand", stand_sha256="matching")
        monkeypatch.setattr(
            "wr2.tools.qualify_walk.evidence", lambda *a, **kw: evidence
        )
    if request_motion == "walk":
        mode.update(speed=0.045, tempo="normal")
        monkeypatch.setattr("wr2.tools.qualify_walk.OnnxPolicy", lambda b: Actor())
        monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    if request_motion == "hold_42":
        mode["delivery"] = True
    if request_motion == "review":
        monkeypatch.setattr(
            "wr2.tools.qualify_stand.delivery_evidence", lambda *a, **kw: evidence
        )
        mode = dict(stand=True, reviewed_delivery="latest")
    trace = request_motion is None or supported
    assert runtime.run("fixture", tmp_path, diagnose_timing=trace, **mode) == int(
        not passed
    )
    assert "--read-only" in calls[0][-1]
    assert ("--diagnose-timing" in calls[0][-1]) == trace
    assert len(calls) == 1 + int(launch)
    assert len(reviewed) == int(launch and (mode.get("stand", False) or supported))
    if request_motion == "walk":
        assert (
            "--walk-preflight normal --action-delay-steps 0 --command 0.045 0.0 0.0"
            in calls[0][-1]
        )
        output = capsys.readouterr().out
        assert "[deploy] START" in output and "[read_only] START" in output
        assert ("[read_only] PASSED" if passed else "[read_only] FAILED") in output
        assert ("[collect] DONE" in output) == launch
        assert ("[Mac replay] DONE" in output) == launch
    if launch:
        assert "-t" in calls[1]
        if request_motion == "setup_stand":
            assert (
                "wr2.tools.setup_standing" in calls[1][-1]
                and "--stand-sha256 matching" in calls[1][-1]
                and "--usbmon" in calls[1][-1]
            )
            assert next(tmp_path.rglob("right_leg.usbmon")).read_text() == "USB trace"
            assert "--walk" not in calls[1][-1]
            assert (tmp_path / "wr2/descriptions/wr2/standing_pose.json").exists()
            return
        assert "wr2.tools.qualify_delivery" in calls[1][-1]
        assert ("--elbows" in calls[1][-1]) == (request_motion == "elbows")
        assert ("--hold-42" in calls[1][-1]) == (request_motion == "hold_42")
        assert ("--stand" in calls[1][-1]) == mode.get("stand", False)
        assert ("--walk matching" in calls[1][-1]) == (request_motion == "walk")
        assert ("--diagnose-timing" in calls[1][-1]) == supported
        if request_motion == "measure_stand":
            assert "--measure-stand matching" in calls[1][-1]
            assert "--walk" not in calls[1][-1]
            assert "--speed" not in calls[1][-1]
            output = capsys.readouterr().out
            assert "[read_only] DIAGNOSTIC" in output and "IMU late" in output
            assert "standing_orientation.json" in output and "sample 4.20 ms" in output
            assert not list(tmp_path.rglob("walk_review.json"))
        if request_motion == "walk":
            assert "--speed 0.045 --tempo normal" in calls[1][-1]
        assert ("--reviewed-delivery latest" in calls[1][-1]) == (
            request_motion == "review"
        )
        if request_motion == "review":
            assert " --delivery " not in calls[1][-1]


def check_short_return_review(result, build, contract):
    from wr2.policies.run_policy import json_value
    from wr2.tools.qualify_stand import review_return

    log = json.loads(json.dumps(result, default=json_value))
    for i, tick in enumerate(log["ticks"]):
        tick["imu"]["sample_count"] = i * 4
        for bus in tick["buses"].values():
            bus["replaced_targets"] = 0
    # A failed endpoint check can interrupt the last duplicate hold at shutdown.
    for trace in log["delivery_trace"].values():
        trace.pop()
    saved = json.dumps(log)
    review = review_return(log, build, contract)
    assert review["joint"] == "right_hip_pitch" and review["travel_units"] == 4
    assert json.dumps(log) == saved and log["passed"] is False
    for key, value in [("finish_s", 9999), ("writes", 0)]:
        damaged = json.loads(saved)
        damaged["delivery_trace"]["left_leg"][60][key] = value
        with pytest.raises(ValueError):
            review_return(damaged, build, contract)
    log["errors"].append("unrelated fault")
    with pytest.raises(ValueError, match="fault"):
        review_return(log, build, contract)
    log = json.loads(saved)
    log["ticks"][4]["buses"]["left_leg"]["position_age_s"][0] = 1.0
    with pytest.raises(ValueError, match="feedback"):
        review_return(log, build, contract)
    log = json.loads(saved)
    log["position_retries"][-1]["joints"]["right_hip_pitch"]["after_units"] = [481] * 3
    with pytest.raises(ValueError):
        review_return(log, build, contract)


@pytest.mark.parametrize("answers,code,calls", [(["q"], 1, 1), (["", "r"], 0, 2)])
@pytest.mark.parametrize("failure", [1, RuntimeError("No powered test report")])
def test_measurement_cli_waits_for_operator_after_failure(
    monkeypatch, answers, code, calls, failure
):
    from wr2.tools import qualify_runtime

    monkeypatch.setattr(sys, "argv", ["qualify_runtime", "--measure-stand"])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with (
        patch.object(qualify_runtime, "run", side_effect=[failure, 0]) as run,
        patch("builtins.input", side_effect=answers),
    ):
        with pytest.raises(SystemExit) as exit:
            qualify_runtime.main()
        assert exit.value.code == code and run.call_count == calls


def test_hold_42_is_only_a_delivery_modifier():
    from wr2.tools.qualify_runtime import run

    with pytest.raises(ValueError, match="requires --delivery"):
        run("fixture", None, hold_42=True)
    with pytest.raises(ValueError, match="either"):
        run("fixture", None, hold_42=True, delivery=True, elbows=True)
    with pytest.raises(ValueError, match="either"):
        run("fixture", None, delivery=True, stand=True)
    with pytest.raises(ValueError, match="requires --stand"):
        run("fixture", None, delivery=True, reviewed_delivery="latest")
    with pytest.raises(ValueError, match="either"):
        run("fixture", None, walk=True, stand=True)
    with pytest.raises(ValueError, match="either"):
        run("fixture", None, walk=True, measure_stand=True)
    with pytest.raises(ValueError, match="require --walk"):
        run("fixture", None, measure_stand=True, speed=0.05)
    with pytest.raises(ValueError, match="require --walk"):
        run("fixture", None, speed=0.05)
    with pytest.raises(ValueError, match="require --walk"):
        run("fixture", None, stand=True, tempo="half")


@pytest.mark.parametrize("direction", [-1, 1])
def test_forward_stance_mirrors_joint_axes_and_refuses_clipping(contract, direction):
    from wr2.tools.qualify_stand import forward_stance

    build = make_hardware(contract, direction)
    pose = forward_stance(build, contract)
    assert set(pose["hips"]) == {"left_hip_pitch", "right_hip_pitch"}
    for side, count in (("left", -22), ("right", 22)):
        hip = pose["hips"][f"{side}_hip_pitch"]
        assert hip["target_units"] - hip["nominal_units"] == direction * count
    i = contract.actuator_names.index("left_hip_pitch")
    low = list(contract.lower_rad)
    low[i] = contract.observation_home_rad[i] - 10 * contract.command_resolution_rad
    with pytest.raises(ValueError, match="outside model limits for left_hip_pitch"):
        forward_stance(build, replace(contract, lower_rad=tuple(low)))


def test_level_input_is_nonblocking_and_requires_direction(monkeypatch):
    import os
    import pty
    from wr2.tools.qualify_stand import parse_level, poll_level_input

    master, slave = pty.openpty()
    with (
        os.fdopen(slave, "r") as terminal,
        os.fdopen(master, "wb", buffering=0) as remote,
    ):
        monkeypatch.setattr(sys, "stdin", terminal)
        remote.write(b"-0.")
        assert poll_level_input() is None
        remote.write(b"8\n")
        assert parse_level(poll_level_input()) == -0.8
        remote.write(b"Q\n")
        assert poll_level_input() == "Q"
        for key in "fFbB":
            remote.write((key + "\n").encode())
            assert poll_level_input() == key
        remote.write(b"\x04")
        with pytest.raises(EOFError):
            poll_level_input()
    assert parse_level("+0.8") == 0.8 and parse_level("+2.5°") == 2.5
    assert parse_level("-3.1") == -3.1 and parse_level("0") == 0
    for text in (
        "",
        "0.8",
        "nan",
        "+inf",
        "3 backward",
        "2.5 forward",
        "-3 forward",
        "+99",
    ):
        with pytest.raises(ValueError):
            parse_level(text)


def test_standing_angles_only_count_distinct_hold_samples():
    from wr2.tools.qualify_stand import standing_orientation

    first = dict(phase="stand", imu={"sample_count": 5}, pitch_deg=-4, roll_deg=1)
    last = dict(phase="stand", imu={"sample_count": 6}, pitch_deg=-2, roll_deg=-1)
    report = standing_orientation(
        [{"phase": "prepare"}, first, first, last, {"phase": "walk"}]
    )
    assert report == dict(
        ticks=3,
        distinct_samples=2,
        mean_pitch_deg=-3,
        mean_roll_deg=0,
        std_pitch_deg=1,
        std_roll_deg=1,
    )


def test_walk_can_reuse_the_same_fresh_imu_after_handoff():
    from wr2.tools.qualify_walk import _check_imu_progress

    prior = dict(
        phase="walk",
        imu=dict(sample_count=50),
        observation_s=1.0,
        imu_age_s=[0.001] * 2,
    )
    repeat = dict(imu=dict(sample_count=50), imu_age_s=[0.021] * 2)
    assert _check_imu_progress(prior, repeat, 1.02, 0.02)
    with pytest.raises(RuntimeError, match="handoff"):
        _check_imu_progress(dict(prior, phase="stand"), repeat, 1.02, 0.02)
    with pytest.raises(RuntimeError, match="timestamps"):
        _check_imu_progress(prior, repeat, 1.03, 0.02)
    with pytest.raises(RuntimeError, match="did not advance"):
        _check_imu_progress(prior, dict(repeat, imu=dict(sample_count=49)), 1.02, 0.02)


def test_trial_speed_and_tempo_are_independent(contract):
    from wr2.tools.qualify_walk import TrialPolicy, trial_step

    default = TrialPolicy(contract, Actor())
    normal = TrialPolicy(contract, Actor(), tempo="normal")
    slower = TrialPolicy(contract, Actor(), speed=0.04)
    assert (
        default.walk_command
        == normal.walk_command
        == [0.06 * contract.normalization_scale, 0, 0]
    )
    assert slower.walk_command == [0.04, 0, 0] and slower.speed_warning
    assert default.gait_cycle_s == slower.gait_cycle_s == 2 * normal.gait_cycle_s
    assert normal.max_target_step_rad == contract.max_target_step_rad
    assert default.max_target_step_rad == slower.max_target_step_rad
    assert "normal tempo" in normal.description and "half tempo" in slower.description
    for speed in (0, -1, 0.17, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="--speed"):
            TrialPolicy(contract, Actor(), speed=speed)
    with pytest.raises(ValueError, match="--tempo"):
        TrialPolicy(contract, Actor(), tempo="faster")
    for policy in (
        default,
        normal,
        slower,
        TrialPolicy(contract, Actor(), speed=contract.command_upper[0]),
    ):
        policy.reset()
        _, values = trial_step(policy, MockBackend(contract).read(), "walk", 0)
        assert values["command"] == policy.walk_command
        assert values["actor_input"][2] == pytest.approx(
            policy.walk_command[0] / contract.normalization_scale
        )


def test_read_only_qualification_requires_real_feedback_and_complete_log(
    contract, tmp_path
):
    from wr2.tools.qualify_runtime import summarize
    import yaml

    config = make_hardware(contract).config
    config["timing"]["qualified"] = False
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(config))
    build = HardwareBuild.load(path, contract)
    log = tmp_path / "ticks.jsonl"
    rows = [{"event": "start", "read_only": True, "max_steps": 4}]
    for index in range(4):
        buses = {}
        for role, motors in build.boards.items():
            buses[role] = dict(
                position_age_s=[0.01] * len(motors),
                health=[[29, 12.2, 0] for m in motors],
                health_time_s=[[0.0, 0.0, index // 2 * 0.04] for m in motors],
                health_age_s=[[0.1, 0.2, 0.3]] * len(motors),
                write_commands=0,
                last_submit_s=None,
            )
        rows.append(
            dict(
                event="tick",
                index=index,
                time_s=index * 0.02,
                observation_time_s=index * 0.02,
                read_s=0.001,
                inference_s=0.001,
                submit_s=0,
                action=[0] * 12,
                actor_input=[0] * contract.observation_size,
                hardware=dict(
                    buses=buses,
                    imu_age_s=[0.002, 0.002],
                    imu=dict(sample_count=500 + 4 * index, max_sample_gap_s=0.006),
                ),
            )
        )
    rows.extend([dict(event="complete", time_s=0.08), dict(event="disabled")])

    def check(
        records, *, stand=False, walk=False, walk_policy=None, diagnostic_only=False
    ):
        log.write_text("".join(json.dumps(r) + "\n" for r in records))
        return summarize(
            log,
            build,
            contract,
            steps=4,
            stand=stand,
            walk=walk,
            walk_policy=walk_policy,
            diagnostic_only=diagnostic_only,
        )

    summary = check(rows)
    assert summary["passed"] and summary["imu_hz"] == pytest.approx(200)
    for row in rows[1:5]:
        row["hardware"]["buses"]["left_leg"]["health"][1][2] = 1
    loaded = check(rows)
    assert loaded["passed"] and loaded["torque_on_samples"] == {"left_hip_roll": 2}
    assert "torque ON" in loaded["warnings"][0]["message"]
    assert not loaded["errors"]
    for row in rows[1:5]:
        row["hardware"]["buses"]["left_leg"]["health"][1][2] = 0
    assert len(summary["max_position_age_s"]) == 19
    assert "io_retries" not in summary  # Older logs did not record bus retries.
    rows[0]["action_delay_steps"] = 0
    for t in rows[1:5]:
        t["command"] = [0.06 * contract.normalization_scale, 0.0, 0.0]
    assert not check(rows, walk=True)["passed"]
    rows[0]["tempo_divisor"] = 2
    walking = check(rows, walk=True)
    assert walking["passed"]
    hot = json.loads(json.dumps(rows))
    hot[2]["hardware"]["buses"]["left_leg"]["health"][1][0] = 80
    hot[2]["hardware"]["buses"]["right_leg"]["health"][2][1] = 8.9
    review = check(hot, walk=True, diagnostic_only=True)
    assert review["passed"] and review["ticks"] == 4
    assert any("80°C" in w["message"] for w in review["warnings"])
    assert any("voltage outside" in w["message"] for w in review["warnings"])
    assert not check(hot)["passed"]
    partial = json.loads(json.dumps(rows))
    leg = partial[1]["hardware"]["buses"]["left_leg"]
    leg["health"][1][2] = leg["health_time_s"][1][2] = None
    leg["health_age_s"][1][2] = None
    leg["position_age_s"][2] = None
    partial[2]["hardware"]["buses"]["left_leg"]["health"][1][2] = 1
    partial[2]["hardware"]["buses"]["upper_body"].pop("health_age_s")
    partial[3]["hardware"]["buses"]["right_leg"].pop("health")
    for row in partial[1:5]:
        row["hardware"]["buses"]["right_leg"]["position_age_s"][1] = None
    partial[4]["hardware"]["buses"]["left_leg"]["health_misses"] = [[0, 0, 4]] + [
        [0, 0, 0]
    ] * 5
    missing = check(partial, walk=True)
    assert missing["passed"] and not missing["errors"]
    assert missing["torque_on_samples"] == {"left_hip_roll": 1}
    assert missing["max_position_age_s"]["left_hip_yaw"] == 0.01
    assert missing["max_position_age_s"]["right_hip_roll"] is None
    json.dumps(missing, allow_nan=False)
    assert any(
        w["kind"] == "missed_replies" and w["health"] == 4 for w in missing["warnings"]
    )
    assert any(w["kind"] == "missing_feedback" for w in missing["warnings"])
    assert not check(partial)["passed"]
    partial[1]["hardware"]["buses"]["left_leg"]["write_commands"] = 1
    assert not check(partial, walk=True)["passed"]
    late = json.loads(json.dumps(rows))
    for i in (1, 2):
        late[i]["hardware"]["buses"]["left_leg"]["position_age_s"][1:3] = [
            0.10774,
            0.10517,
        ]
    late[2]["hardware"]["buses"]["right_leg"]["health_age_s"][0][1] = 3.1
    preflight = check(late, walk=True)
    assert preflight["passed"] and not preflight["errors"]
    assert preflight["max_position_age_s"]["left_hip_roll"] == 0.10774
    assert len(preflight["warnings"]) == 3
    roll, yaw, health = preflight["warnings"]
    assert roll["joint"] == "left_hip_roll" and "107.74 ms" in roll["message"]
    assert roll["ticks"] == 2 and roll["first_tick"] == 0
    assert yaw["joint"] == "left_hip_yaw" and "105.17 ms" in yaw["message"]
    assert health["joint"] == "right_hip_pitch" and "Health age" in health["message"]
    assert not check(late)["passed"]  # Command delivery still requires fresh feedback.
    late[1]["hardware"]["buses"]["left_leg"]["position_age_s"][1] = -0.1
    assert not check(late, walk=True)["passed"]
    noisy = json.loads(json.dumps(rows))
    noisy[1]["hardware"]["buses"]["left_leg"]["position_age_s"][0] = 0.2
    noisy[1]["hardware"]["buses"]["right_leg"]["health_age_s"][0][1] = 9
    noisy[2]["hardware"]["imu_age_s"] = [0.07, 0.07]
    noisy[2]["time_s"] = 0.03
    reviewed = check(noisy, walk=True, diagnostic_only=True)
    assert reviewed["passed"] and not reviewed["errors"]
    details = [w["message"] for w in reviewed["warnings"]]
    for name in ("Encoder age", "Health age", "IMU rate", "Control tick"):
        assert any(name in msg for msg in details)
    assert not check(noisy, walk=True)["passed"]
    noisy[1]["hardware"]["buses"]["left_leg"]["write_commands"] = 1
    assert not check(noisy, walk=True, diagnostic_only=True)["passed"]
    early = [
        rows[0],
        dict(event="fault", type="StaleImuError", reason="stale IMU"),
        rows[-1],
    ]
    assert check(early, diagnostic_only=True)["passed"]
    assert not check(early[:-1], diagnostic_only=True)["passed"]
    early[1]["type"] = "KeyboardInterrupt"
    assert not check(early, diagnostic_only=True)["passed"]
    from wr2.tools.qualify_walk import TrialPolicy

    for other in (
        TrialPolicy(contract, Actor(), speed=0.055),
        TrialPolicy(contract, Actor(), tempo="normal"),
    ):
        assert not check(rows, walk=True, walk_policy=other)["passed"]
    assert walking["read_only_stage"] == dict(
        start_s=0, end_s=0.08, elapsed_s=0.08, planned_ticks=4, completed_ticks=4
    )
    rows[0]["action_delay_steps"] = 1
    assert not check(rows, walk=True)["passed"]
    rows[0]["action_delay_steps"] = 0
    rows[1]["command"][0] = 0.0
    assert not check(rows, walk=True)["passed"]
    rows[1]["command"][0] = 0.06 * contract.normalization_scale
    # General qualification still requires a new IMU reading at every tick.
    rows[3]["hardware"]["imu"]["sample_count"] = 504
    rows[3]["hardware"]["imu_age_s"] = [0.022, 0.022]
    repeated = check(rows)
    assert not repeated["passed"] and repeated["imu_stalled_ticks"] == [2]
    assert repeated["imu_hz"] == pytest.approx(200)
    assert not check(rows, walk=True)["passed"]
    # Only the suspended diagnostic accepts an isolated, recovered cached sample.
    recovered = check(rows, stand=True)
    assert recovered["passed"] and recovered["imu_stalled_ticks"] == [2]
    assert recovered["warnings"] == [
        dict(kind="imu_repeat", tick=2, age_s=0.022, sample_count=504, recovered_tick=3)
    ]
    assert recovered["imu_hz"] == pytest.approx(200)
    assert "suspended standing" in recovered["scope"]
    imu = rows[3]["hardware"]["imu"]
    imu["max_sample_gap_s"] = 0.051
    assert not check(rows, stand=True)["passed"]
    imu["max_sample_gap_s"] = 0.006
    rows[2]["hardware"]["imu_age_s"] = [0.031, 0.031]
    rows[3]["hardware"]["imu_age_s"] = [0.051, 0.051]
    assert not check(rows, stand=True)["passed"]
    rows[2]["hardware"]["imu_age_s"] = [0.002, 0.002]
    # Two consecutive repeats, followed by recovery with a valid overall rate.
    rows[2]["hardware"]["imu"]["sample_count"] = 500
    rows[2]["hardware"]["imu_age_s"] = [0.022, 0.022]
    imu["sample_count"] = 500
    rows[3]["hardware"]["imu_age_s"] = [0.042, 0.042]
    assert not check(rows, stand=True)["passed"]
    rows[2]["hardware"]["imu"]["sample_count"] = 504
    rows[2]["hardware"]["imu_age_s"] = [0.002, 0.002]
    for count, ages in (
        (503, [0.022, 0.022]),  # counter regressed
        (504, [0.002, 0.002]),  # time advanced without a new sample
        (508, [0.022, 0.022]),  # new count with an old timestamp
        (504, [0.022, 0.002]),  # mismatched orientation and gyro
        (504, [0.023, 0.023]),  # time went backwards
    ):
        imu["sample_count"] = count
        rows[3]["hardware"]["imu_age_s"] = ages
        assert not check(rows, stand=True)["passed"]
    # A cached final tick has no subsequent recovery evidence.
    rows[3]["hardware"]["imu"]["sample_count"] = 508
    rows[3]["hardware"]["imu_age_s"] = [0.002, 0.002]
    rows[4]["hardware"]["imu"]["sample_count"] = 508
    rows[4]["hardware"]["imu_age_s"] = [0.022, 0.022]
    assert not check(rows, stand=True)["passed"]
    rows[4]["hardware"]["imu"]["sample_count"] = 512
    rows[4]["hardware"]["imu_age_s"] = [0.002, 0.002]
    bus = rows[3]["hardware"]["buses"]["left_leg"]
    bus.update(
        read_retries=3,
        write_retries=0,
        position_misses=[0] * 5 + [3],
        position_recoveries=[0] * 5 + [1],
        max_position_read_s=0.009,
    )
    partial = check(rows[:4] + [dict(event="fault", reason="stale ankle"), rows[-1]])
    assert not partial["passed"] and partial["ticks"] == 3
    assert partial["shutdown_complete"] and "stale ankle" in partial["errors"]
    assert partial["position_misses"]["left_ankle_roll"] == 3
    assert partial["position_recoveries"]["left_ankle_roll"] == 1
    assert partial["io_retries"]["left_leg"] == {"read": 3, "write": 0}
    assert partial["max_position_read_s"]["left_leg"] == 0.009
    assert partial["max_position_age_s"]["left_ankle_roll"] == 0.01
    assert not check(rows[:-1])["passed"]
    assert not check(rows[:2] + rows[3:])["passed"]
    rows[2]["hardware"]["buses"]["left_leg"]["write_commands"] = 1
    assert not check(rows)["passed"]
    rows[2]["hardware"]["buses"]["left_leg"]["write_commands"] = 0
    rows[2]["time_s"] += 0.01
    assert not check(rows)["passed"]
    rows[2]["time_s"] -= 0.01
    rows[2]["hardware"]["buses"]["upper_body"]["position_age_s"][0] = 0.5
    assert not check(rows)["passed"]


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


def test_stand_requires_last_successful_matching_delivery(tmp_path):
    import yaml
    from wr2.tools.qualify_stand import delivery_evidence

    build = SimpleNamespace(
        config={"zero": 491}, boards={"left_leg": [], "right_leg": [], "upper_body": []}
    )
    bundle = SimpleNamespace(manifest={"sha256": {"contract.json": "A"}})
    with pytest.raises(ValueError, match="delivery"):
        delivery_evidence(tmp_path, build, bundle)
    path = tmp_path / "20261225_190216_863635"
    (path / "bundle").mkdir(parents=True)
    (path / "bundle/manifest.json").write_text(json.dumps(bundle.manifest))
    (path / "manifest.json").write_text(
        json.dumps(dict(host="wrdev.local", bundle=bundle.manifest))
    )
    (path / "motors.yml").write_text(yaml.safe_dump(build.config))
    report = dict(
        passed=True,
        all_torque_enabled=True,
        shutdown_complete=True,
        release_verified=True,
        errors=[],
        metrics={k: {} for k in build.boards},
    )
    (path / "delivery.json").write_text(json.dumps(report))
    assert delivery_evidence(tmp_path, build, bundle) == dict(
        delivery_session=path.name
    )
    assert delivery_evidence(tmp_path, build, bundle, host="wrdev.local") == dict(
        delivery_session=path.name
    )
    with pytest.raises(ValueError, match="delivery"):
        delivery_evidence(tmp_path, build, bundle, host="other")
    build.config["zero"] += 1
    with pytest.raises(ValueError, match="changed"):
        delivery_evidence(tmp_path, build, bundle)
    build.config["zero"] -= 1
    bundle.manifest["sha256"]["contract.json"] = "B"
    with pytest.raises(ValueError, match="changed"):
        delivery_evidence(tmp_path, build, bundle)
    newer = tmp_path / "20261226_001122_111111"
    (newer / "bundle").mkdir(parents=True)
    (newer / "bundle/manifest.json").write_text(json.dumps(bundle.manifest))
    (newer / "delivery.json").write_text(
        json.dumps(dict(report, release_verified=False))
    )
    with pytest.raises(ValueError, match="verified release"):
        delivery_evidence(tmp_path, build, bundle)
    with pytest.raises(ValueError, match="latest"):
        delivery_evidence(tmp_path, build, bundle, reviewed_delivery=path.name)
    with pytest.raises(ValueError, match="verified release"):
        delivery_evidence(tmp_path, build, bundle, reviewed_delivery=newer.name)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "cancel",
        "moved",
        "eeprom",
        "wrong_id",
        "late",
        "slight_lateness",
        "repeated_lateness",
        "missing_command",
        "stuck",
        "catch_up",
        "return_lag",
        "excess_error",
        "repeated_lag",
        "ramp_stale",
        "brief_gap",
        "hold_gap",
        "verify_gap",
        "exit_gap",
        "settle_gap",
        "lost_encoder",
        "offline_joint",
        "one_reply",
        "slow_sweep",
        "pending_command",
        "suspect_board",
        "rejoin",
        "bus_silent",
        "health_gap",
        "gap_and_heat",
        "ankle_verify",
        "isolated_misses",
        "cached_miss",
        "double_miss",
        "boundary_miss",
        "return_miss",
        "zero_retry",
        "home_retry",
        "hold_retry",
        "short_approach",
        "zero_limit",
        "elbow_hold_miss",
        "hold_hard_limit",
        "unsettled_home",
        "drift",
        "elbow_return_drift",
        "reviewed",
        "review_far",
        "review_moved",
        "review_drift",
        "walk",
        "walk_custom",
        "walk_delivery_jitter",
        "walk_delivery_timeout",
        "walk_displaced",
        "walk_zero_stuck",
        "walk_zero_retry",
        "walk_zero_limit",
        "walk_moved",
        "walk_cancel",
        "walk_unverified",
        "walk_tilt",
        "walk_return_tilt",
        "walk_unstable_exit",
        "walk_imu_recover",
        "walk_imu_between",
        "walk_imu_stalled",
        "walk_imu_twice",
        "walk_imu_moving",
        "walk_imu_old_count",
        "walk_imu_ramp",
        "walk_imu_active",
        "walk_imu_handoff",
        "walk_measure",
        "walk_measure_setup",
        "walk_measure_setup_quit",
        "walk_measure_setup_limit",
        "walk_measure_setup_unsteady",
        "walk_measure_setup_forward_tilt",
        "walk_measure_setup_backward_tilt",
        "walk_measure_gc",
        "walk_measure_encoder_delay",
        "walk_measure_ramp_delay",
        "walk_measure_ramp_and_release_fault",
        "walk_measure_encoder_stalled",
        "walk_measure_late_level",
        "walk_measure_backward",
        "walk_measure_too_far",
        "walk_measure_unsteady",
        "walk_measure_limit",
        "walk_measure_cancel",
        "walk_measure_quit",
        "walk_measure_disconnect",
        "walk_measure_mismatch",
        "walk_measure_stuck",
        "walk_measure_stale",
        "walk_limit",
        "walk_late",
        "walk_late_recovered",
        "walk_stale",
        "walk_partial_encoder",
        "walk_low_voltage",
        "walk_high_voltage",
        "walk_voltage_prepare",
        "walk_voltage_hard_low",
        "walk_voltage_hard_high",
        "walk_voltage_and_heat",
        "walk_torque_loss",
        "walk_torque_imu_failure",
        "walk_torque_unverified_release",
        "walk_invalid",
        "walk_no_evidence",
        "tilt",
        "stale",
        "imu_repeat",
        "unload",
        "interrupt",
    ],
)
def test_suspended_standing_trial(contract, tmp_path, monkeypatch, fault):
    import gc
    import yaml
    from wr2.tools import qualify_delivery, qualify_stand, qualify_walk
    from wr2.policies.run_policy import json_value

    walk = bool(fault and fault.startswith("walk"))
    measure = walk and fault.startswith("walk_measure")
    setup = measure and fault.startswith("walk_measure_setup")
    tilt_setup = fault in (
        "walk_measure_setup_forward_tilt",
        "walk_measure_setup_backward_tilt",
    )

    # The deployed bundle uses a deeper knee bend than the generic test model.
    home = list(contract.observation_home_rad)
    home[contract.actuator_names.index("left_knee_pitch")] = -0.6917080283164978
    if measure:
        home[contract.actuator_names.index("left_hip_pitch")] = -0.29241979122161865
        home[contract.actuator_names.index("right_hip_pitch")] = 0.2924138903617859
    contract = replace(contract, observation_home_rad=tuple(home))
    if walk:
        contract = replace(contract, action_center_rad=tuple(home))
    config = make_hardware(contract, -1).config
    config["timing"]["qualified"] = False
    config["motors"]["right_elbow_pitch"].update(
        id=43 if fault == "wrong_id" else 42, zero_unit=503
    )
    config["motors"]["left_knee_pitch"]["zero_unit"] = 495
    config["motors"]["right_knee_pitch"]["zero_unit"] = 525
    if walk:
        config["motors"]["left_hip_roll"]["zero_unit"] = 508
        config["timing"]["max_imu_age_s"] = 0.05
    if measure:
        config["motors"]["left_hip_pitch"]["zero_unit"] = 528
        config["motors"]["right_hip_pitch"]["zero_unit"] = 491
    for m in config["motors"].values():
        m["zero_unit"] = round(m["zero_unit"])
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    build = HardwareBuild.load(path, contract)
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    zero_ticks = 376 if fault == "walk_displaced" else 84
    zero_duration = zero_ticks + 50
    active_start = zero_duration + 330 + 50 + 250

    class Worker:
        error = None
        replaced_targets = 0
        delivery_trace = None
        armed = closed = False

        def __init__(self, motors):
            self.motors = motors
            self.arm_done = threading.Event()
            self.pos = np.array([round(m.zero_unit) for m in motors])
            for i, m in enumerate(motors):
                if m.name == "right_elbow_pitch":
                    self.pos[i] = 513
                elif fault in ("short_approach", "zero_limit"):
                    idx = contract.actuator_names.index(m.name)
                    self.pos[i] = m.units(home[idx], contract.command_resolution_rad)
                    if m.name == "left_knee_pitch":
                        self.pos[i] = 659

        def start(self):
            self.gc_at_start = gc.isenabled()

        def snapshot(self):
            n = len(self.pos)
            now = clock.now
            stale = self.armed and (
                fault == "stale"
                or (
                    fault == "walk_stale"
                    and len(self.delivery_trace) == active_start + 4
                )
                or (fault == "ramp_stale" and len(self.delivery_trace) > 30)
                or (
                    fault == "walk_measure_stale"
                    and len(self.delivery_trace) > active_start + 10
                )
            )
            stamps = np.full(n, now - int(stale))
            if (
                fault == "walk_partial_encoder"
                and self.armed
                and self.motors[1].name == "left_hip_roll"
            ):
                # Session 20261228_010317_447949, then exercise the same delay
                # at the first walking command and during the return.
                tick = len(self.delivery_trace)
                for first in (zero_duration + 137, active_start - 1, active_start + 251):
                    if first - 5 <= tick < first + 2:
                        stamps[1] = now - 0.10787 - (tick - first) * 0.02
                # Hold the longest-moving joint on its final ramp increment.
                first = zero_duration + 329
                if first - 5 <= tick < first + 2:
                    stamps[3] = now - 0.10787 - (tick - first) * 0.02
            if (
                tilt_setup
                and self.armed
                and len(self.delivery_trace) == active_start + 60
                and self.motors[0].name == "left_hip_pitch"
            ):
                # The same run later lost a hip report while waiting above 5°.
                if not hasattr(self, "gap_start"):
                    self.gap_start = now
                if now - self.gap_start < 0.006:
                    stamps[0] = self.gap_start - 0.10887
            # 20261227_050343_969012: ID 11 was late 14 ticks into preparation.
            if (
                fault
                in ("walk_measure_ramp_delay", "walk_measure_ramp_and_release_fault")
                and self.armed
                and self.motors[1].name == "left_hip_roll"
                and len(self.delivery_trace) == zero_duration + 14
            ):
                if not hasattr(self, "gap_start"):
                    self.gap_start = now
                if (
                    fault == "walk_measure_ramp_and_release_fault"
                    or now - self.gap_start < 0.031
                ):
                    stamps[1] = self.gap_start - 0.10387
            if (
                fault in ("walk_measure_encoder_delay", "walk_measure_encoder_stalled")
                and self.armed
                and len(self.delivery_trace) == active_start + 11
                and self.motors[0].name == "right_hip_pitch"
            ):
                if not hasattr(self, "gap_start"):
                    self.gap_start = now
                if (
                    now - self.gap_start < 0.005
                    or fault == "walk_measure_encoder_stalled"
                ):
                    stamps[2] = self.gap_start - 0.11266
            health = np.tile([28.0, 12.0, float(self.armed)], (n, 1))
            # ID 10 in run 20261226_022025_678405 had a cached reading
            # 103.39 ms old during the hold. Keep that timestamp as it ages.
            gap_tick = {
                "brief_gap": 40,
                "verify_gap": 379,
                "hold_gap": 433,
                "lost_encoder": 433,
                "gap_and_heat": 433,
                "exit_gap": 629,
                "settle_gap": 1009,
            }.get(fault)
            if (
                self.armed
                and gap_tick is not None
                and self.motors[0].name == "left_hip_pitch"
            ):
                elapsed = len(self.delivery_trace) - gap_tick
                if elapsed == -5:
                    self.frozen_at = now - 0.00339
                    self.frozen_pos = self.pos[0]
                if -5 <= elapsed < (4 if fault == "lost_encoder" else 3):
                    stamps[0] = self.frozen_at
                    self.pos[0] = self.frozen_pos
                    if fault == "gap_and_heat" and elapsed == 0:
                        health[0, 0] = 85
            health_stamps = np.full((n, 3), now)
            extra = {}
            if self.armed and self.motors[0].name == "left_hip_pitch":
                tick = len(self.delivery_trace)
                # One fresh voltage sample, cached for several control ticks.
                first = 45 if fault == "walk_voltage_prepare" else active_start + 24
                if first <= tick < first + 4:
                    value = {
                        "walk_low_voltage": 9.412,
                        "walk_high_voltage": 12.811,
                        "walk_voltage_prepare": 9.412,
                        "walk_voltage_hard_low": 8.9,
                        "walk_voltage_hard_high": 13.1,
                        "walk_voltage_and_heat": 9.412,
                    }.get(fault)
                    if value is not None:
                        health[1, 1] = value
                        health_stamps[1, 1] = round(
                            now - (tick - first) * 0.02 - 0.004, 6
                        )
                    if fault == "walk_voltage_and_heat" and tick == first + 1:
                        health[1, 0] = 81
                    if fault and fault.startswith("walk_torque_"):
                        health[1, 2] = 0
                if tick >= 40:
                    if fault == "bus_silent":
                        stamps[:] = now - 1
                        extra["last_position_poll_s"] = now - 0.001
                        extra["silent_ids"] = [m.servo_id for m in self.motors]
                    if fault == "slow_sweep" and tick < 46:
                        stamps[:] = 10.69
                        extra["last_position_poll_s"] = now - 0.001
                        extra["silent_ids"] = [m.servo_id for m in self.motors[:-1]]
                    if fault == "pending_command" and tick == 41:
                        extra["sent_units"] = {
                            self.motors[0].servo_id: int(self.pos[0]) + 1
                        }
                        self.replaced_targets = 1
                    if fault == "suspect_board":
                        # Rejected positions still prove the board is replying.
                        stamps[:] = now - 1
                        extra["last_position_reply_s"] = now - 0.001
                        extra["isolated_ids"] = [m.servo_id for m in self.motors]
                    if fault == "one_reply":
                        stamps[:-1] = now - 2
                    if fault == "offline_joint" or (fault == "rejoin" and tick < 110):
                        stamps[0] = 10.68
                    if fault in ("health_gap", "offline_joint"):
                        health_stamps[0] = 10.68
            if (
                fault == "cached_miss"
                and self.armed
                and len(self.delivery_trace) == 403
            ):
                stamps.fill(now - 0.02)
            return dict(
                position_units=self.pos.copy(),
                velocity_units_s=np.zeros(n),
                position_time_s=stamps,
                health=health,
                health_time_s=health_stamps,
                **extra,
            )

        def arm(self, hold):
            self.arm_units = list(hold)
            self.pos = np.array(hold)
            self.last_sent = self.pos.copy()
            self.armed = True
            self.arm_done.set()

        def check_submission(self, deadline_s=None):
            self.delivery_progress.check_slot(clock.now, queued=False)

        def submit(self, units, *, retry_ids=()):
            i = len(self.delivery_trace)
            if fault == "interrupt" and i == 20:
                raise KeyboardInterrupt()
            latency = 0.004
            queue = 0.001
            if walk:
                seq = self.delivery_progress.submit(clock.now, queued=False)
                role = self.delivery_progress.role
                if fault == "walk_delivery_jitter" and role != "upper_body":
                    if i == active_start:
                        # First two leg batches from run 20261227_004704_278344.
                        queue, latency = (
                            (0.005693, 0.021638)
                            if role == "left_leg"
                            else (0.004018, 0.021311)
                        )
                    elif i == active_start + 1:
                        queue, latency = 0.0056, 0.00604
                if (
                    fault == "walk_delivery_timeout"
                    and role == "right_leg"
                    and i == active_start
                ):
                    latency = 0.041
            if fault == "late" and i == 5:
                latency = 0.026
            if (
                fault == "slight_lateness" and i in (1, 3, 5)
            ) or fault == "repeated_lateness":
                latency = 0.023
            self.delivery_trace.append(
                dict(
                    units=units,
                    writes=int(np.count_nonzero(self.last_sent != units))
                    + len(retry_ids),
                    retry_ids=retry_ids,
                    submit_s=clock.now,
                    start_s=clock.now + queue,
                    finish_s=clock.now + latency,
                )
            )
            if walk:
                self.delivery_trace[-1]["sequence"] = seq
                warning = self.delivery_progress.complete(self.delivery_trace[-1])
                if warning and self.delivery_progress.warn:
                    self.delivery_progress.warn(warning)
            self.last_sent = np.array(units)
            for j, m in enumerate(self.motors):
                self.pos[j] = units[j]
                if m.name == "left_hip_roll" and fault in (
                    "walk_zero_stuck",
                    "walk_zero_retry",
                ):
                    if zero_ticks - 1 <= i and (
                        fault == "walk_zero_stuck" or i < zero_ticks + 2
                    ):
                        self.pos[j] = 515
                if m.name == "left_knee_pitch":
                    if fault in ("stuck", "ramp_stale"):
                        self.pos[j] = 495
                    if fault == "catch_up" and 39 <= i < 48:
                        self.pos[j] -= 10 if i < 43 else 6
                    if fault == "return_lag" and 660 <= i < 670:
                        self.pos[j] += 11
                    if fault == "excess_error" and i == 48:
                        self.pos[j] -= 16
                    if fault == "repeated_lag" and 40 <= i < 310 and i % 11 != 0:
                        self.pos[j] -= 10
                    if fault == "zero_retry" and 990 <= i < 1012:
                        self.pos[j] += 6
                    if fault == "home_retry" and 330 <= i < 382:
                        self.pos[j] -= 6
                    if fault == "hold_retry" and 401 <= i < 407:
                        self.pos[j] -= 6
                    if (fault == "unsettled_home" and i >= 330) or (
                        fault == "walk_unverified" and i >= zero_duration + 330
                    ):
                        self.pos[j] -= 6
                    if fault == "drift" and i >= 401:
                        self.pos[j] -= 6
                    if fault == "isolated_misses" and i in (401, 405, 411, 628):
                        self.pos[j] -= 6
                    if fault == "cached_miss" and i in (401, 402):
                        self.pos[j] -= 6
                    if fault == "double_miss" and i in (401, 403):
                        self.pos[j] += 6 if i == 401 else -6
                    if fault == "boundary_miss" and i in (378, 379):
                        self.pos[j] -= 6
                    if fault == "return_miss" and i == 1008:
                        self.pos[j] += 6
                    if fault == "hold_hard_limit" and i == 401:
                        self.pos[j] -= 16
                if (
                    fault == "ankle_verify"
                    and m.name == "left_ankle_pitch"
                    and 376 <= i <= 378
                ):
                    self.pos[j] -= (6, 5, 4)[i - 376]
                if fault == "elbow_hold_miss" and m.servo_id == 42 and i == 401:
                    self.pos[j] += 6
                if fault == "elbow_return_drift" and m.servo_id == 42 and i == 680:
                    self.pos[j] += 6
                if fault == "review_drift" and m.name == "left_hip_roll" and i == 20:
                    self.pos[j] += 6

        def stop(self):
            self.armed = False

        def join(self):
            self.closed = True
            self.gc_at_join = gc.isenabled()
            if fault in ("unload", "walk_torque_unverified_release") or (
                fault == "walk_measure_ramp_and_release_fault"
                and self.motors[1].name == "left_hip_roll"
            ):
                raise RuntimeError("Unload unverified")
            if fault == "missing_command":
                self.delivery_trace.pop()

    workers = {role: Worker(ms) for role, ms in build.boards.items()}
    review = None
    if (fault and fault.startswith("review")) or fault in (
        "walk_displaced",
        "walk_zero_stuck",
        "walk_zero_retry",
    ):
        leg = workers["left_leg"]
        roll = next(i for i, m in enumerate(leg.motors) if m.name == "left_hip_roll")
        leg.pos[roll] += 15 if walk else (6 if fault == "review_far" else 4)
        if fault == "walk_displaced":
            # Preflight recorded 523 at the hip and 683 at the knee in 20261226_202846_518284.
            leg.pos[3] = 683
            # A passive knee can be outside the policy range, still inside EEPROM travel.
            workers["right_leg"].pos[3] = 565
        review = dict(
            session="latest",
            joint="left_hip_roll",
            id=leg.motors[roll].servo_id,
            travel_units=4,
            passed=False,
        )
    imu = SimpleNamespace(start=lambda: None, close=lambda: None, error=None)

    def read():
        now = clock.now
        if fault == "walk_torque_imu_failure" and all(
            w.closed for w in workers.values()
        ):
            raise RuntimeError("IMU offline after release")
        # One host pause at hold tick 247, matching the rejected 53.89 ms age
        # from session 20261227_015307_252764. No command is sent while waiting.
        tick = len(workers["left_leg"].delivery_trace or [])
        if fault == "walk_measure_gc" and tick == active_start + 10:
            # 20261227_044204_775272: after a 46.7 ms GC pause a buffered
            # report passed the 50 ms check but was still older than 20 ms.
            if not hasattr(imu, "before_gc"):
                imu.before_gc = now - 0.010
                now = imu.before_gc
                clock.now = now + 0.051358
            elif now - imu.before_gc < 0.055:
                now = imu.before_gc + 0.005
            elif not hasattr(imu, "hold_gap"):
                imu.hold_gap = dict(
                    gap_s=now - imu.before_gc - 0.005,
                    sample_s=now,
                    sample_count=round(200 * now),
                )
        if fault == "walk_measure_late_level" and tick == active_start + 80:
            clock.now += 0.022
            now = clock.now
        stale_at = {"walk_imu_ramp": 25, "walk_imu_active": active_start + 2}.get(
            fault, active_start - 3
        )
        gap = walk and fault.startswith("walk_imu_") and tick == stale_at
        if gap and fault == "walk_imu_between":
            clock.now += 0.04
            now = clock.now
            imu.hold_gap = dict(gap_s=0.06, sample_s=now, sample_count=round(200 * now))
        elif gap and not hasattr(imu, "frozen"):
            imu.frozen = now - 0.02
            clock.now += 0.03389
        if (
            gap
            and fault != "walk_imu_between"
            and (clock.now - imu.frozen < 0.057 or fault == "walk_imu_stalled")
        ):
            now = imu.frozen
        elif fault == "walk_imu_twice" and tick == stale_at + 1:
            now -= 0.054
        elif fault == "walk_imu_handoff" and tick == active_start:
            now -= 0.025
        if (
            measure
            and hasattr(imu, "entered")
            and (now - imu.entered < 0.0049 or fault == "walk_measure_stuck")
        ):
            now = imu.entered - 0.001
        imu.diagnostics = dict(
            sensor="icm45686",
            sample_count=round(200 * now)
            - (4 if fault == "imu_repeat" and round(200 * now) == 2100 else 0),
        )
        if gap and fault == "walk_imu_old_count":
            imu.diagnostics["sample_count"] = round(200 * imu.frozen)
        if hasattr(imu, "hold_gap"):
            imu.diagnostics["hold_gap"] = imu.hold_gap
        tilted = (
            (fault == "tilt" and now > 10.2)
            or (fault == "walk_tilt" and now > 10.0 + (active_start + 5) * 0.02)
            or (
                fault == "walk_return_tilt"
                and tick >= active_start + qualify_walk.WALK_TICKS + 8
            )
        )
        hold_start = active_start + qualify_walk.WALK_TICKS + qualify_walk.RETURN_TICKS
        unsteady = (gap and fault == "walk_imu_moving") or (
            fault == "walk_unstable_exit" and tick >= hold_start
        )
        quat = np.array([0.0, 1.0, 0.0, 0.0] if tilted else [1.0, 0.0, 0.0, 0.0])
        if fault == "walk_imu_stalled":
            quat = np.array(
                [np.cos(np.deg2rad(1.5)), 0.0, -np.sin(np.deg2rad(1.5)), 0.0]
            )
        if measure:
            observed = {
                "walk_measure_backward": -2.98,
                "walk_measure_too_far": 3.5,
            }.get(fault, 2.5)
            if (
                fault == "walk_measure"
                and hasattr(imu, "entered")
                and now >= imu.entered
            ):
                observed = 2.8
            pitch, roll = (
                np.deg2rad([observed if tick >= active_start - 50 else 2.3, 1]) / 2
            )
            unsteady = fault == "walk_measure_unsteady" and tick >= active_start - 25
            if fault == "walk_measure_setup_unsteady":
                unsteady = tick >= active_start - 25
            if tilt_setup:
                # 20261227_201029_808118 held a steady 5.59° pitch after a nudge.
                over = (
                    tick > active_start
                    and workers["left_leg"].delivery_trace[-1]["units"][0] != 620
                )
                angle = 5.59 if over else 4.54
                if fault == "walk_measure_setup_backward_tilt":
                    angle = -angle
                pitch, roll = np.deg2rad([angle, 1.42]) / 2
            quat = np.array(
                [
                    np.cos(pitch) * np.cos(roll),
                    np.cos(pitch) * np.sin(roll),
                    np.sin(pitch) * np.cos(roll),
                    -np.sin(pitch) * np.sin(roll),
                ]
            )
        rate = 0.2 if unsteady else 0.0
        if fault == "walk" and tick >= hold_start:
            # Large rebound during settling, then modest residual motion.
            rate = 0.49 if tick < hold_start + 75 else 0.08
        return ImuReading(quat, np.array([0.0, rate, 0.0]), now, now)

    imu.read = read
    backend = RealWorld(contract, build, workers=workers, imu=imu)
    limits = {name: (0, 1000) for name in config["motors"]}
    if fault == "zero_limit":
        limits["left_knee_pitch"] = (510, 800)
    if fault == "eeprom":
        limits["left_knee_pitch"] = (0, 550)
    if fault == "walk_limit":
        limits["left_knee_pitch"] = (0, 660)
    if fault == "walk_zero_limit":
        workers["left_leg"].pos[3] = 615
        limits["left_knee_pitch"] = (510, 800)
    if fault == "walk_measure_limit":
        limits["left_hip_pitch"] = (0, 619)
    if fault == "walk_measure_setup_limit":
        limits["right_hip_pitch"] = (396, 1000)

    def confirm(prompt):
        assert not any(w.arm_done.is_set() for w in workers.values())
        assert all(m.name in prompt for ms in build.boards.values() for m in ms)
        if setup:
            assert "Type SETUP" in prompt and "No steps" in prompt
            return "SETUP"
        if measure:
            assert "Type MEASURE" in prompt and "Type WALK" not in prompt
            assert "policy home 598 → standing 620" in prompt
            assert "policy home 421 → standing 399" in prompt
            assert "No steps" in prompt and "harness" in prompt
            return "WALK" if fault == "walk_measure_cancel" else "MEASURE"
        if walk:
            assert "Type WALK" in prompt and "harness" in prompt
            assert "Zero" in prompt and "Standing" in prompt
            if fault == "walk_custom":
                assert "0.05500 m/s, normal tempo" in prompt
            if fault == "walk_moved":
                workers["left_leg"].pos[0] += 10
            return "ARM" if fault == "walk_cancel" else "WALK"
        assert "neck_yaw" not in prompt and "ARM" in prompt and "Zero" in prompt
        if fault == "moved":
            workers["left_leg"].pos[0] += 7
        if review:
            assert "failed short travel" in prompt
        if fault == "review_moved":
            leg.pos[roll] += 2
        return "" if fault == "cancel" else "ARM"

    messages = []

    def predict(observation):
        if fault == "walk_late":
            clock.now += 0.041
        if (
            fault == "walk_late_recovered"
            and len(workers["left_leg"].delivery_trace) == active_start
        ):
            clock.now += 0.030
        if fault == "walk_invalid":
            return np.full(12, np.nan)
        return np.full(12, -0.14)

    policy = qualify_walk.TrialPolicy(
        contract,
        SimpleNamespace(predict=predict),
        **(dict(speed=0.055, tempo="normal") if fault == "walk_custom" else {}),
    )

    def poll_level():
        assert measure and all(worker.armed for worker in workers.values())
        i = len(workers["left_leg"].delivery_trace) - active_start
        if setup:
            assert i < 240, "Setup failed to accept a stable save"
            if tilt_setup:
                outward, back = (
                    ("f", "b")
                    if fault == "walk_measure_setup_forward_tilt"
                    else ("B", "F")
                )
                return {1: outward, 70: outward, 75: "s", 115: back, 170: "s"}.get(i)
            if fault == "walk_measure_setup_limit":
                return {1: "F", 5: "s"}.get(i)
            if fault == "walk_measure_setup_unsteady":
                return {2: "f", 6: "s", 10: "q"}.get(i)
            if fault == "walk_measure_setup_quit":
                return {2: "F", 20: "q"}.get(i)
            return {
                -50: "F",
                1: "f",
                2: "s",
                41: "F",
                81: "b",
                121: "B",
                161: "f",
                201: "s",
            }.get(i)
        if i == 2:
            return "0.8"  # Missing sign. Must keep holding.
        # Outlast the previous 66.7 s level wait that tripped the command watchdog.
        ready_at = 4500 if fault == "walk_measure_gc" else 80
        if i < ready_at:
            return None
        assert i == ready_at or (fault == "walk_measure_late_level" and i == 81)
        if fault == "walk_measure_quit":
            return "q"
        if fault == "walk_measure_disconnect":
            raise EOFError("Level terminal closed")
        imu.entered = clock.now
        if fault == "walk_measure_late_level" and i == 80:
            return "-3.0"
        if fault in ("walk_measure_mismatch", "walk_measure_backward"):
            return "-3.0"
        return "+2.7"

    progress = []
    gc_before = gc.isenabled()
    result = qualify_delivery.run_check(
        backend,
        policy if walk and not measure else None,
        limits,
        stand=not walk,
        walk=walk and not measure,
        measure_stand=measure,
        setup_stand=setup,
        poll_level=poll_level,
        diagnose_timing=walk,
        progress=progress.append,
        voltage_limits={name: (9.0, 13.0) for name in limits} if walk else None,
        stand_session="verified" if walk else None,
        stand_sha256="matching" if walk and fault != "walk_no_evidence" else None,
        delivery_session="prior",
        delivery_review=review,
        warn=messages.append,
        confirm=confirm,
        clock=time.monotonic,
        sleep=lambda dt: setattr(clock, "now", clock.now + dt),
    )
    assert all(w.closed and not w.armed for w in workers.values())
    assert gc.isenabled() == gc_before
    if "cyclic_gc_deferred" in result:
        assert all(
            not getattr(w, "gc_at_start", False) and not w.gc_at_join
            for w in workers.values()
        )
    assert not backend.armed and not build.timing_qualified
    assert yaml.safe_load(path.read_text()) == config
    if not walk:
        assert not progress and "stages" not in result
    if walk:
        assert "imu_timing_events" in result
        if setup:
            assert result["release_verified"], result["errors"]
            tail = result["ticks"][active_start:]
            assert all(t["phase"] == "stand" and "action" not in t for t in tail)
            if fault in ("walk_measure_setup_quit", "walk_measure_setup_unsteady"):
                assert not result["passed"] and "saved_pose" not in result
                if fault == "walk_measure_setup_unsteady":
                    assert not any("setup_key" in t for t in tail)
                return
            assert result["passed"], result["errors"]
            if fault == "walk_measure_setup_limit":
                assert all("setup_key" not in t for t in tail[:-1])
                assert any("exceeds joint" in m for m in progress)
                return
            if tilt_setup:
                forward = fault == "walk_measure_setup_forward_tilt"
                assert any(w["kind"] == "encoder_recovered" for w in result["warnings"])
                accepted = [
                    (i, t["setup_key"]) for i, t in enumerate(tail) if "setup_key" in t
                ]
                assert accepted == [
                    (1, "f" if forward else "B"),
                    (70, "f" if forward else "B"),
                    (115, "b" if forward else "F"),
                    (170, "s"),
                ]
                assert tail[-1]["target_units"] == tail[59]["target_units"]
                assert result["stability"]["max_tilt_deg"] > 5
                assert result["stability"]["tilt_limit_deg"] is None
                assert result["stability"]["passed"]
                assert qualify_walk.assess_stability(result, build)["passed"]
                assert any("Not saved" in msg for msg in progress)
                assert any(
                    msg.startswith("READY") and "5.59°" in msg for msg in progress
                )
                saved = json.loads(
                    json.dumps(result, default=json_value, allow_nan=False)
                )
                qualify_stand.assess(
                    saved, build, contract, measure_stand=True, setup_stand=True
                )
                saved["ticks"][active_start + 115]["setup_key"] = (
                    "f" if forward else "b"
                )
                with pytest.raises(RuntimeError, match="Unexpected standing target"):
                    qualify_stand.assess(
                        saved, build, contract, measure_stand=True, setup_stand=True
                    )
                return
            assert [t["setup_key"] for t in tail if "setup_key" in t] == list("fFbBfs")
            for i, offset in [(40, 3), (80, 8), (120, 5), (160, 0), (200, 3)]:
                assert tail[i]["target_units"]["left_leg"][0] == 620 + offset
                assert tail[i]["target_units"]["right_leg"][0] == 399 - offset
            assert result["saved_pose"]["joint_rad"]["left_hip_pitch"] == pytest.approx(
                -95 * contract.command_resolution_rad
            )
            saved = json.loads(json.dumps(result, default=json_value, allow_nan=False))
            qualify_stand.assess(
                saved, build, contract, measure_stand=True, setup_stand=True
            )
            saved["ticks"][active_start + 1]["setup_key"] = "B"
            with pytest.raises(RuntimeError, match="Unexpected standing target"):
                qualify_stand.assess(
                    saved, build, contract, measure_stand=True, setup_stand=True
                )
            return
        if measure:
            if fault == "walk_measure_limit":
                assert not result["all_torque_enabled"] and not result["ticks"]
                assert (
                    "left_hip_pitch outside installed servo limits"
                    in result["errors"][0]
                )
                return
            if fault == "walk_measure_cancel":
                assert not result["all_torque_enabled"] and not result["ticks"]
                assert "Cancelled" in result["errors"][0]
                return
            if fault == "walk_measure_ramp_and_release_fault":
                assert not result["passed"] and not result["release_verified"]
                assert result["fault"]["stage"] == "prepare"
                assert len(result["ticks"]) == zero_duration + 14
                assert "left_hip_roll" in result["errors"][0]
                assert (
                    result["errors"][1]
                    == result["shutdown_error"]
                    == "Unload unverified"
                )
                assert "level_input" not in result
                return
            assert result["release_verified"] and any(
                "[level] START" in msg for msg in progress
            )
            assert any(
                "Invalid reading" in msg and "+0.8" in msg and "-0.8" in msg
                for msg in progress
            )
            if fault in (
                "walk_measure_quit",
                "walk_measure_disconnect",
                "walk_measure_stuck",
                "walk_measure_stale",
                "walk_measure_encoder_stalled",
            ):
                assert not result["passed"] and "level_comparison" not in result
                if fault != "walk_measure_quit":
                    assert result["fault"]["stage"] == "level"
                if fault == "walk_measure_encoder_stalled":
                    assert (
                        result["shutdown_requested_s"] - workers["right_leg"].gap_start
                        <= 0.0211
                    )
                assert {
                    "walk_measure_quit": "cancelled",
                    "walk_measure_disconnect": "terminal closed",
                    "walk_measure_stuck": "IMU did not advance",
                    "walk_measure_stale": "Stale encoder feedback",
                    "walk_measure_encoder_stalled": "Stale encoder feedback",
                }[fault] in result["errors"][0]
                return
            assert result["execution_passed"] and result["release_verified"], result[
                "errors"
            ]
            assert result["passed"] == (
                fault
                in (
                    "walk_measure",
                    "walk_measure_gc",
                    "walk_measure_late_level",
                    "walk_measure_encoder_delay",
                    "walk_measure_ramp_delay",
                )
            )
            if fault == "walk_measure_gc":
                wait = result["imu_hold_wait"]
                assert result["hold_ticks"] == 250 + 4500 + 1
                assert (
                    result["level_comparison"]["submitted_s"] - wait["checked_s"] > 89
                )
                assert wait["age_s"][0] == pytest.approx(0.051358)
                assert wait["skipped_polls"] >= 1
                assert 0.020 < wait["last_skipped_age_s"] < 0.050
                assert (
                    wait["sample_count"]
                    < wait["last_skipped_count"]
                    < result["imu_hold_recovery"]["sample_count"]
                )
                assert result["imu_hold_recovery"]["recovered_s"] - imu.before_gc < 0.07
            if fault == "walk_measure_encoder_delay":
                assert any(w["kind"] == "encoder_recovered" for w in result["warnings"])
            if fault == "walk_measure_ramp_delay":
                event = next(
                    w for w in result["warnings"] if w["kind"] == "encoder_recovered"
                )
                assert (
                    event["phase"] == "prepare" and 0.031 <= event["elapsed_s"] <= 0.04
                )
                tick = event["tick"]
                assert (
                    result["ticks"][tick]["buses"]["left_leg"]["position_age_s"][1]
                    < 0.1
                )
                assert (
                    result["ticks"][tick + 1]["tick_s"]
                    - result["ticks"][tick]["observation_s"]
                    >= 0.01999
                )
            if fault == "walk_measure_late_level":
                assert any(w["kind"] == "level_retry" for w in result["warnings"])
                assert result["level_comparison"]["level_pitch_deg"] == 2.7
            assert result["stability"]["passed"] == (fault != "walk_measure_unsteady")
            pair = result["level_comparison"]
            assert pair["within_tolerance"] == (fault != "walk_measure_mismatch")
            assert result["pitch_in_range"] == (
                fault not in ("walk_measure_backward", "walk_measure_too_far")
            )
            for motors in build.boards.values():
                for motor in motors:
                    row = result["joints"][motor.name]
                    i = contract.actuator_names.index(motor.name)
                    delta = {"left_hip_pitch": 22, "right_hip_pitch": -22}.get(
                        motor.name, 0
                    )
                    assert (
                        row["home"]
                        == motor.units(home[i], contract.command_resolution_rad) + delta
                    )
                    assert row["back"] == motor.zero_unit
            if fault != "walk_measure":
                return
            assert set(result["phase_ticks"]) == {
                "zero",
                "verify_zero",
                "prepare",
                "verify",
                "stand",
            }
            assert len(result["ticks"]) == active_start + 81
            assert pair["imu_pitch_deg"] == pytest.approx(2.8)
            assert pair["level_pitch_deg"] == 2.7
            assert pair["sample_delay_ms"] == pytest.approx(5)
            assert pair["error_deg"] == pytest.approx(0.1, abs=1e-6)
            assert (
                pair["submitted_s"] < pair["sample_s"] < result["shutdown_requested_s"]
            )
            assert "walk_command" not in result and "walk_metrics" not in result
            assert all("action" not in t for t in result["ticks"])
            angles = result["standing_orientation"]
            assert angles["mean_pitch_deg"] == pytest.approx(2.506)
            assert angles["mean_roll_deg"] == pytest.approx(1)
            assert angles["std_roll_deg"] == pytest.approx(0, abs=1e-6)
            assert angles["pitch_change_deg"] == pytest.approx(0.206, abs=1e-6)
            assert angles["distinct_samples"] == angles["ticks"] == 50
            saved = json.loads(json.dumps(result, default=json_value, allow_nan=False))
            qualify_stand.assess(saved, build, contract, measure_stand=True)
            saved["level_comparison"]["imu_pitch_deg"] = 2.5
            with pytest.raises(RuntimeError, match="Digital level comparison"):
                qualify_stand.assess(saved, build, contract, measure_stand=True)
            saved["level_comparison"]["imu_pitch_deg"] = pair["imu_pitch_deg"]
            with pytest.raises(RuntimeError, match="mode mismatch"):
                qualify_stand.assess(saved, build, contract, walk_policy=policy)
            saved["forward_pose"]["hips"]["left_hip_pitch"]["target_units"] = 598
            with pytest.raises(RuntimeError, match="Forward standing targets"):
                qualify_stand.assess(saved, build, contract, measure_stand=True)
            saved["forward_pose"]["hips"]["left_hip_pitch"]["target_units"] = 620
            saved["ticks"][-1]["action"] = [0] * 12
            with pytest.raises(RuntimeError, match="standing sequence"):
                qualify_stand.assess(saved, build, contract, measure_stand=True)
            return
        if fault.startswith("walk_imu_"):
            assert result["release_verified"], result["errors"]
            if fault in ("walk_imu_active", "walk_imu_ramp"):
                assert not result["passed"] and "imu_hold_wait" not in result
                assert "Stale IMU" in result["errors"][0]
                return
            if fault == "walk_imu_between":
                assert result["passed"], result["errors"]
                assert "imu_hold_wait" not in result
                assert result["imu_hold_recovery"]["acquisition_gap"] == imu.hold_gap
                assert result["imu_hold_recovery"]["tick"] == active_start - 3
                return
            assert result["imu_hold_wait"]["age_s"][0] == pytest.approx(0.05389)
            if fault != "walk_imu_recover":
                assert not result["passed"]
                assert not any(t["phase"] == "walk" for t in result["ticks"])
                if fault == "walk_imu_stalled":
                    assert result["shutdown_requested_s"] - imu.frozen <= 0.070001
                    assert "imu_fault" in result
                    assert result["standing_orientation"][
                        "mean_pitch_deg"
                    ] == pytest.approx(-3)
                return
            assert result["imu_hold_recovery"]["tick"] == active_start - 3
            assert (
                result["imu_hold_recovery"]["sample_count"]
                > result["imu_hold_wait"]["sample_count"]
            )
            assert result["max_imu_age_s"] <= 0.05
            assert result["standing_orientation"]["mean_pitch_deg"] == 0
            assert sum(w["kind"] == "imu_recovered" for w in result["warnings"]) == 1
        stages = {stage["stage"]: stage for stage in result["stages"]}
        for name, stage in stages.items():
            assert stage["elapsed_s"] == pytest.approx(
                stage["end_s"] - stage["start_s"]
            )
            assert any(line.startswith(f"[{name}] START") for line in progress)
            assert any(
                line.startswith(f"[{name}] {stage['status'].upper()}")
                for line in progress
            )
        if fault in (
            "walk_cancel",
            "walk_no_evidence",
            "walk_zero_limit",
            "walk_moved",
        ):
            assert not any(w.arm_done.is_set() for w in workers.values())
            assert not result["passed"]
            assert "arm" not in stages and "walk" not in stages
            assert stages["close"]["status"] == "done"
            if fault == "walk_cancel":
                assert stages["confirm"]["status"] == "cancelled"
            if fault == "walk_zero_limit":
                assert "Calibrated zero" in result["errors"][0]
            if fault == "walk_moved":
                assert "moved during confirmation" in result["errors"][0]
            return
        protection = {
            "walk_voltage_hard_low": "eeprom_voltage",
            "walk_voltage_hard_high": "eeprom_voltage",
            "walk_voltage_and_heat": "overtemperature",
            "walk_torque_loss": "torque_loss",
            "walk_torque_imu_failure": "torque_loss",
            "walk_torque_unverified_release": "torque_loss",
        }
        if fault in protection:
            kind = protection[fault]
            assert not result["passed"] and not result["completed"]
            critical = [w for w in result["warnings"] if w["kind"] == kind]
            assert len(critical) == 1
            event = critical[0]
            assert event["message"] in messages
            assert event["bus"] == "left_leg" and event["joint"] == "left_hip_roll"
            assert event["id"] == config["motors"]["left_hip_roll"]["id"]
            count = active_start + (25 if kind == "overtemperature" else 24)
            assert len(result["ticks"]) == count
            assert stages["walk"]["status"] == "failed"
            assert stages["walk"]["completed_ticks"] == count - active_start
            assert stages["walk"]["planned_ticks"] == 240
            assert "left_hip_roll" in stages["walk"]["reason"]
            assert "replay" not in stages
            assert all(
                len(trace) == count for trace in result["delivery_trace"].values()
            )
            if fault == "walk_torque_unverified_release":
                assert not result["release_verified"]
                assert stages["release"]["status"] == "failed"
                assert "post_release_imu" not in stages
                assert "post_release_imu" not in result
                assert any("Unload unverified" in err for err in result["errors"])
                return
            assert result["release_verified"]
            assert stages["release"]["status"] == "done"
            assert stages["post_release_imu"]["status"] == (
                "failed" if fault == "walk_torque_imu_failure" else "done"
            )
            tail = result["post_release_imu"]
            if fault == "walk_torque_imu_failure":
                assert tail == []
                assert result["post_release_imu_error"] == "IMU offline after release"
                assert "Unexpected torque disable" in result["errors"][0]
                return
            assert len(tail) == 50
            assert result["shutdown_requested_s"] <= result["motors_released_s"]
            assert result["motors_released_s"] <= tail[0]["sample_s"]
            assert tail[-1]["sample_s"] <= result["shutdown_complete_s"]
            assert tail[-1]["sample_s"] - tail[0]["sample_s"] == pytest.approx(0.98)
            assert all("target_units" not in sample for sample in tail)
            if kind == "torque_loss":
                assert event["torque_on"] is False
                return
            if kind == "overtemperature":
                assert event["temperature_c"] == 81 and event["limit_c"] == 80
        assert result["release_verified"], result["errors"]
        if fault in ("walk_voltage_hard_low", "walk_voltage_hard_high"):
            low = fault == "walk_voltage_hard_low"
            assert not result["passed"] and not result["completed"]
            assert len(result["ticks"]) == active_start + 24
            assert all(
                len(trace) == active_start + 24
                for trace in result["delivery_trace"].values()
            )
            assert result["ticks"][-1]["buses"]["left_leg"]["health"][1, 1] == 12.0
            saved = json.loads(json.dumps(result, default=json_value, allow_nan=False))
            event = saved["voltage_fault"]
            assert event["source"] == "eeprom"
            assert event["bus"] == "left_leg"
            assert event["range_v"] == [9.0, 13.0]
            assert len(event["readings"]) == 1
            reading = event["readings"][0]
            assert reading["id"] == config["motors"]["left_hip_roll"]["id"]
            assert reading["joint"] == "left_hip_roll"
            assert reading["voltage_v"] == (8.9 if low else 13.1)
            assert reading["direction"] == ("low" if low else "high")
            assert event["checked_s"] - reading["sample_s"] == pytest.approx(0.004)
            assert (
                event["checked_s"]
                <= saved["shutdown_requested_s"]
                <= saved["shutdown_complete_s"]
            )
            assert "left_hip_roll" in saved["errors"][0]
            return
        if fault in (
            "walk_low_voltage",
            "walk_high_voltage",
            "walk_voltage_prepare",
            "walk_voltage_and_heat",
        ):
            warnings = [w for w in result["warnings"] if w["kind"] == "servo_voltage"]
            assert len(warnings) == 1, result["errors"]
            warning = warnings[0]
            assert warning["joint"] == "left_hip_roll" and warning["bus"] == "left_leg"
            assert warning["id"] == config["motors"]["left_hip_roll"]["id"]
            assert warning["range_v"] == [9.6, 12.6]
            assert warning["checked_s"] - warning["sample_s"] == pytest.approx(0.004)
            assert warning["voltage_v"] == (
                12.811 if fault == "walk_high_voltage" else 9.412
            )
            assert warning["direction"] == (
                "high" if fault == "walk_high_voltage" else "low"
            )
            assert (
                sum(
                    "left_hip_roll" in message and " V" in message
                    for message in messages
                )
                == 1
            )
            assert "voltage_fault" not in result
            if fault == "walk_voltage_and_heat":
                assert not result["passed"] and "temperature" in result["errors"][0]
                return
        elif fault in ("walk_unverified", "walk_zero_stuck"):
            # An initial 6–7 unit miss is within the walking handoff limit.
            # A persistent error still leaves the final pose unverified.
            assert result["execution_passed"] and result["release_verified"]
            assert stages["walk"]["completed_ticks"] == qualify_walk.WALK_TICKS
            assert result["position_retries"] == []
            assert any(w["kind"] == "endpoint_outlier" for w in result["warnings"])
            assert result["stability"]["unverified_joints"]
            return
        elif fault == "walk_unstable_exit":
            assert result["execution_passed"] and not result["passed"]
            assert not result["stability"]["passed"]
            assert result["stability"]["gyro_rms_rad_s"] > 0.10
            return
        elif fault == "walk_return_tilt":
            assert not result["passed"] and result["release_verified"]
            assert (
                stages["return_stand"]["status"] == "failed"
                and "hold_stand" not in stages
            )
            return
        elif fault not in (
            "walk",
            "walk_imu_recover",
            "walk_displaced",
            "walk_zero_retry",
            "walk_late_recovered",
            "walk_partial_encoder",
            "walk_custom",
            "walk_delivery_jitter",
        ):
            assert not result["passed"]
            expected = {
                "walk_tilt": "tilt",
                "walk_limit": "Unsafe walking command",
                "walk_invalid": "non-finite",
                "walk_late": "deadline",
                "walk_delivery_timeout": "delivery watchdog",
                "walk_stale": "Stale encoder",
            }
            assert expected[fault] in result["errors"][0]
            assert len(result["ticks"]) < active_start + 50
            return
        assert result["passed"], result["errors"]
        if fault == "walk_delivery_jitter":
            events = [w for w in result["warnings"] if w["kind"] == "late_write"]
            assert {w["bus"] for w in events} == {"left_leg", "right_leg"}
            assert (
                len(events) == 2
                and len([m for m in messages if "completed in" in m]) == 2
            )
            for event in events:
                assert (
                    event["sequence"] == active_start
                    and event["recovered_sequence"] == active_start + 1
                )
                assert event["queue_s"] + event["write_s"] == pytest.approx(
                    event["elapsed_s"]
                )
                assert event["writes"] > 0
            for state in result["delivery_progress"].values():
                assert (
                    state["completed"] == state["submitted"] == len(result["ticks"]) - 1
                )
                assert state["outstanding"] == []
            assert not result["position_retries"]
        assert list(stages) == [
            "startup",
            "confirm",
            "arm",
            "zero",
            "verify_zero",
            "prepare",
            "verify",
            "stand",
            "walk",
            "return_stand",
            "hold_stand",
            "release",
            "replay",
        ]
        assert all(s["status"] == "done" for s in stages.values())
        for name, count in result["phase_ticks"].items():
            stage = stages[name]
            assert stage["completed_ticks"] == stage["planned_ticks"] == count
            if fault == "walk_imu_recover" and name == "stand":
                assert stage["elapsed_s"] == pytest.approx(5.03789)
                continue
            assert stage["elapsed_s"] == pytest.approx(
                count * contract.control_period_s
                + (0.03 if fault == "walk_late_recovered" and name == "walk" else 0)
            )
            assert result["ticks"][stage["start_tick"]]["phase"] == name
        assert any("[walk] DONE  240/240 ticks" in msg for msg in progress)
        assert result["phase_ticks"] == {
            "zero": zero_ticks,
            "verify_zero": 50,
            "prepare": 330,
            "verify": 50,
            "stand": 250,
            "walk": 240,
            "return_stand": 25,
            "hold_stand": 100,
        }
        assert result["position_retries"] == []
        if fault == "walk_late_recovered":
            assert any(w["kind"] == "late_tick" for w in result["warnings"])
        if fault == "walk_displaced":
            assert workers["left_leg"].arm_units[1] == 523
            assert workers["right_leg"].arm_units[3] == 565
        for role, worker in workers.items():
            expected = [round(m.zero_unit) for m in worker.motors]
            targets = np.array(
                [t["target_units"][role] for t in result["ticks"][:zero_duration]]
            )
            assert targets[0].tolist() == worker.arm_units
            assert np.all(targets[zero_ticks - 1 :] == expected)
            assert np.all(np.diff(abs(targets - expected), axis=0) <= 0)
            assert np.max(abs(np.diff(targets, axis=0))) <= 1
            assert np.all(targets[2::2] == targets[1:-1:2])
        assert result["walk_metrics"]["action_delay_steps"] == 0
        speed = 0.055 if fault == "walk_custom" else 0.0498362016
        assert result["walk_metrics"]["command"][0] == pytest.approx(speed)
        assert result["tempo"] == ("normal" if fault == "walk_custom" else "half")
        assert result["stability"]["passed"] and result["execution_passed"]
        assert result["stability"]["window_ticks"] == 25
        assert result["stability"]["gyro_limit_rad_s"] == 0.10
        if fault == "walk":
            assert result["stability"]["settling_ticks"] == 75
            assert result["stability"]["settling_gyro_rms_rad_s"] == pytest.approx(0.49)
            assert result["stability"]["gyro_rms_rad_s"] == pytest.approx(0.08)
            assert not qualify_walk.assess_stability(result, build)["passed"]
        stop = active_start + qualify_walk.WALK_TICKS
        active = result["ticks"][active_start:stop]
        assert all("action" not in t for t in result["ticks"][stop:])
        assert all(
            t["target_units"] == result["ticks"][active_start - 1]["target_units"]
            for t in result["ticks"][-qualify_walk.HOLD_TICKS :]
        )
        assert all(t["target_units"]["upper_body"][-1] == 503 for t in active)
        assert all(t["phase"] == "walk" for t in active)
        assert all(t["command"][0] == pytest.approx(speed) for t in active)
        assert all(len(t["action"]) == 12 for t in active)
        assert len(active[0]["actor_input"]) == 1005
        assert active[0]["target_units"]["left_leg"][3] > 660
        saved = json.loads(json.dumps(result, default=json_value, allow_nan=False))
        qualify_stand.assess(saved, build, contract, walk_policy=policy)
        if fault == "walk_partial_encoder":
            warnings = [w for w in saved["warnings"] if w["kind"] == "encoder_age"]
            assert [w["phase"] for w in warnings] == [
                "prepare",
                "prepare",
                "stand",
                "return_stand",
            ]
            for event in warnings:
                j = 3 if event["joint"] == "left_knee_pitch" else 1
                assert event["peak_age_s"] == pytest.approx(0.12787)
                first = event["tick"]
                assert event["recovered_tick"] == first + 2
                before = saved["ticks"][first - 1]["target_units"]["left_leg"][j]
                for tick in saved["ticks"][first : first + 2]:
                    assert tick["target_units"]["left_leg"][j] == before
            assert (
                active[0]["target_units"]["left_leg"][0]
                != result["ticks"][active_start - 1]["target_units"]["left_leg"][0]
            )
            assert (
                active[2]["target_units"]["left_leg"][1]
                != active[0]["target_units"]["left_leg"][1]
            )
            warnings[-1]["peak_age_s"] += 1
            with pytest.raises(RuntimeError, match="encoder warnings"):
                qualify_stand.assess(saved, build, contract, walk_policy=policy)
            return
        if fault == "walk_imu_recover":
            saved["imu_hold_wait"]["age_s"] = [0.09, 0.09]
            with pytest.raises(RuntimeError, match="IMU recovery"):
                qualify_stand.assess(saved, build, contract, walk_policy=policy)
            return
        if fault == "walk_delivery_jitter":
            saved["warnings"].pop()
            with pytest.raises(RuntimeError, match="late delivery warnings"):
                qualify_stand.assess(saved, build, contract, walk_policy=policy)
            return
        if fault == "walk_custom":
            for other in (
                qualify_walk.TrialPolicy(contract, Actor(), speed=0.055),
                qualify_walk.TrialPolicy(contract, Actor(), speed=0.06, tempo="normal"),
            ):
                with pytest.raises(RuntimeError, match="Incorrect walking profile"):
                    qualify_stand.assess(saved, build, contract, walk_policy=other)
        if fault == "walk":
            # A timeout has no acknowledgement. Validate the missing ID and the
            # fresh send at the next tick even if the target didn't change.
            trace = saved["delivery_trace"]["left_leg"]
            batch, following = trace[active_start : active_start + 2]
            j = next(
                i
                for i, units in enumerate(batch["units"])
                if units != trace[active_start - 1]["units"][i]
                and units == following["units"][i]
            )
            sid = build.boards["left_leg"][j].servo_id
            batch["missed_ids"] = [sid]
            batch["writes"] -= 1
            following["writes"] += 1
            saved["warnings"].append(
                dict(
                    kind="missed_write",
                    bus="left_leg",
                    tick=active_start,
                    id=sid,
                    target_units=batch["units"][j],
                )
            )
            qualify_stand.assess(saved, build, contract, walk_policy=policy)
            assert saved["command_trace_verified"]
            saved["warnings"].pop()
            with pytest.raises(RuntimeError, match="Inconsistent missed writes"):
                qualify_stand.assess(saved, build, contract, walk_policy=policy)
            del batch["missed_ids"]
            batch["writes"] += 1
            following["writes"] -= 1
            active_trace = saved["ticks"][active_start:]
            assert (
                max(
                    np.max(
                        np.abs(
                            np.diff(
                                [x["target_units"][role] for x in active_trace], axis=0
                            )
                        )
                    )
                    for role in build.boards
                )
                <= 13
            )
            returning = active_trace[qualify_walk.WALK_TICKS + 13]
            returning["target_rad"][4] += 0.02
            with pytest.raises(RuntimeError, match="Policy replay"):
                qualify_stand.assess(saved, build, contract, walk_policy=policy)
            returning["target_rad"][4] -= 0.02
        if fault == "walk_displaced":
            saved["ticks"][zero_ticks - 1]["target_units"]["left_leg"][1] += 1
            with pytest.raises(RuntimeError, match="Unexpected standing target"):
                qualify_stand.assess(saved, build, contract, walk_policy=policy)
            return
        if fault == "walk_low_voltage":
            assert saved["metrics"]["left_leg"]["min_voltage_v"] == 9.412
            saved["warnings"].clear()
            with pytest.raises(RuntimeError, match="voltage warnings"):
                qualify_stand.assess(saved, build, contract, walk_policy=policy)
            return
        if fault == "walk_high_voltage":
            assert saved["metrics"]["left_leg"]["max_voltage_v"] == 12.811
            saved["voltage_limits_v"]["left_hip_roll"][1] = 12.7
            with pytest.raises(RuntimeError, match="EEPROM protection"):
                qualify_stand.assess(saved, build, contract, walk_policy=policy)
            return
        saved["ticks"][stop - 2]["action"][2] += 0.1
        with pytest.raises(RuntimeError, match="Policy replay"):
            qualify_stand.assess(saved, build, contract, walk_policy=policy)
        return
    if fault in (
        "cancel",
        "moved",
        "eeprom",
        "zero_limit",
        "wrong_id",
        "review_far",
        "review_moved",
    ):
        assert not any(w.arm_done.is_set() for w in workers.values())
        assert not result["release_verified"] and not result["completed"]
        return
    assert result["release_verified"] == (fault != "unload")
    if fault in (
        "stale",
        "bus_silent",
        "ramp_stale",
        "gap_and_heat",
        "tilt",
        "unload",
        "interrupt",
    ):
        assert not result["completed"] and not result["passed"]
        if fault in ("stale", "bus_silent", "ramp_stale"):
            assert "bus unavailable" in result["errors"][0]
            assert ("No fresh encoder replies" in result["errors"][0]) == (
                fault == "bus_silent"
            )
        if fault == "gap_and_heat":
            assert "temperature" in result["errors"][0]
        if fault == "tilt":
            assert "tilt" in result["errors"][0]
        if fault != "unload":
            assert all(t["phase"] != "return" for t in result["ticks"])
        return

    assert result["completed"], result["errors"]
    assert result["pose_verified"] == (not result["unverified_joints"])
    assert result["passed"] == (
        result["pose_verified"] and result["command_trace_verified"]
    )
    assert len(result["joints"]) == 19
    steps = 84 if fault == "short_approach" else 330
    assert result["phase_ticks"] == {
        "prepare": steps,
        "verify": 50,
        "stand": 250,
        "return": 330,
        "settle": 50,
    }
    assert len(result["ticks"]) == steps + 680
    assert not any(t.get("paused") for t in result["ticks"])
    kinds = {w["kind"] for w in result["warnings"]}
    if fault == "missing_command":
        assert "missing_command" in kinds and not result["passed"]
        assert not result["command_trace_verified"]
    if fault == "slow_sweep":
        assert "encoder_age" in kinds
        assert (
            len(
                set(
                    tuple(b["units"])
                    for b in result["delivery_trace"]["left_leg"][39:46]
                )
            )
            == 1
        )
    if fault == "pending_command":
        assert "command_pending" in kinds and result["completed"]
    if fault == "reviewed":
        assert result["delivery_review"] == review
    if fault in ("late", "repeated_lateness", "slight_lateness"):
        assert "late_write" in kinds
    if fault == "imu_repeat":
        assert "imu_repeat" in kinds
    if fault == "slight_lateness":
        assert any("completed in 23.00 ms" in line for line in messages)
        assert result["metrics"]["left_leg"]["max_submit_to_finish_s"] == pytest.approx(
            0.023
        )
    if fault in ("stuck", "excess_error", "hold_hard_limit"):
        assert "tracking_error" in kinds
    if fault in ("elbow_hold_miss", "elbow_return_drift", "review_drift"):
        assert "protected_joint" in kinds
    if fault in (
        "brief_gap",
        "lost_encoder",
        "hold_gap",
        "verify_gap",
        "exit_gap",
        "settle_gap",
    ):
        warnings = [w for w in result["warnings"] if w["kind"] == "encoder_age"]
        assert len(warnings) == 1
        warning = warnings[0]
        assert warning["joint"] == "left_hip_pitch"
        assert len([line for line in messages if "encoder age 103.39 ms" in line]) == 1
        assert warning["first_age_s"] == pytest.approx(0.10339)
        if fault == "settle_gap":
            assert "recovered_tick" not in warning
        else:
            n = 4 if fault == "lost_encoder" else 3
            assert warning["peak_age_s"] == pytest.approx(0.10339 + (n - 1) * 0.02)
            assert warning["recovered_tick"] == warning["tick"] + n
        if fault in ("verify_gap", "exit_gap", "settle_gap"):
            phase = {
                "verify_gap": "verify",
                "exit_gap": "stand",
                "settle_gap": "settle",
            }[fault]
            assert result["settled_units"][phase]["left_hip_pitch"] is None
            assert not result["passed"]
        else:
            assert result["passed"]
    left = np.array([b["units"] for b in result["delivery_trace"]["left_leg"]])
    assert np.abs(np.diff(left, axis=0)).max() <= 1
    assert (left[2::2] == left[1:-1:2]).all()
    if fault in ("offline_joint", "one_reply", "suspect_board", "rejoin"):
        assert "encoder_age" in kinds
        assert len(set(left[40:110, 0])) == 1
        if fault == "rejoin":
            assert left[200, 0] != left[40, 0]
        else:
            assert len(set(left[40:, 0])) == 1
            assert not result["passed"]
    if fault == "health_gap":
        assert "health_age" in kinds and not result["passed"]
    if fault == "stuck":
        assert not result["passed"]
        assert max(left[:, 3]) == 511
    if fault not in (
        "stuck",
        "one_reply",
        "suspect_board",
        "slow_sweep",
        "excess_error",
        "short_approach",
    ):
        assert left[:330, 3].tolist() == [495 + (i + 1) // 2 for i in range(330)]
        assert left[630:960, 3].tolist() == [660 - (i + 1) // 2 for i in range(330)]
    retries = result["position_retries"]
    if fault in ("unsettled_home", "drift", "zero_retry", "home_retry", "hold_retry"):
        assert retries
        assert all(
            r["joint"] == "left_knee_pitch" and len(r["readings"]) == 3 for r in retries
        )
        assert result["metrics"]["right_leg"]["position_retry_writes"] == 0
        assert result["metrics"]["left_leg"]["position_retry_writes"] == len(retries)
        assert [r["attempt"] for r in retries][:3] == list(
            range(1, min(3, len(retries)) + 1)
        )
        if fault in ("unsettled_home", "drift"):
            assert len(retries) == 6 and not result["passed"]
    else:
        assert retries == []
    if fault == "isolated_misses":
        assert result["hold_misses"] == {"left_knee_pitch": 4}
        assert len([w for w in result["warnings"] if w["kind"] == "hold_miss"]) == 4
        assert any("left_knee_pitch" in line for line in messages)
    if fault == "cached_miss":
        assert result["hold_misses"] == {"left_knee_pitch": 1}
    if fault == "ankle_verify":
        goal = result["joints"]["left_ankle_pitch"]["home"]
        assert result["endpoint_outliers"]["verify"]["left_ankle_pitch"] == [
            goal - 6,
            goal - 5,
            goal - 4,
        ]
    if fault is None:
        assert result["passed"] and not result["warnings"]
    for name, row in result["joints"].items():
        if not result["passed"]:
            continue
        error = 5 if fault == "ankle_verify" and name == "left_ankle_pitch" else 0
        assert result["settled_units"]["verify"][name] == row["home"] - error
        assert result["settled_units"]["stand"][name] == row["home"]
        assert result["settled_units"]["settle"][name] == row["back"]
        assert row["back"] == config["motors"][name]["zero_unit"]
    assert result["joints"]["left_knee_pitch"]["home"] == 660
    assert result["joints"]["right_elbow_pitch"]["start"] == 513
    saved = json.loads(json.dumps(result, default=json_value, allow_nan=False))
    qualify_stand.assess(saved, build, contract)
    if fault == "hold_gap":
        saved["warnings"].clear()
        with pytest.raises(RuntimeError, match="encoder warnings"):
            qualify_stand.assess(saved, build, contract)
        return
    if fault == "isolated_misses":
        saved["ticks"][403]["buses"]["left_leg"]["position_units"][3] -= 6
        with pytest.raises(RuntimeError, match="diagnostics differ"):
            qualify_stand.assess(saved, build, contract)
        return
    if fault is None:
        # Replay both on the Mac and in the Pi's directory layout.
        bundle = SimpleNamespace(
            contract=contract, manifest={"sha256": {"policy.onnx": "tested"}}
        )
        previous = tmp_path / "20261226_042410_648194"
        (previous / "bundle").mkdir(parents=True)
        (previous / "motors.yml").write_text(path.read_text())
        (previous / "bundle/manifest.json").write_text(json.dumps(bundle.manifest))
        (previous / "manifest.json").write_text(
            json.dumps(dict(host="fixture", bundle=bundle.manifest))
        )
        (previous / "stand.json").write_text(json.dumps(saved))
        evidence = qualify_walk.evidence(tmp_path, build, bundle, host="fixture")
        assert evidence == qualify_walk.evidence(tmp_path, build, bundle)
        assert evidence["stand_sha256"] == file_sha256(previous / "stand.json")
        with pytest.raises(ValueError, match="matching verified"):
            qualify_walk.evidence(tmp_path, build, bundle, host="other")
        (previous / "stand.json").write_text(
            json.dumps(dict(saved, release_verified=False))
        )
        with pytest.raises(ValueError, match="verified release"):
            qualify_walk.evidence(tmp_path, build, bundle)
        (previous / "motors.yml").write_text("{}")
        with pytest.raises(ValueError, match="different bundle or hardware"):
            qualify_walk.evidence(tmp_path, build, bundle)
        saved["settled_units"]["verify"]["left_knee_pitch"] -= 1
        with pytest.raises(RuntimeError, match="Unverified standing position"):
            qualify_stand.assess(saved, build, contract)
        saved["settled_units"]["verify"]["left_knee_pitch"] += 1
    saved["delivery_trace"]["right_leg"][12]["units"][1] += 1
    with pytest.raises(RuntimeError, match="differ"):
        qualify_stand.assess(saved, build, contract)
