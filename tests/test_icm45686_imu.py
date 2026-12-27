import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from wr2.policies.walk import torso_euler
from wr2.sensing.icm45686 import DEFAULT_SPI, GRAVITY, RawImuReading
from wr2.sensing.icm45686_imu import (
    IcmCalibration,
    IcmEstimator,
    Icm45686Worker,
    make_imu_worker,
)
from wr2.sensing.imu import (
    axis_map_to_quaternion,
    quaternion_conjugate_wxyz,
    rotate_vector_wxyz,
)
from wr2.tools import calibrate_icm45686 as tool


@pytest.fixture
def fusion():
    return pytest.importorskip(
        "imufusion", reason="Install the runtime extra to exercise the published AHRS"
    )


def raw(stamp, accel=(0, 0, GRAVITY), gyro=(0, 0, 0)):
    return RawImuReading(
        np.asarray(accel, float), np.asarray(gyro, float), 25.0, stamp, b"", 4, True
    )


def calibration_rows(readings):
    return np.asarray(
        [
            (r.received_s, *r.acceleration, *r.angular_velocity, r.temperature_c)
            for r in readings
        ]
    )


def pose_capture(accel, rate=0.0, hz=200):
    t = np.arange(0, 8, 1 / hz)
    rows = np.zeros((len(t), 8))
    rows[:, 0] = t
    rows[:, 1:4] = accel
    rows[:, 6] = rate
    rows[:, 7] = 25
    return rows


def calibrated():
    return IcmCalibration.load(
        {
            "calibration": {
                "schema_version": 1,
                "gyro_bias_rad_s": [0, 0, 0],
                "accel_bias_m_s2": [0, 0, 0],
                "accel_scale": [1, 1, 1],
            }
        }
    )


@pytest.mark.parametrize("mapping", [["+X", "+Y", "+Z"], ["+Z", "-X", "-Y"]])
@pytest.mark.parametrize("axis,angle", [(0, 0.3), (1, -0.4)])
def test_actual_fusion_torso_tilt_mount_bias_and_units(mapping, axis, angle, fusion):
    mount = axis_map_to_quaternion(mapping)
    quat = np.zeros(4)
    quat[0], quat[axis + 1] = np.cos(angle / 2), np.sin(angle / 2)
    accel_t = rotate_vector_wxyz(quaternion_conjugate_wxyz(quat), [0, 0, GRAVITY])
    accel_s = rotate_vector_wxyz(quaternion_conjugate_wxyz(mount), accel_t)
    cal = IcmCalibration(
        np.array([0.01, -0.015, 0.005]),
        np.array([0.12, -0.05, 0.1]),
        np.array([1.01, 0.99, 1.005]),
        True,
    )
    estimator = IcmEstimator(mount, cal)
    first = estimator.update(
        raw(0.0, accel_s / cal.accel_scale + cal.accel_bias, cal.gyro_bias)
    )
    assert first is None
    for i in range(1, 801):
        reading = estimator.update(
            raw(i / 200, accel_s / cal.accel_scale + cal.accel_bias, cal.gyro_bias)
        )
    assert reading is not None and estimator.ready
    expected = np.zeros(3)
    expected[axis] = angle
    np.testing.assert_allclose(torso_euler(reading.quaternion), expected, atol=0.003)
    np.testing.assert_allclose(reading.angular_velocity, 0, atol=1e-6)
    assert reading.quaternion_time_s == reading.gyro_time_s == 4.0
    assert abs(np.linalg.norm(reading.quaternion) - 1) < 1e-6


def test_yaw_uses_actual_variable_intervals_and_does_not_apply_mount_twice(fusion):
    mount = axis_map_to_quaternion(["+Z", "-X", "-Y"])
    inv = quaternion_conjugate_wxyz(mount)
    estimator = IcmEstimator(mount, calibrated())
    accel = rotate_vector_wxyz(inv, [0, 0, GRAVITY])
    for i in range(801):
        estimator.update(raw(i / 200, accel))
    stamp, angle = 4.0, 0.0
    gyro_t = np.array([0, 0, np.pi / 2])
    for dt in [0.004, 0.006] * 100:
        stamp += dt
        angle += gyro_t[2] * dt
        reading = estimator.update(raw(stamp, accel, rotate_vector_wxyz(inv, gyro_t)))
    np.testing.assert_allclose(
        torso_euler(reading.quaternion), [0, 0, angle], atol=0.002
    )
    np.testing.assert_allclose(reading.angular_velocity, gyro_t, atol=1e-6)
    duplicate = estimator.update(raw(stamp, accel))
    assert duplicate is None and estimator.last_time == stamp
    with pytest.raises(RuntimeError, match="gap"):
        estimator.update(raw(stamp + 0.368))


def test_fusion_startup_gravity_dynamic_rejection_and_invalid_samples(fusion):
    estimator = IcmEstimator([1, 0, 0, 0], calibrated())
    for i in range(801):
        assert estimator.update(raw(i / 200, [0, 0, 0])) is None
    assert not estimator.ready
    for i in range(801, 1602):
        reading = estimator.update(raw(i / 200))
    assert reading is not None
    reading = estimator.update(raw(1602 / 200, [5, 0, GRAVITY]))
    assert reading is not None and estimator.diagnostics["accelerometer_ignored"]
    np.testing.assert_allclose(torso_euler(reading.quaternion), 0, atol=0.001)
    with pytest.raises(ValueError, match="invalid"):
        estimator.update(raw(1603 / 200, [np.nan, 0, GRAVITY]))


def test_runtime_timing_trace_records_slow_empty_poll_and_restores_sensor(
    fusion, monkeypatch
):
    import gc

    now = [1.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])

    def read(register, count=1):
        now[0] += 0.06
        return b"\0"

    sensor = SimpleNamespace(open=lambda: None, close=lambda: None, read=read)
    worker = Icm45686Worker(sensor, [1, 0, 0, 0], calibrated())
    worker.timing_events = []

    def sample():
        sensor.read(25)
        worker.stop_event.set()
        return None

    sensor.sample = sample
    callbacks = list(gc.callbacks)
    worker.run()
    assert worker.error is None and worker.last_poll == (1.06, 1)
    assert [e["kind"] for e in worker.timing_events] == ["register_read", "sample_call"]
    assert worker.timing_events[0]["register"] == 25
    assert sensor.read is read and gc.callbacks == callbacks


def test_worker_reports_one_stationary_gap_even_between_control_ticks(
    fusion, monkeypatch
):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    sensor = SimpleNamespace(open=lambda: None, close=lambda: None)
    worker = Icm45686Worker(sensor, [1, 0, 0, 0], calibrated())
    monkeypatch.setattr(worker.stop_event, "wait", lambda _: False)
    rows = iter([raw(i / 200) for i in range(801)] + [None, raw(4.060), raw(4.065)])

    def sample():
        item = next(rows)
        if item is None:
            worker.stationary_hold = True
            now[0] = 4.05389
        else:
            now[0] = item.received_s
            if now[0] == 4.065:
                worker.stop_event.set()
        return item

    sensor.sample = sample
    worker.run()
    reading, diag = worker.read(with_diagnostics=True)
    assert reading.gyro_time_s == reading.quaternion_time_s == 4.065
    assert diag["sample_count"] == 803
    assert diag["hold_gap"] == dict(
        sample_s=4.060, sample_count=802, gap_s=pytest.approx(0.060)
    )


@pytest.mark.parametrize(
    "fault", ["active", "stalled", "rotation", "freefall", "twice"]
)
def test_icm_gap_exception_requires_one_bounded_stationary_hold(fusion, fault):
    estimator = IcmEstimator([1, 0, 0, 0], calibrated())
    for i in range(801):
        estimator.update(raw(i / 200))
    if fault == "twice":
        estimator.update(raw(4.054), stationary_hold=True)
    item = raw(
        {"stalled": 4.071, "twice": 4.108}.get(fault, 4.054),
        accel=(0, 0, 0 if fault == "freefall" else GRAVITY),
        gyro=(0.2 if fault == "rotation" else 0, 0, 0),
    )
    with pytest.raises(RuntimeError, match="gap|Motion"):
        estimator.update(item, stationary_hold=fault != "active")


@pytest.mark.parametrize("close_failure", [False, True])
def test_worker_faults_on_acquisition_gap_and_releases_sensor(fusion, close_failure):
    rows = iter([raw(0), raw(0.368)])
    sensor = SimpleNamespace(open=lambda: None, sample=lambda: next(rows), closed=False)

    def close():
        sensor.closed = True
        if close_failure:
            raise OSError("SPI close failed")

    sensor.close = close
    worker = Icm45686Worker(sensor, [1, 0, 0, 0], calibrated())
    worker.run()
    assert sensor.closed
    with pytest.raises(RuntimeError, match="gap"):
        worker.read()
    if close_failure:
        assert "cleanup failed: SPI close failed" in worker.error


@pytest.mark.parametrize(
    "value",
    [
        [],
        {"schema_version": 2},
        {"accel_scale": [1, 1]},
        {"gyro_bias_rad_s": [np.nan, 0, 0]},
        {"accel_scale": [0, 1, 1]},
    ],
)
def test_reject_invalid_calibration(value):
    with pytest.raises(ValueError):
        IcmCalibration.load({"calibration": value})


def hand_poses():
    # Directions of the five accepted mounted poses, plus seven other inclinations.
    raw_vectors = np.array(
        [
            [9.728, -0.782, 1.195],
            [-9.771, -0.769, 0.887],
            [0.505, 9.809, 0.277],
            [-0.805, -9.744, -0.948],
            [-0.072, 0.382, 9.939],
            [0.6, 0.15, -1],
            [1, 1, -1],
            [1, 1, 1],
            [-1, -1, -1],
            [1, -1, -1],
            [-1, 1, -1],
            [1, -1, 1],
        ]
    )
    unit = raw_vectors / np.linalg.norm(raw_vectors, axis=1, keepdims=True)
    return unit * GRAVITY


def test_imprecise_gravity_poses_fit_bias_scale_and_check_unseen_data():
    bias, scale = np.array([0.1, -0.2, 0.05]), np.array([1.01, 0.99, 1.005])
    samples = hand_poses() / scale + bias
    result = tool.fit_accelerometer(samples[:9], samples[9:])
    np.testing.assert_allclose(result["accel_bias_m_s2"], bias, atol=1e-8)
    np.testing.assert_allclose(result["accel_scale"], scale, atol=1e-8)
    assert max(result["accel_validation_errors_g"]) < 1e-8
    samples[-1] *= 1.045
    with pytest.raises(ValueError, match="validation"):
        tool.fit_accelerometer(samples[:9], samples[9:])


def test_insufficient_coverage_and_duplicate_checks_cannot_pass():
    poses = hand_poses()
    assert "shoulders are well below" in tool.coverage_hint(poses[:5])
    with pytest.raises(ValueError, match="coverage"):
        tool.fit_accelerometer(poses[:5], poses[9:])
    with pytest.raises(ValueError, match="Duplicate"):
        tool.fit_accelerometer(poses[:9], poses[:3])
    with pytest.raises(ValueError, match="coverage"):
        tool.fit_accelerometer(np.tile(poses[0], (10, 1)), poses[9:])


def test_failed_holdout_repeats_only_validation_poses(monkeypatch):
    poses = hand_poses()
    state = dict(fit=poses[:9].tolist(), checks=poses[9:].tolist())
    state["checks"][-1] = (poses[-1] * 1.04).tolist()
    samples = iter(poses[9:])

    def capture(sensor, seconds):
        return pose_capture(next(samples))

    monkeypatch.setattr(tool, "capture", capture)
    prompts = []

    def confirm(message):
        prompts.append(message)
        return ""

    result = tool.collect_poses(None, np.zeros(3), state, lambda: None, confirm)
    assert len(prompts) == 4
    assert all(f"Pose {9 + i} (check {i} of 3)" in prompts[i] for i in range(1, 4))
    assert result["accel_fit_means_m_s2"] == poses[:9].tolist()
    assert max(result["accel_validation_errors_g"]) < 1e-8


def test_pose_and_retries_wait_for_confirmation_before_sampling(monkeypatch, capsys):
    upright = np.array([0, 0, GRAVITY])
    on_back = np.array([0, GRAVITY, 0])
    state = dict(fit=[upright.tolist()], checks=[])
    # Resume after upright. Try a duplicate, move during the next capture,
    # then accept the back pose and quit at the following instruction.
    windows = iter([(upright, 0), (on_back, 0.1), (on_back, 0)])
    reads = []
    replies = iter([("wait", 0), ("", 0), ("", 1), ("", 2), ("q", 3)])

    def confirm(message):
        reply, expected_count = next(replies)
        assert len(reads) == expected_count
        if reply == "q":
            assert "Next fit pose 3" in message and "chest down" in message
        else:
            assert (
                "Next fit pose 2" in message and "chest facing the ceiling" in message
            )
        return reply

    def capture(sensor, seconds):
        reads.append(seconds)
        accel, rate = next(windows)
        return pose_capture(accel, rate)

    monkeypatch.setattr(tool, "capture", capture)
    with pytest.raises(KeyboardInterrupt):
        tool.collect_poses(
            None,
            np.zeros(3),
            state,
            lambda: None,
            confirm,
        )
    output = capsys.readouterr().out
    assert output.count("too close to pose 1 (upright)") == 1
    assert output.count("Pose not saved") == 1
    assert "Accepted pose 2 (back)" in output
    assert "net rotation rate" in output and "limit 1°/s" in output
    assert reads == [8, 8, 8]
    np.testing.assert_allclose(state["fit"], [upright, on_back])


def test_duplicate_lean_at_pose_11_offers_a_flat_roll_or_another_tilt(
    monkeypatch, capsys
):
    def pose(x, y, z):
        direction = np.array([x, y, z], dtype=float)
        return (direction * GRAVITY / np.linalg.norm(direction)).tolist()

    first_ten = [
        pose(*v)
        for v in (
            (0, 0, 1),
            (0, 1, 0),
            (0, -1, 0),
            (1, 0, 0),
            (-1, 0, 0),
            (0, 0, -1),
            (0, 1, 1),
            (0, -1, 1),
            (-1, 0, 1),
            (1, 0, 1),
        )
    ]
    state = dict(fit=first_ten[:9], checks=first_ten[9:])
    attempts = []
    prompts = []

    def capture(sensor, seconds):
        attempts.append(seconds)
        return pose_capture(first_ten[-1])

    def confirm(message):
        prompts.append(message)
        assert "Pose 11 (check 2 of 3)" in message
        assert "n = another pose" in message
        if len(prompts) == 1:
            return ""
        if "G · Roll left from the front" in message:
            return "q"
        assert len(prompts) <= 5
        return "n"

    monkeypatch.setattr(tool, "capture", capture)
    with pytest.raises(KeyboardInterrupt):
        tool.collect_poses(
            None,
            np.zeros(3),
            state,
            lambda: pytest.fail("Saved without a new pose"),
            confirm,
        )
    assert attempts == [8]
    assert "too close to pose 10 (C · Lean left)" in capsys.readouterr().out
    assert "chest DOWN" in prompts[-1] and "RIGHT shoulder and hip" in prompts[-1]
    assert "head and waist at the same height" in prompts[-1]
    assert state["fit"] + state["checks"] == first_ten


@pytest.mark.parametrize(
    "tilt,letter",
    [
        ((0, 1, 1), "A"),
        ((0, -1, 1), "B"),
        ((1, 0, 1), "C"),
        ((-1, 0, 1), "D"),
        ((1, 1, 0), "E"),
        ((-1, 1, 0), "F"),
        ((1, -1, 0), "G"),
        ((-1, -1, 0), "H"),
    ],
)
def test_illustrated_pose_matches_sensor_axes_and_disappears_once_saved(tilt, letter):
    measured = np.asarray(tilt) * GRAVITY / np.sqrt(2)
    # Slight error in positioning should still identify the same physical pose.
    measured += [0.08, -0.1, 0.03]
    assert tool.pose_label(measured).startswith(letter + " · ")
    assert not any(
        h.startswith(letter + " · ") for h in tool.pose_suggestions([measured])
    )


def test_calibration_migration_preserves_motors_and_requires_measurements(tmp_path):
    config = {
        "schema_version": 1,
        "motors": {"left_hip": {"id": 1, "zero_unit": 500}},
        "boards": {"left": {"port": "/dev/test"}},
        "spi": {"wake_pin": 25},
        "imu": {"sensor": "bno085", "axis_map": ["+X", "+Y", "+Z"]},
        "timing": {"qualified": True, "max_imu_age_s": 0.1},
    }
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    tool.initialize(path)
    saved = tool.load_config(path)
    assert saved["motors"] == config["motors"] and saved["boards"] == config["boards"]
    assert saved["spi"] == DEFAULT_SPI and not saved["timing"]["qualified"]
    assert saved["timing"]["max_imu_age_s"] == 0.05
    assert (
        saved["imu"]["axis_map"] is None
        and not IcmCalibration.load(saved["imu"]).calibrated
    )
    assert isinstance(make_imu_worker(saved, [1, 0, 0, 0]), Icm45686Worker)


def test_stationary_calibration_rejects_motion():
    rows = calibration_rows(
        [raw(i / 200, gyro=(0.1 * (1 if i % 2 else -1), 0, 0)) for i in range(100)]
    )
    with pytest.raises(ValueError, match="moved"):
        tool.stationary(rows)


def test_pose_finds_one_contiguous_quiet_hold_amid_hand_adjustments():
    pose = np.array([0, -1, 1]) * GRAVITY / np.sqrt(2)
    rows = pose_capture([0, 0, GRAVITY], rate=0.35, hz=202)
    t = rows[:, 0]
    still = (t >= 4.1) & (t < 6.4)
    rows[still, 1:4] = pose
    bias = np.array([-0.004, -0.0017, -0.001])
    # A small oscillation exceeds the old single-sample gyro peak limit.
    angle = 0.002 * np.sin(2 * np.pi * 6 * t[still])
    rows[still, 2] += pose[2] * angle
    rows[still, 3] -= pose[1] * angle
    rows[still, 4:7] = bias
    rows[still, 4] += 0.002 * 2 * np.pi * 6 * np.cos(2 * np.pi * 6 * t[still])
    with pytest.raises(ValueError):
        tool.stationary(rows[still], bias)
    mean, match, detail = tool.select_pose_window(rows, bias, [])
    assert match is None and "°/s" in detail
    np.testing.assert_allclose(mean, pose, atol=0.001)


def test_pose_uses_quietest_new_orientation_without_fitting_to_gravity():
    upright = [0, 0, GRAVITY]
    target = [0, 1.014 * GRAVITY, 0]
    rows = pose_capture(upright)
    rows[500:1000, 1:4] = [-GRAVITY, 0, 0]
    rows[500:1000, 6] = 0.012
    rows[1000:, 1:4] = target
    rows[1000:, 6] = 0.002
    mean, match, _ = tool.select_pose_window(rows, np.zeros(3), [upright])
    assert match is None
    np.testing.assert_allclose(mean, target, atol=1e-10)


@pytest.mark.parametrize(
    "fault", ["brief_holds", "drift", "shaking", "invalid", "gap", "short"]
)
def test_accel_window_rejects_unreliable_data(fault):
    rows = pose_capture([0, 0, GRAVITY])
    if fault == "brief_holds":
        # Disjoint one-second rests must not be stitched into a valid pose.
        rows[rows[:, 0] % 2 < 1, 6] = 0.2
        reason = "rotation"
    elif fault == "drift":
        rows[:, 1] = rows[:, 0] * 0.02 * GRAVITY
        reason = "gravity vector change"
    elif fault == "shaking":
        rows[:, 1] = 0.06 * GRAVITY * np.sin(rows[:, 0] * 2 * np.pi * 5)
        reason = "acceleration variation"
    elif fault == "invalid":
        rows[800, 1] = np.nan
        reason = "invalid"
    elif fault == "gap":
        rows[800:, 0] += 0.059
        reason = "gap"
    else:
        rows = rows[:300]
        reason = "continuous"
    with pytest.raises(ValueError, match=reason):
        tool.select_pose_window(rows, np.zeros(3), [])


def test_gyro_measurement_saves_bias_and_keeps_accel_mount_and_servo_settings(
    tmp_path, monkeypatch
):
    config = {
        "schema_version": 1,
        "spi": dict(DEFAULT_SPI),
        "motors": {"test": {"id": 2}},
        "imu": {
            "sensor": "icm45686",
            "axis_map": ["+Z", "-X", "-Y"],
            "calibration": {
                "accel_bias_m_s2": [0.1, -0.2, 0.1],
                "accel_scale": [1, 1, 1],
            },
        },
        "timing": {"qualified": True},
    }
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    sensor = SimpleNamespace(open=lambda: None, closed=False)
    sensor.close = lambda: setattr(sensor, "closed", True)
    rows = calibration_rows(
        [raw(i / 200, gyro=[0.002, -0.001, 0.0005]) for i in range(2000)]
    )
    monkeypatch.setattr(tool, "capture", lambda *_: rows)
    tool.calibrate(path, "gyro", factory=lambda _: sensor, sleep=lambda _: None)
    saved = tool.load_config(path)
    np.testing.assert_allclose(
        saved["imu"]["calibration"]["gyro_bias_rad_s"], [0.002, -0.001, 0.0005]
    )
    assert saved["imu"]["axis_map"] == config["imu"]["axis_map"]
    assert (
        saved["motors"] == config["motors"]
        and not saved["timing"]["qualified"]
        and sensor.closed
    )


def test_rejected_calibration_closes_sensor_and_does_not_write_config(
    tmp_path, monkeypatch
):
    path = tmp_path / "motors.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "spi": dict(DEFAULT_SPI),
                "imu": {"sensor": "icm45686"},
            }
        )
    )
    original = path.read_text()
    sensor = SimpleNamespace(open=lambda: None, closed=False)
    sensor.close = lambda: setattr(sensor, "closed", True)
    monkeypatch.setattr(
        tool, "capture", lambda *_: calibration_rows([raw(0, gyro=[1, 0, 0])])
    )
    with pytest.raises(ValueError, match="Stationary"):
        tool.calibrate(path, "gyro", factory=lambda _: sensor, sleep=lambda _: None)
    assert sensor.closed and path.read_text() == original


def test_plan_is_read_only_and_does_not_open_hardware(tmp_path, monkeypatch):
    path = tmp_path / "motors.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "spi": dict(DEFAULT_SPI),
                "imu": {"sensor": "icm45686", "axis_map": None},
            }
        )
    )
    original = path.read_text()
    monkeypatch.setattr(
        tool, "Icm45686", lambda _: pytest.fail("plan opened the sensor")
    )
    result = tool.plan(path)
    assert result["read_only"] and not result["migration_required"]
    assert result["saved_parameters"] == dict.fromkeys(
        ("gyro_bias_rad_s", "accel_bias_m_s2", "accel_scale")
    )
    assert [step["command"] for step in result["procedure"]] == [
        "gyro",
        "accel",
        "level-forward",
        "level-left-right",
        "axes",
        "verify",
    ]
    assert path.read_text() == original


def test_cli_plan_does_not_import_hardware_or_training(tmp_path):
    import json
    import subprocess
    import sys

    path = tmp_path / "motors.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "spi": dict(DEFAULT_SPI),
                "imu": {"sensor": "icm45686"},
            }
        )
    )
    before = path.read_text()
    code = (
        "import sys; from wr2.tools.calibrate_icm45686 import main; main(); "
        "assert not any(m in sys.modules for m in ('spidev','RPi.GPIO','imufusion','jax','torch','mujoco'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, "plan", "--config", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["read_only"] and path.read_text() == before


def test_calibration_capture_keeps_numeric_values_and_rejects_long_gaps():
    clock = SimpleNamespace(now=0.0)

    def sample():
        clock.now += 0.005
        return raw(clock.now, accel=[0.1, 0.2, GRAVITY], gyro=[0.002, -0.001, 0.0005])

    rows = tool.capture(
        SimpleNamespace(sample=sample),
        0.1,
        clock=lambda: clock.now,
        sleep=lambda _: None,
    )
    assert rows.shape == (20, 8) and not rows.dtype.hasobject
    np.testing.assert_allclose(rows[:, 1:4], np.tile([0.1, 0.2, GRAVITY], (20, 1)))
    np.testing.assert_allclose(rows[:, 4:7], np.tile([0.002, -0.001, 0.0005], (20, 1)))
    assert np.all(np.diff(rows[:, 0]) > 0)
    clock.now = 0
    reports = iter([raw(0.005), raw(0.065)])
    with pytest.raises(RuntimeError, match="gap"):
        tool.capture(
            SimpleNamespace(sample=lambda: next(reports)),
            0.1,
            clock=lambda: clock.now,
            sleep=lambda _: None,
        )


def test_digital_level_recovers_mount_with_nonzero_and_cross_axis_tilt():
    trim = np.array([np.sqrt(1 - 0.02**2 - 0.03**2), -0.02, 0.03, 0])
    inverse = quaternion_conjugate_wxyz(trim)
    forward, sideways = np.sin(np.deg2rad([3.4, -2.7]))
    refs = []
    for x, y, angle in [(-forward, 0.07, 3.4), (0.09, sideways, -2.7)]:
        up = rotate_vector_wxyz(inverse, [x, y, np.sqrt(1 - x**2 - y**2)])
        refs.append({"up": up.tolist(), "reference_deg": angle})
    np.testing.assert_allclose(tool.level_correction(*refs), trim, atol=1e-6)
    # A legacy reference represents a physically horizontal measurement.
    lateral = rotate_vector_wxyz(inverse, [0, 0, 1])
    np.testing.assert_allclose(tool.level_correction(refs[0], lateral), trim, atol=1e-6)


def test_mounted_level_composes_once_and_preserves_relative_yaw():
    from wr2.sensing.imu import hardware_imu_mount

    up = np.array([0.02, 0.08, np.sqrt(1 - 0.08**2 - 0.02**2)]) * GRAVITY
    cal = IcmCalibration(
        np.zeros(3), np.array([0.1, -0.12, 0.13]), np.array([1.01, 1.02, 0.99]), True
    )
    reference = tool.level_reference(up / cal.accel_scale + cal.accel_bias, cal)
    level = tool.level_correction(reference, reference)
    config = {"imu": {"axis_map": ["+Y", "-X", "+Z"], "level_quat_wxyz": level}}
    mount = hardware_imu_mount(config, [1, 0, 0, 0])
    np.testing.assert_allclose(
        rotate_vector_wxyz(mount, up), [0, 0, GRAVITY], atol=3e-6
    )
    np.testing.assert_allclose(level[3], 0, atol=1e-6)
    assert rotate_vector_wxyz(mount, [0, 1, 0])[0] > 0.99
    assert rotate_vector_wxyz(mount, [1, 0, 0])[1] < -0.99
    with pytest.raises(ValueError, match="10 degrees"):
        tool.level_reference(np.array([0.0, GRAVITY, 0.0]), calibrated())
    with pytest.raises(ValueError, match="10 degrees"):
        # Each tilt is under the limit, but their combined correction exceeds it.
        tool.level_correction(
            [0.14, 0, np.sqrt(1 - 0.14**2)], [0, 0.14, np.sqrt(1 - 0.14**2)]
        )
    for invalid in ([1, 0, 0, 0.3], [0, 1, 0, 0], [0, 0, 0, 0], [1, np.nan, 0, 0]):
        config["imu"]["level_quat_wxyz"] = invalid
        with pytest.raises(ValueError, match="level_quat_wxyz"):
            hardware_imu_mount(config, [1, 0, 0, 0])


@pytest.mark.parametrize(
    "problem", ["missing", "empty", "stale", "invalid", "unknown_origin"]
)
def test_strict_resume_never_starts_over_or_overwrites_progress(tmp_path, problem):
    path = tmp_path / "motors.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "spi": dict(DEFAULT_SPI),
                "imu": {"sensor": "icm45686"},
            }
        )
    )
    original = path.read_bytes()
    progress = tmp_path / ".motors.yml.icm45686-progress.json"
    saved = dict(
        config_sha256=hashlib.sha256(original).hexdigest(),
        fit=[],
        checks=[],
        directions={},
    )
    if problem == "stale":
        saved["config_sha256"] = "old"
    if problem == "unknown_origin":
        saved["config_sha256"] = "a" * 64
        saved["fit"] = [[0, 0, GRAVITY]]
    if problem == "invalid":
        del saved["directions"]
    if problem != "missing":
        progress.write_text(json.dumps(saved))
    with pytest.raises(
        ValueError,
        match="No pending|No pose|Cannot verify the original|Invalid calibration",
    ):
        tool.calibrate(
            path,
            "wizard",
            resume=True,
            factory=lambda _: pytest.fail("Opened SPI without saved poses"),
        )
    assert path.read_bytes() == original
    if problem == "missing":
        assert not progress.exists()
    else:
        assert json.loads(progress.read_text()) == saved


@pytest.mark.parametrize("change", ["motors", "imu", "spi"])
def test_resume_uses_installed_sensor_settings_only(tmp_path, monkeypatch, change):
    path = tmp_path / "motors.yml"
    config = {
        "schema_version": 1,
        "motors": {"waist_yaw_drive": {"id": 1, "zero_unit": None}},
        "spi": dict(DEFAULT_SPI),
        "imu": {
            "sensor": "icm45686",
            "calibration": {"gyro_bias_rad_s": [0.001, 0, 0]},
        },
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    sensor = SimpleNamespace(open=lambda: None, close=lambda: None)
    monkeypatch.setattr(tool, "capture", lambda *_: pose_capture([0, 0, GRAVITY]))
    replies = iter(["", "q"])
    with pytest.raises(KeyboardInterrupt):
        tool.calibrate(
            path, "wizard", factory=lambda _: sensor, input_fn=lambda _: next(replies)
        )
    progress = tmp_path / ".motors.yml.icm45686-progress.json"
    assert len(json.loads(progress.read_text())["fit"]) == 1
    if change == "motors":
        config["motors"]["waist_yaw_drive"]["zero_unit"] = 500
        config["timing"] = {"qualified": False}
    elif change == "imu":
        config["imu"]["calibration"]["gyro_bias_rad_s"][0] = 0.002
    else:
        config["spi"]["baudrate"] = 500000
    path.write_text("# reordered file\n" + yaml.safe_dump(config, sort_keys=True))
    before = path.read_bytes(), progress.read_bytes()
    if change == "motors":

        def pause(prompt):
            assert "Next fit pose 2" in prompt
            return "q"

        with pytest.raises(KeyboardInterrupt):
            tool.calibrate(
                path, "wizard", resume=True, factory=lambda _: sensor, input_fn=pause
            )
    else:
        field = "imu.calibration" if change == "imu" else "spi.baudrate"
        with pytest.raises(ValueError, match=field):
            tool.calibrate(
                path, "wizard", resume=True, factory=lambda _: pytest.fail("Opened SPI")
            )
    assert (path.read_bytes(), progress.read_bytes()) == before


@pytest.mark.parametrize("operation", ["accel", "wizard"])
def test_explicit_resume_from_six_poses_prompts_for_seventh_before_sampling(
    tmp_path, operation
):
    path = tmp_path / "motors.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "spi": dict(DEFAULT_SPI),
                "imu": {
                    "sensor": "icm45686",
                    "calibration": {"gyro_bias_rad_s": [0, 0, 0]},
                },
            }
        )
    )
    original = path.read_bytes()
    progress = tmp_path / ".motors.yml.icm45686-progress.json"
    saved = dict(
        config_sha256=hashlib.sha256(original).hexdigest(),
        fit=hand_poses()[:6].tolist(),
        checks=[],
        directions={},
    )
    progress.write_text(json.dumps(saved))
    prompts = []

    def pause(message):
        prompts.append(message)
        return "q"

    sensor = SimpleNamespace(
        open=lambda: None,
        close=lambda: None,
        sample=lambda: pytest.fail("Captured before confirmation"),
    )
    with pytest.raises(KeyboardInterrupt):
        tool.calibrate(
            path, operation, resume=True, factory=lambda _: sensor, input_fn=pause
        )
    assert len(prompts) == 1 and "Next fit pose 7." in prompts[0]
    assert path.read_bytes() == original and json.loads(progress.read_text()) == saved


def test_wizard_retries_motion_and_duplicates_resumes_and_only_installs_after_verification(
    tmp_path, monkeypatch, capsys
):
    bias, scale = np.array([0.1, -0.2, 0.05]), np.array([1.01, 0.99, 1.005])
    gyro = np.array([-0.00412, -0.00168, -0.00096])
    config = {
        "schema_version": 1,
        "spi": dict(DEFAULT_SPI),
        "motors": {"test": {"id": 7, "zero_unit": 420}},
        "timing": {"qualified": True},
        "imu": {
            "sensor": "icm45686",
            "axis_map": None,
            "calibration": {
                "gyro_bias_rad_s": gyro.tolist(),
                "gyro_temperature_c": 25.74,
            },
        },
    }
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    original = path.read_bytes()
    sensor = SimpleNamespace(open=lambda: None, closed=False)
    sensor.close = lambda: setattr(sensor, "closed", True)

    def window(accel, seconds, omega=(0, 0, 0)):
        n = int(200 * seconds)
        return np.column_stack(
            (
                np.arange(n) / 200,
                np.tile(accel / scale + bias, (n, 1)),
                np.tile(gyro + omega, (n, 1)),
                np.full(n, 26.0),
            )
        )

    poses = hand_poses()
    captures = [
        window(poses[0], 8, [0.06, 0, 0]),
        window(poses[0], 8),
        window(poses[0], 8),
    ]
    for pose in poses[1:]:
        captures.append(window(pose, 8))
    upright = np.array([0.2, 0.75, np.sqrt(GRAVITY**2 - 0.2**2 - 0.75**2)])
    captures.extend([window(upright, 10), window(upright, 10)])
    for motion in ([0, 0, -0.25], [0, 0, 0.25], [-0.23, 0, 0], [0, 0.29, 0]):
        captures.extend([window(upright, 1), window(upright, 3, motion)])

    interrupted = False

    def capture(sensor, seconds):
        nonlocal interrupted
        if len(captures) == 9 and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        out = captures.pop(0)
        assert len(out) == int(200 * seconds)
        return out

    monkeypatch.setattr(tool, "capture", capture)
    statuses = iter([False, True, False, True, True, True])
    checks = []

    def verify(path, duration, output, *, candidate, level_check=None):
        checks.append((duration, level_check))
        assert path.read_bytes() == original and sensor.closed
        assert candidate["imu"]["axis_map"] == ["+Y", "-X", "+Z"]
        assert len(candidate["imu"]["axis_map_measurements"]) == 3
        assert candidate["imu"]["level_quat_wxyz"][1] != 0
        return {"passed": next(statuses)}

    monkeypatch.setattr(tool, "verify", verify)

    def run(resume=False):
        return tool.calibrate(
            path,
            "wizard",
            factory=lambda _: sensor,
            input_fn=lambda question: "0" if "Signed degrees" in question else "",
            resume=resume,
        )

    with pytest.raises(KeyboardInterrupt):
        run()
    assert sensor.closed and path.read_bytes() == original
    progress = json.loads((tmp_path / ".motors.yml.icm45686-progress.json").read_text())
    assert list(progress["level_references"]) == ["forward"] and "level" not in progress
    assert not run() and path.read_bytes() == original
    assert not run(resume=True) and path.read_bytes() == original
    assert run(resume=True) and not captures
    assert checks == [
        (60, None),
        (60, None),
        (10, ("forward", 0)),
        (60, None),
        (10, ("forward", 0)),
        (10, ("left-right", 0)),
    ]
    saved = tool.load_config(path)
    new = saved["imu"]["calibration"]
    np.testing.assert_allclose(new["accel_bias_m_s2"], bias, atol=1e-8)
    np.testing.assert_allclose(new["accel_scale"], scale, atol=1e-8)
    assert (
        new["gyro_bias_rad_s"] == gyro.tolist() and new["gyro_temperature_c"] == 25.74
    )
    assert saved["motors"] == config["motors"] and not saved["timing"]["qualified"]
    assert not list(tmp_path.glob("*.icm45686-progress.json"))
    messages = capsys.readouterr().out
    assert (
        "too close to pose 1 (left side)" in messages
        and "expected +Z" in messages
        and "Resuming" in messages
    )


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "stalled",
        "quaternion_stale",
        "invalid_quaternion",
        "invalid_gyro",
        "gravity_wrong",
        "gravity_missing",
        "residual_bias",
        "tilt_change",
        "worker_gap",
        "shutdown_error",
    ],
)
def test_production_verify_preserves_failure_artifacts_and_closes_worker(
    tmp_path, monkeypatch, fault
):
    from wr2.sensing.imu import ImuReading
    import json

    config = {
        "schema_version": 1,
        "spi": dict(DEFAULT_SPI),
        "imu": {
            "sensor": "icm45686",
            "axis_map": ["+X", "+Y", "+Z"],
            "level_quat_wxyz": [1, 0, 0, 0],
            "calibration": {
                "gyro_bias_rad_s": [0, 0, 0],
                "accel_bias_m_s2": [0, 0, 0],
                "accel_scale": [1, 1, 1],
            },
        },
    }
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(tool.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        tool.time, "sleep", lambda dt: setattr(clock, "now", clock.now + dt)
    )
    worker = SimpleNamespace(
        start=lambda: None,
        closed=False,
        diagnostics={
            "sample_count": 0,
            "max_sample_gap_s": 0.005,
            "acceleration_norm_g": 1.0,
        },
    )

    def read(*, with_diagnostics=False):
        bad = clock.now >= 0.04
        if fault == "stalled" and bad:
            raise RuntimeError("ICM stream stalled")
        worker.diagnostics["sample_count"] += 4
        if fault == "gravity_wrong" and bad:
            worker.diagnostics["acceleration_norm_g"] = 0.8
        if fault == "gravity_missing" and bad:
            worker.diagnostics.pop("acceleration_norm_g", None)
        if fault == "worker_gap" and bad:
            worker.diagnostics["max_sample_gap_s"] = 0.059
        quat = np.array([2 if fault == "invalid_quaternion" and bad else 1, 0, 0, 0])
        gyro = (
            np.array([np.nan, 0, 0]) if fault == "invalid_gyro" and bad else np.zeros(3)
        )
        if fault == "residual_bias":
            gyro[0] = 0.007
        if fault == "tilt_change" and bad:
            quat = np.asarray([np.cos(0.04), np.sin(0.04), 0.0, 0.0])
        quat_time = (
            clock.now - 0.06 if fault == "quaternion_stale" and bad else clock.now
        )
        reading = ImuReading(quat, gyro, quat_time, clock.now)
        return (reading, worker.diagnostics) if with_diagnostics else reading

    worker.read = read

    def close():
        worker.closed = True
        if fault == "shutdown_error":
            worker.error = "SPI close failed"

    worker.close = close
    monkeypatch.setattr(tool, "make_imu_worker", lambda *_: worker)
    output = tmp_path / "verify"
    report = tool.verify(path, 0.12, output)
    assert report["passed"] is (fault is None) and worker.closed
    assert json.loads((output / "summary.json").read_text())["passed"] is (
        fault is None
    )
    assert json.loads((output / "samples.json").read_text())
    if fault == "stalled":
        assert "ICM stream stalled" in report["errors"]
    elif fault is not None:
        assert report["errors"]


@pytest.mark.parametrize(
    "check, passed",
    [
        (None, True),
        (("forward", +5.0), True),
        (("left-right", -6.0), True),
        (("forward", -5.0), False),
        (("left-right", -4.8), False),
    ],
)
def test_verification_compares_only_the_digital_level_axis(
    tmp_path, monkeypatch, check, passed
):
    from wr2.sensing.imu import ImuReading

    # A steady torso inclined 5 degrees front-down and 6 degrees left-down.
    x, y = np.sin(np.deg2rad([-5, -6]))
    up = np.array([x, y, np.sqrt(1 - x * x - y * y)])
    quat = tool.level_correction(up, up)
    config = {
        "schema_version": 1,
        "spi": dict(DEFAULT_SPI),
        "imu": dict(
            sensor="icm45686",
            axis_map=tool.AXIS_MAP,
            level_quat_wxyz=[1, 0, 0, 0],
            calibration=dict(
                gyro_bias_rad_s=[0] * 3, accel_bias_m_s2=[0] * 3, accel_scale=[1] * 3
            ),
        ),
    }
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(tool.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        tool.time, "sleep", lambda dt: setattr(clock, "now", clock.now + dt)
    )
    diag = dict(sample_count=0, max_sample_gap_s=0.005, acceleration_norm_g=1.0)

    def read(*, with_diagnostics=False):
        diag["sample_count"] += 4
        reading = ImuReading(quat, np.zeros(3), clock.now, clock.now)
        return (reading, diag) if with_diagnostics else reading

    worker = SimpleNamespace(
        start=lambda: None, close=lambda: None, read=read, diagnostics=diag
    )
    monkeypatch.setattr(tool, "make_imu_worker", lambda *_: worker)
    output = tmp_path / "20261222_130000_000000"
    report = tool.verify(
        tmp_path / "motors.yml",
        10 if check else 60,
        output,
        candidate=config,
        level_check=check,
    )
    assert report["passed"] is passed
    name = check[0] if check else "stability"
    assert tool.verification_status(config, tmp_path / "next") == {name: passed}
    if check:
        expected = 5 if name == "forward" else -6
        assert report["metrics"]["inclination_deg"] == pytest.approx(expected, abs=1e-4)
        assert report["metrics"]["error_deg"] == pytest.approx(
            expected - check[1], abs=1e-4
        )
    else:
        assert "error_deg" not in report["metrics"]


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, EOFError])
def test_calibration_cli_reports_interruption_exit_code(monkeypatch, interruption):
    import sys

    monkeypatch.setattr(sys, "argv", ["calibrate_icm45686", "gyro"])

    def interrupt(*args):
        raise interruption()

    monkeypatch.setattr(tool, "calibrate", interrupt)
    with pytest.raises(SystemExit) as error:
        tool.main()
    assert error.value.code == 130
