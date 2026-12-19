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


def test_six_pose_fit_recovers_bias_scale_and_rejects_mislabeled_pose():
    bias, scale = np.array([0.1, -0.2, 0.05]), np.array([1.01, 0.99, 1.005])
    means = {}
    for pose in tool.POSES:
        target = np.zeros(3)
        target["XYZ".index(pose[1])] = GRAVITY * (1 if pose[0] == "+" else -1)
        means[pose] = target / scale + bias
    fitted_bias, fitted_scale, residual = tool.fit_accelerometer(means)
    np.testing.assert_allclose(fitted_bias, bias, atol=1e-12)
    np.testing.assert_allclose(fitted_scale, scale, atol=1e-12)
    assert max(residual) < 1e-12
    means["+X"], means["-X"] = means["-X"], means["+X"]
    with pytest.raises(ValueError, match="pose"):
        tool.fit_accelerometer(means)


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
    rows = [raw(i / 200, gyro=(0.1 * (1 if i % 2 else -1), 0, 0)) for i in range(100)]
    with pytest.raises(ValueError, match="moved"):
        tool.stationary(rows)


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
    rows = [raw(i / 200, gyro=[0.002, -0.001, 0.0005]) for i in range(2000)]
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
    monkeypatch.setattr(tool, "capture", lambda *_: [raw(0, gyro=[1, 0, 0])])
    with pytest.raises(ValueError, match="Stationary"):
        tool.calibrate(path, "gyro", factory=lambda _: sensor, sleep=lambda _: None)
    assert sensor.closed and path.read_text() == original


@pytest.mark.parametrize(
    "fault", [None, "stalled", "quaternion_stale", "invalid_quaternion", "invalid_gyro"]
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
        diagnostics={"sample_count": 0, "max_sample_gap_s": 0.005},
    )

    def read():
        bad = clock.now >= 0.04
        if fault == "stalled" and bad:
            raise RuntimeError("ICM stream stalled")
        worker.diagnostics["sample_count"] += 4
        quat = np.array([2 if fault == "invalid_quaternion" and bad else 1, 0, 0, 0])
        gyro = (
            np.array([np.nan, 0, 0]) if fault == "invalid_gyro" and bad else np.zeros(3)
        )
        quat_time = (
            clock.now - 0.06 if fault == "quaternion_stale" and bad else clock.now
        )
        return ImuReading(quat, gyro, quat_time, clock.now)

    worker.read = read
    worker.close = lambda: setattr(worker, "closed", True)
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
