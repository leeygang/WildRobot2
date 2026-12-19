"""Robot-axis calibration and hardware mount checks without GPIO or SPI devices."""

import itertools
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from wr2.sensing.bno085 import ImuReading
from wr2.sensing.imu import (
    axis_map_to_quaternion,
    canonicalize_sensor_sample,
    hardware_imu_mount,
    normalize_quaternion_wxyz,
    quaternion_conjugate_wxyz,
    quaternion_multiply_wxyz,
    rotate_vector_wxyz,
)
from wr2.sim.real_world import RealWorld
from wr2.tools import setup_imu
from wr2.tools.servo_setup import TEMPLATE


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class Reader:
    def __init__(self, clock):
        self.clock = clock
        self.closed = self.started = False
        self.gyro = np.zeros(3)

    def start(self):
        self.started = True

    def read(self):
        stamp = min(
            self.clock(), 100 + np.floor((self.clock() - 100 + 1e-9) / 0.02) * 0.02
        )
        return ImuReading(np.asarray([1, 0, 0, 0]), self.gyro, stamp, stamp)

    def close(self):
        self.closed = True


def replies(values):
    answers = iter(values)
    return lambda prompt: next(answers)


@pytest.fixture
def calibration(tmp_path):
    config = yaml.safe_load(TEMPLATE.read_text())
    config["imu"] = {"sensor": "bno085", "axis_map": ["+X", "+Y", "+Z"], "note": "keep"}
    config["spi"] = {"cs_pin": 8, "int_pin": 17, "reset_pin": 27, "wake_pin": 25,
                     "baudrate": 50000, "read_skip_bytes": 2, "sampling_hz": 50}
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(config))
    clock = Clock()
    return config, path, clock, Reader(clock)


def install_motion_capture(monkeypatch):
    axes = iter([np.asarray([0, -1, 0]), np.asarray([-1, 0, 0]), np.asarray([0, 0, 1])])

    def capture(reader, duration, max_age, clock, sleep):
        count = round(duration * 50) + 1
        times = np.linspace(clock(), clock() + duration, count)
        gyro = np.zeros((count, 3))
        if duration == setup_imu.MOTION_S:
            gyro[:] = 0.35 * next(axes)
        sleep(duration)
        return times, gyro

    monkeypatch.setattr(setup_imu, "capture_gyro", capture)


def test_setup_saves_axis_map_and_preserves_motor_configuration(
    calibration, monkeypatch
):
    config, path, clock, reader = calibration
    install_motion_capture(monkeypatch)
    setup_imu.setup(
        path,
        input_fn=replies(["c", "s"]),
        reader_factory=lambda spi: reader,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    saved = yaml.safe_load(path.read_text())
    assert saved["imu"]["axis_map"] == ["+Z", "-X", "-Y"]
    assert saved["imu"]["axis_map_measurements"] == {
        "body_x": [0.0, 0.0, 1.0],
        "body_y": [-1.0, 0.0, 0.0],
        "body_z": [0.0, -1.0, 0.0],
    }
    assert saved["imu"]["note"] == "keep"
    assert {k: v for k, v in saved.items() if k != "imu"} == {
        k: v for k, v in config.items() if k != "imu"
    }
    assert not path.with_suffix(".yml.bak").exists()
    assert reader.started and reader.closed


def test_quit_discards_measured_axes(calibration, monkeypatch):
    _, path, clock, reader = calibration
    original = path.read_text()
    install_motion_capture(monkeypatch)
    setup_imu.setup(
        path,
        input_fn=replies(["c", "q"]),
        reader_factory=lambda spi: reader,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert path.read_text() == original and reader.closed


def test_save_requires_complete_valid_measurements(calibration, monkeypatch, capsys):
    _, path, clock, reader = calibration
    original = path.read_text()

    def rejected(*args):
        raise ValueError("Motion was too small")

    monkeypatch.setattr(setup_imu, "measure_axes", rejected)
    setup_imu.setup(
        path,
        input_fn=replies(["s", "c", "s", "q"]),
        reader_factory=lambda spi: reader,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert path.read_text() == original and reader.closed
    assert capsys.readouterr().out.count("Calibrate all three axes before saving") == 2


@pytest.mark.parametrize("exception", [KeyboardInterrupt, EOFError, RuntimeError])
def test_failure_or_interruption_closes_reader_without_saving(calibration, exception):
    _, path, clock, reader = calibration
    original = path.read_text()

    def interrupted(prompt):
        raise exception("Interrupted")

    with pytest.raises(exception):
        setup_imu.setup(
            path,
            input_fn=interrupted,
            reader_factory=lambda spi: reader,
            clock=clock,
            sleep_fn=clock.sleep,
        )
    assert path.read_text() == original and reader.closed


def test_invalid_spi_configuration_fails_before_opening_reader(calibration):
    config, path, _, _ = calibration
    config["spi"]["reset_pin"] = config["spi"]["cs_pin"]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="SPI BCM"):
        setup_imu.setup(
            path, reader_factory=lambda spi: pytest.fail("Opened invalid GPIO pins")
        )


def test_capture_counts_stationary_fresh_reports_once():
    clock = Clock()
    times, gyro = setup_imu.capture_gyro(Reader(clock), 1.0, 0.1, clock, clock.sleep)
    assert 49 <= len(times) <= 51
    assert np.all(np.diff(times) > 0)
    np.testing.assert_array_equal(gyro, np.zeros_like(gyro))
    assert (len(times) - 1) / (times[-1] - times[0]) == pytest.approx(50)


@pytest.mark.parametrize("stale_kind", ["gyro", "quaternion"])
def test_capture_rejects_stale_reports_independently(stale_kind):
    clock = Clock()
    reader = Reader(clock)
    read = reader.read

    def stale():
        sample = read()
        return ImuReading(
            sample.quaternion,
            sample.angular_velocity,
            100 if stale_kind == "quaternion" else sample.quaternion_time_s,
            100 if stale_kind == "gyro" else sample.gyro_time_s,
        )

    reader.read = stale
    with pytest.raises(RuntimeError, match="stale"):
        setup_imu.capture_gyro(reader, 1.0, 0.1, clock, clock.sleep)


def test_inference_integrates_actual_timestamps_and_removes_capture_bias():
    times = np.asarray([0, 0.02, 0.1, 0.3, 1.0, 2.0])
    bias = np.asarray([0.01, -0.02, 0.005])
    samples = np.tile(bias + [0, 0, -0.35], (len(times), 1))
    label, axis, angle = setup_imu.infer_axis(times, samples, bias)
    assert label == "-Z" and angle == pytest.approx(0.7)
    np.testing.assert_allclose(axis, [0, 0, -1])


@pytest.mark.parametrize("velocity", [[0.05, 0, 0], [0.25, 0.25, 0]])
def test_inference_rejects_small_and_mixed_axis_motion(velocity):
    times = np.linspace(0, 2, 101)
    with pytest.raises(ValueError):
        setup_imu.infer_axis(times, np.tile(velocity, (len(times), 1)), np.zeros(3))


AXIS_MAPS = []
for permutation in itertools.permutations("XYZ"):
    for signs in itertools.product(("+", "-"), repeat=3):
        mapping = [sign + axis for sign, axis in zip(signs, permutation)]
        matrix = np.asarray(
            [
                (1 if sign == "+" else -1) * np.eye(3)["XYZ".index(axis)]
                for sign, axis in zip(signs, permutation)
            ]
        )
        if np.linalg.det(matrix) > 0:
            AXIS_MAPS.append((mapping, matrix))


@pytest.mark.parametrize("mapping,matrix", AXIS_MAPS)
def test_all_right_handed_maps_rotate_sensor_vectors_correctly(mapping, matrix):
    mount = axis_map_to_quaternion(mapping)
    for sensor_axis in np.eye(3):
        np.testing.assert_allclose(
            rotate_vector_wxyz(mount, sensor_axis), matrix @ sensor_axis, atol=2e-7
        )


@pytest.mark.parametrize(
    "mapping",
    [["+X", "+Y", "-Z"], ["+X", "+X", "+Z"], ["X", "+Y", "+Z"], ["+X"], "XYZ"],
)
def test_invalid_axis_maps_are_rejected(mapping):
    with pytest.raises(ValueError, match="imu.axis_map"):
        axis_map_to_quaternion(mapping)


@pytest.mark.parametrize("mapping", [None, ["+X", "+Y", "+Z"], ["+Z", "-X", "-Y"]])
def test_runtime_uses_physical_mount_with_model_fallback(mapping):
    nominal = [0.5, -0.5, 0.5, -0.5]
    config = {"spi": {"cs_pin": 8, "int_pin": 17, "reset_pin": 27, "wake_pin": 25,
                      "baudrate": 50000, "read_skip_bytes": 2, "sampling_hz": 50},
              "imu": {"sensor": "bno085", "axis_map": mapping}}
    contract = SimpleNamespace(
        actuator_names=(), control_period_s=0.02, sensor_to_torso_quat_wxyz=nominal
    )
    backend = RealWorld(contract, SimpleNamespace(config=config), workers={})
    expected = (
        normalize_quaternion_wxyz(nominal)
        if mapping is None
        else axis_map_to_quaternion(mapping)
    )
    np.testing.assert_allclose(backend.imu.mount, expected)
    backend.imu.close()


def test_measured_mount_preserves_torso_orientation_and_gyro_semantics():
    mount = hardware_imu_mount({"imu": {"axis_map": ["+Z", "-X", "-Y"]}}, [1, 0, 0, 0])
    torso = normalize_quaternion_wxyz([0.8, 0.1, -0.2, 0.3])
    gyro = np.asarray([0.2, -0.3, 0.5])
    reading = canonicalize_sensor_sample(
        sensor_to_world_quat_wxyz=quaternion_multiply_wxyz(torso, mount),
        angular_velocity_sensor_rad_s=rotate_vector_wxyz(
            quaternion_conjugate_wxyz(mount), gyro
        ),
        sensor_to_torso_quat_wxyz=mount,
    )
    np.testing.assert_allclose(reading.torso_to_world_quat_wxyz, torso, atol=2e-7)
    np.testing.assert_allclose(reading.angular_velocity_torso_rad_s, gyro, atol=2e-7)


def test_cli_help_and_import_do_not_load_gpio_or_training():
    subprocess.run(
        [sys.executable, "-m", "wr2.tools.setup_imu", "--help"],
        check=True,
        capture_output=True,
    )
    code = "import sys; import wr2.tools.setup_imu; assert not any(x in sys.modules for x in ('RPi.GPIO', 'spidev', 'jax', 'torch', 'mujoco'))"
    subprocess.run([sys.executable, "-c", code], check=True)
