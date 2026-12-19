"""Calibrate robot axes using WildRobot's directed gyro captures.

References: WildRobot runtime/scripts/calibrate.py::_measure_axis_once and
_solve_axis_map_from_measurements; ToddlerBot toddlerbot/sensing/IMU.py.
"""

import argparse
from pathlib import Path
import signal
import time

import numpy as np
import yaml

from wr2.sensing.bno085 import Bno085Worker, SpiSensor, validate_spi_config
from wr2.sensing.imu import axis_map_to_quaternion
from wr2.tools.servo_setup import DEFAULT_CONFIG, save_config


BASELINE_S = 1.0
MOTION_S = 2.0
MIN_ANGLE_RAD = 0.5
MIN_ALIGNMENT = 0.85
MOTIONS = (
    ("body_z", "yaw LEFT (counter-clockwise viewed from above)"),
    ("body_y", "pitch DOWN (nose down)"),
    ("body_x", "roll RIGHT (right side down)"),
)


def open_imu(spi):
    return Bno085Worker(SpiSensor(spi), [1, 0, 0, 0])


def capture_gyro(reader, duration_s, max_age_s, clock, sleep_fn):
    """Collect unique gyro reports and their actual receive timestamps."""
    start = clock()
    times, samples = [], []
    while clock() - start < duration_s:
        reading = reader.read()
        now = clock()
        if reading is None:
            raise RuntimeError("BNO085 has no valid orientation/gyro sample")
        ages = now - np.asarray([reading.quaternion_time_s, reading.gyro_time_s])
        if not np.isfinite(ages).all() or np.any(ages < 0) or np.any(ages > max_age_s):
            raise RuntimeError(
                f"BNO085 reports are stale: quaternion/gyro ages={ages.tolist()}"
            )
        gyro = np.asarray(reading.angular_velocity, dtype=np.float64)
        if gyro.shape != (3,) or not np.isfinite(gyro).all():
            raise RuntimeError("BNO085 returned invalid gyro values")
        timestamp = reading.gyro_time_s
        if times and timestamp < times[-1]:
            raise RuntimeError("BNO085 gyro timestamps moved backwards")
        if not times or timestamp > times[-1]:
            times.append(timestamp)
            samples.append(gyro.copy())
        sleep_fn(0.01)
    if len(times) < 3:
        raise ValueError("Too few fresh gyro reports for calibration")
    return np.asarray(times), np.asarray(samples)


def infer_axis(times, samples, bias):
    """Integrate a one-way rotation, retaining WildRobot's axis thresholds."""
    times, samples = np.asarray(times), np.asarray(samples)
    dt = np.diff(times)
    if samples.shape != (len(times), 3) or len(times) < 3 or np.any(dt <= 0):
        raise ValueError(
            "Axis capture needs increasing timestamps and three-vector samples"
        )
    velocity = samples - np.asarray(bias)
    rotation = np.sum((velocity[:-1] + velocity[1:]) * 0.5 * dt[:, None], axis=0)
    angle = float(np.linalg.norm(rotation))
    if not np.isfinite(angle) or angle < MIN_ANGLE_RAD:
        raise ValueError(
            "Motion was too small; rotate 30–45 degrees once and hold until STOP"
        )
    axis = rotation / angle
    index = int(np.argmax(np.abs(axis)))
    if abs(axis[index]) < MIN_ALIGNMENT:
        raise ValueError(
            "Motion did not clearly follow one sensor axis; repeat around one robot axis"
        )
    label = ("+" if axis[index] > 0 else "-") + "XYZ"[index]
    return label, axis, angle


def measure_axes(reader, max_age_s, clock, sleep_fn):
    labels, measurements = {}, {}
    for body_axis, instruction in MOTIONS:
        print(
            f"\n{body_axis}: {instruction}; rotate 30–45 degrees once, then HOLD.",
            flush=True,
        )
        print(f"HOLD STILL: baseline capture for {BASELINE_S:.0f} second.", flush=True)
        _, baseline = capture_gyro(reader, BASELINE_S, max_age_s, clock, sleep_fn)
        if np.sqrt(np.mean(np.sum(baseline * baseline, axis=1))) > 0.1:
            raise ValueError("Baseline was moving; hold the torso still before START")
        bias = np.mean(baseline, axis=0)
        print(
            f"START: {instruction} for {MOTION_S:.0f} seconds; do not return yet.",
            flush=True,
        )
        times, motion = capture_gyro(reader, MOTION_S, max_age_s, clock, sleep_fn)
        print("STOP. Hold this pose.", flush=True)
        label, axis, angle = infer_axis(times, motion, bias)
        labels[body_axis], measurements[body_axis] = label, axis.tolist()
        rate = (len(times) - 1) / (times[-1] - times[0])
        print(
            f"{body_axis} => sensor {label}; angle={np.rad2deg(angle):.1f} degrees; "
            f"fresh gyro rate={rate:.1f} Hz; axis={axis.tolist()}",
            flush=True,
        )
        if body_axis != "body_x":
            print(
                "Return to the starting pose now; next capture begins in 2 seconds.",
                flush=True,
            )
            sleep_fn(2.0)
    axis_map = [labels[name] for name in ("body_x", "body_y", "body_z")]
    axis_map_to_quaternion(axis_map)  # Reject repeated axes and left-handed maps.
    return axis_map, measurements


def setup(
    config_path,
    *,
    input_fn=input,
    reader_factory=open_imu,
    clock=time.monotonic,
    sleep_fn=time.sleep,
):
    path = Path(config_path)
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Unsupported hardware configuration schema")
    from wr2.sensing.icm45686_imu import sensor_kind

    if sensor_kind(config) == "icm45686":
        from wr2.tools.calibrate_icm45686 import calibrate

        return calibrate(path, "axes", input_fn=input_fn, sleep=sleep_fn)
    validate_spi_config(config["spi"])
    imu = config.get("imu", {})
    if not isinstance(imu, dict):
        raise ValueError("imu must be a mapping")
    saved_map = imu.get("axis_map")
    if saved_map is not None:
        axis_map_to_quaternion(saved_map)
    max_age = float(config.get("timing", {}).get("max_imu_age_s", 0.1))
    if not np.isfinite(max_age) or max_age <= 0:
        raise ValueError("max_imu_age_s must be positive")
    print(
        f"BNO085 SPI: {config['spi']}; saved axis map: {saved_map or 'model default'}"
    )
    print(
        "Robot axes: +X forward, +Y left, +Z up. Manually rotate the supported torso."
    )
    print(
        "Sequence: yaw LEFT, pitch DOWN, roll RIGHT; rotate 30–45 degrees once per step."
    )
    print("Waiting for fresh BNO085 orientation and gyro reports...", flush=True)
    reader = reader_factory(config["spi"])
    try:
        reader.start()
        deadline = clock() + 10.0
        while clock() < deadline:
            reading = reader.read()
            if reading is not None:
                ages = clock() - np.asarray(
                    [reading.quaternion_time_s, reading.gyro_time_s]
                )
                if np.isfinite(ages).all() and np.all((ages >= 0) & (ages <= max_age)):
                    break
            sleep_fn(0.01)
        else:
            raise RuntimeError(
                "BNO085 did not provide fresh orientation and gyro reports within 10 seconds"
            )
        pending = None
        while True:
            command = (
                input_fn("c: Calibrate robot axes, s: Save measured axes, q: Quit: ")
                .strip()
                .lower()
            )
            if command == "q":
                return
            if command == "c":
                pending = None
                try:
                    pending = measure_axes(reader, max_age, clock, sleep_fn)
                except ValueError as exc:
                    print(f"Calibration rejected: {exc}. Choose c to repeat.")
                    continue
                print(f"Measured axis_map [body X/Y/Z]: {pending[0]}")
                print(
                    f"Sensor-to-torso quaternion wxyz: {axis_map_to_quaternion(pending[0]).tolist()}"
                )
            elif command == "s":
                if pending is None:
                    print("Calibrate all three axes before saving.")
                    continue
                imu = config.setdefault("imu", {})
                imu["axis_map"], imu["axis_map_measurements"] = pending
                save_config(path, config)
                print(f"Saved BNO085 robot-axis calibration to {path}.")
                return
            else:
                print("Choose c, s or q.")
    finally:
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        setup(args.config)
    except (KeyboardInterrupt, EOFError):
        print("IMU setup cancelled")
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
