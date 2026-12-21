"""Measure ICM-45686 calibration and verify the production IMU worker on the Pi.

References: PX4's stationary gyro/six-position accelerometer calibration and
x-io Fusion's bias/scale model. No servo device is opened by this tool.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import signal
import time

import numpy as np
import yaml

from wr2.sensing.icm45686 import DEFAULT_SPI, GRAVITY, ODR_HZ, Icm45686
from wr2.sensing.icm45686_imu import (
    MAX_SAMPLE_GAP_S,
    IcmCalibration,
    make_imu_worker,
    sensor_kind,
    validate_imu_config,
)
from wr2.sensing.imu import hardware_imu_mount
from wr2.tools.servo_setup import DEFAULT_CONFIG, save_config
from wr2.tools.setup_imu import infer_axis, MOTIONS


POSES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def capture(sensor, seconds, clock=time.monotonic, sleep=time.sleep):
    """Capture uncalibrated SI rows: receipt_s, accel XYZ, gyro XYZ, temp_C."""
    # Time, accel XYZ, gyro XYZ, temperature; no growing Python object history.
    rows = np.empty((int(np.ceil(2 * ODR_HZ * seconds)) + 1, 8))
    rows.fill(0)
    start, count = clock(), 0
    while clock() - start < seconds:
        reading = sensor.sample()
        if reading is not None:
            if (
                count
                and not 0 < reading.received_s - rows[count - 1, 0] <= MAX_SAMPLE_GAP_S
            ):
                raise RuntimeError(
                    "Calibration data-ready gap exceeds 50ms or time did not advance"
                )
            if count == len(rows):
                raise RuntimeError("Calibration exceeded bounded capture capacity")
            rows[count] = (
                reading.received_s,
                *reading.acceleration,
                *reading.angular_velocity,
                reading.temperature_c,
            )
            count += 1
        sleep(0.0005)
    if count < 160 * seconds:
        raise RuntimeError("Calibration requires at least 160 fresh samples/s")
    if clock() - rows[count - 1, 0] > MAX_SAMPLE_GAP_S:
        raise RuntimeError("Calibration stream stalled at the end of capture")
    return rows[:count]


def stationary(rows):
    accel, gyro = rows[:, 1:4], rows[:, 4:7]
    if not np.isfinite(accel).all() or not np.isfinite(gyro).all():
        raise ValueError("Non-finite calibration sample")
    if np.max(accel.std(axis=0)) > 0.02 * GRAVITY or np.max(gyro.std(axis=0)) > 0.02:
        raise ValueError("Sensor moved during stationary calibration")
    if (
        not 0.8 < np.linalg.norm(accel.mean(axis=0)) / GRAVITY < 1.2
        or np.linalg.norm(gyro.mean(axis=0)) > 0.1
    ):
        raise ValueError("Stationary gravity/gyro outside calibration limits")
    return accel.mean(axis=0), gyro.mean(axis=0)


def fit_accelerometer(means):
    """a_corrected = (a_raw - bias) * scale, using opposite gravity poses."""
    values = np.asarray([means[p] for p in POSES], dtype=float)
    if values.shape != (6, 3) or not np.isfinite(values).all():
        raise ValueError("Need six finite three-vector pose means")
    positive = np.asarray([values[2 * i, i] for i in range(3)])
    negative = np.asarray([values[2 * i + 1, i] for i in range(3)])
    span = positive - negative
    if np.any(span < 1.6 * GRAVITY):
        raise ValueError(
            "Wrong accelerometer pose or polarity; each selected positive axis must point UP"
        )
    bias, scale = (positive + negative) / 2, 2 * GRAVITY / span
    IcmCalibration.load(
        {
            "calibration": {
                "accel_bias_m_s2": bias.tolist(),
                "accel_scale": scale.tolist(),
            }
        }
    )
    target = np.repeat(np.eye(3), 2, axis=0) * np.tile([1, -1], 3)[:, None] * GRAVITY
    residual = np.linalg.norm((values - bias) * scale - target, axis=1)
    if np.max(residual) > 0.05 * GRAVITY:
        raise ValueError(
            "Six-pose residual exceeds 0.05g; align the marked sensor axes vertically and repeat"
        )
    return bias.tolist(), scale.tolist(), (residual / GRAVITY).tolist()


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Unsupported hardware configuration schema")
    return config


def initialize(path):
    """Migrate only IMU transport/calibration, preserving all servo settings."""
    config = load_config(path)
    imu = config.setdefault("imu", {})
    imu.update(
        sensor="icm45686",
        axis_map=None,
        calibration={
            "schema_version": 1,
            "gyro_bias_rad_s": None,
            "accel_bias_m_s2": None,
            "accel_scale": None,
        },
    )
    imu.pop("axis_map_measurements", None)
    config["spi"] = dict(DEFAULT_SPI)
    timing = config.setdefault("timing", {})
    timing["qualified"] = False
    timing["max_imu_age_s"] = MAX_SAMPLE_GAP_S
    save_config(path, config)


def plan(path):
    """Inspect configuration and explain the procedure without opening hardware."""
    config = load_config(path)
    validate_imu_config(config)
    imu = config.get("imu", {})
    if imu.get("axis_map") is not None:
        hardware_imu_mount(config, [1, 0, 0, 0])
    values = imu.get("calibration") or {}
    return dict(
        read_only=True,
        config=str(Path(path).resolve()),
        sensor=sensor_kind(config),
        spi=config["spi"],
        migration_required=sensor_kind(config) != "icm45686",
        saved_parameters={
            key: values.get(key)
            for key in ("gyro_bias_rad_s", "accel_bias_m_s2", "accel_scale")
        },
        saved_axis_map=imu.get("axis_map"),
        procedure=[
            dict(
                command="gyro",
                measure="Sensor-frame zero-rate bias, rad/s",
                how="Keep the supported torso still at operating temperature; 10s settling + 10s capture.",
            ),
            dict(
                command="accel",
                measure="Sensor-frame bias in m/s^2 and dimensionless per-axis scale",
                how="Rotate the whole supported torso so printed +X, -X, +Y, -Y, +Z, -Z point UP; settle 1s and capture 3s each.",
            ),
            dict(
                command="axes",
                measure="Right-handed sensor-to-torso signed axis map",
                how="Torso +X forward/+Y left/+Z up: yaw LEFT, pitch DOWN, roll RIGHT by 30-45 degrees; 1s baseline + 2s motion each.",
            ),
            dict(
                command="verify",
                measure="Fused orientation stability and freshness",
                how="Return to supported upright, hold still for initialization, then test the actual 200Hz worker with a 50Hz consumer for 60s.",
            ),
        ],
        assumptions="The axis-map solver requires sensor axes parallel to torso axes up to a signed permutation; these commands never open servo devices.",
        validation="Use independent known-angle tilt/yaw turns after calibration; static poses do not measure gyro scale or absolute heading.",
    )


def calibrate(path, operation, factory=Icm45686, input_fn=input, sleep=time.sleep):
    config = load_config(path)
    if config.get("imu", {}).get("sensor") != "icm45686":
        raise ValueError(
            "Run calibrate_icm45686 init once to migrate the existing BNO configuration"
        )
    validate_imu_config(config)
    imu = config["imu"]
    sensor = factory(config["spi"])
    measured = {}
    try:
        sensor.open()
        if operation == "gyro":
            print(
                "Hold the sensor STILL; warming up for 10s, then capturing 10s.",
                flush=True,
            )
            sleep(10)
            rows = capture(sensor, 10)
            _, bias = stationary(rows)
            measured = {
                "gyro_bias_rad_s": bias.tolist(),
                "gyro_temperature_c": float(rows[:, 7].mean()),
                "gyro_sample_count": len(rows),
                "gyro_std_rad_s": rows[:, 4:7].std(axis=0).tolist(),
                "gyro_capture_rate_hz": float(
                    (len(rows) - 1) / (rows[-1, 0] - rows[0, 0])
                ),
                "gyro_max_inter_report_gap_s": float(np.diff(rows[:, 0]).max()),
            }
        elif operation == "accel":
            means = {}
            for pose in POSES:
                while True:
                    answer = input_fn(
                        f"Printed sensor {pose} UP: support the torso, hold still, Enter to capture (q quits): "
                    )
                    if answer.strip().lower() == "q":
                        raise KeyboardInterrupt
                    sleep(1)
                    mean, _ = stationary(capture(sensor, 3))
                    index = int(np.argmax(np.abs(mean)))
                    observed = ("+" if mean[index] > 0 else "-") + "XYZ"[index]
                    print(
                        f"Measured raw accel XYZ={mean.tolist()} m/s^2; dominant gravity axis={observed}",
                        flush=True,
                    )
                    if observed == pose:
                        means[pose] = mean.tolist()
                        break
                    print(
                        f"Wrong pose: expected {pose}. Reorient and repeat this pose.",
                        flush=True,
                    )
            bias, scale, residual = fit_accelerometer(means)
            measured = {
                "accel_bias_m_s2": bias,
                "accel_scale": scale,
                "accel_pose_means_m_s2": means,
                "accel_pose_residual_g": residual,
            }
        elif operation == "axes":
            labels, measurements = {}, {}
            for body_axis, motion in MOTIONS:
                input_fn(
                    f"Supported robot: prepare {motion}, return to start and hold still. Press Enter: "
                )
                baseline = capture(sensor, 1)
                _, bias = stationary(baseline)
                print(
                    f"START: {motion} 30–45 degrees once, then HOLD for the rest of 2s.",
                    flush=True,
                )
                rows = capture(sensor, 2)
                times = rows[:, 0]
                # Subtract a fresh stationary bias for directed-axis identification.
                label, axis, angle = infer_axis(times, rows[:, 4:7], bias)
                print(
                    f"STOP: {body_axis} = {label}, rotation {np.rad2deg(angle):.1f} degrees",
                    flush=True,
                )
                labels[body_axis], measurements[body_axis] = label, axis.tolist()
            from wr2.sensing.imu import axis_map_to_quaternion

            mapping = [labels[k] for k in ("body_x", "body_y", "body_z")]
            axis_map_to_quaternion(mapping)
            imu.update(axis_map=mapping, axis_map_measurements=measurements)
    finally:
        sensor.close()
    if operation != "axes":
        values = imu.setdefault("calibration", {"schema_version": 1})
        values.update(
            measured, measured_at=datetime.now().isoformat(timespec="seconds")
        )
        IcmCalibration.load(imu)
    config.setdefault("timing", {})["qualified"] = False
    save_config(path, config)
    print(json.dumps(imu, indent=2))


def verify(path, duration=60.0, output=None):
    """Stationary 50Hz consumer check of the production 200Hz worker, no motors."""
    config = load_config(path)
    validate_imu_config(config)
    if config.get("imu", {}).get("sensor") != "icm45686":
        raise ValueError("Configure imu.sensor: icm45686 first")
    output = Path(
        output or f"results/imu/icm45686_runtime_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output.mkdir(parents=True, exist_ok=False)
    worker = make_imu_worker(config, hardware_imu_mount(config, [1, 0, 0, 0]))
    rows, errors, rate = [], [], None
    print(
        "Hold the mounted robot STILL. Waiting for Fusion's 3-second initialization...",
        flush=True,
    )
    try:
        worker.start()
        deadline = time.monotonic() + 5
        while worker.read() is None:
            if time.monotonic() > deadline:
                raise RuntimeError("No initialized orientation within 5 seconds")
            time.sleep(0.01)
        begin = time.monotonic()
        initial_count = worker.diagnostics["sample_count"]
        last = None
        tick = begin
        while time.monotonic() - begin < duration:
            reading, now = worker.read(), time.monotonic()
            if reading is None:
                raise RuntimeError("Production IMU reading is missing")
            ages = now - np.asarray([reading.quaternion_time_s, reading.gyro_time_s])
            if (
                not np.isfinite(ages).all()
                or np.any(ages < 0)
                or np.any(ages > MAX_SAMPLE_GAP_S)
            ):
                raise RuntimeError(
                    "Production IMU reading missing or stale beyond 50ms"
                )
            quaternion = np.asarray(reading.quaternion)
            gyro = np.asarray(reading.angular_velocity)
            if (
                quaternion.shape != (4,)
                or not np.isfinite(quaternion).all()
                or not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-3, rtol=0)
            ):
                raise RuntimeError(
                    "Production IMU quaternion is invalid or not normalized"
                )
            if gyro.shape != (3,) or not np.isfinite(gyro).all():
                raise RuntimeError("Production IMU gyro is invalid")
            if last is not None and reading.gyro_time_s <= last:
                raise RuntimeError("50Hz consumer did not receive a fresh IMU report")
            last = reading.gyro_time_s
            rows.append(
                dict(
                    host_s=now,
                    sample_s=last,
                    quaternion_wxyz=quaternion.tolist(),
                    gyro_torso_rad_s=gyro.tolist(),
                    diagnostics=dict(worker.diagnostics),
                )
            )
            tick += 0.02
            time.sleep(max(0, tick - time.monotonic()))
        rate = (worker.diagnostics["sample_count"] - initial_count) / (
            time.monotonic() - begin
        )
        if not 160 <= rate <= 240:
            errors.append("Production acquisition rate outside 160–240Hz")
    except Exception as error:
        errors.append(str(error))
    finally:
        try:
            worker.close()
        except Exception as error:
            errors.append("Cleanup failed: " + str(error))
    from wr2.policies.walk import torso_euler

    measured = {}
    if not rows:
        errors.append("No initialized IMU observations were captured")
    else:
        euler = np.unwrap(
            np.asarray([torso_euler(r["quaternion_wxyz"]) for r in rows]), axis=0
        )
        gravity = np.asarray(
            [r["diagnostics"].get("acceleration_norm_g", np.nan) for r in rows]
        )
        if not np.isfinite(gravity).all():
            errors.append("Missing finite corrected acceleration norm")
        elif abs(gravity.mean() - 1.0) > 0.02 or gravity.std() > 0.02:
            errors.append("Corrected stationary gravity exceeds 0.02g mean error / STD")
        measured = dict(
            count=len(rows),
            euler_std_rad=euler.std(axis=0).tolist(),
            yaw_drift_rad=float(euler[-1, 2] - euler[0, 2]),
            max_sample_gap_s=worker.diagnostics.get("max_sample_gap_s"),
            acquisition_rate_hz=rate,
            gyro_mean_rad_s=np.mean(
                [r["gyro_torso_rad_s"] for r in rows], axis=0
            ).tolist(),
            corrected_gravity_norm_mean_g=float(gravity.mean())
            if np.isfinite(gravity).all()
            else None,
            corrected_gravity_norm_std_g=float(gravity.std())
            if np.isfinite(gravity).all()
            else None,
        )
        if len(rows) < 0.9 * 50 * duration:
            errors.append("Too few 50Hz observations")
        if np.max(euler.std(axis=0)) > 0.03 or abs(measured["yaw_drift_rad"]) > 0.05:
            errors.append(
                "Stationary attitude stability/drift exceeds 0.03rad STD / 0.05rad yaw change"
            )
        if np.linalg.norm(measured["gyro_mean_rad_s"]) > 0.02:
            errors.append("Stationary corrected gyro exceeds 0.02rad/s")
    if (
        not IcmCalibration.load(config["imu"]).calibrated
        or config["imu"].get("axis_map") is None
    ):
        errors.append("Gyro, accelerometer and mounted robot axes must all be measured")
    result = dict(
        passed=not errors,
        duration_s=duration,
        errors=errors,
        metrics=measured,
        imu=config["imu"],
        spi=config["spi"],
        scope="Stationary production IMU worker only; does not qualify motor timing or walking",
        output=str(output),
    )
    # Both artifacts are serialized only after the worker releases the sensor.
    (output / "samples.json").write_text(json.dumps(rows))
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation", choices=("plan", "init", "gyro", "accel", "axes", "verify")
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        if args.operation == "plan":
            print(json.dumps(plan(args.config), indent=2))
        elif args.operation == "init":
            initialize(args.config)
        elif args.operation == "verify":
            if not verify(args.config, args.duration, args.output)["passed"]:
                raise SystemExit(1)
        else:
            calibrate(args.config, args.operation)
    except (KeyboardInterrupt, EOFError):
        parser.exit(130, "ICM-45686 calibration interrupted\n")
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"ICM-45686: {error}\n")


if __name__ == "__main__":
    main()
