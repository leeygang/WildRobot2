"""Calibrated ICM-45686 six-axis orientation for WR2's existing policy contract.

Fusion v1.2.11 implements the revised complementary AHRS from Madgwick's thesis
and supports actual sample intervals. NWU + zero-relative yaw matches WR2.
"""

from dataclasses import dataclass
import threading
import time

import numpy as np

from wr2.sensing.icm45686 import (
    GRAVITY,
    GYRO_RANGE_DPS,
    ODR_HZ,
    Icm45686,
    trace_acquisition,
)
from wr2.sensing.imu import ImuReading, normalize_quaternion_wxyz, rotate_vector_wxyz


MAX_SAMPLE_GAP_S = 0.05
# A verified, stationary pre-walk hold may wait one extra 50 Hz period.
MAX_HOLD_GAP_S = MAX_SAMPLE_GAP_S + 0.02
STILL_RATE_RAD_S = 0.05


@dataclass(frozen=True)
class IcmCalibration:
    gyro_bias: np.ndarray
    accel_bias: np.ndarray
    accel_scale: np.ndarray
    calibrated: bool

    @classmethod
    def load(cls, imu):
        values = imu.get("calibration")
        if values is None:
            values = {}
        if not isinstance(values, dict) or values.get("schema_version", 1) != 1:
            raise ValueError("Unsupported ICM-45686 calibration schema")
        arrays = []
        for name, default in (
            ("gyro_bias_rad_s", 0.0),
            ("accel_bias_m_s2", 0.0),
            ("accel_scale", 1.0),
        ):
            value = values.get(name)
            array = (
                np.full(3, default) if value is None else np.asarray(value, dtype=float)
            )
            if array.shape != (3,) or not np.isfinite(array).all():
                raise ValueError(f"Invalid imu.calibration.{name}")
            arrays.append(array)
        if (
            np.linalg.norm(arrays[0]) > 0.2
            or np.any(np.abs(arrays[1]) > 2.0)
            or np.any((arrays[2] < 0.8) | (arrays[2] > 1.2))
        ):
            raise ValueError(
                "ICM calibration bias/scale outside physically plausible limits"
            )
        calibrated = all(
            values.get(name) is not None
            for name in ("gyro_bias_rad_s", "accel_bias_m_s2", "accel_scale")
        )
        return cls(*arrays, calibrated)

    def correct(self, raw):
        return (
            raw.acceleration - self.accel_bias
        ) * self.accel_scale, raw.angular_velocity - self.gyro_bias


class IcmEstimator:
    def __init__(self, mount, calibration):
        import imufusion

        self.mount = normalize_quaternion_wxyz(mount)
        self.calibration = calibration
        self.ahrs = imufusion.Ahrs()
        self.ahrs.settings = imufusion.Settings(
            imufusion.CONVENTION_NWU, 0.5, GYRO_RANGE_DPS, 10, 10, 5 * ODR_HZ
        )
        self.offset = imufusion.Offset(ODR_HZ)
        self.last_time = None
        self.ready = False
        self.diagnostics = {}
        self.sample_count = 0
        self.hold_gap = None
        self.max_gap = 0.0

    def gap_limit(self, stationary_hold):
        if stationary_hold and self.ready and self.hold_gap is None:
            return MAX_HOLD_GAP_S
        return MAX_SAMPLE_GAP_S

    def update(self, raw, *, stationary_hold=False):
        stamp = raw.received_s
        if not np.isfinite(stamp):
            raise ValueError("ICM sample timestamp is not finite")
        if self.last_time is not None and stamp == self.last_time:
            return None  # A cached report cannot advance estimator freshness.
        dt = 0.0 if self.last_time is None else stamp - self.last_time
        if dt < 0 or dt > self.gap_limit(stationary_hold):
            raise RuntimeError(f"ICM acquisition gap/non-monotonic time: {dt:.6f}s")
        self.last_time = stamp
        self.sample_count += 1
        self.max_gap = max(self.max_gap, dt)
        accel, gyro = self.calibration.correct(raw)
        if (
            accel.shape != (3,)
            or gyro.shape != (3,)
            or not np.isfinite(accel).all()
            or not np.isfinite(gyro).all()
        ):
            raise ValueError("ICM calibrated sample is invalid")
        norm_g = float(np.linalg.norm(accel) / GRAVITY)
        if dt > MAX_SAMPLE_GAP_S:
            if not 0.8 <= norm_g <= 1.2 or np.linalg.norm(gyro) > STILL_RATE_RAD_S:
                raise RuntimeError("Motion during ICM stationary hold recovery")
            self.hold_gap = dict(
                gap_s=dt, sample_s=stamp, sample_count=self.sample_count
            )
        # Startup requires usable gravity; valid free-fall/dynamic acceleration
        # after initialization is handled by the published rejection algorithm.
        if self.ahrs.flags.initialising and not 0.8 <= norm_g <= 1.2:
            self.ahrs.reset()
            self.ready = False
            return None
        corrected_sensor_deg_s = self.offset.update(np.rad2deg(gyro))
        gyro_torso_deg_s = rotate_vector_wxyz(self.mount, corrected_sensor_deg_s)
        accel_torso_g = rotate_vector_wxyz(self.mount, accel / GRAVITY)
        self.ahrs.update_no_magnetometer(gyro_torso_deg_s, accel_torso_g, dt)
        flags = self.ahrs.flags
        self.ready = not flags.initialising and not flags.angular_rate_recovery
        self.diagnostics = dict(
            sensor="icm45686",
            calibrated=self.calibration.calibrated,
            sample_count=self.sample_count,
            max_sample_gap_s=self.max_gap,
            sample_interval_s=dt,
            acceleration_norm_g=norm_g,
            initialising=flags.initialising,
            angular_rate_recovery=flags.angular_rate_recovery,
            acceleration_recovery=flags.acceleration_recovery,
            accelerometer_ignored=self.ahrs.internal_states.accelerometer_ignored,
            acceleration_error_deg=self.ahrs.internal_states.acceleration_error,
            residual_gyro_bias_rad_s=(
                gyro - np.deg2rad(corrected_sensor_deg_s)
            ).tolist(),
        )
        if self.hold_gap is not None:
            self.diagnostics["hold_gap"] = self.hold_gap
        if not self.ready:
            return None
        quat = normalize_quaternion_wxyz(self.ahrs.quaternion.wxyz)
        return ImuReading(
            quat, np.deg2rad(gyro_torso_deg_s).astype(np.float32), stamp, stamp
        )


class Icm45686Worker:
    def __init__(self, sensor, mount, calibration):
        self.sensor, self.mount, self.calibration = sensor, mount, calibration
        self.timing_events = None
        self.stationary_hold = False
        self.last_poll = None
        self.latest = None
        self.error = None
        self.diagnostics = {}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name="icm45686", daemon=True)

    def start(self):
        self.thread.start()

    def run(self):
        try:
            estimator = IcmEstimator(self.mount, self.calibration)
            self.sensor.open()
            tracing = self.timing_events is not None
            polls_without_data = 0
            with trace_acquisition(
                self.sensor,
                time.monotonic,
                self.timing_events.append if tracing else None,
                tracing,
            ) as sample:
                while not self.stop_event.is_set():
                    raw = sample()
                    if tracing:
                        polls_without_data = (
                            polls_without_data + 1 if raw is None else 0
                        )
                        self.last_poll = (time.monotonic(), polls_without_data)
                    if raw is None:
                        limit = estimator.gap_limit(self.stationary_hold)
                        if (
                            estimator.last_time is not None
                            and time.monotonic() - estimator.last_time > limit
                        ):
                            raise RuntimeError(
                                f"ICM data-ready stream stalled beyond {limit * 1000:g}ms"
                            )
                    else:
                        reading = estimator.update(
                            raw, stationary_hold=self.stationary_hold
                        )
                        with self.lock:
                            if reading is not None or not estimator.ready:
                                self.latest = reading
                            self.diagnostics = dict(estimator.diagnostics)
                    self.stop_event.wait(0.0005)
        except Exception as error:
            self.error = str(error)
        finally:
            try:
                self.sensor.close()
            except Exception as error:
                cleanup_error = "cleanup failed: " + str(error)
                self.error = (
                    self.error + "; " + cleanup_error if self.error else cleanup_error
                )

    def read(self, *, with_diagnostics=False):
        if self.error:
            raise RuntimeError("ICM-45686 worker failed: " + self.error)
        with self.lock:
            if with_diagnostics:
                return self.latest, self.diagnostics
            return self.latest

    def close(self):
        self.stop_event.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=4)
            if self.thread.is_alive():
                raise RuntimeError("ICM-45686 worker did not stop")


def sensor_kind(config):
    imu = config.get("imu", {})
    if not isinstance(imu, dict):
        raise ValueError("imu must be a mapping")
    kind = imu.get("sensor", "icm45686" if "bus" in config.get("spi", {}) else "bno085")
    if kind not in ("icm45686", "bno085"):
        raise ValueError("imu.sensor must be icm45686 or legacy bno085")
    return kind


def validate_imu_config(config):
    if sensor_kind(config) == "icm45686":
        from wr2.sensing.icm45686 import validate_config

        validate_config(config["spi"])
        IcmCalibration.load(config.get("imu", {}))
    else:
        from wr2.sensing.bno085 import validate_spi_config

        validate_spi_config(config["spi"])


def make_imu_worker(config, mount):
    validate_imu_config(config)
    if sensor_kind(config) == "icm45686":
        return Icm45686Worker(
            Icm45686(config["spi"]), mount, IcmCalibration.load(config.get("imu", {}))
        )
    from wr2.sensing.bno085 import Bno085Worker, SpiSensor

    return Bno085Worker(SpiSensor(config["spi"]), mount)
