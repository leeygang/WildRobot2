"""ICM-45686 SPI register acquisition for Raspberry Pi bring-up.

Register semantics follow TDK inv_imu_driver.c / inv_imu_defs.h and PX4's
ICM45686 driver. This device provides raw acceleration/gyro, not a quaternion.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import gc
import os
import struct
import tempfile
import time

import numpy as np


WHO_AM_I = 0x72
DEVICE_ID = 0xE9
PWR_MGMT0 = 0x10
INT1_CONFIG0 = 0x16
INT1_CONFIG2 = 0x18
INT1_STATUS0 = 0x19
ACCEL_CONFIG0 = 0x1B
GYRO_CONFIG0 = 0x1C
INTF_CONFIG1_OVRD = 0x2D
DRIVE_CONFIG0 = 0x32
REG_MISC2 = 0x7F
DRDY = 0x04
ODR_HZ = 200
ACCEL_RANGE_G = 8
GYRO_RANGE_DPS = 2000
GRAVITY = 9.80665
DEFAULT_SPI = dict(bus=0, device=0, mode=3, baudrate=1_000_000, int_pin=17)


def validate_config(config):
    if (
        set(config) != set(DEFAULT_SPI)
        or config["bus"] != 0
        or config["device"] != 0
        or type(config["bus"]) is not int
        or type(config["device"]) is not int
        or type(config["mode"]) is not int
        or config["mode"] not in (0, 3)
        or type(config["baudrate"]) is not int
        or not 50_000 <= config["baudrate"] <= 24_000_000
        or config["int_pin"] is not None
        and (type(config["int_pin"]) is not int or config["int_pin"] != 17)
    ):
        raise ValueError("Use SPI0/CE0, mode 0/3, 50k–24MHz, and optional INT1 GPIO17")


@dataclass(frozen=True)
class RawImuReading:
    acceleration: np.ndarray
    angular_velocity: np.ndarray
    temperature_c: float
    received_s: float
    raw: bytes
    status: int
    irq_high: bool | None


class Icm45686:
    def __init__(self, config):
        validate_config(config)
        self.config = dict(config)
        self.spi = self.gpio = self.device_lock = None
        self.initialized = self.irq_owned = False
        self.endianness = "little"
        self.identity_reads = []
        self.registers = {}

    def open(self):
        # Share the installed BNO085 device lock: both boards use SPI0/CE0.
        handle = open(f"{tempfile.gettempdir()}/wr2-bno085-spi0-0.lock", "a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise RuntimeError("SPI0 CE0 is already in use") from None
        handle.seek(0)
        handle.truncate()
        handle.write(f"ICM45686 pid={os.getpid()}")
        handle.flush()
        self.device_lock = handle
        import spidev

        self.spi = spidev.SpiDev()
        self.spi.open(0, 0)
        self.spi.max_speed_hz = self.config["baudrate"]
        self.spi.mode = self.config["mode"]
        self.spi.no_cs = False  # Let the kernel hold CE0 for each complete transfer.
        time.sleep(0.1)
        self.identity_reads = [self.read(WHO_AM_I)[0] for _ in range(8)]
        if any(value != DEVICE_ID for value in self.identity_reads):
            raise RuntimeError(
                f"ICM-45686 WHO_AM_I expected 0xe9, got {self.identity_reads}; check power/CS/MISO/SCLK"
            )
        self.initialized = True
        interface = self.read(INTF_CONFIG1_OVRD)[0]
        drive = (
            self.read(DRIVE_CONFIG0)[0] & ~0x0E
        ) | 0x04  # 10ns SPI slew, TDK/Zephyr.
        self.write(DRIVE_CONFIG0, drive)
        self.write(REG_MISC2, 0x02)
        time.sleep(0.002)
        self.write(DRIVE_CONFIG0, drive)
        self.write(INTF_CONFIG1_OVRD, interface)
        reset_status = self.read(INT1_STATUS0)[0]
        if not reset_status & 0x80 or self.read(REG_MISC2)[0] & 0x02:
            raise RuntimeError(
                f"ICM-45686 software reset not acknowledged: status={reset_status:#x}"
            )
        self.identity_reads.append(self.read(WHO_AM_I)[0])
        if self.identity_reads[-1] != DEVICE_ID:
            raise RuntimeError("ICM-45686 identity changed after reset")
        # TDK uses indirect SREG_CTRL[1] to determine UI register data endianness.
        time.sleep(0.000004)
        self.write(0x7C, bytes([0xA2, 0x67]))
        time.sleep(0.000004)
        control = self.read(0x7E)[0]
        self.endianness = "big" if control & 0x02 else "little"
        if self.config["int_pin"] is not None:
            import RPi.GPIO as GPIO

            self.gpio = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(17, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
            self.irq_owned = True
        self.configure(ACCEL_CONFIG0, 0x28, 0x7F)  # ±8g, 200Hz (ODR code 8).
        self.configure(GYRO_CONFIG0, 0x18, 0xFF)  # ±2000dps, 200Hz.
        self.configure(INT1_CONFIG2, 0x03, 0x07)  # Active-high, latched, push-pull.
        self.configure(INT1_CONFIG0, DRDY, 0xFF)
        self.power(True)
        time.sleep(0.1)  # Sensor startup is outside measured capture intervals.
        self.read(INT1_STATUS0)

    def read(self, register, count=1):
        raw = bytes(self.spi.xfer2([register | 0x80] + [0] * count))
        if len(raw) != count + 1:
            raise RuntimeError("Truncated ICM-45686 SPI read")
        return raw[1:]

    def write(self, register, value):
        payload = bytes([value]) if isinstance(value, int) else bytes(value)
        self.spi.xfer2([register & 0x7F, *payload])

    def configure(self, register, value, mask):
        self.write(register, value)
        received = self.read(register)[0]
        self.registers[f"0x{register:02x}"] = received
        if received & mask != value & mask:
            raise RuntimeError(
                f"ICM-45686 register {register:#x}: wrote {value:#x}, read {received:#x}; check MOSI/configuration"
            )

    def power(self, enabled):
        self.configure(PWR_MGMT0, 0x0F if enabled else 0x00, 0x0F)

    def irq(self):
        return None if self.gpio is None else self.gpio.input(17) == self.gpio.HIGH

    def sample(self):
        irq = self.irq()
        status = self.read(INT1_STATUS0)[0]
        if not status & DRDY:
            return None
        raw = self.read(0x00, 14)
        values = np.asarray(
            struct.unpack("<7h" if self.endianness == "little" else ">7h", raw)
        )
        if np.any(values[:6] == -32768) or np.any(np.abs(values[:6]) >= 32760):
            raise RuntimeError("ICM-45686 invalid/saturated sensor data")
        return RawImuReading(
            values[:3].astype(float) * (ACCEL_RANGE_G * GRAVITY / 32768),
            values[3:6].astype(float) * (GYRO_RANGE_DPS * np.pi / (180 * 32768)),
            float(values[6] / 128 + 25),
            time.monotonic(),
            raw,
            status,
            irq,
        )

    def close(self):
        try:
            if self.spi is not None and self.initialized:
                self.write(INT1_CONFIG0, 0)
                self.write(PWR_MGMT0, 0)
                self.read(INT1_STATUS0)
        finally:
            try:
                if self.spi is not None:
                    self.spi.close()
            finally:
                try:
                    if self.irq_owned:
                        self.gpio.cleanup([17])
                finally:
                    self.spi = self.gpio = None
                    self.initialized = self.irq_owned = False
                    if self.device_lock is not None:
                        self.device_lock.close()
                        self.device_lock = None


@contextmanager
def trace_acquisition(sensor, clock, emit, enabled):
    """Trace pauses >=10ms without changing sensor configuration.

    Wall time includes scheduling and kernel waits; thread CPU time does not.
    A slow register read alone cannot distinguish those two causes.
    """
    if not enabled:
        yield sensor.sample
        return
    original_read = sensor.read
    previous = None
    collections = {}

    def interval(kind, begin, end, **details):
        wall = end[0] - begin[0]
        if wall >= 0.01:
            emit(
                dict(
                    event="timing",
                    kind=kind,
                    begin_s=begin[0],
                    end_s=end[0],
                    wall_s=wall,
                    thread_cpu_s=end[1] - begin[1],
                    **details,
                )
            )

    def stamp():
        return clock(), time.thread_time()

    def read(register, count=1):
        begin = stamp()
        try:
            return original_read(register, count)
        finally:
            interval("register_read", begin, stamp(), register=register, bytes=count)

    def collection(phase, info):
        generation = info["generation"]
        if phase == "start":
            collections[generation] = stamp()
        elif generation in collections:
            interval(
                "gc",
                collections.pop(generation),
                stamp(),
                generation=generation,
                collected=info["collected"],
                uncollectable=info["uncollectable"],
            )

    def sample():
        nonlocal previous
        begin = stamp()
        if previous is not None:
            interval("between_polls", previous, begin)
        try:
            return sensor.sample()
        finally:
            end = stamp()
            interval("sample_call", begin, end)
            previous = end

    sensor.read = read
    gc.callbacks.append(collection)
    try:
        yield sample
    finally:
        gc.callbacks.remove(collection)
        sensor.read = original_read
