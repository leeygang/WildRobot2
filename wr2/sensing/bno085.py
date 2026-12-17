"""SPI BNO085 game-vector/gyro acquisition, adapted from WildRobot's driver.

SH-2/SHTP framing and the installed two-byte SPI header tolerance follow
WildRobot runtime/wr_runtime/hardware/bno085.py::_BNO08XSPIPacketDriver.
Only received sensor reports advance freshness, including stationary reports.
"""

from collections import deque
from dataclasses import dataclass
import fcntl
import os
import struct
import tempfile
import threading
import time

import numpy as np

from wr2.sensing.imu import canonicalize_sensor_sample


MAX_SHTP_PACKET_LENGTH = 0x7FFF
SPI_READ_CHUNK = 4096


def validate_spi_config(config):
    pins = [config[name] for name in ("cs_pin", "int_pin", "reset_pin")]
    if config.get("wake_pin") is not None:
        pins.append(config["wake_pin"])
    if (
        config["cs_pin"] not in (7, 8)
        or len(set(pins)) != len(pins)
        or any(type(pin) is not int or not 0 <= pin <= 27 for pin in pins)
    ):
        raise ValueError("Invalid SPI BCM pin assignment")
    if type(config.get("wake_on_send", True)) is not bool:
        raise ValueError("wake_on_send must be a boolean")
    for name, label in (
        ("baudrate", "SPI baudrate"),
        ("sampling_hz", "IMU sampling_hz"),
    ):
        value = config[name]
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be a measured, positive value")
    if type(config["read_skip_bytes"]) is not int or config["read_skip_bytes"] not in (
        0,
        1,
        2,
    ):
        raise ValueError("Invalid SPI header tolerance")


@dataclass(frozen=True)
class ImuReading:
    quaternion: np.ndarray
    angular_velocity: np.ndarray
    quaternion_time_s: float
    gyro_time_s: float


def packet_prefix(raw, skip_bytes):
    # Honor the configured zero preamble; do not mistake a shifted header for
    # a large packet. This board also returns unprefixed startup packets.
    offset = skip_bytes if skip_bytes and not any(raw[:skip_bytes]) else 0
    if len(raw) >= offset + 4:
        length, channel, sequence = struct.unpack_from("<HBB", raw, offset)
        length &= 0x7FFF
        if 4 <= length <= MAX_SHTP_PACKET_LENGTH and channel < 6:
            payload = raw[offset + 4 : offset + length]
            return channel, sequence, payload, length - 4 - len(payload)
    raise ValueError(f"Invalid BNO085 SHTP header: {raw.hex()}")


class SpiSensor:
    def __init__(self, config):
        self.config = config
        self.spi = self.gpio = None
        self.sequence = [0] * 6
        self.pending = deque()
        self.features = set()
        self.feature_intervals = {}
        self.readings = {}
        self.report_sequence = {}
        self.product_ready = False
        self.product_info = None
        self.product_ids = []
        self.device_lock = None

    def lock_device(self):
        device = 0 if self.config["cs_pin"] == 8 else 1
        handle = open(f"{tempfile.gettempdir()}/wr2-bno085-spi0-{device}.lock", "a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            owner = handle.read().strip()
            handle.close()
            raise RuntimeError(f"BNO085 SPI0 CE{device} is already in use: {owner}") from None
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        self.device_lock = handle

    def trace(self, event, **fields):
        """The diagnostic subclass records observations without extra GPIO reads."""

    def open(self):
        self.lock_device()
        import RPi.GPIO as GPIO
        import spidev

        self.gpio = GPIO
        c = self.config
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(c["int_pin"], GPIO.IN, pull_up_down=GPIO.PUD_UP)
        # Establish the SPI-select/WAKE level before releasing sensor reset.
        for pin in (c["cs_pin"], c.get("wake_pin"), c["reset_pin"]):
            if pin is not None:
                GPIO.setup(pin, GPIO.OUT, initial=GPIO.HIGH)
        self.spi = spidev.SpiDev()
        self.spi.open(0, 0 if c["cs_pin"] == 8 else 1)
        self.spi.max_speed_hz = c["baudrate"]
        self.spi.mode, self.spi.no_cs = 3, True
        self.pin("reset_pin", False)
        time.sleep(0.02)
        self.pin("reset_pin", True)
        # Match WildRobot/SparkFun: consume the advertisement and unsolicited
        # init response, then query immediately instead of draining into idle.
        for label in ("advertisement", "initialization"):
            deadline = time.monotonic() + 1.0
            while not self.ready():
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Missing BNO085 startup {label} packet")
                time.sleep(0.002)
            self.handle_packet(*self.read_packet(), time.monotonic())
        self.send(2, bytes([0xF9, 0]))
        # Match CEVA sh2_getProdIds: finish all four BNO085 software IDs
        # before starting feature configuration, even if the first ID is valid.
        self.wait_for(lambda: len(self.product_ids) >= 4, "product ID")
        # Match ToddlerBot: establish gyro reporting before requesting fusion.
        for report in (0x02, 0x08):
            self.set_report_interval(report, round(1_000_000 / c["sampling_hz"]))

    def set_report_interval(self, report, interval_us):
        """Configure a received feature interval; zero disables that report."""
        payload = bytearray(17)
        payload[0:2] = bytes([0xFD, report])
        struct.pack_into("<I", payload, 5, interval_us)
        self.features.discard(report)
        self.feature_intervals.pop(report, None)
        self.send(2, payload)
        self.wait_for(lambda: self.feature_intervals.get(report) == interval_us,
                      f"sensor feature {report} interval {interval_us}us")

    def wait_for(self, ready, label):
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            self.poll()
            if ready():
                return
            time.sleep(0.002)
        raise RuntimeError(f"BNO085 timed out enabling {label}")

    def pin(self, name, value):
        pin = self.config.get(name)
        if pin is not None:
            self.gpio.output(pin, self.gpio.HIGH if value else self.gpio.LOW)

    def ready(self):
        return self.gpio.input(self.config["int_pin"]) == self.gpio.LOW

    def read_bytes(self, count):
        """Read SHTP payloads within Linux spidev's default transfer size."""
        data = bytearray()
        while count:
            size = min(count, SPI_READ_CHUNK)
            data.extend(self.spi.xfer2([0] * size))
            count -= size
        return bytes(data)

    def read_packet(self):
        self.pin("cs_pin", False)
        try:
            raw = bytes(self.spi.xfer2([0] * (4 + self.config["read_skip_bytes"])))
            channel, sequence, payload, remaining = packet_prefix(
                raw, self.config["read_skip_bytes"]
            )
            if remaining:
                payload += self.read_bytes(remaining)
            return channel, sequence, payload
        finally:
            self.pin("cs_pin", True)

    def send(self, channel, payload):
        """Send a packet, returning bytes received during the write for diagnostics."""
        tx = (
            struct.pack("<HBB", len(payload) + 4, channel, self.sequence[channel])
            + payload
        )
        # Fixed-high PS0 uses CS requests as in the original Adafruit/WR path;
        # product/feature response packets establish successful control traffic.
        if self.config.get("wake_pin") is not None and self.config.get("wake_on_send", True):
            self.pin("wake_pin", False)
            time.sleep(0.002)
            wake_low = self.gpio.input(self.config["wake_pin"]) == self.gpio.LOW
            self.trace("wake_check", wake_low=wake_low)
            if not wake_low:
                self.pin("wake_pin", True)
                raise RuntimeError("PS0/WAKE GPIO could not pull LOW; check the 3.3V strap and GPIO wiring")
            deadline = time.monotonic() + 0.5
            while not self.ready():
                if time.monotonic() > deadline:
                    self.trace("wake_ack", int_low=False)
                    self.pin("wake_pin", True)
                    raise RuntimeError("BNO085 did not acknowledge SPI wake")
                time.sleep(0.0005)
            self.trace("wake_ack", int_low=True)
        self.pin("cs_pin", False)
        try:
            # Release WAKE after selecting the sensor, then clock the complete
            # packet continuously as in Adafruit's SPI write implementation.
            self.pin("wake_pin", True)
            raw = bytes(self.spi.xfer2(list(tx)))
            # SPI is full duplex; retain a report received during the write.
            if raw and any(raw):
                try:
                    received = packet_prefix(raw, self.config["read_skip_bytes"])
                except ValueError:
                    received = None  # An idle full-duplex transfer has no SHTP packet.
                if received is not None:
                    channel_rx, sequence_rx, body, remaining = received
                    if remaining:
                        body += self.read_bytes(remaining)
                    self.pending.append((channel_rx, sequence_rx, body))
        finally:
            self.pin("cs_pin", True)
            self.pin("wake_pin", True)
        self.sequence[channel] = (self.sequence[channel] + 1) % 256
        return raw

    def handle_packet(self, channel, sequence, payload, received_s):
        if not payload:
            return
        if channel == 2:
            if payload[0] == 0xF8:
                # SH-2 returns multiple software IDs, including batched 16-byte
                # records (CEVA getProdIdRx). Keep the first response stable.
                if len(payload) != 14 and (len(payload) < 16 or len(payload) % 16):
                    raise ValueError("Truncated BNO085 product ID response")
                records = []
                for offset in range(0, len(payload), 16):
                    if payload[offset] != 0xF8:
                        raise ValueError("Invalid BNO085 product ID response")
                    fields = struct.unpack_from("<BBBBIIH", payload, offset)
                    records.append(dict(zip(
                        ("reset_cause", "software_major", "software_minor", "software_part",
                         "software_build", "software_patch"), fields[1:])))
                if self.product_info is None:
                    self.product_info = records[0]
                for record in records:
                    if record not in self.product_ids:
                        self.product_ids.append(record)
                self.product_ready = True
            elif payload[0] == 0xFC and len(payload) >= 17:
                self.features.add(payload[1])
                self.feature_intervals[payload[1]] = struct.unpack_from("<I", payload, 5)[0]
            return
        if channel not in (3, 4):
            return
        cursor = 0
        while cursor < len(payload):
            report = payload[cursor]
            if report in (0xFB, 0xFA):
                if cursor + 5 > len(payload):
                    raise ValueError("Truncated BNO085 timestamp")
                cursor += 5
                continue
            length = {0x02: 10, 0x08: 12}.get(report)
            if length is None:
                raise ValueError(f"Unexpected BNO085 sensor report {report:#x}")
            record = payload[cursor : cursor + length]
            if len(record) != length:
                raise ValueError("Truncated BNO085 sensor report")
            # The report's sequence, rather than its value, identifies a fresh sample.
            if self.report_sequence.get(report) != record[1]:
                self.report_sequence[report] = record[1]
                count, scale = (3, 2**-9) if report == 2 else (4, 2**-14)
                values = (
                    np.asarray(
                        struct.unpack_from("<" + "h" * count, record, 4),
                        dtype=np.float32,
                    )
                    * scale
                )
                self.readings[report] = (values, received_s, record[2] & 3)
            cursor += length

    def poll(self):
        for _ in range(32):
            if self.pending:
                packet = self.pending.popleft()
            elif self.ready():
                packet = self.read_packet()
            else:
                return
            self.handle_packet(*packet, time.monotonic())

    def sample(self, mount):
        if 8 not in self.readings or 2 not in self.readings:
            return None
        quat, quat_time, quat_accuracy = self.readings[8]
        gyro, gyro_time, _ = self.readings[2]
        norm = float(np.linalg.norm(quat))
        if (quat_accuracy == 0 or not np.isfinite(norm) or abs(norm - 1) > .1
                or not np.isfinite(gyro).all()):
            return None
        canonical = canonicalize_sensor_sample(
            sensor_to_world_quat_wxyz=quat[[3, 0, 1, 2]],
            angular_velocity_sensor_rad_s=gyro,
            sensor_to_torso_quat_wxyz=mount,
        )
        return ImuReading(
            canonical.torso_to_world_quat_wxyz,
            canonical.angular_velocity_torso_rad_s,
            quat_time,
            gyro_time,
        )

    def close(self):
        try:
            if self.spi is not None:
                self.spi.close()
        finally:
            try:
                if self.gpio is not None:
                    self.gpio.cleanup([
                        self.config[name]
                        for name in ("cs_pin", "int_pin", "reset_pin", "wake_pin")
                        if self.config.get(name) is not None
                    ])
            finally:
                self.spi = self.gpio = None
                if self.device_lock is not None:
                    self.device_lock.close()
                    self.device_lock = None


class Bno085Worker:
    def __init__(self, sensor, mount):
        self.sensor, self.mount = sensor, mount
        self.latest = None
        self.error = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name="bno085", daemon=True)

    def start(self):
        self.thread.start()

    def run(self):
        try:
            self.sensor.open()
            while not self.stop_event.is_set():
                self.sensor.poll()
                reading = self.sensor.sample(self.mount)
                with self.lock:
                    self.latest = reading
                self.stop_event.wait(0.001)
        except Exception as exc:
            self.error = str(exc)
        finally:
            try:
                self.sensor.close()
            except Exception as exc:
                self.error = str(exc)

    def read(self):
        if self.error:
            raise RuntimeError(f"BNO085 worker failed: {self.error}")
        with self.lock:
            return self.latest

    def close(self):
        self.stop_event.set()
        if self.thread.ident is None:
            return
        self.thread.join(timeout=4)
        if self.thread.is_alive():
            raise RuntimeError("BNO085 worker did not stop")
