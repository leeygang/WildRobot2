"""BNO08x protocol and fixed-PS0 transport checks without Raspberry Pi hardware."""

import struct
import json
import sys
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from wr2.sensing.bno085 import SpiSensor, packet_prefix, validate_spi_config
from wr2.tools import probe_bno085


def config(wake=None):
    return dict(cs_pin=8, int_pin=17, reset_pin=27, wake_pin=wake,
                baudrate=50000, read_skip_bytes=2, sampling_hz=50)


def test_fixed_ps0_config_allows_no_wake_gpio():
    validate_spi_config(config())
    for wake in (True, 8, 28):
        with pytest.raises(ValueError, match="BCM"):
            validate_spi_config(config(wake))


def test_fixed_ps0_send_does_not_drive_or_wait_for_wake(monkeypatch):
    sensor = SpiSensor(config())
    sensor.gpio = SimpleNamespace(HIGH=1, LOW=0, output=Mock(), input=Mock())
    sensor.spi = SimpleNamespace(xfer2=Mock(side_effect=lambda data: [0] * len(data)))
    monkeypatch.setattr("wr2.sensing.bno085.time.sleep", lambda duration: None)
    sensor.send(2, b"\xf9\x00")
    sensor.gpio.input.assert_not_called()
    assert [call.args for call in sensor.gpio.output.call_args_list] == [(8, 0), (8, 1)]
    assert [call.args[0] for call in sensor.spi.xfer2.call_args_list] == [
        [6, 0, 2, 0], [0xF9, 0],
    ]
    assert sensor.sequence[2] == 1


def test_product_response_requires_fields_and_records_firmware():
    sensor = SpiSensor(config())
    with pytest.raises(ValueError, match="product"):
        sensor.handle_packet(2, 0, b"\xf8", 1.)
    assert not sensor.product_ready
    sensor.handle_packet(2, 1, struct.pack("<BBBBIIH", 0xF8, 1, 2, 3, 123, 456, 7), 2.)
    assert sensor.product_ready
    assert sensor.product_info == dict(reset_cause=1, software_major=2,
                                       software_minor=3, software_part=123,
                                       software_build=456, software_patch=7)


def test_header_continuation_flag_uses_payload_length():
    header = struct.pack("<HBB", 0x8000 | 8, 3, 255)
    assert packet_prefix(b"\0\0" + header + b"abcd", 2) == (3, 255, b"abcd", 0)


@pytest.mark.parametrize("quat", [[0, 0, 0, 0], [0, 0, 0, 1.5], [0, 0, 0, np.nan]])
def test_bad_raw_quaternion_is_not_normalized_into_valid_runtime_data(quat):
    sensor = SpiSensor(config())
    sensor.readings = {8: (np.asarray(quat), 1., 3), 2: (np.zeros(3), 1., 3)}
    assert sensor.sample([1, 0, 0, 0]) is None


def test_identical_stationary_reports_wrap_sequence_without_fake_freshness():
    sensor = SpiSensor(config())
    def packet(seq):
        return bytes([8, seq, 3, 0]) + struct.pack("<hhhh", 0, 0, 0, 16384)
    for seq, time in [(255, 1.), (0, 2.), (0, 3.)]:
        sensor.handle_packet(3, seq, packet(seq), time)
    assert sensor.readings[8][1] == 2.
    np.testing.assert_array_equal(sensor.readings[8][0], [0, 0, 0, 1])


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


def report(kind, sequence):
    values = [0, 0, 0] if kind == 2 else [0, 0, 0, 16384]
    return bytes([kind, sequence, 3, 0]) + struct.pack("<" + "h" * len(values), *values)


class Sensor(probe_bno085.ProbeSensor):
    def __init__(self, config, emit, clock, *, stall=False, fail=False, interrupt=False,
                 resume_fail=False):
        super().__init__(config, emit)
        self.clock, self.stall, self.fail, self.interrupt = clock, stall, fail, interrupt
        self.closed = False
        self.next_report = clock() + .02
        self.seq = 254
        self.active = {2, 8}
        self.was_idle, self.resume_fail = False, resume_fail

    def open(self):
        if self.fail:
            raise RuntimeError("Product response missing")
        self.handle_packet(2, 0, struct.pack("<BBBBIIH", 0xF8, 1, 2, 3, 123, 456, 7), self.clock())
        for kind in (2, 8):
            self.handle_packet(2, 0, bytes([0xFC, kind]) + bytes(15), self.clock())
            self.handle_packet(3, 0, report(kind, self.seq), self.clock())

    def poll(self):
        if self.interrupt:
            raise KeyboardInterrupt
        if self.active and not self.stall and self.clock() >= self.next_report:
            self.seq = (self.seq + 1) % 256
            payload = b"".join(report(kind, self.seq) for kind in sorted(self.active))
            self.handle_packet(3, self.seq, payload, self.clock())
            self.next_report += .02

    def ready(self):
        return False

    def set_report_interval(self, kind, interval_us):
        if not interval_us:
            self.active.discard(kind)
            self.was_idle = True
        elif not (self.was_idle and self.resume_fail):
            self.active.add(kind)
            self.next_report = self.clock() + .02
        payload = bytearray(17)
        payload[:2] = bytes([0xFC, kind])
        struct.pack_into("<I", payload, 5, interval_us)
        self.handle_packet(2, 0, payload, self.clock())

    def close(self):
        self.closed = True


def run_capture(tmp_path, *, cycles=2, **options):
    clock = Clock()
    sensors = []
    def factory(config, emit):
        sensor = Sensor(config, emit, clock, **options)
        sensors.append(sensor)
        return sensor
    result = probe_bno085.probe(config(), tmp_path / "capture", duration_s=.3,
                               cycles=cycles, sensor_factory=factory,
                               clock=clock, sleep_fn=clock.sleep)
    return result, sensors


def test_probe_counts_stationary_new_reports_and_repeated_resets(tmp_path):
    result, sensors = run_capture(tmp_path)
    assert result["passed"] and len(sensors) == 2 and all(s.closed for s in sensors)
    for cycle in result["cycles"]:
        assert cycle["idle_resume_passed"]
        assert cycle["product_info"]["software_part"] == 123
        assert set(cycle["enabled_reports"]) == {2, 8}
        for stream in cycle["reports"].values():
            assert stream["count"] >= 14
            assert stream["rate_hz"] == pytest.approx(50, rel=.02)
            assert stream["estimated_missing_mod256"] == 0
        assert cycle["reports"]["game_rotation_vector"]["raw_quaternion_norm_range"] == [1, 1]
        assert cycle["reports"]["gyro"]["mean"] == [0, 0, 0]
    assert json.loads((tmp_path / "capture/summary.json").read_text()) == result
    records = [json.loads(x) for x in (tmp_path / "capture/packets.jsonl").read_text().splitlines()]
    assert sum(x["event"] == "cycle_summary" for x in records) == 2
    assert any(x["event"] == "runtime_sample" for x in records)


def test_probe_cached_samples_cannot_pass_a_stalled_stream(tmp_path):
    result, sensors = run_capture(tmp_path, stall=True)
    assert not result["passed"] and all(s.closed for s in sensors)
    assert all(c["reports"]["gyro"]["count"] == 0 for c in result["cycles"])
    assert "report gap" in " ".join(result["cycles"][0]["errors"])


def test_idle_resume_cannot_pass_using_cached_pre_idle_samples(tmp_path):
    result, sensors = run_capture(tmp_path, cycles=1, resume_fail=True)
    assert not result["passed"] and sensors[0].closed
    assert result["cycles"][0]["stage"] == "idle_resume"
    assert "did not resume" in " ".join(result["cycles"][0]["errors"])


@pytest.mark.parametrize("options", [{"fail": True}, {"interrupt": True}])
def test_probe_failure_and_interrupt_preserve_logs_and_close(tmp_path, options):
    result, sensors = run_capture(tmp_path, **options)
    assert not result["passed"] and all(s.closed for s in sensors)
    assert (tmp_path / "capture/summary.json").is_file()
    assert result["interrupted"] == options.get("interrupt", False)


def test_gpio_wake_still_requires_acknowledgement(monkeypatch):
    sensor = SpiSensor(config(25))
    sensor.gpio = SimpleNamespace(HIGH=1, LOW=0, output=Mock(), input=Mock(return_value=1))
    sensor.spi = SimpleNamespace(xfer2=Mock())
    times = iter(np.arange(0, 1, .1))
    monkeypatch.setattr("wr2.sensing.bno085.time.monotonic", lambda: next(times))
    monkeypatch.setattr("wr2.sensing.bno085.time.sleep", lambda duration: None)
    with pytest.raises(RuntimeError, match="acknowledge SPI wake"):
        sensor.send(2, b"\xf9\0")
    assert sensor.gpio.output.call_args.args == (25, 1)
    sensor.spi.xfer2.assert_not_called()


def test_full_duplex_write_retains_a_partial_incoming_report(monkeypatch):
    sensor = SpiSensor(config())
    sensor.gpio = SimpleNamespace(HIGH=1, LOW=0, output=Mock(), input=Mock(return_value=1))
    payload = report(8, 7)
    sensor.spi = SimpleNamespace(xfer2=Mock(side_effect=[
        list(struct.pack("<HBB", 16, 3, 0)), list(payload[:2]), list(payload[2:]),
    ]))
    sensor.send(2, b"\xf9\0")
    sensor.poll()
    assert sensor.report_sequence[8] == 7
    np.testing.assert_array_equal(sensor.readings[8][0], [0, 0, 0, 1])


def test_fixed_open_and_cleanup_never_claim_gpio25(monkeypatch):
    gpio = SimpleNamespace(BCM=11, IN=0, OUT=1, HIGH=1, LOW=0, PUD_UP=22,
                           setmode=Mock(), setup=Mock(), cleanup=Mock(), output=Mock())
    rpi = ModuleType("RPi")
    rpi.GPIO = gpio
    monkeypatch.setitem(sys.modules, "RPi", rpi)
    monkeypatch.setitem(sys.modules, "RPi.GPIO", gpio)
    spi = SimpleNamespace(open=Mock(), close=Mock())
    monkeypatch.setitem(sys.modules, "spidev", SimpleNamespace(SpiDev=lambda: spi))
    sensor = SpiSensor(config())
    clock = Clock()
    monkeypatch.setattr("wr2.sensing.bno085.time.monotonic", clock)
    monkeypatch.setattr("wr2.sensing.bno085.time.sleep", clock.sleep)
    monkeypatch.setattr(sensor, "poll", lambda: None)
    def send(channel, payload):
        if payload[0] == 0xF9:
            sensor.handle_packet(2, 0, struct.pack("<BBBBIIH", 0xF8, 1, 2, 3, 123, 456, 7), clock())
        else:
            response = bytearray(payload)
            response[0] = 0xFC
            sensor.handle_packet(2, 0, response, clock())
    monkeypatch.setattr(sensor, "send", send)
    sensor.open()
    sensor.close()
    assert {call.args[0] for call in gpio.setup.call_args_list} == {8, 17, 27}
    assert set(gpio.cleanup.call_args.args[0]) == {8, 17, 27}
    spi.open.assert_called_once_with(0, 0)
    spi.close.assert_called_once()


def test_report_interval_requires_new_matching_acknowledgement(monkeypatch):
    sensor = SpiSensor(config())
    sensor.features.add(2)
    sensor.feature_intervals[2] = 20000
    clock = Clock()
    monkeypatch.setattr("wr2.sensing.bno085.time.monotonic", clock)
    monkeypatch.setattr("wr2.sensing.bno085.time.sleep", clock.sleep)
    monkeypatch.setattr(sensor, "send", lambda channel, payload: None)
    monkeypatch.setattr(sensor, "poll", lambda: None)
    with pytest.raises(RuntimeError, match="interval 0us"):
        sensor.set_report_interval(2, 0)


def test_cli_fixed_default_preserves_hardware_config(tmp_path, monkeypatch):
    import yaml
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(dict(spi=config(25), motors={"untested": {"id": None}})))
    before = path.read_bytes()
    received = []
    def probe(config, output, **kwargs):
        received.append(config)
        return dict(passed=True, interrupted=False)
    monkeypatch.setattr(probe_bno085, "probe", probe)
    assert probe_bno085.main(["--config", str(path), "--output", str(tmp_path / "out")]) == 0
    assert received[0]["wake_pin"] is None
    assert path.read_bytes() == before
