"""BNO08x protocol and fixed-PS0 transport checks without Raspberry Pi hardware."""

import struct
import json
import sys
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bno085_capture import PRODUCT_PACKETS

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
        [6, 0, 2, 0, 0xF9, 0],
    ]
    assert sensor.sequence[2] == 1


def test_feature_write_is_one_complete_transaction_after_wake(monkeypatch):
    sensor = SpiSensor(config(25))
    levels = {8: 1, 25: 1}
    sensor.gpio = SimpleNamespace(HIGH=1, LOW=0,
        output=lambda pin, value: levels.update({pin: value}),
        input=lambda pin: levels[25])
    payload = bytearray(17)
    payload[:2] = bytes([0xFD, 8])
    struct.pack_into("<I", payload, 5, 20000)
    calls = []
    def transfer(data):
        assert levels[8] == 0 and levels[25] == 1
        calls.append(bytes(data))
        return [0] * len(data)
    sensor.spi = SimpleNamespace(xfer2=transfer)
    monkeypatch.setattr("wr2.sensing.bno085.time.sleep", lambda seconds: None)
    sensor.send(2, payload)
    assert calls == [struct.pack("<HBB", 21, 2, 0) + payload]
    assert levels == {8: 1, 25: 1}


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


def test_captured_product_components_preserve_the_first_identity():
    sensor = SpiSensor(config())
    sensor.handle_packet(2, 1, PRODUCT_PACKETS[0], 1.)
    first = sensor.product_info.copy()
    sensor.handle_packet(2, 2, PRODUCT_PACKETS[1], 2.)
    assert sensor.product_info == first
    assert first["software_part"] == 10004148
    assert [p["software_part"] for p in sensor.product_ids] == [10004148, 10003606, 10003254, 10003171]
    sensor.handle_packet(2, 3, PRODUCT_PACKETS[1], 3.)
    assert len(sensor.product_ids) == 4


def test_truncated_product_batch_cannot_initialize_metadata():
    sensor = SpiSensor(config())
    with pytest.raises(ValueError, match="product ID"):
        sensor.handle_packet(2, 0, PRODUCT_PACKETS[0] + PRODUCT_PACKETS[1][:-1], 1.)
    assert sensor.product_info is None and not sensor.product_ready and not sensor.product_ids


def test_header_continuation_flag_uses_payload_length():
    header = struct.pack("<HBB", 0x8000 | 8, 3, 255)
    assert packet_prefix(b"\0\0" + header + b"abcd", 2) == (3, 255, b"abcd", 0)


def test_captured_552_byte_startup_header_is_not_rejected():
    # Actual first-cycle failure in bno085_20261213_113350_808532.
    assert packet_prefix(bytes.fromhex("280200000002"), 2) == (0, 0, b"\0\2", 546)


@pytest.mark.parametrize("size", [16, 256, 512, 1024, 4096, 32767])
@pytest.mark.parametrize("preamble", [0, 2])
def test_large_lengths_do_not_shift_the_configured_two_byte_header(size, preamble):
    header = struct.pack("<HBB", size, 3, 7)
    assert packet_prefix(bytes(preamble) + header, 2) == (3, 7, b"", size - 4)


def test_one_byte_preamble_is_used_when_explicitly_configured():
    assert packet_prefix(b"\0" + struct.pack("<HBB", 16, 3, 7), 1) == (3, 7, b"", 12)


def test_large_packet_reads_keep_cs_asserted_and_bound_spi_chunks():
    sensor = SpiSensor(config())
    sensor.gpio = SimpleNamespace(HIGH=1, LOW=0, output=Mock())
    payload = bytes(5000)
    sensor.spi = SimpleNamespace(xfer2=Mock(side_effect=[
        list(struct.pack("<HBB", len(payload) + 4, 0, 0) + payload[:2]),
        list(payload[2:4098]), list(payload[4098:]),
    ]))
    assert sensor.read_packet() == (0, 0, payload)
    assert [len(call.args[0]) for call in sensor.spi.xfer2.call_args_list] == [6, 4096, 902]
    assert [call.args for call in sensor.gpio.output.call_args_list] == [(8, 0), (8, 1)]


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


def test_startup_failure_does_not_invent_stream_measurements(tmp_path):
    result, _ = run_capture(tmp_path, cycles=1, fail=True)
    cycle = result["cycles"][0]
    assert cycle["errors"] == ["RuntimeError: Product response missing"]
    assert cycle["reports"]["gyro"]["tested"] is False
    assert cycle["reports"]["gyro"]["rate_hz"] is None


def test_gpio_wake_still_requires_acknowledgement(monkeypatch):
    sensor = SpiSensor(config(25))
    sensor.gpio = SimpleNamespace(HIGH=1, LOW=0, output=Mock(),
                                  input=Mock(side_effect=lambda pin: 0 if pin == 25 else 1))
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
        list(struct.pack("<HBB", 16, 3, 0) + payload[:2]), list(payload[2:]),
    ]))
    sensor.send(2, b"\xf9\0")
    sensor.poll()
    assert sensor.report_sequence[8] == 7
    np.testing.assert_array_equal(sensor.readings[8][0], [0, 0, 0, 1])


@pytest.mark.parametrize("complete,gyro_ack", [(True, True), (True, False), (False, False)])
def test_startup_waits_for_all_product_ids_before_feature_write(monkeypatch, complete, gyro_ack):
    gpio = SimpleNamespace(BCM=11, IN=0, OUT=1, HIGH=1, LOW=0, PUD_UP=22,
                           setmode=Mock(), setup=Mock(), cleanup=Mock(), output=Mock())
    rpi = ModuleType("RPi")
    rpi.GPIO = gpio
    monkeypatch.setitem(sys.modules, "RPi", rpi)
    monkeypatch.setitem(sys.modules, "RPi.GPIO", gpio)
    spi = SimpleNamespace(open=Mock(), close=Mock())
    monkeypatch.setitem(sys.modules, "spidev", SimpleNamespace(SpiDev=lambda: spi))
    sensor = SpiSensor(config(25))
    clock = Clock()
    monkeypatch.setattr("wr2.sensing.bno085.time.monotonic", clock)
    monkeypatch.setattr("wr2.sensing.bno085.time.sleep", clock.sleep)
    packets = [(0, 0, b"advertisement"), (2, 0, b"\xf1"), (1, 0, b"\x01")]
    remaining = [(2, 2, PRODUCT_PACKETS[1])] if complete else []
    requests = []

    def ready():
        # Reproduce the first ID arriving before the remaining three IDs.
        if requests and remaining and clock() >= .024:
            packets.extend(remaining)
            remaining.clear()
        return bool(packets)

    def send(channel, payload):
        requests.append(bytes(payload))
        if payload[0] == 0xF9:
            assert packets == [(1, 0, b"\x01")]
            packets.append((2, 1, PRODUCT_PACKETS[0]))
        else:
            assert len(sensor.product_ids) == 4, "Feature write overlapped product ID query"
            assert not remaining and clock() >= .024
            if payload[1] == 8:
                assert sensor.feature_intervals.get(2) == 20000, "Fusion requested before gyro acknowledgement"
            if not gyro_ack:
                return
            response = bytearray(payload)
            response[0] = 0xFC
            sensor.handle_packet(2, 3, response, clock())

    monkeypatch.setattr(sensor, "ready", ready)
    monkeypatch.setattr(sensor, "read_packet", lambda: packets.pop(0))
    monkeypatch.setattr(sensor, "send", send)
    try:
        if complete and gyro_ack:
            sensor.open()
            assert [request[:2] for request in requests] == [b"\xf9\0", b"\xfd\x02", b"\xfd\x08"]
            assert sensor.feature_intervals == {8: 20000, 2: 20000}
        elif complete:
            with pytest.raises(RuntimeError, match="sensor feature 2"):
                sensor.open()
            assert [request[:2] for request in requests] == [b"\xf9\0", b"\xfd\x02"]
        else:
            with pytest.raises(RuntimeError, match="enabling product ID"):
                sensor.open()
            assert requests == [b"\xf9\0"]
            assert not sensor.features and sensor.product_info["software_part"] == 10004148
    finally:
        sensor.close()
    spi.close.assert_called_once()


def test_fixed_open_queries_after_two_packets_and_never_claims_gpio25(monkeypatch):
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
    startup = [(0, 0, b"advertisement"), (2, 0, b"\xf1"), (1, 0, b"\x01")]
    monkeypatch.setattr(sensor, "ready", lambda: bool(startup))
    monkeypatch.setattr(sensor, "read_packet", lambda: startup.pop(0))
    def send(channel, payload):
        if payload[0] == 0xF9:
            # WildRobot/SparkFun query immediately after two startup packets.
            assert startup == [(1, 0, b"\x01")]
            assert clock() < .1
            for sequence, response in enumerate(PRODUCT_PACKETS, 1):
                sensor.handle_packet(2, sequence, response, clock())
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
    assert not startup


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


@pytest.mark.parametrize("available", [0, 1])
def test_missing_startup_packet_stops_before_product_request(monkeypatch, available):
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
    startup = [(0, 0, b"advertisement")] * available
    monkeypatch.setattr(sensor, "ready", lambda: bool(startup))
    monkeypatch.setattr(sensor, "read_packet", lambda: startup.pop(0))
    sensor.send = Mock()
    label = "initialization" if available else "advertisement"
    with pytest.raises(RuntimeError, match=f"Missing BNO085 startup {label} packet"):
        sensor.open()
    sensor.close()
    sensor.send.assert_not_called()
    spi.close.assert_called_once()


def test_cli_explicit_fixed_mode_preserves_hardware_config(tmp_path, monkeypatch):
    import yaml
    path = tmp_path / "motors.yml"
    path.write_text(yaml.safe_dump(dict(spi=config(25), motors={"untested": {"id": None}})))
    before = path.read_bytes()
    received = []
    def probe(config, output, **kwargs):
        received.append(config)
        return dict(passed=True, interrupted=False)
    monkeypatch.setattr(probe_bno085, "probe", probe)
    assert probe_bno085.main(["--config", str(path), "--wake-mode", "fixed",
                             "--output", str(tmp_path / "out")]) == 0
    assert received[0]["wake_pin"] is None
    assert path.read_bytes() == before


@pytest.mark.parametrize("use_config", [False, True])
def test_cli_default_uses_the_supplied_gpio25_wiring(tmp_path, monkeypatch, use_config):
    received = []
    def probe(config, output, **kwargs):
        received.append(config)
        return dict(passed=True, interrupted=False)
    monkeypatch.setattr(probe_bno085, "probe", probe)
    args = ["--output", str(tmp_path / "out")]
    if use_config:
        import yaml
        path = tmp_path / "motors.yml"
        path.write_text(yaml.safe_dump(dict(spi=config(25))))
        args += ["--config", str(path)]
    assert probe_bno085.main(args) == 0
    assert received == [config(25)]


def test_gpio25_send_pulses_wake_and_observes_gpio17_ack(monkeypatch):
    events = []
    sensor = probe_bno085.ProbeSensor(config(25), events.append)
    pins = {25: 1}
    def output(pin, value):
        pins[pin] = value
    def read(pin):
        assert pin in (17, 25)
        return pins[25]  # The simulated board asserts INT when WAKE goes low.
    sensor.gpio = SimpleNamespace(HIGH=1, LOW=0,
                                  output=Mock(side_effect=output), input=Mock(side_effect=read))
    sensor.spi = SimpleNamespace(xfer2=Mock(side_effect=[[5, 0, 1, 0, 1, 0]]))
    monkeypatch.setattr("wr2.sensing.bno085.time.sleep", lambda duration: None)
    sensor.send(2, b"\xf9\0")
    assert [call.args for call in sensor.gpio.output.call_args_list] == [
        (25, 0), (8, 0), (25, 1), (8, 1), (25, 1),
    ]
    assert [call.args[0] for call in sensor.gpio.input.call_args_list] == [25, 17]
    assert sensor.wake_acknowledgements == 1
    assert events[-1]["wake_acknowledged"] is True
    assert events[-1]["rx_prefix_hex"] == "050001000100"
    assert events[0]["host_requested_s"] <= events[-1]["host_sent_s"]
    assert list(sensor.pending) == [(1, 0, b"\x01")]


def test_cs_only_comparison_keeps_gpio25_high_without_faking_wake():
    c = dict(config(25), wake_on_send=False)
    events = []
    sensor = probe_bno085.ProbeSensor(c, events.append)
    sensor.gpio = SimpleNamespace(HIGH=1, LOW=0, output=Mock(), input=Mock())
    sensor.spi = SimpleNamespace(xfer2=Mock(side_effect=lambda values: [0] * len(values)))
    sensor.send(2, b"\xf9\0")
    sensor.gpio.input.assert_not_called()
    assert (25, 0) not in [call.args for call in sensor.gpio.output.call_args_list]
    assert sensor.wake_acknowledgements == 0
    assert events[-1]["wake_acknowledged"] is False


def test_wake_pin_high_readback_stops_before_spi_and_releases_pin(monkeypatch):
    sensor = SpiSensor(config(25))
    sensor.gpio = SimpleNamespace(HIGH=1, LOW=0, output=Mock(), input=Mock(return_value=1))
    sensor.spi = SimpleNamespace(xfer2=Mock())
    monkeypatch.setattr("wr2.sensing.bno085.time.sleep", lambda duration: None)
    with pytest.raises(RuntimeError, match="could not pull LOW"):
        sensor.send(2, b"\xf9\0")
    assert sensor.gpio.output.call_args.args == (25, 1)
    sensor.spi.xfer2.assert_not_called()


def test_cli_cs_only_keeps_configured_ps0_gpio_but_disables_wake(tmp_path, monkeypatch):
    received = []
    def probe(config, output, **kwargs):
        received.append(config)
        return dict(passed=True, interrupted=False)
    monkeypatch.setattr(probe_bno085, "probe", probe)
    assert probe_bno085.main(["--wake-mode", "cs-only", "--output", str(tmp_path / "out")]) == 0
    assert received == [dict(config(25), wake_on_send=False)]


def test_gpio25_is_high_before_reset_is_released(monkeypatch):
    events = []
    gpio = SimpleNamespace(BCM=11, IN=0, OUT=1, HIGH=1, LOW=0, PUD_UP=22,
                           setmode=Mock(), cleanup=Mock(),
                           setup=lambda pin, mode, **kw: events.append(("setup", pin, kw.get("initial"))),
                           output=lambda pin, value: events.append(("output", pin, value)))
    rpi = ModuleType("RPi")
    rpi.GPIO = gpio
    monkeypatch.setitem(sys.modules, "RPi", rpi)
    monkeypatch.setitem(sys.modules, "RPi.GPIO", gpio)
    spi = SimpleNamespace(open=Mock(), close=Mock())
    monkeypatch.setitem(sys.modules, "spidev", SimpleNamespace(SpiDev=lambda: spi))
    sensor = SpiSensor(config(25))
    clock = Clock()
    monkeypatch.setattr("wr2.sensing.bno085.time.monotonic", clock)
    monkeypatch.setattr("wr2.sensing.bno085.time.sleep", clock.sleep)
    monkeypatch.setattr(sensor, "ready", lambda: True)
    monkeypatch.setattr(sensor, "read_packet", lambda: (0, 0, b""))
    monkeypatch.setattr(sensor, "poll", lambda: None)
    def send(channel, payload):
        if payload[0] == 0xF9:
            for sequence, response in enumerate(PRODUCT_PACKETS, 1):
                sensor.handle_packet(2, sequence, response, clock())
        else:
            response = bytearray(payload)
            response[0] = 0xFC
            sensor.handle_packet(2, 0, response, clock())
    monkeypatch.setattr(sensor, "send", send)
    sensor.open()
    sensor.close()
    assert events.index(("setup", 25, 1)) < events.index(("setup", 27, 1))
    assert events.index(("setup", 25, 1)) < events.index(("output", 27, 1))
    assert set(gpio.cleanup.call_args.args[0]) == {8, 17, 27, 25}
    assert spi.mode == 3 and spi.no_cs is True and spi.max_speed_hz == 50000


def test_gpio_probe_cannot_verify_wake_with_int_stuck_low(tmp_path):
    clock = Clock()
    def factory(config, emit):
        sensor = Sensor(config, emit, clock)
        sensor.ready = lambda: True
        return sensor
    result = probe_bno085.probe(config(25), tmp_path / "capture", duration_s=.3,
                               cycles=1, sensor_factory=factory,
                               clock=clock, sleep_fn=clock.sleep)
    assert not result["passed"]
    assert result["cycles"][0]["idle_int_low"] is True
    assert "INT remains LOW" in " ".join(result["cycles"][0]["errors"])


def test_gpio_mapping_runs_complete_startup_stream_and_idle_probe(tmp_path):
    clock = Clock()
    class GpioSensor(Sensor):
        def __init__(self, config, emit):
            super().__init__(config, emit, clock)
            self.levels = {25: 1}
            self.gpio = SimpleNamespace(HIGH=1, LOW=0,
                output=lambda pin, value: self.levels.update({pin: value}),
                input=lambda pin: self.levels[25])
            self.spi = SimpleNamespace(xfer2=lambda values: [0] * len(values))

        def ready(self):
            return self.gpio.input(17) == 0

        def open(self):
            self.send(2, b"\xf9\0")
            super().open()
            for kind in REPORTS:
                self.set_report_interval(kind, 20000)

        def set_report_interval(self, kind, interval_us):
            payload = bytearray(17)
            payload[:2] = bytes([0xFD, kind])
            struct.pack_into("<I", payload, 5, interval_us)
            self.send(2, payload)
            super().set_report_interval(kind, interval_us)

    REPORTS = (2, 8)
    result = probe_bno085.probe(config(25), tmp_path / "capture", duration_s=.3,
                               cycles=1, sensor_factory=GpioSensor,
                               clock=clock, sleep_fn=clock.sleep)
    assert result["passed"]
    cycle = result["cycles"][0]
    assert cycle["wake_acknowledgements"] == 7
    assert cycle["idle_int_low"] is False and cycle["idle_resume_passed"]
    assert cycle["closed"]
    records = [json.loads(x) for x in (tmp_path / "capture/packets.jsonl").read_text().splitlines()]
    assert sum(x.get("wake_acknowledged", False) for x in records) == 7
