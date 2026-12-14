"""Test a GY-BNO08X/Taobao SPI board through the production BNO085 driver.

Default wiring connects PS0/WAKE to GPIO25 and fixes PS1 high. References:
WildRobot runtime/docs/bno08x_rpi_install_and_test.md and BNO08x datasheet
https://cdn.sparkfun.com/assets/1/3/4/5/9/BNO080_Datasheet_v1.3.pdf, sections 1.3.4/6.5.3.
"""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import yaml

from wr2.sensing import bno085
from wr2.sensing.bno085 import SpiSensor, validate_spi_config


DEFAULT_SPI = dict(cs_pin=8, int_pin=17, reset_pin=27, wake_pin=25,
                   baudrate=50000, read_skip_bytes=2, sampling_hz=50)
REPORTS = {2: "gyro", 8: "game_rotation_vector"}


class ProbeSensor(SpiSensor):
    """Record packets and unique reports while using the actual driver parser."""

    def __init__(self, config, emit):
        super().__init__(config)
        self.emit = emit
        self.clock = time.monotonic
        self.capture_start = None
        self.packets = Counter()
        self.reports = {report: [] for report in REPORTS}
        self.wake_acknowledgements = 0

    def send(self, channel, payload):
        self.emit(dict(event="control_request", channel=channel, payload_hex=payload.hex(),
                       wake_pin=self.config.get("wake_pin"), host_requested_s=self.clock()))
        received = super().send(channel, payload)
        wake = self.config.get("wake_pin") is not None and self.config.get("wake_on_send", True)
        self.wake_acknowledgements += int(wake)
        self.emit(dict(event="control_sent", channel=channel, wake_acknowledged=wake,
                       host_sent_s=self.clock(), rx_prefix_hex=received[:6].hex()))

    def trace(self, event, **fields):
        self.emit(dict(event=event, host_received_s=self.clock(), **fields))

    def handle_packet(self, channel, sequence, payload, received_s):
        self.packets[channel] += 1
        self.emit(dict(event="packet", host_received_s=received_s, channel=channel,
                       transport_sequence=sequence, payload_hex=payload.hex()))
        previous = {report: self.report_sequence.get(report) for report in REPORTS}
        super().handle_packet(channel, sequence, payload, received_s)
        if self.capture_start is None:
            return
        for report, name in REPORTS.items():
            if report not in self.readings or previous[report] == self.report_sequence[report]:
                continue
            values, stamp, accuracy = self.readings[report]
            seq = self.report_sequence[report]
            self.reports[report].append((stamp, values.copy(), accuracy, seq))
            self.emit(dict(event="report", report=name, host_received_s=stamp,
                           report_sequence=seq, accuracy=accuracy, values=values.tolist()))


def report_metrics(entries, start, end):
    """Use unique report receipt times, not poll count or changed sensor values."""
    times = np.asarray([entry[0] for entry in entries])
    gaps = np.diff(np.r_[start, times, end])
    result = dict(count=len(entries), rate_hz=0., max_host_gap_s=float(gaps.max()),
                  last_host_age_s=float(end - times[-1]) if len(times) else None)
    if len(times) > 1 and times[-1] > times[0]:
        result["rate_hz"] = float((len(times) - 1) / (times[-1] - times[0]))
    if entries:
        values = np.asarray([entry[1] for entry in entries])
        result.update(finite=bool(np.isfinite(values).all()),
                      mean=values.mean(axis=0).tolist(), std=values.std(axis=0).tolist(),
                      accuracy_counts=dict(Counter(str(entry[2]) for entry in entries)),
                      estimated_missing_mod256=sum(
                          ((b[3] - a[3]) & 255) - 1 for a, b in zip(entries[:-1], entries[1:])
                      ))
        if values.shape[1] == 4:
            norms = np.linalg.norm(values, axis=1)
            result["raw_quaternion_norm_range"] = [float(norms.min()), float(norms.max())]
    return result


def probe(config, output, *, duration_s=10., cycles=3, max_gap_s=.1,
          min_rate_fraction=.8, idle_s=2., sensor_factory=ProbeSensor,
          clock=time.monotonic, sleep_fn=time.sleep):
    validate_spi_config(config)
    wake_required = config.get("wake_pin") is not None and config.get("wake_on_send", True)
    if (not np.isfinite([duration_s, max_gap_s, min_rate_fraction, idle_s]).all()
            or duration_s <= 0 or max_gap_s <= 0 or not 0 < min_rate_fraction <= 1
            or idle_s <= 0
            or type(cycles) is not int or cycles < 1):
        raise ValueError("Invalid duration, cycle count or diagnostic limits")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(schema_version=1, spi=config, requested_cycles=cycles,
                   wake_handshake_required=wake_required,
                   duration_per_cycle_s=duration_s, max_host_gap_s=max_gap_s,
                   min_rate_fraction=min_rate_fraction,
                   idle_s=idle_s,
                   driver_sha256=hashlib.sha256(Path(bno085.__file__).read_bytes()).hexdigest(),
                   timestamp_basis="host monotonic receipt; not sensor acquisition latency",
                   passed=False, interrupted=False, cycles=[])
    with (output / "packets.jsonl").open("x", buffering=65536) as stream:
        for index in range(cycles):
            def emit(record):
                stream.write(json.dumps(dict(record, cycle=index + 1), allow_nan=False) + "\n")
                if record["event"] in ("control_request", "wake_ack", "capture_started",
                                        "capture_finished", "cycle_summary"):
                    stream.flush()

            sensor = sensor_factory(config, emit)
            sensor.clock = clock
            result = dict(cycle=index + 1, passed=False, protocol_ok=False,
                          stream_tested=False, errors=[], stage="startup")
            start, end = clock(), None
            invalid = 0
            try:
                sensor.open()
                if not sensor.product_ready or sensor.product_info is None:
                    raise RuntimeError("No complete product ID response")
                if not set(REPORTS).issubset(sensor.features):
                    raise RuntimeError("Missing gyro/game-vector feature acknowledgements")
                result["protocol_ok"] = True
                result["stage"] = "report_readiness"
                deadline = clock() + 5.
                while sensor.sample([1, 0, 0, 0]) is None:
                    if clock() >= deadline:
                        raise RuntimeError("No valid runtime gyro/quaternion sample; check report accuracy and calibration")
                    sensor.poll()
                    sleep_fn(.001)
                result["stage"] = "stream"
                result["stream_tested"] = True
                start = sensor.capture_start = clock()
                emit(dict(event="capture_started", host_received_s=start))
                previous = None
                while clock() - start < duration_s:
                    sensor.poll()
                    pair = tuple(sensor.readings[report][1] for report in REPORTS)
                    if pair != previous:
                        previous = pair
                        reading = sensor.sample([1, 0, 0, 0])
                        if reading is None:
                            invalid += 1
                        else:
                            emit(dict(event="runtime_sample", host_received_s=clock(),
                                      quaternion_wxyz=reading.quaternion.tolist(),
                                      gyro_rad_s=reading.angular_velocity.tolist(),
                                      quaternion_time_s=reading.quaternion_time_s,
                                      gyro_time_s=reading.gyro_time_s))
                    sleep_fn(.001)
                end = clock()
                emit(dict(event="capture_finished", host_received_s=end))
                # Exercise host-initiated control after the report streams stop.
                sensor.capture_start = None
                result["stage"] = "idle_resume"
                for report in REPORTS:
                    sensor.set_report_interval(report, 0)
                idle_start = clock()
                emit(dict(event="idle_started", host_received_s=idle_start))
                deadline = idle_start + idle_s
                while clock() < deadline:
                    sensor.poll()
                    sleep_fn(.001)
                result["idle_int_low"] = sensor.ready()
                emit(dict(event="idle_drained", host_received_s=clock(), int_low=result["idle_int_low"]))
                if wake_required and result["idle_int_low"]:
                    raise RuntimeError("INT remains LOW after draining idle reports; GPIO wake cannot be verified")
                resumed = clock()
                for report in REPORTS:
                    sensor.set_report_interval(report, round(1_000_000 / config["sampling_hz"]))
                deadline = clock() + 2.
                while True:
                    sensor.poll()
                    reading = sensor.sample([1, 0, 0, 0])
                    if (reading is not None and reading.quaternion_time_s >= resumed
                            and reading.gyro_time_s >= resumed):
                        result["idle_resume_passed"] = True
                        emit(dict(event="idle_resumed", host_received_s=clock(), resume_requested_s=resumed,
                                  quaternion_time_s=reading.quaternion_time_s,
                                  gyro_time_s=reading.gyro_time_s))
                        break
                    if clock() >= deadline:
                        raise RuntimeError("Reports did not resume with new timestamps after idle")
                    sleep_fn(.001)
            except KeyboardInterrupt:
                summary["interrupted"] = True
                result["errors"].append("Interrupted")
            except Exception as exc:
                result["errors"].append(f"{type(exc).__name__}: {exc}")
            finally:
                if end is None:
                    end = clock()
                try:
                    sensor.close()
                    result["closed"] = True
                except Exception as exc:
                    result["closed"] = False
                    result["errors"].append(f"Cleanup failed: {exc}")
            result.update(product_info=sensor.product_info,
                          enabled_reports=sorted(report for report, interval in sensor.feature_intervals.items() if interval > 0),
                          acknowledged_intervals_us={str(k): v for k, v in sensor.feature_intervals.items()},
                          reports_seen=sorted(sensor.readings),
                          packets_by_channel={str(k): v for k, v in sensor.packets.items()},
                          invalid_runtime_updates=invalid,
                          wake_acknowledgements=sensor.wake_acknowledgements,
                          reports={name: (dict(tested=True, **report_metrics(sensor.reports[report], start, end))
                                          if result["stream_tested"] else
                                          dict(tested=False, count=0, rate_hz=None,
                                               max_host_gap_s=None, last_host_age_s=None))
                                   for report, name in REPORTS.items()})
            for name, metrics in result["reports"].items():
                if not metrics["tested"]:
                    continue
                if metrics["count"] < 2 or metrics["rate_hz"] < min_rate_fraction * config["sampling_hz"]:
                    result["errors"].append(f"{name}: too few/slow unique reports")
                if metrics["max_host_gap_s"] > max_gap_s:
                    result["errors"].append(f"{name}: report gap exceeds {max_gap_s}s")
                if metrics.get("finite") is False:
                    result["errors"].append(f"{name}: nonfinite values")
                norms = metrics.get("raw_quaternion_norm_range")
                if norms and (norms[0] < .9 or norms[1] > 1.1):
                    result["errors"].append("Raw quaternion norm outside 0.9–1.1")
            if invalid:
                result["errors"].append("Production driver returned invalid runtime samples")
            if (not result["errors"] and wake_required
                    and sensor.wake_acknowledgements < 1 + 3 * len(REPORTS)):
                result["errors"].append("Not all startup/idle control requests completed with GPIO wake")
            result["passed"] = not result["errors"]
            summary["cycles"].append(result)
            emit(dict(event="cycle_summary", **result))
            print(json.dumps(result, allow_nan=False), flush=True)
            if summary["interrupted"]:
                break
    summary["passed"] = len(summary["cycles"]) == cycles and all(x["passed"] for x in summary["cycles"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Read only the spi block of motors.yml")
    parser.add_argument("--wake-mode", choices=["fixed", "gpio", "cs-only"], default="gpio",
                        help="gpio: pulse PS0 and require INT; cs-only: hold PS0 GPIO high and send via CS; fixed: PS0 tied to 3.3V")
    parser.add_argument("--baudrate", type=int)
    parser.add_argument("--read-skip-bytes", type=int, choices=[0, 1, 2])
    parser.add_argument("--duration", type=float, default=10.)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--max-gap-s", type=float, default=.1)
    parser.add_argument("--min-rate-fraction", type=float, default=.8)
    parser.add_argument("--idle-seconds", type=float, default=2.)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = DEFAULT_SPI.copy() if args.config is None else yaml.safe_load(args.config.read_text())["spi"].copy()
    if args.wake_mode == "fixed":
        config["wake_pin"] = None
    elif config.get("wake_pin") is None:
        raise ValueError("GPIO wake mode requires a configured wake_pin")
    config.pop("wake_on_send", None)
    if args.wake_mode == "cs-only":
        config["wake_on_send"] = False
    for name in ("baudrate", "read_skip_bytes"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    output = args.output or Path("results/imu") / datetime.now().strftime("bno085_%Y%m%d_%H%M%S_%f")
    print(f"IMU-only test: {config}; stop other IMU/SPI users first. Output: {output}")
    print("Hold the board still; gently rotate during startup if fusion accuracy is zero.")
    result = probe(config, output, duration_s=args.duration, cycles=args.cycles,
                   max_gap_s=args.max_gap_s, min_rate_fraction=args.min_rate_fraction,
                   idle_s=args.idle_seconds)
    print(f"{'PASS' if result['passed'] else 'FAIL'}: {output / 'summary.json'}")
    return 130 if result["interrupted"] else 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
