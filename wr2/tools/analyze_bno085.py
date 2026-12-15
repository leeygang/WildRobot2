"""Independent, Mac-side acceptance of BNO085 probe artifacts.

Decode SH-2 reports independently of the candidate driver. Limits follow the
board probe; SPI startup references are WildRobot and SparkFun beginSPI.
"""

import argparse
import json
from pathlib import Path
import struct

import numpy as np


ACCEPTANCE = dict(sampling_hz=50, min_rate_hz=40., max_gap_s=.1,
                  idle_s=2., quaternion_norm_min=.9, quaternion_norm_max=1.1)
REPORTS = {2: "gyro", 8: "game_rotation_vector"}


def read_json(path):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON value: {value}")
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def firmware_identity(products):
    """Software components may arrive in separate/batched packets; reset causes vary."""
    return tuple(sorted({tuple(sorted((k, v) for k, v in product.items() if k != "reset_cause"))
                         for product in products}))


def _stamp(event, field="host_received_s"):
    value = event[field]
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ValueError(f"Invalid {field}")
    return value


def _decode(events):
    reports = {kind: [] for kind in REPORTS}
    sequences = {}
    products, features = [], []
    previous = -np.inf
    for event in events:
        if event["event"] != "packet":
            continue
        stamp = _stamp(event)
        if stamp < previous:
            raise ValueError("Packet receipt times moved backwards")
        previous = stamp
        channel = event["channel"]
        if type(channel) is not int or not 0 <= channel < 6:
            raise ValueError("Invalid SHTP channel")
        payload = bytes.fromhex(event["payload_hex"])
        if not payload:
            continue
        if channel == 2:
            if payload[0] == 0xF8:
                if len(payload) != 14 and (len(payload) < 16 or len(payload) % 16):
                    raise ValueError("Truncated product response")
                for offset in range(0, len(payload), 16):
                    if payload[offset] != 0xF8:
                        raise ValueError("Invalid batched product response")
                    fields = struct.unpack_from("<BBBBIIH", payload, offset)
                    products.append((stamp, dict(zip(
                        ("reset_cause", "software_major", "software_minor", "software_part",
                         "software_build", "software_patch"), fields[1:]))))
            if payload[0] == 0xFC:
                if len(payload) < 17:
                    raise ValueError("Truncated feature response")
                features.append((stamp, payload[1], struct.unpack_from("<I", payload, 5)[0]))
        if channel not in (3, 4):
            continue
        cursor = 0
        while cursor < len(payload):
            kind = payload[cursor]
            size = {0xFB: 5, 0xFA: 5, 2: 10, 8: 12}.get(kind)
            if size is None or cursor + size > len(payload):
                raise ValueError("Unknown or truncated sensor report")
            record = payload[cursor:cursor + size]
            cursor += size
            if kind not in REPORTS:
                continue
            sequence, accuracy = record[1], record[2] & 3
            if sequences.get(kind) == sequence:
                continue
            sequences[kind] = sequence
            count, scale = (3, 2**-9) if kind == 2 else (4, 2**-14)
            values = np.asarray(struct.unpack_from("<" + "h" * count, record, 4)) * scale
            reports[kind].append((stamp, sequence, accuracy, values))
    return reports, products, features


def _metrics(entries, start, end):
    times = np.asarray([entry[0] for entry in entries])
    result = dict(tested=True, count=len(entries), rate_hz=0.,
                  max_host_gap_s=float(np.diff(np.r_[start, times, end]).max()))
    if len(times) > 1 and times[-1] > times[0]:
        result["rate_hz"] = float((len(times) - 1) / (times[-1] - times[0]))
    if entries:
        values = np.asarray([entry[3] for entry in entries])
        result["finite"] = bool(np.isfinite(values).all())
        result["mean"] = values.mean(axis=0).tolist()
        result["std"] = values.std(axis=0).tolist()
        if values.shape[1] == 4:
            norms = np.linalg.norm(values, axis=1)
            result["raw_quaternion_norm_range"] = [float(norms.min()), float(norms.max())]
    return result


def _protocol(events, products, features, gpio, interval):
    errors = []
    requests = [e for e in events if e["event"] == "control_request"]
    sent = [e for e in events if e["event"] == "control_sent"]
    if len(requests) != 7 or len(sent) != 7:
        return ["Control requests did not all complete"]
    payloads = [bytes.fromhex(e["payload_hex"]) for e in requests]
    if payloads[0] != b"\xf9\0" or any(e["channel"] != 2 for e in requests):
        errors.append("Invalid product/control request")
    actual = []
    for payload in payloads[1:]:
        if len(payload) != 17 or payload[0] != 0xFD:
            errors.append("Invalid feature request")
            continue
        actual.append((payload[1], struct.unpack_from("<I", payload, 5)[0]))
    expected = [(2, interval), (8, interval)]
    if (len(actual) != 6 or sorted(actual[:2]) != expected
            or sorted(actual[2:4]) != [(2, 0), (8, 0)]
            or sorted(actual[4:]) != expected):
        errors.append("Enable/disable/resume feature requests differ from the profile")
    for index, request in enumerate(requests):
        stamp = _stamp(request, "host_requested_s")
        until = (_stamp(requests[index + 1], "host_requested_s")
                 if index < 6 else np.inf)
        if index == 0:
            matches = [p for p in products if stamp <= p[0] <= until]
        elif len(payloads[index]) == 17:
            kind, us = payloads[index][1], struct.unpack_from("<I", payloads[index], 5)[0]
            matches = [f for f in features if stamp <= f[0] <= until and f[1:] == (kind, us)]
        else:
            matches = []
        if not matches:
            errors.append(f"Control request {index + 1} lacks a received acknowledgement")
    if gpio:
        positions = [i for i, e in enumerate(events) if e["event"] == "control_request"] + [len(events)]
        for first, end in zip(positions, positions[1:]):
            group = events[first:end]
            checks = [e for e in group if e["event"] == "wake_check"]
            acks = [e for e in group if e["event"] == "wake_ack"]
            completed = [e for e in group if e["event"] == "control_sent"]
            if (len(checks) != 1 or len(acks) != 1 or len(completed) != 1
                    or checks[0].get("wake_low") is not True or acks[0].get("int_low") is not True
                    or completed[0].get("wake_acknowledged") is not True):
                errors.append("Missing measured GPIO wake checks/acknowledgements for a request")
    return errors


def _samples(events, reports):
    known = {kind: {r[0]: r for r in entries} for kind, entries in reports.items()}
    errors, count = [], 0
    for event in events:
        if event["event"] not in ("runtime_sample", "idle_resumed"):
            continue
        count += event["event"] == "runtime_sample"
        stamp = _stamp(event)
        qt, gt = event["quaternion_time_s"], event["gyro_time_s"]
        q, g = known[8].get(qt), known[2].get(gt)
        if (q is None or g is None or not 0 <= stamp - qt <= ACCEPTANCE["max_gap_s"]
                or not 0 <= stamp - gt <= ACCEPTANCE["max_gap_s"]):
            errors.append("Runtime/idle sample has unknown or stale report timestamps")
            continue
        norm = float(np.linalg.norm(q[3]))
        if q[2] == 0 or not .9 <= norm <= 1.1:
            errors.append("Runtime/idle sample used an invalid raw quaternion")
            continue
        if event["event"] == "idle_resumed":
            resumed = event["resume_requested_s"]
            if qt < resumed or gt < resumed:
                errors.append("Idle resumed with pre-idle reports")
        else:
            expected = q[3][[3, 0, 1, 2]] / norm
            actual = np.asarray(event["quaternion_wxyz"])
            gyro = np.asarray(event["gyro_rad_s"])
            if (actual.shape != (4,) or gyro.shape != (3,)
                    or not np.isfinite(actual).all() or not np.isfinite(gyro).all()
                    or not (np.allclose(actual, expected, atol=1e-5)
                            or np.allclose(actual, -expected, atol=1e-5))
                    or not np.allclose(gyro, g[3], atol=1e-6)):
                errors.append("Runtime sample disagrees with the raw reports")
    if not count:
        errors.append("No runtime samples recorded")
    return errors


def failure_code(errors):
    message = " ".join(errors).lower()
    for text, code in (("already in use", "OWNERSHIP"), ("cleanup", "CLEANUP"),
                       ("could not pull low", "WAKE_GPIO"), ("acknowledge spi wake", "WAKE_TIMEOUT"),
                       ("product", "PRODUCT_ID"), ("startup", "STARTUP"),
                       ("header", "FRAMING"), ("feature", "FEATURE_ACK"),
                       ("accuracy", "FUSION"), ("quaternion", "FUSION"),
                       ("idle", "IDLE_RESUME"), ("rate", "STREAM"), ("gap", "STREAM")):
        if text in message:
            return code
    return "TRACE" if errors else None


def analyze_capture(directory, expected=None):
    directory = Path(directory)
    summary = read_json(directory / "summary.json")
    events = [json.loads(line) for line in (directory / "packets.jsonl").read_text().splitlines()]
    if expected:
        for field in ("driver_sha256", "spi", "requested_cycles", "duration_per_cycle_s"):
            if summary.get(field) != expected[field]:
                raise ValueError(f"Capture {field} differs from the committed recipe/manifest")
    cycles = summary["cycles"]
    if [c["cycle"] for c in cycles] != list(range(1, len(cycles) + 1)):
        raise ValueError("Invalid cycle identities")
    if any(e.get("cycle") not in {c["cycle"] for c in cycles} for e in events):
        raise ValueError("Event belongs to an unknown cycle")
    gpio = summary["spi"].get("wake_pin") is not None and summary["spi"].get("wake_on_send", True)
    results = []
    for cycle in cycles:
        rows = [e for e in events if e["cycle"] == cycle["cycle"]]
        recorded = [e for e in rows if e["event"] == "cycle_summary"]
        if len(recorded) != 1 or {k: v for k, v in recorded[0].items() if k != "event"} != cycle:
            raise ValueError("JSONL cycle summary differs from summary.json")
        errors = list(cycle["errors"])
        if cycle.get("closed") is not True:
            errors.append("Cleanup was not confirmed")
        metrics = {name: dict(tested=False, count=0, rate_hz=None, max_host_gap_s=None)
                   for name in REPORTS.values()}
        products, raw = [], {kind: [] for kind in REPORTS}
        try:
            raw, products, features = _decode(rows)
            starts = [e for e in rows if e["event"] == "capture_started"]
            ends = [e for e in rows if e["event"] == "capture_finished"]
            if cycle["stream_tested"]:
                if len(starts) != 1 or len(ends) != 1:
                    raise ValueError("Missing measured capture boundaries")
                start, end = _stamp(starts[0]), _stamp(ends[0])
                if end - start + 1e-6 < summary["duration_per_cycle_s"]:
                    errors.append("Capture did not run for the requested duration")
                for kind, name in REPORTS.items():
                    entries = [r for r in raw[kind] if start <= r[0] <= end]
                    metric = metrics[name] = _metrics(entries, start, end)
                    logged = [e for e in rows if e["event"] == "report" and e["report"] == name]
                    if len(logged) != len(entries) or any(
                        _stamp(e) != r[0] or e["report_sequence"] != r[1]
                        or e["accuracy"] != r[2] or not np.allclose(e["values"], r[3], atol=1e-6)
                        for e, r in zip(logged, entries)
                    ):
                        errors.append(f"{name}: logged reports differ from raw unique sequences")
                    measured = cycle["reports"][name]
                    if (measured["count"] != metric["count"]
                            or not np.isclose(measured["rate_hz"], metric["rate_hz"])
                            or not np.isclose(measured["max_host_gap_s"], metric["max_host_gap_s"])):
                        errors.append(f"{name}: summary metrics differ from raw reports")
                    if metric["rate_hz"] < ACCEPTANCE["min_rate_hz"]:
                        errors.append(f"{name}: rate below 40 Hz")
                    if metric["max_host_gap_s"] > ACCEPTANCE["max_gap_s"]:
                        errors.append(f"{name}: gap exceeds 100 ms")
                    norms = metric.get("raw_quaternion_norm_range")
                    if norms and (norms[0] < .9 or norms[1] > 1.1):
                        errors.append("Raw quaternion norm outside acceptance")
                if summary["spi"]["sampling_hz"] != ACCEPTANCE["sampling_hz"]:
                    errors.append("Feature sampling target differs from 50 Hz")
                errors.extend(_protocol(rows, products, features, gpio, 20_000))
                errors.extend(_samples(rows, raw))
                if not products or cycle["product_info"] != products[0][1]:
                    errors.append("Product metadata differs from the received response")
                idle_start = [e for e in rows if e["event"] == "idle_started"]
                idle_end = [e for e in rows if e["event"] == "idle_drained"]
                resume = [e for e in rows if e["event"] == "idle_resumed"]
                if (len(idle_start) != 1 or len(idle_end) != 1 or len(resume) != 1
                        or _stamp(idle_end[0]) - _stamp(idle_start[0]) + 1e-6 < ACCEPTANCE["idle_s"]
                        or (gpio and idle_end[0].get("int_low") is not False)):
                    errors.append("Idle drain/recovery was not verified")
            elif not errors:
                errors.append("No tested stream; a startup-only capture cannot pass")
        except (ValueError, KeyError, TypeError, struct.error) as exc:
            errors.append(f"Invalid observation trace: {exc}")
        results.append(dict(cycle=cycle["cycle"], passed=not errors, stage=cycle["stage"],
                            errors=errors, failure_code=failure_code(errors), reports=metrics,
                            product_info=products[0][1] if products else None,
                            product_ids=[p[1] for p in products],
                            packets_by_channel=cycle["packets_by_channel"]))
    complete = len(results) == summary["requested_cycles"] and not summary["interrupted"]
    identities = [firmware_identity(c["product_ids"]) for c in results if c["product_ids"]]
    passed = complete and bool(results) and all(c["passed"] for c in results)
    identity_mismatch = len(set(identities)) > 1
    if identity_mismatch:
        passed = False
    return dict(passed=passed, gpio_mode=gpio, complete=complete, spi=summary["spi"],
                driver_sha256=summary["driver_sha256"], cycles=results,
                failure_code=next((c["failure_code"] for c in results if c["errors"]),
                                  "FIRMWARE_IDENTITY" if identity_mismatch else None if passed else "INCOMPLETE"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args(argv)
    result = analyze_capture(args.capture)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
