"""Test ICM-45686 SPI wiring from the Mac against wrdev.local.

Use TDK's register protocol and the existing WR2 SSH/Git job transport. Run with
the board stationary; no motors, sensor fusion or robot mounting calibration.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import uuid

import numpy as np

from wr2.agents.bno085_test_loop import (
    LoopError,
    Remote,
    clean_sha,
    digest,
    publish_revision,
    read_json,
    terminate,
    write_json,
)
from wr2.sensing.icm45686 import (
    ACCEL_RANGE_G,
    DEFAULT_SPI,
    DEVICE_ID,
    DRDY,
    GRAVITY,
    GYRO_RANGE_DPS,
    Icm45686,
    ODR_HZ,
    RawImuReading,
    validate_config,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = (
    "manifest.json",
    "recipe.json",
    "probe.log",
    "summary.json",
    "samples.jsonl",
)
SOURCE_FILES = (
    "wr2/sensing/icm45686.py",
    "wr2/tools/probe_icm45686.py",
    "wr2/agents/bno085_test_loop.py",
    "wr2/tools/analyze_bno085.py",
    "pyproject.toml",
    "uv.lock",
)
CAPTURE_DTYPE = np.dtype(
    [
        ("time", "f8"),
        ("raw", "u1", (14,)),
        ("status", "u1"),
        ("irq", "i1"),
        ("accel", "f8", (3,)),
        ("gyro", "f8", (3,)),
        ("temperature", "f8"),
    ]
)


def decode_sample(row, endian):
    values = np.asarray(
        struct.unpack(
            "<7h" if endian == "little" else ">7h", bytes.fromhex(row["raw_hex"])
        )
    )
    return (
        values,
        values[:3] * (ACCEL_RANGE_G * GRAVITY / 32768),
        values[3:6] * (GYRO_RANGE_DPS * np.pi / (180 * 32768)),
        float(values[6] / 128 + 25),
    )


def metrics(rows, start, end, endian, irq_required):
    errors = []
    times = np.asarray([r["host_received_s"] for r in rows])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        errors.append("Invalid/repeated report receipt times")
    gaps = np.diff(np.r_[start, times, end])
    rate = (
        float((len(times) - 1) / (times[-1] - times[0]))
        if len(times) > 1 and times[-1] > times[0]
        else 0.0
    )
    result = dict(
        tested=True, count=len(rows), rate_hz=rate, max_host_gap_s=float(gaps.max())
    )
    if not 160 <= rate <= 240:
        errors.append(
            "Data-ready report rate outside 160–240Hz for 200Hz configuration"
        )
    if result["max_host_gap_s"] > 0.05:
        errors.append("Data-ready host gap exceeds 50ms")
    vectors = []
    for row in rows:
        values, accel, gyro, temp = decode_sample(row, endian)
        if not row["status"] & DRDY:
            errors.append("A cached sample was logged without data readiness")
        if np.any(np.abs(values[:6]) >= 32760):
            errors.append("Invalid/saturated raw sensor data")
        if (
            not np.allclose(row["acceleration_m_s2"], accel, atol=1e-7)
            or not np.allclose(row["gyro_rad_s"], gyro, atol=1e-7)
            or not np.isclose(row["temperature_c"], temp)
        ):
            errors.append("Decoded samples disagree with raw registers")
        if not -40 <= temp <= 85:
            errors.append("Temperature outside sensor operating range")
        vectors.append((accel, gyro, temp))
    if vectors:
        accel = np.asarray([v[0] for v in vectors])
        gyro = np.asarray([v[1] for v in vectors])
        norms = np.linalg.norm(accel, axis=1) / GRAVITY
        result.update(
            accel_mean_m_s2=accel.mean(axis=0).tolist(),
            gyro_mean_rad_s=gyro.mean(axis=0).tolist(),
            gyro_std_rad_s=gyro.std(axis=0).tolist(),
            gravity_norm_mean_g=float(norms.mean()),
            gravity_norm_std_g=float(norms.std()),
            temperature_range_c=[
                min(v[2] for v in vectors),
                max(v[2] for v in vectors),
            ],
        )
        if not 0.8 <= norms.mean() <= 1.2 or norms.std() > 0.1:
            errors.append(
                "Stationary acceleration is not stable near 1g; check stillness/scales/wiring"
            )
        if np.linalg.norm(gyro.mean(axis=0)) > 0.1:
            errors.append(
                "Stationary gyro bias exceeds 0.1rad/s; check stillness/configuration"
            )
    result["irq_tested"] = irq_required
    result["irq_high_fraction"] = (
        sum(r.get("irq_high") is True for r in rows) / len(rows) if rows else 0.0
    )
    if irq_required and result["irq_high_fraction"] < 0.8:
        errors.append("INT1 GPIO17 did not match at least 80% of data-ready reports")
    return result, sorted(set(errors))


def record(reading):
    return dict(
        host_received_s=reading.received_s,
        raw_hex=reading.raw.hex(),
        status=reading.status,
        irq_high=reading.irq_high,
        acceleration_m_s2=reading.acceleration.tolist(),
        gyro_rad_s=reading.angular_velocity.tolist(),
        temperature_c=reading.temperature_c,
    )


@contextmanager
def trace_acquisition(sensor, clock, emit, enabled):
    """Trace pauses >=10ms in the probe without changing sensor configuration.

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


def probe(
    config,
    output,
    duration=10.0,
    cycles=3,
    factory=Icm45686,
    clock=time.monotonic,
    sleep=time.sleep,
    diagnose_timing=False,
    verbose=True,
):
    validate_config(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(
        schema_version=1,
        sensor="ICM-45686",
        config=config,
        odr_hz=ODR_HZ,
        duration_s=duration,
        requested_cycles=cycles,
        cycles=[],
        passed=False,
        driver_sha256=digest(Path(__file__).parents[1] / "sensing/icm45686.py"),
        timestamp_basis="Pi host monotonic receipt, not sensor acquisition latency",
        diagnose_timing=diagnose_timing,
    )
    with (output / "samples.jsonl").open("x") as stream:
        for index in range(cycles):
            sensor = factory(config)
            events = []
            rows = []  # Release the previous cycle's decoded records before acquisition.
            # Numeric storage keeps the live Python object graph bounded while
            # retaining every raw report. Touch its pages before opening SPI.
            capture = np.empty(
                int(np.ceil(duration * ODR_HZ * 2)) + 1, dtype=CAPTURE_DTYPE
            )
            capture.fill(0)
            count = 0
            cycle = dict(
                cycle=index + 1,
                stage="startup",
                passed=False,
                errors=[],
                stream_tested=False,
            )

            def emit(event):
                # Keep SD-card writes and JSON encoding out of the acquisition path.
                events.append(dict(event, cycle=index + 1))

            try:
                sensor.open()
                cycle.update(
                    identity_reads=sensor.identity_reads,
                    registers=dict(sensor.registers),
                    endian=sensor.endianness,
                )
                deadline = clock() + 2
                while sensor.sample() is None:
                    if clock() >= deadline:
                        raise RuntimeError("No data-ready sample after sensor startup")
                    sleep(0.0005)
                start = clock()
                cycle.update(stage="stream", stream_tested=True, start_s=start)
                emit(dict(event="capture_started", host_received_s=start))
                with trace_acquisition(sensor, clock, emit, diagnose_timing) as sample:
                    while clock() - start < duration:
                        reading = sample()
                        if reading is not None:
                            if count == len(capture):
                                raise RuntimeError(
                                    "ICM capture exceeded bounded storage at twice the configured rate"
                                )
                            capture[count] = (
                                reading.received_s,
                                np.frombuffer(reading.raw, dtype=np.uint8),
                                reading.status,
                                -1
                                if reading.irq_high is None
                                else int(reading.irq_high),
                                reading.acceleration,
                                reading.angular_velocity,
                                reading.temperature_c,
                            )
                            count += 1
                        sleep(0.0005)
                end = clock()
                cycle["end_s"] = end
                emit(dict(event="capture_finished", host_received_s=end))
                cycle.update(stage="idle_resume")
                sensor.power(False)
                sleep(0.05)
                sensor.read(
                    0x19
                )  # Clear the last latched data-ready flag after shutdown.
                idle = clock()
                while clock() - idle < 2:
                    if sensor.read(0x19)[0] & DRDY:
                        raise RuntimeError(
                            "Data-ready flag persisted while both sensors were powered down"
                        )
                    sleep(0.005)
                cycle["idle_irq_high"] = sensor.irq()
                if (
                    config["int_pin"] is not None
                    and cycle["idle_irq_high"] is not False
                ):
                    raise RuntimeError(
                        "INT1 remained HIGH after clearing and stopping data; check GPIO17/IRQ wiring"
                    )
                resumed = clock()
                sensor.power(True)
                sleep(0.1)
                deadline = clock() + 2
                while True:
                    reading = sensor.sample()
                    if reading is not None and reading.received_s >= resumed:
                        cycle.update(
                            resume_requested_s=resumed,
                            resumed_sample=record(reading),
                            idle_resume_passed=True,
                        )
                        break
                    if clock() >= deadline:
                        raise RuntimeError(
                            "Fresh data did not resume after sensor power cycling"
                        )
                    sleep(0.0005)
            except KeyboardInterrupt:
                cycle["errors"].append("Interrupted")
                summary["interrupted"] = True
            except Exception as error:
                cycle["errors"].append(str(error))
            finally:
                try:
                    sensor.close()
                    cycle["closed"] = True
                except Exception as error:
                    cycle["closed"] = False
                    cycle["errors"].append("Cleanup failed: " + str(error))
            if cycle["stream_tested"]:
                if "end_s" not in cycle:
                    cycle["end_s"] = clock()
                    emit(
                        dict(
                            event="capture_finished",
                            host_received_s=cycle["end_s"],
                            complete=False,
                        )
                    )
                # Allocate dictionaries/vector lists only after SPI is closed.
                rows = [
                    record(
                        RawImuReading(
                            entry["accel"],
                            entry["gyro"],
                            float(entry["temperature"]),
                            float(entry["time"]),
                            entry["raw"].tobytes(),
                            int(entry["status"]),
                            None if entry["irq"] < 0 else bool(entry["irq"]),
                        )
                    )
                    for entry in capture[:count]
                ]
                cycle["metrics"], failures = metrics(
                    rows,
                    cycle["start_s"],
                    cycle["end_s"],
                    cycle["endian"],
                    config["int_pin"] is not None,
                )
                cycle["errors"].extend(failures)
                events.extend(
                    dict(event="sample", cycle=index + 1, **row) for row in rows
                )
                events.sort(
                    key=lambda event: event.get(
                        "host_received_s", event.get("end_s", 0.0)
                    )
                )
            if not cycle["stream_tested"]:
                cycle["metrics"] = dict(
                    tested=False,
                    count=0,
                    rate_hz=None,
                    max_host_gap_s=None,
                    irq_tested=False,
                )
            cycle["passed"] = not cycle["errors"]
            summary["cycles"].append(cycle)
            emit(dict(event="cycle_summary", **cycle))
            for event in events:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
            if verbose:
                print(json.dumps(cycle, allow_nan=False), flush=True)
            if summary.get("interrupted"):
                break
    summary["passed"] = len(summary["cycles"]) == cycles and all(
        c["passed"] for c in summary["cycles"]
    )
    write_json(output / "summary.json", summary)
    return summary


def analyze(output, expected=None):
    output = Path(output)
    summary = read_json(output / "summary.json")
    events = [
        json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()
    ]
    if expected and any(
        summary[k] != expected[k]
        for k in ("config", "driver_sha256", "duration_s", "requested_cycles")
    ):
        raise LoopError(
            "ICM capture configuration/source differs from the deployed manifest"
        )
    if expected and summary.get("diagnose_timing", False) != expected.get(
        "diagnose_timing", False
    ):
        raise LoopError("ICM timing diagnostic differs from the deployed manifest")
    results = []
    for cycle in summary["cycles"]:
        rows = [e for e in events if e["cycle"] == cycle["cycle"]]
        logged = [e for e in rows if e["event"] == "cycle_summary"]
        if (
            len(logged) != 1
            or {k: v for k, v in logged[0].items() if k != "event"} != cycle
        ):
            raise LoopError("ICM JSONL summary differs from summary.json")
        errors = list(cycle["errors"])
        if cycle["stream_tested"]:
            samples = [e for e in rows if e["event"] == "sample"]
            measured, failures = metrics(
                samples,
                cycle["start_s"],
                cycle["end_s"],
                cycle["endian"],
                summary["config"]["int_pin"] is not None,
            )
            errors.extend(failures)
            if (
                measured["count"] != cycle["metrics"]["count"]
                or not np.isclose(measured["rate_hz"], cycle["metrics"]["rate_hz"])
                or not np.isclose(
                    measured["max_host_gap_s"], cycle["metrics"]["max_host_gap_s"]
                )
            ):
                errors.append("Summary metrics differ from raw samples")
            starts = [e for e in rows if e["event"] == "capture_started"]
            ends = [e for e in rows if e["event"] == "capture_finished"]
            if (
                len(starts) != 1
                or len(ends) != 1
                or starts[0]["host_received_s"] != cycle["start_s"]
                or ends[0]["host_received_s"] != cycle["end_s"]
                or cycle["end_s"] - cycle["start_s"] + 1e-6 < summary["duration_s"]
            ):
                errors.append(
                    "Measured capture boundaries differ from the requested window"
                )
            if cycle["identity_reads"] != [DEVICE_ID] * 9 or any(
                k not in cycle["registers"] or cycle["registers"][k] & mask != v
                for k, (v, mask) in {
                    "0x1b": (0x28, 0x7F),
                    "0x1c": (0x18, 0xFF),
                    "0x18": (0x03, 0x07),
                    "0x16": (0x04, 0xFF),
                    "0x10": (0x0F, 0x0F),
                }.items()
            ):
                errors.append("Identity/configuration readback is invalid")
            if (
                not cycle.get("idle_resume_passed")
                or cycle["resumed_sample"]["host_received_s"]
                < cycle["resume_requested_s"]
                or not cycle["resumed_sample"]["status"] & DRDY
            ):
                errors.append("Missing fresh idle-resume data")
            else:
                resumed = cycle["resumed_sample"]
                values, accel, gyro, temp = decode_sample(resumed, cycle["endian"])
                if (
                    np.any(np.abs(values[:6]) >= 32760)
                    or not 0.8 <= np.linalg.norm(accel) / GRAVITY <= 1.2
                    or np.linalg.norm(gyro) > 0.1
                    or not -40 <= temp <= 85
                    or not np.allclose(resumed["acceleration_m_s2"], accel, atol=1e-7)
                    or not np.allclose(resumed["gyro_rad_s"], gyro, atol=1e-7)
                    or not np.isclose(resumed["temperature_c"], temp)
                ):
                    errors.append(
                        "Resumed data is invalid or disagrees with raw registers"
                    )
            if (
                summary["config"]["int_pin"] is not None
                and cycle.get("idle_irq_high") is not False
            ):
                errors.append("INT1 did not clear during idle")
        else:
            measured = dict(tested=False, count=0, rate_hz=None, max_host_gap_s=None)
            if not errors:
                errors.append("Untested stream cannot pass")
        if not cycle["closed"]:
            errors.append("Cleanup unconfirmed")
        results.append(
            dict(
                cycle=cycle["cycle"],
                passed=not errors,
                errors=sorted(set(errors)),
                metrics=measured,
            )
        )
        if summary.get("diagnose_timing"):
            results[-1]["timing_events"] = [
                dict(
                    e,
                    capture_begin_s=e["begin_s"] - cycle["start_s"],
                    capture_end_s=e["end_s"] - cycle["start_s"],
                )
                for e in rows
                if e["event"] == "timing"
            ]
    return dict(
        passed=bool(results)
        and len(results) == summary["requested_cycles"]
        and all(c["passed"] for c in results),
        sensor="ICM-45686",
        config=summary["config"],
        cycles=results,
    )


def remote_job(attempt):
    attempt = Path(attempt)
    value = read_json(attempt / "recipe.json")
    manifest = read_json(attempt / "manifest.json")
    config = value["config"]
    validate_config(config)
    job = dict(
        status="running",
        pid=os.getpid(),
        git_sha=manifest["git_sha"],
        session_id=manifest["session_id"],
        attempt_id=manifest["attempt_id"],
        recipe=value,
    )
    write_json(attempt / "job.json", job)
    try:
        if any(
            digest(REPO_ROOT / name) != sha
            for name, sha in manifest["source_hashes"].items()
        ):
            raise LoopError("ICM Pi source hash mismatch")
        owner = subprocess.run(
            ["fuser", "/dev/spidev0.0"], capture_output=True, text=True
        )
        if owner.returncode != 1:
            raise LoopError(
                "SPI0 CE0 is busy or cannot be checked: " + owner.stdout + owner.stderr
            )
        command = [
            sys.executable,
            "-m",
            "wr2.tools.probe_icm45686",
            "local",
            "--output",
            str(attempt / "capture"),
            "--duration",
            str(value["duration_s"]),
            "--cycles",
            str(value["cycles"]),
            "--spi-mode",
            str(config["mode"]),
            "--baudrate",
            str(config["baudrate"]),
        ]
        if config["int_pin"] is None:
            command.append("--no-int")
        if value.get("diagnose_timing"):
            command.append("--diagnose-timing")
        with (attempt / "probe.log").open("wb") as log:
            process = subprocess.Popen(
                command, cwd=REPO_ROOT, stdout=log, stderr=log, start_new_session=True
            )
            deadline = (
                time.monotonic() + value["cycles"] * (value["duration_s"] + 20) + 10
            )
            while process.poll() is None:
                if (attempt / "stop.request").exists() or time.monotonic() >= deadline:
                    job["status"] = (
                        "stopped"
                        if (attempt / "stop.request").exists()
                        else "timed_out"
                    )
                    terminate(process)
                    break
                time.sleep(0.2)
            job["exit_code"] = process.wait()
        if job["status"] == "running":
            job["status"] = "completed"
        for name in ("summary.json", "samples.jsonl"):
            if (attempt / "capture" / name).exists():
                (attempt / "capture" / name).replace(attempt / name)
    except Exception as error:
        job.update(status="infrastructure_error", error=str(error))
    job["artifact_hashes"] = {
        name: digest(attempt / name) for name in ARTIFACTS if (attempt / name).exists()
    }
    write_json(attempt / "job.json", job)
    return 0


def run_remote(output, state):
    remote = Remote(**state["connection"])

    def save(status):
        state["status"] = status
        write_json(output / "state.json", state)
        print(f"{state['session_id']}: {status}", flush=True)

    try:
        save("preflight")
        facts = remote.preflight()
        if not all(facts.get(k) for k in ("uv", "spi", "access", "fuser", "git")):
            raise LoopError("Pi prerequisites unavailable: " + json.dumps(facts))
        if state["job_state"] == "planned":
            save("publishing")
            publish_revision(
                Path(state["worktree"]),
                state["git_sha"],
                state["branch"],
                output / "git_push.log",
            )
            save("syncing")
            if (
                remote.prepare(
                    state["source"],
                    state["branch"],
                    read_json(output / "manifest.json"),
                )
                != state["git_sha"]
            ):
                raise LoopError(
                    "ICM Git deployment differs from the validated revision"
                )
            state["job_state"] = "submitted"
            save("running")
        remote.launch(
            state["source"],
            state["remote_attempt"],
            output,
            module="wr2.tools.probe_icm45686",
        )
        job = remote.wait(
            state["remote_attempt"],
            state["recipe"]["cycles"] * (state["recipe"]["duration_s"] + 20) + 40,
        )
        save("collecting")
        manifest = read_json(output / "manifest.json")
        if (
            any(
                job.get(k) != manifest[k]
                for k in ("git_sha", "session_id", "attempt_id")
            )
            or job["recipe"] != state["recipe"]
        ):
            raise LoopError("ICM remote completion record has a different identity")
        temporary = output / "download"
        temporary.mkdir(exist_ok=True)
        for name, sha in job.get("artifact_hashes", {}).items():
            if name not in ARTIFACTS:
                raise LoopError("Unexpected ICM artifact")
            remote.copy(
                temporary / name, state["remote_attempt"] + "/" + name, download=True
            )
            if digest(temporary / name) != sha:
                raise LoopError("ICM artifact hash mismatch: " + name)
        for name in ("manifest.json", "recipe.json"):
            if (temporary / name).exists() and read_json(temporary / name) != read_json(
                output / name
            ):
                raise LoopError("ICM artifact manifest/recipe differs")
        for path in temporary.iterdir():
            path.replace(output / path.name)
        temporary.rmdir()
        write_json(output / "job.json", job)
        if (
            job["status"] != "completed"
            or job.get("exit_code") not in (0, 1)
            or set(job["artifact_hashes"]) != set(ARTIFACTS)
        ):
            raise LoopError("ICM job interrupted/incomplete: " + json.dumps(job))
        save("analyzing")
        result = analyze(output, manifest["expected_capture"])
        write_json(output / "analysis.json", result)
        state["job_state"] = "completed"
        save("passed" if result["passed"] else "failed")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    except KeyboardInterrupt:
        if state["job_state"] == "submitted":
            try:
                remote.stop(state["remote_attempt"])
            except Exception:
                pass
        save("stopped")
        return 130
    except Exception as error:
        state["error"] = str(error)
        save("infrastructure_error")
        print(str(error), file=sys.stderr)
        return 4


def latest():
    candidates = list((REPO_ROOT / "results/imu/icm45686").glob("*/state.json"))
    if not candidates:
        raise LoopError("No ICM-45686 remote test exists")
    return max(candidates, key=lambda path: path.stat().st_mtime).parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=("run", "local", "resume", "status", "_remote-job"),
        default="run",
    )
    parser.add_argument("--host", default="wrdev.local")
    parser.add_argument("--user", default="leeygang")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--remote-repo", default="/home/leeygang/projects/WildRobot2")
    parser.add_argument("--spi-mode", type=int, choices=(0, 3), default=3)
    parser.add_argument("--baudrate", type=int, default=1_000_000)
    parser.add_argument(
        "--no-int",
        action="store_true",
        help="Explicitly omit the optional INT1 wiring check",
    )
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument(
        "--diagnose-timing",
        action="store_true",
        help="Trace >=10ms SPI/poll/GC pauses and thread CPU time; keep all gates",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--attempt", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.command == "_remote-job":
            return remote_job(args.attempt)
        if args.command in ("resume", "status"):
            output = latest() if args.latest else args.output
            if output is None:
                raise LoopError("Select --latest or --output")
            state = read_json(output / "state.json")
            if args.command == "status":
                print(json.dumps(state, indent=2))
                return 0
            return run_remote(output, state)
        config = dict(
            DEFAULT_SPI,
            mode=args.spi_mode,
            baudrate=args.baudrate,
            int_pin=None if args.no_int else 17,
        )
        validate_config(config)
        if (
            not np.isfinite(args.duration)
            or not 1 <= args.duration <= 60
            or not 1 <= args.cycles <= 3
        ):
            raise LoopError("Use a 1–60s capture and 1–3 cycles")
        if args.command == "local":
            if args.output is None:
                raise LoopError("Local capture requires --output")
            result = probe(
                config,
                args.output,
                args.duration,
                args.cycles,
                diagnose_timing=args.diagnose_timing,
            )
            return 130 if result.get("interrupted") else 0 if result["passed"] else 1
        connection = dict(
            host=args.host, user=args.user, port=args.port, repository=args.remote_repo
        )
        Remote(**connection)
        sha = clean_sha(REPO_ROOT)
        value = dict(config=config, duration_s=args.duration, cycles=args.cycles)
        if args.diagnose_timing:
            value["diagnose_timing"] = True
        if args.dry_run:
            print(
                json.dumps(
                    dict(
                        connection=connection,
                        git_sha=sha,
                        recipe=value,
                        sensor="ICM-45686",
                    ),
                    indent=2,
                )
            )
            return 0
        identity = f"icm45686_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        output = (
            args.output or REPO_ROOT / "results/imu/icm45686" / identity
        ).resolve()
        output.mkdir(parents=True, exist_ok=False)
        worktree = REPO_ROOT / ".worktrees/icm45686" / identity
        branch = "imu-loop/" + identity
        from wr2.agents.bno085_test_loop import git

        git(REPO_ROOT, "worktree", "add", "-b", branch, str(worktree), sha)
        remote_root = args.remote_repo + "/results/imu/icm45686/" + identity
        manifest = dict(
            session_id=identity,
            attempt_id="capture",
            git_sha=sha,
            source_hashes={name: digest(worktree / name) for name in SOURCE_FILES},
            expected_capture=dict(
                config=config,
                driver_sha256=digest(worktree / "wr2/sensing/icm45686.py"),
                duration_s=args.duration,
                requested_cycles=args.cycles,
                diagnose_timing=args.diagnose_timing,
            ),
        )
        write_json(output / "manifest.json", manifest)
        write_json(output / "recipe.json", value)
        state = dict(
            session_id=identity,
            connection=connection,
            worktree=str(worktree),
            branch=branch,
            git_sha=sha,
            recipe=value,
            job_state="planned",
            source=remote_root + "/source/" + sha,
            remote_attempt=remote_root + "/capture",
        )
        return run_remote(output, state)
    except (LoopError, ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
