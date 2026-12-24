"""Paired installed-elbow diagnostic for qualify_runtime --elbows."""

from dataclasses import replace
from statistics import median, pstdev
import time

import numpy as np

from wr2.tools.qualify_delivery import HOLD, TOLERANCE, checked_feedback, finish_tick
from wr2.tools.servo_setup import STABLE_READINGS


ELBOWS = (("left_elbow_pitch", 32), ("right_elbow_pitch", 42))
AMPLITUDES = (10, 20, 30)
REPEATS = 5
# Positive strokes reproduce the mirrored raw-unit directions of the delivery test.
MIRROR = np.array([1, -1])


def elbow_build(build):
    """Limit both torque activation and cleanup to the two known IDs."""
    upper = {m.name: m for m in build.boards["upper_body"]}
    for name, sid in ELBOWS:
        if name not in upper or upper[name].servo_id != sid:
            raise ValueError(f"Expected {name} on upper_body ID {sid}")
    return replace(
        build, boards={"upper_body": tuple(upper[name] for name, _ in ELBOWS)}
    )


def profile():
    """Offsets from calibrated zero, one raw unit per 20 ms, with 1 s holds."""
    offsets = [0] * HOLD
    strokes = []
    for amplitude in AMPLITUDES:
        for repeat in range(1, REPEATS + 1):
            for sign in (1, -1):
                begin = len(offsets)
                offsets.extend(sign * k for k in range(1, amplitude + 1))
                offsets.extend([sign * amplitude] * HOLD)
                turn = len(offsets)
                offsets.extend(sign * k for k in reversed(range(amplitude)))
                offsets.extend([0] * HOLD)
                strokes.append((sign * amplitude, repeat, begin, turn, len(offsets)))
    return np.asarray(offsets), strokes


def check_pose(backend, limits):
    worker = backend.workers["upper_body"]
    state = backend.last_diagnostics["buses"]["upper_body"]
    if np.any(state["health"][:, 2] != 0):
        raise RuntimeError("Both elbows must start with torque off")
    c = backend.contract
    centers = []
    for j, motor in enumerate(worker.motors):
        i = c.actuator_names.index(motor.name)
        lo, hi = motor.unit_limits(
            c.command_resolution_rad, c.lower_rad[i], c.upper_rad[i]
        )
        low, high = limits[motor.name]
        zero = round(motor.zero_unit)
        if zero - max(AMPLITUDES) < max(low, lo) or zero + max(AMPLITUDES) > min(
            high, hi
        ):
            raise RuntimeError(f"Insufficient travel for {motor.name}")
        raw = state["position_units"][j]
        if abs(raw - zero) > TOLERANCE:
            raise RuntimeError(
                f"With power off, position {motor.name} near {zero} (currently {raw:g})"
            )
        centers.append(zero)
    return np.asarray(centers)


def settled(samples, end, j):
    # Same three independent encoder observations as the delivery check.
    readings = {}
    for row in samples[end - HOLD : end][::-1]:
        readings[row[1 + j]] = row[3 + j]
        if len(readings) == STABLE_READINGS:
            return list(readings.values())
    raise RuntimeError(f"Insufficient fresh readings for ID {ELBOWS[j][1]}")


def exercise(
    backend, limits, report, confirm=input, clock=time.monotonic, sleep=time.sleep
):
    c = backend.contract
    if set(backend.workers) != {"upper_body"}:
        raise RuntimeError("Elbow test must own only the upper-body bus")
    worker = backend.workers["upper_body"]
    if tuple((m.name, m.servo_id) for m in worker.motors) != ELBOWS:
        raise RuntimeError("Elbow test requires only IDs 32 and 42")
    backend.start()
    backend.wait_ready()
    preview = check_pose(backend, limits)
    if (
        confirm(
            "ELBOW TEST ONLY. Secure torso and both upper arms equally. Keep forearms free.\n"
            "Check 10 degrees of clearance each way from zero and keep the cutoff in reach.\n"
            f"IDs 32 and 42 will move ±2.4°, ±4.8°, ±7.2° from zeros {preview.tolist()}.\n"
            "Five repeats per direction, about 85 seconds. Stay clear through torque release.\n"
            "Type ARM to start or press Enter to cancel: "
        ).strip()
        != "ARM"
    ):
        raise RuntimeError("Cancelled before torque enable")

    offsets, strokes = profile()
    # Compact numeric storage keeps the acquisition loop independent of JSON work.
    samples = np.zeros((len(offsets) + TOLERANCE, 14))
    report["sample_fields"] = [
        "tick_s",
        "left_s",
        "right_s",
        "left_units",
        "right_units",
        "left_target",
        "right_target",
        "left_V",
        "right_V",
        "left_C",
        "right_C",
        "left_age_s",
        "right_age_s",
        "imu_age_s",
    ]
    report["samples"] = samples[:0]
    report["strokes"] = []
    report["centers"] = preview.tolist()
    report["ids"] = [sid for _, sid in ELBOWS]
    report["scope"] = (
        "Paired elbow diagnostic only. Full delivery and standing remain separate."
    )
    period = c.control_period_s
    deadline = period + backend.build.config["timing"]["max_cycle_overrun_s"]
    initial = checked_feedback(backend)
    centers = check_pose(backend, limits)
    state = backend.last_diagnostics["buses"]["upper_body"]
    delta = state["position_units"] - centers
    alignment = centers + np.sign(delta) * np.maximum(
        0, abs(delta) - np.arange(1, TOLERANCE + 1)[:, None]
    )
    targets = np.vstack((alignment, centers + offsets[:, None] * MIRROR))
    ends = {HOLD + TOLERANCE}
    ends.update(t + TOLERANCE for _, _, _, turn, end in strokes for t in (turn, end))
    indices = [c.actuator_names.index(name) for name, _ in ELBOWS]
    q = np.asarray(c.observation_home_rad, dtype=float).copy()
    worker.delivery_trace = []
    backend._hold_start_pose(initial)
    report["all_torque_enabled"] = True
    for k, target in enumerate(targets):
        begin = clock()
        if k and begin - samples[k - 1, 0] > deadline:
            raise RuntimeError(
                f"Elbow tick {k} took {(begin - samples[k - 1, 0]) * 1000:.2f} ms between starts (limit {deadline * 1000:g} ms)"
            )
        checked_feedback(backend)
        diag = backend.last_diagnostics
        state = diag["buses"]["upper_body"]
        raw = state["position_units"]
        if np.any(abs(raw - centers) > max(AMPLITUDES) + TOLERANCE) or np.any(
            abs(raw - target) > min(AMPLITUDES) + TOLERANCE
        ):
            raise RuntimeError("Elbow outside movement or tracking envelope")
        for j, motor in enumerate(worker.motors):
            q[indices[j]] = motor.radians(target[j], c.command_resolution_rad)
        if clock() - begin > deadline:
            raise RuntimeError("Elbow deadline exceeded before submission")
        backend.write_joint_targets(q)
        samples[k] = (
            begin,
            *state["position_time_s"],
            *raw,
            *target,
            *state["health"][:, 1],
            *state["health"][:, 0],
            *state["position_age_s"],
            max(diag["imu_age_s"]),
        )
        report["samples"] = samples[: k + 1]
        if k + 1 in ends:
            for j, motor in enumerate(worker.motors):
                values = settled(samples, k + 1, j)
                if max(abs(v - target[j]) for v in values) > TOLERANCE:
                    raise RuntimeError(
                        f"ID {motor.servo_id} failed to settle at {target[j]:g}. Readings {values}"
                    )
        finish_tick(begin, period, deadline, clock, sleep)


def response_ms(samples, batches, start, end, j, origin, sign):
    """First two-count response confirmed by the next distinct encoder report."""
    sent = batches[start]["finish_s"]
    first = last = None
    for row in samples[start:end]:
        stamp = row[j + 1]
        if stamp <= sent or stamp == last:
            continue
        last = stamp
        if sign * (row[j + 3] - origin) < 2:
            first = None
        elif first is None:
            first = stamp
        else:
            return float((first - sent) * 1000)
    return None


def assess(backend, report):
    worker = backend.workers["upper_body"]
    trace = worker.delivery_trace
    samples = report["samples"]
    if not len(samples):
        return
    offsets, schedule = profile()
    complete = len(samples) == TOLERANCE + len(offsets)
    report["completed_ticks"] = len(samples)
    report["planned_ticks"] = TOLERANCE + len(offsets)
    # A skipped batch would misalign the command timestamps with position data.
    count = min(len(trace), len(samples))
    if (
        worker.replaced_targets
        or (complete and len(trace) != len(samples))
        or (
            count
            and not np.array_equal(
                [batch["units"] for batch in trace[:count]], samples[:count, 5:7]
            )
        )
    ):
        report["errors"].append("Incomplete or mismatched elbow commands")
        return
    period = backend.control_period_s
    if any(b["writes"] and b["finish_s"] - b["submit_s"] > period for b in trace):
        report["errors"].append("Elbow delivery exceeded one control period")
    if complete:
        for idx in range(TOLERANCE + 1, len(trace)):
            expected = (
                2 if offsets[idx - TOLERANCE] != offsets[idx - TOLERANCE - 1] else 0
            )
            if trace[idx]["writes"] != expected:
                report["errors"].append(f"Unexpected write count at elbow tick {idx}")
                break
    report["max_position_age_ms"] = float(1000 * np.max(samples[:, 11:13]))
    report["max_imu_age_ms"] = float(1000 * np.max(samples[:, -1]))
    for signed, repeat, start, turn, end in schedule:
        start, turn, end = (k + TOLERANCE for k in (start, turn, end))
        if end > min(len(samples), len(trace)):
            break
        for j, (_, sid) in enumerate(ELBOWS):
            home, out, back = (
                float(median(settled(samples, k, j))) for k in (start, turn, end)
            )
            sign = int(np.sign(signed) * MIRROR[j])
            travel, returned = sign * (out - home), sign * (out - back)
            report["strokes"].append(
                dict(
                    id=sid,
                    repeat=repeat,
                    offset_units=int(signed * MIRROR[j]),
                    start_units=home,
                    out_units=out,
                    back_units=back,
                    out_travel=travel,
                    return_travel=returned,
                    out_error=out - samples[turn - 1, 5 + j],
                    return_error=back - samples[end - 1, 5 + j],
                    out_response_ms=response_ms(
                        samples, trace, start, turn, j, home, sign
                    ),
                    return_response_ms=response_ms(
                        samples, trace, turn, end, j, out, -sign
                    ),
                    passed=min(travel, returned) >= abs(signed) - TOLERANCE,
                )
            )
    for _, sid in ELBOWS:
        for amplitude in AMPLITUDES:
            trials = [
                r
                for r in report["strokes"]
                if r["id"] == sid and abs(r["offset_units"]) == amplitude
            ]
            if len(trials) != 2 * REPEATS:
                continue
            groups = {
                sign: [r for r in trials if r["offset_units"] == sign * amplitude]
                for sign in (1, -1)
            }
            for sign, group in groups.items():
                latencies = [
                    r[key]
                    for r in group
                    for key in ("out_response_ms", "return_response_ms")
                    if r[key] is not None
                ]
                report["metrics"][f"{sid}/{sign * amplitude:+d}"] = dict(
                    passed=sum(r["passed"] for r in group),
                    trials=len(group),
                    median_out=median(r["out_travel"] for r in group),
                    median_return=median(r["return_travel"] for r in group),
                    median_abs_endpoint_error=median(
                        abs(r["out_error"]) for r in group
                    ),
                    median_response_ms=median(latencies) if latencies else None,
                    responses=len(latencies),
                    repeatability_std_units=pstdev(r["out_units"] for r in group),
                )
            # Compare the same center command after approaching from opposite sides.
            widths = [
                a["back_units"] - b["back_units"] for a, b in zip(groups[1], groups[-1])
            ]
            report["metrics"][f"{sid}/±{amplitude}"] = {
                "median_abs_center_hysteresis_units": median(map(abs, widths))
            }
    failures = sum(not r["passed"] for r in report["strokes"])
    if failures:
        report["errors"].append(
            f"{failures} elbow strokes below minimum measured travel"
        )
    if not complete or len(report["strokes"]) != len(ELBOWS) * 2 * REPEATS * len(
        AMPLITUDES
    ):
        report["errors"].append("Elbow comparison incomplete")
