"""Attended, feet-clear WR2 standing qualification. No policy actions or walking enable."""

from collections import defaultdict, deque
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import yaml

from wr2.sim.real_world import STAND_GRACE_TICKS, stand_encoder_timeout, startup_target
from wr2.sensing.icm45686_imu import MAX_SAMPLE_GAP_S
from wr2.tools.qualify_delivery import (
    HOLD,
    RIGHT_ELBOW,
    STEPS,
    TOLERANCE,
    TRAVEL,
    check_hold,
    checked_feedback,
    finish_tick,
    position_failure,
    stroke_offset,
)
from wr2.tools.servo_setup import STABLE_READINGS, VERIFY_RETRIES
from wr2.tools.stand_feedback import MAX_TRACKING_UNITS, StandEncoderCheck, confirmed


TICKS_PER_STEP = 2  # One 0.24 degree step per 40 ms at 50 Hz.
STAND_SECONDS = 5.0


def review_return(delivery, build, c):
    """Recheck the raw short-stroke record without changing its failed verdict."""
    ticks = delivery["ticks"]
    trace = delivery["delivery_trace"]
    retries = delivery["position_retries"]
    held = delivery["held_home"]
    n = held["alignment_ticks"]
    if (
        delivery["passed"] is not False
        or not held["settled"]
        or held["joint"] != RIGHT_ELBOW
        or held["id"] != 42
        or held["max_error_units"] > TOLERANCE
        or len(retries) != VERIFY_RETRIES
        or len(ticks) != n + STEPS + HOLD * VERIFY_RETRIES
    ):
        raise ValueError("Expected a completed home hold and only return retries")
    period = c.control_period_s
    timing = build.config["timing"]
    intervals = np.diff([t["tick_s"] for t in ticks])
    samples = np.array([t["imu"]["sample_count"] for t in ticks])
    stamps = np.array([t["observation_s"] - t["imu_age_s"][0] for t in ticks])
    imu_ages = np.asarray([t["imu_age_s"] for t in ticks])
    if (
        not np.all(
            (intervals > 0) & (intervals <= period + timing["max_cycle_overrun_s"])
        )
        or not np.all(
            (imu_ages >= 0)
            & (imu_ages <= min(timing["max_imu_age_s"], MAX_SAMPLE_GAP_S))
        )
        or not np.all(np.diff(samples) > 0)
        or not np.all(np.diff(stamps) > 0)
        or not 160 <= (samples[-1] - samples[0]) / (stamps[-1] - stamps[0]) <= 240
    ):
        raise ValueError("Delivery control or IMU timing failure")

    # On the final failed check shutdown can cancel the last duplicate hold.
    # Require every motion and retry write, including their completion times.
    workers = {}
    retry_ticks = {r["tick"] for r in retries}
    for role, motors in build.boards.items():
        batches = trace[role]
        states = [t["buses"][role] for t in ticks]
        ages = np.array([s["position_age_s"] for s in states])
        health = np.array([s["health"] for s in states])
        if (
            len(batches) not in (len(ticks), len(ticks) - 1)
            or any(s["replaced_targets"] for s in states)
            or not np.all(health[:, :, 2] == 1)
            or not np.all(health[:, :, 0] < c.temperature_shutdown_c)
            or not np.all(
                (health[:, :, 1] >= c.voltage_range_v[0])
                & (health[:, :, 1] <= c.voltage_range_v[1])
            )
            or not np.all((ages >= 0) & (ages <= timing["max_position_age_s"][role]))
        ):
            raise ValueError(f"Missing delivery feedback or commands on {role}")
        start = np.asarray(delivery["start_units"][role])
        delta = np.asarray(delivery["out_units"][role]) - start
        signs = np.sign(delta)
        if any(
            abs(v) != (0 if m.name == RIGHT_ELBOW else TRAVEL)
            for m, v in zip(motors, delta)
        ):
            raise ValueError(f"Wrong delivery travel on {role}")
        tick_before = start.copy()
        if role == "upper_body":
            j = next(j for j, m in enumerate(motors) if m.name == RIGHT_ELBOW)
            if (
                motors[j].servo_id != held["id"]
                or start[j] != held["target_units"]
                or n != abs(held["alignment_start_units"] - start[j])
                or any(
                    abs(s["position_units"][j] - start[j]) > TOLERANCE
                    for s in states[n + HOLD :]
                )
            ):
                raise ValueError("Held elbow did not stay at home")
            tick_before[j] = held["alignment_start_units"]
        for i, tick in enumerate(ticks):
            step = i - n
            expected = start + signs * stroke_offset(step)
            if step < 0 and role == "upper_body":
                expected[j] += np.sign(
                    held["alignment_start_units"] - held["target_units"]
                ) * (-step - 1)
            if not np.array_equal(tick["target_units"][role], expected):
                raise ValueError(f"Unexpected target on {role}")
            if i == len(batches):
                break
            batch = batches[i]
            if (
                batch["units"] != tick["target_units"][role]
                or not 0 <= batch["finish_s"] - batch["submit_s"] <= period
            ):
                raise ValueError(f"Late or incorrect delivery on {role}")
            if i not in retry_ticks and batch["writes"] != np.count_nonzero(
                expected != tick_before
            ):
                raise ValueError(f"Partial delivery on {role}")
            tick_before = expected
        workers[role] = SimpleNamespace(delivery_trace=batches)
    backend = SimpleNamespace(build=build, workers=workers, control_period_s=period)
    holds = []
    for end in (n + HOLD, n + 2 * HOLD + TRAVEL):
        pose, failed = check_hold(
            backend,
            dict(delivery, ticks=ticks[:end], held_home=dict(held)),
            holds,
            None,
        )
        if failed:
            raise ValueError("Initial or outward delivery hold failed")
        holds.append(pose)
    if holds != delivery["settled_units"]:
        raise ValueError("Recorded delivery holds differ from feedback")
    for attempt in range(VERIFY_RETRIES + 1):
        end = n + STEPS + attempt * HOLD
        retry = retries[attempt - 1] if attempt else None
        if retry and (
            retry["hold"] != "return"
            or retry["tick"] != end - HOLD
            or retry["attempt"] != attempt
            or not failed
        ):
            raise ValueError("Inconsistent delivery retry history")
        check = dict(delivery, ticks=ticks[:end])
        # check_hold records after-readings. Compare against a separate copy.
        replay = (
            dict(retry, joints={k: dict(v) for k, v in failed.items()})
            if retry
            else None
        )
        _, failed = check_hold(backend, check, holds, replay)
        if replay != retry or any(
            max(abs(v - miss["target_units"]) for v in miss["before_units"]) > TOLERANCE
            or miss["travel_units"] != TRAVEL - TOLERANCE - 1
            for miss in failed.values()
        ):
            raise ValueError(
                "Return error exceeds one encoder count or failed settling"
            )
    if len(failed) != 1:
        raise ValueError("Expected a single one-count return shortfall")
    name, miss = next(iter(failed.items()))
    if delivery["errors"] != [position_failure(name, miss, VERIFY_RETRIES)]:
        raise ValueError("Unexpected delivery fault")
    return dict(
        joint=name, id=miss["id"], travel_units=miss["travel_units"], passed=False
    )


def delivery_evidence(root, build, bundle, *, host=None, reviewed_delivery=None):
    """Default to a strict latest pass. A named review also requires the preceding pass."""
    evidence = {}
    for path in sorted(root.glob("*/delivery.json"), reverse=True):
        previous = path.parent
        if host is None:
            prior = json.loads((previous / "bundle/manifest.json").read_text())
        else:
            manifest = json.loads((previous / "manifest.json").read_text())
            if manifest["host"] != host:
                continue
            prior = manifest["bundle"]
        delivery = json.loads(path.read_text())
        reviewing = reviewed_delivery is not None and not evidence
        if reviewing and previous.name != reviewed_delivery:
            raise ValueError(
                "--reviewed-delivery must name the latest delivery on this Pi"
            )
        if any(
            delivery.get(k) is not True
            for k in ("all_torque_enabled", "release_verified", "shutdown_complete")
        ) or (
            not reviewing
            and (
                delivery.get("passed") is not True
                or delivery.get("errors") != []
                or set(delivery["metrics"]) != set(build.boards)
            )
        ):
            raise ValueError(
                f"Delivery {previous.name} did not pass with verified release"
            )
        if prior["sha256"] != bundle.manifest["sha256"] or (
            yaml.safe_load((previous / "motors.yml").read_text()) != build.config
        ):
            raise ValueError(
                "Policy or hardware configuration changed. Repeat supported delivery"
            )
        if reviewing:
            evidence["delivery_review"] = dict(
                session=previous.name, **review_return(delivery, build, bundle.contract)
            )
            continue
        return dict(delivery_session=previous.name, **evidence)
    raise ValueError("Complete and review supported delivery before suspended standing")


def plan(backend, obs, limits, *, delivery_review=None):
    """Check the full monotone path against the model and installed electrical stops."""
    c = backend.contract
    initial = startup_target(c, obs.joint_position_rad)
    home = np.array(c.observation_home_rad, dtype=float)
    start_units = backend._target_units(initial)
    home_units = backend._target_units(home)
    # Match servo_setup and IMU zeroing: zero_unit is the measured encoder
    # position for zero joint angle. It differs from the bent-knee policy home.
    returning = np.zeros_like(home)
    zero_units = backend._target_units(returning)
    rows = {}
    for role, motors in backend.build.boards.items():
        state = backend.last_diagnostics["buses"][role]
        if np.any(state["health"][:, 2] != 0):
            raise RuntimeError(f"Expected torque off on {role}")
        for j, motor in enumerate(motors):
            name = motor.name
            i = c.actuator_names.index(name)
            raw = float(state["position_units"][j])
            start, goal = start_units[role][j], home_units[role][j]
            zero = round(motor.zero_unit)
            low, high = limits[name]
            if zero_units[role][j] != zero or not low <= zero <= high:
                raise RuntimeError(f"Calibrated zero {zero} unreachable for {name}")
            if not (
                low <= raw <= high and low <= start <= high and low <= goal <= high
            ):
                raise RuntimeError(
                    f"{name} outside installed servo limits {low}..{high}"
                )
            if abs(raw - start) > TOLERANCE:
                raise RuntimeError(
                    f"Reposition {name} closer to its legal range with power off"
                )
            if (
                delivery_review
                and name == delivery_review["joint"]
                and max(abs(raw - goal), abs(start - goal), abs(zero - goal))
                > TOLERANCE
            ):
                raise RuntimeError(
                    f"Reviewed {name} must already be within {TOLERANCE} units of standing "
                    f"target {goal}, measured {raw:g}. No torque enabled."
                )
            initial[i] = motor.radians(start, c.command_resolution_rad)
            home[i] = motor.radians(goal, c.command_resolution_rad)
            # Only holding ID 42 at home was qualified. Do not exercise a reversal.
            if name == RIGHT_ELBOW:
                if (
                    motor.servo_id != 42
                    or goal != round(motor.zero_unit)
                    or i in c.active_indices
                ):
                    raise RuntimeError(
                        "Expected inactive right elbow ID 42 at calibrated home"
                    )
            returning[i] = motor.radians(zero, c.command_resolution_rad)
            rows[name] = dict(
                id=motor.servo_id,
                measured=raw,
                start=start,
                home=goal,
                back=zero,
                return_deg=round(
                    math.degrees(abs(zero - goal) * c.command_resolution_rad), 2
                ),
                travel_deg=round(
                    math.degrees(abs(goal - start) * c.command_resolution_rad), 2
                ),
            )
    return initial, home, returning, rows


def ramp_steps(c, rows, *, returning=False):
    # Keep ToddlerBot's scaled preparation minimum, extending it for large moves.
    return TICKS_PER_STEP * max(
        math.ceil(2 * c.normalization_scale / (c.control_period_s * TICKS_PER_STEP)),
        max(
            abs(row["home"] - row["back" if returning else "start"])
            for row in rows.values()
        ),
    )


def check_stand_endpoint(backend, report, phase):
    """Use the same fresh samples as delivery. Only home permits one outlier."""
    pose, failed = check_hold(backend, report, [], None)
    tolerated = {}
    if phase in ("verify", "stand"):
        for name, miss in list(failed.items()):
            target = miss["target_units"]
            readings = miss["before_units"]
            errors = [abs(v - target) for v in readings]
            if (
                name != RIGHT_ELBOW
                and max(errors) <= MAX_TRACKING_UNITS
                and sum(e > TOLERANCE for e in errors) == 1
            ):
                tolerated[name] = readings
                del failed[name]
    return pose, failed, tolerated


def observe_home(windows, misses, phase, name, stamp, error):
    """Carry the last three distinct readings from verification into the hold."""
    window = windows[name]
    if window and stamp == window[-1][0]:
        return
    if window and stamp < window[-1][0]:
        raise RuntimeError(f"Encoder timestamp moved backwards for {name}")
    window.append((stamp, float(error)))
    if phase == "stand" and error > TOLERANCE:
        misses[name] = misses.get(name, 0) + 1
        if name == RIGHT_ELBOW:
            raise RuntimeError(
                f"{name} outside hold tolerance. Last three errors {[e for _, e in window]} units"
            )
        return sum(e > TOLERANCE for _, e in window) >= 2


def encoder_warnings(build, period, buses, phase, tick, gaps, warnings, warn=None):
    """Coalesce a run of late samples into one warning without refreshing the cache."""
    for role, motors in build.boards.items():
        limit = build.config["timing"]["max_position_age_s"][role]
        timeout = stand_encoder_timeout(limit, period)
        for motor, age in zip(motors, buses[role]["position_age_s"]):
            name = motor.name
            if not 0 <= age <= timeout:
                raise RuntimeError(f"Stale standing feedback on {role} for {name}")
            if age <= limit:
                if name in gaps:
                    gaps.pop(name)["recovered_tick"] = tick
                continue
            if name not in gaps:
                gaps[name] = dict(
                    kind="encoder_age",
                    joint=name,
                    id=motor.servo_id,
                    phase=phase,
                    tick=tick,
                    limit_s=limit,
                    first_age_s=age,
                    peak_age_s=age,
                )
                warnings.append(gaps[name])
                if warn:
                    warn(
                        f"{phase} tick {tick} — {name} (ID {motor.servo_id}) "
                        f"encoder age {age * 1000:.2f} ms, warning at {limit * 1000:g} ms. "
                        f"Continuing while polling, stop at {timeout * 1000:g} ms."
                    )
            event = gaps[name]
            event["peak_age_s"] = max(event["peak_age_s"], age)
            if tick - event["tick"] >= STAND_GRACE_TICKS:
                raise RuntimeError(f"Encoder feedback did not recover for {name}")


def check_completed_write(
    role, index, batch, period, deadline, late, warnings, warn=None
):
    """Only an actually completed write can use the cycle's overrun allowance."""
    if not batch["writes"]:
        return
    elapsed = batch["finish_s"] - batch["submit_s"]
    if not 0 <= elapsed <= deadline:
        raise RuntimeError(f"Late standing command on {role} ({elapsed * 1000:.2f} ms)")
    if elapsed <= period:
        late[role] = 0
        return
    late[role] += 1
    if late[role] > STAND_GRACE_TICKS:
        raise RuntimeError(f"Repeated late standing commands on {role}")
    warnings.append(dict(kind="late_write", bus=role, tick=index, elapsed_s=elapsed))
    if warn:
        warn(f"{role} batch {index} completed in {elapsed * 1000:.2f} ms. Continuing.")


def request_recovery(report, phase, failed, protected):
    """Restart stationary verification, never a ramp or a torque transition."""
    destination = "settle" if phase == "settle" else "verify"
    attempts = report["position_retries"]
    used = sum(a["destination"] == destination for a in attempts)
    if protected.intersection(failed) or used >= VERIFY_RETRIES:
        raise RuntimeError(
            f"Failed to settle in {phase} after {used} retries: {failed}"
        )
    attempt = dict(
        phase=phase,
        destination=destination,
        tick=len(report["ticks"]),
        attempt=used + 1,
        joints=failed,
    )
    attempts.append(attempt)
    return attempt


def preview(rows, period, steps, hold, return_steps):
    lines = [
        "SUSPENDED STANDING ONLY. Secure the torso upright. Both feet must stay clear of the floor.",
        "Support the full weight through release. Keep the head and neck fixed at home.",
        "Clear the entire limb path, stop other controllers and keep the power cutoff in reach.",
        "All 19 servos will enable torque. Targets are in encoder units.",
        "Return to measured zeros straightens both knees. Check clearance through full extension.",
        " ID  Joint                   Measured  Start  Home   Zero   To home  To zero",
    ]
    for name, row in rows.items():
        lines.append(
            f"{row['id']:3}  {name:23} {row['measured']:8.0f} {row['start']:6} {row['home']:5}"
            f" {row['back']:6} {row['travel_deg']:7.2f}° {row['return_deg']:7.2f}°"
        )
    lines.extend(
        (
            f"Move to home in {steps * period:.2f}s, return to zero in {return_steps * period:.2f}s (6 degrees/s maximum).",
            f"Late encoder readings warn for up to {STAND_GRACE_TICKS} ticks. Endpoints require fresh feedback.",
            f"Home requires two of three fresh readings within {TOLERANCE} units. "
            f"Confirmed errors above {MAX_TRACKING_UNITS} units stop motion.",
            f"Stationary targets may be resent up to {VERIFY_RETRIES} times after fresh checks.",
            f"Check home for {HOLD * period:.2f}s, then hold for {hold * period:.2f}s before returning.",
            f"ID 42 stays at home during return. Verify for {HOLD * period:.2f}s, then release torque.",
            "A fault skips the return and triggers torque release. No active balance.",
            "Type ARM to start or press Enter to cancel: ",
        )
    )
    return "\n".join(lines)


def exercise(
    backend,
    limits,
    report,
    *,
    delivery_session,
    delivery_review=None,
    confirm=input,
    warn=None,
    clock=time.monotonic,
    sleep=time.sleep,
):
    c = backend.contract
    period = c.control_period_s
    deadline = period + backend.build.config["timing"]["max_cycle_overrun_s"]
    hold = math.ceil(STAND_SECONDS / period)
    report.update(
        scope="Stage A suspended pose only. No weight bearing, balance or walking.",
        return_pose="calibrated_zero",
        delivery_session=delivery_session,
        settled_units={},
        limits=limits,
        hold_misses={},
        endpoint_outliers={},
        encoder_events=[],
        position_retries=[],
        warnings=[],
    )
    notice = ""
    if delivery_review:
        report["delivery_review"] = delivery_review
        notice = (
            f"Suspended test only. Delivery {delivery_review['session']} failed short travel "
            f"on {delivery_review['joint']}. Prior pass {delivery_session}.\n"
            f"This joint must stay within {TOLERANCE} units of standing home throughout.\n"
        )
    backend.start()
    backend.wait_ready()
    _, _, _, before = plan(
        backend, checked_feedback(backend), limits, delivery_review=delivery_review
    )
    report["preview"] = before
    steps = ramp_steps(c, before)
    return_steps = ramp_steps(c, before, returning=True)
    if (
        confirm(notice + preview(before, period, steps, hold, return_steps)).strip()
        != "ARM"
    ):
        raise RuntimeError("Cancelled before torque enable")
    obs = checked_feedback(backend)
    start, home, back, rows = plan(
        backend, obs, limits, delivery_review=delivery_review
    )
    for name, row in rows.items():
        if abs(row["measured"] - before[name]["measured"]) > TOLERANCE:
            raise RuntimeError(f"{name} moved during confirmation. No torque enabled")
    steps = ramp_steps(c, rows)
    report.update(
        joints=rows,
        ramp_ticks=steps,
        return_ticks=return_steps,
        verify_ticks=HOLD,
        hold_ticks=hold,
        return_hold_ticks=HOLD,
    )
    starts = backend._target_units(start)
    protected = {RIGHT_ELBOW}
    if delivery_review:
        protected.add(delivery_review["joint"])
    for worker in backend.workers.values():
        worker.delivery_trace = []
        worker.position_check = StandEncoderCheck(
            limits, protected, report["encoder_events"], period
        )
    backend._hold_start_pose(obs)
    report["all_torque_enabled"] = True
    ticks = report["ticks"]

    def warn_motion(kind, message, **fields):
        report["warnings"].append(
            dict(kind=kind, phase=phase, tick=len(ticks), message=message, **fields)
        )
        if warn:
            warn(message)

    previous = start
    checked = dict.fromkeys(backend.workers, 0)
    late = dict.fromkeys(backend.workers, 0)
    last_sample = None
    windows = defaultdict(lambda: deque(maxlen=STABLE_READINGS))
    gaps = {}
    stages = {
        "prepare": (start, home, steps, "verify"),
        "verify": (home, home, HOLD, "stand"),
        "stand": (home, home, hold, "return"),
        "return": (home, back, return_steps, "settle"),
        "settle": (back, back, HOLD, None),
    }
    phase, recovery = "prepare", None
    while phase:
        origin, goal, count, following = stages[phase]
        if phase == "verify":
            windows.clear()
        index = extra = 0
        while index < count:
            index += 1
            begin = clock()
            if ticks and begin - ticks[-1]["tick_s"] > deadline:
                raise RuntimeError("Standing tick deadline exceeded")
            obs = checked_feedback(backend, suspended_stand=True)
            diag = backend.last_diagnostics
            encoder_warnings(
                backend.build,
                period,
                diag["buses"],
                phase,
                len(ticks),
                gaps,
                report["warnings"],
                warn,
            )
            failed = {}
            resend = []
            # Compare encoder units to the last quantized targets actually submitted.
            prior = ticks[-1]["target_units"] if ticks else starts
            # Check every completed batch, even when two finished between observations.
            for role, worker in backend.workers.items():
                state = diag["buses"][role]
                for motor, raw, desired, age, stamp in zip(
                    worker.motors,
                    state["position_units"],
                    prior[role],
                    state["position_age_s"],
                    state["position_time_s"],
                ):
                    if (
                        delivery_review
                        and motor.name == delivery_review["joint"]
                        and abs(raw - rows[motor.name]["home"]) > TOLERANCE
                    ):
                        raise RuntimeError(
                            f"Reviewed {motor.name} left standing home tolerance"
                        )
                    low, high = limits[motor.name]
                    if not low <= raw <= high:
                        raise RuntimeError(
                            f"{motor.name} feedback outside installed limits"
                        )
                    error = abs(raw - desired)
                    if (
                        phase in ("return", "settle")
                        and motor.name == RIGHT_ELBOW
                        and error > TOLERANCE
                    ):
                        raise RuntimeError("Servo 42 moved outside the home hold")
                    if error > MAX_TRACKING_UNITS:
                        report["tracking_fault"] = dict(
                            phase=phase,
                            tick=len(ticks),
                            joint=motor.name,
                            id=motor.servo_id,
                            target_units=desired,
                            measured_units=raw,
                            error_units=error,
                            encoder_age_s=age,
                        )
                        raise RuntimeError(
                            f"{motor.name} tracking error {error:.1f} units in {phase}"
                        )
                    if motor.name in gaps:
                        # The last known position still has to satisfy the hard
                        # guards above. It cannot confirm recovery or cast a vote.
                        continue
                    if recovery and motor.name in recovery["joints"]:
                        joint = recovery["joints"][motor.name]
                        if "confirmed_s" not in joint and stamp > joint["trigger_s"]:
                            joint.update(confirmed_s=stamp, confirmed_units=raw)
                            if error > TOLERANCE:
                                joint["write_tick"] = len(ticks)
                                resend.append(motor.name)
                    if phase in ("verify", "stand"):
                        misses = report["hold_misses"].get(motor.name, 0)
                        if observe_home(
                            windows,
                            report["hold_misses"],
                            phase,
                            motor.name,
                            stamp,
                            error,
                        ):
                            failed[motor.name] = dict(
                                id=motor.servo_id,
                                target_units=desired,
                                before_errors=[e for _, e in windows[motor.name]],
                            )
                        if report["hold_misses"].get(motor.name, 0) > misses:
                            warn_motion(
                                "hold_miss",
                                f"{motor.name} (ID {motor.servo_id}) "
                                f"measured {raw:g}, target {desired}. Checking fresh feedback.",
                                joint=motor.name,
                                id=motor.servo_id,
                            )
                trace = worker.delivery_trace
                end = len(trace)
                for batch_index in range(checked[role], end):
                    check_completed_write(
                        role,
                        batch_index,
                        trace[batch_index],
                        period,
                        deadline,
                        late,
                        report["warnings"],
                        warn,
                    )
                checked[role] = end
            sample = (diag["imu"]["sample_count"], obs.time_s - diag["imu_age_s"][0])
            if last_sample is not None and (
                sample[0] <= last_sample[0] or sample[1] <= last_sample[1]
            ):
                raise RuntimeError("No fresh IMU sample during standing")
            last_sample = sample
            # Advance the shared interpolation clock regardless of small tracking errors.
            if phase in ("prepare", "return"):
                target = (
                    previous
                    if index % TICKS_PER_STEP
                    else origin + (index / count) * (goal - origin)
                )
            else:
                target = goal
            if clock() - begin > deadline:
                raise RuntimeError("Standing deadline exceeded before submission")
            if resend:
                backend.write_joint_targets(target, retry_joints=resend)
            else:
                backend.write_joint_targets(target)
            diag.update(
                phase=phase,
                tick_s=begin,
                observation_s=obs.time_s,
                tilt_rad=float(
                    np.arccos(np.clip(-obs.projected_gravity_torso[2], -1, 1))
                ),
            )
            ticks.append(diag)
            previous = target
            if phase in ("verify", "stand", "settle") and index == count and not failed:
                if gaps:
                    # Keep the existing stationary command and watchdog alive.
                    # Do not start the next motion or declare success on old data.
                    if extra >= STAND_GRACE_TICKS:
                        raise RuntimeError(
                            "Encoder feedback did not recover at end of " + phase
                        )
                    extra += 1
                    index -= 1
                    finish_tick(begin, period, deadline, clock, sleep)
                    continue
                pose, failed, tolerated = check_stand_endpoint(backend, report, phase)
                if recovery:
                    for name, joint in recovery["joints"].items():
                        if "confirmed_s" not in joint:
                            raise RuntimeError(f"No fresh retry measurement for {name}")
                        joint.update(after_units=pose[name], passed=name not in failed)
                if tolerated:
                    report["endpoint_outliers"][phase] = tolerated
                    warn_motion(
                        "endpoint_outlier",
                        f"{phase} accepted two of three readings for "
                        + ", ".join(tolerated),
                    )
                else:
                    report["endpoint_outliers"].pop(phase, None)
                report["settled_units"][phase] = pose
            if failed:
                for role, worker in backend.workers.items():
                    for j, motor in enumerate(worker.motors):
                        if motor.name in failed:
                            failed[motor.name]["trigger_s"] = diag["buses"][role][
                                "position_time_s"
                            ][j]
                recovery = request_recovery(report, phase, failed, protected)
                warn_motion(
                    "position_retry",
                    f"{phase} recovery {recovery['attempt']}/{VERIFY_RETRIES} for "
                    + ", ".join(failed),
                )
                phase = recovery["destination"]
                finish_tick(begin, period, deadline, clock, sleep)
                break
            finish_tick(begin, period, deadline, clock, sleep)
        else:
            phase, recovery = following, None


def assess(report, build, c):
    """Verify the recorded command trace and encoder results on the Pi and Mac."""
    ticks = report["ticks"]
    n = ramp_steps(c, report["joints"])
    return_steps = ramp_steps(c, report["joints"], returning=True)
    hold = math.ceil(STAND_SECONDS / c.control_period_s)
    timing = build.config["timing"]
    gaps, warnings, delayed = {}, [], []
    for i, tick in enumerate(ticks):
        encoder_warnings(
            build, c.control_period_s, tick["buses"], tick["phase"], i, gaps, warnings
        )
        delayed.append(bool(gaps))
    if gaps or warnings != [
        w for w in report["warnings"] if w["kind"] == "encoder_age"
    ]:
        raise RuntimeError("Unresolved or inconsistent standing encoder warnings")
    # A retry repeats only a stationary window. Reconstruct all attempts,
    # including any partial stand that preceded a fresh five-second hold.
    if len(report["encoder_events"]) > 1 or any(
        e["decision"] != "confirmed_in_range"
        or not confirmed(e, c.control_period_s)
        or e["joint"] in (RIGHT_ELBOW, report.get("delivery_review", {}).get("joint"))
        for e in report["encoder_events"]
    ):
        raise RuntimeError("Unresolved encoder anomaly in standing trace")
    phases = ["prepare"] * n

    def stationary(phase, duration):
        """Replay a bounded endpoint wait from the actual ages in the trace."""
        phases.extend([phase] * duration)
        for _ in range(STAND_GRACE_TICKS):
            if len(phases) > len(ticks) or not delayed[len(phases) - 1]:
                break
            phases.append(phase)
        if len(phases) > len(ticks) or delayed[len(phases) - 1]:
            raise RuntimeError(f"Missing fresh encoder feedback at end of {phase}")

    retries = {r["tick"]: r for r in report["position_retries"]}
    if len(retries) != len(report["position_retries"]) or any(
        r["destination"] not in ("verify", "settle") for r in retries.values()
    ):
        raise RuntimeError("Invalid recovery tick or destination")
    retry_writes = defaultdict(list)
    for destination in ("verify", "settle"):
        attempts = [r for r in retries.values() if r["destination"] == destination]
        if len(attempts) > VERIFY_RETRIES:
            raise RuntimeError("Too many stationary retries")
        for number, attempt in enumerate(attempts, 1):
            stationary(destination, HOLD)
            pos = attempt["tick"]
            if destination == "verify" and attempt["phase"] == "stand":
                if not 1 <= pos - len(phases) <= hold + STAND_GRACE_TICKS:
                    raise RuntimeError("Invalid interrupted hold")
                phases.extend(["stand"] * (pos - len(phases)))
            if (
                pos != len(phases)
                or attempt["phase"] != phases[-1]
                or attempt["attempt"] != number
                or not attempt["joints"]
            ):
                raise RuntimeError("Inconsistent standing recovery")
            for name, joint in attempt["joints"].items():
                if name == RIGHT_ELBOW or name == report.get("delivery_review", {}).get(
                    "joint"
                ):
                    raise RuntimeError(f"Retry on protected {name}")
                role, j = next(
                    (key, j)
                    for key, group in build.boards.items()
                    for j, m in enumerate(group)
                    if m.name == name
                )
                raw = ticks[pos - 1]["buses"][role]
                if (
                    joint["id"] != build.boards[role][j].servo_id
                    or joint["target_units"] != ticks[pos - 1]["target_units"][role][j]
                    or joint["trigger_s"] != raw["position_time_s"][j]
                    or joint["confirmed_s"] <= joint["trigger_s"]
                ):
                    raise RuntimeError(f"No fresh retry feedback for {name}")
                fresh = next(
                    (
                        i
                        for i in range(pos, min(pos + HOLD, len(ticks)))
                        if ticks[i]["buses"][role]["position_time_s"][j]
                        > joint["trigger_s"]
                        and ticks[i]["buses"][role]["position_age_s"][j]
                        <= timing["max_position_age_s"][role]
                    ),
                    None,
                )
                if fresh is None:
                    raise RuntimeError(f"Missing retry read on {name}")
                sample = ticks[fresh]["buses"][role]
                if (
                    sample["position_time_s"][j] != joint["confirmed_s"]
                    or sample["position_units"][j] != joint["confirmed_units"]
                ):
                    raise RuntimeError(f"Retry feedback differs on {name}")
                error = abs(joint["confirmed_units"] - joint["target_units"])
                if error > MAX_TRACKING_UNITS or (error > TOLERANCE) != (
                    "write_tick" in joint
                ):
                    raise RuntimeError(f"Invalid position recovery on {name}")
                if "write_tick" in joint:
                    tick = joint["write_tick"]
                    if tick != fresh:
                        raise RuntimeError("Position retry outside stationary window")
                    retry_writes[tick].append(joint["id"])
        stationary(destination, HOLD)
        if destination == "verify":
            verified = len(phases)
            stationary("stand", hold)
            home_end = len(phases)
            phases.extend(["return"] * return_steps)
    if [t["phase"] for t in ticks] != phases:
        raise RuntimeError("Incomplete suspended standing sequence")
    # Recompute the three fresh readings at each endpoint, including before
    # the five-second hold. A saved median alone cannot establish freshness.
    endpoints = (
        ("verify", verified, "home", HOLD),
        ("stand", home_end, "home", home_end - verified),
        ("settle", len(phases), "back", HOLD),
    )
    for phase, end, _, _ in endpoints:
        pose, failed, tolerated = check_stand_endpoint(
            SimpleNamespace(build=build), {"ticks": ticks[:end]}, phase
        )
        if (
            failed
            or pose != report["settled_units"][phase]
            or tolerated != report["endpoint_outliers"].get(phase, {})
        ):
            raise RuntimeError(f"Unverified standing position in {phase}")
    report["phase_ticks"] = {
        phase: sum(t["phase"] == phase for t in ticks)
        for phase in ("prepare", "verify", "stand", "return", "settle")
    }
    windows = defaultdict(lambda: deque(maxlen=STABLE_READINGS))
    misses = {}
    imu_times = np.array([t["observation_s"] - t["imu_age_s"][0] for t in ticks])
    counts = np.array([t["imu"]["sample_count"] for t in ticks])
    if np.any(np.diff(imu_times) <= 0) or np.any(np.diff(counts) <= 0):
        raise RuntimeError("Stale IMU during standing")
    report["imu_hz"] = float((counts[-1] - counts[0]) / (imu_times[-1] - imu_times[0]))
    if not 160 <= report["imu_hz"] <= 240:
        raise RuntimeError("IMU rate outside 160–240 Hz during standing")
    report["max_imu_age_s"] = max(float(max(t["imu_age_s"])) for t in ticks)
    report["max_tilt_deg"] = math.degrees(max(t["tilt_rad"] for t in ticks))
    intervals = np.diff([t["tick_s"] for t in ticks])
    report["max_tick_interval_s"] = float(intervals.max())
    if (
        not np.all(
            (intervals > 0)
            & (intervals <= c.control_period_s + timing["max_cycle_overrun_s"])
        )
        or report["max_imu_age_s"] > min(timing["max_imu_age_s"], MAX_SAMPLE_GAP_S)
        or report["max_tilt_deg"] >= math.degrees(timing["max_tilt_rad"])
    ):
        raise RuntimeError("Unsafe standing timing or tilt")
    late = dict.fromkeys(build.boards, 0)
    for role, motors in build.boards.items():
        batches = report["delivery_trace"][role]
        if len(batches) != len(ticks):
            raise RuntimeError(f"Missing standing command on {role}")
        latency = max(
            (b["finish_s"] - b["submit_s"] for b in batches if b["writes"]), default=0
        )
        write_warnings = []
        for i, batch in enumerate(batches):
            check_completed_write(
                role,
                i,
                batch,
                c.control_period_s,
                c.control_period_s + timing["max_cycle_overrun_s"],
                late,
                write_warnings,
            )
        if write_warnings != [
            w
            for w in report["warnings"]
            if w["kind"] == "late_write" and w["bus"] == role
        ]:
            raise RuntimeError(f"Inconsistent write warnings for {role}")
        commands = np.array([b["units"] for b in batches])
        if not np.array_equal(commands, [t["target_units"][role] for t in ticks]):
            raise RuntimeError(
                f"Standing targets differ from submitted commands on {role}"
            )
        rows = [report["joints"][m.name] for m in motors]
        starts = np.array([r["start"] for r in rows])
        changes = np.diff(np.vstack((starts, commands)), axis=0)
        if np.abs(changes).max() > 1:
            raise RuntimeError(f"Standing command step exceeds one unit on {role}")
        if np.any(changes[:n:TICKS_PER_STEP]) or np.any(
            changes[home_end : home_end + return_steps : TICKS_PER_STEP]
        ):
            raise RuntimeError(f"Unexpected standing command during a dwell on {role}")
        counts_by_tick = np.count_nonzero(changes, axis=1)
        retry_count = 0
        for i, batch in enumerate(batches):
            expected = tuple(
                m.servo_id for m in motors if m.servo_id in retry_writes.get(i, ())
            )
            if tuple(batch.get("retry_ids", ())) != expected or batch[
                "writes"
            ] != counts_by_tick[i] + len(expected):
                raise RuntimeError(f"Partial or unexpected standing write on {role}")
            retry_count += len(expected)
        states = [t["buses"][role] for t in ticks]
        ages = np.array([s["position_age_s"] for s in states])
        feedback = np.array([s["position_units"] for s in states])
        review = report.get("delivery_review")
        for j, motor in enumerate(motors):
            if review and review["joint"] == motor.name:
                home = motor.units(
                    c.observation_home_rad[c.actuator_names.index(motor.name)],
                    c.command_resolution_rad,
                )
                if (
                    review["id"] != motor.servo_id
                    or np.abs(feedback[:, j] - home).max() > TOLERANCE
                    or np.abs(commands[:, j] - home).max() > TOLERANCE
                ):
                    raise RuntimeError(
                        f"Reviewed {motor.name} left standing home tolerance"
                    )
        tracking = np.abs(feedback - np.vstack((starts, commands[:-1])))
        hold_tracking = tracking[verified:home_end]
        if tracking.max() > MAX_TRACKING_UNITS:
            raise RuntimeError(f"Standing tracking failed on {role}")
        for i in range(n, home_end):
            if i in retries:
                windows.clear()
            for j, motor in enumerate(motors):
                if ages[i, j] > timing["max_position_age_s"][role]:
                    continue
                if observe_home(
                    windows,
                    misses,
                    phases[i],
                    motor.name,
                    states[i]["position_time_s"][j],
                    tracking[i, j],
                ) and motor.name not in retries.get(i + 1, {}).get("joints", {}):
                    raise RuntimeError(
                        f"{motor.name} outside tolerance twice in three readings"
                    )
        zeros = [round(m.zero_unit) for m in motors]
        if not np.all(commands[home_end + return_steps :] == zeros):
            raise RuntimeError(f"Incorrect calibrated zero return on {role}")
        if not np.all(commands[n:home_end] == [r["home"] for r in rows]):
            raise RuntimeError(f"Standing target changed during a hold on {role}")
        for phase, end, key, duration in endpoints:
            goal = [r[key] for r in rows]
            if not np.all(commands[end - duration : end] == goal):
                raise RuntimeError(f"Incorrect {phase} targets on {role}")
        health = np.asarray([s["health"] for s in states])
        if (
            not np.all(health[:, :, 2] == 1)
            or health[:, :, 0].max() >= c.temperature_shutdown_c
            or health[:, :, 1].min() < c.voltage_range_v[0]
            or health[:, :, 1].max() > c.voltage_range_v[1]
        ):
            raise RuntimeError(f"Unsafe standing health on {role}")
        report["metrics"][role] = dict(
            writes=sum(b["writes"] for b in batches),
            position_retry_writes=retry_count,
            max_submit_to_finish_s=latency,
            max_encoder_age_s=float(ages.max()),
            max_tracking_error_units=float(tracking.max()),
            max_hold_error_units=float(hold_tracking.max()),
            min_voltage_v=float(health[:, :, 1].min()),
            max_temperature_c=float(health[:, :, 0].max()),
        )

    if misses != report["hold_misses"]:
        raise RuntimeError("Standing hold miss counts differ from feedback")
