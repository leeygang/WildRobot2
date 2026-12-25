"""Attended, feet-clear WR2 standing qualification. No policy actions or walking enable."""

import json
import math
import time
from types import SimpleNamespace

import numpy as np
import yaml

from wr2.sim.real_world import startup_target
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
from wr2.tools.servo_setup import VERIFY_RETRIES


# Keep the existing 3.6-degree standing limit independent of future diagnostic strokes.
MAX_TRACKING_UNITS = 15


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
    returning = initial.copy()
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
            low, high = limits[name]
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
                and (abs(raw - goal) > TOLERANCE or abs(start - goal) > TOLERANCE)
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
                returning[i] = home[i]
            else:
                returning[i] = initial[i]
            rows[name] = dict(
                id=motor.servo_id,
                measured=raw,
                start=start,
                home=goal,
                back=goal if name == RIGHT_ELBOW else start,
                travel_deg=round(
                    math.degrees(abs(goal - start) * c.command_resolution_rad), 2
                ),
            )
    return initial, home, returning, rows


def ramp_steps(c, rows):
    # ToddlerBot stand preparation, extended to the one-unit/tick speed tested on WR2.
    return max(
        math.ceil(2 * c.normalization_scale / c.control_period_s),
        max(abs(row["home"] - row["start"]) for row in rows.values()),
    )


def preview(rows, period, steps, hold):
    lines = [
        "SUSPENDED STANDING ONLY. Secure the torso upright. Both feet must stay clear of the floor.",
        "Support the full weight through release. Keep the head and neck fixed at home.",
        "Clear the entire limb path, stop other controllers and keep the power cutoff in reach.",
        "All 19 servos will enable torque. Targets are in encoder units.",
        " ID  Joint                   Measured  Start  Home  Return  Travel",
    ]
    for name, row in rows.items():
        lines.append(
            f"{row['id']:3}  {name:23} {row['measured']:8.0f} {row['start']:6} {row['home']:5}"
            f" {row['back']:7} {row['travel_deg']:6.2f} deg"
        )
    lines.extend(
        (
            f"Move to home in {steps * period:.2f}s, hold {hold * period:.2f}s, return in {steps * period:.2f}s.",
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
    clock=time.monotonic,
    sleep=time.sleep,
):
    c = backend.contract
    period = c.control_period_s
    deadline = period + backend.build.config["timing"]["max_cycle_overrun_s"]
    hold = math.ceil(5 * c.normalization_scale / period)
    report.update(
        scope="Stage A suspended pose only. No weight bearing, balance or walking.",
        delivery_session=delivery_session,
        settled_units={},
        limits=limits,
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
    if confirm(notice + preview(before, period, steps, hold)).strip() != "ARM":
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
        joints=rows, ramp_ticks=steps, hold_ticks=hold, return_hold_ticks=HOLD
    )
    for worker in backend.workers.values():
        worker.delivery_trace = []
    backend._hold_start_pose(obs)
    report["all_torque_enabled"] = True
    ticks = report["ticks"]
    previous = start
    elbow = c.actuator_names.index(RIGHT_ELBOW)
    checked = dict.fromkeys(backend.workers, 0)
    last_sample = None
    for phase, origin, goal, count in (
        ("prepare", start, home, steps),
        ("stand", home, home, hold),
        ("return", home, back, steps),
        ("settle", back, back, HOLD),
    ):
        for index in range(count):
            begin = clock()
            if ticks and begin - ticks[-1]["tick_s"] > deadline:
                raise RuntimeError("Standing tick deadline exceeded")
            obs = checked_feedback(backend)
            diag = backend.last_diagnostics
            # Check every completed batch, even when two finished between observations.
            for role, worker in backend.workers.items():
                for motor, raw in zip(
                    worker.motors, diag["buses"][role]["position_units"]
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
                trace = worker.delivery_trace
                end = len(trace)
                for batch in trace[checked[role] : end]:
                    if (
                        batch["writes"]
                        and batch["finish_s"] - batch["submit_s"] > period
                    ):
                        raise RuntimeError(f"Late standing command on {role}")
                checked[role] = end
            sample = (diag["imu"]["sample_count"], obs.time_s - diag["imu_age_s"][0])
            if last_sample is not None and (
                sample[0] <= last_sample[0] or sample[1] <= last_sample[1]
            ):
                raise RuntimeError("No fresh IMU sample during standing")
            last_sample = sample
            error = np.abs(obs.joint_position_rad - previous) / c.command_resolution_rad
            if phase in ("return", "settle") and error[elbow] > TOLERANCE + 1e-4:
                raise RuntimeError("Servo 42 moved outside the home hold")
            limit = (
                TOLERANCE if phase == "stand" and index >= HOLD else MAX_TRACKING_UNITS
            )
            if error.max() > limit + 1e-4:
                j = int(error.argmax())
                raise RuntimeError(
                    f"{c.actuator_names[j]} tracking error {error[j]:.1f} units in {phase}"
                )
            target = origin + ((index + 1) / count) * (goal - origin)
            if clock() - begin > deadline:
                raise RuntimeError("Standing deadline exceeded before submission")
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
            if phase in ("stand", "settle") and index == count - 1:
                pose, failed = check_hold(backend, report, [], None)
                report["settled_units"][phase] = pose
                if failed:
                    raise RuntimeError(f"Failed to settle in {phase}: {failed}")
            finish_tick(begin, period, deadline, clock, sleep)


def assess(report, build, c):
    """Verify the recorded command trace and encoder results on the Pi and Mac."""
    ticks = report["ticks"]
    n = ramp_steps(c, report["joints"])
    hold = math.ceil(5 * c.normalization_scale / c.control_period_s)
    timing = build.config["timing"]
    phases = ["prepare"] * n + ["stand"] * hold + ["return"] * n + ["settle"] * HOLD
    if [t["phase"] for t in ticks] != phases:
        raise RuntimeError("Incomplete suspended standing sequence")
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
    for role, motors in build.boards.items():
        batches = report["delivery_trace"][role]
        if len(batches) != len(ticks):
            raise RuntimeError(f"Missing standing command on {role}")
        latency = max(
            (b["finish_s"] - b["submit_s"] for b in batches if b["writes"]), default=0
        )
        if latency > c.control_period_s:
            raise RuntimeError(f"Standing command late on {role}")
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
        if not np.array_equal(
            np.count_nonzero(changes, axis=1), [b["writes"] for b in batches]
        ):
            raise RuntimeError(f"Partial standing write on {role}")
        states = [t["buses"][role] for t in ticks]
        ages = np.array([s["position_age_s"] for s in states])
        if not np.all((ages >= 0) & (ages <= timing["max_position_age_s"][role])):
            raise RuntimeError(f"Stale standing feedback on {role}")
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
        if (
            tracking.max() > MAX_TRACKING_UNITS
            or tracking[n + HOLD : n + hold].max() > TOLERANCE
        ):
            raise RuntimeError(f"Standing tracking failed on {role}")
        for phase, end, key, duration in (
            ("stand", n + hold, "home", hold),
            ("settle", len(ticks), "back", HOLD),
        ):
            goal = [r[key] for r in rows]
            if not np.all(commands[end - duration : end] == goal):
                raise RuntimeError(f"Incorrect {phase} targets on {role}")
            if any(
                abs(report["settled_units"][phase][m.name] - v) > TOLERANCE
                for m, v in zip(motors, goal)
            ):
                raise RuntimeError(f"Standing tracking failed on {role}")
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
            max_submit_to_finish_s=latency,
            max_encoder_age_s=float(ages.max()),
            max_tracking_error_units=float(tracking.max()),
            max_hold_error_units=float(tracking[n + HOLD : n + hold].max()),
            min_voltage_v=float(health[:, :, 1].min()),
            max_temperature_c=float(health[:, :, 0].max()),
        )
