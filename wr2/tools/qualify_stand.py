"""Attended, feet-clear WR2 standing qualification. No policy actions or walking enable."""

import json
import math
import time

import numpy as np
import yaml

from wr2.sim.real_world import startup_target
from wr2.sensing.icm45686_imu import MAX_SAMPLE_GAP_S
from wr2.tools.qualify_delivery import (
    HOLD,
    RIGHT_ELBOW,
    TOLERANCE,
    TRAVEL,
    check_hold,
    checked_feedback,
    finish_tick,
)


def delivery_evidence(root, build, bundle, *, host=None):
    """Use the most recent delivery on this Pi. Never skip a failure for an older pass."""
    for path in sorted(root.glob("*/delivery.json"), reverse=True):
        previous = path.parent
        if host is None:  # Pi sessions contain the actual deployed bundle.
            prior = json.loads((previous / "bundle/manifest.json").read_text())
        else:  # Mac dry run uses the saved launcher manifest.
            manifest = json.loads((previous / "manifest.json").read_text())
            if manifest["host"] != host:
                continue
            prior = manifest["bundle"]
        delivery = json.loads(path.read_text())
        if (
            any(
                delivery.get(k) is not True
                for k in (
                    "passed",
                    "all_torque_enabled",
                    "release_verified",
                    "shutdown_complete",
                )
            )
            or delivery.get("errors") != []
            or set(delivery["metrics"]) != set(build.boards)
        ):
            raise ValueError(
                f"Latest delivery {previous.name} did not pass with verified release"
            )
        if prior["sha256"] != bundle.manifest["sha256"] or (
            yaml.safe_load((previous / "motors.yml").read_text()) != build.config
        ):
            raise ValueError(
                "Policy or hardware configuration changed. Repeat supported delivery"
            )
        return previous.name
    raise ValueError("Complete and review supported delivery before suspended standing")


def plan(backend, obs, limits):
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
    backend.start()
    backend.wait_ready()
    _, _, _, before = plan(backend, checked_feedback(backend), limits)
    report["preview"] = before
    steps = ramp_steps(c, before)
    if confirm(preview(before, period, steps, hold)).strip() != "ARM":
        raise RuntimeError("Cancelled before torque enable")
    obs = checked_feedback(backend)
    start, home, back, rows = plan(backend, obs, limits)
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
                TOLERANCE if phase == "stand" and index >= HOLD else TRAVEL + TOLERANCE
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
        tracking = np.abs(feedback - np.vstack((starts, commands[:-1])))
        if (
            tracking.max() > TRAVEL + TOLERANCE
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
