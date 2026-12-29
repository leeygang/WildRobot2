"""Attended standing and the shared preparation for a supported walking trial."""

from collections import defaultdict, deque
import json
import math
import os
import select
import sys
import time
from statistics import median
from types import SimpleNamespace

import numpy as np
import yaml

from wr2.actuation.servo_worker import DeliveryProgress
from wr2.policies.walk import torso_euler
from wr2.sim.standing_pose import pose_from_targets
from wr2.sensing.icm45686_imu import (
    Icm45686Worker,
    MAX_HOLD_GAP_S,
    MAX_SAMPLE_GAP_S,
    STILL_RATE_RAD_S,
)
from wr2.sim.real_world import (
    StaleEncoderError,
    StaleImuError,
    WalkVoltageMonitor,
    check_stand_bus,
    check_walk_encoders,
)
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
# Session 20261227_034254_955778 held -2.98°. In the WR2 model a mirrored
# 22-count hip change adds 5.55° of loaded torso pitch. Verify on the IMU.
FORWARD_HIP_COUNTS = 22
FORWARD_PITCH_DEG = (2.0, 3.0)
TUNE_STEPS = {"f": 3, "F": 5, "b": -3, "B": -5}
TUNE_PROMPT = "Torque ON. f/F forward 3/5 units | b/B backward 3/5 | s save and release | q release without saving. Press Enter."
LEVEL_PROMPT = (
    "Torque ON. Enter signed pitch in degrees, then press Enter.\n"
    "+0.8 forward (front lower) | -0.8 backward (front higher) | 0 level | q quit\n"
    "Torque stays ON for a retry. Capture, q or a fault releases torque."
)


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
    from wr2.tools.qualify_walk import _pitch_retest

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
        old = yaml.safe_load((previous / "motors.yml").read_text())
        if prior["sha256"] != bundle.manifest["sha256"] or (
            old != build.config and not _pitch_retest(root, host, old, build.config)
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


def forward_stance(build, c):
    """Offset only the two mirrored pitch joints from the quantized policy home."""
    hips = {}
    for side, sign in (("left", -1), ("right", 1)):
        name = f"{side}_hip_pitch"
        motor = next(m for m in build.boards[f"{side}_leg"] if m.name == name)
        j = c.actuator_names.index(name)
        resolution = c.command_resolution_rad
        low, high = motor.unit_limits(resolution, c.lower_rad[j], c.upper_rad[j])
        nominal = motor.units(c.observation_home_rad[j], resolution)
        target = (
            motor.units(build.standing_pose_rad[j], resolution)
            if build.standing_pose_rad is not None
            else nominal + sign * motor.direction * FORWARD_HIP_COUNTS
        )
        if not low <= target <= high:
            raise ValueError(f"Forward standing target outside model limits for {name}")
        hips[name] = dict(id=motor.servo_id, nominal_units=nominal, target_units=target)
    return dict(
        hips=hips,
        pitch_range_deg=list(FORWARD_PITCH_DEG)
        if build.standing_pose_rad is None
        else None,
    )


def plan(
    backend, obs, limits, *, delivery_review=None, zero_first=False, forward_pose=None
):
    """Check both endpoints of every ramp against installed electrical stops."""
    c = backend.contract
    initial, start_units = backend._start_pose(obs, zero_first=zero_first)
    home = np.array(
        backend.build.standing_pose_rad or c.observation_home_rad, dtype=float
    )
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
            if forward_pose and name in forward_pose["hips"]:
                goal = forward_pose["hips"][name]["target_units"]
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
            if abs(raw - start) > (0 if zero_first else TOLERANCE):
                raise RuntimeError(
                    f"Reposition {name} closer to its legal range with power off"
                )
            if (
                not zero_first
                and delivery_review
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
                    math.degrees(
                        abs(goal - (zero if zero_first else start))
                        * c.command_resolution_rad
                    ),
                    2,
                ),
            )
            if zero_first:
                rows[name]["zeroing_deg"] = round(
                    math.degrees(abs(zero - start) * c.command_resolution_rad), 2
                )
    return initial, home, returning, rows


def ramp_steps(c, rows, origin, destination):
    # Keep ToddlerBot's scaled preparation minimum, extending it for large moves.
    return TICKS_PER_STEP * max(
        math.ceil(2 * c.normalization_scale / (c.control_period_s * TICKS_PER_STEP)),
        max(abs(row[destination] - row[origin]) for row in rows.values()),
    )


class StandSequence:
    """Share phase order and joint verification between the Pi and replay."""

    def __init__(self, build, c, report, warn=None, *, prepare_only=False):
        self.build = build
        # Keep the original preparation plan intact for replay.
        self.rows = {key: row.copy() for key, row in report["joints"].items()}
        self.limits = report["limits"]
        self.timing = build.config["timing"]
        self.reviewed = report.get("delivery_review", {}).get("joint")
        self.protected = {self.reviewed, RIGHT_ELBOW}
        self.warn = warn
        self.warnings = []
        self.issues = {}
        self.targets = {name: row["start"] for name, row in self.rows.items()}
        self.windows = defaultdict(lambda: deque(maxlen=STABLE_READINGS))
        self.last_stamp = {}
        self.retries = []
        self.retry_counts = defaultdict(int)
        self.hold_misses = defaultdict(int)
        self.unverified = {}
        self.settled = {}
        self.outliers = {}
        self.prepare_only = prepare_only
        self.streaming = "walk_command" in report
        self.resuming = set()
        self.hip_signs = {
            m.name: m.direction * (-1 if m.name == "left_hip_pitch" else 1)
            for group in build.boards.values()
            for m in group
            if m.name in ("left_hip_pitch", "right_hip_pitch")
        }
        self.last_adjustment = None
        # "back" is the recorded calibrated zero for both walking and standing.
        self.phases = {}
        if prepare_only:
            self.phases["zero"] = ramp_steps(c, self.rows, "start", "back")
            self.phases["verify_zero"] = HOLD
        self.phases["prepare"] = ramp_steps(
            c, self.rows, "back" if prepare_only else "start", "home"
        )
        self.phases["verify"] = HOLD
        self.phases["stand"] = math.ceil(STAND_SECONDS / c.control_period_s)
        if not prepare_only:
            self.phases["return"] = ramp_steps(c, self.rows, "home", "back")
            self.phases["settle"] = HOLD

    def schedule(self):
        for phase in self.phases:
            if phase in ("verify_zero", "verify", "settle") or (
                self.streaming and phase == "stand"
            ):
                self.windows.clear()
            # The measurement and tuning commands extend the hold until input.
            index = 1
            while index <= self.phases[phase]:
                yield phase, index
                index += 1

    def warning(self, kind, message, **fields):
        event = dict(kind=kind, message=message, **fields)
        self.warnings.append(event)
        if self.warn:
            self.warn(message)
        return event

    def setup_controls(self, report, tick):
        """Use the same permitted keys for the live controller and trace replay."""
        from wr2.tools.qualify_walk import assess_stability, STABILITY_TICKS

        if self.unverified:
            return (), "Standing targets unverified"
        if self.issues:
            return (), "Waiting for feedback on " + ", ".join(self.issues)
        if self.adjusting():
            return (), "Adjusting hips"
        if (
            self.last_adjustment is not None
            and tick - self.last_adjustment <= STABILITY_TICKS
        ):
            return (), "Settling for 0.5 s"
        recent = report["ticks"][tick - STABILITY_TICKS : tick]
        stability = assess_stability(
            dict(report, ticks=recent, joints=self.rows),
            self.build,
        )
        if stability["passed"]:
            return (*TUNE_STEPS, "s"), ""
        if stability["unverified_joints"]:
            return (), "Waiting for joint targets on " + ", ".join(
                stability["unverified_joints"]
            )
        return (), "Torso moving. Let WR2 settle"

    def adjusting(self):
        return any(self.targets[n] != self.rows[n]["home"] for n in self.hip_signs)

    def adjust(self, key, tick, c):
        """Validate both destinations before changing either side."""
        goals = {}
        for name, sign in self.hip_signs.items():
            motor = next(
                m
                for group in self.build.boards.values()
                for m in group
                if m.name == name
            )
            i = c.actuator_names.index(name)
            low, high = motor.unit_limits(
                c.command_resolution_rad, c.lower_rad[i], c.upper_rad[i]
            )
            lo, hi = self.limits[name]
            goal = self.targets[name] + sign * TUNE_STEPS[key]
            if not max(lo, low) <= goal <= min(hi, high):
                raise ValueError(
                    f"{name} target {goal} exceeds joint or installed travel"
                )
            goals[name] = goal
        for name, goal in goals.items():
            self.rows[name]["home"] = goal
            self.windows[name].clear()
        self.last_adjustment = tick

    def _hold_joint(self, motor, state, j, raw, pending, limit, phase, tick):
        """Log each issue once while keeping its peak age and recovery tick."""
        name, sid = motor.name, motor.servo_id
        age = float(state["position_age_s"][j])
        target = self.targets[name]
        error = abs(raw - target)
        protect_home = (
            name == self.reviewed
            and not self.streaming
            and (not self.prepare_only or phase in ("verify", "stand"))
        ) or (name == RIGHT_ELBOW and phase in ("stand", "return", "settle"))
        if age > limit:
            kind, detail = "encoder_age", f"encoder age {age * 1000:.2f} ms"
        elif max(state["health_age_s"][j]) > self.timing["max_health_age_s"]:
            age = float(max(state["health_age_s"][j]))
            limit = self.timing["max_health_age_s"]
            kind, detail = "health_age", f"health data {age:.2f} s old"
        elif sid in state.get("isolated_ids", ()):
            kind, detail = "tracking_error", "suspect encoder reading"
        elif error > MAX_TRACKING_UNITS:
            kind, detail = "tracking_error", f"tracking error {error:g} units"
        elif name in pending:
            kind, detail = "command_pending", "waiting for the previous command"
        elif protect_home and abs(raw - self.rows[name]["home"]) > TOLERANCE:
            kind, detail = "protected_joint", f"outside home tolerance at {raw:g}"
        else:
            event = self.issues.pop(name, None)
            if event:
                event["recovered_tick"] = tick
            return False

        event = self.issues.get(name)
        if event and event["kind"] == kind:
            event["peak_age_s"] = max(event["peak_age_s"], age)
        else:
            if event:
                event["superseded_tick"] = tick
            self.issues[name] = self.warning(
                kind,
                f"{phase} tick {tick} — {name} (ID {sid}) {detail}. Holding this joint only.",
                joint=name,
                id=sid,
                phase=phase,
                tick=tick,
                limit_s=limit,
                first_age_s=age,
                peak_age_s=age,
                measured_units=raw,
                target_units=target,
                error_units=error,
            )
        return True

    def walk_target(self, role, motor, state, j, requested, phase, tick, max_step):
        """Keep a late joint still, then slew toward the current policy target."""
        name = motor.name
        limit = self.timing["max_position_age_s"][role]
        previous = self.targets[name]
        if state["position_age_s"][j] > limit:
            self._hold_joint(
                motor, state, j, state["position_units"][j], (), limit, phase, tick
            )
            return previous
        event = self.issues.pop(name, None)
        if event is not None and event["kind"] == "encoder_age":
            event["recovered_tick"] = tick
            self.resuming.add(name)
        if name in self.resuming:
            if abs(requested - previous) <= max_step:
                self.resuming.remove(name)
            else:
                requested = previous + (max_step if requested > previous else -max_step)
        self.targets[name] = requested
        return requested

    def _observe(self, motor, raw, phase, tick, can_retry):
        """Only new, trusted stationary samples reach this window."""
        name = motor.name
        goal = self.targets[name]
        window = self.windows[name]
        was_missing = bool(window) and abs(window[-1] - goal) > TOLERANCE
        window.append(raw)
        if abs(raw - goal) <= TOLERANCE:
            return False
        if phase == "stand":
            self.hold_misses[name] += 1
            if not was_missing:
                self.warning(
                    "hold_miss",
                    f"{name} measured {raw:g}, target {goal}. Continuing.",
                    joint=name,
                    id=motor.servo_id,
                    phase=phase,
                    tick=tick,
                )
        # Home verification and hold share one retry budget per joint.
        key = (name, phase in ("verify_zero", "settle"))
        if (
            self.streaming
            or not can_retry
            or (phase != "verify_zero" and name in self.protected)
            or len(window) < STABLE_READINGS
            or any(abs(v - goal) <= TOLERANCE for v in window)
            or self.retry_counts[key] >= VERIFY_RETRIES
        ):
            return False
        self.retry_counts[key] += 1
        attempt = self.retry_counts[key]
        self.retries.append(
            dict(
                phase=phase,
                tick=tick,
                joint=name,
                id=motor.servo_id,
                target_units=goal,
                attempt=attempt,
                readings=list(window),
            )
        )
        self.warning(
            "position_retry",
            f"{name} retry {attempt}/{VERIFY_RETRIES} at {goal}.",
            joint=name,
            phase=phase,
            tick=tick,
        )
        window.clear()
        return True

    def _endpoint(self, role, name, goal, phase, tick):
        readings = list(self.windows[name])
        complete = len(readings) == STABLE_READINGS
        self.settled.setdefault(phase, {})[name] = (
            median(readings) if complete else None
        )
        misses = sum(abs(v - goal) > TOLERANCE for v in readings)
        allowed = int(phase in ("verify", "stand") and name not in self.protected)
        if not complete or misses > allowed:
            if (
                self.streaming
                and complete
                and role != "upper_body"
                and all(abs(v - goal) <= MAX_TRACKING_UNITS for v in readings)
            ):
                self.outliers.setdefault(phase, {})[name] = readings
                self.warning(
                    "endpoint_outlier",
                    f"{name} outside precision tolerance but within the walking handoff limit. Continuing.",
                    joint=name,
                    phase=phase,
                    tick=tick,
                    readings=readings,
                )
                return
            self.unverified.setdefault(phase, []).append(name)
            self.warning(
                "unverified",
                f"{phase} unverified for {name} at target {goal}.",
                joint=name,
                phase=phase,
                tick=tick,
                readings=readings,
                target_units=goal,
            )
        elif misses:
            self.outliers.setdefault(phase, {})[name] = readings
            self.warning(
                "endpoint_outlier",
                f"{name} accepted two of three readings in {phase}.",
                joint=name,
                phase=phase,
                tick=tick,
            )

    def step(self, phase, index, tick, buses):
        count = self.phases[phase]
        moving = phase in ("zero", "prepare", "return")
        to_zero = phase in ("zero", "verify_zero", "return", "settle")
        resend = []
        for role, motors in self.build.boards.items():
            state = buses[role]
            limit = self.timing["max_position_age_s"][role]
            if not self.prepare_only:
                check_stand_bus(role, state, limit)
            elif self.streaming:
                check_walk_encoders(role, state, limit)
            elif max(state["position_age_s"]) > limit:
                raise RuntimeError(
                    f"Stale feedback during walking preparation on {role}"
                )
            # The worker only accepts retries when every target on this bus
            # is unchanged. JSON object keys become strings on the Mac.
            sent = {int(k): v for k, v in state.get("sent_units", {}).items()}
            pending = {
                m.name
                for m in motors
                if m.servo_id in sent and sent[m.servo_id] != self.targets[m.name]
            }
            for j, motor in enumerate(motors):
                name = motor.name
                row = self.rows[name]
                raw = float(state["position_units"][j])
                low, high = self.limits[name]
                if not low <= raw <= high:
                    raise RuntimeError(f"{name} feedback outside installed limits")
                stamp = state["position_time_s"][j]
                fresh = stamp > self.last_stamp.get(name, -math.inf)
                self.last_stamp[name] = stamp
                previous = self.targets[name]
                goal = row["back" if to_zero else "home"]
                if self._hold_joint(motor, state, j, raw, pending, limit, phase, tick):
                    # A cached sample supplies no new verification evidence.
                    # Retain independent readings already made in this hold.
                    if not (
                        self.streaming
                        and state["position_age_s"][j] > limit
                        and previous == goal
                    ):
                        self.windows[name].clear()
                elif moving:
                    if index % TICKS_PER_STEP == 0:
                        origin = row["start"]
                        if phase == "return":
                            origin = row["home"]
                        elif phase == "prepare" and self.prepare_only:
                            origin = row["back"]
                        nominal = round(origin + (goal - origin) * index / count)
                        # During return, never chase a missed home position.
                        if (nominal - previous) * (goal - previous) > 0:
                            self.targets[name] += 1 if nominal > previous else -1
                elif (
                    self.streaming
                    and previous != goal
                    and phase in ("verify_zero", "verify")
                ):
                    # A late encoder may have held the last ramp increment.
                    # Finish it at the original pace before collecting evidence.
                    if index % TICKS_PER_STEP == 0:
                        self.targets[name] += 1 if goal > previous else -1
                elif fresh and previous == goal:
                    if self._observe(
                        motor, raw, phase, tick, can_retry=not pending and index < count
                    ):
                        resend.append(name)
                if index == count and not moving:
                    self._endpoint(role, name, goal, phase, tick)
        if (
            phase == "stand"
            and self.last_adjustment is not None
            and self.adjusting()
            and not self.issues
            and not resend
            and tick - self.last_adjustment >= TICKS_PER_STEP
        ):
            for name in self.hip_signs:
                self.targets[name] += (
                    1 if self.targets[name] < self.rows[name]["home"] else -1
                )
            self.last_adjustment = tick
        return resend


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
            "A missing joint holds its last target. Loss of an entire encoder bus stops the test.",
            "Joint errors are warnings. Safety interlocks and fall protection remain active.",
            f"Stationary targets may be resent up to {VERIFY_RETRIES} times after fresh checks.",
            f"Check home for {HOLD * period:.2f}s, then hold for {hold * period:.2f}s before returning.",
            f"ID 42 stays at home during return. Verify for {HOLD * period:.2f}s, then release torque.",
            "A fault skips the return and triggers torque release. No active balance.",
            "Type ARM to start or press Enter to cancel: ",
        )
    )
    return "\n".join(lines)


def _hold_deadline(rejected, period):
    # Re-reading the same sample cannot buy another control period.
    stamp = rejected["checked_s"] - max(rejected["age_s"])
    return stamp + min(MAX_HOLD_GAP_S, rejected["limit_s"] + period)


def _fresh_for_hold(previous, current, rejected, period):
    """Use the recovery freshness rule on every retry and during replay."""
    stamp = current["observation_s"]
    ages = np.asarray(current["imu_age_s"])
    count = current["imu"]["sample_count"]
    if max(ages) > period or count <= previous["imu"]["sample_count"]:
        return False
    times = stamp - ages
    if np.any(times <= previous["observation_s"] - np.asarray(previous["imu_age_s"])):
        return False
    return rejected is None or (
        count > rejected["sample_count"]
        and np.all(times > rejected["checked_s"] - np.asarray(rejected["age_s"]))
    )


def _check_hold_recovery(previous, current, rejected, period):
    if previous["phase"] != "stand" or current["phase"] != "stand":
        raise RuntimeError("IMU recovery outside standing hold")
    for tick in (previous, current):
        rate = np.linalg.norm(tick["gyro_rad_s"])
        if rate > STILL_RATE_RAD_S:
            raise RuntimeError(f"Motion during IMU recovery: {rate:.4f} rad/s")
    gap = current["imu"].get("hold_gap")
    if gap and gap["gap_s"] > MAX_HOLD_GAP_S:
        raise RuntimeError(f"IMU recovery gap too long: {gap['gap_s'] * 1000:.2f} ms")
    if rejected is not None and current["observation_s"] > _hold_deadline(
        rejected, period
    ):
        raise RuntimeError("IMU recovery exceeded the original hold deadline")
    if not _fresh_for_hold(previous, current, rejected, period):
        raise RuntimeError(
            f"IMU recovery sample {current['imu']['sample_count']} is not fresh, ages {current['imu_age_s']} s"
        )


def _preparation_feedback(backend, voltage, report, sequence, phase, clock, sleep):
    """Wait for a fresh observation without advancing the current command."""
    tick = len(report["ticks"])
    rejected = None
    start = clock()
    period = backend.control_period_s
    try:
        obs = checked_feedback(backend, walk_voltage=voltage)
    except StaleEncoderError as exc:
        # Re-read the entire observation before advancing. The measurement
        # ramp changes by at most one count every TICKS_PER_STEP ticks.
        if not report.get("measure_stand"):
            raise
        ramp = phase in ("zero", "prepare")
        deadline = start + period * (TICKS_PER_STEP if ramp else 1)
        while clock() < deadline:
            sleep(min(0.001, max(0, deadline - clock())))
            try:
                obs = checked_feedback(backend, walk_voltage=voltage)
            except StaleEncoderError:
                continue
            if obs.time_s > deadline or (
                not ramp
                and np.linalg.norm(obs.angular_velocity_torso_rad_s) > STILL_RATE_RAD_S
            ):
                raise exc
            break
        else:
            raise
        elapsed = obs.time_s - start
        backend.last_diagnostics["encoder_wait_s"] = elapsed
        sequence.warning(
            "encoder_recovered",
            f"{exc}. Fresh feedback after {elapsed * 1000:.2f} ms.",
            tick=tick,
            phase=phase,
            elapsed_s=elapsed,
        )
    except StaleImuError as exc:
        if phase != "stand":
            raise
        rejected = exc.details
        age = max(rejected["age_s"])
        deadline = _hold_deadline(rejected, backend.control_period_s)
        if clock() >= deadline or rejected["sample_count"] is None:
            raise
        report["imu_hold_wait"] = rejected
        sequence.warning(
            "imu_stale",
            f"Stationary hold tick {tick}: IMU age {age * 1000:.2f} ms. Waiting for fresh feedback.",
            tick=tick,
            **rejected,
        )
        rejected["skipped_polls"] = 0
        while clock() < deadline:
            sleep(min(0.001, max(0, deadline - clock())))
            try:
                obs = checked_feedback(backend, walk_voltage=voltage)
            except StaleImuError:
                continue
            # A buffered report can clear the normal 50 ms gate yet still
            # predate the pause. Keep waiting within the original deadline.
            diag = backend.last_diagnostics
            diag["observation_s"] = obs.time_s
            if np.linalg.norm(obs.angular_velocity_torso_rad_s) > STILL_RATE_RAD_S:
                raise RuntimeError("Motion during IMU recovery")
            if _fresh_for_hold(report["ticks"][-1], diag, rejected, period):
                break
            rejected["skipped_polls"] += 1
            rejected["last_skipped_age_s"] = float(max(diag["imu_age_s"]))
            rejected["last_skipped_count"] = diag["imu"]["sample_count"]
        else:
            raise

    if phase != "stand":
        return obs
    diag = backend.last_diagnostics
    imu = diag["imu"]
    gap = imu.get("hold_gap")
    if rejected is not None or gap is not None:
        # The worker can already have recovered by the time the controller polls.
        diag.update(
            phase="stand",
            observation_s=obs.time_s,
            gyro_rad_s=obs.angular_velocity_torso_rad_s,
        )
        _check_hold_recovery(
            report["ticks"][-1], diag, rejected, backend.control_period_s
        )
        report["imu_hold_recovery"] = sequence.warning(
            "imu_recovered",
            f"Stationary hold tick {tick}: IMU recovered. Fresh sample age {max(diag['imu_age_s']) * 1000:.2f} ms.",
            tick=tick,
            sample_count=imu["sample_count"],
            recovered_s=obs.time_s,
            age_s=diag["imu_age_s"].tolist(),
            acquisition_gap=gap,
        )
    return obs


def poll_level_input():
    """Poll the Pi's line-buffered SSH terminal without blocking the servo loop."""
    fd = sys.stdin.fileno()
    if not select.select([fd], [], [], 0)[0]:
        return None
    line = os.read(fd, 4096)
    if not line or not line.endswith(b"\n"):
        raise EOFError("Level terminal closed. Releasing torque.")
    return line.decode(errors="replace").strip()


def parse_level(text):
    number = text.strip().removesuffix("°")
    value = float(number)
    if not -90 <= value <= 90:
        raise ValueError
    if value and not number.startswith(("+", "-")):
        raise ValueError
    return value


def _level_input(poll, ready, stages, clock):
    line = poll()
    if line is None:
        return None
    submitted = clock()
    if line.strip().lower() == "q":
        stages.finish("cancelled", "Operator requested torque release.")
        raise RuntimeError("Level measurement cancelled. Releasing torque.")
    if not ready:
        if stages.send:
            stages.send("Wait for [level] and enter a new reading. Type q to quit.")
        return None
    try:
        return dict(pitch_deg=parse_level(line), submitted_s=submitted)
    except ValueError:
        if stages.send:
            stages.send(
                "Invalid reading. Use + for forward or - for backward.\n" + LEVEL_PROMPT
            )
        return None


def _level_feedback(backend, voltage, obs, submitted, previous_count, clock, sleep):
    """Keep full safety checks while waiting for the first new ICM snapshot."""
    deadline = submitted + backend.control_period_s
    while True:
        diag = backend.last_diagnostics
        if (
            obs.time_s - max(diag["imu_age_s"]) >= submitted
            and diag["imu"]["sample_count"] > previous_count
        ):
            return obs
        if clock() >= deadline:
            raise RuntimeError("IMU did not advance after the digital level entry")
        sleep(0.0005)
        obs = checked_feedback(backend, walk_voltage=voltage)


def level_comparison(entry, tick, period):
    """Pair the level with a fresh, powered IMU report, never the hold average."""
    sample_s = float(tick["observation_s"] - tick["imu_age_s"][0])
    delay = sample_s - entry["submitted_s"]
    if (
        not 0 <= delay <= period
        or not tick["tick_s"] <= entry["submitted_s"] <= tick["observation_s"]
        or max(tick["imu_age_s"]) > period
        or tick["observation_s"] - entry["submitted_s"] > period
        or not -90 <= entry["pitch_deg"] <= 90
    ):
        raise RuntimeError(
            "No fresh IMU sample within one control period of level entry"
        )
    error = tick["pitch_deg"] - entry["pitch_deg"]
    return dict(
        level_pitch_deg=entry["pitch_deg"],
        imu_pitch_deg=tick["pitch_deg"],
        imu_roll_deg=tick["roll_deg"],
        error_deg=error,
        submitted_s=entry["submitted_s"],
        sample_s=sample_s,
        sample_delay_ms=delay * 1000,
        sample_count=tick["imu"]["sample_count"],
        within_tolerance=abs(error) <= 1.0,
    )


def standing_orientation(ticks):
    """Compare first and last seconds of the fixed standing pose at 50 Hz."""
    hold = [t for t in ticks if t["phase"] == "stand"]
    if not hold:
        return None

    # A cached IMU sample must not receive extra weight in the average.
    def angles(window):
        unique = {
            t["imu"]["sample_count"]: (t["pitch_deg"], t["roll_deg"]) for t in window
        }
        values = np.asarray(list(unique.values()))
        if not np.isfinite(values).all():
            raise ValueError("Invalid standing pitch or roll")
        return values

    tail = angles(hold[-HOLD:])
    pitch, roll = tail.mean(axis=0)
    pitch_std, roll_std = tail.std(axis=0)
    result = dict(
        ticks=min(len(hold), HOLD),
        distinct_samples=len(tail),
        mean_pitch_deg=float(pitch),
        mean_roll_deg=float(roll),
        std_pitch_deg=float(pitch_std),
        std_roll_deg=float(roll_std),
    )
    if len(hold) >= 2 * HOLD:
        start = angles(hold[:HOLD]).mean(axis=0)
        result.update(
            pitch_change_deg=float(pitch - start[0]),
            roll_change_deg=float(roll - start[1]),
        )
    return result


def exercise(
    backend,
    limits,
    report,
    *,
    delivery_session,
    delivery_review=None,
    walk_policy=None,
    measure_stand=False,
    setup_stand=False,
    voltage_limits=None,
    stand_session=None,
    stand_sha256=None,
    forward_verification_sha256=None,
    stages=None,
    confirm=input,
    poll_level=poll_level_input,
    warn=None,
    clock=time.monotonic,
    sleep=time.sleep,
):
    c = backend.contract
    period = c.control_period_s
    timing = backend.build.config["timing"]
    deadline = period + timing["max_cycle_overrun_s"]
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
            f"Deviation over {TOLERANCE} units will isolate this joint and generate a warning.\n"
        )
    walking = walk_policy is not None or measure_stand
    walk_voltage = None
    if walking:
        from wr2.tools import qualify_walk

        stages.begin("startup")
        report.update(
            scope="Harness-supported standing measurement only. No steps."
            if measure_stand
            else "One harness-supported forward policy trial. No independent balance qualification.",
            return_pose=None,
            stand_session=stand_session,
            stand_sha256=stand_sha256,
            voltage_limits_v=voltage_limits,
        )
        if measure_stand:
            report["measure_stand"] = True
            if setup_stand:
                report["setup_stand"] = True
                report["scope"] = (
                    "Harnessed standing setup. Hip pitch adjustment only, no steps."
                )
            if forward_verification_sha256:
                report["forward_verification_sha256"] = forward_verification_sha256
            report["forward_pose"] = forward_stance(backend.build, c)
        else:
            report.update(
                walk_command=walk_policy.walk_command,
                tempo=walk_policy.tempo,
                tempo_divisor=walk_policy.tempo_divisor,
            )
            for worker in backend.workers.values():
                worker.walk_step_units = round(
                    walk_policy.max_target_step_rad / c.command_resolution_rad
                )
    backend.start()
    backend.wait_ready()
    _, _, _, before = plan(
        backend,
        checked_feedback(backend),
        limits,
        delivery_review=delivery_review,
        zero_first=walking,
        forward_pose=report.get("forward_pose"),
    )
    report["preview"] = before
    zero_home_steps = ramp_steps(c, before, "back", "home")
    if walking:
        stages.begin("confirm")
        prompt = qualify_walk.preview(
            c,
            walk_policy,
            report,
            before,
            ramp_steps(c, before, "start", "back"),
            zero_home_steps,
        )
    else:
        prompt = notice + preview(
            before,
            period,
            ramp_steps(c, before, "start", "home"),
            hold,
            zero_home_steps,
        )
    confirmation = (
        "SETUP"
        if setup_stand
        else "MEASURE"
        if measure_stand
        else "WALK"
        if walking
        else "ARM"
    )
    if confirm(prompt).strip() != confirmation:
        if walking:
            stages.finish("cancelled", "No torque enabled.")
        raise RuntimeError("Cancelled before torque enable")
    obs = checked_feedback(backend)
    start, _, _, rows = plan(
        backend,
        obs,
        limits,
        delivery_review=delivery_review,
        zero_first=walking,
        forward_pose=report.get("forward_pose"),
    )
    for name, row in rows.items():
        if abs(row["measured"] - before[name]["measured"]) > TOLERANCE:
            raise RuntimeError(f"{name} moved during confirmation. No torque enabled")
    report["joints"] = rows
    sequence = StandSequence(backend.build, c, report, warn, prepare_only=walking)
    report.update(
        ramp_ticks=sequence.phases["prepare"],
        return_ticks=sequence.phases.get("return", 0),
        verify_ticks=HOLD,
        hold_ticks=hold,
        return_hold_ticks=0 if walking else HOLD,
    )
    if walking:
        report.update(zero_ticks=sequence.phases["zero"], zero_verify_ticks=HOLD)
        walk_voltage = WalkVoltageMonitor(
            backend.build, c.voltage_range_v, voltage_limits, sequence.warning
        )
        for role, motors in backend.build.boards.items():
            walk_voltage.check(role, motors, backend.last_diagnostics["buses"][role])
    report.update(
        settled_units=sequence.settled,
        warnings=sequence.warnings,
        position_retries=sequence.retries,
        hold_misses=sequence.hold_misses,
        endpoint_outliers=sequence.outliers,
        unverified_joints=sequence.unverified,
    )
    for role, worker in backend.workers.items():
        worker.delivery_trace = []
        worker.feedback_warning = sequence.warning
        if walking:
            worker.delivery_progress = DeliveryProgress(
                role, period, timing["command_timeout_s"], warn
            )
        else:
            worker.position_check = StandEncoderCheck(
                limits, sequence.protected, report["encoder_events"], period
            )
    if walking:
        stages.begin("arm")
    backend._hold_start_pose(obs, zero_first=walking)
    report["all_torque_enabled"] = True
    ticks = report["ticks"]
    checked = {} if walking else dict.fromkeys(backend.workers, 0)
    last_sample = None
    can_wait = False
    level_entry = None
    controls = None
    target = start.copy()
    joints = [
        (motor, c.actuator_names.index(motor.name))
        for group in backend.build.boards.values()
        for motor in group
    ]
    for phase, index in sequence.schedule():
        begin = clock()
        attempt = begin
        if walking and index == 1:
            stages.begin(phase, sequence.phases[phase])
        key = None
        if setup_stand:
            if phase == "stand" and index == hold + 1:
                stages.begin(
                    "tune",
                    detail="Keep supporting WR2. Wait for READY before adjusting or saving.",
                )
                if sequence.unverified:
                    raise RuntimeError(
                        f"Standing targets did not verify: {sequence.unverified}"
                    )
            line = poll_level()
            if line in ("q", "Q"):
                stages.finish("cancelled", "Release without saving.")
                raise RuntimeError("Standing setup cancelled. Releasing torque.")
            if phase == "stand" and index > hold:
                current = sequence.setup_controls(report, len(ticks))
                allowed, reason = current
                rejected = line is not None and line not in allowed
                if stages.send and (current != controls or rejected):
                    last = ticks[-1]
                    pose = (
                        f"pitch {last['pitch_deg']:+.2f}°, roll {last['roll_deg']:+.2f}°, "
                        f"tilt {math.degrees(last['tilt_rad']):.2f}°, hips L/R "
                        f"{sequence.targets['left_hip_pitch']}/{sequence.targets['right_hip_pitch']}."
                    )
                    if allowed:
                        message = f"READY  {pose} {TUNE_PROMPT}"
                    else:
                        message = (
                            f"{reason}. {pose} Torque ON. q releases without saving."
                        )
                    if rejected:
                        message = (
                            "Not saved. " if line == "s" else "Input ignored. "
                        ) + message
                    stages.send(message)
                controls = current
                if line in allowed:
                    if line == "s":
                        key = line
                    else:
                        try:
                            sequence.adjust(line, len(ticks), c)
                        except ValueError as exc:
                            if stages.send:
                                stages.send(
                                    f"WARNING {exc}. No movement. q releases torque."
                                )
                        else:
                            key, controls, can_wait = line, None, False
                            if isinstance(backend.imu, Icm45686Worker):
                                backend.imu.stationary_hold = False
        elif measure_stand:
            if phase == "stand" and index == hold + 1:
                stages.begin("level", detail=LEVEL_PROMPT)
            level_entry = _level_input(
                poll_level, phase == "stand" and index > hold, stages, clock
            )
        tick = len(ticks)
        if ticks and begin - ticks[-1]["tick_s"] > deadline:
            sequence.warning("late_tick", f"Late {phase} tick {tick}.", tick=tick)
        if can_wait or (measure_stand and phase != "stand"):
            obs = _preparation_feedback(
                backend, walk_voltage, report, sequence, phase, clock, sleep
            )
            if "encoder_wait_s" in backend.last_diagnostics and level_entry is None:
                # Pace the next command from recovery, without a catch-up tick.
                begin = obs.time_s
            if "imu_hold_recovery" in report:
                # Start the accepted tick at the fresh observation. Preserve the
                # attempted read time and never compress the next command.
                report["imu_hold_recovery"]["attempt_s"] = attempt
                begin = obs.time_s
        else:
            obs = checked_feedback(
                backend, suspended_stand=not walking, walk_voltage=walk_voltage
            )
        if level_entry is not None:
            submitted = level_entry["submitted_s"]
            obs = _level_feedback(
                backend, walk_voltage, obs, submitted, last_sample, clock, sleep
            )
            if obs.time_s - submitted > period or begin > submitted:
                if (
                    not can_wait
                    or max(backend.last_diagnostics["imu_age_s"]) > period
                    or np.linalg.norm(obs.angular_velocity_torso_rad_s)
                    > STILL_RATE_RAD_S
                ):
                    raise RuntimeError(
                        "Late level entry without fresh stationary feedback"
                    )
                sequence.warning(
                    "level_retry",
                    "Timing mismatch. Reading discarded. Torque ON. Enter a new signed angle or q.",
                    tick=tick,
                    elapsed_s=obs.time_s - submitted,
                )
                level_entry = None
                begin = obs.time_s
            else:
                report["level_input"] = level_entry
        if (
            measure_stand
            and phase == "stand"
            and index == sequence.phases[phase]
            and level_entry is None
            and key != "s"
        ):
            sequence.phases[phase] += 1
            report["hold_ticks"] = sequence.phases[phase]
        diag = backend.last_diagnostics
        if key is not None:
            diag["setup_key"] = key
        if (
            walking
            and diag["imu"].get("hold_gap")
            and "imu_hold_recovery" not in report
        ):
            raise RuntimeError("IMU gap outside verified stationary hold")
        for role in checked:
            worker = backend.workers[role]
            end = len(worker.delivery_trace)
            for i in range(checked[role], end):
                batch = worker.delivery_trace[i]
                elapsed = batch["finish_s"] - batch["submit_s"]
                if batch["writes"] and elapsed > period:
                    sequence.warning(
                        "late_write",
                        f"{role} batch {i} completed in {elapsed * 1000:.2f} ms.",
                        bus=role,
                        tick=i,
                        elapsed_s=elapsed,
                    )
            checked[role] = end
        sample = diag["imu"]["sample_count"]
        if last_sample == sample:
            sequence.warning(
                "imu_repeat", f"Cached IMU sample at tick {tick}.", tick=tick
            )
        last_sample = sample
        resend = sequence.step(phase, index, tick, diag["buses"])
        if walking and phase == "stand":
            can_wait = (
                index < sequence.phases[phase]
                and not sequence.unverified
                and not sequence.issues
                and not resend
                and (not setup_stand or index <= hold or bool(controls and controls[0]))
                and "imu_hold_recovery" not in report
                and np.linalg.norm(obs.angular_velocity_torso_rad_s) <= STILL_RATE_RAD_S
            )
            if isinstance(backend.imu, Icm45686Worker):
                backend.imu.stationary_hold = can_wait
        zeroing = phase in ("zero", "verify_zero")
        if not zeroing:
            for motor, j in joints:
                target[j] = motor.radians(
                    sequence.targets[motor.name], c.command_resolution_rad
                )
        if clock() - attempt > timing["command_timeout_s"]:
            raise RuntimeError("Standing command watchdog expired before submission")
        if zeroing:
            backend.write_zero_step(sequence.targets, retry_joints=resend)
        else:
            backend.write_joint_targets(target, retry_joints=resend)
        diag.update(
            phase=phase,
            tick_s=begin,
            observation_s=obs.time_s,
            tilt_rad=float(np.arccos(np.clip(-obs.projected_gravity_torso[2], -1, 1))),
        )
        if phase == "stand":
            roll, pitch, _ = np.degrees(torso_euler(obs.torso_to_world_quat_wxyz))
            diag.update(
                roll_deg=float(roll),
                pitch_deg=float(pitch),
                gyro_rad_s=obs.angular_velocity_torso_rad_s,
            )
        ticks.append(diag)
        if level_entry is not None:
            report["level_comparison"] = level_comparison(level_entry, diag, period)
        if "verify_zero" in sequence.unverified:
            failed = ", ".join(sequence.unverified["verify_zero"])
            raise RuntimeError(
                f"Zero not verified for {failed}. Standing and walking withheld."
            )
        finish_tick(begin, period, timing["command_timeout_s"], clock, sleep)
        if walking and index == sequence.phases[phase] and phase in sequence.unverified:
            stages.finish("unverified", ", ".join(sequence.unverified[phase]))
    if walking and not measure_stand:
        qualify_walk.active(
            backend,
            walk_policy,
            report,
            sequence=sequence,
            walk_voltage=walk_voltage,
            stages=stages,
            clock=clock,
            sleep=sleep,
        )


def assess(
    report, build, c, *, walk_policy=None, measure_stand=False, setup_stand=False
):
    """Replay the fixed, bounded schedule. Completion and verification are distinct."""
    ticks = report["ticks"]
    timing = build.config["timing"]
    if (
        report.get("measure_stand", False) != measure_stand
        or report.get("setup_stand", False) != setup_stand
    ):
        raise RuntimeError("Standing measurement mode mismatch")
    pose = forward_stance(build, c) if measure_stand else None
    if report.get("forward_pose") != pose:
        raise RuntimeError("Forward standing targets differ from the configured pose")
    walking = walk_policy is not None or measure_stand
    sequence = StandSequence(build, c, report, prepare_only=walking)
    initial_hold = sequence.phases["stand"]
    if measure_stand:
        count = report["hold_ticks"]
        if type(count) is not int or count <= sequence.phases["stand"]:
            raise RuntimeError("Missing powered digital level hold")
        sequence.phases["stand"] = count
    prep_ticks = sum(sequence.phases.values())
    if walking:
        from wr2.tools import qualify_walk

    if len(ticks) != prep_ticks + (
        sum(qualify_walk.PHASE_TICKS.values()) if walk_policy is not None else 0
    ):
        raise RuntimeError("Incomplete motion sequence")
    if setup_stand and ticks[-1].get("setup_key") != "s":
        raise RuntimeError("No stable standing save request")
    for event in report["encoder_events"]:
        if event["decision"] == "hold_joint":
            continue
        if event["decision"] != "confirmed_in_range" or not confirmed(
            event, c.control_period_s
        ):
            raise RuntimeError("Invalid encoder recheck in standing trace")
    for motors in build.boards.values():
        for motor in motors:
            name = motor.name
            row = report["joints"][name]
            j = c.actuator_names.index(name)
            home = motor.safe_units(
                (build.standing_pose_rad or c.observation_home_rad)[j],
                c.command_resolution_rad,
                c.lower_rad[j],
                c.upper_rad[j],
            )
            if pose and name in pose["hips"]:
                home = pose["hips"][name]["target_units"]
            low, high = report["limits"][name]
            if (
                row["id"] != motor.servo_id
                or row["home"] != home
                or row["back"] != round(motor.zero_unit)
                or not all(
                    low <= row[k] <= high for k in ("measured", "start", "home", "back")
                )
                or abs(row["measured"] - row["start"]) > (0 if walking else TOLERANCE)
            ):
                raise RuntimeError(f"Incorrect standing plan for {name}")
    retry_writes = defaultdict(dict)
    for i, (phase, index) in enumerate(sequence.schedule()):
        t = ticks[i]
        if t["phase"] != phase or (
            measure_stand
            and any(key in t for key in ("action", "actor_input", "command"))
        ):
            raise RuntimeError("Incorrect suspended standing sequence")
        if "setup_key" in t:
            key = t["setup_key"]
            if (
                not setup_stand
                or phase != "stand"
                or index <= initial_hold
                or key not in sequence.setup_controls(report, i)[0]
                or (key not in TUNE_STEPS and not (key == "s" and i == len(ticks) - 1))
            ):
                raise RuntimeError("Unexpected or unstable standing adjustment")
            if key != "s":
                sequence.adjust(key, i, c)
        resend = sequence.step(phase, index, i, t["buses"])
        for role, motors in build.boards.items():
            if list(t["target_units"][role]) != [
                sequence.targets[m.name] for m in motors
            ]:
                raise RuntimeError(f"Unexpected standing target on {role}")
            if resend:
                retry_writes[role][i] = tuple(
                    m.servo_id for m in motors if m.name in resend
                )
    if (
        sequence.settled != report["settled_units"]
        or sequence.unverified != report["unverified_joints"]
    ):
        raise RuntimeError("Unverified standing position in recorded trace")
    if (
        sequence.hold_misses != report["hold_misses"]
        or sequence.retries != report["position_retries"]
        or sequence.outliers != report["endpoint_outliers"]
    ):
        raise RuntimeError("Standing diagnostics differ from feedback")
    monitored_voltage = walking and "voltage_limits_v" in report
    if monitored_voltage:
        monitor = WalkVoltageMonitor(
            build, c.voltage_range_v, report["voltage_limits_v"], sequence.warning
        )
        for tick in ticks:
            for role, motors in build.boards.items():
                monitor.check(role, motors, tick["buses"][role])
    report["phase_ticks"] = sequence.phases.copy()
    if walking:
        if sequence.unverified:
            raise RuntimeError("Standing targets did not verify")
        recovery = report.get("imu_hold_recovery")
        if recovery:
            i = recovery["tick"]
            _check_hold_recovery(
                ticks[i - 1], ticks[i], report.get("imu_hold_wait"), c.control_period_s
            )
        elif "imu_hold_wait" in report or ticks[prep_ticks - 1]["imu"].get("hold_gap"):
            raise RuntimeError("Missing IMU recovery in standing trace")
        if setup_stand:
            report["standing_orientation"] = standing_orientation(ticks)
            report["stability"] = qualify_walk.assess_stability(
                dict(report, joints=sequence.rows), build
            )
            saved = pose_from_targets(build, c, ticks[-1]["target_units"])
            if report.get("saved_pose", saved) != saved:
                raise RuntimeError("Saved pose differs from the final standing targets")
            report["saved_pose"] = saved
        elif measure_stand:
            comparison = level_comparison(
                report["level_input"], ticks[-1], c.control_period_s
            )
            if (
                comparison != report.get("level_comparison")
                or comparison["sample_count"] <= ticks[-2]["imu"]["sample_count"]
            ):
                raise RuntimeError(
                    "Digital level comparison differs from the powered IMU sample"
                )
            report["standing_orientation"] = standing_orientation(ticks)
            report["stability"] = qualify_walk.assess_stability(report, build)
            pitch = report["standing_orientation"]["mean_pitch_deg"]
            limits = pose["pitch_range_deg"]
            report["pitch_in_range"] = (
                None if limits is None else limits[0] <= pitch <= limits[1]
            )
        else:
            qualify_walk.verify(report, build, walk_policy, sequence)
            report["phase_ticks"].update(qualify_walk.PHASE_TICKS)
    for kind in (
        "servo_voltage",
        "encoder_age",
        "health_age",
        "tracking_error",
        "protected_joint",
        "command_pending",
    ):
        if [w for w in sequence.warnings if w["kind"] == kind] != [
            w for w in report["warnings"] if w["kind"] == kind
        ]:
            if kind == "servo_voltage":
                raise RuntimeError("Inconsistent voltage warnings in walking trace")
            raise RuntimeError(f"Inconsistent encoder warnings ({kind})")
    tick_times = [t["tick_s"] for t in ticks]
    intervals = np.diff(tick_times)
    report["max_tick_interval_s"] = float(intervals.max())
    report["max_imu_age_s"] = max(float(max(t["imu_age_s"])) for t in ticks)
    report["max_tilt_deg"] = math.degrees(max(t["tilt_rad"] for t in ticks))
    if (
        not np.all(intervals > 0)
        or report["max_tick_interval_s"] > timing["command_timeout_s"]
        or report["max_imu_age_s"] > min(timing["max_imu_age_s"], MAX_SAMPLE_GAP_S)
        or report["max_tilt_deg"] >= math.degrees(timing["max_tilt_rad"])
    ):
        raise RuntimeError("Unsafe standing timing or tilt")
    times = [t["observation_s"] - t["imu_age_s"][0] for t in ticks]
    counts = [t["imu"]["sample_count"] for t in ticks]
    if times[-1] <= times[0] or counts[-1] <= counts[0]:
        raise RuntimeError("No IMU progress during suspended standing")
    report["imu_hz"] = float((counts[-1] - counts[0]) / (times[-1] - times[0]))
    report["command_trace_verified"] = False
    trace_ok = True
    for role, motors in build.boards.items():
        batches = report["delivery_trace"][role]
        if walking:
            progress = DeliveryProgress(
                role, c.control_period_s, timing["command_timeout_s"]
            )
            for i, batch in enumerate(batches):
                if i and batches[i - 1]["finish_s"] > batch["start_s"]:
                    raise RuntimeError(f"Overlapping delivery on {role}")
                if i >= 2 and batches[i - 2]["finish_s"] > batch["submit_s"]:
                    raise RuntimeError(f"Delivery backlog on {role}")
                progress.submit(batch["submit_s"], queued=False)
                progress.complete(batch)
            if progress.late_writes != [
                w
                for w in report["warnings"]
                if w["kind"] == "late_write" and w["bus"] == role
            ]:
                raise RuntimeError(f"Inconsistent late delivery warnings on {role}")
            if progress.snapshot() != report["delivery_progress"][role]:
                raise RuntimeError(f"Delivery progress differs from trace on {role}")
        # Match actual batches to their submission ticks even after a replaced
        # queue entry. A missing batch invalidates qualification, not cleanup.
        submitted = (
            np.searchsorted(tick_times, [b["submit_s"] for b in batches], side="right")
            - 1
        )
        if np.any(submitted < 0) or np.any(np.diff(submitted) <= 0):
            raise RuntimeError(f"Invalid standing command timestamps on {role}")
        if walking and not np.array_equal(submitted, np.arange(len(ticks))):
            raise RuntimeError(f"Missing walking command on {role}")
        if len(batches) != len(ticks):
            trace_ok = False
            if not any(
                w["kind"] == "missing_command" and w["bus"] == role
                for w in report["warnings"]
            ):
                report["warnings"].append(
                    dict(
                        kind="missing_command",
                        bus=role,
                        count=len(ticks) - len(batches),
                    )
                )
        commands = np.array([t["target_units"][role] for t in ticks])
        if any(
            list(b["units"]) != commands[i].tolist() for i, b in zip(submitted, batches)
        ):
            raise RuntimeError(
                f"Standing targets differ from submitted commands on {role}"
            )
        starts = [report["joints"][m.name]["start"] for m in motors]
        prior = np.vstack((starts, commands[:-1]))
        changes = commands - prior
        if np.abs(changes[:prep_ticks]).max() > 1:
            raise RuntimeError(f"Standing command step exceeds one unit on {role}")
        if (
            walk_policy is not None
            and np.abs(changes[prep_ticks:]).max() * c.command_resolution_rad
            > walk_policy.max_target_step_rad + 1e-7
        ):
            raise RuntimeError(f"Walking command step exceeds policy limit on {role}")
        previous = np.array(starts)
        uncertain = set()
        missed_writes = []
        for i, batch in zip(submitted, batches):
            ids = retry_writes[role].get(i, ())
            failed = batch.get("missed_ids", [])
            expected = {
                motor.servo_id
                for j, motor in enumerate(motors)
                if commands[i, j] != previous[j] or motor.servo_id in uncertain
            }
            if (
                tuple(batch.get("retry_ids", ())) != ids
                or (failed and walk_policy is None)
                or len(set(failed)) != len(failed)
                or not set(failed) <= expected
                or batch["writes"] + len(failed) != len(expected) + len(ids)
            ):
                raise RuntimeError(f"Partial or unexpected standing write on {role}")
            uncertain = set(failed)
            for j, motor in enumerate(motors):
                if motor.servo_id in uncertain:
                    missed_writes.append((i, motor.servo_id, commands[i, j]))
                else:
                    previous[j] = commands[i, j]
        if missed_writes != [
            (w["tick"], w["id"], w["target_units"])
            for w in report["warnings"]
            if w["kind"] == "missed_write" and w["bus"] == role
        ]:
            raise RuntimeError(f"Inconsistent missed writes on {role}")
        if uncertain:
            trace_ok = False
        states = [t["buses"][role] for t in ticks]
        health = np.array([s["health"] for s in states])
        if (
            not np.isfinite(health).all()
            or not np.all(health[:, :, 2] == 1)
            or health[:, :, 0].max() >= c.temperature_shutdown_c
            or (
                not monitored_voltage
                and (
                    health[:, :, 1].min() < c.voltage_range_v[0]
                    or health[:, :, 1].max() > c.voltage_range_v[1]
                )
            )
        ):
            raise RuntimeError(f"Unsafe standing health on {role}")
        ages = np.array([s["position_age_s"] for s in states])
        tracking = np.abs(np.array([s["position_units"] for s in states]) - prior)
        fresh = ages <= timing["max_position_age_s"][role]
        holding = np.array([t["phase"] == "stand" for t in ticks])
        report["metrics"][role] = dict(
            writes=sum(b["writes"] for b in batches),
            position_retry_writes=sum(len(b.get("retry_ids", ())) for b in batches),
            max_submit_to_finish_s=max(
                (b["finish_s"] - b["submit_s"] for b in batches if b["writes"]),
                default=0,
            ),
            max_encoder_age_s=float(ages.max()),
            max_tracking_error_units=float(tracking[fresh].max())
            if fresh.any()
            else None,
            max_hold_error_units=float(tracking[holding[:, None] & fresh].max())
            if (holding[:, None] & fresh).any()
            else None,
            min_voltage_v=float(health[:, :, 1].min()),
            max_voltage_v=float(health[:, :, 1].max()),
            max_temperature_c=float(health[:, :, 0].max()),
        )
    report["command_trace_verified"] = trace_ok
    report["pose_verified"] = not sequence.unverified
