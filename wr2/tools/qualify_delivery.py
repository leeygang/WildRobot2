"""Pi-side, operator-attended command delivery test on a supported WR2."""

import argparse
from collections import deque
from contextlib import closing, nullcontext
import gc
import json
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import time

import numpy as np

from wr2.actuation.servo_io import ServoIO
from wr2.policies.bundle import OnnxPolicy, PolicyBundle
from wr2.policies.run_policy import json_value
from wr2.policies.walk import WalkPolicy
from wr2.sim.real_world import (
    HardwareBuild,
    RealWorld,
    ServoStateError,
    ServoVoltageError,
    StaleImuError,
    startup_target,
)
from wr2.tools import servo_setup
from wr2.tools.qualify_runtime import summarize
from wr2.tools.stand_feedback import print_warning


# 0.24 degrees per tick at 50 Hz is 12 degrees/s, below setup's 20 degrees/s.
TRAVEL = 10
HOLD = 50
STEPS = 3 * HOLD + 2 * TRAVEL
TOLERANCE = servo_setup.POSITION_TOLERANCE
RIGHT_ELBOW = "right_elbow_pitch"


def check_buses(build, *, walk=False, initialization=None):
    """Validate each configured ID and start each powered test with torque off."""
    limits = {}
    voltage_limits = {}
    for role, motors in build.boards.items():
        port = build.config["boards"][role]["port"]
        if subprocess.run(["fuser", port], capture_output=True).returncode != 1:
            raise RuntimeError(f"Busy or inaccessible servo port {port}")
        with closing(ServoIO.wrap(servo_setup.open_bus(port))) as bus:
            reset = []
            for motor in motors:
                sid = motor.servo_id
                label = f"{role} {motor.name} (ID {sid})"
                actual_id = bus.read_id(sid)
                if actual_id != sid:
                    raise RuntimeError(f"{label} ID read returned {actual_id!r}")
                mode = bus.read_motor_mode(sid)
                if not mode or mode[0] != 0:
                    raise RuntimeError(
                        f"{label} expected position mode 0, received {mode!r}"
                    )
                bounds = bus.read_angle_limits(sid)
                if not bounds or not 0 <= bounds[0] < bounds[1] <= 1000:
                    raise RuntimeError(f"{label} invalid angle limits {bounds!r}")
                limits[motor.name] = bounds
                if walk:
                    protection = bus.read_voltage_limits_v(sid)
                    if not protection or not 0 < protection[0] < protection[1]:
                        raise RuntimeError(
                            f"Cannot verify EEPROM voltage limits for {motor.name} (ID {sid}). No torque enabled."
                        )
                    voltage_limits[motor.name] = protection
                torque = servo_setup.read_torque_state(bus, sid)
                if torque is not False:
                    reset.append(motor)
            if not reset:
                continue
            ids = [m.servo_id for m in reset]
            print_warning(
                f"{role} resetting torque OFF for IDs {ids}. Keep WR2 supported."
            )
            checks = bus.release_all(ids, retry_delay_s=0.02)
            if initialization is not None:
                initialization[role] = checks
            for motor in reset:
                sid = motor.servo_id
                torque = checks[sid][-1]["loaded"]
                if torque is not False:
                    reason = (
                        "still reports torque ON"
                        if torque is True
                        else "did not return a valid torque state"
                    )
                    raise RuntimeError(
                        f"{role} {motor.name} (ID {sid}) {reason} after {len(checks[sid])} release attempts. "
                        "Support WR2 and cut servo power."
                    )
            print(f"[init] {role} confirmed torque OFF for IDs {ids}.", flush=True)
    return limits, voltage_limits


def plan(backend, observation, limits, *, held=None):
    """Arm at the nearest legal pose. Validate the subsequent path separately."""
    c = backend.contract
    start = startup_target(c, observation.joint_position_rad)
    hold = backend._target_units(start)
    direction = np.zeros(len(start))
    for role, motors in backend.build.boards.items():
        state = backend.last_diagnostics["buses"][role]
        if np.any(state["health"][:, 2] != 0):
            raise RuntimeError(f"Expected torque off on {role}")
        for motor, raw, origin in zip(motors, state["position_units"], hold[role]):
            i = c.actuator_names.index(motor.name)
            lo, hi = motor.unit_limits(
                c.command_resolution_rad, c.lower_rad[i], c.upper_rad[i]
            )
            low, high = limits[motor.name]
            lo, hi = max(lo, low), min(hi, high)
            sign = 1 if hi - origin >= origin - lo else -1
            if held and motor.name == held["joint"]:
                sign = 0
                held["preflight_units"].append([float(raw)])
                home = motor.units(c.observation_home_rad[i], c.command_resolution_rad)
                if (
                    i in c.active_indices
                    or home != held["target_units"]
                    or not lo <= home <= hi
                ):
                    raise RuntimeError(
                        "Servo 42 must be inactive with a reachable calibrated policy home"
                    )
            if (
                not low <= raw <= high
                or abs(raw - origin) > TOLERANCE
                or not lo <= origin <= hi
                or not lo <= origin + sign * TRAVEL <= hi
            ):
                raise RuntimeError(
                    f"Reposition {motor.name} under support. No safe delivery stroke"
                )
            start[i] = motor.radians(origin, c.command_resolution_rad)
            direction[i] = motor.direction * sign * c.command_resolution_rad
    return start, direction


def check_hold(backend, report, holds, retry):
    """Measure a hold while its target is still active, before any reversal."""
    ticks = report["ticks"]
    held = report.get("held_home")
    result = {}
    failed = {}
    for role, motors in backend.build.boards.items():
        after = ticks[-HOLD]["tick_s"]
        if retry:
            # The first batch in this extra hold must reissue only the requested IDs.
            batches = backend.workers[role].delivery_trace
            index = retry["tick"]
            if len(batches) <= index:
                raise RuntimeError(f"Missing position retry on {role}")
            batch = batches[index]
            ids = tuple(m.servo_id for m in motors if m.name in retry["joints"])
            if (
                tuple(batch["retry_ids"]) != ids
                or batch["writes"] != len(ids)
                or batch["units"] != batches[index - 1]["units"]
                or (
                    ids
                    and batch["finish_s"] - batch["submit_s"] > backend.control_period_s
                )
            ):
                raise RuntimeError(f"Incorrect or late position retry on {role}")
            after = batch["finish_s"]
        for j, motor in enumerate(motors):
            samples = {}
            for tick in reversed(ticks[-HOLD:]):
                state = tick["buses"][role]
                stamp = state["position_time_s"][j]
                if stamp <= after:
                    break
                samples[stamp] = state["position_units"][j]
                if len(samples) == servo_setup.STABLE_READINGS:
                    break
            if len(samples) < servo_setup.STABLE_READINGS:
                raise RuntimeError(f"Insufficient fresh feedback for {motor.name}")
            target = ticks[-1]["target_units"][role][j]
            readings = [float(v) for v in reversed(samples.values())]
            name = motor.name
            result[name] = median(readings)
            if not holds and held and name == held["joint"]:
                held["settling_units"] = readings
            travel = None
            if holds and not (held and name == held["joint"]):
                previous = report["start_units" if len(holds) == 1 else "out_units"][
                    role
                ][j]
                travel = float(
                    np.sign(target - previous) * (result[name] - holds[-1][name])
                )
            in_range = all(abs(v - target) <= TOLERANCE for v in readings)
            passed = in_range and (travel is None or travel >= TRAVEL - TOLERANCE)
            if retry and name in retry["joints"]:
                retry["joints"][name].update(
                    after_units=readings, after_travel_units=travel, passed=passed
                )
            if not passed:
                failed[name] = dict(
                    id=motor.servo_id,
                    target_units=target,
                    before_units=readings,
                    travel_units=travel,
                )
    return result, failed


def checked_feedback(backend, *, suspended_stand=False, walk_voltage=None):
    period = backend.control_period_s
    timing = backend.build.config["timing"]
    if walk_voltage is not None:
        obs = backend.read(walk_voltage=walk_voltage)
    else:
        obs = backend.read(suspended_stand=True) if suspended_stand else backend.read()
    for role, worker in backend.workers.items():
        if worker.replaced_targets and not suspended_stand:
            raise RuntimeError(f"Target replaced before delivery on {role}")
        # The supported walk checks each completion on its bus owner.
        # Standalone delivery and elbow qualification keep the strict gate.
        if (
            worker.delivery_trace
            and not suspended_stand
            and getattr(worker, "delivery_progress", None) is None
        ):
            batch = worker.delivery_trace[-1]
            if batch["writes"] and batch["finish_s"] - batch["submit_s"] > period:
                raise RuntimeError(f"Delivery exceeded one control period on {role}")
    if (
        np.arccos(np.clip(-obs.projected_gravity_torso[2], -1, 1))
        >= timing["max_tilt_rad"]
    ):
        raise RuntimeError("Torso tilt limit exceeded")
    return obs


def finish_tick(begin, period, deadline, clock, sleep):
    if clock() - begin > deadline:
        raise RuntimeError("Delivery deadline exceeded after submission")
    # Short waits limit timer coalescing. Never compress the next tick.
    end = begin + period
    while (remaining := end - clock()) > 0:
        sleep(min(remaining, 0.003))


def stroke_offset(index):
    """Target displacement for one tick, excluding alignment and extra holds."""
    return max(0, min(TRAVEL, index - HOLD + 1, STEPS - HOLD - index - 1))


def position_failure(name, miss, attempt):
    target = miss["target_units"]
    travel = miss["travel_units"]
    reason = f"failed to settle at {target}"
    if travel is not None and travel < TRAVEL - TOLERANCE:
        reason = (
            f"moved {travel:g} units toward {target}, "
            f"below the {TRAVEL - TOLERANCE}-unit minimum"
        )
    return f"{name} {reason} after {attempt} retries. Readings {miss['before_units']}"


def exercise(
    backend,
    policy,
    limits,
    report,
    confirm=input,
    clock=time.monotonic,
    sleep=time.sleep,
    hold_42=False,
):
    """Run a fixed trajectory only. The walking actor runs for load and never drives a servo."""
    c = backend.contract
    timing = backend.build.config["timing"]
    period = c.control_period_s
    deadline = period + timing["max_cycle_overrun_s"]
    ticks = report["ticks"]
    held = None
    motion = "All 19 servos will hold, move 2.4 degrees toward the interior of their ranges,\n"
    if hold_42:
        upper = backend.build.boards["upper_body"]
        held_index = next(
            (
                j
                for j, m in enumerate(upper)
                if m.name == RIGHT_ELBOW and m.servo_id == 42
            ),
            None,
        )
        if held_index is None:
            raise ValueError(
                "--hold-42 requires right_elbow_pitch mapped to upper-body ID 42"
            )
        elbow = upper[held_index]
        elbow_i = c.actuator_names.index(RIGHT_ELBOW)
        home_units = round(elbow.zero_unit)
        held = dict(
            joint=RIGHT_ELBOW, id=42, target_units=home_units, preflight_units=[]
        )
        report["held_home"] = held
        report["scope"] = (
            "ID 42 aligns to home, then holds during 18 servo strokes. Right elbow travel remains unqualified."
        )
    backend.start()
    initial = backend.wait_ready()
    preview, _ = plan(backend, initial, limits, held=held)
    if hold_42:
        origin = elbow.units(preview[elbow_i], c.command_resolution_rad)
        degrees = np.degrees(abs(origin - home_units) * c.command_resolution_rad)
        motion = (
            f"All 19 servos will enable torque. ID 42 will align from {origin} to home {home_units}\n"
            f"(about {degrees:.1f} degrees at 12 degrees/s), then hold. Clear its entire path.\n"
            "After the elbow settles, the other 18 servos will move 2.4 degrees,\n"
        )
    # Initialize ONNX and its observation history before enabling torque.
    policy.step(initial, (0, 0, 0))
    policy.reset()
    answer = confirm(
        "POWERED TEST. Secure the torso on a rigid support with feet unloaded.\n"
        "Clear all limbs, stop other controllers and keep the power cutoff in reach.\n"
        f"{motion}"
        "return to the legal hold and release torque. Keep clear through release.\n"
        f"If a joint falls short, WR2 can resend its target up to {servo_setup.VERIFY_RETRIES} times per hold (1 s each).\n"
        "The initial hold can correct up to 1.2 degrees to reach legal limits.\n"
        "Type ARM to start or Enter to cancel: "
    )
    if answer.strip() != "ARM":
        raise RuntimeError("Cancelled before torque enable")
    initial = checked_feedback(backend)
    start, direction = plan(backend, initial, limits, held=held)
    if hold_42:
        (before,), (after,) = held["preflight_units"]
        if abs(after - before) > TOLERANCE:
            raise RuntimeError("Servo 42 moved during confirmation. No torque enabled.")
    if np.max(np.abs(start - preview)) > TOLERANCE * c.command_resolution_rad + 1e-7:
        raise RuntimeError(
            "Pose changed while waiting for confirmation. No torque enabled."
        )
    alignment = ()
    if hold_42:
        # Match the supported stroke speed. Only ID 42 changes during this ramp.
        origin = elbow.units(start[elbow_i], c.command_resolution_rad)
        step = 1 if home_units > origin else -1
        alignment = range(origin + step, home_units + step, step)
        held.update(alignment_start_units=origin, alignment_ticks=len(alignment))
        lo, hi = sorted((origin, home_units))
        start[elbow_i] = elbow.radians(home_units, c.command_resolution_rad)
    for worker in backend.workers.values():
        worker.delivery_trace = []
    report["start_units"] = backend._target_units(start)
    report["out_units"] = backend._target_units(start + TRAVEL * direction)
    backend._hold_start_pose(initial)
    report["all_torque_enabled"] = True
    holds = report["settled_units"] = []
    retries = report["position_retries"] = []
    retry = None
    previous = None
    # Negative indices cover the ramp. Tick zero begins the standard one-second hold.
    index = -len(alignment)
    while index < STEPS:
        begin = clock()
        if previous is not None and begin - previous > deadline:
            raise RuntimeError("Delivery tick deadline exceeded")
        previous = begin
        obs = checked_feedback(backend)
        reference = start
        if hold_42:
            state = backend.last_diagnostics["buses"]["upper_body"]
            raw = float(state["position_units"][held_index])
            temp = float(state["health"][held_index, 0])
            held.setdefault("start_temperature_c", temp)
            held["max_temperature_c"] = max(temp, held.get("max_temperature_c", temp))
            if index < 0:
                reference = start.copy()
                reference[elbow_i] = elbow.radians(
                    alignment[index], c.command_resolution_rad
                )
            if index < HOLD and not held.get("settled"):
                if not lo - TOLERANCE <= raw <= hi + TOLERANCE:
                    raise RuntimeError(
                        f"Servo 42 outside alignment path. Measured {raw:g}"
                    )
            else:
                held["max_error_units"] = max(
                    held.get("max_error_units", 0), abs(raw - home_units)
                )
                if held["max_error_units"] > TOLERANCE:
                    raise RuntimeError(
                        f"Servo 42 moved outside the home hold. Target {home_units}, measured {raw:g}"
                    )
        if (
            np.max(np.abs(obs.joint_position_rad - reference))
            > (TRAVEL + TOLERANCE) * c.command_resolution_rad + 1e-7
        ):
            raise RuntimeError("Measured movement exceeds the supported test envelope")
        policy.step(obs, (0, 0, 0))
        offset = stroke_offset(index)
        if clock() - begin > deadline:
            raise RuntimeError("Delivery deadline exceeded before submission")
        target = reference + direction * offset
        if retry and len(ticks) == retry["tick"]:
            backend.write_joint_targets(target, retry_joints=retry["joints"])
        else:
            backend.write_joint_targets(target)
        backend.last_diagnostics["tick_s"] = begin
        backend.last_diagnostics["observation_s"] = obs.time_s
        ticks.append(backend.last_diagnostics)
        index += 1
        if index in (HOLD, 2 * HOLD + TRAVEL, STEPS):
            pose, failed = check_hold(backend, report, holds, retry)
            if held and not holds:
                held["settled"] = RIGHT_ELBOW not in failed
            if not failed:
                holds.append(pose)
                retry = None
            else:
                attempt = retry["attempt"] if retry else 0
                if attempt == servo_setup.VERIFY_RETRIES:
                    name, miss = next(iter(failed.items()))
                    raise RuntimeError(position_failure(name, miss, attempt))
                retry = dict(
                    hold=("initial", "out", "return")[len(holds)],
                    attempt=attempt + 1,
                    tick=len(ticks),
                    joints=failed,
                )
                retries.append(retry)
                # Repeat only the constant target, keeping all watchdogs active.
                index -= HOLD
        finish_tick(begin, period, deadline, clock, sleep)


def assess(backend, report):
    """Use worker completion times, including batches between observation ticks."""
    home, out, back = report["settled_units"]
    ticks = report["ticks"]
    report["max_tick_interval_s"] = float(np.diff([t["tick_s"] for t in ticks]).max())
    report["max_imu_age_s"] = max(float(max(t["imu_age_s"])) for t in ticks)
    if ticks[0]["imu"].get("sensor") == "icm45686":
        times = np.array([t["observation_s"] - t["imu_age_s"][0] for t in ticks])
        samples = np.array([t["imu"]["sample_count"] for t in ticks])
        if np.any(np.diff(times) <= 0) or np.any(np.diff(samples) <= 0):
            raise RuntimeError("No fresh IMU sample on a delivery tick")
        report["imu_hz"] = float((samples[-1] - samples[0]) / (times[-1] - times[0]))
        if not 160 <= report["imu_hz"] <= 240:
            raise RuntimeError("IMU rate outside 160–240 Hz during delivery")
    alignment_ticks = report.get("held_home", {}).get("alignment_ticks", 0)
    retry_ticks = {entry["tick"] for entry in report.get("position_retries", [])}
    for role, worker in backend.workers.items():
        alignment = worker.delivery_trace[:alignment_ticks]
        batches = worker.delivery_trace[alignment_ticks:]
        held = report.get("held_home") if role == "upper_body" else None
        if held:
            j = next(i for i, m in enumerate(worker.motors) if m.servo_id == 42)
            delta = held["alignment_start_units"] - held["target_units"]
        for tick, batch in enumerate(alignment):
            expected = report["start_units"][role].copy()
            if held:
                expected[j] += np.sign(delta) * (alignment_ticks - tick - 1)
            if (
                batch["writes"] != int(held is not None)
                or not np.array_equal(batch["units"], expected)
                or batch["finish_s"] - batch["submit_s"] > backend.control_period_s
            ):
                raise RuntimeError(f"Unexpected or late alignment command on {role}")
        moving_count = len(worker.motors) - int(held is not None)
        moving = [
            b
            for i, b in enumerate(batches, alignment_ticks)
            if b["writes"] and i not in retry_ticks
        ]
        if (
            len(batches) != STEPS + HOLD * len(retry_ticks)
            or worker.replaced_targets
            or len(moving) != 2 * TRAVEL
            or any(b["writes"] != moving_count for b in moving)
        ):
            raise RuntimeError(f"Missing, replaced or partial command batch on {role}")
        for index, motor in enumerate(worker.motors):
            name = motor.name
            if held and name == held["joint"]:
                if any(b["units"][index] != held["target_units"] for b in batches):
                    raise RuntimeError("Unexpected motion command for held servo 42")
                continue
            sign = np.sign(
                report["out_units"][role][index] - report["start_units"][role][index]
            )
            if (
                min(sign * (out[name] - home[name]), sign * (out[name] - back[name]))
                < TRAVEL - TOLERANCE
            ):
                raise RuntimeError(f"{name} did not follow both directions of the test")
        measured = {
            "moving_servos": moving_count,
            "moving_batches": len(moving),
            "individual_writes": sum(b["writes"] for b in moving),
            "position_retry_writes": sum(
                worker.delivery_trace[i]["writes"] for i in retry_ticks
            ),
            "max_queue_s": max(b["start_s"] - b["submit_s"] for b in moving),
            "max_write_s": max(b["finish_s"] - b["start_s"] for b in moving),
            "max_submit_to_finish_s": max(
                b["finish_s"] - b["submit_s"] for b in moving
            ),
            "max_encoder_age_s": max(
                float(max(t["buses"][role]["position_age_s"])) for t in report["ticks"]
            ),
            "max_settled_error_units": max(
                abs(pose[m.name] - report[goal][role][j])
                for pose, goal in (
                    (home, "start_units"),
                    (out, "out_units"),
                    (back, "start_units"),
                )
                for j, m in enumerate(worker.motors)
            ),
        }
        report["metrics"][role] = measured
        if measured["max_submit_to_finish_s"] > backend.control_period_s:
            raise RuntimeError(
                f"{role} took longer than one control period to deliver a target"
            )


def run_check(
    backend,
    policy,
    limits,
    *,
    elbows=False,
    hold_42=False,
    stand=False,
    walk=False,
    measure_stand=False,
    setup_stand=False,
    diagnose_timing=False,
    progress=None,
    **kwargs,
):
    report = dict(
        passed=False,
        errors=[],
        ticks=[],
        metrics={},
        all_torque_enabled=False,
        shutdown_complete=False,
    )
    supported = walk or measure_stand
    after_release = None
    stages = None
    restore_gc = False
    try:
        try:
            if setup_stand and not measure_stand:
                raise ValueError("Standing setup requires the supported pose sequence")
            if sum((stand, elbows, hold_42, walk, measure_stand)) > 1:
                raise ValueError("Choose one powered qualification mode")
            if supported and diagnose_timing:
                backend.imu.timing_events = deque(maxlen=64)
            if stand or supported:
                from wr2.tools import qualify_stand

                if supported:
                    from wr2.tools import qualify_walk

                    stages = qualify_walk.WalkStages(
                        report,
                        backend.control_period_s,
                        kwargs.get("clock", time.monotonic),
                        progress,
                    )
                if measure_stand and not kwargs.get("stand_sha256"):
                    raise ValueError(
                        "Standing measurement requires verified standing evidence"
                    )
                if walk and (
                    not isinstance(policy, qualify_walk.TrialPolicy)
                    or policy.action_delay_steps != 0
                    or policy.tempo_divisor != qualify_walk.TEMPO_DIVISORS[policy.tempo]
                    or not kwargs.get("stand_sha256")
                ):
                    raise ValueError(
                        "Walking requires verified standing evidence and a real-time policy"
                    )
                # Full collections of the retained trace took 47–113 ms on the
                # Pi. Defer cyclic scans until the hardware workers have closed.
                restore_gc = gc.isenabled()
                if restore_gc:
                    gc.disable()
                report["cyclic_gc_deferred"] = True
                qualify_stand.exercise(
                    backend,
                    limits,
                    report,
                    walk_policy=policy if walk else None,
                    measure_stand=measure_stand,
                    setup_stand=setup_stand,
                    stages=stages,
                    **kwargs,
                )
            elif elbows:
                from wr2.tools import elbow_comparison

                elbow_comparison.exercise(backend, limits, report, **kwargs)
            else:
                exercise(backend, policy, limits, report, hold_42=hold_42, **kwargs)
        except (Exception, KeyboardInterrupt) as exc:
            # Keep the initiating fault even when cleanup raises a second one.
            report["errors"].append(str(exc) or type(exc).__name__)
            if supported:
                report["fault"] = dict(
                    stage=stages.current["stage"]
                    if stages and stages.current
                    else None,
                    tick=len(report["ticks"]),
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            if supported and diagnose_timing:
                report["fault_time_s"] = time.monotonic()
                poll = getattr(backend.imu, "last_poll", None)
                if poll:
                    report["imu_poll"] = dict(
                        completed_s=poll[0], consecutive_empty=poll[1]
                    )
            if stages:
                stages.finish("failed", str(exc) or type(exc).__name__)
            if isinstance(exc, ServoVoltageError):
                report["voltage_fault"] = exc.details
            if isinstance(exc, StaleImuError):
                report["imu_fault"] = exc.details
            if (
                supported
                and report["all_torque_enabled"]
                and isinstance(exc, (ServoVoltageError, ServoStateError))
            ):
                qualify_walk.protection_warning(exc, report, kwargs.get("warn"))

                def after_release(imu):
                    stages.begin("post_release_imu", detail="Up to 1 s.")
                    qualify_walk.record_after_release(
                        imu,
                        report,
                        clock=kwargs.get("clock", time.monotonic),
                        sleep=kwargs.get("sleep", time.sleep),
                    )
                    if "post_release_imu_error" in report:
                        stages.finish("failed", report["post_release_imu_error"])

            raise
        finally:
            try:
                try:
                    if stages:
                        stages.begin(
                            "release" if report["all_torque_enabled"] else "close"
                        )
                finally:
                    # A logging error must never prevent torque release.
                    report["shutdown_requested_s"] = time.monotonic()
                    try:
                        if after_release is None:
                            backend.close()
                        else:
                            backend.close(after_release=after_release)
                    except Exception as exc:
                        report["shutdown_error"] = str(exc)
                        raise
                    report["shutdown_complete_s"] = time.monotonic()
                    report["shutdown_complete"] = True
                if stages:
                    stages.finish()
            finally:
                if restore_gc:
                    gc.enable()
                if supported and diagnose_timing:
                    report["imu_timing_events"] = list(backend.imu.timing_events)
                report["delivery_trace"] = {
                    role: w.delivery_trace for role, w in backend.workers.items()
                }
                report["release_checks"] = {
                    role: worker.release_checks
                    for role, worker in backend.workers.items()
                    if getattr(worker, "release_checks", None)
                }
                if supported:
                    report["delivery_progress"] = {}
                    for role, worker in backend.workers.items():
                        monitor = getattr(worker, "delivery_progress", None)
                        if monitor is not None:
                            report["delivery_progress"][role] = monitor.snapshot()
                            report["warnings"].extend(monitor.late_writes)
        for worker in backend.workers.values():
            if worker.error:
                raise RuntimeError(worker.error)
        if stand or supported:
            if stages:
                stages.begin("replay")
            qualify_stand.assess(
                report,
                backend.build,
                backend.contract,
                walk_policy=policy if walk else None,
                measure_stand=measure_stand,
                setup_stand=setup_stand,
            )
        elif not elbows:
            assess(backend, report)
    except (Exception, KeyboardInterrupt) as exc:
        reason = str(exc) or type(exc).__name__
        if reason not in report["errors"]:
            report["errors"].append(reason)
        if stages:
            stages.finish("failed", reason)
    report["release_verified"] = (
        report["all_torque_enabled"] and report["shutdown_complete"]
    )
    held = report.get("held_home")
    if held and "alignment_ticks" in held:
        trace = report["delivery_trace"]["upper_body"] or ()
        held["alignment_writes"] = sum(
            b["writes"] for b in trace[: held["alignment_ticks"]]
        )
    report["io_retries"] = {
        role: dict(read=w.bus.read_retries, write=w.bus.write_retries)
        for role, w in backend.workers.items()
        if isinstance(getattr(w, "bus", None), ServoIO)
    }
    if (stand or supported) and "warnings" in report:
        for role, checks in report.get("release_checks", {}).items():
            for sid, attempts in checks.items():
                if len(attempts) > 1 and attempts[-1]["loaded"] is False:
                    report["warnings"].append(
                        dict(
                            kind="release_recovered",
                            bus=role,
                            id=sid,
                            attempts=len(attempts),
                        )
                    )
        for role, counts in report["io_retries"].items():
            if counts["read"] or counts["write"]:
                report["warnings"].append(dict(kind="io_retries", bus=role, **counts))
        for event in report["encoder_events"]:
            if event["decision"] == "confirmed_in_range":
                report["warnings"].append(
                    dict(kind="encoder_spike", joint=event["joint"], id=event["id"])
                )
            elif event["decision"] == "hold_joint":
                # Isolation can clear between two control ticks.
                report["warnings"].append(
                    dict(
                        kind="encoder_rejected",
                        joint=event["joint"],
                        id=event["id"],
                        units=event["suspect"]["units"],
                        target_units=event["target_units"],
                    )
                )
    # A later stop should not erase earlier complete elbow strokes.
    if elbows and "samples" in report and report["shutdown_complete"]:
        try:
            elbow_comparison.assess(backend, report)
        except (ValueError, RuntimeError) as exc:
            report["errors"].append(str(exc))
    report["passed"] = not report["errors"] and report["release_verified"]
    if stand or supported:
        report["completed"] = report["passed"]
        report["passed"] = (
            report["completed"]
            and report["pose_verified"]
            and report["command_trace_verified"]
        )
        if report["ticks"] and "standing_orientation" not in report:
            orientation = qualify_stand.standing_orientation(report["ticks"])
            if orientation:
                report["standing_orientation"] = orientation
        if supported:
            report["execution_passed"] = report["passed"]
            report["passed"] = (
                report["execution_passed"]
                and report["stability"]["passed"]
                and (
                    not measure_stand
                    or setup_stand
                    or (
                        report["pitch_in_range"] is not False
                        and report["level_comparison"]["within_tolerance"]
                    )
                )
            )
        if stages:
            stages.finish("done" if report["passed"] else "unverified")
    return report


def main(*, setup_stand=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--elbows", action="store_true")
    mode.add_argument("--hold-42", action="store_true")
    mode.add_argument("--stand", action="store_true")
    mode.add_argument(
        "--stand-sha256" if setup_stand else "--measure-stand",
        dest="measure_stand",
        metavar="STAND_SHA256",
    )
    mode.add_argument(
        "--walk",
        metavar="STAND_SHA256",
        help="One supported trial pinned to the Mac's standing record",
    )
    parser.add_argument("--reviewed-delivery")
    parser.add_argument("--speed", type=float, metavar="M/S")
    parser.add_argument("--tempo", choices=("half", "normal"))
    parser.add_argument("--diagnose-timing", action="store_true")
    args = parser.parse_args()
    if setup_stand and not args.measure_stand:
        parser.error("Standing setup requires the reviewed stand digest")
    if args.reviewed_delivery is not None and not args.stand:
        parser.error("--reviewed-delivery requires --stand")
    if args.walk is None and (args.speed is not None or args.tempo is not None):
        parser.error("--speed and --tempo require --walk")
    session = args.session
    if not sys.stdin.isatty():
        parser.error("Powered delivery requires an attended terminal")
    bundle = PolicyBundle.load(session / "bundle")
    build = HardwareBuild.load(session / "motors.yml", bundle.contract)
    walk = args.walk is not None
    measure_stand = args.measure_stand is not None
    supported = walk or measure_stand
    policy = None
    if supported:
        from wr2.tools import qualify_walk

    if walk:
        policy = qualify_walk.load_policy(
            bundle, speed=args.speed, tempo=args.tempo or qualify_walk.DEFAULT_TEMPO
        )
    if not summarize(
        session / "ticks.jsonl",
        build,
        bundle.contract,
        stand=args.stand,
        walk=supported,
        walk_policy=policy,
        diagnostic_only=args.stand or measure_stand,
    )["passed"]:
        parser.error("Read-only qualification failed")

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    options = {}
    output = nullcontext()
    if supported:
        from wr2.tools.stand_feedback import terminal_stream

        output = terminal_stream()
        print(
            "[Pi] Checking standing evidence and servo limits, then verifying torque OFF.",
            flush=True,
        )
        options = qualify_walk.evidence(
            session.parent, build, bundle, measure_stand=measure_stand
        )
        if options["stand_sha256"] != (args.walk if walk else args.measure_stand):
            parser.error(
                "Pi standing evidence differs from the Mac. No torque enabled."
            )
    elif args.stand:
        from wr2.tools.qualify_stand import delivery_evidence
        from wr2.tools.stand_feedback import warning_stream

        output = warning_stream()
        try:
            options = delivery_evidence(
                session.parent, build, bundle, reviewed_delivery=args.reviewed_delivery
            )
        except (
            ValueError,
            KeyError,
            OSError,
            RuntimeError,
            IndexError,
            TypeError,
        ) as exc:
            parser.error(f"Standing preflight failed. No torque enabled. {exc}")
    path = session / (
        "standing_setup.json"
        if setup_stand
        else "standing_orientation.json"
        if measure_stand
        else "walk.json"
        if walk
        else "stand.json"
        if args.stand
        else "elbows.json"
        if args.elbows
        else "delivery.json"
    )
    initialization = {}
    try:
        limits, voltage_limits = check_buses(
            build, walk=supported, initialization=initialization
        )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        # No worker was started. Do not claim to have released pre-existing torque.
        with path.open("x") as stream:
            json.dump(
                dict(
                    passed=False,
                    completed=False,
                    preflight_only=True,
                    initial_torque_reset=initialization,
                    all_torque_enabled=False,
                    release_verified=False,
                    errors=[str(exc)],
                    fault=dict(
                        stage="bus_preflight",
                        error_type=type(exc).__name__,
                        message=str(exc),
                    ),
                ),
                stream,
            )
        print_warning(f"Servo preflight failed before arming. {exc}")
        return 1
    if supported:
        options["voltage_limits"] = voltage_limits
        options["diagnose_timing"] = args.diagnose_timing
    elif args.elbows:
        from wr2.tools.elbow_comparison import elbow_build

        build = elbow_build(build)
    elif not args.stand:
        policy = WalkPolicy(
            bundle.contract,
            OnnxPolicy(bundle),
            action_delay_steps=bundle.contract.training_action_delay_steps,
        )
    with path.open("x") as stream, output as send:
        if supported:

            def confirm(prompt):
                # Queue the prompt behind startup messages so it stays readable.
                send(prompt.rstrip())
                return input()

            options["confirm"] = confirm
            options["warn"] = lambda message: send(f"WARNING {message}")
            options["progress"] = send
        elif args.stand:
            options["warn"] = send
        result = run_check(
            RealWorld(bundle.contract, build),
            policy,
            limits,
            elbows=args.elbows,
            hold_42=args.hold_42,
            stand=args.stand,
            walk=walk,
            measure_stand=measure_stand,
            setup_stand=setup_stand,
            **options,
        )
        result["initial_torque_reset"] = initialization
        json.dump(result, stream, default=json_value, allow_nan=False)
    label = "Elbow comparison" if args.elbows else "Delivery test"
    if setup_stand:
        label = "Standing setup and release checks"
    elif measure_stand:
        label = "Standing measurement and stability checks"
    elif walk:
        label = "Walking execution and final stance checks"
    elif args.stand:
        label = "Suspended standing test"
    elif args.hold_42:
        label = "18-servo delivery with ID 42 holding home"
    if (
        supported
        and result["passed"]
        and any(w["kind"] == "servo_voltage" for w in result["warnings"])
    ):
        print_warning(
            f"{label} completed with voltage warnings. Inspect the power system before further motion."
        )
    elif args.stand and result["completed"] and not result["passed"]:
        print_warning(
            "Suspended test completed and released torque. Pose or command verification incomplete."
        )
    else:
        print(f"{label} passed." if result["passed"] else f"{label} did not pass.")
    for reason in result["errors"]:
        print(reason)
    if not result["shutdown_complete"]:
        print("Cut servo power. Shutdown was not confirmed.")
    return 0 if result["completed" if args.stand else "passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
