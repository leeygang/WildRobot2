"""Pi-side, operator-attended command delivery test on a supported WR2."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import time

import numpy as np

from wr2.actuation.servo_io import RETRIES, ServoIO
from wr2.policies.bundle import OnnxPolicy, PolicyBundle
from wr2.policies.run_policy import json_value
from wr2.policies.walk import WalkPolicy
from wr2.sim.real_world import HardwareBuild, RealWorld, startup_target
from wr2.tools import servo_setup
from wr2.tools.qualify_runtime import summarize


# 0.24 degrees per tick at 50 Hz is 12 degrees/s, below setup's 20 degrees/s.
TRAVEL = 10
HOLD = 50
STEPS = 3 * HOLD + 2 * TRAVEL
TOLERANCE = servo_setup.POSITION_TOLERANCE
RIGHT_ELBOW = "right_elbow_pitch"


class HomeOffset(RuntimeError):
    """Valid passive encoder feedback outside the initial home tolerance."""


def check_buses(build):
    """Read the actual EEPROM stops before handing each bus to its worker."""
    limits = {}
    for role, motors in build.boards.items():
        port = build.config["boards"][role]["port"]
        if subprocess.run(["fuser", port], capture_output=True).returncode != 1:
            raise RuntimeError(f"Busy or inaccessible servo port {port}")
        with closing(ServoIO.wrap(servo_setup.open_bus(port))) as bus:
            for motor in motors:
                sid = motor.servo_id
                bounds = bus.read_angle_limits(sid)
                mode = bus.read_motor_mode(sid)
                if (
                    bus.read_id(sid) != sid
                    or not mode
                    or mode[0] != 0
                    or not bounds
                    or not 0 <= bounds[0] < bounds[1] <= 1000
                    or servo_setup.read_torque_state(bus, sid) is not False
                ):
                    raise RuntimeError(
                        f"Check ID, mode, limits and torque-off for {motor.name} (ID {sid})"
                    )
                limits[motor.name] = bounds
    return limits


def plan(backend, observation, limits, *, home_joint=None):
    """Reserve a safe excursion or the fixed home target for each powered joint."""
    c = backend.contract
    start = startup_target(c, observation.joint_position_rad, home_joint=home_joint)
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
            if motor.name == home_joint:
                sign = 0
                if origin != round(motor.zero_unit) or not lo <= origin <= hi:
                    raise RuntimeError(
                        "Servo 42 calibrated zero must match a reachable policy home"
                    )
                if low <= raw <= high and abs(raw - origin) > TOLERANCE:
                    raise HomeOffset(
                        f"Power off and reposition servo 42 within {TOLERANCE} units of home {origin}. "
                        f"Measured {raw:g}."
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


def plan_home_hold(backend, initial, limits, held_index, held, sleep):
    """Recheck passive alignment using new samples, without issuing a command."""
    readings = []
    held.setdefault("preflight_units", []).append(readings)
    last = None
    for attempt in range(RETRIES + 1):
        state = backend.last_diagnostics["buses"]["upper_body"]
        stamp = state["position_time_s"][held_index]
        if last is not None and stamp <= last:
            raise RuntimeError(
                "Servo 42 alignment recheck received no fresh encoder sample"
            )
        last = stamp
        readings.append(float(state["position_units"][held_index]))
        try:
            start, direction = plan(backend, initial, limits, home_joint=RIGHT_ELBOW)
            return initial, start, direction
        except HomeOffset:
            if attempt == RETRIES:
                raise
            print(
                f"Servo 42 at {readings[-1]:g}, home {held['target_units']}. "
                f"Read-only alignment retry {attempt + 1}/{RETRIES}.",
                flush=True,
            )
            sleep(servo_setup.SETTLE_INTERVAL_S)
            initial = checked_feedback(backend)


def settled_positions(backend, ticks):
    """Check three distinct encoder samples per joint during the end of a hold."""
    result = {}
    for role, motors in backend.build.boards.items():
        for j, motor in enumerate(motors):
            samples = {}
            for tick in reversed(ticks[-HOLD:]):
                state = tick["buses"][role]
                samples[state["position_time_s"][j]] = state["position_units"][j]
                if len(samples) == servo_setup.STABLE_READINGS:
                    break
            target = ticks[-1]["target_units"][role][j]
            if len(samples) < servo_setup.STABLE_READINGS or any(
                abs(v - target) > TOLERANCE for v in samples.values()
            ):
                raise RuntimeError(
                    f"{motor.name} failed to settle at {target}. Readings {list(samples.values())}"
                )
            result[motor.name] = float(median(samples.values()))
    return result


def checked_feedback(backend):
    period = backend.control_period_s
    timing = backend.build.config["timing"]
    obs = backend.read()
    for role, worker in backend.workers.items():
        if worker.replaced_targets:
            raise RuntimeError(f"Target replaced before delivery on {role}")
        if worker.delivery_trace:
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
    home_joint = RIGHT_ELBOW if hold_42 else None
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
        home_units = round(upper[held_index].zero_unit)
        report["held_home"] = dict(joint=RIGHT_ELBOW, id=42, target_units=home_units)
        report["scope"] = (
            "18 moving servos and ID 42 holding home. Right elbow travel remains unqualified."
        )
        motion = (
            f"All 19 servos will enable torque. ID 42 will hold home at {home_units} units.\n"
            "The other 18 servos will move 2.4 degrees,\n"
        )
    backend.start()
    initial = backend.wait_ready()
    if hold_42:
        initial, preview, _ = plan_home_hold(
            backend, initial, limits, held_index, report["held_home"], sleep
        )
        # The commanded home is constant, so compare raw feedback across ARM.
        elbow_before = backend.last_diagnostics["buses"]["upper_body"][
            "position_units"
        ][held_index]
    else:
        preview, _ = plan(backend, initial, limits)
    # Initialize ONNX and its observation history before enabling torque.
    policy.step(initial, (0, 0, 0))
    policy.reset()
    answer = confirm(
        "POWERED TEST. Secure the torso on a rigid support with feet unloaded.\n"
        "Clear all limbs, stop other controllers and keep the power cutoff in reach.\n"
        f"{motion}"
        "return to the legal hold and release torque. Keep clear through release.\n"
        "Initial alignment can add up to 1.2 degrees. Type ARM to start or Enter to cancel: "
    )
    if answer.strip() != "ARM":
        raise RuntimeError("Cancelled before torque enable")
    initial = backend.read()
    if hold_42:
        initial, start, direction = plan_home_hold(
            backend, initial, limits, held_index, report["held_home"], sleep
        )
        elbow_now = backend.last_diagnostics["buses"]["upper_body"]["position_units"][
            held_index
        ]
        if abs(elbow_now - elbow_before) > TOLERANCE:
            raise RuntimeError("Servo 42 moved during confirmation. No torque enabled.")
    else:
        start, direction = plan(backend, initial, limits)
    if np.max(np.abs(start - preview)) > TOLERANCE * c.command_resolution_rad + 1e-7:
        raise RuntimeError(
            "Pose changed while waiting for confirmation. No torque enabled."
        )
    for worker in backend.workers.values():
        worker.delivery_trace = []
    report["start_units"] = backend._target_units(start)
    report["out_units"] = backend._target_units(start + TRAVEL * direction)
    backend._hold_start_pose(initial, home_joint=home_joint)
    report["all_torque_enabled"] = True
    holds = []
    previous = None
    for index in range(STEPS):
        begin = clock()
        if previous is not None and begin - previous > deadline:
            raise RuntimeError("Delivery tick deadline exceeded")
        previous = begin
        obs = checked_feedback(backend)
        if hold_42:
            state = backend.last_diagnostics["buses"]["upper_body"]
            raw = float(state["position_units"][held_index])
            temp = float(state["health"][held_index, 0])
            held = report["held_home"]
            held.setdefault("start_temperature_c", temp)
            held["max_temperature_c"] = max(temp, held.get("max_temperature_c", temp))
            held["max_error_units"] = max(
                held.get("max_error_units", 0), abs(raw - home_units)
            )
            if held["max_error_units"] > TOLERANCE:
                raise RuntimeError(
                    f"Servo 42 moved outside the home hold. Target {home_units}, measured {raw:g}"
                )
        if (
            np.max(np.abs(obs.joint_position_rad - start))
            > (TRAVEL + TOLERANCE) * c.command_resolution_rad + 1e-7
        ):
            raise RuntimeError("Measured movement exceeds the supported test envelope")
        policy.step(obs, (0, 0, 0))
        offset = max(0, min(TRAVEL, index - HOLD + 1, STEPS - HOLD - index - 1))
        if clock() - begin > deadline:
            raise RuntimeError("Delivery deadline exceeded before submission")
        backend.write_joint_targets(start + direction * offset)
        backend.last_diagnostics["tick_s"] = begin
        backend.last_diagnostics["observation_s"] = obs.time_s
        ticks.append(backend.last_diagnostics)
        if index + 1 in (HOLD, 2 * HOLD + TRAVEL, STEPS):
            holds.append(settled_positions(backend, ticks))
        finish_tick(begin, period, deadline, clock, sleep)
    report["settled_units"] = holds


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
    for role, worker in backend.workers.items():
        batches = worker.delivery_trace
        held = report.get("held_home") if role == "upper_body" else None
        moving_count = len(worker.motors) - int(held is not None)
        moving = [b for b in batches if b["writes"]]
        if (
            len(batches) != STEPS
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


def run_check(backend, policy, limits, *, elbows=False, hold_42=False, **kwargs):
    report = dict(
        passed=False,
        errors=[],
        ticks=[],
        metrics={},
        all_torque_enabled=False,
        shutdown_complete=False,
    )
    try:
        try:
            if elbows and hold_42:
                raise ValueError("Cannot hold servo 42 during elbow comparison")
            if elbows:
                from wr2.tools import elbow_comparison

                elbow_comparison.exercise(backend, limits, report, **kwargs)
            else:
                exercise(backend, policy, limits, report, hold_42=hold_42, **kwargs)
        finally:
            backend.close()
            report["shutdown_complete"] = True
        for worker in backend.workers.values():
            if worker.error:
                raise RuntimeError(worker.error)
        if not elbows:
            assess(backend, report)
    except (Exception, KeyboardInterrupt) as exc:
        report["errors"].append(str(exc) or type(exc).__name__)
    report["release_verified"] = (
        report["all_torque_enabled"] and report["shutdown_complete"]
    )
    report["delivery_trace"] = {
        role: w.delivery_trace for role, w in backend.workers.items()
    }
    report["io_retries"] = {
        role: dict(read=w.bus.read_retries, write=w.bus.write_retries)
        for role, w in backend.workers.items()
        if isinstance(getattr(w, "bus", None), ServoIO)
    }
    # A later stop should not erase earlier complete elbow strokes.
    if elbows and "samples" in report and report["shutdown_complete"]:
        try:
            elbow_comparison.assess(backend, report)
        except (ValueError, RuntimeError) as exc:
            report["errors"].append(str(exc))
    report["passed"] = not report["errors"] and report["release_verified"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--elbows", action="store_true")
    mode.add_argument("--hold-42", action="store_true")
    args = parser.parse_args()
    session = args.session
    if not sys.stdin.isatty():
        parser.error("Powered delivery requires an attended terminal")
    bundle = PolicyBundle.load(session / "bundle")
    build = HardwareBuild.load(session / "motors.yml", bundle.contract)
    if not summarize(session / "ticks.jsonl", build, bundle.contract)["passed"]:
        parser.error("Read-only qualification failed")

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    limits = check_buses(build)
    if args.elbows:
        from wr2.tools.elbow_comparison import elbow_build

        build = elbow_build(build)
        policy = None
    else:
        policy = WalkPolicy(
            bundle.contract,
            OnnxPolicy(bundle),
            action_delay_steps=bundle.contract.training_action_delay_steps,
        )
    path = session / ("elbows.json" if args.elbows else "delivery.json")
    with path.open("x") as stream:
        result = run_check(
            RealWorld(bundle.contract, build),
            policy,
            limits,
            elbows=args.elbows,
            hold_42=args.hold_42,
        )
        json.dump(result, stream, default=json_value, allow_nan=False)
    label = "Elbow comparison" if args.elbows else "Delivery test"
    if args.hold_42:
        label = "18-servo delivery with ID 42 holding home"
    print(f"{label} passed." if result["passed"] else f"{label} did not pass.")
    for reason in result["errors"]:
        print(reason)
    if not result["shutdown_complete"]:
        print("Cut servo power. Shutdown was not confirmed.")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
