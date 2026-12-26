"""One attended, harness-supported forward policy trial. No change to general arming."""

import json
import math
import time

import numpy as np
import yaml

from wr2.policies.bundle import OnnxPolicy, file_sha256
from wr2.policies.walk import WalkPolicy, torso_euler
from wr2.sim.interface import RobotObservation
from wr2.sim.real_world import ServoVoltageError
from wr2.tools.qualify_delivery import TOLERANCE, checked_feedback, finish_tick
from wr2.tools.stand_feedback import MAX_TRACKING_UNITS

WALK_TICKS = 50


class WalkStages:
    """Record Pi stage boundaries, including partial stages when a trial stops."""

    labels = {
        "startup": "Read the current pose with torque off",
        "confirm": "Wait for WALK and recheck the pose",
        "arm": "Enable torque at measured positions",
        "zero": "Move all 19 servos to calibrated zero",
        "verify_zero": "Verify calibrated zero",
        "prepare": "Move into the bent-knee standing pose",
        "verify": "Verify standing targets",
        "stand": "Hold standing before policy control",
        "walk": "Walking policy controls the 12 leg joints",
        "release": "Release torque and verify all buses",
        "close": "Close devices",
        "post_release_imu": "Record IMU only after torque release",
        "replay": "Verify recorded commands and policy outputs",
    }

    def __init__(self, report, period, clock, send):
        self.report = report
        self.period = period
        self.clock = clock
        self.send = send
        self.current = None
        report["stages"] = []

    def begin(self, name, ticks=None, detail=""):
        self.finish()
        now = self.clock()
        self.current = dict(
            stage=name, start_s=now, start_tick=len(self.report["ticks"])
        )
        self.report["stages"].append(self.current)
        if ticks is not None:
            self.current.update(planned_ticks=ticks, planned_s=ticks * self.period)
            detail = f"{ticks} ticks, {ticks * self.period:.2f} s. {detail}".strip()
        if self.send:
            self.send(f"[{name}] START  {self.labels[name]}. {detail}".rstrip())

    def finish(self, status="done", reason=""):
        stage = self.current
        if stage is None:
            return
        self.current = None
        end = self.clock()
        stage.update(end_s=end, elapsed_s=end - stage["start_s"], status=status)
        if reason:
            stage["reason"] = reason
        count = ""
        if "planned_ticks" in stage:
            stage["completed_ticks"] = len(self.report["ticks"]) - stage["start_tick"]
            count = f"{stage['completed_ticks']}/{stage['planned_ticks']} ticks, "
        if self.send:
            self.send(
                f"[{stage['stage']}] {status.upper()}  {count}{stage['elapsed_s']:.2f} s  {reason}".rstrip()
            )


def command(c):
    # 0.10 m/s on ToddlerBot, scaled to WR2. A fixed one-second workload.
    cmd = [0.1 * c.normalization_scale, 0.0, 0.0]
    if (
        not math.isclose(c.control_period_s, 0.02)
        or np.any(np.asarray(cmd) < c.command_lower)
        or np.any(np.asarray(cmd) > c.command_upper)
    ):
        raise ValueError("Unsupported forward trial for this policy contract")
    return cmd


def load_policy(bundle):
    # ToddlerBot MJXPolicy uses the current action on real hardware. WalkPolicy
    # still builds the historical action features at the trained delay.
    try:
        actor = OnnxPolicy(bundle)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Run --walk with uv run --extra runtime for ONNX inference and replay"
        ) from exc
    return WalkPolicy(bundle.contract, actor, action_delay_steps=0)


def protection_warning(exc, report, warn):
    if isinstance(exc, ServoVoltageError):
        kind = "eeprom_voltage"
        details = exc.details.copy()
        rejected = details.pop("readings")
        readings = [dict(r, **details) for r in rejected]
    else:
        kind, readings = exc.kind, exc.readings
    for reading in readings:
        if kind == "eeprom_voltage":
            low, high = reading["range_v"]
            cause = (
                f"{reading['voltage_v']:.3f} V outside EEPROM limits {low:g}–{high:g} V"
            )
        elif kind == "overtemperature":
            cause = (
                f"{reading['temperature_c']:g}°C at or above {reading['limit_c']:g}°C"
            )
        else:
            cause = "unexpected torque loss"
        message = (
            f"{reading['bus']} {reading['joint']} (ID {reading['id']}) "
            f"{cause}. Releasing torque. Keep WR2 supported."
        )
        report["warnings"].append(dict(kind=kind, message=message, **reading))
        if warn:
            warn(message)


def record_after_release(imu, report, *, clock, sleep):
    """Collect one second of passive IMU data after the motor buses have closed."""
    start = clock()
    report["motors_released_s"] = start
    samples = report["post_release_imu"] = []
    try:
        for _ in range(WALK_TICKS):
            if clock() - start >= 1.0:
                break
            reading = imu.read()
            if reading is not None:
                stamp = reading.quaternion_time_s
                if stamp >= start and (not samples or stamp > samples[-1]["sample_s"]):
                    roll, pitch, _ = np.degrees(torso_euler(reading.quaternion))
                    rate = np.degrees(reading.angular_velocity[1])
                    if not np.isfinite([stamp, roll, pitch, rate]).all():
                        raise ValueError("Invalid post-release IMU sample")
                    samples.append(
                        dict(
                            sample_s=stamp,
                            roll_deg=float(roll),
                            pitch_deg=float(pitch),
                            pitch_rate_deg_s=float(rate),
                        )
                    )
            sleep(min(1 / WALK_TICKS, max(0, start + 1 - clock())))
        if not samples:
            report["post_release_imu_error"] = "No fresh IMU samples after release"
    except (RuntimeError, ValueError, OSError) as exc:
        report["post_release_imu_error"] = str(exc)


def mock_preview(policy):
    """Run the actual actor at the trial command with ideal joint following."""
    from wr2.policies.run_policy import MockBackend

    c = policy.contract
    io = MockBackend(c)
    io.arm()
    policy.reset()
    steps = []
    try:
        for _ in range(WALK_TICKS):
            target, _ = policy.step(io.read(), command(c))
            steps.append(float(np.max(np.abs(target - io.position))))
            io.write_joint_targets(target)
    finally:
        io.close()
    return dict(
        scope="Ideal joint following only. No hardware or balance simulation.",
        ticks=len(steps),
        first_step_deg=math.degrees(steps[0]),
        peak_step_deg=math.degrees(max(steps)),
    )


def evidence(root, build, bundle, *, host=None):
    """Replay the latest stand independently on each machine before offering motion."""
    from wr2.tools.qualify_stand import assess

    for path in sorted(root.glob("*/stand.json"), reverse=True):
        session = path.parent
        if host is None:
            prior = json.loads((session / "bundle/manifest.json").read_text())
        else:
            manifest = json.loads((session / "manifest.json").read_text())
            if manifest["host"] != host:
                continue
            prior = manifest["bundle"]
        if (
            prior["sha256"] != bundle.manifest["sha256"]
            or yaml.safe_load((session / "motors.yml").read_text()) != build.config
        ):
            raise ValueError(
                "Latest standing test used a different bundle or hardware configuration"
            )
        stand = json.loads(path.read_text())
        if stand["errors"] or not all(
            stand.get(k) is True
            for k in (
                "passed",
                "completed",
                "pose_verified",
                "command_trace_verified",
                "all_torque_enabled",
                "shutdown_complete",
                "release_verified",
            )
        ):
            raise ValueError(
                f"Standing session {session.name} did not pass with verified release"
            )
        assess(stand, build, bundle.contract)
        if not stand["pose_verified"] or not stand["command_trace_verified"]:
            raise ValueError("Standing trace did not verify")
        result = dict(
            stand_session=session.name,
            stand_sha256=file_sha256(path),
            delivery_session=stand["delivery_session"],
        )
        if "delivery_review" in stand:
            result["delivery_review"] = stand["delivery_review"]
        return result
    raise ValueError(
        "A matching verified standing test is required before supported walking"
    )


def preview(c, report, rows, zero_steps, steps):
    lines = [
        "SUPPORTED WALK. Use an overhead harness that can take the full weight at any moment.",
        "Support the torso upright over a level, nonslip surface. Allow full knee extension and forward travel.",
        "Check that every limb can move freely to zero from its present pose. Clear any obstruction before proceeding.",
        "Keep hands clear, secure head and neck, stop other controllers and keep a physical power cutoff in reach.",
        f"Standing evidence {report['stand_session']}. Check the starting pose below.",
        "ID   Joint                    Measured    Zero   Standing",
    ]
    lines.extend(
        f"{r['id']:2}   {name:23}  {r['measured']:6g}    {r['back']:4}       {r['home']:4}"
        for name, r in rows.items()
    )
    if "delivery_review" in report:
        name = report["delivery_review"]["joint"]
        lines.append(
            f"Previously reviewed short travel on {name}. This joint will now follow the walking policy."
        )
    lines.extend(
        [
            f"Move all 19 servos to calibrated zero over {zero_steps * c.control_period_s:.2f}s, then verify for 1s.",
            f"After zero is verified, move to standing over {steps * c.control_period_s:.2f}s, verify for 1s and hold for 5s.",
            f"Then {WALK_TICKS} policy ticks at 50 Hz, forward {command(c)[0]:.5f} m/s, no added delay.",
            "The policy controls 12 leg joints. Waist and arms including ID 42 hold home.",
            f"While powered, readings outside {c.voltage_range_v[0]:g}–{c.voltage_range_v[1]:g} V warn.",
            f"EEPROM voltage faults, temperature at {c.temperature_shutdown_c:g}°C or torque loss warn and release torque.",
            "After verified release on these faults, IMU recording continues for one second.",
            "Torque releases immediately at the end or on fault, possibly mid-step. No return to zero.",
            "Confirm the harness can catch WR2. Ctrl-C requests shutdown. Use the physical cutoff for an emergency.",
            "Type WALK to authorize this one trial, or press Enter to cancel: ",
        ]
    )
    return "\n".join(lines)


def _check_pose(build, buses, report, *, starting):
    for role, motors in build.boards.items():
        state = buses[role]
        for j, m in enumerate(motors):
            raw = state["position_units"][j]
            lo, hi = report["limits"][m.name]
            if not lo <= raw <= hi:
                raise RuntimeError(f"{m.name} outside installed travel")
            if starting or role == "upper_body":
                limit = TOLERANCE if role == "upper_body" else MAX_TRACKING_UNITS
                if abs(raw - report["joints"][m.name]["home"]) > limit:
                    raise RuntimeError(f"{m.name} outside standing hold tolerance")


def active(
    backend,
    policy,
    report,
    *,
    walk_voltage,
    stages,
    clock=time.monotonic,
    sleep=time.sleep,
):
    """Only reached after an uninterrupted, verified standing preparation."""
    if report["unverified_joints"]:
        raise RuntimeError(
            f"Walking withheld. Unverified standing joints {report['unverified_joints']}"
        )
    c = backend.contract
    cmd = command(c)
    report["walk_command"] = cmd
    report["action_delay_steps"] = policy.action_delay_steps
    period = c.control_period_s
    deadline = period + backend.build.config["timing"]["max_cycle_overrun_s"]
    policy.reset()
    ticks = report["ticks"]
    stages.begin(
        "walk", WALK_TICKS, f"Forward {cmd[0]:.5f} m/s. Torque releases at the end."
    )
    for index in range(WALK_TICKS):
        start = clock()
        if start - ticks[-1]["tick_s"] > deadline:
            raise RuntimeError("Walking control interval exceeded the deadline")
        obs = checked_feedback(backend, walk_voltage=walk_voltage)
        diag = backend.last_diagnostics
        _check_pose(backend.build, diag["buses"], report, starting=index == 0)
        if diag["imu"]["sample_count"] <= ticks[-1]["imu"]["sample_count"]:
            raise RuntimeError("Walking IMU did not advance")
        before = clock()
        target, values = policy.step(obs, cmd)
        inferred = clock()
        units = backend._target_units(target)
        for role, motors in backend.build.boards.items():
            for j, m in enumerate(motors):
                value = units[role][j]
                lo, hi = report["limits"][m.name]
                delta = abs(value - ticks[-1]["target_units"][role][j])
                if (
                    not lo <= value <= hi
                    or delta * c.command_resolution_rad > c.max_target_step_rad + 1e-7
                    or (
                        role == "upper_body"
                        and value != report["joints"][m.name]["home"]
                    )
                ):
                    raise RuntimeError(f"Unsafe walking command for {m.name}")
        if clock() - start > deadline:
            raise RuntimeError("Walking deadline exceeded before submission")
        backend.write_joint_targets(target)
        diag.update(
            phase="walk",
            tick_s=start,
            observation_s=obs.time_s,
            tilt_rad=float(np.arccos(np.clip(-obs.projected_gravity_torso[2], -1, 1))),
            command=cmd,
            joint_position_rad=obs.joint_position_rad,
            joint_velocity_rad_s=obs.joint_velocity_rad_s,
            torso_quat_wxyz=obs.torso_to_world_quat_wxyz,
            gyro_rad_s=obs.angular_velocity_torso_rad_s,
            read_s=before - start,
            inference_s=inferred - before,
            submit_s=clock() - inferred,
            **values,
        )
        ticks.append(diag)
        finish_tick(start, period, deadline, clock, sleep)


def verify(report, build, policy):
    """Recompute the policy and servo mapping from recorded feedback after release."""
    c = policy.contract
    cmd = command(c)
    ticks = report["ticks"][-WALK_TICKS:]
    timing = build.config["timing"]
    deadline = c.control_period_s + timing["max_cycle_overrun_s"]
    previous = report["ticks"][-WALK_TICKS - 1]
    if report["walk_command"] != cmd or report["action_delay_steps"] != 0:
        raise RuntimeError("Incorrect walking profile")
    policy.reset()
    for index, t in enumerate(ticks):
        if t["phase"] != "walk" or list(t["command"]) != cmd:
            raise RuntimeError("Unexpected walking phase or command")
        if (
            t["tick_s"] - previous["tick_s"] > deadline
            or t["imu"]["sample_count"] <= previous["imu"]["sample_count"]
        ):
            raise RuntimeError("Walking control timing or IMU progress failed")
        previous = t
        _check_pose(build, t["buses"], report, starting=index == 0)
        obs = RobotObservation(
            t["observation_s"],
            *(
                np.asarray(t[key], dtype=np.float32)
                for key in (
                    "joint_position_rad",
                    "joint_velocity_rad_s",
                    "torso_quat_wxyz",
                    "gyro_rad_s",
                )
            ),
        )
        target, values = policy.step(obs, cmd)
        for key, expected in values.items():
            if not np.allclose(t[key], expected, atol=1e-5, rtol=0):
                raise RuntimeError(
                    f"Policy replay differs at walking tick {index} for {key}"
                )
        for role, motors in build.boards.items():
            state = t["buses"][role]
            if (
                max(state["position_age_s"]) > timing["max_position_age_s"][role]
                or np.max(state["health_age_s"]) > timing["max_health_age_s"]
            ):
                raise RuntimeError(f"Stale walking feedback on {role}")
            for j, m in enumerate(motors):
                i = c.actuator_names.index(m.name)
                expected = m.safe_units(
                    target[i], c.command_resolution_rad, c.lower_rad[i], c.upper_rad[i]
                )
                low, high = report["limits"][m.name]
                if (
                    not low <= expected <= high
                    or t["target_units"][role][j] != expected
                ):
                    raise RuntimeError(f"Walking target differs for {m.name}")
    report["walk_metrics"] = dict(
        ticks=len(ticks),
        command=cmd,
        action_delay_steps=policy.action_delay_steps,
        max_inference_s=max(t["inference_s"] for t in ticks),
        max_tilt_deg=math.degrees(max(t["tilt_rad"] for t in ticks)),
        max_imu_age_s=max(max(t["imu_age_s"]) for t in ticks),
    )
