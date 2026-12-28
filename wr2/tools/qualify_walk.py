"""One attended, harness-supported forward policy trial. No change to general arming."""

from copy import deepcopy
import json
import math
import time

import numpy as np
import yaml

from wr2.policies.bundle import OnnxPolicy, file_sha256
from wr2.policies.walk import WalkPolicy, torso_euler
from wr2.sensing.icm45686_imu import MAX_SAMPLE_GAP_S, STILL_RATE_RAD_S
from wr2.sim.interface import RobotObservation
from wr2.sim.real_world import HardwareBuild, ServoVoltageError, check_walk_encoders
from wr2.sim.standing_pose import validate_pose
from wr2.tools.qualify_delivery import (
    RIGHT_ELBOW,
    TOLERANCE,
    checked_feedback,
    finish_tick,
)
from wr2.tools.servo_setup import STABLE_READINGS
from wr2.tools.stand_feedback import MAX_TRACKING_UNITS

CONTROL_HZ = 50
WALK_TICKS = 240  # Four nominal 1.2 s phase periods at half tempo.
TEMPO_DIVISORS = {"half": 2, "normal": 1}
DEFAULT_TEMPO = "half"
RETURN_TICKS = 25
HOLD_TICKS = 100
STABILITY_TICKS = 25
# Allow up to ~2.9 degrees of angular travel in the final half-second.
WALK_EXIT_RATE_RAD_S = 0.10
TRIAL_TIMING = (
    f"Walk for {WALK_TICKS / CONTROL_HZ:g} s ({WALK_TICKS} ticks at {CONTROL_HZ} Hz), "
    f"return to standing over {RETURN_TICKS / CONTROL_HZ:g} s, "
    f"then hold for {HOLD_TICKS / CONTROL_HZ:g} s before torque release."
)
PHASE_TICKS = {
    "walk": WALK_TICKS,
    "return_stand": RETURN_TICKS,
    "hold_stand": HOLD_TICKS,
}


class WalkStages:
    """Record Pi stage boundaries, including partial stages when a trial stops."""

    labels = {
        "startup": "Read the current pose with torque off",
        "confirm": "Wait for confirmation and recheck the pose",
        "arm": "Enable torque at measured positions",
        "zero": "Move all 19 servos to calibrated zero",
        "verify_zero": "Verify calibrated zero",
        "prepare": "Move into the bent-knee standing pose",
        "verify": "Verify standing targets",
        "stand": "Hold standing and measure torso pitch and roll",
        "level": "Holding the standing pose for your digital level reading",
        "tune": "Standing setup, torque ON",
        "walk": "Walking policy controls the 12 leg joints",
        "return_stand": "Ease the leg targets back to standing",
        "hold_stand": "Hold standing and measure stability before release",
        "release": "Release torque and verify all buses",
        "close": "Close devices",
        "post_release_imu": "Record IMU only after torque release",
        "replay": "Verify recorded commands and feedback",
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


def command(c, speed=None):
    # Only the default is specified in ToddlerBot units. CLI values are physical.
    forward = 0.06 * c.normalization_scale if speed is None else speed
    # The Paper environment treats commands up to 1e-6 as stationary.
    if not 1e-6 < forward <= c.command_upper[0]:
        raise ValueError(
            f"--speed must be above 0.000001 and at most {c.command_upper[0]:.8f} m/s"
        )
    # The actor receives float32. At the exact upper bound the nearest
    # float32 can round outside the contract, so use its in-range neighbor.
    if float(np.float32(forward)) > c.command_upper[0]:
        forward = float(np.nextafter(np.float32(forward), np.float32(0)))
    cmd = [forward, 0.0, 0.0]
    if (
        not math.isclose(c.control_period_s, 1 / CONTROL_HZ)
        or np.any(np.asarray(cmd) < c.command_lower)
        or np.any(np.asarray(cmd) > c.command_upper)
    ):
        raise ValueError("Unsupported forward trial for this policy contract")
    return cmd


class TrialPolicy(WalkPolicy):
    """Keep the selected forward command and timing together across resets."""

    def __init__(self, contract, actor, *, speed=None, tempo=DEFAULT_TEMPO):
        if tempo not in TEMPO_DIVISORS:
            raise ValueError("--tempo must be half or normal")
        self.tempo = tempo
        self.walk_command = command(contract, speed)
        super().__init__(
            contract, actor, action_delay_steps=0, tempo_divisor=TEMPO_DIVISORS[tempo]
        )

    @property
    def description(self):
        return (
            f"Forward {self.walk_command[0]:.5f} m/s, {self.tempo} tempo, "
            f"{self.gait_cycle_s:.2f} s phase period, "
            f"up to {math.degrees(self.max_target_step_rad):.2f}° per tick."
        )

    @property
    def speed_warning(self):
        if self.walk_command[0] < 0.05 * self.contract.normalization_scale:
            return "Below the forward training range for active walking. WR2 may step in place."
        return None

    @property
    def stance_warning(self):
        c = self.contract
        center = np.asarray(c.action_center_rad)
        low = self.quantize(center - c.action_scale_rad)
        high = self.quantize(center + c.action_scale_rad)
        target = self.quantize(self.standing_target)
        outside = [
            c.actuator_names[i]
            for i in c.active_indices
            if not low[i] <= target[i] <= high[i]
        ]
        if outside:
            return (
                "The saved stance is outside this actor's target range for "
                + ", ".join(outside)
                + ". Expect a change in posture at the first step."
            )
        return None


def load_policy(bundle, *, speed=None, tempo=DEFAULT_TEMPO):
    # ToddlerBot MJXPolicy uses the current action on real hardware. WalkPolicy
    # still builds the historical action features at the trained delay.
    try:
        actor = OnnxPolicy(bundle)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Run --walk with uv run --extra runtime for ONNX inference and replay"
        ) from exc
    return TrialPolicy(bundle.contract, actor, speed=speed, tempo=tempo)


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
        for _ in range(CONTROL_HZ):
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
            sleep(min(1 / CONTROL_HZ, max(0, start + 1 - clock())))
        if not samples:
            report["post_release_imu_error"] = "No fresh IMU samples after release"
    except (RuntimeError, ValueError, OSError) as exc:
        report["post_release_imu_error"] = str(exc)


def schedule():
    for phase, ticks in PHASE_TICKS.items():
        for index in range(ticks):
            yield phase, index


def trial_step(policy, obs, phase, index):
    """One bounded step shared by the device, replay, mock and simulation."""
    if phase == "walk":
        cmd = policy.walk_command
        target, values = policy.step(obs, cmd)
        return target, dict(command=cmd, **values)
    # Freeze the last emitted target and smoothly reduce its offset from home.
    # Do not keep stepping the actor with a zero velocity command.
    home = np.asarray(policy.standing_target, dtype=np.float32)
    if phase == "return_stand":
        u = (index + 1) / RETURN_TICKS
        home = policy.previous_target + u * u * (3 - 2 * u) * (
            home - policy.previous_target
        )
    target = policy.quantize(home)
    return target, dict(target_rad=target.copy())


def mock_preview(policy):
    """Run the actual actor at the trial command with ideal joint following."""
    from wr2.policies.run_policy import MockBackend

    c = policy.contract
    io = MockBackend(c)
    io.position = np.asarray(policy.standing_target, dtype=np.float32)
    io.arm()
    policy.reset()
    steps = []
    previous = policy.previous_target
    try:
        for phase, index in schedule():
            target, _ = trial_step(policy, io.read(), phase, index)
            steps.append(float(np.max(np.abs(target - previous))))
            previous = target
            io.write_joint_targets(target)
        if max(steps) > policy.max_target_step_rad + 1e-7 or not np.array_equal(
            previous, policy.quantize(policy.standing_target)
        ):
            raise RuntimeError(
                "Walking preview exceeded slew limits or missed standing home"
            )
    finally:
        io.close()
    return dict(
        scope="Ideal joint following only. No hardware or balance simulation.",
        ticks=WALK_TICKS,
        phase_ticks=PHASE_TICKS,
        first_step_deg=math.degrees(steps[0]),
        peak_step_deg=math.degrees(max(steps)),
    )


def _pitch_retest(root, host, old, current):
    """Only a verified replacement of the forward level may reuse the mechanical trial."""
    from wr2.tools.calibrate_icm45686 import latest_verifications
    from wr2.tools.icm45686_fit import level_correction

    expected = deepcopy(old)
    imu = expected.get("imu", {})
    refs = imu.get("level_references", {})
    new = current.get("imu", {})
    forward = new.get("level_references", {}).get("forward")
    if not forward or "left-right" not in refs or forward == refs.get("forward"):
        return None
    refs["forward"] = forward
    trim = level_correction(forward, refs["left-right"])
    if np.shape(new.get("level_quat_wxyz")) != (4,) or not np.allclose(
        new["level_quat_wxyz"], trim, atol=1e-6, rtol=0
    ):
        return None
    imu["level_quat_wxyz"] = new["level_quat_wxyz"]
    # The wizard discards old motion-check metadata when the level changes.
    if "axis_map_measurements" not in new:
        imu.pop("axis_map_measurements", None)
    if expected != current:
        return None
    calibration = root.parent.parent / "imu" / "icm45686_calibration"
    check = latest_verifications(current, calibration, host=host).get("forward")
    if not check or check[1].get("passed") is not True:
        raise ValueError(
            "Verify the new front-to-back level using calibration menu 3 → 2"
        )
    return file_sha256(check[0])


def evidence(root, build, bundle, *, host=None, measure_stand=False):
    """Replay the latest stand independently on each machine before offering motion."""
    from wr2.tools.qualify_stand import assess

    records = list(root.glob("*/stand.json"))
    if not measure_stand and build.standing_pose_rad is not None:
        records.extend(root.glob("*/standing_setup.json"))
    for path in sorted(records, reverse=True):
        session = path.parent
        setup = path.name == "standing_setup.json"
        if host is None:
            prior = json.loads((session / "bundle/manifest.json").read_text())
        else:
            manifest = json.loads((session / "manifest.json").read_text())
            if manifest["host"] != host:
                continue
            prior = manifest["bundle"]
        old = yaml.safe_load((session / "motors.yml").read_text())
        verification = None
        if measure_stand and old != build.config:
            verification = _pitch_retest(root, host, old, build.config)
        if prior["sha256"] != bundle.manifest["sha256"] or (
            old != build.config and not verification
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
        recorded = HardwareBuild.load(session / "motors.yml", bundle.contract)
        if setup:
            # A tuning run must trace back to the current mechanical check.
            # Replay it from its original pose, before the tuned file existed.
            parent = evidence(root, build, bundle, host=host, measure_stand=True)
            if any(stand.get(k) != v for k, v in parent.items()):
                raise ValueError("Saved setup does not match its standing evidence")
            assess(
                stand, recorded, bundle.contract, measure_stand=True, setup_stand=True
            )
            c = bundle.contract
            pose = validate_pose(
                stand["saved_pose"],
                c.actuator_names,
                c.lower_rad,
                c.upper_rad,
                c.model_sha256,
            )
            if pose != build.standing_pose_rad or not stand["stability"]["passed"]:
                raise ValueError("Saved stance does not match the stable setup targets")
        elif (
            not measure_stand and recorded.standing_pose_rad != build.standing_pose_rad
        ):
            raise ValueError(
                "Repeat suspended standing with the saved stance before walking"
            )
        else:
            assess(stand, recorded, bundle.contract)
        if not stand["pose_verified"] or not stand["command_trace_verified"]:
            raise ValueError("Standing trace did not verify")
        result = dict(
            stand_session=session.name,
            stand_sha256=file_sha256(path),
            delivery_session=stand["delivery_session"],
        )
        if verification:
            result["forward_verification_sha256"] = verification
        if "delivery_review" in stand:
            result["delivery_review"] = stand["delivery_review"]
        return result
    raise ValueError(
        "A matching verified standing test is required before supported walking"
    )


def preview(c, policy, report, rows, zero_steps, steps):
    measuring = policy is None
    setup = report.get("setup_stand", False)
    title = (
        "STANDING SETUP"
        if setup
        else "STANDING MEASUREMENT ONLY"
        if measuring
        else "SUPPORTED WALK"
    )
    lines = [
        f"{title}. Use an overhead harness that can take the full weight at any moment.",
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
    if "delivery_review" in report and not measuring:
        name = report["delivery_review"]["joint"]
        lines.append(
            f"Previously reviewed short travel on {name}. This joint will now follow the walking policy."
        )
    lines.extend(
        [
            f"Move all 19 servos to calibrated zero over {zero_steps * c.control_period_s:.2f}s, then verify for 1s.",
            f"After zero is verified, move to standing over {steps * c.control_period_s:.2f}s, verify for 1s and hold for 5s.",
        ]
    )
    if setup:
        from wr2.tools.qualify_stand import TUNE_PROMPT

        lines.extend(
            [
                "No steps. After 5 s, wait for READY. Pitch, roll and tilt are displayed for reference.",
                TUNE_PROMPT,
                "Saving releases torque. The stable pose will be used for runtime and future training.",
            ]
        )
    elif measuring:
        pose = report["forward_pose"]
        if pose["pitch_range_deg"] is None:
            lines.append(
                "Saved stance. Check stability and agreement with the digital level."
            )
        else:
            low, high = pose["pitch_range_deg"]
            lines.append(
                f"Forward stance trial. Target torso pitch +{low:g}° to +{high:g}°."
            )
        for name, hip in pose["hips"].items():
            lines.append(
                f"  {name} (ID {hip['id']})  policy home {hip['nominal_units']} → standing {hip['target_units']} units"
            )
        lines.extend(
            [
                "Keep both soles flat. Avoid pulling the torso forward, backward or sideways.",
                "Secure the digital level on a fixed shoulder pad before motion, front to back, in absolute mode.",
                "No steps. After 5 s, torque stays ON for your reading and any requested retry.",
                "Successful capture releases torque. Type q and press Enter to release without measuring.",
                "Keep hands clear. The harness must catch WR2 immediately after entry or on any fault.",
            ]
        )
    else:
        lines.extend(
            [
                policy.description,
                TRIAL_TIMING,
                "One write per changed target. Feedback retries require missing data or a cache older than 200 ms.",
                "The policy controls 12 leg joints. Waist and arms including ID 42 hold home.",
            ]
        )
    lines.extend(
        [
            f"While powered, readings outside {c.voltage_range_v[0]:g}–{c.voltage_range_v[1]:g} V warn.",
            f"EEPROM voltage faults, temperature at {c.temperature_shutdown_c:g}°C or torque loss warn and release torque.",
            "After verified release on these faults, IMU recording continues for one second.",
            "A fault releases torque immediately. Keep the harness in place through release.",
            "Confirm the harness can catch WR2. Ctrl-C requests shutdown. Use the physical cutoff for an emergency.",
            f"Type {'SETUP' if setup else 'MEASURE' if measuring else 'WALK'} to authorize this one trial, or press Enter to cancel: ",
        ]
    )
    return "\n".join(lines)


def _check_pose(build, buses, report, *, starting):
    for role, motors in build.boards.items():
        state = buses[role]
        check_walk_encoders(
            role, state, build.config["timing"]["max_position_age_s"][role]
        )
        for j, m in enumerate(motors):
            raw = state["position_units"][j]
            lo, hi = report["limits"][m.name]
            if not lo <= raw <= hi:
                raise RuntimeError(f"{m.name} outside installed travel")
            if starting or role == "upper_body":
                limit = TOLERANCE if role == "upper_body" else MAX_TRACKING_UNITS
                if abs(raw - report["joints"][m.name]["home"]) > limit:
                    raise RuntimeError(f"{m.name} outside standing hold tolerance")


def _check_imu_progress(previous, diag, stamp, period):
    current, last = diag["imu"], previous["imu"]
    repeated = current["sample_count"] == last["sample_count"]
    times = stamp - np.asarray(diag["imu_age_s"])
    prior = previous["observation_s"] - np.asarray(previous["imu_age_s"])
    if current.get("hold_gap") != last.get("hold_gap"):
        raise RuntimeError("IMU gap outside stationary hold")
    if previous["phase"] == "stand" and (
        max(diag["imu_age_s"]) > period or repeated or np.any(times <= prior)
    ):
        raise RuntimeError(
            "Walking handoff requires a fresh IMU sample within one control period"
        )
    if repeated:
        if not np.allclose(times, prior, rtol=0, atol=1e-9):
            raise RuntimeError("Inconsistent cached walking IMU timestamps")
    elif current["sample_count"] < last["sample_count"] or np.any(times <= prior):
        raise RuntimeError("Walking IMU did not advance")
    return repeated


def active(
    backend,
    policy,
    report,
    *,
    sequence,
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
    report["action_delay_steps"] = policy.action_delay_steps
    period = c.control_period_s
    max_step = round(policy.max_target_step_rad / c.command_resolution_rad)
    timing = backend.build.config["timing"]
    nominal = period + timing["max_cycle_overrun_s"]
    deadline = min(2 * period, timing["command_timeout_s"])
    policy.standing_target = backend.build.standing_pose_rad or c.observation_home_rad
    policy.reset()
    ticks = report["ticks"]
    for phase, index in schedule():
        if index == 0:
            detail = policy.description if phase == "walk" else ""
            stages.begin(phase, PHASE_TICKS[phase], detail)
        start = clock()
        interval = start - ticks[-1]["tick_s"]
        if interval >= timing["command_timeout_s"]:
            raise RuntimeError("Walking control interval exceeded the deadline")
        if interval > nominal:
            walk_voltage.warning(
                "late_tick",
                f"Late {phase} tick {len(ticks)} ({interval * 1000:.2f} ms).",
                tick=len(ticks),
            )
        obs = checked_feedback(backend, walk_voltage=walk_voltage)
        diag = backend.last_diagnostics
        _check_pose(
            backend.build,
            diag["buses"],
            report,
            starting=phase == "walk" and index == 0,
        )
        if _check_imu_progress(ticks[-1], diag, obs.time_s, period):
            walk_voltage.warning(
                "imu_repeat",
                f"Cached IMU sample at tick {len(ticks)}.",
                tick=len(ticks),
            )
        before = clock()
        target, values = trial_step(policy, obs, phase, index)
        inferred = clock()
        units = backend._prepare_joint_targets(target)
        for role, motors in backend.build.boards.items():
            for j, m in enumerate(motors):
                value = units[role][j] = sequence.walk_target(
                    role,
                    m,
                    diag["buses"][role],
                    j,
                    units[role][j],
                    phase,
                    len(ticks),
                    max_step,
                )
                lo, hi = report["limits"][m.name]
                delta = abs(value - ticks[-1]["target_units"][role][j])
                if (
                    not lo <= value <= hi
                    or delta * c.command_resolution_rad
                    > policy.max_target_step_rad + 1e-7
                    or (
                        role == "upper_body"
                        and value != report["joints"][m.name]["home"]
                    )
                ):
                    raise RuntimeError(f"Unsafe walking command for {m.name}")
        expires = min(
            start + deadline,
            obs.time_s
            - max(diag["imu_age_s"])
            + min(timing["max_imu_age_s"], MAX_SAMPLE_GAP_S),
        )
        if clock() >= expires:
            raise RuntimeError("Walking deadline exceeded before submission")
        # Deliver the exact units checked above without a second conversion.
        backend._submit_units(units, (), deadline_s=expires)
        diag.update(
            phase=phase,
            tick_s=start,
            observation_s=obs.time_s,
            tilt_rad=float(np.arccos(np.clip(-obs.projected_gravity_torso[2], -1, 1))),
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
        # A late submission must not compress two targets into a burst.
        end = clock()
        finish_tick(
            end if end - start >= period else start, period, deadline, clock, sleep
        )


def _gyro_rms(ticks):
    speeds = np.linalg.norm([t["gyro_rad_s"] for t in ticks], axis=1)
    return float(np.sqrt(np.mean(speeds**2)))


def assess_stability(report, build, *, gyro_limit_rad_s=STILL_RATE_RAD_S):
    """Score the final half-second. Standing setup keeps its stationary limit."""
    tail = report["ticks"][-STABILITY_TICKS:]
    tilt = math.degrees(max(t["tilt_rad"] for t in tail))
    rms = _gyro_rms(tail)
    missed = []
    protected = {report.get("delivery_review", {}).get("joint"), RIGHT_ELBOW}
    for role, motors in build.boards.items():
        for j, m in enumerate(motors):
            goal = report["joints"][m.name]["home"]
            samples = {}
            for tick in tail:
                state = tick["buses"][role]
                if (
                    state["position_age_s"][j]
                    > build.config["timing"]["max_position_age_s"][role]
                ):
                    continue
                samples[state["position_time_s"][j]] = state["position_units"][j]
            recent = list(samples.values())[-STABLE_READINGS:]
            if len(recent) < STABLE_READINGS or sum(
                abs(v - goal) > TOLERANCE for v in recent
            ) > int(m.name not in protected):
                missed.append(m.name)
    return dict(
        passed=bool(math.isfinite(tilt) and rms <= gyro_limit_rad_s and not missed),
        window_ticks=len(tail),
        max_tilt_deg=tilt,
        tilt_limit_deg=None,
        gyro_rms_rad_s=rms,
        gyro_limit_rad_s=gyro_limit_rad_s,
        unverified_joints=missed,
    )


def physical_review(report, status):
    """Only the operator can verify foot contact, travel and harness loading."""
    execution = report.get("execution_passed", False)
    stable = report.get("stability", {}).get("passed")
    observed = None
    verdict = "failed"
    if (
        status == 0
        and report["passed"]
        and report["release_verified"]
        and execution
        and stable
    ):
        print(
            "Torque release verified. Secure WR2 and switch motor power off before reviewing."
        )
        try:
            answer = (
                input(
                    "Before release, did both feet step in turn, move WR2 forward and finish standing "
                    "without slipping, falling or loading the harness? [y / n / Enter if unsure] "
                )
                .strip()
                .lower()
            )
        except (EOFError, KeyboardInterrupt):
            answer = ""
        observed = {"y": True, "yes": True, "n": False, "no": False}.get(answer)
        verdict = (
            "unverified" if observed is None else ("passed" if observed else "failed")
        )
    return dict(
        execution_passed=execution,
        final_stance_passed=stable,
        operator_confirmed=observed,
        verdict=verdict,
    )


def verify(report, build, policy, sequence):
    """Recompute the policy and servo mapping from recorded feedback after release."""
    c = policy.contract
    cmd = policy.walk_command
    ticks = report["ticks"][-sum(PHASE_TICKS.values()) :]
    timing = build.config["timing"]
    deadline = timing["command_timeout_s"]
    max_step = round(policy.max_target_step_rad / c.command_resolution_rad)
    previous = report["ticks"][-len(ticks) - 1]
    if (
        report["walk_command"] != cmd
        or report["action_delay_steps"] != 0
        or report["tempo_divisor"] != policy.tempo_divisor
        or report.get("tempo", DEFAULT_TEMPO) != policy.tempo
    ):
        raise RuntimeError("Incorrect walking profile")
    policy.standing_target = build.standing_pose_rad or c.observation_home_rad
    policy.reset()
    for tick, ((phase, index), t) in enumerate(
        zip(schedule(), ticks, strict=True), start=len(report["ticks"]) - len(ticks)
    ):
        if t["phase"] != phase or (
            phase != "walk"
            and any(k in t for k in ("action", "command", "actor_input"))
        ):
            raise RuntimeError("Unexpected walking phase or command")
        if t["tick_s"] - previous["tick_s"] >= deadline:
            raise RuntimeError("Walking control timing or IMU progress failed")
        _check_imu_progress(previous, t, t["observation_s"], c.control_period_s)
        previous = t
        _check_pose(build, t["buses"], report, starting=phase == "walk" and index == 0)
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
        obs.validate(len(c.actuator_names))
        tilt = np.arccos(np.clip(-obs.projected_gravity_torso[2], -1, 1))
        if not math.isclose(t["tilt_rad"], float(tilt), abs_tol=1e-5):
            raise RuntimeError("Walking tilt differs from recorded orientation")
        target, values = trial_step(policy, obs, phase, index)
        for key, expected in values.items():
            if not np.allclose(t[key], expected, atol=1e-5, rtol=0):
                raise RuntimeError(
                    f"Policy replay differs at walking tick {index} for {key}"
                )
        for role, motors in build.boards.items():
            state = t["buses"][role]
            if np.max(state["health_age_s"]) > timing["max_health_age_s"]:
                raise RuntimeError(f"Stale walking feedback on {role}")
            for j, m in enumerate(motors):
                i = c.actuator_names.index(m.name)
                expected = m.safe_units(
                    target[i], c.command_resolution_rad, c.lower_rad[i], c.upper_rad[i]
                )
                expected = sequence.walk_target(
                    role, m, state, j, expected, phase, tick, max_step
                )
                low, high = report["limits"][m.name]
                if (
                    not low <= expected <= high
                    or t["target_units"][role][j] != expected
                ):
                    raise RuntimeError(f"Walking target differs for {m.name}")
    report["stability"] = assess_stability(
        report, build, gyro_limit_rad_s=WALK_EXIT_RATE_RAD_S
    )
    settling = ticks[-HOLD_TICKS:-STABILITY_TICKS]
    report["stability"]["settling_ticks"] = len(settling)
    report["stability"]["settling_gyro_rms_rad_s"] = _gyro_rms(settling)
    # Report the return relative to the actual hold, independent of the
    # absolute safety cutoff and the operator's physical balance check.
    before = report["ticks"][: -len(ticks)][-STABILITY_TICKS:]
    after = ticks[-STABILITY_TICKS:]
    if all("pitch_deg" in t for t in before):
        start_pitch = float(np.mean([t["pitch_deg"] for t in before]))
        end_pitch = float(
            np.mean([math.degrees(torso_euler(t["torso_quat_wxyz"])[1]) for t in after])
        )
        report["stability"].update(
            start_pitch_deg=start_pitch,
            end_pitch_deg=end_pitch,
            pitch_change_deg=end_pitch - start_pitch,
        )
    ticks = ticks[:WALK_TICKS]
    # A cached encoder value can span several control ticks. Count new
    # timestamps only, so this measures the feedback seen by the policy.
    intervals = []
    for role in ("left_leg", "right_leg"):
        times = np.asarray([t["buses"][role]["position_time_s"] for t in ticks])
        gaps = np.diff(times, axis=0)
        intervals.extend(gaps[(gaps > 0) & (times[:-1] >= ticks[0]["tick_s"])])
    report["walk_metrics"] = dict(
        ticks=len(ticks),
        command=cmd,
        action_delay_steps=policy.action_delay_steps,
        phase_period_s=policy.gait_cycle_s,
        max_target_step_deg=math.degrees(policy.max_target_step_rad),
        peak_pitch_rate_deg_s=max(abs(math.degrees(t["gyro_rad_s"][1])) for t in ticks),
        last_pitch_deg=math.degrees(torso_euler(ticks[-1]["torso_quat_wxyz"])[1]),
        last_pitch_rate_deg_s=math.degrees(ticks[-1]["gyro_rad_s"][1]),
        max_inference_s=max(t["inference_s"] for t in ticks),
        max_tilt_deg=math.degrees(max(t["tilt_rad"] for t in ticks)),
        max_imu_age_s=max(max(t["imu_age_s"]) for t in ticks),
        median_leg_feedback_interval_s=float(np.median(intervals))
        if intervals
        else None,
    )
