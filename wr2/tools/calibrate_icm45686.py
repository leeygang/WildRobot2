"""Measure ICM-45686 calibration and verify the production IMU worker on the Pi.

Use ArduPilot's gravity-magnitude approach and a digital level on the torso.
The one-test menu offers optional servo zeroing before each measurement.
"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import yaml

from wr2.sensing.icm45686 import DEFAULT_SPI, GRAVITY, ODR_HZ, Icm45686
from wr2.sensing.icm45686_imu import (
    MAX_SAMPLE_GAP_S,
    IcmCalibration,
    make_imu_worker,
    sensor_kind,
    validate_imu_config,
)
from wr2.sensing.imu import (
    hardware_imu_mount,
    quaternion_conjugate_wxyz,
    rotate_vector_wxyz,
)
from wr2.tools.icm45686_fit import (
    AXIS_MAP,
    CHECK_POSES,
    FIT_POSES,
    PoseError,
    coverage_hint,
    duplicate_index,
    fit_accelerometer,
    level_correction,
    level_observation,
    level_reference,
    pose_label,
    pose_suggestions,
)
from wr2.tools.servo_setup import DEFAULT_CONFIG, save_config
from wr2.tools.setup_imu import infer_axis, MOTIONS


POSE_CAPTURE_S = 8
LEVEL_CAPTURE_S = 10
STABILITY_GUIDE = (
    "Rest WR2 near upright on a firm support and let go. A small tilt is fine. No level needed.\n"
    "Leave it untouched for about 3 seconds of startup and 60 seconds of testing."
)
LEVEL_GUIDE = {
    "forward": (
        "Front to back. Point the level from WR2's back toward its chest.\n"
        "Use + if the FRONT is lower, - if the BACK is lower."
    ),
    "left-right": (
        "Left to right. Align the level with the line between WR2's shoulders.\n"
        "Use + if WR2's RIGHT is lower, - if WR2's LEFT is lower."
    ),
}
LEVEL_COMMANDS = {f"level-{axis}": axis for axis in LEVEL_GUIDE}


def capture(sensor, seconds, clock=time.monotonic, sleep=time.sleep):
    """Capture uncalibrated SI rows: receipt_s, accel XYZ, gyro XYZ, temp_C."""
    # Time, accel XYZ, gyro XYZ, temperature; no growing Python object history.
    rows = np.empty((int(np.ceil(2 * ODR_HZ * seconds)) + 1, 8))
    rows.fill(0)
    start, count = clock(), 0
    while clock() - start < seconds:
        reading = sensor.sample()
        if reading is not None:
            if (
                count
                and not 0 < reading.received_s - rows[count - 1, 0] <= MAX_SAMPLE_GAP_S
            ):
                raise RuntimeError(
                    "Calibration data-ready gap exceeds 50ms or time did not advance"
                )
            if count == len(rows):
                raise RuntimeError("Calibration exceeded bounded capture capacity")
            rows[count] = (
                reading.received_s,
                *reading.acceleration,
                *reading.angular_velocity,
                reading.temperature_c,
            )
            count += 1
        sleep(0.0005)
    if not 160 * seconds <= count <= 240 * seconds:
        raise RuntimeError("Calibration requires 160–240 fresh samples/s")
    if (
        not np.isfinite(rows[:count]).all()
        or not 0 <= rows[0, 0] - start <= MAX_SAMPLE_GAP_S
        or not 0 <= clock() - rows[count - 1, 0] <= MAX_SAMPLE_GAP_S
    ):
        raise RuntimeError(
            "Invalid calibration data or stream stalled at capture boundary"
        )
    return rows[:count]


def stationary(rows, gyro_bias=None):
    accel, gyro = rows[:, 1:4], rows[:, 4:7]
    if not np.isfinite(accel).all() or not np.isfinite(gyro).all():
        raise ValueError("Non-finite calibration sample")
    if np.max(accel.std(axis=0)) > 0.02 * GRAVITY or np.max(gyro.std(axis=0)) > 0.02:
        raise ValueError("Sensor moved during stationary calibration")
    if (
        not 0.8 < np.linalg.norm(accel.mean(axis=0)) / GRAVITY < 1.2
        or np.linalg.norm(gyro.mean(axis=0)) > 0.1
    ):
        raise ValueError("Stationary gravity/gyro outside calibration limits")
    if gyro_bias is not None and (
        np.linalg.norm(gyro.mean(axis=0) - gyro_bias) > 0.015
        or np.linalg.norm(accel[-20:].mean(axis=0) - accel[:20].mean(axis=0))
        > 0.01 * GRAVITY
        or np.max(np.linalg.norm(gyro - gyro_bias, axis=1)) > 0.05
    ):
        raise ValueError("Motion detected during capture")
    return accel.mean(axis=0), gyro.mean(axis=0)


def select_pose_window(rows, bias, saved):
    """Pick one quiet, contiguous interval for the accelerometer gravity fit."""
    if len(rows) < 2 or not np.isfinite(rows).all() or not np.isfinite(bias).all():
        raise ValueError("Missing or invalid pose samples")
    t = rows[:, 0] - rows[0, 0]
    dt = np.diff(t)
    if np.any(dt <= 0) or np.max(dt) > MAX_SAMPLE_GAP_S:
        raise ValueError("Invalid sample times or a gap over 50 ms")
    gyro = np.rad2deg(rows[:, 4:7] - bias)
    accel = rows[:, 1:4] / GRAVITY
    end = t[-1] + np.median(dt)
    best = None
    # Scan by elapsed time, including the very end if the operator settled late.
    for seconds in (3.0, 2.5, 2.0):
        if end + 1e-6 < seconds:
            continue
        latest = max(0.0, end - seconds)
        for start in np.append(np.arange(0, latest, 0.1), latest):
            i, first, last, j = np.searchsorted(
                t, [start, start + 0.25, start + seconds - 0.25, start + seconds]
            )
            if not 160 * seconds <= j - i <= 240 * seconds:
                continue
            a, w = accel[i:j], gyro[i:j]
            mean = a.mean(axis=0)
            drift = np.linalg.norm(
                accel[i:first].mean(axis=0) - accel[last:j].mean(axis=0)
            )
            # A single tremor no longer vetoes an otherwise quiet hold.
            metrics = [
                ("rotation RMS", np.sqrt(np.mean(np.sum(w * w, axis=1))), 4.0, "°/s"),
                ("net rotation rate", np.linalg.norm(w.mean(axis=0)), 1.0, "°/s"),
                ("acceleration variation", a.std(axis=0).max(), 0.02, "g"),
                ("gravity vector change", drift, 0.03, "g"),
            ]
            # Check gross plausibility only. A preference for 1g would bias the fit.
            magnitude = np.linalg.norm(mean)
            plausible = 0.8 < magnitude < 1.2
            if not plausible:
                metrics.append(
                    ("gravity magnitude error", abs(magnitude - 1), 0.2, "g")
                )
            name, value, limit, unit = max(metrics, key=lambda m: m[1] / m[2])
            score = value / limit
            failed = not plausible or score > 1
            match = None if failed else duplicate_index(mean * GRAVITY, saved)
            # Prefer a fresh, stable pose. Otherwise explain the nearest miss.
            rank = (failed, match is not None, score, -seconds)
            if best is None or rank < best[0]:
                detail = (
                    f"{start:.1f}–{start + seconds:.1f}s, {name} "
                    f"{value:.4g}{unit} (limit {limit:g}{unit})"
                )
                best = rank, mean * GRAVITY, match, detail
    if best is None:
        raise ValueError("No continuous 2-second interval at 160–240 Hz")
    rank, mean, match, detail = best
    if rank[0]:
        raise ValueError(f"No steady interval. Closest was {detail}")
    return mean, match, detail


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Unsupported hardware configuration schema")
    return config


def checkpoint_inputs(config):
    """Snapshot the installed sensor settings before staging new measurements."""
    return {section: deepcopy(config[section]) for section in ("imu", "spi")}


def previous_inputs(path, digest):
    """Recover a legacy checkpoint's inputs only from its exact original YAML."""
    try:
        revisions = subprocess.check_output(
            ["git", "rev-list", "HEAD", "--", path.name],
            cwd=path.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        for rev in revisions.splitlines():
            blob = subprocess.run(
                ["git", "cat-file", "blob", f"{rev}:./{path.name}"],
                cwd=path.parent,
                capture_output=True,
            )
            if (
                blob.returncode == 0
                and hashlib.sha256(blob.stdout).hexdigest() == digest
            ):
                return checkpoint_inputs(yaml.safe_load(blob.stdout))
    except (OSError, subprocess.CalledProcessError):
        pass
    raise ValueError(
        "Cannot verify the original IMU settings for this older checkpoint. "
        f"The matching {path.name} was not found in local Git history. "
        "Keep the saved poses and restore the original configuration or its Git history before resuming."
    )


def check_progress_inputs(path, saved, current):
    """Allow unrelated changes between sessions, including recalibrated servo zeros."""
    previous = saved.get("capture_inputs")
    if previous is None:
        if saved["config_sha256"] == current["config_sha256"]:
            return
        previous = previous_inputs(path, saved["config_sha256"])
    if not isinstance(previous, dict):
        raise ValueError("Invalid calibration progress. Saved data left intact.")
    changed = []
    for section, settings in current["capture_inputs"].items():
        old = previous.get(section)
        if not isinstance(old, dict):
            raise ValueError(
                f"Invalid calibration progress. Missing {section} settings."
            )
        changed.extend(
            f"{section}.{key}"
            for key in sorted(old.keys() | settings.keys())
            if key not in old or key not in settings or old[key] != settings[key]
        )
    if changed:
        raise ValueError(
            f"Cannot reuse the saved poses because {path.name} changed in {', '.join(changed)}.\n"
            "Your poses are intact. Restore the previous sensor settings to resume. "
            "Use the full wizard with --restart only to discard the poses."
        )
    if saved["config_sha256"] != current["config_sha256"]:
        print(
            "IMU and SPI settings match. Keeping saved poses and using the current servo settings."
        )


def initialize(path):
    """Migrate only IMU transport/calibration, preserving all servo settings."""
    config = load_config(path)
    imu = config.setdefault("imu", {})
    imu.update(
        sensor="icm45686",
        axis_map=None,
        calibration={
            "schema_version": 1,
            "gyro_bias_rad_s": None,
            "accel_bias_m_s2": None,
            "accel_scale": None,
        },
    )
    imu.pop("axis_map_measurements", None)
    imu.pop("level_quat_wxyz", None)
    imu.pop("level_references", None)
    config["spi"] = dict(DEFAULT_SPI)
    timing = config.setdefault("timing", {})
    timing["qualified"] = False
    timing["max_imu_age_s"] = MAX_SAMPLE_GAP_S
    save_config(path, config)


def plan(path):
    """Inspect configuration and explain the procedure without opening hardware."""
    config = load_config(path)
    validate_imu_config(config)
    imu = config.get("imu", {})
    hardware_imu_mount(config, [1, 0, 0, 0])
    values = imu.get("calibration") or {}
    return dict(
        read_only=True,
        config=str(Path(path).resolve()),
        sensor=sensor_kind(config),
        spi=config["spi"],
        migration_required=sensor_kind(config) != "icm45686",
        saved_parameters={
            key: values.get(key)
            for key in ("gyro_bias_rad_s", "accel_bias_m_s2", "accel_scale")
        },
        saved_axis_map=imu.get("axis_map"),
        saved_level_quat_wxyz=imu.get("level_quat_wxyz"),
        saved_level_directions=list(level_references(imu)),
        expected_axis_map=AXIS_MAP,
        procedure=[
            dict(
                command="gyro",
                how="Use the saved gyro bias. If missing, rest the torso on a firm support for 20 seconds.",
            ),
            dict(
                command="accel",
                how=f"Position WR2 first, press Enter, then hold for {POSE_CAPTURE_S}s. Use n for another idea. Collect at least 9 tilts and 3 new checks.",
            ),
            *(
                dict(
                    command=command,
                    how=f"Use a digital level in absolute degrees on a fixed shoulder pad. {LEVEL_GUIDE[axis]} Enter signed degrees and hold still for 10s.",
                )
                for command, axis in LEVEL_COMMANDS.items()
            ),
            dict(
                command="axes",
                how="Begin upright each time. Press Enter and wait for START. Turn left, tip forward or lean right as prompted. Hold until STOP.",
            ),
            dict(
                command="verify",
                how="Leave WR2 still on a firm support for startup and a 60s stability check. No level needed. The full wizard also verifies each direction against a fresh digital level reading.",
            ),
        ],
    )


class CancelStep(KeyboardInterrupt):
    """Return from an individual test without installing pending measurements."""


def prompt(input_fn, message, *, enter="continue", option="", quit_label="pause"):
    keys = (
        f"Enter = {enter}" + (f" | {option}" if option else "") + f" | q = {quit_label}"
    )
    while True:
        response = input_fn(f"{message}\n[{keys}] ").strip().lower()
        if response == "q":
            raise CancelStep
        if not response or (option and response == option[0].lower()):
            return response
        print("Use one of the keys shown below.")


def measure_gyro(sensor, sleep):
    print("Keep WR2 still. Warming up for 10 seconds...", flush=True)
    sleep(10)
    print("Measuring gyro bias. Leave WR2 still for 10 more seconds.", flush=True)
    rows = capture(sensor, 10)
    _, bias = stationary(rows)
    return dict(
        gyro_bias_rad_s=bias.tolist(),
        gyro_temperature_c=float(rows[:, 7].mean()),
        gyro_sample_count=len(rows),
        gyro_std_rad_s=rows[:, 4:7].std(axis=0).tolist(),
        gyro_capture_rate_hz=float((len(rows) - 1) / (rows[-1, 0] - rows[0, 0])),
        gyro_max_inter_report_gap_s=float(np.diff(rows[:, 0]).max()),
        gyro_measured_at=datetime.now().isoformat(timespec="seconds"),
    )


def collect_poses(sensor, bias, state, checkpoint, input_fn):
    """Wait for the operator to position WR2 before each capture attempt."""
    fit, checks = state["fit"], state["checks"]
    while True:
        if len(checks) == CHECK_POSES:
            try:
                result = fit_accelerometer(fit, checks)
                print(
                    f"Gravity fit passed. Worst independent error {max(result['accel_validation_errors_g']):.4f}g."
                )
                return result
            except PoseError as error:
                print(error)
                if error.group == "fit":
                    prompt(
                        input_fn,
                        "Replace the worst fit pose and collect fresh independent checks.",
                    )
                    fit.pop(error.index)
                else:
                    prompt(
                        input_fn,
                        "Keep the fit fixed and repeat all three independent checks.",
                    )
                checks.clear()
                checkpoint()
        group = fit if coverage_hint(fit) else checks
        saved = fit + checks
        suggestions = pose_suggestions(saved)
        choice = 0
        number = len(saved) + 1
        step = f"Next fit pose {number}"
        if group is checks:
            step = f"Pose {number} (check {len(checks) + 1} of {CHECK_POSES})"
            if not checks:
                print(
                    "\nThe first poses are saved. Use three NEW tilts to check the calibration."
                )
        while True:
            target = (
                f"\n{step}. {suggestions[choice]}\n"
                f"Get into position FIRST. Then press Enter and hold for {POSE_CAPTURE_S} seconds."
            )
            if (
                prompt(
                    input_fn,
                    target,
                    enter="record",
                    option="n = another pose" if len(suggestions) > 1 else "",
                )
                == "n"
            ):
                choice = (choice + 1) % len(suggestions)
                continue
            try:
                print(
                    f"Recording for {POSE_CAPTURE_S}s. Hold this tilt until DONE. Small tremors are OK.",
                    flush=True,
                )
                rows = capture(sensor, POSE_CAPTURE_S)
                print("DONE. You can relax.", flush=True)
                mean, match, detail = select_pose_window(rows, bias, saved)
                if match is not None:
                    print(
                        f"Steady, but too close to pose {match + 1} ({pose_label(saved[match])}).\n"
                        f"Pose {number} is still open. Return to the starting position shown below."
                        + (
                            " Or type n for a different suggestion."
                            if len(suggestions) > 1
                            else ""
                        ),
                        flush=True,
                    )
                    continue
                print(f"Selected {detail}.")
                break
            except ValueError as error:
                print(
                    f"Pose not saved. {error}.\nRest your elbows or support the torso. Retry when it has settled.",
                    flush=True,
                )
        group.append(mean.tolist())
        checkpoint()
        print(
            f"Accepted pose {number} ({pose_label(mean)}). Saved {len(fit)} fit and {len(checks)} check poses.",
            flush=True,
        )


def level_references(imu):
    """Older calibrations leveled both directions in a single upright pose."""
    if "level_references" in imu:
        references = imu["level_references"]
        if (
            not isinstance(references, dict)
            or not references.keys() <= LEVEL_GUIDE.keys()
        ):
            raise ValueError("Invalid imu.level_references directions")
        return references.copy()
    trim = imu.get("level_quat_wxyz")
    if trim is None:
        return {}
    hardware_imu_mount({"imu": imu}, [1, 0, 0, 0])
    up = rotate_vector_wxyz(quaternion_conjugate_wxyz(trim), [0, 0, 1])
    return {axis: up.tolist() for axis in LEVEL_GUIDE}


def restore_level(imu, state):
    if "level_references" in state:
        imu["level_references"] = state["level_references"]
    if "level" in state:
        imu.update(axis_map=AXIS_MAP.copy(), level_quat_wxyz=state["level"])


def digital_level_angle(input_fn, axis, *, checking=False):
    if checking:
        print(
            "Accuracy check only. Reposition the support slightly and take a NEW reading.\n"
            "Allow about 3 seconds for IMU startup before recording."
        )
    print(
        "Support WR2 near upright. Place the digital level on a fixed shoulder pad, clear of the rim.\n"
        "Use absolute degrees. Do not press ZERO on WR2. A small tilt is fine.\n"
        f"{LEVEL_GUIDE[axis]}\n"
        f"Wait for a steady reading. After Enter, leave WR2 untouched until the {LEVEL_CAPTURE_S}s recording ends."
    )
    while True:
        answer = input_fn(
            "Signed degrees (e.g. +2.3, -1.5, 0) or q to cancel: "
        ).strip()
        if answer.lower() == "q":
            raise CancelStep
        try:
            degrees = float(answer)
            if -10 <= degrees <= 10:
                return degrees
        except ValueError:
            pass
        print(
            "Enter a number between -10 and +10 degrees. Use 0 only for a horizontal reading."
        )


def measure_level(sensor, imu, state, axis, input_fn, *, check_zero=None):
    cal = IcmCalibration.load(imu)
    references = level_references(imu)
    while True:
        degrees = digital_level_angle(input_fn, axis)
        if check_zero is not None:
            check_zero()
        try:
            print(f"Recording {axis} at {degrees:+g}°...", flush=True)
            mean, _ = stationary(capture(sensor, LEVEL_CAPTURE_S), cal.gyro_bias)
            references[axis] = dict(
                up=level_reference(mean, cal), reference_deg=degrees
            )
            trim = (
                level_correction(references["forward"], references["left-right"])
                if references.keys() == LEVEL_GUIDE.keys()
                else None
            )
            break
        except ValueError as error:
            print(
                f"Level not saved. {error}. Recheck the {axis} level and try again.",
                flush=True,
            )
    if check_zero is not None:
        check_zero()
    imu["level_references"] = state["level_references"] = references
    imu.pop("axis_map_measurements", None)
    state["directions"].clear()
    if trim is None:
        imu["axis_map"] = None
        imu.pop("level_quat_wxyz", None)
        state.pop("level", None)
        print(f"{axis.capitalize()} recorded. The other direction is still needed.")
    else:
        imu["axis_map"] = AXIS_MAP.copy()
        imu["level_quat_wxyz"] = state["level"] = trim
        print(
            f"Both directions measured. Fixed tilt correction {np.rad2deg(2 * np.arctan2(np.linalg.norm(trim[1:]), trim[0])):.2f} degrees."
        )


def check_directions(sensor, config, input_fn, measured, checkpoint):
    """Confirm the known board mounting using the signed torso rotation axes."""
    mount = hardware_imu_mount(config, [1, 0, 0, 0])
    cal = IcmCalibration.load(config["imu"])
    actions = {
        "body_z": "Turn the chest LEFT like turning to face someone. Keep both shoulders level.",
        "body_y": "Tip the chest FORWARD toward the floor. Keep both shoulders at the same height.",
        "body_x": "Lean RIGHT. Lower WR2's right shoulder while keeping the chest facing forward.",
    }
    for step, (name, _) in enumerate(MOTIONS, 1):
        instruction = actions[name]
        index = "xyz".index(name[-1])
        while name not in measured:
            prompt(
                input_fn,
                f"\nMotion {step} of {len(MOTIONS)}. {instruction}\n"
                "Begin UPRIGHT. Press Enter while still. Wait for START before moving.",
                enter="begin countdown",
            )
            try:
                print("Stay still for 1 second...", flush=True)
                _, bias = stationary(capture(sensor, 1), cal.gyro_bias)
                print(
                    f"START. {instruction}\nMove once, then hold until STOP (3 seconds).",
                    flush=True,
                )
                rows = capture(sensor, 3)
                print("STOP. Return upright now.", flush=True)
                label, axis, _ = infer_axis(rows[:, 0], rows[:, 4:7], bias)
                torso = rotate_vector_wxyz(mount, axis)
                if label != AXIS_MAP[index] or torso[index] < 0.85:
                    raise ValueError(
                        f"Motion went the wrong way or around the wrong axis. "
                        f"Use WR2's own left and right. Sensor showed {label}, expected {AXIS_MAP[index]}."
                    )
                measured[name] = axis.tolist()
                print(f"Motion {step} accepted.")
            except ValueError as error:
                print(f"Repeat this direction. {error}")
        checkpoint()


def apply_fit(imu, fitted):
    values = imu["calibration"]
    values.pop("accel_pose_means_m_s2", None)
    values.pop("accel_pose_residual_g", None)
    values.update(fitted)
    imu.pop("level_quat_wxyz", None)
    imu.pop("level_references", None)
    imu.pop("axis_map_measurements", None)
    imu["axis_map"] = None


def calibrate(
    path,
    operation,
    factory=Icm45686,
    input_fn=input,
    sleep=time.sleep,
    *,
    output=None,
    restart=False,
    resume=False,
    one_test=False,
):
    """Stage wizard measurements beside the Pi config. Only passing candidates are installed."""
    from wr2.agents.bno085_test_loop import write_json

    path = Path(path).resolve()
    original = path.read_bytes()
    config = load_config(path)
    if config.get("imu", {}).get("sensor") != "icm45686":
        raise ValueError(
            "Run calibrate_icm45686 init once to migrate the existing BNO configuration"
        )
    validate_imu_config(config)
    imu = config["imu"]
    wizard = operation == "wizard"
    progress = path.with_name("." + path.name + ".icm45686-progress.json")
    state = dict(
        config_sha256=hashlib.sha256(original).hexdigest(),
        capture_inputs=checkpoint_inputs(config),
        fit=[],
        checks=[],
        directions={},
    )
    if resume and (restart or operation not in ("wizard", "accel")):
        raise ValueError("Use --resume with wizard or accel, without --restart")
    if resume and not progress.is_file():
        raise ValueError(
            f"No pending calibration at {progress}. Check the configuration path. "
            "To start a new run, omit --resume."
        )
    if resume or (
        operation in ("wizard", "accel") and not restart and progress.exists()
    ):
        saved = json.loads(progress.read_text())
        if (
            not isinstance(saved, dict)
            or not isinstance(saved.get("config_sha256"), str)
            or len(saved["config_sha256"]) != 64
            or not isinstance(saved.get("fit"), list)
            or not isinstance(saved.get("checks"), list)
            or len(saved["checks"]) > CHECK_POSES
            or not isinstance(saved.get("directions"), dict)
        ):
            raise ValueError(
                f"Invalid calibration progress at {progress}. Saved data left intact."
            )
        if resume and not saved["fit"]:
            raise ValueError(
                "No pose has been accepted yet. Omit --resume to begin at pose 1."
            )
        check_progress_inputs(path, saved, state)
        # Upgrade on the next normal checkpoint write. Merely opening the
        # menu and quitting must leave both installed files untouched.
        state = dict(
            saved,
            capture_inputs=state["capture_inputs"],
            config_sha256=state["config_sha256"],
        )
        print(
            f"Resuming with {len(state['fit']) + len(state['checks'])} saved poses "
            f"({len(state['fit'])} fit, {len(state['checks'])} check).\n"
            f"Leveling {'saved' if 'level' in state else 'pending'}. "
            f"{len(state['directions'])} of {len(MOTIONS)} directions verified.",
            flush=True,
        )

    values = imu.get("calibration") or {"schema_version": 1}
    imu["calibration"] = values
    if one_test:
        return calibration_menu(
            path, original, config, progress, state, factory, input_fn, sleep, output
        )

    def checkpoint():
        if wizard or operation == "accel":
            write_json(progress, state)

    sensor = factory(config["spi"])
    try:
        sensor.open()
        if restart:
            checkpoint()
        if wizard:
            print(
                "Connected to ICM-45686. Keep motor power off. Move the whole torso by hand.\n"
                "Left and right always mean WR2's own sides. Press Ctrl-C to pause.",
                flush=True,
            )
            if "gyro" in state:
                values.update(state["gyro"])
            if values.get("gyro_bias_rad_s") is None:
                prompt(
                    input_fn,
                    "First, rest WR2 on a firm surface and let go. Leave it still for 20 seconds.",
                    enter="measure gyro bias",
                )
                state["gyro"] = measure_gyro(sensor, sleep)
                values.update(state["gyro"])
                checkpoint()
            else:
                print("Using the saved gyro bias. No gyro measurement needed.")
        elif operation == "gyro":
            values.update(measure_gyro(sensor, sleep))

        if wizard or operation == "accel":
            if values.get("gyro_bias_rad_s") is None:
                raise ValueError("Measure gyro bias first or use wizard")
            if len(state["checks"]) < CHECK_POSES:
                print(
                    f"\n[1/4] Hold still in different positions. We need at least {FIT_POSES} tilts and {CHECK_POSES} new checks.\n"
                    "You can use any new tilt. Change which side faces the ceiling.\n"
                    "LEAN (A–D) ends with the head above the waist. ROLL (E–H) starts flat.\n"
                    "No precise angle needed. Type n and press Enter for another suggestion when available.",
                    flush=True,
                )
            fitted = collect_poses(
                sensor, IcmCalibration.load(imu).gyro_bias, state, checkpoint, input_fn
            )
            apply_fit(imu, fitted)

        if wizard or operation in ("level", "axes", *LEVEL_COMMANDS):
            cal = IcmCalibration.load(imu)
            if not cal.calibrated:
                raise ValueError(
                    "Measure gyro and accelerometer before checking mounting"
                )
            if wizard or operation == "level":
                print(
                    "\n[2/4] Measure front to back and left to right with a digital level."
                )
                if (
                    "level" in state
                    and prompt(
                        input_fn,
                        "Both levels are saved. Repeating them also repeats the three motions.",
                        enter="keep saved level",
                        option="L = redo both levels",
                    )
                    == "l"
                ):
                    state.pop("level")
                    state.pop("level_references", None)
                    state["directions"].clear()
                    checkpoint()
                # The standalone level command always measures a fresh pair.
                if not wizard:
                    imu.pop("level_quat_wxyz", None)
                    imu.pop("level_references", None)
                restore_level(imu, state)
                for axis in LEVEL_GUIDE:
                    if axis not in level_references(imu):
                        measure_level(sensor, imu, state, axis, input_fn)
                        checkpoint()
            elif operation in LEVEL_COMMANDS:
                measure_level(sensor, imu, state, LEVEL_COMMANDS[operation], input_fn)
            if wizard or operation == "axes":
                if imu.get("level_references") and imu.get("level_quat_wxyz") is None:
                    raise ValueError(
                        "Complete both level directions before checking motions"
                    )
                imu["axis_map"] = AXIS_MAP.copy()
                print(
                    "\n[3/4] Check the three directions. Move only AFTER you see START.\n"
                    "For each turn or tilt, aim for roughly 30–45 degrees. Hold it until STOP."
                )
                check_directions(
                    sensor, config, input_fn, state["directions"], checkpoint
                )
                imu["axis_map_measurements"] = state["directions"]
    finally:
        sensor.close()

    config.setdefault("timing", {})["qualified"] = False
    if wizard:
        prompt(
            input_fn,
            "\n[4/4] Check stability, then verify each direction with a fresh level reading.\n"
            + STABILITY_GUIDE,
            enter="start the 60-second check",
        )
        report = verify(path, 60.0, output, candidate=config)
        for index, axis in enumerate(LEVEL_GUIDE, 1):
            if not report["passed"]:
                break
            degrees = digital_level_angle(input_fn, axis, checking=True)
            folder = Path(output) / f"verify_{index:03d}" if output else None
            report = verify(
                path,
                LEVEL_CAPTURE_S,
                folder,
                candidate=config,
                level_check=(axis, degrees),
            )
        if not report["passed"]:
            print(
                "Calibration was not installed. Your measurements are saved. Retry with --resume."
            )
            return False
    if path.read_bytes() != original:
        raise RuntimeError(
            "The hardware file changed during calibration. No changes saved."
        )
    save_config(path, config)
    if wizard or operation == "accel":
        progress.unlink(missing_ok=True)
    if wizard:
        print(
            f"Calibration verified and saved to {path}. Motor timing remains unqualified."
        )
    else:
        print(json.dumps(imu, indent=2))
    return True


def verification_status(config, output):
    """Find the latest result of each check for the current IMU and SPI settings."""
    if output is None:
        reports = Path("results/imu").glob("icm45686_runtime_*/summary.json")
    else:
        # The Mac launcher gives each Pi session a timestamped output directory.
        root = Path(output).parent
        reports = [
            *root.glob("[0-9]*_*/summary.json"),
            *root.glob("[0-9]*_*/verify_*/summary.json"),
        ]

    # A fit replayed on a different CPU can differ in the last floating-point
    # digits. Keep the actual mount, SPI settings and pose data strict.
    def match_fields(imu):
        fields = imu.copy()
        fields.pop("axis_map_measurements", None)
        calibration = dict(fields.get("calibration") or {})
        for key in (
            "accel_bias_m_s2",
            "accel_scale",
            "accel_fit_errors_g",
            "accel_validation_errors_g",
        ):
            if isinstance(calibration.get(key), list):
                calibration[key] = [round(v, 12) for v in calibration[key]]
        fields["calibration"] = calibration
        return fields

    imu = match_fields(config["imu"])
    results = {}
    for path in sorted(reports, reverse=True):
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(report, dict) or report.get("spi") != config["spi"]:
            continue
        check = report.get("check", "stability")
        if check not in ("stability", *LEVEL_GUIDE) or check in results:
            continue
        duration = 60 if check == "stability" else LEVEL_CAPTURE_S
        if not isinstance(report.get("imu"), dict):
            continue
        if report.get("duration_s") == duration and match_fields(report["imu"]) == imu:
            results[check] = report.get("passed") is True
    return results


def level_action(input_fn, title, reference, verified):
    print(f"\n{title}")
    if reference is not None:
        _, degrees = level_observation(reference)
        print(f"Last calibration reference {degrees:+g}°.")
    print(
        f"  1  Calibrate with digital level  [{'measured' if reference is not None else 'unmeasured'}]\n"
        f"  2  Verify with a fresh reading   [{'measured' if verified else 'unmeasured'}]\n"
        "  q  Return to main menu"
    )
    while True:
        answer = input_fn("Select 1, 2 or q: ").strip().lower()
        if answer in ("1", "2", "q"):
            return answer


def calibration_menu(
    path, original, config, progress, state, factory, input_fn, sleep, output
):
    """Run one operator-selected measurement per iteration. Only s installs it."""
    from wr2.tools.servo_zero import UnloadError, hold_zero, zero_targets

    choices = {
        "1": ("gyro", "Measure gyro bias"),
        "2": ("accel", "Calibrate the accelerometer with multiple tilts"),
        "3": ("forward", "Front to back (pitch) — calibrate or verify"),
        "4": ("left-right", "Left to right (roll) — calibrate or verify"),
        "5": ("axes", "Check turn, pitch and roll directions"),
        "6": ("stability", "Stationary stability for 60 seconds"),
    }
    imu = config["imu"]
    if "gyro" in state:
        imu["calibration"].update(state["gyro"])
    if len(state["checks"]) == CHECK_POSES:
        # A paused wizard can have a validated fit but no installed calibration yet.
        try:
            fitted = fit_accelerometer(state["fit"], state["checks"])
        except ValueError as error:
            print(f"Pending fit is unusable. {error} Select 2 to recalibrate.")
        else:
            apply_fit(imu, fitted)
            restore_level(imu, state)
            if "level" in state and len(state["directions"]) == len(MOTIONS):
                imu["axis_map_measurements"] = state["directions"]
            print("Using the validated accelerometer fit from the paused wizard.")

    dirty = False
    attempts = 0
    verified = verification_status(config, output)
    while True:
        imu = config["imu"]
        values = imu["calibration"]
        references = level_references(imu)
        directions = imu.get("axis_map_measurements") or {}
        measured = {
            "gyro": values.get("gyro_bias_rad_s") is not None,
            "accel": values.get("accel_bias_m_s2") is not None
            and values.get("accel_scale") is not None,
            "forward": "forward" in references,
            "left-right": "left-right" in references,
            "axes": all(directions.get(name) is not None for name, _ in MOTIONS),
            "stability": verified.get("stability", False),
        }
        print("\nICM-45686  |  Choose one test")
        for key, (step, title) in choices.items():
            status = "measured" if measured[step] else "unmeasured"
            print(f"  {key}  {title:<48} [{status}]")
        print(
            "  s  Save changes and stay here\n  q  Quit without saving further changes"
        )
        print(
            "Unsaved calibration changes." if dirty else "No new measurements pending."
        )
        key = input_fn("Select 1–6, s or q: ").strip().lower()
        if key == "q":
            print(
                "Leaving the menu. Unsaved changes discarded."
                if dirty
                else "Leaving the menu."
            )
            return True
        if key == "s":
            if not dirty:
                print("Nothing new to save.")
                continue
            if path.read_bytes() != original:
                raise RuntimeError(
                    "Hardware file changed. No changes saved. Reopen the menu."
                )
            validate_imu_config(config)
            hardware_imu_mount(config, [1, 0, 0, 0])
            config.setdefault("timing", {})["qualified"] = False
            save_config(path, config)
            original = path.read_bytes()
            dirty = False
            if progress.exists():
                from wr2.agents.bno085_test_loop import write_json

                state["config_sha256"] = hashlib.sha256(original).hexdigest()
                state["capture_inputs"] = checkpoint_inputs(config)
                state.pop("gyro", None)
                write_json(progress, state)
            print("IMU changes saved. Motor timing remains unqualified.")
            continue
        if key not in choices:
            print("Choose a number, s to save or q to quit.")
            continue

        # Roll back only this step on cancel, a bad capture, or a servo fault.
        step, title = choices[key]
        leveling = step in LEVEL_GUIDE
        checking = step == "stability"
        if leveling:
            action = level_action(
                input_fn, title, references.get(step), verified.get(step)
            )
            if action == "q":
                continue
            checking = action == "2"
        candidate, pending = deepcopy(config), deepcopy(state)
        imu = candidate["imu"]
        cal = IcmCalibration.load(imu)
        if step != "gyro" and imu["calibration"].get("gyro_bias_rad_s") is None:
            print("Measure gyro bias with option 1 first.")
            continue
        if (leveling or checking or step == "axes") and not cal.calibrated:
            print("Complete the accelerometer fit with option 2 first.")
            continue
        if (checking or step == "axes") and imu.get("level_quat_wxyz") is None:
            print(
                "Complete both level directions first. Select the missing option shown above (3 or 4)."
            )
            continue
        try:
            response = prompt(
                input_fn,
                "Support WR2 securely with the limbs free to move. Stop other motor controllers.\n"
                "To skip zeroing, keep motor power OFF and type s.\n"
                "To move the legs, waist and arms to zero, turn servo power ON and press Enter.\n"
                "Neck and head are skipped. Keep supporting WR2 when torque releases.",
                enter="move 19 servos to zero",
                option="s = skip servo zeroing",
                quit_label="return to menu",
            )
            if path.read_bytes() != original:
                raise RuntimeError(
                    "Hardware file changed. Reopen the menu before continuing."
                )
            if response == "s":
                print(
                    "Servo zeroing skipped. Keep motor power off and support the torso securely."
                )
                hold = nullcontext()
            else:
                hold = hold_zero(zero_targets(config), sleep=sleep)
            with hold as check_zero:
                if leveling and not checking:
                    if check_zero is not None:
                        print(
                            "Holding zero for up to 90 seconds. Support the torso throughout and after capture.",
                            flush=True,
                        )
                    sensor = factory(candidate["spi"])
                    try:
                        sensor.open()
                        measure_level(
                            sensor, imu, pending, step, input_fn, check_zero=check_zero
                        )
                    finally:
                        sensor.close()

            if checking:
                print("Confirm motor power is off and support WR2 securely.")
                if leveling:
                    degrees = digital_level_angle(input_fn, step, checking=True)
                else:
                    prompt(input_fn, STABILITY_GUIDE, enter="start the 60-second check")
                attempts += 1
                folder = Path(output) / f"verify_{attempts:03d}" if output else None
                verified[step] = False
                if leveling:
                    report = verify(
                        path,
                        LEVEL_CAPTURE_S,
                        folder,
                        candidate=candidate,
                        level_check=(step, degrees),
                    )
                else:
                    report = verify(path, 60.0, folder, candidate=candidate)
                verified[step] = report["passed"]
                print(
                    "Verification passed."
                    if verified[step]
                    else "Verification failed. Check the messages above."
                )
                continue
            if not leveling:
                if response != "s":
                    print(
                        "Keep WR2 supported. Switch motor power off before moving the torso by hand."
                    )
                sensor = factory(candidate["spi"])
                try:
                    sensor.open()
                    if step == "gyro":
                        prompt(
                            input_fn,
                            "Rest the torso on a firm support. Leave it still for 20 seconds.",
                            enter="measure gyro bias",
                        )
                        imu["calibration"].update(measure_gyro(sensor, sleep))
                    elif step == "accel":
                        if len(pending["checks"]) == CHECK_POSES:
                            pending["fit"], pending["checks"] = [], []
                        fitted = collect_poses(
                            sensor, cal.gyro_bias, pending, lambda: None, input_fn
                        )
                        apply_fit(imu, fitted)
                        pending.pop("level", None)
                        pending.pop("level_references", None)
                        pending["directions"] = {}
                    elif step == "axes":
                        imu["axis_map"] = AXIS_MAP.copy()
                        pending["directions"] = {}
                        check_directions(
                            sensor,
                            candidate,
                            input_fn,
                            pending["directions"],
                            lambda: None,
                        )
                        imu["axis_map_measurements"] = pending["directions"]
                finally:
                    sensor.close()
        except CancelStep:
            print("Test cancelled. Earlier measurements retained.")
            continue
        except UnloadError:
            raise
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"Test stopped. {exc}")
            continue
        if step != "axes" or imu["axis_map"] != config["imu"].get("axis_map"):
            verified.clear()
        config, state, dirty = candidate, pending, True
        if leveling and imu.get("level_quat_wxyz") is not None:
            print(
                "New level staged. Previous direction checks cleared. Select 5 to repeat them."
            )
        print("Measurement complete. Press s to save or choose another test.")


def verify(path, duration=60.0, output=None, *, candidate=None, level_check=None):
    """Stationary 50Hz consumer check of the production 200Hz worker, no motors."""
    config = load_config(path) if candidate is None else candidate
    validate_imu_config(config)
    if config.get("imu", {}).get("sensor") != "icm45686":
        raise ValueError("Configure imu.sensor: icm45686 first")
    if (
        config["imu"].get("level_references")
        and config["imu"].get("level_quat_wxyz") is None
    ):
        raise ValueError("Complete both level directions before verification")
    output = Path(
        output or f"results/imu/icm45686_runtime_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output.mkdir(parents=True, exist_ok=False)
    worker = make_imu_worker(config, hardware_imu_mount(config, [1, 0, 0, 0]))
    # Keep a bounded numeric history while the worker runs. Convert it after
    # shutdown, just like the raw probe that eliminated full GC stalls on Pi.
    diagnostics = (
        "sample_count",
        "max_sample_gap_s",
        "sample_interval_s",
        "acceleration_norm_g",
        "acceleration_error_deg",
        "accelerometer_ignored",
        "acceleration_recovery",
        "angular_rate_recovery",
    )
    buffer = np.zeros((int(np.ceil(duration * 50)) + 2, 12 + len(diagnostics)))
    count, errors, rate = 0, [], None
    print(
        "Keep WR2 still while the IMU starts (about 3 seconds)...",
        flush=True,
    )
    try:
        worker.start()
        deadline = time.monotonic() + 5
        while worker.read() is None:
            if time.monotonic() > deadline:
                raise RuntimeError("No initialized orientation within 5 seconds")
            time.sleep(0.01)
        print(
            f"Testing for {duration:g} seconds. Leave the torso still until DONE.",
            flush=True,
        )
        begin = time.monotonic()
        initial_count = worker.diagnostics["sample_count"]
        last = None
        tick = begin
        while time.monotonic() - begin < duration:
            reading, diag = worker.read(with_diagnostics=True)
            now = time.monotonic()
            if reading is None:
                raise RuntimeError("Production IMU reading is missing")
            ages = now - np.asarray([reading.quaternion_time_s, reading.gyro_time_s])
            if (
                not np.isfinite(ages).all()
                or np.any(ages < 0)
                or np.any(ages > MAX_SAMPLE_GAP_S)
            ):
                raise RuntimeError(
                    "Production IMU reading missing or stale beyond 50ms"
                )
            quaternion = np.asarray(reading.quaternion)
            gyro = np.asarray(reading.angular_velocity)
            if (
                quaternion.shape != (4,)
                or not np.isfinite(quaternion).all()
                or not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-3, rtol=0)
            ):
                raise RuntimeError(
                    "Production IMU quaternion is invalid or not normalized"
                )
            if gyro.shape != (3,) or not np.isfinite(gyro).all():
                raise RuntimeError("Production IMU gyro is invalid")
            if reading.quaternion_time_s != reading.gyro_time_s or (
                last is not None and reading.gyro_time_s <= last
            ):
                raise RuntimeError("50Hz consumer did not receive a fresh IMU report")
            if not np.isfinite(diag.get("acceleration_norm_g", np.nan)):
                raise RuntimeError("Missing finite corrected acceleration norm")
            last = reading.gyro_time_s
            buffer[count] = (
                now,
                last,
                *quaternion,
                *gyro,
                *diag.get("residual_gyro_bias_rad_s", (0, 0, 0)),
                *(diag.get(key, 0) for key in diagnostics),
            )
            count += 1
            tick += 0.02
            time.sleep(max(0, tick - time.monotonic()))
        rate = (worker.diagnostics["sample_count"] - initial_count) / (
            time.monotonic() - begin
        )
        if not 160 <= rate <= 240:
            errors.append("Production acquisition rate outside 160–240Hz")
    except Exception as error:
        errors.append(str(error))
    finally:
        try:
            worker.close()
            if getattr(worker, "error", None) and not errors:
                errors.append(worker.error)
        except Exception as error:
            errors.append("Cleanup failed: " + str(error))
    from wr2.policies.walk import torso_euler

    calibrated = IcmCalibration.load(config["imu"]).calibrated
    rows = []
    for entry in buffer[:count]:
        values = dict(zip(diagnostics, entry[12:].tolist()))
        values.update(
            sensor="icm45686",
            calibrated=calibrated,
            initialising=False,
            sample_count=int(values["sample_count"]),
        )
        for key in (
            "accelerometer_ignored",
            "acceleration_recovery",
            "angular_rate_recovery",
        ):
            values[key] = bool(values[key])
        values["residual_gyro_bias_rad_s"] = entry[9:12].tolist()
        rows.append(
            dict(
                host_s=float(entry[0]),
                sample_s=float(entry[1]),
                quaternion_wxyz=entry[2:6].tolist(),
                gyro_torso_rad_s=entry[6:9].tolist(),
                diagnostics=values,
            )
        )
    measured = {}
    if not rows:
        errors.append("No initialized IMU observations were captured")
    else:
        euler = np.unwrap(
            np.asarray([torso_euler(r["quaternion_wxyz"]) for r in rows]), axis=0
        )
        gravity = np.asarray(
            [r["diagnostics"].get("acceleration_norm_g", np.nan) for r in rows]
        )
        if abs(gravity.mean() - 1.0) > 0.02 or gravity.std() > 0.02:
            errors.append("Corrected stationary gravity exceeds 0.02g mean error / STD")
        measured = dict(
            count=len(rows),
            mean_roll_pitch_deg=np.rad2deg(euler[:, :2].mean(axis=0)).tolist(),
            euler_std_rad=euler.std(axis=0).tolist(),
            yaw_drift_rad=float(euler[-1, 2] - euler[0, 2]),
            max_observation_age_s=float(np.max(buffer[:count, 0] - buffer[:count, 1])),
            max_sample_gap_s=worker.diagnostics.get("max_sample_gap_s"),
            acquisition_rate_hz=rate,
            gyro_mean_rad_s=np.mean(
                [r["gyro_torso_rad_s"] for r in rows], axis=0
            ).tolist(),
            corrected_gravity_norm_mean_g=float(gravity.mean()),
            corrected_gravity_norm_std_g=float(gravity.std()),
        )
        if len(rows) < 0.9 * 50 * duration:
            errors.append("Too few 50Hz observations")
        if np.max(euler[:, :2].std(axis=0)) > np.deg2rad(0.5):
            errors.append("Roll/pitch standard deviation exceeds 0.5 degrees")
        if level_check is not None:
            axis, reference = level_check
            roll, pitch = euler[:, 0], euler[:, 1]
            # A one-axis level measures the slope along its base. With pitch
            # present, the sideways reading differs from Euler roll.
            projection = (
                np.sin(pitch) if axis == "forward" else np.sin(roll) * np.cos(pitch)
            )
            inclination = float(
                np.rad2deg(np.arcsin(np.clip(projection, -1, 1))).mean()
            )
            error_deg = inclination - reference
            measured.update(
                reference_deg=reference,
                inclination_deg=inclination,
                error_deg=error_deg,
            )
            if np.mean(np.cos(roll) * np.cos(pitch)) < np.cos(np.deg2rad(10)):
                errors.append(
                    "Keep WR2 within 10 degrees of upright during the accuracy check"
                )
            if abs(error_deg) > 1:
                errors.append(
                    f"{axis} error exceeds 1 degree. Recheck placement and the sign."
                )
        if euler[:, 2].std() > 0.03 or abs(measured["yaw_drift_rad"]) > 0.05:
            errors.append(
                "Yaw standard deviation exceeds 0.03rad or yaw drift exceeds 0.05rad"
            )
        if np.linalg.norm(measured["gyro_mean_rad_s"]) > 0.005:
            errors.append("Stationary corrected gyro exceeds 0.005rad/s")
        if not 0 < (measured["max_sample_gap_s"] or 0) <= MAX_SAMPLE_GAP_S:
            errors.append("Invalid acquisition gap or gap exceeds 50ms")
    if not calibrated or config["imu"].get("axis_map") is None:
        errors.append("Gyro, accelerometer and mounted robot axes must all be measured")
    result = dict(
        passed=not errors,
        check=level_check[0] if level_check else "stability",
        duration_s=duration,
        errors=errors,
        metrics=measured,
        imu=config["imu"],
        spi=config["spi"],
        scope="Stationary production IMU worker only; does not qualify motor timing or walking",
        output=str(output),
    )
    # Both artifacts are serialized only after the worker releases the sensor.
    (output / "samples.json").write_text(json.dumps(rows))
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if candidate is None:
        print(json.dumps(result, indent=2))
    else:
        print("DONE. You can move WR2 again.")
        if measured and level_check is not None:
            print(
                f"{level_check[0]} | Digital level {measured['reference_deg']:+.2f}° | "
                f"IMU {measured['inclination_deg']:+.2f}° | Error {measured['error_deg']:+.2f}° (limit ±1°)"
            )
        if measured and rate is not None:
            roll, pitch = measured["mean_roll_pitch_deg"]
            print(
                f"IMU {rate:.1f} Hz. Average roll {roll:.2f}°, pitch {pitch:.2f}°. "
                f"Yaw changed by {np.rad2deg(measured['yaw_drift_rad']):.2f}°."
            )
        for error in errors:
            print(f"Check failed. {error}")
        print(f"Detailed results saved to {output}")
    return result


def main():
    from wr2.agents.bno085_test_loop import LoopError

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=(
            "plan",
            "init",
            "gyro",
            "accel",
            "level",
            *LEVEL_COMMANDS,
            "axes",
            "verify",
            "verify-forward",
            "wizard",
        ),
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--one-test",
        action="store_true",
        help="Show the calibration menu. Choose whether to zero the legs, waist and arms before each test.",
    )
    parser.add_argument(
        "--host", help="Launch the wizard or verify-forward on wrdev.local"
    )
    progress = parser.add_mutually_exclusive_group()
    progress.add_argument(
        "--resume",
        action="store_true",
        help="Require saved progress and continue at the next unfinished step",
    )
    progress.add_argument(
        "--restart",
        action="store_true",
        help="Start a fresh pose set instead of resuming progress",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show remote deployment without SSH or Git publication",
    )
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    if args.host and (
        args.operation not in ("wizard", "verify-forward") or args.config or args.output
    ):
        parser.error(
            "--host uses the Pi's physical motors.yml and automatic results directory with wizard or verify-forward"
        )
    if args.one_test and (args.operation != "wizard" or args.restart):
        parser.error(
            "--one-test requires wizard and cannot discard saved progress with --restart"
        )
    if args.dry_run and not args.host:
        parser.error("--dry-run requires --host. Use plan for local inspection")
    if (args.resume or args.restart) and args.operation not in ("wizard", "accel"):
        parser.error("--resume and --restart require wizard or accel")
    if args.operation != "verify" and args.duration != 60.0:
        parser.error(
            "--duration is for standalone verify. The wizard always verifies for 60s"
        )
    args.config = args.config or DEFAULT_CONFIG

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        if args.host:
            from wr2.tools.icm45686_remote import run_wizard

            raise SystemExit(
                run_wizard(
                    args.host,
                    resume=args.resume,
                    one_test=args.one_test,
                    restart=args.restart,
                    dry_run=args.dry_run,
                    forward_only=args.operation == "verify-forward",
                )
            )
        if args.operation == "plan":
            print(json.dumps(plan(args.config), indent=2))
        elif args.operation == "init":
            initialize(args.config)
        elif args.operation == "verify-forward":
            config = load_config(args.config)
            imu = config["imu"]
            if (
                imu.get("level_quat_wxyz") is None
                or imu.get("axis_map") != AXIS_MAP
                or not IcmCalibration.load(imu).calibrated
            ):
                raise ValueError(
                    "Forward verification requires the installed calibration and both level directions"
                )
            hardware_imu_mount(config, [1, 0, 0, 0])
            print("Checking the installed correction only. Keep motor power OFF.")
            degrees = digital_level_angle(input, "forward", checking=True)
            report = verify(
                args.config,
                LEVEL_CAPTURE_S,
                args.output,
                candidate=config,
                level_check=("forward", degrees),
            )
            print(
                "Forward accuracy passed."
                if report["passed"]
                else "Forward accuracy failed."
            )
            if not report["passed"]:
                raise SystemExit(1)
        elif args.operation == "verify":
            if not verify(args.config, args.duration, args.output)["passed"]:
                raise SystemExit(1)
        elif args.operation in ("wizard", "accel"):
            if not calibrate(
                args.config,
                args.operation,
                output=args.output,
                restart=args.restart,
                resume=args.resume,
                one_test=args.one_test,
            ):
                raise SystemExit(1)
        else:
            calibrate(args.config, args.operation)
    except (KeyboardInterrupt, EOFError):
        if args.one_test:
            parser.exit(130, "Menu interrupted. Unsaved changes discarded.\n")
        if args.operation in ("wizard", "accel"):
            parser.exit(
                130,
                "Calibration paused. To continue from accepted poses, rerun with --resume.\n",
            )
        parser.exit(130, "ICM-45686 calibration interrupted\n")
    except (ValueError, RuntimeError, OSError, LoopError) as error:
        parser.exit(1, f"ICM-45686: {error}\n")


if __name__ == "__main__":
    main()
