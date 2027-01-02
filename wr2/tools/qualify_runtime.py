"""Run WR2 read-only timing and optionally a supported command test from the Mac."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

from wr2.agents.bno085_test_loop import LoopError, Remote, digest, git, write_json
from wr2.policies.bundle import PolicyBundle
from wr2.sensing.icm45686_imu import MAX_SAMPLE_GAP_S, IcmCalibration
from wr2.sim.real_world import HardwareBuild
from wr2.sim.standing_pose import FILENAME as STANCE_FILE, validate_pose
from wr2.tools import icm45686_remote as launcher
from wr2.tools.stand_feedback import print_warning


STEPS = 1500
DEFAULT_BUNDLE = Path("results/runtime/wr2_cad20261220_restored40m")
SOURCES = launcher.SOURCES + (
    "wr2/tools/qualify_runtime.py",
    "wr2/tools/qualify_delivery.py",
    "wr2/tools/qualify_stand.py",
    "wr2/tools/qualify_walk.py",
    "wr2/tools/setup_standing.py",
    "wr2/tools/stand_feedback.py",
    "wr2/tools/elbow_comparison.py",
    "wr2/actuation/servo_worker.py",
    "wr2/policies/bundle.py",
    "wr2/policies/run_policy.py",
    "wr2/sim/interface.py",
    "wr2/sim/real_world.py",
    "wr2/descriptions/default.yml",
    "wr2/descriptions/wr2/robot.yml",
    "wr2/descriptions/wr2/actuator_order.txt",
    "wr2/descriptions/wr2/wr2.xml",
    "wr2/descriptions/wr2/wr2_mjx.xml",
)


def _feedback(bus, key, shape):
    """Keep partial read-only telemetry aligned with the original control ticks."""
    values = np.full((len(bus), *shape), np.nan)
    for i, snapshot in enumerate(bus):
        if snapshot.get(key) is not None:
            row = np.asarray(snapshot[key], dtype=float)
            if row.shape != shape:
                raise ValueError(f"Invalid shape for {key}")
            values[i] = row
    return values


def summarize(
    path,
    build,
    contract,
    steps=STEPS,
    *,
    stand=False,
    walk=False,
    walk_policy=None,
    diagnostic_only=False,
):
    """Review actual read-only ticks. No command delivery can be qualified here."""
    limits = build.config["timing"]
    errors = []
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream]
    events = [r["event"] for r in rows]
    ticks = [r for r in rows if r["event"] == "tick"]
    diagnostics = {"diagnostic_only": diagnostic_only}

    def finding(message):
        if diagnostic_only:
            diagnostics.setdefault("warnings", []).append(
                dict(kind="read_only", message=message)
            )
        else:
            errors.append(message)

    if walk and ticks:
        start = ticks[0]["time_s"]
        end = next(
            (
                r["time_s"]
                for r in rows
                if r["event"] in ("complete", "fault") and "time_s" in r
            ),
            ticks[-1]["time_s"],
        )
        diagnostics["read_only_stage"] = dict(
            start_s=start,
            end_s=end,
            elapsed_s=end - start,
            planned_ticks=steps,
            completed_ticks=len(ticks),
        )
    for row in rows:
        if row["event"] == "fault":
            diagnostics["fault_type"] = row.get("type")
            for name in ("imu_fault", "imu_poll", "voltage_fault"):
                if name in row:
                    diagnostics[name] = row[name]
            if diagnostics and "time_s" in row:
                diagnostics["fault_time_s"] = row["time_s"]
        if "imu_timing_events" in row:
            diagnostics["imu_timing_events"] = row["imu_timing_events"]
    shutdown = events[-1:] == ["disabled"] and "shutdown_fault" not in events
    for row in rows:
        if "reason" not in row:
            continue
        if row["event"] == "fault" and row.get("type") not in (
            "KeyboardInterrupt",
            "SystemExit",
        ):
            finding(row["reason"])
        else:
            errors.append(row["reason"])
    if events != ["start"] + ["tick"] * steps + ["complete", "disabled"]:
        finding(f"Incomplete read-only run ({len(ticks)}/{steps} ticks)")
    if not shutdown:
        errors.append("Clean shutdown was not recorded")
    if (
        not rows
        or rows[0].get("read_only") is not True
        or rows[0].get("max_steps") != steps
    ):
        errors.append("Expected read-only session header is missing")
        return dict(
            passed=False,
            ticks=len(ticks),
            errors=errors,
            shutdown_complete=shutdown,
            **diagnostics,
        )
    if any(
        r["index"] != n
        or len(r["actor_input"]) != contract.observation_size
        or len(r["action"]) != len(contract.active_indices)
        or "target_units" in r["hardware"]
        for n, r in enumerate(ticks)
    ):
        errors.append("Invalid inference sequence or hardware target submitted")
    if len(ticks) < 2:
        return dict(
            passed=not errors,
            ticks=len(ticks),
            errors=errors,
            shutdown_complete=shutdown,
            **diagnostics,
        )
    if walk:
        from wr2.tools.qualify_walk import DEFAULT_TEMPO, TEMPO_DIVISORS, command

        forward = walk_policy.walk_command if walk_policy else command(contract)
        divisor = (
            walk_policy.tempo_divisor if walk_policy else TEMPO_DIVISORS[DEFAULT_TEMPO]
        )
        if (
            rows[0].get("action_delay_steps") != 0
            or rows[0].get("tempo_divisor") != divisor
            or any(
                not np.allclose(t["command"], forward, atol=1e-7, rtol=0) for t in ticks
            )
        ):
            errors.append("Read-only workload differs from the supported walk")
    # Only completed observations have full telemetry. Exclude the fault
    # timestamp from the control cadence and retain the original fault reason.
    periods = np.diff([r["time_s"] for r in rows if r["event"] in ("tick", "complete")])
    deadline = contract.control_period_s + limits["max_cycle_overrun_s"]
    if not np.all((periods > 0) & (periods <= deadline)):
        finding("Control tick interval exceeded the configured deadline")
    if not np.isclose(
        periods.mean(),
        contract.control_period_s,
        rtol=0,
        atol=limits["max_cycle_overrun_s"],
    ):
        finding("Observed control period does not match the walking policy")
    positions, health = {}, {}
    misses, recoveries, max_reads, retries = {}, {}, {}, {}
    for role, motors in build.boards.items():
        bus = [r["hardware"]["buses"][role] for r in ticks]
        last = bus[-1]
        if "read_retries" in last:
            retries[role] = dict(read=last["read_retries"], write=last["write_retries"])
        if "position_misses" in last:
            max_reads[role] = last["max_position_read_s"]
            for index, motor in enumerate(motors):
                if last["position_misses"][index]:
                    misses[motor.name] = last["position_misses"][index]
                    recoveries[motor.name] = last["position_recoveries"][index]
        if any(b["write_commands"] != 0 or b["last_submit_s"] is not None for b in bus):
            errors.append(f"Unexpected servo command on {role}")
        try:
            shape = (len(motors), 3)
            states = _feedback(bus, "health", shape)
            stamps = _feedback(bus, "health_time_s", shape)
            health_ages = _feedback(bus, "health_age_s", shape)
            ages = _feedback(bus, "position_age_s", (len(motors),))
        except (TypeError, ValueError) as exc:
            finding(f"Invalid servo feedback on {role}. {exc}")
            continue
        missing_health = np.isnan(states) | np.isnan(stamps) | np.isnan(health_ages)
        for i, motor in enumerate(motors):
            name = f"{role} {motor.name} (ID {motor.servo_id})"
            peak = np.fmax.reduce(states[:, i, 0])
            if peak >= contract.temperature_shutdown_c:
                finding(
                    f"{name} reached {peak:g}°C (shutdown at {contract.temperature_shutdown_c:g}°C). "
                    "Keep WR2 supported and cut motor power to cool the servo."
                )
            low, high = contract.voltage_range_v
            volts = states[:, i, 1]
            if np.any((volts < low) | (volts > high)):
                finding(
                    f"{name} reported voltage outside {low:g}–{high:g} V during preflight."
                )
            missing = np.isnan(ages[:, i]) | missing_health[:, i].any(axis=1)
            if missing.any():
                count = int(missing.sum())
                message = f"Missing servo feedback on {name} for {count} ticks."
                if walk or diagnostic_only:
                    diagnostics.setdefault("warnings", []).append(
                        dict(
                            kind="missing_feedback",
                            bus=role,
                            joint=motor.name,
                            id=motor.servo_id,
                            ticks=count,
                            message=message,
                        )
                    )
                else:
                    errors.append(message)
            # A missing reading must not hide a valid torque-on report.
            loaded = states[:, i, 2]
            if (
                not np.isin(loaded[~np.isnan(loaded)], (0, 1)).all()
                or np.isinf(stamps[:, i, 2]).any()
            ):
                finding(f"{name} has invalid torque feedback")
                continue
            on = np.unique(stamps[(loaded == 1) & np.isfinite(stamps[:, i, 2]), i, 2])
            if on.size:
                diagnostics.setdefault("torque_on_samples", {})[motor.name] = len(on)
                diagnostics.setdefault("warnings", []).append(
                    dict(
                        kind="torque_on",
                        message=f"{name} reported torque ON in {len(on)} distinct readings. Keep WR2 supported.",
                    )
                )
        if walk or diagnostic_only:
            position_misses = sum(last.get("position_misses", ()))
            health_misses = int(np.sum(last.get("health_misses", ())))
            if position_misses or health_misses:
                diagnostics.setdefault("warnings", []).append(
                    dict(
                        kind="missed_replies",
                        bus=role,
                        position=position_misses,
                        health=health_misses,
                        message=f"{role} missed {position_misses} position and {health_misses} health replies including retries.",
                    )
                )
        for field, values, limit in (
            ("Encoder", ages, limits["max_position_age_s"][role]),
            ("Health", health_ages, limits["max_health_age_s"]),
        ):
            if np.isinf(values).any() or np.any(values < 0):
                finding(f"Invalid {field.lower()} age on {role}")
                continue
            if not np.any(values > limit):
                continue
            if not (walk or diagnostic_only):
                finding(f"{field} age exceeded the limit on {role}")
                continue
            # Group consecutive and recurring late samples by joint. A cached
            # reading can appear on many control ticks.
            per_joint = np.fmax.reduce(values, axis=2) if field == "Health" else values
            for motor, series in zip(motors, per_joint.T):
                late = np.flatnonzero(series > limit)
                if late.size:
                    peak = float(series[late].max())
                    diagnostics.setdefault("warnings", []).append(
                        dict(
                            kind=f"stale_{field.lower()}",
                            bus=role,
                            joint=motor.name,
                            id=motor.servo_id,
                            first_tick=int(late[0]),
                            ticks=int(late.size),
                            max_age_s=peak,
                            limit_s=limit,
                            message=(
                                f"{field} age on {role} {motor.name} (ID {motor.servo_id}) "
                                f"peaked at {peak * 1000:.2f} ms (limit {limit * 1000:g} ms). "
                                f"Late ticks {late.size}, first at tick {late[0]}."
                            ),
                        )
                    )
        for motor, age in zip(motors, np.fmax.reduce(ages, axis=0)):
            positions[motor.name] = float(age) if np.isfinite(age) else None
        valid = health_ages[np.isfinite(health_ages)]
        health[role] = float(valid.max()) if valid.size else None
    ages = np.asarray([r["hardware"]["imu_age_s"] for r in ticks])
    imu = [r["hardware"]["imu"] for r in ticks]
    samples = np.array([d["sample_count"] for d in imu])
    sample_times = np.asarray([r["observation_time_s"] for r in ticks])[:, None] - ages
    stamps = sample_times[:, 0]
    gap = max(d["max_sample_gap_s"] for d in imu)
    rate = (
        float((samples[-1] - samples[0]) / (stamps[-1] - stamps[0]))
        if stamps[-1] > stamps[0]
        else 0
    )
    if (
        not 160 <= rate <= 240
        or not 0 < gap <= MAX_SAMPLE_GAP_S
        or not np.all(
            (ages >= 0) & (ages <= min(limits["max_imu_age_s"], MAX_SAMPLE_GAP_S))
        )
    ):
        finding("IMU rate, sample gap or freshness failed")
    advanced = (np.diff(samples) > 0) & np.all(
        np.diff(sample_times, axis=0) > 0, axis=1
    )
    stalled = np.flatnonzero(~advanced) + 1
    if stalled.size:
        diagnostics["imu_stalled_ticks"] = stalled.tolist()
        for i in diagnostics["imu_stalled_ticks"]:
            # A 50 Hz reader can see the same 200 Hz worker snapshot twice.
            # Both timestamps are reconstructed by subtracting logged ages.
            if (
                stand
                and i < len(advanced)
                and advanced[i]
                and samples[i] == samples[i - 1]
                and np.allclose(sample_times[i], sample_times[i - 1], rtol=0, atol=1e-9)
            ):
                diagnostics.setdefault("warnings", []).append(
                    dict(
                        kind="imu_repeat",
                        tick=i,
                        sample_count=int(samples[i]),
                        age_s=float(max(ages[i])),
                        recovered_tick=i + 1,
                    )
                )
            else:
                finding(f"IMU sample count or timestamp did not advance at tick {i}")
                if not diagnostic_only:
                    break
    return dict(
        passed=not errors,
        errors=errors,
        ticks=len(ticks),
        shutdown_complete=shutdown,
        scope="Diagnostic readings only. No motion authorization."
        if diagnostic_only
        else "Read-only preflight for suspended standing only. No walking authorization."
        if stand
        else "Completed read-only ticks only. Command delivery and physical motion remain unqualified.",
        loop_hz=float(1 / periods.mean()) if periods.mean() > 0 else 0,
        max_tick_interval_s=float(periods.max()),
        max_inference_s=max(r["inference_s"] for r in ticks),
        max_read_s=max(r["read_s"] for r in ticks),
        max_position_age_s=positions,
        position_misses=misses,
        position_recoveries=recoveries,
        **({"io_retries": retries} if retries else {}),
        max_position_read_s=max_reads,
        max_health_age_s=health,
        imu_hz=rate,
        max_imu_age_s=float(ages.max()),
        max_imu_gap_s=gap,
        **diagnostics,
    )


def run(
    host,
    bundle_path,
    dry_run=False,
    delivery=False,
    elbows=False,
    hold_42=False,
    diagnose_timing=False,
    stand=False,
    reviewed_delivery=None,
    walk=False,
    speed=None,
    tempo=None,
    measure_stand=False,
    setup_stand=False,
    usbmon=False,
):
    if usbmon and not setup_stand:
        raise ValueError("USB tracing is only available for standing setup")
    if setup_stand:
        measure_stand = True
    setup_name = "setup_standing" if setup_stand else "measure_stand"
    pose_report = "standing_setup.json" if setup_stand else "standing_orientation.json"
    if not walk and (speed is not None or tempo is not None):
        raise ValueError("--speed and --tempo require --walk")
    if reviewed_delivery is not None and not stand:
        raise ValueError("--reviewed-delivery requires --stand")
    if hold_42 and not delivery:
        raise ValueError("--hold-42 requires --delivery")
    if sum((delivery, elbows, stand, walk, measure_stand)) > 1:
        raise ValueError(
            "Choose either delivery, elbow comparison, suspended standing, standing measurement or supported walking"
        )
    supported = walk or measure_stand
    powered = delivery or elbows or stand or supported
    bundle = PolicyBundle.load(bundle_path)
    root = launcher.ROOT
    sources = SOURCES + (("wr2/tools/standing_usb.py",) if usbmon else ())
    if git(root, "status", "--porcelain", "--", *sources):
        raise LoopError("Commit the runtime sources before deployment")
    sha = git(root, "rev-parse", "HEAD")
    remote = Remote(host=host)
    repo = Path(remote.repository)
    base = Path("results/runtime/qualification")
    source = repo / base / "source" / sha
    session = base / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    local, output = root / session, repo / session
    installed = repo / "wr2/descriptions/wr2/motors.yml"
    stance_file = root / "wr2/descriptions/wr2" / STANCE_FILE
    command = [
        ".venv/bin/python",
        "-m",
        "wr2.policies.run_policy",
        "--bundle",
        str(output / "bundle"),
        "--hardware-config",
        str(output / "motors.yml"),
        "--read-only",
        "--max-steps",
        str(STEPS),
        "--log",
        str(output / "ticks.jsonl"),
    ]
    if diagnose_timing:
        command.append("--diagnose-timing")
    if dry_run or supported:
        build = HardwareBuild.load(
            root / "wr2/descriptions/wr2/motors.yml", bundle.contract
        )
    if supported:
        from wr2.tools import qualify_walk

        tempo = qualify_walk.DEFAULT_TEMPO if tempo is None else tempo
        policy = (
            qualify_walk.load_policy(bundle, speed=speed, tempo=tempo) if walk else None
        )
        if walk and getattr(build, "standing_pose_rad", None) is not None:
            policy.standing_target = build.standing_pose_rad
        evidence = qualify_walk.evidence(
            root / base, build, bundle, host=host, measure_stand=measure_stand
        )
        forward = policy.walk_command if walk else qualify_walk.command(bundle.contract)
        command.extend(
            [
                "--walk-preflight",
                tempo,
                "--action-delay-steps",
                "0",
                "--command",
                *map(str, forward),
            ]
        )
    manifest = dict(
        git_sha=sha,
        source=str(source),
        host=host,
        output=str(output),
        config=str(installed),
        command=command,
        bundle=bundle.manifest,
        source_hashes={p: digest(root / p) for p in sources},
    )
    if powered:
        manifest["delivery_command"] = [
            ".venv/bin/python",
            "-m",
            "wr2.tools.setup_standing" if setup_stand else "wr2.tools.qualify_delivery",
            "--session",
            str(output),
        ]
        if elbows:
            manifest["delivery_command"].append("--elbows")
        if hold_42:
            manifest["delivery_command"].append("--hold-42")
        if supported and diagnose_timing:
            manifest["delivery_command"].append("--diagnose-timing")
        if usbmon:
            manifest["delivery_command"].append("--usbmon")
        if measure_stand:
            manifest["delivery_command"].extend(
                [
                    "--stand-sha256" if setup_stand else "--measure-stand",
                    evidence["stand_sha256"],
                ]
            )
            manifest[setup_name] = dict(
                **evidence,
                startup="Measured pose → calibrated zero → verified standing → 5 s settling → "
                + (
                    "interactive hip tuning → release and save"
                    if setup_stand
                    else "powered level entry → torque release"
                ),
                policy_ticks=0,
                report=pose_report,
            )
            if setup_stand:
                manifest[setup_name]["save_to"] = str(stance_file)
                manifest[setup_name]["controls"] = (
                    "f/F +3/+5, b/B -3/-5 hip units, s save, q cancel"
                )
        if walk:
            manifest["delivery_command"].extend(
                [
                    "--walk",
                    evidence["stand_sha256"],
                    "--speed",
                    str(forward[0]),
                    "--tempo",
                    tempo,
                ]
            )
            manifest["supported_walk"] = dict(
                **evidence,
                startup="Measured pose → calibrated zero → verified standing → walking",
                command=forward,
                tempo=tempo,
                action_delay_steps=0,
                ticks=qualify_walk.WALK_TICKS,
                phase_ticks=qualify_walk.PHASE_TICKS,
                timing=qualify_walk.TRIAL_TIMING,
                stability_ticks=qualify_walk.STABILITY_TICKS,
                gyro_limit_rad_s=qualify_walk.WALK_EXIT_RATE_RAD_S,
                phase_period_s=policy.gait_cycle_s,
                tempo_divisor=policy.tempo_divisor,
                max_target_step_deg=float(np.degrees(policy.max_target_step_rad)),
                speed_warning=policy.speed_warning,
                stance_warning=policy.stance_warning,
                torque_release="immediate at trial end or fault",
            )
            if getattr(build, "standing_pose_rad", None) is not None:
                from wr2.tools.qualify_stand import forward_stance

                manifest["supported_walk"]["standing_hips"] = forward_stance(
                    build, bundle.contract
                )["hips"]
        if stand:
            manifest["delivery_command"].append("--stand")
            if reviewed_delivery is not None:
                manifest["delivery_command"].extend(
                    ["--reviewed-delivery", reviewed_delivery]
                )
    if dry_run:
        if measure_stand:
            from wr2.tools.qualify_stand import forward_stance

            manifest[setup_name]["forward_pose"] = forward_stance(
                build, bundle.contract
            )
        if walk:
            manifest["supported_walk"]["mock"] = qualify_walk.mock_preview(policy)
        if stand:
            from wr2.tools.qualify_stand import delivery_evidence

            evidence = delivery_evidence(
                root / base,
                build,
                bundle,
                host=host,
                reviewed_delivery=reviewed_delivery,
            )
            manifest["delivery_evidence"] = evidence["delivery_session"]
            if "delivery_review" in evidence:
                manifest["delivery_review"] = evidence["delivery_review"]
        print(json.dumps(manifest, indent=2))
        return 0
    if powered and not sys.stdin.isatty():
        raise LoopError("Use an attended terminal for the powered delivery test")
    if powered:
        print(
            "Support WR2's full weight before starting. After diagnostics, the Pi will "
            "reset residual servo torque to OFF before the motion prompt.",
            flush=True,
        )
    if walk and policy.speed_warning:
        print_warning(policy.speed_warning)
    if walk and policy.stance_warning:
        print_warning(policy.stance_warning)
    print(
        f"Read-only run on {remote.target}. Support WR2, power the servos and stop other controllers.",
        flush=True,
    )
    if supported:
        print(
            f"[deploy] START  Prepare {sha[:8]} and match the Pi hardware to the standing record.",
            flush=True,
        )
    launcher.prepare_pi(remote, local, manifest)
    # Pin the actual Pi configuration without modifying the installed file.
    remote.python(
        "from pathlib import Path; import sys,shutil; out=Path(sys.argv[1]); "
        "(out/'bundle').mkdir(parents=True); shutil.copyfile(sys.argv[2],out/'motors.yml')",
        output,
        installed,
    )
    remote.copy(local / "motors.yml", str(output / "motors.yml"), download=True)
    if stance_file.is_file():
        (local / STANCE_FILE).write_bytes(stance_file.read_bytes())
        remote.copy(local / STANCE_FILE, str(output / STANCE_FILE))
    local_config = build.config if supported else None
    local_pose = getattr(build, "standing_pose_rad", None) if supported else None
    build = HardwareBuild.load(local / "motors.yml", bundle.contract)
    if supported and (
        build.config != local_config
        or getattr(build, "standing_pose_rad", None) != local_pose
        or qualify_walk.evidence(
            root / base, build, bundle, host=host, measure_stand=measure_stand
        )
        != evidence
    ):
        raise LoopError("Standing evidence changed before preflight")
    if reviewed_delivery is not None:
        from wr2.tools.qualify_stand import delivery_evidence

        evidence = delivery_evidence(
            root / base, build, bundle, host=host, reviewed_delivery=reviewed_delivery
        )
        print(
            f"Reviewed delivery {reviewed_delivery} for suspended standing only. "
            f"Prior pass {evidence['delivery_session']}. No delivery stroke will run."
        )
    imu = build.config["imu"]
    if (
        imu.get("sensor") != "icm45686"
        or not IcmCalibration.load(imu).calibrated
        or imu.get("level_quat_wxyz") is None
    ):
        raise LoopError("Installed ICM calibration is incomplete")
    for name in (
        "manifest.json",
        "policy.onnx",
        "contract.json",
        "training_config.yaml",
        "run_config.json",
    ):
        remote.copy(bundle.root / name, str(output / "bundle" / name))
    if supported:
        print(
            f"[deploy] DONE  Policy and hardware snapshot ready. Local results in {local}\n"
            f"[read_only] START  {STEPS} ticks at 50 Hz, about {STEPS / 50:g} s. Checking feedback and torque state without motor commands.",
            flush=True,
        )
    else:
        print(f"Collecting {STEPS} ticks. Local results in {local}", flush=True)
    status = subprocess.run(
        [
            "ssh",
            *remote.options,
            remote.target,
            "cd " + shlex.quote(str(source)) + " && exec " + shlex.join(command),
        ]
    ).returncode
    if (
        remote.python(
            "from pathlib import Path; import sys; print(int(Path(sys.argv[1]).is_file()))",
            output / "ticks.jsonl",
        )
        != "1"
    ):
        raise LoopError(
            "Pi did not produce a timing log. Check the preceding Pi output."
        )
    log = local / "ticks.jsonl"
    remote.copy(log, str(output / "ticks.jsonl"), download=True)
    result = summarize(
        log,
        build,
        bundle.contract,
        stand=stand,
        walk=supported,
        walk_policy=policy if walk else None,
        diagnostic_only=stand or supported or not powered,
    )
    if status and not (
        status == 1
        and result.get("diagnostic_only")
        and result.get("fault_type")
        and result["passed"]
        and result["shutdown_complete"]
    ):
        result["passed"] = False
        result["errors"].append(f"Pi command exited with status {status}")
    if supported:
        stage = result.get("read_only_stage")
        detail = ""
        if stage:
            detail = f"  {stage['completed_ticks']}/{STEPS} ticks, {stage['elapsed_s']:.2f} s"
        label = "DIAGNOSTIC" if result.get("diagnostic_only") else "PASSED"
        print(
            f"[read_only] {label if result['passed'] else 'FAILED'}{detail}", flush=True
        )
    write_json(local / "summary.json", result)
    print(json.dumps(result, indent=2))
    for warning in result.get("warnings", []):
        if "message" in warning:
            print_warning(warning["message"])
        elif warning["kind"] == "imu_repeat":
            print_warning(
                f"Tick {warning['tick']} reused IMU sample {warning['sample_count']} "
                f"at {warning['age_s'] * 1000:.2f} ms old. Fresh data at tick {warning['recovered_tick']}."
            )
    print(f"Pi checkout {source}\nPi bundle {output / 'bundle'}")
    if not result["passed"]:
        return 1
    if not powered:
        print(
            "Read-only diagnostics complete. No torque changes or movement commands were sent."
        )
        return 0
    if setup_stand:
        print(
            "Fit the full-weight harness. WR2 will zero all servos and settle into standing. "
            "Wait for READY. Saving or quitting releases torque immediately.",
            flush=True,
        )
    elif measure_stand:
        print(
            "Fit the overhead harness. WR2 will move to calibrated zero, then bend at both hips to test a forward stance. "
            "No steps. After 5 s, torque stays ON for your digital level entry. "
            "Torque stays ON for a requested retry. The harness must catch WR2 on capture, q or any fault.",
            flush=True,
        )
    if walk:
        print(
            f"Matched standing test {evidence['stand_session']}. Fit the overhead harness before confirming. "
            "WR2 will straighten its legs to calibrated zero before moving to standing. "
            f"{policy.description} {qualify_walk.TRIAL_TIMING} Faults release torque immediately.",
            flush=True,
        )
    if stand:
        print(
            "STAGE A. Suspend WR2 securely by the torso, both feet clear of the floor. "
            "Keep all joints clear and the motor power cutoff within reach.",
            flush=True,
        )
    print(
        "Keep WR2 supported during torque-off initialization. Confirm motion separately.",
        flush=True,
    )
    command = (
        "cd "
        + shlex.quote(str(source))
        + " && exec "
        + shlex.join(manifest["delivery_command"])
    )
    status = subprocess.run(
        ["ssh", *remote.options, "-t", remote.target, command]
    ).returncode
    if usbmon:
        trace = local / "right_leg.usbmon"
        try:
            remote.copy(trace, str(output / trace.name), download=True)
            print(f"USB trace saved to {trace}", flush=True)
        except LoopError as exc:
            print_warning(f"USB trace unavailable. {exc}")
    path = local / (
        pose_report
        if measure_stand
        else "walk.json"
        if walk
        else "stand.json"
        if stand
        else "elbows.json"
        if elbows
        else "delivery.json"
    )
    if supported:
        print(f"[collect] START  Download {path.name} from the Pi.", flush=True)
    if (
        remote.python(
            "from pathlib import Path; import sys; p=Path(sys.argv[1]); print(int(p.is_file() and p.stat().st_size>0))",
            output / path.name,
        )
        != "1"
    ):
        raise LoopError(
            "No powered test report. Check the Pi output and confirm torque is off."
        )
    remote.copy(path, str(output / path.name), download=True)
    report = json.loads(path.read_text())
    if report.get("preflight_only"):
        print_warning(f"Pi preflight failed before arming. {report['errors'][0]}")
        print(f"Saved {path}. No movement or torque-enable commands were sent.")
        return 1
    if measure_stand and not report.get("shutdown_complete"):
        print_warning("Shutdown unconfirmed. Support WR2 and cut servo power now.")
    if report.get("fault") and report.get("shutdown_error"):
        fault = report["fault"]
        print_warning(
            f"Initial fault during {fault['stage']} at tick {fault['tick']}: {fault['message']}"
        )
        print_warning(f"Shutdown also failed: {report['shutdown_error']}")
    if supported:
        print(f"[collect] DONE  Saved {path}", flush=True)
    if "post_release_imu" in report:
        print(
            f"Recorded {len(report['post_release_imu'])} IMU samples after torque release."
        )
    for warning in report.get("warnings", []):
        if warning["kind"] == "encoder_age":
            recovered = warning.get("recovered_tick")
            outcome = (
                "recovery unconfirmed"
                if recovered is None
                else f"recovered at tick {recovered}"
            )
            print_warning(
                f"{warning['joint']} (ID {warning['id']}) encoder peaked at "
                f"{warning['peak_age_s'] * 1000:.2f} ms, {outcome}."
            )
        elif warning["kind"] == "release_recovered":
            print_warning(
                f"{warning['bus']} ID {warning['id']} confirmed torque off on "
                f"attempt {warning['attempts']}."
            )
        elif warning["kind"] == "io_retries":
            print_warning(
                f"{warning['bus']} used {warning['read']} read and "
                f"{warning['write']} write retries."
            )
        elif warning["kind"] == "encoder_spike":
            print_warning(f"{warning['joint']} spike cleared on fresh reads.")
        elif warning["kind"] == "encoder_rejected":
            print_warning(
                f"{warning['joint']} rejected a reading of {warning['units']} "
                f"at target {warning['target_units']}. See encoder_events."
            )
    completed = (
        report.get("completed", report["passed"])
        if stand or supported
        else report["passed"]
    )
    if (stand or supported) and completed:
        from wr2.tools.qualify_stand import assess

        try:
            if supported:
                print(
                    "[Mac replay] START  Check recorded feedback and commands.",
                    flush=True,
                )
            if (supported or reviewed_delivery is not None) and any(
                report.get(k, {}) != value for k, value in evidence.items()
            ):
                raise ValueError("Pi standing evidence differs from the Mac")
            assess(
                report,
                build,
                bundle.contract,
                walk_policy=policy if walk else None,
                measure_stand=measure_stand,
                setup_stand=setup_stand,
            )
            if report["passed"] != (
                report["pose_verified"]
                and report["command_trace_verified"]
                and (not supported or report["stability"]["passed"])
                and (
                    not measure_stand
                    or setup_stand
                    or (
                        report["pitch_in_range"] is not False
                        and report["level_comparison"]["within_tolerance"]
                    )
                )
            ):
                raise ValueError(
                    "Pi standing verdict differs from the recorded evidence"
                )
        except (ValueError, RuntimeError, KeyError) as exc:
            raise LoopError(
                f"Motion trace verification failed for {path}. {exc}"
            ) from exc
        if supported:
            print("[Mac replay] DONE  Motion trace verified.", flush=True)
        if not report["passed"]:
            print_warning(
                f"Diagnostic completed without a full pass. Review {path.name} before further motion."
            )
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in (
                    "ticks",
                    "delivery_trace",
                    "release_checks",
                    "samples",
                    "strokes",
                    "post_release_imu",
                    "imu_timing_events",
                    "stages",
                )
            },
            indent=2,
        )
    )
    angles = report.get("standing_orientation")
    if angles:
        print(
            f"Standing pose over the last {angles['ticks']} recorded hold ticks "
            f"({angles['distinct_samples']} distinct IMU samples)"
        )
        for axis, positive, negative in (
            ("pitch", "forward", "backward"),
            ("roll", "right", "left"),
        ):
            angle = angles[f"mean_{axis}_deg"]
            direction = positive if angle > 0 else negative if angle < 0 else "level"
            print(
                f"  {axis.capitalize()} {angle:+.2f}° ({direction}), standard deviation {angles[f'std_{axis}_deg']:.2f}°"
            )
        if "pitch_change_deg" in angles:
            print(
                f"  Change from first to last second  pitch {angles['pitch_change_deg']:+.2f}°, roll {angles['roll_change_deg']:+.2f}°"
            )
    print(
        f"Saved {path}. Review before further motion. No arming permission was changed."
    )
    if measure_stand:
        if any(stage["status"] == "cancelled" for stage in report.get("stages", [])):
            if setup_stand:
                print("Setup cancelled. The saved standing pose is unchanged.")
                return 0 if report.get("shutdown_complete") else 1
            return 2
        if setup_stand:
            if status or not (
                completed and report["passed"] and report["release_verified"]
            ):
                print_warning(
                    "Setup did not verify. The standing pose was not changed."
                )
                return 1
            candidate = local / "saved_standing_pose.json"
            c = bundle.contract
            validate_pose(
                report["saved_pose"],
                c.actuator_names,
                c.lower_rad,
                c.upper_rad,
                c.model_sha256,
            )
            write_json(candidate, report["saved_pose"])
            remote.copy(candidate, str(output / candidate.name))
            remote.python(
                "from pathlib import Path; import sys,shutil; src,dst=map(Path,sys.argv[1:]); "
                "tmp=dst.with_suffix('.tmp'); shutil.copyfile(src,tmp); tmp.replace(dst)",
                output / candidate.name,
                installed.with_name(STANCE_FILE),
            )
            write_json(stance_file, report["saved_pose"])
            print(f"Saved standing targets on the Pi and at {stance_file}.")
            return 0
        if pair := report.get("level_comparison"):
            print(
                f"At entry  level {pair['level_pitch_deg']:+.2f}°, "
                f"IMU {pair['imu_pitch_deg']:+.2f}°, "
                f"IMU minus level {pair['error_deg']:+.2f}° "
                f"(sample {pair['sample_delay_ms']:.2f} ms after Pi input)."
            )
            if not pair["within_tolerance"]:
                print_warning(
                    "Pitch disagreement exceeds 1°. Check level placement and direction."
                )
        if "forward_pose" in report:
            limits = report["forward_pose"]["pitch_range_deg"]
            goal = (
                "Saved stance"
                if limits is None
                else f"Target +{limits[0]:g}° to +{limits[1]:g}°"
            )
            accepted = status == 0 and report["passed"] and report["release_verified"]
            print(
                f"{goal} {'VERIFIED' if accepted else 'UNVERIFIED'}. Walking targets unchanged."
            )
        return (
            0 if status == 0 and report["passed"] and report["release_verified"] else 1
        )
    if walk:
        outcome = qualify_walk.physical_review(report, status)
        write_json(local / "walk_review.json", outcome)
        print(
            f"Supported walking result {outcome['verdict'].upper()}. Saved {local / 'walk_review.json'}."
        )
        return 0 if outcome["verdict"] == "passed" else 1
    return 0 if status == 0 and completed and report["release_verified"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="wrdev.local")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument(
        "--delivery",
        action="store_true",
        help="After a fresh read-only pass, offer an attended powered 2.4-degree out-and-back on all 19 servos",
    )
    motion.add_argument(
        "--stand",
        action="store_true",
        help="After read-only timing, offer one attended suspended home pose, hold and return",
    )
    motion.add_argument(
        "--measure-stand",
        action="store_true",
        help="Hold the forward stance under torque for a digital level reading or q, then release without stepping",
    )
    motion.add_argument(
        "--walk",
        action="store_true",
        help="After preflight, zero all 19 servos, verify standing and walk forward for 4.8 s with support",
    )
    parser.add_argument(
        "--speed",
        type=float,
        metavar="M/S",
        help="Forward speed for --walk in physical m/s (default 0.04984 on WR2)",
    )
    parser.add_argument(
        "--tempo",
        choices=("half", "normal"),
        help="Stepping rhythm for --walk (default half). Both run at 50 Hz.",
    )
    motion.add_argument(
        "--elbows",
        action="store_true",
        help="After read-only timing, compare just the two supported elbows at ±10, ±20 and ±30 units",
    )
    parser.add_argument(
        "--reviewed-delivery",
        metavar="SESSION",
        help="For --stand only, review the latest one-count return shortfall alongside its preceding pass",
    )
    parser.add_argument(
        "--hold-42",
        action="store_true",
        help="With --delivery, slowly align right elbow ID 42 to home, then hold it while the other 18 servos move",
    )
    parser.add_argument(
        "--diagnose-timing",
        action="store_true",
        help="Trace slow ICM polls, SPI reads and garbage collection in the read-only stage and powered --walk or --measure-stand",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the local bundle and mapping without SSH",
    )
    args = parser.parse_args()
    interactive = args.measure_stand and not args.dry_run and sys.stdin.isatty()
    while True:
        try:
            status = run(
                args.host,
                args.bundle,
                args.dry_run,
                args.delivery,
                args.elbows,
                args.hold_42,
                args.diagnose_timing,
                stand=args.stand,
                walk=args.walk,
                measure_stand=args.measure_stand,
                speed=args.speed,
                tempo=args.tempo,
                reviewed_delivery=args.reviewed_delivery,
            )
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            if not interactive:
                parser.exit(1, f"Runtime qualification failed. {exc}\n")
            print_warning(f"Runtime qualification failed. {exc}")
            status = 1
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            parser.exit(1, f"Runtime qualification failed. {exc}\n")
        if status != 1 or not interactive:
            raise SystemExit(status)
        print_warning(
            "Measurement incomplete. No automatic rearming. Check the fault and verify torque is off."
        )
        while True:
            try:
                choice = (
                    input("r = fresh preflight and measurement | q = quit: ")
                    .strip()
                    .lower()
                )
            except (EOFError, KeyboardInterrupt):
                raise SystemExit(status) from None
            if choice == "q":
                raise SystemExit(status)
            if choice == "r":
                break


if __name__ == "__main__":
    main()
