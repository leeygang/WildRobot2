"""Offline Mac review of one attended WR2 normal-tempo Rust walk."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from wr2.policies.bundle import OnnxPolicy, PolicyBundle, file_sha256
from wr2.policies.walk import torso_euler
from wr2.sim.real_world import HardwareBuild
from wr2.tools import qualify_walk
from wr2.tools.assess_rust_delivery import ROLES, check_samples, require
from wr2.tools.compare_runtime import timing_ms
from wr2.tools.walk_usb import usb_report

# Older trials keep their original simulation. Only the current actor can arm.
MANIFEST = "f05214019682ff265dddf669b355a86f5f7a98d6d6a3e7512a918f7b4a5d0eb7"
REFERENCE = "c315865d0da4258667443ebe74c49b97f19fa0622b5ab4fdeffbc662edbba844"
REVIEWED_REFERENCES = {
    MANIFEST: REFERENCE,
    "4143e5c257d71d5eb2cead121e084be8be8232c415547a6efc4870ff378637d8": (
        "5e76b89e2f076ac753a0a582f779354b3e2962751c2d1ffd26e5939fcb894b97"
    ),
}
ZERO_TICKS = 250
PREP = ["zero"] * ZERO_TICKS + ["zero_hold"] * 50 + ["prepare"] * 150 + ["stand"] * 150
STAGES = PREP + [stage for stage, _ in qualify_walk.schedule()]


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def timeline(ticks, sim):
    """Align by commanded step. Keep wall time and the measured initial offset."""
    rows = []
    start = next((t["time_s"] for t in ticks if t["state"] == "walk"), None)
    for t in ticks:
        roll, pitch, yaw = np.degrees(torso_euler(t["torso_quat_wxyz"])).astype(float)
        i = t["index"] - len(PREP)
        ref = float(sim[i, 0]) if 0 <= i < len(sim) else None
        rows.append(
            dict(
                tick=t["index"],
                stage=t["state"],
                time_s=t["time_s"],
                from_walk_s=None if start is None else t["time_s"] - start,
                pitch_deg=pitch,
                roll_deg=roll,
                yaw_deg=yaw,
                sim_pitch_deg=ref,
                pitch_gap_deg=None if ref is None else pitch - ref,
                pitch_rate_deg_s=np.degrees(t["gyro_rad_s"][1]),
                inference_ms=t["inference_s"] * 1000,
                imu_age_ms=1000 * max(t["hardware"]["imu_age_s"]),
            )
        )
    return rows


def orientation(rows):
    result = {}
    for label, start, end in (
        ("standing", len(PREP) - 50, len(PREP)),
        ("first_400ms", len(PREP), len(PREP) + 20),
        ("walking", len(PREP) + 20, len(PREP) + 240),
        ("return", len(PREP) + 240, len(PREP) + 265),
        ("final_hold", len(STAGES) - 25, len(STAGES)),
    ):
        part = [r for r in rows if start <= r["tick"] < end]
        if not part:
            continue
        angles = np.array([r["pitch_deg"] for r in part])
        result[label] = dict(
            ticks=len(part),
            mean_pitch_deg=float(angles.mean()),
            min_pitch_deg=float(angles.min()),
            max_pitch_deg=float(angles.max()),
            mean_roll_deg=float(np.mean([r["roll_deg"] for r in part])),
        )
        if part[0]["sim_pitch_deg"] is not None:
            result[label]["mean_real_minus_sim_deg"] = float(
                np.mean([r["pitch_gap_deg"] for r in part])
            )
    return result


def verify_zero_ramp(header, ticks, initial, build, c):
    """Reconstruct the integer path independently of model-clipped policy targets."""
    raw = header["zero_start_units"]
    require(
        raw == header["initial_position_units"] == initial
        and len(raw) == 19
        and all(type(u) is int and 0 <= u <= 1000 for u in raw),
        "Initial hold does not match the measured pose",
    )
    for motors in build.boards.values():
        for m in motors:
            j = c.actuator_names.index(m.name)
            start = raw[j]
            zero = m.units(0, c.command_resolution_rad)
            require(
                abs(
                    header["initial_target"][j]
                    - m.radians(start, c.command_resolution_rad)
                )
                < 1e-6,
                f"Initial angle mismatch for {m.name}",
            )
            for n, t in enumerate(ticks[:ZERO_TICKS], 1):
                expected = (
                    start * (ZERO_TICKS - n) + zero * n + ZERO_TICKS // 2
                ) // ZERO_TICKS
                require(
                    t["state"] == "zero"
                    and t["target_units"][j] == expected
                    and abs(
                        t["target_rad"][j]
                        - m.radians(expected, c.command_resolution_rad)
                    )
                    < 1e-6,
                    f"Wrong zero ramp for {m.name} at tick {n - 1}",
                )


def verify_commands(ticks, bundle, build, *, measured_zero=False):
    """Re-evaluate recorded ONNX inputs on the Mac and check the electrical targets."""
    c = bundle.contract
    actor = OnnxPolicy(bundle)
    expected = qualify_walk.command(c)
    peak = 0.0
    for t in ticks:
        walking = t["state"] == "walk"
        require(walking == ("actor_input" in t), "Unexpected policy activity")
        require(
            np.allclose(t["command"], expected if walking else 0, atol=1e-7, rtol=0),
            "Unexpected walking command",
        )
        if walking:
            action = actor.predict(np.asarray(t["actor_input"], np.float32))
            error = float(np.max(np.abs(action - t["action"])))
            require(error <= 2e-5, f"ONNX mismatch at tick {t['index']}")
            peak = max(peak, error)
        if measured_zero and t["state"] == "zero":
            continue  # Already checked against the exact measured-to-zero trajectory.
        for motors in build.boards.values():
            for m in motors:
                j = c.actuator_names.index(m.name)
                target = m.safe_units(
                    t["target_rad"][j],
                    c.command_resolution_rad,
                    c.lower_rad[j],
                    c.upper_rad[j],
                )
                require(
                    target == t["target_units"][j],
                    f"Wrong electrical target for {m.name}",
                )
    return peak


def imu_timeline(samples, off):
    for s in samples:
        roll, pitch, _ = np.degrees(torso_euler(s["quaternion"]))
        t = s["quaternion_s"]
        yield dict(
            time_s=t,
            sample=s["sample_count"],
            pitch_deg=pitch,
            roll_deg=roll,
            pitch_rate_deg_s=np.degrees(s["gyro"][1]),
            from_last_off_confirmation_s=t - max(off) if off else None,
        )


def delivery_warnings(events, boards):
    """Keep unresolved warnings on interrupted runs and use actual latency on recovery."""
    late = {}
    for e in events:
        if e["event"] == "delivery_warning":
            late[e["bus"], e["sequence"]] = dict(
                bus=e["bus"],
                sequence=e["sequence"],
                delivery_ms=None,
                observed_ms=e["age_ms"],
            )
    for role, batches in zip(ROLES, boards, strict=True):
        for d, _ in batches:
            key = role, d["sequence"]
            if key in late or d["finish_s"] >= d["submit_s"] + 0.04:
                late[key] = dict(
                    bus=role,
                    sequence=d["sequence"],
                    delivery_ms=(d["finish_s"] - d["submit_s"]) * 1000,
                )
    return sorted(late.values(), key=lambda w: w["sequence"])


def verify_encoder_check(
    check, batch, written, stamp, limit, step, target, period, used
):
    """Check the send-time evidence when the controller's encoder sample expired."""
    i = check["index"]
    now, latest = check["checked_s"], check["position_s"]
    require(
        batch["start_s"] <= now <= written
        and stamp + limit <= now
        and stamp <= latest <= now
        and 0 <= check["position"] <= 1000,
        f"Invalid encoder recheck for joint {i}",
    )
    if not check["grace"]:
        require(now - latest < limit, f"Invalid refreshed encoder for joint {i}")
        return
    require(
        limit <= now - latest < limit + period
        and check["consecutive_misses"] in (0, 1)
        and 0 < check["peer_s"] <= now
        and now - check["peer_s"] <= period
        and abs(target - check["position"]) <= step
        and used.get(i) != latest,
        f"Invalid single-cycle encoder grace for joint {i}",
    )
    used[i] = latest


def deliveries(ticks, boards, build, c, *, skipped=None, initial=None, partial=False):
    """Verify each independent bus against requests, explicit skips and last sent targets."""
    require(len(boards) == 3, "Missing board trace")
    timeout = build.config["timing"]["command_timeout_s"]
    if skipped is not None:
        require(
            len(skipped) == 3 and initial is not None and len(initial) == 19,
            "Missing walk dispatch evidence",
        )
        step = round(c.max_target_step_rad / c.command_resolution_rad)
    result, samples = {}, []
    for b, (role, batches) in enumerate(zip(ROLES, boards, strict=True)):
        omitted = [] if skipped is None else skipped[b]
        seqs = [d["sequence"] for d, _ in batches]
        require(
            seqs == sorted(seqs) and sorted(seqs + omitted) == list(range(len(ticks))),
            f"Incomplete batch log for {role}",
        )
        motors = build.boards[role]
        indices = [c.actuator_names.index(m.name) for m in motors]
        delays = []
        previous = initial
        last_submit = None
        actions_by_joint = {j: [] for j in indices}
        holds = limits = 0
        used = {}
        refreshed = grace = 0
        last_finish = 0
        for d, writes in batches:
            i = d["sequence"]
            if skipped is not None and last_submit is not None:
                require(
                    d["submit_s"] - last_submit < timeout,
                    f"{role} dispatch gap reached watchdog at tick {i}",
                )
            last_submit = d["submit_s"]
            require(
                ticks[i]["sequence"] == i
                and ticks[i]["time_s"] <= d["submit_s"] <= d["start_s"] <= d["finish_s"]
                and last_finish <= d["start_s"]
                and d["finish_s"] < d["submit_s"] + timeout,
                f"{role} invalid delivery at tick {i}",
            )
            last_finish = d["finish_s"]
            written = {j for j, stamp in enumerate(writes) if stamp is not None}
            require(
                len(writes) == 19
                and len(written) == d["writes"]
                and all(
                    j in indices and d["start_s"] <= writes[j] <= d["finish_s"]
                    for j in written
                ),
                f"{role} invalid write timestamps at tick {i}",
            )
            requested = ticks[i]["target_units"]
            if skipped is None:
                actual = requested
            else:
                actual, held = d["sent_units"], d["held"]
                require(len(actual) == len(held) == 19, "Invalid dispatch record")
                checks = {r["index"]: r for r in d.get("encoder_checks", [])}
                require(
                    len(checks) == len(d.get("encoder_checks", []))
                    and checks.keys() <= written,
                    f"{role} unexpected encoder check at tick {i}",
                )
                for local, j in enumerate(indices):
                    require(
                        type(held[j]) is bool and type(actual[j]) is int,
                        f"{role} invalid joint result at tick {i}",
                    )
                    stamp = ticks[i]["hardware"]["buses"][role]["position_time_s"][
                        local
                    ]
                    limit = build.config["timing"]["max_position_age_s"][role]
                    if j in checks:
                        verify_encoder_check(
                            checks[j],
                            d,
                            writes[j],
                            stamp,
                            limit,
                            step,
                            actual[j],
                            c.control_period_s,
                            used,
                        )
                        grace += int(checks[j]["grace"])
                        refreshed += int(not checks[j]["grace"])
                    else:
                        require(
                            held[j] or d["start_s"] < stamp + limit,
                            f"{role} stale joint advanced at tick {i}",
                        )
                    safe = (
                        previous[j]
                        if held[j]
                        else max(
                            previous[j] - step, min(previous[j] + step, requested[j])
                        )
                    )
                    require(
                        actual[j] == safe, f"{role} unsafe applied target at tick {i}"
                    )
                    holds += int(held[j])
                    limits += int(not held[j] and safe != requested[j])
            if previous is not None:
                changed = {j for j in indices if actual[j] != previous[j]}
                require(changed == written, f"{role} missing or extra move at tick {i}")
            for j in written:
                actions_by_joint[j].append((writes[j], actual[j]))
            previous = actual
            if ticks[i]["state"] == "walk" and written:
                delays.append(d["finish_s"] - ticks[i]["time_s"])
        if skipped is not None and not partial:
            require(
                batches
                and ticks[-1]["time_s"] - last_submit < timeout
                and all(previous[j] == ticks[-1]["target_units"][j] for j in indices),
                f"{role} did not reach the final commanded stance",
            )
        result[role] = dict(
            completed_batches=len(batches),
            skipped_sequences=omitted,
            held_joint_ticks=holds,
            refreshed_encoder_writes=refreshed,
            single_cycle_grace_writes=grace,
            recovery_limited_joint_ticks=limits,
            walk_batches_with_writes=len(delays),
            tick_to_last_write_ms=timing_ms(delays),
        )
        for j, (m, index) in enumerate(zip(motors, indices, strict=True)):
            actions = actions_by_joint[index]
            stamps = [t for t, _ in actions]
            last = -1
            errors = []
            for t in ticks:
                bus = t["hardware"]["buses"][role]
                measured = bus["position_time_s"][j]
                require(measured >= last, f"Reversed encoder clock for {m.name}")
                if measured == last:
                    continue
                last = measured
                k = np.searchsorted(stamps, measured, side="right") - 1
                if k < 0:
                    continue
                written, target = actions[k]
                units = bus["position_units"][j]
                error = (
                    (units - target)
                    * m.direction
                    * np.degrees(c.command_resolution_rad)
                )
                samples.append(
                    dict(
                        joint=m.name,
                        id=m.servo_id,
                        observed_tick=t["index"],
                        stage=t["state"],
                        write_s=written,
                        reply_s=measured,
                        target_units=target,
                        measured_units=units,
                        error_deg=error,
                    )
                )
                if t["state"] == "walk":
                    errors.append(abs(error))
            if errors:
                result[role][m.name] = dict(
                    distinct_replies=len(errors),
                    p95_abs_tracking_deg=float(np.percentile(errors, 95)),
                    max_abs_tracking_deg=float(max(errors)),
                )
    return result, samples


def partial_delivery(
    report, ticks, boards, build, c, root, *, skipped=None, initial=None
):
    report["last_completed_sequence"] = {
        role: batches[-1][0]["sequence"] if batches else None
        for role, batches in zip(ROLES, boards, strict=True)
    }
    # Stop at the first sequence with no known outcome on any board.
    known = [
        {d["sequence"] for d, _ in board}
        | set(skipped[b] if skipped is not None else [])
        for b, board in enumerate(boards)
    ]
    common = next(
        (i for i in range(len(ticks)) if not all(i in seq for seq in known)), len(ticks)
    )
    if common:
        subset = [
            [entry for entry in board if entry[0]["sequence"] < common]
            for board in boards
        ]
        omissions = (
            [[i for i in group if i < common] for group in skipped]
            if skipped is not None
            else None
        )
        report["delivery"], encoders = deliveries(
            ticks[:common],
            subset,
            build,
            c,
            skipped=omissions,
            initial=initial,
            partial=True,
        )
        write_csv(root / "encoders.csv", encoders)
    report["analyzed_delivery_ticks"] = common


def progress(events, ticks):
    lifecycle = [
        e["event"]
        for e in events
        if e["event"]
        not in ("tick", "delivery_warning", "voltage_warning", "walk_warning")
    ]
    stages = [t["state"] for t in ticks]
    return dict(
        complete=stages == STAGES and lifecycle == ["start", "complete", "disabled"],
        planned_ticks=len(STAGES),
        walk_ticks=stages.count("walk"),
        planned_walk_ticks=STAGES.count("walk"),
        return_ticks=stages.count("return_stand"),
        hold_ticks=stages.count("hold_stand"),
    )


def minimum_voltage(events, health):
    # A check during delivery can see a new reading before the next tick is saved.
    values = [row[1] for row in health if row[1] is not None]
    for e in events:
        if e["event"] == "voltage_warning" and e["millivolts"] is not None:
            values.append(e["millivolts"] / 1000)
        elif e["event"] == "fault":
            # Older Rust traces recorded the triggering voltage only in the fault.
            match = re.search(r"voltage out of range on ID \d+: (\d+) mV", e["reason"])
            if match:
                values.append(int(match[1]) / 1000)
    return min(values, default=None)


def motion_warning(stopped, capture):
    """Classify the Pi's stop after release. Never treat it as a completed walk."""
    if not stopped or capture.get("arm_requested") is not True:
        return None
    bus_fault = capture.get("bus", {}).get("worker_fault")
    imu_fault = capture.get("imu_fault")
    reason = stopped["reason"]
    if "command watchdog" in reason:
        kind = "command_watchdog"
    elif (
        reason.startswith("sustained encoder loss")
        or "persistent write failure" in reason
    ):
        kind = "communication_loss"
    elif reason.startswith("overtemperature ID "):
        kind = "overtemperature"
    elif reason.startswith("unexpected torque on ID "):
        kind = "torque_loss"
    elif reason.startswith(("target or slew outside limits", "unsafe servo delta")) or (
        "outside electrical travel" in reason
    ):
        kind = "unsafe_movement"
    elif reason.startswith("worker fault:"):
        kind = "bus_worker"
    elif reason in {
        "session interrupted",
        "interrupted before submission",
        "servo workers stopped",
        "submission deadline expired or stopped",
    } and (bus_fault or imu_fault):
        # A worker can set the shared stop flag before the next snapshot.
        kind = "bus_worker" if bus_fault else "imu_worker"
        if "command watchdog" in (bus_fault or ""):
            kind = "command_watchdog"
    else:
        return None
    return dict(
        event="walk_warning",
        kind=kind,
        time_s=stopped.get("time_s"),
        reason=reason,
        bus_fault=bus_fault,
        imu_fault=imu_fault,
        motion_inhibited=True,
    )


def faults(events, capture, released):
    """The Pi stops the control loop before it attempts release."""
    stopped = next((e for e in events if e["event"] == "fault"), None)
    # Older launchers set arm_requested before checking the initial pose.
    # initial_units is latched before even a partial arming command is queued.
    bus = capture.get("bus", {})
    if (
        stopped
        and stopped["reason"].startswith("initial correction exceeds five units on ")
        and "initial_units" in bus
        and bus["initial_units"] is None
        and bus.get("boards") == [[], [], []]
        and not any(e["event"] == "tick" for e in events)
    ):
        capture = dict(capture, arm_requested=False)
    unarmed = capture.get("arm_requested") is False
    warning = motion_warning(stopped, capture)
    walk_warnings = [
        e
        for e in events
        if e["event"] == "walk_warning"
        and not (unarmed and e.get("kind") == "release_pending")
    ]
    if warning:
        walk_warnings.append(warning)
    errors = [stopped["reason"]] if stopped and not warning else []
    shutdown = [e["reason"] for e in events if e["event"] == "shutdown_fault"]
    warnings = []
    # Older capture files also contain a concatenation of both event messages.
    if capture["error"] and not stopped and not shutdown:
        errors.append(capture["error"])
    if unarmed:
        if not errors:
            errors.append("Stopped before arming. No walking targets were sent.")
    elif not released:
        # Preserve mixed faults, e.g. a failed worker and a missing confirmation.
        if len(shutdown) == 1 and re.fullmatch(
            r"TORQUE RELEASE UNVERIFIED on IDs \[[\d, ]+\](?:, TORQUE RELEASE UNVERIFIED on IDs \[[\d, ]+\])*",
            shutdown[0],
        ):
            warnings = [shutdown.pop()]
        elif not any("TORQUE RELEASE UNVERIFIED" in e for e in shutdown):
            warnings.append("Torque release unverified. Support WR2 and cut power.")
    return dict(
        errors=errors,
        arm_requested=capture.get("arm_requested"),
        startup_findings=capture.get("startup_findings", []),
        startup_worker_fault=(
            capture.get("bus", {}).get("worker_fault")
            if capture.get("arm_requested") is False
            else None
        ),
        motion_stop_reason=stopped["reason"] if stopped and not unarmed else None,
        motion_inhibited=bool(stopped and capture.get("arm_requested")),
        walk_warnings=walk_warnings,
        shutdown_errors=shutdown,
        shutdown_warnings=warnings,
        stop_time_s=stopped.get("time_s") if stopped else None,
    )


def recorded_preflight(traces, c, build):
    """Only older walking sessions include a separate read-only recording."""
    path = traces / "preflight.json"
    if not path.is_file():
        return None
    data = load(path)
    if isinstance(data, list):
        data = {"readings": data, "warnings": {}}
    groups = {
        role: [c.actuator_names.index(m.name) for m in build.boards[role]]
        for role in ROLES
    }
    result = check_samples(data["readings"], c, build, groups, False)
    result["pi_warnings"] = data["warnings"]
    return result


def assess(root):
    traces = root / "traces"
    bundle = PolicyBundle.load(root / "bundle")
    c = bundle.contract
    build = HardwareBuild.load(traces / "motors.yml", c)
    manifest = file_sha256(root / "bundle/manifest.json")
    require(
        manifest in REVIEWED_REFERENCES
        and manifest == file_sha256(traces / "bundle-manifest.json"),
        "Unreviewed or mismatched walking actor",
    )
    require(
        file_sha256(root / "sim.npz") == REVIEWED_REFERENCES[manifest],
        "Wrong simulation reference for this walking actor",
    )
    sim = np.load(root / "sim.npz")["trace"]
    events = [
        json.loads(line) for line in (traces / "walk.jsonl").read_text().splitlines()
    ]
    ticks = [e for e in events if e["event"] == "tick"]
    capture = load(traces / "capture.json")
    off = capture["bus"]["verified_off_s"]
    dispatch = dict(
        skipped=capture["bus"].get("skipped"),
        initial=capture["bus"].get("initial_units"),
    )
    released = (
        capture["release_verified"]
        and capture["verified_off"] == [True] * 19
        and len(off) == 19
        and all(t is not None for t in off)
    )
    report = dict(
        passed=False,
        execution_passed=False,
        release_verified=released,
        dropped_warnings=capture.get("dropped_warnings", 0),
        imu_read_misses=capture.get("imu_read_misses", 0),
        **faults(events, capture, released),
        delivery_warnings=delivery_warnings(events, capture["bus"]["boards"]),
        voltage_warnings=[e for e in events if e["event"] == "voltage_warning"],
        progress=progress(events, ticks),
        ticks=len(ticks),
        actor_manifest=manifest,
        sim_reference="Nominal MJX, normal tempo, 20 ms command delay and 20 ms encoder lag",
    )
    if report["stop_time_s"] is not None and report["progress"]["walk_ticks"]:
        start = next(t["time_s"] for t in ticks if t["state"] == "walk")
        report["stop_from_walk_ms"] = 1000 * (report["stop_time_s"] - start)
    rows = timeline(ticks, sim)
    write_csv(root / "timeline.csv", rows)
    report["orientation"] = orientation(rows)
    if "standing" in report["orientation"]:
        standing = report["orientation"]["standing"]
        static_gap = standing["mean_pitch_deg"] - float(sim[0, 0])
        standing["real_minus_sim_start_deg"] = static_gap
        for stage in ("first_400ms", "walking"):
            if stage in report["orientation"]:
                part = report["orientation"][stage]
                part["change_from_stand_gap_deg"] = (
                    part["mean_real_minus_sim_deg"] - static_gap
                )
    if ticks:
        health = [
            f
            for t in ticks
            for b in t["hardware"]["buses"].values()
            for f in b["health"]
        ]
        report.update(
            last_stage=ticks[-1]["state"],
            minimum_voltage_v=minimum_voltage(events, health),
            max_temperature_c=max(f[0] for f in health),
            tick_period_ms=timing_ms(np.diff([t["time_s"] for t in ticks])),
            max_imu_age_ms=max(r["imu_age_ms"] for r in rows),
        )
    samples = capture["imu"]
    write_csv(root / "imu.csv", list(imu_timeline(samples, off if released else None)))
    if released and samples:
        report["off_confirmation_window_s"] = [min(off), max(off)]
        report["post_release_samples"] = sum(
            a["quaternion_s"] > max(off) for a in samples
        )
        report["imu_gap_ms"] = timing_ms(np.diff([a["quaternion_s"] for a in samples]))
    if (
        report["motion_inhibited"]
        or report["errors"]
        or report["shutdown_errors"]
        or not released
    ):
        # A partially delivered last tick is common when one worker drops out.
        # Use only the commands with a completion record on every bus.
        try:
            partial_delivery(
                report, ticks, capture["bus"]["boards"], build, c, root, **dispatch
            )
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            report["errors"].append(f"Partial delivery analysis failed ({exc})")
        return report
    if not report["progress"]["complete"]:
        report["errors"].append(
            f"Incomplete walking sequence or shutdown ({len(ticks)}/{len(STAGES)} ticks)"
        )
        return report
    header = events[0]
    require(
        header["physical"]
        and header["supported_walk"]
        and header["tempo_divisor"] == 1
        and header["action_delay_steps"] == 0
        and header["contract"] == c.layout_id
        and capture["actor_manifest"] == manifest,
        "Wrong trial or offline preview",
    )
    require(
        (traces / "replay.txt").read_text().strip()
        == f"Replay matched 240 policy steps across {len(STAGES)} ticks",
        "Missing Rust replay",
    )
    require(
        [t["state"] for t in ticks] == STAGES
        and all(t["index"] == i for i, t in enumerate(ticks)),
        "Unexpected phase order",
    )
    report["preflight"] = recorded_preflight(traces, c, build)
    measured_zero = header.get("zero_start_units") is not None
    if measured_zero:
        verify_zero_ramp(header, ticks, dispatch["initial"], build, c)
    report["max_action_replay_error"] = verify_commands(
        ticks, bundle, build, measured_zero=measured_zero
    )
    if not measured_zero and dispatch["skipped"] is not None:
        for motors in build.boards.values():
            for m in motors:
                j = c.actuator_names.index(m.name)
                require(
                    dispatch["initial"][j]
                    == m.safe_units(
                        header["initial_target"][j],
                        c.command_resolution_rad,
                        c.lower_rad[j],
                        c.upper_rad[j],
                    ),
                    f"Wrong arming position for {m.name}",
                )
    report["delivery"], encoders = deliveries(
        ticks, capture["bus"]["boards"], build, c, **dispatch
    )
    write_csv(root / "encoders.csv", encoders)
    require(
        samples
        and samples[0]["quaternion_s"] <= ticks[0]["observation_time_s"] + 0.05
        and samples[-1]["quaternion_s"] >= max(off) + 0.9
        and np.all(np.diff([s["sample_count"] for s in samples]) == 1)
        and report["imu_gap_ms"]["max"] <= 50
        and min(off) >= ticks[-1]["time_s"],
        "Incomplete IMU trace",
    )
    report["execution_passed"] = True
    for t in ticks:
        t["buses"] = t["hardware"]["buses"]
        _, x, y, _ = t["torso_quat_wxyz"]
        t["tilt_rad"] = float(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    report["ticks"] = ticks
    report["joints"] = {
        name: {"home": v}
        for name, v in zip(
            c.actuator_names[:19], ticks[-1]["target_units"], strict=True
        )
    }
    report["stability"] = qualify_walk.assess_stability(
        report, build, gyro_limit_rad_s=qualify_walk.WALK_EXIT_RATE_RAD_S
    )
    report["ticks"] = len(ticks)
    report["passed"] = report["stability"]["passed"]
    return report


def assess_reads(root):
    """Use the same timing checks as the Python trial on a stationary Rust run."""
    from wr2.tools.qualify_runtime import summarize

    traces = root / "traces"
    bundle = PolicyBundle.load(root / "bundle")
    require(
        file_sha256(root / "bundle/manifest.json")
        == file_sha256(traces / "bundle-manifest.json"),
        "Diagnostic bundle differs from the one on the Pi",
    )
    build = HardwareBuild.load(traces / "motors.yml", bundle.contract)
    return summarize(
        traces / "ticks.jsonl", build, bundle.contract, walk=True,
        walk_policy=qualify_walk.load_policy(bundle, tempo="normal"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--review", action="store_true")
    mode.add_argument("--read-only", action="store_true")
    args = parser.parse_args()
    try:
        result = assess_reads(args.root) if args.read_only else assess(args.root)
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        result = dict(passed=False, execution_passed=False, errors=[str(exc)])
    try:
        if usb := usb_report(args.root):
            result["usb"] = usb
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        result["usb"] = {"diagnostics": [f"USB evidence incomplete ({exc})"]}
    save(args.root / "summary.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.review:
        review = qualify_walk.physical_review(result, 0 if result["passed"] else 1)
        save(args.root / "walk_review.json", review)
        print(f"Supported walk {review['verdict'].upper()}. Results in {args.root}")
        return int(review["verdict"] != "passed")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
