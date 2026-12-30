"""Check the all-servo Rust fixture report independently on the Mac."""

import json
from pathlib import Path
import sys

import numpy as np

from wr2.policies.bundle import PolicyBundle
from wr2.sim.real_world import HardwareBuild
from wr2.tools.compare_runtime import timing_ms
from wr2.tools.qualify_delivery import HOLD, TOLERANCE, TRAVEL
from wr2.tools.qualify_runtime import DEFAULT_BUNDLE, STEPS
from wr2.tools.servo_setup import STABLE_READINGS, VERIFY_RETRIES

ROLES = ("left_leg", "right_leg", "upper_body")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_samples(rows, c, build, groups, armed):
    warnings = {}

    def check(ok, reason):
        if armed:
            require(ok, reason)
        elif not ok:
            warnings[reason] = warnings.get(reason, 0) + 1

    if not armed:
        # Unexpected writes violate the read-only protocol. Sensor and timing
        # findings do not decide whether the later powered stroke passed.
        for row in rows:
            if row is not None:
                require(
                    all(f["writes"] == 0 for f in row["servos"]),
                    "Motor write before arming",
                )
        rows = [r for r in rows if r is not None and len(r["servos"]) == 19]
        check(len(rows) == STEPS, f"Recorded {len(rows)}/{STEPS} read-only samples")
        if not rows:
            return dict(ticks=0, warnings=warnings)
    t = np.array([r["tick_s"] for r in rows])
    obs = np.array([r["observation_s"] for r in rows])
    end = np.array([r["policy_end_s"] for r in rows])
    times = build.config["timing"]
    deadline = c.control_period_s + times["max_cycle_overrun_s"]
    check(
        len(rows) >= 2 and np.all((np.diff(t) > 0) & (np.diff(t) <= deadline)),
        "Control cadence",
    )
    check(np.all((t <= obs) & (obs <= end) & (end <= t + deadline)), "Policy timing")
    check(all(0 <= r["tilt_rad"] < times["max_tilt_rad"] for r in rows), "Tilt limit")
    imu = [r["imu"] for r in rows]
    ages = []
    for field in ("quaternion_s", "gyro_s"):
        stamps = np.array([s[field] for s in imu])
        age = obs - stamps
        check(
            np.all(np.diff(stamps) > 0)
            and np.all((age >= 0) & (age <= min(0.05, times["max_imu_age_s"]))),
            "IMU freshness",
        )
        ages.extend(age)
    count = np.array([s["sample_count"] for s in imu])
    dt = imu[-1]["quaternion_s"] - imu[0]["quaternion_s"]
    hz = (count[-1] - count[0]) / dt if dt > 0 else None
    check(
        hz is not None
        and 160 <= hz <= 240
        and np.all(np.diff(count) > 0)
        and all(0 < s["max_sample_gap_s"] <= 0.05 for s in imu),
        "IMU rate or gap",
    )
    limits = np.zeros(19)
    for role, indices in groups.items():
        limits[indices] = times["max_position_age_s"][role]
    # The board workers return cached samples until their next health poll.
    voltages = []
    seen = set()
    unavailable = set()
    outside_nominal = outside_eeprom = 0
    for row in rows:
        if armed:
            require(len(row["servos"]) == 19, "Missing servo")
        for i, f in enumerate(row["servos"]):
            now = row["observation_s"]
            name = c.actuator_names[i]
            check(
                f["position"] is not None
                and 0 <= now - f["position_s"] <= limits[i]
                and 0 <= f["position"] <= 1000,
                f"Missing or stale encoder for {name}",
            )
            check(
                len(f["health_s"]) == 3
                and all(
                    0 <= now - f["health_s"][k] <= times["max_health_age_s"]
                    for k in (0, 2)
                ),
                f"Stale servo health for {name}",
            )
            temp, mv, torque = f["health"]
            check(
                temp is not None
                and temp < c.temperature_shutdown_c
                and torque == int(armed),
                f"Unsafe servo feedback for {name} (temperature {temp}, torque {torque})",
            )
            stamp = f["health_s"][1]
            if (
                mv is None
                or stamp is None
                or not 0 <= now - stamp <= times["max_health_age_s"]
            ):
                unavailable.add(c.actuator_names[i])
            if mv is not None and (i, stamp) not in seen:
                seen.add((i, stamp))
                voltages.append(mv / 1000)
                if not c.voltage_range_v[0] <= mv / 1000 <= c.voltage_range_v[1]:
                    outside_nominal += 1
                bounds = f.get("voltage_limits_mv")
                if bounds and not bounds[0] <= mv <= bounds[1]:
                    outside_eeprom += 1
    return dict(
        voltage=dict(
            minimum_v=min(voltages, default=None),
            maximum_v=max(voltages, default=None),
            outside_nominal_samples=outside_nominal,
            outside_eeprom_samples=outside_eeprom,
            stale_or_missing_joints=sorted(unavailable),
        ),
        ticks=len(rows),
        warnings=warnings,
        imu_hz=float(hz) if hz is not None else None,
        max_imu_age_ms=1000 * max(ages),
        tick_interval_ms=timing_ms(np.diff(t)) if np.all(np.diff(t) >= 0) else None,
        read_policy_ms=timing_ms(end - t) if np.all(end >= t) else None,
    )


def assess(data, c, build):
    require(
        data["arm_attempted"]
        and data["release_verified"]
        and data["verified_off"] == [True] * 19,
        "Torque release unverified. Support WR2 and cut power.",
    )
    require(
        data["passed"]
        and data["all_torque_enabled"]
        and not data["error"]
        and not data["shutdown_error"],
        "Pi reported a failed trial",
    )
    names = c.actuator_names[:19]
    groups = {role: [names.index(m.name) for m in build.boards[role]] for role in ROLES}
    rows = data["ticks"]
    preflight = check_samples(data["preflight"], c, build, groups, False)
    preflight["pi_warnings"] = data.get("preflight_warnings", {})
    powered = check_samples(rows, c, build, groups, True)
    preview, plan = data["preview"], data["plan"]
    for role in ROLES:
        for i, m in zip(groups[role], build.boards[role]):
            lo, hi = m.unit_limits(
                c.command_resolution_rad, c.lower_rad[i], c.upper_rad[i]
            )
            label = f"{names[i]} (ID {m.servo_id})"
            before, after = preview["measured"][i], plan["measured"][i]
            require(
                abs(before - after) <= TOLERANCE,
                f"{label} changed from {before} to {after} units during the fixture preview (limit {TOLERANCE})",
            )
            # Recalculate the reviewed direction only once, from the preview.
            origin = int(np.clip(before, lo, hi))
            stroke = TRAVEL if hi - origin >= origin - lo else -TRAVEL
            for stage, p in (("preview", preview), ("confirmation", plan)):
                base = int(np.clip(p["measured"][i], lo, hi))
                require(
                    p["start"][i] == base
                    and abs(p["measured"][i] - base) <= TOLERANCE
                    and p["out"][i] == base + stroke
                    and lo <= p["out"][i] <= hi,
                    f"{label} invalid {stage} hold {p['start'][i]}, target {p['out'][i]}, "
                    f"expected {base} to {base + stroke} within {lo}–{hi}",
                )
    start, out = (np.array(data["plan"][k]) for k in ("start", "out"))
    previous = start
    index = 0
    writes = np.ones(19, dtype=int)  # Initial hold before individual torque enables.
    moving = []
    windows = []
    settled = []

    def batch(target, retry):
        nonlocal index, previous, writes
        require(index < len(rows), "Missing delivery batch")
        row = rows[index]
        require(
            np.array_equal(row["target"], target)
            and np.array_equal(row["retry"], retry),
            f"Wrong command at {index}",
        )
        require(
            np.array_equal([s["writes"] for s in row["servos"]], writes),
            f"Write count mismatch at {index}",
        )
        require(
            np.all(
                np.abs(np.array([s["position"] for s in row["servos"]]) - start)
                <= TRAVEL + TOLERANCE
            ),
            "Movement outside fixture envelope",
        )
        changed = (target != previous) | retry
        require(len(row["delivery"]) == 3, "Incomplete board record")
        for role, d in zip(ROLES, row["delivery"]):
            require(
                d["sequence"] == index and d["writes"] == changed[groups[role]].sum(),
                f"Batch mismatch on {role}",
            )
            require(
                row["policy_end_s"] <= d["submit_s"] <= d["start_s"] <= d["finish_s"]
                and d["finish_s"] - d["submit_s"] <= c.control_period_s,
                f"Late or invalid batch on {role}",
            )
        writes += changed
        previous = target
        index += 1

    for stage, goal in enumerate((start, out, start)):
        if stage:
            direction = np.sign(goal - previous)
            windows.append(rows[index : index + TRAVEL])
            for _ in range(TRAVEL):
                moving.append(rows[index])
                batch(previous + direction, np.zeros(19, dtype=bool))
        retry = np.zeros(19, dtype=bool)
        for attempt in range(VERIFY_RETRIES + 1):
            window = rows[index : index + HOLD]
            for j in range(HOLD):
                batch(goal, retry if j == 0 else np.zeros(19, dtype=bool))
            pose = np.zeros(19, dtype=int)
            for b, indices in enumerate(groups.values()):
                after = window[0]["delivery"][b]["finish_s"]
                for i in indices:
                    samples = {
                        r["servos"][i]["position_s"]: r["servos"][i]["position"]
                        for r in window
                        if r["servos"][i]["position_s"] > after
                    }
                    values = list(samples.values())[-STABLE_READINGS:]
                    require(
                        len(values) == STABLE_READINGS,
                        f"Missing fresh replies from {names[i]}",
                    )
                    pose[i] = np.median(values)
                    retry[i] = max(abs(v - goal[i]) for v in values) > TOLERANCE
            if stage:
                retry |= direction * (pose - settled[-1]) < TRAVEL - TOLERANCE
            if not retry.any():
                require(
                    np.array_equal(data["settled"][stage], pose),
                    "Incorrect settled position",
                )
                settled.append(pose)
                break
            require(attempt < VERIFY_RETRIES, "Insufficient mechanical travel")
    require(index == len(rows) and len(settled) == 3, "Unexpected end of stroke")
    legs = groups["left_leg"] + groups["right_leg"]
    # Never count hold ticks or the gap between the out and return movements.
    gaps = []
    for window in windows:
        stamps = np.array(
            [[r["servos"][i]["position_s"] for i in legs] for r in window]
        )
        delta = np.diff(stamps, axis=0)
        require(np.all(delta >= 0), "Encoder clock moved backwards")
        gaps.extend(delta[(delta > 0) & (stamps[:-1] >= window[0]["tick_s"])])
    require(gaps, "No new encoder samples during stroke")
    batches = [d for t in moving for d in t["delivery"][:2]]
    travel = np.sign(out - start)
    return dict(
        passed=True,
        release_verified=True,
        preflight=preflight,
        confirmation_warnings=data.get("confirmation_warnings", []),
        powered=powered,
        moving_ticks=len(moving),
        leg_batches=len(batches),
        retry_writes=int(sum(sum(t["retry"]) for t in rows)),
        leg_interval_ms=timing_ms(gaps),
        leg_queue_ms=timing_ms([d["start_s"] - d["submit_s"] for d in batches]),
        leg_delivery_ms=timing_ms([d["finish_s"] - d["submit_s"] for d in batches]),
        both_legs_from_tick_ms=timing_ms(
            [
                max(d["finish_s"] for d in r["delivery"][:2]) - r["tick_s"]
                for r in moving
            ]
        ),
        worst_board_delivery_ms=1000
        * max(d["finish_s"] - d["submit_s"] for r in moving for d in r["delivery"]),
        travel_units=dict(
            zip(
                names,
                np.stack(
                    [
                        travel * (settled[1] - settled[0]),
                        travel * (settled[1] - settled[2]),
                    ],
                    axis=1,
                ).tolist(),
            )
        ),
    )


def main(root, bundle=DEFAULT_BUNDLE):
    data = json.loads((root / "delivery.json").read_text())
    if not data["passed"]:
        if not data["arm_attempted"]:
            print(
                "Stopped before arming. No delivery stroke was sent. Release check not applicable."
            )
        else:
            print(
                f"Stopped after arming was attempted. Verified release {data['release_verified']}."
            )
        raise SystemExit(data["error"] or data["shutdown_error"] or "Incomplete trial")
    contract = PolicyBundle.load(bundle).contract
    build = HardwareBuild.load(root / "motors.yml", contract)
    result = assess(data, contract, build)
    (root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))
    print("All 19 delivery strokes verified. General qualification unchanged.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
