"""Test WR2 mass-placement hypotheses against one second of measured walking.

Offline native MuJoCo only. The inputs are a Rust supported walk and its frozen
bundle. Each physical model gets both closed-loop ONNX control and the exact
recorded encoder targets at the timestamps of completed host writes.
"""

import argparse
from collections import deque
import copy
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from wr2.policies.bundle import OnnxPolicy, PolicyBundle
from wr2.policies.walk import WalkPolicy, torso_euler
from wr2.sim.interface import RobotObservation
from wr2.sim.real_world import HardwareBuild
from wr2.sim.robot import RobotDescription
from wr2.tools.compare_walk_transition import Simulation, scene, servo_torque


def add_payload(model, kg, xyz):
    """Combine a torso and a point mass in the torso frame via parallel axes."""
    if not np.isfinite(kg) or kg <= 0:
        raise ValueError("Expected positive unmodelled mass")
    i = model.body("torso").id
    old_mass = model.body_mass[i]
    old_center = model.body_ipos[i].copy()
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, model.body_iquat[i])
    rotation = rotation.reshape(3, 3)
    tensor = rotation @ np.diag(model.body_inertia[i]) @ rotation.T
    delta = old_center - xyz
    tensor += (old_mass * kg / (old_mass + kg)) * (
        np.eye(3) * (delta @ delta) - np.outer(delta, delta)
    )
    moments, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    model.body_mass[i] = old_mass + kg
    model.body_ipos[i] = old_center - delta * kg / (old_mass + kg)
    model.body_inertia[i] = moments
    mj.mju_mat2Quat(model.body_iquat[i], axes.flatten())


def read_walk(root, contract):
    path = root / "traces"
    capture = json.loads((path / "capture.json").read_text())
    ticks = [
        row
        for row in map(json.loads, (path / "walk.jsonl").read_text().splitlines())
        if row.get("event") == "tick"
    ]
    walking = [t for t in ticks if t["state"] == "walk"]
    if (
        len(walking) < 50
        or walking[49]["time_s"] - walking[0]["time_s"] > 1
        or any(t["command"] != walking[0]["command"] for t in walking[:50])
    ):
        raise ValueError("Expected one second of constant walking command")
    start = walking[0]["time_s"]
    imu = np.array(
        [
            (s["quaternion_s"] - start, *np.degrees(torso_euler(s["quaternion"]))[:2])
            for s in capture["imu"]
        ]
    )
    if (
        len(imu) < 2
        or imu[0, 0] > -1
        or imu[-1, 0] < 1
        or not np.all(np.diff(imu[:, 0]) > 0)
    ):
        raise ValueError("Incomplete IMU coverage")
    build = HardwareBuild.load(path / "motors.yml", contract)
    motors = {m.name: m for group in build.boards.values() for m in group}
    writes, encoders = [], []
    for board in capture["bus"]["boards"]:
        for batch, times in board:
            for j, stamp in enumerate(times):
                if stamp is not None and start <= stamp <= start + 1:
                    m = motors[contract.actuator_names[j]]
                    q = m.radians(
                        batch["sent_units"][j], contract.command_resolution_rad
                    )
                    writes.append((stamp - start, j, q))
    for role in ("left_leg", "right_leg"):
        for local, motor in enumerate(build.boards[role]):
            replies = {}
            for tick in walking:
                board = tick["hardware"]["buses"][role]
                t = board["position_time_s"][local] - start
                if 0 <= t <= 1:
                    replies[t] = motor.radians(
                        board["position_units"][local], contract.command_resolution_rad
                    )
            if not replies:
                raise ValueError(f"No encoder replies for {motor.name}")
            encoders.append(
                (
                    contract.actuator_names.index(motor.name),
                    np.array(sorted(replies.items())),
                )
            )
    if not writes:
        raise ValueError("No completed walking writes")
    return imu, sorted(writes), encoders, np.array(walking[0]["command"])


def simulate(
    sim, policy, command, writes, slope, extra_ms=0, encoder_ticks=1, push=None
):
    """Compare the controller with fixed recorded targets, without external support."""
    md = sim.m
    data = copy.copy(sim.initial)
    dt = md.opt.timestep
    target = sim.home.copy()
    previous = target
    policy.reset()
    requests = deque(writes or [])
    history = deque([(data.qpos[sim.q], data.qvel[sim.v])] * encoder_ticks)
    level = np.array([np.cos(slope / 2), 0.0, np.sin(slope / 2), 0.0])
    frames = []
    cutoff = False
    duration = 1.0 if push is None else 4.8
    for i in range(round(duration / dt) + 1):
        t = i * dt
        quat = np.empty(4)
        mj.mju_mulQuat(quat, level, data.qpos[3:7])
        roll, pitch, _ = np.degrees(torso_euler(quat))
        frames.append([t, pitch, roll, *data.qpos[sim.q]])
        if push is not None:
            if data.qpos[2] < 0.17309668 or 2 * (
                quat[1] ** 2 + quat[2] ** 2
            ) > 1 - np.cos(0.5):
                cutoff = True
                break
            tick, force = push
            data.xfrc_applied[sim.torso, 0] = (
                -force if tick <= i // sim.substeps < tick + 4 else 0.0
            )
        if i == round(duration / dt):
            break
        if writes is None:
            if i % sim.substeps == 0:
                history.append((data.qpos[sim.q], data.qvel[sim.v]))
                obs = RobotObservation(
                    data.time, *history.popleft(), quat, data.qvel[3:6].copy()
                )
                # One control tick of command delay. IMU is current.
                target, previous = previous, policy.step(obs, command)[0]
        else:
            while requests and requests[0][0] + extra_ms / 1000 <= t + 1e-10:
                _, j, angle = requests.popleft()
                target[j] = angle
        data.ctrl[:] = servo_torque(
            sim.params, target - data.qpos[sim.q], data.qvel[sim.v]
        )
        mj.mj_step(md, data)
    trace = np.array(frames)
    if not np.all(np.isfinite(trace)):
        raise ValueError("Nonfinite state")
    return trace, cutoff


def metrics(trace, imu, encoders):
    time, pitch, roll = trace[:, :3].T
    true_pitch = np.interp(time, imu[:, 0], imu[:, 2])
    true_roll = np.interp(time, imu[:, 0], imu[:, 1])
    gap = pitch - true_pitch
    # Equal joint weighting, using each unique measured reply at its own time.
    per_joint = [
        np.mean((np.interp(points[:, 0], time, trace[:, 3 + j]) - points[:, 1]) ** 2)
        for j, points in encoders
    ]
    cross = np.flatnonzero(pitch < 0)
    return dict(
        standing_deg=pitch[0],
        min_deg=pitch.min(),
        cross_s=time[cross[0]] if len(cross) else None,
        at_0p54_deg=np.interp(0.54, time, pitch),
        at_0p68_deg=np.interp(0.68, time, pitch),
        end_deg=pitch[-1],
        pitch_rmse_deg=np.sqrt(np.mean(gap**2)),
        relative_pitch_rmse_deg=np.sqrt(np.mean((gap - gap[0]) ** 2)),
        roll_rmse_deg=np.sqrt(np.mean((roll - true_roll) ** 2)),
        joint_rmse_deg=np.degrees(np.sqrt(np.mean(per_joint))),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cases():
    yield "cad", None
    yield "distributed", None
    # Same total mass, height and central inertia as x0_z45. Change only
    # the combined torso inertial center to match the rear payload cases.
    for x in (-47, -60):
        yield f"fixed_inertia_x{x}", np.array([x, 0, 45]) / 1000
    for x in (30, 0, -12, -30, -47, -60, -80, -100, -120, -150, -180):
        for z in (0, 45, 100):
            yield f"x{x}_z{z}", np.array([x, 0, z]) / 1000


def evaluate(run, out, mass_kg, push_test):
    out.mkdir(exist_ok=True, parents=True)
    bundle = PolicyBundle.load(run / "bundle")
    c = bundle.contract
    cfg = json.loads((bundle.root / "run_config.json").read_text())
    robot = RobotDescription.load(include_local_calibration=False)
    base = scene(robot.directory / "scene_mjx.xml", "ground", cfg["physics"])
    extra = mass_kg - base.body_mass.sum()
    if not np.isfinite(extra) or extra <= 0:
        raise ValueError(
            "Measured mass must exceed the CAD mass for this payload study"
        )
    policy = WalkPolicy(c, OnnxPolicy(bundle), action_delay_steps=0)
    imu, writes, encoders, command = read_walk(run, c)
    rows, pushes, curves = [], [], {}
    # Quantify what independent link-mass randomization covers, at fixed pose.
    dr = cfg["training_config"]["domain_randomization"]
    samples = (
        np.random.default_rng(3).uniform(
            *dr["body_mass_scale"], size=(100000, base.nbody)
        )
        * base.body_mass
    )
    totals = samples.sum(axis=1)
    audit = dict(
        run=run.name,
        mujoco=mj.__version__,
        measured_kg=mass_kg,
        model_kg=base.body_mass.sum(),
        delta_kg=extra,
        link_mass_p05_p50_p95_kg=np.percentile(totals, [5, 50, 95]).tolist(),
        samples_at_or_above_measured=int((totals >= mass_kg).sum()),
        hardware_stand_deg=imu[(imu[:, 0] >= -1) & (imu[:, 0] < 0), 2].mean(),
    )
    walk_imu = imu[(imu[:, 0] >= 0) & (imu[:, 0] <= 1)]
    negative = walk_imu[walk_imu[:, 2] < 0, 0]
    audit.update(
        hardware_cross_s=negative[0] if len(negative) else None,
        hardware_min_deg=walk_imu[:, 2].min(),
        hardware_min_s=walk_imu[walk_imu[:, 2].argmin(), 0],
    )
    for name, xyz in cases():
        for slope_deg in (0.0, 0.8):
            md = copy.copy(base)
            if name == "distributed":
                scale = mass_kg / base.body_mass.sum()
                md.body_mass[:] *= scale
                md.body_inertia[:] *= scale
            elif name.startswith("fixed_inertia"):
                add_payload(md, extra, np.array([0.0, 0.0, xyz[2]]))
                torso = md.body("torso").id
                md.body_ipos[torso, 0] += xyz[0] * extra / md.body_mass[torso]
            elif xyz is not None:
                add_payload(md, extra, xyz)
            if name != "cad":
                np.testing.assert_allclose(md.body_mass.sum(), mass_kg)
            slope = np.radians(slope_deg)
            md.opt.gravity[:] = 9.81 * np.array([np.sin(slope), 0.0, -np.cos(slope)])
            mj.mj_setConst(md, mj.MjData(md))
            sim = Simulation(md, "ground", c, cfg)
            if name == "cad" and slope_deg == 0:
                shifts = (
                    samples @ sim.initial.xipos[:, 0] / totals
                    - sim.initial.subtree_com[sim.torso, 0]
                )
                audit["link_com_p05_p50_p95_mm"] = np.percentile(
                    shifts * 1000, [5, 50, 95]
                ).tolist()
            feet = [md.site(f"{side}_foot_center").id for side in ("left", "right")]
            offset = sim.initial.subtree_com[sim.torso] - sim.initial.site_xpos[
                feet
            ].mean(axis=0)
            for mode, commands, delay in [
                ("policy", None, 0),
                ("logged", writes, 0),
                ("logged", writes, 20),
                ("logged", writes, 40),
                ("logged", writes, 60),
            ]:
                trace, _ = simulate(sim, policy, command, commands, slope, delay)
                key = f"{name}_{slope_deg}_{mode}_{delay}"
                curves[key] = trace
                rows.append(
                    dict(
                        layout=name,
                        total_kg=md.body_mass.sum(),
                        slope_deg=slope_deg,
                        torso_local_x_mm=1000 * md.body_ipos[sim.torso, 0],
                        com_from_feet_mm=offset[0] * 1000,
                        mode=mode,
                        extra_ms=delay,
                        **metrics(trace, imu, encoders),
                    )
                )
            if (
                push_test
                and slope_deg == 0
                and name
                in (
                    "cad",
                    "distributed",
                    "x0_z45",
                    "x-47_z45",
                    "x-60_z45",
                    "fixed_inertia_x-47",
                    "fixed_inertia_x-60",
                )
            ):
                for step in range(15, 45):
                    for force in (0, 5, 6.5):
                        if not force and step != 15:
                            continue
                        trace, cutoff = simulate(
                            sim, policy, command, None, slope, push=(step, force)
                        )
                        pushes.append(
                            dict(
                                layout=name,
                                start_s=step * c.control_period_s if force else None,
                                cutoff=cutoff,
                                force_N=force,
                                min_deg=trace[:, 1].min(),
                                end_s=trace[-1, 0],
                            )
                        )
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    write_csv(out / "mass_sweep.csv", rows)
    if pushes:
        write_csv(out / "push_sensitivity.csv", pushes)
    np.savez_compressed(out / "traces.npz", hardware=imu, **curves)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mass-kg", type=float, required=True)
    parser.add_argument("--push-test", action="store_true")
    args = parser.parse_args()
    results = evaluate(args.run, args.out, args.mass_kg, args.push_test)
    print(f"{len(results)} one-second cases saved to {args.out}")
