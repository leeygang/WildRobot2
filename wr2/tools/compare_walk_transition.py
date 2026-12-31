"""Simulate a logged WR2 transition and closed-loop ONNX handovers offline.

No hardware is opened. The model estimates joint torques, not electrical current.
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
from wr2.sim.robot import RobotDescription
from wr2.sim.standing_pose import grounded_qpos


def ramp(tick, steps):
    """Cubic ease-in/out, as in the runtime's return to standing."""
    u = min((tick + 1) / steps, 1.0)
    return u * u * (3 - 2 * u)


def servo_torque(params, error, velocity):
    """Nominal WR2 training envelope from WalkingEnv._controller_torque."""
    # The reviewed model has the same active/passive gain and linear speed taper.
    if (
        params["passive_active_ratio"],
        params["peak_torque_speed_rad_s"],
        params["torque_at_max_speed_nm"],
    ) != (1, 0, 0):
        raise ValueError("Unsupported actuator envelope")
    raw = params["kp_sim"] * error - params["kv_sim"] * velocity
    vmax = params["vendor_no_load_speed_rad_s"]
    drive = params["torque_limit_nm"] * np.maximum(0, 1 - np.abs(velocity) / vmax)
    brake = params["brake_torque_limit_nm"]
    bounded = np.where(
        velocity > 0, np.clip(raw, -brake, drive), np.clip(raw, -drive, brake)
    )
    return np.where(
        (np.abs(velocity) > vmax) & (velocity * error > 0),
        -brake * np.sign(velocity),
        bounded,
    )


def scene(xml, support, physics):
    """Constrain the torso directly, with no overhead cable."""
    spec = mj.MjSpec.from_file(str(xml))
    if support != "ground":
        for key in list(spec.keys):
            spec.delete(key)
        spec.delete(spec.joint("torso_freejoint"))
        torso = spec.body("torso")
        torso.pos[2] = 0.60  # clearance only
        if support != "fixed":
            fraction = {"lower": 0, "middle": 0.5, "shoulders": 1}[support]
            shoulder = np.mean(
                [
                    spec.joint(f"{side}_shoulder_pitch").parent.pos
                    for side in ("left", "right")
                ],
                axis=0,
            )
            torso.add_joint(
                type=mj.mjtJoint.mjJNT_BALL,
                pos=fraction * shoulder,
                damping=0.0,
                frictionloss=0.0,
                armature=0.0,
                limited=False,
            )
    model = spec.compile()
    model.opt.iterations = physics["solver_iterations"]
    model.opt.ls_iterations = physics["line_search_iterations"]
    return model


def recorded_start(run, policy):
    """Confirm the first five requested targets against the robot observations."""
    prefix = []
    with (run / "traces/walk.jsonl").open() as src:
        last = None
        for line in src:
            tick = json.loads(line)
            if tick["event"] != "tick":
                continue
            if tick["state"] != "walk":
                last = tick
                continue
            if not prefix:
                if last is None or last["state"] != "stand":
                    raise ValueError("No stand-to-walk boundary")
                np.testing.assert_allclose(
                    policy.previous_target, last["target_rad"], atol=1e-6
                )
                command = np.asarray(tick["command"], np.float32)
            if tick["index"] != last["index"] + 1:
                raise ValueError("Expected consecutive walking ticks")
            obs = RobotObservation(
                tick["time_s"],
                *[
                    np.asarray(tick[k], np.float32)
                    for k in (
                        "joint_position_rad",
                        "joint_velocity_rad_s",
                        "torso_quat_wxyz",
                        "gyro_rad_s",
                    )
                ],
            )
            target, info = policy.step(obs, tick["command"])
            np.testing.assert_allclose(
                info["actor_input"], tick["actor_input"], atol=1e-5
            )
            np.testing.assert_allclose(target, tick["target_rad"], atol=1e-6)
            prefix.append(target)
            last = tick
            if len(prefix) == 5:
                return prefix, command
    raise ValueError("Expected at least five walking commands")


class Simulation:
    def __init__(self, model, support, contract, config):
        self.m, self.c = model, contract
        self.params = config["actuator_model"]
        self.substeps = config["physics"]["control_substeps"]
        if not np.isclose(
            self.substeps * model.opt.timestep, contract.control_period_s
        ):
            raise ValueError("Unexpected control period")
        if [model.actuator(i).name for i in range(model.nu)] != list(
            contract.actuator_names
        ):
            raise ValueError("Actuator order mismatch")
        joints = model.actuator_trnid[:, 0]
        self.q, self.v = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.torso = model.body("torso").id
        self.right = np.array(contract.active_indices[6:])
        self.feet = [
            model.geom(f"{side}_foot_collision").id for side in ("left", "right")
        ]
        self.floor = model.geom("floor").id
        self.support = support
        self.home = np.array(contract.observation_home_rad)
        d = mj.MjData(model)
        if support == "ground":
            d.qpos[:] = grounded_qpos(
                model, model.key("walk_home").id, contract.actuator_names, self.home
            )
        else:
            d.qpos[self.q] = self.home
        mj.mj_forward(model, d)
        # Settle the hanging models from rest without exciting an arbitrary
        # startup swing. Remove the extra damping before the measured hold.
        if support not in ("fixed", "ground"):
            model.dof_damping[:3] = 0.5
            for _ in range(300):
                self.advance(d, self.home)
            model.dof_damping[:3] = 0
        for _ in range(150):
            self.advance(d, self.home)
        self.initial = d

    def advance(self, d, target):
        peak, joint_peak, gap, touch = 0.0, 0.0, 1.0, None
        start = d.time
        for _ in range(self.substeps):
            d.ctrl[:] = servo_torque(
                self.params, target - d.qpos[self.q], d.qvel[self.v]
            )
            peak = max(peak, np.abs(d.ctrl[self.right]).sum())
            joint_peak = max(joint_peak, np.abs(d.ctrl).max())
            mj.mj_step(self.m, d)
            # mj_step leaves geometry at the start of the integration substep.
            gap = min(gap, mj.mj_geomDistance(self.m, d, *self.feet, 1.0, None))
            for contact in d.contact:
                if self.floor in contact.geom and self.support != "ground":
                    raise ValueError("Unexpected floor contact in suspended simulation")
                if touch is None and set(contact.geom) == set(self.feet):
                    touch = round(d.time - self.m.opt.timestep - start, 6)
        mj.mj_forward(self.m, d)
        return float(peak), float(joint_peak), gap * 1000, touch

    def trial(self, policy, first, command, steps, lag=None, fraction=1.0):
        # An isolated target uses the recorded value, then returns to stance.
        # Grounded gait runs recompute actions at every control boundary.
        live = lag is not None
        policy.reset()
        d = copy.copy(self.initial)
        previous = policy.previous_target.copy()
        p0 = d.xpos[self.torso].copy()
        rot0 = d.xmat[self.torso].copy().reshape(3, 3)
        history = deque([(d.qpos[self.q], d.qvel[self.v])] * (lag or 0))
        rows = []
        for i in range(240 if live else steps + 10 + 25 + 50):
            if live:
                history.append((d.qpos[self.q], d.qvel[self.v]))
                obs = RobotObservation(
                    d.time,
                    *history.popleft(),
                    d.xquat[self.torso].copy(),
                    d.qvel[3:6].copy(),
                )
                proposed, _ = policy.step(obs, command)
                target = policy.quantize(
                    self.home + ramp(i, steps) * (proposed - self.home)
                )
                # Apply the same electrical step cap to the blended output.
                target = policy.quantize(
                    previous
                    + np.clip(
                        target - previous,
                        -policy.max_target_step_rad,
                        policy.max_target_step_rad,
                    )
                )
            else:
                weight = (
                    ramp(i, steps) if i < steps + 10 else 1 - ramp(i - steps - 10, 25)
                )
                target = policy.quantize(
                    self.home + weight * fraction * (first - self.home)
                )
            moves = np.rint(
                np.abs(target - previous) / self.c.command_resolution_rad
            ).astype(int)
            if np.max(moves) > round(
                policy.max_target_step_rad / self.c.command_resolution_rad
            ):
                raise ValueError("Exceeded the deployment slew limit")
            peak, joint_peak, gap, touch = self.advance(d, previous if live else target)
            previous = target
            rotation = d.xmat[self.torso].reshape(3, 3)
            tilt = np.arccos(np.clip(rotation[2, 2], -1, 1))
            pitch = np.rad2deg(torso_euler(d.xquat[self.torso])[1])
            rows.append(
                dict(
                    tick=i,
                    end_s=(i + 1) * self.c.control_period_s,
                    right_sum_step_units=int(moves[self.right].sum()),
                    right_writes=int(np.count_nonzero(moves[self.right])),
                    max_step_units=int(moves.max()),
                    right_peak_sum_abs_nm=peak,
                    peak_single_joint_nm=joint_peak,
                    min_foot_gap_mm=gap,
                    foot_contact_s=None
                    if touch is None
                    else round(i * self.c.control_period_s + touch, 6),
                    pitch_deg=float(pitch),
                    tilt_deg=float(np.rad2deg(tilt)),
                    dx_m=float(d.xpos[self.torso, 0] - p0[0]),
                    swing_deg=float(
                        np.degrees(
                            np.arccos(np.clip(rotation[:, 2] @ rot0[:, 2], -1, 1))
                        )
                    ),
                )
            )
            if not np.isfinite(d.qpos).all():
                raise ValueError("Nonfinite state")
            if tilt >= 0.5:
                break
        return rows


def compare(run, output):
    bundle = PolicyBundle.load(run / "bundle")
    config = json.loads((bundle.root / "run_config.json").read_text())
    robot = RobotDescription.load(include_local_calibration=False)
    c = bundle.contract
    policy = WalkPolicy(c, OnnxPolicy(bundle), action_delay_steps=0)
    prefix, command = recorded_start(run, policy)
    first = prefix[0]
    output.mkdir(parents=True, exist_ok=True)
    results = []
    prefix_results = []
    for support in ("fixed", "lower", "middle", "shoulders", "ground"):
        sim = Simulation(
            scene(robot.directory / "scene_mjx.xml", support, config["physics"]),
            support,
            c,
            config,
        )
        # This is an ideal dispatch of requested positions. Hardware may
        # have dropped a command or stopped before reaching a target.
        data = copy.copy(sim.initial)
        for i, target in enumerate(prefix):
            peak, joint_peak, gap, touch = sim.advance(data, target)
            prefix_results.append(
                dict(
                    support=support,
                    start_ms=i * 20,
                    min_foot_gap_mm=gap,
                    peak_right_nm=peak,
                    peak_single_joint_nm=joint_peak,
                    contact_ms=None if touch is None else round(i * 20 + 1000 * touch),
                )
            )
        cases = [(None, 1.0), (None, 0.5)]
        if support == "ground":
            cases.extend((lag, 1.0) for lag in range(4))
        for lag, fraction in cases:
            for steps in (1, 5, 10, 20):
                trace = sim.trial(policy, first, command, steps, lag, fraction)
                label = "isolated" if lag is None else "gait"
                row = dict(
                    case=label,
                    support=support,
                    fraction=fraction,
                    min_foot_gap_mm=min(t["min_foot_gap_mm"] for t in trace),
                    foot_contact_s=next(
                        (
                            t["foot_contact_s"]
                            for t in trace
                            if t["foot_contact_s"] is not None
                        ),
                        None,
                    ),
                    first_right_writes=trace[0]["right_writes"],
                    lag_ticks=lag,
                    rise_ms=round(1000 * steps * c.control_period_s),
                    start_pitch_deg=float(
                        np.degrees(torso_euler(sim.initial.xquat[sim.torso])[1])
                    ),
                    first_right_units=trace[0]["right_sum_step_units"],
                    max_step_units=max(t["max_step_units"] for t in trace),
                    peak_right_units=max(t["right_sum_step_units"] for t in trace),
                    peak_right_100ms_nm=max(
                        t["right_peak_sum_abs_nm"] for t in trace[:5]
                    ),
                    peak_right_400ms_nm=max(
                        t["right_peak_sum_abs_nm"] for t in trace[:20]
                    ),
                    peak_single_joint_nm=max(t["peak_single_joint_nm"] for t in trace),
                    peak_right_nm=max(t["right_peak_sum_abs_nm"] for t in trace),
                    peak_swing_deg=max(t["swing_deg"] for t in trace),
                    peak_tilt_deg=max(t["tilt_deg"] for t in trace),
                    final_dx_m=trace[-1]["dx_m"],
                    ticks=len(trace),
                )
                results.append(row)
                name = f"{support}_{label}_{lag}_{steps}_{fraction}.csv"
                with (output / name).open("w") as f:
                    writer = csv.DictWriter(f, fieldnames=list(trace[0]))
                    writer.writeheader()
                    writer.writerows(trace)
    with (output / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (output / "requested_prefix.json").write_text(
        json.dumps(prefix_results, indent=2, allow_nan=False) + "\n"
    )
    (output / "comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.run, args.out), indent=2))
