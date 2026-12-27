"""Exercise the real walking trial trajectory on WR2's MJX training dynamics."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from wr2.policies.bundle import PolicyBundle
from wr2.policies.walk import WalkPolicy
from wr2.sim.interface import RobotObservation
from wr2.sim.robot import RobotDescription
from wr2.sim.standing_pose import grounded_qpos
from wr2.tools import qualify_walk
from wr2.tools.qualify_runtime import DEFAULT_BUNDLE


@pytest.mark.skipif(
    not DEFAULT_BUNDLE.exists(), reason="Local restored 40M walking bundle required"
)
def test_slower_supported_gait_and_stop():
    import jax
    import jax.numpy as jp
    from wr2.locomotion.configs import load_training_config
    from wr2.locomotion.walking_env import WR2WalkingEnv
    from wr2.reference.paper_walk import PaperWalkReference

    bundle = PolicyBundle.load(DEFAULT_BUNDLE)
    c = bundle.contract
    trial = qualify_walk.load_policy(bundle)
    cfg = load_training_config(bundle.root / "training_config.yaml").environment
    cfg = replace(cfg, randomization=replace(cfg.randomization, enabled=False))

    def reference(model, **kwargs):
        return PaperWalkReference(model, command_vectors=[[0, 0, 0]], **kwargs)

    # The existing 40M actor was trained before the saved setup. Keep the
    # baseline independent of any later hardware calibration.
    robot = RobotDescription.load(include_local_calibration=False)
    with (
        patch("wr2.locomotion.walking_env.PaperWalkReference", reference),
        patch.object(
            RobotDescription,
            "load",
            return_value=replace(robot, standing_pose_rad=None),
        ),
    ):
        env = WR2WalkingEnv(cfg, add_observation_noise=False)
    state = jax.jit(env.reset)(jax.random.PRNGKey(3), jp.zeros(3))
    np.testing.assert_allclose(c.observation_home_rad, env._home_ctrl, atol=1e-6)

    @jax.jit
    def step(pipeline, target):
        return env._pipeline_step_target(pipeline, target, state.info["actuator_noise"])

    @jax.jit
    def observe(pipeline):
        quat, rate, *_ = env._kinematic_observation(pipeline)
        return (
            pipeline.q[env._joint_qpos_indices],
            pipeline.qd[env._joint_qvel_indices],
            quat,
            rate,
            env._foot_contact(pipeline),
        )

    home = trial.quantize(c.observation_home_rad)
    initial = state.pipeline_state
    for _ in range(250):
        initial = step(initial, home)

    def rollout(policy, schedule, delay=0, lag=0, command=None):
        policy.reset()
        pipeline = initial
        observations = []
        targets = [home]
        out = []
        for i, (phase, k) in enumerate(schedule):
            q, v, quat, rate, contact = map(np.asarray, observe(pipeline))
            observations.append((q, v))
            q, v = observations[max(0, i - lag)]
            obs = RobotObservation(i * c.control_period_s, q, v, quat, rate)
            if command is None:
                goal, _ = qualify_walk.trial_step(policy, obs, phase, k)
            else:
                goal, _ = policy.step(obs, command)
            targets.append(goal)
            tilt = np.degrees(
                np.arccos(np.clip(-obs.projected_gravity_torso[2], -1, 1))
            )
            assert np.max(abs(goal - targets[-2])) <= policy.max_target_step_rad + 1e-7
            out.append(
                [
                    float(pipeline.q[0] - initial.q[0]),
                    tilt,
                    np.linalg.norm(rate),
                    *contact,
                ]
            )
            pipeline = step(pipeline, targets[max(0, len(targets) - 1 - delay)])
        if out and phase == "hold_stand":
            np.testing.assert_allclose(targets[-1], home, atol=1e-6)
        return np.array(out)

    # A longer simulation-only observation window measures actual same-foot
    # landing periods. Ignore contact flicker shorter than three ticks.
    def period(data):
        intervals = []
        for contact in data[:, 3:].T:
            landings = [
                i
                for i in range(3, len(data) - 2)
                if not contact[i - 3 : i].any() and contact[i : i + 3].all()
            ]
            assert len(landings) >= 2
            intervals.extend(np.diff(landings))
        return np.median(intervals) * c.control_period_s

    window = [("walk", i) for i in range(150)]
    normal = WalkPolicy(c, trial.actor, action_delay_steps=0)
    old = rollout(normal, window, command=[0.10 * c.normalization_scale, 0, 0])
    reduced = rollout(normal, window, command=qualify_walk.command(c))
    slow = rollout(trial, window)
    for name, data in (
        ("previous", old),
        ("speed only", reduced),
        ("slow trial", slow),
    ):
        print(name, "m forward", data[-1, 0], "same-foot period (s)", period(data))
    assert 0 < slow[-1, 0] < old[-1, 0]
    assert period(slow) > max(period(old), period(reduced))

    for delay, lag in ((0, 0), (1, 1), (2, 2), (3, 2)):
        trace = rollout(trial, qualify_walk.schedule(), delay, lag)
        tail = trace[-qualify_walk.HOLD_TICKS // 2 :]
        rms = np.sqrt(np.mean(tail[:, 2] ** 2))
        print(
            "delay/lag",
            delay,
            lag,
            "end x (m)",
            trace[-1, 0],
            "peak tilt (deg)",
            max(trace[:, 1]),
            "exit gyro RMS",
            rms,
        )
        assert trace[-1, 0] > 0 and np.isfinite(trace).all()
        assert tail[:, 3:].all() and max(tail[:, 1]) <= 5 and rms <= 0.05

    if robot.standing_pose_rad is not None:
        model = env.sys.mj_model
        pose = grounded_qpos(
            model, model.key("walk_home").id, c.actuator_names, robot.standing_pose_rad
        )
        initial = jax.jit(env.pipeline_init)(
            jp.asarray(pose), jp.zeros_like(initial.qd)
        )
        trial.standing_target = robot.standing_pose_rad
        home = trial.quantize(trial.standing_target)
        for _ in range(250):
            initial = step(initial, home)
        for delay, lag in ((0, 0), (1, 1), (2, 2), (3, 2)):
            trace = rollout(trial, qualify_walk.schedule(), delay, lag)
            tail = trace[-qualify_walk.HOLD_TICKS // 2 :]
            assert np.isfinite(trace).all() and tail[:, 3:].all()
            assert np.sqrt(np.mean(tail[:, 2] ** 2)) <= 0.05
