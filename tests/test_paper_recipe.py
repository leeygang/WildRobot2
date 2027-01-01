"""Regression checks against the completed TB paper control (1982ef3)."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest
from brax import base

from wr2.locomotion.configs import load_training_config
from wr2.locomotion.paper_evaluation import (
    CONDITIONS,
    GROUPS,
    MEASUREMENTS,
    WALK_STOP_CONDITIONS,
    command_and_groups,
    selection_summary,
    set_command,
    summarize,
)
from wr2.locomotion.paper_rewards import paper_reward_terms, range_reward
from wr2.locomotion.ppo import make_network_factory
from wr2.locomotion.walking_env import WR2WalkingEnv, sample_tb_xy_command
from wr2.reference.paper_walk import PaperWalkReference, footstep_plan, preview_com


CONFIG = (
    Path(__file__).resolve().parents[1]
    / "wr2/locomotion/configs/ppo_walking_paper.yaml"
)


def reward_inputs():
    home = jp.linspace(-0.2, 0.2, 21)
    return dict(
        motor_position=home + jp.linspace(-0.02, 0.04, 21),
        home_position=home,
        reference_position=home + 0.05 * jp.cos(jp.arange(21)),
        leg_indices=jp.arange(12),
        alignment_indices=jp.asarray([[0, 4, 3], [6, 10, 9]]),
        motor_velocity=jp.linspace(-0.5, 0.5, 21),
        torque=jp.linspace(-2, 2, 21),
        linear_velocity=jp.asarray([0.14, -0.03, 0.02]),
        angular_velocity=jp.asarray([0.08, -0.07, 0.21]),
        command=jp.asarray([0.1, -0.05, 0.2]),
        orientation_error=0.0,
        euler=jp.zeros(3),
        action=jp.linspace(-0.3, 0.4, 12),
        last_action=jp.linspace(-0.2, 0.1, 12),
        second_last_action=-jp.linspace(-0.2, 0.1, 12),
        contact=jp.asarray([True, False]),
        previous_contact=jp.asarray([False, True]),
        reference_contact=jp.asarray([True, True]),
        air_time=jp.asarray([0.08, 0.12]),
        air_distance=jp.asarray([0.07, 0.0]),
        foot_velocity_xy=jp.asarray([[0.2, 0.4], [0.8, 0.1]]),
        foot_distance=0.045,
        foot_distance_scale=1.0,
        minimum_foot_distance=0.05,
        maximum_foot_distance=0.13,
        collision_count=2.0,
        terminal=jp.asarray(True),
        scale=1.0,
        deadzone=0.05,
    )


def test_complete_rewards_match_frozen_tb_numeric_oracle():
    # TB formula oracle on these inputs with local leg action indices. This
    # excludes the frozen global-index bug in its leg smoothness rewards.
    # The native slip broadcast bug is also excluded by the per-foot value.
    expected = {
        "torso_pos": 0.0,
        "torso_quat": 1.0,
        "lin_vel_xy": 0.8187307715,
        "lin_vel_z": 0.9607894421,
        "ang_vel_xy": 0.7538966537,
        "ang_vel_z": 0.9975031018,
        "leg_motor_pos": -0.001578521449,
        "neck_motor_pos": 0.0,
        "arm_motor_pos": 0.0,
        "waist_motor_pos": 0.0,
        "feet_contact": 1.0,
        "feet_air_time": 0.1999999881,
        "feet_clearance": 0.0700000003,
        "feet_distance": 0.8032653332,
        "feet_slip": -0.2,
        "align_ground": -0.02252499759,
        "stand_still": 0.0,
        "torso_roll": 1.0,
        "torso_pitch": 1.0,
        "collision": -2.0,
        "leg_action_rate": -0.02575757727,
        "leg_action_acc": -0.04393939301,
        "motor_torque": -1.466666698,
        "energy": -0.2412666678,
        "survival": -1.0,
    }
    actual = paper_reward_terms(**reward_inputs())
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert float(actual[name]) == pytest.approx(value, abs=2e-6), name
    # Filtered contact reads old accumulators, and terminal survival is -10*dt.
    assert float(actual["feet_air_time"]) == pytest.approx(0.2)
    assert float(actual["survival"] * 10 * 0.02) == pytest.approx(-0.2)
    assert float(range_reward(0.12, -0.1, 0.1)) == pytest.approx((1 + np.exp(-2)) / 2)


def test_reference_imitation_and_fixed_home_have_separate_roles():
    args = reward_inputs()
    args.update(
        motor_position=args["home_position"],
        reference_position=args["home_position"],
        command=jp.zeros(3),
    )
    still = paper_reward_terms(**args)
    assert float(still["leg_motor_pos"]) == 0
    assert float(still["stand_still"]) == 0
    args["reference_position"] = args["reference_position"].at[:12].add(0.1)
    moving_teacher = paper_reward_terms(**args)
    assert float(moving_teacher["leg_motor_pos"]) == pytest.approx(-0.01)
    assert float(moving_teacher["stand_still"]) == 0
    # Nonzero lateral reference classification is independent of the deadzone.
    assert bool(
        WR2WalkingEnv._is_walking(
            SimpleNamespace(config=load_training_config(CONFIG).environment),
            jp.asarray([0.0, 0.04, 0.0]),
        )
    )


def test_reward_normalization_preserves_tb_equivalent_motion():
    args = reward_inputs()
    expected = paper_reward_terms(**args)
    s = 0.824
    args.update(
        scale=s,
        linear_velocity=args["linear_velocity"] * s,
        angular_velocity=args["angular_velocity"] / s,
        motor_velocity=args["motor_velocity"] / s,
        command=args["command"] * jp.asarray([s, s, 1 / s]),
        air_time=args["air_time"] * s,
        air_distance=args["air_distance"] * s**3,
        foot_velocity_xy=args["foot_velocity_xy"] * s,
    )
    actual = paper_reward_terms(**args)
    for name in expected:
        # Landing impulses scale with cycle duration at a fixed control dt;
        # their rates retain the same balance with continuous reward terms.
        factor = s if name in ("feet_air_time", "feet_clearance") else 1.0
        assert float(actual[name]) == pytest.approx(
            float(expected[name]) * factor, abs=2e-6
        ), name


def test_landing_reward_rates_match_tb_at_fixed_control_timestep():
    config = load_training_config(CONFIG).environment

    def cycle_rates(scale, frames):
        dt = 0.02
        swing_frames = frames // 3
        half = swing_frames // 2
        heights = (
            0.05
            * scale**2
            * np.concatenate([np.arange(half), np.arange(half - 1, -1, -1)])
            / (half - 1)
        )
        args = reward_inputs()
        args.update(
            scale=scale,
            command=jp.asarray([0.1 * scale, 0.0, 0.0]),
            linear_velocity=jp.asarray([0.1 * scale, 0.0, 0.0]),
            contact=jp.ones(2, dtype=bool),
            air_time=jp.full(2, swing_frames * dt),
            air_distance=jp.full(2, heights.sum()),
        )
        terms = paper_reward_terms(**args)
        duration = frames * dt
        # Two landings per cycle; linearity lets us sum their accumulators.
        return np.asarray(
            [
                float(terms["feet_air_time"]) * 500 * dt / duration,
                float(terms["feet_clearance"]) * 0.05 * dt / duration,
                float(terms["lin_vel_xy"]) * 5,
            ]
        )

    # Native TB: 0.72 s / 36 ticks. WR2: rounded 0.60 s / 30 ticks.
    native = cycle_rates(1.0, 36)
    scaled = cycle_rates(config.normalization_scale, round(config.gait_cycle_s / 0.02))
    np.testing.assert_allclose(native, [20 / 3, 1 / 1200, 5], rtol=2e-6)
    np.testing.assert_allclose(scaled, native, rtol=2e-6)


@pytest.mark.parametrize("distance", [-0.001, 0.001])
def test_paper_contact_threshold_applies_to_summed_foot_force(distance):
    # Frozen TB accumulates every point on a floor/foot pair before applying
    # 1 N. Active solver forces can also occur within a positive contact margin.
    env = object.__new__(WR2WalkingEnv)
    env.config = SimpleNamespace(contact_force_threshold_n=1.0)
    env._paper_recipe = True
    env._floor_geom_id = 0
    env._foot_geom_ids = (1, 2)
    pipeline = SimpleNamespace(
        contact=SimpleNamespace(
            geom1=jp.asarray([0, 0, 0, 0, 0, 0, 0, 0, 1]),
            geom2=jp.asarray([1, 1, 1, 1, 2, 2, 2, 2, 3]),
            dist=jp.full(9, distance),
        )
    )
    forces = jp.zeros((9, 6)).at[:, 2].set(jp.asarray([0.4] * 4 + [0.2] * 4 + [100.0]))
    contacts = jax.jit(lambda f: env._foot_contact(pipeline, f))(forces)
    np.testing.assert_array_equal(contacts, [True, False])
    np.testing.assert_allclose(env._foot_vertical_forces(pipeline, forces), [1.6, 0.8])
    np.testing.assert_array_equal(
        env._foot_contact(pipeline, jp.zeros_like(forces)), [False, False]
    )


def test_preview_matches_native_four_state_tb_planner():
    feet = np.asarray([[0.0027, 0.0364, 0.0], [0.0027, -0.0364, 0.0]])
    _, times, desired = footstep_plan(np.asarray([0.1, 0.0, 0.0]), 0.72, feet, 1.0)
    com, cop = preview_com(times, desired, np.zeros(2), 0.3267, 0.02)
    indices = [0, 5, 25, 100, 500]
    # Golden native 4-state LQR/preview forward-Euler result, allowing float32
    # rounding. WR2 uses the equivalent independent 2-state axis equations.
    np.testing.assert_allclose(
        com[indices],
        [
            [0.0, 0.0],
            [0.000831897818, -0.000023544369],
            [0.02139137956, -0.000930666407],
            [0.18250111725, -0.000262499677],
            [0.99471334063, -0.000234099796],
        ],
        atol=2e-7,
    )
    np.testing.assert_allclose(
        cop[indices],
        [
            [-0.007079931602, 0.000150603945],
            [-0.005493624051, 0.000317629496],
            [0.01809314173, -0.001610684235],
            [0.18282593775, -0.000823069157],
            [0.99459572543, -0.000786325944],
        ],
        atol=2e-7,
    )


def test_signed_turn_sampler_matches_frozen_tb_and_normalization():
    config = load_training_config(CONFIG).environment
    # Native TB outputs for these seeds, multiplied by [s, s, 1/s].
    golden = {
        0: [0.0726323500276, -0.0061458288692, 0.0],
        3: [0.0, 0.0, 0.1348421871662],
        7: [0.0, 0.0, -0.4362189769745],
        8: [0.0, 0.0, 0.0],
    }
    for seed, native in golden.items():
        result = sample_tb_xy_command(jax.random.PRNGKey(seed), config)
        np.testing.assert_allclose(
            result,
            np.asarray(native)
            * [
                config.normalization_scale,
                config.normalization_scale,
                1 / config.normalization_scale,
            ],
            atol=1e-7,
        )
    commands = np.asarray(
        jax.jit(jax.vmap(lambda k: sample_tb_xy_command(k, config)))(
            jax.random.split(jax.random.PRNGKey(222), 10000)
        )
    )
    stand = np.linalg.norm(commands, axis=1) == 0
    turn = commands[:, 2] != 0
    assert 0.18 < stand.mean() < 0.22
    assert 0.28 < turn.mean() < 0.32
    assert np.all(np.abs(commands[turn, 2]) >= 0.05 / config.normalization_scale - 1e-7)
    assert np.all(commands[turn, :2] == 0)


@pytest.fixture(scope="module")
def paper_env():
    config = load_training_config(CONFIG).environment
    # Provide the explicit command grid through the constructor so command
    # indices and table rows retain the same relationship as production.
    from unittest.mock import patch

    def reference(model, **kwargs):
        s = kwargs["normalization_scale"]
        return PaperWalkReference(
            model,
            **kwargs,
            command_vectors=[
                [0.0, 0.0, 0.0],
                [0.1 * s, 0.0, 0.0],
                [0.0, 0.05 * s, 0.0],
                [0.0, 0.0, 0.5 / s],
            ],
        )

    with patch("wr2.locomotion.walking_env.PaperWalkReference", reference):
        return WR2WalkingEnv(config, add_observation_noise=False)


def home_pipeline(env):
    data = mujoco.MjData(env.sys.mj_model)
    data.qpos[:] = np.asarray(env._default_qpos)
    mujoco.mj_forward(env.sys.mj_model, data)
    return SimpleNamespace(
        q=jp.asarray(data.qpos),
        qd=jp.asarray(data.qvel),
        x=base.Transform(pos=jp.asarray(data.xpos[1:]), rot=jp.asarray(data.xquat[1:])),
        xd=base.Motion(
            vel=jp.zeros((env.sys.nbody - 1, 3)), ang=jp.zeros((env.sys.nbody - 1, 3))
        ),
        actuator_force=jp.zeros(env.robot.actuator_count),
    )


def test_paper_stance_intervention_retains_native_action_delay_and_target_pipeline(
    paper_env,
):
    from wr2.tools.diagnose_walking import reference_action, target_trace

    env = paper_env
    command = jp.asarray([0.1 * env.config.normalization_scale, 0.0, 0.0])
    state = jax.jit(env.reset)(jax.random.PRNGKey(14), command)
    reference, _, _ = env._zmp_reference.get_reference(0.28, command)
    names = [env.robot.actuator_names[j] for j in np.asarray(env._active_indices)]
    hip_mask = jp.asarray([name.endswith("_hip_roll") for name in names])
    action = jp.full(env.action_size, 0.7)
    amended = reference_action(env, action, reference, hip_mask)
    np.testing.assert_array_equal(amended[~hip_mask], action[~hip_mask])
    np.testing.assert_allclose(
        env._policy_target(amended)[env._active_indices][hip_mask],
        reference[env._active_indices][hip_mask],
        atol=1e-7,
    )
    step = jax.jit(env.step)
    learned = step(state, action)
    hybrid = step(state, amended)
    # At tick one both physically apply the same previous action, despite
    # different current requests. The intervention preserves the real delay.
    np.testing.assert_array_equal(learned.pipeline_state.q, hybrid.pipeline_state.q)
    np.testing.assert_array_equal(learned.pipeline_state.qd, hybrid.pipeline_state.qd)
    following = step(hybrid, amended)
    assert float(following.done) == 0
    _, delivered, _, _, _ = target_trace(env, hybrid, amended)
    np.testing.assert_allclose(delivered, following.info["previous_target"], atol=1e-7)
    assert np.max(np.abs(np.asarray(delivered - hybrid.info["previous_target"]))) > 0


def test_reference_geometry_audit_uses_actual_time_zero_home(paper_env):
    from wr2.tools.diagnose_walking import reference_geometry_audit

    env = paper_env
    reference = env._zmp_reference
    # Deliberately invalid saved frame zero: production substitutes standing
    # motors/geometry and double support at time zero for every command.
    bogus = reference.standing_qpos.copy()
    bogus[np.asarray(env._joint_qpos_indices)] += 2.0
    audit_env = SimpleNamespace(
        config=env.config,
        _foot_geom_ids=env._foot_geom_ids,
        _active_indices=env._active_indices,
        _home_ctrl=env._home_ctrl,
        _policy_target=env._policy_target,
        home_action=env.home_action,
        _ctrl_lower=env._ctrl_lower,
        _ctrl_upper=env._ctrl_upper,
        _zmp_reference=SimpleNamespace(
            standing_qpos=reference.standing_qpos,
            _joint_indices=reference._joint_indices,
            _host={
                "commands": np.zeros((1, 3)),
                "qpos": bogus[None, None, :],
                "stance": np.zeros((1, 1, 2), bool),
            },
        ),
    )
    result = reference_geometry_audit(audit_env, env.sys.mj_model)
    data = mujoco.MjData(env.sys.mj_model)
    data.qpos[:] = reference.standing_qpos
    mujoco.mj_kinematics(env.sys.mj_model, data)
    expected = mujoco.mj_geomDistance(
        env.sys.mj_model, data, *np.asarray(env._foot_geom_ids), 1.0, None
    )
    assert result["minimum_foot_gap_m"] == pytest.approx(expected)
    assert result["commands"][0]["minimum_double_support_gap_m"] == pytest.approx(
        expected
    )
    assert result["maximum_joint_limit_violation_rad"] == 0
    assert not np.any(result["commands"][0]["outside_action_range_fraction_per_joint"])


def test_paper_home_observation_layout_and_actor_reference_independence(paper_env):
    env = paper_env
    np.testing.assert_allclose(
        env._policy_target(jp.zeros(12)), env._default_qpos[env._joint_qpos_indices]
    )
    pipeline = home_pipeline(env)
    imu = {
        "gyro_colored": jp.zeros(3),
        "gyro_bias": jp.zeros(3),
        "gravity_colored": jp.zeros(3),
        "gravity_bias": jp.zeros(3),
    }
    args = (
        pipeline,
        jp.zeros(12),
        jp.asarray([0.1 * env.config.normalization_scale, 0.0, 0.0]),
        jp.asarray(0.3),
        jax.random.PRNGKey(5),
        imu,
        jp.zeros(21),
        jp.ones(2, dtype=bool),
        jp.ones(2, dtype=bool),
    )
    static, _ = env._observation(*args, reference_time_s=0.0)
    moving, _ = env._observation(*args, reference_time_s=0.1)
    assert static["state"].shape == (65,)
    assert static["privileged_state"].shape == (99,)
    np.testing.assert_array_equal(static["state"], moving["state"])
    assert not np.allclose(
        static["privileged_state"][59:80], moving["privileged_state"][59:80]
    )
    np.testing.assert_allclose(static["state"][5:47], 0, atol=1e-7)
    np.testing.assert_array_equal(env._policy_target(jp.zeros(12)), env._home_ctrl)
    assert env._single_observation_size * env._observation_history_frames == 975
    assert (
        env._privileged_single_observation_size * env._observation_history_frames
        == 1485
    )


def test_paper_heading_feedback_preserves_old_inputs_and_uses_noisy_yaw(paper_env):
    from unittest.mock import patch
    from wr2.locomotion.walking_env import heading_features

    with patch("wr2.locomotion.walking_env.PaperWalkReference", return_value=paper_env._zmp_reference):
        env = WR2WalkingEnv(replace(paper_env.config, heading_observation=True),
                            add_observation_noise=True)
        control = WR2WalkingEnv(paper_env.config, add_observation_noise=True)
    pipeline = home_pipeline(env)
    quat = jp.asarray([jp.cos(.2), 0., 0., jp.sin(.2)])
    pipeline.x = pipeline.x.replace(rot=pipeline.x.rot.at[env._root_link_index].set(quat))
    imu = {name: jp.zeros(3) for name in ("gyro_colored", "gyro_bias", "gravity_colored", "gravity_bias")}
    args = (pipeline, jp.zeros(12), jp.asarray([.1 * env.config.normalization_scale, 0., 0.]),
            jp.asarray(.3), jax.random.PRNGKey(5), imu, jp.zeros(21),
            jp.ones(2, bool), jp.ones(2, bool))
    observed, _ = env._observation(*args, reference_heading=.3)
    original, _ = control._observation(*args, reference_heading=.3)
    assert env.observation_size == {"state": (1005,), "privileged_state": (1515,)}
    np.testing.assert_array_equal(observed["state"][:65], original["state"])
    np.testing.assert_array_equal(observed["privileged_state"][:99], original["privileged_state"])
    noisy_error = observed["state"][64] - .3
    np.testing.assert_allclose(observed["state"][-2:], [jp.sin(noisy_error), jp.cos(noisy_error)], atol=1e-7)
    np.testing.assert_allclose(observed["privileged_state"][-2:], heading_features(quat, .3), atol=1e-7)
    assert not np.allclose(observed["state"][-2:], observed["privileged_state"][-2:])
    changed, _ = env._observation(*args, reference_heading=.6)
    np.testing.assert_array_equal(changed["state"][:65], observed["state"][:65])
    assert not np.allclose(changed["state"][-2:], observed["state"][-2:])
    periodic, _ = env._observation(*args, reference_heading=.3 + 2*np.pi)
    np.testing.assert_allclose(periodic["state"], observed["state"], atol=1e-6)


def test_paper_step_heading_feedback_uses_updated_goal_and_preserves_rewards(paper_env):
    from unittest.mock import patch
    from wr2.locomotion.walking_env import heading_features

    with patch("wr2.locomotion.walking_env.PaperWalkReference", return_value=paper_env._zmp_reference):
        env = WR2WalkingEnv(replace(paper_env.config, heading_observation=True),
                            add_observation_noise=False)
    command = jp.asarray([0., 0., .5/env.config.normalization_scale])
    key = jax.random.PRNGKey(12)
    before = jax.jit(env.reset)(key, command)
    control = jax.jit(paper_env.reset)(key, command)
    action = jp.zeros(12)
    after = jax.jit(env.step)(before, action)
    original_after = jax.jit(paper_env.step)(control, action)
    np.testing.assert_allclose(after.pipeline_state.q, original_after.pipeline_state.q, atol=1e-6)
    for name in after.metrics:
        if name.startswith("paper_reward/"):
            np.testing.assert_allclose(after.metrics[name], original_after.metrics[name], atol=1e-6)
    np.testing.assert_allclose(after.reward, original_after.reward, atol=1e-6)
    expected_goal = before.info["reference_heading"] + command[2] * env.robot.control_period_s
    expected = heading_features(after.pipeline_state.x.rot[env._root_link_index], expected_goal)
    np.testing.assert_allclose(after.obs["state"][:67][-2:], expected, atol=1e-6)
    np.testing.assert_allclose(after.obs["privileged_state"][:101][-2:], expected, atol=1e-6)
    np.testing.assert_allclose(after.obs["state"][67:134], before.obs["state"][:67], atol=1e-7)


def test_goal_xy_config_changes_only_reward_frame_and_run_identity():
    baseline = load_training_config(CONFIG.with_name("ppo_walking_heading_feedback.yaml"))
    goal = load_training_config(CONFIG.with_name("ppo_walking_goal_xy.yaml"))
    assert baseline.environment.reference_frame_xy_tracking is False
    assert goal.environment.reference_frame_xy_tracking is True
    assert goal.ppo.num_timesteps == 200_000_000
    assert goal.environment.heading_observation
    assert replace(goal, version=baseline.version, version_name=baseline.version_name,
                   environment=replace(goal.environment, reference_frame_xy_tracking=False),
                   output=baseline.output) == baseline


def test_hip_center_configs_preserve_the_qualified_training_recipe():
    baseline = load_training_config(CONFIG.with_name("ppo_walking_goal_xy.yaml"))
    control = load_training_config(CONFIG.with_name("ppo_walking_hip_control.yaml"))
    candidate = load_training_config(CONFIG.with_name("ppo_walking_hip_model_home.yaml"))
    assert not baseline.environment.model_home_hip_pitch_action_center
    assert not control.environment.model_home_hip_pitch_action_center
    assert candidate.environment.model_home_hip_pitch_action_center
    assert control.ppo.num_timesteps == candidate.ppo.num_timesteps == 200_000_000
    assert control.checkpoints.save_every_evaluation
    assert replace(control, version=baseline.version, version_name=baseline.version_name,
                   output=baseline.output) == baseline
    assert replace(candidate, version_name=control.version_name, output=control.output,
                   environment=replace(candidate.environment, model_home_hip_pitch_action_center=False)) == control


def test_walking_pitch_changes_only_the_moving_reference(paper_env):
    from wr2.locomotion.walking_env import paper_torso_reference, torso_euler

    baseline = load_training_config(CONFIG.with_name("ppo_walking_cad20261220.yaml"))
    candidate = load_training_config(CONFIG.with_name("ppo_walking_pitch10.yaml"))
    config = candidate.environment
    pitch = config.walking_torso_pitch_rad
    assert np.degrees(pitch) == pytest.approx(10)
    assert replace(config, walking_torso_pitch_rad=0.0) == baseline.environment
    assert candidate.ppo == baseline.ppo and candidate.checkpoints == baseline.checkpoints
    assert "torso_pitch_rad" in MEASUREMENTS
    robot = paper_env.robot
    model = paper_env.sys.mj_model
    forward = np.asarray([0.06 * config.normalization_scale, 0, 0])
    turn = np.asarray([0, 0, 0.3])

    def build(cfg):
        return PaperWalkReference(
            model, keyframe_id=model.key("walk_home").id,
            actuator_names=robot.actuator_names, standing_pose_rad=robot.standing_pose_rad,
            config=cfg, control_dt=robot.control_period_s,
            normalization_scale=cfg.normalization_scale, command_vectors=[np.zeros(3), forward, turn],
        )

    upright, leaning = build(baseline.environment), build(config)
    np.testing.assert_array_equal(upright.standing_qpos, leaning.standing_qpos)
    for command, time_s in ((forward, 0.0), (np.zeros(3), 1.3), (forward, 0.2), (turn, 1.6)):
        pose, stance, *_ = leaning.sample_time(time_s, command)
        old_pose, old_stance, *_ = upright.sample_time(time_s, command)
        np.testing.assert_array_equal(stance, old_stance)
        static = time_s == 0 or not np.any(command)
        if static:
            np.testing.assert_array_equal(pose, leaning.standing_qpos)
        else:
            assert not np.allclose(pose[7:], old_pose[7:])
            assert float(torso_euler(pose[3:7])[1]) == pytest.approx(pitch)
            assert float(torso_euler(old_pose[3:7])[1]) == pytest.approx(0)
        yaw = torso_euler(pose[3:7])[2]
        reward_quat = paper_torso_reference(
            yaw, jp.asarray(command), time_s, pitch, jp.asarray(leaning.standing_qpos[3:7])
        )
        np.testing.assert_allclose(reward_quat, pose[3:7], atol=1e-6)


def test_pitched_pose_ground_alignment_and_torso_reward():
    args = reward_inputs()
    pitch = np.deg2rad(10)
    # Mirrored hip, ankle and knee magnitudes yield the intended pitch.
    joints = jp.zeros(21).at[args["alignment_indices"]].set(
        jp.asarray([[-0.3 - pitch, -0.4, -0.7], [0.3 + pitch, 0.4, 0.7]])
    )
    args.update(motor_position=joints, euler=jp.asarray([0.0, pitch + 0.04, 0.0]))
    aligned = paper_reward_terms(**args, reference_pitch=pitch)
    upright = paper_reward_terms(**args)
    assert float(aligned["align_ground"]) == pytest.approx(0.0, abs=1e-12)
    assert float(upright["align_ground"]) == pytest.approx(-pitch**2)
    assert aligned["torso_pitch"] > upright["torso_pitch"]


@pytest.mark.parametrize("config_name, value", [
    ("ppo_walking_hip_model_home.yaml", "true"),
    ("ppo_walking.yaml", True),
])
def test_hip_center_flag_requires_boolean_and_paper_recipe(tmp_path, config_name, value):
    import yaml

    raw = yaml.safe_load(CONFIG.with_name(config_name).read_text())
    raw["environment"]["model_home_hip_pitch_action_center"] = value
    path = tmp_path / "invalid_hip.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="must be true or false|require the paper recipe"):
        load_training_config(path)


def test_model_hip_centers_preserve_reset_inputs_and_can_hold_grounded_pose(paper_env):
    from unittest.mock import patch
    from wr2.tools.diagnose_walking import reference_action, target_trace
    from wr2.tools.validate_hip_action import hip_center

    env = paper_env
    # Reuse the same native table to isolate construction of the action map.
    with patch("wr2.locomotion.walking_env.PaperWalkReference", return_value=env._zmp_reference):
        candidate = WR2WalkingEnv(
            replace(env.config, model_home_hip_pitch_action_center=True),
            add_observation_noise=False,
        )
    expected, hips = hip_center(env, True)
    np.testing.assert_array_equal(candidate._action_center, expected)
    np.testing.assert_array_equal(candidate._home_ctrl, env._home_ctrl)
    np.testing.assert_array_equal(candidate._default_qpos, env._default_qpos)
    np.testing.assert_array_equal(candidate.home_action, env.home_action)
    active = candidate._active_indices
    action = jp.linspace(-1., 1., env.action_size)
    np.testing.assert_allclose(
        candidate._policy_target(action)[active], expected[active] + .25 * action,
        atol=1e-7,
    )
    key, command = jax.random.PRNGKey(12102), jp.zeros(3)
    before = jax.jit(env.reset)(key, command)
    new_before = jax.jit(candidate.reset)(key, command)
    np.testing.assert_array_equal(before.pipeline_state.q, new_before.pipeline_state.q)
    for name in before.obs:
        np.testing.assert_array_equal(before.obs[name], new_before.obs[name])
    for name in ("previous_target", "previous_action", "last_applied_action"):
        np.testing.assert_array_equal(before.info[name], new_before.info[name])
    mask = jp.isin(active, jp.asarray(hips))
    hold = reference_action(candidate, candidate.home_action, env._home_ctrl, mask)
    assert float(jp.max(jp.abs(hold))) < 1.
    np.testing.assert_allclose(candidate._policy_target(hold), env._home_ctrl, atol=1e-7)
    new_before = new_before.replace(info={**new_before.info,
        "previous_action": hold, "last_applied_action": hold, "second_last_applied_action": hold})
    after = jax.jit(env.step)(before, env.home_action)
    new_after = jax.jit(candidate.step)(new_before, hold)
    expected_target = target_trace(candidate, new_before, hold)[1]
    np.testing.assert_array_equal(new_after.info["previous_target"], expected_target)
    np.testing.assert_array_equal(after.info["previous_target"], new_after.info["previous_target"])
    np.testing.assert_allclose(after.pipeline_state.q, new_after.pipeline_state.q, atol=1e-6)
    assert not bool(new_after.done)


@pytest.mark.parametrize("heading, frame", [(False, True), (True, "true")])
def test_goal_xy_config_requires_heading_feedback_and_boolean_flag(tmp_path, heading, frame):
    import yaml

    raw = yaml.safe_load(CONFIG.with_name("ppo_walking_goal_xy.yaml").read_text())
    raw["environment"].update(heading_observation=heading, reference_frame_xy_tracking=frame)
    path = tmp_path / "invalid_goal.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="heading observations|must be true or false"):
        load_training_config(path)


@pytest.mark.parametrize("heading, yaw_error, pitch, world_error", [
    (0.0, 0.0, 0.0, 0.0), (1.2, 0.0, 0.0, 0.0),
    (0.0, np.pi/3, 0.0, 0.0), (1.2, np.pi/3, 0.0, 0.0),
    (1.2, np.pi/3, .2, 0.0), (1.2, np.pi/3, 0.0, np.pi/3),
])
@pytest.mark.parametrize("reference_pitch", [0.0, np.deg2rad(10.0)])
def test_goal_xy_reward_uses_desired_frame_without_changing_other_terms(
    paper_env, monkeypatch, heading, yaw_error, pitch, world_error, reference_pitch,
):
    from unittest.mock import patch

    config = replace(paper_env.config, heading_observation=True,
                     walking_torso_pitch_rad=reference_pitch,
                     rewards=replace(paper_env.config.rewards, lin_vel_xy=15.0))
    with patch("wr2.locomotion.walking_env.PaperWalkReference", return_value=paper_env._zmp_reference):
        body = WR2WalkingEnv(config, add_observation_noise=False)
        goal = WR2WalkingEnv(replace(config, reference_frame_xy_tracking=True),
                            add_observation_noise=False)
    command = jp.asarray([.1*config.normalization_scale, 0., 0.])
    before = jax.jit(body.reset)(jax.random.PRNGKey(0), command)
    # Use a moving frame. Frame zero is the saved stationary reference.
    before = before.replace(info={**before.info, "reference_heading": jp.asarray(heading),
                                  "step_count": jp.asarray(1)})
    yaw = heading+yaw_error
    quat = jp.asarray([np.cos(yaw/2)*np.cos(pitch/2), -np.sin(yaw/2)*np.sin(pitch/2),
                       np.cos(yaw/2)*np.sin(pitch/2), np.sin(yaw/2)*np.cos(pitch/2)])
    world = jp.asarray([.1*config.normalization_scale*np.cos(heading+world_error),
                        .1*config.normalization_scale*np.sin(heading+world_error), .02])
    pipeline = before.pipeline_state.replace(
        x=before.pipeline_state.x.replace(rot=before.pipeline_state.x.rot.at[body._root_link_index].set(quat)),
        xd=before.pipeline_state.xd.replace(vel=before.pipeline_state.xd.vel.at[body._root_link_index].set(world)),
    )
    # Analytic cached samples distinguish commanded-world translation from
    # walking along a turned body's forward axis; include torso pitch and Z.
    for env in (body, goal):
        monkeypatch.setattr(env, "_pipeline_step_target", lambda *args, **kwargs: pipeline)
    original = body.step(before, jp.zeros(12))
    actual = goal.step(before, jp.zeros(12))
    dt = body.robot.control_period_s
    body_x = .1*np.cos(world_error-yaw_error)*np.cos(pitch) - .02/config.normalization_scale*np.sin(pitch)
    body_y = .1*np.sin(world_error-yaw_error)
    body_xy = np.exp(-100*((body_x-.1)**2+body_y**2))
    goal_xy = np.exp(-2*(1-np.cos(world_error)))
    assert float(original.metrics["paper_reward/lin_vel_xy"]) == pytest.approx(15*dt*body_xy, abs=1e-6)
    assert float(actual.metrics["paper_reward/lin_vel_xy"]) == pytest.approx(15*dt*goal_xy, abs=1e-6)
    assert float(actual.reward-original.reward) == pytest.approx(15*dt*(goal_xy-body_xy), abs=2e-6)
    for name in original.metrics:
        if name != "paper_reward/lin_vel_xy" and name not in {"reward", "reward_per_step", "velocity_xy", "velocity_tracking_per_step"}:
            np.testing.assert_array_equal(actual.metrics[name], original.metrics[name])
    for name in original.obs:
        np.testing.assert_array_equal(actual.obs[name], original.obs[name])
    np.testing.assert_array_equal(actual.pipeline_state.q, original.pipeline_state.q)


def test_delayed_actions_and_native_auto_reset_preserve_paper_timing(paper_env):
    from brax.envs import training

    env = copy.copy(paper_env)
    env.config = replace(
        env.config,
        episode_length=3,
        zero_command_probability=1.0,
        turn_command_probability=0.0,
        randomization=replace(env.config.randomization, enabled=False),
    )
    wrapped = training.wrap(env, episode_length=3)
    reset, step = jax.jit(wrapped.reset), jax.jit(wrapped.step)
    initial = reset(jax.random.split(jax.random.PRNGKey(0), 1))
    state = initial
    for index, (action, applied, previous, rate) in enumerate(
        (
            (0.2, 0.0, 0.0, -0.04),
            (-0.1, 0.2, 0.0, -0.01),
            (0.3, -0.1, 0.2, -0.01),
        )
    ):
        state = step(state, jp.full((1, 12), action))
        metrics = state.metrics
        double = metrics["double_support_per_step"]
        single = metrics["single_support_per_step"]
        unsupported = metrics["no_foot_support_per_step"]
        np.testing.assert_allclose(double + single + unsupported, 1.0)
        np.testing.assert_allclose(
            unsupported,
            1
            - metrics["left_foot_contact_per_step"]
            - metrics["right_foot_contact_per_step"]
            + double,
        )
        for side in ("left", "right"):
            np.testing.assert_array_equal(
                metrics[f"{side}_foot_contact_per_step"],
                metrics[f"{side}_foot_vertical_force_n_per_step"]
                > env.config.contact_force_threshold_n,
            )
        assert float(state.metrics["paper_reward/leg_action_rate"][0]) == pytest.approx(
            0.05 * 0.02 * rate, abs=1e-9
        )
        if index < 2:
            np.testing.assert_allclose(state.info["last_applied_action"], applied)
            np.testing.assert_allclose(state.obs["state"][:, 47:59], previous)
            assert not bool(state.done[0])
    assert bool(state.done[0])
    assert bool(state.info["truncation"][0])
    np.testing.assert_array_equal(state.pipeline_state.q, initial.pipeline_state.q)
    np.testing.assert_array_equal(state.obs["state"], initial.obs["state"])
    for name in (
        "step_count",
        "previous_action",
        "last_applied_action",
        "second_last_applied_action",
        "feet_air_time",
        "feet_air_distance",
    ):
        np.testing.assert_array_equal(state.info[name], np.zeros_like(state.info[name]))
    np.testing.assert_array_equal(state.info["last_euler"], initial.info["last_euler"])
    state = step(state, jp.full((1, 12), 0.2))
    assert not bool(state.done[0])
    assert int(state.info["step_count"][0]) == 1
    assert float(state.metrics["paper_reward/leg_action_rate"][0]) == pytest.approx(
        -0.00004, abs=1e-9
    )


def test_air_time_ablation_preserves_transition_and_unweighted_credit(paper_env):
    env = copy.copy(paper_env)
    env.config = replace(
        env.config,
        rewards=replace(env.config.rewards, feet_air_time=0.0),
        randomization=replace(env.config.randomization, enabled=False),
    )
    command = jp.asarray([0.1 * env.config.normalization_scale, 0.0, 0.0])
    state = jax.jit(env.reset)(jax.random.PRNGKey(0), command)
    # A landing state's old accumulators must remain observable at weight zero.
    state = state.replace(info={
        **state.info,
        "feet_air_time": jp.asarray([0.08, 0.12]),
        "previous_contact": jp.zeros(2, dtype=bool),
    })
    action = jp.zeros(12)
    ablated = jax.jit(env.step)(state, action)
    baseline_env = copy.copy(env)
    baseline_env.config = replace(
        env.config, rewards=replace(env.config.rewards, feet_air_time=500.0)
    )
    baseline = jax.jit(baseline_env.step)(state, action)
    np.testing.assert_array_equal(ablated.pipeline_state.q, baseline.pipeline_state.q)
    np.testing.assert_array_equal(ablated.pipeline_state.qd, baseline.pipeline_state.qd)
    for name in ablated.obs:
        np.testing.assert_array_equal(ablated.obs[name], baseline.obs[name])
    credit = float(ablated.metrics["air_time_credit_s_per_step"])
    assert credit > 0
    assert credit == float(baseline.metrics["air_time_credit_s_per_step"])
    assert float(ablated.metrics["paper_reward/feet_air_time"]) == 0
    assert float(baseline.reward - ablated.reward) == pytest.approx(
        500 * env.robot.control_period_s * credit, abs=2e-6
    )
    assert float(ablated.reward) == pytest.approx(
        sum(float(v) for name, v in ablated.metrics.items() if name.startswith("paper_reward/")),
        abs=2e-6,
    )
    assert float(ablated.metrics["matched_reference_double_support_per_step"]) == (
        float(ablated.metrics["reference_double_support_per_step"])
        * float(ablated.metrics["double_support_per_step"])
    )
    assert float(ablated.metrics["foot_self_contact_per_step"]) == 0


def test_collision_weight_changes_only_native_reward(paper_env):
    env = copy.copy(paper_env)
    env.config = replace(
        env.config,
        rewards=replace(env.config.rewards, collision=0.1),
        randomization=replace(env.config.randomization, enabled=False),
    )
    command = jp.asarray([0.1 * env.config.normalization_scale, 0.0, 0.0])
    state = jax.jit(env.reset)(jax.random.PRNGKey(0), command)
    step = jax.jit(env.step)
    floor_only = step(state, jp.zeros(12))
    assert float(floor_only.metrics["left_foot_vertical_force_n_per_step"]) > 1
    assert float(floor_only.metrics["paper_reward/collision"]) == 0

    # Move both hips inward to create an actual solver foot-to-foot contact.
    names = [env.robot.actuator_names[j] for j in np.asarray(env._active_indices)]
    left, right = names.index("left_hip_roll"), names.index("right_hip_roll")
    action = jp.zeros(12).at[left].set(0.4).at[right].set(-0.4)
    qpos = env._default_qpos.at[env._joint_qpos_indices[env._active_indices]].set(
        env._policy_target(action)[env._active_indices]
    )
    pipeline = jax.jit(env.pipeline_init)(
        qpos, jp.zeros_like(state.pipeline_state.qd),
        ctrl=jp.zeros(env.robot.actuator_count),
    )
    state = state.replace(
        pipeline_state=pipeline,
        info={**state.info, "previous_action": action},
    )
    baseline = step(state, action)
    stronger_env = copy.copy(env)
    stronger_env.config = replace(
        env.config, rewards=replace(env.config.rewards, collision=1.0)
    )
    stronger = jax.jit(stronger_env.step)(state, action)
    assert float(baseline.metrics["foot_self_contact_per_step"]) == 1
    assert float(baseline.metrics["paper_reward/collision"]) == pytest.approx(-0.004)
    assert float(stronger.metrics["paper_reward/collision"]) == pytest.approx(-0.04)
    assert float(stronger.reward - baseline.reward) == pytest.approx(-0.036, abs=2e-6)
    np.testing.assert_array_equal(stronger.pipeline_state.q, baseline.pipeline_state.q)
    np.testing.assert_array_equal(stronger.pipeline_state.qd, baseline.pipeline_state.qd)
    for name in baseline.obs:
        np.testing.assert_array_equal(stronger.obs[name], baseline.obs[name])
    for name, value in baseline.metrics.items():
        if name.startswith("paper_reward/") and name != "paper_reward/collision":
            np.testing.assert_array_equal(stronger.metrics[name], value)


def test_explicit_checkpoint_initializer_preserves_legacy_normal_initialization():
    from brax.training.agents.ppo import networks as ppo_networks

    config = load_training_config().network
    assert config.distribution_type == "normal"
    observation_size = {"state": 10, "privileged_state": 20}
    explicit = make_network_factory(config)(observation_size, 12)
    native = ppo_networks.make_ppo_networks(
        observation_size,
        12,
        policy_hidden_layer_sizes=config.policy_hidden_layer_sizes,
        value_hidden_layer_sizes=config.value_hidden_layer_sizes,
        activation=getattr(jax.nn, config.activation),
        policy_obs_key="state",
        value_obs_key="privileged_state",
        distribution_type="normal",
        noise_std_type=config.noise_std_type,
        init_noise_std=config.init_noise_std,
    )
    for a, b in zip(
        jax.tree.leaves(explicit.policy_network.init(jax.random.PRNGKey(3))),
        jax.tree.leaves(native.policy_network.init(jax.random.PRNGKey(3))),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


def test_native_normal_tanh_log_probability_and_checkpoint_metadata():
    from brax.training import checkpoint as training_checkpoint
    from brax.training.agents.ppo import checkpoint, networks as ppo_networks
    from brax.training.acme import running_statistics

    config = load_training_config(CONFIG)
    factory = make_network_factory(config.network)
    obs_size = {"state": 975, "privileged_state": 1485}
    nets = factory(obs_size, 12)
    params = nets.policy_network.init(jax.random.PRNGKey(0))
    obs = {name: jp.zeros((4, size)) for name, size in obs_size.items()}
    statistics = running_statistics.init_state(
        {name: jp.zeros(size) for name, size in obs_size.items()}
    )
    logits = nets.policy_network.apply(statistics, params, obs)
    assert logits.shape == (4, 24)
    np.testing.assert_allclose(
        jax.nn.softplus(logits[:, 12:]) + 0.001, np.log(2) + 0.001
    )
    distribution = nets.parametric_action_distribution
    raw = distribution.sample_no_postprocessing(logits, jax.random.PRNGKey(4))
    action = distribution.postprocess(raw)
    assert np.all(np.abs(action) < 1)
    sigma = np.log(2) + 0.001
    gaussian = (
        -0.5 * (np.asarray(raw) / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
    )
    jacobian = 2 * (np.log(2) - np.asarray(raw) - np.logaddexp(0, -2 * np.asarray(raw)))
    np.testing.assert_allclose(
        distribution.log_prob(logits, raw),
        np.sum(gaussian - jacobian, axis=-1),
        atol=3e-6,
    )
    meta = checkpoint.network_config(obs_size, 12, False, factory)
    assert meta.network_factory_kwargs.distribution_type == "tanh_normal"
    assert tuple(meta.network_factory_kwargs.policy_hidden_layer_sizes) == (
        512,
        256,
        128,
    )
    assert meta.network_factory_kwargs.policy_obs_key == "state"
    assert meta.network_factory_kwargs.value_obs_key == "privileged_state"
    assert meta.network_factory_kwargs.state_dependent_std
    reconstructed = training_checkpoint.get_network(
        meta, ppo_networks.make_ppo_networks
    )
    restored_policy = ppo_networks.make_inference_fn(reconstructed)(
        (statistics, params), deterministic=True
    )
    np.testing.assert_allclose(
        restored_policy(obs, jax.random.PRNGKey(0))[0], action * 0, atol=1e-7
    )


def test_normalized_schedule_and_per_episode_aggregates():
    s = load_training_config(CONFIG).environment.normalization_scale
    target = jp.asarray([0.1 * s, 0.0])
    for tick, moving in (
        (123, False),
        (124, True),
        (370, True),
        (371, False),
        (493, False),
        (494, True),
        (699, True),
        (700, False),
    ):
        command, groups = command_and_groups(tick, target, True, s)
        assert bool(groups[2]) == moving
        assert bool(jp.linalg.norm(command) > 0) == moving
    sums = np.zeros((2, len(GROUPS), len(MEASUREMENTS)))
    counts = np.zeros((2, len(GROUPS)), dtype=int)
    counts[:, 0] = [1, 3]
    sums[:, 0, 2] = [1.0, 9.0]  # episode errors 1 and 3 => mean 2, not pooled 2.5
    sums[:, 0, 4] = [1.0, 27.0]  # episode leg RMSE 1 and 3 => mean 2
    sums[:, 0, 5] = [4.0, 48.0]  # episode torque RMS 2 and 4 => mean 3
    sums[:, 0, 13] = [2.0, 6.0]  # path is a sum, not a time mean
    sums[:, 0, 15] = [1.0, 1.0]  # support fraction is averaged within each episode
    sums[:, 0, 16] = [0.0, 1.0]
    sums[:, 0, 17] = [1.6, 4.8]  # foot force is a mean in N, not an RMS
    groups, episodes = summarize(sums, counts)
    assert groups["all"]["xy_error_m_s"]["mean"] == 2
    assert groups["all"]["leg_motor_rmse_rad"]["mean"] == 2
    assert groups["all"]["torque_rms_nm"]["mean"] == 3
    assert groups["all"]["left_foot_xy_path_m"]["mean"] == 4
    assert groups["all"]["single_support_fraction"]["mean"] == pytest.approx(2 / 3)
    assert groups["all"]["no_foot_support_fraction"]["mean"] == pytest.approx(1 / 6)
    assert groups["all"]["left_foot_vertical_force_n"]["mean"] == pytest.approx(1.6)
    assert groups["walking"]["xy_error_m_s"]["mean"] is None
    assert episodes["walking"]["xy_error_m_s"] == [None, None]
    assert len(CONDITIONS) == 15


def test_reference_support_match_uses_episode_denominators_and_air_credit_is_a_sum():
    sums = np.zeros((3, len(GROUPS), len(MEASUREMENTS)))
    counts = np.zeros((3, len(GROUPS)), dtype=int)
    counts[:, 0] = [100, 20, 50]
    reference = MEASUREMENTS.index("reference_double_support_fraction")
    match = MEASUREMENTS.index("reference_double_support_match_fraction")
    air = MEASUREMENTS.index("air_time_credit_s")
    sums[:, 0, reference] = [50, 2, 0]
    sums[:, 0, match] = [10, 1, 0]
    sums[:, 0, air] = [3.2, 0.1, 0]
    groups, episodes = summarize(sums, counts)
    assert groups["all"]["reference_double_support_fraction"]["mean"] == pytest.approx(0.2)
    assert groups["all"]["reference_double_support_match_fraction"]["mean"] == pytest.approx(0.35)
    assert groups["all"]["reference_double_support_match_fraction"]["episode_count"] == 2
    assert episodes["all"]["reference_double_support_match_fraction"] == [0.2, 0.5, None]
    assert groups["all"]["air_time_credit_s"]["mean"] == pytest.approx(1.1)
    assert episodes["all"]["air_time_credit_s"] == [3.2, 0.1, 0]
    assert groups["walking"]["reference_double_support_match_fraction"]["mean"] is None
    json.dumps({"groups": groups, "per_episode": episodes}, allow_nan=False)


def test_selection_requires_complete_finite_surviving_suite():
    conditions = [
        {
            "episodes": 128,
            "fall_count": 0,
            "nonfinite_count": 0,
            "transitions": transition,
            "per_episode": {"walking": {"xy_error_m_s": [0.03] * 128}},
        }
        for _, _, transition in CONDITIONS
    ]
    report = {
        "conditions": conditions,
        "normalization_scale": 0.824,
        "froude_velocity_m_s": 1.4,
    }
    assert selection_summary(report)["eligible"]
    conditions[0]["nonfinite_count"] = 1
    assert not selection_summary(report)["eligible"]
    conditions[0]["nonfinite_count"] = 0
    conditions[0]["fall_count"] = 20
    assert not selection_summary(report)["eligible"]
    assert not selection_summary({**report, "conditions": conditions[:2]})["eligible"]


def test_heading_experiment_selects_direction_error_without_changing_body_metric():
    conditions = [
        {"episodes": 1, "fall_count": 0, "nonfinite_count": 0,
         "transitions": transition, "per_episode": {"walking": {
             "xy_error_m_s": [.02], "reference_xy_error_m_s": [.08],
             "heading_error_abs_rad": [.5],
         }}} for _, _, transition in CONDITIONS
    ]
    report = {"conditions": conditions, "normalization_scale": .8, "froude_velocity_m_s": 1.4}
    original = selection_summary(report)
    feedback = selection_summary(report, "paper_reference_xy_error")
    assert original["selection_error_m_s"] == pytest.approx(.02)
    assert feedback["selection_error_m_s"] == pytest.approx(.08)
    assert feedback["walking_xy_error_m_s"] == pytest.approx(.02)
    assert feedback["walking_reference_xy_error_TB_equivalent_m_s"] == pytest.approx(.1)
    assert feedback["walking_heading_error_abs_rad"] == pytest.approx(.5)
    assert feedback["eligible"]


def test_walk_stop_continuation_preserves_parent_mapping_and_timing():
    parent = load_training_config(CONFIG.with_name("ppo_walking_pitch10.yaml"))
    candidate = load_training_config(CONFIG.with_name("ppo_walking_pitch10_stop.yaml"))
    assert candidate.ppo == parent.ppo
    assert candidate.ppo.num_timesteps == 200_000_000
    assert candidate.network == parent.network
    assert candidate.checkpoints.save_every_evaluation
    assert candidate.checkpoints.selection_metric == "paper_walk_stop"
    assert candidate.environment == replace(
        parent.environment, rewards=replace(parent.environment.rewards, stand_still=3.0)
    )
    assert candidate.environment.walking_torso_pitch_rad == pytest.approx(
        np.deg2rad(10)
    )


def test_phase_continuation_changes_only_actor_phase_at_rest():
    parent = load_training_config(CONFIG.with_name("ppo_walking_pitch10_stop.yaml"))
    candidate = load_training_config(CONFIG.with_name("ppo_walking_pitch10_phase.yaml"))
    assert not parent.environment.zero_phase_at_rest
    assert candidate.environment == replace(parent.environment, zero_phase_at_rest=True)
    assert candidate.ppo == parent.ppo
    assert candidate.network == parent.network
    assert candidate.checkpoints == parent.checkpoints


def test_batched_phase_at_stop_and_immediate_turn_restart():
    from brax.envs.base import State

    critic = jp.asarray([[0., 1.], [1., 0.]])
    history = jp.arange(16).reshape(2, 8).astype(jp.float32)
    obs = {"state": history, "privileged_state": history.at[:, :2].set(critic)}
    state = State(None, obs, jp.zeros(2), jp.zeros(2), {}, {})
    commands = jp.asarray([[0., 0., 0.], [0., 0., -0.2]])
    legacy = set_command(state, commands, 0.8)
    np.testing.assert_array_equal(legacy.obs["state"][:, :2], history[:, :2])
    for command in (commands, commands[::-1]):
        state = set_command(state, command, 0.8, zero_phase_at_rest=True)
        expected = jp.where(command[:, 2:] == 0., 0., critic)
        np.testing.assert_array_equal(state.obs["state"][:, :2], expected)
        np.testing.assert_array_equal(state.obs["privileged_state"][:, :2], critic)
        np.testing.assert_array_equal(state.obs["state"][:, 5:], history[:, 5:])


def test_settled_window_excludes_initial_stance_and_both_stop_transients():
    scale = load_training_config(
        CONFIG.with_name("ppo_walking_pitch10_stop.yaml")
    ).environment.normalization_scale
    steps = jp.arange(round(1000 * scale))
    target = jp.asarray([0.06 * scale, 0.0])
    groups = jax.vmap(lambda i: command_and_groups(i, target, True, scale)[1])(steps)
    b, c, d, window = (round(t * scale) for t in (450, 600, 850, 25))
    settled = groups[:, GROUPS.index("settled")]
    np.testing.assert_array_equal(
        settled, ((steps >= b + window) & (steps < c)) | (steps >= d + window)
    )
    assert not jp.any(settled & groups[:, GROUPS.index("stop")])


def test_restart_speed_uses_one_complete_second_after_the_second_start():
    scale = load_training_config(
        CONFIG.with_name("ppo_walking_pitch10_phase.yaml")
    ).environment.normalization_scale
    steps = jp.arange(round(1000 * scale))
    forward = jp.asarray([0.06 * scale, 0.0])
    restart = GROUPS.index("restart_1s")
    for target, transitions in ((forward, True), (forward, False), (jp.zeros(2), True)):
        masks = jax.vmap(lambda i: command_and_groups(i, target, transitions, scale)[1])(steps)
        expected = np.arange(498, 548) if transitions and target[0] else []
        np.testing.assert_array_equal(np.flatnonzero(masks[:, restart]), expected)

    counts = np.zeros((3, len(GROUPS)), dtype=int)
    sums = np.zeros((3, len(GROUPS), len(MEASUREMENTS)))
    counts[:, restart] = [50, 49, 0]
    sums[:, restart, MEASUREMENTS.index("reference_velocity_x_m_s")] = [-0.5, 4.9, 0]
    groups, episodes = summarize(sums, counts)
    assert groups["restart_1s"]["episode_count"] == 1
    assert groups["restart_1s"]["sample_count"] == 50
    assert groups["restart_1s"]["reference_velocity_x_m_s"]["mean"] == pytest.approx(-0.01)
    assert episodes["restart_1s"]["reference_velocity_x_m_s"] == [-0.01, None, None]


def test_walk_stop_selection_rejects_marching_at_rest_and_preserves_xy_ranking():
    scale = 0.8306033601851704
    conditions = []
    for name, target, transition in WALK_STOP_CONDITIONS:
        special = name == "forward_006"
        group = {
            "reference_velocity_x_m_s": {"mean": 0.05},
            "reference_xy_error_m_s": {"mean": 0.009},
            "torso_pitch_rad": {"mean": 0.16},
            "heading_error_abs_rad": {"mean": 0.06},
            "double_support_fraction": {"mean": 0.9},
        }
        conditions.append(
            dict(
                name=name,
                episodes=128,
                fall_count=0,
                nonfinite_count=0,
                transitions=transition,
                command_xy_m_s=(np.asarray(target) * scale).tolist(),
                groups={k: copy.deepcopy(group) for k in GROUPS},
                per_episode={
                    "walking": {
                        "xy_error_m_s": [0.03],
                        "heading_error_abs_rad": [0.06],
                        "reference_xy_error_m_s": [
                            None if name == "standing" else 0.09 if special else 0.03
                        ],
                    }
                },
            )
        )
    report = dict(
        conditions=conditions, normalization_scale=scale, froude_velocity_m_s=1.4
    )
    summary = selection_summary(report, "paper_walk_stop")
    assert summary["eligible"] and summary["selection_failures"] == []
    assert summary["selection_error_m_s"] == pytest.approx(0.03)
    assert summary["episodes"] == 17 * 128
    challenge = dict(
        episodes=128,
        recovered_count=113,
        completed_count=116,
        nonfinite_count=0,
        force_n=5.75,
    )
    paired = dict(
        report,
        recovery=challenge,
        control=dict(challenge, recovered_count=128, completed_count=128, force_n=0.0),
    )
    recovery = selection_summary(paired, "paper_recovery")
    assert recovery["eligible"] and recovery["recovered_count"] == 113
    assert recovery["control_success_count"] == 128
    assert not selection_summary(report, "paper_recovery")["eligible"]
    assert not selection_summary(
        dict(paired, control=dict(challenge, episodes=127)), "paper_recovery"
    )["eligible"]
    assert not selection_summary(
        dict(paired, recovery=dict(challenge, nonfinite_count=1)), "paper_recovery"
    )["eligible"]
    restart_case = next(c for c in conditions if c["name"] == "forward_006_transitions")
    restart_case["groups"]["restart_1s"]["reference_velocity_x_m_s"]["mean"] = -0.01
    restart_case["groups"]["restart_1s"]["episode_count"] = 127
    diagnostic = selection_summary(report, "paper_walk_stop")
    assert diagnostic["forward_006_restart_1s_velocity_m_s"] == -0.01
    assert diagnostic["forward_006_restart_1s_episodes"] == 127
    assert diagnostic["eligible"] and diagnostic["selection_error_m_s"] == summary["selection_error_m_s"]
    del restart_case["groups"]["restart_1s"]
    assert selection_summary(report, "paper_walk_stop")["eligible"]
    for name, group, key, value in [
        ("standing", "standing", "double_support_fraction", 0.05),
        ("left_transitions", "settled", "double_support_fraction", 0.5),
        ("forward_006_transitions", "settled", "reference_xy_error_m_s", 0.03),
        ("forward_006", "walking", "reference_velocity_x_m_s", 0.0),
        ("forward_006", "walking", "torso_pitch_rad", -0.1),
        ("forward_006", "walking", "heading_error_abs_rad", 0.14),
        ("forward_transitions", "settled", "reference_xy_error_m_s", None),
    ]:
        changed = copy.deepcopy(report)
        case = next(c for c in changed["conditions"] if c["name"] == name)
        case["groups"][group][key]["mean"] = value
        rejected = selection_summary(changed, "paper_walk_stop")
        assert not rejected["eligible"] and rejected["selection_failures"]
    assert not selection_summary(
        dict(report, conditions=conditions[:-2]), "paper_walk_stop"
    )["eligible"]
