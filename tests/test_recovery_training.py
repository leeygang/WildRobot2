"""Recovery continuation checks at the policy, physics and scoring boundaries."""

import copy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest
import yaml

from wr2.locomotion import recovery
from wr2.locomotion.configs import load_training_config, training_config_to_dict
from wr2.locomotion.domain_randomization import make_domain_randomizer
from wr2.locomotion.paper_evaluation import checkpoint_rank
from wr2.locomotion.walking_env import WR2WalkingEnv
from wr2.reference.paper_walk import PaperWalkReference

CONFIG = (
    Path(__file__).resolve().parents[1]
    / "wr2/locomotion/configs/ppo_walking_recovery.yaml"
)


def test_recovery_continuation_keeps_parent_network_and_budget(tmp_path):
    config = load_training_config(CONFIG)
    parent = load_training_config(CONFIG.with_name("ppo_walking_pitch10_phase.yaml"))
    assert config.network == parent.network
    assert config.ppo == parent.ppo
    assert config.ppo.num_timesteps == 200_000_000
    assert config.checkpoints.selection_metric == "paper_recovery"
    assert (
        config.environment.action_delay_steps
        == parent.environment.action_delay_steps
        == 1
    )
    assert (
        parent.environment.nominal_mass_kg == parent.environment.recovery_force_n == 0
    )
    saved = tmp_path / "training_config.yaml"
    saved.write_text(yaml.safe_dump(training_config_to_dict(config)))
    assert load_training_config(saved) == config


def test_pulses_follow_heading_ramp_across_resets_and_clear():
    config = load_training_config(CONFIG).environment
    keys = jax.random.split(jax.random.PRNGKey(42), 256)

    def sample(age, yaw):
        info = dict(
            step_count=0,
            reference_heading=yaw,
            recovery=dict(recovery.initial_recovery(), age=jp.int32(age)),
        )
        return jax.vmap(lambda k: recovery.disturbance(config, info, k))(keys)[0]

    early = sample(0, 0)
    late = sample(config.recovery_ramp_steps, jp.pi / 2)
    assert set(map(int, late["onset"])) == set(range(15, 45))
    assert np.all(late["age"] == config.recovery_ramp_steps + 1)
    np.testing.assert_allclose(
        late["force"], 4 * early["force"][:, ::-1] * jp.array([-1, 1]), atol=2e-6
    )
    strength = np.linalg.norm(late["force"], axis=1)
    assert 0 < (strength == 0).sum() < len(keys)
    assert 5 < strength.max() <= config.recovery_force_n
    assert (late["force"][:, 1] < -1).sum() > 75
    info = dict(
        reference_heading=0.0,
        recovery=dict(age=0, onset=15, force=jp.array([-4.0, 0.0])),
    )
    _, applied, recovering = jax.vmap(
        lambda i: recovery.disturbance(config, dict(info, step_count=i), keys[0])
    )(jp.arange(1, 125))
    np.testing.assert_array_equal(np.flatnonzero(applied[:, 0]) + 1, np.arange(15, 19))
    np.testing.assert_array_equal(np.flatnonzero(recovering) + 1, np.arange(19, 49))


def test_encoder_age_preserves_other_channels_and_sensor_noise():
    frame = jp.arange(67, dtype=jp.float32)
    ages = jp.linspace(0.0, 1.0, 21)
    previous, current = jp.arange(42) * 2.0, jp.arange(42) * 1.0
    result = recovery.delayed_encoders(frame, previous, current, ages)
    expected = np.asarray(frame).copy()
    expected[5:47] += np.tile(ages, 2) * np.asarray(previous - current)
    np.testing.assert_allclose(result, expected)


@pytest.fixture(scope="module")
def env():
    def reference(model, **kwargs):
        return PaperWalkReference(
            model,
            **kwargs,
            command_vectors=[
                [0.0, 0.0, 0.0],
                [0.06 * kwargs["normalization_scale"], 0.0, 0.0],
            ],
        )

    with patch("wr2.locomotion.walking_env.PaperWalkReference", reference):
        return WR2WalkingEnv(
            load_training_config(CONFIG).environment, add_observation_noise=False
        )


def test_mjx_torso_mass_offset_and_constants_match_native_mujoco(env):
    model = env.sys.mj_model
    assert model.body_mass.sum() == pytest.approx(2.34)
    config = env.config.randomization
    keys = jax.random.split(jax.random.PRNGKey(9), 3)
    batch, axes = make_domain_randomizer(config)(env.sys, keys)
    control, _ = make_domain_randomizer(
        replace(config, torso_com_x_offset_m=(0.0, 0.0))
    )(env.sys, keys)
    np.testing.assert_array_equal(control.body_mass, batch.body_mass)
    np.testing.assert_array_equal(control.body_inertia, batch.body_inertia)
    assert axes.body_ipos == axes.link.inertia.transform.pos == 0
    np.testing.assert_array_equal(
        batch.body_ipos[:, 1:], batch.link.inertia.transform.pos
    )
    offsets = (
        np.asarray(batch.body_ipos[:, model.body("torso").id, 0])
        - model.body("torso").ipos[0]
    )
    assert -0.04 <= min(offsets) < max(offsets) <= 0.02
    native = copy.copy(model)
    for i in range(len(keys)):
        for field in ("body_mass", "body_inertia", "body_ipos", "dof_armature"):
            getattr(native, field)[:] = getattr(batch, field)[i]
        mujoco.mj_setConst(native, mujoco.MjData(native))
        for field in ("body_invweight0", "dof_invweight0", "dof_M0", "actuator_acc0"):
            np.testing.assert_allclose(
                getattr(batch, field)[i], getattr(native, field), rtol=2e-6, atol=1e-7
            )


def test_tilted_reset_is_grounded_and_pulse_changes_mjx_dynamics(env):
    command = jp.array([0.06 * env.config.normalization_scale, 0.0, 0.0])
    state = jax.jit(env.reset)(jax.random.PRNGKey(17), command)
    assert state.obs["state"].shape == (1005,)
    assert state.obs["privileged_state"].shape == (1521,)
    assert env.action_size == 12
    model = env.sys.mj_model
    data = mujoco.MjData(model)
    data.qpos[:] = state.pipeline_state.q
    mujoco.mj_forward(model, data)
    lower = []
    for side in ("left", "right"):
        geom = model.geom(f"{side}_foot_collision")
        frame = data.geom(geom.id)
        lower.append(frame.xpos[2] - np.abs(frame.xmat.reshape(3, 3)[2]) @ geom.size)
    assert min(lower) == pytest.approx(0.0, abs=1e-6)

    step = jax.jit(env.step)

    def pulse(force):
        clock = dict(
            state.info["recovery"], onset=jp.int32(15), force=jp.array([force, 0.0])
        )
        info = dict(state.info, step_count=jp.int32(15), recovery=clock)
        return step(state.replace(info=info), env._home_action)

    pushed, control = pulse(-5.0), pulse(0.0)
    assert pushed.pipeline_state.qd[0] < control.pipeline_state.qd[0]
    assert pushed.pipeline_state.xfrc_applied[model.body("torso").id, 0] == -5.0
    assert pushed.metrics["paper_reward/recovery"] == 0
    for _ in range(4):
        pushed = step(pushed, env._home_action)
    assert pushed.info["step_count"] == 20
    np.testing.assert_array_equal(pushed.pipeline_state.xfrc_applied, 0.0)
    assert pushed.metrics["paper_reward/recovery"] > 0


def test_recovery_requires_sustained_walk_and_prefers_more_recoveries():
    report = recovery.challenge_summary(
        (
            [15, 16, 17, 18],
            [True, True, False, False],
            [False, False, False, True],
            [0.04, 0.0, 0.08, np.nan],
        ),
        0.83,
        5.75,
    )
    assert report["completed_count"] == 2
    assert report["nonfinite_count"] == 1
    assert report["recovered"] == [True, False, False, False]
    assert report["final_two_cycles_m_s"] == [0.04, 0.0, None, None]

    def rank(n, e):
        return checkpoint_rank(dict(recovered_count=n, selection_error_m_s=e))

    assert rank(10, 0.03) < rank(10, 0.04) < rank(9, 0.02)
