"""Check attribution against native Brax, including clipping and termination."""

from dataclasses import replace
from functools import partial
from importlib import metadata
import json
import pickle
from types import SimpleNamespace

import jax
import jax.numpy as jp
import numpy as np
import pytest
from brax.training import types
from brax.training.acme import running_statistics
from brax.training.agents.ppo import losses, networks

from wr2.locomotion.ppo_diagnostics import (
    make_actor_attribution,
    clipped_component_losses,
    group_rewards,
    split_advantages,
    gaussian_kl_old_to_new,
    reference_frequency_amplitude,
)


def test_common_gaussian_kl_has_analytic_values_and_no_optimizer_role():
    mean = jp.zeros((3, 1))
    std = jp.ones((3, 1))
    shifted = jp.array([[0.0], [1.0], [0.0]])
    changed_std = jp.array([[1.0], [1.0], [2.0]])
    result = gaussian_kl_old_to_new(mean, std, shifted, changed_std)
    np.testing.assert_allclose(result, [0.0, 0.5, np.log(2) - 0.375], atol=1e-7)
    np.testing.assert_array_equal(
        gaussian_kl_old_to_new(mean, std, mean, std), jp.zeros(3)
    )


def test_first_minibatch_checks_inputs_and_cancellation_scale():
    from wr2.tools.diagnose_ppo import check_first_minibatch

    indices, rng = np.array([2, 0]), np.array([1, 7], dtype=np.uint32)
    audit = {
        "native_metrics": {"policy_loss": np.float32(1.840554e-5), "v_loss": .02},
        "policy_surrogate_abs_mean": .75,
    }
    update = {
        "native_first_minibatch_metrics": {
            "policy_loss": np.float32(1.707636e-5), "v_loss": .02
        },
        "first_minibatch_indices": indices,
        "first_minibatch_rng": rng,
    }
    result = check_first_minibatch(audit, update, indices, rng)
    assert 1e-6 < result["policy_loss"]["absolute_error"] < 2e-6
    np.testing.assert_allclose(result["policy_loss"]["allowed_error"], 8.5e-6)
    # Reject wrong inputs even if the scalar metrics are indistinguishable.
    with pytest.raises(AssertionError):
        check_first_minibatch(audit, update, indices[::-1], rng)
    with pytest.raises(AssertionError):
        check_first_minibatch(audit, update, indices, rng + 1)
    # Cancellation allowance is restricted to the signed surrogate losses.
    with pytest.raises(AssertionError, match="metric v_loss"):
        check_first_minibatch(
            {**audit, "native_metrics": {"policy_loss": 1.840554e-5, "v_loss": .020002}},
            update, indices, rng,
        )
    with pytest.raises(AssertionError, match="metric policy_loss"):
        check_first_minibatch(
            {**audit, "native_metrics": {"policy_loss": .001, "v_loss": .02}},
            update, indices, rng,
        )


def test_gpu_matrix_gap_uses_strict_float32_reference():
    from wr2.tools.diagnose_ppo import reconstruction_verified

    # Exact failed GPU replay: even the native head's own VJP has this gap at
    # DEFAULT/HIGH, while the Float32 highest reference reconstructs tightly.
    native = dict(
        gradient_relative_error=2.4978004512377083e-4,
        native_head_backprop_relative_error=2.491352497600019e-4,
        output_gradient_relative_error=7.593922676117791e-8,
        advantage_max_error=8.881784197001252e-16,
        reward_max_error=9.5367431640625e-7,
    )
    reference = {
        **native,
        "gradient_relative_error": 5.152364224159101e-7,
        "native_head_backprop_relative_error": 5.075092985862284e-7,
        "output_gradient_relative_error": 7.245428027758189e-8,
    }
    assert reconstruction_verified(native, reference)
    assert not reconstruction_verified(native, native)
    # Preserve the numerical gates; do not accept corrupted component outputs
    # or parameter reconstruction, even when the other reference passes.
    assert not reconstruction_verified(
        {**native, "output_gradient_relative_error": 1e-3}, reference
    )
    assert not reconstruction_verified(
        native, {**reference, "gradient_relative_error": 1e-3}
    )
    assert not reconstruction_verified(
        native, {**reference, "output_gradient_relative_error": 1e-3}
    )
    assert not reconstruction_verified(
        {**native, "advantage_max_error": 1e-2}, reference
    )
    assert not reconstruction_verified({**native, "reward_max_error": 1e-2}, reference)
    assert not reconstruction_verified(
        native, {**reference, "gradient_relative_error": float("nan")}
    )


def test_grouping_keeps_weighted_reward_units_and_unknown_terms():
    rewards = {
        "lin_vel_xy": jp.array([0.1, 0.2]),
        "feet_air_time": jp.array([1.0, 0.0]),
        "collision": jp.array([-0.01, -0.02]),
        "new_term": jp.array([0.03, 0.04]),
    }
    grouped = group_rewards(rewards)
    np.testing.assert_allclose(grouped.sum(axis=-1), sum(rewards.values()))
    np.testing.assert_allclose(grouped[:, 0], rewards["lin_vel_xy"])
    np.testing.assert_allclose(grouped[:, 4], rewards["feet_air_time"])


@pytest.mark.parametrize("normalize", [False, True])
def test_advantages_reconstruct_with_bootstrap_falls_and_timeouts(normalize):
    rewards = jax.random.normal(jax.random.PRNGKey(0), (6, 7, 4))
    values = jax.random.normal(jax.random.PRNGKey(1), (7, 4))
    bootstrap = jp.arange(4.0)
    truncation = jp.zeros((7, 4)).at[3, 0].set(1).at[-1, 1].set(1)
    termination = jp.zeros((7, 4)).at[4, 2].set(1)
    parts, total = split_advantages(
        rewards,
        values,
        bootstrap,
        truncation,
        termination,
        discount=0.97,
        lambda_=0.95,
        normalize=normalize,
    )
    np.testing.assert_allclose(parts.sum(axis=0), total, atol=2e-6)


def test_clipping_uses_total_advantage_for_opposing_components():
    # Include exact clip boundaries and zero-advantage ties.
    ratios = jp.array([[0.6, 0.8, 1.0, 1.2, 1.4, 1.4]])
    parts = jp.stack([jp.full_like(ratios, 2), jp.array([[-1.0, -3, -1, -3, -1, -2]])])
    total = parts.sum(axis=0)
    old = jp.zeros_like(ratios)

    def native(log_ratio):
        ratio = jp.exp(log_ratio)
        return -jp.mean(jp.minimum(ratio * total, jp.clip(ratio, 0.8, 1.2) * total))

    def attributed(log_ratio):
        return clipped_component_losses(log_ratio, old, parts, total, 0.2).sum()

    np.testing.assert_allclose(
        attributed(jp.log(ratios)), native(jp.log(ratios)), atol=1e-6
    )
    np.testing.assert_allclose(
        jax.grad(attributed)(jp.log(ratios)),
        jax.grad(native)(jp.log(ratios)),
        atol=1e-7,
    )


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("phase_aligned", [False, True])
def test_full_actor_gradient_matches_native_ppo(normalize, phase_aligned):
    # The same test can run under the TB fork's separate privileged-observation API.
    tb = "privileged_observation" in types.Transition._fields
    net_kwargs = dict(policy_hidden_layer_sizes=(8,), value_hidden_layer_sizes=(8,))
    if tb:
        nets = networks.make_ppo_networks(4, 6, 2, **net_kwargs)
    else:
        nets = networks.make_ppo_networks(
            {"state": 4, "privileged_state": 6},
            2,
            policy_obs_key="state",
            value_obs_key="privileged_state",
            distribution_type="tanh_normal",
            **net_kwargs,
        )
    params = losses.PPONetworkParams(
        policy=nets.policy_network.init(jax.random.PRNGKey(0)),
        value=nets.value_network.init(jax.random.PRNGKey(1)),
    )
    obs = jax.random.normal(jax.random.PRNGKey(2), (4, 7, 4))
    privileged = jax.random.normal(jax.random.PRNGKey(3), (4, 7, 6))
    observation = obs if tb else {"state": obs, "privileged_state": privileged}
    normalizer = running_statistics.init_state(
        jp.zeros(4) if tb else {"state": jp.zeros(4), "privileged_state": jp.zeros(6)}
    )
    logits = nets.policy_network.apply(normalizer, params.policy, observation)
    dist = nets.parametric_action_distribution
    raw = dist.sample_no_postprocessing(logits, jax.random.PRNGKey(4))
    # Deliberately include clipped and unclipped samples.
    old_prob = dist.log_prob(logits, raw) - jp.log(
        jp.linspace(0.6, 1.4, 28).reshape(4, 7)
    )
    components = jax.random.normal(jax.random.PRNGKey(5), (4, 7, 6)) * 0.1
    extras = {
        "state_extras": {
            "truncation": jp.zeros((4, 7)).at[0, -1].set(1),
            "reward_components": components,
            "trace": {
                "command_tb": jp.broadcast_to(jp.array([0.1, 0.0, 0.0]), (4, 7, 3)),
                "reference_hip_pitch_rad": jp.broadcast_to(jp.stack([
                    jp.sin(jp.arange(7)), jp.cos(jp.arange(7)),
                ], axis=-1), (4, 7, 2)),
                "phase": jp.broadcast_to(jp.arange(7) / 7, (4, 7)),
            },
        },
        "policy_extras": {
            "raw_action": raw,
            "log_prob": old_prob,
            "distribution_params": logits,
        },
    }
    data_kwargs = dict(
        observation=observation,
        next_observation=observation,
        action=dist.postprocess(raw),
        reward=components.sum(axis=-1),
        discount=jp.ones((4, 7)).at[1, 3].set(0),
        extras=extras,
    )
    if tb:
        data_kwargs.update(
            privileged_observation=privileged, next_privileged_observation=privileged
        )
    data = types.Transition(**data_kwargs)
    settings = dict(
        entropy_cost=0.0005,
        discounting=0.97,
        gae_lambda=0.95,
        clipping_epsilon=0.2,
        normalize_advantage=normalize,
    )
    result = make_actor_attribution(nets, settings, (0, 1), (-1, 1), reference_frequency=phase_aligned)(
        params, normalizer, data, jax.random.PRNGKey(6)
    )
    assert float(result["gradient_relative_error"]) < 1e-5
    assert float(result["advantage_max_error"]) < 1e-5
    assert float(result["reward_max_error"]) < 1e-6
    native_vloss = result["native_metrics"]["v_loss"]
    np.testing.assert_allclose(
        jp.mean((result["value_target"] - result["value_prediction"]) ** 2) * 0.25,
        native_vloss,
        rtol=1e-6,
        atol=1e-7,
    )
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(result))


def test_contact_group_separates_timing_without_losing_reward_terms():
    rewards = {"feet_contact": jp.array([.04, .02]),
               "feet_air_time": jp.array([2., 0.]), "collision": jp.array([-.02, 0.])}
    original = group_rewards(rewards)
    phase = group_rewards(rewards, include_contact=True)
    assert phase.shape == (2, 7)
    np.testing.assert_array_equal(phase[:, 4], rewards["feet_contact"])
    np.testing.assert_array_equal(phase[:, -1], rewards["collision"])
    np.testing.assert_allclose(phase.sum(axis=-1), original.sum(axis=-1), atol=1e-7)


def test_reference_frequency_amplitude_allows_offset_and_lag():
    phase = jp.broadcast_to(jp.arange(32) / 32, (2, 32))
    mask = jp.ones_like(phase, dtype=bool)

    def motion(weights):
        targets = jp.stack([weights[0] * jp.sin(2 * jp.pi * phase) + weights[1] * jp.cos(2 * jp.pi * phase) + 7,
                            4 * jp.sin(2 * jp.pi * phase + .7) - 5], axis=-1)
        return reference_frequency_amplitude(targets, phase, mask)

    np.testing.assert_allclose(motion(jp.array([2., 3.])), [np.sqrt(13), 4.], atol=1e-6)
    derivative = jax.jacrev(motion)(jp.array([2., 3.]))
    np.testing.assert_allclose(derivative, [[2/np.sqrt(13), 3/np.sqrt(13)], [0., 0.]], atol=1e-6)
    targets = jp.stack([2 * jp.sin(2 * jp.pi * phase) + 3 * jp.cos(2 * jp.pi * phase),
                        4 * jp.sin(2 * jp.pi * phase + .7)], axis=-1)
    np.testing.assert_allclose(reference_frequency_amplitude(targets + 100, phase + .31, mask),
                               [np.sqrt(13), 4.], atol=1e-5)


def test_phase_response_rotates_history_and_preserves_other_inputs():
    from wr2.tools.diagnose_ppo import actor_phase_response

    def apply(_, params, obs):
        state = obs["state"]
        return jp.stack([state[..., 0] + state[..., 5],
                         state[..., 2] + obs["privileged_state"][..., 0]], axis=-1)

    nets = SimpleNamespace(policy_network=SimpleNamespace(apply=apply),
        parametric_action_distribution=SimpleNamespace(mode=lambda x: x))
    state = jp.broadcast_to(jp.array([1., 0., 3., 4., 0., 1., 5., 6.]), (2, 3, 8))
    observation = {"state": state, "privileged_state": jp.ones((2, 3, 4))}
    result = actor_phase_response(nets, None, None, observation, 2)
    assert result["samples"] == 6
    np.testing.assert_allclose(result["results"][2]["per_joint_mean_abs_change_deg"],
        [np.rad2deg(1.), 0.], atol=1e-5)
    np.testing.assert_array_equal(observation["state"], state)
    np.testing.assert_array_equal(observation["privileged_state"], jp.ones((2, 3, 4)))
    with pytest.raises(ValueError, match="complete actor history"):
        actor_phase_response(nets, None, None, {**observation,"state":jp.zeros_like(state)},2)


@pytest.mark.parametrize("amplitude", [0.01, 0.0001])
def test_small_native_advantages_do_not_lose_component_gradient_cancellation(amplitude):
    """Accurate critic, nearly steady reward: the old FP32 split fails here.

    Before the fix these cases produced relative gradient errors .00056/.053
    on CPU despite a scalar-reward regrouping error of only 5.96e-8.
    """
    tb = "privileged_observation" in types.Transition._fields
    kwargs = dict(policy_hidden_layer_sizes=(8,), value_hidden_layer_sizes=(8,))
    if tb:
        nets = networks.make_ppo_networks(4, 6, 2, **kwargs)
    else:
        nets = networks.make_ppo_networks(
            {"state": 4, "privileged_state": 6},
            2,
            policy_obs_key="state",
            value_obs_key="privileged_state",
            distribution_type="tanh_normal",
            **kwargs,
        )

    def constant_value(normalizer, parameter, observation):
        array = observation if tb else observation["privileged_state"]
        return jp.ones(array.shape[:-1], array.dtype) * parameter

    nets = replace(
        nets, value_network=replace(nets.value_network, apply=constant_value)
    )
    params = losses.PPONetworkParams(
        policy=nets.policy_network.init(jax.random.PRNGKey(1)), value=jp.array(20.0)
    )
    batch, time = 256, 20
    obs = jax.random.normal(jax.random.PRNGKey(2), (batch, time, 4))
    privileged = jp.zeros((batch, time, 6))
    observation = obs if tb else {"state": obs, "privileged_state": privileged}
    normalizer = running_statistics.init_state(
        jp.zeros(4) if tb else {"state": jp.zeros(4), "privileged_state": jp.zeros(6)}
    )
    logits = nets.policy_network.apply(normalizer, params.policy, observation)
    distribution = nets.parametric_action_distribution
    raw = distribution.sample_no_postprocessing(logits, jax.random.PRNGKey(3))
    reward = 0.6 + amplitude * jax.random.normal(jax.random.PRNGKey(4), (batch, time))
    groups = jp.stack(
        [jp.full_like(reward, value) for value in (0.1, 0.08, 0.12, -0.04, 0.02)]
        + [reward - 0.28],
        axis=-1,
    )
    extras = {
        "state_extras": {
            "truncation": jp.zeros_like(reward),
            "reward_components": groups,
            "trace": {
                "command_tb": jp.broadcast_to(
                    jp.array([0.1, 0.0, 0.0]), (batch, time, 3)
                )
            },
        },
        "policy_extras": {
            "raw_action": raw,
            "log_prob": distribution.log_prob(logits, raw),
            "distribution_params": logits,
        },
    }
    kwargs = dict(
        observation=observation,
        next_observation=observation,
        action=distribution.postprocess(raw),
        reward=reward,
        discount=jp.ones_like(reward),
        extras=extras,
    )
    if tb:
        kwargs.update(
            privileged_observation=privileged, next_privileged_observation=privileged
        )
    data = types.Transition(**kwargs)
    settings = dict(
        entropy_cost=0.0005,
        discounting=0.97,
        gae_lambda=0.95,
        clipping_epsilon=0.2,
        normalize_advantage=True,
    )
    rng = jax.random.PRNGKey(5)
    previous_x64 = jax.config.jax_enable_x64
    audit = make_actor_attribution(nets, settings, (0, 1), (-1, 1))(
        params, normalizer, data, rng
    )
    assert jax.config.jax_enable_x64 == previous_x64
    assert float(audit["gradient_relative_error"]) < 1e-5
    assert float(audit["advantage_max_error"]) < 1e-9
    # The original native loss and entropy draw must still be float32-identical.
    _, native = jax.jit(partial(losses.compute_ppo_loss, ppo_network=nets, **settings))(
        params, normalizer, data, rng
    )
    for name in ("total_loss", "policy_loss", "v_loss", "entropy_loss"):
        np.testing.assert_allclose(
            audit["native_metrics"][name], native[name], rtol=1e-6, atol=1e-7
        )


@pytest.mark.skipif(
    "privileged_observation" in types.Transition._fields,
    reason="WR2 driver uses modern Brax",
)
@pytest.mark.parametrize("randomized", [False, True])
def test_driver_checks_the_same_minibatch_used_by_native_adam(
    tmp_path, monkeypatch, randomized
):
    from brax.envs.base import Env, State
    from flax import struct
    from wr2.tools import diagnose_ppo as driver

    @struct.dataclass
    class Coefficients:
        scale: object

    class EnvWithRewards(Env):
        config = SimpleNamespace(episode_length=20)
        dt = 0.02
        action_size = 2
        backend = "generalized"
        observation_size = {"state": 4, "privileged_state": 6}
        sys = Coefficients(jp.array(1.0))

        def reset(self, key):
            return State(
                None,
                {"state": jp.zeros(4), "privileged_state": jp.zeros(6)},
                jp.zeros(()),
                jp.zeros(()),
                {"leg_motor_pos": jp.zeros(())},
                {"tick": jp.zeros((), dtype=jp.int32)},
            )

        def step(self, state, action):
            reward = -jp.mean((action - 0.2) ** 2) * self.sys.scale
            # Exercise the native TB step's in-place info-dict updates.
            state.info["tick"] = state.info["tick"] + 1
            return state.replace(
                obs={
                    name: value.at[0].set(action.mean())
                    for name, value in state.obs.items()
                },
                reward=reward,
                metrics={"leg_motor_pos": reward},
                info=state.info,
            )

    env = EnvWithRewards()
    factory = partial(
        networks.make_ppo_networks,
        policy_hidden_layer_sizes=(8,),
        value_hidden_layer_sizes=(8,),
        policy_obs_key="state",
        value_obs_key="privileged_state",
        distribution_type="tanh_normal",
    )
    nets = factory({"state": 4, "privileged_state": 6}, action_size=2)
    saved = (
        running_statistics.init_state(env.reset(None).obs),
        nets.policy_network.init(jax.random.PRNGKey(0)),
        nets.value_network.init(jax.random.PRNGKey(1)),
    )

    def trace(before, after, command, contact, step):
        return {
            "command_tb": command,
            "phase": jp.mod(step / 30, 1),
            "velocity_tb": jp.zeros(2),
            "yaw_rate_tb": jp.zeros(()),
            "landed": jp.zeros(2, dtype=bool),
            "contact": contact,
            "landing_lead_tb_m": jp.zeros(2),
            "actual_hip_pitch_rad": jp.zeros(2),
            "reference_hip_pitch_rad": jp.zeros(2),
            "before_tick": before.info["tick"],
            "after_tick": after.info["tick"],
        }

    context = SimpleNamespace(
        env=env,
        hips=(0, 1),
        signs=(-1, 1),
        home=np.zeros(2),
        scale=1.0,
        factory=factory,
        trace=trace,
        randomizer=(lambda system, rng: (Coefficients(jp.ones(4)), Coefficients(0)))
        if randomized
        else None,
        reward=lambda state: state.metrics,
        command=lambda state: jp.array([0.1, 0.0, 0.0]),
        contact=lambda state: jp.ones(2, dtype=bool),
        step=lambda state: state.info["tick"],
        settings=dict(
            entropy_cost=0.0005,
            discounting=0.97,
            gae_lambda=0.95,
            clipping_epsilon=0.2,
            normalize_advantage=True,
            vf_coefficient=0.5,
        ),
        learning_rate=1e-4,
        epochs=4,
        minibatches=4,
        unroll=20,
        batch_size=1,
        loader=lambda step, networks: saved,
        checkpoint_steps=[80],
        source={},
    )
    monkeypatch.setattr(driver, "load_wr2", lambda run_dir, count: context)
    (tmp_path / "run_config.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "xla_flags": "",
                    "jax_default_matmul_precision": None,
                    "packages": {
                        name: metadata.version(name)
                        for name in (
                            "brax",
                            "jax",
                            "jaxlib",
                            "mujoco",
                            "mujoco-mjx",
                            "flax",
                            "optax",
                        )
                    },
                }
            }
        )
    )
    output = tmp_path / "diagnostic"
    args = SimpleNamespace(
        run_dir=tmp_path,
        output=output,
        tb_root=None,
        allow_cpu=True,
        seed=22103,
        num_envs=4,
        warmup_steps=8,
        batches=1,
        checkpoint_steps=None,
    )
    driver.run(args)
    result = json.loads((output / "summary.json").read_text())
    assert result["verified_batches"] == 1
    row = result["results"][0]
    assert row["gradient_relative_error"] < 5e-5
    before = row["samples"]["all"]["hip_forward_target_mean_deg"]
    after = row["requests_after_fresh_adam_on_same_observations"]["all"][
        "hip_forward_target_mean_deg"
    ]
    assert not np.array_equal(before, after)
    assert not any("params" in path.name for path in output.iterdir())
    assert "first_minibatch_metric_comparison" in row
    with np.load(output / "80_batch0.npz") as saved_data:
        np.testing.assert_array_equal(
            saved_data["after_tick"] - saved_data["before_tick"], 1
        )
        assert saved_data["new_std"].shape == saved_data["std"].shape
        assert saved_data["audit_value_prediction"].shape == (1, 20)
        assert saved_data["audit_value_target"].shape == (1, 20)
        assert np.isfinite(saved_data["probe_gaussian_kl_old_to_new"]).all()
        np.testing.assert_allclose(
            row["probe_gaussian_kl_old_to_new_mean"],
            saved_data["probe_gaussian_kl_old_to_new"].mean(),
        )
    if not randomized:
        check = driver.check_first_minibatch

        def wrong_minibatch(audit, update, indices, rng):
            update["first_minibatch_indices"] = update["first_minibatch_indices"] + 1
            return check(audit, update, indices, rng)

        monkeypatch.setattr(driver, "check_first_minibatch", wrong_minibatch)
        args.output = tmp_path / "failed_probe"
        with pytest.raises(RuntimeError, match="saved failed_minibatch.pkl"):
            driver.run(args)
        with (args.output / "failed_minibatch.pkl").open("rb") as stream:
            failed = pickle.load(stream)
        comparison = failed["first_minibatch_comparison"]
        assert "First-minibatch indices" in comparison["failure"]
        np.testing.assert_array_equal(
            comparison["probe_indices"], comparison["audit_indices"] + 1
        )
