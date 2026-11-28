"""ONNX export agrees with the actual Brax inference and normalization code."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wr2.tools.export_policy import write_onnx


@pytest.mark.parametrize("normalized", [False, True])
def test_onnx_matches_native_deterministic_tanh_actor(normalized, tmp_path):
    import jax
    import jax.numpy as jp
    import onnxruntime as ort
    from brax.training import types
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks
    from wr2.locomotion.configs import load_training_config
    from wr2.locomotion.ppo import make_network_factory

    config = load_training_config(
        Path(__file__).resolve().parents[1]
        / "wr2/locomotion/configs/ppo_walking_cad20261127.yaml"
    )
    config = replace(config, ppo=replace(config.ppo, normalize_observations=normalized))
    contract = SimpleNamespace(observation_size=1005, active_indices=tuple(range(12)))
    stats = running_statistics.init_state({"state": jp.zeros(1005)}).replace(
        mean={"state": jp.linspace(-0.5, 0.5, 1005)},
        std={"state": jp.linspace(0.5, 2, 1005)},
    )
    preprocess = (
        running_statistics.normalize
        if normalized
        else types.identity_observation_preprocessor
    )
    network = make_network_factory(config.network)(
        {"state": 1005, "privileged_state": 1521},
        12,
        preprocess_observations_fn=preprocess,
    )
    params = (stats, network.policy_network.init(jax.random.PRNGKey(12)))
    native = jax.jit(networks.make_inference_fn(network)(params, deterministic=True))
    path = tmp_path / "actor.onnx"
    write_onnx(path, params, config, contract)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    inputs = np.random.default_rng(22102).normal(size=(12, 1005)).astype(np.float32)
    inputs[0] = 0
    inputs[-1] *= 10  # Preserve tanh at saturation as well as near zero.
    expected = np.asarray(
        native({"state": jp.asarray(inputs)}, jax.random.PRNGKey(0))[0]
    )
    actual = np.concatenate(
        [session.run(["action"], {"observation": x[None]})[0] for x in inputs]
    )
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    assert np.max(abs(actual)) <= 1
