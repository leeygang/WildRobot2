"""Export a recorded Brax Paper run to a checked, standalone ONNX bundle."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from wr2.policies.bundle import (
    LAYOUT,
    ZERO_PHASE_LAYOUT,
    OnnxPolicy,
    PolicyBundle,
    PolicyContract,
    file_sha256,
)
from wr2.sim.robot import RobotDescription


def contract_from_run(run, *, zero_phase_at_rest=False):
    robot = RobotDescription.load(include_local_calibration=False)
    cfg, physics = run["training_config"]["environment"], run["physics"]
    if (
        cfg["recipe"] != "tb_paper"
        or run["training_config"]["ppo"]["backend"] != "brax"
    ):
        raise ValueError("Export currently requires a Brax Paper run")
    if physics["model_sha256"] != file_sha256(robot.directory / "wr2_mjx.xml"):
        raise ValueError(
            "Training model differs from the installed model; use its matching checkout"
        )
    if not np.isclose(
        physics["timestep_s"] * physics["control_substeps"], robot.control_period_s
    ):
        raise ValueError("Recorded control period differs from the installed robot")
    if cfg["randomize_gait_phase_on_reset"]:
        raise ValueError("Runtime requires a deterministic reset phase")
    actuator = run["actuator_model"]
    resolution = actuator["command_resolution_rad"]
    step_units = max(
        1,
        int(
            np.floor(
                actuator["training_target_speed_limit_rad_s"]
                * robot.control_period_s
                / resolution
            )
        ),
    )
    margin = robot.action.joint_limit_margin_rad
    bounds = [
        cfg[f"command_{axis}_range_{unit}"]
        for axis, unit in (("forward", "m_s"), ("lateral", "m_s"), ("yaw", "rad_s"))
    ]
    contract = PolicyContract(
        ZERO_PHASE_LAYOUT if zero_phase_at_rest or cfg.get("zero_phase_at_rest", False) else LAYOUT,
        robot.actuator_names,
        tuple(
            int(i) for i in robot.active_actuator_indices(tuple(cfg["active_groups"]))
        ),
        tuple(run["policy_home_motor_position_rad"]),
        tuple(run["policy_action_center_motor_position_rad"]),
        tuple(float(v) for v in robot.lower_limit_rad + margin),
        tuple(float(v) for v in robot.upper_limit_rad - margin),
        robot.control_period_s,
        cfg["normalization_scale"],
        cfg["gait_cycle_s"],
        robot.observation_history_frames,
        cfg["heading_observation"],
        cfg["action_delay_steps"],
        cfg["policy_action_scale_rad"],
        tuple(v[0] for v in bounds),
        tuple(v[1] for v in bounds),
        resolution,
        step_units * resolution,
        robot.imu_sensor_to_torso_quat_wxyz,
        actuator["software_temperature_shutdown_c"],
        tuple(actuator["operating_voltage_range_v"]),
        physics["model_sha256"],
    )
    contract.validate()
    return contract


def write_onnx(path, params, config, contract):
    """Translate the existing Flax dense weights; preserve deterministic tanh."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if (
        config.network.activation != "silu"
        or config.network.distribution_type != "tanh_normal"
    ):
        raise ValueError("Export requires the current SiLU/tanh-normal Paper actor")
    nodes, initializers = [], []

    def constant(name, value):
        initializers.append(
            numpy_helper.from_array(np.asarray(value, dtype=np.float32), name)
        )
        return name

    current = "observation"
    if config.ppo.normalize_observations:
        constant("obs_mean", params[0].mean["state"])
        constant("obs_std", params[0].std["state"])
        nodes.extend(
            [
                helper.make_node("Sub", [current, "obs_mean"], ["centered"]),
                helper.make_node("Div", ["centered", "obs_std"], ["normalized"]),
            ]
        )
        current = "normalized"
    layers = params[1]["params"]
    sizes = (
        *config.network.policy_hidden_layer_sizes,
        2 * len(contract.active_indices),
    )
    if set(layers) != {f"hidden_{i}" for i in range(len(sizes))}:
        raise ValueError("Unsupported actor parameter structure")
    previous_size = contract.observation_size
    for i, size in enumerate(sizes):
        layer = layers[f"hidden_{i}"]
        if layer["kernel"].shape != (previous_size, size) or layer["bias"].shape != (
            size,
        ):
            raise ValueError(
                "Actor parameter dimensions differ from the recorded contract"
            )
        weight, bias = (
            constant(f"weight_{i}", layer["kernel"]),
            constant(f"bias_{i}", layer["bias"]),
        )
        output = f"dense_{i}"
        nodes.append(helper.make_node("Gemm", [current, weight, bias], [output]))
        if i < len(sizes) - 1:
            nodes.extend(
                [
                    helper.make_node("Sigmoid", [output], [f"sigmoid_{i}"]),
                    helper.make_node("Mul", [output, f"sigmoid_{i}"], [f"silu_{i}"]),
                ]
            )
            output = f"silu_{i}"
        current, previous_size = output, size
    # The last dense layer holds [mean, std]; std is unused in deterministic inference.
    for name, value in (
        ("starts", [0]),
        ("ends", [len(contract.active_indices)]),
        ("axes", [1]),
    ):
        initializers.append(
            numpy_helper.from_array(np.asarray(value, dtype=np.int64), name)
        )
    nodes.extend(
        [
            helper.make_node("Slice", [current, "starts", "ends", "axes"], ["mean"]),
            helper.make_node("Tanh", ["mean"], ["action"]),
        ]
    )
    graph = helper.make_graph(
        nodes,
        "wr2_paper_actor",
        [
            helper.make_tensor_value_info(
                "observation", TensorProto.FLOAT, [1, contract.observation_size]
            )
        ],
        [
            helper.make_tensor_value_info(
                "action", TensorProto.FLOAT, [1, len(contract.active_indices)]
            )
        ],
        initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def export_policy(run_dir, checkpoint_path, output, *, zero_phase_at_rest=False):
    import jax
    import jax.numpy as jp
    from brax.io import model
    from brax.training import types
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import checkpoint, networks
    from wr2.locomotion.configs import load_training_config, training_config_to_dict
    from wr2.locomotion.ppo import make_network_factory

    run_dir, checkpoint_path, output = (
        Path(run_dir).resolve(),
        Path(checkpoint_path).resolve(),
        Path(output).resolve(),
    )
    if run_dir not in checkpoint_path.parents:
        raise ValueError("Checkpoint must belong to the recorded run directory")
    if output.exists():
        raise FileExistsError(output)
    run = json.loads((run_dir / "run_config.json").read_text())
    config = load_training_config(run_dir / "training_config.yaml")
    # Earlier runs predate the opt-in phase convention.
    run["training_config"]["environment"].setdefault("zero_phase_at_rest", False)
    if (
        json.loads(json.dumps(training_config_to_dict(config)))
        != run["training_config"]
    ):
        raise ValueError(
            "Training YAML differs from the recorded effective configuration"
        )
    contract = contract_from_run(run, zero_phase_at_rest=zero_phase_at_rest)
    params = (
        checkpoint.load(str(checkpoint_path))
        if checkpoint_path.is_dir()
        else model.load_params(checkpoint_path)
    )
    if not all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree.leaves(params)):
        raise ValueError("Checkpoint contains nonfinite parameters")
    preprocess = (
        running_statistics.normalize
        if config.ppo.normalize_observations
        else types.identity_observation_preprocessor
    )
    critic_size = int(params[2]["params"]["hidden_0"]["kernel"].shape[0])
    network = make_network_factory(config.network)(
        {"state": contract.observation_size, "privileged_state": critic_size},
        len(contract.active_indices),
        preprocess_observations_fn=preprocess,
    )
    native = jax.jit(
        networks.make_inference_fn(network)(params[:2], deterministic=True)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary) / "bundle"
        root.mkdir()
        (root / "contract.json").write_text(
            json.dumps(asdict(contract), indent=2, allow_nan=False) + "\n"
        )
        for name in ("run_config.json", "training_config.yaml"):
            shutil.copyfile(run_dir / name, root / name)
        write_onnx(root / "policy.onnx", params, config, contract)
        files = (
            "policy.onnx",
            "contract.json",
            "run_config.json",
            "training_config.yaml",
        )
        checkpoint_files = (
            sorted(checkpoint_path.rglob("*"))
            if checkpoint_path.is_dir()
            else [checkpoint_path]
        )
        manifest = {
            "schema_version": 1,
            "zero_phase_at_rest": contract.zero_phase_at_rest,
            "phase_override": contract.zero_phase_at_rest != config.environment.zero_phase_at_rest,
            "source_checkpoint": str(checkpoint_path.relative_to(run_dir)),
            "checkpoint_sha256": {
                str(p.relative_to(run_dir)): file_sha256(p)
                for p in checkpoint_files
                if p.is_file()
            },
            "sha256": {name: file_sha256(root / name) for name in files},
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        actor = OnnxPolicy(PolicyBundle.load(root))
        rng = np.random.default_rng(22102)
        samples = np.concatenate(
            [
                np.zeros((1, contract.observation_size), dtype=np.float32),
                rng.normal(size=(32, contract.observation_size)).astype(np.float32),
            ]
        )
        expected = np.asarray(
            native({"state": jp.asarray(samples)}, jax.random.PRNGKey(0))[0]
        )
        actual = np.stack([actor.predict(sample) for sample in samples])
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        manifest["parity"] = {
            "samples": len(samples),
            "max_absolute_action_error": float(np.max(abs(actual - expected))),
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        root.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Explicit checkpoint from this run; selection remains a separate decision",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--zero-phase-at-rest", action="store_true",
        help="Export a separate v2 bundle for testing a legacy actor with a neutral phase at rest",
    )
    args = parser.parse_args()
    print(
        json.dumps(export_policy(
            args.run_dir, args.checkpoint, args.output, zero_phase_at_rest=args.zero_phase_at_rest
        ), indent=2)
    )


if __name__ == "__main__":
    main()
