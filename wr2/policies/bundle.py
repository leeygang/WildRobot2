"""Frozen, CPU-only deployment contract for the WR2 Brax Paper actor."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from wr2.sim.interface import _vector
from wr2.sim.robot import RobotDescription


LAYOUT = "wr2_paper_euler_v1"
# Same dimensions, different meaning of the first two features at rest.
# Older runtimes must reject this layout instead of silently running v1.
ZERO_PHASE_LAYOUT = "wr2_paper_euler_v2"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class PolicyContract:
    layout_id: str
    actuator_names: tuple[str, ...]
    active_indices: tuple[int, ...]
    observation_home_rad: tuple[float, ...]
    action_center_rad: tuple[float, ...]
    lower_rad: tuple[float, ...]
    upper_rad: tuple[float, ...]
    control_period_s: float
    normalization_scale: float
    gait_cycle_s: float
    history_frames: int
    heading_observation: bool
    training_action_delay_steps: int
    action_scale_rad: float
    command_lower: tuple[float, ...]
    command_upper: tuple[float, ...]
    command_resolution_rad: float
    max_target_step_rad: float
    sensor_to_torso_quat_wxyz: tuple[float, ...]
    temperature_shutdown_c: float
    voltage_range_v: tuple[float, ...]
    model_sha256: str

    @property
    def zero_phase_at_rest(self):
        return self.layout_id == ZERO_PHASE_LAYOUT

    @property
    def frame_size(self):
        return (
            11
            + 2 * len(self.actuator_names)
            + len(self.active_indices)
            + 2 * self.heading_observation
        )

    @property
    def observation_size(self):
        return self.frame_size * self.history_frames

    def validate(self):
        robot = RobotDescription.load(include_local_calibration=False)
        if self.layout_id not in (LAYOUT, ZERO_PHASE_LAYOUT) or self.actuator_names != robot.actuator_names:
            raise ValueError("Unsupported policy layout or actuator order")
        if self.active_indices != tuple(robot.active_actuator_indices()) or any(
            type(i) is not int for i in self.active_indices
        ):
            raise ValueError("Runtime requires the twelve canonical leg actions")
        if self.model_sha256 != file_sha256(robot.directory / "wr2_mjx.xml"):
            raise ValueError("Policy bundle model differs from the installed WR2 model")
        n = len(self.actuator_names)
        lower = _vector(self.lower_rad, n, "lower_rad")
        upper = _vector(self.upper_rad, n, "upper_rad")
        if (
            np.any(lower >= upper)
            or np.any(lower < robot.lower_limit_rad)
            or np.any(upper > robot.upper_limit_rad)
        ):
            raise ValueError("Bundle limits exceed the robot joint limits")
        for name in ("observation_home_rad", "action_center_rad"):
            values = _vector(getattr(self, name), n, name)
            if np.any(values < lower) or np.any(values > upper):
                raise ValueError(f"{name} is outside the joint limits")
        for name in (
            "control_period_s",
            "normalization_scale",
            "gait_cycle_s",
            "action_scale_rad",
            "command_resolution_rad",
            "max_target_step_rad",
            "temperature_shutdown_c",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isclose(
            self.control_period_s, robot.control_period_s, atol=1e-8, rtol=0
        ):
            raise ValueError("Policy control period differs from the robot contract")
        if (
            type(self.history_frames) is not int
            or self.history_frames != 15
            or type(self.training_action_delay_steps) is not int
            or self.training_action_delay_steps not in (0, 1)
        ):
            raise ValueError("Unsupported history or action delay")
        if type(self.heading_observation) is not bool:
            raise ValueError("heading_observation must be boolean")
        command_lower = _vector(self.command_lower, 3, "command_lower")
        command_upper = _vector(self.command_upper, 3, "command_upper")
        if (
            np.any(command_lower > 0)
            or np.any(command_upper < 0)
            or np.any(command_lower > command_upper)
        ):
            raise ValueError("Command bounds must include standing")
        if not np.allclose(
            self.sensor_to_torso_quat_wxyz, robot.imu_sensor_to_torso_quat_wxyz
        ):
            raise ValueError("Bundle IMU mounting differs from the installed robot")
        voltage = _vector(self.voltage_range_v, 2, "voltage_range_v")
        actuator = robot.config["actuators"]["htd45hServo"]
        if (
            not 0 < voltage[0] < voltage[1]
            or voltage[0] < actuator["operating_voltage_range_v"][0]
            or voltage[1] > actuator["operating_voltage_range_v"][1]
        ):
            raise ValueError("Invalid voltage range")
        if self.temperature_shutdown_c > actuator["software_temperature_shutdown_c"]:
            raise ValueError("Temperature threshold exceeds the robot limit")
        if not np.isclose(
            self.action_scale_rad, robot.config["action"]["policy_scale_rad"]
        ) or not np.isclose(
            self.command_resolution_rad, actuator["command_resolution_rad"]
        ):
            raise ValueError("Bundle action scale or resolution differs from the robot")
        maximum_step = (
            int(
                np.floor(
                    actuator["training_target_speed_limit_rad_s"]
                    * self.control_period_s
                    / self.command_resolution_rad
                )
            )
            * self.command_resolution_rad
        )
        if self.max_target_step_rad > maximum_step + 1e-9:
            raise ValueError("Bundle slew limit exceeds the trained robot limit")

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for name in (
            "actuator_names",
            "active_indices",
            "observation_home_rad",
            "action_center_rad",
            "lower_rad",
            "upper_rad",
            "command_lower",
            "command_upper",
            "sensor_to_torso_quat_wxyz",
            "voltage_range_v",
        ):
            values[name] = tuple(values[name])
        result = cls(**values)
        result.validate()
        return result


@dataclass(frozen=True)
class PolicyBundle:
    root: Path
    contract: PolicyContract
    manifest: dict

    @classmethod
    def load(cls, root):
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["schema_version"] != 1:
            raise ValueError("Unsupported bundle schema")
        # Fixed artifact names keep model/config provenance inside the bundle.
        for name in (
            "policy.onnx",
            "contract.json",
            "training_config.yaml",
            "run_config.json",
        ):
            if file_sha256(root / name) != manifest["sha256"][name]:
                raise ValueError(f"Bundle artifact checksum mismatch: {name}")
        contract = PolicyContract.from_dict(
            json.loads((root / "contract.json").read_text())
        )
        return cls(root, contract, manifest)


class OnnxPolicy:
    def __init__(self, bundle):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(bundle.root / "policy.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Policy must have one input and output")
        self.obs_size = bundle.contract.observation_size
        self.action_size = len(bundle.contract.active_indices)
        if inputs[0].shape != [1, self.obs_size] or outputs[0].shape != [
            1,
            self.action_size,
        ]:
            raise ValueError("ONNX dimensions differ from the policy contract")
        if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
            raise ValueError("Policy must use float32")
        self.input_name, self.output_name = inputs[0].name, outputs[0].name
        self.predict(np.zeros(self.obs_size, dtype=np.float32))

    def predict(self, observation):
        observation = _vector(observation, self.obs_size, "actor observation")
        result = self.session.run(
            [self.output_name], {self.input_name: observation[None]}
        )[0]
        if result.shape != (1, self.action_size):
            raise ValueError("ONNX returned an unexpected action shape")
        return _vector(result[0], self.action_size, "actor action")
