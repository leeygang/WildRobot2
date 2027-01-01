"""Phase-guided Brax/MJX walking environment for WR2."""

from __future__ import annotations

import math

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from mujoco.mjx._src import support as mjx_support

from wr2.locomotion.configs import WalkingEnvConfig, load_training_config
from wr2.locomotion import recovery
from wr2.locomotion.paper_rewards import paper_reward_terms, qualified_air_time_step
from wr2.reference.paper_walk import PaperWalkReference
from wr2.reference.walk_zmp import WR2ZMPReference, periodic_foot_reference
from wr2.sim.robot import RobotDescription, scale_model_mass
from wr2.sim.standing_pose import grounded_qpos


_TWO_PI = 2.0 * np.pi


def sample_tb_xy_command(rng: jax.Array, config: WalkingEnvConfig) -> jax.Array:
    """TB's signed ellipse sampler, with standing and optional turning branches."""
    keys = jax.random.split(rng, 7)
    theta = jax.random.uniform(keys[3], (), minval=0.0, maxval=_TWO_PI)
    sine, cosine = jp.sin(theta), jp.cos(theta)
    x_max = jp.where(
        sine > 0, config.command_forward_range_m_s[1],
        -config.command_forward_range_m_s[0],
    )
    y_max = jp.where(
        cosine > 0, config.command_lateral_range_m_s[1],
        -config.command_lateral_range_m_s[0],
    )
    # TB intentionally shares the radial draw between x and y.
    radius = jax.random.uniform(keys[4], ())
    deadzone = config.command_active_threshold_m_s
    command = jp.stack([
        (deadzone + radius * (x_max - deadzone)) * sine,
        (deadzone + radius * (y_max - deadzone)) * cosine,
        jp.asarray(0.0),
    ])
    standing = jax.random.uniform(keys[2], ()) < config.zero_command_probability
    if config.turn_command_probability:
        positive = jax.random.uniform(keys[5], ()) < 0.5
        yaw_maximum = jp.where(positive, config.command_yaw_range_rad_s[1], -config.command_yaw_range_rad_s[0])
        yaw_magnitude = jax.random.uniform(
            keys[6], (), minval=deadzone / config.normalization_scale**2, maxval=yaw_maximum,
        )
        yaw = jp.where(positive, yaw_magnitude, -yaw_magnitude)
        # TB uses the same branch draw for standing and turning.
        branch = jax.random.uniform(keys[2], ())
        turning = branch < config.zero_command_probability + config.turn_command_probability
        command = jp.where(turning, jp.asarray([0.0, 0.0, yaw]), command)
    return jp.where(standing, jp.zeros(3), command)


def _smoothstep(value: jax.Array) -> jax.Array:
    value = jp.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def expected_foot_heights(
    gait_phase: jax.Array,
    swing_height_m: float,
    is_walking: jax.Array,
) -> jax.Array:
    """Return ToddlerBot's left/right half-cycle swing-height targets."""
    phase = jp.mod(gait_phase, _TWO_PI)

    def swing_profile(progress: jax.Array) -> jax.Array:
        triangular = jp.where(progress < 0.5, 2.0 * progress, 2.0 * (1.0 - progress))
        return swing_height_m * _smoothstep(triangular)

    left_progress = phase / np.pi
    right_progress = (phase - np.pi) / np.pi
    left_height = jp.where(phase < np.pi, swing_profile(left_progress), 0.0)
    right_height = jp.where(phase >= np.pi, swing_profile(right_progress), 0.0)
    targets = jp.stack([left_height, right_height])
    return jp.where(is_walking, targets, jp.zeros(2))


def expected_foot_contacts(
    gait_phase: jax.Array,
    is_walking: jax.Array,
    single_double_support_ratio: float = 2.0,
) -> jax.Array:
    """Return desired left/right stance contact for one gait cycle."""
    _, _, contacts = periodic_foot_reference(
        gait_phase,
        0.0,
        1.0,
        0.0,
        single_double_support_ratio,
    )
    return jp.where(is_walking, contacts, jp.ones(2, dtype=jp.bool_))


def normalized_action_rate_cost(
    action: jax.Array, previous_action: jax.Array
) -> jax.Array:
    """Return ToddlerBot's sum-squared consecutive policy-action change."""
    return jp.sum(jp.square(action - previous_action))


def normalized_signed_forward_progress(
    forward_velocity_m_s: jax.Array,
    command_forward_m_s: jax.Array,
    is_walking: jax.Array,
) -> jax.Array:
    """Return bounded command-normalized progress for temporary acquisition."""
    command_scale = jp.maximum(jp.abs(command_forward_m_s), 1e-6)
    progress = jp.clip(forward_velocity_m_s / command_scale, -1.0, 1.0)
    return jp.where(is_walking, progress, 0.0)


def torso_height_unhealthy(
    torso_height_m: jax.Array,
    minimum_height_m: float,
    maximum_height_m: float,
) -> jax.Array:
    """Return ToddlerBot's torso-height termination condition."""
    return (torso_height_m < minimum_height_m) | (
        torso_height_m > maximum_height_m
    )


def support_contact_active(
    contact_distance: jax.Array,
    contact_force_world: jax.Array,
    threshold_n: float,
) -> jax.Array:
    """Return ToddlerBot-style support contacts from upward world force."""
    return (contact_distance < 0.0) & (contact_force_world[:, 2] > threshold_n)


def _rotate_vector(quaternion: jax.Array, vector: jax.Array) -> jax.Array:
    """Rotate a vector using a normalized wxyz quaternion."""
    quaternion = quaternion / jp.linalg.norm(quaternion)
    scalar = quaternion[0]
    xyz = quaternion[1:]
    return (
        (2.0 * scalar * scalar - 1.0) * vector
        + 2.0 * jp.dot(xyz, vector) * xyz
        + 2.0 * scalar * jp.cross(xyz, vector)
    )


def _inverse_rotate_vector(quaternion: jax.Array, vector: jax.Array) -> jax.Array:
    return _rotate_vector(quaternion * jp.array([1.0, -1.0, -1.0, -1.0]), vector)


def _rotate_vector_by_rotvec(vector: jax.Array, rotvec: jax.Array) -> jax.Array:
    """Apply a small orientation error represented by a rotation vector."""
    angle = jp.linalg.norm(rotvec)
    safe_angle = jp.maximum(angle, 1e-8)
    axis = rotvec / safe_angle
    rotated = (
        vector * jp.cos(angle)
        + jp.cross(axis, vector) * jp.sin(angle)
        + axis * jp.dot(axis, vector) * (1.0 - jp.cos(angle))
    )
    return jp.where(angle > 1e-8, rotated, vector)


def feet_lateral_distance(
    torso_quaternion: jax.Array, foot_delta_world: jax.Array
) -> jax.Array:
    """Return yaw-frame lateral foot separation, matching ToddlerBot."""
    heading_xy = _rotate_vector(torso_quaternion, jp.asarray([1.0, 0.0, 0.0]))[:2]
    heading_xy = heading_xy / jp.maximum(jp.linalg.norm(heading_xy), 1e-6)
    lateral_xy = jp.stack([-heading_xy[1], heading_xy[0]])
    return jp.abs(jp.dot(foot_delta_world[:2], lateral_xy))


def feet_orientation_error(
    foot_projected_gravity: jax.Array,
    home_foot_projected_gravity: jax.Array,
) -> jax.Array:
    """Return foot tilt relative to each foot's walk-home sole orientation."""
    foot_projected_gravity = foot_projected_gravity / jp.linalg.norm(
        foot_projected_gravity, axis=1, keepdims=True
    )
    home_foot_projected_gravity = home_foot_projected_gravity / jp.linalg.norm(
        home_foot_projected_gravity, axis=1, keepdims=True
    )
    cross = jp.cross(foot_projected_gravity, home_foot_projected_gravity)
    # This is ToddlerBot's sin(tilt) cost generalized to a model whose foot
    # body's local vertical axis is Y instead of Z.
    return jp.sum(jp.sqrt(jp.sum(jp.square(cross), axis=1) + 1e-12))


def _quaternion_multiply(left: jax.Array, right: jax.Array) -> jax.Array:
    """Multiply two wxyz quaternions."""
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return jp.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ]
    )


def _roll_pitch_quaternion(roll: jax.Array, pitch: jax.Array) -> jax.Array:
    """Return a wxyz quaternion with zero yaw."""
    half_roll = 0.5 * roll
    half_pitch = 0.5 * pitch
    return jp.asarray(
        [
            jp.cos(half_roll) * jp.cos(half_pitch),
            jp.sin(half_roll) * jp.cos(half_pitch),
            jp.cos(half_roll) * jp.sin(half_pitch),
            -jp.sin(half_roll) * jp.sin(half_pitch),
        ]
    )


def torso_heading(quaternion: jax.Array) -> jax.Array:
    """Yaw of the torso's forward axis in the local world frame."""
    forward = _rotate_vector(quaternion, jp.asarray([1.0, 0.0, 0.0]))
    return jp.arctan2(forward[1], forward[0])


def heading_features(quaternion: jax.Array, reference_heading: jax.Array):
    error = torso_heading(quaternion) - reference_heading
    return jp.stack([jp.sin(error), jp.cos(error)])


def heading_quaternion(heading):
    """Horizontal command frame shared by the XY reward and evaluator."""
    return jp.asarray([jp.cos(heading / 2), 0.0, 0.0, jp.sin(heading / 2)])


def actor_phase_at_command(phase_pair, command):
    """A zero vector denotes rest. The phase clock keeps running through stops."""
    resting = jp.linalg.norm(command, axis=-1, keepdims=True) < 1e-6
    return jp.where(resting, jp.zeros_like(phase_pair), phase_pair)


def paper_torso_reference(heading, command, time_s, pitch, standing):
    """Rotate the requested posture about world Z, following the command heading."""
    yaw = heading_quaternion(heading)
    if not pitch and standing is None:
        return yaw
    static = jp.linalg.norm(command) < 1e-6
    home = yaw
    if standing is not None:
        delta = heading - torso_heading(standing)
        home = _quaternion_multiply(
            jp.asarray([jp.cos(delta / 2), 0.0, 0.0, jp.sin(delta / 2)]), standing
        )
    moving = yaw
    if pitch:
        # Match the static first frame and heading-relative pitch of the leg IK.
        static = static | (time_s < 1e-6)
        moving = _quaternion_multiply(yaw, _roll_pitch_quaternion(0.0, pitch))
    return jp.where(static, home, moving)


def torso_orientation_error(quaternion: jax.Array, reference: jax.Array):
    """Shortest rotation angle, equivalent to ToddlerBot's R.magnitude()."""
    relative = _quaternion_multiply(
        quaternion, reference * jp.asarray([1.0, -1.0, -1.0, -1.0])
    )
    return 2.0 * jp.arctan2(jp.linalg.norm(relative[1:]), jp.abs(relative[0]))


def torso_euler(quaternion):
    """ZYX Euler angles in radians, as in TB's quat2euler observation."""
    w, x, y, z = quaternion
    return jp.asarray([
        jp.arctan2(2 * (w * x + y * z), 1 - 2 * (x*x + y*y)),
        jp.arcsin(jp.clip(2 * (w * y - z * x), -1.0, 1.0)),
        jp.arctan2(2 * (w * z + x * y), 1 - 2 * (y*y + z*z)),
    ])


class WR2WalkingEnv(PipelineEnv):
    """Flat-ground environment using only deployable actor observations."""

    def __init__(
        self,
        config: WalkingEnvConfig | None = None,
        *,
        add_observation_noise: bool = True,
        reward_discounting: float = 0.97,
    ):
        self.config = config or load_training_config().environment
        self._paper_recipe = self.config.recipe == "tb_paper"
        self.robot = RobotDescription.load(include_local_calibration=False)
        # N contact samples span N-1 control intervals. A single sample
        # cannot establish that the foot has sustained ground support.
        self._air_time_min_stance_steps = (
            math.ceil(self.config.air_time_min_stance_s / self.robot.control_period_s) + 1
            if self.config.air_time_min_stance_s > 0 else 0
        )
        if self._air_time_min_stance_steps and not self._paper_recipe:
            raise ValueError("qualified air time requires the paper recipe")
        if self.config.critic_landing_state and not self._air_time_min_stance_steps:
            raise ValueError("critic landing state requires qualified paper air time")
        self._critic_landing_state_size = 6 if self.config.critic_landing_state else 0
        if self._air_time_min_stance_steps >= self.config.episode_length:
            raise ValueError("minimum air-time stance must fit within an episode")
        if not math.isfinite(reward_discounting) or not 0 < reward_discounting <= 1:
            raise ValueError("reward_discounting must be in (0, 1]")
        self._air_time_discount_compensation = reward_discounting ** (
            -max(self._air_time_min_stance_steps - 1, 0)
        )
        self.add_observation_noise = add_observation_noise
        self._joint_velocity_observation_scale = float(
            self.robot.config["observation"]["scales"]["joint_velocity"]
        )
        self._privileged_linear_velocity_scale = float(
            self.config.privileged_linear_velocity_scale
        )
        self._privileged_actuator_force_scale = float(
            self.config.privileged_actuator_force_scale
        )

        scene_path = self.robot.directory / "scene_mjx.xml"
        if not scene_path.exists():
            raise FileNotFoundError(
                f"Missing {scene_path}; run python -m wr2.tools.post_process"
            )
        mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
        scale_model_mass(mj_model, self.config.nominal_mass_kg)
        mj_model.opt.iterations = self.config.solver_iterations
        key_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_KEY, "walk_home")
        if key_id < 0:
            raise ValueError("MJX model is missing the walk_home keyframe")

        foot_site_ids = np.asarray(
            [
                mujoco.mj_name2id(
                    mj_model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot_center"
                )
                for side in ("left", "right")
            ],
            dtype=np.int32,
        )
        if np.any(foot_site_ids < 0):
            raise ValueError("MJX model is missing a configured foot-center site")
        home_data = mujoco.MjData(mj_model)
        mujoco.mj_resetDataKeyframe(mj_model, home_data, key_id)
        mujoco.mj_forward(mj_model, home_data)

        system = mjcf.load_model(mj_model)
        n_frames = round(self.robot.control_period_s / self.robot.simulation_timestep_s)
        super().__init__(system, backend="mjx", n_frames=n_frames)

        self._default_qpos = jp.asarray(mj_model.key_qpos[key_id])
        # The MJX keyframe control vector is zero because its actuators accept
        # torque. Policy targets still use the canonical walk-home positions.
        self._home_ctrl = jp.asarray(self.robot.home_position_rad)
        self._ctrl_lower = jp.asarray(self.robot.lower_limit_rad)
        self._ctrl_upper = jp.asarray(self.robot.upper_limit_rad)
        self._foot_site_ids = jp.asarray(foot_site_ids)
        self._home_foot_site_z = jp.asarray(home_data.site_xpos[foot_site_ids, 2])
        foot_body_ids = np.asarray(
            [
                mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_foot")
                for side in ("left", "right")
            ],
            dtype=np.int32,
        )
        if np.any(foot_body_ids < 0):
            raise ValueError("MJX model is missing a configured foot body")
        world_from_foot = home_data.xmat[foot_body_ids].reshape(2, 3, 3)
        self._home_foot_projected_gravity = jp.asarray(
            np.einsum(
                "bij,j->bi",
                np.transpose(world_from_foot, (0, 2, 1)),
                np.asarray([0.0, 0.0, -1.0]),
            )
        )
        self._gait_phase_increment = float(
            _TWO_PI * self.robot.control_period_s / self.config.gait_cycle_s
        )
        servo_config = self.robot.config["actuators"]["htd45hServo"]
        self._torque_exposure_reference_nm = float(
            servo_config["maximum_validated_load_nm"]
        )
        if self._torque_exposure_reference_nm <= 0.0:
            raise ValueError("Torque-exposure reference must be positive")
        self._command_resolution_rad = float(servo_config["command_resolution_rad"])
        self._servo_kp = float(servo_config["kp_sim"])
        self._servo_kv = float(servo_config["kv_sim"])
        self._servo_torque_limit_nm = float(servo_config["torque_limit_nm"])
        self._servo_max_speed_rad_s = float(servo_config["vendor_no_load_speed_rad_s"])
        self._servo_peak_torque_speed_rad_s = float(
            servo_config["peak_torque_speed_rad_s"]
        )
        self._servo_torque_at_max_speed_nm = float(
            servo_config["torque_at_max_speed_nm"]
        )
        self._servo_brake_torque_limit_nm = float(servo_config["brake_torque_limit_nm"])
        self._servo_passive_active_ratio = float(servo_config["passive_active_ratio"])
        target_speed_limit = float(servo_config["training_target_speed_limit_rad_s"])
        # Commands are integer servo units. Using a whole-unit step keeps both
        # the vendor no-load speed ceiling and command quantization exact.
        self._max_command_step_units = max(
            1,
            int(
                np.floor(
                    target_speed_limit
                    * self.robot.control_period_s
                    / self._command_resolution_rad
                )
            ),
        )
        self._max_command_step_rad = (
            self._max_command_step_units * self._command_resolution_rad
        )
        if self.config.torque_exposure_time_constant_s <= 0.0:
            raise ValueError("Torque-exposure time constant must be positive")
        self._torque_exposure_decay = float(
            np.exp(
                -self.robot.control_period_s
                / self.config.torque_exposure_time_constant_s
            )
        )

        joint_ids = [
            mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.robot.actuator_names
        ]
        if any(joint_id < 0 for joint_id in joint_ids):
            raise ValueError("At least one configured actuator joint is missing")
        self._joint_qpos_indices = jp.asarray(
            [int(mj_model.jnt_qposadr[joint_id]) for joint_id in joint_ids]
        )
        self._joint_qvel_indices = jp.asarray(
            [int(mj_model.jnt_dofadr[joint_id]) for joint_id in joint_ids]
        )
        zmp_config = self.config.zmp_reference
        if self._paper_recipe:
            self._zmp_reference = PaperWalkReference(
                mj_model, keyframe_id=key_id, actuator_names=self.robot.actuator_names,
                standing_pose_rad=self.robot.standing_pose_rad,
                config=self.config, control_dt=self.robot.control_period_s,
                normalization_scale=self.config.normalization_scale,
            )
            self._default_qpos = jp.asarray(self._zmp_reference.standing_qpos)
            # Grounded reference joints remain the observation/reward home.
            # The action-center experiment below changes only the two hips.
            self._home_ctrl = self._default_qpos[self._joint_qpos_indices]
            self._joint_velocity_observation_scale *= self.config.normalization_scale
            self._privileged_linear_velocity_scale /= self.config.normalization_scale
            self._paper_alignment_indices = jp.asarray([
                [self.robot.actuator_names.index(f"{side}_{suffix}") for suffix in
                 ("hip_pitch", "ankle_pitch", "knee_pitch")]
                for side in ("left", "right")
            ])
            self._feet_size_ratio = float(
                abs(home_data.xpos[foot_body_ids[0], 1] - home_data.xpos[foot_body_ids[1], 1]) / 0.0728
            )
        else:
            self._zmp_reference = WR2ZMPReference(
                mj_model,
                keyframe_id=key_id,
                actuator_names=self.robot.actuator_names,
                command_forward_range_m_s=self.config.command_forward_range_m_s,
                command_lateral_range_m_s=self.config.command_lateral_range_m_s,
                gait_cycle_s=self.config.gait_cycle_s,
                swing_height_m=self.config.swing_height_m,
                com_height_m=zmp_config.com_height_m,
                root_height_m=zmp_config.root_height_m,
                single_double_support_ratio=zmp_config.single_double_support_ratio,
                phase_samples=zmp_config.phase_samples,
                command_samples=zmp_config.command_samples,
                ik_damping=zmp_config.ik_damping,
                ik_max_iterations=zmp_config.ik_max_iterations,
                max_position_residual_m=zmp_config.max_position_residual_m,
                max_orientation_residual_rad=(zmp_config.max_orientation_residual_rad),
            )

        if not self._paper_recipe and self.robot.standing_pose_rad is not None:
            standing = grounded_qpos(
                mj_model,
                key_id,
                self.robot.actuator_names,
                self.robot.standing_pose_rad,
            )
            self._default_qpos = jp.asarray(standing)
            self._home_ctrl = self._default_qpos[self._joint_qpos_indices]
            self._zmp_reference.set_standing_pose(standing, self._home_ctrl)

        self._reset_corners = None
        dr = self.config.randomization
        if self._paper_recipe and not self.config.reset_joint_noise_rad and any(
            dr.initial_torso_roll_rad + dr.initial_torso_pitch_rad
        ):
            self._reset_corners = recovery.sole_corners_in_torso(
                mj_model, np.asarray(self._default_qpos)
            )
        self._action_center = self._home_ctrl
        if self.config.model_home_hip_pitch_action_center:
            hips = jp.asarray([
                self.robot.actuator_names.index(f"{side}_hip_pitch")
                for side in ("left", "right")
            ])
            self._action_center = self._action_center.at[hips].set(
                jp.asarray(self.robot.home_position_rad)[hips]
            )

        active_mask = np.asarray(
            [motor.group in self.config.active_groups for motor in self.robot.motors],
            dtype=np.float32,
        )
        active_indices = np.flatnonzero(active_mask).astype(np.int32)
        if active_indices.size == 0:
            raise ValueError("environment.active_groups selects no actuators")
        self._active_mask = jp.asarray(active_mask)
        self._active_indices = jp.asarray(active_indices)
        self._action_size = int(active_indices.size)
        margin = self.robot.action.joint_limit_margin_rad
        safe_lower = self.robot.lower_limit_rad + margin
        safe_upper = self.robot.upper_limit_rad - margin
        if np.any(safe_lower >= safe_upper):
            raise ValueError("Action margin leaves an empty joint range")
        active_lower = safe_lower[active_indices]
        active_upper = safe_upper[active_indices]
        self._active_target_midpoint = jp.asarray(0.5 * (active_lower + active_upper))
        self._active_target_half_range = jp.asarray(0.5 * (active_upper - active_lower))
        self._policy_action_scale_rad = float(self.config.policy_action_scale_rad)
        if not np.isclose(
            self._policy_action_scale_rad, self.robot.config["action"]["policy_scale_rad"]
        ):
            raise ValueError("Training action scale differs from the robot policy contract")
        self._home_action = jp.zeros(self._action_size)
        pose_weights = np.asarray(self.config.pose_weights, dtype=np.float32)
        if pose_weights.shape != (self.robot.actuator_count,):
            raise ValueError(
                "environment.pose_weights must contain one value per WR2 actuator"
            )
        self._pose_weights = jp.asarray(pose_weights) * self._active_mask
        self._single_observation_size = (
            11 + 2 * self.robot.actuator_count + self._action_size
            + 2 * self.config.heading_observation
        )
        self._observation_history_frames = self.robot.observation_history_frames
        self._privileged_single_observation_size = (
            self._single_observation_size
            + self.robot.actuator_count
            + 3
            + self.robot.actuator_count
            + 2
            + 2
        )
        if self._paper_recipe:
            self._privileged_single_observation_size = (
                self._single_observation_size + self.robot.actuator_count + 3 + 4 + 6
            )
        self._root_link_index = system.link_names.index("torso")
        self._foot_link_indices = jp.asarray(
            [
                system.link_names.index("left_foot"),
                system.link_names.index("right_foot"),
            ]
        )
        self._foot_geom_ids = jp.asarray(
            [
                mujoco.mj_name2id(
                    mj_model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    f"{side}_foot_collision",
                )
                for side in ("left", "right")
            ]
        )
        if bool(np.any(np.asarray(self._foot_geom_ids) < 0)):
            raise ValueError("MJX model is missing a configured foot collision geom")
        self._floor_geom_id = int(
            mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        )
        if self._floor_geom_id < 0:
            raise ValueError("MJX scene is missing the floor geom")

    @property
    def action_size(self) -> int:
        """Policy controls only the configured active actuator groups."""
        return self._action_size

    @property
    def home_action(self) -> jax.Array:
        """Zero residual around the configured action center."""
        return self._home_action

    def _policy_target(self, action: jax.Array) -> jax.Array:
        """Expand the policy action around the fixed target center."""
        active_target = (
            self._action_center[self._active_indices]
            + self._policy_action_scale_rad * action
        )
        return self._home_ctrl.at[self._active_indices].set(active_target)

    @property
    def zmp_reference_diagnostics(self):
        """Host-side checks for the generated privileged gait lookup."""
        return self._zmp_reference.diagnostics

    def _is_walking(self, command: jax.Array) -> jax.Array:
        if getattr(self.config, "recipe", "legacy") == "tb_paper":
            return jp.linalg.norm(command) > 1e-6
        return jp.linalg.norm(command) >= self.config.command_active_threshold_m_s

    def _sample_command(self, rng: jax.Array) -> jax.Array:
        if self.config.command_lateral_range_m_s != (0.0, 0.0) and (
            self.config.command_forward_range_m_s[0] != self.config.command_forward_range_m_s[1]
            or self.config.command_lateral_range_m_s[0] != self.config.command_lateral_range_m_s[1]
        ):
            return sample_tb_xy_command(rng, self.config)
        keys = jax.random.split(rng, 4)
        forward = jax.random.uniform(
            keys[0],
            (),
            minval=self.config.command_forward_range_m_s[0],
            maxval=self.config.command_forward_range_m_s[1],
        )
        lateral = jax.random.uniform(
            keys[1],
            (),
            minval=self.config.command_lateral_range_m_s[0],
            maxval=self.config.command_lateral_range_m_s[1],
        )
        yaw = jax.random.uniform(
            keys[2],
            (),
            minval=self.config.command_yaw_range_rad_s[0],
            maxval=self.config.command_yaw_range_rad_s[1],
        )
        command = jp.stack([forward, lateral, yaw])
        is_zero = jax.random.bernoulli(keys[3], self.config.zero_command_probability)
        return jp.where(is_zero, jp.zeros(3), command)

    def _next_command(self, step_count, command, rng):
        resample = jp.mod(step_count, self.config.command_resample_steps) == 0
        return jp.where(resample, self._sample_command(rng), command)

    def _kinematic_observation(self, pipeline_state):
        torso_quat = pipeline_state.x.rot[self._root_link_index]
        torso_quat = jp.where(torso_quat[0] < 0.0, -torso_quat, torso_quat)
        angular_velocity = _inverse_rotate_vector(
            torso_quat, pipeline_state.xd.ang[self._root_link_index]
        )
        linear_velocity = _inverse_rotate_vector(
            torso_quat, pipeline_state.xd.vel[self._root_link_index]
        )
        projected_gravity = _inverse_rotate_vector(
            torso_quat, jp.array([0.0, 0.0, -1.0])
        )
        return torso_quat, angular_velocity, linear_velocity, projected_gravity

    def _observation(
        self,
        pipeline_state,
        previous_action: jax.Array,
        command: jax.Array,
        gait_phase: jax.Array,
        rng: jax.Array,
        imu_state: dict[str, jax.Array],
        backlash: jax.Array,
        foot_contact: jax.Array,
        desired_contact: jax.Array,
        zmp_reference_active: jax.Array | None = None,
        reference_heading: jax.Array = 0.0,
        reference_time_s: jax.Array = 0.0,
        last_euler: jax.Array | None = None,
        push_linear: jax.Array | None = None,
        push_angular: jax.Array | None = None,
    ) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
        if self._paper_recipe:
            return self._paper_observation(
                pipeline_state, previous_action, command, gait_phase, rng, imu_state,
                foot_contact, reference_time_s, last_euler, push_linear, push_angular,
                reference_heading,
            )
        joint_position = pipeline_state.q[self._joint_qpos_indices]
        joint_velocity = pipeline_state.qd[self._joint_qvel_indices]
        torso_quat, angular_velocity, linear_velocity, projected_gravity = (
            self._kinematic_observation(pipeline_state)
        )
        true_joint_position = joint_position
        true_joint_velocity = joint_velocity
        true_angular_velocity = angular_velocity
        true_projected_gravity = projected_gravity
        measured_quat = torso_quat

        if self.add_observation_noise:
            keys = jax.random.split(rng, 10)
            noise = self.config.observation_noise
            # ToddlerBot models encoder backlash as a torque-direction-dependent
            # offset rather than independent white noise.
            joint_position = joint_position + 0.5 * backlash * jp.tanh(
                pipeline_state.actuator_force
                / jp.maximum(self._torque_exposure_reference_nm, 1e-6)
            )
            joint_position = joint_position + jax.random.uniform(
                keys[0],
                joint_position.shape,
                minval=-noise.joint_position_uniform_rad,
                maxval=noise.joint_position_uniform_rad,
            )
            joint_velocity = joint_velocity + jax.random.uniform(
                keys[1],
                joint_velocity.shape,
                minval=-noise.joint_velocity_uniform_rad_s,
                maxval=noise.joint_velocity_uniform_rad_s,
            )
            gyro_rho = jp.exp(
                -_TWO_PI * noise.gyro_cutoff_hz * self.robot.control_period_s
            )
            gyro_colored = gyro_rho * imu_state[
                "gyro_colored"
            ] + jp.sqrt(
                jp.maximum(1e-12, 1.0 - gyro_rho**2)
            ) * noise.gyro_colored_std_rad_s * jax.random.normal(
                keys[2], angular_velocity.shape
            )
            gyro_bias = imu_state[
                "gyro_bias"
            ] + noise.gyro_bias_walk_std_rad_s * jax.random.normal(
                keys[3], angular_velocity.shape
            )
            gyro_amplitude = jax.random.uniform(
                keys[5],
                angular_velocity.shape,
                minval=noise.gyro_amplitude_min,
                maxval=noise.gyro_amplitude_max,
            )
            current_angular_velocity = angular_velocity + gyro_amplitude * (
                gyro_colored
                + gyro_bias
                + noise.gyro_white_std_rad_s
                * jax.random.normal(keys[4], angular_velocity.shape)
            )
            gravity_rho = jp.exp(
                -_TWO_PI
                * noise.projected_gravity_cutoff_hz
                * self.robot.control_period_s
            )
            gravity_colored = gravity_rho * imu_state[
                "gravity_colored"
            ] + jp.sqrt(
                jp.maximum(1e-12, 1.0 - gravity_rho**2)
            ) * noise.projected_gravity_colored_std_rad * jax.random.normal(
                keys[6], projected_gravity.shape
            )
            gravity_bias = imu_state[
                "gravity_bias"
            ] + noise.projected_gravity_bias_walk_std_rad * jax.random.normal(
                keys[7], projected_gravity.shape
            )
            gravity_amplitude = jax.random.uniform(
                keys[9],
                projected_gravity.shape,
                minval=noise.projected_gravity_amplitude_min,
                maxval=noise.projected_gravity_amplitude_max,
            )
            gravity_rotvec = gravity_amplitude * (
                gravity_colored
                + gravity_bias
                + noise.projected_gravity_white_std_rad
                * jax.random.normal(keys[8], projected_gravity.shape)
            )
            # ToddlerBot composes R_noise * R_true. Projecting world gravity
            # through its inverse is equivalent to applying inverse noise in
            # the world frame, then transforming into the true torso frame.
            noisy_world_gravity = _rotate_vector_by_rotvec(
                jp.asarray([0.0, 0.0, -1.0]), -gravity_rotvec
            )
            current_projected_gravity = _inverse_rotate_vector(
                torso_quat, noisy_world_gravity
            )
            current_projected_gravity = current_projected_gravity / jp.linalg.norm(
                current_projected_gravity
            )
            angular_velocity = current_angular_velocity
            projected_gravity = current_projected_gravity
            angle = jp.linalg.norm(gravity_rotvec)
            noise_quat = jp.concatenate(
                [
                    jp.cos(angle / 2.0)[None],
                    0.5 * jp.sinc(angle / (2.0 * np.pi)) * gravity_rotvec,
                ]
            )
            measured_quat = _quaternion_multiply(noise_quat, torso_quat)
            next_imu_state = {
                "gyro_colored": gyro_colored,
                "gyro_bias": gyro_bias,
                "gravity_colored": gravity_colored,
                "gravity_bias": gravity_bias,
            }
        else:
            next_imu_state = imu_state

        phase_and_command = [
            jp.stack([jp.sin(gait_phase), jp.cos(gait_phase)]),
            command,
        ]
        actor = jp.concatenate(
            [
                *phase_and_command,
                joint_position - self._home_ctrl,
                self._joint_velocity_observation_scale * joint_velocity,
                previous_action,
                angular_velocity,
                projected_gravity,
            ]
        )
        if self.config.heading_observation:
            actor = jp.concatenate(
                [actor, heading_features(measured_quat, reference_heading)]
            )
        if zmp_reference_active is None:
            zmp_reference_active = self._is_walking(command)
        zmp_joint_position = self._zmp_reference.joint_position(
            gait_phase,
            command,
            zmp_reference_active,
            heading_error_rad=(reference_heading - torso_heading(torso_quat))
            if self.config.command_lateral_range_m_s != (0.0, 0.0) else 0.0,
        )
        privileged_actor = [
            *phase_and_command,
            true_joint_position - self._home_ctrl,
            self._joint_velocity_observation_scale * true_joint_velocity,
            previous_action,
            true_angular_velocity,
            true_projected_gravity,
        ]
        if self.config.heading_observation:
            privileged_actor.append(heading_features(torso_quat, reference_heading))
        privileged = jp.concatenate(
            [
                *privileged_actor,
                true_joint_position - zmp_joint_position,
                self._privileged_linear_velocity_scale * linear_velocity,
                self._privileged_actuator_force_scale * pipeline_state.actuator_force,
                foot_contact.astype(jp.float32),
                desired_contact.astype(jp.float32),
            ]
        )
        return {"state": actor, "privileged_state": privileged}, next_imu_state

    def _paper_observation(self, pipeline, last_action, command, phase, rng, imu,
                           contact, time_s, last_euler, push_linear, push_angular,
                           reference_heading):
        motor = pipeline.q[self._joint_qpos_indices]
        velocity = pipeline.qd[self._joint_qvel_indices]
        quat, angular, linear, _ = self._kinematic_observation(pipeline)
        euler = torso_euler(quat)
        if last_euler is not None:
            euler = last_euler + jp.mod(euler - last_euler + np.pi, _TWO_PI) - np.pi
        reference, stance, _ = self._zmp_reference.get_reference(time_s, command)
        scale = self.config.normalization_scale
        prefix = [
            jp.stack([jp.sin(phase), jp.cos(phase)]),
            command * jp.asarray([1 / scale, 1 / scale, scale]),
            motor - self._home_ctrl,
            self._joint_velocity_observation_scale * velocity,
            last_action,
        ]
        actor = jp.concatenate([*prefix, angular * scale, euler])
        if self.config.zero_phase_at_rest:
            actor = actor.at[:2].set(actor_phase_at_command(actor[:2], command))
        if self.add_observation_noise:
            noise = self.config.observation_noise
            start = 5
            actor = actor.at[start:start + self.robot.actuator_count].add(
                0.02 * jp.tanh(pipeline.actuator_force / 0.1)
            )
            noise_scale = jp.concatenate([
                jp.zeros(5),
                jp.full(self.robot.actuator_count, noise.joint_position_white_std_rad),
                jp.full(self.robot.actuator_count, noise.joint_velocity_white_std_rad_s * self._joint_velocity_observation_scale),
                jp.zeros(self.action_size),
                jp.full(3, noise.gyro_white_std_rad_s * scale),
                jp.full(3, noise.euler_white_std_rad),
            ])
            actor += noise_scale * jax.random.normal(rng, actor.shape)
        privileged = jp.concatenate([
            *prefix, motor - reference, self._privileged_linear_velocity_scale * linear,
            angular * scale, euler, contact.astype(jp.float32), stance.astype(jp.float32),
            jp.zeros(3) if push_linear is None else push_linear / scale,
            jp.zeros(3) if push_angular is None else push_angular * scale,
        ])
        if self.config.heading_observation:
            # Derive the actor's feedback from the same noisy yaw measurement
            # it already observes; apply noise before adding the two features.
            error = actor[-1] - reference_heading
            actor = jp.concatenate([actor, jp.stack([jp.sin(error), jp.cos(error)])])
            privileged = jp.concatenate([
                privileged, heading_features(quat, reference_heading),
            ])
        return {"state": actor, "privileged_state": privileged}, imu

    def _contact_forces(self, pipeline_state) -> jax.Array:
        # This MuJoCo release indexes contact metadata through a host array, so
        # use static contact slots (as ToddlerBot does) rather than a traced
        # vmap index.
        return jp.stack(
            [
                mjx_support.contact_force(self.sys, pipeline_state, index, True)
                for index in range(pipeline_state.contact.dist.shape[0])
            ]
        )

    def _foot_contact(self, pipeline_state, contact_force=None) -> jax.Array:
        if contact_force is None:
            contact_force = self._contact_forces(pipeline_state)
        if self._paper_recipe:
            # TB sums all points on a floor/foot pair before thresholding.
            # Solver forces already account for inactive slots and margins.
            return (
                self._foot_vertical_forces(pipeline_state, contact_force)
                > self.config.contact_force_threshold_n
            )
        active = support_contact_active(
            pipeline_state.contact.dist,
            contact_force[:, :3],
            self.config.contact_force_threshold_n,
        )
        return jp.stack(
            [
                jp.any(
                    active
                    & (
                        (
                            (pipeline_state.contact.geom1 == geom_id)
                            & (pipeline_state.contact.geom2 == self._floor_geom_id)
                        )
                        | (
                            (pipeline_state.contact.geom2 == geom_id)
                            & (pipeline_state.contact.geom1 == self._floor_geom_id)
                        )
                    )
                )
                for geom_id in self._foot_geom_ids
            ]
        )

    def _foot_vertical_forces(self, pipeline_state, contact_force):
        geom1, geom2 = pipeline_state.contact.geom1, pipeline_state.contact.geom2
        return jp.stack([
            jp.sum(jp.where(
                ((geom1 == geom_id) & (geom2 == self._floor_geom_id))
                | ((geom2 == geom_id) & (geom1 == self._floor_geom_id)),
                contact_force[:, 2],
                0.0,
            ))
            for geom_id in self._foot_geom_ids
        ])

    def _stack_observation(
        self, observation: jax.Array, history: jax.Array, frame_size: int
    ) -> jax.Array:
        """Insert the newest frame first, matching ToddlerBot's frame stack."""
        return jp.roll(history, frame_size).at[:frame_size].set(observation)

    def _critic_landing_features(self, air_state):
        """Current reward memory: TB seconds and capped qualification progress."""
        return jp.concatenate([
            air_state["supported_air_time"] / self.config.normalization_scale,
            air_state["pending_air_time"] / self.config.normalization_scale,
            jp.minimum(air_state["stance_steps"], self._air_time_min_stance_steps).astype(jp.float32)
            / self._air_time_min_stance_steps,
        ])

    def reset(self, rng: jax.Array, command: jax.Array | None = None) -> State:
        (
            rng,
            joint_rng,
            velocity_rng,
            command_rng,
            phase_rng,
            observation_rng,
            actuator_bias_rng,
            torso_roll_rng,
            torso_pitch_rng,
            backlash_rng,
            actuator_rng,
        ) = jax.random.split(rng, 11)
        qpos = self._default_qpos.at[self._joint_qpos_indices].add(
            jax.random.uniform(
                joint_rng,
                (self.robot.actuator_count,),
                minval=-self.config.reset_joint_noise_rad,
                maxval=self.config.reset_joint_noise_rad,
            )
        )
        randomization = self.config.randomization
        if randomization.enabled:
            roll = jax.random.uniform(
                torso_roll_rng,
                (),
                minval=randomization.initial_torso_roll_rad[0],
                maxval=randomization.initial_torso_roll_rad[1],
            )
            pitch = jax.random.uniform(
                torso_pitch_rng,
                (),
                minval=randomization.initial_torso_pitch_rad[0],
                maxval=randomization.initial_torso_pitch_rad[1],
            )
            qpos = qpos.at[3:7].set(
                _quaternion_multiply(_roll_pitch_quaternion(roll, pitch), qpos[3:7])
            )
            if self._paper_recipe:
                rng, yaw_rng = jax.random.split(rng)
                yaw = jax.random.uniform(
                    yaw_rng, (), minval=randomization.initial_torso_yaw_rad[0],
                    maxval=randomization.initial_torso_yaw_rad[1],
                )
                qpos = qpos.at[3:7].set(_quaternion_multiply(
                    jp.asarray([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)]), qpos[3:7]
                ))
            if self._reset_corners is not None:
                # Changing pitch about the torso otherwise drives the toes into the floor.
                up = _inverse_rotate_vector(qpos[3:7], jp.array([0., 0., 1.]))
                qpos = qpos.at[2].set(-jp.min(self._reset_corners @ up))
        qvel = jax.random.uniform(
            velocity_rng,
            (self.sys.nv,),
            minval=-self.config.reset_velocity_noise_rad_s,
            maxval=self.config.reset_velocity_noise_rad_s,
        )
        bias_range = randomization.target_bias_rad
        actuator_target_bias = (
            jax.random.uniform(
                actuator_bias_rng,
                (self.robot.actuator_count,),
                minval=bias_range[0],
                maxval=bias_range[1],
            )
            if randomization.enabled
            else jp.zeros(self.robot.actuator_count)
        )
        if self._paper_recipe:
            actuator_target_bias *= self._active_mask
        backlash = (
            jax.random.uniform(
                backlash_rng,
                (self.robot.actuator_count,),
                minval=randomization.backlash_rad[0],
                maxval=randomization.backlash_rad[1],
            )
            if randomization.enabled
            else jp.zeros(self.robot.actuator_count)
        )
        actuator_keys = jax.random.split(actuator_rng, 6)

        def actuator_scale(key, bounds):
            return (
                jax.random.uniform(
                    key,
                    (self.robot.actuator_count,),
                    minval=bounds[0],
                    maxval=bounds[1],
                )
                if randomization.enabled
                else jp.ones(self.robot.actuator_count)
            )

        actuator_noise = {
            "kp": actuator_scale(actuator_keys[0], randomization.kp_scale),
            "kv": actuator_scale(actuator_keys[1], randomization.kv_scale),
            "torque_limit": actuator_scale(
                actuator_keys[2], randomization.torque_limit_scale
            ),
            "max_speed": actuator_scale(
                actuator_keys[3], randomization.max_speed_scale
            ),
            "brake_torque": actuator_scale(
                actuator_keys[4], randomization.brake_torque_scale
            ),
            "passive_active_ratio": actuator_scale(
                actuator_keys[5], randomization.passive_active_ratio_scale
            ),
        }
        initial_target = jp.clip(
            self._quantize_target(self._home_ctrl + actuator_target_bias),
            self._ctrl_lower,
            self._ctrl_upper,
        )
        pipeline_state = self.pipeline_init(
            qpos, qvel, ctrl=jp.zeros(self.robot.actuator_count)
        )
        command = self._sample_command(command_rng) if command is None else command
        is_walking = self._is_walking(command)
        random_phase = jax.random.uniform(phase_rng, (), maxval=_TWO_PI)
        gait_phase = jp.where(
            is_walking & self.config.randomize_gait_phase_on_reset,
            random_phase,
            0.0,
        )
        reference_heading = torso_heading(qpos[3:7] if self._paper_recipe else self._default_qpos[3:7])
        previous_action = self._home_action
        foot_contact = self._foot_contact(pipeline_state)
        desired_contact = expected_foot_contacts(
            gait_phase,
            is_walking,
            self.config.zmp_reference.single_double_support_ratio,
        )
        if self._paper_recipe:
            _, desired_contact, _ = self._zmp_reference.get_reference(0.0, command)
        imu_state = {
            "gyro_colored": jp.zeros(3),
            "gyro_bias": jp.zeros(3),
            "gravity_colored": jp.zeros(3),
            "gravity_bias": jp.zeros(3),
        }
        observation_frames, imu_state = self._observation(
            pipeline_state,
            previous_action,
            command,
            gait_phase,
            observation_rng,
            imu_state,
            backlash,
            foot_contact,
            desired_contact,
            zmp_reference_active=jp.asarray(False),
            reference_heading=reference_heading,
        )
        observation = {
            "state": self._stack_observation(
                observation_frames["state"],
                jp.zeros(
                    self._single_observation_size * self._observation_history_frames
                ),
                self._single_observation_size,
            ),
            "privileged_state": self._stack_observation(
                observation_frames["privileged_state"],
                jp.zeros(
                    self._privileged_single_observation_size
                    * self._observation_history_frames
                ),
                self._privileged_single_observation_size,
            ),
        }
        if self._critic_landing_state_size:
            observation["privileged_state"] = jp.concatenate([
                observation["privileged_state"], jp.zeros(self._critic_landing_state_size),
            ])
        zero = jp.zeros(())
        metrics = {
            "reward": zero,
            "reward_per_step": zero,
            "velocity_xy": zero,
            "velocity_tracking_per_step": zero,
            "forward_progress": zero,
            "forward_progress_per_step": zero,
            "yaw_rate": zero,
            "yaw_tracking_per_step": zero,
            "angular_velocity_xy": zero,
            "upright": zero,
            "upright_per_step": zero,
            "torso_height": zero,
            "height_tracking_per_step": zero,
            "pose": zero,
            "action_rate": zero,
            "joint_velocity": zero,
            "foot_slip": zero,
            "mechanical_power": zero,
            "actuator_torque_squared": zero,
            "feet_phase": zero,
            "contact_phase": zero,
            "both_feet_contact": zero,
            "close_feet": zero,
            "feet_orientation": zero,
            "actuator_torque_rms_nm_per_step": zero,
            "actuator_torque_peak_nm_per_step": zero,
            "sustained_torque_exposure_per_step": zero,
            "command_forward_m_s_per_step": zero,
            "forward_velocity_m_s_per_step": zero,
            "forward_velocity_error_m_s_per_step": zero,
            "lateral_velocity_m_s_per_step": zero,
            "yaw_rate_rad_s_per_step": zero,
            "yaw_rate_error_rad_s_per_step": zero,
            "torso_height_m_per_step": zero,
            "torso_tilt_rad_per_step": zero,
            "action_abs_mean_per_step": zero,
            "action_max_abs_per_step": zero,
            "action_saturation_fraction_per_step": zero,
            "action_near_boundary_fraction_per_step": zero,
            "target_excursion_from_home_rad_per_step": zero,
            "target_excursion_over_tb_range_fraction_per_step": zero,
            "target_clipping_fraction_per_step": zero,
            "target_slew_limiting_fraction_per_step": zero,
            "left_foot_contact_per_step": zero,
            "right_foot_contact_per_step": zero,
            "double_support_per_step": zero,
            "feet_phase_tracking_per_step": zero,
            "contact_phase_match_per_step": zero,
            "left_foot_height_m_per_step": zero,
            "right_foot_height_m_per_step": zero,
            "left_foot_target_height_m_per_step": zero,
            "right_foot_target_height_m_per_step": zero,
            "feet_lateral_distance_m_per_step": zero,
            "fall": zero,
            "nonfinite_state": zero,
            "left_foot_contact": zero,
            "right_foot_contact": zero,
        }
        metrics.update(
            self._motion_metrics(
                pipeline_state,
                pipeline_state,
                command,
                gait_phase,
                reference_heading,
                25,
            )
        )
        if self._paper_recipe:
            metrics.update({f"paper_reward/{name}": zero for name in vars(self.config.rewards)})
            metrics.update({name: zero for name in (
                "leg_motor_mse_rad2_per_step", "leg_motor_rmse_rad_per_step",
                "bounded_action_saturation_fraction_per_step", "standing_speed_m_s_per_step",
                "linear_push_m_s_per_step", "angular_push_rad_s_per_step",
                "left_foot_displacement_m_per_step", "right_foot_displacement_m_per_step",
                "single_support_per_step", "no_foot_support_per_step",
                "left_foot_vertical_force_n_per_step", "right_foot_vertical_force_n_per_step",
                "reference_double_support_per_step", "matched_reference_double_support_per_step",
                "foot_self_contact_per_step", "air_time_credit_s_per_step",
            )})
            if self._air_time_min_stance_steps:
                metrics.update({name: zero for name in (
                    "raw_air_time_credit_s_per_step", "candidate_air_time_s_per_step",
                    "qualified_air_time_s_per_step", "rejected_air_time_s_per_step",
                    "left_foot_stance_duration_s_per_step", "right_foot_stance_duration_s_per_step",
                )})
        metrics = {name: jp.zeros_like(value) for name, value in metrics.items()}
        info = {
            "rng": rng,
            "command": command,
            "gait_phase": gait_phase,
            "reset_command": command,
            "reset_gait_phase": gait_phase,
            "reference_heading": reference_heading,
            "reset_reference_heading": reference_heading,
            "command_age_steps": jp.asarray(25, dtype=jp.int32),
            "actuator_target_bias": actuator_target_bias,
            "actuator_noise": actuator_noise,
            "backlash": backlash,
            "imu_state": imu_state,
            "reset_imu_state": imu_state,
            "torque_exposure": jp.zeros(self.robot.actuator_count),
            "previous_action": previous_action,
            "previous_target": initial_target,
            "last_applied_target": initial_target,
            "reset_target": initial_target,
            "step_count": jp.zeros((), dtype=jp.int32),
        }
        if self._paper_recipe:
            info.update({
                "last_applied_action": self._home_action,
                "second_last_applied_action": self._home_action,
                "last_euler": torso_euler(pipeline_state.x.rot[self._root_link_index]),
                "reset_last_euler": torso_euler(pipeline_state.x.rot[self._root_link_index]),
                "previous_contact": desired_contact,
                "feet_air_time": jp.zeros(2), "feet_air_distance": jp.zeros(2),
                "initial_foot_body_z": pipeline_state.x.pos[self._foot_link_indices, 2],
                "push_linear": jp.zeros(3), "push_angular": jp.zeros(3),
            })
            if self._air_time_min_stance_steps:
                info["step_air_time"] = {
                    "supported_air_time": jp.zeros(2),
                    "pending_air_time": jp.zeros(2),
                    "stance_steps": jp.zeros(2, dtype=jp.int32),
                }
        if self.config.recovery_force_n and randomization.enabled:
            info["recovery"] = recovery.initial_recovery()
            metrics["recovery_force_n_per_step"] = zero
        return State(pipeline_state, observation, zero, zero, metrics, info)

    def _controller_torque(
        self,
        pipeline_state,
        target: jax.Array,
        actuator_noise: dict[str, jax.Array],
    ) -> jax.Array:
        """Apply WR2's PD and configured asymmetric torque-speed envelope."""
        joint_position = pipeline_state.q[self._joint_qpos_indices]
        joint_velocity = pipeline_state.qd[self._joint_qvel_indices]
        joint_acceleration = pipeline_state.qacc[self._joint_qvel_indices]
        error = target - joint_position
        kp = self._servo_kp * actuator_noise["kp"]
        kv = self._servo_kv * actuator_noise["kv"]
        passive_ratio = (
            self._servo_passive_active_ratio * actuator_noise["passive_active_ratio"]
        )
        effective_kp = jp.where(
            joint_acceleration * error < 0.0, kp * passive_ratio, kp
        )
        raw_torque = effective_kp * error - kv * joint_velocity

        torque_limit = self._servo_torque_limit_nm * actuator_noise["torque_limit"]
        max_speed = self._servo_max_speed_rad_s * actuator_noise["max_speed"]
        peak_torque_speed = jp.minimum(
            self._servo_peak_torque_speed_rad_s, max_speed - 1e-6
        )
        speed = jp.abs(joint_velocity)
        taper_fraction = jp.clip(
            (speed - peak_torque_speed)
            / jp.maximum(max_speed - peak_torque_speed, 1e-6),
            0.0,
            1.0,
        )
        acceleration_limit = torque_limit + taper_fraction * (
            self._servo_torque_at_max_speed_nm - torque_limit
        )
        acceleration_limit = jp.where(
            speed <= peak_torque_speed, torque_limit, acceleration_limit
        )
        acceleration_limit = jp.maximum(acceleration_limit, 0.0)
        brake_limit = self._servo_brake_torque_limit_nm * actuator_noise["brake_torque"]
        bounded = jp.where(
            joint_velocity > 0.0,
            jp.clip(raw_torque, -brake_limit, acceleration_limit),
            jp.clip(raw_torque, -acceleration_limit, brake_limit),
        )
        overspeed_accelerating = (speed > max_speed) & (joint_velocity * error > 0.0)
        braking = jp.where(joint_velocity > 0.0, -brake_limit, brake_limit)
        return jp.where(overspeed_accelerating, braking, bounded)

    def _pipeline_step_target(
        self,
        pipeline_state,
        target: jax.Array,
        actuator_noise: dict[str, jax.Array],
    ):
        """Hold a position target across the configured physics substeps."""

        def integrate(current, _):
            torque = self._controller_torque(current, target, actuator_noise)
            return self._pipeline.step(self.sys, current, torque, self._debug), None

        return jax.lax.scan(integrate, pipeline_state, (), self._n_frames)[0]

    def step(self, state: State, action: jax.Array) -> State:
        rng, observation_rng, command_rng = jax.random.split(state.info["rng"], 3)
        if self.config.action_delay_steps == 1:
            applied_action = state.info["previous_action"]
        elif self.config.action_delay_steps == 0:
            applied_action = action
        else:
            raise ValueError("The initial environment supports only 0 or 1 delay steps")

        policy_target = self._policy_target(applied_action)
        unconstrained_target = policy_target + state.info["actuator_target_bias"]
        desired_target = jp.clip(
            unconstrained_target, self._ctrl_lower, self._ctrl_upper
        )
        quantized_unclipped = self._quantize_target(desired_target)
        quantized_target = jp.clip(
            quantized_unclipped, self._ctrl_lower, self._ctrl_upper
        )
        previous_target = state.info["previous_target"]
        target_delta = quantized_target - previous_target
        limited_delta = jp.clip(
            target_delta,
            -self._max_command_step_rad,
            self._max_command_step_rad,
        )
        target = previous_target + limited_delta
        target = jp.clip(target, self._ctrl_lower, self._ctrl_upper)
        source = state.pipeline_state
        push_linear, push_angular = jp.zeros(3), jp.zeros(3)
        recovery_state = None
        if self.config.recovery_force_n and self.config.randomization.enabled:
            clock, force, recovering = recovery.disturbance(
                self.config, state.info, jax.random.fold_in(rng, 71)
            )
            # Set on every tick, including zero force. mjx.step preserves the
            # applied wrench across all four integration substeps.
            source = source.replace(xfrc_applied=source.xfrc_applied.at[
                self._root_link_index + 1, :2
            ].set(force))
            push_linear = push_linear.at[:2].set(
                force * self.robot.control_period_s / jp.sum(self.sys.body_mass)
            )
            recovery_state = (clock, force, recovering)
        elif self._paper_recipe and self.config.randomization.enabled and self.config.push_interval_steps:
            rng, push_lin_rng, push_ang_rng = jax.random.split(rng, 3)
            push_mask = jp.mod(state.info["step_count"], self.config.push_interval_steps) == 0
            push_linear = jax.random.uniform(
                push_lin_rng, (3,), minval=-self.config.push_linear_velocity_m_s,
                maxval=self.config.push_linear_velocity_m_s,
            ) * push_mask
            push_angular = jax.random.uniform(
                push_ang_rng, (3,), minval=-self.config.push_angular_velocity_rad_s,
                maxval=self.config.push_angular_velocity_rad_s,
            ) * push_mask
            # Native Brax integrates MuJoCo qvel, while the controller reads
            # the Brax qd alias. Update both so the perturbation is simulated.
            pushed_velocity = source.qd.at[:3].add(push_linear).at[3:6].add(push_angular)
            source = source.replace(qd=pushed_velocity, qvel=pushed_velocity)
        pipeline_state = self._pipeline_step_target(source, target, state.info["actuator_noise"])
        if self._paper_recipe:
            return self._paper_step(
                state, action, applied_action, pipeline_state, target, rng,
                observation_rng, command_rng, push_linear, push_angular,
                unconstrained_target, desired_target, quantized_unclipped,
                quantized_target, target_delta, limited_delta, recovery_state,
            )
        torso_quat, angular_velocity, linear_velocity, projected_gravity = (
            self._kinematic_observation(pipeline_state)
        )
        joint_position = pipeline_state.q[self._joint_qpos_indices]
        joint_velocity = pipeline_state.qd[self._joint_qvel_indices]
        command = state.info["command"]
        is_walking = self._is_walking(command)
        # ToddlerBot's gait clock is an episode clock: standing only changes
        # the desired foot state; it does not pause or restart phase.
        gait_phase = jp.mod(
            state.info["gait_phase"] + self._gait_phase_increment,
            _TWO_PI,
        )

        velocity_xy = jp.exp(
            -jp.sum(jp.square(linear_velocity[:2] - command[:2]))
            / self.config.velocity_reward_sigma**2
        )
        forward_progress = normalized_signed_forward_progress(
            linear_velocity[0], command[0], is_walking
        )
        yaw_rate = jp.exp(
            -jp.square(angular_velocity[2] - command[2])
            / self.config.yaw_tracking_sigma**2
        )
        angular_velocity_xy_cost = jp.sum(jp.square(angular_velocity[:2]))
        torso_tilt_rad = jp.arccos(jp.clip(-projected_gravity[2], -1.0, 1.0))
        reference_heading = (
            state.info["reference_heading"] + command[2] * self.robot.control_period_s
        )
        heading_delta = reference_heading - torso_heading(self._default_qpos[3:7])
        reference_rotation = _quaternion_multiply(
            jp.asarray(
                [jp.cos(heading_delta / 2), 0.0, 0.0, jp.sin(heading_delta / 2)]
            ),
            self._default_qpos[3:7],
        )
        orientation_error = (
            torso_orientation_error(torso_quat, reference_rotation)
            if self.config.heading_observation
            else torso_tilt_rad
        )
        upright = jp.exp(-20.0 * jp.square(orientation_error))
        torso_height = jp.exp(
            -jp.square(
                pipeline_state.x.pos[self._root_link_index, 2]
                - self.config.target_torso_height_m
            )
            / self.config.height_tracking_sigma**2
        )
        pose = jp.sum(jp.square(joint_position - self._home_ctrl) * self._pose_weights)
        requested_active_target = self._policy_target(action)[self._active_indices]
        action_rate = normalized_action_rate_cost(
            action,
            state.info["previous_action"],
        )
        joint_velocity_cost = jp.sum(jp.square(joint_velocity))
        foot_contact = self._foot_contact(pipeline_state)
        desired_foot_height = expected_foot_heights(
            gait_phase,
            self.config.swing_height_m,
            is_walking,
        )
        foot_height = (
            pipeline_state.site_xpos[self._foot_site_ids, 2] - self._home_foot_site_z
        )
        foot_height_error_squared = jp.sum(jp.square(foot_height - desired_foot_height))
        feet_phase = jp.exp(
            -foot_height_error_squared / self.config.feet_phase_tracking_sigma_m2
        ) * (1.0 + jp.max(desired_foot_height) / self.config.swing_height_m)
        desired_contact = expected_foot_contacts(
            gait_phase,
            is_walking,
            self.config.zmp_reference.single_double_support_ratio,
        )
        contact_phase = jp.mean((foot_contact == desired_contact).astype(jp.float32))
        both_feet_contact = is_walking.astype(jp.float32) * jp.all(foot_contact).astype(
            jp.float32
        )

        foot_delta_world = (
            pipeline_state.site_xpos[self._foot_site_ids[1]]
            - pipeline_state.site_xpos[self._foot_site_ids[0]]
        )
        feet_lateral_distance_m = feet_lateral_distance(torso_quat, foot_delta_world)
        close_feet = (
            feet_lateral_distance_m < self.config.min_feet_lateral_distance_m
        ).astype(jp.float32)
        foot_projected_gravity = jax.vmap(_inverse_rotate_vector)(
            pipeline_state.x.rot[self._foot_link_indices],
            jp.broadcast_to(jp.array([0.0, 0.0, -1.0]), (2, 3)),
        )
        feet_orientation = feet_orientation_error(
            foot_projected_gravity,
            self._home_foot_projected_gravity,
        )
        foot_velocity_xy = pipeline_state.xd.vel[self._foot_link_indices, :2]
        foot_slip = jp.sum(
            foot_contact.astype(foot_velocity_xy.dtype)
            * jp.sum(jp.square(foot_velocity_xy), axis=1)
        )
        mechanical_power = jp.sum(
            jp.abs(pipeline_state.actuator_force * joint_velocity)
        )
        actuator_torque_squared = jp.sum(jp.square(pipeline_state.actuator_force))
        actuator_torque_rms_nm = jp.sqrt(
            jp.mean(jp.square(pipeline_state.actuator_force))
        )
        actuator_torque_peak_nm = jp.max(jp.abs(pipeline_state.actuator_force))
        normalized_torque_squared = jp.square(
            pipeline_state.actuator_force / self._torque_exposure_reference_nm
        )
        torque_exposure = (
            self._torque_exposure_decay * state.info["torque_exposure"]
            + (1.0 - self._torque_exposure_decay) * normalized_torque_squared
        )
        sustained_torque_exposure = jp.max(torque_exposure)

        weights = self.config.rewards
        reward_rate = (
            weights.velocity_xy * velocity_xy
            + weights.forward_progress * forward_progress
            + weights.yaw_rate * yaw_rate
            + weights.angular_velocity_xy * angular_velocity_xy_cost
            + weights.upright * upright
            + weights.torso_height * torso_height
            + weights.alive
            + weights.pose * pose
            + weights.action_rate * action_rate
            + weights.joint_velocity * joint_velocity_cost
            + weights.foot_slip * foot_slip
            + weights.mechanical_power * mechanical_power
            + weights.actuator_torque_squared * actuator_torque_squared
            + weights.feet_phase * feet_phase
            + weights.contact_phase * contact_phase
            + weights.both_feet_contact * both_feet_contact
            + weights.close_feet * close_feet
            + weights.feet_orientation * feet_orientation
        )
        # ToddlerBot treats configured weights as reward rates and integrates
        # them over the control period before passing the result to PPO.
        reward = reward_rate * self.robot.control_period_s

        step_count = state.info["step_count"] + 1
        torso_z = pipeline_state.x.pos[self._root_link_index, 2]
        unhealthy = torso_height_unhealthy(
            torso_z,
            self.config.terminate_height_m,
            self.config.terminate_max_height_m,
        )
        nonfinite = ~jp.all(jp.isfinite(pipeline_state.q))
        timeout = step_count >= self.config.episode_length
        terminal = unhealthy | nonfinite
        done = terminal.astype(jp.float32)
        active_count = float(self.action_size)
        action_abs_mean = jp.mean(jp.abs(action))
        action_max_abs = jp.max(jp.abs(action))
        normalized_requested_target = (
            requested_active_target - self._active_target_midpoint
        ) / self._active_target_half_range
        target_near_boundary = jp.abs(normalized_requested_target) >= 0.90
        target_excursion = jp.abs(
            requested_active_target - self._home_ctrl[self._active_indices]
        )
        target_excursion_mean = jp.mean(target_excursion)
        target_excursion_over_tb_range = target_excursion > 0.25
        target_clipping = (
            jp.abs(
                unconstrained_target[self._active_indices]
                - desired_target[self._active_indices]
            )
            > 1e-7
        ) | (
            jp.abs(
                quantized_unclipped[self._active_indices]
                - quantized_target[self._active_indices]
            )
            > 1e-7
        )
        target_slew_limiting = (
            jp.abs(
                target_delta[self._active_indices] - limited_delta[self._active_indices]
            )
            > 1e-7
        )
        target_clipping_fraction = jp.sum(target_clipping) / active_count
        target_slew_limiting_fraction = jp.sum(target_slew_limiting) / active_count
        # An unbounded residual has no artificial +/-1 policy boundary.
        # Saturation means that a physical target reached a safe joint limit.
        action_saturation_fraction = jp.sum(target_clipping) / active_count
        action_near_boundary_fraction = (
            jp.sum(target_near_boundary | target_clipping) / active_count
        )
        target_excursion_over_tb_range_fraction = (
            jp.sum(target_excursion_over_tb_range) / active_count
        )

        next_command = self._next_command(step_count, command, command_rng)
        mode_changed = self._is_walking(next_command) != is_walking
        next_command_age = jp.where(
            mode_changed, 0, state.info["command_age_steps"] + 1
        )
        next_is_walking = self._is_walking(next_command)
        next_gait_phase = gait_phase
        next_desired_contact = expected_foot_contacts(
            next_gait_phase,
            next_is_walking,
            self.config.zmp_reference.single_double_support_ratio,
        )
        observation_frames, imu_state = self._observation(
            pipeline_state,
            action,
            next_command,
            next_gait_phase,
            observation_rng,
            state.info["imu_state"],
            state.info["backlash"],
            foot_contact,
            next_desired_contact,
            reference_heading=reference_heading,
        )
        observation = {
            "state": self._stack_observation(
                observation_frames["state"],
                state.obs["state"],
                self._single_observation_size,
            ),
            "privileged_state": self._stack_observation(
                observation_frames["privileged_state"],
                state.obs["privileged_state"],
                self._privileged_single_observation_size,
            ),
        }
        reset_episode = terminal | timeout

        def reset_if_done(current, reset):
            return jp.where(reset_episode, reset, current)

        reset_imu_state = jax.tree.map(
            reset_if_done,
            imu_state,
            state.info["reset_imu_state"],
        )
        info = {
            **state.info,
            "rng": rng,
            # Brax AutoReset restores only the initial pipeline state and
            # observation. Reset WR2's recurrent episode state here so a
            # timeout/fall cannot become a permanent one-step episode.
            "command": reset_if_done(next_command, state.info["reset_command"]),
            "gait_phase": reset_if_done(
                next_gait_phase, state.info["reset_gait_phase"]
            ),
            "reference_heading": reset_if_done(
                reference_heading, state.info["reset_reference_heading"]
            ),
            "command_age_steps": reset_if_done(
                next_command_age, jp.asarray(25, dtype=jp.int32)
            ),
            "previous_action": reset_if_done(action, self._home_action),
            "previous_target": reset_if_done(target, state.info["reset_target"]),
            # Preserve the terminal tick's delivered command for diagnostics.
            "last_applied_target": target,
            "imu_state": reset_imu_state,
            "torque_exposure": reset_if_done(
                torque_exposure, jp.zeros_like(torque_exposure)
            ),
            "step_count": reset_if_done(step_count, jp.zeros_like(step_count)),
        }
        metrics = {
            "reward": reward,
            "reward_per_step": reward,
            "velocity_xy": velocity_xy,
            "velocity_tracking_per_step": velocity_xy,
            "forward_progress": forward_progress,
            "forward_progress_per_step": forward_progress,
            "yaw_rate": yaw_rate,
            "yaw_tracking_per_step": yaw_rate,
            "angular_velocity_xy": -angular_velocity_xy_cost,
            "upright": upright,
            "upright_per_step": upright,
            "torso_height": torso_height,
            "height_tracking_per_step": torso_height,
            "pose": -pose,
            "action_rate": -action_rate,
            "joint_velocity": -joint_velocity_cost,
            "foot_slip": -foot_slip,
            "mechanical_power": -mechanical_power,
            "actuator_torque_squared": -actuator_torque_squared,
            "feet_phase": feet_phase,
            "contact_phase": contact_phase,
            "both_feet_contact": -both_feet_contact,
            "close_feet": -close_feet,
            "feet_orientation": -feet_orientation,
            "actuator_torque_rms_nm_per_step": actuator_torque_rms_nm,
            "actuator_torque_peak_nm_per_step": actuator_torque_peak_nm,
            "sustained_torque_exposure_per_step": sustained_torque_exposure,
            "command_forward_m_s_per_step": command[0],
            "forward_velocity_m_s_per_step": linear_velocity[0],
            "forward_velocity_error_m_s_per_step": jp.abs(
                linear_velocity[0] - command[0]
            ),
            "lateral_velocity_m_s_per_step": linear_velocity[1],
            "yaw_rate_rad_s_per_step": angular_velocity[2],
            "yaw_rate_error_rad_s_per_step": jp.abs(angular_velocity[2] - command[2]),
            "torso_height_m_per_step": torso_z,
            "torso_tilt_rad_per_step": torso_tilt_rad,
            "action_abs_mean_per_step": action_abs_mean,
            "action_max_abs_per_step": action_max_abs,
            "action_saturation_fraction_per_step": action_saturation_fraction,
            "action_near_boundary_fraction_per_step": (action_near_boundary_fraction),
            "target_excursion_from_home_rad_per_step": target_excursion_mean,
            "target_excursion_over_tb_range_fraction_per_step": (
                target_excursion_over_tb_range_fraction
            ),
            "target_clipping_fraction_per_step": target_clipping_fraction,
            "target_slew_limiting_fraction_per_step": target_slew_limiting_fraction,
            "left_foot_contact_per_step": foot_contact[0].astype(jp.float32),
            "right_foot_contact_per_step": foot_contact[1].astype(jp.float32),
            "double_support_per_step": both_feet_contact,
            "feet_phase_tracking_per_step": feet_phase,
            "contact_phase_match_per_step": contact_phase,
            "left_foot_height_m_per_step": foot_height[0],
            "right_foot_height_m_per_step": foot_height[1],
            "left_foot_target_height_m_per_step": desired_foot_height[0],
            "right_foot_target_height_m_per_step": desired_foot_height[1],
            "feet_lateral_distance_m_per_step": feet_lateral_distance_m,
            "fall": unhealthy.astype(jp.float32),
            "nonfinite_state": nonfinite.astype(jp.float32),
            "left_foot_contact": foot_contact[0].astype(jp.float32),
            "right_foot_contact": foot_contact[1].astype(jp.float32),
        }
        metrics.update(
            self._motion_metrics(
                state.pipeline_state,
                pipeline_state,
                command,
                gait_phase,
                reference_heading,
                state.info["command_age_steps"],
            )
        )
        return state.replace(
            pipeline_state=pipeline_state,
            obs=observation,
            reward=reward,
            done=done,
            metrics=metrics,
            info=info,
        )

    def _paper_step(self, state, action, applied_action, pipeline, target, rng,
                    observation_rng, command_rng, push_linear, push_angular,
                    unconstrained_target, desired_target, quantized_unclipped,
                    quantized_target, target_delta, limited_delta, recovery_state=None):
        """TB's reference/observation/reward timing with WR2's physical controller."""
        dt = self.robot.control_period_s
        time_s = state.info["step_count"] * dt
        phase = jp.mod(_TWO_PI * time_s / self.config.gait_cycle_s, _TWO_PI)
        command = state.info["command"]
        reference, reference_contact, reference_height = self._zmp_reference.get_reference(time_s, command)
        quat, angular, linear, gravity = self._kinematic_observation(pipeline)
        euler = torso_euler(quat)
        unwrapped_euler = state.info["last_euler"] + jp.mod(euler - state.info["last_euler"] + np.pi, _TWO_PI) - np.pi
        heading = state.info["reference_heading"] + command[2] * dt
        pitch = self.config.walking_torso_pitch_rad
        reference_quat = paper_torso_reference(
            heading, command, time_s, pitch,
            self._default_qpos[3:7] if self.robot.standing_pose_rad is not None else None,
        )
        orientation_error = torso_orientation_error(quat, reference_quat)
        motor = pipeline.q[self._joint_qpos_indices]
        motor_velocity = pipeline.qd[self._joint_qvel_indices]
        forces = self._contact_forces(pipeline)
        contact = self._foot_contact(pipeline, forces)
        foot_vertical_forces = self._foot_vertical_forces(pipeline, forces)
        geom1, geom2 = pipeline.contact.geom1, pipeline.contact.geom2
        collision_active = (
            (pipeline.contact.dist < 0) & (jp.linalg.norm(forces[:, :3], axis=1) > 0.1)
            & (geom1 != self._floor_geom_id) & (geom2 != self._floor_geom_id)
        )
        foot_pair = (
            ((geom1 == self._foot_geom_ids[0]) & (geom2 == self._foot_geom_ids[1]))
            | ((geom1 == self._foot_geom_ids[1]) & (geom2 == self._foot_geom_ids[0]))
        )
        # Native TB counts both directions of each collider pair. Multiple
        # contact points on one pair still represent one collision.
        pairs = jp.minimum(geom1, geom2) * self.sys.ngeom + jp.maximum(geom1, geom2)
        collision_count = 2 * jp.sum(jp.zeros(self.sys.ngeom**2, dtype=jp.bool_).at[pairs].max(collision_active))
        foot_positions = pipeline.x.pos[self._foot_link_indices]
        foot_distance = jp.abs(_inverse_rotate_vector(quat, foot_positions[0] - foot_positions[1])[1])
        foot_velocity = pipeline.xd.vel[self._foot_link_indices, :2]
        torso_z = pipeline.x.pos[self._root_link_index, 2]
        unhealthy = torso_height_unhealthy(torso_z, self.config.terminate_height_m, self.config.terminate_max_height_m)
        nonfinite = ~(jp.all(jp.isfinite(pipeline.q)) & jp.all(jp.isfinite(pipeline.qd)) & jp.all(jp.isfinite(action)))
        terminal = unhealthy | nonfinite
        terms = paper_reward_terms(
            motor_position=motor, home_position=self._home_ctrl, reference_position=reference,
            leg_indices=self._active_indices, alignment_indices=self._paper_alignment_indices,
            motor_velocity=motor_velocity, torque=pipeline.actuator_force,
            linear_velocity=linear, angular_velocity=angular, command=command,
            orientation_error=orientation_error, euler=euler, action=action,
            reference_pitch=torso_euler(reference_quat)[1] if pitch else 0.0,
            last_action=state.info["last_applied_action"], second_last_action=state.info["second_last_applied_action"],
            contact=contact, previous_contact=state.info["previous_contact"],
            reference_contact=reference_contact, air_time=state.info["feet_air_time"],
            air_distance=state.info["feet_air_distance"], foot_velocity_xy=foot_velocity,
            foot_distance=foot_distance, foot_distance_scale=self._feet_size_ratio,
            minimum_foot_distance=self.config.min_feet_lateral_distance_m,
            maximum_foot_distance=self.config.max_feet_lateral_distance_m,
            collision_count=collision_count, terminal=terminal,
            scale=self.config.normalization_scale,
            deadzone=self.config.command_active_threshold_m_s / self.config.normalization_scale,
        )
        if self.config.reference_frame_xy_tracking:
            # Pitch belongs to posture. Including it here projects vertical
            # velocity onto the commanded horizontal forward direction.
            reference_linear = _inverse_rotate_vector(
                heading_quaternion(heading), pipeline.xd.vel[self._root_link_index],
            ) / self.config.normalization_scale
            terms["lin_vel_xy"] = jp.exp(-100 * jp.sum(
                (reference_linear[:2] - command[:2] / self.config.normalization_scale) ** 2
            ))
        if self._air_time_min_stance_steps:
            scale = self.config.normalization_scale
            active = jp.linalg.norm(command * jp.asarray([1 / scale, 1 / scale, scale])) > (
                self.config.command_active_threshold_m_s / scale
            )
            step_air_time, air_metrics = qualified_air_time_step(
                state.info["step_air_time"], contact, active,
                dt=dt, minimum_stance_steps=self._air_time_min_stance_steps,
                discount_compensation=self._air_time_discount_compensation,
            )
            raw_air_credit = terms["feet_air_time"]
            terms["feet_air_time"] = air_metrics["air_time_credit_s_per_step"]
        weighted = {name: getattr(self.config.rewards, name) * value for name, value in terms.items()}
        if recovery_state is not None:
            clock, force, recovering = recovery_state
            # Allow a corrective step for one gait cycle after a push. Keep
            # tracking, collision and energy terms active throughout.
            weighted["leg_motor_pos"] *= jp.where(recovering, 0.5, 1.0)
            weighted["recovery"] = self.config.rewards.recovery * jp.where(
                recovering & ~terminal, terms["torso_quat"] * terms["lin_vel_xy"], 0.0
            )
        reward = sum(weighted.values()) * dt
        frames, imu = self._observation(
            pipeline, state.info["last_applied_action"], command, phase, observation_rng,
            state.info["imu_state"], state.info["backlash"], contact, reference_contact,
            reference_heading=heading,
            reference_time_s=time_s, last_euler=state.info["last_euler"],
            push_linear=push_linear, push_angular=push_angular,
        )
        if self.config.max_encoder_age_s and self.config.randomization.enabled:
            previous = state.pipeline_state
            ages = jax.random.uniform(
                jax.random.fold_in(observation_rng, 72),
                motor.shape,
                maxval=self.config.max_encoder_age_s / dt,
            )
            frames["state"] = recovery.delayed_encoders(
                frames["state"],
                jp.concatenate(
                    [
                        previous.q[self._joint_qpos_indices],
                        previous.qd[self._joint_qvel_indices]
                        * self._joint_velocity_observation_scale,
                    ]
                ),
                jp.concatenate(
                    [motor, motor_velocity * self._joint_velocity_observation_scale]
                ),
                ages,
            )
        observation = {
            name: self._stack_observation(
                frames[name],
                state.obs[name][:-self._critic_landing_state_size]
                if name == "privileged_state" and self._critic_landing_state_size else state.obs[name],
                size,
            )
            for name, size in (("state", self._single_observation_size),
                               ("privileged_state", self._privileged_single_observation_size))
        }
        if self._critic_landing_state_size:
            # Append current memory after the historical frames, before checking
            # finiteness. It belongs to the next state used for bootstrapping.
            observation["privileged_state"] = jp.concatenate([
                observation["privileged_state"], self._critic_landing_features(step_air_time),
            ])
        nonfinite |= ~jp.isfinite(reward) | ~jp.all(jp.isfinite(observation["state"])) | ~jp.all(jp.isfinite(observation["privileged_state"]))
        terminal |= nonfinite
        step_count = state.info["step_count"] + 1
        reset_episode = terminal | (step_count >= self.config.episode_length)
        next_command = self._next_command(step_count, command, command_rng)
        mode_changed = self._is_walking(next_command) != self._is_walking(command)
        age = jp.where(mode_changed, 0, state.info["command_age_steps"] + 1)
        recovery_steps = round(25 * self.config.normalization_scale)

        def reset_if_done(current, reset):
            return jp.where(reset_episode, reset, current)

        torque_squared = jp.square(pipeline.actuator_force)
        exposure = self._torque_exposure_decay * state.info["torque_exposure"] + (1 - self._torque_exposure_decay) * torque_squared / self._torque_exposure_reference_nm**2
        info = {
            **state.info, "rng": rng,
            "command": reset_if_done(next_command, state.info["reset_command"]),
            "gait_phase": reset_if_done(phase, state.info["reset_gait_phase"]),
            "reference_heading": reset_if_done(heading, state.info["reset_reference_heading"]),
            "command_age_steps": reset_if_done(age, recovery_steps),
            "previous_action": reset_if_done(action, self._home_action),
            "last_applied_action": reset_if_done(applied_action, self._home_action),
            "second_last_applied_action": reset_if_done(state.info["last_applied_action"], self._home_action),
            "previous_target": reset_if_done(target, state.info["reset_target"]),
            "last_applied_target": target,
            "last_euler": reset_if_done(unwrapped_euler, state.info["reset_last_euler"]),
            "previous_contact": reset_if_done(contact, jp.ones(2, dtype=jp.bool_)),
            "feet_air_time": reset_if_done((state.info["feet_air_time"] + dt) * ~contact, jp.zeros(2)),
            "feet_air_distance": reset_if_done((state.info["feet_air_distance"] + foot_positions[:, 2] - state.info["initial_foot_body_z"]) * ~contact, jp.zeros(2)),
            "push_linear": reset_if_done(push_linear, jp.zeros(3)),
            "push_angular": reset_if_done(push_angular, jp.zeros(3)),
            "torque_exposure": reset_if_done(exposure, jp.zeros_like(exposure)),
            "imu_state": imu,
            "step_count": reset_if_done(step_count, jp.zeros_like(step_count)),
        }
        if self._air_time_min_stance_steps:
            info["step_air_time"] = jax.tree.map(
                lambda value: reset_if_done(value, jp.zeros_like(value)), step_air_time
            )
        if self._critic_landing_state_size:
            observation["privileged_state"] = observation["privileged_state"].at[-6:].set(
                self._critic_landing_features(info["step_air_time"])
            )
        active = self._active_indices
        clipped = (jp.abs(unconstrained_target[active] - desired_target[active]) > 1e-7) | (jp.abs(quantized_unclipped[active] - quantized_target[active]) > 1e-7)
        slew = jp.abs(target_delta[active] - limited_delta[active]) > 1e-7
        foot_height = pipeline.site_xpos[self._foot_site_ids, 2] - self._home_foot_site_z
        displacement = jp.linalg.norm(foot_positions[:, :2] - state.pipeline_state.x.pos[self._foot_link_indices, :2], axis=1)
        # Keep the metrics tree stable through reset and JAX scans.
        metrics = {name: jp.zeros_like(value) for name, value in state.metrics.items()}
        if recovery_state is not None:
            info["recovery"] = clock
            metrics["recovery_force_n_per_step"] = jp.linalg.norm(force)
        metrics.update({f"paper_reward/{name}": value * dt for name, value in weighted.items()})
        metrics.update({
            "reward": reward, "reward_per_step": reward,
            "velocity_xy": terms["lin_vel_xy"], "velocity_tracking_per_step": terms["lin_vel_xy"],
            "yaw_rate": terms["ang_vel_z"], "yaw_tracking_per_step": terms["ang_vel_z"],
            "upright": terms["torso_quat"], "upright_per_step": terms["torso_quat"],
            "action_rate": terms["leg_action_rate"], "foot_slip": terms["feet_slip"],
            "actuator_torque_squared": -jp.sum(torque_squared),
            "actuator_torque_rms_nm_per_step": jp.sqrt(jp.mean(torque_squared)),
            "actuator_torque_peak_nm_per_step": jp.max(jp.abs(pipeline.actuator_force)),
            "sustained_torque_exposure_per_step": jp.max(exposure),
            "command_forward_m_s_per_step": command[0],
            "forward_velocity_m_s_per_step": linear[0],
            "forward_velocity_error_m_s_per_step": jp.abs(linear[0] - command[0]),
            "lateral_velocity_m_s_per_step": linear[1],
            "yaw_rate_rad_s_per_step": angular[2], "yaw_rate_error_rad_s_per_step": jp.abs(angular[2] - command[2]),
            "torso_height_m_per_step": torso_z,
            "torso_tilt_rad_per_step": jp.arccos(jp.clip(-gravity[2], -1, 1)),
            "action_abs_mean_per_step": jp.mean(jp.abs(action)), "action_max_abs_per_step": jp.max(jp.abs(action)),
            "action_saturation_fraction_per_step": jp.mean(clipped.astype(jp.float32)),
            "action_near_boundary_fraction_per_step": jp.mean((jp.abs(action) >= 0.9).astype(jp.float32)),
            "bounded_action_saturation_fraction_per_step": jp.mean((jp.abs(action) >= 0.99).astype(jp.float32)),
            "target_clipping_fraction_per_step": jp.mean(clipped.astype(jp.float32)),
            "target_slew_limiting_fraction_per_step": jp.mean(slew.astype(jp.float32)),
            "target_excursion_from_home_rad_per_step": jp.mean(jp.abs(self._policy_target(action)[active] - self._home_ctrl[active])),
            "left_foot_contact_per_step": contact[0].astype(jp.float32),
            "right_foot_contact_per_step": contact[1].astype(jp.float32),
            "double_support_per_step": jp.all(contact).astype(jp.float32),
            "single_support_per_step": jp.logical_xor(contact[0], contact[1]).astype(jp.float32),
            "no_foot_support_per_step": (~jp.any(contact)).astype(jp.float32),
            "left_foot_vertical_force_n_per_step": foot_vertical_forces[0],
            "right_foot_vertical_force_n_per_step": foot_vertical_forces[1],
            "reference_double_support_per_step": jp.all(reference_contact).astype(jp.float32),
            "matched_reference_double_support_per_step": (
                jp.all(reference_contact) & jp.all(contact)
            ).astype(jp.float32),
            "foot_self_contact_per_step": jp.any(collision_active & foot_pair).astype(jp.float32),
            "air_time_credit_s_per_step": terms["feet_air_time"],
            "contact_phase_match_per_step": terms["feet_contact"] / 2,
            "left_foot_height_m_per_step": foot_height[0], "right_foot_height_m_per_step": foot_height[1],
            "left_foot_target_height_m_per_step": reference_height[0], "right_foot_target_height_m_per_step": reference_height[1],
            "feet_lateral_distance_m_per_step": foot_distance,
            "fall": unhealthy.astype(jp.float32), "nonfinite_state": nonfinite.astype(jp.float32),
            "left_foot_contact": contact[0].astype(jp.float32), "right_foot_contact": contact[1].astype(jp.float32),
            "leg_motor_mse_rad2_per_step": -terms["leg_motor_pos"],
            "leg_motor_rmse_rad_per_step": jp.sqrt(-terms["leg_motor_pos"]),
            "standing_speed_m_s_per_step": jp.where(self._is_walking(command), 0.0, jp.linalg.norm(linear[:2])),
            "linear_push_m_s_per_step": jp.linalg.norm(push_linear), "angular_push_rad_s_per_step": jp.linalg.norm(push_angular),
            "left_foot_displacement_m_per_step": displacement[0], "right_foot_displacement_m_per_step": displacement[1],
        })
        if self._air_time_min_stance_steps:
            metrics.update(air_metrics)
            metrics["raw_air_time_credit_s_per_step"] = raw_air_credit
        metrics.update(self._motion_metrics(state.pipeline_state, pipeline, command, phase, heading, state.info["command_age_steps"]))
        return state.replace(pipeline_state=pipeline, obs=observation, reward=reward,
                             done=terminal.astype(jp.float32), metrics=metrics, info=info)

    def _motion_metrics(self, previous, current, command, phase, heading, age):
        """Trace path motion and conditional tracking without changing rewards."""
        _, _, velocity, _ = self._kinematic_observation(current)
        yaw = torso_heading(current.x.rot[self._root_link_index]) - heading
        delta = (
            current.x.pos[self._root_link_index] - previous.x.pos[self._root_link_index]
        )
        path_delta = jp.asarray(
            [
                jp.cos(heading) * delta[0] + jp.sin(heading) * delta[1],
                -jp.sin(heading) * delta[0] + jp.cos(heading) * delta[1],
            ]
        )
        error = jp.abs(velocity[0] - command[0])
        xy_error = jp.linalg.norm(velocity[:2] - command[:2])
        walking = self._is_walking(command)
        recovery_steps = round(25 * self.config.normalization_scale) if getattr(self.config, "recipe", "legacy") == "tb_paper" else 25
        result = {
            "heading_error_rad_per_step": jp.abs(jp.arctan2(jp.sin(yaw), jp.cos(yaw))),
            "path_forward_displacement_m": path_delta[0],
            "path_lateral_displacement_m": path_delta[1],
            "forward_velocity_squared_per_step": velocity[0] ** 2,
            "xy_velocity_error_m_s_per_step": xy_error,
            "lateral_velocity_error_m_s_per_step": jp.abs(velocity[1] - command[1]),
            "command_lateral_m_s_per_step": command[1],
        }
        categories = {
            "standing": ~walking,
            "walking": walking,
            "start": walking & (age < recovery_steps),
            "stop": (~walking) & (age < recovery_steps),
        }
        for name, active in categories.items():
            result[f"{name}_sample_count"] = active.astype(jp.float32)
            result[f"{name}_velocity_error_sum"] = jp.where(active, error, 0.0)
            result[f"{name}_xy_velocity_error_sum"] = jp.where(active, xy_error, 0.0)
            result[f"{name}_lateral_velocity_error_sum"] = jp.where(
                active, jp.abs(velocity[1] - command[1]), 0.0
            )
            result[f"{name}_lateral_velocity_sum"] = jp.where(active, velocity[1], 0.0)
        for index in range(4):
            active = walking & (jp.floor(jp.mod(phase, _TWO_PI) * 4 / _TWO_PI) == index)
            result[f"phase{index}_sample_count"] = active.astype(jp.float32)
            result[f"phase{index}_velocity_sum"] = jp.where(
                active, velocity[0], 0.0
            )
            result[f"phase{index}_velocity_error_sum"] = jp.where(
                active, error, 0.0
            )
        return result

    def _quantize_target(self, target: jax.Array) -> jax.Array:
        return (
            jp.round(target / self._command_resolution_rad)
            * self._command_resolution_rad
        )
