"""NumPy preprocessing matching walking_env.py's Paper transition timing."""

import numpy as np

from wr2.sensing.imu import normalize_quaternion_wxyz
from wr2.sim.interface import _vector, update_wr2_observation_history


def torso_euler(quaternion):
    w, x, y, z = normalize_quaternion_wxyz(quaternion)
    return np.asarray(
        [
            np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ],
        dtype=np.float32,
    )


class WalkPolicy:
    def __init__(self, contract, actor, *, action_delay_steps, tempo_divisor=1):
        if action_delay_steps not in (0, 1):
            raise ValueError("Runtime action delay must be zero or one step")
        if type(tempo_divisor) is not int or tempo_divisor not in (1, 2):
            raise ValueError("Expected normal or half tempo")
        self.contract, self.actor = contract, actor
        self.action_delay_steps = action_delay_steps
        self.tempo_divisor = tempo_divisor
        # A saved physical start pose must not change a trained actor's input
        # normalization or residual action center.
        self.standing_target = contract.observation_home_rad
        self.gait_cycle_s = contract.gait_cycle_s * tempo_divisor
        self.history_length = 1 + (contract.history_frames - 1) * tempo_divisor
        self.max_target_step_rad = contract.max_target_step_rad
        if tempo_divisor == 2:
            unit = contract.command_resolution_rad
            self.max_target_step_rad = (
                int(contract.max_target_step_rad / unit / 2) * unit
            )
        self.reset()

    def reset(self):
        c = self.contract
        self.step_index = 0
        self.reference_heading = 0.0
        self.last_euler = None
        self.history = np.zeros(self.history_length * c.frame_size, dtype=np.float32)
        # _paper_step builds the next frame using the OLD last_applied_action.
        # Its observation feedback therefore lags emissions by delay + 2 ticks.
        self.actions = [
            np.zeros(len(c.active_indices), dtype=np.float32)
            for _ in range(c.training_action_delay_steps + 2)
        ]
        self.pending_action = np.zeros(len(c.active_indices), dtype=np.float32)
        self.previous_target = self.quantize(self.standing_target)

    def quantize(self, target):
        c = self.contract
        return np.clip(
            np.round(np.asarray(target, dtype=np.float32) / c.command_resolution_rad)
            * c.command_resolution_rad,
            c.lower_rad,
            c.upper_rad,
        ).astype(np.float32)

    def build_observation(self, observation, command):
        c, s = self.contract, self.contract.normalization_scale
        observation.validate(len(c.actuator_names))
        command = _vector(command, 3, "command")
        if np.any(command < c.command_lower) or np.any(command > c.command_upper):
            raise ValueError("Command exceeds the trained range")
        euler = torso_euler(observation.torso_to_world_quat_wxyz)
        if self.last_euler is not None:
            euler = (
                self.last_euler
                + (euler - self.last_euler + np.pi) % (2 * np.pi)
                - np.pi
            )
        self.last_euler = euler.copy()
        # Reset phase is zero; the first post-physics Paper frame is also zero.
        phase = (
            2
            * np.pi
            * max(self.step_index - 1, 0)
            * c.control_period_s
            / self.gait_cycle_s
        )
        resting = c.zero_phase_at_rest and np.linalg.norm(command) < 1e-6
        values = [
            [0.0, 0.0] if resting else [np.sin(phase), np.cos(phase)],
            command * np.asarray([1 / s, 1 / s, s]),
            observation.joint_position_rad - c.observation_home_rad,
            observation.joint_velocity_rad_s * np.float32(0.05 * s),
            self.actions[0],
            observation.angular_velocity_torso_rad_s * s,
            euler,
        ]
        if c.heading_observation:
            error = euler[2] - self.reference_heading
            values.append([np.sin(error), np.cos(error)])
        frame = np.concatenate(values).astype(np.float32)
        self.history = update_wr2_observation_history(
            frame,
            history_frames=self.history_length,
            previous_history=self.history,
        )
        # Keep the newest sample and 50 Hz control. At half tempo the prior
        # frames are spaced 40 ms apart, preserving phase spacing across history.
        return self.history.reshape(-1, c.frame_size)[:: self.tempo_divisor].flatten()

    def step(self, observation, command):
        c = self.contract
        actor_input = self.build_observation(observation, command)
        action = _vector(
            self.actor.predict(actor_input), len(c.active_indices), "actor action"
        )
        applied = self.pending_action if self.action_delay_steps else action
        target = np.asarray(c.observation_home_rad, dtype=np.float32).copy()
        indices = np.asarray(c.active_indices)
        target[indices] = (
            np.asarray(c.action_center_rad)[indices] + c.action_scale_rad * applied
        )
        requested = target.copy()
        target = self.quantize(np.clip(target, c.lower_rad, c.upper_rad))
        delta = np.clip(
            target - self.previous_target,
            -self.max_target_step_rad,
            self.max_target_step_rad,
        )
        target = np.clip(self.previous_target + delta, c.lower_rad, c.upper_rad).astype(
            np.float32
        )
        self.previous_target = target.copy()
        self.pending_action = action.copy()
        self.actions.pop(0)
        self.actions.append(action.copy())
        self.reference_heading += float(command[2]) * c.control_period_s
        self.step_index += 1
        return target, {
            "actor_input": actor_input,
            "action": action,
            "applied_action": applied.copy(),
            "requested_rad": requested,
            "target_rad": target.copy(),
        }
