"""Raspberry Pi backend with three USB buses and calibrated SPI IMU feedback."""

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import yaml

from wr2.actuation.htd45h import Htd45hBus, SerialTransport, SerialTransportConfig
from wr2.actuation.servo_worker import ServoCalibration, ServoWorker
from wr2.sensing.icm45686_imu import (
    MAX_SAMPLE_GAP_S,
    IcmCalibration,
    Icm45686Worker,
    make_imu_worker,
    sensor_kind,
    validate_imu_config,
)
from wr2.sensing.imu import hardware_imu_mount, quaternion_multiply_wxyz
from wr2.sim.interface import RobotObservation, _vector
from wr2.sim.robot import EXTERNAL_JOINTS
from wr2.sim.standing_pose import load_pose


def check_walk_encoders(role, state, limit):
    """Allow isolated delays only while the board still supplies feedback."""
    ages = state["position_age_s"]
    if not np.isfinite(ages).all() or min(ages) < 0:
        raise RuntimeError(f"Invalid encoder timestamps on {role}")
    if min(ages) > limit:
        raise RuntimeError(f"Stale encoder feedback on all of {role}")


def check_stand_bus(role, state, limit):
    """Require live encoder feedback on each USB board during suspended motion."""
    ages = np.asarray(state["position_age_s"])
    bus_age = state["bus_age_s"]
    poll_age = state["poll_age_s"]
    if (
        not np.isfinite(ages).all()
        or np.any(ages < 0)
        or not 0 <= poll_age <= bus_age < np.inf
    ):
        raise RuntimeError(f"Invalid encoder timestamps on {role}")
    # A full retry sweep can take longer than a board's freshness window.
    # The last responding ID must have had another chance to answer.
    if poll_age > limit:
        raise RuntimeError(
            f"{role} bus unavailable. No encoder polling progress for {poll_age * 1000:.1f} ms"
        )
    if bus_age > limit and len(state.get("silent_ids", ())) == len(ages):
        raise RuntimeError(
            f"{role} bus unavailable. No fresh encoder replies from any of "
            f"{len(ages)} servos within {limit * 1000:g} ms"
        )


class ServoVoltageError(RuntimeError):
    """Preserve the rejected snapshot separately from completed observations."""

    def __init__(self, role, motors, state, checked_s, bounds, *, eeprom_index=None):
        low, high = bounds
        readings = []
        for i, motor in enumerate(motors):
            if eeprom_index is not None and i != eeprom_index:
                continue
            volts = float(state["health"][i][1])
            if volts < low or volts > high:
                readings.append(
                    dict(
                        id=motor.servo_id,
                        joint=motor.name,
                        voltage_v=volts,
                        sample_s=float(state["health_time_s"][i][1]),
                        direction="low" if volts < low else "high",
                    )
                )
        self.details = dict(
            bus=role, range_v=list(bounds), checked_s=checked_s, readings=readings
        )
        source = "operating range"
        if eeprom_index is not None:
            source = "EEPROM protection range"
            self.details["source"] = "eeprom"
        values = ", ".join(
            f"{r['joint']} (ID {r['id']}) {r['voltage_v']:.3f} V ({r['direction']})"
            for r in readings
        )
        super().__init__(
            f"Servo voltage outside the {source} on {role} ({low:g}–{high:g} V): {values}"
        )


class ServoStateError(RuntimeError):
    """Keep the sample that triggered thermal or torque protection."""

    def __init__(self, role, motors, state, checked_s, *, temperature_limit=None):
        hot = temperature_limit is not None
        field = 0 if hot else 2
        self.kind = "overtemperature" if hot else "torque_loss"
        self.readings = []
        values = state["health"][:, field]
        affected = values >= temperature_limit if hot else values != 1
        for i in np.flatnonzero(affected):
            motor = motors[i]
            reading = dict(
                id=motor.servo_id,
                joint=motor.name,
                bus=role,
                sample_s=float(state["health_time_s"][i, field]),
                checked_s=checked_s,
            )
            if hot:
                reading.update(
                    temperature_c=float(values[i]), limit_c=temperature_limit
                )
            else:
                reading["torque_on"] = bool(values[i])
            self.readings.append(reading)
        reason = "Servo temperature shutdown" if hot else "Unexpected torque disable"
        joints = ", ".join(f"{r['joint']} (ID {r['id']})" for r in self.readings)
        super().__init__(f"{reason} on {role}: {joints}")


class WalkVoltageMonitor:
    """Use each installed servo's protection limits during the attended walk."""

    def __init__(self, build, nominal, limits, warning):
        self.nominal = nominal
        self.limits = limits
        self.warning = warning
        self.last_warning = {}
        for motors in build.boards.values():
            for motor in motors:
                bounds = limits.get(motor.name) if limits else None
                if not bounds or not 0 < bounds[0] < bounds[1] < np.inf:
                    raise ValueError(
                        f"Missing or invalid EEPROM voltage limits for {motor.name}"
                    )

    def check(self, role, motors, state):
        for i, motor in enumerate(motors):
            voltage = float(state["health"][i][1])
            low, high = self.limits[motor.name]
            if low <= voltage <= high and self.nominal[0] <= voltage <= self.nominal[1]:
                continue
            stamp = float(state["health_time_s"][i][1])
            now = stamp + float(state["health_age_s"][i][1])
            if not low <= voltage <= high:
                raise ServoVoltageError(
                    role, motors, state, now, (low, high), eeprom_index=i
                )
            # One voltage sample can appear in many consecutive 50 Hz ticks.
            if self.last_warning.get(motor.name) == stamp:
                continue
            self.last_warning[motor.name] = stamp
            direction = "low" if voltage < self.nominal[0] else "high"
            self.warning(
                "servo_voltage",
                f"{role} {motor.name} (ID {motor.servo_id}) {voltage:.3f} V "
                f"({direction}, operating range {self.nominal[0]:g}–{self.nominal[1]:g} V).",
                bus=role,
                joint=motor.name,
                id=motor.servo_id,
                direction=direction,
                voltage_v=voltage,
                range_v=list(self.nominal),
                sample_s=stamp,
                checked_s=now,
            )


class StaleEncoderError(RuntimeError):
    """Some encoders are late while others on the same bus are current."""


class StaleImuError(RuntimeError):
    """Keep the rejected observation separate from the last completed tick."""

    def __init__(self, now, ages, limit, sample_count):
        super().__init__(f"Stale IMU feedback: {ages.tolist()}")
        self.details = dict(
            checked_s=now, age_s=ages.tolist(), limit_s=limit, sample_count=sample_count
        )


def positive(value, name):
    if value is None or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a measured, positive value")
    return float(value)


def startup_target(contract, measured):
    """Project a passive pose into the command range without hiding real feedback."""
    target = np.clip(measured, contract.lower_rad, contract.upper_rad).astype(
        np.float32
    )
    delta = np.abs(target - measured)
    if (
        not np.isfinite(delta).all()
        or np.max(delta) > contract.max_target_step_rad + 1e-7
    ):
        name = contract.actuator_names[int(np.argmax(delta))]
        raise RuntimeError(
            f"Reposition {name} under support. Reaching its limit would exceed one command step"
        )
    return target


@dataclass(frozen=True)
class HardwareBuild:
    config: dict
    boards: dict
    timing_qualified: bool
    standing_pose_rad: tuple[float, ...] | None = None

    @classmethod
    def load(cls, path, contract):
        config = yaml.safe_load(Path(path).read_text())
        if config["schema_version"] != 1:
            raise ValueError("Unsupported hardware configuration schema")
        boards, motors = config["boards"], config["motors"]
        direction = config.get("direction")
        if type(direction) is not int or direction not in (-1, 1):
            raise ValueError(
                "Set the shared top-level direction to +1 or -1 after measurement"
            )
        names = contract.actuator_names
        required = set(names) - EXTERNAL_JOINTS
        if (
            len(required) != 19
            or set(motors) - EXTERNAL_JOINTS != required
            or set(boards)
            != {
                "left_leg",
                "right_leg",
                "upper_body",
            }
        ):
            raise ValueError(
                "Hardware build must map all 19 HTD-45H actuators to the three buses"
            )
        expected = {
            "left_leg": {
                names[i]
                for i in contract.active_indices
                if names[i].startswith("left_")
            },
            "right_leg": {
                names[i]
                for i in contract.active_indices
                if names[i].startswith("right_")
            },
            "upper_body": {
                name
                for i, name in enumerate(names)
                if i not in contract.active_indices and name in required
            },
        }
        # Legacy Pi files can still list the head. Reserve those IDs but never
        # create bus entries for them, even if their zeros have been filled in.
        ids = {
            motors[name]["id"]
            for name in EXTERNAL_JOINTS & motors.keys()
            if type(motors[name].get("id")) is int
        }
        mapped, ports = {}, set()
        for role, board in boards.items():
            joints = [name for name in board["joints"] if name not in EXTERNAL_JOINTS]
            if set(joints) != expected[role] or len(joints) != len(expected[role]):
                raise ValueError(f"Incorrect actuator assignment for {role}")
            port = board["port"]
            if (
                not isinstance(port, str)
                or not port.startswith("/dev/")
                or port in ports
            ):
                raise ValueError(
                    "Use three distinct /dev/serial/by-id or by-path ports"
                )
            ports.add(port)
            entries = []
            for name in joints:
                value = motors[name]
                if "direction" in value:
                    raise ValueError(
                        "Use only the shared top-level direction; remove per-servo direction fields"
                    )
                sid = value["id"]
                if type(sid) is not int or not 0 <= sid <= 253 or sid in ids:
                    raise ValueError(f"Invalid or duplicate servo ID for {name}")
                ids.add(sid)
                zero = value.get("zero_unit")
                if (
                    type(zero) not in (int, float)
                    or not np.isfinite(zero)
                    or not 0 <= zero <= 1000
                ):
                    raise ValueError(f"Missing or invalid zero_unit for {name}")
                motor = ServoCalibration(name, sid, direction, zero)
                index = names.index(name)
                lower, upper = contract.lower_rad[index], contract.upper_rad[index]
                if (
                    name in ("left_shoulder_pitch", "right_shoulder_pitch")
                    and index not in contract.active_indices
                ):
                    # Walking only interpolates these shoulders from the measured
                    # pose to home. Check home and every actual target, since the
                    # CAD endpoints extend past the installed electrical travel.
                    motor.safe_units(
                        contract.observation_home_rad[index],
                        contract.command_resolution_rad,
                        lower,
                        upper,
                    )
                else:
                    for position in (lower, upper):
                        motor.units(position, contract.command_resolution_rad)
                entries.append(motor)
            mapped[role] = tuple(entries)
        timing = config["timing"]
        for name in (
            "command_timeout_s",
            "max_imu_age_s",
            "max_health_age_s",
            "health_poll_interval_s",
            "max_cycle_overrun_s",
            "max_tilt_rad",
        ):
            positive(timing[name], name)
        for role in boards:
            positive(timing["max_position_age_s"][role], f"max_position_age_s.{role}")
        if (
            timing["command_timeout_s"] <= contract.control_period_s
            or not 0 < timing["max_tilt_rad"] < np.pi / 2
        ):
            raise ValueError("Invalid command watchdog or tilt threshold")
        validate_imu_config(config)
        hardware_imu_mount(config, contract.sensor_to_torso_quat_wxyz)
        pose = load_pose(
            Path(path).parent,
            names,
            contract.lower_rad,
            contract.upper_rad,
            contract.model_sha256,
        )
        return cls(config, mapped, timing.get("qualified") is True, pose)


class RealWorld:
    def __init__(self, contract, build, *, workers=None, imu=None):
        self.contract, self.build = contract, build
        self.actuator_names = contract.actuator_names
        self.control_period_s = contract.control_period_s
        self.armed = False
        self.read_only = False
        self._temperature_warnings = set()
        self._zeroing_units = None
        self.zero_yaw = None
        self.last_diagnostics = {}
        self.workers = workers if workers is not None else {}
        if workers is None:
            timing = build.config["timing"]
            for role, motors in build.boards.items():
                bus = Htd45hBus(
                    SerialTransport(
                        SerialTransportConfig(build.config["boards"][role]["port"])
                    )
                )
                self.workers[role] = ServoWorker(
                    role,
                    bus,
                    motors,
                    command_timeout_s=timing["command_timeout_s"],
                    max_position_age_s=timing["max_position_age_s"][role],
                    health_interval_s=timing["health_poll_interval_s"],
                    move_time_ms=round(1000 * contract.control_period_s),
                )
        self.imu = (
            imu
            if imu is not None
            else make_imu_worker(
                build.config,
                hardware_imu_mount(build.config, contract.sensor_to_torso_quat_wxyz),
            )
        )

    def start(self, *, read_only=False):
        self.read_only = read_only
        for worker in self.workers.values():
            worker.read_only = read_only
            worker.start()
        self.imu.start()

    def read(self, *, suspended_stand=False, walk_voltage=None, read_only=False):
        timing, c = self.build.config["timing"], self.contract
        diagnostic = suspended_stand and self.armed
        # Missing first replies have a paired NaN / -inf sentinel in the worker.
        # Only the no-command workload can use a neutral input for such a joint.
        read_only = read_only and not self.armed
        allow_cached = diagnostic or read_only
        position, velocity = (
            # Keep the trained 21-joint observation layout. The two external
            # joints contribute zero position error and zero velocity.
            np.array(c.observation_home_rad, dtype=float),
            np.zeros(len(self.actuator_names)),
        )
        diagnostics = {"buses": {}, "unobserved_joints": sorted(EXTERNAL_JOINTS)}
        for role, worker in self.workers.items():
            state = worker.snapshot()
            now = time.monotonic()
            ages = now - state["position_time_s"]
            limit = timing["max_position_age_s"][role]
            state["position_age_s"] = ages
            if diagnostic:
                reply = state.get("last_position_reply_s", max(state["position_time_s"]))
                state["bus_age_s"] = now - reply
                state["poll_age_s"] = now - state.get("last_position_poll_s", reply)
                check_stand_bus(role, state, limit)
            invalid = ~np.isfinite(ages) | (ages < 0)
            if read_only:
                missing = np.isnan(state["position_units"]) & np.isneginf(
                    state["position_time_s"]
                )
                invalid &= ~missing
            bad = np.flatnonzero(invalid if allow_cached else invalid | (ages > limit))
            # The supported walk holds each late joint at its last target.
            # A missing bus, invalid timestamps and pre-arm reads stay strict.
            if (
                bad.size
                and self.armed
                and walk_voltage is not None
                and getattr(worker, "walk_step_units", None) is not None
            ):
                check_walk_encoders(role, state, limit)
            elif bad.size and not diagnostic:
                details = []
                for index in bad:
                    motor = worker.motors[index]
                    detail = f"{motor.name} (ID {motor.servo_id}) age {ages[index] * 1000:.2f} ms"
                    if "position_misses" in state:
                        detail += (
                            f", missed reads {state['position_misses'][index]}, "
                            f"recovered by retry {state['position_recoveries'][index]}"
                        )
                    details.append(detail)
                partial = bad.size < len(ages) and not invalid.any()
                error = StaleEncoderError if partial else RuntimeError
                raise error(
                    f"Stale encoder feedback on {role} (limit {limit * 1000:g} ms): "
                    + " | ".join(details)
                )
            health, health_ages = state["health"], now - state["health_time_s"]
            state["health_age_s"] = health_ages
            invalid_health = (
                ~np.isfinite(health) | ~np.isfinite(health_ages) | (health_ages < 0)
            )
            if read_only:
                unknown = np.isnan(health) & np.isneginf(state["health_time_s"])
                invalid_health &= ~unknown
            if invalid_health.any() or (
                not allow_cached and np.any(health_ages > timing["max_health_age_s"])
            ):
                raise RuntimeError(f"Missing or stale servo health on {role}")
            # The unarmed logger records excursions for the preflight summary.
            # The separate live check before arming and every powered read stop.
            if np.any(health[:, 0] >= c.temperature_shutdown_c):
                hot = ServoStateError(
                    role,
                    worker.motors,
                    state,
                    now,
                    temperature_limit=c.temperature_shutdown_c,
                )
                if not read_only:
                    raise hot
                for reading in hot.readings:
                    if reading["id"] not in self._temperature_warnings:
                        self._temperature_warnings.add(reading["id"])
                        print(
                            f"WARNING {reading['joint']} (ID {reading['id']}) "
                            f"at {reading['temperature_c']:g}°C. Support WR2 and cut motor power.",
                            flush=True,
                        )
            if self.armed and walk_voltage is not None:
                walk_voltage.check(role, worker.motors, state)
            elif not read_only and (
                np.any(health[:, 1] < c.voltage_range_v[0])
                or np.any(health[:, 1] > c.voltage_range_v[1])
            ):
                raise ServoVoltageError(
                    role, worker.motors, state, now, c.voltage_range_v
                )
            if self.armed and np.any(health[:, 2] != 1):
                raise ServoStateError(role, worker.motors, state, now)
            if read_only and unknown.any():
                for key in ("health", "health_time_s", "health_age_s"):
                    state[key] = np.where(unknown, None, state[key])
            if read_only and missing.any():
                for key in (
                    "position_units",
                    "velocity_units_s",
                    "position_time_s",
                    "position_age_s",
                ):
                    state[key] = np.where(missing, None, state[key])
            for i, motor in enumerate(worker.motors):
                if read_only and missing[i]:
                    diagnostics["unobserved_joints"].append(motor.name)
                    diagnostics.setdefault("neutral_input_joints", []).append(
                        motor.name
                    )
                    continue
                index = self.actuator_names.index(motor.name)
                position[index] = motor.radians(
                    state["position_units"][i], c.command_resolution_rad
                )
                velocity[index] = (
                    motor.direction
                    * state["velocity_units_s"][i]
                    * c.command_resolution_rad
                )
            diagnostics["buses"][role] = state
        if isinstance(self.imu, Icm45686Worker):
            # Pair the ICM sample counter with the timestamp from the same read.
            reading, imu_diagnostics = self.imu.read(with_diagnostics=True)
        else:
            reading = self.imu.read()
            imu_diagnostics = getattr(self.imu, "diagnostics", {})
        if reading is None:
            raise RuntimeError("Waiting for initialized IMU orientation and gyro reports")
        now = time.monotonic()
        imu_age = now - np.asarray([reading.quaternion_time_s, reading.gyro_time_s])
        max_imu_age = timing["max_imu_age_s"]
        if sensor_kind(self.build.config) == "icm45686":
            max_imu_age = min(max_imu_age, MAX_SAMPLE_GAP_S)
        if not np.isfinite(imu_age).all() or np.any(imu_age < 0):
            raise RuntimeError(f"Invalid IMU timestamp: {imu_age.tolist()}")
        if np.any(imu_age > max_imu_age):
            raise StaleImuError(
                now, imu_age, max_imu_age, imu_diagnostics.get("sample_count")
            )
        quat = reading.quaternion
        if self.zero_yaw is None:
            from wr2.policies.walk import torso_euler

            self.zero_yaw = float(torso_euler(quat)[2])
        zero = np.asarray([np.cos(self.zero_yaw / 2), 0, 0, -np.sin(self.zero_yaw / 2)])
        quat = quaternion_multiply_wxyz(zero, quat)
        diagnostics["imu_age_s"] = imu_age
        diagnostics["imu"] = dict(imu_diagnostics)
        self.last_diagnostics = diagnostics
        observation = RobotObservation(
            now,
            position.astype(np.float32),
            velocity.astype(np.float32),
            quat,
            reading.angular_velocity,
        )
        observation.validate(len(self.actuator_names))
        return observation

    def wait_ready(self, timeout_s=5):
        deadline = time.monotonic() + timeout_s
        last_error = "No feedback"
        while time.monotonic() < deadline:
            try:
                return self.read()
            except RuntimeError as exc:
                last_error = str(exc)
                if (
                    any(worker.error for worker in self.workers.values())
                    or self.imu.error
                ):
                    break
            time.sleep(0.01)
        if self.read_only:
            # Give the workers the usual warmup before benchmarking with gaps.
            return self.read(read_only=True)
        raise RuntimeError(f"Hardware startup failed: {last_error}")

    def arm(self):
        if not self.build.timing_qualified:
            raise ValueError(
                "Installed feedback and command timing must be qualified before arming"
            )
        return self._hold_start_pose()

    def _start_pose(self, observation, *, zero_first):
        """Use the same torque-enable targets for preview, confirmation and arming."""
        if not zero_first:
            start = startup_target(self.contract, observation.joint_position_rad)
            return start, self._target_units(start)
        # A passive joint can be outside the policy range. Hold its encoder
        # exactly and restrict subsequent commands to the path toward zero.
        return observation.joint_position_rad.copy(), {
            role: [
                round(v) for v in self.last_diagnostics["buses"][role]["position_units"]
            ]
            for role in self.workers
        }

    def _hold_start_pose(self, observation=None, *, zero_first=False):
        """Stage a safe hold on every bus before enabling any of them."""
        if self.read_only:
            raise RuntimeError("Cannot arm a read-only session")
        if sensor_kind(self.build.config) == "icm45686":
            imu = self.build.config.get("imu", {})
            if imu.get("axis_map") is None or not IcmCalibration.load(imu).calibrated:
                raise ValueError(
                    "Measure ICM gyro/accelerometer calibration and robot axes before arming"
                )
        if observation is None:
            observation = self.read()
        if (
            np.arccos(np.clip(-observation.projected_gravity_torso[2], -1, 1))
            >= self.build.config["timing"]["max_tilt_rad"]
        ):
            raise RuntimeError("Initial torso tilt exceeds the configured limit")
        c = self.contract
        start, commands = self._start_pose(observation, zero_first=zero_first)
        for role, units in commands.items():
            measured = self.last_diagnostics["buses"][role]["position_units"]
            if not np.all((measured >= 0) & (measured <= 1000)):
                raise RuntimeError(f"Invalid initial encoder feedback on {role}")
            if (
                np.max(np.abs(measured - units)) * c.command_resolution_rad
                > c.max_target_step_rad + 1e-7
            ):
                raise RuntimeError(
                    f"Initial encoder correction on {role} exceeds one command step"
                )
        for role, worker in self.workers.items():
            worker.arm(commands[role])
        for worker in self.workers.values():
            if not worker.arm_done.wait(2) or worker.error:
                raise RuntimeError(f"Arming failed on {worker.name}: {worker.error}")
        self._zeroing_units = commands if zero_first else None
        self.armed = True
        return start

    def _target_units(self, target_position_rad):
        c = self.contract
        target = _vector(target_position_rad, len(self.actuator_names), "joint target")
        if np.any(target < c.lower_rad) or np.any(target > c.upper_rad):
            raise ValueError("Joint target exceeds the bundle limits")
        commands = {}
        for role, worker in self.workers.items():
            commands[role] = []
            for motor in worker.motors:
                index = self.actuator_names.index(motor.name)
                commands[role].append(
                    motor.safe_units(
                        target[index],
                        c.command_resolution_rad,
                        c.lower_rad[index],
                        c.upper_rad[index],
                    )
                )
        return commands

    def write_zero_step(self, targets, *, retry_joints=()):
        """A passive pose may only move inward, one encoder count at a time."""
        if not self.armed or self._zeroing_units is None:
            raise RuntimeError("Initial zeroing is not active")
        commands = {}
        for role, worker in self.workers.items():
            commands[role] = []
            for motor, previous in zip(worker.motors, self._zeroing_units[role]):
                value = targets[motor.name]
                zero = round(motor.zero_unit)
                if (
                    type(value) is not int
                    or abs(value - previous) > 1
                    or not min(previous, zero) <= value <= max(previous, zero)
                ):
                    raise RuntimeError(f"Unsafe zeroing step for {motor.name}")
                commands[role].append(value)
        self._submit_units(commands, retry_joints)
        self._zeroing_units = commands

    def _prepare_joint_targets(self, target_position_rad):
        if not self.armed:
            raise RuntimeError("Robot is not armed")
        commands = self._target_units(target_position_rad)
        if self._zeroing_units is not None:
            if self._zeroing_units != self._target_units(
                np.zeros(len(self.actuator_names))
            ):
                raise RuntimeError("Initial zeroing is incomplete")
            self._zeroing_units = None
        return commands

    def write_joint_targets(self, target_position_rad, *, retry_joints=()):
        self._submit_units(
            self._prepare_joint_targets(target_position_rad), retry_joints
        )

    def _submit_units(self, commands, retry_joints, *, deadline_s=None):
        # Wait before posting to any bus. Recheck earlier buses if a later
        # one kept us waiting, since their watchdogs continued to run.
        waited = False
        for worker in self.workers.values():
            if getattr(worker, "delivery_progress", None) is not None:
                if worker.check_submission(deadline_s):
                    waited = True
        if waited:
            for worker in self.workers.values():
                if getattr(worker, "delivery_progress", None) is not None:
                    worker.check_submission(deadline_s)
        for role, values in commands.items():
            worker = self.workers[role]
            if retry_joints:
                ids = tuple(m.servo_id for m in worker.motors if m.name in retry_joints)
                worker.submit(values, retry_ids=ids)
            else:
                worker.submit(values)
        self.last_diagnostics["target_units"] = commands

    def close(self, *, after_release=None):
        errors = []
        for worker in self.workers.values():
            worker.stop()
        for worker in self.workers.values():
            try:
                worker.join()
            except Exception as exc:
                errors.append(str(exc))
        self.armed = False
        try:
            if not errors and after_release is not None:
                after_release(self.imu)
        finally:
            try:
                self.imu.close()
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError("; ".join(errors))
