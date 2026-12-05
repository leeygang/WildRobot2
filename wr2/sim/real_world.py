"""Raspberry Pi backend with three independent USB buses and SPI BNO085."""

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import yaml

from wr2.actuation.htd45h import Htd45hBus, SerialTransport, SerialTransportConfig
from wr2.actuation.servo_worker import ServoCalibration, ServoWorker
from wr2.sensing.bno085 import Bno085Worker, SpiSensor
from wr2.sensing.imu import quaternion_multiply_wxyz
from wr2.sim.interface import RobotObservation, _vector


def positive(value, name):
    if value is None or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a measured, positive value")
    return float(value)


@dataclass(frozen=True)
class HardwareBuild:
    config: dict
    boards: dict
    calibrated: bool
    timing_qualified: bool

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
        if set(motors) != set(names) or set(boards) != {
            "left_leg",
            "right_leg",
            "upper_body",
        }:
            raise ValueError(
                "Hardware build must map all 21 actuators to the three buses"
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
                name for i, name in enumerate(names) if i not in contract.active_indices
            },
        }
        mapped, ids, ports = {}, set(), set()
        calibrated = True
        for role, board in boards.items():
            if set(board["joints"]) != expected[role] or len(board["joints"]) != len(
                expected[role]
            ):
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
            for name in board["joints"]:
                value = motors[name]
                if "direction" in value:
                    raise ValueError(
                        "Use only the shared top-level direction; remove per-servo direction fields"
                    )
                sid = value["id"]
                if type(sid) is not int or not 0 <= sid <= 253 or sid in ids:
                    raise ValueError(f"Invalid or duplicate servo ID for {name}")
                ids.add(sid)
                zero, center = value["zero_unit"], value["center_rad"]
                if (
                    zero is None
                    or center is None
                    or not np.isfinite([zero, center]).all()
                    or not 0 <= zero <= 1000
                ):
                    raise ValueError(f"Missing servo calibration values for {name}")
                calibrated = calibrated and value.get("calibrated") is True
                motor = ServoCalibration(name, sid, direction, zero, center)
                index = names.index(name)
                # The whole trained range must be physically reachable.
                for position in (contract.lower_rad[index], contract.upper_rad[index]):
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
        spi = config["spi"]
        pins = [spi[name] for name in ("cs_pin", "int_pin", "reset_pin", "wake_pin")]
        if (
            spi["cs_pin"] not in (7, 8)
            or len(set(pins)) != 4
            or any(type(p) is not int or not 0 <= p <= 27 for p in pins)
        ):
            raise ValueError("Invalid SPI BCM pin assignment")
        positive(spi["baudrate"], "SPI baudrate")
        positive(spi["sampling_hz"], "IMU sampling_hz")
        if type(spi["read_skip_bytes"]) is not int or spi["read_skip_bytes"] not in (
            0,
            1,
            2,
        ):
            raise ValueError("Invalid SPI header tolerance")
        return cls(config, mapped, calibrated, timing.get("qualified") is True)


class RealWorld:
    def __init__(self, contract, build, *, workers=None, imu=None):
        self.contract, self.build = contract, build
        self.actuator_names = contract.actuator_names
        self.control_period_s = contract.control_period_s
        self.armed = False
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
                    health_interval_s=timing["health_poll_interval_s"],
                    move_time_ms=round(1000 * contract.control_period_s),
                )
        self.imu = (
            imu
            if imu is not None
            else Bno085Worker(
                SpiSensor(build.config["spi"]), contract.sensor_to_torso_quat_wxyz
            )
        )

    def start(self):
        for worker in self.workers.values():
            worker.start()
        self.imu.start()

    def read(self):
        timing, c = self.build.config["timing"], self.contract
        position, velocity = (
            np.zeros(len(self.actuator_names)),
            np.zeros(len(self.actuator_names)),
        )
        diagnostics = {"buses": {}}
        for role, worker in self.workers.items():
            state = worker.snapshot()
            now = time.monotonic()
            ages = now - state["position_time_s"]
            if np.any(ages < 0) or np.any(ages > timing["max_position_age_s"][role]):
                raise RuntimeError(f"Stale encoder feedback on {role}: {ages.tolist()}")
            health, health_ages = state["health"], now - state["health_time_s"]
            if not np.isfinite(health).all() or np.any(
                health_ages > timing["max_health_age_s"]
            ):
                raise RuntimeError(f"Missing or stale servo health on {role}")
            if np.any(health[:, 0] >= c.temperature_shutdown_c):
                raise RuntimeError(f"Servo temperature shutdown on {role}")
            if np.any(health[:, 1] < c.voltage_range_v[0]) or np.any(
                health[:, 1] > c.voltage_range_v[1]
            ):
                raise RuntimeError(
                    f"Servo voltage outside the operating range on {role}"
                )
            if self.armed and np.any(health[:, 2] != 1):
                raise RuntimeError(f"Unexpected torque disable on {role}")
            for i, motor in enumerate(worker.motors):
                index = self.actuator_names.index(motor.name)
                position[index] = motor.radians(
                    state["position_units"][i], c.command_resolution_rad
                )
                velocity[index] = (
                    motor.direction
                    * state["velocity_units_s"][i]
                    * c.command_resolution_rad
                )
            diagnostics["buses"][role] = {
                **state,
                "position_age_s": ages,
                "health_age_s": health_ages,
            }
        reading = self.imu.read()
        if reading is None:
            raise RuntimeError("Waiting for direct BNO085 game-vector and gyro reports")
        now = time.monotonic()
        imu_age = now - np.asarray([reading.quaternion_time_s, reading.gyro_time_s])
        if np.any(imu_age < 0) or np.any(imu_age > timing["max_imu_age_s"]):
            raise RuntimeError(f"Stale BNO085 feedback: {imu_age.tolist()}")
        quat = reading.quaternion
        if self.zero_yaw is None:
            from wr2.policies.walk import torso_euler

            self.zero_yaw = float(torso_euler(quat)[2])
        zero = np.asarray([np.cos(self.zero_yaw / 2), 0, 0, -np.sin(self.zero_yaw / 2)])
        quat = quaternion_multiply_wxyz(zero, quat)
        diagnostics["imu_age_s"] = imu_age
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
        raise RuntimeError(f"Hardware startup failed: {last_error}")

    def arm(self):
        if not self.build.calibrated:
            raise ValueError(
                "All 21 servo calibrations must be confirmed before arming"
            )
        if not self.build.timing_qualified:
            raise ValueError(
                "Installed feedback and command timing must be qualified before arming"
            )
        self.read()
        for worker in self.workers.values():
            worker.arm(np.round(worker.snapshot()["position_units"]).astype(int))
        for worker in self.workers.values():
            if not worker.arm_done.wait(2) or worker.error:
                raise RuntimeError(f"Arming failed on {worker.name}: {worker.error}")
        self.armed = True

    def write_joint_targets(self, target_position_rad):
        if not self.armed:
            raise RuntimeError("Robot is not armed")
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
        for role, values in commands.items():
            self.workers[role].submit(values)
        self.last_diagnostics["target_units"] = commands

    def close(self):
        errors = []
        for worker in self.workers.values():
            worker.stop()
        for worker in self.workers.values():
            try:
                worker.join()
            except Exception as exc:
                errors.append(str(exc))
        try:
            self.imu.close()
        except Exception as exc:
            errors.append(str(exc))
        self.armed = False
        if errors:
            raise RuntimeError("; ".join(errors))
