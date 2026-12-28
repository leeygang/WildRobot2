"""Bounded, manually launched WR2 policy trials on the Raspberry Pi."""

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Full, Queue
import signal
import sys
import threading
import time

import numpy as np

from wr2.policies.bundle import OnnxPolicy, PolicyBundle
from wr2.policies.walk import WalkPolicy
from wr2.sensing.icm45686_imu import Icm45686Worker
from wr2.sim.interface import RobotObservation, _vector
from wr2.sim.real_world import (
    HardwareBuild,
    RealWorld,
    ServoVoltageError,
    StaleImuError,
    startup_target,
)


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class SessionLog:
    def __init__(self, path, *, blocking=False):
        self.stream = Path(path).open("x", buffering=65536)
        self.queue = Queue(maxsize=256)
        self.error = None
        self.blocking = blocking
        self.thread = threading.Thread(
            target=self.write, name="runtime_log", daemon=True
        )
        self.thread.start()

    def write(self):
        try:
            while True:
                record = self.queue.get()
                if record is None:
                    break
                self.stream.write(
                    json.dumps(record, default=json_value, allow_nan=False) + "\n"
                )
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.stream.close()

    def emit(self, record):
        if self.error:
            raise RuntimeError(f"Session logger failed: {self.error}")
        try:
            self.queue.put(
                record, block=self.blocking, timeout=2 if self.blocking else None
            )
        except Full as exc:
            raise RuntimeError("Session logger fell behind; stopping trial") from exc

    def close(self):
        if self.thread.is_alive():
            self.queue.put(None, timeout=2)
            self.thread.join(timeout=2)
        if self.thread.is_alive() or self.error:
            raise RuntimeError(f"Session logger did not finish: {self.error}")


class MockBackend:
    """Ideal target-following I/O for smoke tests; it does not model balance."""

    def __init__(self, contract):
        self.actuator_names = contract.actuator_names
        self.control_period_s = contract.control_period_s
        self.position = np.asarray(contract.observation_home_rad, dtype=np.float32)
        self.velocity = np.zeros_like(self.position)
        self.time_s = 0.0
        self.armed = False
        self.last_diagnostics = {}

    def start(self):
        pass

    def read(self):
        return RobotObservation(
            self.time_s,
            self.position.copy(),
            self.velocity.copy(),
            np.asarray([1, 0, 0, 0], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
        )

    def wait_ready(self):
        return self.read()

    def arm(self):
        self.armed = True

    def write_joint_targets(self, targets):
        if not self.armed:
            raise RuntimeError("Mock robot is not armed")
        self.velocity = (targets - self.position) / self.control_period_s
        self.position = targets.copy()
        self.time_s += self.control_period_s

    def close(self):
        self.armed = False


def run_trial(
    policy,
    backend,
    command,
    *,
    max_steps,
    logger,
    read_only=False,
    diagnose_timing=False,
    stand_only=False,
    realtime=True,
    preparation_s=None,
    hold_s=None,
    max_tilt_rad=0.5,
    max_cycle_overrun_s=0.005,
    clock=time.monotonic,
    sleep=time.sleep,
):
    c = policy.contract
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("max_steps must be a positive, bounded trial length")
    if stand_only and (
        read_only or callable(command) or np.any(_vector(command, 3, "command"))
    ):
        raise ValueError(
            "Supported stand requires a fixed zero command and cannot be read-only"
        )
    preparation_s = (
        2 * c.normalization_scale if preparation_s is None else preparation_s
    )
    hold_s = 5 * c.normalization_scale if hold_s is None else hold_s
    if not np.isfinite([preparation_s, hold_s]).all() or min(preparation_s, hold_s) < 0:
        raise ValueError("Preparation and hold durations must be nonnegative")
    move_steps = int(np.ceil(preparation_s / c.control_period_s))
    prepare_steps = move_steps + (
        0 if stand_only else int(np.ceil(hold_s / c.control_period_s))
    )
    state = "disabled"
    if diagnose_timing:
        if not read_only or not isinstance(
            getattr(backend, "imu", None), Icm45686Worker
        ):
            raise ValueError("Timing diagnostics require read-only ICM-45686 hardware")
        # Buffer slow intervals in memory. The last one may end during shutdown.
        backend.imu.timing_events = deque(maxlen=64)

    def event(record):
        if diagnose_timing and record["event"] in ("disabled", "shutdown_fault"):
            record["imu_timing_events"] = list(backend.imu.timing_events)
        # A full/failed logger must not obscure the original fault or prevent unload.
        try:
            logger.emit(record)
        except Exception:
            print(json.dumps(record, default=json_value), file=sys.stderr)

    logger.emit(
        {
            "event": "start",
            "read_only": read_only,
            "stand_only": stand_only,
            "action_delay_steps": policy.action_delay_steps,
            "tempo_divisor": policy.tempo_divisor,
            "contract": c.layout_id,
            "max_steps": max_steps,
        }
    )
    try:
        if read_only and isinstance(backend, RealWorld):
            backend.start(read_only=True)
        else:
            backend.start()
        initial = backend.wait_ready()
        initial.validate(len(c.actuator_names))
        pose = getattr(getattr(backend, "build", None), "standing_pose_rad", None)
        if pose is not None:
            policy.standing_target = pose
        start_position = initial.joint_position_rad.copy()
        if not read_only:
            start_position = startup_target(c, start_position)
            if (
                np.arccos(np.clip(-initial.projected_gravity_torso[2], -1, 1))
                >= max_tilt_rad
            ):
                raise RuntimeError("Initial torso tilt exceeds the configured limit")
            held = backend.arm()
            if held is not None:
                start_position = held
            state = "prepare"
        else:
            policy.reset()
        previous_target = start_position.copy()
        for index in range(max_steps + (0 if read_only else prepare_steps)):
            start = clock()
            if read_only and isinstance(backend, RealWorld):
                observation = backend.read(read_only=True)
            else:
                observation = backend.read()
            observation.validate(len(c.actuator_names))
            tilt = float(
                np.arccos(np.clip(-observation.projected_gravity_torso[2], -1, 1))
            )
            if not read_only and tilt >= max_tilt_rad:
                raise RuntimeError(f"Torso tilt limit exceeded: {tilt:.4f} rad")
            command_now = command(index) if callable(command) else command
            command_now = _vector(command_now, 3, "command")
            # Validate even during preparation; a bad command must not arm a walk.
            if np.any(command_now < c.command_lower) or np.any(
                command_now > c.command_upper
            ):
                raise ValueError("Command exceeds the trained range")
            after_read = clock()
            values = {}
            if not read_only:
                if stand_only or index < prepare_steps:
                    # Like ToddlerBot StandPolicy, hold home rather than stepping
                    # a walking actor whose phase advances even at zero speed.
                    if stand_only and index >= prepare_steps:
                        state = "stand"
                    fraction = min((index + 1) / max(move_steps, 1), 1.0)
                    target = start_position + fraction * (
                        np.asarray(policy.standing_target) - start_position
                    )
                    target = previous_target + np.clip(
                        target - previous_target,
                        -c.max_target_step_rad,
                        c.max_target_step_rad,
                    )
                    target = np.clip(target, c.lower_rad, c.upper_rad).astype(
                        np.float32
                    )
                    previous_target = target.copy()
                    values["target_rad"] = target
                else:
                    if state != "active":
                        policy.reset()
                        policy.previous_target = previous_target.copy()
                        state = "active"
                        logger.emit({"event": "active", "time_s": start})
                    target, values = policy.step(observation, command_now)
                after_inference = clock()
                if (
                    realtime
                    and after_inference - start
                    > c.control_period_s + max_cycle_overrun_s
                ):
                    raise RuntimeError(
                        "Control deadline exceeded before target submission"
                    )
                backend.write_joint_targets(target)
            else:
                _, values = policy.step(observation, command_now)
                after_inference = clock()
            after_write = clock()
            logger.emit(
                {
                    "event": "tick",
                    "state": state,
                    "index": index,
                    "time_s": start,
                    "observation_time_s": observation.time_s,
                    "command": command_now,
                    "joint_position_rad": observation.joint_position_rad,
                    "joint_velocity_rad_s": observation.joint_velocity_rad_s,
                    "torso_quat_wxyz": observation.torso_to_world_quat_wxyz,
                    "gyro_rad_s": observation.angular_velocity_torso_rad_s,
                    "tilt_rad": tilt,
                    **values,
                    "hardware": backend.last_diagnostics,
                    "read_s": after_read - start,
                    "inference_s": after_inference - after_read,
                    "submit_s": after_write - after_inference,
                }
            )
            elapsed = clock() - start
            if realtime:
                if not read_only and elapsed > c.control_period_s + max_cycle_overrun_s:
                    raise RuntimeError("Control deadline exceeded")
                # No compressed catch-up ticks after a late iteration.
                sleep(max(0, c.control_period_s - elapsed))
        logger.emit({"event": "complete", "time_s": clock()})
    except BaseException as exc:
        state = "fault"
        details = {}
        if isinstance(exc, StaleImuError):
            details["imu_fault"] = exc.details
        if isinstance(exc, ServoVoltageError):
            details["voltage_fault"] = exc.details
        if diagnose_timing and backend.imu.last_poll is not None:
            stamp, empty = backend.imu.last_poll
            details["imu_poll"] = dict(completed_s=stamp, consecutive_empty=empty)
        event(
            {
                "event": "fault",
                "time_s": clock(),
                "reason": str(exc),
                "type": type(exc).__name__,
                **details,
            }
        )
        raise
    finally:
        try:
            backend.close()
            event({"event": "disabled", "time_s": clock(), "previous_state": state})
        except Exception as exc:
            event({"event": "shutdown_fault", "reason": str(exc)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--hardware-config", type=Path)
    parser.add_argument(
        "--stand-only",
        action="store_true",
        help="Interpolate to the supported home pose and hold for --max-steps without walking inference",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Ideal mock I/O; no physical devices or wall-clock pacing",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Collect feedback and run inference without torque changes or target writes",
    )
    parser.add_argument(
        "--command",
        type=float,
        nargs=3,
        default=(0, 0, 0),
        metavar=("VX", "VY", "YAW_RATE"),
        help="Physical m/s, m/s, rad/s",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="Active policy ticks; preparation is additional",
    )
    parser.add_argument(
        "--action-delay-steps",
        type=int,
        choices=(0, 1),
        help="Explicit measured hardware delay choice; dry-run defaults to the trained delay",
    )
    parser.add_argument("--log", type=Path)
    parser.add_argument(
        "--walk-preflight",
        nargs="?",
        const="half",
        choices=("half", "normal"),
        help="Use the supported walk profile for read-only timing",
    )
    parser.add_argument(
        "--diagnose-timing",
        action="store_true",
        help="Trace slow IMU polls, register reads and GC during read-only qualification",
    )
    args = parser.parse_args()
    if args.stand_only and (args.read_only or any(args.command)):
        parser.error("--stand-only requires a zero command and cannot be read-only")
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    bundle = PolicyBundle.load(args.bundle)
    delay = args.action_delay_steps
    if delay is None:
        if not args.dry_run and not args.read_only and not args.stand_only:
            parser.error(
                "Choose --action-delay-steps after measuring installed command latency"
            )
        delay = bundle.contract.training_action_delay_steps
    if args.walk_preflight:
        if not args.read_only or delay != 0:
            parser.error(
                "--walk-preflight requires --read-only and --action-delay-steps 0"
            )
        from wr2.tools.qualify_walk import load_policy

        if any(args.command[1:]):
            parser.error("--walk-preflight requires a forward-only command")
        policy = load_policy(bundle, speed=args.command[0], tempo=args.walk_preflight)
    else:
        policy = WalkPolicy(
            bundle.contract, OnnxPolicy(bundle), action_delay_steps=delay
        )
    command = _vector(args.command, 3, "command")
    if np.any(command < bundle.contract.command_lower) or np.any(
        command > bundle.contract.command_upper
    ):
        parser.error("--command exceeds the trained range")
    options = {}
    if args.dry_run:
        backend = MockBackend(bundle.contract)
    else:
        if args.hardware_config is None:
            parser.error("--hardware-config is required on the robot")
        build = HardwareBuild.load(args.hardware_config, bundle.contract)
        if not args.read_only and not build.timing_qualified:
            parser.error(
                "Qualify installed feedback and command timing before running a policy"
            )
        backend = RealWorld(bundle.contract, build)
        options = {
            name: build.config["timing"][name]
            for name in ("max_tilt_rad", "max_cycle_overrun_s")
        }
    path = (
        args.log
        or Path("results/runtime")
        / f"trial_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = SessionLog(path, blocking=args.dry_run)

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        run_trial(
            policy,
            backend,
            command,
            max_steps=args.max_steps,
            logger=logger,
            read_only=args.read_only,
            diagnose_timing=args.diagnose_timing,
            stand_only=args.stand_only,
            realtime=not args.dry_run,
            **options,
        )
    finally:
        logger.close()
    print(f"Trial finished; log: {path}")


if __name__ == "__main__":
    main()
