"""Move the installed WR2 to measured MJCF joint zeros for IMU calibration."""

from contextlib import ExitStack, contextmanager
import math
from pathlib import Path
import signal
import subprocess
import time

import yaml

from wr2.actuation.servo_io import SafetyTimeout, ServoIO
from wr2.sim.robot import EXTERNAL_JOINTS as UNUSED_JOINTS
from wr2.tools import servo_setup


class UnloadError(RuntimeError):
    """A joint may still be powered. Stop the session instead of moving again."""


def _hold_timeout(signum, frame):
    raise SafetyTimeout("Zero hold expired after 90 seconds. Support WR2 and retry.")


def servo_inventory(config):
    """Validate the three bus assignments independently of servo calibration."""
    template = yaml.safe_load(servo_setup.TEMPLATE.read_text())
    motors, boards = config.get("motors", {}), config.get("boards", {})
    required = set(template["motors"]) - UNUSED_JOINTS
    if set(motors) - UNUSED_JOINTS != required or set(boards) != set(
        template["boards"]
    ):
        raise ValueError(
            "Map the 19 leg, waist and arm joints to the three servo boards first."
        )
    # An active joint must never address an unused servo via a duplicate ID.
    ids = {
        motors[name]["id"]
        for name in UNUSED_JOINTS & motors.keys()
        if type(motors[name].get("id")) is int
    }
    inventory, ports = {}, set()
    for role, board in boards.items():
        joints = [name for name in board.get("joints", []) if name not in UNUSED_JOINTS]
        expected = set(template["boards"][role]["joints"]) - UNUSED_JOINTS
        if len(joints) != len(expected) or set(joints) != expected:
            raise ValueError(f"Check the joint assignments for {role}")
        port = board.get("port")
        if (
            not isinstance(port, str)
            or not port.startswith("/dev/")
            or Path(port).resolve() in ports
        ):
            raise ValueError(f"Set a distinct USB servo port for {role}")
        ports.add(Path(port).resolve())
        inventory[role] = {}
        for name in joints:
            sid = motors[name].get("id")
            if type(sid) is not int or not 0 <= sid <= 253 or sid in ids:
                raise ValueError(f"Invalid or duplicate servo ID for {name}")
            ids.add(sid)
            inventory[role][sid] = name
    return inventory


def zero_targets(config):
    """Validate the 19 participating joints before any hardware I/O."""
    targets, missing = [], []
    for role, joints in servo_inventory(config).items():
        port = config["boards"][role]["port"]
        for sid, name in joints.items():
            zero = config["motors"][name].get("zero_unit")
            if (
                type(zero) not in (float, int)
                or not math.isfinite(zero)
                or not 0 <= zero <= servo_setup.MAX_UNIT
            ):
                missing.append(name)
            else:
                targets.append((port, name, sid, round(zero)))
    if missing:
        raise ValueError(
            "Missing or invalid zero_unit for "
            + ", ".join(missing)
            + ". Measure these with servo_setup option 4. No servos moved."
        )
    return targets


@contextmanager
def hold_zero(targets, *, bus_factory=None, sleep=time.sleep):
    """Preflight every joint, move at the setup speed, then release all on exit."""
    bus_factory = bus_factory or servo_setup.open_bus
    with ExitStack() as stack:
        buses, moves = {}, []
        for port, name, sid, target in targets:
            if port not in buses:
                if Path(port).exists():
                    # The runtime and the setup tool can both own these USB buses.
                    owners = subprocess.run(["fuser", port], capture_output=True)
                    if owners.returncode != 1:
                        raise RuntimeError(
                            f"Servo port {port} is busy or cannot be checked"
                        )
                buses[port] = ServoIO.wrap(bus_factory(port))
                stack.callback(buses[port].close)
            bus = buses[port]
            try:
                current, duration = servo_setup.prepare_position_move(
                    bus, sid, target, verbose=False
                )
                if servo_setup.read_torque_state(bus, sid) is None:
                    raise RuntimeError("Cannot read torque state")
            except (ValueError, RuntimeError, OSError) as exc:
                raise RuntimeError(
                    f"Preflight failed for {name} (ID {sid}). {exc}"
                ) from exc
            moves.append((bus, name, sid, target, current, duration))

        def verify():
            for bus, name, sid, target, _, _ in moves:
                position, _, _ = servo_setup.read_position_feedback(bus, sid)
                if (
                    position is None
                    or abs(position - target) > servo_setup.POSITION_TOLERANCE
                ):
                    raise RuntimeError(
                        f"{name} did not hold zero. Expected {target}, read {position}"
                    )

        touched = []
        try:
            # Load at the measured pose to avoid jumping to a stale stored goal.
            # The longest travel time bounds every joint to the setup speed.
            duration = max(move[-1] for move in moves)
            for bus, name, sid, _, current, _ in moves:
                fresh = bus.read_position(sid)
                if (
                    fresh is None
                    or not 0 <= fresh <= servo_setup.MAX_UNIT
                    or abs(fresh - current) > 5
                ):
                    raise RuntimeError(
                        f"{name} moved during preflight. Secure WR2 and retry."
                    )
                touched.append((bus, name, sid))
                servo_setup.load_at_position(bus, sid, fresh)
            print(
                f"Moving {len(moves)} servos to their measured zeros over {duration / 1000:.1f}s.",
                flush=True,
            )
            for bus, _, sid, target, _, _ in moves:
                bus.move(sid, target, duration)
            sleep(duration / 1000 + 0.25)
            servo_setup.wait_for_settled_positions(
                [(bus, sid, target) for bus, _, sid, target, _, _ in moves], sleep
            )
            print(
                f"Verified {len(moves)} servo zeros. Keep WR2 supported until torque is released.",
                flush=True,
            )
            # The interactive Pi command runs on the main thread. Never leave
            # torque enabled indefinitely at a prompt or on a lost connection.
            previous = signal.signal(signal.SIGALRM, _hold_timeout)
            try:
                signal.alarm(90)
                yield verify
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous)
        finally:
            errors = []
            for bus, name, sid in reversed(touched):
                try:
                    servo_setup.unload_servo(bus, sid)
                except Exception as exc:
                    errors.append(f"{name} (ID {sid}) {exc}")
            if errors:
                raise UnloadError(
                    "Cut motor power. Unload unconfirmed for " + ", ".join(errors)
                )
            if touched:
                print("Servo torque released.", flush=True)
