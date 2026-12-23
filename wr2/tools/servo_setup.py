"""Discover USB boards and configure or move selected HTD-45H servos.

References: WildRobot runtime/scripts/{calibrate,set_sysid_servo_id}.py;
HTD-45H User Manual p.5 and Hiwonder Bus Servo Communication Protocol pp.4–5.
"""

import argparse
import copy
from contextlib import ExitStack
import math
import os
from pathlib import Path
import signal
import tempfile
import time

import yaml

from wr2.actuation.htd45h import Htd45hBus, SerialTransport, SerialTransportConfig
from wr2.sim.robot import DESCRIPTION_ROOT


DEFAULT_CONFIG = DESCRIPTION_ROOT / "wr2" / "motors.yml"
TEMPLATE = DESCRIPTION_ROOT / "wr2" / "motors.yml.example"
TRAVEL_DEG = 240.0
MAX_UNIT = 1000
MOVE_SPEED_DEG_S = 20.0  # WildRobot's isolated-servo setup speed.
POSITION_TOLERANCE = 5  # HTD-45H encoder units, inclusive.
SETTLE_INTERVAL_S = 0.1
SETTLE_SAMPLES = 5
STABLE_READINGS = 3
VERIFY_RETRIES = 3
TORQUE_READ_RETRIES = 3


def detect_usb_serial_ports():
    """Use WildRobot's stable-path preference; no servo writes during discovery."""
    from serial.tools import list_ports

    ports, seen = [], set()
    for info in list_ports.comports():
        if info.vid is None and "USB" not in str(info.hwid).upper():
            continue
        device = Path(info.device)
        resolved = device.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        directories = [Path("/dev/serial/by-id"), Path("/dev/serial/by-path")]
        if not info.serial_number:
            directories.reverse()
        stable = str(device)
        for directory in directories:
            if directory.is_dir():
                match = next(
                    (p for p in sorted(directory.iterdir()) if p.resolve() == resolved),
                    None,
                )
                if match is not None:
                    stable = str(match)
                    break
        ports.append(stable)
    return sorted(ports)


def prompt_int(prompt, lower, upper, input_fn):
    while True:
        raw = input_fn(f"{prompt} [{lower}–{upper}, q to cancel]: ").strip()
        if raw.lower() == "q":
            raise KeyboardInterrupt("Cancelled")
        try:
            value = int(raw)
        except ValueError:
            value = None
        if value is not None and lower <= value <= upper:
            return value
        print(f"Enter an integer from {lower} to {upper}.")


def assign_board(config, port, input_fn):
    boards = config["boards"]
    roles = list(boards)
    print("Board names:")
    for i, role in enumerate(roles, 1):
        print(f"  {i}: {role}")
    role = roles[prompt_int("Assign this port to board", 1, len(roles), input_fn) - 1]
    for other, board in boards.items():
        if (
            other != role
            and board["port"]
            and Path(board["port"]).resolve() == Path(port).resolve()
        ):
            board["port"] = None
            config["timing"]["qualified"] = False
            print(f"Cleared the previous {other} assignment for {port}.")
    if boards[role]["port"] != port:
        config["timing"]["qualified"] = False
    boards[role]["port"] = port
    return role


def board_for_port(config, port):
    names = [
        name
        for name, board in config["boards"].items()
        if board["port"] and Path(board["port"]).resolve() == Path(port).resolve()
    ]
    if len(names) > 1:
        raise ValueError(f"Port {port} is assigned to multiple boards: {names}")
    return names[0] if names else None


def select_board(config, ports, input_fn):
    if not ports:
        raise RuntimeError("No USB serial ports detected")
    print("Available USB board ports:")
    for i, port in enumerate(ports, 1):
        print(f"  {i}: {port} => {board_for_port(config, port) or 'unassigned'}")
    port = ports[prompt_int("Select board port", 1, len(ports), input_fn) - 1]
    role = board_for_port(config, port)
    if role is None:
        role = assign_board(config, port, input_fn)
    else:
        print(f"Using assigned board: {role}")
    return role, port


def save_config(path, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            yaml.safe_dump(config, stream, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Saved board/joint mapping: {path}")


def scan_servo_ids(bus, *, verbose=True):
    if verbose:
        print("Scanning servo IDs 0–253 twice (about four seconds)...")
    found = set()
    inventories = []
    for _ in range(2):
        inventory = set()
        for servo_id in range(254):
            result = bus.read_id(servo_id)
            if result is not None:
                if result != servo_id:
                    raise RuntimeError(
                        f"Address {servo_id} returned inconsistent ID {result}"
                    )
                found.add(servo_id)
                inventory.add(servo_id)
        inventories.append(inventory)
    unstable = inventories[0] ^ inventories[1]
    if unstable:
        raise RuntimeError(
            f"Servo inventory changed during scanning for IDs {sorted(unstable)}. "
            "Check power and wiring."
        )
    return tuple(sorted(found))


def detect_single_servo_id(bus):
    found = scan_servo_ids(bus)
    if len(found) != 1:
        raise RuntimeError(
            f"Expected exactly one responding servo; detected {list(found)}. Disconnect all other servos."
        )
    return found[0]


def joint_for_servo(config, servo_id):
    names = [
        name for name, motor in config["motors"].items() if motor["id"] == servo_id
    ]
    if len(names) > 1:
        raise ValueError(f"Servo ID {servo_id} is mapped to multiple joints: {names}")
    return names[0] if names else None


def scan_connected_servos(buses):
    available = {}
    for role, bus in buses.items():
        print(f"Scanning board: {role}")
        for servo_id in scan_servo_ids(bus):
            if servo_id in available:
                raise RuntimeError(
                    f"Servo ID {servo_id} responds on both {available[servo_id][0]} and {role}; update IDs on one board at a time."
                )
            available[servo_id] = role, bus
    return available


def select_servo(buses, config, input_fn, available=None):
    if available is None:
        available = scan_connected_servos(buses)
    if not available:
        print("No responding servos on the connected boards.")
        return None
    joints = {}
    print("Available servo IDs:")
    for servo_id in sorted(available):
        joints[servo_id] = joint_for_servo(config, servo_id)
        print(
            f"  ID {servo_id}: {joints[servo_id] or 'unassigned'}; board: {available[servo_id][0]}"
        )
    while True:
        raw = input_fn("Select servo ID (q to return to menu): ").strip()
        if raw.lower() == "q":
            return None
        try:
            servo_id = int(raw)
        except ValueError:
            servo_id = None
        if servo_id in available:
            return servo_id, joints[servo_id], available[servo_id][1]
        print("Choose an available servo ID, or q.")


def change_id(bus, current_id, new_id, sleep_fn):
    if type(new_id) is not int or not 0 <= new_id <= 253:
        raise ValueError("Servo ID must be an integer from 0 to 253")
    if detect_single_servo_id(bus) != current_id:
        raise RuntimeError("Connected servo changed; restart setup")
    if new_id == current_id:
        return current_id
    bus.write_id(current_id, new_id)
    sleep_fn(0.2)
    if bus.read_id(new_id) != new_id or bus.read_id(current_id) is not None:
        raise RuntimeError(
            "ID write was sent but verification failed; rescan before any motion"
        )
    if detect_single_servo_id(bus) != new_id:
        raise RuntimeError("Post-write scan did not return only the new ID")
    print(f"Verified hardware ID: {current_id} -> {new_id}")
    return new_id


def prepare_position_move(bus, servo_id, target, *, verbose=True):
    if type(target) is not int or not 0 <= target <= MAX_UNIT:
        raise ValueError("Position must be an integer from 0 to 1000")
    if bus.read_id(servo_id) != servo_id:
        raise RuntimeError("Connected servo changed; restart setup")
    limits = bus.read_angle_limits(servo_id)
    if limits is None or not 0 <= limits[0] < limits[1] <= MAX_UNIT:
        raise RuntimeError("Cannot read valid servo angle limits")
    if not limits[0] <= target <= limits[1]:
        raise ValueError(
            f"Target {target} exceeds this servo's configured limits {limits}"
        )
    mode = bus.read_motor_mode(servo_id)
    if mode is None or mode[0] != 0:
        raise RuntimeError("Servo must be in position-control mode")
    current = bus.read_position(servo_id)
    if current is None or not 0 <= current <= MAX_UNIT:
        raise RuntimeError("Cannot read a current position inside 0–1000")
    voltage, temperature = (
        bus.read_voltage_v(servo_id),
        bus.read_temperature_c(servo_id),
    )
    if (
        voltage is None
        or not 9.6 <= voltage <= 12.6
        or temperature is None
        or temperature >= 80
    ):
        raise RuntimeError(
            f"Servo health does not permit motion: voltage={voltage}, temperature={temperature}"
        )
    duration_ms = max(
        500,
        math.ceil(
            abs(target - current) * TRAVEL_DEG / MAX_UNIT / MOVE_SPEED_DEG_S * 1000
        ),
    )
    if verbose:
        print(f"Position range: 0–1000 = 0–240°; configured limits: {limits}.")
        print(
            f"Move servo {servo_id}: {current} -> {target} units over {duration_ms} ms."
        )
    return current, duration_ms


def read_torque_state(bus, servo_id):
    """Retry a missing reply only. Both on and off are definitive readings."""
    loaded = bus.read_loaded(servo_id)
    for retry in range(1, TORQUE_READ_RETRIES + 1):
        if loaded is not None:
            break
        print(
            f"Servo {servo_id} missing torque feedback. "
            f"Torque read retry {retry}/{TORQUE_READ_RETRIES}.",
            flush=True,
        )
        loaded = bus.read_loaded(servo_id)
    return loaded


def load_at_position(bus, servo_id, current):
    loaded = read_torque_state(bus, servo_id)
    if loaded is None:
        raise RuntimeError(f"Cannot read torque state of servo {servo_id}")
    if not loaded:
        bus.move(servo_id, current, 500)
        bus.set_loaded(servo_id, True)
    if read_torque_state(bus, servo_id) is not True:
        raise RuntimeError("Could not verify torque enable")


def read_position_feedback(bus, sid):
    """Check torque and health before counting a position toward settling."""
    measured = bus.read_position(sid)
    loaded = read_torque_state(bus, sid)
    voltage = bus.read_voltage_v(sid)
    temperature = bus.read_temperature_c(sid)
    if (
        loaded is not True
        or voltage is None
        or not 9.6 <= voltage <= 12.6
        or temperature is None
        or not 0 <= temperature < 80
        or (measured is not None and not 0 <= measured <= MAX_UNIT)
    ):
        raise RuntimeError(
            f"Unsafe or missing feedback for servo {sid}: torque_on={loaded}, "
            f"voltage_v={voltage}, temperature_c={temperature}, measured={measured}"
        )
    return measured, voltage, temperature


def wait_for_settled_positions(targets, sleep_fn):
    """Verify one move or a group of moves without resending any commands."""
    samples = {sid: [] for _, sid, _ in targets}
    stable = 0
    for attempt in range(VERIFY_RETRIES + 1):
        for index in range(SETTLE_SAMPLES):
            if attempt or index:
                sleep_fn(SETTLE_INTERVAL_S)
            all_in_range = True
            for bus, sid, target in targets:
                measured, voltage, temperature = read_position_feedback(bus, sid)
                samples[sid].append(measured)
                if measured is None or abs(measured - target) > POSITION_TOLERANCE:
                    all_in_range = False
                    last_miss = bus, sid, target, voltage, temperature
            # Carry a consecutive run across retry boundaries, but never across a miss.
            stable = stable + 1 if all_in_range else 0
            if stable == STABLE_READINGS:
                return {sid: readings[-1] for sid, readings in samples.items()}
        if attempt < VERIFY_RETRIES:
            _, sid, target, _, _ = last_miss
            print(
                f"Servo {sid} still settling at target {target}. "
                f"Verification retry {attempt + 1}/{VERIFY_RETRIES}.",
                flush=True,
            )

    bus, sid, target, voltage, temperature = last_miss
    try:
        diagnostic = f"stored_move={bus.read_move_time(sid)}"
    except Exception as exc:
        diagnostic = f"diagnostic_error={exc}"
    raise RuntimeError(
        f"Position verification failed: target={target}, measured={samples[sid][-1]}; "
        f"servo_id={sid}, torque_on=True, position_samples={samples[sid]}, "
        f"{diagnostic}, voltage_v={voltage}, temperature_c={temperature}, retries={VERIFY_RETRIES}, "
        f"consecutive_good_checks={stable}/{STABLE_READINGS}"
    )


def apply_position_move(bus, servo_id, target, current, duration_ms, sleep_fn):
    load_at_position(bus, servo_id, current)
    bus.move(servo_id, target, duration_ms)
    sleep_fn(duration_ms / 1000 + 0.25)
    measured = wait_for_settled_positions([(bus, servo_id, target)], sleep_fn)[servo_id]
    print(
        f"Confirmed position for servo {servo_id}: target={target}, measured={measured}, error={measured - target} units; torque is on."
    )


def unload_servo(bus, servo_id):
    bus.set_loaded(servo_id, False)
    if read_torque_state(bus, servo_id) is not False:
        raise RuntimeError("Could not verify torque unload")


def move_servo(bus, servo_id, joint, input_fn, sleep_fn):
    if bus.read_id(servo_id) != servo_id:
        raise RuntimeError("Connected servo changed; restart setup")
    position = bus.read_position(servo_id)
    if position is None:
        raise RuntimeError("Failed to read servo position")
    print(f"Move servo: {joint} (ID {servo_id}); current position: {position} units.")
    moved = False
    try:
        while True:
            raw = input_fn("Unit to move [0–1000, q to exit move mode]: ").strip()
            if raw.lower() == "q":
                return
            try:
                target = int(raw)
            except ValueError:
                print("Enter an integer from 0 to 1000, or q.")
                continue
            try:
                current, duration_ms = prepare_position_move(bus, servo_id, target)
            except ValueError as exc:
                print(str(exc))
                continue
            moved = True
            apply_position_move(bus, servo_id, target, current, duration_ms, sleep_fn)
    finally:
        if moved:
            unload_servo(bus, servo_id)


def calibrate_unit(buses, config, config_path, input_fn, sleep_fn):
    available = scan_connected_servos(buses)
    if not available:
        print("No responding servos on the connected boards.")
        return
    targets = {}
    for servo_id in available:
        joint = joint_for_servo(config, servo_id)
        if joint is None:
            raise ValueError(
                f"Servo ID {servo_id} must be mapped before calibration initialization"
            )
        zero = config["motors"][joint]["zero_unit"]
        if zero is None:
            target = 500
            print(
                f"{joint} (ID {servo_id}): zero_unit unset; using nominal 500 without saving it."
            )
        elif (
            type(zero) in (int, float) and math.isfinite(zero) and 0 <= zero <= MAX_UNIT
        ):
            target = round(zero)
        else:
            raise ValueError(f"Invalid zero_unit for {joint}: {zero}")
        targets[servo_id] = target
    initialized = []
    try:
        print(
            "Initialize all connected servos to their zero targets before selecting one."
        )
        for servo_id, target in targets.items():
            _, bus = available[servo_id]
            current, duration_ms = prepare_position_move(bus, servo_id, target)
            initialized.append((servo_id, bus))
            apply_position_move(bus, servo_id, target, current, duration_ms, sleep_fn)
        selected = select_servo(buses, config, input_fn, available=available)
        if selected is None:
            return
        servo_id, joint, bus = selected
        motor = config["motors"][joint]
        target = targets[servo_id]
        print(
            f"Calibrate unit: {joint} (ID {servo_id}); starting target: {target} units."
        )
        print(
            "Jog until the joint is physically aligned with its MJCF 0-degree pose, then save."
        )
        while True:
            print(
                f"\nAbsolute target: {target} units; saved zero_unit: {motor['zero_unit']}"
            )
            print(
                "a: +1 unit\nA: +3 units\nd: -1 unit\nD: -3 units\nc <unit>: Set absolute target [0–1000]\nq: Quit without saving unsaved changes\ns: Save"
            )
            command = input_fn("Calibration action: ").strip()
            if command.lower() == "q":
                return
            if command.lower() == "s":
                measured = bus.read_position(servo_id)
                if (
                    measured is None
                    or not 0 <= measured <= MAX_UNIT
                    or abs(measured - target) > POSITION_TOLERANCE
                    or read_torque_state(bus, servo_id) is not True
                ):
                    raise RuntimeError(
                        f"Cannot save unverified zero reference: target={target}, measured={measured}"
                    )
                motor["zero_unit"] = target
                motor.pop("center_rad", None)
                motor.pop("calibrated", None)
                save_config(config_path, config)
                print(
                    f"Saved {joint}: zero_unit={target} (absolute target for joint 0 degrees), measured={measured}."
                )
                continue
            delta = {"a": 1, "A": 3, "d": -1, "D": -3}.get(command)
            if delta is not None:
                proposed = target + delta
            else:
                parts = command.split()
                if len(parts) != 2 or parts[0] != "c":
                    print("Choose a, A, d, D, c <unit>, q or s.")
                    continue
                try:
                    proposed = int(parts[1])
                except ValueError:
                    print("Enter c followed by an integer from 0 to 1000.")
                    continue
            try:
                current, duration_ms = prepare_position_move(bus, servo_id, proposed)
            except ValueError as exc:
                print(str(exc))
                continue
            apply_position_move(bus, servo_id, proposed, current, duration_ms, sleep_fn)
            target = proposed
    finally:
        errors = []
        for servo_id, bus in initialized:
            try:
                unload_servo(bus, servo_id)
            except Exception as exc:
                errors.append(f"Servo {servo_id}: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))


def open_bus(port):
    return Htd45hBus(SerialTransport(SerialTransportConfig(port)))


def setup(
    config_path,
    *,
    input_fn=input,
    ports=None,
    bus_factory=open_bus,
    sleep_fn=time.sleep,
):
    path = Path(config_path)
    config = copy.deepcopy(
        yaml.safe_load((path if path.exists() else TEMPLATE).read_text())
    )
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Unsupported hardware configuration schema")
    ports = detect_usb_serial_ports() if ports is None else ports
    if not ports:
        raise RuntimeError("No USB serial ports detected")
    with ExitStack() as stack:
        connections = {}

        def get_bus(port):
            resolved = Path(port).resolve()
            if resolved not in connections:
                bus = bus_factory(port)
                stack.callback(bus.close)
                connections[resolved] = bus
            return connections[resolved]

        while True:
            unassigned = [p for p in ports if board_for_port(config, p) is None]
            if unassigned:
                print("Unassigned USB board ports:")
                for port in unassigned:
                    print(f"  {port} => unassigned")
                    assign_board(config, port, input_fn)
                if any(board_for_port(config, p) is None for p in ports):
                    continue
                save_config(path, config)
            print(
                "\n1: Update servo ID\n2: Move servo [0–1000]\n3: Reassign board port\n4: calibrate_unit (joint 0 degrees)\nq: Quit"
            )
            option = input_fn("Select option: ").strip().lower()
            if option == "q":
                return
            if option == "1":
                role, port = select_board(config, ports, input_fn)
                bus = get_bus(port)
                print(f"Board: {role}; port: {port}.")
                try:
                    servo_id = detect_single_servo_id(bus)
                except RuntimeError as exc:
                    print(f"ERROR: {exc}")
                    continue
                position = bus.read_position(servo_id)
                if position is None:
                    raise RuntimeError("Failed to read servo position")
                print(f"servo ID: {servo_id}; position: {position} units.")
                joints = config["boards"][role]["joints"]
                print("Joint mapping:")
                for i, joint in enumerate(joints, 1):
                    print(
                        f"  {i}: {joint} (configured ID {config['motors'][joint]['id']})"
                    )
                index = prompt_int("Joint to associate", 1, len(joints), input_fn)
                joint = joints[index - 1]
                new_id = prompt_int("New servo ID", 0, 253, input_fn)
                if any(
                    name != joint and value["id"] == new_id
                    for name, value in config["motors"].items()
                ):
                    print(
                        f"ID {new_id} is already assigned to another joint; choose a different ID."
                    )
                    continue
                if (
                    input_fn(
                        f"Change ID {servo_id} -> {new_id}; joint={joint}? Type SET {new_id}: "
                    ).strip()
                    != f"SET {new_id}"
                ):
                    print("ID change cancelled")
                    continue
                assignment_changed = (
                    servo_id != new_id or config["motors"][joint]["id"] != new_id
                )
                servo_id = change_id(bus, servo_id, new_id, sleep_fn)
                config["motors"][joint]["id"] = servo_id
                if assignment_changed:
                    config["motors"][joint]["zero_unit"] = None
                    config["timing"]["qualified"] = False
                save_config(path, config)
            elif option == "3":
                role, port = select_board(config, ports, input_fn)
                print(f"Selected port: {port}; current board: {role}")
                role = assign_board(config, port, input_fn)
                save_config(path, config)
                print(f"Board mapping: {port} => {role}")
            elif option in ("2", "4"):
                buses = {board_for_port(config, p): get_bus(p) for p in ports}
                if option == "4":
                    calibrate_unit(buses, config, path, input_fn, sleep_fn)
                else:
                    selected = select_servo(buses, config, input_fn)
                    if selected is None:
                        continue
                    servo_id, joint, bus = selected
                    move_servo(bus, servo_id, joint or "unassigned", input_fn, sleep_fn)
            else:
                print("Choose 1, 2, 3, 4 or q.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Local motors.yml; initializes from motors.yml.example if absent",
    )
    args = parser.parse_args()

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        setup(args.config)
    except (KeyboardInterrupt, EOFError):
        print("Setup cancelled")
        return 130
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
