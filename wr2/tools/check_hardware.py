"""Check the OS, WR2 servo buses and ICM-45686 directly on the Pi.

Run with the robot supported and still. The servo buses receive only reads.
The IMU probe resets and configures the sensor for a short raw-data capture.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from wr2.tools.pi_os import check_os


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "descriptions/wr2/motors.yml"


def check_port(port):
    if not Path(port).exists():
        raise FileNotFoundError(f"Device missing: {port}")
    try:
        owners = subprocess.run(["fuser", port], capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError(
            "Install psmisc on the Pi to check device ownership with fuser"
        ) from None
    if owners.returncode != 1:
        raise RuntimeError(
            f"Busy or inaccessible device {port} {owners.stdout.strip()}"
        )


def check_board(port, expected, assignments):
    from wr2.tools import servo_setup

    result = dict(port=port, expected=expected, detected=[], readings=[], errors=[])
    errors = result["errors"]
    try:
        check_port(port)
        with closing(servo_setup.open_bus(port)) as bus:
            detected = servo_setup.scan_servo_ids(bus, verbose=False)
            result["detected"] = list(detected)
            for sid in sorted(set(detected) - expected.keys()):
                other = assignments.get(sid, "no configured joint")
                errors.append(f"Unexpected ID {sid} ({other})")
            for sid, joint in expected.items():
                if sid not in detected:
                    errors.append(f"Missing ID {sid} ({joint})")
                    continue
                position = bus.read_position(sid)
                if position is None:
                    position = bus.read_position(sid)
                voltage = bus.read_voltage_v(sid)
                temperature = bus.read_temperature_c(sid)
                torque = servo_setup.read_torque_state(bus, sid)
                result["readings"].append(
                    dict(
                        id=sid,
                        joint=joint,
                        position=position,
                        voltage_v=voltage,
                        temperature_c=temperature,
                        torque_on=torque,
                    )
                )
                if (
                    position is None
                    or not 0 <= position <= servo_setup.MAX_UNIT
                    or voltage is None
                    or not 9.6 <= voltage <= 12.6
                    or temperature is None
                    or not 0 <= temperature < 80
                    or torque is None
                ):
                    errors.append(
                        f"Missing or out-of-range feedback for ID {sid} ({joint})"
                    )
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        errors.append(str(error))
    result["passed"] = not errors
    return result


def check_servos(config):
    from wr2.tools.servo_zero import servo_inventory

    inventory = servo_inventory(config)
    assignments = {
        sid: f"expected on {role} for {joint}"
        for role, joints in inventory.items()
        for sid, joint in joints.items()
    }
    print(
        "Scanning the three configured USB buses twice. Servo torque stays unchanged.",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=len(inventory)) as pool:
        scans = {
            role: pool.submit(
                check_board, config["boards"][role]["port"], joints, assignments
            )
            for role, joints in inventory.items()
        }
        boards = {role: scan.result() for role, scan in scans.items()}
    for role, board in boards.items():
        status = "PASS" if board["passed"] else "FAIL"
        matched = len(set(board["detected"]) & board["expected"].keys())
        print(
            f"[{status}] {role}  {matched}/{len(board['expected'])} expected IDs  {board['port']}"
        )
        for row in board["readings"]:
            print(
                f"  ID {row['id']:3}  {row['joint']:<22}  position={row['position']}  "
                f"{row['voltage_v']} V  {row['temperature_c']} °C  torque_on={row['torque_on']}"
            )
        for error in board["errors"]:
            print(f"  {error}")
    return dict(passed=all(b["passed"] for b in boards.values()), boards=boards)


def check_imu(config, output):
    from wr2.sensing.icm45686 import validate_config
    from wr2.sensing.icm45686_imu import sensor_kind
    from wr2.tools import probe_icm45686

    if sensor_kind(config) != "icm45686":
        raise ValueError("Expected ICM-45686 in motors.yml. Check imu.sensor and spi.")
    spi = config["spi"]
    validate_config(spi)
    check_port("/dev/spidev0.0")
    print("Checking ICM-45686 on SPI0 CE0. Keep the torso still.", flush=True)
    report = probe_icm45686.probe(spi, output, duration=2, cycles=1, verbose=False)
    if report.get("interrupted"):
        raise KeyboardInterrupt
    cycle = report["cycles"][0]
    status = "PASS" if report["passed"] else "FAIL"
    print(f"[{status}] ICM-45686  /dev/spidev0.0")
    if cycle.get("identity_reads"):
        print(f"  WHO_AM_I={cycle['identity_reads'][-1]:#04x}")
    metrics = cycle["metrics"]
    if metrics.get("count"):
        print(
            f"  {metrics['rate_hz']:.1f} Hz  "
            f"max gap={1000 * metrics['max_host_gap_s']:.1f} ms  "
            f"gravity={metrics['gravity_norm_mean_g']:.3f} g"
        )
        if metrics["irq_tested"]:
            print(
                f"  INT1 GPIO17 high on {metrics['irq_high_fraction']:.1%} of data-ready samples"
            )
    if spi["int_pin"] is None:
        print("  INT1 omitted in configuration. Only SPI is checked.")
    for error in cycle["errors"]:
        print(f"  {error}")
    return cycle


def run(config_path, output, *, os_only=False):
    # Keep the OS diagnostics usable even before the runtime extra is installed.
    try:
        import yaml
    except ImportError:
        config = None
    else:
        try:
            config = yaml.safe_load(config_path.read_text())
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid hardware configuration. {error}") from error
        if not isinstance(config, dict) or config.get("schema_version") != 1:
            raise ValueError("Unsupported hardware configuration schema")
    output.mkdir(parents=True, exist_ok=False)
    results = {"os": check_os(config)}
    for name, check in (
        ("servos", lambda: check_servos(config)),
        ("imu", lambda: check_imu(config, output / "imu")),
    ):
        if os_only:
            break
        if config is None:
            reason = "Hardware configuration could not be read."
            print(f"[SKIP] {name}  {reason}")
            results[name] = dict(passed=False, skipped=True, reason=reason)
            continue
        try:
            results[name] = check()
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            ImportError,
        ) as error:
            print(f"[FAIL] {name}  {error}")
            results[name] = dict(passed=False, errors=[str(error)])
    passed = all(result["passed"] for result in results.values())
    summary = output / "summary.json"
    summary.write_text(
        json.dumps(dict(passed=passed, **results), indent=2, allow_nan=False) + "\n"
    )
    label = "OS" if os_only else "Hardware"
    print(
        f"{label} check {'PASSED' if passed else 'FAILED'}. Report saved to {summary}"
    )
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--os-only",
        action="store_true",
        help="Check OS, runtime dependencies and device access without opening any buses",
    )
    parser.add_argument(
        "--output", type=Path, help="New directory for the report and raw IMU samples"
    )
    args = parser.parse_args()
    output = args.output or Path("results/hardware") / datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")
    try:
        return 0 if run(args.config, output, os_only=args.os_only) else 1
    except KeyboardInterrupt:
        print("Hardware check interrupted.")
        return 130
    except (OSError, ValueError) as error:
        parser.exit(1, f"Hardware check failed. {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
