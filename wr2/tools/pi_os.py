"""Inspect the WR2 Raspberry Pi runtime prerequisites without opening devices."""

import grp
import importlib
import os
from pathlib import Path
import platform
import pwd
import shutil
import subprocess
import sys


def _read(path):
    try:
        return Path(path).read_text().strip("\0\n ")
    except OSError:
        return None


def _throttling(warnings):
    """Decode the Raspberry Pi firmware's current and since-boot flags."""
    if not shutil.which("vcgencmd"):
        return None
    try:
        text = subprocess.check_output(
            ["vcgencmd", "get_throttled"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=2,
        )
        flags = int(text.partition("=")[2], 0)
    except (OSError, ValueError, subprocess.SubprocessError):
        warnings.append("Could not read vcgencmd get_throttled")
        return None
    warnings.extend(throttle_warnings(flags))
    return hex(flags)


def throttle_warnings(flags):
    """Decode a live or recorded Raspberry Pi get_throttled bitmask."""
    for bit, name in enumerate(
        ("undervoltage", "ARM frequency cap", "throttling", "soft temperature limit")
    ):
        if flags & (1 << bit):
            yield f"Active {name}"
        elif flags & (1 << (bit + 16)):
            yield f"Earlier {name} since boot"


def _device(path, hint, errors):
    node = Path(path)
    access = dict(path=path, resolved=str(node.resolve()), read_write=False)
    try:
        info = node.stat()
    except FileNotFoundError:
        errors.append(f"Missing {path}. {hint}")
    except OSError as exc:
        errors.append(str(exc))
    else:
        try:
            group = grp.getgrgid(info.st_gid).gr_name
        except KeyError:
            group = str(info.st_gid)
        access.update(group=group, read_write=os.access(node, os.R_OK | os.W_OK))
        if not access["read_write"]:
            errors.append(
                f"No read/write access to {path}. Check group {group} and udev permissions, then log in again."
            )
    return access


def check_os(config):
    errors, warnings = [], []
    system = platform.system()
    try:
        distro = (
            platform.freedesktop_os_release().get("PRETTY_NAME")
            if system == "Linux"
            else None
        )
    except (OSError, AttributeError):
        distro = None
    groups = []
    for gid in sorted(set(os.getgroups()) | {os.getegid()}):
        try:
            groups.append(grp.getgrgid(gid).gr_name)
        except KeyError:
            groups.append(str(gid))
    info = dict(
        system=system,
        distribution=distro,
        kernel=platform.release(),
        machine=platform.machine(),
        model=_read("/proc/device-tree/model"),
        python=platform.python_version(),
        python_bits=64 if sys.maxsize > 2**32 else 32,
        user=pwd.getpwuid(os.geteuid()).pw_name,
        groups=groups,
        fuser=shutil.which("fuser"),
        cpu_governor=_read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        throttled=_throttling(warnings),
    )
    temp = _read("/sys/class/thermal/thermal_zone0/temp")
    info["temperature_c"] = int(temp) / 1000 if temp and temp.isdecimal() else None
    if info["system"] != "Linux":
        errors.append("Run this check on the Raspberry Pi running Linux")
    elif info["machine"] != "aarch64" or info["python_bits"] != 64:
        warnings.append("The tested Pi environment uses 64-bit ARM Linux and Python")
    if sys.version_info < (3, 10):
        errors.append("WR2 requires Python 3.10 or newer")
    if not info["fuser"]:
        errors.append("Install psmisc for the fuser device ownership check")

    spi = (config or {}).get("spi") or {}
    if not isinstance(spi, dict):
        errors.append("Invalid SPI configuration in motors.yml")
        spi = {}
    modules = ["numpy", "yaml", "serial", "spidev", "imufusion", "onnxruntime"]
    if spi.get("int_pin") is not None:
        modules.append("RPi.GPIO")
    packages = {}
    for name in modules:
        try:
            module = importlib.import_module(name)
            if name == "serial" and not hasattr(module, "Serial"):
                raise ImportError("pyserial is missing")
            if (
                name == "onnxruntime"
                and "CPUExecutionProvider" not in module.get_available_providers()
            ):
                raise ImportError("CPUExecutionProvider unavailable")
            packages[name] = getattr(module, "__version__", "available")
        except (ImportError, OSError, RuntimeError, AttributeError) as error:
            packages[name] = None
            errors.append(f"Cannot use {name}. {error}")
    if None in packages.values():
        errors.append(
            "Sync the Pi environment with uv sync --locked --python 3.10 --extra runtime"
        )

    devices = {}
    if config is None:
        errors.append(
            "PyYAML is unavailable. USB port mappings and GPIO settings were not checked."
        )
    else:
        boards = config.get("boards")
        for role in ("left_leg", "right_leg", "upper_body"):
            board = boards.get(role) if isinstance(boards, dict) else None
            port = board.get("port") if isinstance(board, dict) else None
            if isinstance(port, str) and port.startswith("/dev/"):
                devices[role] = _device(
                    port, "Check USB power, cable and /dev/serial/by-id/.", errors
                )
            else:
                errors.append(f"Set the USB port for {role} in motors.yml")
    devices["spi"] = _device(
        "/dev/spidev0.0",
        "Enable SPI0 (dtparam=spi=on in /boot/firmware/config.txt) and reboot.",
        errors,
    )
    if spi.get("int_pin") is not None:
        devices["gpio"] = _device(
            "/dev/gpiomem",
            "Check GPIO support and device permissions for INT1.",
            errors,
        )
    status = "FAIL" if errors else "PASS"
    print(
        f"[{status}] OS  {distro or info['system']}  {info['kernel']}  {info['machine']}  Python {info['python']} ({info['python_bits']}-bit)"
    )
    print(
        f"  {info['model'] or 'Unknown board'}  user={info['user']}  groups={','.join(groups)}"
    )
    cpu_temp = (
        f"{info['temperature_c']:.1f} °C"
        if info["temperature_c"] is not None
        else "unavailable"
    )
    print(
        f"  CPU governor={info['cpu_governor'] or 'unavailable'}  temperature={cpu_temp}  "
        f"throttled={info['throttled'] or 'unavailable'}"
    )
    available = ", ".join(name for name, version in packages.items() if version)
    print(f"  Runtime modules  {available or 'none available'}")
    for name, device in devices.items():
        print(
            f"  {name}  {device['resolved']}  read/write={'yes' if device['read_write'] else 'no'}"
        )
    for warning in warnings:
        print(f"  [WARN] {warning}")
    for error in errors:
        print(f"  {error}")
    return dict(
        **info,
        packages=packages,
        devices=devices,
        errors=errors,
        warnings=warnings,
        passed=not errors,
    )
