"""Read Pi host state before/after a walk. Never open a serial port."""

import json
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    try:
        return path.read_text(errors="backslashreplace").strip()
    except OSError:
        return None


def snapshot(root, phase):
    import yaml

    errors = []

    def command(*args):
        try:
            return subprocess.check_output(
                args, text=True, errors="replace", stderr=subprocess.PIPE, timeout=2
            ).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"{args[0]}: {exc}")
            return ""

    result = dict(
        unix_s=time.time(),
        monotonic_s=time.monotonic(),
        boot_id=read(Path("/proc/sys/kernel/random/boot_id")),
        power=command("vcgencmd", "get_throttled"),
        adapters={},
        errors=errors,
    )
    config = yaml.safe_load((root / "motors.yml").read_text())
    for role, board in config["boards"].items():
        path = Path(board["port"])
        tty = path.resolve()
        usb = (Path("/sys/class/tty") / tty.name / "device").resolve().parent
        result["adapters"][role] = dict(
            port=str(path),
            device=str(tty) if path.exists() else None,
            socket=usb.name if usb.exists() and path.exists() else None,
            devnum=read(usb / "devnum"),
            serial=read(usb / "serial"),
            power_control=read(usb / "power/control"),
            autosuspend_delay_ms=read(usb / "power/autosuspend_delay_ms"),
            runtime_suspended_ms=read(usb / "power/runtime_suspended_time"),
            runtime_status=read(usb / "power/runtime_status"),
        )
    # Keep the hardware snapshot even if reading the journal fails or times out.
    (root / f"usb_{phase}.json").write_text(json.dumps(result, indent=2))
    if phase == "after":
        log = command(
            "journalctl",
            "-k",
            "--no-pager",
            "-o",
            "json",
            "--output-fields=MESSAGE",
            "-n",
            "200",
            "-g",
            "(?i)usb |cdc_acm|ttyACM|ttyUSB|xhci|under.?volt|over.?current|voltage normali",
        )
        (root / "usb_kernel.jsonl").write_text(log)
        if errors:
            (root / "usb_after.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    snapshot(Path(sys.argv[1]), sys.argv[2])
