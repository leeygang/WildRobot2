"""Pi-side USB transfer timing for the attended standing setup."""

from contextlib import contextmanager
from pathlib import Path
import subprocess
import time

import yaml


# usbmon 1u text format. Store transfer identifiers and timing, never payloads.
# Filter in a separate unprivileged process, off the servo control threads.
FILTER = r"""
$3 ~ /^[SCE]$/ && split($4, a, ":") == 4 &&
(a[1] == "Bi" || a[1] == "Bo") && a[2]+0 == bus && a[3]+0 == dev {
    print $1, $2, $3, $4, $5, $6
    if (++count == 1) fflush()
}
"""


def adapter(session):
    config = yaml.safe_load((session / "motors.yml").read_text())
    port = Path(config["boards"]["right_leg"]["port"])
    tty = port.resolve(strict=True)
    usb = (Path("/sys/class/tty") / tty.name / "device").resolve(strict=True).parent
    bus = int((usb / "busnum").read_text())
    dev = int((usb / "devnum").read_text())
    serial = (usb / "serial").read_text().strip()
    if not serial or not port.name.endswith(f"_{serial}-if00"):
        raise RuntimeError("Cannot identify the configured right-leg USB adapter")
    return bus, dev, serial


@contextmanager
def record(session):
    """Start before setup opens the ports and stop after torque cleanup."""
    bus, dev, serial = adapter(session)
    path = session / "right_leg.usbmon"
    print(
        f"Tracing right_leg {serial}, USB {bus}:{dev}. Pi sudo may prompt.", flush=True
    )
    subprocess.run(["sudo", "modprobe", "usbmon"], check=True)
    # Only the fixed debugfs reader runs as root. Acknowledge the open before
    # starting setup. Bound its lifetime even if SSH or the controller dies.
    reader = [
        "sudo",
        "-n",
        "sh",
        "-ec",
        'exec 3<"$1"; echo READY; exec /usr/bin/timeout -k 2s 300s /usr/bin/cat <&3',
        "usbmon",
        f"/sys/kernel/debug/usb/usbmon/{bus}u",
    ]
    with (
        path.open("x") as log,
        subprocess.Popen(
            reader, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0
        ) as source,
    ):
        filtered = None
        try:
            if source.stdout.readline() != b"READY\n":
                raise RuntimeError(
                    "Cannot open usbmon. Check Pi sudo and debugfs. No setup started."
                )
            print(f"# right_leg {serial} bus={bus} dev={dev}", file=log)
            print(f"# monotonic_s={time.monotonic()} unix_s={time.time()}", file=log)
            print(
                "# urb timestamp_us event endpoint status length", file=log, flush=True
            )
            header_size = path.stat().st_size
            filtered = subprocess.Popen(
                ["awk", "-v", f"bus={bus}", "-v", f"dev={dev}", FILTER],
                stdin=source.stdout,
                stdout=log,
            )
            source.stdout.close()
            print(
                "USB recording started (5 min limit). At READY type q to release without saving.",
                flush=True,
            )
            yield
        finally:
            if source.poll() is not None:
                print("WARNING USB reader stopped early. Check the trace.", flush=True)
            else:
                source.terminate()
                try:
                    source.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    source.kill()
            if filtered is not None:
                try:
                    filtered.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    filtered.kill()
                    filtered.wait()
                if filtered.returncode or path.stat().st_size <= header_size:
                    print("WARNING Incomplete USB trace.", flush=True)
