"""Compare WR2's three USB paths from the Mac using only HTD identity reads."""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


def identity(port, sid):
    from wr2.actuation.htd45h import CMD_ID_READ, build_packet, parse_packets

    if not 0 <= sid <= 253:
        raise ValueError(f"Invalid unicast ID {sid}")
    port.reset_input_buffer()
    request = build_packet(sid, CMD_ID_READ)
    start = time.monotonic()
    if port.write(request) != len(request):
        return dict(status="short_write")
    # pySerial.flush() would enter the same unbounded tcdrain as the Rust bug.
    while pending := port.out_waiting:
        if time.monotonic() - start >= 0.020:
            return dict(status="tx_stalled", pending=pending)
        time.sleep(0.0001)
    sent = time.monotonic()
    tx_ms = round((sent - start) * 1000, 3)
    data = bytearray()
    # Observe late replies separately from the runtime's 8 ms receive window.
    while time.monotonic() - sent < 0.050:
        chunk = port.read(port.in_waiting or 1)
        if not chunk:
            continue
        data.extend(chunk)
        received = time.monotonic()
        for packet in parse_packets(data):
            if (packet.servo_id, packet.command, packet.params) == (
                sid,
                CMD_ID_READ,
                (sid,),
            ):
                delay = received - sent
                return dict(
                    status="ok" if delay < 0.008 else "late",
                    tx_ms=tx_ms,
                    reply_ms=round(delay * 1000, 3),
                )
    return dict(
        status="invalid_reply" if data else "no_reply",
        tx_ms=tx_ms,
        rx_hex=data[:32].hex(),
    )


def probe(config):
    import serial

    boards = config["boards"]
    # Avoid competing with an existing session, even on the two healthy ports.
    for board in boards.values():
        path = board["port"]
        if (
            Path(path).exists()
            and subprocess.run(["fuser", path], capture_output=True).returncode != 1
        ):
            raise SystemExit(
                f"Busy or inaccessible port {path}. Stop other controllers first."
            )
    all_replied = True
    for role in ("left_leg", "right_leg", "upper_body"):
        board = boards[role]
        path = board["port"]
        info = dict(role=role, port=path, device=str(Path(path).resolve()))
        print(json.dumps(info), flush=True)
        try:
            with serial.Serial(
                path, 115200, timeout=0.001, write_timeout=0.020, exclusive=True
            ) as port:
                for joint in board["joints"]:
                    sid = config["motors"][joint]["id"]
                    result = identity(port, sid)
                    print(json.dumps(dict(role=role, id=sid, **result)), flush=True)
                    all_replied &= result["status"] == "ok"
                    if result["status"] in ("tx_stalled", "short_write"):
                        break
        except OSError as exc:
            all_replied = False
            print(
                json.dumps(dict(role=role, status="io_error", error=str(exc))),
                flush=True,
            )
    return all_replied


def main():
    if sys.argv[0] == "-":
        import yaml

        return int(
            not probe(
                yaml.safe_load(Path("wr2/descriptions/wr2/motors.yml").read_text())
            )
        )
    output = Path(__file__).resolve().parents[1] / "results/runtime/servo_buses"
    output.mkdir(parents=True, exist_ok=True)
    path = output / datetime.now(timezone.utc).strftime("scan_%Y%m%d_%H%M%S.log")
    print(
        f"Read-only USB and servo ID check. Torque stays unchanged. Log {path}",
        flush=True,
    )
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ForwardAgent=no",
        "leeygang@wrdev.local",
        'cd "$HOME/projects/WildRobot2" && timeout -k 2s 15s .venv/bin/python -u -',
    ]
    with path.open("x") as log:
        try:
            run = subprocess.run(
                cmd,
                input=Path(__file__).read_bytes(),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=25,
            )
        except subprocess.TimeoutExpired:
            print("SSH timed out. Check the last reported device.", file=log)
            return 1
        finally:
            log.flush()
            print(path.read_text(), end="")
    return run.returncode


if __name__ == "__main__":
    sys.exit(main())
