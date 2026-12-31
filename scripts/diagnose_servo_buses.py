"""Capture USB and WR2 worker diagnostics on the Pi and collect them on the Mac."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time


def send_query(port, request):
    if pending := port.out_waiting:
        return dict(status="tx_pending", pending=pending)
    start = time.monotonic()
    if port.write(request) != len(request):
        return dict(status="short_write")
    # pySerial.flush() would enter the same unbounded tcdrain as the Rust bug.
    while pending := port.out_waiting:
        if time.monotonic() - start >= 0.020:
            return dict(status="tx_stalled", pending=pending)
        time.sleep(0.0001)
    return time.monotonic(), start


def identity(port, sid):
    from wr2.actuation.htd45h import CMD_ID_READ, build_packet, parse_packets

    if not 0 <= sid <= 253:
        raise ValueError(f"Invalid unicast ID {sid}")
    port.reset_input_buffer()
    result = send_query(port, build_packet(sid, CMD_ID_READ))
    if isinstance(result, dict):
        return result
    sent, start = result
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


def print_record(record):
    print(json.dumps(record), flush=True)


def elapsed_ms(start):
    return round(1000 * (time.monotonic() - start), 3)


def usb_load_test(port):
    """Match a 60-byte leg update using ten unicast ID reads, with no motors moving."""
    from wr2.actuation.htd45h import CMD_ID_READ, build_packet

    request = build_packet(253, CMD_ID_READ)
    transactions = []
    bursts = []
    started = time.monotonic()
    for tick in range(240):
        start = time.monotonic()
        for frame in range(10):
            try:
                if port.in_waiting:
                    return dict(status="unexpected_input", tick=tick, frame=frame)
                result = send_query(port, request)
            except OSError as exc:
                result = dict(status="io_error", error=str(exc))
            if isinstance(result, dict):
                return dict(tick=tick, frame=frame, **result)
            sent, begin = result
            transactions.append(round(1000 * (sent - begin), 3))
        bursts.append(elapsed_ms(start))
        # Do not catch up missed periods by flooding the next interval.
        time.sleep(max(0, 0.020 - (time.monotonic() - start)))
    return dict(
        status="usb_load_complete",
        frames=len(transactions),
        bytes_per_burst=10 * len(request),
        rate_hz=round(len(bursts) / (time.monotonic() - started), 2),
        tx_median_ms=statistics.median(transactions),
        tx_max_ms=max(transactions),
        burst_median_ms=statistics.median(bursts),
        burst_max_ms=max(bursts),
        worst_tick=bursts.index(max(bursts)),
        over_20ms=sum(ms > 20 for ms in bursts),
    )


def probe(config, emit=print_record, *, usb_load=False):
    import serial

    boards = config["boards"]
    if usb_load and any(m["id"] == 253 for m in config["motors"].values()):
        raise ValueError("USB load probe requires unassigned ID 253")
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
        emit(dict(event="port_opening", **info))
        phase = "open"
        start = time.monotonic()
        try:
            with serial.Serial(
                path, 115200, timeout=0.001, write_timeout=0.020, exclusive=True
            ) as port:
                emit(dict(event="port_open", role=role, open_ms=elapsed_ms(start)))
                if usb_load:
                    result = usb_load_test(port)
                    emit(dict(event="usb_load", role=role, **result))
                    all_replied &= result["status"] == "usb_load_complete"
                else:
                    for joint in board["joints"]:
                        sid = config["motors"][joint]["id"]
                        start = time.monotonic()
                        try:
                            result = identity(port, sid)
                        except OSError as exc:
                            result = dict(status="io_error", error=str(exc))
                        emit(
                            dict(
                                role=role, id=sid, query_ms=elapsed_ms(start), **result
                            )
                        )
                        all_replied &= result["status"] == "ok"
                        if result["status"] in (
                            "tx_pending",
                            "tx_stalled",
                            "short_write",
                            "io_error",
                        ):
                            break
                # Persist the query outcome before a potentially slow tty close.
                phase = "close"
                emit(dict(event="port_closing", role=role))
                start = time.monotonic()
            emit(dict(event="port_closed", role=role, close_ms=elapsed_ms(start)))
        except OSError as exc:
            all_replied = False
            error = dict(status="io_error", phase=phase, error=str(exc))
            emit(dict(role=role, elapsed_ms=elapsed_ms(start), **error))
    return all_replied


REPORTS = Path("results/runtime/servo_buses")
SCAN_NAME = re.compile(r"scan_[0-9]{8}_[0-9]{6}_[0-9]{6}\.jsonl")
PROC = Path("/proc")
TTY = Path("/sys/class/tty")
BY_ID = Path("/dev/serial/by-id")


def command(*args):
    try:
        run = subprocess.run(
            args,
            text=True,
            errors="replace",
            capture_output=True,
            timeout=60 if args[0] == "sudo" else 5,
        )
        return dict(
            code=run.returncode, output=run.stdout.strip(), error=run.stderr.strip()
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(code=None, output="", error=str(exc))


def process_state(pid):
    # ps -C alone misses the named bus workers. Limit /proc reads to this WR2 PID.
    tasks = command("ps", "-T", "-p", pid, "-o", "tid=,stat=,wchan:40=,etime=,comm=")
    threads = []
    for line in tasks["output"].splitlines():
        fields = line.split(maxsplit=4)
        if len(fields) != 5:
            threads.append(dict(unparsed=line))
            continue
        tid, state, wait, elapsed, name = fields
        thread = dict(tid=tid, name=name, state=state, wait=wait, elapsed=elapsed)
        if wait == "tty_wait_until_sent":
            try:
                root = PROC / pid
                call = (root / "task" / tid / "syscall").read_text().split()
                # AArch64 ioctl(fd, request, arg). Exclude registers and memory addresses.
                if (
                    len(call) >= 4
                    and call[0] == "29"
                    and call[2:4] == ["0x5409", "0x1"]
                ):
                    fd = int(call[1], 0)
                    target = os.readlink(root / "fd" / str(fd))
                    if target.startswith(("/dev/ttyACM", "/dev/ttyUSB")):
                        thread.update(device=target, fd=fd, ioctl=call[2], arg=call[3])
            except (OSError, ValueError) as exc:
                thread["detail_error"] = str(exc)
        threads.append(thread)
    return dict(pid=pid, threads=threads, error=tasks["error"])


def usb_adapters():
    """Include CDC adapters even when a changed serial breaks a saved by-id link."""
    for tty in sorted(TTY.glob("ttyACM[0-9]*")):
        usb = (tty / "device").resolve().parent
        row = dict(event="usb_adapter", device=f"/dev/{tty.name}", socket=usb.name)
        try:
            row["by_id"] = [
                link.name
                for link in sorted(BY_ID.glob("*"))
                if link.resolve() == Path(row["device"])
            ]
            serial = (usb / "serial").read_bytes().removesuffix(b"\n")
            row.update(
                serial=serial.decode("ascii", "backslashreplace"),
                serial_hex=serial.hex(),
            )
        except OSError as exc:
            row["error"] = str(exc)
        yield row


def capture(root, *, host_only=False, sudo_journal=False, usb_load=False):
    """Keep the snapshot even when a busy or stalled port prevents a scan."""
    output = root / REPORTS
    output.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = output / now.strftime("scan_%Y%m%d_%H%M%S_%f.jsonl")
    with path.open("x", buffering=1) as log:

        def emit(row):
            print(json.dumps(row), file=log)

        emit(
            dict(
                event="start",
                report=path.name,
                utc=now.isoformat(),
                host=platform.node(),
                kernel=platform.release(),
                host_only=host_only,
                usb_load=usb_load,
            )
        )
        print(f"Pi report {path}", file=sys.stderr, flush=True)
        processes = command("ps", "-C", "wr2", "-o", "pid=")
        emit(dict(event="process_check", **processes))
        pids = [p for p in processes["output"].split() if p.isdecimal()]
        for pid in pids:
            emit(dict(event="wr2", **process_state(pid)))
        for adapter in usb_adapters():
            emit(adapter)
        emit(dict(event="usb_tree", **command("lsusb", "-t")))
        emit(dict(event="pi_power", **command("vcgencmd", "get_throttled")))
        journal = [
            "journalctl",
            "-k",
            "--all",
            "--utc",
            "--no-pager",
            "-o",
            "short-iso",
            "-n",
            "150",
            "-g",
            "(?i)usb |cdc_acm|ttyACM|ttyUSB|under.?volt|over.?current",
        ]
        if sudo_journal:
            journal = ["sudo", *journal]
        emit(dict(event="kernel_usb", **command(*journal)))
        try:
            import yaml

            try:
                config = yaml.safe_load(
                    (root / "wr2/descriptions/wr2/motors.yml").read_text()
                )
            except yaml.YAMLError:
                raise ValueError("Invalid motors.yml") from None
            for role, board in config["boards"].items():
                port = Path(board["port"])
                tty = port.resolve()
                device = TTY / tty.name / "device"
                emit(
                    dict(
                        event="mapping",
                        role=role,
                        port=str(port),
                        device=str(tty),
                        present=port.exists(),
                        owners=command("fuser", str(port)) if port.exists() else None,
                        usb_path=str(device.resolve()) if device.exists() else None,
                    )
                )
            if host_only:
                status = "host_only"
            elif pids or processes["code"] != 1 or processes["error"]:
                status = "skipped"
                emit(
                    dict(
                        event="skip",
                        reason="WR2 is running or process check failed",
                        **processes,
                    )
                )
            elif usb_load:
                status = (
                    "usb_load_complete"
                    if probe(config, emit, usb_load=True)
                    else "check_required"
                )
            else:
                status = "ok" if probe(config, emit) else "check_required"
        except (
            OSError,
            ImportError,
            ValueError,
            KeyError,
            TypeError,
            SystemExit,
        ) as exc:
            status = "skipped"
            emit(dict(event="skip", reason=str(exc)))
        emit(
            dict(event="end", status=status, utc=datetime.now(timezone.utc).isoformat())
        )
    return path, int(status not in ("ok", "host_only", "usb_load_complete"))


def latest(output):
    paths = [
        p
        for p in output.glob("scan_*.jsonl")
        if SCAN_NAME.fullmatch(p.name)
        and not p.is_symlink()
        and p.is_file()
        and p.stat().st_size
    ]
    if not paths:
        raise SystemExit("No saved servo diagnostic on the Pi.")
    return max(paths)


def show(path):
    print(f"Report saved to {path}")
    end = None
    sockets = {}
    roles = {}
    power = ""
    journal = ""
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        event = row.get("event")
        if event == "usb_adapter":
            sockets[row["socket"]] = row["device"]
        elif event == "mapping":
            roles[row["device"]] = row["role"]
        elif event == "pi_power":
            power = row.get("output", "")
        elif event == "kernel_usb":
            journal = row.get("output", "")
        if event == "end":
            end = row["status"]
        elif (
            event in ("wr2", "usb_adapter", "mapping", "skip")
            or "status" in row
            or (event or "").startswith("port_")
        ):
            print_record(row)
        elif row.get("error"):
            print(f"{event}  {row['error']}")
    print(f"Diagnostic status  {end or 'incomplete'}")
    # An adapter can reconnect and answer every query after a supply dip.
    warnings = []
    if match := re.fullmatch(r"throttled=(0x[0-9a-fA-F]+)", power):
        flags = int(match[1], 16)
        try:
            from wr2.tools.pi_os import throttle_warnings
        except ImportError:
            # --local also supports copying only this script to an older Pi.
            if flags:
                warnings.append(f"Pi {power}  Use --collect on the Mac to decode.")
        else:
            warnings.extend(
                f"Pi {power}  {message}" for message in throttle_warnings(flags)
            )
    for line in sorted(journal.splitlines()):
        if re.search(r"under.?voltage detected|over.?current", line, re.I):
            warnings.append(f"Kernel history  {line}")
        elif match := re.search(r"usb ([\d.-]+): USB disconnect", line):
            role = roles.get(sockets.get(match[1]))
            suffix = f" (socket currently used by {role})" if role else ""
            warnings.append(f"Kernel history  {line}{suffix}")
    for message in warnings:
        text = f"WARNING {message}"
        print(f"\033[33m{text}\033[0m" if sys.stdout.isatty() else text)


def remote(root, *, collect=False, host_only=False, usb_load=False):
    # Stream this exact script so locally committed changes need no Pi git pull.
    mode = (
        "--collect"
        if collect
        else "--host-only"
        if host_only
        else "--usb-load"
        if usb_load
        else ""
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
        f'cd "$HOME/projects/WildRobot2" && timeout -k 2s 40s .venv/bin/python -u - {mode}',
    ]
    try:
        run = subprocess.run(
            cmd, input=Path(__file__).read_bytes(), stdout=subprocess.PIPE, timeout=50
        )
    except subprocess.TimeoutExpired:
        raise SystemExit(
            "SSH timed out. Use --collect to recover the Pi report."
        ) from None
    if not run.stdout:
        if not collect and run.returncode != 255:
            print("No report received. Use --collect to recover saved Pi output.")
        return run.returncode or 1
    try:
        name = json.loads(run.stdout.splitlines()[0])["report"]
    except (ValueError, KeyError, TypeError):
        raise SystemExit("Invalid Pi report header") from None
    if not isinstance(name, str) or not SCAN_NAME.fullmatch(name):
        raise SystemExit("Invalid Pi report name")
    path = root / REPORTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise SystemExit(f"Refusing to follow a link at {path}")
    existing = path.read_bytes() if path.exists() else b""
    if not run.stdout.startswith(existing):
        raise SystemExit(f"Refusing to overwrite a different report at {path}")
    with path.open("ab") as log:
        log.write(run.stdout[len(existing) :])
    show(path)
    return run.returncode


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--local", action="store_true", help="run directly on the Pi")
    modes.add_argument(
        "--collect",
        action="store_true",
        help="copy the latest saved Pi report without a new scan",
    )
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument(
        "--usb-load",
        action="store_true",
        help="servo power OFF, USB transmit timing only, 4.8 s per adapter using unicast ID reads",
    )
    probes.add_argument(
        "--host-only",
        action="store_true",
        help="inspect Linux without opening servo ports",
    )
    parser.add_argument(
        "--sudo-journal",
        action="store_true",
        help="on the Pi only, use sudo for the filtered kernel log",
    )
    args = parser.parse_args()
    if args.collect and (args.host_only or args.usb_load):
        parser.error("--collect retrieves an existing report")
    if args.sudo_journal and not args.local:
        parser.error("--sudo-journal requires --local")
    streamed = sys.argv[0] == "-"
    if args.usb_load and not streamed:
        print(
            "USB transmit test only. Keep servo power OFF and Pi power ON. About 15 seconds.",
            flush=True,
        )
    root = Path.cwd() if streamed else Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    if not streamed and not args.local:
        return remote(
            root, collect=args.collect, host_only=args.host_only, usb_load=args.usb_load
        )
    if args.collect:
        path, code = latest(root / REPORTS), 0
    else:
        path, code = capture(
            root,
            host_only=args.host_only,
            sudo_journal=args.sudo_journal,
            usb_load=args.usb_load,
        )
    if streamed:
        sys.stdout.buffer.write(path.read_bytes())
    else:
        show(path)
    return code


if __name__ == "__main__":
    sys.exit(main())
