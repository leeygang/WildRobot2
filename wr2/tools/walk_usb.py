"""Join Pi kernel and Rust transport evidence offline without changing the walk verdict."""

from bisect import bisect_right
from collections import Counter
import json
import re

from wr2.tools.pi_os import throttle_warnings
from wr2.tools.assess_rust_delivery import ROLES


def usb_report(root):
    traces = root / "traces"
    issues = []

    def read(filename):
        path = traces / filename
        try:
            return json.loads(path.read_text()) if path.is_file() else {}
        except (OSError, ValueError):
            issues.append(f"Incomplete {filename}")
            return {}

    before, after = read("usb_before.json"), read("usb_after.json")
    capture = read("capture.json")
    buses = capture.get("bus", {}).get("usb", [])
    if not (
        before or after or buses or issues or (traces / "usb_kernel.jsonl").exists()
    ):
        return None
    if not buses:
        issues.append("Serial trace unavailable")
    power = {}
    for name, snapshot in (("before", before), ("after", after)):
        if not snapshot:
            issues.append(f"Missing {name} snapshot")
            continue
        issues.extend(snapshot.get("errors", []))
        raw = snapshot.get("power", "")
        match = re.fullmatch(r"throttled=(0x[0-9a-fA-F]+)", raw)
        power[name] = dict(
            raw=raw, flags=list(throttle_warnings(int(match[1], 16))) if match else None
        )
    changed = {}
    if before and after:
        for role in ROLES:
            a = before["adapters"].get(role, {})
            b = after["adapters"].get(role, {})
            fields = ("device", "serial", "socket", "devnum")
            changes = {k: [a.get(k), b.get(k)] for k in fields if a.get(k) != b.get(k)}
            if changes:
                changed[role] = changes
    origin = capture.get("origin_unix_s")
    if (
        before
        and after
        and (
            before.get("boot_id") != after.get("boot_id")
            or abs(
                (after["unix_s"] - before["unix_s"])
                - (after["monotonic_s"] - before["monotonic_s"])
            )
            > 0.02  # Avoid assigning the wrong 50 Hz tick after a clock jump.
        )
    ):
        issues.append("Pi boot or wall clock changed. Kernel timing left unaligned.")
        origin = None

    ticks, timeline = [], []
    end = None
    walk = traces / "walk.jsonl"
    if walk.is_file():
        with walk.open() as lines:
            for line in lines:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    issues.append("Incomplete walk log")
                    break
                if row["event"] == "tick":
                    ticks.append((row["time_s"], row["index"], row["state"]))
                elif row["event"] in ("complete", "fault"):
                    end = row["time_s"]
                elif row.get("kind") == "tx_delay":
                    timeline.append(dict(row, source="queue_warning"))

    counts = {}
    for role, bus in zip(ROLES, buses):
        if bus is None:
            issues.append(f"No final serial trace for {role}")
            continue
        events = bus["events"]
        counts[role] = dict(
            transactions=bus["transactions"],
            dropped=bus["dropped"],
            outcomes=dict(Counter(e["outcome"] for e in events)),
        )
        for e in events:
            timeline.append(dict(e, source="serial", bus=role, time_s=e["start_s"]))

    earlier = {}
    kernel = traces / "usb_kernel.jsonl"
    if not kernel.is_file():
        issues.append("Missing kernel journal")
    else:
        for line in kernel.read_text().splitlines():
            try:
                item = json.loads(line)
                unix_s = int(item["__REALTIME_TIMESTAMP"]) / 1e6
            except (KeyError, TypeError, ValueError):
                issues.append("Incomplete journal entry")
                continue
            message = item.get("MESSAGE", "")
            if isinstance(message, list):
                message = bytes(message).decode(errors="backslashreplace")
            if not isinstance(message, str):
                continue
            if before and unix_s < before["unix_s"]:
                # Keep the latest pre-launch evidence separate from this trial.
                for tag, token in (
                    ("power", "undervoltage detected"),
                    ("usb", "usb disconnect"),
                ):
                    if token in message.lower() and unix_s > earlier.get(tag, {}).get(
                        "unix_s", 0
                    ):
                        earlier[tag] = dict(unix_s=unix_s, message=message)
                continue
            if after and unix_s > after["unix_s"]:
                continue
            role = next(
                (
                    role
                    for role, board in before.get("adapters", {}).items()
                    if board.get("socket") and f" {board['socket']}:" in message
                ),
                None,
            )
            timeline.append(
                dict(
                    source="kernel",
                    bus=role,
                    message=message,
                    unix_s=unix_s,
                    time_s=unix_s - origin if origin is not None else None,
                )
            )

    starts = [t[0] for t in ticks]
    for event in timeline:
        t = event["time_s"]
        if t is None:
            event["stage"] = "unknown"
        elif t < 0:
            event["stage"] = "before_runtime"
        elif capture.get("time_s") is not None and t > capture["time_s"]:
            event["stage"] = "after_runtime"
        elif end is not None and t >= end:
            event["stage"] = "release"
        elif (index := bisect_right(starts, t) - 1) >= 0:
            _, event["tick"], event["stage"] = ticks[index]
        else:
            event["stage"] = "startup"
    timeline.sort(key=lambda e: float("inf") if e["time_s"] is None else e["time_s"])
    with (root / "usb_timeline.jsonl").open("w") as out:
        for event in timeline:
            print(json.dumps(event), file=out)
    return dict(
        power=power,
        before_launch=earlier,
        adapter_changes=changed,
        buses=counts,
        diagnostics=issues,
        kernel_events=[e for e in timeline if e["source"] == "kernel"],
        first_transport_fault=next(
            (
                e
                for e in timeline
                if e["source"] == "serial"
                and e["outcome"]
                in ("drain", "queue_check", "write", "clear_input", "read")
            ),
            None,
        ),
    )
