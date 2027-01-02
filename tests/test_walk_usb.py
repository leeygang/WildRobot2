"""Synthetic USB evidence only. No serial, Pi, or policy access."""

import json
from pathlib import Path
import subprocess

import pytest

from scripts import walk_usb_snapshot as monitor
from wr2.tools.walk_usb import usb_report


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_capture_can_run_when_journal_inaccessible(tmp_path, monkeypatch):
    (tmp_path / "motors.yml").write_text("boards:\n  left_leg: {port: /missing/wr2}\n")

    def fake(cmd, **kwargs):
        assert kwargs["timeout"] == 2
        if cmd[0] == "vcgencmd":
            return "throttled=0x50000"
        assert cmd[0] == "journalctl"
        raise subprocess.TimeoutExpired(cmd, 2)

    monkeypatch.setattr(monitor.subprocess, "check_output", fake)
    monitor.snapshot(tmp_path, "after")
    snapshot = json.loads((tmp_path / "usb_after.json").read_text())
    assert snapshot["power"] == "throttled=0x50000"
    assert snapshot["adapters"]["left_leg"]["device"] is None
    assert "journalctl" in snapshot["errors"][0]


def test_usb_snapshot_records_power_policy_separately_from_delay(tmp_path, monkeypatch):
    (tmp_path / "motors.yml").write_text("boards:\n  right_leg: {port: /missing/wr2}\n")
    values = {"control": "on", "runtime_status": "active",
              "autosuspend_delay_ms": "2000", "runtime_suspended_time": "0"}
    monkeypatch.setattr(monitor, "read", lambda path: values.get(path.name))
    monkeypatch.setattr(monitor.subprocess, "check_output", lambda *a, **k: "throttled=0x0")
    monitor.snapshot(tmp_path, "before")
    right = json.loads((tmp_path / "usb_before.json").read_text())["adapters"]["right_leg"]
    assert right["power_control"] == "on"
    assert right["autosuspend_delay_ms"] == "2000"
    assert right["runtime_status"] == "active"
    assert right["runtime_suspended_ms"] == "0"


@pytest.mark.parametrize("clock_jump", [0, 60])
def test_host_events_and_serial_faults_share_the_walk_clock(tmp_path, clock_jump):
    root = tmp_path / "traces"
    root.mkdir()
    for phase, timestamp, devnum in [("before", 100, "4"), ("after", 130, "6")]:
        row = dict(
            unix_s=timestamp,
            monotonic_s=timestamp + (clock_jump if phase == "after" else 0),
            power="throttled=0x50000",
            adapters={"right_leg": dict(devnum=devnum, socket="1-1.3")},
        )
        (root / f"usb_{phase}.json").write_text(json.dumps(row))
    write_rows(
        root / "usb_kernel.jsonl",
        [
            dict(
                __REALTIME_TIMESTAMP="115010000",
                MESSAGE="usb 1-1.3: USB disconnect, device number 4",
            ),
            dict(
                __REALTIME_TIMESTAMP="98000000", MESSAGE="hwmon: Undervoltage detected!"
            ),
        ],
    )
    write_rows(
        root / "walk.jsonl",
        [
            dict(event="tick", time_s=14.98, index=599, state="stand"),
            dict(event="tick", time_s=15, index=600, state="walk"),
            dict(event="walk_warning", kind="tx_delay", time_s=15.025, id=20),
            dict(event="fault", time_s=15.1),
        ],
    )
    bus = dict(
        transactions=5000,
        dropped=1,
        events=[
            dict(start_s=0.3, id=20, outcome="no_reply"),
            dict(start_s=15.005, id=20, outcome="drain", last_pending=640),
            dict(start_s=15.2, id=20, outcome="write"),
        ],
    )
    (root / "capture.json").write_text(
        json.dumps(dict(origin_unix_s=100, time_s=16, bus={"usb": [None, bus, None]}))
    )
    result = usb_report(tmp_path)
    assert result["adapter_changes"] == {"right_leg": {"devnum": ["4", "6"]}}
    assert result["before_launch"]["power"]["unix_s"] == 98
    assert result["power"]["after"]["flags"] == [
        "Earlier undervoltage since boot",
        "Earlier throttling since boot",
    ]
    assert result["buses"]["right_leg"]["dropped"] == 1
    fault = result["first_transport_fault"]
    assert (fault["bus"], fault["tick"], fault["last_pending"]) == (
        "right_leg",
        600,
        640,
    )
    (event,) = result["kernel_events"]
    assert event["bus"] == "right_leg"
    if clock_jump:
        assert event["time_s"] is None and event["stage"] == "unknown"
    else:
        assert event["time_s"] == pytest.approx(15.01)
        assert event["tick"] == 600
    timeline = [
        json.loads(s)
        for s in (tmp_path / "usb_timeline.jsonl").read_text().splitlines()
    ]
    assert [e["stage"] for e in timeline if e["source"] == "serial"] == [
        "startup",
        "walk",
        "release",
    ]
    assert any(e["source"] == "queue_warning" for e in timeline)


@pytest.mark.parametrize("rc", [0, 1])
def test_pi_snapshot_also_runs_when_walk_fails(tmp_path, rc):
    # Run the actual remote shell fragment with shell functions as stand-ins.
    source = (Path(__file__).parents[1] / "scripts/qualify_rust_walk.sh").read_text()
    setup = source[source.index("usb_snapshot() {") : source.index('"$py" - "$run" <<')]
    setup = setup.replace(
        "PI\ncat scripts/walk_usb_snapshot.py\ncat <<'PI'",
        Path(monitor.__file__).read_text(),
    )
    run = source[source.index('"$bin" supported-walk') : source.index('"$bin" replay')]
    result = subprocess.run(
        [
            "/bin/sh",
            "-c",
            f"""
set -eu
py=python
run=test
bin=mock_walk
timeout() {{ echo "$7" >> phases; return 1; }}
mock_walk() {{ echo walking >> phases; return {rc}; }}
{setup}
{run}
""",
        ],
        cwd=tmp_path,
    )
    assert result.returncode == rc
    assert (tmp_path / "phases").read_text().splitlines() == [
        "before",
        "walking",
        "after",
    ]
