"""No physical serial or network access."""

import json
from types import SimpleNamespace
import sys

import pytest

from scripts import diagnose_servo_buses as scan
from wr2.actuation.htd45h import CMD_ID_READ, build_packet


class Port:
    def __init__(self, response=b"", pending=0):
        self.response = response
        self.pending_after_write = pending
        self.out_waiting = 0
        self.in_waiting = len(response)
        self.sent = []

    def reset_input_buffer(self):
        pass

    def write(self, data):
        self.sent.append(data)
        self.out_waiting = self.pending_after_write
        return len(data)

    def read(self, size):
        data, self.response = self.response[:size], self.response[size:]
        return data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


@pytest.mark.parametrize(
    "response,pending,expected",
    [
        (build_packet(20, CMD_ID_READ, [20]), 0, "ok"),
        (build_packet(21, CMD_ID_READ, [21]), 0, "invalid_reply"),
        (build_packet(20, CMD_ID_READ), 0, "invalid_reply"),
        (b"", 0, "no_reply"),
        (b"", 6, "tx_stalled"),
    ],
)
def test_id_only_and_bounded_output(response, pending, expected):
    port = Port(response, pending)
    assert scan.identity(port, 20)["status"] == expected
    assert port.sent == [build_packet(20, CMD_ID_READ)]
    with pytest.raises(ValueError):
        scan.identity(port, 254)
    assert len(port.sent) == 1


def test_existing_usb_backlog_skips_identity_write():
    port = Port()
    port.out_waiting = 640
    assert scan.identity(port, 10) == dict(status="tx_pending", pending=640)
    assert port.sent == []


def test_usb_load_is_exactly_240_bursts_of_unicast_id_reads(monkeypatch):
    now = [0.0]

    def sleep(delay):
        now[0] += delay

    monkeypatch.setattr(
        scan, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    )
    port = Port()
    result = scan.usb_load_test(port)
    assert result["status"] == "usb_load_complete"
    assert port.sent == [build_packet(253, CMD_ID_READ)] * 2400
    assert result["bytes_per_burst"] == 60
    assert result["rate_hz"] == 50
    assert now[0] == pytest.approx(4.8)


def test_usb_load_refuses_assigned_id_and_stops_on_stall(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace())
    with pytest.raises(ValueError, match="unassigned"):
        scan.probe({"boards": {}, "motors": {"test": {"id": 253}}}, usb_load=True)
    assert scan.usb_load_test(Port(b"unexpected"))["status"] == "unexpected_input"
    port = Port(pending=640)
    assert scan.usb_load_test(port) == dict(
        status="tx_stalled", pending=640, tick=0, frame=0
    )
    assert len(port.sent) == 1


def test_usb_load_streams_only_explicit_flag(monkeypatch, tmp_path):
    def ssh(cmd, **kwargs):
        assert cmd[-1].endswith(" - --usb-load")
        return SimpleNamespace(returncode=1, stdout=b"")

    monkeypatch.setattr(scan.subprocess, "run", ssh)
    assert scan.remote(tmp_path, usb_load=True) == 1


def test_late_valid_reply(monkeypatch):
    port = Port(build_packet(20, CMD_ID_READ, [20]))
    times = iter([0, 0.001, 0.001, 0.015])
    monkeypatch.setattr(scan, "time", SimpleNamespace(monotonic=lambda: next(times)))
    assert scan.identity(port, 20)["status"] == "late"


def test_busy_port_prevents_any_queries(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "serial",
        SimpleNamespace(
            Serial=lambda *a, **k: pytest.fail(
                "opened a port while a controller was active"
            )
        ),
    )
    monkeypatch.setattr(
        scan.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0)
    )
    port = tmp_path / "ttyACM1"
    port.touch()
    with pytest.raises(SystemExit, match="Busy"):
        scan.probe({"boards": {"right_leg": {"port": str(port)}}})


def test_stalled_right_bus_does_not_block_upper_body(monkeypatch, capsys, tmp_path):
    ports = [
        Port(build_packet(10, 14, [10])),
        Port(pending=6),
        Port(build_packet(1, 14, [1])),
    ]
    opened = iter(ports)
    monkeypatch.setitem(
        sys.modules, "serial", SimpleNamespace(Serial=lambda *a, **k: next(opened))
    )
    boards = {
        "left_leg": dict(port=str(tmp_path / "left"), joints=["left"]),
        "right_leg": dict(port=str(tmp_path / "right"), joints=["right", "knee"]),
        "upper_body": dict(port=str(tmp_path / "upper"), joints=["waist"]),
    }
    motors = dict(left={"id": 10}, right={"id": 20}, knee={"id": 23}, waist={"id": 1})
    assert not scan.probe(dict(boards=boards, motors=motors))
    records = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert [(r["id"], r["status"]) for r in records if "id" in r] == [
        (10, "ok"),
        (20, "tx_stalled"),
        (1, "ok"),
    ]
    assert len(ports[1].sent) == 1


def test_write_timeout_saved_before_slow_port_close(monkeypatch, tmp_path):
    clock = [0.0]
    rows = []

    class SlowPort(Port):
        def write(self, data):
            clock[0] += 0.020
            raise TimeoutError("Write timeout")

        def __exit__(self, *args):
            assert rows[-1]["event"] == "port_closing"
            assert rows[-2]["error"] == "Write timeout"
            clock[0] += 18

    monkeypatch.setattr(scan, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setitem(
        sys.modules, "serial", SimpleNamespace(Serial=lambda *a, **k: SlowPort())
    )
    roles = ["left_leg", "right_leg", "upper_body"]
    boards = {r: dict(port=str(tmp_path / r), joints=[r]) for r in roles}
    motors = {r: dict(id=sid) for r, sid in zip(roles, [10, 20, 1])}
    assert not scan.probe(dict(boards=boards, motors=motors), emit=rows.append)
    assert [(r["id"], r["query_ms"]) for r in rows if "id" in r] == [
        (10, 20),
        (20, 20),
        (1, 20),
    ]
    assert [r["close_ms"] for r in rows if "close_ms" in r] == [18000] * 3


@pytest.fixture
def pi(tmp_path, monkeypatch):
    root = tmp_path / "pi"
    mapping = root / "wr2/descriptions/wr2/motors.yml"
    mapping.parent.mkdir(parents=True)
    mapping.write_text("boards:\n  right_leg: {port: /dev/ttyACM1}\n")

    def command(*args):
        if args[0] == "ps" and "-C" in args:
            return dict(code=1, output="", error="")
        return dict(code=0, output="USB disconnect 1-1.3", error="")

    monkeypatch.setattr(scan, "command", command)
    return root


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_ok_scan_shows_earlier_pi_power_and_usb_faults(tmp_path, capsys):
    report = tmp_path / "scan.jsonl"
    rows = [
        dict(event="pi_power", output="throttled=0x50000"),
        dict(
            event="kernel_usb",
            output=(
                "2026-12-31T02:15:36+00:00 wrdev kernel: usb 1-1.3: USB disconnect, device number 4\n"
                "2026-12-31T02:15:34+00:00 wrdev kernel: hwmon hwmon1: Undervoltage detected!"
            ),
        ),
        dict(event="usb_adapter", socket="1-1.3", device="/dev/ttyACM1"),
        dict(event="mapping", role="right_leg", device="/dev/ttyACM1"),
        dict(event="end", status="ok"),
    ]
    report.write_text("".join(json.dumps(row) + "\n" for row in rows))
    scan.show(report)
    output = capsys.readouterr().out
    assert "Diagnostic status  ok" in output
    assert "WARNING" in output and "0x50000" in output
    assert "Earlier undervoltage since boot" in output
    assert "Earlier throttling since boot" in output
    assert "Active undervoltage" not in output
    assert "02:15:34" in output and "Undervoltage detected" in output
    assert "02:15:36" in output and "USB disconnect" in output and "right_leg" in output


def test_standalone_probe_keeps_raw_flags_on_older_pi(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "wr2.tools.pi_os", SimpleNamespace())
    report = tmp_path / "scan.jsonl"
    report.write_text(json.dumps(dict(event="pi_power", output="throttled=0x50000")))
    scan.show(report)
    assert "0x50000  Use --collect" in capsys.readouterr().out


@pytest.mark.parametrize("flags,warning", [("0x0", False), ("0x10001", True)])
def test_host_only_flags_distinguish_active_from_earlier(
    tmp_path, capsys, flags, warning
):
    report = tmp_path / "scan.jsonl"
    report.write_text(json.dumps(dict(event="pi_power", output=f"throttled={flags}")))
    scan.show(report)
    output = capsys.readouterr().out
    assert ("Active undervoltage" in output) == warning
    assert "Earlier undervoltage" not in output
    assert ("WARNING" in output) == warning


def test_host_only_records_unmapped_adapter_and_raw_serial(pi, monkeypatch):
    tty, links = pi / "tty", pi / "by-id"
    monkeypatch.setattr(scan, "TTY", tty)
    monkeypatch.setattr(scan, "BY_ID", links)
    links.mkdir()
    for dev, socket, serial in [
        ("ttyACM1", "1-1.3", b"5C82109855"),
        ("ttyACM2", "1-1.4", b"5C82\xff\x0007608"),
    ]:
        interface = pi / socket / f"{socket}:1.0"
        interface.mkdir(parents=True)
        (interface.parent / "serial").write_bytes(serial + b"\n")
        (tty / dev).mkdir(parents=True)
        (tty / dev / "device").symlink_to(interface)
    (links / "right").symlink_to("/dev/ttyACM1")
    path, status = scan.capture(pi, host_only=True)
    assert status == 0
    right, left = [r for r in records(path) if r["event"] == "usb_adapter"]
    assert right["by_id"] == ["right"] and right["serial"] == "5C82109855"
    assert left["by_id"] == [] and left["socket"] == "1-1.4"
    assert bytes.fromhex(left["serial_hex"]) == b"5C82\xff\x0007608"


def test_host_only_never_opens_ports_and_sudo_only_for_journal(pi, monkeypatch):
    calls = []

    def command(*args):
        calls.append(args)
        return dict(
            code=1, output="", error="access denied" if "journalctl" in args else ""
        )

    monkeypatch.setattr(scan, "command", command)
    monkeypatch.setattr(
        scan, "probe", lambda *a: pytest.fail("unexpected identity query")
    )
    path, rc = scan.capture(pi, host_only=True, sudo_journal=True)
    assert rc == 0
    assert [c[:2] for c in calls if "sudo" in c] == [("sudo", "journalctl")]
    assert any(r.get("error") == "access denied" for r in records(path))
    assert records(path)[-1]["status"] == "host_only"


def test_busy_pi_saves_tty_wait_and_skips_all_servo_reads(pi, monkeypatch):
    def command(*args):
        if args[0] == "ps":
            out = (
                "43652"
                if "-C" in args
                else "43672 Ssl+ tty_wait_until_sent 08:35 right_leg"
            )
        else:
            out = ""
        return dict(code=0, output=out, error="")

    monkeypatch.setattr(scan, "command", command)
    monkeypatch.setattr(scan, "PROC", pi / "proc")
    root = pi / "proc/43652"
    (root / "task/43672").mkdir(parents=True)
    (root / "task/43672/syscall").write_text("29 0x7 0x5409 0x1 0xdeadbeef")
    (root / "fd").mkdir()
    (root / "fd/7").symlink_to("/dev/ttyACM1")
    monkeypatch.setattr(scan, "probe", lambda *a: pytest.fail("active controller"))
    path, rc = scan.capture(pi)
    rows = records(path)
    assert rc == 1 and rows[-1]["status"] == "skipped"
    thread = next(r for r in rows if r["event"] == "wr2")["threads"][0]
    assert (
        thread["device"] == "/dev/ttyACM1" and thread["wait"] == "tty_wait_until_sent"
    )
    assert "0xdeadbeef" not in path.read_text()


def test_remote_preserves_failed_scan_and_collects_partial_without_a_second_probe(
    pi, tmp_path, monkeypatch
):
    def probe(config, emit):
        emit(dict(role="right_leg", id=20, status="tx_stalled", pending=6))
        return False

    monkeypatch.setattr(scan, "probe", probe)
    path, rc = scan.capture(pi)
    assert rc == 1
    data = path.read_bytes()
    mac = tmp_path / "mac"
    saved = mac / scan.REPORTS / path.name
    real_run = scan.subprocess.run

    def fake_ssh(cmd, **kwargs):
        assert cmd[0] == "ssh" and "leeygang@wrdev.local" in cmd
        if cmd[-1].endswith("--collect"):
            return real_run([sys.executable, "-u", "-", "--collect"], cwd=pi, **kwargs)
        return SimpleNamespace(returncode=1, stdout=data)

    monkeypatch.setattr(scan.subprocess, "run", fake_ssh)
    assert scan.remote(mac) == 1
    assert saved.read_bytes() == data
    assert records(saved)[-2]["status"] == "tx_stalled"
    saved.write_bytes(data.splitlines(keepends=True)[0])
    assert scan.remote(mac, collect=True) == 0
    assert saved.read_bytes() == data
    assert scan.remote(mac, collect=True) == 0
    assert saved.read_bytes() == data
    assert list(path.parent.glob("scan_*.jsonl")) == [path]


def test_disconnected_report_is_still_retrievable(pi, monkeypatch):
    def interrupt(config, emit):
        emit(dict(role="right_leg", device="/dev/ttyACM1"))
        raise KeyboardInterrupt

    monkeypatch.setattr(scan, "probe", interrupt)
    with pytest.raises(KeyboardInterrupt):
        scan.capture(pi)
    path = scan.latest(pi / scan.REPORTS)
    assert records(path)[-1]["role"] == "right_leg"
    assert not any(r.get("event") == "end" for r in records(path))


def test_mac_streams_host_only_script_and_saves_exact_copy(pi, tmp_path, monkeypatch):
    real_run = scan.subprocess.run

    def fake_ssh(cmd, **kwargs):
        assert cmd[-1].endswith("--host-only")
        # Simulate an installation with no Linux utilities. No real host queries.
        return real_run(
            [sys.executable, "-u", "-", "--host-only"],
            cwd=pi,
            env={"PATH": ""},
            **kwargs,
        )

    monkeypatch.setattr(scan.subprocess, "run", fake_ssh)
    mac = tmp_path / "mac"
    assert scan.remote(mac, host_only=True) == 0
    report = scan.latest(pi / scan.REPORTS)
    assert records(report)[-1]["status"] == "host_only"
    assert any(r.get("error") for r in records(report))
    assert (mac / scan.REPORTS / report.name).read_bytes() == report.read_bytes()


def test_transport_rejects_invalid_report_name(tmp_path, monkeypatch):
    monkeypatch.setattr(
        scan.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            stdout=b'{"report":"../bad.jsonl"}\n', returncode=0
        ),
    )
    with pytest.raises(SystemExit, match="Invalid Pi report name"):
        scan.remote(tmp_path, collect=True)


class ReadOnlyPort(Port):
    def __init__(self, torque=0, silent=False):
        super().__init__()
        self.torque = torque
        self.silent = silent

    def write(self, data):
        super().write(data)
        if len(data) == 6:
            sid, cmd = data[2], data[4]
            assert cmd in (28, 32)
            if cmd == 32:
                self.response = build_packet(sid, cmd, [self.torque])
            elif not self.silent:
                self.response = build_packet(sid, cmd, [244, 1])
        self.in_waiting = len(self.response)
        return len(data)


def test_walk_traffic_uses_only_read_packets_and_same_read_volume(monkeypatch):
    now = [0.0]
    pauses = []

    def sleep(delay):
        pauses.append(delay)
        now[0] += delay

    monkeypatch.setattr(
        scan, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    )
    ids = list(range(20, 26))
    for phase in ("reads", "paced", "burst"):
        pauses.clear()
        port = ReadOnlyPort()
        result = scan.traffic_phase(port, ids, phase, ticks=2)
        assert result["status"] == "complete" and result["read_count"] == 12
        assert result["misses"] == 0 and result["rate_hz"] == 50
        assert [p for p in port.sent if len(p) == 6] == [
            build_packet(i, 28) for i in ids
        ] * 2
        wire = b"".join(p for p in port.sent if len(p) == 10)
        assert wire == build_packet(253, CMD_ID_READ) * (0 if phase == "reads" else 20)
        assert sum(d == pytest.approx(100 / 115200) for d in pauses) == (
            12 if phase == "paced" else 0
        )
        assert all(len(p) in (6, 10) for p in port.sent)


def test_traffic_does_not_retry_a_silent_servo_or_issue_moves():
    port = ReadOnlyPort(silent=True)
    result = scan.traffic_phase(port, list(range(20, 26)), "reads", ticks=1)
    assert result["status"] == "no_reply" and result["id"] == 22
    assert port.sent == [build_packet(i, 28) for i in range(20, 23)]
    with pytest.raises(ValueError):
        scan.read_field(port, 20, 1)


def test_walk_traffic_checks_torque_and_requires_unused_id(monkeypatch):
    port = ReadOnlyPort(torque=1)
    monkeypatch.setitem(
        sys.modules, "serial", SimpleNamespace(Serial=lambda *args, **kwargs: port)
    )
    config = dict(
        boards=dict(left_leg=dict(port="/nonexistent/wr2", joints=["j"])),
        motors=dict(j=dict(id=10)),
    )
    rows = []
    assert not scan.traffic_precheck(port, "left_leg", [10], rows.append)
    assert rows[0]["event"] == "traffic_precheck" and rows[0]["value"] == 1
    assert port.sent == [build_packet(10, 32)]
    config["motors"]["j"]["id"] = 253
    with pytest.raises(ValueError, match="unassigned"):
        scan.probe(config, rows.append, walk_traffic=True)
    assert len(port.sent) == 1


def test_traffic_all_buses(monkeypatch):
    ports = [ReadOnlyPort() for _ in range(3)]
    opened = iter(ports)
    monkeypatch.setitem(
        sys.modules,
        "serial",
        SimpleNamespace(Serial=lambda *args, **kwargs: next(opened)),
    )
    phase = scan.traffic_phase
    monkeypatch.setattr(scan, "traffic_phase", lambda *a: phase(*a, ticks=1))
    roles = ("left_leg", "right_leg", "upper_body")
    boards = {
        role: dict(port="/nonexistent/wr2" + role, joints=[role]) for role in roles
    }
    motors = {role: dict(id=sid) for role, sid in zip(roles, [10, 20, 1])}
    rows = []
    assert scan.probe(
        dict(boards=boards, motors=motors), rows.append, walk_traffic=True
    )
    assert [row["torque_off"] for row in rows[:3]] == [[10], [20], [1]]
    assert len(rows[3:]) == 9 and all(row["read_count"] == 6 for row in rows[3:])
    assert all(len(p) == 6 for p in ports[-1].sent)
    assert sum(len(p) == 10 for p in ports[1].sent) == 12


def test_walk_traffic_ssh_argument(monkeypatch, tmp_path):
    def fake_ssh(cmd, **kwargs):
        assert cmd[-1].endswith(" - --walk-traffic")
        return SimpleNamespace(returncode=1, stdout=b"")

    monkeypatch.setattr(scan.subprocess, "run", fake_ssh)
    assert scan.remote(tmp_path, walk_traffic=True) == 1


def test_failed_traffic_probe_keeps_post_test_usb_evidence(pi, monkeypatch):
    def fail(config, emit, *, walk_traffic):
        assert walk_traffic
        emit(dict(event="walk_traffic", role="right_leg", status="tx_stalled"))
        return False

    monkeypatch.setattr(scan, "probe", fail)
    path, rc = scan.capture(pi, walk_traffic=True)
    rows = records(path)
    assert rc == 1 and rows[-1]["status"] == "check_required"
    assert [r["event"] for r in rows if r.get("phase") == "after"] == [
        "pi_power",
        "kernel_usb",
    ]


def test_silent_first_right_id_still_checks_other_joints_and_upper_body(monkeypatch):
    ports = iter([ReadOnlyPort() for _ in range(3)])
    monkeypatch.setitem(
        sys.modules, "serial", SimpleNamespace(Serial=lambda *a, **kw: next(ports))
    )
    checked = []

    def read(port, sid, cmd, window):
        checked.append((sid, cmd))
        assert window == 0.050
        return dict(status="no_reply") if sid == 20 else dict(status="ok", value=0)

    monkeypatch.setattr(scan, "read_field", read)
    config = dict(
        boards={
            r: dict(port="/nonexistent/" + r, joints=ids)
            for r, ids in [
                ("left_leg", [10]),
                ("right_leg", [20, 21]),
                ("upper_body", [1]),
            ]
        },
        motors={i: dict(id=i) for i in [1, 10, 20, 21]},
    )
    rows = []
    assert not scan.probe(config, rows.append, walk_traffic=True)
    assert checked == [(10, 32), (20, 32), (20, 14), (21, 32), (1, 32)]
    assert [
        row["unconfirmed"] for row in rows if row["event"] == "traffic_coverage"
    ] == [[], [20], []]
    assert rows[-1]["event"] == "skip" and not any(
        row["event"] == "walk_traffic" for row in rows
    )


@pytest.mark.parametrize(
    "retry,ready",
    [
        (dict(status="ok", value=0), True),
        (dict(status="late", value=0), False),
        (dict(status="ok", value=1), False),
        (dict(status="no_reply"), False),
    ],
)
def test_missed_torque_requires_fresh_off_even_when_identity_replies(
    monkeypatch, retry, ready
):
    calls = []
    replies = iter([dict(status="no_reply"), dict(status="ok"), retry])

    def read(port, sid, cmd, window):
        calls.append(cmd)
        return next(replies)

    monkeypatch.setattr(scan, "read_field", read)
    rows = []
    assert scan.traffic_precheck(None, "right_leg", [20], rows.append) is ready
    assert calls == [32, 14, 32]
    assert rows[0]["torque_retry"] == retry


def test_blocked_output_skips_rest_of_port():
    port = Port(pending=640)
    rows = []
    assert not scan.traffic_precheck(port, "right_leg", [20, 21], rows.append)
    assert port.sent == [build_packet(20, 32)]
    assert rows[-1]["unconfirmed"] == [20, 21]


@pytest.mark.parametrize("enabled", [False, True])
def test_torque_only_never_starts_traffic(monkeypatch, enabled):
    roles = ("left_leg", "right_leg", "upper_body")
    groups = [list(range(10, 16)), list(range(20, 26)), [1, 30, 31, 32, 40, 41, 42]]
    ports = [ReadOnlyPort(), ReadOnlyPort(torque=int(enabled)), ReadOnlyPort()]
    opened = iter(ports)
    monkeypatch.setitem(
        sys.modules, "serial", SimpleNamespace(Serial=lambda *a, **kw: next(opened))
    )
    monkeypatch.setattr(
        scan, "traffic_phase", lambda *a: pytest.fail("unexpected traffic")
    )
    config = dict(
        boards={
            r: dict(joints=ids, port="/missing/" + r) for r, ids in zip(roles, groups)
        },
        motors={sid: dict(id=sid) for ids in groups for sid in ids},
    )
    rows = []
    assert scan.probe(config, rows.append, torque_only=True) is not enabled
    right = next(
        row
        for row in rows
        if row["event"] == "traffic_coverage" and row["role"] == "right_leg"
    )
    assert right["torque_on"] == (groups[1] if enabled else [])
    assert right["unknown"] == []
    for port, ids in zip(ports, groups):
        assert port.sent == [build_packet(i, 32) for i in ids]


def test_torque_only_streams_dedicated_mode(monkeypatch, tmp_path):
    def fake(cmd, **kwargs):
        assert cmd[-1].endswith(" - --torque-only")
        return SimpleNamespace(returncode=1, stdout=b"")

    monkeypatch.setattr(scan.subprocess, "run", fake)
    assert scan.remote(tmp_path, torque_only=True) == 1
