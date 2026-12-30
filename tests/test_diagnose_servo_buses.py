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
        self.out_waiting = pending
        self.in_waiting = len(response)
        self.sent = []

    def reset_input_buffer(self):
        pass

    def write(self, data):
        self.sent.append(data)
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
