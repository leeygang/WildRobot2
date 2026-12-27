"""Probe the suspended-standing feedback guard through real HTD frames, without hardware."""

from collections import deque

import pytest

from wr2.actuation.htd45h import (
    CMD_LOAD_OR_UNLOAD_READ,
    CMD_POS_READ,
    CMD_TEMP_READ,
    CMD_VIN_READ,
    Htd45hBus,
    build_packet,
    parse_packets,
)
from wr2.actuation.servo_worker import ServoCalibration, ServoWorker
from wr2.tools.stand_feedback import StandEncoderCheck


def test_standing_warnings_reach_terminal(capsys):
    from wr2.tools.stand_feedback import warning_stream

    with warning_stream() as warn:
        warn("left_hip_pitch encoder age 103.39 ms")
    assert "WARNING left_hip_pitch encoder age 103.39 ms" in capsys.readouterr().out


def test_walk_output_preserves_stage_and_warning_order(capsys):
    from wr2.tools.stand_feedback import terminal_stream

    lines = ["[walk] START", "WARNING low voltage", "[walk] FAILED", "[release] START"]
    with terminal_stream() as send:
        for line in lines:
            send(line)
    assert capsys.readouterr().out.splitlines() == lines


def test_terminal_warnings_are_yellow_only_on_color_terminals(capsys, monkeypatch):
    import sys
    from wr2.tools.stand_feedback import print_warning, terminal_stream

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("NO_COLOR", raising=False)
    with terminal_stream() as send:
        send("WARNING check power")
        send("[hold_stand] DONE")
    assert (
        capsys.readouterr().out
        == "\033[33mWARNING check power\033[0m\n[hold_stand] DONE\n"
    )
    monkeypatch.setenv("NO_COLOR", "1")
    print_warning("check power")
    assert capsys.readouterr().out == "WARNING check power\n"


class Wire:
    def __init__(self, values):
        self.values = deque(values)
        self.now = 1.0
        self.calls = []
        self.latency = 0.002

    def reset_input_buffer(self):
        pass

    def write(self, data):
        self.calls.append(parse_packets(data)[0].command)
        return len(data)

    def read_available(self, **kwargs):
        cmd = self.calls[-1]
        self.now += self.latency
        if cmd == CMD_POS_READ:
            value = self.values.popleft()
            return (
                b""
                if value is None
                else build_packet(15, cmd, [value & 255, value >> 8])
            )
        return build_packet(
            15,
            cmd,
            {
                CMD_LOAD_OR_UNLOAD_READ: [0],
                CMD_TEMP_READ: [28],
                CMD_VIN_READ: [224, 46],
            }[cmd],
        )

    def close(self):
        pass


def setup_guard(monkeypatch, values, protected=False):
    wire = Wire(values)
    monkeypatch.setattr("time.monotonic", lambda: wire.now)
    worker = ServoWorker(
        "left_leg",
        Htd45hBus(wire),
        [ServoCalibration("left_ankle_roll", 15, -1, 496)],
        command_timeout_s=0.1,
        health_interval_s=1,
        move_time_ms=20,
    )
    worker.armed = True
    worker.last_submit_s = wire.now
    worker.last_sent = {15: 496}
    worker.health[0] = [30, 11.952, 1]
    worker.health_time[0] = wire.now
    events = []
    worker.position_check = StandEncoderCheck(
        {"left_ankle_roll": (0, 1000)},
        {"left_ankle_roll"} if protected else set(),
        events,
        0.02,
    )
    return worker, wire, events


@pytest.mark.parametrize("replies", [[494, 495], [None, 493, 494]])
def test_478_spike_only_publishes_confirmed_feedback(monkeypatch, replies):
    worker, wire, events = setup_guard(monkeypatch, [493, 494, 494, 478, *replies])
    # Stop only after the owner records the fourth accepted reading.
    original = worker.record_position
    published = []

    def record(index, position, stamp, **kwargs):
        original(index, position, stamp, **kwargs)
        published.append(position)
        if len(published) == 4:
            worker.stop()

    worker.record_position = record
    worker.run()
    assert worker.error is None and not worker.shutdown_errors
    assert published == [493, 494, 494, replies[-1]]
    assert len(events) == 1 and events[0]["decision"] == "confirmed_in_range"
    event = events[0]
    assert [v["units"] for v in event["previous"]] == [493, 494, 494]
    assert (
        event["suspect"]["frame_hex"] == build_packet(15, CMD_POS_READ, [222, 1]).hex()
    )
    assert [v["units"] for v in event["rereads"]] == replies
    assert worker.position_time[0] == event["rereads"][-1]["time_s"]
    assert worker.write_commands == 0


@pytest.mark.parametrize(
    "values,reads",
    [
        ([493, 494, 494, 478, 478], 1),  # confirmed excursion
        ([493, 494, 494, 478, 494, 488], 2),
        ([493, 494, 494, 478, None, None, None], 3),
        ([493, 494, 494, 460], 0),  # gross error
        ([495, 490, 485, 478], 0),  # accumulating lag
        ([493, 478], 0),  # insufficient history
        ([493, 494, 494, 478, 495, 494, 478, 478], 1),  # recurring anomaly
    ],
)
def test_uncertain_reading_isolates_only_this_joint_until_recovery(
    monkeypatch, values, reads
):
    worker, wire, events = setup_guard(monkeypatch, values)
    original = worker.record_position

    def record(index, position, stamp, **kwargs):
        original(index, position, stamp, **kwargs)
        if not wire.values:
            worker.stop()

    worker.record_position = record
    worker.run()
    assert not worker.error and not worker.shutdown_errors
    assert (
        events[-1]["decision"] == "hold_joint" and len(events[-1]["rereads"]) == reads
    )
    assert worker.write_commands == 0 and worker.position[0] != 478
    assert CMD_LOAD_OR_UNLOAD_READ in wire.calls
    assert worker.snapshot()["isolated_ids"] == (15,)
    assert worker.snapshot()["silent_ids"] == ()
    assert worker.snapshot()["last_position_reply_s"] > worker.position_time[0]
    assert worker.position_check(worker, 0, 485, wire.now)[0] is None
    recovered, stamp = worker.position_check(worker, 0, 495, wire.now)
    worker.record_position(0, recovered, stamp)
    assert recovered == 495
    assert worker.snapshot()["isolated_ids"] == ()


@pytest.mark.parametrize("reason", ["protected", "late", "changed", "stop", "limits"])
def test_ineligible_rechecks(monkeypatch, reason):
    worker, wire, events = setup_guard(
        monkeypatch, [493, 494, 494, 478, 494, 494], protected=reason == "protected"
    )
    guard = worker.position_check
    for _ in range(3):
        guard(worker, 0, worker.bus.read_position(15), wire.now)
    if reason == "changed":
        worker.last_sent[15] = 497
    if reason == "limits":
        guard.limits["left_ankle_roll"] = (490, 520)
    value = worker.bus.read_position(15)
    if reason == "late":
        wire.latency = 0.021
    if reason == "stop":
        worker.stop()
    if reason == "limits":
        with pytest.raises(RuntimeError, match="unsafe"):
            guard(worker, 0, value, wire.now)
        assert events[0]["decision"] == "stop"
    else:
        assert guard(worker, 0, value, wire.now)[0] is None
        assert events[0]["decision"] == "hold_joint"
