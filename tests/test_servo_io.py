"""Retry budgets and uncertain writes on the WR2 HTD bus."""

from unittest.mock import Mock

import pytest

from wr2.actuation.servo_io import ServoIO


@pytest.mark.parametrize(
    "method, value",
    [
        ("read_id", 0),
        ("read_position", 0),
        ("read_loaded", False),
        ("read_voltage_v", 12.2),
        ("read_temperature_c", 0),
        ("read_motor_mode", (0, 0)),
        ("read_move_time", (500, 20)),
        ("read_angle_limits", (0, 1000)),
        ("read_voltage_limits_v", (9.6, 12.6)),
        ("read_temperature_limit_c", 80),
    ],
)
def test_all_reads_have_one_shared_retry_budget(method, value):
    raw = Mock()
    op = getattr(raw, method)
    op.side_effect = [None, TimeoutError(), None, value]
    bus = ServoIO.wrap(ServoIO.wrap(raw))
    assert getattr(bus, method)(0) == value
    assert op.call_count == 4 and bus.read_retries == 3


def test_exhaustion_preserves_missing_and_transport_errors():
    raw = Mock()
    bus = ServoIO(raw)
    raw.read_position.return_value = None
    assert bus.read_position(42) is None
    assert raw.read_position.call_count == 4
    raw.read_loaded.side_effect = OSError("lost")
    with pytest.raises(OSError, match="lost"):
        bus.read_loaded(42)
    assert raw.read_loaded.call_count == 4


def test_success_and_invalid_inputs_never_retry():
    raw = Mock()
    bus = ServoIO(raw)
    raw.read_position.return_value = -1
    assert bus.read_position(42) == -1
    raw.read_position.assert_called_once()
    bus.move(42, 503, 20)
    raw.move.assert_called_once()
    raw.read_move_time.assert_not_called()
    raw.move.side_effect = ValueError("bad target")
    with pytest.raises(ValueError, match="bad target"):
        bus.move(42, 1001, 20)
    assert raw.move.call_count == 2


@pytest.mark.parametrize(
    "method, args",
    [
        ("move", (42, 503, 20)),
        ("move_stop", (42,)),
        ("set_loaded", (42, True)),
        ("set_loaded", (42, False)),
    ],
)
def test_writes_recover_on_third_retry(method, args):
    raw = Mock()
    op = getattr(raw, method)
    op.side_effect = [OSError("lost")] * 3 + [None]
    raw.read_move_time.return_value = (499, 20)
    raw.read_loaded.side_effect = [not args[-1]] * 3 + [args[-1]]
    bus = ServoIO(raw)
    getattr(bus, method)(*args)
    assert op.call_count == 4 and bus.write_retries == 3
    assert all(c.args == args for c in op.call_args_list)


def test_accepted_move_or_torque_write_is_never_replayed():
    raw = Mock()
    bus = ServoIO(raw)
    raw.move.side_effect = TimeoutError("lost after transmit")
    raw.read_move_time.return_value = (503, 20)
    bus.move(42, 503, 20)
    raw.move.assert_called_once()
    raw.set_loaded.side_effect = OSError("lost")
    raw.read_loaded.return_value = True
    bus.set_loaded(42, True)
    raw.set_loaded.assert_called_once()


def test_failed_writes_propagate_and_no_replay_after_cancellation():
    raw = Mock()
    raw.move.side_effect = TimeoutError("lost")
    raw.read_move_time.return_value = (480, 20)
    bus = ServoIO(raw)
    with pytest.raises(TimeoutError, match="lost"):
        bus.move(42, 503, 20)
    assert raw.move.call_count == 4
    bus.retry_allowed = lambda: False
    with pytest.raises(TimeoutError):
        bus.move(42, 503, 20)
    assert raw.move.call_count == 5


def test_id_change_reconciles_both_addresses_before_retry():
    raw = Mock()
    raw.write_id.side_effect = [OSError("lost"), OSError("ambiguous")]
    raw.read_id.side_effect = (
        lambda sid: sid if sid == (7 if raw.write_id.call_count == 1 else 20) else None
    )
    bus = ServoIO(raw)
    bus.write_id(7, 20, sleep_fn=lambda _: None)
    assert raw.write_id.call_count == 2
    raw.write_id.side_effect = OSError("ambiguous")
    raw.read_id.side_effect = lambda sid: None
    with pytest.raises(OSError):
        bus.write_id(7, 20, sleep_fn=lambda _: None)
    assert raw.write_id.call_count == 3


def test_short_frame_and_missing_replies_do_not_multiply_attempts():
    from wr2.actuation.htd45h import Htd45hBus

    link = Mock()
    link.write.side_effect = [0, 1, 2, 10]
    bus = Htd45hBus(link)
    bus.move(42, 503, 20)
    assert link.write.call_count == 4
    link.read_available.assert_not_called()
    link.write.side_effect = None
    link.write.return_value = None
    link.read_available.return_value = b""
    assert bus.read_position(42) is None
    assert link.read_available.call_count == 4 and link.write.call_count == 8


def test_missing_move_readback_is_not_an_instruction_to_repeat_motion():
    raw = Mock()
    raw.move.side_effect = TimeoutError("uncertain")
    raw.read_move_time.return_value = None
    with pytest.raises(TimeoutError, match="uncertain"):
        ServoIO(raw).move(42, 503, 500)
    assert raw.move.call_count == 1 and raw.read_move_time.call_count == 4


def test_echo_and_invalid_torque_replies_do_not_confirm_torque():
    from wr2.actuation.htd45h import CMD_LOAD_OR_UNLOAD_READ, Htd45hBus, build_packet

    link = Mock()
    link.write.return_value = None
    link.read_available.side_effect = [
        build_packet(42, CMD_LOAD_OR_UNLOAD_READ, data)
        for data in ([], [1, 0], [2], [0])
    ]
    bus = Htd45hBus(link)
    assert bus.read_loaded(servo_id=42) is False
    assert bus.read_retries == 3


def test_confirmed_torque_mismatch_retries_only_requested_state():
    raw = Mock()
    raw.read_loaded.return_value = True
    bus = ServoIO(raw)
    with pytest.raises(RuntimeError, match="torque unload"):
        bus.set_loaded(42, False)
    assert raw.set_loaded.call_count == raw.read_loaded.call_count == 4
    assert bus.read_retries == 0 and bus.write_retries == 3
    assert all(c.args == (42, False) for c in raw.set_loaded.call_args_list)


def test_missing_torque_confirmation_does_not_repeat_torque_write():
    raw = Mock()
    raw.read_loaded.return_value = None
    with pytest.raises(RuntimeError, match="torque enable"):
        ServoIO(raw).set_loaded(42, True)
    assert raw.set_loaded.call_count == 1 and raw.read_loaded.call_count == 4


@pytest.mark.parametrize("final", [False, True, None])
def test_release_all_prioritizes_peers_and_retries_only_unconfirmed_servos(final):
    raw = Mock()
    raw.read_loaded.side_effect = [
        False,
        None,
        False,
        TimeoutError("missing"),
        True,
        final,
    ]
    bus = ServoIO(raw)
    checks = bus.release_all([10, 11, 12], retry_delay_s=0)
    assert [call.args for call in raw.mock_calls[:3]] == [
        (10, False),
        (11, False),
        (12, False),
    ]
    assert [call.args for call in raw.set_loaded.call_args_list] == [
        (10, False),
        (11, False),
        (12, False),
        (11, False),
        (11, False),
        (11, False),
    ]
    assert checks[10] == checks[12] == [{"loaded": False}]
    assert checks[11][1]["read_error"] == "missing"
    assert checks[11][-1]["loaded"] is final
    assert bus.read_retries == bus.write_retries == 3


def test_no_retry_for_safety_signal():
    from wr2.actuation.servo_io import SafetyTimeout

    raw = Mock()
    raw.read_position.side_effect = SafetyTimeout("hold expired")
    with pytest.raises(SafetyTimeout):
        ServoIO(raw).read_position(
            42, on_timeout=lambda *_: pytest.fail("safety deadline")
        )
    raw.read_position.assert_called_once()


def test_serial_query_timeout_is_a_miss_only_for_monitored_feedback():
    serial = pytest.importorskip("serial")
    from wr2.actuation.htd45h import Htd45hBus, SerialTransport, SerialTransportConfig

    transport = SerialTransport(SerialTransportConfig("dummy"))
    transport._serial = Mock(is_open=True)
    bus = Htd45hBus(transport)
    bus.retry_allowed = lambda: False  # A target is waiting.
    warn = Mock()
    transport._serial.write.side_effect = serial.SerialTimeoutException("Write timeout")
    assert bus.read_position(22, on_timeout=warn) is None
    warn.assert_called_once_with(22, 1)
    assert bus.last_read_misses == 1
    with pytest.raises(TimeoutError, match="Write timeout"):
        bus.read_loaded(22)
    with pytest.raises(TimeoutError, match="Write timeout"):
        bus.move(22, 515, 20)
    transport._serial.write.side_effect = serial.SerialException("disconnected")
    with pytest.raises(serial.SerialException, match="disconnected"):
        bus.read_position(22, on_timeout=warn)
    assert warn.call_count == 1


def test_runtime_checks_deadline_before_replaying_write(monkeypatch):
    import time
    from wr2.actuation.servo_worker import ServoCalibration, ServoWorker

    raw = Mock()
    worker = ServoWorker(
        "upper_body",
        raw,
        [ServoCalibration("right_elbow_pitch", 42, -1, 503)],
        command_timeout_s=0.1,
        move_time_ms=20,
        health_interval_s=1,
    )
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    worker.armed = True
    worker.submit([503])

    def move(*args):
        now[0] += 0.021
        raise OSError("write timeout")

    raw.move.side_effect = move
    raw.read_loaded.return_value = False
    worker.run()
    assert worker.error == "write timeout"
    raw.move.assert_called_once()
    raw.set_loaded.assert_called_once_with(42, False)
    assert not worker.last_sent and worker.write_commands == 0


def test_runtime_retries_same_target_and_confirms_release_on_stop(monkeypatch):
    from wr2.actuation.servo_worker import ServoCalibration, ServoWorker

    monkeypatch.setattr("time.monotonic", lambda: 10.0)
    raw = Mock()
    worker = ServoWorker(
        "upper_body",
        raw,
        [ServoCalibration("right_elbow_pitch", 42, -1, 503)],
        command_timeout_s=0.1,
        move_time_ms=20,
        health_interval_s=1,
    )
    worker.armed = True
    worker.submit([503])
    raw.move.side_effect = [TimeoutError()] * 3 + [None]
    raw.read_move_time.return_value = (499, 20)
    raw.read_position.side_effect = lambda sid: worker.stop()
    raw.set_loaded.side_effect = [OSError()] * 3 + [None]
    raw.read_loaded.side_effect = [True, True, True, False]
    worker.run()
    assert worker.error is None and worker.shutdown_errors == []
    assert raw.move.call_count == raw.set_loaded.call_count == 4
    assert worker.bus.write_retries == 6
    assert worker.write_commands == 1 and worker.last_sent == {42: 503}


def test_alignment_retries_move_and_position_using_same_bus():
    from wr2.tools import servo_setup

    raw = Mock()
    raw.read_loaded.return_value = True
    raw.read_voltage_v.return_value = 12.0
    raw.read_temperature_c.return_value = 29
    raw.read_move_time.return_value = (499, 500)
    raw.move.side_effect = [TimeoutError()] * 3 + [None]
    raw.read_position.side_effect = [None] * 3 + [503, 503, 503]
    servo_setup.apply_position_move(raw, 42, 503, 499, 500, lambda _: None)
    assert raw.move.call_count == 4 and raw.read_position.call_count == 6
