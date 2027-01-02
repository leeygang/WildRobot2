"""Offline tests for the Mac's Rust walking report."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wr2.actuation.servo_worker import ServoCalibration
from wr2.tools import assess_rust_walk as walk


@pytest.mark.parametrize(
    "reason,worker,imu,kind",
    [
        ("right_leg command watchdog expired", None, None, "command_watchdog"),
        ("sustained encoder loss on right_leg ID 24", None, None, "communication_loss"),
        (
            "worker fault: left_leg: persistent write failure on ID 10",
            None,
            None,
            "communication_loss",
        ),
        ("overtemperature ID 23", None, None, "overtemperature"),
        ("unexpected torque on ID 24", None, None, "torque_loss"),
        ("unsafe servo delta for left_hip_pitch", None, None, "unsafe_movement"),
        (
            "target or slew outside limits on right_hip_roll",
            None,
            None,
            "unsafe_movement",
        ),
        ("session interrupted", "right_leg: serial port closed", None, "bus_worker"),
        ("servo workers stopped", None, "ICM data-ready stream stalled", "imu_worker"),
        (
            "session interrupted",
            "right_leg: command watchdog expired",
            None,
            "command_watchdog",
        ),
    ],
)
def test_powered_warning_retains_motion_end_and_worker_cause(reason, worker, imu, kind):
    events = [{"event": "start"}, {"event": "fault", "time_s": 12.3, "reason": reason}]
    capture = dict(
        error=reason, arm_requested=True, bus={"worker_fault": worker}, imu_fault=imu
    )
    result = walk.faults(events, capture, True)
    assert result["motion_inhibited"] and result["stop_time_s"] == 12.3
    assert result["errors"] == []
    (warning,) = result["walk_warnings"]
    assert warning["kind"] == kind and warning["reason"] == reason
    assert warning["bus_fault"] == worker and warning["imu_fault"] == imu
    assert not walk.progress(events, [{"state": stage} for stage in walk.STAGES])[
        "complete"
    ]


def test_cancel_and_tilt_are_not_classified_as_worker_warnings():
    for reason, worker in [
        ("session interrupted", None),
        ("torso tilt exceeded", "right_leg: stopped"),
    ]:
        events = [{"event": "fault", "reason": reason}]
        capture = dict(error=reason, arm_requested=True, bus={"worker_fault": worker})
        result = walk.faults(events, capture, True)
        assert result["errors"] == [reason] and not result["walk_warnings"]


def test_stop_before_release_is_reported_once():
    reason = "stale encoder on ID 24"
    shutdown = "TORQUE RELEASE UNVERIFIED on IDs [20, 21, 22, 23, 24, 25]"
    events = [
        {"event": "fault", "reason": reason, "time_s": 91.826318939},
        {"event": "shutdown_fault", "reason": shutdown},
    ]
    capture = dict(
        arm_requested=True,
        error=f"trial error Some({reason}), shutdown error {shutdown}",
    )
    result = walk.faults(events, capture, False)
    assert result["errors"] == [reason]
    assert result["shutdown_errors"] == []
    assert result["shutdown_warnings"] == [shutdown]
    assert result["stop_time_s"] == events[0]["time_s"]


def test_shutdown_failure_is_not_a_motion_stop():
    shutdown = "TORQUE RELEASE UNVERIFIED on IDs [20]"
    result = walk.faults(
        [{"event": "shutdown_fault", "reason": shutdown}],
        dict(arm_requested=True, error=shutdown),
        False,
    )
    assert result["errors"] == []
    assert result["stop_time_s"] is None
    assert result["shutdown_errors"] == []
    assert result["shutdown_warnings"] == [shutdown]


def test_missing_release_does_not_hide_an_independent_worker_failure():
    result = walk.faults(
        [{"event": "shutdown_fault", "reason": "ICM data-ready stream stalled"}],
        dict(arm_requested=True, error="ICM data-ready stream stalled"),
        False,
    )
    assert result["shutdown_errors"] == ["ICM data-ready stream stalled"]
    assert len(result["shutdown_warnings"]) == 1


def test_three_unconfirmed_buses_preserve_primary_stop_and_release_warning():
    reason = "worker fault: left_leg transfer"
    shutdown = ", ".join(
        f"TORQUE RELEASE UNVERIFIED on IDs {ids}"
        for ids in ([10, 11], [20, 21], [1, 42])
    )
    result = walk.faults(
        [
            {"event": "fault", "reason": reason},
            {"event": "shutdown_fault", "reason": shutdown},
        ],
        dict(arm_requested=True, error=reason),
        False,
    )
    assert result["motion_stop_reason"] == reason and result["motion_inhibited"]
    assert result["shutdown_warnings"] == [shutdown]
    assert not result["shutdown_errors"]


def test_no_arming_is_not_a_release_failure():
    result = walk.faults(
        [], dict(arm_requested=False, error="cancelled before arming"), False
    )
    assert result["errors"] == ["cancelled before arming"]
    assert result["shutdown_errors"] == []
    assert result["shutdown_warnings"] == []


def test_rejected_initial_hold_was_never_armed():
    reason = "initial correction exceeds five units on right_knee_pitch"
    events = [
        dict(event="start"),
        dict(event="walk_warning", kind="release_pending"),
        dict(event="fault", reason=reason),
        dict(event="disabled"),
    ]
    bus = dict(initial_units=None, boards=[[], [], []])
    capture = dict(arm_requested=True, error=reason, bus=bus)
    result = walk.faults(events, capture, False)
    assert result["errors"] == [reason]
    assert result["arm_requested"] is False
    assert result["motion_stop_reason"] is None
    assert not result["shutdown_warnings"] and not result["walk_warnings"]
    # No completed ticks alone cannot rule out partial torque enable.
    bus["initial_units"] = [500] * 19
    assert walk.faults(events, capture, False)["shutdown_warnings"]
    del bus["initial_units"]
    assert walk.faults(events, capture, False)["shutdown_warnings"]


def test_startup_report_keeps_scan_and_cleanup_evidence():
    capture = dict(
        arm_requested=False,
        error="Diagnostic USB port cleanup still blocked after 1 s",
        bus={"worker_fault": "left_leg: no frame bytes accepted"},
        startup_findings=["left_leg ID 10: USB output still pending"],
    )
    result = walk.faults([], capture, False)
    assert result["arm_requested"] is False
    assert result["startup_findings"] == capture["startup_findings"]
    assert result["startup_worker_fault"] == capture["bus"]["worker_fault"]
    assert result["errors"] == [capture["error"]]
    assert result["motion_stop_reason"] is None
    assert not result["shutdown_warnings"]


def test_stopped_walk_reports_progress_and_fault_voltage():
    events = [
        {"event": "start"},
        {"event": "fault", "reason": "voltage out of range on ID 23: 8736 mV"},
        {"event": "disabled"},
    ]
    ticks = [{"state": stage} for stage in walk.STAGES[:606]]
    details = walk.progress(events, ticks)
    assert details == dict(
        complete=False,
        planned_ticks=965,
        walk_ticks=6,
        planned_walk_ticks=240,
        return_ticks=0,
        hold_ticks=0,
    )
    assert walk.minimum_voltage(events, [[43, 10.721, 1]]) == pytest.approx(8.736)


def test_voltage_warning_preserves_completed_sequence_and_minimum():
    events = [
        {"event": "start"},
        {"event": "voltage_warning", "millivolts": 8736},
        {"event": "complete"},
        {"event": "disabled"},
    ]
    ticks = [{"state": stage} for stage in walk.STAGES]
    assert walk.progress(events, ticks)["complete"]
    assert walk.minimum_voltage(events, [[32, 11.9, 1]]) == pytest.approx(8.736)
    events.pop(2)
    assert not walk.progress(events, ticks)["complete"]


def test_walk_warnings_allow_completion_but_never_mask_a_stop():
    events = [
        {"event": "start"},
        {"event": "walk_warning", "kind": "feedback"},
        {"event": "walk_warning", "kind": "control_period"},
        {"event": "walk_warning", "kind": "target_limited"},
        {"event": "complete"},
        {"event": "disabled"},
    ]
    ticks = [{"state": stage} for stage in walk.STAGES]
    assert walk.progress(events, ticks)["complete"]
    assert not walk.faults(events, {"error": None}, True)["errors"]
    events.insert(4, {"event": "fault", "reason": "command watchdog expired"})
    assert not walk.progress(events, ticks)["complete"]
    assert walk.faults(events, {"error": None}, True)["errors"] == [
        "command watchdog expired"
    ]


def test_recovered_encoder_query_delay_is_a_warning_only():
    delay = dict(
        event="walk_warning",
        kind="tx_delay",
        bus="left_leg",
        id=10,
        command=28,
        pending=640,
        elapsed_ms=20.07,
    )
    events = [{"event": "start"}, delay, {"event": "complete"}, {"event": "disabled"}]
    report = walk.faults(events, dict(arm_requested=True, error=None), True)
    assert report["walk_warnings"] == [delay]
    assert not report["errors"] and not report["motion_inhibited"]
    assert walk.progress(events, [{"state": stage} for stage in walk.STAGES])[
        "complete"
    ]


def test_unavailable_voltage_is_not_zero_or_a_failure():
    missing = [{"event": "voltage_warning", "millivolts": None}]
    assert walk.minimum_voltage(missing, [[31, None, 1]]) is None
    assert walk.minimum_voltage(missing, [[31, None, 1], [32, 11.4, 1]]) == 11.4


def test_failed_review_saves_automatically_without_notes(tmp_path, monkeypatch):
    result = dict(
        passed=False,
        execution_passed=False,
        release_verified=True,
        errors=["interrupted"],
    )
    monkeypatch.setattr(sys, "argv", ["assess_rust_walk", str(tmp_path), "--review"])
    monkeypatch.setattr(walk, "assess", lambda path: result)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("unexpected prompt"))
    assert walk.main() == 1
    assert walk.load(tmp_path / "summary.json") == result
    review = walk.load(tmp_path / "walk_review.json")
    assert review["verdict"] == "failed"
    assert "operator_notes" not in review


def test_stationary_diagnostics_have_no_motion_review(tmp_path, monkeypatch):
    result = dict(passed=True, ticks=1500, shutdown_complete=True)
    monkeypatch.setattr(sys, "argv", ["assess_rust_walk", str(tmp_path), "--read-only"])
    monkeypatch.setattr(walk, "assess_reads", lambda path: result)
    monkeypatch.setattr(walk, "assess", lambda path: pytest.fail("unexpected walk"))
    assert walk.main() == 0
    assert walk.load(tmp_path / "summary.json") == result
    assert not (tmp_path / "walk_review.json").exists()


def test_read_only_rejects_mixed_trial_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["assess_rust_walk", str(tmp_path), "--read-only", "--review"])
    with pytest.raises(SystemExit) as exc:
        walk.main()
    assert exc.value.code == 2


def test_pitch_sign_and_alignment_through_return():
    ticks = []
    for i, pitch in enumerate((8.86, -3, 4, 8)):
        a = np.deg2rad(pitch / 2)
        index = [599, 600, 620, 840][i]
        ticks.append(
            dict(
                index=index,
                state=walk.STAGES[index],
                time_s=index * 0.02,
                torso_quat_wxyz=[np.cos(a), 0, np.sin(a), 0],
                gyro_rad_s=[0, 0, 0],
                inference_s=0.002,
                hardware=dict(imu_age_s=[0.001, 0.001]),
            )
        )
    sim = np.arange(365).reshape(-1, 1)
    rows = walk.timeline(ticks, sim)
    assert [r["sim_pitch_deg"] for r in rows] == [None, 0, 20, 240]
    assert rows[1]["from_walk_s"] == 0
    angles = walk.orientation(rows)
    assert angles["standing"]["mean_pitch_deg"] == pytest.approx(8.86)
    assert angles["first_400ms"]["min_pitch_deg"] == pytest.approx(-3)
    assert angles["walking"]["mean_real_minus_sim_deg"] == pytest.approx(-16)


def trace():
    motors = [ServoCalibration(n, i, -1, 500) for i, n in enumerate(walk.ROLES)]
    build = SimpleNamespace(
        boards={m.name: [m] for m in motors},
        config={"timing": {"command_timeout_s": 0.1}},
    )
    c = SimpleNamespace(
        actuator_names=walk.ROLES, command_resolution_rad=np.deg2rad(0.24)
    )
    boards = [[], [], []]
    ticks = []
    for i, stamp in enumerate((0.998, 1.001, 1.001, 1.025, 1.025)):
        start = 1 + i * 0.02
        target = 510 if i >= 1 else 500
        buses = {}
        for b, m in enumerate(motors):
            changed = i in (0, 1)
            writes = [None] * 19
            if changed:
                writes[b] = start + 0.004
            boards[b].append(
                (
                    dict(
                        sequence=i,
                        writes=int(changed),
                        submit_s=start + 0.001,
                        start_s=start + 0.002,
                        finish_s=start + 0.005,
                    ),
                    writes,
                )
            )
            buses[m.name] = dict(position_time_s=[stamp], position_units=[500])
        ticks.append(
            dict(
                index=i,
                sequence=i,
                state="walk",
                time_s=start,
                target_units=[target] * 19,
                hardware=dict(buses=buses),
            )
        )
    return ticks, boards, build, c


def test_align_to_completed_writes_and_deduplicate_replies():
    result, samples = walk.deliveries(*trace())
    # Samples from before the first write have no causal target. Drop duplicates.
    assert len(samples) == 3
    assert samples[0]["measured_units"] == 500
    assert samples[0]["error_deg"] == pytest.approx(2.4)
    assert result["left_leg"]["walk_batches_with_writes"] == 2
    assert result["left_leg"]["tick_to_last_write_ms"]["max"] == pytest.approx(5.0)


def test_direct_walk_needs_no_preflight_file_and_old_recordings_still_load(tmp_path):
    _, _, build, c = trace()
    assert walk.recorded_preflight(tmp_path, c, build) is None
    path = tmp_path / "preflight.json"
    walk.save(path, [None])
    old = walk.recorded_preflight(tmp_path, c, build)
    assert old["ticks"] == 0 and old["pi_warnings"] == {}
    walk.save(path, {"readings": [], "warnings": {"old finding": 1}})
    assert walk.recorded_preflight(tmp_path, c, build)["pi_warnings"] == {
        "old finding": 1
    }


def test_partial_delivery_analysis_uses_only_shared_completions(tmp_path):
    ticks, boards, build, c = trace()
    boards[1].pop()
    report = {}
    walk.partial_delivery(report, ticks, boards, build, c, tmp_path)
    assert report["last_completed_sequence"] == dict(
        left_leg=4, right_leg=3, upper_body=4
    )
    assert report["analyzed_delivery_ticks"] == 4
    assert (tmp_path / "encoders.csv").is_file()
    with pytest.raises(ValueError, match="Incomplete batch log"):
        walk.deliveries(ticks, boards, build, c)


def test_delayed_delivery_recovers_and_reports_actual_duration():
    ticks, boards, build, c = trace()
    d, _ = boards[1][1]
    d["finish_s"] = d["submit_s"] + 0.045
    # The next control tick takes fresh feedback after the slow batch finishes.
    for i in range(2, len(ticks)):
        ticks[i]["time_s"] += 0.03
        for board in boards:
            for k in ("submit_s", "start_s", "finish_s"):
                board[i][0][k] += 0.03
    result, _ = walk.deliveries(ticks, boards, build, c)
    assert result["right_leg"]["walk_batches_with_writes"] == 2
    warnings = walk.delivery_warnings([], boards)
    assert len(warnings) == 1
    assert warnings[0]["bus"] == "right_leg"
    assert warnings[0]["sequence"] == 1
    assert warnings[0]["delivery_ms"] == pytest.approx(45)
    # Live warning plus a later completion is still only one incident.
    event = dict(event="delivery_warning", bus="right_leg", sequence=1, age_ms=40.124)
    assert walk.delivery_warnings([event], boards) == warnings
    assert walk.delivery_warnings([event], [[], [], []]) == [
        dict(bus="right_leg", sequence=1, delivery_ms=None, observed_ms=40.124)
    ]


@pytest.mark.parametrize("fault", ["missing", "watchdog", "sequence", "extra", "clock"])
def test_missing_late_or_mismatched_batches_fail(fault):
    ticks, boards, build, c = trace()
    d, w = boards[0][1]
    if fault == "missing":
        boards[0].pop()
    elif fault == "watchdog":
        d["finish_s"] += 0.1
    elif fault == "sequence":
        d["sequence"] = 11
    elif fault == "clock":
        ticks[3]["hardware"]["buses"]["left_leg"]["position_time_s"] = [0.999]
    else:
        w[1] = w[0]
    with pytest.raises(ValueError):
        walk.deliveries(ticks, boards, build, c)


def test_imu_release_uses_last_confirmation():
    frames = [
        dict(quaternion=[1, 0, 0, 0], quaternion_s=t, gyro=[0, 0, 0], sample_count=i)
        for i, t in enumerate([1.0, 1.2])
    ]
    rows = list(walk.imu_timeline(frames, [1.0, 1.1]))
    assert [r["from_last_off_confirmation_s"] for r in rows] == pytest.approx(
        [-0.1, 0.1]
    )
    assert next(walk.imu_timeline(frames, None))["from_last_off_confirmation_s"] is None


def asynchronous_trace():
    ticks, boards, build, c = trace()
    c.max_target_step_rad = 10 * c.command_resolution_rad
    build.config["timing"]["max_position_age_s"] = dict.fromkeys(walk.ROLES, 0.1)
    initial = [490] * 19
    for b, board in enumerate(boards):
        for d, _ in board:
            d["held"] = [False] * 19
            d["sent_units"] = [None] * 19
            d["sent_units"][b] = ticks[d["sequence"]]["target_units"][b]
    return ticks, boards, build, c, initial


def test_slow_bus_skips_only_its_own_tick_and_tracking_uses_sent_units():
    ticks, boards, build, c, initial = asynchronous_trace()
    boards[1].pop(1)
    # One skipped target. Next request is 520, but recovery from 500 can only reach 510.
    ticks[2]["target_units"][1] = 520
    d, writes = boards[1][1]
    d["writes"] = 1
    writes[1] = d["finish_s"]
    result, rows = walk.deliveries(
        ticks, boards, build, c, skipped=[[], [1], []], initial=initial
    )
    assert result["right_leg"]["skipped_sequences"] == [1]
    assert result["right_leg"]["completed_batches"] == 4
    assert result["right_leg"]["recovery_limited_joint_ticks"] == 1
    assert result["left_leg"]["completed_batches"] == 5
    assert all(
        row["target_units"] != 520 for row in rows if row["joint"] == "right_leg"
    )
    assert (
        next(row for row in rows if row["joint"] == "right_leg")["target_units"] == 500
    )


def test_stale_joint_holds_require_a_real_recovery():
    ticks, boards, build, c, initial = asynchronous_trace()
    ticks[1]["hardware"]["buses"]["right_leg"]["position_time_s"][0] = 1.001
    build.config["timing"]["max_position_age_s"]["right_leg"] = 0.02
    d, writes = boards[1][1]
    d["held"][1] = True
    d["sent_units"][1] = 500
    d["writes"] = 0
    writes[1] = None
    for i in range(2, 5):
        ticks[i]["hardware"]["buses"]["right_leg"]["position_time_s"][0] = (
            ticks[i]["time_s"] - 0.001
        )
    d2, writes2 = boards[1][2]
    d2["writes"] = 1
    writes2[1] = d2["finish_s"]
    result, _ = walk.deliveries(
        ticks, boards, build, c, skipped=[[], [], []], initial=initial
    )
    assert result["right_leg"]["held_joint_ticks"] == 1
    d["held"][1] = False
    with pytest.raises(ValueError, match="stale joint advanced"):
        walk.deliveries(ticks, boards, build, c, skipped=[[], [], []], initial=initial)


@pytest.mark.parametrize(
    "error",
    [
        "unexplained_gap",
        "skip_and_send",
        "unsafe_jump",
        "phantom_write",
        "held_with_write",
    ],
)
def test_asynchronous_trace_rejects_invalid_dispatch(error):
    ticks, boards, build, c, initial = asynchronous_trace()
    skipped = [[], [], []]
    d, writes = boards[1][1]
    if error == "unexplained_gap":
        boards[1].pop(1)
    if error == "skip_and_send":
        skipped[1].append(1)
    if error == "unsafe_jump":
        d["sent_units"][1] = 511
    if error == "phantom_write":
        d["writes"] = 0
        writes[1] = None
    if error == "held_with_write":
        d["held"][1] = True
    with pytest.raises(ValueError):
        walk.deliveries(ticks, boards, build, c, skipped=skipped, initial=initial)


def rechecked_trace():
    ticks, boards, build, c, initial = asynchronous_trace()
    c.control_period_s = 0.02
    build.config["timing"]["max_position_age_s"]["right_leg"] = 0.02
    bus = ticks[1]["hardware"]["buses"]["right_leg"]
    bus["position_time_s"][0] = 1.001
    for i in range(2, 5):
        ticks[i]["hardware"]["buses"]["right_leg"]["position_time_s"][0] = (
            ticks[i]["time_s"] - 0.001
        )
    boards[1][1][0]["encoder_checks"] = [
        dict(
            index=1,
            checked_s=1.023,
            position_s=1.001,
            position=501,
            peer_s=1.017,
            consecutive_misses=1,
            grace=True,
        )
    ]
    return ticks, boards, build, c, initial


def test_late_joint_can_send_one_step_or_use_a_newer_reply():
    ticks, boards, build, c, initial = rechecked_trace()

    def analyze():
        result, _ = walk.deliveries(
            ticks, boards, build, c, skipped=[[], [], []], initial=initial
        )
        return result["right_leg"]

    assert analyze()["single_cycle_grace_writes"] == 1
    check = boards[1][1][0]["encoder_checks"][0]
    check.update(position_s=1.021, grace=False, consecutive_misses=0, peer_s=0)
    assert analyze()["refreshed_encoder_writes"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(position=490),
        dict(consecutive_misses=2),
        dict(peer_s=0.98),
        dict(checked_s=1.027),
        dict(grace=False),
        dict(index=0),
    ],
)
def test_mac_rejects_unproven_late_writes(changes):
    ticks, boards, build, c, initial = rechecked_trace()
    boards[1][1][0]["encoder_checks"][0].update(changes)
    with pytest.raises(ValueError):
        walk.deliveries(ticks, boards, build, c, skipped=[[], [], []], initial=initial)


def test_same_cached_position_cannot_grant_a_second_write():
    _, boards, *_ = rechecked_trace()
    batch, writes = boards[1][1]
    check = batch["encoder_checks"][0]
    used = {}
    walk.verify_encoder_check(check, batch, writes[1], 1.001, 0.02, 10, 510, 0.02, used)
    with pytest.raises(ValueError, match="single-cycle"):
        walk.verify_encoder_check(
            check, batch, writes[1], 1.001, 0.02, 10, 510, 0.02, used
        )


def test_zero_ramp_uses_measured_position_before_applying_model_bounds():
    knee = ServoCalibration("right_knee_pitch", 23, -1, 525)
    resolution = 0.0041887902
    c = SimpleNamespace(actuator_names=[knee.name], command_resolution_rad=resolution)
    build = SimpleNamespace(boards={"right_leg": [knee]})
    initial = [542] + [500] * 18
    header = dict(
        zero_start_units=initial,
        initial_position_units=initial.copy(),
        initial_target=[knee.radians(542, resolution)],
    )
    ticks = []
    for n in range(1, 251):
        value = 542 - round(17 * n / 250)
        ticks.append(
            dict(
                state="zero",
                target_units=[value],
                target_rad=[knee.radians(value, resolution)],
            )
        )
    assert ticks[0]["target_units"] == [542]
    assert ticks[124]["target_units"] == [534]
    assert ticks[-1]["target_units"] == [525]
    walk.verify_zero_ramp(header, ticks, initial, build, c)
    wrong = [525] + [500] * 18
    with pytest.raises(ValueError, match="Initial hold"):
        walk.verify_zero_ramp(header, ticks, wrong, build, c)
    # An immediate jump to the modeled endpoint must fail replay.
    ticks[0]["target_units"][0] = 525
    with pytest.raises(ValueError, match="Wrong zero ramp"):
        walk.verify_zero_ramp(header, ticks, initial, build, c)
