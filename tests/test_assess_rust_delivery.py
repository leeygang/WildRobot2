"""Independent checks on a synthetic three-board, all-servo fixture stroke."""

from types import SimpleNamespace

import pytest

from wr2.actuation.servo_worker import ServoCalibration
from wr2.tools import assess_rust_delivery as delivery
from wr2.tools.qualify_delivery import STEPS, stroke_offset


def fixture(monkeypatch, retry=False):
    monkeypatch.setattr(delivery, "STEPS", 4)
    names = tuple(f"joint{i}" for i in range(19))
    c = SimpleNamespace(
        actuator_names=names,
        lower_rad=[-1.0] * 19,
        upper_rad=[1.0] * 19,
        control_period_s=0.02,
        command_resolution_rad=0.004,
        temperature_shutdown_c=80,
        voltage_range_v=[9.6, 12.6],
    )
    boards = {}
    for b, role in enumerate(delivery.ROLES):
        boards[role] = [
            ServoCalibration(names[i], i, 1, 500)
            for i in range(b * 6, 19 if b == 2 else (b + 1) * 6)
        ]
    timing = dict(
        max_position_age_s=dict.fromkeys(boards, 0.1),
        max_cycle_overrun_s=0.005,
        max_health_age_s=5,
        max_imu_age_s=0.05,
        max_tilt_rad=0.5,
    )
    h = SimpleNamespace(boards=boards, config={"timing": timing})
    plan = dict(measured=[500] * 19, start=[500] * 19, out=[510] * 19)

    def sample(i, armed):
        t = 1 + i * 0.02
        return dict(
            tick_s=t,
            observation_s=t + 0.001,
            policy_end_s=t + 0.002,
            tilt_rad=0.0,
            imu=dict(
                quaternion_s=t,
                gyro_s=t,
                sample_count=200 + i * 4,
                max_sample_gap_s=0.005,
            ),
            servos=[
                dict(
                    position_s=t,
                    position=500,
                    writes=int(armed),
                    health=[28, 12000, int(armed)],
                    health_s=[t] * 3,
                )
                for _ in names
            ],
        )

    rows = []
    count = [1] * 19
    for n in range(STEPS + 50 * retry):
        t = sample(100 + n, True)
        offset = stroke_offset(n - 50 if retry and n >= 110 else n)
        t["target"] = [500 + offset] * 19
        t["retry"] = [retry and n == 110 and j == 12 for j in range(19)]
        for j, f in enumerate(t["servos"]):
            f["writes"] = count[j]
            f["position"] = 500 + offset
            if retry and j == 12 and 60 <= n < 110:
                f["position"] = 504
        moving = bool(rows and rows[-1]["target"] != t["target"])
        t["delivery"] = []
        for b, motors in enumerate(boards.values()):
            updates = 0
            for m in motors:
                if moving or t["retry"][m.servo_id]:
                    count[m.servo_id] += 1
                    updates += 1
            t["delivery"].append(
                dict(
                    sequence=n,
                    submit_s=t["tick_s"] + 0.003,
                    start_s=t["tick_s"] + 0.004,
                    finish_s=t["tick_s"] + 0.009,
                    writes=updates,
                )
            )
        rows.append(t)
    return (
        dict(
            passed=True,
            error=None,
            shutdown_error=None,
            release_verified=True,
            verified_off=[True] * 19,
            arm_attempted=True,
            all_torque_enabled=True,
            preview=plan,
            plan=plan,
            preflight=[sample(i, False) for i in range(4)],
            ticks=rows,
            settled=[[500] * 19, [510] * 19, [500] * 19],
        ),
        c,
        h,
    )


@pytest.mark.parametrize("retry", [False, True])
def test_scorer_excludes_holds_and_retry_from_latency(monkeypatch, retry):
    result = delivery.assess(*fixture(monkeypatch, retry))
    assert result["leg_batches"] == 40
    assert result["retry_writes"] == int(retry)
    assert result["leg_delivery_ms"]["p99"] == pytest.approx(6)
    assert result["both_legs_from_tick_ms"]["max"] == pytest.approx(9)
    assert result["leg_interval_ms"]["p50"] == pytest.approx(20)


@pytest.mark.parametrize("mv", [8736, 4400, 14100, None])
def test_voltage_only_changes_diagnostics(monkeypatch, mv):
    data, c, h = fixture(monkeypatch)
    for window in ("preflight", "ticks"):
        for r in data[window]:
            servo = r["servos"][12]
            servo["voltage_limits_mv"] = [4500, 14000]
            servo["health"][1] = mv
            servo["health_s"][1] = -10.0
    result = delivery.assess(data, c, h)
    assert result["passed"]
    for window in ("preflight", "powered"):
        assert result[window]["voltage"]["stale_or_missing_joints"] == ["joint12"]
        assert result[window]["voltage"]["outside_nominal_samples"] == int(
            mv is not None
        )
        assert result[window]["voltage"]["outside_eeprom_samples"] == int(
            mv in (4400, 14100)
        )
    data["ticks"][2]["servos"][12]["health"][2] = 0
    with pytest.raises(ValueError, match="Unsafe servo feedback"):
        delivery.assess(data, c, h)


@pytest.mark.parametrize(
    "bad",
    [
        "release",
        "direction",
        "missing",
        "late",
        "closed_loop",
        "stale",
        "travel",
        "incomplete",
    ],
)
def test_failed_stroke_cannot_pass(monkeypatch, bad):
    data, c, h = fixture(monkeypatch)
    ticks = data["ticks"]
    if bad == "release":
        data["verified_off"][12] = False
    if bad == "direction":
        ticks[50]["target"][12] = 499
    if bad == "missing":
        ticks[50]["delivery"][1]["writes"] -= 1
    if bad == "late":
        ticks[54]["delivery"][0]["finish_s"] += 0.02
    if bad == "closed_loop":
        data["preflight"][2]["servos"][0]["writes"] = 1
    if bad == "stale":
        ticks[83]["servos"][3]["position_s"] -= 0.15
    if bad == "travel":
        for t in ticks[-3:]:
            t["servos"][12]["position"] = 506
    if bad == "incomplete":
        ticks.pop()
    with pytest.raises(ValueError):
        delivery.assess(data, c, h)
