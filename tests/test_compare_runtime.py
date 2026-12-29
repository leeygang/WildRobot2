"""Runtime timing metrics use observation timestamps and per-process intervals."""

import numpy as np
import pytest

from wr2.tools.compare_runtime import measurements, metrics


def tick(start, stamp):
    return {
        "time_s": start,
        "observation_time_s": start + 0.002,
        "read_s": 0.003,
        "inference_s": 0.004,
        "hardware": {
            "buses": {
                role: {"position_time_s": [stamp] * 6, "position_age_s": [0.0] * 6}
                for role in ("left_leg", "right_leg")
            },
            "imu_age_s": [0.002, 0.004],
        },
    }


def test_preexisting_and_cached_encoder_samples():
    run = measurements(
        [tick(1.0, 0.99), tick(1.02, 1.01), tick(1.04, 1.01), tick(1.06, 1.05)], 0.02
    )
    assert len(run["leg_interval"]) == 12
    np.testing.assert_allclose(run["leg_interval"], 0.04)
    result = metrics([run], 0.025)
    assert result["repeated_leg_pct"] == pytest.approx(100 / 3)
    assert result["leg_age_ms"]["max"] == pytest.approx(32)
    assert result["read_policy_ms"]["p50"] == pytest.approx(7)
    assert result["imu_age_ms"]["p50"] == pytest.approx(4)


def test_no_intervals_between_runs_and_no_missing_sample_credit():
    first = measurements([tick(10, None), tick(10.02, 10.01)], 0.02)
    second = measurements([tick(0, 0), tick(0.026, 0.02)], 0.02)
    result = metrics([first, second], 0.025)
    assert result["intervals"] == 2
    assert result["late_intervals"] == 1
    assert result["missing_leg_samples"] == 12
    assert result["repeated_leg_pct"] == 0
    assert result["leg_interval_ms"]["max"] == pytest.approx(20)
    assert result["jitter_ms"]["max"] == pytest.approx(6)
    assert result["hz"] == pytest.approx(2 / 0.046)


@pytest.mark.parametrize("stamp", [1.023, 0.99, np.inf])
def test_bad_encoder_clock(stamp):
    with pytest.raises(ValueError):
        measurements([tick(1.0, 1.0), tick(1.02, stamp)], 0.02)
