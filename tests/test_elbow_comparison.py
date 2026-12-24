"""Offline checks of the paired elbow diagnostic, without any device access."""

from types import SimpleNamespace

import numpy as np
import pytest

from wr2.tools import elbow_comparison as comparison


def test_marginal_return_is_reported_even_when_every_hold_settles():
    offsets, schedule = comparison.profile()
    offsets = np.r_[np.zeros(comparison.TOLERANCE), offsets]
    commands = np.array([475, 503]) + offsets[:, None] * comparison.MIRROR
    samples = np.zeros((len(offsets), 14))
    samples[:, 0] = np.arange(len(samples)) * 0.02
    samples[:, 1:3] = samples[:, 0, None] - 0.003
    samples[:, 5:7] = commands
    samples[1:, 3:5] = commands[:-1]
    # Reproduce the observed right elbow travel of five units out and four back.
    # Only change the final three readings, as used by the full delivery check.
    for signed, _, _, turn, end in schedule:
        if signed == 10:
            turn += comparison.TOLERANCE
            end += comparison.TOLERANCE
            samples[turn - 3 : turn, 4] = 498
            samples[end - 3 : end, 4] = 502
    trace = [
        dict(
            submit_s=t,
            start_s=t + 0.001,
            finish_s=t + 0.005,
            units=cmd,
            writes=2 if i and offsets[i] != offsets[i - 1] else 0,
        )
        for i, (t, cmd) in enumerate(zip(samples[:, 0], commands))
    ]
    worker = SimpleNamespace(delivery_trace=trace, replaced_targets=0)
    backend = SimpleNamespace(workers={"upper_body": worker}, control_period_s=0.02)
    report = dict(samples=samples, metrics={}, strokes=[], errors=[])
    comparison.assess(backend, report)
    assert len(report["strokes"]) == 60
    assert report["metrics"]["32/+10"]["passed"] == 5
    right = report["metrics"]["42/-10"]
    assert (right["median_out"], right["median_return"], right["passed"]) == (5, 4, 0)
    assert report["metrics"]["42/±10"]["median_abs_center_hysteresis_units"] == 1
    assert report["errors"] == ["5 elbow strokes below minimum measured travel"]


def test_response_requires_two_fresh_reports_after_write_completion():
    samples = np.zeros((6, 14))
    samples[:, 1] = [1.0, 1.01, 1.01, 1.02, 1.03, 1.04]
    samples[:, 3] = [497, 497, 497, 499, 498, 497]
    trace = [{"finish_s": 1.001}]
    assert comparison.response_ms(samples, trace, 0, 4, 0, 500, -1) is None
    assert comparison.response_ms(samples, trace, 0, 6, 0, 500, -1) == pytest.approx(29)


def test_wrong_elbow_id_never_falls_back_to_another_motor():
    build = SimpleNamespace(
        boards={
            "upper_body": [
                SimpleNamespace(name="left_elbow_pitch", servo_id=32),
                SimpleNamespace(name="right_elbow_pitch", servo_id=41),
            ]
        }
    )
    with pytest.raises(ValueError, match="ID 42"):
        comparison.elbow_build(build)
