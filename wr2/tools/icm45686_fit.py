"""Gravity-magnitude fit for the fixed WR2 ICM-45686, following ArduPilot AP_AccelCal."""

import numpy as np

from wr2.sensing.icm45686 import GRAVITY
from wr2.sensing.icm45686_imu import IcmCalibration
from wr2.sensing.imu import (
    axis_map_to_quaternion,
    normalize_quaternion_wxyz,
    rotate_vector_wxyz,
)


# Printed +Y forward, +X right, +Z up. Each entry selects a positive torso axis.
AXIS_MAP = ["+Y", "-X", "+Z"]
FIT_POSES = 9
CHECK_POSES = 3
POSE_HINTS = (
    ("upright", 2, 1, "Stand WR2 upright with its head above its waist."),
    ("back", 1, 1, "Lay WR2 on its back with its chest facing the ceiling."),
    ("front", 1, -1, "Support WR2 chest down, keeping weight off the camera."),
    ("left side", 0, 1, "Rest WR2 on its left side with its right shoulder up."),
    ("right side", 0, -1, "Rest WR2 on its right side with its left shoulder up."),
    (
        "head below waist",
        2,
        -1,
        "Prop the waist up so the shoulders are well below it. Keep weight off the head.",
    ),
)


class PoseError(ValueError):
    """A bad gravity fit can be retried without dropping every position."""

    def __init__(self, group, errors):
        self.group = group
        self.index = int(errors.argmax())
        super().__init__(
            f"Gravity {group} failed. Mean error {errors.mean():.4f}g, "
            f"worst pose {self.index + 1} at {errors.max():.4f}g"
        )


def directions(means):
    values = np.asarray(means, dtype=float).reshape(-1, 3)
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(values).all() or np.any(
        (norms < 0.8 * GRAVITY) | (norms > 1.2 * GRAVITY)
    ):
        raise ValueError("Stationary acceleration must be near 1g")
    return values / norms[:, None]


def duplicate_index(mean, previous):
    """Identify the closest saved tilt within the existing 20-degree limit."""
    scores = directions(previous) @ directions([mean])[0]
    if scores.size and scores.max() > np.cos(np.deg2rad(20)):
        return int(scores.argmax())
    return None


def pose_label(mean):
    """Describe a measured pose using the two most upward sensor directions."""
    up = directions([mean])[0]
    scores = sorted(
        ((sign * up[axis], label) for label, axis, sign, _ in POSE_HINTS), reverse=True
    )
    if scores[0][0] >= np.cos(np.deg2rad(25)):
        return scores[0][1]
    return f"between {scores[0][1]} and {scores[1][1]}"


def coverage_hint(means):
    """Use broad directional coverage and a well-conditioned six-parameter fit."""
    unit = directions(means)
    for _, axis, sign, hint in POSE_HINTS:
        if not np.any(sign * unit[:, axis] >= 0.55):
            return hint
    if len(unit) < FIT_POSES or np.linalg.cond(np.column_stack((unit, unit**2))) > 20:
        return diagonal_hint(means)
    return None


def diagonal_hint(means):
    """Suggest the least-covered combination of two supported torso faces."""
    unit = directions(means)
    choices = []
    for i, (a, axis, sign, _) in enumerate(POSE_HINTS[:-1]):
        for b, other, direction, _ in POSE_HINTS[i + 1 : -1]:
            if axis == other:
                continue
            score = np.max(
                (unit[:, axis] * sign + unit[:, other] * direction) / np.sqrt(2)
            )
            if axis == 2 and b == "back":
                hint = "Lay WR2 on its back. Prop both shoulders up together, halfway to sitting upright."
            elif axis == 2 and b == "front":
                hint = "From upright, lean WR2 halfway forward. Support its chest and keep the camera clear."
            elif axis == 2:
                hint = f"Keep the waist low. Lean WR2 halfway onto its {b} and support the torso."
            else:
                raised = "right" if b == "left side" else "left"
                hint = f"Start on WR2's {a}. Lift its {raised} side and prop it halfway onto its {b}."
            choices.append((score, hint))
    score, hint = min(choices)
    return (
        hint
        if score < np.cos(np.deg2rad(25))
        else "From upright, lean WR2 both forward and sideways. Prop it at that tilt."
    )


def fit_accelerometer(means, checks):
    """Fit offsets and positive diagonal sensitivities to stationary norms in g."""
    hint = coverage_hint(means)
    if hint:
        raise ValueError(f"Insufficient coverage. {hint}")
    if len(checks) < CHECK_POSES:
        raise ValueError("Need three independent validation poses")
    poses = [*means, *checks]
    for i, pose in enumerate(poses):
        if duplicate_index(pose, poses[:i]) is not None:
            raise ValueError("Duplicate calibration or validation orientation")
    samples = np.asarray(means) / GRAVITY
    bias, scale = np.zeros(3), np.ones(3)
    # Gauss-Newton on ||(a - b) * s|| - 1. No pose angles enter the fit.
    for _ in range(12):
        centered = samples - bias
        corrected = centered * scale
        norm = np.linalg.norm(corrected, axis=1)
        unit = corrected / norm[:, None]
        jacobian = np.column_stack((-unit * scale, unit * centered))
        step, _, rank, _ = np.linalg.lstsq(jacobian, 1 - norm, rcond=None)
        if rank != 6:
            raise ValueError("Degenerate accelerometer fit")
        bias += step[:3]
        scale += step[3:]
        if np.linalg.norm(step) < 1e-9:
            break
    else:
        raise ValueError("Gravity fit did not converge")

    result = dict(accel_bias_m_s2=(bias * GRAVITY).tolist(), accel_scale=scale.tolist())
    IcmCalibration.load({"calibration": result})
    for name, group in (("fit", means), ("validation", checks)):
        calibrated = (np.asarray(group) / GRAVITY - bias) * scale
        errors = abs(np.linalg.norm(calibrated, axis=1) - 1)
        if errors.mean() > 0.01 or errors.max() > 0.02:
            raise PoseError(name, errors)
        result[f"accel_{name}_means_m_s2"] = np.asarray(group).tolist()
        result[f"accel_{name}_errors_g"] = errors.tolist()
    return result


def level_correction(mean, calibration):
    """Shortest rotation from corrected upright specific force to torso +Z."""
    corrected = (mean - calibration.accel_bias) * calibration.accel_scale
    up = rotate_vector_wxyz(axis_map_to_quaternion(AXIS_MAP), corrected) / GRAVITY
    norm = np.linalg.norm(up)
    if not np.isfinite(norm) or abs(norm - 1) > 0.02:
        raise ValueError("Corrected gravity is outside 1g ± 0.02g")
    x, y, z = up / norm
    if z < np.cos(np.deg2rad(10)):
        raise ValueError("Tilt exceeds 10 degrees. Check the level and board mounting")
    return normalize_quaternion_wxyz([1 + z, y, -x, 0]).tolist()
