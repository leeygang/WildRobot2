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
# Each key points up in the installed sensor frame. The letters match the
# illustrations, independent of the order in which poses are accepted.
BASIC_POSES = {
    (0, 0, 1): (
        "upright",
        "Stand WR2 upright. Support the waist with the head directly above it.\nKeep the two shoulders at the same height.",
    ),
    (0, 1, 0): (
        "back",
        "Lay WR2 on its back with its chest facing the ceiling.\nKeep the head and waist at roughly the same height.",
    ),
    (0, -1, 0): (
        "front",
        "Lay WR2 horizontally, chest down. Support the chest and waist.\nKeep the camera clear of the table.",
    ),
    (1, 0, 0): (
        "left side",
        "Lay WR2 on its LEFT side. Support the left shoulder and hip.\nThe right shoulder should be directly above the left.",
    ),
    (-1, 0, 0): (
        "right side",
        "Lay WR2 on its RIGHT side. Support the right shoulder and hip.\nThe left shoulder should be directly above the right.",
    ),
    (0, 0, -1): (
        "head below waist",
        "Start on WR2's back. Raise the waist so the shoulders are well below it.\nAim for a steep slope. Support the torso and keep weight off the head.",
    ),
}
DIAGONALS = {
    (0, 1, 1): (
        "A · Lean back",
        "Start on the back, chest up. Lift both shoulders together.\nProp the upper back halfway to sitting up. Keep the waist low.",
    ),
    (0, -1, 1): (
        "B · Lean forward",
        "Start upright. Tip the whole torso halfway forward.\nSupport the chest above the waist, facing diagonally down.",
    ),
    (1, 0, 1): (
        "C · Lean left",
        "Start upright. Keep the waist low and tip the head and shoulders LEFT.\nStop halfway to lying on the left side. The head stays above the waist.",
    ),
    (-1, 0, 1): (
        "D · Lean right",
        "Start upright. Keep the waist low and tip the head and shoulders RIGHT.\nStop halfway to lying on the right side. The head stays above the waist.",
    ),
    (1, 1, 0): (
        "E · Roll left from the back",
        "Start flat on the back, chest UP. Keep head and waist at the same height.\nLift the RIGHT shoulder and hip together. Stop halfway onto the LEFT side.",
    ),
    (-1, 1, 0): (
        "F · Roll right from the back",
        "Start flat on the back, chest UP. Keep head and waist at the same height.\nLift the LEFT shoulder and hip together. Stop halfway onto the RIGHT side.",
    ),
    (1, -1, 0): (
        "G · Roll left from the front",
        "Start flat on the front, chest DOWN. Keep head and waist at the same height.\nLift the RIGHT shoulder and hip together. Stop halfway onto the LEFT side.",
    ),
    (-1, -1, 0): (
        "H · Roll right from the front",
        "Start flat on the front, chest DOWN. Keep head and waist at the same height.\nLift the LEFT shoulder and hip together. Stop halfway onto the RIGHT side.",
    ),
}


class PoseError(ValueError):
    """A bad gravity fit can be retried without dropping every position."""

    def __init__(self, group, errors, offset):
        self.group = group
        self.index = int(errors.argmax())
        super().__init__(
            f"Gravity {group} failed. Pose {offset + self.index + 1} had the largest error "
            f"({errors.max():.4f}g, limit 0.02g). Mean error {errors.mean():.4f}g (limit 0.01g)."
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
    """Give the closest recognizable pose, including front vs back rolls."""
    up = directions([mean])[0]
    poses = BASIC_POSES | DIAGONALS
    closest = max(poses, key=lambda v: up @ v / np.linalg.norm(v))
    return poses[closest][0]


def pose_suggestions(means):
    """Suggest missing sides first, followed by distinct unused diagonals."""
    unit = directions(means)
    missing = [
        hint for v, (_, hint) in BASIC_POSES.items() if not np.any(unit @ v >= 0.55)
    ]
    diagonals = []
    for v, (name, hint) in DIAGONALS.items():
        nearest = np.max(unit @ v / np.sqrt(2), initial=-1.0)
        if nearest < np.cos(np.deg2rad(25)):
            diagonals.append((nearest, f"{name}\n{hint}"))
    suggestions = missing + [hint for _, hint in sorted(diagonals)]
    if len(suggestions) < 2:
        # Offer a different tilt even when most illustrated diagonals are occupied.
        for side, x in (("left", 1), ("right", -1)):
            for lean, y in (("forward", -1), ("backward", 1)):
                if np.max(unit @ [x, y, 1] / np.sqrt(3)) < np.cos(np.deg2rad(20)):
                    suggestions.append(
                        f"From upright, lean {lean} and toward WR2's {side} at the same time.\nKeep the head above the waist and brace the torso."
                    )
    return suggestions or [
        "Choose a new diagonal tilt at least 20 degrees from every saved pose."
    ]


def coverage_hint(means):
    """Use broad directional coverage and a well-conditioned six-parameter fit."""
    unit = directions(means)
    if (
        len(unit) < FIT_POSES
        or any(not np.any(unit @ v >= 0.55) for v in BASIC_POSES)
        or np.linalg.cond(np.column_stack((unit, unit**2))) > 20
    ):
        return pose_suggestions(means)[0]
    return None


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
            raise PoseError(name, errors, 0 if name == "fit" else len(means))
        result[f"accel_{name}_means_m_s2"] = np.asarray(group).tolist()
        result[f"accel_{name}_errors_g"] = errors.tolist()
    return result


def level_reference(mean, calibration):
    """Unit specific force in nominal torso coordinates, before mechanical trim."""
    corrected = (mean - calibration.accel_bias) * calibration.accel_scale
    up = rotate_vector_wxyz(axis_map_to_quaternion(AXIS_MAP), corrected) / GRAVITY
    norm = np.linalg.norm(up)
    if not np.isfinite(norm) or abs(norm - 1) > 0.02:
        raise ValueError("Corrected gravity is outside 1g ± 0.02g")
    if up[2] / norm < np.cos(np.deg2rad(10)):
        raise ValueError("Tilt exceeds 10 degrees. Keep WR2 close to upright")
    return (up / norm).tolist()


def level_observation(reference):
    """Read nominal up and the signed inclination of the shoulder pad."""
    if isinstance(reference, dict):
        up, angle = reference.get("up"), reference.get("reference_deg")
    else:
        up, angle = reference, 0.0  # Original bubble-level captures.
    if (
        np.shape(up) != (3,)
        or not np.isclose(np.linalg.norm(up), 1.0)
        or up[2] < np.cos(np.deg2rad(10))
    ):
        raise ValueError("Expected an upright unit gravity vector within 10 degrees")
    if not isinstance(angle, (float, int)) or not -10 <= angle <= 10:
        raise ValueError("Expected a digital level reading within ±10 degrees")
    return up, angle


def level_correction(forward, left_right):
    """Find one tilt-only mount rotation from two single-axis inclinations."""
    forward, pitch = level_observation(forward)
    left_right, lateral = level_observation(left_right)
    # Torso X points forward and Y left. Front down is positive pitch, right
    # side down is positive lateral inclination. Each constrains one projection.
    target = np.sin(np.deg2rad([-pitch, lateral]))
    # Near upright, each residual is the small correction to that component of
    # the estimated up vector. Reproject both readings to account for cross-tilt.
    up = np.array([0.0, 0.0, 1.0])
    for _ in range(10):
        x, y, z = up
        trim = normalize_quaternion_wxyz([1 + z, y, -x, 0])
        residual = (
            np.array(
                [
                    rotate_vector_wxyz(trim, forward)[0],
                    rotate_vector_wxyz(trim, left_right)[1],
                ]
            )
            - target
        )
        if np.linalg.norm(residual) < 1e-7:
            if z < np.cos(np.deg2rad(10)):
                raise ValueError(
                    "Combined tilt exceeds 10 degrees. Check the board mounting"
                )
            return trim.tolist()
        up[:2] += residual
        up /= np.linalg.norm(up)
    raise ValueError("Could not combine the two level readings")
