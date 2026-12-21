"""IMU frame conversion shared by simulation and physical hardware."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True)
class ImuReading:
    """Canonical torso-to-world orientation and torso-frame angular velocity."""

    quaternion: np.ndarray
    angular_velocity: np.ndarray
    quaternion_time_s: float
    gyro_time_s: float


def normalize_quaternion_wxyz(quaternion: npt.ArrayLike) -> FloatArray:
    """Normalize a wxyz quaternion and select the non-negative-w hemisphere."""
    quat = np.asarray(quaternion, dtype=np.float64)
    if quat.shape != (4,):
        raise ValueError(f"Expected quaternion shape (4,), got {quat.shape}")
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Quaternion must have a finite, non-zero norm")
    quat = quat / norm
    if quat[0] < 0.0:
        quat = -quat
    return quat.astype(np.float32)


def axis_map_to_quaternion(axis_map) -> FloatArray:
    """Convert WildRobot's right-handed sensor-to-body axis map to wxyz."""
    if not isinstance(axis_map, (list, tuple)) or len(axis_map) != 3:
        raise ValueError("imu.axis_map must contain three signed sensor axes")
    matrix = np.zeros((3, 3), dtype=np.float64)
    for row, axis in enumerate(axis_map):
        if not isinstance(axis, str) or axis not in (
            "+X",
            "-X",
            "+Y",
            "-Y",
            "+Z",
            "-Z",
        ):
            raise ValueError("imu.axis_map entries must be +X/-X/+Y/-Y/+Z/-Z")
        matrix[row, "XYZ".index(axis[1])] = 1 if axis[0] == "+" else -1
    if not np.isclose(np.linalg.det(matrix), 1):
        raise ValueError("imu.axis_map must use distinct axes and be right-handed")
    trace = np.trace(matrix)
    if trace > -1:
        quat = [
            1 + trace,
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ]
    else:
        i = int(np.argmax(np.diag(matrix)))
        j, k = (i + 1) % 3, (i + 2) % 3
        scale = 2 * np.sqrt(1 + matrix[i, i] - matrix[j, j] - matrix[k, k])
        quat = np.zeros(4)
        quat[0] = (matrix[k, j] - matrix[j, k]) / scale
        quat[i + 1] = scale / 4
        quat[j + 1] = (matrix[j, i] + matrix[i, j]) / scale
        quat[k + 1] = (matrix[k, i] + matrix[i, k]) / scale
    return normalize_quaternion_wxyz(quat)


def hardware_imu_mount(config, model_mount) -> FloatArray:
    """Map sensor axes into the torso, then apply the fixed mechanical trim."""
    imu = config.get("imu", {})
    if not isinstance(imu, dict):
        raise ValueError("imu must be a mapping")
    axis_map = imu.get("axis_map")
    nominal = (
        normalize_quaternion_wxyz(model_mount)
        if axis_map is None
        else axis_map_to_quaternion(axis_map)
    )
    level = imu.get("level_quat_wxyz")
    if level is None:
        return nominal
    trim = np.asarray(level, dtype=float)
    # A stationary gravity measurement can only correct tilt. Fail closed
    # on an inverted reference, an added yaw rotation or a missing axis map.
    if (
        axis_map is None
        or trim.shape != (4,)
        or not np.isclose(np.linalg.norm(trim), 1, atol=1e-5)
        or abs(trim[3]) > 1e-6
        or abs(trim[0]) < np.cos(np.deg2rad(10) / 2)
    ):
        raise ValueError(
            "imu.level_quat_wxyz needs an axis map and a unit tilt correction of at most 10 degrees"
        )
    return quaternion_multiply_wxyz(trim, nominal)


def quaternion_conjugate_wxyz(quaternion: npt.ArrayLike) -> FloatArray:
    quat = normalize_quaternion_wxyz(quaternion).copy()
    quat[1:] *= -1.0
    return quat


def quaternion_multiply_wxyz(left: npt.ArrayLike, right: npt.ArrayLike) -> FloatArray:
    """Compose wxyz quaternions; result applies right, then left."""
    w1, x1, y1, z1 = normalize_quaternion_wxyz(left).astype(np.float64)
    w2, x2, y2, z2 = normalize_quaternion_wxyz(right).astype(np.float64)
    return normalize_quaternion_wxyz(
        np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
        )
    )


def rotate_vector_wxyz(quaternion: npt.ArrayLike, vector: npt.ArrayLike) -> FloatArray:
    """Rotate a three-vector by a wxyz quaternion."""
    quat = normalize_quaternion_wxyz(quaternion).astype(np.float64)
    vec = np.asarray(vector, dtype=np.float64)
    if vec.shape != (3,):
        raise ValueError(f"Expected vector shape (3,), got {vec.shape}")
    w = quat[0]
    xyz = quat[1:]
    rotated = (
        (2.0 * w * w - 1.0) * vec
        + 2.0 * np.dot(xyz, vec) * xyz
        + 2.0 * w * np.cross(xyz, vec)
    )
    return rotated.astype(np.float32)


@dataclass(frozen=True)
class CanonicalImuSample:
    """IMU signals expressed in WR2's torso frame."""

    torso_to_world_quat_wxyz: FloatArray
    angular_velocity_torso_rad_s: FloatArray

    @property
    def projected_gravity_torso(self) -> FloatArray:
        world_to_torso = quaternion_conjugate_wxyz(self.torso_to_world_quat_wxyz)
        return rotate_vector_wxyz(world_to_torso, [0.0, 0.0, -1.0])


def canonicalize_sensor_sample(
    *,
    sensor_to_world_quat_wxyz: npt.ArrayLike,
    angular_velocity_sensor_rad_s: npt.ArrayLike,
    sensor_to_torso_quat_wxyz: npt.ArrayLike,
) -> CanonicalImuSample:
    """Convert a mounted sensor sample into the canonical torso frame.

    Quaternion convention: ``q_AB`` rotates vectors from frame B into frame A.
    The hardware adapter must first convert sensor orientation to q_WS
    (sensor-to-world). Given the fixed mount q_TS (sensor-to-torso), this
    function computes q_WT = q_WS * inverse(q_TS).
    """
    sensor_to_torso = normalize_quaternion_wxyz(sensor_to_torso_quat_wxyz)
    torso_to_world = quaternion_multiply_wxyz(
        sensor_to_world_quat_wxyz,
        quaternion_conjugate_wxyz(sensor_to_torso),
    )
    angular_velocity_torso = rotate_vector_wxyz(
        sensor_to_torso, angular_velocity_sensor_rad_s
    )
    return CanonicalImuSample(torso_to_world, angular_velocity_torso)
