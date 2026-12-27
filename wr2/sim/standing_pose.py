"""One physical standing target in canonical joint radians, independent of servo zeros."""

import json
from pathlib import Path

import numpy as np


FILENAME = "standing_pose.json"


def load_pose(directory, names, lower, upper, model_sha256):
    path = Path(directory) / FILENAME
    if not path.is_file():
        return None
    return validate_pose(
        json.loads(path.read_text()), names, lower, upper, model_sha256
    )


def validate_pose(pose, names, lower, upper, model_sha256):
    joints = pose["joint_rad"]
    if (
        pose.get("version") != 1
        or pose.get("model_sha256") != model_sha256
        or set(joints) != set(names)
    ):
        raise ValueError("Standing pose does not match the WR2 model")
    q = np.array([joints[name] for name in names], dtype=float)
    if q.shape != (len(names),) or not np.all(
        np.isfinite(q) & (q >= lower) & (q <= upper)
    ):
        raise ValueError("Invalid or out-of-range standing pose")
    return tuple(q.tolist())


def pose_from_targets(build, contract, targets):
    """Save target angles, not instantaneous encoder deflection under load."""
    joints = dict(
        zip(contract.actuator_names, contract.observation_home_rad, strict=True)
    )
    for role, motors in build.boards.items():
        for m, value in zip(motors, targets[role], strict=True):
            joints[m.name] = float(m.radians(value, contract.command_resolution_rad))
    return dict(version=1, model_sha256=contract.model_sha256, joint_rad=joints)


def grounded_qpos(model, key_id, names, pose):
    """Restore foot plane and height after changing the mirrored hip angles."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    sites = [model.site(f"{side}_foot_center").id for side in ("left", "right")]
    data.qpos[[model.joint(name).qposadr[0] for name in names]] = pose
    mujoco.mj_forward(model, data)
    # WR2's foot-center sites share the sole frames. Local -Y is upward.
    normals = -data.site_xmat[sites].reshape(2, 3, 3)[:, :, 1]
    up = normals.mean(axis=0)
    up /= np.linalg.norm(up)
    if not np.isfinite(up).all() or up[2] <= 0:
        raise ValueError("Invalid sole orientation for standing pose")
    # R_y(pitch) R_x(roll) levels the soles and keeps the same zero yaw as
    # the runtime heading reset, including when both roll and pitch are nonzero.
    roll = np.arctan2(up[1], up[2])
    pitch = np.arctan2(-up[0], np.hypot(up[1], up[2]))
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    data.qpos[3:7] = [cp * cr, cp * sr, sp * cr, -sp * sr]
    mujoco.mj_forward(model, data)
    data.qpos[2] -= min(data.site_xpos[sites, 2])
    return data.qpos.copy()
