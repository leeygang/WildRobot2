"""Check the standing pose contract without connecting to a robot."""

from copy import deepcopy
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pytest

from wr2.policies.bundle import PolicyBundle, file_sha256
from wr2.sim.real_world import HardwareBuild
from wr2.sim.robot import RobotDescription
from wr2.sim.standing_pose import FILENAME, pose_from_targets
from wr2.tools import qualify_stand, qualify_walk
from wr2.tools.icm45686_fit import level_correction
from wr2.tools.qualify_runtime import DEFAULT_BUNDLE


def test_pitch_only_retest_requires_current_verification_for_this_pi(tmp_path):
    root = tmp_path / "runtime/qualification"
    session = tmp_path / "imu/icm45686_calibration/20261227_185410_595877"
    check = session / "verify_001/summary.json"
    check.parent.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({"host": "wrdev.local"}))
    ref = dict(up=[0, 0, 1], reference_deg=0)
    old = dict(
        motors=dict(hip=500),
        spi=dict(mode=3),
        imu=dict(
            level_references={"forward": ref, "left-right": ref},
            axis_map_measurements={},
            level_quat_wxyz=[1, 0, 0, 0],
        ),
    )
    new = deepcopy(old)
    imu = new["imu"]
    del imu["axis_map_measurements"]
    front = dict(ref, reference_deg=-1.5)
    imu["level_references"]["forward"] = front
    imu["level_quat_wxyz"] = level_correction(front, ref)
    result = dict(check="forward", duration_s=10, imu=imu, spi=new["spi"], passed=True)
    check.write_text(json.dumps(result))
    for host in ("wrdev.local", None):
        assert qualify_walk._pitch_retest(root, host, old, new) == file_sha256(check)
    with pytest.raises(ValueError, match="Verify"):
        qualify_walk._pitch_retest(root, "other", old, new)
    assert (
        qualify_walk._pitch_retest(root, None, old, dict(new, motors=dict(hip=502)))
        is None
    )
    next_check = session / "verify_002/summary.json"
    next_check.parent.mkdir()
    next_check.write_text(json.dumps(dict(result, passed=False)))
    with pytest.raises(ValueError, match="Verify"):
        qualify_walk._pitch_retest(root, None, old, new)


@pytest.mark.skipif(
    not DEFAULT_BUNDLE.exists(), reason="Requires the local restored 40M bundle"
)
def test_saved_standing_pose_reloads_in_runtime_and_training(tmp_path):
    from wr2.locomotion.configs import load_training_config
    from wr2.locomotion.walking_env import WR2WalkingEnv
    from wr2.reference.paper_walk import PaperWalkReference
    import mujoco

    bundle = PolicyBundle.load(DEFAULT_BUNDLE)
    c = bundle.contract
    robot = RobotDescription.load(include_local_calibration=False)
    folder = tmp_path / "wr2"
    folder.mkdir()
    (tmp_path / "default.yml").symlink_to(robot.directory.parent / "default.yml")
    for source in robot.directory.iterdir():
        if source.name != FILENAME:
            (folder / source.name).symlink_to(source)
    config = folder / "motors.yml"
    if not config.exists():
        pytest.skip("Requires a local calibrated mapping")
    build = HardwareBuild.load(config, c)
    home = np.asarray(c.observation_home_rad).copy()
    for side, sign in [("left", -1), ("right", 1)]:
        home[c.actuator_names.index(f"{side}_hip_pitch")] += (
            sign * 25 * c.command_resolution_rad
        )
    goals = {
        role: [
            m.units(home[c.actuator_names.index(m.name)], c.command_resolution_rad)
            for m in motors
        ]
        for role, motors in build.boards.items()
    }
    pose = pose_from_targets(build, c, goals)
    (folder / FILENAME).write_text(json.dumps(pose))
    hardware = HardwareBuild.load(config, c)
    loaded = RobotDescription.load(
        description_root=tmp_path, include_local_calibration=False
    )
    assert loaded.standing_pose_rad == hardware.standing_pose_rad
    hips = qualify_stand.forward_stance(hardware, c)["hips"]
    for side in ("left", "right"):
        assert hips[f"{side}_hip_pitch"]["target_units"] == goals[f"{side}_leg"][0]
    policy = qualify_walk.load_policy(bundle)
    policy.standing_target = hardware.standing_pose_rad
    qualify_walk.mock_preview(policy)
    assert policy.contract.observation_home_rad == c.observation_home_rad

    def reference(model, **kwargs):
        return PaperWalkReference(model, command_vectors=[[0, 0, 0]], **kwargs)

    cfg = load_training_config(bundle.root / "training_config.yaml").environment
    with (
        patch.object(RobotDescription, "load", return_value=loaded),
        patch("wr2.locomotion.walking_env.PaperWalkReference", reference),
    ):
        env = WR2WalkingEnv(
            replace(cfg, randomization=replace(cfg.randomization, enabled=False))
        )
    np.testing.assert_allclose(env._home_ctrl, loaded.standing_pose_rad, atol=1e-6)
    np.testing.assert_allclose(env._action_center, env._home_ctrl)
    np.testing.assert_allclose(
        env._default_qpos[env._joint_qpos_indices], env._home_ctrl
    )
    static, _, _ = env._zmp_reference.get_reference(0.0, np.zeros(3))
    np.testing.assert_allclose(static, env._home_ctrl)
    model = mujoco.MjModel.from_xml_path(str(folder / "scene_mjx.xml"))
    data = mujoco.MjData(model)
    data.qpos[:] = env._default_qpos
    mujoco.mj_forward(model, data)
    for side in ("left", "right"):
        assert abs(data.site(f"{side}_foot_center").xpos[2]) < 0.001
    (folder / FILENAME).write_text(json.dumps(dict(pose, model_sha256="changed")))
    with pytest.raises(ValueError, match="model"):
        HardwareBuild.load(config, c)
