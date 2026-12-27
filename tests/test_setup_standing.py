"""Check the standing pose contract without connecting to a robot."""

from copy import deepcopy
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from wr2.policies.bundle import PolicyBundle, file_sha256
from wr2.sim.real_world import HardwareBuild
from wr2.sim.robot import RobotDescription
from wr2.sim.standing_pose import FILENAME, pose_from_targets
from wr2.tools import qualify_stand, qualify_walk
from wr2.tools.icm45686_fit import level_correction
from wr2.tools.qualify_runtime import DEFAULT_BUNDLE


@pytest.mark.skipif(not DEFAULT_BUNDLE.exists(), reason="Local walking bundle required")
def test_compare_standing_uses_distinct_targets_and_whole_body_com():
    from wr2.tools.compare_standing import compare

    robot = RobotDescription.load(include_local_calibration=False)
    if robot.standing_pose_rad is None:
        pytest.skip("No saved pose")
    bundle = PolicyBundle.load(DEFAULT_BUNDLE)
    build = HardwareBuild.load(robot.directory / "motors.yml", bundle.contract)
    model, frames, rows = compare(bundle)
    assert [r["pose"] for r in rows] == ["Policy home", "Before tuning", "Saved stance"]
    for i, side in enumerate(("left", "right")):
        motor = next(
            m for m in build.boards[side + "_leg"] if m.name == side + "_hip_pitch"
        )
        j = bundle.contract.actuator_names.index(motor.name)
        unit = bundle.contract.command_resolution_rad
        assert rows[0]["hip_units"][i] == motor.units(
            bundle.contract.observation_home_rad[j], unit
        )
        assert rows[2]["hip_units"][i] == motor.units(robot.standing_pose_rad[j], unit)
        assert abs(rows[1]["hip_units"][i] - rows[0]["hip_units"][i]) == 22
    for data, row in zip(frames, rows, strict=True):
        assert row["left_N"] + row["right_N"] == pytest.approx(
            -model.opt.gravity[2] * model.body_mass.sum(), rel=0.01
        )
        assert row["com_x_mm"] == pytest.approx(1000 * data.subtree_com[0, 0], abs=0.2)
        assert row["rear_margin_mm"] + row["front_margin_mm"] == pytest.approx(
            120, abs=1
        )
        assert row["pitch_std_deg"] < 0.1


@pytest.mark.skipif(not DEFAULT_BUNDLE.exists(), reason="Local walking bundle required")
def test_walk_requires_verified_setup_matching_pose_and_parent(tmp_path):
    bundle = PolicyBundle.load(DEFAULT_BUNDLE)
    robot = RobotDescription.load(include_local_calibration=False)
    build = HardwareBuild.load(robot.directory / "motors.yml", bundle.contract)
    if build.standing_pose_rad is None:
        pytest.skip("No saved pose")
    first, setup = tmp_path / "01", tmp_path / "02"
    for folder in (first, setup):
        (folder / "bundle").mkdir(parents=True)
        (folder / "bundle/manifest.json").write_text(json.dumps(bundle.manifest))
        (folder / "motors.yml").write_text(yaml.safe_dump(build.config))
    base = dict(
        passed=True,
        completed=True,
        errors=[],
        pose_verified=True,
        command_trace_verified=True,
        all_torque_enabled=True,
        shutdown_complete=True,
        release_verified=True,
        delivery_session="prior",
    )
    stand = first / "stand.json"
    stand.write_text(json.dumps(base))
    report = dict(
        base,
        setup_stand=True,
        stand_session="01",
        stand_sha256=file_sha256(stand),
        stability={"passed": True},
        saved_pose=json.loads((robot.directory / FILENAME).read_text()),
    )
    path = setup / "standing_setup.json"
    path.write_text(json.dumps(report))
    with patch.object(qualify_stand, "assess") as assess:
        proof = qualify_walk.evidence(tmp_path, build, bundle)
        assert proof["stand_sha256"] == file_sha256(path)
        assert assess.call_count == 2 and assess.call_args.kwargs["setup_stand"]
        changed = replace(
            build, standing_pose_rad=(0.0,) * len(build.standing_pose_rad)
        )
        with pytest.raises(ValueError, match="stable setup"):
            qualify_walk.evidence(tmp_path, changed, bundle)
        path.write_text(json.dumps(dict(report, stand_sha256="wrong")))
        with pytest.raises(ValueError, match="standing evidence"):
            qualify_walk.evidence(tmp_path, build, bundle)
        path.write_text(json.dumps(dict(report, release_verified=False)))
        with pytest.raises(ValueError, match="verified release"):
            qualify_walk.evidence(tmp_path, build, bundle)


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
