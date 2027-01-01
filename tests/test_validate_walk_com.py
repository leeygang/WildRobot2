"""Checks for the offline walking mass-placement study."""

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")

study = pytest.importorskip("wr2.tools.validate_walk_com")


def _torso(child=""):
    return mj.MjModel.from_xml_string(f"""
        <mujoco>
          <worldbody>
            <body name="torso">
              <freejoint/>
              <inertial pos="-.012 0 .061" mass=".37"
                quat=".9 .1 .3 .2" diaginertia=".0011 .0009 .0005"/>
              {child}
            </body>
          </worldbody>
        </mujoco>""")


def test_parallel_axis_against_rigidly_attached_payload():
    # A second explicit welded body approximates a point mass independently.
    ref = _torso("""<body pos="-.060 .012 .045">
        <inertial pos="0 0 0" mass=".3683" diaginertia="1e-12 1e-12 1e-12"/>
        </body>""")
    combined = _torso()
    study.add_payload(combined, 0.3683, np.array([-0.060, 0.012, 0.045]))
    mj.mj_setConst(combined, mj.MjData(combined))
    frames = []
    for model in (combined, ref):
        data = mj.MjData(model)
        data.qpos[3:7] = np.array([0.8, 0.1, 0.2, 0.3]) / np.sqrt(0.78)
        data.qvel[:] = [0.1, 0.2, -0.1, 0.6, -0.4, 0.8]
        mj.mj_forward(model, data)
        frames.append(data)
    a, b = frames
    np.testing.assert_allclose(a.subtree_com[1], b.subtree_com[1], atol=1e-10)
    for v in np.eye(6):
        u, w = np.empty(6), np.empty(6)
        mj.mj_mulM(combined, a, u, v)
        mj.mj_mulM(ref, b, w, v)
        np.testing.assert_allclose(u, w, atol=1e-10)
    np.testing.assert_allclose(a.qfrc_bias, b.qfrc_bias, atol=1e-10)


def test_pitch_error_separates_static_offset_and_dynamics():
    # The recorded frame order is time, roll, pitch. Simulation uses time, pitch, roll.
    imu = np.array([[0, 2, 4], [0.5, 3, -5], [1, 2, -1]])
    trace = np.array([[0, 7, 2, 0], [0.5, -2, 3, 0.5], [1, 2, 2, 1]])
    result = study.metrics(trace, imu, [(0, np.array([[0.25, 0.25], [0.75, 0.75]]))])
    assert result["cross_s"] == 0.5
    assert result["pitch_rmse_deg"] == 3
    assert result["relative_pitch_rmse_deg"] == 0
    assert result["roll_rmse_deg"] == 0
    assert result["joint_rmse_deg"] == 0


def test_negative_payload_rejected():
    with pytest.raises(ValueError, match="positive"):
        study.add_payload(_torso(), -0.1, np.zeros(3))
