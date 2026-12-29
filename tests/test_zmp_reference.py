import unittest
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jp
import numpy as np

from wr2.locomotion.configs import load_training_config
from wr2.locomotion.train import _validate_training_zmp_reference
from wr2.locomotion.walking_env import expected_foot_contacts, expected_foot_heights
from wr2.reference.walk_zmp import WR2ZMPReference, periodic_foot_reference
from wr2.reference.zmp_validation import (
    create_reference_context,
    validate_zmp_reference,
)


class PaperPreflightTest(unittest.TestCase):
    def test_orientation_error_matches_column_cross_products(self):
        rng = np.random.default_rng(42)
        for _ in range(32):
            current, target = np.linalg.qr(rng.normal(size=(2, 3, 3)))[0]
            expected = 0.5 * sum(
                np.cross(current[:, i], target[:, i]) for i in range(3)
            )
            np.testing.assert_array_equal(
                WR2ZMPReference._orientation_error(current, target), expected
            )

    def test_pitch_preflight_reports_both_stages_and_rechecks_cached_geometry(self):
        config = load_training_config(
            Path(__file__).resolve().parents[1]
            / "wr2/locomotion/configs/ppo_walking_pitch10.yaml"
        )
        commands = np.array([[0.0, 0.0, 0.0], [0.0498362, 0.0, 0.0]])
        with (
            patch("wr2.reference.paper_walk.paper_command_grid", return_value=commands),
            patch("wr2.reference.paper_walk._TABLE_CACHE", {}),
            patch("builtins.print") as output,
        ):
            results = _validate_training_zmp_reference(config)
            self.assertTrue(all(r.passed for r in results))
            self.assertEqual(len(results), 2)
            lines = [call.args[0] for call in output.call_args_list]
            self.assertTrue(any("[Leg IK] 2/2" in line for line in lines))
            self.assertTrue(any("[Foot geometry] 2/2" in line for line in lines))
            output.reset_mock()
            self.assertEqual(_validate_training_zmp_reference(config), results)
            lines = [call.args[0] for call in output.call_args_list]
            self.assertFalse(any("[Leg IK]" in line for line in lines))
            self.assertTrue(any("[Foot geometry] 2/2" in line for line in lines))

    def test_brax_root_range_reuses_table_but_hip_limit_invalidates_it(self):
        from wr2.reference.paper_walk import PaperWalkReference
        from wr2.sim.robot import RobotDescription
        import mujoco

        robot = RobotDescription.load(include_local_calibration=False)
        model = mujoco.MjModel.from_xml_path(str(robot.directory / "scene_mjx.xml"))
        config = load_training_config(
            Path(__file__).resolve().parents[1]
            / "wr2/locomotion/configs/ppo_walking_pitch10.yaml"
        ).environment

        def build():
            return PaperWalkReference(
                model,
                keyframe_id=model.key("walk_home").id,
                actuator_names=robot.actuator_names,
                standing_pose_rad=robot.standing_pose_rad,
                config=config,
                control_dt=robot.control_period_s,
                normalization_scale=config.normalization_scale,
                command_vectors=[[0.05, 0, 0]],
            )

        with patch("wr2.reference.paper_walk._TABLE_CACHE", {}):
            original = build()
            model.jnt_range[model.jnt_limited == 0] = [-np.inf, np.inf]
            self.assertIs(build()._host, original._host)
            model.joint("left_hip_pitch").range[0] += 0.001
            self.assertIsNot(build()._host, original._host)


class ZMPReferenceValidationTest(unittest.TestCase):
    COMMANDS_M_S = (0.10, 0.15, 0.20)

    @classmethod
    def setUpClass(cls):
        cls.context = create_reference_context((*cls.COMMANDS_M_S, 0.25))

    def test_target_command_geometry_passes_reference_gate(self):
        for command in self.COMMANDS_M_S:
            with self.subTest(command=command):
                result = validate_zmp_reference(
                    self.context,
                    command,
                    samples=72,
                )
                self.assertTrue(result.passed, msg="\n".join(result.failures))
                self.assertLessEqual(result.worst_stance_bottom_z_m, 0.003)
                self.assertGreaterEqual(result.worst_swing_bottom_z_m, -0.002)
                self.assertGreaterEqual(result.minimum_zmp_support_margin_m, -0.0005)
                self.assertLessEqual(result.maximum_lipm_residual_m, 1e-6)

    def test_reference_gate_rejects_unqualified_quarter_meter_per_second(self):
        result = validate_zmp_reference(self.context, 0.25, samples=72)
        self.assertFalse(result.passed)
        self.assertGreater(result.worst_stance_bottom_z_m, 0.003)

    def test_ppo_preflight_covers_training_lookup_and_exact_eval_command(self):
        results = _validate_training_zmp_reference(load_training_config())
        commands = tuple(result.command_forward_m_s for result in results)
        np.testing.assert_allclose(
            commands,
            (0.05, 0.0625, 0.075, 0.0875, 0.10),
            atol=1e-9,
        )
        self.assertTrue(all(result.passed for result in results))

    def test_support_schedule_has_tb_style_double_support(self):
        expected = {
            0.0: (True, True),
            np.pi / 2.0: (False, True),
            np.pi: (True, True),
            3.0 * np.pi / 2.0: (True, False),
        }
        for phase, stance_expected in expected.items():
            with self.subTest(phase=phase):
                _, _, stance = periodic_foot_reference(
                    jp.asarray(phase),
                    0.15,
                    0.72,
                    0.04,
                    2.0,
                )
                np.testing.assert_array_equal(np.asarray(stance), stance_expected)

                expected_contact = expected_foot_contacts(
                    jp.asarray(phase),
                    jp.asarray(True),
                    2.0,
                )
                np.testing.assert_array_equal(
                    np.asarray(expected_contact),
                    stance_expected,
                )

    def test_reward_height_target_matches_tb_half_cycle_semantics(self):
        expected = {
            0.0: (0.0, 0.0),
            np.pi / 2.0: (0.04, 0.0),
            np.pi: (0.0, 0.0),
            3.0 * np.pi / 2.0: (0.0, 0.04),
        }
        for phase, height_expected in expected.items():
            with self.subTest(phase=phase):
                reward_height = expected_foot_heights(
                    jp.asarray(phase),
                    0.04,
                    jp.asarray(True),
                )
                np.testing.assert_allclose(
                    np.asarray(reward_height),
                    height_expected,
                    atol=1e-8,
                )

        standing = expected_foot_heights(
            jp.asarray(np.pi / 2.0),
            0.04,
            jp.asarray(False),
        )
        np.testing.assert_array_equal(np.asarray(standing), (0.0, 0.0))

    def test_stance_foot_is_stationary_in_world_x(self):
        command = 0.20
        cycle_time = 0.72
        first_phase = np.pi
        second_phase = np.pi + 0.1
        first_x, _, first_stance = periodic_foot_reference(
            jp.asarray(first_phase), command, cycle_time, 0.04, 2.0
        )
        second_x, _, second_stance = periodic_foot_reference(
            jp.asarray(second_phase), command, cycle_time, 0.04, 2.0
        )
        self.assertTrue(bool(np.asarray(first_stance)[0]))
        self.assertTrue(bool(np.asarray(second_stance)[0]))
        root_delta = command * cycle_time * (second_phase - first_phase) / (2.0 * np.pi)
        world_delta = root_delta + float(
            np.asarray(second_x)[0] - np.asarray(first_x)[0]
        )
        self.assertAlmostEqual(world_delta, 0.0, places=7)

    def test_periodic_foot_reference_is_continuous_at_cycle_boundary(self):
        before = periodic_foot_reference(
            jp.asarray(2.0 * np.pi - 1e-5),
            0.20,
            0.72,
            0.04,
            2.0,
        )
        after = periodic_foot_reference(
            jp.asarray(1e-5),
            0.20,
            0.72,
            0.04,
            2.0,
        )
        np.testing.assert_allclose(
            np.asarray(before[0]), np.asarray(after[0]), atol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(before[1]), np.asarray(after[1]), atol=1e-8
        )
        np.testing.assert_array_equal(np.asarray(before[2]), np.asarray(after[2]))


if __name__ == "__main__":
    unittest.main()
