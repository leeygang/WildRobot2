"""Invalid CAD exports must not replace the current training artifacts."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from wr2.tools.post_process import ROBOT_DIR, _compile_root, _replace_foot_collisions, build_model


class PostProcessTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.robot_dir = Path(self.temporary.name)
        self.raw_dir = self.robot_dir / "onshape_export"
        (self.raw_dir / "assets").mkdir(parents=True)
        (self.robot_dir / "assets").mkdir()
        for name in ("actuator_order.txt", "joints_properties.xml", "sensors.xml"):
            (self.robot_dir / name).write_bytes((ROBOT_DIR / name).read_bytes())
        self.root = ET.parse(ROBOT_DIR / "wr2.xml").getroot()
        for mesh in self.root.findall("asset/mesh"):
            (self.raw_dir / "assets" / mesh.get("file")).write_bytes(b"new mesh")
        (self.raw_dir / "scene.xml").write_bytes((ROBOT_DIR / "scene.xml").read_bytes())
        for name in ("wr2.xml", "scene.xml", "wr2_mjx.xml", "scene_mjx.xml"):
            (self.robot_dir / name).write_bytes(b"previous model")
        (self.robot_dir / "assets/htd_45h_1circle.stl").write_bytes(b"previous mesh")

    def assert_rejected_without_staging(self, exception, message):
        ET.ElementTree(self.root).write(self.raw_dir / "wr2.xml")
        before = {
            p.relative_to(self.robot_dir): p.read_bytes()
            for p in self.robot_dir.rglob("*")
            if p.is_file()
        }
        with self.assertRaisesRegex(exception, message):
            build_model(self.robot_dir)
        after = {
            p.relative_to(self.robot_dir): p.read_bytes()
            for p in self.robot_dir.rglob("*")
            if p.is_file()
        }
        self.assertEqual(before, after)

    def test_missing_leg_joint_does_not_copy_meshes(self):
        body = self.root.find(".//body[@name='left_upper_leg']")
        body.remove(body.find("joint[@name='left_hip_yaw']"))
        self.assert_rejected_without_staging(ValueError, "left_hip_yaw")

    def test_disconnected_free_body_does_not_copy_meshes(self):
        body = ET.SubElement(self.root.find("worldbody"), "body", name="detached_leg")
        ET.SubElement(body, "freejoint", name="detached_leg_freejoint")
        self.assert_rejected_without_staging(ValueError, "single.*torso_freejoint")

    def test_missing_leg_actuator_does_not_copy_meshes(self):
        actuator = self.root.find("actuator")
        actuator.remove(actuator.find("position[@name='left_hip_yaw']"))
        self.assert_rejected_without_staging(ValueError, "left_hip_yaw")

    def test_missing_raw_mesh_cannot_reuse_previous_asset(self):
        (self.raw_dir / "assets/htd_45h_1circle.stl").unlink()
        self.assert_rejected_without_staging(FileNotFoundError, "htd_45h_1circle.stl")


class FootMeshImportTest(unittest.TestCase):
    def test_configuration_suffix_preserves_foot_box_and_material(self):
        import numpy as np

        for name in ("foot", "foot__configuration_default", "foot__variant"):
            with self.subTest(mesh_name=name):
                root = ET.parse(ROBOT_DIR / "wr2.xml").getroot()
                mesh = next(
                    m for m in root.findall("asset/mesh")
                    if Path(m.get("file")).stem.split("__", 1)[0] == "foot"
                )
                old_name = mesh.get("name", Path(mesh.get("file")).stem)
                mesh.set("name", name)
                material = root.find(f"asset/material[@name='{old_name}_material']")
                material.set("name", f"{name}_material")
                for geom in root.findall(".//geom"):
                    if geom.get("mesh") == old_name:
                        geom.set("mesh", name)
                    if geom.get("material") == f"{old_name}_material":
                        geom.set("material", f"{name}_material")
                expected = {
                    side: root.find(f".//geom[@name='{side}_foot_collision']").attrib.copy()
                    for side in ("left", "right")
                }
                _replace_foot_collisions(root, ROBOT_DIR / "assets")
                _compile_root(root, ROBOT_DIR / "assets")
                for side in ("left", "right"):
                    box = root.find(f".//geom[@name='{side}_foot_collision']")
                    for field in ("pos", "size"):
                        np.testing.assert_allclose(
                            np.fromstring(box.get(field), sep=" "),
                            np.fromstring(expected[side][field], sep=" "),
                            atol=1e-8, rtol=0,
                        )
                    self.assertEqual(box.get("material"), f"{name}_material")


if __name__ == "__main__":
    unittest.main()
