"""Compare grounded WR2 standing targets in native MuJoCo. No robot connection."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wr2.policies.bundle import PolicyBundle
from wr2.policies.walk import torso_euler
from wr2.sim.real_world import HardwareBuild
from wr2.sim.robot import RobotDescription
from wr2.sim.standing_pose import grounded_qpos
from wr2.tools.qualify_runtime import DEFAULT_BUNDLE
from wr2.tools.qualify_stand import forward_stance


def poses(robot, c):
    # Neither the raw XML keyframe nor the new RobotDescription home is
    # the grounded home used by the original training run.
    build = HardwareBuild.load(robot.directory / "motors.yml", c)
    if build.standing_pose_rad is None:
        raise ValueError("Save a standing pose with wr2.tools.setup_standing first")
    unit = c.command_resolution_rad
    original = np.rint(np.asarray(c.observation_home_rad) / unit) * unit
    previous = original.copy()
    hips = forward_stance(replace(build, standing_pose_rad=None), c)["hips"]
    motors = {m.name: m for group in build.boards.values() for m in group}
    for name, info in hips.items():
        previous[c.actuator_names.index(name)] = motors[name].radians(
            info["target_units"], unit
        )
    for label, target in (
        ("Policy home", original),
        ("Before tuning", previous),
        ("Saved stance", np.asarray(build.standing_pose_rad)),
    ):
        units = [
            motors[name].units(target[c.actuator_names.index(name)], unit)
            for name in hips
        ]
        yield label, target, units


def measure(model, target, names):
    """Run a five-second free-base hold using the XML position actuators."""
    data = mj.MjData(model)
    data.qpos[:] = grounded_qpos(model, model.key("walk_home").id, names, target)
    data.ctrl[:] = target
    ids = [model.geom(side + "_foot_collision").id for side in ("left", "right")]
    floor = model.geom("floor").id
    sites = [model.site(side + "_foot_center").id for side in ("left", "right")]
    hz = round(1 / model.opt.timestep)
    mj.mj_step(model, data, nstep=4 * hz)
    samples = []
    for _ in range(hz):
        mj.mj_step(model, data)
        # mj_step leaves Cartesian positions at the pre-integration time.
        mj.mj_forward(model, data)
        mid = data.site_xpos[sites].mean(axis=0)
        com = data.body("torso").subtree_com
        force = np.zeros(2)
        contact_x = []
        for i, contact in enumerate(data.contact):
            a, b = contact.geom
            if floor not in (a, b):
                continue
            foot, sign = (b, 1) if a == floor else (a, -1)
            if foot not in ids:
                continue
            wrench = np.zeros(6)
            mj.mj_contactForce(model, data, i, wrench)
            vertical = sign * (wrench[:3] @ contact.frame.reshape(3, 3))[2]
            if vertical > 0:
                force[ids.index(foot)] += vertical
                contact_x.append(contact.pos[0])
        if not contact_x or min(force) <= 0:
            raise RuntimeError("Lost two-foot support in the final second of the hold")
        roll, pitch, _ = np.degrees(torso_euler(data.body("torso").xquat))
        samples.append(
            [
                pitch,
                roll,
                1000 * (com[0] - mid[0]),
                1000 * com[2],
                1000 * (com[0] - min(contact_x)),
                1000 * (max(contact_x) - com[0]),
                *force,
            ]
        )
    keys = (
        "pitch_deg",
        "roll_deg",
        "com_x_mm",
        "com_height_mm",
        "rear_margin_mm",
        "front_margin_mm",
        "left_N",
        "right_N",
    )
    metrics = dict(zip(keys, np.mean(samples, axis=0).tolist(), strict=True))
    metrics["pitch_std_deg"] = float(np.std(samples, axis=0)[0])
    # Align the support midpoints for true-scale visual comparison.
    data.qpos[:2] -= mid[:2]
    mj.mj_forward(model, data)
    return data, metrics


def compare(bundle):
    robot = RobotDescription.load(include_local_calibration=False)
    c = bundle.contract
    model = mj.MjModel.from_xml_path(str(robot.directory / "scene.xml"))
    if tuple(model.actuator(i).name for i in range(model.nu)) != c.actuator_names:
        raise ValueError("MuJoCo and policy actuator order differ")
    physics = json.loads((bundle.root / "run_config.json").read_text())["physics"]
    model.opt.iterations = physics["solver_iterations"]
    model.opt.ls_iterations = physics["line_search_iterations"]
    frames, rows = [], []
    for label, target, units in poses(robot, c):
        data, values = measure(model, target, c.actuator_names)
        frames.append(data)
        rows.append(dict(pose=label, hip_units=units, **values))
    return model, frames, rows


def render(model, frames, rows, path):
    """Matched orthographic views. World +X points right, +Z points up."""
    from functools import lru_cache

    @lru_cache
    def font(size, bold=False):
        for face in ("Arial Bold.ttf" if bold else "Arial.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(face, size)
            except OSError:
                pass
        return ImageFont.load_default(size=size)

    width, height, scale = 480, 700, 700 / 0.54
    fg, muted, gold, mint = "#f2f5fb", "#b0bfce", "#ffce73", "#55e3ce"
    canvas = Image.new("RGB", (1560, 1196), "#0d1926")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, value, size=24, color=fg, bold=False, anchor="la"):
        draw.text((x, y), value, fill=color, font=font(size, bold), anchor=anchor)

    text(42, 30, "WR2    /    Standing pose comparison", 42, bold=True)
    text(
        44,
        92,
        "MuJoCo    •    5 s hold    •    Final-second means    •    Facing right",
        23,
        muted,
    )
    text(1516, 41, "WHOLE-BODY COM", 21, mint, True, "ra")
    text(1516, 81, "TORSO AXIS", 21, gold, True, "ra")
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    model.vis.global_.orthographic = 1
    model.vis.global_.fovy = height / scale
    opt = mj.MjvOption()
    opt.geomgroup[0] = opt.geomgroup[3] = 0
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [0, 0, 0.247]
    cam.distance, cam.azimuth, cam.elevation = 0.8, 90, 0
    with mj.Renderer(model, height=height, width=width) as renderer:
        for i, (data, row) in enumerate(zip(frames, rows, strict=True)):
            x, y = 36 + i * 502, 245
            mid = x + width / 2
            floor = y + height / 2 + cam.lookat[2] * scale
            draw.rounded_rectangle((x, 145, x + width, 1125), radius=20, fill="#16293a")
            text(x + 24, 170, row["pose"], 32, bold=True)
            text(
                x + 24, 214, "Hip targets  %d / %d" % tuple(row["hip_units"]), 22, muted
            )
            renderer.update_scene(data, camera=cam, scene_option=opt)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
            pixels = renderer.render()
            alpha = Image.fromarray(np.any(pixels != 0, axis=-1).astype("uint8") * 255)
            canvas.paste(Image.fromarray(pixels), (x, y), alpha)
            draw.line((x + 30, floor, x + width - 30, floor), fill="#758ca3", width=2)
            draw.line((mid, floor - 12, mid, floor + 12), fill=fg, width=3)
            com = data.body("torso").subtree_com
            cx, cy = mid + scale * com[0], floor - scale * com[2]
            for top in range(int(cy), int(floor), 13):
                draw.line((cx, top, cx, min(top + 7, floor)), fill=mint, width=3)
            draw.ellipse(
                (cx - 10, cy - 10, cx + 10, cy + 10),
                fill=mint,
                outline="#122533",
                width=3,
            )
            draw.ellipse((cx - 6, floor - 6, cx + 6, floor + 6), fill=mint)
            torso = data.body("torso")
            tx, ty = mid + scale * torso.xpos[0], floor - scale * torso.xpos[2]
            for top in range(int(ty - 230), int(ty), 12):
                draw.line((tx, top, tx, top + 6), fill=fg, width=2)
            axis = torso.xmat.reshape(3, 3)[:, 2]
            draw.line(
                (tx, ty, tx + 230 * axis[0], ty - 230 * axis[2]), fill=gold, width=5
            )
            draw.ellipse((tx - 6, ty - 6, tx + 6, ty + 6), fill=gold)
            for n, (name, value, color) in enumerate(
                (
                    ("Torso pitch", f"{row['pitch_deg']:+.2f}°", gold),
                    ("COM from midfoot", f"{row['com_x_mm']:+.1f} mm", mint),
                    ("Rear contact margin", f"{row['rear_margin_mm']:.1f} mm", fg),
                    (
                        "Left / right load",
                        f"{row['left_N']:.2f} / {row['right_N']:.2f} N",
                        fg,
                    ),
                )
            ):
                text(x + 24, 955 + 40 * n, name, 22, muted)
                text(x + width - 24, 953 + 40 * n, value, 24, color, True, "ra")
    text(
        40,
        1147,
        "White tick = midpoint between foot centers. Negative COM offset is toward the heels. No harness or walking forces.",
        21,
        muted,
    )
    canvas.save(path)


def view(model, frames, rows):
    import mujoco.viewer

    selected = [0]

    def key(code):
        if code in (49, 50, 51):
            selected[0] = code - 49

    data = mj.MjData(model)
    with mujoco.viewer.launch_passive(model, data, key_callback=key) as viewer:
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 90, -5, 0.77
        viewer.cam.lookat[:] = [0, 0, 0.24]
        viewer.opt.geomgroup[3] = 0
        shown = None
        while viewer.is_running():
            if selected[0] != shown:
                shown = selected[0]
                data.qpos[:] = frames[shown].qpos
                mj.mj_forward(model, data)
                print(f"{shown + 1}  {rows[shown]['pose']}", flush=True)
            viewer.sync()
            time.sleep(0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument(
        "--output", type=Path, default=Path("results/runtime/standing_comparison")
    )
    parser.add_argument(
        "--view",
        action="store_true",
        help="Open the 3D viewer. Switch poses with 1, 2, 3. Use mjpython on Mac.",
    )
    args = parser.parse_args()
    model, frames, rows = compare(PolicyBundle.load(args.bundle))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    for i, row in enumerate(rows, 1):
        print(
            f"{i}  {row['pose']:15} hips {row['hip_units']}  pitch {row['pitch_deg']:+.2f}°  COM {row['com_x_mm']:+.1f} mm  rear margin {row['rear_margin_mm']:.1f} mm"
        )
    if args.view:
        view(model, frames, rows)
    else:
        path = args.output / "comparison.png"
        render(model, frames, rows, path)
        print(f"Saved {path.resolve()}")


if __name__ == "__main__":
    main()
