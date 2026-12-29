"""Cross-check the Rust runner against the Python reference without opening hardware."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import onnxruntime

from wr2.policies.bundle import OnnxPolicy, PolicyBundle
from wr2.policies.run_policy import MockBackend, SessionLog, run_trial
from wr2.policies.walk import WalkPolicy
from wr2.sim.interface import RobotObservation
from wr2.sim.real_world import HardwareBuild
from wr2.tools.qualify_walk import TrialPolicy, trial_step


def check_preview(path, policy, hardware):
    ticks = [
        r
        for r in map(json.loads, path.read_text().splitlines())
        if r["event"] == "tick"
    ]
    assert len(ticks) == 365
    policy.reset()
    previous = policy.previous_target
    for i, tick in enumerate(ticks):
        phase, index = (
            ("walk", i)
            if i < 240
            else ("return_stand", i - 240)
            if i < 265
            else ("hold_stand", i - 265)
        )
        assert tick["state"] == phase
        obs = RobotObservation(
            tick["observation_time_s"],
            *(
                np.asarray(tick[k], dtype=np.float32)
                for k in (
                    "joint_position_rad",
                    "joint_velocity_rad_s",
                    "torso_quat_wxyz",
                    "gyro_rad_s",
                )
            ),
        )
        np.testing.assert_array_equal(obs.joint_position_rad, previous)
        previous, expected = trial_step(policy, obs, phase, index)
        for key, value in expected.items():
            np.testing.assert_allclose(
                tick[key], value, rtol=0, atol=1e-5, err_msg=f"{phase} {index} {key}"
            )
        if hardware:
            c = policy.contract
            for board in hardware.boards.values():
                for motor in board:
                    j = c.actuator_names.index(motor.name)
                    assert tick["target_units"][j] == motor.safe_units(
                        previous[j],
                        c.command_resolution_rad,
                        c.lower_rad[j],
                        c.upper_rad[j],
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--hardware-config", type=Path)
    args = parser.parse_args()
    bundle = PolicyBundle.load(args.bundle)
    config = args.hardware_config
    hardware = HardwareBuild.load(config, bundle.contract) if config else None
    capi = Path(onnxruntime.__file__).parent / "capi"
    lib = next(
        p
        for p in capi.glob("libonnxruntime.*")
        if ".so" in p.name or ".dylib" in p.name
    )
    os.environ.setdefault("ORT_DYLIB_PATH", str(lib))

    def run(*cmd, root=args.bundle, failure=None):
        result = subprocess.run(
            [args.binary, *cmd, "--bundle", root], capture_output=True, text=True
        )
        if failure:
            assert result.returncode > 0 and failure in result.stderr, result
        else:
            assert result.returncode == 0, result
            print(result.stdout.strip())

    root = Path(__file__).resolve().parents[1] / "target" / "parity"
    # Own a fixed directory for this run. Never remove a pre-existing one.
    root.mkdir(parents=True, exist_ok=False)
    try:
        for delay in (0, 1):
            reference = root / f"python-{delay}.jsonl"
            log = SessionLog(reference, blocking=True)
            policy = WalkPolicy(
                bundle.contract, OnnxPolicy(bundle), action_delay_steps=delay
            )
            try:
                run_trial(
                    policy,
                    MockBackend(bundle.contract),
                    lambda _: (
                        (0.04, -0.01, 0.05), (0., 0., 0.), (0., 0., -0.25),
                        (0., 0., 0.), (0.04, 0., 0.)
                    )[policy.step_index // 15],
                    max_steps=75,
                    logger=log,
                    realtime=False,
                )
            finally:
                log.close()
            run("replay", "--session", reference)
            lines = reference.read_text().splitlines()
            header = json.loads(lines[0])
            header["contract"] = "wrong_layout"
            mismatched = root / f"wrong-layout-{delay}.jsonl"
            mismatched.write_text("\n".join([json.dumps(header), *lines[1:]]))
            run("replay", "--session", mismatched, failure="invalid recording")
            tick = json.loads(lines[-3])
            tick["action"][3] += 0.01
            lines[-3] = json.dumps(tick)
            reference.write_text("\n".join(lines))
            run("replay", "--session", reference, failure="action[3]")
        for tempo in ("normal", "half"):
            trial = root / f"{tempo}.jsonl"
            opts = ["--hardware-config", config] if config else []
            run("qualify", "walk", "--dry-run", "--tempo", tempo, "--log", trial, *opts)
            policy = TrialPolicy(bundle.contract, OnnxPolicy(bundle), tempo=tempo)
            if hardware and hardware.standing_pose_rad:
                policy.standing_target = hardware.standing_pose_rad
            check_preview(trial, policy, hardware)
            run("replay", "--session", trial)
        stand = root / "stand.jsonl"
        run("run", "--dry-run", "--stand-only", "--max-steps", "5", "--log", stand)
        run("replay", "--session", stand)
        path = root / "trial.jsonl"
        run("run", "--dry-run", "--max-steps", "75", "--log", path)
        run("replay", "--session", path)
        before = path.read_bytes()
        run("run", "--dry-run", "--log", path, failure="File exists")
        assert path.read_bytes() == before
        run("run", failure="choose --dry-run")
        run(
            "run",
            "--armed",
            "--dry-run",
            "--hardware-config",
            root / "unused.yml",
            failure="cannot be used with",
        )
        run("run", "--dry-run", "--max-steps", "0", failure="trial length")
        run("run", "--dry-run", "--command", "nan", "0", "0", failure="command")
        run("run", "--dry-run", "--action-delay-steps", "2", failure="delay")
        bad = root / "bad"
        shutil.copytree(args.bundle, bad)
        (bad / "policy.onnx").write_bytes(b"bad")
        run("run", "--dry-run", root=bad, failure="checksum")
    finally:
        shutil.rmtree(root)
    print("Cross-language parity and rejection checks passed")


if __name__ == "__main__":
    main()
