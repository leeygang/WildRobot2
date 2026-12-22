"""Run the interactive calibration wizard on a Git-pinned Pi checkout."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess

from wr2.agents.bno085_test_loop import (
    LoopError,
    Remote,
    digest,
    git,
    publish_revision,
    write_json,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "pyproject.toml",
    "uv.lock",
    "wr2/tools/calibrate_icm45686.py",
    "wr2/tools/icm45686_fit.py",
    "wr2/tools/setup_imu.py",
    "wr2/tools/servo_setup.py",
    "wr2/tools/servo_zero.py",
    "wr2/sim/robot.py",
    "wr2/actuation/htd45h.py",
    "wr2/descriptions/wr2/motors.yml.example",
    "wr2/sensing/icm45686.py",
    "wr2/sensing/icm45686_imu.py",
    "wr2/sensing/imu.py",
    "wr2/agents/bno085_test_loop.py",
    "wr2/policies/walk.py",
)


def prepare_pi(remote, local, manifest):
    """Publish one pinned checkout shared by calibration and runtime checks."""
    sha = manifest["git_sha"]
    source = manifest["source"]
    branch = "imu-loop/icm-cal-" + sha[:12]
    facts = remote.preflight()
    if not all(facts.get(k) for k in ("git", "repository", "uv", "spi", "access")):
        raise LoopError("Pi Git, runtime or SPI prerequisites missing")
    local.mkdir(parents=True)
    write_json(local / "manifest.json", manifest)
    worktree = ROOT / ".worktrees" / "icm45686-calibration" / sha
    print(
        "Preparing the checkout on the Pi. Keep WR2 supported while you wait.",
        flush=True,
    )
    if not worktree.exists():
        git(ROOT, "worktree", "add", "-b", branch, str(worktree), sha)
    publish_revision(worktree, sha, branch, local / "git_push.log")
    if remote.prepare(str(source), branch, manifest) != sha:
        raise LoopError("Pi runtime revision differs from the Mac")


def run_wizard(
    host,
    *,
    restart=False,
    resume=False,
    dry_run=False,
    one_test=False,
    forward_only=False,
):
    if restart and (resume or one_test):
        raise ValueError("--restart cannot be combined with --resume or --one-test")
    remote = Remote(host=host)
    sha = git(ROOT, "rev-parse", "HEAD")
    if git(ROOT, "status", "--porcelain", "--", *SOURCES):
        raise LoopError("Commit changes to the calibration sources before deployment")
    root = Path(remote.repository)
    config = root / "wr2/descriptions/wr2/motors.yml"
    base = Path("results/imu/icm45686_calibration")
    source = root / base / "source" / sha
    session = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = root / base / session
    manifest = dict(
        git_sha=sha,
        source_hashes={name: digest(ROOT / name) for name in SOURCES},
        host=host,
        config=str(config),
        source=str(source),
        output=str(output),
        restart=restart,
        resume=resume,
        one_test=one_test,
        forward_only=forward_only,
    )
    if dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    print(
        f"Connecting to {remote.target}. Keep motor power off until prompted.",
        flush=True,
    )
    if one_test:
        print(
            "Support WR2 securely. At any servo prompt, type s to skip zeroing with motor power off.\n"
            "Enter moves the legs, waist and arms to zero. Neck and head are skipped."
        )
    local = ROOT / base / session
    prepare_pi(remote, local, manifest)
    pictures = (
        ("wr2_torso_level_reference.png",)
        if forward_only
        else (
            "wr2_basic_poses.png",
            "wr2_diagonal_poses.png",
            "wr2_torso_level_reference.png",
        )
    )
    print(
        "To see the pictures, run this in a second Terminal window on your Mac\n"
        + shlex.join(
            ["open", *(str(ROOT / "docs/hardware" / name) for name in pictures)]
        )
        + (
            ""
            if forward_only
            else "\nMatch the letter A–H in each diagonal prompt to its picture."
        ),
        flush=True,
    )
    args = [
        ".venv/bin/python",
        "-m",
        "wr2.tools.calibrate_icm45686",
        "verify-forward" if forward_only else "wizard",
        "--config",
        str(config),
        "--output",
        str(output),
    ]
    if restart:
        args.append("--restart")
    if resume:
        args.append("--resume")
    if one_test:
        args.append("--one-test")
    # Inherit the terminal for the physical level and directed-motion prompts.
    command = "cd " + shlex.quote(str(source)) + " && exec " + shlex.join(args)
    status = subprocess.run(
        ["ssh", *remote.options, "-t", remote.target, command]
    ).returncode
    if status in (0, 1, 130):
        runs = remote.python(
            "from pathlib import Path; import sys; "
            "print(' '.join(p.parent.name for p in Path(sys.argv[1]).glob('verify_*/summary.json')))",
            output,
        )
        for name in runs.split():
            if not name.startswith("verify_") or not name[7:].isdigit():
                raise LoopError("Unexpected verification folder")
            (local / name).mkdir()
            for artifact in ("summary.json", "samples.json"):
                remote.copy(
                    local / name / artifact,
                    str(output / name / artifact),
                    download=True,
                )
        if runs:
            print(f"Verification files saved to {local}")
    if one_test:
        return status
    if (
        status in (0, 1)
        and remote.python(
            "import sys; from pathlib import Path; print(int(Path(sys.argv[1]).is_file()))",
            output / "summary.json",
        )
        == "1"
    ):
        for name in ("summary.json", "samples.json"):
            remote.copy(local / name, str(output / name), download=True)
        print(f"Verification files saved to {local}")
    elif status == 0:
        raise LoopError("Pi exited successfully without a verification report")
    if forward_only:
        return status
    if status in (130, 255) or (status == 1 and (local / "summary.json").is_file()):
        print(
            "To continue from saved poses on this Pi, run on the Mac\n"
            + shlex.join(
                [
                    "uv",
                    "run",
                    "--directory",
                    str(ROOT),
                    "--extra",
                    "dev",
                    "python",
                    "-m",
                    "wr2.tools.calibrate_icm45686",
                    "wizard",
                    "--host",
                    host,
                    "--resume",
                ]
            )
        )
    return status
