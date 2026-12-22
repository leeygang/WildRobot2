"""Exercise real worktree publication against a local Git origin and a fake Pi."""

import json
from pathlib import Path
import shlex
import shutil
import subprocess
from types import SimpleNamespace

from wr2.tools import icm45686_remote as launcher


def test_remote_wizard_uses_pi_config_pins_git_and_reuses_worktree(
    tmp_path, monkeypatch
):
    repo, origin, pi = (tmp_path / name for name in ("mac", "origin.git", "pi"))
    repo.mkdir()
    for name in launcher.SOURCES:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(launcher.ROOT / name, path)
    launcher.git(repo, "init", "-q")
    launcher.git(repo, "config", "user.email", "imu@example.com")
    launcher.git(repo, "config", "user.name", "IMU test")
    launcher.git(repo, "add", ".")
    launcher.git(repo, "commit", "-qm", "Fixture")
    launcher.git(repo, "init", "--bare", "-q", str(origin))
    launcher.git(repo, "remote", "add", "origin", str(origin))
    sha = launcher.git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(launcher, "ROOT", repo)
    original_run = subprocess.run
    starts = []

    class Pi:
        repository = str(pi)
        target = "leeygang@wrdev.local"
        options = ["-o", "StrictHostKeyChecking=yes"]

        def preflight(self):
            return dict.fromkeys(("git", "repository", "uv", "spi", "access"), True)

        def prepare(self, source, branch, manifest):
            assert branch.startswith("imu-loop/icm-cal-")
            assert (
                launcher.git(origin, "rev-parse", "refs/heads/" + branch)
                == manifest["git_sha"]
                == sha
            )
            assert Path(source).name == sha
            return sha

        def python(self, script, path):
            if "verify_*/summary.json" in script:
                return " ".join(
                    p.parent.name for p in Path(path).glob("verify_*/summary.json")
                )
            return str(int(Path(path).is_file()))

        def copy(self, local, remote, download):
            assert download
            shutil.copyfile(remote, local)

    def run(command, **options):
        if command[0] != "ssh":
            return original_run(command, **options)
        assert command[-3:-1] == ["-t", Pi.target]
        tokens = shlex.split(command[-1])
        assert tokens[0] == "cd" and tokens[1].endswith(sha)
        assert tokens[2:7] == [
            "&&",
            "exec",
            ".venv/bin/python",
            "-m",
            "wr2.tools.calibrate_icm45686",
        ]
        assert tokens[tokens.index("--config") + 1] == str(
            pi / "wr2/descriptions/wr2/motors.yml"
        )
        output = Path(tokens[tokens.index("--output") + 1])
        starts.append(output)
        if tokens[7] == "verify-forward":
            assert "--one-test" not in tokens and "--resume" not in tokens
            output.mkdir(parents=True)
            (output / "summary.json").write_text('{"check": "forward", "passed": true}')
            (output / "samples.json").write_text("[]")
            return SimpleNamespace(returncode=0)
        assert tokens[7] == "wizard"
        if "--one-test" in tokens:
            assert "--restart" not in tokens
            if "--resume" in tokens:
                for index in (1, 2):
                    run = output / f"verify_{index:03d}"
                    run.mkdir(parents=True)
                    (run / "summary.json").write_text(
                        json.dumps({"passed": index == 2})
                    )
                    (run / "samples.json").write_text("[]")
            return SimpleNamespace(returncode=0)
        if len(starts) == 1:
            assert "--resume" not in tokens
            return SimpleNamespace(returncode=130)
        assert "--resume" in tokens and "--restart" not in tokens
        output.mkdir(parents=True)
        (output / "summary.json").write_text(json.dumps({"passed": True}))
        (output / "samples.json").write_text("[]")
        for index, axis in enumerate(("forward", "left-right"), 1):
            check = output / f"verify_{index:03d}"
            check.mkdir()
            (check / "summary.json").write_text(
                json.dumps({"check": axis, "passed": True})
            )
            (check / "samples.json").write_text("[]")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher, "Remote", lambda host: Pi())
    monkeypatch.setattr(launcher.subprocess, "run", run)
    assert launcher.run_wizard("wrdev.local", dry_run=True) == 0
    assert not starts and not (repo / "results").exists()
    assert launcher.run_wizard("wrdev.local") == 130
    assert launcher.run_wizard("wrdev.local", resume=True) == 0
    assert len(starts) == 2 and starts[0] != starts[1]
    result = repo / starts[1].relative_to(pi)
    assert json.loads((result / "manifest.json").read_text())["resume"] is True
    assert json.loads((result / "summary.json").read_text())["passed"]
    assert (result / "samples.json").exists()
    for index, axis in enumerate(("forward", "left-right"), 1):
        check = result / f"verify_{index:03d}"
        assert json.loads((check / "summary.json").read_text())["check"] == axis
        assert (check / "samples.json").is_file()
    # Quitting the menu without running verification is successful.
    assert launcher.run_wizard("wrdev.local", one_test=True) == 0
    assert launcher.run_wizard("wrdev.local", one_test=True, resume=True) == 0
    menu = repo / starts[-1].relative_to(pi)
    assert json.loads((menu / "manifest.json").read_text())["one_test"]
    for index in (1, 2):
        run = menu / f"verify_{index:03d}"
        assert json.loads((run / "summary.json").read_text())["passed"] is (index == 2)
        assert (run / "samples.json").is_file()
    assert launcher.run_wizard("wrdev.local", forward_only=True) == 0
    forward = repo / starts[-1].relative_to(pi)
    assert json.loads((forward / "summary.json").read_text())["check"] == "forward"
    assert launcher.git(repo, "rev-parse", "HEAD") == sha
