"""Exercise the attended Mac launcher in a pseudo-terminal without robot access."""

import errno
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
BUILD = "projects/WildRobot2/results/runtime/rust/build.stub"
BASE = "results/runtime/rust_walk"
DELIVERY = "delivery_20260101_010101"
WALK = "walk_20260101_010102"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def run(tmp_path):
    # Keep all files and remote checks inside the fixture. No real SSH, SCP or motors.
    home = tmp_path / "pi"
    build = home / BUILD
    inputs = tmp_path / "wr2/descriptions/wr2"
    actor = tmp_path / "results/validation/wr2_pitch10_phase_200m_review"
    manifest = hashlib.sha256(b"actor").hexdigest()
    reference = hashlib.sha256(b"sim").hexdigest()
    binary = hashlib.sha256(b"binary").hexdigest()
    for name, val in {
        inputs / "standing_pose.json": "home",
        actor / "best_bundle/manifest.json": "actor",
        actor / "pitch_best_normal_1.npz": "sim",
        build / "session/standing_pose.json": "home",
        build / "bundle/manifest.json": "actor",
        build / "runtime/target/release/wr2": "binary",
        home / "projects/WildRobot2/wr2/descriptions/wr2/motors.yml": "motors",
        tmp_path / "onnxruntime.py": "",
        tmp_path / "wr2/__init__.py": "",
        tmp_path
        / "wr2/tools/assess_rust_delivery.py": 'import os, sys\nsys.exit(int(os.environ["FAIL"] == "verify"))',
        tmp_path / "wr2/tools/assess_rust_walk.py": 'print("review")',
    }.items():
        write(name, val)
    (build / "runtime/target/release/wr2").chmod(0o700)
    for prefix in [tmp_path, home / "projects/WildRobot2"]:
        py = prefix / ".venv/bin/python"
        py.parent.mkdir(parents=True)
        py.symlink_to(sys.executable)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "wr2"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "base",
        ],
        cwd=tmp_path,
        check=True,
    )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()
    write(build / "REVISION", revision)
    log = (
        f"Building {revision} on wrdev\n{binary}  /home/leeygang/{BUILD}/runtime/target/release/wr2\n"
        f"Python reference /home/leeygang/projects/WildRobot2/.venv/bin/python\n"
        f"WR2 BUILD AND TESTS PASSED in /home/leeygang/{BUILD}\n"
    )
    write(tmp_path / "build/wrdev-walk/deploy.log", log)
    write(tmp_path / "stub.log", log)
    write(
        tmp_path / "scripts/rust_linux.py",
        """
import os, sys
with open("stages", "a") as out:
    print("linux",file=out)
sys.exit(int(os.environ["FAIL"] == "linux"))
""",
    )
    write(
        tmp_path / "scripts/deploy_wrdev.sh",
        """
[[ "$*" == "--walk --from-linux" ]] || exit 2
echo deploy >> stages
[[ $FAIL != deploy ]] || exit 1
cp stub.log build/wrdev-walk/deploy.log
""",
    )
    for folder in [
        build / DELIVERY,
        tmp_path / BASE / DELIVERY / "traces",
        tmp_path / "new_report",
    ]:
        for name, body in {
            "REVISION": revision,
            "hashes": binary + "  wr2",
            "bundle-manifest.json": "actor",
            "motors.yml": "motors",
            "delivery.json": "report",
            "summary.json": '{"passed":true,"release_verified":true}',
        }.items():
            write(folder / name, body)
    write(
        tmp_path / "scripts/qualify_rust_delivery.sh",
        f"""
echo delivery >> stages
[[ $FAIL != delivery ]] || exit 1
[[ $FAIL != no_report ]] || exit 0
mkdir -p {BASE}/delivery_20260101_010104
cp -R new_report {BASE}/delivery_20260101_010104/traces
""",
    )
    # Execute the launcher's real file probe against the simulated Pi directory.
    stubs = r"""
ssh() {
    local cmd=${!#}
    if [[ $1 == -T ]]; then
        [[ $FAIL != ssh ]] || return 255
        /bin/sh -c "${cmd//\/home\/leeygang/$HOME}"
    else
        echo walk >> stages
        echo 'Pi results: fixture'
        echo 'All 19 servos verified torque OFF'
        [[ $FAIL != walk ]]
    fi
}
scp() { :; }
"""
    source = (ROOT / "scripts/qualify_rust_walk.sh").read_text()
    source = source.replace("host=leeygang@wrdev.local", stubs + "\nhost=dummy.invalid")
    assert stubs in source and "wrdev.local" not in source
    source = source.replace(
        "4143e5c257d71d5eb2cead121e084be8be8232c415547a6efc4870ff378637d8", manifest
    )
    source = source.replace(
        "5e76b89e2f076ac753a0a582f779354b3e2962751c2d1ffd26e5939fcb894b97", reference
    )
    write(tmp_path / "scripts/qualify_rust_walk.sh", source)

    def invoke(fail="", mode="--run"):
        master, slave = pty.openpty()
        try:
            with subprocess.Popen(
                ["bash", "scripts/qualify_rust_walk.sh", mode],
                cwd=tmp_path,
                env=dict(os.environ, HOME=str(home), FAIL=fail, PYTHONPATH=""),
                stdin=slave,
                stdout=slave,
                stderr=subprocess.STDOUT,
            ) as proc:
                os.close(slave)
                slave = None
                output = ""
                while True:
                    if not select.select([master], [], [], 8)[0]:
                        proc.kill()
                        pytest.fail(output)
                    try:
                        chunk = os.read(master, 8192)
                    except OSError as exc:
                        if exc.errno == errno.EIO:
                            break
                        raise
                    if not chunk:
                        break
                    output += chunk.decode()
                    if "Type CHECKED" in output:
                        proc.kill()
                        pytest.fail("Launcher blocked automatic preflight")
        finally:
            os.close(master)
            if slave is not None:
                os.close(slave)
        record = tmp_path / "stages"
        stages = record.read_text().splitlines() if record.exists() else []
        return proc.returncode, stages, output

    return invoke


@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("first", ["linux", "deploy", "delivery", "walk"]),
        ("unchanged", ["walk"]),
        ("first_delivery", ["delivery", "walk"]),
        ("calibration", ["delivery", "walk"]),
        ("runtime", ["linux", "deploy", "delivery", "walk"]),
        ("missing_pi_build", ["linux", "deploy", "delivery", "walk"]),
        ("previous_binary", ["delivery", "walk"]),
        ("unverified_delivery", ["delivery", "walk"]),
        ("missing_remote_report", ["delivery", "walk"]),
        ("failed_walk", ["delivery", "walk"]),
        ("incomplete_walk", ["delivery", "walk"]),
        ("operator_unverified", ["delivery", "walk"]),
        ("success", ["walk"]),
    ],
)
def test_combined_stages(tmp_path, run, scenario, expected):
    pi = tmp_path / "pi"
    if scenario == "first":
        (tmp_path / "build/wrdev-walk/deploy.log").unlink()
    if scenario in ("first", "first_delivery"):
        (tmp_path / BASE / DELIVERY).rename(tmp_path / "archived")
    elif scenario == "calibration":
        write(pi / "projects/WildRobot2/wr2/descriptions/wr2/motors.yml", "changed")
    elif scenario == "runtime":
        write(pi / BUILD / "runtime/target/release/wr2", "changed")
    elif scenario == "missing_pi_build":
        (pi / BUILD).rename(pi / "archived")
    elif scenario == "previous_binary":
        write(tmp_path / BASE / DELIVERY / "traces/hashes", "old binary")
    elif scenario == "unverified_delivery":
        write(
            tmp_path / BASE / DELIVERY / "traces/summary.json",
            '{"passed":true,"release_verified":false}',
        )
    elif scenario == "missing_remote_report":
        (pi / BUILD / DELIVERY / "delivery.json").unlink()
    elif scenario in (
        "failed_walk",
        "incomplete_walk",
        "operator_unverified",
        "success",
    ):
        folder = tmp_path / BASE / WALK
        write(
            folder / "summary.json",
            json.dumps(dict(passed=True, release_verified=scenario != "failed_walk")),
        )
        if scenario != "incomplete_walk":
            write(
                folder / "walk_review.json",
                json.dumps(
                    dict(
                        verdict="unverified"
                        if scenario == "operator_unverified"
                        else "passed",
                        operator_confirmed=scenario != "operator_unverified",
                    )
                ),
            )
    code, stages, output = run()
    assert (code, stages) == (0, expected), output
    assert "review" in output


def test_standalone_walk_does_not_auto_deploy_or_move_fixture(run):
    code, stages, output = run(mode="--walk")
    assert (code, stages) == (0, ["walk"]), output


@pytest.mark.parametrize(
    "fail", ["linux", "deploy", "delivery", "no_report", "verify", "ssh", "walk"]
)
def test_no_fallthrough_or_retry(tmp_path, run, fail):
    if fail in ("linux", "deploy", "delivery", "no_report"):
        (tmp_path / "build/wrdev-walk/deploy.log").unlink()
    code, stages, output = run(fail)
    assert code != 0, output
    if fail == "linux":
        assert stages == ["linux"]
    assert stages.count("walk") == int(fail == "walk"), output
    assert stages.count("delivery") == int(fail in ("delivery", "no_report")), output


def test_no_local_confirmation_before_preflight():
    for script in ("qualify_rust_delivery.sh", "qualify_rust_walk.sh"):
        source = (ROOT / "scripts" / script).read_text()
        assert "CHECKED" not in source
        assert "-t 0 && -t 1" in source


def test_delivery_countdown_keeps_walk_separate():
    delivery = (ROOT / "runtime/src/robot/delivery.rs").read_text()
    walk = (ROOT / "runtime/src/robot/supported.rs").read_text()
    assert "read_line" not in delivery and "Type ARM" not in delivery
    assert (
        delivery.index("self.countdown(&preview)?")
        < delivery.index(".current_plan(true)")
        < delivery.index("self.robot.buses.arm(plan.start)?")
    )
    assert 'answer.trim() == "WALK"' in walk
