"""Exercise the attended Mac launcher in a pseudo-terminal without robot access."""

import errno
import hashlib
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


def test_walk_deployment_and_review_pin_the_same_candidate():
    from scripts import rust_linux
    from wr2.tools import assess_rust_walk

    launcher = (ROOT / "scripts/qualify_rust_walk.sh").read_text()
    deploy = (ROOT / "scripts/deploy_wrdev.sh").read_text()
    runtime = (ROOT / "runtime/src/robot/supported.rs").read_text()
    assert rust_linux.MANIFEST == assess_rust_walk.MANIFEST
    assert assess_rust_walk.REVIEWED_REFERENCES[rust_linux.MANIFEST] in launcher
    assert len(set(assess_rust_walk.REVIEWED_REFERENCES.values())) == len(
        assess_rust_walk.REVIEWED_REFERENCES
    )
    for source in (launcher, deploy, runtime):
        assert rust_linux.MANIFEST in source
    for source in (launcher, deploy, (ROOT / "scripts/qualify_rust_delivery.sh").read_text()):
        assert str(rust_linux.BUNDLE.relative_to(ROOT)) in source


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def run(tmp_path):
    # Keep all files and remote checks inside the fixture. No real SSH, SCP or motors.
    home = tmp_path / "pi"
    build = home / BUILD
    inputs = tmp_path / "wr2/descriptions/wr2"
    actor = tmp_path / "results/validation/wr2_recovery_200m_review"
    manifest = hashlib.sha256(b"actor").hexdigest()
    reference = hashlib.sha256(b"sim").hexdigest()
    binary = hashlib.sha256(b"binary").hexdigest()
    for name, val in {
        inputs / "standing_pose.json": "home",
        actor / "clearance_bundle/manifest.json": "actor",
        actor / "clearance_normal_1.npz": "sim",
        build / "session/standing_pose.json": "home",
        build / "bundle/manifest.json": "actor",
        build / "runtime/target/release/wr2": "binary",
        home / "projects/WildRobot2/wr2/descriptions/wr2/motors.yml": "motors",
        tmp_path / "onnxruntime.py": "",
        tmp_path / "wr2/__init__.py": "",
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
    write(
        tmp_path / "scripts/qualify_rust_delivery.sh",
        '[[ "$*" == "--walk-bundle" ]] || exit 2\necho delivery >> stages\n',
    )
    # Execute the launcher's real file probe against the simulated Pi directory.
    stubs = r"""
ssh() {
    local cmd=${!#}
    if [[ $1 == -T ]]; then
        [[ $FAIL != ssh ]] || return 255
        /bin/sh -c "${cmd//\/home\/leeygang/$HOME}"
    elif [[ $cmd == *'qualify walk --read-only --tempo normal'* ]]; then
        /bin/sh -n -c "$cmd" || return 2
        [[ $cmd == *'--log "$run/ticks.jsonl"'* && $cmd != *'--armed'* &&
           $cmd != *'supported-walk'* && $cmd != *'replay --bundle'* ]] || return 2
        echo 'Pi results: read_only'
        echo read_only >> stages
        [[ $FAIL != read_only ]]
    else
        [[ $cmd == *"supported-walk --armed --bundle"* && $cmd != *"delivery"* ]] || return 2
        [[ $cmd == *'replay --bundle'* && $cmd == *'motors.yml'* ]] || return 2
        echo 'Pi results: walk'
        if [[ $FAIL == cancel ]]; then
            echo 'No arming attempted. Walk cancelled.'
            return 1
        fi
        echo walk >> stages
        echo 'All 19 servos verified torque OFF'
        [[ $FAIL != walk ]]
    fi
}
scp() {
    if [[ ${!#} == */read_only_*/traces ]]; then
        mkdir -p "${!#}"
        echo '{"event":"start","read_only":true}' > "${!#}/ticks.jsonl"
    fi
}
"""
    source = (ROOT / "scripts/qualify_rust_walk.sh").read_text()
    source = source.replace("host=leeygang@wrdev.local", stubs + "\nhost=dummy.invalid")
    assert stubs in source and "wrdev.local" not in source
    source = source.replace(
        "f05214019682ff265dddf669b355a86f5f7a98d6d6a3e7512a918f7b4a5d0eb7", manifest
    )
    source = source.replace(
        "c315865d0da4258667443ebe74c49b97f19fa0622b5ab4fdeffbc662edbba844", reference
    )
    write(tmp_path / "scripts/qualify_rust_walk.sh", source)
    monitor = Path("scripts/walk_usb_snapshot.py")
    write(tmp_path / monitor, (ROOT / monitor).read_text())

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
                        pytest.fail("Launcher added an extra confirmation")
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
        ("first", ["linux", "deploy", "walk"]),
        ("unchanged", ["walk"]),
        ("calibration", ["walk"]),
        ("runtime", ["linux", "deploy", "walk"]),
        ("pose", ["linux", "deploy", "walk"]),
        ("missing_pi_build", ["linux", "deploy", "walk"]),
        ("stale_reports", ["walk"]),
    ],
)
def test_combined_stages(tmp_path, run, scenario, expected):
    pi = tmp_path / "pi"
    if scenario == "first":
        (tmp_path / "build/wrdev-walk/deploy.log").unlink()
    elif scenario == "calibration":
        write(pi / "projects/WildRobot2/wr2/descriptions/wr2/motors.yml", "changed")
    elif scenario == "runtime":
        write(pi / BUILD / "runtime/target/release/wr2", "changed")
    elif scenario == "pose":
        write(pi / BUILD / "session/standing_pose.json", "changed")
    elif scenario == "missing_pi_build":
        (pi / BUILD).rename(pi / "archived")
    elif scenario == "stale_reports":
        write(tmp_path / BASE / DELIVERY / "traces/delivery.json", "")
        write(tmp_path / BASE / WALK / "summary.json", '{"passed":false}')
    code, stages, output = run()
    assert (code, stages) == (0, expected), output
    assert "Servo power ON, torque OFF" in output
    assert "power OFF" not in output and "review" in output.splitlines()
    assert not list((tmp_path / BASE).glob("walk_*/delivery-proof"))


def test_explicit_delivery_stays_separate(run):
    code, stages, output = run(mode="--delivery")
    assert (code, stages) == (0, ["delivery"]), output


def test_standalone_walk_does_not_auto_deploy_or_move_fixture(run):
    code, stages, output = run(mode="--walk")
    assert (code, stages) == (0, ["walk"]), output


@pytest.mark.parametrize("failure", ["", "read_only"])
def test_read_only_always_collects_and_never_arms(tmp_path, run, failure):
    code, stages, output = run(fail=failure, mode="--read-only")
    assert stages == ["read_only"] and (code == 0) == (not failure), output
    assert list((tmp_path / BASE).glob("read_only_*/traces/ticks.jsonl"))
    assert not list((tmp_path / BASE).glob("walk_*"))
    assert "No release confirmation" not in output and "WALK prompt" not in output


def test_read_only_missing_build_cannot_trigger_deploy(tmp_path, run):
    (tmp_path / "build/wrdev-walk/deploy.log").unlink()
    code, stages, output = run(mode="--read-only")
    assert code != 0 and not stages, output


@pytest.mark.parametrize("fail", ["linux", "deploy", "ssh", "walk", "cancel"])
def test_no_fallthrough_or_retry(tmp_path, run, fail):
    if fail in ("linux", "deploy"):
        (tmp_path / "build/wrdev-walk/deploy.log").unlink()
    code, stages, output = run(fail)
    assert code != 0, output
    if fail == "linux":
        assert stages == ["linux"]
    assert stages.count("walk") == int(fail == "walk"), output
    assert "delivery" not in stages
    if fail == "cancel":
        assert "review" not in output.splitlines()
        assert "No release confirmation" not in output


def test_launcher_uses_attended_terminal_with_no_extra_prompt():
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
    assert walk.index('answer.trim() != "WALK"') < walk.index("Real::connect(")
    assert "walk_preflight" not in walk and "delivery.json" not in walk
    assert walk.index("real.buses.require_ready()?") < walk.index(
        "real.walk_ready = true"
    )
