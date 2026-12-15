import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from bno085_capture import make_capture
from wr2.agents import bno085_test_loop as loop
from wr2.sensing.bno085 import SpiSensor


REAL_CODING_DECISION = loop.coding_decision


def decision(action, value=None, reproducibility=False):
    return dict(action=action, recipe=value, summary="Source-grounded test review", evidence=["packets.jsonl"],
                hypothesis="The capture supports this next step", expected_outcome="The next test discriminates it",
                falsification_condition="The expected observation is absent", reference="WildRobot SPI / SH-2",
                reproducibility_check=reproducibility)


@pytest.fixture
def session(tmp_path, monkeypatch):
    worktree, root = tmp_path / "repo", tmp_path / "session"
    worktree.mkdir()
    root.mkdir()
    for name in loop.SOURCE_FILES:
        target = worktree / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(loop.REPO_ROOT / name, target)
    shutil.copyfile(loop.REPO_ROOT / ".gitignore", worktree / ".gitignore")
    loop.git(worktree, "init", "-q")
    loop.git(worktree, "config", "user.email", "imu-test@example.com")
    loop.git(worktree, "config", "user.name", "IMU test")
    loop.git(worktree, "add", ".")
    loop.git(worktree, "commit", "-qm", "Initial fixture")
    loop.git(worktree, "checkout", "-qb", "imu-loop/fixture")
    loop.checked(["git", "init", "--bare", "-q", str(tmp_path / "origin.git")])
    loop.git(worktree, "remote", "add", "origin", str(tmp_path / "origin.git"))
    state = dict(session_id="fixture", worktree=str(worktree), branch="imu-loop/fixture",
                 git_sha=loop.clean_sha(worktree), connection={}, remote_root="/remote/fixture",
                 attempts=[], max_attempts=3, max_seconds=1000., codex_path="codex",
                 codex_timeout_s=10.)
    loop.write_json(root / "acceptance.json", loop.ACCEPTANCE)
    def review(state, root, attempt, analysis):
        state.setdefault("agent_reviews", []).append(attempt.name)
        value = loop.read_json(attempt / "recipe.json")
        if analysis["passed"] and analysis.get("gpio_mode"):
            return decision("accept_result")
        if analysis["failure_code"] == "INTERRUPTED":
            return decision("run_test", loop.recipe("gpio", value["baudrate"], value["read_skip_bytes"]), True)
        if value["wake_mode"] == "gpio":
            return decision("run_test", loop.recipe("cs-only", value["baudrate"], value["read_skip_bytes"]))
        return decision("needs_hardware_action")
    monkeypatch.setattr(loop, "coding_decision", review)
    return root, state


class FakeRemote:
    """Durable remote jobs with real probe artifacts and injectable SSH failures."""

    def __init__(self, directory, failures=None, lost_reply=False, lost_download=False):
        self.directory, self.jobs = directory, {}
        self.failures = failures or {}
        self.lost_reply, self.lost_download = lost_reply, lost_download
        self.created, self.stops = 0, []

    def preflight(self):
        return dict(uv="uv", spi=True, access=True, fuser="fuser", machine="aarch64", repository=True, git=True)

    def prepare(self, source, branch, manifest):
        published = loop.checked(["git", "--git-dir", str(self.directory.parent / "origin.git"),
                                  "rev-parse", "refs/heads/" + branch])
        assert published == manifest["git_sha"]
        return published

    def launch(self, source, remote_attempt, local_attempt):
        if remote_attempt not in self.jobs:
            target = self.directory / local_attempt.name
            target.mkdir(parents=True)
            for name in ("manifest.json", "recipe.json"):
                shutil.copyfile(local_attempt / name, target / name)
            value = loop.read_json(target / "recipe.json")
            manifest = loop.read_json(target / "manifest.json")
            capture = target / "capture"
            make_capture(capture, loop.spi_profile(value), value["duration_s"], value["cycles"],
                         failure=self.failures.get(value["wake_mode"]))
            for name in ("summary.json", "packets.jsonl"):
                (capture / name).replace(target / name)
            (target / "probe.log").write_text("Fake Pi job; the actual protocol decoder is exercised")
            summary = loop.read_json(target / "summary.json")
            summary["driver_sha256"] = manifest["expected_capture"]["driver_sha256"]
            loop.write_json(target / "summary.json", summary)
            job = dict(status="completed", git_sha=manifest["git_sha"], session_id=manifest["session_id"],
                       attempt_id=manifest["attempt_id"], recipe=value, exit_code=0 if summary["passed"] else 1,
                       artifact_hashes={n: loop.digest(target / n) for n in loop.ARTIFACTS})
            self.jobs[remote_attempt] = target, job
            self.created += 1
        if self.lost_reply:
            self.lost_reply = False
            raise loop.LoopError("SSH disconnected after starting the job")

    def wait(self, remote_attempt, timeout):
        return copy.deepcopy(self.jobs[remote_attempt][1])

    def copy(self, local, remote_path, download=False):
        assert download
        remote_attempt, name = remote_path.rsplit("/", 1)
        if self.lost_download and name == "summary.json":
            self.lost_download = False
            raise loop.LoopError("SSH download interrupted")
        shutil.copyfile(self.jobs[remote_attempt][0] / name, local)

    def stop(self, remote_attempt):
        self.stops.append(remote_attempt)


def test_complete_campaign_confirms_same_revision_at_budget_boundary(session, tmp_path):
    root, state = session
    remote = FakeRemote(tmp_path / "pi")
    assert loop.run_session(root, state, remote) == 0
    assert state["status"] == "passed" and remote.created == 3
    assert [a["phase"] for a in state["attempts"]] == ["screen", "qualify", "confirm"]
    assert [a["recipe"]["duration_s"] for a in state["attempts"]] == [10, 10, 60]
    assert [a["recipe"]["cycles"] for a in state["attempts"]] == [1, 3, 3]
    assert state["qualified_commit"] == state["git_sha"]
    assert (root / "qualified_spi.yaml").exists()
    assert state["agent_reviews"] == ["0001", "0002", "0003"]
    assert all(loop.read_json(root / "attempts" / a["id"] / "deployment.json")["method"] == "git"
               for a in state["attempts"])


def test_probe_exit_one_is_collected_and_selects_cs_comparison(session, tmp_path):
    root, state = session
    state["max_attempts"] = 2
    remote = FakeRemote(tmp_path / "pi", {"gpio": "BNO085 did not acknowledge SPI wake",
                                         "cs-only": "BNO085 timed out enabling product ID"})
    assert loop.run_session(root, state, remote) == 3
    assert state["status"] == "needs_hardware_action"
    assert [a["recipe"]["wake_mode"] for a in state["attempts"]] == ["gpio", "cs-only"]
    assert loop.read_json(root / "attempts/0001/job.json")["exit_code"] == 1
    assert loop.read_json(root / "attempts/0002/analysis.json")["failure_code"] == "PRODUCT_ID"


@pytest.mark.parametrize("failure", ["lost_reply", "lost_download"])
def test_resume_adopts_existing_job_without_duplicate_execution(session, tmp_path, failure):
    root, state = session
    state["max_attempts"] = 1
    remote = FakeRemote(tmp_path / "pi", **{failure: True})
    assert loop.run_session(root, state, remote) == 4
    assert state["status"] == "infrastructure_error" and remote.created == 1
    resumed = loop.read_json(root / "state.json")
    assert loop.run_session(root, resumed, remote) == 2
    assert remote.created == 1 and resumed["attempts"][0]["status"] == "analyzed"
    assert resumed["agent_reviews"] == ["0001"]


def test_false_artifact_hash_cannot_reach_acceptance(session, tmp_path):
    root, state = session
    remote = FakeRemote(tmp_path / "pi")
    original = remote.wait
    def corrupt(path, timeout):
        job = original(path, timeout)
        job["artifact_hashes"]["packets.jsonl"] = "0" * 64
        return job
    remote.wait = corrupt
    assert loop.run_session(root, state, remote) == 4
    assert "hash mismatch" in state["error"] and remote.created == 1


def test_cs_only_pass_never_promotes_to_confirmation():
    value = loop.recipe("cs-only")
    state = dict(attempts=[])
    last = dict(recipe=value, phase="confirm", git_sha="a")
    assert loop.next_test(state, last, dict(passed=True, failure_code=None)) == ("agent", None)


def test_hardware_action_preserves_complete_failed_captures(session, tmp_path, monkeypatch):
    root, state = session
    remote = FakeRemote(tmp_path / "pi", {"gpio": "BNO085 did not acknowledge SPI wake",
                                         "cs-only": "BNO085 timed out enabling product ID"})
    original = loop.coding_decision
    def review(state, root, attempt, analysis):
        if attempt.name == "0001":
            return original(state, root, attempt, analysis)
        return decision("needs_hardware_action")
    monkeypatch.setattr(loop, "coding_decision", review)
    assert loop.run_session(root, state, remote) == 3
    assert state["status"] == "needs_hardware_action" and remote.created == 2
    assert (root / "attempts/0002/packets.jsonl").exists()


def test_completion_from_another_attempt_is_rejected(session, tmp_path):
    root, state = session
    remote = FakeRemote(tmp_path / "pi")
    original = remote.wait
    def wrong_attempt(path, timeout):
        job = original(path, timeout)
        job["attempt_id"] = "old-confirmation"
        return job
    remote.wait = wrong_attempt
    assert loop.run_session(root, state, remote) == 4
    assert "another attempt" in state["error"]


def test_resume_collects_stopped_job_then_starts_a_fresh_attempt(session, tmp_path):
    root, state = session
    state["max_attempts"] = 2
    remote = FakeRemote(tmp_path / "pi")
    original = remote.wait
    def stopped_first(path, timeout):
        job = original(path, timeout)
        if path.endswith("0001"):
            job["status"] = "stopped"
        return job
    remote.wait = stopped_first
    assert loop.run_session(root, state, remote) == 130
    assert state["status"] == "stopped" and remote.created == 1
    state["resume_requested"] = True
    state["user_observation_pending"] = True
    assert loop.run_session(root, state, remote) == 2
    assert remote.created == 2


def test_source_changes_invalidate_confirmation():
    value = loop.recipe(duration_s=60, cycles=3)
    last = dict(recipe=value, phase="confirm", git_sha="new")
    old = dict(recipe=loop.recipe(cycles=3), phase="qualify", git_sha="old", passed=True)
    with pytest.raises(loop.LoopError, match="matching validated"):
        loop.next_test(dict(attempts=[old, last]), last, dict(passed=True))


def test_frozen_acceptance_rejects_resume(session, monkeypatch):
    root, state = session
    state.update(status="infrastructure_error", error="SSH failed")
    loop.write_json(root / "state.json", state)
    loop.write_json(root / "acceptance.json", dict(loop.ACCEPTANCE, min_rate_hz=1))
    monkeypatch.setattr(loop, "session_root", lambda *a: root)
    assert loop.main(["resume", "--session-id", "fixture"]) == 4


def test_overlapping_mac_supervisors_are_refused(session, monkeypatch):
    root, state = session
    state["status"] = "infrastructure_error"
    loop.write_json(root / "state.json", state)
    monkeypatch.setattr(loop, "session_root", lambda *a: root)
    monkeypatch.setattr(loop.Remote, "preflight", lambda *a: pytest.fail("Unexpected remote operation"))
    with (root / ".supervisor.lock").open("a") as owner:
        loop.fcntl.flock(owner, loop.fcntl.LOCK_EX | loop.fcntl.LOCK_NB)
        assert loop.main(["resume", "--session-id", "fixture"]) == 4


def test_job_timeout_is_evidence_not_qualification(session, tmp_path):
    root, state = session
    remote = FakeRemote(tmp_path / "pi")
    local = root / "attempts/0001"
    local.mkdir(parents=True)
    value = loop.recipe()
    loop.write_json(local / "recipe.json", value)
    loop.write_json(local / "manifest.json", loop.manifest_for(
        Path(state["worktree"]), state["git_sha"], value, state["session_id"], "0001"))
    remote.launch("source", "/remote/fixture/attempts/0001", local)
    job = remote.wait("/remote/fixture/attempts/0001", 1)
    job.update(status="timed_out", exit_code=130)
    analysis = loop.collect(remote, "/remote/fixture/attempts/0001", local, job)
    assert not analysis["passed"] and analysis["failure_code"] == "JOB_TIMEOUT"


@pytest.mark.parametrize("change", [{"cs_pin": 7}, {"wake_mode": "fixed"}, {"baudrate": True},
                                    {"read_skip_bytes": 3}, {"duration_s": 200}, {"cycles": 2}])
def test_recipe_rejects_pin_changes_and_unbounded_values(change):
    value = loop.recipe()
    value.update(change)
    with pytest.raises(loop.LoopError, match="Unsupported"):
        loop.validate_recipe(value)


def test_two_users_share_device_lock_and_failed_claim_cannot_release_owner(tmp_path, monkeypatch):
    monkeypatch.setattr("wr2.sensing.bno085.tempfile.gettempdir", lambda: str(tmp_path))
    first, second, third = [SpiSensor(loop.SPI) for _ in range(3)]
    first.lock_device()
    with pytest.raises(RuntimeError, match="already in use"):
        second.lock_device()
    second.close()
    with pytest.raises(RuntimeError, match="already in use"):
        third.lock_device()
    first.close()
    third.lock_device()
    third.close()


def test_cleanup_failure_still_releases_owned_gpio_and_lock(tmp_path, monkeypatch):
    monkeypatch.setattr("wr2.sensing.bno085.tempfile.gettempdir", lambda: str(tmp_path))
    sensor = SpiSensor(loop.SPI)
    sensor.lock_device()
    calls = []
    def failed_close():
        raise RuntimeError("SPI close failed")
    sensor.spi = SimpleNamespace(close=failed_close)
    sensor.gpio = SimpleNamespace(cleanup=lambda pins: calls.append(pins))
    with pytest.raises(RuntimeError, match="SPI close"):
        sensor.close()
    assert calls == [[8, 17, 27, 25]] and sensor.device_lock is None


def test_remote_job_deadline_records_interruption_and_never_a_pass(tmp_path, monkeypatch):
    value = loop.recipe()
    manifest = loop.manifest_for(loop.REPO_ROOT, "a" * 40, value, "fixture", "0001")
    loop.write_json(tmp_path / "recipe.json", value)
    loop.write_json(tmp_path / "manifest.json", manifest)
    monkeypatch.setattr(loop.subprocess, "run", lambda *args, **kw: SimpleNamespace(returncode=1, stderr=""))
    monkeypatch.setattr(loop.importlib.metadata, "version", lambda name: "test")
    process = SimpleNamespace(returncode=None)
    process.poll = lambda: process.returncode
    process.wait = lambda: process.returncode
    monkeypatch.setattr(loop.subprocess, "Popen", lambda *args, **kw: process)
    monkeypatch.setattr(loop, "terminate", lambda p: setattr(p, "returncode", -9))
    times = iter([0, 1000])
    monkeypatch.setattr(loop.time, "monotonic", lambda: next(times))
    assert loop.remote_job(tmp_path) == 0
    job = loop.read_json(tmp_path / "job.json")
    assert job["status"] == "timed_out" and job["exit_code"] == -9
    assert "summary.json" not in job["artifact_hashes"]


def test_terminate_allows_child_finally_cleanup(tmp_path):
    script = ("import sys,time; from pathlib import Path\n"
              "try:\n print('ready',flush=True); time.sleep(60)\n"
              "finally:\n Path(sys.argv[1]).write_text('cleaned')\n")
    target = tmp_path / "cleaned"
    process = subprocess.Popen([sys.executable, "-c", script, str(target)],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               text=True, start_new_session=True)
    try:
        assert process.stdout.readline().strip() == "ready"
        loop.terminate(process)
        assert target.read_text() == "cleaned"
    finally:
        if process.poll() is None:
            loop.terminate(process)


@pytest.mark.parametrize("target", ["--evil", "host;touch x", "wrdev.local\nlocalhost"])
def test_ssh_target_validation_prevents_shell_injection(target):
    with pytest.raises(loop.LoopError):
        loop.Remote(host=target)


def test_repair_cannot_modify_frozen_probe_or_skip_regression(session, tmp_path):
    _, state = session
    root = Path(state["worktree"])
    before = state["git_sha"]
    (root / "wr2/sensing/bno085.py").write_text("# Bad repair\n")
    (root / "wr2/tools/probe_bno085.py").write_text("# Weakened probe\n")
    loop.git(root, "add", ".")
    loop.git(root, "commit", "-qm", "Invalid repair")
    with pytest.raises(loop.LoopError, match="only the driver"):
        loop.verify_patch(root, before, loop.clean_sha(root), tmp_path / "verification.log")


def test_dry_run_does_not_create_worktree_or_contact_pi(session, monkeypatch, capsys):
    _, state = session
    root = Path(state["worktree"])
    monkeypatch.setattr(loop, "REPO_ROOT", root)
    monkeypatch.setattr(loop.Remote, "python", lambda *a, **k: pytest.fail("Unexpected SSH"))
    assert loop.main(["run", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["git_sha"] == state["git_sha"]
    assert not (root / ".worktrees").exists()


class LocalRPC(loop.Remote):
    """Execute the actual SSH Python scripts locally, with a fake worker executable."""

    def python(self, script, *args, timeout=120):
        return loop.checked([sys.executable, "-c", script, *map(str, args)], timeout=timeout)

    def copy(self, local, remote, download=False):
        assert not download
        shutil.copyfile(local, remote)


def test_real_launch_reservation_survives_lost_response(tmp_path):
    source, local, target = [tmp_path / name for name in ("source", "local", "pi")]
    executable = source / ".venv/bin/python"
    executable.parent.mkdir(parents=True)
    local.mkdir()
    executable.write_text("#!/usr/bin/env python3\n"
        "import json,os,sys; from pathlib import Path\n"
        "p=Path(sys.argv[-1]); (p/'executions').open('a').write('1\\n')\n"
        "q=p/'job.json.tmp'; q.write_text(json.dumps(dict(status='completed',pid=os.getpid())))\n"
        "q.replace(p/'job.json')\n")
    executable.chmod(0o755)
    loop.write_json(local / "manifest.json", dict(git_sha="fixture", session_id="fixture", attempt_id="0001"))
    loop.write_json(local / "recipe.json", loop.recipe())
    remote = LocalRPC()
    original = remote.python
    def lost_reply(script, *args, **kwargs):
        output = original(script, *args, **kwargs)
        if "start_new_session=True" in script:
            raise loop.LoopError("Lost launch response")
        return output
    remote.python = lost_reply
    with pytest.raises(loop.LoopError, match="Lost launch"):
        remote.launch(str(source), str(target), local)
    remote.python = original
    remote.launch(str(source), str(target), local)
    assert remote.wait(str(target), 3)["status"] == "completed"
    assert (target / "executions").read_text() == "1\n"


def test_provisioned_revision_reuses_environment_without_retransfer(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "driver.py").write_text("fixture")
    executable = source / ".venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.touch()
    manifest = dict(git_sha="revision", source_hashes={"driver.py": loop.digest(source / "driver.py")})
    loop.write_json(source / "ready.json", manifest["source_hashes"])
    assert LocalRPC().prepare(str(source), "imu-loop/fixture", manifest) == "revision"


def test_failed_worker_launch_writes_terminal_identity(tmp_path):
    source, local, target = [tmp_path / name for name in ("source", "local", "pi")]
    source.mkdir()
    local.mkdir()
    loop.write_json(local / "manifest.json", dict(git_sha="fixture", session_id="fixture", attempt_id="0001"))
    loop.write_json(local / "recipe.json", loop.recipe())
    remote = LocalRPC()
    remote.launch(str(source), str(target), local)
    job = remote.wait(str(target), 2)
    assert job["status"] == "infrastructure_error" and job["attempt_id"] == "0001"
    assert "python" in job["error"]


def test_actual_preflight_script_reads_metadata_without_gpio(tmp_path):
    facts = LocalRPC(repository=str(tmp_path)).preflight()
    assert facts["repository"] is True and facts["machine"]
    assert type(facts["spi"]) is bool and type(facts["access"]) is bool
    assert facts["git"] is False


@pytest.mark.parametrize("responds,interrupt,startup,delay", [
    (True, False, "normal", 0), (False, False, "normal", 0), (False, True, "normal", 0),
    (False, False, "features", 0), (False, False, "product", 0), (False, False, "drain", 0),
    (False, False, "baseline", 0), (False, False, "gpio", 0),
    (True, False, "normal", .2), (True, False, "normal", .8),
])
def test_meter_holds_wake_low_without_spi_and_always_cleans_up(monkeypatch, capsys, responds, interrupt, startup, delay):
    from wr2.sensing import bno085
    clock = SimpleNamespace(now=0.)
    events = []
    class Sensor:
        def __init__(self, config):
            self.config, self.low = config, False
            self.gpio = SimpleNamespace(LOW=0, input=lambda pin: 0 if self.low else 1)
            self.spi = SimpleNamespace()
            clock.sensor = self
        def open(self):
            events.append("open")
            if startup == "gpio":
                self.gpio = self.spi = None
                raise OSError("GPIO setup failed")
            if startup == "features":
                self.set_report_interval(8, 20000)
            if startup == "product":
                raise RuntimeError("BNO085 timed out enabling product ID")
        def set_report_interval(self, report, interval):
            events.append((report, interval))
            if interval:
                raise RuntimeError("BNO085 timed out enabling sensor feature 8 interval 20000us")
        def poll(self):
            assert not self.low, "SPI must stay idle during the voltage measurement"
            if startup == "drain":
                raise ValueError("Invalid BNO085 SHTP header")
        def ready(self):
            return startup == "baseline" or self.low and responds and clock.now - self.started >= delay
        def pin(self, name, value):
            self.low = not value
            if not value:
                self.started = clock.now
            events.append((name, value, clock.now))
        def close(self): events.append("closed")
    monkeypatch.setattr(bno085, "SpiSensor", Sensor)
    monkeypatch.setattr(loop.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr=""))
    monkeypatch.setattr(loop.signal, "signal", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["meter", json.dumps(loop.SPI)])
    monkeypatch.setattr(loop.time, "monotonic", lambda: clock.now)
    def sleep(seconds):
        if interrupt and clock.sensor.low:
            raise KeyboardInterrupt
        clock.now += seconds
    monkeypatch.setattr(loop.time, "sleep", sleep)
    if startup == "gpio":
        with pytest.raises(OSError, match="GPIO setup failed"):
            exec(loop.METER_SCRIPT, {})
        assert events == ["open", "closed"]
        return
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            exec(loop.METER_SCRIPT, {})
    else:
        exec(loop.METER_SCRIPT, {})
    levels = [event for event in events if isinstance(event, tuple) and event[0] == "wake_pin"]
    assert levels[0][1] is False and levels[1][1] is True
    assert levels[1][2] - levels[0][2] == pytest.approx(0 if interrupt else 20)
    assert events[-1] == "closed"
    assert not any(isinstance(event, tuple) and isinstance(event[0], int) for event in events)
    if not interrupt:
        measured = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')][0]
        if responds:
            assert measured["first_int_low_ms"] == pytest.approx(delay * 1000, abs=.51)
            assert measured["max_poll_gap_ms"] <= .501
            if delay == 0:
                assert measured["last_int_high_ms"] is None
        elif startup != "baseline":
            assert measured["first_int_low_ms"] is None
        assert measured["idle_verified"] == (startup not in ("product", "drain", "baseline"))


def test_meter_uses_existing_snapshot_in_gpio_mode_and_keeps_campaign_paused(session, monkeypatch):
    root, state = session
    state["status"] = "needs_hardware_action"
    state["attempts"] = [dict(source="/remote/source/sha", recipe=loop.recipe("cs-only"))]
    loop.write_json(root / "state.json", state)
    calls = []
    monkeypatch.setattr(loop, "session_root", lambda *a: root)
    monkeypatch.setattr(loop.Remote, "meter", lambda self, source, config: calls.append((source, config)))
    assert loop.main(["meter", "--session-id", "fixture"]) == 0
    assert calls == [("/remote/source/sha", loop.SPI)]
    assert loop.read_json(root / "state.json") == state


def test_provisioning_rejects_bad_source_before_install_or_gpio(tmp_path):
    (tmp_path / "README.md").write_text("fixture")
    manifest = dict(source_hashes={"README.md": "0" * 64})
    with pytest.raises(loop.LoopError, match="Source hash mismatch"):
        LocalRPC().provision(str(tmp_path), manifest)


def git_pi(session, tmp_path):
    _, state = session
    worktree = Path(state["worktree"])
    loop.git(worktree, "push", "origin", "HEAD:refs/heads/main")
    loop.checked(["git", "--git-dir", str(tmp_path / "origin.git"), "symbolic-ref", "HEAD", "refs/heads/main"])
    repository = tmp_path / "pi-repo"
    loop.checked(["git", "clone", "-q", str(tmp_path / "origin.git"), str(repository)])
    return worktree, state, repository, LocalRPC(repository=str(repository))


def test_git_push_pull_deploys_exact_revision_and_preserves_active_checkout(session, tmp_path):
    worktree, state, repository, remote = git_pi(session, tmp_path)
    before = loop.clean_sha(repository)
    source = tmp_path / "sources" / before
    loop.publish_revision(worktree, before, state["branch"], tmp_path / "push.log")
    assert remote.sync_git(str(source), state["branch"], before) == before
    driver = worktree / "wr2/sensing/bno085.py"
    driver.write_text(driver.read_text() + "\n# transport-test revision\n")
    loop.git(worktree, "add", ".")
    loop.git(worktree, "commit", "-qm", "Candidate repair")
    after = loop.clean_sha(worktree)
    loop.publish_revision(worktree, after, state["branch"], tmp_path / "push-new.log")
    new_source = tmp_path / "sources" / after
    assert remote.sync_git(str(new_source), state["branch"], after) == after
    assert loop.clean_sha(new_source) == after
    assert loop.clean_sha(repository) == before and loop.clean_sha(source) == before
    assert (new_source / "wr2/sensing/bno085.py").read_text().endswith("# transport-test revision\n")
    assert not (repository / "wr2/sensing/bno085.py").read_text().endswith("# transport-test revision\n")


def test_dirty_pi_source_blocks_git_deployment(session, tmp_path):
    worktree, state, _, remote = git_pi(session, tmp_path)
    loop.publish_revision(worktree, state["git_sha"], state["branch"], tmp_path / "push.log")
    source = tmp_path / "source"
    remote.sync_git(str(source), state["branch"], state["git_sha"])
    driver = source / "wr2/sensing/bno085.py"
    driver.write_text("operator changes\n")
    with pytest.raises(loop.LoopError, match="local changes"):
        remote.sync_git(str(source), state["branch"], state["git_sha"])
    assert driver.read_text() == "operator changes\n"


def test_unexpected_git_branch_revision_blocks_job_creation(session, tmp_path):
    worktree, state, _, remote = git_pi(session, tmp_path)
    expected = state["git_sha"]
    readme = worktree / "README.md"
    readme.write_text(readme.read_text() + "\nNewer revision\n")
    loop.git(worktree, "add", ".")
    loop.git(worktree, "commit", "-qm", "Advance branch")
    loop.publish_revision(worktree, loop.clean_sha(worktree), state["branch"], tmp_path / "push.log")
    source = tmp_path / "old-source"
    with pytest.raises(loop.LoopError, match="differs from the validated"):
        remote.sync_git(str(source), state["branch"], expected)
    assert not source.exists()


def test_push_failure_stops_before_pi_job(session, tmp_path):
    root, state = session
    loop.git(Path(state["worktree"]), "remote", "set-url", "origin", str(tmp_path / "missing.git"))
    remote = FakeRemote(tmp_path / "pi")
    assert loop.run_session(root, state, remote) == 4
    assert "Git push failed" in state["error"] and remote.created == 0
    assert (root / "attempts/0001/git_push.log").exists()


def test_publisher_rejects_main_branch(session, tmp_path):
    _, state = session
    with pytest.raises(loop.LoopError, match="Only an imu-loop"):
        loop.publish_revision(Path(state["worktree"]), state["git_sha"], "main", tmp_path / "push.log")


def test_agent_repair_is_verified_pushed_deployed_and_retested(session, tmp_path, monkeypatch):
    root, state = session
    worktree = Path(state["worktree"])
    driver = worktree / "wr2/sensing/bno085.py"
    driver.write_text(driver.read_text().replace("if self.product_info is None:", "if True:"))
    tests = worktree / "tests"
    tests.mkdir()
    for name in ("test_probe_bno085.py", "test_setup_imu.py", "test_analyze_bno085.py", "test_bno085_test_loop.py"):
        (tests / name).write_text("# Verification fixture\n")
    loop.git(worktree, "add", ".")
    loop.git(worktree, "commit", "-qm", "Synthetic product-ID regression")
    state["git_sha"] = loop.clean_sha(worktree)
    before = state["git_sha"]
    state["max_attempts"] = 4
    remote = FakeRemote(tmp_path / "pi", {"gpio": "Product metadata mismatch"})
    def review(state, root, attempt, analysis):
        state.setdefault("agent_reviews", []).append(attempt.name)
        if attempt.name != "0001":
            return decision("accept_result")
        driver.write_text(driver.read_text().replace("if True:", "if self.product_info is None:"))
        (tests / "test_probe_bno085.py").write_text(
            "import struct\nfrom wr2.sensing.bno085 import SpiSensor\n"
            "def test_product_identity_survives_other_component():\n"
            " s=SpiSensor({})\n"
            " s.handle_packet(2,0,struct.pack('<BBBBIIHxx',248,4,3,2,10004148,6,13),1.)\n"
            " s.handle_packet(2,1,struct.pack('<BBBBIIHxx',248,0,1,2,10003606,230,4),2.)\n"
            " assert s.product_info['software_part']==10004148\n")
        loop.git(worktree, "add", ".")
        loop.git(worktree, "commit", "-qm", "Preserve the first software identity")
        after = loop.clean_sha(worktree)
        loop.verify_patch(worktree, before, after, attempt / "verification.log")
        state["git_sha"] = after
        remote.failures = {}
        return decision("patch_driver", loop.recipe())
    monkeypatch.setattr(loop, "coding_decision", review)
    assert loop.run_session(root, state, remote) == 0
    assert state["git_sha"] != before and remote.created == 4
    assert state["published_shas"] == [before, state["git_sha"]]
    assert state["agent_reviews"] == ["0001", "0002", "0003", "0004"]
    assert state["attempts"][0]["git_sha"] == before
    assert all(a["git_sha"] == state["git_sha"] for a in state["attempts"][1:])
    assert "1 passed" in (root / "attempts/0001/verification.log").read_text()


@pytest.mark.parametrize("passed", [True, False])
def test_codex_process_review_cannot_accept_a_failed_test(session, tmp_path, passed):
    root, state = session
    attempt = root / "attempts/0001"
    attempt.mkdir(parents=True)
    value = loop.recipe()
    loop.write_json(attempt / "recipe.json", value)
    state["attempts"] = [dict(id="0001", phase="screen", recipe=value, git_sha=state["git_sha"])]
    executable = tmp_path / "codex-fixture"
    payload = json.dumps(decision("accept_result"))
    executable.write_text("#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\n"
                          "Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text(" + repr(payload) + ")\n")
    executable.chmod(0o755)
    state["codex_path"] = str(executable)
    analysis = dict(passed=passed, gpio_mode=True, failure_code=None if passed else "WAKE_TIMEOUT")
    if passed:
        assert REAL_CODING_DECISION(state, root, attempt, analysis)["action"] == "accept_result"
    else:
        with pytest.raises(loop.LoopError, match="cannot accept"):
            REAL_CODING_DECISION(state, root, attempt, analysis)
    assert (attempt / "coding_agent.log").exists()


def test_instrument_update_reanalyzes_hardware_stop_without_claiming_hardware_change(session, monkeypatch):
    root, state = session
    state["status"] = "needs_hardware_action"
    loop.write_json(root / "state.json", state)
    monkeypatch.setattr(loop, "session_root", lambda *args: root)
    observed = []
    monkeypatch.setattr(loop, "run_session", lambda root, value: observed.append(value) or 3)
    assert loop.main(["resume", "--session-id", "fixture", "--hardware-tools", "multimeter"]) == 3
    assert observed[0]["hardware_tools"] == ["multimeter"]
    assert observed[0]["observation_version"] == 1
    assert "user_observation" not in observed[0]
