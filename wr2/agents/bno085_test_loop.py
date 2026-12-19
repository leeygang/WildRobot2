"""Mac-owned, resumable BNO085 test/analyze/repair loop over SSH.

The Pi executes bounded probe jobs; the Mac owns acceptance and local commits.
See docs/design/bno085_remote_test_loop.md for the SPI and control references.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid

import yaml

from wr2.tools.analyze_bno085 import ACCEPTANCE, analyze_capture, firmware_identity, read_json


REPO_ROOT = Path(__file__).resolve().parents[2]
SPI = dict(cs_pin=8, int_pin=17, reset_pin=27, wake_pin=25,
           baudrate=50000, read_skip_bytes=2, sampling_hz=50)
SCHEMA = Path(__file__).with_name("bno085_decision.schema.json")
ARTIFACTS = ("manifest.json", "recipe.json", "probe.log", "summary.json", "packets.jsonl")
ACTIVE = ("starting", "running")
PATCH_FILES = {"wr2/sensing/bno085.py", "tests/test_probe_bno085.py"}
SOURCE_FILES = ("pyproject.toml", "uv.lock", "README.md", "wr2/__init__.py",
                "wr2/sensing/__init__.py", "wr2/sensing/imu.py", "wr2/sensing/bno085.py",
                "wr2/tools/__init__.py", "wr2/tools/probe_bno085.py", "wr2/tools/analyze_bno085.py",
                "wr2/agents/__init__.py", "wr2/agents/bno085_test_loop.py", "wr2/agents/bno085_decision.schema.json")

# Run against the campaign's existing snapshot; no new Pi deployment is needed.
METER_SCRIPT = """
import json,signal,subprocess,sys,time
from wr2.sensing.bno085 import SpiSensor
def interrupted(*args):
    raise KeyboardInterrupt
for signum in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
    signal.signal(signum,interrupted)
owner=subprocess.run(['fuser','/dev/spidev0.0'],capture_output=True,text=True)
if owner.returncode!=1:
    raise RuntimeError('SPI0 CE0 is busy or ownership cannot be checked: '+owner.stdout+owner.stderr)
class MeterTransport(SpiSensor):
    def set_report_interval(self,report,interval):
        # A wiring measurement must not depend on sensor feature acknowledgements.
        pass
sensor=MeterTransport(json.loads(sys.argv[1]))
try:
    print('Preparing GPIO voltage measurement without enabling sensor reports...',flush=True)
    initialized=False
    try:
        sensor.open()
        initialized=True
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            sensor.poll(); time.sleep(.01)
    except (OSError,RuntimeError,ValueError) as error:
        if sensor.gpio is None or sensor.spi is None: raise
        initialized=False
        print('SPI startup/drain unavailable: '+str(error),flush=True)
    baseline_low=sensor.ready()
    print('GPIO17 before hold=%s' % ('LOW' if baseline_low else 'HIGH'),flush=True)
    if not initialized or baseline_low:
        print('WIRING VOLTAGES ONLY: idle is unverified; an INT LOW reading cannot establish wake recovery.',flush=True)
    print('MEASUREMENT ONLY: PS0/WAKE will stay LOW for 20 seconds. Measure board PS0 and INT relative to board GND.',flush=True)
    started=time.monotonic()
    sensor.pin('wake_pin',False)
    if sensor.gpio.input(sensor.config['wake_pin'])!=sensor.gpio.LOW:
        raise RuntimeError('GPIO25 did not read back LOW')
    first_low=None
    last_high=None
    previous=started
    max_poll_gap=0.
    next_display=started
    deadline=started+20
    def timing():
        return dict(event='wake_timing',first_int_low_ms=first_low,last_int_high_ms=last_high,
                    max_poll_gap_ms=max_poll_gap,idle_verified=initialized and not baseline_low)
    while time.monotonic()<deadline:
        int_low=sensor.ready()
        now=time.monotonic()
        if first_low is None:
            max_poll_gap=max(max_poll_gap,(now-previous)*1000)
            if int_low:
                first_low=(now-started)*1000
                print(json.dumps(timing()),flush=True)
            else:
                last_high=(now-started)*1000
        previous=now
        if now>=next_display:
            wake_low=sensor.gpio.input(sensor.config['wake_pin'])==sensor.gpio.LOW
            print('hold_s=%d GPIO25=%s GPIO17=%s' % (int(now-started),'LOW' if wake_low else 'HIGH','LOW' if int_low else 'HIGH'),flush=True)
            next_display=now+1
        delay=.0005 if first_low is None else max(0,next_display-time.monotonic())
        time.sleep(max(0,min(delay,deadline-time.monotonic())))
    if first_low is None: print(json.dumps(timing()),flush=True)
finally:
    try:
        if sensor.gpio is not None and sensor.spi is not None: sensor.pin('wake_pin',True)
    finally:
        sensor.close()
print('PS0/WAKE released; resources closed. This measurement does not qualify the driver.',flush=True)
"""


class LoopError(RuntimeError):
    """Infrastructure or decision validation failed; retain resumable evidence."""


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(command, cwd=None, timeout=120, **kwargs):
    result = subprocess.run(command, cwd=cwd, timeout=timeout, text=True,
                            capture_output=True, **kwargs)
    if result.returncode:
        raise LoopError(f"{shlex.join(map(str, command[:3]))}: {(result.stderr or result.stdout).strip()}")
    return result.stdout.strip()


def git(root, *args):
    return checked(["git", *args], cwd=root)


def clean_sha(root):
    if git(root, "status", "--porcelain", "--untracked-files=normal"):
        raise LoopError(f"Commit or preserve uncommitted work before testing: {root}")
    return git(root, "rev-parse", "HEAD")


def publish_revision(worktree, sha, branch, log_path):
    """Publish only a validated campaign branch; never force-push or update main."""
    if not re.fullmatch(r"imu-loop/[A-Za-z0-9][A-Za-z0-9_-]{0,80}", branch):
        raise LoopError("Only an imu-loop campaign branch may be published")
    if clean_sha(worktree) != sha or git(worktree, "branch", "--show-current") != branch:
        raise LoopError("Campaign branch/revision changed before Git push")
    result = subprocess.run(["git", "push", "origin", f"{sha}:refs/heads/{branch}"], cwd=worktree,
                            env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
                            capture_output=True, text=True, timeout=300)
    Path(log_path).write_text(result.stdout + result.stderr)
    if result.returncode:
        raise LoopError("Campaign Git push failed; see " + str(log_path))


def recipe(wake_mode="gpio", baudrate=50000, read_skip_bytes=2, duration_s=10, cycles=1):
    result = dict(wake_mode=wake_mode, baudrate=baudrate, read_skip_bytes=read_skip_bytes,
                  duration_s=duration_s, cycles=cycles)
    validate_recipe(result)
    return result


def validate_recipe(value):
    if (not isinstance(value, dict)
            or set(value) != {"wake_mode", "baudrate", "read_skip_bytes", "duration_s", "cycles"}
            or value["wake_mode"] not in ("gpio", "cs-only")
            or type(value["baudrate"]) is not int or value["baudrate"] not in (50000, 100000, 400000, 1000000)
            or type(value["read_skip_bytes"]) is not int or value["read_skip_bytes"] not in (0, 1, 2)
            or type(value["duration_s"]) is not int or value["duration_s"] not in (10, 60)
            or type(value["cycles"]) is not int or value["cycles"] not in (1, 3)):
        raise LoopError("Unsupported test recipe; pins, report rate and limits are frozen")


def spi_profile(value):
    validate_recipe(value)
    config = dict(SPI, baudrate=value["baudrate"], read_skip_bytes=value["read_skip_bytes"])
    if value["wake_mode"] == "cs-only":
        config["wake_on_send"] = False
    return config


class Remote:
    def __init__(self, host="wrdev.local", user="leeygang", port=22,
                 repository="/home/leeygang/projects/WildRobot2"):
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]*", host)
                or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", user)
                or not re.fullmatch(r"/[A-Za-z0-9._/-]+", repository)
                or ".." in Path(repository).parts or not 1 <= port <= 65535):
            raise LoopError("Invalid SSH target or repository")
        self.host, self.user, self.port, self.repository = host, user, port, repository
        self.options = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                        "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10",
                        "-o", "ServerAliveCountMax=3"]

    @property
    def target(self):
        return f"{self.user}@{self.host}"

    def python(self, script, *args, timeout=120):
        command = shlex.join(["python3", "-c", script, *map(str, args)])
        return checked(["ssh", *self.options, "-p", str(self.port), self.target, command], timeout=timeout)

    def copy(self, local, remote, download=False):
        source, target = str(local), f"{self.target}:{remote}"
        if download:
            source, target = target, source
        checked(["scp", *self.options, "-P", str(self.port), source, target], timeout=600)

    def preflight(self):
        return json.loads(self.python(
            "import json,os,platform,shutil,subprocess,sys; from pathlib import Path; "
            "uv=shutil.which('uv') or (str(Path.home()/'.local/bin/uv') if (Path.home()/'.local/bin/uv').exists() else None); "
            "print(json.dumps(dict(machine=platform.machine(),uv=uv,"
            "spi=Path('/dev/spidev0.0').exists(),"
            "access=os.access('/dev/spidev0.0',os.R_OK|os.W_OK),fuser=shutil.which('fuser'),"
            "repository=Path(sys.argv[1]).is_dir(),git=bool(shutil.which('git')) and "
            "subprocess.run(['git','-C',sys.argv[1],'rev-parse','--git-dir'],capture_output=True).returncode==0)))",
            self.repository))

    def sync_git(self, source, branch, sha):
        return self.python("""
import os,subprocess,sys
from pathlib import Path
repository,source=map(Path,sys.argv[1:3]); branch,expected=sys.argv[3:5]
env=dict(os.environ,GIT_TERMINAL_PROMPT='0')
def git(root,*args):
    result=subprocess.run(['git','-C',str(root),*args],env=env,capture_output=True,text=True,check=True)
    if result.stderr: print(result.stderr,file=sys.stderr,end='')
    return result.stdout.strip()
git(repository,'fetch','origin','refs/heads/'+branch)
if git(repository,'rev-parse','FETCH_HEAD')!=expected:
    raise RuntimeError('Published campaign branch differs from the validated Mac revision')
created=not source.exists()
if created:
    source.parent.mkdir(parents=True,exist_ok=True)
    git(repository,'worktree','add','--detach',str(source),expected)
elif not (source/'.git').exists():
    raise RuntimeError('Existing source directory is not a Git worktree; preserve it and start a fresh campaign')
if git(source,'status','--porcelain','--untracked-files=normal'):
    raise RuntimeError('Pi source worktree has local changes; deployment stopped')
if git(source,'rev-parse','HEAD')!=expected:
    raise RuntimeError('Pi source directory belongs to a different revision')
if created: git(source,'pull','--ff-only','origin','refs/heads/'+branch)
if git(source,'rev-parse','HEAD')!=expected:
    raise RuntimeError('Pi pulled an unexpected revision; no test was started')
print(expected)
""", self.repository, source, branch, sha, timeout=600)

    def provision(self, source, manifest):
        self.python("""
import hashlib,json,shutil,subprocess,sys
from pathlib import Path
source=Path(sys.argv[1]); expected=json.loads(sys.argv[2])
for name,sha in expected['source_hashes'].items():
    if hashlib.sha256((source/name).read_bytes()).hexdigest()!=sha:
        raise RuntimeError('Source hash mismatch: '+name)
uv=shutil.which('uv') or str(Path.home()/'.local/bin/uv')
subprocess.run([uv,'sync','--locked','--python','3.10','--extra','runtime'],cwd=source,check=True,stdout=sys.stderr)
subprocess.run([str(source/'.venv/bin/python'),'-c','import RPi.GPIO,spidev,numpy,yaml'],cwd=source,check=True)
(source/'.venv/wr2-ready.json').write_text(json.dumps(expected['source_hashes']))
""", source, json.dumps(manifest), timeout=900)

    def prepare(self, source, branch, manifest):
        ready = self.python("import sys,json,hashlib; from pathlib import Path; root=Path(sys.argv[1]); "
                            "p=root/'.venv/wr2-ready.json'; p=p if p.exists() else root/'ready.json'; "
                            "expected=json.loads(sys.argv[2]); "
                            "print(int(p.exists() and (root/'.venv/bin/python').exists() "
                            "and json.loads(p.read_text())==expected and all((root/n).exists() and "
                            "hashlib.sha256((root/n).read_bytes()).hexdigest()==s for n,s in expected.items())))",
                            source, json.dumps(manifest["source_hashes"]))
        if ready == "1":
            # Historical archive snapshots can be reused without modifying them.
            proof = self.python("""
import json,subprocess,sys
from pathlib import Path
source=Path(sys.argv[1]); expected=sys.argv[2]
if (source/'.git').exists():
    sha=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=normal'],text=True)
    if sha!=expected or dirty: raise RuntimeError('Cached Pi Git worktree differs from its validated revision')
print(expected)
""", source, manifest["git_sha"])
            return proof
        self.sync_git(source, branch, manifest["git_sha"])
        self.provision(source, manifest)
        return manifest["git_sha"]

    def launch(self, source, remote_attempt, local_attempt, module="wr2.agents.bno085_test_loop"):
        if module not in ("wr2.agents.bno085_test_loop", "wr2.tools.probe_icm45686"):
            raise LoopError("Unsupported remote job module")
        self.python("import sys; from pathlib import Path; Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)", remote_attempt)
        # Recipes/manifests are immutable once an attempt is reserved.
        existing = self.python("import sys; from pathlib import Path; print(int((Path(sys.argv[1])/'launch.lock').exists()))",
                               remote_attempt)
        if existing == "0":
            for name in ("recipe.json", "manifest.json"):
                self.copy(local_attempt / name, remote_attempt + "/" + name)
        self.python("""
import json,os,subprocess,sys
from pathlib import Path
source,attempt=map(Path,sys.argv[1:3]); module=sys.argv[3]
try: fd=os.open(attempt/'launch.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
except FileExistsError: sys.exit(0)
os.close(fd)
manifest=json.loads((attempt/'manifest.json').read_text())
job={k:manifest[k] for k in ('git_sha','session_id','attempt_id')}
job.update(status='starting',recipe=json.loads((attempt/'recipe.json').read_text()))
(attempt/'job.json').write_text(json.dumps(job))
with (attempt/'wrapper.log').open('ab') as log:
    try:
        subprocess.Popen([str(source/'.venv/bin/python'),'-m',module,
                          '_remote-job','--attempt',str(attempt)],cwd=source,stdin=subprocess.DEVNULL,
                         stdout=log,stderr=log,start_new_session=True)
    except Exception as exc:
        job.update(status='infrastructure_error',error=str(exc),artifact_hashes={})
        temporary=attempt/'job.json.tmp'; temporary.write_text(json.dumps(job)); temporary.replace(attempt/'job.json')
""", source, remote_attempt, module)

    def wait(self, remote_attempt, timeout):
        return json.loads(self.python("""
import json,os,sys,time
from pathlib import Path
attempt=Path(sys.argv[1]); deadline=time.monotonic()+float(sys.argv[2])
while time.monotonic()<deadline:
    job=json.loads((attempt/'job.json').read_text())
    if job['status'] not in ('starting','running'): print(json.dumps(job)); sys.exit(0)
    if job.get('pid'):
        try: os.kill(job['pid'],0)
        except ProcessLookupError: raise RuntimeError('Pi wrapper disappeared; inspect retained artifacts')
    time.sleep(1)
raise RuntimeError('Pi job did not write a completion record before deadline')
""", remote_attempt, timeout, timeout=timeout + 20))

    def stop(self, remote_attempt):
        self.python("import sys; from pathlib import Path; (Path(sys.argv[1])/'stop.request').touch()", remote_attempt)

    def meter(self, source, config):
        arguments = [source + "/.venv/bin/python", "-c", METER_SCRIPT, json.dumps(config)]
        command = "cd " + shlex.quote(source) + " && " + shlex.join(arguments)
        # Stream the holding window immediately so the operator can use the meter.
        result = subprocess.run(["ssh", *self.options, "-p", str(self.port), self.target, command], timeout=60)
        if result.returncode:
            raise LoopError("Wake measurement failed; inspect the preceding Pi output")


def job_deadline(value):
    return value["cycles"] * (value["duration_s"] + 45) + 10


def terminate(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            process.wait()
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)


def remote_job(attempt):
    attempt = Path(attempt)
    value, manifest = read_json(attempt / "recipe.json"), read_json(attempt / "manifest.json")
    validate_recipe(value)
    job = dict(status="running", pid=os.getpid(), started_at=time.time(),
               git_sha=manifest["git_sha"], recipe=value,
               session_id=manifest["session_id"], attempt_id=manifest["attempt_id"])
    write_json(attempt / "job.json", job)
    try:
        for name, expected in manifest["source_hashes"].items():
            if digest(REPO_ROOT / name) != expected:
                raise LoopError("Pi source differs from manifest: " + name)
        owner = subprocess.run(["fuser", "/dev/spidev0.0"], capture_output=True, text=True)
        if owner.returncode == 0:
            raise LoopError("SPI0 CE0 is already in use: " + owner.stdout.strip())
        if owner.returncode != 1:
            raise LoopError("Cannot verify SPI ownership: " + owner.stderr.strip())
        job["environment"] = dict(python=sys.version, packages={
            name: importlib.metadata.version(name) for name in ("numpy", "spidev", "rpi-gpio")})
        capture = attempt / "capture"
        command = [sys.executable, "-m", "wr2.tools.probe_bno085", "--wake-mode", value["wake_mode"],
                   "--baudrate", str(value["baudrate"]), "--read-skip-bytes", str(value["read_skip_bytes"]),
                   "--duration", str(value["duration_s"]), "--cycles", str(value["cycles"]), "--output", str(capture)]
        with (attempt / "probe.log").open("wb") as log:
            process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=log, stderr=log,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
            deadline = time.monotonic() + job_deadline(value)
            while process.poll() is None:
                if (attempt / "stop.request").exists() or time.monotonic() >= deadline:
                    job["status"] = "stopped" if (attempt / "stop.request").exists() else "timed_out"
                    terminate(process)
                    break
                time.sleep(.2)
            job["exit_code"] = process.wait()
        if job["status"] == "running":
            job["status"] = "completed"
        for name in ("summary.json", "packets.jsonl"):
            if (capture / name).exists():
                (capture / name).replace(attempt / name)
        job["artifact_hashes"] = {name: digest(attempt / name) for name in ARTIFACTS
                                  if (attempt / name).exists()}
    except Exception as exc:
        job.update(status="infrastructure_error", error=str(exc))
    job["finished_at"] = time.time()
    write_json(attempt / "job.json", job)
    return 0


def collect(remote, remote_attempt, local_attempt, job):
    manifest = read_json(local_attempt / "manifest.json")
    if (any(job.get(k) != manifest[k] for k in ("git_sha", "session_id", "attempt_id"))
            or job.get("recipe") != read_json(local_attempt / "recipe.json")):
        raise LoopError("Pi completion record belongs to another attempt/revision")
    temporary = local_attempt / "download"
    temporary.mkdir(exist_ok=True)
    for name, expected in job.get("artifact_hashes", {}).items():
        if name not in ARTIFACTS:
            raise LoopError("Unexpected remote artifact")
        remote.copy(temporary / name, remote_attempt + "/" + name, download=True)
        if digest(temporary / name) != expected:
            raise LoopError("Artifact hash mismatch: " + name)
    for name in ("recipe.json", "manifest.json"):
        if (temporary / name).exists() and read_json(temporary / name) != read_json(local_attempt / name):
            raise LoopError("Returned attempt identity differs: " + name)
    for path in temporary.iterdir():
        path.replace(local_attempt / path.name)
    temporary.rmdir()
    write_json(local_attempt / "job.json", job)
    if job["status"] == "stopped" or (job["status"] == "completed" and job.get("exit_code") == 130):
        return None
    if job["status"] in ("timed_out", "infrastructure_error"):
        return dict(passed=False, gpio_mode=manifest["expected_capture"]["spi"].get("wake_on_send", True),
                    complete=False, spi=manifest["expected_capture"]["spi"], cycles=[],
                    failure_code="JOB_TIMEOUT" if job["status"] == "timed_out" else "INFRASTRUCTURE",
                    errors=[job.get("error", "Pi job exceeded its deadline; cleanup is unconfirmed")])
    if job["status"] != "completed" or job.get("exit_code") not in (0, 1):
        raise LoopError("Pi job interrupted or failed: " + json.dumps(job))
    if set(job["artifact_hashes"]) != set(ARTIFACTS):
        raise LoopError("Pi job did not return a complete artifact bundle")
    return analyze_capture(local_attempt, manifest["expected_capture"])


def validate_decision(value):
    schema = read_json(SCHEMA)
    if set(value) != set(schema["required"]) or value["action"] not in ("accept_result", "run_test", "patch_driver", "needs_hardware_action"):
        raise LoopError("Invalid coding-agent decision shape")
    for field in ("summary", "hypothesis", "expected_outcome", "falsification_condition", "reference"):
        if not isinstance(value[field], str) or not value[field].strip():
            raise LoopError("Decision lacks " + field)
    if not isinstance(value["evidence"], list) or not value["evidence"] or not all(
            isinstance(v, str) and v.strip() for v in value["evidence"]):
        raise LoopError("Decision lacks artifact evidence")
    if type(value["reproducibility_check"]) is not bool:
        raise LoopError("Invalid reproducibility check")
    if value["action"] in ("accept_result", "needs_hardware_action"):
        if value["recipe"] is not None:
            raise LoopError("Result acceptance/hardware attention must not launch a recipe")
    else:
        validate_recipe(value["recipe"])
        if value["recipe"]["duration_s"] != 10 or value["recipe"]["cycles"] != 1:
            raise LoopError("The agent selects screening tests; confirmation belongs to the supervisor")


def verify_patch(worktree, before, after, log):
    if before == after or git(worktree, "rev-list", "--count", f"{before}..{after}") != "1":
        raise LoopError("Repair must create exactly one new commit")
    if git(worktree, "rev-parse", after + "^") != before:
        raise LoopError("Repair rewrote history or created a merge")
    names = set(git(worktree, "diff", "--name-only", before, after).splitlines())
    if not names <= PATCH_FILES or "wr2/sensing/bno085.py" not in names or "tests/test_probe_bno085.py" not in names:
        raise LoopError("Repair must change only the driver and its regression tests")
    environment = dict(os.environ, PYTHONPATH=str(worktree))
    command = [sys.executable, "-m", "pytest", "-q", "tests/test_probe_bno085.py",
               "tests/test_setup_imu.py", "tests/test_analyze_bno085.py", "tests/test_bno085_test_loop.py"]
    with Path(log).open("wb") as output:
        result = subprocess.run(command, cwd=worktree, env=environment, stdout=output,
                                stderr=subprocess.STDOUT, timeout=300)
    if result.returncode:
        raise LoopError("Repair verification failed: " + str(log))
    clean_sha(worktree)


def coding_decision(state, root, attempt, analysis):
    worktree = Path(state["worktree"])
    before = clean_sha(worktree)
    decision_path = attempt / "decision.json"
    decision_path.unlink(missing_ok=True)
    context = dict(analysis=analysis, artifacts=str(attempt), history=state["attempts"],
                   current_recipe=read_json(attempt / "recipe.json"), acceptance=ACCEPTANCE,
                   user_observation=state.get("user_observation"), git_sha=before,
                   hardware_tools=state.get("hardware_tools") or ["multimeter"],
                   pending_experiment=state.get("pending_experiment"))
    last = state["attempts"][-1]
    phase, suggested = next_test(state, last, analysis)
    context.update(phase=last["phase"], suggested_next_phase=phase, suggested_next_recipe=suggested)
    prompt = (
        "Review this completed BNO085 Pi test, even if its gates passed. Diagnose failures and choose one "
        "evidence-based next experiment or repair. If all Mac gates pass in GPIO mode, choose accept_result "
        "with recipe null so the supervisor advances independent confirmation; do not make unnecessary "
        "changes or invent new acceptance gates. Never accept a failed or CS-only test as qualification. "
        "Read its raw artifacts "
        "and the local WildRobot SPI driver at ~/projects/wildrobot/runtime/wr_runtime/hardware/bno085.py; "
        "compare SparkFun beginSPI and ToddlerBot ~/projects/toddlerbot/toddlerbot/sensing/IMU.py (I2C). "
        "Report evidence, hypothesis, expected outcome and falsification. Do not guess wiring from Pi readback. "
        "Choose needs_hardware_action only when progress requires a physical change/measurement. "
        "Respect the available hardware_tools: do not prescribe a logic-analyzer capture as the only next "
        "action when only a multimeter is available. Give applicable continuity/voltage checks first, and "
        "state explicitly if an additional instrument is ultimately required. Do not claim no code changes "
        "remain; say which supported experiments were exhausted and what evidence is still missing. "
        "If git_sha differs from the last captured revision and pending_experiment describes a validated "
        "untested change, select one GPIO screening run for that change before further repairs or hardware attention. "
        "Use available remote tests and code repairs before asking the operator to intervene; the "
        "supervisor will execute your tests, validate/commit repairs and deploy with Git push/pull. "
        "For patch_driver, change ONLY wr2/sensing/bno085.py and tests/test_probe_bno085.py, add a meaningful "
        "regression test, run verification until it passes and create exactly one new local commit. "
        "Keep GPIO25 wiring, measured wake acknowledgement, report freshness and all acceptance gates. "
        "After a patch choose one GPIO screening cycle with the current baudrate/preamble. "
        "For run_test change one transport parameter and make no code changes. "
        "Do not edit the probe, analyzer, supervisor, schema or artifacts; do not push or access the Pi yourself. "
        "Do not repeat an unchanged failed recipe unless explicitly testing reproducibility.\n" + json.dumps(context)
    )
    command = [state["codex_path"], "exec", "--approve-for-me", "--ephemeral", "--output-schema", str(SCHEMA),
               "--output-last-message", str(decision_path), "--cd", str(worktree), prompt]
    with (attempt / "coding_agent.log").open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + state["codex_timeout_s"]
        while process.poll() is None:
            if (root / "stop.request").exists() or time.monotonic() >= deadline:
                terminate(process)
                raise LoopError("Coding agent stopped/timed out; inspect retained worktree and log")
            time.sleep(.2)
        if process.wait():
            raise LoopError("Coding agent failed; see " + str(attempt / "coding_agent.log"))
    decision = read_json(decision_path)
    validate_decision(decision)
    if analysis["passed"] and analysis.get("gpio_mode") and decision["action"] != "accept_result":
        raise LoopError("A passed GPIO result must advance confirmation without changes to the gates")
    if decision["action"] == "accept_result" and not (analysis["passed"] and analysis.get("gpio_mode")):
        raise LoopError("The agent cannot accept a failed or CS-only test")
    after = clean_sha(worktree)
    if decision["action"] == "patch_driver":
        verify_patch(worktree, before, after, attempt / "verification.log")
        current = read_json(attempt / "recipe.json")
        if decision["recipe"] != recipe("gpio", current["baudrate"], current["read_skip_bytes"]):
            raise LoopError("A repair must retain the transport profile for GPIO screening")
    elif before != after:
        raise LoopError("A test/hardware decision changed source")
    if decision["action"] == "run_test":
        old = read_json(attempt / "recipe.json")
        if sum(old[k] != decision["recipe"][k] for k in ("wake_mode", "baudrate", "read_skip_bytes")) > 1:
            raise LoopError("Change one transport parameter per experiment")
    state["git_sha"] = after
    return decision


def next_test(state, last, analysis):
    value = last["recipe"]
    profile = (value["baudrate"], value["read_skip_bytes"])
    if analysis["passed"] and value["wake_mode"] == "gpio":
        if last["phase"] == "screen":
            return "qualify", recipe("gpio", *profile, cycles=3)
        if last["phase"] == "qualify":
            return "confirm", recipe("gpio", *profile, duration_s=60, cycles=3)
        if last["phase"] != "confirm" or not any(
                a["phase"] == "qualify" and a.get("passed") is True and a["git_sha"] == last["git_sha"]
                and a["recipe"] == recipe("gpio", *profile, cycles=3) for a in state["attempts"]):
            raise LoopError("Confirmation has no matching validated screening series")
        return "passed", None
    compared = any(a["git_sha"] == last["git_sha"] and a["recipe"]["wake_mode"] == "cs-only"
                   and (a["recipe"]["baudrate"], a["recipe"]["read_skip_bytes"]) == profile
                   for a in state["attempts"])
    if (value["wake_mode"] == "gpio" and analysis["failure_code"] in ("WAKE_TIMEOUT", "WAKE_GPIO", "PRODUCT_ID")
            and not compared):
        return "screen", recipe("cs-only", *profile)
    return "agent", None


def manifest_for(worktree, sha, value, session_id, attempt_id):
    hashes = {name: digest(worktree / name) for name in SOURCE_FILES}
    return dict(git_sha=sha, session_id=session_id, attempt_id=attempt_id, source_hashes=hashes,
                expected_capture=dict(driver_sha256=hashes["wr2/sensing/bno085.py"], spi=spi_profile(value),
                                      requested_cycles=value["cycles"], duration_per_cycle_s=value["duration_s"]))


def run_session(root, state, remote=None):
    remote = remote or Remote(**state["connection"])
    entered, elapsed = time.monotonic(), state.get("elapsed_s", 0.)
    resuming = state.pop("resume_requested", False)
    def save(status):
        state.update(status=status, elapsed_s=elapsed + time.monotonic() - entered)
        write_json(root / "state.json", state)
        print(f"{state['session_id']}: {status}; attempts={len(state['attempts'])}", flush=True)
    try:
        save("preflight")
        facts = remote.preflight()
        if (not facts["uv"] or not facts["spi"] or not facts["access"] or not facts["fuser"]
                or not facts["repository"] or not facts["git"] or facts["machine"] not in ("aarch64", "armv7l")):
            raise LoopError("Pi preflight failed: " + json.dumps(facts))
        state["preflight"] = facts
        if clean_sha(Path(state["worktree"])) != state["git_sha"]:
            raise LoopError("Campaign worktree changed outside the validated repair")
        while True:
            if (root / "stop.request").exists():
                save("stopped")
                return 130
            last = state["attempts"][-1] if state["attempts"] else None
            if last is None or last["status"] == "analyzed":
                if last:
                    analysis = read_json(root / "attempts" / last["id"] / "analysis.json")
                    observation = state.get("observation_version", 0)
                    if not last.get("review") or last.get("review_observation") != observation:
                        save("reviewing")
                        decision = coding_decision(state, root, root / "attempts" / last["id"], analysis)
                        last.update(review=decision, review_observation=observation)
                        write_json(root / "attempts" / last["id"] / "decision.json", decision)
                        state["last_decision"] = decision
                        print("Codex review: " + decision["summary"], flush=True)
                        save("analyzing")
                    decision = last["review"]
                    if decision["action"] == "needs_hardware_action":
                        save("needs_hardware_action")
                        return 3
                    if decision["action"] == "accept_result":
                        if not analysis["passed"] or not analysis.get("gpio_mode"):
                            raise LoopError("Only independently passed GPIO results can advance")
                        phase, value = next_test(state, last, analysis)
                        if state.get("user_observation_pending"):
                            phase, value = "screen", recipe("gpio", last["recipe"]["baudrate"], last["recipe"]["read_skip_bytes"])
                    else:
                        phase, value = "screen", decision["recipe"]
                        repeats = sum(a["git_sha"] == state["git_sha"] and a["recipe"] == value for a in state["attempts"])
                        if (repeats and not state.get("user_observation_pending")
                                and (not decision["reproducibility_check"] or repeats >= 2)):
                            raise LoopError("Decision repeats an unchanged experiment without new evidence")
                    state["user_observation_pending"] = False
                    if phase == "passed":
                        identities = set()
                        for previous in state["attempts"]:
                            if (previous.get("passed") and previous["git_sha"] == last["git_sha"]
                                    and previous["recipe"]["wake_mode"] == "gpio"
                                    and spi_profile(previous["recipe"]) == spi_profile(last["recipe"])):
                                measured = read_json(root / "attempts" / previous["id"] / "analysis.json")
                                identities.update(firmware_identity(c.get("product_ids", [c["product_info"]]))
                                                  for c in measured["cycles"])
                        if len(identities) != 1:
                            raise LoopError("Firmware identity changed during qualification")
                        state["qualified_commit"] = last["git_sha"]
                        (root / "qualified_spi.yaml").write_text(yaml.safe_dump(dict(spi=spi_profile(last["recipe"]))))
                        save("passed")
                        return 0
                if len(state["attempts"]) >= state["max_attempts"] or elapsed + time.monotonic() - entered >= state["max_seconds"]:
                    save("budget_exhausted")
                    return 2
                if last is None:
                    phase, value = "screen", recipe()
                identity = f"{len(state['attempts']) + 1:04d}"
                local = root / "attempts" / identity
                local.mkdir(parents=True)
                last = dict(id=identity, status="planned", phase=phase, recipe=value, git_sha=state["git_sha"])
                last["remote"] = state["remote_root"] + "/attempts/" + identity
                state["attempts"].append(last)
                write_json(local / "recipe.json", value)
                write_json(local / "manifest.json", manifest_for(Path(state["worktree"]), last["git_sha"], value,
                                                                 state["session_id"], identity))
                save("syncing")
            local = root / "attempts" / last["id"]
            if last["status"] == "planned":
                worktree = Path(state["worktree"])
                if clean_sha(worktree) != last["git_sha"]:
                    raise LoopError("Source changed before Git deployment")
                if last["git_sha"] not in state.get("published_shas", []):
                    save("publishing")
                    publish_revision(worktree, last["git_sha"], state["branch"], local / "git_push.log")
                    state.setdefault("published_shas", []).append(last["git_sha"])
                    save("syncing")
                source = state["remote_root"] + "/source/" + last["git_sha"]
                deployed = remote.prepare(source, state["branch"], read_json(local / "manifest.json"))
                if deployed != last["git_sha"]:
                    raise LoopError("Pi deployment did not confirm the validated revision")
                write_json(local / "deployment.json", dict(method="git", branch=state["branch"],
                                                           git_sha=deployed, source=source))
                last["source"], last["status"] = source, "submitted"
                save("running")
            # Launch is an idempotent RPC, including after a lost SSH response.
            remote.launch(last["source"], last["remote"], local)
            save("confirming" if last["phase"] == "confirm" else "running")
            job = remote.wait(last["remote"], job_deadline(last["recipe"]) + 30)
            save("collecting")
            analysis = collect(remote, last["remote"], local, job)
            if analysis is None:
                analysis = dict(passed=False, failure_code="INTERRUPTED", cycles=[])
                write_json(local / "analysis.json", analysis)
                last.update(status="analyzed", passed=False)
                if resuming and not (root / "stop.request").exists():
                    state["user_observation_pending"] = True
                    save("analyzing")
                    continue
                save("stopped")
                return 130
            save("analyzing")
            write_json(local / "analysis.json", analysis)
            last.update(status="analyzed", passed=analysis["passed"])
            save("analyzing")
            if analysis["failure_code"] == "INFRASTRUCTURE":
                raise LoopError("Pi job infrastructure failed: " + "; ".join(analysis["errors"]))
    except KeyboardInterrupt:
        (root / "stop.request").touch()
        if state["attempts"] and state["attempts"][-1]["status"] != "analyzed":
            try:
                remote.stop(state["attempts"][-1]["remote"])
            except (LoopError, subprocess.TimeoutExpired, OSError):
                pass  # The detached Pi deadline remains active.
        save("stopped")
        return 130
    except Exception as exc:
        if (root / "stop.request").exists():
            save("stopped")
            return 130
        state["error"] = str(exc)
        save("infrastructure_error")
        print(str(exc), file=sys.stderr)
        return 4


def session_root(session_id=None, latest=False):
    base = REPO_ROOT / "results/imu_loop"
    if latest:
        candidates = list(base.glob("*/state.json"))
        if not candidates:
            raise LoopError("No saved IMU sessions")
        return max(candidates, key=lambda p: p.stat().st_mtime).parent
    if not session_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}", session_id):
        raise LoopError("Select --session-id or --latest")
    return base / session_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status", "resume", "stop", "meter", "_remote-job"))
    parser.add_argument("--host", default="wrdev.local")
    parser.add_argument("--user", default="leeygang")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--remote-repo", default="/home/leeygang/projects/WildRobot2")
    parser.add_argument("--session-id")
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--max-minutes", type=float)
    parser.add_argument("--codex-path", default="codex")
    parser.add_argument("--codex-timeout-minutes", type=float, default=15.)
    parser.add_argument("--note", help="New hardware observation when resuming")
    parser.add_argument("--hardware-tools", nargs="+", choices=("multimeter", "logic-analyzer", "oscilloscope", "none"),
                        help="Available bench instruments; updates saved context on run/resume")
    parser.add_argument("--attempt", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.command == "_remote-job":
            if args.attempt is None:
                raise LoopError("Missing Pi attempt directory")
            return remote_job(args.attempt)
        if (args.max_attempts is not None and args.max_attempts < 1
                or args.max_minutes is not None and not 0 < args.max_minutes <= 1440
                or not 0 < args.codex_timeout_minutes <= 60):
            raise LoopError("Invalid experiment/time budget")
        if args.command == "run":
            connection = dict(host=args.host, user=args.user, port=args.port, repository=args.remote_repo)
            Remote(**connection)
            sha = clean_sha(REPO_ROOT)
            if args.dry_run:
                print(json.dumps(dict(connection=connection, git_sha=sha, recipe=recipe(), acceptance=ACCEPTANCE,
                                      deployment="git push/pull on imu-loop/<session>",
                                      agent_review="every completed result"), indent=2))
                return 0
            session_id = args.session_id or f"imu_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
            root = session_root(session_id)
            if root.exists():
                raise LoopError("Session already exists; use resume or a new session ID")
            root.mkdir(parents=True)
            worktree = REPO_ROOT / ".worktrees/bno085" / session_id
            branch = "imu-loop/" + session_id
            git(REPO_ROOT, "worktree", "add", "-b", branch, str(worktree), sha)
            state = dict(session_id=session_id, worktree=str(worktree), branch=branch, git_sha=sha,
                         connection=connection, remote_root=args.remote_repo + "/results/imu_loop/" + session_id,
                         attempts=[], elapsed_s=0., max_attempts=args.max_attempts or 20,
                         max_seconds=(args.max_minutes or 120) * 60,
                         codex_path=shutil.which(args.codex_path) or args.codex_path,
                         codex_timeout_s=args.codex_timeout_minutes * 60,
                         hardware_tools=args.hardware_tools or ["multimeter"])
            write_json(root / "acceptance.json", ACCEPTANCE)
        else:
            root = session_root(args.session_id, args.latest)
            state = read_json(root / "state.json")
            if args.command == "status":
                print(json.dumps(state, indent=2) if args.json else
                      f"{state['session_id']}: {state['status']}; attempts={len(state['attempts'])}; "
                      f"commit={state['git_sha'][:12]}\n{state.get('error', '')}\n{state.get('last_decision', {}).get('summary', '')}")
                return 0
            if args.command == "meter":
                if state["status"] not in ("needs_hardware_action", "infrastructure_error", "stopped", "budget_exhausted"):
                    raise LoopError("Stop the campaign before measuring GPIO signals")
                if not state["attempts"] or not state["attempts"][-1].get("source"):
                    raise LoopError("No deployed Pi snapshot is available for measurement")
                last = state["attempts"][-1]
                profile = spi_profile(recipe("gpio", last["recipe"]["baudrate"], last["recipe"]["read_skip_bytes"]))
                Remote(**state["connection"]).meter(last["source"], profile)
                return 0
            if args.command == "stop":
                (root / "stop.request").touch()
                if state["attempts"] and state["attempts"][-1]["status"] != "analyzed":
                    Remote(**state["connection"]).stop(state["attempts"][-1]["remote"])
                print("Stop requested; Pi-owned job will clean up within its deadline")
                return 0
            if state["status"] == "passed":
                print("This session is already qualified: " + state["qualified_commit"])
                return 0
            if state["status"] == "needs_hardware_action" and not args.note and not args.hardware_tools:
                raise LoopError("Resume with --note describing the new physical observation")
            if args.hardware_tools:
                state["hardware_tools"] = args.hardware_tools
                state["observation_version"] = state.get("observation_version", 0) + 1
            if args.note:
                state["user_observation"], state["user_observation_pending"] = args.note, True
                state["observation_version"] = state.get("observation_version", 0) + 1
            if state["status"] in ("stopped", "infrastructure_error") and state["attempts"]:
                last = state["attempts"][-1]
                if last["status"] == "analyzed":
                    code = read_json(root / "attempts" / last["id"] / "analysis.json")["failure_code"]
                    if code in ("INTERRUPTED", "INFRASTRUCTURE"):
                        state["user_observation_pending"] = True
            state["resume_requested"] = True
            if args.max_attempts is not None:
                state["max_attempts"] = args.max_attempts
            if args.max_minutes is not None:
                state["max_seconds"] = args.max_minutes * 60
            (root / "stop.request").unlink(missing_ok=True)
            state.pop("error", None)
        if read_json(root / "acceptance.json") != ACCEPTANCE:
            raise LoopError("Saved acceptance differs from the frozen campaign limits")
        with (root / ".supervisor.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise LoopError("This session already has an active Mac supervisor") from None
            return run_session(root, state)
    except KeyboardInterrupt:
        print("Stopped", file=sys.stderr)
        return 130
    except (LoopError, ValueError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        print(str(exc), file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
