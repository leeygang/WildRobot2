# Mac-controlled BNO085 test and repair loop

Status: implemented; Raspberry Pi qualification requires a successful live campaign.

The Mac should own experiment selection, source analysis, code changes, commits
and acceptance. The Raspberry Pi should run bounded instances of the existing
production-driver probe and return observations. Use SSH/SCP and files for this
single-device workflow.

## Existing code and references

- `wr2/agents/autonomous_walking_loop.py` already implements Mac-owned remote
  execution, local analysis, a structured coding-agent decision, validated local
  commits and durable state. Reuse these patterns. Its locomotion imports,
  training gates and change allowlist (which excludes sensing) make the module
  itself unsuitable as the IMU runner.
- `wr2/tools/probe_bno085.py` already tests reset, product/feature responses,
  unique gyro/game-vector reports, runtime sample validity, idle recovery and
  cleanup through `wr2/sensing/bno085.py::SpiSensor`.
- `scripts/scp_from_remote.sh --wrdev` establishes the defaults
  `leeygang@wrdev.local` and `/home/leeygang/projects/WildRobot2`. Its result
  group/path conventions can also retrieve loop artifacts manually.
- Local WildRobot `runtime/wr_runtime/hardware/bno085.py::_initialize` and
  [SparkFun `beginSPI`](https://github.com/sparkfun/SparkFun_BNO080_Arduino_Library/blob/master/src/SparkFun_BNO080_Arduino_Library.cpp)
  are the applicable SPI startup references.
- ToddlerBot `toddlerbot/sensing/IMU.py` uses Adafruit `BNO08X_I2C`, gyro/game
  rotation reports and a threaded acquisition path. Its default sensor interval
  is 5,000 us; WR2's current SPI profile requests 20,000 us (50 Hz). Keep the
  current WR2 acquisition target for this qualification rather than copying
  ToddlerBot's I2C transport or introducing its filtering into startup debugging.
- [OpenHTF](https://github.com/google/openhtf) provides the established pattern
  of test phases, measured acceptance limits, attached observations and teardown.
  Apply those concepts to the existing probe; an additional framework dependency
  is unnecessary for one sensor.

The Mac terminal subsequently completed two remote jobs in campaign
`imu_20261214_014552_d1e64e`, establishing SSH/SPI access and returning captures.
SSH from the coding-tool environment has returned `Operation not permitted`;
run live campaigns from the Mac terminal with working SSH access.

## Responsibilities and control flow

```mermaid
flowchart LR
    M[Mac supervisor] -->|Git push/pull and recipe over SSH| P[Pi probe job]
    P -->|Raw packets, GPIO observations, summary and exit status| A[Mac analyzer]
    A --> D[Mac coding agent review]
    D -->|Accept passed result| C[Independent confirmation]
    C -->|All confirmation passed| Q[Qualified revision and SPI profile]
    D -->|One evidence-based test or driver patch| V[Validate decision, tests and commit]
    V --> M
    D -->|Physical observation required| H[Actionable hardware check]
```

The supervisor owns the state machine and executes typed actions. The analyzer
owns pass/fail and establishes facts. The coding agent proposes hypotheses and
implements a bounded repair when needed. It cannot declare qualification or
change acceptance limits. The Pi runs one hardware job at a time and performs
no autonomous code editing.

Persist transitions through `preflight`, `publishing`, `syncing`, `running`,
`collecting`, `analyzing`, `reviewing` and `confirming`. Terminal states are `passed`,
`needs_hardware_action`, `infrastructure_error`, `budget_exhausted` and `stopped`.

Each iteration:

1. Validate one recipe and committed source revision; record the hypothesis,
   expected observation and condition that would disprove it.
2. Push the validated campaign commit, pull it into a pinned Pi Git worktree,
   transfer the recipe, start one bounded Pi job and wait for completion.
3. Collect its artifacts even when the probe fails. Probe exit **1** is an
   experiment outcome. SSH exit **255**, missing artifacts or an invalid
   manifest are infrastructure failures, not sensor failures.
4. Recompute measurements on the Mac and classify the first failed phase.
5. Invoke Codex after every completed result, including successful screening
   and confirmation. Accept a passed GPIO result for the next confirmation
   stage, or select one test/driver repair with evidence and regression tests.
   Cache validated reviews so reconnect/resume does not duplicate an agent turn;
   a new operator observation invalidates the cached review.
6. Continue until qualification, an actionable physical dependency, an
   infrastructure failure, an operator stop or the experiment budget.

This is an adaptive diagnosis loop, not a grid search over SPI settings.

## Source transfer and Pi execution

Create an isolated Mac Git worktree for the campaign. Start from the current
committed revision, require a clean worktree before each deployment and preserve
every tested revision with a local commit. The supervisor pushes the exact SHA
to `origin` on the session's `imu-loop/<session>` branch. It never force-pushes
or updates `main`; the coding agent creates commits but cannot publish them.

On the Pi, fetch the campaign branch through the existing repository and verify
its SHA against the Mac. Create a detached worktree at
`results/imu_loop/<session>/source/<sha>/`, run `git pull --ff-only origin
refs/heads/imu-loop/<session>` there, and verify the resulting SHA again before
provisioning or testing. Dirty or unexpected revisions stop deployment. The
active Pi checkout and prior revision worktrees remain intact. GitHub/`origin`
write access is required on the Mac and read access on the Pi; unattended Git
commands use `GIT_TERMINAL_PROMPT=0` and retain a `git_push.log` on failure.

Keep a `deployment.json` per attempt with branch, source path and confirmed SHA.
All sensor/supervisor package inputs are hashed in the manifest. A completed
historical archive snapshot may be reused after hash validation; new revisions
are deployed through Git. No long-lived Pi listener is needed: the existing SSH
job wrapper already provides bounded execution, completion records and resume.

Provision the isolated Pi environment with the existing locked runtime setup:
`uv sync --locked --python 3.10 --extra runtime`. Reuse a provisioned revision's
environment for subsequent recipes. Record Python, architecture, package
versions, `uv.lock` hash and source hashes. Invoke the snapshot's Python/module
from its own directory and verify the reported driver hash against the manifest.

Before a hardware job, verify SSH-key access, runtime imports, SPI0 CE0 access
and exclusive IMU ownership. Use the current BCM pins: CS 8, INT 17, RESET 27,
WAKE 25, with PS1 fixed high. Pass a generated SPI-only configuration to the
probe; motor calibration and servo commands are outside this loop.

Add a shared nonblocking device lock, keyed by SPI bus/device, to the production
`SpiSensor` lifecycle. Probe, runtime worker and axis setup then use the same
lock. A campaign-specific lock alone cannot prevent two sensor users from
resetting one board. Existing processes running older code must be detected as
conflicts before testing; report the owner instead of terminating it silently.
Use the repository's servo campaign lock as an implementation reference and
[Linux `flock`](https://man7.org/linux/man-pages/man1/flock.1.html) semantics.

A small Pi job wrapper records identity/state and launches the probe in an
owned process group with a deadline derived from its recipe. It saves logs to
the attempt directory, allows SIGINT cleanup, and escalates termination only
after a grace period. Forced termination leaves cleanup unconfirmed.

Start the wrapper in a detached session with `setsid`/`nohup` and redirected
stdio, so its deadline remains active if the SSH connection or Mac disappears.
SSH waits by observing the saved job state. Its completion record is written
atomically. Record a deadline expiry or interruption separately, retaining
partial observations and never accepting an interrupted job as a pass.
On reconnect/resume, inspect that
attempt's job identity, completion record and device lock before taking any
action: wait for a live job, collect a completed job, or classify an interrupted
job. Never launch the same attempt twice because an SSH response was lost.
This needs no persistent remote service or job queue.

## Artifacts and measured acceptance

Mirror this directory on the Mac and Pi:

```text
results/imu_loop/<session>/
  state.json
  acceptance.json
  attempts/0001/
    recipe.json
    manifest.json
    job.json
    probe.log
    summary.json
    packets.jsonl
    analysis.json
    decision.json
    coding_agent.log
    verification.log
```

The manifest identifies session/attempt, source commit, driver/probe hashes,
SPI profile and environment. Completed job records include the exit status and
artifact hashes. Download into a temporary local directory, verify the bundle,
then rename it atomically. Retain failure captures and interrupted logs.

The Mac analyzer validates the manifest and cross-checks `summary.json` against
raw packet/report/control events. Recompute unique sequence counts, rates,
maximum host gaps, quaternion norms and finite values; preserve separate gyro
and quaternion freshness. A startup failure leaves stream metrics untested,
with null rates/gaps. Host timestamps describe Pi receipt, not sensor acquisition
latency or Mac/Pi clock synchronization. Modulo-256 loss counts are estimates.

Freeze the current probe acceptance at campaign start:

- A complete product response and exact feature-interval acknowledgements for
  gyro and game rotation; consistent software-component identities across resets.
  SH-2 may return several 16-byte F8 records, including a batched packet. The
  first response remains the compatibility `product_info`; all component IDs
  participate in firmware consistency checks.
- Requested 50 Hz, each measured unique-report stream at least 40 Hz, maximum
  host gap at most 100 ms, finite values and raw quaternion norm 0.9–1.1.
- Valid production-driver samples with independently fresh gyro/quaternion
  timestamps; repeated values may be fresh, repeated sequences may not.
- Two-second drained idle, INT high before GPIO wake recovery, successful
  re-enable and fresh post-idle reports.
- All seven control requests complete with the GPIO wake handshake, and
  cleanup completes. Record commanded/read-back WAKE and observed INT levels
  at the handshake boundaries, alongside control RX bytes and timestamps.

Screen with one 10-second cycle. A promising profile must then pass three
10-second reset/stream/idle cycles and an independent three-cycle, 60-second
confirmation run on the same source revision and SPI profile. Any driver or
profile change invalidates prior confirmation. A CS-only result is diagnostic;
final qualification requires GPIO wake for the user's GPIO25 wiring.

Write the qualified commit and complete `qualified_spi.yaml` to the session
result. The initial profile is 50 kHz with two-byte header tolerance. Evidence
may justify another supported baudrate/preamble, but final confirmation must
use that exact recorded profile. Changing physical pins or lowering the
measurement limits cannot make a campaign pass.

## Choosing the next experiment

Start by running the current startup correction (`af1bfc1`) in GPIO mode. The
previous captures predate that correction and failed before sensor reporting.

| Observed failure | Next useful action |
|---|---|
| GPIO wake timeout | Run CS-only on the same revision/profile once; compare control TX/RX and recorded pin levels. |
| CS-only passes, GPIO fails | Investigate PS0/INT wake timing against the SPI references; request board-pad/continuity evidence if software observations cannot distinguish wiring. |
| Both modes lack product replies | Inspect boot order, full-duplex RX and outgoing control framing; choose one source-supported sequencing/framing test. Pi readback cannot prove MOSI reaches the board. |
| Invalid header | Use captured header bytes to test the specific preamble/framing hypothesis; change one transport parameter at a time. |
| Product succeeds, feature acknowledgement fails | Check FD/FC payload lengths, intervals and full-duplex packet handling; reproduce the defect locally before patching. |
| Feature acknowledgements succeed, fusion remains invalid | Separate missing reports from zero accuracy or invalid norms; report required physical movement/calibration rather than accepting normalized bad data. |
| Slow reports, repeated sequences or stale resume | Check packet draining, sequence wrap and receipt timestamps; test a bandwidth/timing change only when captures support it. |
| Cleanup or ownership failure | Resolve resource ownership/cleanup before another hardware job. |
| All screening gates pass | Run independent confirmation with unchanged revision/profile. |

Use a structured coding-agent decision containing action, evidence locations,
hypothesis, expected outcome, falsification condition, next recipe and source
reference. Allow `accept_result`, `run_test`, `patch_driver` or
`needs_hardware_action`. `accept_result` is valid only when the independent Mac
gates pass in GPIO mode; it makes no code changes and advances confirmation.
Passing tests do not require artificial patches. Failed or CS-only results
cannot be accepted as qualification.
The agent also receives saved bench instruments and any validated, unexecuted
experiment. The current bench defaults to a multimeter. It must propose applicable
continuity/voltage checks before requiring an unavailable logic analyzer, and
describe missing evidence rather than claiming all possible code changes are
exhausted. `--hardware-tools` updates this context on run/resume and invalidates
the prior review without asserting that a physical wiring change occurred.
Validate recipe arguments against a finite set of supported modes, preambles,
baudrates and bounded durations; construct SSH commands from validated values.

For a patch, permit only `wr2/sensing/bno085.py` and
`tests/test_probe_bno085.py`, requiring both a repair and a regression test.
Freeze the probe, supervisor, analyzer, schema, acceptance file and physical wiring. Validate the diff,
rerun relevant tests and require one new local commit before publishing it.
Use the existing Mac coding-agent invocation/structured-output pattern.

Identical failed revision/profile recipes are not retried without a new
observation or a stated reproducibility check. The default budget is
20 hardware attempts and two hours, with a per-agent timeout. Exhaustion records
`budget_exhausted`, never `passed`. A physical dependency records
`needs_hardware_action` with an exact measurement or wiring check and retains
all state for resume.

## Implementation and verification

Files:

- `wr2/agents/bno085_test_loop.py`: Mac commands `run`, `status`, `resume`,
  `stop`; SSH/SCP lifecycle, durable state, decision validation and internal
  bounded Pi job execution.
- `wr2/tools/analyze_bno085.py`: pure local artifact validation, measured
  acceptance and failure classification.
- A small structured decision schema beside the supervisor; extend the
  existing probe only for missing observations and shared resource ownership.
- Focused runner/analyzer tests using captured artifacts and fake SSH/jobs.

Verification:

1. Build the analyzer first. Verify both recorded 15:05 captures fail startup
   with untested streams; reject mismatched hashes and false passes.
2. Add one Mac-to-Pi run and artifact return. Verify an exact committed revision
   executes and exit 1 still returns a complete failure bundle.
3. Add bounded jobs and ownership. Verify overlapping jobs are refused,
   interruption cleans up, and lost SSH/partial transfers never duplicate a job.
4. Add the deterministic GPIO/CS-only comparison and confirmation stages.
   Verify CS-only cannot finish GPIO qualification or reuse old confirmation.
5. Review every result with Codex. Verify pass acceptance, repair allowlist,
   frozen gates, real regression tests, commit identity and failed-patch rejection.
   Exercise repair → verification → Git push/pull → new test with a local bare
   Git remote, including dirty/divergent deployment failures and immutable old
   worktrees.
6. Exercise the complete loop on `wrdev.local`; verify screening and independent
   confirmation artifacts before reporting that the driver works on the Pi.

## Run from the Mac

Use SSH-key access with an already verified host key for
`leeygang@wrdev.local`. Enable Pi SPI and use the board-test guide's existing
device permissions. Stop other IMU/SPI users before testing; conflicting users
are reported and remain running. The Mac coding-agent step uses the installed,
authenticated Codex CLI, as in the walking loop. The Mac needs push access to
this repository's `origin`; the Pi needs Git and read access to its `origin`.
Check these prerequisites from the Mac terminal:

```bash
ssh leeygang@wrdev.local true
codex exec --ephemeral "Reply with OK"
```

Run from a clean, committed Mac checkout. The commands below install the Mac
test dependencies through the project's existing extras; the runner provisions
the Pi snapshot's locked Python 3.10 runtime environment automatically.

```bash
# Validate and preview without SSH, source uploads or a new worktree.
uv run --extra dev --extra sim python -m wr2.agents.bno085_test_loop run --dry-run

# Start the autonomous campaign; keep this foreground Mac process running.
uv run --extra dev --extra sim python -m wr2.agents.bno085_test_loop run --host wrdev.local

# Query from a second Mac terminal.
uv run --no-sync python -m wr2.agents.bno085_test_loop status --latest
uv run --no-sync python -m wr2.agents.bno085_test_loop status --latest --json

# Request cleanup of an active job or coding-agent turn.
uv run --no-sync python -m wr2.agents.bno085_test_loop stop --latest

# Adopt an existing job and continue after interruption/connectivity recovery.
uv run --no-sync python -m wr2.agents.bno085_test_loop resume --latest

# Resume a physical dependency with the actual new observation.
uv run --no-sync python -m wr2.agents.bno085_test_loop resume --latest \
  --note "Verified continuity from physical pin 22 to the board PS0 pad"

# Reconsider a paused decision with the available instrument constraint.
uv run --no-sync python -m wr2.agents.bno085_test_loop resume --latest --hardware-tools multimeter

# Obtain a steady PS0 LOW window for a multimeter, using the existing snapshot.
uv run --no-sync python -m wr2.agents.bno085_test_loop meter --latest
```

Use `--session-id ID` to select a particular campaign. Connection overrides are
`--user`, `--port` and `--remote-repo` on `run`; resume uses the saved target.
Defaults are 20 hardware attempts, 120 active minutes and 15 minutes per coding
turn. `--max-attempts` and `--max-minutes` set budgets on run or explicitly extend
them on resume; `--codex-path` and `--codex-timeout-minutes` configure a new run.
A new revision/profile always starts with GPIO screening. CS-only is diagnostic.
`--hardware-tools` accepts `multimeter`, `logic-analyzer`, `oscilloscope` or
`none`; the selected instruments persist in campaign state.
Every completed campaign test enters `reviewing`, prints the Codex summary and
saves `decision.json`. Validated repairs create one commit, publish the campaign
branch, and deploy the confirmed SHA before the next test. Passing GPIO results
advance the unchanged screening/confirmation gates. A cached validated review
is reused after a dropped connection, so a repair is not applied twice.
`meter` is an operator measurement command for a stopped campaign with a deployed
snapshot. After the board guide's power-off continuity/strap checks, it runs
transport startup with report enabling skipped, drains startup traffic and holds
PS0 LOW for twenty seconds while printing GPIO levels. A failed SPI startup/drain
after GPIO setup leaves a voltage-only window with no verified idle baseline.
Its output streams immediately, and resources close on completion or interruption.
It neither advances nor qualifies the campaign; normal probe gates are unchanged.
It also emits `wake_timing` with the first observed INT LOW, last observed HIGH,
maximum pre-response polling gap and baseline validity. INT is polled every
0.5 ms before the first LOW; one-second display lines alone cannot establish
whether the driver's 500 ms acknowledgement window was met.

Exit codes: **0** qualified, **2** budget exhausted, **3** physical observation
needed, **4** infrastructure/validation error, **130** stopped. A probe's own
exit 1 is collected and analyzed; it is not a supervisor infrastructure error.
The successful session records `qualified_commit` and `qualified_spi.yaml`.
Its commits remain on the local `imu-loop/<session>` branch/worktree. Applying
the qualified profile to the active robot is a separate deployment action.

The test suite uses the two original failed captures, a stationary SH-2 board
model driving the actual probe, fake SSH failures and local execution of the
real launch/reservation scripts with a fake worker. No unit test accesses GPIO.

```bash
uv run --extra dev --extra sim pytest tests/test_probe_bno085.py \
  tests/test_analyze_bno085.py tests/test_bno085_test_loop.py tests/test_setup_imu.py
```

SSH outcome semantics follow the
[OpenSSH manual](https://man.openbsd.org/ssh.1#EXIT_STATUS). Detailed current
probe behavior and wiring are in [the board-test guide](../hardware/bno085_board_test.md).
