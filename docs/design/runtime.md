# WR2 Raspberry Pi runtime

The runtime follows ToddlerBot's robot/backend/policy/runner separation and
WildRobot's independent USB bus workers. It runs a deterministic ONNX actor on
the Raspberry Pi CPU at the trained 50 Hz period. The Pi installs NumPy, YAML,
ONNX Runtime, x-io Fusion, pyserial, spidev and RPi.GPIO; training, MuJoCo and ZMP planning
are unnecessary on the device. Raspberry Pi 4/Ubuntu GPIO/SPI access follows
the existing WildRobot spidev/RPi.GPIO implementation.

## Export on the training/development machine

The [December comparison](wr2_fresh_result_20261221.md) selected the restored
November weights as the baseline for the December assembly. The Mac already
has the exported bundle under `results/runtime/wr2_cad20261220_restored40m`.
To rebuild it on a machine with the training results, choose a new output
directory if this directory exists.

```bash
uv sync --extra training --extra export --extra dev
uv run --no-sync python -m wr2.tools.export_policy \
  --run-dir results/wr2_walking/wr2_cad20261220_from40m_seed3 \
  --checkpoint results/wr2_walking/wr2_cad20261220_from40m_seed3/initial_params \
  --output results/runtime/wr2_cad20261220_restored40m
```

Select an evaluated intermediate or final checkpoint explicitly. The +40M
checkpoint above is the [reviewed forward candidate](wr2_cad_continuation_result_20261128.md);
exporting it does not establish hardware qualification.
The exporter supports the current Brax Paper SiLU/tanh-normal actor and refuses
existing output directories, mismatched models, other backends and altered run
configurations. Use the checkout matching the training model. Both Brax pickle
artifacts and Orbax checkpoint directories within the recorded run are accepted.

The exporter converts Flax dense weights directly into ONNX Gemm/SiLU/tanh
operators and checks outputs against Brax deterministic inference before
publishing the bundle. The observation normalizer is embedded when enabled.
There is no intermediate Torch model. The bundle includes hashed ONNX, contract,
effective training YAML and run metadata, plus checkpoint provenance and the
export parity error. Loading checks artifact integrity, installed model hash,
joint order, limits and actor dimensions.

```bash
uv run --extra runtime python -m wr2.policies.run_policy \
  --bundle results/runtime/cad20261127_40m --dry-run --max-steps 500
```

Dry-run uses ideal target-following mock I/O without wall-clock pacing. It checks
the executable loop and logging; it cannot establish balance or hardware timing.

## Exact Paper contract

`wr2_paper_euler_v1` distinguishes the actual Paper checkpoint layout from the
older generic `wr2_proprio_v5` projected-gravity documentation. It contains:

- sine/cosine phase and three commands;
- all 21 joint positions relative to the recorded observation home;
- all 21 joint velocities, twelve historical residual actions, torso gyro,
  unwrapped torso Euler angles, and optional heading-error sine/cosine;
- fifteen frames, newest first, with zero-initialized history.

With heading enabled, the actor has 1005 inputs and twelve leg outputs. The
bundle freezes observation home separately from action center: the current
model-home hip-pitch experiment changes the latter. Inactive actuators hold the
observation home. Deterministic inference returns `tanh(mean)`, then targets are
`action_center + 0.25 * action`, clipped, quantized and slew-limited as trained.
No additional action smoothing or multi-unit command deadband is introduced.

Paper transition timing is preserved deliberately. Reset and the first
post-physics observation both have phase zero. `_paper_step` builds the next
frame using its old `last_applied_action`; the observation feedback therefore
lags emissions by `training_action_delay_steps + 2` ticks. The contract preserves
that history independently of the chosen physical transport delay. This is
verified against native reset/step observations and targets rather than inferred
from a feature's name. Training behavior is unchanged.

The current CAD run has `s=0.830603360`: commands are scaled by `[1/s,1/s,s]`,
joint velocities by `0.05*s`, and gyro by `s`. Its gait cycle is 0.60 physical
seconds. Runtime retains the trained 20 ms tick. Preparation follows TB's two
seconds of interpolation and five seconds of holding, scaled by `s`.
Standing and command changes keep the phase and heading clock running.

## Install and configure the Pi

Copy the repository at the matching model revision and the exported bundle to
the Pi. Enable its existing SPI interface and grant the runtime user access to
the three serial devices, `/dev/spidev0.*` and GPIO through the established
WildRobot Ubuntu setup. Stable USB by-id/by-path names prevent port reordering.

```bash
uv sync --locked --python 3.10 --extra runtime
cp -n wr2/descriptions/wr2/motors.yml.example wr2/descriptions/wr2/motors.yml
```

`motors.yml` holds the physical build configuration. Set its shared top-level
`direction` to `+1` or `-1` after measuring the installed unit polarity; leave it
`null` until that test is complete. The loader applies it to all servo commands,
joint-position feedback and joint velocities, and rejects per-servo direction
overrides. Each joint record contains its physical `id` and `zero_unit`, the
absolute raw servo unit at MJCF joint angle 0 radians. The mapping is
`joint_rad = direction * (raw_unit - zero_unit) * resolution`; there is no
separate center angle or calibration flag. The loader requires a finite
`zero_unit` within 0–1000 for every HTD-45H joint. Measure each zero against
the corresponding physical joint's model-zero pose.

WR2 uses **19 bus servos**. The neck and head use other hardware. Leave
`neck_yaw` and `head_pitch` out of the HTD-45H configuration. The walking
backend ignores legacy entries for both, even if calibrated. These joints
receive no reads, torque changes or targets. The trained 21-position and
21-velocity arrays still include them at the recorded home pose with zero
velocity. Keep them stationary at home during trials. Moving them separately
would invalidate that assumption.

All twelve leg ranges must fit 0–1000 units. On this build the shoulder
pitch limits extend past electrical travel by 1 unit on the left and 16 on
the right. Both shoulder pitches are inactive in the policy. For these two
only, the loader checks that the trained home pose is reachable. Preparation
interpolates from the measured pose to home, and each commanded target still
has to pass the joint and electrical checks. No measured zeros are shifted.
Check physical clearance under support before enabling torque.

The sensor-to-torso quaternion
defaults to the bundle/model. The [mounted calibration wizard](../hardware/icm45686_calibration.md)
verifies the physical `imu.axis_map` in `motors.yml` and measures a fixed
`imu.level_quat_wxyz` tilt correction in the nominal torso frame.

Three bus owners operate independently at 115200 baud with a 6/6/7-servo split.
They round-robin encoders, stagger temperature/voltage/torque-enable reads and
keep one pending target per board. The supported walk stops before replacing
an outstanding queued target. Identical targets can skip redundant writes.
Encoder velocities use the
actual intervals between successful replies. The command duration is 20 ms,
matching WR2's low-load qualification protocol. Command submission, completion
and queue latency are recorded separately.

The default IMU is the ICM-45686 on SPI0/CE0, mode 3 at 1MHz, with kernel chip
select and optional INT1 GPIO17. Its worker acquires acceleration/gyro at 200Hz,
applies measured bias/scale and the physical mounting map, and runs x-io Fusion
in the torso frame. It publishes wxyz torso-to-world orientation and rad/s torso
gyro after Fusion's three-second initialization. The policy consumes the latest
sample at 50Hz. Actual receive intervals drive the estimator; a gap above 50ms
faults the worker. Samples are never refreshed by reading cached state. Initial
heading is zeroed without removing roll/pitch. Six-axis yaw is relative and
drifts; no magnetometer is used. Measured gyro/accelerometer calibration and
robot axes are required before arming. See
[ICM calibration and verification](../hardware/icm45686_runtime.md).

Existing BNO085 configurations remain supported using `imu.sensor: bno085`
(also inferred for the old SPI configuration). They retain the original
manual-CS, wake/reset and packet handling with separate game-quaternion/gyro
timestamps. ICM and BNO boards share one exclusive SPI0/CE0 device lock.

For board-port mapping, isolated ID programming, and movement or zero-unit
calibration of selected servos, use [the servo setup tool](../hardware/servo_setup.md):

```bash
uv run --no-sync python -m wr2.tools.servo_setup
```

For ICM gyro/accelerometer calibration and robot axes, follow the
[ICM guide](../hardware/icm45686_runtime.md). `setup_imu` dispatches ICM axis
measurement to that tool; legacy BNO builds retain their original interactive
[IMU setup](../hardware/setup_imu.md):

```bash
uv run --no-sync python -m wr2.tools.setup_imu
```

## Check connections on the Pi

On `wrdev.local`, support WR2 and keep it still. Power all three USB boards,
the servos and the IMU. Stop other servo and SPI programs before running the
check from the WildRobot2 checkout. It uses `fuser` from the Debian/Ubuntu
`psmisc` package. This command installs the locked runtime dependencies
on first use, including when `.venv` is empty.

```bash
uv run --locked --python 3.10 --extra runtime python -m wr2.tools.check_hardware
```

The check reads the installed `wr2/descriptions/wr2/motors.yml`. Use
`--config PATH` for a different hardware file. No policy bundle, calibrated
zero units or IMU calibration is required. The check leaves servo IDs, torque,
targets, calibration and timing qualification unchanged.

- **OS setup.** Check Linux, Python 3.10 or newer, `fuser`, the runtime
  imports and ONNX Runtime CPU support. Inspect the current user's read/write
  access to the three configured serial ports, `/dev/spidev0.0` and, for
  INT1, `/dev/gpiomem`. The report includes the Pi model, distribution,
  kernel, architecture and group membership. Missing devices and denied
  permissions have separate diagnostics. Run as the user who runs the policy.
- **Servos.** Each USB board is scanned twice for IDs 0–253. Expect six IDs
  on each leg and seven on the upper body. The report names missing,
  misplaced, unexpected or unstable IDs and shows encoder units, supply voltage,
  temperature and torque state. Check a missing board with
  `ls -l /dev/serial/by-id/`. An ID scan cannot distinguish two devices
  sharing one address on a single bus or confirm which linkage an ID moves.
- **IMU.** The [ICM probe](../hardware/icm45686_board_test.md) checks the
  device ID, resets and configures the sensor, collects two seconds of raw
  accelerometer and gyro reports, then checks idle and restart. It checks
  INT1 on GPIO17 unless `spi.int_pin` is null, in which case it reports that
  the interrupt check was omitted.

To inspect setup without opening the buses or resetting the IMU, use

```bash
uv run --locked --python 3.10 --extra runtime python -m wr2.tools.check_hardware --os-only
```

Use `--no-sync` only after installing the runtime dependencies. If PyYAML
is missing, the checker cannot read `motors.yml` and skips the configured
USB and GPIO checks. Install the dependencies before editing port mappings.

The OS check still needs the USB adapters connected to verify their device
paths. It reports the CPU governor and temperature when available and decodes
current and previous undervoltage or throttling from
[`vcgencmd get_throttled`](https://www.raspberrypi.com/documentation/computers/os.html#vcgencmd).
These readings are advisory. If SPI0 is missing, check
[SPI enablement](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#spi)
and reboot after changing the boot configuration.

Exit code 0 means all requested checks passed, 1 means a check failed, and
130 means interruption. The command saves `summary.json` under
`results/hardware/<timestamp>/` with a separate `os` section. The full run
also saves raw IMU evidence. Use `--output PATH` to choose a new directory.
This short check does not qualify 50 Hz runtime timing.

## Read-only qualification and supported trials

### 1. Verify forward accuracy from the Mac

From the repository root, keep motor power **off**, stop competing controllers
and support the torso near upright. Reposition the support slightly. Use the
digital level on a [flat shoulder pad](../hardware/icm45686_calibration.md#use-a-single-axis-digital-level)
with its base pointing from back to front, in absolute degrees.

```bash
uv run --extra dev python -m wr2.tools.calibrate_icm45686 wizard --host wrdev.local --one-test
```

Choose **3** for front to back, **2** to verify with a fresh reading, then
**s** at the servo prompt to skip zeroing. Enter the angle in degrees,
positive for front lower and negative for back lower. Leave WR2 untouched
for about 3 seconds of startup and 10 seconds of measurement.
Verification checks the current calibration without changing it. Look for
**Verification passed** and an error within ±1°. Press **q** at the main
menu to download results to `results/imu/icm45686_calibration/<session>/`.

### 2. Collect read-only timing from the Mac

Keep WR2 secured with the feet unloaded. Power the Pi, IMU and all 19
servos so they can answer reads. Ensure torque is off, stop other SPI and
USB controllers and keep a hardware power cutoff accessible. The following
command never changes servo torque or sends a movement target.

```bash
uv run --extra dev python -m wr2.tools.qualify_runtime --host wrdev.local
```

Both Mac commands support `--dry-run` for an offline preview. On a real
run they publish an isolated revision branch and use a pinned Pi checkout,
leaving the installed checkout unchanged. The timing launcher copies the
validated ONNX bundle and takes a snapshot of the Pi's installed
`motors.yml`. It collects 1,500 ticks at 50 Hz (about 30 seconds after
startup). It returns the configuration snapshot, manifest, raw ticks and
`summary.json` under `results/runtime/qualification/<session>/` on the Mac.
The report checks the 19 encoder ages, health ages, torque states, IMU sample rate and
freshness, inference and loop timing, zero servo target submissions and
clean shutdown. In standalone diagnostics, `--stand`, `--measure-stand` and `--walk`,
all sensor readings and timing findings are warnings. This includes a
tick interval over 25 ms, stale feedback, repeated samples and an early
sensor fault with a clean shutdown. `diagnostic_only` in `summary.json`
indicates this mode. A completed diagnostic never authorizes motion.
Interrupts, unexpected commands, invalid session evidence or unconfirmed
shutdown still block the handoff to the next process.

Read-only operation leaves existing torque unchanged. `torque_on_samples`
counts distinct feedback timestamps per affected joint. Repeated snapshots
of the same sample count once. A clean read-only shutdown only confirms
that the workers closed.

**Support the full weight of WR2 before starting any powered test.** After
the read-only stage, the Pi initializes every powered attempt with torque
off, including retries. This can release a joint **before the motion
prompt**. The Pi checks the configured IDs, modes and travel limits, then
sends torque-off to servos still on or missing a torque reply. It verifies
release with up to three retries and records the attempts under
`initial_torque_reset`. Already-off servos need no write. Unconfirmed
release blocks arming. The reset leaves servo zeros, EEPROM and policy
targets unchanged. The Pi measures the starting pose again before motion.

Runtime and alignment share [ServoIO](../../wr2/actuation/servo_io.py).
The default is one attempt and up to three retries. Walking uses
[single-attempt streaming writes and cache-aware polling](#walking-servo-requests).
Stop requests, pending commands and the watchdog take priority.
Torque release has its own retry budget. Only a valid response updates the
position timestamp. The leg and upper-body age limits are 100 ms and
250 ms. After initialization, the read-only loop keeps collecting if
valid cached servo readings exceed their age limits. During `--walk`
preflight, both hosts treat late or missing encoder and health readings as warnings.
The Mac prints one warning per joint and reading type after collection.
Look for `stale_encoder` and `stale_health` in `summary.json` for the first
affected tick, number of late ticks, peak age and limit.

If a servo does not reply within its retry budget, the read-only worker keeps
polling the other servos and returns to that ID on the next sweep.
`missed_replies` counts unanswered attempts, including timeouts. A cached
reading keeps its actual timestamp. When the first reply is still missing
after the five-second startup wait, the raw value and timestamp are
`null` in `hardware.buses`. The `missing_feedback` warnings count affected
ticks by joint. A missing torque reading stays unknown.

For timing only, the read-only actor uses zero position error and zero
velocity for joints without an encoder reading. See
`hardware.neutral_input_joints` for those joints. Their policy inputs
are placeholders. The next valid reply restores measured inputs.
[ToddlerBot's bulk reader](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_control/dynamixel_client.cpp#L221-L263)
also continues after missing replies. WR2 uses the policy home for a neutral
input because a raw HTD encoder value of zero represents an endpoint.
The read-only process discards all targets and cannot enable torque.

Walking preflight checks the integrity of the log and reports incomplete
sensor collection as a warning when shutdown is confirmed.
The Pi checks fresh feedback again before enabling torque. During powered
`--walk`, a late encoder on a responding board triggers a
[per-joint hold](#walking-servo-requests). Delivery, elbow comparison and
standalone measurements retain their own freshness checks.

On a failed run, the summary retains metrics from completed ticks. The fault
message gives the age at the rejected tick, which can be higher than the last
logged age. `position_misses` counts requests with no valid position reply,
including failed retries. `position_recoveries` counts reads that succeeded
after one or more misses. Both counters include startup. `max_position_read_s`
includes consecutive retries within one read call. If a command interrupts
the read, the resumed call is timed separately. `io_retries` reports extra
reads and writes per worker bus. `shutdown_complete` records cleanup separately.

For a stale IMU failure, keep WR2 supported with servo power on, torque off
and other controllers stopped. Run the read-only workload with tracing from
the Mac.

```bash
uv run --extra dev python -m wr2.tools.qualify_runtime --host wrdev.local --diagnose-timing
```

The read-only IMU age and sample gap thresholds remain 50 ms. The walking
preflight reports repeated samples as warnings. Delivery and the elbow
comparison require a new sample every tick.
`max_imu_age_s` covers completed ticks. `imu_fault.age_s` records the
ages rejected by the runtime. `imu_stalled_ticks` lists zero-based indices
where the sample counter or timestamp failed to advance. A sample gap
measures two received reports, so it cannot include an unfinished wait.

The diagnostic uses the same tracer as the standalone ICM probe. It keeps
the last 64 intervals of at least 10 ms in `imu_timing_events`, including
Python garbage collection, SPI reads, sample calls and time between polls.
Compare their monotonic timestamps with `fault_time_s` and `imu_poll`, which
records the last completed poll and consecutive polls without data. A long
register read can include scheduling delays. Overlapping intervals must
not be added together. With `--walk --diagnose-timing`, the Pi also records
the powered portion separately in `walk.json`.

WildRobot's `servo_io_worker.py` gives encoder reads priority when the oldest
position reaches 70% of the configured age limit. WR2 follows that rule at
70 ms on either leg and 175 ms on the upper body. Like WildRobot's retry
queue, WR2 preserves an interrupted encoder read. It sends the pending
command first, then retries the same servo before advancing to the next ID.
The original three-retry budget spans those interruptions. The worker keeps
the delayed health request at the front of the
queue and services it within one sweep so health checks continue under load.

ToddlerBot's Dynamixel client supports bulk reads. WR2 polls individual
HTD-45H IDs. For position, voltage, temperature and torque state, the driver
returns as soon as it receives a checksum-valid frame with the requested ID,
command and data length (Hiwonder Bus Servo Communication Protocol, Table 4).
An echo, partial reply or bad checksum cannot refresh the reading.

The template's timing limits are provisional measurement limits. Inspect the
per-joint and separate IMU ages under all three buses operating together, then
characterize command delivery under supported motion. Set operational limits
from those measurements and mark `timing.qualified` when reviewed.
Read-only sessions build the actor observation, run ONNX inference and log predicted
actions on every tick, so this check includes policy and logging work. These
actions are not sent to hardware; it is a timing test, not a balance evaluation.
They never enable, disable or move servos, including on exit. Fresh valid
encoder, gyro/quaternion and health samples are required before startup succeeds.

#### Compare Python and Rust without commanding the motors

After [deploying and testing the Rust build](../../scripts/deploy_wrdev.sh),
keep WR2 supported with feet unloaded, torque off and all three servo buses
and the IMU powered. Stop other USB and SPI controllers. From the Mac run

```bash
bash scripts/compare_wrdev.sh
```

The launcher reads the verified Pi build path and binary digest from
`build/wrdev/deploy.log`. It uses the installed motor configuration and
standing pose, falling back to the deployed session pose if there is no
installed pose. Both runners use the same ONNX Runtime library, policy bundle,
0.06 × scale forward command, half tempo, zero software delay and 50 Hz tick.
Python runs first and last, with two Rust runs between them to balance
time-order effects. Each run records 1,500 ticks and replays them offline.
The comparison leaves existing torque unchanged and never sends a target.

Look in `results/runtime/comparison/<run>/` for the collection log and
`traces/comparison.json`. Review each trial's qualification errors and
warnings alongside the pooled metrics. The analyzer measures absolute tick
period error, feedback age at observation assembly and the spacing of new
encoder timestamps seen by the policy. A cached reading counts toward
repetition, never as a new sample. Periods never cross process boundaries.
The policy time includes observation processing and target generation.
This test cannot measure command delivery or authorize powered operation.

### 3. Supported command delivery from the Mac

The read-only pass checks the input side. The optional delivery stage
measures command queuing, serial write completion, encoder response and
torque release using the installed boards. **This stage moves all 19 servos.**

Secure the torso in a rigid support that carries the robot's weight with
both feet clear. Allow the limbs and waist to move freely and support
them through torque release. Keep a physical power cutoff within reach.
Stop other servo and IMU programs. Start with the servo supply on and
torque off. Keep the separately controlled head and neck at home.

```bash
uv run --extra dev python -m wr2.tools.qualify_runtime --host wrdev.local --delivery
```

Add `--dry-run` for a local preview with no SSH or hardware access. Without
`--delivery`, `--elbows`, `--stand`, `--measure-stand` or `--walk` the command stays read-only.

1. The Mac collects a fresh 1,500-tick read-only run using the same pinned
   code, bundle and hardware snapshot as the delivery test. Failure stops
   the sequence. The Pi checks the bus owners, servo IDs, position modes,
   configured travel limits and torque-off state.
2. Inspect the fixture. Press **Enter** to cancel or type **ARM** and press
   Enter to authorize the stroke and any position retries. There are no prompts while
   torque is enabled. Cut power immediately on unexpected motion.
3. WR2 holds the nearest legal position for 1 s, moves each joint 10 units
   (2.4°) toward the interior of its allowed range over 0.2 s, holds for
   1 s, returns over 0.2 s and holds for 1 s. The workers then release and
   verify torque. The walking policy runs to exercise inference load. Only
   the fixed test trajectory supplies commands.

Passive encoder readings can lie just outside the model's command range.
The recorded resting pose needed at most one encoder unit of correction.
WR2 preserves the measured observations and projects the first hold into
the model and electrical limits before enabling torque. A correction
larger than the trained step limit is rejected. This short test also
limits initial correction to the existing five-unit setup tolerance
(1.2°). Reposition the supported robot with power off if the pose fails
preflight. The total displacement from the passive pose can reach 3.6°.

The test uses one raw unit per 20 ms tick (12°/s), below WR2's 20°/s
setup speed. It checks the last three distinct encoder readings during
each hold against the five-unit tolerance. The median must also move at
least five units in the commanded direction on both legs of the stroke.
The workers record actual writes and duplicate holds
separately. Missing or replaced batches, failed release, and moving batches
that take longer than one control period from submission to write completion
fail the test. The normal tilt, health, freshness and loop checks apply.

If either position check fails, the bus worker resends the unchanged target
once to each affected servo. The other servos hold their targets. The test
continues at 50 Hz for one second, then checks three distinct encoder samples
received after the write. It stops retrying as soon as the checks pass.
Each of the three holds allows up to three retries, adding at most nine
seconds of powered hold time. If the last retry fails, the test stops and
releases torque. Stale feedback and safety faults stop the test immediately.

ToddlerBot sends grouped Dynamixel targets in `DynamixelClient::sync_write`.
WR2 skips identical HTD targets during normal operation. Only the attended
delivery test overrides that behavior for a failed joint. The previous
target stays fixed throughout the retry, with no extra reversal or overshoot
command. This leaves the walking policy and the paired elbow comparison
unchanged.

Review `delivery.json` alongside the read-only `summary.json` in the Mac
session directory. Check `passed`, `release_verified`, the per-bus timing
maxima, and the measured positions for all three holds. `position_retries`
shows the phase, target, before/after readings, travel and outcome.
`position_retry_writes` counts these resends separately from stroke writes
and `io_retries` counts communication retries. The detailed
`delivery_trace` timestamps measure host queueing and serial writes.
Encoder readings show the mechanical response separately. A pass covers
this small supported motion only. It leaves `timing.qualified` unchanged.

#### Attended Rust delivery test for all 19 servos

For the +186.68M walking experiment use the [matching Rust deployment,
delivery and walk commands](rust_supported_walk.md). The original fixture
commands below use the older actor and a separate build cache.

Use the [Rust deployment script](../../scripts/deploy_wrdev.sh) first. It builds
and tests the pinned release in a new Pi directory without accessing hardware.
The Mac launcher checks the deployment log, source revision, binary and bundle.
Run this test separately from the Python procedure. It exercises the same
small stroke, including the previously short-travelling right elbow, ID 42.

1. **With servo power off**, inspect ID 42 for binding and clearance over the
   entire test range. Do not proceed if that check fails. Secure the torso in
   a rigid fixture with both feet unloaded. Clear the waist and limbs, support
   the forearms through release, leave the head at home and keep the physical
   power cutoff within reach. Stop all other hardware programs.
2. From Mac Terminal run `bash scripts/qualify_rust_delivery.sh`. Once the
   mechanical checks are complete, power the boards and servos with torque off.
   Startup begins automatically. The Pi verifies the installed IDs,
   EEPROM limits, position mode, calibration and torque state. Keep WR2
   fully supported. A complete scan allows the Pi to release residual
   torque and verify torque OFF. An incomplete scan produces warnings
   and the Pi leaves torque unchanged for the 1,500 read-only ticks.
   It then scans all 19 servos again before the countdown. Fresh, valid
   live feedback is required before torque enable.
3. Inspect the displayed initial positions, holds and outward targets.
   Initial correction is at most 1.2°, followed by up to 2.4° of travel.
   **The fixture stroke starts automatically after a five-second countdown.**
   Press Ctrl-C to cancel. The Pi rechecks the pose and retains the previewed direction across small
   encoder changes. If the pose moves more than five units or that stroke
   no longer fits, it displays a fresh preview and countdown with torque
   off. Once armed it holds for 1 s, moves one unit per tick for
   10 ticks, holds 1 s, reverses over 10 ticks, holds 1 s and releases.
   Each failed hold allows up to three extra one-second holds with only
   the affected servos receiving the same target again. The actor output
   never drives the servos. **Cut power immediately on unexpected motion
   or unverified release.** Do not start a second trial automatically.
4. Review `results/runtime/rust_delivery/<run>/run.log` and
   `traces/delivery.json` on the Mac. The
   [independent verifier](../../wr2/tools/assess_rust_delivery.py) checks the
   captured feedback, command sequence, measured travel, timestamps and
   per-servo release results before writing `traces/summary.json`. Delivery
   timing covers the 20 movement ticks only. A stationary hold and a retry
   cannot lower the measured write latency. A run interrupted before arming
   provides no release evidence. Keep `timing.qualified` unchanged.

The [ToddlerBot implementation](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_control/dynamixel_client.cpp)
uses grouped Dynamixel commands. WR2 has three parallel bus owners issuing
individual HTD writes. Each board has to complete every command within 20 ms.
These times measure host-side completion. The three distinct post-write
readings at each endpoint provide separate evidence of physical travel.
This trial cannot qualify standing, loaded walking or independent balance.

### Repeat with 18 moving servos and the right elbow holding home

From the Mac repository root, use the same fixture and cutoff precautions
as above. Let the right elbow cool first. Keep all 19 servos connected,
powered and initially torque off. Support the right forearm without resisting
its alignment to home, and keep it clear through torque release.

```bash
uv run --extra dev python -m wr2.tools.qualify_runtime --host wrdev.local --delivery --hold-42
```

The launcher repeats the read-only check. The prompt shows the right elbow's
starting position, calibrated home and expected travel. **Check clearance
along that entire path** before typing **ARM**. Press Enter to cancel.
The forearm can start away from home. A pose change of more than five units
while waiting for confirmation cancels the test.

1. All 19 servos enable torque at the nearest legal hold. ID 42 must map to
   the inactive `right_elbow_pitch` joint. Its calibrated zero must match
   the [walking policy](../../wr2/policies/walk.py) home within the model
   and servo limits.
2. Only ID 42 moves toward home, one encoder unit every 20 ms (12°/s).
   For example, moving from 513 to 503 takes ten ticks (0.2 s). This follows
   ToddlerBot's preparation trajectory from initial to reference positions
   in `toddlerbot/policies/mjx_policy.py`, using WR2's supported test speed.
3. WR2 holds for one second. The final three distinct elbow readings must
   all be within five units of home (498–508 for a target of 503). The
   initial hold allows up to three position retries. If the elbow still
   falls short, the test stops before the other 18 servos begin their stroke.
   During the stroke, any elbow hold error above five units stops the test.
   Cut power on unexpected motion, binding or heating.

In `delivery.json`, check `held_home.preflight_units` for the two passive
readings, `alignment_ticks` and `alignment_writes` for the planned and
delivered ramp, and `settling_units` for the three readings. The 120 movement
writes per bus for the stroke exclude alignment and retries. A pass covers only this
alignment and hold for ID 42. Its earlier travel failure remains open.
Review the results before further powered trials and leave `timing.qualified`
false. Omitting `--hold-42` exercises all 19 joints.

### Dedicated elbow comparison

Use this diagnostic for repeatable short travel on right elbow pitch (ID 42).
It compares the left elbow (ID 32) at the same time. It leaves calibration,
qualification and the full delivery test unchanged.

1. With servo power off, secure the torso and both upper arms to a fixture.
   Keep the feet unloaded. Match the forearm orientation and loading on the
   two sides. Remove contact with supports, cables and the body throughout
   the stroke. Allow **at least 10° of clearance each way** from elbow zero.
   Make sure both forearms can safely settle when torque releases.
2. Start near calibrated zero, within five encoder units (1.2°) on each
   elbow. On this build left zero is 475 and right zero is 503. Power all
   19 servos for reads, with torque off. Stop other servo and IMU programs.
   Have an operator at the power cutoff.
3. From the Mac repository root run

   ```bash
   uv run --extra dev python -m wr2.tools.qualify_runtime --host wrdev.local --elbows
   ```

   Add `--dry-run` for an offline preview. The live run begins with the same
   1,500 read-only ticks and servo preflight as `--delivery`. The powered
   stage opens only the upper-body bus and IMU. Its worker contains only
   IDs 32 and 42. The remaining 17 joints stay unpowered by the test.
4. Press Enter to cancel or type **ARM** and press Enter when clear. After
   alignment, each elbow moves from calibrated zero to an offset and back.
   The first stroke increases the left raw position and decreases the right
   as in the original delivery test. Each pair then reverses those signs.
   Cut power immediately on unexpected movement.

| Excursion | Left endpoints | Right endpoints | Repetitions |
|---|---|---|---|
| ±10 units (2.4°) | 465, 485 | 493, 513 | 5 each way |
| ±20 units (4.8°) | 455, 495 | 483, 523 | 5 each way |
| ±30 units (7.2°) | 445, 505 | 473, 533 | 5 each way |

The two elbows follow mirrored ramps at one unit per 20 ms, with a one-second
hold at every endpoint and center. The powered sequence lasts about 85 s.
The bus worker checks torque release before reporting the results.

Review `elbows.json` in `results/runtime/qualification/<session>/` on the Mac.
The adjacent `summary.json` covers only the read-only run. In the comparison
report, a key such as `42/-10` means a raw offset of −10 from right elbow
zero. Each `strokes` entry gives settled positions, travel, signed error
and response time for a single out-and-back. The reported response is the
delay from completion of the first moving write batch to a change of two
encoder units confirmed by a second distinct sample. It includes polling
delay. Unobserved responses are null. Repeatability is the standard deviation
of the five settled endpoints. The center hysteresis estimate compares the
two returns to the same center from opposite sides, following WR2's
[matched-command hysteresis analysis](../../wr2/tools/servo_sysid/analysis/hysteresis.py).
The result includes the effects of load and controller behavior.

The last three distinct encoder samples must settle within five units.
Short travel (less than excursion minus five in either direction) is recorded
as a failed stroke and the diagnostic continues if the safety checks pass.
An unsafe reading, missed deadline or failed settling check stops motion.
Keep `timing.qualified` false and review the comparison before repeating full
delivery. This diagnostic never runs the walking policy during motion.

### 4. Suspended standing from the Mac (Stage A)

Use a rigid support that carries the full weight of WR2 by the torso, upright.
**Both feet must stay clear of the floor**, including when the knees extend
again. Leave room for the hips, knees, ankles and arms to move freely. Keep
head and neck at home, stop other controllers and keep the physical motor
power cutoff within reach. Support WR2 through torque release. A Wi-Fi
disconnect may take time to reach the Pi.

From the Mac repository root, preview the command and local delivery record
without opening a connection.

```bash
uv run --extra dev python -m wr2.tools.qualify_runtime --host wrdev.local --stand --dry-run
```

With the fixture secure, servo power on and torque initially off, run the
attended test.

```bash
uv run --extra dev python -m wr2.tools.qualify_runtime \
  --host wrdev.local --stand --diagnose-timing
```

1. The Mac and Pi repeat the 1,500-tick read-only check. By default the Pi requires
   the latest delivery on that Pi to have passed with verified release,
   matching hardware configuration and the same policy bundle. It checks
   actual servo IDs, torque, position modes, EEPROM limits and telemetry.
2. Review **both** movements in the Mac terminal. The table shows measured
   position, first legal hold, standing home and calibrated zero for all
   19 servos. Check clearance through full extension, including the floor,
   wiring and fixture. Press Enter to cancel or type **ARM** to authorize
   the test. A pose change over five units during confirmation cancels it.
3. Like ToddlerBot's `StandPolicy` in `toddlerbot/policies/stand.py`, the
   Pi interpolates to the policy bundle's observation home. Only the
   read-only workload runs walking inference. Both ramps use independent
   durations at 50 Hz, up to one unit every two ticks (6°/s), with a minimum
   of 84 ticks per ramp. Brief tracking errors do not pause the ramps.
4. Check home for one second, then hold for five seconds. Check the last
   three distinct readings at each endpoint. At least two must be within
   five units (1.2°) of home. The reviewed joint and right elbow require
   all three. A missed check produces a warning. The schedule continues.
5. Return toward each servo's measured `zero_unit` in the Pi's `motors.yml`.
   Zero means MJCF joint angle zero. The knees normally extend 165 units
   (39.6°) over 6.60 seconds. Left ankle roll stays at 496 and the right
   elbow at 503. After one second at zero, all three final readings per
   joint must be within five units for verification. The workers release
   and verify torque. Keep supporting WR2 until release is confirmed.

#### Suspended standing warnings and stops

- **Repeated IMU samples during read-only diagnostics.** Review `warnings`
  and `imu_stalled_ticks` in `summary.json`. The Pi checks live freshness
  again before and during motion. This follows the latest-state
  read in [ToddlerBot](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/sim/real_world.py)
  with WR2's additional freshness and recovery checks.
- **One or more joints silent.** Hold only their previous targets and
  keep polling. There is no individual encoder timeout that stops this
  sequence. The other joints follow the scheduled ramps. A joint with
  fresh feedback can rejoin a ramp at the usual speed. During the return
  it moves only toward zero. No joint jumps to catch up.
- **Whole board silent.** Stop when the board's freshness window has expired
  and every servo on that board has been polled without a position reply
  since the last response. Also stop if polling itself stalls for that
  window. The installed windows are 100 ms per leg board and 250 ms for
  the upper body. A slow sweep with retries gets time to reach the last
  responding ID. A valid reply with an implausible position proves that
  the board is communicating. It cannot refresh the trusted position.
  The distinction follows the separate transaction and per-ID checks
  in ToddlerBot's [Dynamixel client](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_control/dynamixel_client.cpp).
  WR2 polls HTD servos individually and uses its own board timings.
- **Unexpected tilt.** Stop when torso tilt reaches the configured 0.5 rad
  (28.6°). The IMU detects tilt, so an upright vertical drop may go
  undetected. Use a secure fixture. Lost IMU monitoring, command watchdog
  expiry, transport failure, unsafe voltage, temperature, torque or installed
  travel, and invalid data still invoke safety shutdown. A stop skips the
  return and triggers torque release. Cut power if motion is unsafe or
  release cannot be confirmed.
- **Individual tracking or health issue.** A tracking error over 15 units
  (3.6°), overdue health data, or a protected joint outside its hold band
  isolates that joint. A sudden 16–20 unit jump at a steady unprotected
  target can receive up to three read-only checks within one tick. Two
  agreeing good replies clear the spike. Otherwise the worker continues
  polling until a reading is within five units of its target. Suspect
  samples stay out of the trusted cache. No stale sample counts toward
  verification or authorizes a resend.
- **Ordinary position misses.** Three distinct readings 6–15 units from a
  stationary target can trigger a resend for that joint. Each joint gets
  up to three such retries at home and three at zero. Right elbow 42 and
  the reviewed joint receive no automatic correction. Retries never
  restart the hold or extend a phase. Late batches and missed endpoint
  checks produce warnings.

Review `stand.json` under `results/runtime/qualification/<session>/` on the Mac.
The adjacent `summary.json` covers the read-only stage. The Pi streams warnings
outside the control thread. Check these fields before further motion.

- `completed` means the sequence finished with verified release. The diagnostic
  command can exit successfully with `passed: false`. A pass also requires
  `pose_verified` at all three endpoints and `command_trace_verified`. The Mac
  checks the recorded targets and diagnostics even for an unverified pose.
  Check `unverified_joints`, `settled_units`, `phase_ticks` and `metrics`.
- `warnings` records the first and peak age for each delay and the tick
  where fresh feedback returned. An absent recovery tick means recovery was
  unconfirmed. Communication retry counts are cumulative across the session.
- `encoder_events` records raw frames when available, timestamps, preceding
  readings, rereads and the decision. Use synchronized video or an independent
  encoder to distinguish movement from a sensor error. `position_retries`
  lists resend requests. `endpoint_outliers` and `hold_misses` record misses.

These exceptions apply only to the suspended standing test and its preflight.
Delivery, general qualification, walking checks and `timing.qualified` are unchanged.

#### Resume after reviewing a short return

For suspended standing only, the operator can name the latest reviewed
delivery session when a single joint returned one encoder count short of
the travel threshold. For the December 25 left hip roll result, run this
from the Mac with the same fixture and precautions as above.

```bash
uv run --extra dev python -m wr2.tools.qualify_runtime \
  --host wrdev.local --stand --diagnose-timing \
  --reviewed-delivery 20261225_204549_569770
```

The Mac and Pi check the named delivery and the immediately preceding pass
against the hardware configuration and policy bundle. The review checks
the recorded strokes, timing, fresh feedback, all three return retries,
endpoint accuracy and verified torque release. A different failure, a
newer delivery, or a missing prior pass blocks this path.

The original delivery stays failed. The standing test repeats its read-only
preflight and starts from the current pose after **ARM**. The reviewed joint
must already be within five units of standing home before and after
confirmation. A deviation during motion generates a warning and holds that joint. For ID 11 this
means 503–513 around a target of 508 with the reviewed configuration.
The test records both sessions in `stand.json` under `delivery_session`
and `delivery_review`. It never repeats the powered delivery stroke or
changes authorization for walking.

### Tune and save the standing pose

From the Mac repository root, use the standalone command

```bash
uv run --extra dev --extra runtime python -m wr2.tools.setup_standing \
  --host wrdev.local --diagnose-timing
```

Add `--dry-run` to preview the initial hip targets without SSH.
**Fit a full-weight overhead harness before starting.** Put both feet
flat on a level, nonslip floor. Leave room for full knee extension and
keep the power cutoff within reach. Initialization can release residual
torque before the motion prompt. Keep hands clear throughout.

1. After read-only diagnostics and torque-off initialization, inspect the
   starting pose and type **SETUP**. WR2 moves to each servo's calibrated
   zero, verifies it, then moves to the saved standing pose. On first use
   it starts from the same hip targets as `--measure-stand`.
2. Let WR2 settle for five seconds. At **READY**, read the IMU pitch, roll
   and left/right hip targets. Positive pitch means forward. Type one key
   and press **Enter**. Wait for the next **READY** before another change.

   | Key | Action |
   |---|---|
   | `f` or `F` | Lean forward by adjusting each hip 3 or 5 encoder units |
   | `b` or `B` | Lean backward by adjusting each hip 3 or 5 encoder units |
   | `s` | Accept the stable targets, release torque, verify and save |
   | `q` | Release torque without changing the saved pose |

   The joints are mirrored. For the current wiring `f` adds 3 units to
   ID 10 and subtracts 3 from ID 20. Each change ramps at one count per
   40 ms. Both limits are checked before either hip moves. The increments
   correspond to 0.72° or 1.20° of **joint travel**. Read the resulting
   torso angle from the IMU. No walking policy runs during motion.
3. Setup uses the last half-second of feedback to check for verified joint
   targets and gyro RMS at most 0.05 rad/s. Pitch, roll and combined tilt
   are diagnostic. A steady lean above 5° allows both adjustment directions
   and saving. Inputs during movement or settling are discarded. Press
   `q` and Enter at any time to release without saving.
   Servo travel limits and the independent fall cutoff (`timing.max_tilt_rad`)
   still apply. The walking trial reports torso tilt separately from
   stillness and joint tracking.

The Mac replays the Pi's `standing_setup.json` before installing a saved
pose. Both machines store `wr2/descriptions/wr2/standing_pose.json` with
the model fingerprint and absolute joint targets in radians. Servo zeros,
IMU calibration and existing policy artifacts are unchanged. Each trial
keeps a snapshot of its starting pose. After saving, include the new JSON
file in the checkout used for Linux training.

New training runs use the saved stance for the grounded reset, standing
reference, observation home and action center. Existing actors keep the
input normalization and action center recorded in their bundles. Runtime
starts and returns at the saved targets and limits the first policy step
from that pose. The launcher replays the latest matching setup and its
original suspended stand before offering a supported walk. A changed
or unverified setup cannot authorize a walk.

### Compare standing poses in MuJoCo

On the Mac, run these commands from the repository root. They use the
local restored 40M bundle, the servo calibration and `standing_pose.json`.
No SSH or hardware is used.

```bash
uv run --extra sim python -m wr2.tools.compare_standing
open results/runtime/standing_comparison/comparison.png
uv run --extra sim mjpython -m wr2.tools.compare_standing --view
```

The [one-time macOS setup](wr2_stance_diagnostic_20261018.md#one-time-macos-library-setup-for-uvs-standalone-python)
applies if a fresh uv environment cannot load libpython. In the viewer, press
**1** for the original policy home, **2** for the untuned forward stance,
or **3** for the saved pose. The camera stays fixed when switching poses.
The PNG compares all three at the same scale. The adjacent `metrics.json`
contains the numeric results.

Each simulation holds the position targets in `scene.xml` with a free base
on level ground for five seconds. The measurements average the last
second. The torso angle comes from the torso quaternion. The whole-body
center of mass includes every body under the torso. Its forward offset is
relative to the midpoint of the two foot-center sites. Rear and front
margins are horizontal distances to the rearmost and foremost loaded
contact points. These static margins do not measure dynamic balance.

See [the saved-pose evaluation](wr2_stance_655_364.md) before using this
pose for training or interpreting a first-step warning.

### Measure the standing pose before taking a step

`--measure-stand` checks the saved stance against the digital level.
The +2° to +3° pitch goal applies only to the fallback pose when there
is no saved stance. That pose changes only the two hip pitch targets during the ramp from
calibrated zero to standing. The pose remains fixed during the hold.
Check the targets on the Pi confirmation screen before enabling torque.

| WR2 servo | Policy home | Forward stance | Calibrated zero |
|---|---:|---:|---:|
| Left hip pitch, ID 10 | 598 | 620 | 528 |
| Right hip pitch, ID 20 | 421 | 399 | 491 |

The initial targets come from the bundle and installed servo mapping.
The saved pose replaces these targets without applying another offset.
After a front-to-back recalibration, setup and measurement can reuse the
previous mechanical standing check if the latest matching forward check
passed. Both machines still verify the original trace and torque release.
The model, motor mapping, lateral reference, sensor axes, sensor calibration
and timing settings must match. The walking trial requires a matching
standing test with the current configuration.
The mirrored axes follow the joint signs used for hip pitch in
[ToddlerBot's balance controller](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/policies/balance_pd.py).
WR2 uses a fixed offset so we can measure the response without chasing
IMU noise or servo backlash. The measured baseline in `20261227_034254_955778`
was −2.98°. It provided 248 hold ticks before a right-leg feedback timeout.
In WR2's nominal training simulation, a 22-count (5.28°) adjustment at
each hip changed torso pitch from −0.86° to +4.67°. Applying that **change**
to the measured baseline predicts +2.55° on hardware. The IMU reading is
the acceptance measurement. Use `--dry-run` to inspect the local targets.

Use the walking trial's overhead harness and level, nonslip floor. The
suspended `--stand` test leaves the feet clear of the floor, so its angles
can reflect the support. For a comparable loaded measurement, place both
soles flat and keep the harness from pulling WR2 in any direction. It must
be able to catch the robot's full weight immediately. Keep the power cutoff
in reach and resolve any power or wiring faults first.

From the Mac, run

```bash
uv run --extra dev --extra runtime python -m wr2.tools.qualify_runtime \
  --host wrdev.local --measure-stand --diagnose-timing
```

1. The Mac and Pi check the latest passing suspended stand and run the same
   1,500 read-only ticks as walking. The Pi discards the policy outputs.
2. Before motion, secure the digital level front to back on a
   [fixed shoulder pad](../hardware/icm45686_calibration.md#use-a-single-axis-digital-level).
   Use absolute mode and check the arrow convention on a known slope.
   Some levels point toward the end to raise. Leave room for full knee extension.
   Type **MEASURE** to authorize this one trial. Press Enter to cancel.
3. WR2 moves to calibrated zero, verifies it, moves to the forward stance
   and verifies it. **Torque stays on after five seconds.** Keep hands clear
   and stay at the terminal. The powered test never takes a step.
4. Wait for **[level]**. Enter the signed angle in degrees and press Enter.
   Include the sign for every nonzero reading. Omit direction words.

   | Shoulder pad slope | Type |
   |---|---|
   | Forward, front lower than back | `+0.8` |
   | Backward, front higher than back | `-0.8` |
   | Horizontal | `0` |

   Invalid input keeps torque on and prompts again. A `level_retry` warning
   means the Pi discarded a late pairing while fresh feedback confirmed
   the pose was still stationary. **Torque remains on.** Enter a new reading
   or type `q` and press Enter. **Torque releases
   after capture, on `q` followed by Enter, or on a fault.** The Pi
   continues checking feedback at 50 Hz throughout the wait. Use the
   physical cutoff for emergencies.

The Mac saves `results/runtime/qualification/<session>/standing_orientation.json`.
Use **`level_comparison`** for the paired reading. The Pi polls for input
each control tick and timestamps the completed line on its own clock.
It requires fresh IMU data acquired at or after that timestamp and within
20 ms, while the servos still hold the pose. `sample_delay_ms` measures
this interval. It excludes typing, SSH transit and terminal polling delay.
`error_deg` is IMU pitch minus signed level pitch. The Mac replays the
comparison using the final powered observation. A difference over 1°
fails the same accuracy check used in front-to-back calibration.

The `standing_orientation` section reports the mean and standard deviation
of pitch and roll over the last 50 hold ticks. Each distinct IMU sample
counts once. The signed change is the last second's mean minus the first
second's mean. Negative pitch means backward, positive pitch forward.
Positive roll means right, negative roll left. A negative pitch change
means WR2 leaned farther back over the hold.

For a verified stance the level comparison must agree within 1°,
the final half-second must pass the stability check,
and the full motion, replay and torque release must pass. A partial recording
can show the lean without qualifying the pose. The report saves the tested
targets under `forward_pose`. Keep harness loading consistent between trials.
The measurement leaves the saved pose, servo zeros and IMU calibration
unchanged. A saved pose has no required pitch band (`pitch_in_range` is null).

#### How to diagnose an interrupted standing measurement

Check `stages`, `fault`, `warnings`, `shutdown_complete` and
`release_verified`. A failed qualification can mean the pose was outside
the target band even when motion ran to completion. These paths cover
the Mac launcher, Pi control loop and both replays for `--measure-stand`.

| Stage | What happens |
|---|---|
| Launch and read-only diagnostics | All sensor and timing findings produce warnings. The launcher still requires a valid session, matching policy and calibration, no servo commands, and clean shutdown. |
| Startup and confirmation | The Pi resets residual torque to off. A busy port, invalid EEPROM limits, missing live feedback, unconfirmed torque-off, unreachable target, changed starting pose or missing `MEASURE` confirmation blocks arming. A partial arm or failed torque verification invokes cleanup. |
| Zero and standing ramps | Isolated tracking problems and interrupted queries generate warnings and bounded retries. A partial encoder delay can recover within one ramp increment (40 ms). No targets advance until the complete feedback check passes. The controller withholds standing if zero cannot be verified. Travel outside installed limits stops the trial. An unverified standing endpoint prevents a pass even if angles were recorded. |
| Fixed standing pose | One short IMU interruption can recover under the [stationary hold rules](#standing-orientation-and-imu-recovery-before-walking). For a partial encoder delay, the Pi can wait one 20 ms period for all encoders to meet their original age limits. No target advances during the wait. Success logs `encoder_recovered`. Entire-bus staleness, invalid timestamps and persistent staleness still stop the trial. |
| Level entry | Early or malformed input prompts again. A valid reading needs a new IMU sample within 20 ms. A late, fresh reading can trigger a new prompt. Failure to advance, loss of reliable feedback or motion during recovery triggers release. |
| All powered stages | An ordinary operating-voltage excursion warns. EEPROM voltage violations, overtemperature, unexpected torque loss, missing health data, invalid observations, excessive tilt and worker faults trigger release. Delivery and command watchdogs, queue integrity checks and movement verification still apply. |
| Operator and connection | Successful capture, `q` and Enter, Ctrl-C, terminal EOF, hangup or termination request end the powered run. Disconnect detection depends on SSH and the OS. Keep the harness and physical cutoff ready. |
| Release and result review | The Pi stops workers and verifies unload before replay. If release is unconfirmed, secure WR2 and cut power. Report transfer, evidence, schedule, command trace, stability, pitch or digital agreement failures can prevent qualification after release. |

If the Pi's separate ID, mode, travel or torque checks fail after the
timing review, `standing_orientation.json` records `preflight_only: true`
and the failed check. No movement was requested in that attempt.

For a failed `--measure-stand` result or a missing Pi report the Mac stays at a retry prompt.
Use `r` for a new read-only preflight and a separate `MEASURE` confirmation,
or `q` to quit. Check the fault and verify that torque is off before retrying.
A retry starts a new session. It never resumes midway through a movement.

In session `20261227_050343_969012`, left hip roll feedback reached
103.87 ms during preparation. The same servo failed to confirm torque-off
during cleanup. The report now preserves the initial `fault` and any
`shutdown_error` separately, with both messages in `errors`.

Each bus worker sends torque-off to all its configured servos before it
waits for responses. Like [ToddlerBot's torque control](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_control/dynamixel_client.cpp),
it retries only unresolved IDs. WR2 checks the actual load state after
each round. There are up to three further torque-off and readback rounds
spaced one control period apart. `release_checks` records each attempt.
Only an explicit off reply verifies release. A later success produces a
`release_recovered` warning. Missing confirmation leaves release unverified.

Two Pi traces showed generation-2 Python garbage collection interrupting
control. Session `20261227_043401_059255` recorded a 112.77 ms pause and a
100 ms command watchdog fault. Session `20261227_044204_775272` recorded a
46.72 ms pause, a 51.36 ms IMU age and an early exit during recovery.
The Pi now [defers automatic cyclic collection](https://docs.python.org/3/library/gc.html#gc.disable)
from before worker startup through hardware cleanup for `--stand`,
`--measure-stand` and `--walk`. It restores the previous setting even on
failure. Normal reference counting continues. The trace remains in memory
until release, so stay at the terminal and finish or quit promptly.

### 5. Supported walking policy test from the Mac

**Fit an overhead harness that can take WR2's full weight immediately.**
The goal is to observe several steps during 4.8 seconds of forward walking
and a controlled return to standing. A fault still releases torque immediately, possibly mid-step.
There is no automatic fall recovery or return to zero. Leave room for
the torso to travel forward and for either foot to lift. Keep people and
cables out of the leg path. Keep the physical motor cutoff within reach.

Preview from the Mac repository root. This checks the local standing record
and runs the actual ONNX actor for 240 ticks followed by 125 ticks of
return and hold, with ideal joint following.
It opens no SSH connection or hardware. It cannot establish balance.

```bash
uv run --extra dev --extra runtime python -m wr2.tools.qualify_runtime \
  --host wrdev.local --walk --dry-run
```

Use `--speed` for forward travel in **physical m/s** and `--tempo` for
stepping rhythm. Both are optional and only apply to `--walk`. This
preview requests 4.5 cm/s at half tempo.

```bash
uv run --extra dev --extra runtime python -m wr2.tools.qualify_runtime \
  --host wrdev.local --walk --speed 0.045 --tempo half --dry-run
```

Omitting `--speed` keeps the scaled 0.06 ToddlerBot m/s default, about
0.04984 m/s on WR2. Explicit speeds need no scaling. The restored 40M
bundle accepts forward walking commands above 0.000001 m/s up to
approximately 0.16612 m/s. Below 0.04153 m/s, the launcher warns that
WR2 may step in place. These are policy inputs. Actual travel depends
on the robot and floor, and the full range has not been tested on WR2.

| Tempo | Phase period | History spacing | Maximum joint target change per tick |
|---|---:|---:|---:|
| `half` (default) | 1.20 s | 40 ms | 3.12° |
| `normal` | 0.60 s | 20 ms | 6.48° |

Both run the feedback and inference loop at 50 Hz. The walking window spans
four nominal phase periods at half tempo or eight at normal tempo.
Actual foot contacts can differ from the policy phase. The same speed and
tempo apply to the preview, read-only workload, powered trial and replay.
Check them in the prompt before confirming. The Mac records the selection
in `manifest.json` and the Pi records `walk_command` and `tempo` in `walk.json`.

For the attended trial, use a clear, level, nonslip floor. Secure the head
and neck at home. Support the torso upright, stop other controllers,
power the servo buses and leave torque off. You do not need to position
the 19 servos at zero by hand. Check clearance from the current pose
through full knee extension, including the feet, arms, cables and harness.
The controller checks joint travel. It cannot detect crossed limbs or
obstructions along that path.

```bash
uv run --extra dev --extra runtime python -m wr2.tools.qualify_runtime \
  --host wrdev.local --walk --diagnose-timing
```

1. The Mac and Pi independently replay the latest standing record for this
   robot. A newer failed record blocks the test. A saved setup must match
   the installed joint targets and its underlying suspended stand. Both
   hosts check the same evidence digest, policy artifacts, hardware configuration,
   verified endpoints, command trace and torque release. The
   launcher publishes the committed revision and repeats 1,500 read-only
   ticks at the forward command. Sensor and timing findings produce warnings.
   Keep the installed `timing.qualified` unchanged.
   This takes about 30 seconds at 50 Hz. The Pi reads live encoders and
   the IMU, runs the same ONNX policy and discards its targets. This checks
   current timing and feedback before torque enable. Voltage under load,
   foot contact and balance require separate evidence.
2. Check the measured positions, calibrated zeros, standing targets and
   harness before typing **WALK**. Press Enter to cancel. The Pi reads
   the pose again before enabling torque. If a joint moved more than five
   encoder units during confirmation, it cancels the trial.
3. The Pi holds each joint at its measured encoder position, then moves
   all 19 servos to their individual `zero_unit` values from `motors.yml`.
   This includes the reviewed hip roll and right elbow 42. A passive
   position within installed travel but outside the policy range can move
   only toward zero. Each command changes by at most one encoder unit
   every two ticks (6°/s). The one-second zero check examines the last
   three distinct readings per joint. Leg errors outside five units but
   within the 15-unit handoff limit produce a warning. WR2 withholds motion
   when it cannot verify a safe transition. Otherwise WR2
   moves from zero to standing at the same speed, checks home for one
   second and holds for five. All phases proceed automatically.
4. The Pi resets the policy history and runs the twelve leg outputs,
   including left hip roll, for 240 ticks at 50 Hz. The seven upper-body
   servos including ID 42 hold home. The selected forward speed is applied
   with zero lateral and yaw commands.
5. On a normal finish, the Pi ends network control and eases the last
   joint targets back to the bent-knee standing pose over 25 ticks
   (0.5 s) using a cubic smoothstep. It holds home for 100 ticks (2 s)
   and releases torque. This is a position transition without active
   balance correction. Keep the harness in place through verified release.
   Ctrl-C requests shutdown. Use the physical cutoff for emergencies.
6. Once release is verified and the Mac has replayed the trial, secure WR2
   and switch motor power off. If the automatic checks passed, answer the
   physical review prompt. Press Enter if the outcome was unclear.

#### What can stop a supported walk

For `--walk`, first check `summary.json` for the read-only stage. For a
powered run, find `fault.stage`, `fault.tick`, `errors` and `release_verified`
in `walk.json`. Ticks count from zero at the beginning of the entire motion
sequence. Subtract the stage's `start_tick` to locate the step within that
stage. A completed tick records submission. Use `delivery_trace` and
`delivery_progress` to check which buses finished writing it.

| Stage | Conditions that block progress or stop motion |
|---|---|
| Mac launch and deployment | Invalid arguments, missing attended terminal, uncommitted runtime sources, SSH or deployment errors, incompatible policy or calibration, or standing evidence that fails replay or differs between hosts. |
| Read-only preflight | Unexpected motor commands, unclean shutdown, an invalid session or inference workload, cancellation or a failed deployment. Sensor and timing findings warn. A hot servo produces a warning while the unarmed logger continues monitoring. The independent pre-arm temperature check remains mandatory. |
| Before torque enable | Busy or inaccessible port, wrong ID or mode, unreadable limits, unconfirmed torque-off reset, missing fresh feedback, invalid zero or target, unsafe tilt, cancellation, or movement over five encoder units during confirmation. The initial pose need not match standing. |
| Arming and preparation | A worker fails to arm within two seconds, zeroing moves outside its bounded path, or a joint cannot verify a safe handoff. Brief tracking errors can warn or hold the affected joint. Walking preparation sends no extra position correction strokes. |
| All powered phases | No fresh encoder on a whole board, invalid timestamps, stale health data (5 s), bus or IMU failure, installed travel violation, torso tilt ≥0.50 rad (28.65°), unexpected torque loss, temperature ≥80°C, voltage outside the servo's EEPROM limits, or an unrecovered command or write error. The stationary pre-walk IMU recovery exception is described below. |
| Walking, return and final hold | The handoff lacks a new IMU sample within 20 ms, the input expires or regresses, a target takes 40 ms to prepare, or the policy violates a finite-value, range or step limit. At handoff each leg joint must be within 15 units of standing. Upper-body joints must stay within five units of home throughout these phases. |
| Command delivery | A queue that clears in time produces a warning. The oldest outstanding command reaching 40 ms, a command watchdog timeout (100 ms), replacement, or a sequence error stops motion. See [delivery timing](#delivery-timing-during-the-supported-walk). |

Ctrl-C, terminal hangup and termination signals also request shutdown on
the Pi. An interruption while powered can release torque mid-step. If
communication is lost or release is uncertain, keep WR2 supported and cut
motor power. A failed SSH connection alone cannot confirm torque state.

**After release**, unverified torque-off, missing reports, inconsistent
command or policy replay, failed endpoint checks, or excessive final gyro
motion can prevent a pass. These retrospective checks do not interrupt a
step. The [physical review](#exit-criteria) is also required. A negative
answer fails the test and an uncertain answer leaves it unverified.

The relevant code is in [Mac preflight](../../wr2/tools/qualify_runtime.py),
[Pi setup and release](../../wr2/tools/qualify_delivery.py),
[standing preparation and replay](../../wr2/tools/qualify_stand.py),
[walking](../../wr2/tools/qualify_walk.py),
[live feedback](../../wr2/sim/real_world.py) and
[servo delivery](../../wr2/actuation/servo_worker.py).

#### Standing orientation and IMU recovery before walking

WR2 holds the saved standing targets for five seconds, falling back to the
trained home if no pose is saved. There is no active torso balance correction
during this hold.
The final 50 available standing ticks contribute to `standing_orientation`
in `walk.json`, including when a trial stops early. Negative pitch means
backward lean. Compare it with the [front-to-back digital level
reading](../hardware/icm45686_calibration.md#use-a-single-axis-digital-level)
on a fixed shoulder pad. A constant tilt and a tilt growing during the
first steps are separate measurements.

Like [ToddlerBot](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/sim/real_world.py),
WR2 reads the latest IMU sample from a background worker. During the verified
stationary hold only, WR2 allows one recovery if a sample is older than
50 ms or the worker sees an acquisition gap over 50 ms. The deadline is
70 ms from the last sample (50 ms plus one 20 ms control period). While
waiting, the Pi sends no new commands. Recovery requires an advancing
sample count and timestamps, age at most 20 ms, and gyro magnitude at most
0.05 rad/s before and after the gap. The worker also checks gravity magnitude
on the first sample after an acquisition gap. A second gap, motion during
recovery, or an expired deadline ends the trial.

`imu_hold_wait` records the rejected reading when the controller had to wait.
An intermediate reading older than 20 ms but within 50 ms can pass the
normal freshness check while still being too old for recovery. The controller
skips it and checks again within the original deadline. `skipped_polls`
counts retries that returned data which failed the recovery freshness check.
`imu_hold_recovery` records the new reading even if the worker recovered
between control ticks. Both the Pi and Mac check the recorded recovery.
The first walking command requires another new sample at most 20 ms old.
Ramps, active walking, return and final hold retain the 50 ms limit. After
the handoff, a repeated IMU sample with the same count and timestamps
produces a warning while it remains fresh.

#### Walking servo requests

* During zeroing, standing preparation, walking, return and hold, a late
  encoder (over 100 ms for a leg or 250 ms for the upper body) produces
  one `encoder_age` warning per incident. WR2 keeps that joint's previous
  command while the other joints continue. The board must still have at
  least one current encoder. Cached readings never count as new position
  evidence. A handoff still requires verified endpoints.
* When fresh feedback returns, the affected joint resumes at the usual
  rate limit. Preparation can finish a missed increment during verification
  at one unit per two ticks. While the actor runs, `target_rad` records the
  policy request and `target_units` records the guarded servo command.
  Check `peak_age_s` and `recovered_tick` in `walk.json` → `warnings`.
  The Mac and Pi replay the same holds and verify the recovery records.
* The regular poll still runs for each position, temperature, voltage and
  torque field. For read-only collection and `--walk`, the worker checks that
  servo's timestamp for that field before polling. If the cached value is at
  most 200 ms old, one query is enough. With no value or one older than
  200 ms, up to three retries are available. This applies to retries only.
  The controller still requires current feedback for safe motion.
* During powered walking preparation, walking, return and hold, each changed
  target gets one write per cycle. On a timeout, short write or temporary
  busy response, the worker logs `missed_write` and records the ID in
  `delivery_trace` under `missed_ids`. It skips the stored-command query
  and sends the next cycle's target, even if it equals the last successful
  one. There is no queue of old retries.
* The servo might have received a timed-out command. The new target must
  respect the step limit from every possible prior target. An unsafe step,
  a disconnect or 100 ms of unsuccessful delivery to that joint ends motion.
  Replay checks the write counts against the missed IDs and warnings. An
  unresolved final write leaves command delivery unverified.
* The initial hold before torque enable, torque operations, EEPROM checks,
  release verification and separate servo setup retain their retry rules.

#### Delivery timing during the supported walk

From zeroing through the final hold, each board numbers its submissions
starting at zero. A batch covers one control tick on one board. The bus
owner records completion only after processing every target in the batch.
These timestamps measure host-side I/O. HTD move writes have no servo
acknowledgement. Check encoder feedback separately for physical motion.

| Condition at 50 Hz | Response |
|---|---|
| Completion within 20 ms of submission | Continue normally. |
| A moving batch completes after 20 ms and before 40 ms | Warn in yellow and continue. Keep the original 50 Hz schedule. Do not resend a completed move. |
| The oldest unfinished batch reaches 40 ms, or a batch finishes at or beyond 40 ms | Stop motion and request torque release. |
| The next submission finds a batch pending | Wait for the owner to take the queued batch before submitting the new targets to any bus. Warn and continue if the slot opens within the existing deadlines. |

The provisional delivery watchdog allows one extra period beyond the
20 ms target. It uses the shorter of two control periods and the configured
command timeout. Only one command can be in flight and one waiting.
Submitting a newer target cannot reset the oldest command's timer.
The controller checks progress when reading feedback and before dispatch.
The bus owner checks while delivering and at completion. Linux scheduling
and blocking serial calls can delay detection and release.

On a backlog, the worker takes the pending command before starting another
feedback query. The controller releases the worker lock while waiting and
rechecks all buses before dispatch. It never replaces a queued command or
extends its deadline. A `delivery_backlog` warning records the bus,
`pending_sequence`, next `tick`, `wait_s` and `recovered`. Recovery means
the queue slot opened. A subsequent delivery fault can still stop the run.
The controller checks and dispatches the same converted servo units.

In `walk.json`, `delivery_progress` shows the last submitted and completed
sequence numbers, outstanding sequences, oldest outstanding timestamp,
watchdog limit and late write count for each bus. Every `late_write`
warning includes queue time, write time and total elapsed time. The first
subsequent batch processed within 20 ms supplies `recovered_sequence` and
`recovered_s`, even if unchanged targets required no writes. Missing recovery
fields mean no such completion was recorded. The Mac and Pi replay every
sequence and compare the timings and warnings. Missing batches and
unexplained partial writes cannot pass verification.

These delivery deadlines apply to `--walk` and `--measure-stand`.
The standalone delivery test keeps its
20 ms acceptance criterion. Walking control intervals over 25 ms warn.
If a target takes a full period to prepare, the controller allows another
period after submission to avoid a burst. The controller discards an
unsafe target when its IMU sample expires or preparation reaches 40 ms.
WR2 follows WildRobot's per-board
workers and separate queue/write timing. [ToddlerBot waits for all
controllers](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_mch.cpp#L266-L282)
on each dispatch. Its [Dynamixel
client](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_control/dynamixel_client.cpp)
uses a grouped position write. WR2 still sends individual HTD commands.

#### Serial timeouts while polling feedback

Even when the target stays fixed, the Pi writes a request packet to read
an encoder, temperature, voltage or torque state. The serial port's 20 ms
write timeout can interrupt that request before the worker receives a
reply. A `late_write` warning requires a completed motor batch, so it cannot
describe this failure.

During `--stand`, `--measure-stand` and `--walk`, a periodic query timeout
produces a yellow `feedback_timeout` warning. The report records the bus,
servo ID, field, attempt number, time and whether a command was pending.
The worker keeps the last valid value and its original timestamp. It
services queued commands first. The [walking retry rules](#walking-servo-requests)
apply to `--walk`. A valid observation must still satisfy the applicable
feedback age checks. Disconnects and expired safety deadlines remain faults.

#### Exit criteria

The supported test limits exposure while checking the initial steps and
return to stance. General walking must sustain balance for longer,
respond to changing commands and stop on demand. A short supported pass
does not authorize general walking or change `timing.qualified`.

| Check | Requirement | Record |
|---|---|---|
| Execution | Fresh preflight, verified starting poses, all commands replayed, no safety stop, torque release verified | `walk.json` → `execution_passed` |
| Final stance | Last 25 ticks of hold with RMS gyro magnitude ≤0.10 rad/s and verified standing targets | `walk.json` → `stability` |
| Physical walking | Operator saw alternating steps, net forward progress and a stable finish without slipping, falling or harness support before release | `walk_review.json` → `operator_confirmed` |

The saved hip targets can cause a large torso motion at the handoff to
walking and again on return. The first 75 ticks (1.5 s) of the final hold
allow this motion to settle. The report records `settling_gyro_rms_rad_s`
for diagnosis. Only the last 25 ticks (0.5 s) contribute to `gyro_rms_rad_s`
for the final stance verdict. The provisional WR2 limit of 0.10 rad/s
allows roughly 2.9° of angular travel over that interval at 50 Hz.
Standing setup, level measurements and stationary IMU recovery retain
their 0.05 rad/s limit.

The report compares the mean torso pitch over the last 25 ticks of each
standing hold. Pitch and tilt are diagnostic. The independent fall cutoff
remains active throughout the trial.
At the endpoint, each joint needs three distinct encoder readings.
At least two must be within five units of home. ID 42 and the reviewed
joint require all three. These checks score the recorded hold after release.
They do not extend the hold or change the emergency cutoff.

Use **`walk_review.json` → `verdict`** as the overall result. A physical
pass requires all three checks. A failed automatic check or a negative
answer produces `failed`. Skipping the observation produces `unverified`
when the automatic checks passed. Only a pass returns success to the
shell. A missing review file leaves the trial unqualified. The Pi's
`walk.json` → `passed` covers the automatic checks only. The robot cannot
measure travel distance, foot contacts or harness load directly.

#### Reading the walking stage log

The Mac prints deployment, read-only, collection and replay progress.
The Pi streams stage changes through a queue to keep SSH output off the
50 Hz control thread. A typical transition looks like this.

```text
[stand] DONE  250/250 ticks, 5.04 s
[walk] START  Walking policy controls the 12 leg joints. 240 ticks, 4.80 s. Forward 0.04984 m/s, half tempo.
[walk] DONE  240/240 ticks, 4.84 s
[return_stand] START  Ease the leg targets back to standing. 25 ticks, 0.50 s.
[return_stand] DONE  25/25 ticks, 0.50 s
[hold_stand] START  Hold standing and measure stability before release. 100 ticks, 2.00 s.
[hold_stand] DONE  100/100 ticks, 2.02 s
[release] START  Release torque and verify all buses.
```

The start line gives the planned duration. The ending line gives completed
ticks and actual elapsed time. Check `summary.json` for `read_only_stage`
and the preflight verdict. In `walk.json`, `stages` lists the Pi stages in
order with monotonic timestamps, elapsed seconds and status. For motion
stages, `start_tick` indexes the first tick in the full trace and
`completed_ticks` counts only finished ticks. A failed stage includes its
reason. A successful release or post-release recording does not erase a
motion failure. Warnings print in yellow on color terminals. Set
`NO_COLOR` for plain output. The saved reports contain no terminal codes.

#### Why the supported test runs more slowly

The restored 40M policy uses the [ToddlerBot real-hardware delay path](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/policies/mjx_policy.py)
with no additional software delay. As in [ToddlerBot's preparation](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/policies/stand.py),
motion starts at the measured pose. WR2 also verifies calibrated zero.
[ToddlerBot checks recent commands before switching away from walking](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/policies/walk.py).
WR2 checks the measured stance and asks about the physical result as well.

By default the supported trial scales a 0.06 m/s ToddlerBot command by 0.8306.
This stays above the training command threshold of 0.05 ToddlerBot m/s.
Reducing the command alone shortened steps without reducing their frequency
in simulation. The experimental trial keeps the latest feedback and 50 Hz
inference, doubles the phase period from 0.60 to 1.20 s, and samples the
15 history frames at 40 ms intervals. The network weights and standard
runner retain their trained settings. This change is outside the trained
timing distribution. The phase period is an input to the network. Actual
foot timing depends on the dynamics.

The [MJX regression test](../../tests/test_supported_walk_sim.py) uses the
local 40M bundle and training dynamics. In three-second simulation-only
runs, same-foot landing intervals were 0.38 s originally, 0.36 s with the
lower speed alone and 0.64 s with the slower trial profile. Torso travel
was 25.5 cm, 12.6 cm and 8.8 cm respectively. In a 4.8-second simulation
from the saved 655/364 pose at half tempo, WR2 finished 12.3–13.4 cm
ahead after return and hold across four simulated delay conditions.
Mark the floor and use side video to check actual movement. Physical
speed remains to be verified.

In session `20261226_211657_618344`, 220 distinct leg encoder samples
arrived during the 50 walking ticks. The median observed per-joint
interval was 54.3 ms. Comparing samples to completed command batches
shifted by 0–150 ms in 5 ms increments reduced mean absolute error from
1.97° at zero delay to 1.23° near 55 ms. This includes mechanical tracking
and sampling effects. The gyro reached −110.4°/s before release, but the
trace cannot isolate the cause of the backward lean. New reports include
the observed encoder interval, final pitch and peak pitch rate in
`walk_metrics`.

**Voltage reporting during a supported walk.** Read-only preflight warns on
voltage excursions. The live checks before torque enable require 9.6–12.6 V. Before arming,
the Pi also reads each servo's EEPROM voltage protection limits and records
them in `voltage_limits_v`. Missing or invalid settings block arming.

After torque enable, during preparation, walking, return and hold,
a reading outside 9.6–12.6 V but inside that servo's programmed limits
produces a live warning and a `servo_voltage` entry in `walk.json` under
`warnings`. The trial continues on schedule. Cached copies of the same
sample generate one warning. Both machines verify the warnings against the
trace. A passing trial with warnings does not establish electrical safety.
EEPROM settings do not extend the manufacturer's operating range.

During the powered trial the Pi sends a live warning for a voltage beyond
the programmed limits, a servo at or above the thermal shutdown threshold
(80°C on WR2), or unexpected torque loss. Look for `eeprom_voltage`,
`overtemperature` or `torque_loss` in `walk.json` under `warnings`.
The warning identifies the joint, ID, measured state and sample time.

These faults end movement immediately. Keep the harness in place. Once
every bus has verified torque release, the Pi records up to one second of
IMU data without issuing any motor commands. The report includes
`motors_released_s` and `post_release_imu` with timestamped roll, pitch and
pitch rate. If release is unverified, the Pi skips this recording. Cut
motor power immediately if release is uncertain. The test stays failed
and never re-arms automatically.

The standalone standing test, delivery, calibration and general policy runner retain their
existing voltage checks. Rejected readings appear in `voltage_fault`.
Warnings and faults include the bus, joint, servo ID, voltage, low/high
direction, applicable range, sample time and check time. The last
completed tick can still show normal voltages. After any voltage excursion,
keep WR2 supported and switch motor power off. Inspect the supply, power
distribution and connectors before another trial.
Each board polls health fields in turn, so the values in a single tick
can have different ages. A servo voltage reading alone cannot establish
the voltage at the power supply. Powered reports record
`shutdown_requested_s` and, on successful cleanup, `shutdown_complete_s`
on the Pi's monotonic clock. Those timestamps bracket the shutdown
procedure. Each servo releases at its own point during that interval.

### 6. General runtime trials on the Pi, only after qualification

**A read-only pass leaves `timing.qualified` false.** It cannot establish
loaded write latency or physical command delivery. Review those measurements
on a supported fixture before authorizing motor trials. Use the same
hardware, calibration and policy revision. Repeat qualification after changes.

At the Pi console, use the two paths printed by the timing launcher for
`WR2_SOURCE` and `WR2_BUNDLE`. Use the installed file for the reviewed
timing settings. Have an operator support WR2 throughout, including torque
release, with the hardware cutoff accessible. Stop on unexpected motion.

```bash
cd "${WR2_SOURCE:?set the printed Pi checkout path}"
WR2_CONFIG=/home/leeygang/projects/WildRobot2/wr2/descriptions/wr2/motors.yml
.venv/bin/python -m wr2.policies.run_policy \
  --bundle "${WR2_BUNDLE:?set the printed Pi bundle path}" --hardware-config "$WR2_CONFIG" \
  --stand-only --max-steps 208
```

Like ToddlerBot's `policies/stand.py`, this interpolates to home and holds it.
WR2 scales the two-second preparation by 0.8306 and holds for 208 ticks
(4.16 s). A zero-speed walking command can still cause stepping. Review
stance, tracking, tilt, joint feedback and shutdown before moving on.

For a separate, supported forward trial, keep the power cutoff accessible.
Choose the software action delay explicitly after measuring the installed
transport/actuation latency. TB skips its simulated delay on real hardware; use
zero if the measured physical latency already supplies the trained delay.
Avoid adding a second 20 ms delay without evidence.

```bash
.venv/bin/python -m wr2.policies.run_policy \
  --bundle "$WR2_BUNDLE" --hardware-config "$WR2_CONFIG" \
  --action-delay-steps "${WR2_DELAY:?set measured choice 0 or 1}" \
  --max-steps 50 --command 0.08306 0 0
```

The forward command is 0.10 TB m/s scaled to 0.08306 WR2 m/s. The 50 active
ticks cover about two scaled gait periods. Preparation and holding come
before that second of motion. This is a bounded supported test with torque
release at the end. It does not test independent balance or a controlled stop.

The runner owns disabled/prepare/active/fault transitions. Invalid or stale
feedback, nonfinite actions, operating-voltage violations, temperature at or
above 80°C, unexpected torque disable, tilt limits, missed control deadlines and
logging failures terminate the trial. Each armed bus also has its own command
watchdog, so stalled policy inference triggers unload without relying on the
main loop. Shutdown discards pending targets, unloads through each bus owner and
reports unverified unloads. Ctrl-C, SIGTERM and SIGHUP follow the same cleanup.
There is no automatic policy recovery after a fault; the physical stop remains
independent of the Python process.

Logs default to timestamped `results/runtime/trial_*.jsonl`. They retain the
actor input, raw/applied actions, requested targets, encoder/IMU signals, target
units, per-joint health and ages, bus delivery timing, stage timing and lifecycle
events. Logs expose commanded speed. Accurate achieved linear speed still needs
external tracking; it is not inferred from gyro or joint velocities.

## Sources and validation

- Local TB `sim/real_world.py`, `policies/run_policy.py` and current
  `policies/mjx_policy.py` for backend separation, timing and single-thread CPU
  ONNX inference; frozen Paper revision `a4f693d7cc4544f011dad23d6c353e752a6819ab`
  for Euler inputs and its real-hardware delay path.
- Local WildRobot `runtime/wr_runtime/hardware/{servo_io_worker,bno085}.py`
  for bus ownership, timestamped velocity estimation and installed SPI framing.
- WR2 `walking_env.py::_paper_observation/_paper_step`, `ppo.py` and recorded
  run metadata for the exact checkpoint contract.
- [ToddlerBot paper](https://arxiv.org/abs/2502.00893) and
  [project](https://toddlerbot.github.io/).

On the development machine, run
`uv run --extra training --extra export --extra dev pytest tests/test_runtime.py tests/test_runtime_export.py`.
These tests cover native Paper transition parity, ONNX normalization/tanh,
sensor freshness, calibrated mapping, deadlines, watchdogs, read-only behavior,
fault cleanup and bundle integrity. Device timing and real standing/walking
remain physical qualification work.
