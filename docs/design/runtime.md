# WR2 Raspberry Pi runtime

The runtime follows ToddlerBot's robot/backend/policy/runner separation and
WildRobot's independent USB bus workers. It runs a deterministic ONNX actor on
the Raspberry Pi CPU at the trained 50 Hz period. The Pi installs NumPy, YAML,
ONNX Runtime, x-io Fusion, pyserial, spidev and RPi.GPIO; training, MuJoCo and ZMP planning
are unnecessary on the device. Raspberry Pi 4/Ubuntu GPIO/SPI access follows
the existing WildRobot spidev/RPi.GPIO implementation.

## Export on the training/development machine

The November example below requires its matching November robot description.
For the [ICM-45686 continuation](wr2_imu_cad_retraining_20261220.md#deployment),
use the new run directory, its evaluated checkpoint and a new bundle path
throughout these instructions.

```bash
uv sync --extra training --extra export --extra dev
uv run --no-sync python -m wr2.tools.export_policy \
  --run-dir results/wr2_walking/wr2_cad20261127_contact3_continue_seed3 \
  --checkpoint results/wr2_walking/wr2_cad20261127_contact3_continue_seed3/checkpoints/000040003584 \
  --output results/runtime/cad20261127_40m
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
cp wr2/descriptions/wr2/motors.yml.example wr2/descriptions/wr2/motors.yml
```

`motors.yml` holds the physical build configuration. Set its shared top-level
`direction` to `+1` or `-1` after measuring the installed unit polarity; leave it
`null` until that test is complete. The loader applies it to all servo commands,
joint-position feedback and joint velocities, and rejects per-servo direction
overrides. Each joint record contains its physical `id` and `zero_unit`, the
absolute raw servo unit at MJCF joint angle 0 radians. The mapping is
`joint_rad = direction * (raw_unit - zero_unit) * resolution`; there is no
separate center angle or calibration flag. The loader requires a finite
`zero_unit` within 0–1000 for every joint and rejects missing/null values.
The full trained
joint range must fit the electrical 0–1000-unit range. Check all 21 mappings,
including the new hip-yaw, neck and head joints. Measure each zero against the
corresponding physical joint's model-zero pose. The sensor-to-torso quaternion
defaults to the bundle/model. The [mounted calibration wizard](../hardware/icm45686_calibration.md)
verifies the physical `imu.axis_map` in `motors.yml` and measures a fixed
`imu.level_quat_wxyz` tilt correction in the nominal torso frame.

Three bus owners operate independently at 115200 baud with a 6/6/9-servo split.
They round-robin encoders, stagger temperature/voltage/torque-enable reads and
accept only the latest queued target. Identical targets can skip redundant
writes; no nonzero deadband changes policy outputs. Encoder velocities use the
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

## Read-only qualification and supported trials

After entering the mappings, collect installed feedback before torque changes:

```bash
uv run --no-sync python -m wr2.policies.run_policy \
  --bundle results/runtime/cad20261127_40m \
  --hardware-config wr2/descriptions/wr2/motors.yml \
  --read-only --max-steps 1500
```

The template's timing limits are provisional measurement limits. Inspect the
per-joint and separate IMU ages under all three buses operating together, then
characterize command delivery under supported motion. Set operational limits
from those measurements and mark `timing.qualified` when reviewed.
Read-only sessions build the actor observation, run ONNX inference and log predicted
actions on every tick, so this check includes policy and logging work. These
actions are not sent to hardware; it is a timing test, not a balance evaluation.
They never enable, disable or move servos, including on exit. Fresh valid
encoder, gyro/quaternion and health samples are required before startup succeeds.

For policy trials, support the robot and keep the physical power-stop accessible.
Choose the software action delay explicitly after measuring the installed
transport/actuation latency. TB skips its simulated delay on real hardware; use
zero if the measured physical latency already supplies the trained delay.
Avoid adding a second 20 ms delay without evidence.

```bash
uv run --no-sync python -m wr2.policies.run_policy \
  --bundle results/runtime/cad20261127_40m \
  --hardware-config wr2/descriptions/wr2/motors.yml \
  --action-delay-steps 0 --max-steps 250 --command 0 0 0
```

This example uses zero additional delay conditionally on that measurement.
Preparation is additional to the bounded active trial. First qualify standing;
then use short supported walking trials within the trained physical command
range. Fixed command arguments are in m/s, m/s and rad/s.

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
