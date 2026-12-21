# ICM-45686 calibration and runtime integration

The ICM-45686 replaces the default BNO085 runtime sensor. Raw SPI acquisition
was verified on the Pi; calibrated orientation and installed runtime timing
still require physical qualification. The buffered 3×60s repeat still failed
one 55.848ms host gap, after the original 368.365ms gap; see
[the capture review](icm45686_board_test.md#2026-12-19-buffered-60-second-repeat).

## Design and ToddlerBot comparison

| Concern | ToddlerBot source | WR2 implementation |
|---|---|---|
| Acquisition | `toddlerbot/sensing/IMU.py`: 5000µs gyro/game-vector reports, threaded 200Hz | ICM acceleration/gyro at 200Hz in a separate worker |
| Orientation | BNO08X on-chip game-vector fusion | x-io Fusion six-axis AHRS; ICM has no fused quaternion |
| Axes/units | Mount transform, wxyz quaternion, torso gyro | Calibrate sensor vectors, rotate to torso, fuse there; wxyz and rad/s |
| Heading | Initial yaw removed, game-vector yaw relative | Same relative yaw contract; no absolute heading source |
| Gyro filtering | Active thread passes raw gyro; Butterworth calls are commented out | Bias correction, no added gyro low-pass filter |
| Policy | 50Hz consumer | Existing 20ms WR2 tick, history, normalization and action timing |

`wr2/sensing/icm45686.py` retains the verified TDK/PX4 register protocol, ±8g
and ±2000deg/s ranges. `icm45686_imu.py` adds calibrated orientation and worker
lifecycle. `RealWorld` selects the configured sensor; old BNO configurations
remain supported. No servo logic or policy input layout changes.

The estimator uses the published [x-io Fusion v1.2.11](https://github.com/xioTechnologies/Fusion/tree/v1.2.11)
implementation of the revised complementary AHRS in chapter 7 of
[Madgwick's thesis](https://x-io.co.uk/downloads/madgwick-phd-thesis.pdf).
Its Pi ARM64/Python 3.10 wheel avoids a new native build or Python upgrade.
Settings follow the project's example: NWU, gain 0.5, acceleration rejection
10°, gyro range 2000deg/s, recovery period 1000 samples (~5s). Magnetometer
input is absent. Integration uses actual host receive intervals, including
the observed ~201.8Hz sensor rate. Sensor acquisition latency is not measured
by these host timestamps.

Fusion initializes for about three seconds before publishing valid feedback.
Initialization requires gravity near 1g. After initialization, acceleration
rejection handles transient non-gravitational acceleration; sustained recovery
must be inspected in motion tests. Fusion's stationary residual gyro-offset
correction complements explicit bias calibration. Corrected gyro and fused
orientation have the same sample timestamp. A >50ms gap or invalid sample
faults the worker; repeated timestamps never advance freshness. There is no
synchronous logging in the acquisition thread.

Offline replay of the original `icm45686_20261219_183110_2a2587` raw captures
through this estimator, with identity
calibration and the bench axes, faults cycle 1 at report 5231 on the original
368.365ms gap. Cycles 2/3 publish 11504 initialized orientations each; stationary
Euler STD stays below 0.00288rad and yaw changes by ~0.0112rad. This verifies
the algorithm/units on recorded data, not Pi execution timing, the mounted
robot axes or dynamic accuracy. No bench calibration is silently installed.

## Run calibration from the Mac

Read the [mounted-torso calibration preparation](icm45686_calibration.md)
first. It explains which parameters can be measured, all six poses, the printed
sensor axes, independent validation, and a hardware-free `plan` command.

Use the [verified SPI wiring](icm45686_board_test.md#wiring-for-the-supplied-module-labels).
Stop other users of SPI0/CE0. Support the robot; the calibration tool opens
only the sensor. Pull the committed code on the Pi, install the runtime extra,
then use an interactive SSH session from the Mac:

```bash
# On the Mac, publish the reviewed local commit before pulling it on the Pi.
git push origin HEAD
ssh -t leeygang@wrdev.local
cd ~/projects/WildRobot2
git pull --ff-only
uv sync --locked --python 3.10 --extra runtime

# Only for an existing BNO085 hardware file; the checked-in file already selects ICM.
# init clears IMU calibration/axes and timing qualification, preserving servo mappings.
uv run --no-sync python -m wr2.tools.calibrate_icm45686 init

# Measure the installed ICM; save only accepted measurements.
uv run --no-sync python -m wr2.tools.calibrate_icm45686 gyro
uv run --no-sync python -m wr2.tools.calibrate_icm45686 accel
uv run --no-sync python -m wr2.tools.calibrate_icm45686 axes
uv run --no-sync python -m wr2.tools.calibrate_icm45686 verify --duration 60
```

The checked-in hardware file and new template select ICM with unmeasured
calibration values. Run `init` only when migrating a legacy BNO file; it sets
the ICM's 50ms maximum feedback age. Create `motors.yml` from the example
only for a new build; do not overwrite existing servo calibration. Every
command accepts `--config PATH`. Measurements save atomically to that file;
rejected/interrupted captures do not save partial calibration. Saved changes
clear `timing.qualified` because feedback qualification must be repeated.

Calibration requirements follow [PX4 gyro calibration](https://docs.px4.io/main/en/config/gyroscope),
[six-position accelerometer calibration](https://docs.px4.io/main/en/config/accelerometer)
and [Fusion's sensor model](https://github.com/xioTechnologies/Fusion/tree/v1.2.11#sensor-calibration-models):

- **Gyro bias:** hold still for 10s warm-up and 10s capture. Save the mean in
  sensor-frame rad/s with temperature and sample count. Recheck at operating
  temperature; a full temperature model needs measurements across temperature.
- **Acceleration bias/scale:** hold each marked die axis +X, −X, +Y, −Y, +Z,
  −Z pointing upward in turn. Each capture lasts 3s. The fit uses opposite
  gravity measurements: `bias=(positive+negative)/2`,
  `scale=2*g/(positive-negative)`. It checks all six vector residuals ≤0.05g.
  One tilted bench capture cannot identify three-axis bias/scale. This simple
  diagonal model requires a rigid orthogonal mount; it does not fit cross-axis
  misalignment.
  When the module has no axis arrows, use the die-axis diagram on page 31 of the
  [TDK datasheet](https://raw.githubusercontent.com/tdk-invn-oss/motion.arduino.ICM45686/main/doc/DS-000489%20ICM-45686%20v1.1.pdf).
  The selected sensor-axis component should read approximately
  +9.80665m/s² or −9.80665m/s² for the corresponding pose.
- **Mount:** with +X forward/+Y left/+Z up, rotate yaw LEFT, pitch DOWN and
  roll RIGHT by 30–45° once per timed capture. The existing WildRobot signed
  axis solver rejects ambiguous, repeated or left-handed axes. Measure the
  installed board; do not copy the CAD mount as a physical measurement.
- **Motion validation:** verify tilt signs/angles and a known ~90° yaw turn,
  then hold still and measure drift over at least the 16.62s training episode.
  Gyro scale retains factory calibration; inaccurate turn integration requires
  measurement before adding scale correction. No magnetic calibration is needed.

Stored vectors are `imu.calibration.gyro_bias_rad_s`, `accel_bias_m_s2`,
`accel_scale` (schema 1). Defaults are uncalibrated identity correction, useful
for read-only diagnostics. Arming requires all three measured vectors,
`imu.axis_map`, and installed timing qualification.

`verify` exercises the actual 200Hz worker and a 50Hz consumer. It independently
checks the freshness of both quaternion and gyro reports, acquisition rate,
finite normalized orientation, finite stationary corrected gyro
and attitude stability. Provisional stationary limits are 0.03rad Euler STD,
0.05rad total yaw drift and 0.02rad/s mean gyro; these are diagnostic targets,
not a claim of walking qualification. Artifacts include per-observation Fusion
flags, sample gaps and gyro bias estimates under `results/imu/icm45686_runtime_*`.
They are written after the sensor closes. Collect them to the Mac with `scp -r`.
After calibration, launch another production-worker check directly from the Mac:

```bash
ssh leeygang@wrdev.local \
  'cd ~/projects/WildRobot2 && uv run --no-sync python -m wr2.tools.calibrate_icm45686 verify --duration 60'
```

Use [runtime read-only testing](../design/runtime.md#read-only-qualification-and-supported-trials)
next with all three servo buses, ONNX inference and session logging operating
together, without arming or writing targets. Only
reviewed installed feedback/command timing can restore `timing.qualified`.

## Walking-agent training

The source-of-truth comparison is `wr2/locomotion/walking_env.py::_paper_observation`
versus `wr2/policies/walk.py::build_observation`, with ToddlerBot's IMU source
above. The current CAD `tb_paper` recipe uses torso gyro/Euler plus heading,
21 joints, 12 actions and 15 frames: **67×15=1005 inputs**. The new sensor
adapter preserves this contract. Existing checkpoints remain structurally
compatible; hardware readiness is not established by that compatibility.

The CAD configuration's gyro white noise is **0.300986rad/s** before its
`s=0.83060336` normalization (**0.25** in the actor input); Euler white noise
is **0.1rad**. The active Paper
observation path applies these white-noise terms. Colored/bias-walk fields
used by the other observation path do **not** provide Paper yaw-drift coverage.
The bench gyro noise (~0.001rad/s) is already much smaller than configured
white noise. Bench data do not measure fusion error under walking acceleration,
temperature drift, yaw error or estimator latency.

ToddlerBot's `mjx_env.py::_get_imu_noise` includes colored AR(1) noise and
gyro/orientation bias walks. WR2's active `_paper_observation` currently uses
white noise only. If measured drift or delay needs training coverage, change
that active path; tuning unused colored-noise settings does not add coverage.
MuJoCo gyro/frame-quaternion sensors describe the torso site's physical frame,
not BNO085 firmware, so the hardware switch does not require different simulated
sensor types. Keep the existing site and frame contract; update geometry or
mass only from measurements if the replacement changes the modeled robot.

Keep the current model, 20ms tick, 0.60s gait, observation scaling and action
queues. Reuse the evaluated best checkpoint for deterministic export parity
and supported evaluation after calibration/timing pass. A sensor substitution
alone does not justify a fresh 200M run. First measure dynamic tilt/yaw error,
gyro drift and end-to-end observation age under realistic load. If those errors
exceed the trained envelope, add measured noise/drift/delay to the active Paper
path with a reference-replay check, then use a ToddlerBot-aligned **200M
continuation** from the current best checkpoint. Retain/evaluate intermediate
checkpoints. No speculative noise values or training changes are introduced
by this integration.

Public design reference: [ToddlerBot paper](https://arxiv.org/abs/2502.00893).
Register references and the verified raw metrics are in the [board-test guide](icm45686_board_test.md).
