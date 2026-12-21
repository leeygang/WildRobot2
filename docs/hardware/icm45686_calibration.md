# Prepare ICM-45686 calibration on the mounted torso

The mounted raw SPI test `icm45686_20261221_060646_2213d1`, revision `e5951b4`,
passes three 60s cycles at 201.819–201.832Hz, preserving 36,328 reports with a
maximum gap of 7.157ms. Artifact/source hashes and independent decoding match.
The sensor is mounted in the torso and its XYZ arrows are visible. Perform the
following measurements next. Preparing the
plan does not open SPI/GPIO, reset the sensor, access motors or change config.

```bash
# On the Mac: inspect the current configuration and procedure, no hardware run.
uv run --directory .worktrees/icm45686-timing --extra dev \
  python -m wr2.tools.calibrate_icm45686 plan

# Mounted raw test (already passed; retain this command for later setup changes).
uv run --directory .worktrees/icm45686-timing --extra dev \
  python -m wr2.tools.probe_icm45686 run \
  --host wrdev.local --duration 60 --cycles 3
```

The current configuration has no gyro bias, accelerometer bias/scale or measured
axis map. Passing the raw probe does not populate them. Bench means are useful
for comparison, but are not installed as calibration values.

The mounted capture's stationary gyro mean has magnitude ~0.0051rad/s and
gravity magnitude is 1.01562–1.01579g. These are uncalibrated measurements at
24.875–26.125°C. One pose cannot separate accelerometer bias/scale from tilt;
measure the full six-pose set. Use a dedicated gyro capture in the installed
operating condition instead of copying earlier bench offsets.

## What to measure

| Measurement | Purpose | Method | Saved parameter |
|---|---|---|---|
| Gyro zero-rate bias | Remove a stationary angular-rate offset that causes attitude/yaw drift | Still torso at operating temperature; 10s settling + 10s capture | `imu.calibration.gyro_bias_rad_s` |
| Accelerometer bias and sensitivity | Supply accurate gravity vectors to software fusion | Six opposite gravity poses; 1s settling + 3s capture per pose | `accel_bias_m_s2`, `accel_scale` |
| Sensor-to-torso axes | Convert both sensors into the policy's physical frame | Positive yaw, pitch and roll rotations, using actual gyro timestamps | `imu.axis_map` |

Bias and scale are stored in the sensor frame described by the printed arrows.
Runtime corrects the readings first, then rotates them into the torso frame:

```text
gyro_corrected = gyro_raw - gyro_bias                 # rad/s
accel_corrected = (accel_raw - accel_bias) * scale    # m/s²
torso axes = +X forward, +Y left, +Z up
```

Gyro scale, cross-axis sensitivity and a temperature model are not determined
by these static captures. Retain factory gyro sensitivity and verify it with
known-angle turns. Measure a temperature model only if repeated operating
temperature tests show unacceptable drift. The ICM has no magnetometer:
absolute compass heading is unavailable; initial relative yaw is zeroed at
runtime. Do not zero roll/pitch to hide a mounting error or calibrate the
sampling frequency, SPI rate, training noise or policy timing as sensor bias.

## Physical preparation

Keep the sensor rigidly mounted. Support the torso/robot so it can rest without
hand tremor or vibration, and disable motor actuation while manually positioning
it. Strain-relieve the IMU wires. For gyro calibration, use a stable pose and
let the board approach its normal operating temperature; the script's 10s
settling time is a minimum, not proof of thermal equilibrium. Temperature is
recorded alongside the measured gyro bias.

The board's printed arrows define the sensor axes. For a negative pose, point
the corresponding positive arrow downward. The IC's pin-1 mark, usually a dot,
identifies the first package terminal and orients the datasheet drawing. It is
unnecessary when the sensor-axis arrows are readable.

The current mount solver represents a signed permutation of sensor axes, so
the mounting must align sensor axes with torso axes. It does not estimate an
arbitrary continuous 3D mounting rotation. Record which arrows point forward,
left and up before running the axis test; compare that observation with the
measured result rather than copying the CAD mount.

## Six accelerometer poses

Rotate and support the entire torso until the selected sensor direction points
upward. The table describes the desired corrected reading; raw values may
contain bias and scale error. A small rectangular support or level helps hold
the pose. Do not move through poses while capture is in progress.

| Direction pointing upward | Desired corrected accel XYZ, m/s² |
|---|---|
| +X | `[+9.80665, 0, 0]` |
| −X | `[−9.80665, 0, 0]` |
| +Y | `[0, +9.80665, 0]` |
| −Y | `[0, −9.80665, 0]` |
| +Z | `[0, 0, +9.80665]` |
| −Z | `[0, 0, −9.80665]` |

Press Enter only once the supported pose is still. The tool shows the raw
acceleration vector and its dominant signed axis. A wrong pose is retried
immediately; `q` or Ctrl-C exits without saving partial calibration. If the
whole torso cannot be supported in all six poses, stop and choose a fixture
or calibrate the module separately, then recheck the mounting axes after it
is reinstalled. An upright-only capture cannot identify all six coefficients.

For each axis, the fit uses the positive/negative pose means:

```text
bias = (positive + negative) / 2
scale = 2 * 9.80665 / (positive - negative)
```

All six corrected vectors must match their targets within 0.05g. This checks
pose alignment and the diagonal model; it is a fit residual, not independent
validation. The capture also rejects non-finite data, gross movement and
bad freshness/rate. Static validation cannot distinguish all slow deliberate
rotations from gyro bias, so physical stillness is essential.

## Mounting axes and independent validation

Return the supported torso to its starting pose before each motion:

1. Yaw **LEFT**, counter-clockwise viewed from above: positive torso Z.
2. Pitch **DOWN**, nose down: positive torso Y.
3. Roll **RIGHT**, right side down: positive torso X.

Each step records a 1s still baseline, then a 2s motion interval. At START,
rotate 30–45° once and hold until STOP. Do not rotate back during capture.
The tool subtracts the baseline gyro mean, integrates using actual timestamps,
and checks a dominant axis and right-handed map. It keeps WildRobot's 0.5rad
minimum angle and 0.85 dominance thresholds; these alone do not prove precise
mount alignment.

After calibration, return upright for the 3s Fusion initialization and a 60s
stationary production-worker test. It checks the actual 200Hz acquisition and
50Hz consumer, finite normalized orientation, both report ages, corrected
gravity magnitude, gyro residual and Euler/yaw stability. Provisional bench
targets are gravity mean error/STD ≤0.02g, gyro mean norm ≤0.02rad/s, Euler
STD ≤0.03rad and total yaw change ≤0.05rad. These are diagnostic limits, not
measured walking-stability bounds.

Also perform separately measured ±30° roll/pitch and a ~90° yaw turn. Compare
the physical signs and angles with the reported orientation, then hold still
to assess drift. This independent check is needed even when the six-pose fit
is good. The present `verify` command checks a stationary stream; it does not
automatically certify known-angle motion accuracy. Repeat the gyro/drift check
at the robot's operating temperature before supported policy trials.

## Run remotely from the Mac after preparation

The mounted raw test publishes the reviewed commit into a Pi worktree. Inspect
its state and copy the `source` path; this supplies code already deployed and
an installed runtime environment:

```bash
uv run --directory .worktrees/icm45686-timing --extra dev \
  python -m wr2.tools.probe_icm45686 status --latest
ssh -t leeygang@wrdev.local
# On the Pi, cd to the exact source path printed above.
wr2_cal_config=/home/leeygang/projects/WildRobot2/wr2/descriptions/wr2/motors.yml
.venv/bin/python -m wr2.tools.calibrate_icm45686 plan --config "$wr2_cal_config"
```

Use the canonical physical config with `--config` to preserve its servo IDs,
zeros and board ports. If the plan reports `migration_required: true`, run
`init` once on that file; it changes only IMU settings and clears old IMU
calibration. Do not run `init` again after measuring values. Then run:

```bash
.venv/bin/python -m wr2.tools.calibrate_icm45686 gyro --config "$wr2_cal_config"
.venv/bin/python -m wr2.tools.calibrate_icm45686 accel --config "$wr2_cal_config"
.venv/bin/python -m wr2.tools.calibrate_icm45686 axes --config "$wr2_cal_config"
.venv/bin/python -m wr2.tools.calibrate_icm45686 verify --config "$wr2_cal_config" --duration 60
```

Accepted measurements save atomically. Rejected or interrupted calibration
does not save partial values. Calibration clears `timing.qualified`; it never
qualifies motor delivery, enables torque or changes training. Next run the
[full read-only runtime](../design/runtime.md#read-only-qualification-and-supported-trials)
with all servo buses and ONNX inference before any supported walking trial.

## References and ToddlerBot comparison

Local ToddlerBot `toddlerbot/sensing/IMU.py` uses BNO08X on-chip game-vector
fusion, a fixed mount transform and initial yaw removal. Its
`toddlerbot/policies/calibrate.py` calibrates motor zeros using torso pitch;
it is not a raw accelerometer/gyro calibration procedure. WR2 preserves TB's
200Hz acquisition and 50Hz policy interface. Its explicit raw calibration is
needed because ICM-45686 supplies unfused acceleration/gyro.
Sensor bias, gravity in SI units and statistical capture windows do not scale
with robot height. Existing WR2 policy normalization and timing remain unchanged.

- [Fusion v1.2.11 calibration model and gyro offset correction](https://github.com/xioTechnologies/Fusion/tree/v1.2.11#sensor-calibration-models)
- [PX4 gyro calibration](https://docs.px4.io/main/en/config/gyroscope)
- [PX4 accelerometer calibration](https://docs.px4.io/main/en/config/accelerometer)
- [TDK ICM-45686 datasheet, axis diagram on page 31](https://raw.githubusercontent.com/tdk-invn-oss/motion.arduino.ICM45686/main/doc/DS-000489%20ICM-45686%20v1.1.pdf)
- [ToddlerBot paper](https://arxiv.org/abs/2502.00893)
