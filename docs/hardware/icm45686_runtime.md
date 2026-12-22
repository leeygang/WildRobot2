# ICM-45686 calibration and runtime integration

The ICM-45686 is WR2's default IMU. [Mounted raw acquisition](icm45686_timing_diagnostics.md#mounted-torso-confirmation)
passed three 60 s cycles at 201.819–201.832 Hz with a worst gap of 7.157 ms.
Calibrate the physical torso and qualify installed timing separately.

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

For an individual measurement, use the [one-test menu](icm45686_calibration.md#repeat-one-calibration-with-the-joints-at-zero).
Support WR2 securely. For any test, keep motor power off and type **s** at
the servo prompt to skip zeroing, or turn on motor power and press **Enter**
to zero the 19 leg, waist and arm servos. Under **3** (front to back)
or **4** (left to right), choose **1** to calibrate with a signed digital
level reading or **2** to verify against a fresh reading. Only calibration
holds zero during the measurement. **6** checks stability without a level.
The menu always skips `neck_yaw` and
`head_pitch`. Back at the main menu, press **s** to save and **q** to quit.

Keep the board mounted with printed +Y forward, +X right and +Z up. Review
the [illustrated wizard guide](icm45686_calibration.md) and run

```bash
uv run --extra dev python -m wr2.tools.calibrate_icm45686 wizard --host wrdev.local
```

The wizard reuses the Pi's saved gyro bias, fits accelerometer bias and scale
from approximate stationary poses, and checks three independent positions.
Two independent level captures supply the residual tilt after the fixed
`["+Y", "-X", "+Z"]` axis map. Three directed rotations confirm the mounting.
The hardware adapter composes the tilt with the axis map before Fusion.
The model's nominal IMU site and the policy's torso-frame contract stay fixed.

The full IMU-only wizard verifies the candidate with the production IMU worker
for 60 s of stability and 10 s per axis of accuracy before updating the
physical build file. Other steps, including full
[read-only timing checks](../design/runtime.md#read-only-qualification-and-supported-trials)
with three servo buses and ONNX inference, still precede supported trials.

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
