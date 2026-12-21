# Calibrate the fixed WR2 ICM-45686

Use this procedure for the torso with **ICM +Y forward, +X right and +Z up**.
Leave the IMU mounted. Support the robot with motor power off, keep the Pi and
IMU powered, and stop other SPI users. For the accelerometer poses you can
hold WR2 with your elbows braced or prop up the torso. Use a firm support
and a small level for the mechanical reference.

## Run from the Mac

In Terminal at the root of the updated repository, run

```bash
uv run --extra dev python -m wr2.tools.calibrate_icm45686 wizard --host wrdev.local
```

The Mac deploys the committed revision on an `imu-loop/icm-cal-…` branch into
a separate Pi worktree and runs the prompts over SSH. The active Pi checkout
stays on its existing revision. The wizard uses the **Pi's installed configuration**
at `/home/leeygang/projects/WildRobot2/wr2/descriptions/wr2/motors.yml`. It
reuses its measured gyro bias. A Mac checkout can show null calibration values
even when the Pi has a saved bias. A missing bias triggers a stationary 10 s
warm-up and 10 s measurement. Do not run `init` on an already configured ICM.

Add `--dry-run` to preview the checkout and paths without publishing or connecting.
The local `plan` operation reads only the local YAML. On the Pi you can use
`wizard --config /absolute/path/to/motors.yml` with the updated runtime extra.

## 1. Rest the torso in different poses

**Read the next instruction, position WR2, then press Enter for that pose.**
Take as long as you need to move and support the torso. The wizard waits
for confirmation before every pose and retry. After Enter, keep the same
approximate tilt for **eight seconds**, until **DONE**. Small hand tremors
are OK. If you shift briefly, settle back into the pose and keep holding.
The wizard selects the steadiest continuous 2–3 seconds and reports the
interval it used. If no interval passes, it shows the limiting measurement
and its threshold. Brace your forearms, let the torso settle and press Enter
to retry. A failed attempt preserves your other poses. Type `q` to pause.

**After upright, lay WR2 on its back with its chest facing the ceiling.**
Keep the head and waist roughly level with each other. Leave the torso resting
there until the wizard says **DONE**. After **Accepted**, move to the next pose.

“Already covered” in older versions means the current tilt matches a saved
pose. The wizard now names the closest saved pose and suggests a new position.
Turning the robot in place leaves gravity pointing the same way. Tip or roll
the whole torso instead. For a diagonal, start with WR2 on its back, roll it
partway onto one side and use a support to keep it there.

| Torso position | Sensor direction roughly up |
|---|---|
| Upright | +Z |
| On its back, face toward the ceiling | +Y |
| On its front, face toward the floor | −Y |
| Resting on its left side | +X |
| Resting on its right side | −X |
| Head lower than waist on a support | −Z component |

For downward coverage, tilt past horizontal so the head is lower than the
waist. A supported downward diagonal can work. Avoid placing weight on the
head, camera or cables. For extra poses, prop the torso between two sides,
such as halfway between its back and left side.

### Diagonal poses after the first six

Use the pictures as examples. The wizard suggests a tilt according to your
saved poses, so the order can vary. For A, start with WR2 on its back and
raise both shoulders together. For E, raise the right side only, leaving
the left shoulder lower. Pause on the support without measuring an angle.
Press Enter for each new tilt, including the three check poses.

![Six example torso tilts with green supports and chest direction marked in orange](wr2_diagonal_poses.png)

The wizard fits three sensor biases and three scale factors from **at least
nine** distinct stationary means. It uses only the magnitude of the corrected
acceleration. The next **three new orientations** test the fitted values.
They never participate in the fit. If a fit pose is suspect, you can replace
it and take new independent checks. A failed validation can be repeated as a
complete set of three without changing the fit.

## 2. Level the torso once

![Top view of the two level shoulder surfaces](wr2_torso_level_reference.png)

The [MuJoCo torso mesh](../../wr2/descriptions/wr2/wr2.xml) places both
turquoise faces at Z = 96 mm in the torso frame. Use one of these fixed
faces, clear of the raised rim, and cross-check the other. Level it
front-to-back and side-to-side. Press Enter and hold still for 10 s.

The wizard applies the accelerometer fit and the nominal board mapping
`["+Y", "-X", "+Z"]`. It computes the shortest rotation that brings the
corrected upright specific force to torso +Z. The fixed tilt correction
`imu.level_quat_wxyz` is applied after the axis map to **both** acceleration and
angular velocity, before Fusion. The runtime keeps real roll and pitch on startup.
Gravity cannot determine yaw. The board arrows establish nominal yaw and the
next step verifies directions.

## 3. Verify the three motion directions

Return upright before each motion. Press Enter and stay still through the
one-second baseline. After **START**, rotate once, then hold until **STOP**.
Take about 30–45° as a guide. Do not return during the three-second capture.

| Motion | Expected dominant gyro axis | Positive torso axis |
|---|---|---|
| Turn left, counterclockwise seen from above | +Z | Z |
| Pitch nose down | −X | Y |
| Roll right, right side down | +Y | X |

The direction check uses integrated gyro vectors and actual receipt intervals.
A reversed, too-small or ambiguous movement repeats just that step. This does
not measure gyro sensitivity. Factory gyro scale is retained.

## 4. Return to level and verify

Recheck the same physical surface with the level. Press Enter and keep the
torso still for Fusion initialization and the following 60 seconds. The
production worker samples at 200 Hz while the consumer reads at 50 Hz.
Only a successful run installs the staged calibration atomically. Other
hardware settings and the saved gyro capture are preserved. The wizard
clears `timing.qualified` and never opens a motor device.

**Use this updated runtime revision for deployment.** Earlier revisions
do not read the new leveling quaternion. Calibration does not update an
older active Pi checkout. Run the [full read-only test](../design/runtime.md#read-only-qualification-and-supported-trials)
with the physical configuration before qualifying motor timing or walking.

## Pause, resume and results

Press Ctrl-C while collecting or enter `q` at a prompt. To continue from
the last accepted measurement, run this on the Mac from the repository root.

```bash
uv run --extra dev python -m wr2.tools.calibrate_icm45686 wizard --host wrdev.local --resume
```

The Pi reads `.motors.yml.icm45686-progress.json` beside its installed config
even when a new Git revision is deployed. With `--resume`, a missing checkpoint,
an empty pose list or a changed config stops the wizard before opening SPI.
Without either flag the wizard resumes available progress or starts a new run.
Six accepted poses lead to fit pose 7. After nine fit poses the next prompt
is **Pose 10 (check 1 of 3)**. A failed verification keeps the accepted
poses, leveling and direction checks and leaves the installed file unchanged.
Successful installation clears the pending checkpoint.
Enter `L` at the resume prompt to redo leveling and direction checks.
Use `--restart` to discard the pending run, for example after moving the IMU
or changing hardware. A changed configuration prevents reuse of stale progress.

The Mac stores the run manifest and downloads `summary.json` and
`samples.json` from completed verification under
`results/imu/icm45686_calibration/<session>/`. The summary includes the
candidate IMU data, orientation stability, corrected gravity, residual
gyro, drift and timing. The Pi stores the same verification files under its
project's results directory. Standalone Pi operations (`gyro`, `accel`,
`level`, `axes`) save individual successful stages directly. Use the wizard
for the full staged procedure.

## Acceptance criteria and references

These are WR2 diagnostic choices for this installation.

- For each accelerometer pose the wizard searches 2, 2.5 and 3 s windows
  at 0.1 s intervals and at the end of the capture. It uses the stored gyro
  bias. Limits are 4°/s RMS angular speed, 1°/s magnitude of mean angular
  velocity, 0.02g standard deviation on each acceleration axis and 0.03g
  change between the first and last quarter-second mean acceleration vectors.
  The smallest worst fraction of these limits wins among valid new poses.
  The window must contain 160–240 reports per second and measure 0.8–1.2g.
  A timing gap over 50 ms anywhere in the capture still fails the attempt.
  Gyro bias, mechanical leveling and direction baselines retain stricter
  stillness checks. The motion limits are provisional for handheld use.
- Gravity samples must be separated by at least 20°. Coverage includes
  both signs of each sensor axis with a normalized component of at least
  0.55, plus a fit Jacobian condition number of at most 20 at initialization.
- The fitted and independent sets must each have mean absolute gravity
  error ≤0.01g and maximum error ≤0.02g. The fit minimizes the radial error
  of `(accel_raw − bias) * scale` relative to 9.80665 m/s² with NumPy.
- The mechanical correction must be tilt only and at most 10°. The motion
  check retains WildRobot's minimum 0.5 rad excursion and 0.85 direction cosine.
- Verification requires mean upright tilt ≤1°, roll and pitch standard
  deviation ≤0.5° each, yaw standard deviation ≤0.03 rad, yaw change ≤0.05 rad,
  mean gyro norm ≤0.005 rad/s and gravity mean error and standard deviation
  ≤0.02g. The existing 160–240 Hz acquisition range and 50 ms freshness
  bounds still apply. The test also checks valid orientation and fresh
  consumer observations. Host timing does not measure all sensor latency.

ToddlerBot's `toddlerbot/sensing/IMU.py` uses BNO08X game rotation, fixed
mount transforms and relative yaw. WR2 preserves its interface and timing.
The ICM returns raw vectors. WR2 follows the [IMU-TK practice of selecting
stationary intervals](https://github.com/Kyle-ak/imu_tk/blob/master/src/calibration.cpp)
and uses [ArduPilot's gravity-magnitude
approach](https://github.com/ArduPilot/ardupilot/blob/master/libraries/AP_AccelCal/AccelCalibrator.cpp)
and [separate mechanical leveling](https://ardupilot.org/copter/docs/common-accelerometer-calibration.html).
The [Fusion calibration model](https://github.com/xioTechnologies/Fusion/tree/v1.2.11#sensor-calibration-models)
is applied in SI units before conversion to Fusion inputs. These measurements
do not depend on the robot's height or alter its training normalization.
