# Calibrate the ICM-45686 on WR2

Keep the board fixed on the torso. Leave the Pi and IMU powered. Start with
motor power off and stop other SPI and servo controllers. The printed arrows on this installation
point +Y forward, +X right and +Z up. **Left and right always mean the
robot’s own sides.** If you stand behind WR2, your left matches its left.

## Repeat one calibration with the joints at zero

For the **forward accuracy check only**, keep motor power off. This shortcut
uses the installed correction without loading pending poses, zeroing servos
or saving any changes.

```bash
uv run --extra dev python -m wr2.tools.calibrate_icm45686 verify-forward --host wrdev.local
```

Use a fresh [signed digital reading](#use-a-single-axis-digital-level).
After the check passes, continue with the
[read-only timing run](../design/runtime.md#2-collect-read-only-timing-from-the-mac).

From the Mac repository root, open the menu with

```bash
uv run --extra dev python -m wr2.tools.calibrate_icm45686 wizard --host wrdev.local --one-test
```

The menu reads the **Pi’s installed** `motors.yml`. It can also use the
accelerometer fit from a paused wizard after the three check poses pass.
You do not need to repeat those poses to set a new level.

Each numbered action shows **[measured]** or **[unmeasured]** for the
current calibration, including unsaved measurements. For **3** and **4**
the main menu shows calibration status. Open either submenu to see the
separate accuracy result. Option **5** needs all three motion checks.
Option **6** shows **[measured]** after a passing 60-second stability check.
Each check uses its latest matching report for the same IMU and SPI settings.

**All six tests can run with motor power off.** At the servo prompt, type
**s** and press Enter to skip zeroing for this test. The wizard bypasses
servo configuration checks and leaves the servo buses untouched. Press
**q** to return to the menu. At the main menu, **s** saves changes.

Pressing **Enter** alone at the servo prompt moves 19 joints across the legs,
waist and arms to zero. The wizard skips `neck_yaw` and `head_pitch` even
if their zeros are set. Their zeros may stay unset and those servos can be
disconnected.

| Choose | What happens |
|---|---|
| **1** | Remeasure stationary gyro bias |
| **2** | Continue an incomplete accelerometer set or measure a new set |
| **3** | Front to back (pitch). Choose **1** to calibrate or **2** to verify accuracy. |
| **4** | Left to right (roll). Choose **1** to calibrate or **2** to verify accuracy. |
| **5** | Check left turn, forward pitch and right lean |
| **6** | Check stationary stability for 60 seconds. No level needed. |
| **s** | Save the staged measurements to the Pi and return to the menu |
| **q** | Exit the menu and discard changes since the last save |

### Use a single-axis digital level

Support WR2 on a firm surface, close to upright. A small tilt is fine.
Use the level's **absolute degrees** mode. Leave relative mode off and
never press ZERO on the torso. Rest the base flat on a
[fixed shoulder pad](#2-level-the-torso-in-two-directions). Check which end
is physically **lower**. Some arrows indicate which end to raise.

| Menu | Orient the level | Positive input | Negative input |
|---|---|---|---|
| **3** | Back to chest | Front lower, e.g. `+2.3` | Back lower, e.g. `-2.3` |
| **4** | Along the shoulders | WR2's right lower, e.g. `+1.6` | WR2's left lower, e.g. `-1.6` |

1. Select **3 → 1 → s** to calibrate front to back with motor power off.
   Wait for the display to settle. Type the signed angle in degrees and
   press Enter to start. Leave WR2 and the level untouched for **10 seconds**.
2. Rotate the level a quarter turn. Select **4 → 1 → s** and enter the
   new reading. You can reposition the torso between measurements.
3. Repeat the motion checks with **5** if needed. Then change the support
   slightly so the reference angle differs from the calibration reading.
   Select **3 → 2 → s** and enter the new front-to-back reading. Repeat
   with **4 → 2 → s** for left to right. Wait about 3 seconds for startup
   and 10 seconds for each check. The IMU reports its error against each
   reading without adjusting the calibration.
4. Remove the level. Select **6 → s** and let WR2 rest for the stability
   check. At the main menu, **s** saves calibration changes. **q** quits.

You can measure either direction first, save one and finish later, or repeat
just one. Old bubble-level readings count as 0°. A new calibration keeps the
other direction and clears the previous motion checks. Both references must be
available before verifying accuracy or choosing **5** or **6**. Saving clears timing qualification
and leaves servo zeros unchanged.

To **hold calibrated joint zeros during leveling**, support WR2 with feet unloaded,
limbs free and the motor power switch within reach. At the servo prompt,
turn on motor power and press **Enter**. Wait for **Verified 19 servo zeros**.
Adjust the support without pushing against a powered joint. The 90-second
hold includes positioning and recording. Readback checks run before and
after capture. A failed check discards that measurement.

Only the **Calibrate** submenu action holds torque during capture if you
choose zeroing. All other actions release torque before the IMU test.
Keep supporting WR2 and switch motor power off after release.
Within a test, **q** cancels that step and returns to the menu.
Ctrl-C interrupts the session. Only **s** installs menu changes. Paused wizard
poses stay available. Repeated verification reports are collected on the Mac
in separate `verify_001`, `verify_002`, … folders when the menu exits.

For powered tests, all three USB buses must be mapped and the 19 participating `zero_unit` values
measured. The menu lists missing required zeros and blocks motion if any are unset. Use
[servo setup option 4](servo_setup.md#calibrate-the-unit-for-joint-zero) to
measure them. The menu uses the existing HTD-45H setup speed, position mode,
health and angle-limit checks. After the move, the 19 joints must be within
five encoder units for three consecutive sweeps. The menu uses the same
[settling window and three verification retries](servo_setup.md#calibrate-the-unit-for-joint-zero)
as servo setup. A missing torque reply allows three additional torque reads
without repeating the movement or torque command. Confirmed torque loss and
drift before or after level capture still fail immediately. If release cannot
be verified, cut motor power.

ToddlerBot's `tools/calibrate_zero.py` stores joint zero positions separately
from IMU alignment. WR2 follows the same separation. During leveling it sends
the stored HTD-45H raw positions with a shared travel duration based on the
slowest move at 20°/s. The external level supplies the upright reference.

## Start or resume from the Mac

From the repository root, run the following command to **continue a paused run**.
It uses the Pi’s saved progress, including measurements from earlier wizard versions.

```bash
uv run --extra dev python -m wr2.tools.calibrate_icm45686 wizard --host wrdev.local --resume
```

For a first run, omit `--resume`. To see the pictures alongside the wizard,
open a second Terminal in the same folder and run

```bash
open docs/hardware/wr2_basic_poses.png docs/hardware/wr2_diagonal_poses.png docs/hardware/wr2_torso_level_reference.png
```

| Step | Before pressing Enter | After pressing Enter |
|---|---|---|
| Gyro, only if missing | Rest WR2 on a firm surface and let go | Leave it still for 20 seconds |
| 1. Collect tilts | Put WR2 in the suggested pose or another new tilt | Hold for 8 seconds until **DONE** |
| 2. Set upright | Enter each [signed digital level reading](#use-a-single-axis-digital-level) when prompted | Keep WR2 still for 10 seconds per direction |
| 3. Check movement | Start upright, ready to move the whole torso | Wait for **START**, move once, then hold until **STOP** |
| 4. Verify | Support WR2 near upright and let go | Check stability for 60 seconds, then check each direction with a fresh reading |

The ordinary wizard reuses your saved gyro bias. No need to run `init`.
Without `--one-test` it uses the IMU only. Leave motor power off in this mode.
The Mac launches the prompts over SSH.

## 1. Collect different tilts

**Position WR2 first, then press Enter.** There is no countdown while you
decide how to hold it. Brace your elbows or use a firm wedge. Small tremors
are OK. If you shift, settle back into the same tilt. The wizard uses the
steadiest continuous 2–3 seconds of the eight-second recording.

| Key at the pose prompt | What happens |
|---|---|
| **Enter** | Record the pose you are holding |
| **n**, then Enter | Show another suggestion for this same step when available. No recording starts |
| **q**, then Enter | Pause and keep all accepted positions |

When you see **DONE**, relax. **Accepted** means the pose was saved. Read
the next instruction before moving again. You can go straight to a new
position without standing the robot up each time.

### Basic positions

Change which side of the torso faces the ceiling. Walking WR2 around the
table or turning it left and right while it stays upright gives the same
gravity reading. For example, after upright, lay WR2 on its back with
the chest facing the ceiling and the head level with the waist.

![Six supported torso positions showing which side faces up and where to place supports](wr2_basic_poses.png)

For **head below waist**, start on the back. Support the shoulders on a
low cushion and lift the waist until the torso slopes steeply down toward
the head. Keep the head and camera clear. Full inversion is unnecessary.

### Extra tilts and check poses

The **number** counts saved positions. The **letter** identifies a picture.
There is no fixed order for A–H. Use any position that gives a new tilt.
You do not need to measure a precise angle. Halfway between two positions is
usually a useful starting point.

- **A–D, leans.** End with the head higher than the waist.
- **E–F, rolls from the back.** Lie flat with the chest up. Raise one shoulder
  and the hip on that same side together. Keep the head level with the waist.
- **G–H, rolls from the front.** Start with the chest down, keeping weight off
  the camera. Raise one shoulder and hip together. Keep the head level with the waist.

![Eight diagonal poses with support points, shoulder heights and chest directions](wr2_diagonal_poses.png)

### If a pose repeats

**“Steady, but too close to pose 10 (C · Lean left)”** means your hold
was steady enough. The tilt was within 20° of a saved one. Press **n**
and Enter for another suggestion or return to the starting position in
the current prompt. Only a new tilt can advance the count.

For example, to change from **C** to **G**, first lay WR2 fully horizontal,
chest down. Lift its **right shoulder and right hip together** until the
torso is halfway onto its left side. The chest should face diagonally down.
Check that the head is still level with the waist. Now press Enter.

**“No steady interval”** means the wizard could not find two steady seconds.
Support more of the torso, brace your forearms, and retry the same tilt.
A timing gap message concerns the data stream. Resume the run before
retrying that step. Accepted poses stay saved.

The wizard uses at least nine positions to calculate the accelerometer
correction and three new ones to check it. **Pose 10 (check 1 of 3)** is
normal progress. If the fit needs another direction, follow the extra
suggestion. If a fit pose needs replacing, the wizard keeps the other fit
poses and requests fresh checks. A failed check set can be repeated with
the same fit.

## 2. Level the torso in two directions

![Top view of the two level shoulder surfaces](wr2_torso_level_reference.png)

The [MuJoCo torso mesh](../../wr2/descriptions/wr2/wr2.xml) places both
turquoise faces at Z = 96 mm in the torso frame. Use one of these fixed
faces, clear of the raised rim. Keep the torso close to upright throughout.
Use the [sign table](#use-a-single-axis-digital-level) for each reading.
The input range is ±10°. The nominal IMU up vector must also stay within
10° of upright, so aim for a few degrees of tilt.

The wizard applies the accelerometer fit and the nominal board mapping
`["+Y", "-X", "+Z"]`. Each entry in `imu.level_references` pairs the measured
unit up vector with the signed digital reading. With torso X forward, Y left
and Z up, the corrected X component must equal `−sin(front angle)` in the
first pose and Y must equal `sin(side angle)` in the second. The wizard
solves for one fixed tilt that satisfies both constraints.
The fixed tilt correction
`imu.level_quat_wxyz` is applied after the axis map to **both** acceleration and
angular velocity, before Fusion. The runtime keeps real roll and pitch on startup.
Gravity cannot determine yaw. The board arrows establish nominal yaw and the
next step verifies directions.

## 3. Verify the three motion directions

**The order changes here. Press Enter while upright, then wait for START.**
Hold the torso still for one second. At START, move the entire torso once,
roughly 30–45°. Hold the new position until STOP, then return upright.
The movement and hold share one three-second interval.

| When the wizard says START | How to move |
|---|---|
| 1. Turn left | Turn the chest toward WR2’s left as if facing someone. Keep the shoulders level. From above, this is counterclockwise. |
| 2. Tip forward | Lower both shoulders together toward the floor. Keep them at the same height. |
| 3. Lean right | Lower the right shoulder and keep the chest facing forward. |

A small, reversed or unclear movement repeats just that step. Do not return
upright until STOP. Sensor readings should follow +Z, −X and +Y respectively.

## 4. Verify stability and accuracy

Support the torso and leave it still for Fusion initialization and 60 seconds.
The production worker samples at 200 Hz while the consumer reads at 50 Hz.
The stability check allows constant tilt. For accuracy, the full wizard
then asks for two fresh [digital readings](#use-a-single-axis-digital-level),
one per direction. Only the selected axis is compared to the level. The
sideways inclination is `asin(sin(roll) × cos(pitch))` because the level
measures the slope along its base. The full wizard installs the calibration
atomically after all three checks pass. It preserves other hardware settings and the
saved gyro capture and clears `timing.qualified`. In the one-test menu,
verification tests staged values and only **s** installs them.

**Use this updated runtime revision for deployment.** Earlier revisions
do not read the new leveling quaternion. Calibration does not update an
older active Pi checkout. Run the [full read-only test](../design/runtime.md#read-only-qualification-and-supported-trials)
with the physical configuration before qualifying motor timing or walking.

## Pause, resume and results

Press Ctrl-C during a recording or enter `q` at a pose prompt. The launcher
prints a command for continuing from your Mac. Use the [resume command](#start-or-resume-from-the-mac)
with the same Pi and installed configuration.

The Pi reads `.motors.yml.icm45686-progress.json` beside its installed config
even when a new Git revision is deployed. **Changing servo zeros between
sessions preserves your IMU progress.** The wizard compares the parsed
`imu` and `spi` sections. Motor mappings, bus assignments, timing and YAML
formatting can change between sessions. Powered tests always validate the
current servo settings before motion.

Older checkpoints stored a checksum of the entire file. If that file has
changed, the wizard looks up the exact original version of `motors.yml` in
local Git history and compares its IMU and SPI settings. If the original
version is unavailable, restore the original file or its Git history to
verify compatibility. Opening the menu and quitting keeps both files intact.
The next checkpoint write or menu save stores the sensor settings directly.

With `--resume`, missing progress, an empty pose list or incompatible sensor
settings stop the wizard before opening SPI. If you edit the hardware file
while the menu is open, reopen the menu before moving servos or saving so
the wizard can load those edits.
Without either flag the wizard resumes available progress or starts a new run.
Six accepted poses lead to fit pose 7. After nine fit poses the next prompt
is **Pose 10 (check 1 of 3)**. A failed verification keeps the accepted
poses, leveling and direction checks and leaves the installed file unchanged.
Successful installation clears the pending checkpoint.
If interrupted between levels, resume to measure the remaining direction.
Enter `L` at the resume prompt to redo both levels and direction checks.
Use `--restart` with the full wizard only when you intend to discard the
pending run, for example after replacing or remounting the IMU.

The Mac creates a separate Git worktree on the Pi and runs the wizard
against `/home/leeygang/projects/WildRobot2/wr2/descriptions/wr2/motors.yml`.
This keeps the measured gyro bias and servo mappings in the installed file.
A local `plan` reads the local YAML, which can still have empty values.
Add `--dry-run` to the Mac wizard command to preview the deployment without
publishing or connecting.

The Mac downloads results under `results/imu/icm45686_calibration/<session>/`.
For a full wizard run, the top-level `summary.json` and `samples.json` cover
stability. The accuracy results are in `verify_001` and `verify_002`.
Menu checks use numbered folders in run order. The `check` field in each
summary identifies the test.
The same files remain on the Pi. Standalone Pi commands (`gyro`, `accel`,
`level-forward`, `level-left-right`, `axes`) save their own successful stages
directly. The original `level` command measures both in sequence.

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
- Each accuracy check requires absolute mean error ≤1° against its fresh
  digital reading. The digital level's stated accuracy does not by itself
  establish the accuracy of the installed IMU.
- Stability and accuracy checks require roll and pitch standard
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
