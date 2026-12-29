# Backward lean during walking

Use [the +10° training configuration](../../wr2/locomotion/configs/ppo_walking_pitch10.yaml)
as the first experiment with WR2's saved standing pose. Keep the restored
40M actor as the comparison. The angle is a simulation reference relative
to gravity. Hardware pitch must be measured again under load.

## What happened on WR2

Session `20261228_012644_256490` ran revision `e37ce7d` at 0.04984 m/s,
half tempo. Both machines verified the command trace. The operator observed
WR2 falling backward. The IMU measures the upper torso. The record has no
foot loads, external position or harness tension, so it cannot identify
the moment balance was lost.

![Hardware pitch, recorded hip targets, encoder feedback and estimated foot rotation](../assets/wr2_walking_pitch_20261228/backward_walk.png)

* The initial standing hold averaged +8.54°. The first four commands
  took the hips from 655/364 to 603/416, a 12.48° change on each side
  in about 61 ms. The torso crossed vertical at 0.202 s. Peak backward
  pitch rate was 97.4°/s.
* Mean pitch in successive 60-tick windows was −1.73°, −7.07°, −7.55°
  and −10.62°. Pitch reached −15.60° at the last walking observation.
  Integrating the roll-corrected gyro over walking gives −24.68° of
  rotation, close to the −24.14° change in estimated pitch. Both come
  from the same IMU.
* The Pi delivered all 240 walking batches per board. None of the seven
  encoder holds occurred during walking. Maximum leg batch time was 9.50 ms.
  The right knee reported 8.927 V at 1.07 s. Check the supply and connectors
  under load before further motion. The initial backward rotation preceded
  that sample.
* All joints returned within tolerance, yet the last half-second averaged
  −7.93° pitch. The 16.46° shift from the initial hold persisted with the
  same joint targets. Rigid forward kinematics using the IMU and interpolated
  encoder positions suggests approximately 17° of rearward rotation at each
  sole relative to the start. This is consistent with rocking or harness
  loading. It does not establish floor contact. The automatic failure was
  final angular speed RMS of 0.124 rad/s against 0.10. Torque release was
  verified. Changing this threshold would leave the backward motion intact.

## Simulation checks

Open-loop MuJoCo replay used the recorded `target_units` at each leg
board's batch completion time, rounded up to the next 5 ms physics tick.
It started after a five-second hold, using nominal actuator dynamics and
no external support. Across level ground and a 0.8° front-down slope,
with 0/20/40/60 ms additional command delay, simulated walking ended at
+1.8° to +4.4°. The initial hip change explains much of the first pitch
drop. The model does not reproduce the subsequent backward drift.

A second probe ran the unchanged 40M network in closed loop in simulation,
varying the mirrored hip action centers only. It used both tempos and
four pairs of command delay and encoder lag in milliseconds (0/0, 20/20,
40/40, 60/40). At half tempo, mean torso pitch over ticks 20–239 ranged
from +0.82° to +1.27° with the installed centers, and +10.63° to +10.70°
with an 8° forward hip offset. This measures sensitivity. No offset was
applied to the robot or the exported actor.

## Why start with +10°

![Saved standing pose and first moving references with upright and forward torso](../assets/wr2_walking_pitch_20261228/walking_pitch_poses.png)

The old actor centers hip pitch at ±0.12 rad with ±0.25 rad of residual
authority. It can request about 21.1° of hip flexion, well short of the
30.48° standing targets. The new run uses the saved pose for reset,
observation home and action center. The same residual scale now covers
16.08° to 44.88° after quantization. This changes the interpretation of
the actor's inputs and outputs, so start fresh.

At 0.04984 m/s, the table counts individual hip targets in the 1,000-frame
moving lookup outside that new range. The first change is the larger of
the two absolute hip changes from standing at the first moving frame.

| Simulated torso reference | First hip change | Hip targets outside range |
|---|---:|---:|
| 0° | 17.19° | 79.3% |
| +5° | 10.74° | 35.2% |
| +8° | 7.07° | 3.2% |
| +10° | 4.71° | 0% |
| +12° | 2.42° | 0.1% |

At +10° the complete forward hip trajectory also fits with ±0.02 rad
target bias. Across all 225 moving XY and turn commands, 5.40% of hip
samples are outside nominal range at +10°, versus 3.11% at +12°.
Check backward and diagonal tracking explicitly. Other constraints remain,
especially knee and ankle pitch during swing. Reference coverage alone
cannot establish a stable gait.

The nominal standing pitch is +13.7° in grounded inverse kinematics,
+13.5° after settling on a level floor and +8.54° in this physical trial.
See the [standing comparison](wr2_stance_655_364.md) for the slope
convention. A constant IMU correction cannot explain the changing error.

## Training design

[ToddlerBot tracks a reference quaternion](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/locomotion/mjx_env.py)
and [uses a leg pitch alignment reward](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/locomotion/walk_env.py).
WR2 keeps those objectives. The optional forward pitch rotates about
the torso's lateral axis after heading is applied. The [reference generator](../../wr2/reference/paper_walk.py)
recomputes the center-of-mass offset and solves both legs against the
same foot trajectories. The [reward](../../wr2/locomotion/paper_rewards.py)
uses the desired pitch for alignment and torso range. Zero command and
the first frame keep the saved pose. Older recipes default to zero moving
pitch. The [evaluator](../../wr2/locomotion/paper_evaluation.py) records
signed `torso_pitch_rad` by condition and phase.

The recipe retains the 0.8306 normalization scale, 50 Hz control,
0.6 s trained phase period, 0.25 rad residual scale and the existing
randomization, optimizer and checkpoint schedule. Hardware half tempo
uses a 1.2 s phase period and different observation history spacing.
Evaluate both tempos separately before choosing one.

## Preview on the Mac

With the [viewer dependencies](../../README.md#view-the-zmp-reference-walks)
installed, use the same 0.06 ToddlerBot-equivalent forward command as
the hardware trial. Press 2 for a side view and Space to play.

```bash
uv run --no-sync mjpython -m wr2.tools.view_zmp_reference --robot wr2 \
  --config wr2/locomotion/configs/ppo_walking_pitch10.yaml \
  --command 0.06 0 0 --paused
```

## Train on the Linux GPU

From a checkout containing the new recipe and the saved 655/364 pose,
run the following in Bash. The trainer creates a unique run directory
under `results/wr2_walking` after preflight.

```bash
set -e
cfg=wr2/locomotion/configs/ppo_walking_pitch10.yaml
uv sync --locked --python 3.10 --extra training
uv run --no-sync python -c 'import jax; print(jax.devices("gpu"))'
uv run --no-sync python -m wr2.locomotion.train --config "$cfg" \
  --num-timesteps 200000000 --num-evals 16
```

Before PPO, the CPU builds 227 command trajectories of 1,000 frames each
and checks every frame for foot contact geometry and support. Watch
`[Leg IK]` and `[Foot geometry]` for progress and estimated time left
in each stage. GPU utilization can stay low until JAX compilation and
training begin. Ctrl-C here interrupts preflight before any checkpoint
exists. Rerun the same command to start again.

For a separate short check, replace the training arguments after
`--config "$cfg"` with `--smoke --smoke-steps 64`. The validated table
is reused within one Python process. A separate invocation builds it
again. [ToddlerBot](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/reference/walk_zmp_ref.py)
also reuses its walking lookup, with a file cache.

Keep intermediate checkpoints. Use selection seed 12102 and held-out
seed 22102. Compare signed pitch during start, walking and stop alongside
forward progress, alternating support, heading, slip, falls, tracking
error and push recovery. A policy can stand still with good pitch. Check
actual displacement and foot contact before selecting a candidate.

For a supported retest, record a synchronized side view of both soles
and the harness. Verify power delivery and review the first 0.3 seconds,
the pitch trend before harness loading, and the powered return separately.
Stop if WR2 loses balance. Keep the current deployment unchanged until
the candidate has passed simulation and replay checks.
