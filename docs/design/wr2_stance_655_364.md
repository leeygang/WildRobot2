# WR2 standing poses and the first walking step

The [Mac comparison](runtime.md#compare-standing-poses-in-mujoco) uses
the 40M policy bundle, the previous forward stance and the saved targets
from session `20261227_204245_324134`. The following values are from
nominal MuJoCo dynamics on level ground with no harness.

| Pose | Hip targets L/R | Torso pitch | COM from midfoot | Rear margin | Front margin |
|---|---|---:|---:|---:|---:|
| Policy home | 598 / 421 | −0.86° | −20.0 mm | 40.2 mm | 80.1 mm |
| Before tuning | 620 / 399 | +4.68° | −16.1 mm | 44.0 mm | 76.3 mm |
| Saved | 655 / 364 | +13.50° | −10.1 mm | 50.1 mm | 70.2 mm |

The whole-body center of mass moved forward 9.9 mm from policy home
and 6.0 mm from the previous adjustment. Both feet stayed loaded, with
about 9.6 N on the left and 9.8 N on the right. The saved pose trades
some front margin for more rear margin. The robot's IMU measures only
torso orientation. It cannot determine foot load or whole-body balance.

## Hardware agreement

In the powered setup trace the last 50 readings before the first adjustment
averaged −1.18° at 620 / 399. The last 50 before saving averaged +8.22°
at 655 / 364. The digital level read +8.1° at the saved pose. These
readings use gravity as the reference. The operator reported that the
floor behind WR2 was 0.8° higher than the floor in front. With WR2's
front-down-positive convention that gives +0.8° floor pitch and
+8.1° − 0.8° = +7.3° torso pitch relative to the floor.

For a slope-matched check, rotate the MuJoCo floor and the grounded
initial pose together about world +Y, leave gravity vertical and run
the same five-second hold. The table compares final-second simulated
pitch against the recorded hardware readings for each floor assumption.

| Floor assumption | Simulated pitch | Sim minus IMU | Sim minus digital level |
|---|---:|---:|---:|
| Back higher by 0.8° (reported) | +14.41° | +6.19° | +6.31° |
| Level | +13.50° | +5.28° | +5.40° |
| Front higher by 0.8° | +12.59° | +4.37° | +4.49° |

Both the native position actuators and the nominal training controller
gave the same settled pitch to 0.01°. Replaying the final encoder readings through
forward kinematics with each sole assumed flat predicts +12.99° on the
left and +12.50° on the right. The discrepancy warrants checking the
mechanical zero references, actual foot contact plane, loaded linkage
deflection and the torso reference surface before changing the model.
Keep the IMU calibration unchanged. For the next supported walking trial,
use 655 / 364 on a level surface and record the starting pitch, first-step
response, foot slip, harness loading and return to stance before selecting
a training change.

## Existing actor

The saved pose changes the startup and return targets. The installed actor
keeps its trained input origin and action center. The hip targets changed
from ±16.8° to ±30.48°. The actor uses a mirrored center of ±0.12 rad
and a 0.25 rad residual scale. Holding the new position would require a
normalized action magnitude of 1.648, outside the tanh range.

Using the last recorded joint positions, velocities, gyro, roll and pitch,
with yaw zeroed for this diagnostic, the default half-tempo actor asked
for −16.82° and +15.21°. The first rate-limited command would be 642 / 377.
At 0.08306 m/s normal tempo it would be 628 / 391. No commands were sent.

In a deterministic MJX check the 40M actor completed 50 policy ticks,
25 return ticks and 50 hold ticks from the saved stance. At the default
0.04984 m/s half tempo, simulated torso pitch dropped to +1.45° after
one second and averaged +13.37° during the final half-second with no
additional delay. Both feet had contact during that final window. This
short test does not establish sustained walking, slip resistance or a
safe real-world transition.

## Next training experiment

Keep the saved pose for reset and the stationary reference. Audit the hip
action center separately. The current model-home flag reads the shared
standing pose, so the default 0.25 rad residual window moves with it.
The current walking IK reference still uses an upright moving torso.

The following diagnostic uses both hips in a common forward-positive
convention, the bundle's 0.24° quantization and the 225 nonzero command
rows of the Paper lookup. Each row contains 1,000 frames. The figures
are fractions of individual hip target samples outside the quantized
range. They describe command coverage, not expected tracking error.

| Hip center | Hip scale | Moving samples outside | Support-phase samples outside |
|---|---:|---:|---:|
| Existing 40M, 0.12 rad | 0.25 rad | 12.50% | 0.41% |
| Saved stance, 0.532 rad | 0.25 rad | 76.93% | 96.94% |
| Candidate, 0.12 rad | 0.50 rad | 0% | 0% |

1. Identify the standing pitch discrepancy using several supported poses
   and validate the model against the measured pitch change and foot loads.
2. Test a hip-only center and scale in simulation. The third row covers the
   observed reference range even with the configured ±0.02 rad bias. A larger
   scale also increases sensitivity. Keep all joint, speed and torque limits,
   compare saturation and first-step jerk, and initialize the delayed action
   to hold the saved pose. Keep the remaining ten leg scales unchanged.
3. Train and evaluate stand → walk → stop transitions. Compare a fresh
   200M-step run with a warm start only after accounting for changed
   observations and action scaling. Retain intermediate checkpoints.
   Export the same per-joint mapping with the new actor and test replay
   parity before hardware use. This is a proposed experiment. The 40M
   ONNX file and training configuration have not been changed.

[ToddlerBot](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/locomotion/mjx_env.py)
uses a first-frame reference plus scaled residual actions. WR2's observed
coverage loss motivates investigating the hip scale separately. See the
[prior WR2 action-center review](wr2_hip_action_gpu_review_20261028.md)
and the [WR2 reference implementation](../../wr2/reference/paper_walk.py).
