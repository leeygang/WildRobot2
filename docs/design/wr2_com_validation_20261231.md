# Does mass placement explain the backward lean?

## Decision

The measured robot weighs **2.340 kg**, 368.3 g or 18.7% above the CAD
model's 1.9717 kg. This is a confirmed training mismatch. Moving mass
rearward reduced recovery margin in controlled trials. It did not reproduce
the timing or magnitude of the backward lean by itself. We need a physical
balance measurement before attributing the incident to the center of mass
(CoM).

In `walk_20261231_223954`, the IMU averaged +8.41° in the final second
of standing, crossed vertical at 0.542 s and reached −4.31° at 0.681 s.
Positive pitch is forward. The right leg had intermittent missed replies
early on. Its last valid reply came at 1.002 s. The analysis ends at 1.000 s.
The trace has no foot forces or harness tension to identify the instant of
a fall or the contribution of external support.

## Reproduce on the Mac

From the repository root, with the original walk recording available, run

```bash
uv run --extra sim --extra runtime python -m wr2.tools.validate_walk_com \
  results/runtime/rust_walk/walk_20261231_223954 \
  --mass-kg 2.340 --push-test \
  --out results/validation/wr2_com_223954
```

This uses native MuJoCo, the saved stance and the original v0.43.0 +186.68M
ONNX actor. It never opens hardware. The [analysis](../../wr2/tools/validate_walk_com.py)
uses the same [nominal actuator model](../../wr2/tools/compare_walk_transition.py)
as the transition study. The nominal pitch differs from the archived nominal
MJX trace by 0.17° RMS over the first second at control boundaries. No hardware
or training configuration was changed.

## Can mass alone produce the measured motion?

The 37 layouts include the original model, a proportional mass and inertia
increase on every link, 33 point payloads and two fixed-inertia controls.
All modified layouts total 2.340 kg. The point payload is the full mass
difference placed at one torso location, an intentionally concentrated
sensitivity test. The [Onshape export](../../wr2/descriptions/wr2/onshape_export)
already assigns 60 g to the Pi assembly and 10 g to each of three bus boards.
Their separate masses should not be added again.

The reference frame is the torso body origin with positive X forward. The
torso meshes span approximately −59 to +30 mm along X. Payload tests use
X from +30 to −180 mm and Z of 0, 45 or 100 mm. Positions far behind the
shell are stress cases. For each payload the tool updates mass, inertial
center and inertia tensor by the parallel-axis theorem, then regenerates
MuJoCo constants. The two controls translate only the combined torso
inertial center at the same total mass and central inertia as the X = 0,
Z = 45 mm payload case.

Each layout ran on level ground and a 0.8° front-down slope with these inputs.

- **Closed loop.** The actor chooses targets at 50 Hz with one control tick
  of encoder lag and one tick of command delay. The IMU is ideal. None of the
  74 runs crossed vertical.
- **Recorded commands.** The model receives logged encoder targets at each
  joint's host write completion, rounded up to a 5 ms simulation boundary,
  with 0, 20, 40 or 60 ms of additional delay. A host write does not prove
  that the servo received the target. Of 296 cases, only eight crossed
  vertical, all with the entire difference 180 mm behind the torso origin.
  The earliest crossing was 0.830 s and the lowest pitch was −0.83°.

No case received an external push in this test. The following examples are
level-ground closed-loop results. The two rear cases hold central inertia
fixed while shifting the torso CoM. The first-second minimum includes the
initial transition.

| Model | Standing pitch | Pitch at 0.68 s | Minimum pitch |
|---|---:|---:|---:|
| Hardware | +8.41° | −4.31° | −4.31° |
| CAD | +13.51° | +7.88° | +7.47° |
| 2.340 kg distributed proportionally | +13.46° | +7.62° | +7.36° |
| 2.340 kg, CoM 7.4 mm behind foot center | +13.63° | +8.17° | +7.88° |
| 2.340 kg, CoM 16.0 mm behind foot center | +12.97° | +6.44° | +6.21° |
| 2.340 kg, CoM 18.3 mm behind foot center | +12.78° | +5.71° | +5.58° |

The measured lean changed by 12.72° from standing. Even the last row
changed by only about 7.1° at 0.68 s. A constant pitch correction would
leave a substantial motion error. The simulated joint curves use each
distinct encoder's own timestamp. The analysis does not assume that
nominal delays, actuator dynamics, sole contact, alignment or support
match reality.

## Does CoM alter recovery?

The separate sensitivity test applies a rearward horizontal force through
the torso CoM for 80 ms at one of 30 onset times, 0.30–0.88 s, covering
one 0.60 s gait cycle. A completion lasts 4.8 s without crossing 0.50 rad
of combined tilt or dropping below 0.1731 m torso height. The CoM position
below is the settled whole-body projection behind the mean of the two
foot-center sites. All three use equal mass and central inertia.

| CoM behind foot center | No push | 5 N | 6.5 N |
|---|---:|---:|---:|
| 7.4 mm | 1/1 | 30/30 | 30/30 |
| 16.0 mm | 1/1 | 30/30 | 16/30 |
| 18.3 mm | 1/1 | 27/30 | 3/30 |

With physically recomputed payload inertia, the 6.5 N results were 30, 11
and 2 completions, respectively. These are matched timing sweeps, not
hardware probabilities. No push of this magnitude is inferred from the
hardware data.

## What to measure and train next

1. **Measure the assembled robot.** On a level platform with front and rear
   supports a known distance L apart, subtract the empty platform readings.
   Under static conditions, X from the rear support equals L times the front
   reading divided by the sum of both readings. Subtract the measured foot
   midpoint coordinate to match the sign used in `mass_sweep.csv`. Repeat
   with the same stance, no cable pull, and fall protection carrying no
   weight. Require stable support and consistent total mass. With L = 200 mm,
   11.7 g of load transfer corresponds to 1 mm for WR2. This measures one
   projection in one pose. It does not determine CoM height or individual
   link inertias. Also check torso pitch against a digital level and both
   soles for flat contact. Do not infer a COM shift from pitch alone.
2. **Correct the nominal dynamics.** Reconcile measured component weights,
   mounts and wiring with the CAD. Preserve the measured whole-body mass
   and first moment, update the inertia tensors, regenerate the grounded
   stance and ZMP reference, and redo mass-normalized foot contact
   calibration. Using the [existing scaling](wr2_imu_cad_retraining_20261220.md),
   the initial reference threshold would be about 0.697 N instead of
   0.587 N. Recompute length and timing ratios from measured geometry before
   changing any policy convention.
3. **Treat mass and placement separately.** WR2's [current randomizer](../../wr2/locomotion/domain_randomization.py)
   scales each body independently from 0.8 to 1.2. In 100,000 independent
   draws from that law (seed 3), the central 90% of total masses were
   1.864–2.080 kg and the central 90% of fixed-pose fore-aft CoM changes were
   −0.81 to +0.81 mm. None reached 2.340 kg. These are distribution samples,
   not the training run's recorded draws. Add persistent, physically
   consistent assembly and placement variation centered on measured values,
   with correlated mass, CoM and inertia in MJX and Brax. Avoid broadening
   independent link scales to compensate for an incorrect nominal mass.
4. **Run matched PPO continuations after validation.** Start from +186.68M,
   keep the observation and action contract fixed and compare corrected
   nominal dynamics alone, placement variation alone, recovery pushes
   alone, and both together. Budget 200M steps per arm and retain
   intermediate checkpoints. Use modest randomized horizontal impulses
   across gait phases, especially the first second. Keep the 6.5 N sweep
   held out. Stagger the two legs' encoder ages based on measurements.
   The previous 50–80 ms tracking shifts include actuator dynamics and
   should not all be added as pure communication delay.
5. **Select on recovery as well as walking.** Use unseen mass placements,
   timing, slope and perturbation magnitudes. Require better rearward
   recovery, sustained forward progress and stable first steps without
   regressing speed, turns, stopping, restarts or foot clearance. Compare
   against both the retained actor and the better push-recovery checkpoints
   from the [prior review](../../results/validation/wr2_pitch10_phase_200m_review/review.md).

[ToddlerBot](https://arxiv.org/abs/2502.00893) is the reference. Its local
[`train_mjx.py`](../../../toddlerbot/toddlerbot/locomotion/train_mjx.py#L530-L556)
varies body mass and inertia and refreshes MuJoCo constants. Its current
[`mjx_env.py`](../../../toddlerbot/toddlerbot/locomotion/mjx_env.py#L1592-L1635)
applies finite forces. Local [WildRobot](../../../wildrobot/training/envs/wildrobot_env.py#L1936-L1980)
scales link masses. WR2's [walking environment](../../wr2/locomotion/walking_env.py#L1363-L1378)
uses velocity increments, and the exported training config set both push
amplitudes to zero. The new placement test is motivated by WR2's measured
mass mismatch. A force pulse and a velocity increment have different effects.

[Results chart](../../results/validation/wr2_com_223954/com_validation.png)
· [One-second cases](../../results/validation/wr2_com_223954/mass_sweep.csv)
· [Push trials](../../results/validation/wr2_com_223954/push_sensitivity.csv)
