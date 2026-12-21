# WR2 walking after the ICM-45686 CAD update

**Keep the restored November policy for general walking.** Use
`results/wr2_walking/wr2_cad20261220_from40m_seed3/initial_params` with
this run's metadata. It matches the November +40M weights exactly and has
the current MJX description and mounting contract. Keep December +26.7M for
forward-only comparison. Neither the selected nor the final checkpoint
earns a general upgrade.

## Which checkpoint won?

There are two different +40M checkpoints. Step zero restores
`wr2_cad20261127_contact3_continue_seed3/checkpoints/000040003584`.
The new `best_params` points to another 40,003,584 transitions after that
restore. The [trainer](../../wr2/locomotion/train.py) saves step zero
separately and ranks only later checkpoints. Its `beats_initial_tracking`
flag is false. Lower XY velocity error is better.

| December step | Desired-frame XY error, TB m/s | Mean absolute heading | Foot self-contact | Push falls / 1,920 |
|---|---:|---:|---:|---:|
| Restored | **0.04078** | **3.47°** | 2.92% | 1,094 |
| +26,669,056 | 0.04350 | 6.74° | **0.70%** | **1,088** |
| +40,003,584 selected | 0.04115 | 4.83° | 1.91% | 1,172 |
| +200,017,920 final | 0.04350 | 5.77° | 2.05% | 1,282 |

![Tracking, heading, foot contact and stress falls across every retained checkpoint](../assets/wr2_imu_continuation_20261221/progress.png)

On selection seed 12102, all 15 new checkpoints had higher XY error and
heading error than the restored policy. The final XY error was 6.66% worse.
The no-push suite recorded two falls at +186.7M and zero at all other
checkpoints. The [evaluator](../../wr2/locomotion/paper_evaluation.py)
averages instantaneous XY error per episode over ten fixed walking commands.
The fall gate includes standing and four transition conditions. All 15
conditions command zero yaw. The fastest fixed forward command is 0.10 TB m/s.

## Independent confirmation

Seed 22102 used 128 randomized episodes per condition on the updated
description. Each policy had 1,920 attempts in each of the two suites.
The last column gives a paired 95% bootstrap interval for selected minus
restored. Each of 10,000 resamples keeps conditions sharing a model/reset
draw together. These intervals measure evaluation variation for one training
seed. Percentage-point changes are marked pp.

| Metric | Restored | Selected +40M | Change interval |
|---|---:|---:|---:|
| Desired-frame XY error, physical m/s | 0.033919 | 0.033957 | −0.000301 to +0.000390 |
| Mean absolute heading | 3.89° | 5.04° | +0.88° to +1.41° |
| Foot self-contact, fraction of ticks | 3.47% | 2.48% | −1.17 to −0.81 pp |
| Per-foot reference contact agreement | 53.98% | 54.37% | +0.34 to +0.45 pp |
| Simulated actuator RMS torque | 0.540 N m | 0.567 N m | +0.026 to +0.029 N m |
| Motor targets limited by slew rate | 1.20% | 1.80% | +0.58 to +0.63 pp |
| No-push falls | 0 | 0 | No observed falls |
| Push falls | 1,184 (61.67%) | 1,259 (65.57%) | +1.46 to +6.41 pp |

**The selected policy reduces foot contact with the opposite foot at a
measurable cost in steering, actuator effort and recovery.** XY error changed
by only +0.11% and its interval includes zero. Heading worsened in nine of
ten fixed walking conditions. Standing heading error rose from 1.34° to
4.22°, and mean horizontal speed while commanded to stand rose from 5.26
to 7.47 mm/s. Mean heading error across the transition episodes increased
from 3.28° to 5.02°.

The push benchmark applies velocity changes bounded per axis by 0.415 m/s
and 1.204 rad/s every 83 ticks. Training used zero physical pushes. These
stress falls measure simulator recovery under that specific disturbance.
No hardware readiness or mounted IMU accuracy follows from the no-push rates.

## Independent forward replay

I replayed the restored, lowest-self-contact, selected and final policies
on the same current MJX description and v0.40.0 config with new seed 32102.
All 768 randomized CPU episodes finished without falls or nonfinite values.
Each cell uses 64 episodes at a fixed command, deterministic actions, enabled
observation and actuator noise, randomized dynamics and no pushes. Each
episode ran 831 ticks. The first 63 ticks cover the 1.5 TB-second warmup.
The replay used the three corresponding reference lookup rows.

| Target, physical m/s | Policy | Forward speed, m/s | XY error, TB m/s | Heading | Placement gap, physical cm |
|---|---|---:|---:|---:|---:|
| 0.0831 | Restored | 0.0795 | 0.03824 | 3.85° | 1.45 |
| | +26.7M | 0.0839 | 0.03931 | 4.22° | 1.42 |
| | +40M | 0.0826 | 0.03797 | 4.77° | 1.27 |
| | Final | 0.0753 | 0.04314 | 4.22° | 2.83 |
| 0.1246 | Restored | 0.1218 | 0.04037 | 4.58° | 1.65 |
| | +26.7M | 0.1249 | 0.04207 | 3.97° | 1.58 |
| | +40M | 0.1213 | 0.04239 | 5.17° | 1.48 |
| | Final | 0.1106 | 0.05072 | 5.82° | 3.41 |
| 0.1661 | Restored | 0.1545 | 0.04473 | 5.11° | 1.91 |
| | +26.7M | **0.1562** | 0.04670 | **3.88°** | **1.64** |
| | +40M | 0.1504 | 0.04883 | 5.65° | 1.76 |
| | Final | 0.1356 | 0.06513 | 8.09° | 4.04 |

Progress uses integrated displacement projected onto the initial heading.
XY error measures instantaneous velocity against the command in those axes.
At the fastest command +26.7M improves mean progress by 1.1% and heading by
1.24° (paired interval for the heading change −1.83° to −0.66°). Its forward
velocity fluctuates more within episodes, with mean temporal standard
deviation 0.0352 → 0.0373 TB m/s. Its instantaneous XY error is 4.4% higher.
Selection-seed heading errors of 10.3° backward and 9.4° rightward also
limit its use. Only the restored and selected policies have the full
held-out 15-condition confirmation.

### Why the final gait looks different

At 0.1661 physical m/s the final policy reduces the root's 5th-to-95th
percentile vertical range from 5.22 to 4.02 mm, while losing 12.2% of
forward speed. Its left/right same-foot strides shrink from 6.04/6.04 to
5.00/5.03 physical cm. Same-foot frequency rises from 2.15 to 2.27 TB Hz.
The placement imbalance more than doubles. Stride and frequency use the
median between consecutive landings of the same foot within each episode.
A landing requires ten consecutive supported samples. Placement gap is the
absolute difference in the two feet's median forward leads at landing.

The final right hip pitch action is at or above +0.99 on **36.7%** of
post-warmup samples at this speed, versus 0% restored and 0.016% selected.
The final left knee reaches either action boundary on 12.3% of samples.
These are normalized actor outputs before delay, joint clipping and slew
limits. The final actor already requests a faster rhythm. Reconstructed
delivered targets agree with the simulator within 1e−6 rad. This warrants
checking action use in the next run before changing any physical limits.

## ToddlerBot comparison and next experiment

The [ToddlerBot paper](https://arxiv.org/abs/2502.00893) and local Paper
run `toddlerbot_walk_ppo_20261015_194347` provide the reference. I checked
its saved `locomotion/mjx_env.py`, `evaluate_xy.py`, `paper.gin` and
`env_config.json` against WR2's [walking environment](../../wr2/locomotion/walking_env.py),
[reward implementation](../../wr2/locomotion/paper_rewards.py) and
[training config](../../wr2/locomotion/configs/ppo_walking_cad20261220.yaml).

- The native TB 200M body-frame XY error recomputed from the ten fixed
  commands was 0.03702 m/s. Using the corresponding body-frame metric on
  selection seed 12102 gives WR2 0.04078 restored and 0.04115 selected in
  TB units. Different dynamics, reset distributions and push implementations
  limit that comparison. The saved TB code changes Brax `qd` during pushes.
  WR2 changes both `qd` and MuJoCo `qvel`.
- Both policies see phase and torso gyro/Euler signals and issue 12 leg
  residuals with a 0.25 rad scale and one tick of delay. The inherited WR2
  speed/time scale is 0.830603, with length scale 0.689902. The 0.60 s WR2
  clock gives 1.384 TB Hz versus 1.389 Hz for TB's 0.72 s gait.
  At 0.10 TB m/s, the saved nominal TB 200M hip requests and execution
  peak at 1.405 Hz. The randomized WR2 median peaks are 2.16 TB Hz restored
  and 2.27 final. These use the same windowed spectrum after warmup.
  The difference is already present in the commands sent to the joints.
- WR2 uses goal-frame XY tracking, heading feedback and qualified landing
  credit. XY, leg and contact weights are 15/15/3 compared with TB's 5/5/1.
  The collision weight is 1 versus 0.1. This continuation cannot isolate
  which of these differences or the inherited policy explains the cadence.

**Next experiment for gait improvement** — Train a fresh
200M run on the identical December description and config with seed 3,
omit `--restore-checkpoint` and use `--run-id wr2_cad20261220_fresh_seed3`.
Retain all intermediate policies. Compare with the restored baseline and
this continuation on common draws, then confirm on new draws including
forward 0.15/0.20 TB m/s, turning, standing and pushes. Favor preserved
progress and tracking with longer, more balanced strides and lower heading
error. This tests inheritance before changing rewards, limits or PPO.

## Verification and interpretation

- Run `wr2_cad20261220_from40m_seed3`, source `dd6279f` clean, RTX 5070,
  200,017,920 additional transitions, 183,840 Adam updates. The restored
  weights had 306,735,104 prior transitions across descriptions. The new
  run reset Adam and counters. All 227 reference geometry checks passed.
- The MJX SHA-256 matches the imported description. The recorded training
  YAML matches the effective and checked-in configs. The parent parameters,
  selected and final checkpoint aliases and confirmation hashes match.
  All 15 checkpoints, 16 training records and 99 rollout records were finite.
  I reconstructed all 36 evaluation reports from per-episode values, including
  native Float32 group reductions, with zero summary discrepancy.
- The same November weights scored 0.04071 TB m/s before the change and
  0.04078 at December step zero on seed 12102. The controlled comparison
  above keeps the new description fixed. The MJX actor observes simulated
  torso motion, so this experiment cannot measure physical fusion error.
- Native forward evaluation return fell from 598.52 to 577.06. Weighted
  air-time credit dropped 20.01 points and XY reward dropped 7.90 while
  contact agreement reward gained 2.39. Component sums reproduce each
  return within 0.0005. This telemetry uses a separate forward evaluation.
  The PPO epoch KL mean spiked to 1.050 at +93.3M versus a median of 0.0242.
  Shorter rollout logging windows did not capture it. Tracking had already
  deteriorated by +53.3M, so this spike cannot explain the earlier decline.
- Local analysis scripts, audit, checkpoint CSV and 12 replay archives are
  under the run's `review_20261221/` directory. See the
  [CAD import and retraining guide](wr2_imu_cad_retraining_20261220.md).
