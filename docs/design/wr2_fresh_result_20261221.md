# WR2 fresh 200M walking review

**Keep the restored November weights as the general walking baseline on the
December assembly.** Fresh training solved the short, fast stride problem in
this seed. Its best tracking checkpoint at 93.34M also steps in place when
asked to stand. Keep it for gait research and keep the final checkpoint for
studying the late improvement in standing. Neither is ready to replace the
baseline for a supported hardware trial.

All paths below are relative to `results/wr2_walking/`.

| Policy | Artifact | What it represents |
|---|---|---|
| Restored | `wr2_cad20261220_from40m_seed3/initial_params` | November +40M weights evaluated with December dynamics |
| Continued | `wr2_cad20261220_from40m_seed3/best_params` | Another 40,003,584 transitions after restore |
| Fresh selected | `wr2_cad20261220_fresh_seed3/best_params` | Fresh step 93,341,696 |
| Fresh final | `wr2_cad20261220_fresh_seed3/params` | Fresh step 200,017,920 |

The **fresh** run's `initial_params` is the random initialization. The
[previous continuation review](wr2_imu_continuation_result_20261221.md)
identifies the restored baseline and verifies its parent.

## What the selector picked

![Matched fresh and continued training curves for tracking, gait agreement and standing](../assets/wr2_fresh_20261221/learning.png)

The [selection metric](../../wr2/locomotion/paper_evaluation.py) measures
instantaneous horizontal velocity error in the requested heading frame,
averaged per episode over ten fixed nonzero walking commands. The fall and
finite-value checks cover all 15 conditions. Standing, stop quality, turning
and push recovery do not enter the ranked error. Training progress reward
is logged separately. The selection seed was 12102.

| Policy | XY error, TB m/s ↓ | Heading error ↓ | Walking contact agreement | Standing double support | No-push falls | Push falls |
|---|---:|---:|---:|---:|---:|---:|
| Restored | 0.04078 | 3.47° | 54.1% | 97.2% | 0 | 1,094 |
| Continued | 0.04115 | 4.83° | 54.4% | 98.1% | 0 | 1,172 |
| Fresh 93.34M | 0.04505 | 3.91° | 84.8% | 3.2% | 0 | 1,322 |
| Fresh 133.35M | 0.04700 | 3.96° | 84.4% | 6.0% | 0 | 1,107 |
| Fresh 200.02M | 0.04571 | 7.12° | 83.7% | 71.4% | 2 | 1,151 |

Each fall count covers 1,920 attempts. The fresh run improved from 0.07207
at initialization, but none of its 15 trained checkpoints beat the restored
policy on XY error. Fresh 133M had the fewest push falls among fresh checkpoints.
The final checkpoint fell in backward walking and a backward transition.
Standing double support rose from 12.3% at 173M to 26.7% at 187M and 71.4%
at 200M. Its mean during zero-command parts of the four transition tests
was only 51.9%. Nineteen of 128 final standing trials had both feet loaded
less than half the time.

## Independent confirmation

Seed 22102 used 128 common randomized draws per condition. Each policy
completed the full evaluation protocol, with early termination on falls.
The held-out fresh candidate was 93.34M. The final and 133M policies only
have the selection suite and the additional replays below.

| Held-out measure | Restored | Continued | Fresh 93M |
|---|---:|---:|---:|
| Walking XY error, TB m/s | 0.04084 | 0.04088 | 0.04506 |
| Walking XY error, physical m/s | 0.03392 | 0.03396 | 0.03743 |
| Absolute heading error | 3.89° | 5.04° | 4.22° |
| Per-foot contact agreement | 53.98% | 54.37% | 84.84% |
| Both feet loaded while walking | 12.73% | 13.79% | 4.46% |
| Foot-to-foot contact | 3.47% | 2.48% | 3.55% |
| Simulated actuator RMS torque | 0.540 N m | 0.567 N m | 0.435 N m |
| Targets limited by slew rate | 1.20% | 1.80% | 0.06% |
| Targets clipped at joint limits | 0.30% | 0.44% | 1.48% |
| Standing horizontal speed | 5.26 mm/s | 7.46 mm/s | 24.02 mm/s |
| Both feet loaded while standing | 97.18% | 98.12% | 3.21% |
| Both feet loaded during transition stand periods | 78.27% | 81.81% | 4.16% |
| Falls without pushes | 0/1,920 | 0/1,920 | 1/1,920 |
| Falls with pushes | 1,184/1,920 | 1,259/1,920 | 1,317/1,920 |

The fresh policy had **10.35% greater XY error** than the restored one,
with a paired 95% interval for the increase of 0.00289–0.00416 physical m/s.
All ten fixed commands had higher error. It achieved only 0.0226 and
0.0268 TB m/s in the requested directions for 0.05 right and left commands,
versus 0.0313 and 0.0390 restored. Its one no-push fall was during 0.10 TB
m/s backward walking at tick 382. Push falls rose 6.93 percentage points
(interval +1.20 to +12.92). The push test applies velocity changes every
83 ticks with per-axis bounds of 0.415 m/s and 1.204 rad/s. Training used
zero physical pushes.

The benefits are substantial too. Contact agreement gained 30.86 percentage
points (interval +30.74 to +30.97) and simulated RMS torque fell 19.34%
(change −0.106 to −0.103 N m). Contact agreement counts each foot separately.
The reference requires double support on 33.7% of walking ticks, and fresh
93M achieved it on only 11.9% of those requested ticks. The total agreement
score mainly reflects correct alternation during single support.

Intervals use 10,000 paired bootstrap resamples of the 128 model/reset draws,
keeping each draw's conditions together. They measure evaluation uncertainty
for these policies. Both experiments used one training seed and different
lifetime training budgets.

## Matched gait and standing replay

![Left and right ground forces for the same randomized draw at stand and fast walking](../assets/wr2_fresh_20261221/support.png)

I ran 64 matched randomized MJX episodes per policy and command on seed
32102 with observation noise, no pushes and deterministic inference. The
four commands were stand and 0.10, 0.15 and 0.20 TB m/s forward. Each episode
lasted up to 831 ticks. Statistics exclude the first 63 ticks, corresponding
to the 1.5 TB-second warmup. Forward progress projects root displacement
onto the initial heading. The 0.15 command uses the nearest 0.14 lookup row
for the reference while the actor receives 0.15. Speed and time scale by
0.830603 and length by its square.

| Policy | Speed at 0.0831 m/s | Speed at 0.1246 m/s | Speed at 0.1661 m/s | Fast heading error | Fast stride L/R | Fast cadence, TB Hz |
|---|---:|---:|---:|---:|---:|---:|
| Restored | 0.0795 | 0.1218 | 0.1545 | 5.11° | 6.04/6.04 cm | 2.15 |
| Fresh 93M | 0.0801 | 0.1212 | 0.1503 | 9.24° | 9.03/9.01 cm | 1.38 |
| Fresh 133M | 0.0740 | 0.1070 | 0.1314 | 7.17° | 7.87/7.91 cm | 1.38 |
| Fresh 200M | 0.0757 | 0.1092 | 0.1332 | 9.95° | 8.01/7.97 cm | 1.38 |

All three tested fresh policies followed the intended cadence across all
three speeds. Stride is the distance between consecutive qualified landings
of the same foot. Cadence uses the same-foot interval. I required ten
consecutive load samples and averaged episode medians. At the fastest command
fresh 93M gained **49.3% in stride length** and lost 2.7% in progress. Its
heading error increased 4.13° (paired interval +2.57° to +5.70°). One of
its 64 fast trials fell at tick 426. Finite samples through that fall are
included. No other falls or nonfinite results occurred in these 1,024 trials.

**The zero-command stepping is real in simulation.** Fresh 93M alternated
through a median 25 qualified landings per foot over the 15.36 s measured
window, versus zero restored. Its foot collision centers moved vertically
by 8.1/8.8 mm between their 5th and 95th percentiles, versus 0.27/0.36 mm
restored. Lowering the support threshold from 0.587 N to 0.01 N in the
recorded forces changed double support only from 2.37% to 3.11%.
The simulator was given zero commands and requested both feet down throughout.
The saved standing reports show zero air-time reward credit.

## Turning

The [command sampler](../../wr2/locomotion/walking_env.py) gives turns 30%
probability, but the saved evaluation suite uses zero yaw throughout. I ran
512 additional randomized, no-push trials on seed 32102, with 64 per policy
and direction. Targets were ±0.30 TB rad/s (±0.361 physical rad/s) with
zero translation. I unwrapped root yaw relative to each starting orientation
and compared it to the integrated command over all 831 ticks. Every episode
completed. This tests one rate in each direction.

| Policy | Achieved negative / positive rate, TB rad/s | Mean absolute final angle error, negative / positive |
|---|---:|---:|
| Restored | −0.305 / +0.287 | 8.1° / 14.5° |
| Fresh 93M | −0.289 / +0.272 | 12.2° / 31.9° |
| Fresh 133M | −0.281 / +0.292 | 21.3° / 9.5° |
| Fresh 200M | −0.302 / +0.283 | 10.3° / 19.9° |

## What the ToddlerBot comparison explains

I checked the [ToddlerBot paper](https://arxiv.org/abs/2502.00893), local
Paper revision `a4f693d7` and the saved code and data for
`toddlerbot_walk_ppo_20261015_194347`. The reference cycle is 0.72 s
for ToddlerBot and 0.60 s for WR2 after size scaling and tick rounding.
These correspond to 1.389 and 1.384 TB cycles/s. At 0.10 TB m/s, the
recorded nominal ToddlerBot 200M hip requests peak at 1.405 Hz. Fresh WR2
93M peaks at 1.406 TB Hz versus 2.163 restored (median across randomized
episodes, same tapered frequency analysis). This supports initialization
as a factor in the previous fast gait. The same robot and recipe learned
the reference rhythm from random weights.

The native ToddlerBot 200M ten-command body-frame error was 0.03702 m/s.
On the same selection seed WR2 scored 0.04078 restored and 0.04494 fresh
93M in TB units using the body-frame metric. Different dynamics, noise and
push implementations limit direct rankings across robots.

Both implementations keep the phase clock running at zero command. WR2's
[reference](../../wr2/reference/paper_walk.py) requests stationary legs and
both feet supported. Its [reward](../../wr2/locomotion/paper_rewards.py)
penalizes leg displacement from home and disables air-time credit at zero,
as in ToddlerBot's `walk_env.py`. A saved nominal ToddlerBot 200M standing
trace also alternates loads at zero, with 13.3% double support after warmup.
This is one trace, not a hardware measurement. ToddlerBot's `policies/walk.py`
and `teleop_joystick.py` use command history and phase to allow a transition
out of walking. WR2's [active loop](../../wr2/policies/run_policy.py) keeps
calling the walking actor at zero. **A zero command alone does not ensure a
stationary robot.**

The fresh 93M forward evaluation return rose to 634.20 versus 598.52
restored. The weighted contact term increased by 32.02 points and air-time
credit by 15.48 while XY reward fell 6.30. That explains the higher score
despite worse tracking. It does not establish a single cause of stepping
at zero. The final fresh return reached 643.53.

## Recommendation

1. Keep the restored December-run artifact as the baseline. For any hardware
   candidate, check commanded standing and stopping explicitly in simulation
   before a supported trial. Review sustained support, drift, turn accuracy
   and falls alongside tracking. Preserve separate IMU and timing qualification.
2. If pursuing the longer gait, continue **fresh step 200,017,920** for
   another **100M** with the same configuration, retaining intermediate
   checkpoints. Standing improved late while walking cadence stayed close
   to the reference. This reaches the 300M exposure of ToddlerBot's
   `paper.gin`. WR2 restarts Adam, so this is a parameter continuation.
   Compare against restored, fresh 93M and fresh 200M on identical draws
   and confirm the winner independently. A higher forward return alone
   would not justify switching.
3. If standing still fails, evaluate a separate walking-to-standing handoff
   in simulation, following ToddlerBot's policy switching design. Check both
   directions of the transition. Avoid changing reward weights or joint
   limits on the strength of this single seed.

## GPU continuation to 300M total

Run from the GPU checkout that completed the fresh run. The final checkpoint
is the parent because standing improved late in training. The earlier 93M
selection remains available for gait comparison.

```bash
uv run --locked --python 3.10 --extra training python -m wr2.locomotion.train \
  --config wr2/locomotion/configs/ppo_walking_cad20261220.yaml \
  --restore-checkpoint results/wr2_walking/wr2_cad20261220_fresh_seed3/checkpoints/000200017920 \
  --num-timesteps 100000000 --num-evals 16 \
  --run-id wr2_cad20261220_fresh300m_seed3
```

The explicit checkpoint and run ID determine the parent and destination,
even though the shared YAML title mentions +40M. The effective configuration
matches the fresh run except for `ppo.num_timesteps`. Brax starts a new
step counter and Adam state. The 16 evaluations include the restored
baseline and 15 trained checkpoints spaced 6,667,264 transitions apart.
Expect 100,008,960 new transitions and **300,026,880 cumulative** after
batch rounding. The new run's `initial_params` should match fresh 200M.
Review standing and stop behavior at every evaluation alongside the automatic
XY selection, then check cadence and turning on the shortlisted checkpoints.

Local preflight passed all 227 reference checks and 20 MJX steps with
the restored actor. A separate 68-transition CPU test on the standing
reference verified exact restoration, a finite PPO update that changed
the actor and exact checkpoint reload. Logs are in the fresh run's
`prepare_300m/` directory.

## Audit

Run `wr2_cad20261220_fresh_seed3`, clean revision `5605e01`, RTX 5070,
200,017,920 transitions and 183,840 optimizer updates. The config's title
still describes continuation. The recorded restore argument is null and
Brax seed-3 actor and critic reconstruction matches the saved initialization
within 1.5e−8 per parameter. The effective YAML, MJX hash, actuator model,
observation home and action centers match the continued run. All 227
reference geometry checks passed.

I verified all 15 checkpoints, the selected and final parameter aliases,
four confirmation hashes, both selection histories and all 36 reports.
The per-episode reductions reproduce the saved summaries exactly. All 16
training and 99 rollout records are finite. The epoch mean KL divergence
spiked to 2.480 at 146.7M and fell back to 0.0275 at 160M. Stepping in
place was present by 13.3M, long before the spike.

Across the extra replays I checked matching root resets, requested commands,
falls and finite values. The forward and standing traces also reproduce
the support labels and delivered motor targets. The first 63 ticks were
excluded for steady gait statistics. Finite terminal samples are retained.
The local run's `review_20261221/` contains the audit, paired intervals,
checkpoint CSV, analysis scripts and replay traces. No hardware tests or
training changes were made for this review.
