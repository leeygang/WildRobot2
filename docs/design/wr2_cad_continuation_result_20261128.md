# Updated-CAD walking continuation review — 2026-11-28

## Recommendation

**Use +40.0M as the forward-walking candidate, retain +53.3M as the aggregate
XY-selected candidate, and do not promote the final +200M checkpoint.** Keep
the restored policy as the baseline on the new model.

The continuation successfully adapts the compatible policy to the new model.
Its selected checkpoint makes a small, held-out XY improvement and roughly
halves modeled foot self-contact. The forward comparison favors +40M because
it preserves placement consistency and progression while improving higher-
command tracking/heading. Neither candidate produces longer, reference-timed
steps; the final policy substantially worsens placement and higher-command
heading.

The next training-setting comparison should be **fresh 200M on the unchanged
0.39.0 recipe**, retaining intermediates and comparing against this completed
warm-start run. This tests initialization after a sufficient continuation
budget; it is not a requirement imposed by CAD replacement, a promised fix, or
another reward/controller optimization.

## Run and metric audit

Run: `results/wr2_walking/wr2_cad20261127_contact3_continue_seed3`.

- Actual training: **200,017,920 additional transitions / 183,840 Adam updates**.
  The restored contact-3 +66.7M policy had **266,731,520 prior transitions**;
  final cumulative exposure is **466,749,440**, spanning the two models.
- Source: clean **1ee5069**, version **0.39.0**, seed 3. GPU RTX 5070,
  Python 3.10.19, JAX 0.6.2, Brax 0.14.1, MuJoCo/MJX 3.14.0. The saved
  configuration equals the current typed config and recorded effective config.
- Imported MJX hash: `84a76ff1737a74d476394a6e4a6ae952b82ae5782dbf70db33cfaec3115e3a56`.
  Four 5 ms physics steps per 20 ms control tick, Newton 10, line search 4.
- `initial_params` exactly equals the actual restored
  `wr2_paper_contact3_20261031_141445_seed3/checkpoints/000066682880` parameters.
  Brax restarts Adam/counters; the template's “fresh” version label does not
  mean this run was freshly initialized.
- All fifteen retained checkpoints and all 16 training / 99 rollout metric
  records are finite. Best/final parameter files exactly match their selected/
  final Orbax checkpoints. Held-out report parameter hashes match those files.
- All saved primary/stress summaries reconstruct from their per-episode data.
  Per-condition reductions preserve the native **Float32** dtype; aggregate
  selection averages serialized per-episode values in Float64. Reconstructed
  group means/SDs and selection summaries match exactly.
- The selector ranks **ten fixed nonzero walking conditions** by desired-frame
  instantaneous XY error, with finite/observed-fall gates. It does not rank
  stride, placement imbalance or cadence. All standard conditions command
  zero yaw; learned pure turning is outside this review's measured scope.

Compare against `initial_params` evaluated on the **same new model/config**,
not against historical scores on the old model. The updated gravitational
scales are `L=.689901942`, `s=.830603360`, measured mass ratio `.588814235`.
Velocity/time/length convert by `s/s/s²`; force qualification uses **.588814 N**.
The physical evaluation horizon is 831 ticks, approximately 20 TB seconds.

## Retained-checkpoint result

The automatic selector chooses **53,338,112** additional transitions. The
initial policy is recorded separately and not silently discarded.

| Additional M transitions | Selection desired XY error, TB m/s | Heading error, degrees |
|---:|---:|---:|
| 0.0 | 0.04067 | 4.13 |
| 13.3 | 0.04079 | 4.49 |
| 26.7 | 0.04082 | 4.53 |
| 40.0 | 0.04071 | 3.52 |
| 53.3 | 0.04028 | 3.73 |
| 66.7 | 0.04135 | 4.43 |
| 80.0 | 0.04256 | 5.39 |
| 93.3 | 0.04252 | 5.57 |
| 106.7 | 0.04173 | 5.72 |
| 120.0 | 0.04146 | 5.61 |
| 133.3 | 0.04379 | 6.37 |
| 146.7 | 0.04200 | 5.28 |
| 160.0 | 0.04193 | 5.64 |
| 173.3 | 0.04144 | 4.39 |
| 186.7 | 0.04395 | 6.95 |
| 200.0 | 0.04083 | 5.31 |

![Retained checkpoint tracking/contact review](../assets/wr2_cad_continuation_20261128/training_review.png)

Selection error improves **0.94%** at +53M relative to the restored policy,
while final is **0.42% worse**. The continuing trajectory is nonmonotonic;
more transitions and lower self-contact do not establish a better final gait.

## Independent confirmation of +53M

Seed **22102**, 128 episodes per condition, 15 conditions: **1,920 attempts per
policy**. Both restored and selected policies have zero observed falls and
nonfinite events in the primary no-push suite.

| Fixed walking metric | Restored policy | Selected +53M |
|---|---:|---:|
| Desired-frame XY error, TB m/s | .040742 | **.040114** |
| Body-frame XY error, TB m/s | .040556 | .040200 |
| Mean absolute heading, degrees | 4.52 | 4.27 |
| Modeled foot self-contact | 5.60% | **2.83%** |
| Actual/reference contact match | 54.39% | 54.34% |

Desired-frame improvement is **1.54%**: paired change **-.000521 physical m/s**,
95% interval **[-.000945, -.000100]**. Body-frame and heading improvements have
intervals crossing zero. Modeled self-contact falls **49.6%**, by **2.775
percentage points**, interval **[-3.273, -2.297]**. Selected contact-phase match
has no measured improvement.

Intervals resample **128 model/reset draw IDs as clusters**, retaining their
shared conditions; pooling 1,280 condition outcomes as independent would
understate uncertainty. These intervals describe evaluation variation for
one training seed. Zero observed falls are not an independent deployment
failure-rate estimate.

### Push stress test

Training uses **zero physical pushes**. The independent stress benchmark uses
TB-equivalent bounds .5 m/s linear and 1 rad/s angular, mapped to physical
**.415302 m/s / 1.203944 rad/s**, at 83-tick intervals.

Restored versus selected +53M has **1,196/1,920 (62.29%) → 1,263/1,920
(65.78%) falls**, with zero nonfinite events. Paired clustered fall-rate change
is **+3.49 percentage points**, interval **[+0.83, +6.25]**. Standing stress
falls increase **34→60 of 128**. The selected policy is not a push-recovery
upgrade. Some earlier checkpoints score better on the stress *selection*
draws, but +40M has no full held-out push confirmation.

## Matched forward comparison on the new model

Collected original deterministic policies for restored / +40M / +53M / final
at **.10/.15/.20 TB m/s**, zero lateral/yaw command, two seeds **12102/22102**,
**128 episodes per seed**. That gives **256 paired episodes per command/policy**,
**3,072 attempts / 2,552,832 control transitions**, plus 48 nominal episodes
screening every retained checkpoint. All these forward attempts are finite
with zero observed falls.

This is native Mac CPU evaluation: Python 3.11, JAX 0.6.2, Brax 0.14.2,
MuJoCo/MJX 3.14.0, high matrix precision. It uses the saved recipe, exact native
lookup rows, model/local-actuator/reset variation and observation noise,
without pushes or prescribed actions. Source/actor/model are unchanged.

Initial root poses match across policies for every draw. Contacts reconstruct
exactly from summed upward foot/floor forces, and contact-phase metrics match
actual/reference masks. Delayed, quantized, bounded and slew-limited target
reconstruction agrees with the delivered target. All saved heading summaries
reconstruct exactly from raw traces.

Measurements exclude the first **1.5 TB seconds** and aggregate within episodes
before population means. Progress/XY error use the initial desired heading;
velocities use native cached solver frames, while root/shoulder motion uses
integrated root poses and actual CAD shoulder anchors. Landing leads use
cached collision-box centers. A landing must sustain ten contact samples;
placement imbalance is each episode's absolute difference between its two
median landing leads, rather than a difference of population means.

| Command, TB m/s | Policy | Desired progress, TB m/s | Instantaneous XY error, TB m/s | Heading, degrees | Placement imbalance, TB cm |
|---:|---|---:|---:|---:|---:|
| 0.10 | Restored policy | 0.0936 | 0.03732 | 5.31 | 1.96 |
| 0.10 | +40.0M | 0.0963 | 0.03783 | 3.57 | 2.04 |
| 0.10 | +53.3M selected | 0.1057 | 0.03772 | 4.57 | 3.79 |
| 0.10 | +200.0M final | 0.0926 | 0.03772 | 5.86 | 5.27 |
| 0.15 | Restored policy | 0.1453 | 0.04196 | 5.46 | 2.36 |
| 0.15 | +40.0M | 0.1472 | 0.03960 | 4.11 | 2.34 |
| 0.15 | +53.3M selected | 0.1524 | 0.04039 | 4.58 | 4.18 |
| 0.15 | +200.0M final | 0.1392 | 0.04466 | 10.25 | 7.43 |
| 0.20 | Restored policy | 0.1874 | 0.04845 | 5.66 | 2.64 |
| 0.20 | +40.0M | 0.1864 | 0.04379 | 4.67 | 2.71 |
| 0.20 | +53.3M selected | 0.1824 | 0.04625 | 4.86 | 4.65 |
| 0.20 | +200.0M final | 0.1742 | 0.05690 | 14.68 | 9.37 |

At **.20**, +40M versus restored has:

- Tracking error **-9.62%**, paired change **-.004660 TB m/s**, interval
  **[-.005409, -.003934]**.
- Heading **5.66→4.67 degrees**, change **-.993 degrees**, interval
  **[-1.432, -.557]**.
- Progress **.18744→.18639 TB m/s**, a **0.56%** loss. Placement gap
  **2.64→2.71 cm** has interval **[-.128, +.272 cm]** for its change.
- At .15, progress/tracking/heading also improve. At .10, +40M improves
  progress/heading while instantaneous XY error is slightly worse.

At **.20**, selected +53M loses **2.66%** progress and increases placement gap
**2.64→4.65 cm**, change **+2.00 cm [1.77, 2.23]**. Final loses **7.05%**
progress, worsens tracking **17.45%**, and changes heading **5.66→14.68 degrees**
and placement gap **2.64→9.37 cm**. These differences are supported by the
paired intervals, not only by a convenient nominal rollout.

![Matched forward tracking and gait review](../assets/wr2_cad_continuation_20261128/forward_review.png)

## Stride, phase and ToddlerBot comparison

Same-foot cadence counts consecutive qualified landings of the **same** foot.
It is not the combined left-plus-right step count. At .20:

| Policy | Median same-foot stride L/R, TB cm | Same-foot cadence L/R, TB cycles/s |
|---|---:|---:|
| Restored policy | 9.07/8.92 | 2.061/2.077 |
| +40.0M | 8.75/8.75 | 2.150/2.152 |
| +53.3M selected | 8.57/8.54 | 2.141/2.149 |
| +200.0M final | 8.05/8.20 | 2.159/2.158 |

The WR2 reference clock is **1.384 TB cycles/s**, matching TB's **1/.72=1.389**
after tick rounding. Recorded native TB Paper 200M nominal .10 hip requests/
execution peak near **1.405 Hz**. WR2 remains around **2.1–2.2** and its
continued policies generally have shorter same-foot strides, not larger ones.
Maintaining +40M's .186 TB m/s at the reference cadence would require roughly
**13.5 cm** same-foot strides; this is a kinematic guide, not a hard acceptance
threshold or evidence that simply imposing that trajectory succeeds.

Fast oscillation is also present in original actor requests, before execution.
At nominal .20, the selected policy's hip requested-angle harmonic amplitudes
at the reference frequency are approximately **.014/.516 degrees L/R**,
versus restored **.368/.630 degrees**. Fits include intercept/sine/cosine and
allow phase lead/lag. Gait-band FFTs use mean removal, Hanning windows and
.7–3.5 TB Hz, matching the existing TB/WR2 diagnostic. This supports persistent
weak reference-timed requests; it does not imply the phase input is absent.

Code checks confirm:

- Both robots use phase-clock actor input, leg-reference pose context/reward,
  twelve leg actions, **.25-rad residual scale**, one control-tick action delay,
  fifteen history frames and native PPO. Hardware control is 20 ms for both;
  WR2 has 4×5 ms and TB 5×4 ms physics stepping.
- New WR2 episode/rollout/discount/GAE horizons are gravitationally normalized.
  This continuation is a sufficient budget test, with more cumulative exposure
  than the native TB 200M reference. Lack of raw transitions alone is not an
  evidence-based explanation for the remaining cadence gap.
- WR2's XY/leg/contact weights **15/15/3** preserve TB's **5/5/1** ratios, but
  collision **1 versus .1**, qualified sustained-landing credit, heading/goal-
  frame feedback, model-home hip centers, landing-memory critic and identified
  actuator behavior remain explicit departures. This run is not an isolated
  demonstration that the published TB recipe fails on WR2.
- Full WR2 reference geometry gates pass. Large reference-angle jumps and
  reference values outside the .25-rad target envelope also occur in the
  frozen TB cache: forward .10 maximum adjacent motor-reference change is
  about **.326 rad in TB / .300 rad in WR2**. These are soft pose/critic
  templates, not applied actuator commands. This comparison does not support
  loosening real joint/servo limits or diagnosing a WR2-only reference bug.
- The current import's tiny CAD mirror error is common to every compared policy;
  learned placement changes on the same model cannot be attributed merely to
  switching old/new geometry. There is no checkpoint/layout/metric corruption
  in the audited run.

The recorded native TB 200M body's ten-fixed-command XY error is **.03702 m/s**,
versus selected WR2 **.04020 TB m/s** (about 8.6% higher). The robots differ in
reset/noise/dynamics and native push handling, so this is a historical metric
reference, not a controlled robustness ranking. The paper's .016 m/s square-
trajectory result uses another protocol; it must not replace this evaluator's
instantaneous-vector benchmark.

The result establishes compatible model adaptation and a persistent learned
strategy gap. It does not isolate whether inherited policy/critic state or
the current objective/actuator interaction causes that gap. The prior native
TB/WR2 PPO reconstruction checks and this run's parameter/target/metric audits
provide no evidence for a new optimizer bug.

## Next experiment and retained candidates

Keep **+40,003,584** for the forward priority and **+53,338,112** for aggregate
XY work, with `initial_params` preserved as the common-model baseline. Both
remain development candidates, not full turning/push/hardware qualification.
The automatic `best_params` remains +53M; this review does not overwrite it.

A **fresh 200M current-recipe run** is now a useful controlled initialization
test because the completed warm run fails to improve reference cadence and
later deteriorates. It resets learned gait/exploration and critic together,
as standard TB training does. Keep model, rewards, action centers, noise,
randomization, solver and PPO settings fixed, and retain every checkpoint.
Compare physical progress, heading, placement, cadence/stride, body motion
and falls against the retained policies, not only the automatic XY selector.

If fresh initialization still produces the fast rhythm, initialization alone
is insufficient; the next controlled comparison must examine the declared
objective/actuation departures. Do not infer another scalar reward fix from
this result or force a reference trajectory into a learned-policy evaluation.

Prepared GPU command (training has not been launched by this review):

```bash
uv run --locked --python 3.10 --extra training python -m wr2.locomotion.train \
  --config wr2/locomotion/configs/ppo_walking_cad20261127.yaml \
  --num-timesteps 200000000 --num-evals 16 \
  --run-id wr2_cad20261128_contact3_fresh_seed3
```

Use no restore checkpoint for that initialization comparison. Its lifetime
exposure differs from warm-start, which must be reported explicitly.

For a nominal visual check of the forward candidate:

```bash
uv run --no-sync mjpython -m wr2.tools.view_walking \
  --run-dir results/wr2_walking/wr2_cad20261127_contact3_continue_seed3 \
  --checkpoint results/wr2_walking/wr2_cad20261127_contact3_continue_seed3/checkpoints/000040003584 \
  --command .2 0 0
```

## Artifacts and sources

Ignored `review_20261128/` retains the saved-report audit, model/reference audit,
checkpoint CSV, all raw nominal/randomized traces, per-episode gait metrics
and paired intervals. Collection/analysis scripts and logs are in the run
folder. Exportable [training PDF](../assets/wr2_cad_continuation_20261128/training_review.pdf)
and [forward PDF](../assets/wr2_cad_continuation_20261128/forward_review.pdf)
accompany the PNGs above. Result entry in `CHANGELOG.md` awaits user confirmation.

Sources re-read: WR2 `walking_env.py`, `paper_rewards.py`, `paper_evaluation.py`,
`ppo.py`, `train.py`, `heading_evaluation.py`, and the effective 0.39.0 config;
local TB frozen **a4f693d**/native **1414780** `mjx_env.py`, `walk_env.py`,
`mjx_config.py`, `evaluate_xy.py`, `train_mjx.py`, `motion_ref.py` and
`walk_zmp_ref.py`; original TB run `toddlerbot_walk_ppo_20261015_194347` metrics,
configs and cached reference; earlier audited spectral data.

References: [ToddlerBot paper v2](https://arxiv.org/html/2502.00893v2),
[project](https://toddlerbot.github.io/),
[model import and normalization](wr2_model_retrain_20261127.md),
[prior phase/PPO diagnosis](wr2_larger_step_experiment_20261101.md), and
[prior matched forward validation](wr2_contact3_forward_validation_20261031.md).
