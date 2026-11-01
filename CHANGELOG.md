# Changelog

## 2026-11-01

- Prepared v0.38.0 fresh 200M contact-3 initialization comparison for larger
  steps. All environment/reward/network/PPO settings match the completed
  contact-3 run; the regular training command omits restoration. Current
  +66.7M remains retained. See the [experiment and command](docs/design/wr2_larger_step_experiment_20261101.md).
- Added `diagnose_ppo --phase-command`: fixed forward-conditioned sampling,
  full native PPO batches pooled from fewer physical environments, explicit
  contact reward attribution, actor phase-history response and calibrated
  reference-frequency hip amplitude. Historical diagnostics retain their
  existing behavior. Eighteen focused checks and native WR2/TB gradient
  reconstruction pass; fresh 64-transition/16-update initialization and exact
  checkpoint reload are verified.

## 2026-10-31

- Prepared v0.37.0 reference-contact timing experiment: `feet_contact` 1→3,
  with XY/leg weights 15/15, qualified air-time weight 500 and the landing-state
  critic retained. Restore the accepted fresh `000200048640` for 200M; the
  completed contact-weight-1 run supplies the comparison. This restores TB's
  contact/XY and contact/leg coefficient ratios. All intermediate policies
  remain retained. See the [setup and direct GPU command](docs/design/wr2_contact_timing_experiment_20261031.md).
- Verification passed: complete-config isolation and round trip, zero initial
  prediction difference, 12 native transitions with identical physics/inputs/
  memory and tripled contact reward (total difference error below 4.48e-8),
  and 64 native PPO transitions/16 updates from the real parent with finite
  learning and exact checkpoint reload. The full GPU run is prepared.

## 2026-10-30

- Prepared v0.36.0 privileged landing-state experiment: append supported air
  duration, pending credit and capped qualification progress for both feet
  after the critic history (1515→1521), preserving actor size 1005 and the complete
  v0.35.0 reward/physics/PPO recipe. Current next-state memory is observed;
  reset/fall/timeout clear it, and historical configs default to the original
  layout. Critic checkpoint inputs extend with zero weights/statistics while
  actor parameters and initial predictions are preserved. Restore the accepted
  `000200048640` for 200M; the completed unchanged continuation supplies control.
  See the [direct command and validation](docs/design/wr2_landing_critic_experiment_20261030.md).
- Verification: 18 focused tests pass, including exact actor/physics/reward/
  historical-critic equality, next-state payment/cancellation/reset accounting,
  normalization and GPU-rounding-safe restore checks, new critic gradients and
  checkpoint-policy loading. The accepted real parent passes 64 native PPO
  transitions/16 updates with zero initial prediction difference and exact
  parameter reload. The full GPU experiment is prepared.
- Prepared v0.35.0: a 200M parameter continuation from size-aligned final
  checkpoint `000200048640`. All recipe settings match the saved parent;
  only run labels change. The native trainer restores actor/critic/normalizer,
  with new Adam/RNG/counters. Expected added/cumulative transitions are
  200,048,640/400,097,280. Intermediate policies and initial parent parameters
  are retained; cadence/placement are checked alongside tracking/body motion.
  See the [direct command and verification](docs/design/wr2_size_continuation_20261030.md).
- Continuation verification: complete-config isolation/round trip, finite
  selected/final/parent equality, zero restore-action difference without input
  conversion, and64 native WR2 transitions/16 PPO minibatch updates. Initial
  parameters match the parent exactly; updated parameters are finite, change
  the actor and reload exactly. The full GPU run is prepared.
- Prepared v0.34.0 fresh 200M size comparison with complete current-control and
  aligned configs. The candidate uses episode824, rollout16, gamma.963712,
  GAE lambda.939653 and nominal body-weight-scaled support threshold.612930N.
  Both retain leg15/XY15, grounded reset, model-home hip centers, qualified
  landing, actual hardware timing and all intermediate checkpoints. Roll-width
  shaping remains a separate experiment. See the
  [recipe rationale, verification and direct GPU commands](docs/design/wr2_size_alignment_experiment_20261030.md).
- Fixed hip/stance target reconstruction at finite timeouts: preserve the
  delivered target independently of reset controller history. Diagnostic-only
  metadata also permits checking finite fall samples; actor/critic shapes,
  physics, controller and rewards are unchanged by this fix.
- Verification: 15 focused checks pass, including824 finite native diagnostic
  ticks with exact delivered-target reconstruction, once-only discounted
  landing credit, real16-tick PPO updates and exact saved-parameter reload.
  Existing Paper and legacy timeout/fall accounting remains intact. The paired
  full GPU training runs are prepared; no full training was launched.

## 2026-10-29

- Prepared v0.33.0 reward comparison: matched 200M continuations from the
  model-home hip policy's +173,588,480 checkpoint with leg-reference imitation
  weights 5 and 15. XY weight 15 retains its measured progression benefit;
  treatment restores TB's 1:1 XY/imitation coefficient ratio. Reference,
  physics, observations, initialization, qualified landing and PPO settings
  are shared across arms. Selection requires actual right swing/placement
  improvement alongside progression and stability. See the
  [experiment and direct GPU commands](docs/design/wr2_leg_imitation_experiment_20261029.md).
- Verification: complete config isolation/round trips, three focused regression
  checks and a five-step saved-policy native comparison. Physics/observations
  match exactly, other rewards match, and leg reward scales by three with
  total-reward difference error below 4.20e-8. No full training was launched.

## 2026-10-28

- Reviewed the randomized GPU hip action-center test: 3,584 attempts, all finite,
  with 3/256 current and 1/256 candidate falls at .20 TB m/s. Supported reset
  remains representable; posterior right-hip stance reference outside the target
  window falls 29.17%→1.65%. The frozen candidate loses 16–28% forward speed,
  leans backward and retains short right-foot placement. The small fall-count
  difference does not establish a stability gain. See the
  [raw-trace review and TB source comparison](docs/design/wr2_hip_action_gpu_review_20261028.md).
- Prepared v0.32.0: two matched 200M continuations from the qualified goal-XY
  `000200294400` checkpoint. One retains grounded hip centers; the other changes
  only the two hip-pitch target centers to model home, following TB's fixed
  model-home action design. Grounded reset, observation/reward home, physics,
  rewards, command distribution, PPO settings and intermediate checkpoint
  retention are preserved. Run metadata and diagnostic reconstruction now
  distinguish the actual action center from observation/reset home. See the
  [direct GPU commands and selection criteria](docs/design/wr2_hip_action_training_20261028.md).
- Verification: 58 focused regression tests pass; both complete configs match
  the saved parent recipe and round-trip correctly. The qualified checkpoint
  restores without input conversion. Four nominal Mac startup cases total 80
  finite native transitions with zero falls and exact target reconstruction.

## 2026-10-13

### Corrected-physics 200M review and published TB baseline

- Confirmed `wr2_xy_physics_20261013_085712_seed0`: 200,007,680 added /
  600,023,040 cumulative transitions, 4,883 added / 14,649 total updates and
  eleven finite retained checkpoints. Recomputing 165 inline condition results
  across 21,120 episodes reproduces the logged qualification decisions; no
  checkpoint passes the complete suite. The run already uses
  corrected randomized mass/inertia/armature constants. Longer continuation
  improved some forward/standing errors, without closing lateral tracking.
- Matched held-out evaluation (seed 12102, 2,304 episodes across 400M, legacy
  600M and corrected 600M candidates) reproduces the source control exactly.
  Corrected 600M achieves X +0.0741/-0.0838 m/s at ±0.10 commands, and Y
  +0.00906/-0.00287 m/s at ±0.05 commands. Forward/backward XY MAE is
  0.0623/0.0562 m/s; lateral MAE is 0.0570/0.0604 m/s. Standing instantaneous
  XY speed decreases from 0.0374 to 0.0353 m/s, but backward start/stop falls
  increase from 1/128 to 13/128. Inline backward transition falls likewise
  increase from 2/128 to 23/128. No evidence justifies changing servo limits:
  audited traces show no slew-limit or no-load overspeed hits. Final residual
  action std is approximately 0.57 degrees. This is not TB parity.
- Code comparison confirms current TB defaults and WR2 disable ZMP leg motor
  imitation; the published TB recipe gives it weight 5. The available current
  TB Brax archive becomes nonfinite at 232,816,640 transitions. Prepare a
  fresh positive control on local TB `v1.0.0` (`59832cd`) with its pinned Brax
  (`1414780`), full paper Table VI/VII parameters and original TB geometry,
  reference, actuation and observations. Native Swish/tanh initialization is
  different from current ELU/unbounded Normal initialization; adding only a
  joint reward or resetting std to 0.5 would not reproduce this recipe.
- Prepared 300M requested / 300,134,400 rounded transitions, fifteen retained
  checkpoints every 20,008,960 transitions, plus fixed-seed full-variation
  signed XY, standing and recovery measurements at each checkpoint. Added a
  separate pinned training environment, the released TB/Brax randomizer
  interface adapter, raw metrics/provenance, nonfinite-checkpoint abort and
  correct latest-policy copying. The original TB checkout is intact; a local
  preparation commit and exported patch make the isolated checkout portable.
  No full training run has been launched. See the
  [recipe comparison, measurements and direct GPU command](docs/design/toddlerbot_paper_baseline.md).
- Fixed released TB reference-generator defects: NumPy interpolation had
  aliased start/target foot poses; JAX regeneration used mutable indexing and
  traced Python bounds/slices. Corrected NumPy generation reproduces five
  full original cached trajectories within 8.1e-8 rad with identical stance
  masks; JAX forward regeneration agrees within 9.5e-6 rad. The original cache
  remains the training reference. Native swing
  targets can exceed the actor's residual target range; imitation is a soft
  reward, not a guarantee of exact reference tracking.
- Verification: CPU Brax PPO completes 80 transitions / eight minibatch updates,
  saves two finite checkpoints and completes 60 finite evaluation episodes
  across all fifteen conditions. Latest-policy copying matches the actual
  80-step file, and policy weights change between checkpoints. Native reset/
  step comparison, nonfinite retention/abort and nine focused recipe/metric checks
  pass. These reduced-horizon CPU checks do not establish walking performance
  or CUDA memory fit.

### XY 1B review, randomized physics correction and next 200M

- Confirmed `wr2_xy_20261012_140728_seed0`: 800,030,720 added / 1,000,038,400
  cumulative transitions and 24,415 total updates. The saved best is the
  retained 980,049,920-step policy. Final nominal evaluation completes 1,408
  1,000-step episodes without falls, but signed XY tracking remains incomplete:
  +0.10 X achieves +0.0627 m/s; +0.05/-0.05 Y achieves +0.0108/-0.0027 m/s.
  Lateral XY MAE is 0.0573/0.0566 m/s, exceeding stationary-command error;
  forward start/stop XY MAE is 0.0630/0.0578 m/s. Inline evaluation omitted
  actor noise/model variation, so these are nominal results.
- Fixed an active physics defect: randomized mass/inertia/armature now refresh
  all six derived constant fields through native `mj_setConst`, following
  ToddlerBot's host preparation. Native oracle tests cover uniform/nonuniform
  mass changes, armature variation, batched axes and original-model preservation.
  A paired frozen-policy probe changed XY MAE by at most 0.00036 m/s; this
  does not establish the cause of the lateral learning gap.
- Fixed nonfinite/incomplete endpoint promotion and geometry-dependent ZMP
  cache invalidation. All completed-run scores were finite, and the selected
  best matches its retained checkpoint; these two latent defects did not
  demonstrably affect this run. Reference geometry/IK checks remain valid;
  planned LIPM consistency is not executed whole-body ZMP qualification.
- Added full-variation signed XY qualification: ten moving endpoints, reset
  standing and four cardinal start/stop schedules, each with 128 episodes.
  Existing WR2 robust-walking thresholds explicitly apply to signed command
  projection and vector XY error, with separate standing/walking/start/stop
  sample counts. All conditions must pass before writing `best_params.pt`;
  every intermediate and final checkpoint remains retained. These are WR2
  acceptance goals, not measured TB performance. Run metadata now records
  source revision and dependency versions.
- Prepared `ppo_walking_xy_physics.yaml` and the direct trainer command:
  200,007,680 added transitions / 4,883 updates, eleven retained evaluations,
  restoring the retained 400,015,360-step checkpoint and reaching 600,023,040
  cumulative transitions. Common-seed full-variation comparison covers 5,760
  episodes: backward start/stop falls are 1/128 at 400M, 36/128 at 980M and
  25/128 at final 1B. The 980M failing pair reproduces exactly in the production
  transition/Brax evaluator. Choose 400M for fewer launch failures and stronger
  forward response; its worse standing drift remains a gap. No policy fully
  qualifies. Preserve full native resume and unchanged TB PPO/rewards, mirror-off behavior,
  actuator parameters, gait timing and command distribution. See the
  [confirmed review, qualification and launch guide](docs/design/xy_physics_continuation.md).
- Verification: all 242 tests / 77 subtests pass; Ruff, shell syntax and diff
  checks pass. The selected 400M and 980M checkpoints restore native policy/Adam/LR/
  counters/CPU RNG/model contract exactly, completes two finite PPO updates
  and saves finite state. The production randomized evaluator completes two
  1,000-step lateral transition episodes, verifies all conditional sample
  counts and correctly rejects their recovery errors. These CPU checks do
  not establish CUDA memory fit or hardware qualification.

## 2026-10-12

### XY 200M review and TB-aligned continuation

- Confirmed `wr2_xy_20261012_085006_seed0`: 200,007,680 transitions / 4,883
  RSL-RL updates and eleven retained checkpoints. All ten final inline command
  endpoints reach 1,000 steps without falls, but all drift backward. At forward
  +0.10 m/s, actual X is -0.00908 m/s and XY MAE is 0.12147 m/s; return is
  309.33, including 221.27 foot-phase reward versus only 0.27 velocity reward.
  Scripted standing XY speed remains 0.05111 m/s. Inline checks omit actor
  noise and vector model variation; continuous hardware safety is not proven.
- Fixed primary XY headline scoring to use the same vector-error measurement
  as endpoint selection. XY progress and conditional start/stop logs now show
  XY MAE; forward-only behavior is preserved. Missing XY measurements remain
  unscored, without silently substituting X error. Regression first reproduced
  an incorrect 0.879 headline instead of 0.177 for 0.04 m/s lateral error.
- Prepared an unchanged-reward 800M continuation from the final `params.pt`,
  not `best_params.pt` (which is the untrained step-zero policy). Preserve
  native policy/Adam/LR/counters/Torch RNG state, 2,048 environments, Newton-10
  physics and servo/randomization settings. Forty-one evaluations retain
  checkpoints every roughly 20M added transitions, reaching 1,000,038,400
  cumulative transitions. See [review and GPU command](docs/design/xy_walking_training.md#confirmed-200m-review-and-continuation).
- Verification: all 231 tests pass, including end-to-end headline/endpoint/
  transition-axis regression, missing-XY handling, forward-only preservation
  and the 800M update/evaluation cadence. The actual final-200M checkpoint
  restores policy/Adam/LR/counters/CPU RNG/model contract exactly on Mac,
  then completes 80 added transitions / two finite native RSL-RL updates.
  The short smoke does not establish gait or CUDA-resume qualification.
- Independent Mac readiness evaluation: one held-out seed (1101), four
  environments, four cardinal directions plus their scripted start/stop
  schedules; all 32 episodes reach 1,000 steps without falls/non-finite state.
  Actor noise, vector model variation and reset/servo variation are enabled.
  Tracking remains poor, and scripted standing XY speed is 0.0533-0.0565 m/s.
  This reproduces the learning gap, not a reporting artifact; the small sample
  is not final walking/robustness or hardware qualification.

- Fixed the omitted TB GPU startup setting: training now defaults
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing GPU backends and logs
  its effective value. This prevents JAX's default 75% reservation from starving
  RSL-RL's Torch rollout storage. Explicit user overrides are preserved, as in
  WR1's runtime; PPO, model, randomization, 2,048 environments and training
  budgets remain unchanged. GPU memory fit still requires the GPU retry.
- Verification: all 229 tests passed, including fresh-process startup ordering
  and user-override regressions. A CPU XY smoke completed 80 transitions and
  two native RSL-RL updates with finite policy, Adam state and metrics; it
  skipped the ten-direction evaluator and does not establish CUDA memory fit.

## 2026-10-11

### Six-DOF hip-yaw model revision

- Imported the updated Onshape model with independent left/right hip yaw,
  neck yaw and head pitch. Re-imported the user's mass-property correction:
  neck/head bodies are 5.087/13.467 g, with total CAD mass 2.058328 kg.
  Preserve exported physical limits and inertias; neck/head, arms and waist
  stay at home while all twelve leg joints participate in walking PPO.
- Updated canonical/MJX models, actuator order, robot configuration, observation
  builders, action contracts, model-derived reflection and current training
  templates for 21 actuators / 12 leg actions. `wr2_proprio_v5` has 1005 actor
  and 1740 critic inputs. TB's Normal residual action and 0.25-rad scale remain
  unchanged; native checkpoints now guard model hash and actuator orders.
  Old ten-action policies require fresh training, not heading migration.
- Derive foot collision boxes, sole sites and home heights from the new CAD.
  Home/walk-home root heights are 0.289479/0.288261 m with 1 mm initial ground
  clearance. Six-DOF reference IK controls full foot orientation. Separate
  measured crouched CoM height (0.205281 m) from root-reference height
  (0.283261 m), and correct the viewer's CoM overlay accordingly.
- The old extra 10 mm reference crouch fails full orientation IK at WR2's
  90-degree knee boundary; 5 mm passes without loosening joint, ground, support
  or IK bounds. All 53 signed-XY geometry checks pass with at least 8.96 mm
  support margin. Preserve TB's timing/speed prior: measured leg-height ratio
  is 0.9782, corresponding to about 0.9891 speed/time scaling. Pure turning
  remains a separately tracked implementation, despite the new hip-yaw hardware.
- Reference diagnostics now reflect lateral commands as well as phase, and
  distinguish CAD home-site mismatch from generated-motion asymmetry. The
  updated model has 0.2515 mm home-sole mirror mismatch; generated XY foot
  displacement mirrors within 0.0086 mm. Do not force unequal CAD legs to
  share identical IK coordinates. See [the import and verification guide](docs/design/hip_yaw_model_import.md).
- Validation: 227 full-suite tests and ten focused import/symmetry tests pass;
  Ruff and diff checks pass. Canonical/MJX compile, two-second home/walk-home
  settling and deterministic re-import pass. The corrected model's fresh Mac
  native smoke completes 80 transitions / two finite RSL-RL updates and saves
  matching model-contract metadata plus finite policy/Adam state. It skips
  held-out rollout evaluation; no GPU training or physical hardware was started.

### Earlier signed-XY baseline on the five-DOF model

- Added a dedicated `ppo_walking_xy.yaml` baseline for signed forward/backward,
  left/right and diagonal walking, with 20% standing and 80% TB-style ellipse
  sampling. Preserve the historical forward-only configs and ten leg actions;
  waist yaw remains inactive and pure turning is explicitly excluded because
  WR2 lacks TB's independent left/right hip-yaw axes. Mirror loss is disabled
  as in TB's default trainer; PPO/rewards/servo limits/physics are unchanged.
- Extended the privileged reference to XY, with TB's heading-frame correction
  and lookup coverage for rotated commands. The existing WR2 periodic LIPM
  proxy now accounts for lateral stance-center advance; numerical five-DOF IK
  remains an explicit difference from TB's planner. All 49 lookup points pass
  unchanged geometry/support bounds with at least 8 mm of support margin.
- Added signed XY CLI evaluation/viewer support, conditional XY/X/Y errors,
  lateral start/stop tests and ten-direction checkpoint ranking based on XY
  error. Standing/mixed schedules remain unscored; lateral walking is measured
  against commanded Y rather than treated as drift. Existing autonomous-agent
  acceptance criteria remain forward-only; the new baseline uses manual runs.
  Ranked diagonals lie within TB's sampled ellipse, not its enclosing box;
  preflight checks their exact references in addition to the 49 lookup points.
  See [scope, parity rationale and GPU commands](docs/design/xy_walking_training.md).
- Validation: the final full-suite run passes 217 tests, including 14 signed-XY
  regressions for sampler parity, references, transitions and lateral scoring.
  Sampler golden values match current TB with turning excluded; independent
  LIPM finite differences, heading correction and physical joint limits pass.
  An 80-transition Mac native RSL-RL smoke completes two finite PPO updates
  and saves finite model/Adam state. It skips held-out evaluation; the full
  ten-condition CPU CLI smoke was stopped during first evaluation/compilation
  before updates, so complete CLI validation remains pending on GPU.
  No physical hardware or GPU training was started.

## 2026-10-10

- Confirmed the seed1 mirror-off review (`wr2_mirror_off_20261010_125338_seed1`):
  exact full-state restore, all 11 checkpoints finite, 200,007,680 added steps.
  Paired full-variation evaluation covered 4,608 episodes without falls or
  non-finite states. Selected best120 improves fixed-0.10 speed 0.0819 to
  0.0829 m/s, MAE 0.0265 to 0.0259 m/s, and heading 3.86 to 2.99 degrees.
  Scripted stop MAE improves 0.0487 to 0.0373 m/s, but start MAE worsens
  0.0939 to 0.1017 m/s; this is a tradeoff, not completed walking. Final200
  is slower at 0.0796 m/s. Mixed-mode clipping and hardware qualification
  remain unresolved; no new restore/metric/solver bug was identified.
- Prepared another 200M/11-evaluation continuation from seed1 best120 using
  environment/evaluation seed 2. Only seed and version labels change;
  mirror-off TB-aligned PPO, rewards, actions, servo envelope, randomization
  ranges and physics remain unchanged. Preserve full native model/Adam/LR/
  counter/Torch-RNG state, retain best80 as fallback, and check launch behavior
  alongside tracking/stopping before promotion. See
  [the confirmed review and next GPU command](docs/design/mirror_off_seed2_continuation.md).
- Validation: 203 full-suite tests and five focused continuation regressions
  pass; Ruff and diff checks pass. An 80-transition Mac native MJX/Torch smoke
  restores actual best120 model/Adam/LR/counters/CPU RNG exactly, completes a
  finite PPO update and saves seed 2 with mirror loss off. Short smoke episodes
  verify startup, not gait qualification; no GPU training or hardware started.

- Confirmed the mirror-off 200M review (`wr2_mirror_off_20261010_083343_seed0`):
  exact full-state restoration and finite state across all 11 checkpoints.
  Paired full-variation native evaluation covered 6,144 episodes. Best80
  improved fixed-0.10 speed 0.0798 to 0.0819 m/s and MAE 0.0289 to 0.0265 m/s,
  with no falls in its 1,536 candidate episodes. Scripted stop MAE worsened
  0.0405 to 0.0487 m/s and heading increased; this is not final walking success
  or hardware qualification. Reject final200: 27/384 scripted and 5/384 random
  falls, with degraded tracking. No new PPO/solver root cause was established.
- Prepared another 200M/11-evaluation continuation from best80, changing only
  the environment/evaluation seed to 1 and version labels. Mirror loss stays
  off, matching ToddlerBot's default; rewards, actions, randomization ranges,
  servo envelope and physics remain unchanged. Full model/Adam/LR/counter/
  Torch-RNG restoration is retained, without resetting exploration. See
  [the confirmed review and next GPU command](docs/design/mirror_off_seed1_continuation.md).
- Validation: 201 full-suite tests and three focused continuation regressions
  pass; Ruff and diff checks pass. An 80-transition Mac native MJX/Torch smoke
  restores the actual best80 model/Adam/LR/counters/CPU RNG exactly, completes
  a finite PPO update and saves seed 1 with mirror loss off. The short smoke
  verifies startup, not gait quality; no GPU training or hardware was started.

- Confirmed the 200M continuation review (`wr2_fresh_20261009_205016_seed0`):
  exact source/Adam/LR/RNG restore, 200,007,680 additional transitions, all 11
  checkpoints finite, and the selected best still at restored step zero.
  Paired fully randomized held-out fixed-0.10 speed declined 0.0798 to
  0.0770 m/s while scripted start/stop errors improved; scripted clipping
  remained about 8.8%. Random-command falls changed from 0/384 to 2/384;
  this is a limited robustness warning, not demonstrated broad collapse.
  Retain the original 920M source. No clipping, solver or PPO root cause was
  established for the reproduced 180-degree restart failure.
- Prepared a dedicated 200M/11-evaluation continuation from that same 920M
  checkpoint, disabling only actor mirror loss to match ToddlerBot's default.
  Historical configs, rewards, actions, physics, servo envelope, randomization,
  native PPO and checkpoint-selection behavior remain unchanged. Full-state
  restoration is retained; no exploration or optimizer reset.
- Added `evaluate --random-commands` for training-distribution held-out
  confirmation, with explicit variation/schedule metadata and sample-count
  conditional tracking. Scripted/random reports no longer assign a misleading
  fixed walking score. See [the experiment, confirmed review and GPU command](docs/design/mirror_off_continuation.md).
- Validation: 197 full-suite tests and six targeted evaluation regressions
  pass; Ruff and diff checks pass. An 80-transition restored Mac MJX/Torch
  smoke verifies exact source model/Adam/LR/counter/CPU-RNG restore, a finite
  native PPO update and saved state with mirror loss disabled. A two-environment
  1000-step random-command CLI smoke verifies the full-variation schedule and
  conditional reports. These validate implementation, not gait qualification.
  No GPU training or hardware motion was launched.

## 2026-10-09

- Prepared a dedicated 1B fresh-start walking config with 51 evaluations and
  generated `wr2_fresh_*` run IDs. It preserves the verified mirror treatment's
  rewards, actions, physics, randomization, servo limits and PPO settings;
  the original continuation config remains unchanged. Added regression checks
  for config parity, empty native optimizer/zero counters, fresh exploration
  and checkpoint cadence. See [the GPU command and setup](docs/design/fresh_walking_training.md).
  Validation: 169 tests pass; an 80-transition fresh MJX/Torch PPO smoke verifies
  zero initial counters, empty Adam state, exploration std 0.5, and a finite
  optimizer update and saved final checkpoint. No GPU training was launched.

## 2026-10-08

- Extended the matched-state diagnostic with configurable bidirectional
  pre-restart actor handovers and explicit pre-restart fall/non-finite
  accounting. Existing first/second-start defaults and full state/history
  retention are unchanged. See the
  [reproduction and diagnostic report](docs/design/walking_restart_recovery_diagnostic.md).
  Validation: 166 tests and 30 subtests pass. No training/model/servo config
  changes; the running actor mirror-loss experiment is unaffected.

- Prepared a controlled 20M actor mirror-loss treatment using ToddlerBot's
  optional native RSL-RL loss (coefficient 1.0, no transition/critic augmentation).
  The dedicated `ppo_walking_mirror.yaml` retains the saved Newton-10 control's
  rewards, servo limits, randomization and PPO settings. Historical/default
  configs remain mirror-disabled. Shared model-derived reflection covers every
  actor history frame; checkpoints retain action/Adam/LR/RNG compatibility and
  logs include raw/weighted mirror MSE in the total loss. See
  [the experiment and GPU command](docs/design/actor_mirror_loss_experiment.md).
  Validation: 165 tests and 24 subtests pass; an 80-transition restored
  MJX/Torch smoke completed the native loss update, with exact source
  parameter/Adam/LR/counter/CPU-RNG restore and a finite saved model.
  GPU treatment results remain pending.

- Added matched pre-start controller handovers for old/new walking checkpoints.
  The diagnostic changes actor weights only, retains complete physics, sensor,
  history and command-delay state, checks untouched donor prefixes, and can
  verify diagonal controls against the independent original replay. Foot offsets
  now have an explicit signed left-minus-right robot-forward convention.
  Training configuration, rewards, physics and checkpoint contents are unchanged.
  Validation: 156 tests and 21 subtests pass; 2,304 paired diagnostic episodes
  completed on Mac across three held-out seeds with verified donor prefixes.

- Added paired held-out replay with pre-autoreset physical traces, original
  evaluation RNG streams, noise/dynamics ablations, restart timing probes and
  diagnostic actor reflection. Local and remote walking-agent confirmation now
  includes randomized standing/walking transitions, with walking-only tracking
  denominators and existing stage/hard-safety thresholds. PPO, rewards and the
  default solver budget are unchanged. Training-result conclusions remain
  subject to review; see [the investigation](docs/design/walking_solver_followup_20261008.md).
  Validation: 151 tests and 21 subtests pass.

- Added `scp_from_remote.sh --results <folder>` to recursively download any
  custom folder or subtree under remote `results/` to the matching local path.
  Existing local-only files are preserved; remote deletions are not mirrored.
  Validation covers nested runs, rsync/scp fallback, dry-run, missing folders,
  path traversal rejection and the existing transfer commands.

## 2026-10-07

- Added matched Newton solver-budget overrides to training, held-out evaluation
  and heading/contact diagnostics, plus a diagnostic all-history heading-input
  ablation. Historical/default physics remains one iteration; no symmetry loss,
  reward or servo change is enabled. Runs now record the effective physics
  budget/timing/model hash and restore-checkpoint hash for controlled comparisons.
  Regression coverage checks legacy defaults, override isolation, TB orientation
  noise composition, unchanged old input features and physics, and reward-only
  orientation changes. See [the audit and A/B handoff](docs/design/walking_regression_ab_20261007.md).
  Validation: 139 tests, 200 twenty-second Mac diagnostic episodes without
  falls/non-finite states, and an 80-transition restored RSL-RL smoke pass.
  GPU causal comparison remains pending; development checks do not qualify
  the source policy for deployment or prove the solver caused its asymmetry.

- Added pre-training model/reference symmetry, all-history actor reflection,
  half-cycle stride and full-physics-substep contact-impulse verification.
  Diagnostic-only solver convergence and mirrored-action projection probes
  run on Mac/GPU without changing training rewards, model files or checkpoints.
  Validation: 134 tests pass, with model/actor reflection, physical target
  replay, momentum reference points and integrated-impulse regression coverage.
  See [the verification report](docs/design/walking_symmetry_verification_20261007.md).

- Reviewed v0.21.0 `wr2_ppo_20261007_152924_seed0`: the starting checkpoint
  remained best. Final 0.10 m/s MAE worsened 0.0247 -> 0.0411 m/s despite
  heading improving 4.16 -> 3.41 degrees; scripted-transition saturation
  increased 1.19% -> 3.93%. Do not promote the final policy.
- Added and ran paired heading/stance-force/contact-slip/joint-target
  diagnostics on Mac: 48 twenty-second episodes, no falls or non-finite states.
  The final policy corrects added heading errors but retains uneven propulsion;
  established-stance slip is not a gross foot-support failure. Active clipping
  is isolated to left-knee extension, predominantly during standing, with
  requests as high as +8.91 degrees against the correct 0-degree boundary.
  See [the diagnostic report](docs/design/walking_diagnostics_20261007.md).
  Training rewards, PPO, joint bounds, and servo settings are unchanged.
- Diagnostic validation: 126 tests and 12 subtests pass, including contact
  force sign, point-velocity slip, delayed target traces, conditional metrics,
  and heading injection with preserved reference/observation history.

- Reviewed v0.20.1 `wr2_ppo_20261007_084251_seed0`: no evaluated update beat
  the restored policy. Worst-endpoint nominal score changed 0.492 -> 0.437;
  0.10 m/s speed remained 0.0905 m/s but MAE increased to 0.0270 m/s. Independent
  randomized final-policy confirmation covered 3 speeds x 3 seeds x 128
  environments: all 1152 episodes survived without target clipping, while
  speed MAE worsened versus the parent at every speed. The value-loss spike
  persisted after B1; it cannot be attributed solely to missing bootstrapping.
- Prepared v0.21.0: ToddlerBot full orientation-to-path reward, observable
  six-axis-IMU-relative heading sin/cos, explicit action-preserving v3-to-v4
  checkpoint/Adam migration, path and phase diagnostics, and separate scripted
  standing/walking evaluation. Gaussian velocity reward, actuator envelope,
  dynamics randomization and PPO hyperparameters remain unchanged. Actor/critic
  input shapes are 855/1470; installed heading drift remains unqualified.
- Validation: 121 tests pass, including quaternion parity, hardware heading
  input, historical v3 loading, timeout/fall resets, migration/Adam update, and
  transition metric isolation. MJX smoke, an 80-step restored CPU PPO run, and
  a two-environment 1000-step scripted transition evaluation also passed.

- Completed the 20M-step v0.20.0 RSL-RL velocity-refinement continuation
  (`wr2_ppo_20261006_205755_seed0`). The restored step-0 policy remained best:
  at a 0.10 m/s command it achieved 0.0902 m/s forward velocity, 0.0247 m/s
  mean absolute velocity error, 1000-step episodes, zero falls, 86.1% contact
  match, and zero action saturation. Continued optimization regressed the
  worst-endpoint walking score from 0.491 to 0.390, so the final checkpoint was
  not promoted over the restored policy.
- Confirmed and fixed the RSL-RL timeout-bootstrap bug. WR2 now returns only
  unhealthy/non-finite states as environment terminals while still resetting
  recurrent episode state at the 1000-step horizon; Brax consequently marks the
  horizon as a truncation and RSL-RL receives `time_outs=1` for bootstrapping.
- Added regression coverage for timeout truncation, true-fall termination,
  recurrent-state reset, and the Brax-to-RSL timeout bridge. The complete suite
  passes 115 tests and 12 subtests. Training configuration v0.20.1 isolates this
  correction without changing rewards, actuator behavior, or randomization.

## 2026-09-28

- Created the initial ToddlerBot-aligned WildRobot2 project structure.
- Defined source-of-truth boundaries for descriptions, calibration, simulation,
  hardware, policies, and training.
- Added the single-assembly WR2 Onshape-to-MuJoCo export configuration.
