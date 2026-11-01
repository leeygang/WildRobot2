# Contact weight 3: coordination gains and remaining gaps — 2026-10-31

## Decision

**The contact-weight change improves bilateral forward placement and modestly
improves contact/reference agreement. It does not produce reference cadence
or an overall robustness upgrade.** Keep the accepted fresh 200M policy as the
overall baseline and retain two contact-3 candidates for different purposes:

- **Selected +66.7M:** aggregate randomized tracking approximately matches the
  parent, with better leg imitation, standing and more even nominal placement.
- **Final +200M:** more even nominal forward placement than the parent across
  0.10/0.15/0.20, but worse randomized tracking/heading and more root bobbing.

Do not discard the coordination gain merely because the automatic selector
prefers another checkpoint. Do not promote final solely on its nominal gait.
The next decision is a matched forward-command validation of these candidates,
followed by a phase-specific learning investigation if fast cadence persists.
Another contact-weight increase is not justified by this result.

The [matched forward validation is now complete](wr2_contact3_forward_validation_20261031.md):
selected +66.7M is the recommended forward-performance candidate; final has
lower shoulder motion but no established extra randomized placement symmetry.

## Verified implementation and accounting

Run: `results/wr2_walking/wr2_paper_contact3_20261031_141445_seed3`.

- Clean source **0c2a7cc**, v0.37.0; RTX 5070, Python 3.10.19, JAX 0.6.2,
  Brax 0.14.1, MuJoCo/MJX 3.14.0. Runtime matches the contact-1 comparison.
  Time through final training evaluation: **6,486.5 s / 1.80 h**.
- Correct parent: fresh size-aligned `000200048640`. `initial_params` equal
  the parent with six zero-weight critic inputs appended and equal the
  contact-1 run's initial tensors exactly. Restore prediction differences
  are zero. Actor stays 1005, critic stays 1521.
- Complete saved configs differ only in **`feet_contact` 1→3** and run labels.
  Physics/model hash, actuator descriptions, reference, observation contract,
  qualified air rule, command ranges, randomization and PPO are shared.
- **200,048,640 added transitions / 195,360 Adam updates**; cumulative
  **400,097,280 transitions / 390,720 updates**. Native restore resets
  Adam/RNG/environment state in both arms.
- All 15 checkpoints, 16 training records and 99 rollout records are finite.
  Recomputed all 36 evaluation reports: **540 conditions / 69,120 attempts**.
  Command vectors, episode flags, partitions and summaries agree. Maximum
  group mean/std rounding errors are 2.93e-6 / 6.09e-7. Reward components
  reconstruct native evaluation return within 0.000550.

The selected checkpoint is **+66,682,880**, cumulative **266,731,520**.
`best_params` matches it; final `params` matches the continuation's
`000200048640`, cumulative 400,097,280. All learned selection-seed scores
remain slightly worse than initial; `beats_initial_tracking: false` is correct.
Selection ranks learned candidates separately from the initial baseline.

## Standard randomized GPU comparison

Held-out seed 22102 uses 128 attempts per condition, ten fixed nonzero commands
through 0.10 TB m/s, standing and four transitions, 824-tick episodes, model/
reset/actuator variation and observation noise, without pushes. Parent values
below come from its re-evaluation inside this run.

| Held-out metric | Parent 200M | Contact 1 selected +40M | Contact 3 selected +66.7M |
|---|---:|---:|---:|
| Desired-frame walking XY error, TB m/s | 0.03965 | 0.04018 | **0.03962** |
| Body-frame walking XY error, TB m/s | 0.03975 | 0.04017 | **0.03945** |
| Fixed-walking leg-reference RMSE, rad | 0.16309 | 0.16362 | **0.15699** |
| Fixed-walking contact-phase agreement | 52.75% | 52.26% | **54.53%** |
| Fixed-walking absolute heading error | 4.76° | **3.91°** | 4.45° |
| Fixed-walking foot self-contact | 4.13% | **1.07%** | 3.14% |
| Forward 0.10 desired-direction speed, TB m/s | **0.09435** | 0.09275 | 0.09404 |
| Forward-transition walking speed, TB m/s | **0.09299** | 0.08375 | 0.09012 |
| Standing desired-frame XY error, TB m/s | 0.02092 | **0.00663** | 0.00690 |
| Standing double support | 58.94% | **94.40%** | 93.36% |
| Falls | 0/1,920 | 0/1,920 | 0/1,920 |

Selected desired-frame error differs from parent by only -0.000022 TB m/s;
episode-index clustered bootstrap 95% [-0.000373, +0.000322]. This is tracking
parity within evaluation variation, not an established improvement.

Relative to contact-1 selected, error improves by **1.38%**, change -0.000553,
95% [-0.000964, -0.000153]. The policies are selected at different added steps;
the equal-budget final comparison below is also required. Intervals describe
these policies' evaluation variation, not training-seed uncertainty.

Leg-reference RMSE improves **3.74%** versus parent. Contact-phase agreement
increases **1.78 percentage points**, bootstrap 95% [1.69, 1.87]. The reward
change has a measurable training effect, while agreement remains far from
consistent reference timing. Selected no-push falls across both seeds are
**0/3,840**, with no nonfinite events.

Optional held-out push stress improves 1,072→1,002 falls out of 1,920,
55.83%→52.19%. These policies still fail often under that stress; pushes are
absent from training and this is not the present nominal walking target.

### Final randomized result

Final has selection-seed reports, without a separate held-out confirmation.
On the same selection draws, parent→final:

- Desired-frame walking error **0.03976→0.04148**, +4.33%; change +0.001721,
  95% [0.001325, 0.002112].
- Body-frame error 0.03987→0.04218; leg RMSE 0.16332→0.17087.
- Contact-phase agreement **52.78%→56.22%**.
- Mean absolute walking heading error **4.39°→10.66°**; zero falls/nonfinite
  events in 1,920 attempts. Heading error is an episode-average wrapped
  deviation, not final net turn.

Compared with contact-1 final at equal +200M, contact-3 final has better
phase agreement (+3.54 points) and leg RMSE (-0.00610 rad), but desired-frame
error worsens by 0.000482 TB m/s, 95% [0.000097, 0.000858].

Larger final heading errors are concentrated in backward/lateral conditions:
backward 0.10 averages 17.3°, backward-left 18.3° and right 0.05 12.5°, versus
parent 5.3°/7.3°/4.1°. Forward 0.10 is 5.6° versus parent 5.0°, but its XY
error also worsens 0.03651→0.03924. Thus the final regression is not restricted
to commands outside the forward walking use case.

## Original-policy Mac forward gait

Generated 12 native nominal episodes at +13M/+66.7M/+107M/+160M/+200M,
commands 0.10/0.20, plus 0.15 for selected/final. All **9,888 transitions** are
finite, with no falls and exact target reconstruction. No policy actions are
replaced with reference or prescribed joint commands.

Same comparison protocol: exact production reference rows, CPU/high precision,
seed 22102, 20 TB-second episodes and 1.5 TB-second warmup. Contact is summed
upward force above 0.612930 N; qualified landings need ten consecutive contact
samples. Lead uses cached collider centers along the initial commanded heading;
same-foot stride is measured separately. Root/shoulder motion uses integrated
root poses and actual shoulder-anchor geometry.

| Nominal metric | Parent 200M | Contact 3 selected +66.7M | Contact 3 final +200M |
|---|---:|---:|---:|
| 0.10 speed, TB m/s | 0.09937 | 0.09592 | 0.10486 |
| 0.10 landing lead L/R, TB cm | 3.08/1.34 | **2.30/2.13** | 2.10/2.39 |
| 0.15 speed, TB m/s | 0.14677 | 0.14899 | **0.15086** |
| 0.15 landing lead L/R, TB cm | 4.25/2.43 | 3.69/3.07 | **3.39/3.22** |
| 0.20 speed, TB m/s | 0.19129 | 0.19163 | 0.18728 |
| 0.20 landing lead L/R, TB cm | 5.98/2.77 | 4.93/3.80 | **4.30/4.10** |
| 0.20 same-foot stride L/R, TB cm | 9.36/9.24 | 9.16/9.30 | 8.86/8.96 |
| 0.20 same-foot cadence, TB Hz | 2.060 | 2.060 | 2.060 |
| 0.20 absolute net turn | **1.57°** | 5.75° | 2.26° |
| 0.20 torso roll 5–95% span | 4.99° | 4.68° | **4.01°** |
| 0.20 root Z span, TB mm | **7.14** | 8.12 | 8.73 |
| 0.20 shoulder Z span L/R, TB mm | 14.53/12.16 | 15.86/10.68 | 9.12/16.04 |

Final is more even across all three commands and maintains useful progression.
Its 0.20 placement gap falls **3.20→0.20 TB cm** versus parent; compared with
contact-1 final, 5.28/2.81→4.30/4.10. This is a real learned-policy change under
identical physics and references, supporting a reward contribution to
coordination. More even lead is not longer stride: final same-foot strides
are slightly shorter, and cadence remains fast. At 0.10 final cadence is
actually 2.169 TB Hz.

Final root bobbing increases about **22%**. Maximum shoulder Z span rises
14.53→16.04 TB mm; the dominant moving shoulder changes sides. Lower roll
does not establish less total up/down shoulder motion. Final mean torso pitch
at 0.20 is -1.62° versus parent's +2.41°; treat the changed lean as a separate
gait characteristic rather than assuming it is an improvement.

The +160M policy is another retained candidate: at 0.20 speed 0.1955, leads
4.91/3.50 and net turn 0.69°, with less roll. At 0.10 it overshoots to 0.1096
and uses 2.169 Hz; aggregate tracking is worse than selected. No single nominal
command establishes a combined upgrade.

## Contact timing and source interpretation

Reconstructed reference support using production `footstep_plan` and
`foot_trajectories`, including the discarded initial cycle and time-zero static
rule. The support-side schedule is independent of XY geometry. Its computed
match equals **every production trace's logged contact-phase metric exactly**.
This independently verifies that the modest phase gain is not a metric or
clock-reporting error.

At nominal 0.20, selected→final:

- Contact-phase match **53.54%→54.46%**; agreement improves modestly in both
  reference single-support and reference double-support windows.
- Actual double support **10.10%→11.94%**, versus reference **33.20%** over
  the measured window.
- Complete actual contact intervals remain mostly **10–12 samples**, close
  to the ten-sample landing qualification; same-foot periods remain about
  20 ticks rather than reference 30.

WR2 source confirms `feet_contact` is the two-foot actual/reference equality
count, multiplied by configured weight and control period. Actor phase and
reference contact use the same episode time and 0.60 s cycle. There is no new
clock, input-conversion or reward-application bug in this trial.

The stronger contact term can improve reference agreement and coordination
without locking the faster learned cycle to the reference. The retained
qualified-air reward requests supported swing plus minimum sampled landing;
it does not explicitly request the reference period or equal placement.
This does not prove air time is the primary cadence cause. Nor does the
unchanged cadence prove the actor cannot learn a slower gait.

Interval-average PPO KL is mostly about 0.022–0.031, with a spike to 0.0809;
metrics stay finite. Training value loss and return are not directly comparable
with contact-1 because the reward objective changed. No evidence here selects
a simultaneous trainer, distribution, physics or actuator change.

## TB comparison and next priorities

Re-read local **`paper-walking-baseline`** `a4f693d`: `paper.gin` gives
XY/leg/contact 5/5/1, while WR2 now uses 15/15/3. Their contact/XY and contact/
leg coefficient ratios match. `mjx_env.py::_reward_feet_contact` uses the same
equality count; TB air time pays on first filtered contact, unlike WR2's
retained sustained-landing extension. Ratio alignment is not full reward parity.

TB Paper nominal 0.10 same-foot cadence was about **1.43 Hz**; WR2 reference
is about 1.37 TB Hz and learned gait remains 2.06–2.17. At a given speed this
still implies shorter same-foot strides. TB itself was not perfectly symmetric
in its prior nominal sample; matching TB is not a demand for exact symmetry.

TB 200M body-frame walking error is **0.03702** versus new selected WR2
**0.03945**, about **6.6%** higher. Robot/randomization differences prevent a
controlled robustness ranking. TB 300M uses 234,480 Adam updates, versus WR2's
cumulative 390,720 here; lack of raw transitions is not a sufficient explanation.

**Next priorities:**

1. Visually compare final and +66.7M at 0.10/0.15/0.20. If promoting the more
   even final gait, validate desired-direction progress, heading and body
   motion on matched randomized draws at those commands against selected and
   parent. The present standard suite reaches only 0.10 and lacks final
   held-out confirmation; nominal Mac evidence is sufficient to identify the
   gait gain, not to establish randomized higher-command robustness.
2. Investigate phase-specific policy/PPO response before another reward
   coefficient change: does the actor respond to the reference clock, and do
   native on-policy updates favor reference-timed support or reinforce the
   20-tick cycle? Compare parent, selected/final and TB Paper using original
   policy inputs/rewards, with actual reward components and PPO gradients.
3. Use that evidence to choose a further 200M continuation or a fresh 200M
   contact-3 run. A fresh run tests learning the objective from initialization;
   this trial only tested changing it after a fast gait was already learned.
   Neither a fresh run nor another continuation is implemented in this review.

Keep contact 3 as a promising coordination setting under review, preserve all
candidates and avoid automatically promoting the final or raising weight again.

References: local TB branch sources above;
[TB paper v2, Tables VI–VII](https://arxiv.org/html/2502.00893v2);
[experiment setup and validation](wr2_contact_timing_experiment_20261031.md);
[contact-1 result](wr2_landing_critic_result_20261031.md).

## Artifacts and visual evaluation

Ignored `review_20261031/` contains audited `analysis.json`, `gait_analysis.json`,
`contact_timing.json`, per-condition comparison, 12 nominal traces with index/
provenance, reproducible analysis/rollout scripts and comparison PNG/PDF. No
training binaries or TB source are added to Git. Completed-training entries
in `CHANGELOG.md` await user confirmation.

View the **final, more even nominal forward gait** on the Mac:

```bash
uv run --no-sync mjpython -m wr2.tools.view_walking \
  --run-dir results/wr2_walking/wr2_paper_contact3_20261031_141445_seed3 \
  --checkpoint results/wr2_walking/wr2_paper_contact3_20261031_141445_seed3/params \
  --command .2 0 0
```

Omit `--checkpoint` to view the selected +66.7M `best_params`. Repeat at
`.1 0 0` and `.15 0 0`. Keep the parent available for comparison.
