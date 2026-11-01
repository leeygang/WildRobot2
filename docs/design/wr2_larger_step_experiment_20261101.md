# Larger steps: phase diagnosis and fresh contact-3 experiment — 2026-11-01

## Decision

**Prepare a fresh 200M run of the current contact-3 recipe.** Test whether
learning this objective from initialization produces reference-timed walking
with longer strides, instead of inheriting the fast gait from the older recipe.
Keep the validated +66.7M contact-3 checkpoint as the current forward candidate.

This is an initialization experiment. Its complete reward/environment/network/
PPO settings match the completed contact-3 run; only version/name/output labels
change. No new stride reward, reference target substitution or actuator change
is introduced. Initialization's causal contribution is a hypothesis that the
run must test, not a diagnosed training bug or a promised fix.

## 1. The learned requests already contain the fast cycle

Analyzed original nominal actor requests, delivered targets and executed hips,
with the same 1.5 TB-second warmup, mean removal and Hanning-window FFT.

| Policy/sample | Hip request/target peak, TB Hz | Executed hip peak, TB Hz | Reference |
|---|---:|---:|---:|
| WR2 selected, 0.10 command | 2.055 | 2.055 | 1.373 |
| WR2 selected, 0.20 command | 2.109 | 2.109 | 1.373 |
| WR2 final, 0.10/0.20 | 2.109 | 2.109 | 1.373 |
| TB Paper 200M, 0.10 | 1.405 | 1.405 | 1.389 |

FFT bins are about 0.054 TB Hz. The reference-to-fast-band power ratio in
selected WR2's 0.20 raw hip requests is only 0.0036/0.0093, versus TB's
0.10 ratio 125/156. Bands span ±0.12 Hz. These samples have different robots;
the same-command comparison is available at 0.10, while WR2 0.20 checks the
larger-step operating point.

The policy already requests the fast rhythm. Physical response can influence
why that strategy was learned, but the measured mismatch is present before
actuator execution. It is not merely extra foot-contact events counted from
an otherwise reference-frequency joint command.

## 2. Native actor and PPO timing checks

Extended the existing `wr2.tools.diagnose_ppo` with `--phase-command`:

- Fixed forward command 0.20 TB m/s, original noise/model/local-actuator/reset
  variation, no pushes or joint/action interventions.
- Original frozen checkpoints collect two complete native PPO batches per
  robot. 128 physical environments collect eight consecutive fragments to
  form **1024 trajectories**, preserving native minibatch size 256 and four
  epochs × four minibatches. The repeated model draws are explicitly recorded;
  this is a conditioned diagnostic, not the historical training distribution.
- WR2 has 16-tick fragments: **32,768 recorded transitions**. TB has 20-tick
  fragments: **40,960**. Their normalized durations are close but not identical.
- Each probe starts fresh Adam at the saved learning rate, uses the native
  scalar reward/GAE/normalization/clip branch and discards weights. This does
  not reconstruct historical Adam state or evaluate a newly trained gait.
- Contact timing is exposed separately from other reward terms. Existing
  diagnostic behavior and component ordering stay unchanged without phase mode.

Re-read and executed local TB **`paper-walking-baseline`** `a4f693d` through the
verified, clean `paper-stance-diagnostic` checkout `b52001c`, with saved source/
model/reference hashes and native Brax **1414780**. TB's active development
checkout is not changed. The native runtime is Python 3.10/JAX 0.6.2/Brax 0.10.5/
MuJoCo 3.2.4; WR2 uses its local CPU JAX 0.6.2/Brax 0.14.2/MuJoCo 3.14.0.

All four batches pass native first-minibatch indices/RNG/loss checks. Maximum
Float32 actor-gradient reconstruction errors are **1.75e-7 WR2 / 2.35e-7 TB**;
advantage closure **8.88e-16**, reward error **9.54e-7**. All audit/update values
are finite. TB records 14 finite fall transitions in the sampled fragments;
WR2 records zero. These are not comparable episode failure-rate measurements.

### Measure frequency amplitude while allowing phase lead/lag

An initial instantaneous reference-angle correlation was ambiguous even for
TB's useful policy. Actuator compensation and waveform phase can change its
sign. The published diagnostic therefore fits:

```text
hip_target = offset + a·sin(reference_phase) + b·cos(reference_phase)
reference-frequency amplitude = sqrt(a² + b²)
```

The centered harmonic basis removes constant target bias and allows phase
lead/lag. Unit tests check known amplitudes, phase/offset invariance and analytic
derivatives. Refining this metric leaves the recorded physical rollouts and
actual Adam updates **bit for bit unchanged**. It is a requested-angle measure;
larger amplitude alone does not establish correct support timing or longer
executed steps.

| Fixed 0.20 probe | Reference-frequency hip amplitude L/R | Change after 16 real Adam steps |
|---|---:|---:|
| WR2 batch 1 | 0.44° / 0.98° | −0.034° / −0.020° |
| WR2 batch 2 | 0.80° / 1.07° | −0.010° / +0.004° |
| TB Paper batch 1 | 4.64° / 4.42° | +0.024° / +0.052° |
| TB Paper batch 2 | 4.56° / 4.32° | +0.003° / −0.003° |

The raw actor outputs have much less reference-frequency motion in WR2. The
two WR2 probes do not show consistent growth of that motion. Rotating only the
actor's complete phase history by half a cycle changes its twelve leg targets
by **0.64–0.65° on average**, versus TB's **1.35–1.36°**. Other observations and
weights are preserved; these altered inputs are never used to drive physics.
This establishes weaker direct phase response at the sampled states, not that
the phase feature is absent or universally ignored.

### Reward attribution does not identify a scalar fix

In the first audited minibatch of each probe, air-time gradient projections
oppose increasing WR2's reference-frequency amplitude for both hips; TB's
air-time projections favor it. This confirms that the same nominal air weight
has different local effects on the two policies' trajectories.

These are infinitesimal SGD projections of reward-only GAE components, with the
value/bootstrap/rounding residual and entropy retained to reconstruct the full
native gradient. They are not causal reward ablations or the direction of all
sixteen Adam steps. Other components, the critic and Adam's coordinate scaling
also matter. The result does not establish that lowering air weight alone fixes
cadence, or that the trainer is incorrect.

Both mature policies have small conditional hip-target exploration, around
0.5–0.6° in these snapshots. That similarity prevents treating low exploration
alone as the WR2-specific cause. The initialization test resets the learned
gait and restores native initial exploration together.

## 3. Why fresh training is the next simple comparison

The current contact-3 policies all started from a 200M policy trained with
contact weight 1 and without explicit landing-credit critic inputs. Their
continued training improves placement, but retains the fast rhythm and weak
reference-frequency requests. The current complete recipe has not been trained
from initialization.

Fresh training follows TB's standard learning setup. It tests reaching a
different gait with the current objective before adding another WR2-specific
reward or optimizer intervention. It does not prove that another continuation
could never work, or that the current objective necessarily prefers the
reference gait. If fresh training also settles into the fast cycle, the
initialization explanation weakens and the objective/actuation interaction
needs the next controlled test.

The completed contact-3 warm-start run supplies the comparison:

```text
results/wr2_walking/wr2_paper_contact3_20261031_141445_seed3
```

Both get 200M transitions on the current reward recipe. Warm-start retains its
prior 200M experience; fresh starts at zero. Compare trajectories and retained
best policies, and report their different cumulative exposure. Another
warm-start control run is unnecessary for this initialization question.

## 4. Ready GPU command

Version **0.38.0**, complete config `ppo_walking_contact3_fresh.yaml`, keeps
XY/leg/contact weights **15/15/3**, qualified air weight **500**, grounded reset,
model-home hip centers, actor1005/critic1521, reference, physics, normalization,
noise/randomization and every PPO setting from the saved contact-3 run.

From the updated GPU WR2 checkout:

```bash
uv run --locked --python 3.10 --extra training python -m wr2.locomotion.train \
  --config wr2/locomotion/configs/ppo_walking_contact3_fresh.yaml
```

Omitting restoration selects fresh actor/critic initialization. Output prefix
is **`wr2_paper_contact3_fresh`**, seed 3. Requested 200M rounds to
**200,048,640 total transitions / 195,360 Adam updates** in this fresh run,
not 400M cumulative. The regular trainer retains its GPU/full-reference gates
and all 15 learned checkpoints plus initial parameters.

### Initialization verification

The TanhNormal scale comes from its randomly initialized output head followed
by `softplus + .001`, as in TB. Its zero-input value is **0.694147**, while
actual reset-observation stds vary slightly (**0.688–0.699** here). The YAML's
`init_noise_std` is retained for compatibility; that parameter is not a separate
constant-std control for this TanhNormal implementation.

Measured initial target exploration after tanh is about **7.3–7.5°** at the
checked reset observation. The fresh preflight confirms exact complete-config
isolation/round trip, correct 1005/1521 dimensions, 64 finite native PPO
transitions / 16 updates, actor changes and exact checkpoint reload. All
**18 focused PPO diagnostic tests pass**, including historical operation,
contact grouping, native gradient closure and harmonic calibration.
Development checks use exact reduced reference rows; production uses the full
grid and saved randomization. Validation weights are discarded.

## 5. Success criteria and artifacts

Use the existing matched 0.10/0.15/0.20 TB-command protocol, force threshold,
qualified landing definition and 1.5 TB-second warmup. Require:

- Cadence approaching the 30-tick reference while same-foot stride increases
  at preserved forward speed. At 0.19 TB m/s, changing 2.06→1.37 cycles/s would
  require roughly 9→14 cm stride; this is a kinematic guide, not a hard target.
- Improved positive bilateral placement and per-episode imbalance, with
  preserved desired-frame XY tracking, heading, support/self-contact and falls.
- Root/shoulder motion checked separately; reduced rocking caused by reduced
  progression does not establish success.

Reference-frequency actor amplitude is a diagnostic indicator. Physical gait
is the promotion criterion. The automatic XY selector does not measure stride
or cadence, so evaluate intermediate candidates as well as selected/final.
Retain the validated +66.7M policy if the fresh run does not improve the walking
priorities.

Ignored artifacts include WR2/TB `phase_frequency_020_mac/`, exploratory
`phase_diagnostic_020_mac/` with exact executed source snapshots, FFT analysis,
metric cross-checks and `contact3_fresh_preparation_20261101/`. No result binaries
or TB source are added to Git. Completed-training changelog entries remain
subject to user confirmation.

References: local TB **`paper-walking-baseline`** `a4f693d`, `paper.gin`,
`mjx_env.py`, `walk_env.py`, native Brax **1414780**;
[TB paper v2, Tables VI–VII](https://arxiv.org/html/2502.00893v2);
[PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438);
[matched forward validation](wr2_contact3_forward_validation_20261031.md).
