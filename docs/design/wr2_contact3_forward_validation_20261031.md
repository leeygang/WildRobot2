# Matched contact-3 forward validation — 2026-10-31

## Recommendation

**Use contact-3 selected +66.7M as the main candidate for further forward-
progress work.** It improves placement consistency and higher-command heading
over the parent, and preserves more speed than final. Keep the accepted fresh
200M parent as the regression baseline and final +200M as a useful shoulder-
motion comparison.

Final's nearly equal nominal or population-average left/right leads do not
establish better symmetry within randomized episodes. Its per-episode placement
imbalance is statistically similar to selected, while its XY tracking error is
higher at every command. Final does have lower shoulder motion, so this is a
forward-performance recommendation with an explicit body-motion tradeoff.

The requested validation is complete on the Mac. No additional GPU run is
required to make this forward-policy comparison; the recorded results are
native CPU/high-precision measurements, not a claim of identical accelerator
trajectories or hardware qualification.

## Policies and measurement audit

Run: `wr2_paper_contact3_20261031_141445_seed3`.

| Policy | Saved checkpoint | Cumulative transitions |
|---|---|---:|
| Parent | Fresh size-aligned `000200048640` | 200,048,640 |
| Selected | Contact-3 `000066682880` | 266,731,520 |
| Final | Contact-3 `000200048640` | 400,097,280 |

- Three commands: **0.10/0.15/0.20 TB m/s**, zero lateral/yaw command.
- Two seeds: **12102/22102**, 128 episodes each; **256 paired episodes per
  command/policy**, 2,304 randomized attempts. Nine nominal episodes provide
  independent cross-checks; total **2,313 episodes / 1,905,912 transitions**.
- **Zero falls and zero nonfinite events**, with all 824 ticks completed in
  every episode. Model/reset/local-actuator variation and observation noise
  match saved training settings; pushes are zero.
- Common native environment and reset draws are reused for all policies.
  Parent and contact-3 configs have identical physical/controller settings;
  only critic-only landing state and contact reward differ. Parent critic
  inputs are zero-extended; actor parameters and 1005-input observations are
  preserved. Common contact-3 reward values are not used to rank policies.
- Exact production reference rows, native reset/history, original deterministic
  actor actions; no prescribed joint targets or reference-action substitutions.
- 20 TB-second episodes and **1.5 TB-second warmup** exclusion. Speed divides
  physical velocity by `s=.8240547565448791`; distance divides by `s²`.
- Heading uses integrated root orientation relative to initial commanded
  heading. Desired XY error uses native cached world velocity projected into
  that same initial heading. Body Z/shoulders use integrated root poses and
  actual shoulder-anchor geometry; foot geometry/forces use the native cached
  final-substep sampling.
- Qualified landings use the same **0.612930 N force threshold / ten consecutive
  contact samples** as the preceding review. Cadence is same-foot landing to
  next same-foot landing, not the total left-plus-right step count.

All saved summaries reconstruct exactly. Initial root poses match across
policies for every seed/command; force/contact classification and reference
match metrics agree exactly. All nine nominal root-pose and foot-geometry
trajectories reproduce the prior review **bit for bit**.

Source is clean **0d606ad**. Mac runtime: Python 3.11.14, JAX/JAXlib 0.6.2,
Brax 0.14.2, MuJoCo/MJX 3.14.0, CPU/high matrix precision. Training used
Python 3.10.19/Brax 0.14.1 and GPU defaults. Runtime, source/checkpoint hashes,
full settings, traces and per-episode metrics are retained in the artifacts.

## Forward performance under variation and noise

All values below exclude warmup and average within each episode first, then
across both seeds. XY error is instantaneous desired-direction error; matching
mean forward speed alone does not imply matching the commanded velocity.

| Command | Metric | Parent | Selected +66.7M | Final +200M |
|---:|---|---:|---:|---:|
| 0.10 | Forward speed, TB m/s | 0.09511 | 0.09494 | **0.09806** |
| | Desired XY error, TB m/s | **0.03610** | 0.03665 | 0.03816 |
| | Absolute heading error | **5.27°** | 5.41° | 5.51° |
| 0.15 | Forward speed, TB m/s | 0.14296 | **0.14691** | 0.14311 |
| | Desired XY error, TB m/s | **0.04022** | 0.04121 | 0.04321 |
| | Absolute heading error | 7.65° | **5.74°** | 5.91° |
| 0.20 | Forward speed, TB m/s | 0.18702 | **0.18963** | 0.18058 |
| | Desired XY error, TB m/s | 0.04860 | **0.04732** | 0.05052 |
| | Absolute heading error | 9.69° | **5.97°** | 6.03° |

At 0.20, selected versus parent has:

- +0.00262 TB m/s forward speed, paired bootstrap 95% [+0.00188, +0.00334].
- -0.00128 TB m/s XY error, 95% [-0.00257, -0.00010].
- -3.73° mean heading error, 95% [-4.52°, -2.95°].

Selected is not better on every metric: parent retains slightly lower XY error
at 0.10/0.15 and less body bobbing. The selected candidate's advantages are
more consistent placement and higher-command speed/heading.

Final versus selected at 0.20 is **4.8% slower** and has **6.8% higher XY error**:
speed difference -0.00905 TB m/s, 95% [-0.01051, -0.00762]; error difference
+0.00320, 95% [+0.00233, +0.00410]. Final's XY error is also higher at 0.10
and 0.15. Final and selected heading differences are small with intervals
crossing zero at every command.

Intervals resample paired episode differences within these completed draws.
They describe evaluation variation for these policies, not training-seed
uncertainty. Conditions share model/reset draws; comparisons are reported per
command rather than treating all command observations as independent samples.

## Placement: population bias and episode imbalance are different

The primary symmetry metric is **mean absolute difference between the two
feet's median landing leads within each episode**, measured along the initial
command heading. It avoids averaging opposite placement biases into a false
appearance of symmetry. For example, episodes with leads 6/3 and 3/6 cm both
have a 3 cm imbalance even though their population averages are 4.5/4.5.

| Command | Parent gap, TB cm | Selected gap, TB cm | Final gap, TB cm |
|---:|---:|---:|---:|
| 0.10 | 2.40 | **1.81** | 1.94 |
| 0.15 | 3.36 | **2.06** | 2.11 |
| 0.20 | 5.02 | 2.19 | **2.12** |

Both contact-3 policies improve over parent. At 0.20, selected reduces the
gap by **56%**; paired difference -2.83 cm, 95% [-3.17, -2.49].
Final versus selected differs by only -0.07 cm, 95% [-0.29, +0.15]. At 0.10
and 0.15 those intervals also include zero. **Final has no established
per-episode symmetry advantage over selected.**

At 0.20, population-average left/right leads are parent 6.27/2.38, selected
4.84/3.77, final 3.89/4.12 TB cm. Final's near-equal population means coexist
with its 2.12 cm average episode imbalance. Its nominal 4.30/4.10 cm result
was valid for that episode; it was not a demonstration of that degree of
symmetry throughout randomized walking.

Placement tails also remain: 0.20 episode-gap 95th percentiles are parent
12.62, selected 5.54 and final 4.63 TB cm. Both treatments reduce large
imbalances, but neither eliminates them.

## Cadence and body motion

| Command | Metric | Parent | Selected | Final |
|---:|---|---:|---:|---:|
| 0.10 | Left-foot cadence, TB Hz | 2.060 | 2.060 | 2.153 |
| | Root Z span, TB mm | **4.99** | 5.35 | 5.76 |
| | Maximum shoulder Z span, TB mm | 11.74 | 12.85 | **10.74** |
| 0.15 | Left-foot cadence, TB Hz | 2.060 | 2.060 | 2.137 |
| | Root Z span, TB mm | **6.53** | 6.99 | 7.03 |
| | Maximum shoulder Z span, TB mm | 14.55 | 15.57 | **13.41** |
| 0.20 | Left-foot cadence, TB Hz | 2.057 | 2.054 | 2.114 |
| | Root Z span, TB mm | **7.40** | 8.18 | 7.90 |
| | Maximum shoulder Z span, TB mm | 16.50 | 17.65 | **15.63** |

Spans are each episode's 5–95% time range, then averaged. Cadence stays well
above the **1.37 TB Hz reference**; final is faster than selected at all three
commands. The stride/cadence gap is still a priority.

Final reduces maximum shoulder motion about 16%/14%/11% versus selected,
with paired differences around -2.1 TB mm at each command and all intervals
below zero. That gain is not explained solely by slower translation: final
is faster at 0.10. At 0.15/0.20, reduced speed may contribute. The validation
does not isolate the causal components of that body-motion improvement.

Selected's 0.20 root bobbing increases 0.78 TB mm and shoulder span increases
1.16 mm versus parent. Final has smaller shoulders but still more root
bobbing than parent. Neither candidate solves body motion and forward
performance together.

## Remaining gaps and TB comparison

Local **`paper-walking-baseline`** confirms phase-clock actor input, moving
leg-reference imitation and the two-foot actual/reference contact reward.
WR2's 15/15/3 XY/leg/contact coefficients retain TB's 5/5/1 ratios; the
qualified-landing extension remains an explicit WR2 difference. No reference,
physical model, actuator or learning-setting change accompanies this validation.

TB Paper's prior nominal same-foot cadence at 0.10 was about **1.43 Hz**,
versus the 2.06–2.15 measured here. These WR2-only paired draws do not provide
a new matched TB robustness comparison. The results show a residual timing
gap and a useful learned coordination change, not TB parity.

Residual forward heading is also measurable. At 0.20 the 95th percentile
absolute final heading is parent 33.0°, selected 16.1° and final 18.2°. These
are final deviations from initial heading, distinct from the table's mean
absolute error. The contact-3 candidates improve the tail but do not fully
eliminate uncommanded turning.

**Next:** use selected +66.7M for the phase-specific actor/PPO timing
investigation, retaining parent and final as controls. Determine whether
native policy updates respond to the reference clock or reinforce the
20-tick learned cycle, with original on-policy rewards/gradients and the TB
Paper comparison. Do not raise another coefficient or add a new reward before
that evidence. A subsequent 200M continuation or fresh contact-3 run remains
a separate decision.

The [phase/PPO diagnosis and fresh 200M comparison](wr2_larger_step_experiment_20261101.md)
are now prepared, with the current recipe preserved.

References: local TB **`paper-walking-baseline`** `a4f693d`, `paper.gin` and
`mjx_env.py`; [TB paper v2, Tables VI–VII](https://arxiv.org/html/2502.00893v2);
[training review](wr2_contact_timing_result_20261031.md).

## Artifacts and viewing the recommended candidate

Ignored `forward_validation_mac/` contains `summary.json`, audited
`analysis.json`, per-episode metrics and paired confidence intervals, all 27
raw traces, `nominal_crosscheck.json`, tail metrics, reproducible collection/
analysis/plot scripts and comparison PNG/PDF. No result binaries enter Git.
Completed-training entries in `CHANGELOG.md` await user confirmation.

The run's `best_params` is the recommended +66.7M candidate:

```bash
uv run --no-sync mjpython -m wr2.tools.view_walking \
  --run-dir results/wr2_walking/wr2_paper_contact3_20261031_141445_seed3 \
  --command .2 0 0
```

Repeat at `.1 0 0` and `.15 0 0`. Final remains available through the run's
`params` file or `checkpoints/000200048640`.
