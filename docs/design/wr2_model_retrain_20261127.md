# Latest CAD import and walking retraining — 2026-11-27

## Import status

**The corrected export has been imported into both canonical and MJX models.**
It comes from workspace `f9c12ef1bdd01d0f31784b9e`, contains the full joint
topology and physical inertias, and passes both two-second standing checks.
The earlier incomplete-export diagnosis is retained below as history.

XML inspection, rather than historical documentation, gives:

| Contract | Previous complete model | Rejected export | Imported correction |
|---|---:|---:|---:|
| Free joints | 1 | 13 | 1 |
| Hinges | 22 | 10 | 22 |
| Actuators | 21 | 9 | 21 |
| Articulated leg joints | 12 | 0 | 12 |
| Foot visual mesh | present | absent | present |
| Bodies with placeholder mass/inertia | 0 | 6 | 0 |
| Sum of explicit body masses | 2.058328 kg | 1.645883 kg | 1.977342 kg |

The rejected assembly's mass is not a robot-mass measurement. Its feet,
lower-leg and hip-pitch links had `1e-9` kg/inertia placeholders and the legs
were disconnected world bodies. The corrected export restores the actual
geometry and mass properties; no previous legs or fabricated inertias are
spliced into it.

Audited hashes:

- Corrected raw XML: `636f35cf478ac20bc8445a39c4d8a4686e7bf7221962f38f8b3403c55fb9ae66`.
- Imported training MJX XML: `84a76ff1737a74d476394a6e4a6ae952b82ae5782dbf70db33cfaec3115e3a56`.
- Rejected raw XML: `163b85ff6a1d6ab362da26ceb428fb19e7e96bcfa51273de35ea29d86277a4ee`.
- Previous training MJX XML: `741d1e613d487b34073a10fbc0365906c3364914f37e70a394c45bf1e1a696c0`.

The rejected real import preserves every file hash in the description,
including the user's raw export. An isolated rebuild of the previous complete
export reproduces all four generated XML files byte for byte and passes both
two-second standing/contact checks. The audit is retained locally at
`results/model_import_20261127/import_audit.json`.

## Imported geometry and fresh-run configuration

The new export uses configuration-suffixed mesh/material names, including
`foot__configuration_default`. The importer now finds the foot visual on its
actual foot body and uses its exported material, retaining the same CAD-derived
box/site convention. Regression checks cover unsuffixed and suffixed names.

Home/walk-home roots are **0.293094263 / 0.291753426 m**, with the lowest
foot-box point 1 mm above ground. Standing checks retain less than **1.73 mm**
horizontal drift, **0.57 degrees** torso tilt and **0.30 mm** penetration.
The right ankle-roll CAD range is **-39.866335 / 40.133665 degrees**; its
0.133665-degree zero offset is preserved (0.133667 degrees in Float32 training
limits). Elbow ranges and all inertias also
come directly from the new export. Exact actor-mirror loss continues to reject
asymmetric safe limits; the fresh training recipe keeps mirror loss disabled.

The measured model/reference symmetry report has **0.4844 mm** maximum FK
position mismatch, **0.0846 degrees** reference-joint mismatch and only
**0.00592 mm** trajectory-displacement mismatch relative to the actual home
feet. Absolute home sole mismatch is **0.3337 mm**. The test compares the
limit report to the actual ankle offset rather than claiming exact CAD
symmetry; existing FK, reference and inertia tolerances are preserved.

The complete **`ppo_walking_cad20261127.yaml`**, version **0.39.0**, inherits
the fresh contact-3 recipe. It preserves the previous reference's **9 mm**
crouch below model walk-home, giving a root of **0.282753426 m** and measured
grounded CoM height **0.205460169 m**. This adjusts the model reference height
without introducing another posture experiment.

The local frozen TB model hash matches the previous size audit exactly:
`638f1323bc375a44c366ce50f16d353c9a7954dae261397276e4839e8a34ba91`.
MuJoCo forwarding of its scene gives CoM **0.297810684 m**, mass
**3.358176486 kg** and root **0.3267 m**. Thus the updated ratios are
**L=0.689901942**, **s=0.830603360**, **M=0.588814235**. The foot-body spacing
ratio against TB's 72.8 mm convention is **1.094788309**.

Commands/noise, height gates, support threshold, swing and learning horizons
are refreshed using these measurements. The rounded gait stays **0.60 s**;
swing is **34.495 mm**, episode **831 ticks**, rollout **17 ticks** and
support threshold **0.588814 N**. TB-equivalent forward 0.10/0.15/0.20 m/s
maps to physical **0.083060/0.124591/0.166121 m/s**. Hardware control remains
20 ms with four 5 ms physics substeps. Actor/critic remain **1005/1521**,
with twelve leg residuals and the same networks, rewards and randomization.

Measured geometry and the source comparison are retained at
`results/model_import_20261127/corrected_geometry.json`; model/reference
symmetry is in `corrected_symmetry.json` beside it. Production reference and
startup validation use the new configuration, not a historical recipe.

The full production gate passes **all 227 XY/turn lookup points**, checking
every retained frame against the actual imported boxes. Minimum desired-ZMP
support margin is **29.46 mm**, and maximum stance-box bottom is **1.03 mm**.
Optimal COP has a **-25.96 mm** minimum margin; this remains a diagnostic of
TB's soft preview cost, not a support constraint or a relaxed geometry gate.
The **20-step JIT MJX smoke passes** with finite state/reward, 1005/1521
observations, twelve actions and no termination.

A separate bounded **64-transition native Brax/MJX PPO smoke on the Mac CPU**
updates the actor, retains finite actor/critic parameters and metrics, and
reloads its checkpoint exactly. This development update uses the standing
reference row; the independent production gate above uses the complete grid.
It verifies the updated model's learning/checkpoint path, not learned walking
or GPU runtime. Artifacts: `corrected_smoke.log` and
`native_cad_ppo_verified/summary.json` under the same audit directory.
The 200M run remains prepared for GPU execution.

Verification covers **404 current tests**: 371 unaffected tests pass in the
full suite, and all 33 tests in the model-aware mirror/size regression files
pass after their fixture updates. Ruff and diff checks pass. Repeat import
produces byte-identical XML for all four models and preserves the raw input.
The combined audit is `corrected_import_audit.json` in the same directory.

## Earlier rejected export: confirmed cause and recovery

The source [Part Studio](https://cad.onshape.com/documents/0aff2ee80b9805c46c366c15/w/0fb8e32485c40ba634810d72/e/63872e5423a1bf8daa955958)
was rolled back after **Extrude 2**, before **Mirror 1**. At captured
microversion `f6276d609bd5d5a753b6e354`, its feature response reports
**`rollbackIndex: 5` with 130 features**, and its parts endpoint returns only
`servo` (`JHD`) and `hip_pitch_right` (`JKD`). All missing-part instances
reference this same Part Studio in the default configuration.

All 12 named leg mates still exist and are unsuppressed. Each is marked
**`ERROR`** by Onshape and has only **one** resolved `matedEntity` in the
assembly structure. The ten surviving non-leg mates have two resolved
endpoints and `OK` states. This connects the observed loss directly to CAD
rollback, rather than joint naming, collision filtering or STL simplification.

Exporter 1.9.0 `Assembly.feature_mating_two_occurrences()` skips a mate unless
it has exactly two nonempty occurrence paths. `RobotBuilder.add_part()` prints
the supplied `has no partId` warning and returns immediately when
`instance['partId'] == ''`, before downloading STL or obtaining dynamics.
Thus rollback removes the parts from the evaluated Part Studio, assembly
references lose their geometry, leg mates become unresolved, and the exporter
produces missing meshes plus disconnected links with placeholder inertia.

Offline replays of the **same captured API responses** through the released
**1.9.0 and 1.8.3** assembly code both reproduce **10 DOFs / 13 roots**.
Both versions skip an empty-ID foot before any STL request. Executing the
configured ignore matcher confirms that **both foot visual and foot collision
geometry are allowed**; other parts retain visuals. Downgrading the exporter
or installing pymeshlab cannot restore this snapshot's missing geometry.

Recovery:

1. Open the linked Part Studio, right-click the rollback bar and choose
   **Roll to end** (after the last feature, currently **Chamfer 8**).
2. Let the model regenerate. Confirm the foot, waist, both lower-leg links,
   hip-pitch/roll parts and knee links return. Check the main assembly's 12
   leg mates recover their references and clear their errors. Repair individual
   references only if errors remain after rolling forward.
3. Repeat the export with the existing configuration. Require **22 DOFs / one
   root**, **21 actuators**, a foot STL, and no empty-ID leg/waist parts;
   then run the import and training preparation below.

Captured assembly/features/mate values, source Part Studio parts/features,
the exact released exporter source, and both offline replay scripts/logs are
retained under `results/onshape_export_debug_20261127/`. This investigation
uses read-only API requests and does not change the cloud CAD state.

References: [Onshape's rollback-bar documentation](https://cad.onshape.com/help/Content/feature_list.htm)
states that features below the bar become temporarily suppressed;
[onshape-to-robot source](https://github.com/rhoban/onshape-to-robot),
`assembly.py:1046` and `robot_builder.py:299` in the downloaded 1.9.0 release.

## Preparation and validation

1. **Re-import the corrected export.** Run
   `uv run python -m wr2.tools.post_process --mass-report`. Require one free
   base, all 21 actuators/12 leg coordinates, physical mass/inertia, CAD-derived
   foot boxes/sites and both standing checks. Verify CAD joint ranges and
   inertias are preserved and repeat the import to check reproducibility.
   Commit the complete raw export, regenerated meshes/XML and final config
   together so the training model is reproducible.
2. **Remeasure size and reference geometry before selecting commands.** Measure
   actual grounded reference CoM height, root height, foot support dimensions,
   leg anchors and mass in MuJoCo. Set the reference root and height gates from
   that model; keep automatic CoM measurement. Rebuild the TB preview/IK lookup
   and pass the full production signed-XY/turn grid at the existing tolerances.
   A smaller development grid is insufficient to qualify the training task.
3. **Verify the actual training path.** Run focused model/IK/symmetry checks,
   reset/step smoke, and a small native Brax PPO update/checkpoint reload on
   the GPU. Require finite simulation, policy, critic and optimizer state,
   correct active joint order and the effective configuration/model hashes.
   These checks qualify startup; learned walking is evaluated after training.

Use the same frozen TB Paper comparator as the existing walking experiments.
For its measured reference CoM height `h_TB`, define
`L = h_WR / h_TB`, `s = sqrt(L)` and measured mass ratio `M = m_WR / m_TB`.
Linear commands and time horizons scale by `s`, lengths by `L`, yaw rates by
`1/s`, and support forces by `M`. Keep WR2's measured actuator properties and
20 ms control/5 ms physics clocks. Round gait cycles to realizable control ticks;
convert discount/GAE per-tick factors to preserve the TB time horizons.

Historical configs' `s=0.8240547565`, reference root `0.279260761 m`,
0.60 s cycle, 33.953 mm swing, 824-tick episode and 0.612930 N contact
threshold belong to the previous model. Revalidate or recompute them after
import; they are not measurements of this new export. The dedicated new config
contains the refreshed measurements above. The reference cache
includes model geometry/mass, but YAML height and normalization values remain
explicit and need review after a CAD change.

Current local TB 2xc also compiles with one free base. Its model has
3.453630 kg mass, 0.310053 m home root and 0.282244 m home CoM height
(XML hash `bb5c58be5988322ddb721bb7b4494d89ceddca4f735e3a71e2327cb54376cc10`).
Those values differ from the frozen TB Paper comparator used by the previous
WR2 runs; do not mix their geometry or normalization in an experiment.

## Retraining initialization

**Fresh initialization is optional for this CAD update.** The current best
contact-3 checkpoint, `checkpoints/000066682880` in
`results/wr2_walking/wr2_paper_contact3_20261031_141445_seed3`, has the same
1005 actor inputs, 1521 critic inputs and twelve actions as the imported model.
The actual Brax restore path loads it without input expansion; all parameters
and actor/critic outputs on shape-check inputs are finite. Network, rewards
and randomization match the new config. These checks establish compatibility,
not walking performance on the new dynamics.

The mass change is **-3.93%**, within the previous body's 0.8–1.2 mass
randomization, and speed/time normalization changes by **+0.79%**. Geometry,
joint limits and reference pose also changed, so mass randomization alone
cannot establish successful transfer. Evaluate the frozen best policy on the
new model/config first, covering standing, forward 0.10/0.15/0.20 TB m/s and
XY/turn transitions with the existing independent seeds and metrics. If that
baseline remains usable, **continue for 200M additional transitions**, seed 3,
with 16 evaluations and every intermediate checkpoint retained.

Use `ppo_walking_cad20261127.yaml` for either initialization, with an explicit
run ID distinguishing continuation from fresh. Brax restores actor, critic
and normalizer parameters while starting new Adam state and run counters;
this is parameter warm-starting rather than resuming the original optimizer.
Report the source policy's prior 266.7M transitions separately from the new
model's additional budget. RSL-RL's existing exact-resume geometry guard is
unchanged; the accepted checkpoint uses Brax.

The earlier fresh-run proposal tested whether resetting the inherited fast
gait improves reference timing. Selected WR2 requests were about 2.1 TB Hz
versus the reference's 1.37 and TB Paper's approximately 1.4 Hz, but that
diagnostic did not prove continuation cannot improve it. Keep fresh 200M as
an initialization comparison if needed; CAD replacement itself does not
require discarding a compatible policy. A controlled fresh/continuation
comparison must use the same new model and recipe.

The local TB Paper trainer also accepts `restore_checkpoint_path` in its
native PPO call (`train_mjx.py:592`), so ToddlerBot alignment permits
continuation. WR2's matching path is `train.py:1283` and
`ppo.py:120`; the checkpoint restore check was run on the actual selected
Orbax directory, rather than inferred from file names.

Keep native Brax PPO, the 512/256/128 actor/critic, 12 leg actions, 0.25-rad
residual scale, TB preview reference, noise/randomization and solver settings.
The existing recipe deliberately departs from TB Paper in XY/leg/contact
weights **15/15/3** versus **5/5/1**, collision **1** versus **0.1**, qualified
landing credit, heading input, model-home hip centers and landing-state critic.
These are inherited experiments documented in the linked reviews, not changes
introduced for this CAD update. Freeze them to isolate the model change before
proposing another reward or optimizer treatment. The current shape is
actor1005/critic1521; verify it after the corrected import.

The local TB Paper `paper.gin` specifies 300M transitions, 1024 environments,
16 evaluations and the same network sizes, learning rate `1e-4`, entropy
`5e-4` and PPO clipping `0.2`. The proposed 200M is the user's preferred first
budget; inspect its retained policies before any further same-recipe extension.
The default walking supervisor uses the older `ppo_walking.yaml` curriculum,
so use this explicit bounded training configuration for the first model run.

After deploying the local import/preparation commit and checking startup on
the GPU, run:

```bash
uv run --locked --python 3.10 --extra training python -m wr2.locomotion.train \
  --config wr2/locomotion/configs/ppo_walking_cad20261127.yaml \
  --num-timesteps 200000000 --num-evals 16 \
  --restore-checkpoint \
    results/wr2_walking/wr2_paper_contact3_20261031_141445_seed3/checkpoints/000066682880 \
  --run-id wr2_cad20261127_contact3_continue_seed3
```

For the separate fresh-initialization experiment, omit `--restore-checkpoint`
and use `--run-id wr2_cad20261127_contact3_fresh_seed3`.

## Evaluation and selection

Use existing selection seed **12102**, then independent confirmation seed
**22102**, with 128 randomized episodes per command/seed. Evaluate retained
checkpoints at **0.10/0.15/0.20 TB m/s**, signed XY, standing/transitions and
the configured turn task; report physical units alongside normalized units.
Compare with native TB Paper under matched normalized commands. Previous WR2
policies are historical evidence on their original model, not a same-model
control. Keep their artifacts and report that dynamics changed.

Audit metrics from recorded trajectories before ranking: requested-direction
progress and instantaneous XY error, heading, falls/nonfinite counts,
same-foot stride/cadence, bilateral placement imbalance, force-qualified
support/landings, self-contact and root/shoulder motion. Cadence counts
same-foot landing intervals; it is not the combined left/right step rate.
Use the existing 1.5 TB-second warmup and per-episode aggregation. Reduced
rocking with reduced progression does not establish a better walking policy.

Review intermediate candidates as well as the automatic selector and final
checkpoint. Favor preserved forward response with longer, more even bilateral
steps and appropriate reference timing, supported by held-out evidence. Record
new training results in `CHANGELOG.md` only after user confirmation.

## Sources checked

- WR2 `wr2/tools/post_process.py`, `walking_env.py`, `paper_walk.py`,
  `paper_evaluation.py`, `train.py`, and the fresh/contact-3 and new CAD configs.
- Local `~/projects/toddlerbot`: current 2xc XML/`walk.gin`/ZMP reference;
  frozen Paper revision `a4f693d7cc4544f011dad23d6c353e752a6819ab`,
  `paper.gin`, `walk.gin` and `mjx_env.py` read directly from local Git.
- [ToddlerBot paper](https://arxiv.org/abs/2502.00893), including its emphasis
  on the digital twin and motor identification; [project](https://toddlerbot.github.io/).
- [Size normalization audit](wr2_training_size_audit_20261029.md),
  [fresh complete-recipe plan](wr2_larger_step_experiment_20261101.md), and
  [matched checkpoint/forward evaluation](wr2_contact3_forward_validation_20261031.md).
