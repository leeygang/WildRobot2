# Latest CAD import and walking retraining — 2026-11-27

## Import status

**The supplied export is incomplete; the latest model has not been imported.**
The import now rejects it before changing any canonical XML or mesh asset.
The previous complete training model remains installed.

XML inspection, rather than historical documentation, gives:

| Contract | Previous complete WR2 export/training | Supplied latest export |
|---|---:|---:|
| Free joints | 1 | 13 |
| Hinges | 22 | 10 |
| Actuators | 21 | 9 |
| Articulated leg joints | 12 | 0 |
| Foot visual mesh | present | absent |
| Bodies with placeholder mass/inertia | 0 | 6 |
| Sum of explicit body masses | 2.058328 kg | 1.645883 kg |

The latter mass is for an incomplete assembly and is not the updated robot's
mass. `foot`, `foot_2`, both lower-leg links and both hip-pitch links have
`1e-9` kg/inertia placeholders. The legs are disconnected world bodies.
All STL files actually referenced by the new XML exist. The exporter config
is unchanged and its ignore rules affect collision geometry, not visuals.
The follow-up live Onshape/API investigation confirms the cause below.

Follow the rollback recovery below, then re-export the complete robot into
`wr2/descriptions/wr2/onshape_export`.
Post-processing cannot infer missing joint frames, ranges or inertias from
this file. It must not splice the previous legs into the updated torso.

Audited hashes:

- Supplied raw XML: `163b85ff6a1d6ab362da26ceb428fb19e7e96bcfa51273de35ea29d86277a4ee`.
- Previous training MJX XML: `741d1e613d487b34073a10fbc0365906c3364914f37e70a394c45bf1e1a696c0`.

The rejected real import preserves every file hash in the description,
including the user's raw export. An isolated rebuild of the previous complete
export reproduces all four generated XML files byte for byte and passes both
two-second standing/contact checks. The audit is retained locally at
`results/model_import_20261127/import_audit.json`.

## Confirmed cause and recovery

The source [Part Studio](https://cad.onshape.com/documents/0aff2ee80b9805c46c366c15/w/0fb8e32485c40ba634810d72/e/63872e5423a1bf8daa955958)
is rolled back after **Extrude 2**, before **Mirror 1**. At captured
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

The existing config's `s=0.8240547565`, reference root `0.279260761 m`,
0.60 s cycle, 33.953 mm swing, 824-tick episode and 0.612930 N contact
threshold belong to the previous model. Revalidate or recompute them after
import; they are not measurements of this new export. The reference cache
includes model geometry/mass, but YAML height and normalization values remain
explicit and need review after a CAD change.

Current local TB 2xc also compiles with one free base. Its model has
3.453630 kg mass, 0.310053 m home root and 0.282244 m home CoM height
(XML hash `bb5c58be5988322ddb721bb7b4494d89ceddca4f735e3a71e2327cb54376cc10`).
Those values differ from the frozen TB Paper comparator used by the previous
WR2 runs; do not mix their geometry or normalization in an experiment.

## First retraining run

Start **fresh for 200M transitions**, seed 3, with 16 evaluations including
initial parameters, retaining every learned checkpoint and best/final policies.
Use `ppo_walking_contact3_fresh.yaml` as the preparation template, refreshing
only values justified by the corrected geometry/size measurements. Give the
run a unique model-specific ID and record its effective config and model hash.
Do not restore an older model's checkpoint even if its tensor shapes match.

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

After the corrected import, config refresh, validation and deployment of the
local preparation commit, the GPU command is:

```bash
uv run --locked --python 3.10 --extra training python -m wr2.locomotion.train \
  --config wr2/locomotion/configs/ppo_walking_contact3_fresh.yaml \
  --num-timesteps 200000000 --num-evals 16 \
  --run-id wr2_cad20261127_contact3_fresh_seed3
```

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
  `paper_evaluation.py`, `train.py`, and `ppo_walking_contact3_fresh.yaml`.
- Local `~/projects/toddlerbot`: current 2xc XML/`walk.gin`/ZMP reference;
  frozen Paper revision `a4f693d7cc4544f011dad23d6c353e752a6819ab`,
  `paper.gin`, `walk.gin` and `mjx_env.py` read directly from local Git.
- [ToddlerBot paper](https://arxiv.org/abs/2502.00893), including its emphasis
  on the digital twin and motor identification; [project](https://toddlerbot.github.io/).
- [Size normalization audit](wr2_training_size_audit_20261029.md),
  [fresh complete-recipe plan](wr2_larger_step_experiment_20261101.md), and
  [matched checkpoint/forward evaluation](wr2_contact3_forward_validation_20261031.md).
