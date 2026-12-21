# Walking policy after the ICM-45686 CAD update

The [completed 200M continuation review](wr2_imu_continuation_result_20261221.md)
recommends the restored `initial_params` for general walking.

**Keep the +40M forward walking policy as the baseline.** The mount change
alone requires no policy input changes. To adapt to the revised dynamics and
produce a run tied to this robot description, continue PPO from +40M and
compare the retained checkpoints with the unchanged policy on the same robot.
The [previous review](wr2_cad_continuation_result_20261128.md) picked +53M
for aggregate XY tracking and +40M for forward walking. A fresh run would
answer a separate question about initialization.

## What changed

The **CAD assembly** is the Onshape design. Its **raw export** feeds
`wr2.tools.post_process`, which builds the **MuJoCo robot description**
(`wr2.xml`) and its **MJX training variant** (`wr2_mjx.xml`). PPO learns
the **walking policy**. A **checkpoint** stores training parameters, and
an **ONNX bundle** packages the actor and runtime contract for deployment.

| Measured quantity | Previous | New |
|---|---:|---:|
| IMU site in torso coordinates (mm) | (23, 0.261, 89.62) | (−22.547, 0, 79.62) |
| Site quaternion (w, x, y, z) | (0.5, −0.5, 0.5, −0.5) | (1, 0, 0, 0) |
| Torso mass (kg) | 0.375793 | 0.370151 |
| Total mass (kg) | 1.977342 | 1.971700 |
| Grounded reference center of mass height (mm) | 205.460 | 204.987 |
| Speed and time scale relative to ToddlerBot | 0.830603 | 0.829647 |

Torso inertia changed and the head pivot shifted 0.2 mm in X and −0.1 mm
in Z. Actuator order, grounded joint pose, joint axes and collision geometry
agree to numerical precision. The scale is the square root of the height
ratio to the frozen ToddlerBot Paper reference (297.811 mm). Keep the saved
0.830603 scale for this comparison to preserve the policy's command, velocity
and time conventions. The difference is 0.12%. Keep the 20 ms tick, 0.60 s
gait and existing rewards and noise.

The [v0.40.0 configuration](../../wr2/locomotion/configs/ppo_walking_cad20261220.yaml)
changes only the foot support threshold among the training parameters.
The old 0.588814 N failed the body-weight normalization test after import.
ToddlerBot Paper sums each foot's vertical contact forces and compares the
sum with 1 N (`mjx_env.py` and `mjx_config.py` at `a4f693d7`). Scaling by
the new mass ratio gives 1 N × 1.97170012 / 3.358176486 = **0.587134 N**.

WR2 [training](../../wr2/locomotion/walking_env.py) uses the torso quaternion
and local angular velocity in `_kinematic_observation` and `_paper_observation`.
The MJX build removes the sensor block. The [runtime](../../wr2/policies/walk.py)
reconstructs the same gyro, Euler and heading features. This follows
[ToddlerBot Paper](https://arxiv.org/abs/2502.00893), checked against local
revision `a4f693d7`, `toddlerbot/locomotion/mjx_env.py` lines 896–913 and
`toddlerbot/sensing/IMU.py`. WR2 adds heading feedback. The actor still
receives 67 × 15 values and outputs 12 leg residuals.

## Paired simulation check

The pre-import CPU comparison used the saved v0.39.0 configuration and
unchanged weights for both descriptions. Each row uses 12 randomized no-push
episodes per command, seed 22102, 831 ticks and a 1.5 ToddlerBot-second warmup.
Progress projects root
displacement onto the initial heading and divides by elapsed time. Speeds
below are physical WR2 m/s. Heading is the mean absolute error over time.

| Policy and description | Target 0.0831 | Target 0.1246 | Target 0.1661 | Heading | Falls |
|---|---:|---:|---:|---:|---:|
| +40M previous | 0.08140 | 0.12353 | 0.15603 | 4.65° | 0/36 |
| +40M new | 0.08149 | 0.12374 | 0.15640 | 4.75° | 0/36 |
| +53M previous | 0.08854 | 0.12738 | 0.15213 | 5.73° | 0/36 |
| +53M new | 0.08884 | 0.12753 | 0.15253 | 5.72° | 0/36 |

All episodes finished with finite values. The small screen covers steady
forward commands only. It does not establish robustness to pushes, turning
or physical sensor errors. Both new standing checks and all 227 XY/turn
reference geometry checks passed. Simulated site-to-torso conversion recovered
gyro within 1.1e−7 rad/s per axis across 100 random poses and rates per mount.

With the committed v0.40.0 configuration, the +40M checkpoint passed the
227-command geometry check and 20-step MJX smoke test without conversion.
A separate 64-transition CPU PPO test using only the standing reference row
restored the parent parameters exactly, changed the actor, kept parameters
and metrics finite, and reloaded the saved checkpoint exactly. These checks
verify the training path. The full 200M GPU run is a separate step.
Local audit artifacts are under `results/imu_cad_20261220/`.

## Reproduce and continue

The generated descriptions, meshes and nominal ICM mount are committed.
The parent Orbax directory lives under Git-ignored `results/`. Use the
original GPU checkout or copy the complete directory to the same relative
path. From the updated repository root on the GPU machine, verify the
checkpoint, description and JAX backend before starting.

```bash
cfg=wr2/locomotion/configs/ppo_walking_cad20261220.yaml
parent=results/wr2_walking/wr2_cad20261127_contact3_continue_seed3/checkpoints/000040003584
ls "$parent/_METADATA" &&
echo 'a5d0ce39f9a0a175b84b4aef680ccd6ef94e275767fa54535b7e5320a47830ec  wr2/descriptions/wr2/wr2_mjx.xml' | sha256sum -c - &&
uv sync --locked --python 3.10 --extra training &&
uv run --no-sync python -c 'import jax; print(jax.devices("gpu"))' &&
uv run --no-sync python -m wr2.locomotion.train \
  --config "$cfg" --restore-checkpoint "$parent" --smoke
```

After a successful restore with 1005 actor inputs, 1521 critic inputs and
12 actions, start the full run in the same shell. The YAML
selects the recipe. The installed MJX description selects the dynamics.
For this export the raw XML SHA-256 starts with `9bc291c8250d` and the
generated MJX SHA-256 starts with `a5d0ce39f9a0`.

```bash
uv run --no-sync python -m wr2.locomotion.train \
  --config "$cfg" --restore-checkpoint "$parent" \
  --num-timesteps 200000000 --num-evals 16 \
  --run-id wr2_cad20261220_from40m_seed3
```

The [trainer](../../wr2/locomotion/train.py) restarts Adam and the step
counter. Keep `initial_params` and all intermediate checkpoints. Use seed
12102 for selection and review the 128-episode-per-condition confirmation
on 22102 for the initial and selected policies. Check progress, heading,
falls, foot placement and cadence alongside XY tracking and push recovery.
Evaluate any separately chosen forward checkpoint on the same conditions.
The final weights have no automatic priority.

## Deployment

I verified that the [exporter](../../wr2/tools/export_policy.py) rejects
the old run against the new MJX hash and the [loader](../../wr2/policies/bundle.py)
rejects the old ONNX bundle. Export the evaluated parameters from the new
run, including `initial_params` if the unchanged policy wins. Preserve the
recorded hashes and verify ONNX parity using the [runtime procedure](runtime.md).

An identity CAD site describes the nominal frame. Measure the installed
chip axes independently. [ICM calibration](../hardware/icm45686_runtime.md)
maps corrected gyro and acceleration into the torso before fusion. A new
lever arm changes acceleration during rotation and can affect fused tilt.
Check dynamic tilt, yaw drift and observation age under load, then repeat
read-only timing qualification before supported trials.
