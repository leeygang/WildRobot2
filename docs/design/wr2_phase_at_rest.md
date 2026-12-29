# WR2 walking with a neutral phase signal at rest

The candidate is the final checkpoint from the [walk/stop continuation](wr2_pitch10_stop.md)
with a change to its **observations**. Keep the original checkpoint and bundle.
The new convention passes the simulation screen without pushes. Push recovery
and the transfer of torso pitch to hardware remain open.

## What changes

[ToddlerBot](https://arxiv.org/abs/2502.00893) supplies a clock to its walking
policy. Both the local Paper reference (`walk_zmp_ref.py`, b52001c) and
[WalkPolicy](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/policies/walk.py)
compute sine and cosine from time even at rest. The earlier WildRobot project
(`training/envs/wildrobot_env.py`, 02ae55e) switches the foot-height reward
when standing. WR2 already rewards standing still. The original signal still
produced alternating foot contacts after 200M additional training steps.

WR2's experimental `wr2_paper_euler_v2` layout supplies **[0, 0]** in the two
actor phase slots when the norm of the physical forward, lateral and yaw
command is below 1e-6. This pair lies outside the moving clock's unit circle.
The clock advances continuously. Pure turns keep the normal phase. The
critic retains the clock, and each of the 15 history frames retains what
the actor saw. The [evaluator](../../wr2/locomotion/paper_evaluation.py)
updates the newest frame on the first tick of a new command. The
[Python](../../wr2/policies/walk.py) and [Rust](../../runtime/src/policy.rs)
runners select the convention from the bundle. Legacy recipes and v1 bundles
keep their original behavior. Older runtimes reject v2.

## Paired comparison before further training

Both layouts used the same weights. Seed 72102 used 128 randomized episodes
per condition, sensor noise, one tick of action delay and 50 Hz control.
All 17 conditions ran under v2. The six conditions containing rest and
the fixed 4.98 cm/s control ran again under v1. The control matched exactly
per episode. Ten continuous-motion rows are shared because the phase input
is identical at every tick. This procedure was repeated with pushes.

| Test without pushes | Original v1 | Neutral v2 |
|---|---:|---:|
| Falls across 17 conditions | 0 / 2,176 | 0 / 2,176 |
| Lowest mean double support across standing and five settled conditions | 26.96% | 82.83% |
| Highest mean residual horizontal speed in those conditions | 2.42 cm/s | 1.57 cm/s |
| Double support after stopping from 4.98 cm/s | 26.96% | 91.70% |
| Residual speed after stopping from 4.98 cm/s | 2.31 cm/s | 1.16 cm/s |
| Fixed 4.98 cm/s command, measured speed | 4.03 cm/s | 4.03 cm/s |
| Fixed 4.98 cm/s command, torso pitch | +15.40° | +15.40° |

The [unchanged selection checks](wr2_pitch10_stop.md#checkpoint-selection)
require over 50% double support and at most 2.08 cm/s residual speed. Each
transition episode includes 207 settled ticks across two stops, excluding
the first 0.42 s after each stop. The WR2 speed and time scale is 0.830603.
The phase period is 0.60 s.

* **Pushes.** With the scaled ToddlerBot disturbances, falls changed from
  668 to 644 out of 2,176. Among the six affected conditions the counts
  were 209 and 185 out of 768. The difference on those six conditions was
  −3.13 percentage points (95% paired bootstrap interval −6.38 to −0.26,
  20,000 draws over 128 model/reset indices kept together across conditions).
  Both variants fail the push screen.
* **Restart and turn tradeoffs.** Seed 82102 used seven schedules of 64
  episodes each. Both variants had zero falls. All 384 turns per variant
  had the requested sign. Mean forward speed in the first second of the
  straight restart fell from 3.16 to 2.59 cm/s. For the largest right turn,
  v2 turned 120.53° of 137.41° requested. Mean absolute heading error during
  subsequent forward travel increased from 5.98° to 10.23°.
* **Slow ONNX restarts.** In nominal MJX simulations with 20 ms command
  delay, each actor walked for 4.8 s, received zero for 6 s, then restarted
  for 3.6 s. Both tempos and three speeds (2.08, 4.15 and 4.98 cm/s)
  gave identical trajectories before the stop. The slowest command is
  below the active training range. In the final five seconds of each stop,
  v2 kept both feet loaded throughout and had zero new landings. At half
  tempo and 4.15 cm/s, mean forward speed after restarting fell from
  1.76 to 0.39 cm/s. Retest slow starts before using half tempo.
* **Supported trial simulation.** From the saved 655/364 pose, the ONNX
  runner completed all 365 ticks at both tempos with command delay and
  encoder lag of 0/0, 20/20, 40/40 and 60/40 ms in nominal MJX physics.
  Starting pitch was +13.50°. Mean pitch over walking ticks 20–239 was
  +15.64° to +16.08° at normal tempo and +16.38° to +17.04° at half tempo.
  The [older hardware trial](wr2_walking_pitch_20261228.md) used different
  weights and started near +8.54°. Measure the same checkpoint and timing
  on hardware before inferring an IMU offset or changing the +10° target.
  The [supported trial](../../wr2/tools/qualify_walk.py) runs a nonzero
  command and then a scripted return. It cannot validate learned stopping.

## Continue on the Linux GPU

Use the [launcher](../../scripts/train_pitch10_phase.sh) in a checkout with
the original results, or extract the self-contained training archive on Linux.
The archive includes the standing pose and Brax checkpoint at step 200,017,920.
It runs independently of an existing checkout.

```bash
tar -xzf wr2-phase-linux.tar.gz
cd wr2-phase-linux
bash scripts/train_pitch10_phase.sh
```

The [v0.43.0 recipe](../../wr2/locomotion/configs/ppo_walking_pitch10_phase.yaml)
keeps the parent reward, action mapping, optimizer settings and seed.
Append `--smoke --smoke-steps 128` for a restore check. The full command
restores actor, critic and normalization state with a fresh optimizer.
It requests another 200M transitions, 1,024 environments and 16 evaluations,
including the initial checkpoint. The trainer creates a new
`results/wr2_walking/wr2_pitch10_phase_*_seed3` directory.

## Compare starts and stops

Use the step-zero evaluation as the baseline with the new input convention.
In `paper_evaluation_history.jsonl`, compare `forward_006_restart_1s_velocity_m_s`
and `forward_006_restart_1s_episodes` alongside the standing and stopping
metrics for each checkpoint. This measures signed forward speed along the
desired heading on ticks 498–547 of the 4.98 cm/s transition test. Only
episodes completing all 50 ticks contribute. Falls remain in the full
episode counts. The restart measurement leaves checkpoint selection unchanged.

Check the chosen candidate against step zero on held-out seed 22102.
Review `paper_push_evaluation_history.jsonl` separately. The training
recipe keeps simulated pushes off. The push benchmark uses the scaled
ToddlerBot disturbances. Keep the parent if tracking or stopping regresses,
and check half-tempo restarts and yaw-only turns before deployment.

## Export for offline comparison

For an existing v1 training run, use a separate output directory and the
explicit override below. Only the contract and manifest change. New v2
runs select the correct layout from the training config automatically.

```bash
run=results/wr2_walking/wr2_pitch10_stop_from160m_20261228_131150_seed3
uv run --locked --extra training --extra export python -m wr2.tools.export_policy \
  --run-dir "$run" --checkpoint "$run/params" --zero-phase-at-rest \
  --output results/runtime/wr2_phase_at_rest
```

Use the [offline replay checks](../../runtime/README.md#build-and-test-on-a-development-machine)
with each bundle. Keep the existing hardware policy until qualified.
