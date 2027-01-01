# WR2 v0.44.0 recovery training

Train the existing actor to use its recent joint and IMU history to resume
walking after a disturbance. The [hardware comparison](wr2_com_validation_20261231.md)
found that WR2 crossed vertical 0.542 s into the walk. Moving simulated
mass rearward reduced recovery margin. The exact cause of the hardware fall
remains open. This experiment tests several mismatches together and cannot
attribute improvement to a single change.

## Launch on the Linux GPU

In a checkout with the reviewed parent checkpoint, run
`bash scripts/train_recovery.sh`. Alternatively, use the training archive
on a Linux machine with a CUDA 12 compatible NVIDIA driver and `uv`.

```bash
tar -xzf wr2-recovery-linux.tar.gz
cd wr2-recovery-linux
sha256sum --check --quiet SHA256SUMS
bash scripts/train_recovery.sh
```

Append `--smoke --smoke-steps 128` to the launcher for a short restore and
MJX check. The launcher uses the locked training dependencies and defaults
to Python 3.10. The full run requires a JAX GPU. Each run writes to a new
`results/wr2_walking/wr2_recovery_*_seed3` directory.

The [launcher](../../scripts/train_recovery.sh) loads the reviewed
[v0.43.0](wr2_phase_at_rest.md) checkpoint at **+186,683,392** from
`wr2_pitch10_phase_20261228_232257_seed3/checkpoints/000186683392`.
It restores the actor, critic and normalizer and starts a new Adam optimizer
and step counter. The [recipe](../../wr2/locomotion/configs/ppo_walking_recovery.yaml)
requests another 200 million transitions, 1,024 environments and 16 evaluations
including step zero. Keep all intermediate checkpoints. The actor still
uses 15 frames of 67 inputs and commands 12 leg joints. The critic still has
1,521 inputs. The +10° walking reference, saved stance, neutral clock at
rest, 0.60 s gait period, 50 Hz controller and one-tick action delay carry
over from the parent. Nothing here deploys or moves WR2.

## What the policy learns

* **Dynamics.** The measured 2.340 kg sets the nominal mass. Scale link
  masses and central inertias proportionally from 1.9717 kg, then keep the
  parent's independent 0.8–1.2 link scaling. Move the torso inertial center
  along local X by −40 to +20 mm at fixed central inertia. The torso is
  18.8% of nominal mass, so this corresponds to about −7.5 to +3.8 mm
  whole-body shift along that axis. These are experimental bounds. The
  [randomizer](../../wr2/locomotion/domain_randomization.py) refreshes
  MuJoCo constants and both MJX and Brax mass and position fields. The
  contact threshold is 0.697 N, scaled by 2.340 / 3.358 from ToddlerBot's 1 N.
* **Initial conditions and sensing.** Randomize pitch by ±3° and roll by
  ±2°, grounding the lowest sole corner. Simulate an independent encoder
  age from 0 to 20 ms per joint and tick by interpolating the actor's
  position and velocity channels. Preserve current IMU timing and true
  critic state. The observed 50–80 ms tracking shifts also include motor
  response, so adding all of that as sensor delay would double count it.
* **Disturbances.** In each 125-tick command window, 25% of draws have
  no push. Half the remaining draws push backward along the reference
  heading, and the rest sample all horizontal directions. Start on ticks
  15–44 (0.30–0.88 s), covering one gait cycle. Apply a torso force for
  four ticks (80 ms). Its upper bound grows from 1.375 to 5.5 N over
  97,656 steps per environment, about 100M transitions at the default
  batch size. Sample 25–100% of the current bound. The maximum impulse
  of 0.44 N·s corresponds to 0.188 m/s for an unconstrained 2.34 kg mass.
* **Feedback.** For one cycle after a nonzero push, halve the leg pose
  penalty to permit corrective foot placement. Add five times the product
  of the existing torso orientation and horizontal velocity tracking
  rewards before timestep scaling. The actor sees the consequences through
  its usual sensors. It gets no force, mass, recovery flag or CoM input.

[ToddlerBot](https://arxiv.org/abs/2502.00893) guides the PPO and reward
design. Its [training code](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/locomotion/train_mjx.py)
refreshes model constants after mass variation. Its
[environment](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/locomotion/mjx_env.py)
applies finite horizontal forces to the torso or another body. The earlier
WildRobot project also samples timed pushes in `training/envs/disturbance.py`.
WR2's parent disabled training pushes. The [new schedule](../../wr2/locomotion/recovery.py)
emphasizes early rearward disturbances because of the recorded first second.
It retains WR2's 0.830603 speed scale and matches the measured control period.

## Select and confirm

The [evaluator](../../wr2/locomotion/paper_evaluation.py) keeps the
[17 walk and stop checks](wr2_pitch10_stop.md#checkpoint-selection).
For each checkpoint it also runs 128 matched pairs on level ground with
the same randomized models, initial conditions, noise and 4.98 cm/s
command. One trial per pair receives an early rearward force. The other
gets zero force. The 30 possible onset ticks are distributed across the batch.

Success requires finishing 240 ticks (4.8 s) within the height limits and
below 0.50 rad of torso tilt, with mean forward speed along the initial
heading of at least 2.49 cm/s over the last 60 ticks (1.2 s). A fall
counts as failure even if the episode had positive speed earlier. This
measures forward progress. Foot contact and heading still need review.

| Parent, seed 12102 on CPU | Completed | Met forward speed criterion |
|---|---:|---:|
| No push | 128/128 | 128/128 |
| 5.75 N for 80 ms | 113/128 | 113/128 |

Use the run's own step-zero result for comparisons across backends.

1. Review `paper_evaluation_history.jsonl` for ordinary walk/stop eligibility,
   `control_success_count` and `recovered_count`. Among eligible checkpoints,
   prefer more recoveries at 5.75 N. Break ties by lower reference-frame
   XY error on the original ten commands. See `paper_evaluations/` for
   individual outcomes, onset ticks and final speeds.
2. Check `best_checkpoint.json` and compare `paper_confirmation_22102.json`
   against `paper_initial_confirmation_22102.json`. These use new randomized
   draws and a stronger 6.5 N pulse. Require an improvement over the parent
   on held-out recovery while preserving ordinary progress, heading,
   stopping and restart performance. If no candidate qualifies, the trainer
   writes a final diagnostic report and leaves the best checkpoint unset.
3. Review `paper_push_evaluation_history.jsonl` separately. It retains the
   earlier velocity-impulse benchmark. Check turns, foot clearance and
   the first-second pitch trace before considering deployment. Simulation
   cannot establish the reliability of the physical USB connection.
