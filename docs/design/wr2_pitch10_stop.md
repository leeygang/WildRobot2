# WR2 walking and stopping from 160M

## Launch on the Linux GPU

Use the checkout containing [v0.42.0](../../wr2/locomotion/configs/ppo_walking_pitch10_stop.yaml)
or the extracted training package. Start from the directory containing
`pyproject.toml`. The package includes the full Brax checkpoint.

```bash
cfg=wr2/locomotion/configs/ppo_walking_pitch10_stop.yaml
parent=results/wr2_walking/wr2_pitch10_20261227_194000_seed3/checkpoints/000160014336
uv run --locked --python 3.10 --extra training python -u -m wr2.locomotion.train \
  --config "$cfg" --restore-checkpoint "$parent"
```

The recipe requests **200 million additional transitions**, 1,024 parallel
environments and 16 evaluations, including step zero. Leave the checkpoint
argument in place. Omitting it starts fresh. The trainer restores the
actor, critic and normalization state, starts a new Adam optimizer and
counts steps from zero. It writes to a new timestamped
`results/wr2_walking/wr2_pitch10_stop_from160m_*` directory.

The initial CPU stages build the inverse kinematics table and check foot
geometry. The controller runs at 50 Hz with a 0.60 s phase period. Check
that the log shows a GPU, the intended restore directory, 1,005 actor
inputs, 1,521 critic inputs and 12 actions. To test the restore separately,
append `--smoke --smoke-steps 128` to the command. The full training
command needs a GPU.

## Experiment

The parent uses the saved hip targets of 655/364 and a +10° moving torso
reference. Its forward gait was promising at the trained tempo, but it
kept alternating support at zero command. A supported hardware trial can
hide this behavior because the controller switches off the actor for the
return to standing.

1. **Keep speed horizontal.** The [trainer](../../wr2/locomotion/walking_env.py)
   and [evaluator](../../wr2/locomotion/paper_evaluation.py) now share a
   yaw-only command frame for reference XY tracking. Previously the pitched
   reference projected vertical motion into forward velocity. The full
   quaternion still governs posture. The correction applies to recipes
   with `reference_frame_xy_tracking` enabled. Use revision `cc5b778`
   to reproduce the original pitch10 training reward.
2. **Strengthen the existing standing objective.** The [ToddlerBot Paper
   recipe](https://arxiv.org/abs/2502.00893) uses weights 5, 5, 1 and 1
   for horizontal velocity, leg imitation, foot contact and stand-still.
   WR2 previously used 15, 15, 3 and 1. This experiment uses 15, 15, 3
   and 3. The [standing penalty](../../wr2/locomotion/paper_rewards.py)
   acts within the existing command dead zone. It penalizes leg deviation
   from the saved posture. There is no scripted stop during evaluation.
3. **Keep the comparison controlled.** Input history, actor output mapping,
   gait timing, 0.830603 scale, domain randomization, optimizer settings
   and training seed 3 match the parent. The two training changes run
   together. For a frame-only control, use the same parent and updated
   code with `ppo_walking_pitch10.yaml`, then evaluate both checkpoints
   under the new benchmark. The legacy recipe retains its original selector.

## Checkpoint selection

The new `paper_walk_stop` option adds fixed forward and walk/stop tests at
0.06 ToddlerBot m/s, or 4.98 cm/s on WR2, to the original 15 conditions.
Each suite has 17 × 128 = 2,176 episodes. The no-push suite selects candidates.
Push tests are reported separately. Compare rates across suites of different
sizes. The ranking metric remains the original ten-command mean horizontal
velocity error in the requested heading frame.

These are provisional screening criteria for this experiment.

| Check | Candidate requirement |
|---|---|
| Suite completeness and stability | All 17 conditions, finite results and at most 1% falls |
| Fixed 4.98 cm/s command | At least 2.49 cm/s mean forward speed and positive mean pitch |
| Mean absolute heading error | At most 0.10 rad (5.73°) on both the original ten-command average and the 4.98 cm/s condition |
| Both feet loaded | More than half the samples in the standing condition and in each settled transition condition |
| Residual horizontal speed | At most 2.08 cm/s in standing and in each settled transition condition |

The speed checks use half the requested forward speed and half the slowest
standard command, respectively. The heading bound separates the earlier
straight-walking candidates from larger steering errors. The support
check rejects sustained stepping in place. These thresholds govern
checkpoint selection only. They do not establish hardware readiness.

The new `settled` group excludes the initial stance and the first
21 ticks (0.42 s) after each stop. At the standard WR2 horizon this leaves
207 ticks across two stops per complete transition episode. Read
`groups.stop` separately to assess the immediate response. The actor
remains in control throughout.

## Review the output

* Check `paper_evaluation_history.jsonl` for `eligible`,
  `selection_failures`, falls, heading, pitch, double support and residual
  speed. Step zero is the parent baseline. Preserve all intermediate
  checkpoints, including candidates with good forward tracking.
* If a trained checkpoint passes, the lowest eligible XY error wins.
  Compare `paper_confirmation_22102.json` with
  `paper_initial_confirmation_22102.json` and their `paper_push_`
  counterparts. Check whether it beats the parent on independent draws.
* If none passes, the trainer keeps the checkpoints and writes
  `paper_final_confirmation_22102.json` and
  `paper_push_final_confirmation_22102.json` for diagnosis. There is
  no `best_params` in this case.

Before considering any hardware change, separately evaluate the supported
start and return at the trained tempo with recorded feedback delays.
The runtime's half-tempo option changes the policy history and gait period.
Training does not change any runtime defaults or authorize motion.
