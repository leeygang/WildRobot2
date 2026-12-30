# WR2 · Attended Rust walk and simulation comparison

**Positive pitch is forward.** The +8.86° result is the mean upper-torso
pitch over the randomized fixed-forward condition. The shoulder reference
is lower in front. The torso-mounted ICM measures orientation. It cannot
measure the center of mass, foot contact, or distance traveled.

This is a supported experiment with the v0.43.0 actor at +186,683,392
steps. Repeated simulated pushes caused 1,321 falls in 2,176 trials.
Use overhead fall arrest, a reachable physical power cutoff, and an
operator at the robot. Do not run unsupported. If WR2 moves unexpectedly,
loads the harness, loses communication, or release is uncertain, support the
robot and cut power immediately. SSH and software timers cannot guarantee
a safe stop. Do not automatically retry a powered trial.

## Run from Mac Terminal

**The fixture stroke starts automatically after a five-second countdown
if delivery is needed.** Start at the repository root with motor power **off**. Support WR2's
full weight, including both arms, and stop other controllers. Keep the
Pi and USB adapters connected. Use one command for the attended workflow.

```bash
bash scripts/qualify_rust_walk.sh --run
```

1. The Mac checks the deployment log and verifies the Pi's revision,
   binary, bundle manifest and standing pose over SSH. It reuses a
   matching installation. Otherwise it runs the [Linux PC build and tests](../../runtime/README.md#build-on-the-linux-pc-from-the-mac)
   and installs the verified ARM64 package on the Pi. If Linux is unreachable
   the command stops before deployment. No Rust executable runs on the Mac.
2. If delivery is required, inspect the buses with power off and suspend
   WR2 with both feet clear. Power the servos when supported. Preflight
   starts automatically. Review the targets during the countdown. Press
   Ctrl-C to cancel. Stay clear of the robot and keep the cutoff accessible.
3. Support the robot and **switch motor power off as soon as all 19
   releases are confirmed**. The Mac checks the report. Fit the overhead
   harness before powering the servos again. Walk preflight starts
   automatically. Type `WALK` only when ready for one walk. The Mac
   collects the traces and asks for observations.

**Startup can release a loaded joint before the test.** Support WR2
throughout startup. The Pi waits up to 120 seconds for power only while
all 19 configured IDs are silent. A reply on any bus starts a scan of
every ID. Like [ToddlerBot's port scan](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_mch.cpp#L24-L64),
it continues past missing IDs. The console lists per-bus counts and
warnings for individual servos.

If the scan is incomplete, the Pi runs the 1,500 diagnostic ticks without
motor writes. Existing torque may still be on. Cancel with Ctrl-C and cut
power before touching wiring. After diagnostics, the Pi discards those
readings and scans again with up to three retries. A recovered servo can
proceed in the same session. A complete scan checks identity, mode, travel,
position and torque state. The Pi then releases residual torque and verifies
torque off. Missing live feedback or unconfirmed release prevents arming.
The delivery countdown and separate `WALK` confirmation still apply.

The 1,500 read-only ticks are diagnostic for both delivery and walking.
Timing, sensor and inference findings appear as yellow warnings. The Pi
counts repeated findings and saves a null entry for an unavailable sample.
The Mac records these findings in the preflight section of the summary.
Earlier readings do not veto a valid live check. Cancellation, a stopped
hardware worker or an unexpected motor write still invalidates the run.
The Pi independently checks current feedback and safe targets before
enabling torque. The powered checks and release verification still apply.

The launcher reuses the latest matching delivery only if its report and
the Pi's calibration still match and all later walks passed, including
release and operator review. Failed, incomplete or unverified trials require
fresh delivery. If you changed wiring or replaced a servo without changing
the calibration file, run `--delivery` first. A cancellation or failure
ends the command. No powered trial is retried automatically.

## Isolating a silent servo bus

If the run stalls, support WR2 and cut motor power. From a second Mac
terminal at the repository root, capture the Pi state while the process
is still visible. This command never opens a servo port.

```bash
python3 scripts/diagnose_servo_buses.py --host-only
```

The Mac streams the current script to `wrdev.local` over SSH. No Pi
checkout update or Rust build is needed. The Pi records WR2 thread
waits, blocked serial drains, adapter mappings, port owners, USB topology,
Pi throttling flags and recent USB and power events from the kernel journal.
A worker in `tty_wait_until_sent` is waiting for the host to transmit data.
The USB adapter can still appear in `/dev/serial/by-id` in this state.
Cancel the launcher and wait for the old controller to exit. Keep motor
power off when reseating a USB cable.

The Pi writes each record to `results/runtime/servo_buses/scan_*.jsonl`
in its project directory. The Mac automatically saves a copy under the
same relative path, including failed scans. If the connection drops,
retrieve the latest Pi report from the Mac without running diagnostics again.

```bash
python3 scripts/diagnose_servo_buses.py --collect
```

To work directly in a Pi terminal, first make sure the Pi has the current
script. If needed, copy it from the Mac with
`scp scripts/diagnose_servo_buses.py leeygang@wrdev.local:projects/WildRobot2/scripts/`.
Then on the Pi run the following and use `--collect` on the Mac.

```bash
cd ~/projects/WildRobot2
.venv/bin/python scripts/diagnose_servo_buses.py --local --host-only
```

If the report shows a journal permission error, append `--sudo-journal`
to that Pi command. Only the filtered kernel log command uses sudo.
Missing tools and restricted reads are recorded alongside available data.

With the robot supported and other controllers stopped, run this from
the Mac to include unicast servo identity queries. It leaves torque
unchanged. On the Pi use `--local` without `--host-only`. If WR2 is running
or a port is busy, the report records the skip and no ports are opened.

```bash
python3 scripts/diagnose_servo_buses.py
```

Compare all three adapters in `results/runtime/servo_buses/`. First test
with motor power off. A USB-powered adapter can drain its output queue even
with the motors off. Missing servo replies are expected then. Repeat with
servos powered and WR2 suspended to check for 19 valid replies.

| Result | Meaning |
|---|---|
| `tx_stalled` | Linux still reports pending output after 20 ms. Check the adapter, USB lead, power and Pi port. Further requests on that port are skipped. |
| `no_reply` | The host queue emptied but no bytes arrived within 50 ms. With servo power on, check the shared servo supply, ground, data cable and board. |
| `invalid_reply` | Bytes arrived but did not contain a valid matching ID frame. |
| `late` | A valid reply arrived outside the Rust 8 ms receive window. |
| `ok` | The ID replied within the receive window. This does not test behavior under motor load. |

With motor power off, swap just the Pi USB sockets for the left and right
adapters. Keep the adapters connected to their own servo buses. WR2 follows
the USB serial numbers. If the failure moves with the socket, investigate
that port or hub. If it stays with the right adapter, try a known-good
data cable, then isolate the adapter and the servo-side wiring.

The Rust transport polls the Linux output queue for one 20 ms control
period. The previous [serialport flush](https://docs.rs/serialport/4.10.1/src/serialport/posix/tty.rs.html#561-578)
could block in `tcdrain` before the receive deadline began. Like
[ToddlerBot's Linux transport](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_sdk/port_handler_linux.cpp#L151-L159),
WR2 avoids a blocking drain. WR2 retains a queue check to timestamp host
write completion. If a diagnostic worker cannot exit within one second,
the Pi reports its name and prevents reopening the port or arming. This
join limit applies only to read-only workers from an incomplete startup scan.

## Individual commands and setup

The individual commands remain available for troubleshooting.
Use the checkout and local results from the reviewed run. The launcher pins
`results/validation/wr2_pitch10_phase_200m_review/best_bundle` by manifest
and uses `pitch_best_normal_1.npz` beside it. The Mac needs its WR2
`.venv` with NumPy, PyYAML and ONNX Runtime and key-based SSH to
`leeygang@wrdev.local`. New builds also need SSH access to the Linux PC
at `LINUX_PUBLIC_IP` and `LINUX_PUBLIC_PORT` (default 22).

### 1. Deploy with motor power off

```bash
python3 scripts/rust_linux.py
bash scripts/qualify_rust_walk.sh --deploy-linux
```

The Linux PC runs Rust tests, an offline preview, replay and Python/Rust
parity checks before cross-compiling. The expected supported replay
matches 240 policy steps across 965 ticks. The Mac packages the result in
`build/rust-linux`. The Pi verifies and installs it without opening any
devices. The separate `--deploy` command still offers an explicit Pi build.

### 2. Check command delivery on the fixture

With servo power off check the right elbow (ID 42) for clearance, binding
and heat. Secure the torso rigidly with both feet unloaded and support the
arms. Keep the cutoff accessible. Stop other controllers. Then power all
buses with torque off.

```bash
bash scripts/qualify_rust_walk.sh --delivery
```

Preflight starts automatically. The Pi prints the targets and counts down
five seconds before the [small 19-servo stroke](runtime.md#attended-rust-delivery-test-for-all-19-servos).
It requires an attended terminal. Press Ctrl-C to cancel.
The Pi keeps the displayed stroke direction when a fresh reading changes
by up to five units and the full stroke still fits the joint limits.
For example, a preview of 337 → 347 and a fresh reading of 338 give
338 → 348. If the change exceeds five units or the previewed stroke would
exceed a limit, the Pi keeps torque off, identifies the joint and
refreshes the preview and countdown. This does
not repeat preflight. The report includes `confirmation_feedback` and
`confirmation_warnings`. A cancellation before arming requires no release.

Wait for all 19 torque-off confirmations. Cut motor power before changing
the fixture. Review the independent Mac verification in
`results/runtime/rust_walk/delivery_*/traces/summary.json`. A failed
or missing delivery blocks the walk. Changing the calibration, binary
or actor requires new matching evidence.

### 3. One harness-supported walk

Fit the overhead harness with motor power off. It must catch the full body
through zeroing, knee flexion, a fall and release. Keep the limbs and feet
clear of obstructions, allow foot contact during the standing hold and
walking, and keep the harness slack during measured walking. Use level,
non-slip ground and a clear path. Measure the floor slope front to back.
Place a ruler along the path and record a side video that includes the feet
and harness. If possible include a visible time marker at walk onset.
Power the servos with torque off only after setup.

```bash
bash scripts/qualify_rust_walk.sh --walk
```

The Mac rechecks the most recent candidate delivery and starts the
30-second read-only preflight with inference running.
Press Enter to cancel, or type `WALK` to authorize **one** fixed trial.

| Stage | Duration | Action |
|---|---:|---|
| Zero | 5 s + 1 s | Hold measured positions on arming, ramp to calibrated zero and verify settling |
| Stand | 3 s + 3 s | Ramp to the saved 655/364 stance and verify position and gyro stability |
| Walk | 4.8 s | 240 ONNX steps at 50 Hz, 4.98 cm/s requested, 0.60 s phase period |
| Return | 0.5 s | Smoothly return from the last policy targets to the saved stance |
| Hold | 2 s | Measure final stability, then release all 19 servos |
| After release | 1 s | Record IMU only after verified release on a normal completion |

The Pi runs the full loop locally. The actor controls the twelve leg
joints. The waist and arms, including ID 42, hold home while walking.
Neck and head are outside this servo bus. There is no extra software tick
of action delay. Actual measured write and feedback times are recorded.
The return is scripted. This trial cannot validate a learned stop.
The dedicated trial checks the saved pose, IMU calibration, servo limits,
fresh feedback, voltage, temperature, torque, tilt and deadlines.
The general `timing.qualified` setting remains unchanged.

### Delivery timing during the attended walk

The 20 ms tick is the nominal schedule. **A delivery taking 40 ms
or longer produces one yellow warning per bus and sequence.** The Pi
checks live feedback while it waits for all three boards to finish the
current targets. It takes a fresh observation before advancing the
policy. A delay extends the trial by the time spent waiting beyond the
scheduled tick. The Pi never queues catch-up steps or resends the move.
This follows [ToddlerBot's all-controller wait](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_mch.cpp#L266-L284).

During the supported walk, a leg encoder older than 100 ms, an
upper-body encoder older than 250 ms or an IMU observation older than
50 ms produces a yellow warning. The Pi keeps checking the buses and
IMU, waits for fresh feedback and resumes at the same policy step.
It sends no new targets while waiting. Recovery does not reset the
100 ms command watchdog, which runs from the last submission.
For example, a stale encoder discovered 31 ms after submission leaves
at most 69 ms to recover and submit the next command.

If two tick starts are 100 ms apart, the supported walk warns and continues
when all three bus workers confirm the last command is still current and
feedback is fresh. The workers measure the watchdog from submission.
For instance, a command submitted 12 ms into a 101 ms tick interval is
89 ms old when the next tick starts.

The 25 ms cycle budget also produces a warning. The Pi can submit a late
command only while the IMU, encoders and health readings used to compute
it are valid. The first time the policy limits a requested angle or step
for each joint, the log shows both the requested and limited angles.
The fixture, startup checks and general runtime retain their own limits.
If a bus loses communication or torque release is unverified, support
WR2 and cut motor power. Inspect the bus before another powered trial.

### Voltage during supported motion

For attended Rust preflight, fixture delivery and walking, voltage is
diagnostic only. A low, high, unavailable or stale voltage reading cannot
by itself end the trial or fail the Mac assessment. The Pi reads each
servo's EEPROM voltage limits when available and never modifies them.
Preflight and delivery summaries report voltage ranges, counts of
distinct out-of-range samples and joints with missing or stale voltage.

During the powered walking trial, each sample outside 9.6–12.6 V or the
servo's reported EEPROM range produces a yellow warning once. The general
`wr2 run` command keeps its existing qualification checks. Actual torque
loss, overtemperature and communication faults still stop motion.

Check the supply and wiring if a warning recurs. A servo can lose torque
under load even when the voltage is inside its protection limits.

### What can stop a supported walk

The [controller](../../runtime/src/agent.rs) ends the motion loop before
it calls shutdown. On a fault, it requests release immediately instead of
trying to return to standing with unreliable feedback. The harness must
catch the robot if torque drops at any point. The limits below are from
the WR2 hardware configuration and walking bundle. Each controller tick
and the [delivery wait](../../runtime/src/robot/supported.rs) check live
feedback.

| Phase | What prevents progress |
|---|---|
| Before torque enable | Failed deployment or delivery evidence, missing calibration, invalid device ID or mode, unsafe travel, unverified initial torque-off, missing live feedback, a correction over five units, or cancellation at `WALK` |
| Zero and standing holds | Fewer than three fresh replies per joint, position errors above the settling limits, or gyro RMS over 0.10 rad/s in the last half-second |
| Any powered tick | Missing or invalid encoder, missing or stale temperature or torque status (5 s), temperature at or above 80°C, or unexpected loss of torque |
| IMU and posture | Invalid observations, IMU saturation, a gap over 50 ms in raw ICM acquisition that invalidates the orientation estimate, or combined torso tilt reaching 0.50 rad (28.65°) |
| Inference and commands | Invalid policy output, a target or step still unsafe after limiting, electrical travel violation or inputs expiring before submission |
| Workers and scheduling | A bus or IMU worker fault, serial I/O failure, invalid sequence, 100 ms command watchdog, stalled controller, failed or full logger, or operator interruption |
| After motion | Unconfirmed torque release, failed replay, incomplete traces or failed stability and physical checks prevent qualification. They cannot interrupt an earlier walking tick. |

Nominal voltage excursions and slow deliveries at 40 ms are diagnostic.
The 100 ms encoder limit uses the last successful reply for each servo.
The command watchdog uses the command's submission time. A successful
write does not refresh the encoder timestamp.

### 4. Review the evidence

After verified release, support WR2 and turn motor power off. Logs and the
automated summary save without input. Only a successful automated check
asks whether the feet alternated, the robot moved forward and the finish
was stable without harness support. A failed trial ends without prompts.

Each `results/runtime/rust_walk/walk_*` directory retains the following.

* `traces/walk.jsonl` contains stage and tick times, observations, actor
  history, actions, requested and limited targets, mapped encoder targets,
  measured positions and velocities, health, sample ages, misses and timing.
  A `delivery_warning` event records the affected bus, sequence and observed
  age. In `summary.json`, `delivery_warnings` reports the actual duration
  as `delivery_ms` when a completion exists. A null duration indicates
  an unresolved warning. Use these durations alongside position tracking
  and torso motion to evaluate the provisional 40 ms threshold.
* `summary.json` includes `walk_warnings` for delayed feedback, cycle
  overruns and limited requests. `voltage_warnings` records servo ID, joint, voltage
  in mV, limits and timestamp. `minimum_voltage_v` includes observations
  during delivery waits. `progress` distinguishes the 240 walking ticks
  from the 965 total ticks, including the return and final hold. An early
  stop leaves `complete` false. A watchdog expiry, overtemperature, torque
  loss, unsafe final command or worker failure produces a warning marked
  `motion_inhibited`. These warnings end powered motion. The Mac continues
  analysis and the walk stays unqualified. The Pi retains the original
  fault in `traces/walk.jsonl`. Other failures appear in `errors`.
  `last_completed_sequence` gives each bus's final completion. On a partial
  run, `analyzed_delivery_ticks` counts the initial commands completed by
  every bus and limits the tracking analysis in `encoders.csv`.
  `stop_from_walk_ms` measures elapsed time from the first walking tick.
  `shutdown_warnings` records missing torque-off confirmations separately
  from other `shutdown_errors`. A missing confirmation leaves
  `release_verified` false and prevents qualification even if all walking
  ticks finished. Keep WR2 supported and cut power immediately.
* `traces/capture.json` contains the native-rate IMU stream, calibrated
  torso acceleration, gyro and quaternion, each board's batch and per-joint
  host write completion times, and torque-off verification times.
  `bus.worker_fault` and `imu_fault` retain worker failures even when the
  controller first sees an interruption or the release check fails. A null
  write time means no write for that servo in that batch. A write completion
  is host evidence only. The encoders show physical response.
* `timeline.csv` compares signed pitch by control tick with the reviewed
  normal-tempo simulation at 20 ms command delay and 20 ms encoder lag.
  It also retains wall time. `summary.json` separates the initial pitch
  difference from the additional difference after motion starts.
  The matched nominal simulation averaged +8.92° over walk ticks 20–239.
  The +8.86° randomized result has a different averaging window.
* `encoders.csv` compares each distinct reply with the most recent
  completed host write preceding that reply. `imu.csv` retains the
  transition through release. Torque-off confirmation times bound what
  the host observed and do not give the exact mechanical release time.
* `walk_review.json` records physical observations separately. The local
  bundle, preflight, calibration, pose, checksums, replay and terminal
  logs support reanalysis. On a failure, keep the entire run, including
  partial files. Never interpret missing release evidence as torque off.

Recompute the automated summary without opening devices or prompting
for a new operator verdict with
`.venv/bin/python -m wr2.tools.assess_rust_walk results/runtime/rust_walk/<walk_directory>`.

The [ToddlerBot paper](https://arxiv.org/abs/2502.00893) and
[walk policy](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/policies/walk.py)
inform the fixed-period, local control design. WR2 scales the 0.06 m/s
reference by 0.830603. Its three HTD buses need asynchronous timestamped
writes and replies. The [Rust trial](../../runtime/src/robot/supported.rs)
uses the [existing WR2 walking schedule](../../wr2/tools/qualify_walk.py).
