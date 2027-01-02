# WR2 · Attended Rust walk and simulation comparison

**Positive pitch is forward.** The +9.38° result is the mean upper-torso
pitch over the randomized fixed-forward condition. The shoulder reference
is lower in front. The torso-mounted ICM measures orientation. It cannot
measure the center of mass, foot contact, or distance traveled.

This is a supported experiment with the v0.44.0 actor at +120,010,752
steps. This [checkpoint](../../results/validation/wr2_recovery_200m_review/review.md)
had the best simulated sole clearance of the four candidates tested.
It recovered from 95 of 120 single backward pushes on seed 32102.
Repeated simulated velocity disturbances caused 1,321 height failures
in 2,176 trials on seed 12102.
Use overhead fall arrest, a reachable physical power cutoff, and an
operator at the robot. Do not run unsupported. If WR2 moves unexpectedly,
loads the harness, loses communication, or release is uncertain, support the
robot and cut power immediately. SSH and software timers cannot guarantee
a safe stop. Do not automatically retry a powered trial.

## Run from Mac Terminal

Fit the overhead harness and clear the full range of motion before
switching on servo power. Stop other controllers. Start with **servo
power ON and torque OFF**. Leave the Pi, USB adapters and servos powered
through the trial. Keep the physical cutoff within reach.

```bash
bash scripts/qualify_rust_walk.sh --run
```

1. **Build and deploy.** The Mac reuses a verified installation if the
   revision, binary, actor and standing pose still match. Otherwise it runs
   the [Linux build and tests](../../runtime/README.md#build-on-the-linux-pc-from-the-mac)
   and installs the ARM64 package. Type `WALK` in the same terminal when
   ready. Enter cancels before the Pi opens the robot devices.
2. **Move to zero.** Keep the torso supported and still while the IMU
   starts. The Pi reads the current servo positions and checks ID, mode,
   travel and torque. Startup can release residual torque. The Pi enables
   torque at the measured pose, then moves all 19 servos to calibrated zero.
3. **Move to standing.** WR2 ramps to the saved standing pose and checks
   settling. Allow foot contact and keep the harness ready to catch a fall.
4. **Walk.** The actor runs for 240 ticks. WR2 then returns to standing,
   holds and releases torque. The Mac collects the traces for review.

The walk has no fixture stroke, delivery-report dependency, 30-second
diagnostic recording or power cycle. The live checks use current hardware
feedback. If the first survey fails, the Pi checks all three open ports up
to four more times before starting any polling workers. It skips identity
requests while earlier output is pending. One complete scan must pass
before the Pi can release residual torque or start motion. An unresolved
scan leaves `arm_requested` false. The report keeps the last scan's
`startup_findings` even if closing the ports also times out. The separate
`--delivery` command still runs the suspended fixture test when requested.

### Initial hold before zeroing

When the operator confirms `WALK`, the Pi checks fresh encoder feedback
against each servo's installed travel limits. The initial hold uses
the measured encoder positions exactly. A starting position outside the
model range is normal and silent. During the first five seconds, each
target moves toward calibrated zero in encoder units. For example, ID 23
starting at 542 holds 542, passes through 534 halfway and finishes at 525.
This does not require manually aligning the knee before startup.

Only this path to zero can use positions outside the model range. The
servo travel, freshness and speed checks still apply. Normal model limits
apply during the zero hold, standing ramp, walk and return.

The start record in `walk.jsonl` includes the measured `initial_position_units`
and the `zero_start_units` used for the 250-tick trajectory. The Mac
checks both against the actual arming request. In `capture.json`, `arm_requested` becomes
true when the bus workers receive the initial hold, including partial
arming failures. When false, there is no post-motion release to verify.

## Reviewing a USB stall

Each `--run` or `--walk` collects USB evidence automatically. Open
`results/runtime/rust_walk/walk_*/summary.json` on the Mac and look for
`usb`. Compare the Pi's power flags before and after the test. A previous
undervoltage flag can persist for the whole boot. Check the timestamped
kernel entries for a new event. A USB device number change can reveal a
reconnect even when the serial number and tty name stayed the same.

`usb_timeline.jsonl` orders serial anomalies, queue warnings and kernel
messages by seconds from the Pi runtime start after `WALK`. The stage and
tick refer to the last tick started when the event began. A journal
timestamp is approximate. The Mac leaves kernel events unaligned when it
detects a clock jump. The last power dip or disconnect before launch is
kept separately in `usb.before_launch`.

| Serial outcome | What to check |
|---|---|
| `write` | Compare accepted bytes with frame size and check the OS error. |
| `queue_check`, `drain` | Check the driver's last and peak queue counts, previous drain time and USB disconnects. A queued count can exceed the frame size. |
| `no_reply`, `invalid_reply` | The queue drained. Check whether any bytes came back and when this bus last received a valid reply. |
| `slow_success` | The transaction completed after at least one control period. Compare write time with total transmit and transaction times. |

The Pi snapshots in `traces/usb_before.json` and `usb_after.json` read
host state without opening servo ports. Check `power_control` before
interpreting the autosuspend delay. Linux disables runtime autosuspend
for a device set to `on`. Reconnection resets the device counters, so
compare suspended time only across snapshots with the same boot,
adapter serial and device number. `usb_kernel.jsonl` retains up to
200 matching journal entries. Rust keeps the latest 256 anomalies per
bus in memory and reports overwritten counts in `capture.json`. A killed
or permanently blocked process may leave only partial evidence. Use the
host-only check below while it is still visible.

### Test Rust polling without motion

With WR2 supported and stationary, other controllers stopped, servo power
on and torque off, use the installed Pi build from the Mac terminal.

```bash
bash scripts/qualify_rust_walk.sh --read-only
```

The Pi runs the Rust servo and IMU readers and normal-tempo policy for
1,500 ticks (about 30 seconds). No movement or torque commands are sent.
The launcher never deploys or starts a powered trial in this mode.
`results/runtime/rust_walk/read_only_*/summary.json` reports timing,
missed replies and USB events. Check the raw readings in
`traces/ticks.jsonl` alongside the USB snapshots and kernel log.
The installed read-only mode has no per-transfer serial trace. This
test leaves motor current under load and the timing of target writes untested.

### Trace the move to standing with both feet on the floor

Use a full-weight overhead harness, a level nonslip floor and an accessible
power cutoff. Support WR2 through release, stop other controllers and
keep all joints clear. Start with servo power on and torque off.

```bash
.venv/bin/python -m wr2.tools.setup_standing --usbmon
```

This uses the [Python standing controller](runtime.md#tune-and-save-the-standing-pose)
as an independent comparison. Its normal setup publishes the pinned
session branch and runs read-only checks. The Pi uses sudo to load
`usbmon` and read the bus trace from debugfs. The local filter on the Pi
keeps only bulk transfer metadata for the configured right-leg USB device
at its current address. The clock header supplies Pi monotonic and wall
time anchors for comparison with the servo log.

After recording starts, type `SETUP` to move through zero into the saved
stance. At `READY`, type `q` and press Enter to release without changing
the pose. No walking policy runs during motion. The trace ends on exit
or after five minutes. Look for `right_leg.usbmon` and
`standing_setup.json` together under `results/runtime/qualification/`.
If torque release is uncertain, keep WR2 supported and cut servo power.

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
An `ok` ID scan can follow a brief USB disconnect. Check the warnings
below the status line for active and earlier [Pi power flags](https://www.raspberrypi.com/documentation/computers/os.html#vcgencmd)
and timestamped kernel events. Earlier flags persist until reboot. Compare
event times with servo power-on and the start of motion. A socket label
shows which bus uses it at scan time, since adapters can change sockets.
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

To check torque after a trial with an unconfirmed release, keep the robot
supported and clear of people. Stop other controllers first. If the servo
buses are still powered and reachable, run this from the Mac.

```bash
python3 scripts/diagnose_servo_buses.py --torque-only
```

The probe reads torque status and can query an ID to verify a missed
reply. It sends no motion or torque commands and runs no load phases.
Each board lists `torque_off`, `torque_on` and `unknown` IDs.
`torque_off_confirmed` requires all 19 servos to report off. It applies
only to the new scan. It cannot establish the time of release or change
the original walking result. Treat unknown joints as potentially powered.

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
The probe records open, query and close times separately. If a partial
report ends at `port_closing`, the probe already recorded the last query
and has yet to record a completed close.

| Result | Meaning |
|---|---|
| `tx_pending` | The driver already reported queued output before the first identity request. The probe skipped the write on that port. |
| `io_error` | A port operation failed. A write timeout means the host could not complete the request even before waiting for a servo reply. |
| `tx_stalled` | Linux still reports pending output after 20 ms. Check the adapter, USB lead, power and Pi port. Further requests on that port are skipped. |
| `no_reply` | The host queue emptied but no bytes arrived within 50 ms. With servo power on, check the shared servo supply, ground, data cable and board. |
| `invalid_reply` | Bytes arrived but did not contain a valid matching ID frame. |
| `late` | A valid reply arrived outside the Rust 8 ms receive window. |
| `ok` | The ID replied within the receive window. This does not test behavior under motor load. |

### Checking for excessive traffic during walking

With WR2 supported and stationary, servo power on, torque off and all
other controllers stopped, run this from the Mac.

```bash
python3 scripts/diagnose_servo_buses.py --walk-traffic
```

Before adding traffic the probe checks torque status across all three
boards. A missing or late status reply triggers one unicast ID check.
If that ID answers, the probe reads torque once more. The precheck
listens for 50 ms to identify late replies but requires a fresh torque-off
response within 8 ms. A blocked transmit skips further requests on
that port. Each board's `traffic_coverage` lists confirmed and unconfirmed
IDs. An unconfirmed ID means the probe could not establish torque off.
Check the recorded `identity` and `torque_retry` results when present.

The probe sends no movement, torque or configuration commands. The
three boards run concurrently. Each phase schedules 240 cycles at a
target of 50 Hz, polling six real positions per board per cycle. The
upper body stays on reads alone. Compare the two legs across phases.

| Phase | Extra traffic before position reads |
|---|---|
| `reads` | None |
| `paced` | Six 10-byte transfers with at least 0.868 ms per transfer, the wire time at 115200 baud using 8N1 |
| `burst` | The same six transfers, proceeding as soon as the USB driver reports each queue drained |

Each 60-byte stream contains ten valid ID reads to unused address 253.
The host splits the stream into 10-byte writes to match the walking
packet sizes. The probe tests timing and real replies without actuator
current from commanded motion. It cannot reproduce servo processing of
position targets, the Rust scheduler or mechanical load.

Compare `misses`, `first_reply_median_ms`, `over_20ms` and `rate_hz`.
The 8 ms receive window starts after each position query drains.
`traffic_complete` records completion, including any isolated misses.
A blocked write or three consecutive missed replies ends that board’s
phase and prevents the next phase. A failed torque check leaves the
load test unstarted.

### Isolating USB transmit traffic

Keep the Pi and its USB adapters powered, with the servo supply off. Stop
other controllers, then run this from the Mac.

```bash
python3 scripts/diagnose_servo_buses.py --usb-load
```

Each board gets 240 bursts at a target of 50 Hz, one board at a time.
Ten six-byte ID reads to unused unicast address 253 match the 60 bytes of
six leg movement frames. This isolates transmit traffic from actuator
current. It does not reproduce the command contents, concurrent buses,
servo replies or physical movement. The probe rejects a configured ID
253 and stops probing a port on unexpected input or a stalled transfer.

Compare `burst_max_ms`, `over_20ms` and `rate_hz` across boards.
`usb_load_complete` means all bursts were sent. Servo response still
requires the ordinary powered ID scan. Linux [CDC ACM](https://github.com/raspberrypi/linux/blob/rpi-6.18.y/drivers/usb/class/cdc-acm.c#L913-L925)
reports occupied buffer capacity for pending output. A value of 640 can
represent a single short frame. Compare how long the counter stays
nonzero and whether the port subsequently accepts new writes.

With motor power off, swap just the Pi USB sockets for the left and right
adapters. Keep the adapters connected to their own servo buses. WR2 follows
the USB serial numbers. If the failure moves with the socket, investigate
that port or hub. If it stays with the right adapter, try a known-good
data cable, then isolate the adapter and the servo-side wiring.

The Rust transport polls the Linux output queue. A frame still pending
after 20 ms during an armed supported walk generates a warning. The Pi
continues checking that transfer under the existing command watchdog.
Startup, the standalone fixture and torque release retain the short bound.
The previous [serialport flush](https://docs.rs/serialport/4.10.1/src/serialport/posix/tty.rs.html#561-578)
could block in `tcdrain` before the receive deadline began. Like
[ToddlerBot's Linux transport](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_sdk/port_handler_linux.cpp#L151-L159),
WR2 avoids a blocking drain. WR2 retains a queue check to timestamp host
write completion. If a diagnostic worker cannot exit within one second,
the Pi reports its name and prevents reopening the port or arming. This
join limit applies only to read-only workers from an incomplete startup scan.

## Individual commands and setup

The individual commands remain available for troubleshooting.
Use the checkout and local results from the reviewed run. The launcher pins
`results/validation/wr2_recovery_200m_review/clearance_bundle` by manifest
and uses `clearance_normal_1.npz` beside it. The Mac needs its WR2
`.venv` with NumPy, PyYAML and ONNX Runtime and key-based SSH to
`leeygang@wrdev.local`. New builds also need SSH access to the Linux PC
at `LINUX_PUBLIC_IP` and `LINUX_PUBLIC_PORT` (default 22).

### Deploy separately

```bash
python3 scripts/rust_linux.py
bash scripts/qualify_rust_walk.sh --deploy-linux
```

The Linux PC runs Rust tests, an offline preview, replay and Python/Rust
parity checks before cross-compiling. The expected supported replay
matches 240 policy steps across 965 ticks. The Mac packages the result in
`build/rust-linux`. The Pi verifies and installs it without opening any
devices. Servo power can stay on for this file-only installation.
The separate `--deploy` command still offers an explicit Pi build.

### Optional delivery check on the fixture

With servo power off check the right elbow (ID 42) for clearance, binding
and heat. Secure the torso rigidly with both feet unloaded and support the
arms. Keep the cutoff accessible. Stop other controllers. Then power all
buses with torque off.

```bash
bash scripts/qualify_rust_walk.sh --delivery
```

This optional test runs a 1,500-tick preflight. The Pi prints the targets and counts down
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
`results/runtime/rust_walk/delivery_*/traces/summary.json`. Resolve any
hardware faults before another powered trial.

### One harness-supported walk with an existing deployment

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

The Mac uses the existing deployment. At the prompt, press Enter to cancel
or type `WALK` to authorize **one** fixed trial.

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

One pending serial transfer generates one yellow `tx_delay` warning at
20 ms. The warning includes the bus, ID, HTD command, elapsed time and
driver queue reading. Command 28 requests an encoder position. The
reported queue size is distinct from the six-byte request length.
The worker waits for the queue to drain before reading the reply or
recording a completed write. It never resends the delayed frame.
If the transfer recovers in time, the walk continues. The warning
appears in `walk_warnings` and does not fail replay or assessment.

The controller takes one snapshot per 20 ms tick. Each bus has a single
pending slot. A newer target replaces one that has not started. During
an in-flight batch, the worker finishes its current writes and skips new
ticks for that bus. Other boards keep their schedule. The first skip
in an episode produces a `bus_busy` warning. A completed batch taking
at least 40 ms produces a `delivery_warning`. The final shutdown drains
outstanding work on normal completion only.

[ToddlerBot](https://github.com/hshi74/toddlerbot/blob/main/toddlerbot/actuation/src/dynamixel_mch.cpp#L230-L284)
dispatches controllers in parallel and waits for every write. WR2 uses
independent progress because its three HTD adapters can stall individually
while the other two keep delivering. For example, in the Dec 30 05:59 UTC
walk the right-leg batch took 39.89 ms while the left leg took 4.16 ms.
The Python WR2 walk already supports [isolated late encoders](../../wr2/sim/real_world.py).

| Temporary condition | Response during supported walking |
|---|---|
| Encoder has no valid reply | Keep its last value and timestamp. Continue sending valid targets to that servo. Pending moves take priority over starting a read. When a read starts at 70% of the age limit or later, allow an extra attempt only if the next 8 ms receive window fits. |
| One encoder on a bus exceeds 100 ms on a leg or 250 ms on the upper body | Use the last measured position and zero velocity. Recheck the worker's cache when the write is due. Use a newer, fresh reply if available. Otherwise allow the single update described below or hold that joint. |
| More than one stale encoder on the same bus or an IMU observation over 50 ms old | Keep sampling on the control schedule. Hold the existing targets without advancing the actor or renewing the watchdog until the common observation is usable. |
| Interrupted, timed-out or temporarily unavailable read | Count a miss and continue polling. The IMU acquisition clock continues to run. |
| Transient move write rejected before any bytes were accepted | Record the held joint, discard that request and use the next fresh target. Partial or ambiguous writes remain faults. |
| Input expires during inference | Record the skipped sequence on each bus and discard the result. |
| Cycle takes over 25 ms or tick starts are at least 100 ms apart | Warn if independent hardware deadlines are still met. |
| Excess advisory logging | Count dropped diagnostics and reserve space for every tick and lifecycle record. |

For one isolated late encoder the worker can send one changed target
within 20 ms of the original freshness deadline. At most one consecutive
read can have failed. Every other encoder on that bus must be fresh and
one must have replied within the last 20 ms. The target must be within
27 units of both the last measured position and the last sent command.
The same cached reading cannot authorize another late write. The Mac
checks the dispatch evidence and reports `single_cycle_grace_writes` and
`refreshed_encoder_writes` per bus.

An active transaction still owns the serial line until its transfer and
reply window finish. A stalled transmit queue can block a read request
itself. Sending another frame into that queue cannot restore communication.
Health polls and retries yield to motion. A confirmed zero-byte write
uses the next fresh target. A partial write has an uncertain outcome.

A skip never refreshes a bus watchdog. Pending replacements retain the
oldest submission deadline. An isolated encoder has one further watchdog
interval to recover after reaching its normal age limit. A persistent
write rejection or inability to make progress for 100 ms inhibits motion.
Startup permits an immediate read-only retry of a missing response before
the existing live hardware checks. Arming requires all boards and a valid
orientation. If release is uncertain, support WR2 and cut power immediately.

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
the WR2 hardware configuration and walking bundle. The [walk monitor](../../runtime/src/robot/supported.rs) checks feedback
on each tick. Bus workers enforce their own deadlines during transfers.

| Phase | What prevents progress |
|---|---|
| Before torque enable | Failed deployment, missing calibration, invalid device ID or mode, unsafe travel, unverified initial torque-off, missing live feedback, or cancellation at `WALK` |
| Zero and standing holds | Fewer than three fresh replies per joint, position errors above the settling limits, or gyro RMS over 0.10 rad/s in the last half-second |
| Any powered tick | Missing or invalid encoder, missing or stale temperature or torque status (5 s), temperature at or above 80°C, or unexpected loss of torque |
| IMU and posture | Invalid observations, IMU saturation, a gap over 50 ms in raw ICM acquisition that invalidates the orientation estimate, or combined torso tilt reaching 0.50 rad (28.65°) |
| Inference and commands | Invalid policy output, a target or step still unsafe after limiting, electrical travel violation or sustained loss of feedback |
| Workers and scheduling | An unrecoverable bus or IMU fault, ambiguous write, invalid sequence, 100 ms command watchdog, failure to record essential evidence or operator interruption |
| After motion | Unconfirmed torque release, failed replay, incomplete traces or failed stability and physical checks prevent qualification. They cannot interrupt an earlier walking tick. |

Nominal voltage excursions and slow deliveries at 40 ms are diagnostic.
The 100 ms encoder limit uses the last successful reply for each servo.
The command watchdog uses the command's submission time. A successful
write does not refresh the encoder timestamp.

### Review the evidence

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
  during control ticks. `progress` distinguishes the 240 walking ticks
  from the 965 total ticks, including the return and final hold. An early
  stop leaves `complete` false. A watchdog expiry, overtemperature, torque
  loss, unsafe final command or worker failure produces a warning marked
  `motion_inhibited`. These warnings end powered motion. The Mac continues
  analysis and the walk stays unqualified. The Pi retains the original
  fault in `traces/walk.jsonl`. Other failures appear in `errors`.
  `last_completed_sequence` gives each bus's final completion. On a partial
  run, `analyzed_delivery_ticks` counts the leading ticks for which every
  bus has either a completion or an explicit skip. The report separates
  `completed_batches`, `skipped_sequences`, `held_joint_ticks` and
  `recovery_limited_joint_ticks`. Check `motion_stop_reason` even if
  `errors` is empty. `dropped_warnings` and `imu_read_misses` are counters.
  `stop_from_walk_ms` measures elapsed time from the first walking tick.
  `shutdown_warnings` records missing torque-off confirmations separately
  from other `shutdown_errors`. A missing confirmation leaves
  `release_verified` false and prevents qualification even if all walking
  ticks finished. Keep WR2 supported and cut power immediately.
* `traces/capture.json` contains the native-rate IMU stream, calibrated
  torso acceleration, gyro and quaternion, each board's batch and per-joint
  host write completion times, and torque-off verification times.
  The controller log retains requests for Rust policy replay. The Mac
  verifies each board's `sent_units` against the initial hold, skips,
  held joints and maximum step, and uses the completed sends for tracking.
  A skip has no write timestamp. Unexplained missing commands cannot pass.
  `bus.worker_fault` and `imu_fault` retain worker failures even when the
  controller first sees an interruption or the release check fails. A null
  write time means no write for that servo in that batch. A write completion
  is host evidence only. The encoders show physical response.
* `timeline.csv` compares signed pitch by control tick with the reviewed
  normal-tempo simulation at 20 ms command delay and 20 ms encoder lag.
  It also retains wall time. `summary.json` separates the initial pitch
  difference from the additional difference after motion starts.
  The matched nominal simulation averaged +9.87° over walk ticks 20–239.
  The +9.38° randomized result has a different averaging window.
* `encoders.csv` compares each distinct reply with the most recent
  completed host write preceding that reply. `imu.csv` retains the
  transition through release. Torque-off confirmation times bound what
  the host observed and do not give the exact mechanical release time.
* `walk_review.json` records physical observations separately. The local
  bundle, calibration, pose, checksums, replay and terminal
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
