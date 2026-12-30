# WR2 Rust runtime

The `wr2` executable runs the exported Paper walking policy on a CPU. It uses
the existing WR2 bundle, robot description, `motors.yml` and optional adjacent
`standing_pose.json`. Training and export remain in Python. This is an
experimental hardware backend. A successful replay does not qualify the robot.

## Ubuntu setup

Keep motor power off and leave the USB adapters connected. From a regular
Mac Terminal in the WR2 checkout, run `bash setup.sh all` or select one
host with `bash setup.sh pc` or `bash setup.sh pi`. Add `--check` to
verify without installing packages. The Mac sends the [script](../setup.sh)
to each host over SSH. It requires key access, trusted SSH host keys and
an existing checkout in `~/projects/WildRobot2` on each host. No Git pull
is performed. The commands use the same Linux address and port as the
build launcher and `leeygang@wrdev.local` for the Pi.

For local installation on Ubuntu, run `bash setup.sh` from the checkout as
the regular login user. The script detects the machine and uses `sudo`
for system changes. It installs uv, Python 3.10 and the locked project
dependencies, retaining existing compatible environments and extra packages.

* **Linux PC (x86-64)** installs the training, simulation, development,
  runtime and export extras, Rust via rustup and the AArch64 Rust target.
  GPU training needs an existing NVIDIA driver. The installer reports GPU
  availability and leaves driver installation to the system administrator.
* **Raspberry Pi (64-bit Ubuntu)** installs the runtime extra, `fuser`,
  Avahi, and serial, SPI and GPIO access. When SPI0 is missing, the script
  backs up the boot config before adding `dtparam=spi=on` if needed.
  It runs `wr2.tools.check_hardware --os-only` without sending motor commands.
  If group or boot changes are pending, log in again or reboot the Pi,
  then run `bash setup.sh pi --check` from the Mac. The script never reboots
  automatically, changes calibration, arms servos or starts training.

The Linux build uses the checksum-pinned [Arm GNU Toolchain 13.3.Rel1](https://developer.arm.com/Tools%20and%20Software/GNU%20Toolchain/downloads)
in `~/.local/opt/wr2`. Its GLIBC 2.38 headers and libraries support the
Pi's GLIBC 2.41. Ubuntu 26.04's default cross linker pulled in GLIBC 2.43
math symbols. The launcher now checks library requirements before packaging,
and the Pi still validates the actual installed GLIBC. After changing the
toolchain, rebuild the package before retrying deployment.

## Build on the Linux PC from the Mac

For the +186.68M walking candidate, run this from a clean, committed checkout.
The Mac uses Python, Git and SSH. Only the Linux PC compiles Rust and executes
the test binaries. The Pi receives a prebuilt ARM64 package in a separate step.

```bash
python3 scripts/rust_linux.py --max-fixes 3
```

The launcher connects to `leeygang@$LINUX_PUBLIC_IP` on
`${LINUX_PUBLIC_PORT:-22}` with key authentication and strict host verification.
To check your terminal's access, use
`ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p "${LINUX_PUBLIC_PORT:-22}" "leeygang@$LINUX_PUBLIC_IP" uname -sm`.
The target should report Linux x86_64. The Mac needs the reviewed bundle
under `results/validation/wr2_pitch10_phase_200m_review/best_bundle` and
an authenticated Codex CLI for automatic repairs.

The Linux PC needs the prerequisites from `bash setup.sh pc`, including
Rust 1.91 or newer. The first build also needs network access to the
locked Cargo and Python dependencies.

The [worker](../scripts/build_rust_linux.sh) extracts the source, model,
calibration and policy in a private job directory. It runs native release
tests, a 965-tick dry run, replay, Python/ONNX parity and the
[ARM64 cross-build](https://doc.rust-lang.org/rustc/platform-support/aarch64-unknown-linux-gnu.html).
The Linux checkout is untouched. Only dependency and build caches persist
under `~/.cache/wr2-rust`.

* Use `--prepare` for local input packaging only. Omit `--max-fixes` for a
  single build without Codex repairs.
* On a code failure the launcher asks [Codex exec](https://developers.openai.com/codex/noninteractive/)
  for a read-only patch proposal. It accepts changes to existing Rust sources
  under `runtime/src` only, uses a separate Git index and reruns all checks.
  A successful repair is applied and committed locally if the checkout is
  unchanged. Nothing is pushed. Review the commit before deployment.
* Check `build/rust-linux/status.json`, `linux-0.log` and subsequent numbered
  logs for progress. SSH and prerequisite failures stop without invoking Codex.
  Failed candidates stay outside the working checkout.

After a pass, the Mac verifies the returned ELF and SHA-256 and packages it
with the pinned ARM64 ONNX Runtime. With motor power off, use
`bash scripts/qualify_rust_walk.sh --deploy-linux` to install it on the Pi.
That command checks the revision and package hashes and never compiles
or arms the robot. The ARM64 executable still needs validation on real
hardware. Follow the [attended walking instructions](../docs/design/rust_supported_walk.md#run-from-mac-terminal).
The existing `--deploy` command still builds on the Pi.

## Build and test on a development machine

Run the examples from the repository root. Build with Rust 1.91 or newer and
a C compiler. The model description is embedded at compile time. Rebuild after
changing the model. The [ort binding](https://ort.pyke.io/) loads the native
ONNX Runtime library dynamically. Use the same CPU library as the reference
runner (1.23.2 on the Python 3.10 Pi environment, API 22 or newer required).
You can supply the absolute path to a standalone library or use the installed
Python wheel to locate it.

```sh
cargo build --locked --manifest-path runtime/Cargo.toml --target host-tuple
.venv/bin/python runtime/tests/run.py
export ORT_DYLIB_PATH="$(.venv/bin/python -c 'from pathlib import Path; import onnxruntime as ort; print(next((Path(ort.__file__).parent / "capi").glob("libonnxruntime.*")).resolve())')"
BUNDLE=results/runtime/wr2_cad20261220_restored40m
WR2=runtime/target/$(rustc -vV | sed -n 's/^host: //p')/debug/wr2
"$WR2" run --bundle "$BUNDLE" --dry-run --max-steps 500 --command 0.04 0 0
"$WR2" qualify walk --bundle "$BUNDLE" --dry-run --tempo half
"$WR2" qualify stand --bundle "$BUNDLE" --dry-run
PYTHONPATH="$PWD" .venv/bin/python runtime/tests/parity.py --bundle "$BUNDLE" --binary "$WR2"
```

The test launcher uses Cargo's build record to run the current test executable
at **`runtime/target/wr2-tests`**. Pass a test filter as an argument to the
launcher. If Cargo is absent from PATH, the launcher also checks the local
`build/rust/toolchain/bin` installation. The parity check uses
`runtime/target/parity/` for its data and leaves any existing directory alone.
Executable approvals based on file contents can still change after a rebuild.

With an ARM64 Linux Rust standard library and an ARM64 C toolchain, run
`cargo check --locked --manifest-path runtime/Cargo.toml --target aarch64-unknown-linux-gnu`
to check the Linux drivers locally. This leaves final linking and device timing
to separate checks.

The binary does not require a Python interpreter to run. The parity test uses
the Python runtime as an independent reference. Pass `--hardware-config PATH`
to the test or a preview to check calibrated integer targets and use the saved
stance without touching any devices. Use a matching bundle from the
[export guide](../docs/design/runtime.md#export-on-the-trainingdevelopment-machine).
Dry runs use ideal target following without wall-clock pacing. They do not
measure robot balance or scheduling latency.

## Replay

```sh
SESSION=results/runtime/qualification/20261228_012644_256490
"$WR2" replay --bundle "$BUNDLE" --session "$SESSION/ticks.jsonl"
"$WR2" replay --bundle "$BUNDLE" --session "$SESSION/walk.json"
```

A directory selects `walk.json` when present, otherwise `ticks.jsonl`.
Use the archived hardware config and pose next to those files. The replay
accepts both Python and Rust trial JSONL. It recomputes the 15-frame actor
input, ONNX action, applied action, requested joint positions and final
targets with absolute tolerance 1e-5. For supported walk reports, it checks
the active phase, cubic return and hold against all 19 integer targets
exactly, including isolated stale-joint holds and slew-limited recovery.
It reports the original stance outcome separately. A match cannot change
that outcome or authorize movement.

## Raspberry Pi

Build from the matching checkout on 64-bit Linux with `cargo build --release
--locked --manifest-path runtime/Cargo.toml`. Set `ORT_DYLIB_PATH` on the Pi.
Keep the robot supported with an independent physical cutoff accessible.
Stop other serial and SPI owners before opening devices.

```sh
WR2=runtime/target/release/wr2
CONFIG=wr2/descriptions/wr2/motors.yml
"$WR2" qualify walk --read-only --bundle "$BUNDLE" --hardware-config "$CONFIG" --tempo half
"$WR2" run --read-only --bundle "$BUNDLE" --hardware-config "$CONFIG" --max-steps 1500
```

Read-only sessions poll the three HTD buses and SPI sensor, run inference
and record predictions. They never send motor targets or torque changes,
including during shutdown. `qualify walk` uses the supported 0.06 × scale
forward command by default, zero added delay and the selected tempo.
`--speed` is in physical m/s. Inference still runs every 20 ms at half tempo.
The default output is a new JSONL file under `results/runtime/`. Use `--log`
to select a new path. The hardware records retain the bus order, individual
measurement timestamps, missing samples, voltage in volts and IMU ages used
by the existing Python read-only analyzer.

## Powered operation

For the reviewed +186.68M actor, use the [attended Rust walk](../docs/design/rust_supported_walk.md)
from the Mac. With servo power on, torque off and the harness fitted,
run `bash scripts/qualify_rust_walk.sh --run`. Type `WALK` once to authorize
zeroing, the saved standing pose and the walk. Fixture delivery is a
separate optional test. General arming permissions stay unchanged. The existing Rust `qualify`
commands remain previews and read-only diagnostics. The
[Python qualification procedure](../docs/design/runtime.md#read-only-qualification-and-supported-trials)
is separate from this experiment.
The Rust `run` command implements the separate general bounded trial from
`wr2.policies.run_policy`. It requires an explicit mode. Neither an earlier
Python pass nor these offline tests establish Rust timing or physical safety.
Do not reuse a timing qualification from a different runtime.

For the general powered path, `--armed` requires the calibrated configuration,
qualified timing, an attended terminal and explicit confirmation. Use
`--stand-only` for a bounded standing session. Walking requires an explicit
`--action-delay-steps 0` or `1` based on measured latency. As in the Python
general runner, a session interpolates from the measured pose, holds before
walking and releases at its step limit. That release can occur mid-stride.
There is no automatic rearming. Cut power if release cannot be verified.

Every bus owns one serial port, at most one active batch and one pending
batch. Publication across boards is atomic. The general runner checks the oldest
outstanding submission against the shorter of 40 ms and the command timeout.
A missed or ambiguous write faults the general runner. It does not retry a
stale movement. The general path requires fresh data for every joint and
nominal voltage. Software watchdogs cannot protect against power loss, a
stalled kernel driver or abrupt process termination.

The [attended walk](../docs/design/rust_supported_walk.md#delivery-timing-during-the-attended-walk)
publishes independently to each board. A busy board can miss a tick while
the others continue. The firmware never receives a backlog of old targets.
The worker limits each recovery step from its last completed send. The
command watchdog and verified torque release remain active.

## Implementation and references

* [Application](src/main.rs), [agent](src/agent.rs) and [telemetry](src/telemetry.rs)
  handle lifecycle, scheduling, signals and the bounded log queue.
* [Policy](src/policy.rs) and [configuration](src/config.rs) preserve the
  [Python transition](../wr2/policies/walk.py), the two initial phase-zero
  frames and the training-delay-plus-two feedback history.
* [Robot](src/robot.rs) separates radians from electrical units. Its physical
  and mock backends share the same command validation path.
* [Bus owners](src/worker.rs) and [HTD framing](src/htd.rs) retain per-ID
  reads, independent board ownership and verified release. The
  [ToddlerBot paper, Appendix 8.6](https://arxiv.org/html/2502.00893v4)
  describes 2 Mbaud Dynamixel feedback. WR2's 115200 baud HTD bus requires
  asynchronous polling, so a cached position keeps its last reply time.
* [ICM-45686 and legacy BNO085 acquisition](src/imu/linux.rs) share the
  existing SPI device lock. ICM polls the data-ready register. The native
  [Fusion estimator](src/imu/fusion.rs) uses measured intervals, calibrated
  bias and mount, NWU axes and the existing 200 Hz settings.
* `vendor/fusion/` contains unmodified C sources and headers from the
  [x-io Fusion 1.2.11 source distribution](https://pypi.org/project/imufusion/1.2.11/),
  verified against the SHA-256 in `uv.lock` and distributed under its
  [MIT license](vendor/fusion/LICENSE.md). The build defines
  `FUSION_USE_NORMAL_SQRT` to match the Python wheel.
