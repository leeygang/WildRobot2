# ICM-45686 SPI wiring and remote driver test

This test runs on the Mac and controls an ICM-45686 on Raspberry Pi 4
`leeygang@wrdev.local`. It uses a small SPI register driver and the existing
WR2 SSH/Git job transport. The Pi's active checkout is preserved: the Mac
publishes a campaign branch, the Pi pulls a SHA-pinned worktree, and raw samples,
configuration, logs and results return to the Mac for validation.

## Wiring for the supplied module labels

Power off before changing wiring. Use a module rated for 3.3V supply/logic and
connect only the ICM-45686 to these CE0/INT1 signals; remove the previous BNO085
connections from the shared signal pins.

| Module label | Pi function / BCM | Physical pin |
|---|---|---:|
| VCC | 3.3V | 1 |
| GND | Ground | 6 |
| ADO/MISO | MISO / GPIO9 | 21 |
| SDA/MOSI | MOSI / GPIO10 | 19 |
| SCL/SCLK | SCLK / GPIO11 | 23 |
| CS | CE0 / GPIO8 | 24 |
| INT1 | GPIO17 | 11 |
| INT2 | Unconnected | — |

ADO/MISO is the SPI output, not an address strap in this wiring. Default transport
is `/dev/spidev0.0`, **mode 3, 1MHz**. Kernel-managed CS holds each complete
transaction; the driver does not manually drive GPIO8. No BNO085 PS0/PS1/WAKE or
GPIO27 reset connection is used. Reset is performed through the ICM register.

INT1 is configured active-high, push-pull and latched until its status is read.
The default test verifies it. If INT1 is physically omitted, pass `--no-int`;
the result explicitly marks IRQ testing as omitted and tests SPI/data only.

## Run from the Mac

Enable Pi SPI and verify SSH-key access/device permissions using the established
WR2 setup. Stop other SPI/IMU users before running. The test checks active SPI
users and shares the existing SPI0/CE0 device lock with the BNO085 driver.
The Mac needs write access to Git `origin`, and the Pi needs read access.

Use a clean, committed Mac checkout:

```bash
# Preview without SSH, Git publication or hardware changes.
uv run --extra dev python -m wr2.tools.probe_icm45686 run --dry-run

# Hold the module stationary for three reset/capture/restart cycles.
uv run --extra dev python -m wr2.tools.probe_icm45686 run --host wrdev.local

# Inspect the newest ICM test from another terminal.
uv run --no-sync python -m wr2.tools.probe_icm45686 status --latest

# Resume a partially submitted job/download after connectivity recovery.
uv run --no-sync python -m wr2.tools.probe_icm45686 resume --latest
```

Default capture duration is ten seconds per cycle. Use `--duration` (1–60
seconds), `--cycles` (1–3), `--output PATH`, `--baudrate` or `--spi-mode {0,3}`
when a specific diagnostic is needed. The supplied profile remains mode 3 at
1MHz. Connection overrides are `--user`, `--port` and `--remote-repo`; default
repository is `/home/leeygang/projects/WildRobot2`.

The [GC investigation and bounded-buffer change](icm45686_timing_diagnostics.md#confirmed-collection-bottleneck-and-bounded-capture)
preserve all raw reports in preallocated numeric storage. Dictionary conversion
and JSON writes happen after the sensor closes. To verify the timing change,
run the same profile with `--duration 60 --cycles 3 --diagnose-timing`, then
repeat without timing instrumentation. The 50ms gate remains a provisional
WR2 diagnostic criterion, not a ToddlerBot requirement.

The Mac provisions the snapshot's locked Python 3.10 `runtime` environment. Pi
jobs have a deadline and owned process group; SIGINT allows cleanup before
forced termination. Lost SSH/download responses reuse the same job reservation.
Exit codes are 0 for passing configured checks, 1 for a hardware-test failure,
4 for infrastructure/validation failure, and 130 for interruption. Interrupted
or incomplete jobs cannot pass.

## Checks and interpretation

- Eight repeated `WHO_AM_I` reads and one after reset must equal **0xE9**.
  A mismatch stops before configuration writes. Zero/FF or unstable identity
  points to the transport/power/CS/MISO path; it does not identify a single wire.
- Software reset must report RESET_DONE and clear its reset bit.
- Read back ±8g acceleration, ±2000 degrees/s gyro, **200Hz** low-noise sampling,
  and INT1 routing/polarity/latch configuration. A failed readback distinguishes
  control/configuration problems from missing sensor reports.
- Determine actual UI data endianness from indirect `SREG_CTRL`; decode the
  fourteen-byte accel/gyro/temperature burst accordingly. The chip defaults to
  little endian despite high/low-style register names.
- Count **data-ready reports**, including identical stationary values. Require
  measured host receipt rate **160–240Hz** and no gap over **50ms**. A stuck
  status flag cannot qualify simply by inflating sample counts.
- Verify finite/scaled data, no invalid/saturated six-axis values, temperature
  within −40 to 85°C, stable stationary acceleration near **0.8–1.2g** (norm SD
  ≤0.1g), and stationary gyro mean magnitude ≤0.1rad/s. Motion during this capture
  can legitimately fail the stillness checks.
- With INT1 wired, GPIO17 must be HIGH for at least 80% of accepted data-ready
  reports. It must return LOW after data is cleared and both sensors are powered
  down. This detects missing/stuck IRQ wiring without accepting a constant HIGH.
- Verify two seconds without new data while powered down, fresh data after
  re-enabling, and closure of SPI/GPIO resources on every cycle.

Results live under `results/imu/icm45686/<run>/` on the Mac: `state.json`,
`manifest.json`, `recipe.json`, `job.json`, `probe.log`, `samples.jsonl`,
`summary.json` and independently checked `analysis.json`. Source hashes and
job identities are verified before analysis. The Mac recomputes values/rates
from raw register bytes; a claimed Pi pass is insufficient.

Times are **Pi host monotonic receipt**, not independently measured acquisition
latency. This is a functional wiring/register-driver/stationary acquisition test,
not factory self-test, multi-axis calibration or proof of gyro motion response.
ICM-45686 provides six-axis data without a fused quaternion; the raw test does
not qualify walking-policy deployment. Follow [runtime calibration](icm45686_runtime.md)
to test its software orientation estimator and mounting map.

## Verified Raspberry Pi 4 result

Run `icm45686_20261219_181749_2ae502`, revision `0642ee8`, passed all three
ten-second reset/capture/idle/restart cycles using SPI0/CE0, mode 3, 1MHz and
INT1 GPIO17. Artifact hashes, source hashes and the raw-sample analysis were
independently verified on the Mac. There were **6,056 captured samples**:

| Cycle | Samples | Host report rate | Maximum host gap | INT1 HIGH at data ready |
|---|---:|---:|---:|---:|
| 1 | 2,020 | 201.905Hz | 5.919ms | 97.23% |
| 2 | 2,018 | 201.825Hz | 6.219ms | 97.62% |
| 3 | 2,018 | 201.828Hz | 8.226ms | 96.93% |

All 27 identity reads were 0xE9. Reset/configuration checks succeeded, including
200Hz, ±8g/±2000dps, little-endian data and the configured INT1 route/latch.
INT1 returned LOW during stopped acquisition in every cycle; fresh valid data
resumed, and every sensor instance closed its SPI/GPIO resources. The IRQ HIGH
fraction is a GPIO/status timing-coherence measurement, not a packet-loss rate.

Mean gravity norm was 1.00810–1.00814g with approximately 0.00069–0.00071g
standard deviation. The stable nonzero X/Y components indicate board tilt and
do not alone indicate incorrect wiring. Stationary gyro mean-vector magnitude
was approximately 0.00281–0.00285rad/s (0.161–0.163deg/s); temperature was
22.375–23.125°C. These observations pass the defined stationary checks and
describe this short bench run, not a complete calibration or thermal model.

This verifies the tested SPI wiring, INT1 behavior and raw register driver on
the Pi. The approximately 202Hz acquisition is consistent with the 200Hz target
used in ToddlerBot's sensing path. Motion/axis validation, a longer soak, bias
calibration and orientation estimation remain separate steps before replacing
the software orientation estimator or qualifying walking-policy deployment.

### 2026-12-19: 60-second soak, timing failure

`icm45686_20261219_183110_2a2587` failed one of three cycles. Raw artifacts confirm:

| Cycle | Samples | Host rate | Maximum host gap | Result |
|---|---:|---:|---:|---|
| 1 | 12037 | 200.616 Hz | **368.365 ms** | Failed 50ms gate |
| 2 | 12110 | 201.831 Hz | 6.199 ms | Passed |
| 3 | 12110 | 201.832 Hz | 6.980 ms | Passed |

The first cycle's gap is between reports 5230 and 5231 (one-based), from
25.912 to 26.280 seconds into capture.
Data-ready status and decoded vectors surrounding the gap are ordinary; the
sample deficit versus the other cycles is 73. This establishes a host receipt
pause, but does not identify whether scheduling, disk I/O or SPI caused it.
Gravity remains 1.00815–1.00820g and gyro noise about 0.001rad/s.

The probe now buffers events and serializes them only after sensor shutdown,
removing synchronous JSON/disk writes from active acquisition. Repeat the same
3×60-second test to determine whether the pause persists. The 50ms gate remains;
the production worker also faults on a gap above 50ms. A successful raw soak
must be followed by the [production fusion check](icm45686_runtime.md).

### 2026-12-19: buffered 60-second repeat

`icm45686_20261219_185401_b18154`, captured at revision `ae54dc7`, was
independently reanalyzed from its raw artifacts after serialization moved
outside acquisition. It still fails the unchanged 50ms gate:

| Cycle | Samples | Host rate | Maximum host gap | Result |
|---|---:|---:|---:|---|
| 1 | 12099 | 201.663 Hz | **55.848 ms** | Failed |
| 2 | 12109 | 201.829 Hz | 6.645 ms | Passed |
| 3 | 12102 | 201.711 Hz | 40.880 ms | Passed |

The shorter pause does not establish its cause or qualify installed runtime
timing. This repeat is not used to infer stationary sensor noise or calibration;
use controlled still captures for those measurements. Keep `timing.qualified`
false until the production fusion worker and full read-only policy loop pass
on the installed robot, then separately qualify supported target delivery.

### 2026-12-19: bounded-capture soak passes

`icm45686_20261219_195224_a43e04`, revision `6db9ea2`, passes all three
60s cycles. Independent raw analysis and artifact/source hashes confirm
36,327 reports, ~201.825Hz in every cycle, and maximum gaps of 7.929, 9.378
and 6.176ms. Identity/configuration, IRQ, idle/resume and cleanup all pass.
No diagnostic interval ≥10ms is recorded. The preceding run's 59.058ms maximum
gap was dominated by generation-2 GC; preallocated numeric capture removes
that observed pause in this test. See the
[comparison and qualification scope](icm45686_timing_diagnostics.md#verified-bounded-capture-result).
The next checks are an ordinary soak without timing instrumentation,
[measured calibration and production fusion](icm45686_runtime.md), then the
full read-only runtime under all servo buses and ONNX inference.

`icm45686_20261219_195928_e27bfa` confirms the same revision without timing
instrumentation: all three 60s cycles pass at ~201.824Hz, each preserves
12,109 reports, and maximum gaps are 8.538, 7.340 and 5.897ms. Artifact/source
hashes and independent decoding confirm the pass. Together the instrumented
and ordinary confirmations preserve 72,654 reports over six measured minutes.
Raw SPI/timing checks are complete for this setup; proceed to measured IMU
calibration and production-worker qualification.

## Implementation references and development checks

TDK's official `inv_imu_driver.c`, `inv_imu_defs.h`, `inv_imu_regmap_le.h` and
`inv_imu_transport.c` are the register/timing/endianness source of truth.
PX4 corroborates identity, scaling, reset and IRQ register definitions. The
Python implementation uses those semantics directly, without a BNO085 protocol
adapter. ToddlerBot `toddlerbot/sensing/IMU.py` uses BNO08X I2C and internally
requests 200Hz; the test retains that acquisition rate while making the ICM's
raw six-axis interface explicit. No robot-size-dependent changes are needed.

- [TDK official ICM-45686 driver](https://github.com/tdk-invn-oss/motion.mcu.icm45686.driver/tree/main/icm45686/imu)
- [PX4 ICM45686 driver](https://github.com/PX4/PX4-Autopilot/tree/main/src/drivers/imu/invensense/icm45686)
- [Zephyr ICM45686 integration](https://github.com/zephyrproject-rtos/zephyr/tree/main/drivers/sensor/tdk/icm45686)

```bash
uv run --extra dev pytest tests/test_icm45686.py tests/test_bno085_test_loop.py
```

Tests emulate the register/DRDY protocol without Pi hardware, exercise both byte
orders, wrong identity, readback failures, stationary freshness, IRQ omission,
stalled/stuck data and resume failures, and validate the Mac/remote result path.
