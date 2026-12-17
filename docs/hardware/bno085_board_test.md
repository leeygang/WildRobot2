# Test the Taobao/GY-BNO08X board and SPI driver

This IMU-only probe uses the production `wr2.sensing.bno085.SpiSensor`, with
packet/report logging added around its parser. It resets the IMU and configures
sensor reports. It never opens servo buses or runs a walking policy.
Stop the runtime, axis-calibration tool and other SPI/IMU users before testing.

## Current GPIO-WAKE wiring

For the purple board's printed alternate functions:

| Board pin | Pi BCM GPIO | Physical header pin |
|---|---|---:|
| VCC_3V3 | 3.3V rail | 1 or 17 |
| GND | Ground | 6 |
| SCL/SCK/RX | GPIO11, SCLK | 23 |
| SDA/MISO/TX | GPIO9, MISO | 21 |
| ADDR/MOSI | GPIO10, MOSI | 19 |
| CS | GPIO8, CE0 | 24 |
| INT | GPIO17 | 11 |
| RST | GPIO27 | 13 |
| PS0 / WAKE | GPIO25 | 22 |
| PS1 | Fixed 3.3V | 1 or 17 |

Both PS pins high at reset select SPI. PS0 becomes active-low WAKE after reset.
The probe defaults to **GPIO wake**, matching this mapping. The driver sets
GPIO25 high before releasing RESET to select SPI, then pulls it low for host
requests and requires INT to assert low before sending. Real product/feature
responses must follow the wake handshake.
Default transport is SPI0 CE0, mode 3, **50 kHz**, with a configured **two-zero-byte
preamble**, matching the WildRobot board profile. Unprefixed startup packets
are accepted too; choose `--read-skip-bytes 1` only for a measured one-byte
preamble, or 0 for no preamble. The parser does not scan arbitrary shifted
headers, which could turn padding into a false large packet.
The parser accepts the SHTP 15-bit length range, including startup packets
larger than 512 bytes. Payload reads use at most 4096 bytes per SPI call while
manual CS remains asserted.

Use `--wake-mode gpio` explicitly for clarity. A GPIO output must not pull down
against a direct 3.3V connection. Do not change wiring while powered.
For the alternative fixed-PS0 WildRobot wiring, use `--wake-mode fixed` and
`spi.wake_pin: null`; that mode leaves GPIO25 untouched and validates CS
requests through their product/feature responses.

For a comparison on the **same GPIO25 wiring**, use `--wake-mode cs-only`.
It initializes/holds GPIO25 high to select SPI, sends requests through CS,
and does not pulse PS0 low or claim a WAKE acknowledgement. This separates
SPI control/replies from the GPIO-WAKE handshake without leaving PS0 floating.

## Run on Raspberry Pi 4

For the Mac-controlled run/analyze/repair workflow, see the
[remote test-loop guide](../design/bno085_remote_test_loop.md#run-from-the-mac).

Enable SPI (`dtparam=spi=on` in `/boot/firmware/config.txt` on Ubuntu), reboot,
and check `/dev/spidev0.0`. Use the established GPIO/SPI access permissions.

```bash
uv sync --locked --python 3.10 --extra runtime
uv run --no-sync python -m wr2.tools.probe_bno085 \
  --wake-mode gpio --duration 10 --cycles 3
```

`--config` reads only its `spi` block, so servo IDs/zero units can remain
unmeasured. The command above uses the table's exact default pins, including
WAKE GPIO25. `--baudrate` and
`--read-skip-bytes` override the transport profile for diagnostics.
To use an existing configuration, add
`--config wr2/descriptions/wr2/motors.yml` and ensure its **`spi.wake_pin: 25`**.
That is also the correct production-runtime and axis-setup value for this
wiring. The probe does not edit the hardware file. Fixed mode remains an
explicit in-memory override for the alternative fixed-high wiring.

Hold the board still for the captures. If the game-vector accuracy is initially
zero, gently rotate it during startup until a valid runtime sample appears,
then hold still. Use [axis setup](setup_imu.md) separately for the physical
sensor-to-torso mapping.

## Checks and results

Each cycle creates a new SPI sensor, performs reset/startup, captures ten seconds
and closes the owned resources. It requires:

- A complete product response, recording reported firmware part/build/version,
  and matching feature-interval acknowledgements for gyro and game rotation.
- Separate unique-report streams: changed sequences count even when stationary
  values are identical; repeated sequences do not refresh the sample.
- Measured report rates at least **80% of the requested 50 Hz**, with no host
  report gap over **100 ms**, finite values, raw quaternion norm **0.9–1.1**,
  and usable production-driver snapshots.
- Report disable acknowledgements, a **two-second drained idle interval**,
  re-enable acknowledgements, and newly timestamped gyro/quaternion reports.
  Cached pre-idle values cannot pass the resume check. This tests idle control
  traffic; it does not prove a particular silicon sleep/power state.
- In GPIO mode, INT must return high after idle draining, and all **seven**
  startup/disable/re-enable control requests must complete with a wake
  acknowledgement. A stuck-low INT cannot be accepted as proof of wake recovery.

The final exit code is **0 for all cycles passing**, **1 for failure**, or
**130 for interruption**. Existing output directories are refused.
Use `--output PATH` to select a new directory; otherwise a timestamped directory
is created under `results/imu/`.

- `packets.jsonl`: raw SHTP channel/sequence/payload, decoded report events,
  runtime samples, idle recovery and per-cycle summaries.
- `summary.json`: effective SPI configuration, driver hash, protocol status,
  failure stage, firmware metadata, rates/gaps, gyro mean/SD, quaternion norm,
  estimated sequence losses and cleanup status.

`wake_acknowledgements` counts completed GPIO-wake requests; `control_request`
and `control_sent` events show the corresponding outgoing packets and wake
status. The three requested cycles must all pass.
GPIO wake also checks that the commanded low level reads back low before
waiting for INT. A failed readback restores the high level and aborts the send.
`wake_handshake_required` distinguishes GPIO testing from the CS-only/fixed
comparisons. A CS-only pass does not qualify the GPIO wake path.
Control events also record host request/completion times and the first six
full-duplex receive bytes (`rx_prefix_hex`) to distinguish actual replies from
idle bytes or a falsely parsed header during a write.

For a failure, inspect its stage and the preceding packet hex. All-FF or invalid
headers usually indicate mode, MISO/MOSI, CS or power wiring issues. Product/
feature timeouts distinguish startup/control problems from missing or stale
streams. `protocol_ok` can be true while fusion/readiness or stream checks fail.
If startup fails before capture begins, report measurements are marked
`tested: false` with null rates/gaps; missing measurements are not extra
stream-test failures.

### Recorded startup failure — 2026-12-13

`results/imu/bno085_20261213_113350_808532` failed all three cycles at startup.
Its recorded driver hash matches the tested GPIO-wake version. Cycle 1 received
header `28 02 00 00 00 02`: a structurally valid **552-byte, channel-0** header,
previously rejected by the incorrect 512-byte cap. The payload was not read,
so that capture cannot validate the complete packet. The cap is now corrected.

Cycles 2/3 decoded a 272-byte SHTP advertisement, a control-channel startup
packet and the executable/reset-complete packet. The receive side is operating;
this does not yet validate MOSI or product/feature control replies. Both first
product requests were blocked by the GPIO wake timeout **before SPI transmission**.
No product reply, enabled reports, gyro/quaternion capture or idle recovery was
verified. All three attempts released their owned resources.

After updating the checkout, compare:

```bash
uv run --no-sync python -m wr2.tools.probe_bno085 \
  --wake-mode gpio --duration 10 --cycles 3
uv run --no-sync python -m wr2.tools.probe_bno085 \
  --wake-mode cs-only --duration 10 --cycles 3
```

Both keep PS0 under GPIO25 control with the same pins. If only CS-only succeeds,
the product/feature/stream path works while GPIO wake remains unqualified;
inspect the PS0 wire/strap and INT handshake. The capture alone cannot establish
whether that timeout is a wiring, board or handshake-behavior issue. Keep the
original logs; do not interpret the absent stream measurements as gyro failure.

### GPIO/CS-only comparison — 2026-12-13, 15:05

Both new captures used the exact GPIO25 wiring, 50 kHz, two-byte header
tolerance, and driver SHA256
`87dd7abc4cda09f529f1d9451c30471a6f22c38a75edbaa12ab3f4a84191a671`
(commit `fb8081f`). Neither passed startup:

| Capture | Passed cycles | Product request | Failure |
|---|---:|---|---|
| `bno085_20261213_150508_264303` (GPIO) | 0/3 | Blocked before SPI TX | No INT acknowledgement of WAKE |
| `bno085_20261213_150513_379818` (CS-only) | 0/3 | SPI TX completed in all cycles | No product ID response |

All six cycles received the 272-byte SHTP advertisement, control startup
response `f1 00 84 ...`, and executable/reset-complete `01`. No invalid-header
error occurred. The GPIO attempts passed the Pi GPIO25 LOW readback check;
this establishes the Pi pin's level, not continuity to the board's PS0 pad.
The CS-only capture's first cycle also parsed a channel-0/sequence-249 packet
with 508 zero payload bytes during the product write. It is not a product
reply or evidence of successful MOSI control. The original logs did not save
the full-duplex raw header, so its cause cannot be established from them.

No product metadata, feature acknowledgements, gyro/quaternion stream or idle
recovery was tested. Report rates/gaps are correctly null, and all six cycles
closed their owned resources. These results validate startup receive traffic
but do not qualify the board/driver or establish a failed gyro.

Source comparison found a WR2 startup difference: it drained packets for a
fixed second before querying the product. WildRobot `_initialize` and
[SparkFun `beginSPI`](https://github.com/sparkfun/SparkFun_BNO080_Arduino_Library/blob/master/src/SparkFun_BNO080_Arduino_Library.cpp)
read two startup packets and query immediately. WR2 now follows that sequence,
preserves subsequent packets through normal/full-duplex processing, and reports
a missing startup packet explicitly. A regression test reproduces the previous
drain/order difference. This correction still requires a Pi rerun; it does not
prove the physical cause of either recorded failure.

ToddlerBot `toddlerbot/sensing/IMU.py` uses Adafruit `BNO08X_I2C` and enables
the same gyro/game-vector reports. It provides no SPI/PS0 wake implementation.
The local WildRobot SPI driver and SparkFun SPI startup are the applicable
transport references; changing sensor reports or fusion settings is not
supported by these startup-only failures.

With the updated checkout on the Pi, rerun the GPIO and CS-only commands above.
If both still fail, with power off check continuity from physical pin **22 to
PS0/WAKE**, **19 to ADDR/MOSI**, and **11 to INT**, and verify PS1's 3.3V
connection. A Pi GPIO readback alone cannot verify those board connections.
With a logic analyzer, inspect WAKE/INT and the MOSI product request
`06 00 02 00 f9 00` while CS is low. The updated control events retain the raw
receive prefix and timing for the next review.

Times measure **host monotonic receipt**, not independently calibrated sensor
acquisition latency. Gyro means/SDs are descriptive unless the board stayed
still. Product metadata establishes protocol compatibility, not authenticity
of Taobao silicon. A pass does not establish physical orientation accuracy,
Pi timing under three servo buses, or walking/thermal qualification.

### First remote campaign: streaming works, idle wake fails

Campaign `imu_20261214_014552_d1e64e`, revision `4bc3fc6`, completed two remote
jobs and collected their artifacts successfully. The GPIO job reached streaming
and then failed on the first re-enable request after idle:

| Report | Unique reports | Measured rate | Maximum host gap |
|---|---:|---:|---:|
| Gyro | 427 | 42.754 Hz | 33.780 ms |
| Game rotation vector | 428 | 42.745 Hz | 34.214 ms |

These stream measurements pass the current rate/gap limits. Values were finite;
raw quaternion norms were 0.999960–1.000040 and game-vector accuracy was 3.
Gyro accuracy was 0, so this capture does not establish gyro calibration quality.
The requested feature intervals were acknowledged at 20,000 us; the measured
host rates above are not an independently measured sensor acquisition frequency.

Both reports disabled successfully. After 2.000057 seconds of drained idle,
GPIO17 read HIGH. The sixth control request pulled GPIO25 LOW, but GPIO17 did
not acknowledge within 500 ms; the request never reached SPI. Only five of the
seven required control requests completed. Earlier INT LOW acknowledgements
could have been pending traffic, so they cannot prove delivery of the WAKE
transition to the sensor. The CS-only job failed at product ID startup, leaving
its stream metrics untested. Both jobs closed their resources.

A separate metadata defect was reproduced and corrected: the device returned
one 16-byte F8 product record followed by a packet containing three more F8
records. Those are software components, consistent with
[CEVA SH-2 `getProdIdRx`](https://github.com/ceva-dsp/sh2/blob/master/sh2.c),
which normally collects four product IDs. The driver previously overwrote the
first identity with the next component and ignored the remaining batched IDs.
It now retains the first response and all component records; the independent
analyzer compares component identities across resets. This correction does
not resolve or waive the observed idle wake failure.

ToddlerBot uses Adafruit I2C and the same gyro/game-vector features, with no
SPI PS0 wake path. WildRobot uses the same SPI mode/reset/startup timing but
ignores a failed INT wait. WR2 retains the measured wake requirement because
the CS-only comparison did not establish successful idle control traffic.

For a multimeter, first power off and verify continuity from Pi physical pin
22 to PS0/WAKE and pin 11 to INT. Check PS0 is not directly tied to 3.3V before
driving it LOW; a pull-up resistor is distinct from a direct connection.
Restore power, clip the meter's ground lead to board GND, and check PS1 is
approximately 3.3V. Use the campaign's existing snapshot for a steady LOW window:

```bash
uv run --extra dev --extra sim python -m wr2.agents.bno085_test_loop meter --latest
```

Wait for `MEASUREMENT ONLY`. This diagnostic initializes transport without
enabling sensor reports, drains startup traffic and holds PS0 LOW for twenty
seconds. It does not require gyro/game-vector feature acknowledgements. If SPI
startup/draining fails after GPIO setup, or INT is already LOW, the window is
labelled `WIRING VOLTAGES ONLY`: it can check physical voltage delivery but
cannot establish idle wake recovery. During the window measure board PS0,
board INT and Pi physical pin 11 relative to GND:

| Observation | Implication |
|---|---|
| Pi GPIO25 reads LOW but board PS0 stays near 3.3V | Inspect PS0 wire, strap and board routing. |
| Board PS0 is near 0V but board INT stays near 3.3V | The external WAKE level reaches the pad; investigate board/strap/internal wake behavior. |
| Board INT is near 0V but Pi pin 11 or GPIO17 reads HIGH | Inspect the INT connection and header mapping. |
| PS0, board INT and GPIO17 all go LOW | The wake path responds in this measurement; repeat qualification to reproduce the earlier failure. |

The command releases PS0 and closes resources on completion/interruption. It
records no qualification pass and leaves campaign state unchanged. Preserve the
meter readings as the next physical observation. A fresh `run` from the updated
committed Mac checkout deploys the metadata correction; the existing campaign's
worktree remains on its originally tested revision.

The meter samples INT every 0.5 ms until the first LOW and emits a `wake_timing`
JSON record with `first_int_low_ms`, `last_int_high_ms`, `max_poll_gap_ms` and
`idle_verified`. These are Pi host observation times relative to the GPIO LOW
write; scheduler delays are reflected in the observed polling gap. The normal
driver still waits 500 ms after its 2 ms wake settling interval.
`last_int_high_ms` is null when no HIGH sample was observed after driving LOW.

A console trace that reads HIGH at `hold_s=0` and LOW at `hold_s=1` establishes
only a roughly zero-to-one-second observation window. It cannot distinguish a
prompt response from one beyond the driver's timeout. A valid baseline and
the timing record are needed before considering a timeout change. This meter
mode starts without sensor reports, so passing it also does not establish wake
recovery after disabling an active gyro/game-vector stream.

RPi.GPIO's `This channel is already in use` warning describes an existing
alternate pin function or output configuration, not a process identity; see
[RPi.GPIO `setup_one`](https://github.com/sarnold/RPi.GPIO/blob/master/source/py_gpio.c).
For example, CE0 may have been configured by the kernel SPI driver. The SPI
ownership check/shared device lock remains in force, and warnings stay visible.
A feature-8 timeout is a separate control failure; it remains a qualification
failure in the normal probe and no longer prevents this voltage measurement.

### Nine feature-ack failures in the Git-deployed campaign

Campaign `imu_20261215_181732_8b8fab` reached product identification in all nine
attempts but received neither an FC feature acknowledgement nor a sensor stream.
It tried 50 kHz/1 MHz, GPIO/CS-only and zero/two-byte header tolerance. Revision
`29e2344` completed all four product IDs before enabling reports; attempts
0007–0009 still failed. Attempt 0009 was CS-only, so a requested GPIO reproduction
at 1 MHz/zero preamble corresponds to attempt 0008's profile.

These captures locate the failure at the first FD feature transaction. An idle
null receive header is allowed by SHTP and does not prove a wiring fault or a
successful write at the sensor pads. A multimeter can check MOSI continuity
(Pi pin 19 to ADDR/MOSI), CS continuity (pin 24 to CS), ground and supply/strap
voltages with the appropriate power-off/live measurement steps. It cannot
decode a 1 MHz SPI frame.

The agent withdrew a single-transfer experiment because the simulated board
assumed separate header/payload calls. That is a test-model limitation, not
physical evidence against the experiment. The model now accumulates MOSI bytes
while CS is asserted and validates SHTP on release, independently of transfer
chunking. The next bounded experiment clocks the complete packet in one SPI
call, following [Adafruit's SPI write implementation](https://github.com/adafruit/Adafruit_CircuitPython_BNO08x/blob/main/adafruit_bno08x/spi.py).
It releases WAKE after asserting CS and retains the measured wake requirement.
SHTP does not establish that the former split write was invalid; hardware
retesting is required, and no acceptance limit is relaxed.

The instrument constraint is now carried into agent reviews. If the bounded
experiment and continuity/voltage checks still leave the failure ambiguous,
board-pad waveform capture may be needed to distinguish delivery from receive
handling. No software fix or absence of further possible fixes can be inferred
from the nine failed profiles alone.

### Continuous-write experiment: attempts 0010–0013

All four artifact bundles and their source hashes independently match revision
`53f9354`. The experiment completed the product query before feature setup and
sent each control packet in one continuous SPI transfer:

| Attempt | Mode | Baudrate | Failure |
|---|---|---:|---|
| 0010 | GPIO | 1 MHz | Feature-8 acknowledgement timeout |
| 0011 | GPIO | 50 kHz | Feature-8 acknowledgement timeout |
| 0012 | CS-only | 50 kHz | Product-ID timeout |
| 0013 | CS-only | 1 MHz | Feature-8 acknowledgement timeout |

The three feature failures received all four product IDs first, then recorded
a completed `FD 08` request for a 20,000-us interval. No FC acknowledgement or
sensor report followed. GPIO attempts recorded INT-low wake observations.
Every job closed its resources. Streaming was never tested: report rates and
gaps remain null, not measured zeroes.

This falsifies the tested hypothesis that continuous writing alone resolves
the feature failure. It does not prove a wiring fault, sensor defect, or correct
physical delivery of the 21-byte feature frame. Null MISO headers are permitted
by SHTP. The CS-only readiness difference also limits that comparison; it does
not explain the GPIO failures, which already wait for INT.

The pause for physical measurements is appropriate. With power removed, check
the connection endpoints in the wiring table, prioritizing MOSI (Pi pin 19 to
ADDR/MOSI), CS (24 to CS), WAKE (22 to PS0), INT (11 to INT) and common ground.
Connected wire endpoints should have near-zero resistance. Check for direct
unintended shorts and a remaining PS0-to-3.3V strap. With power restored, measure
board supply and PS1 near 3.3V, then use `meter --latest` to record board PS0,
board INT and Pi pin 11 during the LOW window. Its no-report wake condition is
distinct from the failed feature transaction.

Correct static measurements would rule out those tested static explanations,
but a multimeter cannot establish SPI frame delivery or FC response timing at
1 MHz. If the failure persists after those checks, board-pad waveform capture
with an additional suitable instrument may be necessary. Keep all captures and
acceptance gates; no further parameter sweep is justified by these results.

### Continuity, PS1 and no-report wake measurement

The user verified continuity on the priority signal paths and measured PS1 at
3.3V after power-on. The no-report meter diagnostic recorded a HIGH INT baseline
and `idle_verified: true`, then:

- Last observed INT HIGH: **0.027611 ms** after the LOW command.
- First observed INT LOW: **0.634142 ms**, approximately 634 microseconds.
- Maximum pre-response polling gap: **0.606531 ms**.

These host observations bracket the transition within the polling interval and
show a response under 1 ms in the tested no-report state. They give no basis for
extending the driver's 500 ms wait. They also argue against a permanently stuck
HIGH GPIO17. They do not prove the physical 21-byte SPI feature frame or recovery
after disabling an active gyro/game-vector stream; board-pad PS0/INT voltages
were not supplied in this result.

One ToddlerBot-aligned software comparison remains: the thirteen campaign
attempts stopped at the first game-vector feature (FD 08), so gyro configuration
was never tried after those failures. ToddlerBot `toddlerbot/sensing/IMU.py`
enables gyro before game rotation. WR2 now uses that order (FD 02 then FD 08),
retaining the same 20,000-us intervals and all acknowledgement/stream gates.
This is a bounded test of initialization order, not a claim that the sensor
requires a gyro subscription for fusion. If gyro also fails, it points to a
general feature transaction problem; if gyro succeeds and game vector fails,
the capture will discriminate the fusion request from general control delivery.

### Gyro-first result: attempt 0014

The artifact and source hashes independently match `7e33629`. All four product
IDs arrived, followed by the correct FD 02 request for a 20,000-us gyro interval.
GPIO wake was acknowledged and the write completed, but no FC acknowledgement
or sensor report followed. Setup failed at gyro report 2, before game-vector
configuration. Cleanup succeeded and streaming rates/gaps remain untested.

This rejects initialization order as the sole explanation at the tested GPIO,
1 MHz, zero-preamble profile. Together with the preceding game-vector failures,
it points to the feature transaction or its response rather than a fusion-only
dependency. It does not identify sensor rejection versus on-wire delivery or
receive-path failure. ToddlerBot's gyro-first ordering is now followed, while
its I2C transport cannot establish correctness of the WR2 SPI path.

The agent correctly requests the still-missing board-pad measurements. Its
statement about the 0.607-ms polling gap needs a qualification: that gap prevents
an exact falling-edge timestamp, but a first LOW observed by 0.634 ms clearly
falls inside the 500-ms wait in the tested no-report state. No timeout extension
is supported, and the already verified continuity/PS1 checks need not be repeated.

Next measure the board's actual 3.3V supply, plus board PS0, board INT and Pi
physical pin 11 during `meter --latest`'s LOW window, all relative to board GND.
PS1 at 3.3V does not substitute for a supply measurement. If the supply is stable
near 3.3V and the three signal points match near 0V, the tested static electrical
explanations lose support; a dynamic SPI capture then becomes the next useful
evidence. A multimeter cannot verify the complete 21-byte feature frame.

## Development verification and sources

```bash
uv run --extra dev pytest tests/test_probe_bno085.py tests/test_runtime.py tests/test_setup_imu.py
```

Fake SPI tests exercise fixed/GPIO wake, product parsing, feature acknowledgements,
full-duplex input, sequence wrap, stationary freshness, stalls, idle recovery,
interrupt cleanup and GPIO25 isolation. Hardware is tested only when the probe
is run on the Pi.

References: local WildRobot `runtime/docs/bno08x_rpi_install_and_test.md`,
`runtime/scripts/probe_bno085_spi_raw.py`, and
`runtime/wr_runtime/hardware/bno085.py`; the original Adafruit SPI path;
[BNO08x datasheet, SPI wiring and wake](https://cdn.sparkfun.com/assets/1/3/4/5/9/BNO080_Datasheet_v1.3.pdf#page=18)
and [SparkFun protocol-selection guide](https://learn.sparkfun.com/tutorials/qwiic-vr-imu-bno080-hookup-guide/all).
