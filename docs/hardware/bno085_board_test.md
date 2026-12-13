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
Default transport is SPI0 CE0, mode 3, **50 kHz**, with up to **two leading
preamble bytes**, matching the WildRobot board profile.

Use `--wake-mode gpio` explicitly for clarity. A GPIO output must not pull down
against a direct 3.3V connection. Do not change wiring while powered.
For the alternative fixed-PS0 WildRobot wiring, use `--wake-mode fixed` and
`spi.wake_pin: null`; that mode leaves GPIO25 untouched and validates CS
requests through their product/feature responses.

## Run on Raspberry Pi 4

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

For a failure, inspect its stage and the preceding packet hex. All-FF or invalid
headers usually indicate mode, MISO/MOSI, CS or power wiring issues. Product/
feature timeouts distinguish startup/control problems from missing or stale
streams. `protocol_ok` can be true while fusion/readiness or stream checks fail.

Times measure **host monotonic receipt**, not independently calibrated sensor
acquisition latency. Gyro means/SDs are descriptive unless the board stayed
still. Product metadata establishes protocol compatibility, not authenticity
of Taobao silicon. A pass does not establish physical orientation accuracy,
Pi timing under three servo buses, or walking/thermal qualification.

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
