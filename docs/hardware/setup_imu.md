# Set up the BNO085 robot axes

This page describes legacy BNO085 builds. The default hardware template now
uses the ICM-45686; follow [ICM calibration and runtime integration](icm45686_runtime.md).
`setup_imu` selects the ICM axis tool when `imu.sensor: icm45686` is configured.

Run on the Raspberry Pi using the existing SPI BNO085 connection. Stop the
policy runtime before opening SPI/GPIO. Support the torso and rotate it manually.

```bash
uv sync --locked --python 3.10 --extra runtime
uv run --no-sync python -m wr2.tools.setup_imu
```

The script reads SPI pins, speed and report rate from
`wr2/descriptions/wr2/motors.yml`. Use `--config PATH` for a different hardware
file. Motor IDs and zero units can still be unmeasured during IMU setup.

First run the [board/driver probe](bno085_board_test.md). For the current
PS0/WAKE-to-GPIO25 and PS1-to-3.3V wiring, set `spi.wake_pin: 25` in the file.
Use null only for the alternative fixed PS0/PS1-to-3.3V wiring.
The pins are CS GPIO8, INT GPIO17 and RESET GPIO27, with
50 kHz SPI and 50 Hz sensor reports. The tool uses the same SPI driver and
background reader as the runtime, with raw sensor-frame values during capture.

## Calibration sequence

The robot frame is **+X forward, +Y left, +Z up**. Choose `c` to measure the axes.
Each step captures one second while still, followed by two seconds of motion:

1. **Positive Z:** yaw left, counter-clockwise viewed from above.
2. **Positive Y:** pitch down, nose down.
3. **Positive X:** roll right, right side down.

At `START`, rotate 30–45 degrees once in the indicated direction, then hold the
pose until `STOP`. Return to the starting pose during the two-second pause
between steps. Read the full sequence before choosing `c` so you are ready for
the timed captures.

The script subtracts the still-capture gyro mean for axis inference, integrates
using actual report timestamps, and reports the rotation angle, dominant sensor
axis and observed fresh gyro rate. Duplicate reports do not count as new samples;
stale orientation and gyro reports are checked independently.
Both streams must remain fresh because the policy observes orientation and
angular velocity.

This follows WildRobot's signed-axis mapping: each torso axis selects one signed
sensor axis. Mount the sensor with its axes aligned to the torso axes. The tool
requires at least 0.5 radians of motion and dominant-axis alignment of 0.85,
matching WildRobot's thresholds. Repeated sensor axes and left-handed maps are
rejected. Choose `c` to repeat a rejected capture.

After all three axes pass:

- `s` saves the measured map and exits.
- `c` repeats calibration.
- `q` exits without saving the measurements.

Use Ctrl-C to interrupt a timed capture. Exits and failures stop the background
reader and release its SPI/GPIO resources.

## Saved configuration

An example map matching the current CAD mount is:

```yaml
imu:
  axis_map: ["+Z", "-X", "-Y"]
  axis_map_measurements:
    body_x: [0.0, 0.0, 1.0]
    body_y: [-1.0, 0.0, 0.0]
    body_z: [0.0, -1.0, 0.0]
```

This means torso X uses sensor +Z, torso Y uses sensor −X, and torso Z uses
sensor −Y. Measure your actual installation rather than copy the example.
The saved vectors document the measured sensor-frame rotation axes.

The runtime converts `imu.axis_map` to a sensor-to-torso quaternion and applies
it to both orientation and angular velocity. A missing/null map uses the
exported model mount. The model and policy bundle keep their original mounting
contract; physical readings still become the same torso-frame policy inputs.

Saving updates `motors.yml` atomically without a `.bak` file. It preserves servo
IDs, zero units, direction, SPI settings and timing qualification. Axis
calibration does not establish the runtime's timing performance.

Implementation references: local WildRobot
`runtime/scripts/calibrate.py::_measure_axis_once` and
`_solve_axis_map_from_measurements`, and ToddlerBot's
`toddlerbot/sensing/IMU.py`. See the [ToddlerBot paper](https://arxiv.org/abs/2502.00893)
for its physical runtime.
