# Set up HTD-45H servos

Run on the Raspberry Pi and stop the policy runtime before opening the board's
serial port. Move and calibration modes support multiple connected servos with
unique IDs. ID updates require exactly one physical servo connected.

```bash
uv sync --locked --python 3.10 --extra runtime
uv run --no-sync python -m wr2.tools.servo_setup
```

Use `--config PATH` to select a different hardware file. The default is
`wr2/descriptions/wr2/motors.yml`; an absent file is initialized from the tracked
`motors.yml.example` after assigning detected ports to board names.

`motors.yml` holds the physical robot configuration. To initialize it
explicitly before running setup, copy the template once from the checkout root:

```bash
cp -n wr2/descriptions/wr2/motors.yml.example wr2/descriptions/wr2/motors.yml
```

The interactive sequence is:

1. Automatically enumerate online USB serial ports, preferring stable Linux
   by-id/by-path names, and resolve their saved board mappings.
2. Display only unassigned ports and assign each to `left_leg`, `right_leg` or
   `upper_body`, then save the mappings. When all ports are assigned, startup
   goes directly to the menu. Board assignment does not require any servo.
3. Choose **1: update ID**, **2: move servo**, **3: reassign board port**,
   **4: calibrate_unit**, or **q: quit**.

Option 3 first selects a board port, then changes its board name and saves the
mapping.
Its previous role's port is cleared to avoid duplicate assignments. Other joint
IDs and calibration values are preserved; routing changes invalidate timing
qualification. The new board name also selects the joint list for ID setup.

Option 1 first lists the available ports and asks which board to use. It opens
and scans only that board and rejects zero or multiple responding IDs.
A rejected ID update returns to the setup menu without
writing any servo ID. ID setup accepts 0–253, including zero. Select a joint
from the chosen board to
save the verified ID into its mapping. The tool requires `SET <id>`, checks that the new
address responds and the old address disappears, and rescans before saving.
It refuses duplicate IDs assigned to another configured joint. It does not infer
which physical joint an unknown servo belongs to.

Position setup accepts integers 0–1000. It reads the servo's EEPROM angle limits,
requires position-control mode and healthy voltage/temperature, then moves to
the entered position. It uses WildRobot's 20°/s isolated-servo speed,
checks the reached encoder position, and holds torque while asking for the next
target. It unloads
on return, failure, Ctrl-C, SIGTERM or SIGHUP. ID-only inspection leaves torque
unchanged. No broadcast ID writes or motion commands are used.

Options 2 and 4 scan all connected assigned boards and list every responding
servo ID with its joint name from `motors.yml` and detected board name, without
asking for a board port. Duplicate IDs across boards are rejected before motion;
use option 1 on the affected board to change an ID. Calibration initializes the
connected servos before displaying this selection prompt. Select the actual
servo ID, rather than the list position; `q` returns to the setup menu. IDs without a mapping display as
`unassigned`; they can move in raw units but require a joint mapping before
calibration. These modes do not enforce a single-servo connection.

Option 2 opens the continuous move loop for the selected servo. It displays the
detected
servo's joint
name from `motors.yml`, ID and current position; IDs without a saved joint
mapping are shown as `unassigned`. Enter an integer from 0 to 1000 to move.
After each move, the tool reads and reports the target, measured position and
error, then immediately asks for another unit value. No extra Enter or movement
confirmation is required. Invalid inputs or targets outside EEPROM limits are
rejected and the prompt repeats.

The servo holds torque between moves. `q` exits move mode, unloads the servo and
returns to the setup menu; use `q` again to exit setup. Interruptions and failed
readback or health checks also unload after motion begins. Exiting before any
target leaves the existing torque state unchanged. The tool scans all IDs during
servo selection and verifies the selected ID before each subsequent move.
Movement and torque commands address only the selected servo.

## Calibrate the unit for joint zero

Support the torso with the legs free to move during calibration. When the robot
stands on both feet, ground contact and body weight can resist a hip-roll jog
and prevent the servo from reaching its target. Align the joint without forcing
the powered servo against a hand or fixture.

Option 4 requires a saved joint-to-servo-ID mapping for every responding servo
across the connected assigned boards. It first initializes all of them to their
own saved `zero_unit` values and verifies their readback. An unset/null zero uses the
previous nominal starting target of 500, with an explicit message; initialization
does not save that fallback as a measured zero. Saved zero 0 is used directly.

Only after initialization completes does the tool list IDs and ask which one
to calibrate. The selected servo starts from its initialized target, while the
others hold their zero targets. Align that joint with its MJCF zero pose using
these raw-unit commands:

```text
a  increase 1 unit
A  increase 3 units
d  decrease 1 unit
D  decrease 3 units
c <unit>  move directly to an absolute unit value [0–1000]
s  save the current absolute target unit
q  exit without saving unsaved changes
```

For example, `c 507` moves to 507 units and confirms the encoder readback.
Press `s` to save `zero_unit: 507`; `q` exits without saving unsaved changes.

The list repeats after every action, including save. Torque stays on while
jogging; exiting the option or an error unloads all servos it initialized.
Cancellation at the ID-selection prompt also unloads the initialized set.
Existing electrical limits,
position-mode, health and encoder-readback checks apply to each move.
The target only advances after a successful move; rejected targets leave it
unchanged. These keys operate on raw units independently of the shared direction.

After a move, options 2 and 4 wait for the commanded duration plus 250 ms.
Verification requires **three consecutive readings within ±5 units** (±1.2°).
The initial window allows five readings, with 100 ms between checks. A valid
position outside tolerance resets the consecutive count. For example, at target 491,
`497 → 494 → 494 → 494` passes on the fourth reading.

If the first window ends without three good readings, verification retries
up to three times, with five readings per retry. The servo keeps its existing
target. A streak can continue across windows. The maximum is 20 readings
and 1.9 s of additional pauses, plus USB transaction time. A torque fault,
invalid encoder value or missing or unsafe voltage or temperature stops the
move immediately. On exhaustion the tool reports the position history, torque,
voltage, temperature and stored command when available, then unloads without
saving. Pressing `s` still requires an immediate in-tolerance readback.

Setup, IMU zeroing, runtime and SysID share [ServoIO](../../wr2/actuation/servo_io.py).
Each read or write gets one attempt and **up to three retries**. Four missing
replies on a required reading stop alignment. Zero and torque-off are valid
replies. Confirmed torque loss during a hold stops the operation immediately.
Communication retries are separate from the settling windows. Scanning all
addresses twice can take about 17 seconds per board.

ToddlerBot's `toddlerbot/actuation/src/dynamixel_control/dynamixel_client.cpp`
supports bounded retries for bulk reads and torque changes. WR2 checks each
HTD servo individually. A short write can be resent. After an uncertain
move write, the driver reads the stored target and duration before resending.
It verifies torque changes by reading torque state and ID changes by probing
both addresses. An unknown result stops the operation. A complete timed move
write has no acknowledgement, so measured position still determines settling.

The 100 ms interval follows WildRobot's `runtime/scripts/calibrate.py` read
retry cadence. The settling requirement comes from the observed WR2 right
hip pitch response. ToddlerBot's Dynamixel zero capture uses a different
motor interface. These checks apply only to setup and calibration.

For example, starting from a saved or nominal target of 500, `a`, `a`, `A`, `s` saves:

```yaml
left_knee_pitch:
  id: 13
  zero_unit: 505
```

The stored `zero_unit` is the absolute commanded target, with encoder readback
reported separately. `zero_unit` always represents MJCF joint angle 0 radians;
there is no separate center angle or calibration flag. A null `zero_unit` means
the zero reference is still unmeasured. Pressing `s` accepts the manually aligned
zero reference; the script cannot infer physical alignment from encoder values.
Other joint records, the shared direction and timing qualification are preserved.
Saving keeps the option open; `q` discards later unsaved changes and retains any
earlier saves. Quit does not restore the previous physical position.

This follows the physically referenced zero-calibration approach in local
ToddlerBot `tools/calibrate_zero.py` and WildRobot's interactive offset
calibrator; the absolute-target storage and 1/3-unit controls are the requested
WR2 workflow. See the [ToddlerBot paper](https://arxiv.org/abs/2502.00893).

## Range confirmation

The HTD-45H Bus Servo User Manual, **page 5**, specifies **0–1000 = 0–240°**.
Pages 14 and 18 place **500 at 120°**. Independently, Hiwonder's Bus Servo
Communication Protocol, **page 4**, specifies the same range for
`SERVO_MOVE_TIME_WRITE`, with **0.24° per unit**. Protocol page 5 permits IDs
0–253 and documents persistent ID-write command 13. These local vendor PDFs
are in `~/projects/wildrobot/docs/HTD-45H Serial Bus Servo/`.

The servo's configured angle limits can be narrower, and attached mechanisms
have their own usable travel. This tool enforces the read EEPROM limits and
does not widen them.
Position readback is signed according to protocol page 13, so negative readings
are displayed correctly; motion setup requires a current position within 0–1000.

Address scans count responding IDs. Servos sharing an ID can collide on the bus,
so scanning cannot prove physical isolation. The manufacturer explicitly requires
one connected servo during ID programming; confirm this physically.

## Saved configuration

```yaml
direction: null  # Shared by all servos; set +1 or -1 after measurement.
boards:
  left_leg:
    port: /dev/serial/by-id/usb-YOUR_BOARD
    joints: [left_hip_pitch, left_hip_roll, left_hip_yaw, left_knee_pitch, left_ankle_pitch, left_ankle_roll]
motors:
  left_hip_pitch:
    id: 20
    zero_unit: null
```

The script preserves the shared direction, other joints, SPI settings and calibration values. A new
joint/ID assignment clears that joint's `zero_unit` and invalidates timing
qualification; an unchanged assignment preserves existing values.
Configuration writes are atomic and update `motors.yml` directly. Setup establishes
addressing; the runtime still requires complete, verified physical calibration.

## Test the shared direction

The top-level `direction` maps raw servo units into the exported MJCF joint-angle
convention for all servos. Positive training actions increase the requested
joint angle; the hardware adapter then applies this shared unit polarity.
`servo_setup` itself commands raw units, so it works while `direction` is `null`.

For `left_knee_pitch`, the exported home axis points approximately along torso
`-Y`. Moving the model joint from 0 to -10 degrees bends the lower leg backward.
This is negative rotation about the exported axis. It looks like positive curl
about the Onshape connector's `+Y` arrow because the exporter flips the knee
frame when converting its parent-first mate order into the kinematic tree.

Measure the electrical sign rather than infer it from that mate-angle example:

1. Support the robot with the left knee slightly bent, inside its joint range,
   rather than at the straight-leg endpoint.
2. Run `servo_setup`, select the knee's servo ID in option 2, note its current raw
   position, and increase
   it by a small amount, such as five units (1.2 degrees), within EEPROM limits.
3. If the knee moves toward straight, its MJCF angle increases: set the shared
   `direction: 1`. If it bends further backward, its angle decreases: use
   `direction: -1`.
4. Return to the baseline raw position. Repeat a hip test against that hip's
   exported positive rotation to confirm the common convention.

`zero_unit` remains the per-joint raw unit at model angle zero. The shared
direction does not change the trained action center or MJCF axes. Leave it `null`
until the physical test decides the sign; the software checks cover both values.

Implementation references: local WildRobot
`runtime/scripts/{calibrate,set_sysid_servo_id}.py`, WR2's HTD-45H bus driver,
and the [Hiwonder HTD45H technical thread](https://forum.hiwonder.com/t/htd45h-tecnical/393).
