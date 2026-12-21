# ICM-45686 timing diagnosis after the buffered repeat

The raw artifacts for `icm45686_20261219_185401_b18154` match the remote job
hashes and revision `ae54dc7`. Independent Mac decoding confirms the failure:

| Cycle | Host report rate | Median interval | 99th percentile | Maximum gap |
|---|---:|---:|---:|---:|
| 1 | 201.663Hz | 5.045ms | 5.249ms | **55.848ms**, failed |
| 2 | 201.829Hz | 5.043ms | 5.219ms | 6.645ms |
| 3 | 201.711Hz | 5.043ms | 5.221ms | 40.880ms |

Cycle 1's gap is between reports 10978/10979 (one-based), 54.392–54.448s into
capture. Cycle 3's gap is between reports 4743/4744, 23.500–23.541s into capture.
Identity, register readback, raw decoding, IRQ and idle/resume checks pass.
There is no evidence here requiring a wiring change.

Events are already buffered until the sensor closes. The smaller maximum gap
does not prove what caused either pause. No per-call or garbage-collection
trace exists in this capture, so scheduling, kernel SPI waits and Python
execution/collection remain unresolved. All timing gates stay unchanged.

The user confirmed that the board was on a vibrating surface. Cycle 1 gyro
STD is 0.0246–0.0454rad/s with a peak vector norm of 0.604rad/s; this is not a
stationary noise measurement. Cycle 2 contains concentrated disturbances
around 20–25s and 40–45s. These samples must not set gyro bias or training noise.
Use an untouched rigid surface for the next raw test and calibration.

## Confirmed collection bottleneck and bounded capture

The rigid-surface diagnostic run `icm45686_20261219_193037_3ee526`, revision
`5e441ed`, verifies the cause of its two large gaps. Artifact and source hashes
match, and independent decoding reproduces the results:

| Cycle | Largest report gap | Generation-2 GC wall time | GC thread CPU time | Gap covered by GC |
|---|---:|---:|---:|---:|
| 1 | **59.058ms** | 57.434ms | 57.446ms | **97.25%** |
| 2 | 6.380ms | No ≥10ms collection recorded | — | — |
| 3 | 39.346ms | 37.870ms | 37.723ms | **96.25%** |

The first pause is between reports 10942/10943, 54.214–54.273s into capture.
The third-cycle pause is between reports 4565/4566, 22.618–22.658s into capture.
GC runs inside the timed status-register read. The read and sample-call traces
contain this same collection interval; they are not independent SPI delays.
CPU time nearly equals wall time. These traces establish collection as the
dominant cause in this run; the earlier uninstrumented pauses remain unattributed.

The previous capture retained two dictionaries and two vector lists per sample.
Full collection scans that growing live object graph even when it reclaims
only a few unreachable objects. Moving JSON writes after acquisition left this
allocation problem in place.

ToddlerBot's IMU thread retains only `latest_state`. Its policy runner retains
session observations and NumPy arrays at the policy rate, then processes logs
afterward. It neither disables GC nor enforces a 50ms IMU limit. WR2's production
worker already follows the bounded latest-reading design. The raw qualification
probe must additionally preserve every sample, so it now uses preallocated
NumPy structured storage rather than retaining Python dictionaries during
acquisition. This is a diagnostic-storage change supported by the measured
collection bottleneck; it changes neither robot-size normalization nor policy timing.

Each report copies its raw bytes, original decoded values, receive timestamp,
status and IRQ into an 80-byte numeric record. The buffer is allocated and its
pages touched before opening SPI; a 60s capture reserves about 1.92MB, providing
capacity at twice the configured 200Hz rate. Exceeding capacity fails the test
and preserves captured data. After sensor close, the probe constructs JSON
records, computes the existing metrics and writes the same artifacts. Previous
cycle records are released before the next capture. GC remains enabled.

A local replay of the regression sensor grew by 43,143 tracked objects between
approximately reports 100 and 11000 with the previous implementation, versus
zero with preallocated capture. The regression test fails against the previous
code and passes with the change; it also verifies bounded live state across
two cycles and preservation of all reports. This is software evidence, not a
measurement of Pi latency. Repeat the diagnostic 3×60s soak, then an ordinary
soak and production-worker/full-runtime qualification.

The existing 50ms gate is retained for a comparable retest. It is a provisional
WR2 criterion, not a ToddlerBot rule or a measured walking-stability limit.

## Verified bounded-capture result

`icm45686_20261219_195224_a43e04`, revision `6db9ea2`, passes all three
60-second cycles with timing diagnostics enabled. Artifact/source hashes match
the recorded revision, and independent raw decoding confirms every gate:

| Cycle | Samples | Host rate | Maximum report gap | Recorded ≥10ms timing events |
|---|---:|---:|---:|---:|
| 1 | 12109 | 201.825Hz | 7.929ms | 0 |
| 2 | 12109 | 201.825Hz | **9.378ms** | 0 |
| 3 | 12109 | 201.825Hz | 6.176ms | 0 |

All 36,327 reports are preserved. Identity, configuration readback, IRQ,
idle/resume and cleanup checks pass. Gravity magnitude is 1.00623–1.00633g.
Whole-cycle gyro STD is 0.00070–0.00195rad/s; these values describe this bench
capture, not walking noise. No traced GC/read/poll/sample interval reaches
10ms. This does not mean that no smaller collections occurred.

The largest gap fell from 59.058ms in the preceding diagnostic run to 9.378ms.
This verifies removal of the observed collection bottleneck for this 180s raw
probe while retaining 200Hz acquisition and the unchanged gates. It does not
qualify the fused orientation worker, all-bus/ONNX runtime, or walking.
The ordinary confirmation below completes the raw timing checks. Perform measured
gyro/accelerometer and mount calibration, then production-worker and full read-only checks.

### Uninstrumented confirmation

`icm45686_20261219_195928_e27bfa`, also revision `6db9ea2`, passes three more
60s cycles with `diagnose_timing: false`. Artifact/source hashes and independent
raw analysis confirm 12,109 reports in each cycle (~201.824Hz), with maximum
gaps of **8.538, 7.340 and 5.897ms**. Identity, register readback, IRQ,
idle/resume and cleanup all pass. Gravity magnitude remains 1.00613–1.00621g;
whole-cycle gyro STD is 0.00069–0.00099rad/s. No calibration values are inferred
or installed from this result.

Together the two confirmations cover 72,654 reports and six measured minutes.
The raw-probe timing investigation is complete for this setup. Continue with
gyro bias, six-position accelerometer calibration, physical robot axes, the
production fused-orientation worker and full read-only runtime qualification.

### Mounted-torso confirmation

`icm45686_20261221_060646_2213d1`, revision `e5951b4`, passes three 60s cycles
after the ICM is mounted in the torso. Independent raw analysis and
artifact/source hashes confirm:

| Cycle | Samples | Host rate | Maximum gap |
|---|---:|---:|---:|
| 1 | 12110 | 201.832Hz | 5.999ms |
| 2 | 12109 | 201.821Hz | **7.157ms** |
| 3 | 12109 | 201.819Hz | 6.066ms |

All 36,328 reports are preserved and identity/configuration, IRQ, idle/resume
and cleanup gates pass. Mounted raw timing is confirmed. The stationary gyro
mean magnitude is ~0.0051rad/s; gravity magnitude is 1.01562–1.01579g. Do not
infer mounting angles or accelerometer calibration from this single pose.
Continue with [dedicated calibration](icm45686_calibration.md).

## Diagnostic retest

Use the existing [SPI wiring](icm45686_board_test.md#wiring-for-the-supplied-module-labels),
at the same mode/rate/duration. The new flag adds timing observations only:

```bash
uv run --extra dev python -m wr2.tools.probe_icm45686 run \
  --host wrdev.local --duration 60 --cycles 3 --diagnose-timing
```

Every pause >=10ms generates an in-memory `timing` event in `samples.jsonl`.
Mac `analysis.json` includes the events with times relative to capture start:

- `between_polls`: time between the previous sample call returning and the
  next call starting, including sample bookkeeping and the requested 0.5ms sleep.
- `register_read`: time inside a register read, identifying status or data
  register and byte count. It includes the SPI syscall and any scheduling pause
  during the call; it cannot distinguish those causes by itself.
- `sample_call`: complete GPIO/status/data/decode time for one poll.
- `gc`: Python collection duration and generation, plus object counts.

Each event has wall duration and calling-thread CPU duration. Long wall time
with little CPU time supports an off-CPU wait or preemption; comparable CPU
time supports work in that thread. An overlapping `gc` event identifies a
collection interval, including any preemption during collection. Overlapping
events are nested intervals and must not be summed as independent pauses.
Hooks are removed on normal completion and failures. All JSON/disk writes
remain outside acquisition. The trace adds small clock/callback overhead;
follow any timing fix with an ordinary uninstrumented soak.

Both instrumented and ordinary confirmations above pass. Follow them with
[calibration and production-worker verification](icm45686_runtime.md).

ToddlerBot's local `toddlerbot/sensing/IMU.py` uses a separate 200Hz acquisition
thread. WR2 preserves that architecture and its 50Hz policy contract. The
diagnostic flag changes neither production-worker scheduling nor training.
References: [Python GC callbacks](https://docs.python.org/3/library/gc.html#gc.callbacks),
[thread CPU time](https://docs.python.org/3/library/time.html#time.thread_time),
and [ToddlerBot paper](https://arxiv.org/abs/2502.00893).
Numeric-buffer reference: [NumPy structured arrays](https://github.com/numpy/numpy/blob/main/doc/source/user/basics.rec.rst).
