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

The next result should determine a concrete change rather than removing the
50ms gate, disabling garbage collection, changing SPI speed or adding FIFO
without evidence. Follow a successful raw soak with
[calibration and production-worker verification](icm45686_runtime.md).

ToddlerBot's local `toddlerbot/sensing/IMU.py` uses a separate 200Hz acquisition
thread. WR2 preserves that architecture and its 50Hz policy contract. The
diagnostic flag changes neither production-worker scheduling nor training.
References: [Python GC callbacks](https://docs.python.org/3/library/gc.html#gc.callbacks),
[thread CPU time](https://docs.python.org/3/library/time.html#time.thread_time),
and [ToddlerBot paper](https://arxiv.org/abs/2502.00893).
