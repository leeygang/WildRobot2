"""Suspended standing encoder checks and queued terminal output for trials."""

from collections import defaultdict, deque
from contextlib import contextmanager
import os
from queue import SimpleQueue
import sys
from threading import Thread
import time

from wr2.actuation.servo_io import RETRIES, SafetyTimeout
from wr2.tools.servo_setup import POSITION_TOLERANCE as TOLERANCE, STABLE_READINGS

MAX_TRACKING_UNITS = 15
# One settling tolerance of headroom for *checking*, never for accepting
# an unconfirmed position or commanding a corrective motion.
MAX_RECHECK_UNITS = MAX_TRACKING_UNITS + TOLERANCE


def print_warning(message):
    """Color only terminal output. Reports and redirected streams stay plain."""
    line = f"WARNING {message}"
    if (
        sys.stdout.isatty()
        and "NO_COLOR" not in os.environ
        and os.getenv("TERM") != "dumb"
    ):
        line = f"\033[33m{line}\033[0m"
    print(line, flush=True)


@contextmanager
def terminal_stream():
    """Keep SSH terminal I/O off the 50 Hz control thread."""
    messages = SimpleQueue()

    def display():
        try:
            for message in iter(messages.get, None):
                if message.startswith("WARNING "):
                    print_warning(message.removeprefix("WARNING "))
                else:
                    print(message, flush=True)
        except OSError:
            # The same events are retained in the trial report.
            return

    thread = Thread(target=display, name="trial_output", daemon=True)
    thread.start()
    try:
        yield messages.put
    finally:
        messages.put(None)
        thread.join(timeout=1)


@contextmanager
def warning_stream():
    with terminal_stream() as send:
        yield lambda message: send(f"WARNING {message}")


def _sample(stamp, value, frame):
    return dict(
        time_s=stamp,
        units=value,
        frame_hex=frame.hex() if isinstance(frame, bytes) else None,
    )


def confirmed(event, period):
    """A second abnormal reply or a timeout invalidates the entire check."""
    rereads = event["rereads"]
    first = event["suspect"]
    target = event["target_units"]
    previous = event["previous"]
    valid = [sample["units"] for sample in rereads if sample["units"] is not None]
    return (
        len(previous) == STABLE_READINGS
        and all(
            p["target_units"] == target and abs(p["units"] - target) <= TOLERANCE
            for p in previous
        )
        and MAX_TRACKING_UNITS < abs(first["units"] - target) <= MAX_RECHECK_UNITS
        and abs(first["units"] - previous[-1]["units"]) > MAX_TRACKING_UNITS
        and len(rereads) <= RETRIES
        and len(valid) == 2
        and 0 < rereads[-1]["time_s"] - first["time_s"] < period
        and abs(valid[0] - valid[1]) <= TOLERANCE
        and all(
            abs(v - target) <= TOLERANCE and abs(v - previous[-1]["units"]) <= TOLERANCE
            for v in valid
        )
    )


class StandEncoderCheck:
    """Run on the bus owner. Never send a move or publish a suspect reading."""

    def __init__(self, limits, protected, events, period):
        self.limits = limits
        self.protected = protected
        self.events = events
        self.period = period
        self.history = defaultdict(lambda: deque(maxlen=STABLE_READINGS))
        self.isolated = set()

    def __call__(self, worker, index, value, stamp):
        motor = worker.motors[index]
        sid = motor.servo_id
        target = worker.last_sent[sid]
        low, high = self.limits[motor.name]
        recent = self.history[sid]
        error = abs(value - target)
        frame = worker.bus.position_frame
        if sid in self.isolated and low <= value <= high:
            if error > TOLERANCE:
                return None, stamp
            self.isolated.remove(sid)
            recent.clear()
        if error > MAX_TRACKING_UNITS or not low <= value <= high:
            event = dict(
                joint=motor.name,
                id=sid,
                bus=worker.name,
                target_units=target,
                previous=[
                    dict(_sample(t, v, f), target_units=u) for t, v, u, f in recent
                ],
                suspect=_sample(stamp, value, frame),
                rereads=[],
                temperature_c=float(worker.health[index, 0]),
                voltage_v=float(worker.health[index, 1]),
                decision="stop",
            )
            if recent and stamp > recent[-1][0]:
                event["encoder_rate_units_s"] = (value - recent[-1][1]) / (
                    stamp - recent[-1][0]
                )
            self.events.append(event)
            # A steady goal and several good readings distinguish a sudden
            # discontinuity from an actual lag accumulating during a ramp.
            stable = (
                len(recent) == STABLE_READINGS
                and all(
                    u == target and abs(v - target) <= TOLERANCE
                    for _, v, u, _ in recent
                )
                and 0 < stamp - recent[-1][0] <= worker.max_position_age_s
                and abs(value - recent[-1][1]) > MAX_TRACKING_UNITS
            )
            if not low <= value <= high:
                raise RuntimeError(
                    f"{motor.name} unsafe encoder reading {value}, target {target}"
                )
            # Keep the suspect value out of the trusted cache. Only this
            # joint holds its target while normal polling continues.
            event["decision"] = "hold_joint"
            if not stable or motor.name in self.protected or error > MAX_RECHECK_UNITS:
                self.isolated.add(sid)
                return None, stamp
            deadline = stamp + self.period
            if worker.last_submit_s is not None:
                deadline = min(
                    deadline, worker.last_submit_s + worker.command_timeout_s
                )
            previous_time = stamp
            good = None
            for _ in range(RETRIES):
                if worker.stop_event.is_set() or time.monotonic() >= deadline:
                    break
                try:
                    check = worker.bus.confirm_position_once(sid)
                except SafetyTimeout:
                    raise
                except OSError as exc:
                    event["rereads"].append(
                        dict(time_s=time.monotonic(), units=None, error=str(exc))
                    )
                    continue
                now = time.monotonic()
                event["rereads"].append(_sample(now, check, worker.bus.position_frame))
                if not previous_time < now < deadline or worker.stop_event.is_set():
                    break
                previous_time = now
                if check is None:
                    continue
                if not low <= check <= high:
                    event["decision"] = "stop"
                    raise RuntimeError(f"{motor.name} outside installed servo limits")
                if (
                    abs(check - target) > TOLERANCE
                    or abs(check - recent[-1][1]) > TOLERANCE
                ):
                    break
                if good is not None:
                    if not confirmed(event, self.period):
                        break
                    event["decision"] = "confirmed_in_range"
                    value, stamp, frame = check, now, worker.bus.position_frame
                    break
                good = check
            if event["decision"] == "hold_joint":
                self.isolated.add(sid)
                return None, stamp
        recent.append((stamp, value, target, frame))
        return value, stamp
