"""One owner per HTD-45H USB bus, following WildRobot's cached I/O design."""

from dataclasses import dataclass
import threading
import time

import numpy as np

from wr2.actuation.servo_io import RETRIES, IncompleteWrite, SafetyTimeout, ServoIO


READ_RETRY_AGE_S = 0.200


@dataclass(frozen=True)
class ServoCalibration:
    name: str
    servo_id: int
    direction: int
    zero_unit: float

    def radians(self, units, resolution):
        return self.direction * (units - self.zero_unit) * resolution

    def units(self, radians, resolution):
        value = int(np.round(self.zero_unit + self.direction * radians / resolution))
        if not 0 <= value <= 1000:
            raise ValueError(f"Target for {self.name} exceeds electrical servo limits")
        return value

    def unit_limits(self, resolution, lower_rad, upper_rad):
        boundaries = [
            self.zero_unit + self.direction * q / resolution
            for q in (lower_rad, upper_rad)
        ]
        lower = max(0, int(np.ceil(min(boundaries))))
        upper = min(1000, int(np.floor(max(boundaries))))
        if lower > upper:
            raise ValueError(f"No safe electrical command for {self.name}")
        return lower, upper

    def safe_units(self, radians, resolution, lower_rad, upper_rad):
        lower, upper = self.unit_limits(resolution, lower_rad, upper_rad)
        return int(np.clip(self.units(radians, resolution), lower, upper))


class DeliveryProgress:
    """One in-flight command and one pending slot per supported-walk bus.

    The owner and controller update this under the worker lock. Only a
    completed batch retires its timestamp, even when duplicate writes skip I/O.
    """

    def __init__(self, role, period, command_timeout_s, warn=None):
        self.role = role
        self.period = period
        self.limit_s = min(2 * period, command_timeout_s)
        self.warn = warn
        self.submitted = -1
        self.completed = -1
        self.outstanding = {}
        self.late_writes = []
        self.unrecovered = []

    def check(self, now):
        if self.outstanding:
            seq, stamp = next(iter(self.outstanding.items()))
            if now >= stamp + self.limit_s:
                raise RuntimeError(
                    f"{self.role} delivery watchdog expired on sequence {seq} "
                    f"at {(now - stamp) * 1000:.2f} ms (limit {self.limit_s * 1000:g} ms)"
                )

    def check_slot(self, now, *, queued):
        self.check(now)
        if queued or len(self.outstanding) >= 2:
            raise RuntimeError(
                f"{self.role} delivery backlog would replace pending sequence {self.submitted}"
            )

    def submit(self, now, *, queued):
        self.check_slot(now, queued=queued)
        self.submitted += 1
        self.outstanding[self.submitted] = now
        return self.submitted

    def complete(self, batch):
        seq = batch.get("sequence")
        submitted, started, finished = (
            batch["submit_s"],
            batch["start_s"],
            batch["finish_s"],
        )
        if (
            type(seq) is not int
            or seq != self.completed + 1
            or self.outstanding.get(seq) != submitted
            or not submitted <= started <= finished
        ):
            raise RuntimeError(f"Unexpected delivery sequence {seq} on {self.role}")
        del self.outstanding[seq]
        self.completed = seq
        if finished >= submitted + self.limit_s:
            raise RuntimeError(
                f"{self.role} sequence {seq} completed after the delivery watchdog "
                f"({(finished - submitted) * 1000:.2f} ms, limit {self.limit_s * 1000:g} ms)"
            )
        if finished <= submitted + self.period:
            for event in self.unrecovered:
                event.update(recovered_sequence=seq, recovered_s=finished)
            self.unrecovered.clear()
        elif batch["writes"]:
            queue = started - submitted
            write = finished - started
            event = dict(
                kind="late_write",
                bus=self.role,
                tick=seq,
                sequence=seq,
                queue_s=queue,
                write_s=write,
                elapsed_s=finished - submitted,
                writes=batch["writes"],
                limit_s=self.period,
            )
            self.late_writes.append(event)
            self.unrecovered.append(event)
            return (
                f"{self.role} sequence {seq} completed in {(finished - submitted) * 1000:.2f} ms "
                f"(queue {queue * 1000:.2f} ms, write {write * 1000:.2f} ms). Continuing."
            )

    def snapshot(self):
        return dict(
            submitted=self.submitted,
            completed=self.completed,
            limit_s=self.limit_s,
            late_writes=len(self.late_writes),
            outstanding=list(self.outstanding),
            oldest_submit_s=next(iter(self.outstanding.values()), None),
        )


class ServoWorker:
    def __init__(
        self,
        name,
        bus,
        motors,
        *,
        command_timeout_s,
        health_interval_s,
        move_time_ms,
        max_position_age_s=0.1,
    ):
        self.name, self.bus, self.motors = name, ServoIO.wrap(bus), tuple(motors)
        self.command_timeout_s, self.health_interval_s = (
            command_timeout_s,
            health_interval_s,
        )
        self.move_time_ms = move_time_ms
        self.max_position_age_s = max_position_age_s
        # WildRobot yields health traffic at 70% of the encoder age limit.
        self.encoder_priority_s = 0.7 * max_position_age_s
        n = len(motors)
        self.position = np.full(n, np.nan)
        self.velocity = np.zeros(n)
        self.position_time = np.full(n, -np.inf)
        self.position_misses = np.zeros(n, dtype=int)
        self.position_recoveries = np.zeros(n, dtype=int)
        self.max_position_read_s = 0.0
        self.health = np.full((n, 3), np.nan)  # temperature, voltage, torque enabled
        self.health_time = np.full((n, 3), -np.inf)
        self.health_misses = np.zeros((n, 3), dtype=int)
        self.read_only = False
        self.walk_step_units = None
        self.uncertain_moves = {}
        self.pending = None
        self.last_submit_s = None
        self.last_write_s = None
        self.last_queue_latency_s = 0.0
        self.last_write_latency_s = 0.0
        # Enabled only for the bounded supported command-delivery test.
        self.delivery_trace = None
        self.delivery_progress = None
        self.feedback_warning = None
        self.position_check = None
        self.stand_feedback = {}
        self.silent_ids = set()
        self.replaced_targets = 0
        self.write_commands = 0
        self.duplicate_writes_skipped = 0
        self.last_sent = {}
        self.arm_target = None
        self.armed = False
        self.arm_done = threading.Event()
        self.error = None
        self.shutdown_errors = []
        self.release_checks = {}
        self.lock = threading.Lock()
        self.slot_ready = threading.Condition(self.lock)
        self.stop_event = threading.Event()
        self.delivery_deadline_s = None
        self.bus.retry_allowed = self._retry_allowed
        self.thread = threading.Thread(
            target=self.run, name=f"servo_{name}", daemon=True
        )

    def start(self):
        self.thread.start()

    def _retry_allowed(self):
        # A pending command or stop takes priority over another blocking read.
        if (
            self.stop_event.is_set()
            or self.pending is not None
            or self.arm_target is not None
        ):
            return False
        if (
            self.delivery_deadline_s is not None
            and time.monotonic() >= self.delivery_deadline_s
        ):
            return False
        return (
            not self.armed
            or self.last_submit_s is None
            or time.monotonic() - self.last_submit_s < self.command_timeout_s
        )

    def arm(self, units):
        with self.lock:
            self.arm_target = tuple(units)

    def check_submission(self, deadline_s=None):
        """Wait for the owner to take a queued batch without extending either deadline."""
        progress = self.delivery_progress
        pending = None
        recovered = False
        try:
            with self.slot_ready:
                start = time.monotonic()
                while True:
                    if not self.armed or self.error or self.stop_event.is_set():
                        raise RuntimeError(
                            f"Servo bus {self.name} is stopped: {self.error}"
                        )
                    now = time.monotonic()
                    progress.check(now)
                    if deadline_s is not None and now >= deadline_s:
                        raise RuntimeError(
                            f"{self.name} control deadline expired before submission"
                        )
                    if self.pending is None:
                        recovered = True
                        return pending is not None
                    pending = progress.submitted
                    expires = (
                        next(iter(progress.outstanding.values())) + progress.limit_s
                    )
                    if deadline_s is not None:
                        expires = min(expires, deadline_s)
                    # Release the worker lock while waiting. Only the controller
                    # can fill this slot, so it stays free until submission.
                    self.slot_ready.wait(expires - now)
        finally:
            if pending is not None and self.feedback_warning:
                elapsed = time.monotonic() - start
                status = "Slot available" if recovered else "Delivery interrupted"
                self.feedback_warning(
                    "delivery_backlog",
                    f"{self.name} waited {elapsed * 1000:.2f} ms for pending sequence {pending}. {status}.",
                    bus=self.name,
                    tick=pending + 1,
                    pending_sequence=pending,
                    wait_s=elapsed,
                    recovered=recovered,
                )

    def submit(self, units, *, retry_ids=()):
        with self.lock:
            now = time.monotonic()
            if self.error or self.stop_event.is_set():
                raise RuntimeError(f"Servo bus {self.name} is stopped: {self.error}")
            if not self.armed:
                raise RuntimeError(f"Servo bus {self.name} is not armed")
            if retry_ids:
                if self.delivery_trace is None:
                    raise RuntimeError("Position retries require a delivery test")
                if any(
                    self.last_sent.get(motor.servo_id) != value
                    for motor, value in zip(self.motors, units)
                ):
                    raise RuntimeError(
                        "A position retry must keep the existing targets"
                    )
            sequence = None
            if self.delivery_progress is not None:
                if len(units) != len(self.motors):
                    raise RuntimeError(f"Incomplete walking command on {self.name}")
                sequence = self.delivery_progress.submit(
                    now, queued=self.pending is not None
                )
            if self.pending is not None:
                self.replaced_targets += 1
            self.pending = (tuple(units), now, tuple(retry_ids), sequence)
            self.last_submit_s = now

    def snapshot(self):
        if self.error:
            raise RuntimeError(f"Servo bus {self.name} failed: {self.error}")
        with self.lock:
            progress = {}
            if self.delivery_progress is not None:
                self.delivery_progress.check(time.monotonic())
                progress["delivery_progress"] = self.delivery_progress.snapshot()
            return {
                **progress,
                "position_units": self.position.copy(),
                "velocity_units_s": self.velocity.copy(),
                "position_time_s": self.position_time.copy(),
                **self.stand_feedback,
                "position_misses": self.position_misses.copy(),
                "position_recoveries": self.position_recoveries.copy(),
                "read_retries": self.bus.read_retries,
                "write_retries": self.bus.write_retries,
                "max_position_read_s": self.max_position_read_s,
                "health": self.health.copy(),
                "health_time_s": self.health_time.copy(),
                "health_misses": self.health_misses.copy(),
                "last_submit_s": self.last_submit_s,
                "last_write_s": self.last_write_s,
                "queue_latency_s": self.last_queue_latency_s,
                "write_latency_s": self.last_write_latency_s,
                "replaced_targets": self.replaced_targets,
                "write_commands": self.write_commands,
                "duplicate_writes_skipped": self.duplicate_writes_skipped,
                "sent_units": dict(self.last_sent),
            }

    def record_position(
        self,
        index,
        position,
        now,
        *,
        elapsed_s=0.0,
        misses=0,
        resumed=False,
        missing_reply=False,
    ):
        if position is not None and not 0 <= position <= 1000:
            raise ValueError(f"Invalid encoder position on {self.name}")
        with self.lock:
            if self.position_check is not None:
                # A reply withheld from the trusted cache still proves bus activity.
                if missing_reply:
                    self.silent_ids.add(self.motors[index].servo_id)
                else:
                    self.silent_ids.clear()
                    self.stand_feedback["last_position_reply_s"] = now
                self.stand_feedback.update(
                    isolated_ids=tuple(self.position_check.isolated),
                    silent_ids=tuple(self.silent_ids),
                    last_position_poll_s=now,
                )
            self.max_position_read_s = max(self.max_position_read_s, elapsed_s)
            self.position_misses[index] += misses
            if position is None:
                return
            if misses or resumed:
                self.position_recoveries[index] += 1
            if (
                np.isfinite(self.position_time[index])
                and now > self.position_time[index]
            ):
                self.velocity[index] = (position - self.position[index]) / (
                    now - self.position_time[index]
                )
            self.position[index], self.position_time[index] = position, now

    def _poll(self, read, sid, prior_misses, cached_s):
        """Only periodic feedback may turn a transport timeout into a missed sample."""
        streaming = self.read_only or self.walk_step_units is not None
        recent = streaming and time.monotonic() <= cached_s + READ_RETRY_AGE_S
        retries = 0 if recent else RETRIES

        def timed_out(servo_id, attempt):
            if self.feedback_warning is None:
                return  # Read-only review uses the per-field miss counters.
            field = read.__name__.removeprefix("read_")
            self.feedback_warning(
                "feedback_timeout",
                f"{self.name} ID {servo_id} {field} request timed out "
                f"(attempt {attempt}/{retries + 1}). Keeping the previous feedback timestamp.",
                bus=self.name,
                id=servo_id,
                field=field,
                attempt=attempt,
                time_s=time.monotonic(),
                command_pending=self.pending is not None,
            )

        value = read(
            sid,
            prior_misses=prior_misses,
            retries=retries,
            on_timeout=timed_out if streaming or self.feedback_warning else None,
        )
        return value, retries

    def _walk_move(self, motor, value, sequence):
        """After a missed write, only the next tick's safe target can supersede it."""
        sid = motor.servo_id
        now = time.monotonic()
        last = self.last_sent[sid]
        first, low, high = self.uncertain_moves.get(sid, (now, last, last))
        # A timed-out frame might have reached the servo. Bound the step
        # from every possible target, including the last successful write.
        if max(abs(value - low), abs(value - high)) > self.walk_step_units:
            raise RuntimeError(
                f"Unsafe walking command step for {motor.name} after a missed write"
            )
        if now - first >= self.command_timeout_s:
            raise RuntimeError(f"Lost command delivery to {motor.name}")
        try:
            self.bus.move_once(sid, value, self.move_time_ms)
        except SafetyTimeout:
            raise
        except (TimeoutError, IncompleteWrite, BlockingIOError) as exc:
            self.uncertain_moves[sid] = (first, min(low, value), max(high, value))
            if self.feedback_warning:
                self.feedback_warning(
                    "missed_write",
                    f"{self.name} ID {sid} missed sequence {sequence} ({exc}). Using the next cycle's target.",
                    bus=self.name,
                    tick=sequence,
                    id=sid,
                    joint=motor.name,
                    target_units=value,
                )
            return False
        self.uncertain_moves.pop(sid, None)
        return True

    def run(self):
        cursor = health_cursor = health_skips = 0
        prior_misses = health_misses = 0
        next_health = 0.0
        try:
            while not self.stop_event.is_set():
                with self.lock:
                    arm_target, self.arm_target = self.arm_target, None
                    pending, self.pending = self.pending, None
                    if pending is not None and self.delivery_progress is not None:
                        self.slot_ready.notify()
                    last_submit = self.last_submit_s
                if arm_target is not None:
                    # Stage the nearest legal hold, avoiding a stale stored goal on enable.
                    self.armed = True
                    for index, (motor, units) in enumerate(
                        zip(self.motors, arm_target)
                    ):
                        if self.stop_event.is_set():
                            return
                        self.bus.move(motor.servo_id, units, self.move_time_ms)
                        with self.lock:
                            self.last_sent[motor.servo_id] = units
                            self.write_commands += 1
                        if self.stop_event.is_set():
                            return
                        self.bus.set_loaded(motor.servo_id, True)
                        with self.lock:
                            self.health[index, 2] = 1
                            self.health_time[index, 2] = time.monotonic()
                    with self.lock:
                        self.last_submit_s = time.monotonic()
                    self.arm_done.set()
                elif (
                    self.armed
                    and last_submit is not None
                    and time.monotonic() - last_submit > self.command_timeout_s
                ):
                    raise RuntimeError("Command watchdog expired")
                if pending is not None:
                    units, submitted, retry_ids, sequence = pending
                    delivery_start = time.monotonic()
                    self.delivery_deadline_s = submitted + min(
                        self.command_timeout_s, self.move_time_ms / 1000
                    )
                    writes_before = self.write_commands
                    missed_ids = []
                    if delivery_start - submitted > self.command_timeout_s:
                        raise RuntimeError("Queued command expired")
                    for motor, value in zip(self.motors, units):
                        if self.stop_event.is_set():
                            # A partial write must never appear as a completion.
                            return
                        now = time.monotonic()
                        if (
                            self.delivery_progress is not None
                            and now >= submitted + self.delivery_progress.limit_s
                        ):
                            with self.lock:
                                self.delivery_progress.check(now)
                        if now - submitted > self.command_timeout_s:
                            raise RuntimeError("Command expired during target delivery")
                        if (
                            motor.servo_id in retry_ids
                            or motor.servo_id in self.uncertain_moves
                            or self.last_sent.get(motor.servo_id) != value
                        ):
                            if self.walk_step_units is None:
                                self.bus.move(motor.servo_id, value, self.move_time_ms)
                            elif not self._walk_move(motor, value, sequence):
                                missed_ids.append(motor.servo_id)
                                continue
                            with self.lock:
                                self.last_sent[motor.servo_id] = value
                                self.write_commands += 1
                        else:
                            with self.lock:
                                self.duplicate_writes_skipped += 1
                    warning = None
                    with self.lock:
                        self.last_write_s = time.monotonic()
                        self.last_queue_latency_s = delivery_start - submitted
                        self.last_write_latency_s = self.last_write_s - delivery_start
                        if (
                            self.delivery_trace is not None
                            or self.delivery_progress is not None
                        ):
                            batch = dict(
                                submit_s=submitted,
                                start_s=delivery_start,
                                finish_s=self.last_write_s,
                                writes=self.write_commands - writes_before,
                                units=units,
                                retry_ids=retry_ids,
                            )
                            if self.delivery_progress is not None:
                                batch["sequence"] = sequence
                            if missed_ids:
                                batch["missed_ids"] = missed_ids
                            if self.delivery_trace is not None:
                                self.delivery_trace.append(batch)
                            if self.delivery_progress is not None:
                                warning = self.delivery_progress.complete(batch)
                    self.delivery_deadline_s = None
                    if warning and self.delivery_progress.warn:
                        self.delivery_progress.warn(warning)
                    if self.delivery_progress is not None and self.pending is not None:
                        # Service a queued frame before starting a feedback query.
                        continue
                motor = self.motors[cursor]
                begin = time.monotonic()
                position, retries = self._poll(
                    self.bus.read_position,
                    motor.servo_id,
                    prior_misses,
                    self.position_time[cursor],
                )
                missing_reply = position is None
                now = time.monotonic()
                if (
                    self.armed
                    and self.position_check is not None
                    and position is not None
                ):
                    # Only the owner can query this bus. Validate before updating
                    # the cached position, velocity or freshness timestamp.
                    position, now = self.position_check(self, cursor, position, now)
                self.record_position(
                    cursor,
                    position,
                    now,
                    elapsed_s=now - begin,
                    misses=self.bus.last_read_misses,
                    resumed=prior_misses > 0,
                    missing_reply=missing_reply,
                )
                interrupted = missing_reply and (
                    self.pending is not None or self.arm_target is not None
                )
                if interrupted:
                    prior_misses += self.bus.last_read_misses
                    if prior_misses <= retries:
                        # Deliver the pending target first, then resume this ID
                        # before another full sweep can age out its feedback.
                        continue
                prior_misses = 0
                cursor = (cursor + 1) % len(self.motors)
                if interrupted:
                    continue
                if now >= next_health and not self.stop_event.is_set():
                    # Give urgent encoders the bus, but keep the due health
                    # request in its slot and service it within one sweep.
                    if health_skips < len(self.motors) - 1 and (
                        now - self.position_time.min() >= self.encoder_priority_s
                        or self.pending is not None
                        or self.arm_target is not None
                    ):
                        health_skips += 1
                        continue
                    health_skips = 0
                    index, field = divmod(health_cursor, 3)
                    sid = self.motors[index].servo_id
                    read = (
                        self.bus.read_temperature_c,
                        self.bus.read_voltage_v,
                        self.bus.read_loaded,
                    )[field]
                    value, retries = self._poll(
                        read, sid, health_misses, self.health_time[index, field]
                    )
                    if self.bus.last_read_misses:
                        with self.lock:
                            self.health_misses[index, field] += (
                                self.bus.last_read_misses
                            )
                    if value is not None:
                        with self.lock:
                            self.health[index, field] = value
                            self.health_time[index, field] = time.monotonic()
                    elif self.pending is not None or self.arm_target is not None:
                        health_misses += self.bus.last_read_misses
                        if health_misses <= retries:
                            continue  # Service the command, then resume this health field.
                    health_misses = 0
                    health_cursor = (health_cursor + 1) % (len(self.motors) * 3)
                    next_health = now + self.health_interval_s / (len(self.motors) * 3)
                self.stop_event.wait(0.0005)
        except Exception as exc:
            with self.slot_ready:
                self.error = str(exc)
                self.slot_ready.notify_all()
        finally:
            # Read-only sessions never change torque state. After arming, unload
            # through the bus owner even if the policy or another worker failed.
            if self.armed:
                try:
                    self.release_checks = self.bus.release_all(
                        (m.servo_id for m in self.motors),
                        retry_delay_s=self.move_time_ms / 1000,
                    )
                    for motor in self.motors:
                        checks = self.release_checks[motor.servo_id]
                        loaded = checks[-1]["loaded"]
                        if loaded is not False:
                            reason = (
                                "torque still on"
                                if loaded is True
                                else "no valid reply"
                            )
                            self.shutdown_errors.append(
                                f"Unload unverified: {motor.name} (ID {motor.servo_id}), "
                                f"{reason} after {len(checks)} attempts"
                            )
                except Exception as exc:
                    self.shutdown_errors.append(
                        f"Unload unverified on {self.name}: {exc}"
                    )
            try:
                self.bus.close()
            except Exception as exc:
                self.shutdown_errors.append(str(exc))

    def stop(self):
        self.stop_event.set()
        with self.slot_ready:
            self.slot_ready.notify_all()

    def join(self):
        if self.thread.ident is None:
            return
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError(f"Servo bus {self.name} did not stop")
        if self.shutdown_errors:
            raise RuntimeError("; ".join(self.shutdown_errors))
