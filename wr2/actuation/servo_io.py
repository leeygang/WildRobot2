"""One retry budget for WR2 servo transactions, shared by motion and setup."""

import time


RETRIES = 3


class SafetyTimeout(TimeoutError):
    """An operator/fixture deadline must interrupt even an in-flight retry."""


class IncompleteWrite(OSError):
    """The transport explicitly reported less than one complete frame."""


class ServoIO:
    """Wrap a single-attempt bus once. Each bus has one owning thread."""

    def __init__(self, raw):
        self.raw = raw
        self.retry_allowed = None
        self.read_retries = 0
        self.write_retries = 0
        self.last_read_misses = 0

    @staticmethod
    def wrap(bus):
        return bus if isinstance(bus, ServoIO) else ServoIO(bus)

    def close(self):
        self.raw.close()

    def _can_retry(self):
        return self.retry_allowed is None or self.retry_allowed()

    def _read(
        self,
        operation,
        sid,
        *,
        warn=False,
        prior_misses=0,
        on_timeout=None,
        retries=RETRIES,
    ):
        # A worker can yield the bus to a command between attempts. Count
        # only new misses here, but resume the original retry budget.
        self.last_read_misses = 0
        for attempt in range(prior_misses, retries + 1):
            if attempt:
                if warn:
                    print(
                        f"Servo {sid} missing torque feedback. Torque read retry {attempt}/{RETRIES}.",
                        flush=True,
                    )
                self.read_retries += 1
            try:
                value = operation(sid)
            except SafetyTimeout:
                raise
            except OSError as exc:
                # Only background feedback polls opt in. A timed-out query
                # counts as a miss even when a queued target preempts retry.
                if on_timeout is not None and isinstance(exc, TimeoutError):
                    on_timeout(sid, attempt + 1)
                elif attempt == retries or not self._can_retry():
                    raise
                value = None
            if value is not None:  # Zero position and torque-off are valid.
                return value
            self.last_read_misses += 1
            if not self._can_retry():
                break
        return None

    def read_position(
        self, servo_id: int, *, prior_misses=0, on_timeout=None, retries=RETRIES
    ) -> int | None:
        return self._read(
            self.raw.read_position,
            servo_id,
            retries=retries,
            prior_misses=prior_misses,
            on_timeout=on_timeout,
        )

    def confirm_position_once(self, servo_id: int) -> int | None:
        """One new wire transaction inside a time-bounded anomaly check."""
        return self.raw.read_position(servo_id)

    @property
    def position_frame(self):
        return getattr(self.raw, "last_position_frame", None)

    def read_loaded(
        self,
        servo_id: int,
        *,
        warn=False,
        prior_misses=0,
        on_timeout=None,
        retries=RETRIES,
    ) -> bool | None:
        return self._read(
            self.raw.read_loaded,
            servo_id,
            retries=retries,
            warn=warn,
            prior_misses=prior_misses,
            on_timeout=on_timeout,
        )

    def read_voltage_v(
        self, servo_id: int, *, prior_misses=0, on_timeout=None, retries=RETRIES
    ) -> float | None:
        return self._read(
            self.raw.read_voltage_v,
            servo_id,
            retries=retries,
            prior_misses=prior_misses,
            on_timeout=on_timeout,
        )

    def read_temperature_c(
        self, servo_id: int, *, prior_misses=0, on_timeout=None, retries=RETRIES
    ) -> int | None:
        return self._read(
            self.raw.read_temperature_c,
            servo_id,
            retries=retries,
            prior_misses=prior_misses,
            on_timeout=on_timeout,
        )

    def read_id(self, servo_id: int) -> int | None:
        return self._read(self.raw.read_id, servo_id)

    def read_motor_mode(self, servo_id: int) -> tuple[int, int] | None:
        return self._read(self.raw.read_motor_mode, servo_id)

    def read_angle_limits(self, servo_id: int) -> tuple[int, int] | None:
        return self._read(self.raw.read_angle_limits, servo_id)

    def read_voltage_limits_v(self, servo_id: int) -> tuple[float, float] | None:
        return self._read(self.raw.read_voltage_limits_v, servo_id)

    def read_temperature_limit_c(self, servo_id: int) -> int | None:
        return self._read(self.raw.read_temperature_limit_c, servo_id)

    def read_move_time(self, servo_id: int) -> tuple[int, int] | None:
        return self._read(self.raw.read_move_time, servo_id)

    def _write(self, operation, *args, confirmed=None, verify=None):
        """An uncertain write can already have reached the servo. Check before replay."""
        for attempt in range(RETRIES + 1):
            try:
                if operation(*args) is False:
                    raise IncompleteWrite(f"Servo {args[0]} write failed")
            except SafetyTimeout:
                raise
            except OSError as exc:
                if not self._can_retry():
                    raise
                error = exc
            else:
                if verify is None:
                    return
                error = RuntimeError(f"Servo {args[0]} {verify} verification failed")
            if confirmed is not None and not isinstance(error, IncompleteWrite):
                applied = confirmed()
                if applied is True:
                    return
                if applied is None:
                    raise error
            if attempt == RETRIES or not self._can_retry():
                raise error
            self.write_retries += 1

    def move_once(self, servo_id: int, position: int, duration_ms: int) -> None:
        """Stream one setpoint without a retry or a stored-command query."""
        if self.raw.move(servo_id, position, duration_ms) is False:
            raise IncompleteWrite(f"Servo {servo_id} write failed")

    def move(self, servo_id: int, position: int, duration_ms: int) -> None:
        # Timed position commands have no ACK. Only read the stored command
        # after an I/O failure, keeping the successful 50 Hz path write-only.
        def confirmed():
            stored = self.read_move_time(servo_id)
            if stored is None:
                return None
            return stored == (int(position), max(0, min(30000, int(duration_ms))))

        self._write(self.raw.move, servo_id, position, duration_ms, confirmed=confirmed)

    def move_stop(self, servo_id: int) -> None:
        self._write(self.raw.move_stop, servo_id)

    def set_loaded(self, servo_id: int, loaded: bool) -> None:
        def confirmed():
            state = self.read_loaded(servo_id)
            if state is None:
                raise RuntimeError(
                    "Could not verify torque " + ("enable" if loaded else "unload")
                )
            return state == loaded

        self._write(
            self.raw.set_loaded,
            servo_id,
            loaded,
            confirmed=confirmed,
            verify="torque enable" if loaded else "torque unload",
        )

    def release_all(self, servo_ids, *, retry_delay_s):
        """Send torque-off to the entire bus before waiting for any reply."""
        checks = {sid: [] for sid in servo_ids}
        pending = list(checks)
        for attempt in range(RETRIES + 1):
            if attempt:
                time.sleep(retry_delay_s)
                self.write_retries += len(pending)
                self.read_retries += len(pending)
            # One raw write/read pair per round. Torque-off is idempotent.
            # A silent servo must never delay the first unload of its peers.
            for sid in pending:
                row = {"loaded": None}
                checks[sid].append(row)
                try:
                    if self.raw.set_loaded(sid, False) is False:
                        row["write_error"] = "Incomplete torque-off write"
                except Exception as exc:
                    row["write_error"] = str(exc)
            for sid in pending:
                try:
                    checks[sid][-1]["loaded"] = self.raw.read_loaded(sid)
                except Exception as exc:
                    checks[sid][-1]["read_error"] = str(exc)
            pending = [sid for sid in pending if checks[sid][-1]["loaded"] is not False]
            if not pending:
                break
        return checks

    def write_id(self, old_id: int, new_id: int, *, sleep_fn=time.sleep) -> None:
        def confirmed():
            sleep_fn(0.2)
            new = self.read_id(new_id)
            old = self.read_id(old_id)
            if new == new_id and old is None:
                return True
            if old == old_id and new is None:
                return False
            return None  # Never repeat an ambiguous EEPROM change.

        self._write(
            self.raw.write_id, old_id, new_id, confirmed=confirmed, verify="ID write"
        )
