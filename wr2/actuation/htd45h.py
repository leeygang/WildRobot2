"""Hiwonder/HTD-45H packet transport and shared retrying bus."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

from wr2.actuation.servo_io import IncompleteWrite, ServoIO


HEADER = bytes((0x55, 0x55))
SERVO_BROADCAST_ID = 0xFE

CMD_MOVE_TIME_WRITE = 1
CMD_MOVE_TIME_READ = 2
CMD_MOVE_STOP = 12
CMD_ID_WRITE = 13
CMD_ID_READ = 14
CMD_ANGLE_LIMIT_READ = 21
CMD_VIN_LIMIT_READ = 23
CMD_TEMP_MAX_LIMIT_READ = 25
CMD_TEMP_READ = 26
CMD_VIN_READ = 27
CMD_POS_READ = 28
CMD_OR_MOTOR_MODE_READ = 30
CMD_LOAD_OR_UNLOAD_WRITE = 31
CMD_LOAD_OR_UNLOAD_READ = 32

# Hiwonder Bus Servo Communication Protocol, Table 4. Each response has
# six framing bytes in addition to these data bytes.
FEEDBACK_BYTES = {
    CMD_POS_READ: 2,
    CMD_VIN_READ: 2,
    CMD_TEMP_READ: 1,
    CMD_LOAD_OR_UNLOAD_READ: 1,
}
REPLY_BYTES = {
    **FEEDBACK_BYTES,
    CMD_MOVE_TIME_READ: 4,
    CMD_ID_READ: 1,
    CMD_ANGLE_LIMIT_READ: 4,
    CMD_VIN_LIMIT_READ: 4,
    CMD_TEMP_MAX_LIMIT_READ: 1,
    CMD_OR_MOTOR_MODE_READ: 4,
}


def checksum(packet_without_checksum: Iterable[int]) -> int:
    """Return the inverted byte sum used by the Hiwonder protocol."""
    data = list(packet_without_checksum)
    return (~sum(data[2:])) & 0xFF


def build_packet(
    servo_id: int, command: int, params: Sequence[int] | None = None
) -> bytes:
    values = [int(value) & 0xFF for value in (params or ())]
    packet = bytearray(HEADER)
    packet.extend((int(servo_id) & 0xFF, 3 + len(values), int(command) & 0xFF))
    packet.extend(values)
    packet.append(checksum(packet))
    return bytes(packet)


@dataclass(frozen=True)
class ServoPacket:
    servo_id: int
    command: int
    params: tuple[int, ...]
    raw: bytes


def parse_packets(data: bytes) -> list[ServoPacket]:
    packets: list[ServoPacket] = []
    for start in range(max(0, len(data) - 1)):
        if data[start : start + 2] != HEADER or start + 4 > len(data):
            continue
        length = int(data[start + 3])
        end = start + 4 + length - 1
        if length < 3 or end > len(data):
            continue
        raw = data[start:end]
        if int(raw[-1]) != checksum(raw[:-1]):
            continue
        packets.append(
            ServoPacket(
                servo_id=int(raw[2]),
                command=int(raw[4]),
                params=tuple(int(value) for value in raw[5:-1]),
                raw=raw,
            )
        )
    return packets


class PacketTransport(Protocol):
    def write(self, packet: bytes) -> int | None: ...

    def read_available(self, *, deadline_s: float, quiet_s: float) -> bytes: ...

    def reset_input_buffer(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class SerialTransportConfig:
    port: str
    baudrate: int = 115200
    byte_timeout_s: float = 0.001
    write_timeout_s: float = 0.020


class SerialTransport:
    """Lazy pyserial transport for a USB Hiwonder debug board."""

    def __init__(self, config: SerialTransportConfig):
        self.config = config
        self._serial = None

    def open(self) -> None:
        if self._serial is not None and self._serial.is_open:
            return
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required; run `uv sync --extra sysid`"
            ) from exc
        self._serial = serial.Serial(
            port=self.config.port,
            baudrate=self.config.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.config.byte_timeout_s,
            write_timeout=self.config.write_timeout_s,
        )
        self._serial.reset_input_buffer()
        self._serial.reset_output_buffer()

    def write(self, packet: bytes) -> int | None:
        self.open()
        try:
            written = self._serial.write(packet)
        except OSError as exc:
            # pySerial's timeout is an OSError, outside Python's TimeoutError
            # hierarchy. Keep disconnects and other serial faults distinct.
            from serial import SerialTimeoutException

            if isinstance(exc, SerialTimeoutException):
                raise TimeoutError(str(exc)) from exc
            raise
        self._serial.flush()
        return written

    def read_feedback_packet(
        self, servo_id: int, command: int, deadline_s: float
    ) -> ServoPacket | None:
        """Finish on a complete feedback reply without waiting for serial silence."""
        self.open()
        frame_size = 6 + FEEDBACK_BYTES[command]
        data = bytearray()
        while time.monotonic() < deadline_s:
            # Ignore echoes, corrupt packets and replies from other IDs
            # without extending the deadline.
            size = (
                frame_size - len(data)
                if len(data) < frame_size
                else (self._serial.in_waiting or 1)
            )
            chunk = self._serial.read(size)
            if not chunk:
                continue
            data.extend(chunk)
            if len(data) < frame_size:
                continue
            for packet in parse_packets(bytes(data)):
                if (
                    packet.servo_id == servo_id
                    and packet.command == command
                    and len(packet.raw) == frame_size
                ):
                    return packet
        return None

    def read_available(self, *, deadline_s: float, quiet_s: float) -> bytes:
        self.open()
        data = bytearray()
        quiet_deadline: float | None = None
        while time.monotonic() < deadline_s:
            waiting = int(getattr(self._serial, "in_waiting", 0) or 0)
            chunk = self._serial.read(waiting or 1)
            if chunk:
                data.extend(chunk)
                quiet_deadline = time.monotonic() + quiet_s
            elif quiet_deadline is not None and time.monotonic() >= quiet_deadline:
                break
        return bytes(data)

    def reset_input_buffer(self) -> None:
        self.open()
        self._serial.reset_input_buffer()

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None


class _Htd45hProtocol:
    """One wire transaction per method. Retries belong to ServoIO."""

    def __init__(
        self,
        transport: PacketTransport,
        *,
        response_timeout_s: float = 0.008,
        quiet_s: float = 0.0005,
    ):
        self.transport = transport
        self.last_position_frame = None
        self.response_timeout_s = float(response_timeout_s)
        self.quiet_s = float(quiet_s)

    def close(self) -> None:
        self.transport.close()

    def _write(self, servo_id: int, command: int, params: Sequence[int] = ()) -> None:
        if not 0 <= int(servo_id) <= 253:
            raise ValueError(f"servo id out of range: {servo_id}")
        packet = build_packet(servo_id, command, params)
        written = self.transport.write(packet)
        if written is not None and written != len(packet):
            raise IncompleteWrite(f"Short HTD write: {written}/{len(packet)} bytes")

    def _request(self, servo_id: int, command: int) -> ServoPacket | None:
        self.transport.reset_input_buffer()
        self._write(servo_id, command)
        deadline_s = time.monotonic() + self.response_timeout_s
        if command in FEEDBACK_BYTES and isinstance(self.transport, SerialTransport):
            return self.transport.read_feedback_packet(servo_id, command, deadline_s)
        raw = self.transport.read_available(
            deadline_s=deadline_s,
            quiet_s=self.quiet_s,
        )
        return next(
            (
                packet
                for packet in parse_packets(raw)
                if packet.servo_id == int(servo_id)
                and packet.command == command
                and len(packet.params) == REPLY_BYTES[command]
            ),
            None,
        )

    def move(self, servo_id: int, position: int, duration_ms: int) -> None:
        if not 0 <= int(position) <= 1000:
            raise ValueError(f"servo position out of range: {position}")
        duration = max(0, min(30000, int(duration_ms)))
        self._write(
            servo_id,
            CMD_MOVE_TIME_WRITE,
            (
                int(position) & 0xFF,
                (int(position) >> 8) & 0xFF,
                duration & 0xFF,
                (duration >> 8) & 0xFF,
            ),
        )

    def move_stop(self, servo_id: int) -> None:
        self._write(servo_id, CMD_MOVE_STOP)

    def read_move_time(self, servo_id: int) -> tuple[int, int] | None:
        packet = self._request(servo_id, CMD_MOVE_TIME_READ)
        if packet is None or len(packet.params) < 4:
            return None
        return (
            int(packet.params[0]) | (int(packet.params[1]) << 8),
            int(packet.params[2]) | (int(packet.params[3]) << 8),
        )

    def set_loaded(self, servo_id: int, loaded: bool) -> None:
        self._write(servo_id, CMD_LOAD_OR_UNLOAD_WRITE, (1 if loaded else 0,))

    def read_loaded(self, servo_id: int) -> bool | None:
        packet = self._request(servo_id, CMD_LOAD_OR_UNLOAD_READ)
        return bool(packet.params[0]) if packet and packet.params[0] in (0, 1) else None

    def _read_u16(self, servo_id: int, command: int) -> int | None:
        packet = self._request(servo_id, command)
        if packet is None or len(packet.params) < 2:
            return None
        return int(packet.params[0]) | (int(packet.params[1]) << 8)

    def read_position(self, servo_id: int) -> int | None:
        packet = self._request(servo_id, CMD_POS_READ)
        self.last_position_frame = packet.raw if packet else None
        # SERVO_POS_READ is signed, unlike position command parameters.
        return (
            int.from_bytes(bytes(packet.params), "little", signed=True)
            if packet
            else None
        )

    def read_voltage_v(self, servo_id: int) -> float | None:
        value = self._read_u16(servo_id, CMD_VIN_READ)
        return None if value is None else value / 1000.0

    def read_temperature_c(self, servo_id: int) -> int | None:
        packet = self._request(servo_id, CMD_TEMP_READ)
        return int(packet.params[0]) if packet and packet.params else None

    def read_id(self, servo_id: int) -> int | None:
        packet = self._request(servo_id, CMD_ID_READ)
        return int(packet.params[0]) if packet and packet.params else None

    def write_id(self, old_id: int, new_id: int) -> None:
        if not 0 <= int(new_id) <= 253:
            raise ValueError(f"servo id out of range: {new_id}")
        self._write(old_id, CMD_ID_WRITE, (int(new_id),))

    def read_angle_limits(self, servo_id: int) -> tuple[int, int] | None:
        packet = self._request(servo_id, CMD_ANGLE_LIMIT_READ)
        if packet is None or len(packet.params) < 4:
            return None
        return (
            int(packet.params[0]) | (int(packet.params[1]) << 8),
            int(packet.params[2]) | (int(packet.params[3]) << 8),
        )

    def read_voltage_limits_v(self, servo_id: int) -> tuple[float, float] | None:
        packet = self._request(servo_id, CMD_VIN_LIMIT_READ)
        if packet is None or len(packet.params) < 4:
            return None
        lower = int(packet.params[0]) | (int(packet.params[1]) << 8)
        upper = int(packet.params[2]) | (int(packet.params[3]) << 8)
        return lower / 1000.0, upper / 1000.0

    def read_temperature_limit_c(self, servo_id: int) -> int | None:
        packet = self._request(servo_id, CMD_TEMP_MAX_LIMIT_READ)
        return int(packet.params[0]) if packet and packet.params else None

    def read_motor_mode(self, servo_id: int) -> tuple[int, int] | None:
        packet = self._request(servo_id, CMD_OR_MOTOR_MODE_READ)
        if packet is None or len(packet.params) < 4:
            return None
        raw_speed = int(packet.params[2]) | (int(packet.params[3]) << 8)
        speed = raw_speed - 0x10000 if raw_speed & 0x8000 else raw_speed
        return int(packet.params[0]), speed


class Htd45hBus(ServoIO):
    """The HTD bus used by runtime, setup, qualification and SysID."""

    def __init__(
        self,
        transport: PacketTransport,
        *,
        response_timeout_s: float = 0.008,
        quiet_s: float = 0.0005,
    ):
        super().__init__(
            _Htd45hProtocol(
                transport, response_timeout_s=response_timeout_s, quiet_s=quiet_s
            )
        )
