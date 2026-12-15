"""A stationary SH-2 board model driving the real probe and packet decoder."""

import struct
from types import SimpleNamespace

from wr2.tools.probe_bno085 import ProbeSensor, probe


# Actual F8 packets from remote attempt 0001: one ID, then three batched IDs.
PRODUCT_PACKETS = (
    bytes.fromhex("f8040302b4a69800060000000d000000"),
    bytes.fromhex("f800010296a49800e600000004000000"
                  "f800040436a39800e501000003000000"
                  "f8000402e3a29800240200000a000000"),
)


class Clock:
    now = 0.

    def __call__(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


def make_capture(directory, config, duration=10., cycles=1, failure=None):
    clock = Clock()

    class Board(ProbeSensor):
        def __init__(self, config, emit):
            super().__init__(config, emit)
            self.clock = clock
            self.levels, self.active = {25: 1}, set()
            self.seq, self.next = 0, .02
            self.gpio = SimpleNamespace(HIGH=1, LOW=0,
                output=lambda pin, value: self.levels.update({pin: value}),
                input=lambda pin: (self.levels[25] if pin == 25 else
                                   int(not self.pending and self.levels[25] != 0)))
            self.spi = SimpleNamespace(xfer2=self.transfer)

        def transfer(self, data):
            if len(data) != 4:
                payload = bytes(data)
                if payload[0] == 0xF9:
                    response = struct.pack("<BBBBIIH", 0xF8, 1, 2, 3, 123, 456, 7)
                else:
                    response = bytearray(payload)
                    response[0] = 0xFC
                    kind, us = payload[1], struct.unpack_from("<I", payload, 5)[0]
                    if us:
                        self.active.add(kind)
                        self.next = clock() + .02
                    else:
                        self.active.discard(kind)
                self.pending.append((2, 0, response))
            return [0] * len(data)

        def open(self):
            if failure:
                raise RuntimeError(failure)
            self.send(2, b"\xf9\0")
            self.poll()
            for kind in (8, 2):
                self.set_report_interval(kind, 20000)

        def poll(self):
            while self.pending:
                self.handle_packet(*self.pending.popleft(), clock())
            if self.active and clock() >= self.next:
                self.seq = (self.seq + 1) % 256
                payload = bytearray()
                for kind in sorted(self.active):
                    values = [0, 0, 0] if kind == 2 else [0, 0, 0, 16384]
                    payload += bytes([kind, self.seq, 3, 0])
                    payload += struct.pack("<" + "h" * len(values), *values)
                self.handle_packet(3, self.seq, payload, clock())
                self.next += .02

        def close(self):
            pass

    return probe(config, directory, duration_s=duration, cycles=cycles,
                 sensor_factory=Board, clock=clock, sleep_fn=clock.sleep)
