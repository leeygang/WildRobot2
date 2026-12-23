import json
import shutil
import struct
import sys
from types import ModuleType, SimpleNamespace

import pytest
import numpy as np

from wr2.agents import bno085_test_loop as transport
from wr2.sensing import icm45686 as driver
from wr2.tools import probe_icm45686 as tool


@pytest.fixture
def hardware(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    boards = []
    options = dict(
        identity=0xE9,
        endian="little",
        irq=True,
        irq_stuck=False,
        reset_done=True,
        bad_config=False,
        stall=False,
        stuck=False,
        resume_fail=False,
        accel=(0, 0, 4096),
        saturated_after=None,
    )

    class Board:
        def __init__(self):
            self.reg = {driver.WHO_AM_I: options["identity"], driver.PWR_MGMT0: 0}
            self.closed, self.reset, self.ready = False, False, False
            self.next, self.starts = 0.0, 0
            self.writes, self.transactions = [], []
            self.open_args = None
            boards.append(self)

        def open(self, *args):
            self.open_args = args

        def close(self):
            self.closed = True

        def update(self):
            if (
                self.reg[driver.PWR_MGMT0]
                and not options["stall"]
                and not (options["resume_fail"] and self.starts > 1)
            ):
                if clock.now >= self.next:
                    self.ready = True
                    self.next = clock.now + 0.005

        def xfer2(self, data):
            self.transactions.append(bytes(data))
            reg, count = data[0] & 0x7F, len(data) - 1
            if data[0] & 0x80:
                if reg == driver.INT1_STATUS0:
                    self.update()
                    value = (0x80 if self.reset and options["reset_done"] else 0) | (
                        4 if self.ready or options["stuck"] else 0
                    )
                    self.reset = self.ready = False
                    return [0, value]
                if reg == 0x00:
                    accel = options["accel"]
                    if (
                        options["saturated_after"] is not None
                        and clock.now >= options["saturated_after"]
                    ):
                        accel = (-32768, 0, 4096)
                    return [
                        0,
                        *struct.pack(
                            "<7h" if options["endian"] == "little" else ">7h",
                            *accel,
                            0,
                            0,
                            0,
                            0,
                        ),
                    ]
                if reg == 0x7E:
                    return [0, 0 if options["endian"] == "little" else 2]
                return [0, *[self.reg.get(reg + i, 0) for i in range(count)]]
            self.writes.append((reg, bytes(data[1:])))
            if reg == driver.REG_MISC2:
                self.reg = {driver.WHO_AM_I: options["identity"], driver.PWR_MGMT0: 0}
                self.reset = True
            elif reg == driver.PWR_MGMT0:
                if data[1]:
                    self.starts += 1
                    self.next = clock.now + 0.005
                self.reg[reg] = data[1]
            elif not (options["bad_config"] and reg == driver.ACCEL_CONFIG0):
                for offset, value in enumerate(data[1:]):
                    self.reg[reg + offset] = value
            return [0] * len(data)

    monkeypatch.setitem(sys.modules, "spidev", SimpleNamespace(SpiDev=Board))
    gpio = SimpleNamespace(
        BCM=11,
        IN=0,
        PUD_DOWN=21,
        HIGH=1,
        LOW=0,
        setmode=lambda mode: None,
        setup=lambda *a, **k: None,
        cleanup=lambda pins: None,
    )

    def gpio_read(pin):
        assert pin == 17
        boards[-1].update()
        return int(options["irq_stuck"] or options["irq"] and boards[-1].ready)

    gpio.input = gpio_read
    rpi = ModuleType("RPi")
    rpi.GPIO = gpio
    monkeypatch.setitem(sys.modules, "RPi", rpi)
    monkeypatch.setitem(sys.modules, "RPi.GPIO", gpio)
    monkeypatch.setattr(driver.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        driver.time, "sleep", lambda seconds: setattr(clock, "now", clock.now + seconds)
    )
    monkeypatch.setattr(driver.tempfile, "gettempdir", lambda: str(tmp_path))
    return clock, boards, options


def capture(path, hardware, config=None, cycles=1, diagnose_timing=False):
    clock, _, _ = hardware
    return tool.probe(
        config or driver.DEFAULT_SPI,
        path,
        duration=0.1,
        cycles=cycles,
        clock=lambda: clock.now,
        sleep=lambda seconds: setattr(clock, "now", clock.now + seconds),
        diagnose_timing=diagnose_timing,
    )


@pytest.mark.parametrize("fault", [None, "identity", "irq", "irq_stuck", "stall"])
def test_on_device_wiring_check_exercises_imu_and_releases_spi(
    hardware, tmp_path, monkeypatch, fault
):
    from wr2.tools import check_hardware

    clock, boards, options = hardware
    if fault:
        options[fault] = {"identity": 0xFF, "irq": False}.get(fault, True)
    probe = tool.probe

    def run_probe(*args, **kwargs):
        return probe(*args, **kwargs, clock=lambda: clock.now, sleep=driver.time.sleep)

    monkeypatch.setattr(tool, "probe", run_probe)
    monkeypatch.setattr(check_hardware, "check_port", lambda port: None)
    result = check_hardware.check_imu(
        {"spi": driver.DEFAULT_SPI, "imu": {"sensor": "icm45686"}}, tmp_path / "imu"
    )
    assert result["passed"] is (fault is None)
    assert boards[0].closed
    if not fault:
        assert result["idle_resume_passed"] and result["metrics"]["irq_tested"]
        assert result["metrics"]["count"] > 300


def test_probe_serializes_only_after_sensor_release(hardware, tmp_path, monkeypatch):
    _, boards, _ = hardware
    dumps = tool.json.dumps

    def checked_dumps(*args, **kwargs):
        assert boards and all(board.closed for board in boards)
        return dumps(*args, **kwargs)

    monkeypatch.setattr(tool.json, "dumps", checked_dumps)
    assert capture(tmp_path / "buffered", hardware, cycles=2)["passed"]


def test_live_capture_python_object_graph_stays_bounded_and_all_reports_survive(
    tmp_path,
):
    clock = SimpleNamespace(now=0.0)
    observations, sensors = [], []

    class Sensor:
        identity_reads = [driver.DEVICE_ID] * 9
        registers = {"0x1b": 0x28, "0x1c": 0x18, "0x18": 3, "0x16": 4, "0x10": 15}
        endianness = "little"

        def __init__(self, config):
            self.enabled, self.closed, self.next, self.count = (
                True,
                False,
                clock.now + 0.005,
                0,
            )
            self.accel, self.gyro = np.array([0.0, 0.0, driver.GRAVITY]), np.zeros(3)
            self.raw = struct.pack("<7h", 0, 0, 4096, 0, 0, 0, 0)
            sensors.append(self)

        def open(self):
            pass

        def sample(self):
            if not self.enabled or clock.now < self.next:
                return None
            self.next += 0.005
            self.count += 1
            if self.count in (100, 11000):
                observations.append(len(tool.gc.get_objects()))
            return driver.RawImuReading(
                self.accel, self.gyro, 25.0, clock.now, self.raw, 4, True
            )

        def power(self, enabled):
            self.enabled = enabled
            self.next = clock.now + 0.005

        def read(self, register, count=1):
            return b"\x00"

        def irq(self):
            return False

        def close(self):
            self.closed = True

    path = tmp_path / "bounded"
    result = tool.probe(
        driver.DEFAULT_SPI,
        path,
        duration=60.0,
        cycles=2,
        factory=Sensor,
        clock=lambda: clock.now,
        sleep=lambda dt: setattr(clock, "now", clock.now + dt),
    )
    assert result["passed"] and sensors[0].closed
    assert len(observations) == 4
    assert (
        observations[1] - observations[0] < 200
        and observations[3] - observations[2] < 200
    )
    assert observations[2] - observations[0] < 500
    rows = [
        json.loads(line) for line in (path / "samples.jsonl").read_text().splitlines()
    ]
    samples = [row for row in rows if row["event"] == "sample"]
    assert len(samples) == sum(c["metrics"]["count"] for c in result["cycles"]) >= 23998
    assert all(row["raw_hex"] == sensors[0].raw.hex() for row in samples)
    assert tool.analyze(path)["passed"]


def test_bounded_capture_overflow_preserves_failure_and_partial_data(
    hardware, tmp_path
):
    _, boards, options = hardware
    options["stuck"] = True
    path = tmp_path / "overflow"
    result = capture(path, hardware)
    assert not result["passed"] and boards[0].closed
    assert any("bounded storage" in error for error in result["cycles"][0]["errors"])
    assert result["cycles"][0]["metrics"]["count"] > 0
    assert not tool.analyze(path)["passed"]


def test_timing_trace_locates_slow_read_without_relaxing_capture_gates(
    hardware, tmp_path
):
    clock, _, _ = hardware

    def factory(config):
        sensor = driver.Icm45686(config)
        original = sensor.read
        delayed = False

        def read(register, count=1):
            nonlocal delayed
            if register == driver.INT1_STATUS0 and clock.now > 0.24 and not delayed:
                delayed = True
                clock.now += 0.06
            return original(register, count)

        sensor.read = read
        return sensor

    callbacks = list(tool.gc.callbacks)
    path = tmp_path / "slow-spi"
    result = tool.probe(
        driver.DEFAULT_SPI,
        path,
        duration=0.1,
        cycles=1,
        factory=factory,
        clock=lambda: clock.now,
        sleep=lambda dt: setattr(clock, "now", clock.now + dt),
        diagnose_timing=True,
    )
    assert not result["passed"]
    analyzed = tool.analyze(path)
    assert not analyzed["passed"]
    assert "Data-ready host gap exceeds 50ms" in analyzed["cycles"][0]["errors"]
    events = analyzed["cycles"][0]["timing_events"]
    assert any(
        e["kind"] == "register_read"
        and e["register"] == driver.INT1_STATUS0
        and e["wall_s"] >= 0.06
        for e in events
    )
    assert any(e["kind"] == "sample_call" for e in events)
    assert tool.gc.callbacks == callbacks


@pytest.mark.parametrize("fail", [False, True])
def test_trace_gc_and_between_poll_pauses_restore_resources_on_failure(fail):
    clock = SimpleNamespace(now=0.0)

    def read(register, count=1):
        return b"\x00"

    calls = 0

    def sample():
        nonlocal calls
        if not calls:
            callback = tool.gc.callbacks[-1]
            info = dict(generation=2, collected=42, uncollectable=0)
            callback("start", info)
            clock.now += 0.06
            callback("stop", info)
        calls += 1
        if fail:
            raise RuntimeError("sample failed")

    sensor = SimpleNamespace(read=read, sample=sample)
    callbacks, events = list(tool.gc.callbacks), []
    try:
        with tool.trace_acquisition(
            sensor, lambda: clock.now, events.append, True
        ) as poll:
            poll()
            clock.now += 0.07
            poll()
    except RuntimeError:
        assert fail
    assert sensor.read is read and tool.gc.callbacks == callbacks
    assert any(
        e["kind"] == "gc" and e["generation"] == 2 and e["collected"] == 42
        for e in events
    )
    if not fail:
        assert any(
            e["kind"] == "between_polls" and e["wall_s"] == pytest.approx(0.07)
            for e in events
        )


@pytest.mark.parametrize("endian", ["little", "big"])
def test_driver_and_probe_restart_stationary_reports_and_irq(
    hardware, tmp_path, endian
):
    _, boards, options = hardware
    options["endian"] = endian
    path = tmp_path / "capture"
    result = capture(path, hardware, cycles=2)
    assert result["passed"] and tool.analyze(path)["passed"]
    assert len(boards) == 2 and all(
        b.closed and b.reg[driver.PWR_MGMT0] == 0 for b in boards
    )
    assert all(
        b.open_args == (0, 0) and b.mode == 3 and b.no_cs is False for b in boards
    )
    for cycle in result["cycles"]:
        assert cycle["endian"] == endian and cycle["idle_resume_passed"]
        assert cycle["metrics"]["rate_hz"] == pytest.approx(200, rel=0.1)
        assert cycle["metrics"]["gravity_norm_mean_g"] == pytest.approx(1)
        assert cycle["metrics"]["irq_high_fraction"] > 0.8
        assert cycle["idle_irq_high"] is False
    board = boards[0]
    assert any(tx[0] == 0x80 and len(tx) == 15 for tx in board.transactions)
    assert (driver.ACCEL_CONFIG0, b"\x28") in board.writes
    assert (driver.GYRO_CONFIG0, b"\x18") in board.writes


def test_wrong_identity_does_not_write_unknown_chip(hardware, tmp_path):
    _, boards, options = hardware
    options["identity"] = 0xFF
    result = capture(tmp_path / "wrong", hardware)
    assert not result["passed"] and "WHO_AM_I" in result["cycles"][0]["errors"][0]
    assert not boards[0].writes and boards[0].closed
    assert result["cycles"][0]["metrics"]["rate_hz"] is None


@pytest.mark.parametrize(
    "fault", ["bad_config", "stall", "stuck", "resume_fail", "irq_stuck"]
)
def test_config_freshness_and_resume_failures_cannot_pass(hardware, tmp_path, fault):
    _, boards, options = hardware
    options[fault] = True
    path = tmp_path / fault
    result = capture(path, hardware)
    assert not result["passed"] and boards[0].closed
    assert not tool.analyze(path)["passed"]


def test_unwired_irq_fails_default_and_explicit_omission_tests_spi_only(
    hardware, tmp_path
):
    _, _, options = hardware
    options["irq"] = False
    assert not capture(tmp_path / "no-irq", hardware)["passed"]
    config = dict(driver.DEFAULT_SPI, int_pin=None)
    result = capture(tmp_path / "spi-only", hardware, config)
    assert result["passed"] and result["cycles"][0]["metrics"]["irq_tested"] is False


def test_zero_acceleration_is_not_accepted_as_stationary_gravity(hardware, tmp_path):
    _, _, options = hardware
    options["accel"] = (0, 0, 0)
    assert not capture(tmp_path / "zero", hardware)["passed"]


def test_reset_acknowledgement_is_required_before_capture(hardware, tmp_path):
    _, boards, options = hardware
    options["reset_done"] = False
    result = capture(tmp_path / "reset", hardware)
    assert not result["passed"] and "reset" in result["cycles"][0]["errors"][0]
    assert boards[0].closed and not result["cycles"][0]["stream_tested"]


def test_partial_capture_keeps_failure_and_never_claims_a_complete_stream(
    hardware, tmp_path
):
    _, _, options = hardware
    options["saturated_after"] = 0.25
    path = tmp_path / "partial"
    result = capture(path, hardware)
    assert not result["passed"] and result["cycles"][0]["stream_tested"]
    assert result["cycles"][0]["metrics"]["count"] > 0
    assert not tool.analyze(path)["passed"]


def test_mac_rejects_claimed_pass_with_tampered_raw_data(hardware, tmp_path):
    path = tmp_path / "tampered"
    capture(path, hardware)
    rows = [
        json.loads(line) for line in (path / "samples.jsonl").read_text().splitlines()
    ]
    for row in rows:
        if row["event"] == "sample":
            row["raw_hex"] = bytes(14).hex()
    (path / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert not tool.analyze(path)["passed"]


def test_manifest_mismatch_rejects_results(hardware, tmp_path):
    path = tmp_path / "manifest"
    result = capture(path, hardware)
    result["driver_sha256"] = "0" * 64
    with pytest.raises(transport.LoopError, match="manifest"):
        tool.analyze(path, result)


def test_fresh_timestamp_cannot_hide_invalid_resume_values(hardware, tmp_path):
    path = tmp_path / "resume-values"
    result = capture(path, hardware)
    resumed = result["cycles"][0]["resumed_sample"]
    resumed.update(
        raw_hex=bytes(14).hex(),
        acceleration_m_s2=[0, 0, 0],
        gyro_rad_s=[0, 0, 0],
        temperature_c=25.0,
    )
    rows = [
        json.loads(line) for line in (path / "samples.jsonl").read_text().splitlines()
    ]
    rows[-1]["resumed_sample"] = resumed
    (path / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    transport.write_json(path / "summary.json", result)
    assert not tool.analyze(path)["passed"]


def test_icm_lock_excludes_other_spi0_users(hardware):
    a, b = [driver.Icm45686(driver.DEFAULT_SPI) for _ in range(2)]
    try:
        a.open()
        with pytest.raises(RuntimeError, match="already in use"):
            b.open()
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize("diagnose_timing", [False, True])
def test_remote_roundtrip_and_resume_use_icm_worker_and_validated_artifacts(
    hardware, tmp_path, monkeypatch, diagnose_timing
):
    worktree = tmp_path / "repo"
    worktree.mkdir()
    for name in tool.SOURCE_FILES:
        p = worktree / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tool.REPO_ROOT / name, p)
    shutil.copyfile(tool.REPO_ROOT / ".gitignore", worktree / ".gitignore")
    transport.git(worktree, "init", "-q")
    transport.git(worktree, "config", "user.name", "ICM test")
    transport.git(worktree, "config", "user.email", "icm-test@example.com")
    transport.git(worktree, "add", ".")
    transport.git(worktree, "commit", "-qm", "Fixture")
    transport.git(worktree, "checkout", "-qb", "imu-loop/icm-fixture")
    transport.checked(["git", "init", "--bare", "-q", str(tmp_path / "origin.git")])
    transport.git(worktree, "remote", "add", "origin", str(tmp_path / "origin.git"))
    output = tmp_path / "local"
    output.mkdir()
    recipe = dict(config=driver.DEFAULT_SPI, duration_s=0.1, cycles=1)
    if diagnose_timing:
        recipe["diagnose_timing"] = True
    sha = transport.clean_sha(worktree)
    manifest = dict(
        session_id="icm-fixture",
        attempt_id="capture",
        git_sha=sha,
        source_hashes={
            name: transport.digest(worktree / name) for name in tool.SOURCE_FILES
        },
        expected_capture=dict(
            config=driver.DEFAULT_SPI,
            driver_sha256=transport.digest(worktree / "wr2/sensing/icm45686.py"),
            duration_s=0.1,
            requested_cycles=1,
            diagnose_timing=diagnose_timing,
        ),
    )
    transport.write_json(output / "recipe.json", recipe)
    transport.write_json(output / "manifest.json", manifest)
    state = dict(
        session_id="icm-fixture",
        branch="imu-loop/icm-fixture",
        git_sha=sha,
        connection={},
        worktree=str(worktree),
        source="/pi/source",
        remote_attempt="/pi/capture",
        recipe=recipe,
        job_state="planned",
    )

    class Remote:
        created = 0

        def __init__(self, **kwargs):
            pass

        def preflight(self):
            return dict(uv=True, spi=True, access=True, fuser=True, git=True)

        def prepare(self, source, branch, data):
            return data["git_sha"]

        def launch(self, source, attempt, local, module):
            assert module == "wr2.tools.probe_icm45686"
            if Remote.created:
                return
            self.capture = tmp_path / "pi"
            capture(self.capture, hardware, diagnose_timing=diagnose_timing)
            for name in ("manifest.json", "recipe.json"):
                shutil.copyfile(output / name, self.capture / name)
            (self.capture / "probe.log").write_text("ICM worker fixture")
            Remote.created += 1

        def wait(self, attempt, timeout):
            path = tmp_path / "pi"
            return dict(
                status="completed",
                exit_code=0,
                git_sha=sha,
                session_id="icm-fixture",
                attempt_id="capture",
                recipe=recipe,
                artifact_hashes={n: transport.digest(path / n) for n in tool.ARTIFACTS},
            )

        def copy(self, local, remote, download=False):
            assert download
            shutil.copyfile(tmp_path / "pi" / remote.rsplit("/", 1)[1], local)

    monkeypatch.setattr(tool, "Remote", Remote)
    assert tool.run_remote(output, state) == 0 and state["status"] == "passed"
    assert tool.run_remote(output, state) == 0 and Remote.created == 1
    assert (output / "analysis.json").exists()


def test_new_icm_defaults_match_the_supplied_spi_mapping():
    assert driver.DEFAULT_SPI == dict(
        bus=0, device=0, mode=3, baudrate=1_000_000, int_pin=17
    )
    for change in ({"int_pin": 8}, {"mode": 1}, {"baudrate": 25_000_000}):
        with pytest.raises(ValueError):
            driver.validate_config(dict(driver.DEFAULT_SPI, **change))
