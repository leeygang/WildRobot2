import json
from pathlib import Path

import pytest

from bno085_capture import PRODUCT_PACKETS, make_capture
from wr2.agents.bno085_test_loop import SPI
from wr2.tools.analyze_bno085 import _decode, analyze_capture


@pytest.fixture
def capture(tmp_path):
    path = tmp_path / "capture"
    make_capture(path, SPI)
    return path


def change_events(path, change):
    events = [json.loads(line) for line in (path / "packets.jsonl").read_text().splitlines()]
    events = change(events)
    (path / "packets.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_real_probe_stationary_sequences_pass_independent_decode(capture):
    result = analyze_capture(capture)
    assert result["passed"] and result["gpio_mode"]
    for metrics in result["cycles"][0]["reports"].values():
        assert metrics["count"] >= 490
        assert metrics["rate_hz"] == pytest.approx(50, rel=.01)


def test_independent_decoder_keeps_all_captured_product_components():
    events = [dict(event="packet", channel=2, host_received_s=index + 1., payload_hex=p.hex())
              for index, p in enumerate(PRODUCT_PACKETS)]
    _, products, _ = _decode(events)
    assert [p[1]["software_part"] for p in products] == [10004148, 10003606, 10003254, 10003171]


def test_secondary_firmware_changes_fail_reset_confirmation(tmp_path):
    path = tmp_path / "firmware"
    make_capture(path, SPI, cycles=2)
    def change(rows):
        for e in rows:
            if e["event"] == "packet" and e["channel"] == 2 and e["payload_hex"].startswith("f8"):
                payload = bytes.fromhex(e["payload_hex"]).ljust(16, b"\0")
                secondary = bytearray(PRODUCT_PACKETS[1][:16])
                secondary[12] = e["cycle"]
                e["payload_hex"] = (payload + secondary).hex()
        return rows
    change_events(path, change)
    result = analyze_capture(path)
    assert not result["passed"] and result["failure_code"] == "FIRMWARE_IDENTITY"
    assert all(c["passed"] for c in result["cycles"])


@pytest.mark.parametrize("mode,code", [("gpio", "WAKE_TIMEOUT"), ("cs-only", "PRODUCT_ID")])
def test_recorded_startup_failures_leave_streams_untested(mode, code):
    path = Path(__file__).parent / "fixtures/imu" / mode
    result = analyze_capture(path)
    assert not result["passed"] and result["failure_code"] == code
    assert len(result["cycles"]) == 3
    assert all(c["reports"]["gyro"]["rate_hz"] is None for c in result["cycles"])


def test_manifest_driver_hash_mismatch_is_rejected(capture):
    expected = json.loads((capture / "summary.json").read_text())
    expected["driver_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="driver_sha256"):
        analyze_capture(capture, expected)


def test_summary_cannot_replace_raw_reports(capture):
    change_events(capture, lambda rows: [e for e in rows if e["event"] != "packet"])
    result = analyze_capture(capture)
    assert not result["passed"]
    assert result["cycles"][0]["reports"]["gyro"]["count"] == 0


def test_wake_boolean_without_measured_checks_cannot_pass(capture):
    change_events(capture, lambda rows: [e for e in rows if e["event"] != "wake_check"])
    result = analyze_capture(capture)
    assert not result["passed"]
    assert any("measured GPIO" in e for e in result["cycles"][0]["errors"])


def test_measured_capture_boundaries_are_required(capture):
    change_events(capture, lambda rows: [e for e in rows if e["event"] != "capture_finished"])
    assert not analyze_capture(capture)["passed"]


def test_cached_pre_idle_reports_cannot_pass_resume(capture):
    def change(rows):
        sample = next(e for e in rows if e["event"] == "runtime_sample")
        for e in rows:
            if e["event"] == "idle_resumed":
                e["gyro_time_s"] = sample["gyro_time_s"]
                e["quaternion_time_s"] = sample["quaternion_time_s"]
        return rows
    change_events(capture, change)
    assert not analyze_capture(capture)["passed"]


def test_raw_bad_quaternion_cannot_be_hidden_by_normalized_samples(capture):
    def change(rows):
        for e in rows:
            if e["event"] == "packet" and e["channel"] == 3:
                payload = bytearray.fromhex(e["payload_hex"])
                payload[-8:] = bytes(8)
                e["payload_hex"] = payload.hex()
        return rows
    change_events(capture, change)
    assert not analyze_capture(capture)["passed"]


def test_duplicate_sequences_cannot_inflate_rate(capture):
    def change(rows):
        for e in rows:
            if e["event"] == "packet" and e["channel"] == 3:
                payload = bytearray.fromhex(e["payload_hex"])
                payload[1] = payload[11] = 0
                e["payload_hex"] = payload.hex()
        return rows
    change_events(capture, change)
    result = analyze_capture(capture)
    assert not result["passed"] and result["cycles"][0]["reports"]["gyro"]["rate_hz"] == 0


def test_cs_only_is_diagnostic_even_when_protocol_passes(tmp_path):
    path = tmp_path / "cs"
    make_capture(path, dict(SPI, wake_on_send=False))
    result = analyze_capture(path)
    assert result["passed"] and not result["gpio_mode"]


def test_inconsistent_jsonl_summary_is_infrastructure_error(capture):
    def change(rows):
        rows[-1]["product_info"]["software_part"] = 999
        return rows
    change_events(capture, change)
    with pytest.raises(ValueError, match="cycle summary"):
        analyze_capture(capture)


def test_missing_feature_ack_is_not_accepted(capture):
    change_events(capture, lambda rows: [e for e in rows if not (
        e["event"] == "packet" and e["payload_hex"].startswith("fc"))])
    assert not analyze_capture(capture)["passed"]
