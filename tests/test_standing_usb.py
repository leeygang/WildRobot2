"""Exercise the trace filter and Pi entry point with no USB, sudo or motion."""

import subprocess
import sys
from unittest.mock import Mock

import pytest

from wr2.tools import qualify_delivery, setup_standing, standing_usb


@pytest.mark.parametrize("ready", [False, True])
def test_trace_only_enters_setup_after_open_and_closes_on_failure(
    tmp_path, monkeypatch, ready
):
    popen = subprocess.Popen
    children = []

    def fake_reader(cmd, **kwargs):
        if cmd[0] == "sudo":
            assert cmd[-1] == "/sys/kernel/debug/usb/usbmon/1u"
            # Send real text-format examples to the actual unprivileged awk filter.
            cmd = [
                sys.executable,
                "-u",
                "-c",
                """import time
print("READY")
print("aaa 100 S Bo:1:018:2 -115 10 = 5555dead")
print("aaa 234 C Bo:1:018:2 0 10 >")
print("bbb 300 C Bi:1:018:1 -71 0")
print("ccc 400 C Bi:1:019:1 0 8 = 12345678")
print("ddd 500 C Bi:2:018:1 0 8 = 12345678")
print("eee 600 C Ii:1:018:1 0 8 = 12345678")
time.sleep(60)"""
                if ready
                else "raise SystemExit(1)",
            ]
        child = popen(cmd, **kwargs)
        children.append(child)
        return child

    def setup(*, setup_stand):
        assert setup_stand and "--usbmon" not in sys.argv
        raise RuntimeError("simulated servo fault")

    runner = Mock(side_effect=setup)
    monkeypatch.setattr(qualify_delivery, "main", runner)
    monkeypatch.setattr(standing_usb, "adapter", lambda session: (1, 18, "5C82109855"))
    monkeypatch.setattr(subprocess, "run", Mock())
    monkeypatch.setattr(subprocess, "Popen", fake_reader)
    monkeypatch.setattr(
        sys, "argv", ["setup_standing", "--session", str(tmp_path), "--usbmon"]
    )
    with pytest.raises(
        RuntimeError, match="simulated servo fault" if ready else "Cannot open usbmon"
    ):
        setup_standing.main()
    assert all(child.poll() is not None for child in children)
    assert runner.call_count == int(ready)
    if ready:
        trace = (tmp_path / "right_leg.usbmon").read_text().splitlines()
        assert [line for line in trace if not line.startswith("#")] == [
            "aaa 100 S Bo:1:018:2 -115 10",
            "aaa 234 C Bo:1:018:2 0 10",
            "bbb 300 C Bi:1:018:1 -71 0",
        ]
