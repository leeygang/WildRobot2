"""Exercise the Mac supervisor without a build server, Codex process or robot."""

import hashlib
import json
import subprocess
import tarfile
from types import SimpleNamespace
import zipfile

import pytest

from scripts import rust_linux as pipeline


ELF = b"\x7fELF\x02\x01" + bytes(12) + b"\xb7\0" + bytes(44) + b"GLIBC_2.38\0"
PATCH = b"""diff --git a/runtime/src/main.rs b/runtime/src/main.rs
--- a/runtime/src/main.rs
+++ b/runtime/src/main.rs
@@ -1 +1 @@
-broken
+fixed
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    out = root / "build/rust-linux"
    out.mkdir(parents=True)
    monkeypatch.setattr(pipeline, "ROOT", root)
    monkeypatch.setattr(pipeline, "OUT", out)
    monkeypatch.setattr(pipeline, "SOURCES", ["runtime", "wr2/descriptions"])
    monkeypatch.setattr(pipeline, "BUNDLE", root / "bundle")
    monkeypatch.setenv("LINUX_PUBLIC_IP", "192.0.2.5")
    monkeypatch.setenv("LINUX_PUBLIC_PORT", "2077")
    for name, contents in {
        "runtime/src/main.rs": "broken\n",
        "runtime/tests/parity.py": "broken\n",
        "wr2/descriptions/wr2/standing_pose.json": "{}",
        "wr2/descriptions/wr2/motors.yml": "calibration",
        "scripts/build_rust_linux.sh": "worker",
        "scripts/install_rust_linux.sh": "installer",
        ".env": "excluded",
        ".gitignore": "build/\n",
    }.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    pipeline.BUNDLE.mkdir()
    manifest = json.dumps({"sha256": {"policy.onnx": pipeline.sha(b"test")}}).encode()
    (pipeline.BUNDLE / "manifest.json").write_bytes(manifest)
    (pipeline.BUNDLE / "policy.onnx").write_bytes(b"test")
    monkeypatch.setattr(pipeline, "MANIFEST", pipeline.sha(manifest))
    wheel = out / "ort.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for name in (
            "LICENSE",
            "ThirdPartyNotices.txt",
            "Privacy.md",
            "capi/libonnxruntime.so.1.23.2",
            "capi/libonnxruntime_providers_shared.so",
        ):
            z.writestr("onnxruntime/" + name, b"fixture")
    monkeypatch.setattr(pipeline, "ort_wheel", lambda: wheel)
    pipeline.git("init", "-q")
    pipeline.git("config", "user.email", "fixture@example.invalid")
    pipeline.git("config", "user.name", "Fixture")
    pipeline.git("config", "commit.gpgsign", "false")
    pipeline.git("add", ".")
    pipeline.git("commit", "-qm", "baseline")
    return root


def simulate(monkeypatch, failures, patch=PATCH, data=ELF, original=ELF):
    run = subprocess.run
    calls = []

    def fake(cmd, **kw):
        if cmd[0] == "git":
            return run(cmd, **kw)
        calls.append(cmd[0])
        if cmd[0] == "codex":
            assert "read-only" in cmd
            assert b"test diagnostic" in kw["input"]
            return subprocess.CompletedProcess(cmd, 0, patch)
        assert cmd[0] == "ssh" and "leeygang@192.0.2.5" in cmd
        assert cmd[cmd.index("-p") + 1] == "2077"
        assert "StrictHostKeyChecking=yes" in cmd
        with tarfile.open(fileobj=kw["stdin"], mode="r:gz") as src:
            assert ".env" not in src.getnames()
            text = src.extractfile("runtime/src/main.rs").read()
        if failures:
            stage = failures.pop(0)
            kw["stderr"].write(f"WR2_STAGE {stage}\ntest diagnostic 192.0.2.5\n".encode())
            return subprocess.CompletedProcess(cmd, 255 if stage == "ssh" else 1)
        if "codex" in calls:
            assert text == b"fixed\n"
            assert (pipeline.ROOT / "runtime/src/main.rs").read_text() == "broken\n"
        for stage in pipeline.PHASES:
            kw["stderr"].write(f"WR2_STAGE {stage}\n".encode())
        kw["stderr"].write(f"WR2_ARM64_SHA256 {hashlib.sha256(original).hexdigest()}\n".encode())
        kw["stdout"].write(data)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(pipeline.subprocess, "run", fake)
    return calls


def test_loop_retests_isolated_patch_and_packages_verified_elf(project, monkeypatch):
    calls = simulate(monkeypatch, ["tests"])
    pipeline.run(SimpleNamespace(prepare=False, max_fixes=2))
    assert calls == ["ssh", "codex", "ssh"]
    assert (project / "runtime/src/main.rs").read_text() == "fixed\n"
    assert json.loads((pipeline.OUT / "status.json").read_text())["state"] == "passed"
    with tarfile.open(pipeline.OUT / "wr2-arm64.tar.gz") as archive:
        assert archive.extractfile("REVISION").read().decode().strip() == pipeline.revision()
        assert archive.extractfile("runtime/target/release/wr2").read() == ELF
        verified = set()
        for line in archive.extractfile("binary.sha256").read().decode().splitlines():
            digest, name = line.split("  ")
            assert digest == pipeline.sha(archive.extractfile(name).read())
            verified.add(name)
        assert verified == {
            "runtime/target/release/wr2", "session/standing_pose.json",
            "bundle/manifest.json", "bundle/policy.onnx",
        }
        assert "install-on-pi.sh" in archive.getnames()
        assert "session/motors.yml" not in archive.getnames()


@pytest.mark.parametrize("stage", ["ssh", "prerequisites", "transfer", "dependencies", "artifact"])
def test_infrastructure_errors_skip_codex(project, monkeypatch, stage):
    calls = simulate(monkeypatch, [stage])
    with pytest.raises(RuntimeError, match="Failed at"):
        pipeline.run(SimpleNamespace(prepare=False, max_fixes=3))
    assert calls == ["ssh"]
    assert "192.0.2.5" not in (pipeline.OUT / "linux-0.log").read_text()
    assert not (pipeline.OUT / "wr2-arm64.tar.gz").exists()


@pytest.mark.parametrize("data", [b"invalid", ELF + b"corrupt"])
def test_wrong_architecture_and_transfer_corruption(project, monkeypatch, data):
    simulate(monkeypatch, [], data=data)
    with pytest.raises(RuntimeError, match="ELF|checksum"):
        pipeline.run(SimpleNamespace(prepare=False, max_fixes=0))


def test_newer_glibc_is_rejected_before_packaging(project, monkeypatch):
    binary = ELF + b"GLIBC_2.43\0"
    calls = simulate(monkeypatch, [], data=binary, original=binary)
    with pytest.raises(RuntimeError, match=r"wr2.*2\.43.*2\.41"):
        pipeline.run(SimpleNamespace(prepare=False, max_fixes=3))
    assert calls == ["ssh"]
    assert not (pipeline.OUT / "wr2-arm64.tar.gz").exists()


def test_pi_abi_boundary():
    pipeline.check_pi_glibc("wr2", ELF + b"GLIBC_2.9\0GLIBC_2.41\0")
    with pytest.raises(RuntimeError, match="onnxruntime"):
        pipeline.check_pi_glibc("onnxruntime", b"GLIBC_2.43\0GLIBC_2.27\0")


@pytest.mark.parametrize("patch", [PATCH, PATCH.replace(b"src/main.rs", b"tests/parity.py")])
def test_failed_or_out_of_scope_repairs_never_reach_checkout(project, monkeypatch, patch):
    before = pipeline.revision()
    simulate(monkeypatch, ["tests", "tests"], patch)
    with pytest.raises(RuntimeError, match="Failed at|out-of-scope"):
        pipeline.run(SimpleNamespace(prepare=False, max_fixes=1))
    assert before == pipeline.revision()
    assert (project / "runtime/src/main.rs").read_text() == "broken\n"


def test_no_repair_without_opt_in(project, monkeypatch):
    calls = simulate(monkeypatch, ["native"])
    with pytest.raises(RuntimeError, match="Failed at native"):
        pipeline.run(SimpleNamespace(prepare=False, max_fixes=0))
    assert calls == ["ssh"]


def test_prepare_with_no_network(project, monkeypatch):
    calls = simulate(monkeypatch, [])
    monkeypatch.delenv("LINUX_PUBLIC_IP", raising=False)
    pipeline.run(SimpleNamespace(prepare=True, max_fixes=0))
    assert not calls
    assert (pipeline.OUT / "source.tar.gz").is_file()
    assert not (pipeline.OUT / "wr2-arm64.tar.gz").exists()


def test_platform_scripts_parse():
    for script in ("build_rust_linux", "install_rust_linux", "deploy_wrdev", "qualify_rust_walk"):
        subprocess.run(["bash", "-n", pipeline.ROOT / "scripts" / f"{script}.sh"], check=True)
