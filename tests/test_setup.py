"""Exercise setup with simulated hosts. Never install packages or open a device."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "setup.sh").read_text()
ARM = "arm-gnu-toolchain-13.3.rel1-x86_64-aarch64-none-linux-gnu"


def test_mac_sends_quoted_setup_to_both_logins(tmp_path):
    # Print the SSH arguments in place of connecting or prompting for sudo.
    source = SCRIPT.replace("exec ssh -t", r"""exec /usr/bin/printf '%s\0' ssh -t""")
    assert "exec ssh" not in source
    (tmp_path / "setup.sh").write_text(source)
    (tmp_path / "mock").write_text("uname() { echo Darwin; }\n")
    env = dict(
        os.environ,
        BASH_ENV=str(tmp_path / "mock"),
        LINUX_PUBLIC_IP="192.0.2.5",
        LINUX_PUBLIC_PORT="2022",
    )
    result = subprocess.check_output(
        ["bash", "setup.sh", "all", "--check"], cwd=tmp_path, env=env
    )
    args = result.decode().split("\0")
    calls = [args[i : i + 4] for i, token in enumerate(args) if token == "-p"]
    assert [row[1:3] for row in calls] == [
        ["2022", "leeygang@192.0.2.5"],
        ["22", "leeygang@wrdev.local"],
    ]
    for call, role in zip(calls, ("pc", "pi"), strict=True):
        command = shlex.split(call[3])
        assert command[:2] == ["bash", "-c"] and command[-2:] == [role, "--check"]
        subprocess.run(["bash", "-n"], input=command[2], text=True, check=True)


@pytest.fixture
def ubuntu(tmp_path):
    # Limit PATH to utilities working on the fixture. No actual SSH, sudo, Cargo or compiler.
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in "dirname grep tr tee cp mkdir touch cut sort head".split():
        (tools / name).symlink_to(shutil.which(name))
    for name in (
        "wr2",
        "etc/udev/rules.d",
        "boot/firmware",
        ".venv/bin",
        "proc/device-tree",
    ):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    (tmp_path / "etc/os-release").write_text("ID=ubuntu\nPRETTY_NAME=Ubuntu\n")
    (tmp_path / "proc/device-tree/model").write_text("Raspberry Pi 4 Model B")
    (tmp_path / "boot/firmware/config.txt").write_text("# Existing settings\n")
    for name in ["pyproject.toml", "uv.lock"]:
        (tmp_path / name).touch()
    (tmp_path / ".venv/bin/python").symlink_to(shutil.which("bash"))
    source = SCRIPT.replace("$EUID", "1000")
    for prefix in ("/etc/", "/boot/", "/proc/", "/dev/spidev"):
        source = source.replace(prefix, f"{tmp_path}{prefix}")
    source = source.replace(".venv/bin/python -B", "python_mock -B")
    source = source.replace('"$cross-gcc" -print-sysroot', 'echo "$toolchain/sysroot"')
    source = source.replace('"$cross-gcc" -dumpmachine', "echo aarch64-none-linux-gnu")
    (tmp_path / "setup.sh").write_text(source)
    mock = tmp_path / "mock"
    mock.write_text(r"""
uname() { if [[ $1 == -s ]]; then echo Linux; else echo "$ARCH"; fi; }
record() { echo "$*" >> "$HOME/commands"; }
id() { echo test; }
sudo() {
    record sudo "$@"
    case "$1" in tee|cp) "$@" ;; esac
}
getent() { return 0; }
uv() { record uv "$@"; }
rustup() { record rustup "$@"; echo aarch64-unknown-linux-gnu; }
rustc() { echo rustc 1.91.1; }
cargo() { record cargo "$@"; }
curl() { record curl "$@"; }
sha256sum() { read -r line; record sha256sum "$line"; [[ $BAD_HASH == 0 ]]; }
tar() {
    record tar "$@"
    mkdir -p "$toolchain/bin" "$toolchain/sysroot/lib64"
    touch "$toolchain/sysroot/lib64/libm.so.6"
    ln_placeholder="$HOME/bin/grep"
    # Placeholders satisfy the executable-file checks. Neither one runs.
    cp "$ln_placeholder" "$cross-gcc"
    cp "$ln_placeholder" "$cross-ar"
}
for name in cc flock readelf fuser systemctl hostname getconf nvidia-smi python_mock; do
    eval "$name() { record $name \"\$@\"; }"
done
""")

    def invoke(arch, *args, bad_hash=False):
        cmdfile = tmp_path / "commands"
        cmdfile.write_text("")
        proc = subprocess.run(
            ["/bin/bash", "setup.sh", *args],
            cwd=tmp_path,
            env=dict(
                HOME=str(tmp_path),
                PATH=str(tools),
                BASH_ENV=str(mock),
                ARCH=arch,
                BAD_HASH=str(int(bad_hash)),
            ),
            text=True,
            capture_output=True,
        )
        return proc, cmdfile.read_text()

    return invoke


def test_linux_pc_uses_pinned_toolchain_and_reuses_it(ubuntu):
    result, steps = ubuntu("x86_64")
    assert result.returncode == 0, result.stderr
    assert "rustup toolchain install stable" in steps
    assert ARM in steps and ARM in (ROOT / "scripts/build_rust_linux.sh").read_text()
    assert steps.index("sha256sum ") < steps.index("tar -xJf")
    assert "--extra training" in steps and "--extra runtime" in steps
    result, steps = ubuntu("x86_64", "pc", "--check")
    assert result.returncode == 0, result.stderr
    assert "sudo " not in steps and "tar " not in steps and "uv sync" not in steps


def test_bad_toolchain_download_never_extracted(ubuntu):
    result, steps = ubuntu("x86_64", "pc", bad_hash=True)
    assert result.returncode and "sha256sum " in steps and "tar " not in steps


def test_pi_is_runtime_only_and_preserves_boot_configuration(ubuntu, tmp_path):
    for _ in range(2):
        result, steps = ubuntu("aarch64", "pi")
        assert result.returncode == 0, result.stderr
        assert "--extra runtime" in steps and "--os-only" in steps
        assert all(
            s not in steps for s in ("--extra training", "cargo ", "rustup ", "reboot")
        )
    boot = tmp_path / "boot/firmware/config.txt"
    assert boot.read_text().count("dtparam=spi=on") == 1
    assert Path(str(boot) + ".wr2-backup").read_text() == "# Existing settings\n"
    assert 'MODE="0660"' in (tmp_path / "etc/udev/rules.d/99-wr2-io.rules").read_text()
    result, steps = ubuntu("aarch64", "--check")
    assert result.returncode == 0 and "sudo " not in steps


def test_wrong_target_fails_before_system_changes(ubuntu):
    result, steps = ubuntu("x86_64", "pi")
    assert result.returncode and not steps
