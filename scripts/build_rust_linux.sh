#!/usr/bin/env bash
# Runs on the Linux PC over SSH. Only the verified ARM64 ELF goes to stdout.
set -euo pipefail
umask 077
exec 3>&1 1>&2
stage() { echo "WR2_STAGE $1"; }
stage prerequisites
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Expected an x86_64 Linux build host'; exit 1; }
for tool in cargo rustc uv cc aarch64-linux-gnu-{gcc,ar} readelf flock sha256sum; do
    command -v "$tool" || { echo "Missing $tool on the Linux PC"; exit 1; }
done
target=aarch64-unknown-linux-gnu
rustc --version
cargo --version
version=$(rustc --version | cut -d' ' -f2)
[[ $(printf '%s\n' 1.91.0 "$version" | sort -V | head -1) == 1.91.0 ]] ||
    { echo 'WR2 requires Rust 1.91 or later'; exit 1; }
[[ -d $(rustc --print target-libdir --target "$target") ]] ||
    { echo "Missing Rust standard library. Run rustup target add $target"; exit 1; }

base="$HOME/.cache/wr2-rust"
mkdir -p "$base"
exec 9>"$base/build.lock"
flock -n 9 || { echo 'Another WR2 build is using this PC'; exit 1; }
job=$(mktemp -d "$base/source.XXXXXXXX")
trap 'rm -rf -- "$job"' EXIT
cd "$job"
stage transfer
cat > source.tar.gz
echo "$1  source.tar.gz" | sha256sum -c -
tar -xzf source.tar.gz
export CARGO_TARGET_DIR="$base/target" UV_PROJECT_ENVIRONMENT="$base/venv"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc
export AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
stage dependencies
uv sync --locked --no-install-project --python 3.10 --extra runtime
py="$UV_PROJECT_ENVIRONMENT/bin/python"
ORT_DYLIB_PATH=$("$py" -c 'from pathlib import Path; import onnxruntime; print(next((Path(onnxruntime.__file__).parent/"capi").glob("libonnxruntime.so.*")))')
export ORT_DYLIB_PATH
cargo fetch --locked --manifest-path runtime/Cargo.toml
args=(--release --frozen --manifest-path runtime/Cargo.toml)
stage native
cargo build "${args[@]}"
stage tests
cargo test "${args[@]}"
bin="$CARGO_TARGET_DIR/release/wr2"
stage replay
"$bin" supported-walk --dry-run --bundle bundle --hardware-config session/motors.yml --log session/walk.jsonl
"$bin" replay --bundle bundle --session session/walk.jsonl | tee replay.log
grep -Fx 'Replay matched 240 policy steps across 965 ticks' replay.log >/dev/null
stage parity
"$py" runtime/tests/parity.py --bundle bundle --binary "$bin" --hardware-config session/motors.yml
stage cross
cargo build "${args[@]}" --target "$target"
stage artifact
arm="$CARGO_TARGET_DIR/$target/release/wr2"
LC_ALL=C readelf -h "$arm" | grep -E 'Machine: +AArch64'
echo "WR2_ARM64_SHA256 $(sha256sum "$arm" | cut -d' ' -f1)"
cat "$arm" >&3
