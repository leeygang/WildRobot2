#!/usr/bin/env bash
# Runs on the Linux PC over SSH. Only the verified ARM64 ELF goes to stdout.
set -euo pipefail
umask 077
exec 3>&1 1>&2
stage() { echo "WR2_STAGE $1"; }
stage prerequisites
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH" RUSTUP_TOOLCHAIN=stable
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Expected an x86_64 Linux build host'; exit 1; }
for tool in cargo rustc uv cc readelf flock sha256sum; do
    command -v "$tool" || { echo "Missing $tool on the Linux PC. Run bash setup.sh pc from the Mac."; exit 1; }
done
toolchain="$HOME/.local/opt/wr2/arm-gnu-toolchain-13.3.rel1-x86_64-aarch64-none-linux-gnu"
cross="$toolchain/bin/aarch64-none-linux-gnu"
[[ -x $cross-gcc && -x $cross-ar && -f $toolchain/.wr2-verified ]] ||
    { echo 'Missing pinned Arm compiler. Run bash setup.sh pc from the Mac.'; exit 1; }
echo "Pi sysroot: $("$cross-gcc" -print-sysroot)"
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
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$cross-gcc"
export CC_aarch64_unknown_linux_gnu="$cross-gcc"
export AR_aarch64_unknown_linux_gnu="$cross-ar"
# Do not reuse objects linked against Ubuntu's newer ARM64 glibc.
export CARGO_TARGET_DIR="$base/target-arm-13.3"
cargo build "${args[@]}" --target "$target"
stage artifact
arm="$CARGO_TARGET_DIR/$target/release/wr2"
LC_ALL=C readelf -h "$arm" | grep -E 'Machine: +AArch64'
LC_ALL=C readelf --version-info "$arm" | grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' | sort -Vu | tail -1
echo "WR2_ARM64_SHA256 $(sha256sum "$arm" | cut -d' ' -f1)"
cat "$arm" >&3
