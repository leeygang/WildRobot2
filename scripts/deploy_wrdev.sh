#!/usr/bin/env bash
# Stage a pinned, offline ARM64 build. Never touch the Pi checkout or robot I/O.
set -euo pipefail
umask 077

cd "$(dirname "$0")/.."
root=$PWD
cache=$root/build/wrdev
actor=results/runtime/wr2_cad20261220_restored40m
if [[ ${1:-} == --walk ]]; then
    shift
    cache=$root/build/wrdev-walk
    actor=results/validation/wr2_recovery_200m_review/clearance_bundle
    echo "f05214019682ff265dddf669b355a86f5f7a98d6d6a3e7512a918f7b4a5d0eb7  $actor/manifest.json" | shasum -a 256 -c -
fi
archive=$cache/wr2-arm64.tar.gz
mkdir -p "$cache"
sources=(runtime wr2/__init__.py wr2/{actuation,policies,sensing,sim}
    wr2/descriptions/default.yml wr2/descriptions/wr2/{actuator_order.txt,robot.yml,wr2.xml,wr2_mjx.xml}
    wr2/agents/{__init__,bno085_test_loop}.py
    wr2/tools/{__init__,qualify_walk,qualify_delivery,qualify_runtime,stand_feedback,servo_setup,icm45686_remote,analyze_bno085}.py)

prepare() {
    local rev stage name file hash
    rev=$(git rev-parse HEAD)
    stage=$(mktemp -d "$cache/package.XXXXXX")
    echo "Staging $rev in $stage"
    git archive "$rev" "${sources[@]}" | tar -xf - -C "$stage"
    printf '%s\n' "$rev" > "$stage/REVISION"
    mkdir -p "$stage"/{bundle,session,.cargo,dist}
    cp "$actor"/{manifest.json,policy.onnx,contract.json,training_config.yaml,run_config.json} "$stage/bundle/"
    if [[ $cache == "$root/build/wrdev-walk" ]]; then
        cp wr2/descriptions/wr2/{motors.yml,standing_pose.json} "$stage/session/"
    else
        cp results/runtime/qualification/20261228_012644_256490/{motors.yml,standing_pose.json,ticks.jsonl,walk.json} "$stage/session/"
    fi

    if [[ -x build/rust/toolchain/bin/cargo ]]; then
        export PATH="$root/build/rust/toolchain/bin:$PATH" CARGO_HOME="$root/build/rust/cargo"
    fi
    (cd "$stage" && cargo vendor --locked --offline --manifest-path runtime/Cargo.toml crates > .cargo/config.toml)

    # Official release manifest for Rust 1.91.1, aarch64-unknown-linux-gnu.
    for name in rustc cargo rust-std; do
        case $name in
            rustc) hash=b9040293bc84d8b48cb859dcd0e95955c13ea29e3e637c7556bf7f0c12972217 ;;
            cargo) hash=827692e153382eadc39b6f1262e20ed9671e1c0abf2fb14b5095816d2b295a15 ;;
            rust-std) hash=6aed0726a0fe50cbd488f6c5dd7a053c17ff57b8b361d14bcd216ea9939fb531 ;;
        esac
        file=$name-1.91.1-aarch64-unknown-linux-gnu.tar.xz
        if [[ -f build/rust/$file ]]; then
            cp "build/rust/$file" "$stage/dist/"
        else
            curl -fsSL --retry 2 "https://static.rust-lang.org/dist/2025-11-10/$file" -o "$stage/dist/$file"
        fi
        echo "$hash  $stage/dist/$file" | shasum -a 256 -c -
    done

    # Extract the native library and notices from the same wheel pinned in uv.lock.
    if [[ ! -f $cache/ort.whl && -f $root/build/wrdev/ort.whl ]]; then
        cp "$root/build/wrdev/ort.whl" "$cache/ort.whl"
    fi
    if [[ ! -f $cache/ort.whl ]]; then
        curl -fsSL --retry 2 "$(awk -F'"' '/onnxruntime-1.23.2-cp310-cp310-.*aarch64.*whl/ {print $2; exit}' uv.lock)" -o "$cache/ort.whl"
    fi
    echo "8f7d1fe034090a1e371b7f3ca9d3ccae2fabae8c1d8844fb7371d1ea38e8e8d2  $cache/ort.whl" | shasum -a 256 -c -
    unzip -q "$cache/ort.whl" 'onnxruntime/capi/libonnxruntime*.so*' 'onnxruntime/LICENSE' \
        'onnxruntime/ThirdPartyNotices.txt' 'onnxruntime/Privacy.md' -d "$stage"

    cat > "$stage/build-on-pi.sh" <<'PI'
#!/usr/bin/env bash
set -euo pipefail
echo "Building $(cat REVISION) on $(hostname) / $(uname -sm) in $PWD"
[[ $(uname -sm) == 'Linux aarch64' ]] || { echo 'Expected 64-bit Raspberry Pi Linux'; exit 1; }
command -v cc
export CARGO_HOME="$PWD/cargo-home" CARGO_BUILD_JOBS=2
for name in rustc cargo rust-std; do
    pkg=$name-1.91.1-aarch64-unknown-linux-gnu
    tar -xf "dist/$pkg.tar.xz" -C dist
    sh "dist/$pkg/install.sh" --prefix="$PWD/toolchain" --disable-ldconfig
done
export PATH="$PWD/toolchain/bin:$PATH"
rustc --version
cargo --version
cargo build --manifest-path runtime/Cargo.toml --release --frozen
cargo test --manifest-path runtime/Cargo.toml --release --frozen
binary="$PWD/runtime/target/release/wr2"
export ORT_DYLIB_PATH="$PWD/onnxruntime/capi/libonnxruntime.so.1.23.2"
sha256sum "$binary" "$ORT_DYLIB_PATH"
"$binary" run --bundle bundle --dry-run --max-steps 500 --command 0.04 0 0 --log mock.jsonl
"$binary" replay --bundle bundle --session mock.jsonl
if [[ -e session/walk.json ]]; then
    "$binary" replay --bundle bundle --session session/ticks.jsonl
    "$binary" replay --bundle bundle --session session/walk.json
else
    "$binary" supported-walk --dry-run --bundle bundle --hardware-config session/motors.yml --log session/walk.jsonl
    "$binary" replay --bundle bundle --session session/walk.jsonl
fi
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
repo="$HOME/projects/WildRobot2"
for py in "$repo"/results/runtime/qualification/source/*/.venv/bin/python "$repo/.venv/bin/python" "$(command -v python3)"; do
    if [[ -x $py ]] && "$py" -c 'import numpy, yaml, onnxruntime' 2>/dev/null; then
        echo "Python reference $py"
        "$py" runtime/tests/parity.py --bundle bundle --binary "$binary" --hardware-config session/motors.yml
        echo "WR2 BUILD AND TESTS PASSED in $PWD"
        exit 0
    fi
done
echo "Rust tests and replays passed. Missing Python environment for cross-language parity." >&2
exit 1
PI
    bash -n "$stage/build-on-pi.sh"
    COPYFILE_DISABLE=1 tar -C "$stage" -cf - . | gzip -1 > "$stage.tar.gz"
    mv "$stage.tar.gz" "$archive"
    (cd "$cache" && shasum -a 256 wr2-arm64.tar.gz > wr2-arm64.sha256)
    cp "$stage/REVISION" "$cache/REVISION"
    echo "Ready: $archive"
}

installer=build-on-pi.sh
deploy_log=$cache/deploy.log
case ${1:-} in
    --prepare) prepare; exit ;;
    --from-linux)
        [[ $cache == "$root/build/wrdev-walk" ]] || exit 2
        cache=$root/build/rust-linux
        archive=$cache/wr2-arm64.tar.gz
        installer=install-on-pi.sh
        python3 - "$cache/status.json" "$(git rev-parse HEAD)" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
status = json.loads(path.read_text()) if path.exists() else {}
if status.get("state") != "passed" or status.get("revision") != sys.argv[2]:
    sys.exit("Run python3 scripts/rust_linux.py for the current revision first.")
PY
        [[ $(cat "$cache/REVISION") == "$(git rev-parse HEAD)" ]]
        git diff --quiet HEAD -- "${sources[@]}" wr2/descriptions/wr2/{motors.yml,standing_pose.json}
        ;;
    '')
        if [[ ! -f $archive || ! -f $cache/wr2-arm64.sha256 || ! -f $cache/REVISION ]] ||
            { [[ $cache == "$root/build/wrdev-walk" ]] && [[ $(cat "$cache/REVISION") != "$(git rev-parse HEAD)" ]]; } ||
            ! git diff --quiet "$(cat "$cache/REVISION")" HEAD -- "${sources[@]}"; then
            prepare
        fi
        ;;
    *) echo "Usage: $0 [--walk] [--prepare | --from-linux]" >&2; exit 2 ;;
esac

echo "Deploying runtime revision $(cat "$cache/REVISION")"
(cd "$cache" && shasum -a 256 -c wr2-arm64.sha256)
hash=$(awk '{print $1}' "$cache/wr2-arm64.sha256")
[[ $hash =~ ^[0-9a-f]{64}$ ]]
ssh -T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes \
    -o ConnectTimeout=10 -o ServerAliveInterval=20 -o ServerAliveCountMax=6 \
    leeygang@wrdev.local "set -eu
    umask 077
    base=\$HOME/projects/WildRobot2/results/runtime/rust
    mkdir -p \"\$base\"
    cd \"\$(mktemp -d \"\$base/build.XXXXXX\")\"
    echo \"Receiving package in \$PWD\"
    cat > package.tar.gz
    echo '$hash  package.tar.gz' | sha256sum -c -
    tar -xzf package.tar.gz
    bash -o pipefail -c 'bash $installer 2>&1 | tee build.log'" \
    < "$archive" 2>&1 | tee "$deploy_log"
