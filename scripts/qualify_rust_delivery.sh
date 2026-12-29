#!/usr/bin/env bash
# Attended, bounded 19-servo test. No general arming, policy driving or automatic retry of a trial.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ -t 0 && -t 1 ]] || { echo 'Use an attended Mac terminal.' >&2; exit 1; }
host=leeygang@wrdev.local
log=build/wrdev/deploy.log
bundle=results/runtime/wr2_cad20261220_restored40m
base=results/runtime/rust_delivery
if [[ ${1:-} == --walk-bundle ]]; then
    log=build/wrdev-walk/deploy.log
    bundle=results/validation/wr2_pitch10_phase_200m_review/best_bundle
    base=results/runtime/rust_walk
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--walk-bundle]" >&2; exit 2
fi
build=$(sed -n 's/^WR2 BUILD AND TESTS PASSED in //p' "$log" | tail -1)
revision=$(awk '/^Building [0-9a-f]+ on / {print $2}' "$log" | tail -1)
binary_sha=$(awk '$2 ~ /\/runtime\/target\/release\/wr2$/ {print $1}' "$log" | tail -1)
[[ $build =~ ^/home/leeygang/projects/WildRobot2/results/runtime/rust/build\.[a-zA-Z0-9]+$ &&
   $revision =~ ^[0-9a-f]{40}$ && $binary_sha =~ ^[0-9a-f]{64}$ ]] ||
    { echo 'Missing successful Rust deployment. Run scripts/deploy_wrdev.sh.' >&2; exit 1; }
git diff --quiet "$revision" -- runtime/src runtime/Cargo.toml runtime/Cargo.lock runtime/build.rs runtime/vendor wr2/descriptions/wr2/{wr2.xml,wr2_mjx.xml,actuator_order.txt} ||
    { echo 'Rust code or model changed. Run scripts/deploy_wrdev.sh before qualification.' >&2; exit 1; }
bundle_sha=$(shasum -a 256 "$bundle/manifest.json" | cut -d' ' -f1)
run=delivery_$(date -u +%Y%m%d_%H%M%S)
out=$base/$run
mkdir -p "$base"
mkdir "$out"
echo "Local results: $out"
echo 'Check right elbow ID 42 with servo power OFF. Do not proceed if it binds, heats or lacks clearance.'
echo 'Rigidly support the torso with both feet clear. Support both arms through release. Keep the cutoff in reach.'
echo 'Stop other controllers. Power all buses with torque OFF only after mechanical checks.'
read -r -p 'Type CHECKED when ready for read-only preflight, or Enter to cancel: ' ready
[[ $ready == CHECKED ]] || { echo 'Cancelled. No connection made.'; exit 1; }

opts=(-o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes
      -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=6)
# Send the remote program as the command so stdin stays connected to the operator.
remote=$(cat <<'PI'
set -eu
umask 077
cd "$build"
test "$(cat REVISION)" = "$revision"
echo "$binary_sha  runtime/target/release/wr2" | sha256sum -c -
echo "$bundle_sha  bundle/manifest.json" | sha256sum -c -
mkdir "$run"
echo "Pi results: $PWD/$run"
cp REVISION "$run/"
cp "$HOME/projects/WildRobot2/wr2/descriptions/wr2/motors.yml" "$run/"
cp bundle/manifest.json "$run/bundle-manifest.json"
sha256sum runtime/target/release/wr2 "$run/motors.yml" > "$run/hashes"
"$py" - "$run" <<'PY'
import os, subprocess, sys, yaml
from pathlib import Path
config = yaml.safe_load((Path(sys.argv[1])/'motors.yml').read_text())
if config['motors']['right_elbow_pitch']['id'] != 42:
    sys.exit('Expected right elbow ID 42. Check hardware mapping.')
for dev in [b['port'] for b in config['boards'].values()] + ['/dev/spidev0.0']:
    if not os.access(dev, os.R_OK|os.W_OK) or subprocess.run(['fuser',dev]).returncode!=1:
        sys.exit(f'Busy or inaccessible device {dev}')
PY
export ORT_DYLIB_PATH="$PWD/onnxruntime/capi/libonnxruntime.so.1.23.2"
exec runtime/target/release/wr2 delivery --armed --bundle bundle --hardware-config "$run/motors.yml" --report "$run/delivery.json"
PI
)
py=$(sed -n 's/^Python reference //p' "$log" | tail -1)
[[ $py =~ ^/home/leeygang/projects/WildRobot2/[a-zA-Z0-9_./-]+/bin/python$ ]] ||
    { echo 'No verified Pi Python environment in deployment log.' >&2; exit 1; }
status=0
ssh -t "${opts[@]}" "$host" "build='$build' revision='$revision' run='$run' binary_sha='$binary_sha' bundle_sha='$bundle_sha' py='$py'
$remote" 2>&1 | tee "$out/run.log" || status=${PIPESTATUS[0]}
if grep -q '^Pi results: ' "$out/run.log"; then
    if ! grep -q 'All 19 servos verified torque OFF' "$out/run.log"; then
        echo 'No complete release confirmation. If arming started, support WR2 and cut power immediately.' >&2
    fi
    scp -Cr "${opts[@]}" "$host:$build/$run" "$out/traces"
    if [[ -s $out/traces/delivery.json ]]; then
        .venv/bin/python -m wr2.tools.assess_rust_delivery "$out/traces" "$bundle" | tee "$out/verification.txt"
    else
        echo 'No complete report. Review run.log before further testing.' >&2
        exit 1
    fi
fi
exit "$status"
