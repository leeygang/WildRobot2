#!/usr/bin/env bash
# One harness-supported trial. The optional delivery fixture is a separate command.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ $# == 1 ]] || { echo 'Select exactly one walking or diagnostic mode.' >&2; exit 2; }
case ${1:-} in
    --prepare) exec bash scripts/deploy_wrdev.sh --walk --prepare ;;
    --deploy) exec bash scripts/deploy_wrdev.sh --walk ;;
    --deploy-linux) exec bash scripts/deploy_wrdev.sh --walk --from-linux ;;
    --delivery) exec bash scripts/qualify_rust_delivery.sh --walk-bundle ;;
    --run | --walk | --read-only) ;;
    *) echo "Usage: $0 --run | --prepare | --deploy | --deploy-linux | --delivery | --walk | --read-only" >&2; exit 2 ;;
esac
[[ -t 0 && -t 1 ]] || { echo 'Use an attended Mac terminal.' >&2; exit 1; }
host=leeygang@wrdev.local
log=build/wrdev-walk/deploy.log
base=results/runtime/rust_walk
bundle=results/validation/wr2_recovery_200m_review/clearance_bundle
manifest=f05214019682ff265dddf669b355a86f5f7a98d6d6a3e7512a918f7b4a5d0eb7
echo "$manifest  $bundle/manifest.json" | shasum -a 256 -c -
echo "c315865d0da4258667443ebe74c49b97f19fa0622b5ab4fdeffbc662edbba844  $bundle/../clearance_normal_1.npz" | shasum -a 256 -c -
.venv/bin/python -c 'import onnxruntime'
opts=(-o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes
      -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=6)
pose_sha=$(shasum -a 256 wr2/descriptions/wr2/standing_pose.json | cut -d' ' -f1)
inputs=(runtime wr2/descriptions/wr2/{wr2.xml,wr2_mjx.xml,standing_pose.json,actuator_order.txt})

load_deployment() {
    [[ -s $log ]] || return 1
    build=$(sed -n 's/^WR2 BUILD AND TESTS PASSED in //p' "$log" | tail -1)
    revision=$(awk '/^Building [0-9a-f]+ on / {print $2}' "$log" | tail -1)
    binary=$(awk '$2 ~ /\/runtime\/target\/release\/wr2$/ {print $1}' "$log" | tail -1)
    py=$(sed -n 's/^Python reference //p' "$log" | tail -1)
    [[ $build =~ ^/home/leeygang/projects/WildRobot2/results/runtime/rust/build\.[a-zA-Z0-9]+$ &&
       $py =~ ^/home/leeygang/projects/WildRobot2/[a-zA-Z0-9_./-]+/bin/python$ &&
       $revision =~ ^[0-9a-f]{40}$ && $binary =~ ^[0-9a-f]{64}$ ]] || return 1
    git diff --quiet "$revision" -- "${inputs[@]}"
}

# Probe files only. An SSH failure must abort the run, never select a powered stage.
check_pi() {
    ssh -T "${opts[@]}" "$host" "export build='$build' revision='$revision' binary='$binary' py='$py'
export manifest='$manifest' pose_sha='$pose_sha'
exec sh -s" <<'PI'
set -eu
if ! cd "$build" || ! test -x "$py" || ! test -x runtime/target/release/wr2 ||
   ! test "$(cat REVISION)" = "$revision" ||
   ! printf '%s  %s\n' "$binary" runtime/target/release/wr2 "$manifest" bundle/manifest.json "$pose_sha" session/standing_pose.json | sha256sum -c - >/dev/null 2>&1; then
    echo deploy
else
    echo walk
fi
PI
}

if [[ $1 == --read-only ]]; then
    echo 'Stationary Rust diagnostic, 1500 ticks. No torque or movement commands.'
    echo 'Support WR2, stop other controllers and keep the torso still. Servo power ON, torque OFF.'
else
    echo 'Servo power ON, torque OFF. Support WR2 in the overhead harness with the cutoff in reach.'
    echo 'Stop other controllers. Keep the limbs and walkway clear. Wait for the WALK prompt in this terminal.'
fi
if [[ $1 == --run ]]; then
    echo '[1/4] Checking the Rust deployment.'
    git diff --quiet HEAD -- "${inputs[@]}" || { echo 'Commit runtime or model changes before deployment.' >&2; exit 1; }
    stage=deploy
    if load_deployment; then
        stage=$(check_pi)
    fi
    case $stage in
        deploy)
            echo '[1/4] Building and testing the walking bundle on the Linux PC.'
            python3 scripts/rust_linux.py
            echo '[1/4] Installing the verified ARM64 build on the Pi.'
            bash scripts/deploy_wrdev.sh --walk --from-linux
            load_deployment || { echo 'Deployment verification failed.' >&2; exit 1; }
            ;;
        walk) echo "[1/4] Verified existing build $revision." ;;
        *) echo 'Unexpected Pi check result.' >&2; exit 1 ;;
    esac
else
    load_deployment || { echo 'Matching installation required. Build and deploy separately.' >&2; exit 1; }
    echo "Using installed build $revision."
fi
prefix=walk
if [[ $1 == --read-only ]]; then prefix=read_only; fi
run=${prefix}_$(date -u +%Y%m%d_%H%M%S)
out=$base/$run
mkdir -p "$base"
mkdir "$out"
cp -R "$bundle" "$out/bundle"
cp "$bundle/../clearance_normal_1.npz" "$out/sim.npz"
echo "Local results: $out"
remote=$(cat <<'PI'
set -eu
umask 077
cd "$build"
test "$(cat REVISION)" = "$revision"
echo "$binary  runtime/target/release/wr2" | sha256sum -c -
echo "$manifest  bundle/manifest.json" | sha256sum -c -
mkdir "$run"
echo "Pi results: $PWD/$run"
cp REVISION "$run/"
cp bundle/manifest.json "$run/bundle-manifest.json"
cp "$HOME/projects/WildRobot2/wr2/descriptions/wr2/motors.yml" "$run/"
cp session/standing_pose.json "$run/"
cmp "$HOME/projects/WildRobot2/wr2/descriptions/wr2/motors.yml" "$run/motors.yml"
echo "$pose_sha  $run/standing_pose.json" | sha256sum -c -
sha256sum runtime/target/release/wr2 "$run/motors.yml" "$run/standing_pose.json" > "$run/hashes"
usb_snapshot() {
    timeout -k 1s 6s "$py" - "$run" "$1" <<'USB_PY' || echo "WARNING USB $1 snapshot unavailable." >&2
PI
cat scripts/walk_usb_snapshot.py
cat <<'PI'
USB_PY
}
usb_snapshot before
trap 'usb_snapshot after' EXIT
"$py" - "$run" <<'PY'
import os, subprocess, sys, yaml
from pathlib import Path
config = yaml.safe_load((Path(sys.argv[1])/'motors.yml').read_text())
for dev in [b['port'] for b in config['boards'].values()] + ['/dev/spidev0.0']:
    if not os.access(dev, os.R_OK|os.W_OK) or subprocess.run(['fuser', dev]).returncode != 1:
        sys.exit(f'Busy or inaccessible device {dev}')
PY
export ORT_DYLIB_PATH="$PWD/onnxruntime/capi/libonnxruntime.so.1.23.2"
bin=runtime/target/release/wr2
PI
if [[ $1 == --read-only ]]; then
    cat <<'PI'
timeout -k 3s 55s "$bin" qualify walk --read-only --tempo normal --bundle bundle --hardware-config "$run/motors.yml" --log "$run/ticks.jsonl"
PI
else
    cat <<'PI'
"$bin" supported-walk --armed --bundle bundle --hardware-config "$run/motors.yml" --log "$run/walk.jsonl"
trap - EXIT
usb_snapshot after
"$bin" replay --bundle bundle --session "$run/walk.jsonl" > "$run/replay.txt"
cat "$run/replay.txt"
PI
fi
)
status=0
ssh -t "${opts[@]}" "$host" "build='$build' revision='$revision' run='$run' binary='$binary' manifest='$manifest' pose_sha='$pose_sha' py='$py'
$remote" 2>&1 | tee "$out/run.log" || status=${PIPESTATUS[0]}
if [[ $1 != --read-only ]] && ! grep -Eq '^(All 19 servos verified torque OFF|No arming attempted\.)' "$out/run.log"; then
    echo 'No release confirmation. If arming started, support WR2 and cut power now.' >&2
fi
grep -q '^Pi results: ' "$out/run.log" || exit 1
scp -Cr "${opts[@]}" "$host:$build/$run" "$out/traces"
if [[ $1 == --read-only ]]; then
    echo "Read-only diagnostic collected in $out/traces"
    [[ -s $out/traces/ticks.jsonl ]] || { echo 'No ticks collected. Check run.log.' >&2; exit 1; }
    .venv/bin/python -m wr2.tools.assess_rust_walk "$out" --read-only
    exit "$status"
fi
if grep -q '^No arming attempted\. Walk cancelled\.' "$out/run.log"; then
    echo 'Cancelled before opening robot devices.'
    exit 1
fi
.venv/bin/python -m wr2.tools.assess_rust_walk "$out" --review
exit "$status"
