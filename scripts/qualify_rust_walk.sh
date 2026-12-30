#!/usr/bin/env bash
# Attended fixture stroke with a countdown. Walking requires WALK separately.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
case ${1:-} in
    --prepare) exec bash scripts/deploy_wrdev.sh --walk --prepare ;;
    --deploy) exec bash scripts/deploy_wrdev.sh --walk ;;
    --deploy-linux) exec bash scripts/deploy_wrdev.sh --walk --from-linux ;;
    --delivery) exec bash scripts/qualify_rust_delivery.sh --walk-bundle ;;
    --run | --walk) ;;
    *) echo "Usage: $0 --run | --prepare | --deploy | --deploy-linux | --delivery | --walk" >&2; exit 2 ;;
esac
[[ -t 0 && -t 1 ]] || { echo 'Use an attended Mac terminal.' >&2; exit 1; }
host=leeygang@wrdev.local
log=build/wrdev-walk/deploy.log
base=results/runtime/rust_walk
bundle=results/validation/wr2_pitch10_phase_200m_review/best_bundle
manifest=4143e5c257d71d5eb2cead121e084be8be8232c415547a6efc4870ff378637d8
echo "$manifest  $bundle/manifest.json" | shasum -a 256 -c -
echo "5e76b89e2f076ac753a0a582f779354b3e2962751c2d1ffd26e5939fcb894b97  $bundle/../pitch_best_normal_1.npz" | shasum -a 256 -c -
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

latest_delivery() {
    local path
    path=$(printf '%s\n' "$base"/delivery_* | LC_ALL=C sort | tail -1)
    [[ ${path##*/} =~ ^delivery_[0-9]{8}_[0-9]{6}$ ]] && echo "${path##*/}"
}

load_delivery() {
    trace=$base/$proof/traces
    [[ -n $proof && -s $trace/summary.json && -s $trace/delivery.json && -s $trace/motors.yml &&
       $(cat "$trace/REVISION") == "$revision" &&
       $(awk 'NR==1{print $1}' "$trace/hashes") == "$binary" ]] || return 1
    cmp -s "$trace/bundle-manifest.json" "$bundle/manifest.json" || return 1
    report_sha=$(shasum -a 256 "$trace/delivery.json" | cut -d' ' -f1) || return 1
    motor_sha=$(shasum -a 256 "$trace/motors.yml" | cut -d' ' -f1) || return 1
}

# A failed or interrupted walk invalidates the previous fixture evidence.
walk_history_clear() {
    .venv/bin/python - "$base" "$proof" <<'PYTHON'
import json, sys
from pathlib import Path

base, proof = Path(sys.argv[1]), sys.argv[2]

def record(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def passed(path):
    data = record(path)
    return data.get("passed") is True and data.get("release_verified") is True

if not passed(base / proof / "traces/summary.json"):
    sys.exit("Missing verified delivery or torque release.")
for walk in base.glob("walk_*"):
    if walk.name.removeprefix("walk_") < proof.removeprefix("delivery_"):
        continue
    review = record(walk / "walk_review.json")
    if not (passed(walk / "summary.json") and review.get("verdict") == "passed"
            and review.get("operator_confirmed") is True):
        sys.exit(f"{walk.name} needs a new delivery test. Cut power and inspect the buses before proceeding.")
PYTHON
}

# Probe files only. An SSH failure must abort the run, never select a powered stage.
check_pi() {
    ssh -T "${opts[@]}" "$host" "export build='$build' revision='$revision' binary='$binary' py='$py'
export manifest='$manifest' pose_sha='$pose_sha' proof='$proof' motor_sha='$motor_sha' report_sha='$report_sha'
exec sh -s" <<'PI'
set -eu
if ! cd "$build" || ! test -x "$py" || ! test -x runtime/target/release/wr2 ||
   ! test "$(cat REVISION)" = "$revision" ||
   ! printf '%s  %s\n' "$binary" runtime/target/release/wr2 "$manifest" bundle/manifest.json "$pose_sha" session/standing_pose.json | sha256sum -c - >/dev/null 2>&1; then
    echo deploy
elif test -z "$proof" || ! printf '%s  %s\n' "$report_sha" "$proof/delivery.json" \
    "$manifest" "$proof/bundle-manifest.json" "$motor_sha" "$proof/motors.yml" \
    "$motor_sha" "$HOME/projects/WildRobot2/wr2/descriptions/wr2/motors.yml" | sha256sum -c - >/dev/null 2>&1; then
    echo delivery
else
    echo walk
fi
PI
}

proof=$(latest_delivery || true)
if [[ $1 == --run ]]; then
    echo '[1/3] Keep motor power OFF. Checking the Rust deployment.'
    echo 'If delivery is required, the suspended fixture stroke starts automatically after a countdown. Walking still requires WALK.'
    git diff --quiet HEAD -- "${inputs[@]}" || { echo 'Commit runtime or model changes before deployment.' >&2; exit 1; }
    stage=deploy
    if load_deployment; then
        if ! load_delivery || ! walk_history_clear; then
            proof='' motor_sha='' report_sha=''
        fi
        stage=$(check_pi)
    fi
    case $stage in
        deploy)
            echo '[1/3] Building and testing the walking bundle on the Linux PC.'
            python3 scripts/rust_linux.py
            echo '[1/3] Installing the verified ARM64 build on the Pi.'
            bash scripts/deploy_wrdev.sh --walk --from-linux
            load_deployment || { echo 'Deployment verification failed.' >&2; exit 1; }
            ;;
        delivery | walk) echo "[1/3] Verified existing build $revision." ;;
        *) echo 'Unexpected Pi check result.' >&2; exit 1 ;;
    esac
    if [[ $stage == walk ]]; then
        echo "[2/3] Rechecking $proof. If wiring or servos changed, cancel and run --delivery."
    else
        echo '[2/3] With power OFF inspect the buses, especially the right leg. Secure WR2 on the suspended fixture.'
        echo 'After all 19 servos confirm torque OFF, switch motor power off immediately. Walk preflight starts automatically when powered.'
        prior=$(latest_delivery || true)
        bash scripts/qualify_rust_delivery.sh --walk-bundle
        proof=$(latest_delivery || true)
        [[ -n $proof && $proof != "$prior" ]] || { echo 'No new delivery evidence.' >&2; exit 1; }
        echo 'Support WR2 and switch motor power OFF before changing the fixture.'
    fi
else
    load_deployment || { echo 'Run --deploy first or use --run.' >&2; exit 1; }
fi
load_delivery || { echo 'Missing matching --delivery. Use --run to repeat the checks.' >&2; exit 1; }
if [[ $1 == --run && $stage != walk ]]; then
    # The delivery command just printed the full verification report.
    .venv/bin/python -m wr2.tools.assess_rust_delivery "$trace" "$bundle" >/dev/null
else
    .venv/bin/python -m wr2.tools.assess_rust_delivery "$trace" "$bundle"
fi
echo 'Delivery verified. Review the results before confirming the harness-supported walk.'
if [[ $1 == --run ]]; then echo '[3/3] Switch motor power OFF for the walking setup.'; fi
echo 'With power OFF fit overhead fall arrest. Clear the full zero-to-stance path, arms and walkway.'
echo 'Check ID 42, put a ruler along the path and start a side video. Keep a physical cutoff in reach.'
echo 'Stop other controllers. Fully support WR2 before powering the buses. Startup may release residual torque.'
echo 'Preflight starts automatically. Only WALK authorizes movement. Press Ctrl-C to cancel.'
run=walk_$(date -u +%Y%m%d_%H%M%S)
out=$base/$run
mkdir "$out"
cp -R "$bundle" "$out/bundle"
cp "$bundle/../pitch_best_normal_1.npz" "$out/sim.npz"
echo "$proof $report_sha" > "$out/delivery-proof"
echo "Local results: $out"
remote=$(cat <<'PI'
set -eu
umask 077
cd "$build"
test "$(cat REVISION)" = "$revision"
echo "$binary  runtime/target/release/wr2" | sha256sum -c -
echo "$manifest  bundle/manifest.json" | sha256sum -c -
echo "$report_sha  $proof/delivery.json" | sha256sum -c -
mkdir "$run"
echo "Pi results: $PWD/$run"
cp REVISION "$run/"
cp bundle/manifest.json "$run/bundle-manifest.json"
cp "$HOME/projects/WildRobot2/wr2/descriptions/wr2/motors.yml" "$run/"
cp session/standing_pose.json "$run/"
echo "$motor_sha  $run/motors.yml" | sha256sum -c -
echo "$pose_sha  $run/standing_pose.json" | sha256sum -c -
sha256sum runtime/target/release/wr2 "$run/motors.yml" "$run/standing_pose.json" > "$run/hashes"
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
"$bin" supported-walk --armed --delivery "$proof" --bundle bundle --hardware-config "$run/motors.yml" --log "$run/walk.jsonl"
"$bin" replay --bundle bundle --session "$run/walk.jsonl" > "$run/replay.txt"
cat "$run/replay.txt"
PI
)
status=0
ssh -t "${opts[@]}" "$host" "build='$build' revision='$revision' run='$run' proof='$proof' binary='$binary' manifest='$manifest' report_sha='$report_sha' motor_sha='$motor_sha' pose_sha='$pose_sha' py='$py'
$remote" 2>&1 | tee "$out/run.log" || status=${PIPESTATUS[0]}
if ! grep -Eq '^(All 19 servos verified torque OFF|No arming attempted\.)' "$out/run.log"; then
    echo 'No release confirmation. If arming started, support WR2 and cut power now.' >&2
fi
grep -q '^Pi results: ' "$out/run.log" || exit 1
scp -Cr "${opts[@]}" "$host:$build/$run" "$out/traces"
.venv/bin/python -m wr2.tools.assess_rust_walk "$out" --review
exit "$status"
