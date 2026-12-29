#!/usr/bin/env bash
# The walking trial is a separate visit to the terminal after delivery review.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
case ${1:-} in
    --prepare) exec bash scripts/deploy_wrdev.sh --walk --prepare ;;
    --deploy) exec bash scripts/deploy_wrdev.sh --walk ;;
    --deploy-linux) exec bash scripts/deploy_wrdev.sh --walk --from-linux ;;
    --delivery) exec bash scripts/qualify_rust_delivery.sh --walk-bundle ;;
    --walk) ;;
    *) echo "Usage: $0 --prepare | --deploy | --deploy-linux | --delivery | --walk" >&2; exit 2 ;;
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
[[ -s $log ]] || { echo 'Run --deploy first.' >&2; exit 1; }
build=$(sed -n 's/^WR2 BUILD AND TESTS PASSED in //p' "$log" | tail -1)
revision=$(awk '/^Building [0-9a-f]+ on / {print $2}' "$log" | tail -1)
binary=$(awk '$2 ~ /\/runtime\/target\/release\/wr2$/ {print $1}' "$log" | tail -1)
py=$(sed -n 's/^Python reference //p' "$log" | tail -1)
[[ $build =~ ^/home/leeygang/projects/WildRobot2/results/runtime/rust/build\.[a-zA-Z0-9]+$ &&
   $py =~ ^/home/leeygang/projects/WildRobot2/[a-zA-Z0-9_./-]+/bin/python$ &&
   $revision =~ ^[0-9a-f]{40}$ && $binary =~ ^[0-9a-f]{64}$ ]] ||
    { echo 'Missing successful --deploy.' >&2; exit 1; }
git diff --quiet "$revision" -- runtime wr2/descriptions/wr2/{wr2.xml,wr2_mjx.xml,standing_pose.json,actuator_order.txt} ||
    { echo 'Runtime or model changed. Repeat deployment and delivery.' >&2; exit 1; }
proof=$(printf '%s\n' "$base"/delivery_* | LC_ALL=C sort | tail -1)
proof=${proof##*/}
[[ $proof =~ ^delivery_[0-9]{8}_[0-9]{6}$ && -s $base/$proof/traces/summary.json ]] ||
    { echo 'Complete and review --delivery with this build first.' >&2; exit 1; }
trace=$base/$proof/traces
[[ $(cat "$trace/REVISION") == "$revision" && $(awk 'NR==1{print $1}' "$trace/hashes") == "$binary" ]]
cmp "$trace/bundle-manifest.json" "$bundle/manifest.json"
.venv/bin/python -m wr2.tools.assess_rust_delivery "$trace" "$bundle"
report_sha=$(shasum -a 256 "$trace/delivery.json" | cut -d' ' -f1)
motor_sha=$(shasum -a 256 "$trace/motors.yml" | cut -d' ' -f1)
pose_sha=$(shasum -a 256 wr2/descriptions/wr2/standing_pose.json | cut -d' ' -f1)
run=walk_$(date -u +%Y%m%d_%H%M%S)
out=$base/$run
mkdir "$out"
cp -R "$bundle" "$out/bundle"
cp "$bundle/../pitch_best_normal_1.npz" "$out/sim.npz"
echo "$proof $report_sha" > "$out/delivery-proof"
echo "Local results: $out"
echo 'With power OFF fit overhead fall arrest. Clear the full zero-to-stance path, arms and walkway.'
echo 'Check ID 42, put a ruler along the path and start a side video. Keep a physical cutoff in reach.'
echo 'Stop other controllers. Power the buses with torque OFF. The next step checks feedback only.'
read -r -p 'Type CHECKED to start the preflight or Enter to cancel: ' ready
[[ $ready == CHECKED ]] || exit 1
opts=(-o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes
      -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=6)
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
if ! grep -q 'All 19 servos verified torque OFF' "$out/run.log"; then
    echo 'No release confirmation. If arming started, support WR2 and cut power now.' >&2
fi
grep -q '^Pi results: ' "$out/run.log" || exit 1
scp -Cr "${opts[@]}" "$host:$build/$run" "$out/traces"
.venv/bin/python -m wr2.tools.assess_rust_walk "$out" --review
exit "$status"
