#!/usr/bin/env bash
# Matched Python / Rust read-only timing on the Pi that passed deploy_wrdev.sh.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
host=leeygang@wrdev.local
log=build/wrdev/deploy.log
build=$(sed -n 's/^WR2 BUILD AND TESTS PASSED in //p' "$log" | tail -1)
[[ $build =~ ^/home/leeygang/projects/WildRobot2/results/runtime/rust/build\.[a-zA-Z0-9]+$ ]] ||
    { echo 'No verified deployment found in build/wrdev/deploy.log' >&2; exit 1; }
binary_sha=$(awk '$2 ~ /\/runtime\/target\/release\/wr2$/ {print $1}' "$log" | tail -1)
[[ $binary_sha =~ ^[0-9a-f]{64}$ ]] ||
    { echo "Missing Rust binary checksum in $log" >&2; exit 1; }
run=timing_$(date -u +%Y%m%d_%H%M%S)
out=results/runtime/comparison/$run
mkdir -p results/runtime/comparison
mkdir "$out"
echo "Local results: $out"
echo "Read-only, about 2.5 minutes. Support WR2, power all buses, leave torque off and stop other controllers."
opts=(-o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes
      -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=6)
status=0
ssh -T "${opts[@]}" "$host" "cd '$build' && bash -seu -- '$run' '$binary_sha'" <<'PI' 2>&1 | tee "$out/run.log" || status=${PIPESTATUS[0]}
set -o pipefail
umask 077
run=$1
repo="$HOME/projects/WildRobot2"
binary=runtime/target/release/wr2
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export ORT_DYLIB_PATH="$PWD/onnxruntime/capi/libonnxruntime.so.1.23.2"
echo "$2  $binary" | sha256sum -c -
mkdir "$run"
echo "Pi results: $PWD/$run"
cp REVISION "$run/"
cp "$repo/wr2/descriptions/wr2/motors.yml" "$run/motors.yml"
if [[ -f "$repo/wr2/descriptions/wr2/standing_pose.json" ]]; then
    cp "$repo/wr2/descriptions/wr2/standing_pose.json" "$run/"
else
    cp session/standing_pose.json "$run/"
fi
for py in "$repo"/results/runtime/qualification/source/*/.venv/bin/python "$repo/.venv/bin/python"; do
    if [[ -x $py ]] && "$py" -c 'import numpy, yaml, serial, spidev, RPi.GPIO, imufusion, onnxruntime; assert onnxruntime.__version__=="1.23.2"' 2>/dev/null; then
        break
    fi
    py=''
done
[[ -n $py ]] || { echo 'No Pi hardware venv with ONNX Runtime 1.23.2' >&2; exit 1; }
echo "Python reference $py"
"$py" - "$run" <<'PY'
import json, os, sys, subprocess
from pathlib import Path
from wr2.sim.real_world import HardwareBuild
from wr2.policies.bundle import PolicyBundle, file_sha256
from wr2.tools.qualify_walk import command
import onnxruntime
root = Path(sys.argv[1])
c = PolicyBundle.load('bundle').contract
h = HardwareBuild.load(root/'motors.yml', c)
if h.config['imu'].get('sensor') != 'icm45686':
    raise SystemExit('The 200 Hz comparison requires ICM-45686')
devices = [v['port'] for v in h.config['boards'].values()] + ['/dev/spidev0.0']
for device in devices:
    if not os.access(device, os.R_OK | os.W_OK) or subprocess.run(['fuser',device]).returncode != 1:
        raise SystemExit(f'Busy or inaccessible device {device}')
lib = Path(onnxruntime.__file__).parent/'capi'/Path(os.environ['ORT_DYLIB_PATH']).name
if file_sha256(lib) != file_sha256(os.environ['ORT_DYLIB_PATH']):
    raise SystemExit('Python and Rust ONNX Runtime libraries differ')
(root/'speed').write_text(str(command(c)[0]))
(root/'manifest.json').write_text(json.dumps(dict(
    revision=Path('REVISION').read_text().strip(), python=sys.executable,
    runtime_sha256=file_sha256('runtime/target/release/wr2'), ort_sha256=file_sha256(lib),
    bundle_sha256=file_sha256('bundle/manifest.json'), config_sha256=file_sha256(root/'motors.yml'),
    pose_sha256=file_sha256(root/'standing_pose.json')), indent=2))
PY
speed=$(cat "$run/speed")
common=(--read-only --bundle bundle --hardware-config "$run/motors.yml")
for trial in 1-python 2-rust 3-rust 4-python; do
    echo "Starting $trial at $(date -u +%FT%TZ)"
    path="$run/$trial.jsonl"
    case $trial in
        *-python) cmd=("$py" -m wr2.policies.run_policy --max-steps 1500 --walk-preflight half
                        --action-delay-steps 0 --command "$speed" 0 0) ;;
        *-rust) cmd=("$binary" qualify walk --tempo half --speed "$speed") ;;
    esac
    timeout 65 "${cmd[@]}" "${common[@]}" --log "$path" </dev/null
    "$binary" replay --bundle bundle --session "$path" </dev/null
done
echo 'Read-only collection complete'
PI
if grep -q '^Pi results: ' "$out/run.log"; then
    scp -C -r "${opts[@]}" "$host:$build/$run" "$out/traces"
fi
if ((status)); then exit "$status"; fi
.venv/bin/python -m wr2.tools.compare_runtime "$out/traces" | tee "$out/comparison.txt"
